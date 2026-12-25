"""Shared 2D, 3D & Minimap rendering, picking, ghosting, and sculpt re-grounding for ``.mprefab`` assets.

Keeps ``ui/viewport_3d.py``, ``ui/map_editor.py``, and ``ui/ghost_gizmo_3d.py`` strictly within
their line-count ratchets while providing:
- Real textured 3D StudioMDL rendering of placed ``.mprefab`` instances (via ``GLPropCache`` under
  ``scope="mprefab"``, working even when ``game_dir`` is unset) with clean OBB fallback meshes.
- Live 3D textured placement & drag ghosts with symmetry partners (including BE <-> NF counterpart
  model swaps), ``[``/``]`` rotation, ``Z``-offset, and **strictly 0 disk I/O in ``mouseMoveEvent``**.
- Exact yaw-rotated OBB ray picking in 3D and exact rotated OBB hit-testing + footprint rendering in 2D.
- Incremental live sculpt re-grounding inside ``affected_aabb``.
- Tactical minimap footprint rendering.

Zero ``source.*``, ``srctools``, or ``tools.*`` imports.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF

from core import (
    HeightField,
    MprefabDefinition,
    MprefabInstance,
    Point2D,
    ProjectState,
    SymmetryMode,
    mprefab_world_obb_tuple,
    quantize_mprefab_scale,
    scale_bounds_hu,
)

from .ghost_gizmo_3d import GhostInstance3D, build_obb_wireframe_mesh
from .mesh_3d import ColoredMesh, build_brush_ring_mesh
from .mprefab_2d_bridge import (
    bind_mprefab_2d_signals as _bind_mprefab_2d_signals_impl,
    draw_map_editor_mprefabs_2d,
    draw_mprefabs_2d,
    draw_mprefabs_minimap,
    handle_mprefab_key_step_2d,
    hit_test_mprefab_2d,
)
from .mprefab_scale_worker import prewarm_widget_mprefab_scales
from .mprefab_service import (
    MPREFAB_GL_SCOPE,
    MprefabGhostPose,
    make_mprefab_prop_instance,
    mprefab_footprint_corners_2d,
    resolve_mprefab_ground_z,
)
from .tools import EditorTool, Selection, SelectionKind

_PREFAB_BODY_RGB: tuple[float, float, float] = (0.76, 0.64, 0.44)
_PREFAB_SEL_RGB: tuple[float, float, float] = (0.38, 0.66, 0.95)
_PREFAB_GHOST_RGB: tuple[float, float, float] = (0.34, 0.88, 0.98)
_PREFAB_MIRROR_RGB: tuple[float, float, float] = (0.86, 0.68, 0.34)
_PREFAB_BE_TINT: tuple[float, float, float] = (0.38, 0.68, 1.0)
_PREFAB_NF_TINT: tuple[float, float, float] = (0.98, 0.42, 0.38)
_EMPTY_COLORED_VERTS = np.zeros((0, 9), dtype=np.float32)


@dataclass(frozen=True)
class MprefabPickBox3D:
    """Exact yaw-rotated local-bounds OBB for one placed ``.mprefab`` instance in 3D."""

    instance_id: str
    asset_id: str
    x: float
    y: float
    z: float
    yaw_degrees: float
    bounds_min_hu: tuple[float, float, float]
    bounds_max_hu: tuple[float, float, float]


@dataclass
class MprefabPlacementState:
    """Active 2D/3D placement session for one ``.mprefab`` definition."""

    active_asset_id: str | None = None
    yaw_degrees: float = 0.0
    z_offset_hu: float = 0.0
    scale: float = 1.0


# ------------------------------------------------------------------ 3D OBB Geometry & Picking


def _append_solid_obb_tris(
    chunks: list[np.ndarray],
    x: float,
    y: float,
    z: float,
    yaw_degrees: float,
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    rgb: tuple[float, float, float],
) -> None:
    rad = math.radians(float(yaw_degrees))
    c, s = math.cos(rad), math.sin(rad)
    x0, y0, z0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
    x1, y1, z1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
    if x1 - x0 < 8.0:
        x0, x1 = -16.0, 16.0
    if y1 - y0 < 8.0:
        y0, y1 = -16.0, 16.0
    if z1 - z0 < 8.0:
        z0, z1 = 0.0, 32.0

    def _w(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (x + lx * c - ly * s, y + lx * s + ly * c, z + lz)

    def _wn(nx: float, ny: float, nz: float) -> tuple[float, float, float]:
        return (nx * c - ny * s, nx * s + ny * c, nz)

    faces = (
        ((_w(x0, y0, z1), _w(x1, y0, z1), _w(x1, y1, z1), _w(x0, y1, z1)), _wn(0.0, 0.0, 1.0), 1.00),
        ((_w(x0, y1, z0), _w(x1, y1, z0), _w(x1, y0, z0), _w(x0, y0, z0)), _wn(0.0, 0.0, -1.0), 0.56),
        ((_w(x0, y0, z0), _w(x1, y0, z0), _w(x1, y0, z1), _w(x0, y0, z1)), _wn(0.0, -1.0, 0.0), 0.84),
        ((_w(x1, y1, z0), _w(x0, y1, z0), _w(x0, y1, z1), _w(x1, y1, z1)), _wn(0.0, 1.0, 0.0), 0.76),
        ((_w(x1, y0, z0), _w(x1, y1, z0), _w(x1, y1, z1), _w(x1, y0, z1)), _wn(1.0, 0.0, 0.0), 0.90),
        ((_w(x0, y1, z0), _w(x0, y0, z0), _w(x0, y0, z1), _w(x0, y1, z1)), _wn(-1.0, 0.0, 0.0), 0.70),
    )
    rows: list[tuple[float, ...]] = []
    r, g, b = rgb
    for (p0, p1, p2, p3), nrm, shade in faces:
        cr, cg, cb = min(1.0, r * shade), min(1.0, g * shade), min(1.0, b * shade)
        for pt in (p0, p1, p2, p0, p2, p3):
            rows.append((pt[0], pt[1], pt[2], nrm[0], nrm[1], nrm[2], cr, cg, cb))
    chunks.append(np.asarray(rows, dtype=np.float32))


def _pose_box_center_and_dims(
    x: float,
    y: float,
    z: float,
    yaw_degrees: float,
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> tuple[float, float, float, float, float, float]:
    """Return ``(world_cx, world_cy, world_z0, half_len, half_wid, height)`` for wireframe OBBs."""

    rad = math.radians(float(yaw_degrees))
    c, s = math.cos(rad), math.sin(rad)
    lcx = 0.5 * (float(bmin[0]) + float(bmax[0]))
    lcy = 0.5 * (float(bmin[1]) + float(bmax[1]))
    wcx = float(x) + lcx * c - lcy * s
    wcy = float(y) + lcx * s + lcy * c
    hl = max(12.0, 0.5 * (float(bmax[0]) - float(bmin[0])))
    hw = max(12.0, 0.5 * (float(bmax[1]) - float(bmin[1])))
    z0 = float(z) + float(bmin[2])
    h = max(16.0, float(bmax[2]) - float(bmin[2]))
    return wcx, wcy, z0, hl, hw, h


def _tint_for_asset_id(asset_id: str, *, is_mirror: bool) -> tuple[float, float, float]:
    if asset_id.startswith("be_"):
        return _PREFAB_BE_TINT
    if asset_id.startswith("nf_"):
        return _PREFAB_NF_TINT
    return _PREFAB_MIRROR_RGB if is_mirror else _PREFAB_GHOST_RGB


def build_mprefab_placed_render_3d(
    state: ProjectState | None,
    field: HeightField | None,
    *,
    selected_ids: frozenset[str] = frozenset(),
    has_cached_fn: Callable[[str, int], bool] | None = None,
) -> tuple[dict[str, list[Any]], ColoredMesh | None, tuple[MprefabPickBox3D, ...]]:
    """Resolve placed ``.mprefab`` StudioMDL groups, wireframe/solid fallbacks, and 3D pick OBBs (0 I/O)."""

    if state is None or not state.mprefab_instances:
        return {}, None, ()
    def_map = {d.asset_id: d for d in state.mprefab_definitions}
    groups: dict[str, list[Any]] = {}
    fallback_chunks: list[np.ndarray] = []
    pick_boxes: list[MprefabPickBox3D] = []

    for inst in state.mprefab_instances:
        defn = def_map.get(inst.asset_id)
        if defn is None:
            continue
        gz = resolve_mprefab_ground_z(field, inst.x, inst.y, inst.z_offset_hu)
        sc = float(getattr(inst, "scale", 1.0))
        bmin_s, bmax_s = scale_bounds_hu(defn.bounds_min_hu, defn.bounds_max_hu, sc)
        pick_boxes.append(
            MprefabPickBox3D(
                instance_id=inst.instance_id,
                asset_id=inst.asset_id,
                x=float(inst.x),
                y=float(inst.y),
                z=gz,
                yaw_degrees=float(inst.yaw_degrees),
                bounds_min_hu=bmin_s,
                bounds_max_hu=bmax_s,
            )
        )
        prop_inst = make_mprefab_prop_instance(
            defn.model_path,
            inst.x,
            inst.y,
            gz,
            yaw_degrees=inst.yaw_degrees,
            scale=sc,
            skin=inst.skin,
            footprint_radius_hu=max(16.0, 0.5 * math.hypot(bmax_s[0] - bmin_s[0], bmax_s[1] - bmin_s[1])),
        )
        groups.setdefault(defn.model_path, []).append(prop_inst)

        is_cached = bool(has_cached_fn(defn.model_path, int(inst.skin))) if has_cached_fn is not None else False
        if not is_cached:
            rgb = _PREFAB_SEL_RGB if inst.instance_id in selected_ids else _tint_for_asset_id(defn.asset_id, is_mirror=False)
            if not (defn.asset_id.startswith("be_") or defn.asset_id.startswith("nf_")) and inst.instance_id not in selected_ids:
                rgb = _PREFAB_BODY_RGB
            _append_solid_obb_tris(
                fallback_chunks,
                inst.x,
                inst.y,
                gz,
                inst.yaw_degrees,
                bmin_s,
                bmax_s,
                rgb,
            )

    if not fallback_chunks:
        return groups, None, tuple(pick_boxes)
    verts = np.ascontiguousarray(np.concatenate(fallback_chunks, axis=0), dtype=np.float32)
    return groups, ColoredMesh(verts, int(verts.shape[0])), tuple(pick_boxes)


def reground_mprefab_instances_in_aabb(
    state: ProjectState | None,
    field: HeightField | None,
    existing_groups: dict[str, list[Any]],
    affected_aabb: tuple[float, float, float, float] | None,
    *,
    selected_ids: frozenset[str] = frozenset(),
    has_cached_fn: Callable[[str, int], bool] | None = None,
) -> tuple[dict[str, list[Any]], set[str], ColoredMesh | None, tuple[MprefabPickBox3D, ...]]:
    """Live re-ground placed ``.mprefab`` instances inside ``affected_aabb`` during 3D sculpting."""

    if state is None or not state.mprefab_instances:
        return {}, set(), None, ()
    changed_models: set[str] = set()
    def_map = {d.asset_id: d for d in state.mprefab_definitions}
    if affected_aabb is not None:
        min_x, min_y, max_x, max_y = affected_aabb
        for inst in state.mprefab_instances:
            if min_x <= inst.x <= max_x and min_y <= inst.y <= max_y:
                defn = def_map.get(inst.asset_id)
                if defn is not None:
                    changed_models.add(defn.model_path)
        if not changed_models and existing_groups:
            return existing_groups, changed_models, None, ()
    else:
        for inst in state.mprefab_instances:
            defn = def_map.get(inst.asset_id)
            if defn is not None:
                changed_models.add(defn.model_path)
    groups, fallback, pick_boxes = build_mprefab_placed_render_3d(
        state,
        field,
        selected_ids=selected_ids,
        has_cached_fn=has_cached_fn,
    )
    return groups, changed_models, fallback, pick_boxes


def pick_mprefab_3d(
    pick_boxes: Sequence[MprefabPickBox3D],
    origin_world: np.ndarray,
    direction_world: np.ndarray,
    *,
    z_scale: float = 1.0,
    max_distance: float = math.inf,
) -> Selection | None:
    """Exact slab intersection against rotated ``.mprefab`` OBBs in Z-scaled space."""

    if not pick_boxes:
        return None
    zs = max(0.05, float(z_scale))
    ro = np.array([float(origin_world[0]), float(origin_world[1]), float(origin_world[2]) / zs], dtype=np.float64)
    rd = np.array([float(direction_world[0]), float(direction_world[1]), float(direction_world[2]) / zs], dtype=np.float64)
    best_id: str | None = None
    best_dist = float(max_distance) + 64.0

    for box in pick_boxes:
        rad = math.radians(float(box.yaw_degrees))
        c, s = math.cos(rad), math.sin(rad)
        rx = ro[0] - box.x
        ry = ro[1] - box.y
        rz = ro[2] - box.z
        lo_x, lo_y, lo_z = rx * c + ry * s, -rx * s + ry * c, rz
        ld_x, ld_y, ld_z = rd[0] * c + rd[1] * s, -rd[0] * s + rd[1] * c, rd[2]
        t_min, t_max = 0.0, math.inf
        hit = True
        for lo, ld, b_lo, b_hi in (
            (lo_x, ld_x, box.bounds_min_hu[0] - 14.0, box.bounds_max_hu[0] + 14.0),
            (lo_y, ld_y, box.bounds_min_hu[1] - 14.0, box.bounds_max_hu[1] + 14.0),
            (lo_z, ld_z, box.bounds_min_hu[2] - 10.0, box.bounds_max_hu[2] + 14.0),
        ):
            if abs(ld) < 1e-9:
                if lo < b_lo or lo > b_hi:
                    hit = False
                    break
            else:
                t1, t2 = (b_lo - lo) / ld, (b_hi - lo) / ld
                if t1 > t2:
                    t1, t2 = t2, t1
                t_min = max(t_min, t1)
                t_max = min(t_max, t2)
                if t_max < t_min:
                    hit = False
                    break
        if not hit or t_max < 0.0:
            continue
        t_hit = t_min if t_min >= 0.0 else t_max
        hit_scaled = np.array([ro[0] + rd[0] * t_hit, ro[1] + rd[1] * t_hit, (ro[2] + rd[2] * t_hit) * zs], dtype=np.float64)
        dist = float((hit_scaled - np.asarray(origin_world, dtype=np.float64)) @ np.asarray(direction_world, dtype=np.float64))
        if 0.0 <= dist <= best_dist:
            best_dist = dist
            best_id = box.instance_id
    return Selection.mprefab(best_id) if best_id is not None else None


# ------------------------------------------------------------------ 3D Live Ghosting (0 Disk I/O)


def _poses_to_ghosts_and_mesh(
    poses: Sequence[MprefabGhostPose],
    field: HeightField | None,
    *,
    has_cached_fn: Callable[[str, int], bool] | None,
    z_scale: float = 1.0,
    water_level_hu: float | None = None,
) -> tuple[tuple[GhostInstance3D, ...], ColoredMesh | None]:
    ghosts: list[GhostInstance3D] = []
    chunks: list[np.ndarray] = []
    rings: list[tuple[float, float, float, tuple[float, float, float]]] = []

    for pose in poses:
        tint = _tint_for_asset_id(pose.asset_id, is_mirror=pose.is_mirror)
        wcx, wcy, z0, hl, hw, h = _pose_box_center_and_dims(
            pose.x, pose.y, pose.z, pose.yaw_degrees, pose.bounds_min_hu, pose.bounds_max_hu
        )
        mesh_ready = bool(has_cached_fn(pose.model_path, pose.skin)) if has_cached_fn is not None else False
        wire_item = GhostInstance3D(
            model_path=pose.model_path,
            x=wcx,
            y=wcy,
            z=z0,
            yaw_degrees=pose.yaw_degrees,
            scale=float(getattr(pose, "scale", 1.0)),
            skin=pose.skin,
            tint_rgb=tint,
            alpha=0.45 if pose.is_mirror else 0.62,
            half_length_hu=hl,
            half_width_hu=hw,
            height_hu=h,
            is_symmetry_mirror=pose.is_mirror,
            show_yaw_arrow=True,
        )
        if mesh_ready:
            ghosts.append(replace(wire_item, x=pose.x, y=pose.y, z=pose.z))
        wire = build_obb_wireframe_mesh(
            (wire_item,),
            line_thickness_hu=max(5.0, min(11.0, min(hl, hw) * 0.08)),
            include_yaw_arrow=True,
            override_rgb=tint,
        )
        if wire is not None and wire.vertex_count > 0:
            chunks.append(wire.vertices)
        rings.append((wcx, wcy, max(32.0, math.hypot(hl, hw)), tint))

    if field is not None and rings:
        ring_mesh = build_brush_ring_mesh(field, tuple(rings), min_z_hu=water_level_hu, z_scale=z_scale)
        if ring_mesh is not None and ring_mesh.vertex_count > 0:
            chunks.append(ring_mesh.vertices)

    if not chunks:
        return tuple(ghosts), None
    verts = np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)
    return tuple(ghosts), ColoredMesh(verts, int(verts.shape[0]))


def build_mprefab_selection_overlay_3d(
    state: ProjectState,
    field: HeightField | None,
    selections: Sequence[Selection],
) -> ColoredMesh | None:
    """Build crisp cyan wireframe selection cages + yaw arrows around selected ``.mprefab`` instances."""

    sel_ids = {s.object_id for s in selections if s.kind is SelectionKind.MPREFAB}
    if not sel_ids or not state.mprefab_instances:
        return None
    def_map = {d.asset_id: d for d in state.mprefab_definitions}
    chunks: list[np.ndarray] = []
    for inst in state.mprefab_instances:
        if inst.instance_id not in sel_ids:
            continue
        defn = def_map.get(inst.asset_id)
        if defn is None:
            continue
        gz = resolve_mprefab_ground_z(field, inst.x, inst.y, inst.z_offset_hu)
        bmin_s, bmax_s = scale_bounds_hu(defn.bounds_min_hu, defn.bounds_max_hu, float(getattr(inst, "scale", 1.0)))
        wcx, wcy, z0, hl, hw, h = _pose_box_center_and_dims(
            inst.x, inst.y, gz, inst.yaw_degrees, bmin_s, bmax_s
        )
        wire = build_obb_wireframe_mesh(
            (
                GhostInstance3D(
                    model_path=defn.model_path,
                    x=wcx,
                    y=wcy,
                    z=z0,
                    yaw_degrees=inst.yaw_degrees,
                    tint_rgb=_PREFAB_SEL_RGB,
                    half_length_hu=hl + 4.0,
                    half_width_hu=hw + 4.0,
                    height_hu=h + 4.0,
                    show_yaw_arrow=False,
                ),
            ),
            line_thickness_hu=max(2.2, min(4.0, min(hl, hw) * 0.032)),
            include_yaw_arrow=False,
            override_rgb=_PREFAB_SEL_RGB,
        )
        if wire is not None and wire.vertex_count > 0:
            chunks.append(wire.vertices)
    if not chunks:
        return None
    verts = np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)
    return ColoredMesh(verts, int(verts.shape[0]))


# ------------------------------------------------------------------ Shared 3D Controller Bridge


class MprefabViewportBridge3D:
    """Focused 3D controller delegate handling ``.mprefab`` placement, editing, and GPU render state."""

    def __init__(self) -> None:
        self.placement = MprefabPlacementState()
        self.placed_mdl_groups: dict[str, list[Any]] = {}
        self.fallback_mesh: ColoredMesh | None = None
        self.pick_boxes: tuple[MprefabPickBox3D, ...] = ()
        self.active_ghosts: tuple[GhostInstance3D, ...] = ()

    @property
    def is_placing(self) -> bool:
        return bool(self.placement.active_asset_id)

    def start_placement(
        self, asset_id: str, *, yaw_degrees: float = 0.0, z_offset_hu: float = 0.0, scale: float = 1.0
    ) -> None:
        self.placement = MprefabPlacementState(
            active_asset_id=asset_id,
            yaw_degrees=float(yaw_degrees) % 360.0,
            z_offset_hu=float(z_offset_hu),
            scale=quantize_mprefab_scale(scale),
        )

    def cancel_placement(self) -> bool:
        if not self.placement.active_asset_id:
            return False
        self.placement = MprefabPlacementState()
        self.active_ghosts = ()
        return True

    def clear_ghosts(self) -> None:
        self.active_ghosts = ()

    def sync_scene(
        self,
        state: ProjectState | None,
        field: HeightField | None,
        *,
        selected_ids: frozenset[str],
        has_cached_fn: Callable[[str, int], bool] | None,
    ) -> ColoredMesh | None:
        groups, fallback, pick_boxes = build_mprefab_placed_render_3d(
            state,
            field,
            selected_ids=selected_ids,
            has_cached_fn=has_cached_fn,
        )
        self.placed_mdl_groups = groups
        self.fallback_mesh = fallback
        self.pick_boxes = pick_boxes
        return fallback

    def reground_in_aabb(
        self,
        state: ProjectState | None,
        field: HeightField | None,
        affected_aabb: tuple[float, float, float, float] | None,
        *,
        selected_ids: frozenset[str],
        has_cached_fn: Callable[[str, int], bool] | None,
    ) -> tuple[set[str], ColoredMesh | None]:
        groups, changed, fallback, pick_boxes = reground_mprefab_instances_in_aabb(
            state,
            field,
            self.placed_mdl_groups,
            affected_aabb,
            selected_ids=selected_ids,
            has_cached_fn=has_cached_fn,
        )
        if changed:
            self.placed_mdl_groups = groups
            self.fallback_mesh = fallback
            self.pick_boxes = pick_boxes
        return changed, self.fallback_mesh

    def handle_inline_update(
        self,
        controller: Any,
        selection: Selection | None,
        symmetry_mode: SymmetryMode,
        *,
        yaw_degrees: float | None = None,
        z_offset_hu: float | None = None,
        scale: float | None = None,
        solid: bool | None = None,
        emit_vis_blockers: bool | None = None,
        emit_zones: bool | None = None,
    ) -> bool:
        if selection is None or selection.kind is not SelectionKind.MPREFAB:
            return False
        inst = next((m for m in controller.draft_state.mprefab_instances if m.instance_id == selection.object_id), None)
        if inst is None:
            return False
        updated = replace(
            inst,
            yaw_degrees=inst.yaw_degrees if yaw_degrees is None else float(yaw_degrees) % 360.0,
            z_offset_hu=inst.z_offset_hu if z_offset_hu is None else float(z_offset_hu),
            scale=inst.scale if scale is None else quantize_mprefab_scale(scale),
            solid=inst.solid if solid is None else bool(solid),
            emit_vis_blockers=inst.emit_vis_blockers if emit_vis_blockers is None else bool(emit_vis_blockers),
            emit_zones=inst.emit_zones if emit_zones is None else bool(emit_zones),
        )
        if updated == inst:
            return False
        controller.update_mprefab_instance(updated, symmetry_mode=symmetry_mode)
        return True

    def place_at_world(
        self,
        controller: Any,
        world_pt: Point2D,
        symmetry_mode: SymmetryMode,
    ) -> MprefabInstance | None:
        if not self.placement.active_asset_id:
            return None
        return controller.add_mprefab_instance(
            self.placement.active_asset_id,
            world_pt.x,
            world_pt.y,
            yaw_degrees=self.placement.yaw_degrees,
            z_offset_hu=self.placement.z_offset_hu,
            scale=self.placement.scale,
            symmetry_mode=symmetry_mode,
        )

    def pick_canvas_3d(self, canvas: Any, pos: QPointF, terrain_hit: tuple[Point2D, float] | None) -> Selection | None:
        if not self.pick_boxes or canvas.width() <= 1 or canvas.height() <= 1:
            return None
        origin, direction = canvas.camera.ray_from_screen(pos.x(), pos.y(), canvas.width(), canvas.height())
        max_dist = math.inf
        if terrain_hit is not None:
            ground, z = terrain_hit
            max_dist = float((np.array([ground.x, ground.y, z * canvas.z_scale]) - origin) @ direction) + 64.0
        return pick_mprefab_3d(self.pick_boxes, origin, direction, z_scale=canvas.z_scale, max_distance=max_dist)

    def box_center(self, instance_id: str) -> Point2D | None:
        for b in self.pick_boxes:
            if b.instance_id == instance_id:
                return Point2D(b.x, b.y)
        return None

    def handle_step_3d(self, viewport: Any, delta: int) -> bool:
        if self.is_placing and viewport.current_tool is EditorTool.PROP:
            new_yaw = viewport.tool_options_bar.mprefab_placement_chip.nudge_yaw(delta * 15.0)
            self.placement.yaw_degrees = new_yaw
            viewport._refresh_tool_overlay()
            return True
        if viewport.current_tool is EditorTool.SELECT:
            mp_sels = tuple(s for s in viewport._active_selections_3d() if s.kind is SelectionKind.MPREFAB)
            if mp_sels:
                if viewport._try(lambda: viewport.controller.rotate_mprefab_selections(mp_sels, delta * 15.0, symmetry_mode=viewport.symmetry_mode)):
                    viewport._emit_status(f"Rotated prefab by {delta * 15:+.0f}° in 3D.")
                viewport._sync_prop_options()
                viewport._refresh_tool_overlay()
                return True
        return False


def bind_mprefab_3d_signals(viewport: Any) -> None:
    """Wire ``SelectionContextBar`` inline editor & ``MprefabPlacementChip`` signals to ``viewport``."""
    bridge: MprefabViewportBridge3D = viewport._mprefab_3d
    bar = viewport.tool_options_bar
    sel_bar = bar.selection_bar
    chip = bar.mprefab_placement_chip

    def _upd(**kw: Any) -> None:
        if viewport._try(lambda: bridge.handle_inline_update(viewport.controller, viewport.selection, viewport.symmetry_mode, **kw)):
            viewport._sync_prop_options()
            viewport._refresh_tool_overlay()

    sel_bar.mprefab_yaw_changed.connect(lambda y: _upd(yaw_degrees=y))
    sel_bar.mprefab_z_offset_changed.connect(lambda z: _upd(z_offset_hu=z))
    sel_bar.mprefab_solid_toggled.connect(lambda v: _upd(solid=v))
    sel_bar.mprefab_vis_toggled.connect(lambda v: _upd(emit_vis_blockers=v))
    sel_bar.mprefab_zones_toggled.connect(lambda v: _upd(emit_zones=v))

    def _preview_scale(val: float) -> None:
        sel = viewport.selection
        if sel is None or sel.kind is not SelectionKind.MPREFAB:
            return
        viewport._try(
            lambda: viewport.controller.preview_mprefab_scale(
                (sel.object_id,), val, symmetry_mode=viewport.symmetry_mode
            )
        )
        viewport._refresh_tool_overlay()

    def _commit_scale(val: float) -> None:
        sel = viewport.selection
        if sel is None or sel.kind is not SelectionKind.MPREFAB:
            return
        if viewport._try(
            lambda: viewport.controller.commit_mprefab_scale_preview(
                (sel.object_id,), val, symmetry_mode=viewport.symmetry_mode
            )
        ):
            prewarm_widget_mprefab_scales(viewport, viewport.controller.state, (sel.object_id,))
            viewport._sync_prop_options()
            viewport._refresh_tool_overlay()

    def _cancel_scale() -> None:
        if viewport.controller.cancel_mprefab_scale_preview():
            viewport._sync_prop_options()
            viewport._refresh_tool_overlay()

    sel_bar.mprefab_scale_previewed.connect(_preview_scale)
    sel_bar.mprefab_scale_committed.connect(_commit_scale)
    sel_bar.mprefab_scale_cancelled.connect(_cancel_scale)

    def _carve_pocket_3d() -> None:
        sel = viewport.selection
        if sel is None or sel.kind is not SelectionKind.MPREFAB:
            return
        n = viewport._try_result(lambda: viewport.controller.carve_mprefab_cliff_pocket(sel.object_id, symmetry_mode=viewport.symmetry_mode))
        if n:
            if viewport.controller.terrain_result is not None:
                viewport.set_scene(viewport.controller.state, viewport.controller.terrain_result, viewport._overlay_flags)
            viewport._sync_prop_options()
            viewport._refresh_tool_overlay()
            viewport._emit_status(f"Carved cliff pocket & flattened Z=0 pad ({n} slot{'s' if n != 1 else ''}). Ctrl+Z undoes.")

    sel_bar.mprefab_carve_pocket_requested.connect(_carve_pocket_3d)
    chip.yaw_changed.connect(lambda y: (setattr(bridge.placement, "yaw_degrees", float(y)), viewport._refresh_tool_overlay()))
    chip.z_offset_changed.connect(lambda z: (setattr(bridge.placement, "z_offset_hu", float(z)), viewport._refresh_tool_overlay()))
    chip.scale_changed.connect(lambda s: (setattr(bridge.placement, "scale", quantize_mprefab_scale(s)), viewport._refresh_tool_overlay()))
    chip.cancel_requested.connect(viewport.cancel_mprefab_placement)


def bind_mprefab_2d_signals(editor: Any) -> None:
    """Wire ``SelectionContextBar`` inline editor & ``MprefabPlacementChip`` signals to 2D ``MapEditor``."""
    _bind_mprefab_2d_signals_impl(editor, MprefabViewportBridge3D)


__all__ = [
    "MprefabPickBox3D",
    "MprefabPlacementState",
    "MprefabViewportBridge3D",
    "bind_mprefab_2d_signals",
    "bind_mprefab_3d_signals",
    "build_mprefab_placed_render_3d",
    "build_mprefab_selection_overlay_3d",
    "draw_map_editor_mprefabs_2d",
    "draw_mprefabs_2d",
    "draw_mprefabs_minimap",
    "handle_mprefab_key_step_2d",
    "hit_test_mprefab_2d",
    "pick_mprefab_3d",
    "reground_mprefab_instances_in_aabb",
]
