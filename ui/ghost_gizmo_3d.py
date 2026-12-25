"""Shared 3D Ghost & Object-Gizmo layer for starter building editing (AP 10d) and StudioMDL prop placement (AP 11).

Pure Python + NumPy (zero Qt, OpenGL, ``source.*``, ``srctools``, or ``tools`` imports):

- Exact yaw-rotated OBB ray picking (``pick_box_ray``) consistent with vertical ``z_scale``.
- Crisp 3D OBB wireframe + forward yaw-arrow + ground footprint cage builder (``build_obb_wireframe_mesh``)
  shared between starter building selection/drag gizmos (10d) and AP 11 wireframe-BBox fallbacks.
- Accurate yaw-rotated fallback scale-box mesh (``build_starter_scale_boxes_mesh``) when ``game_dir`` is unset.
- Shared translucent StudioMDL ghost pose descriptors (``GhostInstance3D``) with active symmetry mirroring
  for both starter building dragging/rotating (10d) and live prop placement (AP 11).
- Focused ``GhostGizmoController3D`` controller keeping ``ui/viewport_3d.py`` thin and shrinking.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np

from core import (
    Faction,
    HeightField,
    Point2D,
    ProjectState,
    STARTER_BUILDING_BOX_DIMS_HU,
    StarterBuildingKind,
    StarterBuildingOverride,
    SymmetryMode,
    create_structure,
    mirror_structures,
    parse_starter_building_id,
    starter_building_id,
    starter_building_label,
    starter_symmetry_submode,
    symmetric_point,
    symmetric_points,
    symmetric_transforms,
    symmetric_yaw,
)

from .mesh_3d import ColoredMesh, build_brush_ring_mesh, build_polyline_ribbon_mesh
from .prop_brush_tool import PropToolMode, prop_zone_rgb
from .sculpt_controller_3d import build_prop_zone_overlay_mesh
from .structure_tool import build_structure_ghost_mesh
from .tools import EditorTool, Selection, SelectionKind


_BE_BOX_RGB: tuple[float, float, float] = (0.28, 0.58, 0.96)
_BE_ACCENT_RGB: tuple[float, float, float] = (0.46, 0.76, 1.0)
_NF_BOX_RGB: tuple[float, float, float] = (0.94, 0.32, 0.30)
_NF_ACCENT_RGB: tuple[float, float, float] = (1.0, 0.52, 0.45)
_SELECT_TEAL_RGB: tuple[float, float, float] = (0.36, 0.96, 0.86)
_MIRROR_TEAL_RGB: tuple[float, float, float] = (0.28, 0.72, 0.78)
_YAW_ARROW_RGB: tuple[float, float, float] = (1.0, 0.86, 0.30)
_PROP_GHOST_RGB: tuple[float, float, float] = (0.36, 0.92, 0.56)

# Fallback (length, width, height) in HU when a StudioMDL mesh is still loading or game_dir is unset.
PROP_FALLBACK_BOX_DIMS_HU: dict[str, tuple[float, float, float]] = {
    "tree": (190.0, 190.0, 420.0),
    "tree_small": (128.0, 128.0, 260.0),
    "cliff_rock": (360.0, 280.0, 320.0),
    "rock_large": (220.0, 200.0, 180.0),
    "rock_medium": (112.0, 104.0, 88.0),
    "bush": (96.0, 96.0, 72.0),
}


def prop_ghost_box_dims(
    kind_id: str,
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
    *,
    fallback_radius_hu: float = 140.0,
) -> tuple[float, float, float]:
    """Return ``(half_length_hu, half_width_hu, height_hu)`` from MDL bounds or per-kind fallback."""

    if bounds is not None:
        bmin, bmax = bounds
        hl = max(24.0, (float(bmax[0]) - float(bmin[0])) * 0.5)
        hw = max(24.0, (float(bmax[1]) - float(bmin[1])) * 0.5)
        h = max(48.0, float(bmax[2]) - float(bmin[2]))
        return hl, hw, h
    dims = PROP_FALLBACK_BOX_DIMS_HU.get(kind_id)
    if dims is not None:
        return dims[0] * 0.5, dims[1] * 0.5, dims[2]
    r = max(48.0, float(fallback_radius_hu))
    return r, r, max(120.0, r * 1.4)


def group_ghosts_for_render(
    ghosts: Sequence[GhostInstance3D],
) -> tuple[tuple[float, tuple[float, float, float], dict[str, list[GhostInstance3D]]], ...]:
    """Group active ghosts by ``(alpha, tint_rgb)`` and ``model_path`` for zero-alloc GPU draws."""

    buckets: dict[tuple[float, tuple[float, float, float]], dict[str, list[GhostInstance3D]]] = {}
    for g in ghosts:
        if not g.model_path:
            continue
        style_key = (round(float(g.alpha), 3), g.tint_rgb)
        buckets.setdefault(style_key, {}).setdefault(g.model_path, []).append(g)
    return tuple((alpha, tint, groups) for (alpha, tint), groups in buckets.items())


@dataclass(frozen=True)
class PickableBox3D:
    """Resolved 3D oriented bounding box for one selectable starter building or Command Vehicle."""

    selection: Selection
    building_id: str
    faction: Faction
    kind: StarterBuildingKind
    label: str
    x: float
    y: float
    z: float
    yaw_degrees: float
    z_offset_hu: float
    half_length_hu: float
    half_width_hu: float
    height_hu: float
    rgb: tuple[float, float, float]
    model_path: str | None = None
    is_overridden: bool = False
    auto_x: float = 0.0
    auto_y: float = 0.0
    auto_yaw_degrees: float = 0.0


@dataclass(frozen=True)
class GhostInstance3D:
    """One translucent 3D StudioMDL + wireframe ghost pose (shared by AP 10d and AP 11)."""

    model_path: str | None
    x: float
    y: float
    z: float
    yaw_degrees: float
    scale: float = 1.0
    pitch_degrees: float = 0.0
    roll_degrees: float = 0.0
    skin: int = 0
    tint_rgb: tuple[float, float, float] = _SELECT_TEAL_RGB
    alpha: float = 0.55
    half_length_hu: float = 128.0
    half_width_hu: float = 128.0
    height_hu: float = 180.0
    is_symmetry_mirror: bool = False
    show_yaw_arrow: bool = True


def _sample_z_clamped(field: HeightField, x: float, y: float) -> float:
    hw = field.world_width_hu * 0.5
    hh = field.world_height_hu * 0.5
    return float(field.sample_world(max(-hw, min(hw, float(x))), max(-hh, min(hh, float(y)))))


def starter_boxes_from_records(records: Sequence[Any]) -> tuple[PickableBox3D, ...]:
    """Convert resolved starter building records (duck-typed) into pure ``PickableBox3D`` entries."""

    out: list[PickableBox3D] = []
    for rec in records:
        faction = rec.faction if isinstance(rec.faction, Faction) else Faction(str(rec.faction))
        kind = rec.kind if isinstance(rec.kind, StarterBuildingKind) else StarterBuildingKind(str(rec.kind))
        bid = str(getattr(rec, "building_id", "") or starter_building_id(faction, kind))
        length_hu, width_hu, height_hu = STARTER_BUILDING_BOX_DIMS_HU[kind]
        rgb = (_BE_BOX_RGB if kind is StarterBuildingKind.COMMANDER else _BE_ACCENT_RGB) if faction is Faction.BE else (
            _NF_BOX_RGB if kind is StarterBuildingKind.COMMANDER else _NF_ACCENT_RGB
        )
        out.append(PickableBox3D(
            selection=Selection.starter_building(bid), building_id=bid, faction=faction, kind=kind,
            label=starter_building_label(faction, kind), x=float(rec.x), y=float(rec.y), z=float(rec.z),
            yaw_degrees=float(rec.yaw_degrees) % 360.0, z_offset_hu=float(getattr(rec, "z_offset_hu", 0.0)),
            half_length_hu=length_hu * 0.5, half_width_hu=width_hu * 0.5, height_hu=height_hu, rgb=rgb,
            model_path=str(rec.model_path) if getattr(rec, "model_path", None) else None,
            is_overridden=bool(getattr(rec, "is_overridden", False)),
            auto_x=float(getattr(rec, "auto_x", rec.x)), auto_y=float(getattr(rec, "auto_y", rec.y)),
            auto_yaw_degrees=float(getattr(rec, "auto_yaw_degrees", rec.yaw_degrees)) % 360.0,
        ))
    return tuple(out)


def _ray_obb_distance(
    origin_world: np.ndarray,
    direction_world: np.ndarray,
    box: PickableBox3D,
    *,
    z_scale: float = 1.0,
    pad_xy_hu: float = 18.0,
    pad_z_hu: float = 14.0,
) -> float | None:
    """Exact slab intersection between a world ray and one yaw-rotated OBB in Z-scaled space."""

    zs = max(0.05, float(z_scale))
    # Work in unscaled HU coordinates so horizontal and vertical extents stay exact.
    ro = np.array([float(origin_world[0]), float(origin_world[1]), float(origin_world[2]) / zs], dtype=np.float64)
    rd = np.array([float(direction_world[0]), float(direction_world[1]), float(direction_world[2]) / zs], dtype=np.float64)
    yaw_rad = math.radians(float(box.yaw_degrees))
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)

    rx = ro[0] - float(box.x)
    ry = ro[1] - float(box.y)
    rz = ro[2] - float(box.z)

    lo_x = rx * c + ry * s
    lo_y = -rx * s + ry * c
    lo_z = rz
    ld_x = rd[0] * c + rd[1] * s
    ld_y = -rd[0] * s + rd[1] * c
    ld_z = rd[2]

    hl = float(box.half_length_hu) + float(pad_xy_hu)
    hw = float(box.half_width_hu) + float(pad_xy_hu)
    h_min = -float(pad_z_hu)
    h_max = float(box.height_hu) + float(pad_z_hu)

    t_min = 0.0
    t_max = math.inf
    for lo, ld, b_lo, b_hi in (
        (lo_x, ld_x, -hl, hl),
        (lo_y, ld_y, -hw, hw),
        (lo_z, ld_z, h_min, h_max),
    ):
        if abs(ld) < 1e-9:
            if lo < b_lo or lo > b_hi:
                return None
        else:
            t1 = (b_lo - lo) / ld
            t2 = (b_hi - lo) / ld
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_max < t_min:
                return None
    if t_max < 0.0:
        return None
    t_hit = t_min if t_min >= 0.0 else t_max
    # Convert parametric distance back to the caller's ray-direction units (camera ray length).
    hit_scaled = np.array([ro[0] + rd[0] * t_hit, ro[1] + rd[1] * t_hit, (ro[2] + rd[2] * t_hit) * zs], dtype=np.float64)
    return float((hit_scaled - np.asarray(origin_world, dtype=np.float64)) @ np.asarray(direction_world, dtype=np.float64))


def pick_box_ray(
    origin: np.ndarray,
    direction: np.ndarray,
    boxes: Sequence[PickableBox3D],
    *,
    z_scale: float = 1.0,
    max_distance: float = math.inf,
) -> PickableBox3D | None:
    """Return the closest ``PickableBox3D`` hit by ``(origin, direction)`` within ``max_distance``."""

    best: PickableBox3D | None = None
    best_dist = float(max_distance) + 64.0
    for box in boxes:
        dist = _ray_obb_distance(origin, direction, box, z_scale=z_scale)
        if dist is not None and 0.0 <= dist <= best_dist:
            best_dist = dist
            best = box
    return best


def _append_beam_segment(
    chunks: list[np.ndarray],
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    half_thick: float,
    rgb: tuple[float, float, float],
) -> None:
    """Append a 4-sided 3D beam prism between ``p0`` and ``p1`` (9-float ColoredMesh format)."""

    ax, ay, az = float(p0[0]), float(p0[1]), float(p0[2])
    bx, by, bz = float(p1[0]), float(p1[1]), float(p1[2])
    dx, dy, dz = bx - ax, by - ay, bz - az
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length < 1e-4:
        return
    ux, uy, uz = dx / length, dy / length, dz / length
    # Choose stable perpendicular basis (u, v, w)
    if abs(uz) < 0.9:
        vx, vy, vz = -uy, ux, 0.0
    else:
        vx, vy, vz = 1.0, 0.0, 0.0
    vn = math.sqrt(vx * vx + vy * vy + vz * vz) or 1.0
    vx, vy, vz = vx / vn, vy / vn, vz / vn
    wx = uy * vz - uz * vy
    wy = uz * vx - ux * vz
    wz = ux * vy - uy * vx

    t = float(half_thick)
    offsets = (
        (-t * vx - t * wx, -t * vy - t * wy, -t * vz - t * wz),
        (t * vx - t * wx, t * vy - t * wy, t * vz - t * wz),
        (t * vx + t * wx, t * vy + t * wy, t * vz + t * wz),
        (-t * vx + t * wx, -t * vy + t * wy, -t * vz + t * wz),
    )
    a_ring = [(ax + ox, ay + oy, az + oz) for ox, oy, oz in offsets]
    b_ring = [(bx + ox, by + oy, bz + oz) for ox, oy, oz in offsets]
    normals = ((-wx, -wy, -wz), (vx, vy, vz), (wx, wy, wz), (-vx, -vy, -vz))
    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])

    verts: list[tuple[float, float, float, float, float, float, float, float, float]] = []
    for side in range(4):
        nxt = (side + 1) % 4
        nx, ny, nz = normals[side]
        a0, a1 = a_ring[side], a_ring[nxt]
        b0, b1 = b_ring[side], b_ring[nxt]
        for pt in (a0, a1, b1, a0, b1, b0):
            verts.append((pt[0], pt[1], pt[2], nx, ny, nz, r, g, b))
    chunks.append(np.asarray(verts, dtype=np.float32))


def _append_yaw_rotated_box(
    chunks: list[np.ndarray],
    x: float,
    y: float,
    z: float,
    yaw_degrees: float,
    half_length: float,
    half_width: float,
    height: float,
    rgb: tuple[float, float, float],
) -> None:
    """Append a solid yaw-rotated 3D box grounded at ``z`` (used for no-game-dir scale fallback)."""

    yaw_rad = math.radians(float(yaw_degrees))
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    hl, hw, h = float(half_length), float(half_width), float(height)
    local_corners = (
        (-hl, -hw, 0.0), (hl, -hw, 0.0), (hl, hw, 0.0), (-hl, hw, 0.0),
        (-hl, -hw, h), (hl, -hw, h), (hl, hw, h), (-hl, hw, h),
    )
    pts = [
        (float(x) + lx * c - ly * s, float(y) + lx * s + ly * c, float(z) + lz)
        for lx, ly, lz in local_corners
    ]
    faces = (
        ((4, 5, 6, 7), (0.0, 0.0, 1.0), 1.0),
        ((0, 3, 2, 1), (0.0, 0.0, -1.0), 0.72),
        ((1, 2, 6, 5), (c, s, 0.0), 0.90),
        ((3, 0, 4, 7), (-c, -s, 0.0), 0.76),
        ((2, 3, 7, 6), (-s, c, 0.0), 0.86),
        ((0, 1, 5, 4), (s, -c, 0.0), 0.80),
    )
    verts: list[tuple[float, float, float, float, float, float, float, float, float]] = []
    for (i0, i1, i2, i3), (nx, ny, nz), shade in faces:
        r = min(1.0, float(rgb[0]) * shade)
        g = min(1.0, float(rgb[1]) * shade)
        b = min(1.0, float(rgb[2]) * shade)
        for idx in (i0, i1, i2, i0, i2, i3):
            px, py, pz = pts[idx]
            verts.append((px, py, pz, nx, ny, nz, r, g, b))
    chunks.append(np.asarray(verts, dtype=np.float32))


def build_starter_scale_boxes_mesh(boxes: Sequence[PickableBox3D]) -> ColoredMesh:
    """Build exact yaw-rotated fallback scale boxes for all active starter buildings (no-VPK mode)."""

    chunks: list[np.ndarray] = []
    for box in boxes:
        _append_yaw_rotated_box(chunks, box.x, box.y, box.z, box.yaw_degrees, box.half_length_hu, box.half_width_hu, box.height_hu, box.rgb)
        yaw_rad = math.radians(box.yaw_degrees)
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        _append_beam_segment(
            chunks,
            (box.x + fx * (box.half_length_hu * 0.6), box.y + fy * (box.half_length_hu * 0.6), box.z + box.height_hu * 0.55),
            (box.x + fx * (box.half_length_hu + 26.0), box.y + fy * (box.half_length_hu + 26.0), box.z + box.height_hu * 0.55),
            10.0, _YAW_ARROW_RGB,
        )
    if not chunks:
        return ColoredMesh(np.empty((0, 9), dtype=np.float32), 0)
    merged = np.concatenate(chunks, axis=0)
    return ColoredMesh(merged, int(merged.shape[0]))


def build_obb_wireframe_mesh(
    items: Sequence[PickableBox3D | GhostInstance3D],
    *,
    line_thickness_hu: float = 9.0,
    include_yaw_arrow: bool = True,
    override_rgb: tuple[float, float, float] | None = None,
) -> ColoredMesh:
    """Build crisp 3D oriented bounding box cages + forward yaw arrows for selection or ghosts."""

    chunks: list[np.ndarray] = []
    edges = (
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    for item in items:
        x, y, z = float(item.x), float(item.y), float(item.z)
        yaw = float(item.yaw_degrees)
        hl = float(item.half_length_hu) + 10.0
        hw = float(item.half_width_hu) + 10.0
        h = float(item.height_hu) + 12.0
        if override_rgb is not None:
            rgb = override_rgb
        elif isinstance(item, GhostInstance3D):
            rgb = item.tint_rgb
        else:
            rgb = _SELECT_TEAL_RGB
        yaw_rad = math.radians(yaw)
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        corners = [
            (x + lx * c - ly * s, y + lx * s + ly * c, z + lz)
            for lx, ly, lz in (
                (-hl, -hw, 4.0), (hl, -hw, 4.0), (hl, hw, 4.0), (-hl, hw, 4.0),
                (-hl, -hw, h), (hl, -hw, h), (hl, hw, h), (-hl, hw, h),
            )
        ]
        thick = max(2.0, float(line_thickness_hu))
        for i0, i1 in edges:
            _append_beam_segment(chunks, corners[i0], corners[i1], thick, rgb)
        show_arrow = include_yaw_arrow and (item.show_yaw_arrow if isinstance(item, GhostInstance3D) else True)
        if show_arrow:
            fx, fy = c, s
            rx, ry = -s, c
            arrow_z = z + max(36.0, min(h * 0.45, 92.0))
            base_pt = (x + fx * (hl * 0.35), y + fy * (hl * 0.35), arrow_z)
            tip_len = max(120.0, hl * 0.85)
            tip_pt = (x + fx * (hl + tip_len), y + fy * (hl + tip_len), arrow_z)
            wing_back = hl + tip_len * 0.58
            wing_span = max(46.0, hw * 0.32)
            wing_l = (x + fx * wing_back + rx * wing_span, y + fy * wing_back + ry * wing_span, arrow_z)
            wing_r = (x + fx * wing_back - rx * wing_span, y + fy * wing_back - ry * wing_span, arrow_z)
            _append_beam_segment(chunks, base_pt, tip_pt, thick * 1.15, _YAW_ARROW_RGB)
            _append_beam_segment(chunks, tip_pt, wing_l, thick * 1.05, _YAW_ARROW_RGB)
            _append_beam_segment(chunks, tip_pt, wing_r, thick * 1.05, _YAW_ARROW_RGB)
    if not chunks:
        return ColoredMesh(np.empty((0, 9), dtype=np.float32), 0)
    merged = np.concatenate(chunks, axis=0)
    return ColoredMesh(merged, int(merged.shape[0]))


def build_starter_drag_ghosts(
    box: PickableBox3D,
    dest_xy: Point2D,
    field: HeightField,
    *,
    state: ProjectState,
    symmetry_mode: SymmetryMode,
    yaw_override: float | None = None,
    z_offset_override: float | None = None,
    partner_model_path: str | None = None,
) -> tuple[GhostInstance3D, ...]:
    """Compute grounded primary + symmetric partner ``GhostInstance3D`` poses for live 3D drag/rotate."""

    yaw = float(yaw_override if yaw_override is not None else box.yaw_degrees) % 360.0
    z_off = float(z_offset_override if z_offset_override is not None else box.z_offset_hu)
    gz = _sample_z_clamped(field, dest_xy.x, dest_xy.y)
    # Match NF commander hover height (+104 HU) when moving NF CV
    nf_cv_lift = 104.0 if (box.faction is Faction.NF and box.kind is StarterBuildingKind.COMMANDER) else 0.0
    primary = GhostInstance3D(
        model_path=box.model_path, x=float(dest_xy.x), y=float(dest_xy.y), z=gz + nf_cv_lift + z_off,
        yaw_degrees=yaw, tint_rgb=_SELECT_TEAL_RGB, alpha=0.58,
        half_length_hu=box.half_length_hu, half_width_hu=box.half_width_hu, height_hu=box.height_hu,
        is_symmetry_mirror=False,
    )
    ghosts: list[GhostInstance3D] = [primary]
    sub = starter_symmetry_submode(symmetry_mode, state.be_base, state.nf_base)
    if sub is not None:
        m_pt = symmetric_point(dest_xy, sub)
        if m_pt is not None:
            m_yaw = symmetric_yaw(yaw, sub)
            m_gz = _sample_z_clamped(field, m_pt.x, m_pt.y)
            partner_fac = Faction.NF if box.faction is Faction.BE else Faction.BE
            partner_lift = 104.0 if (partner_fac is Faction.NF and box.kind is StarterBuildingKind.COMMANDER) else 0.0
            ghosts.append(GhostInstance3D(
                model_path=partner_model_path or box.model_path, x=float(m_pt.x), y=float(m_pt.y),
                z=m_gz + partner_lift + z_off, yaw_degrees=m_yaw, tint_rgb=_MIRROR_TEAL_RGB, alpha=0.48,
                half_length_hu=box.half_length_hu, half_width_hu=box.half_width_hu, height_hu=box.height_hu,
                is_symmetry_mirror=True,
            ))
    return tuple(ghosts)


def build_prop_placement_ghosts(
    model_path: str | None,
    world_xy: Point2D,
    yaw_degrees: float,
    z_offset_hu: float,
    field: HeightField,
    *,
    symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    half_length_hu: float = 96.0,
    half_width_hu: float = 96.0,
    height_hu: float = 180.0,
    scale: float = 1.0,
    skin: int = 0,
    tint_rgb: tuple[float, float, float] = _PROP_GHOST_RGB,
    grounding_fn: Callable[[float, float, float], tuple[float, float, float, float]] | None = None,
) -> tuple[GhostInstance3D, ...]:
    """Compute grounded primary + symmetric ``GhostInstance3D`` poses for live 3D prop placement (AP 11)."""

    def _pose(px: float, py: float, raw_yaw: float) -> tuple[float, float, float, float]:
        if grounding_fn is not None:
            return grounding_fn(px, py, raw_yaw)
        return _sample_z_clamped(field, px, py) + float(z_offset_hu), float(raw_yaw) % 360.0, 0.0, 0.0

    pz, pyaw, ppitch, proll = _pose(float(world_xy.x), float(world_xy.y), float(yaw_degrees) % 360.0)
    ghosts = [GhostInstance3D(
        model_path=model_path, x=float(world_xy.x), y=float(world_xy.y), z=pz,
        yaw_degrees=pyaw, scale=float(scale), pitch_degrees=ppitch, roll_degrees=proll,
        skin=int(skin), tint_rgb=tint_rgb, alpha=0.56,
        half_length_hu=float(half_length_hu), half_width_hu=float(half_width_hu), height_hu=float(height_hu),
        is_symmetry_mirror=False, show_yaw_arrow=True,
    )]
    dim = (tint_rgb[0] * 0.78, tint_rgb[1] * 0.78, tint_rgb[2] * 0.78)
    for mp, myaw in symmetric_transforms(world_xy, float(yaw_degrees) % 360.0, symmetry_mode):
        mz, m_yaw, mpitch, mroll = _pose(float(mp.x), float(mp.y), myaw)
        ghosts.append(GhostInstance3D(
            model_path=model_path, x=float(mp.x), y=float(mp.y), z=mz,
            yaw_degrees=m_yaw, scale=float(scale), pitch_degrees=mpitch, roll_degrees=mroll,
            skin=int(skin), tint_rgb=dim, alpha=0.45,
            half_length_hu=float(half_length_hu), half_width_hu=float(half_width_hu), height_hu=float(height_hu),
            is_symmetry_mirror=True, show_yaw_arrow=True,
        ))
    return tuple(ghosts)


class GhostGizmoController3D:
    """Shared 3D ghost & starter-building gizmo controller delegated from ``TerrainViewport3D``."""

    def __init__(self) -> None:
        self._starter_boxes: tuple[PickableBox3D, ...] = ()
        self._starter_by_id: dict[str, PickableBox3D] = {}
        self._active_ghosts: tuple[GhostInstance3D, ...] = ()
        self._live_yaw_preview: tuple[str, float] | None = None
        self._live_z_preview: tuple[str, float] | None = None

    @property
    def starter_boxes(self) -> tuple[PickableBox3D, ...]:
        return self._starter_boxes

    @property
    def active_ghosts(self) -> tuple[GhostInstance3D, ...]:
        return self._active_ghosts

    def set_starter_records(self, records: Sequence[Any]) -> tuple[PickableBox3D, ...]:
        boxes = starter_boxes_from_records(records)
        self._starter_boxes = boxes
        self._starter_by_id = {box.building_id: box for box in boxes}
        return boxes

    def starter_box(self, building_id: str) -> PickableBox3D | None:
        return self._starter_by_id.get(building_id)

    def clear_ghosts(self) -> None:
        self._active_ghosts = ()

    def clear_live_previews(self) -> None:
        self._live_yaw_preview = None
        self._live_z_preview = None

    def set_active_ghosts(self, ghosts: Sequence[GhostInstance3D]) -> None:
        self._active_ghosts = tuple(ghosts)

    def pick_starter_3d(
        self,
        origin: np.ndarray,
        direction: np.ndarray,
        *,
        z_scale: float = 1.0,
        max_distance: float = math.inf,
    ) -> Selection | None:
        hit = pick_box_ray(origin, direction, self._starter_boxes, z_scale=z_scale, max_distance=max_distance)
        return hit.selection if hit is not None else None

    def _partner_model_path(self, box: PickableBox3D) -> str | None:
        other_fac = Faction.NF if box.faction is Faction.BE else Faction.BE
        partner = self._starter_by_id.get(starter_building_id(other_fac, box.kind))
        return partner.model_path if partner is not None else box.model_path

    def _build_prop_ghosts_overlay(
        self,
        viewport: Any,
        field: HeightField,
        target_xy: Point2D,
        *,
        kind_id: str,
        variant: int,
        yaw_degrees: float,
        z_offset_hu: float,
        model_path: str | None,
        symmetry_mode: SymmetryMode,
        scale: float = 1.0,
        tint_rgb: tuple[float, float, float] = _PROP_GHOST_RGB,
        line_thickness_hu: float = 7.0,
    ) -> ColoredMesh | None:
        """Populate active StudioMDL prop ghosts; return wireframe BBox only while mesh is unavailable."""

        sc = max(0.25, float(scale))
        ctx = viewport._ghost_prefetcher.resolve_ghost_context(
            viewport.controller.draft_state,
            field,
            viewport.canvas._game_dir,
            viewport.canvas,
            kind_id=kind_id,
            variant=variant,
            z_offset_hu=z_offset_hu,
            model_path=model_path,
        )
        hl, hw, h = prop_ghost_box_dims(kind_id, ctx.bounds, fallback_radius_hu=ctx.footprint_radius_hu)
        ghosts = build_prop_placement_ghosts(
            ctx.model_path,
            target_xy,
            yaw_degrees,
            z_offset_hu,
            field,
            symmetry_mode=symmetry_mode,
            half_length_hu=hl * sc,
            half_width_hu=hw * sc,
            height_hu=h * sc,
            scale=sc,
            skin=ctx.skin,
            tint_rgb=tint_rgb,
            grounding_fn=ctx.grounding_fn,
        )
        self._active_ghosts = ghosts
        if ctx.mesh_ready:
            return None
        viewport._ghost_prefetcher.request_prefetch(viewport.canvas._game_dir, ctx.model_path, ctx.skin)
        return build_obb_wireframe_mesh(ghosts, line_thickness_hu=line_thickness_hu)

    def build_drag_overlay(
        self,
        viewport: Any,
        field: HeightField,
        sel: Selection,
        dest_xy: Point2D,
    ) -> ColoredMesh | None:
        """Build 3D drag overlay mesh + GPU ghosts for starter buildings, structures, or props."""

        self._active_ghosts = ()
        if sel.kind is SelectionKind.STARTER_BUILDING:
            box = self._starter_by_id.get(sel.object_id)
            if box is None:
                return None
            ghosts = build_starter_drag_ghosts(
                box,
                dest_xy,
                field,
                state=viewport.controller.draft_state,
                symmetry_mode=viewport.symmetry_mode,
                partner_model_path=self._partner_model_path(box),
            )
            self._active_ghosts = ghosts
            return build_obb_wireframe_mesh(ghosts, line_thickness_hu=9.0)
        if sel.kind is SelectionKind.PROP:
            try:
                prop = viewport.controller.prop(sel.object_id)
            except StopIteration:
                return build_brush_ring_mesh(
                    field, ((dest_xy.x, dest_xy.y, 180.0, (0.42, 0.92, 0.84)),), z_scale=viewport.canvas.z_scale
                )
            return self._build_prop_ghosts_overlay(
                viewport,
                field,
                dest_xy,
                kind_id=prop.kind_id,
                variant=prop.variant,
                yaw_degrees=prop.yaw_degrees,
                z_offset_hu=prop.z_offset_hu,
                model_path=getattr(prop, "model_path", None),
                symmetry_mode=SymmetryMode.OFF,
                tint_rgb=(0.42, 0.92, 0.84),
                line_thickness_hu=7.5,
            )
        if sel.kind is SelectionKind.STRUCTURE:
            try:
                st_item = viewport.controller.structure(sel.object_id)
            except StopIteration:
                st_item = None
            if st_item is not None:
                moved = replace(st_item, x=dest_xy.x, y=dest_xy.y)
                state = viewport.controller.draft_state
                ghosts = mirror_structures(
                    moved, viewport.symmetry_mode, be_base=state.be_base, nf_base=state.nf_base,
                )
                return build_structure_ghost_mesh(ghosts, field, water_level_hu=viewport._terrain.water_level_hu)
        return build_brush_ring_mesh(
            field, ((dest_xy.x, dest_xy.y, 460.0, (0.42, 0.92, 0.84)),), z_scale=viewport.canvas.z_scale
        )

    def build_selection_overlay(self, viewport: Any, field: HeightField) -> ColoredMesh | None:
        """Build 3D selection overlay mesh + live ghosts for starter buildings, props, and prop zones."""

        self._active_ghosts = ()
        sel = viewport.selection
        if sel is not None and sel.kind is SelectionKind.STARTER_BUILDING:
            box = self._starter_by_id.get(sel.object_id)
            if box is not None:
                yaw_ov = (
                    self._live_yaw_preview[1]
                    if (self._live_yaw_preview is not None and self._live_yaw_preview[0] == sel.object_id)
                    else None
                )
                z_ov = (
                    self._live_z_preview[1]
                    if (self._live_z_preview is not None and self._live_z_preview[0] == sel.object_id)
                    else None
                )
                if yaw_ov is not None or z_ov is not None:
                    ghosts = build_starter_drag_ghosts(
                        box,
                        Point2D(box.x, box.y),
                        field,
                        state=viewport.controller.draft_state,
                        symmetry_mode=viewport.symmetry_mode,
                        yaw_override=yaw_ov,
                        z_offset_override=z_ov,
                        partner_model_path=self._partner_model_path(box),
                    )
                    self._active_ghosts = ghosts
                    return build_obb_wireframe_mesh(ghosts, line_thickness_hu=9.0)
                return build_obb_wireframe_mesh(
                    (box,), line_thickness_hu=3.8, include_yaw_arrow=False, override_rgb=(0.38, 0.66, 0.95)
                )
        sel_props = viewport._selected_props_3d()
        if sel_props:
            # Single selected prop uses the sleek 3D Transform Gizmo directly (no clunky floor donut/stick).
            if len(sel_props) == 1:
                return None
            rings = []
            for psel in sel_props:
                try:
                    sel_prop = viewport.controller.prop(psel.object_id)
                    r = max(120.0, viewport._PROP_RADIUS.get(sel_prop.kind_id, 110.0) * 1.05)
                    rings.append((sel_prop.x, sel_prop.y, r, (0.38, 0.66, 0.95)))
                except StopIteration:
                    continue
            if rings:
                return build_brush_ring_mesh(field, tuple(rings), z_scale=viewport.canvas.z_scale)
        if sel is not None and sel.kind is SelectionKind.PROP_ZONE:
            zone = next(
                (z for z in viewport.controller.draft_state.prop_zones if z.zone_id == sel.object_id),
                None,
            )
            if zone is not None and len(zone.points) >= 3:
                pts = tuple((p.x, p.y) for p in zone.points) + ((zone.points[0].x, zone.points[0].y),)
                return build_polyline_ribbon_mesh(
                    field, pts, prop_zone_rgb(zone.kind), half_width_hu=42.0, z_offset_hu=30.0
                )
        if sel is not None and sel.kind is SelectionKind.MAP_ZONE:
            from core import map_zone_spec

            mzone = next(
                (z for z in viewport.controller.draft_state.map_zones if z.zone_id == sel.object_id),
                None,
            )
            if mzone is not None and len(mzone.points) >= 3:
                pts = tuple((p.x, p.y) for p in mzone.points) + ((mzone.points[0].x, mzone.points[0].y),)
                return build_polyline_ribbon_mesh(
                    field, pts, map_zone_spec(mzone.kind).color_rgb, half_width_hu=44.0, z_offset_hu=32.0
                )
        return None

    def build_hover_overlay(
        self,
        viewport: Any,
        field: HeightField,
        hover: Point2D,
        snapped: Point2D,
    ) -> tuple[bool, ColoredMesh | None]:
        """Build 3D hover overlays for Prop, Structure, and Select/Delete targets (shared with AP 11).

        Returns ``(handled, mesh)`` so ``TerrainViewport3D._refresh_tool_overlay`` stays thin.
        """

        tool = viewport.current_tool
        if tool is EditorTool.PROP:
            pmode = viewport.tool_options_bar.prop_tool_mode
            if pmode in (PropToolMode.SPRAY, PropToolMode.ERASE):
                r = viewport.tool_options_bar.prop_brush_radius_hu
                rgb = (0.36, 0.88, 0.48) if pmode is PropToolMode.SPRAY else (0.98, 0.36, 0.36)
                dim = (rgb[0] * 0.7, rgb[1] * 0.7, rgb[2] * 0.7)
                rings = [(hover.x, hover.y, r, rgb)]
                for mp in symmetric_points(hover, viewport.symmetry_mode):
                    rings.append((mp.x, mp.y, r, dim))
                return True, build_brush_ring_mesh(
                    field, tuple(rings), min_z_hu=viewport._terrain.water_level_hu, z_scale=viewport.canvas.z_scale
                )
            if pmode is PropToolMode.ZONE:
                return True, build_prop_zone_overlay_mesh(
                    field,
                    prop_zones=viewport.controller.draft_state.prop_zones,
                    draft_points=viewport._prop_zone_points,
                    hover=hover,
                    zone_kind=viewport.tool_options_bar.prop_zone_kind,
                    symmetry_mode=viewport.symmetry_mode,
                    z_scale=viewport.canvas.z_scale,
                )
            return True, self._build_prop_ghosts_overlay(
                viewport,
                field,
                snapped,
                kind_id=viewport.tool_options_bar.prop_kind_id,
                variant=viewport.tool_options_bar.prop_variant,
                yaw_degrees=viewport.tool_options_bar.prop_yaw_degrees,
                z_offset_hu=viewport.tool_options_bar.prop_z_offset_hu,
                model_path=viewport.tool_options_bar.prop_model_path,
                symmetry_mode=viewport.symmetry_mode,
                tint_rgb=_PROP_GHOST_RGB,
                line_thickness_hu=7.0,
            )

        if tool is EditorTool.STRUCTURE:
            primary = create_structure(
                "__preview__",
                viewport.tool_options_bar.structure_kind,
                snapped.x,
                snapped.y,
                yaw_degrees=viewport.tool_options_bar.structure_yaw_degrees,
                length_hu=viewport.tool_options_bar.structure_length_hu,
                width_hu=viewport.tool_options_bar.structure_width_hu,
                height_hu=viewport.tool_options_bar.structure_height_hu,
            )
            ghosts = mirror_structures(primary, viewport.symmetry_mode)
            return True, build_structure_ghost_mesh(
                ghosts, field, water_level_hu=viewport._terrain.water_level_hu
            )

        if tool in (EditorTool.DELETE, EditorTool.SELECT) and viewport._hover_selection is not None:
            hsel = viewport._hover_selection
            rgb = (1.0, 0.34, 0.34) if tool is EditorTool.DELETE else (0.42, 0.92, 0.84)
            if hsel.kind is SelectionKind.STARTER_BUILDING:
                box = self._starter_by_id.get(hsel.object_id)
                if box is not None:
                    return True, build_obb_wireframe_mesh(
                        (box,), line_thickness_hu=8.0, override_rgb=rgb
                    )
                return True, None
            radius = 440.0
            if hsel.kind is SelectionKind.PROP:
                try:
                    prop = viewport.controller.prop(hsel.object_id)
                    radius = max(180.0, viewport._PROP_RADIUS[prop.kind_id] * 1.2)
                except StopIteration:
                    return True, None
            return True, build_brush_ring_mesh(
                field, ((hover.x, hover.y, radius, rgb),), z_scale=viewport.canvas.z_scale
            )
        return False, None

    def commit_starter_move(self, viewport: Any, building_id: str, dx: float, dy: float) -> bool:
        """Persist a 3D drag move of one starter building with active symmetry sync."""

        box = self._starter_by_id.get(building_id)
        if box is None:
            return False
        new_x = box.x + float(dx)
        new_y = box.y + float(dy)
        return viewport._try(
            lambda: viewport.controller.update_starter_building(
                box.faction,
                box.kind,
                x=new_x,
                y=new_y,
                yaw_degrees=box.yaw_degrees,
                z_offset_hu=box.z_offset_hu,
                symmetry_mode=viewport.symmetry_mode,
            )
        )

    def nudge_selected_yaw(self, viewport: Any, delta_degrees: float) -> bool:
        """Rotate the selected starter building by ``delta_degrees`` (e.g. ``[`` / ``]`` ±15°)."""

        sel = viewport.selection
        if sel is None or sel.kind is not SelectionKind.STARTER_BUILDING:
            return False
        box = self._starter_by_id.get(sel.object_id)
        if box is None:
            return False
        new_yaw = (float(box.yaw_degrees) + float(delta_degrees)) % 360.0
        ok = viewport._try(
            lambda: viewport.controller.update_starter_building(
                box.faction,
                box.kind,
                x=box.x if box.is_overridden else None,
                y=box.y if box.is_overridden else None,
                yaw_degrees=new_yaw,
                z_offset_hu=box.z_offset_hu,
                symmetry_mode=viewport.symmetry_mode,
            )
        )
        if ok:
            viewport._emit_status(f"Rotated {box.label} to {new_yaw:.0f}°. Ctrl+Z undoes.")
        return ok

    def handle_yaw_preview(self, viewport: Any, yaw_degrees: float) -> None:
        sel = viewport.selection
        if sel is None or sel.kind is not SelectionKind.STARTER_BUILDING:
            return
        self._live_yaw_preview = (sel.object_id, float(yaw_degrees) % 360.0)
        viewport._refresh_tool_overlay()

    def handle_yaw_commit(self, viewport: Any, yaw_degrees: float) -> None:
        self._live_yaw_preview = None
        sel = viewport.selection
        if sel is None or sel.kind is not SelectionKind.STARTER_BUILDING:
            return
        box = self._starter_by_id.get(sel.object_id)
        if box is None:
            return
        new_yaw = float(yaw_degrees) % 360.0
        if viewport._try(
            lambda: viewport.controller.update_starter_building(
                box.faction,
                box.kind,
                yaw_degrees=new_yaw,
                symmetry_mode=viewport.symmetry_mode,
            )
        ):
            viewport._emit_status(f"Rotated {box.label} to {new_yaw:.0f}°. Ctrl+Z undoes.")

    def handle_z_offset_preview(self, viewport: Any, z_offset_hu: float) -> None:
        sel = viewport.selection
        if sel is None or sel.kind is not SelectionKind.STARTER_BUILDING:
            return
        self._live_z_preview = (sel.object_id, float(z_offset_hu))
        viewport._refresh_tool_overlay()

    def handle_z_offset_commit(self, viewport: Any, z_offset_hu: float) -> None:
        self._live_z_preview = None
        sel = viewport.selection
        if sel is None or sel.kind is not SelectionKind.STARTER_BUILDING:
            return
        box = self._starter_by_id.get(sel.object_id)
        if box is None:
            return
        if viewport._try(
            lambda: viewport.controller.update_starter_building(
                box.faction,
                box.kind,
                z_offset_hu=float(z_offset_hu),
                symmetry_mode=viewport.symmetry_mode,
            )
        ):
            viewport._emit_status(f"Set {box.label} Z offset to {z_offset_hu:+.0f} HU. Ctrl+Z undoes.")

    def handle_reset_selected(self, viewport: Any) -> None:
        self.clear_live_previews()
        sel = viewport.selection
        if sel is None or sel.kind is not SelectionKind.STARTER_BUILDING:
            return
        try:
            fac, kind = parse_starter_building_id(sel.object_id)
        except ValueError:
            return
        if viewport._try(
            lambda: viewport.controller.reset_starter_building(
                fac, kind, symmetry_mode=viewport.symmetry_mode
            )
        ):
            viewport._emit_status(f"Reset {starter_building_label(fac, kind)} to auto-layout. Ctrl+Z undoes.")

    def handle_reset_base_buildings(self, viewport: Any, faction: Faction | None = None) -> None:
        self.clear_live_previews()
        target = faction
        if target is None and viewport.selection is not None and viewport.selection.kind is SelectionKind.BASE:
            try:
                target = Faction(viewport.selection.object_id)
            except ValueError:
                target = None
        if viewport._try(
            lambda: viewport.controller.reset_starter_buildings(
                faction=target, symmetry_mode=viewport.symmetry_mode
            )
        ):
            scope = f"{target.value} starter buildings" if target is not None else "all starter buildings"
            viewport._emit_status(f"Reset {scope} to auto-layout. Ctrl+Z undoes.")


__all__ = [
    "GhostGizmoController3D",
    "GhostInstance3D",
    "PROP_FALLBACK_BOX_DIMS_HU",
    "PickableBox3D",
    "build_obb_wireframe_mesh",
    "build_prop_placement_ghosts",
    "build_starter_drag_ghosts",
    "build_starter_scale_boxes_mesh",
    "group_ghosts_for_render",
    "pick_box_ray",
    "prop_ghost_box_dims",
    "starter_boxes_from_records",
]
