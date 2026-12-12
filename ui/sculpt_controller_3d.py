"""3D sculpt gesture controller and brush-overlay builders extracted from ``ui/viewport_3d.py``.

Owns both:
- :class:`SculptController3D` — procedural 3D terrain sculpt gesture state, live preview
  throttling, stroke building, context-bar formatting, and 3D brush/ramp overlay meshes.
- :class:`VmfSculptSession3D` — VMF-overlay displacement sculpt session state and 3D
  surface brush/block-box overlay mesh builders.

Imports zero ``source.*`` or ``tools.*`` modules.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import math
import time
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from core import (
    HeightField,
    Point2D,
    ProjectState,
    SculptFalloff,
    SculptKind,
    SculptStroke,
    TerrainResult,
    apply_sculpt_strokes,
    measure_ramp_metrics_on_field,
    plateau_target_height_hu,
    symmetric_points,
    symmetric_polylines,
)
from core.scene import SceneBackend
from core.terrain.sculpt_incremental import IncrementalSculptSession

from .map_layers import MapOverlayFlags, SymmetryMode, probe_terrain_at
from .mesh_3d import ColoredMesh, build_brush_ring_mesh, build_polyline_ribbon_mesh
from .prop_brush_tool import (
    build_sculpt_strokes_symmetric,
    prop_zone_rgb,
    ramp_grade_label,
    ramp_grade_rgb,
)
from .tools import EditorTool, Selection, SelectionKind


SCULPT_BRUSH_COLORS_RGB: dict[SculptKind, tuple[float, float, float]] = {
    SculptKind.RAISE: (0.96, 0.64, 0.30),
    SculptKind.LOWER: (1.0, 0.42, 0.42),
    SculptKind.FLATTEN: (0.38, 0.78, 0.96),
    SculptKind.SMOOTH: (0.56, 0.90, 0.48),
    SculptKind.PLATEAU: (0.72, 0.57, 1.0),
    SculptKind.RAMP: (0.27, 0.83, 0.51),
    SculptKind.ROUGHEN: (0.91, 0.72, 0.43),
    SculptKind.CLIFF: (0.85, 0.47, 0.34),
}

_SCULPT_MODE_VERBS: dict[SculptKind, str] = {
    SculptKind.RAISE: "raise",
    SculptKind.LOWER: "lower",
    SculptKind.FLATTEN: "flatten",
    SculptKind.SMOOTH: "smooth",
    SculptKind.PLATEAU: "build a flat plateau on",
    SculptKind.ROUGHEN: "add micro-relief to",
    SculptKind.CLIFF: "carve a cliff escarpment along",
}


def compute_strokes_aabb(
    strokes: Sequence[SculptStroke],
    *,
    pad_hu: float = 128.0,
) -> tuple[float, float, float, float] | None:
    """Return ``(min_x, min_y, max_x, max_y)`` covering every stroke expanded by ``radius_hu + pad_hu``."""

    min_x = math.inf
    min_y = math.inf
    max_x = -math.inf
    max_y = -math.inf
    extra = float(pad_hu)
    for stroke in strokes:
        if not stroke.points:
            continue
        expand = max(0.0, float(stroke.radius_hu)) + extra
        xs = [float(p.x) for p in stroke.points]
        ys = [float(p.y) for p in stroke.points]
        min_x = min(min_x, min(xs) - expand)
        min_y = min(min_y, min(ys) - expand)
        max_x = max(max_x, max(xs) + expand)
        max_y = max(max_y, max(ys) + expand)
    if not math.isfinite(min_x):
        return None
    return (min_x, min_y, max_x, max_y)


def border_heights_changed(
    prev_field: HeightField,
    new_field: HeightField,
    *,
    tol: float = 1e-3,
) -> bool:
    """Return True if shapes differ or any perimeter height sample changed beyond ``tol`` HU."""

    a = prev_field.values
    b = new_field.values
    if a.shape != b.shape:
        return True
    threshold = float(tol)
    if float(np.max(np.abs(a[0, :] - b[0, :]))) > threshold:
        return True
    if float(np.max(np.abs(a[-1, :] - b[-1, :]))) > threshold:
        return True
    if float(np.max(np.abs(a[:, 0] - b[:, 0]))) > threshold:
        return True
    if float(np.max(np.abs(a[:, -1] - b[:, -1]))) > threshold:
        return True
    return False


def compute_heightfield_diff_aabb(
    prev_field: HeightField,
    new_field: HeightField,
    *,
    tol: float = 1e-6,
    pad_hu: float = 128.0,
) -> tuple[float, float, float, float] | None:
    """Compute padded world-space ``(min_x, min_y, max_x, max_y)`` of all cells modified beyond ``tol``."""

    a = prev_field.values
    b = new_field.values
    if a.shape != b.shape:
        return None
    diff_mask = np.abs(b - a) > float(tol)
    if not bool(np.any(diff_mask)):
        return None
    ys, xs = np.nonzero(diff_mask)
    min_gx, max_gx = int(xs.min()), int(xs.max())
    min_gy, max_gy = int(ys.min()), int(ys.max())
    x0, y0 = new_field.grid_to_world(min_gx, min_gy)
    x1, y1 = new_field.grid_to_world(max_gx, max_gy)
    rows, cols = b.shape
    cell_size = max(
        float(new_field.world_width_hu) / max(1, cols - 1),
        float(new_field.world_height_hu) / max(1, rows - 1),
    )
    pad = max(0.0, float(pad_hu)) + cell_size
    return (
        min(x0, x1) - pad,
        min(y0, y1) - pad,
        max(x0, x1) + pad,
        max(y0, y1) + pad,
    )


def can_use_sculpt_fast_path(
    prev_state: ProjectState | None,
    prev_terrain: TerrainResult | None,
    new_state: ProjectState,
    new_terrain: TerrainResult | None,
    prev_flags: MapOverlayFlags,
    new_flags: MapOverlayFlags,
) -> bool:
    """Return True iff the transition from ``prev_terrain`` to ``new_terrain`` is a pure sculpt update."""

    if prev_state is None or prev_terrain is None or new_terrain is None:
        return False
    if prev_terrain is new_terrain:
        return False
    prev_hf = prev_terrain.heightfield
    new_hf = new_terrain.heightfield
    prev_base = prev_hf.unsculpted_values if prev_hf.unsculpted_values is not None else prev_hf.values
    new_base = new_hf.unsculpted_values if new_hf.unsculpted_values is not None else new_hf.values
    if prev_base is not new_base:
        return False
    if (
        prev_hf.grid_width != new_hf.grid_width
        or prev_hf.grid_height != new_hf.grid_height
        or prev_hf.world_width_hu != new_hf.world_width_hu
        or prev_hf.world_height_hu != new_hf.world_height_hu
        or prev_hf.origin_x_hu != new_hf.origin_x_hu
        or prev_hf.origin_y_hu != new_hf.origin_y_hu
        or prev_terrain.water_level_hu != new_terrain.water_level_hu
        or prev_terrain.open_water_edges != new_terrain.open_water_edges
        or prev_terrain.style != new_terrain.style
    ):
        return False
    if prev_flags != new_flags:
        return False
    if (
        prev_state.seed != new_state.seed
        or prev_state.border_style != new_state.border_style
        or prev_state.textures != new_state.textures
        or prev_state.skybox != new_state.skybox
        or prev_state.skybox_3d_enabled != new_state.skybox_3d_enabled
        or prev_state.skybox_3d_ridge_scale != new_state.skybox_3d_ridge_scale
        or prev_state.skybox_3d_inner_power != new_state.skybox_3d_inner_power
        or prev_state.be_base != new_state.be_base
        or prev_state.nf_base != new_state.nf_base
        or prev_state.resources != new_state.resources
        or prev_state.routes != new_state.routes
        or prev_state.build_plots != new_state.build_plots
        or prev_state.junctions != new_state.junctions
        or prev_state.structures != new_state.structures
        or prev_state.map_zones != new_state.map_zones
        or prev_state.mprefab_definitions != new_state.mprefab_definitions
        or prev_state.mprefab_instances != new_state.mprefab_instances
        or prev_state.prop_zones != new_state.prop_zones
        or prev_state.foliage_erase_strokes != new_state.foliage_erase_strokes
        or prev_state.manual_props != new_state.manual_props
        or prev_state.generated_prop_overrides != new_state.generated_prop_overrides
        or prev_state.starter_building_overrides != new_state.starter_building_overrides
        or prev_state.prop_category_models != new_state.prop_category_models
        or prev_state.allowed_spawn_models != new_state.allowed_spawn_models
    ):
        return False
    return replace(prev_state.terrain_settings, sculpt_strokes=()) == replace(
        new_state.terrain_settings, sculpt_strokes=()
    )


def prune_viewport_selections(
    state: ProjectState,
    props_for_edit: Sequence[Any],
    multi_selection: Sequence[Selection],
    selection: Selection | None,
) -> tuple[list[Selection], Selection | None]:
    """Drop stale selection references after a scene state update."""

    from core import Faction, STARTER_BUILDING_KINDS, starter_building_id, starter_building_override_map

    ov_map = starter_building_override_map(state.starter_building_overrides)
    valid_starters: set[str] = set()
    for fac, base in ((Faction.BE, state.be_base), (Faction.NF, state.nf_base)):
        if base is None:
            continue
        for kind in STARTER_BUILDING_KINDS:
            ov = ov_map.get((fac, kind))
            if ov is not None and ov.deleted:
                continue
            valid_starters.add(starter_building_id(fac, kind))

    valid_by_kind: dict[SelectionKind, set[str]] = {
        SelectionKind.PROP: {p.prop_id for p in props_for_edit},
        SelectionKind.STARTER_BUILDING: valid_starters,
        SelectionKind.STRUCTURE: {s.structure_id for s in state.structures},
        SelectionKind.MPREFAB: {m.instance_id for m in state.mprefab_instances},
        SelectionKind.PROP_ZONE: {z.zone_id for z in state.prop_zones},
        SelectionKind.MAP_ZONE: {z.zone_id for z in state.map_zones},
        SelectionKind.RESOURCE: {r.resource_id for r in state.resources},
        SelectionKind.BUILD_PLOT: {p.plot_id for p in state.build_plots},
        SelectionKind.JUNCTION: {j.junction_id for j in state.junctions},
        SelectionKind.ROUTE: {r.route_id for r in state.routes},
    }

    def _exists(sel: Selection) -> bool:
        valid = valid_by_kind.get(sel.kind)
        return True if valid is None else sel.object_id in valid

    pruned_multi = [sel for sel in multi_selection if _exists(sel)]
    if selection is not None and not _exists(selection):
        selection = pruned_multi[-1] if pruned_multi else None
    return pruned_multi, selection


def append_aabb_box(
    chunks: list[np.ndarray],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    rgb: tuple[float, float, float],
) -> None:
    """Append an axis-aligned 12-triangle solid box to ``chunks`` in ``(x,y,z,nx,ny,nz,r,g,b)`` format."""

    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    faces = (
        ((0, 0, 1), ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))),
        ((0, 0, -1), ((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0))),
        ((0, -1, 0), ((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1))),
        ((0, 1, 0), ((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1))),
        ((-1, 0, 0), ((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1))),
        ((1, 0, 0), ((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1))),
    )
    rows = np.empty((36, 9), dtype=np.float32)
    k = 0
    for nrm, (p0, p1, p2, p3) in faces:
        for tri in ((p0, p1, p2), (p0, p2, p3)):
            for pt in tri:
                rows[k, 0:3] = pt
                rows[k, 3:6] = nrm
                rows[k, 6:9] = rgb
                k += 1
    chunks.append(rows)


def build_vmf_route_draft_mesh(
    backend: SceneBackend,
    route_points: Sequence[Point2D],
    hover_world: Point2D | None,
    *,
    is_main_route: bool,
    width_hu: float | None = None,
) -> ColoredMesh | None:
    """Build the 3D draft route ribbon over an external VMF surface."""

    pts = [(p.x, p.y) for p in route_points]
    if hover_world is not None:
        pts.append((hover_world.x, hover_world.y))
    rgb = (0.98, 0.68, 0.30) if is_main_route else (0.90, 0.82, 0.38)
    hw = max(14.0, 0.5 * float(width_hu)) if width_hu is not None else 14.0
    rows: list[tuple[float, ...]] = []
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len < 1e-3:
            continue
        nx, ny = -(y1 - y0) / seg_len, (x1 - x0) / seg_len
        steps = max(2, min(16, int(math.ceil(seg_len / 224.0))))
        for s in range(steps):
            t0, t1 = s / float(steps), (s + 1) / float(steps)
            p0x, p0y = x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0
            p1x, p1y = x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1
            h0 = backend.surface.sample_ground(p0x, p0y)
            h1 = backend.surface.sample_ground(p1x, p1y)
            z0 = (h0.z if h0 is not None else backend.surface.bounds.min_z) + 22.0
            z1 = (h1.z if h1 is not None else backend.surface.bounds.min_z) + 22.0
            a0, a1 = (p0x - nx * hw, p0y - ny * hw, z0), (p0x + nx * hw, p0y + ny * hw, z0)
            b1, b0 = (p1x + nx * hw, p1y + ny * hw, z1), (p1x - nx * hw, p1y - ny * hw, z1)
            for v in (a0, a1, b1, a0, b1, b0):
                rows.append((v[0], v[1], v[2], 0.0, 0.0, 1.0, rgb[0], rgb[1], rgb[2]))
    if not rows:
        return None
    arr = np.asarray(rows, dtype=np.float32)
    return ColoredMesh(arr, int(arr.shape[0]))


def build_vmf_zones_and_selection_mesh(
    backend: SceneBackend,
    selected_object_id: str | None,
    selected_object_ids: Sequence[str] = (),
    *,
    selected_refs: Sequence[Any] = (),
) -> ColoredMesh:
    """Build 3D visual guides for visible VMF overlay zone polygons, routes, and selected object(s)."""
    from core.scene import VmfSelectionRef

    chunks: list[np.ndarray] = []
    qh = getattr(backend, "quick_hide_state", None)
    sel_ref_set = set(selected_refs)
    sel_ids: list[str] = list(selected_object_ids)
    if selected_object_id is not None and selected_object_id not in sel_ids:
        sel_ids.insert(0, selected_object_id)
    for oid in sel_ids:
        sel = backend.objects.get(oid)
        if sel is None or (qh is not None and qh.is_ref_hidden(VmfSelectionRef("entity", oid))):
            continue
        is_primary = oid == selected_object_id or len(sel_ids) == 1
        ox, oy, oz = sel.origin
        r = max(24.0, min(180.0, sel.footprint_radius_hu))
        z_top = oz + (max(64.0, float(sel.bounds_max[2])) if sel.bounds_max is not None else 128.0)
        hl = (1.0, 0.86, 0.30) if is_primary else (0.42, 0.82, 0.99)
        t = max(1.8, min(3.2, r * 0.032))
        arm = max(10.0, min(28.0, r * 0.38))
        arm_z = max(8.0, min(22.0, (z_top - oz) * 0.22))
        z0 = oz - 2.0
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                px, py = ox + sx * r, oy + sy * r
                x_lo, x_hi = (px - arm, px + t) if sx > 0 else (px - t, px + arm)
                y_lo, y_hi = (py - arm, py + t) if sy > 0 else (py - t, py + arm)
                append_aabb_box(chunks, (x_lo, py - t, z0), (x_hi, py + t, z0 + t * 2.0), hl)
                append_aabb_box(chunks, (px - t, y_lo, z0), (px + t, y_hi, z0 + t * 2.0), hl)
                append_aabb_box(chunks, (px - t, py - t, z0), (px + t, py + t, z0 + arm_z), hl)
        if is_primary and sel.kind != "light":
            yaw_rad = math.radians(float(sel.angles[1]))
            ax, ay = ox + math.cos(yaw_rad) * (r + 16.0), oy + math.sin(yaw_rad) * (r + 16.0)
            append_aabb_box(chunks, (ax - 3.5, ay - 3.5, z0), (ax + 3.5, ay + 3.5, z0 + 7.0), (0.28, 0.92, 0.98))

    overlay = getattr(backend, "overlay", None)
    if overlay is not None and getattr(overlay, "procedural_zones", ()):
        for zone in overlay.procedural_zones:
            zref = VmfSelectionRef("procedural_zone", zone.zone_id)
            if len(zone.polygon) < 3 or (qh is not None and qh.is_ref_hidden(zref)):
                continue
            rgb = (1.0, 0.86, 0.30) if zref in sel_ref_set else ((0.28, 0.92, 0.45) if zone.enabled else (0.58, 0.62, 0.60))
            poly = zone.polygon
            n_pts = len(poly)
            for i in range(n_pts):
                x0, y0 = poly[i]
                x1, y1 = poly[(i + 1) % n_pts]
                steps = max(2, min(16, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / 256.0))))
                for s in range(steps):
                    t0, t1 = s / float(steps), (s + 1) / float(steps)
                    mx, my = x0 + (x1 - x0) * 0.5 * (t0 + t1), y0 + (y1 - y0) * 0.5 * (t0 + t1)
                    hit = backend.surface.sample_ground(mx, my)
                    gz = hit.z if hit is not None else backend.surface.bounds.min_z
                    p0x, p0y = x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0
                    p1x, p1y = x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1
                    append_aabb_box(chunks, (min(p0x, p1x) - 10.0, min(p0y, p1y) - 10.0, gz + 4.0), (max(p0x, p1x) + 10.0, max(p0y, p1y) + 10.0, gz + 44.0), rgb)

    if overlay is not None and getattr(overlay, "routes", ()):
        for route in overlay.routes:
            rref = VmfSelectionRef("overlay_route", route.route_id)
            if len(route.points) < 2 or (qh is not None and qh.is_ref_hidden(rref)):
                continue
            route_rgb = (1.0, 0.86, 0.30) if rref in sel_ref_set else (0.96, 0.64, 0.28)
            pts = route.points
            for i in range(len(pts) - 1):
                x0, y0 = pts[i]
                x1, y1 = pts[i + 1]
                steps = max(2, min(20, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / 224.0))))
                for s in range(steps):
                    t0, t1 = s / float(steps), (s + 1) / float(steps)
                    mx, my = x0 + (x1 - x0) * 0.5 * (t0 + t1), y0 + (y1 - y0) * 0.5 * (t0 + t1)
                    hit = backend.surface.sample_ground(mx, my)
                    gz = hit.z if hit is not None else backend.surface.bounds.min_z
                    p0x, p0y = x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0
                    p1x, p1y = x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1
                    append_aabb_box(chunks, (min(p0x, p1x) - 14.0, min(p0y, p1y) - 14.0, gz + 6.0), (max(p0x, p1x) + 14.0, max(p0y, p1y) + 14.0, gz + 34.0), route_rgb)

    if not chunks:
        return ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
    stacked = np.vstack(chunks)
    return ColoredMesh(stacked, int(stacked.shape[0]))


def build_prop_zone_overlay_mesh(
    field: HeightField,
    *,
    prop_zones: Sequence[Any],
    draft_points: Sequence[Point2D],
    hover: Point2D,
    zone_kind: Any,
    symmetry_mode: SymmetryMode,
    z_scale: float = 1.0,
) -> ColoredMesh:
    """Build the 3D prop-zone polygon ribbons + active draft outline or hover ring."""

    zrgb = prop_zone_rgb(zone_kind)
    dim_zrgb = (zrgb[0] * 0.72, zrgb[1] * 0.72, zrgb[2] * 0.72)
    ribbon_chunks: list[np.ndarray] = []
    for zone in prop_zones:
        if len(zone.points) >= 3:
            z_pts = tuple((p.x, p.y) for p in zone.points) + ((zone.points[0].x, zone.points[0].y),)
            z_col = prop_zone_rgb(zone.kind)
            zm = build_polyline_ribbon_mesh(
                field,
                z_pts,
                (z_col[0] * 0.85, z_col[1] * 0.85, z_col[2] * 0.85),
                half_width_hu=28.0,
                z_offset_hu=24.0,
            )
            if zm.vertex_count > 0:
                ribbon_chunks.append(zm.vertices)
    active_pts = (*draft_points, hover) if draft_points else ()
    if active_pts:
        for idx_z, poly_pts in enumerate((active_pts,) + symmetric_polylines(active_pts, symmetry_mode)):
            pts_xy = [(p.x, p.y) for p in poly_pts]
            if len(pts_xy) >= 3:
                pts_xy.append(pts_xy[0])
            if len(pts_xy) >= 2:
                dm = build_polyline_ribbon_mesh(
                    field,
                    tuple(pts_xy),
                    zrgb if idx_z == 0 else dim_zrgb,
                    half_width_hu=38.0 if idx_z == 0 else 28.0,
                    z_offset_hu=28.0,
                )
                if dm.vertex_count > 0:
                    ribbon_chunks.append(dm.vertices)
    if ribbon_chunks:
        verts = np.vstack(ribbon_chunks)
        return ColoredMesh(verts, int(verts.shape[0]))
    return build_brush_ring_mesh(field, ((hover.x, hover.y, 128.0, zrgb),), z_scale=z_scale)


class SculptController3D(QObject):
    """Procedural 3D terrain sculpt gesture controller and live preview updater."""

    preview_ready = Signal(object)  # HeightField

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        get_terrain: Callable[[], TerrainResult | None],
        get_options: Callable[[], Any],
        get_symmetry_mode: Callable[[], SymmetryMode],
    ) -> None:
        super().__init__(parent)
        self._get_terrain = get_terrain
        self._get_options = get_options
        self._get_symmetry_mode = get_symmetry_mode

        self.points: list[Point2D] | None = None
        self.target_height_hu: float | None = None
        self.working_values: np.ndarray | None = None
        self.applied_count: int = 0
        self._inc_session: IncrementalSculptSession | None = None
        self.preview_heightfield: HeightField | None = None
        self.last_affected_aabb: tuple[float, float, float, float] | None = None
        self.last_step_aabb: tuple[float, float, float, float] | None = None
        self.needs_overlay_refresh: bool = False
        self._last_preview_ts: float = 0.0
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(16)
        self.preview_timer.timeout.connect(self.flush_preview)

    @property
    def is_active(self) -> bool:
        return self.points is not None

    def build_strokes(
        self,
        points: list[Point2D],
        target_height_hu: float | None,
    ) -> tuple[SculptStroke, ...]:
        opts = self._get_options()
        return build_sculpt_strokes_symmetric(
            opts.sculpt_kind,
            points,
            opts.sculpt_radius_hu,
            opts.sculpt_strength,
            target_height_hu,
            self._get_symmetry_mode(),
            falloff=opts.sculpt_falloff,
        )

    def begin_stroke(self, world: Point2D) -> bool:
        """Start a procedural 3D sculpt gesture. Returns False when no terrain exists."""

        terrain = self._get_terrain()
        if terrain is None:
            return False
        opts = self._get_options()
        target_h: float | None = None
        if opts.sculpt_kind is SculptKind.FLATTEN:
            probe = probe_terrain_at(terrain, world.x, world.y)
            target_h = probe.z_hu if probe is not None else 0.0
        elif opts.sculpt_kind is SculptKind.PLATEAU:
            probe = probe_terrain_at(terrain, world.x, world.y)
            ground_z = probe.z_hu if probe is not None else 0.0
            target_h = plateau_target_height_hu(
                ground_z,
                opts.sculpt_strength,
                water_level_hu=terrain.water_level_hu,
            )
        self.preview_timer.stop()
        self._clear_gesture_state()
        self.points = [world]
        self.target_height_hu = target_h
        self._inc_session = IncrementalSculptSession(
            terrain.heightfield.values, terrain.heightfield.world_width_hu, terrain.heightfield.world_height_hu,
            kind=opts.sculpt_kind, radius_hu=opts.sculpt_radius_hu, strength=opts.sculpt_strength,
            target_height_hu=target_h, falloff=opts.sculpt_falloff,
        )
        self._last_preview_ts = 0.0
        if opts.sculpt_kind not in (SculptKind.RAMP, SculptKind.CLIFF):
            self.schedule_preview()
        return True

    def update_stroke(self, world: Point2D) -> tuple[bool, bool]:
        """Advance an active procedural sculpt gesture.

        Returns ``(handled, emit_context_changed)``.
        """

        if self.points is None:
            self.needs_overlay_refresh = False
            return (False, False)
        self.needs_overlay_refresh = True
        opts = self._get_options()
        if opts.sculpt_kind is SculptKind.RAMP:
            if len(self.points) == 1:
                self.points.append(world)
            else:
                self.points[1] = world
            self.schedule_preview()
            return (True, True)
        last = self.points[-1]
        min_step = max(40.0, opts.sculpt_radius_hu * 0.14)
        if math.hypot(world.x - last.x, world.y - last.y) >= min_step:
            self.points.append(world)
            self.schedule_preview()
        return (True, False)

    def schedule_preview(self) -> None:
        terrain = self._get_terrain()
        if terrain is None or not self.points:
            return
        now = time.monotonic()
        if self._last_preview_ts > 0.0 and (now - self._last_preview_ts) < 0.015:
            if not self.preview_timer.isActive():
                self.preview_timer.start(16)
            return
        self.flush_preview()

    def flush_preview(self) -> HeightField | None:
        terrain = self._get_terrain()
        if terrain is None or not self.points:
            return None
        self._last_preview_ts = time.monotonic()
        hf = terrain.heightfield
        strokes = self.build_strokes(self.points, self.target_height_hu)
        if self._inc_session is not None:
            new_vals, step_aabb = self._inc_session.apply_incremental(strokes)
            self.working_values = self._inc_session.working_values
            self.applied_count = self._inc_session.applied_point_count
        else:
            new_vals = apply_sculpt_strokes(hf.values, hf.world_width_hu, hf.world_height_hu, strokes)
            step_aabb = None
        cur_aabb = step_aabb if step_aabb is not None else compute_strokes_aabb(strokes)
        self.last_step_aabb = cur_aabb
        prev_aabb = self.last_affected_aabb
        if cur_aabb is not None and prev_aabb is not None:
            self.last_affected_aabb = (
                min(prev_aabb[0], cur_aabb[0]),
                min(prev_aabb[1], cur_aabb[1]),
                max(prev_aabb[2], cur_aabb[2]),
                max(prev_aabb[3], cur_aabb[3]),
            )
        elif cur_aabb is not None:
            self.last_affected_aabb = cur_aabb
        preview_hf = HeightField(
            values=new_vals,
            world_width_hu=hf.world_width_hu,
            world_height_hu=hf.world_height_hu,
            grid_width=hf.grid_width,
            grid_height=hf.grid_height,
            origin_x_hu=hf.origin_x_hu,
            origin_y_hu=hf.origin_y_hu,
            unsculpted_values=hf.unsculpted_values,
        )
        self.preview_heightfield = preview_hf
        self.needs_overlay_refresh = False
        self.preview_ready.emit(preview_hf)
        return preview_hf

    def _clear_gesture_state(self) -> None:
        self.points = None
        self.target_height_hu = None
        self.working_values = None
        self.applied_count = 0
        self._inc_session = None
        self.preview_heightfield = None
        self.last_affected_aabb = None
        self.last_step_aabb = None
        self.needs_overlay_refresh = False

    def finish_stroke(self) -> tuple[tuple[SculptStroke, ...] | None, str | None]:
        """Finalize an active sculpt stroke and clear gesture state.

        Returns ``(strokes, error_status)``. If no sculpt stroke was active, returns
        ``(None, None)``.
        """

        if self.points is None:
            return (None, None)
        self.preview_timer.stop()
        points = self.points
        target_h = self.target_height_hu
        self._clear_gesture_state()
        opts = self._get_options()
        if opts.sculpt_kind in (SculptKind.RAMP, SculptKind.CLIFF) and len(points) < 2:
            return ((), "Drag along the desired line to shape a ramp or cliff.")
        return (self.build_strokes(points, target_h), None)

    def cancel(self) -> bool:
        """Cancel an active procedural sculpt gesture. Returns True if one was active."""

        self.preview_timer.stop()
        had_preview = self.points is not None or self.preview_heightfield is not None
        self._clear_gesture_state()
        return had_preview


def format_sculpt_context_html(
    tool: EditorTool,
    kind: SculptKind,
    radius_hu: float,
    *,
    points: list[Point2D] | None,
    terrain: TerrainResult | None,
    cam_hint: str,
    gesture: bool,
) -> tuple[EditorTool, str, bool]:
    """Return ``(tool, html, active_gesture)`` for the 3D viewport context banner."""

    if kind is SculptKind.RAMP:
        if points and len(points) >= 2 and terrain is not None:
            metrics = measure_ramp_metrics_on_field(terrain.heightfield, points[0], points[-1])
            return (
                tool,
                f"<b>3D Ramp A→B:</b> {ramp_grade_label(metrics)} · Release to grade · <b>Esc</b> cancel",
                True,
            )
        return (
            tool,
            f"<b>Click A and drag to B</b> to grade a tank-drivable ramp (width {radius_hu * 2:.0f}) · Green ≤20°, Yellow 20–28°, Red &gt;28° · {cam_hint}",
            gesture,
        )
    mode_verb = _SCULPT_MODE_VERBS.get(kind, "sculpt")
    return (
        tool,
        f"<b>Left-drag</b> to <b>{mode_verb}</b> terrain (size {radius_hu:.0f}) · <b>[ / ]</b> size · {cam_hint}",
        gesture,
    )


def build_sculpt_overlay_mesh_3d(
    field: HeightField,
    *,
    hover: Point2D,
    radius_hu: float,
    kind: SculptKind,
    symmetry_mode: SymmetryMode,
    water_level_hu: float | None,
    points: list[Point2D] | None,
    terrain: TerrainResult | None,
    falloff: SculptFalloff = SculptFalloff.SOFT,
    z_scale: float = 1.0,
) -> tuple[ColoredMesh, str | None]:
    """Build the 3D sculpt brush ring or ramp ribbon mesh plus optional HUD hint text."""

    inv_z = 1.0 / max(1.0, float(z_scale))
    if kind is SculptKind.RAMP and points and len(points) >= 2 and terrain is not None:
        a_pt, b_pt = points[0], points[-1]
        metrics = measure_ramp_metrics_on_field(terrain.heightfield, a_pt, b_pt)
        rgb = ramp_grade_rgb(metrics.grade_class)
        mesh = build_polyline_ribbon_mesh(
            field,
            ((a_pt.x, a_pt.y), (b_pt.x, b_pt.y)),
            rgb,
            half_width_hu=max(48.0, radius_hu * 0.56),
            z_offset_hu=26.0 * inv_z,
        )
        return (mesh, f"3D Ramp A→B: {ramp_grade_label(metrics)}")
    rgb = SCULPT_BRUSH_COLORS_RGB.get(kind, (0.96, 0.64, 0.30))
    if falloff is SculptFalloff.SHARP:
        plateau_cap_frac = 0.84
    elif falloff is SculptFalloff.LINEAR:
        plateau_cap_frac = 0.72
    else:
        plateau_cap_frac = 0.62
    rings: list[tuple[float, float, float, tuple[float, float, float]]] = [(hover.x, hover.y, radius_hu, rgb)]
    if kind is SculptKind.PLATEAU:
        rings.append((hover.x, hover.y, radius_hu * plateau_cap_frac, (0.86, 0.76, 1.0)))
    dim = (rgb[0] * 0.7, rgb[1] * 0.7, rgb[2] * 0.7)
    for mp in symmetric_points(hover, symmetry_mode):
        rings.append((mp.x, mp.y, radius_hu, dim))
        if kind is SculptKind.PLATEAU:
            rings.append((mp.x, mp.y, radius_hu * plateau_cap_frac, dim))
    return (build_brush_ring_mesh(field, tuple(rings), min_z_hu=water_level_hu, z_scale=z_scale), None)


class VmfSculptSession3D:
    """State holder for live VMF-overlay displacement sculpting inside ``_GLCanvas3D``."""

    def __init__(self) -> None:
        self.active: bool = False
        self.mode: str = "raise"
        self.radius: float = 1024.0
        self.strength: float = 96.0
        self.target_z: float | None = None
        self.last_xy: tuple[float, float] | None = None

    def begin(
        self,
        hit_xyz: tuple[float, float, float],
        *,
        mode: str,
        radius: float,
        strength: float,
    ) -> tuple[str, float, float, float, float, float | None]:
        """Start a VMF displacement sculpt stroke and return the initial dab payload."""

        if mode == "plateau":
            target_z: float | None = float(hit_xyz[2] + max(48.0, strength * 1.5))
        elif mode == "flatten":
            target_z = float(hit_xyz[2])
        else:
            target_z = None
        self.active = True
        self.mode = mode
        self.radius = radius
        self.strength = strength
        self.target_z = target_z
        self.last_xy = (hit_xyz[0], hit_xyz[1])
        dab_str = strength * 0.45 if mode in ("raise", "lower", "alpha_raise", "alpha_lower") else strength
        return (mode, hit_xyz[0], hit_xyz[1], radius, dab_str, target_z)

    def drag(
        self,
        hit_xyz: tuple[float, float, float],
    ) -> tuple[str, float, float, float, float, float | None] | None:
        """Advance an active VMF sculpt stroke; returns a dab payload when step threshold is met."""

        if not self.active:
            return None
        step = max(24.0, self.radius * 0.22)
        lx, ly = self.last_xy or (hit_xyz[0] + step * 2.0, hit_xyz[1])
        if math.hypot(hit_xyz[0] - lx, hit_xyz[1] - ly) < step:
            return None
        self.last_xy = (hit_xyz[0], hit_xyz[1])
        dab_str = (
            self.strength * 0.35
            if self.mode in ("raise", "lower", "alpha_raise", "alpha_lower")
            else self.strength
        )
        return (self.mode, hit_xyz[0], hit_xyz[1], self.radius, dab_str, self.target_z)

    def reset(self) -> bool:
        """Clear VMF sculpt state. Returns True if a stroke was active."""

        was_active = self.active
        self.active = False
        self.last_xy = None
        self.target_z = None
        return was_active


def build_vmf_brush_overlay_mesh(
    backend: SceneBackend | None,
    *,
    edit_tool: EditorTool,
    hover_xyz: tuple[float, float, float] | None,
    block_box_start_xyz: tuple[float, float, float] | None,
    block_box_curr_xyz: tuple[float, float, float] | None,
    brush_params: tuple[str, float, float, float],
    walkability_params: tuple[str, float, bool],
    append_aabb_box: Callable[
        [list[np.ndarray], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
        None,
    ],
    zone_rgb: tuple[float, float, float] = (0.98, 0.36, 0.58),
    vmf_poly_points: Sequence[tuple[float, float, float]] = (),
    draw_shape: str = "box",
) -> ColoredMesh | None:
    """Build the 3D VMF-overlay brush ring, block-box, or polygon preview mesh."""

    if backend is None or backend.capabilities.supports_procedural_generation:
        return None
    if edit_tool is EditorTool.WALKABILITY_ZONE and vmf_poly_points:
        pts = list(vmf_poly_points)
        if hover_xyz is not None:
            pts.append(hover_xyz)
        if len(pts) >= 2:
            cr, cg, cb = zone_rgb
            hw = 16.0
            rows_poly: list[tuple[float, ...]] = []
            seg_count = len(pts) if len(pts) >= 3 else len(pts) - 1
            for i in range(seg_count):
                ax, ay, az = pts[i]
                bx, by, bz = pts[(i + 1) % len(pts)]
                dx, dy = bx - ax, by - ay
                elen = max(1e-6, math.hypot(dx, dy))
                px, py = (-dy / elen) * hw, (dx / elen) * hw
                a0 = (ax - px, ay - py, az + 18.0)
                a1 = (ax + px, ay + py, az + 18.0)
                b1 = (bx + px, by + py, bz + 18.0)
                b0 = (bx - px, by - py, bz + 18.0)
                for tri in ((a0, a1, b1), (a0, b1, b0)):
                    for v in tri:
                        rows_poly.append((v[0], v[1], v[2], 0.0, 0.0, 1.0, cr, cg, cb))
            if rows_poly:
                arr = np.asarray(rows_poly, dtype=np.float32)
                return ColoredMesh(arr, int(arr.shape[0]))
    if edit_tool is EditorTool.WALKABILITY_ZONE and block_box_start_xyz is not None:
        p0 = block_box_start_xyz
        p1 = block_box_curr_xyz or p0
        _wmode, _wrad, full_h = walkability_params
        b = backend.surface.bounds
        lo_x, hi_x = min(p0[0], p1[0]), max(p0[0], p1[0])
        lo_y, hi_y = min(p0[1], p1[1]), max(p0[1], p1[1])
        if (hi_x - lo_x) < 16.0:
            cx = 0.5 * (lo_x + hi_x)
            lo_x, hi_x = cx - 8.0, cx + 8.0
        if (hi_y - lo_y) < 16.0:
            cy = 0.5 * (lo_y + hi_y)
            lo_y, hi_y = cy - 8.0, cy + 8.0
        z0 = float(b.min_z) - 32.0 if full_h else (float(p0[2]) - 16.0)
        z1 = max(float(b.max_z) + 128.0, float(p0[2]) + 512.0)
        chunks: list[np.ndarray] = []
        append_aabb_box(chunks, (lo_x, lo_y, z0), (hi_x, hi_y, z1), zone_rgb)
        stacked = np.vstack(chunks)
        return ColoredMesh(stacked, int(stacked.shape[0]))
    if (
        hover_xyz is None
        or edit_tool
        not in (
            EditorTool.SCULPT,
            EditorTool.WALKABILITY_ZONE,
            EditorTool.BUILD_PLOT,
            EditorTool.BE_BASE,
            EditorTool.NF_BASE,
            EditorTool.RESOURCE,
        )
    ):
        return None
    mode, radius, _strength, plot_r = brush_params
    if edit_tool is EditorTool.WALKABILITY_ZONE:
        wmode, wrad, _full_h = walkability_params
        cx, cy, cz = hover_xyz
        if wmode == "block" and draw_shape == "box":
            band = max(14.0, wrad * 0.05)
            z_ring = cz + 18.0
            cr, cg, cb = zone_rgb
            outer = ((cx - wrad, cy - wrad), (cx + wrad, cy - wrad), (cx + wrad, cy + wrad), (cx - wrad, cy + wrad))
            ri = max(8.0, wrad - band)
            inner = ((cx - ri, cy - ri), (cx + ri, cy - ri), (cx + ri, cy + ri), (cx - ri, cy + ri))
            rows_sq: list[tuple[float, ...]] = []
            for i in range(4):
                j = (i + 1) % 4
                a0 = (inner[i][0], inner[i][1], z_ring)
                a1 = (outer[i][0], outer[i][1], z_ring)
                b1 = (outer[j][0], outer[j][1], z_ring)
                b0 = (inner[j][0], inner[j][1], z_ring)
                for tri in ((a0, a1, b1), (a0, b1, b0)):
                    for pt in tri:
                        rows_sq.append((pt[0], pt[1], pt[2], 0.0, 0.0, 1.0, cr, cg, cb))
            arr = np.asarray(rows_sq, dtype=np.float32)
            return ColoredMesh(arr, int(arr.shape[0]))
        r = 96.0 if (wmode == "block" and draw_shape == "polygon") else wrad
        rgb = zone_rgb if wmode == "block" else (0.30, 0.79, 0.94)
    elif edit_tool is EditorTool.SCULPT:
        r = radius
        rgb = (
            (0.95, 0.56, 0.24)
            if mode == "raise"
            else (0.36, 0.66, 0.98)
            if mode == "lower"
            else (0.46, 0.90, 0.64)
            if mode == "flatten"
            else (0.86, 0.80, 0.42)
            if mode == "smooth"
            else (0.88, 0.54, 0.96)
        )
    elif edit_tool is EditorTool.BUILD_PLOT:
        r = plot_r
        rgb = (0.36, 0.84, 0.96)
    elif edit_tool is EditorTool.BE_BASE:
        r = 420.0
        rgb = (0.30, 0.64, 1.0)
    elif edit_tool is EditorTool.NF_BASE:
        r = 420.0
        rgb = (1.0, 0.38, 0.38)
    else:
        r = 220.0
        rgb = (0.38, 0.88, 0.60)
    cx, cy, cz = hover_xyz
    segs = 32
    band = max(14.0, r * 0.045)
    r_in = max(8.0, r - band)
    r_out = r + band
    rows: list[tuple[float, ...]] = []
    pts_in: list[tuple[float, float, float]] = []
    pts_out: list[tuple[float, float, float]] = []
    for i in range(segs):
        ang = 2.0 * math.pi * i / segs
        ca, sa = math.cos(ang), math.sin(ang)
        ix, iy = cx + ca * r_in, cy + sa * r_in
        ox, oy = cx + ca * r_out, cy + sa * r_out
        hi = backend.surface.sample_ground(ox, oy, ref_z=cz)
        z_ring = (float(hi.z) if hi is not None else cz) + 20.0
        pts_in.append((ix, iy, z_ring))
        pts_out.append((ox, oy, z_ring))
    cr, cg, cb = rgb
    for i in range(segs):
        j = (i + 1) % segs
        a0, a1, b1, b0 = pts_in[i], pts_out[i], pts_out[j], pts_in[j]
        for tri in ((a0, a1, b1), (a0, b1, b0)):
            for p in tri:
                rows.append((p[0], p[1], p[2], 0.0, 0.0, 1.0, cr, cg, cb))
    arr = np.asarray(rows, dtype=np.float32)
    return ColoredMesh(arr, int(arr.shape[0]))


__all__ = [
    "SCULPT_BRUSH_COLORS_RGB",
    "SculptController3D",
    "VmfSculptSession3D",
    "append_aabb_box",
    "border_heights_changed",
    "build_prop_zone_overlay_mesh",
    "build_sculpt_overlay_mesh_3d",
    "build_vmf_brush_overlay_mesh",
    "build_vmf_route_draft_mesh",
    "build_vmf_zones_and_selection_mesh",
    "can_use_sculpt_fast_path",
    "compute_heightfield_diff_aabb",
    "compute_strokes_aabb",
    "format_sculpt_context_html",
    "prune_viewport_selections",
]
