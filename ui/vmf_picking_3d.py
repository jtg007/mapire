"""3D VMF surface/object/non-entity picking and procedural 3D screen-rect projection.

Pure structural extraction from ``ui/vmf_viewport_3d_controller.py`` to keep both
modules well below the 1,000-line ratchet with zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from core import Point2D

if TYPE_CHECKING:
    from PySide6.QtCore import QPointF
from core.mprefab import extract_vmf_mprefabs
from core.scene import (
    SurfaceHit,
    VmfSelectionRef,
    extract_vmf_instances,
    extract_vmf_structures,
    get_entity_pick_index_3d,
    hit_test_vmf_instance_ray_3d,
    hit_test_vmf_mprefab_ray_3d,
    hit_test_vmf_non_entity_3d,
    hit_test_vmf_structure_ray_3d,
)

from .tools import Selection


def ray_world_from_canvas(
    canvas: Any,
    pos: Any,
    *,
    unscale_z: bool = True,
    require_sized: bool = False,
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """Canonical 3D screen-to-ray helper for viewport canvases.

    When *unscale_z* is True (default), unscales Z by ``canvas.z_scale`` and
    renormalizes the direction vector into true Hammer world coordinates.
    When *unscale_z* is False, returns the ray in render/Z-scaled space.
    """

    w = int(canvas.width())
    h = int(canvas.height())
    if require_sized and (w <= 1 or h <= 1):
        return None
    origin, direction = canvas.camera.ray_from_screen(
        float(pos.x()), float(pos.y()), max(w, 1), max(h, 1)
    )
    if not unscale_z:
        return (
            (float(origin[0]), float(origin[1]), float(origin[2])),
            (float(direction[0]), float(direction[1]), float(direction[2])),
        )
    zs = max(0.05, float(getattr(canvas, "z_scale", 1.0)))
    ro = (float(origin[0]), float(origin[1]), float(origin[2]) / zs)
    rd_raw = np.array([float(direction[0]), float(direction[1]), float(direction[2]) / zs], dtype=np.float64)
    nrm = float(np.linalg.norm(rd_raw))
    if nrm < 1e-8:
        return None
    return ro, (float(rd_raw[0] / nrm), float(rd_raw[1] / nrm), float(rd_raw[2] / nrm))


_ray_world_3d = ray_world_from_canvas


def pick_vmf_surface_hit_3d(
    canvas: Any,
    pos: QPointF,
    *,
    ray: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
):
    """Raycast from screen *pos* onto the active 3D VMF ``TriangleBVH`` surface."""

    backend = canvas._scene_backend
    if backend is None:
        return None
    if ray is None:
        ray = ray_world_from_canvas(canvas, pos)
    if ray is None:
        return None
    cut_z = canvas.effective_cutaway_z() if hasattr(canvas, "effective_cutaway_z") else None
    skip_sides = backend.effective_hidden_side_ids() if hasattr(backend, "effective_hidden_side_ids") else None
    allow_sides = backend.effective_isolated_side_ids() if hasattr(backend, "effective_isolated_side_ids") else None
    return backend.surface.raycast(
        ray[0],
        ray[1],
        240000.0,
        max_z=cut_z,
        skip_source_ids=skip_sides or None,
        allow_source_ids=allow_sides,
    )


def pick_vmf_surface_3d(canvas: Any, pos: QPointF) -> tuple[float, float, float] | None:
    """Return ``(x, y, z)`` world hit on the VMF surface under screen *pos*."""

    hit = pick_vmf_surface_hit_3d(canvas, pos)
    return (float(hit.x), float(hit.y), float(hit.z)) if hit is not None else None


def pick_vmf_plane_z_3d(canvas: Any, pos: QPointF, plane_z: float) -> tuple[float, float, float] | None:
    """Intersect screen ray with horizontal plane ``z = plane_z`` (smooth 3D roof-box dragging)."""

    ray = ray_world_from_canvas(canvas, pos)
    if ray is None:
        return None
    (ox, oy, oz), (dx, dy, dz) = ray
    if abs(dz) < 1e-6:
        return None
    t = (float(plane_z) - oz) / dz
    if t <= 0.0 or t > 240000.0:
        return None
    return (ox + dx * t, oy + dy * t, float(plane_z))


def pick_vmf_object_3d(
    canvas: Any,
    pos: QPointF,
    *,
    ray: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
) -> str | None:
    """Pick the nearest editable VMF entity under screen *pos* via vectorized NumPy sphere index."""

    backend = canvas._scene_backend
    if backend is None:
        return None
    if ray is None:
        ray = ray_world_from_canvas(canvas, pos)
    if ray is None:
        return None
    cut_z = canvas.effective_cutaway_z() if hasattr(canvas, "effective_cutaway_z") else None
    index = get_entity_pick_index_3d(backend)
    return index.pick_ray(
        ray[0],
        ray[1],
        show_props=bool(canvas.show_props),
        cutaway_z=cut_z,
    )


_UNSET_SURF = object()


def pick_vmf_non_entity_3d(
    canvas: Any,
    pos: QPointF,
    *,
    surface_hit_xyz: Any = _UNSET_SURF,
    ray: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
) -> VmfSelectionRef | None:
    """Unified 3D pick for visible non-entity VMF overlay items (Quick-Hide & Z-Cutaway aware)."""

    backend = canvas._scene_backend
    ov = getattr(backend, "overlay", None) if backend is not None else None
    if ov is None:
        return None
    if not (
        ov.brush_group_ops
        or ov.prefab_instances
        or ov.routes
        or ov.helper_volumes
        or ov.procedural_zones
    ):
        return None
    if ray is None:
        ray = ray_world_from_canvas(canvas, pos)
    if ray is None:
        return None
    surf = pick_vmf_surface_3d(canvas, pos) if surface_hit_xyz is _UNSET_SURF else surface_hit_xyz
    cut_z = canvas.effective_cutaway_z() if hasattr(canvas, "effective_cutaway_z") else None
    qh = getattr(backend, "quick_hide_state", None)
    blockout = getattr(canvas, "_brush_blockout", None)
    in_game_clean = bool(getattr(canvas, "in_game_mode", False) or getattr(canvas, "_playtest_active", False))
    hide_clips = in_game_clean or (bool(blockout.hide_clip_volumes) if blockout is not None else False)
    return hit_test_vmf_non_entity_3d(ov, ray[0], ray[1], surf, max_z=cut_z, quick_hide=qh, hide_clip_volumes=hide_clips)


def pick_vmf_structure_or_instance_3d(canvas: Any, pos: QPointF) -> VmfSelectionRef | None:
    """3D ray pick restricted to visible structures, func_instances, and Blender .mprefabs (Alt+Click)."""

    backend = canvas._scene_backend
    ov = getattr(backend, "overlay", None) if backend is not None else None
    if ov is None:
        return None
    ray = ray_world_from_canvas(canvas, pos)
    if ray is None:
        return None
    cut_z = canvas.effective_cutaway_z() if hasattr(canvas, "effective_cutaway_z") else None
    qh = getattr(backend, "quick_hide_state", None)
    cands: list[tuple[float, VmfSelectionRef]] = []
    st_hit = hit_test_vmf_structure_ray_3d(extract_vmf_structures(ov), ray[0], ray[1], max_z=cut_z, quick_hide=qh)
    if st_hit is not None:
        cands.append((st_hit[1], VmfSelectionRef("structure", st_hit[0].structure_id)))
    inst_hit = hit_test_vmf_instance_ray_3d(extract_vmf_instances(ov), ray[0], ray[1], max_z=cut_z, quick_hide=qh)
    if inst_hit is not None:
        cands.append((inst_hit[1], VmfSelectionRef("instance", inst_hit[0].instance_id)))
    mp_hit = hit_test_vmf_mprefab_ray_3d(extract_vmf_mprefabs(ov), ray[0], ray[1], max_z=cut_z, quick_hide=qh)
    if mp_hit is not None:
        cands.append((mp_hit[1], VmfSelectionRef("mprefab", mp_hit[0].instance_id)))
    if not cands:
        return None
    cands.sort(key=lambda pair: pair[0])
    return cands[0][1]


def project_procedural_objects_in_screen_rect_3d(
    canvas: Any,
    parent: Any,
    rect_xyxy: tuple[float, float, float, float],
) -> tuple[Selection, ...]:
    """Project editable procedural objects inside 3D screen marquee *rect_xyxy*."""

    state = parent.controller.draft_state
    terrain = parent._terrain
    hf = terrain.heightfield if terrain is not None else None
    w = max(float(canvas.width()), 1.0)
    h = max(float(canvas.height()), 1.0)
    zs = max(0.05, float(canvas.z_scale))
    mvp = canvas.camera.mvp_matrix(w / h).astype(np.float64)
    x0, y0, x1, y1 = rect_xyxy
    lo_x, hi_x = min(x0, x1), max(x0, x1)
    lo_y, hi_y = min(y0, y1), max(y0, y1)

    def _in_rect(wx: float, wy: float, wz_off: float = 24.0) -> bool:
        gz = float(hf.sample_world(wx, wy)) if hf is not None else 0.0
        clip = mvp @ np.array([wx, wy, (gz + wz_off) * zs, 1.0], dtype=np.float64)
        cw = float(clip[3])
        if cw <= 1e-6:
            return False
        ndc_x, ndc_y, ndc_z = float(clip[0]) / cw, float(clip[1]) / cw, float(clip[2]) / cw
        if ndc_z < -1.0 or ndc_z > 1.0:
            return False
        sx = (ndc_x + 1.0) * 0.5 * w
        sy = (1.0 - ndc_y) * 0.5 * h
        return lo_x <= sx <= hi_x and lo_y <= sy <= hi_y

    hits: list[Selection] = []
    if canvas.show_props:
        for prop in parent.controller.props_for_edit():
            if _in_rect(prop.x, prop.y, prop.z_offset_hu + 24.0):
                hits.append(Selection.prop(prop.prop_id))
    for st in state.structures:
        if _in_rect(st.x, st.y, st.z_offset_hu + st.height_hu * 0.5):
            hits.append(Selection.structure(st.structure_id))
    for mp in state.mprefab_instances:
        if _in_rect(mp.x, mp.y, mp.z_offset_hu + 48.0):
            hits.append(Selection.mprefab(mp.instance_id))
    for res in state.resources:
        if _in_rect(res.x, res.y, 24.0):
            hits.append(Selection.resource(res.resource_id))
    for junc in state.junctions:
        if _in_rect(junc.x, junc.y, 24.0):
            hits.append(Selection.junction(junc.junction_id))
    for plot in state.build_plots:
        if _in_rect(plot.x, plot.y, 16.0):
            hits.append(Selection.build_plot(plot.plot_id))
    for mz in state.map_zones:
        if mz.points:
            cx = sum(p.x for p in mz.points) / len(mz.points)
            cy = sum(p.y for p in mz.points) / len(mz.points)
            if _in_rect(cx, cy, 32.0):
                hits.append(Selection.map_zone(mz.zone_id))
    for pz in state.prop_zones:
        if pz.points:
            cx = sum(p.x for p in pz.points) / len(pz.points)
            cy = sum(p.y for p in pz.points) / len(pz.points)
            if _in_rect(cx, cy, 24.0):
                hits.append(Selection.prop_zone(pz.zone_id))
    return tuple(hits)


def cursor_world_xyz_3d(canvas: Any) -> tuple[float, float, float]:
    """Return the active 3D cursor world point (last hover, else viewport center surface/camera target)."""

    bridge = canvas._selection_3d
    if bridge.last_hover_world_xyz is not None:
        return bridge.last_hover_world_xyz
    center = QPointF(canvas.width() * 0.5, canvas.height() * 0.5)
    is_vmf = (
        canvas._scene_backend is not None
        and not canvas._scene_backend.capabilities.supports_procedural_generation
    )
    if is_vmf:
        hit = pick_vmf_surface_3d(canvas, center)
        if hit is not None:
            return hit
    else:
        thit = canvas.pick_terrain(center)
        if thit is not None:
            return (float(thit[0].x), float(thit[0].y), float(thit[1]))
    t = canvas.camera.target
    zs = max(0.05, float(canvas.z_scale))
    return (float(t[0]), float(t[1]), float(t[2]) / zs)


def _pick_procedural_selection_at_3d(canvas: Any, pos: QPointF) -> tuple[Selection | None, tuple[float, float, float] | None]:
    hit, prop = canvas._pick_pointer(pos, pick_props=True)
    struct_id = canvas._pick_structure_3d(pos, hit) if prop is None else None
    mp_sel = canvas._mprefab_3d.pick_canvas_3d(canvas, pos, hit) if (prop is None and struct_id is None) else None
    starter_sel = mp_sel or (canvas._pick_starter_3d(pos, hit) if (prop is None and struct_id is None) else None)
    world_2d = (
        hit[0]
        if hit is not None
        else (
            Point2D(prop.x, prop.y)
            if prop is not None
            else (
                Point2D(canvas._structures_by_id[struct_id].x, canvas._structures_by_id[struct_id].y)
                if struct_id is not None and struct_id in canvas._structures_by_id
                else (canvas._mprefab_3d.box_center(mp_sel.object_id) if mp_sel is not None else None)
            )
        )
    )
    sel = canvas._pointer_selection(world_2d, prop, struct_id, starter_sel)
    xyz = (float(hit[0].x), float(hit[0].y), float(hit[1])) if hit is not None else (
        (float(world_2d.x), float(world_2d.y), 0.0) if world_2d is not None else None
    )
    return sel, xyz


def pick_vmf_side_id_at_cursor_3d(canvas: Any) -> int | None:
    """Return Hammer ``side_id`` under the current 3D mouse cursor (or last hovered solid face)."""
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QCursor

    local_pt = canvas.mapFromGlobal(QCursor.pos())
    if canvas.rect().contains(local_pt):
        hit = pick_vmf_surface_hit_3d(canvas, QPointF(float(local_pt.x()), float(local_pt.y())))
        if hit is not None:
            return SurfaceHit.resolve_valid_side_id(hit)
    return SurfaceHit.normalize_side_id(getattr(canvas._selection_3d, "last_hover_side_id", None))


__all__ = [
    "_pick_procedural_selection_at_3d",
    "_ray_world_3d",
    "cursor_world_xyz_3d",
    "pick_vmf_non_entity_3d",
    "pick_vmf_object_3d",
    "pick_vmf_plane_z_3d",
    "pick_vmf_side_id_at_cursor_3d",
    "pick_vmf_structure_or_instance_3d",
    "pick_vmf_surface_3d",
    "pick_vmf_surface_hit_3d",
    "project_procedural_objects_in_screen_rect_3d",
    "ray_world_from_canvas",
]
