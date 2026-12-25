"""Pure-core unified VMF selection, 2D/3D hit-testing, marquee projection, clipboard, and batch deletion.

Unifies all editable VMF overlay object types under one immutable reference
(:class:`VmfSelectionRef`):
- ``entity`` (base or overlay-added entities)
- ``block_volume`` (:class:`VmfBlockVolume` map zones)
- ``overlay_route`` (:class:`VmfOverlayRoute` corridors)
- ``procedural_zone`` (:class:`ProceduralZone` foliage polygons)
- ``structure`` (:class:`VmfBrushStructure` ``func_detail`` structures)
- ``instance`` (:class:`VmfPrefabInstance` ``func_instance`` references)
- ``mprefab`` (:class:`VmfMprefabInstance` Blender ``.mprefab`` placements)

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING, Any, Literal, Sequence

import numpy as np

from ..convex_brush_uv import is_clip_tool_material
from ..mprefab import (
    VmfMprefabInstance,
    extract_vmf_mprefabs,
    remove_vmf_mprefab,
    upsert_vmf_mprefab,
)
from .overlay import ProceduralZone, VmfBlockVolume, VmfOverlayDocument, VmfOverlayRoute
from .vmf_clipboard import (
    VmfClipboardConvexBrushItem,
    VmfClipboardEntityItem,
    VmfClipboardInstanceItem,
    VmfClipboardMprefabItem,
    VmfClipboardProceduralZoneItem,
    VmfClipboardRouteItem,
    VmfClipboardSnapshot,
    VmfClipboardStructureItem,
    VmfClipboardVolumeItem,
    copy_vmf_selection_to_clipboard,
    paste_vmf_clipboard_at,
)
from .vmf_structures import (
    VmfBrushStructure,
    VmfPrefabInstance,
    extract_vmf_instances,
    extract_vmf_structures,
    hit_test_vmf_instance_2d,
    hit_test_vmf_structure_2d,
    remove_vmf_instances,
    remove_vmf_structures,
    sample_grounded_origin,
    upsert_vmf_instance,
    upsert_vmf_structure,
)
from .vmf_zone_edit import (
    hit_test_block_volume_2d,
    hit_test_overlay_route_2d,
    volume_centroid_xyz,
)

if TYPE_CHECKING:
    from .vmf_backend import VmfOverlaySceneBackend
    from .vmf_quick_hide import VmfQuickHideState

VmfSelectionKind = Literal[
    "entity",
    "block_volume",
    "overlay_route",
    "procedural_zone",
    "structure",
    "instance",
    "mprefab",
    "convex_brush",
]

PICKABLE_VMF_ENTITY_KINDS: frozenset[str] = frozenset(
    (
        "prop",
        "commander",
        "resource",
        "resource_prop",
        "cap_point",
        "building",
        "crate",
        "spawn",
        "overview",
        "light",
        "instance",
        "entity",
    )
)
_PICKABLE_MARQUEE_KINDS = PICKABLE_VMF_ENTITY_KINDS


@dataclass(frozen=True)
class VmfSelectionRef:
    """Unified typed handle addressing any editable VMF overlay object."""

    kind: VmfSelectionKind
    item_id: str


# ---------------------------------------------------------------------- 2D & 3D Hit Testing


def _point_in_oriented_rect_2d(
    px: float,
    py: float,
    cx: float,
    cy: float,
    half_len: float,
    half_wid: float,
    yaw_deg: float,
    margin: float = 0.0,
) -> bool:
    dx = float(px) - float(cx)
    dy = float(py) - float(cy)
    rad = math.radians(-float(yaw_deg))
    lx = dx * math.cos(rad) - dy * math.sin(rad)
    ly = dx * math.sin(rad) + dy * math.cos(rad)
    return abs(lx) <= float(half_len) + float(margin) and abs(ly) <= float(half_wid) + float(margin)


def hit_test_vmf_mprefab_2d(
    mprefabs: Sequence[VmfMprefabInstance],
    x: float,
    y: float,
    *,
    margin_hu: float = 24.0,
) -> VmfMprefabInstance | None:
    """Return the topmost ``VmfMprefabInstance`` whose oriented 2D footprint contains ``(x, y)``."""
    for mp in reversed(mprefabs):
        bmin = mp.scaled_bounds_min_hu
        bmax = mp.scaled_bounds_max_hu
        yaw = float(mp.angles[1])
        lcx = 0.5 * (float(bmin[0]) + float(bmax[0]))
        lcy = 0.5 * (float(bmin[1]) + float(bmax[1]))
        rad = math.radians(yaw)
        cx = float(mp.origin[0]) + lcx * math.cos(rad) - lcy * math.sin(rad)
        cy = float(mp.origin[1]) + lcx * math.sin(rad) + lcy * math.cos(rad)
        hx = max(24.0, 0.5 * (float(bmax[0]) - float(bmin[0])))
        hy = max(24.0, 0.5 * (float(bmax[1]) - float(bmin[1])))
        if _point_in_oriented_rect_2d(x, y, cx, cy, hx, hy, yaw, margin_hu):
            return mp
    return None


def _point_in_polygon_2d(px: float, py: float, poly: Sequence[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def hit_test_procedural_zone_2d(
    zones: Sequence[ProceduralZone],
    x: float,
    y: float,
) -> ProceduralZone | None:
    """Return the topmost :class:`ProceduralZone` whose polygon contains ``(x, y)``."""
    for zone in reversed(zones):
        if len(zone.polygon) >= 3 and _point_in_polygon_2d(float(x), float(y), zone.polygon):
            return zone
    return None


def _ray_aabb_intersect(
    ro: tuple[float, float, float],
    rd: tuple[float, float, float],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> float | None:
    t_min = 0.0
    t_max = 240000.0
    for axis in range(3):
        d = float(rd[axis])
        o = float(ro[axis])
        if abs(d) < 1e-9:
            if o < bmin[axis] or o > bmax[axis]:
                return None
        else:
            t1 = (bmin[axis] - o) / d
            t2 = (bmax[axis] - o) / d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return None
    return t_min if t_min >= 0.0 else (t_max if t_max >= 0.0 else None)


def _ray_obb_z_yaw_intersect(
    ro: tuple[float, float, float],
    rd: tuple[float, float, float],
    origin: tuple[float, float, float],
    yaw_deg: float,
    half_x: float,
    half_y: float,
    z_low: float,
    z_high: float,
) -> float | None:
    rad = math.radians(-float(yaw_deg))
    c, s = math.cos(rad), math.sin(rad)
    dx, dy, dz = ro[0] - origin[0], ro[1] - origin[1], ro[2] - origin[2]
    l_ro = (dx * c - dy * s, dx * s + dy * c, dz)
    l_rd = (rd[0] * c - rd[1] * s, rd[0] * s + rd[1] * c, rd[2])
    return _ray_aabb_intersect(l_ro, l_rd, (-half_x, -half_y, z_low), (half_x, half_y, z_high))


def _is_ref_hidden(quick_hide: "VmfQuickHideState | None", kind: VmfSelectionKind, item_id: str) -> bool:
    if quick_hide is None or not quick_hide.is_active:
        return False
    return quick_hide.is_ref_hidden(VmfSelectionRef(kind, item_id))


def _ray_polygon_prism_intersect(
    ro: tuple[float, float, float],
    rd: tuple[float, float, float],
    vol: VmfBlockVolume,
    z_lo: float,
    z_hi: float,
) -> float | None:
    """Exact 3D ray intersection against an extruded polygonal ``VmfBlockVolume`` over ``[z_lo, z_hi]``."""
    bmin = (vol.bounds_min[0], vol.bounds_min[1], z_lo)
    bmax = (vol.bounds_max[0], vol.bounds_max[1], z_hi)
    if _ray_aabb_intersect(ro, rd, bmin, bmax) is None:
        return None
    if not vol.points_xy or len(vol.points_xy) < 3:
        return _ray_aabb_intersect(ro, rd, bmin, bmax)

    ox, oy, oz = float(ro[0]), float(ro[1]), float(ro[2])
    dx, dy, dz = float(rd[0]), float(rd[1]), float(rd[2])
    if abs(dz) < 1e-9:
        if oz < z_lo or oz > z_hi:
            return None
        tz_lo, tz_hi = 0.0, 240000.0
    else:
        t1 = (z_lo - oz) / dz
        t2 = (z_hi - oz) / dz
        if t1 > t2:
            t1, t2 = t2, t1
        tz_lo, tz_hi = max(0.0, t1), min(240000.0, t2)
        if tz_lo > tz_hi:
            return None

    best_t: float | None = None
    # Check entry cap (top/bottom or origin already inside prism at t=tz_lo)
    px_cap = ox + dx * tz_lo
    py_cap = oy + dy * tz_lo
    if vol.contains_xy(px_cap, py_cap, margin_hu=0.0):
        best_t = tz_lo

    # Check vertical extruded polygon side walls
    pts = vol.points_xy
    n = len(pts)
    for i in range(n):
        ax, ay = float(pts[i][0]), float(pts[i][1])
        bx, by = float(pts[(i + 1) % n][0]), float(pts[(i + 1) % n][1])
        ex, ey = bx - ax, by - ay
        denom = dx * ey - dy * ex
        if abs(denom) < 1e-9:
            continue
        qpx, qpy = ax - ox, ay - oy
        t = (qpx * ey - qpy * ex) / denom
        u = (qpx * dy - qpy * dx) / denom
        if tz_lo <= t <= tz_hi and -1e-6 <= u <= 1.0 + 1e-6:
            hz = oz + dz * t
            if (z_lo - 1e-3) <= hz <= (z_hi + 1e-3):
                if best_t is None or t < best_t:
                    best_t = t
    return best_t


def hit_test_vmf_structure_ray_3d(
    structures: Sequence[VmfBrushStructure],
    ro: tuple[float, float, float],
    rd: tuple[float, float, float],
    *,
    max_z: float | None = None,
    quick_hide: "VmfQuickHideState | None" = None,
) -> tuple[VmfBrushStructure, float] | None:
    """Raycast against visible ``VmfBrushStructure`` oriented bounding boxes; return ``(structure, t)``."""
    best: tuple[VmfBrushStructure, float] | None = None
    cut_z = float(max_z) if max_z is not None else None
    for st in structures:
        if _is_ref_hidden(quick_hide, "structure", st.structure_id):
            continue
        z_base = float(st.origin[2]) + float(st.z_offset_hu)
        z_high = float(st.height_hu) + 16.0
        if cut_z is not None:
            if z_base > cut_z:
                continue
            z_high = min(z_high, cut_z - z_base)
            if z_high < -16.0:
                continue
        t = _ray_obb_z_yaw_intersect(
            ro,
            rd,
            (st.origin[0], st.origin[1], z_base),
            st.yaw_degrees,
            st.length_hu * 0.5 + 12.0,
            st.width_hu * 0.5 + 12.0,
            -16.0,
            z_high,
        )
        if t is not None and (best is None or t < best[1]):
            best = (st, t)
    return best


def hit_test_vmf_instance_ray_3d(
    instances: Sequence[VmfPrefabInstance],
    ro: tuple[float, float, float],
    rd: tuple[float, float, float],
    *,
    max_z: float | None = None,
    quick_hide: "VmfQuickHideState | None" = None,
) -> tuple[VmfPrefabInstance, float] | None:
    """Raycast against visible ``VmfPrefabInstance`` oriented boxes; return ``(instance, t)``."""
    best: tuple[VmfPrefabInstance, float] | None = None
    cut_z = float(max_z) if max_z is not None else None
    for inst in instances:
        if _is_ref_hidden(quick_hide, "instance", inst.instance_id):
            continue
        hx, hy, hz = inst.bounds_half_extents
        z_base = float(inst.origin[2])
        z_high = float(hz) * 2.0 + 12.0
        if cut_z is not None:
            if z_base > cut_z:
                continue
            z_high = min(z_high, cut_z - z_base)
            if z_high < -8.0:
                continue
        t = _ray_obb_z_yaw_intersect(
            ro, rd, inst.origin, inst.angles[1], hx + 12.0, hy + 12.0, -8.0, z_high
        )
        if t is not None and (best is None or t < best[1]):
            best = (inst, t)
    return best


def hit_test_vmf_mprefab_ray_3d(
    mprefabs: Sequence[VmfMprefabInstance],
    ro: tuple[float, float, float],
    rd: tuple[float, float, float],
    *,
    max_z: float | None = None,
    quick_hide: "VmfQuickHideState | None" = None,
) -> tuple[VmfMprefabInstance, float] | None:
    """Raycast against visible ``VmfMprefabInstance`` oriented bounding boxes; return ``(mprefab, t)``."""
    best: tuple[VmfMprefabInstance, float] | None = None
    cut_z = float(max_z) if max_z is not None else None
    for mp in mprefabs:
        if _is_ref_hidden(quick_hide, "mprefab", mp.instance_id):
            continue
        bmin = mp.scaled_bounds_min_hu
        bmax = mp.scaled_bounds_max_hu
        yaw = float(mp.angles[1])
        lcx = 0.5 * (float(bmin[0]) + float(bmax[0]))
        lcy = 0.5 * (float(bmin[1]) + float(bmax[1]))
        rad = math.radians(yaw)
        cx = float(mp.origin[0]) + lcx * math.cos(rad) - lcy * math.sin(rad)
        cy = float(mp.origin[1]) + lcx * math.sin(rad) + lcy * math.cos(rad)
        hx = max(24.0, 0.5 * (float(bmax[0]) - float(bmin[0])))
        hy = max(24.0, 0.5 * (float(bmax[1]) - float(bmin[1])))
        z_lo = min(-8.0, float(bmin[2]) - 8.0)
        z_hi = max(48.0, float(bmax[2]) + 12.0)
        if cut_z is not None:
            z_base = float(mp.origin[2])
            if z_base + float(bmin[2]) > cut_z and z_base > cut_z:
                continue
            z_hi = min(z_hi, cut_z - z_base)
            if z_hi < z_lo:
                continue
        t = _ray_obb_z_yaw_intersect(ro, rd, (cx, cy, float(mp.origin[2])), yaw, hx + 12.0, hy + 12.0, z_lo, z_hi)
        if t is not None and (best is None or t < best[1]):
            best = (mp, t)
    return best


def hit_test_block_volume_ray_3d(
    volumes: Sequence[VmfBlockVolume],
    ro: tuple[float, float, float],
    rd: tuple[float, float, float],
    *,
    max_z: float | None = None,
    quick_hide: "VmfQuickHideState | None" = None,
) -> tuple[VmfBlockVolume, float] | None:
    """Raycast against visible ``VmfBlockVolume`` AABBs or exact extruded polygons; return ``(volume, t)``."""
    best: tuple[VmfBlockVolume, float] | None = None
    cut_z = float(max_z) if max_z is not None else None
    for vol in volumes:
        if _is_ref_hidden(quick_hide, "block_volume", vol.volume_id):
            continue
        z_lo = float(vol.bounds_min[2])
        z_hi = float(vol.bounds_max[2])
        if cut_z is not None:
            if z_lo > cut_z:
                continue
            z_hi = min(z_hi, cut_z)
            if z_hi < z_lo:
                continue
        t = _ray_polygon_prism_intersect(ro, rd, vol, z_lo, z_hi)
        if t is not None and (best is None or t < best[1]):
            best = (vol, t)
    return best


def hit_test_vmf_non_entity_2d(
    overlay: VmfOverlayDocument,
    x: float,
    y: float,
    *,
    route_tolerance_hu: float = 96.0,
    max_z: float | None = None,
    quick_hide: "VmfQuickHideState | None" = None,
    surface: Any = None,
    hide_clip_volumes: bool = False,
) -> VmfSelectionRef | None:
    """Unified 2D pick order for visible non-entity VMF items: structure -> instance -> mprefab -> route -> zone -> foliage."""
    cut_z = float(max_z) if max_z is not None else None

    structs = [
        s
        for s in extract_vmf_structures(overlay)
        if not _is_ref_hidden(quick_hide, "structure", s.structure_id)
        and (cut_z is None or float(s.origin[2]) + float(s.z_offset_hu) <= cut_z)
    ]
    st = hit_test_vmf_structure_2d(structs, x, y)
    if st is not None:
        return VmfSelectionRef("structure", st.structure_id)

    insts = [
        i
        for i in extract_vmf_instances(overlay)
        if not _is_ref_hidden(quick_hide, "instance", i.instance_id)
        and (cut_z is None or float(i.origin[2]) <= cut_z)
    ]
    inst = hit_test_vmf_instance_2d(insts, x, y)
    if inst is not None:
        return VmfSelectionRef("instance", inst.instance_id)

    mps = [
        m
        for m in extract_vmf_mprefabs(overlay)
        if not _is_ref_hidden(quick_hide, "mprefab", m.instance_id)
        and (
            cut_z is None
            or min(float(m.origin[2]), float(m.origin[2]) + float(m.scaled_bounds_min_hu[2])) <= cut_z
        )
    ]
    mp = hit_test_vmf_mprefab_2d(mps, x, y)
    if mp is not None:
        return VmfSelectionRef("mprefab", mp.instance_id)

    if overlay.convex_brushes:
        best_brush_id: str | None = None
        best_brush_z = -1e18
        for brush in overlay.convex_brushes:
            if _is_ref_hidden(quick_hide, "convex_brush", brush.brush_id):
                continue
            if hide_clip_volumes and all(is_clip_tool_material(f.material) for f in brush.faces):
                continue
            bmin, bmax = brush.bounds_min, brush.bounds_max
            if cut_z is not None and float(bmin[2]) > cut_z:
                continue
            if x < float(bmin[0]) - 2.0 or x > float(bmax[0]) + 2.0 or y < float(bmin[1]) - 2.0 or y > float(bmax[1]) + 2.0:
                continue
            hit = brush.raycast_face((float(x), float(y), float(bmax[2]) + 64.0), (0.0, 0.0, -1.0))
            if hit is not None:
                hz = float(bmax[2]) + 64.0 - float(hit[0])
                if cut_z is not None and hz > cut_z + 1e-2:
                    continue
                if hz > best_brush_z:
                    best_brush_z = hz
                    best_brush_id = brush.brush_id
        if best_brush_id is not None:
            return VmfSelectionRef("convex_brush", best_brush_id)

    if overlay.routes:
        rts = [r for r in overlay.routes if not _is_ref_hidden(quick_hide, "overlay_route", r.route_id)]
        rt = hit_test_overlay_route_2d(rts, x, y, tolerance_hu=route_tolerance_hu)
        if rt is not None:
            if cut_z is None or surface is None:
                return VmfSelectionRef("overlay_route", rt.route_id)
            hit = surface.sample_ground(float(x), float(y))
            if hit is None or float(hit.z) <= cut_z:
                return VmfSelectionRef("overlay_route", rt.route_id)

    vols = [
        v
        for v in overlay.block_volumes()
        if not _is_ref_hidden(quick_hide, "block_volume", v.volume_id)
        and (cut_z is None or float(v.bounds_min[2]) <= cut_z)
    ]
    if vols:
        vol = hit_test_block_volume_2d(vols, x, y, margin_hu=0.0)
        if vol is not None:
            return VmfSelectionRef("block_volume", vol.volume_id)

    pzs = [z for z in overlay.procedural_zones if not _is_ref_hidden(quick_hide, "procedural_zone", z.zone_id)]
    pz = hit_test_procedural_zone_2d(pzs, x, y)
    if pz is not None:
        if cut_z is None or surface is None:
            return VmfSelectionRef("procedural_zone", pz.zone_id)
        hit = surface.sample_ground(float(x), float(y))
        if hit is None or float(hit.z) <= cut_z:
            return VmfSelectionRef("procedural_zone", pz.zone_id)
    return None


def hit_test_vmf_non_entity_3d(
    overlay: VmfOverlayDocument,
    ro: tuple[float, float, float],
    rd: tuple[float, float, float],
    surface_hit_xyz: tuple[float, float, float] | None = None,
    *,
    max_z: float | None = None,
    quick_hide: "VmfQuickHideState | None" = None,
    hide_clip_volumes: bool = False,
) -> VmfSelectionRef | None:
    """Unified 3D ray pick for visible structures, instances, mprefabs, routes, block volumes, and procedural zones."""
    if not (
        overlay.brush_group_ops
        or overlay.prefab_instances
        or overlay.routes
        or overlay.helper_volumes
        or overlay.procedural_zones
        or overlay.convex_brushes
    ):
        return None
    from .vmf_non_entity_pick_index import get_non_entity_pick_index_3d

    return get_non_entity_pick_index_3d(overlay).pick_ray(
        ro,
        rd,
        surface_hit_xyz=surface_hit_xyz,
        max_z=max_z,
        quick_hide=quick_hide,
        hide_clip_volumes=hide_clip_volumes,
    )


def describe_vmf_selection_ref(
    backend: VmfOverlaySceneBackend,
    ref: VmfSelectionRef,
) -> tuple[str, tuple[float, float, float]] | None:
    """Return ``(human_label, center_xyz)`` if *ref* still exists in *backend*, else ``None``."""
    from .vmf_object_adapters import describe_vmf_object

    desc = describe_vmf_object(backend, ref)
    return (desc.label, desc.origin) if desc is not None else None


def project_vmf_objects_in_screen_rect_3d(
    backend: VmfOverlaySceneBackend,
    mvp: np.ndarray,
    z_scale: float,
    viewport_width: float,
    viewport_height: float,
    rect_xyxy: tuple[float, float, float, float],
    *,
    include_props: bool = True,
    max_z: float | None = None,
    return_refs: bool = False,
) -> tuple[Any, ...]:
    """Return visible editable VMF entity IDs (or all 7 ``VmfSelectionRef`` types when ``return_refs=True``) in *rect_xyxy*."""
    from .vmf_object_adapters import project_vmf_refs_in_screen_rect_3d

    refs = project_vmf_refs_in_screen_rect_3d(
        backend,
        mvp,
        z_scale,
        viewport_width,
        viewport_height,
        rect_xyxy,
        include_props=include_props,
        max_z=max_z,
    )
    if return_refs:
        return refs
    return tuple(r.item_id for r in refs if r.kind == "entity")


# ---------------------------------------------------------------------- Unified Move, Delete & Clipboard


def move_vmf_selection_ref(
    backend: VmfOverlaySceneBackend,
    ref: VmfSelectionRef,
    target_xyz: tuple[float, float, float],
    *,
    ground_snap: bool = True,
    record_history: bool = True,
) -> bool:
    """Move any unified VMF selection target to *target_xyz* (live preview or 1-Undo commit)."""
    tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    ov = backend.overlay
    if ref.kind == "entity":
        return (
            backend.move_object(
                ref.item_id, origin=(tx, ty, tz), ground_snap=ground_snap, record_history=record_history
            )
            is not None
        )
    if ref.kind == "structure":
        st = next((s for s in extract_vmf_structures(ov) if s.structure_id == ref.item_id), None)
        if st is None:
            return False
        origin = sample_grounded_origin(backend.surface, tx, ty, fallback_z=tz) if ground_snap else (tx, ty, tz)
        nxt = upsert_vmf_structure(ov, replace(st, origin=origin))
        backend.apply_overlay(nxt, record_history=record_history, preview_key=f"structure:{st.structure_id}")
        return True
    if ref.kind == "instance":
        inst = next((i for i in extract_vmf_instances(ov) if i.instance_id == ref.item_id), None)
        if inst is None:
            return False
        origin = sample_grounded_origin(backend.surface, tx, ty, fallback_z=tz) if ground_snap else (tx, ty, tz)
        nxt = upsert_vmf_instance(ov, replace(inst, origin=origin))
        backend.apply_overlay(nxt, record_history=record_history, preview_key=f"instance:{inst.instance_id}")
        return True
    if ref.kind == "mprefab":
        mp = next((m for m in extract_vmf_mprefabs(ov) if m.instance_id == ref.item_id), None)
        if mp is None:
            return False
        origin = sample_grounded_origin(backend.surface, tx, ty, fallback_z=tz) if ground_snap else (tx, ty, tz)
        nxt = upsert_vmf_mprefab(ov, replace(mp, origin=origin))
        backend.apply_overlay(nxt, record_history=record_history, preview_key=f"mprefab:{mp.instance_id}")
        return True
    if ref.kind == "convex_brush":
        brush = next((b for b in ov.convex_brushes if b.brush_id == ref.item_id), None)
        if brush is None:
            return False
        cx, cy, cz = brush.origin
        dx, dy = tx - cx, ty - cy
        if ground_snap:
            hit = backend.surface.sample_ground(tx, ty, ref_z=cz)
            if hit is not None:
                dz = float(hit.z) - float(brush.bounds_min[2])
            else:
                dz = tz - cz
        else:
            dz = tz - cz
        moved_brush = brush.translated(dx, dy, dz, texture_lock=True)
        backend.apply_overlay(
            ov.with_convex_brush(moved_brush),
            record_history=record_history,
            preview_key=f"convex_brush:{brush.brush_id}",
        )
        return True
    if ref.kind == "block_volume":
        vol = next((v for v in ov.block_volumes() if v.volume_id == ref.item_id), None)
        if vol is None:
            return False
        cx, cy, cz = volume_centroid_xyz(vol)
        dx, dy = tx - cx, ty - cy
        if ground_snap:
            hit_dst = backend.surface.sample_ground(tx, ty, ref_z=cz)
            hit_src = backend.surface.sample_ground(cx, cy, ref_z=cz)
            if hit_dst is not None and hit_src is not None:
                dz = float(hit_dst.z) - float(hit_src.z)
            elif hit_dst is not None:
                dz = (float(hit_dst.z) + 0.5 * (float(vol.bounds_max[2]) - float(vol.bounds_min[2]))) - cz
            else:
                dz = tz - cz
        else:
            dz = tz - cz
        moved_pts = tuple((px + dx, py + dy) for px, py in vol.points_xy) if vol.points_xy else ()
        moved = replace(
            vol,
            bounds_min=(vol.bounds_min[0] + dx, vol.bounds_min[1] + dy, vol.bounds_min[2] + dz),
            bounds_max=(vol.bounds_max[0] + dx, vol.bounds_max[1] + dy, vol.bounds_max[2] + dz),
            points_xy=moved_pts,
        )
        backend.apply_overlay(
            ov.with_block_volumes((moved,)),
            record_history=record_history,
            preview_key=f"block_volume:{vol.volume_id}",
        )
        return True
    if ref.kind == "overlay_route":
        rt = next((r for r in ov.routes if r.route_id == ref.item_id), None)
        if rt is None or not rt.points:
            return False
        cx = sum(p[0] for p in rt.points) / len(rt.points)
        cy = sum(p[1] for p in rt.points) / len(rt.points)
        dx, dy = tx - cx, ty - cy
        moved = replace(rt, points=tuple((p[0] + dx, p[1] + dy) for p in rt.points))
        backend.apply_overlay(
            ov.with_route(moved),
            record_history=record_history,
            preview_key=f"overlay_route:{rt.route_id}",
        )
        return True
    if ref.kind == "procedural_zone":
        pz = next((z for z in ov.procedural_zones if z.zone_id == ref.item_id), None)
        if pz is None or not pz.polygon:
            return False
        cx = sum(p[0] for p in pz.polygon) / len(pz.polygon)
        cy = sum(p[1] for p in pz.polygon) / len(pz.polygon)
        dx, dy = tx - cx, ty - cy
        moved = replace(pz, polygon=tuple((p[0] + dx, p[1] + dy) for p in pz.polygon))
        backend.apply_overlay(
            ov.with_procedural_zone(moved),
            record_history=record_history,
            preview_key=f"proc_zone:{pz.zone_id}",
        )
        return True
    return False


def delete_vmf_selection_refs(
    backend: VmfOverlaySceneBackend,
    refs: Sequence[VmfSelectionRef],
    *,
    record_history: bool = True,
) -> int:
    """Delete any mix of entities, zones, routes, foliage zones, structures, instances, and mprefabs in 1 Undo."""
    if not refs:
        return 0
    doc = backend.overlay
    deleted = 0
    struct_ids: list[str] = []
    inst_ids: list[str] = []
    vol_ids: list[str] = []
    mprefab_ids: list[str] = []
    brush_ids: list[str] = []

    for ref in refs:
        if ref.kind == "entity":
            obj = backend.objects.get(ref.item_id)
            if obj is None or obj.locked or obj.origin_layer == "procedural_zone":
                continue
            if obj.hammer_id is not None:
                doc = doc.with_entity_delete(obj.hammer_id)
            else:
                doc = doc.without_added_entity(obj.object_id)
            deleted += 1
        elif ref.kind == "block_volume":
            vol_ids.append(ref.item_id)
        elif ref.kind == "overlay_route":
            nxt = doc.without_route(ref.item_id)
            if nxt != doc:
                doc = nxt
                deleted += 1
        elif ref.kind == "procedural_zone":
            nxt = doc.without_procedural_zone(ref.item_id)
            if nxt != doc:
                doc = nxt
                deleted += 1
        elif ref.kind == "structure":
            struct_ids.append(ref.item_id)
        elif ref.kind == "instance":
            inst_ids.append(ref.item_id)
        elif ref.kind == "mprefab":
            mprefab_ids.append(ref.item_id)
        elif ref.kind == "convex_brush":
            brush_ids.append(ref.item_id)

    if vol_ids:
        before = len(doc.block_volumes())
        doc = doc.without_block_volumes(vol_ids)
        deleted += max(0, before - len(doc.block_volumes()))
    if struct_ids:
        before = len(extract_vmf_structures(doc))
        doc = remove_vmf_structures(doc, struct_ids)
        deleted += max(0, before - len(extract_vmf_structures(doc)))
    if inst_ids:
        before = len(extract_vmf_instances(doc))
        doc = remove_vmf_instances(doc, inst_ids)
        deleted += max(0, before - len(extract_vmf_instances(doc)))
    for mid in mprefab_ids:
        nxt = remove_vmf_mprefab(doc, mid)
        if nxt != doc:
            doc = nxt
            deleted += 1
    if brush_ids:
        before = len(doc.convex_brushes)
        doc = doc.without_convex_brushes(brush_ids)
        deleted += max(0, before - len(doc.convex_brushes))

    if deleted > 0 and doc != backend.overlay:
        backend.apply_overlay(doc, record_history=record_history)
    return deleted


__all__ = [
    "PICKABLE_VMF_ENTITY_KINDS",
    "VmfClipboardConvexBrushItem",
    "VmfClipboardEntityItem",
    "VmfClipboardInstanceItem",
    "VmfClipboardMprefabItem",
    "VmfClipboardProceduralZoneItem",
    "VmfClipboardRouteItem",
    "VmfClipboardSnapshot",
    "VmfClipboardStructureItem",
    "VmfClipboardVolumeItem",
    "VmfSelectionKind",
    "VmfSelectionRef",
    "copy_vmf_selection_to_clipboard",
    "delete_vmf_selection_refs",
    "describe_vmf_selection_ref",
    "hit_test_block_volume_ray_3d",
    "hit_test_procedural_zone_2d",
    "hit_test_vmf_instance_ray_3d",
    "hit_test_vmf_mprefab_2d",
    "hit_test_vmf_mprefab_ray_3d",
    "hit_test_vmf_non_entity_2d",
    "hit_test_vmf_non_entity_3d",
    "hit_test_vmf_structure_ray_3d",
    "move_vmf_selection_ref",
    "paste_vmf_clipboard_at",
    "project_vmf_objects_in_screen_rect_3d",
]
