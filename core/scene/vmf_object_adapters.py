"""Unified pure-core adapter layer over all 7 VMF scene object types (Wave 3.2).

Provides uniform descriptors, surface/apex Z sampling, gizmo target resolution,
atomic 1-Undo multi-selection translation & rotation, visibility filtering
(Quick-Hide + Z-Cutaway), and 2D/3D marquee projection across:
``entity``, ``block_volume``, ``overlay_route``, ``procedural_zone``,
``structure``, ``instance``, and ``mprefab``.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from ..convex_brush_uv import is_clip_tool_material
from ..mprefab import extract_vmf_mprefabs, upsert_vmf_mprefab
from .transform_gizmo import GizmoHandle
from .vmf_backend_ops import build_move_object_overlay
from .vmf_structures import (
    extract_vmf_instances,
    extract_vmf_structures,
    upsert_vmf_instance,
    upsert_vmf_structure,
)
from .vmf_zone_edit import volume_centroid_xyz

if TYPE_CHECKING:
    from .vmf_backend import VmfOverlaySceneBackend
    from .vmf_quick_hide import VmfQuickHideState
    from .vmf_selection import VmfSelectionRef

XY_TRANSLATE_GIZMO_HANDLES: frozenset[GizmoHandle] = frozenset(("x", "y", "xy"))
TRANSLATE_ONLY_GIZMO_HANDLES: frozenset[GizmoHandle] = frozenset(("x", "y", "z", "xy", "xz", "yz"))
YAW_ONLY_GIZMO_HANDLES: frozenset[GizmoHandle] = frozenset(("x", "y", "z", "xy", "xz", "yz", "rot_z"))
FULL_ROTATE_GIZMO_HANDLES: frozenset[GizmoHandle] = frozenset(
    ("x", "y", "z", "xy", "xz", "yz", "rot_x", "rot_y", "rot_z")
)
FULL_ENTITY_GIZMO_HANDLES: frozenset[GizmoHandle] = frozenset(
    ("x", "y", "z", "xy", "xz", "yz", "rot_x", "rot_y", "rot_z", "center_normal")
)
_PROP_FILTER_KINDS: frozenset[str] = frozenset(("prop", "resource_prop", "building", "crate"))


@dataclass(frozen=True)
class VmfObjectDescriptor:
    """Uniform geometric & capability snapshot for any of the 7 editable VMF object types."""

    ref: "VmfSelectionRef"
    label: str
    origin: tuple[float, float, float]
    angles: tuple[float, float, float]
    classname: str
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    allowed_gizmo_handles: frozenset[GizmoHandle]
    can_rotate_3d: bool
    can_rotate_yaw: bool
    can_normal_snap: bool


@dataclass(frozen=True)
class VmfGizmoTarget:
    """Resolved 3D Transform Gizmo target covering single or multi-selection across all 7 types."""

    refs: tuple["VmfSelectionRef", ...]
    primary_ref: "VmfSelectionRef"
    pivot_xyz: tuple[float, float, float]
    angles_pyr: tuple[float, float, float]
    classname: str
    allowed_handles: frozenset[GizmoHandle]
    is_multi: bool


def sample_points_surface_z(
    backend: Any,
    points_xy: Sequence[tuple[float, float]],
    *,
    centroid_xy: tuple[float, float] | None = None,
) -> float:
    """Sample real surface/apex Z for 2D-draped overlay items (routes, procedural zones)."""
    surface = getattr(backend, "surface", None)
    if surface is None or not points_xy:
        return 0.0
    sample_fn = getattr(surface, "sample_ground", None)
    if not callable(sample_fn):
        bounds = getattr(surface, "bounds", None)
        return float(getattr(bounds, "min_z", 0.0)) if bounds is not None else 0.0

    probes: list[tuple[float, float]] = []
    if centroid_xy is not None:
        probes.append((float(centroid_xy[0]), float(centroid_xy[1])))
    else:
        cx = sum(float(p[0]) for p in points_xy) / float(len(points_xy))
        cy = sum(float(p[1]) for p in points_xy) / float(len(points_xy))
        probes.append((cx, cy))

    n = len(points_xy)
    step = max(1, n // 16)
    for idx in range(0, n, step):
        probes.append((float(points_xy[idx][0]), float(points_xy[idx][1])))
    if n > 1 and (n - 1) % step != 0:
        probes.append((float(points_xy[-1][0]), float(points_xy[-1][1])))

    hits_z: list[float] = []
    for px, py in probes:
        hit = sample_fn(px, py)
        if hit is not None and math.isfinite(float(hit.z)):
            hits_z.append(float(hit.z))
    if hits_z:
        return max(hits_z)
    bounds = getattr(surface, "bounds", None)
    return float(getattr(bounds, "min_z", 0.0)) if bounds is not None else 0.0


def describe_vmf_object(
    backend: "VmfOverlaySceneBackend",
    ref: "VmfSelectionRef",
) -> VmfObjectDescriptor | None:
    """Return a uniform :class:`VmfObjectDescriptor` for any of the 7 ``VmfSelectionRef`` kinds."""
    ov = backend.overlay
    if ref.kind == "entity":
        obj = backend.objects.get(ref.item_id)
        if obj is None:
            return None
        ox, oy, oz = float(obj.origin[0]), float(obj.origin[1]), float(obj.origin[2])
        if obj.bounds_min is not None and obj.bounds_max is not None:
            bmin = (ox + float(obj.bounds_min[0]), oy + float(obj.bounds_min[1]), oz + float(obj.bounds_min[2]))
            bmax = (ox + float(obj.bounds_max[0]), oy + float(obj.bounds_max[1]), oz + float(obj.bounds_max[2]))
        else:
            r = max(16.0, float(obj.footprint_radius_hu))
            bmin = (ox - r, oy - r, oz)
            bmax = (ox + r, oy + r, oz + 72.0)
        return VmfObjectDescriptor(
            ref=ref,
            label=f"{obj.classname} ({obj.object_id})",
            origin=(ox, oy, oz),
            angles=(float(obj.angles[0]), float(obj.angles[1]), float(obj.angles[2])),
            classname=str(obj.classname or ""),
            bounds_min=bmin,
            bounds_max=bmax,
            allowed_gizmo_handles=FULL_ENTITY_GIZMO_HANDLES,
            can_rotate_3d=True,
            can_rotate_yaw=True,
            can_normal_snap=True,
        )

    if ref.kind == "structure":
        st = next((s for s in extract_vmf_structures(ov) if s.structure_id == ref.item_id), None)
        if st is None:
            return None
        ox, oy, oz = float(st.origin[0]), float(st.origin[1]), float(st.origin[2])
        zb = oz + float(st.z_offset_hu)
        rad = max(float(st.length_hu), float(st.width_hu)) * 0.5
        return VmfObjectDescriptor(
            ref=ref,
            label=f"Structure {st.label or st.kind} ({st.structure_id})",
            origin=(ox, oy, oz),
            angles=(0.0, float(st.yaw_degrees) % 360.0, 0.0),
            classname="func_detail",
            bounds_min=(ox - rad, oy - rad, zb),
            bounds_max=(ox + rad, oy + rad, zb + float(st.height_hu)),
            allowed_gizmo_handles=YAW_ONLY_GIZMO_HANDLES,
            can_rotate_3d=False,
            can_rotate_yaw=True,
            can_normal_snap=False,
        )

    if ref.kind == "instance":
        inst = next((i for i in extract_vmf_instances(ov) if i.instance_id == ref.item_id), None)
        if inst is None:
            return None
        ox, oy, oz = float(inst.origin[0]), float(inst.origin[1]), float(inst.origin[2])
        hx, hy, hz = inst.bounds_half_extents
        r = max(float(hx), float(hy))
        return VmfObjectDescriptor(
            ref=ref,
            label=f"func_instance ({inst.instance_id})",
            origin=(ox, oy, oz),
            angles=(float(inst.angles[0]), float(inst.angles[1]), float(inst.angles[2])),
            classname="func_instance",
            bounds_min=(ox - r, oy - r, oz),
            bounds_max=(ox + r, oy + r, oz + float(hz) * 2.0),
            allowed_gizmo_handles=FULL_ROTATE_GIZMO_HANDLES,
            can_rotate_3d=True,
            can_rotate_yaw=True,
            can_normal_snap=False,
        )

    if ref.kind == "mprefab":
        mp = next((m for m in extract_vmf_mprefabs(ov) if m.instance_id == ref.item_id), None)
        if mp is None:
            return None
        ox, oy, oz = float(mp.origin[0]), float(mp.origin[1]), float(mp.origin[2])
        bmin = mp.scaled_bounds_min_hu
        bmax = mp.scaled_bounds_max_hu
        lcx = 0.5 * (float(bmin[0]) + float(bmax[0]))
        lcy = 0.5 * (float(bmin[1]) + float(bmax[1]))
        rad = math.radians(float(mp.angles[1]))
        cx = ox + lcx * math.cos(rad) - lcy * math.sin(rad)
        cy = oy + lcx * math.sin(rad) + lcy * math.cos(rad)
        hx = max(24.0, 0.5 * (float(bmax[0]) - float(bmin[0])))
        hy = max(24.0, 0.5 * (float(bmax[1]) - float(bmin[1])))
        r = max(hx, hy)
        return VmfObjectDescriptor(
            ref=ref,
            label=f"Blender .mprefab {mp.asset_id} ({mp.instance_id})",
            origin=(ox, oy, oz),
            angles=(float(mp.angles[0]), float(mp.angles[1]), float(mp.angles[2])),
            classname="mprefab",
            bounds_min=(cx - r, cy - r, oz + float(bmin[2])),
            bounds_max=(cx + r, cy + r, oz + float(bmax[2])),
            allowed_gizmo_handles=FULL_ROTATE_GIZMO_HANDLES,
            can_rotate_3d=True,
            can_rotate_yaw=True,
            can_normal_snap=False,
        )

    if ref.kind == "convex_brush":
        brush = next((b for b in ov.convex_brushes if b.brush_id == ref.item_id), None)
        if brush is None:
            return None
        bent = ov.brush_entity_by_id(brush.brush_entity_id) if brush.brush_entity_id and hasattr(ov, "brush_entity_by_id") else None
        eff_cls = bent.classname if bent is not None else brush.target_class
        eff_lbl = (
            f"{bent.targetname or bent.classname} ({brush.brush_id})"
            if bent is not None
            else f"Brush {brush.label or brush.target_class} ({brush.brush_id})"
        )
        return VmfObjectDescriptor(
            ref=ref,
            label=eff_lbl,
            origin=brush.origin,
            angles=(0.0, 0.0, 0.0),
            classname=eff_cls,
            bounds_min=brush.bounds_min,
            bounds_max=brush.bounds_max,
            allowed_gizmo_handles=FULL_ROTATE_GIZMO_HANDLES,
            can_rotate_3d=True,
            can_rotate_yaw=True,
            can_normal_snap=False,
        )

    if ref.kind == "block_volume":
        vol = next((v for v in ov.block_volumes() if v.volume_id == ref.item_id), None)
        if vol is None:
            return None
        return VmfObjectDescriptor(
            ref=ref,
            label=f"Zone {vol.label or vol.kind} ({vol.volume_id})",
            origin=volume_centroid_xyz(vol),
            angles=(0.0, 0.0, 0.0),
            classname=f"block_volume:{vol.resolved_zone_kind.value}",
            bounds_min=vol.bounds_min,
            bounds_max=vol.bounds_max,
            allowed_gizmo_handles=TRANSLATE_ONLY_GIZMO_HANDLES,
            can_rotate_3d=False,
            can_rotate_yaw=False,
            can_normal_snap=False,
        )

    if ref.kind == "overlay_route":
        rt = next((r for r in ov.routes if r.route_id == ref.item_id), None)
        if rt is None or not rt.points:
            return None
        xs = [float(p[0]) for p in rt.points]
        ys = [float(p[1]) for p in rt.points]
        cx, cy = sum(xs) / float(len(xs)), sum(ys) / float(len(ys))
        sz = sample_points_surface_z(backend, rt.points, centroid_xy=(cx, cy))
        return VmfObjectDescriptor(
            ref=ref,
            label=f"Route {rt.route_id}",
            origin=(cx, cy, sz),
            angles=(0.0, 0.0, 0.0),
            classname="overlay_route",
            bounds_min=(min(xs), min(ys), sz),
            bounds_max=(max(xs), max(ys), sz + 36.0),
            allowed_gizmo_handles=XY_TRANSLATE_GIZMO_HANDLES,
            can_rotate_3d=False,
            can_rotate_yaw=False,
            can_normal_snap=False,
        )

    if ref.kind == "procedural_zone":
        pz = next((z for z in ov.procedural_zones if z.zone_id == ref.item_id), None)
        if pz is None or not pz.polygon:
            return None
        xs = [float(p[0]) for p in pz.polygon]
        ys = [float(p[1]) for p in pz.polygon]
        cx, cy = sum(xs) / float(len(xs)), sum(ys) / float(len(ys))
        sz = sample_points_surface_z(backend, pz.polygon, centroid_xy=(cx, cy))
        return VmfObjectDescriptor(
            ref=ref,
            label=f"Foliage Zone {pz.zone_id}",
            origin=(cx, cy, sz),
            angles=(0.0, 0.0, 0.0),
            classname="procedural_zone",
            bounds_min=(min(xs), min(ys), sz),
            bounds_max=(max(xs), max(ys), sz + 48.0),
            allowed_gizmo_handles=XY_TRANSLATE_GIZMO_HANDLES,
            can_rotate_3d=False,
            can_rotate_yaw=False,
            can_normal_snap=False,
        )
    return None


def iter_all_vmf_selection_refs(
    backend: "VmfOverlaySceneBackend",
    *,
    include_entities: bool = True,
) -> tuple["VmfSelectionRef", ...]:
    """Return every currently existing editable :class:`VmfSelectionRef` across all 7 object types."""
    from .vmf_selection import PICKABLE_VMF_ENTITY_KINDS, VmfSelectionRef

    out: list[VmfSelectionRef] = []
    if include_entities:
        for obj in backend.objects.active_objects():
            if obj.locked or obj.origin_layer == "procedural_zone":
                continue
            if obj.kind in PICKABLE_VMF_ENTITY_KINDS:
                out.append(VmfSelectionRef("entity", obj.object_id))
    ov = backend.overlay
    for st in extract_vmf_structures(ov):
        out.append(VmfSelectionRef("structure", st.structure_id))
    for inst in extract_vmf_instances(ov):
        out.append(VmfSelectionRef("instance", inst.instance_id))
    for mp in extract_vmf_mprefabs(ov):
        out.append(VmfSelectionRef("mprefab", mp.instance_id))
    for vol in ov.block_volumes():
        out.append(VmfSelectionRef("block_volume", vol.volume_id))
    for rt in ov.routes:
        out.append(VmfSelectionRef("overlay_route", rt.route_id))
    for pz in ov.procedural_zones:
        out.append(VmfSelectionRef("procedural_zone", pz.zone_id))
    for brush in ov.convex_brushes:
        out.append(VmfSelectionRef("convex_brush", brush.brush_id))
    return tuple(out)


def is_vmf_ref_visible(
    backend: "VmfOverlaySceneBackend",
    ref: "VmfSelectionRef",
    *,
    max_z: float | None = None,
    include_props: bool = True,
    quick_hide: "VmfQuickHideState | None" = None,
) -> bool:
    """Return True if *ref* is not hidden by visgroups/Quick-Hide and not clipped above *max_z*."""
    qh = quick_hide if quick_hide is not None else getattr(backend, "quick_hide_state", None)
    if qh is not None and qh.is_ref_hidden(ref):
        return False
    cut_z = float(max_z) if max_z is not None else None
    if ref.kind == "entity":
        obj = backend.objects.get(ref.item_id)
        if obj is None or obj.locked or obj.origin_layer == "procedural_zone":
            return False
        hidden_vg = (
            backend.visgroup_hidden_object_ids()
            if hasattr(backend, "visgroup_hidden_object_ids")
            else frozenset()
        )
        if obj.object_id in hidden_vg:
            return False
        if not include_props and obj.kind in _PROP_FILTER_KINDS:
            return False
        if cut_z is not None and float(obj.origin[2]) > cut_z:
            return False
        return True
    desc = describe_vmf_object(backend, ref)
    if desc is None:
        return False
    if cut_z is not None and float(desc.bounds_min[2]) > cut_z:
        return False
    return True


def resolve_vmf_gizmo_target(
    backend: "VmfOverlaySceneBackend",
    refs: Sequence["VmfSelectionRef"],
) -> VmfGizmoTarget | None:
    """Resolve a 3D Transform Gizmo target across any single or multi-selection of the 7 object types."""
    if not refs:
        return None
    qh = getattr(backend, "quick_hide_state", None)
    hidden_vg = (
        backend.visgroup_hidden_object_ids()
        if hasattr(backend, "visgroup_hidden_object_ids")
        else frozenset()
    )
    descs: list[VmfObjectDescriptor] = []
    seen: set["VmfSelectionRef"] = set()
    for ref in refs:
        if ref in seen:
            continue
        if qh is not None and qh.is_ref_hidden(ref):
            continue
        if ref.kind == "entity":
            obj = backend.objects.get(ref.item_id)
            if obj is None or obj.locked or obj.origin_layer == "procedural_zone" or obj.object_id in hidden_vg:
                continue
        desc = describe_vmf_object(backend, ref)
        if desc is not None:
            seen.add(ref)
            descs.append(desc)
    if not descs:
        return None
    if len(descs) == 1:
        d = descs[0]
        return VmfGizmoTarget(
            refs=(d.ref,),
            primary_ref=d.ref,
            pivot_xyz=d.origin,
            angles_pyr=d.angles,
            classname=d.classname,
            allowed_handles=d.allowed_gizmo_handles,
            is_multi=False,
        )
    n = float(len(descs))
    px = sum(d.origin[0] for d in descs) / n
    py = sum(d.origin[1] for d in descs) / n
    pz = sum(d.origin[2] for d in descs) / n
    has_z = any(d.ref.kind not in ("overlay_route", "procedural_zone") for d in descs)
    return VmfGizmoTarget(
        refs=tuple(d.ref for d in descs),
        primary_ref=descs[0].ref,
        pivot_xyz=(px, py, pz),
        angles_pyr=(0.0, 0.0, 0.0),
        classname="",
        allowed_handles=TRANSLATE_ONLY_GIZMO_HANDLES if has_z else XY_TRANSLATE_GIZMO_HANDLES,
        is_multi=True,
    )


def translate_vmf_refs_in_overlay(
    backend: "VmfOverlaySceneBackend",
    refs: Sequence["VmfSelectionRef"],
    delta_xyz: tuple[float, float, float],
    *,
    record_history: bool = True,
    preview_key: str | None = None,
) -> bool:
    """Translate ANY combination of the 7 VMF object types by *delta_xyz* in 1 atomic Undo step."""
    dx, dy, dz = float(delta_xyz[0]), float(delta_xyz[1]), float(delta_xyz[2])
    if not refs:
        return False
    zero_delta = abs(dx) < 1e-9 and abs(dy) < 1e-9 and abs(dz) < 1e-9
    if zero_delta and not (record_history and backend.history.has_active_preview):
        return False

    doc = backend.overlay
    structs_by_id = {s.structure_id: s for s in extract_vmf_structures(doc)}
    insts_by_id = {i.instance_id: i for i in extract_vmf_instances(doc)}
    mps_by_id = {m.instance_id: m for m in extract_vmf_mprefabs(doc)}
    vols_by_id = {v.volume_id: v for v in doc.block_volumes()}
    routes_by_id = {r.route_id: r for r in doc.routes}
    pzones_by_id = {z.zone_id: z for z in doc.procedural_zones}
    brushes_by_id = {b.brush_id: b for b in doc.convex_brushes}
    moved_any = False
    seen: set["VmfSelectionRef"] = set()

    for ref in refs:
        if ref in seen:
            continue
        seen.add(ref)
        if ref.kind == "entity":
            obj = backend.objects.get(ref.item_id)
            if obj is None or obj.locked or obj.origin_layer == "procedural_zone":
                continue
            new_origin = (obj.origin[0] + dx, obj.origin[1] + dy, obj.origin[2] + dz)
            nxt = build_move_object_overlay(
                doc,
                obj,
                getattr(backend, "_base_by_hammer_id", {}),
                backend.surface,
                origin=new_origin,
                angles=None,
                ground_snap=False,
            )
            if nxt is not None and nxt != doc:
                doc = nxt
                moved_any = True
        elif ref.kind == "structure":
            st = structs_by_id.get(ref.item_id)
            if st is not None:
                doc = upsert_vmf_structure(
                    doc,
                    replace(st, origin=(st.origin[0] + dx, st.origin[1] + dy, st.origin[2] + dz)),
                )
                moved_any = True
        elif ref.kind == "instance":
            inst = insts_by_id.get(ref.item_id)
            if inst is not None:
                doc = upsert_vmf_instance(
                    doc,
                    replace(inst, origin=(inst.origin[0] + dx, inst.origin[1] + dy, inst.origin[2] + dz)),
                )
                moved_any = True
        elif ref.kind == "mprefab":
            mp = mps_by_id.get(ref.item_id)
            if mp is not None:
                doc = upsert_vmf_mprefab(
                    doc,
                    replace(mp, origin=(mp.origin[0] + dx, mp.origin[1] + dy, mp.origin[2] + dz)),
                )
                moved_any = True
        elif ref.kind == "block_volume":
            vol = vols_by_id.get(ref.item_id)
            if vol is not None:
                mpts = tuple((px + dx, py + dy) for px, py in vol.points_xy) if vol.points_xy else ()
                moved_vol = replace(
                    vol,
                    bounds_min=(vol.bounds_min[0] + dx, vol.bounds_min[1] + dy, vol.bounds_min[2] + dz),
                    bounds_max=(vol.bounds_max[0] + dx, vol.bounds_max[1] + dy, vol.bounds_max[2] + dz),
                    points_xy=mpts,
                )
                doc = doc.with_block_volumes((moved_vol,))
                moved_any = True
        elif ref.kind == "overlay_route":
            rt = routes_by_id.get(ref.item_id)
            if rt is not None and rt.points:
                doc = doc.with_route(replace(rt, points=tuple((p[0] + dx, p[1] + dy) for p in rt.points)))
                moved_any = True
        elif ref.kind == "procedural_zone":
            pz = pzones_by_id.get(ref.item_id)
            if pz is not None and pz.polygon:
                doc = doc.with_procedural_zone(
                    replace(pz, polygon=tuple((p[0] + dx, p[1] + dy) for p in pz.polygon))
                )
                moved_any = True
        elif ref.kind == "convex_brush":
            brush = brushes_by_id.get(ref.item_id)
            if brush is not None:
                doc = doc.with_convex_brush(brush.translated(dx, dy, dz, texture_lock=True))
                moved_any = True

    moved_brush_ids = [ref.item_id for ref in refs if ref.kind == "convex_brush" and ref.item_id in brushes_by_id]
    if moved_brush_ids and doc.brush_entities:
        from ..brush_entities import translate_brush_entities_for_moved_brushes

        nxt_bents = translate_brush_entities_for_moved_brushes(
            moved_brush_ids, doc.convex_brushes, doc.brush_entities, dx, dy, dz
        )
        if nxt_bents != doc.brush_entities:
            doc = replace(doc, brush_entities=nxt_bents)

    if not moved_any and not (record_history and backend.history.has_active_preview):
        return False
    pkey = preview_key or (f"gizmo:{refs[0].kind}:{refs[0].item_id}" if len(refs) == 1 else "gizmo:multi")
    backend.apply_overlay(doc, record_history=record_history, preview_key=pkey)
    return True


def apply_vmf_gizmo_transform_in_overlay(
    backend: "VmfOverlaySceneBackend",
    refs: Sequence["VmfSelectionRef"],
    *,
    delta_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    origin: tuple[float, float, float] | None = None,
    angles: tuple[float, float, float] | None = None,
    record_history: bool = True,
) -> bool:
    """Apply a 3D Transform Gizmo drag (single-ref move/rotate or multi-ref move) in 1 Undo."""
    if not refs:
        return False
    if len(refs) > 1:
        return translate_vmf_refs_in_overlay(
            backend,
            refs,
            delta_xyz,
            record_history=record_history,
            preview_key="gizmo:multi",
        )
    ref = refs[0]
    if ref.kind == "entity":
        return (
            backend.move_object(
                ref.item_id,
                origin=origin,
                angles=angles,
                ground_snap=False,
                record_history=record_history,
                sync_light_pitch=angles is not None,
            )
            is not None
        )
    ov = backend.overlay
    pkey = f"gizmo:{ref.kind}:{ref.item_id}"
    if ref.kind == "structure":
        st = next((s for s in extract_vmf_structures(ov) if s.structure_id == ref.item_id), None)
        if st is None:
            return False
        new_orig = (float(origin[0]), float(origin[1]), float(origin[2])) if origin is not None else (
            st.origin[0] + delta_xyz[0], st.origin[1] + delta_xyz[1], st.origin[2] + delta_xyz[2]
        )
        new_yaw = float(angles[1]) % 360.0 if angles is not None else st.yaw_degrees
        doc = upsert_vmf_structure(ov, replace(st, origin=new_orig, yaw_degrees=new_yaw))
        backend.apply_overlay(doc, record_history=record_history, preview_key=pkey)
        return True
    if ref.kind == "instance":
        inst = next((i for i in extract_vmf_instances(ov) if i.instance_id == ref.item_id), None)
        if inst is None:
            return False
        new_orig = (float(origin[0]), float(origin[1]), float(origin[2])) if origin is not None else (
            inst.origin[0] + delta_xyz[0], inst.origin[1] + delta_xyz[1], inst.origin[2] + delta_xyz[2]
        )
        new_ang = (
            (float(angles[0]), float(angles[1]), float(angles[2]))
            if angles is not None
            else inst.angles
        )
        doc = upsert_vmf_instance(ov, replace(inst, origin=new_orig, angles=new_ang))
        backend.apply_overlay(doc, record_history=record_history, preview_key=pkey)
        return True
    if ref.kind == "mprefab":
        mp = next((m for m in extract_vmf_mprefabs(ov) if m.instance_id == ref.item_id), None)
        if mp is None:
            return False
        new_orig = (float(origin[0]), float(origin[1]), float(origin[2])) if origin is not None else (
            mp.origin[0] + delta_xyz[0], mp.origin[1] + delta_xyz[1], mp.origin[2] + delta_xyz[2]
        )
        new_ang = (
            (float(angles[0]), float(angles[1]), float(angles[2]))
            if angles is not None
            else mp.angles
        )
        doc = upsert_vmf_mprefab(ov, replace(mp, origin=new_orig, angles=new_ang))
        backend.apply_overlay(doc, record_history=record_history, preview_key=pkey)
        return True
    if ref.kind == "convex_brush":
        brush = next((b for b in ov.convex_brushes if b.brush_id == ref.item_id), None)
        if brush is None:
            return False
        updated_brush = brush
        if angles is not None and (abs(float(angles[0])) > 1e-6 or abs(float(angles[1])) > 1e-6 or abs(float(angles[2])) > 1e-6):
            updated_brush = updated_brush.rotated(angles, pivot=brush.origin, texture_lock=True)
        if origin is not None:
            cur_o = updated_brush.origin
            updated_brush = updated_brush.translated(
                float(origin[0]) - cur_o[0],
                float(origin[1]) - cur_o[1],
                float(origin[2]) - cur_o[2],
                texture_lock=True,
            )
        elif abs(float(delta_xyz[0])) > 1e-9 or abs(float(delta_xyz[1])) > 1e-9 or abs(float(delta_xyz[2])) > 1e-9:
            updated_brush = updated_brush.translated(
                float(delta_xyz[0]), float(delta_xyz[1]), float(delta_xyz[2]), texture_lock=True
            )
        nxt_doc = ov.with_convex_brush(updated_brush)
        move_delta = (
            updated_brush.origin[0] - brush.origin[0],
            updated_brush.origin[1] - brush.origin[1],
            updated_brush.origin[2] - brush.origin[2],
        )
        if ov.brush_entities and any(abs(c) > 1e-9 for c in move_delta):
            from ..brush_entities import translate_brush_entities_for_moved_brushes

            nxt_bents = translate_brush_entities_for_moved_brushes(
                (brush.brush_id,), ov.convex_brushes, ov.brush_entities, *move_delta
            )
            if nxt_bents != nxt_doc.brush_entities:
                nxt_doc = replace(nxt_doc, brush_entities=nxt_bents)
        backend.apply_overlay(
            nxt_doc,
            record_history=record_history,
            preview_key=pkey,
        )
        return True
    if origin is not None:
        desc = describe_vmf_object(backend, ref)
        if desc is None:
            return False
        delta = (
            float(origin[0]) - desc.origin[0],
            float(origin[1]) - desc.origin[1],
            float(origin[2]) - desc.origin[2],
        )
        return translate_vmf_refs_in_overlay(
            backend, (ref,), delta, record_history=record_history, preview_key=pkey
        )
    return translate_vmf_refs_in_overlay(
        backend, (ref,), delta_xyz, record_history=record_history, preview_key=pkey
    )


def project_vmf_refs_in_screen_rect_3d(
    backend: "VmfOverlaySceneBackend",
    mvp: np.ndarray,
    z_scale: float,
    viewport_width: float,
    viewport_height: float,
    rect_xyxy: tuple[float, float, float, float],
    *,
    include_props: bool = True,
    max_z: float | None = None,
) -> tuple["VmfSelectionRef", ...]:
    """Return ALL visible VMF selection refs (all 7 types) whose projected 3D centers fall in *rect_xyxy*."""
    from .vmf_selection import PICKABLE_VMF_ENTITY_KINDS, VmfSelectionRef

    x0, y0, x1, y1 = rect_xyxy
    lo_x, hi_x = min(x0, x1), max(x0, x1)
    lo_y, hi_y = min(y0, y1), max(y0, y1)
    w = max(float(viewport_width), 1.0)
    h = max(float(viewport_height), 1.0)
    zs = max(0.05, float(z_scale))
    mat = np.asarray(mvp, dtype=np.float64)
    hidden = (
        backend.visgroup_hidden_object_ids()
        if hasattr(backend, "visgroup_hidden_object_ids")
        else frozenset()
    )
    qh = getattr(backend, "quick_hide_state", None)
    cut_z = float(max_z) if max_z is not None else None

    def _in_rect(wx: float, wy: float, wz: float) -> bool:
        clip = mat @ np.array([wx, wy, wz * zs, 1.0], dtype=np.float64)
        cw = float(clip[3])
        if cw <= 1e-6:
            return False
        ndc_x = float(clip[0]) / cw
        ndc_y = float(clip[1]) / cw
        ndc_z = float(clip[2]) / cw
        if ndc_z < -1.0 or ndc_z > 1.0:
            return False
        sx = (ndc_x + 1.0) * 0.5 * w
        sy = (1.0 - ndc_y) * 0.5 * h
        return lo_x <= sx <= hi_x and lo_y <= sy <= hi_y

    hits: list[VmfSelectionRef] = []
    for obj in backend.objects.active_objects():
        if obj.locked or obj.origin_layer == "procedural_zone" or obj.object_id in hidden:
            continue
        if cut_z is not None and float(obj.origin[2]) > cut_z:
            continue
        if not include_props and obj.kind in _PROP_FILTER_KINDS:
            continue
        if obj.kind not in PICKABLE_VMF_ENTITY_KINDS:
            continue
        cz = obj.origin[2] + (
            0.5 * (obj.bounds_min[2] + obj.bounds_max[2])
            if (obj.bounds_min is not None and obj.bounds_max is not None)
            else 36.0
        )
        if _in_rect(float(obj.origin[0]), float(obj.origin[1]), float(cz)):
            hits.append(VmfSelectionRef("entity", obj.object_id))

    for ref in iter_all_vmf_selection_refs(backend, include_entities=False):
        if qh is not None and qh.is_ref_hidden(ref):
            continue
        desc = describe_vmf_object(backend, ref)
        if desc is None:
            continue
        if cut_z is not None and float(desc.bounds_min[2]) > cut_z:
            continue
        cz = min(float(desc.origin[2]), cut_z) if cut_z is not None else float(desc.origin[2])
        if _in_rect(float(desc.origin[0]), float(desc.origin[1]), cz):
            hits.append(ref)

    return tuple(hits)


def resolve_vmf_refs_in_world_box_2d(
    backend: "VmfOverlaySceneBackend",
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    include_props: bool = True,
    max_z: float | None = None,
    hide_clip_volumes: bool = False,
) -> tuple["VmfSelectionRef", ...]:
    """Return ALL visible VMF selection refs (all 7 types) whose XY center falls inside ``[x0..x1, y0..y1]``."""
    from .vmf_query import vmf_objects_in_world_box
    from .vmf_selection import VmfSelectionRef

    min_x, max_x = min(float(x0), float(x1)), max(float(x0), float(x1))
    min_y, max_y = min(float(y0), float(y1)), max(float(y0), float(y1))
    cut_z = float(max_z) if max_z is not None else None
    qh = getattr(backend, "quick_hide_state", None)
    hidden_clip_brushes = (
        frozenset(
            br.brush_id
            for br in backend.overlay.convex_brushes
            if all(is_clip_tool_material(f.material) for f in br.faces)
        )
        if hide_clip_volumes
        else frozenset()
    )

    hits: list[VmfSelectionRef] = [
        VmfSelectionRef("entity", oid)
        for oid in vmf_objects_in_world_box(
            backend, min_x, min_y, max_x, max_y, include_props=include_props, max_z=cut_z
        )
    ]
    for ref in iter_all_vmf_selection_refs(backend, include_entities=False):
        if qh is not None and qh.is_ref_hidden(ref):
            continue
        if ref.kind == "convex_brush" and ref.item_id in hidden_clip_brushes:
            continue
        desc = describe_vmf_object(backend, ref)
        if desc is None:
            continue
        if cut_z is not None and float(desc.bounds_min[2]) > cut_z:
            continue
        ox, oy = float(desc.origin[0]), float(desc.origin[1])
        if min_x <= ox <= max_x and min_y <= oy <= max_y:
            hits.append(ref)
    return tuple(hits)


__all__ = [
    "FULL_ENTITY_GIZMO_HANDLES",
    "FULL_ROTATE_GIZMO_HANDLES",
    "TRANSLATE_ONLY_GIZMO_HANDLES",
    "VmfGizmoTarget",
    "VmfObjectDescriptor",
    "XY_TRANSLATE_GIZMO_HANDLES",
    "YAW_ONLY_GIZMO_HANDLES",
    "apply_vmf_gizmo_transform_in_overlay",
    "describe_vmf_object",
    "is_vmf_ref_visible",
    "iter_all_vmf_selection_refs",
    "project_vmf_refs_in_screen_rect_3d",
    "resolve_vmf_gizmo_target",
    "resolve_vmf_refs_in_world_box_2d",
    "sample_points_surface_z",
    "translate_vmf_refs_in_overlay",
]
