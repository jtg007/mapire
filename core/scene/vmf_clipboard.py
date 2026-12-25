"""Pure-core VMF clipboard snapshots, cursor-centered paste, and mirror-symmetry partner helpers.

Behavior-neutral structural extraction from ``core/scene/vmf_selection.py`` and
``core/scene/vmf_balance_audit.py`` to keep every pure-core module well under 1,000 lines.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from ..brush_entities import BrushEntityRecord, clone_brush_entities_for_copied_brushes
from ..convex_brush import ConvexBrush
from ..mprefab import (
    MprefabDefinition,
    VmfMprefabInstance,
    extract_vmf_mprefabs,
    next_vmf_mprefab_id,
    upsert_vmf_mprefab,
)
from .overlay import AddedEntity, ProceduralZone, VmfBlockVolume, VmfOverlayDocument, VmfOverlayRoute
from .vmf_balance_audit import VmfMirrorAxis
from .vmf_structures import (
    VmfBrushStructure,
    VmfPrefabInstance,
    extract_vmf_instances,
    extract_vmf_structures,
    next_vmf_instance_id,
    next_vmf_structure_id,
    sample_grounded_origin,
    upsert_vmf_instance,
    upsert_vmf_structure,
)
from .vmf_symmetry import (
    append_mirrored_vmf_paste_items,
    expand_vmf_refs_with_mirror_partners,
)
from .vmf_zone_edit import volume_centroid_xyz

if TYPE_CHECKING:
    from .vmf_backend import VmfOverlaySceneBackend
    from .vmf_selection import VmfSelectionRef


@dataclass(frozen=True)
class VmfClipboardEntityItem:
    classname: str
    model: str
    kind: str
    angles: tuple[float, float, float]
    keyvalues: tuple[tuple[str, str], ...]
    offset_xyz: tuple[float, float, float]
    scale: float = 1.0


@dataclass(frozen=True)
class VmfClipboardStructureItem:
    structure: VmfBrushStructure
    offset_xyz: tuple[float, float, float]


@dataclass(frozen=True)
class VmfClipboardInstanceItem:
    instance: VmfPrefabInstance
    offset_xyz: tuple[float, float, float]


@dataclass(frozen=True)
class VmfClipboardMprefabItem:
    mprefab: VmfMprefabInstance
    offset_xyz: tuple[float, float, float]


@dataclass(frozen=True)
class VmfClipboardVolumeItem:
    volume: VmfBlockVolume
    offset_xyz: tuple[float, float, float]


@dataclass(frozen=True)
class VmfClipboardRouteItem:
    route: VmfOverlayRoute
    offset_xy: tuple[float, float]


@dataclass(frozen=True)
class VmfClipboardProceduralZoneItem:
    zone: ProceduralZone
    offset_xy: tuple[float, float]


@dataclass(frozen=True)
class VmfClipboardConvexBrushItem:
    brush: ConvexBrush
    offset_xyz: tuple[float, float, float]


@dataclass(frozen=True)
class VmfClipboardSnapshot:
    """Immutable centroid-relative clipboard payload for VMF Ctrl+C / Ctrl+V."""

    entities: tuple[VmfClipboardEntityItem, ...] = ()
    structures: tuple[VmfClipboardStructureItem, ...] = ()
    instances: tuple[VmfClipboardInstanceItem, ...] = ()
    mprefabs: tuple[VmfClipboardMprefabItem, ...] = ()
    volumes: tuple[VmfClipboardVolumeItem, ...] = ()
    routes: tuple[VmfClipboardRouteItem, ...] = ()
    procedural_zones: tuple[VmfClipboardProceduralZoneItem, ...] = ()
    convex_brushes: tuple[VmfClipboardConvexBrushItem, ...] = ()
    brush_entities: tuple[BrushEntityRecord, ...] = ()

    @property
    def total_count(self) -> int:
        return (
            len(self.entities)
            + len(self.structures)
            + len(self.instances)
            + len(self.mprefabs)
            + len(self.volumes)
            + len(self.routes)
            + len(self.procedural_zones)
            + len(self.convex_brushes)
        )

    @property
    def is_empty(self) -> bool:
        return self.total_count == 0


def copy_vmf_selection_to_clipboard(
    backend: "VmfOverlaySceneBackend",
    refs: Sequence["VmfSelectionRef"],
) -> VmfClipboardSnapshot | None:
    """Capture editable selected VMF objects relative to their shared centroid."""
    ov = backend.overlay
    raw_ents: list[tuple[Any, tuple[float, float, float]]] = []
    raw_structs: list[VmfBrushStructure] = []
    raw_insts: list[VmfPrefabInstance] = []
    raw_mprefabs: list[VmfMprefabInstance] = []
    raw_vols: list[VmfBlockVolume] = []
    raw_routes: list[VmfOverlayRoute] = []
    raw_pzones: list[ProceduralZone] = []
    raw_brushes: list[ConvexBrush] = []
    anchors: list[tuple[float, float, float]] = []

    for ref in refs:
        if ref.kind == "entity":
            obj = backend.objects.get(ref.item_id)
            if obj is not None and not obj.locked and obj.origin_layer != "procedural_zone":
                raw_ents.append((obj, obj.origin))
                anchors.append(obj.origin)
        elif ref.kind == "structure":
            st = next((s for s in extract_vmf_structures(ov) if s.structure_id == ref.item_id), None)
            if st is not None:
                raw_structs.append(st)
                anchors.append(st.origin)
        elif ref.kind == "instance":
            inst = next((i for i in extract_vmf_instances(ov) if i.instance_id == ref.item_id), None)
            if inst is not None:
                raw_insts.append(inst)
                anchors.append(inst.origin)
        elif ref.kind == "mprefab":
            mp = next((m for m in extract_vmf_mprefabs(ov) if m.instance_id == ref.item_id), None)
            if mp is not None:
                raw_mprefabs.append(mp)
                anchors.append(mp.origin)
        elif ref.kind == "block_volume":
            vol = next((v for v in ov.block_volumes() if v.volume_id == ref.item_id), None)
            if vol is not None:
                raw_vols.append(vol)
                anchors.append(volume_centroid_xyz(vol))
        elif ref.kind == "overlay_route":
            rt = next((r for r in ov.routes if r.route_id == ref.item_id), None)
            if rt is not None and rt.points:
                raw_routes.append(rt)
                anchors.append(
                    (
                        sum(p[0] for p in rt.points) / len(rt.points),
                        sum(p[1] for p in rt.points) / len(rt.points),
                        0.0,
                    )
                )
        elif ref.kind == "procedural_zone":
            pz = next((z for z in ov.procedural_zones if z.zone_id == ref.item_id), None)
            if pz is not None and pz.polygon:
                raw_pzones.append(pz)
                anchors.append(
                    (
                        sum(p[0] for p in pz.polygon) / len(pz.polygon),
                        sum(p[1] for p in pz.polygon) / len(pz.polygon),
                        0.0,
                    )
                )
        elif ref.kind == "convex_brush":
            br = next((b for b in ov.convex_brushes if b.brush_id == ref.item_id), None)
            if br is not None:
                raw_brushes.append(br)
                anchors.append(br.origin)

    if not anchors:
        return None
    cx = sum(a[0] for a in anchors) / len(anchors)
    cy = sum(a[1] for a in anchors) / len(anchors)
    cz = sum(a[2] for a in anchors) / len(anchors)

    ref_be_ids = {br.brush_entity_id for br in raw_brushes if br.brush_entity_id}
    snap_brush_entities = tuple(e for e in ov.brush_entities if e.brush_entity_id in ref_be_ids)

    return VmfClipboardSnapshot(
        entities=tuple(
            VmfClipboardEntityItem(
                classname=o.classname,
                model=o.model,
                kind=o.kind,
                angles=o.angles,
                keyvalues=tuple(
                    (str(k), str(v))
                    for k, v in o.kv
                    if str(k).lower() not in ("id", "hammerid", "classname", "origin", "angles", "model")
                    and not str(k).lower().startswith("_mapire_")
                ),
                offset_xyz=(orig[0] - cx, orig[1] - cy, orig[2] - cz),
                scale=float(getattr(o, "scale", 1.0)),
            )
            for o, orig in raw_ents
        ),
        structures=tuple(
            VmfClipboardStructureItem(st, (st.origin[0] - cx, st.origin[1] - cy, st.origin[2] - cz))
            for st in raw_structs
        ),
        instances=tuple(
            VmfClipboardInstanceItem(inst, (inst.origin[0] - cx, inst.origin[1] - cy, inst.origin[2] - cz))
            for inst in raw_insts
        ),
        mprefabs=tuple(
            VmfClipboardMprefabItem(mp, (mp.origin[0] - cx, mp.origin[1] - cy, mp.origin[2] - cz))
            for mp in raw_mprefabs
        ),
        volumes=tuple(
            VmfClipboardVolumeItem(
                vol,
                (
                    volume_centroid_xyz(vol)[0] - cx,
                    volume_centroid_xyz(vol)[1] - cy,
                    volume_centroid_xyz(vol)[2] - cz,
                ),
            )
            for vol in raw_vols
        ),
        routes=tuple(
            VmfClipboardRouteItem(
                rt,
                (
                    (sum(p[0] for p in rt.points) / len(rt.points)) - cx,
                    (sum(p[1] for p in rt.points) / len(rt.points)) - cy,
                ),
            )
            for rt in raw_routes
        ),
        procedural_zones=tuple(
            VmfClipboardProceduralZoneItem(
                pz,
                (
                    (sum(p[0] for p in pz.polygon) / len(pz.polygon)) - cx,
                    (sum(p[1] for p in pz.polygon) / len(pz.polygon)) - cy,
                ),
            )
            for pz in raw_pzones
        ),
        convex_brushes=tuple(
            VmfClipboardConvexBrushItem(
                br,
                (br.origin[0] - cx, br.origin[1] - cy, br.origin[2] - cz),
            )
            for br in raw_brushes
        ),
        brush_entities=snap_brush_entities,
    )


def paste_vmf_clipboard_at(
    backend: "VmfOverlaySceneBackend",
    clipboard: VmfClipboardSnapshot,
    target_xyz: tuple[float, float, float],
    *,
    ground_snap: bool = True,
    record_history: bool = True,
    mirror_axis: VmfMirrorAxis | None = None,
    definitions_by_id: Mapping[str, MprefabDefinition] | None = None,
) -> tuple["VmfSelectionRef", ...]:
    """Paste *clipboard* centered at *target_xyz* (plus optional deduplicated mirror) in 1 Undo step."""
    from .vmf_selection import VmfSelectionRef

    if clipboard.is_empty:
        return ()
    tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    doc = backend.overlay
    created: list[VmfSelectionRef] = []
    placed_ents: list[tuple[AddedEntity, tuple[float, float, float]]] = []
    placed_structs: list[VmfBrushStructure] = []
    placed_insts: list[VmfPrefabInstance] = []
    placed_mprefabs: list[VmfMprefabInstance] = []
    placed_vols: list[VmfBlockVolume] = []
    placed_routes: list[VmfOverlayRoute] = []
    placed_pzones: list[ProceduralZone] = []
    placed_brushes: list[ConvexBrush] = []

    for item in clipboard.entities:
        nx, ny, nz = tx + item.offset_xyz[0], ty + item.offset_xyz[1], tz + item.offset_xyz[2]
        if ground_snap:
            hit = backend.surface.sample_ground(nx, ny, ref_z=nz)
            if hit is not None:
                nz = float(hit.z)
        eid = doc.next_added_entity_id()
        ent = AddedEntity(
            entity_id=eid,
            classname=item.classname,
            origin=(nx, ny, nz),
            angles=item.angles,
            model=item.model,
            keyvalues=item.keyvalues,
            kind=item.kind,
            scale=float(getattr(item, "scale", 1.0)),
        )
        doc = doc.with_added_entity(ent)
        placed_ents.append((ent, (nx, ny, nz)))
        created.append(VmfSelectionRef("entity", eid))

    for sitem in clipboard.structures:
        nx, ny, nz = tx + sitem.offset_xyz[0], ty + sitem.offset_xyz[1], tz + sitem.offset_xyz[2]
        origin = sample_grounded_origin(backend.surface, nx, ny, fallback_z=nz) if ground_snap else (nx, ny, nz)
        sid = next_vmf_structure_id(doc)
        new_st = replace(sitem.structure, structure_id=sid, origin=origin)
        doc = upsert_vmf_structure(doc, new_st)
        placed_structs.append(new_st)
        created.append(VmfSelectionRef("structure", sid))

    for iitem in clipboard.instances:
        nx, ny, nz = tx + iitem.offset_xyz[0], ty + iitem.offset_xyz[1], tz + iitem.offset_xyz[2]
        origin = sample_grounded_origin(backend.surface, nx, ny, fallback_z=nz) if ground_snap else (nx, ny, nz)
        iid = next_vmf_instance_id(doc)
        new_inst = replace(iitem.instance, instance_id=iid, origin=origin)
        doc = upsert_vmf_instance(doc, new_inst)
        placed_insts.append(new_inst)
        created.append(VmfSelectionRef("instance", iid))

    for mitem in clipboard.mprefabs:
        nx, ny, nz = tx + mitem.offset_xyz[0], ty + mitem.offset_xyz[1], tz + mitem.offset_xyz[2]
        origin = sample_grounded_origin(backend.surface, nx, ny, fallback_z=nz) if ground_snap else (nx, ny, nz)
        mid = next_vmf_mprefab_id(doc)
        new_mp = replace(mitem.mprefab, instance_id=mid, origin=origin)
        doc = upsert_vmf_mprefab(doc, new_mp)
        placed_mprefabs.append(new_mp)
        created.append(VmfSelectionRef("mprefab", mid))

    for vitem in clipboard.volumes:
        vol = vitem.volume
        vcx, vcy, vcz = volume_centroid_xyz(vol)
        nx = tx + vitem.offset_xyz[0]
        ny = ty + vitem.offset_xyz[1]
        nz = tz + vitem.offset_xyz[2]
        dx, dy = nx - vcx, ny - vcy
        if ground_snap:
            hit = backend.surface.sample_ground(nx, ny, ref_z=nz)
            if hit is not None:
                half_h = 0.5 * (float(vol.bounds_max[2]) - float(vol.bounds_min[2]))
                dz = (float(hit.z) + half_h) - vcz
            else:
                dz = nz - vcz
        else:
            dz = nz - vcz
        vid = doc.next_block_volume_id()
        moved_pts = tuple((px + dx, py + dy) for px, py in vol.points_xy) if vol.points_xy else ()
        new_vol = replace(
            vol,
            volume_id=vid,
            bounds_min=(vol.bounds_min[0] + dx, vol.bounds_min[1] + dy, vol.bounds_min[2] + dz),
            bounds_max=(vol.bounds_max[0] + dx, vol.bounds_max[1] + dy, vol.bounds_max[2] + dz),
            points_xy=moved_pts,
        )
        doc = doc.with_block_volumes((new_vol,))
        placed_vols.append(new_vol)
        created.append(VmfSelectionRef("block_volume", vid))

    for ritem in clipboard.routes:
        rt = ritem.route
        rcx = sum(p[0] for p in rt.points) / len(rt.points)
        rcy = sum(p[1] for p in rt.points) / len(rt.points)
        dx, dy = (tx + ritem.offset_xy[0]) - rcx, (ty + ritem.offset_xy[1]) - rcy
        rid = doc.next_route_id()
        new_rt = replace(rt, route_id=rid, points=tuple((p[0] + dx, p[1] + dy) for p in rt.points))
        doc = doc.with_route(new_rt)
        placed_routes.append(new_rt)
        created.append(VmfSelectionRef("overlay_route", rid))

    for pzitem in clipboard.procedural_zones:
        pz = pzitem.zone
        pcx = sum(p[0] for p in pz.polygon) / len(pz.polygon)
        pcy = sum(p[1] for p in pz.polygon) / len(pz.polygon)
        dx, dy = (tx + pzitem.offset_xy[0]) - pcx, (ty + pzitem.offset_xy[1]) - pcy
        zid = doc.next_zone_id()
        new_pz = replace(pz, zone_id=zid, polygon=tuple((p[0] + dx, p[1] + dy) for p in pz.polygon), seed=pz.seed + 1)
        doc = doc.with_procedural_zone(new_pz)
        placed_pzones.append(new_pz)
        created.append(VmfSelectionRef("procedural_zone", zid))

    src_brushes_for_be: list[ConvexBrush] = []
    raw_pasted_brushes: list[ConvexBrush] = []
    brush_deltas: list[tuple[float, float, float]] = []
    used_brush_ids = {b.brush_id for b in doc.convex_brushes}
    for bitem in clipboard.convex_brushes:
        br = bitem.brush
        bcx, bcy, bcz = br.origin
        nx = tx + bitem.offset_xyz[0]
        ny = ty + bitem.offset_xyz[1]
        nz = tz + bitem.offset_xyz[2]
        dx, dy = nx - bcx, ny - bcy
        if ground_snap:
            hit = backend.surface.sample_ground(nx, ny, ref_z=nz)
            dz = (float(hit.z) - float(br.bounds_min[2])) if hit is not None else (nz - bcz)
        else:
            dz = nz - bcz
        idx_b = 1
        while f"brush_{idx_b}" in used_brush_ids:
            idx_b += 1
        bid = f"brush_{idx_b}"
        used_brush_ids.add(bid)
        new_br = br.translated(dx, dy, dz, texture_lock=True, new_brush_id=bid)
        src_brushes_for_be.append(br)
        raw_pasted_brushes.append(new_br)
        brush_deltas.append((dx, dy, dz))
    if raw_pasted_brushes:
        rebound_brushes, cloned_bents = clone_brush_entities_for_copied_brushes(
            src_brushes_for_be,
            raw_pasted_brushes,
            clipboard.brush_entities,
            doc.brush_entities,
            per_brush_deltas=brush_deltas,
        )
        for rec in cloned_bents:
            doc = doc.with_brush_entity(rec)
        for new_br in rebound_brushes:
            doc = doc.with_convex_brush(new_br)
            placed_brushes.append(new_br)
            created.append(VmfSelectionRef("convex_brush", new_br.brush_id))

    if mirror_axis is not None and mirror_axis.enabled and created:
        doc, _mirrored = append_mirrored_vmf_paste_items(
            backend,
            doc,
            mirror_axis,
            placed_entities=placed_ents,
            placed_structures=placed_structs,
            placed_instances=placed_insts,
            placed_mprefabs=placed_mprefabs,
            placed_volumes=placed_vols,
            placed_routes=placed_routes,
            placed_pzones=placed_pzones,
            placed_brushes=placed_brushes,
            ground_snap=ground_snap,
            definitions_by_id=definitions_by_id,
        )

    if created:
        backend.apply_overlay(doc, record_history=record_history)
    return tuple(created)


__all__ = [
    "VmfClipboardConvexBrushItem",
    "VmfClipboardEntityItem",
    "VmfClipboardInstanceItem",
    "VmfClipboardMprefabItem",
    "VmfClipboardProceduralZoneItem",
    "VmfClipboardRouteItem",
    "VmfClipboardSnapshot",
    "VmfClipboardStructureItem",
    "VmfClipboardVolumeItem",
    "append_mirrored_vmf_paste_items",
    "copy_vmf_selection_to_clipboard",
    "expand_vmf_refs_with_mirror_partners",
    "paste_vmf_clipboard_at",
]
