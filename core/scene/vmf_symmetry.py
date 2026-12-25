"""Unified pure-core VMF symmetry engine for all 7 scene object types (Wave 3.3).

Single source of truth for:
- Exact 2D point reflection and full 3D ``QAngle(pitch, yaw, roll)`` reflection across
  ``mirror_x``, ``mirror_y``, ``point_180``, and ``custom_line`` axes.
- Consistent ``axis.swap_faction`` resolution across Empires entities, structures,
  team block volumes, and Blender ``.mprefab`` counterparts.
- Existing-scene + on-axis deduplicated mirroring for all 7 ``VmfSelectionRef`` kinds
  (``Mirror Selected``, clipboard paste, and active-symmetry placement).
- Symmetric partner discovery across all 7 kinds (both identical and faction-swapped
  counterparts, including polygon ``VmfBlockVolume`` ``contains_xy``, routes, and zones).

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from ..brush_entities import clone_brush_entities_for_copied_brushes
from ..convex_brush import next_convex_brush_id
from ..mprefab import (
    MprefabDefinition,
    VmfMprefabInstance,
    extract_vmf_mprefabs,
    next_vmf_mprefab_id,
    upsert_vmf_mprefab,
)
from .vmf_symmetry_math import (
    PRESERVE_Z_MIRROR_CLASSES,
    _SKIP_COPY_KEYS,
    _mirror_reflection_matrix_3d,
    _pts_centroid_xy,
    _sample_mirrored_z,
    _sync_mirrored_light_pitch_kv,
    _vol_centroid_xy,
    _xy_near,
    build_mirrored_targetname_map,
    mirror_angles_3d,
    mirror_block_volume_geometry,
    mirror_convex_brush_geometry,
    mirror_info_overlay_keyvalues,
    mirror_mprefab_instance_spec,
    mirror_point_and_yaw,
    mirror_xy_points,
    mprefab_counterpart_candidates,
    prepare_mirrored_entity_rename_context,
    resolve_mirrored_mprefab_asset_id,
    rewrite_mirrored_connections,
    rewrite_mirrored_link_keyvalues,
    swap_empires_faction_classname,
    swap_empires_faction_keyvalues,
    swap_empires_faction_model,
    swap_faction_code,
    swap_mprefab_asset_id_prefix,
)

if TYPE_CHECKING:
    from ..convex_brush import ConvexBrush
    from .interfaces import SceneObject
    from .overlay import AddedEntity, ProceduralZone, VmfBlockVolume, VmfOverlayDocument, VmfOverlayRoute
    from .vmf_backend import VmfOverlaySceneBackend
    from .vmf_balance_audit import VmfMirrorAxis
    from .vmf_selection import VmfSelectionRef
    from .vmf_structures import VmfBrushStructure, VmfPrefabInstance


# ---------------------------------------------------------------------- Shared 7-Type Mirror Kernel


def _upsert_mirrored_brushes_with_entities(
    doc: VmfOverlayDocument, src: Sequence["ConvexBrush"], mir: Sequence["ConvexBrush"], axis: VmfMirrorAxis,
    *, rename_map: Mapping[str, str] = (),
) -> tuple[VmfOverlayDocument, tuple["ConvexBrush", ...]]:
    from ..symmetry_transform import normalize_symmetry_mode, transform_brush_entity_properties

    sym_mode = normalize_symmetry_mode(getattr(axis, "mode", None)) if getattr(axis, "mode", "") in ("mirror_x", "mirror_y", "point_180") else "none"
    rebound, new_bents = clone_brush_entities_for_copied_brushes(
        src, mir, doc.brush_entities, doc.brush_entities,
        mirror_origin_fn=lambda o: (*mirror_point_and_yaw(o[0], o[1], 0.0, axis)[:2], o[2]),
        mirror_props_fn=(lambda cls, props: transform_brush_entity_properties(cls, props, sym_mode)) if sym_mode != "none" else None,
    )
    if rename_map and new_bents:
        new_bents = tuple(
            replace(
                be,
                properties=rewrite_mirrored_link_keyvalues(be.properties, rename_map),
                connections=rewrite_mirrored_connections(be.connections, rename_map),
            )
            for be in new_bents
        )
    return doc.with_brushes_and_entities((*doc.convex_brushes, *rebound), (*doc.brush_entities, *new_bents)), rebound


def _mirror_items_into_doc(
    surface: Any,
    doc: VmfOverlayDocument,
    axis: VmfMirrorAxis,
    *,
    entities: Sequence[tuple[Any, ...]],
    structures: Sequence[VmfBrushStructure],
    instances: Sequence[VmfPrefabInstance],
    mprefabs: Sequence[VmfMprefabInstance],
    volumes: Sequence[VmfBlockVolume],
    routes: Sequence[VmfOverlayRoute],
    pzones: Sequence[ProceduralZone],
    occ: dict[str, list[Any]],
    ground_snap: bool = True,
    preserve_entity_z_offset: bool = True,
    definitions_by_id: Mapping[str, MprefabDefinition] | None = None,
    brushes: Sequence["ConvexBrush"] = (),
) -> tuple[VmfOverlayDocument, list[tuple[str, str]]]:
    """Mirror all 7 item buckets onto *doc*, deduplicating against *occ* and on-axis self-overlaps."""
    from .overlay import AddedEntity
    from .vmf_structures import (
        next_vmf_instance_id,
        next_vmf_structure_id,
        sample_grounded_origin,
        upsert_vmf_instance,
        upsert_vmf_structure,
    )
    from .vmf_lights import is_directional_light_classname, resolve_source_light_qangle

    created: list[tuple[str, str]] = []
    rename_map, turning_trains = prepare_mirrored_entity_rename_context(
        doc, entities, brushes, swap_faction=axis.swap_faction
    )

    for item in entities:
        classname, model, kind, pos, angles, raw_kvs, ent_scale = item[:7]
        raw_conns = item[7] if len(item) >= 8 else ()
        mx, my, _ = mirror_point_and_yaw(pos[0], pos[1], angles[1], axis)
        if _xy_near(pos[0], pos[1], mx, my, 16.0):
            continue
        cname = swap_empires_faction_classname(classname) if axis.swap_faction else classname
        mdl = swap_empires_faction_model(model or "") if axis.swap_faction else (model or "")
        cl, ml = cname.strip().lower(), mdl.strip().lower()
        raw_ci = {str(k).strip().lower(): str(v) for k, v in raw_kvs}
        parent_l = raw_ci.get("parentname", "").strip().lower()
        preserve_exact_z = (cl in PRESERVE_Z_MIRROR_CLASSES) or (bool(parent_l) and parent_l in rename_map)
        mz = float(pos[2]) if preserve_exact_z else _sample_mirrored_z(
            surface, pos, mx, my, ground_snap=ground_snap, preserve_height_offset=preserve_entity_z_offset
        )
        if any(
            _xy_near(o[0], o[1], mx, my, 16.0)
            and o[-2] == cl
            and o[-1] == ml
            and (not preserve_exact_z or len(o) < 5 or abs(float(o[2]) - mz) <= 16.0)
            for o in occ["entity"]
        ):
            continue
        occ["entity"].append((mx, my, mz, cl, ml))
        eff_angles = (
            resolve_source_light_qangle(angles, raw_ci.get("pitch"))
            if is_directional_light_classname(classname)
            else angles
        )
        # Keep Source +X orientation on attachments parented to turning func_tracktrain
        mang = (0.0, 0.0, 0.0) if (parent_l and parent_l in turning_trains) else mirror_angles_3d(eff_angles, axis)
        clean_kvs = tuple((str(k), str(v)) for k, v in raw_kvs if str(k).lower() not in _SKIP_COPY_KEYS)
        kvs = swap_empires_faction_keyvalues(cname, clean_kvs, suffix_targetname=False) if axis.swap_faction else clean_kvs
        kvs = rewrite_mirrored_link_keyvalues(kvs, rename_map)
        if cl == "info_overlay":
            kvs = mirror_info_overlay_keyvalues(kvs, pos, axis, (mx, my, mz))
        kvs = _sync_mirrored_light_pitch_kv(cname, mang, kvs)
        conns = rewrite_mirrored_connections(raw_conns, rename_map)
        eid = doc.next_added_entity_id()
        doc = doc.with_added_entity(
            AddedEntity(
                entity_id=eid, classname=cname, origin=(mx, my, mz), angles=mang,
                model=mdl, keyvalues=kvs, kind=kind, connections=conns, scale=float(ent_scale),
            )
        )
        created.append(("entity", eid))

    for st in structures:
        mx, my, myaw = mirror_point_and_yaw(st.origin[0], st.origin[1], st.yaw_degrees, axis)
        if _xy_near(st.origin[0], st.origin[1], mx, my, 24.0):
            continue
        if any(_xy_near(ox, oy, mx, my, 32.0) and ok == str(st.kind) for ox, oy, ok in occ["structure"]):
            continue
        occ["structure"].append((mx, my, str(st.kind)))
        orig = sample_grounded_origin(surface, mx, my, fallback_z=st.origin[2]) if ground_snap else (mx, my, st.origin[2])
        sid = next_vmf_structure_id(doc)
        fac = swap_faction_code(st.faction) if axis.swap_faction else st.faction
        doc = upsert_vmf_structure(doc, replace(st, structure_id=sid, origin=orig, yaw_degrees=myaw % 360.0, faction=fac))
        created.append(("structure", sid))

    for inst in instances:
        mx, my, _ = mirror_point_and_yaw(inst.origin[0], inst.origin[1], inst.angles[1], axis)
        if _xy_near(inst.origin[0], inst.origin[1], mx, my, 24.0):
            continue
        if any(_xy_near(ox, oy, mx, my, 32.0) and of == str(inst.file).lower() for ox, oy, of in occ["instance"]):
            continue
        occ["instance"].append((mx, my, str(inst.file).lower()))
        orig = sample_grounded_origin(surface, mx, my, fallback_z=inst.origin[2]) if ground_snap else (mx, my, inst.origin[2])
        iid = next_vmf_instance_id(doc)
        doc = upsert_vmf_instance(doc, replace(inst, instance_id=iid, origin=orig, angles=mirror_angles_3d(inst.angles, axis)))
        created.append(("instance", iid))

    for mp in mprefabs:
        mx, my, _ = mirror_point_and_yaw(mp.origin[0], mp.origin[1], mp.angles[1], axis)
        if _xy_near(mp.origin[0], mp.origin[1], mx, my, 24.0):
            continue
        orig = sample_grounded_origin(surface, mx, my, fallback_z=mp.origin[2]) if ground_snap else (mx, my, mp.origin[2])
        mid = next_vmf_mprefab_id(doc)
        mirrored_mp = mirror_mprefab_instance_spec(
            mp,
            new_instance_id=mid,
            origin=orig,
            angles=mirror_angles_3d(mp.angles, axis),
            axis=axis,
            definitions_by_id=definitions_by_id,
        )
        if any(_xy_near(ox, oy, mx, my, 32.0) and oa == str(mirrored_mp.asset_id) for ox, oy, oa in occ["mprefab"]):
            continue
        occ["mprefab"].append((mx, my, str(mirrored_mp.asset_id)))
        doc = upsert_vmf_mprefab(doc, mirrored_mp)
        created.append(("mprefab", mid))

    for vol in volumes:
        vcx, vcy = _vol_centroid_xy(vol)
        mx, my, _ = mirror_point_and_yaw(vcx, vcy, 0.0, axis)
        if _xy_near(vcx, vcy, mx, my, 24.0):
            continue
        if any(_xy_near(ox, oy, mx, my, 32.0) and ok == str(vol.resolved_zone_kind) for ox, oy, ok in occ["block_volume"]):
            continue
        occ["block_volume"].append((mx, my, str(vol.resolved_zone_kind)))
        vid = doc.next_block_volume_id()
        doc = doc.with_block_volumes((mirror_block_volume_geometry(vol, axis, new_volume_id=vid),))
        created.append(("block_volume", vid))

    for rt in routes:
        if not rt.points:
            continue
        rcx, rcy = _pts_centroid_xy(rt.points)
        mpts = mirror_xy_points(rt.points, axis)
        mcx, mcy = _pts_centroid_xy(mpts)
        if _xy_near(rcx, rcy, mcx, mcy, 24.0):
            continue
        if any(_xy_near(ox, oy, mcx, mcy, 32.0) for ox, oy in occ["overlay_route"]):
            continue
        occ["overlay_route"].append((mcx, mcy))
        rid = doc.next_route_id()
        doc = doc.with_route(replace(rt, route_id=rid, points=mpts))
        created.append(("overlay_route", rid))

    for pz in pzones:
        if not pz.polygon:
            continue
        pcx, pcy = _pts_centroid_xy(pz.polygon)
        mpts = mirror_xy_points(pz.polygon, axis)
        mcx, mcy = _pts_centroid_xy(mpts)
        if _xy_near(pcx, pcy, mcx, mcy, 24.0):
            continue
        if any(_xy_near(ox, oy, mcx, mcy, 32.0) and op == str(pz.rule_preset) for ox, oy, op in occ["procedural_zone"]):
            continue
        occ["procedural_zone"].append((mcx, mcy, str(pz.rule_preset)))
        zid = doc.next_zone_id()
        doc = doc.with_procedural_zone(replace(pz, zone_id=zid, polygon=mpts, seed=pz.seed + 2))
        created.append(("procedural_zone", zid))

    occ_brushes = occ.setdefault("convex_brush", [])
    ent_cls = {e.brush_entity_id: e.classname.strip().lower() for e in doc.brush_entities}
    mir_src_brushes: list[ConvexBrush] = []
    mir_new_brushes: list[ConvexBrush] = []
    pool_brushes = list(doc.convex_brushes)
    for br in brushes:
        bx, by, _bz = br.origin
        mx, my, _ = mirror_point_and_yaw(bx, by, 0.0, axis)
        bkey = f"{br.target_class}|{ent_cls.get(br.brush_entity_id, '')}"
        if _xy_near(bx, by, mx, my, 16.0) or any(_xy_near(ox, oy, mx, my, 24.0) and ot == bkey for ox, oy, ot in occ_brushes):
            continue
        occ_brushes.append((mx, my, bkey))
        mbr = mirror_convex_brush_geometry(br, axis, new_brush_id=next_convex_brush_id(pool_brushes))
        pool_brushes.append(mbr)
        mir_src_brushes.append(br)
        mir_new_brushes.append(mbr)
    if mir_new_brushes:
        doc, rebound = _upsert_mirrored_brushes_with_entities(doc, mir_src_brushes, mir_new_brushes, axis, rename_map=rename_map)
        created.extend(("convex_brush", mbr.brush_id) for mbr in rebound)

    return doc, created


def _seed_existing_occupied(backend: "VmfOverlaySceneBackend", doc: VmfOverlayDocument) -> dict[str, list[Any]]:
    from .vmf_structures import extract_vmf_instances, extract_vmf_structures

    ent_cls = {e.brush_entity_id: e.classname.strip().lower() for e in doc.brush_entities}
    return {
        "entity": [
            (float(o.origin[0]), float(o.origin[1]), float(o.origin[2]), o.classname.strip().lower(), str(o.model or "").strip().lower())
            for o in backend.objects.active_objects()
            if not o.locked and o.origin_layer != "procedural_zone"
        ],
        "structure": [(float(s.origin[0]), float(s.origin[1]), str(s.kind)) for s in extract_vmf_structures(doc)],
        "instance": [(float(i.origin[0]), float(i.origin[1]), str(i.file).lower()) for i in extract_vmf_instances(doc)],
        "mprefab": [(float(m.origin[0]), float(m.origin[1]), str(m.asset_id)) for m in extract_vmf_mprefabs(doc)],
        "block_volume": [(*_vol_centroid_xy(v), str(v.resolved_zone_kind)) for v in doc.block_volumes()],
        "overlay_route": [_pts_centroid_xy(r.points) for r in doc.routes if r.points],
        "procedural_zone": [(*_pts_centroid_xy(z.polygon), str(z.rule_preset)) for z in doc.procedural_zones if z.polygon],
        "convex_brush": [(float(b.origin[0]), float(b.origin[1]), f"{b.target_class}|{ent_cls.get(b.brush_entity_id, '')}") for b in doc.convex_brushes],
    }


def mirror_selection_in_overlay(
    backend: "VmfOverlaySceneBackend",
    selection: Sequence[Any],
    axis: VmfMirrorAxis,
    *,
    definitions_by_id: Mapping[str, MprefabDefinition] | None = None,
    return_refs: bool = False,
) -> tuple[VmfOverlayDocument, tuple[Any, ...]]:
    """Duplicate & mirror any mix of the 7 ``VmfSelectionRef`` kinds (or legacy entity IDs) across *axis*.

    Deduplicates strictly against ALREADY EXISTING objects in *backend*/*doc* AND self-duplicates on axis.
    """
    from .vmf_selection import VmfSelectionRef
    from .vmf_structures import extract_vmf_instances, extract_vmf_structures

    doc = backend.overlay
    raw_items = tuple(selection)
    if not raw_items:
        return doc, ()
    want_refs = bool(return_refs or any(isinstance(x, VmfSelectionRef) for x in raw_items))
    refs: list[VmfSelectionRef] = []
    seen: set[VmfSelectionRef] = set()
    for item in raw_items:
        ref = item if isinstance(item, VmfSelectionRef) else VmfSelectionRef("entity", str(item))
        if ref not in seen:
            seen.add(ref)
            refs.append(ref)

    structs_by_id = {s.structure_id: s for s in extract_vmf_structures(doc)}
    insts_by_id = {i.instance_id: i for i in extract_vmf_instances(doc)}
    mps_by_id = {m.instance_id: m for m in extract_vmf_mprefabs(doc)}
    vols_by_id = {v.volume_id: v for v in doc.block_volumes()}
    routes_by_id = {r.route_id: r for r in doc.routes}
    pzones_by_id = {z.zone_id: z for z in doc.procedural_zones}
    brushes_by_id = {b.brush_id: b for b in doc.convex_brushes}

    ent_specs: list[Any] = []
    st_list: list[VmfBrushStructure] = []
    in_list: list[VmfPrefabInstance] = []
    mp_list: list[VmfMprefabInstance] = []
    vol_list: list[VmfBlockVolume] = []
    rt_list: list[VmfOverlayRoute] = []
    pz_list: list[ProceduralZone] = []
    br_list: list[ConvexBrush] = []

    added_conns_by_id = {e.entity_id: e.connections for e in doc.added_entities}
    for ref in refs:
        if ref.kind == "entity":
            obj = backend.objects.get(ref.item_id)
            if obj is not None and not obj.locked and obj.origin_layer != "procedural_zone":
                ent_specs.append((obj.classname, obj.model, obj.kind, obj.origin, obj.angles, obj.kv, float(getattr(obj, "scale", 1.0)), added_conns_by_id.get(obj.object_id, ())))
        elif ref.kind == "structure" and ref.item_id in structs_by_id:
            st_list.append(structs_by_id[ref.item_id])
        elif ref.kind == "instance" and ref.item_id in insts_by_id:
            in_list.append(insts_by_id[ref.item_id])
        elif ref.kind == "mprefab" and ref.item_id in mps_by_id:
            mp_list.append(mps_by_id[ref.item_id])
        elif ref.kind == "block_volume" and ref.item_id in vols_by_id:
            vol_list.append(vols_by_id[ref.item_id])
        elif ref.kind == "overlay_route" and ref.item_id in routes_by_id:
            rt_list.append(routes_by_id[ref.item_id])
        elif ref.kind == "procedural_zone" and ref.item_id in pzones_by_id:
            pz_list.append(pzones_by_id[ref.item_id])
        elif ref.kind == "convex_brush" and ref.item_id in brushes_by_id:
            br_list.append(brushes_by_id[ref.item_id])

    doc, pairs = _mirror_items_into_doc(
        backend.surface,
        doc,
        axis,
        entities=ent_specs,
        structures=st_list,
        instances=in_list,
        mprefabs=mp_list,
        volumes=vol_list,
        routes=rt_list,
        pzones=pz_list,
        occ=_seed_existing_occupied(backend, doc),
        ground_snap=True,
        preserve_entity_z_offset=True,
        definitions_by_id=definitions_by_id,
        brushes=br_list,
    )
    created_refs = tuple(VmfSelectionRef(k, iid) for k, iid in pairs)  # type: ignore[arg-type]
    if want_refs:
        return doc, created_refs
    return doc, tuple(r.item_id for r in created_refs if r.kind == "entity")


def mirror_added_entities_in_overlay(
    doc: VmfOverlayDocument,
    surface: Any,
    entities: Sequence[AddedEntity],
    axis: VmfMirrorAxis,
) -> tuple[VmfOverlayDocument, tuple[str, ...]]:
    """Mirror uncommitted ``AddedEntity`` items directly onto *doc* in one pure-core pass."""
    if not entities:
        return doc, ()
    occ: dict[str, list[Any]] = {
        "entity": [
            (float(e.origin[0]), float(e.origin[1]), float(e.origin[2]), e.classname.strip().lower(), str(e.model or "").strip().lower())
            for e in entities
        ],
        "structure": [], "instance": [], "mprefab": [], "block_volume": [], "overlay_route": [], "procedural_zone": [],
    }
    ent_specs = [(e.classname, e.model, e.kind, e.origin, e.angles, e.keyvalues, float(getattr(e, "scale", 1.0)), e.connections) for e in entities]
    doc, pairs = _mirror_items_into_doc(
        surface, doc, axis,
        entities=ent_specs, structures=(), instances=(), mprefabs=(), volumes=(), routes=(), pzones=(),
        occ=occ, ground_snap=True, preserve_entity_z_offset=True,
    )
    return doc, tuple(iid for _k, iid in pairs)


def append_mirrored_vmf_paste_items(
    backend: "VmfOverlaySceneBackend",
    doc: VmfOverlayDocument,
    axis: VmfMirrorAxis,
    *,
    placed_entities: Sequence[tuple[AddedEntity, tuple[float, float, float]]],
    placed_structures: Sequence[VmfBrushStructure],
    placed_instances: Sequence[VmfPrefabInstance],
    placed_mprefabs: Sequence[VmfMprefabInstance],
    placed_volumes: Sequence[VmfBlockVolume],
    placed_routes: Sequence[VmfOverlayRoute],
    placed_pzones: Sequence[ProceduralZone],
    placed_brushes: Sequence["ConvexBrush"] = (),
    ground_snap: bool = True,
    definitions_by_id: Mapping[str, MprefabDefinition] | None = None,
) -> tuple[VmfOverlayDocument, list[tuple[str, str]]]:
    """Append deduplicated mirrored counterparts for pasted VMF items onto *doc* (1 atomic Undo)."""
    if not axis.enabled:
        return doc, []
    occ: dict[str, list[Any]] = {
        "entity": [
            (float(pos[0]), float(pos[1]), float(pos[2]), ent.classname.strip().lower(), str(ent.model or "").strip().lower())
            for ent, pos in placed_entities
        ],
        "structure": [(float(s.origin[0]), float(s.origin[1]), str(s.kind)) for s in placed_structures],
        "instance": [(float(i.origin[0]), float(i.origin[1]), str(i.file).lower()) for i in placed_instances],
        "mprefab": [(float(m.origin[0]), float(m.origin[1]), str(m.asset_id)) for m in placed_mprefabs],
        "block_volume": [(*_vol_centroid_xy(v), str(v.resolved_zone_kind)) for v in placed_volumes],
        "overlay_route": [_pts_centroid_xy(r.points) for r in placed_routes if r.points],
        "procedural_zone": [(*_pts_centroid_xy(z.polygon), str(z.rule_preset)) for z in placed_pzones if z.polygon],
        "convex_brush": [(float(b.origin[0]), float(b.origin[1]), str(b.target_class)) for b in placed_brushes],
    }
    ent_specs = [(ent.classname, ent.model, ent.kind, pos, ent.angles, ent.keyvalues, float(getattr(ent, "scale", 1.0)), ent.connections) for ent, pos in placed_entities]
    return _mirror_items_into_doc(
        backend.surface, doc, axis,
        entities=ent_specs,
        structures=placed_structures,
        instances=placed_instances,
        mprefabs=placed_mprefabs,
        volumes=placed_volumes,
        routes=placed_routes,
        pzones=placed_pzones,
        occ=occ,
        ground_snap=ground_snap,
        preserve_entity_z_offset=False,
        definitions_by_id=definitions_by_id,
        brushes=placed_brushes,
    )


# ---------------------------------------------------------------------- Sym-Delete Partner Discovery (All 7 Types)


def expand_vmf_refs_with_mirror_partners(
    backend: "VmfOverlaySceneBackend",
    refs: Sequence[Any],
    axis: VmfMirrorAxis | None,
    *,
    tolerance_hu: float = 64.0,
) -> tuple[Any, ...]:
    """Expand *refs* with active mirrored counterparts across ALL 7 object types (identical + faction-swapped)."""
    if axis is None or not axis.enabled or not refs:
        return tuple(refs)
    from .vmf_selection import VmfSelectionRef
    from .vmf_structures import extract_vmf_instances, extract_vmf_structures

    ov = backend.overlay
    out: list[VmfSelectionRef] = []
    seen: set[tuple[str, str]] = set()
    for raw in refs:
        ref = raw if isinstance(raw, VmfSelectionRef) else VmfSelectionRef(raw.kind, raw.item_id)
        if (ref.kind, ref.item_id) not in seen:
            seen.add((ref.kind, ref.item_id))
            out.append(ref)

    structs = extract_vmf_structures(ov)
    insts = extract_vmf_instances(ov)
    mprefabs = extract_vmf_mprefabs(ov)
    vols = ov.block_volumes()
    routes = ov.routes
    pzones = ov.procedural_zones
    tol = float(tolerance_hu)

    def _add(kind: Any, item_id: str) -> None:
        if (kind, item_id) not in seen:
            seen.add((kind, item_id))
            out.append(VmfSelectionRef(kind, item_id))

    for ref in list(out):
        if ref.kind == "entity":
            obj = backend.objects.get(ref.item_id)
            if obj is None or obj.locked or obj.origin_layer == "procedural_zone":
                continue
            mx, my, _ = mirror_point_and_yaw(obj.origin[0], obj.origin[1], obj.angles[1], axis)
            valid_cls = frozenset((obj.classname.strip().lower(), swap_empires_faction_classname(obj.classname).strip().lower()))
            valid_mdl = frozenset((str(obj.model or "").strip().lower(), swap_empires_faction_model(obj.model or "").strip().lower()))
            best_id, best_d2 = None, tol * tol
            for cand in backend.objects.query_radius(mx, my, tol):
                if cand.object_id == obj.object_id or cand.locked or cand.origin_layer == "procedural_zone":
                    continue
                if cand.classname.strip().lower() not in valid_cls or str(cand.model or "").strip().lower() not in valid_mdl:
                    continue
                d2 = (cand.origin[0] - mx) ** 2 + (cand.origin[1] - my) ** 2
                if d2 <= best_d2:
                    best_d2, best_id = d2, cand.object_id
            if best_id is not None:
                _add("entity", best_id)
        elif ref.kind == "structure":
            st = next((s for s in structs if s.structure_id == ref.item_id), None)
            if st is not None:
                mx, my, _ = mirror_point_and_yaw(st.origin[0], st.origin[1], st.yaw_degrees, axis)
                partner = next((s for s in structs if s.structure_id != st.structure_id and s.kind == st.kind and _xy_near(s.origin[0], s.origin[1], mx, my, tol)), None)
                if partner is not None:
                    _add("structure", partner.structure_id)
        elif ref.kind == "instance":
            inst = next((i for i in insts if i.instance_id == ref.item_id), None)
            if inst is not None:
                mx, my, _ = mirror_point_and_yaw(inst.origin[0], inst.origin[1], inst.angles[1], axis)
                partner = next((i for i in insts if i.instance_id != inst.instance_id and i.file.lower() == inst.file.lower() and _xy_near(i.origin[0], i.origin[1], mx, my, tol)), None)
                if partner is not None:
                    _add("instance", partner.instance_id)
        elif ref.kind == "mprefab":
            mp = next((m for m in mprefabs if m.instance_id == ref.item_id), None)
            if mp is not None:
                mx, my, _ = mirror_point_and_yaw(mp.origin[0], mp.origin[1], mp.angles[1], axis)
                valid_assets = mprefab_counterpart_candidates(mp.asset_id)
                partner = next((m for m in mprefabs if m.instance_id != mp.instance_id and m.asset_id in valid_assets and _xy_near(m.origin[0], m.origin[1], mx, my, tol)), None)
                if partner is not None:
                    _add("mprefab", partner.instance_id)
        elif ref.kind == "block_volume":
            vol = next((v for v in vols if v.volume_id == ref.item_id), None)
            if vol is not None:
                vcx, vcy = _vol_centroid_xy(vol)
                mx, my, _ = mirror_point_and_yaw(vcx, vcy, 0.0, axis)
                m_pts = mirror_xy_points(vol.points_xy, axis) if vol.points_xy else ()
                for cand in vols:
                    if cand.volume_id == vol.volume_id or cand.resolved_zone_kind != vol.resolved_zone_kind:
                        continue
                    ccx, ccy = _vol_centroid_xy(cand)
                    if _xy_near(ccx, ccy, mx, my, tol) and (
                        not cand.points_xy or cand.contains_xy(mx, my, margin_hu=tol) or (m_pts and all(cand.contains_xy(px, py, margin_hu=tol) for px, py in m_pts))
                    ):
                        _add("block_volume", cand.volume_id)
                        break
        elif ref.kind == "overlay_route":
            rt = next((r for r in routes if r.route_id == ref.item_id), None)
            if rt is not None and rt.points:
                mcx, mcy = _pts_centroid_xy(mirror_xy_points(rt.points, axis))
                partner = next((r for r in routes if r.route_id != rt.route_id and r.points and _xy_near(*_pts_centroid_xy(r.points), mcx, mcy, tol)), None)
                if partner is not None:
                    _add("overlay_route", partner.route_id)
        elif ref.kind == "procedural_zone":
            pz = next((z for z in pzones if z.zone_id == ref.item_id), None)
            if pz is not None and pz.polygon:
                mcx, mcy = _pts_centroid_xy(mirror_xy_points(pz.polygon, axis))
                partner = next((z for z in pzones if z.zone_id != pz.zone_id and z.polygon and z.rule_preset == pz.rule_preset and _xy_near(*_pts_centroid_xy(z.polygon), mcx, mcy, tol)), None)
                if partner is not None:
                    _add("procedural_zone", partner.zone_id)
        elif ref.kind == "convex_brush":
            br = next((b for b in ov.convex_brushes if b.brush_id == ref.item_id), None)
            if br is not None:
                mx, my, _ = mirror_point_and_yaw(br.origin[0], br.origin[1], 0.0, axis)
                partner = next((b for b in ov.convex_brushes if b.brush_id != br.brush_id and b.target_class == br.target_class and _xy_near(b.origin[0], b.origin[1], mx, my, tol)), None)
                if partner is not None:
                    _add("convex_brush", partner.brush_id)

    return tuple(out)


# ---------------------------------------------------------------------- Active Symmetry Placement Builders


def append_mirrored_structure_to_doc(
    doc: VmfOverlayDocument, surface: Any, st: VmfBrushStructure, axis: VmfMirrorAxis | None,
) -> tuple[VmfOverlayDocument, VmfBrushStructure | None]:
    if axis is None or not axis.enabled:
        return doc, None
    from .vmf_structures import extract_vmf_structures, next_vmf_structure_id, sample_grounded_origin, upsert_vmf_structure

    mx, my, myaw = mirror_point_and_yaw(st.origin[0], st.origin[1], st.yaw_degrees, axis)
    if _xy_near(st.origin[0], st.origin[1], mx, my, 24.0):
        return doc, None
    if any(_xy_near(s.origin[0], s.origin[1], mx, my, 32.0) and s.kind == st.kind for s in extract_vmf_structures(doc)):
        return doc, None
    orig = sample_grounded_origin(surface, mx, my, fallback_z=st.origin[2])
    fac = swap_faction_code(st.faction) if axis.swap_faction else st.faction
    partner = replace(st, structure_id=next_vmf_structure_id(doc), origin=orig, yaw_degrees=myaw % 360.0, faction=fac)
    return upsert_vmf_structure(doc, partner), partner


def append_mirrored_instance_to_doc(
    doc: VmfOverlayDocument, surface: Any, inst: VmfPrefabInstance, axis: VmfMirrorAxis | None,
) -> tuple[VmfOverlayDocument, VmfPrefabInstance | None]:
    if axis is None or not axis.enabled:
        return doc, None
    from .vmf_structures import extract_vmf_instances, next_vmf_instance_id, sample_grounded_origin, upsert_vmf_instance

    mx, my, _ = mirror_point_and_yaw(inst.origin[0], inst.origin[1], inst.angles[1], axis)
    if _xy_near(inst.origin[0], inst.origin[1], mx, my, 24.0):
        return doc, None
    if any(_xy_near(i.origin[0], i.origin[1], mx, my, 32.0) and i.file.lower() == inst.file.lower() for i in extract_vmf_instances(doc)):
        return doc, None
    orig = sample_grounded_origin(surface, mx, my, fallback_z=inst.origin[2])
    partner = replace(inst, instance_id=next_vmf_instance_id(doc), origin=orig, angles=mirror_angles_3d(inst.angles, axis))
    return upsert_vmf_instance(doc, partner), partner


def append_mirrored_block_volume_to_doc(
    doc: VmfOverlayDocument, vol: VmfBlockVolume, axis: VmfMirrorAxis | None,
) -> tuple[VmfOverlayDocument, VmfBlockVolume | None]:
    if axis is None or not axis.enabled:
        return doc, None
    vcx, vcy = _vol_centroid_xy(vol)
    mx, my, _ = mirror_point_and_yaw(vcx, vcy, 0.0, axis)
    if _xy_near(vcx, vcy, mx, my, 24.0):
        return doc, None
    if any(_xy_near(*_vol_centroid_xy(v), mx, my, 32.0) and v.resolved_zone_kind == vol.resolved_zone_kind for v in doc.block_volumes()):
        return doc, None
    partner = mirror_block_volume_geometry(vol, axis, new_volume_id=doc.next_block_volume_id())
    return doc.with_block_volumes((partner,)), partner


def append_mirrored_overlay_route_to_doc(
    doc: VmfOverlayDocument, disp_engine: Any, route: VmfOverlayRoute, axis: VmfMirrorAxis | None,
) -> tuple[VmfOverlayDocument, VmfOverlayRoute | None]:
    if axis is None or not axis.enabled or len(route.points) < 2:
        return doc, None
    rcx, rcy = _pts_centroid_xy(route.points)
    mpts = mirror_xy_points(route.points, axis)
    mcx, mcy = _pts_centroid_xy(mpts)
    if _xy_near(rcx, rcy, mcx, mcy, 24.0):
        return doc, None
    if any(r.points and _xy_near(*_pts_centroid_xy(r.points), mcx, mcy, 32.0) for r in doc.routes):
        return doc, None
    from .vmf_backend_ops import build_add_overlay_route

    return build_add_overlay_route(
        doc, disp_engine, mpts,
        width_hu=route.width_hu, add_decal=route.add_decal,
        paint_blend_alpha=route.paint_blend_alpha, overlay_material=route.overlay_material,
    )


def append_mirrored_procedural_zone_to_doc(
    doc: VmfOverlayDocument, zone: ProceduralZone, axis: VmfMirrorAxis | None,
) -> tuple[VmfOverlayDocument, ProceduralZone | None]:
    if axis is None or not axis.enabled or len(zone.polygon) < 3:
        return doc, None
    pcx, pcy = _pts_centroid_xy(zone.polygon)
    mpts = mirror_xy_points(zone.polygon, axis)
    mcx, mcy = _pts_centroid_xy(mpts)
    if _xy_near(pcx, pcy, mcx, mcy, 24.0):
        return doc, None
    if any(z.polygon and z.rule_preset == zone.rule_preset and _xy_near(*_pts_centroid_xy(z.polygon), mcx, mcy, 32.0) for z in doc.procedural_zones):
        return doc, None
    partner = replace(zone, zone_id=doc.next_zone_id(), polygon=mpts, seed=zone.seed + 2)
    return doc.with_procedural_zone(partner), partner


def append_mirrored_resource_node_to_doc(
    doc: VmfOverlayDocument, surface: Any, x: float, y: float, z: float | None, axis: VmfMirrorAxis | None,
) -> VmfOverlayDocument:
    if axis is None or not axis.enabled:
        return doc
    mx, my, _ = mirror_point_and_yaw(x, y, 0.0, axis)
    if _xy_near(x, y, mx, my, 24.0):
        return doc
    from .vmf_backend_ops import build_resource_node_overlay

    nxt, _res_id, _prop_id = build_resource_node_overlay(doc, surface, mx, my, z=None if z is None else z)
    return nxt


def append_mirrored_commander_to_doc(
    doc: VmfOverlayDocument, surface: Any, active_objects: Sequence["SceneObject"],
    faction: str, x: float, y: float, z: float | None, axis: VmfMirrorAxis | None,
    *, base_by_hammer_id: Mapping[int, "SceneObject"] | None = None,
) -> VmfOverlayDocument:
    """Mirror a placed commander ONLY to the opposite faction when ``axis.enabled and axis.swap_faction``."""
    if axis is None or not axis.enabled or not axis.swap_faction:
        return doc
    fac = str(faction).upper()
    opp = swap_faction_code(fac)
    if opp is None or opp == fac:
        return doc
    mx, my, _ = mirror_point_and_yaw(x, y, 0.0, axis)
    if _xy_near(x, y, mx, my, 24.0):
        return doc
    from .vmf_backend_ops import build_place_faction_commander_overlay

    nxt, _oid = build_place_faction_commander_overlay(
        doc, active_objects, base_by_hammer_id or {}, surface, opp, mx, my, z=None if z is None else z,
    )
    return nxt


def append_mirrored_convex_brush_to_doc(
    doc: VmfOverlayDocument, brush: "ConvexBrush", axis: VmfMirrorAxis | None,
) -> tuple[VmfOverlayDocument, "ConvexBrush | None"]:
    if axis is None or not axis.enabled:
        return doc, None
    bx, by, _bz = brush.origin
    mx, my, _ = mirror_point_and_yaw(bx, by, 0.0, axis)
    if _xy_near(bx, by, mx, my, 16.0):
        return doc, None
    ent_cls = {e.brush_entity_id: e.classname.strip().lower() for e in doc.brush_entities}
    bkey = (brush.target_class, ent_cls.get(brush.brush_entity_id, ""))
    if any(_xy_near(b.origin[0], b.origin[1], mx, my, 24.0) and (b.target_class, ent_cls.get(b.brush_entity_id, "")) == bkey for b in doc.convex_brushes):
        return doc, None
    partner = mirror_convex_brush_geometry(brush, axis, new_brush_id=doc.next_convex_brush_id())
    doc, rebound = _upsert_mirrored_brushes_with_entities(doc, (brush,), (partner,), axis)
    return doc, rebound[0]


__all__ = [
    "append_mirrored_block_volume_to_doc",
    "append_mirrored_commander_to_doc",
    "append_mirrored_convex_brush_to_doc",
    "append_mirrored_instance_to_doc",
    "append_mirrored_overlay_route_to_doc",
    "append_mirrored_procedural_zone_to_doc",
    "append_mirrored_resource_node_to_doc",
    "append_mirrored_structure_to_doc",
    "append_mirrored_vmf_paste_items",
    "expand_vmf_refs_with_mirror_partners",
    "mirror_added_entities_in_overlay",
    "mirror_angles_3d",
    "mirror_block_volume_geometry",
    "mirror_convex_brush_geometry",
    "mirror_mprefab_instance_spec",
    "mirror_point_and_yaw",
    "mirror_selection_in_overlay",
    "mirror_xy_points",
    "mprefab_counterpart_candidates",
    "resolve_mirrored_mprefab_asset_id",
    "swap_empires_faction_classname",
    "swap_empires_faction_keyvalues",
    "swap_empires_faction_model",
    "swap_faction_code",
    "swap_mprefab_asset_id_prefix",
]
