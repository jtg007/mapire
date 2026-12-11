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

import numpy as np

from ..mprefab import (
    MprefabDefinition,
    VmfMprefabInstance,
    extract_vmf_mprefabs,
    next_vmf_mprefab_id,
    resolve_mprefab_counterpart_asset_id,
    upsert_vmf_mprefab,
)
from .vmf_math import (
    matrix_to_source_angles,
    normalize_angle_deg,
    source_angles_to_matrix,
)

if TYPE_CHECKING:
    from .interfaces import SceneObject
    from .overlay import AddedEntity, ProceduralZone, VmfBlockVolume, VmfOverlayDocument, VmfOverlayRoute
    from .vmf_backend import VmfOverlaySceneBackend
    from .vmf_balance_audit import VmfMirrorAxis
    from .vmf_selection import VmfSelectionRef
    from .vmf_structures import VmfBrushStructure, VmfPrefabInstance

_SKIP_COPY_KEYS = frozenset({"classname", "origin", "angles", "model", "hammerid"})


def _xy_near(ax: float, ay: float, bx: float, by: float, tol_hu: float) -> bool:
    dx, dy = float(ax) - float(bx), float(ay) - float(by)
    return dx * dx + dy * dy <= float(tol_hu) * float(tol_hu)


def _pts_centroid_xy(pts: Sequence[tuple[float, float]]) -> tuple[float, float]:
    n = float(len(pts))
    return (sum(float(p[0]) for p in pts) / n, sum(float(p[1]) for p in pts) / n)


def _vol_centroid_xy(vol: Any) -> tuple[float, float]:
    if vol.points_xy and len(vol.points_xy) >= 3:
        return _pts_centroid_xy(vol.points_xy)
    return (0.5 * (float(vol.bounds_min[0]) + float(vol.bounds_max[0])), 0.5 * (float(vol.bounds_min[1]) + float(vol.bounds_max[1])))


# ---------------------------------------------------------------------- 2D & 3D Mirror Math


def mirror_point_and_yaw(
    x: float,
    y: float,
    yaw_deg: float,
    axis: VmfMirrorAxis,
) -> tuple[float, float, float]:
    """Mirror a 2D point ``(x, y)`` and Source ``yaw_deg`` across *axis*."""
    cx, cy = float(axis.center_x), float(axis.center_y)
    dx, dy = float(x) - cx, float(y) - cy
    if axis.mode == "mirror_x":
        return (round(cx - dx, 4), round(float(y), 4), round(normalize_angle_deg(180.0 - float(yaw_deg)), 4))
    if axis.mode == "mirror_y":
        return (round(float(x), 4), round(cy - dy, 4), round(normalize_angle_deg(-float(yaw_deg)), 4))
    if axis.mode == "point_180":
        return (round(cx - dx, 4), round(cy - dy, 4), round(normalize_angle_deg(float(yaw_deg) + 180.0), 4))
    ux, uy = axis.axis_direction_xy()
    proj = dx * ux + dy * uy
    rx, ry = 2.0 * proj * ux - dx, 2.0 * proj * uy - dy
    return (round(cx + rx, 4), round(cy + ry, 4), round(normalize_angle_deg(2.0 * float(axis.angle_deg) - float(yaw_deg)), 4))


def _mirror_reflection_matrix_3d(axis: VmfMirrorAxis) -> tuple[np.ndarray, bool]:
    if axis.mode == "point_180":
        return np.diag([-1.0, -1.0, 1.0]), False
    if axis.mode == "mirror_x":
        return np.diag([-1.0, 1.0, 1.0]), True
    if axis.mode == "mirror_y":
        return np.diag([1.0, -1.0, 1.0]), True
    ux, uy = axis.axis_direction_xy()
    n = np.array([-uy, ux, 0.0], dtype=np.float64)
    return (np.eye(3, dtype=np.float64) - 2.0 * np.outer(n, n)), True


def mirror_angles_3d(
    angles_pyr: Sequence[float],
    axis: VmfMirrorAxis,
) -> tuple[float, float, float]:
    """Reflect full 3D Source ``QAngle(pitch, yaw, roll)`` geometrically across *axis* (``det = +1``)."""
    r_mat = source_angles_to_matrix(angles_pyr)
    m_mat, is_refl = _mirror_reflection_matrix_3d(axis)
    r_new = (m_mat @ r_mat @ np.diag([1.0, -1.0, 1.0])) if is_refl else (m_mat @ r_mat)
    return matrix_to_source_angles(r_new)


def mirror_xy_points(
    points_xy: Sequence[tuple[float, float]],
    axis: VmfMirrorAxis,
) -> tuple[tuple[float, float], ...]:
    """Mirror a sequence of 2D points across *axis*."""
    return tuple(
        (mirror_point_and_yaw(px, py, 0.0, axis)[0], mirror_point_and_yaw(px, py, 0.0, axis)[1])
        for px, py in points_xy
    )


# ---------------------------------------------------------------------- Faction & Counterpart Swapping


def swap_faction_code(faction: str | None) -> str | None:
    if faction == "BE":
        return "NF"
    if faction == "NF":
        return "BE"
    return faction


def swap_empires_faction_classname(classname: str) -> str:
    """Swap Brenodi Empire (``imp``) <-> Northern Faction (``nf``) tokens in an Empires classname."""
    c = str(classname or "")
    cl = c.lower()
    if "_imp_" in cl:
        idx = cl.index("_imp_")
        return c[:idx] + "_nf_" + c[idx + 5 :]
    if "_nf_" in cl:
        idx = cl.index("_nf_")
        return c[:idx] + "_imp_" + c[idx + 4 :]
    if cl.endswith("_imp"):
        return c[:-4] + "_nf"
    if cl.endswith("_nf"):
        return c[:-3] + "_imp"
    return c


def swap_empires_faction_model(model: str) -> str:
    """Swap Empires BE <-> NF StudioMDL asset paths cleanly when mirroring faction entities."""
    m = str(model or "")
    if not m:
        return ""
    ml = m.replace("\\", "/").lower()
    if "models/imperial/" in ml:
        return ml.replace("models/imperial/", "models/nf/").replace("/imp_", "/nf_")
    if "models/nf/" in ml:
        return ml.replace("models/nf/", "models/imperial/").replace("/nf_", "/imp_")
    return m


def swap_empires_faction_keyvalues(
    classname: str,
    keyvalues: Sequence[tuple[str, str]],
) -> tuple[tuple[str, str], ...]:
    """Swap team ownership / targetname suffixes for mirrored Empires entities."""
    cl = classname.strip().lower()
    out: list[tuple[str, str]] = []
    for k, v in keyvalues:
        kl, val = str(k).lower(), str(v)
        if cl == "emp_cap_point" and kl == "teamowner":
            val = "2" if val == "1" else ("1" if val == "2" else val)
        elif kl == "targetname" and val:
            val = f"{val}_sym"
        out.append((str(k), val))
    return tuple(out)


def swap_mprefab_asset_id_prefix(asset_id: str) -> str:
    """Swap ``be_`` <-> ``nf_`` asset ID prefixes (or return unchanged for neutral assets)."""
    aid = str(asset_id or "")
    low = aid.lower()
    if low.startswith("be_"):
        return "nf_" + aid[3:]
    if low.startswith("nf_"):
        return "be_" + aid[3:]
    return aid


def mprefab_counterpart_candidates(asset_id: str) -> frozenset[str]:
    """Return both original and faction-swapped asset IDs for symmetric partner lookup."""
    aid = str(asset_id or "")
    swapped = swap_mprefab_asset_id_prefix(aid)
    return frozenset((aid, swapped)) if swapped != aid else frozenset((aid,))


def resolve_mirrored_mprefab_asset_id(
    asset_id: str,
    definitions_by_id: Mapping[str, MprefabDefinition] | None,
    *,
    axis: VmfMirrorAxis,
    explicit_counterpart: str = "",
) -> str:
    """Resolve the mirrored ``.mprefab`` asset ID strictly respecting ``axis.swap_faction``."""
    if not axis.swap_faction:
        return str(asset_id)
    if definitions_by_id:
        return resolve_mprefab_counterpart_asset_id(
            asset_id, definitions_by_id, explicit_counterpart=explicit_counterpart
        )
    if explicit_counterpart:
        return str(explicit_counterpart)
    return swap_mprefab_asset_id_prefix(asset_id)


def mirror_mprefab_instance_spec(
    mp: VmfMprefabInstance,
    *,
    new_instance_id: str,
    origin: tuple[float, float, float],
    angles: tuple[float, float, float],
    axis: VmfMirrorAxis,
    definitions_by_id: Mapping[str, MprefabDefinition] | None = None,
) -> VmfMprefabInstance:
    """Construct a mirrored ``VmfMprefabInstance`` honoring ``axis.swap_faction`` and 3D angles."""
    if not axis.swap_faction:
        return replace(mp, instance_id=new_instance_id, origin=origin, angles=angles)
    def_map = definitions_by_id or {}
    src_def = def_map.get(mp.asset_id)
    partner_id = resolve_mirrored_mprefab_asset_id(
        mp.asset_id,
        def_map,
        axis=axis,
        explicit_counterpart=src_def.counterpart_asset_id if src_def is not None else "",
    )
    partner_def = def_map.get(partner_id)
    if partner_def is not None:
        return replace(
            VmfMprefabInstance.from_definition(
                new_instance_id, partner_def, origin, yaw_degrees=angles[1], skin=mp.skin
            ),
            angles=angles,
        )
    swapped_model = mp.model_path.replace(mp.asset_id, partner_id) if partner_id != mp.asset_id else mp.model_path
    swapped_bundle = mp.bundle_path.replace(mp.asset_id, partner_id) if partner_id != mp.asset_id else mp.bundle_path
    return replace(
        mp,
        instance_id=new_instance_id,
        asset_id=partner_id,
        model_path=swapped_model,
        bundle_path=swapped_bundle,
        origin=origin,
        angles=angles,
    )


def mirror_block_volume_geometry(
    vol: VmfBlockVolume,
    axis: VmfMirrorAxis,
    *,
    new_volume_id: str,
) -> VmfBlockVolume:
    """Mirror a box or polygon :class:`VmfBlockVolume` across *axis*, swapping team iff ``axis.swap_faction``."""
    if vol.points_xy:
        mpts = mirror_xy_points(vol.points_xy, axis)
        xs, ys = [p[0] for p in mpts], [p[1] for p in mpts]
        bmin, bmax = (min(xs), min(ys), vol.bounds_min[2]), (max(xs), max(ys), vol.bounds_max[2])
    else:
        mpts = ()
        c0 = mirror_point_and_yaw(vol.bounds_min[0], vol.bounds_min[1], 0.0, axis)
        c1 = mirror_point_and_yaw(vol.bounds_max[0], vol.bounds_max[1], 0.0, axis)
        bmin = (min(c0[0], c1[0]), min(c0[1], c1[1]), vol.bounds_min[2])
        bmax = (max(c0[0], c1[0]), max(c0[1], c1[1]), vol.bounds_max[2])
    mteam = (swap_faction_code(vol.team) or vol.team) if axis.swap_faction else vol.team
    return replace(vol, volume_id=new_volume_id, bounds_min=bmin, bounds_max=bmax, points_xy=mpts, team=mteam)


def _sample_mirrored_z(
    surface: Any,
    src_xyz: tuple[float, float, float],
    mx: float,
    my: float,
    *,
    ground_snap: bool = True,
    preserve_height_offset: bool = True,
) -> float:
    if not ground_snap:
        return float(src_xyz[2])
    hit = surface.sample_ground(mx, my, ref_z=src_xyz[2])
    if hit is None:
        return float(src_xyz[2])
    if not preserve_height_offset:
        return float(hit.z)
    src_hit = surface.sample_ground(src_xyz[0], src_xyz[1], ref_z=src_xyz[2])
    z_off = (float(src_xyz[2]) - float(src_hit.z)) if src_hit is not None else 0.0
    if not (-128.0 <= z_off <= 128.0):
        z_off = 0.0
    return float(hit.z + z_off)


def _sync_mirrored_light_pitch_kv(
    classname: str,
    angles_pyr: tuple[float, float, float],
    kvs: tuple[tuple[str, str], ...],
) -> tuple[tuple[str, str], ...]:
    """Keep light_spot / light_environment ``pitch`` KV synchronized with mirrored ``angles[0]``."""
    from .vmf_lights import sync_source_light_pitch_kvs

    return sync_source_light_pitch_kvs(classname, angles_pyr, kvs)


# ---------------------------------------------------------------------- Shared 7-Type Mirror Kernel


def _mirror_items_into_doc(
    surface: Any,
    doc: VmfOverlayDocument,
    axis: VmfMirrorAxis,
    *,
    entities: Sequence[tuple[str, str, str, tuple[float, float, float], tuple[float, float, float], Sequence[tuple[str, str]]]],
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

    for classname, model, kind, pos, angles, raw_kvs in entities:
        mx, my, _ = mirror_point_and_yaw(pos[0], pos[1], angles[1], axis)
        if _xy_near(pos[0], pos[1], mx, my, 16.0):
            continue
        cname = swap_empires_faction_classname(classname) if axis.swap_faction else classname
        mdl = swap_empires_faction_model(model or "") if axis.swap_faction else (model or "")
        cl, ml = cname.strip().lower(), mdl.strip().lower()
        if any(_xy_near(ox, oy, mx, my, 16.0) and oc == cl and om == ml for ox, oy, oc, om in occ["entity"]):
            continue
        occ["entity"].append((mx, my, cl, ml))
        mz = _sample_mirrored_z(
            surface, pos, mx, my, ground_snap=ground_snap, preserve_height_offset=preserve_entity_z_offset
        )
        eff_angles = (
            resolve_source_light_qangle(angles, kv_ci(raw_kvs).get("pitch"))
            if is_directional_light_classname(classname)
            else angles
        )
        mang = mirror_angles_3d(eff_angles, axis)
        clean_kvs = tuple((str(k), str(v)) for k, v in raw_kvs if str(k).lower() not in _SKIP_COPY_KEYS)
        kvs = swap_empires_faction_keyvalues(cname, clean_kvs) if axis.swap_faction else clean_kvs
        kvs = _sync_mirrored_light_pitch_kv(cname, mang, kvs)
        eid = doc.next_added_entity_id()
        doc = doc.with_added_entity(
            AddedEntity(entity_id=eid, classname=cname, origin=(mx, my, mz), angles=mang, model=mdl, keyvalues=kvs, kind=kind)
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

    return doc, created


def _seed_existing_occupied(backend: "VmfOverlaySceneBackend", doc: VmfOverlayDocument) -> dict[str, list[Any]]:
    from .vmf_structures import extract_vmf_instances, extract_vmf_structures

    return {
        "entity": [
            (float(o.origin[0]), float(o.origin[1]), o.classname.strip().lower(), str(o.model or "").strip().lower())
            for o in backend.objects.active_objects()
            if not o.locked and o.origin_layer != "procedural_zone"
        ],
        "structure": [(float(s.origin[0]), float(s.origin[1]), str(s.kind)) for s in extract_vmf_structures(doc)],
        "instance": [(float(i.origin[0]), float(i.origin[1]), str(i.file).lower()) for i in extract_vmf_instances(doc)],
        "mprefab": [(float(m.origin[0]), float(m.origin[1]), str(m.asset_id)) for m in extract_vmf_mprefabs(doc)],
        "block_volume": [(*_vol_centroid_xy(v), str(v.resolved_zone_kind)) for v in doc.block_volumes()],
        "overlay_route": [_pts_centroid_xy(r.points) for r in doc.routes if r.points],
        "procedural_zone": [(*_pts_centroid_xy(z.polygon), str(z.rule_preset)) for z in doc.procedural_zones if z.polygon],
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

    ent_specs: list[Any] = []
    st_list: list[VmfBrushStructure] = []
    in_list: list[VmfPrefabInstance] = []
    mp_list: list[VmfMprefabInstance] = []
    vol_list: list[VmfBlockVolume] = []
    rt_list: list[VmfOverlayRoute] = []
    pz_list: list[ProceduralZone] = []

    for ref in refs:
        if ref.kind == "entity":
            obj = backend.objects.get(ref.item_id)
            if obj is not None and not obj.locked and obj.origin_layer != "procedural_zone":
                ent_specs.append((obj.classname, obj.model, obj.kind, obj.origin, obj.angles, obj.kv))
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
            (float(e.origin[0]), float(e.origin[1]), e.classname.strip().lower(), str(e.model or "").strip().lower())
            for e in entities
        ],
        "structure": [], "instance": [], "mprefab": [], "block_volume": [], "overlay_route": [], "procedural_zone": [],
    }
    ent_specs = [(e.classname, e.model, e.kind, e.origin, e.angles, e.keyvalues) for e in entities]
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
    ground_snap: bool = True,
    definitions_by_id: Mapping[str, MprefabDefinition] | None = None,
) -> tuple[VmfOverlayDocument, list[tuple[str, str]]]:
    """Append deduplicated mirrored counterparts for pasted VMF items onto *doc* (1 atomic Undo)."""
    if not axis.enabled:
        return doc, []
    occ: dict[str, list[Any]] = {
        "entity": [
            (float(pos[0]), float(pos[1]), ent.classname.strip().lower(), str(ent.model or "").strip().lower())
            for ent, pos in placed_entities
        ],
        "structure": [(float(s.origin[0]), float(s.origin[1]), str(s.kind)) for s in placed_structures],
        "instance": [(float(i.origin[0]), float(i.origin[1]), str(i.file).lower()) for i in placed_instances],
        "mprefab": [(float(m.origin[0]), float(m.origin[1]), str(m.asset_id)) for m in placed_mprefabs],
        "block_volume": [(*_vol_centroid_xy(v), str(v.resolved_zone_kind)) for v in placed_volumes],
        "overlay_route": [_pts_centroid_xy(r.points) for r in placed_routes if r.points],
        "procedural_zone": [(*_pts_centroid_xy(z.polygon), str(z.rule_preset)) for z in placed_pzones if z.polygon],
    }
    ent_specs = [(ent.classname, ent.model, ent.kind, pos, ent.angles, ent.keyvalues) for ent, pos in placed_entities]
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


__all__ = [
    "append_mirrored_block_volume_to_doc",
    "append_mirrored_commander_to_doc",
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
