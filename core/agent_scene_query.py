"""Pure-core filtered object inspection serializer for ``mapire://scene/objects``.

Allows agents to inspect exact geometry, faces/UVs/materials, keyvalues, and
I/O connections for requested IDs or filtered subsets (``ids``, ``classname``,
``kind``, ``q``, ``detail=compact|full``, ``limit``) across both VMF overlay
and procedural scenes without full snapshots.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from .agent_context import world_xy_to_minimap_sector
from .agent_context_selections import safe_sample_heightfield
from .brush_entities import BrushEntityRecord, compound_brushes_aabb, compound_brushes_center, member_brushes_for_entity
from .convex_brush import ConvexBrush
from .convex_brush_uv import BrushFaceSpec
from .mprefab import extract_vmf_mprefabs
from .project_state import ProjectState
from .scene.vmf_io_types import parse_connection_spec
from .scene.vmf_structures import extract_vmf_structures
from .terrain.heightfield import HeightField

COMPACT_OBJECTS_BUDGET_BYTES: int = 5800
AUTO_FULL_MAX_HITS: int = 8
DEFAULT_FULL_DETAIL_LIMIT: int = 32

_KIND_ALIASES: dict[str, str] = {
    "entity": "entity",
    "entities": "entity",
    "point_entity": "entity",
    "brush": "convex_brush",
    "brushes": "convex_brush",
    "convex_brush": "convex_brush",
    "convex_brushes": "convex_brush",
    "brush_entity": "brush_entity",
    "brush_entities": "brush_entity",
    "mprefab": "mprefab",
    "mprefabs": "mprefab",
    "prefab": "mprefab",
    "block_volume": "block_volume",
    "block_volumes": "block_volume",
    "volume": "block_volume",
    "map_zone": "map_zone",
    "map_zones": "map_zone",
    "zone": "zone",
    "route": "route",
    "routes": "route",
    "structure": "structure",
    "structures": "structure",
    "prop": "prop",
    "props": "prop",
    "base": "base",
    "bases": "base",
    "resource": "resource",
    "resources": "resource",
    "base_solid": "base_solid",
    "base_solids": "base_solid",
    "solid": "base_solid",
}


def _r2(v: float) -> float:
    return round(float(v), 2)


def _r3(vec: Sequence[float]) -> list[float]:
    return [round(float(vec[0]), 2), round(float(vec[1]), 2), round(float(vec[2]), 2)]


def _r4(vec: Sequence[float]) -> list[float]:
    return [round(float(vec[0]), 4), round(float(vec[1]), 4), round(float(vec[2]), 4)]


def _serialize_face(index: int, face: BrushFaceSpec) -> dict[str, Any]:
    ua = face.uaxis or (1.0, 0.0, 0.0, 0.0)
    va = face.vaxis or (0.0, -1.0, 0.0, 0.0)
    return {
        "index": int(index),
        "material": face.material,
        "normal": _r4(face.normal),
        "dist": round(float(face.dist), 4),
        "uaxis": [round(float(ua[0]), 5), round(float(ua[1]), 5), round(float(ua[2]), 5), round(float(ua[3]), 4)],
        "vaxis": [round(float(va[0]), 5), round(float(va[1]), 5), round(float(va[2]), 5), round(float(va[3]), 4)],
        "u_scale": round(float(face.u_scale), 4),
        "v_scale": round(float(face.v_scale), 4),
        "rotation": round(float(face.rotation), 2),
        "lightmap_scale": int(face.lightmap_scale),
    }


def _serialize_connections(raw_conns: Sequence[tuple[str, str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for output_name, raw_val in raw_conns:
        parsed = parse_connection_spec(output_name, raw_val)
        if parsed is not None:
            out.append(
                {
                    "output": parsed.output,
                    "target": parsed.target,
                    "input": parsed.input_name,
                    "parameter": parsed.params,
                    "delay": round(float(parsed.delay), 3),
                    "times_to_fire": int(parsed.times),
                }
            )
        else:
            out.append({"output": str(output_name), "value": str(raw_val)})
    return out


def _resolve_bounds_xy(
    vmf_backend: Any | None,
    project_state: ProjectState | None,
    heightfield: HeightField | None,
    bounds_xy: tuple[float, float, float, float] | None,
) -> tuple[float, float, float, float]:
    if bounds_xy is not None:
        return (float(bounds_xy[0]), float(bounds_xy[1]), float(bounds_xy[2]), float(bounds_xy[3]))
    if vmf_backend is not None:
        b = vmf_backend.surface.bounds
        return (float(b.min_x), float(b.max_x), float(b.min_y), float(b.max_y))
    if heightfield is not None:
        return (
            float(heightfield.min_x_hu),
            float(heightfield.max_x_hu),
            float(heightfield.min_y_hu),
            float(heightfield.max_y_hu),
        )
    if project_state is not None:
        hw, hh = 0.5 * float(project_state.map_width_hu), 0.5 * float(project_state.map_height_hu)
        return (-hw, hw, -hh, hh)
    return (-8192.0, 8192.0, -8192.0, 8192.0)


def _normalize_kinds(raw_kinds: Sequence[str], *, is_vmf: bool) -> frozenset[str]:
    out: set[str] = set()
    for raw in raw_kinds:
        k = _KIND_ALIASES.get(str(raw or "").strip().lower(), str(raw or "").strip().lower())
        if not k:
            continue
        if k == "zone":
            out.add("block_volume" if is_vmf else "map_zone")
        else:
            out.add(k)
    return frozenset(out)


def _split_query_terms(query: str) -> tuple[str, ...]:
    q = str(query or "").strip().lower()
    if not q:
        return ()
    return tuple(dict.fromkeys(tok.strip() for tok in q.split(",") if tok.strip()))


def _matches_query_terms(terms: tuple[str, ...], blob: str) -> bool:
    if not terms:
        return True
    low = blob.lower()
    return any(all(part in low for part in term.split()) for term in terms)


def _matches_classname(class_filters: frozenset[str], *candidates: str) -> bool:
    if not class_filters:
        return True
    lows = [str(c or "").strip().lower() for c in candidates if str(c or "").strip()]
    for flt in class_filters:
        if "*" in flt:
            needle = flt.replace("*", "")
            if any(needle in cand for cand in lows):
                return True
        elif any(cand == flt for cand in lows):
            return True
    return False


def _trim_objects_to_budget(
    envelope: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    budget_bytes: int = COMPACT_OBJECTS_BUDGET_BYTES,
) -> tuple[list[dict[str, Any]], bool]:
    base_bytes = len(json.dumps({**envelope, "objects": []}, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    remaining = max(256, budget_bytes - base_bytes)
    kept: list[dict[str, Any]] = []
    used = 0
    truncated = False
    for row in rows:
        row_bytes = len(json.dumps(row, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) + 1
        if kept and used + row_bytes > remaining:
            truncated = True
            break
        kept.append(row)
        used += row_bytes
    return kept, truncated


def _collect_convex_brush_candidates(
    brushes: Sequence[ConvexBrush],
    brush_entities_by_id: Mapping[str, BrushEntityRecord],
    bounds_xy: tuple[float, float, float, float],
) -> list[tuple[str, str, set[str], tuple[str, ...], str, Any]]:
    out: list[tuple[str, str, set[str], tuple[str, ...], str, Any]] = []
    for br in brushes:
        be_rec = brush_entities_by_id.get(br.brush_entity_id) if br.brush_entity_id else None
        cnames = (br.target_class, be_rec.classname) if be_rec is not None else (br.target_class,)
        id_keys = {br.brush_id.lower(), f"convex_brush:{br.brush_id.lower()}"}
        mats = " ".join(br.materials)
        blob = f"{br.brush_id} convex_brush {br.target_class} {br.brush_entity_id} {be_rec.classname if be_rec else ''} {br.label} {mats}"

        def _build(full: bool, _br: ConvexBrush = br, _be: BrushEntityRecord | None = be_rec) -> dict[str, Any]:
            cx, cy, cz = _br.center_xyz
            row: dict[str, Any] = {
                "kind": "convex_brush",
                "item_id": _br.brush_id,
                "classname": _be.classname if _be is not None else _br.target_class,
                "target_class": _br.target_class,
                "origin_hu": _r3((cx, cy, cz)),
                "bounds_min_hu": _r3(_br.bounds_min),
                "bounds_max_hu": _r3(_br.bounds_max),
                "size_hu": _r3(_br.size_hu),
                "face_count": _br.face_count,
                "primary_material": _br.primary_material,
                "physics_class": _br.physics_class,
                "sector": world_xy_to_minimap_sector(cx, cy, bounds_xy),
            }
            if _br.brush_entity_id:
                row["brush_entity_id"] = _br.brush_entity_id
            if _br.label:
                row["label"] = _br.label
            if _br.source_base_solid_id is not None:
                row["source_base_solid_id"] = int(_br.source_base_solid_id)
            if full:
                row["volume_hu3"] = _r2(_br.volume_hu3)
                row["min_thickness_hu"] = _r2(_br.min_thickness_hu)
                row["materials"] = list(_br.materials)
                if _br.group_id:
                    row["group_id"] = _br.group_id
                row["auto_nodraw_hidden"] = bool(_br.auto_nodraw_hidden)
                row["faces"] = [_serialize_face(i, f) for i, f in enumerate(_br.faces)]
            return row

        out.append(("convex_brush", br.brush_id, id_keys, cnames, blob, _build))
    return out


def _collect_brush_entity_candidates(
    brush_entities: Sequence[BrushEntityRecord],
    brushes: Sequence[ConvexBrush],
    bounds_xy: tuple[float, float, float, float],
) -> list[tuple[str, str, set[str], tuple[str, ...], str, Any]]:
    out: list[tuple[str, str, set[str], tuple[str, ...], str, Any]] = []
    for rec in brush_entities:
        members = member_brushes_for_entity(brushes, rec.brush_entity_id)
        center = rec.origin_hu or compound_brushes_center(members) or (0.0, 0.0, 0.0)
        aabb = compound_brushes_aabb(members)
        tn = rec.targetname
        id_keys = {rec.brush_entity_id.lower(), f"brush_entity:{rec.brush_entity_id.lower()}"}
        if tn:
            id_keys.add(f"targetname:{tn.lower()}")
        props_str = " ".join(f"{k}={v}" for k, v in rec.properties)
        blob = f"{rec.brush_entity_id} brush_entity {rec.classname} {tn} {props_str}"

        def _build(
            full: bool,
            _rec: BrushEntityRecord = rec,
            _members: tuple[ConvexBrush, ...] = members,
            _center: tuple[float, float, float] = center,
            _aabb: tuple[tuple[float, float, float], tuple[float, float, float]] | None = aabb,
        ) -> dict[str, Any]:
            row: dict[str, Any] = {
                "kind": "brush_entity",
                "item_id": _rec.brush_entity_id,
                "classname": _rec.classname,
                "origin_hu": _r3(_center),
                "brush_ids": [m.brush_id for m in _members],
                "brush_count": len(_members),
                "kv_count": len(_rec.properties),
                "io_count": len(_rec.connections),
                "sector": world_xy_to_minimap_sector(_center[0], _center[1], bounds_xy),
            }
            if _rec.targetname:
                row["targetname"] = _rec.targetname
            if _rec.source_base_entity_id is not None:
                row["source_base_entity_id"] = int(_rec.source_base_entity_id)
            if full:
                row["keyvalues"] = dict(_rec.properties)
                row["connections"] = _serialize_connections(_rec.connections)
                row["explicit_origin_hu"] = _r3(_rec.origin_hu) if _rec.origin_hu is not None else None
                if _aabb is not None:
                    row["bounds_min_hu"] = _r3(_aabb[0])
                    row["bounds_max_hu"] = _r3(_aabb[1])
                row["member_brushes"] = [
                    {
                        "brush_id": m.brush_id,
                        "bounds_min_hu": _r3(m.bounds_min),
                        "bounds_max_hu": _r3(m.bounds_max),
                        "face_count": m.face_count,
                        "primary_material": m.primary_material,
                    }
                    for m in _members
                ]
            return row

        out.append(("brush_entity", rec.brush_entity_id, id_keys, (rec.classname,), blob, _build))
    return out


def _collect_vmf_candidates(
    vmf_backend: Any,
    bounds_xy: tuple[float, float, float, float],
    *,
    include_base_solids: bool,
) -> list[tuple[str, str, set[str], tuple[str, ...], str, Any]]:
    candidates: list[tuple[str, str, set[str], tuple[str, ...], str, Any]] = []
    ov = vmf_backend.overlay
    brushes: tuple[ConvexBrush, ...] = tuple(getattr(ov, "convex_brushes", ()) or ())
    brush_ents: tuple[BrushEntityRecord, ...] = tuple(getattr(ov, "brush_entities", ()) or ())
    be_map = {rec.brush_entity_id: rec for rec in brush_ents}

    # 1. Entities (base + overlay point/prop/brush entities)
    for obj in vmf_backend.objects.active_objects():
        kv_dict = dict(getattr(obj, "kv", ()) or ())
        tn = str(kv_dict.get("targetname") or "").strip()
        conns = tuple(getattr(obj, "connections", ()) or ())
        id_keys = {str(obj.object_id).lower(), f"entity:{str(obj.object_id).lower()}"}
        if obj.hammer_id is not None:
            id_keys.add(f"hammerid:{int(obj.hammer_id)}")
            id_keys.add(f"hammer_id:{int(obj.hammer_id)}")
        if tn:
            id_keys.add(f"targetname:{tn.lower()}")
        blob = f"{obj.object_id} entity {obj.kind} {obj.classname} {tn} {obj.model or ''} {obj.label or ''} {obj.faction or ''}"

        def _build_ent(
            full: bool,
            _obj: Any = obj,
            _kv: dict[str, str] = kv_dict,
            _tn: str = tn,
            _conns: tuple[tuple[str, str], ...] = conns,
        ) -> dict[str, Any]:
            row: dict[str, Any] = {
                "kind": "entity",
                "item_id": str(_obj.object_id),
                "classname": str(_obj.classname),
                "origin_hu": _r3(_obj.origin),
                "angles": _r3(_obj.angles),
                "origin_layer": str(_obj.origin_layer),
                "kv_count": len(_kv),
                "io_count": len(_conns),
                "sector": world_xy_to_minimap_sector(_obj.origin[0], _obj.origin[1], bounds_xy),
            }
            if _tn:
                row["targetname"] = _tn
            if _obj.model:
                row["model"] = str(_obj.model)
            if _obj.faction:
                row["faction"] = str(_obj.faction)
            if _obj.hammer_id is not None:
                row["hammer_id"] = int(_obj.hammer_id)
            sc = round(float(getattr(_obj, "scale", 1.0)), 2)
            if abs(sc - 1.0) > 1e-4 or full:
                row["scale"] = sc
            if full:
                row["role"] = str(_obj.kind)
                if _obj.label:
                    row["label"] = str(_obj.label)
                row["locked"] = bool(_obj.locked)
                row["keyvalues"] = dict(_kv)
                row["connections"] = _serialize_connections(_conns)
                if _obj.bounds_min is not None and _obj.bounds_max is not None:
                    row["bounds_min_hu"] = _r3(_obj.bounds_min)
                    row["bounds_max_hu"] = _r3(_obj.bounds_max)
            return row

        candidates.append(("entity", str(obj.object_id), id_keys, (str(obj.classname), str(obj.kind)), blob, _build_ent))

    # 2. ConvexBrushes & BrushEntities
    candidates.extend(_collect_convex_brush_candidates(brushes, be_map, bounds_xy))
    candidates.extend(_collect_brush_entity_candidates(brush_ents, brushes, bounds_xy))

    # 3. Mprefabs
    for mp in extract_vmf_mprefabs(ov):
        id_keys = {mp.instance_id.lower(), f"mprefab:{mp.instance_id.lower()}"}
        blob = f"{mp.instance_id} mprefab {mp.asset_id} {mp.model_path} {mp.label}"

        def _build_mp(full: bool, _mp: Any = mp) -> dict[str, Any]:
            row: dict[str, Any] = {
                "kind": "mprefab",
                "item_id": _mp.instance_id,
                "asset_id": _mp.asset_id,
                "origin_hu": _r3(_mp.origin),
                "yaw_deg": round(float(_mp.angles[1]) % 360.0, 2),
                "scale": round(float(_mp.scale), 2),
                "solid": bool(_mp.solid),
                "sector": world_xy_to_minimap_sector(_mp.origin[0], _mp.origin[1], bounds_xy),
            }
            if full:
                row["angles"] = _r3(_mp.angles)
                row["bundle_path"] = str(_mp.bundle_path)
                row["model_path"] = str(_mp.model_path)
                row["skin"] = int(_mp.skin)
                row["bounds_min_hu"] = _r3(_mp.bounds_min_hu)
                row["bounds_max_hu"] = _r3(_mp.bounds_max_hu)
                row["vis_blocker_count"] = len(_mp.vis_blockers)
                row["zone_count"] = len(_mp.zones)
                if _mp.source_format:
                    row["source_format"] = _mp.source_format
                if _mp.collision_mode:
                    row["collision_mode"] = _mp.collision_mode
                if _mp.label:
                    row["label"] = _mp.label
            return row

        candidates.append(("mprefab", mp.instance_id, id_keys, (mp.asset_id, "mprefab"), blob, _build_mp))

    # 4. Block Volumes
    for vol in ov.block_volumes():
        cx = 0.5 * (vol.bounds_min[0] + vol.bounds_max[0])
        cy = 0.5 * (vol.bounds_min[1] + vol.bounds_max[1])
        cz = 0.5 * (vol.bounds_min[2] + vol.bounds_max[2])
        zk = vol.resolved_zone_kind.value
        id_keys = {vol.volume_id.lower(), f"block_volume:{vol.volume_id.lower()}"}
        blob = f"{vol.volume_id} block_volume {zk} {vol.team} {vol.label} {vol.nav_tags}"

        def _build_vol(
            full: bool,
            _vol: Any = vol,
            _zk: str = zk,
            _c: tuple[float, float, float] = (cx, cy, cz),
        ) -> dict[str, Any]:
            row: dict[str, Any] = {
                "kind": "block_volume",
                "item_id": _vol.volume_id,
                "zone_kind": _zk,
                "team": _vol.team,
                "label": _vol.label,
                "origin_hu": _r3(_c),
                "bounds_min_hu": _r3(_vol.bounds_min),
                "bounds_max_hu": _r3(_vol.bounds_max),
                "sector": world_xy_to_minimap_sector(_c[0], _c[1], bounds_xy),
            }
            if full:
                row["material"] = _vol.material
                row["damage"] = int(_vol.damage)
                if _vol.nav_tags:
                    row["nav_tags"] = _vol.nav_tags
                if _vol.points_xy:
                    row["points_xy"] = [[_r2(p[0]), _r2(p[1])] for p in _vol.points_xy]
            return row

        candidates.append(("block_volume", vol.volume_id, id_keys, (zk, "block_volume"), blob, _build_vol))

    # 5. Overlay Routes
    for rt in getattr(ov, "routes", ()) or ():
        cx = sum(p[0] for p in rt.points) / max(1, len(rt.points))
        cy = sum(p[1] for p in rt.points) / max(1, len(rt.points))
        id_keys = {rt.route_id.lower(), f"route:{rt.route_id.lower()}"}
        blob = f"{rt.route_id} route {rt.overlay_material}"

        def _build_rt(full: bool, _rt: Any = rt, _cx: float = cx, _cy: float = cy) -> dict[str, Any]:
            row: dict[str, Any] = {
                "kind": "route",
                "item_id": _rt.route_id,
                "width_hu": _r2(_rt.width_hu),
                "waypoint_count": len(_rt.points),
                "sector": world_xy_to_minimap_sector(_cx, _cy, bounds_xy),
            }
            if _rt.overlay_material:
                row["overlay_material"] = _rt.overlay_material
            if full:
                row["points_xy"] = [[_r2(p[0]), _r2(p[1])] for p in _rt.points]
                row["add_decal"] = bool(_rt.add_decal)
                row["paint_blend_alpha"] = bool(_rt.paint_blend_alpha)
            return row

        candidates.append(("route", rt.route_id, id_keys, ("route",), blob, _build_rt))

    # 6. Overlay Structures
    for st in extract_vmf_structures(ov):
        id_keys = {st.structure_id.lower(), f"structure:{st.structure_id.lower()}"}
        blob = f"{st.structure_id} structure {st.kind}"

        def _build_st(full: bool, _st: Any = st) -> dict[str, Any]:
            row: dict[str, Any] = {
                "kind": "structure",
                "item_id": _st.structure_id,
                "structure_kind": str(_st.kind),
                "origin_hu": _r3(_st.origin),
                "yaw_deg": round(float(_st.yaw_degrees) % 360.0, 2),
                "size_hu": [_r2(_st.length_hu), _r2(_st.width_hu), _r2(_st.height_hu)],
                "sector": world_xy_to_minimap_sector(_st.origin[0], _st.origin[1], bounds_xy),
            }
            if full:
                if getattr(_st, "material", None):
                    row["material"] = str(_st.material)
                if getattr(_st, "faction", None):
                    row["faction"] = str(_st.faction)
            return row

        candidates.append(("structure", st.structure_id, id_keys, (str(st.kind), "func_detail"), blob, _build_st))

    # 7. Opt-in Base VMF Solids (when kind=base_solid or explicit solid_<id> requested)
    if include_base_solids:
        for snap in getattr(vmf_backend.base_data, "base_solids", ()) or ():
            sid_str = f"solid_{snap.solid_id}"
            id_keys = {sid_str, f"base_solid:{snap.solid_id}", f"base_solid:{sid_str}", str(snap.solid_id)}
            blob = f"{sid_str} base_solid {snap.owner_classname} {snap.primary_material}"

            def _build_bs(full: bool, _snap: Any = snap, _sid: str = sid_str) -> dict[str, Any]:
                c = _snap.center_hu
                row: dict[str, Any] = {
                    "kind": "base_solid",
                    "item_id": _sid,
                    "solid_id": int(_snap.solid_id),
                    "classname": _snap.owner_classname,
                    "origin_hu": _r3(c),
                    "bounds_min_hu": _r3(_snap.bounds_min),
                    "bounds_max_hu": _r3(_snap.bounds_max),
                    "face_count": len(_snap.faces),
                    "primary_material": _snap.primary_material,
                    "has_displacement": bool(_snap.has_displacement),
                    "is_skybox_hull": bool(_snap.is_skybox_hull),
                    "is_areaportal_sealer": bool(_snap.is_areaportal_sealer),
                    "sector": world_xy_to_minimap_sector(c[0], c[1], bounds_xy),
                }
                if full:
                    row["side_ids"] = [int(s) for s in _snap.side_ids]
                    if _snap.owner_entity_id is not None:
                        row["owner_entity_id"] = int(_snap.owner_entity_id)
                    if _snap.owner_properties:
                        row["keyvalues"] = dict(_snap.owner_properties)
                    if _snap.owner_connections:
                        row["connections"] = _serialize_connections(_snap.owner_connections)
                    row["faces"] = [_serialize_face(i, f) for i, f in enumerate(_snap.faces)]
                return row

            candidates.append(("base_solid", sid_str, id_keys, (snap.owner_classname, "base_solid"), blob, _build_bs))

    return candidates


def _collect_procedural_candidates(
    state: ProjectState,
    heightfield: HeightField | None,
    bounds_xy: tuple[float, float, float, float],
) -> list[tuple[str, str, set[str], tuple[str, ...], str, Any]]:
    candidates: list[tuple[str, str, set[str], tuple[str, ...], str, Any]] = []
    brushes = tuple(getattr(state, "convex_brushes", ()) or ())
    brush_ents = tuple(getattr(state, "brush_entities", ()) or ())
    be_map = {rec.brush_entity_id: rec for rec in brush_ents}
    dmap = {d.asset_id: d for d in state.mprefab_definitions}

    def _gz(x: float, y: float) -> float:
        return safe_sample_heightfield(heightfield, x, y) if heightfield is not None else 0.0

    # 1. Added point entities
    for ent in getattr(state, "added_entities", ()) or ():
        kv_dict = dict(getattr(ent, "keyvalues", ()) or ())
        tn = str(kv_dict.get("targetname") or "").strip()
        conns = tuple(getattr(ent, "connections", ()) or ())
        id_keys = {ent.entity_id.lower(), f"entity:{ent.entity_id.lower()}"}
        if tn:
            id_keys.add(f"targetname:{tn.lower()}")
        blob = f"{ent.entity_id} entity {ent.classname} {tn} {ent.model or ''}"

        def _build_ent(
            full: bool,
            _ent: Any = ent,
            _kv: dict[str, str] = kv_dict,
            _tn: str = tn,
            _conns: tuple[tuple[str, str], ...] = conns,
        ) -> dict[str, Any]:
            row: dict[str, Any] = {
                "kind": "entity",
                "item_id": _ent.entity_id,
                "classname": _ent.classname,
                "origin_hu": _r3(_ent.origin),
                "angles": _r3(_ent.angles),
                "kv_count": len(_kv),
                "io_count": len(_conns),
                "sector": world_xy_to_minimap_sector(_ent.origin[0], _ent.origin[1], bounds_xy),
            }
            if _tn:
                row["targetname"] = _tn
            if _ent.model:
                row["model"] = _ent.model
            if full:
                row["keyvalues"] = dict(_kv)
                row["connections"] = _serialize_connections(_conns)
            return row

        candidates.append(("entity", ent.entity_id, id_keys, (ent.classname,), blob, _build_ent))

    # 2. ConvexBrushes & BrushEntities
    candidates.extend(_collect_convex_brush_candidates(brushes, be_map, bounds_xy))
    candidates.extend(_collect_brush_entity_candidates(brush_ents, brushes, bounds_xy))

    # 3. Manual Props
    for prop in state.manual_props:
        pz = _gz(prop.x, prop.y) + float(prop.z_offset_hu)
        sc = round(float(getattr(prop, "scale", 1.0)), 2)
        id_keys = {prop.prop_id.lower(), f"prop:{prop.prop_id.lower()}"}
        blob = f"{prop.prop_id} prop prop_static {prop.kind_id} {prop.model_path}"

        def _build_prop(full: bool, _p: Any = prop, _z: float = pz, _sc: float = sc) -> dict[str, Any]:
            row: dict[str, Any] = {
                "kind": "prop",
                "item_id": _p.prop_id,
                "classname": "prop_static",
                "kind_id": _p.kind_id,
                "model": _p.model_path,
                "origin_hu": _r3((_p.x, _p.y, _z)),
                "yaw_deg": round(float(_p.yaw_degrees) % 360.0, 2),
                "scale": _sc,
                "sector": world_xy_to_minimap_sector(_p.x, _p.y, bounds_xy),
            }
            if full:
                row["z_offset_hu"] = _r2(_p.z_offset_hu)
                row["skin"] = int(getattr(_p, "skin", 0))
            return row

        candidates.append(("prop", prop.prop_id, id_keys, ("prop_static", prop.kind_id), blob, _build_prop))

    # 4. Mprefabs
    for mp in state.mprefab_instances:
        pz = _gz(mp.x, mp.y) + float(mp.z_offset_hu)
        defn = dmap.get(mp.asset_id)
        sc = round(float(getattr(mp, "scale", 1.0)), 2)
        id_keys = {mp.instance_id.lower(), f"mprefab:{mp.instance_id.lower()}"}
        blob = f"{mp.instance_id} mprefab {mp.asset_id}"

        def _build_mp(full: bool, _mp: Any = mp, _z: float = pz, _d: Any = defn, _sc: float = sc) -> dict[str, Any]:
            row: dict[str, Any] = {
                "kind": "mprefab",
                "item_id": _mp.instance_id,
                "asset_id": _mp.asset_id,
                "origin_hu": _r3((_mp.x, _mp.y, _z)),
                "yaw_deg": round(float(_mp.yaw_degrees) % 360.0, 2),
                "scale": _sc,
                "solid": bool(_mp.solid),
                "sector": world_xy_to_minimap_sector(_mp.x, _mp.y, bounds_xy),
            }
            if full:
                row["z_offset_hu"] = _r2(_mp.z_offset_hu)
                row["skin"] = int(getattr(_mp, "skin", 0))
                if _d is not None:
                    row["bundle_path"] = str(_d.bundle_path)
                    row["model_path"] = str(_d.model_path)
                    row["bounds_min_hu"] = _r3(_d.bounds_min_hu)
                    row["bounds_max_hu"] = _r3(_d.bounds_max_hu)
                    row["vis_blocker_count"] = len(_d.vis_blockers)
            return row

        candidates.append(("mprefab", mp.instance_id, id_keys, (mp.asset_id, "mprefab"), blob, _build_mp))

    # 5. Structures
    for st in state.structures:
        pz = _gz(st.x, st.y) + float(st.z_offset_hu)
        id_keys = {st.structure_id.lower(), f"structure:{st.structure_id.lower()}"}
        blob = f"{st.structure_id} structure {st.kind.value}"

        def _build_st(full: bool, _st: Any = st, _z: float = pz) -> dict[str, Any]:
            row: dict[str, Any] = {
                "kind": "structure",
                "item_id": _st.structure_id,
                "structure_kind": _st.kind.value,
                "origin_hu": _r3((_st.x, _st.y, _z)),
                "yaw_deg": round(float(_st.yaw_degrees) % 360.0, 2),
                "size_hu": [_r2(_st.length_hu), _r2(_st.width_hu), _r2(_st.height_hu)],
                "sector": world_xy_to_minimap_sector(_st.x, _st.y, bounds_xy),
            }
            if full:
                row["z_offset_hu"] = _r2(_st.z_offset_hu)
                if getattr(_st, "faction", None) is not None:
                    row["faction"] = str(_st.faction.value if hasattr(_st.faction, "value") else _st.faction)
            return row

        candidates.append(("structure", st.structure_id, id_keys, (st.kind.value, "func_detail"), blob, _build_st))

    # 6. Map Zones
    for mz in state.map_zones:
        pts = [(float(p.x), float(p.y)) for p in mz.points]
        cx = sum(p[0] for p in pts) / max(1, len(pts))
        cy = sum(p[1] for p in pts) / max(1, len(pts))
        cz = _gz(cx, cy)
        id_keys = {mz.zone_id.lower(), f"map_zone:{mz.zone_id.lower()}"}
        blob = f"{mz.zone_id} map_zone {mz.kind.value} {mz.team} {mz.label} {mz.nav_tags}"

        def _build_mz(full: bool, _mz: Any = mz, _pts: list[tuple[float, float]] = pts, _c: tuple[float, float, float] = (cx, cy, cz)) -> dict[str, Any]:
            row: dict[str, Any] = {
                "kind": "map_zone",
                "item_id": _mz.zone_id,
                "zone_kind": _mz.kind.value,
                "team": _mz.team,
                "label": _mz.label,
                "origin_hu": _r3(_c),
                "sector": world_xy_to_minimap_sector(_c[0], _c[1], bounds_xy),
            }
            if full:
                row["z_min_hu"] = _r2(_mz.z_min_hu) if _mz.z_min_hu is not None else None
                row["z_max_hu"] = _r2(_mz.z_max_hu) if _mz.z_max_hu is not None else None
                row["damage"] = int(getattr(_mz, "damage", 0))
                if _mz.nav_tags:
                    row["nav_tags"] = _mz.nav_tags
                row["points_xy"] = [[_r2(p[0]), _r2(p[1])] for p in _pts]
            return row

        candidates.append(("map_zone", mz.zone_id, id_keys, (mz.kind.value, "map_zone"), blob, _build_mz))

    # 7. Bases & Resources
    for b_key, base in (("be_base", state.be_base), ("nf_base", state.nf_base)):
        if base is None:
            continue
        pz = float(base.elevation_hu) if getattr(base, "elevation_hu", None) is not None else _gz(base.x, base.y)
        id_keys = {b_key, f"base:{b_key}"}
        blob = f"{b_key} base {base.faction.value}"

        def _build_base(full: bool, _bk: str = b_key, _b: Any = base, _z: float = pz) -> dict[str, Any]:
            row: dict[str, Any] = {
                "kind": "base",
                "item_id": _bk,
                "faction": _b.faction.value,
                "origin_hu": _r3((_b.x, _b.y, _z)),
                "sector": world_xy_to_minimap_sector(_b.x, _b.y, bounds_xy),
            }
            if full:
                rad = getattr(_b, "radius_hu", None)
                prad = getattr(_b, "pad_radius_hu", None)
                row["radius_hu"] = _r2(rad) if rad is not None else None
                row["pad_radius_hu"] = _r2(prad) if prad is not None else None
            return row

        candidates.append(("base", b_key, id_keys, ("base", base.faction.value), blob, _build_base))

    for res in state.resources:
        rid = str(getattr(res, "resource_id", None) or f"res_{int(res.x)}_{int(res.y)}")
        pz = _gz(res.x, res.y)
        id_keys = {rid.lower(), f"resource:{rid.lower()}"}
        blob = f"{rid} resource emp_resource_point"

        def _build_res(full: bool, _rid: str = rid, _r: Any = res, _z: float = pz) -> dict[str, Any]:
            row: dict[str, Any] = {
                "kind": "resource",
                "item_id": _rid,
                "classname": "emp_resource_point",
                "origin_hu": _r3((_r.x, _r.y, _z)),
                "sector": world_xy_to_minimap_sector(_r.x, _r.y, bounds_xy),
            }
            if full:
                row["output"] = getattr(_r, "output", None)
            return row

        candidates.append(("resource", rid, id_keys, ("emp_resource_point", "resource"), blob, _build_res))

    return candidates


def query_scene_objects(
    *,
    vmf_backend: Any | None = None,
    project_state: ProjectState | None = None,
    heightfield: HeightField | None = None,
    ids: Sequence[str] = (),
    classnames: Sequence[str] = (),
    kinds: Sequence[str] = (),
    query: str = "",
    detail: str = "auto",
    limit: int | None = None,
    bounds_xy: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    """Return filtered, budget-aware object inspection records for ``mapire://scene/objects``."""
    is_vmf = vmf_backend is not None
    workflow = "vmf_overlay" if is_vmf else "procedural"
    eff_bounds = _resolve_bounds_xy(vmf_backend, project_state, heightfield, bounds_xy)

    norm_ids = [str(i).strip() for i in (ids or ()) if str(i).strip()]
    id_set_lower = {i.lower() for i in norm_ids}
    class_filters = frozenset(str(c).strip().lower() for c in (classnames or ()) if str(c).strip())
    kind_filters = _normalize_kinds(kinds or (), is_vmf=is_vmf)
    terms = _split_query_terms(query)

    include_base_solids = bool(
        is_vmf
        and (
            "base_solid" in kind_filters
            or any(tok.startswith("solid_") or tok.startswith("base_solid:") for tok in id_set_lower)
        )
    )

    if is_vmf:
        all_candidates = _collect_vmf_candidates(vmf_backend, eff_bounds, include_base_solids=include_base_solids)
    elif project_state is not None:
        all_candidates = _collect_procedural_candidates(project_state, heightfield, eff_bounds)
    else:
        all_candidates = []

    matched: list[tuple[str, str, set[str], Any]] = []
    matched_id_tokens: set[str] = set()
    for obj_kind, item_id, id_keys, cnames, blob, builder in all_candidates:
        if kind_filters and obj_kind not in kind_filters:
            continue
        if id_set_lower:
            hit_tokens = id_set_lower.intersection(id_keys)
            if not hit_tokens:
                continue
            matched_id_tokens.update(hit_tokens)
        if class_filters and not _matches_classname(class_filters, *cnames):
            continue
        if terms and not _matches_query_terms(terms, blob):
            continue
        matched.append((obj_kind, item_id, id_keys, builder))

    total_matches = len(matched)
    raw_detail = str(detail or "auto").strip().lower()
    if raw_detail == "full":
        eff_detail = "full"
    elif raw_detail == "compact":
        eff_detail = "compact"
    else:
        eff_detail = "full" if total_matches <= AUTO_FULL_MAX_HITS else "compact"

    eff_limit: int | None = max(1, int(limit)) if limit is not None else None
    if eff_detail == "full" and eff_limit is None and total_matches > DEFAULT_FULL_DETAIL_LIMIT:
        eff_limit = DEFAULT_FULL_DETAIL_LIMIT

    truncated = False
    sliced = matched
    if eff_limit is not None and len(sliced) > eff_limit:
        sliced = sliced[:eff_limit]
        truncated = True

    rows = [builder(eff_detail == "full") for _, _, _, builder in sliced]

    envelope: dict[str, Any] = {
        "ok": True,
        "resource": "mapire://scene/objects",
        "workflow": workflow,
        "detail": eff_detail,
        "filters": {
            "ids": norm_ids,
            "classname": sorted(class_filters),
            "kind": sorted(kind_filters),
            "q": str(query or "").strip(),
            "limit": eff_limit,
        },
        "total_matches": total_matches,
        "returned_count": len(rows),
        "truncated": truncated,
    }
    if norm_ids:
        envelope["missing_ids"] = [orig for orig in norm_ids if orig.lower() not in matched_id_tokens]

    if eff_detail == "compact":
        kept, budget_trimmed = _trim_objects_to_budget(envelope, rows, budget_bytes=COMPACT_OBJECTS_BUDGET_BYTES)
        rows = kept
        truncated = truncated or budget_trimmed
        envelope["returned_count"] = len(rows)
        envelope["truncated"] = truncated

    envelope["objects"] = rows
    return envelope


__all__ = [
    "AUTO_FULL_MAX_HITS",
    "COMPACT_OBJECTS_BUDGET_BYTES",
    "DEFAULT_FULL_DETAIL_LIMIT",
    "query_scene_objects",
]
