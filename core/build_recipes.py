"""Pure-core deterministic MCP build recipes & atomic ``expand_recipe`` orchestrator (Etappe 2D).

Serves BOTH ``mapire_apply_scene_batch`` (``op="expand_recipe"`` -> 1 atomic ``Ctrl+Z``
step in VMF-Overlay and Procedural scenes, with optional ``mirror_180=True``) AND the
upcoming 3D marking-brush backend (Schritt 3).

Recipes:
1. ``fortified_parapet_line``
2. ``bunker_emplacement``
3. ``cleared_build_yard``
4. ``armored_seeder_gate``

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Callable, Mapping

import numpy as np

from .agent_batch_bvh_sync import CandidateBackendView
from .agent_batch_catalog import BUILD_RECIPE_SPECS_BY_NAME
from .brush_auto_foundation import build_brush_auto_foundation_vmf_overlay
from .brush_entities import tie_brushes_to_entity
from .build_recipes_geom import (
    build_armored_seeder_gate_geometry,
    build_bunker_emplacement_geometry,
    build_parapet_line_geometry,
    flatten_vmf_displacements_polygon,
    is_decorative_procedural_prop,
    is_decorative_vmf_prop,
    point_in_polygon_xy,
    procedural_plateau_strokes_for_polygon,
    r2,
    resolve_yard_polygon,
    verify_empires_yard_fit,
)
from .commands import AddMprefabInstance, AddSculptStrokes, Command, CompoundCommand, RemoveManualProp
from .convex_brush import ConvexBrush, next_convex_brush_id, upsert_convex_brush
from .convex_brush_commands import ReplaceConvexBrushes, SnapTerrainToBrushes
from .empires_build_rules import EmpiresBuildContext
from .layout import Faction
from .mprefab import (
    MprefabDefinition,
    MprefabInstance,
    VmfMprefabInstance,
    extract_vmf_mprefabs,
    upsert_vmf_mprefab,
)
from .mountain_tunnel_gate import build_mountain_tunnel_blast_gate_geometry
from .project_state import ProjectState
from .scene.overlay import AddedEntity, VmfOverlayDocument
from .scene.vmf_symmetry_math import rewrite_mirrored_connections, rewrite_mirrored_link_keyvalues
from .symmetry_transform import (
    SymmetryTransformMode,
    resolve_step_symmetry_mode,
    transform_angles_3d,
    transform_brush_entity_properties,
    transform_convex_brush,
    transform_info_overlay_kvs,
    transform_point_xyz,
    transform_polygon_xy,
    transform_yaw_deg,
)

BUILD_RECIPE_BATCH_OPS: frozenset[str] = frozenset(("expand_recipe",))
BUILD_RECIPE_NAMES: tuple[str, ...] = (
    "fortified_parapet_line",
    "bunker_emplacement",
    "cleared_build_yard",
    "armored_seeder_gate",
    "mountain_tunnel_blast_gate",
)

BUILD_RECIPE_CATALOG: dict[str, dict[str, Any]] = {
    name: {
        "description": BUILD_RECIPE_SPECS_BY_NAME[name].summary,
        "params": [*BUILD_RECIPE_SPECS_BY_NAME[name].required, *BUILD_RECIPE_SPECS_BY_NAME[name].optional.keys()],
    }
    for name in BUILD_RECIPE_NAMES
}


def _parse_recipe_params(
    raw_op: Mapping[str, Any],
    idx: int,
    fail_fn: Callable[[int, str, str, str], Exception],
    *,
    mirror_axis: Any = None,
) -> tuple[str, dict[str, Any], SymmetryTransformMode]:
    recipe = str(raw_op.get("recipe") or raw_op.get("recipe_name") or "").strip().lower()
    if recipe not in BUILD_RECIPE_CATALOG:
        raise fail_fn(idx, "expand_recipe", "UNKNOWN_RECIPE", f"Unknown recipe {recipe!r}; expected one of {list(BUILD_RECIPE_NAMES)}.")
    nested = raw_op.get("params")
    params: dict[str, Any] = dict(nested) if isinstance(nested, Mapping) else {}
    for k, v in raw_op.items():
        if k not in ("op", "type", "recipe", "recipe_name", "params", "symmetry_mode", "mirror_180", "mirror", "summary"):
            params.setdefault(k, v)
    sym_step = {
        "symmetry_mode": raw_op.get("symmetry_mode", params.pop("symmetry_mode", None)),
        "mirror_180": raw_op.get("mirror_180", params.pop("mirror_180", False)),
        "mirror": raw_op.get("mirror", params.pop("mirror", False)),
    }
    try:
        sym_mode = resolve_step_symmetry_mode(sym_step, fallback_axis=mirror_axis)
    except ValueError as exc:
        raise fail_fn(idx, "expand_recipe", "INVALID_SYMMETRY_MODE", str(exc)) from exc
    return recipe, params, sym_mode


def _alloc_unique_id(prefix: str, used: set[str]) -> str:
    n = 1
    while f"{prefix}_{n:03d}" in used:
        n += 1
    out = f"{prefix}_{n:03d}"
    used.add(out)
    return out


def _mirror_recipe_batch(
    sym_mode: SymmetryTransformMode,
    brs: list[ConvexBrush],
    ties: list[tuple[str, str, Mapping[str, Any]]],
    ents: list[AddedEntity],
    mps: list[tuple[MprefabDefinition, tuple[float, float, float], float, str]],
    fids: list[str],
    *,
    used_b: set[str],
    used_e: set[str],
    used_m: set[str],
) -> tuple[
    list[ConvexBrush],
    list[tuple[str, str, dict[str, str]]],
    list[AddedEntity],
    list[tuple[MprefabDefinition, tuple[float, float, float], float, str]],
    list[str],
]:
    """Reflect a single recipe pass under ``mirror_x``/``mirror_y`` with outward normals & mirrored ``movedir``."""
    b_map: dict[str, str] = {}
    m_brs: list[ConvexBrush] = []
    for b in brs:
        nbid = next_convex_brush_id(tuple(ConvexBrush(brush_id=u, faces=b.faces) for u in used_b))
        used_b.add(nbid)
        b_map[b.brush_id] = nbid
        m_brs.append(transform_convex_brush(b, sym_mode, new_brush_id=nbid))
    rename: dict[str, str] = {}
    for _bid, _cn, props in ties:
        for k, v in dict(props).items():
            if str(k).strip().lower() == "targetname" and str(v).strip():
                rename[str(v).strip()] = f"{str(v).strip()}_sym"
    for e in ents:
        for k, v in e.keyvalues:
            if str(k).strip().lower() == "targetname" and str(v).strip():
                rename[str(v).strip()] = f"{str(v).strip()}_sym"
    m_ties: list[tuple[str, str, dict[str, str]]] = []
    for bid, cname, props in ties:
        p_t = transform_brush_entity_properties(cname, [(str(k), str(v)) for k, v in dict(props).items()], sym_mode)
        if rename:
            p_t = rewrite_mirrored_link_keyvalues(p_t, rename)
        m_ties.append((b_map.get(bid, bid), cname, dict(p_t)))
    m_ents: list[AddedEntity] = []
    for e in ents:
        neid = _alloc_unique_id("ent", used_e)
        m_orig = transform_point_xyz(e.origin, sym_mode)
        m_ang = transform_angles_3d(e.angles, sym_mode)
        kvs = e.keyvalues
        if e.classname.strip().lower() == "info_overlay":
            kvs = transform_info_overlay_kvs(kvs, e.origin, sym_mode, m_orig)
        if rename:
            kvs = rewrite_mirrored_link_keyvalues(kvs, rename)
        conns = rewrite_mirrored_connections(e.connections, rename) if (rename and e.connections) else e.connections
        m_ents.append(replace(e, entity_id=neid, origin=m_orig, angles=m_ang, keyvalues=kvs, connections=conns))
    m_mps: list[tuple[MprefabDefinition, tuple[float, float, float], float, str]] = []
    for d, orig, yaw, _mid in mps:
        nmid = _alloc_unique_id("mprefab", used_m)
        m_mps.append((d, transform_point_xyz(orig, sym_mode), transform_yaw_deg(yaw, sym_mode), nmid))
    m_fids = [b_map.get(fid, fid) for fid in fids]
    return m_brs, m_ties, m_ents, m_mps, m_fids


def expand_build_recipe_ops(
    recipe_name: str,
    params: Mapping[str, Any],
    *,
    mirror_180: bool = False,
    sample_ground_z: Callable[[float, float], float] | None = None,
    definitions_by_id: Mapping[str, MprefabDefinition] | None = None,
) -> list[dict[str, Any]]:
    """Expand a recipe into deterministic primitive op dicts (for previews, Step-3 brush & token metrics)."""
    sampler = sample_ground_z or (lambda _x, _y: 0.0)
    defs = definitions_by_id or {}
    used_b: set[str] = set()
    used_m: set[str] = set()
    used_e: set[str] = set()
    ops: list[dict[str, Any]] = []
    passes = (False, True) if mirror_180 else (False,)

    def _err(_i: int, _o: str, code: str, msg: str) -> ValueError:
        return ValueError(f"[{code}] {msg}")

    if recipe_name == "fortified_parapet_line":
        f_ids: list[str] = []
        for mp_flag in passes:
            brs, mps, fids, _ = build_parapet_line_geometry(
                params, sample_ground_z=sampler, used_brush_ids=used_b, used_mp_ids=used_m,
                definitions_by_id=defs, idx=0, fail_fn=_err, mirror_pass=mp_flag,
            )
            f_ids.extend(fids)
            for b in brs:
                ops.append({"op": "create_convex_brush", "brush_id": b.brush_id, "target_class": b.target_class, "faces": [f.to_dict() for f in b.faces]})
            for d, orig, yaw, mid in mps:
                ops.append({"op": "place_mprefab", "asset_id": d.asset_id, "origin": list(orig), "yaw_degrees": yaw, "instance_id": mid})
        if bool(params.get("auto_foundation", True)) and f_ids:
            ops.append({"op": "snap_terrain_to_brushes", "brush_ids": f_ids})
    elif recipe_name == "bunker_emplacement":
        f_ids = []
        for mp_flag in passes:
            brs, fids, _ = build_bunker_emplacement_geometry(
                params, sample_ground_z=sampler, used_brush_ids=used_b, idx=0, fail_fn=_err, mirror_pass=mp_flag
            )
            f_ids.extend(fids)
            for b in brs:
                ops.append({"op": "create_convex_brush", "brush_id": b.brush_id, "target_class": b.target_class, "faces": [f.to_dict() for f in b.faces]})
        if bool(params.get("auto_foundation", True)) and f_ids:
            ops.append({"op": "snap_terrain_to_brushes", "brush_ids": f_ids})
    elif recipe_name == "armored_seeder_gate":
        f_ids = []
        for mp_flag in passes:
            brs, ties, lights, fids, _ = build_armored_seeder_gate_geometry(
                params, sample_ground_z=sampler, used_brush_ids=used_b, used_ent_ids=used_e,
                idx=0, fail_fn=_err, mirror_pass=mp_flag,
            )
            f_ids.extend(fids)
            for b in brs:
                ops.append({"op": "create_convex_brush", "brush_id": b.brush_id, "target_class": b.target_class, "faces": [f.to_dict() for f in b.faces]})
            for bid, cname, props in ties:
                ops.append({"op": "tie_brushes_to_entity", "brush_ids": [bid], "classname": cname, "properties": props})
            for lt in lights:
                ops.append({"op": "add_entity", "classname": lt.classname, "origin": list(lt.origin), "keyvalues": dict(lt.keyvalues)})
        if bool(params.get("auto_foundation", True)) and f_ids:
            ops.append({"op": "snap_terrain_to_brushes", "brush_ids": f_ids})
    elif recipe_name == "mountain_tunnel_blast_gate":
        f_ids = []
        for mp_flag in passes:
            brs, ties, ents, fids, _ = build_mountain_tunnel_blast_gate_geometry(
                params, sample_ground_z=sampler, used_brush_ids=used_b, used_ent_ids=used_e,
                idx=0, fail_fn=_err, mirror_pass=mp_flag,
            )
            f_ids.extend(fids)
            for b in brs:
                ops.append({"op": "create_convex_brush", "brush_id": b.brush_id, "target_class": b.target_class, "faces": [f.to_dict() for f in b.faces]})
            for bid, cname, props in ties:
                ops.append({"op": "tie_brushes_to_entity", "brush_ids": [bid], "classname": cname, "properties": props})
            for ent in ents:
                ent_op: dict[str, Any] = {"op": "add_entity", "classname": ent.classname, "origin": list(ent.origin), "keyvalues": dict(ent.keyvalues)}
                if ent.connections:
                    ent_op["connections"] = [[out_name, spec] for out_name, spec in ent.connections]
                ops.append(ent_op)
        if bool(params.get("auto_foundation", True)) and f_ids:
            ops.append({"op": "snap_terrain_to_brushes", "brush_ids": f_ids})
    elif recipe_name == "cleared_build_yard":
        poly = resolve_yard_polygon(params, 0, _err)
        for mp_flag in passes:
            p = [(-x, -y) for x, y in poly] if mp_flag else poly
            ops.append({"op": "flatten_yard_polygon", "region_polygon_hu": [[r2(x), r2(y)] for x, y in p], "target_z_hu": params.get("target_z_hu", "auto"), "skirt_width_hu": float(params.get("skirt_width_hu", 384.0))})
    else:
        raise ValueError(f"Unknown recipe {recipe_name!r}")
    return ops


def apply_expand_recipe_vmf_step(
    backend: Any,
    doc: VmfOverlayDocument,
    raw_op: Mapping[str, Any],
    idx: int,
    *,
    step_ids: dict[str, str],
    definitions_by_id: Mapping[str, MprefabDefinition] | None,
    fail_fn: Callable[[int, str, str, str], Exception],
    mirror_axis: Any = None,
    surface_override: Any = None,
    rebuilt_surface_out: list[Any] | None = None,
) -> tuple[VmfOverlayDocument, dict[str, Any]]:
    """Atomically execute one ``expand_recipe`` step onto a candidate ``VmfOverlayDocument``."""
    recipe, params, sym_mode = _parse_recipe_params(raw_op, idx, fail_fn, mirror_axis=mirror_axis)
    mirror_180 = sym_mode == "point_180"
    refl_sym = sym_mode in ("mirror_x", "mirror_y")
    defs = definitions_by_id or {}
    surface = surface_override if surface_override is not None else backend.surface
    eff_backend = CandidateBackendView(backend, surface, doc) if surface_override is not None else backend

    def _sample_z(x: float, y: float) -> float:
        hit = surface.sample_ground(float(x), float(y))
        return float(hit.z) if hit is not None else 0.0

    used_b = {b.brush_id for b in doc.convex_brushes}
    used_m = {m.instance_id for m in extract_vmf_mprefabs(doc)}
    used_e = {e.entity_id for e in doc.added_entities}
    created_ids: list[str] = []
    deleted_ids: list[str] = []
    foundation_ids: list[str] = []
    details: list[dict[str, Any]] = []
    passes = (False, True) if mirror_180 else (False,)
    expanded_count = 0

    if recipe == "fortified_parapet_line":
        nxt_b = doc.convex_brushes
        for mp_flag in passes:
            brs, mps, fids, info = build_parapet_line_geometry(params, sample_ground_z=_sample_z, used_brush_ids=used_b, used_mp_ids=used_m, definitions_by_id=defs, idx=idx, fail_fn=fail_fn, mirror_pass=mp_flag)
            if refl_sym:
                mbrs, _, _, mmps, mfids = _mirror_recipe_batch(sym_mode, brs, [], [], mps, fids, used_b=used_b, used_e=used_e, used_m=used_m)
                brs, mps, fids = [*brs, *mbrs], [*mps, *mmps], [*fids, *mfids]
            for b in brs:
                nxt_b = upsert_convex_brush(nxt_b, b)
                created_ids.append(b.brush_id)
            for d, orig, yaw, mid in mps:
                inst = VmfMprefabInstance(instance_id=mid, asset_id=d.asset_id, model_path=d.model_path, origin=orig, angles=(0.0, yaw, 0.0), bounds_min_hu=d.bounds_min_hu, bounds_max_hu=d.bounds_max_hu, collision_hulls=d.collision_hulls)
                doc = upsert_vmf_mprefab(doc, inst)
                created_ids.append(mid)
            foundation_ids.extend(fids)
            details.append(info)
            expanded_count += len(brs) + len(mps)
        doc = doc.with_convex_brushes(nxt_b)

    elif recipe == "bunker_emplacement":
        nxt_b = doc.convex_brushes
        for mp_flag in passes:
            brs, fids, info = build_bunker_emplacement_geometry(params, sample_ground_z=_sample_z, used_brush_ids=used_b, idx=idx, fail_fn=fail_fn, mirror_pass=mp_flag)
            if refl_sym:
                mbrs, _, _, _, mfids = _mirror_recipe_batch(sym_mode, brs, [], [], [], fids, used_b=used_b, used_e=used_e, used_m=used_m)
                brs, fids = [*brs, *mbrs], [*fids, *mfids]
            for b in brs:
                nxt_b = upsert_convex_brush(nxt_b, b)
                created_ids.append(b.brush_id)
            foundation_ids.extend(fids)
            details.append(info)
            expanded_count += len(brs) + 6
        doc = doc.with_convex_brushes(nxt_b)

    elif recipe == "armored_seeder_gate":
        nxt_b, nxt_be = doc.convex_brushes, doc.brush_entities
        for mp_flag in passes:
            brs, ties, lights, fids, info = build_armored_seeder_gate_geometry(params, sample_ground_z=_sample_z, used_brush_ids=used_b, used_ent_ids=used_e, idx=idx, fail_fn=fail_fn, mirror_pass=mp_flag)
            if refl_sym:
                mbrs, mties, mlights, _, mfids = _mirror_recipe_batch(sym_mode, brs, ties, lights, [], fids, used_b=used_b, used_e=used_e, used_m=used_m)
                brs, ties, lights, fids = [*brs, *mbrs], [*ties, *mties], [*lights, *mlights], [*fids, *mfids]
            for b in brs:
                nxt_b = upsert_convex_brush(nxt_b, b)
                created_ids.append(b.brush_id)
            door_eids: list[str] = []
            for bid, cname, props in ties:
                nxt_b, nxt_be, rec = tie_brushes_to_entity(nxt_b, nxt_be, (bid,), classname=cname, properties=props, explicit_classname=True)
                door_eids.append(rec.brush_entity_id)
                created_ids.append(rec.brush_entity_id)
            for lt in lights:
                doc = doc.with_added_entity(lt)
                created_ids.append(lt.entity_id)
            info["door_entity_ids"] = door_eids
            foundation_ids.extend(fids)
            details.append(info)
            expanded_count += len(brs) + len(ties) + len(lights)
        doc = doc.with_brushes_and_entities(nxt_b, nxt_be)

    elif recipe == "mountain_tunnel_blast_gate":
        nxt_b, nxt_be = doc.convex_brushes, doc.brush_entities
        for mp_flag in passes:
            brs, ties, ents, fids, info = build_mountain_tunnel_blast_gate_geometry(params, sample_ground_z=_sample_z, used_brush_ids=used_b, used_ent_ids=used_e, idx=idx, fail_fn=fail_fn, mirror_pass=mp_flag)
            if refl_sym:
                mbrs, mties, ments, _, mfids = _mirror_recipe_batch(sym_mode, brs, ties, ents, [], fids, used_b=used_b, used_e=used_e, used_m=used_m)
                brs, ties, ents, fids = [*brs, *mbrs], [*ties, *mties], [*ents, *ments], [*fids, *mfids]
            for b in brs:
                nxt_b = upsert_convex_brush(nxt_b, b)
                created_ids.append(b.brush_id)
            door_eids = []
            for bid, cname, props in ties:
                nxt_b, nxt_be, rec = tie_brushes_to_entity(nxt_b, nxt_be, (bid,), classname=cname, properties=props, explicit_classname=True)
                door_eids.append(rec.brush_entity_id)
                created_ids.append(rec.brush_entity_id)
            for ent in ents:
                doc = doc.with_added_entity(ent)
                created_ids.append(ent.entity_id)
            info["door_entity_ids"] = door_eids
            foundation_ids.extend(fids)
            details.append(info)
            expanded_count += len(brs) + len(ties) + len(ents)
        doc = doc.with_brushes_and_entities(nxt_b, nxt_be)

    elif recipe == "cleared_build_yard":
        base_poly = resolve_yard_polygon(params, idx, fail_fn)
        skirt = max(64.0, float(params.get("skirt_width_hu", 384.0)))
        verify = bool(params.get("verify_empires_yard", True))
        fac_raw = str(params.get("faction") or "NF").strip().upper()
        base_fac = Faction.BE if fac_raw in ("BE", "IMP", "IMPERIAL") else Faction.NF
        mp_ids = frozenset(m.instance_id for m in extract_vmf_mprefabs(doc))
        polys_z: list[tuple[list[tuple[float, float]], float, Faction]] = []

        yard_passes = (False, True) if sym_mode != "none" else (False,)
        for mp_flag in yard_passes:
            poly = transform_polygon_xy(base_poly, sym_mode) if mp_flag else list(base_poly)
            raw_tz = params.get("target_z_hu", "auto")
            if raw_tz is None or str(raw_tz).strip().lower() == "auto":
                zs = [_sample_z(x, y) for x, y in poly] + [_sample_z(sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly))]
                tz = round(float(np.median(zs)), 1)
            else:
                tz = float(raw_tz)
            fac = (Faction.NF if base_fac is Faction.BE else Faction.BE) if mp_flag else base_fac
            polys_z.append((poly, tz, fac))

        removed_obj_ids: set[str] = set()
        for obj in backend.objects.active_objects():
            if not is_decorative_vmf_prop(obj, mp_ids):
                continue
            if any(point_in_polygon_xy(float(obj.origin[0]), float(obj.origin[1]), poly) for poly, _, _ in polys_z):
                doc = doc.with_entity_delete(obj.hammer_id) if obj.hammer_id is not None else doc.without_added_entity(obj.object_id)
                deleted_ids.append(str(obj.object_id))
                removed_obj_ids.add(str(obj.object_id))
                expanded_count += 1

        doc, mod_verts, rebuilt_surf = flatten_vmf_displacements_polygon(eff_backend, doc, [(p, z) for p, z, _ in polys_z], skirt)
        if rebuilt_surface_out is not None and rebuilt_surf is not None:
            rebuilt_surface_out.append(rebuilt_surf)
        expanded_count += len(polys_z)
        if verify:
            kept_objs = tuple(o for o in backend.objects.active_objects() if str(o.object_id) not in removed_obj_ids)
            proxy_objs = SimpleNamespace(active_objects=lambda kind=None: kept_objs if kind is None else tuple(o for o in kept_objs if o.kind == kind))
            proxy_be = SimpleNamespace(
                surface=rebuilt_surf or surface, overlay=doc, base_data=backend.base_data, objects=proxy_objs,
                analysis_anchors=backend.analysis_anchors, inspection_volumes=backend.inspection_volumes,
            )
            ctx = EmpiresBuildContext(None, None, scene_backend=proxy_be)  # type: ignore[arg-type]
            for poly, tz, fac in polys_z:
                res_obj = next((o for o in kept_objs if o.classname.lower() == "emp_resource_point" and point_in_polygon_xy(o.origin[0], o.origin[1], poly)), None)
                rxy = (float(res_obj.origin[0]), float(res_obj.origin[1])) if res_obj is not None else None
                details.append({"target_z_hu": tz, "modified_disp_vertices": mod_verts, "empires_yard_verification": verify_empires_yard_fit(ctx, poly, fac, resource_xy=rxy)})
        else:
            details.append({"modified_disp_vertices": mod_verts, "yards": len(polys_z)})

    foundation_applied = False
    if foundation_ids and bool(params.get("auto_foundation", True)) and backend.base_data.displacement_patches:
        doc, _fres = build_brush_auto_foundation_vmf_overlay(eff_backend, doc, foundation_ids)
        foundation_applied = True
        expanded_count += 1

    if created_ids:
        step_ids[f"$step_{idx}"] = created_ids[0]
        step_ids[f"$step_{idx}.all"] = ",".join(created_ids)
    return doc, {
        "step_index": idx, "op": "expand_recipe", "recipe": recipe,
        "symmetry_mode": sym_mode, "mirror_180": mirror_180,
        "expanded_op_count": expanded_count, "created_ids": created_ids, "deleted_ids": deleted_ids,
        "foundation_applied": foundation_applied, "recipe_details": details[0] if len(details) == 1 else details,
    }


def apply_expand_recipe_procedural_step(
    cand: ProjectState,
    terrain_result: Any | None,
    raw_op: Mapping[str, Any],
    idx: int,
    *,
    terrain_dirty: bool,
    step_ids: dict[str, str],
    fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[Command, ProjectState, dict[str, Any], bool]:
    """Atomically execute one ``expand_recipe`` step onto a procedural ``ProjectState`` (1 Undo)."""
    recipe, params, sym_mode = _parse_recipe_params(raw_op, idx, fail_fn)
    mirror_180 = sym_mode == "point_180"
    refl_sym = sym_mode in ("mirror_x", "mirror_y")
    eff_tr = terrain_result
    if eff_tr is None or terrain_dirty:
        from .terrain.generator import generate_terrain

        eff_tr = generate_terrain(cand)
    hf = eff_tr.heightfield

    def _sample_z(x: float, y: float) -> float:
        return float(hf.sample_world(max(float(hf.min_x_hu) + 1e-3, min(float(hf.max_x_hu) - 1e-3, float(x))), max(float(hf.min_y_hu) + 1e-3, min(float(hf.max_y_hu) - 1e-3, float(y)))))

    defs = {d.asset_id: d for d in cand.mprefab_definitions}
    used_b, used_m, used_e = {b.brush_id for b in cand.convex_brushes}, {m.instance_id for m in cand.mprefab_instances}, {e.entity_id for e in cand.added_entities}
    cmds: list[Command] = []
    created_ids: list[str] = []
    deleted_ids: list[str] = []
    foundation_ids: list[str] = []
    details: list[dict[str, Any]] = []
    passes = (False, True) if mirror_180 else (False,)
    expanded_count, nxt_dirty = 0, bool(terrain_dirty)

    if recipe == "fortified_parapet_line":
        nxt_b = cand.convex_brushes
        for mp_flag in passes:
            brs, mps, fids, info = build_parapet_line_geometry(params, sample_ground_z=_sample_z, used_brush_ids=used_b, used_mp_ids=used_m, definitions_by_id=defs, idx=idx, fail_fn=fail_fn, mirror_pass=mp_flag)
            if refl_sym:
                mbrs, _, _, mmps, mfids = _mirror_recipe_batch(sym_mode, brs, [], [], mps, fids, used_b=used_b, used_e=used_e, used_m=used_m)
                brs, mps, fids = [*brs, *mbrs], [*mps, *mmps], [*fids, *mfids]
            for b in brs:
                nxt_b = upsert_convex_brush(nxt_b, b)
                created_ids.append(b.brush_id)
            for d, orig, yaw, mid in mps:
                c = AddMprefabInstance(MprefabInstance(instance_id=mid, asset_id=d.asset_id, x=orig[0], y=orig[1], yaw_degrees=yaw, z_offset_hu=orig[2] - _sample_z(orig[0], orig[1])))
                cand = c.apply(cand)
                cmds.append(c)
                created_ids.append(mid)
            foundation_ids.extend(fids)
            details.append(info)
            expanded_count += len(brs) + len(mps)
        c_br = ReplaceConvexBrushes(nxt_b)
        cand = c_br.apply(cand)
        cmds.append(c_br)

    elif recipe == "bunker_emplacement":
        nxt_b = cand.convex_brushes
        for mp_flag in passes:
            brs, fids, info = build_bunker_emplacement_geometry(params, sample_ground_z=_sample_z, used_brush_ids=used_b, idx=idx, fail_fn=fail_fn, mirror_pass=mp_flag)
            if refl_sym:
                mbrs, _, _, _, mfids = _mirror_recipe_batch(sym_mode, brs, [], [], [], fids, used_b=used_b, used_e=used_e, used_m=used_m)
                brs, fids = [*brs, *mbrs], [*fids, *mfids]
            for b in brs:
                nxt_b = upsert_convex_brush(nxt_b, b)
                created_ids.append(b.brush_id)
            foundation_ids.extend(fids)
            details.append(info)
            expanded_count += len(brs) + 6
        c_br = ReplaceConvexBrushes(nxt_b)
        cand = c_br.apply(cand)
        cmds.append(c_br)

    elif recipe == "armored_seeder_gate":
        nxt_b, nxt_be, nxt_added = cand.convex_brushes, cand.brush_entities, list(cand.added_entities)
        for mp_flag in passes:
            brs, ties, lights, fids, info = build_armored_seeder_gate_geometry(params, sample_ground_z=_sample_z, used_brush_ids=used_b, used_ent_ids=used_e, idx=idx, fail_fn=fail_fn, mirror_pass=mp_flag)
            if refl_sym:
                mbrs, mties, mlights, _, mfids = _mirror_recipe_batch(sym_mode, brs, ties, lights, [], fids, used_b=used_b, used_e=used_e, used_m=used_m)
                brs, ties, lights, fids = [*brs, *mbrs], [*ties, *mties], [*lights, *mlights], [*fids, *mfids]
            for b in brs:
                nxt_b = upsert_convex_brush(nxt_b, b)
                created_ids.append(b.brush_id)
            door_eids: list[str] = []
            for bid, cname, props in ties:
                nxt_b, nxt_be, rec = tie_brushes_to_entity(nxt_b, nxt_be, (bid,), classname=cname, properties=props, explicit_classname=True)
                door_eids.append(rec.brush_entity_id)
                created_ids.append(rec.brush_entity_id)
            for lt in lights:
                nxt_added.append(lt)
                created_ids.append(lt.entity_id)
            info["door_entity_ids"] = door_eids
            foundation_ids.extend(fids)
            details.append(info)
            expanded_count += len(brs) + len(ties) + len(lights)
        c_br = ReplaceConvexBrushes(nxt_b, brush_entities=nxt_be, added_entities=tuple(nxt_added))
        cand = c_br.apply(cand)
        cmds.append(c_br)

    elif recipe == "mountain_tunnel_blast_gate":
        nxt_b, nxt_be, nxt_added = cand.convex_brushes, cand.brush_entities, list(cand.added_entities)
        for mp_flag in passes:
            brs, ties, ents, fids, info = build_mountain_tunnel_blast_gate_geometry(params, sample_ground_z=_sample_z, used_brush_ids=used_b, used_ent_ids=used_e, idx=idx, fail_fn=fail_fn, mirror_pass=mp_flag)
            if refl_sym:
                mbrs, mties, ments, _, mfids = _mirror_recipe_batch(sym_mode, brs, ties, ents, [], fids, used_b=used_b, used_e=used_e, used_m=used_m)
                brs, ties, ents, fids = [*brs, *mbrs], [*ties, *mties], [*ents, *ments], [*fids, *mfids]
            for b in brs:
                nxt_b = upsert_convex_brush(nxt_b, b)
                created_ids.append(b.brush_id)
            door_eids = []
            for bid, cname, props in ties:
                nxt_b, nxt_be, rec = tie_brushes_to_entity(nxt_b, nxt_be, (bid,), classname=cname, properties=props, explicit_classname=True)
                door_eids.append(rec.brush_entity_id)
                created_ids.append(rec.brush_entity_id)
            for ent in ents:
                nxt_added.append(ent)
                created_ids.append(ent.entity_id)
            info["door_entity_ids"] = door_eids
            foundation_ids.extend(fids)
            details.append(info)
            expanded_count += len(brs) + len(ties) + len(ents)
        c_br = ReplaceConvexBrushes(nxt_b, brush_entities=nxt_be, added_entities=tuple(nxt_added))
        cand = c_br.apply(cand)
        cmds.append(c_br)

    elif recipe == "cleared_build_yard":
        base_poly = resolve_yard_polygon(params, idx, fail_fn)
        skirt = max(64.0, float(params.get("skirt_width_hu", 384.0)))
        verify = bool(params.get("verify_empires_yard", True))
        fac_raw = str(params.get("faction") or "NF").strip().upper()
        base_fac = Faction.BE if fac_raw in ("BE", "IMP", "IMPERIAL") else Faction.NF
        polys_z: list[tuple[list[tuple[float, float]], float, Faction]] = []
        all_strokes = []

        yard_passes = (False, True) if sym_mode != "none" else (False,)
        for mp_flag in yard_passes:
            poly = transform_polygon_xy(base_poly, sym_mode) if mp_flag else list(base_poly)
            raw_tz = params.get("target_z_hu", "auto")
            if raw_tz is None or str(raw_tz).strip().lower() == "auto":
                zs = [_sample_z(x, y) for x, y in poly] + [_sample_z(sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly))]
                tz = round(float(np.median(zs)), 1)
            else:
                tz = float(raw_tz)
            fac = (Faction.NF if base_fac is Faction.BE else Faction.BE) if mp_flag else base_fac
            polys_z.append((poly, tz, fac))
            all_strokes.extend(procedural_plateau_strokes_for_polygon(poly, tz, skirt))

        for prop in tuple(cand.manual_props):
            if is_decorative_procedural_prop(prop) and any(point_in_polygon_xy(prop.x, prop.y, p) for p, _, _ in polys_z):
                c_rm = RemoveManualProp(prop.prop_id)
                cand = c_rm.apply(cand)
                cmds.append(c_rm)
                deleted_ids.append(prop.prop_id)
                expanded_count += 1

        if all_strokes:
            c_sc = AddSculptStrokes(tuple(all_strokes))
            cand = c_sc.apply(cand)
            cmds.append(c_sc)
            nxt_dirty = True
            expanded_count += len(all_strokes)

        if verify:
            from .terrain.generator import generate_terrain

            post_tr = generate_terrain(cand)
            ctx = EmpiresBuildContext(cand, post_tr.heightfield, water_level_hu=post_tr.water_level_hu)
            for poly, tz, fac in polys_z:
                res_node = next((r for r in cand.resources if point_in_polygon_xy(r.x, r.y, poly)), None)
                rxy = (float(res_node.x), float(res_node.y)) if res_node is not None else None
                details.append({"target_z_hu": tz, "sculpt_strokes_added": len(all_strokes), "empires_yard_verification": verify_empires_yard_fit(ctx, poly, fac, resource_xy=rxy)})
        else:
            details.append({"sculpt_strokes_added": len(all_strokes), "yards": len(polys_z)})

    foundation_applied = False
    if foundation_ids and bool(params.get("auto_foundation", True)):
        c_fnd = SnapTerrainToBrushes(brush_ids=tuple(foundation_ids))
        cand = c_fnd.apply(cand)
        cmds.append(c_fnd)
        foundation_applied, nxt_dirty = True, True
        expanded_count += 1

    if created_ids:
        step_ids[f"$step_{idx}"] = created_ids[0]
        step_ids[f"$step_{idx}.all"] = ",".join(created_ids)
    return CompoundCommand(tuple(cmds)), cand, {
        "step_index": idx, "op": "expand_recipe", "recipe": recipe, "symmetry_mode": sym_mode, "mirror_180": mirror_180,
        "expanded_op_count": expanded_count, "created_ids": created_ids, "deleted_ids": deleted_ids,
        "foundation_applied": foundation_applied, "recipe_details": details[0] if len(details) == 1 else details,
    }, nxt_dirty


__all__ = [
    "BUILD_RECIPE_BATCH_OPS",
    "BUILD_RECIPE_CATALOG",
    "BUILD_RECIPE_NAMES",
    "apply_expand_recipe_procedural_step",
    "apply_expand_recipe_vmf_step",
    "expand_build_recipe_ops",
]
