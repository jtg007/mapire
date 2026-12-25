"""Pure-core ACID all-or-nothing 1-Undo procedural scene batch builder (Etappe 1.2).

Separated from :mod:`core.agent_scene_batch` so both modules stay well under 1,000 lines.
Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Callable, Mapping, Sequence

from .agent_brush_batch import CONVEX_BRUSH_BATCH_OPS, apply_convex_brush_procedural_step
from .agent_brush_entity_batch import (
    BRUSH_ENTITY_AND_THAW_BATCH_OPS,
    apply_brush_entity_procedural_step,
)
from .agent_exclusive_batch import (
    EXCLUSIVE_4A_BATCH_OPS,
    apply_exclusive_4a_procedural_step,
)
from .agent_finish_batch import (
    ATMOSPHERE_FINISH_BATCH_OPS,
    apply_atmosphere_finish_procedural_step,
)
from .agent_guardians import (
    GUARDIAN_4B_BATCH_OPS,
    apply_guardian_4b_procedural_step,
)
from .agent_source_details_batch import (
    SOURCE_DETAILS_4C_BATCH_OPS,
    apply_source_details_4c_procedural_step,
)
from .build_recipes import BUILD_RECIPE_BATCH_OPS, apply_expand_recipe_procedural_step
from .terrain_corridor_ops import TERRAIN_SCULPT_BATCH_OPS, apply_terrain_sculpt_procedural_step
from .convex_brush_commands import ReplaceConvexBrushes
from .block_zones import SOURCE_SAFE_COORD_LIMIT_HU, clamp_source_span
from .commands import (
    AddManualProp,
    AddMapZones,
    AddMprefabInstance,
    AddRoute,
    AddSculptStrokes,
    AddStructures,
    Command,
    CompoundCommand,
    MoveManualProp,
    MoveMprefabInstance,
    MoveResource,
    MoveStructure,
    RegisterMprefabDefinition,
    RemoveManualProp,
    RemoveMapZone,
    RemoveMprefabInstance,
    RemoveResource,
    RemoveRoute,
    RemoveStructure,
    ScaleManualProps,
    SetSkybox,
    UpdateManualProp,
    UpdateMprefabInstance,
)
from .layout import Faction, ManualProp, Point2D, Route, RouteType
from .map_zones import MapZone, normalize_zone_team, parse_map_zone_kind
from .mprefab import MprefabDefinition, MprefabInstance
from .mprefab_geometry import MPREFAB_SAFE_COORD_LIMIT_HU, resolve_mprefab_world_vis_blockers
from .mprefab_scaling import validate_mprefab_scale
from .placement_snap import (
    PlacementSnapError,
    parse_placement_snap_options,
    snap_procedural_placement,
)
from .stock_prop_scaling import StockPropScaleError, validate_scalable_stock_prop
from .project_state import ProjectState
from .props import PROP_KINDS
from .scene.vmf_atmosphere import DEFAULT_SAFE_FARZ_HU
from .scene.vmf_audit import is_banned_prop_model_path
from .skybox_settings import SkyboxSettings
from .structures import StructureKind, create_structure, structure_symmetric_yaw
from .symmetry import SymmetryMode, symmetric_point, symmetric_yaw
from .terrain.prefab_pocket import build_prefab_pocket_strokes, mprefab_symmetric_yaw
from .validation import ensure_valid

_VALID_PROP_KIND_IDS = frozenset(k.kind_id for k in PROP_KINDS)


def _next_id(prefix: str, existing: set[str]) -> str:
    n = 1
    while f"{prefix}_{n:03d}" in existing:
        n += 1
    eid = f"{prefix}_{n:03d}"
    existing.add(eid)
    return eid


def validate_and_build_procedural_batch(
    state: ProjectState,
    terrain_result: Any | None,
    operations: Sequence[Mapping[str, Any]],
    *,
    mprefab_loader: Callable[[str], MprefabDefinition] | None = None,
    catalog_index: Any | None = None,
    summary: str = "Agent batch",
) -> tuple[CompoundCommand, list[dict[str, Any]]]:
    """Validate and compile *operations* into ONE atomic :class:`CompoundCommand` (all-or-nothing)."""

    from .agent_scene_batch import _check_safe_coord, _fail, _resolve_ref_token, _vec3

    if not isinstance(operations, (list, tuple)) or not operations:
        raise _fail(0, "batch", "EMPTY_BATCH", "operations must be a non-empty list.")

    cand = ensure_valid(state)
    commands: list[Command] = []
    step_ids: dict[str, str] = {}
    results: list[dict[str, Any]] = []
    terrain_dirty = False

    def _apply_cmd(idx: int, op: str, cmd: Command) -> None:
        nonlocal cand
        try:
            cand = cmd.apply(cand)
        except Exception as exc:
            raise _fail(idx, op, "VALIDATION_FAILED", str(exc)) from exc
        commands.append(cmd)

    used_props = {p.prop_id for p in cand.manual_props}
    used_structs = {s.structure_id for s in cand.structures}
    used_mprefabs = {m.instance_id for m in cand.mprefab_instances}
    used_zones = {z.zone_id for z in cand.map_zones}
    used_routes = {r.route_id for r in cand.routes}

    for idx, raw_op in enumerate(operations):
        if not isinstance(raw_op, Mapping):
            raise _fail(idx, "unknown", "INVALID_OP", "Each operation must be a JSON object.")
        op = str(raw_op.get("op") or raw_op.get("type") or "").strip().lower()
        if not op:
            raise _fail(idx, "unknown", "MISSING_OP", "Operation missing 'op' field.")
        do_mirror = bool(raw_op.get("mirror", False))
        eff_sym = (
            (cand.symmetry_mode if cand.symmetry_mode is not SymmetryMode.OFF else SymmetryMode.POINT_180)
            if do_mirror
            else SymmetryMode.OFF
        )

        if op in ("place_prop", "add_prop"):
            kind_id = str(raw_op.get("kind_id") or raw_op.get("prop_kind") or "tree").strip()
            if kind_id not in _VALID_PROP_KIND_IDS:
                raise _fail(idx, op, "INVALID_PROP_KIND", f"Unknown prop kind_id {kind_id!r}; expected one of {sorted(_VALID_PROP_KIND_IDS)}.")
            x, y, _ = _vec3(raw_op.get("origin") or [raw_op.get("x"), raw_op.get("y"), 0.0], idx, op, "origin")
            _check_safe_coord(idx, op, x, y)
            model_path = str(raw_op.get("model") or raw_op.get("model_path") or "").strip() or None
            if model_path and is_banned_prop_model_path(model_path):
                raise _fail(idx, op, "BANNED_PROP_MODEL", f"Banned broken model is forbidden: {model_path!r}")
            prop_scale = 1.0
            if "scale" in raw_op and raw_op["scale"] is not None:
                try:
                    prop_scale = validate_scalable_stock_prop(
                        "prop_static",
                        model_path or "",
                        raw_op["scale"],
                        skin=int(raw_op.get("skin", 0)) if raw_op.get("skin") is not None else 2,
                        require_model=False,
                        strict_grid=True,
                    )
                except StockPropScaleError as exc:
                    raise _fail(idx, op, exc.code, str(exc)) from exc
            yaw = float(raw_op.get("yaw_degrees", 0.0)) % 360.0
            z_off = float(raw_op.get("z_offset_hu", 0.0))
            snap_receipt: dict[str, Any] | None = None
            try:
                snap_opts = parse_placement_snap_options(raw_op)
                if snap_opts.enabled:
                    snap_out = snap_procedural_placement(
                        cand, terrain_result, classname="prop_static", x=x, y=y, z_offset_hu=z_off,
                        angles=(0.0, yaw, 0.0), options=snap_opts, model_path=model_path,
                        scale=prop_scale, catalog_index=catalog_index,
                    )
                    x, y = snap_out.origin[0], snap_out.origin[1]
                    if snap_out.ground_z_hu is not None:
                        z_off = round(snap_out.origin[2] - snap_out.ground_z_hu, 2)
                    _check_safe_coord(idx, op, x, y)
                    snap_receipt = snap_out.to_receipt_dict()
            except PlacementSnapError as exc:
                raise _fail(idx, op, exc.code, exc.message) from exc
            pid = _next_id("prop", used_props)
            prop = ManualProp(
                prop_id=pid,
                kind_id=kind_id,
                x=x,
                y=y,
                yaw_degrees=yaw,
                variant=int(raw_op.get("variant", 0)),
                z_offset_hu=z_off,
                model_path=model_path,
                scale=prop_scale,
            )
            _apply_cmd(idx, op, AddManualProp(prop))
            created = [pid]
            if eff_sym is not SymmetryMode.OFF:
                mp = symmetric_point(Point2D(x, y), eff_sym)
                if mp is not None and math.hypot(mp.x - x, mp.y - y) > 16.0:
                    pid2 = _next_id("prop", used_props)
                    _apply_cmd(idx, op, AddManualProp(replace(prop, prop_id=pid2, x=mp.x, y=mp.y, yaw_degrees=symmetric_yaw(yaw, eff_sym))))
                    created.append(pid2)
            step_ids[f"$step_{idx}"] = pid
            p_res: dict[str, Any] = {
                "step_index": idx,
                "op": op,
                "created_ids": created,
                "scale": prop_scale,
                "original_model": model_path,
                "ref": {"kind": "prop", "item_id": pid},
            }
            if snap_receipt is not None:
                p_res["placement_snap"] = snap_receipt
            results.append(p_res)

        elif op in ("place_structure", "add_structure"):
            skind_s = str(raw_op.get("kind") or raw_op.get("structure_kind") or "bunker").strip().lower()
            try:
                skind = StructureKind(skind_s)
            except ValueError as exc:
                raise _fail(idx, op, "INVALID_STRUCTURE_KIND", f"Unknown structure kind {skind_s!r}") from exc
            x, y, _ = _vec3(raw_op.get("origin") or [raw_op.get("x"), raw_op.get("y"), 0.0], idx, op, "origin")
            _check_safe_coord(idx, op, x, y)
            yaw = float(raw_op.get("yaw_degrees", 0.0)) % 360.0
            fac = Faction(raw_op["faction"].upper()) if raw_op.get("faction") else None
            sid = _next_id("struct", used_structs)
            st = create_structure(
                sid,
                skind,
                x,
                y,
                yaw_degrees=yaw,
                length_hu=float(raw_op["length_hu"]) if raw_op.get("length_hu") is not None else None,
                width_hu=float(raw_op["width_hu"]) if raw_op.get("width_hu") is not None else None,
                height_hu=float(raw_op["height_hu"]) if raw_op.get("height_hu") is not None else None,
                z_offset_hu=float(raw_op.get("z_offset_hu", 0.0)),
                faction=fac,
            )
            batch_structs = [st]
            created = [sid]
            if eff_sym is not SymmetryMode.OFF:
                mp = symmetric_point(Point2D(x, y), eff_sym)
                if mp is not None and math.hypot(mp.x - x, mp.y - y) > 16.0:
                    sid2 = _next_id("struct", used_structs)
                    myaw = structure_symmetric_yaw(skind, yaw, eff_sym)
                    mfac = (Faction.NF if fac is Faction.BE else Faction.BE) if fac is not None else None
                    batch_structs.append(replace(st, structure_id=sid2, x=mp.x, y=mp.y, yaw_degrees=myaw, faction=mfac))
                    created.append(sid2)
            _apply_cmd(idx, op, AddStructures(tuple(batch_structs)))
            step_ids[f"$step_{idx}"] = sid
            results.append({"step_index": idx, "op": op, "created_ids": created, "ref": {"kind": "structure", "item_id": sid}})

        elif op in ("place_mprefab", "add_mprefab"):
            x, y, _ = _vec3(raw_op.get("origin") or [raw_op.get("x"), raw_op.get("y"), 0.0], idx, op, "origin")
            _check_safe_coord(idx, op, x, y)
            yaw = float(raw_op.get("yaw_degrees", raw_op.get("yaw", 0.0))) % 360.0
            z_off = float(raw_op.get("z_offset_hu", 0.0))
            skin = int(raw_op.get("skin", 0))
            try:
                mp_scale = validate_mprefab_scale(raw_op.get("scale", 1.0), strict_grid=True)
            except ValueError as exc:
                raise _fail(idx, op, "INVALID_MPREFAB_SCALE", str(exc)) from exc
            bundle_raw = str(raw_op.get("mprefab_path") or raw_op.get("glb_path") or raw_op.get("bundle_path") or "").strip()
            if bundle_raw and mprefab_loader is not None:
                try:
                    defn = mprefab_loader(bundle_raw)
                except Exception as exc:
                    err_code = str(getattr(exc, "code", "") or "MPREFAB_LOAD_FAILED")
                    raise _fail(idx, op, err_code, str(exc)) from exc
                _apply_cmd(idx, op, RegisterMprefabDefinition(defn))
                asset_id = defn.asset_id
            else:
                asset_id = str(raw_op.get("asset_id") or "").strip()
                defn = next((d for d in cand.mprefab_definitions if d.asset_id == asset_id), None)
                if defn is None:
                    raise _fail(idx, op, "UNKNOWN_MPREFAB_ASSET", f"Mprefab asset_id {asset_id!r} not registered.")
            mp_snap_receipt: dict[str, Any] | None = None
            try:
                mp_snap_opts = parse_placement_snap_options(raw_op)
                if mp_snap_opts.enabled:
                    mp_bb = (defn.bounds_min_hu, defn.bounds_max_hu)
                    mp_snap = snap_procedural_placement(
                        cand, terrain_result, classname="mprefab", x=x, y=y, z_offset_hu=z_off,
                        angles=(0.0, yaw, 0.0), options=mp_snap_opts, model_path=defn.model_path or None,
                        scale=mp_scale, mprefab_bounds=mp_bb, catalog_index=catalog_index,
                    )
                    x, y = mp_snap.origin[0], mp_snap.origin[1]
                    if mp_snap.ground_z_hu is not None:
                        z_off = round(mp_snap.origin[2] - mp_snap.ground_z_hu, 2)
                    _check_safe_coord(idx, op, x, y)
                    mp_snap_receipt = mp_snap.to_receipt_dict()
            except PlacementSnapError as exc:
                raise _fail(idx, op, exc.code, exc.message) from exc
            if defn.vis_blockers:
                gz = float(terrain_result.heightfield.sample_world(x, y)) + z_off if terrain_result is not None else z_off
                if abs(gz) > MPREFAB_SAFE_COORD_LIMIT_HU:
                    raise _fail(idx, op, "COORD_OUT_OF_BOUNDS", f"Mprefab Z={gz:g} exceeds ±{MPREFAB_SAFE_COORD_LIMIT_HU:g} HU.")
                vis_boxes = resolve_mprefab_world_vis_blockers(
                    defn.vis_blockers, (x, y, gz), yaw, grid_hu=16.0, scale=mp_scale
                )
                if len(vis_boxes) < len(defn.vis_blockers):
                    raise _fail(idx, op, "VIS_BLOCKER_COLLAPSED", "Mprefab 16-HU VIS blocker collapsed.")
            mid = _next_id("mprefab", used_mprefabs)
            inst = MprefabInstance(
                instance_id=mid,
                asset_id=asset_id,
                x=x,
                y=y,
                yaw_degrees=yaw,
                z_offset_hu=z_off,
                scale=mp_scale,
                skin=skin,
            )
            _apply_cmd(idx, op, AddMprefabInstance(inst))
            created = [mid]
            if eff_sym is not SymmetryMode.OFF:
                mp = symmetric_point(Point2D(x, y), eff_sym)
                if mp is not None and math.hypot(mp.x - x, mp.y - y) > 16.0:
                    mid2 = _next_id("mprefab", used_mprefabs)
                    myaw = mprefab_symmetric_yaw(yaw, eff_sym)
                    _apply_cmd(idx, op, AddMprefabInstance(replace(inst, instance_id=mid2, x=mp.x, y=mp.y, yaw_degrees=myaw)))
                    created.append(mid2)
            if raw_op.get("carve_pocket", False) and terrain_result is not None:
                strokes, _ = build_prefab_pocket_strokes(cand, terrain_result.heightfield, mid, symmetry_mode=eff_sym)
                if strokes:
                    _apply_cmd(idx, op, AddSculptStrokes(strokes, update_terrain=False))
            step_ids[f"$step_{idx}"] = mid
            mp_res: dict[str, Any] = {
                "step_index": idx,
                "op": op,
                "created_ids": created,
                "scale": mp_scale,
                "ref": {"kind": "mprefab", "item_id": mid},
            }
            if mp_snap_receipt is not None:
                mp_res["placement_snap"] = mp_snap_receipt
            results.append(mp_res)

        elif op == "carve_cliff_pocket":
            if terrain_result is None:
                raise _fail(idx, op, "NO_TERRAIN", "Cannot carve cliff pocket before terrain is generated.")
            mid = _resolve_ref_token(str(raw_op.get("instance_id") or raw_op.get("item_id") or ""), step_ids)
            if not mid:
                raise _fail(idx, op, "MISSING_INSTANCE_ID", "carve_cliff_pocket requires 'instance_id'.")
            strokes, _ = build_prefab_pocket_strokes(cand, terrain_result.heightfield, mid, symmetry_mode=eff_sym)
            if not strokes:
                raise _fail(idx, op, "POCKET_CARVE_EMPTY", f"No pocket strokes produced for mprefab {mid!r}.")
            _apply_cmd(idx, op, AddSculptStrokes(strokes, update_terrain=False))
            results.append({"step_index": idx, "op": op, "instance_id": mid, "strokes_added": len(strokes)})

        elif op in ("place_block_volume", "place_zone", "add_zone"):
            zkind = parse_map_zone_kind(str(raw_op.get("zone_kind") or raw_op.get("kind") or "clip_all"))
            if zkind is None:
                raise _fail(idx, op, "INVALID_ZONE_KIND", f"Unknown zone kind {raw_op.get('zone_kind') or raw_op.get('kind')!r}")
            raw_pts = raw_op.get("points") or raw_op.get("points_xy")
            if raw_pts:
                pts_2d = tuple(Point2D(float(p[0]), float(p[1])) for p in raw_pts)
                for pt in pts_2d:
                    _check_safe_coord(idx, op, pt.x, pt.y)
            else:
                bmin = _vec3(raw_op.get("bounds_min"), idx, op, "bounds_min")
                bmax = _vec3(raw_op.get("bounds_max"), idx, op, "bounds_max")
                _check_safe_coord(idx, op, *bmin)
                _check_safe_coord(idx, op, *bmax)
                x0, x1 = clamp_source_span(bmin[0], bmax[0], limit=SOURCE_SAFE_COORD_LIMIT_HU)
                y0, y1 = clamp_source_span(bmin[1], bmax[1], limit=SOURCE_SAFE_COORD_LIMIT_HU)
                pts_2d = (Point2D(x0, y0), Point2D(x1, y0), Point2D(x1, y1), Point2D(x0, y1))
            zid = _next_id("zone", used_zones)
            zone = MapZone(
                zone_id=zid,
                kind=zkind,
                points=pts_2d,
                team=normalize_zone_team(str(raw_op.get("team") or "ALL")),
                label=str(raw_op.get("label") or ""),
            )
            _apply_cmd(idx, op, AddMapZones((zone,)))
            step_ids[f"$step_{idx}"] = zid
            results.append({"step_index": idx, "op": op, "created_ids": [zid], "ref": {"kind": "block_volume", "item_id": zid}})

        elif op in ("place_route", "add_route"):
            raw_pts = raw_op.get("points") or ()
            if not isinstance(raw_pts, (list, tuple)) or len(raw_pts) < 2:
                raise _fail(idx, op, "INVALID_ROUTE", "Route requires at least 2 [x, y] points.")
            pts_2d = tuple(Point2D(float(p[0]), float(p[1])) for p in raw_pts)
            for pt in pts_2d:
                _check_safe_coord(idx, op, pt.x, pt.y)
            rtype_s = str(raw_op.get("route_type") or "FLANK").strip().upper()
            try:
                rtype = RouteType(rtype_s)
            except ValueError as exc:
                raise _fail(idx, op, "INVALID_ROUTE_TYPE", f"Unknown route_type {rtype_s!r}") from exc
            rid = _next_id("route", used_routes)
            rt = Route(route_id=rid, route_type=rtype, points=pts_2d, width_hu=float(raw_op.get("width_hu", 512.0)))
            _apply_cmd(idx, op, AddRoute(rt))
            step_ids[f"$step_{idx}"] = rid
            results.append({"step_index": idx, "op": op, "created_ids": [rid], "ref": {"kind": "route", "item_id": rid}})

        elif op in ("move", "rotate", "transform"):
            rkind = str(raw_op.get("kind") or "prop").strip().lower()
            iid = _resolve_ref_token(str(raw_op.get("item_id") or raw_op.get("object_id") or ""), step_ids)
            if not iid:
                raise _fail(idx, op, "MISSING_ITEM_ID", f"{op} requires 'item_id'.")
            snap_receipt: dict[str, Any] | None = None
            if rkind == "prop":
                cur = next((p for p in cand.manual_props if p.prop_id == iid), None)
                if cur is None:
                    raise _fail(idx, op, "OBJECT_NOT_FOUND", f"Prop {iid!r} not found.")
                nx, ny = (
                    (float(raw_op["origin"][0]), float(raw_op["origin"][1]))
                    if "origin" in raw_op
                    else (float(raw_op.get("x", cur.x)), float(raw_op.get("y", cur.y)))
                )
                _check_safe_coord(idx, op, nx, ny)
                nyaw = float(raw_op.get("yaw_degrees", cur.yaw_degrees)) % 360.0
                if "scale" in raw_op and raw_op["scale"] is not None:
                    try:
                        nscale = validate_scalable_stock_prop(
                            "prop_static", cur.model_path or "", raw_op["scale"], skin=2, require_model=False, strict_grid=True
                        )
                    except StockPropScaleError as exc:
                        raise _fail(idx, op, exc.code, str(exc)) from exc
                else:
                    nscale = float(cur.scale)
                nz_off = float(raw_op.get("z_offset_hu", cur.z_offset_hu))
                try:
                    snap_opts = parse_placement_snap_options(raw_op)
                    if snap_opts.enabled:
                        snap_out = snap_procedural_placement(
                            cand, terrain_result, classname="prop_static", x=nx, y=ny, z_offset_hu=nz_off,
                            angles=(0.0, nyaw, 0.0), options=snap_opts, model_path=cur.model_path,
                            scale=nscale, catalog_index=catalog_index, ignore_object_id=iid,
                        )
                        nx, ny = snap_out.origin[0], snap_out.origin[1]
                        if snap_out.ground_z_hu is not None:
                            nz_off = round(snap_out.origin[2] - snap_out.ground_z_hu, 2)
                        _check_safe_coord(idx, op, nx, ny)
                        snap_receipt = snap_out.to_receipt_dict()
                except PlacementSnapError as exc:
                    raise _fail(idx, op, exc.code, exc.message) from exc
                if abs(nyaw - cur.yaw_degrees) > 1e-4 or abs(nscale - float(cur.scale)) > 1e-6 or abs(nz_off - float(cur.z_offset_hu)) > 1e-4:
                    _apply_cmd(idx, op, UpdateManualProp(replace(cur, x=nx, y=ny, yaw_degrees=nyaw, scale=nscale, z_offset_hu=nz_off)))
                else:
                    _apply_cmd(idx, op, MoveManualProp(iid, nx, ny))
            elif rkind == "structure":
                cur = next((s for s in cand.structures if s.structure_id == iid), None)
                if cur is None:
                    raise _fail(idx, op, "OBJECT_NOT_FOUND", f"Structure {iid!r} not found.")
                nx, ny = (
                    (float(raw_op["origin"][0]), float(raw_op["origin"][1]))
                    if "origin" in raw_op
                    else (float(raw_op.get("x", cur.x)), float(raw_op.get("y", cur.y)))
                )
                _check_safe_coord(idx, op, nx, ny)
                nyaw = float(raw_op.get("yaw_degrees", cur.yaw_degrees)) % 360.0
                _apply_cmd(idx, op, MoveStructure(iid, nx, ny, yaw_degrees=nyaw))
            elif rkind == "mprefab":
                cur = next((m for m in cand.mprefab_instances if m.instance_id == iid), None)
                if cur is None:
                    raise _fail(idx, op, "OBJECT_NOT_FOUND", f"Mprefab {iid!r} not found.")
                nx, ny = (
                    (float(raw_op["origin"][0]), float(raw_op["origin"][1]))
                    if "origin" in raw_op
                    else (float(raw_op.get("x", cur.x)), float(raw_op.get("y", cur.y)))
                )
                _check_safe_coord(idx, op, nx, ny)
                nyaw = float(raw_op.get("yaw_degrees", cur.yaw_degrees)) % 360.0
                if "scale" in raw_op and raw_op["scale"] is not None:
                    try:
                        nscale = validate_mprefab_scale(raw_op["scale"], strict_grid=True)
                    except ValueError as exc:
                        raise _fail(idx, op, "INVALID_MPREFAB_SCALE", str(exc)) from exc
                else:
                    nscale = float(cur.scale)
                nz_off = float(raw_op.get("z_offset_hu", cur.z_offset_hu))
                try:
                    snap_opts = parse_placement_snap_options(raw_op)
                    if snap_opts.enabled:
                        defn = next((d for d in cand.mprefab_definitions if d.asset_id == cur.asset_id), None)
                        mp_bb = (defn.bounds_min_hu, defn.bounds_max_hu) if defn is not None else None
                        snap_out = snap_procedural_placement(
                            cand, terrain_result, classname="prop_static", x=nx, y=ny, z_offset_hu=nz_off,
                            angles=(0.0, nyaw, 0.0), options=snap_opts, scale=nscale,
                            mprefab_bounds=mp_bb, catalog_index=catalog_index, ignore_object_id=iid,
                        )
                        nx, ny = snap_out.origin[0], snap_out.origin[1]
                        if snap_out.ground_z_hu is not None:
                            nz_off = round(snap_out.origin[2] - snap_out.ground_z_hu, 2)
                        _check_safe_coord(idx, op, nx, ny)
                        snap_receipt = snap_out.to_receipt_dict()
                except PlacementSnapError as exc:
                    raise _fail(idx, op, exc.code, exc.message) from exc
                if abs(nyaw - cur.yaw_degrees) > 1e-4 or abs(nscale - float(cur.scale)) > 1e-6 or abs(nz_off - float(cur.z_offset_hu)) > 1e-4:
                    _apply_cmd(idx, op, UpdateMprefabInstance(replace(cur, x=nx, y=ny, yaw_degrees=nyaw, scale=nscale, z_offset_hu=nz_off)))
                else:
                    _apply_cmd(idx, op, MoveMprefabInstance(iid, nx, ny))
            elif rkind == "resource":
                cur = next((r for r in cand.resources if r.resource_id == iid), None)
                if cur is None:
                    raise _fail(idx, op, "OBJECT_NOT_FOUND", f"Resource {iid!r} not found.")
                nx, ny = (
                    (float(raw_op["origin"][0]), float(raw_op["origin"][1]))
                    if "origin" in raw_op
                    else (float(raw_op.get("x", cur.x)), float(raw_op.get("y", cur.y)))
                )
                _check_safe_coord(idx, op, nx, ny)
                _apply_cmd(idx, op, MoveResource(iid, nx, ny))
            else:
                raise _fail(idx, op, "UNSUPPORTED_KIND", f"Procedural transform unsupported for kind={rkind!r}.")
            mv_res: dict[str, Any] = {"step_index": idx, "op": op, "ref": {"kind": rkind, "item_id": iid}}
            if snap_receipt is not None:
                mv_res["placement_snap"] = snap_receipt
            results.append(mv_res)

        elif op == "scale_prop" or (
            op == "scale"
            and (
                str(raw_op.get("kind") or "").strip().lower() in ("prop", "prop_static", "entity")
                or (
                    not str(raw_op.get("kind") or "").strip()
                    and any(
                        p.prop_id
                        == _resolve_ref_token(
                            str(
                                (raw_op.get("item_ids") or raw_op.get("prop_ids") or raw_op.get("ids") or [None])[0]
                                if isinstance(raw_op.get("item_ids") or raw_op.get("prop_ids") or raw_op.get("ids"), (list, tuple))
                                and (raw_op.get("item_ids") or raw_op.get("prop_ids") or raw_op.get("ids"))
                                else (raw_op.get("item_id") or raw_op.get("prop_id") or raw_op.get("object_id") or raw_op.get("id") or "")
                            ),
                            step_ids,
                        )
                        for p in cand.manual_props
                    )
                )
            )
        ):
            raw_ids = raw_op.get("item_ids") or raw_op.get("prop_ids") or raw_op.get("ids")
            if raw_ids is not None:
                ids_to_scale = [_resolve_ref_token(str(tok), step_ids) for tok in raw_ids]
            else:
                one_id = _resolve_ref_token(
                    str(raw_op.get("item_id") or raw_op.get("prop_id") or raw_op.get("object_id") or raw_op.get("id") or ""),
                    step_ids,
                )
                ids_to_scale = [one_id] if one_id else []
            if not ids_to_scale:
                raise _fail(idx, op, "MISSING_ITEM_ID", f"{op} requires 'item_id'/'prop_id' or 'item_ids'.")
            if "scale" not in raw_op or raw_op["scale"] is None:
                raise _fail(idx, op, "INVALID_PROP_SCALE", f"{op} requires a numeric 'scale' on the 0.05 grid.")
            by_pid = {p.prop_id: p for p in cand.manual_props}
            orig_models: dict[str, str | None] = {}
            q_scale = 1.0
            for pid in ids_to_scale:
                cur = by_pid.get(pid)
                if cur is None:
                    raise _fail(idx, op, "OBJECT_NOT_FOUND", f"Manual prop {pid!r} not found.")
                try:
                    q_scale = validate_scalable_stock_prop(
                        "prop_static", cur.model_path or "", raw_op["scale"], skin=2, require_model=False, strict_grid=True
                    )
                except StockPropScaleError as exc:
                    raise _fail(idx, op, exc.code, str(exc)) from exc
                orig_models[pid] = cur.model_path
            _apply_cmd(idx, op, ScaleManualProps(tuple(ids_to_scale), q_scale))
            results.append(
                {
                    "step_index": idx,
                    "op": op,
                    "scaled_ids": list(ids_to_scale),
                    "scale": q_scale,
                    "original_models": orig_models,
                    "ref": {"kind": "prop", "item_id": ids_to_scale[0]},
                }
            )

        elif op in ("scale_mprefab", "scale"):
            raw_ids = raw_op.get("item_ids") or raw_op.get("instance_ids")
            if raw_ids is not None:
                ids_to_scale = [_resolve_ref_token(str(tok), step_ids) for tok in raw_ids]
            else:
                one_id = _resolve_ref_token(
                    str(raw_op.get("item_id") or raw_op.get("instance_id") or raw_op.get("object_id") or ""),
                    step_ids,
                )
                ids_to_scale = [one_id] if one_id else []
            if not ids_to_scale:
                raise _fail(idx, op, "MISSING_ITEM_ID", f"{op} requires 'item_id' or 'item_ids'.")
            if "scale" not in raw_op or raw_op["scale"] is None:
                raise _fail(idx, op, "INVALID_MPREFAB_SCALE", f"{op} requires a numeric 'scale' on the 0.05 grid.")
            try:
                nscale = validate_mprefab_scale(raw_op["scale"], strict_grid=True)
            except ValueError as exc:
                raise _fail(idx, op, "INVALID_MPREFAB_SCALE", str(exc)) from exc
            scaled_ids: list[str] = []
            dmap = {d.asset_id: d for d in cand.mprefab_definitions}
            for mid in ids_to_scale:
                cur = next((m for m in cand.mprefab_instances if m.instance_id == mid), None)
                if cur is None:
                    raise _fail(idx, op, "OBJECT_NOT_FOUND", f"Mprefab {mid!r} not found.")
                defn = dmap.get(cur.asset_id)
                if defn is not None and defn.vis_blockers:
                    gz = (
                        float(terrain_result.heightfield.sample_world(cur.x, cur.y)) + float(cur.z_offset_hu)
                        if terrain_result is not None
                        else float(cur.z_offset_hu)
                    )
                    vis_boxes = resolve_mprefab_world_vis_blockers(
                        defn.vis_blockers, (cur.x, cur.y, gz), cur.yaw_degrees, grid_hu=16.0, scale=nscale
                    )
                    if len(vis_boxes) < len(defn.vis_blockers):
                        raise _fail(idx, op, "VIS_BLOCKER_COLLAPSED", f"Mprefab {mid!r} 16-HU VIS blocker collapsed at {nscale:.2f}x.")
                _apply_cmd(idx, op, UpdateMprefabInstance(replace(cur, scale=nscale)))
                scaled_ids.append(mid)
            results.append(
                {
                    "step_index": idx,
                    "op": op,
                    "scaled_ids": scaled_ids,
                    "scale": nscale,
                    "ref": {"kind": "mprefab", "item_id": scaled_ids[0]},
                }
            )

        elif op == "delete":
            rkind = str(raw_op.get("kind") or "prop").strip().lower()
            iid = _resolve_ref_token(str(raw_op.get("item_id") or raw_op.get("object_id") or ""), step_ids)
            if not iid:
                raise _fail(idx, op, "MISSING_ITEM_ID", "delete requires 'item_id'.")
            cmd_map: dict[str, Callable[[str], Command]] = {
                "prop": RemoveManualProp,
                "structure": RemoveStructure,
                "mprefab": RemoveMprefabInstance,
                "block_volume": RemoveMapZone,
                "map_zone": RemoveMapZone,
                "route": RemoveRoute,
                "resource": RemoveResource,
            }
            factory = cmd_map.get(rkind)
            if factory is None:
                raise _fail(idx, op, "UNSUPPORTED_KIND", f"Unknown procedural delete kind {rkind!r}.")
            _apply_cmd(idx, op, factory(iid))
            results.append({"step_index": idx, "op": op, "deleted": {"kind": rkind, "item_id": iid}})

        elif op in ("set_atmosphere", "set_lighting"):
            if "farz" in raw_op and raw_op["farz"] is not None:
                fz = float(raw_op["farz"])
                if fz <= 0.0 or fz < DEFAULT_SAFE_FARZ_HU:
                    raise _fail(idx, op, "UNSAFE_FARZ", f"farz={fz:g} must be >= {DEFAULT_SAFE_FARZ_HU} (never -1).")
            base_sky = cand.skybox or SkyboxSettings(
                panorama_path="",
                panorama_sha256="",
                skyname=str(raw_op.get("skyname") or "sky_day01_05"),
            )
            sky_updates: dict[str, Any] = {}
            for src_k, dst_k in (
                ("skyname", "skyname"),
                ("sun_pitch", "sun_pitch_degrees"),
                ("sun_pitch_degrees", "sun_pitch_degrees"),
                ("sun_yaw", "sun_yaw_degrees"),
                ("sun_yaw_degrees", "sun_yaw_degrees"),
                ("sun_light", "sun_light"),
                ("ambient_light", "ambient_light"),
                ("env_sun_color", "env_sun_color"),
                ("fog_color", "fog_color"),
                ("env_sun_enabled", "env_sun_enabled"),
            ):
                if src_k in raw_op and raw_op[src_k] is not None:
                    sky_updates[dst_k] = raw_op[src_k]
            try:
                nxt_sky = replace(base_sky, **sky_updates)
            except (TypeError, ValueError) as exc:
                raise _fail(idx, op, "INVALID_ATMOSPHERE", str(exc)) from exc
            _apply_cmd(idx, op, SetSkybox(nxt_sky))
            results.append({"step_index": idx, "op": op, "updated_fields": sorted(sky_updates.keys()), "summary": summary})

        elif op in CONVEX_BRUSH_BATCH_OPS:
            nxt_state, cb_res = apply_convex_brush_procedural_step(
                cand, raw_op, idx, op, step_ids=step_ids, fail_fn=_fail
            )
            _apply_cmd(idx, op, ReplaceConvexBrushes(nxt_state.convex_brushes, nxt_state.brush_entities))
            results.append(cb_res)

        elif op in BRUSH_ENTITY_AND_THAW_BATCH_OPS:
            nxt_state, be_res = apply_brush_entity_procedural_step(
                cand, raw_op, idx, op, step_ids=step_ids, fail_fn=_fail
            )
            _apply_cmd(idx, op, ReplaceConvexBrushes(nxt_state.convex_brushes, nxt_state.brush_entities))
            results.append(be_res)

        elif op in EXCLUSIVE_4A_BATCH_OPS:
            ex_cmd, nxt_cand, ex_res, terrain_dirty = apply_exclusive_4a_procedural_step(
                cand,
                terrain_result,
                raw_op,
                idx,
                op,
                terrain_dirty=terrain_dirty,
                step_ids=step_ids,
                mprefab_loader=mprefab_loader,
                fail_fn=_fail,
            )
            cand = nxt_cand
            commands.append(ex_cmd)
            results.append(ex_res)

        elif op in GUARDIAN_4B_BATCH_OPS:
            g_cmd, nxt_cand, g_res = apply_guardian_4b_procedural_step(
                cand, raw_op, idx, op, fail_fn=_fail
            )
            cand = nxt_cand
            if g_cmd is not None:
                commands.append(g_cmd)
            results.append(g_res)

        elif op in SOURCE_DETAILS_4C_BATCH_OPS:
            sd_cmd, nxt_cand, sd_res = apply_source_details_4c_procedural_step(
                cand, raw_op, idx, op, step_ids=step_ids, mprefab_loader=mprefab_loader, fail_fn=_fail
            )
            cand = nxt_cand
            commands.append(sd_cmd)
            results.append(sd_res)

        elif op in TERRAIN_SCULPT_BATCH_OPS:
            ts_cmd, nxt_cand, ts_res, terrain_dirty = apply_terrain_sculpt_procedural_step(
                cand, terrain_result, raw_op, idx, op, terrain_dirty=terrain_dirty, fail_fn=_fail
            )
            cand = nxt_cand
            commands.append(ts_cmd)
            results.append(ts_res)

        elif op in BUILD_RECIPE_BATCH_OPS:
            rec_cmd, nxt_cand, rec_res, terrain_dirty = apply_expand_recipe_procedural_step(
                cand,
                terrain_result,
                raw_op,
                idx,
                terrain_dirty=terrain_dirty,
                step_ids=step_ids,
                fail_fn=_fail,
            )
            cand = nxt_cand
            commands.append(rec_cmd)
            results.append(rec_res)

        elif op in ATMOSPHERE_FINISH_BATCH_OPS:
            fin_cmd, nxt_cand, fin_res = apply_atmosphere_finish_procedural_step(
                cand, terrain_result, raw_op, idx, op, fail_fn=_fail
            )
            cand = nxt_cand
            commands.append(fin_cmd)
            results.append(fin_res)

        else:
            raise _fail(idx, op, "UNSUPPORTED_OP", f"Unsupported procedural batch operation {op!r}.")

    try:
        ensure_valid(cand)
    except Exception as exc:
        raise _fail(len(operations) - 1, "commit", "FINAL_STATE_INVALID", str(exc)) from exc
    return CompoundCommand(tuple(commands)), results


__all__ = ["validate_and_build_procedural_batch"]
