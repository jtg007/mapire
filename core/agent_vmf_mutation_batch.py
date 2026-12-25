"""Pure-core VMF object-mutation ACID batch steps extracted from :mod:`core.agent_scene_batch`.

Handles ``move``/``rotate``/``transform``, ``scale_prop``/``scale_mprefab``/``scale``,
``delete``, ``set_keyvalues``/``set_kv``, ``add_entity_io``/``set_entity_io``, and
``set_atmosphere``/``set_lighting`` so :mod:`core.agent_scene_batch` stays comfortably
under the line-count ratchet with zero behavior change.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Mapping

from .mprefab import extract_vmf_mprefabs, remove_vmf_mprefab, upsert_vmf_mprefab
from .mprefab_geometry import resolve_mprefab_world_vis_blockers
from .mprefab_scaling import validate_mprefab_scale
from .placement_snap import (
    PlacementSnapError,
    parse_placement_snap_options,
    snap_vmf_placement,
)
from .scene.interfaces import SceneObject
from .scene.overlay import EntityIoOverride, VmfOverlayDocument
from .scene.vmf_atmosphere import (
    DEFAULT_SAFE_FARZ_HU,
    VmfWorldOverrides,
    compute_safe_farz_hu,
)
from .scene.vmf_audit import is_foliage_model_path
from .scene.vmf_backend_ops import build_move_object_overlay, build_set_object_kv_overlay
from .scene.vmf_batch_ops import build_scale_object_overlay
from .scene.vmf_io_graph import EntityOutputEntry, validate_io_field_value
from .scene.vmf_structures import (
    extract_vmf_structures,
    remove_vmf_instances,
    remove_vmf_structures,
    upsert_vmf_structure,
)
from .stock_prop_scaling import StockPropScaleError, validate_scalable_stock_prop

VMF_MUTATION_BATCH_OPS: frozenset[str] = frozenset(
    (
        "move",
        "rotate",
        "transform",
        "scale_prop",
        "scale_mprefab",
        "scale",
        "delete",
        "set_keyvalues",
        "set_kv",
        "add_entity_io",
        "set_entity_io",
        "set_atmosphere",
        "set_lighting",
    )
)


def _is_scale_prop_step(
    op: str,
    raw_op: Mapping[str, Any],
    backend: Any,
    doc: VmfOverlayDocument,
    step_ids: Mapping[str, str],
    *,
    resolve_ref_token: Callable[[str, Mapping[str, str]], str],
    resolve_vmf_object: Callable[[Any, VmfOverlayDocument, str], SceneObject | None],
) -> bool:
    if op == "scale_prop":
        return True
    if op != "scale":
        return False
    kind = str(raw_op.get("kind") or "").strip().lower()
    if kind in ("entity", "prop", "prop_static"):
        return True
    if kind:
        return False
    raw_ids = raw_op.get("item_ids") or raw_op.get("object_ids") or raw_op.get("ids")
    first_raw = (
        raw_ids[0]
        if isinstance(raw_ids, (list, tuple)) and raw_ids
        else (raw_op.get("item_id") or raw_op.get("object_id") or raw_op.get("prop_id") or raw_op.get("id") or "")
    )
    return resolve_vmf_object(backend, doc, resolve_ref_token(str(first_raw), step_ids)) is not None


def apply_vmf_mutation_step(
    backend: Any,
    doc: VmfOverlayDocument,
    raw_op: Mapping[str, Any],
    idx: int,
    op: str,
    *,
    base_by_hid: Mapping[int, SceneObject],
    step_ids: Mapping[str, str],
    summary: str,
    fail_fn: Callable[[int, str, str, str], Exception],
    check_safe_coord: Callable[..., None],
    check_model_and_kv_rules: Callable[..., None],
    resolve_ref_token: Callable[[str, Mapping[str, str]], str],
    vec3_fn: Callable[..., tuple[float, float, float]],
    resolve_vmf_object: Callable[[Any, VmfOverlayDocument, str], SceneObject | None],
    catalog_index: Any | None = None,
) -> tuple[VmfOverlayDocument, dict[str, Any]]:
    """Apply one VMF object-mutation ACID batch step onto candidate *doc*."""

    surface = backend.surface

    if op in ("move", "rotate", "transform"):
        rkind = str(raw_op.get("kind") or "entity").strip().lower()
        iid = resolve_ref_token(str(raw_op.get("item_id") or raw_op.get("object_id") or ""), step_ids)
        if not iid:
            raise fail_fn(idx, op, "MISSING_ITEM_ID", f"{op} requires 'item_id' or 'object_id'.")
        snap_receipt: dict[str, Any] | None = None
        if rkind == "entity":
            cur = resolve_vmf_object(backend, doc, iid)
            if cur is None or cur.locked:
                raise fail_fn(idx, op, "OBJECT_NOT_FOUND", f"Editable entity {iid!r} not found.")
            new_orig: tuple[float, float, float] | None = None
            if "origin" in raw_op or "origin_hu" in raw_op:
                new_orig = vec3_fn(raw_op.get("origin") or raw_op.get("origin_hu"), idx, op, "origin")
            elif "delta" in raw_op:
                d = vec3_fn(raw_op["delta"], idx, op, "delta")
                new_orig = (cur.origin[0] + d[0], cur.origin[1] + d[1], cur.origin[2] + d[2])
            if new_orig is not None:
                check_safe_coord(idx, op, *new_orig)
            new_ang: tuple[float, float, float] | None = None
            if "angles" in raw_op:
                new_ang = vec3_fn(raw_op["angles"], idx, op, "angles")
            elif "yaw_degrees" in raw_op:
                new_ang = (cur.angles[0], float(raw_op["yaw_degrees"]) % 360.0, cur.angles[2])
            try:
                snap_opts = parse_placement_snap_options(raw_op)
                if snap_opts.enabled:
                    snap_out = snap_vmf_placement(
                        backend, doc, classname=cur.classname,
                        origin=new_orig if new_orig is not None else cur.origin,
                        angles=new_ang if new_ang is not None else cur.angles,
                        options=snap_opts, model_path=cur.model or None, scale=float(cur.scale),
                        catalog_index=catalog_index, ignore_object_id=cur.object_id,
                    )
                    new_orig, new_ang = snap_out.origin, snap_out.angles
                    check_safe_coord(idx, op, *new_orig)
                    snap_receipt = snap_out.to_receipt_dict()
            except PlacementSnapError as exc:
                raise fail_fn(idx, op, exc.code, exc.message) from exc
            if new_orig is not None or new_ang is not None or bool(raw_op.get("ground_snap", False)):
                nxt = build_move_object_overlay(
                    doc, cur, base_by_hid, surface, origin=new_orig, angles=new_ang, ground_snap=bool(raw_op.get("ground_snap", False))
                )
                if nxt is None:
                    raise fail_fn(idx, op, "MOVE_FAILED", f"Failed to transform entity {iid!r}.")
                doc = nxt
            if "scale" in raw_op and raw_op["scale"] is not None:
                try:
                    doc = build_scale_object_overlay(doc, cur, raw_op["scale"], strict_grid=True)
                except StockPropScaleError as exc:
                    raise fail_fn(idx, op, exc.code, str(exc)) from exc
        elif rkind == "structure":
            st = next((s for s in extract_vmf_structures(doc) if s.structure_id == iid), None)
            if st is None:
                raise fail_fn(idx, op, "OBJECT_NOT_FOUND", f"Structure {iid!r} not found.")
            orig = vec3_fn(raw_op.get("origin") or raw_op.get("origin_hu"), idx, op, "origin", default=st.origin)
            check_safe_coord(idx, op, *orig)
            yaw = float(raw_op.get("yaw_degrees", st.yaw_degrees))
            doc = upsert_vmf_structure(doc, replace(st, origin=orig, yaw_degrees=yaw))
        elif rkind == "mprefab":
            mp = next((m for m in extract_vmf_mprefabs(doc) if m.instance_id == iid), None)
            if mp is None:
                raise fail_fn(idx, op, "OBJECT_NOT_FOUND", f"Mprefab {iid!r} not found.")
            orig = vec3_fn(raw_op.get("origin") or raw_op.get("origin_hu"), idx, op, "origin", default=mp.origin)
            check_safe_coord(idx, op, *orig)
            ang = vec3_fn(
                raw_op.get("angles"),
                idx,
                op,
                "angles",
                default=(mp.angles[0], float(raw_op.get("yaw_degrees", mp.angles[1])), mp.angles[2]),
            )
            if "scale" in raw_op and raw_op["scale"] is not None:
                try:
                    nscale = validate_mprefab_scale(raw_op["scale"], strict_grid=True)
                except ValueError as exc:
                    raise fail_fn(idx, op, "INVALID_MPREFAB_SCALE", str(exc)) from exc
            else:
                nscale = float(mp.scale)
            try:
                snap_opts = parse_placement_snap_options(raw_op)
                if snap_opts.enabled:
                    mp_bb = (mp.bounds_min_hu, mp.bounds_max_hu) if (mp.bounds_min_hu and mp.bounds_max_hu) else None
                    snap_out = snap_vmf_placement(
                        backend, doc, classname="mprefab", origin=orig, angles=ang, options=snap_opts,
                        model_path=mp.model_path or None, scale=nscale, mprefab_bounds=mp_bb,
                        catalog_index=catalog_index, ignore_object_id=mp.instance_id,
                    )
                    orig, ang = snap_out.origin, snap_out.angles
                    check_safe_coord(idx, op, *orig)
                    snap_receipt = snap_out.to_receipt_dict()
            except PlacementSnapError as exc:
                raise fail_fn(idx, op, exc.code, exc.message) from exc
            doc = upsert_vmf_mprefab(doc, replace(mp, origin=orig, angles=ang, scale=nscale))
        else:
            raise fail_fn(idx, op, "UNSUPPORTED_KIND", f"Transform not supported for kind={rkind!r}.")
        mv_res: dict[str, Any] = {"step_index": idx, "op": op, "ref": {"kind": rkind, "item_id": iid}}
        if snap_receipt is not None:
            mv_res["placement_snap"] = snap_receipt
        return doc, mv_res

    if _is_scale_prop_step(
        op,
        raw_op,
        backend,
        doc,
        step_ids,
        resolve_ref_token=resolve_ref_token,
        resolve_vmf_object=resolve_vmf_object,
    ):
        raw_ids = raw_op.get("item_ids") or raw_op.get("object_ids") or raw_op.get("ids")
        if raw_ids is not None:
            ids_to_scale = [resolve_ref_token(str(tok), step_ids) for tok in raw_ids]
        else:
            one_id = resolve_ref_token(
                str(raw_op.get("item_id") or raw_op.get("object_id") or raw_op.get("prop_id") or raw_op.get("id") or ""),
                step_ids,
            )
            ids_to_scale = [one_id] if one_id else []
        if not ids_to_scale:
            raise fail_fn(idx, op, "MISSING_ITEM_ID", f"{op} requires 'item_id'/'object_id' or 'item_ids'.")
        if "scale" not in raw_op or raw_op["scale"] is None:
            raise fail_fn(idx, op, "INVALID_PROP_SCALE", f"{op} requires a numeric 'scale' on the 0.05 grid.")
        scaled_ids: list[str] = []
        orig_models: dict[str, str] = {}
        q_scale = 1.0
        for eid in ids_to_scale:
            cur = resolve_vmf_object(backend, doc, eid)
            if cur is None or cur.locked or cur.origin_layer == "procedural_zone":
                raise fail_fn(idx, op, "OBJECT_NOT_FOUND", f"Editable entity {eid!r} not found.")
            try:
                q_scale = validate_scalable_stock_prop(
                    cur.classname, cur.model or "", raw_op["scale"], kv=cur.kv, require_model=True, strict_grid=True
                )
                doc = build_scale_object_overlay(doc, cur, q_scale, strict_grid=True)
            except StockPropScaleError as exc:
                raise fail_fn(idx, op, exc.code, str(exc)) from exc
            scaled_ids.append(eid)
            orig_models[eid] = str(cur.model or "")
        return doc, {
            "step_index": idx,
            "op": op,
            "scaled_ids": scaled_ids,
            "scale": q_scale,
            "original_models": orig_models,
            "ref": {"kind": "entity", "item_id": scaled_ids[0]},
        }

    if op in ("scale_mprefab", "scale"):
        raw_ids = raw_op.get("item_ids") or raw_op.get("instance_ids")
        if raw_ids is not None:
            ids_to_scale = [resolve_ref_token(str(tok), step_ids) for tok in raw_ids]
        else:
            one_id = resolve_ref_token(
                str(raw_op.get("item_id") or raw_op.get("instance_id") or raw_op.get("object_id") or ""),
                step_ids,
            )
            ids_to_scale = [one_id] if one_id else []
        if not ids_to_scale:
            raise fail_fn(idx, op, "MISSING_ITEM_ID", f"{op} requires 'item_id' or 'item_ids'.")
        if "scale" not in raw_op or raw_op["scale"] is None:
            raise fail_fn(idx, op, "INVALID_MPREFAB_SCALE", f"{op} requires a numeric 'scale' on the 0.05 grid.")
        try:
            nscale = validate_mprefab_scale(raw_op["scale"], strict_grid=True)
        except ValueError as exc:
            raise fail_fn(idx, op, "INVALID_MPREFAB_SCALE", str(exc)) from exc
        scaled_ids = []
        for mid in ids_to_scale:
            mp = next((m for m in extract_vmf_mprefabs(doc) if m.instance_id == mid), None)
            if mp is None:
                raise fail_fn(idx, op, "OBJECT_NOT_FOUND", f"Mprefab {mid!r} not found.")
            if mp.vis_blockers:
                vis_boxes = resolve_mprefab_world_vis_blockers(
                    mp.vis_blockers, mp.origin, mp.angles[1], grid_hu=16.0, scale=nscale
                )
                if len(vis_boxes) < len(mp.vis_blockers):
                    raise fail_fn(idx, op, "VIS_BLOCKER_COLLAPSED", f"Mprefab {mid!r} 16-HU VIS blocker collapsed at {nscale:.2f}x.")
            doc = upsert_vmf_mprefab(doc, replace(mp, scale=nscale))
            scaled_ids.append(mid)
        return doc, {
            "step_index": idx,
            "op": op,
            "scaled_ids": scaled_ids,
            "scale": nscale,
            "ref": {"kind": "mprefab", "item_id": scaled_ids[0]},
        }

    if op == "delete":
        rkind = str(raw_op.get("kind") or "entity").strip().lower()
        iid = resolve_ref_token(str(raw_op.get("item_id") or raw_op.get("object_id") or ""), step_ids)
        if not iid:
            raise fail_fn(idx, op, "MISSING_ITEM_ID", "delete requires 'item_id' or 'object_id'.")
        if rkind == "entity":
            cur = resolve_vmf_object(backend, doc, iid)
            if cur is None or cur.locked:
                raise fail_fn(idx, op, "OBJECT_NOT_FOUND", f"Deletable entity {iid!r} not found.")
            doc = doc.with_entity_delete(cur.hammer_id) if cur.hammer_id is not None else doc.without_added_entity(cur.object_id)
        elif rkind == "structure":
            nxt = remove_vmf_structures(doc, (iid,))
            if nxt == doc:
                raise fail_fn(idx, op, "OBJECT_NOT_FOUND", f"Structure {iid!r} not found.")
            doc = nxt
        elif rkind == "instance":
            nxt = remove_vmf_instances(doc, (iid,))
            if nxt == doc:
                raise fail_fn(idx, op, "OBJECT_NOT_FOUND", f"Instance {iid!r} not found.")
            doc = nxt
        elif rkind == "mprefab":
            nxt = remove_vmf_mprefab(doc, iid)
            if nxt == doc:
                raise fail_fn(idx, op, "OBJECT_NOT_FOUND", f"Mprefab {iid!r} not found.")
            doc = nxt
        elif rkind == "block_volume":
            nxt = doc.without_block_volumes((iid,))
            if nxt == doc:
                raise fail_fn(idx, op, "OBJECT_NOT_FOUND", f"Block volume {iid!r} not found.")
            doc = nxt
        elif rkind == "overlay_route":
            nxt = doc.without_route(iid)
            if nxt == doc:
                raise fail_fn(idx, op, "OBJECT_NOT_FOUND", f"Route {iid!r} not found.")
            doc = nxt
        elif rkind == "procedural_zone":
            nxt = doc.without_procedural_zone(iid)
            if nxt == doc:
                raise fail_fn(idx, op, "OBJECT_NOT_FOUND", f"Procedural zone {iid!r} not found.")
            doc = nxt
        else:
            raise fail_fn(idx, op, "UNSUPPORTED_KIND", f"Unknown delete kind {rkind!r}.")
        return doc, {"step_index": idx, "op": op, "deleted": {"kind": rkind, "item_id": iid}}

    if op in ("set_keyvalues", "set_kv"):
        iid = resolve_ref_token(str(raw_op.get("object_id") or raw_op.get("item_id") or ""), step_ids)
        raw_kvs = raw_op.get("keyvalues")
        if not iid or not isinstance(raw_kvs, Mapping) or not raw_kvs:
            raise fail_fn(idx, op, "INVALID_KV", "set_keyvalues requires 'object_id' and non-empty 'keyvalues' dict.")
        cur = resolve_vmf_object(backend, doc, iid)
        if cur is None or cur.locked:
            raise fail_fn(idx, op, "OBJECT_NOT_FOUND", f"Entity {iid!r} not found.")
        merged = {str(k): str(v) for k, v in (cur.kv or ())}
        patch = {str(k): str(v) for k, v in raw_kvs.items()}
        merged.update(patch)
        check_model_and_kv_rules(idx, op, classname=cur.classname, model=patch.get("model", cur.model), kvs=merged)
        for fk in ("disableselfshadowing", "ignorenormals"):
            if fk in merged and merged[fk] == "1" and is_foliage_model_path(patch.get("model", cur.model)):
                patch[fk] = "1"
        nxt = build_set_object_kv_overlay(doc, cur, patch)
        if nxt is None:
            raise fail_fn(idx, op, "KV_UPDATE_FAILED", f"Could not apply keyvalues to {iid!r}.")
        doc = nxt
        return doc, {"step_index": idx, "op": op, "object_id": iid, "updated_keys": sorted(patch.keys())}

    if op in ("add_entity_io", "set_entity_io"):
        iid = resolve_ref_token(str(raw_op.get("object_id") or raw_op.get("item_id") or raw_op.get("brush_entity_id") or ""), step_ids)
        bent = doc.brush_entity_by_id(iid)
        cur = None if bent is not None else resolve_vmf_object(backend, doc, iid)
        if bent is None and (cur is None or cur.locked):
            raise fail_fn(idx, op, "OBJECT_NOT_FOUND", f"Entity {iid!r} not found for I/O mutation.")
        try:
            output = validate_io_field_value("output", str(raw_op.get("output") or "").strip())
            target = validate_io_field_value("target", str(raw_op.get("target") or "").strip())
            input_name = validate_io_field_value("input_name", str(raw_op.get("input_name") or raw_op.get("input") or "").strip())
            params_s = validate_io_field_value("params", str(raw_op.get("params") or ""))
            entry = EntityOutputEntry(
                output=output,
                target=target,
                input_name=input_name,
                params=params_s,
                delay=float(raw_op.get("delay", 0.0)),
                times=int(raw_op.get("times", -1)),
            )
        except (TypeError, ValueError) as exc:
            raise fail_fn(idx, op, "INVALID_ENTITY_IO", str(exc)) from exc
        if bent is not None:
            doc = doc.with_brush_entity(replace(bent, connections=(*bent.connections, entry.as_pair())))
        elif cur is not None and cur.hammer_id is not None:
            used = {o.entry_id for o in doc.entity_io_overrides if o.hammer_id == cur.hammer_id and o.entry_id}
            n = 1
            while f"io_{cur.hammer_id}_{n:03d}" in used:
                n += 1
            ov_io = EntityIoOverride(
                hammer_id=cur.hammer_id,
                op="add",
                output=entry.output,
                target=entry.target,
                input_name=entry.input_name,
                params=entry.params,
                delay=entry.delay,
                times=entry.times,
                entry_id=f"io_{cur.hammer_id}_{n:03d}",
            )
            doc = doc.with_entity_io_overrides((*doc.entity_io_overrides, ov_io))
        else:
            added = next((e for e in doc.added_entities if e.entity_id == cur.object_id), None)
            if added is None:
                raise fail_fn(idx, op, "OBJECT_NOT_FOUND", f"Added entity {iid!r} missing.")
            doc = doc.with_added_entity(replace(added, connections=(*added.connections, entry.as_pair())))
        return doc, {"step_index": idx, "op": op, "object_id": iid, "connection": entry.as_pair()}

    if op in ("set_atmosphere", "set_lighting"):
        b = surface.bounds
        min_safe_farz = compute_safe_farz_hu(
            float(b.max_x - b.min_x), float(b.max_y - b.min_y), float(b.max_z - b.min_z)
        )
        cur_wo = doc.world_overrides or VmfWorldOverrides()
        updates: dict[str, Any] = {}
        for key in (
            "skyname", "sun_pitch", "sun_yaw", "sun_light", "ambient_light",
            "env_sun_enabled", "env_sun_color", "fog_color", "fog_color2",
            "fog_start", "fog_end", "fog_max_density", "farz", "sync_sky_camera_fog",
            "fog_enabled", "fog_master",
        ):
            if key in raw_op and raw_op[key] is not None:
                updates[key] = raw_op[key]
        if "farz" in updates:
            fz = int(round(float(updates["farz"])))
            if fz <= 0 or fz < DEFAULT_SAFE_FARZ_HU:
                raise fail_fn(
                    idx,
                    op,
                    "UNSAFE_FARZ",
                    f"farz={fz} violates Hard Source Engine Rule (must be >= {min_safe_farz}, never -1).",
                )
            updates["farz"] = max(fz, min_safe_farz)
        if updates.get("fog_enabled") is False:
            raise fail_fn(idx, op, "UNSAFE_FOGENABLE", "fog_enabled cannot be disabled (Hard Source Rule).")
        if updates.get("fog_master") is False:
            raise fail_fn(idx, op, "UNSAFE_FOG_MASTER", "fog_master cannot be disabled (Hard Source Rule).")
        if "fog_start" in updates or "fog_end" in updates or "fog_color" in updates:
            updates.setdefault("fog_enabled", True)
            updates.setdefault("fog_master", True)
            updates.setdefault("sync_sky_camera_fog", True)
            if cur_wo.farz is None and "farz" not in updates:
                updates["farz"] = min_safe_farz
        try:
            nxt_wo = replace(cur_wo, **updates)
        except (TypeError, ValueError) as exc:
            raise fail_fn(idx, op, "INVALID_ATMOSPHERE", str(exc)) from exc
        doc = doc.with_world_overrides(nxt_wo)
        return doc, {"step_index": idx, "op": op, "updated_fields": sorted(updates.keys()), "summary": summary}

    raise fail_fn(idx, op, "UNSUPPORTED_OP", f"Unsupported VMF mutation op {op!r}.")


__all__ = [
    "VMF_MUTATION_BATCH_OPS",
    "apply_vmf_mutation_step",
]
