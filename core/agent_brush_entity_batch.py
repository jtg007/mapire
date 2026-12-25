"""Pure-core ACID batch builders & context helpers for Multi-Solid Brush Entities & Base-VMF Thaw (Etappe 3C.3).

Extends ``mapire_apply_scene_batch`` and ``mapire_get_live_context`` without inflating
``core/agent_brush_batch.py`` or ``core/agent_context.py``:
- ``tie_brushes_to_entity`` (``brush_ids``, ``classname``, ``properties``, ``origin_hu``, ``connections``,
  ``target_entity_id``, ``apply_tool_material``)
- ``update_brush_entity`` (``brush_entity_id``, ``classname``, ``properties``, ``replace_properties``,
  ``origin_hu``, ``connections``, ``add_brush_ids``, ``remove_brush_ids``, ``apply_tool_material``)
- ``move_brushes_to_world`` (``brush_ids`` / ``brush_entity_id``)
- ``thaw_base_vmf_solid`` (``solid_id`` or ``ray_origin``+``ray_direction`` or ``point_hu``,
  ``allow_sealer_override``, ``tie_to_classname``)
- ``reset_thawed_solid_to_base`` (``solid_id`` or ``brush_id``)

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Callable, Mapping, Sequence

from .brush_entities import (
    BrushEntityError,
    BrushEntityRecord,
    DEFAULT_TIE_BRUSH_CLASSNAME,
    move_brushes_to_world,
    next_brush_entity_id,
    summarize_brush_entity,
    tie_brushes_to_entity,
    update_brush_entity,
)
from .convex_brush import ConvexBrush, next_convex_brush_id, upsert_convex_brush
from .project_state import ProjectState
from .scene.interfaces import SurfaceHit
from .scene.overlay import VmfOverlayDocument
from .scene.vmf_world_brush_thaw import (
    WorldBrushThawError,
    check_base_solid_thaw_protection,
    reset_thawed_solid_to_base,
    resolve_base_solid_at_point,
    resolve_base_solid_by_raycast,
    resolve_base_solid_for_side_id,
    thaw_base_vmf_solid,
)
from .symmetry_transform import (
    mirror_brush_entity_record,
    resolve_step_symmetry_mode,
    transform_convex_brush,
)

BRUSH_ENTITY_AND_THAW_BATCH_OPS: frozenset[str] = frozenset(
    (
        "tie_brushes_to_entity",
        "update_brush_entity",
        "move_brushes_to_world",
        "thaw_base_vmf_solid",
        "reset_thawed_solid_to_base",
    )
)


def _resolve_tok(raw_id: Any, step_ids: Mapping[str, str] | None) -> str:
    tok = str(raw_id or "").strip()
    if step_ids and tok.startswith("$") and tok in step_ids:
        return step_ids[tok]
    return tok


def _resolve_id_list(raw: Any, step_ids: Mapping[str, str] | None) -> list[str]:
    if raw is None:
        return []
    items = raw if isinstance(raw, (list, tuple)) else [raw]
    out: list[str] = []
    for item in items:
        resolved = _resolve_tok(item, step_ids)
        if not resolved:
            continue
        # Allow "$step_N.all" (comma-joined created brush IDs from split/hollow/opening steps).
        if "," in resolved and str(item or "").strip().endswith(".all"):
            for part in resolved.split(","):
                p = part.strip()
                if p and p not in out:
                    out.append(p)
        elif resolved not in out:
            out.append(resolved)
    return out


def _parse_opt_vec3(
    raw: Any,
    field_name: str,
    idx: int,
    op: str,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[float, float, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise fail_fn(idx, op, "INVALID_VECTOR", f"Field {field_name!r} must be a 3-element [x, y, z] list.")
    vals = (float(raw[0]), float(raw[1]), float(raw[2]))
    if not all(math.isfinite(v) for v in vals):
        raise fail_fn(idx, op, "NON_FINITE_COORD", f"Field {field_name!r} contains non-finite numbers.")
    return vals


def _apply_brush_entity_core_op(
    brushes: tuple[ConvexBrush, ...],
    brush_entities: tuple[BrushEntityRecord, ...],
    step: Mapping[str, Any],
    idx: int,
    op: str,
    *,
    mirror_axis: Any = None,
    step_ids: dict[str, str] | None,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[tuple[ConvexBrush, ...], tuple[BrushEntityRecord, ...], dict[str, Any]]:
    """Shared pure-core handler for ``tie_brushes_to_entity``, ``update_brush_entity``, ``move_brushes_to_world``."""
    try:
        if op == "tie_brushes_to_entity":
            raw_ids = step.get("brush_ids")
            if raw_ids is None:
                raw_ids = step.get("brush_id") or step.get("id")
            bids = _resolve_id_list(raw_ids, step_ids)
            if not bids:
                raise fail_fn(idx, op, "MISSING_BRUSH_IDS", "tie_brushes_to_entity requires 'brush_ids' or 'brush_id'.")
            classname = str(step.get("classname") or DEFAULT_TIE_BRUSH_CLASSNAME).strip()
            target_eid_raw = step.get("target_entity_id") or step.get("brush_entity_id")
            target_eid = _resolve_tok(target_eid_raw, step_ids) if target_eid_raw else None
            origin_hu = _parse_opt_vec3(step.get("origin_hu") or step.get("origin"), "origin_hu", idx, op, fail_fn)
            nxt_brushes, nxt_ents, rec = tie_brushes_to_entity(
                brushes,
                brush_entities,
                bids,
                classname=classname,
                properties=step.get("properties"),
                origin_hu=origin_hu,
                connections=step.get("connections"),
                target_entity_id=target_eid,
                apply_tool_material=bool(step.get("apply_tool_material", False)),
                explicit_classname=("classname" in step and step.get("classname") is not None),
            )
            sym_mode = resolve_step_symmetry_mode(step, fallback_axis=mirror_axis)
            mirrored_eid: str | None = None
            mirrored_bids: list[str] = []
            if sym_mode != "none":
                cx = float(getattr(mirror_axis, "center_x", 0.0)) if mirror_axis is not None else 0.0
                cy = float(getattr(mirror_axis, "center_y", 0.0)) if mirror_axis is not None else 0.0
                new_eid = next_brush_entity_id(nxt_ents)
                rename_map: dict[str, str] = {}
                for k, v in rec.properties:
                    if str(k).strip().lower() == "targetname" and str(v).strip():
                        rename_map[str(v).strip()] = f"{str(v).strip()}_sym"
                m_rec = mirror_brush_entity_record(
                    rec, sym_mode, new_entity_id=new_eid, center_x=cx, center_y=cy, rename_map=rename_map
                )
                by_id = {b.brush_id: b for b in nxt_brushes}
                for bid in bids:
                    src_b = by_id.get(bid)
                    if src_b is None:
                        continue
                    mb_id = next_convex_brush_id(nxt_brushes)
                    mb = transform_convex_brush(src_b, sym_mode, new_brush_id=mb_id, center_x=cx, center_y=cy)
                    nxt_brushes = upsert_convex_brush(nxt_brushes, replace(mb, brush_entity_id=new_eid, source_base_solid_id=None))
                    mirrored_bids.append(mb_id)
                nxt_ents = (*nxt_ents, m_rec)
                mirrored_eid = new_eid
            if step_ids is not None:
                step_ids[f"$step_{idx}"] = rec.brush_entity_id
            payload: dict[str, Any] = {
                "step": idx,
                "op": op,
                "brush_entity_id": rec.brush_entity_id,
                "classname": rec.classname,
                "brush_ids": list(bids),
                "symmetry_mode": sym_mode,
                "brush_entity": summarize_brush_entity(rec, nxt_brushes),
            }
            if mirrored_eid is not None:
                payload["mirrored_brush_entity_id"] = mirrored_eid
                payload["mirrored_brush_ids"] = mirrored_bids
                payload["created_ids"] = [rec.brush_entity_id, mirrored_eid, *mirrored_bids]
            return nxt_brushes, nxt_ents, payload

        if op == "update_brush_entity":
            eid = _resolve_tok(step.get("brush_entity_id") or step.get("entity_id") or step.get("id"), step_ids)
            if not eid:
                raise fail_fn(idx, op, "MISSING_ENTITY_ID", "update_brush_entity requires 'brush_entity_id'.")
            raw_origin = step.get("origin_hu") if "origin_hu" in step else step.get("origin")
            kwargs: dict[str, Any] = {
                "replace_properties": bool(step.get("replace_properties", False)),
                "apply_tool_material": bool(step.get("apply_tool_material", False)),
            }
            if step.get("classname") is not None:
                kwargs["classname"] = str(step["classname"])
            if "properties" in step and step["properties"] is not None:
                kwargs["properties"] = step["properties"]
            if "origin_hu" in step or "origin" in step:
                kwargs["origin_hu"] = (
                    None
                    if raw_origin in (None, "clear", "")
                    else _parse_opt_vec3(raw_origin, "origin_hu", idx, op, fail_fn)
                )
            if "connections" in step and step["connections"] is not None:
                kwargs["connections"] = step["connections"]
            if step.get("add_brush_ids") is not None:
                kwargs["add_brush_ids"] = _resolve_id_list(step.get("add_brush_ids"), step_ids)
            if step.get("remove_brush_ids") is not None:
                kwargs["remove_brush_ids"] = _resolve_id_list(step.get("remove_brush_ids"), step_ids)
            nxt_brushes, nxt_ents, rec = update_brush_entity(brushes, brush_entities, eid, **kwargs)
            member_ids = [b.brush_id for b in nxt_brushes if b.brush_entity_id == eid]
            return nxt_brushes, nxt_ents, {
                "step": idx,
                "op": op,
                "brush_entity_id": eid,
                "classname": rec.classname if rec is not None else "",
                "brush_ids": member_ids,
                "brush_entity": summarize_brush_entity(rec, nxt_brushes) if rec is not None else None,
            }

        if op == "move_brushes_to_world":
            raw_ids = step.get("brush_ids")
            if raw_ids is None and (step.get("brush_id") or step.get("id")):
                raw_ids = [step.get("brush_id") or step.get("id")]
            bids = _resolve_id_list(raw_ids, step_ids)
            eid_opt = _resolve_tok(step.get("brush_entity_id"), step_ids) if step.get("brush_entity_id") else None
            if not bids and not eid_opt:
                raise fail_fn(idx, op, "MISSING_BRUSH_IDS", "move_brushes_to_world requires 'brush_ids' or 'brush_entity_id'.")
            prev_eids = {e.brush_entity_id for e in brush_entities}
            nxt_brushes, nxt_ents, detached_ids = move_brushes_to_world(
                brushes, brush_entities, brush_ids=bids, brush_entity_id=eid_opt
            )
            removed_eids = sorted(prev_eids - {e.brush_entity_id for e in nxt_ents})
            return nxt_brushes, nxt_ents, {
                "step": idx,
                "op": op,
                "brush_ids": list(detached_ids),
                "removed_entity_ids": removed_eids,
            }
    except BrushEntityError as exc:
        raise fail_fn(idx, op, exc.code, exc.message) from exc
    except (ValueError, TypeError) as exc:
        raise fail_fn(idx, op, "INVALID_BRUSH_ENTITY_OP", str(exc)) from exc

    raise fail_fn(idx, op, "UNKNOWN_OP", f"Unsupported brush-entity op {op!r}")


def apply_brush_entity_or_thaw_vmf_step(
    backend: Any,
    doc: VmfOverlayDocument,
    step: Mapping[str, Any],
    idx: int,
    op: str,
    *,
    mirror_axis: Any = None,
    step_ids: dict[str, str] | None = None,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[VmfOverlayDocument, dict[str, Any]]:
    """Apply one Etappe 3C brush-entity or base-VMF thaw step onto a candidate ``VmfOverlayDocument``."""
    if op == "thaw_base_vmf_solid":
        sid: int | None = None
        if step.get("solid_id") is not None:
            try:
                sid = int(step["solid_id"])
            except (TypeError, ValueError) as exc:
                raise fail_fn(idx, op, "INVALID_SOLID_ID", f"Invalid solid_id: {step.get('solid_id')!r}") from exc
        elif step.get("ray_origin") is not None and step.get("ray_direction") is not None:
            ro = _parse_opt_vec3(step["ray_origin"], "ray_origin", idx, op, fail_fn)
            rd = _parse_opt_vec3(step["ray_direction"], "ray_direction", idx, op, fail_fn)
            assert ro is not None and rd is not None
            hit_pair = resolve_base_solid_by_raycast(backend, ro, rd, max_dist=float(step.get("max_dist_hu", 16384.0)))
            if hit_pair is None:
                raise fail_fn(idx, op, "BASE_SOLID_NOT_FOUND", "Raycast did not hit an un-thawed base VMF solid.")
            sid = hit_pair[0].solid_id
        elif step.get("point_hu") is not None or step.get("origin_hu") is not None:
            pt = _parse_opt_vec3(step.get("point_hu") or step.get("origin_hu"), "point_hu", idx, op, fail_fn)
            assert pt is not None
            snap = resolve_base_solid_at_point(backend, pt, tolerance_hu=float(step.get("tolerance_hu", 8.0)))
            if snap is None:
                raise fail_fn(idx, op, "BASE_SOLID_NOT_FOUND", f"No un-thawed base VMF solid found near {list(pt)}.")
            sid = snap.solid_id
        else:
            raise fail_fn(
                idx,
                op,
                "MISSING_TARGET",
                "thaw_base_vmf_solid requires 'solid_id', ('ray_origin' + 'ray_direction'), or 'point_hu'.",
            )

        tie_cls = str(step["tie_to_classname"]).strip() if step.get("tie_to_classname") else None
        try:
            res = thaw_base_vmf_solid(
                backend,
                sid,
                allow_sealer_override=bool(step.get("allow_sealer_override", False)),
                tie_to_classname=tie_cls,
                doc_override=doc,
            )
        except WorldBrushThawError as exc:
            raise fail_fn(idx, op, exc.code, exc.message) from exc
        except BrushEntityError as exc:
            raise fail_fn(idx, op, exc.code, exc.message) from exc

        if step_ids is not None:
            step_ids[f"$step_{idx}"] = res.brush.brush_id
            if res.brush_entity_id:
                step_ids[f"$step_{idx}.entity"] = res.brush_entity_id
        return res.doc, {
            "step": idx,
            "op": op,
            "solid_id": res.solid_id,
            "brush_id": res.brush.brush_id,
            "brush_entity_id": res.brush_entity_id or None,
            "owner_classname": res.owner_classname,
            "sealer_warning_overridden": res.sealer_warning_overridden,
        }

    if op == "reset_thawed_solid_to_base":
        raw_sid = step.get("solid_id")
        sid_opt = int(raw_sid) if raw_sid is not None else None
        bid_opt = _resolve_tok(step.get("brush_id") or step.get("id"), step_ids) or None
        try:
            res = reset_thawed_solid_to_base(doc, solid_id=sid_opt, brush_id=bid_opt)
        except WorldBrushThawError as exc:
            raise fail_fn(idx, op, exc.code, exc.message) from exc
        return res.doc, {
            "step": idx,
            "op": op,
            "solid_id": res.solid_id,
            "removed_brush_ids": list(res.removed_brush_ids),
        }

    nxt_brushes, nxt_ents, payload = _apply_brush_entity_core_op(
        doc.convex_brushes, doc.brush_entities, step, idx, op, mirror_axis=mirror_axis, step_ids=step_ids, fail_fn=fail_fn
    )
    return doc.with_brushes_and_entities(nxt_brushes, nxt_ents), payload


def apply_brush_entity_procedural_step(
    state: ProjectState,
    step: Mapping[str, Any],
    idx: int,
    op: str,
    *,
    step_ids: dict[str, str] | None = None,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[ProjectState, dict[str, Any]]:
    """Apply one Etappe 3C brush-entity step onto a procedural ``ProjectState``."""
    if op in ("thaw_base_vmf_solid", "reset_thawed_solid_to_base"):
        raise fail_fn(idx, op, "VMF_MODE_REQUIRED", f"{op} is only supported when editing a loaded Source VMF scene.")
    nxt_brushes, nxt_ents, payload = _apply_brush_entity_core_op(
        state.convex_brushes, state.brush_entities, step, idx, op, step_ids=step_ids, fail_fn=fail_fn
    )
    return replace(state, convex_brushes=nxt_brushes, brush_entities=nxt_ents), payload


# ---------------------------------------------------------------------------
# Live context & Agent Scene Dossier helpers (keeps core/agent_context.py lean)
# ---------------------------------------------------------------------------


def enrich_vmf_crosshair_hit_with_base_solid(
    vmf_backend: Any,
    source_id: int | None,
    hit_payload: dict[str, Any],
) -> dict[str, Any]:
    """Attach ``base_solid_id``, ``is_areaportal_sealer``, ``is_skybox_hull``, and ``material`` when hitting a base VMF solid."""
    side_id = SurfaceHit.normalize_side_id(source_id)
    if side_id is None:
        return hit_payload
    snap = resolve_base_solid_for_side_id(vmf_backend, side_id)
    if snap is None:
        return hit_payload
    base = getattr(vmf_backend, "base_data", None)
    overlay = getattr(vmf_backend, "overlay", None)
    prot_code, _ = check_base_solid_thaw_protection(
        snap,
        base_inspection_volumes=getattr(base, "inspection_volumes", ()) if base is not None else (),
        base_solids=getattr(base, "base_solids", ()) if base is not None else (),
        overlay=overlay,
    )
    hit_payload["base_solid_id"] = int(snap.solid_id)
    hit_payload["owner_classname"] = snap.owner_classname
    hit_payload["is_areaportal_sealer"] = bool(snap.is_areaportal_sealer or prot_code == "AREAPORTAL_SEALER_PROTECTED")
    hit_payload["is_skybox_hull"] = bool(snap.is_skybox_hull or prot_code == "SKYBOX_HULL_PROTECTED")
    if not hit_payload.get("material") and snap.primary_material:
        hit_payload["material"] = snap.primary_material
    return hit_payload


def summarize_brush_entities_for_context(
    brushes: Sequence[ConvexBrush],
    brush_entities: Sequence[BrushEntityRecord],
    *,
    limit: int = 64,
) -> list[dict[str, Any]]:
    """Build compact live-context / dossier list of multi-solid brush entities."""
    return [summarize_brush_entity(rec, brushes) for rec in brush_entities[: max(0, int(limit))]]


__all__ = [
    "BRUSH_ENTITY_AND_THAW_BATCH_OPS",
    "apply_brush_entity_or_thaw_vmf_step",
    "apply_brush_entity_procedural_step",
    "enrich_vmf_crosshair_hit_with_base_solid",
    "summarize_brush_entities_for_context",
]
