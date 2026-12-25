"""Pure-core ACID batch builders for Etappe 4a Mapire Exclusive Tools.

Extends ``mapire_apply_scene_batch`` for both Procedural and VMF-Overlay scenes without
inflating ``core/agent_scene_batch.py`` or ``core/agent_procedural_batch.py``:
- ``generate_outdoor_weather`` (roof-aware multi-solid ``func_precipitation`` in 1 edict)
- ``clear_outdoor_weather`` (remove Mapire-generated weather entity & solids)
- ``snap_terrain_to_brushes`` (Brush-to-Terrain Auto-Foundation with ramp poke-through guard)
- ``replace_blockout_with_model`` (place ``.mprefab``/``.glb`` at anchor + 16-HU Auto-VIS-Sealer)

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping

from .block_zones import SOURCE_SAFE_COORD_LIMIT_HU
from .blockout_vis_sealer import (
    BlockoutSealerError,
    DEFAULT_VIS_SEALER_INSET_HU,
    apply_replace_blockout_with_model_procedural,
    build_replace_blockout_with_model_vmf,
    normalize_sealer_mode,
)
from .brush_auto_foundation import (
    DEFAULT_EMBED_OFFSET_HU,
    DEFAULT_MIN_SURFACE_CLEARANCE_HU,
    DEFAULT_SEAM_ALPHA_STRENGTH,
    DEFAULT_SKIRT_WIDTH_HU,
    VALID_FOUNDATION_FALLOFFS,
    apply_brush_auto_foundation_procedural,
    build_brush_auto_foundation_vmf_overlay,
)
from .commands import Command
from .convex_brush_commands import (
    ReplaceBlockoutWithModel,
    ReplaceConvexBrushes,
    SnapTerrainToBrushes,
)
from .mprefab import MprefabDefinition
from .mprefab_scaling import validate_mprefab_scale
from .project_state import ProjectState
from .scene.overlay import VmfOverlayDocument
from .validation import ensure_valid
from .weather_volumes import (
    DEFAULT_WEATHER_CELL_SIZE_HU,
    OutdoorWeatherConfig,
    WEATHER_DEFAULT_TARGETNAME,
    clear_outdoor_weather_collections,
    generate_outdoor_weather_for_procedural,
    generate_outdoor_weather_for_vmf,
)

EXCLUSIVE_4A_BATCH_OPS: frozenset[str] = frozenset(
    (
        "generate_outdoor_weather",
        "clear_outdoor_weather",
        "snap_terrain_to_brushes",
        "replace_blockout_with_model",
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
        raw_s = str(item or "").strip()
        resolved = _resolve_tok(raw_s, step_ids)
        if not resolved:
            continue
        if "," in resolved and (raw_s.endswith(".all") or raw_s.endswith(".sealers")):
            for part in resolved.split(","):
                p = part.strip()
                if p and p not in out:
                    out.append(p)
        elif resolved not in out:
            out.append(resolved)
    return out


def _opt_finite_float(
    raw: Any,
    field: str,
    idx: int,
    op: str,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> float | None:
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise fail_fn(idx, op, "INVALID_NUMBER", f"Field {field!r} must be a finite number.") from exc
    if not math.isfinite(val):
        raise fail_fn(idx, op, "NON_FINITE_NUMBER", f"Field {field!r} must be finite.")
    return val


def _parse_opt_vec3(
    raw: Any,
    field: str,
    idx: int,
    op: str,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[float, float, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise fail_fn(idx, op, "INVALID_VECTOR", f"Field {field!r} must be a 3-element [x, y, z] list.")
    vals = (float(raw[0]), float(raw[1]), float(raw[2]))
    if not all(math.isfinite(v) for v in vals):
        raise fail_fn(idx, op, "NON_FINITE_COORD", f"Field {field!r} contains non-finite values.")
    for v in vals:
        if abs(v) > SOURCE_SAFE_COORD_LIMIT_HU:
            raise fail_fn(idx, op, "COORD_OUT_OF_BOUNDS", f"Field {field!r} exceeds ±{SOURCE_SAFE_COORD_LIMIT_HU:g} HU.")
    return vals


def _parse_weather_config(
    step: Mapping[str, Any],
    idx: int,
    op: str,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> OutdoorWeatherConfig:
    bounds_xy: tuple[float, float, float, float] | None = None
    raw_bounds = step.get("bounds_xy")
    if raw_bounds is not None:
        if not isinstance(raw_bounds, (list, tuple)) or len(raw_bounds) != 4:
            raise fail_fn(idx, op, "INVALID_BOUNDS_XY", "bounds_xy must be [min_x, min_y, max_x, max_y].")
        vals = tuple(float(v) for v in raw_bounds)
        if not all(math.isfinite(v) for v in vals):
            raise fail_fn(idx, op, "NON_FINITE_COORD", "bounds_xy contains non-finite numbers.")
        if vals[2] <= vals[0] or vals[3] <= vals[1]:
            raise fail_fn(idx, op, "INVALID_BOUNDS_XY", "bounds_xy requires max_x > min_x and max_y > min_y.")
        if any(abs(v) > SOURCE_SAFE_COORD_LIMIT_HU for v in vals):
            raise fail_fn(idx, op, "COORD_OUT_OF_BOUNDS", f"bounds_xy exceeds ±{SOURCE_SAFE_COORD_LIMIT_HU:g} HU.")
        bounds_xy = (vals[0], vals[1], vals[2], vals[3])

    ceil_z = _opt_finite_float(step.get("ceiling_z_hu"), "ceiling_z_hu", idx, op, fail_fn)
    if ceil_z is not None and abs(ceil_z) > SOURCE_SAFE_COORD_LIMIT_HU:
        raise fail_fn(idx, op, "COORD_OUT_OF_BOUNDS", f"ceiling_z_hu exceeds ±{SOURCE_SAFE_COORD_LIMIT_HU:g} HU.")

    try:
        density = int(round(float(step.get("density", step.get("renderamt", 60)))))
        cell_size = int(round(float(step.get("cell_size_hu", DEFAULT_WEATHER_CELL_SIZE_HU))))
    except (TypeError, ValueError) as exc:
        raise fail_fn(idx, op, "INVALID_WEATHER_PARAMS", str(exc)) from exc

    roof_clear = _opt_finite_float(step.get("roof_clearance_hu", 16.0), "roof_clearance_hu", idx, op, fail_fn) or 16.0
    g_embed = _opt_finite_float(step.get("ground_embed_hu", 16.0), "ground_embed_hu", idx, op, fail_fn) or 16.0
    cav_thr = _opt_finite_float(step.get("cavity_threshold_hu", 64.0), "cavity_threshold_hu", idx, op, fail_fn) or 64.0
    z_buck = _opt_finite_float(step.get("z_bucket_hu", 32.0), "z_bucket_hu", idx, op, fail_fn) or 32.0
    min_h = _opt_finite_float(step.get("min_volume_height_hu", 64.0), "min_volume_height_hu", idx, op, fail_fn) or 64.0

    try:
        return OutdoorWeatherConfig(
            preciptype=str(step.get("preciptype") or "snow"),
            density=density,
            rendercolor=str(step.get("rendercolor") or "230 236 244"),
            ceiling_z_hu=ceil_z,
            cell_size_hu=cell_size,
            bounds_xy=bounds_xy,
            roof_clearance_hu=roof_clear,
            ground_embed_hu=g_embed,
            cavity_threshold_hu=cav_thr,
            z_bucket_hu=z_buck,
            min_volume_height_hu=min_h,
            targetname=str(step.get("targetname") or WEATHER_DEFAULT_TARGETNAME),
        ).normalized()
    except ValueError as exc:
        raise fail_fn(idx, op, "INVALID_WEATHER_PARAMS", str(exc)) from exc


def _parse_foundation_params(
    step: Mapping[str, Any],
    idx: int,
    op: str,
    step_ids: Mapping[str, str] | None,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[list[str], dict[str, Any]]:
    raw_ids = step.get("brush_ids")
    if raw_ids is None:
        raw_ids = step.get("brush_id") or step.get("id")
    bids = _resolve_id_list(raw_ids, step_ids)
    if not bids:
        raise fail_fn(idx, op, "MISSING_BRUSH_IDS", "snap_terrain_to_brushes requires 'brush_ids' or 'brush_id'.")

    skirt = _opt_finite_float(step.get("skirt_width_hu", DEFAULT_SKIRT_WIDTH_HU), "skirt_width_hu", idx, op, fail_fn)
    embed = _opt_finite_float(step.get("embed_offset_hu", DEFAULT_EMBED_OFFSET_HU), "embed_offset_hu", idx, op, fail_fn)
    clear = _opt_finite_float(
        step.get("min_surface_clearance_hu", DEFAULT_MIN_SURFACE_CLEARANCE_HU),
        "min_surface_clearance_hu",
        idx,
        op,
        fail_fn,
    )
    max_slope = _opt_finite_float(step.get("max_slope_deg"), "max_slope_deg", idx, op, fail_fn)
    alpha_str = _opt_finite_float(
        step.get("seam_alpha_strength", DEFAULT_SEAM_ALPHA_STRENGTH), "seam_alpha_strength", idx, op, fail_fn
    )
    falloff = str(step.get("falloff") or "smoothstep").strip().lower()
    if falloff not in VALID_FOUNDATION_FALLOFFS:
        raise fail_fn(
            idx,
            op,
            "INVALID_FALLOFF",
            f"Unsupported falloff {falloff!r}; expected one of {sorted(VALID_FOUNDATION_FALLOFFS)}.",
        )
    return bids, {
        "skirt_width_hu": float(skirt if skirt is not None else DEFAULT_SKIRT_WIDTH_HU),
        "embed_offset_hu": float(embed if embed is not None else DEFAULT_EMBED_OFFSET_HU),
        "min_surface_clearance_hu": float(clear if clear is not None else DEFAULT_MIN_SURFACE_CLEARANCE_HU),
        "falloff": falloff,
        "max_slope_deg": max_slope,
        "paint_seam_alpha": bool(step.get("paint_seam_alpha", True)),
        "seam_alpha_strength": float(alpha_str if alpha_str is not None else DEFAULT_SEAM_ALPHA_STRENGTH),
        "reground_props": bool(step.get("reground_props", True)),
        "mirror": bool(step.get("mirror", False)),
    }


def _parse_replace_blockout_params(
    step: Mapping[str, Any],
    idx: int,
    op: str,
    step_ids: Mapping[str, str] | None,
    *,
    mprefab_loader: Callable[[str], MprefabDefinition] | None,
    definitions_by_id: Mapping[str, MprefabDefinition],
    fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[list[str], MprefabDefinition, dict[str, Any]]:
    raw_ids = step.get("brush_ids")
    if raw_ids is None:
        raw_ids = step.get("brush_id") or step.get("id")
    bids = _resolve_id_list(raw_ids, step_ids)
    if not bids:
        raise fail_fn(idx, op, "MISSING_BRUSH_IDS", "replace_blockout_with_model requires 'brush_ids' or 'brush_id'.")

    try:
        sealer_mode = normalize_sealer_mode(str(step.get("sealer_mode") or "worldspawn_vis_nodraw"))
    except BlockoutSealerError as exc:
        raise fail_fn(idx, op, exc.code, str(exc)) from exc

    inset_hu = _opt_finite_float(step.get("inset_hu", DEFAULT_VIS_SEALER_INSET_HU), "inset_hu", idx, op, fail_fn)
    if inset_hu is None or inset_hu < 0.0:
        raise fail_fn(idx, op, "INVALID_INSET", "inset_hu must be >= 0.")

    try:
        scale = validate_mprefab_scale(step.get("scale", 1.0), strict_grid=True)
    except ValueError as exc:
        raise fail_fn(idx, op, "INVALID_MPREFAB_SCALE", str(exc)) from exc

    yaw = _opt_finite_float(step.get("yaw_degrees", step.get("yaw", 0.0)), "yaw_degrees", idx, op, fail_fn) or 0.0
    anchor_override = _parse_opt_vec3(
        step.get("anchor_hu") if "anchor_hu" in step else step.get("anchor_override_hu"),
        "anchor_hu",
        idx,
        op,
        fail_fn,
    )

    bundle_raw = str(
        step.get("glb_path") or step.get("mprefab_path") or step.get("bundle_path") or step.get("path") or ""
    ).strip()
    defn: MprefabDefinition | None = None
    if bundle_raw:
        if mprefab_loader is None:
            raise fail_fn(idx, op, "MPREFAB_LOADER_UNAVAILABLE", "No mprefab/glb loader configured for this batch.")
        try:
            defn = mprefab_loader(bundle_raw)
        except Exception as exc:
            err_code = str(getattr(exc, "code", "") or "MPREFAB_LOAD_FAILED")
            raise fail_fn(idx, op, err_code, str(exc)) from exc
    else:
        aid = str(step.get("asset_id") or "").strip()
        if aid:
            defn = definitions_by_id.get(aid)
    if defn is None:
        raise fail_fn(
            idx,
            op,
            "MISSING_MPREFAB",
            "replace_blockout_with_model requires a registered 'asset_id' or a valid 'glb_path'/'mprefab_path'.",
        )

    return bids, defn, {
        "sealer_mode": sealer_mode,
        "inset_hu": float(inset_hu),
        "scale": float(scale),
        "yaw_degrees": float(yaw) % 360.0,
        "anchor_override_hu": anchor_override,
        "label": str(step.get("label") or ""),
    }


def apply_exclusive_4a_vmf_step(
    backend: Any,
    doc: VmfOverlayDocument,
    raw_op: Mapping[str, Any],
    idx: int,
    op: str,
    *,
    step_ids: dict[str, str],
    mprefab_loader: Callable[[str], MprefabDefinition] | None,
    definitions_by_id: Mapping[str, MprefabDefinition] | None,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[VmfOverlayDocument, dict[str, Any]]:
    """Execute one Etappe-4a exclusive step onto a candidate ``VmfOverlayDocument``."""
    if op == "generate_outdoor_weather":
        cfg = _parse_weather_config(raw_op, idx, op, fail_fn)
        try:
            res = generate_outdoor_weather_for_vmf(backend, cfg, overlay=doc)
        except ValueError as exc:
            raise fail_fn(idx, op, "WEATHER_GENERATION_FAILED", str(exc)) from exc
        nxt = doc.with_brushes_and_entities(res.next_brushes, res.next_brush_entities)
        if res.brush_entity_id:
            step_ids[f"$step_{idx}"] = res.brush_entity_id
        payload = res.to_dict()
        payload.update({"step_index": idx, "op": op})
        return nxt, payload

    if op == "clear_outdoor_weather":
        nb, ne, rem_brushes = clear_outdoor_weather_collections(doc.convex_brushes, doc.brush_entities)
        rem_ents = max(0, len(doc.brush_entities) - len(ne))
        nxt = doc.with_brushes_and_entities(nb, ne)
        return nxt, {
            "step_index": idx,
            "op": op,
            "removed_entities": rem_ents,
            "removed_brushes": rem_brushes,
        }

    if op == "snap_terrain_to_brushes":
        bids, kw = _parse_foundation_params(raw_op, idx, op, step_ids, fail_fn)
        try:
            nxt, res = build_brush_auto_foundation_vmf_overlay(
                backend,
                doc,
                bids,
                skirt_width_hu=kw["skirt_width_hu"],
                embed_offset_hu=kw["embed_offset_hu"],
                min_surface_clearance_hu=kw["min_surface_clearance_hu"],
                falloff=kw["falloff"],
                max_slope_deg=kw["max_slope_deg"],
                paint_seam_alpha=kw["paint_seam_alpha"],
                seam_alpha_strength=kw["seam_alpha_strength"],
                reground_props=kw["reground_props"],
            )
        except ValueError as exc:
            raise fail_fn(idx, op, "AUTO_FOUNDATION_FAILED", str(exc)) from exc
        payload = res.to_dict()
        payload.update({"step_index": idx, "op": op})
        return nxt, payload

    if op == "replace_blockout_with_model":
        bids, defn, kw = _parse_replace_blockout_params(
            raw_op,
            idx,
            op,
            step_ids,
            mprefab_loader=mprefab_loader,
            definitions_by_id=definitions_by_id or {},
            fail_fn=fail_fn,
        )
        try:
            nxt, res = build_replace_blockout_with_model_vmf(doc, bids, defn, **kw)
        except (BlockoutSealerError, ValueError) as exc:
            code = getattr(exc, "code", "BLOCKOUT_REPLACE_FAILED")
            raise fail_fn(idx, op, str(code), str(exc)) from exc
        step_ids[f"$step_{idx}"] = res.mprefab_instance_id
        if res.sealer_brush_ids:
            step_ids[f"$step_{idx}.sealers"] = ",".join(res.sealer_brush_ids)
        payload = res.to_dict()
        payload.update(
            {
                "step_index": idx,
                "op": op,
                "item_id": res.mprefab_instance_id,
                "ref": {"kind": "mprefab", "item_id": res.mprefab_instance_id},
            }
        )
        return nxt, payload

    raise fail_fn(idx, op, "UNSUPPORTED_OP", f"Unknown Etappe-4a operation {op!r}.")


def apply_exclusive_4a_procedural_step(
    cand: ProjectState,
    terrain_result: Any | None,
    raw_op: Mapping[str, Any],
    idx: int,
    op: str,
    *,
    terrain_dirty: bool,
    step_ids: dict[str, str],
    mprefab_loader: Callable[[str], MprefabDefinition] | None,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[Command, ProjectState, dict[str, Any], bool]:
    """Execute one Etappe-4a exclusive step onto a procedural candidate ``ProjectState``."""
    if op == "generate_outdoor_weather":
        cfg = _parse_weather_config(raw_op, idx, op, fail_fn)
        eff_terrain = terrain_result
        if eff_terrain is None or terrain_dirty:
            from .terrain.generator import generate_terrain

            eff_terrain = generate_terrain(cand)
        try:
            res = generate_outdoor_weather_for_procedural(cand, eff_terrain, cfg)
        except ValueError as exc:
            raise fail_fn(idx, op, "WEATHER_GENERATION_FAILED", str(exc)) from exc
        cmd = ReplaceConvexBrushes(res.next_brushes, res.next_brush_entities)
        nxt = cmd.apply(cand)
        if res.brush_entity_id:
            step_ids[f"$step_{idx}"] = res.brush_entity_id
        payload = res.to_dict()
        payload.update({"step_index": idx, "op": op})
        return cmd, nxt, payload, terrain_dirty

    if op == "clear_outdoor_weather":
        nb, ne, rem_brushes = clear_outdoor_weather_collections(cand.convex_brushes, cand.brush_entities)
        rem_ents = max(0, len(cand.brush_entities) - len(ne))
        cmd = ReplaceConvexBrushes(nb, ne)
        nxt = cmd.apply(cand)
        return cmd, nxt, {
            "step_index": idx,
            "op": op,
            "removed_entities": rem_ents,
            "removed_brushes": rem_brushes,
        }, terrain_dirty

    if op == "snap_terrain_to_brushes":
        bids, kw = _parse_foundation_params(raw_op, idx, op, step_ids, fail_fn)
        try:
            nxt, res = apply_brush_auto_foundation_procedural(
                cand,
                bids,
                skirt_width_hu=kw["skirt_width_hu"],
                embed_offset_hu=kw["embed_offset_hu"],
                min_surface_clearance_hu=kw["min_surface_clearance_hu"],
                falloff=kw["falloff"],
                max_slope_deg=kw["max_slope_deg"],
                paint_seam_alpha=kw["paint_seam_alpha"],
                reground_props=kw["reground_props"],
                mirror=kw["mirror"],
            )
            nxt = ensure_valid(nxt)
        except ValueError as exc:
            raise fail_fn(idx, op, "AUTO_FOUNDATION_FAILED", str(exc)) from exc
        cmd = SnapTerrainToBrushes(
            brush_ids=tuple(bids),
            skirt_width_hu=kw["skirt_width_hu"],
            embed_offset_hu=kw["embed_offset_hu"],
            min_surface_clearance_hu=kw["min_surface_clearance_hu"],
            falloff=kw["falloff"],
            max_slope_deg=kw["max_slope_deg"],
            paint_seam_alpha=kw["paint_seam_alpha"],
            reground_props=kw["reground_props"],
            mirror=kw["mirror"],
        )
        payload = res.to_dict()
        payload.update({"step_index": idx, "op": op})
        return cmd, nxt, payload, True

    if op == "replace_blockout_with_model":
        defs_by_id = {d.asset_id: d for d in cand.mprefab_definitions}
        bids, defn, kw = _parse_replace_blockout_params(
            raw_op,
            idx,
            op,
            step_ids,
            mprefab_loader=mprefab_loader,
            definitions_by_id=defs_by_id,
            fail_fn=fail_fn,
        )
        eff_tr = cand.terrain_result if cand.terrain_result is not None else terrain_result
        try:
            nxt, res = apply_replace_blockout_with_model_procedural(cand, bids, defn, terrain_result=eff_tr, **kw)
            nxt = ensure_valid(nxt)
        except (BlockoutSealerError, ValueError) as exc:
            code = getattr(exc, "code", "BLOCKOUT_REPLACE_FAILED")
            raise fail_fn(idx, op, str(code), str(exc)) from exc
        cmd = ReplaceBlockoutWithModel(
            brush_ids=tuple(bids),
            definition=defn,
            sealer_mode=kw["sealer_mode"],
            inset_hu=kw["inset_hu"],
            scale=kw["scale"],
            yaw_degrees=kw["yaw_degrees"],
            anchor_override_hu=kw["anchor_override_hu"],
            label=kw["label"],
            terrain_result=eff_tr,
        )
        step_ids[f"$step_{idx}"] = res.mprefab_instance_id
        if res.sealer_brush_ids:
            step_ids[f"$step_{idx}.sealers"] = ",".join(res.sealer_brush_ids)
        payload = res.to_dict()
        payload.update(
            {
                "step_index": idx,
                "op": op,
                "item_id": res.mprefab_instance_id,
                "ref": {"kind": "mprefab", "item_id": res.mprefab_instance_id},
            }
        )
        return cmd, nxt, payload, terrain_dirty

    raise fail_fn(idx, op, "UNSUPPORTED_OP", f"Unknown Etappe-4a operation {op!r}.")


__all__ = [
    "EXCLUSIVE_4A_BATCH_OPS",
    "apply_exclusive_4a_procedural_step",
    "apply_exclusive_4a_vmf_step",
]
