"""Pure-core ACID batch operations for Etappe 4c Source Details (Tracktrain, Rope, Overlay, Arch).

Shared identically by both VMF-Overlay (:mod:`core.agent_scene_batch`) and Procedural
(:mod:`core.agent_procedural_batch`) ACID batch transactions so every operation executes
atomically in **1× Ctrl+Z** with full validation:
- ``create_tracktrain_route``
- ``create_rope_span``
- ``place_or_update_surface_overlay``
- ``create_arch_or_cylinder_brushes``

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

from .commands import Command
from .convex_brush_arch import (
    ArchBrushSpec,
    ConvexBrushArchError,
    create_arch_brushes_for_procedural,
    create_arch_brushes_for_vmf,
)
from .convex_brush_uv import DEFAULT_BRUSH_MATERIAL, TOOL_NODRAW
from .project_state import ProjectState
from .rope_catenary import (
    DEFAULT_ROPE_MATERIAL,
    DEFAULT_ROPE_SAG_HU,
    DEFAULT_ROPE_SUBDIV,
    DEFAULT_ROPE_WIDTH_HU,
    RopeCatenaryError,
    RopeSpanSpec,
    build_rope_span_for_procedural,
    build_rope_span_for_vmf,
)
from .scene.overlay import VmfOverlayDocument
from .surface_overlays import (
    DEFAULT_OVERLAY_MATERIAL,
    DEFAULT_OVERLAY_PROJECTION_DEPTH_HU,
    SurfaceOverlayError,
    SurfaceOverlaySpec,
    place_or_update_surface_overlay_for_procedural,
    place_or_update_surface_overlay_for_vmf,
)
from .tracktrain_builder import (
    TracktrainError,
    TracktrainRouteSpec,
    build_tracktrain_route_for_procedural,
    build_tracktrain_route_for_vmf,
)

SOURCE_DETAILS_4C_BATCH_OPS: frozenset[str] = frozenset(
    (
        "create_tracktrain_route",
        "create_rope_span",
        "place_or_update_surface_overlay",
        "create_arch_or_cylinder_brushes",
    )
)


def _vec3_tuple(raw: Any, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if raw is None:
        return default
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError(f"Expected 3-element vector [x, y, z], got {raw!r}.")
    return (float(raw[0]), float(raw[1]), float(raw[2]))


def _resolve_step_token(raw: str | None, step_ids: Mapping[str, str]) -> str | None:
    if not raw:
        return None
    tok = str(raw).strip()
    if tok in step_ids:
        return step_ids[tok]
    return tok or None


def _resolve_tracktrain_model_path(
    raw_model: str,
    *,
    mprefab_loader: Callable[[str], Any] | None = None,
    definitions_by_id: Mapping[str, Any] | None = None,
) -> str:
    """Resolve direct ``.mdl``, loaded ``asset_id``, or ``.mprefab`` path into a Source ``.mdl`` path."""
    text = str(raw_model or "").strip()
    if not text:
        return ""
    if definitions_by_id and text in definitions_by_id:
        defn = definitions_by_id[text]
        mp = str(getattr(defn, "model_path", "") or "").strip()
        if mp:
            return mp
    if text.lower().endswith(".mprefab") and mprefab_loader is not None:
        defn = mprefab_loader(text)
        mp = str(getattr(defn, "model_path", "") or "").strip()
        if mp:
            return mp
    return text


def _parse_tracktrain_spec(
    step: Mapping[str, Any],
    *,
    mprefab_loader: Callable[[str], Any] | None = None,
    definitions_by_id: Mapping[str, Any] | None = None,
) -> TracktrainRouteSpec:
    raw_wps = step.get("waypoints_hu") if step.get("waypoints_hu") is not None else step.get("waypoints")
    if not isinstance(raw_wps, (list, tuple)):
        raise TracktrainError("INVALID_WAYPOINTS", "create_tracktrain_route requires 'waypoints_hu' list.")
    wps = tuple(_vec3_tuple(pt, (0.0, 0.0, 0.0)) for pt in raw_wps)
    raw_pauses = step.get("pause_at_indices") or ()
    pauses = tuple(int(v) for v in raw_pauses) if isinstance(raw_pauses, (list, tuple)) else ()
    raw_start_speed = step.get("start_speed_hu_s")
    raw_model = str(step.get("model_path") or step.get("model") or step.get("mprefab_path") or step.get("asset_id") or "")
    resolved_model = _resolve_tracktrain_model_path(
        raw_model, mprefab_loader=mprefab_loader, definitions_by_id=definitions_by_id
    )
    return TracktrainRouteSpec(
        waypoints_hu=wps,
        mode=str(step.get("mode") or "loop"),  # type: ignore[arg-type]
        motion_kind=str(step.get("motion_kind") or "turning_train"),  # type: ignore[arg-type]
        speed_hu_s=float(step.get("speed_hu_s", step.get("speed", 180.0))),
        start_speed_hu_s=None if raw_start_speed is None else float(raw_start_speed),
        wheels_hu=float(step.get("wheels_hu", step.get("wheels", 64.0))),
        height_hu=float(step.get("height_hu", step.get("height", 0.0))),
        bank_deg=float(step.get("bank_deg", step.get("bank", 0.0))),
        pause_at_indices=pauses,
        pause_delay_s=float(step.get("pause_delay_s", 3.0)),
        model_path=resolved_model,
        model_offset_hu=_vec3_tuple(step.get("model_offset_hu"), (0.0, 0.0, 0.0)),
        chassis_size_hu=_vec3_tuple(step.get("chassis_size_hu"), (192.0, 96.0, 64.0)),
        chassis_material=str(step.get("chassis_material") or TOOL_NODRAW),
        crush_damage=float(step.get("crush_damage", 0.0)),
        passable=bool(step.get("passable", False)),
        fixed_yaw_deg=float(step.get("fixed_yaw_deg", 0.0)),
        spotlight_enabled=bool(step.get("spotlight_enabled", False)),
        prefix=str(step.get("prefix") or "train"),
        start_sound=str(step.get("start_sound") or ""),
        move_sound=str(step.get("move_sound") or ""),
        stop_sound=str(step.get("stop_sound") or ""),
    )


def _parse_rope_spec(step: Mapping[str, Any]) -> RopeSpanSpec:
    raw_anchors = step.get("anchors_hu") if step.get("anchors_hu") is not None else step.get("anchors")
    if not isinstance(raw_anchors, (list, tuple)):
        raise RopeCatenaryError("INVALID_ANCHORS", "create_rope_span requires 'anchors_hu' list.")
    anchors = tuple(_vec3_tuple(pt, (0.0, 0.0, 0.0)) for pt in raw_anchors)
    raw_offs = step.get("parallel_offsets_hu") or ()
    offsets: list[tuple[float, ...]] = []
    if isinstance(raw_offs, (list, tuple)):
        for off in raw_offs:
            if not isinstance(off, (list, tuple)) or len(off) not in (2, 3):
                raise RopeCatenaryError("INVALID_PARALLEL_OFFSET", f"Expected [lat, dz] or [dx, dy, dz], got {off!r}.")
            offsets.append(tuple(float(v) for v in off))
    raw_sag = step.get("sag_hu")
    raw_slack = step.get("slack")
    return RopeSpanSpec(
        anchors_hu=anchors,
        sag_hu=None if (raw_sag is None and raw_slack is not None) else float(DEFAULT_ROPE_SAG_HU if raw_sag is None else raw_sag),
        slack=None if raw_slack is None else float(raw_slack),
        width_hu=float(step.get("width_hu", step.get("width", DEFAULT_ROPE_WIDTH_HU))),
        rope_material=str(step.get("rope_material") or step.get("material") or DEFAULT_ROPE_MATERIAL),
        subdiv=int(step.get("subdiv", DEFAULT_ROPE_SUBDIV)),
        texture_scale=float(step.get("texture_scale", 1.0)),
        collide=bool(step.get("collide", False)),
        parallel_offsets_hu=tuple(offsets),
        prefix=str(step.get("prefix") or "rope"),
        dangling=bool(step.get("dangling", False)),
        breakable=bool(step.get("breakable", False)),
    )


def _parse_surface_overlay_spec(
    step: Mapping[str, Any],
    *,
    step_ids: Mapping[str, str] | None = None,
) -> SurfaceOverlaySpec:
    raw_orig = step.get("origin_hu") if step.get("origin_hu") is not None else step.get("origin")
    if raw_orig is None:
        raise SurfaceOverlayError("MISSING_ORIGIN", "place_or_update_surface_overlay requires 'origin_hu'.")
    origin = _vec3_tuple(raw_orig, (0.0, 0.0, 0.0))
    normal = _vec3_tuple(step.get("normal"), (0.0, 0.0, 1.0))
    raw_corners = step.get("corners_uv_hu")
    corners = None
    if raw_corners is not None:
        if not isinstance(raw_corners, (list, tuple)) or len(raw_corners) != 4:
            raise SurfaceOverlayError("INVALID_CORNERS", "corners_uv_hu must contain 4 [u, v] pairs.")
        corners = tuple((float(c[0]), float(c[1])) for c in raw_corners)
    bu = _vec3_tuple(step.get("basis_u"), (1.0, 0.0, 0.0)) if step.get("basis_u") is not None else None
    bv = _vec3_tuple(step.get("basis_v"), (0.0, 1.0, 0.0)) if step.get("basis_v") is not None else None
    eid_raw = step.get("entity_id") or step.get("object_id")
    eid_resolved = _resolve_step_token(str(eid_raw) if eid_raw else None, step_ids or {})
    return SurfaceOverlaySpec(
        origin_hu=origin,
        normal=normal,
        material=str(step.get("material") or DEFAULT_OVERLAY_MATERIAL),
        width_hu=float(step.get("width_hu", step.get("width", 128.0))),
        height_hu=float(step.get("height_hu", step.get("height", 128.0))),
        rotation_deg=float(step.get("rotation_deg", step.get("rotation", 0.0))),
        corners_uv_hu=corners,  # type: ignore[arg-type]
        basis_u=bu,
        basis_v=bv,
        start_u=float(step.get("start_u", 0.0)),
        end_u=float(step.get("end_u", 1.0)),
        start_v=float(step.get("start_v", 0.0)),
        end_v=float(step.get("end_v", 1.0)),
        render_order=int(step.get("render_order", 0)),
        projection_depth_hu=float(step.get("projection_depth_hu", DEFAULT_OVERLAY_PROJECTION_DEPTH_HU)),
        fademindist=float(step.get("fademindist", -1.0)),
        fademaxdist=float(step.get("fademaxdist", 0.0)),
        targetname=str(step.get("targetname") or ""),
        entity_id=eid_resolved,
    )


def _parse_arch_spec(step: Mapping[str, Any]) -> ArchBrushSpec:
    raw_center = step.get("center_hu") if step.get("center_hu") is not None else step.get("center")
    if raw_center is None:
        raise ConvexBrushArchError("MISSING_CENTER", "create_arch_or_cylinder_brushes requires 'center_hu'.")
    center = _vec3_tuple(raw_center, (0.0, 0.0, 0.0))
    return ArchBrushSpec(
        center_hu=center,
        axis=str(step.get("axis") or "Y").upper(),  # type: ignore[arg-type]
        outer_radius_hu=float(step.get("outer_radius_hu", step.get("outer_radius", 256.0))),
        wall_thickness_hu=float(step.get("wall_thickness_hu", step.get("wall_thickness", 32.0))),
        length_hu=float(step.get("length_hu", step.get("length", 512.0))),
        arc_deg=float(step.get("arc_deg", 180.0)),
        start_angle_deg=float(step.get("start_angle_deg", 0.0)),
        segments=int(step.get("segments", 8)),
        step_rise_hu=float(step.get("step_rise_hu", 0.0)),
        material=str(step.get("material") or DEFAULT_BRUSH_MATERIAL),
        auto_nodraw_caps=bool(step.get("auto_nodraw_caps", True)),
        tie_to_func_detail=bool(step.get("tie_to_func_detail", True)),
        u_scale=float(step.get("u_scale", 0.25)),
        v_scale=float(step.get("v_scale", 0.25)),
        lightmap_scale=int(step.get("lightmap_scale", 16)),
        label_prefix=str(step.get("label_prefix") or step.get("label") or "arch"),
    )


def apply_source_details_4c_vmf_step(
    backend: Any,
    doc: VmfOverlayDocument,
    step: Mapping[str, Any],
    idx: int,
    op: str,
    *,
    step_ids: dict[str, str],
    mprefab_loader: Callable[[str], Any] | None = None,
    definitions_by_id: Mapping[str, Any] | None = None,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[VmfOverlayDocument, dict[str, Any]]:
    """Execute one Etappe 4c ACID batch step on a :class:`VmfOverlayDocument`."""
    try:
        if op == "create_tracktrain_route":
            spec = _parse_tracktrain_spec(
                step, mprefab_loader=mprefab_loader, definitions_by_id=definitions_by_id
            )
            base_objs = getattr(getattr(backend, "base_data", None), "objects", ())
            nxt, res = build_tracktrain_route_for_vmf(doc, spec, base_objects=base_objs)
            step_ids[f"$step_{idx}"] = res.train_brush_entity_id
            return nxt, {"step_index": idx, "op": op, **res.to_dict()}

        if op == "create_rope_span":
            spec = _parse_rope_spec(step)
            base_objs = getattr(getattr(backend, "base_data", None), "objects", ())
            nxt, res = build_rope_span_for_vmf(doc, spec, base_objects=base_objs)
            if res.entity_ids:
                step_ids[f"$step_{idx}"] = res.entity_ids[0]
            return nxt, {"step_index": idx, "op": op, **res.to_dict()}

        if op == "place_or_update_surface_overlay":
            spec = _parse_surface_overlay_spec(step, step_ids=step_ids)
            base_hid: int | None = None
            if spec.entity_id and backend is not None:
                obj = backend.objects.get(spec.entity_id)
                if obj is not None and obj.hammer_id is not None:
                    base_hid = int(obj.hammer_id)
            nxt, res = place_or_update_surface_overlay_for_vmf(doc, spec, base_hammer_id=base_hid)
            step_ids[f"$step_{idx}"] = res.entity_id
            return nxt, {"step_index": idx, "op": op, **res.to_dict()}

        if op == "create_arch_or_cylinder_brushes":
            spec = _parse_arch_spec(step)
            nxt, res = create_arch_brushes_for_vmf(doc, spec, group_id=str(step.get("group_id") or ""))
            step_ids[f"$step_{idx}"] = res.brush_entity_id or (res.brush_ids[0] if res.brush_ids else "")
            return nxt, {"step_index": idx, "op": op, **res.to_dict()}
    except (TracktrainError, RopeCatenaryError, SurfaceOverlayError, ConvexBrushArchError) as exc:
        raise fail_fn(idx, op, exc.code, exc.message) from exc
    except (TypeError, ValueError) as exc:
        raise fail_fn(idx, op, "INVALID_SOURCE_DETAIL_OP", str(exc)) from exc

    raise fail_fn(idx, op, "UNSUPPORTED_OP", f"Unsupported Etappe 4c op {op!r}.")


def apply_source_details_4c_procedural_step(
    cand: ProjectState,
    step: Mapping[str, Any],
    idx: int,
    op: str,
    *,
    step_ids: dict[str, str],
    mprefab_loader: Callable[[str], Any] | None = None,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[Command, ProjectState, dict[str, Any]]:
    """Execute one Etappe 4c ACID batch step on a procedural :class:`ProjectState`."""
    try:
        if op == "create_tracktrain_route":
            defs = {d.asset_id: d for d in cand.mprefab_definitions}
            spec = _parse_tracktrain_spec(step, mprefab_loader=mprefab_loader, definitions_by_id=defs)
            cmd, nxt, res = build_tracktrain_route_for_procedural(cand, spec)
            step_ids[f"$step_{idx}"] = res.train_brush_entity_id
            return cmd, nxt, {"step_index": idx, "op": op, **res.to_dict()}

        if op == "create_rope_span":
            spec = _parse_rope_spec(step)
            cmd, nxt, res = build_rope_span_for_procedural(cand, spec)
            if res.entity_ids:
                step_ids[f"$step_{idx}"] = res.entity_ids[0]
            return cmd, nxt, {"step_index": idx, "op": op, **res.to_dict()}

        if op == "place_or_update_surface_overlay":
            spec = _parse_surface_overlay_spec(step, step_ids=step_ids)
            cmd, nxt, res = place_or_update_surface_overlay_for_procedural(cand, spec)
            step_ids[f"$step_{idx}"] = res.entity_id
            return cmd, nxt, {"step_index": idx, "op": op, **res.to_dict()}

        if op == "create_arch_or_cylinder_brushes":
            spec = _parse_arch_spec(step)
            cmd, nxt, res = create_arch_brushes_for_procedural(cand, spec, group_id=str(step.get("group_id") or ""))
            step_ids[f"$step_{idx}"] = res.brush_entity_id or (res.brush_ids[0] if res.brush_ids else "")
            return cmd, nxt, {"step_index": idx, "op": op, **res.to_dict()}
    except (TracktrainError, RopeCatenaryError, SurfaceOverlayError, ConvexBrushArchError) as exc:
        raise fail_fn(idx, op, exc.code, exc.message) from exc
    except (TypeError, ValueError) as exc:
        raise fail_fn(idx, op, "INVALID_SOURCE_DETAIL_OP", str(exc)) from exc

    raise fail_fn(idx, op, "UNSUPPORTED_OP", f"Unsupported Etappe 4c op {op!r}.")


__all__ = [
    "SOURCE_DETAILS_4C_BATCH_OPS",
    "apply_source_details_4c_procedural_step",
    "apply_source_details_4c_vmf_step",
]
