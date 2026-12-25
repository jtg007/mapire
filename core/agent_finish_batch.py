"""Pure-core ACID batch adapter for Etappe 4.3 Atmosphere Finish & Brush Lightmapscale Optimizer.

Shared identically by VMF-Overlay (:mod:`core.agent_scene_batch`) and Procedural
(:mod:`core.agent_procedural_batch`) ACID transactions so both operations execute atomically
in **1× Ctrl+Z** with full validation:
- ``auto_place_atmosphere_nodes``
- ``optimize_brush_lightmap_scales``

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

from .atmosphere_finish import (
    AtmosphereNodesConfig,
    DEFAULT_INDOOR_SOUNDSCAPE,
    DEFAULT_OUTDOOR_SOUNDSCAPE,
    VISOR_HEIGHT_HU,
    auto_place_atmosphere_nodes_for_procedural,
    auto_place_atmosphere_nodes_for_vmf,
)
from .brush_lightmap_opt import (
    BrushLightmapOptConfig,
    DISTANT_FOUNDATION_LIGHTMAP_SCALE,
    FINE_INTERIOR_LIGHTMAP_SCALE,
    LARGE_EXTERIOR_LIGHTMAP_SCALE,
    NORMAL_NEAR_LIGHTMAP_SCALE,
    optimize_brush_lightmap_scales_for_procedural,
    optimize_brush_lightmap_scales_for_vmf,
)
from .commands import Command
from .convex_brush_commands import ReplaceAddedEntities, ReplaceConvexBrushes
from .multiplayer_opt import (
    convert_dynamic_lights_for_procedural,
    convert_dynamic_lights_for_vmf,
    optimize_props_for_vmf,
)
from .project_state import ProjectState
from .scene.overlay import VmfOverlayDocument

ATMOSPHERE_FINISH_BATCH_OPS: frozenset[str] = frozenset(
    (
        "auto_place_atmosphere_nodes",
        "optimize_brush_lightmap_scales",
        "optimize_props",
        "convert_dynamic_lights",
    )
)


def _parse_atmosphere_config(step: Mapping[str, Any]) -> AtmosphereNodesConfig:
    b_raw = step.get("bounds_xy")
    bxy = (
        (float(b_raw[0]), float(b_raw[1]), float(b_raw[2]), float(b_raw[3]))
        if isinstance(b_raw, (list, tuple)) and len(b_raw) == 4
        else None
    )
    raw_anchors = step.get("anchor_points_hu") or ()
    anchors = tuple(
        (float(p[0]), float(p[1]), float(p[2]) if len(p) >= 3 else 0.0)
        for p in raw_anchors
        if isinstance(p, (list, tuple)) and len(p) >= 2
    )
    return AtmosphereNodesConfig(
        scan_cell_hu=float(step.get("scan_cell_hu", 256.0)),
        roof_probe_max_z_hu=float(step.get("roof_probe_max_z_hu", 512.0)),
        visor_height_hu=float(step.get("visor_height_hu", VISOR_HEIGHT_HU)),
        cubemap_size=int(step.get("cubemap_size", 0)),
        min_cubemap_spacing_hu=float(step.get("min_cubemap_spacing_hu", 512.0)),
        min_indoor_cubemap_spacing_hu=float(step.get("min_indoor_cubemap_spacing_hu", 320.0)),
        min_soundscape_spacing_hu=float(step.get("min_soundscape_spacing_hu", 512.0)),
        indoor_soundscape=str(step.get("indoor_soundscape") or DEFAULT_INDOOR_SOUNDSCAPE),
        outdoor_soundscape=str(step.get("outdoor_soundscape") or DEFAULT_OUTDOOR_SOUNDSCAPE),
        indoor_soundscape_radius_hu=int(step.get("indoor_soundscape_radius_hu", 256)),
        outdoor_soundscape_radius_hu=int(step.get("outdoor_soundscape_radius_hu", 512)),
        max_cubemaps=int(step.get("max_cubemaps", 48)),
        max_soundscape_pairs=int(step.get("max_soundscape_pairs", 24)),
        place_cubemaps=bool(step.get("place_cubemaps", True)),
        place_soundscapes=bool(step.get("place_soundscapes", True)),
        replace_previous_auto=bool(step.get("replace_previous_auto", False)),
        mirror_180=bool(step.get("mirror_180", step.get("mirror", False))),
        bounds_xy=bxy,
        anchor_points_hu=anchors,
    )


def _parse_lightmap_config(step: Mapping[str, Any]) -> BrushLightmapOptConfig:
    raw_ids = step.get("brush_ids") or ()
    bids = tuple(str(x).strip() for x in raw_ids if str(x).strip()) if isinstance(raw_ids, (list, tuple)) else ()
    return BrushLightmapOptConfig(
        fine_scale=int(step.get("fine_scale", FINE_INTERIOR_LIGHTMAP_SCALE)),
        near_scale=int(step.get("near_scale", NORMAL_NEAR_LIGHTMAP_SCALE)),
        large_scale=int(step.get("large_scale", LARGE_EXTERIOR_LIGHTMAP_SCALE)),
        distant_scale=int(step.get("distant_scale", DISTANT_FOUNDATION_LIGHTMAP_SCALE)),
        fine_max_area_hu2=float(step.get("fine_max_area_hu2", 65536.0)),
        large_min_area_hu2=float(step.get("large_min_area_hu2", 98304.0)),
        distant_min_area_hu2=float(step.get("distant_min_area_hu2", 262144.0)),
        distant_radius_hu=float(step.get("distant_radius_hu", 1536.0)),
        roof_probe_max_z_hu=float(step.get("roof_probe_max_z_hu", 320.0)),
        brush_ids=bids,
        mirror_180=bool(step.get("mirror_180", step.get("mirror", False))),
    )


def apply_atmosphere_finish_vmf_step(
    backend: Any,
    doc: VmfOverlayDocument,
    step: Mapping[str, Any],
    idx: int,
    op: str,
    *,
    mirror_axis: Any | None = None,
    catalog_index: Any | None = None,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[VmfOverlayDocument, dict[str, Any]]:
    """Execute one ACID finish/optimization step on a :class:`VmfOverlayDocument`."""
    try:
        if op == "auto_place_atmosphere_nodes":
            cfg = _parse_atmosphere_config(step)
            nxt, res = auto_place_atmosphere_nodes_for_vmf(backend, doc, cfg, mirror_axis=mirror_axis)
            return nxt, {"step_index": idx, "op": op, **res.to_dict()}
        if op == "optimize_brush_lightmap_scales":
            cfg = _parse_lightmap_config(step)
            nxt, res = optimize_brush_lightmap_scales_for_vmf(backend, doc, cfg, mirror_axis=mirror_axis)
            return nxt, {"step_index": idx, "op": op, **res.to_dict()}
        if op == "optimize_props":
            overwrite = bool(step.get("overwrite_existing_fade", False))
            nxt, res = optimize_props_for_vmf(
                backend, doc, overwrite_existing_fade=overwrite, catalog_index=catalog_index
            )
            return nxt, {"step_index": idx, "op": op, **res.to_dict()}
        if op == "convert_dynamic_lights":
            add_spr = bool(step.get("add_signal_sprite", True))
            nxt, res = convert_dynamic_lights_for_vmf(backend, doc, add_signal_sprite=add_spr)
            return nxt, {"step_index": idx, "op": op, **res.to_dict()}
    except (TypeError, ValueError) as exc:
        raise fail_fn(idx, op, "INVALID_FINISH_OP", str(exc)) from exc
    raise fail_fn(idx, op, "UNSUPPORTED_OP", f"Unsupported Etappe 4.3 op {op!r}.")


def apply_atmosphere_finish_procedural_step(
    cand: ProjectState,
    terrain_result: Any | None,
    step: Mapping[str, Any],
    idx: int,
    op: str,
    *,
    fail_fn: Callable[[int, str, str, str], Exception],
) -> tuple[Command, ProjectState, dict[str, Any]]:
    """Execute one ACID finish/optimization step on a procedural :class:`ProjectState`."""
    try:
        if op == "auto_place_atmosphere_nodes":
            cfg = _parse_atmosphere_config(step)
            nxt, res = auto_place_atmosphere_nodes_for_procedural(cand, terrain_result, cfg)
            return ReplaceAddedEntities(nxt.added_entities), nxt, {"step_index": idx, "op": op, **res.to_dict()}
        if op == "optimize_brush_lightmap_scales":
            cfg = _parse_lightmap_config(step)
            nxt, res = optimize_brush_lightmap_scales_for_procedural(cand, terrain_result, cfg)
            return ReplaceConvexBrushes(nxt.convex_brushes, nxt.brush_entities), nxt, {"step_index": idx, "op": op, **res.to_dict()}
        if op == "optimize_props":
            return ReplaceAddedEntities(cand.added_entities), cand, {
                "step_index": idx,
                "op": op,
                "optimized_count": 0,
                "fade_updated_count": 0,
                "foliage_flagged_count": 0,
                "skipped_count": len(cand.manual_props),
            }
        if op == "convert_dynamic_lights":
            add_spr = bool(step.get("add_signal_sprite", True))
            nxt, res = convert_dynamic_lights_for_procedural(cand, add_signal_sprite=add_spr)
            return ReplaceAddedEntities(nxt.added_entities), nxt, {"step_index": idx, "op": op, **res.to_dict()}
    except (TypeError, ValueError) as exc:
        raise fail_fn(idx, op, "INVALID_FINISH_OP", str(exc)) from exc
    raise fail_fn(idx, op, "UNSUPPORTED_OP", f"Unsupported Etappe 4.3 op {op!r}.")


__all__ = [
    "ATMOSPHERE_FINISH_BATCH_OPS",
    "apply_atmosphere_finish_procedural_step",
    "apply_atmosphere_finish_vmf_step",
]
