"""Versioned, deterministic JSON persistence for the V2 project state."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .brush_entities import BrushEntityRecord
from .convex_brush import ConvexBrush
from .errors import SerializationError, StateValidationError
from .mprefab import MprefabDefinition, MprefabInstance
from .mprefab_scaling import is_identity_scale
from .layout import (
    ALLOWED_SPAWN_PROP_KINDS,
    AllowedSpawnModels,
    Base,
    BuildPlot,
    EndpointKind,
    Faction,
    Junction,
    ManualProp,
    GeneratedPropOverride,
    PROP_CATEGORY_KEYS,
    Point2D,
    PropCategoryModels,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    StarterBuildingKind,
    StarterBuildingOverride,
    SymmetryMode,
)
from .project_state import (
    BorderStyle,
    CURRENT_PROP_CATALOG_VERSION,
    CURRENT_SCHEMA_VERSION,
    LEGACY_SCHEMA_VERSION,
    TOPOLOGY_SCHEMA_VERSION,
    ProjectState,
)
from .serialization_overlays import (
    _SKYBOX_FIELDS,
    _SKYBOX_REQUIRED,
    _enum,
    _foliage_erase_stroke_to_dict,
    _list,
    _map_zone_to_dict,
    _mapping,
    _parse_foliage_erase_stroke,
    _parse_map_zone,
    _parse_prop_zone,
    _parse_skybox,
    _parse_structure,
    _parse_texture_paint_stroke,
    _parse_textures,
    _prop_zone_to_dict,
    _required,
    _skybox_to_dict,
    _structure_to_dict,
    _texture_paint_stroke_to_dict,
    _textures_to_dict,
)
from .terrain_settings import SculptFalloff, SculptKind, SculptStroke, TerrainSettings, TerrainStyle, TerrainVariation, WalkabilityBrushStroke, WalkabilityMode, WallShape
from .terrain.results import TerrainMetadata, TerrainResult
from .terrain.heightfield import HeightField
from .terrain_settings import TerrainAnalysisSettings
from .validation import ensure_valid


FORMAT_NAME = "terrain-generator-v2"


def _base_to_dict(base: Base | None) -> dict[str, Any] | None:
    if base is None:
        return None
    data: dict[str, Any] = {"faction": base.faction.value, "x": base.x, "y": base.y}
    if base.base_height != 0.0:
        data["base_height"] = base.base_height
    if not base.auto_height:
        data["auto_height"] = False
    if base.radius_hu is not None:
        data["radius_hu"] = base.radius_hu
    return data


def _endpoint_to_dict(endpoint: RouteEndpoint | None) -> dict[str, Any] | None:
    if endpoint is None:
        return None
    return {"kind": endpoint.kind.value, "id": endpoint.node_id}


def _terrain_to_dict(terrain: TerrainResult | None) -> dict[str, Any] | None:
    if terrain is None:
        return None
    field = terrain.heightfield
    metadata_dict: dict[str, Any] = {
        "min_height_hu": terrain.metadata.min_height_hu,
        "max_height_hu": terrain.metadata.max_height_hu,
        "route_ids": list(terrain.metadata.route_ids),
    }
    if terrain.metadata.water_level_hu is not None:
        metadata_dict["water_level_hu"] = terrain.metadata.water_level_hu
    if terrain.metadata.open_water_edges:
        metadata_dict["open_water_edges"] = list(terrain.metadata.open_water_edges)
    return {
        "style": terrain.style.value,
        "heightfield": {
            "world_width_hu": field.world_width_hu,
            "world_height_hu": field.world_height_hu,
            "values": field.values.tolist(),
        },
        "metadata": metadata_dict,
    }


def _manual_prop_to_dict(prop: ManualProp) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": prop.prop_id,
        "kind_id": prop.kind_id,
        "x": prop.x,
        "y": prop.y,
        "yaw_degrees": prop.yaw_degrees,
        "variant": prop.variant,
        "z_offset_hu": prop.z_offset_hu,
    }
    if prop.model_path is not None:
        data["model_path"] = prop.model_path
    if prop.model_id is not None:
        data["model_id"] = prop.model_id
    if not is_identity_scale(prop.scale):
        data["scale"] = round(float(prop.scale), 4)
    return data


def project_to_dict(state: ProjectState) -> dict[str, Any]:
    """Return the explicit JSON-compatible representation of a valid state."""

    ensure_valid(state)
    return {
        "format": FORMAT_NAME,
        "schema_version": state.schema_version,
        "map_name": state.map_name,
        "map_width_hu": state.map_width_hu,
        "map_height_hu": state.map_height_hu,
        "seed": state.seed,
        "border_style": state.border_style.value,
        "starting_tickets": state.starting_tickets,
        "starting_resources": state.starting_resources,
        **(
            {"export_disp_power": state.export_disp_power}
            if state.export_disp_power is not None
            else {}
        ),
        **(
            {"export_tile_width_hu": state.export_tile_width_hu}
            if abs(float(state.export_tile_width_hu) - ProjectState.export_tile_width_hu) > 1e-9
            else {}
        ),
        **(
            {"export_brush_depth_hu": state.export_brush_depth_hu}
            if abs(float(state.export_brush_depth_hu) - ProjectState.export_brush_depth_hu) > 1e-9
            else {}
        ),
        **(
            {"export_z_offset_hu": float(state.export_z_offset_hu)}
            if abs(float(state.export_z_offset_hu) - ProjectState.export_z_offset_hu) > 1e-9
            else {}
        ),
        **(
            {"enable_terrain_vis_blockers": state.enable_terrain_vis_blockers}
            if state.enable_terrain_vis_blockers is not ProjectState.enable_terrain_vis_blockers
            else {}
        ),
        **(
            {"map_config_text": state.map_config_text}
            if state.map_config_text != ProjectState.map_config_text
            else {}
        ),
        **(
            {"auto_cubemaps_enabled": state.auto_cubemaps_enabled}
            if state.auto_cubemaps_enabled is not ProjectState.auto_cubemaps_enabled
            else {}
        ),
        **(
            {"skybox_3d_enabled": state.skybox_3d_enabled}
            if state.skybox_3d_enabled is not ProjectState.skybox_3d_enabled
            else {}
        ),
        **(
            {"skybox_3d_ridge_scale": state.skybox_3d_ridge_scale}
            if abs(float(state.skybox_3d_ridge_scale) - ProjectState.skybox_3d_ridge_scale) > 1e-9
            else {}
        ),
        **(
            {"skybox_3d_inner_power": state.skybox_3d_inner_power}
            if state.skybox_3d_inner_power != ProjectState.skybox_3d_inner_power
            else {}
        ),
        **(
            {"symmetry_mode": state.symmetry_mode.value}
            if state.symmetry_mode is not SymmetryMode.OFF
            else {}
        ),
        **(
            {"default_height_variation_hu": float(state.default_height_variation_hu)}
            if abs(float(state.default_height_variation_hu)) > 1e-9
            else {}
        ),
        **(
            {"prop_category_models": state.prop_category_models.to_dict()}
            if not state.prop_category_models.is_empty()
            else {}
        ),
        **(
            {"allowed_spawn_models": state.allowed_spawn_models.to_dict()}
            if not state.allowed_spawn_models.is_default()
            else {}
        ),
        **(
            {"prop_catalog_version": int(state.prop_catalog_version)}
            if int(state.prop_catalog_version) != CURRENT_PROP_CATALOG_VERSION
            else {}
        ),
        "skybox": _skybox_to_dict(state.skybox),
        "textures": _textures_to_dict(state.textures),
        "bases": {
            "BE": _base_to_dict(state.be_base),
            "NF": _base_to_dict(state.nf_base),
        },
        "resources": [
            {
                "id": resource.resource_id,
                "x": resource.x,
                "y": resource.y,
                **(
                    {"value_multiplier": resource.value_multiplier}
                    if resource.value_multiplier != 1.0
                    else {}
                ),
                **(
                    {"barracks_spot": resource.barracks_spot}
                    if resource.barracks_spot is not None
                    else {}
                ),
                **(
                    {"base_height": resource.base_height}
                    if resource.base_height != 0.0
                    else {}
                ),
                **(
                    {"radius_hu": resource.radius_hu}
                    if resource.radius_hu is not None
                    else {}
                ),
            }
            for resource in state.resources
        ],
        "build_plots": [
            {
                "id": plot.plot_id,
                "x": plot.x,
                "y": plot.y,
                "radius_hu": plot.radius_hu,
                "faction": plot.faction.value if plot.faction is not None else None,
            }
            for plot in state.build_plots
        ],
        "manual_props": [_manual_prop_to_dict(prop) for prop in state.manual_props],
        "generated_prop_overrides": [
            {
                "source_id": item.source_id,
                "replacement": _manual_prop_to_dict(item.replacement) if item.replacement is not None else None,
            }
            for item in state.generated_prop_overrides
        ],
        **(
            {
                "starter_building_overrides": [
                    _starter_building_override_to_dict(item)
                    for item in state.starter_building_overrides
                ]
            }
            if state.starter_building_overrides
            else {}
        ),
        **(
            {"prop_zones": [_prop_zone_to_dict(zone) for zone in state.prop_zones]}
            if state.prop_zones
            else {}
        ),
        **(
            {"foliage_erase_strokes": [_foliage_erase_stroke_to_dict(stroke) for stroke in state.foliage_erase_strokes]}
            if state.foliage_erase_strokes
            else {}
        ),
        **(
            {"map_zones": [_map_zone_to_dict(zone) for zone in state.map_zones]}
            if state.map_zones
            else {}
        ),
        **(
            {"structures": [_structure_to_dict(item) for item in state.structures]}
            if state.structures
            else {}
        ),
        **(
            {"mprefab_definitions": [item.to_dict() for item in state.mprefab_definitions]}
            if state.mprefab_definitions
            else {}
        ),
        **(
            {"mprefab_instances": [item.to_dict() for item in state.mprefab_instances]}
            if state.mprefab_instances
            else {}
        ),
        **(
            {"convex_brushes": [item.to_dict() for item in state.convex_brushes]}
            if state.convex_brushes
            else {}
        ),
        **(
            {"brush_entities": [item.to_dict() for item in state.brush_entities]}
            if state.brush_entities
            else {}
        ),
        **(
            {"added_entities": [item.to_dict() for item in state.added_entities]}
            if state.added_entities
            else {}
        ),
        "junctions": [
            {
                "id": junction.junction_id,
                "x": junction.x,
                "y": junction.y,
                **(
                    {"base_height": junction.base_height}
                    if junction.base_height != 0.0
                    else {}
                ),
                **(
                    {"radius": junction.radius}
                    if junction.radius is not None
                    else {}
                ),
                **(
                    {"height_variation": junction.height_variation}
                    if junction.height_variation != 0.0
                    else {}
                ),
                **(
                    {"prop_tree_multiplier": junction.prop_tree_multiplier}
                    if abs(float(junction.prop_tree_multiplier) - 1.0) > 1e-9
                    else {}
                ),
                **(
                    {"prop_rock_multiplier": junction.prop_rock_multiplier}
                    if abs(float(junction.prop_rock_multiplier) - 1.0) > 1e-9
                    else {}
                ),
                **(
                    {"prop_bush_multiplier": junction.prop_bush_multiplier}
                    if abs(float(junction.prop_bush_multiplier) - 1.0) > 1e-9
                    else {}
                ),
                **(
                    {"floor_undulation_hu": junction.floor_undulation_hu}
                    if junction.floor_undulation_hu is not None
                    else {}
                ),
            }
            for junction in state.junctions
        ],
        "routes": [
            {
                "id": route.route_id,
                "route_type": route.route_type.value,
                "points": [{"x": point.x, "y": point.y} for point in route.points],
                "width_hu": route.width_hu,
                "start_endpoint": _endpoint_to_dict(route.start_endpoint),
                "end_endpoint": _endpoint_to_dict(route.end_endpoint),
                **(
                    {"control_points": [{"x": pt.x, "y": pt.y} for pt in route.control_points]}
                    if route.control_points is not None
                    else {}
                ),
                **(
                    {"height_variation": route.height_variation}
                    if route.height_variation != 0.0
                    else {}
                ),
                **(
                    {"prop_tree_multiplier": route.prop_tree_multiplier}
                    if abs(float(route.prop_tree_multiplier) - 1.0) > 1e-9
                    else {}
                ),
                **(
                    {"prop_rock_multiplier": route.prop_rock_multiplier}
                    if abs(float(route.prop_rock_multiplier) - 1.0) > 1e-9
                    else {}
                ),
                **(
                    {"prop_bush_multiplier": route.prop_bush_multiplier}
                    if abs(float(route.prop_bush_multiplier) - 1.0) > 1e-9
                    else {}
                ),
                **(
                    {"floor_undulation_hu": route.floor_undulation_hu}
                    if route.floor_undulation_hu is not None
                    else {}
                ),
            }
            for route in state.routes
        ],
        "terrain_settings": {
            "style": state.terrain_settings.style.value,
            "terrain_height_hu": state.terrain_settings.terrain_height_hu,
            "wall_shape": state.terrain_settings.wall_shape.value,
            "variation": state.terrain_settings.variation.value,
            "default_route_width_hu": state.terrain_settings.default_route_width_hu,
            "side_route_width_hu": state.terrain_settings.side_route_width_hu,
            "route_ramp_max_slope_deg": state.terrain_settings.route_ramp_max_slope_deg,
            "heightmap_path": state.terrain_settings.heightmap_path,
            "heightmap_min_hu": state.terrain_settings.heightmap_min_hu,
            "heightmap_max_hu": state.terrain_settings.heightmap_max_hu,
            **(
                {"heightmap_blend": state.terrain_settings.heightmap_blend}
                if abs(float(state.terrain_settings.heightmap_blend) - 1.0) > 1e-9
                else {}
            ),
            **(
                {"water_level_hu": state.terrain_settings.water_level_hu}
                if state.terrain_settings.water_level_hu is not None
                else {}
            ),
            "base_pad_radius_hu": state.terrain_settings.base_pad_radius_hu,
            "resource_pad_radius_hu": state.terrain_settings.resource_pad_radius_hu,
            "resource_barracks_pad_radius_hu": state.terrain_settings.resource_barracks_pad_radius_hu,
            "floor_relief_hu": state.terrain_settings.floor_relief_hu,
            "floor_relief_wavelength_hu": state.terrain_settings.floor_relief_wavelength_hu,
            "floor_detail_hu": state.terrain_settings.floor_detail_hu,
            "slope_irregularity_hu": state.terrain_settings.slope_irregularity_hu,
            "smoothing_sigma_hu": state.terrain_settings.smoothing_sigma_hu,
            "junction_basin_radius_hu": state.terrain_settings.junction_basin_radius_hu,
            "route_path_width_hu": state.terrain_settings.route_path_width_hu,
            "wall_roughness_hu": state.terrain_settings.wall_roughness_hu,
            "floor_hills_hu": state.terrain_settings.floor_hills_hu,
            "cover_density": state.terrain_settings.cover_density,
            "tree_amount": state.terrain_settings.tree_amount,
            "bush_amount": state.terrain_settings.bush_amount,
            "rock_amount": state.terrain_settings.rock_amount,
            "field_tree_amount": state.terrain_settings.field_tree_amount,
            "route_path_jitter_hu": state.terrain_settings.route_path_jitter_hu,
            "edge_ridge_hu": state.terrain_settings.edge_ridge_hu,
            "route_track_width_hu": state.terrain_settings.route_track_width_hu,
            "ground_patch_strength": state.terrain_settings.ground_patch_strength,
            "wall_terrace_hu": state.terrain_settings.wall_terrace_hu,
            "wall_erosion_hu": state.terrain_settings.wall_erosion_hu,
            **(
                {"geology_profile": state.terrain_settings.geology_profile}
                if state.terrain_settings.geology_profile not in ("", "default")
                else {}
            ),
            "walkability_mode": state.terrain_settings.walkability_mode.value,
            "walkability_overrides": [
                {"x": x, "y": y, "walkable": walkable}
                for x, y, walkable in state.terrain_settings.walkability_overrides
            ],
            **(
                {
                    "walkability_brush_strokes": [
                        {
                            "blocked": stroke.blocked,
                            "points": [{"x": pt.x, "y": pt.y} for pt in stroke.points],
                            "radius_hu": stroke.radius_hu,
                            **({"raise_terrain": True} if stroke.raise_terrain else {}),
                        }
                        for stroke in state.terrain_settings.walkability_brush_strokes
                    ]
                }
                if state.terrain_settings.walkability_brush_strokes
                else {}
            ),
            "sculpt_strokes": [
                {
                    "kind": stroke.kind.value,
                    "points": [{"x": pt.x, "y": pt.y} for pt in stroke.points],
                    "radius_hu": stroke.radius_hu,
                    "strength": stroke.strength,
                    "target_height_hu": stroke.target_height_hu,
                    **(
                        {"falloff": stroke.falloff.value}
                        if stroke.falloff is not SculptFalloff.SOFT
                        else {}
                    ),
                }
                for stroke in state.terrain_settings.sculpt_strokes
            ],
            **(
                {
                    "brush_foundations": [
                        spec.to_dict() for spec in state.terrain_settings.brush_foundations  # type: ignore[attr-defined]
                    ]
                }
                if state.terrain_settings.brush_foundations
                else {}
            ),
        },
        "terrain_analysis_settings": {
            "max_slope_degrees": state.terrain_analysis_settings.max_slope_degrees,
            "sampling_spacing_hu": state.terrain_analysis_settings.sampling_spacing_hu,
        },
        "minimap_settings": {
            "output_width_px": state.minimap_width_px,
            "output_height_px": state.minimap_height_px,
        },
        "terrain_result": _terrain_to_dict(state.terrain_result),
    }


def serialize_project(state: ProjectState) -> str:
    """Serialize a valid state to canonical, human-readable-independent JSON."""

    return json.dumps(
        project_to_dict(state),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ) + "\n"


def _parse_base(value: Any, faction: Faction, path: str) -> Base | None:
    if value is None:
        return None
    raw = _mapping(value, path)
    raw_faction = _enum(_required(raw, "faction", path), Faction, f"{path}.faction")
    if raw_faction is not faction:
        raise SerializationError("base_role_mismatch", f"expected {faction.value}", f"{path}.faction")
    auto_height = raw.get("auto_height", True)
    if not isinstance(auto_height, bool):
        raise SerializationError("invalid_type", "auto_height must be a boolean", f"{path}.auto_height")
    return Base(
        faction=raw_faction,
        x=_required(raw, "x", path),
        y=_required(raw, "y", path),
        base_height=raw.get("base_height", 0.0),
        auto_height=auto_height,
        radius_hu=raw.get("radius_hu"),
    )


def _parse_resource(value: Any, path: str) -> Resource:
    raw = _mapping(value, path)
    return Resource(
        resource_id=_required(raw, "id", path),
        x=_required(raw, "x", path),
        y=_required(raw, "y", path),
        value_multiplier=raw.get("value_multiplier", 1.0),
        barracks_spot=raw.get("barracks_spot"),
        base_height=raw.get("base_height", 0.0),
        radius_hu=raw.get("radius_hu"),
    )


def _parse_build_plot(value: Any, path: str) -> BuildPlot:
    raw = _mapping(value, path)
    faction = raw.get("faction")
    try:
        parsed = Faction(faction) if faction is not None else None
    except ValueError as error:
        raise SerializationError("invalid_faction", f"unknown faction {faction!r}", path) from error
    return BuildPlot(
        plot_id=_required(raw, "id", path),
        x=_required(raw, "x", path),
        y=_required(raw, "y", path),
        radius_hu=_required(raw, "radius_hu", path),
        faction=parsed,
    )


def _parse_manual_prop(value: Any, path: str) -> ManualProp:
    raw = _mapping(value, path)
    model_path = raw.get("model_path")
    if model_path is not None and not isinstance(model_path, str):
        raise SerializationError("invalid_type", "model_path must be a string or null", f"{path}.model_path")
    model_id = raw.get("model_id")
    if model_id is not None and not isinstance(model_id, str):
        raise SerializationError("invalid_type", "model_id must be a string or null", f"{path}.model_id")
    return ManualProp(
        prop_id=_required(raw, "id", path),
        kind_id=_required(raw, "kind_id", path),
        x=_required(raw, "x", path),
        y=_required(raw, "y", path),
        yaw_degrees=raw.get("yaw_degrees", 0.0),
        variant=raw.get("variant", 0),
        z_offset_hu=raw.get("z_offset_hu", 0.0),
        model_path=model_path,
        model_id=model_id,
        scale=raw.get("scale", 1.0),
    )


def _starter_building_override_to_dict(item: StarterBuildingOverride) -> dict[str, Any]:
    out: dict[str, Any] = {
        "faction": item.faction.value,
        "kind": item.kind.value,
    }
    if item.x is not None:
        out["x"] = item.x
    if item.y is not None:
        out["y"] = item.y
    if item.yaw_degrees is not None:
        out["yaw_degrees"] = item.yaw_degrees
    if abs(float(item.z_offset_hu)) > 1e-9:
        out["z_offset_hu"] = item.z_offset_hu
    if item.deleted:
        out["deleted"] = True
    return out


def _parse_starter_building_override(value: Any, path: str) -> StarterBuildingOverride:
    raw = _mapping(value, path)
    faction = _enum(_required(raw, "faction", path), Faction, f"{path}.faction")
    kind = _enum(_required(raw, "kind", path), StarterBuildingKind, f"{path}.kind")
    return StarterBuildingOverride(
        faction=faction,
        kind=kind,
        x=raw.get("x"),
        y=raw.get("y"),
        yaw_degrees=raw.get("yaw_degrees"),
        z_offset_hu=raw.get("z_offset_hu", 0.0),
        deleted=bool(raw.get("deleted", False)),
    )


def _parse_mprefab_definition(value: Any, path: str) -> MprefabDefinition:
    raw = _mapping(value, path)
    try:
        return MprefabDefinition.from_dict(raw)
    except (KeyError, TypeError, ValueError) as exc:
        raise SerializationError("invalid_mprefab_definition", str(exc), path) from exc


def _parse_mprefab_instance(value: Any, path: str) -> MprefabInstance:
    raw = _mapping(value, path)
    try:
        return MprefabInstance.from_dict(raw)
    except (KeyError, TypeError, ValueError) as exc:
        raise SerializationError("invalid_mprefab_instance", str(exc), path) from exc


def _parse_generated_prop_override(value: Any, path: str) -> GeneratedPropOverride:
    raw = _mapping(value, path)
    replacement_raw = _required(raw, "replacement", path)
    replacement = None if replacement_raw is None else _parse_manual_prop(replacement_raw, f"{path}.replacement")
    return GeneratedPropOverride(_required(raw, "source_id", path), replacement)


def _parse_junction(value: Any, path: str) -> Junction:
    raw = _mapping(value, path)
    return Junction(
        junction_id=_required(raw, "id", path),
        x=_required(raw, "x", path),
        y=_required(raw, "y", path),
        base_height=raw.get("base_height", 0.0),
        radius=raw.get("radius"),
        height_variation=raw.get("height_variation", 0.0),
        prop_tree_multiplier=raw.get("prop_tree_multiplier", 1.0),
        prop_rock_multiplier=raw.get("prop_rock_multiplier", 1.0),
        prop_bush_multiplier=raw.get("prop_bush_multiplier", 1.0),
        floor_undulation_hu=raw.get("floor_undulation_hu"),
    )


def _parse_prop_category_models(value: Any, path: str) -> PropCategoryModels:
    if value is None:
        return PropCategoryModels()
    raw = _mapping(value, path)
    unknown = sorted(set(raw.keys()) - set(PROP_CATEGORY_KEYS))
    if unknown:
        raise SerializationError("unknown_prop_category", f"unsupported prop category {unknown[0]!r}", f"{path}.{unknown[0]}")
    parsed: dict[str, tuple[str, ...]] = {}
    for key in PROP_CATEGORY_KEYS:
        if key not in raw or raw[key] is None:
            parsed[key] = ()
            continue
        items = _list(raw[key], f"{path}.{key}")
        for idx, item in enumerate(items):
            if not isinstance(item, str):
                raise SerializationError("invalid_type", "model path must be a string", f"{path}.{key}[{idx}]")
        parsed[key] = tuple(items)
    return PropCategoryModels(**parsed)


def _parse_allowed_spawn_models(value: Any, path: str) -> AllowedSpawnModels:
    if value is None:
        return AllowedSpawnModels()
    raw = _mapping(value, path)
    unknown = sorted(set(raw.keys()) - set(ALLOWED_SPAWN_PROP_KINDS))
    if unknown:
        raise SerializationError(
            "unknown_prop_kind",
            f"unsupported allowed spawn prop kind {unknown[0]!r}",
            f"{path}.{unknown[0]}",
        )
    parsed: dict[str, tuple[str, ...] | None] = {}
    for key in ALLOWED_SPAWN_PROP_KINDS:
        if key not in raw or raw[key] is None:
            parsed[key] = None
            continue
        items = _list(raw[key], f"{path}.{key}")
        for idx, item in enumerate(items):
            if not isinstance(item, str):
                raise SerializationError("invalid_type", "model identifier must be a string", f"{path}.{key}[{idx}]")
        parsed[key] = tuple(items)
    return AllowedSpawnModels(**parsed)


def _parse_endpoint(value: Any, path: str) -> RouteEndpoint | None:
    if value is None:
        return None
    raw = _mapping(value, path)
    return RouteEndpoint(
        kind=_enum(_required(raw, "kind", path), EndpointKind, f"{path}.kind"),
        node_id=_required(raw, "id", path),
    )


def _parse_route(value: Any, path: str, *, endpoints_required: bool) -> Route:
    raw = _mapping(value, path)
    raw_points = _list(_required(raw, "points", path), f"{path}.points")
    points = []
    for index, point_value in enumerate(raw_points):
        point_path = f"{path}.points[{index}]"
        point = _mapping(point_value, point_path)
        points.append(Point2D(x=_required(point, "x", point_path), y=_required(point, "y", point_path)))
    control_points: tuple[Point2D, ...] | None = None
    if raw.get("control_points") is not None:
        raw_cps = _list(raw["control_points"], f"{path}.control_points")
        parsed_cps = []
        for index, cp_value in enumerate(raw_cps):
            cp_path = f"{path}.control_points[{index}]"
            cp = _mapping(cp_value, cp_path)
            parsed_cps.append(Point2D(x=_required(cp, "x", cp_path), y=_required(cp, "y", cp_path)))
        control_points = tuple(parsed_cps)
    return Route(
        route_id=_required(raw, "id", path),
        route_type=_enum(_required(raw, "route_type", path), RouteType, f"{path}.route_type"),
        points=tuple(points),
        width_hu=_required(raw, "width_hu", path),
        start_endpoint=(
            _parse_endpoint(_required(raw, "start_endpoint", path), f"{path}.start_endpoint")
            if endpoints_required or "start_endpoint" in raw
            else None
        ),
        end_endpoint=(
            _parse_endpoint(_required(raw, "end_endpoint", path), f"{path}.end_endpoint")
            if endpoints_required or "end_endpoint" in raw
            else None
        ),
        control_points=control_points,
        height_variation=raw.get("height_variation", 0.0),
        prop_tree_multiplier=raw.get("prop_tree_multiplier", 1.0),
        prop_rock_multiplier=raw.get("prop_rock_multiplier", 1.0),
        prop_bush_multiplier=raw.get("prop_bush_multiplier", 1.0),
        floor_undulation_hu=raw.get("floor_undulation_hu"),
    )


def _parse_terrain_settings(value: Any, path: str) -> TerrainSettings:
    raw = _mapping(value, path)
    return TerrainSettings(
        style=_enum(_required(raw, "style", path), TerrainStyle, f"{path}.style"),
        terrain_height_hu=_required(raw, "terrain_height_hu", path),
        wall_shape=_enum(_required(raw, "wall_shape", path), WallShape, f"{path}.wall_shape"),
        variation=_enum(_required(raw, "variation", path), TerrainVariation, f"{path}.variation"),
        default_route_width_hu=_required(raw, "default_route_width_hu", path),
        side_route_width_hu=raw.get("side_route_width_hu"),
        route_ramp_max_slope_deg=raw.get("route_ramp_max_slope_deg"),
        heightmap_path=raw.get("heightmap_path"),
        heightmap_min_hu=raw.get("heightmap_min_hu"),
        heightmap_max_hu=raw.get("heightmap_max_hu"),
        heightmap_blend=raw.get("heightmap_blend", 1.0),
        water_level_hu=raw.get("water_level_hu"),
        base_pad_radius_hu=raw.get("base_pad_radius_hu"),
        resource_pad_radius_hu=raw.get("resource_pad_radius_hu"),
        resource_barracks_pad_radius_hu=raw.get("resource_barracks_pad_radius_hu"),
        floor_relief_hu=raw.get("floor_relief_hu", 0.0),
        floor_relief_wavelength_hu=raw.get("floor_relief_wavelength_hu", 2560.0),
        floor_detail_hu=raw.get("floor_detail_hu", 0.0),
        slope_irregularity_hu=raw.get("slope_irregularity_hu", 0.0),
        smoothing_sigma_hu=raw.get("smoothing_sigma_hu", 0.0),
        junction_basin_radius_hu=raw.get("junction_basin_radius_hu", 0.0),
        route_path_width_hu=raw.get("route_path_width_hu", 0.0),
        wall_roughness_hu=raw.get("wall_roughness_hu", 0.0),
        floor_hills_hu=raw.get("floor_hills_hu", 0.0),
        cover_density=raw.get("cover_density", 0.0),
        tree_amount=raw.get("tree_amount", 1.0),
        bush_amount=raw.get("bush_amount", 1.0),
        rock_amount=raw.get("rock_amount", 1.0),
        field_tree_amount=raw.get("field_tree_amount", 0.5),
        route_path_jitter_hu=raw.get("route_path_jitter_hu", 0.0),
        edge_ridge_hu=raw.get("edge_ridge_hu", 0.0),
        route_track_width_hu=raw.get("route_track_width_hu", 0.0),
        ground_patch_strength=raw.get("ground_patch_strength", 0.0),
        wall_terrace_hu=raw.get("wall_terrace_hu", 0.0),
        wall_erosion_hu=raw.get("wall_erosion_hu", 0.0),
        # D-103: projects saved before walkability zones keep their terrain.
        walkability_mode=_enum(raw.get("walkability_mode", "OFF"), WalkabilityMode, f"{path}.walkability_mode"),
        walkability_overrides=tuple(
            _parse_walkability_override(item, f"{path}.walkability_overrides[{index}]")
            for index, item in enumerate(_list(raw.get("walkability_overrides", []), f"{path}.walkability_overrides"))
        ),
        walkability_brush_strokes=tuple(
            _parse_walkability_brush_stroke(item, f"{path}.walkability_brush_strokes[{index}]")
            for index, item in enumerate(
                _list(raw.get("walkability_brush_strokes", []), f"{path}.walkability_brush_strokes")
            )
        ),
        sculpt_strokes=tuple(
            _parse_sculpt_stroke(item, f"{path}.sculpt_strokes[{index}]")
            for index, item in enumerate(_list(raw.get("sculpt_strokes", []), f"{path}.sculpt_strokes"))
        ),
        brush_foundations=_parse_brush_foundations(raw.get("brush_foundations"), f"{path}.brush_foundations"),
        geology_profile=str(raw.get("geology_profile", "default") or "default"),
    )


def _parse_brush_foundations(value: Any, path: str) -> tuple[object, ...]:
    if value is None:
        return ()
    from .brush_auto_foundation import BrushFoundationSpec

    items = _list(value, path)
    return tuple(BrushFoundationSpec.from_dict(_mapping(item, f"{path}[{idx}]")) for idx, item in enumerate(items))


def _parse_sculpt_stroke(value: Any, path: str) -> SculptStroke:
    raw = _mapping(value, path)
    pts_raw = _list(_required(raw, "points", path), f"{path}.points")
    points = tuple(
        Point2D(
            x=_required(_mapping(pt, f"{path}.points[{idx}]"), "x", f"{path}.points[{idx}]"),
            y=_required(_mapping(pt, f"{path}.points[{idx}]"), "y", f"{path}.points[{idx}]"),
        )
        for idx, pt in enumerate(pts_raw)
    )
    return SculptStroke(
        kind=_enum(_required(raw, "kind", path), SculptKind, f"{path}.kind"),
        points=points,
        radius_hu=_required(raw, "radius_hu", path),
        strength=_required(raw, "strength", path),
        target_height_hu=raw.get("target_height_hu"),
        falloff=_enum(raw.get("falloff", SculptFalloff.SOFT.value), SculptFalloff, f"{path}.falloff"),
    )


def _parse_walkability_brush_stroke(value: Any, path: str) -> WalkabilityBrushStroke:
    raw = _mapping(value, path)
    blocked = _required(raw, "blocked", path)
    if not isinstance(blocked, bool):
        raise SerializationError("invalid_type", "blocked must be a boolean", f"{path}.blocked")
    pts_raw = _list(_required(raw, "points", path), f"{path}.points")
    points = tuple(
        Point2D(
            x=_required(_mapping(pt, f"{path}.points[{idx}]"), "x", f"{path}.points[{idx}]"),
            y=_required(_mapping(pt, f"{path}.points[{idx}]"), "y", f"{path}.points[{idx}]"),
        )
        for idx, pt in enumerate(pts_raw)
    )
    raise_terrain = raw.get("raise_terrain", False)
    if not isinstance(raise_terrain, bool):
        raise SerializationError("invalid_type", "raise_terrain must be a boolean", f"{path}.raise_terrain")
    return WalkabilityBrushStroke(
        blocked=blocked,
        points=points,
        radius_hu=_required(raw, "radius_hu", path),
        raise_terrain=raise_terrain,
    )


def _parse_walkability_override(value: Any, path: str) -> tuple[float, float, bool]:
    raw = _mapping(value, path)
    walkable = _required(raw, "walkable", path)
    if not isinstance(walkable, bool):
        raise SerializationError("invalid_type", "walkable must be a boolean", f"{path}.walkable")
    return (_required(raw, "x", path), _required(raw, "y", path), walkable)


def _parse_terrain_analysis_settings(value: Any, path: str) -> TerrainAnalysisSettings:
    raw = _mapping(value, path)
    return TerrainAnalysisSettings(
        max_slope_degrees=raw.get("max_slope_degrees"),
        sampling_spacing_hu=raw.get("sampling_spacing_hu"),
    )


def _parse_terrain(value: Any, path: str) -> TerrainResult | None:
    if value is None:
        return None
    raw = _mapping(value, path)
    field_raw = _mapping(_required(raw, "heightfield", path), f"{path}.heightfield")
    values_raw = _list(_required(field_raw, "values", f"{path}.heightfield"), f"{path}.heightfield.values")
    try:
        values = np.asarray(values_raw, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise SerializationError("invalid_type", "terrain values must be a numeric 2-D array", f"{path}.heightfield.values") from error
    try:
        field = HeightField(
            values=values,
            world_width_hu=_required(field_raw, "world_width_hu", f"{path}.heightfield"),
            world_height_hu=_required(field_raw, "world_height_hu", f"{path}.heightfield"),
        )
    except (TypeError, ValueError) as error:
        raise SerializationError("invalid_terrain_result", str(error), path) from error
    metadata_raw = _mapping(_required(raw, "metadata", path), f"{path}.metadata")
    route_ids_raw = _list(metadata_raw.get("route_ids", []), f"{path}.metadata.route_ids")
    if not all(isinstance(route_id, str) for route_id in route_ids_raw):
        raise SerializationError("invalid_type", "route_ids must contain strings", f"{path}.metadata.route_ids")
    water_level_raw = metadata_raw.get("water_level_hu")
    if water_level_raw is not None and (isinstance(water_level_raw, bool) or not isinstance(water_level_raw, (int, float))):
        raise SerializationError("invalid_type", "water_level_hu must be a number or null", f"{path}.metadata.water_level_hu")
    open_edges_raw = _list(metadata_raw.get("open_water_edges", []), f"{path}.metadata.open_water_edges")
    if not all(isinstance(edge, str) for edge in open_edges_raw):
        raise SerializationError("invalid_type", "open_water_edges must contain strings", f"{path}.metadata.open_water_edges")
    try:
        return TerrainResult(
            heightfield=field,
            style=_enum(_required(raw, "style", path), TerrainStyle, f"{path}.style"),
            metadata=TerrainMetadata(
                min_height_hu=_required(metadata_raw, "min_height_hu", f"{path}.metadata"),
                max_height_hu=_required(metadata_raw, "max_height_hu", f"{path}.metadata"),
                route_ids=tuple(route_ids_raw),
                water_level_hu=None if water_level_raw is None else float(water_level_raw),
                open_water_edges=tuple(open_edges_raw),
            ),
        )
    except (TypeError, ValueError) as error:
        raise SerializationError("invalid_terrain_result", str(error), path) from error


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant {value!r}")


def _deserialize_added_entities(raw_items: object) -> tuple[object, ...]:
    items = _list(raw_items, "added_entities")
    if not items:
        return ()
    from .scene.overlay_types import AddedEntity

    return tuple(
        AddedEntity.from_dict(_mapping(value, f"added_entities[{index}]"))
        for index, value in enumerate(items)
    )


def project_from_dict(payload: object) -> ProjectState:
    """Parse and validate a JSON-compatible project dictionary."""

    raw = _mapping(payload, "project")
    if _required(raw, "format", "project") != FORMAT_NAME:
        raise SerializationError("unsupported_format", f"expected {FORMAT_NAME!r}", "format")
    schema_version = _required(raw, "schema_version", "project")
    if not isinstance(schema_version, int) or isinstance(schema_version, bool):
        raise SerializationError("invalid_type", "schema_version must be an integer", "schema_version")
    if schema_version not in {LEGACY_SCHEMA_VERSION, TOPOLOGY_SCHEMA_VERSION, CURRENT_SCHEMA_VERSION}:
        raise SerializationError(
            "unsupported_schema_version",
            f"supported version is {CURRENT_SCHEMA_VERSION}",
            "schema_version",
        )
    bases = _mapping(_required(raw, "bases", "project"), "bases")
    resources_raw = _list(_required(raw, "resources", "project"), "resources")
    routes_raw = _list(_required(raw, "routes", "project"), "routes")
    junctions_raw = _list(
        _required(raw, "junctions", "project")
        if schema_version >= TOPOLOGY_SCHEMA_VERSION
        else raw.get("junctions", []),
        "junctions",
    )
    resources = tuple(_parse_resource(value, f"resources[{index}]") for index, value in enumerate(resources_raw))
    routes = tuple(
        _parse_route(
            value,
            f"routes[{index}]",
            endpoints_required=schema_version >= TOPOLOGY_SCHEMA_VERSION,
        )
        for index, value in enumerate(routes_raw)
    )
    junctions = tuple(_parse_junction(value, f"junctions[{index}]") for index, value in enumerate(junctions_raw))
    analysis_settings = (
        _parse_terrain_analysis_settings(raw["terrain_analysis_settings"], "terrain_analysis_settings")
        if "terrain_analysis_settings" in raw
        else TerrainAnalysisSettings(max_slope_degrees=45.0)
    )
    minimap_raw = _mapping(raw.get("minimap_settings", {}), "minimap_settings")
    raw_sky3d_power = raw.get("skybox_3d_inner_power", ProjectState.skybox_3d_inner_power)
    if isinstance(raw_sky3d_power, int) and not isinstance(raw_sky3d_power, bool) and raw_sky3d_power == 4:
        raw_sky3d_power = 3
    state = ProjectState(
        map_name=_required(raw, "map_name", "project"),
        map_width_hu=_required(raw, "map_width_hu", "project"),
        map_height_hu=_required(raw, "map_height_hu", "project"),
        seed=_required(raw, "seed", "project"),
        starting_tickets=raw.get("starting_tickets", ProjectState.starting_tickets),
        starting_resources=raw.get("starting_resources", ProjectState.starting_resources),
        export_disp_power=raw.get("export_disp_power", ProjectState.export_disp_power),
        export_tile_width_hu=raw.get("export_tile_width_hu", ProjectState.export_tile_width_hu),
        export_brush_depth_hu=raw.get("export_brush_depth_hu", ProjectState.export_brush_depth_hu),
        export_z_offset_hu=raw.get("export_z_offset_hu", ProjectState.export_z_offset_hu),
        enable_terrain_vis_blockers=raw.get("enable_terrain_vis_blockers", ProjectState.enable_terrain_vis_blockers),
        map_config_text=raw.get("map_config_text", ProjectState.map_config_text),
        auto_cubemaps_enabled=raw.get("auto_cubemaps_enabled", ProjectState.auto_cubemaps_enabled),
        skybox_3d_enabled=raw.get("skybox_3d_enabled", ProjectState.skybox_3d_enabled),
        skybox_3d_ridge_scale=raw.get("skybox_3d_ridge_scale", ProjectState.skybox_3d_ridge_scale),
        skybox_3d_inner_power=raw_sky3d_power,
        symmetry_mode=_enum(raw.get("symmetry_mode", SymmetryMode.OFF.value), SymmetryMode, "symmetry_mode"),
        default_height_variation_hu=raw.get("default_height_variation_hu", ProjectState.default_height_variation_hu),
        prop_category_models=_parse_prop_category_models(raw.get("prop_category_models"), "prop_category_models"),
        allowed_spawn_models=_parse_allowed_spawn_models(raw.get("allowed_spawn_models"), "allowed_spawn_models"),
        prop_catalog_version=raw.get("prop_catalog_version", CURRENT_PROP_CATALOG_VERSION),
        border_style=_enum(raw.get("border_style", BorderStyle.ROCK_EDGE.value), BorderStyle, "border_style"),
        be_base=_parse_base(_required(bases, "BE", "bases"), Faction.BE, "bases.BE"),
        nf_base=_parse_base(_required(bases, "NF", "bases"), Faction.NF, "bases.NF"),
        resources=resources,
        junctions=junctions,
        build_plots=tuple(
            _parse_build_plot(value, f"build_plots[{index}]")
            for index, value in enumerate(_list(raw.get("build_plots", []), "build_plots"))
        ),
        manual_props=tuple(
            _parse_manual_prop(value, f"manual_props[{index}]")
            for index, value in enumerate(_list(raw.get("manual_props", []), "manual_props"))
        ),
        generated_prop_overrides=tuple(
            _parse_generated_prop_override(value, f"generated_prop_overrides[{index}]")
            for index, value in enumerate(_list(raw.get("generated_prop_overrides", []), "generated_prop_overrides"))
        ),
        starter_building_overrides=tuple(
            _parse_starter_building_override(value, f"starter_building_overrides[{index}]")
            for index, value in enumerate(_list(raw.get("starter_building_overrides", []), "starter_building_overrides"))
        ),
        prop_zones=tuple(
            _parse_prop_zone(value, f"prop_zones[{index}]")
            for index, value in enumerate(_list(raw.get("prop_zones", []), "prop_zones"))
        ),
        foliage_erase_strokes=tuple(
            _parse_foliage_erase_stroke(value, f"foliage_erase_strokes[{index}]")
            for index, value in enumerate(_list(raw.get("foliage_erase_strokes", []), "foliage_erase_strokes"))
        ),
        map_zones=tuple(
            _parse_map_zone(value, f"map_zones[{index}]")
            for index, value in enumerate(_list(raw.get("map_zones", []), "map_zones"))
        ),
        structures=tuple(
            _parse_structure(value, f"structures[{index}]")
            for index, value in enumerate(_list(raw.get("structures", []), "structures"))
        ),
        mprefab_definitions=tuple(
            _parse_mprefab_definition(value, f"mprefab_definitions[{index}]")
            for index, value in enumerate(_list(raw.get("mprefab_definitions", []), "mprefab_definitions"))
        ),
        mprefab_instances=tuple(
            _parse_mprefab_instance(value, f"mprefab_instances[{index}]")
            for index, value in enumerate(_list(raw.get("mprefab_instances", []), "mprefab_instances"))
        ),
        convex_brushes=tuple(
            ConvexBrush.from_dict(_mapping(value, f"convex_brushes[{index}]"))
            for index, value in enumerate(_list(raw.get("convex_brushes", []), "convex_brushes"))
        ),
        brush_entities=tuple(
            BrushEntityRecord.from_dict(_mapping(value, f"brush_entities[{index}]"))
            for index, value in enumerate(_list(raw.get("brush_entities", []), "brush_entities"))
        ),
        added_entities=_deserialize_added_entities(raw.get("added_entities", [])),
        routes=routes,
        terrain_settings=_parse_terrain_settings(
            _required(raw, "terrain_settings", "project"), "terrain_settings"
        ),
        schema_version=CURRENT_SCHEMA_VERSION,
        terrain_result=_parse_terrain(raw.get("terrain_result"), "terrain_result"),
        terrain_analysis_settings=analysis_settings,
        minimap_width_px=minimap_raw.get("output_width_px", 512),
        minimap_height_px=minimap_raw.get("output_height_px", 512),
        skybox=_parse_skybox(raw.get("skybox"), "skybox"),
        textures=_parse_textures(raw.get("textures"), "textures"),
    )
    try:
        return ensure_valid(state)
    except StateValidationError as error:
        raise SerializationError(
            "invalid_project_state",
            "project contains invalid state data",
            "project",
            issues=error.issues,
        ) from error


def deserialize_project(data: str) -> ProjectState:
    """Deserialize JSON and reject malformed or unsupported input explicitly."""

    if not isinstance(data, str):
        raise SerializationError("invalid_input", "expected a JSON string")
    try:
        payload = json.loads(data, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError) as error:
        raise SerializationError("malformed_json", "input is not valid standard JSON") from error
    return project_from_dict(payload)


def save_project(state: ProjectState, path: str | os.PathLike[str]) -> None:
    """Atomically write a project file, preserving a valid existing target on failure."""

    from .atomic_io import atomic_replace

    serialized = serialize_project(state)
    target = Path(path)
    temporary_path: str | None = None
    try:
        file_descriptor, temporary_path = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
        )
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        atomic_replace(temporary_path, target)
        temporary_path = None
    except OSError as error:
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except OSError as cleanup_error:
                raise SerializationError(
                    "save_failed",
                    f"could not save project and temporary cleanup failed: {cleanup_error}",
                    str(target),
                ) from error
        raise SerializationError("save_failed", f"could not save project: {error}", str(target)) from error


def load_project(path: str | os.PathLike[str]) -> ProjectState:
    """Read and deserialize a project file."""

    target = Path(path)
    try:
        data = target.read_text(encoding="utf-8")
    except OSError as error:
        raise SerializationError("read_failed", f"could not read project: {error}", str(target)) from error
    return deserialize_project(data)
