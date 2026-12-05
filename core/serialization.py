"""Versioned, deterministic JSON persistence for the V2 project state."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .errors import SerializationError, StateValidationError
from .layout import (
    Base,
    BuildPlot,
    EndpointKind,
    Faction,
    Junction,
    ManualProp,
    GeneratedPropOverride,
    Point2D,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
)
from .project_state import BorderStyle, CURRENT_SCHEMA_VERSION, LEGACY_SCHEMA_VERSION, TOPOLOGY_SCHEMA_VERSION, ProjectState
from .prop_zones import DEFAULT_PROP_ZONE_DENSITY, FoliageEraseStroke, PropZone, PropZoneKind
from .skybox_settings import SkyboxSettings
from .structures import StructureKind, StructurePrefab, parse_structure_kind
from .terrain_settings import SculptKind, SculptStroke, TerrainSettings, TerrainStyle, TerrainVariation, WalkabilityBrushStroke, WalkabilityMode, WallShape
from .texture_paint import (
    DEFAULT_TEXTURE_PAINT_HARDNESS,
    TexturePaintMode,
    TexturePaintStroke,
    parse_texture_paint_mode,
)
from .texture_settings import (
    TextureSettings,
    _atmosphere_from_dict,
    _atmosphere_to_dict,
    _look_from_dict,
    _look_to_dict,
    _slots_from_dict,
    _slots_to_dict,
)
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


_SKYBOX_FIELDS: tuple[str, ...] = (
    "panorama_path",
    "panorama_sha256",
    "skyname",
    "face_size_px",
    "vtf_format",
    "sun_pitch_degrees",
    "sun_yaw_degrees",
    "sun_light",
    "ambient_light",
    "env_sun_color",
    "fog_color",
    "exposure_ev",
    "rotation_degrees",
    "sun_brightness",
    "ambient_brightness",
    "match_atmosphere",
    "env_sun_enabled",
)
_SKYBOX_REQUIRED: tuple[str, ...] = _SKYBOX_FIELDS[:11]


def _skybox_to_dict(skybox: SkyboxSettings | None) -> dict[str, Any] | None:
    if skybox is None:
        return None
    return {name: getattr(skybox, name) for name in _SKYBOX_FIELDS}


def _parse_skybox(value: Any, path: str) -> SkyboxSettings | None:
    if value is None:
        return None
    raw = _mapping(value, path)
    unknown = sorted(set(raw) - set(_SKYBOX_FIELDS))
    if unknown:
        raise SerializationError("unknown_field", f"unknown skybox field {unknown[0]!r}", f"{path}.{unknown[0]}")
    values = {name: _required(raw, name, path) for name in _SKYBOX_REQUIRED}
    values.update({name: raw[name] for name in _SKYBOX_FIELDS[len(_SKYBOX_REQUIRED):] if name in raw})
    return SkyboxSettings(**values)


def _texture_paint_stroke_to_dict(stroke: TexturePaintStroke) -> dict[str, Any]:
    data: dict[str, Any] = {
        "mode": stroke.mode.value,
        "points": [{"x": pt.x, "y": pt.y} for pt in stroke.points],
        "radius_hu": stroke.radius_hu,
        "strength": stroke.strength,
    }
    if abs(float(stroke.hardness) - DEFAULT_TEXTURE_PAINT_HARDNESS) > 1e-9:
        data["hardness"] = stroke.hardness
    return data


def _parse_texture_paint_stroke(value: Any, path: str) -> TexturePaintStroke:
    raw = _mapping(value, path)
    raw_mode = _required(raw, "mode", path)
    mode = parse_texture_paint_mode(raw_mode)
    if mode is None:
        raise SerializationError("invalid_enum", f"unsupported paint mode {raw_mode!r}", f"{path}.mode")
    pts_raw = _list(_required(raw, "points", path), f"{path}.points")
    points = tuple(
        Point2D(
            x=_required(_mapping(pt, f"{path}.points[{idx}]"), "x", f"{path}.points[{idx}]"),
            y=_required(_mapping(pt, f"{path}.points[{idx}]"), "y", f"{path}.points[{idx}]"),
        )
        for idx, pt in enumerate(pts_raw)
    )
    return TexturePaintStroke(
        mode=mode,
        points=points,
        radius_hu=_required(raw, "radius_hu", path),
        strength=raw.get("strength", 0.85),
        hardness=raw.get("hardness", DEFAULT_TEXTURE_PAINT_HARDNESS),
    )


def _textures_to_dict(textures: TextureSettings | None) -> dict[str, Any] | None:
    if textures is None or textures.is_empty():
        return None
    data: dict[str, Any] = {
        "slots": _slots_to_dict(textures.slots),
        "look": _look_to_dict(textures.look),
        "atmosphere": _atmosphere_to_dict(textures.atmosphere),
        "preset_key": textures.preset_key,
    }
    if textures.paint_strokes:
        data["paint_strokes"] = [_texture_paint_stroke_to_dict(stroke) for stroke in textures.paint_strokes]
    return data


def _parse_textures(value: Any, path: str) -> TextureSettings | None:
    if value is None:
        return None
    raw = _mapping(value, path)
    slots_raw = _mapping(raw.get("slots", {}), f"{path}.slots")
    slots = _slots_from_dict(slots_raw, f"{path}.slots")
    look = _look_from_dict(raw.get("look"), f"{path}.look")
    atmosphere = _atmosphere_from_dict(raw.get("atmosphere"), f"{path}.atmosphere")
    preset_key = raw.get("preset_key")
    if preset_key is not None and not isinstance(preset_key, str):
        raise SerializationError("invalid_type", "preset_key must be a string or null", f"{path}.preset_key")
    raw_strokes = raw.get("paint_strokes")
    paint_strokes: tuple[TexturePaintStroke, ...] = ()
    if raw_strokes is not None:
        strokes_list = _list(raw_strokes, f"{path}.paint_strokes")
        paint_strokes = tuple(
            _parse_texture_paint_stroke(item, f"{path}.paint_strokes[{idx}]")
            for idx, item in enumerate(strokes_list)
        )
    # Legacy tile_overrides key (if present in older files) is ignored cleanly.
    parsed = TextureSettings(
        slots=slots,
        look=look,
        atmosphere=atmosphere,
        preset_key=preset_key,
        paint_strokes=paint_strokes,
    )
    return None if parsed.is_empty() else parsed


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
    return data


def _prop_zone_to_dict(zone: PropZone) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": zone.zone_id,
        "kind": zone.kind.value,
        "points": [{"x": pt.x, "y": pt.y} for pt in zone.points],
    }
    if abs(float(zone.density) - DEFAULT_PROP_ZONE_DENSITY) > 1e-9:
        data["density"] = zone.density
    if int(zone.seed_offset) != 0:
        data["seed_offset"] = int(zone.seed_offset)
    return data


def _structure_to_dict(structure: StructurePrefab) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": structure.structure_id,
        "kind": structure.kind.value,
        "x": structure.x,
        "y": structure.y,
        "yaw_degrees": structure.yaw_degrees,
        "length_hu": structure.length_hu,
        "width_hu": structure.width_hu,
        "height_hu": structure.height_hu,
    }
    if abs(float(structure.z_offset_hu)) > 1e-9:
        data["z_offset_hu"] = structure.z_offset_hu
    if structure.faction is not None:
        data["faction"] = structure.faction.value
    return data


def _parse_structure(value: Any, path: str) -> StructurePrefab:
    raw = _mapping(value, path)
    raw_kind = _required(raw, "kind", path)
    kind = parse_structure_kind(raw_kind)
    if kind is None:
        raise SerializationError("invalid_enum", f"unsupported structure kind {raw_kind!r}", f"{path}.kind")
    raw_faction = raw.get("faction")
    faction = _enum(raw_faction, Faction, f"{path}.faction") if raw_faction is not None else None
    return StructurePrefab(
        structure_id=_required(raw, "id", path),
        kind=kind,
        x=_required(raw, "x", path),
        y=_required(raw, "y", path),
        yaw_degrees=raw.get("yaw_degrees", 0.0),
        length_hu=raw.get("length_hu", 0.0),
        width_hu=raw.get("width_hu", 0.0),
        height_hu=raw.get("height_hu", 0.0),
        z_offset_hu=raw.get("z_offset_hu", 0.0),
        faction=faction,
    )


def _foliage_erase_stroke_to_dict(stroke: FoliageEraseStroke) -> dict[str, Any]:
    data: dict[str, Any] = {
        "points": [{"x": pt.x, "y": pt.y} for pt in stroke.points],
        "radius_hu": stroke.radius_hu,
    }
    if stroke.kinds:
        data["kinds"] = list(stroke.kinds)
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
            {"structures": [_structure_to_dict(item) for item in state.structures]}
            if state.structures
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
                }
                for stroke in state.terrain_settings.sculpt_strokes
            ],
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


def _required(mapping: dict[str, Any], key: str, path: str) -> Any:
    if key not in mapping:
        raise SerializationError("missing_field", f"required field {key!r} is missing", path)
    return mapping[key]


def _mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SerializationError("invalid_type", "expected an object", path)
    return value


def _list(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise SerializationError("invalid_type", "expected an array", path)
    return value


def _enum(value: Any, enum_type: type[Any], path: str) -> Any:
    if not isinstance(value, str):
        raise SerializationError("invalid_type", "expected an enum string", path)
    try:
        return enum_type(value)
    except ValueError as error:
        raise SerializationError("invalid_enum", f"unsupported value {value!r}", path) from error


def _parse_base(value: Any, faction: Faction, path: str) -> Base | None:
    if value is None:
        return None
    raw = _mapping(value, path)
    raw_faction = _enum(_required(raw, "faction", path), Faction, f"{path}.faction")
    if raw_faction is not faction:
        raise SerializationError("base_role_mismatch", f"expected {faction.value}", f"{path}.faction")
    return Base(
        faction=raw_faction,
        x=_required(raw, "x", path),
        y=_required(raw, "y", path),
        base_height=raw.get("base_height", 0.0),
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
    return ManualProp(
        prop_id=_required(raw, "id", path),
        kind_id=_required(raw, "kind_id", path),
        x=_required(raw, "x", path),
        y=_required(raw, "y", path),
        yaw_degrees=raw.get("yaw_degrees", 0.0),
        variant=raw.get("variant", 0),
        z_offset_hu=raw.get("z_offset_hu", 0.0),
        model_path=model_path,
    )


def _parse_prop_zone(value: Any, path: str) -> PropZone:
    raw = _mapping(value, path)
    pts_raw = _list(_required(raw, "points", path), f"{path}.points")
    points = tuple(
        Point2D(
            x=_required(_mapping(pt, f"{path}.points[{idx}]"), "x", f"{path}.points[{idx}]"),
            y=_required(_mapping(pt, f"{path}.points[{idx}]"), "y", f"{path}.points[{idx}]"),
        )
        for idx, pt in enumerate(pts_raw)
    )
    return PropZone(
        zone_id=_required(raw, "id", path),
        kind=_enum(_required(raw, "kind", path), PropZoneKind, f"{path}.kind"),
        points=points,
        density=raw.get("density", DEFAULT_PROP_ZONE_DENSITY),
        seed_offset=raw.get("seed_offset", 0),
    )


def _parse_foliage_erase_stroke(value: Any, path: str) -> FoliageEraseStroke:
    raw = _mapping(value, path)
    pts_raw = _list(_required(raw, "points", path), f"{path}.points")
    points = tuple(
        Point2D(
            x=_required(_mapping(pt, f"{path}.points[{idx}]"), "x", f"{path}.points[{idx}]"),
            y=_required(_mapping(pt, f"{path}.points[{idx}]"), "y", f"{path}.points[{idx}]"),
        )
        for idx, pt in enumerate(pts_raw)
    )
    kinds_raw = _list(raw.get("kinds", []), f"{path}.kinds")
    if not all(isinstance(k, str) for k in kinds_raw):
        raise SerializationError("invalid_type", "kinds must contain strings", f"{path}.kinds")
    return FoliageEraseStroke(
        points=points,
        radius_hu=_required(raw, "radius_hu", path),
        kinds=tuple(kinds_raw),
    )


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
    )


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
    )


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
    return WalkabilityBrushStroke(
        blocked=blocked,
        points=points,
        radius_hu=_required(raw, "radius_hu", path),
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
    state = ProjectState(
        map_name=_required(raw, "map_name", "project"),
        map_width_hu=_required(raw, "map_width_hu", "project"),
        map_height_hu=_required(raw, "map_height_hu", "project"),
        seed=_required(raw, "seed", "project"),
        starting_tickets=raw.get("starting_tickets", ProjectState.starting_tickets),
        starting_resources=raw.get("starting_resources", ProjectState.starting_resources),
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
        prop_zones=tuple(
            _parse_prop_zone(value, f"prop_zones[{index}]")
            for index, value in enumerate(_list(raw.get("prop_zones", []), "prop_zones"))
        ),
        foliage_erase_strokes=tuple(
            _parse_foliage_erase_stroke(value, f"foliage_erase_strokes[{index}]")
            for index, value in enumerate(_list(raw.get("foliage_erase_strokes", []), "foliage_erase_strokes"))
        ),
        structures=tuple(
            _parse_structure(value, f"structures[{index}]")
            for index, value in enumerate(_list(raw.get("structures", []), "structures"))
        ),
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
        os.replace(temporary_path, target)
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
