"""Structural validation for the V2 Phase-1 state model."""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real

from .brush_entities import BrushEntityRecord
from .convex_brush import ConvexBrush
from .errors import StateValidationError, ValidationIssue
from .layout import (
    ALLOWED_SPAWN_PROP_KINDS,
    AllowedSpawnModels,
    Base,
    BuildPlot,
    EndpointKind,
    Faction,
    GeneratedPropOverride,
    Junction,
    ManualProp,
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
    CURRENT_SCHEMA_VERSION,
    EXPORT_Z_OFFSET_RANGE_HU,
    MAX_MAP_CONFIG_CHARS,
    ProjectState,
)
from .map_zones import DEFAULT_HURT_DAMAGE, MAX_HURT_DAMAGE, MapZone, MapZoneKind, VALID_ZONE_TEAMS
from .mprefab import MprefabDefinition, MprefabInstance
from .mprefab_scaling import MPREFAB_SCALE_MAX, MPREFAB_SCALE_MIN
from .stock_prop_scaling import (
    STOCK_PROP_SCALE_MAX,
    STOCK_PROP_SCALE_MIN,
    StockPropScaleError,
    is_baked_scaled_model_path,
    validate_stock_prop_scale,
)
from .prop_zones import (
    FoliageEraseStroke,
    PROP_ZONE_DENSITY_RANGE,
    PropZone,
    PropZoneKind,
)
from .structures import (
    MAX_STRUCTURE_DIM_HU,
    MIN_STRUCTURE_DIM_HU,
    StructureKind,
    StructurePrefab,
)
from .skybox_settings import SkyboxSettings
from .terrain.heightfield import HeightField
from .terrain.results import TerrainResult
from .terrain_settings import SculptFalloff, SculptKind, SculptStroke, TerrainAnalysisSettings, TerrainSettings, TerrainStyle, TerrainVariation, WalkabilityBrushStroke, WallShape
from .texture_paint import (
    TEXTURE_PAINT_HARDNESS_RANGE,
    TEXTURE_PAINT_STRENGTH_RANGE,
    TexturePaintMode,
    TexturePaintStroke,
)
from .texture_settings import (
    ALTITUDE_BLEND_RANGE,
    CONCAVITY_SNOW_RANGE,
    GROUND_NOISE_RANGE,
    ROUTE_BASE_WEAR_RANGE,
    SEAMLESS_REPEAT_HU_RANGE,
    SLOPE_THRESHOLD_RANGE_DEG,
    TRACK_OVERLAY_MODES,
    TRACK_WIDTH_SCALE_RANGE,
    WIND_LEE_SNOW_RANGE,
    BiomeAtmosphere,
    TextureBlendLook,
    TextureSettings,
    TextureSlots,
    is_valid_material_name,
)


# Editor limit for starting tickets and resources; official maps use 50-3000 tickets and 0-10000 resources.
MAX_MATCH_VALUE = 100_000


def _is_finite_number(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value))


def _is_non_empty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_point(value: object, path: str, issues: list[ValidationIssue]) -> None:
    if not isinstance(value, Point2D):
        issues.append(ValidationIssue("invalid_type", path, "expected a Point2D"))
        return
    if not _is_finite_number(value.x):
        issues.append(ValidationIssue("non_finite_coordinate", f"{path}.x", "expected a finite number"))
    if not _is_finite_number(value.y):
        issues.append(ValidationIssue("non_finite_coordinate", f"{path}.y", "expected a finite number"))


def _validate_base(value: object, expected_faction: Faction, path: str, issues: list[ValidationIssue]) -> None:
    if value is None:
        return
    if not isinstance(value, Base):
        issues.append(ValidationIssue("invalid_type", path, "expected a Base or null"))
        return
    if value.faction is not expected_faction:
        issues.append(
            ValidationIssue("base_role_mismatch", f"{path}.faction", f"expected {expected_faction.value}")
        )
    if not _is_finite_number(value.x):
        issues.append(ValidationIssue("non_finite_coordinate", f"{path}.x", "expected a finite number"))
    if not _is_finite_number(value.y):
        issues.append(ValidationIssue("non_finite_coordinate", f"{path}.y", "expected a finite number"))
    if not _is_finite_number(value.base_height):
        issues.append(ValidationIssue("invalid_height", f"{path}.base_height", "expected a finite number"))
    if not isinstance(value.auto_height, bool):
        issues.append(ValidationIssue("invalid_type", f"{path}.auto_height", "expected a boolean"))
    if value.radius_hu is not None and (not _is_finite_number(value.radius_hu) or float(value.radius_hu) <= 0.0):
        issues.append(ValidationIssue("invalid_radius", f"{path}.radius_hu", "must be a finite number > 0"))


def _validate_resources(resources: object, issues: list[ValidationIssue]) -> set[str]:
    ids: set[str] = set()
    if not isinstance(resources, Sequence) or isinstance(resources, (str, bytes)):
        issues.append(ValidationIssue("invalid_type", "resources", "expected a sequence of Resource values"))
        return ids
    for index, resource in enumerate(resources):
        path = f"resources[{index}]"
        if not isinstance(resource, Resource):
            issues.append(ValidationIssue("invalid_type", path, "expected a Resource"))
            continue
        if not _is_non_empty_string(resource.resource_id):
            issues.append(ValidationIssue("invalid_id", f"{path}.resource_id", "must be a non-empty string"))
        elif resource.resource_id in ids:
            issues.append(ValidationIssue("duplicate_id", f"{path}.resource_id", "resource ID is already in use"))
        else:
            ids.add(resource.resource_id)
        if not _is_finite_number(resource.x):
            issues.append(ValidationIssue("non_finite_coordinate", f"{path}.x", "expected a finite number"))
        if not _is_finite_number(resource.y):
            issues.append(ValidationIssue("non_finite_coordinate", f"{path}.y", "expected a finite number"))
        if not _is_finite_number(resource.value_multiplier) or float(resource.value_multiplier) <= 0.0:
            issues.append(ValidationIssue("invalid_resource_value", f"{path}.value_multiplier", "must be a finite number > 0"))
        if resource.barracks_spot is not None and not isinstance(resource.barracks_spot, bool):
            issues.append(ValidationIssue("invalid_type", f"{path}.barracks_spot", "must be None or a boolean"))
        if not _is_finite_number(resource.base_height):
            issues.append(ValidationIssue("invalid_height", f"{path}.base_height", "expected a finite number"))
        if resource.radius_hu is not None and (
            not _is_finite_number(resource.radius_hu) or float(resource.radius_hu) <= 0.0
        ):
            issues.append(ValidationIssue("invalid_radius", f"{path}.radius_hu", "must be a finite number > 0"))
    return ids


def _validate_build_plots(plots: object, issues: list[ValidationIssue]) -> None:
    if not isinstance(plots, Sequence) or isinstance(plots, (str, bytes)):
        issues.append(ValidationIssue("invalid_type", "build_plots", "expected a sequence of BuildPlot values"))
        return
    ids: set[str] = set()
    for index, plot in enumerate(plots):
        path = f"build_plots[{index}]"
        if not isinstance(plot, BuildPlot):
            issues.append(ValidationIssue("invalid_type", path, "expected a BuildPlot"))
            continue
        if not _is_non_empty_string(plot.plot_id):
            issues.append(ValidationIssue("invalid_id", f"{path}.plot_id", "must be a non-empty string"))
        elif plot.plot_id in ids:
            issues.append(ValidationIssue("duplicate_id", f"{path}.plot_id", "build plot ID is already in use"))
        else:
            ids.add(plot.plot_id)
        for axis in ("x", "y"):
            if not _is_finite_number(getattr(plot, axis)):
                issues.append(ValidationIssue("non_finite_coordinate", f"{path}.{axis}", "expected a finite number"))
        if not _is_finite_number(plot.radius_hu) or plot.radius_hu <= 0:
            issues.append(ValidationIssue("invalid_radius", f"{path}.radius_hu", "must be a finite number > 0"))
        if plot.faction is not None and not isinstance(plot.faction, Faction):
            issues.append(ValidationIssue("invalid_faction", f"{path}.faction", "must be None or a Faction"))


_ALLOWED_PROP_KINDS = frozenset({"tree", "tree_small", "rock_large", "rock_medium", "bush", "cliff_rock"})
_BANNED_MODEL_PATTERNS: tuple[str, ...] = (
    "lighttree04a.mdl",
    "lighttree04b.mdl",
    "lighttree04c.mdl",
    "palms/palm01.mdl",
    "palms/palm02.mdl",
    "palms/palm03.mdl",
    "palms/palm04.mdl",
    "lake/spruce_",
    "shrubs/bigbush1a.mdl",
    "imp_crateammo.mdl",
)


def _is_valid_prop_model_path(value: object) -> bool:
    if not isinstance(value, str):
        return False
    if any(ch in value for ch in ('"', "\r", "\n", "\t", "\0")):
        return False
    clean = value.strip().replace("\\", "/").lstrip("/").lower()
    if not clean or not clean.endswith(".mdl"):
        return False
    parts = clean.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return False
    if is_baked_scaled_model_path(clean):
        return False
    if any(bad in clean for bad in _BANNED_MODEL_PATTERNS):
        return False
    return True


def _is_valid_prop_model_id(value: object) -> bool:
    if not isinstance(value, str):
        return False
    if any(ch in value for ch in ('"', "\r", "\n", "\t", "\0")):
        return False
    clean = value.strip().replace("\\", "/").lstrip("/").lower()
    if not clean:
        return False
    base = clean
    skin: int | None = None
    if "@skin" in clean:
        head, tail = clean.rsplit("@skin", 1)
        if not head or not tail.isdigit():
            return False
        base = head
        skin = int(tail)
    parts = base.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return False
    probe = base if base.endswith(".mdl") else f"{base}.mdl"
    if any(bad in probe for bad in _BANNED_MODEL_PATTERNS):
        return False
    if "rockcliff_cluster" in probe and skin == 0:
        return False
    return True


def _validate_manual_prop(prop: object, path: str, issues: list[ValidationIssue]) -> None:
    if not isinstance(prop, ManualProp):
        issues.append(ValidationIssue("invalid_type", path, "expected a ManualProp"))
        return
    if not _is_non_empty_string(prop.prop_id):
        issues.append(ValidationIssue("invalid_id", f"{path}.prop_id", "must be a non-empty string"))
    if not isinstance(prop.kind_id, str) or prop.kind_id not in _ALLOWED_PROP_KINDS:
        issues.append(ValidationIssue("invalid_prop_kind", f"{path}.kind_id", f"unsupported prop kind {prop.kind_id!r}"))
    for axis in ("x", "y", "yaw_degrees", "z_offset_hu"):
        if not _is_finite_number(getattr(prop, axis)):
            issues.append(ValidationIssue("non_finite_coordinate", f"{path}.{axis}", "expected a finite number"))
    if isinstance(prop.variant, bool) or not isinstance(prop.variant, int) or prop.variant < 0:
        issues.append(ValidationIssue("invalid_variant", f"{path}.variant", "must be an integer >= 0"))
    if prop.model_path is not None and not _is_valid_prop_model_path(prop.model_path):
        issues.append(
            ValidationIssue(
                "invalid_model_path",
                f"{path}.model_path",
                f"invalid or banned prop model path {prop.model_path!r}",
            )
        )
    if prop.model_id is not None and not _is_valid_prop_model_id(prop.model_id):
        issues.append(
            ValidationIssue(
                "invalid_model_id",
                f"{path}.model_id",
                f"invalid or banned prop model id {prop.model_id!r}",
            )
        )
    try:
        validate_stock_prop_scale(prop.scale, strict_grid=True)
    except StockPropScaleError as exc:
        issues.append(
            ValidationIssue(
                "invalid_prop_scale",
                f"{path}.scale",
                f"{exc.message} (expected 0.05 grid in [{STOCK_PROP_SCALE_MIN:.2f}, {STOCK_PROP_SCALE_MAX:.2f}])",
            )
        )


def _validate_map_zones(zones: object, issues: list[ValidationIssue]) -> None:
    if not isinstance(zones, Sequence) or isinstance(zones, (str, bytes)):
        issues.append(ValidationIssue("invalid_type", "map_zones", "expected a sequence of MapZone values"))
        return
    ids: set[str] = set()
    for idx, zone in enumerate(zones):
        path = f"map_zones[{idx}]"
        if not isinstance(zone, MapZone):
            issues.append(ValidationIssue("invalid_type", path, "expected a MapZone"))
            continue
        if not isinstance(zone.zone_id, str) or not zone.zone_id.strip():
            issues.append(ValidationIssue("invalid_id", f"{path}.zone_id", "must be a non-empty string"))
        elif zone.zone_id in ids:
            issues.append(ValidationIssue("duplicate_id", f"{path}.zone_id", f"duplicate map zone id {zone.zone_id!r}"))
        else:
            ids.add(zone.zone_id)
        if not isinstance(zone.kind, MapZoneKind):
            issues.append(ValidationIssue("invalid_type", f"{path}.kind", "expected a MapZoneKind"))
        if len(zone.points) < 3:
            issues.append(ValidationIssue("too_few_points", f"{path}.points", "polygon zone needs at least 3 vertices"))
        else:
            for p_idx, pt in enumerate(zone.points):
                if not isinstance(pt, Point2D) or not (math.isfinite(float(pt.x)) and math.isfinite(float(pt.y))):
                    issues.append(ValidationIssue("invalid_point", f"{path}.points[{p_idx}]", "expected finite Point2D"))
        if zone.team not in VALID_ZONE_TEAMS:
            issues.append(ValidationIssue("invalid_team", f"{path}.team", "must be ALL, BE, or NF"))
        if zone.z_min_hu is not None and not _is_finite_number(zone.z_min_hu):
            issues.append(ValidationIssue("invalid_number", f"{path}.z_min_hu", "must be finite or None"))
        if zone.z_max_hu is not None and not _is_finite_number(zone.z_max_hu):
            issues.append(ValidationIssue("invalid_number", f"{path}.z_max_hu", "must be finite or None"))
        if (
            zone.z_min_hu is not None
            and zone.z_max_hu is not None
            and _is_finite_number(zone.z_min_hu)
            and _is_finite_number(zone.z_max_hu)
            and float(zone.z_max_hu) <= float(zone.z_min_hu)
        ):
            issues.append(ValidationIssue("invalid_range", f"{path}.z_max_hu", "must be greater than z_min_hu"))
        if isinstance(zone.damage, bool) or not isinstance(zone.damage, int) or not (1 <= zone.damage <= MAX_HURT_DAMAGE):
            issues.append(ValidationIssue("invalid_range", f"{path}.damage", f"must be in 1..{MAX_HURT_DAMAGE}"))


def _validate_prop_zones(zones: object, issues: list[ValidationIssue]) -> None:
    if not isinstance(zones, Sequence) or isinstance(zones, (str, bytes)):
        issues.append(ValidationIssue("invalid_type", "prop_zones", "expected a sequence of PropZone values"))
        return
    ids: set[str] = set()
    lo_d, hi_d = PROP_ZONE_DENSITY_RANGE
    for idx, zone in enumerate(zones):
        path = f"prop_zones[{idx}]"
        if not isinstance(zone, PropZone):
            issues.append(ValidationIssue("invalid_type", path, "expected a PropZone"))
            continue
        if not _is_non_empty_string(zone.zone_id):
            issues.append(ValidationIssue("invalid_id", f"{path}.zone_id", "must be a non-empty string"))
        elif zone.zone_id in ids:
            issues.append(ValidationIssue("duplicate_id", f"{path}.zone_id", "prop zone ID is already in use"))
        else:
            ids.add(zone.zone_id)
        if not isinstance(zone.kind, PropZoneKind):
            issues.append(ValidationIssue("invalid_enum", f"{path}.kind", "unsupported prop zone kind"))
        if not isinstance(zone.points, tuple) or len(zone.points) < 3:
            issues.append(ValidationIssue("too_few_points", f"{path}.points", "prop zone polygon needs >= 3 points"))
        else:
            for p_idx, pt in enumerate(zone.points):
                _validate_point(pt, f"{path}.points[{p_idx}]", issues)
        if not _is_finite_number(zone.density) or not (lo_d <= float(zone.density) <= hi_d):
            issues.append(ValidationIssue("invalid_prop_zone", f"{path}.density", f"must lie in [{lo_d}, {hi_d}]"))
        if isinstance(zone.seed_offset, bool) or not isinstance(zone.seed_offset, int):
            issues.append(ValidationIssue("invalid_type", f"{path}.seed_offset", "must be an integer"))
        if zone.mix:
            from .prop_zones import PropMixEntry

            for m_idx, entry in enumerate(zone.mix):
                m_path = f"{path}.mix[{m_idx}]"
                if not isinstance(entry, PropMixEntry):
                    issues.append(ValidationIssue("invalid_type", m_path, "expected a PropMixEntry"))
                    continue
                if entry.kind_id not in _ALLOWED_PROP_KINDS:
                    issues.append(ValidationIssue("invalid_prop_kind", f"{m_path}.kind_id", f"unsupported prop kind {entry.kind_id!r}"))
                if not _is_finite_number(entry.weight) or float(entry.weight) <= 0.0:
                    issues.append(ValidationIssue("invalid_prop_mix", f"{m_path}.weight", "must be a finite number > 0"))
                if entry.model_path is not None:
                    norm_m = str(entry.model_path).strip().replace("\\", "/").lstrip("/").lower()
                    if any(bad in norm_m for bad in _BANNED_MODEL_PATTERNS):
                        issues.append(ValidationIssue("banned_prop_model", f"{m_path}.model_path", f"model {entry.model_path!r} is banned"))


def _validate_structures(structures: object, issues: list[ValidationIssue]) -> None:
    if not isinstance(structures, Sequence) or isinstance(structures, (str, bytes)):
        issues.append(ValidationIssue("invalid_type", "structures", "expected a sequence of StructurePrefab values"))
        return
    ids: set[str] = set()
    for idx, item in enumerate(structures):
        path = f"structures[{idx}]"
        if not isinstance(item, StructurePrefab):
            issues.append(ValidationIssue("invalid_type", path, "expected a StructurePrefab"))
            continue
        if not _is_non_empty_string(item.structure_id):
            issues.append(ValidationIssue("invalid_id", f"{path}.structure_id", "must be a non-empty string"))
        elif item.structure_id in ids:
            issues.append(ValidationIssue("duplicate_id", f"{path}.structure_id", "structure ID is already in use"))
        else:
            ids.add(item.structure_id)
        if not isinstance(item.kind, StructureKind):
            issues.append(ValidationIssue("invalid_enum", f"{path}.kind", "unsupported structure kind"))
        for coord_name in ("x", "y", "yaw_degrees", "z_offset_hu"):
            val = getattr(item, coord_name)
            if not _is_finite_number(val):
                issues.append(ValidationIssue("invalid_coordinate", f"{path}.{coord_name}", "must be a finite number"))
            elif coord_name in ("x", "y") and abs(float(val)) > 16288.0:
                issues.append(
                    ValidationIssue(
                        "out_of_bounds",
                        f"{path}.{coord_name}",
                        "must lie within Source safe world coordinates [-16288, 16288] HU",
                    )
                )
        for dim_name in ("length_hu", "width_hu", "height_hu"):
            val = getattr(item, dim_name)
            if not _is_finite_number(val) or not (MIN_STRUCTURE_DIM_HU <= float(val) <= MAX_STRUCTURE_DIM_HU):
                issues.append(
                    ValidationIssue(
                        "invalid_dimension",
                        f"{path}.{dim_name}",
                        f"must lie in [{MIN_STRUCTURE_DIM_HU}, {MAX_STRUCTURE_DIM_HU}]",
                    )
                )
        if item.faction is not None and not isinstance(item.faction, Faction):
            issues.append(ValidationIssue("invalid_enum", f"{path}.faction", "expected Faction or None"))


def _validate_foliage_erase_strokes(strokes: object, issues: list[ValidationIssue]) -> None:
    if not isinstance(strokes, Sequence) or isinstance(strokes, (str, bytes)):
        issues.append(ValidationIssue("invalid_type", "foliage_erase_strokes", "expected a sequence"))
        return
    for idx, stroke in enumerate(strokes):
        path = f"foliage_erase_strokes[{idx}]"
        if not isinstance(stroke, FoliageEraseStroke):
            issues.append(ValidationIssue("invalid_type", path, "expected a FoliageEraseStroke"))
            continue
        if not isinstance(stroke.points, tuple) or not stroke.points:
            issues.append(ValidationIssue("invalid_erase_stroke", f"{path}.points", "must have at least one Point2D"))
        else:
            for p_idx, pt in enumerate(stroke.points):
                _validate_point(pt, f"{path}.points[{p_idx}]", issues)
        if not _is_finite_number(stroke.radius_hu) or float(stroke.radius_hu) <= 0.0:
            issues.append(ValidationIssue("invalid_radius", f"{path}.radius_hu", "must be a finite number > 0"))
        if not isinstance(stroke.kinds, tuple) or not all(isinstance(k, str) and k in _ALLOWED_PROP_KINDS for k in stroke.kinds):
            issues.append(ValidationIssue("invalid_prop_kind", f"{path}.kinds", "unsupported kind filter"))


def _validate_mprefabs(
    definitions: object,
    instances: object,
    issues: list[ValidationIssue],
) -> None:
    if not isinstance(definitions, Sequence) or isinstance(definitions, (str, bytes)):
        issues.append(ValidationIssue("invalid_type", "mprefab_definitions", "expected a sequence of MprefabDefinition"))
        def_ids: set[str] = set()
    else:
        def_ids = set()
        for idx, item in enumerate(definitions):
            path = f"mprefab_definitions[{idx}]"
            if not isinstance(item, MprefabDefinition):
                issues.append(ValidationIssue("invalid_type", path, "expected an MprefabDefinition"))
                continue
            if item.asset_id in def_ids:
                issues.append(ValidationIssue("duplicate_id", f"{path}.asset_id", f"duplicate mprefab asset_id '{item.asset_id}'"))
            def_ids.add(item.asset_id)
    if not isinstance(instances, Sequence) or isinstance(instances, (str, bytes)):
        issues.append(ValidationIssue("invalid_type", "mprefab_instances", "expected a sequence of MprefabInstance"))
        return
    inst_ids: set[str] = set()
    for idx, item in enumerate(instances):
        path = f"mprefab_instances[{idx}]"
        if not isinstance(item, MprefabInstance):
            issues.append(ValidationIssue("invalid_type", path, "expected an MprefabInstance"))
            continue
        if item.instance_id in inst_ids:
            issues.append(ValidationIssue("duplicate_id", f"{path}.instance_id", f"duplicate mprefab instance_id '{item.instance_id}'"))
        inst_ids.add(item.instance_id)
        if not _is_finite_number(item.x) or not _is_finite_number(item.y):
            issues.append(ValidationIssue("invalid_coordinate", path, "x and y must be finite numbers"))
        if (
            not _is_finite_number(item.scale)
            or float(item.scale) < MPREFAB_SCALE_MIN - 1e-6
            or float(item.scale) > MPREFAB_SCALE_MAX + 1e-6
        ):
            issues.append(
                ValidationIssue(
                    "out_of_range",
                    f"{path}.scale",
                    f"scale must be between {MPREFAB_SCALE_MIN:.2f} and {MPREFAB_SCALE_MAX:.2f}",
                )
            )


def _validate_manual_props(manual_props: object, issues: list[ValidationIssue]) -> None:
    ids: set[str] = set()
    if not isinstance(manual_props, Sequence) or isinstance(manual_props, (str, bytes)):
        issues.append(ValidationIssue("invalid_type", "manual_props", "expected a sequence of ManualProp values"))
        return
    for index, prop in enumerate(manual_props):
        path = f"manual_props[{index}]"
        _validate_manual_prop(prop, path, issues)
        if not isinstance(prop, ManualProp) or not _is_non_empty_string(prop.prop_id):
            continue
        if prop.prop_id in ids:
            issues.append(ValidationIssue("duplicate_id", f"{path}.prop_id", "prop ID is already in use"))
        ids.add(prop.prop_id)


def _validate_starter_building_overrides(values: object, issues: list[ValidationIssue]) -> None:
    seen: set[tuple[Faction, StarterBuildingKind]] = set()
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        issues.append(ValidationIssue("invalid_type", "starter_building_overrides", "expected a sequence"))
        return
    for index, item in enumerate(values):
        path = f"starter_building_overrides[{index}]"
        if not isinstance(item, StarterBuildingOverride):
            issues.append(ValidationIssue("invalid_type", path, "expected StarterBuildingOverride"))
            continue
        if not isinstance(item.faction, Faction):
            issues.append(ValidationIssue("invalid_enum", f"{path}.faction", "expected Faction"))
        if not isinstance(item.kind, StarterBuildingKind):
            issues.append(ValidationIssue("invalid_enum", f"{path}.kind", "expected StarterBuildingKind"))
        if isinstance(item.faction, Faction) and isinstance(item.kind, StarterBuildingKind):
            key = (item.faction, item.kind)
            if key in seen:
                issues.append(ValidationIssue("duplicate_id", path, f"duplicate starter override for {key[0].value}:{key[1].value}"))
            else:
                seen.add(key)
        if (item.x is None) != (item.y is None):
            issues.append(ValidationIssue("invalid_coordinate", path, "x and y must both be set or both be None"))
        if item.x is not None and not _is_finite_number(item.x):
            issues.append(ValidationIssue("invalid_coordinate", f"{path}.x", "must be a finite number or None"))
        if item.y is not None and not _is_finite_number(item.y):
            issues.append(ValidationIssue("invalid_coordinate", f"{path}.y", "must be a finite number or None"))
        if item.yaw_degrees is not None and not _is_finite_number(item.yaw_degrees):
            issues.append(ValidationIssue("invalid_angle", f"{path}.yaw_degrees", "must be a finite number or None"))
        if not _is_finite_number(item.z_offset_hu):
            issues.append(ValidationIssue("invalid_height", f"{path}.z_offset_hu", "must be a finite number"))
        if not isinstance(item.deleted, bool):
            issues.append(ValidationIssue("invalid_type", f"{path}.deleted", "expected bool"))


def _validate_generated_prop_overrides(values: object, issues: list[ValidationIssue]) -> None:
    ids: set[str] = set()
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        issues.append(ValidationIssue("invalid_type", "generated_prop_overrides", "expected a sequence"))
        return
    for index, item in enumerate(values):
        path = f"generated_prop_overrides[{index}]"
        if not isinstance(item, GeneratedPropOverride):
            issues.append(ValidationIssue("invalid_type", path, "expected GeneratedPropOverride"))
            continue
        if not _is_non_empty_string(item.source_id) or not item.source_id.startswith("generated:"):
            issues.append(ValidationIssue("invalid_id", f"{path}.source_id", "must be a generated placement ID"))
        elif item.source_id in ids:
            issues.append(ValidationIssue("duplicate_id", f"{path}.source_id", "source ID already overridden"))
        else:
            ids.add(item.source_id)
        if item.replacement is not None:
            _validate_manual_prop(item.replacement, f"{path}.replacement", issues)
            if isinstance(item.replacement, ManualProp) and item.replacement.prop_id != item.source_id:
                issues.append(ValidationIssue("invalid_id", f"{path}.replacement.prop_id", "must match the source ID"))


def _validate_prop_category_models(models: object, issues: list[ValidationIssue]) -> None:
    if not isinstance(models, PropCategoryModels):
        issues.append(ValidationIssue("invalid_type", "prop_category_models", "expected PropCategoryModels"))
        return
    for key in PROP_CATEGORY_KEYS:
        entries = getattr(models, key)
        path = f"prop_category_models.{key}"
        if not isinstance(entries, tuple):
            issues.append(ValidationIssue("invalid_type", path, "expected a tuple of model path strings"))
            continue
        for idx, model_path in enumerate(entries):
            if not _is_valid_prop_model_path(model_path):
                issues.append(
                    ValidationIssue(
                        "invalid_model_path",
                        f"{path}[{idx}]",
                        f"invalid or banned prop model path {model_path!r}",
                    )
                )


def _validate_allowed_spawn_models(models: object, issues: list[ValidationIssue]) -> None:
    if not isinstance(models, AllowedSpawnModels):
        issues.append(ValidationIssue("invalid_type", "allowed_spawn_models", "expected AllowedSpawnModels"))
        return
    for key in ALLOWED_SPAWN_PROP_KINDS:
        entries = getattr(models, key)
        if entries is None:
            continue
        path = f"allowed_spawn_models.{key}"
        if not isinstance(entries, tuple):
            issues.append(ValidationIssue("invalid_type", path, "expected None or a tuple of model identifiers"))
            continue
        for idx, entry in enumerate(entries):
            if not _is_valid_prop_model_id(entry):
                issues.append(
                    ValidationIssue(
                        "invalid_model_id",
                        f"{path}[{idx}]",
                        f"invalid or banned allowed spawn model {entry!r}",
                    )
                )


def _validate_junctions(junctions: object, issues: list[ValidationIssue]) -> set[str]:
    ids: set[str] = set()
    if not isinstance(junctions, Sequence) or isinstance(junctions, (str, bytes)):
        issues.append(ValidationIssue("invalid_type", "junctions", "expected a sequence of Junction values"))
        return ids
    for index, junction in enumerate(junctions):
        path = f"junctions[{index}]"
        if not isinstance(junction, Junction):
            issues.append(ValidationIssue("invalid_type", path, "expected a Junction"))
            continue
        if not _is_non_empty_string(junction.junction_id):
            issues.append(ValidationIssue("invalid_id", f"{path}.junction_id", "must be a non-empty string"))
        elif junction.junction_id in ids:
            issues.append(ValidationIssue("duplicate_id", f"{path}.junction_id", "junction ID is already in use"))
        else:
            ids.add(junction.junction_id)
        if not _is_finite_number(junction.x):
            issues.append(ValidationIssue("non_finite_coordinate", f"{path}.x", "expected a finite number"))
        if not _is_finite_number(junction.y):
            issues.append(ValidationIssue("non_finite_coordinate", f"{path}.y", "expected a finite number"))
        if not _is_finite_number(junction.base_height):
            issues.append(ValidationIssue("invalid_height", f"{path}.base_height", "expected a finite number"))
        if junction.radius is not None and (not _is_finite_number(junction.radius) or float(junction.radius) <= 0.0):
            issues.append(ValidationIssue("invalid_radius", f"{path}.radius", "must be None or a finite number > 0"))
        if not _is_finite_number(junction.height_variation) or float(junction.height_variation) < 0.0:
            issues.append(
                ValidationIssue("invalid_height_variation", f"{path}.height_variation", "must be a finite number >= 0")
            )
        for mult_field in ("prop_tree_multiplier", "prop_rock_multiplier", "prop_bush_multiplier"):
            mult_val = getattr(junction, mult_field)
            if not _is_finite_number(mult_val) or float(mult_val) < 0.0:
                issues.append(
                    ValidationIssue("invalid_prop_multiplier", f"{path}.{mult_field}", "must be a finite number >= 0")
                )
        if junction.floor_undulation_hu is not None and (
            not _is_finite_number(junction.floor_undulation_hu) or float(junction.floor_undulation_hu) < 0.0
        ):
            issues.append(
                ValidationIssue("invalid_relief", f"{path}.floor_undulation_hu", "must be None or a finite number >= 0")
            )
    return ids


def _validate_endpoint(
    endpoint: object,
    path: str,
    resource_ids: set[str],
    junction_ids: set[str],
    bases: dict[Faction, Base | None],
    issues: list[ValidationIssue],
) -> None:
    if not isinstance(endpoint, RouteEndpoint):
        issues.append(ValidationIssue("invalid_type", path, "expected a RouteEndpoint or null"))
        return
    if not isinstance(endpoint.kind, EndpointKind):
        issues.append(ValidationIssue("invalid_enum", f"{path}.kind", "unsupported endpoint kind"))
        return
    if not _is_non_empty_string(endpoint.node_id):
        issues.append(ValidationIssue("invalid_id", f"{path}.node_id", "must be a non-empty string"))
        return
    if endpoint.kind is EndpointKind.BASE:
        try:
            faction = Faction(endpoint.node_id)
        except ValueError:
            issues.append(ValidationIssue("unknown_endpoint", path, "base endpoint must reference BE or NF"))
        else:
            if bases[faction] is None:
                issues.append(ValidationIssue("unknown_endpoint", path, f"base {faction.value} is not configured"))
    elif endpoint.kind is EndpointKind.RESOURCE:
        if endpoint.node_id not in resource_ids:
            issues.append(ValidationIssue("unknown_endpoint", path, "resource endpoint does not exist"))
    elif endpoint.kind is EndpointKind.JUNCTION:
        if endpoint.node_id not in junction_ids:
            issues.append(ValidationIssue("unknown_endpoint", path, "junction endpoint does not exist"))


def _validate_routes(
    routes: object,
    used_ids: set[str],
    resource_ids: set[str],
    junction_ids: set[str],
    bases: dict[Faction, Base | None],
    issues: list[ValidationIssue],
) -> None:
    if not isinstance(routes, Sequence) or isinstance(routes, (str, bytes)):
        issues.append(ValidationIssue("invalid_type", "routes", "expected a sequence of Route values"))
        return
    for index, route in enumerate(routes):
        path = f"routes[{index}]"
        if not isinstance(route, Route):
            issues.append(ValidationIssue("invalid_type", path, "expected a Route"))
            continue
        if not _is_non_empty_string(route.route_id):
            issues.append(ValidationIssue("invalid_id", f"{path}.route_id", "must be a non-empty string"))
        elif route.route_id in used_ids:
            issues.append(ValidationIssue("duplicate_id", f"{path}.route_id", "editable object ID is already in use"))
        else:
            used_ids.add(route.route_id)
        if not isinstance(route.route_type, RouteType):
            issues.append(ValidationIssue("invalid_enum", f"{path}.route_type", "unsupported route type"))
        if not isinstance(route.points, Sequence) or isinstance(route.points, (str, bytes)):
            issues.append(ValidationIssue("invalid_type", f"{path}.points", "expected an ordered point sequence"))
            continue
        if len(route.points) < 2:
            issues.append(ValidationIssue("too_few_points", f"{path}.points", "route needs at least two points"))
        for point_index, point in enumerate(route.points):
            _validate_point(point, f"{path}.points[{point_index}]", issues)
        for point_index, (first, second) in enumerate(zip(route.points, route.points[1:])):
            if isinstance(first, Point2D) and isinstance(second, Point2D):
                if _is_finite_number(first.x) and _is_finite_number(first.y) and _is_finite_number(second.x) and _is_finite_number(second.y):
                    if first.x == second.x and first.y == second.y:
                        issues.append(
                            ValidationIssue(
                                "degenerate_segment",
                                f"{path}.points[{point_index}:{point_index + 1}]",
                                "adjacent route points must differ",
                            )
                        )
        if route.control_points is not None:
            if not isinstance(route.control_points, Sequence) or isinstance(route.control_points, (str, bytes)):
                issues.append(
                    ValidationIssue("invalid_type", f"{path}.control_points", "expected an ordered point sequence")
                )
            else:
                if len(route.control_points) < 2:
                    issues.append(
                        ValidationIssue(
                            "too_few_points",
                            f"{path}.control_points",
                            "route control_points needs at least two points",
                        )
                    )
                for cp_index, cp in enumerate(route.control_points):
                    _validate_point(cp, f"{path}.control_points[{cp_index}]", issues)
                for cp_index, (first, second) in enumerate(zip(route.control_points, route.control_points[1:])):
                    if isinstance(first, Point2D) and isinstance(second, Point2D):
                        if (
                            _is_finite_number(first.x)
                            and _is_finite_number(first.y)
                            and _is_finite_number(second.x)
                            and _is_finite_number(second.y)
                            and first.x == second.x
                            and first.y == second.y
                        ):
                            issues.append(
                                ValidationIssue(
                                    "degenerate_segment",
                                    f"{path}.control_points[{cp_index}:{cp_index + 1}]",
                                    "adjacent route control_points must differ",
                                )
                            )
        if not _is_finite_number(route.width_hu):
            issues.append(ValidationIssue("invalid_width", f"{path}.width_hu", "must be a finite number > 0"))
        elif route.width_hu <= 0:
            issues.append(ValidationIssue("invalid_width", f"{path}.width_hu", "must be > 0"))
        if not _is_finite_number(route.height_variation) or float(route.height_variation) < 0.0:
            issues.append(
                ValidationIssue("invalid_height_variation", f"{path}.height_variation", "must be a finite number >= 0")
            )
        for mult_field in ("prop_tree_multiplier", "prop_rock_multiplier", "prop_bush_multiplier"):
            mult_val = getattr(route, mult_field)
            if not _is_finite_number(mult_val) or float(mult_val) < 0.0:
                issues.append(
                    ValidationIssue("invalid_prop_multiplier", f"{path}.{mult_field}", "must be a finite number >= 0")
                )
        if route.floor_undulation_hu is not None and (
            not _is_finite_number(route.floor_undulation_hu) or float(route.floor_undulation_hu) < 0.0
        ):
            issues.append(
                ValidationIssue("invalid_relief", f"{path}.floor_undulation_hu", "must be None or a finite number >= 0")
            )
        if route.start_endpoint is not None:
            _validate_endpoint(
                route.start_endpoint,
                f"{path}.start_endpoint",
                resource_ids,
                junction_ids,
                bases,
                issues,
            )
        if route.end_endpoint is not None:
            _validate_endpoint(
                route.end_endpoint,
                f"{path}.end_endpoint",
                resource_ids,
                junction_ids,
                bases,
                issues,
            )


def validate_project_state(state: object) -> tuple[ValidationIssue, ...]:
    """Return all structural issues without mutating or repairing ``state``."""

    issues: list[ValidationIssue] = []
    if not isinstance(state, ProjectState):
        return (ValidationIssue("invalid_type", "project", "expected a ProjectState"),)
    if not isinstance(state.schema_version, int) or isinstance(state.schema_version, bool):
        issues.append(ValidationIssue("invalid_type", "schema_version", "expected an integer"))
    elif state.schema_version != CURRENT_SCHEMA_VERSION:
        issues.append(
            ValidationIssue("unsupported_schema_version", "schema_version", f"supported version is {CURRENT_SCHEMA_VERSION}")
        )
    if not _is_non_empty_string(state.map_name):
        issues.append(ValidationIssue("invalid_map_name", "map_name", "must be a non-empty string"))
    if not _is_finite_number(state.map_width_hu) or state.map_width_hu <= 0:
        issues.append(ValidationIssue("invalid_dimension", "map_width_hu", "must be a finite number > 0"))
    if not _is_finite_number(state.map_height_hu) or state.map_height_hu <= 0:
        issues.append(ValidationIssue("invalid_dimension", "map_height_hu", "must be a finite number > 0"))
    if not isinstance(state.seed, int) or isinstance(state.seed, bool):
        issues.append(ValidationIssue("invalid_seed", "seed", "must be an integer"))
    if not isinstance(state.border_style, BorderStyle):
        issues.append(ValidationIssue("invalid_enum", "border_style", "unsupported border style"))
    for name, minimum in (("starting_tickets", 1), ("starting_resources", 0)):
        value = getattr(state, name)
        if not isinstance(value, int) or isinstance(value, bool) or not minimum <= value <= MAX_MATCH_VALUE:
            issues.append(
                ValidationIssue("invalid_match_setting", name, f"must be an integer from {minimum} to {MAX_MATCH_VALUE}")
            )
    if state.export_disp_power is not None:
        if isinstance(state.export_disp_power, bool) or state.export_disp_power not in (2, 3):
            issues.append(
                ValidationIssue("invalid_export_setting", "export_disp_power", "must be None, 2, or 3 (Power 4 is unsafe on playable terrain)")
            )
    if not _is_finite_number(state.export_tile_width_hu) or not (256.0 <= float(state.export_tile_width_hu) <= 2000.0):
        issues.append(
            ValidationIssue("invalid_export_setting", "export_tile_width_hu", "must be a finite number in [256, 2000] HU")
        )
    if not _is_finite_number(state.export_brush_depth_hu) or not (1.0 <= float(state.export_brush_depth_hu) <= 4096.0):
        issues.append(
            ValidationIssue("invalid_export_setting", "export_brush_depth_hu", "must be a finite number in [1, 4096] HU")
        )
    z_lo, z_hi = EXPORT_Z_OFFSET_RANGE_HU
    if not _is_finite_number(state.export_z_offset_hu) or not (z_lo <= float(state.export_z_offset_hu) <= z_hi):
        issues.append(
            ValidationIssue(
                "invalid_export_setting",
                "export_z_offset_hu",
                f"must be a finite number in [{z_lo:g}, {z_hi:g}] HU",
            )
        )
    if not isinstance(state.enable_terrain_vis_blockers, bool):
        issues.append(
            ValidationIssue("invalid_export_setting", "enable_terrain_vis_blockers", "must be a bool")
        )
    if not isinstance(state.map_config_text, str):
        issues.append(
            ValidationIssue("invalid_map_config", "map_config_text", "must be a string")
        )
    elif "\0" in state.map_config_text:
        issues.append(
            ValidationIssue("invalid_map_config", "map_config_text", "must not contain NUL bytes")
        )
    elif len(state.map_config_text) > MAX_MAP_CONFIG_CHARS:
        issues.append(
            ValidationIssue(
                "invalid_map_config",
                "map_config_text",
                f"must not exceed {MAX_MAP_CONFIG_CHARS} characters",
            )
        )
    if not isinstance(state.auto_cubemaps_enabled, bool):
        issues.append(
            ValidationIssue("invalid_export_setting", "auto_cubemaps_enabled", "must be a bool")
        )
    if not isinstance(state.skybox_3d_enabled, bool):
        issues.append(
            ValidationIssue("invalid_skybox_3d_setting", "skybox_3d_enabled", "must be a bool")
        )
    if not _is_finite_number(state.skybox_3d_ridge_scale) or not (0.25 <= float(state.skybox_3d_ridge_scale) <= 2.5):
        issues.append(
            ValidationIssue("invalid_skybox_3d_setting", "skybox_3d_ridge_scale", "must be a finite number in [0.25, 2.5]")
        )
    if isinstance(state.skybox_3d_inner_power, bool) or state.skybox_3d_inner_power not in (2, 3):
        issues.append(
            ValidationIssue(
                "invalid_skybox_3d_setting",
                "skybox_3d_inner_power",
                "must be 2 or 3 (Power 4 globally disables VBSP terrain physics compression)",
            )
        )
    if not isinstance(state.symmetry_mode, SymmetryMode):
        issues.append(ValidationIssue("invalid_enum", "symmetry_mode", "unsupported symmetry mode"))
    if not _is_finite_number(state.default_height_variation_hu) or float(state.default_height_variation_hu) < 0.0:
        issues.append(
            ValidationIssue(
                "invalid_height_variation",
                "default_height_variation_hu",
                "must be a finite number >= 0",
            )
        )
    _validate_prop_category_models(state.prop_category_models, issues)
    _validate_allowed_spawn_models(state.allowed_spawn_models, issues)
    if (
        isinstance(state.prop_catalog_version, bool)
        or not isinstance(state.prop_catalog_version, int)
        or state.prop_catalog_version < 1
    ):
        issues.append(
            ValidationIssue(
                "invalid_prop_catalog_version",
                "prop_catalog_version",
                "must be an integer >= 1",
            )
        )
    if state.skybox is not None:
        if not isinstance(state.skybox, SkyboxSettings):
            issues.append(ValidationIssue("invalid_type", "skybox", "expected SkyboxSettings or None"))
        else:
            for code, name, message in state.skybox.issues():
                issues.append(ValidationIssue(code, f"skybox.{name}", message))
    _validate_textures(state.textures, issues)
    _validate_base(state.be_base, Faction.BE, "be_base", issues)
    _validate_base(state.nf_base, Faction.NF, "nf_base", issues)
    resource_ids = _validate_resources(state.resources, issues)
    junction_ids = _validate_junctions(state.junctions, issues)
    _validate_build_plots(state.build_plots, issues)
    _validate_manual_props(state.manual_props, issues)
    _validate_generated_prop_overrides(state.generated_prop_overrides, issues)
    _validate_starter_building_overrides(state.starter_building_overrides, issues)
    _validate_prop_zones(state.prop_zones, issues)
    _validate_foliage_erase_strokes(state.foliage_erase_strokes, issues)
    _validate_map_zones(state.map_zones, issues)
    _validate_structures(state.structures, issues)
    _validate_mprefabs(state.mprefab_definitions, state.mprefab_instances, issues)
    if not isinstance(state.convex_brushes, Sequence) or isinstance(state.convex_brushes, (str, bytes)):
        issues.append(ValidationIssue("invalid_type", "convex_brushes", "expected a sequence of ConvexBrush"))
    else:
        seen_brush_ids: set[str] = set()
        for idx, brush in enumerate(state.convex_brushes):
            bpath = f"convex_brushes[{idx}]"
            if not isinstance(brush, ConvexBrush):
                issues.append(ValidationIssue("invalid_type", bpath, "expected a ConvexBrush"))
                continue
            if brush.brush_id in seen_brush_ids:
                issues.append(ValidationIssue("duplicate_id", f"{bpath}.brush_id", f"duplicate brush_id {brush.brush_id!r}"))
            else:
                seen_brush_ids.add(brush.brush_id)
    if not isinstance(state.brush_entities, Sequence) or isinstance(state.brush_entities, (str, bytes)):
        issues.append(ValidationIssue("invalid_type", "brush_entities", "expected a sequence of BrushEntityRecord"))
    else:
        seen_be_ids: set[str] = set()
        for idx, rec in enumerate(state.brush_entities):
            epath = f"brush_entities[{idx}]"
            if not isinstance(rec, BrushEntityRecord):
                issues.append(ValidationIssue("invalid_type", epath, "expected a BrushEntityRecord"))
                continue
            if rec.brush_entity_id in seen_be_ids:
                issues.append(
                    ValidationIssue("duplicate_id", f"{epath}.brush_entity_id", f"duplicate brush_entity_id {rec.brush_entity_id!r}")
                )
            else:
                seen_be_ids.add(rec.brush_entity_id)
    added_ents = getattr(state, "added_entities", ())
    if not isinstance(added_ents, Sequence) or isinstance(added_ents, (str, bytes)):
        issues.append(ValidationIssue("invalid_type", "added_entities", "expected a sequence of AddedEntity"))
    elif added_ents:
        from .scene.overlay_types import AddedEntity

        seen_ae_ids: set[str] = set()
        for idx, ent in enumerate(added_ents):
            apath = f"added_entities[{idx}]"
            if not isinstance(ent, AddedEntity):
                issues.append(ValidationIssue("invalid_type", apath, "expected an AddedEntity"))
                continue
            if ent.entity_id in seen_ae_ids:
                issues.append(
                    ValidationIssue("duplicate_id", f"{apath}.entity_id", f"duplicate entity_id {ent.entity_id!r}")
                )
            else:
                seen_ae_ids.add(ent.entity_id)
    used_ids = set(resource_ids)
    _validate_routes(
        state.routes,
        used_ids,
        resource_ids,
        junction_ids,
        {Faction.BE: state.be_base, Faction.NF: state.nf_base},
        issues,
    )

    settings = state.terrain_settings
    if not isinstance(settings, TerrainSettings):
        issues.append(ValidationIssue("invalid_type", "terrain_settings", "expected TerrainSettings"))
    else:
        if not isinstance(settings.style, TerrainStyle):
            issues.append(ValidationIssue("invalid_enum", "terrain_settings.style", "unsupported terrain style"))
        if not isinstance(settings.geology_profile, str) or not settings.geology_profile.strip():
            issues.append(
                ValidationIssue("invalid_geology_profile", "terrain_settings.geology_profile", "must be a non-empty string")
            )
        if not _is_finite_number(settings.terrain_height_hu) or settings.terrain_height_hu < 0:
            issues.append(ValidationIssue("invalid_height", "terrain_settings.terrain_height_hu", "must be a finite number >= 0"))
        if not isinstance(settings.wall_shape, WallShape):
            issues.append(ValidationIssue("invalid_enum", "terrain_settings.wall_shape", "unsupported wall shape"))
        if not isinstance(settings.variation, TerrainVariation):
            issues.append(ValidationIssue("invalid_enum", "terrain_settings.variation", "unsupported terrain variation"))
        if not _is_finite_number(settings.default_route_width_hu) or settings.default_route_width_hu <= 0:
            issues.append(
                ValidationIssue(
                    "invalid_width",
                    "terrain_settings.default_route_width_hu",
                    "must be a finite number > 0",
                )
            )
        if settings.side_route_width_hu is not None and (
            not _is_finite_number(settings.side_route_width_hu) or settings.side_route_width_hu <= 0
        ):
            issues.append(
                ValidationIssue(
                    "invalid_width",
                    "terrain_settings.side_route_width_hu",
                    "must be None or a finite number > 0",
                )
            )
        for pad_field in ("base_pad_radius_hu", "resource_pad_radius_hu", "resource_barracks_pad_radius_hu"):
            pad_value = getattr(settings, pad_field)
            if pad_value is not None and (not _is_finite_number(pad_value) or pad_value <= 0):
                issues.append(
                    ValidationIssue("invalid_radius", f"terrain_settings.{pad_field}", "must be None or a finite number > 0")
                )
        if settings.route_ramp_max_slope_deg is not None and (
            not _is_finite_number(settings.route_ramp_max_slope_deg)
            or float(settings.route_ramp_max_slope_deg) <= 0.0
            or float(settings.route_ramp_max_slope_deg) > 60.0
        ):
            issues.append(
                ValidationIssue(
                    "invalid_slope_threshold",
                    "terrain_settings.route_ramp_max_slope_deg",
                    "must be None or a finite number in (0, 60]",
                )
            )
        for relief_field, minimum in (
            ("floor_relief_hu", 0.0),
            ("floor_relief_wavelength_hu", 1.0),
            ("floor_detail_hu", 0.0),
            ("slope_irregularity_hu", 0.0),
            ("smoothing_sigma_hu", 0.0),
            ("junction_basin_radius_hu", 0.0),
            ("route_path_width_hu", 0.0),
            ("wall_roughness_hu", 0.0),
            ("floor_hills_hu", 0.0),
            ("cover_density", 0.0),
            ("tree_amount", 0.0),
            ("bush_amount", 0.0),
            ("rock_amount", 0.0),
            ("field_tree_amount", 0.0),
            ("route_path_jitter_hu", 0.0),
            ("edge_ridge_hu", 0.0),
            ("route_track_width_hu", 0.0),
            ("ground_patch_strength", 0.0),
            ("wall_terrace_hu", 0.0),
            ("wall_erosion_hu", 0.0),
        ):
            relief_value = getattr(settings, relief_field)
            if not _is_finite_number(relief_value) or relief_value < minimum or (minimum > 0 and relief_value <= 0):
                issues.append(
                    ValidationIssue("invalid_relief", f"terrain_settings.{relief_field}", f"must be a finite number >= {minimum:g}")
                )
        if not isinstance(settings.walkability_overrides, tuple) or not all(
            isinstance(item, tuple)
            and len(item) == 3
            and _is_finite_number(item[0])
            and _is_finite_number(item[1])
            and isinstance(item[2], bool)
            for item in settings.walkability_overrides
        ):
            issues.append(
                ValidationIssue(
                    "invalid_walkability_override",
                    "terrain_settings.walkability_overrides",
                    "must be a tuple of (x, y, walkable) with finite x/y and boolean walkable",
                )
            )
        if not isinstance(settings.walkability_brush_strokes, tuple):
            issues.append(
                ValidationIssue(
                    "invalid_walkability_brush_stroke",
                    "terrain_settings.walkability_brush_strokes",
                    "must be a tuple of WalkabilityBrushStroke",
                )
            )
        else:
            for b_index, stroke in enumerate(settings.walkability_brush_strokes):
                b_path = f"terrain_settings.walkability_brush_strokes[{b_index}]"
                if not isinstance(stroke, WalkabilityBrushStroke):
                    issues.append(
                        ValidationIssue("invalid_walkability_brush_stroke", b_path, "expected a WalkabilityBrushStroke")
                    )
                    continue
                if not isinstance(stroke.blocked, bool):
                    issues.append(
                        ValidationIssue("invalid_walkability_brush_stroke", f"{b_path}.blocked", "must be a bool")
                    )
                if not isinstance(stroke.points, tuple) or not stroke.points:
                    issues.append(
                        ValidationIssue(
                            "invalid_walkability_brush_stroke",
                            f"{b_path}.points",
                            "must have at least one Point2D",
                        )
                    )
                else:
                    for p_index, pt in enumerate(stroke.points):
                        _validate_point(pt, f"{b_path}.points[{p_index}]", issues)
                if not _is_finite_number(stroke.radius_hu) or stroke.radius_hu <= 0:
                    issues.append(
                        ValidationIssue("invalid_radius", f"{b_path}.radius_hu", "must be a finite number > 0")
                    )
                if not isinstance(stroke.raise_terrain, bool):
                    issues.append(
                        ValidationIssue("invalid_walkability_brush_stroke", f"{b_path}.raise_terrain", "must be a bool")
                    )
        if not isinstance(settings.sculpt_strokes, tuple):
            issues.append(
                ValidationIssue(
                    "invalid_sculpt_stroke",
                    "terrain_settings.sculpt_strokes",
                    "must be a tuple of SculptStroke",
                )
            )
        else:
            for s_index, stroke in enumerate(settings.sculpt_strokes):
                s_path = f"terrain_settings.sculpt_strokes[{s_index}]"
                if not isinstance(stroke, SculptStroke):
                    issues.append(ValidationIssue("invalid_sculpt_stroke", s_path, "expected a SculptStroke"))
                    continue
                if not isinstance(stroke.kind, SculptKind):
                    issues.append(ValidationIssue("invalid_enum", f"{s_path}.kind", "unsupported sculpt kind"))
                if not isinstance(stroke.points, tuple) or not stroke.points:
                    issues.append(ValidationIssue("invalid_sculpt_stroke", f"{s_path}.points", "must have at least one Point2D"))
                elif stroke.kind in (SculptKind.RAMP, SculptKind.CLIFF) and len(stroke.points) < 2:
                    issues.append(ValidationIssue("invalid_sculpt_stroke", f"{s_path}.points", f"{stroke.kind.value.lower()} strokes require at least two endpoints (A -> B)"))
                elif stroke.kind is SculptKind.POCKET and len(stroke.points) < 3:
                    issues.append(ValidationIssue("invalid_sculpt_stroke", f"{s_path}.points", "pocket strokes require 3 anchor points (center, front, side)"))
                else:
                    for p_index, pt in enumerate(stroke.points):
                        _validate_point(pt, f"{s_path}.points[{p_index}]", issues)
                if not _is_finite_number(stroke.radius_hu) or stroke.radius_hu <= 0:
                    issues.append(ValidationIssue("invalid_radius", f"{s_path}.radius_hu", "must be a finite number > 0"))
                if not _is_finite_number(stroke.strength) or stroke.strength <= 0:
                    issues.append(ValidationIssue("invalid_sculpt_stroke", f"{s_path}.strength", "must be a finite number > 0"))
                if stroke.target_height_hu is not None and not _is_finite_number(stroke.target_height_hu):
                    issues.append(ValidationIssue("invalid_height", f"{s_path}.target_height_hu", "must be a finite number or None"))
                if not isinstance(stroke.falloff, SculptFalloff):
                    issues.append(ValidationIssue("invalid_enum", f"{s_path}.falloff", "unsupported sculpt falloff"))
        if settings.heightmap_path is not None and not _is_non_empty_string(settings.heightmap_path):
            issues.append(
                ValidationIssue(
                    "invalid_heightmap_path",
                    "terrain_settings.heightmap_path",
                    "must be a non-empty string when provided",
                )
            )
        min_height = settings.heightmap_min_hu
        max_height = settings.heightmap_max_hu
        if (min_height is None) != (max_height is None):
            issues.append(
                ValidationIssue(
                    "incomplete_heightmap_range",
                    "terrain_settings",
                    "heightmap_min_hu and heightmap_max_hu must be provided together",
                )
            )
        elif min_height is not None and max_height is not None:
            if not _is_finite_number(min_height) or not _is_finite_number(max_height):
                issues.append(
                    ValidationIssue(
                        "invalid_heightmap_range",
                        "terrain_settings",
                        "heightmap HU range must contain finite numbers",
                    )
                )
            elif max_height < min_height:
                issues.append(
                    ValidationIssue(
                        "invalid_heightmap_range",
                        "terrain_settings",
                        "heightmap_max_hu must be >= heightmap_min_hu",
                    )
                )
        if not _is_finite_number(settings.heightmap_blend) or not (0.0 <= float(settings.heightmap_blend) <= 1.0):
            issues.append(
                ValidationIssue(
                    "invalid_heightmap_blend",
                    "terrain_settings.heightmap_blend",
                    "must be a finite number in [0, 1]",
                )
            )
        if settings.water_level_hu is not None and not _is_finite_number(settings.water_level_hu):
            issues.append(
                ValidationIssue(
                    "invalid_water_level",
                    "terrain_settings.water_level_hu",
                    "must be a finite number or None",
                )
            )
    analysis_settings = state.terrain_analysis_settings
    if not isinstance(analysis_settings, TerrainAnalysisSettings):
        issues.append(ValidationIssue("invalid_type", "terrain_analysis_settings", "expected TerrainAnalysisSettings"))
    else:
        threshold = analysis_settings.max_slope_degrees
        if threshold is not None and (not _is_finite_number(threshold) or threshold < 0):
            issues.append(
                ValidationIssue(
                    "invalid_slope_threshold",
                    "terrain_analysis_settings.max_slope_degrees",
                    "must be a finite number >= 0 or null",
                )
            )
        spacing = analysis_settings.sampling_spacing_hu
        if spacing is not None and (not _is_finite_number(spacing) or spacing <= 0):
            issues.append(
                ValidationIssue(
                    "invalid_sampling_spacing",
                    "terrain_analysis_settings.sampling_spacing_hu",
                    "must be a finite number > 0 or null",
                )
            )
    for name in ("minimap_width_px", "minimap_height_px"):
        value = getattr(state, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            issues.append(ValidationIssue("invalid_minimap_dimension", name, "must be an integer >= 2"))
    terrain = state.terrain_result
    if terrain is not None:
        if not isinstance(terrain, TerrainResult):
            issues.append(ValidationIssue("invalid_type", "terrain_result", "expected a TerrainResult or null"))
        else:
            field = terrain.heightfield
            if not isinstance(field, HeightField):
                issues.append(ValidationIssue("invalid_type", "terrain_result.heightfield", "expected a HeightField"))
            else:
                metadata = terrain.metadata
                if not _is_finite_number(metadata.min_height_hu) or not _is_finite_number(metadata.max_height_hu):
                    issues.append(ValidationIssue("invalid_terrain_metadata", "terrain_result.metadata", "height metadata must be finite"))
                elif metadata.max_height_hu < metadata.min_height_hu:
                    issues.append(ValidationIssue("invalid_terrain_metadata", "terrain_result.metadata", "max height must be >= min height"))
                elif not math.isclose(metadata.min_height_hu, float(field.values.min()), rel_tol=0.0, abs_tol=1e-9) or not math.isclose(
                    metadata.max_height_hu, float(field.values.max()), rel_tol=0.0, abs_tol=1e-9
                ):
                    issues.append(ValidationIssue("terrain_metadata_mismatch", "terrain_result.metadata", "height metadata must match the HeightField"))
                if not isinstance(metadata.route_ids, tuple) or not all(isinstance(route_id, str) for route_id in metadata.route_ids):
                    issues.append(ValidationIssue("invalid_terrain_metadata", "terrain_result.metadata.route_ids", "route_ids must be a tuple of strings"))
                if not isinstance(terrain.style, TerrainStyle):
                    issues.append(ValidationIssue("invalid_enum", "terrain_result.style", "unsupported terrain style"))
                if not math.isclose(field.world_width_hu, state.map_width_hu, rel_tol=0.0, abs_tol=1e-9):
                    issues.append(ValidationIssue("terrain_dimension_mismatch", "terrain_result.heightfield.world_width_hu", "must match map_width_hu"))
                if not math.isclose(field.world_height_hu, state.map_height_hu, rel_tol=0.0, abs_tol=1e-9):
                    issues.append(ValidationIssue("terrain_dimension_mismatch", "terrain_result.heightfield.world_height_hu", "must match map_height_hu"))
                if isinstance(settings, TerrainSettings) and terrain.style is not settings.style:
                    issues.append(ValidationIssue("terrain_style_mismatch", "terrain_result.style", "must match terrain_settings.style"))
    return tuple(issues)


def _validate_textures(textures: object, issues: list[ValidationIssue]) -> None:
    if textures is None:
        return
    if not isinstance(textures, TextureSettings):
        issues.append(ValidationIssue("invalid_type", "textures", "expected TextureSettings or None"))
        return
    slots = textures.slots
    if not isinstance(slots, TextureSlots):
        issues.append(ValidationIssue("invalid_type", "textures.slots", "expected TextureSlots"))
    else:
        for attr in (
            "main_material",
            "path_material",
            "skybox_3d_material",
            "track_overlay_material",
            "border_material",
        ):
            val = getattr(slots, attr)
            if val is not None and not is_valid_material_name(val):
                issues.append(ValidationIssue("invalid_material", f"textures.slots.{attr}", "must be a valid VMF-safe material name"))
        if slots.decal_materials is not None:
            if not isinstance(slots.decal_materials, Sequence) or isinstance(slots.decal_materials, (str, bytes)):
                issues.append(ValidationIssue("invalid_type", "textures.slots.decal_materials", "expected a sequence of material strings"))
            else:
                for idx, mat in enumerate(slots.decal_materials):
                    if not is_valid_material_name(mat):
                        issues.append(ValidationIssue("invalid_material", f"textures.slots.decal_materials[{idx}]", "must be a valid VMF-safe material name"))
        if not isinstance(slots.auto_seamless, bool):
            issues.append(ValidationIssue("invalid_type", "textures.slots.auto_seamless", "must be a boolean"))
        if slots.seamless_repeat_hu is not None:
            low, high = SEAMLESS_REPEAT_HU_RANGE
            if not _is_finite_number(slots.seamless_repeat_hu) or not (low <= float(slots.seamless_repeat_hu) <= high):
                issues.append(ValidationIssue("invalid_seamless_repeat", "textures.slots.seamless_repeat_hu", f"must lie in [{low}, {high}]"))
    look = textures.look
    if not isinstance(look, TextureBlendLook):
        issues.append(ValidationIssue("invalid_type", "textures.look", "expected TextureBlendLook"))
    else:
        for attr, bounds in (
            ("slope_threshold_degrees", SLOPE_THRESHOLD_RANGE_DEG),
            ("altitude_blend_strength", ALTITUDE_BLEND_RANGE),
            ("route_base_wear", ROUTE_BASE_WEAR_RANGE),
            ("track_width_scale", TRACK_WIDTH_SCALE_RANGE),
            ("concavity_snow_strength", CONCAVITY_SNOW_RANGE),
            ("wind_lee_snow_strength", WIND_LEE_SNOW_RANGE),
        ):
            val = getattr(look, attr)
            if not _is_finite_number(val) or not (bounds[0] <= float(val) <= bounds[1]):
                issues.append(ValidationIssue("invalid_look_value", f"textures.look.{attr}", f"must lie in [{bounds[0]}, {bounds[1]}]"))
        if not isinstance(look.track_overlay_mode, str) or look.track_overlay_mode not in TRACK_OVERLAY_MODES:
            issues.append(
                ValidationIssue(
                    "invalid_look_value",
                    "textures.look.track_overlay_mode",
                    f"must be one of {TRACK_OVERLAY_MODES}",
                )
            )
        if look.ground_noise_strength is not None:
            low, high = GROUND_NOISE_RANGE
            if not _is_finite_number(look.ground_noise_strength) or not (low <= float(look.ground_noise_strength) <= high):
                issues.append(ValidationIssue("invalid_look_value", "textures.look.ground_noise_strength", f"must lie in [{low}, {high}]"))
    atmos = textures.atmosphere
    if atmos is not None:
        if not isinstance(atmos, BiomeAtmosphere):
            issues.append(ValidationIssue("invalid_type", "textures.atmosphere", "expected BiomeAtmosphere or None"))
        else:
            for code, field_name, message in atmos.issues():
                issues.append(ValidationIssue(code, f"textures.atmosphere.{field_name}", message))
    paint_strokes = textures.paint_strokes
    if not isinstance(paint_strokes, tuple):
        issues.append(ValidationIssue("invalid_type", "textures.paint_strokes", "expected a tuple of TexturePaintStroke"))
    else:
        for idx, stroke in enumerate(paint_strokes):
            sp = f"textures.paint_strokes[{idx}]"
            if not isinstance(stroke, TexturePaintStroke):
                issues.append(ValidationIssue("invalid_type", sp, "expected a TexturePaintStroke"))
                continue
            if not isinstance(stroke.mode, TexturePaintMode):
                issues.append(ValidationIssue("invalid_enum", f"{sp}.mode", "unsupported texture paint mode"))
            if not isinstance(stroke.points, tuple) or not stroke.points:
                issues.append(ValidationIssue("invalid_paint_stroke", f"{sp}.points", "must have at least one Point2D"))
            else:
                for p_idx, pt in enumerate(stroke.points):
                    _validate_point(pt, f"{sp}.points[{p_idx}]", issues)
            if not _is_finite_number(stroke.radius_hu) or float(stroke.radius_hu) <= 0.0:
                issues.append(ValidationIssue("invalid_radius", f"{sp}.radius_hu", "must be a finite number > 0"))
            lo_s, hi_s = TEXTURE_PAINT_STRENGTH_RANGE
            if not _is_finite_number(stroke.strength) or not (lo_s <= float(stroke.strength) <= hi_s):
                issues.append(ValidationIssue("invalid_paint_stroke", f"{sp}.strength", f"must lie in [{lo_s}, {hi_s}]"))
            lo_h, hi_h = TEXTURE_PAINT_HARDNESS_RANGE
            if not _is_finite_number(stroke.hardness) or not (lo_h <= float(stroke.hardness) <= hi_h):
                issues.append(ValidationIssue("invalid_paint_stroke", f"{sp}.hardness", f"must lie in [{lo_h}, {hi_h}]"))


DEFAULT_RAMP_FEASIBILITY_MAX_SLOPE_DEG = 30.0


def _endpoint_elevation_hu(
    state: ProjectState,
    endpoint: RouteEndpoint | None,
    resource_heights: dict[str, float],
    junction_heights: dict[str, float],
) -> float | None:
    if endpoint is None:
        return None
    if endpoint.kind is EndpointKind.BASE:
        base = (
            state.be_base
            if endpoint.node_id == Faction.BE.value
            else (state.nf_base if endpoint.node_id == Faction.NF.value else None)
        )
        if base is not None and _is_finite_number(base.base_height):
            return float(base.base_height)
        return 0.0
    if endpoint.kind is EndpointKind.RESOURCE:
        return resource_heights.get(endpoint.node_id)
    if endpoint.kind is EndpointKind.JUNCTION:
        return junction_heights.get(endpoint.node_id)
    return None


def _route_polyline_length_hu(route: Route) -> float:
    total = 0.0
    for first, second in zip(route.points, route.points[1:]):
        total += math.hypot(float(second.x) - float(first.x), float(second.y) - float(first.y))
    return total


def validate_ramp_feasibility(
    state: ProjectState,
    *,
    max_slope_degrees: float | None = None,
) -> tuple[ValidationIssue, ...]:
    """Return non-blocking warnings for routes whose endpoint height delta exceeds a walkable/drivable grade."""

    if not isinstance(state, ProjectState):
        return ()
    if max_slope_degrees is not None:
        limit_deg = float(max_slope_degrees)
    elif state.terrain_settings.route_ramp_max_slope_deg is not None:
        limit_deg = float(state.terrain_settings.route_ramp_max_slope_deg)
    else:
        limit_deg = DEFAULT_RAMP_FEASIBILITY_MAX_SLOPE_DEG
    if not math.isfinite(limit_deg) or limit_deg <= 0.0:
        limit_deg = DEFAULT_RAMP_FEASIBILITY_MAX_SLOPE_DEG

    resource_heights = {r.resource_id: float(r.base_height) for r in state.resources if _is_finite_number(r.base_height)}
    junction_heights = {j.junction_id: float(j.base_height) for j in state.junctions if _is_finite_number(j.base_height)}
    warnings: list[ValidationIssue] = []
    for index, route in enumerate(state.routes):
        if not isinstance(route, Route):
            continue
        z0 = _endpoint_elevation_hu(state, route.start_endpoint, resource_heights, junction_heights)
        z1 = _endpoint_elevation_hu(state, route.end_endpoint, resource_heights, junction_heights)
        if z0 is None or z1 is None:
            continue
        dz = abs(z1 - z0)
        if dz <= 1e-6:
            continue
        length = _route_polyline_length_hu(route)
        grade_deg = 90.0 if length <= 1e-6 else math.degrees(math.atan2(dz, length))
        if grade_deg > limit_deg + 1e-6:
            warnings.append(
                ValidationIssue(
                    code="infeasible_ramp_grade",
                    path=f"routes[{index}]",
                    message=(
                        f"route '{route.route_id}' requires {grade_deg:.1f} deg longitudinal slope "
                        f"({dz:.0f} HU elevation change over {length:.0f} HU), exceeding the {limit_deg:.1f} deg limit"
                    ),
                    severity="warning",
                )
            )
    return tuple(warnings)


def validate_water_clearance(state: ProjectState) -> tuple[ValidationIssue, ...]:
    """Return non-blocking warnings when bases/nodes drop to or below sea level on water archetypes."""

    if not isinstance(state, ProjectState):
        return ()
    style = state.terrain_settings.style
    if style is TerrainStyle.COAST:
        base_clearance_hu = 96.0
        resource_clearance_hu = 68.0
        junction_clearance_hu = 68.0
    elif style is TerrainStyle.ISLANDS:
        base_clearance_hu = 152.0
        resource_clearance_hu = 128.0
        junction_clearance_hu = 124.0
    else:
        return ()

    warnings: list[ValidationIssue] = []
    for attr, label, base in (
        ("be_base", "BE base", state.be_base),
        ("nf_base", "NF base", state.nf_base),
    ):
        if base is not None and _is_finite_number(base.base_height) and float(base.base_height) <= -base_clearance_hu:
            warnings.append(
                ValidationIssue(
                    code="submerged_base_height",
                    path=f"{attr}.base_height",
                    message=(
                        f"{label} height ({float(base.base_height):+.0f} HU) drops at or below water level "
                        f"on {style.value} terrain (safe minimum > -{base_clearance_hu:.0f} HU)"
                    ),
                    severity="warning",
                )
            )
    for index, resource in enumerate(state.resources):
        if _is_finite_number(resource.base_height) and float(resource.base_height) <= -resource_clearance_hu:
            warnings.append(
                ValidationIssue(
                    code="submerged_node_height",
                    path=f"resources[{index}].base_height",
                    message=(
                        f"resource '{resource.resource_id}' height ({float(resource.base_height):+.0f} HU) "
                        f"drops at or below water level on {style.value} terrain"
                    ),
                    severity="warning",
                )
            )
    for index, junction in enumerate(state.junctions):
        if _is_finite_number(junction.base_height) and float(junction.base_height) <= -junction_clearance_hu:
            warnings.append(
                ValidationIssue(
                    code="submerged_node_height",
                    path=f"junctions[{index}].base_height",
                    message=(
                        f"junction '{junction.junction_id}' height ({float(junction.base_height):+.0f} HU) "
                        f"drops at or below water level on {style.value} terrain"
                    ),
                    severity="warning",
                )
            )
    return tuple(warnings)


ORIGIN_AMMO_BOX_XY_RADIUS_HU = 256.0
ORIGIN_AMMO_BOX_Z_TOLERANCE_HU = 128.0


def _distance_origin_to_segment_2d(
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> tuple[float, float, float, float]:
    """Return ``(distance, t, closest_x, closest_y)`` from XY ``(0, 0)`` to segment ``a -> b``."""

    dx = bx - ax
    dy = by - ay
    len_sq = dx * dx + dy * dy
    if len_sq <= 1e-12:
        return (math.hypot(ax, ay), 0.0, ax, ay)
    t = max(0.0, min(1.0, -(ax * dx + ay * dy) / len_sq))
    cx = ax + t * dx
    cy = ay + t * dy
    return (math.hypot(cx, cy), t, cx, cy)


def _sample_field_world_safe(field: HeightField | None, x: float, y: float) -> float | None:
    if field is None:
        return None
    half_w = field.world_width_hu / 2.0
    half_h = field.world_height_hu / 2.0
    if -half_w <= x <= half_w and -half_h <= y <= half_h:
        try:
            return float(field.sample_world(x, y))
        except ValueError:
            return None
    return None


def validate_origin_clearance(
    state: ProjectState,
    *,
    xy_radius_hu: float = ORIGIN_AMMO_BOX_XY_RADIUS_HU,
    z_tolerance_hu: float = ORIGIN_AMMO_BOX_Z_TOLERANCE_HU,
) -> tuple[ValidationIssue, ...]:
    """Return a non-blocking warning if exported terrain or layout passes near world ``(0, 0, 0)``.

    In Empires (Source Engine), dropped ammo boxes / crates with uninitialized origins can spawn
    at ``(0, 0, 0)`` and block vehicles or infantry if playable geometry crosses that coordinate.
    Applying a non-zero ``ProjectState.export_z_offset_hu`` (default ``+1024 HU``) lifts the
    entire exported map safely away from ``(0, 0, 0)``.
    """

    if not isinstance(state, ProjectState):
        return ()
    if not _is_finite_number(state.export_z_offset_hu):
        return ()
    z_offset = float(state.export_z_offset_hu)
    xy_radius = max(0.0, float(xy_radius_hu))
    z_tol = max(0.0, float(z_tolerance_hu))

    field: HeightField | None = (
        state.terrain_result.heightfield
        if state.terrain_result is not None and isinstance(state.terrain_result.heightfield, HeightField)
        else None
    )

    hazards: list[str] = []
    closest_abs_z: float | None = None

    def _record(label: str, shifted_z: float) -> None:
        nonlocal closest_abs_z
        hazards.append(label)
        az = abs(shifted_z)
        if closest_abs_z is None or az < closest_abs_z:
            closest_abs_z = az

    # 1. Committed playable heightfield in a neighborhood around XY (0, 0)
    if field is not None:
        rx = min(xy_radius, field.world_width_hu / 2.0)
        ry = min(xy_radius, field.world_height_hu / 2.0)
        sample_xs = (-rx, -0.5 * rx, 0.0, 0.5 * rx, rx)
        sample_ys = (-ry, -0.5 * ry, 0.0, 0.5 * ry, ry)
        shifted_zs: list[float] = []
        for sx in sample_xs:
            for sy in sample_ys:
                val = _sample_field_world_safe(field, sx, sy)
                if val is not None:
                    shifted_zs.append(val + z_offset)
        if shifted_zs:
            z_min = min(shifted_zs)
            z_max = max(shifted_zs)
            if z_min <= z_tol and z_max >= -z_tol:
                if z_min <= 0.0 <= z_max:
                    _record("playable terrain near (0, 0)", 0.0)
                else:
                    nearest = z_min if abs(z_min) < abs(z_max) else z_max
                    _record(f"playable terrain near (0, 0) at Z={nearest:+.0f} HU", nearest)

    # 2. Bases
    for label, base in (("BE base", state.be_base), ("NF base", state.nf_base)):
        if base is None or not (_is_finite_number(base.x) and _is_finite_number(base.y)):
            continue
        bx, by = float(base.x), float(base.y)
        if math.hypot(bx, by) <= max(xy_radius, 512.0):
            sampled = _sample_field_world_safe(field, bx, by)
            base_z = sampled if sampled is not None else (float(base.base_height) if _is_finite_number(base.base_height) else 0.0)
            shifted_z = base_z + z_offset
            if abs(shifted_z) <= z_tol:
                _record(f"{label} (Z={shifted_z:+.0f} HU)", shifted_z)

    # 3. Resources
    resource_heights: dict[str, float] = {}
    for resource in state.resources:
        if _is_finite_number(resource.base_height):
            resource_heights[resource.resource_id] = float(resource.base_height)
        if not (_is_finite_number(resource.x) and _is_finite_number(resource.y)):
            continue
        rx_pt, ry_pt = float(resource.x), float(resource.y)
        if math.hypot(rx_pt, ry_pt) <= xy_radius:
            sampled = _sample_field_world_safe(field, rx_pt, ry_pt)
            res_z = sampled if sampled is not None else resource_heights.get(resource.resource_id, 0.0)
            shifted_z = res_z + z_offset
            if abs(shifted_z) <= z_tol:
                _record(f"resource '{resource.resource_id}' (Z={shifted_z:+.0f} HU)", shifted_z)

    # 4. Junctions
    junction_heights: dict[str, float] = {}
    for junction in state.junctions:
        if _is_finite_number(junction.base_height):
            junction_heights[junction.junction_id] = float(junction.base_height)
        if not (_is_finite_number(junction.x) and _is_finite_number(junction.y)):
            continue
        jx, jy = float(junction.x), float(junction.y)
        j_radius = float(junction.radius) if junction.radius is not None and _is_finite_number(junction.radius) else 0.0
        if math.hypot(jx, jy) <= max(xy_radius, j_radius):
            sampled = _sample_field_world_safe(field, jx, jy)
            j_z = sampled if sampled is not None else junction_heights.get(junction.junction_id, 0.0)
            shifted_z = j_z + z_offset
            if abs(shifted_z) <= z_tol:
                _record(f"junction '{junction.junction_id}' (Z={shifted_z:+.0f} HU)", shifted_z)

    # 5. Routes
    for route in state.routes:
        if not isinstance(route, Route) or len(route.points) < 2:
            continue
        route_radius = max(
            xy_radius,
            0.5 * float(route.width_hu) if _is_finite_number(route.width_hu) else 0.0,
        )
        z0 = _endpoint_elevation_hu(state, route.start_endpoint, resource_heights, junction_heights)
        z1 = _endpoint_elevation_hu(state, route.end_endpoint, resource_heights, junction_heights)
        start_z = 0.0 if z0 is None else z0
        end_z = start_z if z1 is None else z1
        total_len = _route_polyline_length_hu(route)
        traveled = 0.0
        hit = False
        for p_a, p_b in zip(route.points, route.points[1:]):
            if not (
                isinstance(p_a, Point2D)
                and isinstance(p_b, Point2D)
                and _is_finite_number(p_a.x)
                and _is_finite_number(p_a.y)
                and _is_finite_number(p_b.x)
                and _is_finite_number(p_b.y)
            ):
                continue
            ax, ay = float(p_a.x), float(p_a.y)
            bx, by = float(p_b.x), float(p_b.y)
            seg_len = math.hypot(bx - ax, by - ay)
            dist, t, cx, cy = _distance_origin_to_segment_2d(ax, ay, bx, by)
            if dist <= route_radius:
                sampled = _sample_field_world_safe(field, cx, cy)
                if sampled is not None:
                    shifted_z = sampled + z_offset
                else:
                    frac = (traveled + t * seg_len) / total_len if total_len > 1e-6 else 0.0
                    shifted_z = (start_z + frac * (end_z - start_z)) + z_offset
                if abs(shifted_z) <= z_tol:
                    _record(f"route '{route.route_id}' (Z={shifted_z:+.0f} HU)", shifted_z)
                    hit = True
                    break
            traveled += seg_len
        if hit:
            continue

    if not hazards:
        return ()

    preview_items = ", ".join(hazards[:3])
    if len(hazards) > 3:
        preview_items = f"{preview_items} (+{len(hazards) - 3} more)"
    return (
        ValidationIssue(
            code="origin_ammo_box_hazard",
            path="export_z_offset_hu",
            message=(
                f"Exported playable geometry passes within ±{z_tol:.0f} HU of world origin (0, 0, 0) "
                f"({preview_items}; export_z_offset_hu={z_offset:+.0f} HU). "
                "Empires can spawn blocking ammo boxes at (0, 0, 0); keep export_z_offset_hu non-zero "
                "(e.g. +1024 HU) to stay clear."
            ),
            severity="warning",
        ),
    )


def validate_project_warnings(state: ProjectState) -> tuple[ValidationIssue, ...]:
    """Return all non-blocking validation warnings for ``state`` (e.g. infeasible ramp grades, submerged nodes, origin clearance)."""

    return (
        *validate_ramp_feasibility(state),
        *validate_water_clearance(state),
        *validate_origin_clearance(state),
    )


def ensure_valid(state: ProjectState) -> ProjectState:
    """Raise a structured error if ``state`` is invalid, otherwise return it."""

    issues = validate_project_state(state)
    if issues:
        raise StateValidationError(issues)
    return state
