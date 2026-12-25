"""Deterministic Empires starter-candidate VMF translation.

This module is deliberately a Source-layer adapter.  It consumes one
committed Core ``TerrainResult`` and the immutable layout in ``ProjectState``
and emits a small, fixed Empires entity set.  It does not claim that the
result is a playable map: compiler success and an in-game runtime smoke test
remain separate acceptance stages.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
import math
from pathlib import Path
from threading import Lock
from typing import Iterable, Mapping

import numpy as np

from core import (
    Base,
    CoreError,
    EndpointKind,
    Faction,
    HeightField,
    Point2D,
    ProjectState,
    Resource,
    RouteType,
    StarterBuildingKind,
    StarterBuildingOverride,
    TerrainResult,
    TerrainStyle,
    commander_asymmetry_warning,
    ensure_valid,
    landscape_profile,
    starter_base_auto_yaw_degrees,
    starter_building_id,
    starter_building_override_map,
)
from core.skybox_settings import DEFAULT_FOG_MAX_DENSITY
from core.texture_settings import BUILTIN_TEXTURE_PRESETS, SLOPE_BLEND_BAND_DEG, implicit_biome_preset
from core.validation import validate_origin_clearance

from .errors import SourceExportError
from .base_dressing import BaseDressingAnchor, build_base_dressing_entities, embed_starter_building_z
from .block_zones import build_procedural_block_zone_brushes, build_procedural_map_zone_outputs
from .bsp_budget import estimate_generated_usage
from .displacement.alpha import (
    alpine_curvature_snow_alpha_mask,
    altitude_alpha_mask,
    apply_texture_paint_to_fields,
    base_apron_alpha_mask,
    beach_sand_alpha_mask,
    building_foundation_apron_alpha_mask,
    combine_alpha_masks,
    mountain_fortress_pass_road_mask,
    patch_alpha_mask,
    route_alpha_mask,
    shoreline_alpha_mask,
    slope_alpha_mask,
)
from .compiler.detail_vbsp import DETAIL_VBSP_NAME
from .compiler.lighting import (
    DEFAULT_AMBIENT_LIGHT,
    DEFAULT_SUN_LIGHT,
    DEFAULT_SUN_PITCH_DEGREES,
    DEFAULT_SUN_SPREAD_ANGLE,
    DEFAULT_SUN_YAW_DEGREES,
    build_env_sun_entity,
    build_fog_controller_entity,
    build_light_environment_entity,
    build_synced_atmosphere_setup,
    build_tonemap_entities,
    synchronize_sky_camera_fog,
)
from core.props import (
    PropSettings,
    all_prop_placements,
    filter_procedural_props_by_allowed_models,
    propose_props,
    tree_rock_min_distance_hu,
    vista_blockade_placements,
)
from core.prop_zones import filter_prop_placements_by_exclusions
from core.terrain.canyon import VistaOpening, canyon_vista_openings, vista_opening_mask
from core.terrain.generator import endpoint_points
from core.terrain.noise import smooth_value_noise
from core.terrain.skybox_ring import DEFAULT_RIDGE_HEIGHT_HU, SkyboxRingSettings
from .cliff_overlays import build_cliff_overlays
from .cubemaps import (
    CubemapFallbackAssets,
    CubemapPlan,
    build_auto_cubemaps_bundle,
)
from .environment_dressing import (
    SOUNDSCAPE_GENERIC_OUTDOOR,
    build_woodland_and_roadside_accents,
    build_zone_soundscape_entities,
)
from .material_catalog import MaterialCatalog
from .path_overlays import (
    MAX_OVERLAYS,
    TRACK_MATERIAL,
    TRACK_OVERLAY_MEANDER_HU,
    TRACK_VISIBLE_WIDTH_FRACTION,
    build_path_overlays,
)
from .prop_catalog import build_prop_entities
from .export import (
    EMPIRES_TERRAIN_MATERIAL,
    SourceExportSettings,
    build_vmf_document,
    validate_z_offset_bounds,
    write_vmf_file,
)
from .shoreline_overlays import build_shoreline_wave_overlays
from .size_budget import (
    LIGHTMAP_SAFE_MAX_TILE_HU,
    MapSizeBudget,
    MapSizeBudgetProfile,
    calculate_aligned_map_size_budget,
    calculate_map_size_budget,
)
from .vmf.document import VMFDocument, VMFEntity, VersionInfo, Visgroup, World
from .vmf.ids import DeterministicIdAllocator
from .vmf.writer import VMFWriter, format_float
from .skybox_2d import SkyboxAtmosphere
from .skybox_3d import build_skybox_3d
from .skybox_detailsprites import COMBINED_DETAIL_MATERIAL
from .terrain_materials import (
    SEAMLESS_CLIFF_GRASS_MATERIAL,
    SEAMLESS_COAST_SAND_GRASS_MATERIAL,
    SEAMLESS_DIRT_GRASS_MATERIAL,
    register_dynamic_terrain_material,
    register_dynamic_terrain_vtf,
    resolve_seamless_material,
)
from .water_cubemap import (
    build_cheap_skybox_water_vmt_text,
    build_wrapped_water_vmt_text,
    generate_water_cubemap_vtf_bytes,
    skybox_water_material_name_for,
    water_cubemap_texture_name,
    water_material_name_for,
)
from .mprefab_bundle import VISGROUP_MAPIRE_MPREFAB_VIS, materialize_mprefabs_vmf
from .mprefab_export import sanitize_entities_against_nodraw_vis_solids
from .convex_brush_vmf import materialize_convex_brushes_procedural
from .structures_vmf import (
    StructuresVMFPlan,
    materialize_structures_vmf,
    plan_structures_vmf,
)
from .vis_optimization import (
    DEFAULT_VIS_OPTIMIZATION_SETTINGS,
    VisOptimizationPlan,
    VisOptimizationSettings,
    VisOptimizationSummary,
    materialize_vis_optimization,
    plan_vis_optimization,
    summarize_vis_optimization,
)
from .water import DEFAULT_WATER_MATERIAL, build_water_geometry
from .world_hull import SOURCE_MAX_COORD_HU, build_vista_clip_brushes, build_world_hull


BE = Faction.BE
NF = Faction.NF

BUILDING_LAYOUTS: tuple[str, ...] = ("behind", "across")

# Hard safety cap on total exported ``prop_static`` entities (gameplay + vista blockade + base dressing +
# 3D skybox) so compiled maps always stay safely below Source Engine's 4096 static-prop lump limit.
MAX_EXPORT_STATIC_PROPS = 3600

# Vehicle factory classnames, evidenced by the entity lump of the official map
# ``emp_vehicletraining_2013.bsp`` (both ``emp_building_imp_vehiclefactory`` and
# ``emp_building_nf_vehiclefactory`` appear as ``classname`` values, with
# ``startBuilt``/``angles`` keys) and by the bot project's
# ``NATIVE_LINUX_EMPIRES_MILESTONES.md`` (binary class strings).
# Official maps (as_escort, con_glycencity, con_urbanchaos) set ``model`` on their factories.
VEHICLE_FACTORY_MODELS: dict[Faction, str] = {
    BE: "models/Imperial/Buildings/VehicleFactory/imp_vehiclefactory.mdl",
    NF: "models/NF/Buildings/VehicleFactory/nf_vehiclefactory.mdl",
}

VEHICLE_FACTORY_CLASSNAMES: dict[Faction, str] = {
    BE: "emp_building_imp_vehiclefactory",
    NF: "emp_building_nf_vehiclefactory",
}

STARTER_BUILDING_PREVIEW_MODELS: dict[tuple[Faction, StarterBuildingKind], str] = {
    (BE, StarterBuildingKind.COMMANDER): "models/imperial/vehicles/ground/command/imp_command.mdl",
    (NF, StarterBuildingKind.COMMANDER): "models/nf/vehicles/ground/command/nf_command.mdl",
    (BE, StarterBuildingKind.BARRACKS): "models/imperial/buildings/barracks/imp_barracks.mdl",
    (NF, StarterBuildingKind.BARRACKS): "models/nf/buildings/barracks/nf_barracks.mdl",
    (BE, StarterBuildingKind.REFINERY): "models/imperial/buildings/refinery/imp_refinery.mdl",
    (NF, StarterBuildingKind.REFINERY): "models/nf/buildings/refinery/nf_refinery.mdl",
    (BE, StarterBuildingKind.VEHICLE_FACTORY): "models/imperial/buildings/vehiclefactory/imp_vehiclefactory.mdl",
    (NF, StarterBuildingKind.VEHICLE_FACTORY): "models/nf/buildings/vehiclefactory/nf_vehiclefactory.mdl",
}

STARTER_BUILDING_FOOTPRINT_RADII_HU: dict[StarterBuildingKind, float] = {
    StarterBuildingKind.COMMANDER: 180.0,
    StarterBuildingKind.BARRACKS: 420.0,
    StarterBuildingKind.REFINERY: 260.0,
    StarterBuildingKind.VEHICLE_FACTORY: 640.0,
}


PATH_FADE_PER_WIDTH = 0.75  # D-122: one-sided fade of the visible path, relative to its core width

_TERRAIN_GROUP = Visgroup(1, "Terrain", (115, 159, 95))
_TRACKS_GROUP = Visgroup(2, "Tracks/Overlays", (194, 157, 93))
_PROPS_GROUP = Visgroup(3, "Props", (85, 150, 140))
_GAMEPLAY_GROUP = Visgroup(4, "Bases/Gameplay", (201, 106, 89))
_HULL_GROUP = Visgroup(5, "World-Hull", (112, 139, 175))
_ENVIRONMENT_GROUP = Visgroup(6, "Environment", (153, 133, 168))
_SKYBOX_3D_GROUP = Visgroup(7, "3D-Skybox", (130, 165, 200))
_WATER_GROUP = Visgroup(8, "Water", (68, 152, 208))
_VIS_OPT_GROUP = Visgroup(9, "VIS-Optimization", (180, 170, 82))
_STRUCTURES_GROUP = Visgroup(10, "Structures", (166, 134, 108))
_BLOCK_ZONES_GROUP = Visgroup(11, "Block-Zones", (220, 75, 110))
_MPREFAB_VIS_GROUP = Visgroup(12, VISGROUP_MAPIRE_MPREFAB_VIS, (215, 165, 68))
_STARTER_VISGROUPS = (
    _TERRAIN_GROUP,
    _TRACKS_GROUP,
    _PROPS_GROUP,
    _GAMEPLAY_GROUP,
    _HULL_GROUP,
    _ENVIRONMENT_GROUP,
    _SKYBOX_3D_GROUP,
    _WATER_GROUP,
    _VIS_OPT_GROUP,
    _STRUCTURES_GROUP,
    _BLOCK_ZONES_GROUP,
    _MPREFAB_VIS_GROUP,
)
_SEABED_REEF_MATERIAL = "johnshandy/world/blendsandpebblesreef"
_PRESET_BY_KEY = {preset.key: preset for preset in BUILTIN_TEXTURE_PRESETS}


@dataclass(frozen=True)
class EmpiresStarterProfile:
    """Fixed, evidence-backed class/key policy plus conservative placement.

    The spacing, footprint, and flatness values are Source-layer placement
    heuristics.  They are intentionally not presented as universal Empires
    engine limits; the profile is the explicit place where those testable
    hypotheses can be changed later.
    """

    # D-114: atmosphere "day" from the median of 16 official Empires maps (entity lumps):
    # sky material exists in the client VPK (the former sky_day01_01 does not), sun light
    # (245,225,180 @ 450), bluish ambient (175,195,205 @ 170), sun pitch -45, fog 4000..16000 HU with
    # farz = fog end, shadow_control and a wind soundscape (as emp_canyon).  Fog start/end are
    # per-map choices of the officials (500-12000 / 10000-45000), not engine rules.
    # Official Empires 2048x2048 HDR+LDR skybox (emp_cyclopean) with CLAMP_S/T set so the zenith has no cube seam.
    skyname: str = "sky20"
    sun_light: str = DEFAULT_SUN_LIGHT
    ambient_light: str = DEFAULT_AMBIENT_LIGHT
    sun_pitch_degrees: float = DEFAULT_SUN_PITCH_DEGREES
    sun_yaw_degrees: float = DEFAULT_SUN_YAW_DEGREES
    # D-140: env_sun sprite + soft atmospheric glow overlay aligned with light_environment (gm_fork-inspired).
    env_sun_enabled: bool = True
    env_sun_color: str = "244 214 166"
    env_sun_size: int = 20
    env_sun_overlay_size: int = 68
    env_sun_overlay_color: str = "96 84 68"
    fog_enabled: bool = True
    fog_color: str = "174 202 230"
    fog_start_hu: float = 1200.0
    fog_end_hu: float = 20000.0
    # D-139: 1:16 3D-skybox mountain/horizon ring around the map perimeter.
    # Dynamic fogstart/fogend place fogend behind the outermost 3D-skybox peaks with
    # fogmaxdensity capped in [0.68, 0.75] so distant mountains retain sunlight and rock detail.
    enable_3d_skybox: bool = True
    skybox_3d_ridge_scale: float = 1.0
    skybox_3d_inner_power: int = 3
    enable_vis_optimization: bool = True
    vis_optimization_settings: VisOptimizationSettings | None = None
    sky_fog_start_hu: float | None = None
    sky_fog_end_hu: float | None = None
    # HDR tonemapping via env_tonemap_controller + logic_auto for crisp daylight contrast without sky blowout.
    tonemap_enabled: bool = True
    tonemap_min_exposure: float = 0.78
    tonemap_max_exposure: float = 1.08
    tonemap_bloom_scale: float = 0.20
    tonemap_rate: float = 0.25
    shadow_distance_hu: float = 128.0
    shadow_color: str = "58 84 102"
    soundscape: str | None = SOUNDSCAPE_GENERIC_OUTDOOR
    # D-117: decoration (trees, rocks, bushes as prop_static).  0 = none (default, entity counts of existing
    # exports unchanged); 1 = the measured baseline density of core/props.py.  ``prop_seed_offset`` re-rolls the layout.
    # D-120: the NF commander vehicle is a tall body with a central origin; official maps set it 59-152 HU (median ~86,
    # nav comparison on 6 maps) above the ground, the Imperial one 0-32.  At 0 the NF commander sank into the
    # terrain and the bot's entry trace fell through to the world floor (bot TODO 5.19).
    nf_commander_height_hu: float = 90.0
    prop_density: float = 0.0
    prop_seed_offset: int = 0
    terrain_tiles_x: int = 4
    terrain_tiles_y: int = 4
    # Maximum tile width (D-098): lightmap-safe, fewest displacements.
    terrain_tile_target_width_hu: float = LIGHTMAP_SAFE_MAX_TILE_HU
    terrain_power: int = 2
    base_brush_depth_hu: float = 16.0
    # Terrain displacement material (D-097): a verified Empires grass/rock
    # WorldVertexTransition blend.  ``DEV_TERRAIN_MATERIAL`` stays available.
    terrain_material: str = EMPIRES_TERRAIN_MATERIAL
    # Optional slope blend (start, full) in degrees: displacement alpha rises
    # from 0 at ``start`` to 255 at ``full`` so steep terrain shows the
    # blend's second texture.  A visual heuristic, not an engine rule.
    slope_blend_degrees: tuple[float, float] | None = (20.0, 40.0)
    # D-122 / seamless cliff blend: used instead of ``terrain_material`` when the project asks for
    # visible paths (``route_path_width_hu`` > 0) or tracks (``route_track_width_hu`` > 0).
    # Custom ``$seamless_scale`` VMT wraps the stock ``blend_rocklayered01grass_01`` VTFs without
    # vertical cliff stretching and is packed into the BSP pakfile (D-152).
    path_material: str = SEAMLESS_DIRT_GRASS_MATERIAL
    path_offroad_material: str = SEAMLESS_CLIFF_GRASS_MATERIAL
    ground_dirt_material: str = SEAMLESS_DIRT_GRASS_MATERIAL
    # Classic maps can spawn directly at the faction Barracks.  A positive
    # value opts into additional emp_info_player_* entities for map modes that
    # need explicit/capture-controlled spawn points; zero emits none.
    spawn_count_per_faction: int = 0
    # How many resource points (including the main base starter node) are
    # exported per faction.  ``None`` (the default since D-095) exports both
    # dedicated main base starter nodes underneath the pre-built refineries
    # plus every layout resource as a buildable point (equidistant layout
    # points become neutral ``mid``).  ``1`` exports only the two main base
    # starter nodes with an omission warning for any layout resources.  Any
    # other explicit cap fails loudly instead of omitting.
    max_resource_points_per_faction: int | None = None
    # Round terrain tile counts up so every core raster node is an exported
    # displacement vertex (D-096): the analysed heights are the exported ones.
    align_to_core_grid: bool = True
    # Powers the aligned export may choose from; the fewest displacements
    # win (D-098).  ``None`` restricts the choice to ``terrain_power``.
    # Power 4 is excluded by default (D-101): a 16x16-tile power-4 map
    # crashed the isolated Empires 2.39.4 server on load (qhull precision
    # errors); the same raster at power 3 loaded.
    terrain_power_candidates: tuple[int, ...] | None = (2, 3)
    building_spacing_hu: float = 512.0
    building_half_extent_hu: float = 192.0
    commander_half_extent_hu: float = 96.0
    placement_clearance_hu: float = 64.0
    # Arrangement of barracks and refinery around the commander anchor.
    # ``"behind"`` (default, D-100): both sit away from the enemy base, at
    # ``building_spacing_hu`` behind the anchor and ``behind_lateral_offset_hu``
    # to either side, so the forward lane stays open.  ``"across"`` is the
    # legacy layout (both sideways at ``building_spacing_hu``), which can wall
    # off a narrow corridor that ends at the base.  Both are hypotheses, not
    # engine rules.
    building_layout: str = "behind"
    behind_lateral_offset_hu: float = 512.0
    # Half width of the open lane along the base-to-enemy axis.  Building
    # envelopes must stay at least this far from the axis (D-100).
    forward_lane_half_width_hu: float = 256.0
    base_min_separation_hu: float = 1024.0
    max_building_height_delta_hu: float = 128.0
    max_building_slope_degrees: float = 25.0
    # Pre-built vehicle factory per faction (D-100).  The classnames are
    # evidenced in the official map ``emp_vehicletraining_2013.bsp``; the
    # placement distances and footprint are hypotheses.  Bot notes measured a
    # factory rejected at the commander and accepted ~1000 HU away.
    # Off by default (D-100 revision): on tg_medium_stage1e the spawned
    # factories overlapped the barracks; the footprint must be modelled as
    # an oriented, asymmetric box before this is enabled again.
    export_vehicle_factory: bool = False
    # Collision envelope: the bot building registry measured the spawned
    # factory boxes on tg_medium_stage1e at up to ~1950 x 1660 HU, reaching
    # ~1200 HU from the origin (asymmetric).  1280 covers that; the flat
    # patch only needs the factory core (``factory_flat_half_extent_hu``).
    factory_half_extent_hu: float = 1280.0
    factory_flat_half_extent_hu: float = 512.0
    factory_min_commander_distance_hu: float = 1024.0
    # Candidates behind and beside the commander; beside is needed because a
    # base can sit closer to the map edge than a factory envelope.
    factory_back_distances_hu: tuple[float, ...] = (2176.0, 1536.0, 1024.0, 512.0, 0.0)
    factory_lateral_offsets_hu: tuple[float, ...] = (0.0, 2176.0, -2176.0, 2560.0, -2560.0, 3072.0, -3072.0)
    resource_rate_per_second: float = 1.0
    resource_prop_model: str = "models/props_wasteland/rockcliff01b.mdl"
    overview_height_offset_hu: float = 256.0
    candidate_anchor_offsets_hu: tuple[tuple[float, float], ...] = (
        (0.0, 0.0),
        (512.0, 0.0),
        (-512.0, 0.0),
        (0.0, 512.0),
        (0.0, -512.0),
    )
    # Explicit vertical export Z-offset override in HU; None inherits ProjectState.export_z_offset_hu.
    z_offset_hu: float | None = None
    # Optional HDR light_environment, secondary fog, spread angle, and farz floor (e.g. alpine_moon_env).
    sun_light_hdr: str = "-1 -1 -1 1"
    ambient_light_hdr: str = "-1 -1 -1 1"
    fog_color2: str | None = None
    fog_max_density: float = DEFAULT_FOG_MAX_DENSITY
    sun_spread_angle: float = DEFAULT_SUN_SPREAD_ANGLE
    farz_min_hu: int | None = None
    preserve_fog_distances: bool = False
    # Populate buildings, resources, procedural props, overlays & fortress structures (False = bare_terrain).
    populate_structures: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.base_brush_depth_hu)) or float(self.base_brush_depth_hu) <= 0.0:
            raise ValueError("base_brush_depth_hu must be a finite number > 0")
        if self.building_layout not in BUILDING_LAYOUTS:
            raise ValueError(f"building_layout must be one of {BUILDING_LAYOUTS}")
        if not isinstance(self.export_vehicle_factory, bool):
            raise ValueError("export_vehicle_factory must be a bool")
        if self.building_layout == "behind" and (
            float(self.behind_lateral_offset_hu)
            < float(self.forward_lane_half_width_hu) + float(self.building_half_extent_hu) + float(self.placement_clearance_hu)
        ):
            raise ValueError(
                "behind_lateral_offset_hu must keep building envelopes outside the forward lane "
                "(>= forward_lane_half_width_hu + building_half_extent_hu + placement_clearance_hu)"
            )
        if not self.factory_back_distances_hu or not self.factory_lateral_offsets_hu:
            raise ValueError("factory search offsets must not be empty")
        for name in ("factory_back_distances_hu", "factory_lateral_offsets_hu"):
            if not all(math.isfinite(float(value)) for value in getattr(self, name)):
                raise ValueError(f"{name} must contain finite values")
        if not math.isfinite(float(self.nf_commander_height_hu)) or float(self.nf_commander_height_hu) < 0.0:
            raise ValueError("nf_commander_height_hu must be a finite number >= 0")
        if not math.isfinite(float(self.prop_density)) or float(self.prop_density) < 0.0:
            raise ValueError("prop_density must be a finite number >= 0")
        if isinstance(self.prop_seed_offset, bool) or not isinstance(self.prop_seed_offset, int):
            raise ValueError("prop_seed_offset must be an integer")
        if not self.skyname or any(character in self.skyname for character in '"\r\n'):
            raise ValueError("skyname must be a non-empty VMF-safe string")
        for name in ("sun_light", "ambient_light", "fog_color", "env_sun_color"):
            value = getattr(self, name)
            if not isinstance(value, str) or any(character in value for character in '"\r\n') or not value.strip():
                raise ValueError(f"{name} must be a non-empty VMF-safe string")
        if not isinstance(self.env_sun_enabled, bool):
            raise ValueError("env_sun_enabled must be a bool")
        if isinstance(self.env_sun_size, bool) or not isinstance(self.env_sun_size, int) or self.env_sun_size < 1:
            raise ValueError("env_sun_size must be a positive integer")
        for name in ("sun_pitch_degrees", "sun_yaw_degrees", "fog_start_hu", "fog_end_hu", "shadow_distance_hu"):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        if self.fog_enabled and not 0.0 <= self.fog_start_hu < self.fog_end_hu:
            raise ValueError("fog needs 0 <= fog_start_hu < fog_end_hu")
        if not isinstance(self.enable_3d_skybox, bool):
            raise ValueError("enable_3d_skybox must be a bool")
        if not isinstance(self.enable_vis_optimization, bool):
            raise ValueError("enable_vis_optimization must be a bool")
        if self.vis_optimization_settings is not None and not isinstance(
            self.vis_optimization_settings, VisOptimizationSettings
        ):
            raise ValueError("vis_optimization_settings must be a VisOptimizationSettings or None")
        for name in ("sky_fog_start_hu", "sky_fog_end_hu"):
            val = getattr(self, name)
            if val is not None and not math.isfinite(float(val)):
                raise ValueError(f"{name} must be finite or None")
        if self.sky_fog_start_hu is not None and self.sky_fog_end_hu is not None:
            if not 0.0 <= float(self.sky_fog_start_hu) < float(self.sky_fog_end_hu):
                raise ValueError("sky_fog needs 0 <= sky_fog_start_hu < sky_fog_end_hu")
        if self.soundscape is not None and (not self.soundscape or any(c in self.soundscape for c in '"\r\n')):
            raise ValueError("soundscape must be None or a non-empty VMF-safe string")
        if (
            isinstance(self.spawn_count_per_faction, bool)
            or not isinstance(self.spawn_count_per_faction, int)
            or self.spawn_count_per_faction < 0
        ):
            raise ValueError("spawn_count_per_faction must be a non-negative integer")
        if self.spawn_count_per_faction > 4:
            raise ValueError("spawn_count_per_faction cannot exceed the four-spawn local evidence")
        for name in ("terrain_tiles_x", "terrain_tiles_y"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_resource_points_per_faction is not None and (
            isinstance(self.max_resource_points_per_faction, bool)
            or not isinstance(self.max_resource_points_per_faction, int)
            or self.max_resource_points_per_faction < 1
        ):
            raise ValueError("max_resource_points_per_faction must be a positive integer")
        for name in (
            "building_spacing_hu",
            "building_half_extent_hu",
            "commander_half_extent_hu",
            "placement_clearance_hu",
            "behind_lateral_offset_hu",
            "forward_lane_half_width_hu",
            "factory_half_extent_hu",
            "factory_flat_half_extent_hu",
            "factory_min_commander_distance_hu",
            "base_min_separation_hu",
            "max_building_height_delta_hu",
            "max_building_slope_degrees",
            "resource_rate_per_second",
            "overview_height_offset_hu",
            "terrain_tile_target_width_hu",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and > 0")
        MapSizeBudgetProfile(
            name="empires_starter_profile",
            tile_target_width_hu=self.terrain_tile_target_width_hu,
            power=self.terrain_power,
            minimum_tiles_x=self.terrain_tiles_x,
            minimum_tiles_y=self.terrain_tiles_y,
        )
        if not self.resource_prop_model or any(character in self.resource_prop_model for character in '"\r\n'):
            raise ValueError("resource_prop_model must be a non-empty VMF-safe string")
        if (
            not isinstance(self.terrain_material, str)
            or not self.terrain_material.strip()
            or any(character in self.terrain_material for character in '"\r\n')
        ):
            raise ValueError("terrain_material must be a non-empty VMF-safe string")
        if self.slope_blend_degrees is not None:
            start, full = (float(value) for value in self.slope_blend_degrees)
            if not (math.isfinite(start) and math.isfinite(full) and 0.0 <= start < full <= 90.0):
                raise ValueError("slope_blend_degrees must satisfy 0 <= start < full <= 90")
        if not self.candidate_anchor_offsets_hu:
            raise ValueError("candidate_anchor_offsets_hu must not be empty")
        for offset in self.candidate_anchor_offsets_hu:
            if len(offset) != 2 or not all(math.isfinite(float(value)) for value in offset):
                raise ValueError("candidate anchor offsets must be finite x/y pairs")
        if self.z_offset_hu is not None:
            if isinstance(self.z_offset_hu, bool) or not math.isfinite(float(self.z_offset_hu)):
                raise ValueError("z_offset_hu must be finite or None")
            if abs(float(self.z_offset_hu)) > SOURCE_MAX_COORD_HU:
                raise ValueError(
                    f"z_offset_hu must lie in [-{SOURCE_MAX_COORD_HU:g}, {SOURCE_MAX_COORD_HU:g}] HU"
                )


    def with_skybox_atmosphere(self, skyname: str, atmosphere: SkyboxAtmosphere) -> EmpiresStarterProfile:
        """Return a copy of this profile synced to a converted 2D skybox's sun and horizon fog."""

        return replace(
            self,
            skyname=skyname,
            sun_pitch_degrees=float(atmosphere.sun_pitch_degrees),
            sun_yaw_degrees=float(atmosphere.sun_yaw_degrees),
            sun_light=atmosphere.sun_light,
            ambient_light=atmosphere.ambient_light,
            env_sun_enabled=True,
            env_sun_color=atmosphere.env_sun_color,
            fog_enabled=True,
            fog_color=atmosphere.fog_color,
        )


DEFAULT_EMPIRES_STARTER_PROFILE = EmpiresStarterProfile()


@dataclass(frozen=True)
class StarterDiagnostic:
    code: str
    message: str


@dataclass(frozen=True)
class StarterPlacement:
    faction: Faction
    yaw_degrees: float
    commander_origin: tuple[float, float, float] | None
    barracks_origin: tuple[float, float, float] | None
    refinery_origin: tuple[float, float, float] | None
    vehicle_factory_origin: tuple[float, float, float] | None = None
    commander_yaw_degrees: float | None = None
    barracks_yaw_degrees: float | None = None
    refinery_yaw_degrees: float | None = None
    vehicle_factory_yaw_degrees: float | None = None
    refinery_node_origin: tuple[float, float, float] | None = None
    spawn_anchor_origin: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class ResolvedStarterBuilding:
    """Single-source-of-truth resolved pose of one editable starter building / Command Vehicle."""

    building_id: str
    faction: Faction
    kind: StarterBuildingKind
    model_path: str
    x: float
    y: float
    z: float
    yaw_degrees: float
    z_offset_hu: float
    footprint_radius_hu: float
    is_overridden: bool
    auto_x: float
    auto_y: float
    auto_yaw_degrees: float


@dataclass(frozen=True)
class StarterResourceLink:
    faction: Faction | None
    resource_id: str
    resource_origin: tuple[float, float, float]
    resource_targetname: str
    refinery_targetname: str


@dataclass(frozen=True)
class StarterExtraResource:
    """One exported layout resource without a pre-built refinery.

    Extra points are ordinary buildable resource spots: the commander can
    construct a refinery on them in game.  They reuse the verified
    ``emp_resource_point``/``_prop`` entity logic; only the pre-built
    refinery link is absent.
    """

    faction: Faction | None
    resource_id: str
    resource_origin: tuple[float, float, float]
    resource_targetname: str
    value_multiplier: float = 1.0


@dataclass(frozen=True)
class EmpiresStarterBuildResult:
    """Structured immutable outcome of one starter-candidate build."""

    success: bool
    document: VMFDocument | None = None
    diagnostics: tuple[StarterDiagnostic, ...] = ()
    warnings: tuple[str, ...] = ()
    placements: tuple[StarterPlacement, ...] = ()
    resource_links: tuple[StarterResourceLink, ...] = ()
    extra_resources: tuple[StarterExtraResource, ...] = ()
    entity_inventory: tuple[tuple[str, int], ...] = ()
    map_size_budget: MapSizeBudget | None = None
    vis_optimization_plan: VisOptimizationPlan | None = None
    z_offset_hu: float = 0.0
    cubemap_plan: CubemapPlan | None = None
    cubemap_fallback: CubemapFallbackAssets | None = None

    @property
    def vis_optimization_summary(self) -> VisOptimizationSummary:
        """UI-ready buried VIS blocker and func_viscluster status summary."""

        return summarize_vis_optimization(
            self.vis_optimization_plan,
            enabled=self.vis_optimization_plan is not None,
        )

    @property
    def errors(self) -> tuple[StarterDiagnostic, ...]:
        """Alias for callers that use the validation vocabulary."""

        return self.diagnostics

    def require_document(self) -> VMFDocument:
        if not self.success or self.document is None:
            detail = "; ".join(f"{item.code}: {item.message}" for item in self.diagnostics)
            raise SourceExportError("starter_build_failed", detail or "starter candidate was not built")
        return self.document


def _failure(code: str, message: str) -> EmpiresStarterBuildResult:
    return EmpiresStarterBuildResult(
        success=False,
        diagnostics=(StarterDiagnostic(code, message),),
    )


def _point_text(point: tuple[float, float, float]) -> str:
    return " ".join(format_float(value) for value in point)


def _resolve_export_z_offset(project_state: ProjectState, profile: EmpiresStarterProfile) -> float:
    """Resolve the active vertical export Z-offset (profile override > ProjectState)."""

    if profile.z_offset_hu is not None:
        return float(profile.z_offset_hu)
    return float(getattr(project_state, "export_z_offset_hu", 0.0))


def _shift_heightfield(field: HeightField, z_offset_hu: float) -> HeightField:
    """Return a Z-shifted copy of ``field`` for absolute world-space entity placement."""

    if abs(z_offset_hu) <= 1e-12:
        return field
    return HeightField(
        values=np.asarray(field.values, dtype=np.float64) + float(z_offset_hu),
        world_width_hu=field.world_width_hu,
        world_height_hu=field.world_height_hu,
        grid_width=field.grid_width,
        grid_height=field.grid_height,
    )


def _shift_point_text(value: str, z_offset_hu: float) -> str:
    parts = value.split()
    if len(parts) != 3:
        return value
    try:
        x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
    except ValueError:
        return value
    return _point_text((x, y, z + z_offset_hu))


def _shift_entity_z(entity: VMFEntity, z_offset_hu: float) -> VMFEntity:
    """Shift an entity's world-space ``origin`` and ``BasisOrigin`` Z coordinates by ``z_offset_hu``."""

    if abs(z_offset_hu) <= 1e-12:
        return entity
    shifted_props = tuple(
        (key, _shift_point_text(val, z_offset_hu) if key in ("origin", "BasisOrigin") else val)
        for key, val in entity.properties
    )
    return replace(entity, properties=shifted_props)


def _angles(yaw_degrees: float) -> str:
    return f"0 {format_float(yaw_degrees)} 0"


def _entity(
    allocator: DeterministicIdAllocator,
    classname: str,
    properties: Iterable[tuple[str, str]],
    *,
    connections: Iterable[tuple[str, str]] = (),
) -> VMFEntity:
    return VMFEntity(
        entity_id=allocator.allocate(),
        classname=classname,
        properties=tuple(properties),
        connections=tuple(connections),
    )


def _origin(field: HeightField, x: float, y: float, z_offset: float = 0.0) -> tuple[float, float, float]:
    return (float(x), float(y), float(field.sample_world(x, y) + z_offset))


def _distance(first: Base | Resource, second: Base | Resource) -> float:
    return math.hypot(float(first.x) - float(second.x), float(first.y) - float(second.y))


def _inside(field: HeightField, x: float, y: float, envelope: float) -> bool:
    return (
        -field.world_width_hu / 2.0 + envelope <= x <= field.world_width_hu / 2.0 - envelope
        and -field.world_height_hu / 2.0 + envelope <= y <= field.world_height_hu / 2.0 - envelope
    )


def _patch_measurement(field: HeightField, x: float, y: float, radius: float) -> tuple[float, float, float] | None:
    samples: list[float] = []
    for dx, dy in (
        (0.0, 0.0),
        (-radius, -radius),
        (-radius, radius),
        (radius, -radius),
        (radius, radius),
    ):
        try:
            samples.append(field.sample_world(x + dx, y + dy))
        except ValueError:
            return None
    minimum = min(samples)
    maximum = max(samples)
    delta = maximum - minimum
    slope = math.degrees(math.atan2(delta, max(1.0, radius * 2.0)))
    return minimum, delta, slope


def _resource_point_connections(prop_targetname: str) -> tuple[tuple[str, str], ...]:
    """Hammer I/O wiring that hides/shows an ``emp_resource_point_prop`` when a refinery is built/destroyed."""

    return (
        ("OnDisable", f"{prop_targetname},InputDisable,,0,-1"),
        ("OnEnable", f"{prop_targetname},InputEnable,,0,-1"),
    )


def _extra_resources(
    field: HeightField,
    resources: tuple[Resource, ...],
    be_base: Base,
    nf_base: Base,
    profile: EmpiresStarterProfile,
) -> tuple[StarterExtraResource, ...] | StarterDiagnostic:
    """Assign layout resources to their nearest faction base (or neutral mid).

    Each faction's pre-built main base refinery already has its own dedicated
    ``emp_resource_point`` (``tg_be_resource_01`` / ``tg_nf_resource_01``)
    directly underneath it, so layout resources start at index ``02`` per
    faction.  With ``max_resource_points_per_faction == 1`` this returns an
    empty tuple and the caller keeps the omit-with-warning path.  A larger
    limit exports every layout resource and fails loudly on ties or over-cap
    layouts instead of omitting silently.
    """

    ordered = tuple(sorted(resources, key=lambda item: (item.resource_id, item.x, item.y)))
    if profile.max_resource_points_per_faction == 1:
        return ()
    assigned: list[StarterExtraResource] = []
    per_faction: dict[Faction, int] = {BE: 1, NF: 1}
    limit = profile.max_resource_points_per_faction
    neutral_count = 0
    for resource in ordered:
        be_distance = _distance(be_base, resource)
        nf_distance = _distance(nf_base, resource)
        if math.isclose(be_distance, nf_distance, rel_tol=0.0, abs_tol=1e-9):
            if limit is not None:
                return StarterDiagnostic(
                    "ambiguous_extra_resource_assignment",
                    f"extra resource {resource.resource_id!r} is equidistant from both bases",
                )
            neutral_count += 1
            assigned.append(
                StarterExtraResource(
                    faction=None,
                    resource_id=resource.resource_id,
                    resource_origin=_origin(field, resource.x, resource.y),
                    resource_targetname=f"tg_mid_resource_{neutral_count:02d}",
                    value_multiplier=float(resource.value_multiplier),
                )
            )
            continue
        faction = BE if be_distance < nf_distance else NF
        per_faction[faction] += 1
        if limit is not None and per_faction[faction] > limit:
            return StarterDiagnostic(
                "too_many_resources",
                f"faction {faction.value} needs {per_faction[faction]} resource points "
                f"but the profile allows {profile.max_resource_points_per_faction}",
            )
        prefix = "be" if faction is BE else "nf"
        index = per_faction[faction]
        assigned.append(
            StarterExtraResource(
                faction=faction,
                resource_id=resource.resource_id,
                resource_origin=_origin(field, resource.x, resource.y),
                resource_targetname=f"tg_{prefix}_resource_{index:02d}",
                value_multiplier=float(resource.value_multiplier),
            )
        )
    return tuple(assigned)


def _effective_alpha_mask(
    field: HeightField,
    profile: EmpiresStarterProfile,
    alpha_mask: HeightField | None,
    *,
    seed: int = 0,
) -> HeightField | None:
    """Combine the caller mask with the multi-scale fractal-modulated slope blend (per-node maximum)."""

    if profile.slope_blend_degrees is None:
        return alpha_mask
    start, full = profile.slope_blend_degrees
    slope = slope_alpha_mask(
        field,
        start_degrees=float(start),
        full_degrees=float(full),
        seed=seed,
        fractal_noise_strength=1.0,
    )
    return slope if alpha_mask is None else combine_alpha_masks(alpha_mask, slope)


@dataclass(frozen=True)
class StarterSurface:
    """Terrain materials and per-node blend exactly as the starter export writes them (D-144).

    ``alpha_mask`` is 0 = ``$basetexture`` (grass) … 1 = ``$basetexture2`` (rock/earth); ``path_mask`` > 0
    marks the ground whose displacement tiles use ``path_material`` instead of ``material``.
    """

    material: str
    path_material: str | None
    alpha_mask: HeightField | None
    path_mask: HeightField | None
    path_alpha_mask: HeightField | None = None
    seabed_material: str | None = None
    water_level_hu: float | None = None
    seabed_min_z_hu: float | None = None
    seabed_max_z_hu: float | None = None


def _perimeter_rock_alpha_mask(
    field: HeightField,
    openings: tuple[VistaOpening, ...] = (),
    *,
    seamless_3d_skybox: bool = False,
) -> HeightField:
    """Blend the outer closed canyon crest strip to cliff rock while keeping open vista valleys grassy.

    When ``seamless_3d_skybox`` is True, the perimeter boost is gated by actual border terrain slope
    (local or 256-HU inward outward-climbing slope) so flat green rim plateaus remain lush grass across
    the map boundary instead of forming a rectangular brown rock frame, while steep cliffs stay rock.
    """

    xs = np.linspace(-field.world_width_hu / 2.0, field.world_width_hu / 2.0, field.grid_width)
    ys = np.linspace(-field.world_height_hu / 2.0, field.world_height_hu / 2.0, field.grid_height)
    grid_x, grid_y = np.meshgrid(xs, ys)
    hx = field.world_width_hu / 2.0
    hy = field.world_height_hu / 2.0
    to_edge = np.minimum(hx - np.abs(grid_x), hy - np.abs(grid_y))
    min_dim = min(field.world_width_hu, field.world_height_hu)
    crest = min(256.0, 0.03 * min_dim)
    fade = min(384.0, 0.045 * min_dim)
    t = np.clip(1.0 - (to_edge - crest) / max(fade, 1.0), 0.0, 1.0)
    values = t * t * (3.0 - 2.0 * t)
    if seamless_3d_skybox:
        arr = np.asarray(field.values, dtype=np.float64)
        rows, cols = arr.shape
        gy, gx = np.gradient(
            arr,
            field.world_height_hu / max(rows - 1, 1),
            field.world_width_hu / max(cols - 1, 1),
        )
        slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
        # Smooth outward normal near the 4 borders to measure inward-to-border climbing slope over 256 HU.
        def _ss(v: np.ndarray) -> np.ndarray:
            c = np.clip(v, 0.0, 1.0)
            return c * c * (3.0 - 2.0 * c)

        ox = _ss((grid_x - (hx - 512.0)) / 512.0) - _ss(((-hx + 512.0) - grid_x) / 512.0)
        oy = _ss((grid_y - (hy - 512.0)) / 512.0) - _ss(((-hy + 512.0) - grid_y) / 512.0)
        onorm = np.maximum(np.hypot(ox, oy), 1e-6)
        ux = ox / onorm
        uy = oy / onorm
        probe_hu = 256.0
        in_x = grid_x - ux * probe_hu
        in_y = grid_y - uy * probe_hu
        fx = np.clip((in_x + hx) / max(field.world_width_hu, 1.0) * (cols - 1), 0.0, float(cols - 1))
        fy = np.clip((in_y + hy) / max(field.world_height_hu, 1.0) * (rows - 1), 0.0, float(rows - 1))
        x0 = np.minimum(np.floor(fx).astype(np.int64), max(cols - 2, 0))
        y0 = np.minimum(np.floor(fy).astype(np.int64), max(rows - 2, 0))
        x1 = np.minimum(x0 + 1, cols - 1)
        y1 = np.minimum(y0 + 1, rows - 1)
        tx = fx - x0
        ty = fy - y0
        z_in = (
            (arr[y0, x0] * (1.0 - tx) + arr[y0, x1] * tx) * (1.0 - ty)
            + (arr[y1, x0] * (1.0 - tx) + arr[y1, x1] * tx) * ty
        )
        inward_slope_deg = np.degrees(np.arctan(np.maximum(arr - z_in, 0.0) / probe_hu))
        eff_slope = np.maximum(slope_deg, inward_slope_deg)
        slope_gate = _ss((eff_slope - 18.0) / 12.0)
        values = values * slope_gate
    if openings:
        cut = vista_opening_mask(grid_x, grid_y, field.world_width_hu, field.world_height_hu, openings)
        values = values * (1.0 - cut)
    return HeightField(
        values=values,
        world_width_hu=field.world_width_hu,
        world_height_hu=field.world_height_hu,
        grid_width=field.grid_width,
        grid_height=field.grid_height,
    )


def _canyon_openings_for_state(project_state: ProjectState, field: HeightField) -> tuple[VistaOpening, ...]:
    if project_state.terrain_settings.style not in (TerrainStyle.CANYON, TerrainStyle.HIGHLANDS, TerrainStyle.MESA, TerrainStyle.MOUNTAIN_FORTRESS):
        return ()
    base_pts = tuple(Point2D(b.x, b.y) for b in (project_state.be_base, project_state.nf_base) if b is not None)
    return canyon_vista_openings(field.world_width_hu, field.world_height_hu, project_state.seed, base_points=base_pts)


def _apply_cliff_moss_pockets(
    field: HeightField,
    alpha_mask: HeightField | None,
    seed: int,
    perimeter_rock: HeightField,
) -> HeightField | None:
    """Blend subtle grass/moss alpha pockets onto gentler wall shelves without touching the outer seam.

    Keeps steep-wall alpha >= 0.52 so VBSP detail grass sprites (which fade out at alpha 0.50) never
    sprout sideways out of cliffs, and preserves 1.0 pure rock along the closed 3D-skybox seam.
    """

    if alpha_mask is None:
        return None
    gy, gx = np.gradient(
        field.values,
        field.world_height_hu / max(field.grid_height - 1, 1),
        field.world_width_hu / max(field.grid_width - 1, 1),
    )
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    broad = smooth_value_noise(
        seed, 131, field.world_width_hu, field.world_height_hu, field.grid_width, field.grid_height, 1300.0
    )
    fine = smooth_value_noise(
        seed, 137, field.world_width_hu, field.world_height_hu, field.grid_width, field.grid_height, 540.0
    )
    xs_m = np.linspace(-field.world_width_hu / 2.0, field.world_width_hu / 2.0, field.grid_width)
    ys_m = np.linspace(-field.world_height_hu / 2.0, field.world_height_hu / 2.0, field.grid_height)
    gx_m, gy_m = np.meshgrid(xs_m, ys_m)
    ob_streak = 0.5 + 0.5 * np.cos((gx_m * 0.857 - gy_m * 0.515) * 0.0028 + (gx_m * 0.515 + gy_m * 0.857) * 0.0009)
    sym = 0.52 * (0.5 * (broad + broad[::-1, ::-1])) + 0.30 * (0.5 * (fine + fine[::-1, ::-1])) + 0.18 * ob_streak
    pocket = np.clip((sym - 0.42) / 0.28, 0.0, 1.0)
    pocket = pocket * pocket * (3.0 - 2.0 * pocket)
    # Strongest on 26-58 deg benches/erosion pockets, tapering cleanly to 0 on sheer >68 deg walls.
    ledge_weight = np.clip((68.0 - slope_deg) / 28.0, 0.0, 1.0)
    wall_only = np.clip((alpha_mask.values - 0.52) / 0.34, 0.0, 1.0)
    inside_seam = 1.0 - np.clip(perimeter_rock.values, 0.0, 1.0)
    reduction = 0.56 * pocket * ledge_weight * wall_only * inside_seam
    blended = alpha_mask.values - reduction
    # On steep rock (>= 32 deg) stay >= 0.52 so grass detail sprites never spawn sideways on cliffs.
    blended = np.where(slope_deg >= 32.0, np.maximum(blended, np.minimum(alpha_mask.values, 0.52)), blended)
    blended = np.clip(blended, 0.0, 1.0)
    return HeightField(
        values=blended,
        world_width_hu=alpha_mask.world_width_hu,
        world_height_hu=alpha_mask.world_height_hu,
        grid_width=alpha_mask.grid_width,
        grid_height=alpha_mask.grid_height,
    )


def effective_track_options(project_state: ProjectState) -> tuple[float, bool]:
    """Return ``(effective_track_width_hu, main_only)`` shared by export and 2D/3D previews."""

    base_width = max(float(project_state.terrain_settings.route_track_width_hu), 0.0)
    if base_width <= 0.0:
        return (0.0, False)
    style = project_state.terrain_settings.style
    implicit_preset = implicit_biome_preset(style, project_state.textures)
    if project_state.textures is not None and project_state.textures.has_surface_overrides():
        look = project_state.textures.look
    elif implicit_preset is not None:
        look = implicit_preset.look
    else:
        look = None
    if look is None:
        return (base_width, False)
    mode = str(look.track_overlay_mode)
    if mode == "none":
        return (0.0, False)
    scale = max(float(look.track_width_scale), 0.0)
    if scale <= 0.0:
        return (0.0, False)
    return (base_width * scale, mode == "main")


_STARTER_SURFACE_CACHE_LOCK = Lock()
_STARTER_SURFACE_CACHE: OrderedDict[tuple[object, ...], tuple[object, object, object, StarterSurface]] = OrderedDict()
_STARTER_SURFACE_CACHE_MAX = 4


def _starter_surface_cache_key(
    project_state: ProjectState,
    field: HeightField,
    profile: EmpiresStarterProfile,
    alpha_mask: HeightField | None,
    catalog: MaterialCatalog | None,
) -> tuple[object, ...]:
    tr = project_state.terrain_result
    tr_key = (tr.style, tr.water_level_hu) if tr is not None else None
    alpine_pack_active = False
    if project_state.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS:
        from .alpine_env_pack import should_use_alpine_moon_terrain_materials

        alpine_pack_active = should_use_alpine_moon_terrain_materials(project_state)
    return (
        id(field),
        project_state.seed,
        project_state.map_width_hu,
        project_state.map_height_hu,
        project_state.be_base,
        project_state.nf_base,
        project_state.resources,
        project_state.junctions,
        project_state.routes,
        project_state.terrain_settings,
        project_state.textures,
        tr_key,
        profile,
        id(alpha_mask),
        id(catalog),
        alpine_pack_active,
    )


def starter_surface(
    project_state: ProjectState,
    field: HeightField,
    profile: EmpiresStarterProfile,
    *,
    alpha_mask: HeightField | None = None,
    catalog: MaterialCatalog | None = None,
) -> StarterSurface:
    """Single source of the exported terrain blend; the GUI appearance preview reads the same values."""

    cache_key = _starter_surface_cache_key(project_state, field, profile, alpha_mask, catalog)
    with _STARTER_SURFACE_CACHE_LOCK:
        hit = _STARTER_SURFACE_CACHE.get(cache_key)
        if hit is not None and hit[0] is field and hit[1] is alpha_mask and hit[2] is catalog:
            _STARTER_SURFACE_CACHE.move_to_end(cache_key)
            return hit[3]
    result = _compute_starter_surface(project_state, field, profile, alpha_mask=alpha_mask, catalog=catalog)
    with _STARTER_SURFACE_CACHE_LOCK:
        _STARTER_SURFACE_CACHE[cache_key] = (field, alpha_mask, catalog, result)
        _STARTER_SURFACE_CACHE.move_to_end(cache_key)
        while len(_STARTER_SURFACE_CACHE) > _STARTER_SURFACE_CACHE_MAX:
            _STARTER_SURFACE_CACHE.popitem(last=False)
    return result


def _compute_starter_surface(
    project_state: ProjectState,
    field: HeightField,
    profile: EmpiresStarterProfile,
    *,
    alpha_mask: HeightField | None = None,
    catalog: MaterialCatalog | None = None,
) -> StarterSurface:

    style = project_state.terrain_settings.style
    lprofile = landscape_profile(style)
    implicit_preset = implicit_biome_preset(style, project_state.textures)
    has_overrides = project_state.textures is not None and project_state.textures.has_surface_overrides()
    slots = (
        project_state.textures.slots
        if has_overrides
        else (implicit_preset.slots if implicit_preset is not None else None)
    )
    look = (
        project_state.textures.look
        if has_overrides
        else (implicit_preset.look if implicit_preset is not None else None)
    )
    water_level_hu: float | None = (
        project_state.terrain_result.water_level_hu
        if project_state.terrain_result is not None and project_state.terrain_result.style is style
        else (280.0 if lprofile.uses_water else None)
    )
    patch_strength = (
        float(look.ground_noise_strength)
        if look is not None and look.ground_noise_strength is not None
        else float(project_state.terrain_settings.ground_patch_strength)
    )
    if patch_strength > 0.0:
        patches = patch_alpha_mask(field, strength=patch_strength, seed=project_state.seed)
        alpha_mask = patches if alpha_mask is None else combine_alpha_masks(patches, alpha_mask)
    track_width = float(project_state.terrain_settings.route_track_width_hu)
    eff_track_width, track_main_only = effective_track_options(project_state)
    path_width = float(project_state.terrain_settings.route_path_width_hu)
    path_mask = None
    initial_path_alpha: HeightField | None = None
    if path_width > 0.0 and (look is None or look.track_overlay_mode != "none"):
        # When both info_overlay wheel tracks and an explicit displacement dirt path are active
        # (Expert Mode), lock the dirt blend to the EXACT same meandered track polylines so the
        # two road layers never drift laterally apart.
        sync_polylines = None
        sync_meander = 0.0
        if eff_track_width > 0.0 and project_state.routes:
            from core.track_geometry import track_polylines

            sync_polylines = track_polylines(
                project_state,
                clearance_hu=eff_track_width * 0.4,
                main_only=track_main_only,
            )
            half_decal = (eff_track_width / TRACK_VISIBLE_WIDTH_FRACTION) / 2.0
            sync_meander = min(TRACK_OVERLAY_MEANDER_HU, half_decal * 0.65)
        raw_path_mask = route_alpha_mask(
            field, project_state.routes, core_width_hu=path_width,
            fade_width_hu=path_width * PATH_FADE_PER_WIDTH, endpoint_points=endpoint_points(project_state),
            jitter_hu=float(project_state.terrain_settings.route_path_jitter_hu), seed=project_state.seed,
            strength=0.72 if eff_track_width > 0.0 else 1.0,
            meander_hu=sync_meander,
            explicit_polylines=sync_polylines,
        )
        p_gy, p_gx = np.gradient(
            np.asarray(field.values, dtype=np.float64),
            field.world_height_hu / max(field.grid_height - 1, 1),
            field.world_width_hu / max(field.grid_width - 1, 1),
        )
        p_slope_deg = np.degrees(np.arctan(np.hypot(p_gx, p_gy)))
        p_flat_gate = np.clip((26.0 - p_slope_deg) / 8.0, 0.0, 1.0)
        flat_road_vals = np.asarray(raw_path_mask.values, dtype=np.float64) * p_flat_gate
        path_mask = HeightField(
            flat_road_vals,
            field.world_width_hu,
            field.world_height_hu,
        )
        # Keep path alpha strictly on flat road beds so steep canyon walls never receive dirt alpha.
        initial_path_alpha = path_mask
    is_four_tier_mf = False
    is_clean_canvas = False
    from core.seamless_live_workflow import is_clean_canvas_profile as _is_clean_canvas_profile

    is_clean_canvas = _is_clean_canvas_profile(project_state.terrain_settings.geology_profile)
    if style is TerrainStyle.MOUNTAIN_FORTRESS:
        from core.terrain.mountain_fortress_v3_layout import is_four_tier_alpine_profile

        is_four_tier_mf = is_four_tier_alpine_profile(project_state.terrain_settings.geology_profile)
    if style is TerrainStyle.MOUNTAIN_FORTRESS and not is_clean_canvas and (look is None or look.track_overlay_mode != "none"):
        base_pts = tuple(
            Point2D(float(b.x), float(b.y))
            for b in (project_state.be_base, project_state.nf_base)
            if b is not None
        )
        mf_road = mountain_fortress_pass_road_mask(
            field,
            base_points=base_pts,
            routes=project_state.routes,
            endpoint_points=endpoint_points(project_state),
            relief_scale_hu=float(project_state.terrain_settings.terrain_height_hu),
            seed=project_state.seed,
            geology_profile=project_state.terrain_settings.geology_profile,
        )
        path_mask = mf_road if path_mask is None else combine_alpha_masks(path_mask, mf_road)
        initial_path_alpha = path_mask
    perimeter_rock: HeightField | None = None
    if (not is_clean_canvas) and style in (TerrainStyle.CANYON, TerrainStyle.HIGHLANDS, TerrainStyle.MESA, TerrainStyle.MOUNTAIN_FORTRESS):
        perimeter_rock = _perimeter_rock_alpha_mask(
            field,
            _canyon_openings_for_state(project_state, field),
            seamless_3d_skybox=bool(profile.enable_3d_skybox),
        )
        alpha_mask = perimeter_rock if alpha_mask is None else combine_alpha_masks(alpha_mask, perimeter_rock)
    beach_sand_mask: HeightField | None = None
    if water_level_hu is not None:
        beach_sand_mask = beach_sand_alpha_mask(
            field,
            water_level_hu,
            sand_band_hu=56.0 if style is TerrainStyle.ISLANDS else 44.0,
            fade_band_hu=62.0 if style is TerrainStyle.ISLANDS else 52.0,
            max_slope_degrees=21.0,
            seed=project_state.seed,
        )
    # D-125: the track look uses the blend with the large cliff texture; the default blend tiles its rock
    # four times smaller and reads as gravel on high walls (seen in-game).
    surface_material = profile.terrain_material if track_width <= 0.0 else profile.path_offroad_material
    dirt_mask: HeightField | None = None
    dirt_material: str | None = None
    path_alpha: HeightField | None = initial_path_alpha
    wear_scale = float(look.route_base_wear) if look is not None else 1.0
    if water_level_hu is not None:
        # On Coast/Islands, beach/submerged tiles use ``blend_coast_sand_grass_seamless`` with their OWN
        # dedicated ``beach_sand_mask`` (1 = golden sand near water -> 0 = identical lush grass inland).
        # Preserve beaches even when Expert Mode also enables ``route_path_width_hu > 0``.
        combined_water_path = (
            beach_sand_mask
            if path_mask is None
            else (
                path_mask
                if beach_sand_mask is None
                else combine_alpha_masks(beach_sand_mask, path_mask)
            )
        )
        dirt_mask = combined_water_path
        path_alpha = combined_water_path
        if path_mask is not None:
            path_mask = combined_water_path
        dirt_material = (
            slots.path_material if slots is not None and slots.path_material is not None
            else SEAMLESS_COAST_SAND_GRASS_MATERIAL
        )
    elif path_mask is None and track_width > 0.0 and wear_scale > 0.0:
        # Ground flat base yards & building foundations with worn dirt/earth (roads themselves
        # are drawn seamlessly across every tile by ``info_overlay`` tracks without dual-blend
        # tile-boundary cutoffs next to steep canyon cliffs).
        base_centers = tuple(
            (float(base.x), float(base.y))
            for base in (project_state.be_base, project_state.nf_base)
            if base is not None
        )
        if base_centers:
            dirt_mask = base_apron_alpha_mask(
                field,
                base_centers,
                peak_strength=min(1.0, 0.82 * wear_scale),
                seed=project_state.seed,
            )
            # Soft worn dirt/gravel grounding aprons directly under barracks/refinery/commander pads
            # so concrete foundations merge smoothly into the yard with zero sharp grass edges.
            if project_state.be_base is not None and project_state.nf_base is not None:
                bldg_boxes: list[tuple[float, float, float]] = []
                for base_a, base_b in (
                    (project_state.be_base, project_state.nf_base),
                    (project_state.nf_base, project_state.be_base),
                ):
                    yaw_rad = math.atan2(base_b.y - base_a.y, base_b.x - base_a.x)
                    fwd_x, fwd_y = math.cos(yaw_rad), math.sin(yaw_rad)
                    rgt_x, rgt_y = -fwd_y, fwd_x
                    ax, ay = float(base_a.x), float(base_a.y)
                    bldg_boxes.append((ax, ay, profile.commander_half_extent_hu + 96.0))
                    if profile.building_layout == "behind":
                        bx = ax - fwd_x * profile.building_spacing_hu
                        by = ay - fwd_y * profile.building_spacing_hu
                        sx = rgt_x * profile.behind_lateral_offset_hu
                        sy = rgt_y * profile.behind_lateral_offset_hu
                        bldg_boxes.append((bx + sx, by + sy, profile.building_half_extent_hu + 64.0))
                        bldg_boxes.append((bx - sx, by - sy, profile.building_half_extent_hu + 64.0))
                    else:
                        sx = rgt_x * profile.building_spacing_hu
                        sy = rgt_y * profile.building_spacing_hu
                        bldg_boxes.append((ax + sx, ay + sy, profile.building_half_extent_hu + 64.0))
                        bldg_boxes.append((ax - sx, ay - sy, profile.building_half_extent_hu + 64.0))
                bldg_apron = building_foundation_apron_alpha_mask(
                    field,
                    tuple(bldg_boxes),
                    peak_strength=min(1.0, 0.90 * wear_scale),
                    fade_extra_hu=320.0,
                    seed=project_state.seed,
                )
                dirt_mask = combine_alpha_masks(dirt_mask, bldg_apron)
        if dirt_mask is not None:
            # Slope-gate ALL yard/foundation dirt masks so dirt never creeps up steep canyon walls.
            gy, gx = np.gradient(
                np.asarray(field.values, dtype=np.float64),
                field.world_height_hu / max(field.grid_height - 1, 1),
                field.world_width_hu / max(field.grid_width - 1, 1),
            )
            slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
            flat_gate = np.clip((22.0 - slope_deg) / 6.0, 0.0, 1.0)
            dirt_mask = HeightField(
                np.asarray(dirt_mask.values, dtype=np.float64) * flat_gate,
                field.world_width_hu,
                field.world_height_hu,
            )
        if dirt_mask is not None and float(np.asarray(dirt_mask.values).max()) > 0.0:
            # Keep yard earth strictly on its dedicated path_alpha_mask (identical grass at alpha=0)
            # instead of polluting cliff-rock alpha_mask with pale cliff rock in base yards!
            path_alpha = dirt_mask
            dirt_material = profile.ground_dirt_material
    effective_profile = profile
    if look is not None and profile.slope_blend_degrees is not None:
        start_deg = float(look.slope_threshold_degrees)
        full_deg = min(89.0, start_deg + SLOPE_BLEND_BAND_DEG)
        effective_profile = replace(profile, slope_blend_degrees=(start_deg, full_deg))
    concavity_strength = float(look.concavity_snow_strength) if look is not None else 0.0
    road_clear = path_mask if style is TerrainStyle.MOUNTAIN_FORTRESS else None
    if concavity_strength > 0.0:
        curv_slope_start = 21.0 if is_four_tier_mf else (float(look.slope_threshold_degrees) if look is not None else 24.0)
        curv_steep_rock = 32.0 if is_four_tier_mf else 38.0
        curv_mask = alpine_curvature_snow_alpha_mask(
            field,
            strength=concavity_strength,
            wind_lee_strength=float(look.wind_lee_snow_strength) if look is not None else 0.0,
            slope_threshold_degrees=curv_slope_start,
            steep_rock_degrees=curv_steep_rock,
            seed=project_state.seed,
            road_clear_mask=road_clear,
        )
        curv_combined = curv_mask if alpha_mask is None else combine_alpha_masks(alpha_mask, curv_mask)
        blend_w = min(1.0, concavity_strength / 0.5)
        if blend_w >= 0.999:
            effective_alpha = curv_combined
        else:
            legacy_alpha = _effective_alpha_mask(field, effective_profile, alpha_mask, seed=project_state.seed)
            if legacy_alpha is None:
                effective_alpha = curv_combined
            else:
                blended = (
                    np.asarray(legacy_alpha.values, dtype=np.float64) * (1.0 - blend_w)
                    + np.asarray(curv_combined.values, dtype=np.float64) * blend_w
                )
                effective_alpha = HeightField(
                    np.clip(blended, 0.0, 1.0), field.world_width_hu, field.world_height_hu
                )
    else:
        effective_alpha = _effective_alpha_mask(field, effective_profile, alpha_mask, seed=project_state.seed)
    if look is not None and float(look.altitude_blend_strength) > 0.0:
        alt_mask = altitude_alpha_mask(
            field, strength=float(look.altitude_blend_strength), road_clear_mask=road_clear
        )
        effective_alpha = alt_mask if effective_alpha is None else combine_alpha_masks(effective_alpha, alt_mask)
    if road_clear is not None and effective_alpha is not None:
        # Ensure perimeter_rock and concavity/altitude splats never whiten or rock-bleed over cleared pass roads.
        rc_vals = np.asarray(road_clear.values, dtype=np.float64)
        ea_vals = np.asarray(effective_alpha.values, dtype=np.float64)
        if rc_vals.shape == ea_vals.shape:
            t_rc = np.clip((rc_vals - 0.04) / 0.28, 0.0, 1.0)
            road_gate = 1.0 - t_rc * t_rc * (3.0 - 2.0 * t_rc)
            effective_alpha = HeightField(
                values=np.clip(ea_vals * road_gate, 0.0, 1.0),
                world_width_hu=effective_alpha.world_width_hu,
                world_height_hu=effective_alpha.world_height_hu,
                grid_width=effective_alpha.grid_width,
                grid_height=effective_alpha.grid_height,
            )
    if beach_sand_mask is not None and effective_alpha is not None:
        # Suppress rock blend smoothly wherever beach sand is active so sand_grass <-> rock_grass tile
        # edges always meet at alpha=0 lush grass (100% seamless with zero tile boundaries).
        no_sand_gate = np.clip(1.0 - np.asarray(beach_sand_mask.values, dtype=np.float64) * 4.0, 0.0, 1.0)
        effective_alpha = HeightField(
            values=np.asarray(effective_alpha.values, dtype=np.float64) * no_sand_gate,
            world_width_hu=effective_alpha.world_width_hu,
            world_height_hu=effective_alpha.world_height_hu,
            grid_width=effective_alpha.grid_width,
            grid_height=effective_alpha.grid_height,
        )
    if perimeter_rock is not None and path_mask is None and concavity_strength <= 0.0:
        effective_alpha = _apply_cliff_moss_pockets(field, effective_alpha, project_state.seed, perimeter_rock)
    resolved_path_mask = path_mask if path_mask is not None else dirt_mask
    resolved_path_material = (
        profile.path_material if path_mask is not None else dirt_material
    )
    resolved_main = surface_material if path_mask is None else profile.path_offroad_material
    paint_strokes = project_state.textures.paint_strokes if project_state.textures is not None else ()
    if paint_strokes:
        effective_alpha, resolved_path_mask, path_alpha = apply_texture_paint_to_fields(
            field,
            effective_alpha,
            resolved_path_mask,
            path_alpha,
            paint_strokes,
        )
        if resolved_path_mask is not None and resolved_path_material is None:
            resolved_path_material = (
                slots.path_material
                if slots is not None and slots.path_material is not None
                else (
                    SEAMLESS_COAST_SAND_GRASS_MATERIAL
                    if water_level_hu is not None
                    else profile.ground_dirt_material
                )
            )
    if (
        resolved_path_mask is not None
        and slots is None
        and resolved_main == profile.terrain_material
        and resolved_path_material == profile.ground_dirt_material
    ):
        resolved_main = profile.path_offroad_material
    if slots is not None:
        if slots.main_material is not None:
            resolved_main = resolve_seamless_material(
                slots.main_material,
                catalog=catalog,
                repeat_hu=slots.seamless_repeat_hu,
                auto_seamless=slots.auto_seamless,
            )
        elif slots.seamless_repeat_hu is not None:
            resolved_main = resolve_seamless_material(
                resolved_main,
                catalog=catalog,
                repeat_hu=slots.seamless_repeat_hu,
                auto_seamless=slots.auto_seamless,
            )
        if resolved_path_mask is not None:
            raw_path = slots.path_material if slots.path_material is not None else resolved_path_material
            if raw_path is not None:
                resolved_path_material = resolve_seamless_material(
                    raw_path,
                    catalog=catalog,
                    repeat_hu=slots.seamless_repeat_hu,
                    auto_seamless=slots.auto_seamless,
                )
    seabed_mat: str | None = None
    seabed_min_z: float | None = None
    seabed_max_z: float | None = None
    if style is TerrainStyle.MOUNTAIN_FORTRESS:
        from .alpine_brush_pack import alpine_brush_pack_material_dir
        from .alpine_env_pack import (
            ALPINE_MOON_GLACIER_ICE_MATERIAL,
            ALPINE_MOON_MAIN_MATERIAL,
            ALPINE_MOON_ROAD_MATERIAL,
            should_use_alpine_moon_terrain_materials,
        )

        if should_use_alpine_moon_terrain_materials(project_state):
            resolved_main = ALPINE_MOON_MAIN_MATERIAL
            if resolved_path_mask is not None:
                resolved_path_material = ALPINE_MOON_ROAD_MATERIAL
            if is_four_tier_mf and alpine_brush_pack_material_dir() is not None:
                seabed_mat = ALPINE_MOON_GLACIER_ICE_MATERIAL
                seabed_min_z = 180.0
                seabed_max_z = 485.0
    # With ``blend_coast_sand_grass_seamless``, submerged seabed & beaches already render as continuous
    # golden sand seamlessly transitioning to lush grass without requiring a 3rd tile switch.
    return StarterSurface(
        material=resolved_main,
        path_material=resolved_path_material,
        alpha_mask=effective_alpha,
        path_mask=resolved_path_mask,
        path_alpha_mask=path_alpha,
        seabed_material=seabed_mat,
        water_level_hu=water_level_hu,
        seabed_min_z_hu=seabed_min_z,
        seabed_max_z_hu=seabed_max_z,
    )


def _existing_max_id(document: VMFDocument) -> int:
    ids = [document.world.vmf_id]
    ids.extend(solid.vmf_id for solid in document.world.solids)
    ids.extend(side.vmf_id for solid in document.world.solids for side in solid.sides)
    for entity in document.entities:
        ids.append(entity.entity_id)
        for solid in entity.solids:
            ids.append(solid.vmf_id)
            ids.extend(side.vmf_id for side in solid.sides)
    return max(ids)


def _placement_boxes(
    placement: StarterPlacement,
    profile: EmpiresStarterProfile,
) -> tuple[tuple[float, float, float], ...]:
    envelope = profile.building_half_extent_hu + profile.placement_clearance_hu
    commander_envelope = profile.commander_half_extent_hu + profile.placement_clearance_hu
    boxes: list[tuple[float, float, float]] = []
    if placement.commander_origin is not None:
        boxes.append((placement.commander_origin[0], placement.commander_origin[1], commander_envelope))
    if placement.barracks_origin is not None:
        boxes.append((placement.barracks_origin[0], placement.barracks_origin[1], envelope))
    if placement.refinery_origin is not None:
        boxes.append((placement.refinery_origin[0], placement.refinery_origin[1], envelope))
    return tuple(boxes)


def _boxes_collide(
    first: Iterable[tuple[float, float, float]],
    second: Iterable[tuple[float, float, float]],
) -> bool:
    """True when any square envelope ``(x, y, radius)`` of one set overlaps the other."""

    second_boxes = tuple(second)
    for first_x, first_y, first_radius in first:
        for second_x, second_y, second_radius in second_boxes:
            if (
                abs(first_x - second_x) < first_radius + second_radius
                and abs(first_y - second_y) < first_radius + second_radius
            ):
                return True
    return False


def _placements_overlap(
    first: StarterPlacement,
    second: StarterPlacement,
    profile: EmpiresStarterProfile,
) -> bool:
    return _boxes_collide(_placement_boxes(first, profile), _placement_boxes(second, profile))


def _lane_blocked(
    origin: tuple[float, float],
    target: tuple[float, float],
    center: tuple[float, float],
    radius: float,
    lane_half_width: float,
) -> bool:
    """Conservative test whether a square envelope touches the lane origin->target.

    The envelope is replaced by its circumscribed circle, so the test can only
    over-report blocking, never miss it.
    """

    axis_x = target[0] - origin[0]
    axis_y = target[1] - origin[1]
    length = math.hypot(axis_x, axis_y)
    if length <= 0.0:
        return False
    unit_x = axis_x / length
    unit_y = axis_y / length
    rel_x = center[0] - origin[0]
    rel_y = center[1] - origin[1]
    along = rel_x * unit_x + rel_y * unit_y
    across = abs(-rel_x * unit_y + rel_y * unit_x)
    circumscribed = radius * math.sqrt(2.0)
    return along + circumscribed > 0.0 and along - circumscribed < length and across - circumscribed < lane_half_width


def _placement(
    field: HeightField,
    base: Base,
    opposing: Base,
    profile: EmpiresStarterProfile,
) -> StarterPlacement | StarterDiagnostic:
    yaw = math.degrees(math.atan2(opposing.y - base.y, opposing.x - base.x)) % 360.0
    forward = (math.cos(math.radians(yaw)), math.sin(math.radians(yaw)))
    right = (-forward[1], forward[0])
    footprint = max(profile.building_half_extent_hu, profile.commander_half_extent_hu) + profile.placement_clearance_hu
    for offset_x, offset_y in profile.candidate_anchor_offsets_hu:
        anchor_x = float(base.x) + float(offset_x)
        anchor_y = float(base.y) + float(offset_y)
        commander_xy = (anchor_x, anchor_y)
        if profile.building_layout == "behind":
            # Both buildings sit away from the enemy (-forward), mirrored
            # sideways, so the forward lane from the commander stays free.
            back_x = anchor_x - forward[0] * profile.building_spacing_hu
            back_y = anchor_y - forward[1] * profile.building_spacing_hu
            side_x = right[0] * profile.behind_lateral_offset_hu
            side_y = right[1] * profile.behind_lateral_offset_hu
            barracks_xy = (back_x + side_x, back_y + side_y)
            refinery_xy = (back_x - side_x, back_y - side_y)
        else:
            barracks_xy = (
                anchor_x + right[0] * profile.building_spacing_hu,
                anchor_y + right[1] * profile.building_spacing_hu,
            )
            refinery_xy = (
                anchor_x - right[0] * profile.building_spacing_hu,
                anchor_y - right[1] * profile.building_spacing_hu,
            )
        if not all(_inside(field, x, y, footprint) for x, y in (commander_xy, barracks_xy, refinery_xy)):
            continue
        commander_patch = _patch_measurement(field, *commander_xy, profile.commander_half_extent_hu)
        barracks_patch = _patch_measurement(field, *barracks_xy, profile.building_half_extent_hu)
        refinery_patch = _patch_measurement(field, *refinery_xy, profile.building_half_extent_hu)
        patches = (commander_patch, barracks_patch, refinery_patch)
        if any(patch is None for patch in patches):
            continue
        if any(
            patch[1] > profile.max_building_height_delta_hu or patch[2] > profile.max_building_slope_degrees
            for patch in patches
            if patch is not None
        ):
            continue
        own_boxes = (
            (commander_xy[0], commander_xy[1], profile.commander_half_extent_hu + profile.placement_clearance_hu),
            (barracks_xy[0], barracks_xy[1], profile.building_half_extent_hu + profile.placement_clearance_hu),
            (refinery_xy[0], refinery_xy[1], profile.building_half_extent_hu + profile.placement_clearance_hu),
        )
        if any(
            _boxes_collide((own_boxes[index],), (own_boxes[other],))
            for index in range(len(own_boxes))
            for other in range(index + 1, len(own_boxes))
        ):
            continue
        spawn_offsets = ((200.0, 0.0), (0.0, 200.0), (-200.0, 0.0), (0.0, -200.0))
        spawn_points = tuple(
            (barracks_xy[0] + spawn_offsets[index % len(spawn_offsets)][0], barracks_xy[1] + spawn_offsets[index % len(spawn_offsets)][1])
            for index in range(profile.spawn_count_per_faction)
        )
        if any(not _inside(field, x, y, 0.0) for x, y in spawn_points):
            continue
        try:
            for x, y in spawn_points:
                field.sample_world(x, y)
        except ValueError:
            continue
        return StarterPlacement(
            faction=base.faction,
            yaw_degrees=yaw,
            commander_origin=_origin(
                field, *commander_xy, profile.nf_commander_height_hu if base.faction is NF else 0.0
            ),
            barracks_origin=(
                float(barracks_xy[0]),
                float(barracks_xy[1]),
                embed_starter_building_z(field, barracks_xy[0], barracks_xy[1], profile.building_half_extent_hu),
            ),
            refinery_origin=(
                float(refinery_xy[0]),
                float(refinery_xy[1]),
                embed_starter_building_z(field, refinery_xy[0], refinery_xy[1], profile.building_half_extent_hu),
            ),
        )
    return StarterDiagnostic(
        "no_valid_build_patch",
        f"no deterministic flat, in-bounds, non-overlapping starter patch exists for {base.faction.value}",
    )


def _vehicle_factory_origin(
    field: HeightField,
    placement: StarterPlacement,
    all_placements: tuple[StarterPlacement, ...],
    placed_factories: tuple[tuple[float, float, float], ...],
    profile: EmpiresStarterProfile,
) -> tuple[float, float, float] | None:
    """First deterministic flat patch behind the commander for one faction's factory.

    Candidates lie behind the commander (away from the enemy), at least
    ``factory_min_commander_distance_hu`` from it, inside the map, on a patch
    that passes the same height and slope checks as the other buildings, and
    clear of every other building envelope and of both forward lanes.
    """

    yaw = math.radians(placement.yaw_degrees)
    forward = (math.cos(yaw), math.sin(yaw))
    right = (-forward[1], forward[0])
    anchor_x, anchor_y = placement.commander_origin[0], placement.commander_origin[1]
    envelope = profile.factory_half_extent_hu + profile.placement_clearance_hu
    obstacles: list[tuple[float, float, float]] = []
    for other in all_placements:
        obstacles.extend(_placement_boxes(other, profile))
    obstacles.extend((origin[0], origin[1], envelope) for origin in placed_factories)
    lanes = tuple(
        ((first.commander_origin[0], first.commander_origin[1]), (second.commander_origin[0], second.commander_origin[1]))
        for first in all_placements
        for second in all_placements
        if first is not second
    )
    for back in profile.factory_back_distances_hu:
        for lateral in profile.factory_lateral_offsets_hu:
            x = anchor_x - forward[0] * float(back) + right[0] * float(lateral)
            y = anchor_y - forward[1] * float(back) + right[1] * float(lateral)
            if math.hypot(x - anchor_x, y - anchor_y) < profile.factory_min_commander_distance_hu:
                continue
            if not _inside(field, x, y, envelope):
                continue
            patch = _patch_measurement(field, x, y, profile.factory_flat_half_extent_hu)
            if patch is None:
                continue
            if patch[1] > profile.max_building_height_delta_hu or patch[2] > profile.max_building_slope_degrees:
                continue
            if _boxes_collide(((x, y, envelope),), obstacles):
                continue
            if any(
                _lane_blocked(origin, target, (x, y), envelope, profile.forward_lane_half_width_hu)
                for origin, target in lanes
            ):
                continue
            return (
                float(x),
                float(y),
                embed_starter_building_z(field, x, y, profile.factory_flat_half_extent_hu),
            )
    return None


def _clamp_xy_to_field(field: HeightField, x: float, y: float, margin_hu: float = 32.0) -> tuple[float, float]:
    half_w = max(0.0, field.world_width_hu / 2.0 - float(margin_hu))
    half_h = max(0.0, field.world_height_hu / 2.0 - float(margin_hu))
    return (
        max(-half_w, min(half_w, float(x))),
        max(-half_h, min(half_h, float(y))),
    )


def _ground_starter_origin(
    field: HeightField,
    faction: Faction,
    kind: StarterBuildingKind,
    x: float,
    y: float,
    profile: EmpiresStarterProfile,
    *,
    z_offset_hu: float = 0.0,
) -> tuple[float, float, float]:
    cx, cy = _clamp_xy_to_field(field, x, y, margin_hu=16.0)
    if kind is StarterBuildingKind.COMMANDER:
        base_z = float(field.sample_world(cx, cy)) + (
            float(profile.nf_commander_height_hu) if faction is NF else 0.0
        )
    elif kind is StarterBuildingKind.VEHICLE_FACTORY:
        base_z = embed_starter_building_z(field, cx, cy, profile.factory_flat_half_extent_hu)
    else:
        base_z = embed_starter_building_z(field, cx, cy, profile.building_half_extent_hu)
    return (float(cx), float(cy), float(base_z + float(z_offset_hu)))


def _apply_starter_overrides_to_placement(
    base: Base,
    auto_placement: StarterPlacement,
    auto_factory_origin: tuple[float, float, float] | None,
    field: HeightField,
    profile: EmpiresStarterProfile,
    overrides: dict[tuple[Faction, StarterBuildingKind], StarterBuildingOverride],
) -> StarterPlacement:
    """Overlay persistent user overrides onto one faction's deterministic auto-layout placement."""

    faction = base.faction
    auto_yaw = float(auto_placement.yaw_degrees)

    def _resolve_slot(
        kind: StarterBuildingKind,
        auto_origin: tuple[float, float, float] | None,
    ) -> tuple[tuple[float, float, float] | None, float]:
        ov = overrides.get((faction, kind))
        if ov is None:
            return auto_origin, auto_yaw
        if ov.deleted:
            return None, auto_yaw
        yaw = float(ov.yaw_degrees) % 360.0 if ov.yaw_degrees is not None else auto_yaw
        if ov.x is not None and ov.y is not None:
            return _ground_starter_origin(field, faction, kind, ov.x, ov.y, profile, z_offset_hu=ov.z_offset_hu), yaw
        if auto_origin is None:
            return None, yaw
        if abs(float(ov.z_offset_hu)) <= 1e-9:
            return auto_origin, yaw
        return (
            float(auto_origin[0]),
            float(auto_origin[1]),
            float(auto_origin[2] + float(ov.z_offset_hu)),
        ), yaw

    cmd_origin, cmd_yaw = _resolve_slot(StarterBuildingKind.COMMANDER, auto_placement.commander_origin)
    bar_origin, bar_yaw = _resolve_slot(StarterBuildingKind.BARRACKS, auto_placement.barracks_origin)
    ref_origin, ref_yaw = _resolve_slot(StarterBuildingKind.REFINERY, auto_placement.refinery_origin)
    vf_origin, vf_yaw = _resolve_slot(StarterBuildingKind.VEHICLE_FACTORY, auto_factory_origin)

    ref_node_origin = ref_origin if ref_origin is not None else auto_placement.refinery_origin
    if bar_origin is not None:
        spawn_anchor = bar_origin
    elif cmd_origin is not None:
        spawn_anchor = cmd_origin
    else:
        bx, by = _clamp_xy_to_field(field, base.x, base.y, margin_hu=16.0)
        spawn_anchor = (bx, by, float(field.sample_world(bx, by)))

    return StarterPlacement(
        faction=faction,
        yaw_degrees=auto_yaw,
        commander_origin=cmd_origin,
        barracks_origin=bar_origin,
        refinery_origin=ref_origin,
        vehicle_factory_origin=vf_origin,
        commander_yaw_degrees=cmd_yaw,
        barracks_yaw_degrees=bar_yaw,
        refinery_yaw_degrees=ref_yaw,
        vehicle_factory_yaw_degrees=vf_yaw,
        refinery_node_origin=ref_node_origin,
        spawn_anchor_origin=spawn_anchor,
    )


def resolve_starter_buildings(
    project_state: ProjectState,
    field: HeightField,
    profile: EmpiresStarterProfile = DEFAULT_EMPIRES_STARTER_PROFILE,
) -> tuple[ResolvedStarterBuilding, ...]:
    """Resolve all active starter buildings & Command Vehicles with overrides applied (Preview = Export)."""

    be_base = project_state.be_base
    nf_base = project_state.nf_base
    overrides = starter_building_override_map(project_state.starter_building_overrides)

    be_pl = _placement(field, be_base, nf_base, profile) if (be_base is not None and nf_base is not None) else None
    nf_pl = _placement(field, nf_base, be_base, profile) if (be_base is not None and nf_base is not None) else None
    valid_be = be_pl if isinstance(be_pl, StarterPlacement) else None
    valid_nf = nf_pl if isinstance(nf_pl, StarterPlacement) else None

    vf_origins: dict[Faction, tuple[float, float, float] | None] = {BE: None, NF: None}
    if profile.export_vehicle_factory and valid_be is not None and valid_nf is not None:
        both = (valid_be, valid_nf)
        chosen: list[tuple[float, float, float]] = []
        for fac, pl in ((BE, valid_be), (NF, valid_nf)):
            vf_o = _vehicle_factory_origin(field, pl, both, tuple(chosen), profile)
            vf_origins[fac] = vf_o
            if vf_o is not None:
                chosen.append(vf_o)

    resolved: list[ResolvedStarterBuilding] = []
    for fac, base, auto_pl in ((BE, be_base, valid_be), (NF, nf_base, valid_nf)):
        if base is None:
            continue
        if auto_pl is not None:
            final_pl = _apply_starter_overrides_to_placement(
                base, auto_pl, vf_origins.get(fac), field, profile, overrides
            )
            slots: tuple[tuple[StarterBuildingKind, tuple[float, float, float] | None, float, tuple[float, float, float] | None], ...] = (
                (
                    StarterBuildingKind.COMMANDER,
                    final_pl.commander_origin,
                    final_pl.commander_yaw_degrees if final_pl.commander_yaw_degrees is not None else final_pl.yaw_degrees,
                    auto_pl.commander_origin,
                ),
                (
                    StarterBuildingKind.BARRACKS,
                    final_pl.barracks_origin,
                    final_pl.barracks_yaw_degrees if final_pl.barracks_yaw_degrees is not None else final_pl.yaw_degrees,
                    auto_pl.barracks_origin,
                ),
                (
                    StarterBuildingKind.REFINERY,
                    final_pl.refinery_origin,
                    final_pl.refinery_yaw_degrees if final_pl.refinery_yaw_degrees is not None else final_pl.yaw_degrees,
                    auto_pl.refinery_origin,
                ),
                (
                    StarterBuildingKind.VEHICLE_FACTORY,
                    final_pl.vehicle_factory_origin,
                    final_pl.vehicle_factory_yaw_degrees if final_pl.vehicle_factory_yaw_degrees is not None else final_pl.yaw_degrees,
                    vf_origins.get(fac),
                ),
            )
            for kind, origin, yaw, auto_origin in slots:
                if origin is None:
                    continue
                ov = overrides.get((fac, kind))
                ax = float(auto_origin[0]) if auto_origin is not None else float(origin[0])
                ay = float(auto_origin[1]) if auto_origin is not None else float(origin[1])
                resolved.append(
                    ResolvedStarterBuilding(
                        building_id=starter_building_id(fac, kind),
                        faction=fac,
                        kind=kind,
                        model_path=STARTER_BUILDING_PREVIEW_MODELS[(fac, kind)],
                        x=float(origin[0]),
                        y=float(origin[1]),
                        z=float(origin[2]),
                        yaw_degrees=float(yaw) % 360.0,
                        z_offset_hu=float(ov.z_offset_hu) if ov is not None else 0.0,
                        footprint_radius_hu=STARTER_BUILDING_FOOTPRINT_RADII_HU[kind],
                        is_overridden=ov is not None and not ov.is_noop,
                        auto_x=ax,
                        auto_y=ay,
                        auto_yaw_degrees=float(auto_pl.yaw_degrees) % 360.0,
                    )
                )
        else:
            # Single-base layout or unflattened/steep base terrain: still resolve the full
            # deterministic starter set (Command Vehicle + Barracks + Refinery, plus any
            # explicit Vehicle Factory override) so placed bases immediately display starter
            # buildings in 3D and honor every StarterBuildingOverride.
            other = nf_base if fac is BE else be_base
            auto_yaw = starter_base_auto_yaw_degrees(fac, base, other)
            rad = math.radians(auto_yaw)
            forward = (math.cos(rad), math.sin(rad))
            right = (-forward[1], forward[0])
            bx, by = float(base.x), float(base.y)
            if profile.building_layout == "behind":
                back_x = bx - forward[0] * float(profile.building_spacing_hu)
                back_y = by - forward[1] * float(profile.building_spacing_hu)
                side_x = right[0] * float(profile.behind_lateral_offset_hu)
                side_y = right[1] * float(profile.behind_lateral_offset_hu)
                bar_xy: tuple[float, float] | None = (back_x + side_x, back_y + side_y)
                ref_xy: tuple[float, float] | None = (back_x - side_x, back_y - side_y)
            else:
                bar_xy = (
                    bx + right[0] * float(profile.building_spacing_hu),
                    by + right[1] * float(profile.building_spacing_hu),
                )
                ref_xy = (
                    bx - right[0] * float(profile.building_spacing_hu),
                    by - right[1] * float(profile.building_spacing_hu),
                )
            fallback_slots: tuple[tuple[StarterBuildingKind, tuple[float, float] | None], ...] = (
                (StarterBuildingKind.COMMANDER, (bx, by)),
                (StarterBuildingKind.BARRACKS, bar_xy),
                (StarterBuildingKind.REFINERY, ref_xy),
                (StarterBuildingKind.VEHICLE_FACTORY, None),
            )
            for kind, auto_xy in fallback_slots:
                ov = overrides.get((fac, kind))
                if ov is not None and ov.deleted:
                    continue
                if ov is not None and ov.x is not None and ov.y is not None:
                    cx, cy = float(ov.x), float(ov.y)
                elif auto_xy is not None:
                    cx, cy = float(auto_xy[0]), float(auto_xy[1])
                else:
                    continue
                z_off = float(ov.z_offset_hu) if ov is not None else 0.0
                ox, oy, oz = _ground_starter_origin(field, fac, kind, cx, cy, profile, z_offset_hu=z_off)
                yaw = float(ov.yaw_degrees) % 360.0 if (ov is not None and ov.yaw_degrees is not None) else auto_yaw
                ax, ay = _clamp_xy_to_field(
                    field,
                    auto_xy[0] if auto_xy is not None else cx,
                    auto_xy[1] if auto_xy is not None else cy,
                    margin_hu=16.0,
                )
                resolved.append(
                    ResolvedStarterBuilding(
                        building_id=starter_building_id(fac, kind),
                        faction=fac,
                        kind=kind,
                        model_path=STARTER_BUILDING_PREVIEW_MODELS[(fac, kind)],
                        x=ox,
                        y=oy,
                        z=oz,
                        yaw_degrees=yaw,
                        z_offset_hu=z_off,
                        footprint_radius_hu=STARTER_BUILDING_FOOTPRINT_RADII_HU[kind],
                        is_overridden=ov is not None and not ov.is_noop,
                        auto_x=ax,
                        auto_y=ay,
                        auto_yaw_degrees=auto_yaw,
                    )
                )
    return tuple(resolved)


def _inventory(entities: tuple[VMFEntity, ...]) -> tuple[tuple[str, int], ...]:
    counts: dict[str, int] = {}
    for entity in entities:
        counts[entity.classname] = counts.get(entity.classname, 0) + 1
    return tuple(sorted(counts.items()))


def _entity_visgroup(entity: VMFEntity) -> int:
    if entity.visgroup_id is not None:
        return entity.visgroup_id
    if entity.classname in ("info_overlay", "infodecal"):
        return _TRACKS_GROUP.id
    if entity.classname in ("prop_static", "info_lighting"):
        return _PROPS_GROUP.id
    if entity.classname.startswith("emp_"):
        return _GAMEPLAY_GROUP.id
    if entity.classname == "sky_camera":
        return _SKYBOX_3D_GROUP.id
    if entity.classname == "func_viscluster":
        return _VIS_OPT_GROUP.id
    if entity.classname == "func_detail":
        return _STRUCTURES_GROUP.id
    return _ENVIRONMENT_GROUP.id


def build_empires_starter_document(
    project_state: ProjectState,
    terrain_result: TerrainResult,
    profile: EmpiresStarterProfile = DEFAULT_EMPIRES_STARTER_PROFILE,
    *,
    alpha_mask: HeightField | None = None,
    include_world_hull: bool = True,
    catalog: MaterialCatalog | None = None,
    scaled_mprefab_models: Mapping[tuple[str, float], str] | None = None,
    scaled_prop_models: Mapping[tuple[str, float], str] | None = None,
    populate_structures: bool | None = None,
) -> EmpiresStarterBuildResult:
    """Build a sealed Hammer-ready starter VMF from committed data.

    Historical fixtures can opt out of the world hull and editor grouping to
    apply their own compile geometry.
    """

    try:
        ensure_valid(project_state)
    except (CoreError, TypeError, ValueError) as error:
        return _failure("invalid_project_state", str(error))
    if not isinstance(terrain_result, TerrainResult):
        return _failure("invalid_terrain_result", "starter export requires a committed TerrainResult")
    if project_state.terrain_result is None:
        return _failure("missing_committed_terrain", "starter export requires committed terrain")
    if terrain_result is not project_state.terrain_result:
        return _failure("stale_terrain_result", "supplied TerrainResult is not the exact committed project snapshot")
    field = terrain_result.heightfield
    if not math.isclose(field.world_width_hu, project_state.map_width_hu, rel_tol=0.0, abs_tol=1e-9):
        return _failure("world_width_mismatch", "committed HeightField width does not match ProjectState")
    if not math.isclose(field.world_height_hu, project_state.map_height_hu, rel_tol=0.0, abs_tol=1e-9):
        return _failure("world_height_mismatch", "committed HeightField height does not match ProjectState")
    be_base = project_state.be_base
    nf_base = project_state.nf_base
    if be_base is None or nf_base is None:
        return _failure("missing_faction_base", "both BE and NF bases are required for a starter candidate")
    if be_base.faction is not BE or nf_base.faction is not NF:
        return _failure("invalid_faction_base", "configured faction bases must be BE and NF respectively")
    if not _inside(field, be_base.x, be_base.y, 0.0) or not _inside(field, nf_base.x, nf_base.y, 0.0):
        return _failure("base_out_of_bounds", "both faction bases must lie inside the committed HeightField bounds")
    if _distance(be_base, nf_base) < profile.base_min_separation_hu:
        return _failure("base_overlap", "BE and NF bases are too close for the conservative starter profile")
    if len({resource.resource_id for resource in project_state.resources}) != len(project_state.resources):
        return _failure("duplicate_resource_id", "resource identifiers must be unique")
    for resource in project_state.resources:
        if not _inside(field, resource.x, resource.y, 0.0):
            return _failure("resource_out_of_bounds", f"resource {resource.resource_id!r} lies outside the committed map")
    z_offset = _resolve_export_z_offset(project_state, profile)
    validate_z_offset_bounds(
        field,
        z_offset,
        base_brush_depth_hu=float(profile.base_brush_depth_hu),
        include_hull_margin=include_world_hull,
    )
    shifted_field = _shift_heightfield(field, z_offset)
    shifted_water_level = (
        None if terrain_result.water_level_hu is None else float(terrain_result.water_level_hu) + z_offset
    )
    try:
        budget_profile = MapSizeBudgetProfile(
            name="empires_starter",
            tile_target_width_hu=profile.terrain_tile_target_width_hu,
            power=profile.terrain_power,
            minimum_tiles_x=profile.terrain_tiles_x,
            minimum_tiles_y=profile.terrain_tiles_y,
        )
        if profile.align_to_core_grid:
            budget = calculate_aligned_map_size_budget(
                project_state,
                budget_profile,
                (field.grid_width, field.grid_height),
                profile.terrain_power_candidates or (profile.terrain_power,),
            )
        else:
            budget = calculate_map_size_budget(project_state, budget_profile)
    except (SourceExportError, ValueError) as error:
        return _failure("invalid_terrain_budget", str(error))
    from core.seamless_live_workflow import is_clean_canvas_profile
    from core.terrain.mountain_fortress_v3_layout import (
        FOUR_TIER_ABYSS_KILL_VMF_Z_HU,
        is_four_tier_alpine_profile,
    )

    is_clean_canvas = is_clean_canvas_profile(project_state.terrain_settings.geology_profile)
    eff_populate = (
        False
        if is_clean_canvas
        else (bool(profile.populate_structures) if populate_structures is None else bool(populate_structures))
    )
    is_four_tier_mf = (
        project_state.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS
        and is_four_tier_alpine_profile(project_state.terrain_settings.geology_profile)
    )
    if eff_populate:
        extra_resources = _extra_resources(
            shifted_field, tuple(project_state.resources), be_base, nf_base, profile
        )
        if isinstance(extra_resources, StarterDiagnostic):
            return EmpiresStarterBuildResult(success=False, diagnostics=(extra_resources,))
        be_placement = _placement(shifted_field, be_base, nf_base, profile)
        nf_placement = _placement(shifted_field, nf_base, be_base, profile)
        placement_errors = tuple(item for item in (be_placement, nf_placement) if isinstance(item, StarterDiagnostic))
        if placement_errors:
            return EmpiresStarterBuildResult(success=False, diagnostics=placement_errors)
        assert isinstance(be_placement, StarterPlacement)
        assert isinstance(nf_placement, StarterPlacement)
        if _placements_overlap(be_placement, nf_placement, profile):
            return _failure("base_placement_overlap", "the selected BE and NF starter patches overlap")
    else:
        extra_resources = ()
        be_placement = None
        nf_placement = None

    lprofile = landscape_profile(project_state.terrain_settings.style)
    if (
        project_state.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS
        and project_state.skybox is None
        and profile.skyname == DEFAULT_EMPIRES_STARTER_PROFILE.skyname
    ):
        from .alpine_env_pack import apply_alpine_moon_env_profile

        profile = apply_alpine_moon_env_profile(
            profile, project_state, soundscape=lprofile.default_soundscape
        )
    implicit_preset = implicit_biome_preset(project_state.terrain_settings.style, project_state.textures)
    if implicit_preset is not None and project_state.skybox is None:
        if implicit_preset.atmosphere is not None:
            atm = implicit_preset.atmosphere
            if profile.skyname == DEFAULT_EMPIRES_STARTER_PROFILE.skyname:
                profile = replace(
                    profile,
                    skyname=atm.skyname,
                    sun_pitch_degrees=float(atm.sun_pitch_degrees),
                    sun_yaw_degrees=float(atm.sun_yaw_degrees),
                    sun_light=atm.sun_light,
                    ambient_light=atm.ambient_light,
                    env_sun_enabled=bool(atm.env_sun_enabled),
                    env_sun_color=atm.env_sun_color,
                    fog_enabled=bool(atm.fog_enabled),
                    fog_color=atm.fog_color,
                    fog_start_hu=float(atm.fog_start_hu),
                    fog_end_hu=float(atm.fog_end_hu),
                    soundscape=lprofile.default_soundscape,
                )

    slots = project_state.textures.slots if project_state.textures is not None else None
    surface = starter_surface(project_state, field, profile, alpha_mask=alpha_mask, catalog=catalog)
    terrain_document = build_vmf_document(
        project_state,
        terrain_result,
        SourceExportSettings(
            power=budget.power,
            tiles_x=budget.tiles_x,
            tiles_y=budget.tiles_y,
            base_brush_depth_hu=float(profile.base_brush_depth_hu),
            material=surface.material,
            path_material=surface.path_material,
            path_max_slope_degrees=32.0 if surface.path_material is not None else None,
            seabed_material=surface.seabed_material,
            seabed_max_z_hu=(
                surface.seabed_max_z_hu
                if surface.seabed_max_z_hu is not None
                else ((terrain_result.water_level_hu + 28.0) if terrain_result.water_level_hu is not None else None)
            ),
            seabed_min_z_hu=surface.seabed_min_z_hu,
            seabed_use_median=surface.seabed_min_z_hu is not None,
            # Wall-aligned UV axes on steep cliff tiles eliminate vertical texture stretching,
            # while flat/gentle tiles keep canonical [1 0 0 0] / [0 -1 0 0] world projection.
            compensate_slope_texture=True,
            z_offset_hu=z_offset,
        ),
        alpha_mask=surface.alpha_mask,
        path_mask=surface.path_mask,
        path_alpha_mask=surface.path_alpha_mask,
    )
    ids = DeterministicIdAllocator(first_id=_existing_max_id(terrain_document) + 1)
    world = World(
        vmf_id=terrain_document.world.vmf_id,
        solids=terrain_document.world.solids,
        classname=terrain_document.world.classname,
        mapversion=terrain_document.world.mapversion,
        properties=(("skyname", profile.skyname), ("detailvbsp", DETAIL_VBSP_NAME), ("detailmaterial", COMBINED_DETAIL_MATERIAL)),
    )
    # Choose valley-axis-oblique sun angles automatically when using default lighting so
    # both bases and valley floors receive warm sunlight while cliffs stay sculpted in relief.
    use_auto_sun_angles = (
        math.isclose(float(profile.sun_pitch_degrees), DEFAULT_EMPIRES_STARTER_PROFILE.sun_pitch_degrees, abs_tol=1e-6)
        and math.isclose(float(profile.sun_yaw_degrees), DEFAULT_EMPIRES_STARTER_PROFILE.sun_yaw_degrees, abs_tol=1e-6)
    )
    use_3d_skybox = include_world_hull and profile.enable_3d_skybox
    sky_ring_settings = SkyboxRingSettings(
        ridge_height_hu=DEFAULT_RIDGE_HEIGHT_HU * float(profile.skybox_3d_ridge_scale),
        inner_ring_power=int(profile.skybox_3d_inner_power),
        horizon_mode=(
            "cloud_abyss"
            if (project_state.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS and not (is_four_tier_mf and not eff_populate))
            else "mountain_ring"
        ),
    )
    outer_hx: float | None = None
    outer_hy: float | None = None
    if use_3d_skybox:
        half_x_f = field.world_width_hu / 2.0
        half_y_f = field.world_height_hu / 2.0
        overlap_f = min(float(sky_ring_settings.inner_overlap_hu), half_x_f * 0.25, half_y_f * 0.25)
        outer_hx = (half_x_f - overlap_f) + sky_ring_settings.total_reach_hu
        outer_hy = (half_y_f - overlap_f) + sky_ring_settings.total_reach_hu

    atmosphere_setup = build_synced_atmosphere_setup(
        profile.skyname,
        fog_start_hu=float(profile.fog_start_hu),
        fog_end_hu=float(profile.fog_end_hu),
        sun_pitch_degrees=None if use_auto_sun_angles else float(profile.sun_pitch_degrees),
        sun_yaw_degrees=None if use_auto_sun_angles else float(profile.sun_yaw_degrees),
        sun_light=profile.sun_light,
        ambient_light=profile.ambient_light,
        sun_light_hdr=profile.sun_light_hdr,
        ambient_light_hdr=profile.ambient_light_hdr,
        fog_color=None if profile.fog_color == DEFAULT_EMPIRES_STARTER_PROFILE.fog_color else profile.fog_color,
        fog_color2=profile.fog_color2,
        fallback_fog_color=profile.fog_color,
        fog_max_density=float(profile.fog_max_density),
        sun_spread_angle=float(profile.sun_spread_angle),
        balance_colors=False,
        world_width_hu=field.world_width_hu,
        world_height_hu=field.world_height_hu,
        max_height_span_hu=max(float(field.values.max()) - float(field.values.min()), 4096.0),
        farz_min_hu=profile.farz_min_hu,
        preserve_fog_distances=bool(profile.preserve_fog_distances),
        skybox_outer_half_x_hu=outer_hx,
        skybox_outer_half_y_hu=outer_hy,
        sky_fog_start_hu=profile.sky_fog_start_hu if use_3d_skybox else None,
        sky_fog_end_hu=profile.sky_fog_end_hu if use_3d_skybox else None,
        base_points=((float(be_base.x), float(be_base.y)), (float(nf_base.x), float(nf_base.y))),
        tonemap_min_exposure=float(profile.tonemap_min_exposure),
        tonemap_max_exposure=float(profile.tonemap_max_exposure),
        tonemap_bloom_scale=float(profile.tonemap_bloom_scale),
        tonemap_bloom_exponent=2.6,
        tonemap_bloom_saturation=0.9,
        tonemap_rate=float(profile.tonemap_rate),
    )
    effective_sun_pitch = atmosphere_setup.sun_pitch_degrees
    effective_sun_yaw = atmosphere_setup.sun_yaw_degrees
    effective_fog_color = atmosphere_setup.horizon_fog_color
    effective_fog_color2 = atmosphere_setup.horizon_fog_color2
    effective_fog_dir = atmosphere_setup.fog_dir
    effective_fog_blend = atmosphere_setup.fog_blend
    effective_fog_max_density = atmosphere_setup.fog_max_density
    effective_fog_start = atmosphere_setup.fog_start_hu
    effective_fog_end = atmosphere_setup.fog_end_hu

    entities: list[VMFEntity] = [
        build_light_environment_entity(
            atmosphere_setup,
            ids=ids,
            origin=_point_text((0.0, 0.0, z_offset)),
        )
    ]
    # Atmosphere entities as in the official maps (D-114/D-140).  Origins are inert; shadow direction follows the sun.
    if profile.env_sun_enabled:
        entities.append(
            build_env_sun_entity(
                atmosphere_setup,
                ids=ids,
                origin=_point_text((0.0, 0.0, 320.0 + z_offset)),
                render_color=profile.env_sun_color,
                size=profile.env_sun_size,
                overlay_size=profile.env_sun_overlay_size,
                overlay_color=profile.env_sun_overlay_color,
            )
        )
    fog_controller_entity: VMFEntity | None = None
    if profile.fog_enabled:
        fog_controller_entity = build_fog_controller_entity(
            atmosphere_setup,
            ids=ids,
            origin=_point_text((0.0, 0.0, 256.0 + z_offset)),
            targetname="fog_controller",
        )
        entities.append(fog_controller_entity)
    if profile.tonemap_enabled:
        entities.extend(
            build_tonemap_entities(
                atmosphere_setup,
                ids=ids,
                origin=_point_text((0.0, 0.0, 288.0 + z_offset)),
                logic_origin=_point_text((0.0, 0.0, 304.0 + z_offset)),
                targetname="tg_tonemap",
                include_logic_auto=True,
            )
        )
    shadow_pitch = max(15.0, min(85.0, abs(float(effective_sun_pitch))))
    entities.append(
        _entity(
            ids,
            "shadow_control",
            (
                ("targetname", "shadow_control"),
                ("origin", _point_text((0.0, 0.0, 192.0 + z_offset))),
                ("angles", f"{format_float(shadow_pitch)} {format_float(effective_sun_yaw)} 0"),
                ("color", profile.shadow_color),
                ("distance", format_float(profile.shadow_distance_hu)),
            ),
        )
    )
    if profile.soundscape is not None:
        entities.append(
            _entity(
                ids,
                "env_soundscape",
                (("origin", _point_text((0.0, 0.0, 128.0 + z_offset))), ("soundscape", profile.soundscape), ("radius", "-1")),
            )
        )
    _style = project_state.terrain_settings.style
    _tex_preset = str(getattr(getattr(project_state, "textures", None), "preset_id", "") or "").lower()
    if _style is TerrainStyle.MOUNTAIN_FORTRESS or any(k in _tex_preset for k in ("snow", "alpine", "winter", "glac")):
        _empires_skin = "2"  # Empires 2.39 Snow soldier camouflage (verified across 7/7 snow maps)
    elif _style is TerrainStyle.MESA or any(k in _tex_preset for k in ("desert", "arid", "sand")):
        _empires_skin = "3"  # Empires 2.39 Desert soldier camouflage
    else:
        _empires_skin = "0"
    entities.append(
        _entity(
            ids,
            "emp_info_params",
            (
                ("AllowedTeams", "0"),
                ("Skin", _empires_skin),
                ("AutoResearch", "0"),
                ("NFRes", str(project_state.starting_resources)),
                ("ImpRes", str(project_state.starting_resources)),
                ("NFReinf", str(project_state.starting_tickets)),
                ("ImpReinf", str(project_state.starting_tickets)),
                ("origin", _point_text((0.0, 0.0, z_offset))),
            ),
        )
    )
    overview_z = max(float(field.values.max()) + profile.overview_height_offset_hu, 1.0) + z_offset
    entities.append(
        _entity(
            ids,
            "emp_info_map_overview",
            (("origin", _point_text((0.0, 0.0, overview_z))), ("angles", "90 0 0")),
        )
    )

    overrides = starter_building_override_map(project_state.starter_building_overrides)
    factory_warnings: list[str] = []
    factory_origins: list[tuple[float, float, float] | None] = []
    placements: tuple[StarterPlacement, ...] = ()
    links: tuple[StarterResourceLink, ...] = ()
    if not eff_populate:
        # Bare-terrain mode: 0 buildings, 0 resources, 0 props — only 2 grounded test spawns (1 BE + 1 NF).
        for base_a, base_b, spawn_class, prefix in (
            (be_base, nf_base, "emp_info_player_imp", "be"),
            (nf_base, be_base, "emp_info_player_nf", "nf"),
        ):
            sx, sy = _clamp_xy_to_field(shifted_field, float(base_a.x), float(base_a.y), margin_hu=16.0)
            sz = shifted_field.sample_world(sx, sy) + 16.0
            yaw = math.degrees(math.atan2(float(base_b.y) - float(base_a.y), float(base_b.x) - float(base_a.x))) % 360.0
            entities.append(
                _entity(
                    ids,
                    spawn_class,
                    (
                        ("spawnflags", "0"),
                        ("origin", _point_text((sx, sy, sz))),
                        ("targetname", f"tg_{prefix}_spawn_01"),
                        ("pointNumber", "0"),
                        ("spawnEnabled", "1"),
                        ("angles", _angles(yaw)),
                    ),
                )
            )
    else:
        if profile.export_vehicle_factory:
            base_placements = (be_placement, nf_placement)
            for placement in base_placements:
                origin = _vehicle_factory_origin(
                    shifted_field,
                    placement,
                    base_placements,
                    tuple(item for item in factory_origins if item is not None),
                    profile,
                )
                factory_origins.append(origin)
                vf_ov = overrides.get((placement.faction, StarterBuildingKind.VEHICLE_FACTORY))
                vf_handled_by_override = vf_ov is not None and (vf_ov.deleted or (vf_ov.x is not None and vf_ov.y is not None))
                if origin is None and not vf_handled_by_override:
                    factory_warnings.append(
                        f"vehicle_factory_skipped: no valid flat patch at least "
                        f"{format_float(profile.factory_min_commander_distance_hu)} HU behind the "
                        f"{placement.faction.value} commander; no {placement.faction.value} vehicle factory was exported."
                    )
        else:
            factory_origins = [None, None]
        placements = tuple(
            _apply_starter_overrides_to_placement(base, placement, origin, shifted_field, profile, overrides)
            for base, placement, origin in zip((be_base, nf_base), (be_placement, nf_placement), factory_origins)
        )
        links_list: list[StarterResourceLink] = []
        for placement, prefix in ((placements[0], "be"), (placements[1], "nf")):
            if placement.refinery_origin is not None:
                links_list.append(
                    StarterResourceLink(
                        placement.faction,
                        f"base-{prefix}-resource",
                        placement.refinery_origin,
                        f"tg_{prefix}_resource_01",
                        f"tg_{prefix}_refinery",
                    )
                )
        links = tuple(links_list)
        link_by_faction = {link.faction: link for link in links}
        for placement, commander_class, barracks_class, refinery_class, prefix in (
            (placements[0], "emp_imp_commander", "emp_building_imp_barracks", "emp_building_imp_refinery", "be"),
            (placements[1], "emp_nf_commander", "emp_building_nf_barracks", "emp_building_nf_refinery", "nf"),
        ):
            resource_link = link_by_faction.get(placement.faction)
            resource_targetname = resource_link.resource_targetname if resource_link is not None else f"tg_{prefix}_resource_01"
            refinery_targetname = resource_link.refinery_targetname if resource_link is not None else f"tg_{prefix}_refinery"
            cmd_yaw = placement.commander_yaw_degrees if placement.commander_yaw_degrees is not None else placement.yaw_degrees
            bar_yaw = placement.barracks_yaw_degrees if placement.barracks_yaw_degrees is not None else placement.yaw_degrees
            ref_yaw = placement.refinery_yaw_degrees if placement.refinery_yaw_degrees is not None else placement.yaw_degrees
            vf_yaw = placement.vehicle_factory_yaw_degrees if placement.vehicle_factory_yaw_degrees is not None else placement.yaw_degrees
            if placement.commander_origin is not None:
                entities.append(
                    _entity(
                        ids,
                        commander_class,
                        (
                            ("spawnflags", "0"),
                            ("origin", _point_text(placement.commander_origin)),
                            ("targetname", f"tg_{prefix}_commander"),
                            ("angles", _angles(cmd_yaw)),
                        ),
                    )
                )
            if placement.barracks_origin is not None:
                entities.append(
                    _entity(
                        ids,
                        barracks_class,
                        (
                            ("spawnflags", "0"),
                            ("origin", _point_text(placement.barracks_origin)),
                            ("targetname", f"tg_{prefix}_barracks"),
                            ("angles", _angles(bar_yaw)),
                            ("startBuilt", "1"),
                        ),
                    )
                )
            if placement.refinery_origin is not None:
                entities.append(
                    _entity(
                        ids,
                        refinery_class,
                        (
                            ("spawnflags", "0"),
                            ("origin", _point_text(placement.refinery_origin)),
                            ("targetname", refinery_targetname),
                            ("target", resource_targetname),
                            ("angles", _angles(ref_yaw)),
                            ("startBuilt", "1"),
                        ),
                    )
                )
            if placement.vehicle_factory_origin is not None:
                entities.append(
                    _entity(
                        ids,
                        VEHICLE_FACTORY_CLASSNAMES[placement.faction],
                        (
                            ("spawnflags", "0"),
                            ("origin", _point_text(placement.vehicle_factory_origin)),
                            ("targetname", f"tg_{prefix}_vehiclefactory"),
                            ("model", VEHICLE_FACTORY_MODELS[placement.faction]),
                            ("angles", _angles(vf_yaw)),
                            ("startBuilt", "1"),
                        ),
                    )
                )
            spawn_offsets = ((200.0, 0.0), (0.0, 200.0), (-200.0, 0.0), (0.0, -200.0))
            spawn_anchor = placement.spawn_anchor_origin or placement.barracks_origin or placement.commander_origin
            spawn_yaw = bar_yaw if placement.barracks_origin is not None else cmd_yaw
            if spawn_anchor is not None:
                for index in range(profile.spawn_count_per_faction):
                    offset_x, offset_y = spawn_offsets[index % len(spawn_offsets)]
                    spawn_x, spawn_y = _clamp_xy_to_field(
                        shifted_field, spawn_anchor[0] + offset_x, spawn_anchor[1] + offset_y, margin_hu=16.0
                    )
                    spawn_z = shifted_field.sample_world(spawn_x, spawn_y)
                    spawn_class = "emp_info_player_imp" if placement.faction is BE else "emp_info_player_nf"
                    entities.append(
                        _entity(
                            ids,
                            spawn_class,
                            (
                                ("spawnflags", "0"),
                                ("origin", _point_text((spawn_x, spawn_y, spawn_z))),
                                ("targetname", f"tg_{prefix}_spawn_{index + 1:02d}"),
                                ("pointNumber", str(index)),
                                ("spawnEnabled", "1"),
                                ("angles", _angles(spawn_yaw)),
                            ),
                        )
                    )
            base_node_origin = (
                resource_link.resource_origin
                if resource_link is not None
                else placement.refinery_node_origin
            )
            if base_node_origin is not None:
                base_prop_targetname = f"{resource_targetname}_prop"
                has_prebuilt_refinery = placement.refinery_origin is not None
                entities.append(
                    _entity(
                        ids,
                        "emp_resource_point",
                        (
                            ("spawnflags", "0"),
                            ("origin", _point_text(base_node_origin)),
                            ("angles", "0 0 0"),
                            ("targetname", resource_targetname),
                            ("Enabled", "1"),
                            ("ResourcesSecond", format_float(profile.resource_rate_per_second)),
                        ),
                        connections=_resource_point_connections(base_prop_targetname),
                    )
                )
                entities.append(
                    _entity(
                        ids,
                        "emp_resource_point_prop",
                        (
                            ("spawnflags", "0"),
                            ("origin", _point_text(base_node_origin)),
                            ("angles", "0 0 0"),
                            ("targetname", base_prop_targetname),
                            ("model", profile.resource_prop_model),
                            ("skin", "0"),
                            ("fademindist", "-1"),
                            ("disableshadows", "1"),
                            # Pre-built refinery occupies this node at round start; if deleted, show rock ready to build.
                            ("Enabled", "0" if has_prebuilt_refinery else "1"),
                        ),
                    )
                )
        for extra in extra_resources:
            extra_prop_targetname = f"{extra.resource_targetname}_prop"
            entities.append(
                _entity(
                    ids,
                    "emp_resource_point",
                    (
                        ("spawnflags", "0"),
                        ("origin", _point_text(extra.resource_origin)),
                        ("angles", "0 0 0"),
                        ("targetname", extra.resource_targetname),
                        ("Enabled", "1"),
                        ("ResourcesSecond", format_float(profile.resource_rate_per_second * float(extra.value_multiplier))),
                    ),
                    connections=_resource_point_connections(extra_prop_targetname),
                )
            )
            entities.append(
                _entity(
                    ids,
                    "emp_resource_point_prop",
                    (
                        ("spawnflags", "0"),
                        ("origin", _point_text(extra.resource_origin)),
                        ("angles", "0 0 0"),
                        ("targetname", extra_prop_targetname),
                        ("model", profile.resource_prop_model),
                        ("skin", "0"),
                        ("fademindist", "-1"),
                        ("disableshadows", "1"),
                        ("Enabled", "1"),
                    ),
                )
            )

    track_width, track_main_only = effective_track_options(project_state)
    if eff_populate and track_width > 0.0:
        implicit_preset_track = (
            implicit_preset.slots.track_overlay_material
            if implicit_preset is not None
            else None
        )
        track_mat = (
            slots.track_overlay_material
            if slots is not None and slots.track_overlay_material
            else (implicit_preset_track or TRACK_MATERIAL)
        )
        try:
            entities.extend(
                _shift_entity_z(entity, z_offset)
                for entity in build_path_overlays(
                    project_state, world.solids, track_width, ids, material=track_mat, main_only=track_main_only
                )
            )
        except SourceExportError as error:
            return _failure("invalid_path_overlays", str(error))
    prop_count = 0
    if eff_populate:
        placements_props = all_prop_placements(
            project_state, field, PropSettings(density=float(profile.prop_density), seed_offset=int(profile.prop_seed_offset))
        )
        if include_world_hull and float(profile.prop_density) > 0.0:
            blockade = vista_blockade_placements(project_state, field)
            if blockade:
                blockade = filter_prop_placements_by_exclusions(project_state, blockade)
                blockade = filter_procedural_props_by_allowed_models(project_state, blockade)
            if blockade:
                filtered = tuple(
                    rock
                    for rock in blockade
                    if all(
                        math.hypot(rock.x - other.x, rock.y - other.y)
                        >= max(420.0, tree_rock_min_distance_hu(rock.kind_id, other.kind_id))
                        for other in placements_props
                    )
                )
                placements_props = placements_props + filtered
        prop_entities = build_prop_entities(
            placements_props,
            shifted_field,
            ids,
            ecology=lprofile.ecology,
            category_models=project_state.prop_category_models,
            allowed_spawn_models=project_state.allowed_spawn_models,
            catalog_version=project_state.prop_catalog_version,
            fog_end_hu=effective_fog_end,
            fog_max_density=effective_fog_max_density,
            scaled_prop_models=scaled_prop_models,
        )
        prop_count = sum(1 for entity in prop_entities if entity.classname == "prop_static")
        entities.extend(prop_entities)
    else:
        placements_props = ()
    if eff_populate and float(profile.prop_density) > 0.0:
        dressing_anchors = tuple(
            BaseDressingAnchor(
                faction=placement.faction,
                yaw_degrees=placement.yaw_degrees,
                commander_xy=(
                    None
                    if placement.commander_origin is None
                    else (placement.commander_origin[0], placement.commander_origin[1])
                ),
                barracks_xy=(
                    None
                    if placement.barracks_origin is None
                    else (placement.barracks_origin[0], placement.barracks_origin[1])
                ),
                refinery_xy=(
                    None
                    if placement.refinery_origin is None
                    else (placement.refinery_origin[0], placement.refinery_origin[1])
                ),
                vehicle_factory_xy=(
                    None
                    if placement.vehicle_factory_origin is None
                    else (placement.vehicle_factory_origin[0], placement.vehicle_factory_origin[1])
                ),
                fallback_xy=(
                    (float(be_base.x), float(be_base.y))
                    if placement.faction is BE
                    else (float(nf_base.x), float(nf_base.y))
                ),
            )
            for placement in placements
        )
        dressing = build_base_dressing_entities(
            project_state,
            shifted_field,
            dressing_anchors,
            placements_props,
            ids,
            decal_textures=slots.decal_materials if slots is not None else None,
            fog_end_hu=effective_fog_end,
            fog_max_density=effective_fog_max_density,
        )
        entities.extend(dressing.entities)
        prop_count += sum(1 for entity in dressing.entities if entity.classname == "prop_static")

        # Cliff weathering overlays & animated surf wave overlays (strictly within Source's 512 overlay cap,
        # leaving headroom for skyboxfade horizon vignette overlays).
        overlay_count = sum(1 for entity in entities if entity.classname == "info_overlay")
        overlay_headroom = max(0, (MAX_OVERLAYS - 16) - overlay_count)
        if terrain_result.water_level_hu is not None and overlay_headroom > 0:
            shore_overlays = build_shoreline_wave_overlays(
                field,
                terrain_result.water_level_hu,
                world.solids,
                ids,
                max_overlays=min(64, overlay_headroom),
            )
            entities.extend(_shift_entity_z(entity, z_offset) for entity in shore_overlays)
            overlay_headroom -= len(shore_overlays)
        if overlay_headroom > 0:
            cliff_overlays = build_cliff_overlays(
                project_state,
                field,
                world.solids,
                ids,
                ecology=lprofile.ecology,
                water_level_hu=terrain_result.water_level_hu,
                max_overlays=min(84, overlay_headroom),
            )
            entities.extend(_shift_entity_z(entity, z_offset) for entity in cliff_overlays)

        # Subtle woodland fallen logs & scenic outer roadside wooden fences (respecting MAX_EXPORT_STATIC_PROPS).
        accent_budget = min(32, max(0, (MAX_EXPORT_STATIC_PROPS - 400) - prop_count))
        if accent_budget > 0:
            accents = build_woodland_and_roadside_accents(
                project_state,
                shifted_field,
                placements_props,
                ids,
                ecology=lprofile.ecology,
                water_level_hu=shifted_water_level,
                max_accents=accent_budget,
                fog_end_hu=effective_fog_end,
                fog_max_density=effective_fog_max_density,
            )
            entities.extend(accents)
            prop_count += sum(1 for entity in accents if entity.classname == "prop_static")

        # Spatial zone soundscapes (high-altitude wind, shoreline surf, forest birds) complementing global fallback.
        zone_soundscapes = build_zone_soundscape_entities(
            shifted_field,
            ids=ids,
            ecology=lprofile.ecology,
            water_level_hu=shifted_water_level,
            tree_placements=placements_props,
            base_soundscape=None,  # global fallback already emitted above
        )
        entities.extend(zone_soundscapes)
    # Automatic landmark env_cubemap probes + offline procedural DX9 HDR fallback cubemap.
    # Allocated before structures/water/skybox/hull solids so entity IDs stay contiguous after terrain solids.
    cubemap_bundle = (
        build_auto_cubemaps_bundle(
            project_state,
            field,
            ids=ids,
            map_name=project_state.map_name,
            fog_color=effective_fog_color,
            z_offset_hu=z_offset,
            water_level_hu=terrain_result.water_level_hu,
            visgroup_id=_ENVIRONMENT_GROUP.id if include_world_hull else None,
        )
        if eff_populate
        else None
    )
    if cubemap_bundle is not None and cubemap_bundle.entities:
        entities.extend(cubemap_bundle.entities)
    if cubemap_bundle is not None and cubemap_bundle.fallback is not None:
        fallback_bytes = cubemap_bundle.fallback.vtf_bytes
        register_dynamic_terrain_vtf(
            cubemap_bundle.fallback.texture_name,
            lambda _payload=fallback_bytes: _payload,
        )
    visgroups: tuple[Visgroup, ...] = ()
    skybox_disp_count = 0
    vis_opt_plan: VisOptimizationPlan | None = None
    vis_blocker_solids: tuple = ()
    structures_plan: StructuresVMFPlan = plan_structures_vmf(
        project_state.structures if eff_populate else (),
        field,
        water_level_hu=terrain_result.water_level_hu,
        z_offset_hu=z_offset,
    )
    if structures_plan.geometries:
        remaining_struct_budget = max(0, MAX_EXPORT_STATIC_PROPS - prop_count)
        struct_res = materialize_structures_vmf(
            structures_plan,
            ids=ids,
            visgroup_id=_STRUCTURES_GROUP.id if include_world_hull else None,
            prop_visgroup_id=_STRUCTURES_GROUP.id if include_world_hull else None,
            max_prop_budget=remaining_struct_budget,
            fog_end_hu=effective_fog_end,
            fog_max_density=effective_fog_max_density,
        )
        entities.extend(struct_res.entities)
        prop_count += struct_res.prop_count
    mprefab_vis_solids: tuple = ()
    mprefab_zone_clips: tuple = ()
    if eff_populate and project_state.mprefab_instances and project_state.mprefab_definitions:
        remaining_mp_budget = max(0, MAX_EXPORT_STATIC_PROPS - prop_count)
        mp_res = materialize_mprefabs_vmf(
            project_state.mprefab_definitions,
            project_state.mprefab_instances,
            field,
            ids=ids,
            prop_visgroup_id=_STRUCTURES_GROUP.id if include_world_hull else None,
            vis_blocker_visgroup_id=_MPREFAB_VIS_GROUP.id if include_world_hull else None,
            zone_visgroup_id=_BLOCK_ZONES_GROUP.id if include_world_hull else None,
            z_offset_hu=z_offset,
            fog_end_hu=effective_fog_end,
            fog_max_density=effective_fog_max_density,
            max_prop_budget=remaining_mp_budget,
            scaled_model_paths=scaled_mprefab_models,
        )
        if mp_res.prop_entities:
            entities.extend(mp_res.prop_entities)
            prop_count += mp_res.prop_count
        if mp_res.lighting_entities:
            entities.extend(mp_res.lighting_entities)
        mprefab_vis_solids = mp_res.vis_blocker_solids
        mprefab_zone_clips = mp_res.zone_clip_solids
        if mp_res.zone_entities:
            entities.extend(mp_res.zone_entities)
    convex_brush_world_solids: tuple = ()
    if project_state.convex_brushes:
        cb_res = materialize_convex_brushes_procedural(
            project_state.convex_brushes,
            ids=ids,
            visgroup_id=_STRUCTURES_GROUP.id if include_world_hull else None,
            z_offset_hu=z_offset,
            brush_entities=getattr(project_state, "brush_entities", ()),
        )
        convex_brush_world_solids = cb_res.world_solids
        if cb_res.entities:
            entities.extend(cb_res.entities)
    procedural_added_overlay_ids: set[int] = set()
    if getattr(project_state, "added_entities", ()):
        from .overlay_vmf import materialize_procedural_added_entities

        added_ents_vmf = materialize_procedural_added_entities(
            project_state.added_entities,
            ids=ids,
            z_offset_hu=z_offset,
            visgroup_id=_STRUCTURES_GROUP.id if include_world_hull else None,
        )
        for ae_vmf in added_ents_vmf:
            entities.append(ae_vmf)
            if ae_vmf.classname.strip().lower() == "info_overlay":
                procedural_added_overlay_ids.add(int(ae_vmf.entity_id))
    if project_state.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS or is_clean_canvas:
        from .alpine_env_pack import (
            build_alpine_abyss_trigger_hurt_entity,
            materialize_auto_alpine_cliff_overhangs_vmf,
        )

        if eff_populate and project_state.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS:
            auto_overhangs = materialize_auto_alpine_cliff_overhangs_vmf(
                project_state,
                field,
                ids=ids,
                visgroup_id=_PROPS_GROUP.id if include_world_hull else None,
                z_offset_hu=z_offset,
                fog_end_hu=effective_fog_end,
                fog_max_density=effective_fog_max_density,
                max_prop_budget=max(0, MAX_EXPORT_STATIC_PROPS - prop_count),
            )
            if auto_overhangs:
                entities.extend(auto_overhangs)
                prop_count += sum(1 for ent in auto_overhangs if ent.classname == "prop_static")
        entities.append(
            build_alpine_abyss_trigger_hurt_entity(
                field,
                ids=ids,
                z_offset_hu=z_offset,
                visgroup_id=_BLOCK_ZONES_GROUP.id if include_world_hull else None,
                targetname="emp_mf_abyss_kill" if is_four_tier_mf else "tg_alpine_abyss_hurt",
                top_z_world_hu=FOUR_TIER_ABYSS_KILL_VMF_Z_HU if is_four_tier_mf else None,
            )
        )
    if eff_populate and (project_state.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS or project_state.mprefab_instances):
        from .alpine_fortress_dressing import materialize_alpine_fortress_lights_vmf

        fortress_lights = materialize_alpine_fortress_lights_vmf(
            project_state,
            field,
            ids=ids,
            z_offset_hu=z_offset,
            visgroup_id=_ENVIRONMENT_GROUP.id if include_world_hull else None,
        )
        if fortress_lights:
            entities.extend(fortress_lights)
    water_solids: tuple = ()
    water_clip_solids: tuple = ()
    base_water_material = lprofile.default_water_material or DEFAULT_WATER_MATERIAL
    water_material = base_water_material
    skybox_water_material = base_water_material
    if terrain_result.water_level_hu is not None:
        # Wrap main water with a packed sky-tinted generic cubemap VTF (gm_fork water.vmt technique)
        # and register a dedicated $forcecheap 1 VMT for 3D-skybox ocean strips so the 3D skybox
        # never triggers real-time _rt_WaterReflection / _rt_WaterRefraction passes.
        from core.skybox_settings import parse_rgb as _parse_water_rgb

        water_material = water_material_name_for(base_water_material, effective_fog_color)
        skybox_water_material = skybox_water_material_name_for(base_water_material, effective_fog_color)
        cubemap_name = water_cubemap_texture_name(effective_fog_color)
        wr, wg, wb = _parse_water_rgb(effective_fog_color)
        register_dynamic_terrain_material(
            water_material,
            build_wrapped_water_vmt_text(base_water_material, effective_fog_color),
        )
        register_dynamic_terrain_material(
            skybox_water_material,
            build_cheap_skybox_water_vmt_text(base_water_material, effective_fog_color),
        )
        register_dynamic_terrain_vtf(
            cubemap_name,
            lambda _r=wr, _g=wg, _b=wb: generate_water_cubemap_vtf_bytes(_r, _g, _b),
        )
        water_geo = build_water_geometry(
            field,
            terrain_result.water_level_hu,
            water_material=water_material,
            open_water_edges=terrain_result.open_water_edges if include_world_hull else (),
            ids=ids,
            visgroup_id=_WATER_GROUP.id if include_world_hull else None,
            clip_visgroup_id=_HULL_GROUP.id if include_world_hull else None,
            z_offset_hu=z_offset,
            fog_color=effective_fog_color,
        )
        water_solids = water_geo.water_solids
        water_clip_solids = water_geo.clip_solids
        entities.extend(water_geo.entities)
    if include_world_hull:
        vista_openings = _canyon_openings_for_state(project_state, field)
        terrain_solids = tuple(replace(solid, visgroup_id=_TERRAIN_GROUP.id) for solid in world.solids)
        # Plan VIS optimization up front and reserve func_viscluster entity IDs before skybox solids
        # so entity IDs stay contiguous and deterministic while solid IDs allocate after skybox solids.
        viscluster_entity_ids: tuple[int, ...] = ()
        if profile.enable_vis_optimization:
            vis_settings = profile.vis_optimization_settings or DEFAULT_VIS_OPTIMIZATION_SETTINGS
            vis_opt_plan = plan_vis_optimization(
                terrain_solids,
                field,
                settings=vis_settings,
                water_level_hu=terrain_result.water_level_hu,
                structure_max_z_hu=structures_plan.max_z_hu,
                structure_bounds=tuple(
                    (g.bounds_min[0], g.bounds_max[0], g.bounds_min[1], g.bounds_max[1], g.bounds_max[2])
                    for g in structures_plan.geometries
                ),
                z_offset_hu=z_offset,
            )
            viscluster_entity_ids = tuple(ids.allocate() for _ in vis_opt_plan.visclusters)
        skybox_solids: tuple = ()
        if profile.enable_3d_skybox:
            skybox_material = (
                slots.skybox_3d_material
                if slots is not None and slots.skybox_3d_material
                else surface.material
            )
            try:
                skybox_3d = build_skybox_3d(
                    field,
                    seed=project_state.seed,
                    ids=ids,
                    material=skybox_material,
                    visgroup_id=_SKYBOX_3D_GROUP.id,
                    fog_enabled=profile.fog_enabled,
                    fog_color=effective_fog_color,
                    fog_start_hu=effective_fog_start,
                    fog_end_hu=effective_fog_end,
                    ring_settings=sky_ring_settings,
                    openings=vista_openings,
                    include_props=eff_populate and float(profile.prop_density) > 0.0 and lprofile.ecology != "arid_mesa",
                    include_horizon_fade=eff_populate and float(profile.prop_density) > 0.0,
                    include_cloud_abyss_props=eff_populate,
                    catalog=catalog,
                    water_level_hu=terrain_result.water_level_hu,
                    open_water_edges=terrain_result.open_water_edges,
                    water_material=skybox_water_material if terrain_result.water_level_hu is not None else None,
                    fog_color2=effective_fog_color2,
                    fog_blend=effective_fog_blend,
                    fog_dir=effective_fog_dir,
                    fog_max_density=effective_fog_max_density,
                    sun_yaw_degrees=effective_sun_yaw,
                    skyname=profile.skyname,
                    border_alpha_field=surface.alpha_mask,
                    z_offset_hu=z_offset,
                )
            except SourceExportError as error:
                if error.code == "z_offset_out_of_bounds":
                    raise
                return _failure(error.code, error.message)
            skybox_solids = skybox_3d.solids
            skybox_disp_count = skybox_3d.displacement_count
            synced_sky_camera = (
                synchronize_sky_camera_fog(skybox_3d.sky_camera, fog_controller_entity)
                if fog_controller_entity is not None
                else skybox_3d.sky_camera
            )
            entities.append(synced_sky_camera)
            if skybox_3d.fade_overlays:
                entities.extend(skybox_3d.fade_overlays)
            if skybox_3d.cloud_sea_entities:
                from .cloud_abyss_fog import build_cloud_abyss_world_sea_entities

                entities.extend(skybox_3d.cloud_sea_entities)
                entities.extend(
                    build_cloud_abyss_world_sea_entities(
                        field,
                        z_offset_hu=z_offset,
                        outer_half_extent_world_hu=skybox_3d.cloud_sea_half_extent_hu,
                        fog_color=effective_fog_color,
                        ids=ids,
                        visgroup_id=_ENVIRONMENT_GROUP.id,
                    )
                )
            if skybox_3d.prop_entities:
                remaining_static_budget = max(0, MAX_EXPORT_STATIC_PROPS - prop_count)
                skybox_props = skybox_3d.prop_entities[:remaining_static_budget]
                entities.extend(skybox_props)
                prop_count += len(skybox_props)
        if vis_opt_plan is not None and (
            vis_opt_plan.blockers or vis_opt_plan.hint_brushes or vis_opt_plan.visclusters
        ):
            vis_opt_res = materialize_vis_optimization(
                vis_opt_plan,
                ids=ids,
                visgroup_id=_VIS_OPT_GROUP.id,
                viscluster_entity_ids=viscluster_entity_ids,
            )
            vis_blocker_solids = vis_opt_res.blocker_solids + vis_opt_res.hint_solids
            if vis_opt_res.viscluster_entities:
                # Insert before sky_camera so entity IDs stay in ascending order.
                insert_idx = len(entities)
                for idx, ent in enumerate(entities):
                    if ent.classname == "sky_camera":
                        insert_idx = idx
                        break
                entities[insert_idx:insert_idx] = list(vis_opt_res.viscluster_entities)
        vista_clips = build_vista_clip_brushes(
            field, vista_openings, ids=ids, visgroup_id=_HULL_GROUP.id, z_offset_hu=z_offset
        )
        block_zone_clips = build_procedural_block_zone_brushes(
            field,
            project_state.terrain_settings.walkability_brush_strokes,
            ids=ids,
            visgroup_id=_BLOCK_ZONES_GROUP.id,
            water_level_hu=terrain_result.water_level_hu,
            z_offset_hu=z_offset,
        )
        map_zone_clips, map_zone_entities = build_procedural_map_zone_outputs(
            field,
            project_state.map_zones,
            ids=ids,
            visgroup_id=_BLOCK_ZONES_GROUP.id,
            z_offset_hu=z_offset,
        )
        block_zone_clips = block_zone_clips + map_zone_clips + mprefab_zone_clips
        if map_zone_entities:
            entities.extend(map_zone_entities)
        hull = build_world_hull(
            field, project_state.border_style, first_id=ids.allocate(), visgroup_id=_HULL_GROUP.id,
            tiles_x=budget.tiles_x, tiles_y=budget.tiles_y,
            seamless_skybox_rim=profile.enable_3d_skybox,
            border_material_override=slots.border_material if slots is not None else None,
            open_water_edges=terrain_result.open_water_edges,
            z_offset_hu=z_offset,
        )
        world = replace(
            world,
            solids=(
                terrain_solids
                + water_solids
                + skybox_solids
                + vis_blocker_solids
                + mprefab_vis_solids
                + convex_brush_world_solids
                + vista_clips
                + block_zone_clips
                + water_clip_solids
                + hull
            ),
        )
        entities = sanitize_entities_against_nodraw_vis_solids(
            entities,
            vis_blocker_solids + mprefab_vis_solids,
            shifted_field=shifted_field,
        )
        entities = [replace(entity, visgroup_id=_entity_visgroup(entity)) for entity in entities]
        used_groups = {
            _TERRAIN_GROUP.id,
            _HULL_GROUP.id,
            *(
                solid.visgroup_id
                for solid in (
                    water_solids
                    + skybox_solids
                    + vis_blocker_solids
                    + mprefab_vis_solids
                    + convex_brush_world_solids
                    + block_zone_clips
                )
                if solid.visgroup_id is not None
            ),
            *(entity.visgroup_id for entity in entities if entity.visgroup_id is not None),
        }
        visgroups = tuple(group for group in _STARTER_VISGROUPS if group.id in used_groups)
    else:
        block_zone_clips = build_procedural_block_zone_brushes(
            field,
            project_state.terrain_settings.walkability_brush_strokes,
            ids=ids,
            visgroup_id=None,
            water_level_hu=terrain_result.water_level_hu,
            z_offset_hu=z_offset,
        )
        map_zone_clips, map_zone_entities = build_procedural_map_zone_outputs(
            field,
            project_state.map_zones,
            ids=ids,
            visgroup_id=None,
            z_offset_hu=z_offset,
        )
        block_zone_clips = block_zone_clips + map_zone_clips + mprefab_zone_clips
        if map_zone_entities:
            entities.extend(map_zone_entities)
        extra_solids = water_solids + mprefab_vis_solids + convex_brush_world_solids + block_zone_clips
        if extra_solids:
            world = replace(world, solids=world.solids + extra_solids)
        if mprefab_vis_solids:
            entities = sanitize_entities_against_nodraw_vis_solids(
                entities, mprefab_vis_solids, shifted_field=shifted_field
            )
    if procedural_added_overlay_ids:
        from .overlay_vmf import rebind_procedural_info_overlay_sides

        entities = list(
            rebind_procedural_info_overlay_sides(
                world.solids,
                entities,
                target_entity_ids=frozenset(procedural_added_overlay_ids),
            )
        )
    document = VMFDocument(versioninfo=VersionInfo(), world=world, entities=tuple(entities), visgroups=visgroups)
    warnings = [
        "Starter candidate contains only the fixed BE/NF runtime foundation; capture, vehicles, nav, VVIS, VRAD, and game launch are deferred.",
        "Placement clearances and flatness are conservative Source-layer hypotheses, not verified Empires engine limits.",
    ]
    limit_estimate = estimate_generated_usage(
        displacement_count=budget.displacement_count + skybox_disp_count,
        vertices_per_displacement=budget.vertices_per_displacement,
        power=budget.power,
        entity_count=len(entities) - prop_count,  # prop_static goes into the static-prop lump, not the entity lump
    )
    warnings.extend(limit_estimate.warnings())
    warnings.extend(factory_warnings)
    cv_warning = commander_asymmetry_warning(project_state)
    if cv_warning is not None:
        warnings.append(cv_warning)
    for origin_issue in validate_origin_clearance(replace(project_state, export_z_offset_hu=z_offset)):
        warnings.append(f"{origin_issue.code}: {origin_issue.message}")
    if max(float(project_state.map_width_hu), float(project_state.map_height_hu)) > 32640.0:
        warnings.append(
            "Map dimension exceeds 32640 HU: Source VBSP's HashVec rejects brush/displacement vertices at ±16384 HU. "
            "Use <= 32640 HU (recommended 32000 or 32512 HU) for reliable VBSP compiles."
        )
    omitted = len(project_state.resources) - len(extra_resources)
    if omitted > 0:
        warnings.append(
            f"{omitted} additional layout resource(s) were omitted because this profile assigns only one verified resource per faction."
        )
    return EmpiresStarterBuildResult(
        success=True,
        document=document,
        warnings=tuple(warnings),
        placements=placements,
        resource_links=links,
        extra_resources=extra_resources,
        entity_inventory=_inventory(document.entities),
        map_size_budget=budget,
        vis_optimization_plan=vis_opt_plan,
        z_offset_hu=z_offset,
        cubemap_plan=cubemap_bundle.plan if cubemap_bundle is not None else None,
        cubemap_fallback=cubemap_bundle.fallback if cubemap_bundle is not None else None,
    )


def build_styled_terrain_vmf_document(
    project_state: ProjectState,
    terrain_result: TerrainResult,
    profile: EmpiresStarterProfile | None = None,
    *,
    alpha_mask: HeightField | None = None,
    catalog: MaterialCatalog | None = None,
) -> VMFDocument:
    """Build a terrain-only VMF carrying full biome materials, slope/path/seabed blends, and texture paint."""

    ensure_valid(project_state)
    active = DEFAULT_EMPIRES_STARTER_PROFILE if profile is None else profile
    field = terrain_result.heightfield
    z_offset = _resolve_export_z_offset(project_state, active)
    budget_profile = MapSizeBudgetProfile(
        name="styled_terrain",
        tile_target_width_hu=active.terrain_tile_target_width_hu,
        power=active.terrain_power,
        minimum_tiles_x=active.terrain_tiles_x,
        minimum_tiles_y=active.terrain_tiles_y,
    )
    if active.align_to_core_grid:
        budget = calculate_aligned_map_size_budget(
            project_state,
            budget_profile,
            (field.grid_width, field.grid_height),
            active.terrain_power_candidates or (active.terrain_power,),
        )
    else:
        budget = calculate_map_size_budget(project_state, budget_profile)
    surface = starter_surface(project_state, field, active, alpha_mask=alpha_mask, catalog=catalog)
    return build_vmf_document(
        project_state,
        terrain_result,
        SourceExportSettings(
            power=budget.power,
            tiles_x=budget.tiles_x,
            tiles_y=budget.tiles_y,
            base_brush_depth_hu=float(active.base_brush_depth_hu),
            material=surface.material,
            path_material=surface.path_material,
            path_max_slope_degrees=32.0 if surface.path_material is not None else None,
            seabed_material=surface.seabed_material,
            seabed_max_z_hu=(
                surface.seabed_max_z_hu
                if surface.seabed_max_z_hu is not None
                else ((terrain_result.water_level_hu + 28.0) if terrain_result.water_level_hu is not None else None)
            ),
            seabed_min_z_hu=surface.seabed_min_z_hu,
            seabed_use_median=surface.seabed_min_z_hu is not None,
            compensate_slope_texture=True,
            z_offset_hu=z_offset,
            enable_vis_blockers=bool(getattr(project_state, "enable_terrain_vis_blockers", True)),
            vis_optimization_settings=active.vis_optimization_settings,
        ),
        alpha_mask=surface.alpha_mask,
        path_mask=surface.path_mask,
        path_alpha_mask=surface.path_alpha_mask,
    )


def export_empires_starter_text(
    project_state: ProjectState,
    terrain_result: TerrainResult,
    profile: EmpiresStarterProfile = DEFAULT_EMPIRES_STARTER_PROFILE,
    *,
    alpha_mask: HeightField | None = None,
) -> str:
    """Return canonical text for a successful starter candidate."""

    return VMFWriter().to_text(
        build_empires_starter_document(project_state, terrain_result, profile, alpha_mask=alpha_mask).require_document()
    )


def write_empires_starter_file(
    project_state: ProjectState,
    terrain_result: TerrainResult,
    path: str | Path,
    profile: EmpiresStarterProfile = DEFAULT_EMPIRES_STARTER_PROFILE,
    *,
    overwrite: bool = False,
    alpha_mask: HeightField | None = None,
) -> Path:
    """Write a successful starter candidate through the existing atomic writer."""

    result = build_empires_starter_document(project_state, terrain_result, profile, alpha_mask=alpha_mask)
    document = result.require_document()
    return write_vmf_file(document, path, overwrite=overwrite)


__all__ = [
    "DEFAULT_EMPIRES_STARTER_PROFILE",
    "EmpiresStarterBuildResult",
    "EmpiresStarterProfile",
    "ResolvedStarterBuilding",
    "STARTER_BUILDING_FOOTPRINT_RADII_HU",
    "STARTER_BUILDING_PREVIEW_MODELS",
    "StarterDiagnostic",
    "StarterExtraResource",
    "StarterPlacement",
    "StarterResourceLink",
    "build_empires_starter_document",
    "build_styled_terrain_vmf_document",
    "export_empires_starter_text",
    "resolve_starter_buildings",
    "write_empires_starter_file",
]
