"""The explicit, GUI-independent V2 project state."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from .brush_entities import BrushEntityRecord
from .convex_brush import ConvexBrush
from .layout import (
    AllowedSpawnModels,
    Base,
    BuildPlot,
    GeneratedPropOverride,
    Junction,
    ManualProp,
    PropCategoryModels,
    Resource,
    Route,
    StarterBuildingOverride,
    SymmetryMode,
)
from .map_zones import MapZone
from .mprefab import MprefabDefinition, MprefabInstance
from .prop_zones import FoliageEraseStroke, PropZone
from .skybox_settings import SkyboxSettings
from .structures import StructurePrefab
from .terrain_settings import TerrainAnalysisSettings, TerrainSettings
from .texture_settings import TextureSettings

if TYPE_CHECKING:
    from .scene.overlay_types import AddedEntity
    from .terrain.results import TerrainResult


CURRENT_SCHEMA_VERSION = 3
LEGACY_SCHEMA_VERSION = 1
TOPOLOGY_SCHEMA_VERSION = 2
CURRENT_PROP_CATALOG_VERSION = 1

# Default positive Z shift applied on Source VMF export so playable roads never
# intersect world origin (0, 0, 0) where Empires spawns stray ammo boxes.
DEFAULT_EXPORT_Z_OFFSET_HU: float = 1024.0
# Safe VBSP HashVec world coordinate envelope (±16352 HU on 32-HU grid).
EXPORT_Z_OFFSET_RANGE_HU: tuple[float, float] = (-16352.0, 16352.0)
MAX_MAP_CONFIG_CHARS: int = 65536


class BorderStyle(Enum):
    """Surface treatment for the map perimeter."""

    ROCK_EDGE = "rock_edge"
    FORTIFIED_WALL = "fortified_wall"


def _default_terrain_analysis_settings() -> TerrainAnalysisSettings:
    """Use a visible geometric profile for newly created V2 projects."""

    return TerrainAnalysisSettings(max_slope_degrees=45.0)


@dataclass(frozen=True)
class ProjectState:
    """All Phase-1 editable data needed to reproduce a V2 project.

    Coordinates are World-Space X/Y values in HU.  The model does not infer
    GUI coordinates, engine bounds, or hidden layout objects.
    """

    map_name: str = ""
    map_width_hu: float = 0.0
    map_height_hu: float = 0.0
    seed: int = 0
    be_base: Base | None = None
    nf_base: Base | None = None
    resources: tuple[Resource, ...] = field(default_factory=tuple)
    routes: tuple[Route, ...] = field(default_factory=tuple)
    terrain_settings: TerrainSettings = field(default_factory=TerrainSettings)
    schema_version: int = CURRENT_SCHEMA_VERSION
    junctions: tuple[Junction, ...] = field(default_factory=tuple)
    terrain_result: "TerrainResult | None" = None
    terrain_analysis_settings: TerrainAnalysisSettings = field(default_factory=_default_terrain_analysis_settings)
    minimap_width_px: int = 512
    minimap_height_px: int = 512
    build_plots: tuple[BuildPlot, ...] = field(default_factory=tuple)
    # D-147: user-placed individual props (moveable, rotatable, ground-snapped, exported 1:1).
    manual_props: tuple[ManualProp, ...] = field(default_factory=tuple)
    border_style: BorderStyle = BorderStyle.ROCK_EDGE
    # D-141: optional custom 2D skybox (panorama + measured atmosphere); None = profile default sky.
    skybox: SkyboxSettings | None = None
    # Non-destructive texture slot overrides, presets & paint layer; None = profile defaults.
    textures: TextureSettings | None = None
    generated_prop_overrides: tuple[GeneratedPropOverride, ...] = field(default_factory=tuple)
    # Persistent per-starter-building & Command Vehicle overrides (outside generation_inputs so edits survive terrain regen).
    starter_building_overrides: tuple[StarterBuildingOverride, ...] = field(default_factory=tuple)
    # V2 polygon foliage/rock/exclusion zones and non-destructive foliage erase strokes (outside generation_inputs).
    prop_zones: tuple[PropZone, ...] = field(default_factory=tuple)
    foliage_erase_strokes: tuple[FoliageEraseStroke, ...] = field(default_factory=tuple)
    # Unified Empires & Bot gameplay/clip/nav polygon/box zones (outside generation_inputs so edits never rebuild terrain).
    map_zones: tuple[MapZone, ...] = field(default_factory=tuple)
    # Serializable, symmetry-capable architectural prefabs (bridges, bunkers, retaining walls; outside generation_inputs).
    structures: tuple[StructurePrefab, ...] = field(default_factory=tuple)
    # Imported Blender/mapire-asset-forge .mprefab bundle definitions & placed instances (outside generation_inputs).
    mprefab_definitions: tuple[MprefabDefinition, ...] = field(default_factory=tuple)
    mprefab_instances: tuple[MprefabInstance, ...] = field(default_factory=tuple)
    # Mathematically watertight 3D convex brushes & multi-solid FGD brush entities (outside generation_inputs).
    convex_brushes: tuple[ConvexBrush, ...] = field(default_factory=tuple)
    brush_entities: tuple[BrushEntityRecord, ...] = field(default_factory=tuple)
    # Canonical Source point entities (path_track, move_rope, keyframe_rope, info_overlay, prop_dynamic_override; outside generation_inputs).
    added_entities: tuple["AddedEntity", ...] = field(default_factory=tuple)
    # What each team starts a match with (``emp_info_params``: reinforcements and resources); equal for both teams.
    starting_tickets: int = 400
    starting_resources: int = 1000
    # Optional Source displacement export geometry settings (outside generation_inputs).
    export_disp_power: int | None = None  # None = Auto (2/3), or explicit 2 / 3
    export_tile_width_hu: float = 2000.0
    export_brush_depth_hu: float = 16.0
    export_z_offset_hu: float = DEFAULT_EXPORT_Z_OFFSET_HU
    enable_terrain_vis_blockers: bool = True
    # Optional custom Empires map config written to ``cfg/maps/<mapname>.cfg`` (outside generation_inputs).
    map_config_text: str = ""
    # Automatic ``env_cubemap`` placement + offline procedural fallback cubemap (outside generation_inputs).
    auto_cubemaps_enabled: bool = True
    # Optional 3D skybox horizon ring settings (outside generation_inputs).
    skybox_3d_enabled: bool = True
    skybox_3d_ridge_scale: float = 1.0
    skybox_3d_inner_power: int = 3  # 2 or 3 (Power 4 globally disables VBSP LUMP_PHYSDISP compression)
    # Persisted active editor symmetry mode (outside generation_inputs so toggling never invalidates terrain).
    symmetry_mode: SymmetryMode = SymmetryMode.OFF
    # Project default height variation (HU) applied to newly created routes/junctions (outside generation_inputs).
    default_height_variation_hu: float = 0.0
    # Optional per-category automatic prop model overrides (outside generation_inputs).
    prop_category_models: PropCategoryModels = field(default_factory=PropCategoryModels)
    # Per-map generator spawn allow-list per prop kind (outside generation_inputs; None = default, () = 0 props).
    allowed_spawn_models: AllowedSpawnModels = field(default_factory=AllowedSpawnModels)
    # Immutable catalog slot-table version locking legacy variant -> model resolution across app updates.
    prop_catalog_version: int = CURRENT_PROP_CATALOG_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.resources, (list, tuple)):
            object.__setattr__(self, "resources", tuple(self.resources))
        if isinstance(self.routes, (list, tuple)):
            object.__setattr__(self, "routes", tuple(self.routes))
        if isinstance(self.junctions, (list, tuple)):
            object.__setattr__(self, "junctions", tuple(self.junctions))
        if isinstance(self.build_plots, (list, tuple)):
            object.__setattr__(self, "build_plots", tuple(self.build_plots))
        if isinstance(self.manual_props, (list, tuple)):
            object.__setattr__(self, "manual_props", tuple(self.manual_props))
        if isinstance(self.generated_prop_overrides, (list, tuple)):
            object.__setattr__(self, "generated_prop_overrides", tuple(self.generated_prop_overrides))
        if isinstance(self.starter_building_overrides, (list, tuple)):
            object.__setattr__(self, "starter_building_overrides", tuple(self.starter_building_overrides))
        if isinstance(self.prop_zones, (list, tuple)):
            object.__setattr__(self, "prop_zones", tuple(self.prop_zones))
        if isinstance(self.foliage_erase_strokes, (list, tuple)):
            object.__setattr__(self, "foliage_erase_strokes", tuple(self.foliage_erase_strokes))
        if isinstance(self.map_zones, (list, tuple)):
            object.__setattr__(self, "map_zones", tuple(self.map_zones))
        if isinstance(self.structures, (list, tuple)):
            object.__setattr__(self, "structures", tuple(self.structures))
        if isinstance(self.mprefab_definitions, (list, tuple)):
            object.__setattr__(self, "mprefab_definitions", tuple(self.mprefab_definitions))
        if isinstance(self.mprefab_instances, (list, tuple)):
            object.__setattr__(self, "mprefab_instances", tuple(self.mprefab_instances))
        if isinstance(self.convex_brushes, (list, tuple)):
            object.__setattr__(self, "convex_brushes", tuple(self.convex_brushes))
        if isinstance(self.brush_entities, (list, tuple)):
            object.__setattr__(self, "brush_entities", tuple(self.brush_entities))
        if isinstance(self.added_entities, (list, tuple)):
            norm_added = (
                tuple(sorted(self.added_entities, key=lambda e: e.entity_id))
                if len(self.added_entities) > 1
                else tuple(self.added_entities)
            )
            object.__setattr__(self, "added_entities", norm_added)

    @property
    def terrain(self) -> "TerrainResult | None":
        """Compatibility alias for the retained generated terrain snapshot."""

        return self.terrain_result

    @property
    def bases(self) -> tuple[Base, ...]:
        """Return configured bases in deterministic faction order."""

        return tuple(base for base in (self.be_base, self.nf_base) if base is not None)


def generation_inputs(state: ProjectState) -> tuple[object, ...]:
    """Return exactly the state fields consumed by the terrain generator.

    This is the single, GUI-independent definition of terrain freshness used
    by the command layer and the UI controller alike.  Analysis thresholds,
    minimap dimensions, and the map name consume the retained result instead
    of changing it, so edits there must not invalidate committed terrain.
    The raster resolution is a per-generation caller argument, not stored
    state, and is therefore not part of this tuple.
    """

    return (
        state.map_width_hu,
        state.map_height_hu,
        state.seed,
        state.be_base,
        state.nf_base,
        state.resources,
        state.routes,
        state.terrain_settings,
        state.junctions,
        state.build_plots,
    )
