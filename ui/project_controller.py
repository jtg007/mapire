"""Application/controller layer for the V2 design and terrain workflow.

This module deliberately contains no Qt code.  It owns the current core
snapshot, the one shared core history, the project path, dirty tracking, and
the current typed analysis result.  Qt widgets call these methods and then
redraw from ``state``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterable, Sequence

from core import (
    AddBuildPlot,
    AddFoliageEraseStrokes,
    AddJunction,
    AddManualProp,
    AddManualProps,
    AddPropZones,
    AddStructures,
    AddRouteWithConnections,
    AddSymmetricRouteWithConnections,
    AddResource,
    AddRoute,
    AddSculptStrokes,
    AddTexturePaintStrokes,
    AddWalkabilityBrushStrokes,
    ApplyHeightVariationToAll,
    Base,
    BuildPlot,
    ClearFoliageEraseStrokes,
    ClearPropZones,
    ClearStructures,
    ClearSculptStrokes,
    ClearTexturePaintStrokes,
    ClearWalkabilityEdits,
    Command,
    CompoundCommand,
    CoreError,
    Faction,
    FixSymmetry,
    FoliageEraseStroke,
    History,
    Junction,
    LayoutAnalysisResult,
    ManualProp,
    MoveBuildPlot,
    MoveJunction,
    MoveManualProp,
    MoveResource,
    MoveRoute,
    MoveStructure,
    Point2D,
    ProjectState,
    PropCategoryModels,
    PropMixEntry,
    PropZone,
    PropZoneKind,
    RemoveBuildPlot,
    RemoveJunction,
    RemoveManualProp,
    RemovePropZone,
    RemoveResource,
    RemoveRoute,
    RemoveStructure,
    ReplaceBuildPlots,
    ReplaceLayout,
    ResizeBuildPlot,
    Resource,
    RouteAttachment,
    Route,
    RouteEndpoint,
    RouteType,
    ReplaceWalkabilityOverridesCommand,
    SculptStroke,
    SetWalkabilityModeCommand,
    SetSkybox,
    SetTextures,
    TexturePaintStroke,
    TextureSettings,
    StructureKind,
    StructurePrefab,
    STRUCTURE_KEEP_CLEAR_MARGIN_HU,
    UpdateManualProp,
    UpdateStructure,
    create_structure,
    find_symmetric_structures,
    mirror_structures,
    point_inside_structure_footprint,
    structure_symmetric_transforms,
    structure_symmetric_yaw,
    WalkabilityBrushStroke,
    WalkabilityMode,
    apply_prop_zones_and_erases,
    generation_inputs,
    ReplaceTerrainWorkflow,
    SetBase,
    UpdateBase,
    SetAutoCubemaps,
    SetDefaultHeightVariation,
    SetMapConfig,
    SetMapDimensions,
    SetExportGeometrySettings,
    SetExportZOffset,
    SetPropCategoryModels,
    SetSkybox3DSettings,
    SetTerrainVisBlockers,
    SetMinimapSettings,
    SetSeed,
    SetSymmetryMode,
    SetTerrainAnalysisSettings,
    SetTerrainSettings,
    SetGeneratedPropOverride,
    SymmetryFixOptions,
    SymmetryFixResult,
    SymmetryMeasurement,
    SymmetryMode,
    TerrainAnalysisResult,
    fix_symmetry as _fix_symmetry_core,
    measure_symmetry as _measure_symmetry_core,
    resolve_symmetry_mode,
    TerrainAnalysisSettings,
    TerrainSettings,
    TerrainStyle,
    TerrainVariation,
    UpdateBuildPlot,
    UpdateJunction,
    UpdatePropZone,
    UpdateResource,
    UpdateRoute,
    WallShape,
    analyze_layout,
    analyze_terrain,
    ensure_valid,
    load_project,
    propose_build_plots,
    save_project,
    MinimapResult,
    MinimapSettings,
    render_minimap,
)
from core.analysis.sightlines import SightlineResult, analyze_sightlines
from core.props import PropPlacement, PropSettings, manual_prop_placements, propose_props
from source.skybox_assets import gui_starter_profile

from .tools import Selection, SelectionKind
from .walkability_view import zone_override_after_click


StateListener = Callable[[ProjectState, LayoutAnalysisResult], None]


@dataclass(frozen=True)
class MirrorSelectionResult:
    """Summary returned by :meth:`ProjectController.mirror_selections`."""

    mode: SymmetryMode
    created: int = 0
    synced: int = 0

    @property
    def changed(self) -> bool:
        return (self.created + self.synced) > 0


def _manual_to_placement(prop: ManualProp) -> PropPlacement:
    return PropPlacement(
        kind_id=prop.kind_id,
        variant=int(prop.variant),
        x=float(prop.x),
        y=float(prop.y),
        yaw_degrees=float(prop.yaw_degrees) % 360.0,
        zone="manual",
        z_offset_hu=float(prop.z_offset_hu),
        placement_id=prop.prop_id,
        model_path=prop.model_path,
    )


def _merge_prop_placements(
    base_placements: tuple[PropPlacement, ...],
    state: ProjectState,
) -> tuple[PropPlacement, ...]:
    field = state.terrain_result.heightfield if state.terrain_result is not None else None
    zoned = apply_prop_zones_and_erases(state, field, base_placements)
    if state.structures and zoned:
        zoned = tuple(
            placement
            for placement in zoned
            if not any(
                point_inside_structure_footprint(
                    structure, placement.x, placement.y, margin_hu=STRUCTURE_KEEP_CLEAR_MARGIN_HU
                )
                for structure in state.structures
            )
        )
    overrides = {item.source_id: item.replacement for item in state.generated_prop_overrides}
    promoted = tuple(_manual_to_placement(prop) for prop in overrides.values() if prop is not None)
    return (
        tuple(placement for placement in zoned if placement.placement_id not in overrides)
        + promoted
        + manual_prop_placements(state)
    )


@dataclass(frozen=True)
class _TerrainAwareCommand:
    """Keep input edits and invalidation of stale terrain in one history step.

    Freshness itself is enforced centrally by the core command layer
    (``core.commands`` clears retained terrain whenever generation inputs
    change).  This wrapper only preserves the controller's draft policy on
    top: an idempotent edit that leaves all generation inputs unchanged must
    not destroy the retained result, even if a legacy command clears it
    unconditionally.  The input tuple is the single core definition.
    """

    command: Command

    @staticmethod
    def _generation_inputs(state: ProjectState) -> tuple[object, ...]:
        return generation_inputs(state)

    def apply(self, state: ProjectState) -> ProjectState:
        candidate = self.command.apply(state)
        if self._generation_inputs(candidate) != self._generation_inputs(state):
            candidate = replace(candidate, terrain_result=None)
        else:
            candidate = replace(candidate, terrain_result=state.terrain_result)
        return ensure_valid(candidate)


DEFAULT_NEW_TERRAIN_SETTINGS = TerrainSettings(
    style=TerrainStyle.CANYON,
    terrain_height_hu=1536.0,
    wall_shape=WallShape.CLIFF,
    variation=TerrainVariation.SMOOTH,
    resource_barracks_pad_radius_hu=896.0,
    route_ramp_max_slope_deg=18.0,
    floor_relief_hu=512.0,
    floor_relief_wavelength_hu=4096.0,
    wall_roughness_hu=600.0,
    wall_erosion_hu=220.0,
    wall_terrace_hu=320.0,
    slope_irregularity_hu=500.0,
    smoothing_sigma_hu=150.0,
    junction_basin_radius_hu=1800.0,
    floor_hills_hu=220.0,
    edge_ridge_hu=900.0,
    cover_density=2.0,
    route_track_width_hu=384.0,
    ground_patch_strength=0.2,
)


def new_project_state(
    *,
    map_name: str = "untitled",
    map_width_hu: float = 22528.0,
    map_height_hu: float = 16384.0,
    seed: int = 0,
    terrain_settings: TerrainSettings | None = None,
) -> ProjectState:
    """Create the valid empty state used by the New Project action.

    Defaults to a playable Medium map (22k x 16k) with the Canyon landscape
    matching the verified example map.  The dimensions are an editor template,
    not an Empires engine limit.
    """

    return ensure_valid(
        ProjectState(
            map_name=map_name,
            map_width_hu=map_width_hu,
            map_height_hu=map_height_hu,
            seed=seed,
            terrain_settings=DEFAULT_NEW_TERRAIN_SETTINGS if terrain_settings is None else terrain_settings,
        )
    )


class ProjectController:
    """Coordinate core commands, persistence, history, and analysis."""

    def __init__(self, initial_state: ProjectState):
        self._history = History(ensure_valid(initial_state))
        self._draft_state: ProjectState | None = None
        # Draft edits have their own history until a matching terrain is committed.
        self._draft_history: list[ProjectState | None] = []
        self._draft_redo: list[ProjectState] = []
        self._draft_redo_base: ProjectState | None = None
        self._saved_state = self._history.state
        self._project_path: Path | None = None
        self._document_revision: int = 0
        self._analysis = analyze_layout(self._history.state)
        self._terrain_analysis: TerrainAnalysisResult | None = None
        self._terrain_analysis_error: str | None = None
        self._terrain_analysis_key: tuple | None = None
        self._terrain_analysis_terrain = None
        self._minimap_result: MinimapResult | None = None
        self._minimap_error: str | None = None
        self._minimap_key: tuple | None = None
        self._minimap_terrain = None
        self._sightlines: SightlineResult | None = None
        self._sightlines_error: str | None = None
        self._sightlines_key: tuple | None = None
        self._sightlines_terrain = None
        self._base_props_cache: tuple[object, tuple[object, ...], tuple[PropPlacement, ...]] | None = None
        self._prop_placements_cache: tuple[ProjectState, tuple[PropPlacement, ...]] | None = None
        self._props_for_edit_cache: tuple[ProjectState, tuple[ManualProp, ...]] | None = None
        self._terrain_views_pending: bool = False
        self._refresh_terrain_views()
        self._listeners: list[StateListener] = []

    @property
    def state(self) -> ProjectState:
        return self._history.state

    @staticmethod
    def _generation_inputs(state: ProjectState) -> tuple[object, ...]:
        return _TerrainAwareCommand._generation_inputs(state)

    @staticmethod
    def _with_generation_inputs(base: ProjectState, source: ProjectState) -> ProjectState:
        """Overlay draftable generation fields while retaining current views."""

        candidate = replace(
            base,
            map_width_hu=source.map_width_hu,
            map_height_hu=source.map_height_hu,
            seed=source.seed,
            be_base=source.be_base,
            nf_base=source.nf_base,
            resources=source.resources,
            routes=source.routes,
            terrain_settings=source.terrain_settings,
            junctions=source.junctions,
            build_plots=source.build_plots,
            terrain_result=None,
        )
        return ensure_valid(candidate)

    @property
    def draft_state(self) -> ProjectState:
        """Current generation draft, or the committed state when no draft exists."""

        if self._draft_state is None:
            return self.state
        # Cached: the map editor reads the draft many times per paint (D-142 fix).
        key = (self.state, self._draft_state)
        cached = getattr(self, "_draft_cache", None)
        if cached is None or cached[0][0] is not key[0] or cached[0][1] is not key[1]:
            cached = (key, self._with_generation_inputs(self.state, self._draft_state))
            self._draft_cache = cached
        return cached[1]

    @property
    def generation_state(self) -> ProjectState:
        """Validated immutable snapshot that a generation worker must consume."""

        return self._with_generation_inputs(self.state, self.draft_state)

    @property
    def terrain_generation_pending(self) -> bool:
        """Whether visible generation controls describe terrain not yet committed."""

        return (
            self.state.terrain_result is not None
            and self._draft_state is not None
            and self._generation_inputs(self.draft_state) != self._generation_inputs(self.state)
        )

    @property
    def analysis(self) -> LayoutAnalysisResult:
        """Layout measurements of what the user edits: the draft while one exists (D-142 fix)."""

        if self._draft_state is None:
            return self._analysis
        draft = self.draft_state
        cached = getattr(self, "_draft_analysis", None)
        if cached is None or cached[0] is not draft:
            cached = (draft, analyze_layout(draft))
            self._draft_analysis = cached
        return cached[1]

    @property
    def project_path(self) -> Path | None:
        return self._project_path

    @property
    def document_revision(self) -> int:
        """Monotonic counter bumped whenever a project is opened or replaced via New Project."""

        return self._document_revision

    @property
    def document_state(self) -> ProjectState:
        """What the user sees and Save writes: the pending draft (without stale terrain) or the committed state."""

        return self.draft_state if self.terrain_generation_pending else self.state

    @property
    def dirty(self) -> bool:
        return self.document_state != self._saved_state

    @property
    def can_undo(self) -> bool:
        return self.terrain_generation_pending or self._history.can_undo

    @property
    def can_redo(self) -> bool:
        return self._can_redo_draft or (not self.terrain_generation_pending and self._history.can_redo)

    @property
    def _can_redo_draft(self) -> bool:
        return bool(self._draft_redo) and self._draft_redo_base is self.state

    @property
    def terrain_result(self):
        return self.state.terrain_result

    @property
    def terrain_analysis(self) -> TerrainAnalysisResult | None:
        return self._terrain_analysis

    @property
    def terrain_analysis_error(self) -> str | None:
        return self._terrain_analysis_error

    @property
    def minimap_result(self) -> MinimapResult | None:
        return self._minimap_result

    @property
    def sightlines(self) -> SightlineResult | None:
        """Line-of-sight measurements of the committed terrain (D-128)."""

        return self._sightlines

    @property
    def sightlines_error(self) -> str | None:
        return self._sightlines_error

    @property
    def minimap_error(self) -> str | None:
        return self._minimap_error

    @property
    def terrain_views_pending(self) -> bool:
        """Whether Stage A committed terrain and Stage B derived views are still computing."""

        return self._terrain_views_pending and self.state.terrain_result is not None

    def clear_terrain_views_pending(self) -> None:
        """Clear the Stage-B pending flag (for example when Stage B is cancelled or fails)."""

        self._terrain_views_pending = False

    def subscribe(self, listener: StateListener) -> None:
        if listener not in self._listeners:
            self._listeners.append(listener)

    def unsubscribe(self, listener: StateListener) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def _notify(self) -> None:
        for listener in tuple(self._listeners):
            listener(self.state, self.analysis)

    def _terrain_analysis_inputs(self) -> tuple:
        state = self.state
        return (
            state.map_width_hu,
            state.map_height_hu,
            state.terrain_analysis_settings,
            state.be_base,
            state.nf_base,
            state.resources,
            state.routes,
        )

    def _minimap_inputs(self) -> tuple:
        state = self.state
        return (
            state.map_width_hu,
            state.map_height_hu,
            state.minimap_width_px,
            state.minimap_height_px,
            state.be_base,
            state.nf_base,
            state.resources,
            state.junctions,
            state.routes,
        )

    @staticmethod
    def _base_prop_inputs(state: ProjectState) -> tuple[object, ...]:
        profile = gui_starter_profile(state)
        return (
            state.map_width_hu,
            state.map_height_hu,
            state.seed,
            state.terrain_settings,
            float(profile.prop_density),
            int(profile.prop_seed_offset),
            state.be_base,
            state.nf_base,
            state.resources,
            state.routes,
            state.build_plots,
            state.junctions,
        )

    def _clear_terrain_views(self) -> None:
        self._terrain_analysis = None
        self._terrain_analysis_error = None
        self._terrain_analysis_key = None
        self._terrain_analysis_terrain = None
        self._minimap_result = None
        self._minimap_error = None
        self._minimap_key = None
        self._minimap_terrain = None
        self._sightlines = None
        self._sightlines_error = None
        self._sightlines_key = None
        self._sightlines_terrain = None
        self._base_props_cache = None
        self._prop_placements_cache = None
        self._props_for_edit_cache = None

    def _refresh_terrain_views(
        self,
        *,
        terrain_analysis: TerrainAnalysisResult | None = None,
        minimap_result: MinimapResult | None = None,
        analysis_error: str | None = None,
        minimap_error: str | None = None,
        sightlines: SightlineResult | None = None,
        force: bool = False,
    ) -> None:
        terrain = self.state.terrain_result
        if terrain is None:
            self._terrain_views_pending = False
            self._refresh_sightlines(sightlines)
            self._terrain_analysis = None
            self._terrain_analysis_error = None
            self._terrain_analysis_key = None
            self._terrain_analysis_terrain = None
            self._minimap_result = None
            self._minimap_error = None
            self._minimap_key = None
            self._minimap_terrain = None
            return
        if force:
            self._terrain_views_pending = False
        defer_compute = self._terrain_views_pending and not force
        if not defer_compute or sightlines is not None:
            self._refresh_sightlines(sightlines)

        analysis_key = self._terrain_analysis_inputs()
        if terrain_analysis is not None or analysis_error is not None:
            self._terrain_analysis = terrain_analysis
            self._terrain_analysis_error = analysis_error
            if analysis_error is None:
                self._terrain_analysis_key = analysis_key
                self._terrain_analysis_terrain = terrain
            else:
                self._terrain_analysis_key = None
                self._terrain_analysis_terrain = None
        elif not defer_compute and (
            force or analysis_key != self._terrain_analysis_key or terrain is not self._terrain_analysis_terrain
        ):
            self._terrain_analysis = None
            self._terrain_analysis_error = None
            try:
                self._terrain_analysis = analyze_terrain(
                    self.state,
                    terrain,
                    settings=self.state.terrain_analysis_settings,
                )
                self._terrain_analysis_key = analysis_key
                self._terrain_analysis_terrain = terrain
            except (CoreError, ValueError) as error:
                self._terrain_analysis_error = str(error)
                self._terrain_analysis_key = None
                self._terrain_analysis_terrain = None

        minimap_key = self._minimap_inputs()
        if minimap_result is not None or minimap_error is not None:
            self._minimap_result = minimap_result
            self._minimap_error = minimap_error
            if minimap_error is None:
                self._minimap_key = minimap_key
                self._minimap_terrain = terrain
            else:
                self._minimap_key = None
                self._minimap_terrain = None
        elif not defer_compute and (
            force or minimap_key != self._minimap_key or terrain is not self._minimap_terrain
        ):
            self._minimap_result = None
            self._minimap_error = None
            try:
                self._minimap_result = render_minimap(
                    self.state,
                    terrain,
                    MinimapSettings(self.state.minimap_width_px, self.state.minimap_height_px),
                )
                self._minimap_key = minimap_key
                self._minimap_terrain = terrain
            except (CoreError, ValueError) as error:
                self._minimap_error = str(error)
                self._minimap_key = None
                self._minimap_terrain = None

    def _set_history(self, state: ProjectState, *, path: Path | None, saved: ProjectState) -> None:
        self._history = History(state)
        self._reset_draft()
        self._terrain_views_pending = False
        self._saved_state = saved
        self._project_path = path
        self._document_revision += 1
        self._analysis = analyze_layout(state)
        self._refresh_terrain_views()
        self._notify()

    def _clear_draft_redo(self) -> None:
        self._draft_redo.clear()
        self._draft_redo_base = None

    def _reset_draft(self) -> None:
        self._draft_state = None
        self._draft_history.clear()
        self._clear_draft_redo()

    def execute(self, command: Command) -> ProjectState:
        """Execute one core command and synchronously refresh analysis."""

        wrapped = _TerrainAwareCommand(command)
        if self._draft_state is not None:
            draft = self.draft_state
            candidate = wrapped.apply(draft)
            draft_inputs = self._generation_inputs(draft)
            candidate_inputs = self._generation_inputs(candidate)
            committed_inputs = self._generation_inputs(self.state)
            if candidate_inputs != draft_inputs:
                self._clear_draft_redo()
                self._draft_history.append(self._draft_state)
                if candidate_inputs == committed_inputs:
                    self._draft_state = None
                    self._draft_history = []
                else:
                    self._draft_state = replace(candidate, terrain_result=None)
                self._notify()
                return self.state
            # This command changes only a non-generation property.  Apply it
            # to the committed state and keep the generation draft alongside
            # that history entry.
            state = self._history.execute(wrapped)
            self._clear_draft_redo()
            self._analysis = analyze_layout(state)
            self._refresh_terrain_views()
            self._notify()
            return state
        elif self.state.terrain_result is not None:
            candidate = wrapped.apply(self.state)
            if self._generation_inputs(candidate) != self._generation_inputs(self.state):
                self._clear_draft_redo()
                self._draft_history = [None]
                self._draft_state = replace(candidate, terrain_result=None)
                self._notify()
                return self.state

        state = self._history.execute(wrapped)
        self._clear_draft_redo()
        self._analysis = analyze_layout(state)
        self._refresh_terrain_views()
        self._notify()
        return state

    def undo(self) -> ProjectState:
        if self._draft_state is not None and self.terrain_generation_pending:
            self._draft_redo_base = self.state
            self._draft_redo.append(self._draft_state)
            self._draft_state = self._draft_history.pop() if self._draft_history else None
            if self._draft_state is None:
                self._draft_history.clear()
            self._notify()
            return self.state
        state = self._history.undo()
        self._terrain_views_pending = False
        self._analysis = analyze_layout(state)
        self._refresh_terrain_views()
        self._notify()
        return state

    def redo(self) -> ProjectState:
        if self._can_redo_draft:
            self._draft_history.append(self._draft_state)
            self._draft_state = self._draft_redo.pop()
            if not self._draft_redo:
                self._clear_draft_redo()
            self._notify()
            return self.state
        if self.terrain_generation_pending:
            return self.state
        state = self._history.redo()
        self._terrain_views_pending = False
        self._analysis = analyze_layout(state)
        self._refresh_terrain_views()
        self._notify()
        return state

    def recompute_analysis(self) -> LayoutAnalysisResult:
        self._analysis = analyze_layout(self.state)
        self._notify()
        return self._analysis

    def recompute_terrain_analysis(self) -> TerrainAnalysisResult | None:
        """Recompute views from the retained result without generating terrain."""

        self._refresh_terrain_views(force=True)
        self._notify()
        return self._terrain_analysis

    def new_project(self, state: ProjectState) -> ProjectState:
        """Replace the current document with a valid, clean project state."""

        state = ensure_valid(state)
        self._set_history(state, path=None, saved=state)
        return state

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path is not None else self._project_path
        if target is None:
            raise ValueError("a project path is required for Save")
        # A pending layout/terrain draft is saved as it is shown, without the outdated terrain.
        document = self.document_state
        save_project(document, target)
        self._project_path = target
        self._saved_state = document
        self._notify()
        return target

    def open(self, path: str | Path) -> ProjectState:
        """Load a project, reset history, and mark it clean only after success."""

        target = Path(path)
        state = load_project(target)
        analysis = analyze_layout(state)
        self._history = History(state)
        self._reset_draft()
        self._terrain_views_pending = False
        self._saved_state = state
        self._project_path = target
        self._document_revision += 1
        self._analysis = analysis
        self._refresh_terrain_views()
        self._notify()
        return state

    def set_terrain_settings(self, settings: TerrainSettings) -> ProjectState:
        return self.execute(SetTerrainSettings(settings))

    def set_textures(self, textures: TextureSettings | None, *, clear_custom_skybox: bool = False) -> ProjectState:
        if clear_custom_skybox and self.state.skybox is not None:
            return self.execute(CompoundCommand((SetSkybox(None), SetTextures(textures))))
        return self.execute(SetTextures(textures))

    def add_texture_paint_strokes(self, strokes: Sequence[TexturePaintStroke]) -> ProjectState:
        """Append non-destructive texture-alpha paint strokes without rebuilding terrain."""

        return self.execute(AddTexturePaintStrokes(tuple(strokes)))

    def clear_texture_paint_strokes(self) -> ProjectState:
        """Clear all manual texture-alpha paint strokes."""

        return self.execute(ClearTexturePaintStrokes())

    def add_prop_zones(self, zones: Sequence[PropZone]) -> ProjectState:
        """Append one or more V2 polygon prop zones (forest / bush / rock / exclusion)."""

        return self.execute(AddPropZones(tuple(zones)))

    def add_structure(
        self,
        kind: StructureKind,
        x: float,
        y: float,
        *,
        yaw_degrees: float = 0.0,
        length_hu: float | None = None,
        width_hu: float | None = None,
        height_hu: float | None = None,
        z_offset_hu: float = 0.0,
        faction: Faction | None = None,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> StructurePrefab:
        """Place one structure prefab (plus symmetric partners when active) in 1 atomic Undo step."""

        existing_ids = {s.structure_id for s in self.draft_state.structures}
        idx = 1
        while f"struct-{idx}" in existing_ids:
            idx += 1
        primary = create_structure(
            f"struct-{idx}",
            kind,
            x,
            y,
            yaw_degrees=yaw_degrees,
            length_hu=length_hu,
            width_hu=width_hu,
            height_hu=height_hu,
            z_offset_hu=z_offset_hu,
            faction=faction,
        )
        placed = mirror_structures(
            primary,
            symmetry_mode,
            existing_ids=tuple(existing_ids),
            be_base=self.draft_state.be_base,
            nf_base=self.draft_state.nf_base,
        )
        self.execute(AddStructures(placed))
        return primary

    def update_structure(
        self,
        structure: StructurePrefab,
        *,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> ProjectState:
        """Update one structure (and its symmetric partners if active) in 1 atomic Undo step."""

        cmds: list[Command] = [UpdateStructure(structure)]
        if symmetry_mode is not SymmetryMode.OFF:
            partners = find_symmetric_structures(
                self.draft_state.structures, structure.structure_id, symmetry_mode
            )
            targets = structure_symmetric_transforms(
                structure.kind,
                Point2D(structure.x, structure.y),
                structure.yaw_degrees,
                symmetry_mode,
            )
            for partner, (_pt, pyaw, _sub) in zip(partners, targets):
                cmds.append(
                    UpdateStructure(
                        replace(
                            partner,
                            kind=structure.kind,
                            yaw_degrees=float(pyaw) % 360.0,
                            length_hu=structure.length_hu,
                            width_hu=structure.width_hu,
                            height_hu=structure.height_hu,
                            z_offset_hu=structure.z_offset_hu,
                        )
                    )
                )
        if len(cmds) == 1:
            return self.execute(cmds[0])
        return self.execute(CompoundCommand(tuple(cmds)))

    def move_structure(
        self,
        structure_id: str,
        x: float,
        y: float,
        *,
        yaw_degrees: float | None = None,
        z_offset_hu: float | None = None,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> ProjectState:
        """Move/rotate a structure (and its symmetric partners if active) in 1 atomic Undo step."""

        current = self.structure(structure_id)
        new_yaw = current.yaw_degrees if yaw_degrees is None else float(yaw_degrees) % 360.0
        new_z = current.z_offset_hu if z_offset_hu is None else float(z_offset_hu)
        cmds: list[Command] = [MoveStructure(structure_id, float(x), float(y), new_yaw, new_z)]
        if symmetry_mode is not SymmetryMode.OFF:
            partners = find_symmetric_structures(self.draft_state.structures, structure_id, symmetry_mode)
            targets = structure_symmetric_transforms(
                current.kind, Point2D(float(x), float(y)), new_yaw, symmetry_mode
            )
            for partner, (pt, pyaw, _sub) in zip(partners, targets):
                cmds.append(MoveStructure(partner.structure_id, float(pt.x), float(pt.y), float(pyaw), new_z))
        if len(cmds) == 1:
            return self.execute(cmds[0])
        return self.execute(CompoundCommand(tuple(cmds)))

    def rotate_structure_selections(
        self,
        selections: Sequence[Selection],
        delta_yaw_degrees: float,
        *,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> ProjectState:
        """Rotate selected structures (and symmetric partners) by ``delta_yaw_degrees`` in 1 Undo step."""

        delta = float(delta_yaw_degrees)
        if abs(delta) < 1e-9:
            return self.state
        by_id = {s.structure_id: s for s in self.draft_state.structures}
        cmds: list[Command] = []
        seen: set[str] = set()
        for sel in selections:
            if sel.kind is not SelectionKind.STRUCTURE or sel.object_id in seen:
                continue
            item = by_id.get(sel.object_id)
            if item is None:
                continue
            seen.add(item.structure_id)
            new_yaw = (item.yaw_degrees + delta) % 360.0
            cmds.append(MoveStructure(item.structure_id, item.x, item.y, new_yaw, item.z_offset_hu))
            if symmetry_mode is not SymmetryMode.OFF:
                partners = find_symmetric_structures(self.draft_state.structures, item.structure_id, symmetry_mode)
                targets = structure_symmetric_transforms(
                    item.kind, Point2D(item.x, item.y), new_yaw, symmetry_mode
                )
                for partner, (_pt, pyaw, _sub) in zip(partners, targets):
                    if partner.structure_id in seen:
                        continue
                    seen.add(partner.structure_id)
                    cmds.append(
                        MoveStructure(partner.structure_id, partner.x, partner.y, float(pyaw), partner.z_offset_hu)
                    )
        if not cmds:
            return self.state
        if len(cmds) == 1:
            return self.execute(cmds[0])
        return self.execute(CompoundCommand(tuple(cmds)))

    def structure(self, structure_id: str) -> StructurePrefab:
        return next(item for item in self.draft_state.structures if item.structure_id == structure_id)

    def clear_structures(self) -> ProjectState:
        return self.execute(ClearStructures())

    def prop_zone(self, zone_id: str) -> PropZone:
        return next(item for item in self.draft_state.prop_zones if item.zone_id == zone_id)

    def update_prop_zone(
        self,
        zone_id: str,
        *,
        kind: PropZoneKind | None = None,
        density: float | None = None,
        mix: Sequence[PropMixEntry] | None = None,
        clear_mix: bool = False,
        points: Sequence[Point2D] | None = None,
        seed_offset: int | None = None,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> ProjectState:
        """Update one PropZone (and its symmetric counterparts when active) in 1 atomic Undo step."""

        mix_tuple = None if mix is None else tuple(mix)
        pts_tuple = None if points is None else tuple(points)
        partner_ids = self._symmetric_partner_ids(Selection.prop_zone(zone_id), symmetry_mode)
        commands: list[Command] = [
            UpdatePropZone(
                zone_id,
                kind=kind,
                density=density,
                mix=mix_tuple,
                clear_mix=clear_mix,
                points=pts_tuple,
                seed_offset=seed_offset,
            )
        ]
        for pid in partner_ids:
            commands.append(
                UpdatePropZone(
                    pid,
                    kind=kind,
                    density=density,
                    mix=mix_tuple,
                    clear_mix=clear_mix,
                    seed_offset=seed_offset,
                )
            )
        if len(commands) == 1:
            return self.execute(commands[0])
        return self.execute(CompoundCommand(tuple(commands)))

    def remove_prop_zone(self, zone_id: str) -> ProjectState:
        return self.execute(RemovePropZone(zone_id))

    def clear_prop_zones(self) -> ProjectState:
        return self.execute(ClearPropZones())

    def add_foliage_erase_strokes(
        self,
        strokes: Sequence[FoliageEraseStroke],
        *,
        remove_manual_prop_ids: Sequence[str] = (),
    ) -> ProjectState:
        """Erase generated props via strokes and optionally delete matching manual props in 1 Undo step."""

        stroke_tuple = tuple(strokes)
        cmds: list[Command] = []
        if stroke_tuple:
            cmds.append(AddFoliageEraseStrokes(stroke_tuple))
        existing_manual = {p.prop_id for p in self.draft_state.manual_props}
        for pid in remove_manual_prop_ids:
            if pid in existing_manual:
                cmds.append(RemoveManualProp(pid))
        if not cmds:
            return self.state
        if len(cmds) == 1:
            return self.execute(cmds[0])
        return self.execute(CompoundCommand(tuple(cmds)))

    def clear_foliage_erase_strokes(self) -> ProjectState:
        return self.execute(ClearFoliageEraseStrokes())

    def add_manual_props_batch(self, props: Sequence[ManualProp]) -> ProjectState:
        """Commit sprayed or multi-symmetrized manual props in one atomic Undo step."""

        prop_tuple = tuple(props)
        if not prop_tuple:
            return self.state
        return self.execute(AddManualProps(prop_tuple))

    def set_seed(self, seed: int) -> ProjectState:
        return self.execute(SetSeed(seed))

    def replace_layout(
        self,
        *,
        be_base: Base | None,
        nf_base: Base | None,
        resources: Sequence[Resource],
        junctions: Sequence[Junction],
        routes: Sequence[Route],
        build_plots: Sequence[BuildPlot] = (),
        seed: int | None = None,
    ) -> ProjectState:
        return self.execute(
            ReplaceLayout(
                be_base=be_base,
                nf_base=nf_base,
                resources=tuple(resources),
                junctions=tuple(junctions),
                routes=tuple(routes),
                build_plots=tuple(build_plots),
                seed=seed,
            )
        )

    def set_symmetry_mode(self, mode: SymmetryMode) -> ProjectState:
        """Persist editor symmetry mode in ProjectState without invalidating generated terrain."""

        if self.state.symmetry_mode is mode:
            return self.state
        return self.execute(SetSymmetryMode(mode))

    def measure_symmetry(
        self,
        mode: SymmetryMode = SymmetryMode.OFF,
        *,
        options: SymmetryFixOptions | None = None,
    ) -> SymmetryMeasurement:
        """Read-only symmetry measurement of the current draft state."""

        resolved = resolve_symmetry_mode(self.draft_state, mode)
        return _measure_symmetry_core(self.draft_state, resolved, options=options)

    def fix_symmetry(self, options: SymmetryFixOptions | None = None) -> SymmetryFixResult:
        """Atomically symmetrize the map in one undoable step; no-op if already symmetric."""

        opts = options or SymmetryFixOptions()
        preview = _fix_symmetry_core(self.draft_state, opts)
        if not preview.changed:
            return preview
        if (
            self.state.terrain_result is not None
            and preview.terrain_invalidated
            and preview.state.manual_props != self.draft_state.manual_props
        ):
            # Both layout (generation inputs) and manual_props changed while terrain is committed:
            # commit atomically to history so ReplaceTerrainWorkflow cannot drop manual_props.
            if self._draft_state is not None:
                target_state = preview.state

                class _ApplySymmetrySnapshot:
                    def apply(self, _current: ProjectState) -> ProjectState:
                        return target_state

                state = self._history.execute(_ApplySymmetrySnapshot())
            else:
                state = self._history.execute(FixSymmetry(opts))
            self._reset_draft()
            self._terrain_views_pending = False
            self._analysis = analyze_layout(state)
            self._refresh_terrain_views()
            self._notify()
            return preview
        self.execute(FixSymmetry(opts))
        return preview

    def set_map_dimensions(self, width_hu: float, height_hu: float, *, scale_layout: bool = False) -> ProjectState:
        return self.execute(SetMapDimensions(width_hu, height_hu, scale_layout=scale_layout))

    def set_terrain_analysis_settings(self, settings: TerrainAnalysisSettings) -> ProjectState:
        return self.execute(SetTerrainAnalysisSettings(settings))

    def set_minimap_settings(self, output_width_px: int, output_height_px: int) -> ProjectState:
        return self.execute(SetMinimapSettings(output_width_px, output_height_px))

    def set_export_geometry_settings(
        self,
        export_disp_power: int | None,
        export_tile_width_hu: float,
        export_brush_depth_hu: float,
        *,
        export_z_offset_hu: float | None = None,
        enable_terrain_vis_blockers: bool | None = None,
    ) -> ProjectState:
        return self.execute(
            SetExportGeometrySettings(
                export_disp_power,
                export_tile_width_hu,
                export_brush_depth_hu,
                export_z_offset_hu=export_z_offset_hu,
                enable_terrain_vis_blockers=enable_terrain_vis_blockers,
            )
        )

    def set_export_z_offset(self, export_z_offset_hu: float) -> ProjectState:
        return self.execute(SetExportZOffset(export_z_offset_hu))

    def set_terrain_vis_blockers(self, enabled: bool) -> ProjectState:
        return self.execute(SetTerrainVisBlockers(enabled))

    def set_map_config(self, map_config_text: str) -> ProjectState:
        return self.execute(SetMapConfig(map_config_text))

    def set_auto_cubemaps(self, enabled: bool) -> ProjectState:
        return self.execute(SetAutoCubemaps(enabled))

    def set_default_height_variation(self, height_variation_hu: float) -> ProjectState:
        """Persist project-default height variation (HU) for newly created routes/junctions."""

        return self.execute(SetDefaultHeightVariation(float(height_variation_hu)))

    def apply_height_variation_to_all(
        self,
        height_variation_hu: float,
        *,
        include_routes: bool = True,
        include_junctions: bool = True,
        update_default: bool = True,
    ) -> ProjectState:
        """Apply one height variation (HU) across all existing routes/junctions."""

        value = float(height_variation_hu)
        if update_default and self.state.terrain_result is not None:
            # Commit default_height_variation_hu directly onto the retained state first, because
            # _with_generation_inputs() overlays only generation fields from draft_state.
            if abs(float(self.state.default_height_variation_hu) - value) > 1e-9:
                self.execute(SetDefaultHeightVariation(value))
            return self.execute(
                ApplyHeightVariationToAll(
                    value,
                    include_routes=include_routes,
                    include_junctions=include_junctions,
                    update_default=False,
                )
            )
        return self.execute(
            ApplyHeightVariationToAll(
                value,
                include_routes=include_routes,
                include_junctions=include_junctions,
                update_default=update_default,
            )
        )

    def set_prop_category_models(self, models: PropCategoryModels) -> ProjectState:
        """Persist per-category automatic prop model overrides without invalidating terrain."""

        return self.execute(SetPropCategoryModels(models))

    def set_skybox_3d_settings(
        self,
        enabled: bool,
        ridge_scale: float = 1.0,
        inner_power: int = 3,
    ) -> ProjectState:
        return self.execute(SetSkybox3DSettings(enabled, ridge_scale, inner_power))

    def set_walkability_mode(self, mode: WalkabilityMode) -> ProjectState:
        return self.execute(SetWalkabilityModeCommand(mode))

    def toggle_walkability_zone(self, grid_x: int, grid_y: int) -> ProjectState | None:
        """Flip the committed zone under grid vertex ``(grid_x, grid_y)`` (D-103).

        Returns ``None`` without a command when there is no committed walkability
        result or the vertex is on the play area.
        """

        terrain = self.state.terrain_result
        if terrain is None or terrain.walkability is None:
            return None
        overrides = zone_override_after_click(
            self.state.terrain_settings.walkability_overrides,
            terrain.walkability,
            terrain.heightfield,
            grid_x,
            grid_y,
        )
        if overrides is None:
            return None
        return self.execute(ReplaceWalkabilityOverridesCommand(overrides))

    def toggle_walkability_at_world(self, x_hu: float, y_hu: float) -> ProjectState | None:
        """Flip the committed walkability zone containing world coordinates ``(x_hu, y_hu)``."""

        terrain = self.state.terrain_result
        if terrain is None or terrain.walkability is None:
            return None
        field = terrain.heightfield
        if abs(x_hu) > field.world_width_hu / 2.0 or abs(y_hu) > field.world_height_hu / 2.0:
            return None
        cols, rows = field.grid_width, field.grid_height
        col = max(0, min(cols - 1, round((x_hu + field.world_width_hu / 2.0) / field.world_width_hu * (cols - 1))))
        row = max(0, min(rows - 1, round((y_hu + field.world_height_hu / 2.0) / field.world_height_hu * (rows - 1))))
        return self.toggle_walkability_zone(col, row)

    def add_walkability_brush_strokes(self, strokes: Sequence[WalkabilityBrushStroke]) -> ProjectState:
        """Commit one or more deterministic free-paint blocked/unblocked brush strokes."""

        return self.execute(AddWalkabilityBrushStrokes(tuple(strokes)))

    def clear_walkability_edits(self) -> ProjectState:
        """Remove all manual walkability overrides and free-paint blocked brush strokes."""

        return self.execute(ClearWalkabilityEdits())

    def apply_sculpt_strokes(self, strokes: Sequence[SculptStroke]) -> ProjectState:
        """Commit one or more deterministic sculpt strokes (live on fresh terrain)."""

        stroke_tuple = tuple(strokes)
        if self.state.terrain_result is not None and not self.terrain_generation_pending:
            state = self._history.execute(AddSculptStrokes(stroke_tuple, update_terrain=True))
            self._reset_draft()
            self._terrain_views_pending = False
            self._analysis = analyze_layout(state)
            self._refresh_terrain_views()
            self._notify()
            return state
        return self.execute(AddSculptStrokes(stroke_tuple, update_terrain=False))

    def clear_sculpt_strokes(self) -> ProjectState:
        """Remove all manual sculpt strokes from terrain settings."""

        return self.execute(ClearSculptStrokes())

    def replace_terrain(
        self,
        terrain_result,
        *,
        terrain_analysis: TerrainAnalysisResult | None = None,
        minimap_result: MinimapResult | None = None,
        base_props: tuple[PropPlacement, ...] | None = None,
    ) -> ProjectState:
        """Accept one successful generation snapshot as one history operation."""

        return self.commit_terrain_workflow(
            self.generation_state,
            terrain_result,
            terrain_analysis=terrain_analysis,
            minimap_result=minimap_result,
            base_props=base_props,
        )

    def _sightline_inputs(self) -> tuple:
        state = self.state
        return (
            state.map_width_hu,
            state.map_height_hu,
            state.be_base,
            state.nf_base,
            state.resources,
            state.routes,
        )

    def _refresh_sightlines(self, sightlines: SightlineResult | None) -> None:
        """Recompute only when the terrain or an observer position changed (edits elsewhere keep the cache)."""

        terrain = self.state.terrain_result
        key = self._sightline_inputs()
        if terrain is None:
            self._sightlines, self._sightlines_error, self._sightlines_key = None, None, None
            self._sightlines_terrain = None
            return
        if sightlines is not None:
            self._sightlines, self._sightlines_error, self._sightlines_key = sightlines, None, key
            self._sightlines_terrain = terrain
            return
        if key == self._sightlines_key and terrain is self._sightlines_terrain:
            return
        self._sightlines_key, self._sightlines_terrain = key, terrain
        try:
            self._sightlines = analyze_sightlines(self.state, terrain)
            self._sightlines_error = None
        except (CoreError, ValueError) as error:
            self._sightlines = None
            self._sightlines_error = str(error)

    def commit_terrain_stage_a(
        self,
        generation_state: ProjectState,
        terrain_result,
    ) -> ProjectState:
        """Commit Stage A terrain immediately without synchronously computing Stage B views."""

        return self.commit_terrain_workflow(generation_state, terrain_result, defer_views=True)

    def attach_base_props(
        self,
        terrain_result,
        base_props: tuple[PropPlacement, ...],
    ) -> bool:
        """Cache precomputed procedural props onto the committed terrain as soon as ready."""

        if self.state.terrain_result is not terrain_result:
            return False
        self._base_props_cache = (terrain_result, self._base_prop_inputs(self.state), tuple(base_props))
        self._prop_placements_cache = None
        self._props_for_edit_cache = None
        return True

    def attach_terrain_views(
        self,
        terrain_result,
        *,
        terrain_analysis: TerrainAnalysisResult | None = None,
        minimap_result: MinimapResult | None = None,
        sightlines: SightlineResult | None = None,
        base_props: tuple[PropPlacement, ...] | None = None,
    ) -> bool:
        """Attach Stage B derived views onto the already-committed terrain without adding a history step."""

        if self.state.terrain_result is not terrain_result:
            return False
        self._terrain_views_pending = False
        if base_props is not None:
            self._base_props_cache = (terrain_result, self._base_prop_inputs(self.state), tuple(base_props))
            self._prop_placements_cache = None
            self._props_for_edit_cache = None
        self._refresh_terrain_views(
            terrain_analysis=terrain_analysis,
            minimap_result=minimap_result,
            sightlines=sightlines,
        )
        self._notify()
        return True

    def commit_terrain_workflow(
        self,
        generation_state: ProjectState,
        terrain_result,
        *,
        terrain_analysis: TerrainAnalysisResult | None = None,
        minimap_result: MinimapResult | None = None,
        sightlines: SightlineResult | None = None,
        base_props: tuple[PropPlacement, ...] | None = None,
        defer_views: bool = False,
    ) -> ProjectState:
        """Commit one worker snapshot and its request inputs as one history step."""

        expected = self.generation_state
        if self._generation_inputs(generation_state) != self._generation_inputs(expected):
            raise ValueError("terrain generation result belongs to an older project draft")
        state = self._history.execute(ReplaceTerrainWorkflow(generation_state, terrain_result))
        self._reset_draft()
        if defer_views:
            self._clear_terrain_views()
            self._terrain_views_pending = True
            self._analysis = analyze_layout(state)
            self._notify()
            return state
        self._terrain_views_pending = False
        if base_props is not None:
            self._base_props_cache = (state.terrain_result, self._base_prop_inputs(state), tuple(base_props))
            self._prop_placements_cache = None
            self._props_for_edit_cache = None
        self._analysis = analyze_layout(state)
        self._refresh_terrain_views(
            terrain_analysis=terrain_analysis,
            minimap_result=minimap_result,
            sightlines=sightlines,
        )
        self._notify()
        return state

    def set_base(self, faction: Faction, x: float, y: float, *, base_height: float | None = None) -> ProjectState:
        existing = self.draft_state.be_base if faction is Faction.BE else self.draft_state.nf_base
        eff_height = (
            float(base_height)
            if base_height is not None
            else (float(existing.base_height) if existing is not None else 0.0)
        )
        return self.execute(SetBase(Base(faction, x, y, base_height=eff_height)))

    def base(self, faction: Faction | str) -> Base | None:
        resolved = faction if isinstance(faction, Faction) else Faction(faction)
        return self.draft_state.be_base if resolved is Faction.BE else self.draft_state.nf_base

    def update_base(
        self,
        faction: Faction,
        *,
        base_height: float | None = None,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> ProjectState:
        """Update one base's elevation, mirroring to the opposite base when symmetry is active."""

        commands: list[Command] = [UpdateBase(faction, base_height=base_height)]
        if symmetry_mode is not SymmetryMode.OFF:
            other_faction = Faction.NF if faction is Faction.BE else Faction.BE
            other_base = self.draft_state.nf_base if other_faction is Faction.NF else self.draft_state.be_base
            if other_base is not None:
                commands.append(UpdateBase(other_faction, base_height=base_height))
        if len(commands) == 1:
            return self.execute(commands[0])
        return self.execute(CompoundCommand(tuple(commands)))

    def add_resource(self, x: float, y: float, resource_id: str | None = None, *, mirror: Point2D | None = None) -> Resource:
        used = {item.resource_id for item in self.draft_state.resources}
        first_id = resource_id or self._next_id("resource", used)
        used.add(first_id)
        resource = Resource(first_id, x, y)
        if mirror is not None and (abs(mirror.x - x) > 1e-3 or abs(mirror.y - y) > 1e-3):
            second_id = self._next_id("resource", used)
            self.execute(CompoundCommand((AddResource(resource), AddResource(Resource(second_id, mirror.x, mirror.y)))))
            return resource
        self.execute(AddResource(resource))
        return resource

    def add_build_plot(
        self,
        x: float,
        y: float,
        radius_hu: float = 1536.0,
        faction: Faction | None = None,
        *,
        plot_id: str | None = None,
        mirror: Point2D | None = None,
    ) -> BuildPlot:
        used = {item.plot_id for item in self.draft_state.build_plots}
        first_id = plot_id or self._next_id("plot", used)
        used.add(first_id)
        plot = BuildPlot(first_id, x, y, float(radius_hu), faction)
        if mirror is not None and (abs(mirror.x - x) > 1e-3 or abs(mirror.y - y) > 1e-3):
            second_id = self._next_id("plot", used)
            other_faction = (
                Faction.NF if faction is Faction.BE else Faction.BE if faction is Faction.NF else None
            )
            partner = BuildPlot(second_id, mirror.x, mirror.y, float(radius_hu), other_faction)
            self.execute(CompoundCommand((AddBuildPlot(plot), AddBuildPlot(partner))))
            return plot
        self.execute(AddBuildPlot(plot))
        return plot

    def move_build_plot(self, plot_id: str, x: float, y: float) -> ProjectState:
        return self.execute(MoveBuildPlot(plot_id, x, y))

    def resize_build_plot(self, plot_id: str, radius_hu: float) -> ProjectState:
        return self.execute(ResizeBuildPlot(plot_id, float(radius_hu)))

    def update_build_plot(
        self,
        plot_id: str,
        *,
        radius_hu: float | None = None,
        faction: Faction | None = None,
        clear_faction: bool = False,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> ProjectState:
        """Update one build plot's radius and/or faction (plus symmetric partners) in 1 Undo step."""

        from core.symmetry.geometry import _mirror_faction_for_mode, transform_point

        primary = self.build_plot(plot_id)
        commands: list[Command] = [
            UpdateBuildPlot(plot_id, radius_hu=radius_hu, faction=faction, clear_faction=clear_faction)
        ]
        if symmetry_mode is not SymmetryMode.OFF:
            sub_modes = (
                (SymmetryMode.MIRROR_X, SymmetryMode.MIRROR_Y, SymmetryMode.POINT_180)
                if symmetry_mode is SymmetryMode.QUAD_XY
                else (symmetry_mode,)
            )
            p_pt = Point2D(primary.x, primary.y)
            by_id = {p.plot_id: p for p in self.draft_state.build_plots}
            for pid in self._symmetric_partner_ids(Selection.build_plot(plot_id), symmetry_mode):
                partner = by_id.get(pid)
                if partner is None:
                    continue
                best_sub = min(
                    sub_modes,
                    key=lambda sm: (
                        (partner.x - transform_point(p_pt, sm).x) ** 2
                        + (partner.y - transform_point(p_pt, sm).y) ** 2
                    ),
                )
                partner_fac = (
                    None
                    if (clear_faction or faction is None)
                    else _mirror_faction_for_mode(
                        faction, best_sub, self.draft_state.be_base, self.draft_state.nf_base
                    )
                )
                commands.append(
                    UpdateBuildPlot(
                        pid,
                        radius_hu=radius_hu,
                        faction=partner_fac,
                        clear_faction=clear_faction,
                    )
                )
        if len(commands) == 1:
            return self.execute(commands[0])
        return self.execute(CompoundCommand(tuple(commands)))

    def remove_build_plot(self, plot_id: str) -> ProjectState:
        return self.execute(RemoveBuildPlot(plot_id))

    def propose_fair_build_plots(self, *, per_faction: int = 2, radius_hu: float = 1536.0) -> tuple[BuildPlot, ...]:
        plots = propose_build_plots(self.draft_state, per_faction=per_faction, radius_hu=radius_hu)
        self.execute(ReplaceBuildPlots(plots))
        return plots

    def add_manual_prop(
        self,
        kind_id: str,
        x: float,
        y: float,
        *,
        yaw_degrees: float = 0.0,
        variant: int = 0,
        z_offset_hu: float = 0.0,
        model_path: str | None = None,
        prop_id: str | None = None,
        mirror: Point2D | None = None,
        mirror_yaw: float | None = None,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> ManualProp:
        from core.symmetry import symmetric_transforms

        used = {item.prop_id for item in self.draft_state.manual_props}
        first_id = prop_id or self._next_id("prop", used)
        used.add(first_id)
        prop = ManualProp(
            first_id,
            kind_id,
            float(x),
            float(y),
            float(yaw_degrees) % 360.0,
            int(variant),
            float(z_offset_hu),
            model_path=model_path,
        )
        partners: list[ManualProp] = []
        if symmetry_mode is not SymmetryMode.OFF:
            for m_pt, m_yaw in symmetric_transforms(Point2D(float(x), float(y)), float(yaw_degrees), symmetry_mode):
                partner_id = self._next_id("prop", used)
                used.add(partner_id)
                partners.append(
                    ManualProp(
                        partner_id,
                        kind_id,
                        float(m_pt.x),
                        float(m_pt.y),
                        float(m_yaw) % 360.0,
                        int(variant),
                        float(z_offset_hu),
                        model_path=model_path,
                    )
                )
        elif mirror is not None and (abs(mirror.x - x) > 1e-3 or abs(mirror.y - y) > 1e-3):
            second_id = self._next_id("prop", used)
            used.add(second_id)
            partner_yaw = (float(yaw_degrees) + 180.0) % 360.0 if mirror_yaw is None else float(mirror_yaw) % 360.0
            partners.append(
                ManualProp(
                    second_id,
                    kind_id,
                    float(mirror.x),
                    float(mirror.y),
                    partner_yaw,
                    int(variant),
                    float(z_offset_hu),
                    model_path=model_path,
                )
            )
        if partners:
            self.execute(AddManualProps((prop, *partners)))
            return prop
        self.execute(AddManualProp(prop))
        return prop

    def move_manual_prop(self, prop_id: str, x: float, y: float, z_offset_hu: float | None = None) -> ProjectState:
        return self.execute(MoveManualProp(prop_id, float(x), float(y), z_offset_hu))

    def update_manual_prop(self, prop: ManualProp) -> ProjectState:
        return self.execute(UpdateManualProp(prop))

    def rotate_manual_prop(self, prop_id: str, yaw_degrees: float) -> ProjectState:
        prop = self.manual_prop(prop_id)
        return self.execute(UpdateManualProp(replace(prop, yaw_degrees=float(yaw_degrees) % 360.0)))

    def remove_manual_prop(self, prop_id: str) -> ProjectState:
        return self.execute(RemoveManualProp(prop_id))

    def manual_prop(self, prop_id: str) -> ManualProp:
        return next(prop for prop in self.draft_state.manual_props if prop.prop_id == prop_id)

    def has_cached_base_props(self) -> bool:
        """Whether base procedural prop placements are already cached for the current committed state."""

        state = self.state
        cache = self._base_props_cache
        return (
            cache is not None
            and cache[0] is state.terrain_result
            and cache[1] == self._base_prop_inputs(state)
        )

    def _base_prop_placements(self) -> tuple[PropPlacement, ...]:
        state = self.state
        terrain = state.terrain_result
        key = self._base_prop_inputs(state)
        cache = self._base_props_cache
        if cache is not None and cache[0] is terrain and cache[1] == key:
            return cache[2]
        profile = gui_starter_profile(state)
        density = float(profile.prop_density)
        base = (
            propose_props(
                state,
                terrain.heightfield,
                PropSettings(density=density, seed_offset=int(profile.prop_seed_offset)),
            )
            if terrain is not None and density > 0.0
            else ()
        )
        self._base_props_cache = (terrain, key, base)
        return base

    def prop_placements(self, *, allow_compute: bool = True) -> tuple[PropPlacement, ...]:
        """Resolved manual and generated prop placements from the current committed terrain snapshot."""

        state = self.state
        if not allow_compute and not self.has_cached_base_props():
            return _merge_prop_placements((), state)
        cache = self._prop_placements_cache
        if cache is not None and cache[0] is state:
            return cache[1]
        placements = _merge_prop_placements(self._base_prop_placements(), state)
        self._prop_placements_cache = (state, placements)
        return placements

    def props_for_edit(self, *, allow_compute: bool = True) -> tuple[ManualProp, ...]:
        """Editable manual and generated props from the current committed terrain snapshot."""

        state = self.state
        if not allow_compute and not self.has_cached_base_props():
            return tuple(
                ManualProp(
                    p.placement_id, p.kind_id, p.x, p.y, p.yaw_degrees, p.variant, p.z_offset_hu, model_path=p.model_path
                )
                for p in self.prop_placements(allow_compute=False)
            )
        cache = self._props_for_edit_cache
        if cache is not None and cache[0] is state:
            return cache[1]
        props = tuple(
            ManualProp(
                p.placement_id, p.kind_id, p.x, p.y, p.yaw_degrees, p.variant, p.z_offset_hu, model_path=p.model_path
            )
            for p in self.prop_placements()
        )
        self._props_for_edit_cache = (state, props)
        return props

    def prop(self, prop_id: str) -> ManualProp:
        return next(prop for prop in self.props_for_edit() if prop.prop_id == prop_id)

    def update_prop(self, prop: ManualProp) -> ProjectState:
        if any(item.prop_id == prop.prop_id for item in self.draft_state.manual_props):
            return self.update_manual_prop(prop)
        if prop.prop_id.startswith("generated:"):
            self.prop(prop.prop_id)
            return self.execute(SetGeneratedPropOverride(prop.prop_id, prop))
        return self.update_manual_prop(prop)

    def remove_prop(self, prop_id: str) -> ProjectState:
        if any(item.prop_id == prop_id for item in self.draft_state.manual_props):
            return self.remove_manual_prop(prop_id)
        if prop_id.startswith("generated:"):
            self.prop(prop_id)
            return self.execute(SetGeneratedPropOverride(prop_id, None))
        return self.remove_manual_prop(prop_id)

    def move_prop(self, prop_id: str, x: float, y: float, z_offset_hu: float | None = None) -> ProjectState:
        prop = self.prop(prop_id)
        return self.update_prop(replace(prop, x=float(x), y=float(y),
                                        z_offset_hu=prop.z_offset_hu if z_offset_hu is None else float(z_offset_hu)))

    def move_resource(self, resource_id: str, x: float, y: float) -> ProjectState:
        return self.execute(MoveResource(resource_id, x, y))

    def resource(self, resource_id: str) -> Resource:
        return next(item for item in self.draft_state.resources if item.resource_id == resource_id)

    def junction(self, junction_id: str) -> Junction:
        return next(item for item in self.draft_state.junctions if item.junction_id == junction_id)

    def update_resource(
        self,
        resource_id: str,
        *,
        value_multiplier: float | None = None,
        barracks_spot: bool | None = None,
        base_height: float | None = None,
        keep_barracks_spot: bool = False,
        mirror: Point2D | None = None,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> ProjectState:
        existing = self.resource(resource_id)
        eff_val = float(existing.value_multiplier) if value_multiplier is None else float(value_multiplier)
        eff_barracks = existing.barracks_spot if keep_barracks_spot else barracks_spot
        commands: list[Command] = [
            UpdateResource(
                resource_id,
                value_multiplier=eff_val,
                barracks_spot=eff_barracks,
                base_height=base_height,
            )
        ]
        partner_ids: list[str] = []
        if mirror is not None:
            partner = min(
                (
                    r
                    for r in self.draft_state.resources
                    if r.resource_id != resource_id
                    and ((r.x - mirror.x) ** 2 + (r.y - mirror.y) ** 2) <= 256.0 ** 2
                ),
                key=lambda r: (r.x - mirror.x) ** 2 + (r.y - mirror.y) ** 2,
                default=None,
            )
            if partner is not None:
                partner_ids.append(partner.resource_id)
        elif symmetry_mode is not SymmetryMode.OFF:
            partner_ids.extend(self._symmetric_partner_ids(Selection.resource(resource_id), symmetry_mode))
        by_id = {r.resource_id: r for r in self.draft_state.resources}
        for pid in partner_ids:
            partner = by_id.get(pid)
            if partner is not None:
                commands.append(
                    UpdateResource(
                        partner.resource_id,
                        value_multiplier=eff_val,
                        barracks_spot=partner.barracks_spot if keep_barracks_spot else barracks_spot,
                        base_height=base_height,
                    )
                )
        if len(commands) == 1:
            return self.execute(commands[0])
        return self.execute(CompoundCommand(tuple(commands)))

    def remove_resource(self, resource_id: str, *, cascade_routes: bool = False) -> ProjectState:
        return self.execute(RemoveResource(resource_id, cascade_routes=cascade_routes))

    def add_junction(
        self,
        x: float,
        y: float,
        junction_id: str | None = None,
        *,
        height_variation: float | None = None,
    ) -> Junction:
        eff_var = (
            float(self.draft_state.default_height_variation_hu)
            if height_variation is None
            else float(height_variation)
        )
        junction = Junction(
            junction_id or self._next_id("junction", (item.junction_id for item in self.draft_state.junctions)),
            x,
            y,
            height_variation=eff_var,
        )
        self.execute(AddJunction(junction))
        return junction

    def move_junction(self, junction_id: str, x: float, y: float) -> ProjectState:
        return self.execute(MoveJunction(junction_id, x, y))

    def update_junction(
        self,
        junction_id: str,
        *,
        base_height: float | None = None,
        radius: float | None = None,
        height_variation: float | None = None,
        prop_tree_multiplier: float | None = None,
        prop_rock_multiplier: float | None = None,
        prop_bush_multiplier: float | None = None,
        floor_undulation_hu: float | None = None,
        clear_radius: bool = False,
        clear_floor_undulation: bool = False,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> ProjectState:
        """Update one junction's elevation, radius, variation, or local tuning (mirrored when active)."""

        existing = self.junction(junction_id)
        commands: list[Command] = [
            UpdateJunction(
                junction_id,
                base_height=base_height,
                radius=radius,
                height_variation=height_variation,
                prop_tree_multiplier=prop_tree_multiplier,
                prop_rock_multiplier=prop_rock_multiplier,
                prop_bush_multiplier=prop_bush_multiplier,
                floor_undulation_hu=floor_undulation_hu,
                clear_radius=clear_radius,
                clear_floor_undulation=clear_floor_undulation,
            )
        ]
        if symmetry_mode is not SymmetryMode.OFF:
            for pid in self._symmetric_partner_ids(Selection.junction(junction_id), symmetry_mode):
                commands.append(
                    UpdateJunction(
                        pid,
                        base_height=base_height,
                        radius=radius,
                        height_variation=height_variation,
                        prop_tree_multiplier=prop_tree_multiplier,
                        prop_rock_multiplier=prop_rock_multiplier,
                        prop_bush_multiplier=prop_bush_multiplier,
                        floor_undulation_hu=floor_undulation_hu,
                        clear_radius=clear_radius,
                        clear_floor_undulation=clear_floor_undulation,
                    )
                )
        if len(commands) == 1:
            return self.execute(commands[0])
        return self.execute(CompoundCommand(tuple(commands)))

    def remove_junction(self, junction_id: str, *, cascade_routes: bool = False) -> ProjectState:
        return self.execute(RemoveJunction(junction_id, cascade_routes=cascade_routes))

    def add_route(
        self,
        route_type: RouteType,
        points: Sequence[Point2D],
        start_endpoint: RouteEndpoint | None = None,
        end_endpoint: RouteEndpoint | None = None,
        *,
        width_hu: float | None = None,
        route_id: str | None = None,
        height_variation: float | None = None,
    ) -> Route:
        eff_var = (
            float(self.draft_state.default_height_variation_hu)
            if height_variation is None
            else float(height_variation)
        )
        route = Route(
            route_id or self._next_id("route", (item.route_id for item in self.draft_state.routes)),
            route_type,
            tuple(points),
            self.draft_state.terrain_settings.route_width_for_type(route_type) if width_hu is None else width_hu,
            start_endpoint,
            end_endpoint,
            height_variation=eff_var,
        )
        self.execute(AddRoute(route))
        return route

    def add_route_with_connections(
        self,
        route_type: RouteType,
        points: Sequence[Point2D],
        start_connection: RouteEndpoint | RouteAttachment | None,
        end_connection: RouteEndpoint | RouteAttachment | None,
        *,
        width_hu: float | None = None,
        route_id: str | None = None,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
        height_variation: float | None = None,
    ) -> Route:
        """Add a route, optionally creating explicit route-attachment junctions (and symmetric mirror)."""

        existing_ids = {item.route_id for item in self.draft_state.routes}
        identifier = route_id or self._next_id("route", existing_ids)
        effective_width = (
            self.draft_state.terrain_settings.route_width_for_type(route_type)
            if width_hu is None
            else width_hu
        )
        eff_var = (
            float(self.draft_state.default_height_variation_hu)
            if height_variation is None
            else float(height_variation)
        )
        if symmetry_mode is not SymmetryMode.OFF:
            mirror_id = self._next_id("route", existing_ids | {identifier})
            command = AddSymmetricRouteWithConnections(
                identifier,
                mirror_id,
                route_type,
                tuple(points),
                effective_width,
                start_connection,
                end_connection,
                symmetry_mode,
                height_variation=eff_var,
            )
        else:
            command = AddRouteWithConnections(
                identifier,
                route_type,
                tuple(points),
                effective_width,
                start_connection,
                end_connection,
                height_variation=eff_var,
            )
        self.execute(command)
        return next(route for route in self.draft_state.routes if route.route_id == identifier)

    def set_route_width(
        self,
        route_id: str,
        width_hu: float,
        *,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> tuple[Route, ...]:
        """Set one route's width, optionally mirroring the change to its symmetric partner."""

        from core.symmetry import find_symmetric_route

        width = float(width_hu)
        route = self.route(route_id)
        updated_primary = replace(route, width_hu=width)
        partner = (
            find_symmetric_route(self.draft_state, route_id, symmetry_mode)
            if symmetry_mode is not SymmetryMode.OFF
            else None
        )
        if partner is not None and abs(float(partner.width_hu) - width) >= 1e-6:
            updated_partner = replace(partner, width_hu=width)
            self.execute(CompoundCommand((UpdateRoute(updated_primary), UpdateRoute(updated_partner))))
            return (updated_primary, updated_partner)
        self.execute(UpdateRoute(updated_primary))
        return (updated_primary,)

    def set_route_height_variation(
        self,
        route_id: str,
        height_variation: float,
        *,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> tuple[Route, ...]:
        """Set one route's floor height variation, mirroring to its symmetric partner when active."""

        from core.symmetry import find_symmetric_route

        variation = float(height_variation)
        route = self.route(route_id)
        updated_primary = replace(route, height_variation=variation)
        partner = (
            find_symmetric_route(self.draft_state, route_id, symmetry_mode)
            if symmetry_mode is not SymmetryMode.OFF
            else None
        )
        if partner is not None and abs(float(partner.height_variation) - variation) >= 1e-6:
            updated_partner = replace(partner, height_variation=variation)
            self.execute(CompoundCommand((UpdateRoute(updated_primary), UpdateRoute(updated_partner))))
            return (updated_primary, updated_partner)
        self.execute(UpdateRoute(updated_primary))
        return (updated_primary,)

    def update_route_tuning(
        self,
        route_id: str,
        *,
        prop_tree_multiplier: float | None = None,
        prop_rock_multiplier: float | None = None,
        prop_bush_multiplier: float | None = None,
        floor_undulation_hu: float | None = None,
        clear_floor_undulation: bool = False,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> tuple[Route, ...]:
        """Update one route's local prop multipliers & floor undulation override (mirrored when active)."""

        from core.symmetry import find_symmetric_route

        def _apply_to(target: Route) -> Route:
            return replace(
                target,
                prop_tree_multiplier=(
                    target.prop_tree_multiplier if prop_tree_multiplier is None else float(prop_tree_multiplier)
                ),
                prop_rock_multiplier=(
                    target.prop_rock_multiplier if prop_rock_multiplier is None else float(prop_rock_multiplier)
                ),
                prop_bush_multiplier=(
                    target.prop_bush_multiplier if prop_bush_multiplier is None else float(prop_bush_multiplier)
                ),
                floor_undulation_hu=(
                    None
                    if clear_floor_undulation
                    else (target.floor_undulation_hu if floor_undulation_hu is None else float(floor_undulation_hu))
                ),
            )

        route = self.route(route_id)
        updated_primary = _apply_to(route)
        partner = (
            find_symmetric_route(self.draft_state, route_id, symmetry_mode)
            if symmetry_mode is not SymmetryMode.OFF
            else None
        )
        if partner is not None:
            updated_partner = _apply_to(partner)
            if updated_partner != partner:
                self.execute(CompoundCommand((UpdateRoute(updated_primary), UpdateRoute(updated_partner))))
                return (updated_primary, updated_partner)
        if updated_primary == route:
            return (route,)
        self.execute(UpdateRoute(updated_primary))
        return (updated_primary,)

    def update_route(self, route: Route) -> ProjectState:
        return self.execute(UpdateRoute(route))

    def remove_route(self, route_id: str) -> ProjectState:
        return self.execute(RemoveRoute(route_id))

    def move_selection(
        self,
        selection: Selection,
        delta_x: float,
        delta_y: float,
        *,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> ProjectState:
        """Move one selected object with one atomic history entry."""

        return self.move_selections((selection,), delta_x, delta_y, symmetry_mode=symmetry_mode)

    def move_selections(
        self,
        selections: Sequence[Selection],
        delta_x: float,
        delta_y: float,
        *,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> ProjectState:
        """Move one or more selected objects together in one atomic Undo step."""

        dx, dy = float(delta_x), float(delta_y)
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            return self.state
        seen: set[Selection] = set()
        commands: list[Command] = []
        manual_ids = {p.prop_id for p in self.draft_state.manual_props}
        props_by_id = {p.prop_id: p for p in self.props_for_edit()}
        for sel in selections:
            if sel in seen:
                continue
            seen.add(sel)
            if sel.kind is SelectionKind.RESOURCE:
                resource = self._resource(sel.object_id)
                commands.append(MoveResource(resource.resource_id, resource.x + dx, resource.y + dy))
            elif sel.kind is SelectionKind.BUILD_PLOT:
                plot = self.build_plot(sel.object_id)
                commands.append(MoveBuildPlot(plot.plot_id, plot.x + dx, plot.y + dy))
            elif sel.kind is SelectionKind.PROP:
                prop = props_by_id.get(sel.object_id)
                if prop is None:
                    continue
                moved = replace(prop, x=prop.x + dx, y=prop.y + dy)
                if prop.prop_id in manual_ids:
                    commands.append(UpdateManualProp(moved))
                elif prop.prop_id.startswith("generated:"):
                    commands.append(SetGeneratedPropOverride(prop.prop_id, moved))
                else:
                    commands.append(UpdateManualProp(moved))
            elif sel.kind is SelectionKind.JUNCTION:
                junction = self._junction(sel.object_id)
                commands.append(MoveJunction(junction.junction_id, junction.x + dx, junction.y + dy))
            elif sel.kind is SelectionKind.BASE:
                faction = Faction(sel.object_id)
                base = self.draft_state.be_base if faction is Faction.BE else self.draft_state.nf_base
                if base is None:
                    raise ValueError(f"base {faction.value} is not configured")
                commands.append(SetBase(Base(faction, base.x + dx, base.y + dy, base.base_height)))
            elif sel.kind is SelectionKind.ROUTE:
                commands.append(MoveRoute(sel.object_id, dx, dy))
            elif sel.kind is SelectionKind.PROP_ZONE:
                zone = next((z for z in self.draft_state.prop_zones if z.zone_id == sel.object_id), None)
                if zone is not None:
                    shifted = replace(zone, points=tuple(Point2D(p.x + dx, p.y + dy) for p in zone.points))
                    commands.append(RemovePropZone(zone.zone_id))
                    commands.append(AddPropZones((shifted,)))
            elif sel.kind is SelectionKind.STRUCTURE:
                struct = next((s for s in self.draft_state.structures if s.structure_id == sel.object_id), None)
                if struct is not None:
                    nx, ny = struct.x + dx, struct.y + dy
                    commands.append(MoveStructure(struct.structure_id, nx, ny))
                    if symmetry_mode is not SymmetryMode.OFF:
                        partners = find_symmetric_structures(
                            self.draft_state.structures, struct.structure_id, symmetry_mode
                        )
                        targets = structure_symmetric_transforms(
                            struct.kind, Point2D(nx, ny), struct.yaw_degrees, symmetry_mode
                        )
                        for partner, (pt, _pyaw, _sub) in zip(partners, targets):
                            partner_sel = Selection.structure(partner.structure_id)
                            if partner_sel in seen:
                                continue
                            seen.add(partner_sel)
                            commands.append(MoveStructure(partner.structure_id, float(pt.x), float(pt.y)))
        if not commands:
            return self.state
        if len(commands) == 1:
            return self.execute(commands[0])
        return self.execute(CompoundCommand(tuple(commands)))

    def rotate_prop_selections(
        self,
        selections: Sequence[Selection],
        delta_yaw_degrees: float,
    ) -> ProjectState:
        """Rotate all selected props by ``delta_yaw_degrees`` in one atomic Undo step."""

        delta = float(delta_yaw_degrees)
        if abs(delta) < 1e-9:
            return self.state
        manual_ids = {p.prop_id for p in self.draft_state.manual_props}
        props_by_id = {p.prop_id: p for p in self.props_for_edit()}
        commands: list[Command] = []
        seen: set[str] = set()
        for sel in selections:
            if sel.kind is not SelectionKind.PROP or sel.object_id in seen:
                continue
            seen.add(sel.object_id)
            prop = props_by_id.get(sel.object_id)
            if prop is None:
                continue
            rotated = replace(prop, yaw_degrees=(prop.yaw_degrees + delta) % 360.0)
            if prop.prop_id in manual_ids:
                commands.append(UpdateManualProp(rotated))
            elif prop.prop_id.startswith("generated:"):
                commands.append(SetGeneratedPropOverride(prop.prop_id, rotated))
        if not commands:
            return self.state
        if len(commands) == 1:
            return self.execute(commands[0])
        return self.execute(CompoundCommand(tuple(commands)))

    def update_prop_selections(
        self,
        selections: Sequence[Selection],
        *,
        kind_id: str | None = None,
        variant: int | None = None,
        yaw_degrees: float | None = None,
        z_offset_hu: float | None = None,
        model_path: str | None = None,
        update_model_path: bool = False,
    ) -> ProjectState:
        """Update attributes on one or more selected props in one atomic Undo step."""

        manual_ids = {p.prop_id for p in self.draft_state.manual_props}
        props_by_id = {p.prop_id: p for p in self.props_for_edit()}
        commands: list[Command] = []
        seen: set[str] = set()
        for sel in selections:
            if sel.kind is not SelectionKind.PROP or sel.object_id in seen:
                continue
            seen.add(sel.object_id)
            prop = props_by_id.get(sel.object_id)
            if prop is None:
                continue
            updated = replace(
                prop,
                kind_id=prop.kind_id if kind_id is None else str(kind_id),
                variant=prop.variant if variant is None else int(variant),
                yaw_degrees=prop.yaw_degrees if yaw_degrees is None else float(yaw_degrees) % 360.0,
                z_offset_hu=prop.z_offset_hu if z_offset_hu is None else float(z_offset_hu),
                model_path=model_path if update_model_path else prop.model_path,
            )
            if updated == prop:
                continue
            if prop.prop_id in manual_ids:
                commands.append(UpdateManualProp(updated))
            elif prop.prop_id.startswith("generated:"):
                commands.append(SetGeneratedPropOverride(prop.prop_id, updated))
        if not commands:
            return self.state
        if len(commands) == 1:
            return self.execute(commands[0])
        return self.execute(CompoundCommand(tuple(commands)))

    def delete_selections(
        self,
        selections: Sequence[Selection],
        *,
        cascade_routes: bool = False,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> ProjectState:
        """Delete multiple selected objects (plus symmetric partners) in one atomic Undo step."""

        commands: list[Command] = []
        seen: set[tuple[SelectionKind, str]] = set()
        manual_ids = {item.prop_id for item in self.draft_state.manual_props}
        for selection in selections:
            if selection.kind is SelectionKind.BASE:
                continue
            partner_ids = self._symmetric_partner_ids(selection, symmetry_mode)
            for oid in (selection.object_id, *partner_ids):
                key = (selection.kind, oid)
                if key in seen:
                    continue
                seen.add(key)
                if selection.kind is SelectionKind.RESOURCE:
                    commands.append(RemoveResource(oid, cascade_routes=cascade_routes))
                elif selection.kind is SelectionKind.BUILD_PLOT:
                    commands.append(RemoveBuildPlot(oid))
                elif selection.kind is SelectionKind.PROP:
                    if oid in manual_ids:
                        commands.append(RemoveManualProp(oid))
                    elif oid.startswith("generated:"):
                        commands.append(SetGeneratedPropOverride(oid, None))
                    else:
                        commands.append(RemoveManualProp(oid))
                elif selection.kind is SelectionKind.PROP_ZONE:
                    commands.append(RemovePropZone(oid))
                elif selection.kind is SelectionKind.STRUCTURE:
                    commands.append(RemoveStructure(oid))
                elif selection.kind is SelectionKind.JUNCTION:
                    commands.append(RemoveJunction(oid, cascade_routes=cascade_routes))
                elif selection.kind is SelectionKind.ROUTE:
                    commands.append(RemoveRoute(oid))
        if not commands:
            return self.state
        if len(commands) == 1:
            return self.execute(commands[0])
        return self.execute(CompoundCommand(tuple(commands)))

    def selection_exists(self, selection: Selection) -> bool:
        """Return True when the object referenced by ``selection`` still exists in the draft state."""

        if selection.kind is SelectionKind.RESOURCE:
            return any(r.resource_id == selection.object_id for r in self.draft_state.resources)
        if selection.kind is SelectionKind.BUILD_PLOT:
            return any(p.plot_id == selection.object_id for p in self.draft_state.build_plots)
        if selection.kind is SelectionKind.JUNCTION:
            return any(j.junction_id == selection.object_id for j in self.draft_state.junctions)
        if selection.kind is SelectionKind.ROUTE:
            return any(r.route_id == selection.object_id for r in self.draft_state.routes)
        if selection.kind is SelectionKind.PROP:
            return any(p.prop_id == selection.object_id for p in self.props_for_edit())
        if selection.kind is SelectionKind.PROP_ZONE:
            return any(z.zone_id == selection.object_id for z in self.draft_state.prop_zones)
        if selection.kind is SelectionKind.STRUCTURE:
            return any(s.structure_id == selection.object_id for s in self.draft_state.structures)
        if selection.kind is SelectionKind.BASE:
            if selection.object_id == Faction.BE.value:
                return self.draft_state.be_base is not None
            if selection.object_id == Faction.NF.value:
                return self.draft_state.nf_base is not None
        return False

    def _symmetric_partner_ids(
        self,
        selection: Selection,
        symmetry_mode: SymmetryMode,
    ) -> tuple[str, ...]:
        """Return distinct mirrored partner IDs for ``selection`` under ``symmetry_mode``."""

        if symmetry_mode is SymmetryMode.OFF:
            return ()
        from core.symmetry import find_symmetric_routes, symmetric_points

        if selection.kind is SelectionKind.ROUTE:
            return tuple(
                r.route_id
                for r in find_symmetric_routes(self.draft_state, selection.object_id, symmetry_mode)
            )

        if selection.kind is SelectionKind.BUILD_PLOT:
            primary = next((p for p in self.draft_state.build_plots if p.plot_id == selection.object_id), None)
            if primary is None:
                return ()
            tol = max(256.0, 0.25 * float(primary.radius_hu))
            tol_sq = tol * tol
            used = {primary.plot_id}
            partners: list[str] = []
            for pt in symmetric_points(Point2D(primary.x, primary.y), symmetry_mode):
                best = min(
                    (
                        p
                        for p in self.draft_state.build_plots
                        if p.plot_id not in used
                        and ((p.x - pt.x) ** 2 + (p.y - pt.y) ** 2) <= tol_sq
                    ),
                    key=lambda p: (
                        (p.x - pt.x) ** 2 + (p.y - pt.y) ** 2,
                        0 if (primary.faction is not None and p.faction is not primary.faction) else 1,
                    ),
                    default=None,
                )
                if best is not None:
                    used.add(best.plot_id)
                    partners.append(best.plot_id)
            return tuple(partners)

        if selection.kind is SelectionKind.RESOURCE:
            primary = next((r for r in self.draft_state.resources if r.resource_id == selection.object_id), None)
            if primary is None:
                return ()
            tol_sq = 256.0 ** 2
            used = {primary.resource_id}
            partners = []
            for pt in symmetric_points(Point2D(primary.x, primary.y), symmetry_mode):
                best = min(
                    (
                        r
                        for r in self.draft_state.resources
                        if r.resource_id not in used
                        and ((r.x - pt.x) ** 2 + (r.y - pt.y) ** 2) <= tol_sq
                    ),
                    key=lambda r: (r.x - pt.x) ** 2 + (r.y - pt.y) ** 2,
                    default=None,
                )
                if best is not None:
                    used.add(best.resource_id)
                    partners.append(best.resource_id)
            return tuple(partners)

        if selection.kind is SelectionKind.JUNCTION:
            primary = next((j for j in self.draft_state.junctions if j.junction_id == selection.object_id), None)
            if primary is None:
                return ()
            tol_sq = 256.0 ** 2
            used = {primary.junction_id}
            partners = []
            for pt in symmetric_points(Point2D(primary.x, primary.y), symmetry_mode):
                best = min(
                    (
                        j
                        for j in self.draft_state.junctions
                        if j.junction_id not in used
                        and ((j.x - pt.x) ** 2 + (j.y - pt.y) ** 2) <= tol_sq
                    ),
                    key=lambda j: (j.x - pt.x) ** 2 + (j.y - pt.y) ** 2,
                    default=None,
                )
                if best is not None:
                    used.add(best.junction_id)
                    partners.append(best.junction_id)
            return tuple(partners)

        if selection.kind is SelectionKind.PROP:
            is_manual = any(p.prop_id == selection.object_id for p in self.draft_state.manual_props)
            pool = self.draft_state.manual_props if is_manual else self.props_for_edit()
            primary = next((p for p in pool if p.prop_id == selection.object_id), None)
            if primary is None:
                return ()
            tol_sq = 256.0 ** 2
            used = {primary.prop_id}
            partners = []
            for pt in symmetric_points(Point2D(primary.x, primary.y), symmetry_mode):
                best = min(
                    (
                        p
                        for p in pool
                        if p.prop_id not in used
                        and ((p.x - pt.x) ** 2 + (p.y - pt.y) ** 2) <= tol_sq
                        and (is_manual or p.prop_id.startswith("generated:"))
                    ),
                    key=lambda p: (
                        0 if p.kind_id == primary.kind_id else 1,
                        (p.x - pt.x) ** 2 + (p.y - pt.y) ** 2,
                    ),
                    default=None,
                )
                if best is not None:
                    used.add(best.prop_id)
                    partners.append(best.prop_id)
            return tuple(partners)

        if selection.kind is SelectionKind.PROP_ZONE:
            primary = next((z for z in self.draft_state.prop_zones if z.zone_id == selection.object_id), None)
            if primary is None or not primary.points:
                return ()
            cx = sum(p.x for p in primary.points) / len(primary.points)
            cy = sum(p.y for p in primary.points) / len(primary.points)
            tol_sq = 512.0 ** 2
            used = {primary.zone_id}
            partners = []
            for pt in symmetric_points(Point2D(cx, cy), symmetry_mode):
                best = min(
                    (
                        z
                        for z in self.draft_state.prop_zones
                        if z.zone_id not in used
                        and z.kind is primary.kind
                        and z.points
                        and ((sum(p.x for p in z.points) / len(z.points) - pt.x) ** 2
                             + (sum(p.y for p in z.points) / len(z.points) - pt.y) ** 2) <= tol_sq
                    ),
                    key=lambda z: (
                        (sum(p.x for p in z.points) / len(z.points) - pt.x) ** 2
                        + (sum(p.y for p in z.points) / len(z.points) - pt.y) ** 2
                    ),
                    default=None,
                )
                if best is not None:
                    used.add(best.zone_id)
                    partners.append(best.zone_id)
            return tuple(partners)

        if selection.kind is SelectionKind.STRUCTURE:
            partners = find_symmetric_structures(
                self.draft_state.structures, selection.object_id, symmetry_mode
            )
            return tuple(item.structure_id for item in partners)

        return ()

    def attached_routes_for_selection(
        self,
        selection: Selection,
        *,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> tuple[Route, ...]:
        """Return all routes attached to a resource or junction selection (plus symmetric partners)."""

        partner_ids = self._symmetric_partner_ids(selection, symmetry_mode)
        all_ids = (selection.object_id, *partner_ids)
        if selection.kind is SelectionKind.RESOURCE:
            endpoints = {RouteEndpoint.resource(oid) for oid in all_ids}
        elif selection.kind is SelectionKind.JUNCTION:
            endpoints = {RouteEndpoint.junction(oid) for oid in all_ids}
        else:
            return ()
        seen: set[str] = set()
        result: list[Route] = []
        for route in self.draft_state.routes:
            if (route.start_endpoint in endpoints or route.end_endpoint in endpoints) and route.route_id not in seen:
                seen.add(route.route_id)
                result.append(route)
        return tuple(result)

    def _clamp_world_xy(self, x: float, y: float) -> tuple[float, float]:
        half_w = self.draft_state.map_width_hu / 2.0 - 64.0
        half_h = self.draft_state.map_height_hu / 2.0 - 64.0
        return (max(-half_w, min(half_w, float(x))), max(-half_h, min(half_h, float(y))))

    def _offset_clone_xy(self, x: float, y: float, step_hu: float) -> tuple[float, float]:
        half_w = self.draft_state.map_width_hu / 2.0 - 64.0
        half_h = self.draft_state.map_height_hu / 2.0 - 64.0
        nx = x + step_hu if (x + step_hu) <= half_w else (x - step_hu)
        ny = y - step_hu if (y - step_hu) >= -half_h else (y + step_hu)
        return self._clamp_world_xy(nx, ny)

    def duplicate_selections(
        self,
        selections: Sequence[Selection],
        *,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> tuple[Selection, ...]:
        """Duplicate selected object(s) (and symmetric partners when active) in 1 atomic Undo step."""

        from core.symmetry import symmetric_points, symmetric_polylines, symmetric_transforms
        from core.symmetry.geometry import _mirror_faction_for_mode, transform_point

        state = self.draft_state
        commands: list[Command] = []
        created_sels: list[Selection] = []
        used_res = {r.resource_id for r in state.resources}
        used_junc = {j.junction_id for j in state.junctions}
        used_plot = {p.plot_id for p in state.build_plots}
        used_prop = {p.prop_id for p in state.manual_props}
        used_zone = {z.zone_id for z in state.prop_zones}
        used_struct = {s.structure_id for s in state.structures}
        used_route = {r.route_id for r in state.routes}
        props_by_id = {p.prop_id: p for p in self.props_for_edit()}
        seen: set[Selection] = set()
        sub_modes = (
            (SymmetryMode.MIRROR_X, SymmetryMode.MIRROR_Y, SymmetryMode.POINT_180)
            if symmetry_mode is SymmetryMode.QUAD_XY
            else (() if symmetry_mode is SymmetryMode.OFF else (symmetry_mode,))
        )

        for sel in selections:
            if sel in seen or sel.kind is SelectionKind.BASE:
                continue
            seen.add(sel)
            if sel.kind is SelectionKind.RESOURCE:
                src = next((r for r in state.resources if r.resource_id == sel.object_id), None)
                if src is None:
                    continue
                nx, ny = self._offset_clone_xy(src.x, src.y, 384.0)
                rid = self._next_id("resource", used_res)
                used_res.add(rid)
                commands.append(AddResource(replace(src, resource_id=rid, x=nx, y=ny)))
                created_sels.append(Selection.resource(rid))
                for mp in symmetric_points(Point2D(nx, ny), symmetry_mode):
                    mx, my = self._clamp_world_xy(mp.x, mp.y)
                    mid = self._next_id("resource", used_res)
                    used_res.add(mid)
                    commands.append(AddResource(replace(src, resource_id=mid, x=mx, y=my)))
            elif sel.kind is SelectionKind.JUNCTION:
                src = next((j for j in state.junctions if j.junction_id == sel.object_id), None)
                if src is None:
                    continue
                nx, ny = self._offset_clone_xy(src.x, src.y, 384.0)
                jid = self._next_id("junction", used_junc)
                used_junc.add(jid)
                commands.append(AddJunction(replace(src, junction_id=jid, x=nx, y=ny)))
                created_sels.append(Selection.junction(jid))
                for mp in symmetric_points(Point2D(nx, ny), symmetry_mode):
                    mx, my = self._clamp_world_xy(mp.x, mp.y)
                    mid = self._next_id("junction", used_junc)
                    used_junc.add(mid)
                    commands.append(AddJunction(replace(src, junction_id=mid, x=mx, y=my)))
            elif sel.kind is SelectionKind.BUILD_PLOT:
                src = next((p for p in state.build_plots if p.plot_id == sel.object_id), None)
                if src is None:
                    continue
                nx, ny = self._offset_clone_xy(src.x, src.y, 512.0)
                pid = self._next_id("plot", used_plot)
                used_plot.add(pid)
                commands.append(AddBuildPlot(replace(src, plot_id=pid, x=nx, y=ny)))
                created_sels.append(Selection.build_plot(pid))
                for sm in sub_modes:
                    tp = transform_point(Point2D(nx, ny), sm)
                    if (tp.x - nx) ** 2 + (tp.y - ny) ** 2 <= 64.0 ** 2:
                        continue
                    mx, my = self._clamp_world_xy(tp.x, tp.y)
                    mpid = self._next_id("plot", used_plot)
                    used_plot.add(mpid)
                    mfac = _mirror_faction_for_mode(src.faction, sm, state.be_base, state.nf_base)
                    commands.append(AddBuildPlot(replace(src, plot_id=mpid, x=mx, y=my, faction=mfac)))
            elif sel.kind is SelectionKind.PROP:
                src = props_by_id.get(sel.object_id)
                if src is None:
                    continue
                nx, ny = self._offset_clone_xy(src.x, src.y, 256.0)
                pid = self._next_id("prop", used_prop)
                used_prop.add(pid)
                batch = [replace(src, prop_id=pid, x=nx, y=ny)]
                created_sels.append(Selection.prop(pid))
                for mp, myaw in symmetric_transforms(Point2D(nx, ny), src.yaw_degrees, symmetry_mode):
                    mx, my = self._clamp_world_xy(mp.x, mp.y)
                    mpid = self._next_id("prop", used_prop)
                    used_prop.add(mpid)
                    batch.append(replace(src, prop_id=mpid, x=mx, y=my, yaw_degrees=float(myaw) % 360.0))
                commands.append(AddManualProps(tuple(batch)))
            elif sel.kind is SelectionKind.PROP_ZONE:
                src = next((z for z in state.prop_zones if z.zone_id == sel.object_id), None)
                if src is None or len(src.points) < 3:
                    continue
                cx = sum(p.x for p in src.points) / len(src.points)
                cy = sum(p.y for p in src.points) / len(src.points)
                tx, ty = self._offset_clone_xy(cx, cy, 384.0)
                dx, dy = tx - cx, ty - cy
                pts = tuple(Point2D(*self._clamp_world_xy(p.x + dx, p.y + dy)) for p in src.points)
                zid = self._next_id("zone", used_zone)
                used_zone.add(zid)
                zbatch = [replace(src, zone_id=zid, points=pts, seed_offset=int(src.seed_offset) + 1)]
                created_sels.append(Selection.prop_zone(zid))
                for idx_m, mpoly in enumerate(symmetric_polylines(pts, symmetry_mode), start=1):
                    mpts = tuple(Point2D(*self._clamp_world_xy(p.x, p.y)) for p in mpoly)
                    mzid = self._next_id("zone", used_zone)
                    used_zone.add(mzid)
                    zbatch.append(replace(src, zone_id=mzid, points=mpts, seed_offset=int(src.seed_offset) + 1 + idx_m))
                commands.append(AddPropZones(tuple(zbatch)))
            elif sel.kind is SelectionKind.STRUCTURE:
                src = next((s for s in state.structures if s.structure_id == sel.object_id), None)
                if src is None:
                    continue
                nx, ny = self._offset_clone_xy(src.x, src.y, 384.0)
                sid = self._next_id("struct", used_struct)
                primary = replace(src, structure_id=sid, x=nx, y=ny)
                placed = mirror_structures(
                    primary,
                    symmetry_mode,
                    existing_ids=tuple(used_struct),
                    be_base=state.be_base,
                    nf_base=state.nf_base,
                )
                for item in placed:
                    used_struct.add(item.structure_id)
                commands.append(AddStructures(placed))
                created_sels.append(Selection.structure(sid))
            elif sel.kind is SelectionKind.ROUTE:
                src = next((r for r in state.routes if r.route_id == sel.object_id), None)
                if src is None or len(src.points) < 2:
                    continue
                cx = sum(p.x for p in src.points) / len(src.points)
                cy = sum(p.y for p in src.points) / len(src.points)
                tx, ty = self._offset_clone_xy(cx, cy, 384.0)
                dx, dy = tx - cx, ty - cy
                pts = tuple(Point2D(*self._clamp_world_xy(p.x + dx, p.y + dy)) for p in src.points)
                cps = (
                    tuple(Point2D(*self._clamp_world_xy(p.x + dx, p.y + dy)) for p in src.control_points)
                    if src.control_points is not None
                    else None
                )
                rid = self._next_id("route", used_route)
                used_route.add(rid)
                commands.append(
                    AddRoute(
                        replace(
                            src,
                            route_id=rid,
                            points=pts,
                            control_points=cps,
                            start_endpoint=None,
                            end_endpoint=None,
                        )
                    )
                )
                created_sels.append(Selection.route(rid))

        if not commands:
            return ()
        self.execute(commands[0] if len(commands) == 1 else CompoundCommand(tuple(commands)))
        return tuple(created_sels)

    def mirror_selections(
        self,
        selections: Sequence[Selection],
        *,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> MirrorSelectionResult:
        """Mirror or sync selected object(s) onto their symmetric counterpart(s) in 1 atomic Undo step."""

        from core.symmetry import find_symmetric_routes, symmetric_polylines, symmetric_transforms
        from core.symmetry.geometry import _mirror_faction_for_mode, transform_point

        state = self.draft_state
        mode = symmetry_mode if symmetry_mode is not SymmetryMode.OFF else resolve_symmetry_mode(state, SymmetryMode.OFF)
        sub_modes = (
            (SymmetryMode.MIRROR_X, SymmetryMode.MIRROR_Y, SymmetryMode.POINT_180)
            if mode is SymmetryMode.QUAD_XY
            else (mode,)
        )
        commands: list[Command] = []
        created = 0
        synced = 0
        used_res = {r.resource_id for r in state.resources}
        used_junc = {j.junction_id for j in state.junctions}
        used_plot = {p.plot_id for p in state.build_plots}
        used_prop = {p.prop_id for p in state.manual_props}
        used_zone = {z.zone_id for z in state.prop_zones}
        used_struct = {s.structure_id for s in state.structures}
        used_route = {r.route_id for r in state.routes}
        props_by_id = {p.prop_id: p for p in self.props_for_edit()}
        seen: set[Selection] = set()

        for sel in selections:
            if sel in seen:
                continue
            seen.add(sel)
            if sel.kind is SelectionKind.BASE:
                fac = Faction(sel.object_id)
                src = state.be_base if fac is Faction.BE else state.nf_base
                if src is None:
                    continue
                other_fac = Faction.NF if fac is Faction.BE else Faction.BE
                other = state.nf_base if other_fac is Faction.NF else state.be_base
                base_mode = SymmetryMode.POINT_180 if mode is SymmetryMode.QUAD_XY else mode
                tp = transform_point(Point2D(src.x, src.y), base_mode)
                mx, my = self._clamp_world_xy(tp.x, tp.y)
                if other is None or abs(other.x - mx) > 1.0 or abs(other.y - my) > 1.0 or abs(other.base_height - src.base_height) > 1e-3:
                    commands.append(SetBase(Base(other_fac, mx, my, base_height=src.base_height)))
                    created += 1 if other is None else 0
                    synced += 0 if other is None else 1
            elif sel.kind is SelectionKind.RESOURCE:
                src = next((r for r in state.resources if r.resource_id == sel.object_id), None)
                if src is None:
                    continue
                matched = {src.resource_id}
                for sm in sub_modes:
                    tp = transform_point(Point2D(src.x, src.y), sm)
                    if (tp.x - src.x) ** 2 + (tp.y - src.y) ** 2 <= 64.0 ** 2:
                        continue
                    mx, my = self._clamp_world_xy(tp.x, tp.y)
                    partner = min(
                        (r for r in state.resources if r.resource_id not in matched and ((r.x - mx) ** 2 + (r.y - my) ** 2) <= 384.0 ** 2),
                        key=lambda r: (r.x - mx) ** 2 + (r.y - my) ** 2,
                        default=None,
                    )
                    if partner is not None:
                        matched.add(partner.resource_id)
                        commands.append(MoveResource(partner.resource_id, mx, my))
                        commands.append(
                            UpdateResource(
                                partner.resource_id,
                                value_multiplier=src.value_multiplier,
                                barracks_spot=src.barracks_spot,
                                base_height=src.base_height,
                            )
                        )
                        synced += 1
                    else:
                        rid = self._next_id("resource", used_res)
                        used_res.add(rid)
                        commands.append(AddResource(replace(src, resource_id=rid, x=mx, y=my)))
                        created += 1
            elif sel.kind is SelectionKind.JUNCTION:
                src = next((j for j in state.junctions if j.junction_id == sel.object_id), None)
                if src is None:
                    continue
                matched = {src.junction_id}
                for sm in sub_modes:
                    tp = transform_point(Point2D(src.x, src.y), sm)
                    if (tp.x - src.x) ** 2 + (tp.y - src.y) ** 2 <= 64.0 ** 2:
                        continue
                    mx, my = self._clamp_world_xy(tp.x, tp.y)
                    partner = min(
                        (j for j in state.junctions if j.junction_id not in matched and ((j.x - mx) ** 2 + (j.y - my) ** 2) <= 384.0 ** 2),
                        key=lambda j: (j.x - mx) ** 2 + (j.y - my) ** 2,
                        default=None,
                    )
                    if partner is not None:
                        matched.add(partner.junction_id)
                        commands.append(MoveJunction(partner.junction_id, mx, my))
                        commands.append(
                            UpdateJunction(
                                partner.junction_id,
                                base_height=src.base_height,
                                radius=src.radius,
                                clear_radius=(src.radius is None),
                                height_variation=src.height_variation,
                                prop_tree_multiplier=src.prop_tree_multiplier,
                                prop_rock_multiplier=src.prop_rock_multiplier,
                                prop_bush_multiplier=src.prop_bush_multiplier,
                                floor_undulation_hu=src.floor_undulation_hu,
                                clear_floor_undulation=(src.floor_undulation_hu is None),
                            )
                        )
                        synced += 1
                    else:
                        jid = self._next_id("junction", used_junc)
                        used_junc.add(jid)
                        commands.append(AddJunction(replace(src, junction_id=jid, x=mx, y=my)))
                        created += 1
            elif sel.kind is SelectionKind.BUILD_PLOT:
                src = next((p for p in state.build_plots if p.plot_id == sel.object_id), None)
                if src is None:
                    continue
                matched = {src.plot_id}
                tol_sq = max(384.0, 0.35 * float(src.radius_hu)) ** 2
                for sm in sub_modes:
                    tp = transform_point(Point2D(src.x, src.y), sm)
                    if (tp.x - src.x) ** 2 + (tp.y - src.y) ** 2 <= 64.0 ** 2:
                        continue
                    mx, my = self._clamp_world_xy(tp.x, tp.y)
                    mfac = _mirror_faction_for_mode(src.faction, sm, state.be_base, state.nf_base)
                    partner = min(
                        (p for p in state.build_plots if p.plot_id not in matched and ((p.x - mx) ** 2 + (p.y - my) ** 2) <= tol_sq),
                        key=lambda p: (p.x - mx) ** 2 + (p.y - my) ** 2,
                        default=None,
                    )
                    if partner is not None:
                        matched.add(partner.plot_id)
                        commands.append(MoveBuildPlot(partner.plot_id, mx, my))
                        commands.append(
                            UpdateBuildPlot(
                                partner.plot_id,
                                radius_hu=src.radius_hu,
                                faction=mfac,
                                clear_faction=(mfac is None),
                            )
                        )
                        synced += 1
                    else:
                        pid = self._next_id("plot", used_plot)
                        used_plot.add(pid)
                        commands.append(AddBuildPlot(BuildPlot(pid, mx, my, src.radius_hu, mfac)))
                        created += 1
            elif sel.kind is SelectionKind.PROP:
                src = props_by_id.get(sel.object_id)
                if src is None:
                    continue
                matched = {src.prop_id}
                add_batch: list[ManualProp] = []
                for mp, myaw in symmetric_transforms(Point2D(src.x, src.y), src.yaw_degrees, mode):
                    mx, my = self._clamp_world_xy(mp.x, mp.y)
                    partner = min(
                        (p for p in state.manual_props if p.prop_id not in matched and ((p.x - mx) ** 2 + (p.y - my) ** 2) <= 256.0 ** 2),
                        key=lambda p: (p.x - mx) ** 2 + (p.y - my) ** 2,
                        default=None,
                    )
                    if partner is not None:
                        matched.add(partner.prop_id)
                        commands.append(
                            UpdateManualProp(
                                replace(
                                    src,
                                    prop_id=partner.prop_id,
                                    x=mx,
                                    y=my,
                                    yaw_degrees=float(myaw) % 360.0,
                                )
                            )
                        )
                        synced += 1
                    else:
                        pid = self._next_id("prop", used_prop)
                        used_prop.add(pid)
                        add_batch.append(replace(src, prop_id=pid, x=mx, y=my, yaw_degrees=float(myaw) % 360.0))
                        created += 1
                if add_batch:
                    commands.append(AddManualProps(tuple(add_batch)))
            elif sel.kind is SelectionKind.PROP_ZONE:
                src = next((z for z in state.prop_zones if z.zone_id == sel.object_id), None)
                if src is None or len(src.points) < 3:
                    continue
                matched = {src.zone_id}
                add_zones: list[PropZone] = []
                for idx_m, mpoly in enumerate(symmetric_polylines(src.points, mode), start=1):
                    mpts = tuple(Point2D(*self._clamp_world_xy(p.x, p.y)) for p in mpoly)
                    mcx = sum(p.x for p in mpts) / len(mpts)
                    mcy = sum(p.y for p in mpts) / len(mpts)
                    partner = min(
                        (
                            z
                            for z in state.prop_zones
                            if z.zone_id not in matched
                            and z.points
                            and ((sum(p.x for p in z.points) / len(z.points) - mcx) ** 2 + (sum(p.y for p in z.points) / len(z.points) - mcy) ** 2) <= 512.0 ** 2
                        ),
                        key=lambda z: (sum(p.x for p in z.points) / len(z.points) - mcx) ** 2 + (sum(p.y for p in z.points) / len(z.points) - mcy) ** 2,
                        default=None,
                    )
                    if partner is not None:
                        matched.add(partner.zone_id)
                        commands.append(
                            UpdatePropZone(
                                partner.zone_id,
                                kind=src.kind,
                                density=src.density,
                                mix=src.mix,
                                clear_mix=(not src.mix),
                                points=mpts,
                            )
                        )
                        synced += 1
                    else:
                        zid = self._next_id("zone", used_zone)
                        used_zone.add(zid)
                        add_zones.append(replace(src, zone_id=zid, points=mpts, seed_offset=int(src.seed_offset) + idx_m))
                        created += 1
                if add_zones:
                    commands.append(AddPropZones(tuple(add_zones)))
            elif sel.kind is SelectionKind.STRUCTURE:
                src = next((s for s in state.structures if s.structure_id == sel.object_id), None)
                if src is None:
                    continue
                matched = {src.structure_id}
                add_structs: list[StructurePrefab] = []
                for pt, pyaw, sub in structure_symmetric_transforms(src.kind, Point2D(src.x, src.y), src.yaw_degrees, mode):
                    mx, my = self._clamp_world_xy(pt.x, pt.y)
                    mfac = _mirror_faction_for_mode(src.faction, sub, state.be_base, state.nf_base)
                    partner = min(
                        (
                            s
                            for s in state.structures
                            if s.structure_id not in matched
                            and s.kind is src.kind
                            and ((s.x - mx) ** 2 + (s.y - my) ** 2) <= 512.0 ** 2
                        ),
                        key=lambda s: (s.x - mx) ** 2 + (s.y - my) ** 2,
                        default=None,
                    )
                    if partner is not None:
                        matched.add(partner.structure_id)
                        commands.append(
                            UpdateStructure(
                                replace(
                                    src,
                                    structure_id=partner.structure_id,
                                    x=mx,
                                    y=my,
                                    yaw_degrees=float(pyaw) % 360.0,
                                    faction=mfac,
                                )
                            )
                        )
                        synced += 1
                    else:
                        sid = self._next_id("struct", used_struct)
                        used_struct.add(sid)
                        add_structs.append(
                            replace(src, structure_id=sid, x=mx, y=my, yaw_degrees=float(pyaw) % 360.0, faction=mfac)
                        )
                        created += 1
                if add_structs:
                    commands.append(AddStructures(tuple(add_structs)))
            elif sel.kind is SelectionKind.ROUTE:
                src = next((r for r in state.routes if r.route_id == sel.object_id), None)
                if src is None or len(src.points) < 2:
                    continue
                partners = list(find_symmetric_routes(state, src.route_id, mode))
                mirrored_polys = symmetric_polylines(src.points, mode)
                mirrored_cps = (
                    symmetric_polylines(src.control_points, mode)
                    if src.control_points is not None
                    else (None,) * len(mirrored_polys)
                )
                for idx_m, mpoly in enumerate(mirrored_polys):
                    mpts = tuple(Point2D(*self._clamp_world_xy(p.x, p.y)) for p in mpoly)
                    mcps = (
                        tuple(Point2D(*self._clamp_world_xy(p.x, p.y)) for p in mirrored_cps[idx_m])
                        if idx_m < len(mirrored_cps) and mirrored_cps[idx_m] is not None
                        else None
                    )
                    if idx_m < len(partners):
                        partner = partners[idx_m]
                        commands.append(
                            UpdateRoute(
                                replace(
                                    partner,
                                    route_type=src.route_type,
                                    width_hu=src.width_hu,
                                    height_variation=src.height_variation,
                                    prop_tree_multiplier=src.prop_tree_multiplier,
                                    prop_rock_multiplier=src.prop_rock_multiplier,
                                    prop_bush_multiplier=src.prop_bush_multiplier,
                                    floor_undulation_hu=src.floor_undulation_hu,
                                )
                            )
                        )
                        synced += 1
                    else:
                        rid = self._next_id("route", used_route)
                        used_route.add(rid)
                        commands.append(
                            AddRoute(
                                replace(
                                    src,
                                    route_id=rid,
                                    points=mpts,
                                    control_points=mcps,
                                    start_endpoint=None,
                                    end_endpoint=None,
                                )
                            )
                        )
                        created += 1

        if commands:
            self.execute(commands[0] if len(commands) == 1 else CompoundCommand(tuple(commands)))
        return MirrorSelectionResult(mode=mode, created=created, synced=synced)

    def delete_selection(
        self,
        selection: Selection,
        *,
        cascade_routes: bool = False,
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    ) -> ProjectState:
        partner_ids = self._symmetric_partner_ids(selection, symmetry_mode)
        all_ids = (selection.object_id, *partner_ids)
        if selection.kind is SelectionKind.RESOURCE:
            commands: tuple[Command, ...] = tuple(
                RemoveResource(rid, cascade_routes=cascade_routes) for rid in all_ids
            )
        elif selection.kind is SelectionKind.BUILD_PLOT:
            commands = tuple(RemoveBuildPlot(pid) for pid in all_ids)
        elif selection.kind is SelectionKind.PROP:
            manual_ids = {item.prop_id for item in self.draft_state.manual_props}
            cmd_list: list[Command] = []
            for pid in all_ids:
                if pid in manual_ids:
                    cmd_list.append(RemoveManualProp(pid))
                elif pid.startswith("generated:"):
                    self.prop(pid)
                    cmd_list.append(SetGeneratedPropOverride(pid, None))
                else:
                    cmd_list.append(RemoveManualProp(pid))
            commands = tuple(cmd_list)
        elif selection.kind is SelectionKind.PROP_ZONE:
            commands = tuple(RemovePropZone(zid) for zid in all_ids)
        elif selection.kind is SelectionKind.STRUCTURE:
            commands = tuple(RemoveStructure(sid) for sid in all_ids)
        elif selection.kind is SelectionKind.JUNCTION:
            commands = tuple(
                RemoveJunction(jid, cascade_routes=cascade_routes) for jid in all_ids
            )
        elif selection.kind is SelectionKind.ROUTE:
            commands = tuple(RemoveRoute(rid) for rid in all_ids)
        else:
            raise ValueError("bases cannot be deleted in Phase 3")
        if len(commands) == 1:
            return self.execute(commands[0])
        return self.execute(CompoundCommand(commands))

    def build_plot(self, plot_id: str) -> BuildPlot:
        return next(plot for plot in self.draft_state.build_plots if plot.plot_id == plot_id)

    def route(self, route_id: str) -> Route:
        return next(route for route in self.draft_state.routes if route.route_id == route_id)

    def _resource(self, resource_id: str) -> Resource:
        return next(resource for resource in self.draft_state.resources if resource.resource_id == resource_id)

    def _junction(self, junction_id: str) -> Junction:
        return next(junction for junction in self.draft_state.junctions if junction.junction_id == junction_id)

    @staticmethod
    def _next_id(prefix: str, existing_ids: Iterable[str]) -> str:
        existing = set(existing_ids)
        index = 1
        while f"{prefix}-{index}" in existing:
            index += 1
        return f"{prefix}-{index}"
