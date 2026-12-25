"""Revision-keyed cache for derived layout, terrain, minimap, sightline, and prop views.

All mutable view caches that previously lived directly on :class:`ProjectController`
are isolated here behind explicit ``state_revision`` and ``generation_revision``
keys.  Every history transition (command execution, undo, redo, async terrain
attachment, project open/new) synchronizes or resets this cache atomically so
undo/redo never serves stale derived data.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from typing import Callable, TypeVar

from core import (
    CoreError,
    LayoutAnalysisResult,
    ManualProp,
    MinimapResult,
    MinimapSettings,
    ProjectState,
    STRUCTURE_KEEP_CLEAR_MARGIN_HU,
    TerrainAnalysisResult,
    TerrainResult,
    analyze_layout,
    analyze_terrain,
    apply_prop_zones_and_erases,
    point_inside_structure_footprint,
    render_minimap,
)
from core.layout import decode_prop_model_ref, encode_prop_model_ref
from core.analysis.sightlines import SightlineResult, analyze_sightlines
from core.props import (
    PropPlacement,
    PropSettings,
    filter_procedural_props_by_allowed_models,
    filter_props_after_sculpt,
    manual_prop_placements,
    propose_props,
)
from source.skybox_assets import gui_starter_profile


_K = TypeVar("_K")
_V = TypeVar("_V")

_MAX_STATE_CACHE_ENTRIES = 32
_MAX_TERRAIN_CACHE_ENTRIES = 16


def _lru_get(store: OrderedDict[_K, _V], key: _K) -> _V | None:
    if key not in store:
        return None
    store.move_to_end(key)
    return store[key]


def _lru_put(store: OrderedDict[_K, _V], key: _K, value: _V, *, max_entries: int) -> None:
    store[key] = value
    store.move_to_end(key)
    while len(store) > max_entries:
        store.popitem(last=False)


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
        model_path=encode_prop_model_ref(prop.model_path, prop.model_id),
        scale=float(prop.scale),
    )


def _placement_to_manual(p: PropPlacement) -> ManualProp:
    decoded_path, decoded_id = decode_prop_model_ref(p.model_path)
    return ManualProp(
        p.placement_id,
        p.kind_id,
        p.x,
        p.y,
        p.yaw_degrees,
        p.variant,
        p.z_offset_hu,
        model_path=decoded_path,
        model_id=decoded_id,
        scale=float(p.scale),
    )


def merge_prop_placements(
    base_placements: tuple[PropPlacement, ...],
    state: ProjectState,
    terrain: TerrainResult | None = None,
) -> tuple[PropPlacement, ...]:
    """Merge procedural base props with zones, erases, structure keep-clear, overrides, and manual props."""

    effective = state.terrain_result if state.terrain_result is not None else terrain
    field = None
    if effective is not None:
        hf = effective.heightfield
        if (
            abs(hf.world_width_hu - state.map_width_hu) < 1e-3
            and abs(hf.world_height_hu - state.map_height_hu) < 1e-3
        ):
            field = hf
    zoned = apply_prop_zones_and_erases(state, field, base_placements)
    if state.structures and zoned:
        zoned = tuple(
            placement
            for placement in zoned
            if not any(
                point_inside_structure_footprint(
                    structure,
                    placement.x,
                    placement.y,
                    margin_hu=STRUCTURE_KEEP_CLEAR_MARGIN_HU,
                )
                for structure in state.structures
            )
        )
    zoned = filter_procedural_props_by_allowed_models(state, zoned)
    overrides = {item.source_id: item.replacement for item in state.generated_prop_overrides}
    promoted = tuple(_manual_to_placement(prop) for prop in overrides.values() if prop is not None)
    return (
        tuple(placement for placement in zoned if placement.placement_id not in overrides)
        + promoted
        + manual_prop_placements(state)
    )


class DerivedViewCache:
    """Revision-keyed derived view cache for one procedural editor session."""

    def __init__(self) -> None:
        self._layout_entries: OrderedDict[int, tuple[ProjectState, LayoutAnalysisResult]] = OrderedDict()
        self._terrain_analysis_entries: OrderedDict[
            tuple[object, ...], tuple[TerrainResult, TerrainAnalysisResult]
        ] = OrderedDict()
        self._minimap_entries: OrderedDict[
            tuple[object, ...], tuple[TerrainResult, MinimapResult]
        ] = OrderedDict()
        self._sightlines_entries: OrderedDict[
            tuple[object, ...], tuple[TerrainResult, SightlineResult | None, str | None]
        ] = OrderedDict()
        self._base_props_entries: OrderedDict[
            tuple[object, ...], tuple[TerrainResult, tuple[PropPlacement, ...]]
        ] = OrderedDict()
        self._unsculpted_base_props_entries: OrderedDict[
            tuple[object, ...], tuple[object, tuple[PropPlacement, ...]]
        ] = OrderedDict()
        self._prop_placements_entries: OrderedDict[
            tuple[object, ...],
            tuple[ProjectState, TerrainResult | None, tuple[PropPlacement, ...], tuple[PropPlacement, ...]],
        ] = OrderedDict()
        self._props_for_edit_entries: OrderedDict[
            tuple[object, ...],
            tuple[ProjectState, tuple[PropPlacement, ...], tuple[ManualProp, ...]],
        ] = OrderedDict()

        self._layout_analysis: LayoutAnalysisResult | None = None
        self._terrain_analysis: TerrainAnalysisResult | None = None
        self._terrain_analysis_error: str | None = None
        self._minimap_result: MinimapResult | None = None
        self._minimap_error: str | None = None
        self._sightlines: SightlineResult | None = None
        self._sightlines_error: str | None = None
        self._views_pending: bool = False
        self._views_pending_reason: str | None = None

        # Retained preview terrain keeps 2D/3D viewports alive while a newer
        # generation_inputs revision is waiting for background regeneration.
        self._retained_terrain: TerrainResult | None = None
        self._retained_generation_revision: int | None = None
        self._retained_base_prop_inputs: tuple[object, ...] | None = None

    # ------------------------------------------------------------------ keys
    @staticmethod
    def terrain_analysis_inputs(state: ProjectState) -> tuple[object, ...]:
        return (
            state.map_width_hu,
            state.map_height_hu,
            state.terrain_analysis_settings,
            state.be_base,
            state.nf_base,
            state.resources,
            state.routes,
        )

    @staticmethod
    def minimap_inputs(state: ProjectState) -> tuple[object, ...]:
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
    def sightline_inputs(state: ProjectState) -> tuple[object, ...]:
        return (
            state.map_width_hu,
            state.map_height_hu,
            state.be_base,
            state.nf_base,
            state.resources,
            state.routes,
        )

    @staticmethod
    def base_prop_inputs(state: ProjectState) -> tuple[object, ...]:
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

    @staticmethod
    def unsculpted_base_prop_inputs(state: ProjectState) -> tuple[object, ...]:
        profile = gui_starter_profile(state)
        return (
            state.map_width_hu,
            state.map_height_hu,
            state.seed,
            replace(state.terrain_settings, sculpt_strokes=()),
            float(profile.prop_density),
            int(profile.prop_seed_offset),
            state.be_base,
            state.nf_base,
            state.resources,
            state.routes,
            state.build_plots,
            state.junctions,
        )

    @staticmethod
    def _unsculpted_prop_cache_key(
        state: ProjectState,
        terrain: TerrainResult,
    ) -> tuple[object, tuple[object, ...]]:
        hf = terrain.heightfield
        base_arr = hf.unsculpted_values if hf.unsculpted_values is not None else hf.values
        u_key = (
            id(base_arr),
            hf.world_width_hu,
            hf.world_height_hu,
            hf.grid_width,
            hf.grid_height,
            hf.origin_x_hu,
            hf.origin_y_hu,
            terrain.water_level_hu,
            DerivedViewCache.unsculpted_base_prop_inputs(state),
        )
        return base_arr, u_key

    # ------------------------------------------------------------------ properties
    @property
    def layout_analysis(self) -> LayoutAnalysisResult:
        if self._layout_analysis is None:
            raise RuntimeError("DerivedViewCache.sync must be called before reading layout_analysis")
        return self._layout_analysis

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
    def minimap_error(self) -> str | None:
        return self._minimap_error

    @property
    def sightlines(self) -> SightlineResult | None:
        return self._sightlines

    @property
    def sightlines_error(self) -> str | None:
        return self._sightlines_error

    @property
    def retained_terrain(self) -> TerrainResult | None:
        return self._retained_terrain

    def effective_terrain(self, state: ProjectState) -> TerrainResult | None:
        return state.terrain_result if state.terrain_result is not None else self._retained_terrain

    def is_terrain_generation_pending(self, state: ProjectState) -> bool:
        return state.terrain_result is None and self._retained_terrain is not None

    def is_terrain_views_pending(self, state: ProjectState) -> bool:
        return self._views_pending and state.terrain_result is not None

    def is_sculpt_views_pending(self, state: ProjectState) -> bool:
        return (
            self._views_pending
            and self._views_pending_reason == "sculpt"
            and state.terrain_result is not None
        )

    def clear_views_pending(self) -> None:
        self._views_pending = False
        self._views_pending_reason = None

    def clear_retained_terrain(self) -> None:
        self._retained_terrain = None
        self._retained_generation_revision = None
        self._retained_base_prop_inputs = None

    def clear_derived_entries(self) -> None:
        """Drop all cached derived terrain/prop views while preserving layout & retained terrain."""

        self._terrain_analysis_entries.clear()
        self._minimap_entries.clear()
        self._sightlines_entries.clear()
        self._base_props_entries.clear()
        self._unsculpted_base_props_entries.clear()
        self._prop_placements_entries.clear()
        self._props_for_edit_entries.clear()
        self._terrain_analysis = None
        self._terrain_analysis_error = None
        self._minimap_result = None
        self._minimap_error = None
        self._sightlines = None
        self._sightlines_error = None

    def reset(
        self,
        state: ProjectState,
        *,
        state_revision: int,
        generation_revision: int,
        analyze_layout_fn: Callable[[ProjectState], LayoutAnalysisResult] = analyze_layout,
        analyze_terrain_fn: Callable[..., TerrainAnalysisResult] = analyze_terrain,
        render_minimap_fn: Callable[..., MinimapResult] = render_minimap,
        analyze_sightlines_fn: Callable[..., SightlineResult] = analyze_sightlines,
    ) -> None:
        """Atomically wipe all caches for a newly created or loaded document."""

        self._layout_entries.clear()
        self.clear_derived_entries()
        self.clear_retained_terrain()
        self._views_pending = False
        self._views_pending_reason = None
        self.sync(
            state,
            state_revision=state_revision,
            generation_revision=generation_revision,
            analyze_layout_fn=analyze_layout_fn,
            analyze_terrain_fn=analyze_terrain_fn,
            render_minimap_fn=render_minimap_fn,
            analyze_sightlines_fn=analyze_sightlines_fn,
        )

    # ------------------------------------------------------------------ synchronization
    def recompute_layout_analysis(
        self,
        state: ProjectState,
        *,
        state_revision: int,
        analyze_layout_fn: Callable[[ProjectState], LayoutAnalysisResult] = analyze_layout,
    ) -> LayoutAnalysisResult:
        result = analyze_layout_fn(state)
        _lru_put(
            self._layout_entries,
            state_revision,
            (state, result),
            max_entries=_MAX_STATE_CACHE_ENTRIES,
        )
        self._layout_analysis = result
        return result

    def sync(
        self,
        state: ProjectState,
        *,
        state_revision: int,
        generation_revision: int,
        terrain_analysis: TerrainAnalysisResult | None = None,
        minimap_result: MinimapResult | None = None,
        analysis_error: str | None = None,
        minimap_error: str | None = None,
        sightlines: SightlineResult | None = None,
        base_props: tuple[PropPlacement, ...] | None = None,
        source_state: ProjectState | None = None,
        defer_views: bool = False,
        retain_previous_views: bool = False,
        force: bool = False,
        analyze_layout_fn: Callable[[ProjectState], LayoutAnalysisResult] = analyze_layout,
        analyze_terrain_fn: Callable[..., TerrainAnalysisResult] = analyze_terrain,
        render_minimap_fn: Callable[..., MinimapResult] = render_minimap,
        analyze_sightlines_fn: Callable[..., SightlineResult] = analyze_sightlines,
    ) -> None:
        """Synchronize active derived views with ``(state, state_revision, generation_revision)``."""

        cached_layout = _lru_get(self._layout_entries, state_revision)
        if cached_layout is not None and cached_layout[0] is state:
            self._layout_analysis = cached_layout[1]
        else:
            self.recompute_layout_analysis(
                state,
                state_revision=state_revision,
                analyze_layout_fn=analyze_layout_fn,
            )

        terrain = state.terrain_result
        if terrain is None:
            self._views_pending = False
            self._views_pending_reason = None
            if self._retained_terrain is None:
                self._terrain_analysis = None
                self._terrain_analysis_error = None
                self._minimap_result = None
                self._minimap_error = None
                self._sightlines = None
                self._sightlines_error = None
            return

        self._retained_terrain = terrain
        self._retained_generation_revision = generation_revision
        self._retained_base_prop_inputs = self.base_prop_inputs(state)

        if defer_views:
            self._views_pending = True
            self._views_pending_reason = "sculpt" if retain_previous_views else "generation"
            if not retain_previous_views:
                self._terrain_analysis = None
                self._terrain_analysis_error = None
                self._minimap_result = None
                self._minimap_error = None
                self._sightlines = None
                self._sightlines_error = None
            return

        if force:
            self._views_pending = False
            self._views_pending_reason = None
        defer_compute = self._views_pending and not force
        seed_state = source_state if source_state is not None else state

        if base_props is not None:
            base_tuple = tuple(base_props)
            b_key = (generation_revision, id(terrain), self.base_prop_inputs(seed_state))
            _lru_put(
                self._base_props_entries,
                b_key,
                (terrain, base_tuple),
                max_entries=_MAX_TERRAIN_CACHE_ENTRIES,
            )
            self._seed_unsculpted_base_props(seed_state, terrain, base_tuple)
            self._prop_placements_entries.clear()
            self._props_for_edit_entries.clear()

        # 1. Sightlines
        if sightlines is not None:
            seed_s_key = (generation_revision, id(terrain), self.sightline_inputs(seed_state))
            _lru_put(
                self._sightlines_entries,
                seed_s_key,
                (terrain, sightlines, None),
                max_entries=_MAX_TERRAIN_CACHE_ENTRIES,
            )
        s_key = (generation_revision, id(terrain), self.sightline_inputs(state))
        if not defer_compute or sightlines is not None:
            cached_s = _lru_get(self._sightlines_entries, s_key)
            if cached_s is not None and cached_s[0] is terrain:
                self._sightlines = cached_s[1]
                self._sightlines_error = cached_s[2]
            elif not defer_compute:
                try:
                    computed_s = analyze_sightlines_fn(state, terrain)
                    self._sightlines = computed_s
                    self._sightlines_error = None
                except (CoreError, ValueError) as error:
                    self._sightlines = None
                    self._sightlines_error = str(error)
                _lru_put(
                    self._sightlines_entries,
                    s_key,
                    (terrain, self._sightlines, self._sightlines_error),
                    max_entries=_MAX_TERRAIN_CACHE_ENTRIES,
                )

        # 2. Terrain analysis
        seed_a_key = (generation_revision, id(terrain), self.terrain_analysis_inputs(seed_state))
        a_key = (generation_revision, id(terrain), self.terrain_analysis_inputs(state))
        if terrain_analysis is not None and analysis_error is None:
            _lru_put(
                self._terrain_analysis_entries,
                seed_a_key,
                (terrain, terrain_analysis),
                max_entries=_MAX_TERRAIN_CACHE_ENTRIES,
            )
        if analysis_error is not None and a_key == seed_a_key:
            self._terrain_analysis_entries.pop(a_key, None)
            self._terrain_analysis = terrain_analysis
            self._terrain_analysis_error = analysis_error
        elif not defer_compute:
            cached_a = None if force else _lru_get(self._terrain_analysis_entries, a_key)
            if cached_a is not None and cached_a[0] is terrain:
                self._terrain_analysis = cached_a[1]
                self._terrain_analysis_error = None
            else:
                self._terrain_analysis = None
                self._terrain_analysis_error = None
                try:
                    computed_a = analyze_terrain_fn(
                        state,
                        terrain,
                        settings=state.terrain_analysis_settings,
                    )
                    self._terrain_analysis = computed_a
                    _lru_put(
                        self._terrain_analysis_entries,
                        a_key,
                        (terrain, computed_a),
                        max_entries=_MAX_TERRAIN_CACHE_ENTRIES,
                    )
                except (CoreError, ValueError) as error:
                    self._terrain_analysis_error = str(error)
                    self._terrain_analysis_entries.pop(a_key, None)

        # 3. Minimap
        seed_m_key = (generation_revision, id(terrain), self.minimap_inputs(seed_state))
        m_key = (generation_revision, id(terrain), self.minimap_inputs(state))
        if minimap_result is not None and minimap_error is None:
            _lru_put(
                self._minimap_entries,
                seed_m_key,
                (terrain, minimap_result),
                max_entries=_MAX_TERRAIN_CACHE_ENTRIES,
            )
        if minimap_error is not None and m_key == seed_m_key:
            self._minimap_entries.pop(m_key, None)
            self._minimap_result = minimap_result
            self._minimap_error = minimap_error
        elif not defer_compute:
            cached_m = None if force else _lru_get(self._minimap_entries, m_key)
            if cached_m is not None and cached_m[0] is terrain:
                self._minimap_result = cached_m[1]
                self._minimap_error = None
            else:
                self._minimap_result = None
                self._minimap_error = None
                try:
                    computed_m = render_minimap_fn(
                        state,
                        terrain,
                        MinimapSettings(state.minimap_width_px, state.minimap_height_px),
                    )
                    self._minimap_result = computed_m
                    _lru_put(
                        self._minimap_entries,
                        m_key,
                        (terrain, computed_m),
                        max_entries=_MAX_TERRAIN_CACHE_ENTRIES,
                    )
                except (CoreError, ValueError) as error:
                    self._minimap_error = str(error)
                    self._minimap_entries.pop(m_key, None)

    # ------------------------------------------------------------------ props
    def _seed_unsculpted_base_props(
        self,
        state: ProjectState,
        terrain: TerrainResult,
        base_props: tuple[PropPlacement, ...],
    ) -> None:
        if terrain.heightfield.unsculpted_values is not None:
            return
        base_arr, u_key = self._unsculpted_prop_cache_key(state, terrain)
        _lru_put(
            self._unsculpted_base_props_entries,
            u_key,
            (base_arr, tuple(base_props)),
            max_entries=_MAX_TERRAIN_CACHE_ENTRIES,
        )

    def attach_base_props(
        self,
        state: ProjectState,
        *,
        generation_revision: int,
        terrain_result: TerrainResult,
        base_props: tuple[PropPlacement, ...],
    ) -> bool:
        """Cache precomputed procedural props onto the committed terrain."""

        if state.terrain_result is not terrain_result:
            return False
        base_tuple = tuple(base_props)
        prop_inputs = self.base_prop_inputs(state)
        b_key = (generation_revision, id(terrain_result), prop_inputs)
        _lru_put(
            self._base_props_entries,
            b_key,
            (terrain_result, base_tuple),
            max_entries=_MAX_TERRAIN_CACHE_ENTRIES,
        )
        self._seed_unsculpted_base_props(state, terrain_result, base_tuple)
        self._retained_terrain = terrain_result
        self._retained_generation_revision = generation_revision
        self._retained_base_prop_inputs = prop_inputs
        self._prop_placements_entries.clear()
        self._props_for_edit_entries.clear()
        return True

    def has_cached_base_props(
        self,
        state: ProjectState,
        *,
        generation_revision: int,
    ) -> bool:
        terrain = state.terrain_result
        if terrain is not None:
            b_key = (generation_revision, id(terrain), self.base_prop_inputs(state))
            cached = self._base_props_entries.get(b_key)
            if cached is not None and cached[0] is terrain:
                return True
            if terrain.heightfield.unsculpted_values is not None:
                base_arr, u_key = self._unsculpted_prop_cache_key(state, terrain)
                cached_u = self._unsculpted_base_props_entries.get(u_key)
                return cached_u is not None and cached_u[0] is base_arr
            return False
        if self._retained_terrain is not None and self._retained_base_prop_inputs is not None:
            b_key = (
                self._retained_generation_revision,
                id(self._retained_terrain),
                self._retained_base_prop_inputs,
            )
            cached = self._base_props_entries.get(b_key)
            return cached is not None and cached[0] is self._retained_terrain
        return False

    def base_prop_placements(
        self,
        state: ProjectState,
        *,
        generation_revision: int,
        propose_props_fn: Callable[..., tuple[PropPlacement, ...]] = propose_props,
    ) -> tuple[PropPlacement, ...]:
        terrain = state.terrain_result
        if terrain is None:
            if self._retained_terrain is not None and self._retained_base_prop_inputs is not None:
                b_key = (
                    self._retained_generation_revision,
                    id(self._retained_terrain),
                    self._retained_base_prop_inputs,
                )
                cached = _lru_get(self._base_props_entries, b_key)
                if cached is not None and cached[0] is self._retained_terrain:
                    return cached[1]
            return ()

        b_key = (generation_revision, id(terrain), self.base_prop_inputs(state))
        cached = _lru_get(self._base_props_entries, b_key)
        if cached is not None and cached[0] is terrain:
            return cached[1]

        profile = gui_starter_profile(state)
        density = float(profile.prop_density)
        if density <= 0.0:
            _lru_put(
                self._base_props_entries,
                b_key,
                (terrain, ()),
                max_entries=_MAX_TERRAIN_CACHE_ENTRIES,
            )
            return ()

        base_arr, u_key = self._unsculpted_prop_cache_key(state, terrain)
        cached_u = _lru_get(self._unsculpted_base_props_entries, u_key)
        if terrain.heightfield.unsculpted_values is not None:
            unsculpted_field = terrain.heightfield.unsculpted_field
            if cached_u is not None and cached_u[0] is base_arr:
                unsculpted_props = cached_u[1]
            else:
                unsculpted_props = propose_props_fn(
                    state,
                    unsculpted_field,
                    PropSettings(density=density, seed_offset=int(profile.prop_seed_offset)),
                )
                _lru_put(
                    self._unsculpted_base_props_entries,
                    u_key,
                    (base_arr, unsculpted_props),
                    max_entries=_MAX_TERRAIN_CACHE_ENTRIES,
                )
            base = filter_props_after_sculpt(state, unsculpted_field, terrain.heightfield, unsculpted_props)
        else:
            if cached_u is not None and cached_u[0] is base_arr:
                base = cached_u[1]
            else:
                base = propose_props_fn(
                    state,
                    terrain.heightfield,
                    PropSettings(density=density, seed_offset=int(profile.prop_seed_offset)),
                )
                _lru_put(
                    self._unsculpted_base_props_entries,
                    u_key,
                    (base_arr, base),
                    max_entries=_MAX_TERRAIN_CACHE_ENTRIES,
                )

        _lru_put(
            self._base_props_entries,
            b_key,
            (terrain, base),
            max_entries=_MAX_TERRAIN_CACHE_ENTRIES,
        )
        return base

    def prop_placements(
        self,
        state: ProjectState,
        *,
        state_revision: int,
        generation_revision: int,
        allow_compute: bool = True,
        propose_props_fn: Callable[..., tuple[PropPlacement, ...]] = propose_props,
    ) -> tuple[PropPlacement, ...]:
        terrain = self.effective_terrain(state)
        if not allow_compute and not self.has_cached_base_props(
            state, generation_revision=generation_revision
        ):
            return merge_prop_placements((), state, terrain)

        base = self.base_prop_placements(
            state,
            generation_revision=generation_revision,
            propose_props_fn=propose_props_fn,
        )
        p_key = (
            state_revision,
            generation_revision,
            None if terrain is None else id(terrain),
            id(base),
        )
        cached = _lru_get(self._prop_placements_entries, p_key)
        if cached is not None and cached[0] is state and cached[1] is terrain and cached[2] is base:
            return cached[3]

        placements = merge_prop_placements(base, state, terrain)
        _lru_put(
            self._prop_placements_entries,
            p_key,
            (state, terrain, base, placements),
            max_entries=_MAX_STATE_CACHE_ENTRIES,
        )
        return placements

    def props_for_edit(
        self,
        state: ProjectState,
        *,
        state_revision: int,
        generation_revision: int,
        allow_compute: bool = True,
        propose_props_fn: Callable[..., tuple[PropPlacement, ...]] = propose_props,
    ) -> tuple[ManualProp, ...]:
        if not allow_compute and not self.has_cached_base_props(
            state, generation_revision=generation_revision
        ):
            return tuple(
                _placement_to_manual(p)
                for p in self.prop_placements(
                    state,
                    state_revision=state_revision,
                    generation_revision=generation_revision,
                    allow_compute=False,
                    propose_props_fn=propose_props_fn,
                )
            )

        placements = self.prop_placements(
            state,
            state_revision=state_revision,
            generation_revision=generation_revision,
            allow_compute=True,
            propose_props_fn=propose_props_fn,
        )
        e_key = (state_revision, generation_revision, id(placements))
        cached = _lru_get(self._props_for_edit_entries, e_key)
        if cached is not None and cached[0] is state and cached[1] is placements:
            return cached[2]

        props = tuple(_placement_to_manual(p) for p in placements)
        _lru_put(
            self._props_for_edit_entries,
            e_key,
            (state, placements, props),
            max_entries=_MAX_STATE_CACHE_ENTRIES,
        )
        return props


__all__ = [
    "DerivedViewCache",
    "merge_prop_placements",
]
