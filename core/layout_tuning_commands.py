"""Pure immutable core commands for AP-1 project preferences, batch tuning, and in-place plot edits.

Kept in a dedicated module to avoid growing ``core/commands.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from numbers import Real

from .errors import StateValidationError, ValidationIssue
from .layout import AllowedSpawnModels, Faction, PropCategoryModels, SymmetryMode
from .project_state import ProjectState, generation_inputs
from .validation import ensure_valid


def _invalid(path: str, code: str, message: str) -> StateValidationError:
    return StateValidationError((ValidationIssue(code, path, message),))


def _missing(entity: str, entity_id: str) -> StateValidationError:
    return StateValidationError((ValidationIssue("not_found", entity_id, f"{entity} does not exist"),))


def _is_finite_non_negative(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value)) and float(value) >= 0.0


@dataclass(frozen=True)
class SetSymmetryMode:
    """Persist the active editor symmetry mode without invalidating generated terrain."""

    mode: SymmetryMode

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.mode, SymmetryMode):
            raise _invalid("symmetry_mode", "invalid_enum", "expected a SymmetryMode")
        if state.symmetry_mode is self.mode:
            return state
        return ensure_valid(replace(state, symmetry_mode=self.mode))


@dataclass(frozen=True)
class SetDefaultHeightVariation:
    """Set the project default ``height_variation`` (HU) for newly created routes and junctions.

    Does not alter existing routes/junctions and therefore never invalidates generated terrain.
    """

    height_variation_hu: float

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not _is_finite_non_negative(self.height_variation_hu):
            raise _invalid("default_height_variation_hu", "invalid_height_variation", "must be a finite number >= 0")
        value = float(self.height_variation_hu)
        if math.isclose(float(state.default_height_variation_hu), value, rel_tol=0.0, abs_tol=1e-9):
            return state
        return ensure_valid(replace(state, default_height_variation_hu=value))


@dataclass(frozen=True)
class ApplyHeightVariationToAll:
    """Apply one ``height_variation`` (HU) across existing routes and/or junctions in one undo step."""

    height_variation_hu: float
    include_routes: bool = True
    include_junctions: bool = True
    update_default: bool = True

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not _is_finite_non_negative(self.height_variation_hu):
            raise _invalid("height_variation_hu", "invalid_height_variation", "must be a finite number >= 0")
        value = float(self.height_variation_hu)
        routes = (
            tuple(replace(route, height_variation=value) for route in state.routes)
            if self.include_routes
            else state.routes
        )
        junctions = (
            tuple(replace(junction, height_variation=value) for junction in state.junctions)
            if self.include_junctions
            else state.junctions
        )
        default_val = value if self.update_default else state.default_height_variation_hu
        candidate = replace(
            state,
            routes=routes,
            junctions=junctions,
            default_height_variation_hu=default_val,
        )
        if generation_inputs(candidate) != generation_inputs(state):
            candidate = replace(candidate, terrain_result=None)
        return ensure_valid(candidate)


@dataclass(frozen=True)
class SetPropCategoryModels:
    """Set per-category automatic prop model overrides without invalidating generated terrain."""

    models: PropCategoryModels

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.models, PropCategoryModels):
            raise _invalid("prop_category_models", "invalid_type", "expected PropCategoryModels")
        if state.prop_category_models == self.models:
            return state
        return ensure_valid(replace(state, prop_category_models=self.models))


@dataclass(frozen=True)
class SetAllowedSpawnModels:
    """Set per-map allowed generator prop models without invalidating terrain, routes, zones, or manual props."""

    models: AllowedSpawnModels
    clear_category_models: bool = False

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.models, AllowedSpawnModels):
            raise _invalid("allowed_spawn_models", "invalid_type", "expected AllowedSpawnModels")
        next_cat = PropCategoryModels() if self.clear_category_models else state.prop_category_models
        if state.allowed_spawn_models == self.models and state.prop_category_models == next_cat:
            return state
        return ensure_valid(
            replace(
                state,
                allowed_spawn_models=self.models,
                prop_category_models=next_cat,
            )
        )


@dataclass(frozen=True)
class UpdateBuildPlot:
    """Atomically update radius and/or faction ownership of one build plot."""

    plot_id: str
    radius_hu: float | None = None
    faction: Faction | None = None
    clear_faction: bool = False

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not any(plot.plot_id == self.plot_id for plot in state.build_plots):
            raise _missing("build plot", f"build_plots[{self.plot_id}]")
        if self.faction is not None and not isinstance(self.faction, Faction):
            raise _invalid(f"build_plots[{self.plot_id}].faction", "invalid_faction", "must be None or a Faction")
        plots = tuple(
            replace(
                plot,
                radius_hu=plot.radius_hu if self.radius_hu is None else self.radius_hu,
                faction=(
                    None
                    if self.clear_faction
                    else (plot.faction if self.faction is None else self.faction)
                ),
            )
            if plot.plot_id == self.plot_id
            else plot
            for plot in state.build_plots
        )
        if plots == state.build_plots:
            return state
        candidate = replace(state, build_plots=plots)
        if generation_inputs(candidate) != generation_inputs(state):
            candidate = replace(candidate, terrain_result=None)
        return ensure_valid(candidate)


__all__ = [
    "ApplyHeightVariationToAll",
    "SetAllowedSpawnModels",
    "SetDefaultHeightVariation",
    "SetPropCategoryModels",
    "SetSymmetryMode",
    "UpdateBuildPlot",
]
