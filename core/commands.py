"""Atomic, GUI-independent commands for editing a ProjectState."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Protocol

from .errors import StateValidationError, ValidationIssue
from .layout import (
    Base,
    BuildPlot,
    EndpointKind,
    Faction,
    GeneratedPropOverride,
    Junction,
    ManualProp,
    Point2D,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    StarterBuildingKind,
    StarterBuildingOverride,
)
from .mprefab import MprefabDefinition, MprefabInstance
from .stock_prop_scaling import StockPropScaleError, validate_scalable_stock_prop
from .project_state import BorderStyle, ProjectState, generation_inputs
from .route_curve import evaluate_catmull_rom
from .skybox_settings import SkyboxSettings
from .symmetry import SymmetryFixOptions, SymmetryMode, fix_symmetry
from .terrain.generator import apply_sculpt_strokes_to_terrain
from .terrain.results import TerrainResult
from .terrain_settings import SculptKind, SculptStroke, TerrainAnalysisSettings, TerrainSettings, WalkabilityBrushStroke, WalkabilityMode
from .texture_settings import TextureSettings
from .validation import ensure_valid
from .export_commands import (
    SetAutoCubemaps,
    SetExportZOffset,
    SetMapConfig,
    SetTerrainVisBlockers,
)
from .layout_tuning_commands import (
    ApplyHeightVariationToAll,
    SetAllowedSpawnModels,
    SetDefaultHeightVariation,
    SetPropCategoryModels,
    SetSymmetryMode,
    UpdateBuildPlot,
)
from .paint_and_zone_commands import (
    AddFoliageEraseStrokes,
    AddManualProps,
    AddMapZones,
    AddPropZones,
    AddTexturePaintStrokes,
    ClearFoliageEraseStrokes,
    ClearMapZones,
    ClearPropZones,
    ClearTexturePaintStrokes,
    RemoveMapZone,
    RemoveMapZones,
    RemovePropZone,
    UpdateMapZone,
    UpdatePropZone,
)
from .structures import (
    AddStructures,
    ClearStructures,
    MoveStructure,
    RemoveStructure,
    UpdateStructure,
)


class Command(Protocol):
    """A pure state transition that either returns a valid new state or raises."""

    def apply(self, state: ProjectState) -> ProjectState:
        ...


_NUMERIC_TOLERANCE = 1e-7


def _invalid(path: str, code: str, message: str) -> StateValidationError:
    return StateValidationError((ValidationIssue(code, path, message),))


def _next_id(prefix: str, used_ids: set[str]) -> str:
    index = 1
    while f"{prefix}-{index}" in used_ids:
        index += 1
    identifier = f"{prefix}-{index}"
    used_ids.add(identifier)
    return identifier


def _same_point(first: Point2D, second: Point2D) -> bool:
    return math.isclose(first.x, second.x, rel_tol=0.0, abs_tol=_NUMERIC_TOLERANCE) and math.isclose(
        first.y, second.y, rel_tol=0.0, abs_tol=_NUMERIC_TOLERANCE
    )


@dataclass(frozen=True)
class RouteAttachment:
    """An explicit user-selected point on an existing route polyline.

    This is an editing command payload, not a gameplay connection rule. The
    UI computes the point from its screen-space hit test; the command validates
    that the supplied point lies on the referenced route before splitting it.
    """

    route_id: str
    point: Point2D


@dataclass(frozen=True)
class _RouteLocation:
    segment_index: int
    parameter: float
    point: Point2D
    distance_hu: float


def _locate_route_point(route: Route, point: Point2D) -> _RouteLocation:
    if not isinstance(point, Point2D):
        raise _invalid("route_attachment.point", "invalid_type", "expected a Point2D")
    distance_before = 0.0
    for segment_index, (first, second) in enumerate(zip(route.points, route.points[1:])):
        delta_x = second.x - first.x
        delta_y = second.y - first.y
        segment_length = math.hypot(delta_x, delta_y)
        if segment_length == 0:
            continue
        length_squared = segment_length * segment_length
        parameter = ((point.x - first.x) * delta_x + (point.y - first.y) * delta_y) / length_squared
        if parameter < -_NUMERIC_TOLERANCE or parameter > 1.0 + _NUMERIC_TOLERANCE:
            distance_before += segment_length
            continue
        parameter = max(0.0, min(1.0, parameter))
        projected = Point2D(first.x + parameter * delta_x, first.y + parameter * delta_y)
        if not _same_point(projected, point):
            distance_before += segment_length
            continue
        distance_along = distance_before + parameter * segment_length
        total_length = distance_before + segment_length + sum(
            math.hypot(next_point.x - current.x, next_point.y - current.y)
            for current, next_point in zip(route.points[segment_index + 1 :], route.points[segment_index + 2 :])
        )
        if distance_along <= _NUMERIC_TOLERANCE or total_length - distance_along <= _NUMERIC_TOLERANCE:
            raise _invalid(
                "route_attachment.point",
                "route_endpoint_attachment",
                "an existing route endpoint must be selected as its explicit node",
            )
        return _RouteLocation(segment_index, parameter, projected, distance_along)
    raise _invalid(
        "route_attachment.point",
        "point_not_on_route",
        "attachment point is not on the referenced route",
    )


def _split_route(
    route: Route,
    markers: tuple[tuple[_RouteLocation, Junction], ...],
    next_route_id,
) -> tuple[Route, ...]:
    """Split one route at sorted interior markers and preserve its geometry."""

    cumulative_distances = [0.0]
    for first, second in zip(route.points, route.points[1:]):
        cumulative_distances.append(cumulative_distances[-1] + math.hypot(second.x - first.x, second.y - first.y))

    entries: list[tuple[float, Point2D, Junction | None]] = [
        (distance, point, None)
        for distance, point in zip(cumulative_distances, route.points)
    ]
    for location, junction in markers:
        entries.append((location.distance_hu, location.point, junction))
    entries.sort(key=lambda entry: (entry[0], 0 if entry[2] is None else 1))

    merged: list[tuple[float, Point2D, Junction | None]] = []
    for distance, point, junction in entries:
        if merged and math.isclose(distance, merged[-1][0], rel_tol=0.0, abs_tol=_NUMERIC_TOLERANCE):
            previous_distance, previous_point, previous_junction = merged[-1]
            if not _same_point(previous_point, point):
                raise _invalid("route_attachment", "ambiguous_split_point", "split points are numerically ambiguous")
            merged[-1] = (previous_distance, previous_point, junction or previous_junction)
        else:
            merged.append((distance, point, junction))

    marker_indices = [index for index, entry in enumerate(merged) if entry[2] is not None]
    boundaries = [0, *marker_indices, len(merged) - 1]
    result: list[Route] = []
    for segment_index, (left, right) in enumerate(zip(boundaries, boundaries[1:])):
        points = tuple(entry[1] for entry in merged[left : right + 1])
        if len(points) < 2:
            raise _invalid("route_attachment", "degenerate_split", "route split would create a degenerate segment")
        start_endpoint = (
            route.start_endpoint
            if segment_index == 0
            else RouteEndpoint.junction(merged[marker_indices[segment_index - 1]][2].junction_id)
        )
        end_endpoint = (
            route.end_endpoint
            if segment_index == len(marker_indices)
            else RouteEndpoint.junction(merged[marker_indices[segment_index]][2].junction_id)
        )
        result.append(
            Route(
                route.route_id if segment_index == 0 else next_route_id(),
                route.route_type,
                points,
                route.width_hu,
                start_endpoint,
                end_endpoint,
                height_variation=route.height_variation,
                prop_tree_multiplier=route.prop_tree_multiplier,
                prop_rock_multiplier=route.prop_rock_multiplier,
                prop_bush_multiplier=route.prop_bush_multiplier,
                floor_undulation_hu=route.floor_undulation_hu,
            )
        )
    return tuple(result)


def _replace_valid(state: ProjectState, **changes: object) -> ProjectState:
    """Apply one atomic field replacement with central terrain invalidation.

    Every core command funnels through this helper, so freshness cannot be
    bypassed by direct headless use.  When a command does not explicitly
    manage ``terrain_result`` (unlike ``ReplaceTerrain`` and
    ``ReplaceTerrainWorkflow``) and the replacement changes any terrain
    generation input, the retained result is cleared: it no longer represents
    the new layout.  Non-generation edits keep the committed snapshot.
    """

    ensure_valid(state)
    candidate = replace(state, **changes)
    if "terrain_result" not in changes and generation_inputs(candidate) != generation_inputs(state):
        candidate = replace(candidate, terrain_result=None)
    return ensure_valid(candidate)


def _missing(entity: str, entity_id: str) -> StateValidationError:
    return StateValidationError(
        (ValidationIssue("not_found", entity_id, f"{entity} does not exist"),)
    )


def _move_attached_routes(
    routes: tuple[Route, ...],
    endpoint: RouteEndpoint,
    delta_x: float,
    delta_y: float,
) -> tuple[Route, ...]:
    """Shift endpoints (and spline endpoints) of all routes attached to ``endpoint``."""

    if delta_x == 0.0 and delta_y == 0.0:
        return routes
    updated: list[Route] = []
    changed = False
    for route in routes:
        start_match = route.start_endpoint == endpoint
        end_match = route.end_endpoint == endpoint
        if not start_match and not end_match:
            updated.append(route)
            continue
        changed = True
        points = list(route.points)
        controls = list(route.control_points) if route.control_points is not None else None
        if start_match:
            points[0] = Point2D(points[0].x + delta_x, points[0].y + delta_y)
            if controls is not None:
                controls[0] = Point2D(controls[0].x + delta_x, controls[0].y + delta_y)
        if end_match:
            points[-1] = Point2D(points[-1].x + delta_x, points[-1].y + delta_y)
            if controls is not None:
                controls[-1] = Point2D(controls[-1].x + delta_x, controls[-1].y + delta_y)
        if controls is not None and len(controls) >= 3:
            new_points = evaluate_catmull_rom(controls, step_hu=max(160.0, float(route.width_hu) * 0.35))
        else:
            new_points = tuple(points)
        updated.append(
            replace(
                route,
                points=new_points,
                control_points=tuple(controls) if controls is not None else None,
            )
        )
    return tuple(updated) if changed else routes


@dataclass(frozen=True)
class AddResource:
    resource: Resource

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        return _replace_valid(state, resources=state.resources + (self.resource,))


@dataclass(frozen=True)
class RemoveResource:
    resource_id: str
    cascade_routes: bool = False

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        matches = tuple(resource for resource in state.resources if resource.resource_id == self.resource_id)
        if not matches:
            raise _missing("resource", f"resources[{self.resource_id}]")
        endpoint = RouteEndpoint.resource(self.resource_id)
        routes = (
            tuple(
                route
                for route in state.routes
                if route.start_endpoint != endpoint and route.end_endpoint != endpoint
            )
            if self.cascade_routes
            else state.routes
        )
        return _replace_valid(
            state,
            resources=tuple(resource for resource in state.resources if resource.resource_id != self.resource_id),
            routes=routes,
        )


@dataclass(frozen=True)
class MoveResource:
    resource_id: str
    x: float
    y: float

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        existing = next(
            (item for item in state.resources if item.resource_id == self.resource_id),
            None,
        )
        if existing is None:
            raise _missing("resource", f"resources[{self.resource_id}]")
        delta_x = self.x - existing.x
        delta_y = self.y - existing.y
        resources = tuple(
            replace(resource, x=self.x, y=self.y)
            if resource.resource_id == self.resource_id
            else resource
            for resource in state.resources
        )
        routes = _move_attached_routes(
            state.routes,
            RouteEndpoint.resource(self.resource_id),
            delta_x,
            delta_y,
        )
        return _replace_valid(state, resources=resources, routes=routes)


@dataclass(frozen=True)
class UpdateResource:
    """Update gameplay/terrain attributes (income multiplier, Barracks spot, elevation, pad radius) of one resource node."""

    resource_id: str
    value_multiplier: float = 1.0
    barracks_spot: bool | None = None
    base_height: float | None = None
    radius_hu: float | None = None
    clear_radius: bool = False

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not any(item.resource_id == self.resource_id for item in state.resources):
            raise _missing("resource", f"resources[{self.resource_id}]")
        resources = tuple(
            replace(
                resource,
                value_multiplier=float(self.value_multiplier),
                barracks_spot=self.barracks_spot,
                base_height=resource.base_height if self.base_height is None else self.base_height,
                radius_hu=(
                    None
                    if self.clear_radius
                    else (resource.radius_hu if self.radius_hu is None else self.radius_hu)
                ),
            )
            if resource.resource_id == self.resource_id
            else resource
            for resource in state.resources
        )
        return _replace_valid(state, resources=resources)


@dataclass(frozen=True)
class AddBuildPlot:
    plot: BuildPlot

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        return _replace_valid(state, build_plots=state.build_plots + (self.plot,))


@dataclass(frozen=True)
class RemoveBuildPlot:
    plot_id: str

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not any(plot.plot_id == self.plot_id for plot in state.build_plots):
            raise _missing("build plot", f"build_plots[{self.plot_id}]")
        return _replace_valid(
            state, build_plots=tuple(plot for plot in state.build_plots if plot.plot_id != self.plot_id)
        )


@dataclass(frozen=True)
class MoveBuildPlot:
    plot_id: str
    x: float
    y: float

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not any(plot.plot_id == self.plot_id for plot in state.build_plots):
            raise _missing("build plot", f"build_plots[{self.plot_id}]")
        return _replace_valid(
            state,
            build_plots=tuple(
                replace(plot, x=self.x, y=self.y) if plot.plot_id == self.plot_id else plot
                for plot in state.build_plots
            ),
        )


@dataclass(frozen=True)
class ResizeBuildPlot:
    """Change the radius (HU) of an existing build plot."""

    plot_id: str
    radius_hu: float

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not any(plot.plot_id == self.plot_id for plot in state.build_plots):
            raise _missing("build plot", f"build_plots[{self.plot_id}]")
        return _replace_valid(
            state,
            build_plots=tuple(
                replace(plot, radius_hu=self.radius_hu) if plot.plot_id == self.plot_id else plot
                for plot in state.build_plots
            ),
        )


@dataclass(frozen=True)
class ReplaceBuildPlots:
    """Replace all plots at once, e.g. with a proposal (one undo step)."""

    plots: tuple[BuildPlot, ...]

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        return _replace_valid(state, build_plots=tuple(self.plots))


@dataclass(frozen=True)
class ReplaceLayout:
    """Atomically replace bases, resources, junctions, routes, plots and optionally seed (one undo step)."""

    be_base: Base | None
    nf_base: Base | None
    resources: tuple[Resource, ...]
    junctions: tuple[Junction, ...]
    routes: tuple[Route, ...]
    build_plots: tuple[BuildPlot, ...] = ()
    seed: int | None = None

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        changes: dict[str, object] = {
            "be_base": self.be_base,
            "nf_base": self.nf_base,
            "resources": tuple(self.resources),
            "junctions": tuple(self.junctions),
            "routes": tuple(self.routes),
            "build_plots": tuple(self.build_plots),
            "terrain_result": None,
        }
        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, int):
                raise _invalid("seed", "invalid_seed", "seed must be an integer")
            changes["seed"] = self.seed
        return _replace_valid(state, **changes)


@dataclass(frozen=True)
class FixSymmetry:
    """Atomically symmetrize layout, plots, props, sculpts & overrides in one undo step (D-165)."""

    options: SymmetryFixOptions = field(default_factory=SymmetryFixOptions)
    _precomputed_pair: tuple[ProjectState, ProjectState] | None = field(
        default=None, repr=False, compare=False
    )

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.options, SymmetryFixOptions):
            raise _invalid("options", "invalid_type", "expected SymmetryFixOptions")
        if self._precomputed_pair is not None and self._precomputed_pair[0] is state:
            return ensure_valid(self._precomputed_pair[1])
        result = fix_symmetry(state, self.options)
        if not result.changed:
            return state
        return ensure_valid(result.state)


@dataclass(frozen=True)
class AddManualProp:
    """Add one user-placed prop (does not invalidate generated terrain heights)."""

    prop: ManualProp

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        return ensure_valid(replace(state, manual_props=state.manual_props + (self.prop,)))


@dataclass(frozen=True)
class MoveManualProp:
    """Move a user-placed prop to ``(x, y)`` (and optional ``z_offset_hu``)."""

    prop_id: str
    x: float
    y: float
    z_offset_hu: float | None = None

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not any(prop.prop_id == self.prop_id for prop in state.manual_props):
            raise _missing("manual prop", f"manual_props[{self.prop_id}]")
        updated = tuple(
            replace(
                prop,
                x=self.x,
                y=self.y,
                z_offset_hu=prop.z_offset_hu if self.z_offset_hu is None else self.z_offset_hu,
            )
            if prop.prop_id == self.prop_id
            else prop
            for prop in state.manual_props
        )
        return ensure_valid(replace(state, manual_props=updated))


@dataclass(frozen=True)
class UpdateManualProp:
    """Replace one user-placed prop by ID (e.g., rotate yaw, change variant/kind/offset)."""

    prop: ManualProp

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not any(item.prop_id == self.prop.prop_id for item in state.manual_props):
            raise _missing("manual prop", f"manual_props[{self.prop.prop_id}]")
        updated = tuple(self.prop if item.prop_id == self.prop.prop_id else item for item in state.manual_props)
        return ensure_valid(replace(state, manual_props=updated))


@dataclass(frozen=True)
class ScaleManualProps:
    """Uniformly scale one or more manual/override props on the ``0.05`` grid in 1 Undo step."""

    prop_ids: tuple[str, ...]
    scale: float
    strict_grid: bool = False

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        target_ids = {str(pid) for pid in self.prop_ids if str(pid)}
        if not target_ids:
            return state
        try:
            q_scale = validate_scalable_stock_prop(
                None,
                None,
                self.scale,
                require_model=False,
                strict_grid=self.strict_grid,
            )
        except StockPropScaleError as exc:
            raise _invalid("scale", "invalid_prop_scale", exc.message) from exc

        matched: set[str] = set()
        new_manual: list[ManualProp] = []
        for prop in state.manual_props:
            if prop.prop_id in target_ids:
                eff_skin = None if (prop.model_id and "@skin" in prop.model_id.lower()) else 2
                try:
                    validate_scalable_stock_prop(
                        "prop_static",
                        prop.model_path,
                        q_scale,
                        skin=eff_skin,
                        model_id=prop.model_id,
                        require_model=False,
                        strict_grid=self.strict_grid,
                    )
                except StockPropScaleError as exc:
                    raise _invalid(f"manual_props[{prop.prop_id}]", exc.code.lower(), exc.message) from exc
                matched.add(prop.prop_id)
                new_manual.append(replace(prop, scale=q_scale))
            else:
                new_manual.append(prop)

        new_overrides: list[GeneratedPropOverride] = []
        for ov in state.generated_prop_overrides:
            rep = ov.replacement
            if rep is not None and (ov.source_id in target_ids or rep.prop_id in target_ids):
                eff_skin = None if (rep.model_id and "@skin" in rep.model_id.lower()) else 2
                try:
                    validate_scalable_stock_prop(
                        "prop_static",
                        rep.model_path,
                        q_scale,
                        skin=eff_skin,
                        model_id=rep.model_id,
                        require_model=False,
                        strict_grid=self.strict_grid,
                    )
                except StockPropScaleError as exc:
                    raise _invalid(f"generated_prop_overrides[{ov.source_id}]", exc.code.lower(), exc.message) from exc
                matched.add(ov.source_id)
                matched.add(rep.prop_id)
                new_overrides.append(replace(ov, replacement=replace(rep, scale=q_scale)))
            else:
                new_overrides.append(ov)

        missing = sorted(target_ids - matched)
        if missing:
            raise _missing("manual prop", f"manual_props[{missing[0]}]")
        return ensure_valid(
            replace(
                state,
                manual_props=tuple(new_manual),
                generated_prop_overrides=tuple(new_overrides),
            )
        )


@dataclass(frozen=True)
class RemoveManualProp:
    """Remove one user-placed prop by ID."""

    prop_id: str

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not any(prop.prop_id == self.prop_id for prop in state.manual_props):
            raise _missing("manual prop", f"manual_props[{self.prop_id}]")
        updated = tuple(prop for prop in state.manual_props if prop.prop_id != self.prop_id)
        return ensure_valid(replace(state, manual_props=updated))


@dataclass(frozen=True)
class SetGeneratedPropOverride:
    """Promote, replace or suppress one deterministic generated placement."""

    source_id: str
    replacement: ManualProp | None

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        values = tuple(item for item in state.generated_prop_overrides if item.source_id != self.source_id)
        values += (GeneratedPropOverride(self.source_id, self.replacement),)
        return ensure_valid(replace(state, generated_prop_overrides=values))


@dataclass(frozen=True)
class SetStarterBuildingOverride:
    """Create, update, or remove (when no-op) one persistent starter building / Command Vehicle override."""

    override: StarterBuildingOverride

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.override, StarterBuildingOverride):
            raise StateValidationError(
                (ValidationIssue("invalid_type", "override", "expected StarterBuildingOverride"),)
            )
        key = (self.override.faction, self.override.kind)
        remaining = tuple(
            item for item in state.starter_building_overrides if (item.faction, item.kind) != key
        )
        updated = remaining if self.override.is_noop else (*remaining, self.override)
        return ensure_valid(replace(state, starter_building_overrides=updated))


@dataclass(frozen=True)
class RemoveStarterBuildingOverride:
    """Reset one starter building / Command Vehicle back to its automatic layout."""

    faction: Faction
    kind: StarterBuildingKind

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        key = (self.faction, self.kind)
        updated = tuple(
            item for item in state.starter_building_overrides if (item.faction, item.kind) != key
        )
        return ensure_valid(replace(state, starter_building_overrides=updated))


@dataclass(frozen=True)
class ClearStarterBuildingOverrides:
    """Reset all starter building overrides (or only one faction's overrides) back to auto-layout."""

    faction: Faction | None = None

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if self.faction is None:
            updated: tuple[StarterBuildingOverride, ...] = ()
        else:
            updated = tuple(
                item for item in state.starter_building_overrides if item.faction is not self.faction
            )
        return ensure_valid(replace(state, starter_building_overrides=updated))


@dataclass(frozen=True)
class AddJunction:
    """Add one explicit topology junction."""

    junction: Junction

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        return _replace_valid(state, junctions=state.junctions + (self.junction,))


@dataclass(frozen=True)
class MoveJunction:
    """Move a junction while preserving its stable ID and route references."""

    junction_id: str
    x: float
    y: float

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        junction = next(
            (item for item in state.junctions if item.junction_id == self.junction_id),
            None,
        )
        if junction is None:
            raise _missing("junction", f"junctions[{self.junction_id}]")
        delta_x = self.x - junction.x
        delta_y = self.y - junction.y
        junctions = tuple(
            replace(junction, x=self.x, y=self.y)
            if junction.junction_id == self.junction_id
            else junction
            for junction in state.junctions
        )
        routes = _move_attached_routes(
            state.routes,
            RouteEndpoint.junction(self.junction_id),
            delta_x,
            delta_y,
        )
        return _replace_valid(state, junctions=junctions, routes=routes)


@dataclass(frozen=True)
class UpdateJunction:
    """Update elevation, basin radius, floor variation, prop multipliers, and local undulation of one junction."""

    junction_id: str
    base_height: float | None = None
    radius: float | None = None
    height_variation: float | None = None
    clear_radius: bool = False
    prop_tree_multiplier: float | None = None
    prop_rock_multiplier: float | None = None
    prop_bush_multiplier: float | None = None
    floor_undulation_hu: float | None = None
    clear_floor_undulation: bool = False

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not any(item.junction_id == self.junction_id for item in state.junctions):
            raise _missing("junction", f"junctions[{self.junction_id}]")
        junctions = tuple(
            replace(
                junction,
                base_height=junction.base_height if self.base_height is None else self.base_height,
                radius=None if self.clear_radius else (junction.radius if self.radius is None else self.radius),
                height_variation=(
                    junction.height_variation if self.height_variation is None else self.height_variation
                ),
                prop_tree_multiplier=(
                    junction.prop_tree_multiplier
                    if self.prop_tree_multiplier is None
                    else self.prop_tree_multiplier
                ),
                prop_rock_multiplier=(
                    junction.prop_rock_multiplier
                    if self.prop_rock_multiplier is None
                    else self.prop_rock_multiplier
                ),
                prop_bush_multiplier=(
                    junction.prop_bush_multiplier
                    if self.prop_bush_multiplier is None
                    else self.prop_bush_multiplier
                ),
                floor_undulation_hu=(
                    None
                    if self.clear_floor_undulation
                    else (
                        junction.floor_undulation_hu
                        if self.floor_undulation_hu is None
                        else self.floor_undulation_hu
                    )
                ),
            )
            if junction.junction_id == self.junction_id
            else junction
            for junction in state.junctions
        )
        return _replace_valid(state, junctions=junctions)


@dataclass(frozen=True)
class RemoveJunction:
    """Remove a junction (rejecting in-use junctions unless ``cascade_routes=True``).

    When ``cascade_routes=True``, attached routes are removed atomically in the
    same command so a single undo restores both the junction and its routes.
    """

    junction_id: str
    cascade_routes: bool = False

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not any(junction.junction_id == self.junction_id for junction in state.junctions):
            raise _missing("junction", f"junctions[{self.junction_id}]")
        endpoint = RouteEndpoint.junction(self.junction_id)
        if not self.cascade_routes:
            for route in state.routes:
                if route.start_endpoint == endpoint or route.end_endpoint == endpoint:
                    raise StateValidationError(
                        (
                            ValidationIssue(
                                "junction_in_use",
                                f"junctions[{self.junction_id}]",
                                f"junction is referenced by route {route.route_id}",
                            ),
                        )
                    )
        routes = (
            tuple(
                route
                for route in state.routes
                if route.start_endpoint != endpoint and route.end_endpoint != endpoint
            )
            if self.cascade_routes
            else state.routes
        )
        return _replace_valid(
            state,
            junctions=tuple(
                junction
                for junction in state.junctions
                if junction.junction_id != self.junction_id
            ),
            routes=routes,
        )


@dataclass(frozen=True)
class SetBase:
    base: Base

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.base, Base):
            raise StateValidationError(
                (ValidationIssue("invalid_type", "base", "expected a Base"),)
            )
        if self.base.faction is Faction.BE:
            previous = state.be_base
            routes = (
                _move_attached_routes(
                    state.routes,
                    RouteEndpoint.base(Faction.BE),
                    self.base.x - previous.x,
                    self.base.y - previous.y,
                )
                if previous is not None
                else state.routes
            )
            return _replace_valid(state, be_base=self.base, routes=routes)
        if self.base.faction is Faction.NF:
            previous = state.nf_base
            routes = (
                _move_attached_routes(
                    state.routes,
                    RouteEndpoint.base(Faction.NF),
                    self.base.x - previous.x,
                    self.base.y - previous.y,
                )
                if previous is not None
                else state.routes
            )
            return _replace_valid(state, nf_base=self.base, routes=routes)
        raise StateValidationError(
            (ValidationIssue("invalid_enum", "base.faction", "unsupported faction"),)
        )


@dataclass(frozen=True)
class RemoveBase(Command):
    """Remove one faction base (rejecting in-use bases unless ``cascade_routes=True``).

    When ``cascade_routes=True``, attached routes are removed atomically in the
    same command so a single undo restores both the base and its routes.
    """

    faction: Faction
    cascade_routes: bool = False

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if self.faction is Faction.BE:
            if state.be_base is None:
                raise _missing("base", "be_base")
            field_name = "be_base"
        elif self.faction is Faction.NF:
            if state.nf_base is None:
                raise _missing("base", "nf_base")
            field_name = "nf_base"
        else:
            raise StateValidationError(
                (ValidationIssue("invalid_enum", "faction", "unsupported faction"),)
            )
        endpoint = RouteEndpoint.base(self.faction)
        if not self.cascade_routes:
            for route in state.routes:
                if route.start_endpoint == endpoint or route.end_endpoint == endpoint:
                    raise StateValidationError(
                        (
                            ValidationIssue(
                                "base_in_use",
                                field_name,
                                f"base {self.faction.value} is referenced by route {route.route_id}",
                            ),
                        )
                    )
        routes = (
            tuple(
                route
                for route in state.routes
                if route.start_endpoint != endpoint and route.end_endpoint != endpoint
            )
            if self.cascade_routes
            else state.routes
        )
        starter_overrides = tuple(
            item for item in state.starter_building_overrides if item.faction is not self.faction
        )
        return _replace_valid(
            state,
            **{
                field_name: None,
                "routes": routes,
                "starter_building_overrides": starter_overrides,
            },
        )


@dataclass(frozen=True)
class UpdateBase:
    """Update elevation (``base_height``), ``auto_height``, and/or pad ``radius_hu`` of one configured faction base."""

    faction: Faction
    base_height: float | None = None
    auto_height: bool | None = None
    radius_hu: float | None = None
    clear_radius: bool = False

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if self.faction is Faction.BE:
            existing = state.be_base
            if existing is None:
                raise _missing("base", "be_base")
            field_name = "be_base"
        elif self.faction is Faction.NF:
            existing = state.nf_base
            if existing is None:
                raise _missing("base", "nf_base")
            field_name = "nf_base"
        else:
            raise StateValidationError(
                (ValidationIssue("invalid_enum", "faction", "unsupported faction"),)
            )
        changes: dict[str, object] = {}
        if self.base_height is not None:
            changes["base_height"] = self.base_height
        if self.auto_height is not None and hasattr(existing, "auto_height"):
            changes["auto_height"] = self.auto_height
        if self.clear_radius:
            changes["radius_hu"] = None
        elif self.radius_hu is not None:
            changes["radius_hu"] = self.radius_hu
        updated = replace(existing, **changes) if changes else existing
        return _replace_valid(state, **{field_name: updated})


@dataclass(frozen=True)
class SetBorderStyle:
    """Change the saved perimeter appearance as one undoable state edit."""

    style: BorderStyle

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.style, BorderStyle):
            raise _invalid("border_style", "invalid_type", "expected a BorderStyle")
        return _replace_valid(state, border_style=self.style)


@dataclass(frozen=True)
class SetMatchSettings:
    """Set the tickets and resources both teams start with as one undoable edit."""

    starting_tickets: int
    starting_resources: int

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        return _replace_valid(
            state, starting_tickets=self.starting_tickets, starting_resources=self.starting_resources
        )


@dataclass(frozen=True)
class SetSkybox:
    """Set or clear the project's custom 2D skybox as one undoable edit (D-141).

    The skybox is appearance only: it never invalidates generated terrain.
    """

    skybox: SkyboxSettings | None

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if self.skybox is not None and not isinstance(self.skybox, SkyboxSettings):
            raise _invalid("skybox", "invalid_type", "expected SkyboxSettings or None")
        return _replace_valid(state, skybox=self.skybox)


@dataclass(frozen=True)
class SetTextures:
    """Set or clear the project's non-destructive texture configuration as one undoable edit.

    Texture slots, presets, and overrides never invalidate generated terrain heights.
    """

    textures: TextureSettings | None

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if self.textures is not None and not isinstance(self.textures, TextureSettings):
            raise _invalid("textures", "invalid_type", "expected TextureSettings or None")
        normalized = None if (self.textures is None or self.textures.is_empty()) else self.textures
        return _replace_valid(state, textures=normalized)


@dataclass(frozen=True)
class SetTerrainSettings:
    """Replace persistent terrain generation settings atomically.

    Existing generated terrain is deliberately cleared because it no longer
    represents the new request.  The previous result remains available to
    History for one-step undo.
    """

    settings: TerrainSettings

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.settings, TerrainSettings):
            raise _invalid("terrain_settings", "invalid_type", "expected TerrainSettings")
        return _replace_valid(state, terrain_settings=self.settings, terrain_result=None)


@dataclass(frozen=True)
class SetWalkabilityModeCommand:
    """Switch walkability zones OFF or AUTO (D-103) as one undoable step.

    The generator consumes the mode, so the previous terrain result is cleared,
    exactly as ``SetTerrainSettings`` does.
    """

    mode: WalkabilityMode

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.mode, WalkabilityMode):
            raise _invalid("walkability_mode", "invalid_type", "expected a WalkabilityMode")
        return _replace_valid(
            state,
            terrain_settings=replace(state.terrain_settings, walkability_mode=self.mode),
            terrain_result=None,
        )


@dataclass(frozen=True)
class ReplaceWalkabilityOverridesCommand:
    """Replace the full set of ``(x, y, walkable)`` overrides (D-103) atomically.

    The whole tuple is replaced, so undo restores the previous override set.
    Element-level checks (finite x/y, boolean walkable) are performed by the
    central validation; an invalid tuple raises ``StateValidationError`` and
    leaves the state unchanged. Terrain is cleared as in ``SetTerrainSettings``.
    """

    overrides: tuple[tuple[float, float, bool], ...]

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.overrides, tuple):
            raise _invalid(
                "walkability_overrides",
                "invalid_walkability_override",
                "expected a tuple of (x, y, walkable)",
            )
        return _replace_valid(
            state,
            terrain_settings=replace(state.terrain_settings, walkability_overrides=self.overrides),
            terrain_result=None,
        )


@dataclass(frozen=True)
class AddWalkabilityBrushStrokes:
    """Append one or more deterministic free-paint blocked/unblocked brush strokes."""

    strokes: tuple[WalkabilityBrushStroke, ...]

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.strokes, tuple) or not self.strokes:
            raise _invalid(
                "walkability_brush_strokes",
                "invalid_walkability_brush_stroke",
                "expected a non-empty tuple of WalkabilityBrushStroke",
            )
        new_settings = replace(
            state.terrain_settings,
            walkability_brush_strokes=state.terrain_settings.walkability_brush_strokes + self.strokes,
        )
        return _replace_valid(state, terrain_settings=new_settings, terrain_result=None)


@dataclass(frozen=True)
class ClearWalkabilityEdits:
    """Remove all manual walkability overrides and free-paint blocked brush strokes."""

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if (
            not state.terrain_settings.walkability_overrides
            and not state.terrain_settings.walkability_brush_strokes
        ):
            return state
        return _replace_valid(
            state,
            terrain_settings=replace(
                state.terrain_settings,
                walkability_overrides=(),
                walkability_brush_strokes=(),
            ),
            terrain_result=None,
        )


@dataclass(frozen=True)
class AddSculptStrokes:
    """Append one or more deterministic sculpt strokes (D-146).

    When ``update_terrain`` is True and ``state.terrain_result`` is present, the
    strokes are also applied directly to ``state.terrain_result`` so interactive
    sculpting stays live and bit-identical to full regeneration.
    """

    strokes: tuple[SculptStroke, ...]
    update_terrain: bool = False

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.strokes, tuple) or not self.strokes:
            raise _invalid("sculpt_strokes", "invalid_sculpt_stroke", "expected a non-empty tuple of SculptStroke")
        new_settings = replace(
            state.terrain_settings,
            sculpt_strokes=state.terrain_settings.sculpt_strokes + self.strokes,
        )
        new_terrain = (
            apply_sculpt_strokes_to_terrain(state.terrain_result, self.strokes)
            if self.update_terrain and state.terrain_result is not None
            else None
        )
        return _replace_valid(state, terrain_settings=new_settings, terrain_result=new_terrain)


@dataclass(frozen=True)
class ClearSculptStrokes:
    """Remove all manual sculpt strokes from terrain settings (invalidates terrain)."""

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not state.terrain_settings.sculpt_strokes:
            return state
        return _replace_valid(
            state,
            terrain_settings=replace(state.terrain_settings, sculpt_strokes=()),
            terrain_result=None,
        )


@dataclass(frozen=True)
class CompoundCommand:
    """Apply several commands atomically as one undo/redo step (e.g., symmetry edits)."""

    commands: tuple[Command, ...]

    def apply(self, state: ProjectState) -> ProjectState:
        current = ensure_valid(state)
        for command in self.commands:
            current = command.apply(current)
        return ensure_valid(current)


@dataclass(frozen=True)
class SetSeed:
    """Change the explicit deterministic seed and invalidate old terrain."""

    seed: int

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise _invalid("seed", "invalid_seed", "seed must be an integer")
        return _replace_valid(state, seed=self.seed, terrain_result=None)


@dataclass(frozen=True)
class SetMapDimensions:
    """Change the world dimensions and invalidate the old heightfield.

    When ``scale_layout`` is true, existing bases, resources, junctions, routes,
    build plots and walkability overrides are scaled proportionally around the
    map centre so the layout keeps its relative position on the new map.
    """

    width_hu: float
    height_hu: float
    scale_layout: bool = False

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not self.scale_layout:
            new_w = float(self.width_hu) if (not isinstance(self.width_hu, bool) and isinstance(self.width_hu, (int, float)) and math.isfinite(self.width_hu) and self.width_hu > 0.0) else None
            new_h = float(self.height_hu) if (not isinstance(self.height_hu, bool) and isinstance(self.height_hu, (int, float)) and math.isfinite(self.height_hu) and self.height_hu > 0.0) else None
            if new_w is not None and new_h is not None:
                half_w = new_w * 0.5
                half_h = new_h * 0.5
                clamped_props = tuple(
                    replace(
                        prop,
                        x=max(-half_w, min(half_w, float(prop.x))),
                        y=max(-half_h, min(half_h, float(prop.y))),
                    )
                    for prop in state.manual_props
                )
                clamped_structs = tuple(
                    replace(
                        s,
                        x=max(-half_w, min(half_w, float(s.x))),
                        y=max(-half_h, min(half_h, float(s.y))),
                    )
                    for s in state.structures
                )
                return _replace_valid(
                    state,
                    map_width_hu=self.width_hu,
                    map_height_hu=self.height_hu,
                    manual_props=clamped_props,
                    structures=clamped_structs,
                    terrain_result=None,
                )
            return _replace_valid(
                state,
                map_width_hu=self.width_hu,
                map_height_hu=self.height_hu,
                terrain_result=None,
            )
        if (
            isinstance(self.width_hu, bool)
            or isinstance(self.height_hu, bool)
            or not isinstance(self.width_hu, (int, float))
            or not isinstance(self.height_hu, (int, float))
            or not math.isfinite(self.width_hu)
            or not math.isfinite(self.height_hu)
            or self.width_hu <= 0.0
            or self.height_hu <= 0.0
        ):
            return _replace_valid(
                state,
                map_width_hu=self.width_hu,
                map_height_hu=self.height_hu,
                terrain_result=None,
            )
        scale_x = float(self.width_hu) / float(state.map_width_hu)
        scale_y = float(self.height_hu) / float(state.map_height_hu)
        be_base = (
            replace(state.be_base, x=state.be_base.x * scale_x, y=state.be_base.y * scale_y)
            if state.be_base is not None
            else None
        )
        nf_base = (
            replace(state.nf_base, x=state.nf_base.x * scale_x, y=state.nf_base.y * scale_y)
            if state.nf_base is not None
            else None
        )
        resources = tuple(
            replace(resource, x=resource.x * scale_x, y=resource.y * scale_y)
            for resource in state.resources
        )
        junctions = tuple(
            replace(junction, x=junction.x * scale_x, y=junction.y * scale_y)
            for junction in state.junctions
        )
        routes = tuple(
            replace(
                route,
                points=tuple(Point2D(point.x * scale_x, point.y * scale_y) for point in route.points),
                control_points=(
                    tuple(Point2D(point.x * scale_x, point.y * scale_y) for point in route.control_points)
                    if route.control_points is not None
                    else None
                ),
            )
            for route in state.routes
        )
        build_plots = tuple(
            replace(plot, x=plot.x * scale_x, y=plot.y * scale_y)
            for plot in state.build_plots
        )
        overrides = tuple(
            (ox * scale_x, oy * scale_y, walkable)
            for ox, oy, walkable in state.terrain_settings.walkability_overrides
        )
        scale_r = math.sqrt(scale_x * scale_y)
        brush_strokes = tuple(
            replace(
                stroke,
                points=tuple(Point2D(pt.x * scale_x, pt.y * scale_y) for pt in stroke.points),
                radius_hu=stroke.radius_hu * scale_r,
            )
            for stroke in state.terrain_settings.walkability_brush_strokes
        )
        sculpt_strokes = tuple(
            replace(
                stroke,
                points=tuple(Point2D(pt.x * scale_x, pt.y * scale_y) for pt in stroke.points),
                radius_hu=stroke.radius_hu * scale_r,
            )
            for stroke in state.terrain_settings.sculpt_strokes
        )
        terrain_settings = (
            replace(
                state.terrain_settings,
                walkability_overrides=overrides,
                walkability_brush_strokes=brush_strokes,
                sculpt_strokes=sculpt_strokes,
            )
            if (
                overrides != state.terrain_settings.walkability_overrides
                or brush_strokes != state.terrain_settings.walkability_brush_strokes
                or sculpt_strokes != state.terrain_settings.sculpt_strokes
            )
            else state.terrain_settings
        )
        textures = state.textures
        if textures is not None and textures.paint_strokes:
            scaled_paint = tuple(
                replace(
                    stroke,
                    points=tuple(Point2D(pt.x * scale_x, pt.y * scale_y) for pt in stroke.points),
                    radius_hu=stroke.radius_hu * scale_r,
                )
                for stroke in textures.paint_strokes
            )
            textures = replace(textures, paint_strokes=scaled_paint)
        prop_zones = tuple(
            replace(
                zone,
                points=tuple(Point2D(pt.x * scale_x, pt.y * scale_y) for pt in zone.points),
            )
            for zone in state.prop_zones
        )
        erase_strokes = tuple(
            replace(
                stroke,
                points=tuple(Point2D(pt.x * scale_x, pt.y * scale_y) for pt in stroke.points),
                radius_hu=stroke.radius_hu * scale_r,
            )
            for stroke in state.foliage_erase_strokes
        )
        manual_props = tuple(
            replace(prop, x=prop.x * scale_x, y=prop.y * scale_y)
            for prop in state.manual_props
        )
        gen_overrides = tuple(
            replace(
                ov,
                replacement=(
                    replace(ov.replacement, x=ov.replacement.x * scale_x, y=ov.replacement.y * scale_y)
                    if ov.replacement is not None
                    else None
                ),
            )
            for ov in state.generated_prop_overrides
        )
        structures = tuple(
            replace(s, x=s.x * scale_x, y=s.y * scale_y)
            for s in state.structures
        )
        return _replace_valid(
            state,
            map_width_hu=self.width_hu,
            map_height_hu=self.height_hu,
            be_base=be_base,
            nf_base=nf_base,
            resources=resources,
            junctions=junctions,
            routes=routes,
            build_plots=build_plots,
            manual_props=manual_props,
            generated_prop_overrides=gen_overrides,
            prop_zones=prop_zones,
            foliage_erase_strokes=erase_strokes,
            structures=structures,
            textures=textures,
            terrain_settings=terrain_settings,
            terrain_result=None,
        )


@dataclass(frozen=True)
class ReplaceTerrain:
    """Replace the retained generated result as one undoable operation."""

    terrain_result: TerrainResult | None

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if self.terrain_result is not None and not isinstance(self.terrain_result, TerrainResult):
            raise _invalid("terrain_result", "invalid_type", "expected a TerrainResult or null")
        return _replace_valid(state, terrain_result=self.terrain_result)


@dataclass(frozen=True)
class ReplaceTerrainWorkflow:
    """Commit one generation snapshot together with its generation inputs.

    The generation state is the immutable request snapshot used by the
    worker.  Keeping the input replacement and the resulting terrain in one
    command prevents a seed/settings edit and the resulting terrain from
    becoming separate undo steps.
    """

    generation_state: ProjectState
    terrain_result: TerrainResult

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        ensure_valid(self.generation_state)
        if self.generation_state.terrain_result is not None:
            raise _invalid(
                "generation_state.terrain_result",
                "unexpected_terrain_result",
                "generation state must not contain a committed terrain result",
            )
        if not isinstance(self.terrain_result, TerrainResult):
            raise _invalid("terrain_result", "invalid_type", "expected a TerrainResult")
        return _replace_valid(
            state,
            map_width_hu=self.generation_state.map_width_hu,
            map_height_hu=self.generation_state.map_height_hu,
            seed=self.generation_state.seed,
            be_base=self.generation_state.be_base,
            nf_base=self.generation_state.nf_base,
            resources=self.generation_state.resources,
            routes=self.generation_state.routes,
            terrain_settings=self.generation_state.terrain_settings,
            junctions=self.generation_state.junctions,
            build_plots=self.generation_state.build_plots,
            terrain_result=self.terrain_result,
        )


@dataclass(frozen=True)
class SetTerrainAnalysisSettings:
    """Change analysis presentation settings without regenerating terrain."""

    settings: TerrainAnalysisSettings

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.settings, TerrainAnalysisSettings):
            raise _invalid("terrain_analysis_settings", "invalid_type", "expected TerrainAnalysisSettings")
        return _replace_valid(state, terrain_analysis_settings=self.settings)


@dataclass(frozen=True)
class SetMinimapSettings:
    """Change persistent minimap output dimensions without changing terrain."""

    output_width_px: int
    output_height_px: int

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        return _replace_valid(
            state,
            minimap_width_px=self.output_width_px,
            minimap_height_px=self.output_height_px,
        )


@dataclass(frozen=True)
class SetExportGeometrySettings:
    """Change Source displacement export geometry options without invalidating terrain."""

    export_disp_power: int | None
    export_tile_width_hu: float
    export_brush_depth_hu: float
    export_z_offset_hu: float | None = None
    enable_terrain_vis_blockers: bool | None = None

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        changes: dict[str, object] = {
            "export_disp_power": self.export_disp_power,
            "export_tile_width_hu": self.export_tile_width_hu,
            "export_brush_depth_hu": self.export_brush_depth_hu,
        }
        if self.export_z_offset_hu is not None:
            changes["export_z_offset_hu"] = self.export_z_offset_hu
        if self.enable_terrain_vis_blockers is not None:
            changes["enable_terrain_vis_blockers"] = self.enable_terrain_vis_blockers
        return _replace_valid(state, **changes)


@dataclass(frozen=True)
class SetSkybox3DSettings:
    """Change 3D skybox horizon ring options without invalidating generated terrain."""

    enabled: bool
    ridge_scale: float = 1.0
    inner_power: int = 3

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        return _replace_valid(
            state,
            skybox_3d_enabled=bool(self.enabled),
            skybox_3d_ridge_scale=float(self.ridge_scale),
            skybox_3d_inner_power=int(self.inner_power),
        )


@dataclass(frozen=True)
class AddRoute:
    route: Route

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        return _replace_valid(state, routes=state.routes + (self.route,))


@dataclass(frozen=True)
class AddRouteWithConnections:
    """Add a route and atomically connect it to existing route geometry.

    A ``RouteAttachment`` is an explicit editing request at one exact point of
    an existing route. It creates a stable Junction, splits that route, and
    assigns endpoint references to every resulting route segment. Direct
    ``RouteEndpoint`` values retain the normal Phase-2 semantics.
    """

    route_id: str
    route_type: RouteType
    points: tuple[Point2D, ...]
    width_hu: float
    start_connection: RouteEndpoint | RouteAttachment | None
    end_connection: RouteEndpoint | RouteAttachment | None
    height_variation: float = 0.0
    prop_tree_multiplier: float = 1.0
    prop_rock_multiplier: float = 1.0
    prop_bush_multiplier: float = 1.0
    floor_undulation_hu: float | None = None

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.points, (list, tuple)) or len(self.points) < 2:
            raise _invalid("points", "too_few_points", "route needs at least two points")
        connections = (self.start_connection, self.end_connection)
        attachments: list[tuple[int, RouteAttachment, _RouteLocation]] = []
        resolved_endpoints: list[RouteEndpoint | None] = []
        route_by_id = {route.route_id: route for route in state.routes}

        for connection_index, connection in enumerate(connections):
            if connection is None:
                resolved_endpoints.append(None)
                continue
            if isinstance(connection, RouteEndpoint):
                resolved_endpoints.append(connection)
                continue
            if not isinstance(connection, RouteAttachment):
                raise _invalid(
                    f"connections[{connection_index}]",
                    "invalid_type",
                    "expected a RouteEndpoint, RouteAttachment, or None",
                )
            route = route_by_id.get(connection.route_id)
            if route is None:
                raise _missing("route", f"routes[{connection.route_id}]")
            location = _locate_route_point(route, connection.point)
            if not _same_point(self.points[0 if connection_index == 0 else -1], location.point):
                raise _invalid(
                    f"connections[{connection_index}]",
                    "route_geometry_mismatch",
                    "new route endpoint must equal the selected point on the existing route",
                )
            attachments.append((connection_index, connection, location))
            resolved_endpoints.append(RouteEndpoint.junction(""))

        if not attachments:
            return AddRoute(
                Route(
                    self.route_id,
                    self.route_type,
                    tuple(self.points),
                    self.width_hu,
                    resolved_endpoints[0],
                    resolved_endpoints[1],
                    height_variation=self.height_variation,
                    prop_tree_multiplier=self.prop_tree_multiplier,
                    prop_rock_multiplier=self.prop_rock_multiplier,
                    prop_bush_multiplier=self.prop_bush_multiplier,
                    floor_undulation_hu=self.floor_undulation_hu,
                )
            ).apply(state)

        grouped: dict[str, list[tuple[int, RouteAttachment, _RouteLocation]]] = {}
        for attachment in attachments:
            grouped.setdefault(attachment[1].route_id, []).append(attachment)
        for route_id, group in grouped.items():
            group.sort(key=lambda item: (item[2].distance_hu, item[0]))
            for previous, current in zip(group, group[1:]):
                if math.isclose(
                    previous[2].distance_hu,
                    current[2].distance_hu,
                    rel_tol=0.0,
                    abs_tol=_NUMERIC_TOLERANCE,
                ):
                    raise _invalid(
                        f"routes[{route_id}]",
                        "duplicate_route_attachment",
                        "a route cannot be attached twice at the same point in one operation",
                    )

        used_junction_ids = {junction.junction_id for junction in state.junctions}
        ordered_attachments = sorted(
            attachments,
            key=lambda item: (item[1].route_id, item[2].distance_hu, item[0]),
        )
        split_markers: dict[str, list[tuple[_RouteLocation, Junction]]] = {}
        created_junctions: list[Junction] = []
        for connection_index, connection, location in ordered_attachments:
            junction = Junction(
                _next_id("junction", used_junction_ids),
                location.point.x,
                location.point.y,
                height_variation=float(state.default_height_variation_hu),
            )
            created_junctions.append(junction)
            split_markers.setdefault(connection.route_id, []).append((location, junction))
            resolved_endpoints[connection_index] = RouteEndpoint.junction(junction.junction_id)

        used_route_ids = {route.route_id for route in state.routes}
        if self.route_id in used_route_ids:
            raise _invalid("route_id", "duplicate_id", "route ID is already in use")
        used_route_ids.add(self.route_id)

        def next_split_route_id(route_id: str) -> str:
            return _next_id(f"{route_id}-split", used_route_ids)

        split_routes = {
            route_id: _split_route(route_by_id[route_id], tuple(markers), lambda rid=route_id: next_split_route_id(rid))
            for route_id, markers in sorted(split_markers.items())
        }
        new_route_points = list(self.points)
        for connection_index, connection, location in attachments:
            new_route_points[0 if connection_index == 0 else -1] = location.point
        new_route = Route(
            self.route_id,
            self.route_type,
            tuple(new_route_points),
            self.width_hu,
            resolved_endpoints[0],
            resolved_endpoints[1],
            height_variation=self.height_variation,
            prop_tree_multiplier=self.prop_tree_multiplier,
            prop_rock_multiplier=self.prop_rock_multiplier,
            prop_bush_multiplier=self.prop_bush_multiplier,
            floor_undulation_hu=self.floor_undulation_hu,
        )

        routes: list[Route] = []
        for route in state.routes:
            routes.extend(split_routes.get(route.route_id, (route,)))
        routes.append(new_route)
        return _replace_valid(
            state,
            junctions=state.junctions + tuple(created_junctions),
            routes=tuple(routes),
        )


@dataclass(frozen=True)
class AddSymmetricRouteWithConnections:
    """Atomically add a route and its mirrored counterpart under ``symmetry_mode``."""

    route_id: str
    mirror_route_id: str
    route_type: RouteType
    points: tuple[Point2D, ...]
    width_hu: float
    start_connection: RouteEndpoint | RouteAttachment | None
    end_connection: RouteEndpoint | RouteAttachment | None
    symmetry_mode: SymmetryMode
    height_variation: float = 0.0
    prop_tree_multiplier: float = 1.0
    prop_rock_multiplier: float = 1.0
    prop_bush_multiplier: float = 1.0
    floor_undulation_hu: float | None = None

    def apply(self, state: ProjectState) -> ProjectState:
        primary = AddRouteWithConnections(
            self.route_id,
            self.route_type,
            self.points,
            self.width_hu,
            self.start_connection,
            self.end_connection,
            height_variation=self.height_variation,
            prop_tree_multiplier=self.prop_tree_multiplier,
            prop_rock_multiplier=self.prop_rock_multiplier,
            prop_bush_multiplier=self.prop_bush_multiplier,
            floor_undulation_hu=self.floor_undulation_hu,
        )
        mid_state = primary.apply(state)
        if self.symmetry_mode is SymmetryMode.OFF:
            return mid_state

        from .symmetry import is_self_symmetric_polyline, mirror_route_connection, symmetric_point

        if is_self_symmetric_polyline(self.points, self.symmetry_mode):
            return mid_state
        m_start = mirror_route_connection(mid_state, self.start_connection, self.points[0], self.symmetry_mode)
        m_end = mirror_route_connection(mid_state, self.end_connection, self.points[-1], self.symmetry_mode)
        if m_start is None or m_end is None:
            return mid_state
        m_start_conn, m_start_pt = m_start
        m_end_conn, m_end_pt = m_end
        if _same_point(m_start_pt, m_end_pt):
            return mid_state
        interior = tuple(
            symmetric_point(pt, self.symmetry_mode) or pt
            for pt in self.points[1:-1]
        )
        mirrored_points = (m_start_pt, *interior, m_end_pt)
        mirror_cmd = AddRouteWithConnections(
            self.mirror_route_id,
            self.route_type,
            mirrored_points,
            self.width_hu,
            m_start_conn,
            m_end_conn,
            height_variation=self.height_variation,
            prop_tree_multiplier=self.prop_tree_multiplier,
            prop_rock_multiplier=self.prop_rock_multiplier,
            prop_bush_multiplier=self.prop_bush_multiplier,
            floor_undulation_hu=self.floor_undulation_hu,
        )
        try:
            return mirror_cmd.apply(mid_state)
        except StateValidationError:
            return mid_state


@dataclass(frozen=True)
class RemoveRoute:
    route_id: str

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not any(route.route_id == self.route_id for route in state.routes):
            raise _missing("route", f"routes[{self.route_id}]")
        return _replace_valid(
            state,
            routes=tuple(route for route in state.routes if route.route_id != self.route_id),
        )


@dataclass(frozen=True)
class UpdateRoute:
    route: Route

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.route, Route):
            raise StateValidationError(
                (ValidationIssue("invalid_type", "route", "expected a Route"),)
            )
        if not any(route.route_id == self.route.route_id for route in state.routes):
            raise _missing("route", f"routes[{self.route.route_id}]")
        routes = tuple(
            self.route if route.route_id == self.route.route_id else route
            for route in state.routes
        )
        return _replace_valid(state, routes=routes)


@dataclass(frozen=True)
class MoveRoute:
    route_id: str
    delta_x: float
    delta_y: float

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        route = next((route for route in state.routes if route.route_id == self.route_id), None)
        if route is None:
            raise _missing("route", f"routes[{self.route_id}]")
        moved = replace(
            route,
            points=tuple(
                Point2D(point.x + self.delta_x, point.y + self.delta_y)
                for point in route.points
            ),
            control_points=(
                tuple(
                    Point2D(point.x + self.delta_x, point.y + self.delta_y)
                    for point in route.control_points
                )
                if route.control_points is not None
                else None
            ),
        )
        return UpdateRoute(moved).apply(state)


@dataclass(frozen=True)
class RegisterMprefabDefinition:
    """Register or update an imported ``.mprefab`` definition without invalidating terrain."""

    definition: MprefabDefinition

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.definition, MprefabDefinition):
            raise _invalid("definition", "invalid_type", "expected an MprefabDefinition")
        kept = [d for d in state.mprefab_definitions if d.asset_id != self.definition.asset_id]
        kept.append(self.definition)
        kept.sort(key=lambda d: d.asset_id)
        return _replace_valid(state, mprefab_definitions=tuple(kept))


@dataclass(frozen=True)
class RemoveMprefabDefinition:
    """Remove an ``.mprefab`` definition (and optionally its placed instances) without invalidating terrain."""

    asset_id: str
    remove_instances: bool = True

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not any(d.asset_id == self.asset_id for d in state.mprefab_definitions):
            raise _missing("mprefab_definition", f"mprefab_definitions[{self.asset_id}]")
        defs = tuple(d for d in state.mprefab_definitions if d.asset_id != self.asset_id)
        insts = (
            tuple(i for i in state.mprefab_instances if i.asset_id != self.asset_id)
            if self.remove_instances
            else state.mprefab_instances
        )
        return _replace_valid(state, mprefab_definitions=defs, mprefab_instances=insts)


@dataclass(frozen=True)
class AddMprefabInstance:
    """Add one placed ``.mprefab`` instance without invalidating terrain."""

    instance: MprefabInstance

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.instance, MprefabInstance):
            raise _invalid("instance", "invalid_type", "expected an MprefabInstance")
        return _replace_valid(state, mprefab_instances=state.mprefab_instances + (self.instance,))


@dataclass(frozen=True)
class MoveMprefabInstance:
    """Move one placed ``.mprefab`` instance in XY without invalidating terrain."""

    instance_id: str
    x: float
    y: float

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        target = next((i for i in state.mprefab_instances if i.instance_id == self.instance_id), None)
        if target is None:
            raise _missing("mprefab_instance", f"mprefab_instances[{self.instance_id}]")
        moved = replace(target, x=float(self.x), y=float(self.y))
        return UpdateMprefabInstance(moved).apply(state)


@dataclass(frozen=True)
class UpdateMprefabInstance:
    """Update one placed ``.mprefab`` instance in place without invalidating terrain."""

    instance: MprefabInstance

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.instance, MprefabInstance):
            raise _invalid("instance", "invalid_type", "expected an MprefabInstance")
        if not any(i.instance_id == self.instance.instance_id for i in state.mprefab_instances):
            raise _missing("mprefab_instance", f"mprefab_instances[{self.instance.instance_id}]")
        updated = tuple(
            self.instance if i.instance_id == self.instance.instance_id else i
            for i in state.mprefab_instances
        )
        return _replace_valid(state, mprefab_instances=updated)


@dataclass(frozen=True)
class RemoveMprefabInstance:
    """Delete one placed ``.mprefab`` instance without invalidating terrain."""

    instance_id: str

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not any(i.instance_id == self.instance_id for i in state.mprefab_instances):
            raise _missing("mprefab_instance", f"mprefab_instances[{self.instance_id}]")
        return _replace_valid(
            state,
            mprefab_instances=tuple(i for i in state.mprefab_instances if i.instance_id != self.instance_id),
        )


@dataclass(frozen=True)
class ReplaceMprefabInstances:
    """Atomically replace ``mprefab_instances`` (e.g. symmetry sync / mirror) without invalidating terrain."""

    instances: tuple[MprefabInstance, ...]

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        return _replace_valid(state, mprefab_instances=tuple(self.instances))
