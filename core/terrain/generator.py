"""Deterministic, headless Phase-4 terrain generation."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np

from ..build_plots import resource_barracks_pads
from ..errors import TerrainGenerationError
from ..layout import Base, EndpointKind, Faction, Point2D, Route, RouteEndpoint
from ..project_state import ProjectState
from ..seamless_live_workflow import is_clean_canvas_profile
from ..terrain_settings import ACTIVE_LANDSCAPE_STYLES, LAYOUT_SHAPED_STYLES, TerrainStyle, WalkabilityMode
from ..validation import ensure_valid
from .canyon import generate_canyon
from .coast import generate_coast
from .custom_heightmap import generate_custom_heightmap, probe_heightmap_dimensions
from .flat import generate_flat
from .geology import effective_base_radius_hu, effective_resource_radius_hu, is_base_route_connected
from .heightfield import GridSampling, HeightField
from .highlands import generate_highlands
from .hills import generate_hills
from .islands import generate_islands
from .mesa import generate_mesa
from .mountain_fortress import generate_mountain_fortress
from .ramps import DEFAULT_RAMP_MAX_SLOPE_DEG, carve_route_ramps
from .results import TerrainMetadata, TerrainResult
from .road import apply_element_floor_undulation, apply_element_height_variation, carve_protected_routes
from .sculpt import apply_sculpt_strokes
from .track_bench import level_track_bench
from .walkability import WalkabilityOverride, WalkabilityResult, enforce_walkability


# Route-resolving raster (D-101).  Measured on the medium Classic canyon
# candidate (28672 x 20480 HU, CLIFF walls, 640 HU resource branches): with
# 448 HU cells no resource cell passed a 30 degree slope profile, with
# 224 HU cells 0-3 of 8, with 112 HU cells all 8.  The ratio is a testable
# hypothesis, not an engine rule.
ROUTE_CELLS_PER_WIDTH = 5.0
MIN_AUTO_GRID_CELLS = 64
MAX_AUTO_GRID_CELLS = 512
# Displacement reserve (D-098: 1024 = 50 % of dispinfo) at Power 3 (8 x 8 cells per
# tile, D-101): 1024 tiles x 64 cells.  The automatic raster never exceeds this cell
# count, so Preview = Export stays inside the reserve; routes the coarser raster cannot
# resolve are reported by the terrain analyzer (D-109).
MAX_AUTO_GRID_CELL_COUNT = 1024 * 8 * 8


def _power_of_two_cells(extent_hu: float, spacing_hu: float) -> int:
    needed = max(1, math.ceil(extent_hu / spacing_hu))
    cells = MIN_AUTO_GRID_CELLS
    while cells < needed and cells < MAX_AUTO_GRID_CELLS:
        cells *= 2
    return cells


def route_resolving_sampling(state: ProjectState) -> GridSampling:
    """Grid fine enough for canyon routes, Mountain Fortress architecture, and custom heightmaps.

    Cell counts are powers of two (grid = cells + 1) so the aligned Source export (D-096)
    can use whole displacement tiles. The grid is capped at ``MAX_AUTO_GRID_CELL_COUNT``
    (e.g. 257x257 square = 65,536 cells = 1024 Power-3 displacements).
    """

    hm_dims = probe_heightmap_dimensions(state.terrain_settings.heightmap_path)
    is_clean_canvas = is_clean_canvas_profile(getattr(state.terrain_settings, "geology_profile", "default"))
    is_mountain_fortress = state.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS
    has_routes = state.terrain_settings.style in LAYOUT_SHAPED_STYLES and bool(state.routes)
    if not has_routes and hm_dims is None and not is_mountain_fortress and not is_clean_canvas:
        return GridSampling()
    cells_x = 256 if (is_mountain_fortress or is_clean_canvas) else MIN_AUTO_GRID_CELLS
    cells_y = 256 if (is_mountain_fortress or is_clean_canvas) else MIN_AUTO_GRID_CELLS
    if has_routes:
        narrowest = min(float(route.width_hu) for route in state.routes)
        spacing = narrowest / ROUTE_CELLS_PER_WIDTH
        cells_x = max(cells_x, _power_of_two_cells(state.map_width_hu, spacing))
        cells_y = max(cells_y, _power_of_two_cells(state.map_height_hu, spacing))
    if hm_dims is not None:
        img_w, img_h = hm_dims
        cells_x = max(cells_x, _power_of_two_cells(float(max(img_w - 1, 1)), 1.0))
        cells_y = max(cells_y, _power_of_two_cells(float(max(img_h - 1, 1)), 1.0))
    while cells_x * cells_y > MAX_AUTO_GRID_CELL_COUNT:
        if cells_x >= cells_y:
            cells_x //= 2
        else:
            cells_y //= 2
    return GridSampling(grid_width=cells_x + 1, grid_height=cells_y + 1)


def _resolve_sampling(
    sampling: GridSampling | None,
    grid_width: int | None,
    grid_height: int | None,
    state: ProjectState | None = None,
) -> GridSampling:
    if sampling is not None and (grid_width is not None or grid_height is not None):
        raise TerrainGenerationError("conflicting_sampling", "provide sampling or grid dimensions, not both", "terrain")
    if sampling is not None:
        return sampling
    if (grid_width is None) != (grid_height is None):
        raise TerrainGenerationError("incomplete_sampling", "grid_width and grid_height must be provided together", "terrain")
    if grid_width is None and state is not None:
        return route_resolving_sampling(state)
    return GridSampling(
        grid_width=65 if grid_width is None else grid_width,
        grid_height=65 if grid_height is None else grid_height,
    )


def _anchor_points(state: ProjectState) -> tuple[Point2D, ...]:
    """Bases, resources, junctions, build plots and resource Barracks pads that stay in the play area."""

    return (
        *endpoint_points(state).values(),
        *(Point2D(plot.x, plot.y) for plot in state.build_plots),
        *(center for _res, center, _radius in resource_barracks_pads(state)),
    )


def endpoint_points(state: ProjectState) -> dict[tuple[EndpointKind, str], Point2D]:
    """Position of every node a route may end at: bases, resources, junctions."""

    points: dict[tuple[EndpointKind, str], Point2D] = {}
    if state.be_base is not None:
        points[(EndpointKind.BASE, Faction.BE.value)] = Point2D(state.be_base.x, state.be_base.y)
    if state.nf_base is not None:
        points[(EndpointKind.BASE, Faction.NF.value)] = Point2D(state.nf_base.x, state.nf_base.y)
    points.update(
        {
            (EndpointKind.RESOURCE, resource.resource_id): Point2D(resource.x, resource.y)
            for resource in state.resources
        }
    )
    points.update(
        {
            (EndpointKind.JUNCTION, junction.junction_id): Point2D(junction.x, junction.y)
            for junction in state.junctions
        }
    )
    return points


def _is_base_route_connected(state: ProjectState, base: Base, style_routes: Sequence[Route]) -> bool:
    """Return True when ``base`` is connected to any route explicitly or via legacy unanchored endpoints."""

    del style_routes
    return is_base_route_connected(state, base)


def generate_terrain(
    state: ProjectState,
    *,
    sampling: GridSampling | None = None,
    grid_width: int | None = None,
    grid_height: int | None = None,
    custom_heightmap: Any = None,
    heightmap: Any = None,
    heightmap_min_hu: float | None = None,
    heightmap_max_hu: float | None = None,
) -> TerrainResult:
    """Generate one absolute-HU ``TerrainResult`` from an immutable state.

    ``custom_heightmap`` and ``heightmap`` are equivalent explicit source
    arguments; the latter is retained as a concise convenience alias.  For
    image/array sources the HU range must come from ``TerrainSettings`` or the
    explicit override arguments.  A ``HeightField`` source is already in HU.
    """

    ensure_valid(state)
    if custom_heightmap is not None and heightmap is not None:
        raise TerrainGenerationError("conflicting_heightmap", "provide one custom heightmap source", "terrain")
    if heightmap is not None:
        custom_heightmap = heightmap
    resolved_sampling = _resolve_sampling(sampling, grid_width, grid_height, state)
    settings = state.terrain_settings
    intent_mask = None
    water_level_hu: float | None = None
    open_water_edges: tuple[str, ...] = ()
    barracks_entries = resource_barracks_pads(state)
    barracks_pads = tuple((center, radius) for _res, center, radius in barracks_entries)
    barracks_heights = tuple(float(res.base_height) for res, _center, _radius in barracks_entries)
    # Free-ended lanes (start_endpoint or end_endpoint is None) keep surrounding plateaus intact
    # during base landscape generation so automatic ramps can climb smoothly onto raised terrain,
    # unless the map has no other layout elements yet (blank map sketching).
    network_routes = tuple(
        route for route in state.routes if route.start_endpoint is not None and route.end_endpoint is not None
    )
    free_routes = tuple(
        route for route in state.routes if route.start_endpoint is None or route.end_endpoint is None
    )
    has_other_layout = bool(network_routes or state.bases or state.resources or state.junctions or state.build_plots)
    style_routes = network_routes if (free_routes and has_other_layout) else state.routes

    ordered_bases = state.bases
    base_auto_flags = tuple(bool(b.auto_height) for b in ordered_bases)
    base_connected_flags = tuple(_is_base_route_connected(state, b, style_routes) for b in ordered_bases)
    base_isolated_auto_by_faction = {
        b.faction: (auto and not conn)
        for b, auto, conn in zip(ordered_bases, base_auto_flags, base_connected_flags)
    }
    base_index_by_faction = {b.faction: idx for idx, b in enumerate(ordered_bases)}

    ep_heights: dict[tuple[EndpointKind, str], float] = {}
    ep_radii: dict[tuple[EndpointKind, str], float] = {}
    if state.be_base is not None:
        be_h = float(state.be_base.base_height)
        ep_heights[(EndpointKind.BASE, Faction.BE.value)] = be_h
        ep_radii[(EndpointKind.BASE, Faction.BE.value)] = effective_base_radius_hu(
            state.be_base, settings, fallback_custom_hu=1280.0 if abs(be_h) > 1e-6 else 0.0
        )
    if state.nf_base is not None:
        nf_h = float(state.nf_base.base_height)
        ep_heights[(EndpointKind.BASE, Faction.NF.value)] = nf_h
        ep_radii[(EndpointKind.BASE, Faction.NF.value)] = effective_base_radius_hu(
            state.nf_base, settings, fallback_custom_hu=1280.0 if abs(nf_h) > 1e-6 else 0.0
        )
    for resource in state.resources:
        ep_heights[(EndpointKind.RESOURCE, resource.resource_id)] = float(resource.base_height)
        ep_radii[(EndpointKind.RESOURCE, resource.resource_id)] = effective_resource_radius_hu(resource, settings)
    for junction in state.junctions:
        ep_heights[(EndpointKind.JUNCTION, junction.junction_id)] = float(junction.base_height)
        ep_radii[(EndpointKind.JUNCTION, junction.junction_id)] = (
            float(junction.radius) if junction.radius is not None else float(settings.junction_basin_radius_hu)
        )
    has_custom_node_heights = any(
        abs(h) > 1e-6
        for key, h in ep_heights.items()
        if not (
            key[0] is EndpointKind.BASE
            and base_isolated_auto_by_faction.get(Faction(key[1]), False)
        )
    )

    def _plot_nearest_base(plot) -> Base | None:
        candidates = (
            (state.be_base,)
            if plot.faction is Faction.BE
            else ((state.nf_base,) if plot.faction is Faction.NF else (state.be_base, state.nf_base))
        )
        nearest_base: Base | None = None
        nearest_d = float("inf")
        for base in candidates:
            if base is None:
                continue
            base_reach = max(effective_base_radius_hu(base, settings), 1280.0)
            d = math.hypot(float(plot.x) - float(base.x), float(plot.y) - float(base.y))
            if d <= base_reach + float(plot.radius_hu) and d < nearest_d:
                nearest_d = d
                nearest_base = base
        return nearest_base

    def _plot_inherited_height(plot) -> float:
        nearest = _plot_nearest_base(plot)
        return float(nearest.base_height) if nearest is not None else 0.0

    def _plot_base_index(plot) -> int | None:
        nearest = _plot_nearest_base(plot)
        return base_index_by_faction[nearest.faction] if nearest is not None else None

    layout_kwargs = dict(
        base_points=tuple(Point2D(base.x, base.y) for base in ordered_bases),
        base_pad_radius_hu=settings.base_pad_radius_hu,
        base_pad_radii_hu=tuple(base.radius_hu for base in ordered_bases),
        base_heights=tuple(float(base.base_height) for base in ordered_bases),
        base_auto_flags=base_auto_flags,
        base_connected_flags=base_connected_flags,
        resource_points=tuple(Point2D(resource.x, resource.y) for resource in state.resources),
        resource_pad_radius_hu=settings.resource_pad_radius_hu,
        resource_pad_radii_hu=tuple(resource.radius_hu for resource in state.resources),
        resource_heights=tuple(float(resource.base_height) for resource in state.resources),
        plot_pads=(
            *tuple((Point2D(plot.x, plot.y), plot.radius_hu) for plot in state.build_plots),
            *barracks_pads,
        ),
        plot_heights=(
            *tuple(_plot_inherited_height(plot) for plot in state.build_plots),
            *barracks_heights,
        ),
        plot_base_indices=(
            *tuple(_plot_base_index(plot) for plot in state.build_plots),
            *((None,) * len(barracks_pads)),
        ),
        junction_points=tuple(Point2D(junction.x, junction.y) for junction in state.junctions),
        junction_radii_hu=tuple(junction.radius for junction in state.junctions),
        junction_heights=tuple(float(junction.base_height) for junction in state.junctions),
        endpoint_heights=ep_heights,
        symmetry_mode=state.symmetry_mode,
    )
    if is_clean_canvas_profile(getattr(settings, "geology_profile", "default")):
        values = generate_flat(settings, resolved_sampling)
    elif settings.style is TerrainStyle.FLAT:
        values = generate_flat(settings, resolved_sampling)
    elif settings.style is TerrainStyle.HILLS:
        values = generate_hills(settings, state.seed, resolved_sampling)
    elif settings.style is TerrainStyle.CANYON:
        values, intent_mask = generate_canyon(
            settings,
            style_routes,
            state.seed,
            state.map_width_hu,
            state.map_height_hu,
            resolved_sampling,
            endpoint_points(state),
            **layout_kwargs,
            endpoint_radii=ep_radii,
            return_intent=True,
        )
    elif settings.style is TerrainStyle.COAST:
        values, intent_mask, water_level_hu, open_water_edges = generate_coast(
            settings,
            style_routes,
            state.seed,
            state.map_width_hu,
            state.map_height_hu,
            resolved_sampling,
            endpoint_points(state),
            **layout_kwargs,
        )
    elif settings.style is TerrainStyle.ISLANDS:
        values, intent_mask, water_level_hu, open_water_edges = generate_islands(
            settings,
            style_routes,
            state.seed,
            state.map_width_hu,
            state.map_height_hu,
            resolved_sampling,
            endpoint_points(state),
            **layout_kwargs,
        )
    elif settings.style is TerrainStyle.HIGHLANDS:
        values, intent_mask, water_level_hu, open_water_edges = generate_highlands(
            settings,
            style_routes,
            state.seed,
            state.map_width_hu,
            state.map_height_hu,
            resolved_sampling,
            endpoint_points(state),
            **layout_kwargs,
        )
    elif settings.style is TerrainStyle.MESA:
        values, intent_mask, water_level_hu, open_water_edges = generate_mesa(
            settings,
            style_routes,
            state.seed,
            state.map_width_hu,
            state.map_height_hu,
            resolved_sampling,
            endpoint_points(state),
            **layout_kwargs,
        )
    elif settings.style is TerrainStyle.MOUNTAIN_FORTRESS:
        values, intent_mask, water_level_hu, open_water_edges = generate_mountain_fortress(
            settings,
            style_routes,
            state.seed,
            state.map_width_hu,
            state.map_height_hu,
            resolved_sampling,
            endpoint_points(state),
            **layout_kwargs,
        )
    elif settings.style is TerrainStyle.CUSTOM_HEIGHTMAP:
        values = generate_custom_heightmap(
            settings,
            resolved_sampling,
            source=custom_heightmap,
            min_height_hu=heightmap_min_hu,
            max_height_hu=heightmap_max_hu,
        )
    else:
        raise TerrainGenerationError("unsupported_style", f"unsupported terrain style {settings.style!r}", "terrain_settings.style")

    values = np.asarray(values, dtype=np.float64)
    if (
        settings.style in ACTIVE_LANDSCAPE_STYLES
        and (custom_heightmap is not None or settings.heightmap_path is not None)
    ):
        eff_min = settings.heightmap_min_hu if heightmap_min_hu is None else heightmap_min_hu
        eff_max = settings.heightmap_max_hu if heightmap_max_hu is None else heightmap_max_hu
        if eff_min is None or eff_max is None:
            eff_min = 0.0
            eff_max = float(settings.terrain_height_hu)
        hm_values = generate_custom_heightmap(
            settings,
            resolved_sampling,
            source=custom_heightmap,
            min_height_hu=eff_min,
            max_height_hu=eff_max,
        )
        blend = float(settings.heightmap_blend)
        values = (1.0 - blend) * values + blend * hm_values

    if settings.water_level_hu is not None:
        water_level_hu = float(settings.water_level_hu)

    if values.shape != (resolved_sampling.grid_height, resolved_sampling.grid_width):
        raise TerrainGenerationError("invalid_generation_shape", "style returned an unexpected grid shape", "terrain")
    if not np.isfinite(values).all():
        raise TerrainGenerationError("invalid_generation_values", "style returned non-finite heights", "terrain")

    flat_protected_pads: list[tuple[Point2D, float]] = []
    for b in (state.be_base, state.nf_base):
        if b is None:
            continue
        br = effective_base_radius_hu(b, settings, fallback_custom_hu=1280.0 if abs(float(b.base_height)) > 1e-6 else 0.0)
        if br > 0.0:
            flat_protected_pads.append((Point2D(b.x, b.y), br))
    for r in state.resources:
        rr = effective_resource_radius_hu(r, settings)
        if rr > 0.0:
            flat_protected_pads.append((Point2D(r.x, r.y), rr))
    flat_protected_pads.extend((Point2D(p.x, p.y), float(p.radius_hu)) for p in state.build_plots)
    flat_protected_pads.extend(barracks_pads)

    # For non-Canyon layout styles, ensure narrow routes (<= 512 HU) or routes joining custom-height nodes
    # also get the protected post-smoothing carve & symmetric shoulder treatment.
    # On Islands, standard causeways (>= 384 HU with default elevations) are sculpted organically as low
    # golden sandy spits by ``generate_islands`` — only invoke the post-carve pass for explicit custom node
    # elevations or ultra-narrow infantry trails (< 384 HU), using a gentler coastal shoulder slope.
    narrow_post_carve_limit_hu = 383.9 if settings.style is TerrainStyle.ISLANDS else 512.0
    if (
        settings.style in LAYOUT_SHAPED_STYLES
        and settings.style is not TerrainStyle.CANYON
        and state.routes
        and (has_custom_node_heights or any(float(r.width_hu) <= narrow_post_carve_limit_hu for r in state.routes))
    ):
        non_canyon_ep_heights: dict[tuple[EndpointKind, str], float] | None = None
        if has_custom_node_heights:
            ep_pts = endpoint_points(state)
            half_w = state.map_width_hu * 0.5
            half_h = state.map_height_hu * 0.5
            gw_m1 = max(resolved_sampling.grid_width - 1, 1)
            gh_m1 = max(resolved_sampling.grid_height - 1, 1)
            non_canyon_ep_heights = {}
            for key, pt in ep_pts.items():
                gx = int(round(np.clip((float(pt.x) + half_w) / max(state.map_width_hu, 1.0) * gw_m1, 0, gw_m1)))
                gy = int(round(np.clip((float(pt.y) + half_h) / max(state.map_height_hu, 1.0) * gh_m1, 0, gh_m1)))
                non_canyon_ep_heights[key] = float(values[gy, gx])
        values, protected_route_mask = carve_protected_routes(
            values,
            state.routes,
            state.map_width_hu,
            state.map_height_hu,
            resolved_sampling,
            endpoint_points(state),
            endpoint_heights=non_canyon_ep_heights,
            endpoint_radii=ep_radii,
            protected_pads=tuple(flat_protected_pads),
            water_level_hu=water_level_hu,
            narrow_width_threshold_hu=narrow_post_carve_limit_hu,
            max_longitudinal_slope_deg=float(settings.route_ramp_max_slope_deg or DEFAULT_RAMP_MAX_SLOPE_DEG),
            shoulder_slope_deg=16.0 if settings.style is TerrainStyle.ISLANDS else 34.0,
            preserve_gentle_wide_floor=True,
        )
        if intent_mask is not None and bool(protected_route_mask.any()):
            intent_mask = np.asarray(intent_mask, dtype=bool) | protected_route_mask

    ramp_landing_anchors: tuple[Point2D, ...] = ()
    if settings.style is not TerrainStyle.FLAT and state.routes:
        ramp_routes: tuple[Route, ...] = ()
        eff_free = (
            tuple(
                r
                for r in free_routes
                if r.route_id
                not in (
                    "route_cross_north",
                    "route_cross_south",
                    "route_sw_glacier_connector",
                    "route_ne_glacier_connector",
                    "route_nw_summit_spur",
                    "route_se_summit_spur",
                )
            )
            if settings.style is TerrainStyle.MOUNTAIN_FORTRESS
            else free_routes
        )
        if settings.route_ramp_max_slope_deg is not None:
            ramp_routes = state.routes
            ramp_max_deg = float(settings.route_ramp_max_slope_deg)
        elif eff_free or has_custom_node_heights:
            ramp_routes = state.routes if has_custom_node_heights else eff_free
            ramp_max_deg = DEFAULT_RAMP_MAX_SLOPE_DEG
        if ramp_routes:
            values, ramp_intent, ramp_landing_anchors = carve_route_ramps(
                values,
                ramp_routes,
                state.map_width_hu,
                state.map_height_hu,
                resolved_sampling,
                max_grade_degrees=ramp_max_deg,
                water_level_hu=water_level_hu,
                protected_pads=tuple(flat_protected_pads),
                endpoint_radii=ep_radii,
                force_ramp_route_ids=frozenset(r.route_id for r in eff_free),
            )
            if intent_mask is not None and bool(ramp_intent.any()):
                intent_mask = np.asarray(intent_mask, dtype=bool) | ramp_intent

    if settings.style is not TerrainStyle.FLAT and (
        any(r.floor_undulation_hu is not None for r in state.routes)
        or any(j.floor_undulation_hu is not None for j in state.junctions)
    ):
        _relief_scales = {
            TerrainStyle.CANYON: 1.0,
            TerrainStyle.HIGHLANDS: 0.45,
            TerrainStyle.MOUNTAIN_FORTRESS: 0.40,
            TerrainStyle.MESA: 0.40,
            TerrainStyle.COAST: 0.35,
            TerrainStyle.ISLANDS: 0.30,
        }
        values = apply_element_floor_undulation(
            values,
            state.routes,
            state.junctions,
            global_floor_relief_hu=float(settings.floor_relief_hu),
            wavelength_hu=float(settings.floor_relief_wavelength_hu),
            default_junction_radius_hu=float(settings.junction_basin_radius_hu),
            seed=state.seed,
            world_width_hu=state.map_width_hu,
            world_height_hu=state.map_height_hu,
            sampling=resolved_sampling,
            endpoint_points=endpoint_points(state),
            flat_protected_pads=tuple(flat_protected_pads),
            style_relief_scale=_relief_scales.get(settings.style, 0.0),
            symmetry="mirror_x" if settings.style is TerrainStyle.COAST else "point",
        )

    if settings.style is not TerrainStyle.FLAT and (
        any(float(r.height_variation) > 0.0 for r in state.routes)
        or any(float(j.height_variation) > 0.0 for j in state.junctions)
    ):
        values = apply_element_height_variation(
            values,
            state.routes,
            state.junctions,
            default_junction_radius_hu=float(settings.junction_basin_radius_hu),
            seed=state.seed,
            world_width_hu=state.map_width_hu,
            world_height_hu=state.map_height_hu,
            sampling=resolved_sampling,
            endpoint_points=endpoint_points(state),
            flat_protected_pads=tuple(flat_protected_pads),
        )

    track_width = float(settings.route_track_width_hu)
    if settings.style in LAYOUT_SHAPED_STYLES and track_width > 0.0 and state.routes:
        from ..track_geometry import track_polylines

        # D-132: no cross slope under the drawn tracks (before walkability, which only raises zone rims).
        values = level_track_bench(
            values,
            track_polylines(state),
            half_width_hu=track_width / 2.0,
            fade_hu=track_width,
            world_width_hu=state.map_width_hu,
            world_height_hu=state.map_height_hu,
            sampling=resolved_sampling,
        )
    walkability: WalkabilityResult | None = None
    auto_walkability = settings.walkability_mode is WalkabilityMode.AUTO and (
        settings.style not in (TerrainStyle.FLAT, TerrainStyle.CUSTOM_HEIGHTMAP)
        or bool(settings.walkability_overrides)
    )
    has_brush_strokes = bool(settings.walkability_brush_strokes)
    if auto_walkability or has_brush_strokes:
        values, walkability = enforce_walkability(
            values,
            state.map_width_hu,
            state.map_height_hu,
            (*_anchor_points(state), *ramp_landing_anchors),
            tuple(route.points for route in state.routes),
            tuple(WalkabilityOverride(float(x), float(y), bool(walkable)) for x, y, walkable in settings.walkability_overrides),
            intent_mask=intent_mask if auto_walkability else None,
            water_level_hu=water_level_hu,
            brush_strokes=settings.walkability_brush_strokes,
            auto_zones=auto_walkability,
            route_widths_hu=tuple(float(route.width_hu) for route in state.routes),
        )
    unsculpted_values: np.ndarray | None = None
    if settings.sculpt_strokes or settings.brush_foundations:
        unsculpted_values = np.array(values, dtype=np.float64, copy=True)
        unsculpted_values.setflags(write=False)
        if settings.sculpt_strokes:
            values = apply_sculpt_strokes(values, state.map_width_hu, state.map_height_hu, settings.sculpt_strokes)
        if settings.brush_foundations:
            from ..brush_auto_foundation import apply_brush_foundations_to_grid

            values = apply_brush_foundations_to_grid(
                values, state.map_width_hu, state.map_height_hu, settings.brush_foundations  # type: ignore[arg-type]
            )
    heightfield = HeightField(
        values=values,
        world_width_hu=state.map_width_hu,
        world_height_hu=state.map_height_hu,
        grid_width=resolved_sampling.grid_width,
        grid_height=resolved_sampling.grid_height,
        unsculpted_values=unsculpted_values,
    )
    metadata = TerrainMetadata(
        min_height_hu=float(heightfield.values.min()),
        max_height_hu=float(heightfield.values.max()),
        route_ids=tuple(route.route_id for route in sorted(state.routes, key=lambda item: item.route_id)),
        water_level_hu=water_level_hu,
        open_water_edges=open_water_edges,
    )
    return TerrainResult(heightfield=heightfield, style=settings.style, metadata=metadata, walkability=walkability)


def apply_sculpt_strokes_to_terrain(terrain: TerrainResult, strokes) -> TerrainResult:
    """Apply incremental ``SculptStroke`` values to an existing ``TerrainResult``.

    Produces bit-for-bit identical heights to re-running ``generate_terrain``
    with the same strokes appended to ``TerrainSettings.sculpt_strokes``.
    """

    if not strokes:
        return terrain
    field = terrain.heightfield
    base_values = field.unsculpted_values if field.unsculpted_values is not None else field.values
    values = apply_sculpt_strokes(field.values, field.world_width_hu, field.world_height_hu, strokes)
    new_field = HeightField(
        values=values,
        world_width_hu=field.world_width_hu,
        world_height_hu=field.world_height_hu,
        grid_width=field.grid_width,
        grid_height=field.grid_height,
        origin_x_hu=field.origin_x_hu,
        origin_y_hu=field.origin_y_hu,
        unsculpted_values=base_values,
    )
    new_metadata = TerrainMetadata(
        min_height_hu=float(new_field.values.min()),
        max_height_hu=float(new_field.values.max()),
        route_ids=terrain.metadata.route_ids,
        water_level_hu=terrain.metadata.water_level_hu,
        open_water_edges=terrain.metadata.open_water_edges,
    )
    return TerrainResult(
        heightfield=new_field,
        style=terrain.style,
        metadata=new_metadata,
        walkability=terrain.walkability,
    )


class TerrainGenerator:
    """Reusable facade around the pure module-level generator."""

    def __init__(self, *, sampling: GridSampling | None = None, grid_width: int | None = None, grid_height: int | None = None):
        if sampling is not None and (grid_width is not None or grid_height is not None):
            raise ValueError("provide sampling or grid dimensions, not both")
        self._sampling = sampling
        self._grid_width = grid_width
        self._grid_height = grid_height

    def generate(self, state: ProjectState, **kwargs: Any) -> TerrainResult:
        if "sampling" not in kwargs and "grid_width" not in kwargs and "grid_height" not in kwargs:
            kwargs.update(
                sampling=self._sampling,
                grid_width=self._grid_width,
                grid_height=self._grid_height,
            )
        return generate_terrain(state, **kwargs)
