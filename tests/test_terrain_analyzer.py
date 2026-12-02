"""Phase-5 acceptance tests for the headless terrain analyzer."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from core import (
    AnalysisSettings,
    Base,
    Faction,
    HeightField,
    Point2D,
    ProjectState,
    Route,
    RouteEndpoint,
    RouteType,
    TerrainAnalysisError,
    TerrainAnalysisSettings,
    TerrainMetadata,
    TerrainResult,
    TerrainSettings,
    TerrainStyle,
    analyze_terrain,
)


def _state(
    *,
    width: float = 200.0,
    height: float = 200.0,
    be: tuple[float, float] | None = (-80.0, 0.0),
    nf: tuple[float, float] | None = (80.0, 0.0),
    routes: tuple[Route, ...] = (),
) -> ProjectState:
    return ProjectState(
        map_name="terrain_analysis_fixture",
        map_width_hu=width,
        map_height_hu=height,
        seed=7,
        be_base=Base(Faction.BE, *be) if be is not None else None,
        nf_base=Base(Faction.NF, *nf) if nf is not None else None,
        routes=routes,
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, default_route_width_hu=20.0),
    )


def _result(values: np.ndarray, width: float = 200.0, height: float = 200.0) -> TerrainResult:
    field = HeightField(values, width, height)
    return TerrainResult(
        heightfield=field,
        style=TerrainStyle.FLAT,
        metadata=TerrainMetadata(float(values.min()), float(values.max())),
    )


def _plane(width: float = 200.0, height: float = 200.0, grid_width: int = 21, grid_height: int = 21, ax: float = 0.0, by: float = 0.0) -> TerrainResult:
    xs = np.linspace(-width / 2.0, width / 2.0, grid_width)
    ys = np.linspace(-height / 2.0, height / 2.0, grid_height)
    values = 100.0 + ax * xs[None, :] + by * ys[:, None]
    return _result(values, width, height)


def _route(points: tuple[Point2D, ...], route_id: str = "main") -> Route:
    return Route(
        route_id,
        RouteType.MAIN,
        points,
        20.0,
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.base(Faction.NF),
    )


def _corridor(width_hu: float, *, grid: int = 41) -> TerrainResult:
    width = 200.0
    ys = np.linspace(-100.0, 100.0, grid)
    xs = np.linspace(-100.0, 100.0, grid)
    slope = math.tan(math.radians(30.0))
    values = np.array(
        [[max(0.0, abs(y) - width_hu / 2.0) * slope for _ in xs] for y in ys],
        dtype=np.float64,
    )
    return _result(values, width, width)


def test_terrain_analysis_001_flat_slope_is_zero_and_relief_is_measured() -> None:
    result = analyze_terrain(_state(), _plane(), max_slope_degrees=1.0)

    assert np.array_equal(result.slope_field.grade, np.zeros((21, 21)))
    assert result.slope_statistics.min_slope_degrees == 0.0
    assert result.slope_statistics.mean_slope_degrees == 0.0
    assert result.slope_statistics.max_slope_degrees == 0.0
    assert result.relief.min_height_hu == 100.0
    assert result.relief.max_height_hu == 100.0
    assert result.relief.elevation_range_hu == 0.0


def test_terrain_analysis_002_world_space_linear_ramp() -> None:
    result = analyze_terrain(_state(), _plane(ax=0.25), max_slope_degrees=20.0)

    expected_grade = 0.25
    expected_angle = math.degrees(math.atan(expected_grade))
    assert result.slope_statistics.mean_slope_grade == pytest.approx(expected_grade)
    assert result.slope_statistics.mean_slope_degrees == pytest.approx(expected_angle)


def test_terrain_analysis_003_same_physical_ramp_different_resolution() -> None:
    coarse = analyze_terrain(
        _state(),
        _plane(grid_width=11, grid_height=7, ax=0.25),
        max_slope_degrees=20.0,
    )
    fine = analyze_terrain(
        _state(),
        _plane(grid_width=61, grid_height=43, ax=0.25),
        max_slope_degrees=20.0,
    )

    assert coarse.slope_statistics.mean_slope_degrees == pytest.approx(fine.slope_statistics.mean_slope_degrees)
    assert coarse.slope_field.spacing_x_hu != fine.slope_field.spacing_x_hu


def test_terrain_analysis_004_rectangular_spacing_uses_x_and_y_world_units() -> None:
    result = analyze_terrain(
        _state(width=300.0, height=100.0),
        _plane(width=300.0, height=100.0, grid_width=31, grid_height=11, ax=0.2, by=0.3),
        max_slope_degrees=30.0,
    )

    expected = math.hypot(0.2, 0.3)
    assert result.slope_statistics.mean_slope_grade == pytest.approx(expected)


def test_terrain_analysis_005_flat_route_has_zero_centerline_slope() -> None:
    route = _route((Point2D(-80.0, 0.0), Point2D(0.0, 0.0), Point2D(80.0, 0.0)))
    result = analyze_terrain(_state(routes=(route,)), _plane(), max_slope_degrees=1.0)

    measured = result.routes[0]
    assert measured.route_length_hu == pytest.approx(160.0)
    assert measured.mean_centerline_slope_degrees == 0.0
    assert measured.max_centerline_slope_degrees == 0.0
    assert measured.fraction_under_slope_threshold == 1.0


def test_terrain_analysis_006_route_over_ramp_has_expected_slope() -> None:
    route = _route((Point2D(-80.0, 0.0), Point2D(80.0, 0.0)))
    result = analyze_terrain(_state(routes=(route,)), _plane(ax=0.2), max_slope_degrees=20.0)

    expected = math.degrees(math.atan(0.2))
    assert result.routes[0].mean_centerline_slope_degrees == pytest.approx(expected)
    assert result.routes[0].max_centerline_slope_degrees == pytest.approx(expected)


def test_terrain_analysis_007_polyline_uses_segments_and_exact_world_length() -> None:
    route = _route((Point2D(-80.0, 0.0), Point2D(-40.0, 30.0), Point2D(80.0, 30.0)))
    result = analyze_terrain(_state(routes=(route,)), _plane(), max_slope_degrees=1.0)

    assert result.routes[0].route_length_hu == pytest.approx(50.0 + 120.0)
    assert result.routes[0].elevation_range_hu == 0.0


def test_terrain_analysis_008_flat_threshold_is_one_component_with_world_area() -> None:
    result = analyze_terrain(_state(), _plane(), max_slope_degrees=0.0)

    traversal = result.traversability
    assert traversal is not None
    assert traversal.component_count == 1
    assert traversal.passable_area_hu2 == pytest.approx(40_000.0)
    assert traversal.passable_area_fraction == pytest.approx(1.0)
    assert result.flat_candidate_area is not None
    assert result.flat_candidate_area.area_hu2 == pytest.approx(40_000.0)


def test_terrain_analysis_009_steep_barrier_splits_components() -> None:
    xs = np.linspace(-100.0, 100.0, 21)
    ys = np.linspace(-100.0, 100.0, 21)
    values = np.zeros((21, 21), dtype=np.float64)
    values[10:, :] = 200.0
    result = analyze_terrain(_state(), _result(values), max_slope_degrees=1.0)

    traversal = result.traversability
    assert traversal is not None
    assert traversal.component_count >= 2
    assert traversal.largest_component_hu2 < 40_000.0


def test_terrain_analysis_010_be_nf_connectivity_is_geometry_only() -> None:
    flat = analyze_terrain(_state(), _plane(), max_slope_degrees=1.0)
    assert flat.terrain_connectivity is not None
    assert flat.terrain_connectivity.connected_under_slope_threshold is True

    values = np.zeros((21, 21), dtype=np.float64)
    values[10:, :] = 200.0
    blocked = analyze_terrain(_state(), _result(values), max_slope_degrees=1.0)
    assert blocked.terrain_connectivity is not None
    assert blocked.terrain_connectivity.connected_under_slope_threshold is False


def test_terrain_analysis_010b_resource_in_walled_pit_is_reported_unreachable() -> None:
    from core import Resource

    xs = np.linspace(-100.0, 100.0, 41)
    ys = np.linspace(-100.0, 100.0, 41)
    grid_x, grid_y = np.meshgrid(xs, ys)
    ring = np.hypot(grid_x - 0.0, grid_y - 50.0)
    values = np.where((ring >= 20.0) & (ring <= 35.0), 200.0, 0.0)
    state = replace(
        _state(),
        resources=(Resource("pit", 0.0, 50.0), Resource("open", 0.0, -50.0)),
    )
    result = analyze_terrain(state, _result(values), max_slope_degrees=30.0)
    connectivity = result.terrain_connectivity
    assert connectivity is not None
    assert connectivity.connected_under_slope_threshold is True
    assert connectivity.unreachable_from_be == ("pit",)
    assert connectivity.unreachable_from_nf == ("pit",)
    assert connectivity.resources_reachable is False
    components = dict(connectivity.resource_component_ids)
    assert components["open"] == connectivity.be_component_id
    assert components["pit"] != connectivity.be_component_id

    flat = analyze_terrain(state, _plane(), max_slope_degrees=1.0)
    assert flat.terrain_connectivity is not None
    assert flat.terrain_connectivity.resources_reachable is True


def test_terrain_analysis_011_threshold_effect_is_monotonic() -> None:
    values = np.zeros((21, 21), dtype=np.float64)
    values[10:, :] = 20.0
    low = analyze_terrain(_state(), _result(values), max_slope_degrees=5.0)
    high = analyze_terrain(_state(), _result(values), max_slope_degrees=20.0)

    assert low.traversability is not None and high.traversability is not None
    assert high.traversability.passable_area_hu2 >= low.traversability.passable_area_hu2


def test_terrain_analysis_012_effective_width_follows_local_route_direction() -> None:
    route = _route((Point2D(-80.0, 0.0), Point2D(80.0, 0.0)))
    result = analyze_terrain(
        _state(routes=(route,)),
        _corridor(40.0),
        TerrainAnalysisSettings(max_slope_degrees=5.0, sampling_spacing_hu=5.0),
    )

    measured = result.corridor_widths[0]
    assert measured.minimum_effective_width_hu == pytest.approx(40.0, abs=10.0)
    assert measured.mean_effective_width_hu == pytest.approx(measured.minimum_effective_width_hu, abs=1e-6)


def test_terrain_analysis_013_wider_corridor_measures_wider() -> None:
    route = _route((Point2D(-80.0, 0.0), Point2D(80.0, 0.0)))
    narrow = analyze_terrain(_state(routes=(route,)), _corridor(30.0), max_slope_degrees=5.0, sampling_spacing_hu=5.0)
    wide = analyze_terrain(_state(routes=(route,)), _corridor(80.0), max_slope_degrees=5.0, sampling_spacing_hu=5.0)

    assert wide.corridor_widths[0].mean_effective_width_hu > narrow.corridor_widths[0].mean_effective_width_hu


def test_terrain_analysis_014_local_narrowing_is_detected_by_minimum_width() -> None:
    base = _corridor(80.0).heightfield.values.copy()
    # Steepen a short transverse strip, leaving the rest of the corridor wide.
    base[:, 18:23] = _corridor(30.0).heightfield.values[:, 18:23]
    route = _route((Point2D(-80.0, 0.0), Point2D(80.0, 0.0)))
    result = analyze_terrain(_state(routes=(route,)), _result(base), max_slope_degrees=5.0, sampling_spacing_hu=5.0)

    measured = result.corridor_widths[0]
    assert measured.minimum_effective_width_hu < measured.mean_effective_width_hu


def test_terrain_analysis_015_rectangular_cell_area_uses_world_hu_squared() -> None:
    result = analyze_terrain(
        _state(width=300.0, height=100.0),
        _plane(width=300.0, height=100.0, grid_width=31, grid_height=11),
        max_slope_degrees=0.0,
    )

    traversal = result.traversability
    assert traversal is not None
    assert traversal.cell_area_hu2 == pytest.approx(10.0 * 10.0)
    assert traversal.passable_area_hu2 == pytest.approx(30_000.0)


def test_terrain_analysis_016_read_only_and_deterministic() -> None:
    state = _state()
    terrain = _plane(ax=0.1, by=0.05)
    before_state = state
    before_values = terrain.heightfield.values.copy()

    first = analyze_terrain(state, terrain, max_slope_degrees=10.0)
    second = analyze_terrain(state, terrain, max_slope_degrees=10.0)

    assert first == second
    assert state == before_state
    assert np.array_equal(terrain.heightfield.values, before_values)


def test_terrain_analysis_017_invalid_dimensions_are_rejected() -> None:
    state = _state(width=200.0, height=200.0)
    mismatched = _plane(width=100.0, height=200.0)

    with pytest.raises(TerrainAnalysisError) as error:
        analyze_terrain(state, mismatched, max_slope_degrees=5.0)

    assert error.value.code == "dimension_mismatch"


def test_terrain_analysis_018_invalid_threshold_is_rejected() -> None:
    with pytest.raises(TerrainAnalysisError) as negative:
        analyze_terrain(_state(), _plane(), max_slope_degrees=-1.0)
    assert negative.value.code == "invalid_slope_threshold"

    with pytest.raises(TerrainAnalysisError) as non_finite:
        analyze_terrain(_state(), _plane(), max_slope_degrees=float("nan"))
    assert non_finite.value.code == "invalid_slope_threshold"


def test_terrain_analysis_019_heightfield_can_be_passed_without_wrapper() -> None:
    field = _plane().heightfield
    result = analyze_terrain(_state(), field, AnalysisSettings(max_slope_degrees=1.0))

    assert result.relief.elevation_range_hu == 0.0
