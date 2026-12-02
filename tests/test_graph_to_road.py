"""Graph-to-Road POC 1 acceptance tests (geometry only, no ingame claim).

Covers V2_TEST_PLAN G2R-001/G2R-002 geometry aspects with dedicated
``test_g2r_poc_*`` names (no duplicate G2R identifiers are created).
G2R-003 (real vehicle test) is explicitly out of scope here.

Support-point census for the reference case (2048x2048 HU, 65x65 grid,
32 HU spacing, 256 HU road + 128 HU shoulder):
459 core cells + 306 shoulder cells of 4225 total.
"""

from __future__ import annotations

import numpy as np
import pytest

from core import (
    Base,
    Faction,
    HeightField,
    Point2D,
    ProjectState,
    Route,
    RouteType,
    TerrainSettings,
    analyze_terrain,
)
from core.terrain.road import (
    RoadError,
    RoadProfile,
    apply_road,
    find_grade_violations,
    longitudinal_profile,
    road_mask,
)


MAP_W = 2048.0
MAP_H = 2048.0


def _field(width=MAP_W, height=MAP_H, grid_w=65, grid_h=65, slope_x=0.0, base=200.0) -> HeightField:
    xs = np.linspace(-width / 2.0, width / 2.0, grid_w)
    ys = np.linspace(-height / 2.0, height / 2.0, grid_h)
    grid_x, grid_y = np.meshgrid(xs, ys)
    _ = grid_y
    return HeightField(values=base + slope_x * grid_x, world_width_hu=width, world_height_hu=height)


def _straight_route(width: float = 256.0) -> Route:
    return Route("road-main", RouteType.MAIN, (Point2D(-800.0, 0.0), Point2D(800.0, 0.0)), width)


def _kink_route(width: float = 256.0) -> Route:
    return Route(
        "road-kink",
        RouteType.MAIN,
        (Point2D(-800.0, -600.0), Point2D(0.0, 0.0), Point2D(800.0, -600.0)),
        width,
    )


def _profile(**overrides) -> RoadProfile:
    values: dict[str, object] = {"shoulder_width_hu": 128.0, "profile_sigma_hu": 64.0}
    values.update(overrides)
    return RoadProfile(**values)  # type: ignore[arg-type]


def _grid_coords(field: HeightField) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-field.world_width_hu / 2.0, field.world_width_hu / 2.0, field.grid_width)
    ys = np.linspace(-field.world_height_hu / 2.0, field.world_height_hu / 2.0, field.grid_height)
    return np.meshgrid(xs, ys)


def test_g2r_poc_a_straight_core_has_planned_width() -> None:
    field = _field()
    mask = road_mask(field, _straight_route(), _profile())
    grid_x, grid_y = _grid_coords(field)

    center_row = int(np.argmin(np.abs(np.linspace(-MAP_H / 2.0, MAP_H / 2.0, field.grid_height))))
    mid_x = (np.abs(grid_x[center_row]) <= 800.0)
    assert bool((mask[center_row][mid_x] == 1.0).all())

    center_col = int(np.argmin(np.abs(np.linspace(-MAP_W / 2.0, MAP_W / 2.0, field.grid_width))))
    core_rows = mask[:, center_col] == 1.0
    measured_hu = float(core_rows.sum()) * (MAP_H / (field.grid_height - 1))
    assert 224.0 <= measured_hu <= 288.0


def test_g2r_poc_b_kinked_route_has_no_gap() -> None:
    field = _field()
    route = _kink_route()
    mask = road_mask(field, route, _profile())
    grid_x, grid_y = _grid_coords(field)

    points = route.points
    for first, second in zip(points, points[1:]):
        length = float(np.hypot(second.x - first.x, second.y - first.y))
        steps = max(3, int(length / 20.0) + 1)
        # Interior samples only: the exact endpoints lie on the cap planes,
        # whose neighboring grid cells are deterministically cut (see _poc_i).
        for index in range(1, steps - 1):
            t = index / (steps - 1) * 0.96 + 0.02
            x = first.x + t * (second.x - first.x)
            y = first.y + t * (second.y - first.y)
            cell = int(np.argmin(np.abs(grid_x[0] - x))), int(np.argmin(np.abs(grid_y[:, 0] - y)))
            assert float(mask[cell[1], cell[0]]) > 0.9, f"gap near ({x}, {y})"

    vertex = int(np.argmin(np.abs(grid_x[0]))), int(np.argmin(np.abs(grid_y[:, 0])))
    assert float(mask[vertex[1], vertex[0]]) == 1.0


def test_g2r_poc_c_outside_influence_keeps_original_heights() -> None:
    field = _field(slope_x=0.1)
    before = np.array(field.values, copy=True)
    route = _straight_route()
    result = apply_road(field, route, _profile())

    assert np.array_equal(field.values, before)
    mask = road_mask(field, route, _profile())
    assert bool((result.values[mask == 0.0] == before[mask == 0.0]).all())
    assert route.points == (Point2D(-800.0, 0.0), Point2D(800.0, 0.0))


def test_g2r_poc_d_shoulder_blends_monotonically() -> None:
    field = _field(slope_x=0.0, base=200.0)
    # A ridge across the road forces a visible, controlled blend.
    grid_x, grid_y = _grid_coords(field)
    ridged = np.array(field.values, copy=True) + 300.0 * np.exp(-0.5 * (grid_y / 100.0) ** 2)
    ridged_field = HeightField(values=ridged, world_width_hu=MAP_W, world_height_hu=MAP_H)
    route = _straight_route()
    profile = _profile()
    mask = road_mask(ridged_field, route, profile)
    result = apply_road(ridged_field, route, profile)

    center_col = int(np.argmin(np.abs(np.linspace(-MAP_W / 2.0, MAP_W / 2.0, ridged_field.grid_width))))
    column_mask = mask[:, center_col]
    half = len(column_mask) // 2
    outward = column_mask[half:]
    assert bool((np.diff(outward) <= 1e-12).all())
    assert float(outward[0]) == 1.0 and float(outward[-1]) == 0.0
    shoulder = outward[(outward > 0.0) & (outward < 1.0)]
    assert len(shoulder) > 0

    deviation = np.abs(result.values[:, center_col] - ridged[:, center_col])
    _ = deviation
    # Blending bound: every result height is a convex combination of the
    # original terrain and the road target, never an overshoot.
    from core.terrain.road import road_surface_height

    target = road_surface_height(ridged_field, route, profile)
    lower = np.minimum(ridged[:, center_col], target[:, center_col]) - 1e-9
    upper = np.maximum(ridged[:, center_col], target[:, center_col]) + 1e-9
    assert bool(((result.values[:, center_col] >= lower) & (result.values[:, center_col] <= upper)).all())


def test_g2r_poc_e_road_follows_slope_without_flattening() -> None:
    field = _field(slope_x=0.1)
    route = _straight_route()
    result = apply_road(field, route, _profile())
    grid_x, _ = _grid_coords(field)
    center_row = result.grid_height // 2
    inside = (np.abs(grid_x[center_row]) <= 700.0)
    centerline = result.values[center_row][inside]
    original = field.values[center_row][inside]

    assert float(centerline[-1] - centerline[0]) > 0.5 * float(original[-1] - original[0])
    assert abs(float(centerline[0] - original[0])) < 8.0
    assert abs(float(centerline[-1] - original[-1])) < 8.0
    assert float(np.var(centerline)) > 0.0


def test_g2r_poc_f_same_inputs_are_bit_identical() -> None:
    field = _field(slope_x=0.05, base=100.0)
    route = _kink_route()
    profile = _profile()
    first = apply_road(field, route, profile)
    second = apply_road(field, route, profile)
    assert first == second
    assert np.array_equal(road_mask(field, route, profile), road_mask(field, route, profile))


def test_g2r_poc_g_rectangular_grid_with_split_spacing() -> None:
    field = _field(width=2048.0, height=1024.0, grid_w=65, grid_h=25, slope_x=0.05)
    assert field.world_width_hu / (field.grid_width - 1) != field.world_height_hu / (field.grid_height - 1)
    route = Route("r", RouteType.SIDE, (Point2D(-800.0, 0.0), Point2D(800.0, 0.0)), 192.0)
    result = apply_road(field, route, _profile(shoulder_width_hu=96.0))
    mask = road_mask(field, route, _profile(shoulder_width_hu=96.0))
    assert int((mask == 1.0).sum()) > 0
    assert bool((result.values[mask == 0.0] == field.values[mask == 0.0]).all())


@pytest.mark.parametrize(
    ("make_profile", "make_route", "code"),
    [
        (lambda: _profile(shoulder_width_hu=-1.0), _straight_route, "invalid_shoulder_width"),
        (lambda: _profile(profile_sigma_hu=0.0), _straight_route, "invalid_sigma"),
        (lambda: _profile(profile_sigma_hu=float("nan")), _straight_route, "invalid_sigma"),
        (lambda: _profile(width_override_hu=-5.0), _straight_route, "invalid_road_width"),
        (lambda: _profile(), lambda: Route("d", RouteType.MAIN, (Point2D(1.0, 1.0),), 100.0), "degenerate_route"),
        (
            lambda: _profile(),
            lambda: Route("d", RouteType.MAIN, (Point2D(1.0, 1.0), Point2D(1.0, 1.0)), 100.0),
            "degenerate_route",
        ),
        (
            lambda: _profile(),
            lambda: Route("d", RouteType.MAIN, (Point2D(float("nan"), 0.0), Point2D(1.0, 0.0)), 100.0),
            "non_finite_value",
        ),
        (lambda: _profile(), lambda: "not-a-route", "invalid_route"),
    ],
)
def test_g2r_poc_h_invalid_inputs_raise_structured_errors(make_profile, make_route, code) -> None:
    field = _field()
    with pytest.raises(RoadError) as caught:
        apply_road(field, make_route(), make_profile())
    assert caught.value.code == code


def test_g2r_poc_h_invalid_heightfield_raises() -> None:
    with pytest.raises(RoadError) as caught:
        apply_road("not-a-field", _straight_route(), _profile())  # type: ignore[arg-type]
    assert caught.value.code == "invalid_heightfield"


def test_g2r_poc_i_end_caps_have_no_overhang() -> None:
    field = _field()
    route = _straight_route()
    profile = _profile()
    mask = road_mask(field, route, profile)
    grid_x, _ = _grid_coords(field)

    assert float(mask[:, grid_x[0] > 800.0 + 128.0].max()) == 0.0
    assert float(mask[:, grid_x[0] < -800.0 - 128.0].max()) == 0.0

    end_col = int(np.argmin(np.abs(grid_x[0] - 800.0)))
    assert float(mask[:, end_col].max()) == 1.0
    past_col = int(np.argmin(np.abs(grid_x[0] - (800.0 + 128.0 + 32.0))))
    assert float(mask[:, past_col].max()) == 0.0

    # Cap-edge step is measured, not hidden: cells just beyond the cap keep
    # original heights; the join quality without base/junction logic stays open.
    result = apply_road(field, route, profile)
    assert bool((result.values[:, past_col] == field.values[:, past_col]).all())
    cap_step = float(np.abs(result.values[:, end_col] - field.values[:, end_col]).max())
    assert np.isfinite(cap_step)


def test_g2r_poc_j_sigma_hu_is_resolution_independent() -> None:
    def analytic(grid_n: int) -> HeightField:
        xs = np.linspace(-MAP_W / 2.0, MAP_W / 2.0, grid_n)
        ys = np.linspace(-MAP_H / 2.0, MAP_H / 2.0, grid_n)
        grid_x, grid_y = np.meshgrid(xs, ys)
        values = 0.05 * grid_x + 80.0 * np.sin(grid_x / 300.0) * np.cos(grid_y / 350.0)
        return HeightField(values=values, world_width_hu=MAP_W, world_height_hu=MAP_H)

    route = Route(
        "r",
        RouteType.MAIN,
        (Point2D(-800.0, -200.0), Point2D(0.0, 150.0), Point2D(800.0, -100.0)),
        256.0,
    )
    profile = _profile()
    stations_coarse, heights_coarse = longitudinal_profile(analytic(65), route, profile)
    stations_fine, heights_fine = longitudinal_profile(analytic(129), route, profile)
    common = np.linspace(0.0, min(float(stations_coarse[-1]), float(stations_fine[-1])), 200)
    deviation = np.abs(np.interp(common, stations_coarse, heights_coarse) - np.interp(common, stations_fine, heights_fine))
    assert float(deviation.max()) < 1.0


def test_g2r_poc_k_grade_threshold_only_reports() -> None:
    field = _field(slope_x=0.1)  # grade atan(0.1) ~= 5.71 degrees
    route = _straight_route()
    stations, heights = longitudinal_profile(field, route, _profile())
    violations = find_grade_violations(stations, heights, 5.0)
    assert len(violations) > 0
    # Interior keeps the plane grade; clamped-edge smoothing lowers the ends.
    assert abs(max(item.grade_degrees for item in violations) - 5.71) < 0.3
    assert all(item.grade_degrees <= 5.72 for item in violations)
    assert find_grade_violations(stations, heights, 6.0) == ()

    flat = _field()
    flat_stations, flat_heights = longitudinal_profile(flat, route, _profile())
    assert find_grade_violations(flat_stations, flat_heights, 5.0) == ()

    with_threshold = apply_road(field, route, _profile(max_grade_degrees=5.0))
    without_threshold = apply_road(field, route, _profile())
    assert with_threshold == without_threshold

    with pytest.raises(RoadError) as caught:
        find_grade_violations(stations, heights, -1.0)
    assert caught.value.code == "invalid_grade_threshold"


def _state_with_route(route: Route, width: float = MAP_W, height: float = MAP_H) -> ProjectState:
    return ProjectState(
        map_name="road_poc",
        map_width_hu=width,
        map_height_hu=height,
        seed=11,
        be_base=Base(Faction.BE, -900.0, 0.0),
        nf_base=Base(Faction.NF, 900.0, 0.0),
        routes=(route,),
        terrain_settings=TerrainSettings(),
    )


def test_g2r_poc_l_analyzer_rates_road_geometry() -> None:
    xs = np.linspace(-MAP_W / 2.0, MAP_W / 2.0, 65)
    ys = np.linspace(-MAP_H / 2.0, MAP_H / 2.0, 65)
    grid_x, grid_y = np.meshgrid(xs, ys)
    rough = 400.0 + 120.0 * np.sin(grid_x / 90.0) * np.cos(grid_y / 110.0)
    field = HeightField(values=rough, world_width_hu=MAP_W, world_height_hu=MAP_H)
    route = _straight_route()
    state = _state_with_route(route)

    before = analyze_terrain(state, field, max_slope_degrees=45.0)
    result = apply_road(field, route, _profile())
    after = analyze_terrain(state, result, max_slope_degrees=45.0)

    assert np.isfinite(before.slope_statistics.max_slope_degrees)
    # The road surface itself is smoother than the rough terrain it replaces
    # (centerline max slope drops).  Seam slopes at the shoulder edge are a
    # measured transition cost, not a traversability proof.
    row = result.grid_height // 2
    xs = np.linspace(-MAP_W / 2.0, MAP_W / 2.0, result.grid_width)
    center = np.abs(xs) <= 700.0
    before_line = float(before.slope_field.angle_degrees[row][center].max())
    after_line = float(after.slope_field.angle_degrees[row][center].max())
    assert after_line < before_line
    repeat = analyze_terrain(state, result, max_slope_degrees=45.0)
    assert repeat.slope_statistics.max_slope_degrees == after.slope_statistics.max_slope_degrees
    # Geometric measurement only: no vehicle-traversability claim follows.
