"""Track lines with corner radii and tangential branch merges (D-132)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from core import Base, Faction, Junction, Point2D, ProjectState, Resource, Route, RouteEndpoint, RouteType, TerrainSettings, load_project
from core.terrain_settings import TerrainStyle
from core.track_geometry import ARC_STEP_DEGREES, TRACK_CORNER_RADIUS_HU, track_polylines
from source.path_overlays import MAX_OVERLAYS

EXAMPLE = "examples/canyon_paths.project.json"


def _turns(line):
    out = []
    for a, b, c in zip(line, line[1:], line[2:]):
        u = (b[0] - a[0], b[1] - a[1])
        v = (c[0] - b[0], c[1] - b[1])
        cos = (u[0] * v[0] + u[1] * v[1]) / (math.hypot(*u) * math.hypot(*v))
        out.append(math.degrees(math.acos(max(-1.0, min(1.0, cos)))))
    return out


def _state(routes, junctions=(), track=384.0):
    return ProjectState(
        map_name="track_fixture",
        map_width_hu=16384.0,
        map_height_hu=16384.0,
        seed=1,
        be_base=Base(Faction.BE, -6000.0, 0.0),
        nf_base=Base(Faction.NF, 6000.0, 0.0),
        junctions=junctions,
        routes=routes,
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, route_track_width_hu=track),
    )


def test_a_right_angle_becomes_an_arc_of_the_corner_radius():
    route = Route("r", RouteType.MAIN, (Point2D(-6000.0, 0.0), Point2D(0.0, 0.0), Point2D(0.0, 6000.0)), 1024.0)
    (line,) = track_polylines(_state((route,)))
    assert max(_turns(line)) <= ARC_STEP_DEGREES + 1e-6
    centre = (-TRACK_CORNER_RADIUS_HU, TRACK_CORNER_RADIUS_HU)
    arc = [p for p in line if -TRACK_CORNER_RADIUS_HU <= p[0] <= 0.0 and 0.0 <= p[1] <= TRACK_CORNER_RADIUS_HU]
    assert len(arc) >= 3
    for point in arc:
        assert math.dist(point, centre) == pytest.approx(TRACK_CORNER_RADIUS_HU, abs=1e-6)


def test_routes_through_a_junction_form_one_rounded_chain_and_a_branch_leaves_tangentially():
    west = Route("a-west", RouteType.MAIN, (Point2D(-6000.0, 0.0), Point2D(0.0, 2000.0)), 2048.0,
                 RouteEndpoint.base(Faction.BE), RouteEndpoint.junction("j"))
    east = Route("b-east", RouteType.MAIN, (Point2D(0.0, 2000.0), Point2D(6000.0, 0.0)), 2048.0,
                 RouteEndpoint.junction("j"), RouteEndpoint.base(Faction.NF))
    branch = Route("c-branch", RouteType.SIDE, (Point2D(0.0, 2000.0), Point2D(2000.0, 6000.0)), 1024.0,
                   RouteEndpoint.junction("j"), None)
    state = _state((west, east, branch), (Junction("j", 0.0, 2000.0),))
    lines = track_polylines(state)
    assert len(lines) == 2
    chain = max(lines, key=len)
    assert chain[0] == (-6000.0, 0.0) and chain[-1] == (6000.0, 0.0)
    assert max(_turns(chain)) <= ARC_STEP_DEGREES + 1e-6
    (spur,) = [line for line in lines if line is not chain]
    # The branch starts one track width beside the trunk, not at the junction point, and has no hard corner.
    trunk = np.array(chain)
    start_gap = min(math.dist(spur[0], tuple(p)) for p in trunk)
    assert start_gap >= 384.0 - 60.0
    assert math.dist(spur[0], (0.0, 2000.0)) > 384.0
    assert max(_turns(spur), default=0.0) <= ARC_STEP_DEGREES + 1e-6


def test_example_tracks_are_deterministic_smooth_and_barely_overlap():
    state = load_project(EXAMPLE)
    lines = track_polylines(state)
    assert lines == track_polylines(load_project(EXAMPLE))
    for line in lines:
        assert max(_turns(line), default=0.0) <= ARC_STEP_DEGREES + 1e-6
    # Bases are destinations: no line passes through a base point, branches leave the trunk beside it.
    for base in (state.be_base, state.nf_base):
        through = [p for line in lines for p in line[1:-1] if math.dist(p, (base.x, base.y)) < 1.0]
        assert not through
        starting = [line for line in lines if math.dist(line[0], (base.x, base.y)) < 1.0 or math.dist(line[-1], (base.x, base.y)) < 1.0]
        assert len(starting) == 1
    # Decal overlap between different lines (32 HU raster): measured 0.6 %, before D-132 6.7 % per segment.
    xs = np.arange(-14336.0, 14336.0, 64.0)
    ys = np.arange(-10240.0, 10240.0, 64.0)
    grid_x, grid_y = np.meshgrid(xs, ys)
    half = state.terrain_settings.route_track_width_hu / 2.0
    count = np.zeros(grid_x.shape, dtype=int)
    for line in lines:
        band = np.zeros(grid_x.shape, dtype=bool)
        for (ax, ay), (bx, by) in zip(line, line[1:]):
            dx, dy = bx - ax, by - ay
            t = np.clip(((grid_x - ax) * dx + (grid_y - ay) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
            band |= np.hypot(grid_x - ax - t * dx, grid_y - ay - t * dy) <= half
        count += band
    assert (count > 1).sum() / (count > 0).sum() < 0.02


def test_example_path_decals_join_at_shared_corners_and_texture_coordinates():
    from core import ReplaceTerrain, generate_terrain
    from source.empires_starter import EmpiresStarterProfile, build_empires_starter_document
    from source.path_overlays import TRACK_MATERIAL, TRACK_REPEAT_U, TRACK_V_RANGE

    state = load_project(EXAMPLE)
    terrain = generate_terrain(state)
    committed = ReplaceTerrain(terrain).apply(state)
    document = build_empires_starter_document(committed, terrain, EmpiresStarterProfile()).require_document()
    overlays = [dict(e.properties) for e in document.entities if e.classname == "info_overlay"]
    assert 0 < len(overlays) <= MAX_OVERLAYS // 2
    assert {v["material"] for v in overlays} == {TRACK_MATERIAL}
    assert {(float(v["StartV"]), float(v["EndV"])) for v in overlays} == {TRACK_V_RANGE}

    def corner(overlay, index):
        origin = np.fromstring(overlay["BasisOrigin"], sep=" ")
        offset = np.fromstring(overlay[f"uv{index}"], sep=" ")
        return origin + offset

    joins = 0
    for previous, current in zip(overlays, overlays[1:]):
        if previous["EndU"] == "1":
            assert current["StartU"] == "0"
            continue
        assert previous["EndU"] == current["StartU"]
        assert float(current["StartU"]) in TRACK_REPEAT_U
        assert math.dist(corner(previous, 3), corner(current, 0)) < 0.01
        assert math.dist(corner(previous, 2), corner(current, 1)) < 0.01
        joins += 1
    assert joins > 100
    assert overlays[0]["StartU"] == "0" and overlays[-1]["EndU"] == "1"


def test_bench_levels_a_side_slope_across_the_track_and_keeps_the_line_height():
    from core.terrain.heightfield import GridSampling
    from core.terrain.track_bench import level_track_bench

    sampling = GridSampling(grid_width=129, grid_height=129)
    xs = np.linspace(-8192.0, 8192.0, 129)
    grid_x, grid_y = np.meshgrid(xs, xs)
    tilted = 0.3 * grid_y + 0.05 * grid_x  # 16.7 deg side slope, gentle grade along x
    line = ((-6000.0, 0.0), (6000.0, 0.0))
    out = level_track_bench(tilted, (line,), half_width_hu=192.0, fade_hu=384.0,
                            world_width_hu=16384.0, world_height_hu=16384.0, sampling=sampling)
    on_line = (np.abs(grid_y) < 1.0) & (np.abs(grid_x) <= 6000.0)
    assert np.allclose(out[on_line], tilted[on_line])
    inside = (np.abs(grid_y) <= 192.0) & (np.abs(grid_x) <= 5000.0)
    assert np.allclose(out[inside], 0.05 * grid_x[inside])
    far = np.abs(grid_y) > 192.0 + 384.0
    assert np.array_equal(out[far], tilted[far])


def test_example_tracks_have_no_cross_slope():
    from core import generate_terrain
    from core.analysis import measure_track_profile

    state = load_project(EXAMPLE)
    profile = measure_track_profile(state, generate_terrain(state).heightfield)
    # D-132: before the bench p95 16.5 deg, max 22.7 deg (alternative routes on a tilted corridor floor).
    assert profile.cross_slope_p95_degrees < 2.0
    assert profile.cross_slope_max_degrees < 5.0


def test_example_reachable_slope_band_is_measured_and_narrowed():
    from core import generate_terrain
    from core.analysis import measure_slope_band

    state = load_project(EXAMPLE)
    band = measure_slope_band(state, generate_terrain(state).heightfield)
    assert band.upper_degrees == pytest.approx(45.57, abs=0.01)
    # D-132: before the sharp pad rims 16.2 % of the reachable ground (off-route 20.8 %), > 30 deg 11.7 %.
    # Since the symmetric 34 deg road shoulders the band sits beside the routes instead of on them: the
    # off-route share rose (14.0 % -> 20.6 %) while band area ON the routes halved (16.7 -> 8.1 M HU^2),
    # so the guard is the total share plus the > 30 deg share; off-route only catches a further increase.
    assert band.band_fraction < 0.125
    assert band.steeper_than_30_fraction < 0.07
    assert band.band_fraction_off_route < 0.215
    assert band.reachable_area_hu2 > 0.0


def test_smooth_spline_routes_do_not_double_vertices_in_fillet():
    from core.lane_geometry import evaluate_catmull_rom

    controls = (
        Point2D(-6000.0, 0.0),
        Point2D(-2000.0, 1200.0),
        Point2D(2000.0, -1200.0),
        Point2D(6000.0, 0.0),
    )
    spline = evaluate_catmull_rom(controls)
    route = Route("curved", RouteType.MAIN, spline, 1024.0, control_points=controls)
    (line,) = track_polylines(_state((route,)))
    assert len(line) <= len(spline)
    assert max(_turns(line), default=0.0) <= ARC_STEP_DEGREES + 1e-6


def test_many_curved_routes_exceeding_overlay_budget_simplify_cleanly_for_export():
    from dataclasses import replace

    from core import ReplaceTerrain, generate_terrain
    from source.empires_starter import EmpiresStarterProfile, build_empires_starter_document
    from source.path_overlays import OVERLAY_RESERVE
    from core.lane_geometry import evaluate_catmull_rom

    base_state = load_project(EXAMPLE)
    # Build > 700 total route segments across all routes (well above the 480 overlay budget).
    curved_routes = []
    for index, route in enumerate(base_state.routes):
        a, b = route.points[0], route.points[-1]
        sign = 1.0 if index % 2 == 0 else -1.0
        controls = (
            a,
            Point2D(a.x + (b.x - a.x) * 0.25 + 320.0 * sign, a.y + (b.y - a.y) * 0.25 - 240.0 * sign),
            Point2D(a.x + (b.x - a.x) * 0.50 - 280.0 * sign, a.y + (b.y - a.y) * 0.50 + 280.0 * sign),
            Point2D(a.x + (b.x - a.x) * 0.75 + 260.0 * sign, a.y + (b.y - a.y) * 0.75 - 200.0 * sign),
            b,
        )
        smooth = evaluate_catmull_rom(controls, step_hu=128.0, max_steps_per_span=20)
        curved_routes.append(replace(route, points=smooth, control_points=controls))

    dense_state = replace(base_state, routes=tuple(curved_routes))
    raw_lines = track_polylines(dense_state, clearance_hu=dense_state.terrain_settings.route_track_width_hu * 0.4)
    budget = MAX_OVERLAYS - OVERLAY_RESERVE
    assert sum(len(line) - 1 for line in raw_lines) > budget

    terrain = generate_terrain(dense_state)
    committed = ReplaceTerrain(terrain).apply(dense_state)
    doc_a = build_empires_starter_document(committed, terrain, EmpiresStarterProfile()).require_document()
    doc_b = build_empires_starter_document(committed, terrain, EmpiresStarterProfile()).require_document()
    overlays_a = [dict(e.properties) for e in doc_a.entities if e.classname == "info_overlay"]
    overlays_b = [dict(e.properties) for e in doc_b.entities if e.classname == "info_overlay"]
    assert 0 < len(overlays_a) <= budget
    assert overlays_a == overlays_b


def test_more_than_budget_distinct_track_lines_still_raises_too_many_path_overlays():
    from source.errors import SourceExportError
    from source.path_overlays import OVERLAY_RESERVE, _fit_lines_to_budget

    budget = MAX_OVERLAYS - OVERLAY_RESERVE
    lines = tuple(((float(i * 10), 0.0), (float(i * 10), 100.0)) for i in range(budget + 1))
    with pytest.raises(SourceExportError) as exc_info:
        _fit_lines_to_budget(lines, budget)
    assert exc_info.value.code == "too_many_path_overlays"


def test_branch_routes_from_base_and_resource_stay_aligned_on_route_centerline():
    """Regression: branches leaving a base/resource must never swing off-route across open ground."""

    be = Base(Faction.BE, -8000.0, 4000.0)
    nf = Base(Faction.NF, 8000.0, -4000.0)
    res = Resource("res-north", -4000.0, 1000.0)
    junc = Junction("j-north", -3800.0, -4000.0)
    routes = (
        # Shortest MAIN arm from BE -> j-north (trunk at BE)
        Route(
            "main-west",
            RouteType.MAIN,
            (Point2D(be.x, be.y), Point2D(junc.x, junc.y)),
            2048.0,
            RouteEndpoint.base(Faction.BE),
            RouteEndpoint.junction("j-north"),
        ),
        # Flank SIDE route BE -> res-north -> j-north (branches off BE at ~45 deg)
        Route(
            "flank-to-res",
            RouteType.SIDE,
            (Point2D(be.x, be.y), Point2D(res.x, res.y)),
            2048.0,
            RouteEndpoint.base(Faction.BE),
            RouteEndpoint.resource("res-north"),
        ),
        Route(
            "res-to-junc",
            RouteType.SIDE,
            (Point2D(res.x, res.y), Point2D(junc.x, junc.y)),
            2048.0,
            RouteEndpoint.resource("res-north"),
            RouteEndpoint.junction("j-north"),
        ),
        Route(
            "east-main",
            RouteType.MAIN,
            (Point2D(junc.x, junc.y), Point2D(nf.x, nf.y)),
            2048.0,
            RouteEndpoint.junction("j-north"),
            RouteEndpoint.base(Faction.NF),
        ),
    )

    state = ProjectState(
        map_name="track_alignment",
        map_width_hu=24576.0,
        map_height_hu=16384.0,
        seed=1,
        be_base=be,
        nf_base=nf,
        resources=(res,),
        junctions=(junc,),
        routes=routes,
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, route_track_width_hu=384.0),
    )
    lines = track_polylines(state)

    def dist_to_any_route(pt: tuple[float, float]) -> float:
        best = math.inf
        for r in routes:
            for a, b in zip(r.points, r.points[1:]):
                dx, dy = b.x - a.x, b.y - a.y
                lsq = dx * dx + dy * dy
                t = 0.0 if lsq <= 1e-6 else max(0.0, min(1.0, ((pt[0] - a.x) * dx + (pt[1] - a.y) * dy) / lsq))
                best = min(best, math.hypot(pt[0] - (a.x + t * dx), pt[1] - (a.y + t * dy)))
        return best

    # Every vertex on the flank branch line must lie directly on its route centerline (no 1000+ HU detour),
    # whereas before the fix `lead_in(mode="after")` pulled it thousands of HU into the meadow.
    for line in lines:
        for pt in line:
            assert dist_to_any_route(pt) < 400.0
    # Only the trunk track touches the BE base center directly
    be_hits = [line for line in lines if math.dist(line[0], (be.x, be.y)) < 1.0 or math.dist(line[-1], (be.x, be.y)) < 1.0]
    assert len(be_hits) == 1
