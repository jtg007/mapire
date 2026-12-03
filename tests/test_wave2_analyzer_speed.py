"""Wave-2 bit-exact parity and edge-case tests for TerrainAnalyzer optimizations."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sys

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
    TerrainMetadata,
    TerrainResult,
    TerrainSettings,
    TerrainStyle,
    analyze_terrain,
    load_project,
)
from core.analysis.terrain_analyzer import (
    _connected_components,
    _one_sided_width,
    _one_sided_widths_vectorized,
    _ray_limit,
    _ray_limits_vectorized,
    _slope_field,
)
from core.terrain.generator import generate_terrain


_REPO_ROOT = Path(__file__).resolve().parent.parent
_CANYON_PATHS = _REPO_ROOT / "examples" / "canyon_paths.project.json"

_EXPECTED_DIGESTS = {
    "corridor_widths": "a1325998524ec2a5a4ebc1726bb7228f4451c3e215b307441d68f7f3639a89e4",
    "components": "a8f513eeddef555ee1b45452540a4361fdadd889211e9857ce310f634fc45520",
    "component_labels": "00b450bc2bad5c488a0f9de137c42ab772a17bd8f4cb0fdd1d97c4925270376d",
    "terrain_connectivity": "5a596e58ecfa17431a49a9f6b6339a861920dbb605b7f9f163b266510501126e",
    "routes": "f4735e142ea6f07667aa4148f9531a02f0a44f6e0552ac829f5069f6e6d8e7c5",
}
_EXPECTED_QUANTIZED_ROUTES_DIGEST = "66efce4b97a182a49e8ac4e6456a66952e3c96ff3c308df73b0cb786e41ebbf2"


def _make_state(
    *,
    width: float = 200.0,
    height: float = 200.0,
    routes: tuple[Route, ...] = (),
) -> ProjectState:
    return ProjectState(
        map_name="wave2_analyzer_fixture",
        map_width_hu=width,
        map_height_hu=height,
        seed=11,
        be_base=Base(Faction.BE, -width * 0.4, 0.0),
        nf_base=Base(Faction.NF, width * 0.4, 0.0),
        routes=routes,
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, default_route_width_hu=20.0),
    )


def _make_terrain(values: np.ndarray, width: float = 200.0, height: float = 200.0) -> TerrainResult:
    field = HeightField(values, width, height)
    return TerrainResult(
        heightfield=field,
        style=TerrainStyle.FLAT,
        metadata=TerrainMetadata(float(values.min()), float(values.max())),
    )


def _make_route(points: tuple[Point2D, ...], route_id: str = "main") -> Route:
    return Route(
        route_id,
        RouteType.MAIN,
        points,
        20.0,
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.base(Faction.NF),
    )


def test_canyon_paths_reference_digests_bit_exact() -> None:
    state = load_project(_CANYON_PATHS)
    terrain = generate_terrain(state)
    an = analyze_terrain(state, terrain, settings=state.terrain_analysis_settings)

    assert an.traversability is not None
    actual = {
        "corridor_widths": hashlib.sha256(repr(an.corridor_widths).encode("utf-8")).hexdigest(),
        "components": hashlib.sha256(repr(an.traversability.components).encode("utf-8")).hexdigest(),
        "component_labels": hashlib.sha256(an.traversability.component_labels.tobytes()).hexdigest(),
        "terrain_connectivity": hashlib.sha256(repr(an.terrain_connectivity).encode("utf-8")).hexdigest(),
    }
    for key, expected_digest in actual.items():
        assert expected_digest == _EXPECTED_DIGESTS[key], key

    # Cross-platform quantized route digest (glibc vs MSVC UCRT libm math.atan can differ by 1 ULP).
    quantized_routes = tuple(
        (
            r.route_id,
            r.route_type.value,
            round(r.route_length_hu, 6),
            round(r.min_elevation_hu, 6),
            round(r.max_elevation_hu, 6),
            round(r.elevation_range_hu, 6),
            round(r.mean_centerline_slope_grade, 9),
            round(r.max_centerline_slope_grade, 9),
            round(r.mean_centerline_slope_degrees, 9),
            round(r.max_centerline_slope_degrees, 9),
            None if r.fraction_under_slope_threshold is None else round(r.fraction_under_slope_threshold, 9),
            r.sample_count,
        )
        for r in an.routes
    )
    assert hashlib.sha256(repr(quantized_routes).encode("utf-8")).hexdigest() == _EXPECTED_QUANTIZED_ROUTES_DIGEST
    if sys.platform != "win32":
        assert hashlib.sha256(repr(an.routes).encode("utf-8")).hexdigest() == _EXPECTED_DIGESTS["routes"]
    # Exact repeatability on the current platform
    an_repeat = analyze_terrain(state, terrain, settings=state.terrain_analysis_settings)
    assert repr(an_repeat.routes) == repr(an.routes)


def test_corridor_flat_terrain_reaches_map_edges() -> None:
    values = np.full((21, 21), 50.0, dtype=np.float64)
    route = _make_route((Point2D(-80.0, 20.0), Point2D(80.0, 20.0)))
    state = _make_state(width=200.0, height=200.0, routes=(route,))
    result = analyze_terrain(state, _make_terrain(values), max_slope_degrees=15.0)

    assert len(result.corridor_widths) == 1
    cw = result.corridor_widths[0]
    assert cw.minimum_effective_width_hu == pytest.approx(200.0)
    assert cw.mean_effective_width_hu == pytest.approx(200.0)
    for sample in cw.samples:
        assert sample.effective_width_hu == pytest.approx(200.0)


def test_corridor_steep_boundary_and_edge_rays_match_scalar_bit_for_bit() -> None:
    # Construct a heightfield that exercises:
    # 1. Flat interior with steep wall only at the very outer border (fails at `limit`, returns `previous`)
    # 2. Steep interior peak (fails at `passes(0.0)`)
    # 3. Rays starting right on the map edge (`limit <= _EPSILON` on one side, full width on the other)
    # 4. Non-dyadic spacing so repeated addition `d += spacing_hu` is tested across multiple chunks.
    grid = 65
    width = 300.0
    height = 200.0
    xs = np.linspace(-width / 2.0, width / 2.0, grid)
    ys = np.linspace(-height / 2.0, height / 2.0, grid)
    xx, yy = np.meshgrid(xs, ys)

    # Smooth valley + steep cliffs near y = +/-75 and a steep border lip at x = +/-150
    values = np.zeros((grid, grid), dtype=np.float64)
    values += np.maximum(0.0, np.abs(yy) - 60.0) * math.tan(math.radians(35.0))
    # Steep island near (-50, 0) so some origins fail passes(0.0)
    dist_island = np.hypot(xx + 50.0, yy)
    values += np.maximum(0.0, 12.0 - dist_island) * math.tan(math.radians(50.0))
    # Steep lip strictly on the outer x boundary so horizontal rays fail right at `limit`
    values[:, 0] += 80.0
    values[:, -1] += 80.0

    field = HeightField(values, width, height)
    slope = _slope_field(field)

    rng = np.random.default_rng(2026)
    n_random = 250
    rx = rng.uniform(-width / 2.0, width / 2.0, size=n_random)
    ry = rng.uniform(-height / 2.0, height / 2.0, size=n_random)
    angles = rng.uniform(0.0, 2.0 * math.pi, size=n_random)
    rdx = np.cos(angles)
    rdy = np.sin(angles)

    # Explicit boundary rays: on edges, corners, axis-aligned, zero direction
    edge_x = np.array([-width / 2.0, width / 2.0, 0.0, 0.0, -width / 2.0, width / 2.0, 0.0, -50.0, 20.0], dtype=np.float64)
    edge_y = np.array([0.0, 0.0, -height / 2.0, height / 2.0, -height / 2.0, height / 2.0, 0.0, 0.0, 99.5], dtype=np.float64)
    edge_dx = np.array([-1.0, 1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 1.0, 0.0], dtype=np.float64)
    edge_dy = np.array([0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    all_x = np.concatenate((rx, edge_x))
    all_y = np.concatenate((ry, edge_y))
    all_dx = np.concatenate((rdx, edge_dx))
    all_dy = np.concatenate((rdy, edge_dy))

    vec_limits = _ray_limits_vectorized(field, all_x, all_y, all_dx, all_dy)
    scalar_limits = np.array(
        [_ray_limit(field, float(x), float(y), float(dx), float(dy)) for x, y, dx, dy in zip(all_x, all_y, all_dx, all_dy)],
        dtype=np.float64,
    )
    assert np.array_equal(vec_limits, scalar_limits)

    # Test several spacings: small (multi-chunk), medium, and very large (0 coarse steps)
    for spacing in (1.3, 4.7, 500.0):
        for threshold in (10.0, 25.0, 60.0):
            vec_w = _one_sided_widths_vectorized(field, slope, all_x, all_y, all_dx, all_dy, spacing, threshold)
            scalar_w = np.array(
                [
                    _one_sided_width(field, slope, float(x), float(y), float(dx), float(dy), spacing, threshold)
                    for x, y, dx, dy in zip(all_x, all_y, all_dx, all_dy)
                ],
                dtype=np.float64,
            )
            assert np.array_equal(vec_w, scalar_w), f"Bit mismatch at spacing={spacing}, threshold={threshold}"


def test_corridor_route_along_map_edge_and_no_routes() -> None:
    values = np.full((17, 17), 10.0, dtype=np.float64)
    edge_route = _make_route((Point2D(-100.0, -100.0), Point2D(100.0, -100.0)), route_id="south_edge")
    state_edge = _make_state(width=200.0, height=200.0, routes=(edge_route,))
    res_edge = analyze_terrain(state_edge, _make_terrain(values), max_slope_degrees=20.0)
    assert len(res_edge.corridor_widths) == 1
    # One normal points outside (limit == 0), the other spans the full 200 HU map height.
    assert res_edge.corridor_widths[0].minimum_effective_width_hu == pytest.approx(200.0)
    assert res_edge.corridor_widths[0].mean_effective_width_hu == pytest.approx(200.0)

    state_empty = _make_state(width=200.0, height=200.0, routes=())
    res_empty = analyze_terrain(state_empty, _make_terrain(values), max_slope_degrees=20.0)
    assert res_empty.corridor_widths == ()


def test_connected_components_edge_cases_and_exact_bfs_parity() -> None:
    # Single-cell component
    single = np.zeros((5, 5), dtype=bool)
    single[2, 3] = True
    comps, labels = _connected_components(single, 16.0)
    assert len(comps) == 1
    assert comps[0].component_id == 0
    assert comps[0].cell_count == 1
    assert comps[0].area_hu2 == 16.0
    assert (comps[0].min_cell_x, comps[0].min_cell_y, comps[0].max_cell_x, comps[0].max_cell_y) == (3, 2, 3, 2)
    assert labels[2, 3] == 0
    assert int(np.count_nonzero(labels == -1)) == 24
    assert labels.dtype == np.int64
    assert not labels.flags.writeable

    # Diagonal-only cells must remain separate (4-connectivity)
    diag = np.eye(4, dtype=bool)
    comps_d, labels_d = _connected_components(diag, 4.0)
    assert len(comps_d) == 4
    assert [c.component_id for c in comps_d] == [0, 1, 2, 3]
    assert [int(labels_d[i, i]) for i in range(4)] == [0, 1, 2, 3]

    # All-false mask and zero-sized mask
    empty_comps, empty_labels = _connected_components(np.zeros((3, 4), dtype=bool), 9.0)
    assert empty_comps == ()
    assert np.all(empty_labels == -1)
    assert not empty_labels.flags.writeable

    zero_comps, zero_labels = _connected_components(np.zeros((0, 5), dtype=bool), 9.0)
    assert zero_comps == ()
    assert zero_labels.shape == (0, 5)
    assert zero_labels.dtype == np.int64
    assert not zero_labels.flags.writeable

    # Non-contiguous transposed random mask parity against naive BFS
    rng = np.random.default_rng(77)
    raw = rng.random((23, 19)) < 0.52
    mask = raw.T  # non-contiguous F-order view
    comps_opt, labels_opt = _connected_components(mask, 2.5)

    # Naive reference BFS
    h, w = mask.shape
    ref_labels = np.full((h, w), -1, dtype=np.int64)
    ref_comps = []
    cid = 0
    for sy in range(h):
        for sx in range(w):
            if not mask[sy, sx] or ref_labels[sy, sx] != -1:
                continue
            q = [(sy, sx)]
            ref_labels[sy, sx] = cid
            cells = []
            while q:
                y, x = q.pop(0)
                cells.append((y, x))
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and ref_labels[ny, nx] == -1:
                        ref_labels[ny, nx] = cid
                        q.append((ny, nx))
            ys = [c[0] for c in cells]
            xs = [c[1] for c in cells]
            ref_comps.append((cid, len(cells), float(len(cells) * 2.5), min(xs), min(ys), max(xs), max(ys)))
            cid += 1

    assert np.array_equal(labels_opt, ref_labels)
    assert [
        (c.component_id, c.cell_count, c.area_hu2, c.min_cell_x, c.min_cell_y, c.max_cell_x, c.max_cell_y)
        for c in comps_opt
    ] == ref_comps
