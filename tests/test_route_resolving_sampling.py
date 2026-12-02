"""D-101: the default terrain raster resolves the narrowest canyon route."""

from __future__ import annotations

from dataclasses import replace
import sys
from pathlib import Path

import pytest

from core import GridSampling, Point2D, TerrainStyle, analyze_terrain, generate_terrain
from core.terrain.generator import ROUTE_CELLS_PER_WIDTH, route_resolving_sampling

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from generate_medium_classic_candidate import build_candidate_state  # noqa: E402


def test_non_canyon_keeps_historical_grid() -> None:
    state = build_candidate_state()
    flat = replace(state, terrain_settings=replace(state.terrain_settings, style=TerrainStyle.FLAT))
    assert route_resolving_sampling(flat) == GridSampling()


def test_canyon_grid_resolves_narrowest_route() -> None:
    state = build_candidate_state()
    sampling = route_resolving_sampling(state)
    narrowest = min(route.width_hu for route in state.routes)
    spacing_x = state.map_width_hu / (sampling.grid_width - 1)
    spacing_y = state.map_height_hu / (sampling.grid_height - 1)
    assert spacing_x <= narrowest / ROUTE_CELLS_PER_WIDTH
    assert spacing_y <= narrowest / ROUTE_CELLS_PER_WIDTH
    # power-of-two cells for whole displacement tiles (D-096)
    for grid in (sampling.grid_width, sampling.grid_height):
        cells = grid - 1
        assert cells & (cells - 1) == 0


def test_explicit_sampling_still_wins() -> None:
    state = build_candidate_state()
    terrain = generate_terrain(state, sampling=GridSampling(65, 65))
    assert terrain.heightfield.grid_width == 65


def test_medium_candidate_resources_reachable_over_terrain() -> None:
    """Regression for the stage-1c bot finding: every resource on its own nav island."""

    state = build_candidate_state()
    terrain = generate_terrain(state)
    result = analyze_terrain(state, terrain, max_slope_degrees=30.0)
    connectivity = result.terrain_connectivity
    assert connectivity is not None
    assert connectivity.connected_under_slope_threshold is True
    assert connectivity.unreachable_from_be == ()
    assert connectivity.unreachable_from_nf == ()


def test_coarse_historical_grid_is_reported_unreachable() -> None:
    state = build_candidate_state()
    terrain = generate_terrain(state, sampling=GridSampling(65, 65))
    result = analyze_terrain(state, terrain, max_slope_degrees=30.0)
    assert result.terrain_connectivity is not None
    assert result.terrain_connectivity.resources_reachable is False


def test_narrow_routes_never_exceed_the_displacement_reserve() -> None:
    from core.terrain.generator import MAX_AUTO_GRID_CELL_COUNT

    state = build_candidate_state()
    narrow = replace(state, routes=tuple(replace(route, width_hu=200.0) for route in state.routes))
    sampling = route_resolving_sampling(narrow)
    cells_x, cells_y = sampling.grid_width - 1, sampling.grid_height - 1
    assert cells_x * cells_y <= MAX_AUTO_GRID_CELL_COUNT
    assert cells_x & (cells_x - 1) == 0 and cells_y & (cells_y - 1) == 0
    # medium layout at its own width stays at the measured 256 x 256 raster (D-101)
    medium = route_resolving_sampling(state)
    assert (medium.grid_width, medium.grid_height) == (257, 257)
