"""DISP-001 through DISP-010: terrain truth, orientation, and tile invariants."""

from __future__ import annotations

import numpy as np
import pytest

from core import HeightField
from source.displacement import sample_dimension_for_power, sample_heightfield

from .fixtures.source import field_from_function


def _by_coordinate(tiles):
    return {(tile.tile_x, tile.tile_y): tile for tile in tiles}


@pytest.mark.parametrize("power,dimension", ((2, 5), (3, 9), (4, 17)))
def test_power_matrix_dimension_and_flat_absolute_height(power: int, dimension: int) -> None:
    field = HeightField(np.full((3, 4), 345.25), 1200.0, 800.0)
    tiles = sample_heightfield(field, tiles_x=2, tiles_y=2, power=power)

    assert sample_dimension_for_power(power) == dimension
    assert all(tile.absolute_z_hu.shape == (dimension, dimension) for tile in tiles)
    assert all(np.array_equal(tile.absolute_z_hu, np.full((dimension, dimension), 345.25)) for tile in tiles)


def test_disp_002_linear_ramp_has_expected_sample_heights() -> None:
    field = field_from_function(function=lambda x, y: 7.0 + 0.25 * x - 0.5 * y)
    tile = sample_heightfield(field, tiles_x=1, tiles_y=1, power=3)[0]

    for row in range(tile.sample_dimension):
        for column in range(tile.sample_dimension):
            x, y = tile.world_coordinate(row, column)
            assert tile.absolute_z_hu[row, column] == pytest.approx(7.0 + 0.25 * x - 0.5 * y)


def test_disp_003_asymmetric_corners_preserve_row_column_orientation() -> None:
    field = HeightField(np.array([[10.0, 20.0], [30.0, 40.0]]), 100.0, 50.0)
    tile = sample_heightfield(field, tiles_x=1, tiles_y=1, power=2)[0]

    assert tile.absolute_z_hu[0, 0] == 10.0  # southwest
    assert tile.absolute_z_hu[0, -1] == 20.0  # southeast
    assert tile.absolute_z_hu[-1, 0] == 30.0  # northwest
    assert tile.absolute_z_hu[-1, -1] == 40.0  # northeast


@pytest.mark.parametrize("power", (2, 3, 4))
def test_disp_004_and_005_adjacent_tiles_share_identical_edges(power: int) -> None:
    tiles = _by_coordinate(sample_heightfield(field_from_function(), tiles_x=2, tiles_y=2, power=power))

    assert np.array_equal(tiles[(0, 0)].absolute_z_hu[:, -1], tiles[(1, 0)].absolute_z_hu[:, 0])
    assert np.array_equal(tiles[(0, 0)].absolute_z_hu[-1, :], tiles[(0, 1)].absolute_z_hu[0, :])
    assert np.array_equal(tiles[(0, 1)].absolute_z_hu[:, -1], tiles[(1, 1)].absolute_z_hu[:, 0])
    assert np.array_equal(tiles[(1, 0)].absolute_z_hu[-1, :], tiles[(1, 1)].absolute_z_hu[0, :])


@pytest.mark.parametrize("power", (2, 3, 4))
def test_disp_006_four_tiles_share_one_corner_world_point_and_height(power: int) -> None:
    tiles = _by_coordinate(sample_heightfield(field_from_function(), tiles_x=2, tiles_y=2, power=power))
    shared_values = (
        tiles[(0, 0)].absolute_z_hu[-1, -1],
        tiles[(1, 0)].absolute_z_hu[-1, 0],
        tiles[(0, 1)].absolute_z_hu[0, -1],
        tiles[(1, 1)].absolute_z_hu[0, 0],
    )
    shared_coordinates = (
        tiles[(0, 0)].world_coordinate(tiles[(0, 0)].sample_dimension - 1, tiles[(0, 0)].sample_dimension - 1),
        tiles[(1, 0)].world_coordinate(tiles[(1, 0)].sample_dimension - 1, 0),
        tiles[(0, 1)].world_coordinate(0, tiles[(0, 1)].sample_dimension - 1),
        tiles[(1, 1)].world_coordinate(0, 0),
    )

    assert shared_values == pytest.approx((shared_values[0],) * 4)
    assert all(coordinate == shared_coordinates[0] for coordinate in shared_coordinates)


def test_disp_007_rectangular_map_uses_independent_x_y_extents() -> None:
    tile = sample_heightfield(field_from_function(width=12000.0, height=8000.0), tiles_x=1, tiles_y=1, power=2)[0]
    last = tile.sample_dimension - 1

    assert tile.world_coordinate(0, 0) == (-6000.0, -4000.0)
    assert tile.world_coordinate(0, last) == (6000.0, -4000.0)
    assert tile.world_coordinate(last, 0) == (-6000.0, 4000.0)
    assert tile.world_coordinate(last, last) == (6000.0, 4000.0)


def test_disp_008_negative_x_y_tiles_are_normal_world_coordinates() -> None:
    tile = sample_heightfield(field_from_function(), tiles_x=2, tiles_y=2, power=2)[0]

    assert tile.min_x_hu < 0.0
    assert tile.min_y_hu < 0.0
    assert tile.world_coordinate(0, 0) == (-600.0, -400.0)


def test_disp_009_source_sampler_equals_heightfield_world_sampling() -> None:
    field = field_from_function(grid_width=11, grid_height=9)
    tiles = sample_heightfield(field, tiles_x=3, tiles_y=2, power=3)

    for tile in tiles:
        for row in range(tile.sample_dimension):
            for column in range(tile.sample_dimension):
                x, y = tile.world_coordinate(row, column)
                assert tile.absolute_z_hu[row, column] == pytest.approx(field.sample_world(x, y))


def test_disp_010_sampler_does_not_mutate_heightfield() -> None:
    field = field_from_function()
    before = field.values.copy()

    sample_heightfield(field, tiles_x=2, tiles_y=2, power=3)

    assert not field.values.flags.writeable
    assert np.array_equal(field.values, before)
