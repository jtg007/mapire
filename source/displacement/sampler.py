"""Deterministically resample an absolute HeightField into displacement tiles."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from core.terrain.heightfield import HeightField

from ..errors import SourceExportError
from .alpha import sample_alpha_tile, validate_alpha_mask


SUPPORTED_DISPLACEMENT_POWERS = (2, 3, 4)


def sample_dimension_for_power(power: int) -> int:
    """Return the documented ``2**power + 1`` vertex dimension.

    The relation is evidenced by the repository's prior ``vmflib``
    ``Normals``/``Distances`` representation, which explicitly consumes this
    many rows and columns.  This function only establishes writer structure;
    it does not claim VBSP or in-game acceptance.
    """

    if isinstance(power, bool) or not isinstance(power, int) or power not in SUPPORTED_DISPLACEMENT_POWERS:
        raise SourceExportError(
            "unsupported_displacement_power",
            f"supported writer powers are {SUPPORTED_DISPLACEMENT_POWERS}",
            "settings.power",
        )
    return 2**power + 1


def _positive_int(value: int, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SourceExportError("invalid_tile_count", "must be a positive integer", path)
    return value


@dataclass(frozen=True)
class DisplacementTile:
    """One rectangular, X/Y-oriented Source sampling tile.

    ``absolute_z_hu[row, column]`` follows the HeightField convention:
    increasing rows are increasing World-Y and increasing columns are
    increasing World-X.  Edge coordinates are produced once per map, so two
    adjacent tiles read exactly the same shared World-space samples.
    """

    tile_x: int
    tile_y: int
    min_x_hu: float
    max_x_hu: float
    min_y_hu: float
    max_y_hu: float
    power: int
    absolute_z_hu: np.ndarray
    alpha_0_255: np.ndarray | None = None

    def __post_init__(self) -> None:
        dimension = sample_dimension_for_power(self.power)
        values = np.asarray(self.absolute_z_hu, dtype=np.float64)
        if values.shape != (dimension, dimension):
            raise ValueError("absolute_z_hu must match the displacement power dimension")
        if not np.isfinite(values).all():
            raise ValueError("absolute_z_hu must be finite")
        if not all(math.isfinite(float(value)) for value in (self.min_x_hu, self.max_x_hu, self.min_y_hu, self.max_y_hu)):
            raise ValueError("tile bounds must be finite")
        if self.max_x_hu <= self.min_x_hu or self.max_y_hu <= self.min_y_hu:
            raise ValueError("tile bounds must have positive width and height")
        copied = np.array(values, dtype=np.float64, copy=True)
        copied.setflags(write=False)
        object.__setattr__(self, "absolute_z_hu", copied)
        if self.alpha_0_255 is not None:
            alphas = np.asarray(self.alpha_0_255)
            if alphas.shape != (dimension, dimension):
                raise ValueError("alpha_0_255 must match the displacement power dimension")
            if not np.issubdtype(alphas.dtype, np.integer):
                raise ValueError("alpha_0_255 must contain integers")
            if alphas.min() < 0 or alphas.max() > 255:
                raise ValueError("alpha_0_255 values must lie in [0, 255]")
            frozen = np.array(alphas, dtype=np.int64, copy=True)
            frozen.setflags(write=False)
            object.__setattr__(self, "alpha_0_255", frozen)

    @property
    def sample_dimension(self) -> int:
        return self.absolute_z_hu.shape[0]

    def world_coordinate(self, row: int, column: int) -> tuple[float, float]:
        """Return the exact World-HU X/Y coordinate of one tile sample."""

        if not (0 <= row < self.sample_dimension and 0 <= column < self.sample_dimension):
            raise IndexError("tile sample index is outside its displacement grid")
        scale = self.sample_dimension - 1
        x = self.min_x_hu + (self.max_x_hu - self.min_x_hu) * column / scale
        y = self.min_y_hu + (self.max_y_hu - self.min_y_hu) * row / scale
        return x, y


def sample_heightfield(
    heightfield: HeightField,
    *,
    tiles_x: int,
    tiles_y: int,
    power: int,
    alpha_mask: HeightField | None = None,
) -> tuple[DisplacementTile, ...]:
    """Resample one immutable HeightField to deterministic rectangular tiles.

    ``alpha_mask`` is an optional 0..1 blend-weight field on the same world
    rectangle; it is sampled at exactly the export sample coordinates and
    quantized to 0..255 per vertex.  ``None`` preserves the previous
    alpha-free behavior.
    """

    column_count = _positive_int(tiles_x, "settings.tiles_x")
    row_count = _positive_int(tiles_y, "settings.tiles_y")
    dimension = sample_dimension_for_power(power)
    if alpha_mask is not None:
        validate_alpha_mask(alpha_mask, heightfield)

    x_edges = np.linspace(-heightfield.world_width_hu / 2.0, heightfield.world_width_hu / 2.0, column_count + 1)
    y_edges = np.linspace(-heightfield.world_height_hu / 2.0, heightfield.world_height_hu / 2.0, row_count + 1)
    tiles: list[DisplacementTile] = []
    for tile_y in range(row_count):
        min_y = float(y_edges[tile_y])
        max_y = float(y_edges[tile_y + 1])
        sample_ys = np.linspace(min_y, max_y, dimension)
        for tile_x in range(column_count):
            min_x = float(x_edges[tile_x])
            max_x = float(x_edges[tile_x + 1])
            sample_xs = np.linspace(min_x, max_x, dimension)
            values = np.empty((dimension, dimension), dtype=np.float64)
            for row, y in enumerate(sample_ys):
                for column, x in enumerate(sample_xs):
                    values[row, column] = heightfield.sample_world(float(x), float(y))
            alphas = sample_alpha_tile(alpha_mask, sample_xs, sample_ys) if alpha_mask is not None else None
            tiles.append(
                DisplacementTile(
                    tile_x=tile_x,
                    tile_y=tile_y,
                    min_x_hu=min_x,
                    max_x_hu=max_x,
                    min_y_hu=min_y,
                    max_y_hu=max_y,
                    power=power,
                    absolute_z_hu=values,
                    alpha_0_255=alphas,
                )
            )
    return tuple(tiles)
