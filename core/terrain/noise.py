"""Small deterministic NumPy-only noise helpers for the terrain core."""

from __future__ import annotations

import math

import numpy as np

from ..terrain_settings import TerrainVariation


def resize_bilinear(source: np.ndarray, grid_width: int, grid_height: int) -> np.ndarray:
    """Resample a 2-D array without changing its row/column orientation."""

    source = np.asarray(source, dtype=np.float64)
    if source.ndim != 2 or source.shape[0] < 2 or source.shape[1] < 2:
        raise ValueError("source must be a two-dimensional array with at least 2x2 samples")
    if not np.isfinite(source).all():
        raise ValueError("source must contain only finite values")
    if source.shape == (grid_height, grid_width):
        return np.array(source, dtype=np.float64, copy=True)

    source_height, source_width = source.shape
    source_x = np.linspace(0.0, source_width - 1.0, grid_width)
    source_y = np.linspace(0.0, source_height - 1.0, grid_height)
    x0 = np.floor(source_x).astype(np.int64)
    y0 = np.floor(source_y).astype(np.int64)
    x1 = np.minimum(x0 + 1, source_width - 1)
    y1 = np.minimum(y0 + 1, source_height - 1)
    tx = source_x - x0
    ty = source_y - y0

    top = source[y0[:, None], x0[None, :]]
    right = source[y0[:, None], x1[None, :]]
    bottom = source[y1[:, None], x0[None, :]]
    bottom_right = source[y1[:, None], x1[None, :]]
    horizontal_top = top * (1.0 - tx[None, :]) + right * tx[None, :]
    horizontal_bottom = bottom * (1.0 - tx[None, :]) + bottom_right * tx[None, :]
    return horizontal_top * (1.0 - ty[:, None]) + horizontal_bottom * ty[:, None]


def _rng(seed: int, stream: int) -> np.random.Generator:
    """Create an explicit RNG stream without touching NumPy's global state."""

    unsigned_seed = int(seed) & ((1 << 64) - 1)
    sequence = np.random.SeedSequence(
        [unsigned_seed & 0xFFFFFFFF, (unsigned_seed >> 32) & 0xFFFFFFFF, int(stream)]
    )
    return np.random.default_rng(sequence)


def _control_noise(seed: int, grid_width: int, grid_height: int, stream: int, scale: int) -> np.ndarray:
    control_width = max(2, min(17, math.ceil(grid_width / scale) + 1))
    control_height = max(2, min(17, math.ceil(grid_height / scale) + 1))
    control = _rng(seed, stream).random((control_height, control_width))
    return resize_bilinear(control, grid_width, grid_height)


def normalized_terrain_noise(
    seed: int,
    grid_width: int,
    grid_height: int,
    variation: TerrainVariation,
) -> np.ndarray:
    """Return deterministic noise in 0..1 with a measurable variation mode."""

    low = _control_noise(seed, grid_width, grid_height, stream=11, scale=16)
    medium = _control_noise(seed, grid_width, grid_height, stream=17, scale=8)
    fine = _control_noise(seed, grid_width, grid_height, stream=23, scale=4)
    if variation is TerrainVariation.SMOOTH:
        combined = 0.78 * low + 0.22 * medium
    else:
        combined = 0.48 * low + 0.32 * medium + 0.20 * fine
    minimum = float(combined.min())
    maximum = float(combined.max())
    if math.isclose(minimum, maximum, rel_tol=0.0, abs_tol=1e-15):
        return np.full_like(combined, 0.5)
    return (combined - minimum) / (maximum - minimum)


def smooth_value_noise(
    seed: int,
    stream: int,
    world_width_hu: float,
    world_height_hu: float,
    grid_width: int,
    grid_height: int,
    wavelength_hu: float,
) -> np.ndarray:
    """Smooth 0..1 noise on a lattice of ``wavelength_hu`` spacing (smoothstep interpolation).

    Unlike :func:`normalized_terrain_noise` (bilinear, creased) the value and the slope are continuous.
    Between two lattice values ``a`` and ``b`` the slope never exceeds ``1.5 * |a - b| / wavelength_hu``.
    The result is not renormalised, so its range is a property of the lattice, not of the raster.
    """

    if wavelength_hu <= 0.0:
        raise ValueError("wavelength_hu must be > 0")
    cells_x = max(1, math.ceil(world_width_hu / wavelength_hu))
    cells_y = max(1, math.ceil(world_height_hu / wavelength_hu))
    lattice = _rng(seed, stream).random((cells_y + 2, cells_x + 2))
    u = np.linspace(0.0, world_width_hu / wavelength_hu, grid_width)
    v = np.linspace(0.0, world_height_hu / wavelength_hu, grid_height)
    x0 = np.minimum(np.floor(u).astype(np.int64), cells_x)
    y0 = np.minimum(np.floor(v).astype(np.int64), cells_y)
    tx = u - x0
    ty = v - y0
    tx = tx * tx * (3.0 - 2.0 * tx)
    ty = ty * ty * (3.0 - 2.0 * ty)
    a = lattice[y0[:, None], x0[None, :]]
    b = lattice[y0[:, None], x0[None, :] + 1]
    c = lattice[y0[:, None] + 1, x0[None, :]]
    d = lattice[y0[:, None] + 1, x0[None, :] + 1]
    top = a * (1.0 - tx[None, :]) + b * tx[None, :]
    bottom = c * (1.0 - tx[None, :]) + d * tx[None, :]
    return top * (1.0 - ty[:, None]) + bottom * ty[:, None]
