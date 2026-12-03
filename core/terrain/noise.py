"""Small deterministic NumPy-only noise helpers for the terrain core."""

from __future__ import annotations

from functools import lru_cache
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


@lru_cache(maxsize=256)
def _value_noise_lattice(seed: int, stream: int, cells_x: int, cells_y: int) -> np.ndarray:
    """Return a cached, read-only deterministic value-noise lattice for repeated world queries."""

    lattice = _rng(int(seed), int(stream)).random((int(cells_y) + 3, int(cells_x) + 3))
    lattice.setflags(write=False)
    return lattice


def smooth_value_noise_at(
    wx: np.ndarray,
    wy: np.ndarray,
    *,
    seed: int,
    stream: int,
    wavelength_hu: float,
    origin_x: float,
    origin_y: float,
    span_x: float,
    span_y: float,
) -> np.ndarray:
    """Evaluate C2-continuous quintic value noise in ``[0, 1]`` at arbitrary world ``(wx, wy)``."""

    if wavelength_hu <= 0.0:
        raise ValueError("wavelength_hu must be > 0")
    cells_x = max(2, math.ceil(span_x / wavelength_hu))
    cells_y = max(2, math.ceil(span_y / wavelength_hu))
    lattice = _value_noise_lattice(int(seed), int(stream), cells_x, cells_y)
    u = np.clip((wx - origin_x) / wavelength_hu, 0.0, float(cells_x))
    v = np.clip((wy - origin_y) / wavelength_hu, 0.0, float(cells_y))
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    tx = u - x0
    ty = v - y0
    # Quintic C2 fade eliminates grid-aligned curvature creases in normals & Laplacians.
    tx = tx * tx * tx * (tx * (tx * 6.0 - 15.0) + 10.0)
    ty = ty * ty * ty * (ty * (ty * 6.0 - 15.0) + 10.0)
    a = lattice[y0, x0]
    b = lattice[y0, x0 + 1]
    c = lattice[y0 + 1, x0]
    d = lattice[y0 + 1, x0 + 1]
    top = a * (1.0 - tx) + b * tx
    bottom = c * (1.0 - tx) + d * tx
    return top * (1.0 - ty) + bottom * ty


def domain_warped_ridged_multifractal(
    wx: np.ndarray,
    wy: np.ndarray,
    *,
    seed: int,
    stream: int,
    origin_x: float,
    origin_y: float,
    span_x: float,
    span_y: float,
    base_wavelength_hu: float = 11500.0,
    octaves: int = 4,
    lacunarity: float = 2.09,
    gain: float = 0.50,
    warp_strength_hu: float = 3200.0,
    asymmetry: float = 0.38,
) -> np.ndarray:
    """Evaluate asymmetric, rotated-frame domain-warped ridged multifractal noise in ``[0, 1]``.

    Combines:
    - Two-stage coordinate domain warping so ridges curve and interlock organically instead of
      forming axis-aligned stripes or symmetric cones.
    - Non-orthogonal per-octave frame rotations eliminating cardinal-axis pyramids.
    - Directional scarp/dip skew so mountain ridges have realistic asymmetric flanks.
    - Signal-weighted ridged multifractal octaves clustering fine crags along main crests.
    """

    px = np.asarray(wx, dtype=np.float64)
    py = np.asarray(wy, dtype=np.float64)
    rng = _rng(int(seed), int(stream))
    base_angle = float(rng.uniform(0.0, 2.0 * math.pi))
    skew_angle = float(rng.uniform(0.0, 2.0 * math.pi))

    # Expanded sampling box keeps rotated + warped coordinates strictly inside the lattice.
    diag = math.hypot(span_x, span_y) + 2.0 * abs(float(warp_strength_hu)) + 2048.0
    cx = origin_x + 0.5 * span_x
    cy = origin_y + 0.5 * span_y
    rot_origin_x = cx - 0.5 * diag
    rot_origin_y = cy - 0.5 * diag

    def _eval_rotated(
        x: np.ndarray, y: np.ndarray, *, angle: float, sub_stream: int, wl: float
    ) -> np.ndarray:
        ca, sa = math.cos(angle), math.sin(angle)
        dx = x - cx
        dy = y - cy
        rx = cx + dx * ca - dy * sa
        ry = cy + dx * sa + dy * ca
        return smooth_value_noise_at(
            rx,
            ry,
            seed=seed,
            stream=sub_stream,
            wavelength_hu=wl,
            origin_x=rot_origin_x,
            origin_y=rot_origin_y,
            span_x=diag,
            span_y=diag,
        )

    # Stage 1: macro + mid-scale domain warp breaks up periodicity and rectangular artifacts.
    warp_wl_1 = max(base_wavelength_hu * 1.15, 2048.0)
    warp_wl_2 = max(base_wavelength_hu * 0.52, 1024.0)
    w_x1 = _eval_rotated(px, py, angle=base_angle + 0.37, sub_stream=stream + 11, wl=warp_wl_1) - 0.5
    w_y1 = _eval_rotated(px, py, angle=base_angle + 1.49, sub_stream=stream + 17, wl=warp_wl_1) - 0.5
    w_x2 = _eval_rotated(px, py, angle=base_angle + 2.21, sub_stream=stream + 23, wl=warp_wl_2) - 0.5
    w_y2 = _eval_rotated(px, py, angle=base_angle + 3.05, sub_stream=stream + 29, wl=warp_wl_2) - 0.5

    qx = px + float(warp_strength_hu) * (0.72 * w_x1 + 0.28 * w_x2)
    qy = py + float(warp_strength_hu) * (0.72 * w_y1 + 0.28 * w_y2)

    # Stage 2: asymmetric scarp/dip skew displaces ridges along a strike vector proportional to
    # local warped elevation, turning symmetric domes/cones into tilted alpine mountain ridges.
    skew_field = _eval_rotated(qx, qy, angle=skew_angle, sub_stream=stream + 37, wl=max(base_wavelength_hu * 0.85, 1536.0))
    skew_mag = float(warp_strength_hu) * float(asymmetry) * (skew_field - 0.5)
    qx = qx + skew_mag * math.cos(skew_angle)
    qy = qy + skew_mag * math.sin(skew_angle)

    total = np.zeros_like(px, dtype=np.float64)
    norm = 0.0
    amp = 1.0
    wl = max(float(base_wavelength_hu), 512.0)
    weight = np.ones_like(px, dtype=np.float64)
    eps = 0.018
    inv_smooth = 1.0 / math.sqrt(1.0 + eps)

    for oct_idx in range(max(1, int(octaves))):
        ang = base_angle + oct_idx * 0.69115038  # non-orthogonal rotation per octave
        n = _eval_rotated(qx, qy, angle=ang, sub_stream=stream + 53 + oct_idx * 13, wl=wl)
        centered = 2.0 * n - 1.0
        # Smooth-crested ridge (C2 continuous near zero) avoids harsh digital creases.
        ridge = np.clip(1.0 - np.sqrt(centered * centered + eps) * inv_smooth, 0.0, 1.0)
        ridge = np.power(ridge, 1.45)
        signal = ridge * weight
        total += signal * amp
        norm += amp
        # Multifractal weighting: higher-frequency spurs concentrate along primary ridge flanks.
        weight = np.clip(0.32 + 0.68 * signal * 1.45, 0.25, 1.0)
        amp *= float(gain)
        wl = max(wl / float(lacunarity), 256.0)

    return np.clip(total / max(norm, 1e-9), 0.0, 1.0)
