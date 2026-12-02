"""Level the ground across the drawn tracks (D-132): a road bench with no cross slope.

Every sample within half a track width of a track line takes the height of the nearest point on that line;
outside, the change fades out over ``fade_hu`` (smoothstep).  The height along the line is unchanged, so the
grade a vehicle drives is the same as before; only the tilt across the track goes to ~0 deg (at the sampling
resolution).  Pure numpy, deterministic; the lines come from ``core.track_geometry``.
"""

from __future__ import annotations

import numpy as np

from .heightfield import GridSampling

XY = tuple[float, float]


def _bilinear(values: np.ndarray, world_width_hu: float, world_height_hu: float, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    rows, cols = values.shape
    gx = np.clip((xs + world_width_hu / 2.0) / world_width_hu * (cols - 1), 0.0, cols - 1.0)
    gy = np.clip((ys + world_height_hu / 2.0) / world_height_hu * (rows - 1), 0.0, rows - 1.0)
    x0 = np.minimum(np.floor(gx).astype(int), cols - 2)
    y0 = np.minimum(np.floor(gy).astype(int), rows - 2)
    tx, ty = gx - x0, gy - y0
    top = values[y0, x0] * (1.0 - tx) + values[y0, x0 + 1] * tx
    bottom = values[y0 + 1, x0] * (1.0 - tx) + values[y0 + 1, x0 + 1] * tx
    return top * (1.0 - ty) + bottom * ty


def level_track_bench(
    values: np.ndarray,
    lines: tuple[tuple[XY, ...], ...],
    *,
    half_width_hu: float,
    fade_hu: float,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
) -> np.ndarray:
    """Return ``values`` with a level bench along every line (input not modified)."""

    if not lines or half_width_hu <= 0.0:
        return np.array(values, dtype=np.float64, copy=True)
    xs = np.linspace(-world_width_hu / 2.0, world_width_hu / 2.0, sampling.grid_width)
    ys = np.linspace(-world_height_hu / 2.0, world_height_hu / 2.0, sampling.grid_height)
    grid_x, grid_y = np.meshgrid(xs, ys)
    best = np.full(grid_x.shape, np.inf)
    near_x = np.zeros(grid_x.shape)
    near_y = np.zeros(grid_x.shape)
    reach = half_width_hu + max(fade_hu, 0.0)
    for line in lines:
        for (ax, ay), (bx, by) in zip(line, line[1:]):
            dx, dy = bx - ax, by - ay
            length_sq = dx * dx + dy * dy
            if length_sq <= 0.0:
                continue
            # Only the bounding box of the piece plus the reach can change.
            x_lo, x_hi = min(ax, bx) - reach, max(ax, bx) + reach
            y_lo, y_hi = min(ay, by) - reach, max(ay, by) + reach
            cols = np.nonzero((xs >= x_lo) & (xs <= x_hi))[0]
            rows = np.nonzero((ys >= y_lo) & (ys <= y_hi))[0]
            if cols.size == 0 or rows.size == 0:
                continue
            window = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
            wx, wy = grid_x[window], grid_y[window]
            t = np.clip(((wx - ax) * dx + (wy - ay) * dy) / length_sq, 0.0, 1.0)
            px, py = ax + t * dx, ay + t * dy
            distance = np.hypot(wx - px, wy - py)
            closer = distance < best[window]
            best[window] = np.where(closer, distance, best[window])
            near_x[window] = np.where(closer, px, near_x[window])
            near_y[window] = np.where(closer, py, near_y[window])
    affected = best <= reach
    out = np.array(values, dtype=np.float64, copy=True)
    if not affected.any():
        return out
    centre = _bilinear(values, world_width_hu, world_height_hu, near_x[affected], near_y[affected])
    if fade_hu > 0.0:
        t = np.clip((best[affected] - half_width_hu) / fade_hu, 0.0, 1.0)
        weight = 1.0 - t * t * (3.0 - 2.0 * t)
    else:
        weight = (best[affected] <= half_width_hu).astype(np.float64)
    out[affected] = out[affected] * (1.0 - weight) + centre * weight
    return out
