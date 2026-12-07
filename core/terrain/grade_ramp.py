"""Tank-drivable Ramp-Brush grading and deterministic D4-symmetric Roughen micro-relief.

Pure Python + NumPy, zero Qt or Source I/O imports.  Both operations live on
``TerrainSettings.sculpt_strokes`` via :class:`SculptKind.RAMP` and
:class:`SculptKind.ROUGHEN`, guaranteeing strict determinism, full Undo/Redo,
180°/X/Y/4-way symmetry, and exact Preview = Export parity.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from ..layout import Point2D
from ..terrain_settings import SculptStroke
from .heightfield import HeightField

# Color-coding thresholds for tank climbability in 2D/3D ramp preview.
RAMP_DRIVABLE_MAX_DEG: float = 20.0
RAMP_STEEP_MAX_DEG: float = 28.0
RAMP_DECK_WIDTH_FRACTION: float = 0.56
RAMP_END_FEATHER_FRACTION: float = 0.45

_ROUGHEN_OCTAVES: tuple[tuple[float, float, int], ...] = (
    (480.0, 0.55, 0x9E3779B1),
    (220.0, 0.30, 0x85EBCA77),
    (104.0, 0.15, 0xC2B2AE3D),
)


@dataclass(frozen=True)
class RampMetrics:
    """Measured geometry and climbability classification of a click-drag ramp A -> B."""

    start: Point2D
    end: Point2D
    start_z_hu: float
    end_z_hu: float
    length_hu: float
    delta_z_hu: float
    slope_degrees: float
    grade_class: str  # "drivable" (<= 20 deg) | "steep" (20..28 deg) | "too_steep" (> 28 deg)

    @property
    def is_drivable(self) -> bool:
        return self.grade_class == "drivable"


def classify_ramp_slope(slope_degrees: float) -> str:
    """Return ``'drivable'`` (<= 20°), ``'steep'`` (20–28°), or ``'too_steep'`` (> 28°)."""

    deg = abs(float(slope_degrees))
    if deg <= RAMP_DRIVABLE_MAX_DEG + 1e-9:
        return "drivable"
    if deg <= RAMP_STEEP_MAX_DEG + 1e-9:
        return "steep"
    return "too_steep"


def _sample_height_grid(
    values: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    point: Point2D,
) -> float:
    """Bilinear sample of ``values`` (row 0 = south) at world ``point``."""

    rows, cols = values.shape
    gx = float(np.clip((point.x + world_width_hu / 2.0) / world_width_hu * (cols - 1), 0.0, cols - 1.0))
    gy = float(np.clip((point.y + world_height_hu / 2.0) / world_height_hu * (rows - 1), 0.0, rows - 1.0))
    x0 = min(int(math.floor(gx)), max(0, cols - 2))
    y0 = min(int(math.floor(gy)), max(0, rows - 2))
    x1 = min(x0 + 1, cols - 1)
    y1 = min(y0 + 1, rows - 1)
    fx = gx - x0
    fy = gy - y0
    top = float(values[y0, x0]) * (1.0 - fx) + float(values[y0, x1]) * fx
    bottom = float(values[y1, x0]) * (1.0 - fx) + float(values[y1, x1]) * fx
    return top * (1.0 - fy) + bottom * fy


def measure_ramp_metrics(
    values: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    start: Point2D,
    end: Point2D,
    *,
    end_height_hu: float | None = None,
) -> RampMetrics:
    """Measure horizontal length, elevation delta, slope angle, and tank grade class from A to B."""

    z_start = _sample_height_grid(values, world_width_hu, world_height_hu, start)
    z_end = (
        float(end_height_hu)
        if end_height_hu is not None
        else _sample_height_grid(values, world_width_hu, world_height_hu, end)
    )
    length = math.hypot(float(end.x) - float(start.x), float(end.y) - float(start.y))
    delta_z = z_end - z_start
    if length <= 1e-6:
        slope_deg = 0.0 if abs(delta_z) <= 1e-6 else 90.0
    else:
        slope_deg = math.degrees(math.atan2(abs(delta_z), length))
    return RampMetrics(
        start=start,
        end=end,
        start_z_hu=z_start,
        end_z_hu=z_end,
        length_hu=length,
        delta_z_hu=delta_z,
        slope_degrees=slope_deg,
        grade_class=classify_ramp_slope(slope_deg),
    )


def measure_ramp_metrics_on_field(
    field: HeightField,
    start: Point2D,
    end: Point2D,
    *,
    end_height_hu: float | None = None,
) -> RampMetrics:
    """Convenience wrapper around :func:`measure_ramp_metrics` for a :class:`HeightField`."""

    return measure_ramp_metrics(
        np.asarray(field.values, dtype=np.float64),
        field.world_width_hu,
        field.world_height_hu,
        start,
        end,
        end_height_hu=end_height_hu,
    )


def _quintic_fade(t: np.ndarray) -> np.ndarray:
    """C2 quintic smoothstep on ``[0, 1]`` (zero 1st and 2nd derivatives at 0 and 1)."""

    c = np.clip(t, 0.0, 1.0)
    return c * c * c * (c * (6.0 * c - 15.0) + 10.0)


def _polyline_arc_lengths(points: Sequence[Point2D]) -> tuple[np.ndarray, float]:
    cum = [0.0]
    for a, b in zip(points, points[1:]):
        cum.append(cum[-1] + math.hypot(float(b.x) - float(a.x), float(b.y) - float(a.y)))
    return np.asarray(cum, dtype=np.float64), cum[-1]


def _eval_ramp_patch(
    base_values: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    stroke: SculptStroke,
) -> tuple[int, int, int, int, np.ndarray, np.ndarray] | None:
    """Evaluate one ramp stroke against ``base_values`` returning ``(r0, r1, c0, c1, weight, target_z)``."""

    if len(stroke.points) < 2 or stroke.radius_hu <= 0.0 or stroke.strength <= 0.0:
        return None
    rows, cols = base_values.shape
    if rows < 2 or cols < 2:
        return None
    cum_len, total_len = _polyline_arc_lengths(stroke.points)
    if total_len <= 1e-3:
        return None

    z_start = _sample_height_grid(base_values, world_width_hu, world_height_hu, stroke.points[0])
    z_end = (
        float(stroke.target_height_hu)
        if stroke.target_height_hu is not None
        else _sample_height_grid(base_values, world_width_hu, world_height_hu, stroke.points[-1])
    )

    outer_half = float(stroke.radius_hu)
    deck_half = max(32.0, outer_half * RAMP_DECK_WIDTH_FRACTION)
    bank_span = max(outer_half - deck_half, 1e-6)
    end_fade = min(outer_half * RAMP_END_FEATHER_FRACTION, max(64.0, total_len * 0.25))
    margin = outer_half + end_fade

    xs_pts = [float(p.x) for p in stroke.points]
    ys_pts = [float(p.y) for p in stroke.points]
    min_x, max_x = min(xs_pts) - margin, max(xs_pts) + margin
    min_y, max_y = min(ys_pts) - margin, max(ys_pts) + margin

    half_w = world_width_hu / 2.0
    half_h = world_height_hu / 2.0
    step_x = world_width_hu / (cols - 1)
    step_y = world_height_hu / (rows - 1)

    c0 = max(0, int(math.floor((min_x + half_w) / step_x)) - 1)
    c1 = min(cols, int(math.ceil((max_x + half_w) / step_x)) + 2)
    r0 = max(0, int(math.floor((min_y + half_h) / step_y)) - 1)
    r1 = min(rows, int(math.ceil((max_y + half_h) / step_y)) + 2)
    if c0 >= c1 or r0 >= r1:
        return None

    grid_x = -half_w + np.arange(c0, c1, dtype=np.float64) * step_x
    grid_y = -half_h + np.arange(r0, r1, dtype=np.float64) * step_y
    xx, yy = np.meshgrid(grid_x, grid_y)

    if len(stroke.points) == 2:
        ax, ay = float(stroke.points[0].x), float(stroke.points[0].y)
        bx, by = float(stroke.points[1].x), float(stroke.points[1].y)
        ux = (bx - ax) / total_len
        uy = (by - ay) / total_len
        rx = xx - ax
        ry = yy - ay
        s_along = rx * ux + ry * uy
        d_lat = np.abs(-rx * uy + ry * ux)
    else:
        best_dist_sq = np.full(xx.shape, np.inf, dtype=np.float64)
        s_along = np.zeros(xx.shape, dtype=np.float64)
        d_lat = np.full(xx.shape, np.inf, dtype=np.float64)
        seg_count = len(stroke.points) - 1
        for seg_idx in range(seg_count):
            a = stroke.points[seg_idx]
            b = stroke.points[seg_idx + 1]
            ax, ay = float(a.x), float(a.y)
            bx, by = float(b.x), float(b.y)
            seg_len = float(cum_len[seg_idx + 1] - cum_len[seg_idx])
            if seg_len <= 1e-6:
                continue
            ux, uy = (bx - ax) / seg_len, (by - ay) / seg_len
            rx, ry = xx - ax, yy - ay
            proj = rx * ux + ry * uy
            clamped = np.clip(proj, 0.0, seg_len)
            px = ax + clamped * ux
            py = ay + clamped * uy
            dist_sq = (xx - px) ** 2 + (yy - py) ** 2
            closer = dist_sq < best_dist_sq
            if np.any(closer):
                best_dist_sq = np.where(closer, dist_sq, best_dist_sq)
                lat = np.abs(-rx * uy + ry * ux)
                if seg_idx == 0:
                    s_cand = np.where(proj < 0.0, proj, float(cum_len[0]) + clamped)
                elif seg_idx == seg_count - 1:
                    s_cand = np.where(proj > seg_len, float(cum_len[-2]) + proj, float(cum_len[seg_idx]) + clamped)
                else:
                    s_cand = float(cum_len[seg_idx]) + clamped
                s_along = np.where(closer, s_cand, s_along)
                d_lat = np.where(closer, lat, d_lat)

    bank_u = np.clip((d_lat - deck_half) / bank_span, 0.0, 1.0)
    bank_weight = np.where(d_lat <= deck_half, 1.0, 1.0 - _quintic_fade(bank_u))

    d_beyond = np.where(s_along < 0.0, -s_along, np.where(s_along > total_len, s_along - total_len, 0.0))
    long_u = np.clip(d_beyond / max(end_fade, 1e-6), 0.0, 1.0)
    long_weight = np.where(d_beyond <= 0.0, 1.0, 1.0 - _quintic_fade(long_u))

    blend_strength = min(1.0, float(stroke.strength))
    weight = np.clip(bank_weight * long_weight * blend_strength, 0.0, 1.0)
    if not np.any(weight > 0.0):
        return None
    t_elev = np.clip(s_along / total_len, 0.0, 1.0)
    target_z = z_start + (z_end - z_start) * t_elev
    return (r0, r1, c0, c1, weight, target_z)


def apply_ramp_stroke(
    values: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    stroke: SculptStroke,
) -> np.ndarray:
    """Grade a smooth, laterally level, tank-drivable ramp connecting ``points[0]`` to ``points[-1]``."""

    result = np.array(values, dtype=np.float64, copy=True)
    evaluated = _eval_ramp_patch(result, world_width_hu, world_height_hu, stroke)
    if evaluated is None:
        return result
    r0, r1, c0, c1, weight, target_z = evaluated
    patch = result[r0:r1, c0:c1]
    patch[:] = patch * (1.0 - weight) + target_z * weight
    return result


def apply_ramp_strokes_batch(
    values: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    strokes: Sequence[SculptStroke],
) -> np.ndarray:
    """Apply a symmetric batch of ramp strokes simultaneously against the pre-batch elevation grid.

    Evaluating every stroke in the batch against ``values`` and combining overlapping regions via
    order-independent weighted averaging (``sum(w_i * z_i) / sum(w_i)`` with ``max(w_i)`` blend)
    guarantees bit-identical symmetry even when mirrored ramps overlap near the symmetry axis.
    """

    if not strokes:
        return np.array(values, dtype=np.float64, copy=True)
    if len(strokes) == 1:
        return apply_ramp_stroke(values, world_width_hu, world_height_hu, strokes[0])
    base = np.array(values, dtype=np.float64, copy=True)
    w_sum = np.zeros(base.shape, dtype=np.float64)
    wz_sum = np.zeros(base.shape, dtype=np.float64)
    w_max = np.zeros(base.shape, dtype=np.float64)
    touched = False
    for stroke in strokes:
        evaluated = _eval_ramp_patch(base, world_width_hu, world_height_hu, stroke)
        if evaluated is None:
            continue
        r0, r1, c0, c1, weight, target_z = evaluated
        w_sum[r0:r1, c0:c1] += weight
        wz_sum[r0:r1, c0:c1] += weight * target_z
        w_max[r0:r1, c0:c1] = np.maximum(w_max[r0:r1, c0:c1], weight)
        touched = True
    if not touched:
        return base
    active = w_sum > 1e-12
    avg_target = np.divide(wz_sum, w_sum, out=base.copy(), where=active)
    return np.where(active, base * (1.0 - w_max) + avg_target * w_max, base)


def _hash_lattice_2d(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic vectorized 2D lattice hash returning float64 values in ``[-1, 1]``."""

    # Pure uint64 SplitMix mixing — portable across Linux/Windows and 32/64-bit NumPy.
    ux = ix.astype(np.int64).view(np.uint64)
    uy = iy.astype(np.int64).view(np.uint64)
    h = (
        ux * np.uint64(0x9E3779B97F4A7C15)
        ^ uy * np.uint64(0xBF58476D1CE4E5B9)
        ^ np.uint64(seed & 0xFFFFFFFFFFFFFFFF)
    )
    h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    h = h ^ (h >> np.uint64(31))
    # Map top 53 bits to [-1, 1].
    unit = (h >> np.uint64(11)).astype(np.float64) * (1.0 / float(1 << 53))
    return 2.0 * unit - 1.0


def _value_noise_c2(xs: np.ndarray, ys: np.ndarray, wavelength_hu: float, seed: int) -> np.ndarray:
    """C2-continuous world-space value noise evaluated at arbitrary world coordinates."""

    gx = xs / wavelength_hu
    gy = ys / wavelength_hu
    ix = np.floor(gx).astype(np.int64)
    iy = np.floor(gy).astype(np.int64)
    fx = _quintic_fade(gx - ix)
    fy = _quintic_fade(gy - iy)

    v00 = _hash_lattice_2d(ix, iy, seed)
    v10 = _hash_lattice_2d(ix + 1, iy, seed)
    v01 = _hash_lattice_2d(ix, iy + 1, seed)
    v11 = _hash_lattice_2d(ix + 1, iy + 1, seed)

    top = v00 * (1.0 - fx) + v10 * fx
    bot = v01 * (1.0 - fx) + v11 * fx
    return top * (1.0 - fy) + bot * fy


def _symmetric_fbm_micro_relief(xs: np.ndarray, ys: np.ndarray, seed_bias: int = 0) -> np.ndarray:
    """D4-symmetric (exact under 180°, Mirror X, Mirror Y & 4-way) C2 multi-octave fBm in ``[-1, 1]``."""

    total = np.zeros(xs.shape, dtype=np.float64)
    for wavelength, amp, base_seed in _ROUGHEN_OCTAVES:
        s = base_seed ^ (seed_bias * 0x27D4EB2D)
        # Averaging all 4 quadrant reflections preserves C2 smoothness across x=0 and y=0 while
        # guaranteeing bit-identical micro-relief for symmetric strokes in every symmetry mode.
        n = 0.25 * (
            _value_noise_c2(xs, ys, wavelength, s)
            + _value_noise_c2(-xs, ys, wavelength, s)
            + _value_noise_c2(xs, -ys, wavelength, s)
            + _value_noise_c2(-xs, -ys, wavelength, s)
        )
        total += amp * n
    # Re-expand standard deviation after 4-way averaging (sqrt(4) = 2.0) and smoothly bound to [-1, 1].
    return np.tanh(total * 2.35)


def apply_roughen_stroke(
    values: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    stroke: SculptStroke,
) -> np.ndarray:
    """Apply deterministic local fBm micro-relief along ``stroke.points``.

    ``stroke.strength`` specifies peak relief amplitude in HU (> 0); ``stroke.target_height_hu``
    can optionally act as a deterministic integer seed bias (``None`` = default seed 0).
    """

    from .sculpt import _distance_to_polyline, sculpt_falloff_weights

    result = np.array(values, dtype=np.float64, copy=True)
    if not stroke.points or stroke.radius_hu <= 0.0 or stroke.strength <= 0.0:
        return result
    rows, cols = result.shape
    if rows < 2 or cols < 2:
        return result

    radius = float(stroke.radius_hu)
    xs_pts = [float(p.x) for p in stroke.points]
    ys_pts = [float(p.y) for p in stroke.points]
    min_x, max_x = min(xs_pts) - radius, max(xs_pts) + radius
    min_y, max_y = min(ys_pts) - radius, max(ys_pts) + radius

    half_w = world_width_hu / 2.0
    half_h = world_height_hu / 2.0
    step_x = world_width_hu / (cols - 1)
    step_y = world_height_hu / (rows - 1)

    c0 = max(0, int(math.floor((min_x + half_w) / step_x)) - 1)
    c1 = min(cols, int(math.ceil((max_x + half_w) / step_x)) + 2)
    r0 = max(0, int(math.floor((min_y + half_h) / step_y)) - 1)
    r1 = min(rows, int(math.ceil((max_y + half_h) / step_y)) + 2)
    if c0 >= c1 or r0 >= r1:
        return result

    grid_x = -half_w + np.arange(c0, c1, dtype=np.float64) * step_x
    grid_y = -half_h + np.arange(r0, r1, dtype=np.float64) * step_y
    xx, yy = np.meshgrid(grid_x, grid_y)

    dist = _distance_to_polyline(xx, yy, stroke.points)
    norm = np.clip(dist / radius, 0.0, 1.0)
    falloff = sculpt_falloff_weights(norm, stroke.falloff)
    if not np.any(falloff > 0.0):
        return result

    seed_bias = int(round(float(stroke.target_height_hu))) if stroke.target_height_hu is not None else 0
    relief = _symmetric_fbm_micro_relief(xx, yy, seed_bias=seed_bias)
    patch = result[r0:r1, c0:c1]
    patch += falloff * relief * float(stroke.strength)
    return result


__all__ = [
    "RAMP_DECK_WIDTH_FRACTION",
    "RAMP_DRIVABLE_MAX_DEG",
    "RAMP_END_FEATHER_FRACTION",
    "RAMP_STEEP_MAX_DEG",
    "RampMetrics",
    "apply_ramp_stroke",
    "apply_roughen_stroke",
    "classify_ramp_slope",
    "measure_ramp_metrics",
    "measure_ramp_metrics_on_field",
]
