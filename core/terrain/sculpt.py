"""Deterministic, local terrain sculpting strokes applied in world HU space (D-146).

Strokes are stored explicitly in ``TerrainSettings.sculpt_strokes`` so every edit
is serializable, reproducible across seeds/reloads, supports undo/redo, and yields
the exact same heights in preview and Source export (Preview = Export).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ..layout import Point2D
from ..terrain_settings import SculptFalloff, SculptKind, SculptStroke
from .cliff_escarpment import apply_cliff_stroke
from .grade_ramp import apply_ramp_stroke, apply_ramp_strokes_batch, apply_roughen_stroke
from .prefab_pocket import apply_prefab_pocket_stroke


def sculpt_falloff_weights(norm: np.ndarray, falloff: SculptFalloff = SculptFalloff.SOFT) -> np.ndarray:
    """Compute radial brush weights in ``[0, 1]`` for normalized distance ``norm`` in ``[0, 1]``.

    - ``SOFT``: smooth C1 bell ``(1 - r^2)^2`` (bit-identical to legacy sculpt falloff).
    - ``LINEAR``: straight cone ``1 - r``.
    - ``SHARP``: full-strength core up to ``0.70 * R`` with C1 smoothstep rim drop to 0 at ``R``.
    """

    clamped = np.clip(norm, 0.0, 1.0)
    if falloff is SculptFalloff.LINEAR:
        return 1.0 - clamped
    if falloff is SculptFalloff.SHARP:
        t = np.clip((1.0 - clamped) / 0.30, 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)
    return (1.0 - clamped * clamped) ** 2


def _distance_to_polyline(
    xs: np.ndarray,
    ys: np.ndarray,
    points: Sequence[Point2D],
) -> np.ndarray:
    """Minimum Euclidean distance (HU) from every grid sample to ``points``."""

    if len(points) == 1:
        p0 = points[0]
        return np.hypot(xs - float(p0.x), ys - float(p0.y))
    best_sq = np.full(xs.shape, np.inf, dtype=np.float64)
    for first, second in zip(points, points[1:]):
        ax, ay = float(first.x), float(first.y)
        bx, by = float(second.x), float(second.y)
        dx, dy = bx - ax, by - ay
        len_sq = dx * dx + dy * dy
        if len_sq <= 1e-12:
            d_sq = (xs - ax) ** 2 + (ys - ay) ** 2
        else:
            t = np.clip(((xs - ax) * dx + (ys - ay) * dy) / len_sq, 0.0, 1.0)
            px = ax + t * dx
            py = ay + t * dy
            d_sq = (xs - px) ** 2 + (ys - py) ** 2
        best_sq = np.minimum(best_sq, d_sq)
    return np.sqrt(best_sq)


def _sample_height(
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


def _smooth_patch(patch: np.ndarray, passes: int = 3) -> np.ndarray:
    """Separable 3x3 weighted smoothing kernel (pure numpy, deterministic)."""

    out = patch.astype(np.float64, copy=True)
    for _ in range(passes):
        padded = np.pad(out, 1, mode="edge")
        out = (
            padded[:-2, :-2]
            + 2.0 * padded[:-2, 1:-1]
            + padded[:-2, 2:]
            + 2.0 * padded[1:-1, :-2]
            + 4.0 * padded[1:-1, 1:-1]
            + 2.0 * padded[1:-1, 2:]
            + padded[2:, :-2]
            + 2.0 * padded[2:, 1:-1]
            + padded[2:, 2:]
        ) / 16.0
    return out


def plateau_target_height_hu(
    ground_z_hu: float,
    height_hu: float,
    water_level_hu: float | None = None,
) -> float:
    """Target elevation for a ``PLATEAU`` stroke, lifting cleanly above water when submerged."""

    base_z = float(ground_z_hu)
    if water_level_hu is not None:
        base_z = max(base_z, float(water_level_hu))
    return base_z + float(height_hu)


def apply_sculpt_stroke(
    values: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    stroke: SculptStroke,
) -> np.ndarray:
    """Return a new float64 height grid with one ``SculptStroke`` applied."""

    if stroke.kind is SculptKind.RAMP:
        return apply_ramp_stroke(values, world_width_hu, world_height_hu, stroke)
    if stroke.kind is SculptKind.ROUGHEN:
        return apply_roughen_stroke(values, world_width_hu, world_height_hu, stroke)
    if stroke.kind is SculptKind.POCKET:
        return apply_prefab_pocket_stroke(values, world_width_hu, world_height_hu, stroke)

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

    pad = 4 if stroke.kind is SculptKind.SMOOTH else 1
    c0 = max(0, int(math.floor((min_x + half_w) / step_x)) - pad)
    c1 = min(cols, int(math.ceil((max_x + half_w) / step_x)) + 1 + pad)
    r0 = max(0, int(math.floor((min_y + half_h) / step_y)) - pad)
    r1 = min(rows, int(math.ceil((max_y + half_h) / step_y)) + 1 + pad)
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

    patch = result[r0:r1, c0:c1]
    if stroke.kind is SculptKind.RAISE:
        patch += falloff * float(stroke.strength)
    elif stroke.kind is SculptKind.LOWER:
        patch -= falloff * float(stroke.strength)
    elif stroke.kind is SculptKind.FLATTEN:
        target = (
            float(stroke.target_height_hu)
            if stroke.target_height_hu is not None
            else _sample_height(result, world_width_hu, world_height_hu, stroke.points[0])
        )
        weight = np.clip(falloff * min(1.0, float(stroke.strength)), 0.0, 1.0)
        patch[:] = patch * (1.0 - weight) + target * weight
    elif stroke.kind is SculptKind.SMOOTH:
        blurred = _smooth_patch(patch, passes=4)
        weight = np.clip(falloff * min(1.0, float(stroke.strength)), 0.0, 1.0)
        patch[:] = patch * (1.0 - weight) + blurred * weight
    elif stroke.kind is SculptKind.CLIFF:
        return apply_cliff_stroke(result, world_width_hu, world_height_hu, stroke)
    elif stroke.kind is SculptKind.PLATEAU:
        if stroke.falloff is SculptFalloff.SHARP:
            inner_radius = radius * 0.84
        elif stroke.falloff is SculptFalloff.LINEAR:
            inner_radius = radius * 0.72
        else:
            inner_radius = radius * 0.62
        ramp_width = max(radius - inner_radius, 1e-6)
        ramp_t = np.clip(1.0 - (dist - inner_radius) / ramp_width, 0.0, 1.0)
        if stroke.falloff is SculptFalloff.LINEAR:
            outer_curve = ramp_t
        else:
            outer_curve = ramp_t * ramp_t * ramp_t * (ramp_t * (6.0 * ramp_t - 15.0) + 10.0)
        plat_falloff = np.where(
            dist <= inner_radius,
            1.0,
            outer_curve,
        )
        target = (
            float(stroke.target_height_hu)
            if stroke.target_height_hu is not None
            else _sample_height(result, world_width_hu, world_height_hu, stroke.points[0]) + float(stroke.strength)
        )
        patch[:] = patch * (1.0 - plat_falloff) + target * plat_falloff
    return result


def _is_symmetric_ramp_partner(a: SculptStroke, b: SculptStroke, eps: float = 1e-2) -> bool:
    if (
        a.kind is not SculptKind.RAMP
        or b.kind is not SculptKind.RAMP
        or len(a.points) != len(b.points)
        or abs(a.radius_hu - b.radius_hu) > 1e-6
        or abs(a.strength - b.strength) > 1e-6
        or a.target_height_hu != b.target_height_hu
        or a.falloff is not b.falloff
    ):
        return False
    for sx, sy in ((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0)):
        if all(
            abs(pa.x * sx - pb.x) <= eps and abs(pa.y * sy - pb.y) <= eps
            for pa, pb in zip(a.points, b.points)
        ):
            return True
    return False


def apply_sculpt_strokes(
    values: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    strokes: Sequence[SculptStroke],
) -> np.ndarray:
    """Apply a sequence of ``SculptStroke`` values in order, batching simultaneous symmetric ramps."""

    result = np.array(values, dtype=np.float64, copy=True)
    i = 0
    n = len(strokes)
    while i < n:
        stroke = strokes[i]
        if stroke.kind is SculptKind.RAMP:
            batch = [stroke]
            j = i + 1
            while j < n and len(batch) < 4 and _is_symmetric_ramp_partner(stroke, strokes[j]):
                batch.append(strokes[j])
                j += 1
            result = apply_ramp_strokes_batch(result, world_width_hu, world_height_hu, batch)
            i = j
        else:
            result = apply_sculpt_stroke(result, world_width_hu, world_height_hu, stroke)
            i += 1
    return result


__all__ = [
    "SculptFalloff",
    "SculptKind",
    "SculptStroke",
    "apply_sculpt_stroke",
    "apply_sculpt_strokes",
    "plateau_target_height_hu",
    "sculpt_falloff_weights",
]
