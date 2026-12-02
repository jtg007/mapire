"""Pure Catmull-Rom curve evaluation for gameplay routes."""

from __future__ import annotations

import math
from collections.abc import Sequence

from .layout import Point2D

_EPS = 1e-7
_CATMULL_ROM_ALPHA = 0.5  # centripetal: guarantees no cusps or loops on uneven spans
_COLLINEAR_TOLERANCE_HU = 1.0


def _distance(a: Point2D, b: Point2D) -> float:
    return math.hypot(b.x - a.x, b.y - a.y)


def _dedupe(points: Sequence[Point2D]) -> tuple[Point2D, ...]:
    out: list[Point2D] = []
    for point in points:
        if not out or _distance(out[-1], point) > _EPS:
            out.append(point)
    if len(out) > 1:
        out[-1] = points[-1]
    return tuple(out)


def _point_to_line_distance(point: Point2D, a: Point2D, b: Point2D) -> float:
    dx, dy = b.x - a.x, b.y - a.y
    length = math.hypot(dx, dy)
    if length <= _EPS:
        return _distance(point, a)
    return abs((point.x - a.x) * dy - (point.y - a.y) * dx) / length


def _catmull_rom_point(p0: Point2D, p1: Point2D, p2: Point2D, p3: Point2D, u: float) -> Point2D:
    """Evaluate one centripetal Catmull-Rom point between ``p1`` (u=0) and ``p2`` (u=1)."""
    d01 = _distance(p0, p1)
    d12 = _distance(p1, p2)
    d23 = _distance(p2, p3)
    if d12 <= _EPS:
        return p1
    t0 = 0.0
    t1 = t0 + max(d01, _EPS) ** _CATMULL_ROM_ALPHA
    t2 = t1 + max(d12, _EPS) ** _CATMULL_ROM_ALPHA
    t3 = t2 + max(d23, _EPS) ** _CATMULL_ROM_ALPHA
    t = t1 + (t2 - t1) * u

    def mix(a: Point2D, b: Point2D, ta: float, tb: float) -> Point2D:
        denom = tb - ta
        if abs(denom) <= _EPS:
            return a
        w = (t - ta) / denom
        return Point2D(a.x + (b.x - a.x) * w, a.y + (b.y - a.y) * w)

    a1 = mix(p0, p1, t0, t1)
    a2 = mix(p1, p2, t1, t2)
    a3 = mix(p2, p3, t2, t3)
    b1 = mix(a1, a2, t0, t2)
    b2 = mix(a2, a3, t1, t3)
    return mix(b1, b2, t1, t2)


def _catmull_rom_span_quad(controls: Sequence[Point2D], span_index: int) -> tuple[Point2D, Point2D, Point2D, Point2D]:
    n = len(controls)
    p1 = controls[span_index]
    p2 = controls[span_index + 1]
    p0 = controls[span_index - 1] if span_index > 0 else Point2D(2.0 * p1.x - p2.x, 2.0 * p1.y - p2.y)
    p3 = controls[span_index + 2] if span_index + 2 < n else Point2D(2.0 * p2.x - p1.x, 2.0 * p2.y - p1.y)
    return p0, p1, p2, p3


def evaluate_catmull_rom(
    controls: Sequence[Point2D],
    *,
    step_hu: float = 192.0,
    min_steps_per_span: int = 3,
    max_steps_per_span: int = 12,
) -> tuple[Point2D, ...]:
    """Sample a smooth centripetal Catmull-Rom curve passing through every control point.

    Straight collinear spans emit only their endpoint so straight stretches stay
    minimal. Endpoints and every interior control point are passed through exactly.
    """
    pts = _dedupe(controls)
    if len(pts) <= 2:
        return pts

    step = max(32.0, float(step_hu))
    min_steps = max(2, int(min_steps_per_span))
    max_steps = max(min_steps, int(max_steps_per_span))

    out: list[Point2D] = [pts[0]]
    for span in range(len(pts) - 1):
        p0, p1, p2, p3 = _catmull_rom_span_quad(pts, span)
        span_len = _distance(p1, p2)
        if span_len <= _EPS:
            continue
        # Straight spans stay minimal without redundant interior points.
        if (
            _point_to_line_distance(p0, p1, p2) <= _COLLINEAR_TOLERANCE_HU
            and _point_to_line_distance(p3, p1, p2) <= _COLLINEAR_TOLERANCE_HU
        ):
            out.append(p2)
            continue
        steps = max(min_steps, min(max_steps, math.ceil(span_len / step)))
        for idx in range(1, steps):
            out.append(_catmull_rom_point(p0, p1, p2, p3, idx / steps))
        out.append(p2)
    return _dedupe(out)


__all__ = ["evaluate_catmull_rom"]
