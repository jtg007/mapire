"""Pure helpers for turning map-editor gestures into stable, sparse-handle lane curves.

Coordinates and distances are world-space Hammer Units (HU).  These functions do
not know about widgets, map bounds, or project state; callers clamp gesture data
and apply returned points through their normal command path.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from core.layout import Point2D

_EPS = 1e-7
_CATMULL_ROM_ALPHA = 0.5  # centripetal: guarantees no cusps or loops on uneven spans
_COLLINEAR_TOLERANCE_HU = 1.0


def _distance(a: Point2D, b: Point2D) -> float:
    return math.hypot(b.x - a.x, b.y - a.y)


def _lerp(a: Point2D, b: Point2D, t: float) -> Point2D:
    return Point2D(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)


def _dedupe(points: Sequence[Point2D]) -> tuple[Point2D, ...]:
    out: list[Point2D] = []
    for point in points:
        if not out or _distance(out[-1], point) > _EPS:
            out.append(point)
    if len(out) > 1:
        out[-1] = points[-1]
    return tuple(out)


def _point_to_segment_distance(point: Point2D, a: Point2D, b: Point2D) -> float:
    dx, dy = b.x - a.x, b.y - a.y
    length_sq = dx * dx + dy * dy
    t = 0.0 if length_sq <= _EPS ** 2 else max(0.0, min(1.0, ((point.x - a.x) * dx + (point.y - a.y) * dy) / length_sq))
    return math.hypot(point.x - (a.x + t * dx), point.y - (a.y + t * dy))


def _point_to_line_distance(point: Point2D, a: Point2D, b: Point2D) -> float:
    dx, dy = b.x - a.x, b.y - a.y
    length = math.hypot(dx, dy)
    if length <= _EPS:
        return _distance(point, a)
    return abs((point.x - a.x) * dy - (point.y - a.y) * dx) / length


def _rdp(points: Sequence[Point2D], tolerance: float) -> list[Point2D]:
    """Iterative Ramer-Douglas-Peucker spatial simplification."""
    if len(points) <= 2:
        return list(points)
    keep = {0, len(points) - 1}
    pending = [(0, len(points) - 1)]
    while pending:
        start, end = pending.pop()
        a, b = points[start], points[end]
        dx, dy = b.x - a.x, b.y - a.y
        length_sq = dx * dx + dy * dy
        best_distance, best_index = -1.0, -1
        for i in range(start + 1, end):
            p = points[i]
            projection = (p.x - a.x) * dx + (p.y - a.y) * dy
            t = 0.0 if length_sq <= _EPS ** 2 else max(0.0, min(1.0, projection / length_sq))
            distance = math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy))
            if distance > best_distance:
                best_distance, best_index = distance, i
        if best_distance > tolerance and best_index >= 0:
            keep.add(best_index)
            pending.extend(((start, best_index), (best_index, end)))
    return [points[i] for i in sorted(keep)]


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


def extract_control_points(
    points: Sequence[Point2D],
    *,
    tolerance_hu: float = 160.0,
    max_interior: int = 8,
    min_spacing_hu: float = 320.0,
    preserve_simple: bool = True,
) -> tuple[Point2D, ...]:
    """Reduce a potentially dense polyline to clean, well-spaced editable control points.

    Endpoints are always kept exact. When ``preserve_simple`` is True, routes that
    already have at most 5 spaced points are returned unchanged so hand-placed
    waypoints stay untouched.
    """
    raw = _dedupe(points)
    if len(raw) <= 2:
        return raw

    min_spacing = max(0.0, float(min_spacing_hu))
    if preserve_simple and len(raw) <= 5 and all(_distance(a, b) >= min_spacing * 0.5 for a, b in zip(raw, raw[1:])):
        return raw

    tol = max(16.0, float(tolerance_hu))
    cap = max(1, int(max_interior)) + 2
    simplified = _rdp(raw, tol)
    iterations = 0
    while len(simplified) > cap and iterations < 24:
        tol *= 1.35
        simplified = _rdp(raw, tol)
        iterations += 1

    # Drop closely crowded interior handles so handles never pile up on screen.
    if min_spacing > _EPS:
        while len(simplified) > 2:
            closest_gap = math.inf
            closest_pair = -1
            for idx in range(len(simplified) - 1):
                gap = _distance(simplified[idx], simplified[idx + 1])
                if gap < closest_gap:
                    closest_gap = gap
                    closest_pair = idx
            if closest_gap >= min_spacing or closest_pair < 0:
                break
            left_idx, right_idx = closest_pair, closest_pair + 1
            if left_idx == 0 and right_idx == len(simplified) - 1:
                break
            if left_idx == 0:
                drop_idx = right_idx
            elif right_idx == len(simplified) - 1:
                drop_idx = left_idx
            else:
                left_dev = _point_to_segment_distance(
                    simplified[left_idx], simplified[left_idx - 1], simplified[left_idx + 1]
                )
                right_dev = _point_to_segment_distance(
                    simplified[right_idx], simplified[right_idx - 1], simplified[right_idx + 1]
                )
                drop_idx = left_idx if left_dev <= right_dev else right_idx
            simplified.pop(drop_idx)

    return _dedupe(simplified)


def insert_control_point(controls: Sequence[Point2D], point: Point2D) -> tuple[tuple[Point2D, ...], int]:
    """Insert ``point`` into the closest control span of ``controls`` and return ``(new_controls, index)``."""
    pts = list(_dedupe(controls))
    if len(pts) < 2:
        return tuple(pts), 0

    best_span = 0
    best_dist = math.inf
    for span in range(len(pts) - 1):
        p0, p1, p2, p3 = _catmull_rom_span_quad(pts, span)
        prev = p1
        for step in range(1, 9):
            nxt = _catmull_rom_point(p0, p1, p2, p3, step / 8.0) if len(pts) >= 3 else _lerp(p1, p2, step / 8.0)
            dist = _point_to_segment_distance(point, prev, nxt)
            if dist < best_dist:
                best_dist = dist
                best_span = span
            prev = nxt
    insert_at = best_span + 1
    pts.insert(insert_at, point)
    return tuple(pts), insert_at


def span_midpoints(controls: Sequence[Point2D]) -> tuple[tuple[int, Point2D], ...]:
    """Return ``(insert_index, midpoint)`` on each control span along the evaluated spline."""
    pts = _dedupe(controls)
    if len(pts) < 2:
        return ()
    out: list[tuple[int, Point2D]] = []
    for span in range(len(pts) - 1):
        if len(pts) >= 3:
            p0, p1, p2, p3 = _catmull_rom_span_quad(pts, span)
            mid = _catmull_rom_point(p0, p1, p2, p3, 0.5)
        else:
            mid = _lerp(pts[span], pts[span + 1], 0.5)
        out.append((span + 1, mid))
    return tuple(out)


def simplify_route(
    points: Sequence[Point2D],
    *,
    width_hu: float = 640.0,
    tolerance_hu: float | None = None,
    smooth: bool = True,
) -> tuple[tuple[Point2D, ...], tuple[Point2D, ...]]:
    """Clean up a dense or jagged route into sparse control points and a smooth polyline.

    Returns ``(route_points, control_points)`` with exact preserved endpoints.
    """
    tol = float(tolerance_hu) if tolerance_hu is not None else max(160.0, float(width_hu) * 0.35)
    min_spacing = max(256.0, float(width_hu) * 0.5)
    controls = extract_control_points(
        points,
        tolerance_hu=tol,
        max_interior=8,
        min_spacing_hu=min_spacing,
        preserve_simple=False,
    )
    if smooth and len(controls) >= 3:
        curve = evaluate_catmull_rom(controls, step_hu=max(160.0, float(width_hu) * 0.35))
        return curve, controls
    return controls, controls


def smooth_stroke(points: Sequence[Point2D], tolerance_hu: float) -> tuple[Point2D, ...]:
    """Simplify a freehand stroke and round each retained corner locally.

    ``tolerance_hu`` is the maximum simplification error and the preferred
    corner setback, both measured in HU. Endpoints are always kept exactly.
    Arc setback is capped by adjacent segment lengths, so rounding cannot
    overshoot or reorder the path. Empty and one-point strokes are safe.
    """
    raw = _dedupe(points)
    if len(raw) < 3:
        return raw
    tolerance = max(0.0, float(tolerance_hu))
    simplified = _rdp(raw, tolerance) if tolerance > 0 else list(raw)
    if len(simplified) < 3 or tolerance <= _EPS:
        return tuple(simplified)

    out = [simplified[0]]
    for i in range(1, len(simplified) - 1):
        a, corner, c = simplified[i - 1 : i + 2]
        len_a, len_c = _distance(a, corner), _distance(corner, c)
        if len_a <= _EPS or len_c <= _EPS:
            continue
        setback = min(tolerance, len_a * 0.45, len_c * 0.45)
        before = _lerp(corner, a, setback / len_a)
        after = _lerp(corner, c, setback / len_c)
        if _distance(out[-1], before) > _EPS:
            out.append(before)
        # A quadratic Bezier rounds the corner while staying inside its local
        # triangle. The bounded number of samples is deterministic.
        steps = max(2, min(12, math.ceil(_distance(before, after) / max(tolerance * 0.5, 1.0))))
        for step in range(1, steps + 1):
            t = step / steps
            out.append(_lerp(_lerp(before, corner, t), _lerp(corner, after, t), t))
    out.append(simplified[-1])
    return _dedupe(out)


def _sample_polyline_at(points: Sequence[Point2D], cumulative: Sequence[float], distance: float) -> Point2D:
    if distance <= 0.0:
        return points[0]
    if distance >= cumulative[-1]:
        return points[-1]
    lo, hi = 0, len(cumulative) - 2
    while lo < hi:
        mid = (lo + hi) // 2
        if cumulative[mid + 1] < distance:
            lo = mid + 1
        else:
            hi = mid
    start, end = cumulative[lo], cumulative[lo + 1]
    span = end - start
    if span <= _EPS:
        return points[lo]
    return _lerp(points[lo], points[lo + 1], (distance - start) / span)


def _bend_span_bounds(
    points: Sequence[Point2D], segment_index: int, grab: Point2D, radius_hu: float
) -> tuple[list[float], float, float, float] | None:
    if len(points) < 2 or not (0 <= segment_index < len(points) - 1) or radius_hu <= _EPS:
        return None
    a, b = points[segment_index], points[segment_index + 1]
    seg_len = _distance(a, b)
    if seg_len <= _EPS:
        return None
    projection = (grab.x - a.x) * (b.x - a.x) + (grab.y - a.y) * (b.y - a.y)
    t = max(0.0, min(1.0, projection / (seg_len * seg_len)))
    cumulative = [0.0]
    for left, right in zip(points, points[1:]):
        cumulative.append(cumulative[-1] + _distance(left, right))
    center = cumulative[segment_index] + t * seg_len
    left_span = min(radius_hu, center)
    right_span = min(radius_hu, cumulative[-1] - center)
    if min(left_span, right_span) <= _EPS:
        return None
    return cumulative, center, left_span, right_span


def bend_influence_span(
    points: Sequence[Point2D], segment_index: int, grab: Point2D, radius_hu: float
) -> tuple[Point2D, ...]:
    """Return the portion of ``points`` affected by a bend at ``grab`` with ``radius_hu``."""
    original = tuple(points)
    bounds = _bend_span_bounds(original, segment_index, grab, max(0.0, float(radius_hu)))
    if bounds is None:
        return ()
    cumulative, center, left_span, right_span = bounds
    span_start = center - left_span
    span_end = center + right_span
    out = [_sample_polyline_at(original, cumulative, span_start)]
    for s, pt in zip(cumulative, original):
        if span_start + _EPS < s < span_end - _EPS:
            out.append(pt)
    out.append(_sample_polyline_at(original, cumulative, span_end))
    return _dedupe(out)


def bend_lane(
    points: tuple[Point2D, ...], segment_index: int, grab: Point2D, delta: Point2D, radius_hu: float
) -> tuple[Point2D, ...]:
    """Bend a lane near ``grab`` by ``delta``, tapering smoothly over ``radius_hu``.

    ``segment_index`` identifies the source segment containing the pointer;
    the pointer is projected onto that segment. Displacement follows a cosine
    taper by path distance, shortened on either side to meet a nearby endpoint
    smoothly. The affected span is cleanly re-sampled (at most 17 stations) so
    repeated bends never accumulate dense vertex clusters. Unaffected vertices
    and both endpoints stay exact.
    """
    original = tuple(points)
    radius = max(0.0, float(radius_hu))
    if math.hypot(delta.x, delta.y) <= _EPS:
        return original
    bounds = _bend_span_bounds(original, segment_index, grab, radius)
    if bounds is None:
        return original
    cumulative, center, left_span, right_span = bounds
    span_start = center - left_span
    span_end = center + right_span

    def moved(s: float, point: Point2D) -> Point2D:
        offset = s - center
        span = left_span if offset < 0 else right_span
        if abs(offset) >= span:
            return point
        weight = 0.5 * (1.0 + math.cos(math.pi * offset / span))
        return Point2D(point.x + delta.x * weight, point.y + delta.y * weight)

    moved_points: list[Point2D] = [original[0]]
    # Keep untouched vertices strictly before the bent span exact.
    for idx in range(1, len(original) - 1):
        if cumulative[idx] <= span_start + _EPS:
            moved_points.append(original[idx])
        else:
            break

    # Cleanly re-sample the bent span instead of stacking on top of old interior vertices.
    half_steps = 8
    for step in range(-half_steps, half_steps + 1):
        station = center + step * (left_span if step < 0 else right_span) / half_steps
        if station <= _EPS or station >= cumulative[-1] - _EPS:
            continue
        point = _sample_polyline_at(original, cumulative, station)
        moved_points.append(moved(station, point))

    # Keep untouched vertices strictly after the bent span exact.
    for idx in range(1, len(original) - 1):
        if cumulative[idx] >= span_end - _EPS:
            moved_points.append(original[idx])

    moved_points.append(original[-1])
    return _dedupe(moved_points)
