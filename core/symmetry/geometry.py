"""Point/yaw transforms, mode detection, Catmull-Rom curve math, and live route helpers."""

from __future__ import annotations

from collections.abc import Sequence
import math

from ..layout import (
    Base,
    EndpointKind,
    Faction,
    Point2D,
    Route,
    RouteEndpoint,
    StarterBuildingOverride,
)
from ..project_state import ProjectState
from ..terrain.primitives import coastal_axis_info
from ..terrain_settings import LAYOUT_SHAPED_STYLES, TerrainStyle
from .types import (
    SymmetryFixOptions,
    SymmetryMode,
    _CATMULL_ROM_ALPHA,
    _COLLINEAR_TOLERANCE_HU,
    _EPS,
    _MIN_BASE_SEPARATION_HU,
)

# ------------------------------------------------------------------ basic math


def symmetric_point(point: Point2D, mode: SymmetryMode) -> Point2D | None:
    """Return the mirrored partner of ``point`` around world origin (0, 0), or ``None``."""

    if mode is SymmetryMode.OFF:
        return None
    if mode is SymmetryMode.POINT_180:
        return Point2D(-point.x, -point.y)
    if mode is SymmetryMode.MIRROR_X:
        return Point2D(-point.x, point.y)
    if mode is SymmetryMode.MIRROR_Y:
        return Point2D(point.x, -point.y)
    return None


def symmetric_points(point: Point2D, mode: SymmetryMode, *, eps: float = 1e-3) -> tuple[Point2D, ...]:
    """Return all distinct mirrored partners of ``point`` under ``mode`` (supports 4-way ``QUAD_XY``)."""

    if mode is SymmetryMode.OFF:
        return ()
    if mode is SymmetryMode.QUAD_XY:
        raw = (
            Point2D(-point.x, point.y),
            Point2D(point.x, -point.y),
            Point2D(-point.x, -point.y),
        )
    else:
        single = symmetric_point(point, mode)
        raw = (single,) if single is not None else ()
    result: list[Point2D] = []
    for cand in raw:
        if math.hypot(cand.x - point.x, cand.y - point.y) <= eps:
            continue
        if any(math.hypot(cand.x - prev.x, cand.y - prev.y) <= eps for prev in result):
            continue
        result.append(cand)
    return tuple(result)


def transform_point(point: Point2D, mode: SymmetryMode) -> Point2D:
    """Apply active symmetry transformation ``mode`` to ``point``."""

    result = symmetric_point(point, mode)
    if result is None:
        raise ValueError(f"active symmetry mode required, got {mode!r}")
    return result


def symmetric_yaw(yaw_degrees: float, mode: SymmetryMode) -> float:
    """Return the mirrored Source yaw angle (degrees, 0..360) for ``mode``."""

    yaw = float(yaw_degrees) % 360.0
    if mode is SymmetryMode.POINT_180:
        return (yaw + 180.0) % 360.0
    if mode is SymmetryMode.MIRROR_X:
        return (180.0 - yaw) % 360.0
    if mode is SymmetryMode.MIRROR_Y:
        return (-yaw) % 360.0
    return yaw


def symmetric_transforms(
    point: Point2D,
    yaw_degrees: float,
    mode: SymmetryMode,
    *,
    eps: float = 1e-3,
) -> tuple[tuple[Point2D, float], ...]:
    """Return all distinct ``(mirrored_point, mirrored_yaw)`` partners under ``mode`` (supports 4-way ``QUAD_XY``)."""

    if mode is SymmetryMode.OFF:
        return ()
    submodes = (
        (SymmetryMode.MIRROR_X, SymmetryMode.MIRROR_Y, SymmetryMode.POINT_180)
        if mode is SymmetryMode.QUAD_XY
        else (mode,)
    )
    result: list[tuple[Point2D, float]] = []
    for sub in submodes:
        cand = symmetric_point(point, sub)
        if cand is None:
            continue
        if math.hypot(cand.x - point.x, cand.y - point.y) <= eps:
            continue
        if any(math.hypot(cand.x - prev[0].x, cand.y - prev[0].y) <= eps for prev in result):
            continue
        result.append((cand, symmetric_yaw(yaw_degrees, sub)))
    return tuple(result)


def symmetric_polylines(
    points: Sequence[Point2D],
    mode: SymmetryMode,
    *,
    eps: float = 1e-3,
) -> tuple[tuple[Point2D, ...], ...]:
    """Return all distinct mirrored copies of polyline/polygon ``points`` under ``mode`` (supports ``QUAD_XY``)."""

    if mode is SymmetryMode.OFF or not points:
        return ()
    submodes = (
        (SymmetryMode.MIRROR_X, SymmetryMode.MIRROR_Y, SymmetryMode.POINT_180)
        if mode is SymmetryMode.QUAD_XY
        else (mode,)
    )
    primary = tuple(points)

    def _same_seq(a: tuple[Point2D, ...], b: tuple[Point2D, ...]) -> bool:
        return len(a) == len(b) and all(math.hypot(pa.x - pb.x, pa.y - pb.y) <= eps for pa, pb in zip(a, b))

    result: list[tuple[Point2D, ...]] = []
    for sub in submodes:
        mirrored = tuple(symmetric_point(p, sub) or p for p in primary)
        if _same_seq(mirrored, primary):
            continue
        if any(_same_seq(mirrored, prev) for prev in result):
            continue
        result.append(mirrored)
    return tuple(result)


def average_symmetric_yaw(yaw_a: float, yaw_b: float, mode: SymmetryMode) -> tuple[float, float]:
    """Return ``(new_yaw_a, new_yaw_b)`` that are exact mirrors and minimize angular shift."""

    a = float(yaw_a) % 360.0
    b_in_a = symmetric_yaw(yaw_b, mode)
    rad_a = math.radians(a)
    rad_b = math.radians(b_in_a)
    sx = math.cos(rad_a) + math.cos(rad_b)
    sy = math.sin(rad_a) + math.sin(rad_b)
    if math.hypot(sx, sy) < 1e-9:
        avg_a = a
    else:
        avg_a = math.degrees(math.atan2(sy, sx)) % 360.0
    return avg_a, symmetric_yaw(avg_a, mode)


def _dist(a: Point2D, b: Point2D) -> float:
    return math.hypot(b.x - a.x, b.y - a.y)


def _lerp(a: Point2D, b: Point2D, t: float) -> Point2D:
    return Point2D(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)


def project_to_axis(point: Point2D, mode: SymmetryMode) -> Point2D:
    """Orthogonal projection of ``point`` onto the fixed set of ``mode``."""

    tp = transform_point(point, mode)
    return Point2D(0.5 * (point.x + tp.x), 0.5 * (point.y + tp.y))


def axis_distance(point: Point2D, mode: SymmetryMode) -> float:
    """Euclidean distance from ``point`` to the fixed set of ``mode``."""

    tp = transform_point(point, mode)
    return 0.5 * _dist(point, tp)


def clamp_symmetric(point: Point2D, half_w: float, half_h: float) -> Point2D:
    """Clamp ``point`` symmetrically to ``[-half_w, half_w] x [-half_h, half_h]``."""

    return Point2D(
        max(-half_w, min(half_w, float(point.x))),
        max(-half_h, min(half_h, float(point.y))),
    )


def _mirror_faction(faction: Faction | None) -> Faction | None:
    if faction is Faction.BE:
        return Faction.NF
    if faction is Faction.NF:
        return Faction.BE
    return None


def _mode_swaps_factions(
    mode: SymmetryMode,
    be_base: Base | None,
    nf_base: Base | None,
) -> bool:
    """True when ``mode`` maps BE's half onto NF's half (so BE/NF plot factions swap)."""

    if mode is SymmetryMode.POINT_180:
        return True
    if be_base is not None and nf_base is not None:
        if mode is SymmetryMode.MIRROR_X:
            return abs(be_base.x - nf_base.x) >= abs(be_base.y - nf_base.y)
        if mode is SymmetryMode.MIRROR_Y:
            return abs(be_base.y - nf_base.y) > abs(be_base.x - nf_base.x)
    return True


def _mirror_faction_for_mode(
    faction: Faction | None,
    mode: SymmetryMode,
    be_base: Base | None,
    nf_base: Base | None,
) -> Faction | None:
    if faction is None:
        return None
    if _mode_swaps_factions(mode, be_base, nf_base):
        return _mirror_faction(faction)
    return faction


def starter_symmetry_submode(
    mode: SymmetryMode,
    be_base: Base | None,
    nf_base: Base | None,
) -> SymmetryMode | None:
    """Return the active involution mapping BE <-> NF starter buildings, or ``None``."""

    if mode is SymmetryMode.OFF:
        return None
    if mode is SymmetryMode.QUAD_XY:
        if be_base is not None and nf_base is not None:
            be_pt = Point2D(be_base.x, be_base.y)
            nf_pt = Point2D(nf_base.x, nf_base.y)
            return min(
                (SymmetryMode.POINT_180, SymmetryMode.MIRROR_X, SymmetryMode.MIRROR_Y),
                key=lambda sub: _dist(transform_point(be_pt, sub), nf_pt),
            )
        return SymmetryMode.POINT_180
    if _mode_swaps_factions(mode, be_base, nf_base):
        return mode
    return None


def symmetric_starter_building_override(
    override: StarterBuildingOverride,
    mode: SymmetryMode,
    *,
    be_base: Base | None = None,
    nf_base: Base | None = None,
) -> StarterBuildingOverride | None:
    """Return the opposite faction's mirrored ``StarterBuildingOverride`` under ``mode``."""

    sub = starter_symmetry_submode(mode, be_base, nf_base)
    if sub is None:
        return None
    partner_faction = _mirror_faction(override.faction)
    if partner_faction is None:
        return None
    mx: float | None = None
    my: float | None = None
    if override.x is not None and override.y is not None:
        mp = symmetric_point(Point2D(override.x, override.y), sub)
        if mp is not None:
            mx, my = float(mp.x), float(mp.y)
    myaw = (
        symmetric_yaw(override.yaw_degrees, sub)
        if override.yaw_degrees is not None
        else None
    )
    return StarterBuildingOverride(
        faction=partner_faction,
        kind=override.kind,
        x=mx,
        y=my,
        yaw_degrees=myaw,
        z_offset_hu=float(override.z_offset_hu),
        deleted=bool(override.deleted),
    )


def _next_id(prefix: str, used_ids: set[str]) -> str:
    index = 1
    while f"{prefix}-{index}" in used_ids:
        index += 1
    created = f"{prefix}-{index}"
    used_ids.add(created)
    return created


def _default_tolerances(state: ProjectState, options: SymmetryFixOptions) -> tuple[float, float]:
    min_dim = max(512.0, min(float(state.map_width_hu), float(state.map_height_hu)))
    axis_tol = (
        float(options.snap_axis_tolerance_hu)
        if options.snap_axis_tolerance_hu is not None
        else min(640.0, 0.05 * min_dim)
    )
    pair_tol = (
        float(options.pair_tolerance_hu)
        if options.pair_tolerance_hu is not None
        else min(4096.0, 0.24 * min_dim)
    )
    return max(0.0, axis_tol), max(0.0, pair_tol)


# ------------------------------------------------------------------ curve math


def _dedupe_polyline(points: Sequence[Point2D], eps: float = 1e-4) -> tuple[Point2D, ...]:
    out: list[Point2D] = []
    for pt in points:
        if not out or _dist(out[-1], pt) > eps:
            out.append(pt)
    if len(out) > 1 and points:
        out[-1] = points[-1]
        if len(out) > 2 and _dist(out[-2], out[-1]) <= eps:
            out.pop(-2)
    return tuple(out)


def _point_to_line_distance(point: Point2D, a: Point2D, b: Point2D) -> float:
    dx, dy = b.x - a.x, b.y - a.y
    length = math.hypot(dx, dy)
    if length <= _EPS:
        return _dist(point, a)
    return abs((point.x - a.x) * dy - (point.y - a.y) * dx) / length


def _catmull_rom_point(p0: Point2D, p1: Point2D, p2: Point2D, p3: Point2D, u: float) -> Point2D:
    d01 = _dist(p0, p1)
    d12 = _dist(p1, p2)
    d23 = _dist(p2, p3)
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


def evaluate_catmull_rom(
    controls: Sequence[Point2D],
    *,
    step_hu: float = 192.0,
    min_steps_per_span: int = 3,
    max_steps_per_span: int = 12,
) -> tuple[Point2D, ...]:
    """Sample a centripetal Catmull-Rom spline passing through every control point."""

    pts = _dedupe_polyline(controls, eps=_EPS)
    if len(pts) <= 2:
        return pts

    step = max(32.0, float(step_hu))
    min_steps = max(2, int(min_steps_per_span))
    max_steps = max(min_steps, int(max_steps_per_span))

    out: list[Point2D] = [pts[0]]
    n = len(pts)
    for span in range(n - 1):
        p1 = pts[span]
        p2 = pts[span + 1]
        p0 = pts[span - 1] if span > 0 else Point2D(2.0 * p1.x - p2.x, 2.0 * p1.y - p2.y)
        p3 = pts[span + 2] if span + 2 < n else Point2D(2.0 * p2.x - p1.x, 2.0 * p2.y - p1.y)
        span_len = _dist(p1, p2)
        if span_len <= _EPS:
            continue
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
    return _dedupe_polyline(out, eps=_EPS)


def _arc_fractions(points: Sequence[Point2D]) -> tuple[list[float], float]:
    if len(points) <= 1:
        return [0.0], 0.0
    cum = [0.0]
    for a, b in zip(points, points[1:]):
        cum.append(cum[-1] + _dist(a, b))
    total = cum[-1]
    if total <= _EPS:
        n = len(points)
        return [i / max(1, n - 1) for i in range(n)], 0.0
    return [c / total for c in cum], total


def _sample_polyline(points: Sequence[Point2D], frac: float) -> Point2D:
    if len(points) == 1:
        return points[0]
    frac = max(0.0, min(1.0, float(frac)))
    fracs, _ = _arc_fractions(points)
    if frac <= 0.0:
        return points[0]
    if frac >= 1.0:
        return points[-1]
    for i in range(len(fracs) - 1):
        f0, f1 = fracs[i], fracs[i + 1]
        if frac <= f1 or i == len(fracs) - 2:
            span = f1 - f0
            local = 0.0 if span <= _EPS else (frac - f0) / span
            return _lerp(points[i], points[i + 1], max(0.0, min(1.0, local)))
    return points[-1]


def _merge_fractions(fracs_a: Sequence[float], fracs_b: Sequence[float], eps: float = 1e-4) -> list[float]:
    raw = sorted([0.0, 1.0, *fracs_a, *fracs_b])
    out: list[float] = [0.0]
    for f in raw:
        f = max(0.0, min(1.0, f))
        if f - out[-1] > eps and 1.0 - f > eps:
            out.append(f)
    out.append(1.0)
    return out


def _curve_max_distance(pts_a: Sequence[Point2D], pts_b: Sequence[Point2D], samples: int = 17) -> float:
    if not pts_a or not pts_b:
        return 0.0
    best = 0.0
    for i in range(samples):
        f = i / max(1, samples - 1)
        d = _dist(_sample_polyline(pts_a, f), _sample_polyline(pts_b, f))
        if d > best:
            best = d
    return best


def _curve_mean_distance(pts_a: Sequence[Point2D], pts_b: Sequence[Point2D], samples: int = 17) -> float:
    if not pts_a or not pts_b:
        return 0.0
    total = 0.0
    for i in range(samples):
        f = i / max(1, samples - 1)
        total += _dist(_sample_polyline(pts_a, f), _sample_polyline(pts_b, f))
    return total / samples


def _propagate_endpoint_deltas(
    points: Sequence[Point2D],
    delta_start: tuple[float, float],
    delta_end: tuple[float, float],
    half_w: float,
    half_h: float,
) -> tuple[Point2D, ...]:
    """Smoothly distribute endpoint shifts along arc length so routes stay kink-free."""

    if (abs(delta_start[0]) <= _EPS and abs(delta_start[1]) <= _EPS
            and abs(delta_end[0]) <= _EPS and abs(delta_end[1]) <= _EPS):
        return tuple(clamp_symmetric(p, half_w, half_h) for p in points)
    fracs, _ = _arc_fractions(points)
    out: list[Point2D] = []
    for pt, f in zip(points, fracs):
        dx = (1.0 - f) * delta_start[0] + f * delta_end[0]
        dy = (1.0 - f) * delta_start[1] + f * delta_end[1]
        out.append(clamp_symmetric(Point2D(pt.x + dx, pt.y + dy), half_w, half_h))
    return tuple(out)


def _ensure_valid_polyline(
    points: Sequence[Point2D],
    start_pos: Point2D | None,
    end_pos: Point2D | None,
) -> tuple[Point2D, ...]:
    """Guarantee >= 2 distinct adjacent points with exact endpoint alignment."""

    pts = list(points)
    if start_pos is not None and pts:
        pts[0] = start_pos
    if end_pos is not None and pts:
        pts[-1] = end_pos
    cleaned = list(_dedupe_polyline(pts, eps=1e-4))
    if len(cleaned) < 2:
        p0 = start_pos if start_pos is not None else (pts[0] if pts else Point2D(0.0, 0.0))
        p1 = end_pos if end_pos is not None else (pts[-1] if pts else Point2D(1.0, 0.0))
        if _dist(p0, p1) <= 1e-4:
            p1 = Point2D(p0.x + 1.0, p0.y)
        cleaned = [p0, p1]
    return tuple(cleaned)


def _enforce_self_symmetric_polyline(
    points: Sequence[Point2D],
    mode: SymmetryMode,
    half_w: float,
    half_h: float,
    start_pos: Point2D | None = None,
    end_pos: Point2D | None = None,
) -> tuple[Point2D, ...]:
    """Average a polyline with its own reversed symmetric reflection."""

    n = len(points)
    out: list[Point2D] = []
    for i in range(n):
        a = points[i]
        b = transform_point(points[n - 1 - i], mode)
        out.append(clamp_symmetric(Point2D(0.5 * (a.x + b.x), 0.5 * (a.y + b.y)), half_w, half_h))
    if start_pos is not None:
        out[0] = start_pos
    if end_pos is not None:
        out[-1] = end_pos
    # Symmetric deduplication from both ends inward
    return _ensure_valid_polyline(out, start_pos, end_pos)


def _symmetrize_self_route_geometry(
    points: Sequence[Point2D],
    control_points: Sequence[Point2D] | None,
    mode: SymmetryMode,
    half_w: float,
    half_h: float,
    start_pos: Point2D | None,
    end_pos: Point2D | None,
) -> tuple[tuple[Point2D, ...], tuple[Point2D, ...] | None]:
    if control_points is not None and len(control_points) >= 2:
        sym_cp = _enforce_self_symmetric_polyline(control_points, mode, half_w, half_h, start_pos, end_pos)
        evaluated = evaluate_catmull_rom(sym_cp)
        sym_pts = _enforce_self_symmetric_polyline(evaluated, mode, half_w, half_h, start_pos, end_pos)
        return sym_pts, sym_cp

    fracs, _ = _arc_fractions(points)
    rev_fracs = [1.0 - f for f in reversed(fracs)]
    merged = _merge_fractions(fracs, rev_fracs)
    # Enforce exact mirror fractions around 0.5
    half_merged = sorted({0.0, *(min(f, 1.0 - f) for f in merged if f < 0.5 - 1e-5)})
    has_mid = any(abs(f - 0.5) <= 1e-4 for f in merged) or (len(points) % 2 == 1)
    sym_fracs = list(half_merged)
    if has_mid:
        sym_fracs.append(0.5)
    sym_fracs.extend(1.0 - f for f in reversed(half_merged))
    sampled = [_sample_polyline(points, f) for f in sym_fracs]
    sym_pts = _enforce_self_symmetric_polyline(sampled, mode, half_w, half_h, start_pos, end_pos)
    return sym_pts, None


def _symmetrize_paired_route_geometry(
    pts_a: Sequence[Point2D],
    cp_a: Sequence[Point2D] | None,
    pts_b_aligned: Sequence[Point2D],
    cp_b_aligned: Sequence[Point2D] | None,
    mode: SymmetryMode,
    half_w: float,
    half_h: float,
    start_a: Point2D | None,
    end_a: Point2D | None,
) -> tuple[tuple[Point2D, ...], tuple[Point2D, ...] | None, tuple[Point2D, ...], tuple[Point2D, ...] | None]:
    if cp_a is not None and cp_b_aligned is not None and len(cp_a) >= 2 and len(cp_b_aligned) >= 2:
        m = max(len(cp_a), len(cp_b_aligned))
        if len(cp_a) == len(cp_b_aligned):
            new_cp_a = [
                clamp_symmetric(
                    Point2D(0.5 * (pa.x + transform_point(pb, mode).x), 0.5 * (pa.y + transform_point(pb, mode).y)),
                    half_w,
                    half_h,
                )
                for pa, pb in zip(cp_a, cp_b_aligned)
            ]
        else:
            fracs = [i / max(1, m - 1) for i in range(m)]
            new_cp_a = [
                clamp_symmetric(
                    Point2D(
                        0.5 * (_sample_polyline(cp_a, f).x + transform_point(_sample_polyline(cp_b_aligned, f), mode).x),
                        0.5 * (_sample_polyline(cp_a, f).y + transform_point(_sample_polyline(cp_b_aligned, f), mode).y),
                    ),
                    half_w,
                    half_h,
                )
                for f in fracs
            ]
        valid_cp_a = _ensure_valid_polyline(new_cp_a, start_a, end_a)
        valid_cp_b = tuple(transform_point(p, mode) for p in valid_cp_a)
        eval_a = _ensure_valid_polyline(evaluate_catmull_rom(valid_cp_a), start_a, end_a)
        eval_b = tuple(transform_point(p, mode) for p in eval_a)
        return eval_a, valid_cp_a, eval_b, valid_cp_b

    fa, _ = _arc_fractions(pts_a)
    fb, _ = _arc_fractions(pts_b_aligned)
    merged = _merge_fractions(fa, fb)
    avg_a = [
        clamp_symmetric(
            Point2D(
                0.5 * (_sample_polyline(pts_a, f).x + transform_point(_sample_polyline(pts_b_aligned, f), mode).x),
                0.5 * (_sample_polyline(pts_a, f).y + transform_point(_sample_polyline(pts_b_aligned, f), mode).y),
            ),
            half_w,
            half_h,
        )
        for f in merged
    ]
    valid_a = _ensure_valid_polyline(avg_a, start_a, end_a)
    valid_b = tuple(transform_point(p, mode) for p in valid_a)
    return valid_a, None, valid_b, None


# ------------------------------------------------------------------ mode detection


def _base_mode_valid(state: ProjectState, mode: SymmetryMode) -> bool:
    if state.be_base is None or state.nf_base is None:
        return True
    p_be = Point2D(state.be_base.x, state.be_base.y)
    p_nf = Point2D(state.nf_base.x, state.nf_base.y)
    t_nf = transform_point(p_nf, mode)
    avg_be = Point2D(0.5 * (p_be.x + t_nf.x), 0.5 * (p_be.y + t_nf.y))
    avg_nf = transform_point(avg_be, mode)
    return _dist(avg_be, avg_nf) >= _MIN_BASE_SEPARATION_HU


def resolve_symmetry_mode(state: ProjectState, requested: SymmetryMode = SymmetryMode.OFF) -> SymmetryMode:
    """Resolve ``SymmetryMode.OFF`` (Auto) to the best active mode for ``state``."""

    if requested is not SymmetryMode.OFF:
        return requested

    style = state.terrain_settings.style
    base_points = tuple(Point2D(b.x, b.y) for b in (state.be_base, state.nf_base) if b is not None)
    if style is TerrainStyle.COAST:
        _, sym_name = coastal_axis_info(base_points, state.map_width_hu, state.map_height_hu)
        return SymmetryMode.MIRROR_X if sym_name == "mirror_x" else SymmetryMode.MIRROR_Y

    if style in LAYOUT_SHAPED_STYLES:
        return SymmetryMode.POINT_180

    # Non-shaped styles (FLAT / HILLS / CUSTOM_HEIGHTMAP): pick best geometric fit on bases/nodes
    candidates = (SymmetryMode.POINT_180, SymmetryMode.MIRROR_X, SymmetryMode.MIRROR_Y)
    valid_candidates = [m for m in candidates if _base_mode_valid(state, m)]
    if not valid_candidates:
        return SymmetryMode.POINT_180

    def mode_cost(mode: SymmetryMode) -> tuple[float, int]:
        err = 0.0
        if state.be_base is not None and state.nf_base is not None:
            p_be = Point2D(state.be_base.x, state.be_base.y)
            p_nf = Point2D(state.nf_base.x, state.nf_base.y)
            err += _dist(p_be, transform_point(p_nf, mode))
        for res in state.resources:
            pt = Point2D(res.x, res.y)
            tp = transform_point(pt, mode)
            nearest = min(_dist(Point2D(other.x, other.y), tp) for other in state.resources)
            err += 0.25 * nearest
        return (round(err, 3), candidates.index(mode))

    return min(valid_candidates, key=mode_cost)


# ------------------------------------------------------------------ live route helpers


def _sample_polyline_points(points: Sequence[Point2D], count: int = 5) -> tuple[Point2D, ...]:
    if len(points) <= 1:
        return tuple(points)
    lengths = [math.hypot(b.x - a.x, b.y - a.y) for a, b in zip(points, points[1:])]
    total = sum(lengths)
    if total <= 1e-6:
        return (points[0], points[-1])
    samples: list[Point2D] = []
    for i in range(max(2, count)):
        target = total * (i / max(count - 1, 1))
        acc = 0.0
        for (a, b), seg_len in zip(zip(points, points[1:]), lengths):
            if acc + seg_len >= target - 1e-6 or seg_len <= 1e-6:
                t = 0.0 if seg_len <= 1e-6 else max(0.0, min(1.0, (target - acc) / seg_len))
                samples.append(Point2D(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t))
                break
            acc += seg_len
        else:
            samples.append(points[-1])
    return tuple(samples)


def is_self_symmetric_polyline(
    points: Sequence[Point2D],
    mode: SymmetryMode,
    *,
    tolerance_hu: float = 128.0,
) -> bool:
    """Return True when ``T(points)`` coincides with ``points`` (forward or reversed)."""

    if mode is SymmetryMode.OFF or len(points) < 2:
        return False
    sampled = _sample_polyline_points(points, count=5)
    mirrored = tuple(symmetric_point(p, mode) or p for p in sampled)
    fwd = max(_dist(a, b) for a, b in zip(sampled, mirrored))
    rev = max(_dist(a, b) for a, b in zip(sampled, reversed(mirrored)))
    return min(fwd, rev) <= float(tolerance_hu)


def find_symmetric_route(
    state: ProjectState,
    route_id: str,
    mode: SymmetryMode,
    *,
    tolerance_hu: float = 384.0,
) -> Route | None:
    """Return the distinct symmetric partner of ``route_id`` under ``mode``, or ``None``."""

    if mode is SymmetryMode.OFF:
        return None
    target = next((r for r in state.routes if r.route_id == route_id), None)
    if target is None or len(target.points) < 2:
        return None
    if is_self_symmetric_polyline(target.points, mode, tolerance_hu=min(128.0, float(tolerance_hu))):
        return None
    target_samples = _sample_polyline_points(target.points, count=5)
    mirrored_samples = tuple(symmetric_point(p, mode) or p for p in target_samples)
    best_route: Route | None = None
    best_err = float(tolerance_hu)
    for other in state.routes:
        if other.route_id == route_id or len(other.points) < 2:
            continue
        other_samples = _sample_polyline_points(other.points, count=5)
        fwd = max(_dist(a, b) for a, b in zip(mirrored_samples, other_samples))
        rev = max(_dist(a, b) for a, b in zip(mirrored_samples, reversed(other_samples)))
        err = min(fwd, rev)
        if err <= best_err:
            best_err = err
            best_route = other
    return best_route


def find_symmetric_routes(
    state: ProjectState,
    route_id: str,
    mode: SymmetryMode,
    *,
    tolerance_hu: float = 384.0,
) -> tuple[Route, ...]:
    """Return all distinct symmetric partner routes of ``route_id`` under ``mode`` (supports ``QUAD_XY``)."""

    if mode is SymmetryMode.OFF:
        return ()
    sub_modes = (
        (SymmetryMode.MIRROR_X, SymmetryMode.MIRROR_Y, SymmetryMode.POINT_180)
        if mode is SymmetryMode.QUAD_XY
        else (mode,)
    )
    found: list[Route] = []
    seen = {route_id}
    for sub_mode in sub_modes:
        partner = find_symmetric_route(state, route_id, sub_mode, tolerance_hu=tolerance_hu)
        if partner is not None and partner.route_id not in seen:
            seen.add(partner.route_id)
            found.append(partner)
    return tuple(found)


def _closest_point_on_route(route: Route, point: Point2D) -> tuple[float, Point2D]:
    best_dist = math.inf
    best_pt = route.points[0]
    for a, b in zip(route.points, route.points[1:]):
        dx = b.x - a.x
        dy = b.y - a.y
        lsq = dx * dx + dy * dy
        if lsq <= 1e-9:
            proj = a
        else:
            t = max(0.0, min(1.0, ((point.x - a.x) * dx + (point.y - a.y) * dy) / lsq))
            proj = Point2D(a.x + t * dx, a.y + t * dy)
        d = _dist(point, proj)
        if d < best_dist:
            best_dist = d
            best_pt = proj
    return best_dist, best_pt


def mirror_route_connection(
    state: ProjectState,
    connection: object,
    point: Point2D,
    mode: SymmetryMode,
    *,
    snap_tolerance_hu: float = 384.0,
) -> tuple[object, Point2D] | None:
    """Resolve the mirrored ``(RouteEndpoint | RouteAttachment | None, Point2D)`` in ``state``."""

    m_pt = symmetric_point(point, mode)
    if m_pt is None:
        return None
    if connection is None:
        clamped = clamp_symmetric(m_pt, state.map_width_hu / 2.0, state.map_height_hu / 2.0)
        return None, clamped
    tol = float(snap_tolerance_hu)
    if isinstance(connection, RouteEndpoint):
        if connection.kind is EndpointKind.BASE:
            bases = [b for b in (state.be_base, state.nf_base) if b is not None]
            best_base = min(bases, key=lambda b: _dist(Point2D(b.x, b.y), m_pt), default=None)
            if best_base is not None and _dist(Point2D(best_base.x, best_base.y), m_pt) <= max(tol, 1024.0):
                return RouteEndpoint.base(best_base.faction), Point2D(best_base.x, best_base.y)
            return None
        if connection.kind is EndpointKind.RESOURCE:
            best_res = min(state.resources, key=lambda r: _dist(Point2D(r.x, r.y), m_pt), default=None)
            if best_res is not None and _dist(Point2D(best_res.x, best_res.y), m_pt) <= tol:
                return RouteEndpoint.resource(best_res.resource_id), Point2D(best_res.x, best_res.y)
            return None
        if connection.kind is EndpointKind.JUNCTION:
            best_junc = min(state.junctions, key=lambda j: _dist(Point2D(j.x, j.y), m_pt), default=None)
            if best_junc is not None and _dist(Point2D(best_junc.x, best_junc.y), m_pt) <= tol:
                return RouteEndpoint.junction(best_junc.junction_id), Point2D(best_junc.x, best_junc.y)
            # Fall through to route attachment lookup if no mirrored junction exists yet.

    # RouteAttachment (or unsplit mirrored junction): reuse nearby junction first, else attach to nearest route.
    best_junc = min(state.junctions, key=lambda j: _dist(Point2D(j.x, j.y), m_pt), default=None)
    if best_junc is not None and _dist(Point2D(best_junc.x, best_junc.y), m_pt) <= 128.0:
        return RouteEndpoint.junction(best_junc.junction_id), Point2D(best_junc.x, best_junc.y)

    from ..commands import RouteAttachment

    best_route: Route | None = None
    best_proj: Point2D | None = None
    best_d = tol
    for route in state.routes:
        d, proj = _closest_point_on_route(route, m_pt)
        if d <= best_d:
            best_d = d
            best_route = route
            best_proj = proj
    if best_route is not None and best_proj is not None:
        # If projected point lands right on an endpoint of best_route, reuse that endpoint cleanly.
        if best_route.start_endpoint is not None and _dist(best_proj, best_route.points[0]) <= 64.0:
            return best_route.start_endpoint, best_route.points[0]
        if best_route.end_endpoint is not None and _dist(best_proj, best_route.points[-1]) <= 64.0:
            return best_route.end_endpoint, best_route.points[-1]
        return RouteAttachment(best_route.route_id, best_proj), best_proj
    return None
