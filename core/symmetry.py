"""Pure, deterministic, structure-preserving symmetry measurement & repair (D-165).

Pure Python + NumPy, zero Qt/UI/Source imports (AGENTS §4, §5.4).

Unlike naive half-map mirroring (which deletes edits on the opposite half, splits
center-crossing routes, and duplicates axis nodes), :func:`fix_symmetry` defaults to
``BALANCE_BOTH``:

1. Matches symmetric pairs of bases, resources, junctions, routes, build plots,
   manual props, sculpt strokes, and walkability overrides using topology-aware
   minimum-cost involution matching and gently pulls each pair onto its exact
   symmetric midpoint ``a' = 0.5 * (a + T(b))``, ``b' = T(a')``.
2. Detects center/axis elements (within ``axis_tolerance_hu`` of the fixed set of
   ``T``) and snaps them individually onto the fixed set instead of duplicating them.
3. Keeps genuinely one-sided features intact and adds their exact symmetric
   counterpart ``T(u)`` (including connected routes & mirrored endpoints).
4. Preserves route graph connectivity, editable spline ``control_points`` (centripetal
   Catmull-Rom), and smooth kink-free endpoint adjustment.

Optional explicit ``MIRROR_BE_TO_NF`` and ``MIRROR_NF_TO_BE`` strategies are also
provided while still preserving axis nodes and cross-axis main routes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import Enum
import math

from .layout import (
    Base,
    BuildPlot,
    EndpointKind,
    Faction,
    Junction,
    ManualProp,
    Point2D,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
)
from .project_state import ProjectState, generation_inputs
from .terrain.primitives import coastal_axis_info
from .terrain_settings import LAYOUT_SHAPED_STYLES, SculptKind, SculptStroke, TerrainStyle
from .validation import ensure_valid

_EPS = 1e-7
_SYMMETRY_TOL_HU = 1e-3
_CATMULL_ROM_ALPHA = 0.5
_COLLINEAR_TOLERANCE_HU = 1.0

_MIN_BASE_SEPARATION_HU = 1024.0
_MIN_RESOURCE_SEPARATION_HU = 384.0
_MIN_JUNCTION_SEPARATION_HU = 128.0
_MIN_PLOT_SEPARATION_HU = 384.0
_MIN_PROP_SEPARATION_HU = 64.0
_MIN_OVERRIDE_SEPARATION_HU = 128.0


class SymmetryMode(str, Enum):
    """Symmetry transformation around world origin ``(0, 0)``."""

    OFF = "OFF"
    POINT_180 = "POINT_180"
    MIRROR_X = "MIRROR_X"
    MIRROR_Y = "MIRROR_Y"
    QUAD_XY = "QUAD_XY"  # 4-way dihedral symmetry (Mirror X + Mirror Y + 180°)


class SymmetryStrategy(str, Enum):
    """How asymmetric elements are resolved during :func:`fix_symmetry`."""

    BALANCE_BOTH = "BALANCE_BOTH"
    MIRROR_BE_TO_NF = "MIRROR_BE_TO_NF"
    MIRROR_NF_TO_BE = "MIRROR_NF_TO_BE"


@dataclass(frozen=True)
class SymmetryFixOptions:
    """Explicit parameters for :func:`fix_symmetry`."""

    mode: SymmetryMode = SymmetryMode.OFF
    strategy: SymmetryStrategy = SymmetryStrategy.BALANCE_BOTH
    include_manual_props: bool = True
    include_sculpt_strokes: bool = True
    include_walkability_overrides: bool = True
    snap_axis_tolerance_hu: float | None = None
    pair_tolerance_hu: float | None = None


@dataclass(frozen=True)
class SymmetryMeasurement:
    """Objective symmetry measurements without any combined quality score (AGENTS §5.7)."""

    mode: SymmetryMode
    base_error_hu: float | None
    unmatched_bases: int
    max_resource_error_hu: float
    max_junction_error_hu: float
    max_route_error_hu: float
    max_route_width_error_hu: float
    max_plot_error_hu: float
    max_prop_error_hu: float
    max_prop_yaw_error_deg: float
    max_sculpt_error_hu: float
    max_walkability_override_error_hu: float
    unmatched_resources: int
    unmatched_junctions: int
    unmatched_routes: int
    unmatched_plots: int
    unmatched_props: int
    unmatched_sculpts: int
    unmatched_walkability_overrides: int

    @property
    def max_position_error_hu(self) -> float:
        values = [
            self.max_resource_error_hu,
            self.max_junction_error_hu,
            self.max_route_error_hu,
            self.max_plot_error_hu,
            self.max_prop_error_hu,
            self.max_sculpt_error_hu,
            self.max_walkability_override_error_hu,
        ]
        if self.base_error_hu is not None:
            values.append(self.base_error_hu)
        return max(values) if values else 0.0

    @property
    def total_unmatched(self) -> int:
        return (
            self.unmatched_bases
            + self.unmatched_resources
            + self.unmatched_junctions
            + self.unmatched_routes
            + self.unmatched_plots
            + self.unmatched_props
            + self.unmatched_sculpts
            + self.unmatched_walkability_overrides
        )

    @property
    def is_symmetric(self) -> bool:
        return (
            self.max_position_error_hu <= _SYMMETRY_TOL_HU
            and self.max_route_width_error_hu <= _SYMMETRY_TOL_HU
            and self.max_prop_yaw_error_deg <= _SYMMETRY_TOL_HU
            and self.total_unmatched == 0
        )


@dataclass(frozen=True)
class SymmetryFixReport:
    """Structured summary of exact changes applied by :func:`fix_symmetry`."""

    mode: SymmetryMode
    strategy: SymmetryStrategy
    bases_adjusted: int = 0
    bases_added: int = 0
    resources_balanced: int = 0
    resources_snapped_axis: int = 0
    resources_mirrored: int = 0
    junctions_balanced: int = 0
    junctions_snapped_axis: int = 0
    junctions_mirrored: int = 0
    routes_balanced: int = 0
    routes_self_symmetrized: int = 0
    routes_mirrored: int = 0
    plots_balanced: int = 0
    plots_snapped_axis: int = 0
    plots_mirrored: int = 0
    props_balanced: int = 0
    props_snapped_axis: int = 0
    props_mirrored: int = 0
    sculpts_balanced: int = 0
    sculpts_self_symmetrized: int = 0
    sculpts_mirrored: int = 0
    walkability_overrides_fixed: int = 0
    max_shift_hu: float = 0.0
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class SymmetryFixResult:
    """Complete deterministic outcome of one symmetry repair operation."""

    state: ProjectState
    report: SymmetryFixReport
    before: SymmetryMeasurement
    after: SymmetryMeasurement
    changed: bool
    terrain_invalidated: bool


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


# ------------------------------------------------------------------ involution matching


@dataclass(frozen=True)
class _NodeMatchResult:
    pairs: tuple[tuple[int, int], ...]
    axis_indices: tuple[int, ...]
    unmatched_indices: tuple[int, ...]


def _match_points_involution(
    ids: Sequence[str],
    points: Sequence[Point2D],
    mode: SymmetryMode,
    *,
    axis_tol: float,
    pair_tol: float,
    min_pair_sep: float,
    allow_axis: bool = True,
    topo_penalty_fn: Callable[[int, int], float] | None = None,
) -> _NodeMatchResult:
    """Deterministic min-cost maximum involution matching + axis classification."""

    n = len(points)
    if n == 0:
        return _NodeMatchResult((), (), ())

    axis_dists = [axis_distance(p, mode) for p in points]
    axis_candidates = {i for i in range(n) if allow_axis and axis_dists[i] <= axis_tol}

    edge_cost: dict[tuple[int, int], float] = {}
    candidates: list[tuple[float, str, str, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            raw = _dist(points[i], transform_point(points[j], mode))
            if raw > pair_tol:
                continue
            # Never drag a center/axis node out to pair with a distant flank node.
            if (i in axis_candidates) != (j in axis_candidates):
                if max(axis_dists[i], axis_dists[j]) > 2.0 * axis_tol:
                    continue
            # If both sit near the axis, only pair if pairing beats snapping both onto the axis.
            if i in axis_candidates and j in axis_candidates:
                if raw > axis_dists[i] + axis_dists[j] + 1e-6:
                    continue
            # Collapse guard: averaged pair must keep >= min_pair_sep apart.
            ti = transform_point(points[j], mode)
            avg_i = Point2D(0.5 * (points[i].x + ti.x), 0.5 * (points[i].y + ti.y))
            avg_j = transform_point(avg_i, mode)
            if _dist(avg_i, avg_j) < min_pair_sep:
                continue
            penalty = topo_penalty_fn(i, j) if topo_penalty_fn is not None else 0.0
            cost = raw + penalty
            edge_cost[(i, j)] = cost
            edge_cost[(j, i)] = cost
            candidates.append((cost, ids[i], ids[j], i, j))

    # 1) Deterministic greedy start
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    partner: list[int] = [-1] * n
    for _cost, _id_i, _id_j, i, j in candidates:
        if partner[i] == -1 and partner[j] == -1:
            partner[i] = j
            partner[j] = i

    # 2) Deterministic augmenting-path + 1-swap + 2-opt refinement
    max_iters = max(4, 2 * n)
    for _ in range(max_iters):
        improved = False
        unmatched = [i for i in range(n) if partner[i] == -1]
        matched_pairs = [(i, partner[i]) for i in range(n) if i < partner[i]]

        # 2a) Augmenting path u - a == b - v (increases cardinality by +1)
        best_aug: tuple[float, int, int, int, int] | None = None
        for idx_u, u in enumerate(unmatched):
            for v in unmatched[idx_u + 1 :]:
                for a, b in matched_pairs:
                    for x, y in ((a, b), (b, a)):
                        if (u, x) in edge_cost and (y, v) in edge_cost:
                            delta = edge_cost[(u, x)] + edge_cost[(y, v)] - edge_cost[(a, b)]
                            cand = (delta, u, x, y, v)
                            if best_aug is None or cand < best_aug:
                                best_aug = cand
        if best_aug is not None:
            _, u, x, y, v = best_aug
            partner[u] = x
            partner[x] = u
            partner[y] = v
            partner[v] = y
            improved = True
            continue

        # 2b) 1-swap: unmatched u replaces partner of a if strictly cheaper
        best_one: tuple[float, int, int, int] | None = None
        for u in unmatched:
            for a, b in matched_pairs:
                cur = edge_cost[(a, b)]
                if (u, a) in edge_cost and edge_cost[(u, a)] < cur - 1e-6:
                    gain = edge_cost[(u, a)] - cur
                    cand = (gain, u, a, b)
                    if best_one is None or cand < best_one:
                        best_one = cand
                if (u, b) in edge_cost and edge_cost[(u, b)] < cur - 1e-6:
                    gain = edge_cost[(u, b)] - cur
                    cand = (gain, u, b, a)
                    if best_one is None or cand < best_one:
                        best_one = cand
        if best_one is not None:
            _, u, keep, drop = best_one
            partner[drop] = -1
            partner[u] = keep
            partner[keep] = u
            improved = True
            continue

        # 2c) 2-opt swap between two matched pairs (a, b) and (c, d)
        best_two: tuple[float, int, int, int, int] | None = None
        for p_idx, (a, b) in enumerate(matched_pairs):
            for c, d in matched_pairs[p_idx + 1 :]:
                cur = edge_cost[(a, b)] + edge_cost[(c, d)]
                for x1, y1, x2, y2 in ((a, c, b, d), (a, d, b, c)):
                    if (x1, y1) in edge_cost and (x2, y2) in edge_cost:
                        new_cost = edge_cost[(x1, y1)] + edge_cost[(x2, y2)]
                        if new_cost < cur - 1e-6:
                            cand = (new_cost - cur, x1, y1, x2, y2)
                            if best_two is None or cand < best_two:
                                best_two = cand
        if best_two is not None:
            _, x1, y1, x2, y2 = best_two
            partner[x1] = y1
            partner[y1] = x1
            partner[x2] = y2
            partner[y2] = x2
            improved = True

        if not improved:
            break

    pairs = tuple(sorted((i, partner[i]) for i in range(n) if i < partner[i]))
    placed_positions: list[Point2D] = []
    for i, j in pairs:
        tj = transform_point(points[j], mode)
        avg_i = Point2D(0.5 * (points[i].x + tj.x), 0.5 * (points[i].y + tj.y))
        placed_positions.append(avg_i)
        placed_positions.append(transform_point(avg_i, mode))

    # Classify remaining unmatched nodes into axis-snapped vs unmatched (mirror-clone)
    remaining = sorted(
        (i for i in range(n) if partner[i] == -1),
        key=lambda i: (axis_dists[i], ids[i]),
    )
    axis_indices: list[int] = []
    unmatched_indices: list[int] = []
    for i in remaining:
        if i in axis_candidates:
            proj = project_to_axis(points[i], mode)
            if all(_dist(proj, p) >= min_pair_sep for p in placed_positions):
                axis_indices.append(i)
                placed_positions.append(proj)
                continue
        unmatched_indices.append(i)

    return _NodeMatchResult(
        pairs=pairs,
        axis_indices=tuple(sorted(axis_indices)),
        unmatched_indices=tuple(sorted(unmatched_indices)),
    )


def _match_bipartite_min_cost(
    left_ids: Sequence[str],
    left_pts: Sequence[Point2D],
    right_ids: Sequence[str],
    right_pts: Sequence[Point2D],
    mode: SymmetryMode,
    *,
    pair_tol: float,
) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...], tuple[int, ...]]:
    """Deterministic min-cost bipartite matching between two disjoint sets (e.g., BE vs NF plots)."""

    nl, nr = len(left_pts), len(right_pts)
    edge_cost: dict[tuple[int, int], float] = {}
    cands: list[tuple[float, str, str, int, int]] = []
    for i in range(nl):
        for j in range(nr):
            d = _dist(left_pts[i], transform_point(right_pts[j], mode))
            if d <= pair_tol:
                edge_cost[(i, j)] = d
                cands.append((d, left_ids[i], right_ids[j], i, j))
    cands.sort(key=lambda item: (item[0], item[1], item[2]))
    match_l = [-1] * nl
    match_r = [-1] * nr
    for _d, _li, _rj, i, j in cands:
        if match_l[i] == -1 and match_r[j] == -1:
            match_l[i] = j
            match_r[j] = i

    # 2-opt refinement for bipartite pairs
    for _ in range(max(4, nl + nr)):
        improved = False
        pairs = [(i, match_l[i]) for i in range(nl) if match_l[i] != -1]
        for idx, (i1, j1) in enumerate(pairs):
            for i2, j2 in pairs[idx + 1 :]:
                if (i1, j2) in edge_cost and (i2, j1) in edge_cost:
                    if edge_cost[(i1, j2)] + edge_cost[(i2, j1)] < edge_cost[(i1, j1)] + edge_cost[(i2, j2)] - 1e-6:
                        match_l[i1], match_l[i2] = j2, j1
                        match_r[j2], match_r[j1] = i1, i2
                        improved = True
                        break
            if improved:
                break
        if not improved:
            break

    matched = tuple((i, match_l[i]) for i in range(nl) if match_l[i] != -1)
    unmatched_l = tuple(i for i in range(nl) if match_l[i] == -1)
    unmatched_r = tuple(j for j in range(nr) if match_r[j] == -1)
    return matched, unmatched_l, unmatched_r


# ------------------------------------------------------------------ topology helpers


def _node_topology_signature(state: ProjectState) -> tuple[dict[tuple[EndpointKind, str], int], dict[tuple[EndpointKind, str], set[Faction]]]:
    """Degree and direct base-adjacency per layout node for topology-aware matching."""

    degree: dict[tuple[EndpointKind, str], int] = {}
    base_adj: dict[tuple[EndpointKind, str], set[Faction]] = {}
    for route in state.routes:
        if route.start_endpoint is None or route.end_endpoint is None:
            continue
        s = (route.start_endpoint.kind, route.start_endpoint.node_id)
        e = (route.end_endpoint.kind, route.end_endpoint.node_id)
        degree[s] = degree.get(s, 0) + 1
        degree[e] = degree.get(e, 0) + 1
        if route.start_endpoint.kind is EndpointKind.BASE:
            base_adj.setdefault(e, set()).add(Faction(route.start_endpoint.node_id))
        if route.end_endpoint.kind is EndpointKind.BASE:
            base_adj.setdefault(s, set()).add(Faction(route.end_endpoint.node_id))
    return degree, base_adj


def _make_topo_penalty(
    kind: EndpointKind,
    ids: Sequence[str],
    degree: dict[tuple[EndpointKind, str], int],
    base_adj: dict[tuple[EndpointKind, str], set[Faction]],
) -> Callable[[int, int], float]:
    def penalty(i: int, j: int) -> float:
        key_i = (kind, ids[i])
        key_j = (kind, ids[j])
        deg_diff = abs(degree.get(key_i, 0) - degree.get(key_j, 0))
        adj_i = base_adj.get(key_i, set())
        adj_j = base_adj.get(key_j, set())
        expected_j = {_mirror_faction(f) for f in adj_i}
        base_mismatch = 0.0 if adj_j == expected_j else 450.0
        return 180.0 * deg_diff + base_mismatch

    return penalty


# ------------------------------------------------------------------ half-plane helpers (for MIRROR_BE/NF)


def _side_sign(
    point: Point2D,
    mode: SymmetryMode,
    source_base: Base | None,
    target_base: Base | None,
    source_faction: Faction,
    axis_tol: float,
) -> int:
    """Return ``0`` on axis, ``+1`` on source side, ``-1`` on target side."""

    if axis_distance(point, mode) <= axis_tol:
        return 0
    if mode is SymmetryMode.MIRROR_X:
        if source_base is not None and abs(source_base.x) > _EPS:
            src_sign = 1.0 if source_base.x > 0.0 else -1.0
        elif target_base is not None and abs(target_base.x) > _EPS:
            src_sign = -1.0 if target_base.x > 0.0 else 1.0
        else:
            src_sign = -1.0 if source_faction is Faction.BE else 1.0
        return 1 if point.x * src_sign > 0.0 else -1
    if mode is SymmetryMode.MIRROR_Y:
        if source_base is not None and abs(source_base.y) > _EPS:
            src_sign = 1.0 if source_base.y > 0.0 else -1.0
        elif target_base is not None and abs(target_base.y) > _EPS:
            src_sign = -1.0 if target_base.y > 0.0 else 1.0
        else:
            src_sign = -1.0 if source_faction is Faction.BE else 1.0
        return 1 if point.y * src_sign > 0.0 else -1
    # POINT_180: half-plane perpendicular to source_base - target_base
    if source_base is not None and target_base is not None:
        vx = source_base.x - target_base.x
        vy = source_base.y - target_base.y
    elif source_base is not None:
        vx, vy = source_base.x, source_base.y
    elif target_base is not None:
        vx, vy = -target_base.x, -target_base.y
    else:
        vx, vy = (-1.0, 0.0) if source_faction is Faction.BE else (1.0, 0.0)
    if math.hypot(vx, vy) <= _EPS:
        vx, vy = (-1.0, 0.0) if source_faction is Faction.BE else (1.0, 0.0)
    dot = point.x * vx + point.y * vy
    if abs(dot) <= _EPS:
        cross = point.x * vy - point.y * vx
        return 1 if cross >= 0.0 else -1
    return 1 if dot > 0.0 else -1


def _source_half_polyline(
    points: Sequence[Point2D],
    mode: SymmetryMode,
    source_base: Base | None,
    target_base: Base | None,
    source_faction: Faction,
    axis_tol: float,
) -> list[Point2D]:
    """Extract the source-side prefix of a cross-axis polyline up to its axis crossing."""

    # Compute signed scalar along separating normal for clean crossing interpolation
    def signed_val(pt: Point2D) -> float:
        if mode is SymmetryMode.MIRROR_X:
            src_sign = (1.0 if source_base.x > 0 else -1.0) if (source_base and abs(source_base.x) > _EPS) else (-1.0 if source_faction is Faction.BE else 1.0)
            return pt.x * src_sign
        if mode is SymmetryMode.MIRROR_Y:
            src_sign = (1.0 if source_base.y > 0 else -1.0) if (source_base and abs(source_base.y) > _EPS) else (-1.0 if source_faction is Faction.BE else 1.0)
            return pt.y * src_sign
        if source_base is not None and target_base is not None:
            vx, vy = source_base.x - target_base.x, source_base.y - target_base.y
        elif source_base is not None:
            vx, vy = source_base.x, source_base.y
        else:
            vx, vy = (-1.0, 0.0) if source_faction is Faction.BE else (1.0, 0.0)
        return pt.x * vx + pt.y * vy

    prefix: list[Point2D] = [points[0]]
    prev_val = signed_val(points[0])
    for pt in points[1:]:
        val = signed_val(pt)
        if val <= 0.0:
            denom = prev_val - val
            t = 0.5 if abs(denom) <= _EPS else max(0.0, min(1.0, prev_val / denom))
            cross = _lerp(prefix[-1], pt, t)
            prefix.append(project_to_axis(cross, mode))
            return prefix
        prefix.append(pt)
        prev_val = val
    # Never crossed: append midpoint projected onto axis
    prefix.append(project_to_axis(_sample_polyline(points, 0.5), mode))
    return prefix


# ------------------------------------------------------------------ route helpers


def _route_is_axis_hugging(points: Sequence[Point2D], mode: SymmetryMode, axis_tol: float) -> bool:
    return all(axis_distance(p, mode) <= axis_tol for p in points)


def _match_route_group(
    routes: Sequence[Route],
    mode: SymmetryMode,
    *,
    pair_tol: float,
    axis_tol: float,
    node_partner: dict[tuple[EndpointKind, str], tuple[EndpointKind, str]],
) -> tuple[
    list[tuple[Route, Route, bool]],  # paired (r_a, r_b, reverse_b)
    list[tuple[Route, str]],          # self-symmetric (route, "bridge" | "axis")
    list[Route],                      # unmatched
]:
    """Classify routes into paired, self-symmetric (bridge or axis), and unmatched."""

    paired: list[tuple[Route, Route, bool]] = []
    self_sym: list[tuple[Route, str]] = []
    unmatched: list[Route] = []

    used: set[str] = set()
    ordered = sorted(routes, key=lambda r: r.route_id)

    # Group connected routes by canonical unordered endpoint-pair bucket
    by_endpoints: dict[tuple[tuple[EndpointKind, str], tuple[EndpointKind, str]], list[Route]] = {}
    unconnected: list[Route] = []
    for r in ordered:
        if r.start_endpoint is None or r.end_endpoint is None:
            unconnected.append(r)
            continue
        s = (r.start_endpoint.kind, r.start_endpoint.node_id)
        e = (r.end_endpoint.kind, r.end_endpoint.node_id)
        key = (s, e) if s <= e else (e, s)
        by_endpoints.setdefault(key, []).append(r)

    # 1) Connected routes
    for key in sorted(by_endpoints.keys()):
        group = [r for r in by_endpoints[key] if r.route_id not in used]
        if not group:
            continue
        s, e = key
        ps = node_partner.get(s)
        pe = node_partner.get(e)
        if ps is None or pe is None:
            for r in group:
                used.add(r.route_id)
                unmatched.append(r)
            continue

        target_key = (ps, pe) if ps <= pe else (pe, ps)
        if target_key == key:
            # Routes whose endpoints map onto the SAME unordered pair (either bridge ps==e, pe==s OR both on axis ps==s, pe==e)
            both_axis = (ps == s and pe == e)
            # First pull out axis-hugging roads when both endpoints lie on axis
            remaining_in_group: list[Route] = []
            for r in group:
                if both_axis and _route_is_axis_hugging(r.points, mode, axis_tol):
                    used.add(r.route_id)
                    self_sym.append((r, "axis"))
                else:
                    remaining_in_group.append(r)

            if len(remaining_in_group) == 1 and not both_axis:
                r = remaining_in_group[0]
                used.add(r.route_id)
                # Check whether this single bridge route is symmetric with itself or a one-sided bow
                t_rev = tuple(transform_point(p, mode) for p in reversed(r.points))
                if _curve_mean_distance(r.points, t_rev) <= pair_tol:
                    self_sym.append((r, "bridge"))
                else:
                    # Still a single bridge between symmetric nodes — if it bends off-center,
                    # check if user wanted a symmetric S-curve vs bow: for a single route connecting
                    # BE <-> NF directly, self-symmetrizing preserves 1 central road without doubling!
                    self_sym.append((r, "bridge"))
            elif remaining_in_group:
                # Multiple parallel routes between (s, e) — e.g. north & south bows! Pair opposing bows first!
                cand_edges: list[tuple[float, str, str, Route, Route, bool]] = []
                for idx_a, ra in enumerate(remaining_in_group):
                    sa = (ra.start_endpoint.kind, ra.start_endpoint.node_id)
                    for rb in remaining_in_group[idx_a + 1 :]:
                        sb = (rb.start_endpoint.kind, rb.start_endpoint.node_id)
                        # Does rb start at partner[sa] (same dir) or at partner[ea] (reversed)?
                        same_dir = (sb == node_partner.get(sa))
                        tb = tuple(transform_point(p, mode) for p in (rb.points if same_dir else reversed(rb.points)))
                        d = _curve_mean_distance(ra.points, tb)
                        if d <= pair_tol:
                            cand_edges.append((d, ra.route_id, rb.route_id, ra, rb, not same_dir))
                cand_edges.sort(key=lambda item: (item[0], item[1], item[2]))
                for _d, _ia, _ib, ra, rb, rev_b in cand_edges:
                    if ra.route_id not in used and rb.route_id not in used:
                        used.add(ra.route_id)
                        used.add(rb.route_id)
                        paired.append((ra, rb, rev_b))
                for r in remaining_in_group:
                    if r.route_id in used:
                        continue
                    used.add(r.route_id)
                    if not both_axis:
                        t_rev = tuple(transform_point(p, mode) for p in reversed(r.points))
                        if _curve_mean_distance(r.points, t_rev) <= pair_tol:
                            self_sym.append((r, "bridge"))
                        else:
                            unmatched.append(r)
                    else:
                        unmatched.append(r)
        else:
            # Distinct endpoint buckets: pair routes from key against target_key
            other_group = [r for r in by_endpoints.get(target_key, []) if r.route_id not in used]
            cand_edges_b: list[tuple[float, str, str, Route, Route, bool]] = []
            for ra in group:
                sa = (ra.start_endpoint.kind, ra.start_endpoint.node_id)
                for rb in other_group:
                    sb = (rb.start_endpoint.kind, rb.start_endpoint.node_id)
                    same_dir = (sb == node_partner.get(sa))
                    tb = tuple(transform_point(p, mode) for p in (rb.points if same_dir else reversed(rb.points)))
                    d = _curve_mean_distance(ra.points, tb)
                    cand_edges_b.append((d, ra.route_id, rb.route_id, ra, rb, not same_dir))
            cand_edges_b.sort(key=lambda item: (item[0], item[1], item[2]))
            for d, _ia, _ib, ra, rb, rev_b in cand_edges_b:
                if ra.route_id not in used and rb.route_id not in used:
                    # Connected between exact partner endpoints -> pair even if curved slightly differently,
                    # unless there is a closer match or extreme mismatch (still match 1:1 to preserve graph!).
                    used.add(ra.route_id)
                    used.add(rb.route_id)
                    paired.append((ra, rb, rev_b))
            for r in group:
                if r.route_id not in used:
                    used.add(r.route_id)
                    unmatched.append(r)
            for r in other_group:
                if r.route_id not in used:
                    used.add(r.route_id)
                    unmatched.append(r)

    # 2) Unconnected routes
    if unconnected:
        cand_u: list[tuple[float, str, str, Route, Route, bool]] = []
        for idx_a, ra in enumerate(unconnected):
            for rb in unconnected[idx_a + 1 :]:
                tf = tuple(transform_point(p, mode) for p in rb.points)
                tr = tuple(transform_point(p, mode) for p in reversed(rb.points))
                df = _curve_mean_distance(ra.points, tf)
                dr = _curve_mean_distance(ra.points, tr)
                best_d, rev = (df, False) if df <= dr else (dr, True)
                if best_d <= pair_tol:
                    cand_u.append((best_d, ra.route_id, rb.route_id, ra, rb, rev))
        cand_u.sort(key=lambda item: (item[0], item[1], item[2]))
        for _d, _ia, _ib, ra, rb, rev_b in cand_u:
            if ra.route_id not in used and rb.route_id not in used:
                used.add(ra.route_id)
                used.add(rb.route_id)
                paired.append((ra, rb, rev_b))
        for r in unconnected:
            if r.route_id in used:
                continue
            used.add(r.route_id)
            if _route_is_axis_hugging(r.points, mode, axis_tol):
                self_sym.append((r, "axis"))
            else:
                t_rev = tuple(transform_point(p, mode) for p in reversed(r.points))
                if _curve_mean_distance(r.points, t_rev) <= pair_tol:
                    self_sym.append((r, "bridge"))
                else:
                    unmatched.append(r)

    return paired, self_sym, unmatched


# ------------------------------------------------------------------ sculpt matching


def _match_sculpt_strokes(
    strokes: Sequence[SculptStroke],
    mode: SymmetryMode,
    axis_tol: float,
) -> tuple[
    list[tuple[int, int, bool]],  # paired (i, j, reverse_j)
    list[tuple[int, str]],        # self-sym (i, "bridge" | "axis")
    list[int],                    # unmatched
]:
    n = len(strokes)
    used: set[int] = set()
    paired: list[tuple[int, int, bool]] = []
    self_sym: list[tuple[int, str]] = []
    unmatched: list[int] = []

    cands: list[tuple[float, int, int, bool]] = []
    for i in range(n):
        si = strokes[i]
        for j in range(i + 1, n):
            sj = strokes[j]
            if si.kind is not sj.kind:
                continue
            r_min = max(1.0, min(si.radius_hu, sj.radius_hu))
            r_max = max(si.radius_hu, sj.radius_hu)
            if r_max / r_min > 1.75:
                continue
            tol = max(r_max, 512.0)
            tf = tuple(transform_point(p, mode) for p in sj.points)
            tr = tuple(transform_point(p, mode) for p in reversed(sj.points))
            df = _curve_max_distance(si.points, tf, samples=9)
            dr = _curve_max_distance(si.points, tr, samples=9)
            best_d, rev = (df, False) if df <= dr else (dr, True)
            if best_d <= tol:
                cands.append((best_d, i, j, rev))
    cands.sort(key=lambda item: (item[0], item[1], item[2]))
    for _d, i, j, rev in cands:
        if i not in used and j not in used:
            used.add(i)
            used.add(j)
            paired.append((i, j, rev))

    for i in range(n):
        if i in used:
            continue
        si = strokes[i]
        tol = max(si.radius_hu * 0.5, axis_tol)
        if all(axis_distance(p, mode) <= tol for p in si.points):
            self_sym.append((i, "axis"))
        elif len(si.points) >= 2:
            tr = tuple(transform_point(p, mode) for p in reversed(si.points))
            if _curve_max_distance(si.points, tr, samples=9) <= max(si.radius_hu, 512.0):
                self_sym.append((i, "bridge"))
            else:
                unmatched.append(i)
        else:
            unmatched.append(i)

    return paired, self_sym, unmatched


# ------------------------------------------------------------------ measurement


def _quad_symmetrize_nodes(
    items: Sequence[Resource] | Sequence[Junction],
    kind: EndpointKind,
    id_prefix: str,
    min_sep: float,
    axis_tol: float,
    pair_tol: float,
    half_w: float,
    half_h: float,
    used_ids: set[str],
    track_shift: Callable[[Point2D, Point2D], None],
) -> tuple[list[tuple[str, Point2D]], dict[tuple[EndpointKind, str], tuple[float, float]], int, int, int]:
    """Cluster nodes by ``(|x|, |y|)`` into D2 orbits so 4-way symmetry preserves structure.

    - 4 nodes in 4 quadrants -> exact ``(±ax, ±ay)`` quad.
    - 3 nodes in 3 quadrants -> exact quad + 1 missing corner.
    - 2 nodes in opposite quadrants (slanted pair) -> straightened onto closer axis
      ``(0, ±ay)`` or ``(±ax, 0)`` when within ~37° of an axis (keeps count = 2!),
      else completed to a 4-corner quad.
    - 2 nodes mirrored across one axis -> snapped to axis if close, else mirrored to 4-quad.
    - 1 node near origin -> snapped to ``(0, 0)``; near one axis -> axis pair; else 4-quad.
    """

    sorted_items = sorted(items, key=lambda item: item.id)
    if not sorted_items:
        return [], {}, 0, 0, 0

    def quadrant_of(pt: Point2D) -> tuple[int, int]:
        return (1 if pt.x >= 0.0 else -1, 1 if pt.y >= 0.0 else -1)

    # Deterministic orbit clustering by (|x|, |y|) with distinct quadrants per cluster
    clusters: list[list[tuple[str, Point2D, tuple[int, int]]]] = []
    for item in sorted_items:
        pt = Point2D(item.x, item.y)
        q = quadrant_of(pt)
        phi = Point2D(abs(pt.x), abs(pt.y))
        best_idx = -1
        best_d = pair_tol + 1.0
        for idx, cl in enumerate(clusters):
            if any(existing_q == q for _, _, existing_q in cl):
                continue
            cx = sum(abs(p.x) for _, p, _ in cl) / len(cl)
            cy = sum(abs(p.y) for _, p, _ in cl) / len(cl)
            d = _dist(phi, Point2D(cx, cy))
            if d <= pair_tol and d < best_d:
                best_d = d
                best_idx = idx
        if best_idx >= 0:
            clusters[best_idx].append((item.id, pt, q))
        else:
            clusters.append([(item.id, pt, q)])

    out_nodes: list[tuple[str, Point2D]] = []
    deltas: dict[tuple[EndpointKind, str], tuple[float, float]] = {}
    placed: list[Point2D] = []
    balanced = 0
    snapped = 0
    mirrored = 0

    def place_existing(item_id: str, old_pt: Point2D, new_pt: Point2D, *, is_axis_snap: bool = False) -> None:
        nonlocal balanced, snapped
        clamped = clamp_symmetric(new_pt, half_w, half_h)
        out_nodes.append((item_id, clamped))
        placed.append(clamped)
        deltas[(kind, item_id)] = (clamped.x - old_pt.x, clamped.y - old_pt.y)
        if _dist(old_pt, clamped) > _SYMMETRY_TOL_HU:
            track_shift(old_pt, clamped)
            if is_axis_snap:
                snapped += 1
            else:
                balanced += 1

    def place_new(new_pt: Point2D) -> None:
        nonlocal mirrored
        clamped = clamp_symmetric(new_pt, half_w, half_h)
        nid = _next_id(id_prefix, used_ids)
        out_nodes.append((nid, clamped))
        placed.append(clamped)
        deltas[(kind, nid)] = (0.0, 0.0)
        mirrored += 1

    for cl in clusters:
        ax = sum(abs(p.x) for _, p, _ in cl) / len(cl)
        ay = sum(abs(p.y) for _, p, _ in cl) / len(cl)
        k = len(cl)

        # Case 1: Single center node near origin
        if k == 1 and math.hypot(ax, ay) <= axis_tol:
            item_id, old_pt, _ = cl[0]
            if all(_dist(Point2D(0.0, 0.0), p) >= min_sep for p in placed):
                place_existing(item_id, old_pt, Point2D(0.0, 0.0), is_axis_snap=True)
                continue

        # Case 2: Single node near X or Y axis -> snap to axis + mirror counterpart (2 nodes)
        if k == 1 and min(ax, ay) <= axis_tol:
            item_id, old_pt, (qx, qy) = cl[0]
            if ay <= ax and 2.0 * ax >= min_sep:
                p1 = Point2D(qx * ax, 0.0)
                p2 = Point2D(-qx * ax, 0.0)
                place_existing(item_id, old_pt, p1, is_axis_snap=True)
                place_new(p2)
                continue
            if ax < ay and 2.0 * ay >= min_sep:
                p1 = Point2D(0.0, qy * ay)
                p2 = Point2D(0.0, -qy * ay)
                place_existing(item_id, old_pt, p1, is_axis_snap=True)
                place_new(p2)
                continue

        # Case 3: 2 nodes -> check if opposite quadrants (diagonal pair) or near axis -> straighten onto axis!
        if k == 2:
            (id1, pt1, (qx1, qy1)), (id2, pt2, (qx2, qy2)) = cl
            opposite_quads = (qx1 == -qx2 and qy1 == -qy2)
            # Snap to Y-axis (0, ±ay) when closer to vertical and non-colliding
            can_snap_y = (
                qy1 == -qy2
                and 2.0 * ay >= min_sep
                and (ax <= axis_tol or (opposite_quads and ax <= 0.75 * max(ay, 1.0)))
                and all(_dist(Point2D(0.0, qy1 * ay), p) >= min_sep for p in placed)
                and all(_dist(Point2D(0.0, qy2 * ay), p) >= min_sep for p in placed)
            )
            can_snap_x = (
                qx1 == -qx2
                and 2.0 * ax >= min_sep
                and (ay <= axis_tol or (opposite_quads and ay < 0.75 * max(ax, 1.0)))
                and all(_dist(Point2D(qx1 * ax, 0.0), p) >= min_sep for p in placed)
                and all(_dist(Point2D(qx2 * ax, 0.0), p) >= min_sep for p in placed)
            )
            if can_snap_y and (not can_snap_x or ax <= ay):
                place_existing(id1, pt1, Point2D(0.0, qy1 * ay))
                place_existing(id2, pt2, Point2D(0.0, qy2 * ay))
                continue
            if can_snap_x:
                place_existing(id1, pt1, Point2D(qx1 * ax, 0.0))
                place_existing(id2, pt2, Point2D(qx2 * ax, 0.0))
                continue

        # Case 4: General 4-corner quad (handles k=4, k=3 completing 4th, or off-axis k=1/2)
        ax_use = max(ax, 0.5 * min_sep)
        ay_use = max(ay, 0.5 * min_sep)
        by_q = {q: (item_id, pt) for item_id, pt, q in cl}
        for q in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            target = Point2D(q[0] * ax_use, q[1] * ay_use)
            if q in by_q:
                item_id, old_pt = by_q[q]
                place_existing(item_id, old_pt, target)
            else:
                place_new(target)

    return out_nodes, deltas, balanced, snapped, mirrored


def _fix_symmetry_quad_xy(
    state: ProjectState,
    opts: SymmetryFixOptions,
) -> SymmetryFixResult:
    """4-Way (↔ X + ↕ Y) structure-preserving symmetry & axis straightening."""

    axis_tol, pair_tol = _default_tolerances(state, opts)
    half_w = float(state.map_width_hu) / 2.0
    half_h = float(state.map_height_hu) / 2.0
    before = measure_symmetry(state, SymmetryMode.QUAD_XY, options=opts)
    if opts.strategy is SymmetryStrategy.BALANCE_BOTH and before.is_symmetric:
        return SymmetryFixResult(
            state=state,
            report=SymmetryFixReport(mode=SymmetryMode.QUAD_XY, strategy=opts.strategy),
            before=before,
            after=before,
            changed=False,
            terrain_invalidated=False,
        )

    # For explicit one-sided mirror strategies, first mirror across the base-separating axis,
    # then balance across the perpendicular axis.
    if opts.strategy in (SymmetryStrategy.MIRROR_BE_TO_NF, SymmetryStrategy.MIRROR_NF_TO_BE):
        horizontal_bases = True
        if state.be_base is not None and state.nf_base is not None:
            horizontal_bases = abs(state.be_base.x - state.nf_base.x) >= abs(state.be_base.y - state.nf_base.y)
        primary = SymmetryMode.MIRROR_X if horizontal_bases else SymmetryMode.MIRROR_Y
        secondary = SymmetryMode.MIRROR_Y if horizontal_bases else SymmetryMode.MIRROR_X
        step1 = fix_symmetry(state, replace(opts, mode=primary))
        step2 = fix_symmetry(
            step1.state,
            replace(opts, mode=secondary, strategy=SymmetryStrategy.BALANCE_BOTH),
        )
        final_candidate = step2.state
        terrain_invalidated = generation_inputs(final_candidate) != generation_inputs(state)
        changed = terrain_invalidated or (final_candidate.manual_props != state.manual_props)
        final_state = (
            state
            if not changed
            else ensure_valid(replace(final_candidate, terrain_result=None) if terrain_invalidated else final_candidate)
        )
        after = measure_symmetry(final_state, SymmetryMode.QUAD_XY, options=opts)
        rep = SymmetryFixReport(
            mode=SymmetryMode.QUAD_XY,
            strategy=opts.strategy,
            bases_adjusted=step1.report.bases_adjusted + step2.report.bases_adjusted,
            bases_added=step1.report.bases_added + step2.report.bases_added,
            resources_balanced=step1.report.resources_balanced + step2.report.resources_balanced,
            resources_snapped_axis=step1.report.resources_snapped_axis + step2.report.resources_snapped_axis,
            resources_mirrored=step1.report.resources_mirrored + step2.report.resources_mirrored,
            junctions_balanced=step1.report.junctions_balanced + step2.report.junctions_balanced,
            junctions_snapped_axis=step1.report.junctions_snapped_axis + step2.report.junctions_snapped_axis,
            junctions_mirrored=step1.report.junctions_mirrored + step2.report.junctions_mirrored,
            routes_balanced=step1.report.routes_balanced + step2.report.routes_balanced,
            routes_self_symmetrized=step1.report.routes_self_symmetrized + step2.report.routes_self_symmetrized,
            routes_mirrored=step1.report.routes_mirrored + step2.report.routes_mirrored,
            plots_balanced=step1.report.plots_balanced + step2.report.plots_balanced,
            plots_snapped_axis=step1.report.plots_snapped_axis + step2.report.plots_snapped_axis,
            plots_mirrored=step1.report.plots_mirrored + step2.report.plots_mirrored,
            props_balanced=step1.report.props_balanced + step2.report.props_balanced,
            props_snapped_axis=step1.report.props_snapped_axis + step2.report.props_snapped_axis,
            props_mirrored=step1.report.props_mirrored + step2.report.props_mirrored,
            sculpts_balanced=step1.report.sculpts_balanced + step2.report.sculpts_balanced,
            sculpts_self_symmetrized=step1.report.sculpts_self_symmetrized + step2.report.sculpts_self_symmetrized,
            sculpts_mirrored=step1.report.sculpts_mirrored + step2.report.sculpts_mirrored,
            walkability_overrides_fixed=step1.report.walkability_overrides_fixed + step2.report.walkability_overrides_fixed,
            max_shift_hu=max(step1.report.max_shift_hu, step2.report.max_shift_hu),
            warnings=step1.report.warnings + step2.report.warnings,
        )
        return SymmetryFixResult(final_state, rep, before, after, changed, terrain_invalidated)

    # BALANCE_BOTH under QUAD_XY:
    # 1) Align bases cleanly onto dominant axis (Y=0 for W<->E, X=0 for N<->S)
    max_shift = 0.0

    def track_shift(old_p: Point2D, new_p: Point2D) -> None:
        nonlocal max_shift
        d = _dist(old_p, new_p)
        if d > max_shift:
            max_shift = d

    new_be = state.be_base
    new_nf = state.nf_base
    bases_adjusted = 0
    bases_added = 0
    node_deltas: dict[tuple[EndpointKind, str], tuple[float, float]] = {}

    if state.be_base is not None and state.nf_base is not None:
        p_be = Point2D(state.be_base.x, state.be_base.y)
        p_nf = Point2D(state.nf_base.x, state.nf_base.y)
        if abs(p_be.x - p_nf.x) >= abs(p_be.y - p_nf.y):
            sx = 1.0 if p_be.x >= p_nf.x else -1.0
            dist_axis = max(0.5 * _MIN_BASE_SEPARATION_HU, 0.5 * (abs(p_be.x) + abs(p_nf.x)))
            be_pt = clamp_symmetric(Point2D(sx * dist_axis, 0.0), half_w, half_h)
            nf_pt = clamp_symmetric(Point2D(-sx * dist_axis, 0.0), half_w, half_h)
        else:
            sy = 1.0 if p_be.y >= p_nf.y else -1.0
            dist_axis = max(0.5 * _MIN_BASE_SEPARATION_HU, 0.5 * (abs(p_be.y) + abs(p_nf.y)))
            be_pt = clamp_symmetric(Point2D(0.0, sy * dist_axis), half_w, half_h)
            nf_pt = clamp_symmetric(Point2D(0.0, -sy * dist_axis), half_w, half_h)
        if _dist(p_be, be_pt) > _SYMMETRY_TOL_HU:
            bases_adjusted += 1
            track_shift(p_be, be_pt)
        if _dist(p_nf, nf_pt) > _SYMMETRY_TOL_HU:
            bases_adjusted += 1
            track_shift(p_nf, nf_pt)
        new_be = Base(Faction.BE, be_pt.x, be_pt.y)
        new_nf = Base(Faction.NF, nf_pt.x, nf_pt.y)
        node_deltas[(EndpointKind.BASE, Faction.BE.value)] = (be_pt.x - p_be.x, be_pt.y - p_be.y)
        node_deltas[(EndpointKind.BASE, Faction.NF.value)] = (nf_pt.x - p_nf.x, nf_pt.y - p_nf.y)
    elif state.be_base is not None:
        p_be = Point2D(state.be_base.x, state.be_base.y)
        if abs(p_be.x) >= abs(p_be.y):
            sx = 1.0 if p_be.x >= 0.0 else -1.0
            d = max(0.5 * _MIN_BASE_SEPARATION_HU, abs(p_be.x))
            be_pt, nf_pt = clamp_symmetric(Point2D(sx * d, 0.0), half_w, half_h), clamp_symmetric(Point2D(-sx * d, 0.0), half_w, half_h)
        else:
            sy = 1.0 if p_be.y >= 0.0 else -1.0
            d = max(0.5 * _MIN_BASE_SEPARATION_HU, abs(p_be.y))
            be_pt, nf_pt = clamp_symmetric(Point2D(0.0, sy * d), half_w, half_h), clamp_symmetric(Point2D(0.0, -sy * d), half_w, half_h)
        if _dist(p_be, be_pt) > _SYMMETRY_TOL_HU:
            bases_adjusted = 1
            track_shift(p_be, be_pt)
        bases_added = 1
        new_be = Base(Faction.BE, be_pt.x, be_pt.y)
        new_nf = Base(Faction.NF, nf_pt.x, nf_pt.y)
        node_deltas[(EndpointKind.BASE, Faction.BE.value)] = (be_pt.x - p_be.x, be_pt.y - p_be.y)
    elif state.nf_base is not None:
        p_nf = Point2D(state.nf_base.x, state.nf_base.y)
        if abs(p_nf.x) >= abs(p_nf.y):
            sx = 1.0 if p_nf.x >= 0.0 else -1.0
            d = max(0.5 * _MIN_BASE_SEPARATION_HU, abs(p_nf.x))
            nf_pt, be_pt = clamp_symmetric(Point2D(sx * d, 0.0), half_w, half_h), clamp_symmetric(Point2D(-sx * d, 0.0), half_w, half_h)
        else:
            sy = 1.0 if p_nf.y >= 0.0 else -1.0
            d = max(0.5 * _MIN_BASE_SEPARATION_HU, abs(p_nf.y))
            nf_pt, be_pt = clamp_symmetric(Point2D(0.0, sy * d), half_w, half_h), clamp_symmetric(Point2D(0.0, -sy * d), half_w, half_h)
        if _dist(p_nf, nf_pt) > _SYMMETRY_TOL_HU:
            bases_adjusted = 1
            track_shift(p_nf, nf_pt)
        bases_added = 1
        new_be = Base(Faction.BE, be_pt.x, be_pt.y)
        new_nf = Base(Faction.NF, nf_pt.x, nf_pt.y)
        node_deltas[(EndpointKind.BASE, Faction.NF.value)] = (nf_pt.x - p_nf.x, nf_pt.y - p_nf.y)

    # 2) Place resources & junctions into exact D2 orbits (preserving diagonal pairs as axis pairs!)
    used_ids: set[str] = (
        {r.resource_id for r in state.resources}
        | {j.junction_id for j in state.junctions}
        | {r.route_id for r in state.routes}
    )
    res_nodes, res_deltas, res_bal, res_axis, res_mir = _quad_symmetrize_nodes(
        state.resources, EndpointKind.RESOURCE, "resource-sym",
        _MIN_RESOURCE_SEPARATION_HU, axis_tol, pair_tol, half_w, half_h, used_ids, track_shift,
    )
    junc_nodes, junc_deltas, junc_bal, junc_axis, junc_mir = _quad_symmetrize_nodes(
        state.junctions, EndpointKind.JUNCTION, "junction-sym",
        _MIN_JUNCTION_SEPARATION_HU, axis_tol, pair_tol, half_w, half_h, used_ids, track_shift,
    )
    node_deltas.update(res_deltas)
    node_deltas.update(junc_deltas)

    new_node_pos: dict[tuple[EndpointKind, str], Point2D] = {}
    if new_be is not None:
        new_node_pos[(EndpointKind.BASE, Faction.BE.value)] = Point2D(new_be.x, new_be.y)
    if new_nf is not None:
        new_node_pos[(EndpointKind.BASE, Faction.NF.value)] = Point2D(new_nf.x, new_nf.y)
    for rid, pt in res_nodes:
        new_node_pos[(EndpointKind.RESOURCE, rid)] = pt
    for jid, pt in junc_nodes:
        new_node_pos[(EndpointKind.JUNCTION, jid)] = pt

    # Smoothly adjust existing route endpoints to the new D2 node positions before X+Y passes
    adjusted_routes: list[Route] = []
    for r in state.routes:
        s_key = (r.start_endpoint.kind, r.start_endpoint.node_id) if r.start_endpoint else None
        e_key = (r.end_endpoint.kind, r.end_endpoint.node_id) if r.end_endpoint else None
        s_pos = new_node_pos.get(s_key) if s_key else None
        e_pos = new_node_pos.get(e_key) if e_key else None
        ds = node_deltas.get(s_key, (0.0, 0.0)) if s_key else (0.0, 0.0)
        de = node_deltas.get(e_key, (0.0, 0.0)) if e_key else (0.0, 0.0)
        if r.control_points is not None:
            adj_cp = _ensure_valid_polyline(
                _propagate_endpoint_deltas(r.control_points, ds, de, half_w, half_h), s_pos, e_pos
            )
            adj_pts = _ensure_valid_polyline(evaluate_catmull_rom(adj_cp), s_pos, e_pos)
        else:
            adj_cp = None
            adj_pts = _ensure_valid_polyline(
                _propagate_endpoint_deltas(r.points, ds, de, half_w, half_h), s_pos, e_pos
            )
        adjusted_routes.append(
            Route(
                r.route_id,
                r.route_type,
                adj_pts,
                r.width_hu,
                r.start_endpoint,
                r.end_endpoint,
                adj_cp,
                height_variation=r.height_variation,
            )
        )

    orig_res_by_id = {r.resource_id: r for r in state.resources}
    orig_junc_by_id = {j.junction_id: j for j in state.junctions}
    staged = ensure_valid(
        replace(
            state,
            be_base=new_be,
            nf_base=new_nf,
            resources=tuple(
                Resource(
                    rid,
                    pt.x,
                    pt.y,
                    value_multiplier=orig_res_by_id[rid].value_multiplier if rid in orig_res_by_id else 1.0,
                    barracks_spot=orig_res_by_id[rid].barracks_spot if rid in orig_res_by_id else None,
                    base_height=orig_res_by_id[rid].base_height if rid in orig_res_by_id else 0.0,
                )
                for rid, pt in sorted(res_nodes, key=lambda x: x[0])
            ),
            junctions=tuple(
                Junction(
                    jid,
                    pt.x,
                    pt.y,
                    base_height=orig_junc_by_id[jid].base_height if jid in orig_junc_by_id else 0.0,
                    radius=orig_junc_by_id[jid].radius if jid in orig_junc_by_id else None,
                    height_variation=orig_junc_by_id[jid].height_variation if jid in orig_junc_by_id else 0.0,
                )
                for jid, pt in sorted(junc_nodes, key=lambda x: x[0])
            ),
            routes=tuple(adjusted_routes),
            terrain_result=None,
        )
    )

    # 3) Apply MIRROR_X then MIRROR_Y on routes, plots, props, sculpts, and walkability overrides!
    pass_x = fix_symmetry(staged, replace(opts, mode=SymmetryMode.MIRROR_X, strategy=SymmetryStrategy.BALANCE_BOTH))
    pass_y = fix_symmetry(pass_x.state, replace(opts, mode=SymmetryMode.MIRROR_Y, strategy=SymmetryStrategy.BALANCE_BOTH))
    final_candidate = pass_y.state

    terrain_invalidated = generation_inputs(final_candidate) != generation_inputs(state)
    changed = terrain_invalidated or (final_candidate.manual_props != state.manual_props)
    final_state = (
        state
        if not changed
        else ensure_valid(replace(final_candidate, terrain_result=None) if terrain_invalidated else final_candidate)
    )
    after = measure_symmetry(final_state, SymmetryMode.QUAD_XY, options=opts)
    report = SymmetryFixReport(
        mode=SymmetryMode.QUAD_XY,
        strategy=opts.strategy,
        bases_adjusted=bases_adjusted,
        bases_added=bases_added,
        resources_balanced=res_bal + pass_x.report.resources_balanced + pass_y.report.resources_balanced,
        resources_snapped_axis=res_axis + pass_x.report.resources_snapped_axis + pass_y.report.resources_snapped_axis,
        resources_mirrored=res_mir + pass_x.report.resources_mirrored + pass_y.report.resources_mirrored,
        junctions_balanced=junc_bal + pass_x.report.junctions_balanced + pass_y.report.junctions_balanced,
        junctions_snapped_axis=junc_axis + pass_x.report.junctions_snapped_axis + pass_y.report.junctions_snapped_axis,
        junctions_mirrored=junc_mir + pass_x.report.junctions_mirrored + pass_y.report.junctions_mirrored,
        routes_balanced=pass_x.report.routes_balanced + pass_y.report.routes_balanced,
        routes_self_symmetrized=pass_x.report.routes_self_symmetrized + pass_y.report.routes_self_symmetrized,
        routes_mirrored=pass_x.report.routes_mirrored + pass_y.report.routes_mirrored,
        plots_balanced=pass_x.report.plots_balanced + pass_y.report.plots_balanced,
        plots_snapped_axis=pass_x.report.plots_snapped_axis + pass_y.report.plots_snapped_axis,
        plots_mirrored=pass_x.report.plots_mirrored + pass_y.report.plots_mirrored,
        props_balanced=pass_x.report.props_balanced + pass_y.report.props_balanced,
        props_snapped_axis=pass_x.report.props_snapped_axis + pass_y.report.props_snapped_axis,
        props_mirrored=pass_x.report.props_mirrored + pass_y.report.props_mirrored,
        sculpts_balanced=pass_x.report.sculpts_balanced + pass_y.report.sculpts_balanced,
        sculpts_self_symmetrized=pass_x.report.sculpts_self_symmetrized + pass_y.report.sculpts_self_symmetrized,
        sculpts_mirrored=pass_x.report.sculpts_mirrored + pass_y.report.sculpts_mirrored,
        walkability_overrides_fixed=pass_x.report.walkability_overrides_fixed + pass_y.report.walkability_overrides_fixed,
        max_shift_hu=max(max_shift, pass_x.report.max_shift_hu, pass_y.report.max_shift_hu),
        warnings=tuple(dict.fromkeys((*pass_x.report.warnings, *pass_y.report.warnings))),
    )
    return SymmetryFixResult(final_state, report, before, after, changed, terrain_invalidated)


def measure_symmetry(
    state: ProjectState,
    mode: SymmetryMode = SymmetryMode.OFF,
    *,
    options: SymmetryFixOptions | None = None,
) -> SymmetryMeasurement:
    """Measure current geometric & structural symmetry without modifying ``state``."""

    ensure_valid(state)
    opts = options or SymmetryFixOptions(mode=mode)
    resolved = resolve_symmetry_mode(state, mode if mode is not SymmetryMode.OFF else opts.mode)
    if resolved is SymmetryMode.QUAD_XY:
        mx = measure_symmetry(state, SymmetryMode.MIRROR_X, options=replace(opts, mode=SymmetryMode.MIRROR_X))
        my = measure_symmetry(state, SymmetryMode.MIRROR_Y, options=replace(opts, mode=SymmetryMode.MIRROR_Y))
        # Base error for QUAD_XY: distance from horizontal/vertical alignment
        base_err: float | None = None
        if state.be_base is not None and state.nf_base is not None:
            p_be = Point2D(state.be_base.x, state.be_base.y)
            p_nf = Point2D(state.nf_base.x, state.nf_base.y)
            if abs(p_be.x - p_nf.x) >= abs(p_be.y - p_nf.y):
                ax = 0.5 * (abs(p_be.x) + abs(p_nf.x))
                sx = 1.0 if p_be.x >= p_nf.x else -1.0
                base_err = max(_dist(p_be, Point2D(sx * ax, 0.0)), _dist(p_nf, Point2D(-sx * ax, 0.0)))
            else:
                ay = 0.5 * (abs(p_be.y) + abs(p_nf.y))
                sy = 1.0 if p_be.y >= p_nf.y else -1.0
                base_err = max(_dist(p_be, Point2D(0.0, sy * ay)), _dist(p_nf, Point2D(0.0, -sy * ay)))
        return SymmetryMeasurement(
            mode=SymmetryMode.QUAD_XY,
            base_error_hu=base_err,
            unmatched_bases=max(mx.unmatched_bases, my.unmatched_bases),
            max_resource_error_hu=max(mx.max_resource_error_hu, my.max_resource_error_hu),
            max_junction_error_hu=max(mx.max_junction_error_hu, my.max_junction_error_hu),
            max_route_error_hu=max(mx.max_route_error_hu, my.max_route_error_hu),
            max_route_width_error_hu=max(mx.max_route_width_error_hu, my.max_route_width_error_hu),
            max_plot_error_hu=max(mx.max_plot_error_hu, my.max_plot_error_hu),
            max_prop_error_hu=max(mx.max_prop_error_hu, my.max_prop_error_hu),
            max_prop_yaw_error_deg=max(mx.max_prop_yaw_error_deg, my.max_prop_yaw_error_deg),
            max_sculpt_error_hu=max(mx.max_sculpt_error_hu, my.max_sculpt_error_hu),
            max_walkability_override_error_hu=max(mx.max_walkability_override_error_hu, my.max_walkability_override_error_hu),
            unmatched_resources=max(mx.unmatched_resources, my.unmatched_resources),
            unmatched_junctions=max(mx.unmatched_junctions, my.unmatched_junctions),
            unmatched_routes=max(mx.unmatched_routes, my.unmatched_routes),
            unmatched_plots=max(mx.unmatched_plots, my.unmatched_plots),
            unmatched_props=max(mx.unmatched_props, my.unmatched_props),
            unmatched_sculpts=max(mx.unmatched_sculpts, my.unmatched_sculpts),
            unmatched_walkability_overrides=max(mx.unmatched_walkability_overrides, my.unmatched_walkability_overrides),
        )
    axis_tol, pair_tol = _default_tolerances(state, opts)
    degree, base_adj = _node_topology_signature(state)

    # Bases
    unmatched_bases = 0
    base_error_hu: float | None = None
    node_partner: dict[tuple[EndpointKind, str], tuple[EndpointKind, str]] = {}
    swaps_factions = _mode_swaps_factions(resolved, state.be_base, state.nf_base)
    if state.be_base is not None and state.nf_base is not None:
        p_be = Point2D(state.be_base.x, state.be_base.y)
        p_nf = Point2D(state.nf_base.x, state.nf_base.y)
        if swaps_factions:
            base_error_hu = 0.5 * _dist(p_be, transform_point(p_nf, resolved))
            node_partner[(EndpointKind.BASE, Faction.BE.value)] = (EndpointKind.BASE, Faction.NF.value)
            node_partner[(EndpointKind.BASE, Faction.NF.value)] = (EndpointKind.BASE, Faction.BE.value)
        else:
            # Bases lie on the symmetry axis itself (e.g., BE & NF on Y=0 measured under MIRROR_Y)
            base_error_hu = max(axis_distance(p_be, resolved), axis_distance(p_nf, resolved))
            node_partner[(EndpointKind.BASE, Faction.BE.value)] = (EndpointKind.BASE, Faction.BE.value)
            node_partner[(EndpointKind.BASE, Faction.NF.value)] = (EndpointKind.BASE, Faction.NF.value)
    elif state.be_base is not None or state.nf_base is not None:
        unmatched_bases = 1

    # Resources
    res_sorted = sorted(state.resources, key=lambda r: r.resource_id)
    res_ids = [r.resource_id for r in res_sorted]
    res_pts = [Point2D(r.x, r.y) for r in res_sorted]
    res_match = _match_points_involution(
        res_ids, res_pts, resolved,
        axis_tol=axis_tol, pair_tol=pair_tol, min_pair_sep=_MIN_RESOURCE_SEPARATION_HU,
        topo_penalty_fn=_make_topo_penalty(EndpointKind.RESOURCE, res_ids, degree, base_adj),
    )
    max_res_err = 0.0
    for i, j in res_match.pairs:
        max_res_err = max(max_res_err, 0.5 * _dist(res_pts[i], transform_point(res_pts[j], resolved)))
        node_partner[(EndpointKind.RESOURCE, res_ids[i])] = (EndpointKind.RESOURCE, res_ids[j])
        node_partner[(EndpointKind.RESOURCE, res_ids[j])] = (EndpointKind.RESOURCE, res_ids[i])
    for i in res_match.axis_indices:
        max_res_err = max(max_res_err, axis_distance(res_pts[i], resolved))
        node_partner[(EndpointKind.RESOURCE, res_ids[i])] = (EndpointKind.RESOURCE, res_ids[i])

    # Junctions
    junc_sorted = sorted(state.junctions, key=lambda j: j.junction_id)
    junc_ids = [j.junction_id for j in junc_sorted]
    junc_pts = [Point2D(j.x, j.y) for j in junc_sorted]
    junc_match = _match_points_involution(
        junc_ids, junc_pts, resolved,
        axis_tol=axis_tol, pair_tol=pair_tol, min_pair_sep=_MIN_JUNCTION_SEPARATION_HU,
        topo_penalty_fn=_make_topo_penalty(EndpointKind.JUNCTION, junc_ids, degree, base_adj),
    )
    max_junc_err = 0.0
    for i, j in junc_match.pairs:
        max_junc_err = max(max_junc_err, 0.5 * _dist(junc_pts[i], transform_point(junc_pts[j], resolved)))
        node_partner[(EndpointKind.JUNCTION, junc_ids[i])] = (EndpointKind.JUNCTION, junc_ids[j])
        node_partner[(EndpointKind.JUNCTION, junc_ids[j])] = (EndpointKind.JUNCTION, junc_ids[i])
    for i in junc_match.axis_indices:
        max_junc_err = max(max_junc_err, axis_distance(junc_pts[i], resolved))
        node_partner[(EndpointKind.JUNCTION, junc_ids[i])] = (EndpointKind.JUNCTION, junc_ids[i])

    # Routes
    r_paired, r_self, r_unmatched = _match_route_group(
        state.routes, resolved, pair_tol=pair_tol, axis_tol=axis_tol, node_partner=node_partner
    )
    max_route_err = 0.0
    max_width_err = 0.0
    for ra, rb, rev_b in r_paired:
        pb = tuple(reversed(rb.points)) if rev_b else rb.points
        tb = tuple(transform_point(p, resolved) for p in pb)
        max_route_err = max(max_route_err, 0.5 * _curve_max_distance(ra.points, tb))
        max_width_err = max(max_width_err, abs(ra.width_hu - rb.width_hu))
        if ra.route_type is not rb.route_type:
            max_width_err = max(max_width_err, 1.0)
    for r, kind in r_self:
        if kind == "axis":
            max_route_err = max(max_route_err, max(axis_distance(p, resolved) for p in r.points))
        else:
            tr = tuple(transform_point(p, resolved) for p in reversed(r.points))
            max_route_err = max(max_route_err, 0.5 * _curve_max_distance(r.points, tr))

    # Build plots
    be_plots = sorted((p for p in state.build_plots if p.faction is Faction.BE), key=lambda p: p.plot_id)
    nf_plots = sorted((p for p in state.build_plots if p.faction is Faction.NF), key=lambda p: p.plot_id)
    sh_plots = sorted((p for p in state.build_plots if p.faction is None), key=lambda p: p.plot_id)
    max_plot_err = 0.0
    unmatched_plots = 0
    if swaps_factions:
        bp_matched, bp_un_be, bp_un_nf = _match_bipartite_min_cost(
            [p.plot_id for p in be_plots], [Point2D(p.x, p.y) for p in be_plots],
            [p.plot_id for p in nf_plots], [Point2D(p.x, p.y) for p in nf_plots],
            resolved, pair_tol=pair_tol,
        )
        for i, j in bp_matched:
            max_plot_err = max(
                max_plot_err,
                0.5 * _dist(Point2D(be_plots[i].x, be_plots[i].y), transform_point(Point2D(nf_plots[j].x, nf_plots[j].y), resolved)),
                0.5 * abs(be_plots[i].radius_hu - nf_plots[j].radius_hu),
            )
        unmatched_plots += len(bp_un_be) + len(bp_un_nf)
    else:
        for group in (be_plots, nf_plots):
            gm = _match_points_involution(
                [p.plot_id for p in group], [Point2D(p.x, p.y) for p in group],
                resolved, axis_tol=axis_tol, pair_tol=pair_tol, min_pair_sep=_MIN_PLOT_SEPARATION_HU,
            )
            for i, j in gm.pairs:
                max_plot_err = max(
                    max_plot_err,
                    0.5 * _dist(Point2D(group[i].x, group[i].y), transform_point(Point2D(group[j].x, group[j].y), resolved)),
                    0.5 * abs(group[i].radius_hu - group[j].radius_hu),
                )
            for i in gm.axis_indices:
                max_plot_err = max(max_plot_err, axis_distance(Point2D(group[i].x, group[i].y), resolved))
            unmatched_plots += len(gm.unmatched_indices)
    sh_match = _match_points_involution(
        [p.plot_id for p in sh_plots], [Point2D(p.x, p.y) for p in sh_plots],
        resolved, axis_tol=axis_tol, pair_tol=pair_tol, min_pair_sep=_MIN_PLOT_SEPARATION_HU,
    )
    for i, j in sh_match.pairs:
        max_plot_err = max(
            max_plot_err,
            0.5 * _dist(Point2D(sh_plots[i].x, sh_plots[i].y), transform_point(Point2D(sh_plots[j].x, sh_plots[j].y), resolved)),
            0.5 * abs(sh_plots[i].radius_hu - sh_plots[j].radius_hu),
        )
    for i in sh_match.axis_indices:
        max_plot_err = max(max_plot_err, axis_distance(Point2D(sh_plots[i].x, sh_plots[i].y), resolved))
    unmatched_plots += len(sh_match.unmatched_indices)

    # Manual props
    max_prop_err = 0.0
    max_prop_yaw_err = 0.0
    unmatched_props = 0
    if opts.include_manual_props and state.manual_props:
        prop_pair_tol = min(1024.0, pair_tol)
        prop_axis_tol = min(192.0, axis_tol)
        by_kind: dict[str, list[ManualProp]] = {}
        for pr in sorted(state.manual_props, key=lambda p: p.prop_id):
            by_kind.setdefault(pr.kind_id, []).append(pr)
        for kind_props in by_kind.values():
            pm = _match_points_involution(
                [p.prop_id for p in kind_props], [Point2D(p.x, p.y) for p in kind_props],
                resolved, axis_tol=prop_axis_tol, pair_tol=prop_pair_tol, min_pair_sep=_MIN_PROP_SEPARATION_HU,
            )
            for i, j in pm.pairs:
                pa, pb = kind_props[i], kind_props[j]
                max_prop_err = max(
                    max_prop_err,
                    0.5 * _dist(Point2D(pa.x, pa.y), transform_point(Point2D(pb.x, pb.y), resolved)),
                    0.5 * abs(pa.z_offset_hu - pb.z_offset_hu),
                )
                expected_yaw_b = symmetric_yaw(pa.yaw_degrees, resolved)
                diff_yaw = abs((float(pb.yaw_degrees) - expected_yaw_b + 180.0) % 360.0 - 180.0)
                max_prop_yaw_err = max(max_prop_yaw_err, 0.5 * diff_yaw)
                if pa.variant != pb.variant:
                    max_prop_yaw_err = max(max_prop_yaw_err, 1.0)
            for i in pm.axis_indices:
                max_prop_err = max(max_prop_err, axis_distance(Point2D(kind_props[i].x, kind_props[i].y), resolved))
            unmatched_props += len(pm.unmatched_indices)

    # Sculpt strokes
    max_sculpt_err = 0.0
    unmatched_sculpts = 0
    if opts.include_sculpt_strokes and state.terrain_settings.sculpt_strokes:
        sp, ss, su = _match_sculpt_strokes(state.terrain_settings.sculpt_strokes, resolved, axis_tol)
        strokes = state.terrain_settings.sculpt_strokes
        for i, j, rev in sp:
            sa, sb = strokes[i], strokes[j]
            pb = tuple(reversed(sb.points)) if rev else sb.points
            tb = tuple(transform_point(p, resolved) for p in pb)
            max_sculpt_err = max(
                max_sculpt_err,
                0.5 * _curve_max_distance(sa.points, tb, samples=9),
                0.5 * abs(sa.radius_hu - sb.radius_hu),
                0.5 * abs(sa.strength - sb.strength),
            )
        for i, kind in ss:
            if kind == "axis":
                max_sculpt_err = max(max_sculpt_err, max(axis_distance(p, resolved) for p in strokes[i].points))
            else:
                tr = tuple(transform_point(p, resolved) for p in reversed(strokes[i].points))
                max_sculpt_err = max(max_sculpt_err, 0.5 * _curve_max_distance(strokes[i].points, tr, samples=9))
        unmatched_sculpts = len(su)

    # Walkability overrides
    max_override_err = 0.0
    unmatched_overrides = 0
    if opts.include_walkability_overrides and state.terrain_settings.walkability_overrides:
        for flag in (True, False):
            ov = [(idx, Point2D(x, y)) for idx, (x, y, w) in enumerate(state.terrain_settings.walkability_overrides) if w is flag]
            om = _match_points_involution(
                [str(i) for i, _ in ov], [pt for _, pt in ov],
                resolved, axis_tol=axis_tol, pair_tol=pair_tol, min_pair_sep=_MIN_OVERRIDE_SEPARATION_HU,
            )
            pts_o = [pt for _, pt in ov]
            for i, j in om.pairs:
                max_override_err = max(max_override_err, 0.5 * _dist(pts_o[i], transform_point(pts_o[j], resolved)))
            for i in om.axis_indices:
                max_override_err = max(max_override_err, axis_distance(pts_o[i], resolved))
            unmatched_overrides += len(om.unmatched_indices)

    return SymmetryMeasurement(
        mode=resolved,
        base_error_hu=base_error_hu,
        unmatched_bases=unmatched_bases,
        max_resource_error_hu=max_res_err,
        max_junction_error_hu=max_junc_err,
        max_route_error_hu=max_route_err,
        max_route_width_error_hu=max_width_err,
        max_plot_error_hu=max_plot_err,
        max_prop_error_hu=max_prop_err,
        max_prop_yaw_error_deg=max_prop_yaw_err,
        max_sculpt_error_hu=max_sculpt_err,
        max_walkability_override_error_hu=max_override_err,
        unmatched_resources=len(res_match.unmatched_indices),
        unmatched_junctions=len(junc_match.unmatched_indices),
        unmatched_routes=len(r_unmatched),
        unmatched_plots=unmatched_plots,
        unmatched_props=unmatched_props,
        unmatched_sculpts=unmatched_sculpts,
        unmatched_walkability_overrides=unmatched_overrides,
    )


# ------------------------------------------------------------------ fix_symmetry


def fix_symmetry(
    state: ProjectState,
    options: SymmetryFixOptions | None = None,
) -> SymmetryFixResult:
    """Return a validated, symmetrically balanced ``ProjectState`` without destroying structure."""

    ensure_valid(state)
    opts = options or SymmetryFixOptions()
    mode = resolve_symmetry_mode(state, opts.mode)
    if mode is SymmetryMode.QUAD_XY:
        return _fix_symmetry_quad_xy(state, opts)
    axis_tol, pair_tol = _default_tolerances(state, opts)
    half_w = float(state.map_width_hu) / 2.0
    half_h = float(state.map_height_hu) / 2.0

    before = measure_symmetry(state, mode, options=opts)
    if opts.strategy is SymmetryStrategy.BALANCE_BOTH and before.is_symmetric:
        # Check if yaw/variant/override details also already match
        report = SymmetryFixReport(mode=mode, strategy=opts.strategy)
        return SymmetryFixResult(
            state=state,
            report=report,
            before=before,
            after=before,
            changed=False,
            terrain_invalidated=False,
        )

    warnings: list[str] = []
    max_shift = 0.0

    def track_shift(old_p: Point2D, new_p: Point2D) -> None:
        nonlocal max_shift
        d = _dist(old_p, new_p)
        if d > max_shift:
            max_shift = d

    # Track ALL used IDs across resources, routes, junctions, plots, props to guarantee zero validation clashes
    used_node_route_ids: set[str] = (
        {r.resource_id for r in state.resources}
        | {j.junction_id for j in state.junctions}
        | {r.route_id for r in state.routes}
    )
    used_plot_ids: set[str] = {p.plot_id for p in state.build_plots}
    used_prop_ids: set[str] = {p.prop_id for p in state.manual_props}

    node_partner: dict[tuple[EndpointKind, str], tuple[EndpointKind, str]] = {}
    node_pos: dict[tuple[EndpointKind, str], Point2D] = {}
    node_delta: dict[tuple[EndpointKind, str], tuple[float, float]] = {}

    is_mirror_one = opts.strategy in (SymmetryStrategy.MIRROR_BE_TO_NF, SymmetryStrategy.MIRROR_NF_TO_BE)
    source_faction = Faction.BE if opts.strategy is SymmetryStrategy.MIRROR_BE_TO_NF else Faction.NF
    source_base = state.be_base if source_faction is Faction.BE else state.nf_base
    target_base = state.nf_base if source_faction is Faction.BE else state.be_base

    # ------------------------------------------------------------------ 1. Bases
    new_be = state.be_base
    new_nf = state.nf_base
    bases_adjusted = 0
    bases_added = 0
    swaps_factions = _mode_swaps_factions(mode, state.be_base, state.nf_base)
    bases_self_on_axis = (
        not swaps_factions
        and state.be_base is not None
        and state.nf_base is not None
        and axis_distance(Point2D(state.be_base.x, state.be_base.y), mode) <= _SYMMETRY_TOL_HU
        and axis_distance(Point2D(state.nf_base.x, state.nf_base.y), mode) <= _SYMMETRY_TOL_HU
    )

    if bases_self_on_axis:
        pass
    elif is_mirror_one:
        if source_base is not None:
            p_src = clamp_symmetric(Point2D(source_base.x, source_base.y), half_w, half_h)
            p_dst = clamp_symmetric(transform_point(p_src, mode), half_w, half_h)
            if _dist(p_src, p_dst) < _MIN_BASE_SEPARATION_HU:
                warnings.append(
                    f"Source base {source_faction.value} lies too close to the {mode.value} symmetry axis — bases unchanged."
                )
            else:
                if source_faction is Faction.BE:
                    new_be = Base(Faction.BE, p_src.x, p_src.y)
                    new_nf = Base(Faction.NF, p_dst.x, p_dst.y)
                    if state.nf_base is None:
                        bases_added += 1
                    elif _dist(Point2D(state.nf_base.x, state.nf_base.y), p_dst) > _SYMMETRY_TOL_HU:
                        bases_adjusted += 1
                        track_shift(Point2D(state.nf_base.x, state.nf_base.y), p_dst)
                else:
                    new_nf = Base(Faction.NF, p_src.x, p_src.y)
                    new_be = Base(Faction.BE, p_dst.x, p_dst.y)
                    if state.be_base is None:
                        bases_added += 1
                    elif _dist(Point2D(state.be_base.x, state.be_base.y), p_dst) > _SYMMETRY_TOL_HU:
                        bases_adjusted += 1
                        track_shift(Point2D(state.be_base.x, state.be_base.y), p_dst)
        elif target_base is not None:
            warnings.append(
                f"Cannot mirror from {source_faction.value} because {source_faction.value} base is not placed — bases unchanged."
            )
    else:
        if state.be_base is not None and state.nf_base is not None:
            p_be = Point2D(state.be_base.x, state.be_base.y)
            p_nf = Point2D(state.nf_base.x, state.nf_base.y)
            t_nf = transform_point(p_nf, mode)
            avg_be = clamp_symmetric(Point2D(0.5 * (p_be.x + t_nf.x), 0.5 * (p_be.y + t_nf.y)), half_w, half_h)
            avg_nf = clamp_symmetric(transform_point(avg_be, mode), half_w, half_h)
            if _dist(avg_be, avg_nf) < _MIN_BASE_SEPARATION_HU:
                warnings.append(
                    f"Selected {mode.value} axis passes between/through BE and NF bases — skipped base collapse."
                )
            else:
                if _dist(p_be, avg_be) > _SYMMETRY_TOL_HU:
                    bases_adjusted += 1
                    track_shift(p_be, avg_be)
                if _dist(p_nf, avg_nf) > _SYMMETRY_TOL_HU:
                    bases_adjusted += 1
                    track_shift(p_nf, avg_nf)
                new_be = Base(Faction.BE, avg_be.x, avg_be.y)
                new_nf = Base(Faction.NF, avg_nf.x, avg_nf.y)
        elif state.be_base is not None:
            p_be = clamp_symmetric(Point2D(state.be_base.x, state.be_base.y), half_w, half_h)
            p_nf = clamp_symmetric(transform_point(p_be, mode), half_w, half_h)
            if _dist(p_be, p_nf) >= _MIN_BASE_SEPARATION_HU:
                new_be = Base(Faction.BE, p_be.x, p_be.y)
                new_nf = Base(Faction.NF, p_nf.x, p_nf.y)
                bases_added = 1
            else:
                warnings.append("BE base sits on the symmetry axis — could not mirror NF base without overlap.")
        elif state.nf_base is not None:
            p_nf = clamp_symmetric(Point2D(state.nf_base.x, state.nf_base.y), half_w, half_h)
            p_be = clamp_symmetric(transform_point(p_nf, mode), half_w, half_h)
            if _dist(p_be, p_nf) >= _MIN_BASE_SEPARATION_HU:
                new_be = Base(Faction.BE, p_be.x, p_be.y)
                new_nf = Base(Faction.NF, p_nf.x, p_nf.y)
                bases_added = 1
            else:
                warnings.append("NF base sits on the symmetry axis — could not mirror BE base without overlap.")

    if new_be is not None:
        key_be = (EndpointKind.BASE, Faction.BE.value)
        node_pos[key_be] = Point2D(new_be.x, new_be.y)
        old_be = Point2D(state.be_base.x, state.be_base.y) if state.be_base is not None else node_pos[key_be]
        node_delta[key_be] = (new_be.x - old_be.x, new_be.y - old_be.y)
    if new_nf is not None:
        key_nf = (EndpointKind.BASE, Faction.NF.value)
        node_pos[key_nf] = Point2D(new_nf.x, new_nf.y)
        old_nf = Point2D(state.nf_base.x, state.nf_base.y) if state.nf_base is not None else node_pos[key_nf]
        node_delta[key_nf] = (new_nf.x - old_nf.x, new_nf.y - old_nf.y)
    if new_be is not None and new_nf is not None:
        if bases_self_on_axis:
            node_partner[(EndpointKind.BASE, Faction.BE.value)] = (EndpointKind.BASE, Faction.BE.value)
            node_partner[(EndpointKind.BASE, Faction.NF.value)] = (EndpointKind.BASE, Faction.NF.value)
        else:
            node_partner[(EndpointKind.BASE, Faction.BE.value)] = (EndpointKind.BASE, Faction.NF.value)
            node_partner[(EndpointKind.BASE, Faction.NF.value)] = (EndpointKind.BASE, Faction.BE.value)

    # ------------------------------------------------------------------ 2. Resources & Junctions
    degree, base_adj = _node_topology_signature(state)

    def _symmetrize_nodes(
        items: Sequence[Resource] | Sequence[Junction],
        kind: EndpointKind,
        id_prefix: str,
        min_sep: float,
    ) -> tuple[list[tuple[str, Point2D]], int, int, int, dict[str, str]]:
        """Return (new_nodes, balanced_count, axis_count, mirrored_count, old_to_new_id_map)."""

        sorted_items = sorted(items, key=lambda item: item.id)
        ids = [item.id for item in sorted_items]
        pts = [Point2D(item.x, item.y) for item in sorted_items]
        out_nodes: list[tuple[str, Point2D]] = []
        balanced = 0
        snapped = 0
        mirrored = 0
        old_to_new: dict[str, str] = {}

        if is_mirror_one:
            placed_axis: list[Point2D] = []
            source_kept: list[tuple[str, Point2D]] = []
            target_existing: list[tuple[str, Point2D]] = []
            for item_id, pt in zip(ids, pts):
                side = _side_sign(pt, mode, source_base, target_base, source_faction, axis_tol)
                if side == 0:
                    proj = clamp_symmetric(project_to_axis(pt, mode), half_w, half_h)
                    if all(_dist(proj, p) >= min_sep for p in placed_axis):
                        placed_axis.append(proj)
                        out_nodes.append((item_id, proj))
                        old_to_new[item_id] = item_id
                        key = (kind, item_id)
                        node_partner[key] = key
                        node_pos[key] = proj
                        node_delta[key] = (proj.x - pt.x, proj.y - pt.y)
                        if _dist(pt, proj) > _SYMMETRY_TOL_HU:
                            snapped += 1
                            track_shift(pt, proj)
                elif side > 0:
                    clamped = clamp_symmetric(pt, half_w, half_h)
                    source_kept.append((item_id, clamped))
                else:
                    target_existing.append((item_id, pt))

            # Match existing target-side IDs cleanly when close to mirrored positions (stable IDs!)
            used_target_ids: set[str] = set()
            for src_id, src_pt in source_kept:
                dst_pt = clamp_symmetric(transform_point(src_pt, mode), half_w, half_h)
                # Prefer reusing closest unused target ID within pair_tol
                best_tgt: tuple[float, str, Point2D] | None = None
                for tid, tpt in target_existing:
                    if tid in used_target_ids:
                        continue
                    d = _dist(tpt, dst_pt)
                    if d <= pair_tol and (best_tgt is None or d < best_tgt[0]):
                        best_tgt = (d, tid, tpt)
                if best_tgt is not None:
                    d_old, dst_id, old_tpt = best_tgt
                    used_target_ids.add(dst_id)
                    if d_old > _SYMMETRY_TOL_HU:
                        balanced += 1
                        track_shift(old_tpt, dst_pt)
                    old_to_new[dst_id] = dst_id
                else:
                    dst_id = _next_id(id_prefix, used_node_route_ids)
                    mirrored += 1

                out_nodes.append((src_id, src_pt))
                out_nodes.append((dst_id, dst_pt))
                old_to_new[src_id] = src_id
                ks = (kind, src_id)
                kd = (kind, dst_id)
                node_partner[ks] = kd
                node_partner[kd] = ks
                node_pos[ks] = src_pt
                node_pos[kd] = dst_pt
                node_delta[ks] = (0.0, 0.0)
                node_delta[kd] = (0.0, 0.0)
            return out_nodes, balanced, snapped, mirrored, old_to_new

        match = _match_points_involution(
            ids, pts, mode,
            axis_tol=axis_tol, pair_tol=pair_tol, min_pair_sep=min_sep,
            topo_penalty_fn=_make_topo_penalty(kind, ids, degree, base_adj),
        )
        for i, j in match.pairs:
            pi, pj = pts[i], pts[j]
            tj = transform_point(pj, mode)
            new_i = clamp_symmetric(Point2D(0.5 * (pi.x + tj.x), 0.5 * (pi.y + tj.y)), half_w, half_h)
            new_j = clamp_symmetric(transform_point(new_i, mode), half_w, half_h)
            if _dist(pi, new_i) > _SYMMETRY_TOL_HU or _dist(pj, new_j) > _SYMMETRY_TOL_HU:
                balanced += 2
                track_shift(pi, new_i)
                track_shift(pj, new_j)
            id_i, id_j = ids[i], ids[j]
            out_nodes.append((id_i, new_i))
            out_nodes.append((id_j, new_j))
            old_to_new[id_i] = id_i
            old_to_new[id_j] = id_j
            ki, kj = (kind, id_i), (kind, id_j)
            node_partner[ki] = kj
            node_partner[kj] = ki
            node_pos[ki] = new_i
            node_pos[kj] = new_j
            node_delta[ki] = (new_i.x - pi.x, new_i.y - pi.y)
            node_delta[kj] = (new_j.x - pj.x, new_j.y - pj.y)

        for i in match.axis_indices:
            pi = pts[i]
            proj = clamp_symmetric(project_to_axis(pi, mode), half_w, half_h)
            if _dist(pi, proj) > _SYMMETRY_TOL_HU:
                snapped += 1
                track_shift(pi, proj)
            id_i = ids[i]
            out_nodes.append((id_i, proj))
            old_to_new[id_i] = id_i
            ki = (kind, id_i)
            node_partner[ki] = ki
            node_pos[ki] = proj
            node_delta[ki] = (proj.x - pi.x, proj.y - pi.y)

        for i in match.unmatched_indices:
            pi = clamp_symmetric(pts[i], half_w, half_h)
            partner_pt = clamp_symmetric(transform_point(pi, mode), half_w, half_h)
            id_i = ids[i]
            partner_id = _next_id(id_prefix, used_node_route_ids)
            mirrored += 1
            out_nodes.append((id_i, pi))
            out_nodes.append((partner_id, partner_pt))
            old_to_new[id_i] = id_i
            ki, kj = (kind, id_i), (kind, partner_id)
            node_partner[ki] = kj
            node_partner[kj] = ki
            node_pos[ki] = pi
            node_pos[kj] = partner_pt
            node_delta[ki] = (pi.x - pts[i].x, pi.y - pts[i].y)
            node_delta[kj] = (0.0, 0.0)

        return out_nodes, balanced, snapped, mirrored, old_to_new

    res_nodes, res_bal, res_axis, res_mir, res_id_map = _symmetrize_nodes(
        state.resources, EndpointKind.RESOURCE, "resource-sym", _MIN_RESOURCE_SEPARATION_HU
    )
    junc_nodes, junc_bal, junc_axis, junc_mir, junc_id_map = _symmetrize_nodes(
        state.junctions, EndpointKind.JUNCTION, "junction-sym", _MIN_JUNCTION_SEPARATION_HU
    )

    orig_res_by_id = {r.resource_id: r for r in state.resources}
    orig_junc_by_id = {j.junction_id: j for j in state.junctions}

    def _resource_meta(rid: str, pt: Point2D) -> tuple[float, bool | None, float]:
        orig = orig_res_by_id.get(rid)
        partner_key = node_partner.get((EndpointKind.RESOURCE, rid))
        partner_orig = orig_res_by_id.get(partner_key[1]) if partner_key is not None else None
        if is_mirror_one:
            side = _side_sign(pt, mode, source_base, target_base, source_faction, axis_tol)
            if side >= 0 and orig is not None:
                return orig.value_multiplier, orig.barracks_spot, float(orig.base_height)
            if side < 0 and partner_orig is not None:
                return partner_orig.value_multiplier, partner_orig.barracks_spot, float(partner_orig.base_height)
        if orig is not None and partner_orig is not None and partner_orig.resource_id != orig.resource_id:
            avg_bh = 0.5 * (float(orig.base_height) + float(partner_orig.base_height))
            return orig.value_multiplier, orig.barracks_spot, avg_bh
        if orig is not None:
            return orig.value_multiplier, orig.barracks_spot, float(orig.base_height)
        if partner_orig is not None:
            return partner_orig.value_multiplier, partner_orig.barracks_spot, float(partner_orig.base_height)
        return 1.0, None, 0.0

    def _junction_meta(jid: str, pt: Point2D) -> tuple[float, float | None, float]:
        orig = orig_junc_by_id.get(jid)
        partner_key = node_partner.get((EndpointKind.JUNCTION, jid))
        partner_orig = orig_junc_by_id.get(partner_key[1]) if partner_key is not None else None
        if is_mirror_one:
            side = _side_sign(pt, mode, source_base, target_base, source_faction, axis_tol)
            if side >= 0 and orig is not None:
                return float(orig.base_height), orig.radius, float(orig.height_variation)
            if side < 0 and partner_orig is not None:
                return float(partner_orig.base_height), partner_orig.radius, float(partner_orig.height_variation)
        if orig is not None and partner_orig is not None and partner_orig.junction_id != orig.junction_id:
            avg_bh = 0.5 * (float(orig.base_height) + float(partner_orig.base_height))
            avg_hv = 0.5 * (float(orig.height_variation) + float(partner_orig.height_variation))
            if orig.radius is not None and partner_orig.radius is not None:
                avg_r: float | None = 0.5 * (float(orig.radius) + float(partner_orig.radius))
            elif orig.radius is not None:
                avg_r = float(orig.radius)
            elif partner_orig.radius is not None:
                avg_r = float(partner_orig.radius)
            else:
                avg_r = None
            return avg_bh, avg_r, avg_hv
        if orig is not None:
            return float(orig.base_height), orig.radius, float(orig.height_variation)
        if partner_orig is not None:
            return float(partner_orig.base_height), partner_orig.radius, float(partner_orig.height_variation)
        return 0.0, None, 0.0

    new_resources = tuple(
        Resource(
            rid,
            pt.x,
            pt.y,
            value_multiplier=meta[0],
            barracks_spot=meta[1],
            base_height=meta[2],
        )
        for rid, pt in sorted(res_nodes, key=lambda x: x[0])
        for meta in (_resource_meta(rid, pt),)
    )
    new_junctions = tuple(
        Junction(
            jid,
            pt.x,
            pt.y,
            base_height=meta[0],
            radius=meta[1],
            height_variation=meta[2],
        )
        for jid, pt in sorted(junc_nodes, key=lambda x: x[0])
        for meta in (_junction_meta(jid, pt),)
    )

    # ------------------------------------------------------------------ 3. Routes
    new_routes: list[Route] = []
    routes_balanced = 0
    routes_self_sym = 0
    routes_mirrored = 0

    if is_mirror_one:
        valid_endpoints = set(node_pos.keys())
        # Keep source-side routes & cross-axis bridges; drop target-side-only routes
        for r in sorted(state.routes, key=lambda item: item.route_id):
            if r.start_endpoint is None or r.end_endpoint is None:
                s_key = (r.start_endpoint.kind, r.start_endpoint.node_id) if r.start_endpoint else None
                e_key = (r.end_endpoint.kind, r.end_endpoint.node_id) if r.end_endpoint else None
                if (s_key is not None and s_key not in valid_endpoints) or (
                    e_key is not None and e_key not in valid_endpoints
                ):
                    continue
                s_pos = node_pos.get(s_key) if s_key else None
                e_pos = node_pos.get(e_key) if e_key else None
                mid = _sample_polyline(r.points, 0.5)
                side = _side_sign(mid, mode, source_base, target_base, source_faction, axis_tol)
                if side == 0 and _route_is_axis_hugging(r.points, mode, axis_tol):
                    axis_pts = _ensure_valid_polyline(
                        [clamp_symmetric(project_to_axis(p, mode), half_w, half_h) for p in r.points],
                        s_pos, e_pos,
                    )
                    new_routes.append(
                        Route(
                            r.route_id,
                            r.route_type,
                            axis_pts,
                            r.width_hu,
                            r.start_endpoint,
                            r.end_endpoint,
                            None,
                            height_variation=r.height_variation,
                        )
                    )
                    routes_self_sym += 1
                elif side >= 0:
                    clamped = _ensure_valid_polyline([clamp_symmetric(p, half_w, half_h) for p in r.points], s_pos, e_pos)
                    cp = (
                        _ensure_valid_polyline([clamp_symmetric(p, half_w, half_h) for p in r.control_points], s_pos, e_pos)
                        if r.control_points is not None
                        else None
                    )
                    new_routes.append(
                        Route(
                            r.route_id,
                            r.route_type,
                            clamped,
                            r.width_hu,
                            r.start_endpoint,
                            r.end_endpoint,
                            cp,
                            height_variation=r.height_variation,
                        )
                    )
                    ps = node_partner.get(s_key) if s_key else None
                    pe = node_partner.get(e_key) if e_key else None
                    if (s_key is None or ps is not None) and (e_key is None or pe is not None):
                        mir_id = _next_id("route-sym", used_node_route_ids)
                        mir_pts = tuple(transform_point(p, mode) for p in clamped)
                        mir_cp = tuple(transform_point(p, mode) for p in cp) if cp is not None else None
                        mir_start = RouteEndpoint(ps[0], ps[1]) if ps is not None else None
                        mir_end = RouteEndpoint(pe[0], pe[1]) if pe is not None else None
                        new_routes.append(
                            Route(
                                mir_id,
                                r.route_type,
                                mir_pts,
                                r.width_hu,
                                mir_start,
                                mir_end,
                                mir_cp,
                                height_variation=r.height_variation,
                            )
                        )
                        routes_mirrored += 1
                continue

            s_key = (r.start_endpoint.kind, r.start_endpoint.node_id)
            e_key = (r.end_endpoint.kind, r.end_endpoint.node_id)
            s_ok = s_key in valid_endpoints
            e_ok = e_key in valid_endpoints
            s_pt = node_pos.get(s_key, r.points[0])
            e_pt = node_pos.get(e_key, r.points[-1])
            s_side = _side_sign(s_pt, mode, source_base, target_base, source_faction, axis_tol)
            e_side = _side_sign(e_pt, mode, source_base, target_base, source_faction, axis_tol)

            # Both on axis -> axis road or bow
            if s_side == 0 and e_side == 0 and s_ok and e_ok:
                if _route_is_axis_hugging(r.points, mode, axis_tol):
                    axis_pts = _ensure_valid_polyline(
                        [clamp_symmetric(project_to_axis(p, mode), half_w, half_h) for p in r.points],
                        s_pt, e_pt,
                    )
                    new_routes.append(
                        Route(
                            r.route_id,
                            r.route_type,
                            axis_pts,
                            r.width_hu,
                            r.start_endpoint,
                            r.end_endpoint,
                            None,
                            height_variation=r.height_variation,
                        )
                    )
                    routes_self_sym += 1
                else:
                    mid_side = _side_sign(_sample_polyline(r.points, 0.5), mode, source_base, target_base, source_faction, axis_tol)
                    if mid_side >= 0:
                        pts_a = _ensure_valid_polyline(r.points, s_pt, e_pt)
                        cp_a = _ensure_valid_polyline(r.control_points, s_pt, e_pt) if r.control_points is not None else None
                        if cp_a is not None:
                            pts_a = _ensure_valid_polyline(evaluate_catmull_rom(cp_a), s_pt, e_pt)
                        new_routes.append(
                            Route(
                                r.route_id,
                                r.route_type,
                                pts_a,
                                r.width_hu,
                                r.start_endpoint,
                                r.end_endpoint,
                                cp_a,
                                height_variation=r.height_variation,
                            )
                        )
                        mir_id = _next_id("route-sym", used_node_route_ids)
                        mir_pts = tuple(transform_point(p, mode) for p in pts_a)
                        mir_cp = tuple(transform_point(p, mode) for p in cp_a) if cp_a is not None else None
                        new_routes.append(
                            Route(
                                mir_id,
                                r.route_type,
                                mir_pts,
                                r.width_hu,
                                r.start_endpoint,
                                r.end_endpoint,
                                mir_cp,
                                height_variation=r.height_variation,
                            )
                        )
                        routes_mirrored += 1
                continue

            # Both in source half (or source + axis)
            if s_side >= 0 and e_side >= 0 and s_ok and e_ok:
                ps_key = node_partner[s_key]
                pe_key = node_partner[e_key]
                pts_a = _propagate_endpoint_deltas(r.points, node_delta.get(s_key, (0.0, 0.0)), node_delta.get(e_key, (0.0, 0.0)), half_w, half_h)
                cp_a = (
                    _ensure_valid_polyline(
                        _propagate_endpoint_deltas(r.control_points, node_delta.get(s_key, (0.0, 0.0)), node_delta.get(e_key, (0.0, 0.0)), half_w, half_h),
                        s_pt, e_pt,
                    )
                    if r.control_points is not None
                    else None
                )
                if cp_a is not None:
                    pts_a = _ensure_valid_polyline(evaluate_catmull_rom(cp_a), s_pt, e_pt)
                else:
                    pts_a = _ensure_valid_polyline(pts_a, s_pt, e_pt)
                new_routes.append(
                    Route(
                        r.route_id,
                        r.route_type,
                        pts_a,
                        r.width_hu,
                        r.start_endpoint,
                        r.end_endpoint,
                        cp_a,
                        height_variation=r.height_variation,
                    )
                )
                mir_id = _next_id("route-sym", used_node_route_ids)
                mir_pts = tuple(transform_point(p, mode) for p in pts_a)
                mir_cp = tuple(transform_point(p, mode) for p in cp_a) if cp_a is not None else None
                new_routes.append(
                    Route(
                        mir_id,
                        r.route_type,
                        mir_pts,
                        r.width_hu,
                        RouteEndpoint(ps_key[0], ps_key[1]),
                        RouteEndpoint(pe_key[0], pe_key[1]),
                        mir_cp,
                        height_variation=r.height_variation,
                    )
                )
                routes_mirrored += 1
                continue

            # Cross-axis bridge route (one endpoint in source half, one in target half)
            if (s_side > 0 and e_side < 0) or (s_side < 0 and e_side > 0):
                src_is_start = s_side > 0
                src_key = s_key if src_is_start else e_key
                dst_key = e_key if src_is_start else s_key
                if src_key not in valid_endpoints or src_key not in node_partner:
                    continue
                oriented_pts = list(r.points) if src_is_start else list(reversed(r.points))
                prefix = _source_half_polyline(oriented_pts, mode, source_base, target_base, source_faction, axis_tol)
                src_pos = node_pos[src_key]
                partner_key = node_partner[src_key]
                partner_pos = node_pos[partner_key]
                prefix[0] = src_pos
                # Build symmetric bridge from src_key -> partner_key
                mir_suffix = [transform_point(p, mode) for p in reversed(prefix[:-1])]
                full_pts = _ensure_valid_polyline(prefix + mir_suffix, src_pos, partner_pos)
                # Preserve original endpoint orientation if dst was already partner_key
                if dst_key == partner_key or True:
                    new_routes.append(
                        Route(
                            r.route_id,
                            r.route_type,
                            full_pts,
                            r.width_hu,
                            RouteEndpoint(src_key[0], src_key[1]),
                            RouteEndpoint(partner_key[0], partner_key[1]),
                            None,
                            height_variation=r.height_variation,
                        )
                    )
                    routes_self_sym += 1
    else:
        r_paired, r_self, r_unmatched = _match_route_group(
            state.routes, mode, pair_tol=pair_tol, axis_tol=axis_tol, node_partner=node_partner
        )

        # Case 1: Self-symmetric routes (bridge or axis)
        for r, kind in r_self:
            s_key = (r.start_endpoint.kind, r.start_endpoint.node_id) if r.start_endpoint else None
            e_key = (r.end_endpoint.kind, r.end_endpoint.node_id) if r.end_endpoint else None
            s_pos = node_pos.get(s_key) if s_key else None
            e_pos = node_pos.get(e_key) if e_key else None

            if kind == "axis":
                if r.control_points is not None:
                    new_cp = _ensure_valid_polyline(
                        [clamp_symmetric(project_to_axis(p, mode), half_w, half_h) for p in r.control_points],
                        s_pos, e_pos,
                    )
                    new_pts = _ensure_valid_polyline(evaluate_catmull_rom(new_cp), s_pos, e_pos)
                else:
                    new_cp = None
                    new_pts = _ensure_valid_polyline(
                        [clamp_symmetric(project_to_axis(p, mode), half_w, half_h) for p in r.points],
                        s_pos, e_pos,
                    )
            else:
                new_pts, new_cp = _symmetrize_self_route_geometry(
                    r.points, r.control_points, mode, half_w, half_h, s_pos, e_pos
                )

            shift = _curve_max_distance(r.points, new_pts)
            if shift > _SYMMETRY_TOL_HU:
                routes_self_sym += 1
                max_shift = max(max_shift, shift)
            new_routes.append(
                Route(
                    r.route_id,
                    r.route_type,
                    new_pts,
                    r.width_hu,
                    r.start_endpoint,
                    r.end_endpoint,
                    new_cp,
                    height_variation=r.height_variation,
                )
            )

        # Case 2: Paired routes
        for ra, rb, rev_b in r_paired:
            sa_key = (ra.start_endpoint.kind, ra.start_endpoint.node_id) if ra.start_endpoint else None
            ea_key = (ra.end_endpoint.kind, ra.end_endpoint.node_id) if ra.end_endpoint else None
            start_a = node_pos.get(sa_key) if sa_key else None
            end_a = node_pos.get(ea_key) if ea_key else None

            pts_b_al = tuple(reversed(rb.points)) if rev_b else rb.points
            cp_b_al = (
                (tuple(reversed(rb.control_points)) if rev_b else rb.control_points)
                if rb.control_points is not None
                else None
            )
            new_pts_a, new_cp_a, new_pts_b_al, new_cp_b_al = _symmetrize_paired_route_geometry(
                ra.points, ra.control_points, pts_b_al, cp_b_al, mode, half_w, half_h, start_a, end_a
            )
            new_pts_b = tuple(reversed(new_pts_b_al)) if rev_b else new_pts_b_al
            new_cp_b = (
                (tuple(reversed(new_cp_b_al)) if rev_b else new_cp_b_al)
                if new_cp_b_al is not None
                else None
            )
            avg_width = 0.5 * (float(ra.width_hu) + float(rb.width_hu))
            avg_hv = 0.5 * (float(ra.height_variation) + float(rb.height_variation))
            unified_type = RouteType.MAIN if (ra.route_type is RouteType.MAIN or rb.route_type is RouteType.MAIN) else RouteType.SIDE

            shift_a = _curve_max_distance(ra.points, new_pts_a)
            shift_b = _curve_max_distance(rb.points, new_pts_b)
            if (
                shift_a > _SYMMETRY_TOL_HU
                or shift_b > _SYMMETRY_TOL_HU
                or abs(ra.width_hu - avg_width) > _SYMMETRY_TOL_HU
                or abs(ra.height_variation - avg_hv) > _SYMMETRY_TOL_HU
                or ra.route_type is not unified_type
                or rb.route_type is not unified_type
            ):
                routes_balanced += 2
                max_shift = max(max_shift, shift_a, shift_b)

            new_routes.append(
                Route(
                    ra.route_id,
                    unified_type,
                    new_pts_a,
                    avg_width,
                    ra.start_endpoint,
                    ra.end_endpoint,
                    new_cp_a,
                    height_variation=avg_hv,
                )
            )
            new_routes.append(
                Route(
                    rb.route_id,
                    unified_type,
                    new_pts_b,
                    avg_width,
                    rb.start_endpoint,
                    rb.end_endpoint,
                    new_cp_b,
                    height_variation=avg_hv,
                )
            )

        # Case 3: Unmatched routes -> smoothly preserve + mirror counterpart
        for r in r_unmatched:
            s_key = (r.start_endpoint.kind, r.start_endpoint.node_id) if r.start_endpoint else None
            e_key = (r.end_endpoint.kind, r.end_endpoint.node_id) if r.end_endpoint else None
            s_pos = node_pos.get(s_key) if s_key else None
            e_pos = node_pos.get(e_key) if e_key else None
            ds = node_delta.get(s_key, (0.0, 0.0)) if s_key else (0.0, 0.0)
            de = node_delta.get(e_key, (0.0, 0.0)) if e_key else (0.0, 0.0)

            if r.control_points is not None:
                adj_cp = _ensure_valid_polyline(
                    _propagate_endpoint_deltas(r.control_points, ds, de, half_w, half_h), s_pos, e_pos
                )
                adj_pts = _ensure_valid_polyline(evaluate_catmull_rom(adj_cp), s_pos, e_pos)
            else:
                adj_cp = None
                adj_pts = _ensure_valid_polyline(
                    _propagate_endpoint_deltas(r.points, ds, de, half_w, half_h), s_pos, e_pos
                )

            new_routes.append(
                Route(
                    r.route_id,
                    r.route_type,
                    adj_pts,
                    r.width_hu,
                    r.start_endpoint,
                    r.end_endpoint,
                    adj_cp,
                    height_variation=r.height_variation,
                )
            )

            # Build mirrored counterpart
            ps = node_partner.get(s_key) if s_key else None
            pe = node_partner.get(e_key) if e_key else None
            if (s_key is None or ps is not None) and (e_key is None or pe is not None):
                mir_id = _next_id("route-sym", used_node_route_ids)
                mir_pts = tuple(transform_point(p, mode) for p in adj_pts)
                mir_cp = tuple(transform_point(p, mode) for p in adj_cp) if adj_cp is not None else None
                mir_start = RouteEndpoint(ps[0], ps[1]) if ps is not None else None
                mir_end = RouteEndpoint(pe[0], pe[1]) if pe is not None else None
                new_routes.append(
                    Route(
                        mir_id,
                        r.route_type,
                        mir_pts,
                        r.width_hu,
                        mir_start,
                        mir_end,
                        mir_cp,
                        height_variation=r.height_variation,
                    )
                )
                routes_mirrored += 1

    new_routes.sort(key=lambda r: r.route_id)

    # ------------------------------------------------------------------ 4. Build plots
    new_plots: list[BuildPlot] = []
    plots_balanced = 0
    plots_snapped = 0
    plots_mirrored = 0

    if is_mirror_one:
        placed_axis_plots: list[Point2D] = []
        for plot in sorted(state.build_plots, key=lambda p: p.plot_id):
            pt = Point2D(plot.x, plot.y)
            side = _side_sign(pt, mode, source_base, target_base, source_faction, axis_tol)
            if plot.faction is None and side == 0:
                proj = clamp_symmetric(project_to_axis(pt, mode), half_w, half_h)
                if all(_dist(proj, p) >= _MIN_PLOT_SEPARATION_HU for p in placed_axis_plots):
                    placed_axis_plots.append(proj)
                    new_plots.append(BuildPlot(plot.plot_id, proj.x, proj.y, plot.radius_hu, None))
                    if _dist(pt, proj) > _SYMMETRY_TOL_HU:
                        plots_snapped += 1
                        track_shift(pt, proj)
            elif plot.faction is source_faction or (plot.faction is None and side > 0):
                clamped = clamp_symmetric(pt, half_w, half_h)
                mir_pt = clamp_symmetric(transform_point(clamped, mode), half_w, half_h)
                new_plots.append(BuildPlot(plot.plot_id, clamped.x, clamped.y, plot.radius_hu, plot.faction))
                mir_id = _next_id("plot-sym", used_plot_ids)
                new_plots.append(BuildPlot(mir_id, mir_pt.x, mir_pt.y, plot.radius_hu, _mirror_faction(plot.faction)))
                plots_mirrored += 1
    else:
        be_plots = sorted((p for p in state.build_plots if p.faction is Faction.BE), key=lambda p: p.plot_id)
        nf_plots = sorted((p for p in state.build_plots if p.faction is Faction.NF), key=lambda p: p.plot_id)
        sh_plots = sorted((p for p in state.build_plots if p.faction is None), key=lambda p: p.plot_id)

        if swaps_factions:
            bp_matched, bp_un_be, bp_un_nf = _match_bipartite_min_cost(
                [p.plot_id for p in be_plots], [Point2D(p.x, p.y) for p in be_plots],
                [p.plot_id for p in nf_plots], [Point2D(p.x, p.y) for p in nf_plots],
                mode, pair_tol=pair_tol,
            )
            for i, j in bp_matched:
                pa, pb = be_plots[i], nf_plots[j]
                p_a, p_b = Point2D(pa.x, pa.y), Point2D(pb.x, pb.y)
                tb = transform_point(p_b, mode)
                avg_a = clamp_symmetric(Point2D(0.5 * (p_a.x + tb.x), 0.5 * (p_a.y + tb.y)), half_w, half_h)
                avg_b = clamp_symmetric(transform_point(avg_a, mode), half_w, half_h)
                avg_r = 0.5 * (pa.radius_hu + pb.radius_hu)
                if _dist(p_a, avg_a) > _SYMMETRY_TOL_HU or _dist(p_b, avg_b) > _SYMMETRY_TOL_HU or abs(pa.radius_hu - avg_r) > _SYMMETRY_TOL_HU:
                    plots_balanced += 2
                    track_shift(p_a, avg_a)
                    track_shift(p_b, avg_b)
                new_plots.append(BuildPlot(pa.plot_id, avg_a.x, avg_a.y, avg_r, Faction.BE))
                new_plots.append(BuildPlot(pb.plot_id, avg_b.x, avg_b.y, avg_r, Faction.NF))
            for idx_list, src_list in ((bp_un_be, be_plots), (bp_un_nf, nf_plots)):
                for i in idx_list:
                    p = src_list[i]
                    pt = clamp_symmetric(Point2D(p.x, p.y), half_w, half_h)
                    mpt = clamp_symmetric(transform_point(pt, mode), half_w, half_h)
                    new_plots.append(BuildPlot(p.plot_id, pt.x, pt.y, p.radius_hu, p.faction))
                    new_plots.append(BuildPlot(_next_id("plot-sym", used_plot_ids), mpt.x, mpt.y, p.radius_hu, _mirror_faction(p.faction)))
                    plots_mirrored += 1
        else:
            for fac, fac_plots in ((Faction.BE, be_plots), (Faction.NF, nf_plots)):
                fm = _match_points_involution(
                    [p.plot_id for p in fac_plots], [Point2D(p.x, p.y) for p in fac_plots],
                    mode, axis_tol=axis_tol, pair_tol=pair_tol, min_pair_sep=_MIN_PLOT_SEPARATION_HU,
                )
                for i, j in fm.pairs:
                    pa, pb = fac_plots[i], fac_plots[j]
                    p_a, p_b = Point2D(pa.x, pa.y), Point2D(pb.x, pb.y)
                    tb = transform_point(p_b, mode)
                    avg_a = clamp_symmetric(Point2D(0.5 * (p_a.x + tb.x), 0.5 * (p_a.y + tb.y)), half_w, half_h)
                    avg_b = clamp_symmetric(transform_point(avg_a, mode), half_w, half_h)
                    avg_r = 0.5 * (pa.radius_hu + pb.radius_hu)
                    if _dist(p_a, avg_a) > _SYMMETRY_TOL_HU or _dist(p_b, avg_b) > _SYMMETRY_TOL_HU or abs(pa.radius_hu - avg_r) > _SYMMETRY_TOL_HU:
                        plots_balanced += 2
                        track_shift(p_a, avg_a)
                        track_shift(p_b, avg_b)
                    new_plots.append(BuildPlot(pa.plot_id, avg_a.x, avg_a.y, avg_r, fac))
                    new_plots.append(BuildPlot(pb.plot_id, avg_b.x, avg_b.y, avg_r, fac))
                for i in fm.axis_indices:
                    p = fac_plots[i]
                    pt = Point2D(p.x, p.y)
                    proj = clamp_symmetric(project_to_axis(pt, mode), half_w, half_h)
                    if _dist(pt, proj) > _SYMMETRY_TOL_HU:
                        plots_snapped += 1
                        track_shift(pt, proj)
                    new_plots.append(BuildPlot(p.plot_id, proj.x, proj.y, p.radius_hu, fac))
                for i in fm.unmatched_indices:
                    p = fac_plots[i]
                    pt = clamp_symmetric(Point2D(p.x, p.y), half_w, half_h)
                    mpt = clamp_symmetric(transform_point(pt, mode), half_w, half_h)
                    new_plots.append(BuildPlot(p.plot_id, pt.x, pt.y, p.radius_hu, fac))
                    new_plots.append(BuildPlot(_next_id("plot-sym", used_plot_ids), mpt.x, mpt.y, p.radius_hu, fac))
                    plots_mirrored += 1

        sh_match = _match_points_involution(
            [p.plot_id for p in sh_plots], [Point2D(p.x, p.y) for p in sh_plots],
            mode, axis_tol=axis_tol, pair_tol=pair_tol, min_pair_sep=_MIN_PLOT_SEPARATION_HU,
        )
        for i, j in sh_match.pairs:
            pa, pb = sh_plots[i], sh_plots[j]
            p_a, p_b = Point2D(pa.x, pa.y), Point2D(pb.x, pb.y)
            tb = transform_point(p_b, mode)
            avg_a = clamp_symmetric(Point2D(0.5 * (p_a.x + tb.x), 0.5 * (p_a.y + tb.y)), half_w, half_h)
            avg_b = clamp_symmetric(transform_point(avg_a, mode), half_w, half_h)
            avg_r = 0.5 * (pa.radius_hu + pb.radius_hu)
            if _dist(p_a, avg_a) > _SYMMETRY_TOL_HU or _dist(p_b, avg_b) > _SYMMETRY_TOL_HU or abs(pa.radius_hu - avg_r) > _SYMMETRY_TOL_HU:
                plots_balanced += 2
                track_shift(p_a, avg_a)
                track_shift(p_b, avg_b)
            new_plots.append(BuildPlot(pa.plot_id, avg_a.x, avg_a.y, avg_r, None))
            new_plots.append(BuildPlot(pb.plot_id, avg_b.x, avg_b.y, avg_r, None))
        for i in sh_match.axis_indices:
            p = sh_plots[i]
            pt = Point2D(p.x, p.y)
            proj = clamp_symmetric(project_to_axis(pt, mode), half_w, half_h)
            if _dist(pt, proj) > _SYMMETRY_TOL_HU:
                plots_snapped += 1
                track_shift(pt, proj)
            new_plots.append(BuildPlot(p.plot_id, proj.x, proj.y, p.radius_hu, None))
        for i in sh_match.unmatched_indices:
            p = sh_plots[i]
            pt = clamp_symmetric(Point2D(p.x, p.y), half_w, half_h)
            mpt = clamp_symmetric(transform_point(pt, mode), half_w, half_h)
            new_plots.append(BuildPlot(p.plot_id, pt.x, pt.y, p.radius_hu, None))
            new_plots.append(BuildPlot(_next_id("plot-sym", used_plot_ids), mpt.x, mpt.y, p.radius_hu, None))
            plots_mirrored += 1

    new_plots.sort(key=lambda p: p.plot_id)

    # ------------------------------------------------------------------ 5. Manual props
    new_props: tuple[ManualProp, ...] = state.manual_props
    props_balanced = 0
    props_snapped = 0
    props_mirrored = 0

    if opts.include_manual_props and state.manual_props:
        prop_list: list[ManualProp] = []
        prop_pair_tol = min(1024.0, pair_tol)
        prop_axis_tol = min(192.0, axis_tol)
        if is_mirror_one:
            for pr in sorted(state.manual_props, key=lambda p: p.prop_id):
                pt = Point2D(pr.x, pr.y)
                side = _side_sign(pt, mode, source_base, target_base, source_faction, prop_axis_tol)
                if side == 0:
                    proj = clamp_symmetric(project_to_axis(pt, mode), half_w, half_h)
                    prop_list.append(replace(pr, x=proj.x, y=proj.y))
                    if _dist(pt, proj) > _SYMMETRY_TOL_HU:
                        props_snapped += 1
                        track_shift(pt, proj)
                elif side > 0:
                    clamped = clamp_symmetric(pt, half_w, half_h)
                    mpt = clamp_symmetric(transform_point(clamped, mode), half_w, half_h)
                    prop_list.append(replace(pr, x=clamped.x, y=clamped.y))
                    prop_list.append(
                        ManualProp(
                            prop_id=_next_id("prop-sym", used_prop_ids),
                            kind_id=pr.kind_id,
                            x=mpt.x,
                            y=mpt.y,
                            yaw_degrees=symmetric_yaw(pr.yaw_degrees, mode),
                            variant=pr.variant,
                            z_offset_hu=pr.z_offset_hu,
                        )
                    )
                    props_mirrored += 1
        else:
            by_kind: dict[str, list[ManualProp]] = {}
            for pr in sorted(state.manual_props, key=lambda p: p.prop_id):
                by_kind.setdefault(pr.kind_id, []).append(pr)
            for kind_props in by_kind.values():
                pm = _match_points_involution(
                    [p.prop_id for p in kind_props], [Point2D(p.x, p.y) for p in kind_props],
                    mode, axis_tol=prop_axis_tol, pair_tol=prop_pair_tol, min_pair_sep=_MIN_PROP_SEPARATION_HU,
                )
                for i, j in pm.pairs:
                    pa, pb = kind_props[i], kind_props[j]
                    p_a, p_b = Point2D(pa.x, pa.y), Point2D(pb.x, pb.y)
                    tb = transform_point(p_b, mode)
                    avg_a = clamp_symmetric(Point2D(0.5 * (p_a.x + tb.x), 0.5 * (p_a.y + tb.y)), half_w, half_h)
                    avg_b = clamp_symmetric(transform_point(avg_a, mode), half_w, half_h)
                    yaw_a, yaw_b = average_symmetric_yaw(pa.yaw_degrees, pb.yaw_degrees, mode)
                    avg_z = 0.5 * (pa.z_offset_hu + pb.z_offset_hu)
                    variant = pa.variant
                    if (
                        _dist(p_a, avg_a) > _SYMMETRY_TOL_HU
                        or _dist(p_b, avg_b) > _SYMMETRY_TOL_HU
                        or abs(pa.z_offset_hu - avg_z) > _SYMMETRY_TOL_HU
                        or pb.variant != variant
                    ):
                        props_balanced += 2
                        track_shift(p_a, avg_a)
                        track_shift(p_b, avg_b)
                    prop_list.append(ManualProp(pa.prop_id, pa.kind_id, avg_a.x, avg_a.y, yaw_a, variant, avg_z))
                    prop_list.append(ManualProp(pb.prop_id, pb.kind_id, avg_b.x, avg_b.y, yaw_b, variant, avg_z))
                for i in pm.axis_indices:
                    pr = kind_props[i]
                    pt = Point2D(pr.x, pr.y)
                    proj = clamp_symmetric(project_to_axis(pt, mode), half_w, half_h)
                    if _dist(pt, proj) > _SYMMETRY_TOL_HU:
                        props_snapped += 1
                        track_shift(pt, proj)
                    prop_list.append(replace(pr, x=proj.x, y=proj.y))
                for i in pm.unmatched_indices:
                    pr = kind_props[i]
                    pt = clamp_symmetric(Point2D(pr.x, pr.y), half_w, half_h)
                    mpt = clamp_symmetric(transform_point(pt, mode), half_w, half_h)
                    prop_list.append(replace(pr, x=pt.x, y=pt.y))
                    prop_list.append(
                        ManualProp(
                            prop_id=_next_id("prop-sym", used_prop_ids),
                            kind_id=pr.kind_id,
                            x=mpt.x,
                            y=mpt.y,
                            yaw_degrees=symmetric_yaw(pr.yaw_degrees, mode),
                            variant=pr.variant,
                            z_offset_hu=pr.z_offset_hu,
                        )
                    )
                    props_mirrored += 1
        prop_list.sort(key=lambda p: p.prop_id)
        new_props = tuple(prop_list)

    # ------------------------------------------------------------------ 6. Sculpt strokes
    new_strokes = state.terrain_settings.sculpt_strokes
    sculpts_balanced = 0
    sculpts_self_sym = 0
    sculpts_mirrored = 0

    if opts.include_sculpt_strokes and state.terrain_settings.sculpt_strokes:
        strokes = state.terrain_settings.sculpt_strokes
        out_strokes: list[SculptStroke] = []
        if is_mirror_one:
            for st in strokes:
                mid = _sample_polyline(st.points, 0.5)
                side = _side_sign(mid, mode, source_base, target_base, source_faction, max(st.radius_hu * 0.5, axis_tol))
                if side == 0 and all(axis_distance(p, mode) <= max(st.radius_hu * 0.5, axis_tol) for p in st.points):
                    proj_pts = tuple(clamp_symmetric(project_to_axis(p, mode), half_w, half_h) for p in st.points)
                    out_strokes.append(replace(st, points=proj_pts))
                    sculpts_self_sym += 1
                elif side >= 0:
                    clamped_pts = tuple(clamp_symmetric(p, half_w, half_h) for p in st.points)
                    mir_pts = tuple(transform_point(p, mode) for p in clamped_pts)
                    out_strokes.append(replace(st, points=clamped_pts))
                    out_strokes.append(replace(st, points=mir_pts))
                    sculpts_mirrored += 1
        else:
            sp, ss, su = _match_sculpt_strokes(strokes, mode, axis_tol)
            for i, j, rev in sp:
                sa, sb = strokes[i], strokes[j]
                pb = tuple(reversed(sb.points)) if rev else sb.points
                if len(sa.points) == 1 and len(pb) == 1:
                    tb = transform_point(pb[0], mode)
                    pa_new = (clamp_symmetric(Point2D(0.5 * (sa.points[0].x + tb.x), 0.5 * (sa.points[0].y + tb.y)), half_w, half_h),)
                    pb_new = (transform_point(pa_new[0], mode),)
                else:
                    pa_new, _, pb_new, _ = _symmetrize_paired_route_geometry(
                        sa.points, None, pb, None, mode, half_w, half_h, None, None
                    )
                avg_r = 0.5 * (sa.radius_hu + sb.radius_hu)
                avg_s = 0.5 * (sa.strength + sb.strength)
                if sa.target_height_hu is not None and sb.target_height_hu is not None:
                    avg_th: float | None = 0.5 * (sa.target_height_hu + sb.target_height_hu)
                else:
                    avg_th = sa.target_height_hu if sa.target_height_hu is not None else sb.target_height_hu
                shift = _curve_max_distance(sa.points, pa_new, samples=9)
                if shift > _SYMMETRY_TOL_HU or abs(sa.radius_hu - avg_r) > _SYMMETRY_TOL_HU or abs(sa.strength - avg_s) > _SYMMETRY_TOL_HU:
                    sculpts_balanced += 2
                    max_shift = max(max_shift, shift)
                out_strokes.append(SculptStroke(sa.kind, pa_new, avg_r, avg_s, avg_th))
                out_strokes.append(SculptStroke(sb.kind, pb_new, avg_r, avg_s, avg_th))
            for i, kind in ss:
                st = strokes[i]
                if kind == "axis":
                    new_pts = tuple(clamp_symmetric(project_to_axis(p, mode), half_w, half_h) for p in st.points)
                else:
                    new_pts, _ = _symmetrize_self_route_geometry(st.points, None, mode, half_w, half_h, None, None)
                shift = _curve_max_distance(st.points, new_pts, samples=9)
                if shift > _SYMMETRY_TOL_HU:
                    sculpts_self_sym += 1
                    max_shift = max(max_shift, shift)
                out_strokes.append(replace(st, points=new_pts))
            for i in su:
                st = strokes[i]
                clamped_pts = tuple(clamp_symmetric(p, half_w, half_h) for p in st.points)
                mir_pts = tuple(transform_point(p, mode) for p in clamped_pts)
                out_strokes.append(replace(st, points=clamped_pts))
                out_strokes.append(replace(st, points=mir_pts))
                sculpts_mirrored += 1
        new_strokes = tuple(out_strokes)

    # ------------------------------------------------------------------ 7. Walkability overrides
    new_overrides = state.terrain_settings.walkability_overrides
    overrides_fixed = 0

    if opts.include_walkability_overrides and state.terrain_settings.walkability_overrides:
        ov_out: list[tuple[float, float, bool]] = []
        if is_mirror_one:
            for x, y, w in state.terrain_settings.walkability_overrides:
                pt = Point2D(x, y)
                side = _side_sign(pt, mode, source_base, target_base, source_faction, axis_tol)
                if side == 0:
                    proj = clamp_symmetric(project_to_axis(pt, mode), half_w, half_h)
                    ov_out.append((proj.x, proj.y, bool(w)))
                    if _dist(pt, proj) > _SYMMETRY_TOL_HU:
                        overrides_fixed += 1
                elif side > 0:
                    clamped = clamp_symmetric(pt, half_w, half_h)
                    mpt = clamp_symmetric(transform_point(clamped, mode), half_w, half_h)
                    ov_out.append((clamped.x, clamped.y, bool(w)))
                    ov_out.append((mpt.x, mpt.y, bool(w)))
                    overrides_fixed += 1
        else:
            for flag in (True, False):
                group = [(idx, Point2D(x, y)) for idx, (x, y, w) in enumerate(state.terrain_settings.walkability_overrides) if w is flag]
                if not group:
                    continue
                om = _match_points_involution(
                    [str(i) for i, _ in group], [pt for _, pt in group],
                    mode, axis_tol=axis_tol, pair_tol=pair_tol, min_pair_sep=_MIN_OVERRIDE_SEPARATION_HU,
                )
                pts_g = [pt for _, pt in group]
                for i, j in om.pairs:
                    tj = transform_point(pts_g[j], mode)
                    avg_i = clamp_symmetric(Point2D(0.5 * (pts_g[i].x + tj.x), 0.5 * (pts_g[i].y + tj.y)), half_w, half_h)
                    avg_j = clamp_symmetric(transform_point(avg_i, mode), half_w, half_h)
                    if _dist(pts_g[i], avg_i) > _SYMMETRY_TOL_HU or _dist(pts_g[j], avg_j) > _SYMMETRY_TOL_HU:
                        overrides_fixed += 2
                    ov_out.append((avg_i.x, avg_i.y, flag))
                    ov_out.append((avg_j.x, avg_j.y, flag))
                for i in om.axis_indices:
                    proj = clamp_symmetric(project_to_axis(pts_g[i], mode), half_w, half_h)
                    if _dist(pts_g[i], proj) > _SYMMETRY_TOL_HU:
                        overrides_fixed += 1
                    ov_out.append((proj.x, proj.y, flag))
                for i in om.unmatched_indices:
                    pt = clamp_symmetric(pts_g[i], half_w, half_h)
                    mpt = clamp_symmetric(transform_point(pt, mode), half_w, half_h)
                    ov_out.append((pt.x, pt.y, flag))
                    ov_out.append((mpt.x, mpt.y, flag))
                    overrides_fixed += 1
        ov_out.sort(key=lambda item: (item[2], round(item[0], 3), round(item[1], 3)))
        new_overrides = tuple(ov_out)

    # ------------------------------------------------------------------ 8. Assemble & validate
    new_terrain_settings = replace(
        state.terrain_settings,
        sculpt_strokes=new_strokes,
        walkability_overrides=new_overrides,
    )
    candidate_state = replace(
        state,
        be_base=new_be,
        nf_base=new_nf,
        resources=new_resources,
        junctions=new_junctions,
        routes=tuple(new_routes),
        build_plots=tuple(new_plots),
        manual_props=new_props,
        terrain_settings=new_terrain_settings,
    )
    terrain_invalidated = generation_inputs(candidate_state) != generation_inputs(state)
    changed = terrain_invalidated or (candidate_state.manual_props != state.manual_props)

    if not changed:
        final_state = state
    else:
        final_state = ensure_valid(
            replace(candidate_state, terrain_result=None) if terrain_invalidated else candidate_state
        )

    after = measure_symmetry(final_state, mode, options=opts)
    report = SymmetryFixReport(
        mode=mode,
        strategy=opts.strategy,
        bases_adjusted=bases_adjusted,
        bases_added=bases_added,
        resources_balanced=res_bal,
        resources_snapped_axis=res_axis,
        resources_mirrored=res_mir,
        junctions_balanced=junc_bal,
        junctions_snapped_axis=junc_axis,
        junctions_mirrored=junc_mir,
        routes_balanced=routes_balanced,
        routes_self_symmetrized=routes_self_sym,
        routes_mirrored=routes_mirrored,
        plots_balanced=plots_balanced,
        plots_snapped_axis=plots_snapped,
        plots_mirrored=plots_mirrored,
        props_balanced=props_balanced,
        props_snapped_axis=props_snapped,
        props_mirrored=props_mirrored,
        sculpts_balanced=sculpts_balanced,
        sculpts_self_symmetrized=sculpts_self_sym,
        sculpts_mirrored=sculpts_mirrored,
        walkability_overrides_fixed=overrides_fixed,
        max_shift_hu=max_shift,
        warnings=tuple(warnings),
    )
    return SymmetryFixResult(
        state=final_state,
        report=report,
        before=before,
        after=after,
        changed=changed,
        terrain_invalidated=terrain_invalidated,
    )


def format_symmetry_report(report: SymmetryFixReport) -> str:
    """Human-readable single-line summary for UI status bar."""

    mode_label = {
        SymmetryMode.POINT_180: "180°",
        SymmetryMode.MIRROR_X: "Mirror X",
        SymmetryMode.MIRROR_Y: "Mirror Y",
        SymmetryMode.QUAD_XY: "4-Way (↔ X + ↕ Y)",
        SymmetryMode.OFF: "Auto",
    }[report.mode]
    parts: list[str] = []
    if report.bases_adjusted or report.bases_added:
        items = []
        if report.bases_adjusted:
            items.append(f"{report.bases_adjusted} balanced")
        if report.bases_added:
            items.append(f"{report.bases_added} mirrored")
        parts.append(f"bases ({', '.join(items)})")
    for label, bal, snap, mir in (
        ("resources", report.resources_balanced, report.resources_snapped_axis, report.resources_mirrored),
        ("junctions", report.junctions_balanced, report.junctions_snapped_axis, report.junctions_mirrored),
        ("routes", report.routes_balanced, report.routes_self_symmetrized, report.routes_mirrored),
        ("plots", report.plots_balanced, report.plots_snapped_axis, report.plots_mirrored),
        ("props", report.props_balanced, report.props_snapped_axis, report.props_mirrored),
        ("sculpts", report.sculpts_balanced, report.sculpts_self_symmetrized, report.sculpts_mirrored),
    ):
        sub = []
        if bal:
            sub.append(f"{bal} balanced")
        if snap:
            sub.append(f"{snap} center" if label != "routes" else f"{snap} centered")
        if mir:
            sub.append(f"{mir} mirrored")
        if sub:
            parts.append(f"{label} ({', '.join(sub)})")
    if report.walkability_overrides_fixed:
        parts.append(f"{report.walkability_overrides_fixed} walkability overrides")
    summary = ", ".join(parts) if parts else "layout aligned"
    shift_str = f" · max shift {report.max_shift_hu:.0f} HU" if report.max_shift_hu > 0.5 else ""
    warn_str = f" · Warning: {report.warnings[0]}" if report.warnings else ""
    return f"Fixed {mode_label} symmetry: {summary}{shift_str}. Ctrl+Z to undo.{warn_str}"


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

    from .commands import RouteAttachment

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


__all__ = [
    "SymmetryFixOptions",
    "SymmetryFixReport",
    "SymmetryFixResult",
    "SymmetryMeasurement",
    "SymmetryMode",
    "SymmetryStrategy",
    "average_symmetric_yaw",
    "axis_distance",
    "clamp_symmetric",
    "evaluate_catmull_rom",
    "find_symmetric_route",
    "fix_symmetry",
    "format_symmetry_report",
    "is_self_symmetric_polyline",
    "measure_symmetry",
    "mirror_route_connection",
    "project_to_axis",
    "resolve_symmetry_mode",
    "symmetric_point",
    "symmetric_yaw",
    "transform_point",
]
