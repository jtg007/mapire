"""Pure-core deterministic 3D chalk geometry & classification kernels (Etappe 3A).

Douglas-Peucker simplification, uniform 3D polyline resampling, transverse slope
``valley_side`` probing (1:1 compatible with ``fortified_parapet_line``), 2D convex hull
region extraction (1:1 compatible with ``cleared_build_yard``), and stroke classification.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import math
from typing import Callable, Literal, Sequence

import numpy as np

ChalkStrokeKind = Literal["line", "region"]
ValleySide = Literal["left", "right", "flat"]
Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]
AABB6 = tuple[float, float, float, float, float, float]
GroundSampler = Callable[[float, float], float]

MIN_CHALK_BRUSH_RADIUS_HU: float = 96.0
MAX_CHALK_BRUSH_RADIUS_HU: float = 512.0
DEFAULT_CHALK_BRUSH_RADIUS_HU: float = 192.0


def clamp_chalk_brush_radius(radius_hu: float) -> float:
    return max(MIN_CHALK_BRUSH_RADIUS_HU, min(MAX_CHALK_BRUSH_RADIUS_HU, float(radius_hu)))


def polyline_length_xy(pts: Sequence[Vec3]) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


def _point_segment_dist_xy(p: Vec3, a: Vec3, b: Vec3) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2))
    return math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))


def simplify_polyline_xy(pts: Sequence[Vec3], epsilon_hu: float) -> list[Vec3]:
    """Deterministic Douglas-Peucker simplification in XY preserving exact Z coordinates."""

    n = len(pts)
    if n <= 2 or epsilon_hu <= 0.0:
        return list(pts)
    keep = [False] * n
    keep[0] = keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]
    eps = float(epsilon_hu)
    while stack:
        lo, hi = stack.pop()
        if hi - lo <= 1:
            continue
        max_d, max_i = -1.0, lo
        a, b = pts[lo], pts[hi]
        for i in range(lo + 1, hi):
            d = _point_segment_dist_xy(pts[i], a, b)
            if d > max_d:
                max_d, max_i = d, i
        if max_d > eps:
            keep[max_i] = True
            stack.append((lo, max_i))
            stack.append((max_i, hi))
    return [pts[i] for i in range(n) if keep[i]]


def resample_polyline_3d(
    pts: Sequence[Vec3],
    *,
    step_hu: float = 192.0,
    sample_z: GroundSampler | None = None,
) -> tuple[Vec3, ...]:
    """Resample a 3D polyline cleanly at near-uniform XY spacing preserving endpoints."""

    if len(pts) <= 1:
        return tuple(pts)
    clean: list[Vec3] = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) >= 2.0:
            clean.append(p)
    if len(clean) < 2:
        p0, p1 = pts[0], pts[-1]
        return (p0, p1) if p0 != p1 else (p0, (p0[0] + 64.0, p0[1], p0[2]))

    total_len = polyline_length_xy(clean)
    if total_len <= 1e-3:
        return (clean[0], clean[-1])

    target_step = max(64.0, float(step_hu))
    n_seg = max(1, min(64, int(round(total_len / target_step))))
    spacing = total_len / n_seg

    out: list[Vec3] = [clean[0]]
    seg_idx, accum = 0, 0.0
    for k in range(1, n_seg):
        target_d = k * spacing
        while seg_idx + 1 < len(clean):
            a, b = clean[seg_idx], clean[seg_idx + 1]
            sl = math.hypot(b[0] - a[0], b[1] - a[1])
            if accum + sl >= target_d or seg_idx + 2 >= len(clean):
                frac = 0.0 if sl <= 1e-9 else max(0.0, min(1.0, (target_d - accum) / sl))
                x = a[0] + (b[0] - a[0]) * frac
                y = a[1] + (b[1] - a[1]) * frac
                z = float(sample_z(x, y)) if sample_z is not None else (a[2] + (b[2] - a[2]) * frac)
                out.append((x, y, z))
                break
            accum += sl
            seg_idx += 1
    end_p = clean[-1]
    if sample_z is not None:
        out[0] = (out[0][0], out[0][1], float(sample_z(out[0][0], out[0][1])))
        end_p = (end_p[0], end_p[1], float(sample_z(end_p[0], end_p[1])))
    out.append(end_p)
    return tuple(out)


def detect_valley_side(
    centerline_hu: Sequence[Vec3],
    sample_z: GroundSampler | None,
    *,
    probe_dist_hu: float = 192.0,
    flat_threshold_hu: float = 12.0,
) -> ValleySide:
    """Detect downhill ``left`` / ``right`` / ``flat`` side matching ``fortified_parapet_line``."""

    if sample_z is None or len(centerline_hu) < 2:
        return "flat"
    probe = max(48.0, float(probe_dist_hu))
    weighted_diff = 0.0
    total_w = 0.0
    for a, b in zip(centerline_hu, centerline_hu[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        seg_len = math.hypot(dx, dy)
        if seg_len < 1.0:
            continue
        lx, ly = -dy / seg_len, dx / seg_len
        mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
        z_left = float(sample_z(mx + lx * probe, my + ly * probe))
        z_right = float(sample_z(mx - lx * probe, my - ly * probe))
        weighted_diff += (z_right - z_left) * seg_len
        total_w += seg_len
    if total_w <= 1e-6:
        return "flat"
    mean_diff = weighted_diff / total_w
    if abs(mean_diff) < float(flat_threshold_hu):
        return "flat"
    return "left" if mean_diff > 0.0 else "right"


def convex_hull_2d(points_xy: Sequence[Vec2]) -> tuple[Vec2, ...]:
    """Deterministic Andrew's monotone-chain 2D convex hull in CCW order."""

    pts = sorted({(round(float(x), 3), round(float(y), 3)) for x, y in points_xy})
    if len(pts) <= 2:
        return tuple(pts)

    def _cross(o: Vec2, a: Vec2, b: Vec2) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[Vec2] = []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[Vec2] = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return tuple(lower[:-1] + upper[:-1])


def _simplify_closed_polygon(poly: Sequence[Vec2], *, max_vertices: int = 20) -> tuple[Vec2, ...]:
    pts = list(poly)
    while len(pts) > max_vertices:
        best_i, best_area, n = 0, float("inf"), len(pts)
        for i in range(n):
            a, b, c = pts[(i - 1) % n], pts[i], pts[(i + 1) % n]
            area = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
            if area < best_area:
                best_area, best_i = area, i
        pts.pop(best_i)
    return tuple(pts)


def build_region_polygon_from_strokes(
    strokes: Sequence[tuple[Sequence[Vec3], float]],
    *,
    stamp_sides: int = 8,
    max_vertices: int = 20,
) -> tuple[Vec2, ...]:
    """Expand sampled brush strokes by their radius and return a clean CCW 2D outline polygon."""

    sides = max(6, int(stamp_sides))
    cos_sin = [(math.cos(2.0 * math.pi * k / sides), math.sin(2.0 * math.pi * k / sides)) for k in range(sides)]
    cloud: list[Vec2] = []
    for pts, radius in strokes:
        rad = clamp_chalk_brush_radius(radius)
        if not pts:
            continue
        last_xy: Vec2 | None = None
        min_step = max(16.0, rad * 0.25)
        for idx, p in enumerate(pts):
            if last_xy is not None and idx + 1 < len(pts):
                if math.hypot(p[0] - last_xy[0], p[1] - last_xy[1]) < min_step:
                    continue
            last_xy = (p[0], p[1])
            for ca, sa in cos_sin:
                cloud.append((p[0] + ca * rad, p[1] + sa * rad))
    return _simplify_closed_polygon(convex_hull_2d(cloud), max_vertices=max_vertices)


def classify_stroke_kind(
    raw_points_hu: Sequence[Vec3],
    brush_radius_hu: float,
    *,
    force_kind: Literal["auto", "line", "region"] = "auto",
) -> ChalkStrokeKind:
    """Deterministically classify a 3D chalk stroke as ``line`` or ``region``."""

    if force_kind in ("line", "region"):
        return force_kind
    rad = clamp_chalk_brush_radius(brush_radius_hu)
    if len(raw_points_hu) < 2:
        return "region"
    arc_len = polyline_length_xy(raw_points_hu)
    if arc_len < rad * 1.5:
        return "region"

    arr = np.asarray([[p[0], p[1]] for p in raw_points_hu], dtype=np.float64)
    centered = arr - arr.mean(axis=0, keepdims=True)
    cov = centered.T @ centered / max(1, len(arr))
    _eigvals, eigvecs = np.linalg.eigh(cov)
    proj = centered @ eigvecs
    minor_span = float(proj[:, 0].max() - proj[:, 0].min())
    major_span = float(proj[:, 1].max() - proj[:, 1].min())

    if major_span <= rad * 1.6:
        return "region"
    end_to_end = math.hypot(raw_points_hu[-1][0] - raw_points_hu[0][0], raw_points_hu[-1][1] - raw_points_hu[0][1])
    if end_to_end <= max(rad * 1.8, 0.28 * arc_len) and minor_span >= rad * 0.75:
        return "region"
    if (arc_len / max(1.0, major_span)) >= 2.05 and minor_span >= rad * 0.75:
        return "region"
    return "line"


def compute_stroke_bounds(points_3d: Sequence[Vec3], region_poly: Sequence[Vec2], brush_radius_hu: float) -> AABB6:
    zs = [p[2] for p in points_3d] if points_3d else [0.0]
    if region_poly:
        xs, ys, pad_xy = [p[0] for p in region_poly], [p[1] for p in region_poly], 0.0
    else:
        xs = [p[0] for p in points_3d] if points_3d else [0.0]
        ys = [p[1] for p in points_3d] if points_3d else [0.0]
        pad_xy = clamp_chalk_brush_radius(brush_radius_hu)
    return (min(xs) - pad_xy, min(ys) - pad_xy, min(zs) - 16.0, max(xs) + pad_xy, max(ys) + pad_xy, max(zs) + 96.0)


def strokes_overlap_xy(
    bounds_a: AABB6,
    pts_a: Sequence[Vec3],
    rad_a: float,
    bounds_b: AABB6,
    pts_b: Sequence[Vec3],
    rad_b: float,
    *,
    margin_hu: float = 48.0,
) -> bool:
    """Return True when two 3D brush trails overlap within their combined brush radii in XY."""
    if bounds_a[0] > bounds_b[3] + margin_hu or bounds_a[3] < bounds_b[0] - margin_hu:
        return False
    if bounds_a[1] > bounds_b[4] + margin_hu or bounds_a[4] < bounds_b[1] - margin_hu:
        return False
    thresh2 = (rad_a + rad_b + margin_hu) ** 2
    sa = pts_a[:: max(1, len(pts_a) // 32)]
    sb = pts_b[:: max(1, len(pts_b) // 32)]
    return any((pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2 <= thresh2 for pa in sa for pb in sb)


def partition_chalk_batch_ops(
    operations: Sequence[Any],
    consume_chalk_annotations: bool | Sequence[str] | None = False,
) -> tuple[list[Any], bool | list[str], int]:
    """Split ``clear_chalk_annotations`` ops out of a scene batch and merge selectors."""
    scene_ops: list[Any] = []
    consume_all = consume_chalk_annotations is True
    tokens: list[str] = []
    if isinstance(consume_chalk_annotations, (list, tuple, set)):
        tokens.extend(str(s).strip() for s in consume_chalk_annotations if str(s).strip())
    elif isinstance(consume_chalk_annotations, str) and consume_chalk_annotations.strip():
        if consume_chalk_annotations.strip().lower() in ("all", "true", "*"):
            consume_all = True
        else:
            tokens.append(consume_chalk_annotations.strip())
    clear_count = 0
    for raw in operations:
        if isinstance(raw, dict) or hasattr(raw, "get"):
            op_name = str(raw.get("op") or raw.get("type") or "").strip().lower()
            if op_name == "clear_chalk_annotations":
                clear_count += 1
                sel = raw.get("ids") or raw.get("annotation_ids") or raw.get("colors") or raw.get("selector")
                if sel is None or sel is True:
                    consume_all = True
                elif isinstance(sel, str) and sel.strip():
                    if sel.strip().lower() in ("all", "true", "*"):
                        consume_all = True
                    else:
                        tokens.append(sel.strip())
                elif isinstance(sel, (list, tuple, set)):
                    tokens.extend(str(s).strip() for s in sel if str(s).strip())
                continue
        scene_ops.append(raw)
    eff_selector: bool | list[str] = True if consume_all else list(dict.fromkeys(tokens))
    return scene_ops, eff_selector, clear_count


__all__ = [
    "AABB6",
    "ChalkStrokeKind",
    "DEFAULT_CHALK_BRUSH_RADIUS_HU",
    "GroundSampler",
    "MAX_CHALK_BRUSH_RADIUS_HU",
    "MIN_CHALK_BRUSH_RADIUS_HU",
    "ValleySide",
    "Vec2",
    "Vec3",
    "build_region_polygon_from_strokes",
    "clamp_chalk_brush_radius",
    "classify_stroke_kind",
    "compute_stroke_bounds",
    "convex_hull_2d",
    "detect_valley_side",
    "partition_chalk_batch_ops",
    "polyline_length_xy",
    "resample_polyline_3d",
    "simplify_polyline_xy",
    "strokes_overlap_xy",
]
