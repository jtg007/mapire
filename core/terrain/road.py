"""Graph-to-Road POC 1: shape a road surface from a layout route (read-only research prototype).

Scope: a single pure operator maps one existing ``Route`` polyline to a
controlled road surface inside a ``HeightField``.  There are no persistent
road records, no schema change, no commands and no GUI.  The route,
its endpoints and its typed graph references are treated as read-only;
only terrain heights change.

Method (own implementation, no external code):

- distance to the route polyline (point-segment minimum, as in
  ``core/terrain/canyon.py``),
- hard capping at the endpoint normal planes (no semicircular overhang),
- three mask zones: road core (1.0), cosine shoulder falloff, untouched
  landscape (0.0),
- longitudinal profile: terrain heights sampled along the arc length,
  smoothed with an HU-based Gaussian kernel with clamped edge handling
  (start/end heights are preserved, not pulled toward zero),
- pure blending: ``H_new = H_old * (1 - m) + H_road * m``.

Limits: capping is geometric only.  Without base/junction connection
logic no seamless height join at the caps can be guaranteed; the step
at the cap edge is measured, not hidden.  A passed ``max_grade``
check is a geometric measurement, never a vehicle-traversability proof.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..errors import CoreError
from ..layout import EndpointKind, Junction, Point2D, Route
from .heightfield import GridSampling, HeightField
from .noise import smooth_value_noise


class RoadError(CoreError, ValueError):
    """Raised when a road-shaping input or profile is structurally invalid."""

    def __init__(self, code: str, message: str, path: str = "road") -> None:
        self.code = code
        self.message = message
        self.path = path
        super().__init__(f"{path}: {message} ({code})")


@dataclass(frozen=True)
class RoadProfile:
    """Parameters for the first road-shaping prototype.

    ``Route.width_hu`` remains the authoritative road width; only
    ``width_override_hu`` (default ``None``) may replace it, explicitly as
    a test aid.  ``profile_sigma_hu`` is an HU-based Gaussian smoothing
    width tied to arc length, independent of station-sample density.
    ``max_grade_degrees`` is a free test parameter for reporting only;
    it never reshapes the profile and proves no vehicle traversability.
    """

    shoulder_width_hu: float
    profile_sigma_hu: float
    max_grade_degrees: float | None = None
    width_override_hu: float | None = None


@dataclass(frozen=True)
class GradeViolation:
    """One longitudinal-profile segment steeper than the test threshold."""

    station_hu: float
    grade_degrees: float


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_profile(profile: RoadProfile) -> None:
    if not isinstance(profile, RoadProfile):
        raise RoadError("invalid_profile", "expected a RoadProfile", "road.profile")
    if not _is_finite_number(profile.shoulder_width_hu) or float(profile.shoulder_width_hu) < 0:
        raise RoadError(
            "invalid_shoulder_width",
            "shoulder_width_hu must be a finite number >= 0",
            "road.profile.shoulder_width_hu",
        )
    if not _is_finite_number(profile.profile_sigma_hu) or float(profile.profile_sigma_hu) <= 0:
        raise RoadError(
            "invalid_sigma",
            "profile_sigma_hu must be a finite number > 0",
            "road.profile.profile_sigma_hu",
        )
    if profile.max_grade_degrees is not None and (
        not _is_finite_number(profile.max_grade_degrees) or float(profile.max_grade_degrees) < 0
    ):
        raise RoadError(
            "invalid_grade_threshold",
            "max_grade_degrees must be a finite number >= 0 or None",
            "road.profile.max_grade_degrees",
        )
    if profile.width_override_hu is not None and (
        not _is_finite_number(profile.width_override_hu) or float(profile.width_override_hu) <= 0
    ):
        raise RoadError(
            "invalid_road_width",
            "width_override_hu must be a finite number > 0 or None",
            "road.profile.width_override_hu",
        )


def _route_points(route: Route) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(route, Route):
        raise RoadError("invalid_route", "expected a Route", "road.route")
    if not isinstance(route.points, (tuple, list)) or len(route.points) < 2:
        raise RoadError("degenerate_route", "route needs at least two points", "road.route.points")
    xs: list[float] = []
    ys: list[float] = []
    for point in route.points:
        if not isinstance(point, Point2D) or not _is_finite_number(point.x) or not _is_finite_number(point.y):
            raise RoadError("non_finite_value", "route points must be finite Point2D values", "road.route.points")
        xs.append(float(point.x))
        ys.append(float(point.y))
    return np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64)


def _segments(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, ...]:
    start_x, start_y = xs[:-1], ys[:-1]
    delta_x, delta_y = xs[1:] - xs[:-1], ys[1:] - ys[:-1]
    length_squared = delta_x * delta_x + delta_y * delta_y
    valid = length_squared > 0.0
    if not bool(valid.any()):
        raise RoadError("degenerate_route", "route has no non-zero-length segment", "road.route.points")
    return start_x, start_y, delta_x, delta_y, length_squared, valid


def _world_grid(field: HeightField) -> tuple[np.ndarray, np.ndarray]:
    grid_x = np.linspace(-field.world_width_hu / 2.0, field.world_width_hu / 2.0, field.grid_width)
    grid_y = np.linspace(-field.world_height_hu / 2.0, field.world_height_hu / 2.0, field.grid_height)
    return np.meshgrid(grid_x, grid_y)


def _distance_and_station(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return per-cell (distance, arc-length station) plus total length."""

    start_x, start_y, delta_x, delta_y, length_squared, valid = _segments(xs, ys)
    lengths = np.sqrt(length_squared)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    best_distance = np.full(grid_x.shape, np.inf, dtype=np.float64)
    best_station = np.zeros(grid_x.shape, dtype=np.float64)
    for index in range(len(lengths)):
        if not bool(valid[index]):
            continue
        parameter = ((grid_x - start_x[index]) * delta_x[index] + (grid_y - start_y[index]) * delta_y[index]) / length_squared[index]
        clamped = np.clip(parameter, 0.0, 1.0)
        distance = np.hypot(grid_x - (start_x[index] + clamped * delta_x[index]), grid_y - (start_y[index] + clamped * delta_y[index]))
        closer = distance < best_distance
        best_distance = np.where(closer, distance, best_distance)
        best_station = np.where(closer, cumulative[index] + clamped * lengths[index], best_station)
    return best_distance, best_station, float(cumulative[-1])


def _apply_end_caps(
    mask: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
) -> np.ndarray:
    """Zero mask cells beyond the endpoint normal planes (true capping).

    A plain point-segment distance leaves semicircular overhangs past the
    route ends.  A cell past the start (end) point along the first (last)
    segment direction is outside the road domain even when it is close to
    the endpoint.
    """

    _, _, delta_x, delta_y, _, valid = _segments(xs, ys)
    lengths = np.sqrt(delta_x * delta_x + delta_y * delta_y)
    first = int(np.argmax(valid))
    last = int(len(valid) - 1 - np.argmax(valid[::-1]))
    first_dir_x, first_dir_y = delta_x[first] / lengths[first], delta_y[first] / lengths[first]
    last_dir_x, last_dir_y = delta_x[last] / lengths[last], delta_y[last] / lengths[last]
    beyond_start = (grid_x - xs[0]) * first_dir_x + (grid_y - ys[0]) * first_dir_y < 0.0
    beyond_end = (grid_x - xs[-1]) * last_dir_x + (grid_y - ys[-1]) * last_dir_y > 0.0
    return np.where(beyond_start | beyond_end, 0.0, mask)


def road_mask(field: HeightField, route: Route, profile: RoadProfile) -> np.ndarray:
    """Return the deterministic blend mask (1 core, cosine shoulder, 0 outside)."""

    if not isinstance(field, HeightField):
        raise RoadError("invalid_heightfield", "expected a HeightField", "road.heightfield")
    _validate_profile(profile)
    xs, ys = _route_points(route)
    width = float(profile.width_override_hu) if profile.width_override_hu is not None else float(route.width_hu)
    if not math.isfinite(width) or width <= 0:
        raise RoadError("invalid_road_width", "effective road width must be a finite number > 0", "road.route.width_hu")
    shoulder = float(profile.shoulder_width_hu)
    grid_x, grid_y = _world_grid(field)
    distance, _, _ = _distance_and_station(grid_x, grid_y, xs, ys)
    half_width = width / 2.0
    if shoulder == 0.0:
        mask = np.where(distance <= half_width, 1.0, 0.0)
    else:
        relative = (distance - half_width) / shoulder
        falloff = 0.5 * (1.0 + np.cos(np.pi * np.clip(relative, 0.0, 1.0)))
        mask = np.where(distance <= half_width, 1.0, np.where(np.isfinite(distance), falloff, 0.0))
        mask = np.where(distance > half_width + shoulder, 0.0, mask)
    return _apply_end_caps(mask, grid_x, grid_y, xs, ys)


def _clamp_to_bounds(field: HeightField, x: float, y: float) -> tuple[float, float]:
    half_w, half_h = field.world_width_hu / 2.0, field.world_height_hu / 2.0
    return (min(max(x, -half_w), half_w), min(max(y, -half_h), half_h))


def longitudinal_profile(
    field: HeightField,
    route: Route,
    profile: RoadProfile,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(stations_hu, heights_hu)`` sampled and HU-smoothed along the route.

    Stations use arc length in HU with a spacing of half the smallest grid
    step, so the smoothing width ``profile_sigma_hu`` does not depend on
    grid resolution.  Gaussian weights use HU distances; clamped edge
    extension preserves the start/end heights instead of sagging.
    """

    if not isinstance(field, HeightField):
        raise RoadError("invalid_heightfield", "expected a HeightField", "road.heightfield")
    _validate_profile(profile)
    xs, ys = _route_points(route)
    _, _, delta_x, delta_y, length_squared, valid = _segments(xs, ys)
    lengths = np.sqrt(length_squared)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    total = float(cumulative[-1])
    step_x = field.world_width_hu / (field.grid_width - 1)
    step_y = field.world_height_hu / (field.grid_height - 1)
    spacing = min(step_x, step_y) / 2.0
    count = max(2, int(math.ceil(total / spacing)) + 1)
    stations = np.linspace(0.0, total, count)
    actual_spacing = total / (count - 1) if count > 1 else total
    sample_x = np.zeros(count, dtype=np.float64)
    sample_y = np.zeros(count, dtype=np.float64)
    for index in range(len(lengths)):
        if not bool(valid[index]):
            continue
        in_segment = (stations >= cumulative[index]) & (stations <= cumulative[index + 1])
        if lengths[index] > 0.0:
            local = (stations[in_segment] - cumulative[index]) / lengths[index]
        else:
            local = np.zeros_like(stations[in_segment])
        sample_x[in_segment] = xs[index] + local * delta_x[index]
        sample_y[in_segment] = ys[index] + local * delta_y[index]
    heights = np.array(
        [field.sample_world(*_clamp_to_bounds(field, float(x), float(y))) for x, y in zip(sample_x, sample_y)],
        dtype=np.float64,
    )
    sigma = float(profile.profile_sigma_hu)
    sigma_samples = sigma / actual_spacing if actual_spacing > 0 else float("inf")
    radius = int(math.ceil(3.0 * sigma_samples))
    if radius <= 0:
        return stations, heights
    offsets = np.arange(-radius, radius + 1, dtype=np.float64) * actual_spacing
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights /= weights.sum()
    padded = np.concatenate(
        (np.full(radius, heights[0]), heights, np.full(radius, heights[-1]))
    )
    kernel = np.convolve(padded, weights, mode="valid")
    # ``valid`` convolution over the padded array yields exactly ``count`` values.
    smoothed = kernel[:count] if kernel.shape[0] >= count else np.resize(kernel, count)
    return stations, smoothed


def road_surface_height(
    field: HeightField,
    route: Route,
    profile: RoadProfile,
) -> np.ndarray:
    """Return the per-cell target road height raster (profile at each cell station)."""

    stations, heights = longitudinal_profile(field, route, profile)
    grid_x, grid_y = _world_grid(field)
    xs, ys = _route_points(route)
    _, cell_station, _ = _distance_and_station(grid_x, grid_y, xs, ys)
    return np.interp(cell_station, stations, heights).astype(np.float64)


def find_grade_violations(
    stations_hu: np.ndarray,
    heights_hu: np.ndarray,
    max_grade_degrees: float,
) -> tuple[GradeViolation, ...]:
    """Report smoothed-profile segments steeper than the test threshold.

    Pure reporting: the profile is never reshaped here, and a clean result
    proves no vehicle traversability.
    """

    if not _is_finite_number(max_grade_degrees) or float(max_grade_degrees) < 0:
        raise RoadError(
            "invalid_grade_threshold",
            "max_grade_degrees must be a finite number >= 0",
            "road.max_grade_degrees",
        )
    stations = np.asarray(stations_hu, dtype=np.float64)
    heights = np.asarray(heights_hu, dtype=np.float64)
    if stations.ndim != 1 or heights.ndim != 1 or stations.shape != heights.shape or stations.shape[0] < 2:
        raise RoadError("invalid_profile", "stations and heights must be matching 1-D arrays of length >= 2", "road.profile_curve")
    if not np.isfinite(stations).all() or not np.isfinite(heights).all():
        raise RoadError("non_finite_value", "profile curve must be finite", "road.profile_curve")
    if bool((np.diff(stations) <= 0.0).any()):
        raise RoadError("invalid_profile", "stations must be strictly increasing", "road.profile_curve")
    violations: list[GradeViolation] = []
    threshold = float(max_grade_degrees)
    for before, after, height_before, height_after in zip(stations[:-1], stations[1:], heights[:-1], heights[1:]):
        grade = math.degrees(math.atan(abs(float(height_after) - float(height_before)) / float(after - before)))
        if grade > threshold:
            violations.append(GradeViolation(station_hu=float(after), grade_degrees=float(grade)))
    return tuple(violations)


def apply_road(field: HeightField, route: Route, profile: RoadProfile) -> HeightField:
    """Shape the road surface into a copy of ``field`` and return it.

    The input ``HeightField`` is never mutated.  Route endpoints and graph
    references are read-only.  Cells outside the capped influence area keep
    their exact original heights.
    """

    if not isinstance(field, HeightField):
        raise RoadError("invalid_heightfield", "expected a HeightField", "road.heightfield")
    mask = road_mask(field, route, profile)
    target = road_surface_height(field, route, profile)
    blended = field.values * (1.0 - mask) + target * mask
    return HeightField(
        values=blended,
        world_width_hu=field.world_width_hu,
        world_height_hu=field.world_height_hu,
    )


def _quintic_smoothstep(t: np.ndarray) -> np.ndarray:
    c = np.clip(t, 0.0, 1.0)
    return c * c * c * (c * (6.0 * c - 15.0) + 10.0)


def effective_endpoint_radii(
    total_len: float,
    r_start: float = 0.0,
    r_end: float = 0.0,
) -> tuple[float, float]:
    """Return effective flat start/end radii along a route of length ``total_len``.

    Within ``[0, r_start]`` and ``[total_len - r_end, total_len]`` the route stays flat on
    its endpoint elevation so ramps begin at the outer rim of each node plateau.
    When ``r_start + r_end >= total_len`` on very short segments, both radii are scaled down
    proportionally so a positive, division-safe transition span remains.
    """

    length = float(total_len)
    rs = max(0.0, float(r_start))
    re = max(0.0, float(r_end))
    if length <= 1e-6 or (rs <= 0.0 and re <= 0.0):
        return 0.0, 0.0
    if rs + re < length - 1e-6:
        return rs, re
    scale = (0.80 * length) / (rs + re)
    return rs * scale, re * scale


def route_elevation_progress(
    stations: np.ndarray,
    total_len: float,
    r_start: float = 0.0,
    r_end: float = 0.0,
) -> np.ndarray:
    """Normalized ``[0, 1]`` elevation transition progress along ``stations``.

    Strictly ``0.0`` inside ``[0, r_start]``, strictly ``1.0`` inside
    ``[total_len - r_end, total_len]``, and linear ``0 -> 1`` between the two node rims
    (with a division-safe proportional fallback when ``r_start + r_end >= total_len``).
    """

    s = np.asarray(stations, dtype=np.float64)
    length = float(total_len)
    if length <= 1e-6:
        return np.zeros_like(s, dtype=np.float64)
    rs, re = effective_endpoint_radii(length, r_start, r_end)
    span = max(length - rs - re, 1e-6)
    return np.clip((s - rs) / span, 0.0, 1.0)


def _sample_grid_bilinear(
    heights: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
) -> np.ndarray:
    rows, cols = heights.shape
    half_w = world_width_hu / 2.0
    half_h = world_height_hu / 2.0
    gx = np.clip((xs + half_w) / max(world_width_hu, 1e-9) * (cols - 1), 0.0, cols - 1.0)
    gy = np.clip((ys + half_h) / max(world_height_hu, 1e-9) * (rows - 1), 0.0, rows - 1.0)
    x0 = np.floor(gx).astype(np.intp)
    y0 = np.floor(gy).astype(np.intp)
    x1 = np.minimum(x0 + 1, cols - 1)
    y1 = np.minimum(y0 + 1, rows - 1)
    fx = gx - x0
    fy = gy - y0
    return (
        (1.0 - fy) * ((1.0 - fx) * heights[y0, x0] + fx * heights[y0, x1])
        + fy * ((1.0 - fx) * heights[y1, x0] + fx * heights[y1, x1])
    )


def _route_polyline_with_endpoints(
    route: Route,
    endpoint_points: dict[tuple[EndpointKind, str], Point2D] | None,
) -> tuple[Point2D, ...]:
    pts = list(route.points)
    if endpoint_points is not None:
        if route.start_endpoint is not None:
            ep = endpoint_points.get((route.start_endpoint.kind, route.start_endpoint.node_id))
            if ep is not None and math.hypot(ep.x - pts[0].x, ep.y - pts[0].y) > 1e-3:
                pts.insert(0, ep)
        if route.end_endpoint is not None:
            ep = endpoint_points.get((route.end_endpoint.kind, route.end_endpoint.node_id))
            if ep is not None and math.hypot(ep.x - pts[-1].x, ep.y - pts[-1].y) > 1e-3:
                pts.append(ep)
    return tuple(pts)


def _smooth_1d_clamped(values: np.ndarray, sigma_samples: float) -> np.ndarray:
    n = int(values.shape[0])
    if n < 3 or sigma_samples <= 0.15:
        return values.copy()
    radius = int(math.ceil(3.0 * sigma_samples))
    if radius <= 0:
        return values.copy()
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma_samples) ** 2)
    kernel /= kernel.sum()
    padded = np.concatenate((np.full(radius, values[0]), values, np.full(radius, values[-1])))
    return np.convolve(padded, kernel, mode="valid")[:n]


def _lipschitz_grade_profile(
    stations: np.ndarray,
    z_raw: np.ndarray,
    z0: float,
    z1: float,
    max_slope_deg: float,
    *,
    r_start: float = 0.0,
    r_end: float = 0.0,
) -> np.ndarray:
    """Reversal-symmetric longitudinal height profile clamped to ``max_slope_deg``."""

    n = int(stations.shape[0])
    total = float(stations[-1] - stations[0])
    if n < 2 or total <= 1e-6:
        return np.full(n, 0.5 * (z0 + z1), dtype=np.float64)

    rs, re = effective_endpoint_radii(total, r_start, r_end)
    if rs > 0.0 or re > 0.0:
        s0 = float(stations[0])
        rel_s = stations - s0
        i0 = int(np.searchsorted(rel_s, rs, side="right")) - 1
        i0 = max(0, min(i0, n - 2))
        i1 = int(np.searchsorted(rel_s, total - re, side="left"))
        i1 = max(i0 + 1, min(i1, n - 1))
        out = np.empty(n, dtype=np.float64)
        out[: i0 + 1] = z0
        out[i1:] = z1
        if i1 > i0 + 1:
            inner_s = rel_s[i0 : i1 + 1] - rel_s[i0]
            out[i0 : i1 + 1] = _lipschitz_grade_profile(
                inner_s,
                z_raw[i0 : i1 + 1],
                z0,
                z1,
                max_slope_deg,
            )
        return out

    ds = total / (n - 1)
    g_limit = math.tan(math.radians(max(1.0, min(60.0, float(max_slope_deg)))))
    g_eff = max(g_limit, abs(z1 - z0) / max(0.90 * total, 1.0))
    max_step = g_eff * ds

    lo = np.maximum(z0 - g_eff * stations, z1 - g_eff * (total - stations))
    hi = np.minimum(z0 + g_eff * stations, z1 + g_eff * (total - stations))
    z = np.clip(z_raw.astype(np.float64, copy=True), lo, hi)
    z[0] = z0
    z[-1] = z1

    z_up = z.copy()
    for i in range(1, n):
        if z_up[i] > z_up[i - 1] + max_step:
            z_up[i] = z_up[i - 1] + max_step
    for i in range(n - 2, -1, -1):
        if z_up[i] > z_up[i + 1] + max_step:
            z_up[i] = z_up[i + 1] + max_step

    z_dn = z.copy()
    for i in range(1, n):
        if z_dn[i] < z_dn[i - 1] - max_step:
            z_dn[i] = z_dn[i - 1] - max_step
    for i in range(n - 2, -1, -1):
        if z_dn[i] < z_dn[i + 1] - max_step:
            z_dn[i] = z_dn[i + 1] - max_step

    z_bal = 0.5 * (z_up + z_dn)
    sigma_hu = min(max(140.0, 0.045 * total), 360.0)
    z_smooth = _smooth_1d_clamped(z_bal, sigma_hu / max(ds, 1e-6))
    pin_len = min(max(2, int(round(sigma_hu / max(ds, 1e-6)))), max(1, n // 4))
    err0 = z0 - float(z_smooth[0])
    err1 = z1 - float(z_smooth[-1])
    if pin_len >= 2:
        w = _quintic_smoothstep(np.linspace(1.0, 0.0, pin_len))
        z_smooth[:pin_len] += err0 * w
        z_smooth[-pin_len:] += err1 * w[::-1]
    z_smooth[0] = z0
    z_smooth[-1] = z1
    return z_smooth


def carve_protected_routes(
    heights: np.ndarray,
    routes: tuple[Route, ...],
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    endpoint_points: dict[tuple[EndpointKind, str], Point2D] | None = None,
    *,
    endpoint_heights: dict[tuple[EndpointKind, str], float] | None = None,
    endpoint_radii: dict[tuple[EndpointKind, str], float] | None = None,
    reference_floor: np.ndarray | None = None,
    protected_pads: tuple[tuple[Point2D, float], ...] = (),
    water_level_hu: float | None = None,
    narrow_width_threshold_hu: float = 512.0,
    max_longitudinal_slope_deg: float = 20.0,
    shoulder_slope_deg: float = 34.0,
    preserve_gentle_wide_floor: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Post-smoothing protected corridor carve with symmetric left/right road shoulders.

    Guarantees two properties after global terrain smoothing and cliff detailing:
    1. Narrow side routes (e.g., 256–384 HU infantry paths) next to tall cliffs are
       cleanly re-carved along dense arc-length stations so smoothing never buries
       them into unwalkable hills.
    2. Both sides of every route receive a matched, symmetric cosine shoulder width
       derived from the greater lateral height difference at each station, preventing
       one-sided sheer cliff drop-offs while keeping the road core level across.

    Returns ``(carved_heights, route_walkable_mask)``.
    """

    out = np.asarray(heights, dtype=np.float64)
    rows, cols = out.shape
    route_walkable = np.zeros((rows, cols), dtype=bool)
    if not routes or rows < 2 or cols < 2:
        return out.copy(), route_walkable

    half_world_w = world_width_hu / 2.0
    half_world_h = world_height_hu / 2.0
    cell_x = world_width_hu / (cols - 1)
    cell_y = world_height_hu / (rows - 1)
    min_cell = min(cell_x, cell_y)
    xs_1d = np.linspace(-half_world_w, half_world_w, cols)
    ys_1d = np.linspace(-half_world_h, half_world_h, rows)
    shoulder_tan = math.tan(math.radians(max(12.0, min(55.0, float(shoulder_slope_deg)))))

    # Pad lock so road shoulders never tilt flat bases, build plots or resource pads.
    pad_lock = np.zeros((rows, cols), dtype=np.float64)
    if protected_pads:
        full_gx, full_gy = np.meshgrid(xs_1d, ys_1d)
        for pt, radius in protected_pads:
            r = float(radius)
            if r <= 0.0:
                continue
            d_pad = np.hypot(full_gx - float(pt.x), full_gy - float(pt.y))
            lock = 1.0 - _quintic_smoothstep((d_pad - r * 0.94) / max(r * 0.22, 128.0))
            pad_lock = np.maximum(pad_lock, lock)

    weight_sum = np.zeros((rows, cols), dtype=np.float64)
    target_sum = np.zeros((rows, cols), dtype=np.float64)
    max_mask = np.zeros((rows, cols), dtype=np.float64)
    any_modified = False

    for route in sorted(routes, key=lambda item: item.route_id):
        pts = _route_polyline_with_endpoints(route, endpoint_points)
        if len(pts) < 2:
            continue
        px = np.array([float(p.x) for p in pts], dtype=np.float64)
        py = np.array([float(p.y) for p in pts], dtype=np.float64)
        dx = px[1:] - px[:-1]
        dy = py[1:] - py[:-1]
        seg_len = np.hypot(dx, dy)
        valid = seg_len > 1e-6
        if not bool(valid.any()):
            continue
        cumulative = np.concatenate(([0.0], np.cumsum(seg_len)))
        total_len = float(cumulative[-1])
        if total_len <= 1e-6:
            continue

        width_hu = float(route.width_hu)
        half_w = width_hu * 0.5
        # Dense arc-length sampling tailored for narrow 256-384 HU paths.
        sample_step = max(8.0, min(min_cell * 0.5, width_hu * 0.18))
        count = max(3, int(math.ceil(total_len / sample_step)) + 1)
        stations = np.linspace(0.0, total_len, count)
        sx = np.interp(stations, cumulative, px)
        sy = np.interp(stations, cumulative, py)

        # Unit tangents & normals along stations for symmetric left/right shoulder probing.
        tx = np.gradient(sx, stations)
        ty = np.gradient(sy, stations)
        tnorm = np.maximum(np.hypot(tx, ty), 1e-9)
        nx = -ty / tnorm
        ny = tx / tnorm

        z_start_exp = (
            endpoint_heights.get((route.start_endpoint.kind, route.start_endpoint.node_id))
            if (endpoint_heights is not None and route.start_endpoint is not None)
            else None
        )
        z_end_exp = (
            endpoint_heights.get((route.end_endpoint.kind, route.end_endpoint.node_id))
            if (endpoint_heights is not None and route.end_endpoint is not None)
            else None
        )
        z0 = (
            float(z_start_exp)
            if z_start_exp is not None
            else float(_sample_grid_bilinear(out, sx[:1], sy[:1], world_width_hu, world_height_hu)[0])
        )
        z1 = (
            float(z_end_exp)
            if z_end_exp is not None
            else float(_sample_grid_bilinear(out, sx[-1:], sy[-1:], world_width_hu, world_height_hu)[0])
        )
        if water_level_hu is not None:
            min_dry = float(water_level_hu) + 28.0
            z0 = max(z0, min_dry)
            z1 = max(z1, min_dry)

        is_narrow = width_hu <= float(narrow_width_threshold_hu) + 1e-6
        has_custom_z = (
            (z_start_exp is not None and abs(float(z_start_exp)) > 1e-3)
            or (z_end_exp is not None and abs(float(z_end_exp)) > 1e-3)
            or abs(z1 - z0) > 12.0
        )

        r_start = (
            float(endpoint_radii.get((route.start_endpoint.kind, route.start_endpoint.node_id), 0.0))
            if (endpoint_radii is not None and route.start_endpoint is not None)
            else 0.0
        )
        r_end = (
            float(endpoint_radii.get((route.end_endpoint.kind, route.end_endpoint.node_id), 0.0))
            if (endpoint_radii is not None and route.end_endpoint is not None)
            else 0.0
        )

        # Determine longitudinal target profile z_target(s).
        if reference_floor is not None:
            z_raw = _sample_grid_bilinear(reference_floor, sx, sy, world_width_hu, world_height_hu)
        elif is_narrow or (z_start_exp is not None and z_end_exp is not None and has_custom_z):
            # Smooth ramp between endpoint outer rims, immune to smoothing spillover from tall cliffs.
            frac = route_elevation_progress(stations, total_len, r_start, r_end)
            z_raw = z0 + (z1 - z0) * _quintic_smoothstep(frac)
        else:
            z_raw = _sample_grid_bilinear(out, sx, sy, world_width_hu, world_height_hu)

        if water_level_hu is not None:
            z_raw = np.maximum(z_raw, float(water_level_hu) + 28.0)

        use_flat_ends = has_custom_z and (r_start > 0.0 or r_end > 0.0)
        z_target = _lipschitz_grade_profile(
            stations,
            z_raw,
            z0,
            z1,
            max_longitudinal_slope_deg,
            r_start=r_start if use_flat_ends else 0.0,
            r_end=r_end if use_flat_ends else 0.0,
        )
        if water_level_hu is not None:
            z_target = np.maximum(z_target, float(water_level_hu) + 28.0)

        # Core radius guarantees a completely flat walkable corridor even on 45-degree diagonals
        # for narrow infantry paths (256-512 HU) without altering wide vehicle routes (> 512 HU).
        diag_cell = math.hypot(cell_x, cell_y)
        if is_narrow and width_hu >= 256.0 - 1e-6:
            narrow_t = min(
                1.0,
                max(0.0, (float(narrow_width_threshold_hu) - width_hu) / max(float(narrow_width_threshold_hu) - 256.0, 1.0)),
            )
            core_hw = max(half_w + diag_cell * 0.55 * narrow_t, diag_cell * 1.05)
        elif is_narrow:
            core_hw = max(half_w, min_cell * 0.72)
        else:
            core_hw = half_w

        # Measure left and right terrain height symmetrically outside the corridor edge so BOTH
        # edges share one matched shoulder width (eliminating one-sided abrupt cliff drop-offs).
        probe_offset = max(core_hw + min_cell * 1.25, half_w * 1.65, 224.0)
        lx = np.clip(sx + nx * probe_offset, -half_world_w, half_world_w)
        ly = np.clip(sy + ny * probe_offset, -half_world_h, half_world_h)
        rx = np.clip(sx - nx * probe_offset, -half_world_w, half_world_w)
        ry = np.clip(sy - ny * probe_offset, -half_world_h, half_world_h)
        hl = _sample_grid_bilinear(out, lx, ly, world_width_hu, world_height_hu)
        hr = _sample_grid_bilinear(out, rx, ry, world_width_hu, world_height_hu)
        # Use max lateral height contrast across left & right sides so both banks flare symmetrically.
        side_delta = np.maximum(np.abs(hl - z_target), np.abs(hr - z_target))
        min_shoulder = max(half_w * 0.85, min_cell * 1.5, 160.0)
        max_shoulder = max(half_w * 2.4, 512.0)
        shoulder_stations = np.clip(side_delta / shoulder_tan, min_shoulder, max_shoulder)
        ds_station = total_len / max(count - 1, 1)
        shoulder_stations = _smooth_1d_clamped(shoulder_stations, max(160.0, half_w) / max(ds_station, 1e-6))

        max_sh = float(shoulder_stations.max())
        pad_box = core_hw + max_sh + min_cell * 2.0

        ix0 = max(0, int(math.floor((float(px.min()) - pad_box + half_world_w) / max(cell_x, 1e-6))))
        ix1 = min(cols - 1, int(math.ceil((float(px.max()) + pad_box + half_world_w) / max(cell_x, 1e-6))))
        iy0 = max(0, int(math.floor((float(py.min()) - pad_box + half_world_h) / max(cell_y, 1e-6))))
        iy1 = min(rows - 1, int(math.ceil((float(py.max()) + pad_box + half_world_h) / max(cell_y, 1e-6))))
        if ix1 < ix0 or iy1 < iy0:
            continue

        sub_gx, sub_gy = np.meshgrid(xs_1d[ix0 : ix1 + 1], ys_1d[iy0 : iy1 + 1])
        sub_h = out[iy0 : iy1 + 1, ix0 : ix1 + 1]
        dist, cell_station, _ = _distance_and_station(sub_gx, sub_gy, px, py)
        cell_target = np.interp(cell_station, stations, z_target)
        cell_shoulder = np.interp(cell_station, stations, shoulder_stations)

        # Three-zone symmetric cosine shoulder: 1.0 in core, C1 cosine falloff over cell_shoulder, 0.0 outside.
        rel = np.clip((dist - core_hw) / np.maximum(cell_shoulder, 1.0), 0.0, 1.0)
        lat_mask = np.where(
            dist <= core_hw,
            1.0,
            np.where(dist < core_hw + cell_shoulder, 0.5 * (1.0 + np.cos(math.pi * rel)), 0.0),
        )

        # On wide flat corridors with existing gentle floor relief, only carve cliff spillover and
        # symmetrize the shoulder band without erasing gentle interior floor swells.
        if preserve_gentle_wide_floor and not is_narrow and not has_custom_z:
            # Blend target gently toward existing interior height where it is already low & gentle,
            # while still cutting down any cliff intrusion and smoothing both shoulders symmetrically.
            spill = _quintic_smoothstep((np.abs(sub_h - cell_target) - 96.0) / 140.0)
            edge_band = np.where(
                dist <= core_hw,
                _quintic_smoothstep((dist - core_hw * 0.65) / max(core_hw * 0.35, 64.0)),
                1.0,
            )
            effective_blend = np.maximum(spill, edge_band * 0.65)
            lat_mask = lat_mask * effective_blend

        # Protect flat base/resource/build pads from being tilted by an off-elevation shoulder.
        if protected_pads:
            sub_lock = pad_lock[iy0 : iy1 + 1, ix0 : ix1 + 1]
            delta_h = np.abs(sub_h - cell_target)
            pad_mismatch = _quintic_smoothstep((delta_h - 8.0) / 40.0)
            shoulder_only = _quintic_smoothstep(rel)
            lat_mask = lat_mask * (1.0 - sub_lock * pad_mismatch * shoulder_only)

        # Mark guaranteed walkable route swath (core + symmetric inner shoulder apron) for walkability intent.
        walk_radius = core_hw + np.maximum(min_cell * 0.5, cell_shoulder * 0.20)
        route_walkable[iy0 : iy1 + 1, ix0 : ix1 + 1] |= dist <= walk_radius

        if not bool((lat_mask > 1e-6).any()):
            continue

        any_modified = True
        w = lat_mask * lat_mask
        weight_sum[iy0 : iy1 + 1, ix0 : ix1 + 1] += w
        target_sum[iy0 : iy1 + 1, ix0 : ix1 + 1] += w * cell_target
        max_mask[iy0 : iy1 + 1, ix0 : ix1 + 1] = np.maximum(max_mask[iy0 : iy1 + 1, ix0 : ix1 + 1], lat_mask)

    if not any_modified:
        return out.copy(), route_walkable

    active = weight_sum > 1e-12
    blended_target = np.where(active, target_sum / np.where(active, weight_sum, 1.0), out)
    result = out * (1.0 - max_mask) + blended_target * max_mask
    return result, route_walkable


def apply_element_height_variation(
    heights: np.ndarray,
    routes: tuple[Route, ...],
    junctions: tuple[Junction, ...],
    *,
    default_junction_radius_hu: float,
    seed: int,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    endpoint_points: dict[tuple[EndpointKind, str], Point2D] | None = None,
    flat_protected_pads: tuple[tuple[Point2D, float], ...] = (),
) -> np.ndarray:
    """Add per-route and per-junction deterministic ground undulation (``height_variation``).

    - ``height_variation == 0.0`` leaves the route or junction completely untouched.
    - ``flat_protected_pads`` (Build Plots, Base pads, Resource/Barracks pads) stay
      strictly level (0.0 delta inside their radius) for reliable building placement.
    """

    active_routes = tuple(r for r in routes if float(r.height_variation) > 0.0)
    active_junctions = tuple(j for j in junctions if float(j.height_variation) > 0.0)
    if not active_routes and not active_junctions:
        return heights

    out = np.array(heights, dtype=np.float64, copy=True)
    rows, cols = out.shape
    xs_1d = np.linspace(-world_width_hu / 2.0, world_width_hu / 2.0, cols)
    ys_1d = np.linspace(-world_height_hu / 2.0, world_height_hu / 2.0, rows)
    grid_x, grid_y = np.meshgrid(xs_1d, ys_1d)

    # Point-symmetric smooth dual-octave undulation field in [-1, +1].
    n_broad = smooth_value_noise(seed, 941, world_width_hu, world_height_hu, cols, rows, 1150.0)
    n_mid = smooth_value_noise(seed, 947, world_width_hu, world_height_hu, cols, rows, 520.0)
    sym_broad = 0.5 * (n_broad + n_broad[::-1, ::-1])
    sym_mid = 0.5 * (n_mid + n_mid[::-1, ::-1])
    wave_raw = 0.65 * (2.0 * sym_broad - 1.0) + 0.35 * (2.0 * sym_mid - 1.0)
    wave_max = max(float(np.abs(wave_raw).max()), 1e-6)
    wave = np.clip(wave_raw / max(wave_max, 0.35), -1.0, 1.0)

    amp = np.zeros((rows, cols), dtype=np.float64)
    for route in sorted(active_routes, key=lambda item: item.route_id):
        pts = _route_polyline_with_endpoints(route, endpoint_points)
        if len(pts) < 2:
            continue
        px = np.array([float(p.x) for p in pts], dtype=np.float64)
        py = np.array([float(p.y) for p in pts], dtype=np.float64)
        dist, _, _ = _distance_and_station(grid_x, grid_y, px, py)
        half_w = max(float(route.width_hu) * 0.5, 64.0)
        fade = max(half_w * 0.45, 96.0)
        mask = 1.0 - _quintic_smoothstep((dist - half_w) / fade)
        amp = np.maximum(amp, float(route.height_variation) * mask)

    for junction in sorted(active_junctions, key=lambda item: item.junction_id):
        rad = float(junction.radius) if junction.radius is not None else max(float(default_junction_radius_hu), 384.0)
        d = np.hypot(grid_x - float(junction.x), grid_y - float(junction.y))
        fade = max(rad * 0.30, 128.0)
        mask = 1.0 - _quintic_smoothstep((d - rad * 0.88) / fade)
        amp = np.maximum(amp, float(junction.height_variation) * mask)

    # Strictly protect Build Plots and flat building pads (zero undulation inside radius).
    if flat_protected_pads:
        flat_lock = np.zeros((rows, cols), dtype=np.float64)
        for pt, radius in flat_protected_pads:
            r = float(radius)
            if r <= 0.0:
                continue
            d_pad = np.hypot(grid_x - float(pt.x), grid_y - float(pt.y))
            lock = 1.0 - _quintic_smoothstep((d_pad - r * 1.04) / max(r * 0.20, 160.0))
            flat_lock = np.maximum(flat_lock, lock)
        amp = amp * (1.0 - flat_lock)

    if float(amp.max()) <= 1e-9:
        return out

    out = out + amp * wave

    # Gently grade-clamp active variation cells so high values never break drivability,
    # while preserving strictly flat protected pads.
    from .primitives import grade_clamp_along_mask

    clamp_mask = np.clip(amp / max(float(amp.max()), 1.0), 0.0, 1.0)
    if flat_protected_pads:
        clamp_mask = clamp_mask * (1.0 - flat_lock)
    out = grade_clamp_along_mask(out, world_width_hu, world_height_hu, clamp_mask, max_slope_degrees=22.0, iterations=8)
    return out


def apply_element_floor_undulation(
    heights: np.ndarray,
    routes: tuple[Route, ...],
    junctions: tuple[Junction, ...],
    *,
    global_floor_relief_hu: float,
    wavelength_hu: float,
    default_junction_radius_hu: float,
    seed: int,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    endpoint_points: dict[tuple[EndpointKind, str], Point2D] | None = None,
    flat_protected_pads: tuple[tuple[Point2D, float], ...] = (),
    style_relief_scale: float = 1.0,
    symmetry: str = "point",
) -> np.ndarray:
    """Apply per-route and per-junction local ``floor_undulation_hu`` overrides.

    Unlike ``height_variation`` (additive medium/fine surface bumps), ``floor_undulation_hu``
    overrides the long-wavelength ``floor_relief_hu`` swell amplitude along specific routes or
    junctions (``None`` inherits global ``floor_relief_hu``; ``0.0`` calms global swells locally).
    Protected pads stay strictly flat.
    """

    active_routes = tuple(r for r in routes if r.floor_undulation_hu is not None)
    active_junctions = tuple(j for j in junctions if j.floor_undulation_hu is not None)
    if not active_routes and not active_junctions:
        return heights

    from .primitives import grade_clamp_along_mask, playable_floor_swells

    out = np.array(heights, dtype=np.float64, copy=True)
    rows, cols = out.shape
    xs_1d = np.linspace(-world_width_hu / 2.0, world_width_hu / 2.0, cols)
    ys_1d = np.linspace(-world_height_hu / 2.0, world_height_hu / 2.0, rows)
    grid_x, grid_y = np.meshgrid(xs_1d, ys_1d)

    swells = playable_floor_swells(
        seed, world_width_hu, world_height_hu, sampling, max(float(wavelength_hu), 256.0), symmetry=symmetry
    )
    swell_wave = swells - 0.5  # zero-mean [-0.5, +0.5], peak-to-peak 1.0

    scale = max(0.0, float(style_relief_scale))
    target_scale = scale if scale > 0.0 else 1.0
    existing_route_amp = scale * max(0.0, float(global_floor_relief_hu))

    flat_lock = np.zeros((rows, cols), dtype=np.float64)
    if flat_protected_pads:
        for pt, radius in flat_protected_pads:
            r = float(radius)
            if r <= 0.0:
                continue
            d_pad = np.hypot(grid_x - float(pt.x), grid_y - float(pt.y))
            lock = 1.0 - _quintic_smoothstep((d_pad - r * 1.04) / max(r * 0.20, 160.0))
            flat_lock = np.maximum(flat_lock, lock)

    # Pass 1 (Calm mode): where desired local undulation < existing global undulation,
    # smoothly flatten existing floor swells toward an endpoint-clamped longitudinal/local baseline
    # (never creating inverted trenches or negative dips on already-flat corridor segments).
    calm_target_sum = np.zeros((rows, cols), dtype=np.float64)
    calm_weight_sum = np.zeros((rows, cols), dtype=np.float64)
    calm_max_mask = np.zeros((rows, cols), dtype=np.float64)

    # Pass 2 (Boost mode): where desired local undulation > existing global undulation,
    # add smooth long-wavelength swells matching ``playable_floor_swells``.
    boost_sum = np.zeros((rows, cols), dtype=np.float64)
    boost_weight_sum = np.zeros((rows, cols), dtype=np.float64)
    boost_max_mask = np.zeros((rows, cols), dtype=np.float64)

    smooth_sigma_hu = max(float(wavelength_hu) * 0.65, 1024.0)

    for route in sorted(active_routes, key=lambda item: item.route_id):
        pts = _route_polyline_with_endpoints(route, endpoint_points)
        if len(pts) < 2:
            continue
        px = np.array([float(p.x) for p in pts], dtype=np.float64)
        py = np.array([float(p.y) for p in pts], dtype=np.float64)
        dist, station, total_len = _distance_and_station(grid_x, grid_y, px, py)
        half_w = max(float(route.width_hu) * 0.5, 64.0)
        fade = max(half_w * 0.45, 96.0)
        mask = 1.0 - _quintic_smoothstep((dist - half_w) / fade)
        if not bool((mask > 1e-6).any()):
            continue
        desired = target_scale * max(0.0, float(route.floor_undulation_hu))
        w = mask * mask
        if desired < existing_route_amp - 1e-6 and existing_route_amp > 1e-6 and total_len > 1.0:
            calm_ratio = 1.0 - (desired / existing_route_amp)
            # Sample centerline heights along arc length and smooth toward endpoint-preserving curve.
            sample_step = max(min(world_width_hu / max(cols - 1, 1), world_height_hu / max(rows - 1, 1)) * 0.5, 64.0)
            n_samples = max(16, int(math.ceil(total_len / sample_step)) + 1)
            s_axis = np.linspace(0.0, total_len, n_samples)
            seg_d = np.hypot(np.diff(px), np.diff(py))
            cum = np.concatenate(([0.0], np.cumsum(seg_d)))
            cx = np.interp(s_axis, cum, px)
            cy = np.interp(s_axis, cum, py)
            cz = _sample_grid_bilinear(out, cx, cy, world_width_hu, world_height_hu)
            ds = total_len / max(n_samples - 1, 1)
            smooth_cz = _smooth_1d_clamped(cz, sigma_samples=smooth_sigma_hu / max(ds, 1.0))
            baseline = np.interp(station, s_axis, smooth_cz)
            eff_mask = mask * calm_ratio
            cw = eff_mask * eff_mask
            calm_target_sum += cw * baseline
            calm_weight_sum += cw
            calm_max_mask = np.maximum(calm_max_mask, eff_mask)
        elif desired > existing_route_amp + 1e-6:
            boost_amp = desired - existing_route_amp
            boost_sum += w * boost_amp
            boost_weight_sum += w
            boost_max_mask = np.maximum(boost_max_mask, mask)

    for junction in sorted(active_junctions, key=lambda item: item.junction_id):
        rad = float(junction.radius) if junction.radius is not None else max(float(default_junction_radius_hu), 384.0)
        d = np.hypot(grid_x - float(junction.x), grid_y - float(junction.y))
        fade = max(rad * 0.30, 128.0)
        mask = 1.0 - _quintic_smoothstep((d - rad * 0.88) / fade)
        if not bool((mask > 1e-6).any()):
            continue
        basin_flattened = junction.radius is not None or float(default_junction_radius_hu) > 0.0
        existing_j_amp = 0.0 if basin_flattened else existing_route_amp
        desired = target_scale * max(0.0, float(junction.floor_undulation_hu))
        w = mask * mask
        if desired < existing_j_amp - 1e-6 and existing_j_amp > 1e-6:
            calm_ratio = 1.0 - (desired / existing_j_amp)
            core = d <= rad
            mean_z = float(out[core].mean()) if bool(core.any()) else float(
                _sample_grid_bilinear(
                    out,
                    np.array([float(junction.x)]),
                    np.array([float(junction.y)]),
                    world_width_hu,
                    world_height_hu,
                )[0]
            )
            eff_mask = mask * calm_ratio
            cw = eff_mask * eff_mask
            calm_target_sum += cw * mean_z
            calm_weight_sum += cw
            calm_max_mask = np.maximum(calm_max_mask, eff_mask)
        elif desired > existing_j_amp + 1e-6:
            boost_amp = desired - existing_j_amp
            boost_sum += w * boost_amp
            boost_weight_sum += w
            boost_max_mask = np.maximum(boost_max_mask, mask)

    modified = False
    clamp_mask = np.zeros((rows, cols), dtype=np.float64)

    calm_active = calm_weight_sum > 1e-12
    if bool(calm_active.any()):
        calm_blend = calm_max_mask * (1.0 - flat_lock)
        calm_target = np.where(calm_active, calm_target_sum / np.where(calm_active, calm_weight_sum, 1.0), out)
        out = out * (1.0 - calm_blend) + calm_target * calm_blend
        clamp_mask = np.maximum(clamp_mask, calm_blend)
        modified = True

    boost_active = boost_weight_sum > 1e-12
    if bool(boost_active.any()):
        eff_boost = (
            np.where(boost_active, boost_sum / np.where(boost_active, boost_weight_sum, 1.0), 0.0)
            * boost_max_mask
            * (1.0 - flat_lock)
        )
        max_boost = float(eff_boost.max())
        if max_boost > 1e-9:
            out = out + eff_boost * swell_wave
            clamp_mask = np.maximum(clamp_mask, np.clip(eff_boost / max(max_boost, 1.0), 0.0, 1.0))
            modified = True

    if not modified:
        return out

    if flat_protected_pads:
        clamp_mask = clamp_mask * (1.0 - flat_lock)
    out = grade_clamp_along_mask(out, world_width_hu, world_height_hu, clamp_mask, max_slope_degrees=20.0, iterations=8)
    return out


__all__ = [
    "GradeViolation",
    "RoadError",
    "RoadProfile",
    "apply_element_floor_undulation",
    "apply_element_height_variation",
    "apply_road",
    "carve_protected_routes",
    "effective_endpoint_radii",
    "find_grade_violations",
    "longitudinal_profile",
    "road_mask",
    "road_surface_height",
    "route_elevation_progress",
]
