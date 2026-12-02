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
from ..layout import Point2D, Route
from .heightfield import HeightField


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


__all__ = [
    "GradeViolation",
    "RoadError",
    "RoadProfile",
    "apply_road",
    "find_grade_violations",
    "longitudinal_profile",
    "road_mask",
    "road_surface_height",
]
