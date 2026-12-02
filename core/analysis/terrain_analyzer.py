"""Pure, deterministic analysis of the generated absolute-HU terrain."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import numpy as np

from ..errors import TerrainAnalysisError
from ..layout import Point2D, Route
from ..project_state import ProjectState
from ..terrain.results import TerrainResult
from ..terrain.heightfield import HeightField
from ..validation import ensure_valid
from .terrain_results import (
    AnalysisSettings,
    CorridorWidthResult,
    CorridorWidthSample,
    FlatAreaResult,
    ReliefStatistics,
    RouteTerrainAnalysis,
    SlopeField,
    SlopeStatistics,
    TerrainAnalysisResult,
    TerrainComponent,
    TerrainConnectivityResult,
    TraversabilityResult,
)


_PERCENTILES = (50.0, 90.0, 95.0, 99.0)
_EPSILON = 1.0e-9


@dataclass(frozen=True)
class _PolylineSample:
    distance_hu: float
    x_hu: float
    y_hu: float
    tangent_x: float
    tangent_y: float


def _validate_settings(settings: AnalysisSettings) -> AnalysisSettings:
    if not isinstance(settings, AnalysisSettings):
        raise TerrainAnalysisError("invalid_settings", "expected AnalysisSettings", "settings")
    threshold = settings.max_slope_degrees
    if threshold is not None:
        if isinstance(threshold, bool) or not math.isfinite(float(threshold)) or float(threshold) < 0:
            raise TerrainAnalysisError(
                "invalid_slope_threshold",
                "max_slope_degrees must be a finite number >= 0",
                "settings.max_slope_degrees",
            )
    spacing = settings.sampling_spacing_hu
    if spacing is not None:
        if isinstance(spacing, bool) or not math.isfinite(float(spacing)) or float(spacing) <= 0:
            raise TerrainAnalysisError(
                "invalid_sampling_spacing",
                "sampling_spacing_hu must be a finite number > 0",
                "settings.sampling_spacing_hu",
            )
    return settings


def _validate_inputs(state: ProjectState, terrain_result: TerrainResult | HeightField) -> HeightField:
    # StateValidationError already contains structured issues; preserve it
    # rather than hiding useful validation paths in a generic failure.
    ensure_valid(state)
    if isinstance(terrain_result, HeightField):
        field = terrain_result
    elif isinstance(terrain_result, TerrainResult):
        field = terrain_result.heightfield
    else:
        raise TerrainAnalysisError("invalid_terrain_result", "expected a TerrainResult or HeightField", "terrain_result")
    if not isinstance(field, HeightField):
        raise TerrainAnalysisError("invalid_heightfield", "TerrainResult must contain a HeightField", "terrain_result.heightfield")
    if not math.isclose(field.world_width_hu, state.map_width_hu, rel_tol=0.0, abs_tol=1.0e-9):
        raise TerrainAnalysisError(
            "dimension_mismatch",
            "HeightField world width does not match ProjectState.map_width_hu",
            "terrain_result.heightfield.world_width_hu",
        )
    if not math.isclose(field.world_height_hu, state.map_height_hu, rel_tol=0.0, abs_tol=1.0e-9):
        raise TerrainAnalysisError(
            "dimension_mismatch",
            "HeightField world height does not match ProjectState.map_height_hu",
            "terrain_result.heightfield.world_height_hu",
        )
    if field.values.ndim != 2 or field.values.shape[0] < 2 or field.values.shape[1] < 2:
        raise TerrainAnalysisError("invalid_grid_geometry", "HeightField must contain at least 2x2 samples", "terrain_result.heightfield.values")
    if not np.isfinite(field.values).all():
        raise TerrainAnalysisError("non_finite_heightfield", "HeightField contains NaN or infinity", "terrain_result.heightfield.values")
    spacing_x = field.world_width_hu / (field.grid_width - 1)
    spacing_y = field.world_height_hu / (field.grid_height - 1)
    if not math.isfinite(spacing_x) or not math.isfinite(spacing_y) or spacing_x <= 0 or spacing_y <= 0:
        raise TerrainAnalysisError("invalid_grid_geometry", "HeightField grid spacing must be finite and > 0", "terrain_result.heightfield")
    return field


def _slope_field(field: HeightField) -> SlopeField:
    spacing_x = field.world_width_hu / (field.grid_width - 1)
    spacing_y = field.world_height_hu / (field.grid_height - 1)
    # values are indexed [row=y, column=x].  Each sample reports the steepest
    # adjacent height segment in X and in Y (maximum of the available
    # forward/backward differences), never a central difference.  A central
    # difference averages opposing neighbors and reports zero slope in the
    # middle of an alternating up/down pattern, silently clearing terrain that
    # no vehicle could cross.  The per-axis maxima combined with hypot give
    # the steepest local face slope at the sample; on planar ramps this equals
    # the central difference exactly.
    values = field.values
    rows, columns = values.shape
    segment_x = np.abs(np.diff(values, axis=1)) / spacing_x
    segment_y = np.abs(np.diff(values, axis=0)) / spacing_y
    pad_column = np.zeros((rows, 1), dtype=np.float64)
    pad_row = np.zeros((1, columns), dtype=np.float64)
    steepest_x = np.maximum(
        np.hstack((pad_column, segment_x)),
        np.hstack((segment_x, pad_column)),
    )
    steepest_y = np.maximum(
        np.vstack((pad_row, segment_y)),
        np.vstack((segment_y, pad_row)),
    )
    grade = np.hypot(steepest_x, steepest_y)
    angle = np.degrees(np.arctan(grade))
    return SlopeField(grade, angle, spacing_x, spacing_y)


def _slope_statistics(slope: SlopeField) -> SlopeStatistics:
    grade = slope.grade.ravel()
    angle = slope.angle_degrees.ravel()
    percentile_values = tuple(
        (percentile, float(np.percentile(angle, percentile)))
        for percentile in _PERCENTILES
    )
    return SlopeStatistics(
        min_slope_grade=float(np.min(grade)),
        mean_slope_grade=float(np.mean(grade)),
        max_slope_grade=float(np.max(grade)),
        min_slope_degrees=float(np.min(angle)),
        mean_slope_degrees=float(np.mean(angle)),
        max_slope_degrees=float(np.max(angle)),
        percentile_slope_degrees=percentile_values,
    )


def _relief_statistics(field: HeightField) -> ReliefStatistics:
    values = field.values
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    return ReliefStatistics(
        min_height_hu=minimum,
        max_height_hu=maximum,
        elevation_range_hu=maximum - minimum,
        mean_height_hu=float(np.mean(values)),
        standard_deviation_hu=float(np.std(values)),
    )


def _point_inside(field: HeightField, point: Point2D, path: str) -> None:
    if not (math.isfinite(float(point.x)) and math.isfinite(float(point.y))):
        raise TerrainAnalysisError("invalid_route_geometry", "route points must be finite", path)
    if (
        point.x < -field.world_width_hu / 2.0 - _EPSILON
        or point.x > field.world_width_hu / 2.0 + _EPSILON
        or point.y < -field.world_height_hu / 2.0 - _EPSILON
        or point.y > field.world_height_hu / 2.0 + _EPSILON
    ):
        raise TerrainAnalysisError("route_outside_map", "route point lies outside HeightField bounds", path)


def _unit_direction(first: Point2D, second: Point2D) -> tuple[float, float]:
    dx = float(second.x - first.x)
    dy = float(second.y - first.y)
    length = math.hypot(dx, dy)
    if length <= _EPSILON:
        raise TerrainAnalysisError("invalid_route_geometry", "route contains a zero-length segment", "route.points")
    return dx / length, dy / length


def _vertex_tangent(points: tuple[Point2D, ...], segment_index: int, t: float) -> tuple[float, float]:
    current = _unit_direction(points[segment_index], points[segment_index + 1])
    if t <= _EPSILON and segment_index > 0:
        previous = _unit_direction(points[segment_index - 1], points[segment_index])
        nx = previous[0] + current[0]
        ny = previous[1] + current[1]
        length = math.hypot(nx, ny)
        if length > _EPSILON:
            return nx / length, ny / length
    if t >= 1.0 - _EPSILON and segment_index + 2 < len(points):
        following = _unit_direction(points[segment_index + 1], points[segment_index + 2])
        nx = current[0] + following[0]
        ny = current[1] + following[1]
        length = math.hypot(nx, ny)
        if length > _EPSILON:
            return nx / length, ny / length
    return current


def _polyline_samples(route: Route, field: HeightField, spacing_hu: float) -> tuple[tuple[float, ...], tuple[_PolylineSample, ...]]:
    points = route.points
    for index, point in enumerate(points):
        _point_inside(field, point, f"routes[{route.route_id}].points[{index}]")
    segment_lengths = tuple(
        math.hypot(points[index + 1].x - points[index].x, points[index + 1].y - points[index].y)
        for index in range(len(points) - 1)
    )
    route_length = float(sum(segment_lengths))
    if route_length <= _EPSILON:
        raise TerrainAnalysisError("invalid_route_geometry", "route length must be > 0", f"routes[{route.route_id}]")

    samples: list[_PolylineSample] = []
    distance_before = 0.0
    for segment_index, segment_length in enumerate(segment_lengths):
        count = max(1, int(math.ceil(segment_length / spacing_hu)))
        for sample_index in range(count + 1):
            if segment_index > 0 and sample_index == 0:
                continue
            t = sample_index / count
            first = points[segment_index]
            second = points[segment_index + 1]
            tangent_x, tangent_y = _vertex_tangent(points, segment_index, t)
            samples.append(
                _PolylineSample(
                    distance_hu=distance_before + t * segment_length,
                    x_hu=float(first.x + (second.x - first.x) * t),
                    y_hu=float(first.y + (second.y - first.y) * t),
                    tangent_x=tangent_x,
                    tangent_y=tangent_y,
                )
            )
        distance_before += segment_length
    return segment_lengths, tuple(samples)


def _sample_array(field: HeightField, values: np.ndarray, x: float, y: float) -> float:
    """Bilinearly sample an analysis array in the same space as HeightField."""

    grid_x, grid_y = field.world_to_grid(x, y)
    if not (-_EPSILON <= grid_x <= field.grid_width - 1 + _EPSILON and -_EPSILON <= grid_y <= field.grid_height - 1 + _EPSILON):
        raise TerrainAnalysisError("sample_outside_map", "analysis sample lies outside HeightField bounds", "terrain_result.heightfield")
    grid_x = min(max(grid_x, 0.0), field.grid_width - 1.0)
    grid_y = min(max(grid_y, 0.0), field.grid_height - 1.0)
    x0 = min(int(math.floor(grid_x)), field.grid_width - 2)
    y0 = min(int(math.floor(grid_y)), field.grid_height - 2)
    tx = grid_x - x0
    ty = grid_y - y0
    top = values[y0, x0] * (1.0 - tx) + values[y0, x0 + 1] * tx
    bottom = values[y0 + 1, x0] * (1.0 - tx) + values[y0 + 1, x0 + 1] * tx
    return float(top * (1.0 - ty) + bottom * ty)


def _route_analysis(
    route: Route,
    field: HeightField,
    slope: SlopeField,
    settings: AnalysisSettings,
    spacing_hu: float,
) -> RouteTerrainAnalysis:
    segment_lengths, samples = _polyline_samples(route, field, spacing_hu)
    elevations = np.array(
        [field.sample_world(sample.x_hu, sample.y_hu) for sample in samples],
        dtype=np.float64,
    )
    grades: list[float] = []
    angles: list[float] = []
    distances: list[float] = []
    for first, second in zip(samples, samples[1:]):
        distance = math.hypot(second.x_hu - first.x_hu, second.y_hu - first.y_hu)
        if distance <= _EPSILON:
            continue
        grade = abs(float(field.sample_world(second.x_hu, second.y_hu) - field.sample_world(first.x_hu, first.y_hu))) / distance
        grades.append(grade)
        angles.append(math.degrees(math.atan(grade)))
        distances.append(distance)
    # A valid route has at least one non-zero segment.  The guard protects the
    # result from malformed custom Route objects even if validation was bypassed.
    if not distances:
        raise TerrainAnalysisError("invalid_route_geometry", "route has no measurable segment", f"routes[{route.route_id}]")
    total_distance = float(sum(distances))
    weighted_grade = float(sum(grade * distance for grade, distance in zip(grades, distances)) / total_distance)
    weighted_angle = float(sum(angle * distance for angle, distance in zip(angles, distances)) / total_distance)
    threshold = settings.max_slope_degrees
    fraction = None
    if threshold is not None:
        fraction = float(
            sum(distance for angle, distance in zip(angles, distances) if angle <= threshold + _EPSILON)
            / total_distance
        )
    return RouteTerrainAnalysis(
        route_id=route.route_id,
        route_type=route.route_type,
        route_length_hu=float(sum(segment_lengths)),
        min_elevation_hu=float(np.min(elevations)),
        max_elevation_hu=float(np.max(elevations)),
        elevation_range_hu=float(np.max(elevations) - np.min(elevations)),
        mean_centerline_slope_grade=weighted_grade,
        max_centerline_slope_grade=float(max(grades)),
        mean_centerline_slope_degrees=weighted_angle,
        max_centerline_slope_degrees=float(max(angles)),
        fraction_under_slope_threshold=fraction,
        sample_count=len(samples),
    )


def _connected_components(cell_mask: np.ndarray, cell_area_hu2: float) -> tuple[tuple[TerrainComponent, ...], np.ndarray]:
    height, width = cell_mask.shape
    if height == 0 or width == 0:
        labels = np.full(cell_mask.shape, -1, dtype=np.int64)
        labels.setflags(write=False)
        return (), labels
    mask_flat = cell_mask.astype(bool, copy=False).ravel().tolist()
    total = height * width
    labels_flat = [-1] * total
    components: list[TerrainComponent] = []
    component_id = 0
    last_y = height - 1
    last_x = width - 1
    for start_idx in range(total):
        if not mask_flat[start_idx]:
            continue
        mask_flat[start_idx] = False
        labels_flat[start_idx] = component_id
        start_y = start_idx // width
        start_x = start_idx - start_y * width
        queue = deque(((start_idx, start_y, start_x),))
        popleft = queue.popleft
        append = queue.append
        count = 0
        min_x = max_x = start_x
        min_y = max_y = start_y
        while queue:
            idx, y, x = popleft()
            count += 1
            if x < min_x:
                min_x = x
            elif x > max_x:
                max_x = x
            if y < min_y:
                min_y = y
            elif y > max_y:
                max_y = y
            if y > 0:
                neighbor = idx - width
                if mask_flat[neighbor]:
                    mask_flat[neighbor] = False
                    labels_flat[neighbor] = component_id
                    append((neighbor, y - 1, x))
            if y < last_y:
                neighbor = idx + width
                if mask_flat[neighbor]:
                    mask_flat[neighbor] = False
                    labels_flat[neighbor] = component_id
                    append((neighbor, y + 1, x))
            if x > 0:
                neighbor = idx - 1
                if mask_flat[neighbor]:
                    mask_flat[neighbor] = False
                    labels_flat[neighbor] = component_id
                    append((neighbor, y, x - 1))
            if x < last_x:
                neighbor = idx + 1
                if mask_flat[neighbor]:
                    mask_flat[neighbor] = False
                    labels_flat[neighbor] = component_id
                    append((neighbor, y, x + 1))
        components.append(
            TerrainComponent(
                component_id=component_id,
                cell_count=count,
                area_hu2=float(count * cell_area_hu2),
                min_cell_x=min_x,
                min_cell_y=min_y,
                max_cell_x=max_x,
                max_cell_y=max_y,
            )
        )
        component_id += 1
    labels = np.array(labels_flat, dtype=np.int64).reshape(height, width)
    labels.setflags(write=False)
    return tuple(components), labels


def _threshold_results(field: HeightField, slope: SlopeField, threshold: float) -> tuple[TraversabilityResult, FlatAreaResult]:
    sample_mask = slope.angle_degrees <= threshold + _EPSILON
    # A cell passes only when all four corner samples pass.  This conservative
    # definition prevents an isolated steep corner from disappearing in an
    # average and makes the reported area a true union of complete grid cells.
    cell_mask = (
        sample_mask[:-1, :-1]
        & sample_mask[1:, :-1]
        & sample_mask[:-1, 1:]
        & sample_mask[1:, 1:]
    )
    cell_area = slope.spacing_x_hu * slope.spacing_y_hu
    components, labels = _connected_components(cell_mask, cell_area)
    area = float(np.count_nonzero(cell_mask) * cell_area)
    fraction = area / (field.world_width_hu * field.world_height_hu)
    traversal = TraversabilityResult(
        max_slope_degrees=threshold,
        slope_passable_mask=sample_mask,
        cell_mask=cell_mask,
        cell_area_hu2=cell_area,
        passable_area_hu2=area,
        passable_area_fraction=fraction,
        components=components,
        component_labels=labels,
    )
    flat = FlatAreaResult(
        max_slope_degrees=threshold,
        area_hu2=area,
        area_fraction=fraction,
        components=components,
    )
    return traversal, flat


def _project_to_cell(field: HeightField, point: Point2D) -> tuple[int, int]:
    grid_x, grid_y = field.world_to_grid(point.x, point.y)
    cell_x = min(max(int(math.floor(grid_x)), 0), field.grid_width - 2)
    cell_y = min(max(int(math.floor(grid_y)), 0), field.grid_height - 2)
    return cell_x, cell_y


def _terrain_connectivity(
    state: ProjectState,
    field: HeightField,
    traversal: TraversabilityResult,
) -> TerrainConnectivityResult:
    if state.be_base is None or state.nf_base is None:
        return TerrainConnectivityResult(
            max_slope_degrees=traversal.max_slope_degrees,
            connected_under_slope_threshold=None,
            be_component_id=None,
            nf_component_id=None,
            be_cell=None,
            nf_cell=None,
        )
    be_point = Point2D(state.be_base.x, state.be_base.y)
    nf_point = Point2D(state.nf_base.x, state.nf_base.y)
    be_cell = _project_to_cell(field, be_point)
    nf_cell = _project_to_cell(field, nf_point)
    be_component = int(traversal.component_labels[be_cell[1], be_cell[0]])
    nf_component = int(traversal.component_labels[nf_cell[1], nf_cell[0]])
    connected = be_component >= 0 and be_component == nf_component
    resource_components: list[tuple[str, int | None]] = []
    unreachable_be: list[str] = []
    unreachable_nf: list[str] = []
    for resource in sorted(state.resources, key=lambda item: item.resource_id):
        cell = _project_to_cell(field, Point2D(resource.x, resource.y))
        label = int(traversal.component_labels[cell[1], cell[0]])
        component = label if label >= 0 else None
        resource_components.append((resource.resource_id, component))
        if component is None or component != be_component:
            unreachable_be.append(resource.resource_id)
        if component is None or component != nf_component:
            unreachable_nf.append(resource.resource_id)
    return TerrainConnectivityResult(
        resource_component_ids=tuple(resource_components),
        unreachable_from_be=tuple(unreachable_be),
        unreachable_from_nf=tuple(unreachable_nf),
        max_slope_degrees=traversal.max_slope_degrees,
        connected_under_slope_threshold=connected,
        be_component_id=be_component if be_component >= 0 else None,
        nf_component_id=nf_component if nf_component >= 0 else None,
        be_cell=be_cell,
        nf_cell=nf_cell,
    )


def _ray_limit(field: HeightField, x: float, y: float, direction_x: float, direction_y: float) -> float:
    limits: list[float] = []
    half_width = field.world_width_hu / 2.0
    half_height = field.world_height_hu / 2.0
    if direction_x > _EPSILON:
        limits.append((half_width - x) / direction_x)
    elif direction_x < -_EPSILON:
        limits.append((-half_width - x) / direction_x)
    if direction_y > _EPSILON:
        limits.append((half_height - y) / direction_y)
    elif direction_y < -_EPSILON:
        limits.append((-half_height - y) / direction_y)
    positive = [limit for limit in limits if limit >= -_EPSILON]
    return max(0.0, min(positive, default=0.0))


def _one_sided_width(
    field: HeightField,
    slope: SlopeField,
    x: float,
    y: float,
    direction_x: float,
    direction_y: float,
    spacing_hu: float,
    threshold: float,
) -> float:
    limit = _ray_limit(field, x, y, direction_x, direction_y)
    if limit <= _EPSILON:
        return 0.0

    def passes(distance: float) -> bool:
        return _sample_array(
            field,
            slope.angle_degrees,
            x + direction_x * distance,
            y + direction_y * distance,
        ) <= threshold + _EPSILON

    if not passes(0.0):
        return 0.0
    previous = 0.0
    distance = min(spacing_hu, limit)
    while distance < limit - _EPSILON:
        if not passes(distance):
            low, high = previous, distance
            for _ in range(20):
                middle = (low + high) / 2.0
                if passes(middle):
                    low = middle
                else:
                    high = middle
            return low
        previous = distance
        distance += spacing_hu
    return limit if passes(limit) else previous


_CORRIDOR_MARCH_CHUNK_STEPS = 16


def _sample_array_passes(
    field: HeightField,
    flat_values: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    threshold_limit: float,
) -> np.ndarray:
    """Vectorized bilinear sample and threshold check matching ``_sample_array`` bit-for-bit."""

    grid_w = field.grid_width
    grid_w_m1 = grid_w - 1
    grid_h_m1 = field.grid_height - 1
    grid_x = (x + field.world_width_hu / 2.0) / field.world_width_hu * grid_w_m1
    grid_y = (y + field.world_height_hu / 2.0) / field.world_height_hu * grid_h_m1
    if not np.all(
        (-_EPSILON <= grid_x)
        & (grid_x <= grid_w_m1 + _EPSILON)
        & (-_EPSILON <= grid_y)
        & (grid_y <= grid_h_m1 + _EPSILON)
    ):
        raise TerrainAnalysisError("sample_outside_map", "analysis sample lies outside HeightField bounds", "terrain_result.heightfield")
    grid_x = np.clip(grid_x, 0.0, float(grid_w_m1))
    grid_y = np.clip(grid_y, 0.0, float(grid_h_m1))
    x0 = np.minimum(np.floor(grid_x).astype(np.intp), grid_w - 2)
    y0 = np.minimum(np.floor(grid_y).astype(np.intp), field.grid_height - 2)
    tx = grid_x - x0
    ty = grid_y - y0
    one_minus_tx = 1.0 - tx
    idx00 = y0 * grid_w + x0
    top = flat_values[idx00] * one_minus_tx + flat_values[idx00 + 1] * tx
    idx10 = idx00 + grid_w
    bottom = flat_values[idx10] * one_minus_tx + flat_values[idx10 + 1] * tx
    return (top * (1.0 - ty) + bottom * ty) <= threshold_limit


def _ray_limits_vectorized(
    field: HeightField,
    x: np.ndarray,
    y: np.ndarray,
    direction_x: np.ndarray,
    direction_y: np.ndarray,
) -> np.ndarray:
    """Vectorized equivalent of ``_ray_limit`` matching boundary filtering bit-for-bit."""

    half_width = field.world_width_hu / 2.0
    half_height = field.world_height_hu / 2.0

    lim_x = np.full(x.shape, np.inf, dtype=np.float64)
    pos_x = direction_x > _EPSILON
    neg_x = direction_x < -_EPSILON
    if np.any(pos_x):
        lim_x[pos_x] = (half_width - x[pos_x]) / direction_x[pos_x]
    if np.any(neg_x):
        lim_x[neg_x] = (-half_width - x[neg_x]) / direction_x[neg_x]
    lim_x = np.where(lim_x >= -_EPSILON, lim_x, np.inf)

    lim_y = np.full(y.shape, np.inf, dtype=np.float64)
    pos_y = direction_y > _EPSILON
    neg_y = direction_y < -_EPSILON
    if np.any(pos_y):
        lim_y[pos_y] = (half_height - y[pos_y]) / direction_y[pos_y]
    if np.any(neg_y):
        lim_y[neg_y] = (-half_height - y[neg_y]) / direction_y[neg_y]
    lim_y = np.where(lim_y >= -_EPSILON, lim_y, np.inf)

    raw_min = np.minimum(lim_x, lim_y)
    return np.where(np.isinf(raw_min), 0.0, np.maximum(0.0, raw_min))


def _one_sided_widths_vectorized(
    field: HeightField,
    slope: SlopeField,
    x: np.ndarray,
    y: np.ndarray,
    direction_x: np.ndarray,
    direction_y: np.ndarray,
    spacing_hu: float,
    threshold: float,
) -> np.ndarray:
    """Vectorized equivalent of ``_one_sided_width`` across a batch of rays."""

    total_rays = x.size
    widths = np.zeros(total_rays, dtype=np.float64)
    if total_rays == 0:
        return widths

    flat_angles = np.ascontiguousarray(slope.angle_degrees, dtype=np.float64).ravel()
    threshold_limit = threshold + _EPSILON
    limit = _ray_limits_vectorized(field, x, y, direction_x, direction_y)

    candidates = np.flatnonzero(limit > _EPSILON)
    if candidates.size == 0:
        return widths
    passes_zero = _sample_array_passes(field, flat_angles, x[candidates], y[candidates], threshold_limit)
    active_idx = candidates[passes_zero]
    if active_idx.size == 0:
        return widths

    previous = np.zeros(total_rays, dtype=np.float64)
    hit_mask = np.zeros(total_rays, dtype=bool)
    edge_mask = np.zeros(total_rays, dtype=bool)
    hit_low = np.zeros(total_rays, dtype=np.float64)
    hit_high = np.zeros(total_rays, dtype=np.float64)

    # Every ray entering the coarse march follows the exact same additive step
    # sequence (spacing_hu, spacing_hu + spacing_hu, ...) until limit - _EPSILON.
    d_cursor = spacing_hu
    prev_d = 0.0
    while active_idx.size > 0:
        act_limit = limit[active_idx]
        max_lim = float(act_limit.max())
        chunk_d_list: list[float] = []
        chunk_prev_list: list[float] = []
        while len(chunk_d_list) < _CORRIDOR_MARCH_CHUNK_STEPS and d_cursor < max_lim - _EPSILON:
            chunk_prev_list.append(prev_d)
            chunk_d_list.append(d_cursor)
            prev_d = d_cursor
            d_cursor += spacing_hu
        if not chunk_d_list:
            edge_mask[active_idx] = True
            break

        chunk_d = np.array(chunk_d_list, dtype=np.float64)
        chunk_prev = np.array(chunk_prev_list, dtype=np.float64)
        in_range = chunk_d[None, :] < (act_limit[:, None] - _EPSILON)
        d_eval = np.where(in_range, chunk_d[None, :], 0.0)
        x_eval = x[active_idx, None] + direction_x[active_idx, None] * d_eval
        y_eval = y[active_idx, None] + direction_y[active_idx, None] * d_eval
        ok = _sample_array_passes(field, flat_angles, x_eval, y_eval, threshold_limit)

        failed = in_range & (~ok)
        any_failed = failed.any(axis=1)
        if np.any(any_failed):
            first_fail = np.argmax(failed[any_failed], axis=1)
            hit_rays = active_idx[any_failed]
            hit_mask[hit_rays] = True
            hit_low[hit_rays] = chunk_prev[first_fail]
            hit_high[hit_rays] = chunk_d[first_fail]

        still = ~any_failed
        if not np.any(still):
            break
        still_idx = active_idx[still]
        still_in_range = in_range[still]
        valid_counts = still_in_range.sum(axis=1)
        has_valid = valid_counts > 0
        if np.any(has_valid):
            previous[still_idx[has_valid]] = chunk_d[valid_counts[has_valid] - 1]
        reached_end = ~still_in_range[:, -1]
        if np.any(reached_end):
            edge_mask[still_idx[reached_end]] = True
        active_idx = still_idx[~reached_end]

    hit_idx = np.flatnonzero(hit_mask)
    if hit_idx.size > 0:
        hx = x[hit_idx]
        hy = y[hit_idx]
        hdx = direction_x[hit_idx]
        hdy = direction_y[hit_idx]
        low = hit_low[hit_idx]
        high = hit_high[hit_idx]
        for _ in range(20):
            middle = (low + high) / 2.0
            ok_mid = _sample_array_passes(
                field,
                flat_angles,
                hx + hdx * middle,
                hy + hdy * middle,
                threshold_limit,
            )
            low = np.where(ok_mid, middle, low)
            high = np.where(ok_mid, high, middle)
        widths[hit_idx] = low

    edge_idx = np.flatnonzero(edge_mask)
    if edge_idx.size > 0:
        edge_limit = limit[edge_idx]
        ok_lim = _sample_array_passes(
            field,
            flat_angles,
            x[edge_idx] + direction_x[edge_idx] * edge_limit,
            y[edge_idx] + direction_y[edge_idx] * edge_limit,
            threshold_limit,
        )
        widths[edge_idx] = np.where(ok_lim, edge_limit, previous[edge_idx])

    return widths


def _corridor_widths(
    state: ProjectState,
    field: HeightField,
    slope: SlopeField,
    settings: AnalysisSettings,
    spacing_hu: float,
) -> tuple[CorridorWidthResult, ...]:
    threshold = settings.max_slope_degrees
    if threshold is None:
        return ()
    sorted_routes = sorted(state.routes, key=lambda item: item.route_id)
    if not sorted_routes:
        return ()

    route_samples: list[tuple[Route, tuple[_PolylineSample, ...]]] = []
    offsets: list[tuple[int, int]] = []
    xs_list: list[float] = []
    ys_list: list[float] = []
    normal_xs_list: list[float] = []
    normal_ys_list: list[float] = []
    cursor = 0
    for route in sorted_routes:
        _, samples = _polyline_samples(route, field, spacing_hu)
        route_samples.append((route, samples))
        count = len(samples)
        offsets.append((cursor, cursor + count))
        cursor += count
        for sample in samples:
            xs_list.append(sample.x_hu)
            ys_list.append(sample.y_hu)
            normal_xs_list.append(-sample.tangent_y)
            normal_ys_list.append(sample.tangent_x)

    if cursor == 0:
        return ()

    base_x = np.array(xs_list, dtype=np.float64)
    base_y = np.array(ys_list, dtype=np.float64)
    base_nx = np.array(normal_xs_list, dtype=np.float64)
    base_ny = np.array(normal_ys_list, dtype=np.float64)

    all_widths = _one_sided_widths_vectorized(
        field,
        slope,
        np.concatenate((base_x, base_x)),
        np.concatenate((base_y, base_y)),
        np.concatenate((base_nx, -base_nx)),
        np.concatenate((base_ny, -base_ny)),
        spacing_hu,
        threshold,
    )
    effective_widths = all_widths[:cursor] + all_widths[cursor:]

    results: list[CorridorWidthResult] = []
    for (route, samples), (start, end) in zip(route_samples, offsets):
        route_effective = effective_widths[start:end]
        measured = tuple(
            CorridorWidthSample(
                distance_along_route_hu=sample.distance_hu,
                x_hu=sample.x_hu,
                y_hu=sample.y_hu,
                effective_width_hu=float(width_val),
            )
            for sample, width_val in zip(samples, route_effective.tolist())
        )
        results.append(
            CorridorWidthResult(
                route_id=route.route_id,
                max_slope_degrees=threshold,
                minimum_effective_width_hu=float(np.min(route_effective)),
                mean_effective_width_hu=float(np.mean(route_effective)),
                samples=measured,
            )
        )
    return tuple(results)


class TerrainAnalyzer:
    """Analyze one generated HeightField without mutating state or terrain."""

    def __init__(self, settings: AnalysisSettings | None = None):
        self._settings = _validate_settings(settings) if settings is not None else None

    def analyze(
        self,
        state: ProjectState,
        terrain_result: TerrainResult | HeightField,
        settings: AnalysisSettings | None = None,
        *,
        max_slope_degrees: float | None = None,
        sampling_spacing_hu: float | None = None,
    ) -> TerrainAnalysisResult:
        if settings is not None and (max_slope_degrees is not None or sampling_spacing_hu is not None):
            raise TerrainAnalysisError("conflicting_settings", "provide settings or keyword analysis parameters, not both", "settings")
        if settings is None:
            settings = self._settings
        if settings is None:
            settings = AnalysisSettings(max_slope_degrees=max_slope_degrees, sampling_spacing_hu=sampling_spacing_hu)
        elif max_slope_degrees is not None or sampling_spacing_hu is not None:
            raise TerrainAnalysisError("conflicting_settings", "provide settings or keyword analysis parameters, not both", "settings")
        settings = _validate_settings(settings)
        field = _validate_inputs(state, terrain_result)
        slope = _slope_field(field)
        statistics = _slope_statistics(slope)
        relief = _relief_statistics(field)
        sampling_spacing = settings.sampling_spacing_hu or min(slope.spacing_x_hu, slope.spacing_y_hu)
        if not math.isfinite(sampling_spacing) or sampling_spacing <= 0:
            raise TerrainAnalysisError("invalid_sampling_spacing", "derived sampling spacing is invalid", "settings.sampling_spacing_hu")
        routes = tuple(
            _route_analysis(route, field, slope, settings, sampling_spacing)
            for route in sorted(state.routes, key=lambda item: item.route_id)
        )
        traversal = None
        flat = None
        connectivity = None
        if settings.max_slope_degrees is not None:
            traversal, flat = _threshold_results(field, slope, settings.max_slope_degrees)
            connectivity = _terrain_connectivity(state, field, traversal)
        corridors = _corridor_widths(state, field, slope, settings, sampling_spacing)
        return TerrainAnalysisResult(
            slope_field=slope,
            slope_statistics=statistics,
            relief=relief,
            routes=routes,
            traversability=traversal,
            flat_candidate_area=flat,
            corridor_widths=corridors,
            terrain_connectivity=connectivity,
        )


def analyze_terrain(
    state: ProjectState,
    terrain_result: TerrainResult | HeightField,
    settings: AnalysisSettings | None = None,
    *,
    max_slope_degrees: float | None = None,
    sampling_spacing_hu: float | None = None,
) -> TerrainAnalysisResult:
    """Return deterministic geometric measurements for ``terrain_result``."""

    return TerrainAnalyzer().analyze(
        state,
        terrain_result,
        settings,
        max_slope_degrees=max_slope_degrees,
        sampling_spacing_hu=sampling_spacing_hu,
    )


__all__ = ["TerrainAnalyzer", "analyze_terrain"]
