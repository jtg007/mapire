"""Typed results for the headless Phase-5 terrain analyzer.

The values in this module are measurements of the generated World-HU
``HeightField``.  Names deliberately avoid claims about vehicles, buildings,
or gameplay quality; a threshold result means only that a geometric condition
was met.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from ..layout import RouteType

from ..terrain_settings import TerrainAnalysisSettings


def _readonly_array(value: np.ndarray, *, dtype: np.dtype = np.float64) -> np.ndarray:
    array = np.array(value, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


# The short spelling remains the public compatibility API used by Phase 5.
AnalysisSettings = TerrainAnalysisSettings


@dataclass(frozen=True, eq=False)
class SlopeField:
    """World-space rise/run and angle at each HeightField sample.

    ``grade[y, x]`` is ``sqrt(gx^2 + gy^2)`` where ``gx``/``gy`` are the
    steepest adjacent height segments in X/Y at the sample (maximum of the
    available forward/backward differences), not central differences.  The
    angle is ``atan(grade)`` in degrees.  The segments use the actual
    World-HU spacing in X and Y, so changing raster resolution does not
    change the physical slope of the same plane.
    """

    grade: np.ndarray
    angle_degrees: np.ndarray
    spacing_x_hu: float
    spacing_y_hu: float

    def __post_init__(self) -> None:
        grade = _readonly_array(self.grade)
        angle = _readonly_array(self.angle_degrees)
        if grade.ndim != 2 or angle.ndim != 2 or grade.shape != angle.shape:
            raise ValueError("slope arrays must be two-dimensional and have the same shape")
        if not np.isfinite(grade).all() or not np.isfinite(angle).all():
            raise ValueError("slope arrays must contain only finite values")
        if self.spacing_x_hu <= 0 or self.spacing_y_hu <= 0:
            raise ValueError("slope spacing must be > 0")
        object.__setattr__(self, "grade", grade)
        object.__setattr__(self, "angle_degrees", angle)

    @property
    def slope_grade(self) -> np.ndarray:
        return self.grade

    @property
    def rise_run(self) -> np.ndarray:
        return self.grade

    @property
    def slope_angle_degrees(self) -> np.ndarray:
        return self.angle_degrees

    @property
    def angle(self) -> np.ndarray:
        return self.angle_degrees

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SlopeField):
            return NotImplemented
        return (
            self.spacing_x_hu == other.spacing_x_hu
            and self.spacing_y_hu == other.spacing_y_hu
            and np.array_equal(self.grade, other.grade)
            and np.array_equal(self.angle_degrees, other.angle_degrees)
        )


@dataclass(frozen=True)
class SlopeStatistics:
    """Descriptive statistics for the complete slope field."""

    min_slope_grade: float
    mean_slope_grade: float
    max_slope_grade: float
    min_slope_degrees: float
    mean_slope_degrees: float
    max_slope_degrees: float
    percentile_slope_degrees: tuple[tuple[float, float], ...]

    @property
    def min_slope(self) -> float:
        """Compatibility alias: the primary human-facing unit is degrees."""

        return self.min_slope_degrees

    @property
    def mean_slope(self) -> float:
        return self.mean_slope_degrees

    @property
    def max_slope(self) -> float:
        return self.max_slope_degrees

    @property
    def percentiles_degrees(self) -> tuple[tuple[float, float], ...]:
        return self.percentile_slope_degrees

    def percentile(self, percentile: float) -> float:
        for value, measured in self.percentile_slope_degrees:
            if value == percentile:
                return measured
        raise KeyError(percentile)


@dataclass(frozen=True)
class ReliefStatistics:
    """Absolute elevation statistics in World HU."""

    min_height_hu: float
    max_height_hu: float
    elevation_range_hu: float
    mean_height_hu: float
    standard_deviation_hu: float

    @property
    def height_range_hu(self) -> float:
        return self.elevation_range_hu


@dataclass(frozen=True)
class RouteTerrainAnalysis:
    """Terrain measurements sampled along one explicit route polyline."""

    route_id: str
    route_type: RouteType
    route_length_hu: float
    min_elevation_hu: float
    max_elevation_hu: float
    elevation_range_hu: float
    mean_centerline_slope_grade: float
    max_centerline_slope_grade: float
    mean_centerline_slope_degrees: float
    max_centerline_slope_degrees: float
    fraction_under_slope_threshold: float | None
    sample_count: int

    @property
    def length_hu(self) -> float:
        return self.route_length_hu

    @property
    def elevation_min_hu(self) -> float:
        return self.min_elevation_hu

    @property
    def elevation_max_hu(self) -> float:
        return self.max_elevation_hu

    @property
    def mean_centerline_slope(self) -> float:
        return self.mean_centerline_slope_degrees

    @property
    def max_centerline_slope(self) -> float:
        return self.max_centerline_slope_degrees

    @property
    def route_fraction_under_threshold(self) -> float | None:
        return self.fraction_under_slope_threshold


@dataclass(frozen=True)
class TerrainComponent:
    """One 4-neighbor connected region of threshold-passing grid cells."""

    component_id: int
    cell_count: int
    area_hu2: float
    min_cell_x: int
    min_cell_y: int
    max_cell_x: int
    max_cell_y: int

    @property
    def id(self) -> int:
        return self.component_id


@dataclass(frozen=True, eq=False)
class TraversabilityResult:
    """A geometric slope-threshold mask, explicitly not a vehicle model."""

    max_slope_degrees: float
    slope_passable_mask: np.ndarray
    cell_mask: np.ndarray
    cell_area_hu2: float
    passable_area_hu2: float
    passable_area_fraction: float
    components: tuple[TerrainComponent, ...]
    component_labels: np.ndarray

    def __post_init__(self) -> None:
        sample_mask = np.array(self.slope_passable_mask, dtype=bool, copy=True)
        cell_mask = np.array(self.cell_mask, dtype=bool, copy=True)
        labels = np.array(self.component_labels, dtype=np.int64, copy=True)
        for array in (sample_mask, cell_mask, labels):
            array.setflags(write=False)
        if sample_mask.ndim != 2 or cell_mask.ndim != 2 or labels.shape != cell_mask.shape:
            raise ValueError("threshold masks must be two-dimensional")
        object.__setattr__(self, "slope_passable_mask", sample_mask)
        object.__setattr__(self, "cell_mask", cell_mask)
        object.__setattr__(self, "component_labels", labels)

    @property
    def component_count(self) -> int:
        return len(self.components)

    @property
    def largest_component_hu2(self) -> float:
        return max((component.area_hu2 for component in self.components), default=0.0)

    @property
    def traversable_under_threshold(self) -> np.ndarray:
        return self.slope_passable_mask

    @property
    def area_hu2(self) -> float:
        return self.passable_area_hu2

    @property
    def area_fraction(self) -> float:
        return self.passable_area_fraction

    @property
    def slope_threshold_degrees(self) -> float:
        return self.max_slope_degrees

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TraversabilityResult):
            return NotImplemented
        return (
            self.max_slope_degrees == other.max_slope_degrees
            and np.array_equal(self.slope_passable_mask, other.slope_passable_mask)
            and np.array_equal(self.cell_mask, other.cell_mask)
            and self.cell_area_hu2 == other.cell_area_hu2
            and self.passable_area_hu2 == other.passable_area_hu2
            and self.passable_area_fraction == other.passable_area_fraction
            and self.components == other.components
            and np.array_equal(self.component_labels, other.component_labels)
        )


@dataclass(frozen=True)
class FlatAreaResult:
    """Area meeting the explicit slope criterion; no building-fit claim."""

    max_slope_degrees: float
    area_hu2: float
    area_fraction: float
    components: tuple[TerrainComponent, ...]

    @property
    def flat_candidate_area_hu2(self) -> float:
        return self.area_hu2

    @property
    def passable_area_hu2(self) -> float:
        return self.area_hu2

    @property
    def component_count(self) -> int:
        return len(self.components)

    @property
    def largest_component_hu2(self) -> float:
        return max((component.area_hu2 for component in self.components), default=0.0)


@dataclass(frozen=True)
class CorridorWidthSample:
    distance_along_route_hu: float
    x_hu: float
    y_hu: float
    effective_width_hu: float


@dataclass(frozen=True)
class CorridorWidthResult:
    """Measured low-slope width perpendicular to one route centerline."""

    route_id: str
    max_slope_degrees: float
    minimum_effective_width_hu: float
    mean_effective_width_hu: float
    samples: tuple[CorridorWidthSample, ...]

    @property
    def min_effective_width_hu(self) -> float:
        return self.minimum_effective_width_hu

    @property
    def minimum_width_hu(self) -> float:
        return self.minimum_effective_width_hu

    @property
    def widths_hu(self) -> tuple[float, ...]:
        return tuple(sample.effective_width_hu for sample in self.samples)


@dataclass(frozen=True)
class TerrainConnectivityResult:
    """BE/NF connectivity through threshold-passing terrain cells."""

    max_slope_degrees: float
    connected_under_slope_threshold: bool | None
    be_component_id: int | None
    nf_component_id: int | None
    be_cell: tuple[int, int] | None
    nf_cell: tuple[int, int] | None
    # Per-resource component (``None`` = resource cell fails the slope
    # profile), sorted by resource id.  A resource is reachable when its
    # component equals the BE or NF component.
    resource_component_ids: tuple[tuple[str, int | None], ...] = ()
    unreachable_from_be: tuple[str, ...] = ()
    unreachable_from_nf: tuple[str, ...] = ()

    @property
    def resources_reachable(self) -> bool | None:
        """True when every resource shares a terrain component with both bases."""

        if self.connected_under_slope_threshold is None:
            return None
        return not self.unreachable_from_be and not self.unreachable_from_nf

    @property
    def connected(self) -> bool | None:
        return self.connected_under_slope_threshold

    @property
    def terrain_connectivity_under_slope_threshold(self) -> bool | None:
        return self.connected_under_slope_threshold


@dataclass(frozen=True, eq=False)
class TerrainAnalysisResult:
    """Complete deterministic measurement set for one generated HeightField."""

    slope_field: SlopeField
    slope_statistics: SlopeStatistics
    relief: ReliefStatistics
    routes: tuple[RouteTerrainAnalysis, ...]
    traversability: TraversabilityResult | None
    flat_candidate_area: FlatAreaResult | None
    corridor_widths: tuple[CorridorWidthResult, ...]
    terrain_connectivity: TerrainConnectivityResult | None

    @property
    def terrain_relief(self) -> ReliefStatistics:
        return self.relief

    @property
    def slope(self) -> SlopeField:
        return self.slope_field

    @property
    def route_terrain_analysis(self) -> tuple[RouteTerrainAnalysis, ...]:
        return self.routes

    @property
    def route_terrain(self) -> tuple[RouteTerrainAnalysis, ...]:
        return self.routes

    @property
    def route_by_id(self) -> dict[str, RouteTerrainAnalysis]:
        return {route.route_id: route for route in self.routes}

    @property
    def route_terrain_by_id(self) -> dict[str, RouteTerrainAnalysis]:
        return self.route_by_id

    @property
    def effective_corridor_widths(self) -> tuple[CorridorWidthResult, ...]:
        return self.corridor_widths

    @property
    def corridor_width_by_route_id(self) -> dict[str, CorridorWidthResult]:
        return {width.route_id: width for width in self.corridor_widths}

    @property
    def flat_area(self) -> FlatAreaResult | None:
        return self.flat_candidate_area

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TerrainAnalysisResult):
            return NotImplemented
        return (
            self.slope_field == other.slope_field
            and self.slope_statistics == other.slope_statistics
            and self.relief == other.relief
            and self.routes == other.routes
            and self.traversability == other.traversability
            and self.flat_candidate_area == other.flat_candidate_area
            and self.corridor_widths == other.corridor_widths
            and self.terrain_connectivity == other.terrain_connectivity
        )


# A semantic alias useful to callers that prefer the phase-plan wording.
TerrainRelief = ReliefStatistics


__all__ = [
    "AnalysisSettings",
    "TerrainAnalysisSettings",
    "SlopeField",
    "SlopeStatistics",
    "ReliefStatistics",
    "TerrainRelief",
    "RouteTerrainAnalysis",
    "TerrainComponent",
    "TraversabilityResult",
    "FlatAreaResult",
    "CorridorWidthSample",
    "CorridorWidthResult",
    "TerrainConnectivityResult",
    "TerrainAnalysisResult",
]
