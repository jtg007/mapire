"""Seed sweep: the same layout with several seeds, measured side by side (D-129).

For each seed, the terrain is generated exactly as for export (Preview = Export) and measured with the
existing analyses (route slope, corridor width, terrain connectivity, flat build squares) and the
sightline analysis (D-128). The result is

- one record of measurements per seed,
- the spread of every measurement over the seeds (does the seed change anything that matters?),
- the Pareto front over explicitly chosen objectives: seeds that no other seed beats on every objective.

There is deliberately no combined score (AGENTS §5.7). Seeds whose terrain is not connected under the
project's slope profile, or that leave a resource unreachable, are excluded from the front but still
reported. Props are not part of the measurements: they are not occluders in the sightline analysis and
do not change the terrain.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from ..errors import TerrainAnalysisError
from ..project_state import ProjectState
from ..terrain.generator import generate_terrain
from .build_areas import measure_build_areas
from .footprints import measure_footprints, solid_prop_obstacles
from .slope_band import measure_slope_band
from .track_profile import measure_track_profile
from .sightlines import SightlineSettings, analyze_sightlines
from .terrain_analyzer import analyze_terrain

MAX_SWEEP_SEEDS = 256


@dataclass(frozen=True)
class SweepMetric:
    name: str
    unit: str
    prefer: str | None  # "min", "max" or None (descriptive only)
    description: str


METRICS: tuple[SweepMetric, ...] = (
    SweepMetric("route_max_slope_degrees", "°", "min", "steepest centre-line slope over all routes"),
    SweepMetric("route_mean_slope_degrees", "°", "min", "mean of the per-route mean centre-line slope"),
    SweepMetric("min_corridor_width_hu", "HU", "max", "narrowest effective corridor width under the slope profile"),
    SweepMetric("relief_std_hu", "HU", None, "standard deviation of all terrain heights"),
    SweepMetric("min_base_build_side_hu", "HU", "max", "smaller flat square side at the two bases"),
    SweepMetric("min_resource_build_side_hu", "HU", "max", "smallest flat square side at any resource"),
    SweepMetric("max_clear_sightline_hu", "HU", "min", "longest clear sightline from any observer"),
    SweepMetric("route_visible_area_fraction", "", "min", "mean map fraction seen from route observers"),
    SweepMetric("track_cross_slope_p95_degrees", "°", "min", "95th percentile of the tilt across the drawn tracks"),
    SweepMetric("track_grade_max_degrees", "°", "min", "steepest grade along the drawn tracks"),
    SweepMetric("slope_band_fraction", "", "min", "reachable ground between 22° and the navmesh limit"),
    SweepMetric("footprints_missing", "", "min", "team factory/barracks placements that do not fit (solid props block)"),
)
METRIC_NAMES = tuple(metric.name for metric in METRICS)
DEFAULT_OBJECTIVES = (
    "route_max_slope_degrees",
    "min_corridor_width_hu",
    "max_clear_sightline_hu",
    "route_visible_area_fraction",
)


@dataclass(frozen=True)
class SeedMeasurement:
    seed: int
    values: tuple[tuple[str, float | None], ...]  # in METRICS order
    terrain_connected: bool | None
    unreachable_resources: tuple[str, ...]
    bases_see_each_other: bool | None

    def value(self, name: str) -> float | None:
        for key, value in self.values:
            if key == name:
                return value
        raise KeyError(name)

    @property
    def eligible(self) -> bool:
        """Hard filter for the Pareto front: connected terrain and every resource reachable."""

        return self.terrain_connected is not False and not self.unreachable_resources


@dataclass(frozen=True)
class MetricSpread:
    name: str
    minimum: float | None
    maximum: float | None
    std: float | None
    relative_spread: float | None  # (max - min) / max(|mean|, 1e-9); None if fewer than two values


@dataclass(frozen=True)
class SeedSweepResult:
    seeds: tuple[int, ...]
    objectives: tuple[str, ...]
    measurements: tuple[SeedMeasurement, ...]
    spreads: tuple[MetricSpread, ...]
    pareto_seeds: tuple[int, ...]

    def measurement(self, seed: int) -> SeedMeasurement:
        for item in self.measurements:
            if item.seed == seed:
                return item
        raise KeyError(seed)

    def spread(self, name: str) -> MetricSpread:
        for item in self.spreads:
            if item.name == name:
                return item
        raise KeyError(name)


def _measure(state: ProjectState, sightline_settings: SightlineSettings) -> SeedMeasurement:
    terrain = generate_terrain(state)
    field = terrain.heightfield
    analysis = analyze_terrain(state, terrain, state.terrain_analysis_settings)
    sight = analyze_sightlines(state, terrain, sightline_settings)
    build = measure_build_areas(state, field)
    track = measure_track_profile(state, field)
    band = measure_slope_band(state, field)
    footprints = measure_footprints(state, field, obstacles=solid_prop_obstacles(state, field))
    route_max = max((route.max_centerline_slope_degrees for route in analysis.routes), default=None)
    route_mean = (
        float(np.mean([route.mean_centerline_slope_degrees for route in analysis.routes])) if analysis.routes else None
    )
    widths = [corridor.minimum_effective_width_hu for corridor in analysis.corridor_widths]
    connectivity = analysis.terrain_connectivity
    unreachable: tuple[str, ...] = ()
    connected = None
    if connectivity is not None:
        connected = connectivity.connected_under_slope_threshold
        unreachable = tuple(sorted(set(connectivity.unreachable_from_be) | set(connectivity.unreachable_from_nf)))
    values = {
        "route_max_slope_degrees": route_max,
        "route_mean_slope_degrees": route_mean,
        "min_corridor_width_hu": min(widths) if widths else None,
        "relief_std_hu": analysis.relief.standard_deviation_hu,
        "min_base_build_side_hu": min((area.side_hu for area in build.bases), default=None),
        "min_resource_build_side_hu": min((area.side_hu for area in build.resources), default=None),
        "max_clear_sightline_hu": sight.max_clear_distance_hu,
        "route_visible_area_fraction": sight.route_mean_visible_area_fraction,
        "track_cross_slope_p95_degrees": None if track is None else track.cross_slope_p95_degrees,
        "track_grade_max_degrees": None if track is None else track.grade_max_degrees,
        "slope_band_fraction": None if band is None else band.band_fraction,
        "footprints_missing": float(sum(not item.fits for item in footprints.fits)),
    }
    return SeedMeasurement(
        seed=int(state.seed),
        values=tuple((name, None if values[name] is None else float(values[name])) for name in METRIC_NAMES),
        terrain_connected=connected,
        unreachable_resources=unreachable,
        bases_see_each_other=sight.bases_see_each_other,
    )


def _spread(name: str, measurements: tuple[SeedMeasurement, ...]) -> MetricSpread:
    values = np.array([m.value(name) for m in measurements if m.value(name) is not None], dtype=np.float64)
    if values.size == 0:
        return MetricSpread(name, None, None, None, None)
    minimum, maximum = float(values.min()), float(values.max())
    relative = None if values.size < 2 else (maximum - minimum) / max(abs(float(values.mean())), 1e-9)
    return MetricSpread(name, minimum, maximum, float(values.std()), relative)


def _dominates(a: SeedMeasurement, b: SeedMeasurement, objectives: tuple[str, ...]) -> bool:
    better = False
    for name in objectives:
        prefer = next(metric.prefer for metric in METRICS if metric.name == name)
        va, vb = a.value(name), b.value(name)
        if va is None or vb is None:
            return False
        if prefer == "max":
            va, vb = -va, -vb
        if va > vb:
            return False
        if va < vb:
            better = True
    return better


def pareto_front(measurements: tuple[SeedMeasurement, ...], objectives: tuple[str, ...]) -> tuple[int, ...]:
    """Eligible seeds not dominated by another eligible seed, in input order."""

    candidates = [m for m in measurements if m.eligible]
    return tuple(
        m.seed for m in candidates if not any(_dominates(other, m, objectives) for other in candidates if other is not m)
    )


def sweep_seeds(
    state: ProjectState,
    seeds: tuple[int, ...] | list[int],
    *,
    objectives: tuple[str, ...] = DEFAULT_OBJECTIVES,
    sightline_settings: SightlineSettings | None = None,
) -> SeedSweepResult:
    """Measure ``state`` once per seed. The given state is not modified; only ``seed`` differs per run."""

    seeds = tuple(int(seed) for seed in seeds)
    if not seeds:
        raise TerrainAnalysisError("invalid_seed_sweep", "at least one seed is required", "seed_sweep.seeds")
    if len(seeds) > MAX_SWEEP_SEEDS:
        raise TerrainAnalysisError("invalid_seed_sweep", f"at most {MAX_SWEEP_SEEDS} seeds per sweep", "seed_sweep.seeds")
    if len(set(seeds)) != len(seeds):
        raise TerrainAnalysisError("invalid_seed_sweep", "seeds must be unique", "seed_sweep.seeds")
    objectives = tuple(objectives)
    if not objectives:
        raise TerrainAnalysisError("invalid_seed_sweep", "at least one objective is required", "seed_sweep.objectives")
    for name in objectives:
        metric = next((metric for metric in METRICS if metric.name == name), None)
        if metric is None or metric.prefer is None:
            raise TerrainAnalysisError("invalid_seed_sweep", f"{name} is not an objective metric", "seed_sweep.objectives")
    sightline_settings = sightline_settings or SightlineSettings()
    measurements = tuple(_measure(replace(state, seed=seed, terrain_result=None), sightline_settings) for seed in seeds)
    return SeedSweepResult(
        seeds=seeds,
        objectives=objectives,
        measurements=measurements,
        spreads=tuple(_spread(name, measurements) for name in METRIC_NAMES),
        pareto_seeds=pareto_front(measurements, objectives),
    )


def parse_seed_list(text: str) -> tuple[int, ...]:
    """``"1-5,9,20-22"`` → ``(1, 2, 3, 4, 5, 9, 20, 21, 22)``; order kept, duplicates rejected."""

    seeds: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part[1:]:
            split = part.index("-", 1)
            first, last = int(part[:split]), int(part[split + 1:])
            if last < first:
                raise ValueError(f"invalid seed range {part!r}")
            seeds.extend(range(first, last + 1))
        else:
            seeds.append(int(part))
    if len(set(seeds)) != len(seeds):
        raise ValueError("seed list contains duplicates")
    if not seeds:
        raise ValueError("seed list is empty")
    return tuple(seeds)


__all__ = [
    "DEFAULT_OBJECTIVES",
    "MAX_SWEEP_SEEDS",
    "METRICS",
    "METRIC_NAMES",
    "MetricSpread",
    "SeedMeasurement",
    "SeedSweepResult",
    "SweepMetric",
    "pareto_front",
    "parse_seed_list",
    "sweep_seeds",
]
