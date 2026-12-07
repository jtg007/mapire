"""Headless deterministic terrain generation for Terrain Generator V2."""

from .generator import TerrainGenerator, apply_sculpt_strokes_to_terrain, generate_terrain
from .grade_ramp import (
    RAMP_DECK_WIDTH_FRACTION,
    RAMP_DRIVABLE_MAX_DEG,
    RAMP_END_FEATHER_FRACTION,
    RAMP_STEEP_MAX_DEG,
    RampMetrics,
    apply_ramp_stroke,
    apply_roughen_stroke,
    classify_ramp_slope,
    measure_ramp_metrics,
    measure_ramp_metrics_on_field,
)
from .heightfield import GridSampling, GridSpec, HeightField, SamplingPolicy
from .ramps import DEFAULT_BANK_SLOPE_DEG, DEFAULT_RAMP_MAX_SLOPE_DEG, carve_route_ramps
from .results import TerrainMetadata, TerrainResult
from .sculpt import apply_sculpt_stroke, apply_sculpt_strokes, plateau_target_height_hu, sculpt_falloff_weights
from .road import (
    GradeViolation,
    RoadError,
    RoadProfile,
    apply_element_height_variation,
    apply_road,
    carve_protected_routes,
    find_grade_violations,
    longitudinal_profile,
    road_mask,
    road_surface_height,
)

__all__ = [
    "DEFAULT_BANK_SLOPE_DEG",
    "DEFAULT_RAMP_MAX_SLOPE_DEG",
    "GradeViolation",
    "GridSampling",
    "GridSpec",
    "HeightField",
    "RAMP_DECK_WIDTH_FRACTION",
    "RAMP_DRIVABLE_MAX_DEG",
    "RAMP_END_FEATHER_FRACTION",
    "RAMP_STEEP_MAX_DEG",
    "RampMetrics",
    "RoadError",
    "RoadProfile",
    "SamplingPolicy",
    "TerrainGenerator",
    "TerrainMetadata",
    "TerrainResult",
    "apply_element_height_variation",
    "apply_ramp_stroke",
    "apply_road",
    "apply_roughen_stroke",
    "apply_sculpt_stroke",
    "apply_sculpt_strokes",
    "apply_sculpt_strokes_to_terrain",
    "carve_protected_routes",
    "carve_route_ramps",
    "classify_ramp_slope",
    "find_grade_violations",
    "generate_terrain",
    "longitudinal_profile",
    "measure_ramp_metrics",
    "measure_ramp_metrics_on_field",
    "plateau_target_height_hu",
    "road_mask",
    "road_surface_height",
    "sculpt_falloff_weights",
]
