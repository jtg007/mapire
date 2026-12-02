"""Headless deterministic terrain generation for Terrain Generator V2."""

from .generator import TerrainGenerator, apply_sculpt_strokes_to_terrain, generate_terrain
from .heightfield import GridSampling, GridSpec, HeightField, SamplingPolicy
from .results import TerrainMetadata, TerrainResult
from .sculpt import apply_sculpt_stroke, apply_sculpt_strokes
from .road import (
    GradeViolation,
    RoadError,
    RoadProfile,
    apply_road,
    find_grade_violations,
    longitudinal_profile,
    road_mask,
    road_surface_height,
)

__all__ = [
    "GradeViolation",
    "GridSampling",
    "GridSpec",
    "HeightField",
    "RoadError",
    "RoadProfile",
    "SamplingPolicy",
    "TerrainGenerator",
    "TerrainMetadata",
    "TerrainResult",
    "apply_road",
    "apply_sculpt_stroke",
    "apply_sculpt_strokes",
    "apply_sculpt_strokes_to_terrain",
    "find_grade_violations",
    "generate_terrain",
    "longitudinal_profile",
    "road_mask",
    "road_surface_height",
]
