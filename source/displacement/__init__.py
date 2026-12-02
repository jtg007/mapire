"""Source-specific displacement sampling and terrain-solid construction."""

from .alpha import patch_alpha_mask, route_alpha_mask, sample_alpha_tile, validate_alpha_mask
from .builder import build_terrain_solid
from .fidelity import (
    ASSUMED_DIAGONAL,
    FidelityReport,
    PointDeviation,
    compare_heightfield_to_export,
    compare_points_to_export,
    find_displacement_side,
)
from .sampler import DisplacementTile, sample_dimension_for_power, sample_heightfield

__all__ = [
    "ASSUMED_DIAGONAL",
    "DisplacementTile",
    "FidelityReport",
    "PointDeviation",
    "build_terrain_solid",
    "compare_heightfield_to_export",
    "compare_points_to_export",
    "find_displacement_side",
    "patch_alpha_mask",
    "route_alpha_mask",
    "sample_alpha_tile",
    "sample_dimension_for_power",
    "sample_heightfield",
    "validate_alpha_mask",
]
