"""Data types, enums, and constants for pure symmetry measurement & repair (D-165)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ..layout import SymmetryMode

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
    include_map_zones: bool = True
    include_mprefabs: bool = True
    include_convex_brushes: bool = True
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
    max_structure_error_hu: float = 0.0
    max_structure_yaw_error_deg: float = 0.0
    unmatched_structures: int = 0
    max_map_zone_error_hu: float = 0.0
    unmatched_map_zones: int = 0
    map_zone_attribute_mismatches: int = 0
    max_mprefab_error_hu: float = 0.0
    max_mprefab_yaw_error_deg: float = 0.0
    unmatched_mprefabs: int = 0
    mprefab_counterpart_mismatches: int = 0
    max_convex_brush_error_hu: float = 0.0
    unmatched_convex_brushes: int = 0
    max_added_entity_error_hu: float = 0.0
    unmatched_added_entities: int = 0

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
            self.max_structure_error_hu,
            self.max_map_zone_error_hu,
            self.max_mprefab_error_hu,
            self.max_convex_brush_error_hu,
            self.max_added_entity_error_hu,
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
            + self.unmatched_structures
            + self.unmatched_map_zones
            + self.unmatched_mprefabs
            + self.unmatched_convex_brushes
            + self.unmatched_added_entities
        )

    @property
    def is_symmetric(self) -> bool:
        return (
            self.max_position_error_hu <= _SYMMETRY_TOL_HU
            and self.max_route_width_error_hu <= _SYMMETRY_TOL_HU
            and self.max_prop_yaw_error_deg <= _SYMMETRY_TOL_HU
            and self.max_structure_yaw_error_deg <= _SYMMETRY_TOL_HU
            and self.max_mprefab_yaw_error_deg <= _SYMMETRY_TOL_HU
            and self.map_zone_attribute_mismatches == 0
            and self.mprefab_counterpart_mismatches == 0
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
    structures_balanced: int = 0
    structures_snapped_axis: int = 0
    structures_mirrored: int = 0
    map_zones_balanced: int = 0
    map_zones_snapped_axis: int = 0
    map_zones_mirrored: int = 0
    mprefabs_balanced: int = 0
    mprefabs_snapped_axis: int = 0
    mprefabs_mirrored: int = 0
    convex_brushes_balanced: int = 0
    convex_brushes_snapped_axis: int = 0
    convex_brushes_mirrored: int = 0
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


@dataclass(frozen=True)
class _NodeMatchResult:
    pairs: tuple[tuple[int, int], ...]
    axis_indices: tuple[int, ...]
    unmatched_indices: tuple[int, ...]
