"""Immutable models for imported-map solid geometry analysis."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .diagnostics import GeometryDiagnostic
from .model import (
    ImportedEntity,
    ImportedMapScene,
    ImportedSide,
    ImportedSolid,
    SourceRef,
)
from .solid_analysis import (
    ImportedSolidGeometryAnalysisConfig,
    ImportedSolidGeometryAnalysisResult,
)
from .solid_bounds import AxisAlignedBounds3D


class ImportedSolidOwnerKind(str, Enum):
    """The structural owner of one imported brush solid."""

    WORLD = "world"
    BRUSH_ENTITY = "brush_entity"


@dataclass(frozen=True)
class ImportedMapSolidGeometryAnalysisEntry:
    """One independently inspectable C5A result in deterministic map order."""

    analysis_index: int
    owner_kind: ImportedSolidOwnerKind
    entity_index: int | None
    solid_index_within_owner: int
    imported_solid: ImportedSolid
    owner_entity: ImportedEntity | None
    analysis: ImportedSolidGeometryAnalysisResult


@dataclass(frozen=True)
class ImportedMapGeometryDiagnosticCodeCount:
    """Count of one diagnostic code in the flattened map overview."""

    code: str
    count: int


@dataclass(frozen=True)
class ImportedMapDisplacementCoverageEntry:
    """One retained displacement definition in C5B map-analysis order."""

    solid_analysis_index: int
    side_index: int
    solid_entry: ImportedMapSolidGeometryAnalysisEntry
    imported_side: ImportedSide
    displacement_ref: SourceRef


@dataclass(frozen=True)
class ImportedMapGeometryAnalysisCoverage:
    """Immutable capability coverage for one imported-map analysis."""

    displacement_entries: tuple[ImportedMapDisplacementCoverageEntry, ...]
    displacement_side_refs: tuple[SourceRef, ...]
    displacement_affected_analysis_indices: tuple[int, ...]
    displacement_side_count: int
    displacement_affected_solid_count: int
    validates_base_brush_geometry: bool
    validates_displacement_surface_geometry: bool


@dataclass(frozen=True)
class ImportedMapGeometryAnalysisResult:
    """Complete immutable result for one imported scene's solid analysis."""

    imported_scene: ImportedMapScene
    config: ImportedSolidGeometryAnalysisConfig
    solid_entries: tuple[ImportedMapSolidGeometryAnalysisEntry, ...]
    map_bounds: AxisAlignedBounds3D | None
    diagnostics: tuple[GeometryDiagnostic, ...]
    diagnostic_code_counts: tuple[ImportedMapGeometryDiagnosticCodeCount, ...]
    world_solid_count: int
    brush_entity_solid_count: int
    solid_count: int
    completed_pipeline_solid_count: int
    spatial_summary_solid_count: int
    closed_convex_non_degenerate_candidate_count: int
    solids_with_diagnostics_count: int
    bounds_contributing_solid_count: int
    bounds_excluded_solid_count: int
    bounds_cover_all_solids: bool
    coverage: ImportedMapGeometryAnalysisCoverage


def _require_coverage(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_imported_map_geometry_analysis_coverage(
    map_analysis: ImportedMapGeometryAnalysisResult,
) -> None:
    """Validate coverage provenance and count invariants without geometry work."""

    coverage = map_analysis.coverage
    entries = map_analysis.solid_entries
    _require_coverage(
        isinstance(coverage, ImportedMapGeometryAnalysisCoverage),
        "map-analysis coverage has an invalid model",
    )
    _require_coverage(
        isinstance(coverage.displacement_entries, tuple),
        "map-analysis displacement entries must be a tuple",
    )
    _require_coverage(
        isinstance(coverage.displacement_side_refs, tuple),
        "map-analysis displacement references must be a tuple",
    )
    _require_coverage(
        isinstance(coverage.displacement_affected_analysis_indices, tuple),
        "map-analysis displacement solid indices must be a tuple",
    )
    _require_coverage(
        coverage.validates_base_brush_geometry is True,
        "map-analysis base-brush coverage flag must be true",
    )
    _require_coverage(
        coverage.validates_displacement_surface_geometry is False,
        "map-analysis displacement-surface coverage flag must be false",
    )
    _require_coverage(
        coverage.displacement_side_count == len(coverage.displacement_entries),
        "map-analysis displacement side count does not match entries",
    )
    _require_coverage(
        coverage.displacement_side_count == len(coverage.displacement_side_refs),
        "map-analysis displacement side count does not match references",
    )
    _require_coverage(
        coverage.displacement_affected_solid_count
        == len(coverage.displacement_affected_analysis_indices),
        "map-analysis displacement solid count does not match indices",
    )
    _require_coverage(
        all(
            isinstance(value, int) and not isinstance(value, bool) and value >= 0
            for value in (
                coverage.displacement_side_count,
                coverage.displacement_affected_solid_count,
                *coverage.displacement_affected_analysis_indices,
            )
        ),
        "map-analysis displacement counts and indices must be non-negative integers",
    )
    _require_coverage(
        len(set(coverage.displacement_affected_analysis_indices))
        == len(coverage.displacement_affected_analysis_indices),
        "map-analysis displacement solid indices must be unique",
    )

    expected_refs: list[SourceRef] = []
    expected_affected_indices: list[int] = []
    for coverage_entry in coverage.displacement_entries:
        _require_coverage(
            isinstance(coverage_entry, ImportedMapDisplacementCoverageEntry),
            "map-analysis displacement entry has an invalid model",
        )
        analysis_index = coverage_entry.solid_analysis_index
        _require_coverage(
            isinstance(analysis_index, int) and not isinstance(analysis_index, bool),
            "displacement coverage solid index must be an integer",
        )
        _require_coverage(
            0 <= analysis_index < len(entries),
            "displacement coverage solid index is outside map analysis",
        )
        solid_entry = entries[analysis_index]
        _require_coverage(
            solid_entry.analysis_index == analysis_index,
            "displacement coverage solid index does not match its entry",
        )
        _require_coverage(
            coverage_entry.solid_entry is solid_entry,
            "displacement coverage does not retain the exact solid entry",
        )
        _require_coverage(
            any(
                solid_entry.imported_solid is imported_solid
                for imported_solid in map_analysis.imported_scene.world.solids
            )
            or any(
                any(
                    solid_entry.imported_solid is imported_solid
                    for imported_solid in entity.solids
                )
                for entity in map_analysis.imported_scene.entities
            ),
            "displacement coverage solid does not belong to the retained scene",
        )
        side_index = coverage_entry.side_index
        _require_coverage(
            isinstance(side_index, int) and not isinstance(side_index, bool),
            "displacement coverage side index must be an integer",
        )
        _require_coverage(
            0 <= side_index < len(solid_entry.imported_solid.sides),
            "displacement coverage side index is outside its solid",
        )
        imported_side = solid_entry.imported_solid.sides[side_index]
        _require_coverage(
            coverage_entry.imported_side is imported_side,
            "displacement coverage does not retain the exact imported side",
        )
        matching_refs = imported_side.displacement_refs
        _require_coverage(
            isinstance(coverage_entry.displacement_ref, SourceRef),
            "map-analysis displacement reference has an invalid model",
        )
        _require_coverage(
            any(ref is coverage_entry.displacement_ref for ref in matching_refs),
            "displacement coverage does not retain a side displacement reference",
        )
        displacement_ref = coverage_entry.displacement_ref
        side_ref = imported_side.source_ref
        _require_coverage(
            displacement_ref.section_name == "dispinfo",
            "displacement coverage reference must identify a dispinfo block",
        )
        _require_coverage(
            displacement_ref.object_id is None,
            "displacement coverage reference must not invent an object id",
        )
        _require_coverage(
            (
                displacement_ref.entity_id,
                displacement_ref.solid_id,
                displacement_ref.side_id,
            )
            == (side_ref.entity_id, side_ref.solid_id, side_ref.side_id),
            "displacement coverage reference does not match side provenance",
        )
        expected_refs.append(displacement_ref)
        if analysis_index not in expected_affected_indices:
            expected_affected_indices.append(analysis_index)

    _require_coverage(
        tuple(expected_refs) == coverage.displacement_side_refs,
        "map-analysis displacement references are out of coverage order",
    )
    _require_coverage(
        all(
            retained is expected
            for retained, expected in zip(
                coverage.displacement_side_refs,
                expected_refs,
            )
        ),
        "map-analysis displacement references do not retain source objects",
    )
    _require_coverage(
        tuple(expected_affected_indices)
        == coverage.displacement_affected_analysis_indices,
        "map-analysis displacement solid indices are out of first-occurrence order",
    )


__all__ = [
    "ImportedMapDisplacementCoverageEntry",
    "ImportedMapGeometryAnalysisCoverage",
    "ImportedMapGeometryAnalysisResult",
    "ImportedMapGeometryDiagnosticCodeCount",
    "ImportedMapSolidGeometryAnalysisEntry",
    "ImportedSolidOwnerKind",
    "validate_imported_map_geometry_analysis_coverage",
]
