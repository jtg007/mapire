"""Source-side traversal and orchestration for all imported map solids."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator

from core.imported_map import (
    AxisAlignedBounds3D,
    GeometryDiagnostic,
    ImportedEntity,
    ImportedMapGeometryAnalysisResult,
    ImportedMapGeometryAnalysisCoverage,
    ImportedMapDisplacementCoverageEntry,
    ImportedMapGeometryDiagnosticCodeCount,
    ImportedMapScene,
    ImportedMapSolidGeometryAnalysisEntry,
    ImportedSolid,
    ImportedSolidGeometryAnalysisConfig,
    ImportedSolidOwnerKind,
    Point3D,
    SourceRef,
    Vector3D,
    validate_imported_map_geometry_analysis_coverage,
)

from .solid_analysis import analyze_imported_solid_geometry


def _iter_scene_solids(
    imported_scene: ImportedMapScene,
) -> Iterator[
    tuple[
        ImportedSolidOwnerKind,
        int | None,
        int,
        ImportedSolid,
        ImportedEntity | None,
    ]
]:
    for solid_index, imported_solid in enumerate(imported_scene.world.solids):
        yield (
            ImportedSolidOwnerKind.WORLD,
            None,
            solid_index,
            imported_solid,
            None,
        )

    for entity_index, entity in enumerate(imported_scene.entities):
        for solid_index, imported_solid in enumerate(entity.solids):
            yield (
                ImportedSolidOwnerKind.BRUSH_ENTITY,
                entity_index,
                solid_index,
                imported_solid,
                entity,
            )


def _aggregate_bounds(
    entries: Iterable[ImportedMapSolidGeometryAnalysisEntry],
) -> AxisAlignedBounds3D | None:
    contributing_bounds = tuple(
        entry.analysis.spatial_summary_result.summary.bounds
        for entry in entries
        if entry.analysis.spatial_summary_result is not None
        and entry.analysis.spatial_summary_result.summary is not None
    )
    if not contributing_bounds:
        return None

    minimum = Point3D(
        min(bounds.minimum.x for bounds in contributing_bounds),
        min(bounds.minimum.y for bounds in contributing_bounds),
        min(bounds.minimum.z for bounds in contributing_bounds),
    )
    maximum = Point3D(
        max(bounds.maximum.x for bounds in contributing_bounds),
        max(bounds.maximum.y for bounds in contributing_bounds),
        max(bounds.maximum.z for bounds in contributing_bounds),
    )
    size = Vector3D(
        maximum.x - minimum.x,
        maximum.y - minimum.y,
        maximum.z - minimum.z,
    )
    center = Point3D(
        (minimum.x + maximum.x) / 2,
        (minimum.y + maximum.y) / 2,
        (minimum.z + maximum.z) / 2,
    )
    half_extents = Vector3D(
        size.x / 2,
        size.y / 2,
        size.z / 2,
    )
    diagonal_length = math.sqrt(
        size.x * size.x + size.y * size.y + size.z * size.z
    )
    volume = size.x * size.y * size.z
    return AxisAlignedBounds3D(
        minimum=minimum,
        maximum=maximum,
        size=size,
        center=center,
        half_extents=half_extents,
        diagonal_length=diagonal_length,
        volume=volume,
    )


def _diagnostic_code_counts(
    diagnostics: Iterable[GeometryDiagnostic],
) -> tuple[ImportedMapGeometryDiagnosticCodeCount, ...]:
    counts: dict[str, int] = {}
    code_order: list[str] = []
    for diagnostic in diagnostics:
        if diagnostic.code not in counts:
            code_order.append(diagnostic.code)
            counts[diagnostic.code] = 0
        counts[diagnostic.code] += 1
    return tuple(
        ImportedMapGeometryDiagnosticCodeCount(code=code, count=counts[code])
        for code in code_order
    )


def _build_displacement_coverage(
    entries: tuple[ImportedMapSolidGeometryAnalysisEntry, ...],
) -> ImportedMapGeometryAnalysisCoverage:
    coverage_entries: list[ImportedMapDisplacementCoverageEntry] = []
    displacement_side_refs: list[SourceRef] = []
    affected_analysis_indices: list[int] = []
    for solid_entry in entries:
        for side_index, imported_side in enumerate(solid_entry.imported_solid.sides):
            for displacement_ref in imported_side.displacement_refs:
                coverage_entries.append(
                    ImportedMapDisplacementCoverageEntry(
                        solid_analysis_index=solid_entry.analysis_index,
                        side_index=side_index,
                        solid_entry=solid_entry,
                        imported_side=imported_side,
                        displacement_ref=displacement_ref,
                    )
                )
                displacement_side_refs.append(displacement_ref)
                if solid_entry.analysis_index not in affected_analysis_indices:
                    affected_analysis_indices.append(solid_entry.analysis_index)
    return ImportedMapGeometryAnalysisCoverage(
        displacement_entries=tuple(coverage_entries),
        displacement_side_refs=tuple(displacement_side_refs),
        displacement_affected_analysis_indices=tuple(affected_analysis_indices),
        displacement_side_count=len(coverage_entries),
        displacement_affected_solid_count=len(affected_analysis_indices),
        validates_base_brush_geometry=True,
        validates_displacement_surface_geometry=False,
    )


def analyze_imported_map_geometry(
    imported_scene: ImportedMapScene,
    *,
    config: ImportedSolidGeometryAnalysisConfig,
) -> ImportedMapGeometryAnalysisResult:
    """Analyze every world and brush-entity solid in scene order.

    The function delegates all per-solid geometry work to C5A exactly once
    per discovered solid. Structural ``ValueError`` exceptions intentionally
    propagate without returning a partial map result.
    """

    entries: list[ImportedMapSolidGeometryAnalysisEntry] = []
    diagnostics: list[GeometryDiagnostic] = []
    world_solid_count = 0
    brush_entity_solid_count = 0

    for (
        owner_kind,
        entity_index,
        solid_index,
        imported_solid,
        owner_entity,
    ) in _iter_scene_solids(imported_scene):
        analysis = analyze_imported_solid_geometry(
            imported_solid,
            config=config,
        )
        entry = ImportedMapSolidGeometryAnalysisEntry(
            analysis_index=len(entries),
            owner_kind=owner_kind,
            entity_index=entity_index,
            solid_index_within_owner=solid_index,
            imported_solid=imported_solid,
            owner_entity=owner_entity,
            analysis=analysis,
        )
        entries.append(entry)
        diagnostics.extend(analysis.diagnostics)
        if owner_kind is ImportedSolidOwnerKind.WORLD:
            world_solid_count += 1
        else:
            brush_entity_solid_count += 1

    solid_entries = tuple(entries)
    solid_count = len(solid_entries)
    spatial_summary_solid_count = sum(
        entry.analysis.spatial_summary_result is not None
        and entry.analysis.spatial_summary_result.summary is not None
        for entry in solid_entries
    )
    closed_convex_non_degenerate_candidate_count = sum(
        entry.analysis.solid_validation_result is not None
        and entry.analysis.solid_validation_result.validation is not None
        and entry.analysis.solid_validation_result.validation.forms_closed_convex_non_degenerate_solid_candidate
        for entry in solid_entries
    )
    completed_pipeline_solid_count = sum(
        entry.analysis.completed_all_stages for entry in solid_entries
    )
    solids_with_diagnostics_count = sum(
        bool(entry.analysis.diagnostics) for entry in solid_entries
    )
    bounds_contributing_solid_count = spatial_summary_solid_count
    bounds_excluded_solid_count = solid_count - bounds_contributing_solid_count
    bounds_cover_all_solids = (
        solid_count > 0 and bounds_contributing_solid_count == solid_count
    )
    flattened_diagnostics = tuple(diagnostics)
    coverage = _build_displacement_coverage(solid_entries)
    result = ImportedMapGeometryAnalysisResult(
        imported_scene=imported_scene,
        config=config,
        solid_entries=solid_entries,
        map_bounds=_aggregate_bounds(solid_entries),
        diagnostics=flattened_diagnostics,
        diagnostic_code_counts=_diagnostic_code_counts(flattened_diagnostics),
        world_solid_count=world_solid_count,
        brush_entity_solid_count=brush_entity_solid_count,
        solid_count=solid_count,
        completed_pipeline_solid_count=completed_pipeline_solid_count,
        spatial_summary_solid_count=spatial_summary_solid_count,
        closed_convex_non_degenerate_candidate_count=(
            closed_convex_non_degenerate_candidate_count
        ),
        solids_with_diagnostics_count=solids_with_diagnostics_count,
        bounds_contributing_solid_count=bounds_contributing_solid_count,
        bounds_excluded_solid_count=bounds_excluded_solid_count,
        bounds_cover_all_solids=bounds_cover_all_solids,
        coverage=coverage,
    )
    validate_imported_map_geometry_analysis_coverage(result)
    return result


__all__ = [
    "analyze_imported_map_geometry",
]
