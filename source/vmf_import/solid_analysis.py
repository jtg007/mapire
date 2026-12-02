"""Source-to-Core orchestration for one imported solid."""

from __future__ import annotations

from collections.abc import Iterable

from core.imported_map import (
    GeometryDiagnostic,
    ImportedSolid,
    ImportedSolidGeometryAnalysisConfig,
    ImportedSolidGeometryAnalysisResult,
    VMF_GEOMETRY_FACE_VALIDATION_EPSILON_INVALID,
    VMF_GEOMETRY_INTERSECTION_EPSILON_INVALID,
    VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID,
    build_imported_solid_face_candidates,
    classify_solid_intersection_candidates,
    compute_imported_solid_spatial_summary,
    describe_imported_solid_plane_vertex_candidate_incidence,
    describe_imported_solid_vertex_candidate_set_plane_incidence,
    enumerate_solid_plane_intersections,
    evaluate_solid_candidate_halfspace_containment,
    group_satisfying_candidate_positions,
    materialize_imported_solid_vertex_candidates,
    partition_solid_candidate_containment,
    validate_imported_solid_convexity_and_volume,
    validate_imported_solid_face_candidates,
    validate_imported_solid_shell_topology,
)

from .solid_geometry_reader import SolidPlaneParseResult, parse_imported_solid_planes


def _deduplicate_diagnostics(
    diagnostics: Iterable[GeometryDiagnostic],
) -> tuple[GeometryDiagnostic, ...]:
    """Keep the first immutable-value occurrence in pipeline order."""

    retained: list[GeometryDiagnostic] = []
    for diagnostic in diagnostics:
        if diagnostic not in retained:
            retained.append(diagnostic)
    return tuple(retained)


def _has_diagnostic_code(result: object, code: str) -> bool:
    diagnostics = getattr(result, "diagnostics")
    return any(diagnostic.code == code for diagnostic in diagnostics)


def analyze_imported_solid_geometry(
    imported_solid: ImportedSolid,
    *,
    config: ImportedSolidGeometryAnalysisConfig,
) -> ImportedSolidGeometryAnalysisResult:
    """Run the existing single-solid geometry stages once in pipeline order.

    The function only coordinates Source parsing and Core stage APIs.  Each
    successful stage result is retained by identity; existing structural
    ``ValueError`` exceptions are intentionally allowed to propagate.
    """

    plane_parse_result: SolidPlaneParseResult = parse_imported_solid_planes(
        imported_solid
    )
    diagnostics: list[GeometryDiagnostic] = list(plane_parse_result.diagnostics)

    intersection_candidate_result = None
    candidate_classification_result = None
    containment_result = None
    containment_partition = None
    position_grouping_result = None
    vertex_candidate_set = None
    vertex_incidence_set = None
    plane_incidence_set = None
    face_candidate_build_result = None
    face_validation_result = None
    shell_topology_result = None
    solid_validation_result = None
    spatial_summary_result = None

    def finish(*, completed_all_stages: bool) -> ImportedSolidGeometryAnalysisResult:
        return ImportedSolidGeometryAnalysisResult(
            imported_solid=imported_solid,
            config=config,
            plane_parse_result=plane_parse_result,
            intersection_candidate_result=intersection_candidate_result,
            candidate_classification_result=candidate_classification_result,
            containment_result=containment_result,
            containment_partition=containment_partition,
            position_grouping_result=position_grouping_result,
            vertex_candidate_set=vertex_candidate_set,
            vertex_incidence_set=vertex_incidence_set,
            plane_incidence_set=plane_incidence_set,
            face_candidate_build_result=face_candidate_build_result,
            face_validation_result=face_validation_result,
            shell_topology_result=shell_topology_result,
            solid_validation_result=solid_validation_result,
            spatial_summary_result=spatial_summary_result,
            diagnostics=_deduplicate_diagnostics(diagnostics),
            completed_all_stages=completed_all_stages,
        )

    plane_set = plane_parse_result.plane_set
    if plane_set is None:
        return finish(completed_all_stages=False)

    intersection_candidate_result = enumerate_solid_plane_intersections(
        plane_set,
        determinant_epsilon=config.determinant_epsilon,
    )
    diagnostics.extend(intersection_candidate_result.diagnostics)
    if _has_diagnostic_code(
        intersection_candidate_result,
        VMF_GEOMETRY_INTERSECTION_EPSILON_INVALID,
    ):
        return finish(completed_all_stages=False)

    candidate_classification_result = classify_solid_intersection_candidates(
        intersection_candidate_result,
        plane_set,
        epsilon=config.classification_epsilon,
    )
    diagnostics.extend(candidate_classification_result.diagnostics)
    if _has_diagnostic_code(
        candidate_classification_result,
        VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID,
    ):
        return finish(completed_all_stages=False)

    containment_result = evaluate_solid_candidate_halfspace_containment(
        candidate_classification_result
    )
    diagnostics.extend(containment_result.diagnostics)

    containment_partition = partition_solid_candidate_containment(
        containment_result
    )
    diagnostics.extend(containment_partition.diagnostics)

    position_grouping_result = group_satisfying_candidate_positions(
        containment_partition,
        position_epsilon=config.position_epsilon,
    )
    diagnostics.extend(position_grouping_result.diagnostics)
    if position_grouping_result.grouping is None:
        return finish(completed_all_stages=False)

    vertex_candidate_set = materialize_imported_solid_vertex_candidates(
        position_grouping_result.grouping
    )
    vertex_incidence_set = (
        describe_imported_solid_vertex_candidate_set_plane_incidence(
            vertex_candidate_set
        )
    )
    plane_incidence_set = describe_imported_solid_plane_vertex_candidate_incidence(
        plane_set,
        vertex_incidence_set,
    )
    face_candidate_build_result = build_imported_solid_face_candidates(
        plane_incidence_set
    )
    diagnostics.extend(face_candidate_build_result.diagnostics)

    face_validation_result = validate_imported_solid_face_candidates(
        face_candidate_build_result,
        polygon_epsilon=config.polygon_epsilon,
    )
    diagnostics.extend(face_validation_result.diagnostics)
    if _has_diagnostic_code(
        face_validation_result,
        VMF_GEOMETRY_FACE_VALIDATION_EPSILON_INVALID,
    ):
        return finish(completed_all_stages=False)

    shell_topology_result = validate_imported_solid_shell_topology(
        face_validation_result
    )
    diagnostics.extend(shell_topology_result.diagnostics)

    solid_validation_result = validate_imported_solid_convexity_and_volume(
        shell_topology_result,
        volume_epsilon=config.volume_epsilon,
    )
    diagnostics.extend(solid_validation_result.diagnostics)

    spatial_summary_result = compute_imported_solid_spatial_summary(
        solid_validation_result
    )
    diagnostics.extend(spatial_summary_result.diagnostics)
    return finish(completed_all_stages=True)


__all__ = [
    "analyze_imported_solid_geometry",
]
