"""Focused tests for PHA-C4B provisional face-candidate validation."""

from dataclasses import FrozenInstanceError, replace
import math

import pytest

import core.imported_map.face_validation as face_validation_module
from core.imported_map import (
    FaceEdgeIntersection,
    ImportedSolidFaceCandidateBuildResult,
    ImportedSolidFaceCandidateValidationResult,
    Point3D,
    ProvisionalFaceValidationStatus,
    ProvisionalFaceWinding,
    VMF_GEOMETRY_FACE_CANDIDATE_DEGENERATE_AREA,
    VMF_GEOMETRY_FACE_CANDIDATE_NON_CONVEX,
    VMF_GEOMETRY_FACE_CANDIDATE_SELF_INTERSECTION,
    VMF_GEOMETRY_FACE_CANDIDATE_TOO_FEW_VERTICES,
    VMF_GEOMETRY_FACE_VALIDATION_EPSILON_INVALID,
    build_imported_solid_face_candidates,
    validate_imported_solid_face_candidates,
)
from tests.test_imported_solid_face_candidates import (
    _cube_plane_set,
    _direct_incidence_set,
)


def _world_from_local(
    local_points: tuple[tuple[float, float], ...],
) -> tuple[Point3D, ...]:
    """Convert local (u, v) points to world points on the z=0 source plane."""

    return tuple(Point3D(v, -u, 0.0) for u, v in local_points)


def _build_for_local_points(
    local_points: tuple[tuple[float, float], ...],
) -> ImportedSolidFaceCandidateBuildResult:
    source = _direct_incidence_set((_world_from_local(local_points),))
    result = build_imported_solid_face_candidates(source)
    assert result.face_candidate_count == 1
    return result


def _build_with_vertex_order(
    local_points: tuple[tuple[float, float], ...],
    vertex_order: tuple[int, ...],
) -> ImportedSolidFaceCandidateBuildResult:
    result = _build_for_local_points(local_points)
    face = result.face_candidates[0]
    by_vertex_index = {
        incident.vertex_index: incident
        for incident in face.source_plane_incidence.incident_vertices
    }
    ordered_vertices = tuple(by_vertex_index[index] for index in vertex_order)
    replacement_face = replace(
        face,
        ordered_incident_vertices=ordered_vertices,
        vertex_count=len(ordered_vertices),
    )
    replacement_entry = replace(
        result.entries[0],
        face_candidate=replacement_face,
    )
    return replace(
        result,
        entries=(replacement_entry,),
        face_candidates=(replacement_face,),
    )


def _validate(
    local_points: tuple[tuple[float, float], ...],
    *,
    vertex_order: tuple[int, ...] | None = None,
    polygon_epsilon: float = 0.0,
) -> ImportedSolidFaceCandidateValidationResult:
    if vertex_order is None:
        vertex_order = tuple(range(len(local_points)))
    build_result = _build_with_vertex_order(local_points, vertex_order)
    return validate_imported_solid_face_candidates(
        build_result,
        polygon_epsilon=polygon_epsilon,
    )


def test_empty_c4a_result_produces_empty_c4b_result() -> None:
    source = _direct_incidence_set(())
    build_result = build_imported_solid_face_candidates(source)

    result = validate_imported_solid_face_candidates(
        build_result,
        polygon_epsilon=0.0,
    )

    assert isinstance(result, ImportedSolidFaceCandidateValidationResult)
    assert result.source_build_result is build_result
    assert result.entries == ()
    assert result.validations == ()
    assert result.plane_count == 0
    assert result.available_face_candidate_count == 0
    assert result.unavailable_face_candidate_count == 0
    assert result.passed_face_candidate_count == 0
    assert result.failed_face_candidate_count == 0
    assert result.diagnostics == ()


def test_unavailable_c4a_entry_is_retained_without_duplicate_diagnostic() -> None:
    build_result = build_imported_solid_face_candidates(_direct_incidence_set(((),)))

    result = validate_imported_solid_face_candidates(
        build_result,
        polygon_epsilon=0.0,
    )

    assert len(result.entries) == 1
    assert result.entries[0].source_build_entry is build_result.entries[0]
    assert result.entries[0].validation is None
    assert result.entries[0].diagnostics is build_result.entries[0].diagnostics
    assert result.diagnostics == build_result.diagnostics
    assert [diagnostic.code for diagnostic in result.diagnostics] == [
        VMF_GEOMETRY_FACE_CANDIDATE_TOO_FEW_VERTICES
    ]
    assert result.available_face_candidate_count == 0
    assert result.unavailable_face_candidate_count == 1
    assert result.passed_face_candidate_count == 0
    assert result.failed_face_candidate_count == 0


def test_valid_triangle_area_winding_and_turn_metrics() -> None:
    result = _validate(((0.0, 0.0), (2.0, 0.0), (0.0, 1.0)))

    validation = result.validations[0]
    assert validation.signed_area == 1.0
    assert validation.absolute_area == 1.0
    assert validation.winding is ProvisionalFaceWinding.COUNTER_CLOCKWISE
    assert validation.status is ProvisionalFaceValidationStatus.PASSED
    assert validation.positive_turn_count == 3
    assert validation.negative_turn_count == 0
    assert validation.collinear_turn_count == 0
    assert validation.has_non_degenerate_area is True
    assert validation.has_self_intersection is False
    assert validation.is_convex is True
    assert validation.passes_provisional_polygon_checks is True
    assert result.diagnostics == ()


def test_valid_square_and_more_than_four_vertex_polygon_pass() -> None:
    square = _validate(
        ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)),
    )
    pentagon = _validate(
        ((0.0, -2.0), (1.9, -0.6), (1.2, 1.6), (-1.2, 1.6), (-1.9, -0.6)),
    )

    assert square.validations[0].absolute_area == 4.0
    assert square.validations[0].passes_provisional_polygon_checks is True
    assert len(pentagon.validations[0].local_vertices) == 5
    assert pentagon.validations[0].is_convex is True
    assert pentagon.validations[0].passes_provisional_polygon_checks is True


def test_clockwise_polygon_is_described_without_reversal() -> None:
    local_points = (
        (-1.0, -1.0),
        (1.0, -1.0),
        (1.0, 1.0),
        (-1.0, 1.0),
    )
    result = _validate(local_points, vertex_order=(0, 3, 2, 1))

    validation = result.validations[0]
    assert validation.winding is ProvisionalFaceWinding.CLOCKWISE
    assert validation.signed_area == -4.0
    assert validation.passes_provisional_polygon_checks is True
    assert [
        vertex.source_incident_vertex.vertex_index
        for vertex in validation.local_vertices
    ] == [0, 3, 2, 1]


@pytest.mark.parametrize(
    ("area", "epsilon", "winding"),
    [
        (1.0, 0.0, ProvisionalFaceWinding.COUNTER_CLOCKWISE),
        (1.0, 1.0, ProvisionalFaceWinding.DEGENERATE),
        (1.0, 0.999999, ProvisionalFaceWinding.COUNTER_CLOCKWISE),
        (-1.0, 1.0, ProvisionalFaceWinding.DEGENERATE),
    ],
)
def test_winding_classification_uses_inclusive_polygon_epsilon_boundary(
    area: float,
    epsilon: float,
    winding: ProvisionalFaceWinding,
) -> None:
    result = _validate(
        ((0.0, 0.0), (2.0, 0.0), (0.0, area)),
        polygon_epsilon=epsilon,
    )

    assert result.validations[0].winding is winding
    assert result.validations[0].absolute_area == abs(area)


def test_zero_and_near_zero_area_are_degenerate_without_other_diagnostics() -> None:
    zero = _validate(((0.0, 0.0), (1.0, 0.0), (2.0, 0.0)))
    near_zero = _validate(
        ((0.0, 0.0), (2.0, 0.0), (0.0, 0.000001)),
        polygon_epsilon=0.000001,
    )

    for result in (zero, near_zero):
        validation = result.validations[0]
        assert validation.winding is ProvisionalFaceWinding.DEGENERATE
        assert validation.has_non_degenerate_area is False
        assert validation.edge_intersections == ()
        assert validation.has_self_intersection is False
        assert validation.is_convex is False
        assert validation.passes_provisional_polygon_checks is False
        assert validation.status is ProvisionalFaceValidationStatus.DEGENERATE_AREA
        assert [diagnostic.code for diagnostic in result.diagnostics] == [
            VMF_GEOMETRY_FACE_CANDIDATE_DEGENERATE_AREA
        ]


def test_bow_tie_detects_all_non_adjacent_intersections() -> None:
    result = _validate(
        ((5.0, 6.0), (8.0, -6.0), (-5.0, 4.0), (3.0, -2.0), (-6.0, -2.0)),
    )

    validation = result.validations[0]
    assert validation.has_non_degenerate_area is True
    assert validation.has_self_intersection is True
    assert validation.status is ProvisionalFaceValidationStatus.SELF_INTERSECTING
    assert validation.passes_provisional_polygon_checks is False
    assert validation.edge_intersections == (
        FaceEdgeIntersection(1, 3),
        FaceEdgeIntersection(1, 4),
        FaceEdgeIntersection(2, 4),
    )
    assert [diagnostic.code for diagnostic in result.diagnostics] == [
        VMF_GEOMETRY_FACE_CANDIDATE_SELF_INTERSECTION,
        VMF_GEOMETRY_FACE_CANDIDATE_NON_CONVEX,
    ]


def test_non_adjacent_endpoint_touching_and_overlapping_edges_are_detected() -> None:
    touching = _validate(
        ((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 0.0), (0.0, 4.0)),
    )
    overlapping = _validate(
        ((0.0, 0.0), (4.0, 0.0), (3.0, 0.0), (1.0, 0.0), (0.0, 4.0)),
    )

    assert touching.validations[0].has_self_intersection is True
    assert FaceEdgeIntersection(0, 2) in touching.validations[0].edge_intersections
    assert FaceEdgeIntersection(0, 2) in overlapping.validations[0].edge_intersections
    assert overlapping.validations[0].has_self_intersection is True


def test_concave_polygon_is_non_convex_and_collinear_turns_are_allowed() -> None:
    concave = _validate(
        ((-2.0, -2.0), (2.0, -2.0), (0.0, 0.0), (2.0, 2.0), (-2.0, 2.0)),
    )
    collinear = _validate(
        ((-2.0, -1.0), (0.0, -1.0), (2.0, -1.0), (2.0, 1.0), (-2.0, 1.0)),
    )

    concave_validation = concave.validations[0]
    assert concave_validation.positive_turn_count > 0
    assert concave_validation.negative_turn_count > 0
    assert concave_validation.is_convex is False
    assert concave_validation.status is ProvisionalFaceValidationStatus.NON_CONVEX
    assert [diagnostic.code for diagnostic in concave.diagnostics] == [
        VMF_GEOMETRY_FACE_CANDIDATE_NON_CONVEX
    ]

    collinear_validation = collinear.validations[0]
    assert collinear_validation.collinear_turn_count == 1
    assert collinear_validation.positive_turn_count == 4
    assert collinear_validation.negative_turn_count == 0
    assert collinear_validation.is_convex is True
    assert collinear_validation.passes_provisional_polygon_checks is True


def test_local_coordinates_reuse_c4a_order_centroid_basis_and_provenance() -> None:
    local_points = (
        (1.0, 0.0),
        (-1.0, -1.0),
        (1.0, 1.0),
        (-1.0, 0.0),
    )
    build_result = _build_for_local_points(local_points)
    result = validate_imported_solid_face_candidates(
        build_result,
        polygon_epsilon=0.0,
    )

    entry = result.entries[0]
    validation = result.validations[0]
    face = build_result.face_candidates[0]
    assert entry.source_build_entry is build_result.entries[0]
    assert validation.face_candidate is face
    assert validation.local_vertices[0].source_incident_vertex is face.ordered_incident_vertices[0]
    assert face.centroid == Point3D(0.0, 0.0, 0.0)
    assert [vertex.ordered_index for vertex in validation.local_vertices] == list(range(4))
    assert [
        vertex.source_incident_vertex.vertex_candidate.point
        for vertex in validation.local_vertices
    ] == [
        incident.vertex_candidate.point
        for incident in face.ordered_incident_vertices
    ]
    assert validation.local_vertices[0].u == pytest.approx(
        validation.local_vertices[0].source_incident_vertex.vertex_candidate.point.y * -1
    )
    assert not hasattr(validation, "final_winding")


def test_mixed_validation_keeps_all_entries_and_orders_diagnostics_by_plane() -> None:
    local_by_plane = (
        (),
        ((0.0, 0.0), (2.0, 0.0), (0.0, 1.0)),
        ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0)),
        ((-2.0, -1.0), (2.0, 2.0), (-1.0, 2.0), (2.0, -2.0)),
        ((-2.0, -2.0), (2.0, -2.0), (0.0, 0.0), (2.0, 2.0), (-2.0, 2.0)),
    )
    build_result = build_imported_solid_face_candidates(
        _direct_incidence_set(
            tuple(_world_from_local(points) for points in local_by_plane)
        )
    )
    for plane_index in (3, 4):
        face = build_result.entries[plane_index].face_candidate
        assert face is not None
        by_index = {
            incident.vertex_index: incident
            for incident in face.source_plane_incidence.incident_vertices
        }
        ordered = tuple(
            by_index[incident.vertex_index]
            for incident in face.source_plane_incidence.incident_vertices
        )
        replacement = replace(face, ordered_incident_vertices=ordered)
        entries = list(build_result.entries)
        entries[plane_index] = replace(entries[plane_index], face_candidate=replacement)
        faces = list(build_result.face_candidates)
        face_position = next(
            index
            for index, candidate in enumerate(faces)
            if candidate.plane_index == plane_index
        )
        faces[face_position] = replacement
        build_result = replace(
            build_result,
            entries=tuple(entries),
            face_candidates=tuple(faces),
        )

    result = validate_imported_solid_face_candidates(
        build_result,
        polygon_epsilon=0.0,
    )

    assert [entry.plane_index for entry in result.entries] == [0, 1, 2, 3, 4]
    assert [entry.validation is not None for entry in result.entries] == [
        False,
        True,
        True,
        True,
        True,
    ]
    assert result.available_face_candidate_count == 4
    assert result.unavailable_face_candidate_count == 1
    assert result.passed_face_candidate_count == 1
    assert result.failed_face_candidate_count == 3
    assert [diagnostic.code for diagnostic in result.diagnostics] == [
        VMF_GEOMETRY_FACE_CANDIDATE_TOO_FEW_VERTICES,
        VMF_GEOMETRY_FACE_CANDIDATE_DEGENERATE_AREA,
        VMF_GEOMETRY_FACE_CANDIDATE_SELF_INTERSECTION,
        VMF_GEOMETRY_FACE_CANDIDATE_NON_CONVEX,
        VMF_GEOMETRY_FACE_CANDIDATE_NON_CONVEX,
    ]
    assert [diagnostic.source_ref.line_start for diagnostic in result.diagnostics] == [
        10,
        12,
        13,
        13,
        14,
    ]


def test_invalid_epsilon_is_rejected_once_without_coordinate_inspection() -> None:
    build_result = _build_for_local_points(
        ((0.0, 0.0), (2.0, 0.0), (0.0, 1.0)),
    )

    def fail_if_coordinates_are_inspected(*args: object, **kwargs: object) -> object:
        raise AssertionError("invalid epsilon must stop before face inspection")

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(
            face_validation_module,
            "_source_entry_validation",
            fail_if_coordinates_are_inspected,
        )
        for epsilon in (-1.0, math.nan, math.inf, -math.inf):
            result = validate_imported_solid_face_candidates(
                build_result,
                polygon_epsilon=epsilon,
            )
            assert result.entries == ()
            assert result.validations == ()
            assert result.plane_count == build_result.plane_count
            assert result.available_face_candidate_count == build_result.face_candidate_count
            assert result.failed_face_candidate_count == build_result.face_candidate_count
            assert result.diagnostics[:-1] == build_result.diagnostics
            assert result.diagnostics[-1].code == VMF_GEOMETRY_FACE_VALIDATION_EPSILON_INVALID
    finally:
        monkeypatch.undo()


def test_nonfinite_face_data_raises_without_partial_result_or_input_mutation() -> None:
    build_result = _build_for_local_points(
        ((0.0, 0.0), (2.0, 0.0), (0.0, 1.0)),
    )
    face = build_result.face_candidates[0]
    malformed_face = replace(face, centroid=Point3D(math.nan, 0.0, 0.0))
    malformed_entry = replace(build_result.entries[0], face_candidate=malformed_face)
    malformed = replace(
        build_result,
        entries=(malformed_entry,),
        face_candidates=(malformed_face,),
    )

    with pytest.raises(ValueError, match="centroid"):
        validate_imported_solid_face_candidates(malformed, polygon_epsilon=0.0)
    assert build_result.entries[0].face_candidate is face
    assert build_result.face_candidates[0] is face


def test_cube_pipeline_validates_six_faces_without_cross_face_claims() -> None:
    from core.imported_map import (
        classify_solid_intersection_candidates,
        describe_imported_solid_plane_vertex_candidate_incidence,
        describe_imported_solid_vertex_candidate_set_plane_incidence,
        enumerate_solid_plane_intersections,
        evaluate_solid_candidate_halfspace_containment,
        group_satisfying_candidate_positions,
        materialize_imported_solid_vertex_candidates,
        partition_solid_candidate_containment,
    )

    plane_set = _cube_plane_set()
    raw = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)
    classified = classify_solid_intersection_candidates(raw, plane_set, epsilon=1e-9)
    contained = evaluate_solid_candidate_halfspace_containment(classified)
    partition = partition_solid_candidate_containment(contained)
    grouped = group_satisfying_candidate_positions(partition, position_epsilon=1e-9)
    assert grouped.grouping is not None
    vertices = materialize_imported_solid_vertex_candidates(grouped.grouping)
    vertex_incidence = describe_imported_solid_vertex_candidate_set_plane_incidence(vertices)
    plane_incidence = describe_imported_solid_plane_vertex_candidate_incidence(
        plane_set,
        vertex_incidence,
    )
    build_result = build_imported_solid_face_candidates(plane_incidence)

    result = validate_imported_solid_face_candidates(
        build_result,
        polygon_epsilon=1e-9,
    )

    assert result.plane_count == 6
    assert result.available_face_candidate_count == 6
    assert result.unavailable_face_candidate_count == 0
    assert result.passed_face_candidate_count == 6
    assert result.failed_face_candidate_count == 0
    assert result.diagnostics == ()
    assert all(len(validation.local_vertices) == 4 for validation in result.validations)
    assert all(validation.absolute_area > 0.0 for validation in result.validations)
    assert all(validation.is_convex for validation in result.validations)
    assert all(not validation.has_self_intersection for validation in result.validations)
    assert all(
        validation.passes_provisional_polygon_checks
        for validation in result.validations
    )
    assert not hasattr(result, "adjacency")
    assert not hasattr(result, "closed_solid")
    assert not hasattr(result, "final_winding")


def test_validation_models_are_immutable_and_calls_are_deterministic() -> None:
    build_result = _build_for_local_points(
        ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)),
    )
    first = validate_imported_solid_face_candidates(build_result, polygon_epsilon=0.0)
    second = validate_imported_solid_face_candidates(build_result, polygon_epsilon=0.0)

    assert first == second
    with pytest.raises(FrozenInstanceError):
        first.entries = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.validations[0].signed_area = 0.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.validations[0].local_vertices[0].u = 0.0  # type: ignore[misc]
    assert build_result == _build_for_local_points(
        ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)),
    )
