"""Focused tests for PHA-C4D solid convexity and volume validation."""

from dataclasses import FrozenInstanceError, replace
import math
from inspect import signature

import pytest

import core.imported_map.solid_geometry as solid_geometry_module
import core.imported_map.solid_validation as solid_validation_module
from core.imported_map import (
    ImportedSolidFaceCandidateValidationResult,
    ImportedSolidSignedVolumeOrientation,
    Point3D,
    PointPlaneRelation,
    SolidPlaneSet,
    VMF_GEOMETRY_SOLID_NOT_CONVEX,
    VMF_GEOMETRY_SOLID_SHELL_DISCONNECTED,
    VMF_GEOMETRY_SOLID_SHELL_INCOMPLETE_FACE_SET,
    VMF_GEOMETRY_SOLID_SHELL_NON_MANIFOLD_EDGES,
    VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES,
    VMF_GEOMETRY_SOLID_SHELL_ORIENTATION_CONFLICT,
    VMF_GEOMETRY_SOLID_VOLUME_DEGENERATE,
    VMF_GEOMETRY_SOLID_VOLUME_EPSILON_INVALID,
    build_imported_solid_face_candidates,
    classify_solid_intersection_candidates,
    describe_imported_solid_plane_vertex_candidate_incidence,
    describe_imported_solid_vertex_candidate_set_plane_incidence,
    enumerate_solid_plane_intersections,
    evaluate_solid_candidate_halfspace_containment,
    group_satisfying_candidate_positions,
    materialize_imported_solid_vertex_candidates,
    partition_solid_candidate_containment,
    plane_from_points,
    validate_imported_solid_face_candidates,
    validate_imported_solid_shell_topology,
    validate_imported_solid_convexity_and_volume,
)
from tests.test_imported_solid_face_candidates import (
    _cube_plane_set,
    _direct_incidence_set,
    _plane_set,
)
from tests.test_imported_solid_shell_topology import (
    _remove_face_validation,
    _replace_face_cycle,
)


def _c4b_for_plane_set(
    plane_set: SolidPlaneSet,
) -> ImportedSolidFaceCandidateValidationResult:
    raw = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)
    classified = classify_solid_intersection_candidates(raw, plane_set, epsilon=1e-9)
    evaluated = evaluate_solid_candidate_halfspace_containment(classified)
    partition = partition_solid_candidate_containment(evaluated)
    grouped = group_satisfying_candidate_positions(partition, position_epsilon=1e-9)
    assert grouped.grouping is not None
    vertex_set = materialize_imported_solid_vertex_candidates(grouped.grouping)
    vertex_incidences = describe_imported_solid_vertex_candidate_set_plane_incidence(
        vertex_set
    )
    plane_incidences = describe_imported_solid_plane_vertex_candidate_incidence(
        plane_set,
        vertex_incidences,
    )
    build_result = build_imported_solid_face_candidates(plane_incidences)
    return validate_imported_solid_face_candidates(
        build_result,
        polygon_epsilon=1e-9,
    )


def _cube_c4d_source():
    return validate_imported_solid_shell_topology(
        _c4b_for_plane_set(_cube_plane_set())
    )


def _tetrahedron_plane_set() -> SolidPlaneSet:
    return _plane_set(
        (
            (Point3D(0, 0, 0), Point3D(1, 0, 0), Point3D(0, 1, 0)),
            (Point3D(0, 0, 0), Point3D(0, 0, 1), Point3D(1, 0, 0)),
            (Point3D(0, 0, 0), Point3D(0, 1, 0), Point3D(0, 0, 1)),
            (Point3D(1, 0, 0), Point3D(0, 0, 1), Point3D(0, 1, 0)),
        )
    )


def _tetrahedron_c4d_source():
    result = validate_imported_solid_shell_topology(
        _c4b_for_plane_set(_tetrahedron_plane_set())
    )
    assert result.topology.forms_single_closed_oriented_shell
    return result


def _translated_cube_plane_set(offset: tuple[float, float, float]) -> SolidPlaneSet:
    dx, dy, dz = offset
    source = _cube_plane_set()
    translated_planes = []
    for solid_plane in source.planes:
        plane = solid_plane.plane
        translated_planes.append(
            replace(
                solid_plane,
                plane=plane_from_points(
                    Point3D(
                        plane.point_a.x + dx,
                        plane.point_a.y + dy,
                        plane.point_a.z + dz,
                    ),
                    Point3D(
                        plane.point_b.x + dx,
                        plane.point_b.y + dy,
                        plane.point_b.z + dz,
                    ),
                    Point3D(
                        plane.point_c.x + dx,
                        plane.point_c.y + dy,
                        plane.point_c.z + dz,
                    ),
                ),
            )
        )
    return replace(source, planes=tuple(translated_planes))


def _replace_vertex_incidence_with_negative_relation(
    face_result: ImportedSolidFaceCandidateValidationResult,
    *,
    vertex_index: int,
    relation_position: int,
) -> ImportedSolidFaceCandidateValidationResult:
    build_result = face_result.source_build_result
    plane_incidences = build_result.source_plane_incidence_set
    source_vertex_incidences = plane_incidences.source_vertex_incidence_set
    original = source_vertex_incidences.incidences[vertex_index]
    original_relation = original.all_relations[relation_position]
    negative_relation = replace(
        original_relation,
        relation=PointPlaneRelation.NEGATIVE,
    )
    all_relations = tuple(
        negative_relation if relation is original_relation else relation
        for relation in original.all_relations
    )
    new_incidence = replace(
        original,
        classification_set=replace(
            original.classification_set,
            negative_count=1,
            positive_count=max(0, original.classification_set.positive_count - 1),
        ),
        all_relations=all_relations,
        positive_relations=tuple(
            relation
            for relation in all_relations
            if relation.relation is PointPlaneRelation.POSITIVE
        ),
        negative_relations=(negative_relation,),
        negative_relation_count=1,
    )
    new_incidences = list(source_vertex_incidences.incidences)
    new_incidences[vertex_index] = new_incidence
    new_source_vertex_incidences = replace(
        source_vertex_incidences,
        incidences=tuple(new_incidences),
    )
    new_plane_incidences = []
    for plane_incidence in plane_incidences.plane_incidences:
        incident_vertices = tuple(
            replace(
                incident,
                vertex_incidence=new_incidence,
                plane_relation=(
                    negative_relation
                    if incident.plane_relation is original_relation
                    else incident.plane_relation
                ),
            )
            if incident.vertex_index == vertex_index
            else incident
            for incident in plane_incidence.incident_vertices
        )
        new_plane_incidences.append(
            replace(plane_incidence, incident_vertices=incident_vertices)
        )
    new_plane_incidences_set = replace(
        plane_incidences,
        source_vertex_incidence_set=new_source_vertex_incidences,
        plane_incidences=tuple(new_plane_incidences),
    )
    new_build_result = build_imported_solid_face_candidates(
        new_plane_incidences_set
    )
    return validate_imported_solid_face_candidates(
        new_build_result,
        polygon_epsilon=1e-9,
    )


@pytest.mark.parametrize("volume_epsilon", [-1.0, math.nan, math.inf, -math.inf])
def test_invalid_volume_epsilon_returns_one_diagnostic_without_inspection(
    volume_epsilon: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shell_result = _cube_c4d_source()

    def fail_if_inspected(*args: object, **kwargs: object) -> object:
        raise AssertionError("invalid volume epsilon must stop before C4D inspection")

    monkeypatch.setattr(
        solid_validation_module,
        "_validate_topology_counts_and_provenance",
        fail_if_inspected,
    )
    result = validate_imported_solid_convexity_and_volume(
        shell_result,
        volume_epsilon=volume_epsilon,
    )

    assert result.validation is None
    assert result.diagnostics[:-1] == shell_result.diagnostics
    assert result.diagnostics[-1].code == VMF_GEOMETRY_SOLID_VOLUME_EPSILON_INVALID


def test_zero_volume_epsilon_is_valid() -> None:
    result = validate_imported_solid_convexity_and_volume(
        _tetrahedron_c4d_source(),
        volume_epsilon=0.0,
    )

    assert result.validation is not None
    assert result.validation.absolute_volume > 0.0
    assert VMF_GEOMETRY_SOLID_VOLUME_EPSILON_INVALID not in [
        diagnostic.code for diagnostic in result.diagnostics
    ]


@pytest.mark.parametrize(
    "make_shell_result",
    [
        lambda: validate_imported_solid_shell_topology(
            _remove_face_validation(_c4b_for_plane_set(_cube_plane_set()), 0)
        ),
        lambda: validate_imported_solid_shell_topology(
            _replace_face_cycle(
                _c4b_for_plane_set(_cube_plane_set()), 5, (1, 0, 2, 3)
            )
        ),
        lambda: validate_imported_solid_shell_topology(
            _replace_face_cycle(
                _c4b_for_plane_set(_cube_plane_set()), 2, (1, 0, 4, 5)
            )
        ),
    ],
)
def test_non_ready_shells_return_none_and_preserve_c4c_diagnostics(
    make_shell_result,
) -> None:
    shell_result = make_shell_result()

    result = validate_imported_solid_convexity_and_volume(
        shell_result,
        volume_epsilon=1e-9,
    )

    assert result.validation is None
    assert result.source_shell_topology_result is shell_result
    assert result.diagnostics is shell_result.diagnostics
    assert any(
        diagnostic.code
        in {
            VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES,
            VMF_GEOMETRY_SOLID_SHELL_NON_MANIFOLD_EDGES,
            VMF_GEOMETRY_SOLID_SHELL_ORIENTATION_CONFLICT,
        }
        for diagnostic in result.diagnostics
    )


def test_empty_c4c_result_is_preserved_without_c4d_diagnostics() -> None:
    source = _direct_incidence_set(())
    face_result = validate_imported_solid_face_candidates(
        build_imported_solid_face_candidates(source),
        polygon_epsilon=0.0,
    )
    shell_result = validate_imported_solid_shell_topology(face_result)

    result = validate_imported_solid_convexity_and_volume(
        shell_result,
        volume_epsilon=0.0,
    )

    assert result.validation is None
    assert result.diagnostics is shell_result.diagnostics
    assert result.diagnostics
    assert VMF_GEOMETRY_SOLID_NOT_CONVEX not in [
        diagnostic.code for diagnostic in result.diagnostics
    ]
    assert VMF_GEOMETRY_SOLID_VOLUME_DEGENERATE not in [
        diagnostic.code for diagnostic in result.diagnostics
    ]


def test_disconnected_shell_is_not_recomputed_or_given_c4d_diagnostics() -> None:
    face_result = _c4b_for_plane_set(_cube_plane_set())
    for face_position in (2, 3, 4, 5):
        face_result = _remove_face_validation(face_result, face_position)
    shell_result = validate_imported_solid_shell_topology(face_result)

    result = validate_imported_solid_convexity_and_volume(
        shell_result,
        volume_epsilon=1e-9,
    )

    assert result.validation is None
    assert VMF_GEOMETRY_SOLID_SHELL_INCOMPLETE_FACE_SET in [
        diagnostic.code for diagnostic in result.diagnostics
    ]
    assert VMF_GEOMETRY_SOLID_SHELL_DISCONNECTED in [
        diagnostic.code for diagnostic in result.diagnostics
    ]
    assert VMF_GEOMETRY_SOLID_NOT_CONVEX not in [
        diagnostic.code for diagnostic in result.diagnostics
    ]
    assert VMF_GEOMETRY_SOLID_VOLUME_DEGENERATE not in [
        diagnostic.code for diagnostic in result.diagnostics
    ]


def test_tetrahedron_uses_one_triangle_per_face_and_preserves_fan_order() -> None:
    result = validate_imported_solid_convexity_and_volume(
        _tetrahedron_c4d_source(),
        volume_epsilon=1e-9,
    )
    assert result.validation is not None
    validation = result.validation

    assert validation.participating_vertex_count == 4
    assert validation.volume_triangle_count == 4
    assert [
        contribution.face_triangle_index
        for contribution in validation.volume_contributions
    ] == [0, 0, 0, 0]
    assert [
        contribution.contribution_index
        for contribution in validation.volume_contributions
    ] == list(range(4))
    assert all(
        contribution.source_face_validation
        is validation.source_shell_topology_result.topology.participating_face_validations[index]
        for index, contribution in enumerate(validation.volume_contributions)
    )
    assert all(
        len(contribution.vertex_indices) == 3
        for contribution in validation.volume_contributions
    )


def test_cube_has_deterministic_quad_triangle_fans_and_expected_volume() -> None:
    shell_result = _cube_c4d_source()
    result = validate_imported_solid_convexity_and_volume(
        shell_result,
        volume_epsilon=1e-9,
    )

    assert result.validation is not None
    validation = result.validation
    assert validation.participating_vertex_count == 8
    assert validation.convexity_violation_count == 0
    assert validation.volume_triangle_count == 12
    assert validation.signed_volume == pytest.approx(-2097152.0)
    assert validation.absolute_volume == pytest.approx(2097152.0)
    assert (
        validation.signed_volume_orientation
        is ImportedSolidSignedVolumeOrientation.NEGATIVE
    )
    assert validation.is_convex_under_positive_halfspaces
    assert validation.has_non_degenerate_enclosed_volume
    assert validation.forms_closed_convex_non_degenerate_solid_candidate
    assert result.diagnostics == ()
    assert validation.source_shell_topology_result is shell_result
    assert all(
        contribution.points[0]
        is contribution.source_face_validation.face_candidate.ordered_incident_vertices[
            0
        ].vertex_candidate.point
        for contribution in validation.volume_contributions
    )


def test_volume_is_stable_sum_of_all_contributions_and_absolute_value() -> None:
    validation = validate_imported_solid_convexity_and_volume(
        _cube_c4d_source(),
        volume_epsilon=1e-9,
    ).validation
    assert validation is not None
    assert validation.signed_volume == math.fsum(
        contribution.signed_volume_contribution
        for contribution in validation.volume_contributions
    )
    assert validation.absolute_volume == abs(validation.signed_volume)


def test_translated_cube_keeps_volume_and_orientation() -> None:
    translated_face_result = _c4b_for_plane_set(
        _translated_cube_plane_set((10000.0, -7000.0, 3000.0))
    )
    translated_shell = validate_imported_solid_shell_topology(translated_face_result)
    result = validate_imported_solid_convexity_and_volume(
        translated_shell,
        volume_epsilon=1e-9,
    )

    assert result.validation is not None
    assert result.validation.absolute_volume == pytest.approx(2097152.0)
    assert (
        result.validation.signed_volume_orientation
        is ImportedSolidSignedVolumeOrientation.NEGATIVE
    )
    assert result.validation.is_convex_under_positive_halfspaces


def test_reversing_every_face_reverses_signed_volume_without_automatic_repair() -> None:
    face_result = _c4b_for_plane_set(_cube_plane_set())
    for face_position in range(6):
        face = face_result.entries[face_position].validation
        assert face is not None
        reversed_indices = tuple(
            incident.vertex_index
            for incident in reversed(face.face_candidate.ordered_incident_vertices)
        )
        face_result = _replace_face_cycle(face_result, face_position, reversed_indices)
    reversed_shell = validate_imported_solid_shell_topology(face_result)
    result = validate_imported_solid_convexity_and_volume(
        reversed_shell,
        volume_epsilon=1e-9,
    )

    assert reversed_shell.topology.forms_single_closed_oriented_shell
    assert result.validation is not None
    assert result.validation.signed_volume == pytest.approx(2097152.0)
    assert result.validation.absolute_volume == pytest.approx(2097152.0)
    assert (
        result.validation.signed_volume_orientation
        is ImportedSolidSignedVolumeOrientation.POSITIVE
    )
    assert result.validation.has_non_degenerate_enclosed_volume
    assert result.validation.forms_closed_convex_non_degenerate_solid_candidate


@pytest.mark.parametrize(
    ("volume_epsilon", "orientation", "non_degenerate"),
    [
        (1.0 / 6.0 - 1e-9, ImportedSolidSignedVolumeOrientation.NEGATIVE, True),
        (1.0 / 6.0, ImportedSolidSignedVolumeOrientation.ZERO, False),
        (1.0 / 6.0 + 1e-9, ImportedSolidSignedVolumeOrientation.ZERO, False),
    ],
)
def test_volume_epsilon_boundary_is_inclusive(
    volume_epsilon: float,
    orientation: ImportedSolidSignedVolumeOrientation,
    non_degenerate: bool,
) -> None:
    result = validate_imported_solid_convexity_and_volume(
        _tetrahedron_c4d_source(),
        volume_epsilon=volume_epsilon,
    )

    assert result.validation is not None
    assert result.validation.signed_volume_orientation is orientation
    assert result.validation.has_non_degenerate_enclosed_volume is non_degenerate
    if not non_degenerate:
        assert [diagnostic.code for diagnostic in result.diagnostics] == [
            VMF_GEOMETRY_SOLID_VOLUME_DEGENERATE
        ]


def test_negative_relation_creates_ordered_convexity_violation_but_keeps_volume() -> None:
    face_result = _replace_vertex_incidence_with_negative_relation(
        _c4b_for_plane_set(_tetrahedron_plane_set()),
        vertex_index=0,
        relation_position=0,
    )
    shell_result = validate_imported_solid_shell_topology(face_result)
    result = validate_imported_solid_convexity_and_volume(
        shell_result,
        volume_epsilon=1e-9,
    )

    assert result.validation is not None
    validation = result.validation
    assert validation.convexity_violation_count == 1
    violation = validation.convexity_violations[0]
    assert violation.vertex_index == 0
    assert violation.vertex_incidence is validation.participating_vertex_incidences[0]
    assert violation.plane_relation is violation.vertex_incidence.negative_relations[0]
    assert violation.plane_relation.relation is PointPlaneRelation.NEGATIVE
    assert not validation.is_convex_under_positive_halfspaces
    assert validation.has_non_degenerate_enclosed_volume
    assert not validation.forms_closed_convex_non_degenerate_solid_candidate
    assert [diagnostic.code for diagnostic in result.diagnostics] == [
        VMF_GEOMETRY_SOLID_NOT_CONVEX
    ]
    assert validation.volume_triangle_count == 4


def test_multiple_negative_relations_preserve_vertex_then_relation_order() -> None:
    face_result = _replace_vertex_incidence_with_negative_relation(
        _c4b_for_plane_set(_tetrahedron_plane_set()),
        vertex_index=0,
        relation_position=0,
    )
    face_result = _replace_vertex_incidence_with_negative_relation(
        face_result,
        vertex_index=1,
        relation_position=1,
    )
    shell_result = validate_imported_solid_shell_topology(face_result)
    validation = validate_imported_solid_convexity_and_volume(
        shell_result,
        volume_epsilon=1e-9,
    ).validation
    assert validation is not None
    assert [
        (violation.vertex_index, violation.plane_index)
        for violation in validation.convexity_violations
    ] == [(0, 0), (1, 1)]


def test_existing_c4c_diagnostics_are_not_duplicated() -> None:
    face_result = _c4b_for_plane_set(_cube_plane_set())
    face_result = _remove_face_validation(face_result, 0)
    shell_result = validate_imported_solid_shell_topology(face_result)
    result = validate_imported_solid_convexity_and_volume(
        shell_result,
        volume_epsilon=1e-9,
    )

    assert result.validation is None
    assert result.diagnostics == shell_result.diagnostics
    open_diagnostic = next(
        diagnostic
        for diagnostic in shell_result.diagnostics
        if diagnostic.code == VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES
    )
    assert result.diagnostics.count(open_diagnostic) == 1


def test_no_point_reclassification_or_earlier_geometry_pipeline_is_called(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shell_result = _cube_c4d_source()

    def fail_if_called(*args: object, **kwargs: object) -> object:
        raise AssertionError("C4D must consume retained C4A-C4C models")

    for name in (
        "signed_distance_to_plane",
        "classify_point_against_plane",
        "classify_intersection_candidate_against_solid_planes",
        "classify_solid_intersection_candidates",
        "intersect_three_planes",
        "enumerate_solid_plane_intersections",
        "group_satisfying_candidate_positions",
        "materialize_imported_solid_vertex_candidates",
    ):
        monkeypatch.setattr(solid_geometry_module, name, fail_if_called, raising=False)

    result = validate_imported_solid_convexity_and_volume(
        shell_result,
        volume_epsilon=1e-9,
    )
    assert result.validation is not None


def test_models_are_immutable_deterministic_and_have_no_later_scope_fields() -> None:
    shell_result = _cube_c4d_source()
    first = validate_imported_solid_convexity_and_volume(
        shell_result,
        volume_epsilon=1e-9,
    )
    second = validate_imported_solid_convexity_and_volume(
        shell_result,
        volume_epsilon=1e-9,
    )

    assert first == second
    assert first.validation is not None
    with pytest.raises(FrozenInstanceError):
        first.validation.signed_volume = 0.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.validation.volume_contributions[0].points = ()  # type: ignore[misc]
    assert not hasattr(first.validation, "bounds")
    assert not hasattr(first.validation, "collision")
    assert not hasattr(first.validation, "final_winding")
    assert not hasattr(first.validation, "point_in_solid")


def test_public_api_requires_keyword_only_volume_epsilon() -> None:
    parameters = signature(validate_imported_solid_convexity_and_volume).parameters
    assert tuple(parameters) == ("shell_topology_result", "volume_epsilon")
    assert parameters["volume_epsilon"].kind.name == "KEYWORD_ONLY"


def test_source_topology_and_provenance_remain_reachable() -> None:
    shell_result = _cube_c4d_source()
    result = validate_imported_solid_convexity_and_volume(
        shell_result,
        volume_epsilon=1e-9,
    )

    assert result.validation is not None
    validation = result.validation
    assert validation.source_shell_topology_result is shell_result
    assert validation.solid_ref is shell_result.topology.solid_ref
    assert all(
        contribution.source_face_validation.face_candidate.solid_plane.source_ref
        for contribution in validation.volume_contributions
    )
