"""Focused tests for PHA-C4A provisional imported-solid face candidates."""

from dataclasses import FrozenInstanceError, replace
import math

import pytest

import core.imported_map.solid_geometry as solid_geometry_module
from core.imported_map import (
    CandidateHalfSpaceEvaluation,
    CandidateHalfSpaceEvaluationResult,
    CandidatePlaneClassificationResult,
    CandidatePlaneClassificationSet,
    CandidatePlaneRelation,
    ImportedSide,
    ImportedSolidFaceCandidateBuildResult,
    ImportedSolidPlane,
    ImportedSolidPlaneVertexCandidateIncidenceSet,
    ImportedSolidVertexCandidate,
    ImportedSolidVertexCandidatePlaneIncidence,
    ImportedSolidVertexCandidatePlaneIncidenceSet,
    Point3D,
    PointPlaneRelation,
    SolidCandidateClassificationEntry,
    SolidCandidateContainmentEntry,
    SolidCandidateContainmentPartition,
    SolidPlaneIntersectionCandidate,
    SolidPlaneSet,
    SourceRef,
    SatisfyingCandidatePositionGroup,
    SatisfyingCandidatePositionGrouping,
    Vector3D,
    VMF_GEOMETRY_FACE_CANDIDATE_TOO_FEW_VERTICES,
    build_imported_solid_face_candidates,
    classify_solid_intersection_candidates,
    enumerate_solid_plane_intersections,
    evaluate_solid_candidate_halfspace_containment,
    group_satisfying_candidate_positions,
    materialize_imported_solid_vertex_candidates,
    describe_imported_solid_plane_vertex_candidate_incidence,
    describe_imported_solid_vertex_candidate_set_plane_incidence,
    partition_solid_candidate_containment,
    plane_from_points,
)


def _ref(
    section_name: str,
    object_id: str | None,
    *,
    solid_id: str | None = "solid-1",
    side_id: str | None = None,
    occurrence: int = 0,
    line: int = 1,
) -> SourceRef:
    return SourceRef(
        section_name=section_name,
        object_id=object_id,
        entity_id="entity-1",
        solid_id=solid_id,
        side_id=side_id,
        occurrence=occurrence,
        line_start=line,
        column_start=1,
        line_end=line,
        column_end=10,
    )


def _plane_set(
    point_triples: tuple[tuple[Point3D, Point3D, Point3D], ...],
) -> SolidPlaneSet:
    solid_ref = _ref("solid", "solid-1", line=2)
    planes = []
    for index, points in enumerate(point_triples):
        side_ref = _ref(
            "side",
            f"side-{index}",
            side_id=f"side-{index}",
            occurrence=index,
            line=10 + index,
        )
        planes.append(
            ImportedSolidPlane(
                side=ImportedSide(
                    side_id=f"side-{index}",
                    properties=(),
                    source_ref=side_ref,
                ),
                plane=plane_from_points(*points),
                source_ref=side_ref,
            )
        )
    return SolidPlaneSet(solid_ref=solid_ref, planes=tuple(planes))


def _one_plane_set() -> SolidPlaneSet:
    return _plane_set(
        ((Point3D(0, 0, 0), Point3D(1, 0, 0), Point3D(0, 1, 0)),)
    )


def _direct_incidence_set(
    points_by_plane: tuple[tuple[Point3D, ...], ...],
    *,
    plane_points: tuple[tuple[Point3D, Point3D, Point3D], ...] | None = None,
) -> ImportedSolidPlaneVertexCandidateIncidenceSet:
    if plane_points is None:
        plane_points = tuple(
            (Point3D(0, 0, 0), Point3D(1, 0, 0), Point3D(0, 1, 0))
            for _ in points_by_plane
        )
    plane_set = _plane_set(plane_points)
    source_entries = []
    candidate_records = []
    candidate_specs = [
        (plane_index, point)
        for plane_index, points in enumerate(points_by_plane)
        for point in points
    ]

    for vertex_index, (plane_index, point) in enumerate(candidate_specs):
        candidate = SolidPlaneIntersectionCandidate(
            point=point,
            plane_indices=(0, 0, 0),
            planes=(plane_set.planes[0],) * 3,
            solid_ref=plane_set.solid_ref,
        )
        relations = tuple(
            CandidatePlaneRelation(
                plane_index=index,
                solid_plane=solid_plane,
                relation=(
                    PointPlaneRelation.ON_PLANE
                    if index == plane_index
                    else PointPlaneRelation.POSITIVE
                ),
                signed_distance=0.0 if index == plane_index else 1.0,
            )
            for index, solid_plane in enumerate(plane_set.planes)
        )
        classification_set = CandidatePlaneClassificationSet(
            candidate=candidate,
            solid_ref=plane_set.solid_ref,
            relations=relations,
            negative_count=0,
            on_plane_count=1,
            positive_count=len(relations) - 1,
        )
        classification_entry = SolidCandidateClassificationEntry(
            candidate_index=vertex_index,
            candidate=candidate,
            result=CandidatePlaneClassificationResult(
                classification_set=classification_set,
                diagnostics=(),
            ),
        )
        containment_entry = SolidCandidateContainmentEntry(
            candidate_index=vertex_index,
            classification_entry=classification_entry,
            evaluation_result=CandidateHalfSpaceEvaluationResult(
                evaluation=CandidateHalfSpaceEvaluation(
                    candidate=candidate,
                    solid_ref=plane_set.solid_ref,
                    interior_half_space=solid_geometry_module.InteriorHalfSpace.POSITIVE,
                    satisfies_all_half_spaces=True,
                    relation_count=len(relations),
                    interior_relation_count=len(relations) - 1,
                    boundary_relation_count=1,
                    violating_relation_count=0,
                    violating_relations=(),
                ),
                diagnostics=(),
            ),
        )
        source_entries.append(containment_entry)
        candidate_records.append((candidate, classification_set, containment_entry))

    entry_tuple = tuple(source_entries)
    partition = SolidCandidateContainmentPartition(
        solid_ref=plane_set.solid_ref,
        all_entries=entry_tuple,
        satisfying_entries=entry_tuple,
        violating_entries=(),
        failed_entries=(),
        candidate_count=len(entry_tuple),
        satisfying_candidate_count=len(entry_tuple),
        violating_candidate_count=0,
        failed_candidate_count=0,
        diagnostics=(),
    )
    groups = []
    vertices = []
    for vertex_index, (candidate, classification_set, entry) in enumerate(candidate_records):
        group = SatisfyingCandidatePositionGroup(
            group_index=vertex_index,
            canonical_entry=entry,
            canonical_point=candidate.point,
            member_entries=(entry,),
            member_count=1,
            duplicate_entry_count=0,
        )
        groups.append(group)
        vertices.append(
            ImportedSolidVertexCandidate(
                vertex_index=vertex_index,
                point=candidate.point,
                source_group=group,
            )
        )
    grouping = SatisfyingCandidatePositionGrouping(
        solid_ref=plane_set.solid_ref,
        source_partition=partition,
        position_epsilon=0.0,
        groups=tuple(groups),
        canonical_entries=entry_tuple,
        satisfying_entry_count=len(entry_tuple),
        unique_position_count=len(entry_tuple),
        duplicate_entry_count=0,
    )
    vertex_set = solid_geometry_module.ImportedSolidVertexCandidateSet(
        solid_ref=plane_set.solid_ref,
        source_grouping=grouping,
        vertex_candidates=tuple(vertices),
        vertex_candidate_count=len(vertices),
        source_satisfying_entry_count=len(vertices),
        duplicate_source_entry_count=0,
    )

    vertex_incidences = []
    for vertex in vertex_set.vertex_candidates:
        classification_set = vertex.source_group.canonical_entry.classification_entry.result.classification_set
        assert classification_set is not None
        all_relations = classification_set.relations
        incident_relations = tuple(
            relation
            for relation in all_relations
            if relation.relation is PointPlaneRelation.ON_PLANE
        )
        vertex_incidences.append(
            ImportedSolidVertexCandidatePlaneIncidence(
                vertex_candidate=vertex,
                classification_set=classification_set,
                all_relations=all_relations,
                incident_relations=incident_relations,
                positive_relations=tuple(
                    relation
                    for relation in all_relations
                    if relation.relation is PointPlaneRelation.POSITIVE
                ),
                negative_relations=(),
                incident_plane_indices=tuple(
                    relation.plane_index for relation in incident_relations
                ),
                relation_count=len(all_relations),
                incident_plane_count=len(incident_relations),
                positive_relation_count=len(all_relations) - len(incident_relations),
                negative_relation_count=0,
            )
        )
    vertex_incidence_set = ImportedSolidVertexCandidatePlaneIncidenceSet(
        solid_ref=plane_set.solid_ref,
        source_vertex_candidate_set=vertex_set,
        incidences=tuple(vertex_incidences),
        vertex_candidate_count=len(vertex_incidences),
        incidence_description_count=len(vertex_incidences),
    )
    return describe_imported_solid_plane_vertex_candidate_incidence(
        plane_set,
        vertex_incidence_set,
    )


def _cube_plane_set() -> SolidPlaneSet:
    faces = (
        (Point3D(0, 128, 128), Point3D(128, 128, 128), Point3D(128, 0, 128)),
        (Point3D(0, 0, 0), Point3D(128, 0, 0), Point3D(128, 128, 0)),
        (Point3D(0, 128, 128), Point3D(0, 0, 128), Point3D(0, 0, 0)),
        (Point3D(128, 128, 0), Point3D(128, 0, 0), Point3D(128, 0, 128)),
        (Point3D(128, 128, 128), Point3D(0, 128, 128), Point3D(0, 128, 0)),
        (Point3D(128, 0, 0), Point3D(0, 0, 0), Point3D(0, 0, 128)),
    )
    return _plane_set(faces)


def test_empty_incidence_set_produces_an_empty_result() -> None:
    source = _direct_incidence_set(())

    result = build_imported_solid_face_candidates(source)

    assert isinstance(result, ImportedSolidFaceCandidateBuildResult)
    assert result.source_plane_incidence_set is source
    assert result.solid_ref is source.solid_ref
    assert result.entries == ()
    assert result.face_candidates == ()
    assert result.plane_count == 0
    assert result.face_candidate_count == 0
    assert result.unavailable_face_candidate_count == 0
    assert result.diagnostics == ()


def test_mixed_counts_keep_every_plane_and_emit_ordered_diagnostics() -> None:
    plane_points = (
        (Point3D(0, 0, 0), Point3D(1, 0, 0), Point3D(0, 1, 0)),
        (Point3D(0, 0, 0), Point3D(0, 1, 0), Point3D(0, 0, 1)),
        (Point3D(0, 0, 0), Point3D(0, 0, 1), Point3D(1, 0, 0)),
        (Point3D(0, 0, 0), Point3D(1, 0, 1), Point3D(0, 1, 1)),
    )
    source = _direct_incidence_set(
        (
            (),
            (Point3D(0, 0, 0), Point3D(0, 0, 1)),
            (Point3D(0, 0, 0), Point3D(1, 0, 0), Point3D(0, 1, 0)),
            (
                Point3D(0, 0, 0),
                Point3D(1, 0, 1),
                Point3D(0, 1, 1),
                Point3D(1, 1, 2),
            ),
        ),
        plane_points=plane_points,
    )

    result = build_imported_solid_face_candidates(source)

    assert [entry.plane_index for entry in result.entries] == [0, 1, 2, 3]
    assert [entry.source_plane_incidence for entry in result.entries] == list(
        source.plane_incidences
    )
    assert [entry.face_candidate is not None for entry in result.entries] == [
        False,
        False,
        True,
        True,
    ]
    assert result.plane_count == 4
    assert result.face_candidate_count == 2
    assert result.unavailable_face_candidate_count == 2
    assert [candidate.face_candidate_index for candidate in result.face_candidates] == [0, 1]
    assert [candidate.plane_index for candidate in result.face_candidates] == [2, 3]
    assert [diagnostic.code for diagnostic in result.diagnostics] == [
        VMF_GEOMETRY_FACE_CANDIDATE_TOO_FEW_VERTICES,
        VMF_GEOMETRY_FACE_CANDIDATE_TOO_FEW_VERTICES,
    ]
    assert [diagnostic.source_ref for diagnostic in result.diagnostics] == [
        source.plane_incidences[0].solid_plane.source_ref,
        source.plane_incidences[1].solid_plane.source_ref,
    ]
    assert "0" in result.diagnostics[0].message
    assert "at least 3" in result.diagnostics[0].message
    assert "2" in result.diagnostics[1].message


@pytest.mark.parametrize("count", [0, 1, 2])
def test_fewer_than_three_incident_candidates_are_unavailable(count: int) -> None:
    points = tuple(Point3D(float(index), 0, 0) for index in range(count))
    source = _direct_incidence_set((points,))

    result = build_imported_solid_face_candidates(source)

    entry = result.entries[0]
    assert entry.face_candidate is None
    assert len(entry.diagnostics) == 1
    assert entry.diagnostics[0].code == VMF_GEOMETRY_FACE_CANDIDATE_TOO_FEW_VERTICES
    assert f"{count} incident" in entry.diagnostics[0].message
    assert result.face_candidates == ()


def test_ordering_centroid_basis_and_exact_incidence_objects_are_preserved() -> None:
    points = (
        Point3D(0, -2, 0),
        Point3D(2, 0, 0),
        Point3D(0, 2, 0),
        Point3D(-2, 0, 0),
    )
    source = _direct_incidence_set((points,))

    result = build_imported_solid_face_candidates(source)
    face = result.face_candidates[0]
    source_entry = source.plane_incidences[0]

    assert face.source_plane_incidence is source_entry
    assert face.solid_plane is source_entry.solid_plane
    assert all(
        incident is source_incident
        for incident, source_incident in zip(
            sorted(
                face.ordered_incident_vertices,
                key=lambda item: item.vertex_index,
            ),
            sorted(source_entry.incident_vertices, key=lambda item: item.vertex_index),
        )
    )
    assert face.centroid == Point3D(0.0, 0.0, 0.0)
    assert math.isclose(
        math.sqrt(
            face.basis_u.x**2 + face.basis_u.y**2 + face.basis_u.z**2
        ),
        1.0,
    )
    assert math.isclose(
        math.sqrt(
            face.basis_v.x**2 + face.basis_v.y**2 + face.basis_v.z**2
        ),
        1.0,
    )
    normal = source_entry.solid_plane.plane.normal
    assert math.isclose(
        face.basis_u.x * normal.x
        + face.basis_u.y * normal.y
        + face.basis_u.z * normal.z,
        0.0,
        abs_tol=1e-12,
    )
    assert math.isclose(
        face.basis_v.x * normal.x
        + face.basis_v.y * normal.y
        + face.basis_v.z * normal.z,
        0.0,
        abs_tol=1e-12,
    )
    cross = Vector3D(
        face.basis_u.y * face.basis_v.z - face.basis_u.z * face.basis_v.y,
        face.basis_u.z * face.basis_v.x - face.basis_u.x * face.basis_v.z,
        face.basis_u.x * face.basis_v.y - face.basis_u.y * face.basis_v.x,
    )
    assert math.isclose(cross.x, normal.x, abs_tol=1e-12)
    assert math.isclose(cross.y, normal.y, abs_tol=1e-12)
    assert math.isclose(cross.z, normal.z, abs_tol=1e-12)

    keys = []
    for source_order, incident in enumerate(source_entry.incident_vertices):
        delta = Vector3D(
            incident.vertex_candidate.point.x - face.centroid.x,
            incident.vertex_candidate.point.y - face.centroid.y,
            incident.vertex_candidate.point.z - face.centroid.z,
        )
        projected_u = delta.x * face.basis_u.x + delta.y * face.basis_u.y + delta.z * face.basis_u.z
        projected_v = delta.x * face.basis_v.x + delta.y * face.basis_v.y + delta.z * face.basis_v.z
        keys.append(
            (
                math.atan2(projected_v, projected_u),
                projected_u**2 + projected_v**2,
                incident.vertex_index,
                source_order,
                incident,
            )
        )
    expected = [item[4] for item in sorted(keys, key=lambda item: item[:4])]
    assert list(face.ordered_incident_vertices) == expected
    assert len(face.ordered_incident_vertices) == len(points) == face.vertex_count


def test_non_axis_aligned_and_collinear_points_still_build_without_validity_diagnostic() -> None:
    plane_points = ((Point3D(0, 0, 0), Point3D(1, 0, 1), Point3D(0, 1, 1)),)
    collinear_points = (
        Point3D(0, 0, 0),
        Point3D(1, 1, 2),
        Point3D(2, 2, 4),
        Point3D(3, 3, 6),
    )
    source = _direct_incidence_set((collinear_points,), plane_points=plane_points)

    result = build_imported_solid_face_candidates(source)

    assert result.diagnostics == ()
    assert len(result.face_candidates) == 1
    assert len(result.face_candidates[0].ordered_incident_vertices) == 4
    assert not hasattr(result.face_candidates[0], "valid_face")
    assert not hasattr(result.face_candidates[0], "is_valid")


def test_repeated_calls_are_deterministic_and_new_models_are_immutable() -> None:
    source = _direct_incidence_set(
        ((Point3D(1, 0, 0), Point3D(0, 1, 0), Point3D(-1, 0, 0)),)
    )

    first = build_imported_solid_face_candidates(source)
    second = build_imported_solid_face_candidates(source)

    assert first == second
    with pytest.raises(FrozenInstanceError):
        first.entries = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.entries[0].face_candidate = None  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.face_candidates[0].centroid = Point3D(0, 0, 0)  # type: ignore[misc]


def test_builder_does_not_recompute_any_earlier_c3_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _direct_incidence_set(
        ((Point3D(0, 0, 0), Point3D(1, 0, 0), Point3D(0, 1, 0)),)
    )

    def fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("C4A must consume completed C3M incidence only")

    for name in (
        "intersect_three_planes",
        "enumerate_solid_plane_intersections",
        "signed_distance_to_plane",
        "classify_point_against_plane",
        "classify_intersection_candidate_against_solid_planes",
        "classify_solid_intersection_candidates",
        "evaluate_candidate_positive_halfspace_containment",
        "evaluate_solid_candidate_halfspace_containment",
        "partition_solid_candidate_containment",
        "group_satisfying_candidate_positions",
        "materialize_imported_solid_vertex_candidates",
        "describe_imported_solid_vertex_candidate_plane_incidence",
        "describe_imported_solid_vertex_candidate_set_plane_incidence",
        "describe_imported_solid_plane_vertex_candidate_incidence",
    ):
        monkeypatch.setattr(solid_geometry_module, name, fail_if_called, raising=False)

    result = build_imported_solid_face_candidates(source)

    assert result.face_candidate_count == 1


def test_complete_cube_pipeline_builds_six_four_vertex_provisional_candidates() -> None:
    plane_set = _cube_plane_set()
    raw = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)
    classified = classify_solid_intersection_candidates(raw, plane_set, epsilon=1e-9)
    contained = evaluate_solid_candidate_halfspace_containment(classified)
    partition = partition_solid_candidate_containment(contained)
    grouped = group_satisfying_candidate_positions(partition, position_epsilon=1e-9)
    assert grouped.grouping is not None
    vertex_set = materialize_imported_solid_vertex_candidates(grouped.grouping)
    vertex_incidence = describe_imported_solid_vertex_candidate_set_plane_incidence(
        vertex_set
    )
    plane_incidence = describe_imported_solid_plane_vertex_candidate_incidence(
        plane_set,
        vertex_incidence,
    )

    result = build_imported_solid_face_candidates(plane_incidence)

    assert result.plane_count == 6
    assert result.face_candidate_count == 6
    assert result.unavailable_face_candidate_count == 0
    assert result.diagnostics == ()
    assert [entry.plane_index for entry in result.entries] == list(range(6))
    assert [candidate.face_candidate_index for candidate in result.face_candidates] == list(range(6))
    assert [candidate.vertex_count for candidate in result.face_candidates] == [4] * 6
    for candidate in result.face_candidates:
        assert candidate.source_plane_incidence is plane_incidence.plane_incidences[
            candidate.plane_index
        ]
        assert all(
            incident in plane_incidence.plane_incidences[candidate.plane_index].incident_vertices
            for incident in candidate.ordered_incident_vertices
        )
        assert len(set(id(incident) for incident in candidate.ordered_incident_vertices)) == 4
    assert all(
        candidate.ordered_incident_vertices
        for candidate in result.face_candidates
    )


def test_malformed_count_is_a_structural_error_without_partial_result() -> None:
    source = _direct_incidence_set(
        ((Point3D(0, 0, 0), Point3D(1, 0, 0), Point3D(0, 1, 0)),)
    )
    malformed = replace(source, plane_count=99)

    with pytest.raises(ValueError, match="count"):
        build_imported_solid_face_candidates(malformed)


def test_no_epsilon_parameter_is_exposed() -> None:
    from inspect import signature

    assert tuple(signature(build_imported_solid_face_candidates).parameters) == (
        "plane_incidence_set",
    )
