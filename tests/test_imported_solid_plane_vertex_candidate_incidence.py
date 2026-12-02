"""Focused tests for PHA-C3M plane-to-vertex incidence inversion."""

from dataclasses import FrozenInstanceError, replace
from inspect import signature

import pytest

import core.imported_map.solid_geometry as solid_geometry_module
from core.imported_map import (
    CandidateHalfSpaceEvaluation,
    CandidateHalfSpaceEvaluationResult,
    CandidatePlaneClassificationResult,
    CandidatePlaneClassificationSet,
    CandidatePlaneRelation,
    ImportedSide,
    ImportedSolidPlane,
    ImportedSolidPlaneIncidentVertexCandidate,
    ImportedSolidPlaneVertexCandidateIncidence,
    ImportedSolidPlaneVertexCandidateIncidenceSet,
    ImportedSolidVertexCandidate,
    ImportedSolidVertexCandidatePlaneIncidence,
    ImportedSolidVertexCandidatePlaneIncidenceSet,
    ImportedSolidVertexCandidateSet,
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
    classify_solid_intersection_candidates,
    describe_imported_solid_plane_vertex_candidate_incidence,
    describe_imported_solid_vertex_candidate_set_plane_incidence,
    enumerate_solid_plane_intersections,
    evaluate_solid_candidate_halfspace_containment,
    group_satisfying_candidate_positions,
    materialize_imported_solid_vertex_candidates,
    partition_solid_candidate_containment,
    plane_from_points,
)


def _ref(
    section_name: str,
    object_id: str | None,
    *,
    entity_id: str | None = "entity-1",
    solid_id: str | None = "solid-1",
    side_id: str | None = None,
    occurrence: int = 0,
    line: int = 1,
) -> SourceRef:
    return SourceRef(
        section_name=section_name,
        object_id=object_id,
        entity_id=entity_id,
        solid_id=solid_id,
        side_id=side_id,
        occurrence=occurrence,
        line_start=line,
        column_start=1,
        line_end=line,
        column_end=10,
    )


def _cube_plane_set(
    *,
    solid_ref: SourceRef | None = None,
    side_ids: tuple[str | None, ...] | None = None,
    side_occurrences: tuple[int, ...] | None = None,
) -> SolidPlaneSet:
    resolved_solid_ref = solid_ref or _ref("solid", "cube-solid", line=2)
    resolved_side_ids = side_ids or tuple(f"side-{index}" for index in range(6))
    resolved_occurrences = side_occurrences or tuple(range(6))
    faces = (
        (Point3D(0, 128, 128), Point3D(128, 128, 128), Point3D(128, 0, 128)),
        (Point3D(0, 0, 0), Point3D(128, 0, 0), Point3D(128, 128, 0)),
        (Point3D(0, 128, 128), Point3D(0, 0, 128), Point3D(0, 0, 0)),
        (Point3D(128, 128, 0), Point3D(128, 0, 0), Point3D(128, 0, 128)),
        (Point3D(128, 128, 128), Point3D(0, 128, 128), Point3D(0, 128, 0)),
        (Point3D(128, 0, 0), Point3D(0, 0, 0), Point3D(0, 0, 128)),
    )
    planes = []
    for index, points in enumerate(faces):
        side_id = resolved_side_ids[index]
        source_ref = _ref(
            "side",
            side_id,
            solid_id=resolved_solid_ref.solid_id,
            side_id=side_id,
            occurrence=resolved_occurrences[index],
            line=10 + index,
        )
        planes.append(
            ImportedSolidPlane(
                side=ImportedSide(side_id=side_id, properties=(), source_ref=source_ref),
                plane=plane_from_points(*points),
                source_ref=source_ref,
            )
        )
    return SolidPlaneSet(solid_ref=resolved_solid_ref, planes=tuple(planes))


def _entry(
    point: object,
    candidate_index: int,
    relation_kinds: tuple[PointPlaneRelation, ...],
    plane_set: SolidPlaneSet,
) -> tuple[SolidCandidateContainmentEntry, CandidatePlaneClassificationSet]:
    candidate = SolidPlaneIntersectionCandidate(
        point=point,  # type: ignore[arg-type]
        plane_indices=(0, 1, 2),
        planes=(plane_set.planes[0], plane_set.planes[1], plane_set.planes[2]),
        solid_ref=plane_set.solid_ref,
    )
    relations = tuple(
        CandidatePlaneRelation(
            plane_index=index,
            solid_plane=plane_set.planes[index],
            relation=relation,
            signed_distance=(
                0.0
                if relation is PointPlaneRelation.ON_PLANE
                else (float(index + 1) if relation is PointPlaneRelation.POSITIVE else -float(index + 1))
            ),
        )
        for index, relation in enumerate(relation_kinds)
    )
    classification_set = CandidatePlaneClassificationSet(
        candidate=candidate,
        solid_ref=plane_set.solid_ref,
        relations=relations,
        negative_count=sum(
            relation is PointPlaneRelation.NEGATIVE for relation in relation_kinds
        ),
        on_plane_count=sum(
            relation is PointPlaneRelation.ON_PLANE for relation in relation_kinds
        ),
        positive_count=sum(
            relation is PointPlaneRelation.POSITIVE for relation in relation_kinds
        ),
    )
    classification_entry = SolidCandidateClassificationEntry(
        candidate_index=candidate_index,
        candidate=candidate,
        result=CandidatePlaneClassificationResult(
            classification_set=classification_set,
            diagnostics=(),
        ),
    )
    evaluation = CandidateHalfSpaceEvaluation(
        candidate=candidate,
        solid_ref=plane_set.solid_ref,
        interior_half_space=solid_geometry_module.InteriorHalfSpace.POSITIVE,
        satisfies_all_half_spaces=True,
        relation_count=len(relations),
        interior_relation_count=classification_set.positive_count,
        boundary_relation_count=classification_set.on_plane_count,
        violating_relation_count=classification_set.negative_count,
        violating_relations=(),
    )
    return (
        SolidCandidateContainmentEntry(
            candidate_index=candidate_index,
            classification_entry=classification_entry,
            evaluation_result=CandidateHalfSpaceEvaluationResult(
                evaluation=evaluation,
                diagnostics=(),
            ),
        ),
        classification_set,
    )


def _candidate_inputs(
    relation_patterns: tuple[tuple[PointPlaneRelation, ...], ...],
    *,
    solid_ref: SourceRef | None = None,
    side_ids: tuple[str | None, ...] | None = None,
    side_occurrences: tuple[int, ...] | None = None,
    duplicate_first_group: bool = False,
    points: tuple[object, ...] | None = None,
) -> tuple[SolidPlaneSet, ImportedSolidVertexCandidateSet]:
    plane_set = _cube_plane_set(
        solid_ref=solid_ref,
        side_ids=side_ids,
        side_occurrences=side_occurrences,
    )
    entries = []
    groups = []
    candidates = []
    duplicate_count = 0
    for index, relation_kinds in enumerate(relation_patterns):
        point = points[index] if points is not None else Point3D(64.0 + index, 64.0, 64.0)
        entry, _ = _entry(point, 100 + index, relation_kinds, plane_set)
        members = (entry, entry) if duplicate_first_group and index == 0 else (entry,)
        duplicate_count += len(members) - 1
        group = SatisfyingCandidatePositionGroup(
            group_index=index,
            canonical_entry=entry,
            canonical_point=point,  # type: ignore[arg-type]
            member_entries=members,
            member_count=len(members),
            duplicate_entry_count=len(members) - 1,
        )
        entries.append(entry)
        groups.append(group)
        candidates.append(
            ImportedSolidVertexCandidate(
                vertex_index=index,
                point=point,  # type: ignore[arg-type]
                source_group=group,
            )
        )

    entry_tuple = tuple(entries)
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
    grouping = SatisfyingCandidatePositionGrouping(
        solid_ref=plane_set.solid_ref,
        source_partition=partition,
        position_epsilon=0.0,
        groups=tuple(groups),
        canonical_entries=entry_tuple,
        satisfying_entry_count=len(entry_tuple) + duplicate_count,
        unique_position_count=len(groups),
        duplicate_entry_count=duplicate_count,
    )
    return (
        plane_set,
        ImportedSolidVertexCandidateSet(
            solid_ref=plane_set.solid_ref,
            source_grouping=grouping,
            vertex_candidates=tuple(candidates),
            vertex_candidate_count=len(candidates),
            source_satisfying_entry_count=len(entry_tuple) + duplicate_count,
            duplicate_source_entry_count=duplicate_count,
        ),
    )


def _empty_inputs(
    *,
    solid_ref: SourceRef | None = None,
) -> tuple[SolidPlaneSet, ImportedSolidVertexCandidateSet]:
    resolved_solid_ref = solid_ref or _ref("solid", "empty-solid", line=2)
    partition = SolidCandidateContainmentPartition(
        solid_ref=resolved_solid_ref,
        all_entries=(),
        satisfying_entries=(),
        violating_entries=(),
        failed_entries=(),
        candidate_count=0,
        satisfying_candidate_count=0,
        violating_candidate_count=0,
        failed_candidate_count=0,
        diagnostics=(),
    )
    grouping = SatisfyingCandidatePositionGrouping(
        solid_ref=resolved_solid_ref,
        source_partition=partition,
        position_epsilon=0.0,
        groups=(),
        canonical_entries=(),
        satisfying_entry_count=0,
        unique_position_count=0,
        duplicate_entry_count=0,
    )
    return (
        SolidPlaneSet(solid_ref=resolved_solid_ref, planes=()),
        ImportedSolidVertexCandidateSet(
            solid_ref=resolved_solid_ref,
            source_grouping=grouping,
            vertex_candidates=(),
            vertex_candidate_count=0,
            source_satisfying_entry_count=0,
            duplicate_source_entry_count=0,
        ),
    )


def _incidence_set(
    source_set: ImportedSolidVertexCandidateSet,
) -> ImportedSolidVertexCandidatePlaneIncidenceSet:
    return describe_imported_solid_vertex_candidate_set_plane_incidence(source_set)


def test_empty_plane_and_incidence_sets_produce_an_empty_result() -> None:
    plane_set, source_set = _empty_inputs()
    source_incidence_set = _incidence_set(source_set)

    result = describe_imported_solid_plane_vertex_candidate_incidence(
        plane_set,
        source_incidence_set,
    )

    assert isinstance(result, ImportedSolidPlaneVertexCandidateIncidenceSet)
    assert result.plane_incidences == ()
    assert result.plane_count == 0
    assert result.vertex_candidate_count == 0
    assert result.total_incidence_count == 0
    assert result.planes_without_incident_vertices_count == 0
    assert result.source_plane_set is plane_set
    assert result.source_vertex_incidence_set is source_incidence_set
    assert result.solid_ref is plane_set.solid_ref
    assert not hasattr(result, "diagnostics")


def test_non_empty_plane_set_and_empty_incidence_set_keep_every_empty_plane_entry() -> None:
    plane_set, empty_source_set = _empty_inputs(
        solid_ref=_ref("solid", "plane-only-solid", line=2)
    )
    full_plane_set = _cube_plane_set(solid_ref=plane_set.solid_ref)
    source_incidence_set = _incidence_set(empty_source_set)

    result = describe_imported_solid_plane_vertex_candidate_incidence(
        full_plane_set,
        source_incidence_set,
    )

    assert result.plane_count == len(full_plane_set.planes) == 6
    assert result.vertex_candidate_count == 0
    assert result.total_incidence_count == 0
    assert result.planes_without_incident_vertices_count == 6
    assert [entry.plane_index for entry in result.plane_incidences] == list(range(6))
    assert all(entry.incident_vertices == () for entry in result.plane_incidences)
    assert all(entry.incident_vertex_count == 0 for entry in result.plane_incidences)


def test_empty_plane_set_with_non_empty_incidence_set_raises_without_inventing_planes() -> None:
    solid_ref = _ref("solid", "empty-plane-solid", line=2)
    empty_plane_set, _ = _empty_inputs(solid_ref=solid_ref)
    _, source_set = _candidate_inputs(
        ((PointPlaneRelation.ON_PLANE,),),
        solid_ref=solid_ref,
    )
    source_incidence_set = _incidence_set(source_set)

    with pytest.raises(ValueError, match="empty plane set"):
        describe_imported_solid_plane_vertex_candidate_incidence(
            empty_plane_set,
            source_incidence_set,
        )


def test_one_plane_with_one_incident_vertex_produces_one_exact_entry() -> None:
    plane_set, source_set = _candidate_inputs(
        ((PointPlaneRelation.ON_PLANE,),)
    )
    source_incidence_set = _incidence_set(source_set)
    one_plane_set = SolidPlaneSet(
        solid_ref=plane_set.solid_ref,
        planes=(plane_set.planes[0],),
    )

    result = describe_imported_solid_plane_vertex_candidate_incidence(
        one_plane_set,
        source_incidence_set,
    )

    assert len(result.plane_incidences) == 1
    plane_incidence = result.plane_incidences[0]
    assert isinstance(plane_incidence, ImportedSolidPlaneVertexCandidateIncidence)
    assert plane_incidence.plane_index == 0
    assert plane_incidence.solid_plane is plane_set.planes[0]
    assert plane_incidence.incident_vertex_count == 1
    assert len(plane_incidence.incident_vertices) == 1
    assert isinstance(
        plane_incidence.incident_vertices[0],
        ImportedSolidPlaneIncidentVertexCandidate,
    )


def test_one_plane_with_multiple_incident_vertices_preserves_candidate_order() -> None:
    plane_set, source_set = _candidate_inputs(
        (
            (PointPlaneRelation.ON_PLANE,),
            (PointPlaneRelation.ON_PLANE,),
            (PointPlaneRelation.ON_PLANE,),
        )
    )
    source_incidence_set = _incidence_set(source_set)
    one_plane_set = SolidPlaneSet(
        solid_ref=plane_set.solid_ref,
        planes=(plane_set.planes[0],),
    )

    result = describe_imported_solid_plane_vertex_candidate_incidence(
        one_plane_set,
        source_incidence_set,
    )

    incident_vertices = result.plane_incidences[0].incident_vertices
    assert [entry.vertex_index for entry in incident_vertices] == [0, 1, 2]
    assert [entry.vertex_candidate for entry in incident_vertices] == list(
        source_set.vertex_candidates
    )
    assert all(entry.plane_relation.relation is PointPlaneRelation.ON_PLANE for entry in incident_vertices)


def test_multiple_planes_follow_solid_plane_order_and_each_plane_has_one_entry() -> None:
    plane_set, source_set = _candidate_inputs(
        (
            (
                PointPlaneRelation.ON_PLANE,
                PointPlaneRelation.POSITIVE,
                PointPlaneRelation.ON_PLANE,
                PointPlaneRelation.POSITIVE,
                PointPlaneRelation.POSITIVE,
                PointPlaneRelation.POSITIVE,
            ),
        )
    )
    source_incidence_set = _incidence_set(source_set)

    result = describe_imported_solid_plane_vertex_candidate_incidence(
        plane_set,
        source_incidence_set,
    )

    assert len(result.plane_incidences) == len(plane_set.planes) == 6
    assert [entry.plane_index for entry in result.plane_incidences] == list(range(6))
    assert [entry.solid_plane for entry in result.plane_incidences] == list(plane_set.planes)
    assert result.plane_count == 6


def test_planes_without_incident_vertices_are_not_skipped_or_merged() -> None:
    plane_set, source_set = _candidate_inputs(
        ((PointPlaneRelation.ON_PLANE, PointPlaneRelation.POSITIVE),)
    )
    source_incidence_set = _incidence_set(source_set)

    result = describe_imported_solid_plane_vertex_candidate_incidence(
        plane_set,
        source_incidence_set,
    )

    assert [entry.incident_vertex_count for entry in result.plane_incidences] == [1, 0, 0, 0, 0, 0]
    assert result.planes_without_incident_vertices_count == 5
    assert len(result.plane_incidences) == 6


def test_retains_plane_candidates_incidences_and_exact_relations() -> None:
    plane_set, source_set = _candidate_inputs(
        (
            (
                PointPlaneRelation.ON_PLANE,
                PointPlaneRelation.POSITIVE,
                PointPlaneRelation.ON_PLANE,
                PointPlaneRelation.NEGATIVE,
            ),
            (
                PointPlaneRelation.POSITIVE,
                PointPlaneRelation.ON_PLANE,
                PointPlaneRelation.POSITIVE,
                PointPlaneRelation.ON_PLANE,
            ),
        ),
        duplicate_first_group=True,
    )
    source_incidence_set = _incidence_set(source_set)
    result = describe_imported_solid_plane_vertex_candidate_incidence(
        plane_set,
        source_incidence_set,
    )

    for plane_index, plane_entry in enumerate(result.plane_incidences):
        assert plane_entry.solid_plane is plane_set.planes[plane_index]
        for incident_vertex in plane_entry.incident_vertices:
            source_incidence = source_incidence_set.incidences[
                incident_vertex.vertex_index
            ]
            assert incident_vertex.vertex_candidate is source_incidence.vertex_candidate
            assert incident_vertex.vertex_incidence is source_incidence
            assert any(
                incident_vertex.plane_relation is relation
                for relation in source_incidence.incident_relations
            )
            assert incident_vertex.plane_relation.relation is PointPlaneRelation.ON_PLANE
            assert incident_vertex.plane_relation.plane_index == plane_index
            assert incident_vertex.plane_relation.solid_plane is plane_entry.solid_plane

    assert result.plane_incidences[0].incident_vertices[0].vertex_candidate.source_group.member_count == 2


def test_source_refs_signed_distances_points_triplets_and_missing_ids_remain_accessible() -> None:
    plane_set, source_set = _candidate_inputs(
        (
            (
                PointPlaneRelation.ON_PLANE,
                PointPlaneRelation.ON_PLANE,
                PointPlaneRelation.POSITIVE,
                PointPlaneRelation.ON_PLANE,
            ),
        ),
        solid_ref=_ref("solid", None, entity_id=None, solid_id=None, occurrence=9, line=2),
        side_ids=("duplicate", "duplicate", None, "duplicate", "side-4", "side-5"),
        side_occurrences=(4, 8, 11, 13, 14, 15),
    )
    source_incidence_set = _incidence_set(source_set)
    source_incidence = source_incidence_set.incidences[0]
    source_classification = source_incidence.classification_set
    result = describe_imported_solid_plane_vertex_candidate_incidence(
        plane_set,
        source_incidence_set,
    )

    assert result.solid_ref is plane_set.solid_ref
    assert result.solid_ref.object_id is None
    assert result.solid_ref.entity_id is None
    assert result.solid_ref.solid_id is None
    retained = [
        entry
        for plane_entry in result.plane_incidences
        for entry in plane_entry.incident_vertices
    ]
    assert len(retained) == 3
    assert all(entry.vertex_incidence is source_incidence for entry in retained)
    assert [entry.plane_relation.signed_distance for entry in retained] == [0.0, 0.0, 0.0]
    assert [entry.plane_relation.solid_plane.source_ref.side_id for entry in retained] == [
        "duplicate",
        "duplicate",
        "duplicate",
    ]
    assert [entry.plane_relation.solid_plane.source_ref.occurrence for entry in retained] == [
        4,
        8,
        13,
    ]
    assert source_classification.candidate.plane_indices == (0, 1, 2)
    assert retained[0].vertex_candidate.point is source_set.vertex_candidates[0].point
    assert retained[0].vertex_candidate.source_group is source_set.vertex_candidates[0].source_group


def test_incidence_is_based_on_complete_relations_not_source_triplets() -> None:
    plane_set, source_set = _candidate_inputs(
        (
            (
                PointPlaneRelation.POSITIVE,
                PointPlaneRelation.POSITIVE,
                PointPlaneRelation.POSITIVE,
                PointPlaneRelation.ON_PLANE,
                PointPlaneRelation.ON_PLANE,
                PointPlaneRelation.ON_PLANE,
            ),
        )
    )
    source_incidence_set = _incidence_set(source_set)

    result = describe_imported_solid_plane_vertex_candidate_incidence(
        plane_set,
        source_incidence_set,
    )

    assert [
        plane_entry.plane_index
        for plane_entry in result.plane_incidences
        for entry in plane_entry.incident_vertices
    ] == [3, 4, 5]
    assert source_set.vertex_candidates[0].source_group.canonical_entry.classification_entry.candidate.plane_indices == (
        0,
        1,
        2,
    )


def test_counts_are_exact_and_total_matches_both_incidence_directions() -> None:
    plane_set, source_set = _candidate_inputs(
        (
            (
                PointPlaneRelation.ON_PLANE,
                PointPlaneRelation.POSITIVE,
                PointPlaneRelation.ON_PLANE,
            ),
            (
                PointPlaneRelation.POSITIVE,
                PointPlaneRelation.ON_PLANE,
                PointPlaneRelation.ON_PLANE,
            ),
        )
    )
    source_incidence_set = _incidence_set(source_set)

    result = describe_imported_solid_plane_vertex_candidate_incidence(
        plane_set,
        source_incidence_set,
    )

    assert result.plane_count == len(result.plane_incidences) == len(plane_set.planes)
    assert result.vertex_candidate_count == source_incidence_set.vertex_candidate_count == len(source_incidence_set.incidences) == 2
    assert result.total_incidence_count == sum(
        entry.incident_vertex_count for entry in result.plane_incidences
    )
    assert result.total_incidence_count == sum(
        incidence.incident_plane_count for incidence in source_incidence_set.incidences
    )
    assert result.total_incidence_count == 4
    assert result.planes_without_incident_vertices_count == sum(
        entry.incident_vertex_count == 0 for entry in result.plane_incidences
    )


def test_zero_one_two_three_and_more_than_four_incidence_counts_remain_descriptive() -> None:
    patterns = (
        (PointPlaneRelation.POSITIVE,) * 6,
        (PointPlaneRelation.ON_PLANE,) + (PointPlaneRelation.POSITIVE,) * 5,
        (PointPlaneRelation.ON_PLANE,) * 2 + (PointPlaneRelation.POSITIVE,) * 4,
        (PointPlaneRelation.ON_PLANE,) * 3 + (PointPlaneRelation.POSITIVE,) * 3,
        (PointPlaneRelation.ON_PLANE,) * 5 + (PointPlaneRelation.POSITIVE,),
        (PointPlaneRelation.ON_PLANE,) * 6,
    )
    plane_set, source_set = _candidate_inputs(patterns)
    source_incidence_set = _incidence_set(source_set)

    result = describe_imported_solid_plane_vertex_candidate_incidence(
        plane_set,
        source_incidence_set,
    )

    assert result.vertex_candidate_count == 6
    assert [
        incidence.incident_plane_count
        for incidence in source_incidence_set.incidences
    ] == [0, 1, 2, 3, 5, 6]
    assert all(not hasattr(entry, "is_valid") for entry in result.plane_incidences)
    assert all(not hasattr(entry, "valid_face") for entry in result.plane_incidences)
    assert result.total_incidence_count == sum(
        incidence.incident_plane_count for incidence in source_incidence_set.incidences
    )


def test_no_incidence_is_duplicated_or_merged() -> None:
    plane_set, source_set = _candidate_inputs(
        (
            (PointPlaneRelation.ON_PLANE, PointPlaneRelation.ON_PLANE),
            (PointPlaneRelation.ON_PLANE, PointPlaneRelation.ON_PLANE),
        )
    )
    source_incidence_set = _incidence_set(source_set)
    result = describe_imported_solid_plane_vertex_candidate_incidence(
        plane_set,
        source_incidence_set,
    )

    pairs = [
        (entry.vertex_index, plane_entry.plane_index)
        for plane_entry in result.plane_incidences
        for entry in plane_entry.incident_vertices
    ]
    assert len(pairs) == len(set(pairs)) == 4
    assert result.total_incidence_count == 4


def test_batch_has_no_geometry_coordinate_or_epsilon_processing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class NoPointInspection:
        def __getattribute__(self, name: str) -> object:
            raise AssertionError(f"candidate point was inspected through {name}")

    point = NoPointInspection()
    plane_set, source_set = _candidate_inputs(
        ((PointPlaneRelation.ON_PLANE,),),
        points=(point,),
    )
    source_incidence_set = _incidence_set(source_set)

    def fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("plane-to-vertex inversion must consume retained models only")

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
    ):
        monkeypatch.setattr(solid_geometry_module, name, fail_if_called, raising=False)

    result = describe_imported_solid_plane_vertex_candidate_incidence(
        plane_set,
        source_incidence_set,
    )

    assert result.plane_incidences[0].incident_vertices[0].vertex_candidate.point is point
    assert tuple(signature(describe_imported_solid_plane_vertex_candidate_incidence).parameters) == (
        "plane_set",
        "vertex_incidence_set",
    )


def test_repeated_calls_preserve_inputs_and_new_models_are_immutable() -> None:
    plane_set, source_set = _candidate_inputs(
        ((PointPlaneRelation.ON_PLANE, PointPlaneRelation.POSITIVE),)
    )
    source_incidence_set = _incidence_set(source_set)
    first = describe_imported_solid_plane_vertex_candidate_incidence(
        plane_set,
        source_incidence_set,
    )
    second = describe_imported_solid_plane_vertex_candidate_incidence(
        plane_set,
        source_incidence_set,
    )

    assert first == second
    assert first.source_plane_set is plane_set
    assert first.source_vertex_incidence_set is source_incidence_set
    with pytest.raises(FrozenInstanceError):
        first.plane_incidences = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.plane_incidences[0].incident_vertex_count = 0  # type: ignore[misc]
    assert plane_set.planes[0].source_ref == source_set.vertex_candidates[0].source_group.canonical_entry.classification_entry.candidate.planes[0].source_ref


def _replace_source_incidence(
    source_incidence_set: ImportedSolidVertexCandidatePlaneIncidenceSet,
    index: int,
    replacement: ImportedSolidVertexCandidatePlaneIncidence,
) -> ImportedSolidVertexCandidatePlaneIncidenceSet:
    incidences = list(source_incidence_set.incidences)
    incidences[index] = replacement
    return replace(source_incidence_set, incidences=tuple(incidences))


def test_mismatched_solid_provenance_raises_narrow_value_error() -> None:
    plane_set, source_set = _candidate_inputs(
        ((PointPlaneRelation.ON_PLANE,),)
    )
    source_incidence_set = _incidence_set(source_set)
    mismatched_plane_set = replace(
        plane_set,
        solid_ref=_ref("solid", "other-solid", solid_id="other-solid", line=2),
    )

    with pytest.raises(ValueError, match="same solid"):
        describe_imported_solid_plane_vertex_candidate_incidence(
            mismatched_plane_set,
            source_incidence_set,
        )


def test_out_of_range_incident_plane_index_raises_without_partial_result() -> None:
    plane_set, source_set = _candidate_inputs(
        ((PointPlaneRelation.ON_PLANE,),)
    )
    source_incidence_set = _incidence_set(source_set)
    original = source_incidence_set.incidences[0]
    bad_relation = replace(original.incident_relations[0], plane_index=99)
    bad_incidence = replace(
        original,
        all_relations=(bad_relation,),
        incident_relations=(bad_relation,),
        incident_plane_indices=(99,),
    )
    malformed = _replace_source_incidence(source_incidence_set, 0, bad_incidence)

    with pytest.raises(ValueError, match="outside the plane set"):
        describe_imported_solid_plane_vertex_candidate_incidence(
            plane_set,
            malformed,
        )


def test_relation_solid_plane_mismatch_raises_without_repairing_input() -> None:
    plane_set, source_set = _candidate_inputs(
        ((PointPlaneRelation.ON_PLANE,),)
    )
    source_incidence_set = _incidence_set(source_set)
    original = source_incidence_set.incidences[0]
    other_plane_set = _cube_plane_set(
        side_ids=("other-0", "other-1", "other-2", "other-3", "other-4", "other-5")
    )
    bad_relation = replace(
        original.incident_relations[0],
        solid_plane=other_plane_set.planes[0],
    )
    bad_incidence = replace(
        original,
        all_relations=(bad_relation,),
        incident_relations=(bad_relation,),
    )
    malformed = _replace_source_incidence(source_incidence_set, 0, bad_incidence)

    with pytest.raises(ValueError, match="does not match plane set"):
        describe_imported_solid_plane_vertex_candidate_incidence(
            plane_set,
            malformed,
        )
    assert original.incident_relations[0].solid_plane is plane_set.planes[0]


def test_non_on_plane_relation_in_incident_relations_raises() -> None:
    plane_set, source_set = _candidate_inputs(
        ((PointPlaneRelation.ON_PLANE,),)
    )
    source_incidence_set = _incidence_set(source_set)
    original = source_incidence_set.incidences[0]
    bad_relation = replace(
        original.incident_relations[0],
        relation=PointPlaneRelation.POSITIVE,
    )
    bad_incidence = replace(
        original,
        all_relations=(bad_relation,),
        incident_relations=(bad_relation,),
    )
    malformed = _replace_source_incidence(source_incidence_set, 0, bad_incidence)

    with pytest.raises(ValueError, match="ON_PLANE"):
        describe_imported_solid_plane_vertex_candidate_incidence(
            plane_set,
            malformed,
        )


def test_malformed_vertex_candidate_identity_raises_and_does_not_continue() -> None:
    plane_set, source_set = _candidate_inputs(
        (
            (PointPlaneRelation.ON_PLANE,),
            (PointPlaneRelation.ON_PLANE,),
            (PointPlaneRelation.ON_PLANE,),
        )
    )
    source_incidence_set = _incidence_set(source_set)
    original = source_incidence_set.incidences[1]
    replacement_candidate = replace(original.vertex_candidate)
    malformed_incidence = replace(
        original,
        vertex_candidate=replacement_candidate,
    )
    malformed = _replace_source_incidence(source_incidence_set, 1, malformed_incidence)

    with pytest.raises(ValueError, match="source candidate order"):
        describe_imported_solid_plane_vertex_candidate_incidence(
            plane_set,
            malformed,
        )


def test_cube_pipeline_inverts_all_twenty_four_incidence_relations() -> None:
    plane_set = _cube_plane_set()
    raw = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)
    classified = classify_solid_intersection_candidates(raw, plane_set, epsilon=1e-9)
    contained = evaluate_solid_candidate_halfspace_containment(classified)
    partition = partition_solid_candidate_containment(contained)
    grouped = group_satisfying_candidate_positions(partition, position_epsilon=1e-9)
    assert grouped.grouping is not None
    source_set = materialize_imported_solid_vertex_candidates(grouped.grouping)
    source_incidence_set = _incidence_set(source_set)

    result = describe_imported_solid_plane_vertex_candidate_incidence(
        plane_set,
        source_incidence_set,
    )

    assert result.plane_count == 6
    assert result.vertex_candidate_count == 8
    assert len(result.plane_incidences) == 6
    assert [entry.incident_vertex_count for entry in result.plane_incidences] == [4] * 6
    assert result.total_incidence_count == 24
    assert result.planes_without_incident_vertices_count == 0
    assert [entry.plane_index for entry in result.plane_incidences] == list(range(6))
    for plane_entry in result.plane_incidences:
        expected = [
            candidate
            for incidence in source_incidence_set.incidences
            for candidate in (incidence.vertex_candidate,)
            if plane_entry.plane_index in incidence.incident_plane_indices
        ]
        assert [entry.vertex_candidate for entry in plane_entry.incident_vertices] == expected
        assert all(
            entry.plane_relation is source_incidence_set.incidences[
                entry.vertex_index
            ].incident_relations[
                source_incidence_set.incidences[entry.vertex_index].incident_plane_indices.index(
                    plane_entry.plane_index
                )
            ]
            for entry in plane_entry.incident_vertices
        )
    assert not hasattr(result, "faces")
    assert not hasattr(result, "valid_face")


def test_mixed_plane_incidence_counts_remain_descriptive_and_ordered() -> None:
    on = PointPlaneRelation.ON_PLANE
    positive = PointPlaneRelation.POSITIVE
    plane_set, source_set = _candidate_inputs(
        (
            (positive, on, positive, on, positive, positive),
            (positive, positive, on, on, positive, positive),
            (positive, positive, on, on, positive, positive),
            (positive, positive, positive, on, positive, positive),
        )
    )
    source_incidence_set = _incidence_set(source_set)

    result = describe_imported_solid_plane_vertex_candidate_incidence(
        plane_set,
        source_incidence_set,
    )

    assert [entry.incident_vertex_count for entry in result.plane_incidences] == [0, 1, 2, 4, 0, 0]
    assert result.total_incidence_count == 7
    assert result.planes_without_incident_vertices_count == 3
    assert all(not hasattr(entry, "is_valid") for entry in result.plane_incidences)
    assert all(not hasattr(entry, "valid_face") for entry in result.plane_incidences)
