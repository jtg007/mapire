"""Focused tests for PHA-C3L batch plane-incidence descriptions."""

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
    ImportedSolidVertexCandidate,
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


def _candidate_set(
    relation_patterns: tuple[tuple[PointPlaneRelation, ...], ...],
    *,
    solid_ref: SourceRef | None = None,
    side_ids: tuple[str | None, ...] | None = None,
    side_occurrences: tuple[int, ...] | None = None,
    duplicate_first_group: bool = False,
    points: tuple[object, ...] | None = None,
) -> ImportedSolidVertexCandidateSet:
    plane_set = _cube_plane_set(
        solid_ref=solid_ref,
        side_ids=side_ids,
        side_occurrences=side_occurrences,
    )
    entries = []
    groups = []
    vertex_candidates = []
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
        vertex_candidates.append(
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
    return ImportedSolidVertexCandidateSet(
        solid_ref=plane_set.solid_ref,
        source_grouping=grouping,
        vertex_candidates=tuple(vertex_candidates),
        vertex_candidate_count=len(vertex_candidates),
        source_satisfying_entry_count=len(entry_tuple) + duplicate_count,
        duplicate_source_entry_count=duplicate_count,
    )


def _cube_candidate_set() -> ImportedSolidVertexCandidateSet:
    plane_set = _cube_plane_set()
    raw = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)
    classified = classify_solid_intersection_candidates(raw, plane_set, epsilon=1e-9)
    contained = evaluate_solid_candidate_halfspace_containment(classified)
    partition = partition_solid_candidate_containment(contained)
    grouped = group_satisfying_candidate_positions(partition, position_epsilon=1e-9)
    assert grouped.grouping is not None
    return materialize_imported_solid_vertex_candidates(grouped.grouping)


def test_empty_candidate_set_produces_empty_incidence_set_without_interpretation() -> None:
    source_set = _candidate_set(())

    result = describe_imported_solid_vertex_candidate_set_plane_incidence(source_set)

    assert isinstance(result, ImportedSolidVertexCandidatePlaneIncidenceSet)
    assert result.incidences == ()
    assert result.vertex_candidate_count == 0
    assert result.incidence_description_count == 0
    assert result.source_vertex_candidate_set is source_set
    assert result.solid_ref is source_set.solid_ref
    assert not hasattr(result, "diagnostics")
    assert not hasattr(result, "is_valid")


def test_one_candidate_produces_one_description_and_retains_the_original_candidate() -> None:
    source_set = _candidate_set(
        ((PointPlaneRelation.ON_PLANE, PointPlaneRelation.POSITIVE),)
    )

    result = describe_imported_solid_vertex_candidate_set_plane_incidence(source_set)

    assert len(result.incidences) == 1
    assert result.incidences[0].vertex_candidate is source_set.vertex_candidates[0]
    assert result.incidences[0].vertex_candidate.vertex_index == 0
    assert result.incidences[0].incident_plane_count == 1


def test_multiple_candidates_have_exact_matching_counts_and_no_duplicates_or_merges() -> None:
    source_set = _candidate_set(
        (
            (PointPlaneRelation.ON_PLANE, PointPlaneRelation.POSITIVE),
            (PointPlaneRelation.POSITIVE, PointPlaneRelation.POSITIVE),
            (PointPlaneRelation.ON_PLANE, PointPlaneRelation.ON_PLANE),
        )
    )

    result = describe_imported_solid_vertex_candidate_set_plane_incidence(source_set)

    assert result.vertex_candidate_count == len(source_set.vertex_candidates) == 3
    assert result.incidence_description_count == len(result.incidences) == 3
    assert result.incidence_description_count == result.vertex_candidate_count
    assert len({id(incidence) for incidence in result.incidences}) == 3


def test_every_candidate_is_processed_exactly_once_and_returned_incidence_identity_is_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_set = _candidate_set(
        (
            (PointPlaneRelation.ON_PLANE, PointPlaneRelation.POSITIVE),
            (PointPlaneRelation.POSITIVE, PointPlaneRelation.ON_PLANE),
            (PointPlaneRelation.NEGATIVE, PointPlaneRelation.ON_PLANE),
        )
    )
    original = solid_geometry_module.describe_imported_solid_vertex_candidate_plane_incidence
    calls: list[ImportedSolidVertexCandidate] = []
    returned = []

    def spy(vertex_candidate: ImportedSolidVertexCandidate) -> object:
        calls.append(vertex_candidate)
        incidence = original(vertex_candidate)
        returned.append(incidence)
        return incidence

    monkeypatch.setattr(
        solid_geometry_module,
        "describe_imported_solid_vertex_candidate_plane_incidence",
        spy,
    )

    result = solid_geometry_module.describe_imported_solid_vertex_candidate_set_plane_incidence(
        source_set
    )

    assert calls == list(source_set.vertex_candidates)
    assert len(calls) == len(source_set.vertex_candidates)
    assert all(result.incidences[index] is returned[index] for index in range(3))


def test_candidate_and_incidence_tuple_order_is_authoritative() -> None:
    source_set = _candidate_set(
        (
            (PointPlaneRelation.POSITIVE,) * 6,
            (PointPlaneRelation.ON_PLANE,) * 2 + (PointPlaneRelation.POSITIVE,) * 4,
            (PointPlaneRelation.ON_PLANE,) * 4 + (PointPlaneRelation.POSITIVE,) * 2,
            (PointPlaneRelation.ON_PLANE,) + (PointPlaneRelation.POSITIVE,) * 5,
        )
    )

    result = describe_imported_solid_vertex_candidate_set_plane_incidence(source_set)

    assert [incidence.incident_plane_count for incidence in result.incidences] == [0, 2, 4, 1]
    assert [incidence.vertex_candidate for incidence in result.incidences] == list(
        source_set.vertex_candidates
    )
    assert [incidence.vertex_candidate.vertex_index for incidence in result.incidences] == [0, 1, 2, 3]


def test_candidate_points_and_source_vertex_candidate_set_are_retained_by_identity() -> None:
    source_set = _candidate_set(
        (
            (PointPlaneRelation.ON_PLANE,),
            (PointPlaneRelation.POSITIVE,),
        )
    )

    result = describe_imported_solid_vertex_candidate_set_plane_incidence(source_set)

    assert result.source_vertex_candidate_set is source_set
    assert result.solid_ref is source_set.solid_ref
    assert [incidence.vertex_candidate.point for incidence in result.incidences] == [
        candidate.point for candidate in source_set.vertex_candidates
    ]
    assert all(
        result.incidences[index].vertex_candidate.point
        is source_set.vertex_candidates[index].point
        for index in range(2)
    )


def test_incidence_descriptions_preserve_complete_relations_and_source_provenance() -> None:
    source_set = _candidate_set(
        (
            (
                PointPlaneRelation.ON_PLANE,
                PointPlaneRelation.POSITIVE,
                PointPlaneRelation.NEGATIVE,
                PointPlaneRelation.ON_PLANE,
            ),
        ),
        side_ids=("duplicate", "duplicate", None, "duplicate", "side-4", "side-5"),
        side_occurrences=(4, 8, 11, 13, 14, 15),
        duplicate_first_group=True,
    )
    source_candidate = source_set.vertex_candidates[0]
    source_group = source_candidate.source_group
    source_classification = (
        source_group.canonical_entry.classification_entry.result.classification_set
    )
    assert source_classification is not None

    result = describe_imported_solid_vertex_candidate_set_plane_incidence(source_set)
    incidence = result.incidences[0]

    assert incidence.vertex_candidate is source_candidate
    assert incidence.classification_set is source_classification
    assert incidence.all_relations is source_classification.relations
    assert all(
        incidence.all_relations[index] is source_classification.relations[index]
        for index in range(4)
    )
    assert source_candidate.source_group is source_group
    assert source_group.member_entries == (source_group.canonical_entry,) * 2
    assert [relation.signed_distance for relation in incidence.all_relations] == [
        0.0,
        2.0,
        -3.0,
        0.0,
    ]
    assert [relation.solid_plane.source_ref.side_id for relation in incidence.all_relations] == [
        "duplicate",
        "duplicate",
        None,
        "duplicate",
    ]
    assert [relation.solid_plane.source_ref.occurrence for relation in incidence.all_relations] == [
        4,
        8,
        11,
        13,
    ]


def test_incidence_is_not_derived_from_the_original_three_plane_triplet() -> None:
    source_set = _candidate_set(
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

    result = describe_imported_solid_vertex_candidate_set_plane_incidence(source_set)

    candidate = result.incidences[0].vertex_candidate
    assert candidate.source_group.canonical_entry.classification_entry.candidate.plane_indices == (
        0,
        1,
        2,
    )
    assert result.incidences[0].incident_plane_indices == (3, 4, 5)


def test_zero_one_two_three_and_more_than_three_incident_planes_remain_represented() -> None:
    source_set = _candidate_set(
        (
            (PointPlaneRelation.POSITIVE,) * 6,
            (PointPlaneRelation.ON_PLANE,) + (PointPlaneRelation.POSITIVE,) * 5,
            (PointPlaneRelation.ON_PLANE,) * 2 + (PointPlaneRelation.POSITIVE,) * 4,
            (PointPlaneRelation.ON_PLANE,) * 3 + (PointPlaneRelation.POSITIVE,) * 3,
            (PointPlaneRelation.ON_PLANE,) * 4 + (PointPlaneRelation.POSITIVE,) * 2,
        )
    )

    result = describe_imported_solid_vertex_candidate_set_plane_incidence(source_set)

    assert [incidence.incident_plane_count for incidence in result.incidences] == [0, 1, 2, 3, 4]
    assert result.incidence_description_count == 5
    assert all(not hasattr(incidence, "is_valid") for incidence in result.incidences)
    assert all(not hasattr(incidence, "final_vertex") for incidence in result.incidences)


def test_negative_relations_remain_descriptive_and_accessible() -> None:
    source_set = _candidate_set(
        (
            (
                PointPlaneRelation.ON_PLANE,
                PointPlaneRelation.NEGATIVE,
                PointPlaneRelation.POSITIVE,
            ),
        )
    )

    result = describe_imported_solid_vertex_candidate_set_plane_incidence(source_set)

    assert [relation.plane_index for relation in result.incidences[0].negative_relations] == [1]
    assert result.incidences[0].negative_relation_count == 1
    assert not hasattr(result, "diagnostics")


def test_no_candidate_is_filtered_by_incidence_count_and_no_face_or_validity_model_is_added() -> None:
    source_set = _candidate_set(
        (
            (PointPlaneRelation.POSITIVE,) * 6,
            (PointPlaneRelation.ON_PLANE,) * 4 + (PointPlaneRelation.POSITIVE,) * 2,
            (PointPlaneRelation.ON_PLANE,) * 3 + (PointPlaneRelation.POSITIVE,) * 3,
        )
    )

    result = describe_imported_solid_vertex_candidate_set_plane_incidence(source_set)

    assert len(result.incidences) == len(source_set.vertex_candidates) == 3
    assert not hasattr(result, "faces")
    assert not hasattr(result, "final_vertices")
    assert not hasattr(result, "valid_solid")


def test_batch_has_no_geometry_calls_coordinate_processing_or_epsilon_parameter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_set = _candidate_set(
        ((PointPlaneRelation.ON_PLANE, PointPlaneRelation.POSITIVE),)
    )

    def fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("batch incidence description must delegate without geometry")

    for name in (
        "intersect_three_planes",
        "enumerate_solid_plane_intersections",
        "classify_point_against_plane",
        "classify_intersection_candidate_against_solid_planes",
        "classify_solid_intersection_candidates",
        "evaluate_candidate_positive_halfspace_containment",
        "evaluate_solid_candidate_halfspace_containment",
        "partition_solid_candidate_containment",
        "group_satisfying_candidate_positions",
        "materialize_imported_solid_vertex_candidates",
    ):
        monkeypatch.setattr(solid_geometry_module, name, fail_if_called)

    result = describe_imported_solid_vertex_candidate_set_plane_incidence(source_set)

    assert result.incidence_description_count == 1
    assert tuple(signature(describe_imported_solid_vertex_candidate_set_plane_incidence).parameters) == (
        "vertex_candidate_set",
    )


def test_batch_does_not_inspect_candidate_coordinates() -> None:
    class NoPointInspection:
        def __getattribute__(self, name: str) -> object:
            raise AssertionError(f"candidate point was inspected through {name}")

    point = NoPointInspection()
    source_set = _candidate_set(
        ((PointPlaneRelation.ON_PLANE, PointPlaneRelation.POSITIVE),),
        points=(point,),
    )

    result = describe_imported_solid_vertex_candidate_set_plane_incidence(source_set)

    assert result.incidences[0].vertex_candidate.point is point


def test_repeated_calls_preserve_input_and_new_incidence_set_is_immutable() -> None:
    source_set = _candidate_set(
        ((PointPlaneRelation.ON_PLANE, PointPlaneRelation.POSITIVE),)
    )

    first = describe_imported_solid_vertex_candidate_set_plane_incidence(source_set)
    second = describe_imported_solid_vertex_candidate_set_plane_incidence(source_set)

    assert first == second
    assert first.source_vertex_candidate_set is source_set
    with pytest.raises(FrozenInstanceError):
        first.incidences = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.vertex_candidate_count = 0  # type: ignore[misc]


def test_missing_canonical_classification_propagates_value_error_without_partial_result() -> None:
    source_set = _candidate_set(
        (
            (PointPlaneRelation.ON_PLANE,),
            (PointPlaneRelation.POSITIVE,),
            (PointPlaneRelation.ON_PLANE,),
        )
    )
    malformed_candidate = source_set.vertex_candidates[1]
    malformed_entry = malformed_candidate.source_group.canonical_entry
    incomplete_classification = replace(
        malformed_entry.classification_entry,
        result=CandidatePlaneClassificationResult(
            classification_set=None,
            diagnostics=(),
        ),
    )
    incomplete_entry = replace(
        malformed_entry,
        classification_entry=incomplete_classification,
    )
    incomplete_group = replace(
        malformed_candidate.source_group,
        canonical_entry=incomplete_entry,
        member_entries=(incomplete_entry,),
    )
    malformed_candidate = replace(malformed_candidate, source_group=incomplete_group)
    malformed_set = replace(
        source_set,
        vertex_candidates=(
            source_set.vertex_candidates[0],
            malformed_candidate,
            source_set.vertex_candidates[2],
        ),
    )

    with pytest.raises(ValueError, match="no complete classification"):
        describe_imported_solid_vertex_candidate_set_plane_incidence(malformed_set)


def test_complete_cube_pipeline_describes_all_eight_candidates_in_order() -> None:
    source_set = _cube_candidate_set()

    result = describe_imported_solid_vertex_candidate_set_plane_incidence(source_set)

    assert result.vertex_candidate_count == 8
    assert result.incidence_description_count == 8
    assert [
        incidence.vertex_candidate for incidence in result.incidences
    ] == list(source_set.vertex_candidates)
    assert [
        incidence.vertex_candidate.vertex_index for incidence in result.incidences
    ] == list(range(8))
    assert all(incidence.relation_count == 6 for incidence in result.incidences)
    assert all(incidence.incident_plane_count == 3 for incidence in result.incidences)
    assert all(incidence.positive_relation_count == 3 for incidence in result.incidences)
    assert all(incidence.negative_relation_count == 0 for incidence in result.incidences)
    assert result.source_vertex_candidate_set is source_set
    assert not hasattr(result, "final_vertices")
    assert not hasattr(result, "valid_solid")


def test_mixed_incidence_counts_are_all_preserved_in_direct_candidate_set() -> None:
    source_ref = _ref(
        "solid",
        None,
        entity_id=None,
        solid_id=None,
        occurrence=9,
        line=2,
    )
    source_set = _candidate_set(
        (
            (PointPlaneRelation.POSITIVE,) * 6,
            (PointPlaneRelation.ON_PLANE,) * 2 + (PointPlaneRelation.POSITIVE,) * 4,
            (PointPlaneRelation.ON_PLANE,) * 3 + (PointPlaneRelation.POSITIVE,) * 3,
            (PointPlaneRelation.ON_PLANE,) * 4 + (PointPlaneRelation.POSITIVE,) * 2,
        ),
        solid_ref=source_ref,
        duplicate_first_group=True,
    )

    result = describe_imported_solid_vertex_candidate_set_plane_incidence(source_set)

    assert result.solid_ref is source_ref
    assert [incidence.incident_plane_count for incidence in result.incidences] == [0, 2, 3, 4]
    assert result.incidence_description_count == len(source_set.vertex_candidates) == 4
    assert [incidence.vertex_candidate.vertex_index for incidence in result.incidences] == [0, 1, 2, 3]
    assert result.incidences[0].vertex_candidate.source_group.member_count == 2
    assert all(not hasattr(incidence, "is_valid") for incidence in result.incidences)
