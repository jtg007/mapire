"""Focused tests for PHA-C3J provisional vertex-candidate materialization."""

from dataclasses import FrozenInstanceError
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
    ImportedSolidVertexCandidateSet,
    ImportedSolidVertexCandidate,
    ImportedSolidPlane,
    Point3D,
    PointPlaneRelation,
    SolidCandidateClassificationEntry,
    SolidCandidateContainmentBatchResult,
    SolidCandidateContainmentEntry,
    SolidCandidateContainmentPartition,
    SolidPlaneIntersectionCandidate,
    SolidPlaneSet,
    SourceRef,
    SatisfyingCandidatePositionGroup,
    SatisfyingCandidatePositionGrouping,
    enumerate_solid_plane_intersections,
    classify_solid_intersection_candidates,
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


def _plane_set(
    *,
    solid_ref: SourceRef | None = None,
    side_ids: tuple[str | None, str | None, str | None] = (
        "side-0",
        "side-1",
        "side-2",
    ),
    side_occurrences: tuple[int, int, int] = (0, 1, 2),
) -> SolidPlaneSet:
    resolved_solid_ref = solid_ref or _ref("solid", "solid-1", line=2)
    points = (
        (Point3D(0, -1, -1), Point3D(0, 1, -1), Point3D(0, -1, 1)),
        (Point3D(-1, 0, -1), Point3D(-1, 0, 1), Point3D(1, 0, -1)),
        (Point3D(-1, -1, 0), Point3D(1, -1, 0), Point3D(-1, 1, 0)),
    )
    planes = []
    for index, (point_a, point_b, point_c) in enumerate(points):
        side_id = side_ids[index]
        side_ref = _ref(
            "side",
            side_id,
            solid_id=resolved_solid_ref.solid_id,
            side_id=side_id,
            occurrence=side_occurrences[index],
            line=10 + index,
        )
        planes.append(
            ImportedSolidPlane(
                side=ImportedSide(side_id=side_id, properties=(), source_ref=side_ref),
                plane=plane_from_points(point_a, point_b, point_c),
                source_ref=side_ref,
            )
        )
    return SolidPlaneSet(solid_ref=resolved_solid_ref, planes=tuple(planes))


def _containment_entry(
    point: Point3D,
    candidate_index: int,
    *,
    solid_ref: SourceRef | None = None,
    side_ids: tuple[str | None, str | None, str | None] = (
        "side-0",
        "side-1",
        "side-2",
    ),
    side_occurrences: tuple[int, int, int] = (0, 1, 2),
    plane_indices: tuple[int, int, int] = (0, 1, 2),
) -> SolidCandidateContainmentEntry:
    plane_set = _plane_set(
        solid_ref=solid_ref,
        side_ids=side_ids,
        side_occurrences=side_occurrences,
    )
    candidate = SolidPlaneIntersectionCandidate(
        point=point,
        plane_indices=plane_indices,
        planes=tuple(plane_set.planes[index] for index in plane_indices),
        solid_ref=plane_set.solid_ref,
    )
    relations = tuple(
        CandidatePlaneRelation(
            plane_index=index,
            solid_plane=plane_set.planes[index],
            relation=PointPlaneRelation.POSITIVE,
            signed_distance=float(index + 1),
        )
        for index in range(3)
    )
    classification_set = CandidatePlaneClassificationSet(
        candidate=candidate,
        solid_ref=plane_set.solid_ref,
        relations=relations,
        negative_count=0,
        on_plane_count=0,
        positive_count=3,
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
        relation_count=3,
        interior_relation_count=3,
        boundary_relation_count=0,
        violating_relation_count=0,
        violating_relations=(),
    )
    return SolidCandidateContainmentEntry(
        candidate_index=candidate_index,
        classification_entry=classification_entry,
        evaluation_result=CandidateHalfSpaceEvaluationResult(
            evaluation=evaluation,
            diagnostics=(),
        ),
    )


def _failed_containment_entry(point: Point3D, candidate_index: int) -> SolidCandidateContainmentEntry:
    entry = _containment_entry(point, candidate_index)
    diagnostic = entry.evaluation_result
    assert diagnostic is not None
    return SolidCandidateContainmentEntry(
        candidate_index=entry.candidate_index,
        classification_entry=entry.classification_entry,
        evaluation_result=CandidateHalfSpaceEvaluationResult(
            evaluation=None,
            diagnostics=diagnostic.diagnostics,
        ),
    )


def _batch(
    entries: tuple[SolidCandidateContainmentEntry, ...],
) -> SolidCandidateContainmentBatchResult:
    satisfying = sum(
        entry.evaluation_result is not None
        and entry.evaluation_result.evaluation is not None
        and entry.evaluation_result.evaluation.satisfies_all_half_spaces
        for entry in entries
    )
    evaluated = sum(
        entry.evaluation_result is not None
        and entry.evaluation_result.evaluation is not None
        for entry in entries
    )
    solid_ref = entries[0].classification_entry.candidate.solid_ref if entries else _ref("solid", "solid-1")
    return SolidCandidateContainmentBatchResult(
        solid_ref=solid_ref,
        entries=entries,
        candidate_count=len(entries),
        evaluated_candidate_count=evaluated,
        satisfying_candidate_count=satisfying,
        violating_candidate_count=evaluated - satisfying,
        failed_candidate_count=len(entries) - evaluated,
        diagnostics=(),
    )


def _grouping(
    groups: tuple[SatisfyingCandidatePositionGroup, ...],
    *,
    entries: tuple[SolidCandidateContainmentEntry, ...] | None = None,
    solid_ref: SourceRef | None = None,
) -> SatisfyingCandidatePositionGrouping:
    satisfying_entries = entries or tuple(
        entry for group in groups for entry in group.member_entries
    )
    resolved_solid_ref = solid_ref or (
        groups[0].canonical_entry.classification_entry.candidate.solid_ref
        if groups
        else _ref("solid", "solid-1")
    )
    partition = SolidCandidateContainmentPartition(
        solid_ref=resolved_solid_ref,
        all_entries=satisfying_entries,
        satisfying_entries=satisfying_entries,
        violating_entries=(),
        failed_entries=(),
        candidate_count=len(satisfying_entries),
        satisfying_candidate_count=len(satisfying_entries),
        violating_candidate_count=0,
        failed_candidate_count=0,
        diagnostics=(),
    )
    return SatisfyingCandidatePositionGrouping(
        solid_ref=resolved_solid_ref,
        source_partition=partition,
        position_epsilon=0.0,
        groups=groups,
        canonical_entries=tuple(group.canonical_entry for group in groups),
        satisfying_entry_count=len(satisfying_entries),
        unique_position_count=len(groups),
        duplicate_entry_count=len(satisfying_entries) - len(groups),
    )


def _position_group(
    group_index: int,
    entries: tuple[SolidCandidateContainmentEntry, ...],
) -> SatisfyingCandidatePositionGroup:
    return SatisfyingCandidatePositionGroup(
        group_index=group_index,
        canonical_entry=entries[0],
        canonical_point=entries[0].classification_entry.candidate.point,
        member_entries=entries,
        member_count=len(entries),
        duplicate_entry_count=len(entries) - 1,
    )


def test_empty_grouping_produces_empty_vertex_candidate_set() -> None:
    grouping = _grouping(())

    result = materialize_imported_solid_vertex_candidates(grouping)

    assert result == ImportedSolidVertexCandidateSet(
        solid_ref=grouping.solid_ref,
        source_grouping=grouping,
        vertex_candidates=(),
        vertex_candidate_count=0,
        source_satisfying_entry_count=0,
        duplicate_source_entry_count=0,
    )


def test_one_group_produces_exactly_one_ordered_candidate_with_same_point_and_group() -> None:
    point = Point3D(1.5, -2.0, 3.25)
    entry = _containment_entry(point, 7)
    group = _position_group(0, (entry,))
    grouping = _grouping((group,))

    result = materialize_imported_solid_vertex_candidates(grouping)

    assert result.vertex_candidate_count == 1
    assert len(result.vertex_candidates) == 1
    vertex = result.vertex_candidates[0]
    assert isinstance(vertex, ImportedSolidVertexCandidate)
    assert vertex.vertex_index == 0
    assert vertex.point is point
    assert vertex.point is group.canonical_point
    assert vertex.source_group is group


def test_multiple_groups_follow_source_group_order_and_have_sequential_indices() -> None:
    first = _containment_entry(Point3D(1.0, 0.0, 0.0), 10)
    second = _containment_entry(Point3D(2.0, 0.0, 0.0), 3)
    third = _containment_entry(Point3D(-1.0, 4.0, 8.0), 9)
    groups = (
        _position_group(0, (first,)),
        _position_group(1, (second,)),
        _position_group(2, (third,)),
    )

    result = materialize_imported_solid_vertex_candidates(_grouping(groups))

    assert result.vertex_candidate_count == 3
    assert [vertex.vertex_index for vertex in result.vertex_candidates] == [0, 1, 2]
    assert [vertex.vertex_index for vertex in result.vertex_candidates] == list(
        range(len(result.vertex_candidates))
    )
    assert [vertex.source_group for vertex in result.vertex_candidates] == list(groups)


def test_duplicate_group_members_and_complete_provenance_remain_accessible() -> None:
    first = _containment_entry(
        Point3D(4.0, 5.0, 6.0),
        3,
        side_ids=("same", "same", None),
        side_occurrences=(3, 4, 7),
        plane_indices=(0, 1, 2),
    )
    second = _containment_entry(
        Point3D(4.0, 5.0, 6.0),
        4,
        side_ids=("same", "same", None),
        side_occurrences=(3, 4, 7),
        plane_indices=(2, 1, 0),
    )
    group = _position_group(0, (first, second))
    grouping = _grouping((group,))

    result = materialize_imported_solid_vertex_candidates(grouping)
    source_group = result.vertex_candidates[0].source_group

    assert source_group is group
    assert source_group.member_entries == (first, second)
    assert [entry.candidate_index for entry in source_group.member_entries] == [3, 4]
    assert [
        entry.classification_entry.candidate.plane_indices
        for entry in source_group.member_entries
    ] == [(0, 1, 2), (2, 1, 0)]
    assert [
        relation.signed_distance
        for relation in source_group.member_entries[1].classification_entry.result.classification_set.relations
    ] == [1.0, 2.0, 3.0]
    assert [
        plane.source_ref.occurrence
        for plane in source_group.member_entries[1].classification_entry.candidate.planes
    ] == [7, 4, 3]


def test_counts_and_point_identity_are_copied_from_grouping_without_recalculation() -> None:
    first = _containment_entry(Point3D(0.0, 0.0, 0.0), 0)
    duplicate = _containment_entry(Point3D(0.0, 0.0, 0.0), 1)
    second = _containment_entry(Point3D(10.0, 0.0, 0.0), 2)
    groups = (
        _position_group(0, (first, duplicate)),
        _position_group(1, (second,)),
    )
    grouping = _grouping(groups)

    result = materialize_imported_solid_vertex_candidates(grouping)

    assert result.vertex_candidate_count == len(result.vertex_candidates) == 2
    assert result.vertex_candidate_count == grouping.unique_position_count == len(grouping.groups)
    assert result.source_satisfying_entry_count == grouping.satisfying_entry_count == 3
    assert result.duplicate_source_entry_count == grouping.duplicate_entry_count == 1
    assert result.source_satisfying_entry_count == result.vertex_candidate_count + result.duplicate_source_entry_count
    assert result.source_grouping is grouping
    assert result.solid_ref is grouping.solid_ref
    assert result.vertex_candidates[0].point is first.classification_entry.candidate.point
    assert result.vertex_candidates[1].point is second.classification_entry.candidate.point


def test_missing_ids_duplicate_ids_and_occurrences_are_preserved() -> None:
    solid_ref = _ref("solid", None, entity_id=None, solid_id=None, occurrence=9)
    entry = _containment_entry(
        Point3D(1.0, 2.0, 3.0),
        0,
        solid_ref=solid_ref,
        side_ids=("duplicate", "duplicate", None),
        side_occurrences=(4, 8, 11),
    )
    grouping = _grouping((_position_group(0, (entry,)),), solid_ref=solid_ref)

    result = materialize_imported_solid_vertex_candidates(grouping)
    source_group = result.vertex_candidates[0].source_group
    source_candidate = source_group.canonical_entry.classification_entry.candidate

    assert result.solid_ref.object_id is None
    assert result.solid_ref.entity_id is None
    assert result.solid_ref.solid_id is None
    assert source_candidate.solid_ref is solid_ref
    assert [plane.source_ref.side_id for plane in source_candidate.planes] == [
        "duplicate",
        "duplicate",
        None,
    ]
    assert [plane.source_ref.occurrence for plane in source_candidate.planes] == [4, 8, 11]


def test_materialization_calls_no_geometry_function_has_no_epsilon_and_adds_no_vertex_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = _containment_entry(Point3D(0.0, 0.0, 0.0), 0)
    grouping = _grouping((_position_group(0, (entry,)),))

    def fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("materialization must consume the existing grouping only")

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
    ):
        monkeypatch.setattr(solid_geometry_module, name, fail_if_called)

    result = materialize_imported_solid_vertex_candidates(grouping)

    assert result.vertex_candidate_count == 1
    assert tuple(signature(materialize_imported_solid_vertex_candidates).parameters) == (
        "grouping",
    )
    assert not hasattr(result, "final_vertices")
    assert not hasattr(result, "valid_vertices")
    assert not hasattr(result, "convex")
    assert not hasattr(result, "closed")
    assert not hasattr(result, "collision")


def test_materialization_does_not_inspect_or_transform_canonical_point() -> None:
    class NoPointInspection:
        def __eq__(self, other: object) -> bool:
            raise AssertionError("canonical point must only be retained")

    point = NoPointInspection()
    entry = _containment_entry(point, 0)  # type: ignore[arg-type]
    group = SatisfyingCandidatePositionGroup(
        group_index=0,
        canonical_entry=entry,
        canonical_point=point,  # type: ignore[arg-type]
        member_entries=(entry,),
        member_count=1,
        duplicate_entry_count=0,
    )
    grouping = _grouping((group,))

    result = materialize_imported_solid_vertex_candidates(grouping)

    assert result.vertex_candidates[0].point is point
    assert result.vertex_candidates[0].source_group.canonical_point is point


def test_repeated_calls_preserve_input_and_all_new_models_are_immutable() -> None:
    entry = _containment_entry(Point3D(0.0, 0.0, 0.0), 0)
    grouping = _grouping((_position_group(0, (entry,)),))
    before = grouping

    first = materialize_imported_solid_vertex_candidates(grouping)
    second = materialize_imported_solid_vertex_candidates(grouping)

    assert first == second
    assert grouping == before
    with pytest.raises(FrozenInstanceError):
        first.vertex_candidates = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.vertex_candidates[0].point = Point3D(9.0, 9.0, 9.0)  # type: ignore[misc]


def test_duplicate_position_integration_creates_one_candidate_and_keeps_both_members() -> None:
    first = _containment_entry(Point3D(7.0, 8.0, 9.0), 0, plane_indices=(0, 1, 2))
    second = _containment_entry(Point3D(7.0, 8.0, 9.0), 1, plane_indices=(2, 1, 0))
    partition = partition_solid_candidate_containment(
        _batch((first, second))
    )
    grouped_result = group_satisfying_candidate_positions(
        partition,
        position_epsilon=0.0,
    )
    assert grouped_result.grouping is not None

    result = materialize_imported_solid_vertex_candidates(grouped_result.grouping)

    assert result.vertex_candidate_count == 1
    assert result.source_satisfying_entry_count == 2
    assert result.duplicate_source_entry_count == 1
    assert result.vertex_candidates[0].source_group.member_entries == (first, second)
    assert result.vertex_candidates[0].source_group.canonical_entry is first


def test_complete_core_cube_pipeline_materializes_eight_provisional_candidates() -> None:
    plane_set = SolidPlaneSet(
        solid_ref=_ref("solid", "cube-solid", line=2),
        planes=tuple(
            ImportedSolidPlane(
                side=ImportedSide(
                    side_id=f"side-{index}",
                    properties=(),
                    source_ref=_ref(
                        "side",
                        f"side-{index}",
                        solid_id="cube-solid",
                        side_id=f"side-{index}",
                        occurrence=index,
                        line=10 + index,
                    ),
                ),
                plane=plane_from_points(*points),
                source_ref=_ref(
                    "side",
                    f"side-{index}",
                    solid_id="cube-solid",
                    side_id=f"side-{index}",
                    occurrence=index,
                    line=10 + index,
                ),
            )
            for index, points in enumerate(
                (
                    (Point3D(0, 128, 128), Point3D(128, 128, 128), Point3D(128, 0, 128)),
                    (Point3D(0, 0, 0), Point3D(128, 0, 0), Point3D(128, 128, 0)),
                    (Point3D(0, 128, 128), Point3D(0, 0, 128), Point3D(0, 0, 0)),
                    (Point3D(128, 128, 0), Point3D(128, 0, 0), Point3D(128, 0, 128)),
                    (Point3D(128, 128, 128), Point3D(0, 128, 128), Point3D(0, 128, 0)),
                    (Point3D(128, 0, 0), Point3D(0, 0, 0), Point3D(0, 0, 128)),
                )
            )
        ),
    )
    raw = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)
    classified = classify_solid_intersection_candidates(raw, plane_set, epsilon=1e-9)
    contained = evaluate_solid_candidate_halfspace_containment(classified)
    partition = partition_solid_candidate_containment(contained)
    grouped = group_satisfying_candidate_positions(partition, position_epsilon=1e-9)
    assert grouped.grouping is not None

    result = materialize_imported_solid_vertex_candidates(grouped.grouping)

    assert result.source_satisfying_entry_count == 8
    assert result.vertex_candidate_count == 8
    assert result.vertex_candidate_count == grouped.grouping.unique_position_count
    assert result.duplicate_source_entry_count == 0
    assert [candidate.vertex_index for candidate in result.vertex_candidates] == list(range(8))
    assert [candidate.source_group for candidate in result.vertex_candidates] == list(
        grouped.grouping.groups
    )
    assert all(
        candidate.point is candidate.source_group.canonical_point
        for candidate in result.vertex_candidates
    )
    assert not hasattr(result, "final_vertices")
