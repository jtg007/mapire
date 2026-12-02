"""Focused tests for PHA-C3I satisfying candidate position grouping."""

from dataclasses import FrozenInstanceError
import math
from inspect import signature

import pytest

import core.imported_map.solid_geometry as solid_geometry_module
from core.imported_map import (
    CandidateHalfSpaceEvaluation,
    CandidateHalfSpaceEvaluationResult,
    CandidatePlaneClassificationResult,
    CandidatePlaneClassificationSet,
    CandidatePlaneRelation,
    GeometryDiagnostic,
    ImportedSide,
    ImportedSolidPlane,
    ImportSeverity,
    InteriorHalfSpace,
    Point3D,
    PointPlaneRelation,
    SolidCandidateClassificationBatchResult,
    SolidCandidateClassificationEntry,
    SolidCandidateContainmentBatchResult,
    SolidCandidateContainmentEntry,
    SolidCandidateContainmentPartition,
    SolidPlaneIntersectionCandidate,
    SolidPlaneSet,
    SourceRef,
    SatisfyingCandidatePositionGroup,
    SatisfyingCandidatePositionGrouping,
    SatisfyingCandidatePositionGroupingResult,
    VMF_GEOMETRY_CANDIDATE_POSITION_EPSILON_INVALID,
    VMF_GEOMETRY_CANDIDATE_POSITION_NONFINITE,
    classify_solid_intersection_candidates,
    enumerate_solid_plane_intersections,
    evaluate_solid_candidate_halfspace_containment,
    group_satisfying_candidate_positions,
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


def _writer_convention_plane_set(
    *,
    solid_ref: SourceRef | None = None,
    side_ids: tuple[str | None, ...] | None = None,
    side_occurrences: tuple[int, ...] | None = None,
) -> SolidPlaneSet:
    points = (
        (Point3D(0, 128, 128), Point3D(128, 128, 128), Point3D(128, 0, 128)),
        (Point3D(0, 0, 0), Point3D(128, 0, 0), Point3D(128, 128, 0)),
        (Point3D(0, 128, 128), Point3D(0, 0, 128), Point3D(0, 0, 0)),
        (Point3D(128, 128, 0), Point3D(128, 0, 0), Point3D(128, 0, 128)),
        (Point3D(128, 128, 128), Point3D(0, 128, 128), Point3D(0, 128, 0)),
        (Point3D(128, 0, 0), Point3D(0, 0, 0), Point3D(0, 0, 128)),
    )
    resolved_solid_ref = solid_ref or _ref("solid", "solid-1", line=2)
    resolved_side_ids = (
        side_ids if side_ids is not None else tuple(f"side-{index}" for index in range(6))
    )
    resolved_occurrences = (
        side_occurrences if side_occurrences is not None else tuple(range(6))
    )
    planes = []
    for index, (point_a, point_b, point_c) in enumerate(points):
        side_id = resolved_side_ids[index]
        side_ref = _ref(
            "side",
            side_id,
            solid_id=resolved_solid_ref.solid_id,
            side_id=side_id,
            occurrence=resolved_occurrences[index],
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
    outcome: str = "satisfying",
    solid_ref: SourceRef | None = None,
    side_ids: tuple[str | None, ...] | None = None,
    side_occurrences: tuple[int, ...] | None = None,
    plane_indices: tuple[int, int, int] = (0, 1, 2),
) -> SolidCandidateContainmentEntry:
    plane_set = _writer_convention_plane_set(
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
    classification_set = CandidatePlaneClassificationSet(
        candidate=candidate,
        solid_ref=plane_set.solid_ref,
        relations=tuple(
            CandidatePlaneRelation(
                plane_index=index,
                solid_plane=plane_set.planes[index],
                relation=(
                    PointPlaneRelation.NEGATIVE
                    if outcome == "violating"
                    else PointPlaneRelation.POSITIVE
                ),
                signed_distance=float(index + 1),
            )
            for index in range(6)
        ),
        negative_count=6 if outcome == "violating" else 0,
        on_plane_count=0,
        positive_count=0 if outcome == "violating" else 6,
    )
    classification_entry = SolidCandidateClassificationEntry(
        candidate_index=candidate_index,
        candidate=candidate,
        result=CandidatePlaneClassificationResult(
            classification_set=classification_set,
            diagnostics=(),
        ),
    )
    if outcome == "failed_classification":
        diagnostic = GeometryDiagnostic(
            code="classification-failure",
            severity=ImportSeverity.ERROR,
            message="classification-failure",
            source_ref=plane_set.solid_ref,
        )
        classification_entry = SolidCandidateClassificationEntry(
            candidate_index=candidate_index,
            candidate=candidate,
            result=CandidatePlaneClassificationResult(
                classification_set=None,
                diagnostics=(diagnostic,),
            ),
        )
        evaluation_result = None
    elif outcome == "evaluation_failure":
        diagnostic = GeometryDiagnostic(
            code="containment-failure",
            severity=ImportSeverity.ERROR,
            message="containment-failure",
            source_ref=plane_set.solid_ref,
        )
        evaluation_result = CandidateHalfSpaceEvaluationResult(
            evaluation=None,
            diagnostics=(diagnostic,),
        )
    else:
        evaluation = CandidateHalfSpaceEvaluation(
            candidate=candidate,
            solid_ref=plane_set.solid_ref,
            interior_half_space=InteriorHalfSpace.POSITIVE,
            satisfies_all_half_spaces=outcome == "satisfying",
            relation_count=6,
            interior_relation_count=6 if outcome == "satisfying" else 0,
            boundary_relation_count=0,
            violating_relation_count=6 if outcome == "violating" else 0,
            violating_relations=(),
        )
        evaluation_result = CandidateHalfSpaceEvaluationResult(
            evaluation=evaluation,
            diagnostics=(),
        )
    return SolidCandidateContainmentEntry(
        candidate_index=candidate_index,
        classification_entry=classification_entry,
        evaluation_result=evaluation_result,
    )


def _batch(
    entries: tuple[SolidCandidateContainmentEntry, ...],
    *,
    solid_ref: SourceRef | None = None,
    diagnostics: tuple[GeometryDiagnostic, ...] = (),
) -> SolidCandidateContainmentBatchResult:
    resolved_solid_ref = solid_ref or (
        entries[0].classification_entry.candidate.solid_ref
        if entries
        else _ref("solid", "solid-1")
    )
    evaluated = sum(
        entry.evaluation_result is not None
        and entry.evaluation_result.evaluation is not None
        for entry in entries
    )
    satisfying = sum(
        entry.evaluation_result is not None
        and entry.evaluation_result.evaluation is not None
        and entry.evaluation_result.evaluation.satisfies_all_half_spaces
        for entry in entries
    )
    return SolidCandidateContainmentBatchResult(
        solid_ref=resolved_solid_ref,
        entries=entries,
        candidate_count=len(entries),
        evaluated_candidate_count=evaluated,
        satisfying_candidate_count=satisfying,
        violating_candidate_count=evaluated - satisfying,
        failed_candidate_count=len(entries) - evaluated,
        diagnostics=diagnostics,
    )


def _partition(
    entries: tuple[SolidCandidateContainmentEntry, ...],
    *,
    solid_ref: SourceRef | None = None,
    diagnostics: tuple[GeometryDiagnostic, ...] = (),
) -> SolidCandidateContainmentPartition:
    return partition_solid_candidate_containment(
        _batch(entries, solid_ref=solid_ref, diagnostics=diagnostics)
    )


def _group(partition: SolidCandidateContainmentPartition, epsilon: float):
    result = group_satisfying_candidate_positions(
        partition,
        position_epsilon=epsilon,
    )
    assert result.diagnostics == partition.diagnostics
    assert result.grouping is not None
    return result.grouping


def test_empty_satisfying_collection_produces_empty_successful_grouping() -> None:
    partition = _partition(())

    grouping = _group(partition, 0.0)

    assert grouping.groups == ()
    assert grouping.canonical_entries == ()
    assert grouping.satisfying_entry_count == 0
    assert grouping.unique_position_count == 0
    assert grouping.duplicate_entry_count == 0
    assert grouping.source_partition is partition


def test_exact_equal_points_group_with_zero_epsilon_and_different_points_do_not() -> None:
    first = _containment_entry(Point3D(1.0, 2.0, 3.0), 0)
    same = _containment_entry(Point3D(1.0, 2.0, 3.0), 1)
    different = _containment_entry(Point3D(1.0, 2.0, 3.000001), 2)

    equal_grouping = _group(_partition((first, same)), 0.0)
    different_grouping = _group(_partition((first, different)), 0.0)

    assert len(equal_grouping.groups) == 1
    assert equal_grouping.groups[0].member_entries == (first, same)
    assert len(different_grouping.groups) == 2


@pytest.mark.parametrize(
    ("point", "expected_group_count"),
    (
        (Point3D(0.8, 0.8, 0.0), 2),
        (Point3D(1.0, 0.0, 0.0), 1),
        (Point3D(1.000001, 0.0, 0.0), 2),
    ),
)
def test_inclusive_euclidean_position_epsilon(point: Point3D, expected_group_count: int) -> None:
    first = _containment_entry(Point3D(0.0, 0.0, 0.0), 0)
    second = _containment_entry(point, 1)

    grouping = _group(_partition((first, second)), 1.0)

    assert grouping.unique_position_count == expected_group_count


def test_first_matching_canonical_entry_is_never_replaced() -> None:
    first_point = Point3D(10.0, 0.0, 0.0)
    second_point = Point3D(10.5, 0.0, 0.0)
    first = _containment_entry(first_point, 10)
    second = _containment_entry(second_point, 2)

    grouping = _group(_partition((first, second)), 1.0)

    assert grouping.groups[0].canonical_entry is first
    assert grouping.groups[0].canonical_point is first_point
    assert grouping.canonical_entries == (first,)
    assert grouping.groups[0].canonical_point is not second_point


def test_non_transitive_grouping_compares_against_canonical_only() -> None:
    first = _containment_entry(Point3D(0.0, 0.0, 0.0), 0)
    middle = _containment_entry(Point3D(0.75, 0.0, 0.0), 1)
    last = _containment_entry(Point3D(1.5, 0.0, 0.0), 2)

    grouping = _group(_partition((first, middle, last)), 1.0)

    assert [group.member_entries for group in grouping.groups] == [
        (first, middle),
        (last,),
    ]
    assert grouping.canonical_entries == (first, last)


def test_group_and_member_order_and_identity_are_preserved() -> None:
    entries = (
        _containment_entry(Point3D(0.0, 0.0, 0.0), 8),
        _containment_entry(Point3D(0.5, 0.0, 0.0), 4),
        _containment_entry(Point3D(3.0, 0.0, 0.0), 7),
        _containment_entry(Point3D(3.25, 0.0, 0.0), 1),
    )

    grouping = _group(_partition(entries), 0.75)

    assert [group.group_index for group in grouping.groups] == [0, 1]
    assert grouping.groups[0].canonical_entry is entries[0]
    assert grouping.groups[0].member_entries == (entries[0], entries[1])
    assert grouping.groups[1].canonical_entry is entries[2]
    assert grouping.groups[1].member_entries == (entries[2], entries[3])
    assert grouping.canonical_entries == (entries[0], entries[2])
    assert all(group.canonical_entry is group.member_entries[0] for group in grouping.groups)
    assert all(entry in grouping.groups[0].member_entries + grouping.groups[1].member_entries for entry in entries)


def test_group_counts_and_duplicate_counts_are_exact() -> None:
    entries = (
        _containment_entry(Point3D(0.0, 0.0, 0.0), 0),
        _containment_entry(Point3D(0.25, 0.0, 0.0), 1),
        _containment_entry(Point3D(2.0, 0.0, 0.0), 2),
        _containment_entry(Point3D(2.25, 0.0, 0.0), 3),
        _containment_entry(Point3D(2.5, 0.0, 0.0), 4),
    )

    grouping = _group(_partition(entries), 0.5)

    assert grouping.satisfying_entry_count == 5
    assert grouping.unique_position_count == 2
    assert grouping.duplicate_entry_count == 3
    assert [group.member_count for group in grouping.groups] == [2, 3]
    assert [group.duplicate_entry_count for group in grouping.groups] == [1, 2]
    assert sum(group.member_count for group in grouping.groups) == grouping.satisfying_entry_count
    assert sum(group.duplicate_entry_count for group in grouping.groups) == grouping.duplicate_entry_count


def test_violating_and_failed_entries_do_not_participate_but_source_partition_remains() -> None:
    satisfying = _containment_entry(Point3D(0.0, 0.0, 0.0), 0)
    violating = _containment_entry(
        Point3D(0.1, 0.0, 0.0),
        1,
        outcome="violating",
    )
    failed = _containment_entry(
        Point3D(0.2, 0.0, 0.0),
        2,
        outcome="failed_classification",
    )
    partition = _partition((satisfying, violating, failed))

    grouping = _group(partition, 1.0)

    assert grouping.satisfying_entry_count == 1
    assert grouping.unique_position_count == 1
    assert grouping.groups[0].member_entries == (satisfying,)
    assert grouping.source_partition is partition
    assert partition.violating_entries == (violating,)
    assert partition.failed_entries == (failed,)


def test_duplicate_position_entries_keep_distinct_candidate_and_plane_provenance() -> None:
    first = _containment_entry(
        Point3D(4.0, 5.0, 6.0),
        3,
        side_ids=("same", "same", None, "same", None, "same"),
        side_occurrences=(3, 4, 7, 9, 10, 12),
        plane_indices=(0, 1, 2),
    )
    second = _containment_entry(
        Point3D(4.0, 5.0, 6.0),
        4,
        side_ids=("same", "same", None, "same", None, "same"),
        side_occurrences=(3, 4, 7, 9, 10, 12),
        plane_indices=(3, 4, 5),
    )
    partition = _partition((first, second))

    grouping = _group(partition, 0.0)
    members = grouping.groups[0].member_entries

    assert members == (first, second)
    assert members[0].classification_entry.candidate.plane_indices == (0, 1, 2)
    assert members[1].classification_entry.candidate.plane_indices == (3, 4, 5)
    assert [
        plane.source_ref.side_id
        for plane in members[1].classification_entry.candidate.planes
    ] == ["same", None, "same"]
    assert [
        relation.solid_plane.source_ref.occurrence
        for relation in members[1].classification_entry.result.classification_set.relations
    ] == [3, 4, 7, 9, 10, 12]


def test_partition_diagnostics_and_provenance_remain_available() -> None:
    solid_ref = _ref("solid", None, entity_id=None, solid_id=None, occurrence=8)
    entry = _containment_entry(
        Point3D(1.0, 1.0, 1.0),
        1,
        solid_ref=solid_ref,
        side_ids=(None, None, None, None, None, None),
    )
    diagnostic = GeometryDiagnostic(
        code="existing-partition-diagnostic",
        severity=ImportSeverity.WARNING,
        message="preserved",
        source_ref=solid_ref,
    )
    partition = _partition((entry,), solid_ref=solid_ref, diagnostics=(diagnostic,))

    result = group_satisfying_candidate_positions(partition, position_epsilon=0.0)

    assert result.diagnostics is partition.diagnostics
    assert result.grouping is not None
    assert result.grouping.solid_ref is solid_ref
    assert result.grouping.source_partition is partition
    assert result.grouping.groups[0].canonical_entry is entry
    assert result.grouping.groups[0].canonical_point is entry.classification_entry.candidate.point
    assert result.grouping.groups[0].member_entries[0].classification_entry.result.classification_set is not None
    assert result.grouping.groups[0].member_entries[0].classification_entry.result.classification_set.solid_ref.solid_id is None


@pytest.mark.parametrize("position_epsilon", (-1.0, math.nan, math.inf, -math.inf))
def test_invalid_epsilon_returns_one_diagnostic_before_coordinate_inspection(
    position_epsilon: float,
) -> None:
    class NoCoordinateAccess:
        @property
        def x(self) -> float:
            raise AssertionError("coordinates must not be inspected for invalid epsilon")

        @property
        def y(self) -> float:
            raise AssertionError("coordinates must not be inspected for invalid epsilon")

        @property
        def z(self) -> float:
            raise AssertionError("coordinates must not be inspected for invalid epsilon")

    entry = _containment_entry(NoCoordinateAccess(), 0)  # type: ignore[arg-type]
    existing = GeometryDiagnostic(
        code="existing",
        severity=ImportSeverity.INFO,
        message="existing",
        source_ref=None,
    )
    partition = _partition((entry,), diagnostics=(existing,))

    result = group_satisfying_candidate_positions(
        partition,
        position_epsilon=position_epsilon,
    )

    assert result.grouping is None
    assert result.diagnostics[0] is existing
    assert len(result.diagnostics) == 2
    assert result.diagnostics[1].code == VMF_GEOMETRY_CANDIDATE_POSITION_EPSILON_INVALID


def test_nonfinite_satisfying_positions_return_ordered_diagnostics_without_partial_groups() -> None:
    first = _containment_entry(Point3D(math.nan, 0.0, 0.0), 0)
    second = _containment_entry(Point3D(math.inf, 1.0, 0.0), 1)
    later_finite = _containment_entry(Point3D(10.0, 0.0, 0.0), 2)
    partition = _partition((first, second, later_finite))

    result = group_satisfying_candidate_positions(partition, position_epsilon=1.0)

    assert result.grouping is None
    assert [diagnostic.code for diagnostic in result.diagnostics] == [
        VMF_GEOMETRY_CANDIDATE_POSITION_NONFINITE,
        VMF_GEOMETRY_CANDIDATE_POSITION_NONFINITE,
    ]


def test_nonfinite_violating_and_failed_points_are_not_inspected() -> None:
    class NoCoordinateAccess:
        @property
        def x(self) -> float:
            raise AssertionError("non-satisfying coordinates must not be inspected")

        @property
        def y(self) -> float:
            raise AssertionError("non-satisfying coordinates must not be inspected")

        @property
        def z(self) -> float:
            raise AssertionError("non-satisfying coordinates must not be inspected")

    satisfying = _containment_entry(Point3D(0.0, 0.0, 0.0), 0)
    violating = _containment_entry(
        NoCoordinateAccess(),
        1,
        outcome="violating",
    )  # type: ignore[arg-type]
    failed = _containment_entry(
        NoCoordinateAccess(),
        2,
        outcome="failed_classification",
    )  # type: ignore[arg-type]
    partition = _partition((satisfying, violating, failed))

    grouping = _group(partition, 0.0)

    assert grouping.unique_position_count == 1
    assert partition.violating_entries == (violating,)
    assert partition.failed_entries == (failed,)


def test_repeated_calls_preserve_input_and_result_models_are_immutable() -> None:
    entry = _containment_entry(Point3D(0.0, 0.0, 0.0), 0)
    partition = _partition((entry,))
    before = partition

    first = group_satisfying_candidate_positions(partition, position_epsilon=0.0)
    second = group_satisfying_candidate_positions(partition, position_epsilon=0.0)

    assert first == second
    assert partition == before
    assert isinstance(first, SatisfyingCandidatePositionGroupingResult)
    assert first.grouping is not None
    assert isinstance(first.grouping, SatisfyingCandidatePositionGrouping)
    assert isinstance(first.grouping.groups[0], SatisfyingCandidatePositionGroup)
    with pytest.raises(FrozenInstanceError):
        first.grouping.unique_position_count = 5  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.grouping.groups[0].canonical_point = Point3D(9.0, 9.0, 9.0)  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.diagnostics = ()  # type: ignore[misc]


def test_grouping_calls_no_reconstruction_classification_or_prior_phase_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = _containment_entry(Point3D(0.0, 0.0, 0.0), 0)
    partition = _partition((entry,))

    def fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("position grouping must consume existing entries")

    for name in (
        "intersect_three_planes",
        "enumerate_solid_plane_intersections",
        "classify_point_against_plane",
        "classify_intersection_candidate_against_solid_planes",
        "classify_solid_intersection_candidates",
        "evaluate_candidate_positive_halfspace_containment",
        "evaluate_solid_candidate_halfspace_containment",
        "partition_solid_candidate_containment",
    ):
        monkeypatch.setattr(solid_geometry_module, name, fail_if_called)
    grouping = _group(partition, 0.0)
    assert grouping.unique_position_count == 1


def test_no_coordinate_averaging_snapping_or_final_vertex_model() -> None:
    first_point = Point3D(0.0, 0.0, 0.0)
    second_point = Point3D(0.75, 0.0, 0.0)
    first = _containment_entry(first_point, 0)
    second = _containment_entry(second_point, 1)

    grouping = _group(_partition((first, second)), 1.0)

    assert grouping.groups[0].canonical_point is first_point
    assert grouping.groups[0].canonical_point != Point3D(0.375, 0.0, 0.0)
    assert not hasattr(grouping, "final_vertices")
    assert not hasattr(grouping, "vertices")
    assert not hasattr(grouping, "brush")


def test_complete_core_cube_pipeline_produces_eight_unique_position_groups() -> None:
    plane_set = _writer_convention_plane_set()
    raw_candidates = enumerate_solid_plane_intersections(
        plane_set,
        determinant_epsilon=0.0,
    )
    classification_batch = classify_solid_intersection_candidates(
        raw_candidates,
        plane_set,
        epsilon=1e-9,
    )
    containment_batch = evaluate_solid_candidate_halfspace_containment(
        classification_batch
    )
    partition = partition_solid_candidate_containment(containment_batch)

    result = group_satisfying_candidate_positions(partition, position_epsilon=1e-9)

    assert len(raw_candidates.candidates) == 8
    assert result.grouping is not None
    assert result.grouping.satisfying_entry_count == 8
    assert result.grouping.unique_position_count == 8
    assert result.grouping.duplicate_entry_count == 0
    assert len(result.grouping.groups) == 8
    assert all(group.member_count == 1 for group in result.grouping.groups)
    assert result.grouping.source_partition.all_entries == partition.all_entries
    assert not hasattr(result.grouping, "final_vertices")
