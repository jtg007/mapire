"""Focused tests for PHA-C3H containment outcome partitioning."""

from dataclasses import FrozenInstanceError
from inspect import signature

import pytest

import core.imported_map.solid_geometry as solid_geometry_module
from core.imported_map import (
    CandidateHalfSpaceEvaluationResult,
    CandidatePlaneClassificationResult,
    CandidatePlaneClassificationSet,
    CandidatePlaneRelation,
    GeometryDiagnostic,
    ImportedSide,
    ImportedSolidPlane,
    ImportSeverity,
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
    VMF_GEOMETRY_CANDIDATE_CONTAINMENT_NO_RELATIONS,
    classify_solid_intersection_candidates,
    enumerate_solid_plane_intersections,
    evaluate_candidate_positive_halfspace_containment,
    evaluate_solid_candidate_halfspace_containment,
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
    """Build a [0, 128]^3 plane set with current V2 writer winding."""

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


def _classification_set(
    relations: tuple[PointPlaneRelation, ...],
    *,
    solid_ref: SourceRef | None = None,
    side_ids: tuple[str | None, ...] | None = None,
    side_occurrences: tuple[int, ...] | None = None,
) -> CandidatePlaneClassificationSet:
    plane_set = _writer_convention_plane_set(
        solid_ref=solid_ref,
        side_ids=side_ids,
        side_occurrences=side_occurrences,
    )
    candidate = SolidPlaneIntersectionCandidate(
        point=Point3D(64, 64, 64),
        plane_indices=(0, 1, 2),
        planes=tuple(plane_set.planes[:3]),
        solid_ref=plane_set.solid_ref,
    )
    relation_values = tuple(
        CandidatePlaneRelation(
            plane_index=index,
            solid_plane=plane_set.planes[index],
            relation=relation,
            signed_distance=float(index + 1),
        )
        for index, relation in enumerate(relations)
    )
    return CandidatePlaneClassificationSet(
        candidate=candidate,
        solid_ref=plane_set.solid_ref,
        relations=relation_values,
        negative_count=relations.count(PointPlaneRelation.NEGATIVE),
        on_plane_count=relations.count(PointPlaneRelation.ON_PLANE),
        positive_count=relations.count(PointPlaneRelation.POSITIVE),
    )


def _classification_entry(
    candidate_index: int,
    classification_set: CandidatePlaneClassificationSet,
) -> SolidCandidateClassificationEntry:
    return SolidCandidateClassificationEntry(
        candidate_index=candidate_index,
        candidate=classification_set.candidate,
        result=CandidatePlaneClassificationResult(
            classification_set=classification_set,
            diagnostics=(),
        ),
    )


def _failed_classification_entry(
    candidate_index: int,
    *,
    solid_ref: SourceRef,
    code: str,
) -> SolidCandidateClassificationEntry:
    classification_set = _classification_set(
        (PointPlaneRelation.POSITIVE,) * 6,
        solid_ref=solid_ref,
    )
    diagnostic = GeometryDiagnostic(
        code=code,
        severity=ImportSeverity.ERROR,
        message=code,
        source_ref=solid_ref,
    )
    return SolidCandidateClassificationEntry(
        candidate_index=candidate_index,
        candidate=classification_set.candidate,
        result=CandidatePlaneClassificationResult(
            classification_set=None,
            diagnostics=(diagnostic,),
        ),
    )


def _containment_entry(
    candidate_index: int,
    classification_set: CandidatePlaneClassificationSet,
    evaluation_result: CandidateHalfSpaceEvaluationResult | None = None,
) -> SolidCandidateContainmentEntry:
    classification_entry = _classification_entry(candidate_index, classification_set)
    if evaluation_result is None:
        evaluation_result = evaluate_candidate_positive_halfspace_containment(
            classification_set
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
    violating = evaluated - satisfying
    return SolidCandidateContainmentBatchResult(
        solid_ref=resolved_solid_ref,
        entries=entries,
        candidate_count=len(entries),
        evaluated_candidate_count=evaluated,
        satisfying_candidate_count=satisfying,
        violating_candidate_count=violating,
        failed_candidate_count=len(entries) - evaluated,
        diagnostics=diagnostics,
    )


def test_empty_batch_produces_empty_partition_and_preserves_diagnostics() -> None:
    diagnostic = GeometryDiagnostic(
        code="existing-batch-diagnostic",
        severity=ImportSeverity.WARNING,
        message="preserved",
        source_ref=None,
    )
    batch = _batch((), diagnostics=(diagnostic,))

    result = partition_solid_candidate_containment(batch)

    assert result.solid_ref is batch.solid_ref
    assert result.all_entries == ()
    assert result.satisfying_entries == ()
    assert result.violating_entries == ()
    assert result.failed_entries == ()
    assert result.candidate_count == 0
    assert result.satisfying_candidate_count == 0
    assert result.violating_candidate_count == 0
    assert result.failed_candidate_count == 0
    assert result.diagnostics is batch.diagnostics


def test_one_satisfying_entry_is_only_in_satisfying_entries() -> None:
    entry = _containment_entry(4, _classification_set((PointPlaneRelation.POSITIVE,) * 6))

    result = partition_solid_candidate_containment(_batch((entry,)))

    assert result.all_entries == (entry,)
    assert result.satisfying_entries == (entry,)
    assert result.violating_entries == ()
    assert result.failed_entries == ()
    assert result.satisfying_candidate_count == 1


def test_one_violating_entry_is_only_in_violating_entries() -> None:
    entry = _containment_entry(
        5,
        _classification_set(
            (PointPlaneRelation.NEGATIVE,) + (PointPlaneRelation.POSITIVE,) * 5
        ),
    )

    result = partition_solid_candidate_containment(_batch((entry,)))

    assert result.satisfying_entries == ()
    assert result.violating_entries == (entry,)
    assert result.failed_entries == ()
    assert result.violating_candidate_count == 1
    assert result.failed_candidate_count == 0


def test_one_failed_entry_is_only_in_failed_entries() -> None:
    solid_ref = _ref("solid", "solid-1")
    entry = _failed_classification_entry(
        6,
        solid_ref=solid_ref,
        code="classification-failure",
    )
    containment_entry = SolidCandidateContainmentEntry(
        candidate_index=entry.candidate_index,
        classification_entry=entry,
        evaluation_result=None,
    )

    result = partition_solid_candidate_containment(
        _batch((containment_entry,), solid_ref=solid_ref)
    )

    assert result.satisfying_entries == ()
    assert result.violating_entries == ()
    assert result.failed_entries == (containment_entry,)
    assert result.failed_candidate_count == 1


def test_mixed_outcomes_preserve_all_entries_and_relative_order() -> None:
    satisfying_first = _containment_entry(
        10,
        _classification_set((PointPlaneRelation.POSITIVE,) * 6),
    )
    failed = _failed_classification_entry(
        11,
        solid_ref=satisfying_first.classification_entry.candidate.solid_ref,
        code="classification-failure",
    )
    failed_entry = SolidCandidateContainmentEntry(
        candidate_index=failed.candidate_index,
        classification_entry=failed,
        evaluation_result=None,
    )
    violating = _containment_entry(
        12,
        _classification_set(
            (
                PointPlaneRelation.POSITIVE,
                PointPlaneRelation.NEGATIVE,
                PointPlaneRelation.POSITIVE,
                PointPlaneRelation.ON_PLANE,
                PointPlaneRelation.POSITIVE,
                PointPlaneRelation.ON_PLANE,
            )
        ),
    )
    satisfying_last = _containment_entry(
        13,
        _classification_set((PointPlaneRelation.ON_PLANE,) * 6),
    )
    entries = (satisfying_first, failed_entry, violating, satisfying_last)

    result = partition_solid_candidate_containment(_batch(entries))

    assert result.all_entries is entries
    assert result.all_entries == entries
    assert result.satisfying_entries == (satisfying_first, satisfying_last)
    assert result.violating_entries == (violating,)
    assert result.failed_entries == (failed_entry,)
    assert [entry.candidate_index for entry in result.all_entries] == [10, 11, 12, 13]
    assert [entry.candidate_index for entry in result.satisfying_entries] == [10, 13]
    assert [entry.candidate_index for entry in result.violating_entries] == [12]
    assert [entry.candidate_index for entry in result.failed_entries] == [11]


def test_partition_counts_are_exact_and_violating_is_not_failed() -> None:
    entries = (
        _containment_entry(0, _classification_set((PointPlaneRelation.POSITIVE,) * 6)),
        _containment_entry(
            1,
            _classification_set((PointPlaneRelation.NEGATIVE,) * 6),
        ),
        _containment_entry(2, _classification_set(())),
    )
    result = partition_solid_candidate_containment(_batch(entries))

    assert result.candidate_count == len(result.all_entries) == 3
    assert result.satisfying_candidate_count == len(result.satisfying_entries) == 1
    assert result.violating_candidate_count == len(result.violating_entries) == 1
    assert result.failed_candidate_count == len(result.failed_entries) == 1
    assert result.satisfying_candidate_count + result.violating_candidate_count + result.failed_candidate_count == result.candidate_count
    assert result.violating_entries[0] is entries[1]
    assert result.failed_entries[0].evaluation_result is not None
    assert result.failed_entries[0].evaluation_result.evaluation is None


def test_containment_failure_is_partitioned_as_failed_without_new_verdict() -> None:
    classification_set = _classification_set(())
    entry = _containment_entry(0, classification_set)
    assert entry.evaluation_result is not None
    result = partition_solid_candidate_containment(
        _batch((entry,), diagnostics=entry.evaluation_result.diagnostics)
    )

    assert result.failed_entries == (entry,)
    assert result.failed_entries[0].evaluation_result is entry.evaluation_result
    assert result.failed_entries[0].evaluation_result is not None
    assert result.failed_entries[0].evaluation_result.evaluation is None
    assert result.diagnostics == entry.evaluation_result.diagnostics
    assert all(
        diagnostic.code == VMF_GEOMETRY_CANDIDATE_CONTAINMENT_NO_RELATIONS
        for diagnostic in result.diagnostics
    )


def test_diagnostics_are_preserved_unchanged_and_not_nested_again() -> None:
    first = GeometryDiagnostic(
        code="first",
        severity=ImportSeverity.ERROR,
        message="first",
        source_ref=None,
    )
    second = GeometryDiagnostic(
        code="second",
        severity=ImportSeverity.WARNING,
        message="second",
        source_ref=None,
    )
    entries = (
        _containment_entry(0, _classification_set((PointPlaneRelation.POSITIVE,) * 6)),
        _containment_entry(1, _classification_set((PointPlaneRelation.NEGATIVE,) * 6)),
    )
    batch = _batch(entries, diagnostics=(first, second))

    result = partition_solid_candidate_containment(batch)

    assert result.diagnostics is batch.diagnostics
    assert result.diagnostics == (first, second)
    assert result.diagnostics.count(first) == 1
    assert result.diagnostics.count(second) == 1


def test_duplicate_candidates_remain_separate_and_no_coordinate_comparison_occurs() -> None:
    class NoCoordinateComparison:
        def __eq__(self, other: object) -> bool:
            raise AssertionError("candidate coordinates must not be compared")

    classification_set = _classification_set((PointPlaneRelation.POSITIVE,) * 6)
    candidate = SolidPlaneIntersectionCandidate(
        point=NoCoordinateComparison(),  # type: ignore[arg-type]
        plane_indices=classification_set.candidate.plane_indices,
        planes=classification_set.candidate.planes,
        solid_ref=classification_set.candidate.solid_ref,
    )
    classification_set = CandidatePlaneClassificationSet(
        candidate=candidate,
        solid_ref=classification_set.solid_ref,
        relations=classification_set.relations,
        negative_count=0,
        on_plane_count=0,
        positive_count=6,
    )
    first = _containment_entry(8, classification_set)
    second = _containment_entry(9, classification_set)

    result = partition_solid_candidate_containment(_batch((first, second)))

    assert result.candidate_count == 2
    assert result.all_entries == (first, second)
    assert result.satisfying_entries == (first, second)
    assert result.all_entries[0].classification_entry.candidate is candidate
    assert result.all_entries[1].classification_entry.candidate is candidate


def test_provenance_missing_ids_and_duplicate_occurrences_remain_accessible() -> None:
    solid_ref = _ref(
        "solid",
        None,
        entity_id=None,
        solid_id=None,
        occurrence=8,
    )
    classification_set = _classification_set(
        (
            PointPlaneRelation.NEGATIVE,
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.ON_PLANE,
            PointPlaneRelation.NEGATIVE,
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.ON_PLANE,
        ),
        solid_ref=solid_ref,
        side_ids=("same", "same", None, "same", None, "same"),
        side_occurrences=(3, 4, 7, 9, 10, 12),
    )
    entry = _containment_entry(20, classification_set)
    result = partition_solid_candidate_containment(_batch((entry,), solid_ref=solid_ref))

    assert result.solid_ref is solid_ref
    assert result.violating_entries[0].classification_entry.candidate is classification_set.candidate
    evaluation = result.violating_entries[0].evaluation_result
    assert evaluation is not None
    assert evaluation.evaluation is not None
    assert evaluation.evaluation.solid_ref.object_id is None
    assert evaluation.evaluation.solid_ref.entity_id is None
    assert evaluation.evaluation.solid_ref.solid_id is None
    assert [
        violation.relation.solid_plane.source_ref.side_id
        for violation in evaluation.evaluation.violating_relations
    ] == ["same", "same"]
    assert [
        violation.relation.solid_plane.source_ref.occurrence
        for violation in evaluation.evaluation.violating_relations
    ] == [3, 9]


def test_repeated_partitioning_preserves_input_and_returns_equal_results() -> None:
    entry = _containment_entry(0, _classification_set((PointPlaneRelation.POSITIVE,) * 6))
    batch = _batch((entry,))

    first = partition_solid_candidate_containment(batch)
    second = partition_solid_candidate_containment(batch)

    assert first == second
    assert batch.entries == (entry,)
    assert batch.entries[0] is entry


def test_partition_model_is_immutable() -> None:
    entry = _containment_entry(0, _classification_set((PointPlaneRelation.POSITIVE,) * 6))
    result = partition_solid_candidate_containment(_batch((entry,)))

    assert isinstance(result, SolidCandidateContainmentPartition)
    with pytest.raises(FrozenInstanceError):
        result.all_entries = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        result.satisfying_entries = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        result.diagnostics = ()  # type: ignore[misc]


def test_partition_calls_no_geometry_function_and_has_no_epsilon_parameter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = _containment_entry(0, _classification_set((PointPlaneRelation.POSITIVE,) * 6))

    def fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("partitioning must consume the existing batch only")

    for name in (
        "intersect_three_planes",
        "enumerate_solid_plane_intersections",
        "classify_point_against_plane",
        "classify_intersection_candidate_against_solid_planes",
        "classify_solid_intersection_candidates",
        "evaluate_candidate_positive_halfspace_containment",
        "evaluate_solid_candidate_halfspace_containment",
    ):
        monkeypatch.setattr(solid_geometry_module, name, fail_if_called)

    result = partition_solid_candidate_containment(_batch((entry,)))

    assert result.satisfying_candidate_count == 1
    assert tuple(signature(partition_solid_candidate_containment).parameters) == (
        "batch_result",
    )
    assert not hasattr(result, "final_vertices")
    assert not hasattr(result, "valid_vertices")
    assert not hasattr(result, "brush")


def test_complete_core_cube_pipeline_partitions_all_eight_satisfying_candidates() -> None:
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

    result = partition_solid_candidate_containment(containment_batch)

    assert len(raw_candidates.candidates) == 8
    assert result.candidate_count == 8
    assert result.satisfying_candidate_count == 8
    assert result.violating_candidate_count == 0
    assert result.failed_candidate_count == 0
    assert len(result.all_entries) == 8
    assert result.satisfying_entries == result.all_entries
    assert result.violating_entries == ()
    assert result.failed_entries == ()
    assert not hasattr(result, "final_vertices")
