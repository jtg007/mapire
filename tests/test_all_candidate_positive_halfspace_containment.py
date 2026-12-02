"""Focused tests for PHA-C3G all-candidate containment evaluation."""

from dataclasses import FrozenInstanceError, replace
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
    SolidPlaneIntersectionCandidate,
    SolidPlaneSet,
    SourceRef,
    VMF_GEOMETRY_CANDIDATE_CONTAINMENT_NO_RELATIONS,
    classify_solid_intersection_candidates,
    enumerate_solid_plane_intersections,
    evaluate_solid_candidate_halfspace_containment,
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
        side = ImportedSide(side_id=side_id, properties=(), source_ref=side_ref)
        planes.append(
            ImportedSolidPlane(
                side=side,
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
    point: Point3D = Point3D(64, 64, 64),
) -> CandidatePlaneClassificationSet:
    plane_set = _writer_convention_plane_set(
        solid_ref=solid_ref,
        side_ids=side_ids,
        side_occurrences=side_occurrences,
    )
    candidate = SolidPlaneIntersectionCandidate(
        point=point,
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


def _entry(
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


def _failed_entry(
    candidate_index: int,
    *,
    solid_ref: SourceRef,
    code: str,
) -> SolidCandidateClassificationEntry:
    classification_set = _classification_set((PointPlaneRelation.POSITIVE,) * 6, solid_ref=solid_ref)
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


def _batch(
    entries: tuple[SolidCandidateClassificationEntry, ...],
    *,
    solid_ref: SourceRef | None = None,
    diagnostics: tuple[GeometryDiagnostic, ...] = (),
) -> SolidCandidateClassificationBatchResult:
    resolved_solid_ref = solid_ref or (
        entries[0].candidate.solid_ref if entries else _ref("solid", "solid-1")
    )
    successful = sum(entry.result.classification_set is not None for entry in entries)
    failed = len(entries) - successful
    return SolidCandidateClassificationBatchResult(
        solid_ref=resolved_solid_ref,
        entries=entries,
        candidate_count=len(entries),
        successful_classification_count=successful,
        failed_classification_count=failed,
        diagnostics=diagnostics,
    )


def test_empty_classification_batch_returns_empty_containment_batch() -> None:
    batch = _batch(())

    result = evaluate_solid_candidate_halfspace_containment(batch)

    assert result == SolidCandidateContainmentBatchResult(
        solid_ref=batch.solid_ref,
        entries=(),
        candidate_count=0,
        evaluated_candidate_count=0,
        satisfying_candidate_count=0,
        violating_candidate_count=0,
        failed_candidate_count=0,
        diagnostics=(),
    )


def test_one_satisfying_candidate_produces_one_satisfying_entry() -> None:
    classification_set = _classification_set((PointPlaneRelation.POSITIVE,) * 6)
    entry = _entry(7, classification_set)

    result = evaluate_solid_candidate_halfspace_containment(_batch((entry,)))

    assert len(result.entries) == 1
    assert result.entries[0].candidate_index == 7
    assert result.entries[0].classification_entry is entry
    assert result.entries[0].classification_entry.candidate is classification_set.candidate
    assert result.entries[0].evaluation_result is not None
    assert result.entries[0].evaluation_result.evaluation is not None
    assert result.entries[0].evaluation_result.evaluation.satisfies_all_half_spaces is True
    assert result.satisfying_candidate_count == 1
    assert result.violating_candidate_count == 0
    assert result.failed_candidate_count == 0


def test_one_violating_candidate_is_successfully_evaluated_and_retained() -> None:
    classification_set = _classification_set(
        (
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.NEGATIVE,
            PointPlaneRelation.ON_PLANE,
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.ON_PLANE,
        )
    )
    entry = _entry(3, classification_set)

    result = evaluate_solid_candidate_halfspace_containment(_batch((entry,)))

    assert result.entries[0].evaluation_result is not None
    assert result.entries[0].evaluation_result.evaluation is not None
    assert result.entries[0].evaluation_result.evaluation.satisfies_all_half_spaces is False
    assert result.evaluated_candidate_count == 1
    assert result.satisfying_candidate_count == 0
    assert result.violating_candidate_count == 1
    assert result.failed_candidate_count == 0


def test_multiple_candidates_preserve_order_indices_entries_and_candidates() -> None:
    first = _entry(11, _classification_set((PointPlaneRelation.POSITIVE,) * 6))
    second = _entry(
        4,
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
    third = _entry(19, _classification_set((PointPlaneRelation.ON_PLANE,) * 6))
    batch = _batch((first, second, third))

    result = evaluate_solid_candidate_halfspace_containment(batch)

    assert [entry.candidate_index for entry in result.entries] == [11, 4, 19]
    assert [entry.classification_entry for entry in result.entries] == [first, second, third]
    assert [entry.classification_entry.candidate for entry in result.entries] == [
        first.candidate,
        second.candidate,
        third.candidate,
    ]
    assert len(result.entries) == result.candidate_count == 3


def test_counts_separate_satisfying_violating_and_failed_candidates() -> None:
    solid_ref = _ref("solid", "solid-1")
    satisfying = _entry(0, _classification_set((PointPlaneRelation.POSITIVE,) * 6, solid_ref=solid_ref))
    violating = _entry(
        1,
        _classification_set(
            (PointPlaneRelation.NEGATIVE,) + (PointPlaneRelation.POSITIVE,) * 5,
            solid_ref=solid_ref,
        ),
    )
    evaluation_failure_set = _classification_set((), solid_ref=solid_ref)
    evaluation_failure = _entry(2, evaluation_failure_set)
    classification_failure = _failed_entry(
        3,
        solid_ref=solid_ref,
        code="classification-failure",
    )

    result = evaluate_solid_candidate_halfspace_containment(
        _batch((satisfying, violating, evaluation_failure, classification_failure), solid_ref=solid_ref)
    )

    assert result.candidate_count == 4
    assert result.evaluated_candidate_count == 2
    assert result.satisfying_candidate_count == 1
    assert result.violating_candidate_count == 1
    assert result.failed_candidate_count == 2
    assert result.evaluated_candidate_count == (
        result.satisfying_candidate_count + result.violating_candidate_count
    )
    assert result.candidate_count == result.evaluated_candidate_count + result.failed_candidate_count
    assert result.satisfying_candidate_count + result.violating_candidate_count + result.failed_candidate_count == result.candidate_count
    assert result.entries[1].evaluation_result is not None
    assert result.entries[1].evaluation_result.evaluation is not None
    assert result.entries[1].evaluation_result.evaluation.satisfies_all_half_spaces is False
    assert result.entries[1].evaluation_result.evaluation.violating_relation_count == 1
    assert result.entries[2].evaluation_result is not None
    assert result.entries[2].evaluation_result.evaluation is None
    assert result.entries[3].evaluation_result is None


def test_failed_classification_is_preserved_not_evaluated_and_does_not_stop_later_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    solid_ref = _ref("solid", "solid-1")
    failed = _failed_entry(5, solid_ref=solid_ref, code="classification-failure")
    later = _entry(6, _classification_set((PointPlaneRelation.POSITIVE,) * 6, solid_ref=solid_ref))
    seen: list[CandidatePlaneClassificationSet] = []
    real_evaluator = solid_geometry_module.evaluate_candidate_positive_halfspace_containment

    def spy(classification_set: CandidatePlaneClassificationSet) -> CandidateHalfSpaceEvaluationResult:
        seen.append(classification_set)
        return real_evaluator(classification_set)

    monkeypatch.setattr(
        solid_geometry_module,
        "evaluate_candidate_positive_halfspace_containment",
        spy,
    )
    result = evaluate_solid_candidate_halfspace_containment(_batch((failed, later), solid_ref=solid_ref))

    assert seen == [later.result.classification_set]
    assert result.entries[0].evaluation_result is None
    assert result.entries[1].evaluation_result is not None
    assert result.failed_candidate_count == 1
    assert result.satisfying_candidate_count == 1


def test_failed_classification_diagnostics_are_aggregated_without_duplication() -> None:
    solid_ref = _ref("solid", "solid-1")
    failed = _failed_entry(0, solid_ref=solid_ref, code="classification-failure")
    batch_diagnostic = GeometryDiagnostic(
        code="batch-level-diagnostic",
        severity=ImportSeverity.WARNING,
        message="batch-level-diagnostic",
        source_ref=solid_ref,
    )

    result = evaluate_solid_candidate_halfspace_containment(
        _batch(
            (failed,),
            solid_ref=solid_ref,
            diagnostics=(batch_diagnostic, failed.result.diagnostics[0]),
        )
    )

    assert [diagnostic.code for diagnostic in result.diagnostics] == [
        "batch-level-diagnostic",
        "classification-failure",
    ]
    assert result.entries[0].classification_entry.result.diagnostics == (
        result.diagnostics[1],
    )


def test_containment_failure_is_retained_counted_and_aggregated(monkeypatch: pytest.MonkeyPatch) -> None:
    classification_set = _classification_set((PointPlaneRelation.POSITIVE,) * 6)
    entry = _entry(0, classification_set)
    diagnostic = GeometryDiagnostic(
        code="containment-failure",
        severity=ImportSeverity.ERROR,
        message="containment-failure",
        source_ref=classification_set.solid_ref,
    )
    failed_result = CandidateHalfSpaceEvaluationResult(
        evaluation=None,
        diagnostics=(diagnostic,),
    )

    def fail_evaluation(_classification_set: CandidatePlaneClassificationSet) -> CandidateHalfSpaceEvaluationResult:
        return failed_result

    monkeypatch.setattr(
        solid_geometry_module,
        "evaluate_candidate_positive_halfspace_containment",
        fail_evaluation,
    )
    result = evaluate_solid_candidate_halfspace_containment(_batch((entry,)))

    assert result.entries[0].evaluation_result is failed_result
    assert result.entries[0].evaluation_result.evaluation is None
    assert result.failed_candidate_count == 1
    assert result.evaluated_candidate_count == 0
    assert result.diagnostics == (diagnostic,)


def test_diagnostics_follow_candidate_order_and_containment_order() -> None:
    solid_ref = _ref("solid", "solid-1")
    first = _failed_entry(10, solid_ref=solid_ref, code="first-classification")
    second_set = _classification_set((), solid_ref=solid_ref)
    second = _entry(11, second_set)
    third = _failed_entry(12, solid_ref=solid_ref, code="third-classification")
    batch_diagnostic = GeometryDiagnostic(
        code="unassociated-batch-diagnostic",
        severity=ImportSeverity.INFO,
        message="unassociated-batch-diagnostic",
        source_ref=solid_ref,
    )

    result = evaluate_solid_candidate_halfspace_containment(
        _batch(
            (first, second, third),
            solid_ref=solid_ref,
            diagnostics=(
                batch_diagnostic,
                first.result.diagnostics[0],
                third.result.diagnostics[0],
            ),
        )
    )

    assert [diagnostic.code for diagnostic in result.diagnostics] == [
        "unassociated-batch-diagnostic",
        "first-classification",
        VMF_GEOMETRY_CANDIDATE_CONTAINMENT_NO_RELATIONS,
        "third-classification",
    ]


def test_duplicate_candidate_coordinates_are_retained_without_filtering_or_deduplication() -> None:
    classification_set = _classification_set((PointPlaneRelation.POSITIVE,) * 6)
    first = _entry(20, classification_set)
    second = _entry(21, classification_set)

    result = evaluate_solid_candidate_halfspace_containment(_batch((first, second)))

    assert result.candidate_count == 2
    assert len(result.entries) == 2
    assert result.entries[0].classification_entry is first
    assert result.entries[1].classification_entry is second
    assert result.entries[0].classification_entry.candidate is result.entries[1].classification_entry.candidate
    assert result.satisfying_candidate_count == 2
    assert not hasattr(result, "accepted_candidates")
    assert not hasattr(result, "rejected_candidates")
    assert not hasattr(result, "final_vertices")
    assert not hasattr(result, "valid_vertices")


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
    entry = _entry(33, classification_set)
    batch = _batch((entry,), solid_ref=solid_ref)

    result = evaluate_solid_candidate_halfspace_containment(batch)
    output_entry = result.entries[0]
    evaluation = output_entry.evaluation_result
    assert evaluation is not None
    assert evaluation.evaluation is not None

    assert result.solid_ref is batch.solid_ref
    assert evaluation.evaluation.candidate is classification_set.candidate
    assert evaluation.evaluation.solid_ref is classification_set.solid_ref
    assert evaluation.evaluation.solid_ref.object_id is None
    assert evaluation.evaluation.solid_ref.entity_id is None
    assert evaluation.evaluation.solid_ref.solid_id is None
    assert [item.plane_index for item in evaluation.evaluation.violating_relations] == [0, 3]
    assert [
        item.relation.solid_plane.source_ref.side_id
        for item in evaluation.evaluation.violating_relations
    ] == ["same", "same"]
    assert [
        item.relation.solid_plane.source_ref.occurrence
        for item in evaluation.evaluation.violating_relations
    ] == [3, 9]
    assert [plane.source_ref.side_id for plane in classification_set.candidate.planes] == [
        "same",
        "same",
        None,
    ]


def test_repeated_calls_preserve_input_and_new_models_are_immutable() -> None:
    entry = _entry(0, _classification_set((PointPlaneRelation.NEGATIVE,) + (PointPlaneRelation.POSITIVE,) * 5))
    batch = _batch((entry,))

    first = evaluate_solid_candidate_halfspace_containment(batch)
    second = evaluate_solid_candidate_halfspace_containment(batch)

    assert first == second
    assert batch == _batch((entry,))
    assert isinstance(first, SolidCandidateContainmentBatchResult)
    assert isinstance(first.entries[0], SolidCandidateContainmentEntry)
    with pytest.raises(FrozenInstanceError):
        first.entries = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.entries[0].evaluation_result = None  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.entries[0].classification_entry = entry  # type: ignore[misc]


def test_batch_has_no_epsilon_and_only_delegates_to_existing_single_evaluator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    classification_set = _classification_set((PointPlaneRelation.POSITIVE,) * 6)
    entry = _entry(0, classification_set)
    seen: list[CandidatePlaneClassificationSet] = []
    real_evaluator = solid_geometry_module.evaluate_candidate_positive_halfspace_containment

    def spy(candidate_set: CandidatePlaneClassificationSet) -> CandidateHalfSpaceEvaluationResult:
        seen.append(candidate_set)
        return real_evaluator(candidate_set)

    monkeypatch.setattr(
        solid_geometry_module,
        "evaluate_candidate_positive_halfspace_containment",
        spy,
    )
    result = evaluate_solid_candidate_halfspace_containment(_batch((entry,)))

    assert seen == [classification_set]
    assert tuple(signature(evaluate_solid_candidate_halfspace_containment).parameters) == (
        "classification_batch",
    )
    assert not hasattr(result, "vertices")
    assert not hasattr(result, "convex")
    assert not hasattr(result, "closed")
    assert not hasattr(result, "collision")


def test_batch_does_not_reclassify_points_or_recompute_distances(monkeypatch: pytest.MonkeyPatch) -> None:
    classification_set = _classification_set((PointPlaneRelation.POSITIVE,) * 6)
    entry = _entry(0, classification_set)

    def fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("batch containment must consume existing classification")

    monkeypatch.setattr(solid_geometry_module, "classify_point_against_plane", fail_if_called)
    monkeypatch.setattr(
        solid_geometry_module,
        "classify_intersection_candidate_against_solid_planes",
        fail_if_called,
    )
    result = evaluate_solid_candidate_halfspace_containment(_batch((entry,)))

    assert result.satisfying_candidate_count == 1


def test_full_writer_convention_cube_pipeline_evaluates_all_eight_raw_candidates() -> None:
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

    result = evaluate_solid_candidate_halfspace_containment(classification_batch)

    assert len(raw_candidates.candidates) == 8
    assert classification_batch.candidate_count == 8
    assert result.candidate_count == 8
    assert len(result.entries) == 8
    assert result.evaluated_candidate_count == 8
    assert result.satisfying_candidate_count == 8
    assert result.violating_candidate_count == 0
    assert result.failed_candidate_count == 0
    assert [entry.candidate_index for entry in result.entries] == list(range(8))
    assert [entry.classification_entry.candidate for entry in result.entries] == list(
        raw_candidates.candidates
    )
    assert all(
        entry.evaluation_result is not None
        and entry.evaluation_result.evaluation is not None
        and entry.evaluation_result.evaluation.satisfies_all_half_spaces
        for entry in result.entries
    )
