"""PHA-C3E tests for ordered classification of all raw candidates."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError, replace

import pytest

from core.imported_map import solid_geometry as solid_geometry_module
from core.imported_map import (
    CandidatePlaneClassificationResult,
    GeometryDiagnostic,
    ImportedSide,
    ImportedSolidPlane,
    ImportSeverity,
    Plane3D,
    Point3D,
    SolidCandidateClassificationBatchResult,
    SolidIntersectionCandidateResult,
    SolidPlaneIntersectionCandidate,
    SolidPlaneSet,
    SourceRef,
    Vector3D,
    VMF_GEOMETRY_CANDIDATE_CLASSIFICATION_NO_PLANES,
    VMF_GEOMETRY_CANDIDATE_SOLID_MISMATCH,
    VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID,
    VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE,
    classify_intersection_candidate_against_solid_planes,
    classify_solid_intersection_candidates,
    enumerate_solid_plane_intersections,
    plane_from_points,
)


def _ref(
    *,
    section_name: str,
    object_id: str | None,
    side_id: str | None = None,
    solid_id: str | None = "solid-1",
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
        column_end=20,
    )


def _plane_set(
    planes: tuple[Plane3D, ...],
    *,
    side_ids: tuple[str | None, ...] | None = None,
    side_occurrences: tuple[int, ...] | None = None,
    solid_id: str | None = "solid-1",
) -> SolidPlaneSet:
    side_ids = side_ids or tuple(f"side-{index}" for index in range(len(planes)))
    side_occurrences = side_occurrences or tuple(0 for _ in planes)
    solid_ref = _ref(
        section_name="solid",
        object_id=solid_id,
        solid_id=solid_id,
        occurrence=7,
        line=2,
    )
    entries = []
    for index, plane in enumerate(planes):
        side_id = side_ids[index]
        side_ref = _ref(
            section_name="side",
            object_id=side_id,
            side_id=side_id,
            solid_id=solid_id,
            occurrence=side_occurrences[index],
            line=10 + index,
        )
        entries.append(
            ImportedSolidPlane(
                side=ImportedSide(
                    side_id=side_id,
                    properties=(),
                    source_ref=side_ref,
                ),
                plane=plane,
                source_ref=side_ref,
            )
        )
    return SolidPlaneSet(solid_ref=solid_ref, planes=tuple(entries))


def _plane_x(distance: float) -> Plane3D:
    return plane_from_points(
        Point3D(distance, -1.0, -1.0),
        Point3D(distance, 1.0, -1.0),
        Point3D(distance, -1.0, 1.0),
    )


def _plane_y(distance: float) -> Plane3D:
    return plane_from_points(
        Point3D(-1.0, distance, -1.0),
        Point3D(-1.0, distance, 1.0),
        Point3D(1.0, distance, -1.0),
    )


def _plane_z(distance: float) -> Plane3D:
    return plane_from_points(
        Point3D(-1.0, -1.0, distance),
        Point3D(1.0, -1.0, distance),
        Point3D(-1.0, 1.0, distance),
    )


def _cube_planes() -> tuple[Plane3D, ...]:
    return (
        _plane_x(-1.0),
        _plane_x(1.0),
        _plane_y(-1.0),
        _plane_y(1.0),
        _plane_z(-1.0),
        _plane_z(1.0),
    )


def _raw_nonfinite_plane() -> Plane3D:
    return Plane3D(
        point_a=Point3D(0.0, 0.0, 0.0),
        point_b=Point3D(0.0, 1.0, 0.0),
        point_c=Point3D(0.0, 0.0, 1.0),
        normal=Vector3D(math.nan, 0.0, 0.0),
        distance=0.0,
    )


def _candidate(plane_set: SolidPlaneSet, index: int = 0) -> SolidPlaneIntersectionCandidate:
    enumeration = enumerate_solid_plane_intersections(
        plane_set,
        determinant_epsilon=0.0,
    )
    assert len(enumeration.candidates) > index
    return enumeration.candidates[index]


def _candidate_result(
    candidates: tuple[SolidPlaneIntersectionCandidate, ...],
    *,
    diagnostics: tuple[GeometryDiagnostic, ...] = (),
) -> SolidIntersectionCandidateResult:
    return SolidIntersectionCandidateResult(
        candidates=candidates,
        examined_triplet_count=len(candidates),
        skipped_non_unique_triplet_count=0,
        failed_triplet_count=0,
        diagnostics=diagnostics,
    )


def _codes(result) -> tuple[str, ...]:
    return tuple(diagnostic.code for diagnostic in result.diagnostics)


def test_empty_candidate_collection_returns_empty_successful_report() -> None:
    plane_set = _plane_set(_cube_planes())
    candidate_result = _candidate_result(())

    result = classify_solid_intersection_candidates(
        candidate_result,
        plane_set,
        epsilon=0.0,
    )

    assert result == SolidCandidateClassificationBatchResult(
        solid_ref=plane_set.solid_ref,
        entries=(),
        candidate_count=0,
        successful_classification_count=0,
        failed_classification_count=0,
        diagnostics=(),
    )


def test_empty_candidate_collection_does_not_need_epsilon_validation() -> None:
    plane_set = _plane_set(_cube_planes())

    result = classify_solid_intersection_candidates(
        _candidate_result(()),
        plane_set,
        epsilon=math.nan,
    )

    assert result.entries == ()
    assert result.candidate_count == 0
    assert result.successful_classification_count == 0
    assert result.failed_classification_count == 0
    assert result.diagnostics == ()


def test_one_candidate_produces_one_entry_with_one_single_candidate_result() -> None:
    plane_set = _plane_set((_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)))
    candidate = _candidate(plane_set)

    result = classify_solid_intersection_candidates(
        _candidate_result((candidate,)),
        plane_set,
        epsilon=0.0,
    )

    assert result.candidate_count == 1
    assert len(result.entries) == 1
    assert result.entries[0].candidate_index == 0
    assert result.entries[0].candidate is candidate
    assert isinstance(result.entries[0].result, CandidatePlaneClassificationResult)
    assert result.entries[0].result.classification_set is not None
    assert result.successful_classification_count == 1
    assert result.failed_classification_count == 0


def test_multiple_candidates_preserve_input_order_and_indices() -> None:
    plane_set = _plane_set(_cube_planes())
    enumeration = enumerate_solid_plane_intersections(
        plane_set,
        determinant_epsilon=0.0,
    )
    candidates = enumeration.candidates[:4]

    result = classify_solid_intersection_candidates(
        _candidate_result(candidates),
        plane_set,
        epsilon=1e-9,
    )

    assert result.candidate_count == 4
    assert [entry.candidate_index for entry in result.entries] == [0, 1, 2, 3]
    assert [entry.candidate for entry in result.entries] == list(candidates)
    assert result.successful_classification_count == 4
    assert result.failed_classification_count == 0


def test_all_cube_candidates_are_processed_without_filtering() -> None:
    plane_set = _plane_set(_cube_planes())
    candidate_result = enumerate_solid_plane_intersections(
        plane_set,
        determinant_epsilon=0.0,
    )

    result = classify_solid_intersection_candidates(
        candidate_result,
        plane_set,
        epsilon=1e-9,
    )

    assert result.candidate_count == 8
    assert len(result.entries) == 8
    assert result.successful_classification_count == 8
    assert result.failed_classification_count == 0
    assert [entry.candidate for entry in result.entries] == list(candidate_result.candidates)


def test_batch_counts_are_exact() -> None:
    plane_set = _plane_set(_cube_planes())
    candidates = tuple(_candidate(plane_set, index) for index in range(3))
    candidate_result = _candidate_result(candidates)
    candidate_result = replace(
        candidate_result,
        candidates=(candidates[0], replace(candidates[1], point=Point3D(math.nan, 0.0, 0.0)), candidates[2]),
    )

    result = classify_solid_intersection_candidates(
        candidate_result,
        plane_set,
        epsilon=0.0,
    )

    assert len(result.entries) == result.candidate_count == 3
    assert result.successful_classification_count == 2
    assert result.failed_classification_count == 1
    assert result.successful_classification_count + result.failed_classification_count == result.candidate_count


def test_duplicate_candidate_positions_remain_separate_entries() -> None:
    plane_set = _plane_set((_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)))
    candidate = _candidate(plane_set)

    result = classify_solid_intersection_candidates(
        _candidate_result((candidate, candidate)),
        plane_set,
        epsilon=0.0,
    )

    assert len(result.entries) == 2
    assert [entry.candidate_index for entry in result.entries] == [0, 1]
    assert [entry.candidate for entry in result.entries] == [candidate, candidate]
    assert result.successful_classification_count == 2


def test_candidate_relation_sets_are_preserved_unchanged() -> None:
    plane_set = _plane_set(_cube_planes())
    candidates = tuple(_candidate(plane_set, index) for index in range(2))
    candidate_result = _candidate_result(candidates)

    batch = classify_solid_intersection_candidates(
        candidate_result,
        plane_set,
        epsilon=1e-9,
    )
    direct = tuple(
        classify_intersection_candidate_against_solid_planes(
            candidate,
            plane_set,
            epsilon=1e-9,
        )
        for candidate in candidates
    )

    assert batch.entries[0].result == direct[0]
    assert batch.entries[1].result == direct[1]


def test_mixed_relation_patterns_are_descriptive_only() -> None:
    plane_set = _plane_set(_cube_planes())
    candidate = _candidate(plane_set)

    result = classify_solid_intersection_candidates(
        _candidate_result((candidate,)),
        plane_set,
        epsilon=1e-9,
    )

    classification_set = result.entries[0].result.classification_set
    assert classification_set is not None
    assert classification_set.negative_count == 3
    assert classification_set.on_plane_count == 3
    assert not hasattr(classification_set, "inside")
    assert not hasattr(classification_set, "outside")


def test_failed_candidate_remains_and_later_candidate_is_processed() -> None:
    plane_set = _plane_set((_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)))
    valid_candidate = _candidate(plane_set)
    failed_candidate = replace(valid_candidate, point=Point3D(math.nan, 0.0, 0.0))

    result = classify_solid_intersection_candidates(
        _candidate_result((failed_candidate, valid_candidate)),
        plane_set,
        epsilon=0.0,
    )

    assert len(result.entries) == 2
    assert result.entries[0].candidate is failed_candidate
    assert result.entries[0].result.classification_set is None
    assert _codes(result.entries[0].result) == (VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE,)
    assert result.entries[1].candidate is valid_candidate
    assert result.entries[1].result.classification_set is not None
    assert result.successful_classification_count == 1
    assert result.failed_classification_count == 1


def test_candidate_diagnostics_follow_candidate_order() -> None:
    first_set = _plane_set((_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)))
    second_set = _plane_set(
        (_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)),
        solid_id="solid-2",
    )
    first = replace(_candidate(first_set), point=Point3D(math.nan, 0.0, 0.0))
    second = _candidate(second_set)

    result = classify_solid_intersection_candidates(
        _candidate_result((first, second)),
        first_set,
        epsilon=0.0,
    )

    assert len(result.entries) == 2
    assert _codes(result) == (
        VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE,
        VMF_GEOMETRY_CANDIDATE_SOLID_MISMATCH,
    )


def test_plane_diagnostics_are_retained_for_each_candidate_in_plane_order() -> None:
    valid_planes = (_plane_x(0.0), _plane_y(0.0), _plane_z(0.0))
    source_set = _plane_set(valid_planes)
    candidate = _candidate(source_set)
    plane_set = _plane_set(
        (_raw_nonfinite_plane(), valid_planes[1], _raw_nonfinite_plane(), valid_planes[2])
    )

    result = classify_solid_intersection_candidates(
        _candidate_result((candidate, candidate)),
        plane_set,
        epsilon=0.0,
    )

    assert len(result.entries) == 2
    assert result.failed_classification_count == 2
    assert _codes(result) == (VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE,) * 4


def test_invalid_epsilon_returns_one_batch_diagnostic_and_no_entries() -> None:
    plane_set = _plane_set(_cube_planes())
    candidates = tuple(_candidate(plane_set, index) for index in range(3))

    result = classify_solid_intersection_candidates(
        _candidate_result(candidates),
        plane_set,
        epsilon=-1.0,
    )

    assert result.candidate_count == 3
    assert result.entries == ()
    assert result.successful_classification_count == 0
    assert result.failed_classification_count == 3
    assert _codes(result) == (VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID,)


def test_valid_epsilon_is_passed_unchanged_to_each_single_candidate_call(monkeypatch) -> None:
    plane_set = _plane_set((_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)))
    candidate = _candidate(plane_set)
    epsilon = 0.125
    seen_epsilons = []
    real_classifier = solid_geometry_module.classify_intersection_candidate_against_solid_planes

    def spy(candidate, plane_set, *, epsilon):
        seen_epsilons.append(epsilon)
        return real_classifier(candidate, plane_set, epsilon=epsilon)

    monkeypatch.setattr(
        solid_geometry_module,
        "classify_intersection_candidate_against_solid_planes",
        spy,
    )

    result = classify_solid_intersection_candidates(
        _candidate_result((candidate, candidate)),
        plane_set,
        epsilon=epsilon,
    )

    assert result.successful_classification_count == 2
    assert seen_epsilons == [epsilon, epsilon]
    assert all(seen is epsilon for seen in seen_epsilons)


@pytest.mark.parametrize("epsilon", (math.nan, math.inf, -math.inf))
def test_other_invalid_epsilons_return_one_batch_diagnostic(epsilon: float) -> None:
    plane_set = _plane_set(_cube_planes())
    candidates = tuple(_candidate(plane_set, index) for index in range(2))

    result = classify_solid_intersection_candidates(
        _candidate_result(candidates),
        plane_set,
        epsilon=epsilon,
    )

    assert result.entries == ()
    assert result.candidate_count == 2
    assert result.successful_classification_count == 0
    assert result.failed_classification_count == 2
    assert _codes(result) == (VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID,)


def test_outer_solid_provenance_mismatch_returns_one_diagnostic() -> None:
    candidate_source = _plane_set((_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)))
    target = _plane_set(
        (_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)),
        solid_id="solid-2",
    )
    candidates = (_candidate(candidate_source), _candidate(candidate_source))

    result = classify_solid_intersection_candidates(
        _candidate_result(candidates),
        target,
        epsilon=0.0,
    )

    assert result.entries == ()
    assert result.candidate_count == 2
    assert result.successful_classification_count == 0
    assert result.failed_classification_count == 2
    assert _codes(result) == (VMF_GEOMETRY_CANDIDATE_SOLID_MISMATCH,)


def test_mixed_candidate_provenance_remains_a_candidate_level_failure() -> None:
    first_set = _plane_set((_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)))
    second_set = _plane_set(
        (_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)),
        solid_id="solid-2",
    )
    first = _candidate(first_set)
    second = _candidate(second_set)

    result = classify_solid_intersection_candidates(
        _candidate_result((first, second)),
        first_set,
        epsilon=0.0,
    )

    assert len(result.entries) == 2
    assert result.entries[0].result.classification_set is not None
    assert result.entries[1].result.classification_set is None
    assert _codes(result.entries[1].result) == (VMF_GEOMETRY_CANDIDATE_SOLID_MISMATCH,)
    assert result.successful_classification_count == 1
    assert result.failed_classification_count == 1


def test_nonfinite_candidate_does_not_stop_later_candidates() -> None:
    plane_set = _plane_set((_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)))
    valid = _candidate(plane_set)
    nonfinite = replace(valid, point=Point3D(math.inf, 0.0, 0.0))

    result = classify_solid_intersection_candidates(
        _candidate_result((nonfinite, valid, valid)),
        plane_set,
        epsilon=0.0,
    )

    assert len(result.entries) == 3
    assert result.entries[0].result.classification_set is None
    assert result.entries[1].result.classification_set is not None
    assert result.entries[2].result.classification_set is not None
    assert result.successful_classification_count == 2
    assert result.failed_classification_count == 1


def test_existing_candidate_result_diagnostics_are_preserved_before_batch_diagnostics() -> None:
    plane_set = _plane_set((_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)))
    candidate = _candidate(plane_set)
    existing = GeometryDiagnostic(
        code="existing-enumeration-diagnostic",
        severity=ImportSeverity.ERROR,
        message="preserved",
        source_ref=None,
    )

    result = classify_solid_intersection_candidates(
        _candidate_result((candidate,), diagnostics=(existing,)),
        plane_set,
        epsilon=0.0,
    )

    assert result.diagnostics[0] is existing
    assert result.entries[0].result.diagnostics == ()


def test_input_models_and_source_refs_remain_unchanged() -> None:
    plane_set = _plane_set(_cube_planes())
    candidate_result = enumerate_solid_plane_intersections(
        plane_set,
        determinant_epsilon=0.0,
    )
    before_set = plane_set
    before_candidates = candidate_result.candidates
    before_planes = tuple(entry.plane for entry in plane_set.planes)
    before_refs = tuple(entry.source_ref for entry in plane_set.planes)

    classify_solid_intersection_candidates(
        candidate_result,
        plane_set,
        epsilon=1e-9,
    )

    assert plane_set is before_set
    assert candidate_result.candidates is before_candidates
    assert tuple(entry.plane for entry in plane_set.planes) == before_planes
    assert tuple(entry.source_ref for entry in plane_set.planes) == before_refs


def test_missing_ids_and_duplicate_ids_remain_distinguishable_by_occurrence() -> None:
    duplicate_set = _plane_set(
        (_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)),
        side_ids=("same", "same", "same"),
        side_occurrences=(3, 4, 5),
    )
    missing_set = _plane_set(
        (_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)),
        side_ids=(None, None, None),
        solid_id=None,
    )

    duplicate_result = classify_solid_intersection_candidates(
        _candidate_result((_candidate(duplicate_set),)),
        duplicate_set,
        epsilon=0.0,
    )
    missing_result = classify_solid_intersection_candidates(
        _candidate_result((_candidate(missing_set),)),
        missing_set,
        epsilon=0.0,
    )

    assert duplicate_result.solid_ref.object_id == "solid-1"
    assert duplicate_result.entries[0].result.classification_set is not None
    assert [
        relation.solid_plane.source_ref.occurrence
        for relation in duplicate_result.entries[0].result.classification_set.relations
    ] == [3, 4, 5]
    assert missing_result.solid_ref.object_id is None
    assert missing_result.entries[0].result.classification_set is not None
    assert [
        relation.solid_plane.side.side_id
        for relation in missing_result.entries[0].result.classification_set.relations
    ] == [None, None, None]


def test_result_models_are_immutable() -> None:
    plane_set = _plane_set((_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)))
    candidate = _candidate(plane_set)
    result = classify_solid_intersection_candidates(
        _candidate_result((candidate,)),
        plane_set,
        epsilon=0.0,
    )

    assert isinstance(result, SolidCandidateClassificationBatchResult)
    assert result.entries
    with pytest.raises(FrozenInstanceError):
        result.entries = ()
    with pytest.raises(FrozenInstanceError):
        result.entries[0].result = result.entries[0].result
