"""Focused tests for one-candidate positive half-space evaluation."""

from dataclasses import FrozenInstanceError
from inspect import signature

import pytest

import core.imported_map.solid_geometry as solid_geometry_module
from core.imported_map import (
    CandidateHalfSpaceEvaluation,
    CandidateHalfSpaceEvaluationResult,
    CandidatePlaneClassificationSet,
    CandidatePlaneRelation,
    ImportedSide,
    ImportedSolidPlane,
    InteriorHalfSpace,
    Point3D,
    PointPlaneRelation,
    SolidPlaneIntersectionCandidate,
    SolidPlaneSet,
    SourceRef,
    VMF_GEOMETRY_CANDIDATE_CONTAINMENT_NO_RELATIONS,
    ViolatingPlaneRelation,
    classify_intersection_candidate_against_solid_planes,
    enumerate_solid_plane_intersections,
    evaluate_candidate_positive_halfspace_containment,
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
    """Build a [0, 128]^3 plane set with the current writer winding."""

    points = (
        (Point3D(0, 128, 128), Point3D(128, 128, 128), Point3D(128, 0, 128)),
        (Point3D(0, 0, 0), Point3D(128, 0, 0), Point3D(128, 128, 0)),
        (Point3D(0, 128, 128), Point3D(0, 0, 128), Point3D(0, 0, 0)),
        (Point3D(128, 128, 0), Point3D(128, 0, 0), Point3D(128, 0, 128)),
        (Point3D(128, 128, 128), Point3D(0, 128, 128), Point3D(0, 128, 0)),
        (Point3D(128, 0, 0), Point3D(0, 0, 0), Point3D(0, 0, 128)),
    )
    resolved_solid_ref = solid_ref or _ref("solid", "solid-1", line=2)
    resolved_side_ids = side_ids or tuple(f"side-{index}" for index in range(6))
    resolved_occurrences = side_occurrences or tuple(range(6))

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
        side = ImportedSide(
            side_id=side_id,
            properties=(),
            source_ref=side_ref,
        )
        planes.append(
            ImportedSolidPlane(
                side=side,
                plane=plane_from_points(point_a, point_b, point_c),
                source_ref=side_ref,
            )
        )

    return SolidPlaneSet(solid_ref=resolved_solid_ref, planes=tuple(planes))


def _direct_classification(
    relations: tuple[PointPlaneRelation, ...],
    *,
    solid_ref: SourceRef | None = None,
    side_ids: tuple[str | None, ...] | None = None,
    side_occurrences: tuple[int, ...] | None = None,
    signed_distances: tuple[float, ...] | None = None,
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
    distances = signed_distances or tuple(float(index + 1) for index in range(6))
    relation_values = tuple(
        CandidatePlaneRelation(
            plane_index=index,
            solid_plane=plane_set.planes[index],
            relation=relation,
            signed_distance=distances[index],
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


def _evaluation(classification_set: CandidatePlaneClassificationSet) -> CandidateHalfSpaceEvaluation:
    result = evaluate_candidate_positive_halfspace_containment(classification_set)
    assert result.diagnostics == ()
    assert result.evaluation is not None
    return result.evaluation


def test_writer_convention_cube_candidate_is_positive_inside_and_on_three_faces() -> None:
    plane_set = _writer_convention_plane_set()
    candidates = enumerate_solid_plane_intersections(
        plane_set,
        determinant_epsilon=0.0,
    )
    candidate = candidates.candidates[0]
    classified = classify_intersection_candidate_against_solid_planes(
        candidate,
        plane_set,
        epsilon=1e-9,
    )

    assert classified.diagnostics == ()
    assert classified.classification_set is not None
    assert classified.classification_set.negative_count == 0
    assert classified.classification_set.on_plane_count == 3
    assert classified.classification_set.positive_count == 3
    evaluation = _evaluation(classified.classification_set)
    assert evaluation.interior_half_space is InteriorHalfSpace.POSITIVE
    assert evaluation.satisfies_all_half_spaces is True
    assert evaluation.violating_relations == ()


@pytest.mark.parametrize(
    ("relations", "expected_positive", "expected_boundary", "expected_negative", "satisfies"),
    (
        (
            (PointPlaneRelation.POSITIVE,) * 6,
            6,
            0,
            0,
            True,
        ),
        (
            (PointPlaneRelation.ON_PLANE,) * 6,
            0,
            6,
            0,
            True,
        ),
        (
            (
                PointPlaneRelation.ON_PLANE,
                PointPlaneRelation.POSITIVE,
                PointPlaneRelation.ON_PLANE,
                PointPlaneRelation.POSITIVE,
                PointPlaneRelation.ON_PLANE,
                PointPlaneRelation.POSITIVE,
            ),
            3,
            3,
            0,
            True,
        ),
        (
            (
                PointPlaneRelation.POSITIVE,
                PointPlaneRelation.NEGATIVE,
                PointPlaneRelation.ON_PLANE,
                PointPlaneRelation.POSITIVE,
                PointPlaneRelation.NEGATIVE,
                PointPlaneRelation.ON_PLANE,
            ),
            2,
            2,
            2,
            False,
        ),
    ),
)
def test_evaluation_counts_and_satisfaction_are_exact(
    relations: tuple[PointPlaneRelation, ...],
    expected_positive: int,
    expected_boundary: int,
    expected_negative: int,
    satisfies: bool,
) -> None:
    evaluation = _evaluation(_direct_classification(relations))

    assert evaluation.relation_count == len(relations)
    assert evaluation.interior_relation_count == expected_positive
    assert evaluation.boundary_relation_count == expected_boundary
    assert evaluation.violating_relation_count == expected_negative
    assert evaluation.interior_relation_count + evaluation.boundary_relation_count + evaluation.violating_relation_count == evaluation.relation_count
    assert evaluation.violating_relation_count == len(evaluation.violating_relations)
    assert evaluation.satisfies_all_half_spaces is satisfies
    assert evaluation.satisfies_all_half_spaces is (evaluation.violating_relation_count == 0)


def test_one_negative_relation_is_retained_as_one_ordered_violation() -> None:
    classification_set = _direct_classification(
        (
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.NEGATIVE,
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.ON_PLANE,
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.POSITIVE,
        )
    )
    evaluation = _evaluation(classification_set)

    assert evaluation.satisfies_all_half_spaces is False
    assert [item.plane_index for item in evaluation.violating_relations] == [1]
    assert evaluation.violating_relations[0].relation is classification_set.relations[1]
    assert evaluation.violating_relations[0].relation.signed_distance == 2.0


def test_multiple_negative_relations_remain_source_ordered_and_unduplicated_by_evaluator() -> None:
    classification_set = _direct_classification(
        (
            PointPlaneRelation.NEGATIVE,
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.NEGATIVE,
            PointPlaneRelation.ON_PLANE,
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.NEGATIVE,
        ),
        signed_distances=(-10.0, 20.0, -30.0, 40.0, 50.0, -60.0),
    )
    evaluation = _evaluation(classification_set)

    assert [item.plane_index for item in evaluation.violating_relations] == [0, 2, 5]
    assert [item.relation for item in evaluation.violating_relations] == [
        classification_set.relations[0],
        classification_set.relations[2],
        classification_set.relations[5],
    ]
    assert [item.relation.signed_distance for item in evaluation.violating_relations] == [
        -10.0,
        -30.0,
        -60.0,
    ]


def test_provenance_and_missing_or_duplicate_ids_are_preserved() -> None:
    solid_ref = _ref(
        "solid",
        None,
        entity_id=None,
        solid_id=None,
        occurrence=9,
        line=2,
    )
    classification_set = _direct_classification(
        (
            PointPlaneRelation.NEGATIVE,
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.ON_PLANE,
            PointPlaneRelation.NEGATIVE,
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.ON_PLANE,
        ),
        solid_ref=solid_ref,
        side_ids=("duplicate", "duplicate", None, "duplicate", None, "duplicate"),
        side_occurrences=(4, 7, 8, 11, 12, 15),
    )
    evaluation = _evaluation(classification_set)

    assert evaluation.candidate is classification_set.candidate
    assert evaluation.solid_ref is classification_set.solid_ref
    assert evaluation.solid_ref.object_id is None
    assert evaluation.solid_ref.entity_id is None
    assert evaluation.solid_ref.solid_id is None
    assert [item.plane_index for item in evaluation.violating_relations] == [0, 3]
    assert [
        item.relation.solid_plane.source_ref.side_id
        for item in evaluation.violating_relations
    ] == ["duplicate", "duplicate"]
    assert [
        item.relation.solid_plane.source_ref.occurrence
        for item in evaluation.violating_relations
    ] == [4, 11]
    assert [plane.source_ref.side_id for plane in classification_set.candidate.planes] == [
        "duplicate",
        "duplicate",
        None,
    ]


def test_duplicate_relation_entries_are_not_deduplicated() -> None:
    classification_set = _direct_classification(
        (PointPlaneRelation.NEGATIVE,) * 6,
    )
    duplicated_relations = classification_set.relations + (classification_set.relations[0],)
    classification_set = CandidatePlaneClassificationSet(
        candidate=classification_set.candidate,
        solid_ref=classification_set.solid_ref,
        relations=duplicated_relations,
        negative_count=6,
        on_plane_count=0,
        positive_count=0,
    )

    evaluation = _evaluation(classification_set)

    assert evaluation.relation_count == 7
    assert evaluation.violating_relation_count == 7
    assert [item.plane_index for item in evaluation.violating_relations] == [0, 1, 2, 3, 4, 5, 0]


def test_empty_relations_return_one_stable_diagnostic_and_no_evaluation() -> None:
    nonempty = _direct_classification((PointPlaneRelation.POSITIVE,) * 6)
    empty = CandidatePlaneClassificationSet(
        candidate=nonempty.candidate,
        solid_ref=nonempty.solid_ref,
        relations=(),
        negative_count=0,
        on_plane_count=0,
        positive_count=0,
    )

    result = evaluate_candidate_positive_halfspace_containment(empty)

    assert result.evaluation is None
    assert len(result.diagnostics) == 1
    assert result.diagnostics[0].code == VMF_GEOMETRY_CANDIDATE_CONTAINMENT_NO_RELATIONS
    assert result.diagnostics[0].source_ref is empty.solid_ref


def test_evaluation_is_repeatable_input_is_unchanged_and_models_are_frozen() -> None:
    classification_set = _direct_classification(
        (
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.ON_PLANE,
            PointPlaneRelation.NEGATIVE,
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.ON_PLANE,
            PointPlaneRelation.POSITIVE,
        )
    )
    before = classification_set

    first = evaluate_candidate_positive_halfspace_containment(classification_set)
    second = evaluate_candidate_positive_halfspace_containment(classification_set)

    assert first == second
    assert classification_set == before
    assert isinstance(first.evaluation, CandidateHalfSpaceEvaluation)
    assert isinstance(first, CandidateHalfSpaceEvaluationResult)
    with pytest.raises(FrozenInstanceError):
        first.evaluation.satisfies_all_half_spaces = False  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.evaluation.violating_relations = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.evaluation.violating_relations[0].plane_index = 10  # type: ignore[union-attr,misc]
    with pytest.raises(FrozenInstanceError):
        first.diagnostics = ()  # type: ignore[misc]


def test_evaluator_consumes_existing_relations_without_reclassification(monkeypatch: pytest.MonkeyPatch) -> None:
    classification_set = _direct_classification((PointPlaneRelation.POSITIVE,) * 6)

    def fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("point classification must not run during evaluation")

    monkeypatch.setattr(solid_geometry_module, "classify_point_against_plane", fail_if_called)
    evaluation = _evaluation(classification_set)

    assert evaluation.interior_relation_count == 6


def test_evaluator_has_one_argument_and_no_epsilon_or_brush_validity_model() -> None:
    parameters = signature(evaluate_candidate_positive_halfspace_containment).parameters

    assert tuple(parameters) == ("classification_set",)
    evaluation = _evaluation(_direct_classification((PointPlaneRelation.POSITIVE,) * 6))
    assert not hasattr(evaluation, "vertices")
    assert not hasattr(evaluation, "convex")
    assert not hasattr(evaluation, "closed")
    assert not hasattr(evaluation, "collision")


def test_violation_wrapper_and_policy_are_explicit_and_immutable() -> None:
    classification_set = _direct_classification((PointPlaneRelation.NEGATIVE,) * 6)
    evaluation = _evaluation(classification_set)

    assert tuple(InteriorHalfSpace) == (InteriorHalfSpace.POSITIVE,)
    assert all(isinstance(item, ViolatingPlaneRelation) for item in evaluation.violating_relations)
    with pytest.raises(FrozenInstanceError):
        evaluation.violating_relations[0].relation = classification_set.relations[1]  # type: ignore[misc]
