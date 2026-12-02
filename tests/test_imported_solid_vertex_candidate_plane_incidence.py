"""Focused tests for PHA-C3K plane-incidence description."""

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
    ImportedSolidPlane,
    ImportedSolidVertexCandidate,
    ImportedSolidVertexCandidatePlaneIncidence,
    Point3D,
    PointPlaneRelation,
    SolidCandidateClassificationEntry,
    SolidCandidateContainmentEntry,
    SolidPlaneIntersectionCandidate,
    SolidPlaneSet,
    SourceRef,
    SatisfyingCandidatePositionGroup,
    describe_imported_solid_vertex_candidate_plane_incidence,
    classify_solid_intersection_candidates,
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


def _cube_plane_set() -> SolidPlaneSet:
    solid_ref = _ref("solid", "cube-solid", line=2)
    faces = (
        (Point3D(0, 128, 128), Point3D(128, 128, 128), Point3D(128, 0, 128)),
        (Point3D(0, 0, 0), Point3D(128, 0, 0), Point3D(128, 128, 0)),
        (Point3D(0, 128, 128), Point3D(0, 0, 128), Point3D(0, 0, 0)),
        (Point3D(128, 128, 0), Point3D(128, 0, 0), Point3D(128, 0, 128)),
        (Point3D(128, 128, 128), Point3D(0, 128, 128), Point3D(0, 128, 0)),
        (Point3D(128, 0, 0), Point3D(0, 0, 0), Point3D(0, 0, 128)),
    )
    planes = tuple(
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
        for index, points in enumerate(faces)
    )
    return SolidPlaneSet(solid_ref=solid_ref, planes=planes)


def _entry(
    point: object,
    candidate_index: int,
    relation_kinds: tuple[PointPlaneRelation, ...],
    *,
    plane_indices: tuple[int, int, int] = (0, 1, 2),
    side_ids: tuple[str | None, ...] | None = None,
    side_occurrences: tuple[int, ...] | None = None,
) -> tuple[SolidCandidateContainmentEntry, CandidatePlaneClassificationSet]:
    plane_set = _cube_plane_set()
    if side_ids is not None or side_occurrences is not None:
        resolved_side_ids = side_ids or tuple(
            plane.source_ref.side_id for plane in plane_set.planes
        )
        resolved_occurrences = side_occurrences or tuple(
            plane.source_ref.occurrence for plane in plane_set.planes
        )
        planes = []
        for index, existing in enumerate(plane_set.planes):
            side_id = resolved_side_ids[index]
            source_ref = _ref(
                "side",
                side_id,
                solid_id=plane_set.solid_ref.solid_id,
                side_id=side_id,
                occurrence=resolved_occurrences[index],
                line=10 + index,
            )
            planes.append(
                ImportedSolidPlane(
                    side=ImportedSide(side_id=side_id, properties=(), source_ref=source_ref),
                    plane=existing.plane,
                    source_ref=source_ref,
                )
            )
        plane_set = SolidPlaneSet(solid_ref=plane_set.solid_ref, planes=tuple(planes))

    candidate = SolidPlaneIntersectionCandidate(
        point=point,  # type: ignore[arg-type]
        plane_indices=plane_indices,
        planes=tuple(plane_set.planes[index] for index in plane_indices),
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
    negative_relations = tuple(
        relation
        for relation in relations
        if relation.relation is PointPlaneRelation.NEGATIVE
    )
    evaluation = CandidateHalfSpaceEvaluation(
        candidate=candidate,
        solid_ref=plane_set.solid_ref,
        interior_half_space=solid_geometry_module.InteriorHalfSpace.POSITIVE,
        satisfies_all_half_spaces=not negative_relations,
        relation_count=len(relations),
        interior_relation_count=sum(
            relation.relation is PointPlaneRelation.POSITIVE for relation in relations
        ),
        boundary_relation_count=sum(
            relation.relation is PointPlaneRelation.ON_PLANE for relation in relations
        ),
        violating_relation_count=len(negative_relations),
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


def _vertex_candidate(
    relation_kinds: tuple[PointPlaneRelation, ...],
    *,
    point: object | None = None,
    candidate_index: int = 0,
    plane_indices: tuple[int, int, int] = (0, 1, 2),
    duplicate_entry: bool = False,
) -> tuple[
    ImportedSolidVertexCandidate,
    CandidatePlaneClassificationSet,
    SatisfyingCandidatePositionGroup,
]:
    resolved_point = point if point is not None else Point3D(64.0, 64.0, 64.0)
    entry, classification_set = _entry(
        resolved_point,
        candidate_index,
        relation_kinds,
        plane_indices=plane_indices,
    )
    members = (entry, entry) if duplicate_entry else (entry,)
    group = SatisfyingCandidatePositionGroup(
        group_index=0,
        canonical_entry=entry,
        canonical_point=resolved_point,  # type: ignore[arg-type]
        member_entries=members,
        member_count=len(members),
        duplicate_entry_count=len(members) - 1,
    )
    return (
        ImportedSolidVertexCandidate(
            vertex_index=0,
            point=resolved_point,  # type: ignore[arg-type]
            source_group=group,
        ),
        classification_set,
        group,
    )


def _describe(
    relation_kinds: tuple[PointPlaneRelation, ...],
    **kwargs: object,
) -> ImportedSolidVertexCandidatePlaneIncidence:
    vertex, _, _ = _vertex_candidate(relation_kinds, **kwargs)
    return describe_imported_solid_vertex_candidate_plane_incidence(vertex)


def test_describes_one_candidate_from_its_complete_canonical_classification() -> None:
    incidence = _describe(
        (
            PointPlaneRelation.ON_PLANE,
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.NEGATIVE,
            PointPlaneRelation.ON_PLANE,
        )
    )

    assert incidence.relation_count == 4
    assert incidence.incident_plane_count == 2
    assert incidence.positive_relation_count == 1
    assert incidence.negative_relation_count == 1
    assert [relation.plane_index for relation in incidence.all_relations] == [0, 1, 2, 3]
    assert [relation.plane_index for relation in incidence.incident_relations] == [0, 3]
    assert [relation.plane_index for relation in incidence.positive_relations] == [1]
    assert [relation.plane_index for relation in incidence.negative_relations] == [2]
    assert incidence.incident_plane_indices == (0, 3)


def test_preserves_classification_relation_order_and_original_object_identity() -> None:
    vertex, classification_set, _ = _vertex_candidate(
        (
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.ON_PLANE,
            PointPlaneRelation.NEGATIVE,
            PointPlaneRelation.ON_PLANE,
        )
    )

    incidence = describe_imported_solid_vertex_candidate_plane_incidence(vertex)

    assert incidence.vertex_candidate is vertex
    assert incidence.classification_set is classification_set
    assert incidence.all_relations is classification_set.relations
    assert incidence.incident_relations[0] is classification_set.relations[1]
    assert incidence.incident_relations[1] is classification_set.relations[3]
    assert incidence.positive_relations[0] is classification_set.relations[0]
    assert incidence.negative_relations[0] is classification_set.relations[2]
    assert [relation.signed_distance for relation in incidence.all_relations] == [1.0, 0.0, -3.0, 0.0]


def test_count_invariants_are_derived_from_all_relations() -> None:
    incidence = _describe(
        (
            PointPlaneRelation.ON_PLANE,
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.ON_PLANE,
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.NEGATIVE,
        )
    )

    assert incidence.relation_count == len(incidence.all_relations) == 5
    assert incidence.incident_plane_count == len(incidence.incident_relations) == 2
    assert incidence.incident_plane_count == len(incidence.incident_plane_indices)
    assert incidence.positive_relation_count == len(incidence.positive_relations) == 2
    assert incidence.negative_relation_count == len(incidence.negative_relations) == 1
    assert (
        incidence.incident_plane_count
        + incidence.positive_relation_count
        + incidence.negative_relation_count
        == incidence.relation_count
    )


def test_incidence_uses_complete_relations_not_original_three_plane_triplet() -> None:
    incidence = _describe(
        (
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.ON_PLANE,
            PointPlaneRelation.ON_PLANE,
            PointPlaneRelation.ON_PLANE,
        ),
        plane_indices=(0, 1, 2),
    )

    assert incidence.vertex_candidate.source_group.canonical_entry.classification_entry.candidate.plane_indices == (
        0,
        1,
        2,
    )
    assert incidence.incident_plane_indices == (3, 4, 5)
    assert incidence.incident_plane_indices != incidence.vertex_candidate.source_group.canonical_entry.classification_entry.candidate.plane_indices


def test_more_than_three_on_plane_relations_are_all_incident() -> None:
    incidence = _describe((PointPlaneRelation.ON_PLANE,) * 6)

    assert incidence.incident_plane_indices == (0, 1, 2, 3, 4, 5)
    assert incidence.incident_plane_count == 6
    assert incidence.positive_relations == ()
    assert incidence.negative_relations == ()


def test_fewer_than_three_incident_planes_remains_descriptive() -> None:
    incidence = _describe(
        (
            PointPlaneRelation.ON_PLANE,
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.POSITIVE,
        )
    )

    assert incidence.incident_plane_count == 1
    assert not hasattr(incidence, "is_valid")
    assert not hasattr(incidence, "final_vertex")
    assert not hasattr(incidence, "reconstructable")


def test_empty_classification_is_a_valid_empty_description_without_diagnostics() -> None:
    incidence = _describe(())

    assert incidence.all_relations == ()
    assert incidence.incident_relations == ()
    assert incidence.positive_relations == ()
    assert incidence.negative_relations == ()
    assert incidence.incident_plane_indices == ()
    assert incidence.relation_count == 0
    assert incidence.incident_plane_count == 0
    assert incidence.positive_relation_count == 0
    assert incidence.negative_relation_count == 0
    assert not hasattr(incidence, "diagnostics")


def test_negative_relations_are_visible_without_a_new_diagnostic_or_verdict() -> None:
    incidence = _describe(
        (
            PointPlaneRelation.ON_PLANE,
            PointPlaneRelation.NEGATIVE,
            PointPlaneRelation.POSITIVE,
        )
    )

    assert [relation.plane_index for relation in incidence.negative_relations] == [1]
    assert incidence.negative_relation_count == 1
    assert not hasattr(incidence, "diagnostics")
    assert not hasattr(incidence, "is_valid")
    assert not hasattr(incidence, "solid_valid")


def test_canonical_source_entry_is_the_only_classification_source() -> None:
    canonical_vertex, canonical_set, canonical_group = _vertex_candidate(
        (PointPlaneRelation.ON_PLANE, PointPlaneRelation.POSITIVE)
    )
    duplicate_entry, duplicate_set = _entry(
        canonical_vertex.point,
        99,
        (PointPlaneRelation.NEGATIVE, PointPlaneRelation.NEGATIVE),
    )
    group = SatisfyingCandidatePositionGroup(
        group_index=canonical_group.group_index,
        canonical_entry=canonical_group.canonical_entry,
        canonical_point=canonical_group.canonical_point,
        member_entries=(canonical_group.canonical_entry, duplicate_entry),
        member_count=2,
        duplicate_entry_count=1,
    )
    vertex = ImportedSolidVertexCandidate(
        vertex_index=canonical_vertex.vertex_index,
        point=canonical_vertex.point,
        source_group=group,
    )

    incidence = describe_imported_solid_vertex_candidate_plane_incidence(vertex)

    assert incidence.classification_set is canonical_set
    assert incidence.relation_count == 2
    assert incidence.incident_plane_count == 1
    assert incidence.positive_relation_count == 1
    assert incidence.negative_relation_count == 0
    assert duplicate_set is not incidence.classification_set
    assert incidence.vertex_candidate.source_group.member_entries == (
        canonical_group.canonical_entry,
        duplicate_entry,
    )


def test_original_provenance_remains_reachable_through_retained_relations() -> None:
    vertex, classification_set, group = _vertex_candidate(
        (
            PointPlaneRelation.ON_PLANE,
            PointPlaneRelation.POSITIVE,
            PointPlaneRelation.NEGATIVE,
            PointPlaneRelation.ON_PLANE,
        ),
        plane_indices=(2, 1, 0),
    )
    incidence = describe_imported_solid_vertex_candidate_plane_incidence(vertex)
    candidate = incidence.classification_set.candidate

    assert candidate.plane_indices == (2, 1, 0)
    assert incidence.classification_set is group.canonical_entry.classification_entry.result.classification_set
    assert [relation.signed_distance for relation in incidence.all_relations] == [0.0, 2.0, -3.0, 0.0]
    assert [relation.solid_plane.source_ref.side_id for relation in incidence.all_relations] == [
        "side-0",
        "side-1",
        "side-2",
        "side-3",
    ]
    assert [relation.solid_plane.source_ref.occurrence for relation in incidence.all_relations] == [0, 1, 2, 3]
    assert classification_set.relations[0] is incidence.all_relations[0]


def test_duplicate_group_members_and_source_refs_remain_accessible() -> None:
    vertex, classification_set, group = _vertex_candidate(
        (PointPlaneRelation.ON_PLANE, PointPlaneRelation.POSITIVE, PointPlaneRelation.ON_PLANE),
        duplicate_entry=True,
    )
    incidence = describe_imported_solid_vertex_candidate_plane_incidence(vertex)

    assert incidence.classification_set is classification_set
    assert incidence.vertex_candidate.source_group is group
    assert group.member_count == 2
    assert group.duplicate_entry_count == 1
    assert group.member_entries[0] is group.member_entries[1]


def test_missing_ids_duplicate_ids_and_occurrences_are_not_normalized() -> None:
    vertex, _, _ = _vertex_candidate(
        (PointPlaneRelation.ON_PLANE,) * 4,
    )
    entry, _ = _entry(
        vertex.point,
        12,
        (PointPlaneRelation.ON_PLANE,) * 4,
        side_ids=("duplicate", "duplicate", None, "duplicate", "side-4", "side-5"),
        side_occurrences=(4, 8, 11, 13, 14, 15),
    )
    group = SatisfyingCandidatePositionGroup(
        group_index=0,
        canonical_entry=entry,
        canonical_point=vertex.point,
        member_entries=(entry,),
        member_count=1,
        duplicate_entry_count=0,
    )
    vertex = ImportedSolidVertexCandidate(vertex_index=0, point=vertex.point, source_group=group)
    incidence = describe_imported_solid_vertex_candidate_plane_incidence(vertex)

    assert [relation.solid_plane.source_ref.side_id for relation in incidence.all_relations] == [
        "duplicate",
        "duplicate",
        None,
        "duplicate",
    ]
    assert [relation.solid_plane.source_ref.occurrence for relation in incidence.all_relations] == [4, 8, 11, 13]
    assert incidence.classification_set.candidate.solid_ref.object_id == "cube-solid"


def test_describe_calls_no_geometry_and_has_no_epsilon_parameter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vertex, _, _ = _vertex_candidate(
        (PointPlaneRelation.ON_PLANE, PointPlaneRelation.POSITIVE)
    )

    def fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("incidence description must consume existing relations only")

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

    incidence = describe_imported_solid_vertex_candidate_plane_incidence(vertex)

    assert incidence.incident_plane_indices == (0,)
    assert tuple(signature(describe_imported_solid_vertex_candidate_plane_incidence).parameters) == (
        "vertex_candidate",
    )


def test_describe_does_not_inspect_or_transform_the_candidate_point() -> None:
    class NoPointInspection:
        def __getattribute__(self, name: str) -> object:
            raise AssertionError(f"candidate point was inspected through {name}")

    point = NoPointInspection()
    vertex, _, _ = _vertex_candidate(
        (PointPlaneRelation.ON_PLANE, PointPlaneRelation.POSITIVE),
        point=point,
    )

    incidence = describe_imported_solid_vertex_candidate_plane_incidence(vertex)

    assert incidence.vertex_candidate.point is point


def test_repeated_calls_preserve_input_and_incidence_model_is_immutable() -> None:
    vertex, _, _ = _vertex_candidate(
        (PointPlaneRelation.ON_PLANE, PointPlaneRelation.POSITIVE)
    )
    before = vertex

    first = describe_imported_solid_vertex_candidate_plane_incidence(vertex)
    second = describe_imported_solid_vertex_candidate_plane_incidence(vertex)

    assert first == second
    assert vertex is before
    with pytest.raises(FrozenInstanceError):
        first.incident_plane_indices = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.all_relations = ()  # type: ignore[misc]


def test_missing_complete_classification_fails_at_the_declared_precondition() -> None:
    vertex, _, group = _vertex_candidate(
        (PointPlaneRelation.ON_PLANE, PointPlaneRelation.POSITIVE)
    )
    entry = group.canonical_entry
    incomplete = SolidCandidateClassificationEntry(
        candidate_index=entry.candidate_index,
        candidate=entry.classification_entry.candidate,
        result=CandidatePlaneClassificationResult(
            classification_set=None,
            diagnostics=(),
        ),
    )
    incomplete_entry = SolidCandidateContainmentEntry(
        candidate_index=entry.candidate_index,
        classification_entry=incomplete,
        evaluation_result=entry.evaluation_result,
    )
    incomplete_group = SatisfyingCandidatePositionGroup(
        group_index=0,
        canonical_entry=incomplete_entry,
        canonical_point=vertex.point,
        member_entries=(incomplete_entry,),
        member_count=1,
        duplicate_entry_count=0,
    )
    incomplete_vertex = ImportedSolidVertexCandidate(
        vertex_index=vertex.vertex_index,
        point=vertex.point,
        source_group=incomplete_group,
    )

    with pytest.raises(ValueError, match="no complete classification"):
        describe_imported_solid_vertex_candidate_plane_incidence(incomplete_vertex)


def test_complete_cube_pipeline_describes_six_relations_and_three_incident_faces() -> None:
    plane_set = _cube_plane_set()
    raw = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)
    classified = classify_solid_intersection_candidates(raw, plane_set, epsilon=1e-9)
    contained = evaluate_solid_candidate_halfspace_containment(classified)
    partition = partition_solid_candidate_containment(contained)
    grouped = group_satisfying_candidate_positions(partition, position_epsilon=1e-9)
    assert grouped.grouping is not None
    materialized = materialize_imported_solid_vertex_candidates(grouped.grouping)

    incidence = describe_imported_solid_vertex_candidate_plane_incidence(
        materialized.vertex_candidates[0]
    )

    assert incidence.relation_count == 6
    assert incidence.incident_plane_count == 3
    assert incidence.positive_relation_count == 3
    assert incidence.negative_relation_count == 0
    assert incidence.incident_plane_indices == tuple(
        relation.plane_index for relation in incidence.incident_relations
    )
    assert all(
        relation.solid_plane.source_ref.side_id is not None
        for relation in incidence.incident_relations
    )
    assert incidence.vertex_candidate.source_group.member_entries


def test_cube_pipeline_can_describe_a_more_than_three_plane_incident_candidate() -> None:
    plane_set = _cube_plane_set()
    raw = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)
    classified = classify_solid_intersection_candidates(raw, plane_set, epsilon=1e-9)
    contained = evaluate_solid_candidate_halfspace_containment(classified)
    partition = partition_solid_candidate_containment(contained)
    grouped = group_satisfying_candidate_positions(partition, position_epsilon=1e-9)
    assert grouped.grouping is not None
    materialized = materialize_imported_solid_vertex_candidates(grouped.grouping)
    vertex = materialized.vertex_candidates[0]
    entry = vertex.source_group.canonical_entry
    original = entry.classification_entry.result.classification_set
    assert original is not None
    six_incident_relations = tuple(
        CandidatePlaneRelation(
            plane_index=index,
            solid_plane=plane_set.planes[index],
            relation=PointPlaneRelation.ON_PLANE,
            signed_distance=0.0,
        )
        for index in range(6)
    )
    six_incident_set = CandidatePlaneClassificationSet(
        candidate=original.candidate,
        solid_ref=original.solid_ref,
        relations=six_incident_relations,
        negative_count=0,
        on_plane_count=6,
        positive_count=0,
    )
    six_incident_entry = SolidCandidateContainmentEntry(
        candidate_index=entry.candidate_index,
        classification_entry=SolidCandidateClassificationEntry(
            candidate_index=entry.candidate_index,
            candidate=entry.classification_entry.candidate,
            result=CandidatePlaneClassificationResult(
                classification_set=six_incident_set,
                diagnostics=(),
            ),
        ),
        evaluation_result=entry.evaluation_result,
    )
    six_incident_group = SatisfyingCandidatePositionGroup(
        group_index=vertex.source_group.group_index,
        canonical_entry=six_incident_entry,
        canonical_point=vertex.point,
        member_entries=(six_incident_entry,),
        member_count=1,
        duplicate_entry_count=0,
    )
    six_incident_vertex = ImportedSolidVertexCandidate(
        vertex_index=vertex.vertex_index,
        point=vertex.point,
        source_group=six_incident_group,
    )

    incidence = describe_imported_solid_vertex_candidate_plane_incidence(
        six_incident_vertex
    )

    assert incidence.incident_plane_count == 6
    assert incidence.incident_plane_indices == (0, 1, 2, 3, 4, 5)
