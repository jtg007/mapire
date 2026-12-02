"""PHA-C3D tests for classifying one intersection candidate per plane."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError, replace

import pytest

from core.imported_map import (
    CandidatePlaneClassificationResult,
    CandidatePlaneRelation,
    ImportedSide,
    ImportedSolidPlane,
    Plane3D,
    Point3D,
    PointPlaneRelation,
    SourceRef,
    SolidPlaneSet,
    Vector3D,
    VMF_GEOMETRY_CANDIDATE_CLASSIFICATION_NO_PLANES,
    VMF_GEOMETRY_CANDIDATE_SOLID_MISMATCH,
    VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID,
    VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE,
    classify_intersection_candidate_against_solid_planes,
    classify_point_against_plane,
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


def _candidate(plane_set: SolidPlaneSet):
    enumeration = enumerate_solid_plane_intersections(
        plane_set,
        determinant_epsilon=0.0,
    )
    assert enumeration.candidates
    return enumeration.candidates[0]


def _codes(result) -> tuple[str, ...]:
    return tuple(diagnostic.code for diagnostic in result.diagnostics)


def test_three_plane_candidate_is_classified_against_every_plane() -> None:
    plane_set = _plane_set((_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)))
    candidate = _candidate(plane_set)

    result = classify_intersection_candidate_against_solid_planes(
        candidate,
        plane_set,
        epsilon=1e-9,
    )

    assert result.diagnostics == ()
    assert result.classification_set is not None
    assert len(result.classification_set.relations) == 3
    assert all(
        relation.relation is PointPlaneRelation.ON_PLANE
        for relation in result.classification_set.relations
    )


def test_six_cube_planes_produce_one_ordered_relation_per_plane() -> None:
    plane_set = _plane_set(_cube_planes())
    candidate = _candidate(plane_set)

    result = classify_intersection_candidate_against_solid_planes(
        candidate,
        plane_set,
        epsilon=1e-9,
    )

    assert result.classification_set is not None
    classification_set = result.classification_set
    assert [relation.plane_index for relation in classification_set.relations] == list(range(6))
    assert [relation.solid_plane for relation in classification_set.relations] == list(plane_set.planes)
    assert classification_set.negative_count == 3
    assert classification_set.on_plane_count == 3
    assert classification_set.positive_count == 0
    assert classification_set.negative_count + classification_set.on_plane_count + classification_set.positive_count == 6


def test_signed_distances_are_retained_from_point_plane_classification() -> None:
    plane_set = _plane_set(_cube_planes())
    candidate = _candidate(plane_set)
    result = classify_intersection_candidate_against_solid_planes(
        candidate,
        plane_set,
        epsilon=1e-9,
    )

    assert result.classification_set is not None
    for relation, solid_plane in zip(
        result.classification_set.relations,
        plane_set.planes,
    ):
        expected = classify_point_against_plane(
            candidate.point,
            solid_plane.plane,
            epsilon=1e-9,
        )
        assert relation.signed_distance == expected.signed_distance


def test_contributing_planes_are_on_plane_and_cube_noncontributors_are_negative() -> None:
    plane_set = _plane_set(_cube_planes())
    candidate = _candidate(plane_set)
    result = classify_intersection_candidate_against_solid_planes(
        candidate,
        plane_set,
        epsilon=1e-9,
    )

    assert result.classification_set is not None
    by_index = {
        relation.plane_index: relation.relation
        for relation in result.classification_set.relations
    }
    assert [by_index[index] for index in (0, 2, 4)] == [
        PointPlaneRelation.ON_PLANE,
        PointPlaneRelation.ON_PLANE,
        PointPlaneRelation.ON_PLANE,
    ]
    assert [by_index[index] for index in (1, 3, 5)] == [
        PointPlaneRelation.NEGATIVE,
        PointPlaneRelation.NEGATIVE,
        PointPlaneRelation.NEGATIVE,
    ]


def test_noncontributing_plane_can_be_positive() -> None:
    plane_set = _plane_set((_plane_x(0.0), _plane_y(0.0), _plane_z(0.0), _plane_x(-10.0)))
    candidate = _candidate(plane_set)

    result = classify_intersection_candidate_against_solid_planes(
        candidate,
        plane_set,
        epsilon=0.0,
    )

    assert result.classification_set is not None
    assert result.classification_set.relations[3].relation is PointPlaneRelation.POSITIVE
    assert result.classification_set.positive_count == 1
    assert not hasattr(result.classification_set, "inside")
    assert not hasattr(result.classification_set, "outside")


def test_zero_plane_set_returns_exact_diagnostic() -> None:
    source_plane_set = _plane_set((_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)))
    candidate = _candidate(source_plane_set)
    empty_plane_set = _plane_set(())

    result = classify_intersection_candidate_against_solid_planes(
        candidate,
        empty_plane_set,
        epsilon=0.0,
    )

    assert result.classification_set is None
    assert _codes(result) == (VMF_GEOMETRY_CANDIDATE_CLASSIFICATION_NO_PLANES,)


@pytest.mark.parametrize("epsilon", (-1.0, math.nan, math.inf, -math.inf))
def test_invalid_epsilon_is_rejected_once(epsilon: float) -> None:
    plane_set = _plane_set(_cube_planes())
    candidate = _candidate(plane_set)

    result = classify_intersection_candidate_against_solid_planes(
        candidate,
        plane_set,
        epsilon=epsilon,
    )

    assert result.classification_set is None
    assert _codes(result) == (VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID,)
    assert len(result.diagnostics) == 1


def test_zero_epsilon_performs_exact_relation_classification() -> None:
    plane_set = _plane_set((_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)))
    candidate = _candidate(plane_set)

    result = classify_intersection_candidate_against_solid_planes(
        candidate,
        plane_set,
        epsilon=0.0,
    )

    assert result.classification_set is not None
    assert result.classification_set.on_plane_count == 3


def test_nonfinite_candidate_point_produces_one_diagnostic() -> None:
    plane_set = _plane_set(_cube_planes())
    candidate = replace(_candidate(plane_set), point=Point3D(math.nan, 0.0, 0.0))

    result = classify_intersection_candidate_against_solid_planes(
        candidate,
        plane_set,
        epsilon=0.0,
    )

    assert result.classification_set is None
    assert _codes(result) == (VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE,)
    assert len(result.diagnostics) == 1


def test_nonfinite_planes_are_aggregated_and_later_planes_are_inspected() -> None:
    valid_planes = (_plane_x(0.0), _plane_y(0.0), _plane_z(0.0))
    source_plane_set = _plane_set(valid_planes)
    candidate = _candidate(source_plane_set)
    plane_set = _plane_set(
        (valid_planes[0], _raw_nonfinite_plane(), valid_planes[1], _raw_nonfinite_plane(), valid_planes[2])
    )

    result = classify_intersection_candidate_against_solid_planes(
        candidate,
        plane_set,
        epsilon=0.0,
    )

    assert result.classification_set is None
    assert _codes(result) == (
        VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE,
        VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE,
    )
    assert len(result.diagnostics) == 2


def test_candidate_and_plane_set_solid_provenance_mismatch_is_rejected() -> None:
    candidate_source = _plane_set((_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)))
    candidate = _candidate(candidate_source)
    other_solid = _plane_set(
        (_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)),
        solid_id="solid-2",
    )

    result = classify_intersection_candidate_against_solid_planes(
        candidate,
        other_solid,
        epsilon=0.0,
    )

    assert result.classification_set is None
    assert _codes(result) == (VMF_GEOMETRY_CANDIDATE_SOLID_MISMATCH,)


def test_candidate_and_solid_provenance_are_preserved() -> None:
    plane_set = _plane_set(
        (_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)),
        solid_id=None,
    )
    candidate = _candidate(plane_set)
    before_refs = tuple(entry.source_ref for entry in plane_set.planes)

    result = classify_intersection_candidate_against_solid_planes(
        candidate,
        plane_set,
        epsilon=0.0,
    )

    assert result.classification_set is not None
    assert result.classification_set.candidate is candidate
    assert result.classification_set.solid_ref is plane_set.solid_ref
    assert result.classification_set.solid_ref.object_id is None
    assert [relation.solid_plane.source_ref for relation in result.classification_set.relations] == list(before_refs)
    assert [relation.solid_plane for relation in result.classification_set.relations] == list(plane_set.planes)


def test_missing_side_ids_and_duplicate_occurrences_are_preserved() -> None:
    plane_set = _plane_set(
        (_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)),
        side_ids=("duplicate", "duplicate", "duplicate"),
        side_occurrences=(4, 5, 6),
    )
    candidate = _candidate(plane_set)
    missing_id_set = _plane_set(
        (_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)),
        side_ids=(None, None, None),
    )
    missing_id_candidate = _candidate(missing_id_set)

    duplicate_result = classify_intersection_candidate_against_solid_planes(
        candidate,
        plane_set,
        epsilon=0.0,
    )
    missing_result = classify_intersection_candidate_against_solid_planes(
        missing_id_candidate,
        missing_id_set,
        epsilon=0.0,
    )

    assert duplicate_result.classification_set is not None
    assert [relation.solid_plane.side.side_id for relation in duplicate_result.classification_set.relations] == [
        "duplicate",
        "duplicate",
        "duplicate",
    ]
    assert [relation.solid_plane.source_ref.occurrence for relation in duplicate_result.classification_set.relations] == [4, 5, 6]
    assert missing_result.classification_set is not None
    assert [relation.solid_plane.side.side_id for relation in missing_result.classification_set.relations] == [None, None, None]


def test_duplicate_planes_still_produce_one_relation_per_plane() -> None:
    source_plane_set = _plane_set((_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)))
    candidate = _candidate(source_plane_set)
    plane_set = _plane_set(
        (source_plane_set.planes[0].plane, source_plane_set.planes[1].plane, source_plane_set.planes[2].plane, source_plane_set.planes[0].plane)
    )

    result = classify_intersection_candidate_against_solid_planes(
        candidate,
        plane_set,
        epsilon=0.0,
    )

    assert result.classification_set is not None
    assert len(result.classification_set.relations) == 4
    assert [relation.plane_index for relation in result.classification_set.relations] == [0, 1, 2, 3]


def test_far_candidate_is_not_filtered() -> None:
    plane_set = _plane_set((_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)))
    candidate = replace(_candidate(plane_set), point=Point3D(100.0, 100.0, 100.0))

    result = classify_intersection_candidate_against_solid_planes(
        candidate,
        plane_set,
        epsilon=0.0,
    )

    assert result.classification_set is not None
    assert len(result.classification_set.relations) == 3
    assert result.classification_set.positive_count == 3


def test_plane_orientation_is_not_inferred_or_corrected() -> None:
    original_set = _plane_set((_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)))
    candidate = replace(_candidate(original_set), point=Point3D(1.0, 0.0, 0.0))
    original = original_set.planes[0].plane
    reversed_plane = Plane3D(
        point_a=original.point_a,
        point_b=original.point_b,
        point_c=original.point_c,
        normal=Vector3D(-original.normal.x, -original.normal.y, -original.normal.z),
        distance=-original.distance,
    )
    reversed_set = _plane_set((reversed_plane, _plane_y(0.0), _plane_z(0.0)))

    result = classify_intersection_candidate_against_solid_planes(
        candidate,
        reversed_set,
        epsilon=0.0,
    )

    assert result.classification_set is not None
    assert result.classification_set.relations[0].relation is PointPlaneRelation.NEGATIVE


def test_repeated_calls_and_inputs_remain_unchanged() -> None:
    plane_set = _plane_set(_cube_planes())
    candidate = _candidate(plane_set)
    before_set = plane_set
    before_candidate = candidate
    before_planes = tuple(entry.plane for entry in plane_set.planes)
    before_refs = tuple(entry.source_ref for entry in plane_set.planes)

    first = classify_intersection_candidate_against_solid_planes(
        candidate,
        plane_set,
        epsilon=1e-9,
    )
    second = classify_intersection_candidate_against_solid_planes(
        candidate,
        plane_set,
        epsilon=1e-9,
    )

    assert first == second
    assert plane_set is before_set
    assert candidate is before_candidate
    assert tuple(entry.plane for entry in plane_set.planes) == before_planes
    assert tuple(entry.source_ref for entry in plane_set.planes) == before_refs


def test_all_classification_models_are_immutable() -> None:
    plane_set = _plane_set((_plane_x(0.0), _plane_y(0.0), _plane_z(0.0)))
    candidate = _candidate(plane_set)
    result = classify_intersection_candidate_against_solid_planes(
        candidate,
        plane_set,
        epsilon=0.0,
    )

    assert isinstance(result, CandidatePlaneClassificationResult)
    assert result.classification_set is not None
    with pytest.raises(FrozenInstanceError):
        result.classification_set = None
    with pytest.raises(FrozenInstanceError):
        result.classification_set.relations = ()
    with pytest.raises(FrozenInstanceError):
        result.classification_set.relations[0].relation = PointPlaneRelation.POSITIVE
