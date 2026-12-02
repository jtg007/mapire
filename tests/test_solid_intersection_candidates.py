"""PHA-C3B tests for raw imported-solid plane intersections."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import pytest

from core.imported_map import (
    ImportedSide,
    ImportedSolidPlane,
    Plane3D,
    Point3D,
    SourceRef,
    SolidPlaneSet,
    Vector3D,
    VMF_GEOMETRY_INTERSECTION_EPSILON_INVALID,
    VMF_GEOMETRY_INTERSECTION_NONFINITE,
    VMF_GEOMETRY_PLANES_NO_UNIQUE_INTERSECTION,
    VMF_GEOMETRY_SOLID_TOO_FEW_PLANES_FOR_INTERSECTIONS,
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


def _coordinate_planes(x: float, y: float, z: float) -> tuple[Plane3D, Plane3D, Plane3D]:
    plane_x = plane_from_points(
        Point3D(x, 0.0, 0.0),
        Point3D(x, 1.0, 0.0),
        Point3D(x, 0.0, 1.0),
    )
    plane_y = plane_from_points(
        Point3D(0.0, y, 0.0),
        Point3D(0.0, y, 1.0),
        Point3D(1.0, y, 0.0),
    )
    plane_z = plane_from_points(
        Point3D(0.0, 0.0, z),
        Point3D(1.0, 0.0, z),
        Point3D(0.0, 1.0, z),
    )
    return plane_x, plane_y, plane_z


def _cube_planes() -> tuple[Plane3D, ...]:
    x_min, y_min, z_min = _coordinate_planes(-1.0, -1.0, -1.0)
    x_max, y_max, z_max = _coordinate_planes(1.0, 1.0, 1.0)
    return (x_min, x_max, y_min, y_max, z_min, z_max)


def _near_singular_planes(delta: float) -> tuple[Plane3D, Plane3D, Plane3D]:
    plane_x, plane_y, _ = _coordinate_planes(0.0, 0.0, 0.0)
    nearly_dependent = plane_from_points(
        Point3D(0.0, 0.0, 0.0),
        Point3D(1.0, -1.0, 0.0),
        Point3D(0.0, delta, -1.0),
    )
    return plane_x, plane_y, nearly_dependent


def _codes(result) -> tuple[str, ...]:
    return tuple(diagnostic.code for diagnostic in result.diagnostics)


def test_exactly_three_independent_planes_produce_one_candidate() -> None:
    plane_set = _plane_set(_coordinate_planes(10.0, 20.0, 30.0))

    result = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)

    assert result.examined_triplet_count == 1
    assert result.candidates[0].plane_indices == (0, 1, 2)
    assert result.candidates[0].point == Point3D(10.0, 20.0, 30.0)
    assert result.skipped_non_unique_triplet_count == 0
    assert result.failed_triplet_count == 0
    assert result.diagnostics == ()


def test_exactly_three_singular_planes_produce_no_candidate() -> None:
    x_zero, _, z_zero = _coordinate_planes(0.0, 0.0, 0.0)
    x_one, _, _ = _coordinate_planes(1.0, 0.0, 0.0)
    plane_set = _plane_set((x_zero, x_one, z_zero))

    result = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)

    assert result.candidates == ()
    assert result.examined_triplet_count == 1
    assert result.skipped_non_unique_triplet_count == 1
    assert result.failed_triplet_count == 0
    assert result.diagnostics == ()


def test_four_planes_examine_all_four_unordered_combinations() -> None:
    x_plane, y_plane, z_plane = _coordinate_planes(0.0, 0.0, 0.0)
    plane_set = _plane_set((x_plane, y_plane, z_plane, _coordinate_planes(1.0, 0.0, 0.0)[0]))

    result = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)

    assert result.examined_triplet_count == 4
    assert result.examined_triplet_count == (
        len(plane_set.planes) * (len(plane_set.planes) - 1) * (len(plane_set.planes) - 2) // 6
    )
    assert result.examined_triplet_count == len(result.candidates) + result.skipped_non_unique_triplet_count + result.failed_triplet_count


def test_six_plane_cube_has_eight_vertices_and_twelve_singular_triplets() -> None:
    plane_set = _plane_set(_cube_planes())

    result = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)

    assert result.examined_triplet_count == 20
    assert len(result.candidates) == 8
    assert result.skipped_non_unique_triplet_count == 12
    assert result.failed_triplet_count == 0
    assert result.diagnostics == ()
    assert result.examined_triplet_count == len(result.candidates) + result.skipped_non_unique_triplet_count
    assert all(
        all(math.isfinite(value) for value in (candidate.point.x, candidate.point.y, candidate.point.z))
        for candidate in result.candidates
    )


def test_combination_order_is_source_index_order() -> None:
    plane_set = _plane_set(_cube_planes())

    result = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)

    assert [candidate.plane_indices for candidate in result.candidates] == [
        (0, 2, 4),
        (0, 2, 5),
        (0, 3, 4),
        (0, 3, 5),
        (1, 2, 4),
        (1, 2, 5),
        (1, 3, 4),
        (1, 3, 5),
    ]


def test_candidate_keeps_original_planes_indices_and_solid_provenance() -> None:
    planes = _coordinate_planes(1.0, 2.0, 3.0)
    plane_set = _plane_set(planes, solid_id=None)

    result = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)

    candidate = result.candidates[0]
    assert candidate.solid_ref is plane_set.solid_ref
    assert candidate.solid_ref.object_id is None
    assert candidate.planes == plane_set.planes
    assert all(candidate.planes[index].plane is planes[index] for index in range(3))
    assert all(candidate.planes[index].source_ref is plane_set.planes[index].source_ref for index in range(3))


def test_missing_side_ids_are_preserved() -> None:
    plane_set = _plane_set(_coordinate_planes(0.0, 0.0, 0.0), side_ids=(None, None, None))

    result = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)

    assert result.candidates[0].plane_indices == (0, 1, 2)
    assert [entry.side.side_id for entry in result.candidates[0].planes] == [None, None, None]
    assert [entry.source_ref.object_id for entry in result.candidates[0].planes] == [None, None, None]


def test_duplicate_side_ids_and_occurrences_remain_distinct() -> None:
    plane_set = _plane_set(
        _coordinate_planes(0.0, 0.0, 0.0),
        side_ids=("same-side", "same-side", "same-side"),
        side_occurrences=(0, 1, 2),
    )

    result = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)

    assert [entry.source_ref.occurrence for entry in result.candidates[0].planes] == [0, 1, 2]
    assert [entry.side.side_id for entry in result.candidates[0].planes] == [
        "same-side",
        "same-side",
        "same-side",
    ]


@pytest.mark.parametrize("plane_count", (0, 1, 2))
def test_fewer_than_three_planes_return_one_stable_diagnostic(plane_count: int) -> None:
    plane_set = _plane_set(_coordinate_planes(0.0, 0.0, 0.0)[:plane_count])

    result = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)

    assert result.candidates == ()
    assert result.examined_triplet_count == 0
    assert result.skipped_non_unique_triplet_count == 0
    assert result.failed_triplet_count == 0
    assert _codes(result) == (VMF_GEOMETRY_SOLID_TOO_FEW_PLANES_FOR_INTERSECTIONS,)


@pytest.mark.parametrize("epsilon", (-1.0, math.nan, math.inf, -math.inf))
def test_invalid_epsilon_is_validated_once_before_enumeration(epsilon: float) -> None:
    plane_set = _plane_set((*_coordinate_planes(0.0, 0.0, 0.0), _cube_planes()[1]))

    result = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=epsilon)

    assert result.candidates == ()
    assert result.examined_triplet_count == 0
    assert result.skipped_non_unique_triplet_count == 0
    assert result.failed_triplet_count == 0
    assert _codes(result) == (VMF_GEOMETRY_INTERSECTION_EPSILON_INVALID,)


def test_expected_non_unique_triplets_are_skipped_without_repeated_diagnostics() -> None:
    x_zero, _, z_zero = _coordinate_planes(0.0, 0.0, 0.0)
    x_one, _, _ = _coordinate_planes(1.0, 0.0, 0.0)
    plane_set = _plane_set((x_zero, x_one, z_zero, _coordinate_planes(0.0, 1.0, 0.0)[1]))

    result = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)

    assert result.skipped_non_unique_triplet_count > 0
    assert VMF_GEOMETRY_PLANES_NO_UNIQUE_INTERSECTION not in _codes(result)
    assert result.failed_triplet_count == 0


def test_actual_nonfinite_errors_are_aggregated_and_counted_as_failures() -> None:
    x_plane, y_plane, z_plane = _coordinate_planes(0.0, 0.0, 0.0)
    nonfinite = Plane3D(
        point_a=Point3D(math.nan, 0.0, 0.0),
        point_b=Point3D(0.0, 1.0, 0.0),
        point_c=Point3D(0.0, 0.0, 1.0),
        normal=Vector3D(1.0, 0.0, 0.0),
        distance=0.0,
    )
    plane_set = _plane_set((nonfinite, x_plane, y_plane, z_plane))

    result = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)

    assert result.examined_triplet_count == 4
    assert len(result.candidates) == 1
    assert result.failed_triplet_count == 3
    assert result.skipped_non_unique_triplet_count == 0
    assert _codes(result) == (VMF_GEOMETRY_INTERSECTION_NONFINITE,) * 3
    assert result.examined_triplet_count == len(result.candidates) + result.failed_triplet_count


def test_near_singular_policy_follows_explicit_epsilon() -> None:
    x_plane, y_plane, nearly_dependent = _near_singular_planes(1e-8)
    plane_set = _plane_set((x_plane, y_plane, nearly_dependent, _coordinate_planes(0.0, 0.0, 1.0)[2]))

    rejected = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=1e-8)
    accepted = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=1e-10)

    assert rejected.examined_triplet_count == accepted.examined_triplet_count == 4
    assert rejected.skipped_non_unique_triplet_count == 1
    assert len(rejected.candidates) == 3
    assert accepted.skipped_non_unique_triplet_count == 0
    assert len(accepted.candidates) == 4
    assert set(candidate.plane_indices for candidate in rejected.candidates) == {
        candidate.plane_indices for candidate in accepted.candidates
        if candidate.plane_indices != (0, 1, 2)
    }
    assert rejected.diagnostics == accepted.diagnostics == ()


def test_equal_candidate_positions_are_retained_without_deduplication() -> None:
    x_plane, y_plane, z_plane = _coordinate_planes(0.0, 0.0, 0.0)
    plane_set = _plane_set((x_plane, x_plane, y_plane, z_plane))

    result = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)

    assert len(result.candidates) == 2
    assert [candidate.plane_indices for candidate in result.candidates] == [(0, 2, 3), (1, 2, 3)]
    assert result.candidates[0].point == result.candidates[1].point == Point3D(0.0, 0.0, 0.0)
    assert result.skipped_non_unique_triplet_count == 2


def test_no_containment_or_inside_outside_filter_is_applied() -> None:
    x_zero, y_zero, z_zero = _coordinate_planes(0.0, 0.0, 0.0)
    x_ten, _, _ = _coordinate_planes(10.0, 0.0, 0.0)
    plane_set = _plane_set((x_zero, x_ten, y_zero, z_zero))

    result = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)

    assert {candidate.point for candidate in result.candidates} == {
        Point3D(0.0, 0.0, 0.0),
        Point3D(10.0, 0.0, 0.0),
    }


def test_result_and_candidate_models_are_immutable() -> None:
    plane_set = _plane_set(_coordinate_planes(0.0, 0.0, 0.0))
    result = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)

    with pytest.raises(FrozenInstanceError):
        result.candidates = ()
    with pytest.raises(FrozenInstanceError):
        result.candidates[0].point = Point3D(1.0, 1.0, 1.0)


def test_repeated_enumeration_is_equal_and_does_not_change_input() -> None:
    plane_set = _plane_set(_cube_planes())
    before = plane_set

    first = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)
    second = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)

    assert first == second
    assert plane_set == before
