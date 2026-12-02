"""PHA-C3A tests for deterministic three-plane intersections."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import pytest

from core.imported_map import (
    Plane3D,
    Point3D,
    Vector3D,
    VMF_GEOMETRY_INTERSECTION_EPSILON_INVALID,
    VMF_GEOMETRY_INTERSECTION_NONFINITE,
    VMF_GEOMETRY_PLANES_NO_UNIQUE_INTERSECTION,
    intersect_three_planes,
    plane_from_points,
)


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


def _non_axis_aligned_planes() -> tuple[Plane3D, Plane3D, Plane3D]:
    first = plane_from_points(
        Point3D(6.0, 0.0, 0.0),
        Point3D(0.0, 6.0, 0.0),
        Point3D(0.0, 0.0, 6.0),
    )
    second = plane_from_points(
        Point3D(2.0, 0.0, 0.0),
        Point3D(0.0, 0.0, 2.0),
        Point3D(0.0, -2.0, 0.0),
    )
    third = plane_from_points(
        Point3D(0.0, 1.0, 0.0),
        Point3D(1.0, -1.0, 0.0),
        Point3D(0.0, 0.0, -1.0),
    )
    return first, second, third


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


def _assert_point(result, expected: Point3D) -> None:
    assert result.diagnostics == ()
    assert result.point is not None
    assert result.point.x == pytest.approx(expected.x)
    assert result.point.y == pytest.approx(expected.y)
    assert result.point.z == pytest.approx(expected.z)
    assert all(math.isfinite(value) for value in (result.point.x, result.point.y, result.point.z))


def _assert_satisfies(point: Point3D, plane: Plane3D) -> None:
    actual = (
        plane.normal.x * point.x
        + plane.normal.y * point.y
        + plane.normal.z * point.z
    )
    assert actual == pytest.approx(plane.distance)


def test_three_orthogonal_origin_planes_intersect_at_origin() -> None:
    planes = _coordinate_planes(0.0, 0.0, 0.0)

    result = intersect_three_planes(*planes, determinant_epsilon=0.0)

    _assert_point(result, Point3D(0.0, 0.0, 0.0))
    assert result.determinant == pytest.approx(1.0)


def test_coordinate_planes_intersect_at_10_20_30() -> None:
    planes = _coordinate_planes(10.0, 20.0, 30.0)

    result = intersect_three_planes(*planes, determinant_epsilon=0.0)

    _assert_point(result, Point3D(10.0, 20.0, 30.0))


def test_negative_distances_are_supported() -> None:
    planes = _coordinate_planes(-10.0, -20.0, -30.0)

    result = intersect_three_planes(*planes, determinant_epsilon=0.0)

    _assert_point(result, Point3D(-10.0, -20.0, -30.0))


def test_non_axis_aligned_planes_intersect_at_known_point() -> None:
    planes = _non_axis_aligned_planes()

    result = intersect_three_planes(*planes, determinant_epsilon=0.0)

    _assert_point(result, Point3D(1.0, 2.0, 3.0))


def test_decimal_intersection_is_deterministic() -> None:
    planes = _coordinate_planes(1.25, -2.5, 3.75)

    result = intersect_three_planes(*planes, determinant_epsilon=0.0)

    _assert_point(result, Point3D(1.25, -2.5, 3.75))


def test_result_satisfies_all_three_plane_equations() -> None:
    planes = _non_axis_aligned_planes()
    result = intersect_three_planes(*planes, determinant_epsilon=0.0)

    assert result.point is not None
    for plane in planes:
        _assert_satisfies(result.point, plane)


def test_repeated_calls_produce_equal_results() -> None:
    planes = _non_axis_aligned_planes()

    first = intersect_three_planes(*planes, determinant_epsilon=1e-12)
    second = intersect_three_planes(*planes, determinant_epsilon=1e-12)

    assert first == second


def test_cyclic_permutations_preserve_point_and_determinant() -> None:
    plane_a, plane_b, plane_c = _non_axis_aligned_planes()
    first = intersect_three_planes(plane_a, plane_b, plane_c, determinant_epsilon=0.0)
    second = intersect_three_planes(plane_b, plane_c, plane_a, determinant_epsilon=0.0)
    third = intersect_three_planes(plane_c, plane_a, plane_b, determinant_epsilon=0.0)

    _assert_point(first, Point3D(1.0, 2.0, 3.0))
    _assert_point(second, Point3D(1.0, 2.0, 3.0))
    _assert_point(third, Point3D(1.0, 2.0, 3.0))
    assert second.determinant == pytest.approx(first.determinant)
    assert third.determinant == pytest.approx(first.determinant)


def test_odd_permutation_preserves_point_and_reverses_determinant_sign() -> None:
    plane_a, plane_b, plane_c = _non_axis_aligned_planes()
    first = intersect_three_planes(plane_a, plane_b, plane_c, determinant_epsilon=0.0)
    odd = intersect_three_planes(plane_a, plane_c, plane_b, determinant_epsilon=0.0)

    _assert_point(odd, Point3D(1.0, 2.0, 3.0))
    assert odd.determinant == pytest.approx(-first.determinant)


def test_two_parallel_planes_have_no_unique_intersection() -> None:
    x_zero, y_zero, z_zero = _coordinate_planes(0.0, 0.0, 0.0)
    x_one, _, _ = _coordinate_planes(1.0, 0.0, 0.0)

    result = intersect_three_planes(x_zero, x_one, z_zero, determinant_epsilon=0.0)

    assert result.point is None
    assert result.determinant == pytest.approx(0.0)
    assert _codes(result) == (VMF_GEOMETRY_PLANES_NO_UNIQUE_INTERSECTION,)
    assert y_zero.normal == Vector3D(0.0, 1.0, 0.0)


def test_three_parallel_planes_have_no_unique_intersection() -> None:
    x_zero, _, _ = _coordinate_planes(0.0, 0.0, 0.0)
    x_one, _, _ = _coordinate_planes(1.0, 0.0, 0.0)
    x_two, _, _ = _coordinate_planes(2.0, 0.0, 0.0)

    result = intersect_three_planes(x_zero, x_one, x_two, determinant_epsilon=0.0)

    assert result.point is None
    assert _codes(result) == (VMF_GEOMETRY_PLANES_NO_UNIQUE_INTERSECTION,)


def test_duplicate_planes_have_no_unique_intersection() -> None:
    plane_x, plane_y, _ = _coordinate_planes(0.0, 0.0, 0.0)

    result = intersect_three_planes(plane_x, plane_x, plane_y, determinant_epsilon=0.0)

    assert result.point is None
    assert _codes(result) == (VMF_GEOMETRY_PLANES_NO_UNIQUE_INTERSECTION,)


def test_three_planes_sharing_a_line_have_no_unique_intersection() -> None:
    plane_x = plane_from_points(
        Point3D(0.0, 0.0, 0.0),
        Point3D(0.0, 1.0, 0.0),
        Point3D(0.0, 0.0, 1.0),
    )
    plane_y = plane_from_points(
        Point3D(0.0, 0.0, 0.0),
        Point3D(1.0, 0.0, 0.0),
        Point3D(0.0, 0.0, 1.0),
    )
    plane_diagonal = plane_from_points(
        Point3D(0.0, 0.0, 0.0),
        Point3D(1.0, -1.0, 0.0),
        Point3D(0.0, 0.0, 1.0),
    )

    result = intersect_three_planes(plane_x, plane_y, plane_diagonal, determinant_epsilon=0.0)

    assert result.point is None
    assert _codes(result) == (VMF_GEOMETRY_PLANES_NO_UNIQUE_INTERSECTION,)


def test_near_singular_triple_fails_inside_configured_epsilon() -> None:
    planes = _near_singular_planes(1e-8)

    result = intersect_three_planes(*planes, determinant_epsilon=1e-8)

    assert result.point is None
    assert abs(result.determinant) <= 1e-8
    assert _codes(result) == (VMF_GEOMETRY_PLANES_NO_UNIQUE_INTERSECTION,)


def test_near_singular_triple_succeeds_with_smaller_epsilon() -> None:
    planes = _near_singular_planes(1e-8)

    result = intersect_three_planes(*planes, determinant_epsilon=1e-10)

    _assert_point(result, Point3D(0.0, 0.0, 0.0))


def test_determinant_equal_to_epsilon_is_singular() -> None:
    planes = _coordinate_planes(10.0, 20.0, 30.0)

    result = intersect_three_planes(*planes, determinant_epsilon=1.0)

    assert result.point is None
    assert result.determinant == pytest.approx(1.0)
    assert _codes(result) == (VMF_GEOMETRY_PLANES_NO_UNIQUE_INTERSECTION,)


def test_zero_epsilon_uses_exact_singularity_behavior() -> None:
    planes = _coordinate_planes(10.0, 20.0, 30.0)

    result = intersect_three_planes(*planes, determinant_epsilon=0.0)

    _assert_point(result, Point3D(10.0, 20.0, 30.0))


@pytest.mark.parametrize("epsilon", (-1.0, math.nan, math.inf, -math.inf))
def test_invalid_epsilon_returns_stable_diagnostic(epsilon: float) -> None:
    planes = _coordinate_planes(0.0, 0.0, 0.0)

    result = intersect_three_planes(*planes, determinant_epsilon=epsilon)

    assert result.point is None
    assert _codes(result) == (VMF_GEOMETRY_INTERSECTION_EPSILON_INVALID,)


def test_nonfinite_plane_input_returns_diagnostic_and_no_point() -> None:
    finite = _coordinate_planes(0.0, 0.0, 0.0)
    nonfinite = Plane3D(
        point_a=Point3D(math.nan, 0.0, 0.0),
        point_b=Point3D(0.0, 1.0, 0.0),
        point_c=Point3D(0.0, 0.0, 1.0),
        normal=Vector3D(1.0, 0.0, 0.0),
        distance=0.0,
    )

    result = intersect_three_planes(nonfinite, finite[1], finite[2], determinant_epsilon=0.0)

    assert result.point is None
    assert _codes(result) == (VMF_GEOMETRY_INTERSECTION_NONFINITE,)


def test_plane_inputs_remain_unchanged() -> None:
    planes = _non_axis_aligned_planes()
    before = planes

    result = intersect_three_planes(*planes, determinant_epsilon=0.0)

    assert result.point is not None
    assert planes == before


def test_intersection_result_is_immutable() -> None:
    planes = _coordinate_planes(0.0, 0.0, 0.0)
    result = intersect_three_planes(*planes, determinant_epsilon=0.0)

    with pytest.raises(FrozenInstanceError):
        result.point = None  # type: ignore[misc]
