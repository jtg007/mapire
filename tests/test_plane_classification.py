"""PHA-C3C tests for deterministic point-to-plane classification."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import pytest

from core.imported_map import (
    ImportSeverity,
    Plane3D,
    Point3D,
    PointPlaneRelation,
    Vector3D,
    VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID,
    VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE,
    classify_point_against_plane,
    plane_from_points,
    signed_distance_to_plane,
)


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


def _non_axis_aligned_plane() -> Plane3D:
    return plane_from_points(
        Point3D(6.0, 0.0, 0.0),
        Point3D(0.0, 6.0, 0.0),
        Point3D(0.0, 0.0, 6.0),
    )


def _raw_plane(
    *,
    normal: Vector3D = Vector3D(1.0, 0.0, 0.0),
    distance: float = 0.0,
) -> Plane3D:
    return Plane3D(
        point_a=Point3D(0.0, 0.0, 0.0),
        point_b=Point3D(0.0, 1.0, 0.0),
        point_c=Point3D(0.0, 0.0, 1.0),
        normal=normal,
        distance=distance,
    )


def _codes(result) -> tuple[str, ...]:
    return tuple(diagnostic.code for diagnostic in result.diagnostics)


def _assert_nonfinite_classification(result) -> None:
    assert result.relation is None
    assert result.signed_distance is None
    assert _codes(result) == (VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE,)
    assert result.diagnostics[0].severity is ImportSeverity.ERROR


def test_origin_plane_point_is_on_plane() -> None:
    result = classify_point_against_plane(
        Point3D(0.0, 3.0, -4.0),
        _plane_x(0.0),
        epsilon=0.0,
    )

    assert result.relation is PointPlaneRelation.ON_PLANE
    assert result.signed_distance == pytest.approx(0.0)
    assert result.diagnostics == ()


def test_positive_side_is_classified_positive() -> None:
    result = classify_point_against_plane(
        Point3D(2.0, 0.0, 0.0),
        _plane_x(0.0),
        epsilon=0.0,
    )

    assert result.relation is PointPlaneRelation.POSITIVE
    assert result.signed_distance == pytest.approx(2.0)
    assert result.diagnostics == ()


def test_negative_side_is_classified_negative() -> None:
    result = classify_point_against_plane(
        Point3D(-2.0, 0.0, 0.0),
        _plane_x(0.0),
        epsilon=0.0,
    )

    assert result.relation is PointPlaneRelation.NEGATIVE
    assert result.signed_distance == pytest.approx(-2.0)
    assert result.diagnostics == ()


def test_non_origin_x10_plane_has_expected_classification_and_distance() -> None:
    result = classify_point_against_plane(
        Point3D(12.5, 4.0, -8.0),
        _plane_x(10.0),
        epsilon=0.0,
    )

    assert result.relation is PointPlaneRelation.POSITIVE
    assert result.signed_distance == pytest.approx(2.5)


def test_negative_plane_distance_is_supported() -> None:
    result = classify_point_against_plane(
        Point3D(-11.0, 0.0, 0.0),
        _plane_x(-10.0),
        epsilon=0.0,
    )

    assert result.relation is PointPlaneRelation.NEGATIVE
    assert result.signed_distance == pytest.approx(-1.0)


def test_non_axis_aligned_plane_is_classified_by_its_oriented_equation() -> None:
    plane = _non_axis_aligned_plane()

    result = classify_point_against_plane(
        Point3D(7.0, 7.0, 7.0),
        plane,
        epsilon=0.0,
    )

    assert result.relation is PointPlaneRelation.POSITIVE
    assert result.signed_distance == pytest.approx(5.0 * math.sqrt(3.0))


def test_decimal_coordinates_produce_expected_signed_distance_magnitude() -> None:
    point = Point3D(1.25, -2.5, 3.75)
    plane = _plane_z(1.25)

    distance = signed_distance_to_plane(point, plane)

    assert distance == pytest.approx(2.5)


@pytest.mark.parametrize(
    ("coordinate", "relation"),
    (
        (-2.0, PointPlaneRelation.NEGATIVE),
        (0.0, PointPlaneRelation.ON_PLANE),
        (2.0, PointPlaneRelation.POSITIVE),
    ),
)
def test_relation_matches_signed_distance_sign(
    coordinate: float,
    relation: PointPlaneRelation,
) -> None:
    result = classify_point_against_plane(
        Point3D(coordinate, 0.0, 0.0),
        _plane_x(0.0),
        epsilon=0.0,
    )

    assert result.relation is relation
    assert result.signed_distance == pytest.approx(coordinate)


def test_positive_epsilon_boundary_is_on_plane() -> None:
    result = classify_point_against_plane(
        Point3D(0.25, 0.0, 0.0),
        _plane_x(0.0),
        epsilon=0.25,
    )

    assert result.relation is PointPlaneRelation.ON_PLANE


def test_negative_epsilon_boundary_is_on_plane() -> None:
    result = classify_point_against_plane(
        Point3D(-0.25, 0.0, 0.0),
        _plane_x(0.0),
        epsilon=0.25,
    )

    assert result.relation is PointPlaneRelation.ON_PLANE


def test_distance_slightly_above_epsilon_is_positive() -> None:
    result = classify_point_against_plane(
        Point3D(0.250001, 0.0, 0.0),
        _plane_x(0.0),
        epsilon=0.25,
    )

    assert result.relation is PointPlaneRelation.POSITIVE


def test_distance_slightly_below_negative_epsilon_is_negative() -> None:
    result = classify_point_against_plane(
        Point3D(-0.250001, 0.0, 0.0),
        _plane_x(0.0),
        epsilon=0.25,
    )

    assert result.relation is PointPlaneRelation.NEGATIVE


def test_zero_epsilon_performs_exact_comparison() -> None:
    result = classify_point_against_plane(
        Point3D(1e-12, 0.0, 0.0),
        _plane_x(0.0),
        epsilon=0.0,
    )

    assert result.relation is PointPlaneRelation.POSITIVE
    assert result.signed_distance == pytest.approx(1e-12)


@pytest.mark.parametrize("epsilon", (-1.0, math.nan, math.inf, -math.inf))
def test_invalid_epsilon_returns_one_stable_diagnostic(epsilon: float) -> None:
    result = classify_point_against_plane(
        Point3D(1.0, 0.0, 0.0),
        _plane_x(0.0),
        epsilon=epsilon,
    )

    assert result.relation is None
    assert result.signed_distance is None
    assert _codes(result) == (VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID,)
    assert len(result.diagnostics) == 1


def test_nonfinite_point_is_rejected_without_relation() -> None:
    result = classify_point_against_plane(
        Point3D(math.nan, 0.0, 0.0),
        _plane_x(0.0),
        epsilon=0.0,
    )

    _assert_nonfinite_classification(result)


def test_nonfinite_plane_normal_is_rejected_without_relation() -> None:
    result = classify_point_against_plane(
        Point3D(1.0, 0.0, 0.0),
        _raw_plane(normal=Vector3D(math.nan, 0.0, 0.0)),
        epsilon=0.0,
    )

    _assert_nonfinite_classification(result)


def test_nonfinite_plane_distance_is_rejected_without_relation() -> None:
    result = classify_point_against_plane(
        Point3D(1.0, 0.0, 0.0),
        _raw_plane(distance=math.inf),
        epsilon=0.0,
    )

    _assert_nonfinite_classification(result)


def test_raw_signed_distance_raises_narrow_value_error_for_nonfinite_input() -> None:
    with pytest.raises(ValueError, match="finite"):
        signed_distance_to_plane(Point3D(math.nan, 0.0, 0.0), _plane_x(0.0))


def test_repeated_calls_produce_equal_results() -> None:
    point = Point3D(1.25, -2.5, 3.75)
    plane = _non_axis_aligned_plane()

    first = classify_point_against_plane(point, plane, epsilon=1e-9)
    second = classify_point_against_plane(point, plane, epsilon=1e-9)

    assert first == second


def test_reversing_plane_orientation_reverses_positive_and_negative() -> None:
    plane = _plane_x(10.0)
    reversed_plane = Plane3D(
        point_a=plane.point_a,
        point_b=plane.point_b,
        point_c=plane.point_c,
        normal=Vector3D(-plane.normal.x, -plane.normal.y, -plane.normal.z),
        distance=-plane.distance,
    )

    original = classify_point_against_plane(Point3D(12.0, 0.0, 0.0), plane, epsilon=0.0)
    reversed_result = classify_point_against_plane(
        Point3D(12.0, 0.0, 0.0),
        reversed_plane,
        epsilon=0.0,
    )

    assert original.relation is PointPlaneRelation.POSITIVE
    assert reversed_result.relation is PointPlaneRelation.NEGATIVE
    assert reversed_result.signed_distance == pytest.approx(-original.signed_distance)


def test_reversing_plane_orientation_preserves_on_plane() -> None:
    plane = _plane_x(10.0)
    reversed_plane = Plane3D(
        point_a=plane.point_a,
        point_b=plane.point_b,
        point_c=plane.point_c,
        normal=Vector3D(-plane.normal.x, -plane.normal.y, -plane.normal.z),
        distance=-plane.distance,
    )

    original = classify_point_against_plane(Point3D(10.0, 0.0, 0.0), plane, epsilon=0.0)
    reversed_result = classify_point_against_plane(
        Point3D(10.0, 0.0, 0.0),
        reversed_plane,
        epsilon=0.0,
    )

    assert original.relation is PointPlaneRelation.ON_PLANE
    assert reversed_result.relation is PointPlaneRelation.ON_PLANE
    assert original.signed_distance == reversed_result.signed_distance == pytest.approx(0.0)


def test_point_and_plane_remain_unchanged() -> None:
    point = Point3D(2.0, 3.0, 4.0)
    plane = _non_axis_aligned_plane()
    before_point = point
    before_plane = plane

    classify_point_against_plane(point, plane, epsilon=0.0)

    assert point is before_point
    assert plane is before_plane
    assert point == Point3D(2.0, 3.0, 4.0)
    assert plane == before_plane


def test_classification_result_is_immutable() -> None:
    result = classify_point_against_plane(
        Point3D(1.0, 0.0, 0.0),
        _plane_x(0.0),
        epsilon=0.0,
    )

    with pytest.raises(FrozenInstanceError):
        result.relation = PointPlaneRelation.NEGATIVE
