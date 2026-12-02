"""Immutable, parser-independent three-dimensional geometry primitives."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from .diagnostics import GeometryDiagnostic, ImportSeverity


@dataclass(frozen=True)
class Point3D:
    """A point in three-dimensional world space."""

    x: float
    y: float
    z: float


@dataclass(frozen=True)
class Vector3D:
    """A three-dimensional direction or displacement."""

    x: float
    y: float
    z: float


class DegeneratePlaneError(ValueError):
    """Raised when three points do not define a plane."""


@dataclass(frozen=True)
class Plane3D:
    """An oriented plane derived from three ordered source points.

    The canonical equation is ``normal · point = distance``.  The normal is
    normalized and its orientation is determined directly by the point order:
    ``normalize((point_b - point_a) × (point_c - point_a))``.
    """

    point_a: Point3D
    point_b: Point3D
    point_c: Point3D
    normal: Vector3D
    distance: float

    @classmethod
    def from_points(
        cls,
        point_a: Point3D,
        point_b: Point3D,
        point_c: Point3D,
    ) -> "Plane3D":
        """Construct an oriented plane from three ordered points.

        Degeneracy is tested exactly: the cross product must not be the zero
        vector.  No implicit geometric tolerance is used.
        """

        first = Vector3D(
            point_b.x - point_a.x,
            point_b.y - point_a.y,
            point_b.z - point_a.z,
        )
        second = Vector3D(
            point_c.x - point_a.x,
            point_c.y - point_a.y,
            point_c.z - point_a.z,
        )
        cross = Vector3D(
            first.y * second.z - first.z * second.y,
            first.z * second.x - first.x * second.z,
            first.x * second.y - first.y * second.x,
        )
        length = math.sqrt(cross.x * cross.x + cross.y * cross.y + cross.z * cross.z)
        if length == 0.0:
            raise DegeneratePlaneError("three points do not define a plane")

        normal = Vector3D(cross.x / length, cross.y / length, cross.z / length)
        distance = (
            normal.x * point_a.x
            + normal.y * point_a.y
            + normal.z * point_a.z
        )
        return cls(
            point_a=point_a,
            point_b=point_b,
            point_c=point_c,
            normal=normal,
            distance=distance,
        )


def plane_from_points(
    point_a: Point3D,
    point_b: Point3D,
    point_c: Point3D,
) -> Plane3D:
    """Return :class:`Plane3D.from_points` as a function-level API."""

    return Plane3D.from_points(point_a, point_b, point_c)


VMF_GEOMETRY_PLANES_NO_UNIQUE_INTERSECTION = "VMF_GEOMETRY_PLANES_NO_UNIQUE_INTERSECTION"
VMF_GEOMETRY_INTERSECTION_NONFINITE = "VMF_GEOMETRY_INTERSECTION_NONFINITE"
VMF_GEOMETRY_INTERSECTION_EPSILON_INVALID = "VMF_GEOMETRY_INTERSECTION_EPSILON_INVALID"
VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID = (
    "VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID"
)
VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE = "VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE"


@dataclass(frozen=True)
class PlaneIntersectionResult:
    """The result of intersecting exactly three oriented planes."""

    point: Point3D | None
    determinant: float
    diagnostics: tuple[GeometryDiagnostic, ...]


class PointPlaneRelation(str, Enum):
    """The signed side of one point relative to one oriented plane."""

    NEGATIVE = "negative"
    ON_PLANE = "on_plane"
    POSITIVE = "positive"


@dataclass(frozen=True)
class PointPlaneClassificationResult:
    """A point-to-plane relation, signed distance, and any diagnostic."""

    relation: PointPlaneRelation | None
    signed_distance: float | None
    diagnostics: tuple[GeometryDiagnostic, ...]


def _intersection_error(
    code: str,
    message: str,
    determinant: float,
) -> PlaneIntersectionResult:
    return PlaneIntersectionResult(
        point=None,
        determinant=determinant,
        diagnostics=(
            GeometryDiagnostic(
                code=code,
                severity=ImportSeverity.ERROR,
                message=message,
                source_ref=None,
            ),
        ),
    )


def _plane_values_are_finite(plane: Plane3D) -> bool:
    values = (
        plane.point_a.x,
        plane.point_a.y,
        plane.point_a.z,
        plane.point_b.x,
        plane.point_b.y,
        plane.point_b.z,
        plane.point_c.x,
        plane.point_c.y,
        plane.point_c.z,
        plane.normal.x,
        plane.normal.y,
        plane.normal.z,
        plane.distance,
    )
    return all(math.isfinite(value) for value in values)


def _cross(left: Vector3D, right: Vector3D) -> Vector3D:
    return Vector3D(
        left.y * right.z - left.z * right.y,
        left.z * right.x - left.x * right.z,
        left.x * right.y - left.y * right.x,
    )


def _dot(left: Vector3D, right: Vector3D) -> float:
    return left.x * right.x + left.y * right.y + left.z * right.z


def _valid_epsilon(value: float) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        epsilon = float(value)
    except (TypeError, ValueError):
        return None
    if epsilon < 0.0 or not math.isfinite(epsilon):
        return None
    return epsilon


def _point_values_are_finite(point: Point3D) -> bool:
    try:
        return all(math.isfinite(value) for value in (point.x, point.y, point.z))
    except (AttributeError, TypeError, ValueError):
        return False


def _point_plane_values_are_finite(point: Point3D, plane: Plane3D) -> bool:
    if not _point_values_are_finite(point):
        return False
    try:
        values = (
            plane.point_a.x,
            plane.point_a.y,
            plane.point_a.z,
            plane.point_b.x,
            plane.point_b.y,
            plane.point_b.z,
            plane.point_c.x,
            plane.point_c.y,
            plane.point_c.z,
            plane.normal.x,
            plane.normal.y,
            plane.normal.z,
            plane.distance,
        )
        return all(math.isfinite(value) for value in values)
    except (AttributeError, TypeError, ValueError):
        return False


def signed_distance_to_plane(point: Point3D, plane: Plane3D) -> float:
    """Return ``normal · point - distance`` for an oriented plane.

    This raw mathematical primitive requires finite point and plane values.
    It raises ``ValueError`` for non-finite or malformed numeric inputs; the
    structured :func:`classify_point_against_plane` API reports the same case
    as a geometry diagnostic.
    """

    if not _point_plane_values_are_finite(point, plane):
        raise ValueError("point and plane values must contain only finite numbers")

    try:
        result = (
            plane.normal.x * point.x
            + plane.normal.y * point.y
            + plane.normal.z * point.z
            - plane.distance
        )
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("signed point-to-plane distance must be numeric") from error
    if not math.isfinite(result):
        raise ValueError("signed point-to-plane distance must be finite")
    return result


def _classification_error(
    code: str,
    message: str,
) -> PointPlaneClassificationResult:
    return PointPlaneClassificationResult(
        relation=None,
        signed_distance=None,
        diagnostics=(
            GeometryDiagnostic(
                code=code,
                severity=ImportSeverity.ERROR,
                message=message,
                source_ref=None,
            ),
        ),
    )


def classify_point_against_plane(
    point: Point3D,
    plane: Plane3D,
    *,
    epsilon: float,
) -> PointPlaneClassificationResult:
    """Classify one point by signed distance to one oriented plane.

    The explicit epsilon policy is inclusive at both boundaries: distances
    with ``abs(distance) <= epsilon`` are ``ON_PLANE``.  Plane orientation is
    preserved, so ``NEGATIVE`` and ``POSITIVE`` are geometric side labels and
    do not mean inside or outside a solid.
    """

    valid_epsilon = _valid_epsilon(epsilon)
    if valid_epsilon is None:
        return _classification_error(
            VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID,
            "epsilon must be a finite non-negative number",
        )

    if not _point_plane_values_are_finite(point, plane):
        return _classification_error(
            VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE,
            "point and plane values must contain only finite numbers",
        )

    try:
        signed_distance = signed_distance_to_plane(point, plane)
    except ValueError:
        return _classification_error(
            VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE,
            "signed point-to-plane distance must be finite",
        )

    if signed_distance < -valid_epsilon:
        relation = PointPlaneRelation.NEGATIVE
    elif signed_distance > valid_epsilon:
        relation = PointPlaneRelation.POSITIVE
    else:
        relation = PointPlaneRelation.ON_PLANE
    return PointPlaneClassificationResult(
        relation=relation,
        signed_distance=signed_distance,
        diagnostics=(),
    )


def intersect_three_planes(
    plane_a: Plane3D,
    plane_b: Plane3D,
    plane_c: Plane3D,
    *,
    determinant_epsilon: float,
) -> PlaneIntersectionResult:
    """Return the unique point shared by three planes, when one exists.

    For ``n · x = d``, the point is computed as
    ``(d1*(n2×n3) + d2*(n3×n1) + d3*(n1×n2)) / det``, where
    ``det = n1 · (n2×n3)``.  A determinant with ``abs(det) <=
    determinant_epsilon`` is treated as singular.
    """

    epsilon = _valid_epsilon(determinant_epsilon)
    if epsilon is None:
        return _intersection_error(
            VMF_GEOMETRY_INTERSECTION_EPSILON_INVALID,
            "determinant_epsilon must be a finite non-negative number",
            0.0,
        )

    if not all(_plane_values_are_finite(plane) for plane in (plane_a, plane_b, plane_c)):
        return _intersection_error(
            VMF_GEOMETRY_INTERSECTION_NONFINITE,
            "plane inputs must contain only finite values",
            float("nan"),
        )

    normal_a = plane_a.normal
    normal_b = plane_b.normal
    normal_c = plane_c.normal
    cross_bc = _cross(normal_b, normal_c)
    determinant = _dot(normal_a, cross_bc)
    if not math.isfinite(determinant):
        return _intersection_error(
            VMF_GEOMETRY_INTERSECTION_NONFINITE,
            "plane intersection calculation must be finite",
            determinant,
        )
    if abs(determinant) <= epsilon:
        return _intersection_error(
            VMF_GEOMETRY_PLANES_NO_UNIQUE_INTERSECTION,
            "three planes do not define one unique intersection point",
            determinant,
        )

    cross_ca = _cross(normal_c, normal_a)
    cross_ab = _cross(normal_a, normal_b)
    numerator = Vector3D(
        plane_a.distance * cross_bc.x
        + plane_b.distance * cross_ca.x
        + plane_c.distance * cross_ab.x,
        plane_a.distance * cross_bc.y
        + plane_b.distance * cross_ca.y
        + plane_c.distance * cross_ab.y,
        plane_a.distance * cross_bc.z
        + plane_b.distance * cross_ca.z
        + plane_c.distance * cross_ab.z,
    )
    point = Point3D(
        numerator.x / determinant,
        numerator.y / determinant,
        numerator.z / determinant,
    )
    if not all(math.isfinite(value) for value in (point.x, point.y, point.z)):
        return _intersection_error(
            VMF_GEOMETRY_INTERSECTION_NONFINITE,
            "plane intersection point must be finite",
            determinant,
        )
    return PlaneIntersectionResult(point=point, determinant=determinant, diagnostics=())


__all__ = [
    "DegeneratePlaneError",
    "PlaneIntersectionResult",
    "Plane3D",
    "PointPlaneClassificationResult",
    "PointPlaneRelation",
    "Point3D",
    "Vector3D",
    "VMF_GEOMETRY_INTERSECTION_EPSILON_INVALID",
    "VMF_GEOMETRY_INTERSECTION_NONFINITE",
    "VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID",
    "VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE",
    "VMF_GEOMETRY_PLANES_NO_UNIQUE_INTERSECTION",
    "classify_point_against_plane",
    "intersect_three_planes",
    "plane_from_points",
    "signed_distance_to_plane",
]
