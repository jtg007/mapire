"""Validation metrics for individual provisional imported-solid faces."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from .diagnostics import GeometryDiagnostic, ImportSeverity
from .geometry import _point_values_are_finite, _valid_epsilon
from .model import SourceRef
from .solid_geometry import (
    ImportedSolidFaceCandidate,
    ImportedSolidFaceCandidateBuildEntry,
    ImportedSolidFaceCandidateBuildResult,
    ImportedSolidPlaneIncidentVertexCandidate,
)


VMF_GEOMETRY_FACE_VALIDATION_EPSILON_INVALID = (
    "VMF_GEOMETRY_FACE_VALIDATION_EPSILON_INVALID"
)
VMF_GEOMETRY_FACE_CANDIDATE_DEGENERATE_AREA = (
    "VMF_GEOMETRY_FACE_CANDIDATE_DEGENERATE_AREA"
)
VMF_GEOMETRY_FACE_CANDIDATE_SELF_INTERSECTION = (
    "VMF_GEOMETRY_FACE_CANDIDATE_SELF_INTERSECTION"
)
VMF_GEOMETRY_FACE_CANDIDATE_NON_CONVEX = (
    "VMF_GEOMETRY_FACE_CANDIDATE_NON_CONVEX"
)


class ProvisionalFaceWinding(str, Enum):
    """Descriptive winding in the existing C4A plane-local coordinates."""

    CLOCKWISE = "clockwise"
    COUNTER_CLOCKWISE = "counter_clockwise"
    DEGENERATE = "degenerate"


class ProvisionalFaceValidationStatus(str, Enum):
    """Primary status for one available provisional face validation."""

    PASSED = "passed"
    DEGENERATE_AREA = "degenerate_area"
    SELF_INTERSECTING = "self_intersecting"
    NON_CONVEX = "non_convex"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class ImportedSolidFaceLocalVertex:
    """One existing C4A incident vertex in plane-local 2D coordinates."""

    ordered_index: int
    source_incident_vertex: ImportedSolidPlaneIncidentVertexCandidate
    u: float
    v: float


@dataclass(frozen=True)
class FaceEdgeIntersection:
    """A deterministic pair of non-adjacent cyclic edge indices."""

    first_edge_index: int
    second_edge_index: int


@dataclass(frozen=True)
class ImportedSolidFaceCandidateValidation:
    """Planar metrics and flags for one available provisional face candidate."""

    face_candidate: ImportedSolidFaceCandidate
    local_vertices: tuple[ImportedSolidFaceLocalVertex, ...]
    signed_area: float
    absolute_area: float
    winding: ProvisionalFaceWinding
    edge_intersections: tuple[FaceEdgeIntersection, ...]
    positive_turn_count: int
    negative_turn_count: int
    collinear_turn_count: int
    has_non_degenerate_area: bool
    has_self_intersection: bool
    is_convex: bool
    passes_provisional_polygon_checks: bool
    status: ProvisionalFaceValidationStatus


@dataclass(frozen=True)
class ImportedSolidFaceCandidateValidationEntry:
    """One source-ordered C4A entry and its optional validation."""

    plane_index: int
    source_build_entry: ImportedSolidFaceCandidateBuildEntry
    validation: ImportedSolidFaceCandidateValidation | None
    diagnostics: tuple[GeometryDiagnostic, ...]


@dataclass(frozen=True)
class ImportedSolidFaceCandidateValidationResult:
    """Complete C4B validation report for one C4A build result."""

    solid_ref: SourceRef
    source_build_result: ImportedSolidFaceCandidateBuildResult
    entries: tuple[ImportedSolidFaceCandidateValidationEntry, ...]
    validations: tuple[ImportedSolidFaceCandidateValidation, ...]
    plane_count: int
    available_face_candidate_count: int
    unavailable_face_candidate_count: int
    passed_face_candidate_count: int
    failed_face_candidate_count: int
    diagnostics: tuple[GeometryDiagnostic, ...]


def _face_validation_error(
    code: str,
    message: str,
    source_ref: SourceRef,
) -> GeometryDiagnostic:
    return GeometryDiagnostic(
        code=code,
        severity=ImportSeverity.ERROR,
        message=message,
        source_ref=source_ref,
    )


def _orient(
    first: tuple[float, float],
    second: tuple[float, float],
    point: tuple[float, float],
) -> float:
    return (
        (second[0] - first[0]) * (point[1] - first[1])
        - (second[1] - first[1]) * (point[0] - first[0])
    )


def _point_on_segment(
    point: tuple[float, float],
    first: tuple[float, float],
    second: tuple[float, float],
    epsilon: float,
) -> bool:
    if abs(_orient(first, second, point)) > epsilon:
        return False
    return (
        min(first[0], second[0]) - epsilon
        <= point[0]
        <= max(first[0], second[0]) + epsilon
        and min(first[1], second[1]) - epsilon
        <= point[1]
        <= max(first[1], second[1]) + epsilon
    )


def _segments_intersect(
    first: tuple[tuple[float, float], tuple[float, float]],
    second: tuple[tuple[float, float], tuple[float, float]],
    epsilon: float,
) -> bool:
    first_start, first_end = first
    second_start, second_end = second
    orientations = (
        _orient(first_start, first_end, second_start),
        _orient(first_start, first_end, second_end),
        _orient(second_start, second_end, first_start),
        _orient(second_start, second_end, first_end),
    )
    if (
        (orientations[0] > epsilon and orientations[1] < -epsilon
         or orientations[0] < -epsilon and orientations[1] > epsilon)
        and (
            orientations[2] > epsilon and orientations[3] < -epsilon
            or orientations[2] < -epsilon and orientations[3] > epsilon
        )
    ):
        return True

    return (
        _point_on_segment(second_start, first_start, first_end, epsilon)
        or _point_on_segment(second_end, first_start, first_end, epsilon)
        or _point_on_segment(first_start, second_start, second_end, epsilon)
        or _point_on_segment(first_end, second_start, second_end, epsilon)
    )


def _local_vertices(
    face_candidate: ImportedSolidFaceCandidate,
) -> tuple[ImportedSolidFaceLocalVertex, ...]:
    centroid = face_candidate.centroid
    basis_u = face_candidate.basis_u
    basis_v = face_candidate.basis_v
    if not _point_values_are_finite(centroid):
        raise ValueError("face candidate centroid must contain only finite values")
    try:
        basis_values = (
            basis_u.x,
            basis_u.y,
            basis_u.z,
            basis_v.x,
            basis_v.y,
            basis_v.z,
        )
        if not all(math.isfinite(value) for value in basis_values):
            raise ValueError("face candidate basis must contain only finite values")
    except (AttributeError, TypeError, ValueError) as error:
        if isinstance(error, ValueError) and str(error).startswith(
            "face candidate basis"
        ):
            raise
        raise ValueError("face candidate basis must contain only finite values") from error

    local_vertices = []
    for ordered_index, incident_vertex in enumerate(
        face_candidate.ordered_incident_vertices
    ):
        point = incident_vertex.vertex_candidate.point
        if not _point_values_are_finite(point):
            raise ValueError(
                "face candidate incident point must contain only finite values"
            )
        delta_x = point.x - centroid.x
        delta_y = point.y - centroid.y
        delta_z = point.z - centroid.z
        u = delta_x * basis_u.x + delta_y * basis_u.y + delta_z * basis_u.z
        v = delta_x * basis_v.x + delta_y * basis_v.y + delta_z * basis_v.z
        if not math.isfinite(u) or not math.isfinite(v):
            raise ValueError("face candidate local coordinates must be finite")
        local_vertices.append(
            ImportedSolidFaceLocalVertex(
                ordered_index=ordered_index,
                source_incident_vertex=incident_vertex,
                u=u,
                v=v,
            )
        )

    if face_candidate.vertex_count != len(local_vertices):
        raise ValueError(
            "face candidate vertex count does not match ordered incident vertices"
        )
    if len(local_vertices) < 3:
        raise ValueError(
            "available face candidate must have at least three incident vertices"
        )
    return tuple(local_vertices)


def _signed_area(local_vertices: tuple[ImportedSolidFaceLocalVertex, ...]) -> float:
    signed_double_area = 0.0
    for index, vertex in enumerate(local_vertices):
        next_vertex = local_vertices[(index + 1) % len(local_vertices)]
        signed_double_area += vertex.u * next_vertex.v - next_vertex.u * vertex.v
    signed_area = signed_double_area / 2.0
    if not math.isfinite(signed_area):
        raise ValueError("face candidate signed area must be finite")
    return signed_area


def _edge_intersections(
    local_vertices: tuple[ImportedSolidFaceLocalVertex, ...],
    epsilon: float,
) -> tuple[FaceEdgeIntersection, ...]:
    points = tuple((vertex.u, vertex.v) for vertex in local_vertices)
    edge_count = len(points)
    intersections = []
    for first_edge_index in range(edge_count):
        first_edge = (
            points[first_edge_index],
            points[(first_edge_index + 1) % edge_count],
        )
        for second_edge_index in range(first_edge_index + 1, edge_count):
            if (
                second_edge_index == (first_edge_index + 1) % edge_count
                or first_edge_index == (second_edge_index + 1) % edge_count
            ):
                continue
            second_edge = (
                points[second_edge_index],
                points[(second_edge_index + 1) % edge_count],
            )
            if _segments_intersect(first_edge, second_edge, epsilon):
                intersections.append(
                    FaceEdgeIntersection(
                        first_edge_index=first_edge_index,
                        second_edge_index=second_edge_index,
                    )
                )
    return tuple(intersections)


def _turn_counts(
    local_vertices: tuple[ImportedSolidFaceLocalVertex, ...],
    epsilon: float,
) -> tuple[int, int, int]:
    positive_count = 0
    negative_count = 0
    collinear_count = 0
    vertex_count = len(local_vertices)
    for index, current in enumerate(local_vertices):
        previous = local_vertices[(index - 1) % vertex_count]
        next_vertex = local_vertices[(index + 1) % vertex_count]
        turn = (
            (current.u - previous.u) * (next_vertex.v - current.v)
            - (current.v - previous.v) * (next_vertex.u - current.u)
        )
        if not math.isfinite(turn):
            raise ValueError("face candidate turn must be finite")
        if turn > epsilon:
            positive_count += 1
        elif turn < -epsilon:
            negative_count += 1
        else:
            collinear_count += 1
    return positive_count, negative_count, collinear_count


def _source_entry_validation(
    source_build_result: ImportedSolidFaceCandidateBuildResult,
) -> None:
    if source_build_result.plane_count != len(source_build_result.entries):
        raise ValueError("source build plane count does not match build entries")

    available_faces = []
    for plane_index, source_entry in enumerate(source_build_result.entries):
        if source_entry.plane_index != plane_index:
            raise ValueError("source build entry index does not match source order")
        if source_entry.face_candidate is not None:
            if source_entry.face_candidate.plane_index != plane_index:
                raise ValueError("face candidate plane index does not match source order")
            available_faces.append(source_entry.face_candidate)
    if len(available_faces) != source_build_result.face_candidate_count:
        raise ValueError("source face candidate count does not match build entries")
    if source_build_result.face_candidate_count != len(
        source_build_result.face_candidates
    ):
        raise ValueError("source face candidate count does not match face candidates")
    if source_build_result.unavailable_face_candidate_count != (
        source_build_result.plane_count - source_build_result.face_candidate_count
    ):
        raise ValueError(
            "source unavailable face candidate count does not match source entries"
        )
    for candidate_index, face_candidate in enumerate(
        source_build_result.face_candidates
    ):
        if face_candidate.face_candidate_index != candidate_index:
            raise ValueError(
                "source face candidate index does not match source candidate order"
            )
    if any(
        available is not expected
        for available, expected in zip(
            available_faces,
            source_build_result.face_candidates,
        )
    ) or len(available_faces) != len(source_build_result.face_candidates):
        raise ValueError("source face candidate order does not match build entries")


def validate_imported_solid_face_candidates(
    build_result: ImportedSolidFaceCandidateBuildResult,
    *,
    polygon_epsilon: float,
) -> ImportedSolidFaceCandidateValidationResult:
    """Validate each available C4A face candidate without changing its order."""

    valid_epsilon = _valid_epsilon(polygon_epsilon)
    if valid_epsilon is None:
        diagnostic = GeometryDiagnostic(
            code=VMF_GEOMETRY_FACE_VALIDATION_EPSILON_INVALID,
            severity=ImportSeverity.ERROR,
            message="polygon_epsilon must be a finite non-negative number",
            source_ref=build_result.solid_ref,
        )
        return ImportedSolidFaceCandidateValidationResult(
            solid_ref=build_result.solid_ref,
            source_build_result=build_result,
            entries=(),
            validations=(),
            plane_count=build_result.plane_count,
            available_face_candidate_count=build_result.face_candidate_count,
            unavailable_face_candidate_count=build_result.unavailable_face_candidate_count,
            passed_face_candidate_count=0,
            failed_face_candidate_count=build_result.face_candidate_count,
            diagnostics=build_result.diagnostics + (diagnostic,),
        )

    _source_entry_validation(build_result)
    entries: list[ImportedSolidFaceCandidateValidationEntry] = []
    validations: list[ImportedSolidFaceCandidateValidation] = []
    new_diagnostics: list[GeometryDiagnostic] = []
    passed_count = 0
    failed_count = 0

    for source_entry in build_result.entries:
        face_candidate = source_entry.face_candidate
        if face_candidate is None:
            entries.append(
                ImportedSolidFaceCandidateValidationEntry(
                    plane_index=source_entry.plane_index,
                    source_build_entry=source_entry,
                    validation=None,
                    diagnostics=source_entry.diagnostics,
                )
            )
            continue

        local_vertices = _local_vertices(face_candidate)
        signed_area = _signed_area(local_vertices)
        absolute_area = abs(signed_area)
        if not math.isfinite(absolute_area):
            raise ValueError("face candidate absolute area must be finite")

        if signed_area > valid_epsilon:
            winding = ProvisionalFaceWinding.COUNTER_CLOCKWISE
        elif signed_area < -valid_epsilon:
            winding = ProvisionalFaceWinding.CLOCKWISE
        else:
            winding = ProvisionalFaceWinding.DEGENERATE
        has_non_degenerate_area = winding is not ProvisionalFaceWinding.DEGENERATE

        positive_turn_count, negative_turn_count, collinear_turn_count = _turn_counts(
            local_vertices,
            valid_epsilon,
        )

        if has_non_degenerate_area:
            edge_intersections = _edge_intersections(local_vertices, valid_epsilon)
            has_self_intersection = bool(edge_intersections)
            is_convex = (
                not has_self_intersection
                and not (positive_turn_count and negative_turn_count)
            )
        else:
            edge_intersections = ()
            has_self_intersection = False
            is_convex = False

        passes = (
            has_non_degenerate_area
            and not has_self_intersection
            and is_convex
        )
        if not has_non_degenerate_area:
            status = ProvisionalFaceValidationStatus.DEGENERATE_AREA
        elif has_self_intersection:
            status = ProvisionalFaceValidationStatus.SELF_INTERSECTING
        elif not is_convex:
            status = ProvisionalFaceValidationStatus.NON_CONVEX
        else:
            status = ProvisionalFaceValidationStatus.PASSED

        face_diagnostics: list[GeometryDiagnostic] = []
        source_ref = face_candidate.solid_plane.source_ref
        if not has_non_degenerate_area:
            face_diagnostics.append(
                _face_validation_error(
                    VMF_GEOMETRY_FACE_CANDIDATE_DEGENERATE_AREA,
                    (
                        f"source plane index {source_entry.plane_index} has "
                        f"signed area {signed_area!r} with absolute area "
                        f"{absolute_area!r} within polygon_epsilon {valid_epsilon!r}"
                    ),
                    source_ref,
                )
            )
        if has_self_intersection:
            pairs = ", ".join(
                f"({intersection.first_edge_index}, {intersection.second_edge_index})"
                for intersection in edge_intersections
            )
            face_diagnostics.append(
                _face_validation_error(
                    VMF_GEOMETRY_FACE_CANDIDATE_SELF_INTERSECTION,
                    (
                        f"source plane index {source_entry.plane_index} has "
                        f"non-adjacent intersecting edges {pairs}"
                    ),
                    source_ref,
                )
            )
        if has_non_degenerate_area and not is_convex:
            face_diagnostics.append(
                _face_validation_error(
                    VMF_GEOMETRY_FACE_CANDIDATE_NON_CONVEX,
                    (
                        f"source plane index {source_entry.plane_index} has "
                        f"{positive_turn_count} positive and "
                        f"{negative_turn_count} negative non-collinear turns"
                    ),
                    source_ref,
                )
            )

        validation = ImportedSolidFaceCandidateValidation(
            face_candidate=face_candidate,
            local_vertices=local_vertices,
            signed_area=signed_area,
            absolute_area=absolute_area,
            winding=winding,
            edge_intersections=edge_intersections,
            positive_turn_count=positive_turn_count,
            negative_turn_count=negative_turn_count,
            collinear_turn_count=collinear_turn_count,
            has_non_degenerate_area=has_non_degenerate_area,
            has_self_intersection=has_self_intersection,
            is_convex=is_convex,
            passes_provisional_polygon_checks=passes,
            status=status,
        )
        validations.append(validation)
        entries.append(
            ImportedSolidFaceCandidateValidationEntry(
                plane_index=source_entry.plane_index,
                source_build_entry=source_entry,
                validation=validation,
                diagnostics=source_entry.diagnostics + tuple(face_diagnostics),
            )
        )
        new_diagnostics.extend(face_diagnostics)
        if passes:
            passed_count += 1
        else:
            failed_count += 1

    return ImportedSolidFaceCandidateValidationResult(
        solid_ref=build_result.solid_ref,
        source_build_result=build_result,
        entries=tuple(entries),
        validations=tuple(validations),
        plane_count=len(entries),
        available_face_candidate_count=len(validations),
        unavailable_face_candidate_count=build_result.unavailable_face_candidate_count,
        passed_face_candidate_count=passed_count,
        failed_face_candidate_count=failed_count,
        diagnostics=build_result.diagnostics + tuple(new_diagnostics),
    )


__all__ = [
    "FaceEdgeIntersection",
    "ImportedSolidFaceCandidateValidation",
    "ImportedSolidFaceCandidateValidationEntry",
    "ImportedSolidFaceCandidateValidationResult",
    "ImportedSolidFaceLocalVertex",
    "ProvisionalFaceValidationStatus",
    "ProvisionalFaceWinding",
    "VMF_GEOMETRY_FACE_CANDIDATE_DEGENERATE_AREA",
    "VMF_GEOMETRY_FACE_CANDIDATE_NON_CONVEX",
    "VMF_GEOMETRY_FACE_CANDIDATE_SELF_INTERSECTION",
    "VMF_GEOMETRY_FACE_VALIDATION_EPSILON_INVALID",
    "validate_imported_solid_face_candidates",
]
