"""Deterministic world-space axis-aligned bounds for imported solids.

PHA-C4E consumes the participating provisional vertices already retained by
PHA-C4D. It computes only a descriptive AABB and preserves the complete
solid-validation result and its provenance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .diagnostics import GeometryDiagnostic
from .geometry import Point3D, Vector3D
from .model import SourceRef
from .solid_geometry import ImportedSolidVertexCandidatePlaneIncidence
from .solid_validation import (
    ImportedSolidGeometryValidation,
    ImportedSolidGeometryValidationResult,
)


@dataclass(frozen=True)
class AxisAlignedBounds3D:
    """Immutable axis-aligned bounds and derived world-space measurements."""

    minimum: Point3D
    maximum: Point3D
    size: Vector3D
    center: Point3D
    half_extents: Vector3D
    diagonal_length: float
    volume: float


@dataclass(frozen=True)
class ImportedSolidSpatialSummary:
    """Immutable descriptive spatial measurements for one imported solid."""

    solid_ref: SourceRef
    source_geometry_validation: ImportedSolidGeometryValidation
    participating_vertex_incidences: tuple[
        ImportedSolidVertexCandidatePlaneIncidence, ...
    ]
    bounds: AxisAlignedBounds3D
    participating_vertex_count: int
    enclosed_absolute_volume: float
    bounds_volume: float
    source_forms_closed_convex_non_degenerate_candidate: bool


@dataclass(frozen=True)
class ImportedSolidSpatialSummaryResult:
    """A spatial summary or the preserved result of an absent C4D validation."""

    source_geometry_validation_result: ImportedSolidGeometryValidationResult
    summary: ImportedSolidSpatialSummary | None
    diagnostics: tuple[GeometryDiagnostic, ...]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _finite_scalar(value: object, description: str) -> None:
    if isinstance(value, bool):
        raise ValueError(f"{description} must be finite")
    try:
        is_finite = math.isfinite(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{description} must be finite") from error
    if not is_finite:
        raise ValueError(f"{description} must be finite")


def _finite_non_negative_scalar(value: object, description: str) -> None:
    _finite_scalar(value, description)
    try:
        is_non_negative = value >= 0  # type: ignore[operator]
    except (TypeError, ValueError) as error:
        raise ValueError(f"{description} must be non-negative") from error
    if not is_non_negative:
        raise ValueError(f"{description} must be non-negative")


def _point_coordinates(point: Point3D, description: str) -> tuple[float, float, float]:
    try:
        coordinates = (point.x, point.y, point.z)
    except AttributeError as error:
        raise ValueError(f"{description} must contain finite coordinates") from error
    for coordinate in coordinates:
        _finite_scalar(coordinate, f"{description} coordinates")
    return coordinates


def _source_vertex_incidence_set(
    validation: ImportedSolidGeometryValidation,
):
    try:
        return (
            validation.source_shell_topology_result.topology
            .source_face_validation_result.source_build_result
            .source_plane_incidence_set.source_vertex_incidence_set
        )
    except AttributeError as error:
        raise ValueError(
            "C4D source vertex-incidence provenance is incomplete"
        ) from error


def _validate_input(
    geometry_validation_result: ImportedSolidGeometryValidationResult,
) -> tuple[
    ImportedSolidGeometryValidation,
    tuple[ImportedSolidVertexCandidatePlaneIncidence, ...],
    tuple[tuple[float, float, float], ...],
]:
    validation = geometry_validation_result.validation
    _require(validation is not None, "C4D validation is required")
    _require(
        validation.source_shell_topology_result
        is geometry_validation_result.source_shell_topology_result,
        "C4D validation does not retain its source validation result",
    )

    topology = validation.source_shell_topology_result.topology
    _require(
        validation.solid_ref == topology.solid_ref,
        "C4D validation and source topology have different solid provenance",
    )
    source_vertex_incidence_set = _source_vertex_incidence_set(validation)
    try:
        source_vertex_candidate_set = (
            source_vertex_incidence_set.source_vertex_candidate_set
        )
    except AttributeError as error:
        raise ValueError(
            "C4D source vertex-candidate provenance is incomplete"
        ) from error
    _require(
        source_vertex_incidence_set.solid_ref == validation.solid_ref,
        "C4D source vertex incidences have different solid provenance",
    )
    _require(
        source_vertex_candidate_set.solid_ref == validation.solid_ref,
        "C4D source vertex candidates have different solid provenance",
    )

    incidences = validation.participating_vertex_incidences
    _require(
        isinstance(incidences, tuple),
        "participating vertex incidences must be an immutable tuple",
    )
    _require(
        isinstance(validation.participating_vertex_count, int)
        and not isinstance(validation.participating_vertex_count, bool)
        and validation.participating_vertex_count == len(incidences),
        "participating vertex count does not match incidences",
    )
    _require(
        bool(incidences),
        "C4D validation must retain at least one participating vertex",
    )

    source_incidences = source_vertex_incidence_set.incidences
    participating_indices: set[int] = set()
    coordinates: list[tuple[float, float, float]] = []
    for incidence in incidences:
        try:
            vertex_candidate = incidence.vertex_candidate
            vertex_index = vertex_candidate.vertex_index
            point = vertex_candidate.point
        except AttributeError as error:
            raise ValueError(
                "participating vertex incidence is structurally incomplete"
            ) from error
        coordinates.append(_point_coordinates(point, "participating vertex point"))
        _require(
            isinstance(vertex_index, int)
            and not isinstance(vertex_index, bool)
            and 0 <= vertex_index < len(source_incidences),
            "participating vertex index is outside the retained source incidences",
        )
        _require(
            vertex_index not in participating_indices,
            "participating vertex indices must be unique",
        )
        participating_indices.add(vertex_index)
        _require(
            source_incidences[vertex_index] is incidence,
            "participating vertex incidence is not retained by its source index",
        )
        _require(
            source_incidences[vertex_index].vertex_candidate is vertex_candidate,
            "participating vertex candidate does not match its source incidence",
        )

    _finite_non_negative_scalar(
        validation.absolute_volume,
        "C4D absolute volume",
    )
    return validation, incidences, tuple(coordinates)


def _build_bounds(
    coordinates: tuple[tuple[float, float, float], ...],
) -> AxisAlignedBounds3D:
    minimum_coordinates = tuple(
        min(coordinate[axis] for coordinate in coordinates)
        for axis in range(3)
    )
    maximum_coordinates = tuple(
        max(coordinate[axis] for coordinate in coordinates)
        for axis in range(3)
    )
    minimum = Point3D(*minimum_coordinates)
    maximum = Point3D(*maximum_coordinates)
    try:
        _require(
            all(
                minimum_coordinates[axis] <= maximum_coordinates[axis]
                for axis in range(3)
            ),
            "bounds minimum must not exceed maximum",
        )
        size = Vector3D(
            maximum.x - minimum.x,
            maximum.y - minimum.y,
            maximum.z - minimum.z,
        )
        center = Point3D(
            (minimum.x + maximum.x) / 2,
            (minimum.y + maximum.y) / 2,
            (minimum.z + maximum.z) / 2,
        )
        half_extents = Vector3D(
            size.x / 2,
            size.y / 2,
            size.z / 2,
        )
        diagonal_length = math.sqrt(
            size.x * size.x
            + size.y * size.y
            + size.z * size.z
        )
        volume = size.x * size.y * size.z
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("derived axis-aligned bounds values are invalid") from error

    derived_values = (
        size.x,
        size.y,
        size.z,
        center.x,
        center.y,
        center.z,
        half_extents.x,
        half_extents.y,
        half_extents.z,
        diagonal_length,
        volume,
    )
    for value in derived_values:
        _finite_scalar(value, "derived axis-aligned bounds value")
    _require(
        all(value >= 0 for value in (size.x, size.y, size.z)),
        "axis-aligned bounds size must be non-negative",
    )
    _require(
        all(value >= 0 for value in (half_extents.x, half_extents.y, half_extents.z)),
        "axis-aligned bounds half-extents must be non-negative",
    )
    _require(volume >= 0, "axis-aligned bounds volume must be non-negative")
    return AxisAlignedBounds3D(
        minimum=minimum,
        maximum=maximum,
        size=size,
        center=center,
        half_extents=half_extents,
        diagonal_length=diagonal_length,
        volume=volume,
    )


def compute_imported_solid_spatial_summary(
    geometry_validation_result: ImportedSolidGeometryValidationResult,
) -> ImportedSolidSpatialSummaryResult:
    """Compute an immutable world-space AABB from the retained C4D vertices."""

    validation = geometry_validation_result.validation
    if validation is None:
        return ImportedSolidSpatialSummaryResult(
            source_geometry_validation_result=geometry_validation_result,
            summary=None,
            diagnostics=geometry_validation_result.diagnostics,
        )

    validation, incidences, coordinates = _validate_input(
        geometry_validation_result
    )
    bounds = _build_bounds(coordinates)
    summary = ImportedSolidSpatialSummary(
        solid_ref=validation.solid_ref,
        source_geometry_validation=validation,
        participating_vertex_incidences=incidences,
        bounds=bounds,
        participating_vertex_count=validation.participating_vertex_count,
        enclosed_absolute_volume=validation.absolute_volume,
        bounds_volume=bounds.volume,
        source_forms_closed_convex_non_degenerate_candidate=(
            validation.forms_closed_convex_non_degenerate_solid_candidate
        ),
    )
    return ImportedSolidSpatialSummaryResult(
        source_geometry_validation_result=geometry_validation_result,
        summary=summary,
        diagnostics=geometry_validation_result.diagnostics,
    )


__all__ = [
    "AxisAlignedBounds3D",
    "ImportedSolidSpatialSummary",
    "ImportedSolidSpatialSummaryResult",
    "compute_imported_solid_spatial_summary",
]
