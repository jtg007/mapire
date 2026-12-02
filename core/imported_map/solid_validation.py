"""Provisional convexity and enclosed-volume validation for imported solids.

PHA-C4D consumes one complete C4C shell. It reuses retained vertex-plane
relations for the configured positive half-spaces and computes volume from
the existing ordered face cycles. It does not establish final VMF brush,
collision, or export validity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from .diagnostics import GeometryDiagnostic, ImportSeverity
from .face_validation import ImportedSolidFaceCandidateValidation
from .geometry import PointPlaneRelation, Point3D
from .model import SourceRef
from .shell_topology import (
    ImportedSolidDirectedFaceEdge,
    ImportedSolidShellTopology,
    ImportedSolidShellTopologyResult,
)
from .solid_geometry import (
    CandidatePlaneRelation,
    ImportedSolidVertexCandidatePlaneIncidence,
    ImportedSolidVertexCandidatePlaneIncidenceSet,
)


VMF_GEOMETRY_SOLID_VOLUME_EPSILON_INVALID = (
    "VMF_GEOMETRY_SOLID_VOLUME_EPSILON_INVALID"
)
VMF_GEOMETRY_SOLID_NOT_CONVEX = "VMF_GEOMETRY_SOLID_NOT_CONVEX"
VMF_GEOMETRY_SOLID_VOLUME_DEGENERATE = "VMF_GEOMETRY_SOLID_VOLUME_DEGENERATE"


class ImportedSolidSignedVolumeOrientation(str, Enum):
    """Descriptive sign of the stable signed-volume sum."""

    NEGATIVE = "negative"
    ZERO = "zero"
    POSITIVE = "positive"


@dataclass(frozen=True)
class ImportedSolidConvexityViolation:
    """One retained negative vertex-to-plane relation."""

    vertex_index: int
    plane_index: int
    vertex_incidence: ImportedSolidVertexCandidatePlaneIncidence
    plane_relation: CandidatePlaneRelation


@dataclass(frozen=True)
class ImportedSolidFaceTriangleVolumeContribution:
    """One signed tetrahedral contribution from a deterministic face fan."""

    contribution_index: int
    face_candidate_index: int
    plane_index: int
    face_triangle_index: int
    vertex_indices: tuple[int, int, int]
    points: tuple[Point3D, Point3D, Point3D]
    signed_volume_contribution: float
    source_face_validation: ImportedSolidFaceCandidateValidation


@dataclass(frozen=True)
class ImportedSolidGeometryValidation:
    """Immutable provisional solid-level validation facts."""

    solid_ref: SourceRef
    source_shell_topology_result: ImportedSolidShellTopologyResult
    participating_vertex_incidences: tuple[
        ImportedSolidVertexCandidatePlaneIncidence, ...
    ]
    convexity_violations: tuple[ImportedSolidConvexityViolation, ...]
    volume_contributions: tuple[ImportedSolidFaceTriangleVolumeContribution, ...]
    participating_vertex_count: int
    convexity_violation_count: int
    volume_triangle_count: int
    signed_volume: float
    absolute_volume: float
    signed_volume_orientation: ImportedSolidSignedVolumeOrientation
    is_convex_under_positive_halfspaces: bool
    has_non_degenerate_enclosed_volume: bool
    forms_closed_convex_non_degenerate_solid_candidate: bool


@dataclass(frozen=True)
class ImportedSolidGeometryValidationResult:
    """C4D validation or a preserved C4C prerequisite result."""

    source_shell_topology_result: ImportedSolidShellTopologyResult
    validation: ImportedSolidGeometryValidation | None
    diagnostics: tuple[GeometryDiagnostic, ...]


def _solid_diagnostic(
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


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _validated_volume_epsilon(volume_epsilon: float) -> float | None:
    if isinstance(volume_epsilon, bool):
        return None
    try:
        epsilon = float(volume_epsilon)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(epsilon) or epsilon < 0.0:
        return None
    return epsilon


def _point_is_finite(point: Point3D) -> bool:
    try:
        values = (point.x, point.y, point.z)
    except AttributeError:
        return False
    return all(isinstance(value, (int, float)) and math.isfinite(value) for value in values)


def _validate_topology_counts_and_provenance(
    topology_result: ImportedSolidShellTopologyResult,
) -> tuple[
    ImportedSolidShellTopology,
    ImportedSolidVertexCandidatePlaneIncidenceSet,
]:
    topology = topology_result.topology
    face_validation_result = topology.source_face_validation_result
    build_result = face_validation_result.source_build_result
    plane_incidence_set = build_result.source_plane_incidence_set
    vertex_incidence_set = plane_incidence_set.source_vertex_incidence_set
    source_vertex_set = vertex_incidence_set.source_vertex_candidate_set
    source_plane_set = plane_incidence_set.source_plane_set

    _require(
        topology.solid_ref == face_validation_result.solid_ref,
        "shell topology and face validation have different solid provenance",
    )
    _require(
        topology.solid_ref == build_result.solid_ref == plane_incidence_set.solid_ref,
        "retained C4D source models have different solid provenance",
    )
    _require(
        topology.solid_ref == vertex_incidence_set.solid_ref == source_vertex_set.solid_ref,
        "retained vertex source models have different solid provenance",
    )
    _require(
        topology.solid_ref == source_plane_set.solid_ref,
        "source plane set has different solid provenance",
    )
    _require(
        topology.source_plane_count == face_validation_result.plane_count,
        "shell topology source plane count does not match face validation",
    )
    _require(
        topology.participating_face_count == len(topology.participating_face_validations),
        "participating face count does not match participating validations",
    )
    _require(
        topology.directed_edge_count == len(topology.directed_edges),
        "directed edge count does not match directed edges",
    )
    _require(
        topology.shell_edge_count == len(topology.shell_edges),
        "shell edge count does not match shell edges",
    )
    _require(
        topology.boundary_edge_count == len(topology.boundary_edges),
        "boundary edge count does not match boundary edges",
    )
    _require(
        topology.non_manifold_edge_count == len(topology.non_manifold_edges),
        "non-manifold edge count does not match non-manifold edges",
    )
    _require(
        topology.orientation_conflict_edge_count
        == len(topology.orientation_conflict_edges),
        "orientation conflict count does not match orientation conflict edges",
    )
    _require(
        topology.connected_component_count == len(topology.face_components),
        "component count does not match face components",
    )
    _require(
        plane_incidence_set.plane_count == len(plane_incidence_set.plane_incidences)
        == len(source_plane_set.planes),
        "source plane incidence count does not match source planes",
    )
    _require(
        vertex_incidence_set.vertex_candidate_count
        == len(vertex_incidence_set.incidences)
        == vertex_incidence_set.incidence_description_count
        == source_vertex_set.vertex_candidate_count
        == len(source_vertex_set.vertex_candidates),
        "source vertex incidence counts do not match retained candidates",
    )

    source_validation_ids = {
        id(validation) for validation in face_validation_result.validations
    }
    _require(
        topology.participating_face_validations,
        "closed oriented shell must retain participating face validations",
    )
    participating_face_candidate_indices: set[int] = set()
    for validation in topology.participating_face_validations:
        _require(
            id(validation) in source_validation_ids,
            "participating face validation is not retained by C4B",
        )
        face = validation.face_candidate
        _require(
            validation.passes_provisional_polygon_checks,
            "participating face validation must pass C4B polygon checks",
        )
        _require(
            isinstance(face.face_candidate_index, int)
            and not isinstance(face.face_candidate_index, bool)
            and face.face_candidate_index >= 0,
            "participating face candidate index must be non-negative",
        )
        _require(
            face.face_candidate_index not in participating_face_candidate_indices,
            "participating face candidate indices must be unique",
        )
        participating_face_candidate_indices.add(face.face_candidate_index)
        _require(
            isinstance(face.plane_index, int)
            and not isinstance(face.plane_index, bool)
            and 0 <= face.plane_index < len(source_plane_set.planes),
            "participating face plane index is outside the source plane set",
        )
        _require(
            face.solid_plane is source_plane_set.planes[face.plane_index],
            "participating face plane does not match the source plane order",
        )
        _require(
            face.source_plane_incidence
            is plane_incidence_set.plane_incidences[face.plane_index],
            "participating face does not retain its source plane incidence",
        )
        _require(
            face.source_plane_incidence.solid_plane is face.solid_plane,
            "participating face source plane incidence has different plane provenance",
        )

    for vertex_index, incidence in enumerate(vertex_incidence_set.incidences):
        _require(
            incidence.vertex_candidate is source_vertex_set.vertex_candidates[vertex_index],
            "source vertex incidence does not match candidate order",
        )
        _require(
            incidence.vertex_candidate.vertex_index == vertex_index,
            "source vertex candidate index does not match candidate order",
        )
        _require(
            incidence.relation_count == len(incidence.all_relations),
            "vertex relation count does not match retained relations",
        )
        _require(
            incidence.negative_relation_count == len(incidence.negative_relations),
            "negative relation count does not match retained relations",
        )
        for relation in incidence.all_relations:
            _validate_relation(relation, source_plane_set.planes, incidence)
        for relation in incidence.negative_relations:
            _require(
                relation.relation is PointPlaneRelation.NEGATIVE,
                "negative relation collection contains a non-negative relation",
            )
            _require(
                any(relation is retained for retained in incidence.all_relations),
                "negative relation is not retained by the vertex incidence",
            )

    directed_edge_ids = {id(edge) for edge in topology.directed_edges}
    participating_face_ids = {
        id(validation) for validation in topology.participating_face_validations
    }
    vertex_count = len(source_vertex_set.vertex_candidates)
    for edge in topology.directed_edges:
        _validate_directed_edge(
            edge,
            topology,
            vertex_incidence_set,
            source_plane_set.planes,
            vertex_count,
            participating_face_ids,
        )
    for shell_edge in topology.shell_edges:
        _require(
            shell_edge.incidence_count == len(shell_edge.incidences),
            "shell edge incidence count does not match incidences",
        )
        for incidence in shell_edge.incidences:
            _require(
                id(incidence) in directed_edge_ids,
                "shell edge retains a directed incidence outside topology",
            )
            _require(
                shell_edge.vertex_indices
                == (
                    min(incidence.start_vertex_index, incidence.end_vertex_index),
                    max(incidence.start_vertex_index, incidence.end_vertex_index),
                ),
                "shell edge vertex identity does not match its incidences",
            )
    for component in topology.face_components:
        _require(
            component.face_count == len(component.face_candidate_indices),
            "face component count does not match face indices",
        )

    return topology, vertex_incidence_set


def _validate_relation(
    relation: CandidatePlaneRelation,
    source_planes: tuple,
    incidence: ImportedSolidVertexCandidatePlaneIncidence,
) -> None:
    _require(
        isinstance(relation.plane_index, int)
        and not isinstance(relation.plane_index, bool)
        and relation.plane_index >= 0,
        "retained plane relation index must be a non-negative integer",
    )
    _require(
        relation.plane_index < len(source_planes),
        "retained plane relation index is outside the source plane set",
    )
    _require(
        relation.solid_plane is source_planes[relation.plane_index],
        "retained plane relation does not match its source plane",
    )
    _require(
        math.isfinite(relation.signed_distance),
        "retained plane relation signed distance must be finite",
    )
    _require(
        any(relation is retained for retained in incidence.all_relations),
        "retained plane relation is not part of its vertex incidence",
    )


def _validate_directed_edge(
    edge: ImportedSolidDirectedFaceEdge,
    topology: ImportedSolidShellTopology,
    vertex_incidence_set: ImportedSolidVertexCandidatePlaneIncidenceSet,
    source_planes: tuple,
    vertex_count: int,
    participating_face_ids: set[int],
) -> None:
    _require(
        isinstance(edge.face_candidate_index, int)
        and not isinstance(edge.face_candidate_index, bool)
        and isinstance(edge.plane_index, int)
        and not isinstance(edge.plane_index, bool)
        and edge.face_candidate_index >= 0
        and edge.plane_index >= 0,
        "directed edge face and plane indices must be non-negative",
    )
    _require(
        isinstance(edge.start_vertex_index, int)
        and not isinstance(edge.start_vertex_index, bool)
        and isinstance(edge.end_vertex_index, int)
        and not isinstance(edge.end_vertex_index, bool)
        and edge.start_vertex_index >= 0
        and edge.end_vertex_index >= 0,
        "directed edge vertex indices must be non-negative",
    )
    _require(
        edge.start_vertex_index < vertex_count
        and edge.end_vertex_index < vertex_count,
        "directed edge vertex index is outside the retained source vertex set",
    )
    _require(
        edge.start_incident_vertex.vertex_index == edge.start_vertex_index
        and edge.end_incident_vertex.vertex_index == edge.end_vertex_index,
        "directed edge endpoint index does not match incident vertex",
    )
    face_vertices = edge.source_face_validation.face_candidate.ordered_incident_vertices
    _require(
        isinstance(edge.edge_index, int)
        and not isinstance(edge.edge_index, bool)
        and 0 <= edge.edge_index < len(face_vertices),
        "directed edge index is outside the retained face cycle",
    )
    _require(
        face_vertices[edge.edge_index] is edge.start_incident_vertex
        and face_vertices[(edge.edge_index + 1) % len(face_vertices)]
        is edge.end_incident_vertex,
        "directed edge does not match the retained face cycle order",
    )
    for incident in (edge.start_incident_vertex, edge.end_incident_vertex):
        source_incidence = vertex_incidence_set.incidences[incident.vertex_index]
        _require(
            incident.vertex_candidate is source_incidence.vertex_candidate,
            "directed edge incident candidate does not match retained source candidate",
        )
        _require(
            incident.vertex_incidence is source_incidence,
            "directed edge incident description does not match retained source incidence",
        )
        _validate_relation(incident.plane_relation, source_planes, source_incidence)
    _require(
        id(edge.source_face_validation) in participating_face_ids,
        "directed edge validation is not a participating face validation",
    )
    _require(
        edge.source_face_validation.face_candidate.face_candidate_index
        == edge.face_candidate_index,
        "directed edge face index does not match source face validation",
    )
    _require(
        edge.source_face_validation.face_candidate.plane_index == edge.plane_index,
        "directed edge plane index does not match source face validation",
    )
    _require(
        edge.plane_index < len(source_planes),
        "directed edge plane index is outside the source plane set",
    )
    source_solid_id = topology.source_face_validation_result.solid_ref.solid_id
    plane_solid_id = edge.source_face_validation.face_candidate.solid_plane.source_ref.solid_id
    if source_solid_id is not None and plane_solid_id is not None:
        _require(
            source_solid_id == plane_solid_id,
            "directed edge face plane has inconsistent solid provenance",
        )


def _triangle_signed_volume(
    first: Point3D,
    second: Point3D,
    third: Point3D,
) -> float:
    cross_x = second.y * third.z - second.z * third.y
    cross_y = second.z * third.x - second.x * third.z
    cross_z = second.x * third.y - second.y * third.x
    return (
        first.x * cross_x
        + first.y * cross_y
        + first.z * cross_z
    ) / 6.0


def _build_convexity_violations(
    vertex_incidence_set: ImportedSolidVertexCandidatePlaneIncidenceSet,
    participating_indices: set[int],
) -> tuple[
    tuple[ImportedSolidVertexCandidatePlaneIncidence, ...],
    tuple[ImportedSolidConvexityViolation, ...],
]:
    participating_incidences: list[ImportedSolidVertexCandidatePlaneIncidence] = []
    violations: list[ImportedSolidConvexityViolation] = []
    for incidence in vertex_incidence_set.incidences:
        vertex_index = incidence.vertex_candidate.vertex_index
        if vertex_index not in participating_indices:
            continue
        participating_incidences.append(incidence)
        for relation in incidence.negative_relations:
            violations.append(
                ImportedSolidConvexityViolation(
                    vertex_index=vertex_index,
                    plane_index=relation.plane_index,
                    vertex_incidence=incidence,
                    plane_relation=relation,
                )
            )
    return tuple(participating_incidences), tuple(violations)


def _build_volume_contributions(
    topology: ImportedSolidShellTopology,
) -> tuple[ImportedSolidFaceTriangleVolumeContribution, ...]:
    contributions: list[ImportedSolidFaceTriangleVolumeContribution] = []
    for validation in topology.participating_face_validations:
        face = validation.face_candidate
        vertices = face.ordered_incident_vertices
        _require(
            len(vertices) == face.vertex_count and face.vertex_count >= 3,
            "participating face does not contain at least three ordered vertices",
        )
        for triangle_index in range(face.vertex_count - 2):
            triangle_vertices = (
                vertices[0],
                vertices[triangle_index + 1],
                vertices[triangle_index + 2],
            )
            points = tuple(
                incident.vertex_candidate.point for incident in triangle_vertices
            )
            _require(
                all(_point_is_finite(point) for point in points),
                "participating face triangle point must be finite",
            )
            signed_contribution = _triangle_signed_volume(*points)
            _require(
                math.isfinite(signed_contribution),
                "face triangle signed volume contribution must be finite",
            )
            contributions.append(
                ImportedSolidFaceTriangleVolumeContribution(
                    contribution_index=len(contributions),
                    face_candidate_index=face.face_candidate_index,
                    plane_index=face.plane_index,
                    face_triangle_index=triangle_index,
                    vertex_indices=tuple(
                        incident.vertex_index for incident in triangle_vertices
                    ),
                    points=points,
                    signed_volume_contribution=signed_contribution,
                    source_face_validation=validation,
                )
            )
    return tuple(contributions)


def validate_imported_solid_convexity_and_volume(
    shell_topology_result: ImportedSolidShellTopologyResult,
    *,
    volume_epsilon: float,
) -> ImportedSolidGeometryValidationResult:
    """Validate retained positive-half-space convexity and shell volume."""

    topology = shell_topology_result.topology
    if not topology.forms_single_closed_oriented_shell:
        _require(
            shell_topology_result.diagnostics,
            "non-ready shell topology must retain C4C diagnostics",
        )
        return ImportedSolidGeometryValidationResult(
            source_shell_topology_result=shell_topology_result,
            validation=None,
            diagnostics=shell_topology_result.diagnostics,
        )

    validated_volume_epsilon = _validated_volume_epsilon(volume_epsilon)
    if validated_volume_epsilon is None:
        diagnostic = _solid_diagnostic(
            VMF_GEOMETRY_SOLID_VOLUME_EPSILON_INVALID,
            "volume_epsilon must be a finite non-negative number",
            topology.solid_ref,
        )
        return ImportedSolidGeometryValidationResult(
            source_shell_topology_result=shell_topology_result,
            validation=None,
            diagnostics=shell_topology_result.diagnostics + (diagnostic,),
        )

    topology, vertex_incidence_set = _validate_topology_counts_and_provenance(
        shell_topology_result
    )
    participating_indices = {
        index
        for edge in topology.directed_edges
        for index in (edge.start_vertex_index, edge.end_vertex_index)
    }
    participating_vertex_incidences, convexity_violations = (
        _build_convexity_violations(vertex_incidence_set, participating_indices)
    )
    _require(
        participating_indices
        == {
            incidence.vertex_candidate.vertex_index
            for incidence in participating_vertex_incidences
        },
        "participating shell vertex indices do not match retained incidences",
    )

    volume_contributions = _build_volume_contributions(topology)
    signed_volume = math.fsum(
        contribution.signed_volume_contribution
        for contribution in volume_contributions
    )
    absolute_volume = abs(signed_volume)
    _require(
        math.isfinite(signed_volume) and math.isfinite(absolute_volume),
        "solid volume must be finite",
    )
    if signed_volume > validated_volume_epsilon:
        signed_orientation = ImportedSolidSignedVolumeOrientation.POSITIVE
    elif signed_volume < -validated_volume_epsilon:
        signed_orientation = ImportedSolidSignedVolumeOrientation.NEGATIVE
    else:
        signed_orientation = ImportedSolidSignedVolumeOrientation.ZERO

    is_convex = not convexity_violations
    has_non_degenerate_volume = absolute_volume > validated_volume_epsilon
    combined_verdict = (
        topology.forms_single_closed_oriented_shell
        and is_convex
        and has_non_degenerate_volume
    )
    validation = ImportedSolidGeometryValidation(
        solid_ref=topology.solid_ref,
        source_shell_topology_result=shell_topology_result,
        participating_vertex_incidences=participating_vertex_incidences,
        convexity_violations=convexity_violations,
        volume_contributions=volume_contributions,
        participating_vertex_count=len(participating_vertex_incidences),
        convexity_violation_count=len(convexity_violations),
        volume_triangle_count=len(volume_contributions),
        signed_volume=signed_volume,
        absolute_volume=absolute_volume,
        signed_volume_orientation=signed_orientation,
        is_convex_under_positive_halfspaces=is_convex,
        has_non_degenerate_enclosed_volume=has_non_degenerate_volume,
        forms_closed_convex_non_degenerate_solid_candidate=combined_verdict,
    )

    new_diagnostics: list[GeometryDiagnostic] = []
    if not is_convex:
        new_diagnostics.append(
            _solid_diagnostic(
                VMF_GEOMETRY_SOLID_NOT_CONVEX,
                (
                    "Participating shell vertices have "
                    f"{len(convexity_violations)} negative positive-half-space relation(s)"
                ),
                topology.solid_ref,
            )
        )
    if not has_non_degenerate_volume:
        new_diagnostics.append(
            _solid_diagnostic(
                VMF_GEOMETRY_SOLID_VOLUME_DEGENERATE,
                (
                    f"signed volume {signed_volume!r}, absolute volume "
                    f"{absolute_volume!r}, "
                    f"volume_epsilon {validated_volume_epsilon!r}"
                ),
                topology.solid_ref,
            )
        )

    return ImportedSolidGeometryValidationResult(
        source_shell_topology_result=shell_topology_result,
        validation=validation,
        diagnostics=shell_topology_result.diagnostics + tuple(new_diagnostics),
    )


__all__ = [
    "ImportedSolidConvexityViolation",
    "ImportedSolidFaceTriangleVolumeContribution",
    "ImportedSolidGeometryValidation",
    "ImportedSolidGeometryValidationResult",
    "ImportedSolidSignedVolumeOrientation",
    "VMF_GEOMETRY_SOLID_NOT_CONVEX",
    "VMF_GEOMETRY_SOLID_VOLUME_DEGENERATE",
    "VMF_GEOMETRY_SOLID_VOLUME_EPSILON_INVALID",
    "validate_imported_solid_convexity_and_volume",
]
