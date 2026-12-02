"""Cross-face topology validation for provisional imported-solid faces.

PHA-C4C consumes the ordered, individually validated C4B face candidates. It
uses provisional vertex indices as the only edge identities and reports the
topology that is present in the participating face cycles. This module does
not reconstruct geometry or claim that the result is a valid VMF brush.
"""

from __future__ import annotations

from dataclasses import dataclass

from .diagnostics import GeometryDiagnostic, ImportSeverity
from .face_validation import (
    ImportedSolidFaceCandidateValidation,
    ImportedSolidFaceCandidateValidationEntry,
    ImportedSolidFaceCandidateValidationResult,
)
from .model import SourceRef
from .solid_geometry import (
    ImportedSolidFaceCandidate,
    ImportedSolidFaceCandidateBuildResult,
    ImportedSolidPlaneIncidentVertexCandidate,
)


VMF_GEOMETRY_SOLID_SHELL_NO_PARTICIPATING_FACES = (
    "VMF_GEOMETRY_SOLID_SHELL_NO_PARTICIPATING_FACES"
)
VMF_GEOMETRY_SOLID_SHELL_INCOMPLETE_FACE_SET = (
    "VMF_GEOMETRY_SOLID_SHELL_INCOMPLETE_FACE_SET"
)
VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES = "VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES"
VMF_GEOMETRY_SOLID_SHELL_NON_MANIFOLD_EDGES = (
    "VMF_GEOMETRY_SOLID_SHELL_NON_MANIFOLD_EDGES"
)
VMF_GEOMETRY_SOLID_SHELL_ORIENTATION_CONFLICT = (
    "VMF_GEOMETRY_SOLID_SHELL_ORIENTATION_CONFLICT"
)
VMF_GEOMETRY_SOLID_SHELL_DISCONNECTED = "VMF_GEOMETRY_SOLID_SHELL_DISCONNECTED"


@dataclass(frozen=True)
class ImportedSolidDirectedFaceEdge:
    """One directed cyclic edge retained from one participating face.

    ``edge_index`` is the zero-based position in the source face cycle. The
    endpoint identities are the existing provisional vertex indices; point
    coordinates are deliberately not consulted.
    """

    face_candidate_index: int
    plane_index: int
    edge_index: int
    start_vertex_index: int
    end_vertex_index: int
    start_incident_vertex: ImportedSolidPlaneIncidentVertexCandidate
    end_incident_vertex: ImportedSolidPlaneIncidentVertexCandidate
    source_face_validation: ImportedSolidFaceCandidateValidation


@dataclass(frozen=True)
class ImportedSolidShellEdge:
    """One undirected edge and every retained directed face incidence."""

    edge_index: int
    vertex_indices: tuple[int, int]
    incidences: tuple[ImportedSolidDirectedFaceEdge, ...]
    incidence_count: int
    is_boundary: bool
    is_two_face_shared: bool
    is_non_manifold: bool
    has_consistent_opposite_orientation: bool


@dataclass(frozen=True)
class ImportedSolidFaceAdjacency:
    """A deterministic graph edge induced by exactly two distinct faces."""

    shell_edge_index: int
    first_face_candidate_index: int
    second_face_candidate_index: int
    orientation_consistent: bool


@dataclass(frozen=True)
class ImportedSolidFaceComponent:
    """One connected component of participating provisional faces."""

    component_index: int
    face_candidate_indices: tuple[int, ...]
    face_count: int


@dataclass(frozen=True)
class ImportedSolidShellTopology:
    """Descriptive cross-face topology for one imported solid."""

    solid_ref: SourceRef
    source_face_validation_result: ImportedSolidFaceCandidateValidationResult
    participating_face_validations: tuple[
        ImportedSolidFaceCandidateValidation, ...
    ]
    directed_edges: tuple[ImportedSolidDirectedFaceEdge, ...]
    shell_edges: tuple[ImportedSolidShellEdge, ...]
    face_adjacencies: tuple[ImportedSolidFaceAdjacency, ...]
    face_components: tuple[ImportedSolidFaceComponent, ...]
    boundary_edges: tuple[ImportedSolidShellEdge, ...]
    non_manifold_edges: tuple[ImportedSolidShellEdge, ...]
    orientation_conflict_edges: tuple[ImportedSolidShellEdge, ...]
    source_plane_count: int
    participating_face_count: int
    directed_edge_count: int
    shell_edge_count: int
    boundary_edge_count: int
    non_manifold_edge_count: int
    orientation_conflict_edge_count: int
    connected_component_count: int
    all_source_faces_available_and_passed: bool
    is_single_connected_component: bool
    is_closed_two_manifold: bool
    has_consistent_shared_edge_orientation: bool
    forms_single_closed_oriented_shell: bool


@dataclass(frozen=True)
class ImportedSolidShellTopologyResult:
    """C4C topology plus retained C4B and shell-level diagnostics."""

    topology: ImportedSolidShellTopology
    diagnostics: tuple[GeometryDiagnostic, ...]


def _shell_diagnostic(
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


def _validate_source_models(
    result: ImportedSolidFaceCandidateValidationResult,
) -> tuple[
    ImportedSolidFaceCandidateValidationEntry, ...
]:
    """Validate only structural/provenance invariants needed by C4C."""

    build_result: ImportedSolidFaceCandidateBuildResult = result.source_build_result
    _require(
        result.solid_ref == build_result.solid_ref,
        "face validation result and source build result have different solid provenance",
    )
    incidence_set = build_result.source_plane_incidence_set
    _require(
        incidence_set.solid_ref == result.solid_ref,
        "source plane incidence set has different solid provenance",
    )
    _require(
        incidence_set.source_plane_set.solid_ref == result.solid_ref,
        "source plane set has different solid provenance",
    )
    _require(
        result.plane_count == build_result.plane_count,
        "face validation plane count does not match source build result",
    )
    _require(
        build_result.plane_count == len(build_result.entries),
        "source build plane count does not match build entries",
    )
    _require(
        build_result.face_candidate_count == len(build_result.face_candidates),
        "source face candidate count does not match face candidates",
    )
    _require(
        build_result.unavailable_face_candidate_count
        == build_result.plane_count - build_result.face_candidate_count,
        "source unavailable face candidate count does not match source entries",
    )
    _require(
        incidence_set.plane_count == len(incidence_set.plane_incidences),
        "source plane incidence count does not match plane entries",
    )
    _require(
        incidence_set.plane_count == len(incidence_set.source_plane_set.planes),
        "source plane incidence count does not match source planes",
    )

    source_vertex_set = (
        incidence_set.source_vertex_incidence_set.source_vertex_candidate_set
    )
    _require(
        source_vertex_set.solid_ref == result.solid_ref,
        "source vertex candidate set has different solid provenance",
    )
    _require(
        source_vertex_set.vertex_candidate_count
        == len(source_vertex_set.vertex_candidates),
        "source vertex candidate count does not match candidate entries",
    )
    for vertex_index, vertex_candidate in enumerate(source_vertex_set.vertex_candidates):
        _require(
            vertex_candidate.vertex_index == vertex_index,
            "source vertex candidate index does not match source candidate order",
        )

    entries = result.entries
    if not entries:
        # C4B may intentionally return no entries after a batch-level failure
        # such as invalid epsilon. The retained C4B diagnostics remain the
        # source of that failure; C4C reports the resulting incomplete set.
        _require(
            not result.validations,
            "empty face validation entries must not retain validations",
        )
        return entries

    _require(
        len(entries) == result.plane_count,
        "face validation entries do not cover the source plane set",
    )

    expected_validations: list[ImportedSolidFaceCandidateValidation] = []
    for plane_index, entry in enumerate(entries):
        _require(
            entry.plane_index == plane_index,
            "face validation entry index does not match source order",
        )
        _require(
            entry.source_build_entry is build_result.entries[plane_index],
            "face validation entry does not reference its source build entry",
        )
        source_build_entry = entry.source_build_entry
        _require(
            source_build_entry.plane_index == plane_index,
            "source build entry index does not match source order",
        )
        validation = entry.validation
        if validation is None:
            continue

        expected_validations.append(validation)
        face_candidate = validation.face_candidate
        _require(
            source_build_entry.face_candidate is face_candidate,
            "face validation does not reference its corresponding face candidate",
        )
        _require(
            face_candidate.plane_index == plane_index,
            "face candidate plane index does not match source order",
        )
        face_candidate_index = face_candidate.face_candidate_index
        _require(
            0 <= face_candidate_index < len(build_result.face_candidates),
            "face candidate index is outside the retained source candidate set",
        )
        _require(
            build_result.face_candidates[face_candidate_index] is face_candidate,
            "face candidate does not match the retained source candidate order",
        )
        _require(
            face_candidate.vertex_count
            == len(face_candidate.ordered_incident_vertices),
            "ordered face vertex count does not match face candidate count",
        )
        if not validation.passes_provisional_polygon_checks:
            # Failed C4B polygons are retained descriptively but are not part
            # of this topology input. Their edge structure is intentionally
            # not repaired or interpreted here.
            continue
        _require(
            face_candidate.vertex_count >= 3,
            "passed face candidate must contain at least three ordered vertices",
        )

        face_vertex_keys: set[tuple[int, int]] = set()
        for incident_index, incident_vertex in enumerate(
            face_candidate.ordered_incident_vertices
        ):
            vertex_index = incident_vertex.vertex_index
            _require(
                vertex_index >= 0,
                "face incident vertex index must be non-negative",
            )
            _require(
                vertex_index < len(source_vertex_set.vertex_candidates),
                "face incident vertex index is outside the retained source vertex set",
            )
            _require(
                incident_vertex.vertex_candidate
                is source_vertex_set.vertex_candidates[vertex_index],
                "face incident vertex does not match the retained source vertex order",
            )
            _require(
                incident_vertex.vertex_candidate.vertex_index == vertex_index,
                "face incident vertex candidate index is inconsistent",
            )
            next_incident = face_candidate.ordered_incident_vertices[
                (incident_index + 1) % face_candidate.vertex_count
            ]
            end_index = next_incident.vertex_index
            _require(
                vertex_index != end_index,
                "face contains a directed zero-length edge by vertex index",
            )
            edge_key = (
                min(vertex_index, end_index),
                max(vertex_index, end_index),
            )
            _require(
                edge_key not in face_vertex_keys,
                "face contributes the same undirected edge more than once",
            )
            face_vertex_keys.add(edge_key)

    _require(
        tuple(expected_validations) == result.validations,
        "face validation result validations do not match source entry order",
    )
    return entries


def _opposite_directions(
    first: ImportedSolidDirectedFaceEdge,
    second: ImportedSolidDirectedFaceEdge,
) -> bool:
    return (
        first.start_vertex_index == second.end_vertex_index
        and first.end_vertex_index == second.start_vertex_index
    )


def _build_components(
    participating_faces: tuple[ImportedSolidFaceCandidateValidation, ...],
    adjacencies: tuple[ImportedSolidFaceAdjacency, ...],
) -> tuple[ImportedSolidFaceComponent, ...]:
    face_order = {
        validation.face_candidate.face_candidate_index: order
        for order, validation in enumerate(participating_faces)
    }
    neighbors: dict[int, set[int]] = {
        validation.face_candidate.face_candidate_index: set()
        for validation in participating_faces
    }
    for adjacency in adjacencies:
        neighbors[adjacency.first_face_candidate_index].add(
            adjacency.second_face_candidate_index
        )
        neighbors[adjacency.second_face_candidate_index].add(
            adjacency.first_face_candidate_index
        )

    unvisited = set(neighbors)
    components: list[ImportedSolidFaceComponent] = []
    for validation in participating_faces:
        start_face = validation.face_candidate.face_candidate_index
        if start_face not in unvisited:
            continue
        queue = [start_face]
        unvisited.remove(start_face)
        component_faces: list[int] = []
        while queue:
            current = queue.pop(0)
            component_faces.append(current)
            adjacent_faces = sorted(
                neighbors[current] & unvisited,
                key=face_order.__getitem__,
            )
            for adjacent_face in adjacent_faces:
                unvisited.remove(adjacent_face)
                queue.append(adjacent_face)
        component_faces.sort(key=face_order.__getitem__)
        components.append(
            ImportedSolidFaceComponent(
                component_index=len(components),
                face_candidate_indices=tuple(component_faces),
                face_count=len(component_faces),
            )
        )
    return tuple(components)


def validate_imported_solid_shell_topology(
    face_validation_result: ImportedSolidFaceCandidateValidationResult,
) -> ImportedSolidShellTopologyResult:
    """Validate cross-face topology without recomputing any geometry."""

    entries = _validate_source_models(face_validation_result)
    participating_validations = tuple(
        entry.validation
        for entry in entries
        if entry.validation is not None
        and entry.validation.passes_provisional_polygon_checks
    )

    directed_edges: list[ImportedSolidDirectedFaceEdge] = []
    shell_edge_incidence_lists: dict[
        tuple[int, int], list[ImportedSolidDirectedFaceEdge]
    ] = {}
    shell_edge_keys: list[tuple[int, int]] = []

    for validation in participating_validations:
        face_candidate: ImportedSolidFaceCandidate = validation.face_candidate
        vertices = face_candidate.ordered_incident_vertices
        for edge_index, start_incident_vertex in enumerate(vertices):
            end_incident_vertex = vertices[(edge_index + 1) % len(vertices)]
            start_vertex_index = start_incident_vertex.vertex_index
            end_vertex_index = end_incident_vertex.vertex_index
            directed_edge = ImportedSolidDirectedFaceEdge(
                face_candidate_index=face_candidate.face_candidate_index,
                plane_index=face_candidate.plane_index,
                edge_index=edge_index,
                start_vertex_index=start_vertex_index,
                end_vertex_index=end_vertex_index,
                start_incident_vertex=start_incident_vertex,
                end_incident_vertex=end_incident_vertex,
                source_face_validation=validation,
            )
            directed_edges.append(directed_edge)
            edge_key = (
                min(start_vertex_index, end_vertex_index),
                max(start_vertex_index, end_vertex_index),
            )
            if edge_key not in shell_edge_incidence_lists:
                shell_edge_incidence_lists[edge_key] = []
                shell_edge_keys.append(edge_key)
            shell_edge_incidence_lists[edge_key].append(directed_edge)

    shell_edges: list[ImportedSolidShellEdge] = []
    face_adjacencies: list[ImportedSolidFaceAdjacency] = []
    for edge_index, edge_key in enumerate(shell_edge_keys):
        incidences = tuple(shell_edge_incidence_lists[edge_key])
        incidence_count = len(incidences)
        is_boundary = incidence_count == 1
        is_two_face_shared = incidence_count == 2
        is_non_manifold = incidence_count > 2
        orientation_consistent = (
            is_two_face_shared
            and _opposite_directions(incidences[0], incidences[1])
        )
        shell_edge = ImportedSolidShellEdge(
            edge_index=edge_index,
            vertex_indices=edge_key,
            incidences=incidences,
            incidence_count=incidence_count,
            is_boundary=is_boundary,
            is_two_face_shared=is_two_face_shared,
            is_non_manifold=is_non_manifold,
            has_consistent_opposite_orientation=orientation_consistent,
        )
        shell_edges.append(shell_edge)
        if is_two_face_shared:
            first_face = incidences[0].face_candidate_index
            second_face = incidences[1].face_candidate_index
            if first_face != second_face:
                ordered_faces = sorted((first_face, second_face))
                face_adjacencies.append(
                    ImportedSolidFaceAdjacency(
                        shell_edge_index=edge_index,
                        first_face_candidate_index=ordered_faces[0],
                        second_face_candidate_index=ordered_faces[1],
                        orientation_consistent=orientation_consistent,
                    )
                )

    shell_edges_tuple = tuple(shell_edges)
    boundary_edges = tuple(edge for edge in shell_edges_tuple if edge.is_boundary)
    non_manifold_edges = tuple(
        edge for edge in shell_edges_tuple if edge.is_non_manifold
    )
    orientation_conflict_edges = tuple(
        edge
        for edge in shell_edges_tuple
        if edge.is_two_face_shared
        and not edge.has_consistent_opposite_orientation
    )
    face_adjacencies_tuple = tuple(face_adjacencies)
    face_components = _build_components(
        participating_validations,
        face_adjacencies_tuple,
    )

    participating_face_count = len(participating_validations)
    boundary_edge_count = len(boundary_edges)
    non_manifold_edge_count = len(non_manifold_edges)
    orientation_conflict_edge_count = len(orientation_conflict_edges)
    connected_component_count = len(face_components)
    all_source_faces_available_and_passed = bool(entries) and all(
        entry.validation is not None
        and entry.validation.passes_provisional_polygon_checks
        for entry in entries
    )
    is_single_connected_component = (
        participating_face_count > 0 and connected_component_count == 1
    )
    is_closed_two_manifold = (
        participating_face_count > 0
        and boundary_edge_count == 0
        and non_manifold_edge_count == 0
        and all(edge.incidence_count == 2 for edge in shell_edges_tuple)
    )
    has_consistent_shared_edge_orientation = (
        participating_face_count > 0 and orientation_conflict_edge_count == 0
    )
    forms_single_closed_oriented_shell = (
        all_source_faces_available_and_passed
        and is_single_connected_component
        and is_closed_two_manifold
        and has_consistent_shared_edge_orientation
    )

    topology = ImportedSolidShellTopology(
        solid_ref=face_validation_result.solid_ref,
        source_face_validation_result=face_validation_result,
        participating_face_validations=participating_validations,
        directed_edges=tuple(directed_edges),
        shell_edges=shell_edges_tuple,
        face_adjacencies=face_adjacencies_tuple,
        face_components=face_components,
        boundary_edges=boundary_edges,
        non_manifold_edges=non_manifold_edges,
        orientation_conflict_edges=orientation_conflict_edges,
        source_plane_count=face_validation_result.plane_count,
        participating_face_count=participating_face_count,
        directed_edge_count=len(directed_edges),
        shell_edge_count=len(shell_edges_tuple),
        boundary_edge_count=boundary_edge_count,
        non_manifold_edge_count=non_manifold_edge_count,
        orientation_conflict_edge_count=orientation_conflict_edge_count,
        connected_component_count=connected_component_count,
        all_source_faces_available_and_passed=all_source_faces_available_and_passed,
        is_single_connected_component=is_single_connected_component,
        is_closed_two_manifold=is_closed_two_manifold,
        has_consistent_shared_edge_orientation=has_consistent_shared_edge_orientation,
        forms_single_closed_oriented_shell=forms_single_closed_oriented_shell,
    )

    shell_diagnostics: list[GeometryDiagnostic] = []
    if participating_face_count == 0:
        shell_diagnostics.append(
            _shell_diagnostic(
                VMF_GEOMETRY_SOLID_SHELL_NO_PARTICIPATING_FACES,
                "No provisional face validation passed the C4B polygon checks",
                topology.solid_ref,
            )
        )
    if (entries or topology.source_plane_count > 0) and not all_source_faces_available_and_passed:
        shell_diagnostics.append(
            _shell_diagnostic(
                VMF_GEOMETRY_SOLID_SHELL_INCOMPLETE_FACE_SET,
                "One or more source face validations are unavailable or failed",
                topology.solid_ref,
            )
        )
    if boundary_edge_count:
        shell_diagnostics.append(
            _shell_diagnostic(
                VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES,
                f"Shell topology contains {boundary_edge_count} open edge(s)",
                topology.solid_ref,
            )
        )
    if non_manifold_edge_count:
        shell_diagnostics.append(
            _shell_diagnostic(
                VMF_GEOMETRY_SOLID_SHELL_NON_MANIFOLD_EDGES,
                f"Shell topology contains {non_manifold_edge_count} non-manifold edge(s)",
                topology.solid_ref,
            )
        )
    if orientation_conflict_edge_count:
        shell_diagnostics.append(
            _shell_diagnostic(
                VMF_GEOMETRY_SOLID_SHELL_ORIENTATION_CONFLICT,
                (
                    "Shell topology contains "
                    f"{orientation_conflict_edge_count} shared edge(s) "
                    "with same-direction incidences"
                ),
                topology.solid_ref,
            )
        )
    if connected_component_count > 1:
        shell_diagnostics.append(
            _shell_diagnostic(
                VMF_GEOMETRY_SOLID_SHELL_DISCONNECTED,
                f"Participating faces form {connected_component_count} disconnected components",
                topology.solid_ref,
            )
        )

    return ImportedSolidShellTopologyResult(
        topology=topology,
        diagnostics=face_validation_result.diagnostics + tuple(shell_diagnostics),
    )


__all__ = [
    "ImportedSolidDirectedFaceEdge",
    "ImportedSolidFaceAdjacency",
    "ImportedSolidFaceComponent",
    "ImportedSolidShellEdge",
    "ImportedSolidShellTopology",
    "ImportedSolidShellTopologyResult",
    "VMF_GEOMETRY_SOLID_SHELL_DISCONNECTED",
    "VMF_GEOMETRY_SOLID_SHELL_INCOMPLETE_FACE_SET",
    "VMF_GEOMETRY_SOLID_SHELL_NO_PARTICIPATING_FACES",
    "VMF_GEOMETRY_SOLID_SHELL_NON_MANIFOLD_EDGES",
    "VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES",
    "VMF_GEOMETRY_SOLID_SHELL_ORIENTATION_CONFLICT",
    "validate_imported_solid_shell_topology",
]
