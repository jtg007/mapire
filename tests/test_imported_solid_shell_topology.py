"""Focused tests for PHA-C4C imported-solid shell topology."""

from dataclasses import FrozenInstanceError, replace
from inspect import signature

import pytest

import core.imported_map.shell_topology as shell_topology_module
from core.imported_map import (
    ImportedSolidFaceCandidateValidationResult,
    Point3D,
    SourceRef,
    VMF_GEOMETRY_SOLID_SHELL_DISCONNECTED,
    VMF_GEOMETRY_SOLID_SHELL_INCOMPLETE_FACE_SET,
    VMF_GEOMETRY_SOLID_SHELL_NO_PARTICIPATING_FACES,
    VMF_GEOMETRY_SOLID_SHELL_NON_MANIFOLD_EDGES,
    VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES,
    VMF_GEOMETRY_SOLID_SHELL_ORIENTATION_CONFLICT,
    VMF_GEOMETRY_FACE_CANDIDATE_TOO_FEW_VERTICES,
    build_imported_solid_face_candidates,
    classify_solid_intersection_candidates,
    describe_imported_solid_plane_vertex_candidate_incidence,
    describe_imported_solid_vertex_candidate_set_plane_incidence,
    enumerate_solid_plane_intersections,
    evaluate_solid_candidate_halfspace_containment,
    group_satisfying_candidate_positions,
    materialize_imported_solid_vertex_candidates,
    partition_solid_candidate_containment,
    validate_imported_solid_face_candidates,
    validate_imported_solid_shell_topology,
)
from tests.test_imported_solid_face_candidates import (
    _cube_plane_set,
    _direct_incidence_set,
)


def _cube_c4b() -> ImportedSolidFaceCandidateValidationResult:
    plane_set = _cube_plane_set()
    raw = enumerate_solid_plane_intersections(plane_set, determinant_epsilon=0.0)
    classified = classify_solid_intersection_candidates(raw, plane_set, epsilon=1e-9)
    contained = evaluate_solid_candidate_halfspace_containment(classified)
    partition = partition_solid_candidate_containment(contained)
    grouped = group_satisfying_candidate_positions(partition, position_epsilon=1e-9)
    assert grouped.grouping is not None
    vertex_set = materialize_imported_solid_vertex_candidates(grouped.grouping)
    vertex_incidence = describe_imported_solid_vertex_candidate_set_plane_incidence(
        vertex_set
    )
    plane_incidence = describe_imported_solid_plane_vertex_candidate_incidence(
        plane_set,
        vertex_incidence,
    )
    build_result = build_imported_solid_face_candidates(plane_incidence)
    return validate_imported_solid_face_candidates(
        build_result,
        polygon_epsilon=1e-9,
    )


def _single_triangle_c4b() -> ImportedSolidFaceCandidateValidationResult:
    source = _direct_incidence_set(
        ((Point3D(0, 0, 0), Point3D(1, 0, 0), Point3D(0, 1, 0)),)
    )
    build_result = build_imported_solid_face_candidates(source)
    return validate_imported_solid_face_candidates(
        build_result,
        polygon_epsilon=0.0,
    )


def _replace_face_cycle(
    result: ImportedSolidFaceCandidateValidationResult,
    face_position: int,
    vertex_indices: tuple[int, ...],
) -> ImportedSolidFaceCandidateValidationResult:
    entry = result.entries[face_position]
    validation = entry.validation
    assert validation is not None
    face = validation.face_candidate
    by_index = {
        incident.vertex_index: incident
        for plane_incidence in result.source_build_result.source_plane_incidence_set.plane_incidences
        for incident in plane_incidence.incident_vertices
    }
    ordered_incidents = tuple(by_index[index] for index in vertex_indices)
    replacement_face = replace(
        face,
        ordered_incident_vertices=ordered_incidents,
        vertex_count=len(ordered_incidents),
    )
    replacement_local_vertices = tuple(
        replace(
            local_vertex,
            ordered_index=index,
            source_incident_vertex=incident,
        )
        for index, (local_vertex, incident) in enumerate(
            zip(validation.local_vertices, ordered_incidents)
        )
    )
    replacement_validation = replace(
        validation,
        face_candidate=replacement_face,
        local_vertices=replacement_local_vertices,
    )
    build_result = result.source_build_result
    build_entries = list(build_result.entries)
    build_entries[face_position] = replace(
        build_entries[face_position],
        face_candidate=replacement_face,
    )
    face_candidates = list(build_result.face_candidates)
    face_candidates[replacement_face.face_candidate_index] = replacement_face
    replacement_build = replace(
        build_result,
        entries=tuple(build_entries),
        face_candidates=tuple(face_candidates),
    )
    entries = list(result.entries)
    entries[face_position] = replace(
        entries[face_position],
        source_build_entry=replacement_build.entries[face_position],
        validation=replacement_validation,
    )
    validations = list(result.validations)
    validation_position = next(
        index
        for index, candidate_validation in enumerate(validations)
        if candidate_validation.face_candidate.face_candidate_index
        == replacement_face.face_candidate_index
    )
    validations[validation_position] = replacement_validation
    return replace(
        result,
        source_build_result=replacement_build,
        entries=tuple(entries),
        validations=tuple(validations),
    )


def _remove_face_validation(
    result: ImportedSolidFaceCandidateValidationResult,
    face_position: int,
) -> ImportedSolidFaceCandidateValidationResult:
    entries = list(result.entries)
    entries[face_position] = replace(entries[face_position], validation=None)
    validations = tuple(
        entry.validation
        for entry in entries
        if entry.validation is not None
    )
    return replace(result, entries=tuple(entries), validations=validations)


def _fail_face_validation(
    result: ImportedSolidFaceCandidateValidationResult,
    face_position: int,
) -> ImportedSolidFaceCandidateValidationResult:
    entry = result.entries[face_position]
    validation = entry.validation
    assert validation is not None
    failed = replace(validation, passes_provisional_polygon_checks=False)
    entries = list(result.entries)
    entries[face_position] = replace(entry, validation=failed)
    validations = list(result.validations)
    validation_position = next(
        index
        for index, candidate_validation in enumerate(validations)
        if candidate_validation.face_candidate.face_candidate_index
        == validation.face_candidate.face_candidate_index
    )
    validations[validation_position] = failed
    return replace(result, entries=tuple(entries), validations=tuple(validations))


def _different_ref(source_ref: SourceRef) -> SourceRef:
    return replace(source_ref, occurrence=source_ref.occurrence + 100)


def test_empty_input_reports_no_participating_faces_and_no_shell_claim() -> None:
    source = _direct_incidence_set(())
    build_result = build_imported_solid_face_candidates(source)
    face_result = validate_imported_solid_face_candidates(
        build_result,
        polygon_epsilon=0.0,
    )

    result = validate_imported_solid_shell_topology(face_result)

    topology = result.topology
    assert topology.source_face_validation_result is face_result
    assert topology.source_plane_count == 0
    assert topology.participating_face_count == 0
    assert topology.directed_edges == ()
    assert topology.shell_edges == ()
    assert topology.face_components == ()
    assert not topology.all_source_faces_available_and_passed
    assert not topology.is_single_connected_component
    assert not topology.is_closed_two_manifold
    assert not topology.has_consistent_shared_edge_orientation
    assert not topology.forms_single_closed_oriented_shell
    assert [diagnostic.code for diagnostic in result.diagnostics] == [
        VMF_GEOMETRY_SOLID_SHELL_NO_PARTICIPATING_FACES
    ]


def test_existing_c4b_diagnostics_are_preserved_before_shell_diagnostics() -> None:
    source = _direct_incidence_set(((),))
    build_result = build_imported_solid_face_candidates(source)
    face_result = validate_imported_solid_face_candidates(
        build_result,
        polygon_epsilon=0.0,
    )

    result = validate_imported_solid_shell_topology(face_result)

    assert [diagnostic.code for diagnostic in result.diagnostics] == [
        VMF_GEOMETRY_FACE_CANDIDATE_TOO_FEW_VERTICES,
        VMF_GEOMETRY_SOLID_SHELL_NO_PARTICIPATING_FACES,
        VMF_GEOMETRY_SOLID_SHELL_INCOMPLETE_FACE_SET,
    ]
    assert result.diagnostics[0] is face_result.diagnostics[0]


def test_one_passed_triangle_has_three_boundary_edges_and_cyclic_closure() -> None:
    result = validate_imported_solid_shell_topology(_single_triangle_c4b())

    topology = result.topology
    assert topology.participating_face_count == 1
    assert topology.directed_edge_count == 3
    assert topology.shell_edge_count == 3
    assert topology.boundary_edge_count == 3
    assert topology.non_manifold_edge_count == 0
    assert topology.face_adjacencies == ()
    assert topology.face_components[0].face_candidate_indices == (0,)
    assert not topology.is_closed_two_manifold
    assert topology.has_consistent_shared_edge_orientation
    assert [edge.edge_index for edge in topology.boundary_edges] == [0, 1, 2]
    directed = topology.directed_edges
    assert len(directed) == 3
    assert all(
        edge.end_vertex_index
        == directed[(edge.edge_index + 1) % len(directed)].start_vertex_index
        for edge in directed
    )
    assert [diagnostic.code for diagnostic in result.diagnostics] == [
        VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES
    ]


def test_cube_forms_one_closed_oriented_two_manifold_shell() -> None:
    result = validate_imported_solid_shell_topology(_cube_c4b())

    topology = result.topology
    assert topology.source_plane_count == 6
    assert topology.participating_face_count == 6
    assert topology.directed_edge_count == 24
    assert topology.shell_edge_count == 12
    assert topology.boundary_edge_count == 0
    assert topology.non_manifold_edge_count == 0
    assert topology.orientation_conflict_edge_count == 0
    assert topology.connected_component_count == 1
    assert topology.all_source_faces_available_and_passed
    assert topology.is_single_connected_component
    assert topology.is_closed_two_manifold
    assert topology.has_consistent_shared_edge_orientation
    assert topology.forms_single_closed_oriented_shell
    assert result.diagnostics == ()
    assert sum(edge.incidence_count for edge in topology.shell_edges) == 24


def test_cube_directed_edges_preserve_each_face_order_and_vertex_identity() -> None:
    face_result = _cube_c4b()
    result = validate_imported_solid_shell_topology(face_result)

    expected = [
        (
            validation.face_candidate.face_candidate_index,
            validation.face_candidate.plane_index,
            edge_index,
            validation.face_candidate.ordered_incident_vertices[edge_index].vertex_index,
            validation.face_candidate.ordered_incident_vertices[
                (edge_index + 1) % validation.face_candidate.vertex_count
            ].vertex_index,
        )
        for validation in face_result.validations
        for edge_index in range(validation.face_candidate.vertex_count)
    ]
    actual = [
        (
            edge.face_candidate_index,
            edge.plane_index,
            edge.edge_index,
            edge.start_vertex_index,
            edge.end_vertex_index,
        )
        for edge in result.topology.directed_edges
    ]
    assert actual == expected
    assert all(
        edge.start_incident_vertex.vertex_candidate.vertex_index
        == edge.start_vertex_index
        and edge.end_incident_vertex.vertex_candidate.vertex_index
        == edge.end_vertex_index
        for edge in result.topology.directed_edges
    )


def test_shell_edges_use_undirected_vertex_index_keys_and_first_occurrence_order() -> None:
    topology = validate_imported_solid_shell_topology(_cube_c4b()).topology

    assert [edge.edge_index for edge in topology.shell_edges] == list(range(12))
    expected_first_occurrences = []
    seen = set()
    for directed_edge in topology.directed_edges:
        key = tuple(sorted((directed_edge.start_vertex_index, directed_edge.end_vertex_index)))
        if key not in seen:
            expected_first_occurrences.append(key)
            seen.add(key)
    assert [edge.vertex_indices for edge in topology.shell_edges] == expected_first_occurrences
    assert all(edge.vertex_indices[0] < edge.vertex_indices[1] for edge in topology.shell_edges)
    assert all(
        edge.incidences[0].source_face_validation is not None
        for edge in topology.shell_edges
    )


def test_shared_edge_adjacency_retains_opposite_orientation() -> None:
    topology = validate_imported_solid_shell_topology(_cube_c4b()).topology

    shared = next(
        edge
        for edge in topology.shell_edges
        if edge.vertex_indices == (0, 1)
    )
    assert shared.incidence_count == 2
    assert shared.is_two_face_shared
    assert shared.has_consistent_opposite_orientation
    assert {
        incidence.face_candidate_index for incidence in shared.incidences
    } == {0, 2}
    adjacency = next(
        adjacency
        for adjacency in topology.face_adjacencies
        if adjacency.shell_edge_index == shared.edge_index
    )
    assert (adjacency.first_face_candidate_index, adjacency.second_face_candidate_index) == (0, 2)
    assert adjacency.orientation_consistent


def test_same_direction_shared_edge_is_an_orientation_conflict_and_still_adjacency() -> None:
    result = _replace_face_cycle(_cube_c4b(), 2, (1, 0, 4, 5))

    topology_result = validate_imported_solid_shell_topology(result)
    topology = topology_result.topology
    conflict = next(
        edge
        for edge in topology.orientation_conflict_edges
        if edge.vertex_indices == (0, 1)
    )
    assert conflict.incidence_count == 2
    assert not conflict.has_consistent_opposite_orientation
    assert any(
        adjacency.shell_edge_index == conflict.edge_index
        and not adjacency.orientation_consistent
        for adjacency in topology.face_adjacencies
    )
    assert not topology.forms_single_closed_oriented_shell
    assert [diagnostic.code for diagnostic in topology_result.diagnostics] == [
        VMF_GEOMETRY_SOLID_SHELL_ORIENTATION_CONFLICT
    ]


def test_failed_or_unavailable_faces_do_not_contribute_and_make_set_incomplete() -> None:
    failed = _fail_face_validation(_cube_c4b(), 0)
    unavailable = _remove_face_validation(failed, 1)

    result = validate_imported_solid_shell_topology(unavailable)
    topology = result.topology

    assert topology.participating_face_count == 4
    assert all(
        edge.face_candidate_index not in {0, 1}
        for edge in topology.directed_edges
    )
    assert not topology.all_source_faces_available_and_passed
    assert not topology.forms_single_closed_oriented_shell
    assert [diagnostic.code for diagnostic in result.diagnostics] == [
        VMF_GEOMETRY_SOLID_SHELL_INCOMPLETE_FACE_SET,
        VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES,
    ]


def test_three_face_incidences_are_non_manifold_without_discarding_an_incidence() -> None:
    result = _replace_face_cycle(_cube_c4b(), 5, (1, 0, 2, 3))

    topology_result = validate_imported_solid_shell_topology(result)
    topology = topology_result.topology
    non_manifold = next(
        edge
        for edge in topology.non_manifold_edges
        if edge.vertex_indices == (0, 1)
    )
    assert non_manifold.incidence_count == 3
    assert len(non_manifold.incidences) == 3
    assert [
        incidence.face_candidate_index for incidence in non_manifold.incidences
    ] == [0, 2, 5]
    assert not any(
        adjacency.shell_edge_index == non_manifold.edge_index
        for adjacency in topology.face_adjacencies
    )
    assert [diagnostic.code for diagnostic in topology_result.diagnostics] == [
        VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES,
        VMF_GEOMETRY_SOLID_SHELL_NON_MANIFOLD_EDGES,
        VMF_GEOMETRY_SOLID_SHELL_ORIENTATION_CONFLICT,
        VMF_GEOMETRY_SOLID_SHELL_DISCONNECTED,
    ]


def test_disconnected_components_are_source_ordered_and_isolated_faces_count() -> None:
    result = _remove_face_validation(_cube_c4b(), 2)
    result = _remove_face_validation(result, 3)
    result = _remove_face_validation(result, 4)
    result = _remove_face_validation(result, 5)

    topology_result = validate_imported_solid_shell_topology(result)
    topology = topology_result.topology
    assert topology.participating_face_count == 2
    assert topology.connected_component_count == 2
    assert [component.face_candidate_indices for component in topology.face_components] == [
        (0,),
        (1,),
    ]
    assert [diagnostic.code for diagnostic in topology_result.diagnostics] == [
        VMF_GEOMETRY_SOLID_SHELL_INCOMPLETE_FACE_SET,
        VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES,
        VMF_GEOMETRY_SOLID_SHELL_DISCONNECTED,
    ]


def test_structural_errors_raise_without_shell_diagnostics_or_partial_result() -> None:
    face_result = _single_triangle_c4b()
    face = face_result.validations[0].face_candidate
    malformed_face = replace(
        face,
        ordered_incident_vertices=(
            face.ordered_incident_vertices[0],
            face.ordered_incident_vertices[1],
            replace(face.ordered_incident_vertices[2], vertex_index=99),
        ),
    )
    validation = replace(
        face_result.validations[0],
        face_candidate=malformed_face,
    )
    build = face_result.source_build_result
    build_entry = replace(build.entries[0], face_candidate=malformed_face)
    replacement_build = replace(
        build,
        entries=(build_entry,),
        face_candidates=(malformed_face,),
    )
    entry = replace(
        face_result.entries[0],
        source_build_entry=build_entry,
        validation=validation,
    )
    malformed = replace(
        face_result,
        source_build_result=replacement_build,
        entries=(entry,),
        validations=(validation,),
    )

    with pytest.raises(ValueError, match="outside the retained source vertex set"):
        validate_imported_solid_shell_topology(malformed)


def test_duplicate_undirected_edge_within_face_is_rejected() -> None:
    result = _replace_face_cycle(_single_triangle_c4b(), 0, (0, 1, 0))

    with pytest.raises(ValueError, match="same undirected edge"):
        validate_imported_solid_shell_topology(result)


def test_zero_length_edge_by_index_is_rejected_without_coordinate_comparison() -> None:
    result = _single_triangle_c4b()
    face = result.validations[0].face_candidate
    first = face.ordered_incident_vertices[0]
    second = face.ordered_incident_vertices[1]
    malformed_face = replace(
        face,
        ordered_incident_vertices=(first, first, second),
    )
    validation = replace(
        result.validations[0],
        face_candidate=malformed_face,
        local_vertices=tuple(
            replace(
                local_vertex,
                ordered_index=index,
                source_incident_vertex=incident,
            )
            for index, (local_vertex, incident) in enumerate(
                zip(
                    result.validations[0].local_vertices,
                    malformed_face.ordered_incident_vertices,
                )
            )
        ),
    )
    build = result.source_build_result
    build_entry = replace(build.entries[0], face_candidate=malformed_face)
    replacement_build = replace(
        build,
        entries=(build_entry,),
        face_candidates=(malformed_face,),
    )
    entry = replace(
        result.entries[0],
        source_build_entry=build_entry,
        validation=validation,
    )
    malformed = replace(
        result,
        source_build_result=replacement_build,
        entries=(entry,),
        validations=(validation,),
    )

    with pytest.raises(ValueError, match="zero-length edge"):
        validate_imported_solid_shell_topology(malformed)


def test_provenance_mismatch_is_rejected() -> None:
    result = _single_triangle_c4b()
    malformed = replace(result, solid_ref=_different_ref(result.solid_ref))

    with pytest.raises(ValueError, match="different solid provenance"):
        validate_imported_solid_shell_topology(malformed)


def test_result_models_are_immutable_and_repeated_calls_are_deterministic() -> None:
    face_result = _cube_c4b()
    first = validate_imported_solid_shell_topology(face_result)
    second = validate_imported_solid_shell_topology(face_result)

    assert first == second
    with pytest.raises(FrozenInstanceError):
        first.topology = first.topology  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.topology.shell_edges = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.topology.shell_edges[0].incidences = ()  # type: ignore[misc]


def test_public_api_has_no_epsilon_or_tolerance_argument_and_no_brush_verdict() -> None:
    assert tuple(signature(validate_imported_solid_shell_topology).parameters) == (
        "face_validation_result",
    )
    topology = validate_imported_solid_shell_topology(_cube_c4b()).topology
    assert not hasattr(topology, "is_valid_brush")
    assert not hasattr(topology, "is_convex")
    assert not hasattr(topology, "volume")
    assert not hasattr(topology, "bounds")
    assert not hasattr(shell_topology_module, "classify_point_against_plane")
    assert not hasattr(shell_topology_module, "intersect_three_planes")
