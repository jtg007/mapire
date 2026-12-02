"""Focused tests for PHA-C4E imported-solid spatial bounds."""

from dataclasses import FrozenInstanceError, replace
from inspect import signature
import math

import pytest

import core.imported_map.geometry as geometry_module
import core.imported_map.solid_bounds as solid_bounds_module
import core.imported_map.solid_geometry as solid_geometry_module
import core.imported_map.solid_validation as solid_validation_module
from core.imported_map import (
    AxisAlignedBounds3D,
    Point3D,
    VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES,
    Vector3D,
    compute_imported_solid_spatial_summary,
    validate_imported_solid_convexity_and_volume,
    validate_imported_solid_shell_topology,
)
from tests.test_imported_solid_face_candidates import _cube_plane_set
from tests.test_imported_solid_validation import (
    _c4b_for_plane_set,
    _cube_c4d_source as _cube_c4d_shell,
    _tetrahedron_c4d_source as _tetrahedron_c4d_shell,
    _translated_cube_plane_set,
)
from tests.test_imported_solid_shell_topology import _remove_face_validation


def _c4d_result_for_plane_set(plane_set):
    return validate_imported_solid_convexity_and_volume(
        validate_imported_solid_shell_topology(_c4b_for_plane_set(plane_set)),
        volume_epsilon=1e-9,
    )


def _cube_c4d_result():
    return validate_imported_solid_convexity_and_volume(
        _cube_c4d_shell(),
        volume_epsilon=1e-9,
    )


def _tetrahedron_c4d_result():
    return validate_imported_solid_convexity_and_volume(
        _tetrahedron_c4d_shell(),
        volume_epsilon=1e-9,
    )


def _replace_participating_incidences(result, incidences):
    validation = result.validation
    assert validation is not None
    return replace(
        result,
        validation=replace(
            validation,
            participating_vertex_incidences=tuple(incidences),
            participating_vertex_count=len(incidences),
        ),
    )


def _replace_validation(result, **changes):
    validation = result.validation
    assert validation is not None
    return replace(result, validation=replace(validation, **changes))


def test_absent_c4d_validation_returns_no_summary_and_preserves_diagnostics() -> None:
    c4d_result = _cube_c4d_result()
    absent_result = replace(c4d_result, validation=None)

    result = compute_imported_solid_spatial_summary(absent_result)

    assert result.summary is None
    assert result.source_geometry_validation_result is absent_result
    assert result.diagnostics is absent_result.diagnostics


def test_absent_validation_does_not_inspect_coordinates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    c4d_result = replace(_cube_c4d_result(), validation=None)

    def fail_if_called(*args: object, **kwargs: object) -> object:
        raise AssertionError("absent C4D validation must not inspect geometry")

    monkeypatch.setattr(solid_bounds_module, "_validate_input", fail_if_called)
    monkeypatch.setattr(solid_bounds_module, "_build_bounds", fail_if_called)

    result = compute_imported_solid_spatial_summary(c4d_result)

    assert result.summary is None


def test_cube_bounds_and_all_derived_values_are_exact() -> None:
    c4d_result = _cube_c4d_result()

    result = compute_imported_solid_spatial_summary(c4d_result)

    assert result.summary is not None
    summary = result.summary
    assert summary.bounds == AxisAlignedBounds3D(
        minimum=Point3D(0, 0, 0),
        maximum=Point3D(128, 128, 128),
        size=Vector3D(128, 128, 128),
        center=Point3D(64, 64, 64),
        half_extents=Vector3D(64, 64, 64),
        diagonal_length=math.sqrt(3 * 128**2),
        volume=2097152,
    )
    assert summary.participating_vertex_count == 8
    assert summary.enclosed_absolute_volume == pytest.approx(2097152.0)
    assert summary.bounds_volume == 2097152
    assert summary.source_forms_closed_convex_non_degenerate_candidate


def test_positive_negative_crossing_and_decimal_coordinates_are_preserved() -> None:
    result = compute_imported_solid_spatial_summary(
        _c4d_result_for_plane_set(
            _translated_cube_plane_set((-200.5, -300.25, 10.125))
        )
    )

    assert result.summary is not None
    bounds = result.summary.bounds
    assert bounds.minimum == Point3D(-200.5, -300.25, 10.125)
    assert bounds.maximum == Point3D(-72.5, -172.25, 138.125)
    assert bounds.size == Vector3D(128.0, 128.0, 128.0)
    assert bounds.center == Point3D(-136.5, -236.25, 74.125)
    assert bounds.half_extents == Vector3D(64.0, 64.0, 64.0)
    assert bounds.volume == 2097152.0


def test_crossing_zero_preserves_negative_and_positive_world_coordinates() -> None:
    result = compute_imported_solid_spatial_summary(
        _c4d_result_for_plane_set(
            _translated_cube_plane_set((-64.5, -64.5, -64.5))
        )
    )

    assert result.summary is not None
    assert result.summary.bounds.minimum == Point3D(-64.5, -64.5, -64.5)
    assert result.summary.bounds.maximum == Point3D(63.5, 63.5, 63.5)
    assert result.summary.bounds.center == Point3D(-0.5, -0.5, -0.5)
    assert result.summary.bounds.volume == 2097152.0


def test_one_point_defensive_input_produces_zero_size_bounds() -> None:
    c4d_result = _cube_c4d_result()
    validation = c4d_result.validation
    assert validation is not None
    defensive = _replace_participating_incidences(
        c4d_result,
        (validation.participating_vertex_incidences[0],),
    )

    result = compute_imported_solid_spatial_summary(defensive)

    assert result.summary is not None
    assert result.summary.bounds.minimum == Point3D(0, 128, 128)
    assert result.summary.bounds.maximum == Point3D(0, 128, 128)
    assert result.summary.bounds.size == Vector3D(0, 0, 0)
    assert result.summary.bounds.center == Point3D(0, 128, 128)
    assert result.summary.bounds.half_extents == Vector3D(0, 0, 0)
    assert result.summary.bounds.diagonal_length == 0
    assert result.summary.bounds.volume == 0


def test_two_point_defensive_input_produces_correct_minimum_and_maximum() -> None:
    c4d_result = _cube_c4d_result()
    validation = c4d_result.validation
    assert validation is not None
    first, second = validation.participating_vertex_incidences[0:2]
    defensive = _replace_participating_incidences(
        c4d_result,
        (second, first),
    )

    result = compute_imported_solid_spatial_summary(defensive)

    assert result.summary is not None
    assert result.summary.bounds.minimum == Point3D(0, 0, 128)
    assert result.summary.bounds.maximum == Point3D(0, 128, 128)
    assert result.summary.bounds.size == Vector3D(0, 128, 0)
    assert result.summary.bounds.volume == 0


def test_vertex_order_does_not_change_numeric_bounds_but_is_retained() -> None:
    c4d_result = _cube_c4d_result()
    validation = c4d_result.validation
    assert validation is not None
    original = validation.participating_vertex_incidences
    reordered = _replace_participating_incidences(
        c4d_result,
        tuple(reversed(original)),
    )

    result = compute_imported_solid_spatial_summary(reordered)

    assert result.summary is not None
    assert result.summary.bounds.minimum == Point3D(0, 0, 0)
    assert result.summary.bounds.maximum == Point3D(128, 128, 128)
    assert result.summary.participating_vertex_incidences == tuple(reversed(original))
    assert all(
        actual is expected
        for actual, expected in zip(
            result.summary.participating_vertex_incidences,
            reversed(original),
        )
    )


def test_tetrahedron_bounds_are_independent_from_enclosed_volume() -> None:
    c4d_result = _tetrahedron_c4d_result()
    result = compute_imported_solid_spatial_summary(c4d_result)

    assert result.summary is not None
    assert result.summary.bounds.minimum == Point3D(0, 0, 0)
    assert result.summary.bounds.maximum == Point3D(1, 1, 1)
    assert result.summary.bounds.volume == 1
    assert result.summary.enclosed_absolute_volume == pytest.approx(1 / 6)
    assert result.summary.bounds_volume != result.summary.enclosed_absolute_volume


def test_combined_c4d_verdict_and_all_source_objects_remain_accessible() -> None:
    c4d_result = _cube_c4d_result()
    result = compute_imported_solid_spatial_summary(c4d_result)

    assert result.summary is not None
    summary = result.summary
    assert summary.source_geometry_validation is c4d_result.validation
    assert summary.solid_ref is (
        c4d_result.source_shell_topology_result.topology.solid_ref
    )
    assert summary.participating_vertex_incidences is (
        c4d_result.validation.participating_vertex_incidences
    )
    assert (
        result.source_geometry_validation_result.source_shell_topology_result
        is c4d_result.source_shell_topology_result
    )
    assert result.diagnostics is c4d_result.diagnostics
    for incidence in summary.participating_vertex_incidences:
        assert incidence.vertex_candidate.point is not None
        assert incidence.vertex_candidate.source_group is not None
        assert all(
            relation.solid_plane.source_ref
            for relation in incidence.all_relations
        )
        assert all(
            relation.solid_plane.side.source_ref is relation.solid_plane.source_ref
            for relation in incidence.all_relations
        )


def test_canonical_point_objects_and_source_incidences_are_retained() -> None:
    c4d_result = _cube_c4d_result()
    validation = c4d_result.validation
    assert validation is not None

    result = compute_imported_solid_spatial_summary(c4d_result)

    assert result.summary is not None
    for actual, expected in zip(
        result.summary.participating_vertex_incidences,
        validation.participating_vertex_incidences,
    ):
        assert actual is expected
        assert actual.vertex_candidate.point is expected.vertex_candidate.point


def test_false_source_combined_verdict_is_preserved_without_reinterpretation() -> None:
    c4d_result = _replace_validation(
        _cube_c4d_result(),
        forms_closed_convex_non_degenerate_solid_candidate=False,
    )

    result = compute_imported_solid_spatial_summary(c4d_result)

    assert result.summary is not None
    assert not result.summary.source_forms_closed_convex_non_degenerate_candidate
    assert result.summary.bounds.volume == 2097152


def test_missing_and_duplicate_source_ids_remain_provenance_distinguishable() -> None:
    source = _cube_plane_set()
    missing_ref = replace(
        source.solid_ref,
        object_id=None,
        entity_id=None,
        solid_id=None,
    )
    missing_planes = tuple(
        replace(
            solid_plane,
            side=replace(
                solid_plane.side,
                side_id=None,
                source_ref=replace(
                    solid_plane.side.source_ref,
                    object_id=None,
                    entity_id=None,
                    solid_id=None,
                    side_id=None,
                ),
            ),
            source_ref=replace(
                solid_plane.source_ref,
                object_id=None,
                entity_id=None,
                solid_id=None,
                side_id=None,
            ),
        )
        for solid_plane in source.planes
    )
    missing_source = replace(source, solid_ref=missing_ref, planes=missing_planes)
    missing_result = compute_imported_solid_spatial_summary(
        _c4d_result_for_plane_set(missing_source)
    )
    assert missing_result.summary is not None
    missing_topology = (
        missing_result.summary.source_geometry_validation
        .source_shell_topology_result.topology
    )
    assert missing_topology.solid_ref.solid_id is None
    assert all(
        plane.source_ref.solid_id is None
        and plane.source_ref.side_id is None
        and plane.side.source_ref.solid_id is None
        and plane.side.source_ref.side_id is None
        for plane in missing_topology.source_face_validation_result
        .source_build_result.source_plane_incidence_set.source_plane_set.planes
    )

    duplicate_planes = tuple(
        replace(
            solid_plane,
            side=replace(
                solid_plane.side,
                side_id="same-side",
                source_ref=replace(
                    solid_plane.side.source_ref,
                    object_id="same-object",
                    side_id="same-side",
                    occurrence=index,
                ),
            ),
            source_ref=replace(
                solid_plane.source_ref,
                object_id="same-object",
                side_id="same-side",
                occurrence=index,
            ),
        )
        for index, solid_plane in enumerate(source.planes)
    )
    duplicate_source = replace(source, planes=duplicate_planes)
    duplicate_result = compute_imported_solid_spatial_summary(
        _c4d_result_for_plane_set(duplicate_source)
    )
    assert duplicate_result.summary is not None
    duplicate_source_planes = (
        duplicate_result.summary.source_geometry_validation
        .source_shell_topology_result.topology
        .source_face_validation_result.source_build_result
        .source_plane_incidence_set.source_plane_set.planes
    )
    assert [plane.source_ref.occurrence for plane in duplicate_source_planes] == [
        0,
        1,
        2,
        3,
        4,
        5,
    ]
    assert len(
        {plane.source_ref.occurrence for plane in duplicate_source_planes}
    ) == 6


def test_repeated_calls_are_deterministic_and_inputs_remain_unchanged() -> None:
    source = _cube_c4d_result()
    before = source

    first = compute_imported_solid_spatial_summary(source)
    second = compute_imported_solid_spatial_summary(source)

    assert first == second
    assert source == before


def test_result_models_are_immutable() -> None:
    result = compute_imported_solid_spatial_summary(_cube_c4d_result())
    assert result.summary is not None

    with pytest.raises(FrozenInstanceError):
        result.summary.bounds.volume = 0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        result.summary.participating_vertex_count = 0  # type: ignore[misc]


def test_public_api_has_no_epsilon_parameter() -> None:
    parameters = signature(compute_imported_solid_spatial_summary).parameters
    assert tuple(parameters) == ("geometry_validation_result",)


def test_no_geometry_reclassification_or_volume_recalculation_occurs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    c4d_result = _cube_c4d_result()

    def fail_if_called(*args: object, **kwargs: object) -> object:
        raise AssertionError("C4E must consume existing C4D geometry")

    for module, name in (
        (geometry_module, "signed_distance_to_plane"),
        (geometry_module, "classify_point_against_plane"),
        (solid_geometry_module, "classify_intersection_candidate_against_solid_planes"),
        (solid_geometry_module, "classify_solid_intersection_candidates"),
        (solid_geometry_module, "evaluate_solid_candidate_halfspace_containment"),
        (solid_geometry_module, "enumerate_solid_plane_intersections"),
        (solid_geometry_module, "build_imported_solid_face_candidates"),
        (solid_validation_module, "_triangle_signed_volume"),
        (solid_validation_module, "validate_imported_solid_convexity_and_volume"),
    ):
        monkeypatch.setattr(module, name, fail_if_called, raising=False)

    result = compute_imported_solid_spatial_summary(c4d_result)

    assert result.summary is not None
    assert result.summary.bounds.volume == 2097152


def test_open_c4d_result_has_no_summary_and_preserves_diagnostics() -> None:
    shell_result = validate_imported_solid_shell_topology(
        _remove_face_validation(
            _c4b_for_plane_set(_cube_plane_set()),
            0,
        )
    )
    c4d_result = validate_imported_solid_convexity_and_volume(
        shell_result,
        volume_epsilon=1e-9,
    )

    result = compute_imported_solid_spatial_summary(c4d_result)

    assert result.summary is None
    assert result.diagnostics is c4d_result.diagnostics
    assert VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES in [
        diagnostic.code for diagnostic in result.diagnostics
    ]


def test_zero_participating_vertices_raise_without_partial_summary() -> None:
    c4d_result = _cube_c4d_result()
    malformed = _replace_participating_incidences(c4d_result, ())

    with pytest.raises(ValueError, match="at least one participating vertex"):
        compute_imported_solid_spatial_summary(malformed)


def test_participating_vertex_count_mismatch_raises() -> None:
    c4d_result = _cube_c4d_result()
    validation = c4d_result.validation
    assert validation is not None
    malformed = replace(
        c4d_result,
        validation=replace(
            validation,
            participating_vertex_count=validation.participating_vertex_count + 1,
        ),
    )

    with pytest.raises(ValueError, match="count does not match"):
        compute_imported_solid_spatial_summary(malformed)


def test_malformed_input_is_not_repaired_and_returns_no_partial_summary() -> None:
    original = _cube_c4d_result()
    validation = original.validation
    assert validation is not None
    malformed = replace(
        original,
        validation=replace(
            validation,
            participating_vertex_count=validation.participating_vertex_count + 1,
        ),
    )

    with pytest.raises(ValueError):
        compute_imported_solid_spatial_summary(malformed)

    assert malformed == replace(
        original,
        validation=replace(
            validation,
            participating_vertex_count=validation.participating_vertex_count + 1,
        ),
    )


def test_nonfinite_participating_coordinate_raises() -> None:
    c4d_result = _cube_c4d_result()
    validation = c4d_result.validation
    assert validation is not None
    original = validation.participating_vertex_incidences[0]
    malformed_incidence = replace(
        original,
        vertex_candidate=replace(
            original.vertex_candidate,
            point=Point3D(math.nan, 0, 0),
        ),
    )
    malformed = _replace_participating_incidences(
        c4d_result,
        (malformed_incidence,) + validation.participating_vertex_incidences[1:],
    )

    with pytest.raises(ValueError, match="finite"):
        compute_imported_solid_spatial_summary(malformed)


def test_inconsistent_source_validation_identity_raises() -> None:
    original = _cube_c4d_result()
    other = _cube_c4d_result()
    validation = original.validation
    assert validation is not None
    malformed = replace(
        original,
        validation=replace(
            validation,
            source_shell_topology_result=other,
        ),
    )

    with pytest.raises(ValueError, match="source validation result"):
        compute_imported_solid_spatial_summary(malformed)


def test_mismatched_solid_provenance_raises() -> None:
    original = _cube_c4d_result()
    validation = original.validation
    assert validation is not None
    malformed = replace(
        original,
        validation=replace(
            validation,
            solid_ref=replace(
                validation.solid_ref,
                occurrence=validation.solid_ref.occurrence + 1,
            ),
        ),
    )

    with pytest.raises(ValueError, match="provenance"):
        compute_imported_solid_spatial_summary(malformed)


@pytest.mark.parametrize("absolute_volume", [math.nan, math.inf, -math.inf, -1.0])
def test_invalid_source_absolute_volume_raises(absolute_volume: float) -> None:
    malformed = _replace_validation(
        _cube_c4d_result(),
        absolute_volume=absolute_volume,
    )

    with pytest.raises(ValueError, match="absolute volume"):
        compute_imported_solid_spatial_summary(malformed)
