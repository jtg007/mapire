"""Focused PHA-C5A tests for one-solid geometry orchestration."""

from dataclasses import FrozenInstanceError, replace
from inspect import signature

import pytest

import source.vmf_import.solid_analysis as analysis_module
from core.imported_map import (
    GeometryDiagnostic,
    ImportedSolidGeometryAnalysisConfig,
    Point3D,
    SourceRef,
    VMF_GEOMETRY_FACE_VALIDATION_EPSILON_INVALID,
    VMF_GEOMETRY_INTERSECTION_EPSILON_INVALID,
    VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID,
    VMF_GEOMETRY_SOLID_NOT_CONVEX,
    VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES,
    VMF_GEOMETRY_SOLID_VOLUME_EPSILON_INVALID,
    build_imported_solid_face_candidates,
    classify_solid_intersection_candidates,
    compute_imported_solid_spatial_summary,
    describe_imported_solid_plane_vertex_candidate_incidence,
    describe_imported_solid_vertex_candidate_set_plane_incidence,
    enumerate_solid_plane_intersections,
    evaluate_solid_candidate_halfspace_containment,
    group_satisfying_candidate_positions,
    materialize_imported_solid_vertex_candidates,
    partition_solid_candidate_containment,
    validate_imported_solid_convexity_and_volume,
    validate_imported_solid_face_candidates,
    validate_imported_solid_shell_topology,
)
from source.vmf_import import (
    analyze_imported_solid_geometry,
    parse_imported_solid_planes,
)


CUBE_PLANE_VALUES = (
    "(0 128 128) (128 128 128) (128 0 128)",
    "(0 0 0) (128 0 0) (128 128 0)",
    "(0 128 128) (0 0 128) (0 0 0)",
    "(128 128 0) (128 0 0) (128 0 128)",
    "(128 128 128) (0 128 128) (0 128 0)",
    "(128 0 0) (0 0 0) (0 0 128)",
)


def _ref(section_name: str, object_id: str, *, line: int) -> SourceRef:
    return SourceRef(
        section_name=section_name,
        object_id=object_id,
        entity_id="entity-1",
        solid_id="solid-1",
        side_id=object_id if section_name == "side" else None,
        occurrence=0,
        line_start=line,
        column_start=1,
        line_end=line,
        column_end=80,
    )


def _solid(values: tuple[str | None, ...] = CUBE_PLANE_VALUES):
    from core.imported_map import ImportedProperty, ImportedSide, ImportedSolid

    sides = []
    for index, value in enumerate(values):
        side_id = f"side-{index}"
        side_ref = _ref("side", side_id, line=index + 10)
        properties = () if value is None else (
            ImportedProperty(
                key="plane",
                value=value,
                source_ref=replace(side_ref, line_start=index + 30, line_end=index + 30),
            ),
        )
        sides.append(
            ImportedSide(
                side_id=side_id,
                properties=properties,
                source_ref=side_ref,
            )
        )
    return ImportedSolid(
        solid_id="solid-1",
        properties=(),
        sides=tuple(sides),
        source_ref=_ref("solid", "solid-1", line=2),
    )


def _config(**changes: float) -> ImportedSolidGeometryAnalysisConfig:
    values = {
        "determinant_epsilon": 0.0,
        "classification_epsilon": 1e-9,
        "position_epsilon": 1e-9,
        "polygon_epsilon": 1e-9,
        "volume_epsilon": 1e-9,
    }
    values.update(changes)
    return ImportedSolidGeometryAnalysisConfig(**values)


def _manual_pipeline(solid):
    parsed = parse_imported_solid_planes(solid)
    assert parsed.plane_set is not None
    intersections = enumerate_solid_plane_intersections(
        parsed.plane_set,
        determinant_epsilon=0.0,
    )
    classifications = classify_solid_intersection_candidates(
        intersections,
        parsed.plane_set,
        epsilon=1e-9,
    )
    containment = evaluate_solid_candidate_halfspace_containment(classifications)
    partition = partition_solid_candidate_containment(containment)
    grouping = group_satisfying_candidate_positions(
        partition,
        position_epsilon=1e-9,
    )
    assert grouping.grouping is not None
    vertices = materialize_imported_solid_vertex_candidates(grouping.grouping)
    vertex_incidence = describe_imported_solid_vertex_candidate_set_plane_incidence(
        vertices
    )
    plane_incidence = describe_imported_solid_plane_vertex_candidate_incidence(
        parsed.plane_set,
        vertex_incidence,
    )
    face_build = build_imported_solid_face_candidates(plane_incidence)
    face_validation = validate_imported_solid_face_candidates(
        face_build,
        polygon_epsilon=1e-9,
    )
    shell = validate_imported_solid_shell_topology(face_validation)
    validation = validate_imported_solid_convexity_and_volume(
        shell,
        volume_epsilon=1e-9,
    )
    spatial = compute_imported_solid_spatial_summary(validation)
    return (
        parsed,
        intersections,
        classifications,
        containment,
        partition,
        grouping,
        vertices,
        vertex_incidence,
        plane_incidence,
        face_build,
        face_validation,
        shell,
        validation,
        spatial,
    )


def test_cube_runs_all_stages_and_preserves_intermediate_results() -> None:
    solid = _solid()

    result = analyze_imported_solid_geometry(solid, config=_config())

    assert result.imported_solid is solid
    assert result.plane_parse_result.plane_set is not None
    assert len(result.plane_parse_result.plane_set.planes) == 6
    assert result.intersection_candidate_result is not None
    assert result.candidate_classification_result is not None
    assert result.containment_result is not None
    assert result.containment_partition is not None
    assert result.position_grouping_result is not None
    assert result.position_grouping_result.grouping is not None
    assert result.position_grouping_result.grouping.unique_position_count == 8
    assert result.vertex_candidate_set is not None
    assert result.vertex_candidate_set.vertex_candidate_count == 8
    assert result.vertex_incidence_set is not None
    assert result.plane_incidence_set is not None
    assert result.face_candidate_build_result is not None
    assert result.face_candidate_build_result.face_candidate_count == 6
    assert result.face_validation_result is not None
    assert len(result.face_validation_result.validations) == 6
    assert result.shell_topology_result is not None
    assert result.shell_topology_result.topology.forms_single_closed_oriented_shell
    assert result.solid_validation_result is not None
    assert result.solid_validation_result.validation is not None
    assert result.solid_validation_result.validation.participating_vertex_count == 8
    assert result.solid_validation_result.validation.convexity_violation_count == 0
    assert result.solid_validation_result.validation.absolute_volume == pytest.approx(2097152)
    assert result.spatial_summary_result is not None
    assert result.spatial_summary_result.summary is not None
    assert result.spatial_summary_result.summary.bounds.minimum == Point3D(0, 0, 0)
    assert result.spatial_summary_result.summary.bounds.maximum == Point3D(128, 128, 128)
    assert result.spatial_summary_result.summary.bounds.center == Point3D(64, 64, 64)
    assert result.spatial_summary_result.summary.enclosed_absolute_volume == pytest.approx(2097152)
    assert result.diagnostics == ()
    assert result.completed_all_stages is True


def test_orchestration_has_manual_pipeline_parity() -> None:
    solid = _solid()
    manual = _manual_pipeline(solid)
    result = analyze_imported_solid_geometry(solid, config=_config())

    actual = (
        result.plane_parse_result,
        result.intersection_candidate_result,
        result.candidate_classification_result,
        result.containment_result,
        result.containment_partition,
        result.position_grouping_result,
        result.vertex_candidate_set,
        result.vertex_incidence_set,
        result.plane_incidence_set,
        result.face_candidate_build_result,
        result.face_validation_result,
        result.shell_topology_result,
        result.solid_validation_result,
        result.spatial_summary_result,
    )
    assert actual == manual


def test_stage_order_and_exactly_once_delegation(monkeypatch: pytest.MonkeyPatch) -> None:
    names = (
        "parse_imported_solid_planes",
        "enumerate_solid_plane_intersections",
        "classify_solid_intersection_candidates",
        "evaluate_solid_candidate_halfspace_containment",
        "partition_solid_candidate_containment",
        "group_satisfying_candidate_positions",
        "materialize_imported_solid_vertex_candidates",
        "describe_imported_solid_vertex_candidate_set_plane_incidence",
        "describe_imported_solid_plane_vertex_candidate_incidence",
        "build_imported_solid_face_candidates",
        "validate_imported_solid_face_candidates",
        "validate_imported_solid_shell_topology",
        "validate_imported_solid_convexity_and_volume",
        "compute_imported_solid_spatial_summary",
    )
    originals = {name: getattr(analysis_module, name) for name in names}
    calls: list[str] = []
    returned = {}
    for name, original in originals.items():
        def wrapper(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            returned[_name] = _original(*args, **kwargs)
            return returned[_name]

        monkeypatch.setattr(analysis_module, name, wrapper)

    result = analyze_imported_solid_geometry(_solid(), config=_config())

    assert calls == list(names)
    assert all(calls.count(name) == 1 for name in names)
    assert result.plane_parse_result is returned["parse_imported_solid_planes"]
    assert result.intersection_candidate_result is returned["enumerate_solid_plane_intersections"]
    assert result.candidate_classification_result is returned["classify_solid_intersection_candidates"]
    assert result.containment_result is returned["evaluate_solid_candidate_halfspace_containment"]
    assert result.containment_partition is returned["partition_solid_candidate_containment"]
    assert result.position_grouping_result is returned["group_satisfying_candidate_positions"]
    assert result.vertex_candidate_set is returned["materialize_imported_solid_vertex_candidates"]
    assert result.vertex_incidence_set is returned["describe_imported_solid_vertex_candidate_set_plane_incidence"]
    assert result.plane_incidence_set is returned["describe_imported_solid_plane_vertex_candidate_incidence"]
    assert result.face_candidate_build_result is returned["build_imported_solid_face_candidates"]
    assert result.face_validation_result is returned["validate_imported_solid_face_candidates"]
    assert result.shell_topology_result is returned["validate_imported_solid_shell_topology"]
    assert result.solid_validation_result is returned["validate_imported_solid_convexity_and_volume"]
    assert result.spatial_summary_result is returned["compute_imported_solid_spatial_summary"]
    assert result.completed_all_stages


def test_each_explicit_epsilon_reaches_its_owner_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(
        determinant_epsilon=0.125,
        classification_epsilon=0.25,
        position_epsilon=0.375,
        polygon_epsilon=0.5,
        volume_epsilon=0.625,
    )
    observed: dict[str, float] = {}
    originals = {
        "enumerate_solid_plane_intersections": analysis_module.enumerate_solid_plane_intersections,
        "classify_solid_intersection_candidates": analysis_module.classify_solid_intersection_candidates,
        "group_satisfying_candidate_positions": analysis_module.group_satisfying_candidate_positions,
        "validate_imported_solid_face_candidates": analysis_module.validate_imported_solid_face_candidates,
        "validate_imported_solid_convexity_and_volume": analysis_module.validate_imported_solid_convexity_and_volume,
    }

    def wrap(name, keyword):
        original = originals[name]

        def wrapped(*args, **kwargs):
            observed[name] = kwargs[keyword]
            return original(*args, **kwargs)

        return wrapped

    for name, keyword in (
        ("enumerate_solid_plane_intersections", "determinant_epsilon"),
        ("classify_solid_intersection_candidates", "epsilon"),
        ("group_satisfying_candidate_positions", "position_epsilon"),
        ("validate_imported_solid_face_candidates", "polygon_epsilon"),
        ("validate_imported_solid_convexity_and_volume", "volume_epsilon"),
    ):
        monkeypatch.setattr(analysis_module, name, wrap(name, keyword))

    analyze_imported_solid_geometry(_solid(), config=config)

    assert observed == {
        "enumerate_solid_plane_intersections": 0.125,
        "classify_solid_intersection_candidates": 0.25,
        "group_satisfying_candidate_positions": 0.375,
        "validate_imported_solid_face_candidates": 0.5,
        "validate_imported_solid_convexity_and_volume": 0.625,
    }


def test_config_has_no_hidden_defaults_and_is_immutable() -> None:
    parameters = signature(ImportedSolidGeometryAnalysisConfig).parameters
    assert tuple(parameters) == (
        "determinant_epsilon",
        "classification_epsilon",
        "position_epsilon",
        "polygon_epsilon",
        "volume_epsilon",
    )
    assert all(parameter.default is parameter.empty for parameter in parameters.values())
    config = _config()
    with pytest.raises(FrozenInstanceError):
        config.volume_epsilon = 2.0  # type: ignore[misc]


def test_parse_failure_stops_without_partial_downstream_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("enumeration must not run after parse failure")

    monkeypatch.setattr(analysis_module, "enumerate_solid_plane_intersections", fail_if_called)
    result = analyze_imported_solid_geometry(
        _solid((CUBE_PLANE_VALUES[0], None, *CUBE_PLANE_VALUES[2:])),
        config=_config(),
    )

    assert result.plane_parse_result.plane_set is None
    assert result.intersection_candidate_result is None
    assert result.completed_all_stages is False
    assert len(result.diagnostics) == 1
    assert not called


def test_invalid_determinant_epsilon_stops_before_classification() -> None:
    result = analyze_imported_solid_geometry(
        _solid(),
        config=_config(determinant_epsilon=-1.0),
    )

    assert result.intersection_candidate_result is not None
    assert VMF_GEOMETRY_INTERSECTION_EPSILON_INVALID in {
        diagnostic.code for diagnostic in result.diagnostics
    }
    assert result.candidate_classification_result is None
    assert result.completed_all_stages is False


def test_valid_zero_candidate_enumeration_is_not_a_fatal_configuration_failure() -> None:
    parallel = (
        "(0 0 0) (1 0 0) (0 1 0)",
        "(0 0 1) (1 0 1) (0 1 1)",
        "(0 0 2) (1 0 2) (0 1 2)",
    )

    result = analyze_imported_solid_geometry(_solid(parallel), config=_config())

    assert result.intersection_candidate_result is not None
    assert result.intersection_candidate_result.candidates == ()
    assert result.candidate_classification_result is not None
    assert result.containment_result is not None
    assert result.spatial_summary_result is not None
    assert result.spatial_summary_result.summary is None
    assert result.completed_all_stages is True


def test_invalid_classification_epsilon_stops_before_containment() -> None:
    result = analyze_imported_solid_geometry(
        _solid(),
        config=_config(classification_epsilon=-1.0),
    )

    assert result.candidate_classification_result is not None
    assert VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID in {
        diagnostic.code for diagnostic in result.diagnostics
    }
    assert result.containment_result is None
    assert result.completed_all_stages is False


def test_failed_candidate_classification_remains_visible_and_pipeline_continues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = analysis_module.enumerate_solid_plane_intersections

    def nonfinite_candidate(plane_set, *, determinant_epsilon):
        raw = original(plane_set, determinant_epsilon=determinant_epsilon)
        candidate = replace(raw.candidates[0], point=Point3D(float("nan"), 0, 0))
        return replace(raw, candidates=(candidate,))

    monkeypatch.setattr(analysis_module, "enumerate_solid_plane_intersections", nonfinite_candidate)
    result = analyze_imported_solid_geometry(_solid(), config=_config())

    assert result.candidate_classification_result is not None
    assert result.candidate_classification_result.failed_classification_count == 1
    assert result.containment_result is not None
    assert result.containment_result.failed_candidate_count == 1
    assert result.spatial_summary_result is not None
    assert result.completed_all_stages is True


def test_invalid_position_epsilon_stops_before_vertex_materialization() -> None:
    result = analyze_imported_solid_geometry(
        _solid(),
        config=_config(position_epsilon=-1.0),
    )

    assert result.position_grouping_result is not None
    assert result.position_grouping_result.grouping is None
    assert result.vertex_candidate_set is None
    assert result.completed_all_stages is False


def test_nonfinite_satisfying_position_does_not_create_partial_vertices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_classify = analysis_module.classify_solid_intersection_candidates

    def altered_classify(candidate_result, plane_set, *, epsilon):
        batch = original_classify(candidate_result, plane_set, epsilon=epsilon)
        first = batch.entries[0]
        altered_candidate = replace(first.candidate, point=Point3D(float("nan"), 0, 0))
        altered_entry = replace(first, candidate=altered_candidate)
        return replace(batch, entries=(altered_entry, *batch.entries[1:]))

    monkeypatch.setattr(analysis_module, "classify_solid_intersection_candidates", altered_classify)
    result = analyze_imported_solid_geometry(_solid(), config=_config())

    assert result.position_grouping_result is not None
    assert result.position_grouping_result.grouping is None
    assert result.vertex_candidate_set is None
    assert result.completed_all_stages is False


def test_invalid_polygon_epsilon_stops_before_shell_topology() -> None:
    result = analyze_imported_solid_geometry(
        _solid(),
        config=_config(polygon_epsilon=-1.0),
    )

    assert result.face_validation_result is not None
    assert VMF_GEOMETRY_FACE_VALIDATION_EPSILON_INVALID in {
        diagnostic.code for diagnostic in result.diagnostics
    }
    assert result.shell_topology_result is None
    assert result.completed_all_stages is False


def test_unavailable_faces_still_reach_shell_topology() -> None:
    parallel = (
        "(0 0 0) (1 0 0) (0 1 0)",
        "(0 0 1) (1 0 1) (0 1 1)",
        "(0 0 2) (1 0 2) (0 1 2)",
    )
    result = analyze_imported_solid_geometry(_solid(parallel), config=_config())

    assert result.face_candidate_build_result is not None
    assert result.face_candidate_build_result.unavailable_face_candidate_count == 3
    assert result.face_validation_result is not None
    assert result.shell_topology_result is not None
    assert result.solid_validation_result is not None
    assert result.spatial_summary_result is not None
    assert result.completed_all_stages is True


def test_open_shell_reaches_c4d_and_c4e_without_summary() -> None:
    result = analyze_imported_solid_geometry(
        _solid(CUBE_PLANE_VALUES[:-1]),
        config=_config(),
    )

    assert result.shell_topology_result is not None
    assert any(
        diagnostic.code == VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES
        for diagnostic in result.shell_topology_result.diagnostics
    )
    assert result.solid_validation_result is not None
    assert result.solid_validation_result.validation is None
    assert result.spatial_summary_result is not None
    assert result.spatial_summary_result.summary is None
    assert result.completed_all_stages is True


def test_invalid_volume_epsilon_reaches_c4e_and_is_still_complete() -> None:
    result = analyze_imported_solid_geometry(
        _solid(),
        config=_config(volume_epsilon=-1.0),
    )

    assert result.solid_validation_result is not None
    assert result.solid_validation_result.validation is None
    assert VMF_GEOMETRY_SOLID_VOLUME_EPSILON_INVALID in {
        diagnostic.code for diagnostic in result.diagnostics
    }
    assert result.spatial_summary_result is not None
    assert result.spatial_summary_result.summary is None
    assert result.completed_all_stages is True


def test_top_level_diagnostics_are_ordered_and_deduplicated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diagnostic = GeometryDiagnostic(
        code="TEST_DUPLICATE",
        severity="error",
        message="same value",
        source_ref=None,
    )
    original_parse = analysis_module.parse_imported_solid_planes
    original_enum = analysis_module.enumerate_solid_plane_intersections

    def parse_with_diagnostic(solid):
        parsed = original_parse(solid)
        return replace(parsed, diagnostics=(diagnostic,))

    def enum_with_diagnostic(plane_set, *, determinant_epsilon):
        raw = original_enum(plane_set, determinant_epsilon=determinant_epsilon)
        return replace(raw, diagnostics=(diagnostic,))

    monkeypatch.setattr(analysis_module, "parse_imported_solid_planes", parse_with_diagnostic)
    monkeypatch.setattr(analysis_module, "enumerate_solid_plane_intersections", enum_with_diagnostic)
    result = analyze_imported_solid_geometry(_solid(), config=_config())

    assert result.diagnostics == (diagnostic,)


def test_original_stage_diagnostic_tuples_are_not_rewritten() -> None:
    result = analyze_imported_solid_geometry(
        _solid(CUBE_PLANE_VALUES[:-1]),
        config=_config(),
    )

    assert result.shell_topology_result is not None
    assert result.solid_validation_result is not None
    assert result.spatial_summary_result is not None
    assert result.solid_validation_result.diagnostics == (
        *result.shell_topology_result.diagnostics,
    )
    assert result.spatial_summary_result.diagnostics == (
        *result.solid_validation_result.diagnostics,
    )


def test_structural_value_error_propagates_without_partial_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = ValueError("structural corruption")

    def raise_structural(*args, **kwargs):
        raise expected

    monkeypatch.setattr(analysis_module, "partition_solid_candidate_containment", raise_structural)
    with pytest.raises(ValueError) as raised:
        analyze_imported_solid_geometry(_solid(), config=_config())
    assert raised.value is expected


def test_repeated_calls_are_deterministic_and_models_are_immutable() -> None:
    first = analyze_imported_solid_geometry(_solid(), config=_config())
    second = analyze_imported_solid_geometry(_solid(), config=_config())

    assert first == second
    with pytest.raises(FrozenInstanceError):
        first.completed_all_stages = False  # type: ignore[misc]


def test_orchestrator_has_source_to_core_shape_without_geometry_algorithm() -> None:
    source = analysis_module.__file__
    assert source is not None
    text = open(source, encoding="utf-8").read()
    assert "import math" not in text
    assert "from itertools" not in text
    assert "ImportedMapScene" not in text
    assert "source.vmf_import" not in text


def test_nonconvex_result_from_c4d_is_preserved_and_c4e_is_called(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_c4d = analysis_module.validate_imported_solid_convexity_and_volume
    captured = {}

    def nonconvex(shell, *, volume_epsilon):
        result = original_c4d(shell, volume_epsilon=volume_epsilon)
        assert result.validation is not None
        violation = GeometryDiagnostic(
            code=VMF_GEOMETRY_SOLID_NOT_CONVEX,
            severity="error",
            message="test non-convex result",
            source_ref=result.validation.solid_ref,
        )
        captured["result"] = replace(
            result,
            diagnostics=(*result.diagnostics, violation),
        )
        return captured["result"]

    monkeypatch.setattr(analysis_module, "validate_imported_solid_convexity_and_volume", nonconvex)
    result = analyze_imported_solid_geometry(_solid(), config=_config())

    assert result.solid_validation_result is captured["result"]
    assert result.spatial_summary_result is not None
    assert result.spatial_summary_result.source_geometry_validation_result is captured["result"]
    assert result.completed_all_stages is True
