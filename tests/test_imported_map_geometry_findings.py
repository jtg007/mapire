"""Focused PHA-C6A tests for imported-map geometry findings."""

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

import core.imported_map.findings as findings_module
from core.imported_map import (
    GeometryDiagnostic,
    ImportSeverity,
    ImportedMapGeometryFindingScope,
    ImportedMapGeometryFindingSeverity,
    VMF_GEOMETRY_CANDIDATE_CLASSIFICATION_NO_PLANES,
    VMF_GEOMETRY_CANDIDATE_CONTAINMENT_NO_RELATIONS,
    VMF_GEOMETRY_CANDIDATE_POSITION_EPSILON_INVALID,
    VMF_GEOMETRY_CANDIDATE_POSITION_NONFINITE,
    VMF_GEOMETRY_CANDIDATE_SOLID_MISMATCH,
    VMF_GEOMETRY_FACE_CANDIDATE_DEGENERATE_AREA,
    VMF_GEOMETRY_FACE_CANDIDATE_NON_CONVEX,
    VMF_GEOMETRY_FACE_CANDIDATE_SELF_INTERSECTION,
    VMF_GEOMETRY_FACE_CANDIDATE_TOO_FEW_VERTICES,
    VMF_GEOMETRY_FACE_VALIDATION_EPSILON_INVALID,
    VMF_GEOMETRY_INTERSECTION_EPSILON_INVALID,
    VMF_GEOMETRY_INTERSECTION_NONFINITE,
    VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID,
    VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE,
    VMF_GEOMETRY_PLANES_NO_UNIQUE_INTERSECTION,
    VMF_GEOMETRY_SOLID_NOT_CONVEX,
    VMF_GEOMETRY_SOLID_SHELL_DISCONNECTED,
    VMF_GEOMETRY_SOLID_SHELL_INCOMPLETE_FACE_SET,
    VMF_GEOMETRY_SOLID_SHELL_NO_PARTICIPATING_FACES,
    VMF_GEOMETRY_SOLID_SHELL_NON_MANIFOLD_EDGES,
    VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES,
    VMF_GEOMETRY_SOLID_SHELL_ORIENTATION_CONFLICT,
    VMF_GEOMETRY_SOLID_TOO_FEW_PLANES_FOR_INTERSECTIONS,
    VMF_GEOMETRY_SOLID_VOLUME_DEGENERATE,
    VMF_GEOMETRY_SOLID_VOLUME_EPSILON_INVALID,
    build_imported_map_geometry_findings,
    render_imported_map_geometry_findings_text,
)
from source.vmf_import import (
    VMF_GEOMETRY_MULTIPLE_PLANE_PROPERTIES,
    VMF_GEOMETRY_PLANE_DEGENERATE,
    VMF_GEOMETRY_PLANE_MISSING,
    VMF_GEOMETRY_PLANE_NONFINITE,
    VMF_GEOMETRY_PLANE_NUMBER_INVALID,
    VMF_GEOMETRY_PLANE_SYNTAX_INVALID,
    VMF_GEOMETRY_SOLID_HAS_NO_SIDES,
    analyze_imported_map_geometry,
)
from tests.test_imported_map_geometry_analysis import (
    CUBE_PLANE_VALUES,
    _box_solid,
    _config,
    _entity,
    _scene,
    _solid,
)


CURRENT_PIPELINE_CODES = (
    VMF_GEOMETRY_PLANE_MISSING,
    VMF_GEOMETRY_MULTIPLE_PLANE_PROPERTIES,
    VMF_GEOMETRY_PLANE_SYNTAX_INVALID,
    VMF_GEOMETRY_PLANE_NUMBER_INVALID,
    VMF_GEOMETRY_PLANE_NONFINITE,
    VMF_GEOMETRY_PLANE_DEGENERATE,
    VMF_GEOMETRY_SOLID_HAS_NO_SIDES,
    VMF_GEOMETRY_INTERSECTION_NONFINITE,
    VMF_GEOMETRY_INTERSECTION_EPSILON_INVALID,
    VMF_GEOMETRY_PLANES_NO_UNIQUE_INTERSECTION,
    VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID,
    VMF_GEOMETRY_PLANE_CLASSIFICATION_NONFINITE,
    VMF_GEOMETRY_SOLID_TOO_FEW_PLANES_FOR_INTERSECTIONS,
    VMF_GEOMETRY_CANDIDATE_CLASSIFICATION_NO_PLANES,
    VMF_GEOMETRY_CANDIDATE_SOLID_MISMATCH,
    VMF_GEOMETRY_CANDIDATE_CONTAINMENT_NO_RELATIONS,
    VMF_GEOMETRY_CANDIDATE_POSITION_EPSILON_INVALID,
    VMF_GEOMETRY_CANDIDATE_POSITION_NONFINITE,
    VMF_GEOMETRY_FACE_CANDIDATE_TOO_FEW_VERTICES,
    VMF_GEOMETRY_FACE_VALIDATION_EPSILON_INVALID,
    VMF_GEOMETRY_FACE_CANDIDATE_DEGENERATE_AREA,
    VMF_GEOMETRY_FACE_CANDIDATE_SELF_INTERSECTION,
    VMF_GEOMETRY_FACE_CANDIDATE_NON_CONVEX,
    VMF_GEOMETRY_SOLID_SHELL_NO_PARTICIPATING_FACES,
    VMF_GEOMETRY_SOLID_SHELL_INCOMPLETE_FACE_SET,
    VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES,
    VMF_GEOMETRY_SOLID_SHELL_NON_MANIFOLD_EDGES,
    VMF_GEOMETRY_SOLID_SHELL_ORIENTATION_CONFLICT,
    VMF_GEOMETRY_SOLID_SHELL_DISCONNECTED,
    VMF_GEOMETRY_SOLID_VOLUME_EPSILON_INVALID,
    VMF_GEOMETRY_SOLID_NOT_CONVEX,
    VMF_GEOMETRY_SOLID_VOLUME_DEGENERATE,
)


def _map_result(*, world_solids=(), entities=()):
    return analyze_imported_map_geometry(
        _scene(world_solids=world_solids, entities=entities),
        config=_config(),
    )


def _diagnostic(code: str, message: str | None = None) -> GeometryDiagnostic:
    return GeometryDiagnostic(
        code=code,
        severity=ImportSeverity.ERROR,
        message=message or f"technical detail for {code}",
        source_ref=None,
    )


def _replace_entry_diagnostics(
    result,
    diagnostics_by_entry: dict[int, tuple[GeometryDiagnostic, ...]],
):
    entries = list(result.solid_entries)
    for entry_index, diagnostics in diagnostics_by_entry.items():
        entry = entries[entry_index]
        entries[entry_index] = replace(
            entry,
            analysis=replace(entry.analysis, diagnostics=diagnostics),
        )
    retained_entries = tuple(entries)
    flattened = tuple(
        diagnostic
        for entry in retained_entries
        for diagnostic in entry.analysis.diagnostics
    )
    diagnosed_solid_count = sum(
        bool(entry.analysis.diagnostics) for entry in retained_entries
    )
    return replace(
        result,
        solid_entries=retained_entries,
        diagnostics=flattened,
        solids_with_diagnostics_count=diagnosed_solid_count,
    )


def _open_solid():
    return _solid(CUBE_PLANE_VALUES[:-1])


def test_empty_map_analysis_produces_no_findings() -> None:
    result = build_imported_map_geometry_findings(_map_result())

    assert result.source_map_analysis.solid_count == 0
    assert result.findings == ()
    assert result.solid_findings == ()
    assert result.map_findings == ()
    assert result.finding_count == 0
    assert result.solid_finding_count == 0
    assert result.map_finding_count == 0
    assert result.error_count == 0
    assert result.warning_count == 0
    assert result.affected_solid_count == 0
    assert not result.has_errors
    assert not result.has_warnings


def test_successful_complete_map_produces_no_findings() -> None:
    result = build_imported_map_geometry_findings(
        _map_result(world_solids=(_solid(),))
    )

    assert result.findings == ()
    assert result.source_map_analysis.bounds_cover_all_solids
    assert result.map_findings == ()


def test_every_diagnostic_produces_exactly_one_solid_finding() -> None:
    first = _diagnostic("TEST_FIRST")
    second = _diagnostic("TEST_SECOND")
    source = _map_result(world_solids=(_solid(), _solid()))
    source = _replace_entry_diagnostics(
        source,
        {0: (first,), 1: (second,)},
    )

    result = build_imported_map_geometry_findings(source)

    assert len(result.solid_findings) == len(source.diagnostics) == 2
    assert [finding.diagnostic for finding in result.solid_findings] == [first, second]
    assert all(
        finding.diagnostic is diagnostic
        for finding, diagnostic in zip(result.solid_findings, source.diagnostics)
    )
    assert all(finding.scope is ImportedMapGeometryFindingScope.SOLID for finding in result.solid_findings)
    assert all(finding.severity is ImportedMapGeometryFindingSeverity.ERROR for finding in result.solid_findings)


def test_repeated_codes_from_different_solids_remain_separate() -> None:
    first = _diagnostic("REPEATED")
    second = _diagnostic("REPEATED")
    source = _replace_entry_diagnostics(
        _map_result(world_solids=(_solid(), _solid())),
        {0: (first,), 1: (second,)},
    )

    result = build_imported_map_geometry_findings(source)

    assert len(result.solid_findings) == 2
    assert result.solid_findings[0].diagnostic is first
    assert result.solid_findings[1].diagnostic is second
    assert result.solid_findings[0] is not result.solid_findings[1]


def test_diagnostic_order_follows_solid_and_within_solid_order() -> None:
    first = _diagnostic("FIRST")
    second = _diagnostic("SECOND")
    third = _diagnostic("THIRD")
    source = _replace_entry_diagnostics(
        _map_result(world_solids=(_solid(), _solid())),
        {0: (first, second), 1: (third,)},
    )

    result = build_imported_map_geometry_findings(source)

    assert [finding.diagnostic for finding in result.solid_findings] == [
        first,
        second,
        third,
    ]


def test_exact_diagnostic_and_solid_entry_objects_are_retained() -> None:
    diagnostic = _diagnostic("EXACT")
    source = _replace_entry_diagnostics(
        _map_result(world_solids=(_solid(),)),
        {0: (diagnostic,)},
    )

    finding = build_imported_map_geometry_findings(source).solid_findings[0]

    assert finding.diagnostic is diagnostic
    assert finding.solid_entry is source.solid_entries[0]
    assert finding.solid_entry.imported_solid is source.solid_entries[0].imported_solid


def test_world_owner_label_is_deterministic() -> None:
    source = _replace_entry_diagnostics(
        _map_result(world_solids=(_solid(),)),
        {0: (_diagnostic("WORLD"),)},
    )

    report = render_imported_map_geometry_findings_text(
        build_imported_map_geometry_findings(source)
    )

    assert "[ERROR] World solid 0: Geometry analysis issue" in report


def test_entity_owner_label_is_deterministic() -> None:
    entity = _entity((_solid(),), entity_id="entity-id", line=20)
    source = _replace_entry_diagnostics(
        _map_result(entities=(entity,)),
        {0: (_diagnostic("ENTITY"),)},
    )

    report = render_imported_map_geometry_findings_text(
        build_imported_map_geometry_findings(source)
    )

    assert "[ERROR] Entity 0, solid 0: Geometry analysis issue" in report


def test_missing_and_duplicate_ids_do_not_change_owner_labels() -> None:
    missing = replace(_solid(), solid_id=None)
    duplicate_a = _solid()
    duplicate_b = _solid()
    entity = _entity((missing, duplicate_a, duplicate_b), entity_id="same", line=20)
    source = _replace_entry_diagnostics(
        _map_result(entities=(entity,)),
        {0: (_diagnostic("MISSING"),), 1: (_diagnostic("DUPLICATE_A"),), 2: (_diagnostic("DUPLICATE_B"),)},
    )

    report = render_imported_map_geometry_findings_text(
        build_imported_map_geometry_findings(source)
    )

    assert "Entity 0, solid 0" in report
    assert "Entity 0, solid 1" in report
    assert "Entity 0, solid 2" in report
    assert "same" not in report


def test_known_code_mapping_is_complete_for_current_pipeline() -> None:
    source = _map_result(world_solids=(_solid(),))

    for code in CURRENT_PIPELINE_CODES:
        diagnostic = _diagnostic(code)
        mapped_source = _replace_entry_diagnostics(source, {0: (diagnostic,)})
        finding = build_imported_map_geometry_findings(mapped_source).solid_findings[0]
        assert finding.title != "Geometry analysis issue", code
        assert finding.explanation != f"The geometry analysis reported: {diagnostic.message}", code
        assert finding.suggested_action is not None, code


def test_plane_diagnostic_gets_clear_mapped_text() -> None:
    source = _map_result(world_solids=(_solid((None, *CUBE_PLANE_VALUES[1:])),))

    finding = build_imported_map_geometry_findings(source).solid_findings[0]

    assert finding.code == VMF_GEOMETRY_PLANE_MISSING
    assert finding.title == "Invalid brush plane"
    assert "plane definition" in finding.explanation
    assert finding.suggested_action == "Repair or recreate the affected brush side in Hammer."


def test_open_shell_maps_to_brush_is_open() -> None:
    source = _map_result(world_solids=(_open_solid(),))
    finding = next(
        finding
        for finding in build_imported_map_geometry_findings(source).solid_findings
        if finding.code == VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES
    )

    assert finding.title == "Brush is open"
    assert "only one face" in finding.explanation


@pytest.mark.parametrize(
    ("code", "title", "explanation", "action"),
    [
        (
            VMF_GEOMETRY_SOLID_SHELL_NON_MANIFOLD_EDGES,
            "Brush has non-manifold edges",
            "more than two faces",
            "Split or rebuild overlapping brush geometry.",
        ),
        (
            VMF_GEOMETRY_SOLID_NOT_CONVEX,
            "Brush is not convex",
            "outside a configured brush half-space",
            "Split the geometry into convex brushes.",
        ),
        (
            VMF_GEOMETRY_SOLID_VOLUME_DEGENERATE,
            "Brush has no usable enclosed volume",
            "does not enclose a volume",
            "Rebuild or expand the brush so it encloses a non-zero volume.",
        ),
    ],
)
def test_solid_diagnostic_mappings_are_actionable(
    code: str,
    title: str,
    explanation: str,
    action: str,
) -> None:
    source = _replace_entry_diagnostics(
        _map_result(world_solids=(_solid(),)),
        {0: (_diagnostic(code),)},
    )

    finding = build_imported_map_geometry_findings(source).solid_findings[0]

    assert finding.title == title
    assert explanation in finding.explanation
    assert finding.suggested_action == action


@pytest.mark.parametrize(
    "code",
    (
        VMF_GEOMETRY_INTERSECTION_EPSILON_INVALID,
        VMF_GEOMETRY_PLANE_CLASSIFICATION_EPSILON_INVALID,
        VMF_GEOMETRY_CANDIDATE_POSITION_EPSILON_INVALID,
        VMF_GEOMETRY_FACE_VALIDATION_EPSILON_INVALID,
        VMF_GEOMETRY_SOLID_VOLUME_EPSILON_INVALID,
    ),
)
def test_invalid_tolerance_mappings_use_configuration_wording(code: str) -> None:
    source = _replace_entry_diagnostics(
        _map_result(world_solids=(_solid(),)),
        {0: (_diagnostic(code),)},
    )

    finding = build_imported_map_geometry_findings(source).solid_findings[0]

    assert finding.title == "Invalid geometry analysis tolerance"
    assert "configured" in finding.explanation
    assert "Correct the analysis configuration" in finding.suggested_action


def test_unknown_code_uses_safe_fallback_and_retains_diagnostic() -> None:
    diagnostic = _diagnostic("FUTURE_GEOMETRY_CODE", "future technical message")
    source = _replace_entry_diagnostics(
        _map_result(world_solids=(_solid(),)),
        {0: (diagnostic,)},
    )

    finding = build_imported_map_geometry_findings(source).solid_findings[0]

    assert finding.code == "FUTURE_GEOMETRY_CODE"
    assert finding.title == "Geometry analysis issue"
    assert "future technical message" in finding.explanation
    assert finding.suggested_action == "Inspect the affected imported geometry."
    assert finding.diagnostic is diagnostic


def test_no_bounds_case_creates_one_map_warning() -> None:
    source = _map_result(world_solids=(_open_solid(), _solid((None, *CUBE_PLANE_VALUES[1:])),))

    result = build_imported_map_geometry_findings(source)

    assert len(result.map_findings) == 1
    warning = result.map_findings[0]
    assert warning.code == "IMPORTED_MAP_GEOMETRY_BOUNDS_UNAVAILABLE"
    assert warning.scope is ImportedMapGeometryFindingScope.MAP
    assert warning.severity is ImportedMapGeometryFindingSeverity.WARNING
    assert warning.solid_entry is None
    assert warning.diagnostic is None


def test_partial_bounds_case_creates_one_warning_with_counts() -> None:
    source = _map_result(world_solids=(_solid(), _open_solid()))

    result = build_imported_map_geometry_findings(source)

    assert len(result.map_findings) == 1
    warning = result.map_findings[0]
    assert warning.code == "IMPORTED_MAP_GEOMETRY_BOUNDS_PARTIAL"
    assert "1 of 2" in warning.explanation
    assert "1 solids are excluded" in warning.explanation
    assert len([finding for finding in result.findings if finding.scope is ImportedMapGeometryFindingScope.MAP]) == 1


def test_complete_bounds_and_empty_scene_have_no_bounds_warning() -> None:
    complete = build_imported_map_geometry_findings(
        _map_result(world_solids=(_solid(),))
    )
    empty = build_imported_map_geometry_findings(_map_result())

    assert complete.map_findings == ()
    assert empty.map_findings == ()


def test_map_warning_is_after_all_solid_findings() -> None:
    source = _map_result(world_solids=(_open_solid(), _solid()))

    result = build_imported_map_geometry_findings(source)

    assert result.map_findings
    assert result.findings[-1] is result.map_findings[0]
    assert result.findings[:-1] == result.solid_findings
    assert result.findings[-1].finding_index == len(result.findings) - 1


def test_indices_and_severity_counts_are_exact() -> None:
    source = _map_result(world_solids=(_open_solid(), _solid()))
    result = build_imported_map_geometry_findings(source)

    assert [finding.finding_index for finding in result.findings] == list(
        range(result.finding_count)
    )
    assert result.error_count == len(result.solid_findings)
    assert result.warning_count == len(result.map_findings)
    assert result.has_errors is (result.error_count > 0)
    assert result.has_warnings is (result.warning_count > 0)


def test_affected_solid_count_uses_entries_not_solid_ids() -> None:
    first = _solid()
    second = _solid()
    source = _replace_entry_diagnostics(
        _map_result(world_solids=(first, second)),
        {0: (_diagnostic("SAME_ID_A"),), 1: (_diagnostic("SAME_ID_B"),)},
    )

    result = build_imported_map_geometry_findings(source)

    assert result.affected_solid_count == 2
    assert result.affected_solid_count != len({first.solid_id})


def test_result_retains_source_map_analysis_and_is_immutable() -> None:
    source = _map_result(world_solids=(_solid(),))
    result = build_imported_map_geometry_findings(source)

    assert result.source_map_analysis is source
    with pytest.raises(FrozenInstanceError):
        result.finding_count = 3  # type: ignore[misc]
    with pytest.raises(TypeError):
        result.findings[0:] = ()  # type: ignore[index]


def test_input_analysis_remains_unchanged() -> None:
    source = _map_result(world_solids=(_open_solid(), _solid()))
    before = source
    before_diagnostics = source.diagnostics
    before_entries = source.solid_entries

    build_imported_map_geometry_findings(source)

    assert source is before
    assert source.diagnostics is before_diagnostics
    assert source.solid_entries is before_entries


def test_repeated_builds_produce_equal_findings() -> None:
    source = _map_result(world_solids=(_open_solid(), _solid()))

    first = build_imported_map_geometry_findings(source)
    second = build_imported_map_geometry_findings(source)

    assert first == second


def test_structural_diagnostic_mismatch_raises_before_partial_result() -> None:
    source = _map_result(world_solids=(_solid(),))

    corrupted = replace(source, diagnostics=(_diagnostic("CORRUPTED"),))
    with pytest.raises(ValueError, match="diagnostics"):
        build_imported_map_geometry_findings(corrupted)


def test_structural_entry_order_mismatch_raises() -> None:
    source = _map_result(world_solids=(_solid(),))
    corrupted = replace(
        source,
        solid_entries=(replace(source.solid_entries[0], analysis_index=9),),
    )

    with pytest.raises(ValueError, match="entry indices"):
        build_imported_map_geometry_findings(corrupted)


def test_structural_bounds_count_mismatch_raises() -> None:
    source = _map_result(world_solids=(_solid(),))
    corrupted = replace(source, bounds_excluded_solid_count=1)

    with pytest.raises(ValueError, match="bounds contribution"):
        build_imported_map_geometry_findings(corrupted)


def test_findings_layer_does_not_call_analysis_or_geometry_functions() -> None:
    source_path = findings_module.__file__
    assert source_path is not None
    source = Path(source_path).read_text(encoding="utf-8")

    assert "analyze_imported_map_geometry" not in source
    assert "analyze_imported_solid_geometry" not in source
    assert "parse_imported_solid_planes" not in source
    assert "intersect_three_planes" not in source
    assert "classify_point_against_plane" not in source


def test_findings_layer_has_no_core_to_source_import() -> None:
    source_path = findings_module.__file__
    assert source_path is not None
    source = Path(source_path).read_text(encoding="utf-8")

    assert "source.vmf_import" not in source
    assert "from source" not in source
    assert "import source" not in source


def test_plain_text_report_contains_summary_and_all_finding_fields() -> None:
    diagnostic = _diagnostic("REPORT_CODE", "technical detail remains in the model")
    source = _replace_entry_diagnostics(
        _map_result(world_solids=(_solid(),)),
        {0: (diagnostic,)},
    )
    report = render_imported_map_geometry_findings_text(
        build_imported_map_geometry_findings(source)
    )

    assert "Imported map geometry findings" in report
    assert "Solids: 1" in report
    assert "Findings: 1 error" in report
    assert "[ERROR] World solid 0: Geometry analysis issue" in report
    assert "The geometry analysis reported: technical detail remains in the model" in report
    assert "Suggested action: Inspect the affected imported geometry." in report
    assert "Code: REPORT_CODE" in report


def test_plain_text_report_for_empty_map_is_useful() -> None:
    report = render_imported_map_geometry_findings_text(
        build_imported_map_geometry_findings(_map_result())
    )

    assert report == (
        "Imported map geometry findings\n"
        "Solids: 0\n"
        "Findings: none\n"
        "Bounds coverage: unavailable\n"
        "No geometry findings."
    )


def test_plain_text_report_for_successful_map_states_no_findings_and_complete_bounds() -> None:
    report = render_imported_map_geometry_findings_text(
        build_imported_map_geometry_findings(_map_result(world_solids=(_solid(),)))
    )

    assert "Solids: 1" in report
    assert "Findings: none" in report
    assert "Bounds coverage: 1 of 1 solids" in report
    assert "No geometry findings." in report


def test_plain_text_report_is_deterministic_and_has_no_object_repr() -> None:
    source = _map_result(world_solids=(_open_solid(), _solid()))
    findings = build_imported_map_geometry_findings(source)

    first = render_imported_map_geometry_findings_text(findings)
    second = render_imported_map_geometry_findings_text(findings)

    assert first == second
    assert "0x" not in first
    assert "<" not in first
    assert " at " not in first


def test_renderer_does_not_add_suggested_action_when_none_is_retained() -> None:
    source = _replace_entry_diagnostics(
        _map_result(world_solids=(_solid(),)),
        {0: (_diagnostic("NO_ACTION"),)},
    )
    built = build_imported_map_geometry_findings(source)
    no_action = replace(built.solid_findings[0], suggested_action=None)
    modified = replace(
        built,
        findings=(no_action,),
        solid_findings=(no_action,),
    )

    report = render_imported_map_geometry_findings_text(modified)

    assert "Suggested action:" not in report


def test_map_bounds_warning_is_not_added_to_c5b_diagnostics() -> None:
    source = _map_result(world_solids=(_solid(), _open_solid()))
    result = build_imported_map_geometry_findings(source)

    assert "IMPORTED_MAP_GEOMETRY_BOUNDS_PARTIAL" not in [
        diagnostic.code for diagnostic in source.diagnostics
    ]
    assert result.map_findings[0].diagnostic is None
    assert result.map_findings[0].solid_entry is None


def test_mixed_map_preserves_findings_order_owners_and_partial_bounds() -> None:
    valid_world = _solid()
    open_world = _open_solid()
    entity_solid = _solid()
    parse_failure = _solid((CUBE_PLANE_VALUES[0], None, *CUBE_PLANE_VALUES[2:]))
    entity = _entity((entity_solid,), entity_id="entity", line=40)
    source = _map_result(
        world_solids=(valid_world, open_world, parse_failure),
        entities=(entity,),
    )
    non_convex = _diagnostic(VMF_GEOMETRY_SOLID_NOT_CONVEX)
    source = _replace_entry_diagnostics(source, {3: (non_convex,)})

    result = build_imported_map_geometry_findings(source)
    report = render_imported_map_geometry_findings_text(result)

    assert result.map_findings[-1].code == "IMPORTED_MAP_GEOMETRY_BOUNDS_PARTIAL"
    assert result.affected_solid_count == 3
    assert "World solid 1" in report
    assert "Entity 0, solid 0" in report
    assert "Invalid brush plane" in report
    assert "Brush is not convex" in report
    assert "Map bounds are only partial" in report
    assert result.solid_findings[-1].diagnostic is non_convex


def test_mapping_does_not_reinterpret_diagnostics_as_success_or_info() -> None:
    source = _replace_entry_diagnostics(
        _map_result(world_solids=(_solid(),)),
        {0: (_diagnostic("RETAINED_ERROR"),)},
    )

    result = build_imported_map_geometry_findings(source)

    assert result.error_count == 1
    assert result.warning_count == 0
    assert all(
        finding.severity
        in (
            ImportedMapGeometryFindingSeverity.ERROR,
            ImportedMapGeometryFindingSeverity.WARNING,
        )
        for finding in result.findings
    )
