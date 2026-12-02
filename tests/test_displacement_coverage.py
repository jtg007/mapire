"""Focused PHA-C7C tests for displacement coverage reporting."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from io import StringIO
from pathlib import Path

import pytest

import source.vmf_import.geometry_report as report_module
import source.vmf_import.map_analysis as map_analysis_module
from core.imported_map import (
    IMPORTED_MAP_GEOMETRY_DISPLACEMENTS_NOT_VALIDATED,
    ImportedMapGeometryAnalysisCoverage,
    ImportedMapGeometryFindingScope,
    ImportedMapGeometryFindingSeverity,
    ImportedSolidGeometryAnalysisConfig,
    build_imported_map_geometry_findings,
    render_imported_map_geometry_findings_text,
)
from source.vmf_import import read_imported_map_text
from tests.test_imported_solid_geometry_analysis import CUBE_PLANE_VALUES


_NO_DISPLACEMENT = (0, 0, 0, 0, 0, 0)
_ONE_DISPLACEMENT = (1, 0, 0, 0, 0, 0)


def _config() -> ImportedSolidGeometryAnalysisConfig:
    return ImportedSolidGeometryAnalysisConfig(
        determinant_epsilon=0.0,
        classification_epsilon=1e-9,
        position_epsilon=1e-9,
        polygon_epsilon=1e-9,
        volume_epsilon=1e-9,
    )


def _write_solid(
    lines: list[str],
    solid_id: str | None,
    displacement_counts: tuple[int, ...],
    *,
    side_ids: tuple[str | None, ...] | None = None,
    plane_values: tuple[str, ...] = CUBE_PLANE_VALUES,
) -> None:
    lines.extend(("solid", "{"))
    if solid_id is not None:
        lines.append(f'    "id" "{solid_id}"')
    side_ids = side_ids or tuple(str(100 + index) for index in range(6))
    for side_index, plane_value in enumerate(plane_values):
        lines.extend(("    side", "{"))
        side_id = side_ids[side_index]
        if side_id is not None:
            lines.append(f'        "id" "{side_id}"')
        lines.append(f'        "plane" "{plane_value}"')
        for _ in range(displacement_counts[side_index]):
            lines.extend(
                (
                    "        dispinfo",
                    "        {",
                    '            "power" "not interpreted"',
                    '            "arbitrary_payload" "retained only by raw parser"',
                    "        }",
                )
            )
        lines.append("    }")
    lines.append("}")


def _vmf_text(
    *,
    world_specs: tuple[tuple[str | None, tuple[int, ...], tuple[str | None, ...] | None], ...] = (),
    entity_specs: tuple[tuple[str | None, tuple[int, ...], tuple[str | None, ...] | None], ...] = (),
    entity_id: str | None = "20",
    plane_values: tuple[str, ...] = CUBE_PLANE_VALUES,
) -> str:
    lines = ["world", "{", '    "id" "1"']
    for solid_id, displacement_counts, side_ids in world_specs:
        _write_solid(
            lines,
            solid_id,
            displacement_counts,
            side_ids=side_ids,
            plane_values=plane_values,
        )
    lines.append("}")
    if entity_specs:
        lines.extend(("entity", "{"))
        if entity_id is not None:
            lines.append(f'    "id" "{entity_id}"')
        lines.append('    "classname" "func_brush"')
        for solid_id, displacement_counts, side_ids in entity_specs:
            _write_solid(
                lines,
                solid_id,
                displacement_counts,
                side_ids=side_ids,
                plane_values=plane_values,
            )
        lines.append("}")
    return "\n".join(lines) + "\n"


def _scene(text: str):
    result = read_imported_map_text(text)
    assert result.scene is not None
    return result.scene


def _analysis(text: str):
    return map_analysis_module.analyze_imported_map_geometry(
        _scene(text),
        config=_config(),
    )


def _run_report(path: Path):
    stdout = StringIO()
    stderr = StringIO()
    result = report_module.run_geometry_report_command(
        path,
        config=_config(),
        stdout=stdout,
        stderr=stderr,
    )
    return result, stdout.getvalue(), stderr.getvalue()


def test_side_without_dispinfo_has_no_presence_and_dispinfo_is_not_unsupported() -> None:
    text = _vmf_text(
        world_specs=(("10", _ONE_DISPLACEMENT, None),),
    )
    scene = _scene(text)
    solid = scene.world.solids[0]

    assert solid.sides[0].displacement_refs
    assert solid.sides[1].displacement_refs == ()
    assert scene.unsupported_sections == ()


def test_dispinfo_provenance_preserves_child_span_context_and_opaque_contents() -> None:
    text = _vmf_text(
        world_specs=(("10", (0, 1, 0, 0, 0, 0), None),),
    )
    scene = _scene(text)
    side = scene.world.solids[0].sides[1]
    displacement_ref = side.displacement_refs[0]

    assert displacement_ref.section_name == "dispinfo"
    assert displacement_ref.object_id is None
    assert displacement_ref.entity_id is None
    assert displacement_ref.solid_id == "10"
    assert displacement_ref.side_id == "101"
    assert displacement_ref.occurrence == 0
    assert displacement_ref.line_start == text.splitlines().index("        dispinfo") + 1
    assert "not interpreted" in text
    first_read = read_imported_map_text(text)
    second_read = read_imported_map_text(text)
    assert first_read == second_read


def test_duplicate_dispinfo_and_duplicate_or_missing_ids_remain_ordered() -> None:
    text = _vmf_text(
        world_specs=(
            (None, (2, 1, 0, 0, 0, 0), (None, "same", "same", "same", "same", "same")),
            ("same-solid", (0, 1, 0, 0, 0, 0), None),
        ),
        entity_specs=(("same-solid", (0, 0, 1, 0, 0, 0), None),),
    )
    scene = _scene(text)
    world_first = scene.world.solids[0]
    world_second = scene.world.solids[1]
    entity_solid = scene.entities[0].solids[0]

    assert [ref.occurrence for ref in world_first.sides[0].displacement_refs] == [0, 1]
    assert world_first.sides[1].displacement_refs[0].occurrence == 0
    assert world_first.solid_id is None
    assert world_first.sides[0].side_id is None
    assert world_second.solid_id == entity_solid.solid_id == "same-solid"


def test_empty_and_non_displacement_maps_have_zero_coverage() -> None:
    empty = _analysis(_vmf_text())
    plain = _analysis(_vmf_text(world_specs=(("10", _NO_DISPLACEMENT, None),)))

    for result in (empty, plain):
        coverage = result.coverage
        assert isinstance(coverage, ImportedMapGeometryAnalysisCoverage)
        assert coverage.displacement_entries == ()
        assert coverage.displacement_side_refs == ()
        assert coverage.displacement_affected_analysis_indices == ()
        assert coverage.displacement_side_count == 0
        assert coverage.displacement_affected_solid_count == 0
        assert coverage.validates_base_brush_geometry is True
        assert coverage.validates_displacement_surface_geometry is False


def test_c5b_coverage_preserves_world_entity_and_side_order_and_identity() -> None:
    result = _analysis(
        _vmf_text(
            world_specs=(
                ("10", (0, 1, 0, 1, 0, 0), None),
                ("10", (0, 0, 1, 0, 0, 0), None),
            ),
            entity_specs=((None, (0, 0, 0, 0, 1, 0), None),),
        )
    )
    coverage = result.coverage

    assert coverage.displacement_side_count == 4
    assert coverage.displacement_affected_solid_count == 3
    assert coverage.displacement_affected_analysis_indices == (0, 1, 2)
    assert [
        (entry.solid_analysis_index, entry.side_index)
        for entry in coverage.displacement_entries
    ] == [(0, 1), (0, 3), (1, 2), (2, 4)]
    assert all(
        entry.solid_entry is result.solid_entries[entry.solid_analysis_index]
        and entry.imported_side is entry.solid_entry.imported_solid.sides[entry.side_index]
        and any(
            entry.displacement_ref is ref
            for ref in entry.imported_side.displacement_refs
        )
        for entry in coverage.displacement_entries
    )
    entity_ref = coverage.displacement_entries[-1].displacement_ref
    assert (entity_ref.entity_id, entity_ref.solid_id, entity_ref.side_id) == (
        "20",
        None,
        "104",
    )
    assert coverage.displacement_side_refs == tuple(
        entry.displacement_ref for entry in coverage.displacement_entries
    )


def test_c5b_calls_c5a_once_and_preserves_base_geometry_and_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = _vmf_text(world_specs=(("10", _ONE_DISPLACEMENT, None),))
    original = map_analysis_module.analyze_imported_solid_geometry
    calls = []

    def wrapped(solid, *, config):
        calls.append(solid)
        return original(solid, config=config)

    monkeypatch.setattr(map_analysis_module, "analyze_imported_solid_geometry", wrapped)
    displaced = _analysis(text)
    plain = _analysis(_vmf_text(world_specs=(("10", _NO_DISPLACEMENT, None),)))
    displaced_analysis = displaced.solid_entries[0].analysis
    plain_analysis = plain.solid_entries[0].analysis
    displaced_validation = displaced_analysis.solid_validation_result.validation
    plain_validation = plain_analysis.solid_validation_result.validation
    displaced_summary = displaced_analysis.spatial_summary_result.summary
    plain_summary = plain_analysis.spatial_summary_result.summary

    assert len(calls) == 2
    assert displaced.solid_count == plain.solid_count == 1
    assert displaced_analysis.diagnostics == plain_analysis.diagnostics == ()
    displaced_faces = displaced_analysis.face_validation_result
    plain_faces = plain_analysis.face_validation_result
    assert displaced_faces is not None and plain_faces is not None
    assert (
        displaced_faces.plane_count,
        displaced_faces.available_face_candidate_count,
        displaced_faces.passed_face_candidate_count,
        displaced_faces.failed_face_candidate_count,
        tuple(validation.status for validation in displaced_faces.validations),
        tuple(validation.absolute_area for validation in displaced_faces.validations),
    ) == (
        plain_faces.plane_count,
        plain_faces.available_face_candidate_count,
        plain_faces.passed_face_candidate_count,
        plain_faces.failed_face_candidate_count,
        tuple(validation.status for validation in plain_faces.validations),
        tuple(validation.absolute_area for validation in plain_faces.validations),
    )
    displaced_shell = displaced_analysis.shell_topology_result
    plain_shell = plain_analysis.shell_topology_result
    assert displaced_shell is not None and plain_shell is not None
    assert (
        displaced_shell.topology.participating_face_count,
        displaced_shell.topology.boundary_edge_count,
        displaced_shell.topology.non_manifold_edge_count,
        displaced_shell.topology.connected_component_count,
        displaced_shell.topology.is_closed_two_manifold,
        displaced_shell.topology.forms_single_closed_oriented_shell,
    ) == (
        plain_shell.topology.participating_face_count,
        plain_shell.topology.boundary_edge_count,
        plain_shell.topology.non_manifold_edge_count,
        plain_shell.topology.connected_component_count,
        plain_shell.topology.is_closed_two_manifold,
        plain_shell.topology.forms_single_closed_oriented_shell,
    )
    assert displaced_validation is not None and plain_validation is not None
    assert (
        displaced_validation.signed_volume,
        displaced_validation.absolute_volume,
        displaced_validation.forms_closed_convex_non_degenerate_solid_candidate,
    ) == (
        plain_validation.signed_volume,
        plain_validation.absolute_volume,
        plain_validation.forms_closed_convex_non_degenerate_solid_candidate,
    )
    assert displaced_summary is not None and plain_summary is not None
    assert displaced_summary.bounds == plain_summary.bounds
    assert displaced.map_bounds == plain.map_bounds


def test_c5b_coverage_is_immutable_and_repeated_analysis_is_deterministic() -> None:
    text = _vmf_text(world_specs=(("10", (1, 0, 0, 0, 0, 1), None),))
    first = _analysis(text)
    second = _analysis(text)

    assert first == second
    with pytest.raises(FrozenInstanceError):
        first.coverage.displacement_side_count = 99  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.coverage.displacement_entries = ()  # type: ignore[misc]


def test_c6a_adds_one_exact_displacement_warning_with_count_invariants() -> None:
    findings = build_imported_map_geometry_findings(
        _analysis(_vmf_text(world_specs=(("10", (2, 0, 1, 0, 0, 0), None),)))
    )
    warning = findings.map_findings[0]

    assert len(findings.map_findings) == 1
    assert warning.code == IMPORTED_MAP_GEOMETRY_DISPLACEMENTS_NOT_VALIDATED
    assert warning.severity is ImportedMapGeometryFindingSeverity.WARNING
    assert warning.scope is ImportedMapGeometryFindingScope.MAP
    assert warning.solid_entry is None
    assert warning.diagnostic is None
    assert "3 displacement definition(s)" in warning.explanation
    assert "1 solid(s)" in warning.explanation
    assert findings.finding_count == 1
    assert findings.map_finding_count == 1
    assert findings.warning_count == 1
    assert findings.error_count == 0
    assert findings.solid_finding_count == 0
    assert findings.affected_solid_count == 0
    assert findings.has_warnings is True
    assert findings.has_errors is False


def test_c6a_displacement_warning_precedes_partial_bounds_warning_and_text() -> None:
    result = _analysis(
        _vmf_text(
            world_specs=(
                ("10", (1, 0, 0, 0, 0, 0), None),
                ("11", (0, 1, 0, 0, 0, 0), None),
            )
        )
    )
    second = result.solid_entries[1]
    assert second.analysis.spatial_summary_result is not None
    updated_solid_entries = (
        result.solid_entries[0],
        replace(
            second,
            analysis=replace(
                second.analysis,
                spatial_summary_result=replace(
                    second.analysis.spatial_summary_result,
                    summary=None,
                ),
            ),
        ),
    )
    result = replace(
        result,
        solid_entries=updated_solid_entries,
        spatial_summary_solid_count=1,
        bounds_contributing_solid_count=1,
        bounds_excluded_solid_count=1,
        bounds_cover_all_solids=False,
        coverage=replace(
            result.coverage,
            displacement_entries=tuple(
                replace(
                    coverage_entry,
                    solid_entry=updated_solid_entries[
                        coverage_entry.solid_analysis_index
                    ],
                )
                for coverage_entry in result.coverage.displacement_entries
            ),
        ),
    )

    findings = build_imported_map_geometry_findings(result)
    assert [finding.code for finding in findings.map_findings] == [
        IMPORTED_MAP_GEOMETRY_DISPLACEMENTS_NOT_VALIDATED,
        "IMPORTED_MAP_GEOMETRY_BOUNDS_PARTIAL",
    ]
    report = render_imported_map_geometry_findings_text(findings)
    assert "Displacement surfaces were not validated" in report
    assert "2 displacement definition(s)" in report
    assert "2 solid(s)" in report


def test_displacement_coverage_corruption_is_rejected_without_partial_findings() -> None:
    result = _analysis(_vmf_text(world_specs=(("10", _ONE_DISPLACEMENT, None),)))
    corrupted = replace(
        result,
        coverage=replace(result.coverage, displacement_side_count=0),
    )

    with pytest.raises(ValueError, match="displacement side count"):
        build_imported_map_geometry_findings(corrupted)


def test_c6b_warning_only_report_returns_zero_and_keeps_stderr_empty(tmp_path: Path) -> None:
    path = tmp_path / "displacement.vmf"
    text = _vmf_text(world_specs=(("10", _ONE_DISPLACEMENT, None),))
    path.write_text(text, encoding="utf-8")
    before = path.read_bytes()

    code, stdout, stderr = _run_report(path)

    assert code == 0
    assert stderr == ""
    assert IMPORTED_MAP_GEOMETRY_DISPLACEMENTS_NOT_VALIDATED in stdout
    assert "1 displacement definition(s)" in stdout
    assert path.read_bytes() == before


def test_c6b_geometry_error_plus_displacement_warning_returns_one(tmp_path: Path) -> None:
    path = tmp_path / "displacement-error.vmf"
    text = _vmf_text(
        world_specs=(("10", _ONE_DISPLACEMENT, None),),
        plane_values=("not-a-plane", *CUBE_PLANE_VALUES[1:]),
    )
    path.write_text(text, encoding="utf-8")

    code, stdout, stderr = _run_report(path)

    assert code == 1
    assert stderr == ""
    assert IMPORTED_MAP_GEOMETRY_DISPLACEMENTS_NOT_VALIDATED in stdout
    assert "1 displacement definition(s)" in stdout
    assert "VMF_GEOMETRY_PLANE_SYNTAX_INVALID" in stdout
