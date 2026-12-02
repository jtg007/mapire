"""Focused PHA-C6B tests for the headless imported-map geometry command."""

from dataclasses import replace
from io import StringIO
from pathlib import Path
import subprocess
import sys

import pytest

import source.vmf_import.geometry_report as report_module
from core.imported_map import (
    ImportedSolidGeometryAnalysisConfig,
    build_imported_map_geometry_findings,
    render_imported_map_geometry_findings_text,
)
from source.vmf_import import read_imported_map_text
from tests.test_imported_solid_geometry_analysis import CUBE_PLANE_VALUES


REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_TOLERANCES = (
    "--determinant-epsilon",
    "0.125",
    "--classification-epsilon",
    "0.25",
    "--position-epsilon",
    "0.375",
    "--polygon-epsilon",
    "0.5",
    "--volume-epsilon",
    "0.625",
)


def _vmf_with_solids(
    solid_values: tuple[tuple[str, ...], ...] = (),
) -> str:
    lines = ["world", "{", '    "id" "1"']
    for solid_index, values in enumerate(solid_values, start=10):
        lines.extend(("    solid", "    {", f'        "id" "{solid_index}"'))
        for side_index, value in enumerate(values, start=100):
            lines.extend(
                (
                    "        side",
                    "        {",
                    f'            "id" "{side_index}"',
                    f'            "plane" "{value}"',
                    "        }",
                )
            )
        lines.append("    }")
    lines.extend(("}", ""))
    return "\n".join(lines)


def _valid_vmf() -> str:
    return _vmf_with_solids((CUBE_PLANE_VALUES,))


def _open_vmf() -> str:
    return _vmf_with_solids((CUBE_PLANE_VALUES[:-1],))


def _invalid_plane_vmf() -> str:
    return _vmf_with_solids((("not-a-plane", *CUBE_PLANE_VALUES[1:]),))


def _write_vmf(path: Path, content: str) -> bytes:
    path.write_text(content, encoding="utf-8", newline="\n")
    return path.read_bytes()


def _args(path: Path, *extra: str) -> list[str]:
    return [str(path), *REQUIRED_TOLERANCES, *extra]


def _run_direct(path: Path, config: ImportedSolidGeometryAnalysisConfig | None = None):
    stdout = StringIO()
    stderr = StringIO()
    result = report_module.run_geometry_report_command(
        path,
        config=config
        or ImportedSolidGeometryAnalysisConfig(
            determinant_epsilon=0.0,
            classification_epsilon=1e-9,
            position_epsilon=1e-9,
            polygon_epsilon=1e-9,
            volume_epsilon=1e-9,
        ),
        stdout=stdout,
        stderr=stderr,
    )
    return result, stdout.getvalue(), stderr.getvalue()


def _warning_only_analysis():
    valid = report_module.analyze_imported_map_geometry(
        read_imported_map_text(_vmf_with_solids((CUBE_PLANE_VALUES, CUBE_PLANE_VALUES))).scene,
        config=ImportedSolidGeometryAnalysisConfig(
            determinant_epsilon=0.0,
            classification_epsilon=1e-9,
            position_epsilon=1e-9,
            polygon_epsilon=1e-9,
            volume_epsilon=1e-9,
        ),
    )
    second = valid.solid_entries[1]
    assert second.analysis.spatial_summary_result is not None
    entries = (
        valid.solid_entries[0],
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
    return replace(
        valid,
        solid_entries=entries,
        diagnostics=(),
        spatial_summary_solid_count=1,
        solids_with_diagnostics_count=0,
        bounds_contributing_solid_count=1,
        bounds_excluded_solid_count=1,
        bounds_cover_all_solids=False,
    )


def test_command_help_is_available(capsys: pytest.CaptureFixture[str]) -> None:
    result = report_module.main(["--help"])
    captured = capsys.readouterr()

    assert result == 0
    assert "usage:" in captured.out
    assert "vmf_path" in captured.out
    for option in REQUIRED_TOLERANCES[::2]:
        assert option in captured.out
    assert captured.err == ""


def test_missing_vmf_positional_argument_is_rejected(
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = report_module.main(list(REQUIRED_TOLERANCES))
    captured = capsys.readouterr()

    assert result == 2
    assert captured.out == ""
    assert "Geometry report failed:" in captured.err
    assert "vmf_path" in captured.err


def test_two_vmf_paths_are_rejected_as_unsupported_invocation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first = tmp_path / "first.vmf"
    second = tmp_path / "second.vmf"
    _write_vmf(first, _valid_vmf())
    _write_vmf(second, _valid_vmf())

    result = report_module.main(_args(first, str(second)))
    captured = capsys.readouterr()

    assert result == 2
    assert captured.out == ""
    assert "Geometry report failed:" in captured.err


def test_missing_input_file_returns_exit_code_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing = tmp_path / "missing.vmf"

    result = report_module.main(_args(missing))
    captured = capsys.readouterr()

    assert result == 2
    assert captured.out == ""
    assert captured.err == f"Geometry report failed: input file does not exist: {missing}\n"


def test_non_file_input_returns_exit_code_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    directory = tmp_path / "directory"
    directory.mkdir()

    result = report_module.main(_args(directory))
    captured = capsys.readouterr()

    assert result == 2
    assert captured.out == ""
    assert "input path is not a regular file" in captured.err


def test_file_read_failure_returns_exit_code_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "unreadable.vmf"
    _write_vmf(path, _valid_vmf())

    def fail_read(_path: Path):
        raise PermissionError("permission denied")

    monkeypatch.setattr(report_module, "read_imported_map_file", fail_read)
    result, stdout, stderr = _run_direct(path)

    assert result == 2
    assert stdout == ""
    assert stderr == "Geometry report failed: unable to read VMF: permission denied\n"


def test_malformed_numeric_epsilon_is_rejected(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "valid.vmf"
    _write_vmf(path, _valid_vmf())
    args = _args(path)
    args[2] = "not-a-float"

    result = report_module.main(args)
    captured = capsys.readouterr()

    assert result == 2
    assert captured.out == ""
    assert "not-a-float is not a floating-point value" in captured.err


@pytest.mark.parametrize("value", ("nan", "inf", "-inf"))
def test_nonfinite_numeric_epsilon_is_rejected(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    value: str,
) -> None:
    path = tmp_path / "valid.vmf"
    _write_vmf(path, _valid_vmf())
    args = _args(path)
    args[2] = value

    result = report_module.main(args)
    captured = capsys.readouterr()

    assert result == 2
    assert "must be a finite floating-point value" in captured.err


def test_all_tolerances_enter_config_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "valid.vmf"
    _write_vmf(path, _valid_vmf())
    real_analyzer = report_module.analyze_imported_map_geometry
    seen: list[ImportedSolidGeometryAnalysisConfig] = []

    def capture(scene, *, config):
        seen.append(config)
        return real_analyzer(scene, config=config)

    monkeypatch.setattr(report_module, "analyze_imported_map_geometry", capture)
    assert report_module.main(_args(path)) == 0

    assert len(seen) == 1
    assert seen[0] == ImportedSolidGeometryAnalysisConfig(
        determinant_epsilon=0.125,
        classification_epsilon=0.25,
        position_epsilon=0.375,
        polygon_epsilon=0.5,
        volume_epsilon=0.625,
    )


def test_finite_negative_tolerances_are_forwarded_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "valid.vmf"
    _write_vmf(path, _valid_vmf())
    real_analyzer = report_module.analyze_imported_map_geometry
    seen: list[ImportedSolidGeometryAnalysisConfig] = []

    def capture(scene, *, config):
        seen.append(config)
        return real_analyzer(scene, config=config)

    monkeypatch.setattr(report_module, "analyze_imported_map_geometry", capture)
    args = _args(path)
    args[2] = "-0.125"
    args[4] = "-0.25"
    args[6] = "-0.375"
    args[8] = "-0.5"
    args[10] = "-0.625"

    assert report_module.main(args) == 1
    assert seen == [
        ImportedSolidGeometryAnalysisConfig(
            determinant_epsilon=-0.125,
            classification_epsilon=-0.25,
            position_epsilon=-0.375,
            polygon_epsilon=-0.5,
            volume_epsilon=-0.625,
        )
    ]


def test_no_canonical_defaults_means_all_tolerances_are_required(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "valid.vmf"
    _write_vmf(path, _valid_vmf())

    result = report_module.main([str(path)])
    captured = capsys.readouterr()

    assert result == 2
    assert "--determinant-epsilon" in captured.err


def test_existing_file_loader_is_reused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "valid.vmf"
    _write_vmf(path, _valid_vmf())
    real_loader = report_module.read_imported_map_file
    seen: list[Path] = []

    def capture(input_path: Path):
        seen.append(input_path)
        return real_loader(input_path)

    monkeypatch.setattr(report_module, "read_imported_map_file", capture)
    assert report_module.main(_args(path)) == 0

    assert seen == [path]


def test_analyzer_findings_builder_and_renderer_are_called_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "valid.vmf"
    _write_vmf(path, _valid_vmf())
    real_analyzer = report_module.analyze_imported_map_geometry
    real_builder = report_module.build_imported_map_geometry_findings
    real_renderer = report_module.render_imported_map_geometry_findings_text
    calls = {"analyzer": 0, "builder": 0, "renderer": 0}

    def analyzer(scene, *, config):
        calls["analyzer"] += 1
        return real_analyzer(scene, config=config)

    def builder(map_analysis):
        calls["builder"] += 1
        return real_builder(map_analysis)

    def renderer(findings):
        calls["renderer"] += 1
        return real_renderer(findings)

    monkeypatch.setattr(report_module, "analyze_imported_map_geometry", analyzer)
    monkeypatch.setattr(report_module, "build_imported_map_geometry_findings", builder)
    monkeypatch.setattr(report_module, "render_imported_map_geometry_findings_text", renderer)

    assert report_module.main(_args(path)) == 0
    assert calls == {"analyzer": 1, "builder": 1, "renderer": 1}


def test_command_does_not_call_lower_level_geometry_stages_directly() -> None:
    source_path = report_module.__file__
    assert source_path is not None
    source = Path(source_path).read_text(encoding="utf-8")

    for forbidden in (
        "analyze_imported_solid_geometry",
        "parse_imported_solid_planes",
        "intersect_three_planes",
        "classify_point_against_plane",
        "evaluate_candidate_positive_halfspace_containment",
        "validate_imported_solid_face_candidates",
        "validate_imported_solid_shell_topology",
        "validate_imported_solid_convexity_and_volume",
        "compute_imported_solid_spatial_summary",
    ):
        assert forbidden not in source


def test_valid_map_returns_exit_code_0_and_readable_report(
    tmp_path: Path,
) -> None:
    path = tmp_path / "valid.vmf"
    before = _write_vmf(path, _valid_vmf())

    result, stdout, stderr = _run_direct(path)

    assert result == 0
    assert "Imported map geometry findings" in stdout
    assert "Solids: 1" in stdout
    assert "No geometry findings." in stdout
    assert "Bounds coverage: 1 of 1 solids" in stdout
    assert stderr == ""
    assert path.read_bytes() == before


def test_empty_map_returns_exit_code_0_with_existing_empty_report(
    tmp_path: Path,
) -> None:
    path = tmp_path / "empty.vmf"
    _write_vmf(path, _vmf_with_solids())

    result, stdout, stderr = _run_direct(path)

    assert result == 0
    assert "Solids: 0" in stdout
    assert "Findings: none" in stdout
    assert "Bounds coverage: unavailable" in stdout
    assert "No geometry findings." in stdout
    assert stderr == ""


def test_warning_only_findings_return_exit_code_0(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "warning.vmf"
    _write_vmf(path, _valid_vmf())
    warning_analysis = _warning_only_analysis()
    monkeypatch.setattr(
        report_module,
        "analyze_imported_map_geometry",
        lambda _scene, *, config: warning_analysis,
    )

    result, stdout, stderr = _run_direct(path)

    assert result == 0
    assert "1 warning" in stdout
    assert "Map bounds are only partial" in stdout
    assert stderr == ""


def test_geometry_error_returns_exit_code_1_and_prints_full_report(
    tmp_path: Path,
) -> None:
    path = tmp_path / "open.vmf"
    _write_vmf(path, _open_vmf())

    result, stdout, stderr = _run_direct(path)

    assert result == 1
    assert "Brush is open" in stdout
    assert "VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES" in stdout
    assert stderr == ""


def test_invalid_plane_is_a_normal_geometry_finding_not_command_failure(
    tmp_path: Path,
) -> None:
    path = tmp_path / "invalid-plane.vmf"
    _write_vmf(path, _invalid_plane_vmf())

    result, stdout, stderr = _run_direct(path)

    assert result == 1
    assert "Invalid brush plane" in stdout
    assert "VMF_GEOMETRY_PLANE_SYNTAX_INVALID" in stdout
    assert stderr == ""


def test_parser_failure_returns_exit_code_2_without_traceback(
    tmp_path: Path,
) -> None:
    path = tmp_path / "malformed.vmf"
    _write_vmf(path, 'world\n{\n    "id" "1"\n')

    result, stdout, stderr = _run_direct(path)

    assert result == 2
    assert stdout == ""
    assert stderr.startswith("Geometry report failed: unable to load VMF:")
    assert "Traceback" not in stderr


def test_import_failure_without_scene_returns_exit_code_2(
    tmp_path: Path,
) -> None:
    path = tmp_path / "missing-world.vmf"
    _write_vmf(path, 'entity\n{\n    "id" "1"\n}\n')

    result, stdout, stderr = _run_direct(path)

    assert result == 2
    assert stdout == ""
    assert "unable to import VMF" in stderr
    assert "VMF document has no top-level world section" in stderr


def test_structural_value_error_returns_exit_code_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "valid.vmf"
    _write_vmf(path, _valid_vmf())

    def fail_analysis(_scene, *, config):
        raise ValueError("structural corruption")

    monkeypatch.setattr(report_module, "analyze_imported_map_geometry", fail_analysis)
    result, stdout, stderr = _run_direct(path)

    assert result == 2
    assert stdout == ""
    assert stderr == (
        "Geometry report failed: imported analysis data is inconsistent: "
        "structural corruption\n"
    )


def test_normal_geometry_findings_do_not_write_failure_text_to_stderr(
    tmp_path: Path,
) -> None:
    path = tmp_path / "open.vmf"
    _write_vmf(path, _open_vmf())

    result, stdout, stderr = _run_direct(path)

    assert result == 1
    assert stdout
    assert "Geometry report failed" not in stdout
    assert stderr == ""


def test_renderer_output_is_preserved_with_one_trailing_newline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "valid.vmf"
    _write_vmf(path, _valid_vmf())
    monkeypatch.setattr(
        report_module,
        "render_imported_map_geometry_findings_text",
        lambda _findings: "stable report",
    )

    result, stdout, stderr = _run_direct(path)

    assert result == 0
    assert stdout == "stable report\n"
    assert stdout.count("\n") == 1
    assert stderr == ""


def test_renderer_existing_trailing_newline_is_not_duplicated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "valid.vmf"
    _write_vmf(path, _valid_vmf())
    monkeypatch.setattr(
        report_module,
        "render_imported_map_geometry_findings_text",
        lambda _findings: "stable report\n",
    )

    result, stdout, _stderr = _run_direct(path)

    assert result == 0
    assert stdout == "stable report\n"


def test_repeated_invocation_is_deterministic(tmp_path: Path) -> None:
    path = tmp_path / "open.vmf"
    _write_vmf(path, _open_vmf())

    first = _run_direct(path)
    second = _run_direct(path)

    assert first == second


def test_actual_module_invocation_reports_valid_cube(tmp_path: Path) -> None:
    path = tmp_path / "valid.vmf"
    before = _write_vmf(path, _valid_vmf())

    completed = subprocess.run(
        [sys.executable, "-m", "source.vmf_import.geometry_report", *_args(path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0
    assert "Imported map geometry findings" in completed.stdout
    assert "Solids: 1" in completed.stdout
    assert "No geometry findings." in completed.stdout
    assert "Bounds coverage: 1 of 1 solids" in completed.stdout
    assert completed.stderr == ""
    assert path.read_bytes() == before


def test_actual_module_invocation_reports_geometry_error(tmp_path: Path) -> None:
    path = tmp_path / "open.vmf"
    _write_vmf(path, _open_vmf())

    completed = subprocess.run(
        [sys.executable, "-m", "source.vmf_import.geometry_report", *_args(path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 1
    assert "Brush is open" in completed.stdout
    assert "VMF_GEOMETRY_SOLID_SHELL_OPEN_EDGES" in completed.stdout
    assert completed.stderr == ""


def test_module_has_no_gui_import_or_core_source_reverse_dependency() -> None:
    source_path = report_module.__file__
    assert source_path is not None
    source = Path(source_path).read_text(encoding="utf-8")
    assert "PySide6" not in source
    assert "import ui" not in source
    assert "from ui" not in source

    for core_path in (REPO_ROOT / "core").rglob("*.py"):
        core_source = core_path.read_text(encoding="utf-8")
        assert "from source" not in core_source
        assert "import source" not in core_source


def test_command_module_supports_direct_module_help() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "source.vmf_import.geometry_report", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0
    assert "Analyze one VMF's imported brush geometry" in completed.stdout
    assert completed.stderr == ""
