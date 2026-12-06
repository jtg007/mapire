"""COMPILE-001 through COMPILE-008: headless VBSP service semantics."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from source.compiler import CompileStage, VBSPCompileRequest, VBSPCompileService


def _request(tmp_path: Path, *, launcher: tuple[str, ...] = ()) -> VBSPCompileRequest:
    input_vmf = tmp_path / "fixture.vmf"
    input_vmf.write_text("world\n{\n}\n", encoding="utf-8")
    compiler = tmp_path / "fake-vbsp.exe"
    compiler.write_text("not executed directly", encoding="utf-8")
    game_path = tmp_path / "game"
    game_path.mkdir()
    (game_path / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    return VBSPCompileRequest(
        input_vmf_path=input_vmf,
        compiler_executable=compiler,
        game_path=game_path,
        launcher=launcher,
        timeout_seconds=17.0,
        working_directory=tmp_path,
    )


def test_compile_001_success_returns_complete_structured_result(monkeypatch, tmp_path: Path) -> None:
    request = _request(tmp_path)

    def fake_run(arguments, **kwargs):
        request.output_bsp_path.write_bytes(b"BSP\x00")
        return subprocess.CompletedProcess(arguments, 0, "completed stdout", "completed stderr")

    monkeypatch.setattr("source.compiler.service.subprocess.run", fake_run)

    result = VBSPCompileService().compile(request)

    assert result.success
    assert result.stage is CompileStage.OUTPUT_VALIDATION
    assert result.return_code == 0
    assert result.output_bsp_path == request.output_bsp_path
    assert result.duration_seconds >= 0.0
    assert result.diagnostics == ()


def test_compile_002_nonzero_return_code_is_a_structured_failure(monkeypatch, tmp_path: Path) -> None:
    request = _request(tmp_path)
    monkeypatch.setattr(
        "source.compiler.service.subprocess.run",
        lambda arguments, **kwargs: subprocess.CompletedProcess(arguments, 12, "fatal error: bad map", "stderr"),
    )

    result = VBSPCompileService().compile(request)

    assert not result.success
    assert result.stage is CompileStage.VBSP
    assert result.return_code == 12
    assert result.output_bsp_path is None
    assert {diagnostic.code for diagnostic in result.diagnostics} >= {"vbsp_failed", "fatal_vbsp_error"}


def test_compile_003_stdout_and_stderr_are_captured_without_truncation(monkeypatch, tmp_path: Path) -> None:
    request = _request(tmp_path)
    expected_stdout = "first line\nsecond line"
    expected_stderr = "compiler warning\nmore detail"

    def fake_run(arguments, **kwargs):
        request.output_bsp_path.write_bytes(b"BSP\x00")
        return subprocess.CompletedProcess(arguments, 0, expected_stdout, expected_stderr)

    monkeypatch.setattr("source.compiler.service.subprocess.run", fake_run)

    result = VBSPCompileService().compile(request)

    assert result.success
    assert result.stdout == expected_stdout
    assert result.stderr == expected_stderr


def test_compile_004_timeout_is_a_structured_failure(monkeypatch, tmp_path: Path) -> None:
    request = _request(tmp_path)

    def fake_run(arguments, **kwargs):
        raise subprocess.TimeoutExpired(arguments, timeout=17.0, output="partial stdout", stderr="partial stderr")

    monkeypatch.setattr("source.compiler.service.subprocess.run", fake_run)

    result = VBSPCompileService().compile(request)

    assert not result.success
    assert result.stage is CompileStage.VBSP
    assert result.return_code is None
    assert result.stdout == "partial stdout"
    assert result.stderr == "partial stderr"
    assert result.diagnostics[0].code == "timeout"


def test_compile_005_missing_executable_is_a_structured_failure(tmp_path: Path) -> None:
    request = _request(tmp_path)
    request = VBSPCompileRequest(
        input_vmf_path=request.input_vmf_path,
        compiler_executable=tmp_path / "missing-vbsp.exe",
        game_path=request.game_path,
    )

    result = VBSPCompileService().compile(request)

    assert not result.success
    assert result.stage is CompileStage.PREFLIGHT
    assert result.return_code is None
    assert result.diagnostics[0].code == "compiler_missing"


def test_compile_006_launcher_compiler_and_vbsp_arguments_remain_separate(monkeypatch, tmp_path: Path) -> None:
    request = _request(tmp_path, launcher=("wine", "--debug=-all"))
    captured: list[str] = []

    def fake_run(arguments, **kwargs):
        captured.extend(arguments)
        assert kwargs["shell"] is False
        request.output_bsp_path.write_bytes(b"BSP\x00")
        return subprocess.CompletedProcess(arguments, 0, "", "")

    monkeypatch.setattr("source.compiler.service.subprocess.run", fake_run)

    result = VBSPCompileService().compile(request)

    assert result.success
    assert captured == [
        "wine",
        "--debug=-all",
        str(request.compiler_executable),
        "-game",
        str(request.game_path),
        str(request.input_vmf_path),
    ]


def test_compile_007_expected_bsp_path_is_only_reported_for_a_nonempty_output(monkeypatch, tmp_path: Path) -> None:
    request = _request(tmp_path)

    def fake_run(arguments, **kwargs):
        request.output_bsp_path.write_bytes(b"BSP\x00")
        return subprocess.CompletedProcess(arguments, 0, "", "")

    monkeypatch.setattr("source.compiler.service.subprocess.run", fake_run)

    result = VBSPCompileService().compile(request)

    assert result.success
    assert result.output_bsp_path == tmp_path / "fixture.bsp"


def test_compile_008_existing_bsp_is_never_reported_as_a_fresh_success(monkeypatch, tmp_path: Path) -> None:
    request = _request(tmp_path)
    request.output_bsp_path.write_bytes(b"old BSP")

    def must_not_run(*args, **kwargs):
        pytest.fail("a stale BSP must block the compiler invocation")

    monkeypatch.setattr("source.compiler.service.subprocess.run", must_not_run)

    result = VBSPCompileService().compile(request)

    assert not result.success
    assert result.output_bsp_path is None
    assert result.diagnostics[0].code == "output_bsp_exists"


def test_compile_009_game_path_must_contain_gameinfo(tmp_path: Path) -> None:
    request = _request(tmp_path)
    (request.game_path / "gameinfo.txt").unlink()

    result = VBSPCompileService().compile(request)

    assert not result.success
    assert result.stage is CompileStage.PREFLIGHT
    assert result.diagnostics[0].code == "gameinfo_missing"


def test_compile_010_extensionless_vbsp_output_is_atomically_normalized(monkeypatch, tmp_path: Path) -> None:
    request = _request(tmp_path)
    extensionless = request.input_vmf_path.with_suffix("")

    def fake_run(arguments, **kwargs):
        extensionless.write_bytes(b"real BSP")
        return subprocess.CompletedProcess(arguments, 0, "", "")

    monkeypatch.setattr("source.compiler.service.subprocess.run", fake_run)

    result = VBSPCompileService().compile(request)

    assert result.success
    assert result.output_bsp_path == request.output_bsp_path
    assert request.output_bsp_path.read_bytes() == b"real BSP"
    assert not extensionless.exists()


def test_compile_011_existing_extensionless_output_is_not_reused(monkeypatch, tmp_path: Path) -> None:
    request = _request(tmp_path)
    extensionless = request.input_vmf_path.with_suffix("")
    extensionless.write_bytes(b"old BSP")
    monkeypatch.setattr(
        "source.compiler.service.subprocess.run",
        lambda arguments, **kwargs: subprocess.CompletedProcess(arguments, 0, "", ""),
    )

    result = VBSPCompileService().compile(request)

    assert not result.success
    assert result.output_bsp_path is None
    assert result.diagnostics[0].code == "output_bsp_stale"


def test_compile_012_empty_extensionless_output_is_rejected(monkeypatch, tmp_path: Path) -> None:
    request = _request(tmp_path)
    extensionless = request.input_vmf_path.with_suffix("")

    def fake_run(arguments, **kwargs):
        extensionless.write_bytes(b"")
        return subprocess.CompletedProcess(arguments, 0, "", "")

    monkeypatch.setattr("source.compiler.service.subprocess.run", fake_run)

    result = VBSPCompileService().compile(request)

    assert not result.success
    assert result.diagnostics[0].code == "output_bsp_empty"


def test_compile_013_canonical_output_wins_over_extensionless_candidate(monkeypatch, tmp_path: Path) -> None:
    request = _request(tmp_path)
    extensionless = request.input_vmf_path.with_suffix("")

    def fake_run(arguments, **kwargs):
        request.output_bsp_path.write_bytes(b"canonical BSP")
        extensionless.write_bytes(b"other BSP")
        return subprocess.CompletedProcess(arguments, 0, "", "")

    monkeypatch.setattr("source.compiler.service.subprocess.run", fake_run)

    result = VBSPCompileService().compile(request)

    assert result.success
    assert result.output_bsp_path == request.output_bsp_path
    assert request.output_bsp_path.read_bytes() == b"canonical BSP"
    assert extensionless.read_bytes() == b"other BSP"


def test_compile_014_multiple_noncanonical_outputs_are_rejected(monkeypatch, tmp_path: Path) -> None:
    request = _request(tmp_path)
    first = tmp_path / "fixture.alt"
    second = tmp_path / "fixture.other"

    def fake_run(arguments, **kwargs):
        first.write_bytes(b"one")
        second.write_bytes(b"two")
        return subprocess.CompletedProcess(arguments, 0, "", "")

    monkeypatch.setattr("source.compiler.service.subprocess.run", fake_run)

    result = VBSPCompileService().compile(request)

    assert not result.success
    assert result.diagnostics[0].code == "output_bsp_ambiguous"


def test_compile_015_nonzero_return_never_normalizes_extensionless_output(monkeypatch, tmp_path: Path) -> None:
    request = _request(tmp_path)
    extensionless = request.input_vmf_path.with_suffix("")

    def fake_run(arguments, **kwargs):
        extensionless.write_bytes(b"failed BSP")
        return subprocess.CompletedProcess(arguments, 7, "fatal error", "")

    monkeypatch.setattr("source.compiler.service.subprocess.run", fake_run)

    result = VBSPCompileService().compile(request)

    assert not result.success
    assert result.stage is CompileStage.VBSP
    assert extensionless.exists()
    assert not request.output_bsp_path.exists()


def test_compile_016_unrelated_output_is_not_accepted(monkeypatch, tmp_path: Path) -> None:
    request = _request(tmp_path)

    def fake_run(arguments, **kwargs):
        (tmp_path / "unrelated.bsp").write_bytes(b"not this compile")
        return subprocess.CompletedProcess(arguments, 0, "", "")

    monkeypatch.setattr("source.compiler.service.subprocess.run", fake_run)

    result = VBSPCompileService().compile(request)

    assert not result.success
    assert result.output_bsp_path is None
    assert result.diagnostics[0].code == "output_bsp_missing"


def test_compile_017_launcher_and_paths_with_spaces_keep_exact_argument_order(monkeypatch, tmp_path: Path) -> None:
    root = tmp_path / "build with spaces.and.dots"
    root.mkdir()
    input_vmf = root / "real.compile-smoke.vmf"
    input_vmf.write_text("world\n{\n}\n", encoding="utf-8")
    compiler = root / "Empires VBSP.release.exe"
    compiler.write_bytes(b"MZ fake PE")
    game_path = root / "Empires game"
    game_path.mkdir()
    (game_path / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    request = VBSPCompileRequest(
        input_vmf_path=input_vmf,
        compiler_executable=compiler,
        game_path=game_path,
        launcher=("wine",),
        timeout_seconds=17.0,
        working_directory=root,
    )
    captured = []

    def fake_run(arguments, **kwargs):
        captured.append((tuple(arguments), kwargs))
        request.output_bsp_path.write_bytes(b"BSP\x00")
        return subprocess.CompletedProcess(arguments, 0, "", "")

    monkeypatch.setattr("source.compiler.service.subprocess.run", fake_run)

    result = VBSPCompileService().compile(request)

    assert result.success
    assert captured[0][0] == (
        "wine",
        str(compiler),
        "-game",
        str(game_path),
        str(input_vmf),
    )
    assert captured[0][1]["shell"] is False


def test_compile_018_stages_referenced_local_terrain_generator_materials_into_game_dir(monkeypatch, tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    input_vmf = staging / "dynamic_wrap.vmf"
    input_vmf.write_text(
        'world\n{\n\tside { "material" "TERRAIN_GENERATOR/S_DEADBEEF" }\n}\n',
        encoding="utf-8",
    )
    staged_vmt = staging / "materials" / "terrain_generator" / "s_deadbeef.vmt"
    staged_vtf = staging / "materials" / "terrain_generator" / "custom_albedo.vtf"
    staged_vmt.parent.mkdir(parents=True, exist_ok=True)
    staged_vmt.write_text(
        '"WorldVertexTransition"\n{\n\t"$basetexture" "terrain_generator/custom_albedo"\n\t"$surfaceprop" "dirt"\n}\n',
        encoding="utf-8",
    )
    staged_vtf.write_bytes(b"VTF\x00" + b"\x00" * 80)

    compiler = tmp_path / "fake-vbsp.exe"
    compiler.write_text("fake", encoding="utf-8")
    game_path = tmp_path / "empires"
    game_path.mkdir()
    (game_path / "gameinfo.txt").write_text('"GameInfo" {}', encoding="utf-8")

    request = VBSPCompileRequest(
        input_vmf_path=input_vmf,
        compiler_executable=compiler,
        game_path=game_path,
        working_directory=staging,
    )

    def fake_run(arguments, **kwargs):
        # Verify both VMT and VTF were staged into game_path BEFORE VBSP runs.
        assert (game_path / "materials" / "terrain_generator" / "s_deadbeef.vmt").is_file()
        assert (game_path / "materials" / "terrain_generator" / "custom_albedo.vtf").is_file()
        request.output_bsp_path.write_bytes(b"BSP\x00")
        return subprocess.CompletedProcess(arguments, 0, "", "")

    monkeypatch.setattr("source.compiler.service.subprocess.run", fake_run)
    result = VBSPCompileService().compile(request)
    assert result.success

