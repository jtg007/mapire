"""Starter-only leak rejection remains opt-in and sidecar-aware."""

from __future__ import annotations

from pathlib import Path
import subprocess

from source.compiler import CompileStage, VBSPCompileRequest, VBSPCompileService


def _request(tmp_path: Path, *, reject_leaks: bool) -> VBSPCompileRequest:
    input_vmf = tmp_path / "starter.vmf"
    input_vmf.write_text("world\n{\n}\n", encoding="utf-8")
    compiler = tmp_path / "vbsp.exe"
    compiler.write_bytes(b"fake")
    game = tmp_path / "game"
    game.mkdir()
    (game / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    return VBSPCompileRequest(
        input_vmf_path=input_vmf,
        compiler_executable=compiler,
        game_path=game,
        working_directory=tmp_path,
        reject_leaks=reject_leaks,
    )


def test_compile_leak_001_explicit_vbsp_leak_marker_rejects_starter_only(monkeypatch, tmp_path: Path) -> None:
    request = _request(tmp_path, reject_leaks=True)

    def fake_run(arguments, **kwargs):
        request.output_bsp_path.write_bytes(b"BSP")
        return subprocess.CompletedProcess(arguments, 0, "*** leaked ***", "")

    monkeypatch.setattr("source.compiler.service.subprocess.run", fake_run)
    result = VBSPCompileService().compile(request)

    assert not result.success
    assert result.stage is CompileStage.VBSP
    assert result.output_bsp_path is None
    assert result.diagnostics[0].code == "vbsp_leak_detected"


def test_compile_leak_002_fresh_lin_sidecar_rejects_even_without_log_substring(monkeypatch, tmp_path: Path) -> None:
    request = _request(tmp_path, reject_leaks=True)

    def fake_run(arguments, **kwargs):
        request.output_bsp_path.write_bytes(b"BSP")
        request.input_vmf_path.with_suffix(".lin").write_text("leak path", encoding="utf-8")
        return subprocess.CompletedProcess(arguments, 0, "compile complete", "")

    monkeypatch.setattr("source.compiler.service.subprocess.run", fake_run)
    result = VBSPCompileService().compile(request)

    assert not result.success
    assert result.diagnostics[0].code == "vbsp_leak_detected"


def test_compile_leak_003_unchanged_old_lin_sidecar_does_not_reject(monkeypatch, tmp_path: Path) -> None:
    request = _request(tmp_path, reject_leaks=True)
    sidecar = request.input_vmf_path.with_suffix(".lin")
    sidecar.write_text("old leak path", encoding="utf-8")

    def fake_run(arguments, **kwargs):
        request.output_bsp_path.write_bytes(b"BSP")
        return subprocess.CompletedProcess(arguments, 0, "compile complete", "")

    monkeypatch.setattr("source.compiler.service.subprocess.run", fake_run)
    result = VBSPCompileService().compile(request)

    assert result.success


def test_compile_leak_004_plain_word_leak_is_not_a_false_positive(monkeypatch, tmp_path: Path) -> None:
    request = _request(tmp_path, reject_leaks=True)

    def fake_run(arguments, **kwargs):
        request.output_bsp_path.write_bytes(b"BSP")
        return subprocess.CompletedProcess(arguments, 0, "compiler leak test completed", "")

    monkeypatch.setattr("source.compiler.service.subprocess.run", fake_run)
    result = VBSPCompileService().compile(request)

    assert result.success


def test_compile_leak_005_extensionless_output_ignores_vbsp_prt_sidecar(monkeypatch, tmp_path: Path) -> None:
    request = _request(tmp_path, reject_leaks=True)

    def fake_run(arguments, **kwargs):
        request.input_vmf_path.with_suffix("").write_bytes(b"BSP")
        request.input_vmf_path.with_suffix(".prt").write_text("portal data", encoding="utf-8")
        return subprocess.CompletedProcess(arguments, 0, "compile complete", "")

    monkeypatch.setattr("source.compiler.service.subprocess.run", fake_run)
    result = VBSPCompileService().compile(request)

    assert result.success
    assert result.output_bsp_path == request.output_bsp_path
    assert result.output_bsp_path.is_file()
