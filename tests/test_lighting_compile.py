"""VVIS + VRAD stages of the compile service (D-105): structured results, no real tools."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from source.compiler import (
    CompileRequestError,
    CompileStage,
    LightingCompileRequest,
    LightingCompileService,
)


def _request(tmp_path: Path, **kwargs) -> LightingCompileRequest:
    bsp = tmp_path / "map.bsp"
    bsp.write_bytes(b"BSP-v1")
    for name in ("vvis.exe", "vrad.exe"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    game = tmp_path / "game"
    game.mkdir()
    (game / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    return LightingCompileRequest(
        bsp_path=bsp,
        vvis_executable=tmp_path / "vvis.exe",
        vrad_executable=tmp_path / "vrad.exe",
        game_path=game,
        launcher=("wine",),
        **kwargs,
    )


def _patch_run(monkeypatch, request, behaviours):
    """behaviours: tool name -> (returncode, stdout, rewrite_bsp)."""

    calls: list[list[str]] = []

    def fake_run(arguments, **kwargs):
        calls.append(list(arguments))
        tool = Path(arguments[1]).stem
        code, out, rewrite = behaviours[tool]
        if rewrite:
            request.bsp_path.write_bytes(request.bsp_path.read_bytes() + tool.encode())
        return subprocess.CompletedProcess(arguments, code, out, "")

    monkeypatch.setattr("source.compiler.lighting.subprocess.run", fake_run)
    return calls


def test_both_stages_succeed_in_order(monkeypatch, tmp_path):
    request = _request(tmp_path)
    calls = _patch_run(monkeypatch, request, {"vvis": (0, "ok", True), "vrad": (0, "ok", True)})

    result = LightingCompileService().compile(request)

    assert result.success
    assert [s.stage for s in result.stages] == [CompileStage.VVIS, CompileStage.VRAD]
    assert result.output_bsp_path == request.bsp_path
    assert calls[0] == ["wine", str(request.vvis_executable), "-fast", "-game", str(request.game_path), "map"]
    assert calls[1][1] == str(request.vrad_executable)
    assert "-fast" not in calls[1]  # D-115: VRAD -fast leaves seam lines on displacement tile edges
    assert "-both" in calls[1]
    assert "-StaticPropLighting" in calls[1] and "-StaticPropPolys" in calls[1]
    assert request.timeout_seconds >= 900.0


def test_vvis_failure_skips_vrad(monkeypatch, tmp_path):
    request = _request(tmp_path)
    calls = _patch_run(monkeypatch, request, {"vvis": (1, "boom", False), "vrad": (0, "", True)})

    result = LightingCompileService().compile(request)

    assert not result.success
    assert len(calls) == 1
    assert result.stages[0].stage is CompileStage.VVIS
    assert result.diagnostics[0].code == "vvis_failed"
    assert result.output_bsp_path is None


def test_unknown_light_specifier_fails_vrad(monkeypatch, tmp_path):
    request = _request(tmp_path)
    _patch_run(monkeypatch, request, {
        "vvis": (0, "", True),
        "vrad": (0, "unknown light specifier type - brightnessHDR", True),
    })

    result = LightingCompileService().compile(request)

    assert not result.success
    assert result.diagnostics[0].code == "vrad_unknown_light_specifier"


def test_success_without_rewrite_is_not_trusted(monkeypatch, tmp_path):
    request = _request(tmp_path)
    _patch_run(monkeypatch, request, {"vvis": (0, "", False), "vrad": (0, "", True)})

    result = LightingCompileService().compile(request)

    assert not result.success
    assert result.diagnostics[0].code == "output_bsp_unchanged"


def test_timeout_is_structured(monkeypatch, tmp_path):
    request = _request(tmp_path)

    def fake_run(arguments, **kwargs):
        raise subprocess.TimeoutExpired(arguments, 1.0, output=b"partial")

    monkeypatch.setattr("source.compiler.lighting.subprocess.run", fake_run)
    result = LightingCompileService().compile(request)

    assert not result.success
    assert result.diagnostics[0].code == "timeout"
    assert result.stages[0].stdout == "partial"


def test_preflight_missing_bsp(tmp_path):
    request = _request(tmp_path)
    request.bsp_path.unlink()

    result = LightingCompileService().compile(request)

    assert not result.success
    assert result.stages[0].stage is CompileStage.PREFLIGHT
    assert result.diagnostics[0].code == "input_bsp_missing"


def test_request_validation(tmp_path):
    with pytest.raises(CompileRequestError):
        _request(tmp_path, timeout_seconds=0.0)
