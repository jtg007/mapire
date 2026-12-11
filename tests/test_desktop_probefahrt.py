"""Unit tests for tools/desktop_probefahrt CLI, display guards, reports, and split module structure."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from tools import desktop_probefahrt_steps
from tools.desktop_probefahrt import (
    DEFAULT_VMF_REL_PATH,
    GLHardwareInfo,
    LiveDesktopEnvironmentError,
    ProbefahrtReport,
    STATUS_EXPORT_SEALED_OK,
    STATUS_FAIL,
    STATUS_PASS,
    StepResult,
    _image_diff_metrics,
    _image_non_uniform_stats,
    _load_test_mprefab_definition,
    main,
    parse_args,
    validate_live_desktop_environment,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cli_defaults_and_options(tmp_path: Path) -> None:
    defaults = parse_args([])
    assert defaults.vmf == REPO_ROOT / DEFAULT_VMF_REL_PATH
    assert defaults.watch is False
    assert defaults.step_ms == 250
    assert defaults.artifacts_dir is None
    assert defaults.cordon_timeout == pytest.approx(120.0)

    custom = parse_args(
        [
            "--vmf",
            str(tmp_path / "map.vmf"),
            "--watch",
            "--step-ms",
            "400",
            "--artifacts-dir",
            str(tmp_path / "shots"),
            "--cordon-timeout",
            "45",
        ]
    )
    assert custom.vmf == tmp_path / "map.vmf"
    assert custom.watch is True
    assert custom.step_ms == 400
    assert custom.artifacts_dir == tmp_path / "shots"
    assert custom.cordon_timeout == pytest.approx(45.0)

    clamped = parse_args(["--step-ms", "-50", "--cordon-timeout", "1"])
    assert clamped.step_ms == 0
    assert clamped.cordon_timeout == pytest.approx(10.0)


def test_validate_live_desktop_environment_rejects_offscreen_and_headless() -> None:
    # Rejects QT_QPA_PLATFORM=offscreen and other headless platforms even when DISPLAY is set.
    for bad_qpa in ("offscreen", "OFFSCREEN", "minimal", "minimalegl", "wayland;offscreen"):
        with pytest.raises(LiveDesktopEnvironmentError, match="verboten"):
            validate_live_desktop_environment(
                {"QT_QPA_PLATFORM": bad_qpa, "DISPLAY": ":0", "WAYLAND_DISPLAY": "wayland-1"},
                platform_name="linux",
            )

    # Rejects missing DISPLAY and WAYLAND_DISPLAY on Linux (never silently falls back to offscreen).
    with pytest.raises(LiveDesktopEnvironmentError, match="WAYLAND_DISPLAY"):
        validate_live_desktop_environment({}, platform_name="linux")

    # Accepts genuine Linux Wayland / X11 and Windows sessions.
    assert validate_live_desktop_environment({"WAYLAND_DISPLAY": "wayland-0"}, platform_name="linux") == "wayland:wayland-0"
    assert validate_live_desktop_environment({"DISPLAY": ":0"}, platform_name="linux") == "x11::0"
    assert validate_live_desktop_environment({}, platform_name="win32") == "win32"


def test_probefahrt_report_formatting_and_verdict(tmp_path: Path) -> None:
    gl = GLHardwareInfo(
        platform="wayland",
        vendor="AMD",
        renderer="AMD Radeon RX 6700 XT",
        version="4.6 (Core Profile) Mesa 26.3.1",
        gl_error=0,
    )
    steps_ok = tuple(
        StepResult(
            index=i,
            name=f"Check {i}",
            passed=True,
            status=STATUS_EXPORT_SEALED_OK if i == 7 else STATUS_PASS,
            duration_ms=123.4 * i,
            detail=f"Detail {i}",
            artifacts=(f"step{i}.png",) if i == 1 else (),
        )
        for i in range(1, 8)
    )
    rep_ok = ProbefahrtReport(vmf_source=tmp_path / "demo.vmf", gl_info=gl, steps=steps_ok, total_ms=3456.7)
    assert rep_ok.passed is True
    text_ok = rep_ok.format_text()
    assert "AMD Radeon RX 6700 XT" in text_ok
    assert f"[{STATUS_EXPORT_SEALED_OK}]" in text_ok
    assert "GESAMT: [PASS] (7/7 Schritte)" in text_ok
    data = rep_ok.to_dict()
    assert data["passed"] is True
    assert len(data["steps"]) == 7
    assert data["gl_info"]["vendor"] == "AMD"

    steps_fail = (*steps_ok[:6], StepResult(7, "Cordon", False, STATUS_FAIL, 50.0, "RuntimeError: leak"))
    rep_fail = ProbefahrtReport(vmf_source=tmp_path / "demo.vmf", gl_info=gl, steps=steps_fail, total_ms=2000.0)
    assert rep_fail.passed is False
    assert "GESAMT: [FAIL] (6/7 Schritte)" in rep_fail.format_text()


def test_pixel_metric_helpers() -> None:
    uniform = np.full((64, 64, 3), 24, dtype=np.uint8)
    mean_u, std_u, uniq_u = _image_non_uniform_stats(uniform)
    assert mean_u == pytest.approx(24.0, abs=0.1)
    assert std_u == pytest.approx(0.0)
    assert uniq_u == 1

    grad = np.zeros((64, 64, 3), dtype=np.uint8)
    grad[:, :, 0] = np.arange(64, dtype=np.uint8)[None, :] * 4
    grad[:, :, 1] = np.arange(64, dtype=np.uint8)[:, None] * 4
    grad[:, :, 2] = 120
    _mean_g, std_g, uniq_g = _image_non_uniform_stats(grad)
    assert std_g > 20.0
    assert uniq_g > 32

    brighter = np.clip(grad.astype(np.int32) + 30, 0, 255).astype(np.uint8)
    mean_abs, changed_pct, luma_delta = _image_diff_metrics(grad, brighter)
    assert mean_abs > 20.0
    assert changed_pct > 95.0
    assert luma_delta > 20.0


def test_main_refuses_offscreen_platform(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    rc = main([])
    assert rc == 1
    captured = capsys.readouterr()
    assert "verboten" in captured.err


def test_desktop_probefahrt_split_modules_headroom_and_acyclic_imports() -> None:
    for rel_path in ("tools/desktop_probefahrt.py", "tools/desktop_probefahrt_steps.py"):
        line_count = len((REPO_ROOT / rel_path).read_text(encoding="utf-8").splitlines())
        assert line_count < 650, f"{rel_path} has {line_count} lines (must stay < 650 for ratchet headroom)"

    steps_path = REPO_ROOT / "tools" / "desktop_probefahrt_steps.py"
    tree = ast.parse(steps_path.read_text(encoding="utf-8"), filename=str(steps_path))
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
    assert not any(
        mod == "tools.desktop_probefahrt" or mod.startswith("tools.desktop_probefahrt.")
        for mod in imported_modules
    ), f"tools/desktop_probefahrt_steps.py must stay acyclic: {sorted(imported_modules)}"

    for step_name in (
        "step1_unified_open_and_gl_render",
        "step2_zero_px_layout_stability",
        "step3_quick_hide_entity_and_mprefab",
        "step4_command_palette_live_jumps",
        "step5_qwertz_altgr_bookmark_guard",
        "step6_cutaway_spotlight_and_undo",
        "step7_fast_region_cordon_compile",
    ):
        assert callable(getattr(desktop_probefahrt_steps, step_name))


def test_load_test_mprefab_definition_builds_self_contained_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import source.mprefab_bundle as mprefab_bundle

    monkeypatch.setattr(mprefab_bundle, "find_asset_forge_dist_dir", lambda: None)
    definition, label = _load_test_mprefab_definition(tmp_path)
    assert definition.asset_id == "probefahrt_bunker_01"
    assert label == "fixture:probefahrt_bunker_01"
    assert len(definition.pak_files) >= 2
    assert len(definition.vis_blockers) == 1
    assert len(definition.zones) == 1

