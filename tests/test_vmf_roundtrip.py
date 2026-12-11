"""Wave-1 tests: lossless empty roundtrip, non-destructive guard, VBSP delta, and GUI VMF mode (D-160)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import time

import pytest
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from source.compiler import CompileDiagnostic, CompileResult, CompileStage, DiagnosticSeverity
from source.vmf_scene import (
    compare_vbsp_results,
    compare_vmf_structure,
    default_mapire_export_path,
    export_vmf_readonly_roundtrip,
)
from ui.main_window import MainWindow
from ui.project_controller import ProjectController, new_project_state

REAL_DECOMPILED_VMF = Path("temp/emp_tropicvendetta_rc4_d.vmf")
REAL_ORIGINAL_VMF = Path("temp/emp_s_mountain_pass_a1_v7b_global_smooth_cliff_feet.vmf")


def _app() -> QApplication:
    inst = QApplication.instance()
    if inst is None:
        inst = QApplication([])
    return inst


def test_export_refuses_to_overwrite_original(tmp_path: Path):
    src = tmp_path / "sample.vmf"
    src.write_text('world\n{\n\t"id" "1"\n\t"classname" "worldspawn"\n}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="refuses to overwrite"):
        export_vmf_readonly_roundtrip(src, src)
    assert default_mapire_export_path(src) == tmp_path / "sample_mapire.vmf"


def test_roundtrip_preserves_mixed_case_entities_and_outputs(tmp_path: Path):
    src = tmp_path / "clean_ref.vmf"
    src.write_text(
        """versioninfo
{
\t"editorversion" "400"
\t"mapversion" "1"
\t"formatversion" "100"
}
world
{
\t"id" "1"
\t"classname" "worldspawn"
\tsolid
\t{
\t\t"id" "2"
\t\tside
\t\t{
\t\t\t"id" "3"
\t\t\t"plane" "(-512 512 0) (512 512 0) (512 -512 0)"
\t\t\t"material" "nature/grass01"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"lightmapscale" "16"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "4"
\t\t\t"plane" "(-512 -512 -64) (512 -512 -64) (512 512 -64)"
\t\t\t"material" "tools/toolsnodraw"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"lightmapscale" "16"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "5"
\t\t\t"plane" "(-512 512 0) (-512 -512 0) (-512 -512 -64)"
\t\t\t"material" "tools/toolsnodraw"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"lightmapscale" "16"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "6"
\t\t\t"plane" "(512 512 -64) (512 -512 -64) (512 -512 0)"
\t\t\t"material" "tools/toolsnodraw"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"lightmapscale" "16"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "7"
\t\t\t"plane" "(512 512 0) (-512 512 0) (-512 512 -64)"
\t\t\t"material" "tools/toolsnodraw"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"lightmapscale" "16"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "8"
\t\t\t"plane" "(512 -512 -64) (-512 -512 -64) (-512 -512 0)"
\t\t\t"material" "tools/toolsnodraw"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"lightmapscale" "16"
\t\t}
\t}
}
entity
{
\t"id" "20"
\t"classname" "emp_info_player_NF"
\t"spawnEnabled" "1"
\t"pointNumber" "0"
\t"origin" "0 0 16"
\t"angles" "0 90 0"
}
entity
{
\t"id" "21"
\t"classname" "emp_resource_point"
\t"targetname" "res_A"
\t"ResourcesSecond" "1.5"
\t"origin" "128 0 8"
\tconnections
\t{
\t\t"OnEnable" "prop_res_A,InputEnable,,0,-1"
\t\t"OnDisable" "prop_res_A,InputDisable,,0,-1"
\t}
}
""",
        encoding="utf-8",
    )
    orig_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    out = export_vmf_readonly_roundtrip(src)
    assert hashlib.sha256(src.read_bytes()).hexdigest() == orig_sha
    diff = compare_vmf_structure(src, out)
    assert diff.is_lossless
    assert diff.lost_brushes == 0
    assert diff.lost_displacements == 0
    assert diff.lost_entities == 0
    assert diff.lost_outputs == 0
    assert diff.classname_casing_mismatches == ()
    assert diff.key_casing_mismatches == ()


@pytest.mark.parametrize("vmf_path", [REAL_DECOMPILED_VMF, REAL_ORIGINAL_VMF])
def test_real_empires_vmf_empty_roundtrip_is_lossless(vmf_path: Path, tmp_path: Path):
    if not vmf_path.is_file():
        pytest.skip(f"{vmf_path} not present")
    orig_sha = hashlib.sha256(vmf_path.read_bytes()).hexdigest()
    out = tmp_path / f"{vmf_path.stem}_mapire.vmf"
    export_vmf_readonly_roundtrip(vmf_path, out)
    assert hashlib.sha256(vmf_path.read_bytes()).hexdigest() == orig_sha
    diff = compare_vmf_structure(vmf_path, out)
    assert diff.is_lossless, f"Roundtrip diff not lossless: {diff}"


def test_compile_delta_detects_only_new_regressions(tmp_path: Path):
    def _res(*, leaked: bool = False, stdout: str = "", errs: tuple[str, ...] = ()) -> CompileResult:
        diags = [CompileDiagnostic(code=code, message=code, severity=DiagnosticSeverity.ERROR) for code in errs]
        if leaked:
            diags.append(CompileDiagnostic(code="leak_detected", message="leaked", severity=DiagnosticSeverity.WARNING))
        return CompileResult(
            success=not errs and not leaked,
            stage=CompileStage.VBSP,
            return_code=0 if not errs else 1,
            command=("vbsp",),
            stdout=("**** leaked ****\n" + stdout) if leaked else stdout,
            stderr="",
            output_bsp_path=(tmp_path / "a.bsp") if not errs else None,
            duration_seconds=0.1,
            diagnostics=tuple(diags),
        )

    # Pre-existing decompile leak & areaportal warning unchanged -> no regression
    base = _res(leaked=True, stdout="Brush 42: areaportal brush doesn't touch two areas")
    same = _res(leaked=True, stdout="Brush 42: areaportal brush doesn't touch two areas")
    assert compare_vbsp_results(base, same).no_regressions

    # Clean baseline + NEW leak -> regression!
    clean = _res(leaked=False)
    broken_leak = _res(leaked=True)
    delta = compare_vbsp_results(clean, broken_leak)
    assert not delta.no_regressions
    assert delta.new_leak

    # Clean baseline + NEW areaportal error -> regression!
    broken_ap = _res(stdout="Brush 99: areaportal error touching one area")
    delta_ap = compare_vbsp_results(clean, broken_ap)
    assert not delta_ap.no_regressions
    assert delta_ap.new_areaportal_errors


def test_gui_vmf_scene_mode_locks_procedural_and_renders_fast(tmp_path: Path):
    _app()
    src = REAL_DECOMPILED_VMF if REAL_DECOMPILED_VMF.is_file() else (tmp_path / "fallback.vmf")
    if not src.is_file():
        from tests.test_vmf_scene_loader import _write_synthetic_bspsource_vmf
        _write_synthetic_bspsource_vmf(src)

    win = MainWindow(ProjectController(new_project_state()))
    win.resize(1024, 720)
    try:
        # Single authoritative VMF workflow (legacy analyze_vmf_geometry removed)
        assert "open_vmf_scene" in win._actions
        assert "analyze_vmf_geometry" not in win._actions
        assert win._actions["generate_terrain"].isEnabled()

        win.open_vmf_scene(src, use_disk_cache=False)
        win.wait_for_pending_io()
        assert win.scene_controller.is_external_scene_active
        assert not win._actions["generate_terrain"].isEnabled()
        assert not win._actions["compare_seeds"].isEnabled()
        assert not win.terrain_workflow_panel.isEnabled()
        assert win._actions["export_vmf_scene"].isEnabled()
        assert win._actions["close_vmf_scene"].isEnabled()
        assert [win.workflow_tabs.tabText(i) for i in range(win.workflow_tabs.count())] == [
            "Scene",
            "World && Style",
            "Check",
            "Build",
        ]
        assert win.workflow_tabs.tabText(win.workflow_tabs.currentIndex()) == "Scene"
        assert not win.vmf_mode_banner.isHidden()

        # Warm static background cache once, then measure cached pan/zoom paint frame time
        img = QImage(1024, 720, QImage.Format.Format_ARGB32)
        win.map_editor.render(img)
        times_ms = []
        for dx in (15.0, -10.0, 20.0, -15.0, 10.0):
            win.map_editor.transform.pan(dx, 5.0)
            t0 = time.perf_counter()
            win.map_editor.render(img)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        median_ms = sorted(times_ms)[len(times_ms) // 2]
        assert median_ms < 50.0, f"Cached 2D pan frame too slow: {median_ms:.1f} ms"

        # Return cleanly to procedural mode
        win._close_vmf_scene()
        assert not win.scene_controller.is_external_scene_active
        assert win._actions["generate_terrain"].isEnabled()
        assert win.terrain_workflow_panel.isEnabled()
        assert not win._actions["export_vmf_scene"].isEnabled()
        assert win.workflow_tabs.tabText(0) == "Map"
        assert win.vmf_mode_banner.isHidden()
    finally:
        win.close()
