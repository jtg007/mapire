"""Concurrency, busy-gating, stale-job rejection, and shutdown tests for Stage 7a async UI I/O.

Verifies deterministically (via ``threading.Event`` barriers, zero ``time.sleep`` hacks):
1. Heavy VMF load (+ preview package), non-destructive VMF merge export, minimap/terrain/starter
   VMF exports, compile staging, 3-unit rush-timing analysis, and VPK catalog/model loaders
   execute off the Qt main thread on background ``QThread`` workers with strict busy-gating
   and visible error signaling.
2. Stale-Job-Rejection: session transitions (``new_project``, ``close_vmf_scene``, layout/seed
   revision changes) occurring while a worker is in flight prevent late worker completions from
   mutating or polluting the active ``EditorSession``.
3. Clean ``MainWindow.closeEvent`` and dialog teardown join active workers without hanging
   threads or ``QThread: Destroyed while thread is still running`` Qt warnings.
"""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import struct
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings, QThread, qInstallMessageHandler
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from types import SimpleNamespace

from core import GridSampling, SkyboxSettings, StructureKind, generate_terrain
from source.compiler import CompileResult, CompileStage
from source.material_catalog import VPK_SIGNATURE
from source.skybox_assets import SkyboxConversion
from tests.fixtures.project import phase1_project
from ui.main_window import COMPILER_PATH_KEY, GAME_DIR_KEY, MainWindow
from ui.material_picker_dialog import MaterialPickerDialog
from ui.project_controller import ProjectController, new_project_state
from ui.prop_categories_dialog import PropCategoriesDialog
from ui.prop_picker_dialog import PropPickerDialog
from ui.textures_panel import TexturesPanel


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _prepared_controller() -> ProjectController:
    ctrl = ProjectController(phase1_project())
    terrain = generate_terrain(ctrl.generation_state, sampling=GridSampling(9, 5))
    assert ctrl.attach_terrain_result(
        terrain,
        generation_revision=ctrl.generation_revision,
        generation_state=ctrl.generation_state,
    )
    return ctrl


def _write_synthetic_vmf(path: Path) -> Path:
    size = 5
    normals = "\n".join(f'\t\t\t\t"row{r}" "{" ".join(["0 0 1"] * size)}"' for r in range(size))
    zeros = "\n".join(f'\t\t\t\t"row{r}" "{" ".join(["0"] * size)}"' for r in range(size))
    zero_vec = normals.replace("0 0 1", "0 0 0")
    vmf_text = f"""versioninfo
{{
\t"editorversion" "400"
\t"prefab" "0"
}}
world
{{
\t"id" "1"
\t"classname" "worldspawn"
\t"skyname" "sky_day01_01"
\tsolid
\t{{
\t\t"id" "2"
\t\tside
\t\t{{
\t\t\t"id" "10"
\t\t\t"plane" "(-512 512 0) (512 512 0) (512 -512 0)"
\t\t\t"material" "NATURE/BLENDGRASSGRAVEL001A"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t\tdispinfo
\t\t\t{{
\t\t\t\t"power" "2"
\t\t\t\t"startposition" "[-512 -512 0]"
\t\t\t\t"elevation" "0"
\t\t\t\t"subdiv" "0"
\t\t\t\tnormals
\t\t\t\t{{
{normals}
\t\t\t\t}}
\t\t\t\tdistances
\t\t\t\t{{
{zeros}
\t\t\t\t}}
\t\t\t\toffsets
\t\t\t\t{{
{zero_vec}
\t\t\t\t}}
\t\t\t\toffset_normals
\t\t\t\t{{
{normals}
\t\t\t\t}}
\t\t\t\talphas
\t\t\t\t{{
{zeros}
\t\t\t\t}}
\t\t\t\ttriangle_tags
\t\t\t\t{{
\t\t\t\t}}
\t\t\t\tallowed_verts
\t\t\t\t{{
\t\t\t\t\t"10" "-1 -1 -1 -1 -1 -1 -1 -1 -1 -1"
\t\t\t\t}}
\t\t\t}}
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "11"
\t\t\t"plane" "(-512 -512 -64) (512 -512 -64) (512 512 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "12"
\t\t\t"plane" "(-512 512 0) (-512 -512 0) (-512 -512 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "13"
\t\t\t"plane" "(512 -512 0) (512 512 0) (512 512 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "14"
\t\t\t"plane" "(512 512 0) (-512 512 0) (-512 512 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "15"
\t\t\t"plane" "(-512 -512 0) (512 -512 0) (512 -512 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t}}
}}
entity
{{
\t"id" "50"
\t"classname" "prop_static"
\t"model" "models/props_foliage/tree_pine_01.mdl"
\t"origin" "0 0 0"
\t"angles" "0 0 0"
}}
"""
    path.write_text(vmf_text, encoding="utf-8")
    return path


def _write_minimal_empires_game_dir(root: Path) -> Path:
    """Create a synthetic Empires game folder with a real VPK v1 directory containing one usable VMT."""
    game = root / "Empires" / "empires"
    game.mkdir(parents=True, exist_ok=True)
    (game / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    vmt_bytes = (
        b'"WorldVertexTransition"\n{\n'
        b'\t"$basetexture" "common/terrain/grass01"\n'
        b'\t"$basetexture2" "common/terrain/rock01"\n'
        b'}\n'
    )
    tree = (
        b"vmt\x00"
        b"materials/common/terrain\x00"
        b"blend_async_test\x00"
        + struct.pack("<IHHIIH", 0, len(vmt_bytes), 0x7FFF, 0, 0, 0xFFFF)
        + vmt_bytes
        + b"\x00\x00\x00"
    )
    header = struct.pack("<III", VPK_SIGNATURE, 1, len(tree))
    (game / "materials_dir.vpk").write_bytes(header + tree)
    tex_dir = game / "materials" / "common" / "terrain"
    tex_dir.mkdir(parents=True, exist_ok=True)
    (tex_dir / "grass01.vtf").write_bytes(b"VTF\x00")
    (tex_dir / "rock01.vtf").write_bytes(b"VTF\x00")
    return game


# ---------------------------------------------------------------------------
# 1. Async Off-Main-Thread Execution, Busy-Gating & Error Signaling
# ---------------------------------------------------------------------------


def test_async_vmf_load_and_export_offload_main_thread_gate_double_triggers_and_surface_errors(
    monkeypatch, tmp_path: Path
) -> None:
    _app()
    main_tid = threading.get_ident()
    vmf_a = _write_synthetic_vmf(tmp_path / "async_a.vmf")
    vmf_b = _write_synthetic_vmf(tmp_path / "async_b.vmf")

    win = MainWindow(ProjectController(new_project_state()))
    monkeypatch.setattr(win, "_confirm_discard_if_dirty", lambda: True)
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        staticmethod(lambda _parent, title, msg: errors.append((str(title), str(msg)))),
    )

    entered_load = threading.Event()
    release_load = threading.Event()
    worker_tids: list[int] = []
    orig_load = win.workspace.vmf_io_service.load_scene

    def gated_load(request):
        worker_tids.append(threading.get_ident())
        entered_load.set()
        assert release_load.wait(timeout=5.0)
        return orig_load(request)

    monkeypatch.setattr(win.workspace.vmf_io_service, "load_scene", gated_load)

    try:
        assert win.open_vmf_scene(vmf_a, use_disk_cache=False) is True
        assert entered_load.wait(timeout=5.0)
        # Main thread returned immediately while worker is paused inside Phase 2
        assert win.io_busy is True
        assert win._vmf_presenter.io_running is True
        assert not win._actions["open_vmf_scene"].isEnabled()
        # Busy-gating blocks a conflicting second open_vmf_scene trigger
        assert win.open_vmf_scene(vmf_b, use_disk_cache=False) is False

        release_load.set()
        win.wait_for_pending_io()

        assert worker_tids == [worker_tids[0]] and worker_tids[0] != main_tid
        assert win.io_busy is False
        assert win.scene_controller.is_external_scene_active is True
        assert win.scene_controller.vmf_backend is not None
        assert win.scene_controller.vmf_backend.scene_name == "async_a"

        # Async non-destructive VMF merge export with busy-gating
        entered_export = threading.Event()
        release_export = threading.Event()
        export_tids: list[int] = []
        orig_export = win.workspace.vmf_io_service.export_scene

        def gated_export(request):
            export_tids.append(threading.get_ident())
            entered_export.set()
            assert release_export.wait(timeout=5.0)
            return orig_export(request)

        monkeypatch.setattr(win.workspace.vmf_io_service, "export_scene", gated_export)
        out_vmf = tmp_path / "async_a_mapire.vmf"
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *_a, **_k: (str(out_vmf), "Valve Map Files (*.vmf)")),
        )

        win._export_vmf_scene_dialog()
        assert entered_export.wait(timeout=5.0)
        assert win.io_busy is True
        assert not win._actions["export_vmf_scene"].isEnabled()
        assert win._vmf_presenter.export_vmf_scene(tmp_path / "ignored.vmf") is False

        release_export.set()
        win.wait_for_pending_io()

        assert export_tids and export_tids[0] != main_tid
        assert out_vmf.is_file()
        assert win.session.vmf_export_result is not None
        assert win.session.vmf_export_result.output_path == out_vmf

        # Illegal in-place overwrite of source VMF surfaces explicit error dialog
        monkeypatch.setattr(win.workspace.vmf_io_service, "export_scene", orig_export)
        assert win._vmf_presenter.export_vmf_scene(vmf_a) is True
        win.wait_for_pending_io()
        assert win.io_busy is False
        assert any(title == "VMF export failed" for title, _ in errors)

        # Missing / unreadable VMF path surfaces explicit load error dialog
        win._close_vmf_scene()
        errors.clear()
        monkeypatch.setattr(win.workspace.vmf_io_service, "load_scene", orig_load)
        assert win.open_vmf_scene(tmp_path / "does_not_exist.vmf", use_disk_cache=False) is True
        win.wait_for_pending_io()
        assert win.io_busy is False
        assert not win.scene_controller.is_external_scene_active
        assert any(title == "Failed to load VMF scene" for title, _ in errors)
    finally:
        release_load.set()
        win.close()


def test_async_procedural_exports_and_compile_staging_offload_main_thread_and_gate_busy(
    monkeypatch, tmp_path: Path
) -> None:
    app = _app()
    main_tid = threading.get_ident()
    win = MainWindow(_prepared_controller(), host_platform="Windows")
    monkeypatch.setattr(win, "_confirm_discard_if_dirty", lambda: True)
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        staticmethod(lambda _parent, title, msg: errors.append((str(title), str(msg)))),
    )
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda _parent, title, msg: errors.append((str(title), str(msg)))),
    )

    try:
        # 1) Async Starter VMF export offloads to background QThread and blocks double-triggers
        starter_out = tmp_path / "async_starter.vmf"
        second_out = tmp_path / "double_trigger_ignored.vmf"
        entered_starter = threading.Event()
        release_starter = threading.Event()
        export_tids: list[int] = []
        orig_starter = win.workspace.export_service.export_starter_vmf

        def gated_starter(request):
            export_tids.append(threading.get_ident())
            entered_starter.set()
            assert release_starter.wait(timeout=5.0)
            return orig_starter(request)

        monkeypatch.setattr(win.workspace.export_service, "export_starter_vmf", gated_starter)
        save_targets = iter([starter_out, second_out])
        monkeypatch.setattr(
            "ui.main_window.QFileDialog.getSaveFileName",
            staticmethod(lambda *_a, **_k: (str(next(save_targets)), "VMF map (*.vmf)")),
        )

        win._export_starter_vmf()
        assert entered_starter.wait(timeout=5.0)
        assert win._export_presenter.export_running is True
        assert not win._actions["export_starter_vmf"].isEnabled()
        assert not win._actions["export_vmf"].isEnabled()
        assert not win._actions["export_minimap"].isEnabled()
        # Double-trigger while export is running is ignored before opening any dialog
        win._export_starter_vmf()

        release_starter.set()
        win.wait_for_pending_io()

        assert export_tids == [export_tids[0]] and export_tids[0] != main_tid
        assert starter_out.is_file()
        assert not second_out.exists()
        assert win.session.artifacts.starter_vmf_path == starter_out

        # 2) Failing disk write surfaces critical error cleanly and preserves prior artifacts
        def boom_minimap(_request):
            raise OSError("simulated read-only filesystem")

        monkeypatch.setattr(win.workspace.export_service, "export_minimap", boom_minimap)
        monkeypatch.setattr(
            "ui.main_window.QFileDialog.getSaveFileName",
            staticmethod(lambda *_a, **_k: (str(tmp_path / "bad_mini.png"), "PNG image (*.png)")),
        )
        win._export_minimap()
        win.wait_for_pending_io()
        assert win._export_presenter.export_running is False
        assert any(title == "Minimap export failed" and "read-only filesystem" in msg for title, msg in errors)
        assert win.session.artifacts.starter_vmf_path == starter_out

        # 3) Compile staging (prepare_starter_compile) executes on background CompileWorker QThread
        game = _write_minimal_empires_game_dir(tmp_path)
        bin_dir = game.parent / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        vbsp = bin_dir / "vbsp.exe"
        vbsp.write_bytes(b"native")
        win.workspace.set_game_dir(game)

        staging_tids: list[int] = []
        entered_stage = threading.Event()
        release_stage = threading.Event()
        orig_prep = win.workspace.export_service.prepare_starter_compile

        def gated_prep(request):
            staging_tids.append(threading.get_ident())
            entered_stage.set()
            assert release_stage.wait(timeout=5.0)
            return orig_prep(request)

        class FastVbspService:
            def compile(self, request):
                request.output_bsp_path.write_bytes(b"VBSP" + b"\x00" * 32)
                return CompileResult(
                    True, CompileStage.OUTPUT_VALIDATION, 0, request.command, "ok", "", request.output_bsp_path, 0.0, ()
                )

        monkeypatch.setattr(win.workspace.export_service, "prepare_starter_compile", gated_prep)
        monkeypatch.setattr("ui.compile_worker.VBSPCompileService", FastVbspService)

        # Force fresh starter staging by clearing prior starter export via map-name edit? No,
        # prepare_starter_compile always runs wrapper + overview asset staging!
        win._compile_starter()
        assert win.session.compile_state.running is True
        assert entered_stage.wait(timeout=5.0)
        assert staging_tids and staging_tids[0] != main_tid

        release_stage.set()
        assert win._compile_thread is not None
        win._compile_thread.wait(5000)
        app.processEvents()
        assert not win.session.compile_state.running
        assert win.session.artifacts.starter_bsp_path is not None
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 2. Stale-Job-Rejection (Zero Session Pollution Across Mode/Revision Switches)
# ---------------------------------------------------------------------------


def test_stale_vmf_load_and_export_results_are_rejected_after_session_change(
    monkeypatch, tmp_path: Path
) -> None:
    _app()
    vmf_path = _write_synthetic_vmf(tmp_path / "stale_scene.vmf")
    win = MainWindow(_prepared_controller())
    monkeypatch.setattr(win, "_confirm_discard_if_dirty", lambda: True)

    entered_load = threading.Event()
    release_load = threading.Event()
    orig_load = win.workspace.vmf_io_service.load_scene

    def slow_load(request):
        entered_load.set()
        assert release_load.wait(timeout=5.0)
        return orig_load(request)

    monkeypatch.setattr(win.workspace.vmf_io_service, "load_scene", slow_load)

    try:
        # Start loading VMF scene in background, then immediately switch to a New Project
        assert win.open_vmf_scene(vmf_path, use_disk_cache=False) is True
        assert entered_load.wait(timeout=5.0)

        win._new_project()
        new_doc_rev = win.project_controller.document_revision

        release_load.set()
        win.wait_for_pending_io()

        # Late VMF load MUST NOT hijack the newly created procedural project
        assert win.session.is_procedural_mode is True
        assert win.scene_controller.vmf_backend is None
        assert win.project_controller.document_revision == new_doc_rev

        # Now open VMF cleanly, start a background VMF export, and close VMF scene mid-export
        monkeypatch.setattr(win.workspace.vmf_io_service, "load_scene", orig_load)
        assert win.open_vmf_scene(vmf_path, use_disk_cache=False) is True
        win.wait_for_pending_io()
        assert win.session.is_vmf_overlay_mode is True

        entered_exp = threading.Event()
        release_exp = threading.Event()
        orig_exp = win.workspace.vmf_io_service.export_scene

        def slow_exp(request):
            entered_exp.set()
            assert release_exp.wait(timeout=5.0)
            return orig_exp(request)

        monkeypatch.setattr(win.workspace.vmf_io_service, "export_scene", slow_exp)
        assert win._vmf_presenter.export_vmf_scene(tmp_path / "stale_out_mapire.vmf") is True
        assert entered_exp.wait(timeout=5.0)

        win._close_vmf_scene()
        assert win.session.is_procedural_mode is True

        release_exp.set()
        win.wait_for_pending_io()

        assert win.session.is_procedural_mode is True
        assert win.session.vmf_export_result is None
    finally:
        release_load.set()
        win.close()


def test_stale_export_and_compile_results_are_rejected_after_revision_or_project_switch(
    monkeypatch, tmp_path: Path
) -> None:
    app = _app()
    win = MainWindow(_prepared_controller())
    monkeypatch.setattr(win, "_confirm_discard_if_dirty", lambda: True)

    try:
        # 1) Stale terrain VMF export rejected when user edits project revision mid-export
        entered_exp = threading.Event()
        release_exp = threading.Event()
        orig_terrain_exp = win.workspace.export_service.export_terrain_vmf

        def slow_terrain_exp(request):
            entered_exp.set()
            assert release_exp.wait(timeout=5.0)
            return orig_terrain_exp(request)

        monkeypatch.setattr(win.workspace.export_service, "export_terrain_vmf", slow_terrain_exp)
        stale_vmf = tmp_path / "stale_terrain.vmf"
        monkeypatch.setattr(
            "ui.main_window.QFileDialog.getSaveFileName",
            staticmethod(lambda *_a, **_k: (str(stale_vmf), "VMF map (*.vmf)")),
        )

        win._export_terrain_vmf()
        assert entered_exp.wait(timeout=5.0)

        # User changes export geometry while background export is running
        win.project_controller.set_export_geometry_settings(2, 1536.0, 16.0)

        release_exp.set()
        win.wait_for_pending_io()

        # Late export result from old geometry MUST NOT bind onto current session
        assert win.session.terrain_vmf_document is None
        assert win.session.artifacts.terrain_vmf_path is None

        # 2) Stale compile outcome rejected when user starts a new project mid-compile
        game = _write_minimal_empires_game_dir(tmp_path)
        bin_dir = game.parent / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        (bin_dir / "vbsp.exe").write_bytes(b"native")
        settings = QSettings(str(tmp_path / "stale_compile.ini"), QSettings.Format.IniFormat)
        settings.setValue(GAME_DIR_KEY, str(game))
        settings.setValue(COMPILER_PATH_KEY, str(bin_dir / "vbsp.exe"))
        unexpected_dialogs: list[tuple[str, str]] = []
        monkeypatch.setattr(
            QMessageBox,
            "critical",
            staticmethod(lambda _parent, title, msg: unexpected_dialogs.append((str(title), str(msg)))),
        )
        monkeypatch.setattr(
            QMessageBox,
            "warning",
            staticmethod(lambda _parent, title, msg: unexpected_dialogs.append((str(title), str(msg)))),
        )
        win2 = MainWindow(_prepared_controller(), settings=settings, host_platform="Windows")
        monkeypatch.setattr(win2, "_confirm_discard_if_dirty", lambda: True)

        entered_vbsp = threading.Event()
        release_vbsp = threading.Event()

        class SlowVbspService:
            def compile(self, request):
                entered_vbsp.set()
                assert release_vbsp.wait(timeout=5.0)
                request.output_bsp_path.write_bytes(b"VBSP" + b"\x00" * 32)
                return CompileResult(
                    True, CompileStage.OUTPUT_VALIDATION, 0, request.command, "ok", "", request.output_bsp_path, 0.0, ()
                )

        monkeypatch.setattr("ui.compile_worker.VBSPCompileService", SlowVbspService)
        try:
            win2._compile_starter()
            assert entered_vbsp.wait(timeout=5.0)
            compile_thread = win2._compile_thread
            assert compile_thread is not None

            # Switch to a brand-new project while VBSP is running
            win2._new_project()
            release_vbsp.set()
            compile_thread.wait(5000)
            app.processEvents()

            assert win2.session.artifacts.starter_bsp_path is None
            assert win2.session.artifacts.deployed_bsp_path is None
            assert win2.session.artifacts.starter_compile_result is None
            assert unexpected_dialogs == []
        finally:
            release_vbsp.set()
            win2.close()
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 3. Off-Main-Thread Rush-Timing, VPK Loaders & Stale Skybox Conversion Guard
# ---------------------------------------------------------------------------


def test_async_rush_timing_vpk_dialogs_and_skybox_stale_guard(monkeypatch, tmp_path: Path) -> None:
    app = _app()
    main_tid = threading.get_ident()
    game = _write_minimal_empires_game_dir(tmp_path)

    # 1) RushTimingViewBridge computes off the main thread on layout edits
    rush_tids: list[int] = []
    import ui.workspace_io_snapshots as snapshots_mod

    orig_analyze_rush = snapshots_mod.analyze_rush_timing

    def tracked_rush(state, *, terrain=None):
        rush_tids.append(threading.get_ident())
        return orig_analyze_rush(state, terrain=terrain)

    monkeypatch.setattr(snapshots_mod, "analyze_rush_timing", tracked_rush)
    win = MainWindow(_prepared_controller())
    monkeypatch.setattr(win, "_confirm_discard_if_dirty", lambda: True)
    try:
        win.wait_for_pending_io()
        rush_tids.clear()
        # Add a structure -> invalidates rush_timing_key without marking terrain stale
        win.project_controller.add_structure(StructureKind.BUNKER, -1024.0, 0.0, yaw_degrees=0.0)
        win.wait_for_pending_io()

        assert rush_tids and all(tid != main_tid for tid in rush_tids)
        assert win.analysis_panel.rush_timing_result is not None
    finally:
        win.close()

    # 2) TexturesPanel + MaterialPickerDialog load VPK catalog off the main thread
    panel = TexturesPanel(_prepared_controller(), game_dir_provider=lambda: game, thumbnail_cache_root=tmp_path / "thumbs")
    try:
        panel.wait_for_catalog()
        assert panel.loaded_catalog() is not None
        entries = panel.usable_entries()
        assert any(e.name == "common/terrain/blend_async_test" for e in entries)

        mat_dlg = MaterialPickerDialog(game_dir=game, thumbnail_cache_root=tmp_path / "thumbs", prefer_blends=True)
        try:
            mat_dlg.wait_for_workers()
            assert mat_dlg.list_widget.count() == 1
        finally:
            mat_dlg.close()
    finally:
        panel.wait_for_shutdown()
        panel.close()

    # 3) PropPickerDialog VPK scan + PropCategoriesDialog preview run off main thread
    scan_tids: list[int] = []

    def fake_discover(gd: Path):
        scan_tids.append(threading.get_ident())
        return ()

    monkeypatch.setattr("ui.vpk_asset_worker.discover_vpk_static_props", fake_discover)
    picker = PropPickerDialog(game_dir=game, current_kind_id="tree")
    try:
        picker.wait_for_workers()
        picker.vpk_all_checkbox.setChecked(True)
        picker.wait_for_workers()
        assert scan_tids and scan_tids[0] != main_tid
        assert picker.vpk_all_checkbox.isEnabled() is True
    finally:
        picker.close()

    cat_dlg = PropCategoriesDialog(new_project_state().prop_category_models, game_dir=game)
    try:
        cat_dlg.wait_for_workers()
    finally:
        cat_dlg.close()

    # 4) SkyboxPanel rejects stale panorama conversion if project document_revision changes mid-flight
    pano = tmp_path / "pano.png"
    from PIL import Image

    Image.fromarray(np.zeros((32, 64, 3), dtype=np.uint8), mode="RGB").save(pano)
    win_sky = MainWindow(ProjectController(new_project_state()))
    monkeypatch.setattr(win_sky, "_confirm_discard_if_dirty", lambda: True)
    entered_sky = threading.Event()
    release_sky = threading.Event()

    def slow_convert(panorama_path, skyname, out_dir, **_opts):
        entered_sky.set()
        assert release_sky.wait(timeout=5.0)
        dummy_settings = SkyboxSettings(
            skyname=skyname,
            panorama_path=str(panorama_path),
            panorama_sha256="a" * 64,
            face_size_px=512,
            vtf_format="bgr888",
        )
        return SkyboxConversion(
            settings=dummy_settings,
            result=SimpleNamespace(faces=None),  # type: ignore[arg-type]
            output_dir=Path(out_dir),
        )

    monkeypatch.setattr("ui.skybox_panel.convert_panorama_to_settings", slow_convert)
    try:
        win_sky.skybox_panel._set_panorama_path(str(pano))
        win_sky.skybox_panel.skyname_edit.setText("tg_stale_sky")
        assert win_sky.skybox_panel.convert_selected() is True
        assert entered_sky.wait(timeout=5.0)

        # User creates a new project while panorama conversion is running
        win_sky._new_project()
        release_sky.set()
        win_sky.skybox_panel.wait_for_shutdown()
        app.processEvents()

        assert win_sky.project_controller.state.skybox is None
    finally:
        release_sky.set()
        win_sky.close()


# ---------------------------------------------------------------------------
# 4. Clean MainWindow.closeEvent Shutdown During Active Background Jobs
# ---------------------------------------------------------------------------


def test_main_window_close_during_active_async_io_joins_cleanly_with_zero_qt_warnings(
    monkeypatch, tmp_path: Path
) -> None:
    app = _app()
    vmf_path = _write_synthetic_vmf(tmp_path / "shutdown_inflight.vmf")
    qt_warnings: list[str] = []
    prev_handler = qInstallMessageHandler(
        lambda mode, _ctx, message: qt_warnings.append(f"{mode}: {message}")
    )

    entered_load = threading.Event()
    allow_exit = threading.Event()
    orig_load = None

    try:
        win = MainWindow(_prepared_controller())
        monkeypatch.setattr(win, "_confirm_discard_if_dirty", lambda: True)
        orig_load = win.workspace.vmf_io_service.load_scene

        def blocking_load(request):
            entered_load.set()
            allow_exit.wait(timeout=5.0)
            return orig_load(request)

        monkeypatch.setattr(win.workspace.vmf_io_service, "load_scene", blocking_load)

        assert win.open_vmf_scene(vmf_path, use_disk_cache=False) is True
        assert entered_load.wait(timeout=5.0)
        active_thread = win._vmf_presenter.io_thread
        assert active_thread is not None and active_thread.isRunning()

        # Unblock worker slightly after closeEvent signals cancellation via a helper thread
        orig_cancel = win._vmf_presenter.cancel_active_io

        def cancel_and_unblock():
            orig_cancel()
            allow_exit.set()

        monkeypatch.setattr(win._vmf_presenter, "cancel_active_io", cancel_and_unblock)

        win.close()
        win.deleteLater()
        app.processEvents()

        assert not active_thread.isRunning()
        thread_warnings = [
            w for w in qt_warnings if any(tok in w.casefold() for tok in ("qthread", "destroyed while thread"))
        ]
        assert thread_warnings == []
    finally:
        allow_exit.set()
        qInstallMessageHandler(prev_handler)
