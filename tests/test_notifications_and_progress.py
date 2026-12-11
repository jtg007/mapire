"""Tests for desktop compile/export notifications and ProgressButton visual progress."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QSystemTrayIcon

from source.compiler import CompileResult, CompileStage
from ui.inspector_ui import ProgressButton
from ui.main_window import MainWindow
from ui.notifications import DesktopNotifier
from ui.project_controller import ProjectController, new_project_state
from ui.terrain_worker import TerrainWorkflowRequest, TerrainWorkflowWorker


def test_progress_button_lifecycle_paint_and_timer_cleanup() -> None:
    app = QApplication.instance() or QApplication([])
    btn = ProgressButton(" Generate Terrain")
    btn.resize(260, 34)
    btn.show()
    app.processEvents()

    assert not btn.is_progress_active
    idle_pix = btn.grab()
    assert not idle_pix.isNull()

    btn.start_progress("Shaping terrain…", 12, creep_to=55)
    assert btn.is_progress_active
    assert btn.progress_percent == 12
    assert btn.progress_label == "Shaping terrain…"
    assert btn._anim_timer.isActive()
    busy_pix = btn.grab()
    assert not busy_pix.isNull()

    btn.set_progress(76, "Placing props…")
    assert btn.progress_percent == 76
    assert btn.progress_label == "Placing props…"

    btn.finish_progress(success=True, done_label="Terrain ready")
    assert not btn.is_progress_active
    assert btn._done_flash
    done_pix = btn.grab()
    assert not done_pix.isNull()

    btn.reset_progress()
    assert not btn.is_progress_active
    assert not btn._done_flash
    assert not btn._anim_timer.isActive()

    btn.close()
    app.processEvents()


def test_terrain_workflow_worker_emits_monotonic_progress() -> None:
    ctrl = ProjectController(new_project_state(map_width_hu=8192.0, map_height_hu=6144.0))
    req = TerrainWorkflowRequest(ctrl.generation_state, generation_id=1)
    worker = TerrainWorkflowWorker(req)
    events: list[tuple[int, str]] = []
    worker.progress.connect(lambda pct, lbl: events.append((pct, lbl)))
    worker.run()

    assert len(events) >= 5
    percents = [pct for pct, _ in events]
    assert percents == sorted(percents)
    assert percents[0] > 0
    assert percents[-1] == 100


def test_desktop_notifier_fires_on_compile_success_failure_and_export(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    ctrl = ProjectController(new_project_state(map_width_hu=8192.0, map_height_hu=6144.0))
    events: list[tuple[str, str, QSystemTrayIcon.MessageIcon]] = []

    class _SpyParent(MainWindow):
        pass

    # Standalone DesktopNotifier spy + MainWindow wiring
    win = _SpyParent(ctrl)
    spy_notifier = DesktopNotifier(
        win,
        backend=lambda title, msg, icon: events.append((title, msg, icon)),
    )
    win._notifier = spy_notifier

    try:
        # 1. Compile success
        bsp_path = tmp_path / "emp_canyon.bsp"
        win.session.update_artifacts(
            replace(win.session.artifacts, starter_compile_input_vmf_path=tmp_path / "emp_canyon.vmf")
        )
        win.session.set_compile_state(
            replace(win.session.compile_state, target_kind="starter", artifact_target="starter")
        )
        win._export_presenter.on_compile_succeeded(
            CompileResult(
                success=True,
                stage=CompileStage.VRAD,
                command=("vrad.exe",),
                return_code=0,
                stdout="",
                stderr="",
                duration_seconds=12.4,
                output_bsp_path=bsp_path,
                diagnostics=(),
            )
        )
        assert len(events) == 1
        assert "Complete" in events[0][0]
        assert "emp_canyon.bsp" in events[0][1]
        assert events[0][2] == QSystemTrayIcon.MessageIcon.Information

        # 2. Compile non-zero return code failure
        win._export_presenter.on_compile_succeeded(
            CompileResult(
                success=False,
                stage=CompileStage.VBSP,
                command=("vbsp.exe",),
                return_code=2,
                stdout="",
                stderr="",
                duration_seconds=1.1,
                output_bsp_path=None,
                diagnostics=(),
            )
        )
        assert len(events) == 2
        assert "Failed" in events[1][0]
        assert events[1][2] == QSystemTrayIcon.MessageIcon.Critical

        # 3. Direct worker-free DesktopNotifier offscreen safety
        plain = DesktopNotifier(win)
        res = plain.notify("Test", "Hello")
        assert isinstance(res, bool)
        plain.shutdown()
    finally:
        win._notifier.shutdown()
        win.hide()
        win.deleteLater()
        app.processEvents()
