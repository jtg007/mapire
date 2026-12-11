"""Domain tests for Windows re-compile cleanup, atomic file retries, cancel compile, and failure surfacing."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from threading import Event
import time

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
import pytest

from source.compiler import (
    CompileDiagnostic,
    CompileResult,
    CompileStage,
    LightingCompileRequest,
    LightingCompileService,
    PakRequest,
    VBSPCompileRequest,
    VBSPCompileService,
    atomic_replace,
    cleanup_compile_artifacts,
    pack_custom_assets,
    safe_unlink,
)
from source.compiler.process_runner import run_cancellable_process
from ui.compile_worker import CompileWorker
from ui.main_window import GAME_DIR_KEY, MainWindow


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_atomic_replace_retries_transient_windows_lock(monkeypatch, tmp_path: Path) -> None:
    src = tmp_path / "temp.bsp"
    dst = tmp_path / "target.bsp"
    src.write_bytes(b"fresh-bsp")
    dst.write_bytes(b"old-bsp")

    attempts = {"count": 0}
    real_replace = os.replace

    def flaky_replace(a, b):
        attempts["count"] += 1
        if attempts["count"] <= 3:
            raise PermissionError(13, "WinError 32 sharing violation")
        real_replace(a, b)

    monkeypatch.setattr("source.compiler.fs_utils.sys.platform", "win32")
    monkeypatch.setattr("source.compiler.fs_utils.os.replace", flaky_replace)
    monkeypatch.setattr("source.compiler.fs_utils.time.sleep", lambda _s: None)

    atomic_replace(src, dst, retries=6, base_delay_s=0.01)
    assert attempts["count"] == 4
    assert dst.read_bytes() == b"fresh-bsp"
    assert not src.exists()


def test_safe_unlink_ignore_errors_never_raises(monkeypatch, tmp_path: Path) -> None:
    target = tmp_path / "locked.tmp"
    target.write_bytes(b"locked")

    def always_locked(self, missing_ok=False):
        raise PermissionError("still locked")

    monkeypatch.setattr(Path, "unlink", always_locked)
    monkeypatch.setattr("source.compiler.fs_utils.time.sleep", lambda _s: None)
    assert safe_unlink(target, retries=2, ignore_errors=True) is False


def test_cleanup_compile_artifacts_removes_stale_bsp_and_sidecars(tmp_path: Path) -> None:
    vmf = tmp_path / "map_compile_starter.vmf"
    vmf.write_text("world {}", encoding="utf-8")
    stale_files = (
        vmf.with_suffix(".bsp"),
        vmf.with_suffix(".prt"),
        vmf.with_suffix(".lin"),
        vmf.with_suffix(".log"),
        vmf.with_suffix(""),
    )
    for item in stale_files:
        item.write_bytes(b"stale")

    cleanup_compile_artifacts(vmf, strict_bsp=True)
    assert vmf.is_file()
    for item in stale_files:
        assert not item.exists()


def test_run_cancellable_process_terminates_sleeping_child_promptly(tmp_path: Path) -> None:
    cancel = Event()
    cmd = [sys.executable, "-c", "import time; time.sleep(30)"]

    import threading

    def trigger_cancel():
        time.sleep(0.2)
        cancel.set()

    t = threading.Thread(target=trigger_cancel, daemon=True)
    t.start()
    started = time.monotonic()
    outcome = run_cancellable_process(
        cmd,
        cwd=tmp_path,
        env=None,
        timeout_seconds=15.0,
        cancel_event=cancel,
        poll_interval_s=0.05,
    )
    elapsed = time.monotonic() - started
    t.join(timeout=2.0)

    assert outcome.cancelled is True
    assert outcome.timed_out is False
    assert elapsed < 4.0


def test_vbsp_and_lighting_services_honor_cancel_event(tmp_path: Path) -> None:
    game = tmp_path / "game"
    game.mkdir()
    (game / "gameinfo.txt").write_text('"GameInfo" {}', encoding="utf-8")
    vmf = tmp_path / "test_map.vmf"
    vmf.write_text('world { "classname" "worldspawn" }\n', encoding="utf-8")
    fake_exe = tmp_path / "fake_tool.exe"
    fake_exe.write_bytes(b"stub")

    cancel = Event()
    cancel.set()

    vbsp_req = VBSPCompileRequest(
        input_vmf_path=vmf,
        compiler_executable=fake_exe,
        game_path=game,
    )
    vbsp_res = VBSPCompileService().compile(vbsp_req, cancel_event=cancel)
    assert vbsp_res.success is False
    assert vbsp_res.cancelled is True
    assert any(d.code == "compile_cancelled" for d in vbsp_res.diagnostics)

    bsp = tmp_path / "test_map.bsp"
    bsp.write_bytes(b"VBSP" + b"\x00" * 1024)
    light_req = LightingCompileRequest(
        bsp_path=bsp,
        vvis_executable=fake_exe,
        vrad_executable=fake_exe,
        game_path=game,
    )
    light_res = LightingCompileService().compile(light_req, cancel_event=cancel)
    assert light_res.success is False
    assert light_res.cancelled is True

    pak_res = pack_custom_assets(PakRequest(bsp_path=bsp, game_path=game), cancel_event=cancel)
    assert pak_res.success is False
    assert pak_res.cancelled is True


def test_compile_worker_cancel_cleans_partial_bsp_and_emits_cancelled(tmp_path: Path) -> None:
    _app()
    game = tmp_path / "game"
    game.mkdir()
    (game / "gameinfo.txt").write_text('"GameInfo" {}', encoding="utf-8")
    vmf = tmp_path / "cancel_case_compile_starter.vmf"
    vmf.write_text('world { "classname" "worldspawn" }\n', encoding="utf-8")
    fake_exe = tmp_path / "vbsp.exe"
    fake_exe.write_bytes(b"stub")

    cancel = Event()
    req = VBSPCompileRequest(
        input_vmf_path=vmf,
        compiler_executable=fake_exe,
        game_path=game,
    )

    class CancellingService:
        def compile(self, request, *, cancel_event=None):
            request.output_bsp_path.write_bytes(b"partial-bsp")
            cancel_event.set()
            return CompileResult(
                success=False,
                stage=CompileStage.VBSP,
                return_code=-15,
                command=request.command,
                stdout="partial",
                stderr="",
                output_bsp_path=None,
                duration_seconds=0.1,
                diagnostics=(CompileDiagnostic("compile_cancelled", "Compile cancelled by user"),),
                cancelled=True,
            )

    worker = CompileWorker(req, service=CancellingService(), cancel_event=cancel)
    results = []
    worker.succeeded.connect(results.append)
    worker.run()

    assert len(results) == 1
    assert results[0].cancelled is True
    assert results[0].success is False
    assert not req.output_bsp_path.exists()


def test_recompile_same_starter_vmf_succeeds_with_real_vbsp_preflight(monkeypatch, tmp_path: Path) -> None:
    """Re-compiling the exact same map must clean stale *_compile_starter.bsp before VBSP preflight."""

    from tests.test_starter_ui import _prepared, _wait

    game = tmp_path / "game"
    game.mkdir()
    (game / "gameinfo.txt").write_text('"GameInfo" {}', encoding="utf-8")
    compiler = tmp_path / "vbsp.exe"
    compiler.write_bytes(b"native")
    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    settings.setValue(GAME_DIR_KEY, str(game))

    app, window, _export_path = _prepared(monkeypatch, tmp_path, settings=settings, export_name="emp_recompile.vmf")

    monkeypatch.setattr(
        "ui.main_window.QFileDialog.getOpenFileName",
        staticmethod(lambda *a, **k: (str(compiler), "Executables (*.exe)")),
    )
    monkeypatch.setattr(
        "ui.main_window.QFileDialog.getExistingDirectory",
        staticmethod(lambda *a, **k: str(game)),
    )
    monkeypatch.setattr("source.export_and_compile_service.find_lighting_executables", lambda *_a, **_k: (None, None))

    run_count = {"n": 0}

    def fake_run_cancellable(command, *, cwd, env, timeout_seconds, cancel_event, creationflags=0):
        from source.compiler.process_runner import ProcessOutcome

        run_count["n"] += 1
        vmf_arg = Path(command[-1])
        vmf_arg.with_suffix(".bsp").write_bytes(f"VBSP-run-{run_count['n']}".encode("ascii"))
        return ProcessOutcome(0, f"vbsp pass {run_count['n']}\n", "")

    monkeypatch.setattr("source.compiler.service.run_cancellable_process", fake_run_cancellable)

    try:
        window._compile_starter()
        _wait(app, window)
        first = window.session.artifacts.starter_compile_result
        assert first is not None and first.success is True
        assert first.output_bsp_path is not None and first.output_bsp_path.is_file()

        # Re-compile the exact same map without restarting Mapire.
        window._compile_starter()
        _wait(app, window)
        second = window.session.artifacts.starter_compile_result
        assert second is not None and second.success is True
        assert run_count["n"] == 2
        assert second.output_bsp_path.read_bytes() == b"VBSP-run-2"
    finally:
        window.hide()
        window.deleteLater()
        app.processEvents()


def test_compile_failure_surfaces_stage_diagnostics_and_log_tail_nonblocking(tmp_path: Path) -> None:
    from dataclasses import replace
    from ui.project_controller import ProjectController, new_project_state

    app = _app()
    win = MainWindow(
        ProjectController(new_project_state()),
        settings=QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat),
    )
    try:
        win.session.set_compile_state(
            replace(win.session.compile_state, target_kind="starter", artifact_target="starter")
        )
        failed = CompileResult(
            success=False,
            stage=CompileStage.PAKFILE,
            return_code=None,
            command=("vrad.exe",),
            stdout="Ready to Finish\nObject names Objects/Maxobjs\n",
            stderr="PermissionError: [WinError 32] file locked\n",
            output_bsp_path=None,
            duration_seconds=4.2,
            diagnostics=(CompileDiagnostic("pakfile_write_failed", "could not rewrite map.bsp"),),
        )
        win._export_presenter.on_compile_succeeded(failed)
        assert "pakfile" in win.statusBar().currentMessage().lower()
        assert "could not rewrite map.bsp" in win.statusBar().currentMessage()
        assert "pakfile_write_failed" in win.session.compile_state.last_error_details
        assert "WinError 32" in win.session.compile_state.last_error_details
        assert win._compile_error_dialog is not None
    finally:
        win._notifier.shutdown()
        win.hide()
        win.deleteLater()
        app.processEvents()
