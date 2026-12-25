"""Qt dialog, notification, and existing QThread worker presenter for exports, compile, launch, and cubemaps (Stage 6c).

Bridges Qt file dialogs, progress buttons, non-modal compile error/warning dialogs,
``DesktopNotifier``, and the existing ``CompileWorker`` / ``CubemapBuildWorker``
``QThread``s to :class:`ui.workspace_coordinator.WorkspaceCoordinator`.

Holds zero domain, document, or artifact side caches and imports zero ``source.*``
or ``tools.*`` modules directly.
"""

from __future__ import annotations

from pathlib import Path
from threading import Event
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QObject, QSettings, Qt, QThread, Slot
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMainWindow, QMessageBox

from core import CoreError

from .artifacts_panel import ArtifactsPanel
from .compile_worker import CompileWorker, CompileWorkerFailure
from .cubemap_worker import CubemapBuildWorker
from .export_io_worker import ExportIoWorker, ExportIoWorkerFailure, ExportIoWorkerOutcome
from .launch_options_dialog import LaunchOptionsDialog
from .main_window_chrome import confirm_overwrite_dialog
from .minimap_dock import MINIMAP_VIEW_TERRAIN, MinimapPreviewWidget
from .notifications import DesktopNotifier
from .terrain_panel import TerrainWorkflowPanel
from .textures_panel import TexturesPanel
from .workspace_coordinator import WorkspaceCoordinator
from .workspace_io_snapshots import (
    CompileJobStagingSnapshot,
    ExportJobSnapshot,
    WorkspaceAsyncIoGateway,
)


class ExportCompilePresenter(QObject):
    """Pure Qt dialog and worker bridge over ``WorkspaceCoordinator`` export/compile/launch operations."""

    def __init__(
        self,
        window: QMainWindow,
        workspace: WorkspaceCoordinator,
        *,
        settings: QSettings | None,
        game_dir_key: str,
        compiler_path_key: str,
        compile_profile_key: str,
        launch_options_key: str,
        actions: dict[str, QAction],
        terrain_workflow_panel: TerrainWorkflowPanel,
        artifacts_panel: ArtifactsPanel,
        textures_panel: TexturesPanel,
        minimap_widget: MinimapPreviewWidget,
        get_notifier: Callable[[], DesktopNotifier],
        is_closing: Callable[[], bool],
        refresh_window: Callable[[], None],
        compile_worker_factory: Callable[..., Any] | None = None,
        before_export_or_compile: Callable[[], None] | None = None,
        on_vmf_compile_leak_detected: Callable[[Path, str], None] | None = None,
    ) -> None:
        super().__init__(window)
        self._window = window
        self._workspace = workspace
        self._settings = settings
        self._game_dir_key = game_dir_key
        self._compiler_path_key = compiler_path_key
        self._compile_profile_key = compile_profile_key
        self._launch_options_key = launch_options_key
        self._actions = actions
        self._terrain_panel = terrain_workflow_panel
        self._artifacts_panel = artifacts_panel
        self._textures_panel = textures_panel
        self._minimap_widget = minimap_widget
        self._get_notifier = get_notifier
        self._is_closing = is_closing
        self._refresh_window = refresh_window
        self._compile_worker_factory = compile_worker_factory or CompileWorker
        self._before_export_or_compile = before_export_or_compile
        self._on_vmf_compile_leak_detected = on_vmf_compile_leak_detected

        self._export_job_id: int = 0
        self._export_thread: QThread | None = None
        self._export_worker: ExportIoWorker | None = None
        self._export_cancel_event: Event | None = None

        self._compile_thread: QThread | None = None
        self._compile_worker: CompileWorker | None = None
        self._compile_cancel_event: Event | None = None
        self._active_compile_snapshot: CompileJobStagingSnapshot | None = None
        self._compile_error_dialog: QMessageBox | None = None
        self._compile_warning_dialog: QMessageBox | None = None
        self._auto_launch_after_compile: bool = False

        self._cubemap_running: bool = False
        self._cubemap_thread: QThread | None = None
        self._cubemap_worker: CubemapBuildWorker | None = None
        self._cubemap_cancel_event: Event | None = None
        self.game_popen_fn: Callable[..., Any] | None = None

    @property
    def export_running(self) -> bool:
        return self._export_thread is not None

    @property
    def export_thread(self) -> QThread | None:
        return self._export_thread

    @property
    def export_worker(self) -> ExportIoWorker | None:
        return self._export_worker

    @property
    def compile_thread(self) -> QThread | None:
        return self._compile_thread

    @property
    def compile_worker(self) -> CompileWorker | None:
        return self._compile_worker

    @property
    def compile_error_dialog(self) -> QMessageBox | None:
        return self._compile_error_dialog

    @property
    def compile_warning_dialog(self) -> QMessageBox | None:
        return self._compile_warning_dialog

    @property
    def cubemap_running(self) -> bool:
        return self._cubemap_running

    def cancel_active_export(self) -> None:
        self._export_job_id += 1
        if self._export_cancel_event is not None:
            self._export_cancel_event.set()
        if self._export_worker is not None:
            self._export_worker.cancel()

    def wait_for_export(self) -> None:
        """Deterministically drain any active background export worker without sleeping."""
        while self._export_thread is not None:
            if isinstance(self._export_thread, QThread):
                self._export_thread.wait()
            QApplication.processEvents()

    def shutdown(self) -> None:
        """Cancel and join any running export, compile, or DX9 cubemap worker threads cleanly."""

        self.cancel_active_export()
        self.cancel_compile()
        self.cancel_cubemap_build()
        if self._compile_error_dialog is not None:
            self._compile_error_dialog.close()
            self._compile_error_dialog = None
        if self._compile_warning_dialog is not None:
            self._compile_warning_dialog.close()
            self._compile_warning_dialog = None
        if self._export_thread is not None and self._export_thread.isRunning():
            self._export_thread.quit()
            self._export_thread.wait()
        if self._compile_thread is not None and self._compile_thread.isRunning():
            self._compile_thread.wait()
        if self._cubemap_thread is not None and self._cubemap_thread.isRunning():
            self._cubemap_thread.wait()

    # ------------------------------------------------------------------ Asynchronous 3-Phase Exports (Stage 7a)

    def _start_export_worker(self, snapshot: ExportJobSnapshot, *, status_message: str) -> None:
        worker = ExportIoWorker(snapshot)
        thread = QThread(self._window)
        worker.moveToThread(thread)
        worker.succeeded.connect(self._on_export_succeeded, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._on_export_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._on_export_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._export_cancel_event = snapshot.cancel_event
        self._export_worker = worker
        self._export_thread = thread
        self._window.statusBar().showMessage(status_message)
        self._refresh_window()
        thread.start()

    def export_minimap(self) -> None:
        if self._is_closing() or self.export_running or self._workspace.session.compile_state.running:
            return
        if self._before_export_or_compile is not None:
            self._before_export_or_compile()
        is_vmf = (
            self._workspace.session.is_vmf_overlay_mode
            and self._workspace.scene_controller.vmf_backend is not None
        )
        ctrl = self._workspace.project_controller
        if not is_vmf:
            if ctrl.terrain_generation_pending:
                self._window.statusBar().showMessage("Terrain settings changed — generate again before exporting.")
                self._refresh_window()
                return
            if ctrl.terrain_result is None:
                self._window.statusBar().showMessage("No terrain generated.")
                return
        path_text, selected_filter = QFileDialog.getSaveFileName(
            self._window,
            "Export Minimap",
            "",
            "PNG image (*.png);;TGA image (*.tga);;All files (*)",
        )
        if not path_text or self._is_closing() or self.export_running:
            return
        path = Path(path_text)
        if path.suffix.lower() not in (".png", ".tga"):
            path = path.with_suffix(".tga" if "*.tga" in selected_filter else ".png")
        if not confirm_overwrite_dialog(self._window, path):
            return
        try:
            state = ctrl.state
            view_mode = self._minimap_widget.view_mode
            include_markers = self._minimap_widget.show_layout_overlay
            rgb_arr: np.ndarray | None = None
            if is_vmf or view_mode != MINIMAP_VIEW_TERRAIN:
                out_w = 1024 if is_vmf else state.minimap_width_px
                out_h = 1024 if is_vmf else state.minimap_height_px
                rendered = self._minimap_widget.render_export_image(out_w, out_h)
                if rendered is None:
                    raise ValueError("Selected minimap mode could not be rendered.")
                rgb_img = rendered.convertToFormat(rendered.Format.Format_RGB888)
                w, h, bpl = rgb_img.width(), rgb_img.height(), rgb_img.bytesPerLine()
                raw = np.frombuffer(bytes(rgb_img.constBits()[: h * bpl]), dtype=np.uint8).reshape(h, bpl)
                rgb_arr = np.ascontiguousarray(raw[:, : w * 3].reshape(h, w, 3))
            self._export_job_id += 1
            snapshot = WorkspaceAsyncIoGateway.capture_minimap_export(
                self._workspace,
                path,
                job_id=self._export_job_id,
                include_overlays=include_markers,
                rendered_rgb_override=rgb_arr,
                cancel_event=Event(),
            )
        except (CoreError, OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self._window, "Minimap export failed", str(error))
            self._refresh_window()
            return
        self._start_export_worker(snapshot, status_message=f"Exporting minimap to {path.name}…")

    def export_terrain_vmf(self) -> None:
        if self._is_closing() or self.export_running or self._workspace.session.compile_state.running:
            return
        if self._before_export_or_compile is not None:
            self._before_export_or_compile()
        ctrl = self._workspace.project_controller
        if ctrl.terrain_generation_pending:
            self._window.statusBar().showMessage("Terrain settings changed — generate again before exporting.")
            self._refresh_window()
            return
        if ctrl.terrain_result is None:
            self._window.statusBar().showMessage("No terrain generated.")
            return
        path_text, _ = QFileDialog.getSaveFileName(
            self._window, "Export Terrain VMF", "", "VMF map (*.vmf);;All files (*)"
        )
        if not path_text or self._is_closing() or self.export_running:
            return
        path = Path(path_text)
        if not confirm_overwrite_dialog(self._window, path):
            return
        try:
            self._export_job_id += 1
            snapshot = WorkspaceAsyncIoGateway.capture_terrain_vmf_export(
                self._workspace,
                path,
                job_id=self._export_job_id,
                catalog=self._textures_panel.loaded_catalog(),
                overwrite=True,
                cancel_event=Event(),
            )
        except (CoreError, OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self._window, "Terrain VMF export failed", str(error))
            self._refresh_window()
            return
        self._start_export_worker(snapshot, status_message=f"Exporting terrain VMF to {path.name}…")

    def export_starter_vmf(self) -> None:
        if self._is_closing() or self.export_running or self._workspace.session.compile_state.running:
            return
        if self._before_export_or_compile is not None:
            self._before_export_or_compile()
        ctrl = self._workspace.project_controller
        if ctrl.terrain_generation_pending:
            self._window.statusBar().showMessage("Terrain settings changed — generate again before exporting.")
            self._refresh_window()
            return
        if ctrl.terrain_result is None:
            self._window.statusBar().showMessage("No terrain generated.")
            return
        default_path = self._workspace.starter_export_default_path(
            auto_detect_game_dir=self._settings is not None
        )
        path_text, _ = QFileDialog.getSaveFileName(
            self._window,
            "Export Empires Starter Candidate VMF",
            str(default_path),
            "VMF map (*.vmf);;All files (*)",
        )
        if not path_text or self._is_closing() or self.export_running:
            return
        path = Path(path_text)
        if not confirm_overwrite_dialog(self._window, path):
            return
        try:
            self._export_job_id += 1
            snapshot = WorkspaceAsyncIoGateway.capture_starter_vmf_export(
                self._workspace,
                path,
                job_id=self._export_job_id,
                catalog=self._textures_panel.loaded_catalog(),
                overwrite=True,
                cancel_event=Event(),
            )
        except (CoreError, OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self._window, "Empires starter export failed", str(error))
            self._refresh_window()
            return
        self._start_export_worker(snapshot, status_message=f"Exporting Empires starter VMF to {path.name}…")

    @Slot(object)
    def _on_export_succeeded(self, outcome: ExportIoWorkerOutcome) -> None:
        if self._is_closing() or outcome.snapshot.job_id != self._export_job_id:
            return
        res: Any = outcome.result
        if not WorkspaceAsyncIoGateway.commit_export(self._workspace, outcome.snapshot, res):
            return
        self._window.statusBar().showMessage(res.status_message)
        if outcome.snapshot.kind in ("terrain_vmf", "starter_vmf"):
            self._get_notifier().notify(
                "Mapire — VMF Export Complete",
                f"Exported {outcome.snapshot.output_path.name}.",
                level="info",
                flash_taskbar=False,
            )
        self._refresh_window()

    @Slot(object)
    def _on_export_failed(self, failure: ExportIoWorkerFailure) -> None:
        if self._is_closing() or failure.snapshot.job_id != self._export_job_id:
            return
        titles = {
            "minimap": "Minimap export failed",
            "terrain_vmf": "Terrain VMF export failed",
            "starter_vmf": "Empires starter export failed",
        }
        title = titles.get(failure.snapshot.kind, "Export failed")
        self._window.statusBar().showMessage(f"{title}: {failure.message}")
        QMessageBox.critical(self._window, title, failure.message)

    @Slot()
    def _on_export_finished(self) -> None:
        thread = self._export_thread
        self._export_worker = None
        self._export_thread = None
        self._export_cancel_event = None
        if thread is not None and isinstance(thread, QThread):
            thread.deleteLater()
        if not self._is_closing():
            self._refresh_window()

    # ------------------------------------------------------------------ Compile Preflight & Worker Bridge

    def compile_vmf(self) -> None:
        if self._workspace.session.is_vmf_overlay_mode:
            self.compile_vmf_scene()
            return
        self._compile_procedural_target(starter=False)

    def compile_starter(self) -> None:
        self._compile_procedural_target(starter=True)

    def compile_and_play(self) -> None:
        """1-Click Compile & Play: launch immediately if up-to-date, otherwise compile and launch."""
        session = self._workspace.session
        if session.compile_state.running:
            self.cancel_compile()
            return
        if self.export_running:
            return
        plan = self._workspace.current_empires_launch_plan()
        ctrl = self._workspace.project_controller
        compiled_in_session = bool(
            session.artifacts.starter_compile_result is not None
            and session.artifacts.starter_compile_result.success
            and session.artifacts.deployed_bsp_path is not None
        )
        already_ready = (
            plan is not None
            and plan.available
            and not ctrl.terrain_generation_pending
            and compiled_in_session
        )
        if already_ready and not session.is_dirty:
            self.launch_map_in_empires()
            return
        self._auto_launch_after_compile = True
        if session.is_vmf_overlay_mode:
            self.compile_vmf_scene()
        else:
            self._compile_procedural_target(starter=True)
        if not session.compile_state.running:
            self._auto_launch_after_compile = False

    def compile_vmf_scene(self) -> None:
        session = self._workspace.session
        if session.compile_state.running or self.export_running or self._workspace.scene_controller.vmf_backend is None:
            return
        if self._before_export_or_compile is not None:
            self._before_export_or_compile()
        resolved = self._resolve_starter_compile_paths()
        if resolved is None:
            return
        compiler_path, game_path = resolved
        vmf_minimap_rgb: np.ndarray | None = None
        if hasattr(self._minimap_widget, "render_clean_overview_rgb"):
            try:
                vmf_minimap_rgb = self._minimap_widget.render_clean_overview_rgb(1024)
            except (CoreError, OSError, ValueError, RuntimeError):
                vmf_minimap_rgb = None
        preflight = WorkspaceAsyncIoGateway.preflight_and_capture_compile(
            self._workspace,
            starter=True,
            compiler_executable=compiler_path,
            game_dir=game_path,
            vmf_minimap_rgb=vmf_minimap_rgb,
            cancel_event=Event(),
        )
        self._refresh_window()
        if not preflight.ok or preflight.snapshot is None:
            msg = preflight.error_message or "Compiler launch is unavailable."
            if preflight.error_code == "compile_setup_failed":
                QMessageBox.critical(self._window, "VMF compile setup failed", msg)
            else:
                self._window.statusBar().showMessage(msg)
                QMessageBox.critical(self._window, "Compile setup failed", msg)
            return
        if self._settings is not None:
            self._settings.setValue(self._compiler_path_key, str(compiler_path))
        self._launch_staged_compile_worker(preflight.snapshot, progress_label="Staging VMF compile…")

    def _compile_procedural_target(self, *, starter: bool) -> None:
        session = self._workspace.session
        ctrl = self._workspace.project_controller
        if session.compile_state.running or self.export_running:
            return
        if self._before_export_or_compile is not None:
            self._before_export_or_compile()
        err = self._workspace.flush_pending_map_config()
        if err is not None:
            self._window.statusBar().showMessage(err)
        if ctrl.terrain_generation_pending:
            self._window.statusBar().showMessage("Terrain settings changed — generate again before compiling.")
            self._refresh_window()
            return
        if ctrl.terrain_result is None:
            self._window.statusBar().showMessage("Generate terrain before compiling.")
            return
        if not starter:
            art = session.artifacts
            if art.terrain_vmf_path is None or not art.terrain_vmf_path.is_file() or session.terrain_vmf_document is None:
                self._window.statusBar().showMessage("Export a terrain VMF before compiling.")
                return
            resolved = self._prompt_terrain_compile_paths()
        else:
            resolved = self._resolve_starter_compile_paths()
        if resolved is None:
            return
        compiler_path, game_path = resolved

        preflight = WorkspaceAsyncIoGateway.preflight_and_capture_compile(
            self._workspace,
            starter=starter,
            compiler_executable=compiler_path,
            game_dir=game_path,
            catalog=self._textures_panel.loaded_catalog(),
            cancel_event=Event(),
        )
        self._refresh_window()
        if not preflight.ok or preflight.snapshot is None:
            msg = preflight.error_message or "Compiler launch is unavailable."
            if preflight.error_code != "compile_setup_failed":
                self._window.statusBar().showMessage(msg)
            QMessageBox.critical(self._window, "Compile setup failed", msg)
            return
        if self._settings is not None:
            self._settings.setValue(self._compiler_path_key, str(compiler_path))
        self._launch_staged_compile_worker(preflight.snapshot, progress_label="Staging compile…")

    def _prompt_terrain_compile_paths(self) -> tuple[Path, Path] | None:
        session = self._workspace.session
        compiler_start = (
            self._settings.value(self._compiler_path_key, "", type=str)
            if self._settings is not None
            else ""
        )
        if compiler_start and not Path(compiler_start).is_file():
            compiler_start = ""
        if not compiler_start:
            auto_vbsp = self._workspace.find_vbsp_executable(session.game_dir)
            if auto_vbsp is not None:
                compiler_start = str(auto_vbsp)
        compiler_text, _ = QFileDialog.getOpenFileName(
            self._window,
            "Choose VBSP executable",
            compiler_start,
            "Executables (*.exe);;All files (*)",
        )
        if not compiler_text:
            return None
        game_start = str(session.game_dir) if self._workspace.validate_game_dir(session.game_dir) else ""
        game_text = QFileDialog.getExistingDirectory(
            self._window, "Choose game directory containing gameinfo.txt", game_start
        )
        if not game_text:
            return None
        return Path(compiler_text), Path(game_text)

    def _resolve_starter_compile_paths(self) -> tuple[Path, Path] | None:
        session = self._workspace.session
        game_path: Path | None = None
        if self._workspace.validate_game_dir(session.game_dir):
            game_path = session.game_dir
        elif self._settings is not None:
            detected = self._workspace.detect_game_dir()
            if detected is not None:
                self._workspace.set_game_dir(detected)
                self._settings.setValue(self._game_dir_key, str(detected))
                game_path = detected

        if game_path is None:
            game_text = QFileDialog.getExistingDirectory(
                self._window, "Choose game directory containing gameinfo.txt", ""
            )
            if not game_text:
                return None
            game_path = Path(game_text)
            if self._workspace.validate_game_dir(game_path):
                self._workspace.set_game_dir(game_path)
                if self._settings is not None:
                    self._settings.setValue(self._game_dir_key, str(game_path))

        compiler_path = self._workspace.find_vbsp_executable(game_path)
        if compiler_path is None and self._settings is not None:
            saved_compiler = self._settings.value(self._compiler_path_key, "", type=str)
            if saved_compiler and Path(saved_compiler).is_file():
                compiler_path = Path(saved_compiler)

        if compiler_path is None:
            bin_dir = game_path.parent / "bin"
            compiler_start = str(bin_dir) if bin_dir.is_dir() else ""
            compiler_text, _ = QFileDialog.getOpenFileName(
                self._window,
                "Choose VBSP executable for starter candidate",
                compiler_start,
                "Executables (*.exe);;All files (*)",
            )
            if not compiler_text:
                return None
            compiler_path = Path(compiler_text)
        return compiler_path, game_path

    def _launch_staged_compile_worker(
        self,
        snapshot: CompileJobStagingSnapshot,
        *,
        progress_label: str,
    ) -> None:
        if self._compile_error_dialog is not None:
            self._compile_error_dialog.close()
            self._compile_error_dialog = None
        self._active_compile_snapshot = snapshot
        self._compile_cancel_event = snapshot.cancel_event
        self._refresh_window()
        self._window.statusBar().showMessage(f"Staging {snapshot.source_label} for compile…")

        is_starter = snapshot.artifact_target == "starter"
        worker = self._compile_worker_factory(
            None,
            cancel_event=snapshot.cancel_event,
            prep_callable=snapshot.prepare,
        )
        if not isinstance(worker, QObject):
            self._workspace.record_compile_finished()
            self._active_compile_snapshot = None
            self._compile_cancel_event = None
            self._refresh_window()
            return
        thread = QThread(self._window)
        worker.moveToThread(thread)
        self._terrain_panel.set_compile_progress(
            starter=is_starter,
            active=True,
            percent=6,
            label=progress_label,
        )
        worker.job_prepared.connect(self._on_compile_job_prepared, Qt.ConnectionType.QueuedConnection)
        worker.progress.connect(self._on_worker_compile_progress, Qt.ConnectionType.QueuedConnection)
        worker.succeeded.connect(self.on_compile_succeeded, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self.on_compile_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self.on_compile_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._compile_worker = worker  # type: ignore[assignment]
        self._compile_thread = thread
        thread.start()

    @Slot(object)
    def _on_compile_job_prepared(self, job: Any) -> None:
        if self._is_closing() or self._active_compile_snapshot is None:
            return
        if WorkspaceAsyncIoGateway.commit_prepared_compile_job(
            self._workspace, self._active_compile_snapshot, job
        ):
            self._window.statusBar().showMessage(job.status_message)
            self._refresh_window()

    @Slot(int, str)
    def _on_worker_compile_progress(self, percent: int, label: str) -> None:
        starter = self._workspace.session.compile_state.artifact_target == "starter"
        self.on_compile_progress(starter, percent, label)

    def on_compile_progress(self, starter: bool, percent: int, label: str) -> None:
        if self._is_closing() or not self._workspace.session.compile_state.running:
            return
        self._terrain_panel.set_compile_progress(
            starter=starter,
            active=True,
            percent=percent,
            label=label,
        )

    def cancel_compile(self) -> None:
        session = self._workspace.session
        if not session.compile_state.running:
            return
        if self._compile_cancel_event is not None:
            self._compile_cancel_event.set()
        if self._compile_worker is not None:
            self._compile_worker.cancel()
        self._terrain_panel.cancel_compile_button.setEnabled(False)
        self._actions["cancel_compile"].setEnabled(False)
        starter = session.compile_state.artifact_target == "starter"
        btn = self._terrain_panel.compile_starter_button if starter else self._terrain_panel.compile_button
        if btn.is_progress_active:
            btn.set_progress(max(btn.progress_percent, 10), "Cancelling compile…", creep_to=btn.progress_percent)
        self._window.statusBar().showMessage("Cancelling compile…")

    @Slot(object)
    def on_compile_succeeded(self, result: Any) -> None:
        if self._is_closing():
            return
        deployed = self._compile_worker.deployed_bundle if self._compile_worker is not None else None
        deployed_cfg = self._compile_worker.deployed_map_cfg_path if self._compile_worker is not None else None
        fallback_added = self._compile_worker.fallback_cubemaps_added if self._compile_worker is not None else ()
        if self._active_compile_snapshot is not None:
            maybe_summary = WorkspaceAsyncIoGateway.commit_compile_outcome(
                self._workspace,
                self._active_compile_snapshot,
                result,
                deployed_bundle=deployed,
                deployed_map_cfg_path=deployed_cfg,
                fallback_cubemaps_added=fallback_added,
            )
            if maybe_summary is None:
                return
            summary = maybe_summary
        else:
            summary = self._workspace.record_compile_outcome(
                result,
                deployed_bundle=deployed,
                deployed_map_cfg_path=deployed_cfg,
                fallback_cubemaps_added=fallback_added,
            )
        if summary.cancelled:
            self._auto_launch_after_compile = False
            self._terrain_panel.set_compile_progress(
                starter=summary.starter, active=False, success=False, cancelled=True
            )
            self._artifacts_panel.set_state(summary.artifacts)
            self._window.statusBar().showMessage(summary.status_message)
            return
        leak_lin = getattr(result, "leak_pointfile_path", None)
        if (
            leak_lin is not None
            and self._on_vmf_compile_leak_detected is not None
            and self._workspace.session.is_vmf_overlay_mode
        ):
            combined_log = f"{getattr(result, 'stdout', '')}\n{getattr(result, 'stderr', '')}"
            self._on_vmf_compile_leak_detected(Path(leak_lin), combined_log)
        if not summary.succeeded:
            self._auto_launch_after_compile = False
            self._terrain_panel.set_compile_progress(starter=summary.starter, active=False, success=False)
            self._artifacts_panel.set_state(summary.artifacts)
            headline = summary.error_headline or summary.status_message
            self._window.statusBar().showMessage(headline)
            self._get_notifier().notify("Mapire — Map Compile Failed", headline, level="error")
            self._show_compile_failure_dialog(headline, summary.error_details or "")
            return

        self._terrain_panel.set_compile_progress(starter=summary.starter, active=False, success=True)
        self._artifacts_panel.set_state(summary.artifacts)
        self._window.statusBar().showMessage(summary.status_message)
        if summary.deploy_warning_message is not None:
            self._get_notifier().notify(
                "Mapire — Deploy to Empires Failed",
                summary.deploy_warning_message,
                level="warning",
            )
            if self._compile_warning_dialog is not None:
                self._compile_warning_dialog.close()
            wdlg = QMessageBox(
                QMessageBox.Icon.Warning,
                "Deploy to Empires failed",
                summary.deploy_warning_message,
                QMessageBox.StandardButton.Ok,
                self._window,
            )
            wdlg.setWindowModality(Qt.WindowModality.NonModal)
            self._compile_warning_dialog = wdlg
            if self._window.isVisible():
                wdlg.show()
        elif summary.starter and deployed is not None:
            has_minimap = bool(
                getattr(deployed, "has_minimap", deployed.vtf_path is not None and deployed.txt_path is not None)
            )
            minimap_tag = " + minimap" if has_minimap else ""
            self._get_notifier().notify(
                "Mapire — Map Ready for Empires",
                f"{deployed.bsp_path.name}{minimap_tag} installed to maps/ ({result.duration_seconds:.1f}s).",
                level="info",
            )
        else:
            bsp_name = result.output_bsp_path.name if result.output_bsp_path is not None else "map.bsp"
            self._get_notifier().notify(
                "Mapire — Map Compile Complete",
                f"{bsp_name} is ready ({result.duration_seconds:.1f}s).",
                level="info",
            )

        auto_launch = self._auto_launch_after_compile
        self._auto_launch_after_compile = False
        if auto_launch and summary.deploy_warning_message is None:
            self.launch_map_in_empires()

    @Slot(object)
    def on_compile_failed(self, failure: CompileWorkerFailure) -> None:
        self._auto_launch_after_compile = False
        if self._is_closing():
            return
        snap = self._active_compile_snapshot
        if snap is not None and not WorkspaceAsyncIoGateway.is_compile_snapshot_valid(self._workspace, snap):
            return
        starter = self._workspace.session.compile_state.artifact_target == "starter"
        updated = self._workspace.record_compile_worker_failure(failure.message)
        self._terrain_panel.set_compile_progress(starter=starter, active=False, success=False)
        self._artifacts_panel.set_state(updated)
        if failure.error_code is not None:
            is_vmf_setup = (
                snap is not None and snap.target_kind == "vmf_scene" and failure.error_code == "compile_setup_failed"
            )
            title = "VMF compile setup failed" if is_vmf_setup else "Compile setup failed"
            if failure.error_code != "compile_setup_failed":
                self._window.statusBar().showMessage(failure.message)
            QMessageBox.critical(self._window, title, failure.message)
            return
        self._get_notifier().notify("Mapire — Map Compile Failed", failure.message, level="error")
        QMessageBox.critical(self._window, "Map compile failed", failure.message)
        self._window.statusBar().showMessage(failure.message)

    @Slot()
    def on_compile_finished(self) -> None:
        starter = self._workspace.session.compile_state.artifact_target == "starter"
        btn = self._terrain_panel.compile_starter_button if starter else self._terrain_panel.compile_button
        if btn.is_progress_active:
            btn.reset_progress()
        self._terrain_panel.cancel_compile_button.setVisible(False)
        self._workspace.record_compile_finished()
        self._compile_cancel_event = None
        self._active_compile_snapshot = None
        thread = self._compile_thread
        self._compile_worker = None
        self._compile_thread = None
        if thread is not None:
            thread.deleteLater()
        if not self._is_closing():
            self._refresh_window()

    def _show_compile_failure_dialog(self, headline: str, details_text: str) -> None:
        if self._compile_error_dialog is not None:
            self._compile_error_dialog.close()
        dialog = QMessageBox(
            QMessageBox.Icon.Critical,
            "Map compile failed",
            headline,
            QMessageBox.StandardButton.Ok,
            self._window,
        )
        dialog.setWindowModality(Qt.WindowModality.NonModal)
        dialog.setDetailedText(details_text)
        self._compile_error_dialog = dialog
        if self._window.isVisible():
            dialog.show()

    # ------------------------------------------------------------------ Profile, Launch & DX9 Cubemap Worker

    def on_compile_profile_changed(self, value: str) -> None:
        spec = self._workspace.set_compile_profile(value)
        if self._settings is not None:
            self._settings.setValue(self._compile_profile_key, self._workspace.session.compile_profile.value)
        self._window.statusBar().showMessage(f"Compile profile set to {spec.short_label}.")

    def open_launch_options_dialog(self) -> None:
        session = self._workspace.session
        plan = self._workspace.current_empires_launch_plan()
        map_name = (
            plan.map_name
            if plan is not None
            else self._workspace.sanitize_map_name(self._workspace.project_controller.state.map_name or "emp_map")
        )
        dialog = LaunchOptionsDialog(
            session.launch_options,
            map_name=map_name,
            game_dir=session.game_dir,
            host_platform=session.host_platform,
            parent=self._window,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            opts = self._workspace.set_launch_options(dialog.options())
            if self._settings is not None:
                self._settings.setValue(
                    self._launch_options_key,
                    self._workspace.serialize_launch_options(opts),
                )
            self._window.statusBar().showMessage("Updated Empires launch options.")
            self._refresh_window()

    def launch_map_in_empires(self) -> None:
        plan = self._workspace.current_empires_launch_plan()
        if plan is None:
            message = "Compile and deploy the map into the Empires folder first."
            self._window.statusBar().showMessage(message)
            if self._window.isVisible():
                QMessageBox.information(self._window, "Launch Map in Empires", message)
            return
        if not plan.available:
            message = plan.diagnostic_message or "Empires launch plan is unavailable."
            self._window.statusBar().showMessage(message)
            if self._window.isVisible():
                QMessageBox.warning(self._window, "Launch Map in Empires", message)
            return
        outcome = self._workspace.launch_map_in_empires(popen_fn=self.game_popen_fn)
        if not outcome.launched:
            message = outcome.error_message or "Could not start Empires."
            self._window.statusBar().showMessage(message)
            if self._window.isVisible():
                QMessageBox.critical(self._window, "Launch Map in Empires", message)
            return
        self._window.statusBar().showMessage(
            f"Launched Empires with +map {plan.map_name} ({plan.display_text})."
        )

    def build_cubemaps_via_empires(self) -> None:
        if self._cubemap_running or self._workspace.session.compile_state.running:
            return
        plan = self._workspace.current_cubemap_build_plan()
        if plan is None:
            message = "Compile and deploy the map into the Empires folder before baking cubemaps."
            self._window.statusBar().showMessage(message)
            if self._window.isVisible():
                QMessageBox.information(self._window, "Build Cubemaps (DX9)", message)
            return
        if not plan.available:
            message = plan.diagnostic_message or "Empires DX9 cubemap builder is unavailable on this system."
            self._window.statusBar().showMessage(message)
            if self._window.isVisible():
                QMessageBox.warning(self._window, "Build Cubemaps (DX9)", message)
            return
        cancel_event = Event()
        self._cubemap_cancel_event = cancel_event
        self._cubemap_running = True
        worker = CubemapBuildWorker(plan, cancel_event=cancel_event)
        thread = QThread(self._window)
        worker.moveToThread(thread)
        worker.completed.connect(self.on_cubemap_build_completed, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self.on_cubemap_build_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self.on_cubemap_build_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._cubemap_worker = worker
        self._cubemap_thread = thread
        self._workspace.record_cubemap_build_started(plan.map_name)
        self._window.statusBar().showMessage(f"Building DX9 cubemaps for {plan.map_name} via Empires…")
        self._refresh_window()
        thread.start()

    @Slot(object)
    def on_cubemap_build_completed(self, result: Any) -> None:
        msg = self._workspace.record_cubemap_build_completed(result)
        self._window.statusBar().showMessage(msg)
        if result.success:
            self._get_notifier().notify("Mapire — Cubemaps Baked", msg, level="info", flash_taskbar=False)
        elif self._window.isVisible() and not result.cancelled:
            QMessageBox.warning(self._window, "Build Cubemaps (DX9)", msg)

    @Slot(str)
    def on_cubemap_build_failed(self, message: str) -> None:
        self._workspace.record_cubemap_build_failed(message)
        self._window.statusBar().showMessage(message)
        if self._window.isVisible():
            QMessageBox.critical(self._window, "Build Cubemaps (DX9)", message)

    @Slot()
    def on_cubemap_build_finished(self) -> None:
        self._cubemap_running = False
        self._cubemap_cancel_event = None
        thread = self._cubemap_thread
        self._cubemap_worker = None
        self._cubemap_thread = None
        if thread is not None:
            thread.deleteLater()
        self._refresh_window()

    def cancel_cubemap_build(self) -> None:
        if self._cubemap_cancel_event is not None:
            self._cubemap_cancel_event.set()
        if self._cubemap_worker is not None:
            self._cubemap_worker.cancel()


__all__ = ["ExportCompilePresenter"]
