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
from .launch_options_dialog import LaunchOptionsDialog
from .main_window_chrome import confirm_overwrite_dialog
from .minimap_dock import MINIMAP_VIEW_TERRAIN, MinimapPreviewWidget
from .notifications import DesktopNotifier
from .terrain_panel import TerrainWorkflowPanel
from .textures_panel import TexturesPanel
from .workspace_coordinator import WorkspaceCoordinator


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

        self._compile_thread: QThread | None = None
        self._compile_worker: CompileWorker | None = None
        self._compile_cancel_event: Event | None = None
        self._compile_error_dialog: QMessageBox | None = None
        self._compile_warning_dialog: QMessageBox | None = None

        self._cubemap_running: bool = False
        self._cubemap_thread: QThread | None = None
        self._cubemap_worker: CubemapBuildWorker | None = None
        self._cubemap_cancel_event: Event | None = None
        self.game_popen_fn: Callable[..., Any] | None = None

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

    def shutdown(self) -> None:
        """Cancel and join any running compile or DX9 cubemap worker threads cleanly."""

        self.cancel_compile()
        self.cancel_cubemap_build()
        if self._compile_error_dialog is not None:
            self._compile_error_dialog.close()
            self._compile_error_dialog = None
        if self._compile_warning_dialog is not None:
            self._compile_warning_dialog.close()
            self._compile_warning_dialog = None
        if self._compile_thread is not None and self._compile_thread.isRunning():
            self._compile_thread.wait()
        if self._cubemap_thread is not None and self._cubemap_thread.isRunning():
            self._cubemap_thread.wait()

    # ------------------------------------------------------------------ Synchronous Exports (Stage 6c)

    def export_minimap(self) -> None:
        ctrl = self._workspace.project_controller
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
        if not path_text:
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
            if view_mode == MINIMAP_VIEW_TERRAIN:
                res = self._workspace.export_minimap(path, include_overlays=include_markers)
            else:
                rendered = self._minimap_widget.render_export_image(
                    state.minimap_width_px, state.minimap_height_px
                )
                if rendered is None:
                    raise ValueError("Selected minimap mode could not be rendered.")
                rgb_img = rendered.convertToFormat(rendered.Format.Format_RGB888)
                w, h, bpl = rgb_img.width(), rgb_img.height(), rgb_img.bytesPerLine()
                raw = np.frombuffer(bytes(rgb_img.constBits()[: h * bpl]), dtype=np.uint8).reshape(h, bpl)
                rgb_arr = np.ascontiguousarray(raw[:, : w * 3].reshape(h, w, 3))
                res = self._workspace.export_minimap(path, rendered_rgb_override=rgb_arr)
        except (CoreError, OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self._window, "Minimap export failed", str(error))
            self._refresh_window()
            return
        self._window.statusBar().showMessage(res.status_message)
        self._refresh_window()

    def export_terrain_vmf(self) -> None:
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
        if not path_text:
            return
        path = Path(path_text)
        if not confirm_overwrite_dialog(self._window, path):
            return
        try:
            catalog, _thumb_cache = self._textures_panel.catalog_and_cache()
            res = self._workspace.export_terrain_vmf(path, catalog=catalog, overwrite=True)
        except (CoreError, OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self._window, "Terrain VMF export failed", str(error))
            self._refresh_window()
            return
        self._window.statusBar().showMessage(res.status_message)
        self._get_notifier().notify(
            "Mapire — VMF Export Complete",
            f"Exported {path.name}.",
            level="info",
            flash_taskbar=False,
        )
        self._refresh_window()

    def export_starter_vmf(self) -> None:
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
        if not path_text:
            return
        path = Path(path_text)
        if not confirm_overwrite_dialog(self._window, path):
            return
        has_skybox = ctrl.state.skybox is not None
        try:
            catalog, _thumb_cache = self._textures_panel.catalog_and_cache()
            if has_skybox:
                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                res = self._workspace.export_starter_vmf(path, catalog=catalog, overwrite=True)
            finally:
                if has_skybox:
                    QApplication.restoreOverrideCursor()
        except (CoreError, OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self._window, "Empires starter export failed", str(error))
            self._refresh_window()
            return
        self._window.statusBar().showMessage(res.status_message)
        self._get_notifier().notify(
            "Mapire — VMF Export Complete",
            f"Exported {path.name}.",
            level="info",
            flash_taskbar=False,
        )
        self._refresh_window()

    # ------------------------------------------------------------------ Compile Preflight & Worker Bridge

    def compile_vmf(self) -> None:
        if self._workspace.session.is_vmf_overlay_mode:
            self.compile_vmf_scene()
            return
        self._compile_procedural_target(starter=False)

    def compile_starter(self) -> None:
        self._compile_procedural_target(starter=True)

    def compile_vmf_scene(self) -> None:
        session = self._workspace.session
        if session.compile_state.running or self._workspace.scene_controller.vmf_backend is None:
            return
        resolved = self._resolve_starter_compile_paths()
        if resolved is None:
            return
        compiler_path, game_path = resolved
        prep = self._workspace.prepare_compile(
            starter=True,
            compiler_executable=compiler_path,
            game_dir=game_path,
        )
        self._refresh_window()
        if not prep.success or prep.job is None:
            msg = prep.error_message or "Compiler launch is unavailable."
            if prep.error_code == "compile_setup_failed":
                QMessageBox.critical(self._window, "VMF compile setup failed", msg)
            else:
                self._window.statusBar().showMessage(msg)
                QMessageBox.critical(self._window, "Compile setup failed", msg)
            return
        if self._settings is not None:
            self._settings.setValue(self._compiler_path_key, str(compiler_path))
        self._launch_compile_worker(prep.job, progress_label="Preparing VMF compile…")

    def _compile_procedural_target(self, *, starter: bool) -> None:
        session = self._workspace.session
        ctrl = self._workspace.project_controller
        if session.compile_state.running:
            return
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

        catalog, _thumb_cache = self._textures_panel.catalog_and_cache()
        wait_cursor = starter and ctrl.state.skybox is not None
        if wait_cursor:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            prep = self._workspace.prepare_compile(
                starter=starter,
                compiler_executable=compiler_path,
                game_dir=game_path,
                catalog=catalog,
            )
        finally:
            if wait_cursor:
                QApplication.restoreOverrideCursor()

        self._refresh_window()
        if not prep.success or prep.job is None:
            msg = prep.error_message or "Compiler launch is unavailable."
            if prep.error_code != "compile_setup_failed":
                self._window.statusBar().showMessage(msg)
            QMessageBox.critical(self._window, "Compile setup failed", msg)
            return
        if self._settings is not None:
            self._settings.setValue(self._compiler_path_key, str(compiler_path))
        self._launch_compile_worker(prep.job, progress_label="Preparing compile…")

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

    def _launch_compile_worker(self, job: Any, *, progress_label: str) -> None:
        if self._compile_error_dialog is not None:
            self._compile_error_dialog.close()
            self._compile_error_dialog = None
        cancel_event = Event()
        self._compile_cancel_event = cancel_event
        self._workspace.record_compile_started(job)
        self._refresh_window()
        self._window.statusBar().showMessage(job.status_message)

        is_starter = job.artifact_compile_target == "starter"
        worker = self._compile_worker_factory(
            job.vbsp_request,
            lighting_request=job.lighting_request,
            lighting_warning=job.lighting_warning,
            pak_request=job.pak_request,
            deploy_config=job.deploy_config,
            cancel_event=cancel_event,
            map_config_text=job.map_config_text,
            cubemap_fallback_fog_color=job.cubemap_fallback_fog_color,
        )
        thread = QThread(self._window)
        worker.moveToThread(thread)
        self._terrain_panel.set_compile_progress(
            starter=is_starter,
            active=True,
            percent=8,
            label=progress_label,
        )
        worker.progress.connect(self._on_worker_compile_progress, Qt.ConnectionType.QueuedConnection)
        worker.succeeded.connect(self.on_compile_succeeded, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self.on_compile_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self.on_compile_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._compile_worker = worker
        self._compile_thread = thread
        thread.start()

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
        deployed = self._compile_worker.deployed_bundle if self._compile_worker is not None else None
        deployed_cfg = self._compile_worker.deployed_map_cfg_path if self._compile_worker is not None else None
        fallback_added = self._compile_worker.fallback_cubemaps_added if self._compile_worker is not None else ()
        summary = self._workspace.record_compile_outcome(
            result,
            deployed_bundle=deployed,
            deployed_map_cfg_path=deployed_cfg,
            fallback_cubemaps_added=fallback_added,
        )
        if summary.cancelled:
            self._terrain_panel.set_compile_progress(
                starter=summary.starter, active=False, success=False, cancelled=True
            )
            self._artifacts_panel.set_state(summary.artifacts)
            self._window.statusBar().showMessage(summary.status_message)
            return
        if not summary.succeeded:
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
            self._get_notifier().notify(
                "Mapire — Map Ready for Empires",
                f"{deployed.bsp_path.name} + minimap installed to maps/ ({result.duration_seconds:.1f}s).",
                level="info",
            )
        else:
            bsp_name = result.output_bsp_path.name if result.output_bsp_path is not None else "map.bsp"
            self._get_notifier().notify(
                "Mapire — Map Compile Complete",
                f"{bsp_name} is ready ({result.duration_seconds:.1f}s).",
                level="info",
            )

    @Slot(object)
    def on_compile_failed(self, failure: CompileWorkerFailure) -> None:
        starter = self._workspace.session.compile_state.artifact_target == "starter"
        updated = self._workspace.record_compile_worker_failure(failure.message)
        self._terrain_panel.set_compile_progress(starter=starter, active=False, success=False)
        self._artifacts_panel.set_state(updated)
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
        thread = self._compile_thread
        self._compile_worker = None
        self._compile_thread = None
        if thread is not None:
            thread.deleteLater()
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
