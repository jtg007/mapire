"""Qt presenter helper for VMF 2 Atmosphere, Pre-Compile Audit, and 3D Leak Viewer.

Keeps ``ui/vmf_overlay_presenter.py`` well below its 1,000-line ratchet while routing
all disk I/O (pre-compile audit, ``.lin`` pointfile parsing, live skybox cubemap reload)
strictly through cancellable background :class:`ui.vmf_io_worker.VmfSceneIoWorker` jobs
with zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Any, Callable

from PySide6.QtCore import QObject, Qt, QThread, Slot
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMessageBox

from core.scene import PropOptimizationPlan, VmfAuditReport, VmfLeakPointfile, VmfWorldOverrides

from .vmf_audit_dialog import VmfAuditDialog
from .vmf_io_worker import VmfIoWorkerFailure, VmfIoWorkerOutcome, VmfSceneIoWorker
from .workspace_coordinator import WorkspaceCoordinator
from .workspace_io_snapshots import (
    VmfLeakLoadSnapshot,
    VmfSceneAuditSnapshot,
    VmfSkyboxReloadSnapshot,
    WorkspaceAsyncIoGateway,
)

if TYPE_CHECKING:
    from .viewport_3d import TerrainViewport3D
    from .vmf_inspector_panel import VmfInspectorPanel


class VmfToolsPresenter(QObject):
    """Stateless Qt coordinator for VMF 2 live atmosphere, pre-compile audit, and ``.lin`` leaks."""

    def __init__(
        self,
        window: QMainWindow,
        workspace: WorkspaceCoordinator,
        *,
        inspector: VmfInspectorPanel,
        get_viewport_3d: Callable[[], TerrainViewport3D | None],
        sync_views: Callable[[bool], None],
        focus_object: Callable[[str], None],
        focus_position: Callable[[float, float, float], None],
        is_closing: Callable[[], bool] = lambda: False,
    ) -> None:
        super().__init__(window)
        self._window = window
        self._workspace = workspace
        self._inspector = inspector
        self._get_viewport_3d = get_viewport_3d
        self._sync_views = sync_views
        self._focus_object = focus_object
        self._focus_position = focus_position
        self._is_closing = is_closing

        self._audit_dialog: VmfAuditDialog | None = None
        self._bg_job_id: int = 0
        self._bg_thread: QThread | None = None
        self._bg_worker: VmfSceneIoWorker | None = None
        self._bg_cancel_event: Event | None = None

    @property
    def audit_dialog(self) -> VmfAuditDialog | None:
        return self._audit_dialog

    @property
    def bg_running(self) -> bool:
        return self._bg_thread is not None

    def cancel_active_bg(self) -> None:
        self._bg_job_id += 1
        if self._bg_cancel_event is not None:
            self._bg_cancel_event.set()
        if self._bg_worker is not None:
            self._bg_worker.cancel()

    def wait_for_bg(self) -> None:
        while self._bg_thread is not None:
            if isinstance(self._bg_thread, QThread):
                self._bg_thread.wait()
            QApplication.processEvents()

    def shutdown(self) -> None:
        self.cancel_active_bg()
        if self._audit_dialog is not None:
            self._audit_dialog.close()
            self._audit_dialog = None
        if self._bg_thread is not None and isinstance(self._bg_thread, QThread) and self._bg_thread.isRunning():
            self._bg_thread.quit()
            self._bg_thread.wait()

    def connect_signals(self) -> None:
        p = self._inspector
        p.world_overrides_applied.connect(self.on_world_overrides_applied)
        p.fix_farz_requested.connect(self.on_fix_farz)
        p.sync_sky_camera_fog_requested.connect(self.on_sync_sky_camera_fog)
        p.reset_atmosphere_requested.connect(self.on_reset_atmosphere)
        p.audit_vmf_requested.connect(self.open_audit_dialog)
        p.load_leak_pointfile_requested.connect(self.load_leak_pointfile_dialog)
        p.jump_leak_entity_requested.connect(self.jump_to_leak_entity)
        p.jump_leak_void_requested.connect(self.jump_to_leak_void)
        p.clear_leak_requested.connect(self.clear_leak_pointfile)

    # ------------------------------------------------------------------ Background Worker Runner

    def _start_bg_worker(
        self,
        snapshot: VmfSceneAuditSnapshot | VmfLeakLoadSnapshot | VmfSkyboxReloadSnapshot,
        *,
        status_message: str,
    ) -> None:
        if self._bg_thread is not None:
            self.cancel_active_bg()
            if self._bg_thread is not None and self._bg_thread.isRunning():
                self._bg_thread.quit()
                self._bg_thread.wait()
            self._bg_thread = None
            self._bg_worker = None
            self._bg_cancel_event = None

        worker = VmfSceneIoWorker(snapshot)
        thread = QThread(self._window)
        worker.moveToThread(thread)
        worker.succeeded.connect(self._on_bg_succeeded, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._on_bg_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._on_bg_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._bg_cancel_event = snapshot.cancel_event
        self._bg_worker = worker
        self._bg_thread = thread
        self._window.statusBar().showMessage(status_message)
        thread.start()

    @Slot(object)
    def _on_bg_succeeded(self, outcome: VmfIoWorkerOutcome) -> None:
        if self._is_closing() or outcome.snapshot.job_id != self._bg_job_id:
            return
        be = self._workspace.scene_controller.vmf_backend
        if be is None or id(be) != outcome.snapshot.expected_backend_id:
            return

        if isinstance(outcome.snapshot, VmfSceneAuditSnapshot):
            report: VmfAuditReport = outcome.result  # type: ignore[assignment]
            if self._audit_dialog is not None:
                self._audit_dialog.set_report(report)
            self._window.statusBar().showMessage(report.format_summary())
            return

        if isinstance(outcome.snapshot, VmfLeakLoadSnapshot):
            pf: VmfLeakPointfile = outcome.result  # type: ignore[assignment]
            self._workspace.vmf_editing.set_leak_pointfile(pf)
            self._push_leak_to_views(pf)
            ent_tag = pf.entity_classname or "unknown entity"
            self._window.statusBar().showMessage(
                f"Loaded VBSP leak pointfile ({len(pf.points)} pts, {pf.total_length_hu:.0f} HU, entity: {ent_tag})"
            )
            return

        if isinstance(outcome.snapshot, VmfSkyboxReloadSnapshot):
            sky_cube = outcome.result
            pkg = self._workspace.session.vmf_preview_package
            if sky_cube is not None and pkg is not None:
                updated_pkg = replace(pkg, skybox=sky_cube)
                self._workspace.session.bind_vmf_preview(
                    be, updated_pkg, self._workspace.session.vmf_preview_error
                )
                vp3d = self._get_viewport_3d()
                if vp3d is not None:
                    vp3d.set_vmf_skybox_cubemap(sky_cube)
                self._window.statusBar().showMessage(f"Switched 3D skybox preview to '{sky_cube.skyname}'.")

    @Slot(object)
    def _on_bg_failed(self, failure: VmfIoWorkerFailure) -> None:
        if self._is_closing() or failure.snapshot.job_id != self._bg_job_id:
            return
        if isinstance(failure.snapshot, VmfSceneAuditSnapshot):
            if self._audit_dialog is not None:
                self._audit_dialog.set_loading(False, f"Audit failed: {failure.message}")
            self._window.statusBar().showMessage(f"VMF audit failed: {failure.message}")
        elif isinstance(failure.snapshot, VmfLeakLoadSnapshot):
            self._window.statusBar().showMessage(f"Could not load .lin leak pointfile: {failure.message}")
            if self._window.isVisible():
                QMessageBox.warning(self._window, "Leak Pointfile Error", failure.message)
        elif isinstance(failure.snapshot, VmfSkyboxReloadSnapshot):
            self._window.statusBar().showMessage(f"Skybox preview reload failed: {failure.message}")

    @Slot()
    def _on_bg_finished(self) -> None:
        thread = self._bg_thread
        self._bg_worker = None
        self._bg_thread = None
        self._bg_cancel_event = None
        if thread is not None and isinstance(thread, QThread):
            thread.deleteLater()

    # ------------------------------------------------------------------ VMF 2a: Live Atmosphere

    def on_world_overrides_applied(self, overrides: VmfWorldOverrides) -> None:
        be = self._workspace.scene_controller.vmf_backend
        if be is None:
            return
        prev_atm = self._workspace.vmf_editing.resolved_atmosphere()
        prev_sky = prev_atm.skyname if prev_atm is not None else None
        changed = self._workspace.vmf_editing.set_world_overrides(overrides)
        self._sync_views(True)
        new_atm = self._workspace.vmf_editing.resolved_atmosphere()
        if changed:
            self._window.statusBar().showMessage("Updated VMF atmosphere overrides live (Ctrl+Z to undo).")
        if new_atm is not None and new_atm.skyname and new_atm.skyname != prev_sky:
            self._request_skybox_reload(new_atm.skyname)
        if self._audit_dialog is not None and self._audit_dialog.isVisible():
            self.run_audit_async()

    def _request_skybox_reload(self, skyname: str) -> None:
        if self._is_closing() or not self._workspace.session.is_vmf_overlay_mode:
            return
        self._bg_job_id += 1
        snap = WorkspaceAsyncIoGateway.capture_vmf_skybox_reload(
            self._workspace,
            skyname,
            job_id=self._bg_job_id,
            cancel_event=Event(),
        )
        self._start_bg_worker(snap, status_message=f"Loading skybox '{skyname}'…")

    def on_fix_farz(self) -> None:
        ov = self._workspace.vmf_editing.fix_farz()
        if ov is None:
            return
        self._sync_views(True)
        self._window.statusBar().showMessage(
            f"Fixed env_fog_controller: fogenable=1, Master spawnflags=1, farz={ov.farz:,} HU (Ctrl+Z to undo)."
        )
        if self._audit_dialog is not None and self._audit_dialog.isVisible():
            self.run_audit_async()

    def on_sync_sky_camera_fog(self) -> None:
        ov = self._workspace.vmf_editing.sync_sky_camera_fog()
        if ov is None:
            return
        self._sync_views(True)
        self._window.statusBar().showMessage(
            f"Synced sky_camera fog 1:1 unscaled ({ov.fog_start:g}–{ov.fog_end:g} HU, farz={ov.farz:,} HU)."
        )
        if self._audit_dialog is not None and self._audit_dialog.isVisible():
            self.run_audit_async()

    def on_reset_atmosphere(self) -> None:
        if self._workspace.vmf_editing.reset_world_overrides():
            self._sync_views(True)
            atm = self._workspace.vmf_editing.resolved_atmosphere()
            if atm is not None and atm.skyname:
                self._request_skybox_reload(atm.skyname)
            self._window.statusBar().showMessage("Reverted VMF atmosphere overrides to base VMF (Ctrl+Z to redo).")
            if self._audit_dialog is not None and self._audit_dialog.isVisible():
                self.run_audit_async()

    # ------------------------------------------------------------------ VMF 2b: Pre-Compile Audit

    def open_audit_dialog(self) -> None:
        if not self._workspace.session.is_vmf_overlay_mode:
            return
        if self._audit_dialog is None:
            dlg = VmfAuditDialog(self._window)
            dlg.refresh_requested.connect(self.run_audit_async)
            dlg.optimize_props_requested.connect(self.on_optimize_props)
            dlg.fix_farz_requested.connect(self.on_fix_farz)
            dlg.sync_sky_camera_fog_requested.connect(self.on_sync_sky_camera_fog)
            dlg.fix_rockcliff_skin_requested.connect(self.on_fix_rockcliff_skin)
            dlg.focus_object_requested.connect(self._focus_object)
            dlg.focus_position_requested.connect(self._focus_position)
            self._audit_dialog = dlg
        self._audit_dialog.set_loading(True)
        self._audit_dialog.show()
        self._audit_dialog.raise_()
        self.run_audit_async()

    def run_audit_async(self) -> bool:
        if self._is_closing() or not self._workspace.session.is_vmf_overlay_mode:
            return False
        if self._audit_dialog is not None:
            self._audit_dialog.set_loading(True)
        self._bg_job_id += 1
        snap = WorkspaceAsyncIoGateway.capture_vmf_audit(
            self._workspace,
            job_id=self._bg_job_id,
            cancel_event=Event(),
        )
        self._start_bg_worker(snap, status_message="Running VMF Pre-Compile Limit Audit…")
        return True

    def on_optimize_props(self, plan: PropOptimizationPlan) -> None:
        count = self._workspace.vmf_editing.apply_prop_optimization_plan(plan)
        if count > 0:
            self._sync_views(True)
            self._window.statusBar().showMessage(
                f"Optimized {count} prop_static(s) (fade + foliage flags) in 1 Undo step."
            )
            if self._audit_dialog is not None and self._audit_dialog.isVisible():
                self.run_audit_async()

    def on_fix_rockcliff_skin(self, object_ids: tuple[str, ...]) -> None:
        count = self._workspace.vmf_editing.apply_rockcliff_skin_fix(object_ids, safe_skin=2)
        if count > 0:
            self._sync_views(True)
            self._window.statusBar().showMessage(
                f"Switched {count} rockcliff_cluster* prop(s) from broken skin 0 to skin 2 (1 Undo)."
            )
            if self._audit_dialog is not None and self._audit_dialog.isVisible():
                self.run_audit_async()

    # ------------------------------------------------------------------ VMF 2c: 3D .lin Leak Viewer

    def _push_leak_to_views(self, pointfile: VmfLeakPointfile | None) -> None:
        self._inspector.set_leak_pointfile(pointfile)
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            vp3d.set_vmf_leak_pointfile(pointfile)

    def load_leak_pointfile_async(self, lin_path: str | Path, *, vbsp_log: str = "") -> bool:
        if self._is_closing() or not self._workspace.session.is_vmf_overlay_mode:
            return False
        self._bg_job_id += 1
        target = Path(lin_path)
        snap = WorkspaceAsyncIoGateway.capture_vmf_leak_load(
            self._workspace,
            target,
            job_id=self._bg_job_id,
            vbsp_log=vbsp_log,
            cancel_event=Event(),
        )
        self._start_bg_worker(snap, status_message=f"Loading leak pointfile {target.name}…")
        return True

    def on_compile_leak_detected(self, lin_path: Path, vbsp_log: str) -> None:
        """Auto-load VBSP ``.lin`` pointfile into the 3D viewport when a compile reports a leak."""
        self.load_leak_pointfile_async(lin_path, vbsp_log=vbsp_log)

    def load_leak_pointfile_dialog(self) -> None:
        if not self._workspace.session.is_vmf_overlay_mode:
            return
        vmf_src = self._workspace.session.vmf_source_path
        start_dir = str(vmf_src.parent) if vmf_src is not None else ""
        selected, _ = QFileDialog.getOpenFileName(
            self._window,
            "Load VBSP Leak Pointfile (*.lin)",
            start_dir,
            "VBSP Leak Pointfiles (*.lin);;All Files (*)",
        )
        if not selected:
            return
        self.load_leak_pointfile_async(selected)

    def jump_to_leak_entity(self) -> None:
        pf = self._workspace.vmf_editing.active_leak_pointfile
        if pf is None:
            return
        if pf.entity_object_id:
            self._focus_object(pf.entity_object_id)
        else:
            x, y, z = pf.entity_point
            self._focus_position(x, y, z)
        self._window.statusBar().showMessage(
            f"Jumped to Leak Entity ({pf.entity_classname or 'origin'}) at "
            f"({pf.entity_point[0]:.0f}, {pf.entity_point[1]:.0f}, {pf.entity_point[2]:.0f})"
        )

    def jump_to_leak_void(self) -> None:
        pf = self._workspace.vmf_editing.active_leak_pointfile
        if pf is None:
            return
        x, y, z = pf.void_breach_point
        self._focus_position(x, y, z)
        self._window.statusBar().showMessage(
            f"Jumped to Void Breach at ({x:.0f}, {y:.0f}, {z:.0f})"
        )

    def clear_leak_pointfile(self) -> None:
        self._workspace.vmf_editing.clear_leak_pointfile()
        self._push_leak_to_views(None)
        self._window.statusBar().showMessage("Cleared 3D leak pointfile overlay.")


__all__ = ["VmfToolsPresenter"]
