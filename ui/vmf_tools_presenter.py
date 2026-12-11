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

from core.scene import PropOptimizationPlan, VmfAuditReport, VmfLeakPointfile, VmfSelectionRef, VmfWorldOverrides

from .vmf_audit_dialog import VmfAuditDialog
from .vmf_io_worker import (
    VmfIoWorkerFailure,
    VmfIoWorkerOutcome,
    VmfSceneIoWorker,
    cancel_vmf_io_worker,
    drain_vmf_io_thread,
    finalize_vmf_io_thread,
    start_vmf_io_thread,
    stop_vmf_io_thread,
)
from .workspace_coordinator import WorkspaceCoordinator
from .workspace_io_snapshots import (
    VmfLeakLoadSnapshot,
    VmfSceneAuditSnapshot,
    VmfSkyboxReloadSnapshot,
    WorkspaceAsyncIoGateway,
)

if TYPE_CHECKING:
    from .map_editor import MapEditor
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
        self._map_editor: MapEditor | None = None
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
        cancel_vmf_io_worker(self._bg_worker)

    def wait_for_bg(self) -> None:
        drain_vmf_io_thread(lambda: self._bg_thread, on_idle=self._on_bg_finished)

    def shutdown(self) -> None:
        self.cancel_active_bg()
        if self._audit_dialog is not None:
            self._audit_dialog.close()
            self._audit_dialog = None
        th, wk = self._bg_thread, self._bg_worker
        self._bg_thread = None
        self._bg_worker = None
        self._bg_cancel_event = None
        stop_vmf_io_thread(th, wk, disconnect_finished=True, delete_later=False)

    def connect_signals(self) -> None:
        p = self._inspector
        p.world_overrides_changed.connect(self.on_world_overrides_changed)
        p.fix_farz_requested.connect(self.on_fix_farz)
        p.sync_sky_camera_fog_requested.connect(self.on_sync_sky_camera_fog)
        p.reset_atmosphere_requested.connect(self.on_reset_atmosphere)
        p.audit_vmf_requested.connect(self.open_audit_dialog)
        p.load_leak_pointfile_requested.connect(self.load_leak_pointfile_dialog)
        p.jump_leak_entity_requested.connect(self.jump_to_leak_entity)
        p.jump_leak_void_requested.connect(self.jump_to_leak_void)
        p.clear_leak_requested.connect(self.clear_leak_pointfile)
        p.auto_reground_toggled.connect(self.on_auto_reground_toggled)
        p.auto_slope_alpha_requested.connect(self.on_auto_slope_alpha)
        p.clear_sculpts_requested.connect(self.on_clear_sculpts)

        zri = p.zone_route_inspector
        zri.zone_selected.connect(self.on_zone_selected_from_panel)
        zri.zone_updated.connect(self.on_zone_updated)
        zri.zone_vertex_inserted.connect(self.on_zone_vertex_inserted)
        zri.zone_vertex_deleted.connect(self.on_zone_vertex_deleted)
        zri.zone_deleted.connect(self.on_zone_deleted)
        zri.route_selected.connect(self.on_route_selected_from_panel)
        zri.route_updated.connect(self.on_route_updated)
        zri.route_deleted.connect(self.on_route_deleted)
        zri.focus_position_requested.connect(self._focus_position)

    def connect_vmf3_map_editor(self, ed: MapEditor) -> None:
        self._map_editor = ed
        ed.vmf_zone_selected.connect(self.on_zone_selected_from_canvas)
        ed.vmf_zone_vertex_moved.connect(self.on_zone_vertex_moved)
        ed.vmf_zone_vertex_insert_requested.connect(self.on_zone_vertex_inserted)
        ed.vmf_zone_vertex_delete_requested.connect(self.on_zone_vertex_deleted)
        ed.vmf_zone_delete_requested.connect(self.on_zone_deleted)
        ed.vmf_route_selected.connect(self.on_route_selected_from_canvas)
        ed.vmf_route_waypoint_moved.connect(self.on_route_waypoint_moved)
        ed.vmf_route_waypoint_insert_requested.connect(self.on_route_waypoint_inserted)
        ed.vmf_route_waypoint_delete_requested.connect(self.on_route_waypoint_deleted)
        ed.vmf_route_delete_requested.connect(self.on_route_deleted)
        ed.vmf_clear_paint_requested.connect(self.on_clear_paint_alpha)
        ed.vmf_sculpt_stroke.connect(self.on_sculpt_stroke_2d)
        ed.vmf_build_plot_requested.connect(self.on_build_plot_2d)
        ed.vmf_route_finished.connect(self.on_route_finished)
        ed.vmf_clear_sculpts_requested.connect(self.on_clear_sculpts)
        ed.tool_options_bar.auto_reground_toggled.connect(self.on_auto_reground_toggled)
        ed.tool_options_bar.auto_slope_blend_requested.connect(self.on_quick_auto_slope_blend)

    def connect_vmf3_viewport_3d(self, vp: TerrainViewport3D) -> None:
        vp.vmf_sculpt_dab.connect(self.on_sculpt_dab_3d)
        vp.vmf_sculpt_committed.connect(self.on_sculpt_committed_3d)
        vp.vmf_sculpt_cancelled.connect(self.on_sculpt_cancelled_3d)
        vp.vmf_build_plot_requested.connect(self.on_build_plot_3d)
        vp.vmf_route_finished.connect(self.on_route_finished)
        vp.vmf_clear_sculpts_requested.connect(self.on_clear_sculpts)
        vp.vmf_sculpt_stroke_preview.connect(self.on_sculpt_stroke_preview_3d)
        vp.vmf_clear_paint_requested.connect(self.on_clear_paint_alpha)
        vp.tool_options_bar.auto_reground_toggled.connect(self.on_auto_reground_toggled)
        vp.tool_options_bar.auto_slope_blend_requested.connect(self.on_quick_auto_slope_blend)
        vp.tool_options_bar.set_reground_props_checked(self._workspace.vmf_editing.auto_reground_on_sculpt)

    # ------------------------------------------------------------------ Background Worker Runner

    def _start_bg_worker(
        self,
        snapshot: VmfSceneAuditSnapshot | VmfLeakLoadSnapshot | VmfSkyboxReloadSnapshot,
        *,
        status_message: str,
    ) -> None:
        if self._bg_thread is not None:
            prev, prev_worker = self._bg_thread, self._bg_worker
            self.cancel_active_bg()
            self._bg_thread = None
            self._bg_worker = None
            self._bg_cancel_event = None
            stop_vmf_io_thread(prev, prev_worker, disconnect_finished=True)

        thread, worker = start_vmf_io_thread(
            snapshot,
            on_succeeded=self._on_bg_succeeded,
            on_failed=self._on_bg_failed,
            on_finished=self._on_bg_finished,
        )
        self._bg_cancel_event = snapshot.cancel_event
        self._bg_worker = worker
        self._bg_thread = thread
        self._window.statusBar().showMessage(status_message)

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
                self._sync_views(False)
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
        sender = self.sender()
        thread = sender if isinstance(sender, QThread) else self._bg_thread
        if thread is self._bg_thread:
            self._bg_worker = None
            self._bg_thread = None
            self._bg_cancel_event = None
        finalize_vmf_io_thread(thread)

    # ------------------------------------------------------------------ VMF 2a: Live Atmosphere

    def on_world_overrides_changed(self, overrides: VmfWorldOverrides, record_history: bool = True) -> None:
        be = self._workspace.scene_controller.vmf_backend
        if be is None:
            return
        prev_atm = self._workspace.vmf_editing.resolved_atmosphere()
        prev_sky = prev_atm.skyname if prev_atm is not None else None
        changed = self._workspace.vmf_editing.set_world_overrides(
            overrides,
            record_history=bool(record_history),
        )
        self._sync_views(bool(record_history))
        if not record_history:
            return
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

    # ------------------------------------------------------------------ VMF 3: Auto-Reground, Paint & Zone/Route Editing

    def on_auto_reground_toggled(self, enabled: bool) -> None:
        flag = bool(enabled)
        self._workspace.vmf_editing.set_auto_reground_on_sculpt(flag)
        cb = self._inspector.scene_tab.auto_reground_cb
        was = cb.blockSignals(True)
        cb.setChecked(flag)
        cb.blockSignals(was)
        if self._map_editor is not None:
            self._map_editor.tool_options_bar.set_reground_props_checked(flag)
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            vp3d.tool_options_bar.set_reground_props_checked(flag)

    def on_quick_auto_slope_blend(self) -> None:
        if not self._workspace.session.is_vmf_overlay_mode:
            return
        wt = self._inspector.world_style_tab
        self._inspector.auto_slope_alpha_requested.emit(
            float(wt.slope_start_spin.value()),
            float(wt.slope_full_spin.value()),
            bool(wt.slope_invert_cb.isChecked()),
        )

    def on_clear_paint_alpha(self) -> None:
        if self._workspace.vmf_editing.clear_displacement_alpha_deltas():
            self._sync_views(True)
            self._window.statusBar().showMessage(
                "Cleared VMF displacement blend-alpha paint (terrain heights preserved · Ctrl+Z to undo)."
            )

    def on_sculpt_stroke_preview_3d(
        self,
        mode: str,
        points: object,
        radius_hu: float,
        strength: float,
        target_z: object,
        falloff: str,
    ) -> None:
        pts = tuple((float(p[0]), float(p[1])) for p in points) if points else ()
        tz = float(target_z) if isinstance(target_z, (int, float)) else None
        if self._workspace.vmf_editing.preview_displacement_stroke(
            mode, pts, radius_hu=radius_hu, strength=strength, target_z=tz, falloff=falloff
        ):
            self._sync_views(False)

    def _commit_active_preview_quiet(self) -> None:
        be = self._workspace.scene_controller.vmf_backend
        if be is not None and be.history.has_active_preview:
            be.commit_overlay_preview()
            self._sync_views(False)

    def on_zone_selected_from_panel(self, volume_id: object) -> None:
        self._commit_active_preview_quiet()
        vid = str(volume_id) if volume_id else None
        self._workspace.vmf_editing.selection.select_ref(VmfSelectionRef("block_volume", vid) if vid else None)
        self._sync_views(False)

    def on_zone_selected_from_canvas(self, volume_id: object) -> None:
        self._commit_active_preview_quiet()
        vid = str(volume_id) if volume_id else None
        self._workspace.vmf_editing.selection.select_ref(VmfSelectionRef("block_volume", vid) if vid else None)
        self._inspector.zone_route_inspector.select_zone(vid)
        if vid is not None:
            self._inspector.scene_tab.set_context_mode("zone_route")
        self._sync_views(False)

    def on_zone_updated(self, volume_id: str, payload: object, record_history: bool = True) -> None:
        if not isinstance(payload, dict):
            return
        vol = self._workspace.vmf_editing.update_block_volume(
            volume_id,
            record_history=bool(record_history),
            **payload,
        )
        if vol is not None:
            self._sync_views(bool(record_history))
            if record_history:
                self._inspector.zone_route_inspector.select_zone(vol.volume_id)
                if self._map_editor is not None:
                    self._map_editor.set_vmf_selected_zone(vol.volume_id)
                self._window.statusBar().showMessage(
                    f"Updated VMF zone {vol.volume_id} ({vol.label}, Z={vol.bounds_min[2]:.0f}→{vol.bounds_max[2]:.0f} · Ctrl+Z to undo)"
                )

    def on_zone_vertex_moved(self, volume_id: str, vertex_index: int, x: float, y: float) -> None:
        vol = self._workspace.vmf_editing.move_block_volume_vertex(volume_id, vertex_index, x, y, record_history=True)
        if vol is not None:
            self._sync_views(True)
            self._inspector.zone_route_inspector.select_zone(vol.volume_id)
            self._window.statusBar().showMessage(f"Moved corner #{vertex_index + 1} of zone {vol.volume_id} (Ctrl+Z to undo)")

    def on_zone_vertex_inserted(self, volume_id: str, after_edge_index: int, x: float, y: float) -> None:
        vol = self._workspace.vmf_editing.insert_block_volume_vertex(volume_id, after_edge_index, x, y)
        if vol is not None:
            self._sync_views(True)
            self._inspector.zone_route_inspector.select_zone(vol.volume_id)
            self._window.statusBar().showMessage(f"Inserted corner into zone {vol.volume_id} (Ctrl+Z to undo)")

    def on_zone_vertex_deleted(self, volume_id: str, vertex_index: int) -> None:
        vol = self._workspace.vmf_editing.delete_block_volume_vertex(volume_id, vertex_index)
        if vol is not None:
            self._sync_views(True)
            self._inspector.zone_route_inspector.select_zone(vol.volume_id)
            self._window.statusBar().showMessage(f"Removed corner #{vertex_index + 1} from zone {vol.volume_id} (Ctrl+Z to undo)")

    def on_zone_deleted(self, volume_id: str) -> None:
        if self._workspace.vmf_editing.delete_block_volume(volume_id):
            if self._map_editor is not None:
                self._map_editor.set_vmf_selected_zone(None)
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Deleted VMF zone {volume_id} (Ctrl+Z to undo)")

    def on_route_selected_from_panel(self, route_id: object) -> None:
        self._commit_active_preview_quiet()
        rid = str(route_id) if route_id else None
        self._workspace.vmf_editing.selection.select_ref(VmfSelectionRef("overlay_route", rid) if rid else None)
        self._sync_views(False)

    def on_route_selected_from_canvas(self, route_id: object) -> None:
        self._commit_active_preview_quiet()
        rid = str(route_id) if route_id else None
        self._workspace.vmf_editing.selection.select_ref(VmfSelectionRef("overlay_route", rid) if rid else None)
        self._inspector.zone_route_inspector.select_route(rid)
        if rid is not None:
            self._inspector.scene_tab.set_context_mode("zone_route")
        self._sync_views(False)

    def on_route_updated(self, route_id: str, payload: object, record_history: bool = True) -> None:
        if not isinstance(payload, dict):
            return
        rt = self._workspace.vmf_editing.update_overlay_route(
            route_id,
            record_history=bool(record_history),
            **payload,
        )
        if rt is not None:
            self._sync_views(bool(record_history))
            if record_history:
                self._inspector.zone_route_inspector.select_route(rt.route_id)
                if self._map_editor is not None:
                    self._map_editor.set_vmf_selected_route(rt.route_id)
                self._window.statusBar().showMessage(
                    f"Updated VMF route {rt.route_id} ({rt.width_hu:.0f} HU · Ctrl+Z to undo)"
                )

    def on_route_waypoint_moved(self, route_id: str, waypoint_index: int, x: float, y: float) -> None:
        rt = self._workspace.vmf_editing.move_overlay_route_waypoint(route_id, waypoint_index, x, y, record_history=True)
        if rt is not None:
            self._sync_views(True)
            self._inspector.zone_route_inspector.select_route(rt.route_id)
            self._window.statusBar().showMessage(f"Moved waypoint #{waypoint_index + 1} of route {rt.route_id} (Ctrl+Z to undo)")

    def on_route_waypoint_inserted(self, route_id: str, after_segment_index: int, x: float, y: float) -> None:
        rt = self._workspace.vmf_editing.insert_overlay_route_waypoint(route_id, after_segment_index, x, y)
        if rt is not None:
            self._sync_views(True)
            self._inspector.zone_route_inspector.select_route(rt.route_id)
            self._window.statusBar().showMessage(f"Inserted waypoint into route {rt.route_id} (Ctrl+Z to undo)")

    def on_route_waypoint_deleted(self, route_id: str, waypoint_index: int) -> None:
        rt = self._workspace.vmf_editing.delete_overlay_route_waypoint(route_id, waypoint_index)
        if rt is not None:
            self._sync_views(True)
            self._inspector.zone_route_inspector.select_route(rt.route_id)
            self._window.statusBar().showMessage(f"Removed waypoint #{waypoint_index + 1} from route {rt.route_id} (Ctrl+Z to undo)")

    def on_route_deleted(self, route_id: str) -> None:
        if self._workspace.vmf_editing.delete_overlay_route(route_id):
            if self._map_editor is not None:
                self._map_editor.set_vmf_selected_route(None)
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Deleted VMF overlay route {route_id} (Ctrl+Z to undo)")

    def on_auto_slope_alpha(self, slope_start: float, slope_full: float, invert: bool) -> None:
        count = self._workspace.vmf_editing.apply_auto_slope_alpha(
            slope_start_deg=slope_start, slope_full_deg=slope_full, invert=invert
        )
        if count > 0:
            self._sync_views(True)
            self._window.statusBar().showMessage(
                f"Applied slope blend alpha ({slope_start:.0f}°–{slope_full:.0f}°"
                f"{', inverted' if invert else ''}) to {count:,} displacement vertices. Ctrl+Z undoes."
            )
        else:
            self._window.statusBar().showMessage("No VMF displacement vertices available for slope blend alpha.")

    def _active_vmf_route_strip(self):
        vp = self._get_viewport_3d()
        stack = getattr(self._window, "map_stack", None)
        if vp is not None and stack is not None and stack.currentWidget() is vp:
            return vp.tool_options_bar.vmf_options_strip
        if self._map_editor is not None:
            return self._map_editor.tool_options_bar.vmf_options_strip
        return None

    def on_route_finished(self, points_xy: tuple[tuple[float, float], ...]) -> None:
        strip = self._active_vmf_route_strip()
        if strip is not None:
            route = self._workspace.vmf_editing.add_overlay_route(
                points_xy,
                width_hu=strip.route_width_hu,
                add_decal=strip.route_add_decal,
                paint_blend_alpha=strip.route_paint_alpha,
                overlay_material=strip.route_material,
            )
        else:
            route = self._workspace.vmf_editing.add_overlay_route(points_xy, add_decal=True, paint_blend_alpha=True)
        if route is not None:
            self._sync_views(True)
            self._window.statusBar().showMessage(
                f"Placed VMF overlay route {route.route_id} ({len(points_xy)} pts, {route.width_hu:.0f} HU). Ctrl+Z undoes."
            )

    def on_sculpt_dab_3d(
        self, mode: str, x: float, y: float, radius_hu: float, strength: float, target_z: float | None, falloff: str = "soft"
    ) -> None:
        if self._workspace.vmf_editing.preview_displacement_brush(
            mode, x, y, radius_hu=radius_hu, strength=strength, target_z=target_z, falloff=falloff
        ):
            self._sync_views(False)

    def on_sculpt_committed_3d(self) -> None:
        vmf = self._workspace.vmf_editing
        if vmf.commit_displacement_preview():
            self._sync_views(True)
            be = vmf.scene_controller.vmf_backend
            cnt = len(be.overlay.displacement_deltas) if be is not None else 0
            rg = vmf.last_reground_result
            rg_txt = f", re-grounded {rg.regrounded_count} prop(s)" if rg.changed else ""
            self._window.statusBar().showMessage(
                f"Sculpted VMF terrain ({cnt} displacement(s) modified{rg_txt} · Ctrl+Z to undo)"
            )

    def on_sculpt_cancelled_3d(self) -> None:
        self._workspace.vmf_editing.cancel_displacement_preview()
        self._sync_views(False)
        self._window.statusBar().showMessage("Cancelled VMF sculpt stroke")

    def on_sculpt_stroke_2d(
        self,
        mode: str,
        points: tuple[tuple[float, float], ...],
        radius_hu: float,
        strength: float,
        target_z: float | None,
        falloff: str = "soft",
    ) -> None:
        vmf = self._workspace.vmf_editing
        if vmf.apply_displacement_stroke(
            mode, points, radius_hu=radius_hu, strength=strength, target_z=target_z, falloff=falloff
        ):
            self._sync_views(True)
            be = vmf.scene_controller.vmf_backend
            cnt = len(be.overlay.displacement_deltas) if be is not None else 0
            rg = vmf.last_reground_result
            rg_txt = f", re-grounded {rg.regrounded_count} prop(s)" if rg.changed else ""
            self._window.statusBar().showMessage(
                f"Sculpted VMF terrain ({mode}, {cnt} displacement(s) modified{rg_txt} · Ctrl+Z to undo)"
            )

    def on_clear_sculpts(self) -> None:
        if self._workspace.vmf_editing.clear_displacement_deltas():
            self._sync_views(True)
            self._window.statusBar().showMessage(
                "Reverted all VMF displacement sculpt & blend-alpha edits (Ctrl+Z to redo)"
            )

    def on_build_plot_2d(self, x: float, y: float, radius_hu: float) -> None:
        if self._workspace.vmf_editing.flatten_build_pad(x, y, radius_hu):
            self._sync_views(True)
            self._window.statusBar().showMessage(
                f"Flattened VMF build pad (radius {radius_hu:.0f} HU · Ctrl+Z to undo)"
            )

    def on_build_plot_3d(self, x: float, y: float, z: float, radius_hu: float) -> None:
        if self._workspace.vmf_editing.flatten_build_pad(x, y, radius_hu, z=z):
            self._sync_views(True)
            self._window.statusBar().showMessage(
                f"Flattened VMF build pad at Z={z:.0f} (radius {radius_hu:.0f} HU · Ctrl+Z to undo)"
            )


__all__ = ["VmfToolsPresenter"]
