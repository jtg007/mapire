"""Qt presenter coordinator for VMF 6 Visgroups, Structures/Instances, Sanitizer & Hammer++ Rebase.

Zero ``source.*`` or ``tools.*`` imports. Routes BSPSource sanitizer dry-runs and external
``func_instance`` sub-VMF inspections off the Qt main thread via cancellable
:class:`ui.vmf_io_worker.VmfSceneIoWorker` jobs while keeping 2D & 3D overlays live-synced.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Any, Callable

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Slot
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMessageBox

from core import StructureKind
from core.scene import (
    VmfBrushStructure,
    VmfBspRescueReport,
    VmfPrefabInstance,
    VmfSanitizerConfig,
    VmfSanitizerDryRunReport,
    VmfSelectionRef,
    normalize_instance_vmf_path,
)

from .tools import EditorTool
from .vmf_io_worker import VmfIoWorkerFailure, VmfIoWorkerOutcome, VmfSceneIoWorker
from .vmf_rebase_dialog import VmfRebaseDialog
from .vmf_sanitizer_dialog import VmfSanitizerDialog
from .vmf_structures_dialog import VmfStructuresDialog
from .vmf_workflow_service import (
    VmfBspRescueCheckSnapshot,
    VmfInstanceInspectSnapshot,
    VmfSanitizerDryRunSnapshot,
)
from .workspace_coordinator import WorkspaceCoordinator

if TYPE_CHECKING:
    from .map_editor import MapEditor
    from .viewport_3d import TerrainViewport3D
    from .vmf_inspector_panel import VmfInspectorPanel


class VmfWorkflowPresenter(QObject):
    """Qt coordinator for VMF 6a–6d Visgroups, Structures/Instances, Sanitizer & Smart Rebase."""

    def __init__(
        self,
        window: QMainWindow,
        workspace: WorkspaceCoordinator,
        *,
        inspector: VmfInspectorPanel,
        map_editor: MapEditor,
        get_viewport_3d: Callable[[], TerrainViewport3D | None],
        sync_views: Callable[[bool], None],
        focus_position: Callable[[float, float, float], None],
        is_closing: Callable[[], bool] = lambda: False,
        on_shared_balance_report: Callable[[int, int, Any], None] | None = None,
    ) -> None:
        super().__init__(window)
        self._window = window
        self._workspace = workspace
        self._inspector = inspector
        self._map_editor = map_editor
        self._get_viewport_3d = get_viewport_3d
        self._sync_views = sync_views
        self._focus_position = focus_position
        self._is_closing = is_closing
        self._on_shared_balance_report = on_shared_balance_report

        self._structures_dialog: VmfStructuresDialog | None = None
        self._sanitizer_dialog: VmfSanitizerDialog | None = None
        self._rebase_dialog: VmfRebaseDialog | None = None
        self._job_id: int = 0
        self._thread: QThread | None = None
        self._worker: VmfSceneIoWorker | None = None
        self._cancel_event: Event | None = None
        self._rescue_job_id: int = 0
        self._rescue_thread: QThread | None = None
        self._rescue_worker: VmfSceneIoWorker | None = None
        self._rescue_cancel_event: Event | None = None
        self._retired_threads: list[tuple[QThread, VmfSceneIoWorker | None]] = []
        self._live_threads: list[tuple[QThread, VmfSceneIoWorker, Event]] = []
        self._pending_rescue_rev: tuple[int, int] | None = None
        self._last_synced_backend_id: int = 0
        self._rescue_debounce_timer = QTimer(self)
        self._rescue_debounce_timer.setSingleShot(True)
        self._rescue_debounce_timer.setInterval(120)
        self._rescue_debounce_timer.timeout.connect(self._run_debounced_bsp_rescue_check)
        self._vmf_kind_override: str | None = None
        self._syncing_bar: bool = False

        live_ref = self._live_threads

        def _drain_live_threads_on_destroy(*_args: object) -> None:
            for th, wk, ev in list(live_ref):
                try:
                    ev.set()
                    wk.cancel()
                except Exception:
                    pass
                try:
                    if th.isRunning():
                        th.quit()
                        th.wait()
                    th.deleteLater()
                except RuntimeError:
                    pass
            live_ref.clear()

        self.destroyed.connect(_drain_live_threads_on_destroy, Qt.ConnectionType.DirectConnection)

    @property
    def _wf(self):
        return self._workspace.vmf_editing.workflow

    @property
    def structures_dialog(self) -> VmfStructuresDialog | None:
        return self._structures_dialog

    @property
    def sanitizer_dialog(self) -> VmfSanitizerDialog | None:
        return self._sanitizer_dialog

    @property
    def rebase_dialog(self) -> VmfRebaseDialog | None:
        return self._rebase_dialog

    @property
    def bg_running(self) -> bool:
        return (
            self._thread is not None
            or self._rescue_thread is not None
            or bool(self._retired_threads)
            or self._rescue_debounce_timer.isActive()
        )

    def cancel_active_bg(self) -> None:
        self._rescue_debounce_timer.stop()
        self._pending_rescue_rev = None
        self._job_id += 1
        if self._cancel_event is not None:
            self._cancel_event.set()
        if self._worker is not None:
            self._worker.cancel()
        self._rescue_job_id += 1
        if self._rescue_cancel_event is not None:
            self._rescue_cancel_event.set()
        if self._rescue_worker is not None:
            self._rescue_worker.cancel()

    def wait_for_bg(self) -> None:
        while True:
            if self._rescue_debounce_timer.isActive():
                self._rescue_debounce_timer.stop()
                self._run_debounced_bsp_rescue_check()
            if self._thread is not None:
                if isinstance(self._thread, QThread):
                    self._thread.wait()
                QApplication.processEvents()
                continue
            if self._rescue_thread is not None:
                if isinstance(self._rescue_thread, QThread):
                    self._rescue_thread.wait()
                QApplication.processEvents()
                continue
            if self._retired_threads:
                th, _wk = self._retired_threads[0]
                if isinstance(th, QThread) and th.isRunning():
                    th.wait()
                QApplication.processEvents()
                if self._retired_threads and self._retired_threads[0][0] is th and not th.isRunning():
                    self._retired_threads.pop(0)
                    th.deleteLater()
                continue
            QApplication.processEvents()
            if (
                not self._rescue_debounce_timer.isActive()
                and self._thread is None
                and self._rescue_thread is None
                and not self._retired_threads
            ):
                break

    def shutdown(self) -> None:
        self.cancel_active_bg()
        for dlg in (self._structures_dialog, self._sanitizer_dialog, self._rebase_dialog):
            if dlg is not None:
                dlg.close()
        self._structures_dialog = None
        self._sanitizer_dialog = None
        self._rebase_dialog = None
        for th, wk, ev in list(self._live_threads):
            try:
                ev.set()
                wk.cancel()
            except Exception:
                pass
            try:
                if isinstance(th, QThread) and th.isRunning():
                    th.quit()
                    th.wait()
                if isinstance(th, QThread):
                    th.deleteLater()
            except RuntimeError:
                pass
        self._live_threads.clear()
        self._retired_threads.clear()
        self._thread = None
        self._worker = None
        self._cancel_event = None
        self._rescue_thread = None
        self._rescue_worker = None
        self._rescue_cancel_event = None

    def connect_signals(self) -> None:
        p = self._inspector
        p.visgroups_widget.visgroup_filter_changed.connect(self.on_visgroup_filter_changed)
        p.visgroups_widget.visgroups_reset_requested.connect(self.on_visgroups_reset)
        p.structures_instances_requested.connect(lambda: self.open_structures_dialog(0))
        p.sanitizer_requested.connect(self.open_sanitizer_dialog)
        p.rebase_requested.connect(self.open_rebase_dialog)
        p.bsp_rescue_requested.connect(self.on_apply_bsp_rescue)
        banner = getattr(self._window, "vmf_mode_banner", None)
        if banner is not None and hasattr(banner, "bsp_rescue_requested"):
            banner.bsp_rescue_requested.connect(self.on_apply_bsp_rescue)
        if banner is not None and hasattr(banner, "quick_unhide_requested"):
            banner.quick_unhide_requested.connect(self.on_quick_unhide_all)

        self._map_editor.vmf_structure_requested.connect(self.on_place_structure_2d)
        self._map_editor.tool_options_bar.structure_settings_changed.connect(
            self._on_structure_bar_changed
        )
        self._connect_structure_strip(self._map_editor.tool_options_bar.vmf_options_strip)

    def _on_structure_bar_changed(self) -> None:
        if not self._syncing_bar:
            self._vmf_kind_override = None

    def connect_viewport_3d(self, vp: TerrainViewport3D) -> None:
        vp.vmf_structure_requested.connect(self.on_place_structure_3d)
        self._connect_structure_strip(vp.tool_options_bar.vmf_options_strip)
        self.sync_scene_and_overlays(refresh_dialogs=False)

    def _connect_structure_strip(self, strip) -> None:
        strip.browse_instance_vmf_requested.connect(self.on_browse_instance_vmf)
        strip.open_mprefab_library_requested.connect(self._open_mprefab_library)
        strip.open_structures_dialog_requested.connect(lambda: self.open_structures_dialog(0))

    def _open_mprefab_library(self) -> None:
        fn = getattr(self._window, "_open_blender_prefabs_dialog", None)
        if callable(fn):
            fn()

    # ------------------------------------------------------------------ 6a: Visgroups

    def on_visgroup_filter_changed(self, hidden_ids: object, isolated_id: object) -> None:
        hid_set = frozenset(int(v) for v in hidden_ids) if isinstance(hidden_ids, (set, frozenset, list, tuple)) else frozenset()
        iso = int(isolated_id) if isinstance(isolated_id, int) else None
        if self._wf.set_visgroup_filter(hidden_ids=hid_set, isolated_id=iso):
            self._sync_views(False)
            self._window.statusBar().showMessage("Updated base-VMF visgroup visibility (view-only).")

    def on_visgroups_reset(self) -> None:
        if self._wf.reset_visgroup_filter():
            self._sync_views(False)
            self._window.statusBar().showMessage("Showing all base-VMF visgroups.")

    # ------------------------------------------------------------------ Etappe 3: Hammer++ Quick-Hide

    def _sync_quick_hide_banner(self) -> None:
        banner = getattr(self._window, "vmf_mode_banner", None)
        if banner is not None and hasattr(banner, "set_quick_hide_status"):
            qh = self._wf.quick_hide_state
            banner.set_quick_hide_status(qh.badge_label() if qh.is_active else "")

    def on_quick_hide(self, *, fallback_side_id: int | None = None) -> bool:
        if not self._workspace.session.is_vmf_overlay_mode:
            return False
        sids = (int(fallback_side_id),) if (fallback_side_id is not None and int(fallback_side_id) >= 0) else ()
        changed, msg = self._wf.quick_hide_selection(side_ids=sids)
        self._sync_quick_hide_banner()
        if changed:
            self._sync_views(True)
        if msg:
            self._window.statusBar().showMessage(msg)
        return changed

    def on_quick_isolate(self, *, fallback_side_id: int | None = None) -> bool:
        if not self._workspace.session.is_vmf_overlay_mode:
            return False
        sids = (int(fallback_side_id),) if (fallback_side_id is not None and int(fallback_side_id) >= 0) else ()
        changed, msg = self._wf.quick_isolate_selection(side_ids=sids)
        self._sync_quick_hide_banner()
        if changed:
            self._sync_views(True)
        if msg:
            self._window.statusBar().showMessage(msg)
        return changed

    def on_quick_unhide_all(self) -> bool:
        if not self._workspace.session.is_vmf_overlay_mode:
            return False
        changed, msg = self._wf.quick_unhide_all()
        self._sync_quick_hide_banner()
        if changed:
            self._sync_views(True)
            if msg:
                self._window.statusBar().showMessage(msg)
        return changed

    # ------------------------------------------------------------------ 6b: Structures & func_instance

    def _ensure_structures_dialog(self) -> VmfStructuresDialog:
        if self._structures_dialog is None:
            dlg = VmfStructuresDialog(self._window)
            dlg.structure_tool_mode_requested.connect(self.on_activate_structure_tool)
            dlg.place_structure_center_requested.connect(self.on_place_structure_at_center)
            dlg.structure_selected.connect(self.on_structure_selected)
            dlg.structure_updated.connect(self.on_structure_updated)
            dlg.structure_delete_requested.connect(self.on_structure_deleted)
            dlg.browse_instance_vmf_requested.connect(self.on_browse_instance_vmf)
            dlg.place_instance_center_requested.connect(self.on_place_instance_at_center)
            dlg.instance_selected.connect(self.on_instance_selected)
            dlg.instance_updated.connect(self.on_instance_updated)
            dlg.instance_delete_requested.connect(self.on_instance_deleted)
            dlg.inspect_instance_file_requested.connect(self.on_inspect_instance_file)
            dlg.focus_position_requested.connect(self._focus_position)
            self._structures_dialog = dlg
        return self._structures_dialog

    def open_structures_dialog(self, tab_index: int = 0) -> None:
        if not self._workspace.session.is_vmf_overlay_mode:
            return
        dlg = self._ensure_structures_dialog()
        dlg.open_tab(tab_index)
        self.sync_scene_and_overlays(refresh_dialogs=True)
        dlg.show()
        dlg.raise_()

    def on_activate_structure_tool(self, kind: str, yaw_deg: float) -> None:
        self._wf.set_active_structure_kind(kind)
        self._wf.set_active_structure_yaw_deg(yaw_deg)
        norm_kind = self._wf.active_structure_kind
        bar = self._map_editor.tool_options_bar
        self._syncing_bar = True
        try:
            bar.structure_yaw_slider.setValue(int(round((yaw_deg % 360.0) / 15.0)) % 24)
            try:
                bar._set_structure_kind(StructureKind(norm_kind))
                self._vmf_kind_override = None
            except ValueError:
                self._vmf_kind_override = norm_kind
        finally:
            self._syncing_bar = False
        self._map_editor.set_tool(EditorTool.STRUCTURE)
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            vp3d.set_tool(EditorTool.STRUCTURE)
        self._window.statusBar().showMessage(
            f"Structure Tool (U): Click in 2D or 3D to place VMF '{norm_kind}' (yaw {yaw_deg:.0f}°)."
        )

    def on_place_structure_at_center(self, kind: str, yaw_deg: float) -> None:
        be = self._workspace.scene_controller.vmf_backend
        if be is None:
            return
        b = be.surface.bounds
        st = self._wf.place_structure(kind, b.center_x, b.center_y, yaw_degrees=yaw_deg)
        if st is not None:
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Placed {st.kind} '{st.structure_id}' (Ctrl+Z to undo).")

    def _active_structure_strip(self):
        vp = self._get_viewport_3d()
        stack = getattr(self._window, "map_stack", None)
        if vp is not None and stack is not None and stack.currentWidget() is vp:
            return vp.tool_options_bar.vmf_options_strip
        return self._map_editor.tool_options_bar.vmf_options_strip

    def _place_structure_or_instance(self, kind: str, x: float, y: float, *, z: float | None, yaw_deg: float) -> None:
        strip = self._active_structure_strip()
        mode = strip.structure_mode
        if mode == "mprefab":
            self._open_mprefab_library()
            return
        if mode == "instance":
            inst = self._wf.place_instance(
                strip.instance_vmf_file, x, y, z=z, angles=(0.0, strip.structure_yaw_degrees, 0.0)
            )
            if inst is not None:
                self._sync_views(True)
                self._window.statusBar().showMessage(
                    f"Placed func_instance '{inst.instance_id}' ({inst.file}) (Ctrl+Z to undo)."
                )
            return
        eff_kind = self._vmf_kind_override or strip.structure_kind or kind
        l_hu, w_hu, h_hu = strip.structure_dims_hu
        eff_yaw = strip.structure_yaw_degrees if self._vmf_kind_override is None else yaw_deg
        st = self._wf.place_structure(
            eff_kind,
            x,
            y,
            z=z,
            yaw_degrees=eff_yaw,
            length_hu=l_hu,
            width_hu=w_hu,
            height_hu=h_hu,
        )
        if st is not None:
            self._sync_views(True)
            where = "in 3D" if z is not None else "in 2D"
            self._window.statusBar().showMessage(f"Placed VMF structure {st.kind} '{st.structure_id}' {where} (Ctrl+Z to undo).")

    def on_place_structure_2d(self, kind: str, x: float, y: float, yaw_deg: float) -> None:
        self._place_structure_or_instance(kind, x, y, z=None, yaw_deg=yaw_deg)

    def on_place_structure_3d(self, kind: str, x: float, y: float, z: float, yaw_deg: float) -> None:
        self._place_structure_or_instance(kind, x, y, z=z, yaw_deg=yaw_deg)

    def on_structure_selected(self, structure_id: object) -> None:
        sid = str(structure_id) if isinstance(structure_id, str) and structure_id else None
        self._workspace.vmf_editing.selection.select_ref(VmfSelectionRef("structure", sid) if sid else None)
        self._sync_views(False)

    def on_structure_updated(self, updated: object) -> None:
        if not isinstance(updated, VmfBrushStructure):
            return
        if self._wf.update_structure(updated) is not None:
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Updated VMF structure '{updated.structure_id}' (Ctrl+Z to undo).")

    def on_structure_deleted(self, structure_id: str) -> None:
        if self._wf.delete_structures((structure_id,)):
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Deleted VMF structure '{structure_id}' (Ctrl+Z to undo).")

    def on_browse_instance_vmf(self) -> None:
        src = self._workspace.session.vmf_source_path
        start_dir = str(src.parent) if src is not None else ""
        chosen, _ = QFileDialog.getOpenFileName(
            self._window, "Select func_instance Sub-VMF", start_dir, "Source VMF (*.vmf);;All Files (*)"
        )
        if not chosen:
            return
        norm = normalize_instance_vmf_path(chosen, source_vmf_path=src)
        self._map_editor.tool_options_bar.vmf_options_strip.instance_file_edit.setText(norm)
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            vp3d.tool_options_bar.vmf_options_strip.instance_file_edit.setText(norm)
        if self._structures_dialog is not None:
            self._structures_dialog.set_browsed_instance_file(norm)
        self.inspect_instance_vmf_async(Path(chosen), target_instance_id=self._wf.selected_instance_id)

    def on_place_instance_at_center(self, file_path: str) -> None:
        be = self._workspace.scene_controller.vmf_backend
        if be is None:
            return
        b = be.surface.bounds
        inst = self._wf.place_instance(file_path or "instances/prefab.vmf", b.center_x, b.center_y)
        if inst is not None:
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Placed func_instance '{inst.instance_id}' (Ctrl+Z to undo).")

    def on_instance_selected(self, instance_id: object) -> None:
        iid = str(instance_id) if isinstance(instance_id, str) and instance_id else None
        self._workspace.vmf_editing.selection.select_ref(VmfSelectionRef("instance", iid) if iid else None)
        self._sync_views(False)

    def on_instance_updated(self, updated: object) -> None:
        if not isinstance(updated, VmfPrefabInstance):
            return
        if self._wf.update_instance(updated) is not None:
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Updated func_instance '{updated.instance_id}' (Ctrl+Z to undo).")

    def on_instance_deleted(self, instance_id: str) -> None:
        if self._wf.delete_instances((instance_id,)):
            self._sync_views(True)
            self._window.statusBar().showMessage(f"Deleted func_instance '{instance_id}' (Ctrl+Z to undo).")

    def on_inspect_instance_file(self, file_text: str, instance_id: object) -> None:
        src = self._workspace.session.vmf_source_path
        p = Path(file_text)
        if not p.is_absolute() and src is not None:
            p = (src.parent / file_text).resolve()
        if not p.is_file():
            self._window.statusBar().showMessage(f"Instance VMF not found on disk: {file_text}")
            return
        self.inspect_instance_vmf_async(p, target_instance_id=str(instance_id) if isinstance(instance_id, str) else None)

    def inspect_instance_vmf_async(self, path: Path, *, target_instance_id: str | None = None) -> bool:
        if self._is_closing() or not self._workspace.session.is_vmf_overlay_mode:
            return False
        self._job_id += 1
        snap = self._wf.capture_instance_inspect_snapshot(
            path, job_id=self._job_id, target_instance_id=target_instance_id, cancel_event=Event()
        )
        self._start_bg_worker(snap, status_message=f"Inspecting func_instance sub-VMF {path.name}…")
        return True

    # ------------------------------------------------------------------ 6c: BSPSource Sanitizer

    def _ensure_sanitizer_dialog(self) -> VmfSanitizerDialog:
        if self._sanitizer_dialog is None:
            dlg = VmfSanitizerDialog(self._window)
            dlg.dry_run_requested.connect(self.run_sanitizer_dry_run_async)
            dlg.save_rules_requested.connect(self.on_save_sanitizer_rules)
            dlg.clear_rules_requested.connect(self.on_clear_sanitizer_rules)
            dlg.focus_position_requested.connect(self._focus_position)
            self._sanitizer_dialog = dlg
        return self._sanitizer_dialog

    def open_sanitizer_dialog(self) -> None:
        if not self._workspace.session.is_vmf_overlay_mode:
            return
        dlg = self._ensure_sanitizer_dialog()
        saved = self._wf.current_sanitizer_config()
        dlg.load_config(saved if saved is not None else self._wf.recommended_sanitizer_config(), saved_in_sidecar=saved is not None)
        if self._wf.last_sanitizer_report is not None:
            dlg.set_report(self._wf.last_sanitizer_report)
        dlg.show()
        dlg.raise_()

    def run_sanitizer_dry_run_async(self, config: object) -> bool:
        if self._is_closing() or not self._workspace.session.is_vmf_overlay_mode or not isinstance(config, VmfSanitizerConfig):
            return False
        if self._sanitizer_dialog is not None:
            self._sanitizer_dialog.set_busy(True, "Running BSPSource Sanitizer dry-run off-main-thread…")
        self._job_id += 1
        snap = self._wf.capture_sanitizer_dry_run_snapshot(config, job_id=self._job_id, cancel_event=Event())
        self._start_bg_worker(snap, status_message="Running BSPSource Decompile Sanitizer dry-run…")
        return True

    def on_save_sanitizer_rules(self, config: object, snap_targets: object) -> None:
        if not isinstance(config, VmfSanitizerConfig):
            return
        snaps = tuple(snap_targets) if isinstance(snap_targets, (list, tuple)) else None
        if self._wf.apply_sanitizer_config(config, snap_targets=snaps):
            self._sync_views(True)
            if self._sanitizer_dialog is not None:
                self._sanitizer_dialog.load_config(self._wf.current_sanitizer_config(), saved_in_sidecar=self._wf.current_sanitizer_config() is not None)
            self._window.statusBar().showMessage(
                f"Saved {config.active_rule_count()} BSPSource sanitizer rule(s) to overlay (applied on Export; Ctrl+Z to undo)."
            )

    def on_clear_sanitizer_rules(self) -> None:
        if self._wf.clear_sanitizer_config():
            self._sync_views(True)
        if self._sanitizer_dialog is not None:
            self._sanitizer_dialog.load_config(VmfSanitizerConfig(), saved_in_sidecar=False)
        self._window.statusBar().showMessage("Disabled BSPSource sanitizer rules in overlay.")

    # ------------------------------------------------------------------ Etappe 3: 1-Click BSP-Rescue

    def _apply_bsp_rescue_ui(self, report: VmfBspRescueReport | None) -> None:
        self._inspector.set_bsp_rescue_report(report)
        banner = getattr(self._window, "vmf_mode_banner", None)
        if banner is not None and hasattr(banner, "set_bsp_rescue_status"):
            if report is not None and report.needs_repair:
                banner.set_bsp_rescue_status(report.finding_count, report.format_tooltip())
            else:
                banner.set_bsp_rescue_status(0, "")

    def _schedule_bsp_rescue_refresh(self, backend: Any) -> None:
        if self._is_closing() or not self._workspace.session.is_vmf_overlay_mode:
            return
        self._pending_rescue_rev = (id(backend), int(backend.objects.overlay_revision))
        self._rescue_debounce_timer.start()

    def _run_debounced_bsp_rescue_check(self) -> None:
        if self._is_closing() or not self._workspace.session.is_vmf_overlay_mode:
            self._pending_rescue_rev = None
            return
        be = self._workspace.scene_controller.vmf_backend
        if be is None or be.history.has_active_preview:
            self._pending_rescue_rev = None
            return
        cur_rev = int(be.objects.overlay_revision)
        if (
            self._wf.last_bsp_rescue_backend_id == id(be)
            and self._wf.last_bsp_rescue_overlay_rev == cur_rev
            and self._wf.last_bsp_rescue_report is not None
        ):
            self._pending_rescue_rev = None
            return
        self.run_bsp_rescue_check_async(silent=True)

    def run_bsp_rescue_check_async(
        self,
        *,
        is_bsp_import: bool | None = None,
        silent: bool = True,
    ) -> bool:
        if self._is_closing() or not self._workspace.session.is_vmf_overlay_mode:
            return False
        self._rescue_debounce_timer.stop()
        self._rescue_job_id += 1
        snap = self._wf.capture_bsp_rescue_check_snapshot(
            job_id=self._rescue_job_id,
            is_bsp_import=is_bsp_import,
            silent=silent,
            cancel_event=Event(),
        )
        self._pending_rescue_rev = (snap.expected_backend_id, snap.analyzed_revision)
        msg = "" if silent else "Checking BSP/VMF for Empires Hard Rules & decompile artifacts…"
        self._start_bg_worker(snap, status_message=msg)
        return True

    def on_apply_bsp_rescue(self) -> None:
        if not self._workspace.session.is_vmf_overlay_mode:
            return
        res = self._wf.apply_bsp_rescue()
        if res.applied:
            self._apply_bsp_rescue_ui(None)
            self._sync_views(True)
            self.run_bsp_rescue_check_async(silent=True)
            self._window.statusBar().showMessage(f"{res.format_summary()} (Ctrl+Z to undo).")
        else:
            self._apply_bsp_rescue_ui(self._wf.last_bsp_rescue_report)
            self._window.statusBar().showMessage(res.format_summary())

    # ------------------------------------------------------------------ 6d: Hammer++ Smart Rebase

    def _ensure_rebase_dialog(self) -> VmfRebaseDialog:
        if self._rebase_dialog is None:
            dlg = VmfRebaseDialog(self._window)
            dlg.rescan_requested.connect(self.on_rescan_rebase)
            dlg.apply_rebase_requested.connect(self.on_apply_rebase)
            dlg.focus_position_requested.connect(self._focus_position)
            self._rebase_dialog = dlg
        return self._rebase_dialog

    def open_rebase_dialog(self) -> None:
        if not self._workspace.session.is_vmf_overlay_mode:
            return
        dlg = self._ensure_rebase_dialog()
        plan = self._wf.plan_rebase(
            search_radius_hu=float(dlg.radius_spin.value()),
            require_classname_match=bool(dlg.req_class_cb.isChecked()),
            require_model_match=bool(dlg.req_model_cb.isChecked()),
        )
        dlg.set_plan(plan)
        dlg.show()
        dlg.raise_()

    def on_rescan_rebase(self, radius_hu: float, req_cls: bool, req_mdl: bool) -> None:
        plan = self._wf.plan_rebase(
            search_radius_hu=radius_hu,
            require_classname_match=req_cls,
            require_model_match=req_mdl,
        )
        if self._rebase_dialog is not None:
            self._rebase_dialog.set_plan(plan)
        if plan is not None:
            self._window.statusBar().showMessage(plan.format_summary())

    def on_apply_rebase(self, decisions: object, update_sha256: bool) -> None:
        if not isinstance(decisions, dict):
            return
        res = self._wf.apply_rebase(decisions, update_sha256=update_sha256)
        if res is not None:
            self._sync_views(True)
            if self._rebase_dialog is not None:
                self._rebase_dialog.set_plan(self._wf.plan_rebase(
                    search_radius_hu=float(self._rebase_dialog.radius_spin.value()),
                    require_classname_match=bool(self._rebase_dialog.req_class_cb.isChecked()),
                    require_model_match=bool(self._rebase_dialog.req_model_cb.isChecked()),
                ))
            self._window.statusBar().showMessage(f"{res.format_summary()} (Ctrl+Z to undo).")

    # ------------------------------------------------------------------ Scene & Overlay Sync

    def sync_scene_and_overlays(self, *, refresh_dialogs: bool = True) -> None:
        be = self._workspace.scene_controller.vmf_backend
        be_id = id(be) if be is not None else 0
        if be_id != self._last_synced_backend_id:
            self._last_synced_backend_id = be_id
            self._rescue_debounce_timer.stop()
            self._pending_rescue_rev = None
            if be is None:
                self._wf.clear_transient_state()
                self._apply_bsp_rescue_ui(None)
        if be is None:
            self._sync_quick_hide_banner()
            self._inspector.visgroups_widget.set_visgroups(None)
            self._map_editor.set_vmf_structures_and_instances((), ())
            vp3d = self._get_viewport_3d()
            if vp3d is not None:
                vp3d.set_vmf_structures_and_instances((), ())
            if refresh_dialogs and self._structures_dialog is not None:
                self._structures_dialog.set_items((), ())
            return

        self._inspector.visgroups_widget.set_visgroups(
            be.base_data.visgroups,
            hidden_ids=be.hidden_visgroup_ids,
            isolated_id=be.isolated_visgroup_id,
        )
        self._sync_quick_hide_banner()
        structs = self._wf.structures()
        insts = self._wf.instances()
        qh = be.quick_hide_state
        vis_structs = (
            tuple(s for s in structs if not qh.is_ref_hidden(VmfSelectionRef("structure", s.structure_id)))
            if qh.is_active
            else structs
        )
        vis_insts = (
            tuple(i for i in insts if not qh.is_ref_hidden(VmfSelectionRef("instance", i.instance_id)))
            if qh.is_active
            else insts
        )
        sel_s = self._wf.selected_structure_id
        sel_i = self._wf.selected_instance_id
        self._map_editor.set_vmf_structures_and_instances(
            vis_structs, vis_insts, selected_structure_id=sel_s, selected_instance_id=sel_i
        )
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            vp3d.set_vmf_structures_and_instances(
                vis_structs, vis_insts, selected_structure_id=sel_s, selected_instance_id=sel_i
            )
        if refresh_dialogs:
            cur_rev = int(be.objects.overlay_revision)
            if (
                self._wf.is_bsp_rescue_tracked_for(id(be))
                and not be.history.has_active_preview
                and (
                    self._wf.last_bsp_rescue_backend_id != id(be)
                    or cur_rev != self._wf.last_bsp_rescue_overlay_rev
                )
                and self._pending_rescue_rev != (id(be), cur_rev)
            ):
                self._schedule_bsp_rescue_refresh(be)
            rep = self._wf.last_bsp_rescue_report
            if rep is not None and self._wf.last_bsp_rescue_backend_id == id(be):
                self._apply_bsp_rescue_ui(rep)
            else:
                self._apply_bsp_rescue_ui(None)
            if self._structures_dialog is not None:
                self._structures_dialog.set_items(
                    structs, insts, selected_structure_id=sel_s, selected_instance_id=sel_i
                )
            if self._sanitizer_dialog is not None and self._sanitizer_dialog.isVisible():
                saved = self._wf.current_sanitizer_config()
                self._sanitizer_dialog.load_config(
                    saved if saved is not None else self._sanitizer_dialog.build_config(),
                    saved_in_sidecar=saved is not None,
                )

    # ------------------------------------------------------------------ Async Worker Pipeline

    def _start_bg_worker(
        self,
        snapshot: VmfSanitizerDryRunSnapshot | VmfInstanceInspectSnapshot | VmfBspRescueCheckSnapshot,
        *,
        status_message: str,
    ) -> None:
        is_rescue = isinstance(snapshot, VmfBspRescueCheckSnapshot)
        prev_thread = self._rescue_thread if is_rescue else self._thread
        prev_worker = self._rescue_worker if is_rescue else self._worker
        prev_cancel = self._rescue_cancel_event if is_rescue else self._cancel_event
        if prev_thread is not None:
            if prev_cancel is not None:
                prev_cancel.set()
            if prev_worker is not None:
                prev_worker.cancel()
            if prev_thread.isRunning():
                # Non-blocking retirement: never call prev.wait() on the GUI main thread
                self._retired_threads.append((prev_thread, prev_worker))
            else:
                prev_thread.deleteLater()
            if is_rescue:
                self._rescue_thread = None
                self._rescue_worker = None
                self._rescue_cancel_event = None
            else:
                self._thread = None
                self._worker = None
                self._cancel_event = None

        worker = VmfSceneIoWorker(snapshot)
        thread = QThread()
        worker.moveToThread(thread)
        worker.succeeded.connect(self._on_bg_succeeded, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._on_bg_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(worker.deleteLater, Qt.ConnectionType.DirectConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._on_bg_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run, Qt.ConnectionType.QueuedConnection)
        self._live_threads.append((thread, worker, snapshot.cancel_event))
        if is_rescue:
            self._rescue_cancel_event = snapshot.cancel_event
            self._rescue_worker = worker
            self._rescue_thread = thread
        else:
            self._cancel_event = snapshot.cancel_event
            self._worker = worker
            self._thread = thread
        if status_message:
            self._window.statusBar().showMessage(status_message)
        thread.start()

    @Slot(object)
    def _on_bg_succeeded(self, outcome: VmfIoWorkerOutcome) -> None:
        if self._is_closing():
            return
        is_rescue = isinstance(outcome.snapshot, VmfBspRescueCheckSnapshot)
        expected_job_id = self._rescue_job_id if is_rescue else self._job_id
        if outcome.snapshot.job_id != expected_job_id:
            return
        be = self._workspace.scene_controller.vmf_backend
        if be is None or id(be) != outcome.snapshot.expected_backend_id:
            return

        if is_rescue:
            rescue_report: VmfBspRescueReport = outcome.result  # type: ignore[assignment]
            analyzed_rev = int(outcome.snapshot.analyzed_revision)
            cur_rev = int(be.objects.overlay_revision)
            if cur_rev != analyzed_rev:
                # Spur B P1-5: overlay advanced while worker ran — discard stale UI result
                # without falsely stamping cur_rev, and schedule a debounced follow-up check.
                self._pending_rescue_rev = None
                if not be.history.has_active_preview:
                    self._schedule_bsp_rescue_refresh(be)
                return
            self._pending_rescue_rev = None
            self._wf.set_last_bsp_rescue_report(
                rescue_report,
                overlay_revision=analyzed_rev,
                backend_id=outcome.snapshot.expected_backend_id,
            )
            self._apply_bsp_rescue_ui(rescue_report)
            if rescue_report.balance_report is not None and self._on_shared_balance_report is not None:
                self._on_shared_balance_report(
                    outcome.snapshot.expected_backend_id,
                    analyzed_rev,
                    rescue_report.balance_report,
                )
            if not outcome.snapshot.silent:
                self._window.statusBar().showMessage(rescue_report.format_banner_summary())
            return

        if isinstance(outcome.snapshot, VmfSanitizerDryRunSnapshot):
            report: VmfSanitizerDryRunReport = outcome.result  # type: ignore[assignment]
            self._wf.set_last_sanitizer_report(report)
            if self._sanitizer_dialog is not None:
                self._sanitizer_dialog.set_report(report)
            self._window.statusBar().showMessage(report.format_summary())
            return

        if isinstance(outcome.snapshot, VmfInstanceInspectSnapshot):
            insp = outcome.result
            extents = getattr(insp, "bounds_half_extents", (96.0, 96.0, 96.0))
            params = getattr(insp, "fixup_params", ())
            if self._structures_dialog is not None and params:
                self._structures_dialog.merge_discovered_fixup_params(params)
            tid = outcome.snapshot.target_instance_id
            if tid:
                existing = next((i for i in self._wf.instances() if i.instance_id == tid), None)
                if existing is not None:
                    self._wf.update_instance(replace(existing, bounds_half_extents=extents))
                    self._sync_views(True)
            self._window.statusBar().showMessage(
                f"Inspected instance VMF: {getattr(insp, 'solid_count', 0)} solids, "
                f"{len(params)} $param(s), extents {extents[0]*2:.0f}×{extents[1]*2:.0f}×{extents[2]*2:.0f} HU."
            )

    @Slot(object)
    def _on_bg_failed(self, failure: VmfIoWorkerFailure) -> None:
        if self._is_closing():
            return
        is_rescue = isinstance(failure.snapshot, VmfBspRescueCheckSnapshot)
        expected_job_id = self._rescue_job_id if is_rescue else self._job_id
        if failure.snapshot.job_id != expected_job_id:
            return
        if is_rescue and failure.snapshot.silent:
            return
        if isinstance(failure.snapshot, VmfSanitizerDryRunSnapshot) and self._sanitizer_dialog is not None:
            self._sanitizer_dialog.set_busy(False, f"Dry-run failed: {failure.message}")
        self._window.statusBar().showMessage(f"VMF workflow task failed: {failure.message}")
        if self._window.isVisible():
            QMessageBox.warning(self._window, "VMF Workflow Error", failure.message)

    @Slot()
    def _on_bg_finished(self) -> None:
        sender = self.sender()
        thread = sender if isinstance(sender, QThread) else self._thread
        if thread is self._thread:
            self._worker = None
            self._thread = None
            self._cancel_event = None
        elif thread is self._rescue_thread:
            self._rescue_worker = None
            self._rescue_thread = None
            self._rescue_cancel_event = None
        else:
            self._retired_threads = [pair for pair in self._retired_threads if pair[0] is not thread]
        if thread is not None:
            self._live_threads[:] = [entry for entry in self._live_threads if entry[0] is not thread]
        if thread is not None and isinstance(thread, QThread) and not thread.isRunning():
            thread.deleteLater()


__all__ = ["VmfWorkflowPresenter"]
