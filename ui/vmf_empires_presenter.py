"""Qt presenter coordinator for VMF 4 Empires Map Setup, Minimap/Config Export, Entity I/O & Balance Audit.

Zero ``source.*`` or ``tools.*`` imports. Keeps ``ui/vmf_overlay_presenter.py`` strictly below
its 1,000-line ratchet while routing async minimap/config disk I/O through a cancellable
:class:`ui.vmf_io_worker.VmfSceneIoWorker` off the Qt main thread.
"""

from __future__ import annotations

from dataclasses import replace
from threading import Event
from typing import TYPE_CHECKING, Callable

from PySide6.QtCore import QObject, Qt, QThread, Slot
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox

from core import SymmetryMode
from core.scene import (
    EntityOutputEntry,
    VmfBalanceAuditReport,
    VmfEmpiresOverviewSpec,
    VmfEmpiresParams,
    VmfIoGraph,
    VmfMirrorAxis,
)

from .tools import EditorTool
from .vmf_empires_service import IoOverlayScope, VmfMinimapConfigExportSnapshot
from .vmf_io_worker import (
    VmfIoWorkerFailure,
    VmfIoWorkerOutcome,
    VmfSceneIoWorker,
    cancel_vmf_io_worker,
)
from .vmf_topdown_renderer import capture_vmf_topdown_rgb
from .workspace_coordinator import WorkspaceCoordinator

if TYPE_CHECKING:
    from .map_editor import MapEditor
    from .viewport_3d import TerrainViewport3D
    from .vmf_inspector_panel import VmfInspectorPanel


class VmfEmpiresPresenter(QObject):
    """Qt coordinator for VMF 4a–4d Empires gameplay, I/O overlays, and balance tools."""

    def __init__(
        self,
        window: QMainWindow,
        workspace: WorkspaceCoordinator,
        *,
        inspector: VmfInspectorPanel,
        map_editor: MapEditor,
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
        self._map_editor = map_editor
        self._get_viewport_3d = get_viewport_3d
        self._sync_views = sync_views
        self._focus_object = focus_object
        self._focus_position = focus_position
        self._is_closing = is_closing

        self._job_id: int = 0
        self._thread: QThread | None = None
        self._worker: VmfSceneIoWorker | None = None
        self._cancel_event: Event | None = None
        self._retired_threads: list[tuple[QThread, VmfSceneIoWorker | None]] = []
        self._live_threads: list[tuple[QThread, VmfSceneIoWorker, Event]] = []
        self._last_broken_io_count: int = 0
        self._last_io_overlay_key: tuple[object, ...] | None = None
        self._last_io_graph: VmfIoGraph | None = None
        self._last_balance_key: tuple[int, int] | None = None
        self._last_balance_report: VmfBalanceAuditReport | None = None
        self._last_synced_backend_id: int = 0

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
    def _empires(self):
        return self._workspace.vmf_editing.empires

    @property
    def export_running(self) -> bool:
        return self._thread is not None

    def cancel_active_bg(self) -> None:
        self._job_id += 1
        if self._cancel_event is not None:
            self._cancel_event.set()
        if self._worker is not None:
            self._worker.cancel()

    def wait_for_bg(self) -> None:
        while self._thread is not None or self._retired_threads:
            if self._thread is not None and isinstance(self._thread, QThread):
                self._thread.wait()
            elif self._retired_threads:
                th, _wk = self._retired_threads[0]
                if isinstance(th, QThread) and th.isRunning():
                    th.wait()
                if self._retired_threads and self._retired_threads[0][0] is th and not th.isRunning():
                    self._retired_threads.pop(0)
                    th.deleteLater()
            QApplication.processEvents()

    def shutdown(self) -> None:
        self.on_io_pick_toggled(False)
        self.cancel_active_bg()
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

    def connect_signals(self) -> None:
        ep = self._inspector.empires_panel
        ep.empires_params_changed.connect(self.on_params_changed)
        ep.empires_overview_changed.connect(self.on_overview_changed)
        ep.auto_fit_overview_requested.connect(self.on_auto_fit_overview)
        ep.export_minimap_config_requested.connect(self.on_export_minimap_and_config)
        ep.balance_audit_requested.connect(self.on_run_balance_audit)
        ep.unstick_spawns_requested.connect(self.on_unstick_spawns)
        ep.mirror_axis_changed.connect(self.on_mirror_axis_changed)
        ep.auto_detect_mirror_axis_requested.connect(self.on_auto_detect_mirror_axis)
        ep.mirror_selected_requested.connect(self.on_mirror_selected)
        ep.focus_object_requested.connect(self._focus_object)
        ep.focus_position_requested.connect(self._focus_position)

        io = self._inspector.io_editor
        io.scope_changed.connect(self.on_io_scope_changed)
        io.output_added.connect(self.on_output_added)
        io.output_updated.connect(self.on_output_updated)
        io.output_removed.connect(self.on_output_removed)
        io.output_restored.connect(self.on_output_restored)
        io.focus_object_requested.connect(self._focus_object)
        io.target_pick_toggled.connect(self.on_io_pick_toggled)
        self._map_editor.vmf_io_target_picked.connect(self.on_io_target_picked)
        self._map_editor.vmf_io_pick_cancelled.connect(self._on_io_pick_cancelled)
        self._map_editor.vmf_base_requested.connect(self.on_base_2d)
        self._map_editor.vmf_resource_requested.connect(self.on_resource_2d)
        self._map_editor.vmf_mirror_requested.connect(self.on_mirror_selected)
        tool_rail = getattr(self._window, "tool_rail", None)
        if tool_rail is not None and hasattr(tool_rail, "vmf_building_requested"):
            tool_rail.vmf_building_requested.connect(self.on_quick_place_catalog_entry)

    def connect_viewport_3d(self, vp: TerrainViewport3D) -> None:
        vp.vmf_base_requested.connect(self.on_base_3d)
        vp.vmf_resource_requested.connect(self.on_resource_3d)
        vp.selection_3d.vmf_mirror_requested.connect(self.on_mirror_selected)
        vp.vmf_io_target_picked.connect(self.on_io_target_picked)
        vp.vmf_io_pick_cancelled.connect(self._on_io_pick_cancelled)
        vp.set_vmf_io_pick_mode(self._empires.io_pick_active)

    def on_quick_place_catalog_entry(self, entry_id: str) -> None:
        if not self._inspector.catalog_entries:
            self._inspector.set_catalog_entries(self._workspace.vmf_editing.placeable_catalog())
        entry = self._inspector.select_catalog_entry_by_id(entry_id)
        if entry is None:
            return
        self._map_editor.tool_options_bar.vmf_options_strip.select_catalog_entry(entry)
        self._map_editor.set_tool(EditorTool.PROP)
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            vp3d.tool_options_bar.vmf_options_strip.select_catalog_entry(entry)
            vp3d.set_tool(EditorTool.PROP, emit=False)
        tool_rail = getattr(self._window, "tool_rail", None)
        if tool_rail is not None and hasattr(tool_rail, "set_active_vmf_building"):
            tool_rail.set_active_vmf_building(entry_id)
        self._window.statusBar().showMessage(
            f"Selected {entry.label} — click in 2D or 3D to place (Ctrl+Z undoes)."
        )

    # ------------------------------------------------------------------ Live View & Panel Synchronization

    def sync_scene_and_overlays(self, *, refresh_panel: bool = True) -> None:
        be = self._workspace.scene_controller.vmf_backend
        tool_rail = getattr(self._window, "tool_rail", None)
        if tool_rail is not None and hasattr(tool_rail, "set_vmf_mode"):
            tool_rail.set_vmf_mode(be is not None)
        be_id = id(be) if be is not None else 0
        if be_id != self._last_synced_backend_id:
            self._last_synced_backend_id = be_id
            self._last_broken_io_count = 0
            self._last_io_overlay_key = None
            self._last_io_graph = None
            self._last_balance_key = None
            self._last_balance_report = None
            if self._empires.io_pick_active:
                self.on_io_pick_toggled(False)
            if be is not None and refresh_panel:
                self._inspector.empires_panel.set_balance_report(None)
        if be is None:
            self._map_editor.set_vmf_io_overlay(None, None)
            vp3d = self._get_viewport_3d()
            if vp3d is not None:
                vp3d.set_vmf_io_overlay(None, None, None)
            if refresh_panel:
                self._inspector.empires_panel.set_map_setup(None)
                self._inspector.empires_panel.set_balance_report(None)
                empty_graph = VmfIoGraph(links=(), broken_outputs=(), all_targetnames=(), total_output_count=0)
                self._inspector.io_editor.set_io_state(None, (), (), empty_graph)
            return

        emp = self._empires
        sc = self._workspace.scene_controller
        axis = emp.mirror_axis
        dom = getattr(be, "overlay_domain_revisions", None)
        io_rev = int(dom.io_topology) if dom is not None else int(be.objects.overlay_revision)
        vp3d = self._get_viewport_3d()
        io_key = (
            id(be),
            io_rev,
            int(be.objects.overlay_revision),
            emp.io_overlay_scope,
            sc.selected_object_ids,
            axis,
            id(vp3d) if vp3d is not None else 0,
        )
        if self._last_io_overlay_key != io_key or self._last_io_graph is None:
            graph = emp.build_io_graph()
            self._last_io_graph = graph
            self._last_io_overlay_key = io_key
            self._map_editor.set_vmf_io_overlay(graph, axis)
            self._map_editor.tool_options_bar.vmf_base_options.refresh_backend(be)
            if vp3d is not None:
                vp3d.set_vmf_io_overlay(graph, axis, be.surface.bounds)
                vp3d.tool_options_bar.vmf_base_options.refresh_backend(be)
        else:
            graph = self._last_io_graph

        if refresh_panel:
            self._inspector.empires_panel.set_map_setup(emp.read_map_setup())
            self._inspector.empires_panel.set_mirror_axis(axis)
            bal_key = (id(be), int(be.objects.overlay_revision))
            if self._last_balance_key != bal_key:
                shared = self._workspace.vmf_editing.workflow.cached_balance_report_for(
                    bal_key[0], bal_key[1]
                )
                if shared is not None:
                    self._last_balance_key = bal_key
                    self._last_balance_report = shared
                    self._inspector.empires_panel.set_balance_report(shared)
                elif self._last_balance_key is not None and self._last_balance_key[0] != bal_key[0]:
                    self._last_balance_key = None
                    self._last_balance_report = None
                    self._inspector.empires_panel.set_balance_report(None)
            sel = self._workspace.scene_controller.selected_object
            if sel is None:
                from core.brush_entities import brush_entity_to_virtual_scene_object
                from .brush_entity_studio_ops import selected_brush_entity_for_window

                bent = selected_brush_entity_for_window(self._window)
                if bent is not None:
                    members = [b for b in be.overlay.convex_brushes if b.brush_entity_id == bent.brush_entity_id]
                    sel = brush_entity_to_virtual_scene_object(bent, members)
            outgoing = emp.resolve_connections(sel.object_id, include_removed=True) if sel is not None else ()
            incoming = emp.resolve_incoming(sel.object_id) if sel is not None else ()
            self._inspector.io_editor.set_scope(emp.io_overlay_scope)
            self._inspector.io_editor.set_io_state(sel, outgoing, incoming, graph)
            if graph.broken_count > self._last_broken_io_count:
                self._window.statusBar().showMessage(
                    f"Warning: {graph.broken_count} broken entity I/O targetname reference(s) detected "
                    "(see Entity I/O panel)."
                )
            self._last_broken_io_count = graph.broken_count

    # ------------------------------------------------------------------ 4a: Map Setup & Async Minimap Export

    def on_params_changed(self, params: object, record_history: bool = True) -> None:
        if not isinstance(params, VmfEmpiresParams):
            return
        if self._empires.apply_empires_params(params, record_history=bool(record_history)):
            self._sync_views(bool(record_history))
            if record_history:
                self._window.statusBar().showMessage(
                    f"Updated emp_info_params (Tickets BE={params.be_tickets}/NF={params.nf_tickets}, "
                    f"Res BE={params.be_resources}/NF={params.nf_resources} · Ctrl+Z to undo)"
                )

    def on_overview_changed(self, overview: object, record_history: bool = True) -> None:
        if not isinstance(overview, VmfEmpiresOverviewSpec):
            return
        if self._empires.apply_empires_overview(overview, record_history=bool(record_history)):
            self._sync_views(bool(record_history))
            if record_history:
                self._window.statusBar().showMessage(
                    f"Updated emp_info_map_overview (scale={overview.scale:g} · Ctrl+Z to undo)"
                )

    def on_auto_fit_overview(self) -> None:
        ov = self._empires.auto_fit_overview()
        if ov is not None:
            self._sync_views(True)
            self._window.statusBar().showMessage(
                f"Auto-fitted overview bounds X[{ov.min_bounds_x:.0f}..{ov.max_bounds_x:.0f}] "
                f"Y[{ov.max_bounds_y:.0f}..{ov.min_bounds_y:.0f}], scale={ov.scale:g}"
            )

    def on_export_minimap_and_config(self, map_name: str, also_deploy: bool) -> bool:
        if self._is_closing() or not self._workspace.session.is_vmf_overlay_mode:
            return False
        if self._thread is not None:
            prev_thread = self._thread
            prev_worker = self._worker
            if self._cancel_event is not None:
                self._cancel_event.set()
            if prev_worker is not None:
                prev_worker.cancel()
            if prev_thread.isRunning():
                self._retired_threads.append((prev_thread, prev_worker))
            else:
                prev_thread.deleteLater()
            self._thread = None
            self._worker = None
            self._cancel_event = None

        self._job_id += 1
        topdown_rgb = capture_vmf_topdown_rgb(
            getattr(self._map_editor, "_scene_topdown_renderer", None),
            self._workspace.scene_controller.vmf_backend,
            self._workspace.session.vmf_preview_package,
            show_props=True,
        )
        snap = self._empires.capture_minimap_config_export_snapshot(
            job_id=self._job_id,
            map_name=map_name,
            also_deploy_to_game_dir=also_deploy,
            topdown_rgb=topdown_rgb,
            cancel_event=Event(),
        )
        worker = VmfSceneIoWorker(snap)
        thread = QThread()
        worker.moveToThread(thread)
        worker.succeeded.connect(self._on_bg_succeeded, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._on_bg_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._on_bg_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run, Qt.ConnectionType.QueuedConnection)
        self._live_threads.append((thread, worker, snap.cancel_event))

        self._cancel_event = snap.cancel_event
        self._worker = worker
        self._thread = thread
        self._inspector.empires_panel.set_export_busy(True, "Exporting minimap (.vtf/.txt) & map config (.cfg)…")
        self._window.statusBar().showMessage("Exporting Empires minimap & map config off-main-thread…")
        thread.start()
        return True

    @Slot(object)
    def _on_bg_succeeded(self, outcome: VmfIoWorkerOutcome) -> None:
        if self._is_closing() or outcome.snapshot.job_id != self._job_id:
            return
        if isinstance(outcome.snapshot, VmfMinimapConfigExportSnapshot):
            res = outcome.result
            msg = getattr(res, "status_message", "Exported Empires minimap & map config.")
            self._inspector.empires_panel.set_export_busy(False, msg)
            self._window.statusBar().showMessage(msg)

    @Slot(object)
    def _on_bg_failed(self, failure: VmfIoWorkerFailure) -> None:
        if self._is_closing() or failure.snapshot.job_id != self._job_id:
            return
        self._inspector.empires_panel.set_export_busy(False, f"Export failed: {failure.message}")
        self._window.statusBar().showMessage(f"Minimap/config export failed: {failure.message}")
        if self._window.isVisible():
            QMessageBox.warning(self._window, "Minimap & Config Export Error", failure.message)

    @Slot()
    def _on_bg_finished(self) -> None:
        sender = self.sender()
        thread = sender if isinstance(sender, QThread) else self._thread
        if thread is self._thread:
            self._worker = None
            self._thread = None
            self._cancel_event = None
        else:
            self._retired_threads = [pair for pair in self._retired_threads if pair[0] is not thread]
        if thread is not None:
            self._live_threads[:] = [entry for entry in self._live_threads if entry[0] is not thread]
        if thread is not None and isinstance(thread, QThread) and not thread.isRunning():
            thread.deleteLater()

    # ------------------------------------------------------------------ 4c: Entity I/O Slots

    def on_io_scope_changed(self, scope: str) -> None:
        self._empires.set_io_overlay_scope(scope)  # type: ignore[arg-type]
        self.sync_scene_and_overlays(refresh_panel=False)

    def _on_io_pick_cancelled(self) -> None:
        self.on_io_pick_toggled(False)

    def on_io_pick_toggled(self, active: bool) -> None:
        enabled = bool(active) and self._workspace.scene_controller.vmf_backend is not None
        self._empires.set_io_pick_active(enabled)
        self._inspector.io_editor.set_target_pick_active(enabled)
        self._map_editor.set_vmf_io_pick_mode(enabled)
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            vp3d.set_vmf_io_pick_mode(enabled)
        if enabled:
            self._window.statusBar().showMessage(
                "Entity I/O Pipette active — click any entity in 2D or 3D to pick its targetname (Esc to cancel)."
            )

    def on_io_target_picked(self, object_id: str) -> None:
        auto_name = self._inspector.io_editor.auto_name_unnamed_target
        res = self._empires.pick_io_target(object_id, auto_assign_targetname=auto_name)
        self._inspector.io_editor.set_target_pick_active(False)
        self._map_editor.set_vmf_io_pick_mode(False)
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            vp3d.set_vmf_io_pick_mode(False)
        if res is None:
            return
        if res.auto_named:
            self._sync_views(True)
        self._inspector.io_editor.apply_picked_target(res)
        first_in = res.suggested_inputs[0] if res.suggested_inputs else "Trigger"
        if res.auto_named:
            self._window.statusBar().showMessage(
                f"I/O Pipette: auto-named {res.classname} as '{res.targetname}' (Ctrl+Z to undo) · suggested input: {first_in}"
            )
        elif res.targetname:
            self._window.statusBar().showMessage(
                f"I/O Pipette: picked '{res.targetname}' ({res.classname}) · suggested input: {first_in}"
            )
        else:
            self._window.statusBar().showMessage(
                f"I/O Pipette: {res.classname} has no targetname (enable Auto-name to assign one automatically)."
            )

    def on_output_added(self, object_id: str, entry: object) -> None:
        if not isinstance(entry, EntityOutputEntry):
            return
        if self._empires.add_entity_output(object_id, entry):
            self._sync_views(True)
            self._window.statusBar().showMessage(
                f"Added I/O output {entry.output} → {entry.target}.{entry.input_name} (Ctrl+Z to undo)"
            )

    def on_output_updated(
        self, object_id: str, entry: object, base_index: object, ov_eid: str, added_index: object
    ) -> None:
        if not isinstance(entry, EntityOutputEntry):
            return
        bidx = int(base_index) if isinstance(base_index, int) else None
        aidx = int(added_index) if isinstance(added_index, int) else None
        if self._empires.update_entity_output(
            object_id, entry, base_index=bidx, override_entry_id=ov_eid, added_index=aidx
        ):
            self._sync_views(True)
            self._window.statusBar().showMessage(
                f"Updated I/O output {entry.output} → {entry.target}.{entry.input_name} (Ctrl+Z to undo)"
            )

    def on_output_removed(self, object_id: str, base_index: object, ov_eid: str, added_index: object) -> None:
        bidx = int(base_index) if isinstance(base_index, int) else None
        aidx = int(added_index) if isinstance(added_index, int) else None
        if self._empires.remove_entity_output(
            object_id, base_index=bidx, override_entry_id=ov_eid, added_index=aidx
        ):
            self._sync_views(True)
            self._window.statusBar().showMessage("Removed entity I/O output non-destructively (Ctrl+Z to undo)")

    def on_output_restored(self, object_id: str, base_index: int) -> None:
        if self._empires.restore_base_output(object_id, base_index):
            self._sync_views(True)
            self._window.statusBar().showMessage("Restored base entity I/O output (Ctrl+Z to undo)")

    # ------------------------------------------------------------------ 4d: Balance Audit & Mirror Axis Slots

    def apply_shared_balance_report(
        self,
        backend_id: int,
        overlay_revision: int,
        report: VmfBalanceAuditReport,
    ) -> None:
        """Accept a shared BalanceAuditReport produced off-main-thread by the BSP-Rescue worker."""
        be = self._workspace.scene_controller.vmf_backend
        if be is None or id(be) != int(backend_id):
            return
        if int(be.objects.overlay_revision) != int(overlay_revision):
            return
        self._last_balance_key = (int(backend_id), int(overlay_revision))
        self._last_balance_report = report
        self._inspector.empires_panel.set_balance_report(report)

    def on_run_balance_audit(self) -> None:
        be = self._workspace.scene_controller.vmf_backend
        if be is None:
            self._inspector.empires_panel.set_balance_report(None)
            return
        bal_key = (id(be), int(be.objects.overlay_revision))
        if self._last_balance_key == bal_key and self._last_balance_report is not None:
            rep = self._last_balance_report
        else:
            shared = self._workspace.vmf_editing.workflow.cached_balance_report_for(bal_key[0], bal_key[1])
            rep = shared if shared is not None else self._empires.audit_spawns_and_balance()
            if rep is not None:
                self._last_balance_key = bal_key
                self._last_balance_report = rep
        self._inspector.empires_panel.set_balance_report(rep)
        if rep is not None:
            self._window.statusBar().showMessage(rep.format_summary())

    def on_unstick_spawns(self) -> None:
        fixed = self._empires.unstick_spawns()
        if fixed > 0:
            self._sync_views(True)
            self._window.statusBar().showMessage(
                f"Auto-unstuck {fixed} team spawn(s) to ground + 8 HU (Ctrl+Z to undo)"
            )

    def _sync_header_sym_button_from_axis(self, axis: VmfMirrorAxis) -> None:
        if not axis.enabled:
            sym_mode = SymmetryMode.OFF
        elif axis.mode == "mirror_x":
            sym_mode = SymmetryMode.MIRROR_X
        elif axis.mode == "mirror_y":
            sym_mode = SymmetryMode.MIRROR_Y
        else:
            sym_mode = SymmetryMode.POINT_180
        self._map_editor.set_symmetry_mode(sym_mode)
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            vp3d.set_symmetry_mode(sym_mode, emit=False)

    def on_header_symmetry_mode_changed(self, mode: SymmetryMode) -> None:
        """Couple top header Sym button directly to VmfMirrorAxis in VMF mode."""
        cur = self._empires.mirror_axis
        be = self._workspace.scene_controller.vmf_backend
        cx, cy = cur.center_x, cur.center_y
        if be is not None and abs(cx) < 1e-6 and abs(cy) < 1e-6:
            cx, cy = float(be.surface.bounds.center_x), float(be.surface.bounds.center_y)
        if mode is SymmetryMode.OFF:
            axis = replace(cur, center_x=cx, center_y=cy, enabled=False)
        elif mode is SymmetryMode.MIRROR_X:
            axis = replace(cur, mode="mirror_x", center_x=cx, center_y=cy, enabled=True)
        elif mode is SymmetryMode.MIRROR_Y:
            axis = replace(cur, mode="mirror_y", center_x=cx, center_y=cy, enabled=True)
        else:
            axis = replace(cur, mode="rotate_180", center_x=cx, center_y=cy, enabled=True)
        self._empires.set_mirror_axis(axis)
        self._inspector.empires_panel.set_mirror_axis(axis)
        self.sync_scene_and_overlays(refresh_panel=False)
        self._window.statusBar().showMessage(
            f"VMF Symmetry: {axis.mode} around ({axis.center_x:.0f}, {axis.center_y:.0f})"
            if axis.enabled
            else "VMF Symmetry: Off"
        )

    def on_mirror_axis_changed(self, axis: object) -> None:
        if not isinstance(axis, VmfMirrorAxis):
            return
        self._empires.set_mirror_axis(axis)
        self._sync_header_sym_button_from_axis(axis)
        self.sync_scene_and_overlays(refresh_panel=False)
        if axis.enabled:
            self._window.statusBar().showMessage(
                f"Mirror placement enabled ({axis.mode} around {axis.center_x:.0f}, {axis.center_y:.0f})"
            )

    def on_auto_detect_mirror_axis(self) -> None:
        axis = self._empires.auto_detect_mirror_axis()
        if axis is not None:
            self._inspector.empires_panel.set_mirror_axis(axis)
            self._sync_header_sym_button_from_axis(axis)
            self.sync_scene_and_overlays(refresh_panel=False)
            self._window.statusBar().showMessage(
                f"Auto-detected symmetry axis: {axis.mode} at ({axis.center_x:.0f}, {axis.center_y:.0f}, {axis.angle_deg:.1f}°)"
            )

    def on_mirror_selected(self) -> None:
        created = self._empires.mirror_selected_objects()
        if created:
            self._sync_views(True)
            self._window.statusBar().showMessage(
                f"Mirrored {len(created)} entity/entities across symmetry axis (Ctrl+Z to undo)"
            )
        else:
            self._window.statusBar().showMessage("Select one or more entities to mirror across the symmetry axis.")

    on_mirror_selection = on_mirror_selected

    def on_base_2d(self, faction: str, x: float, y: float) -> None:
        obj = self._workspace.vmf_editing.place_commander(faction, x, y)
        if obj is not None:
            self._sync_views(True)
            self._window.statusBar().showMessage(
                f"Placed/moved {faction} commander ({obj.classname}) to "
                f"({obj.origin[0]:.0f}, {obj.origin[1]:.0f}, {obj.origin[2]:.0f})"
            )

    def on_base_3d(self, faction: str, x: float, y: float, z: float) -> None:
        obj = self._workspace.vmf_editing.place_commander(faction, x, y, z=z)
        if obj is not None:
            self._sync_views(True)
            self._window.statusBar().showMessage(
                f"Placed/moved {faction} commander ({obj.classname}) on 3D mesh"
            )

    def on_resource_2d(self, x: float, y: float) -> None:
        pair = self._workspace.vmf_editing.add_resource_node(x, y)
        if pair is not None:
            self._sync_views(True)
            self._window.statusBar().showMessage(
                f"Added Empires resource node ({pair[0].object_id} + {pair[1].object_id})"
            )

    def on_resource_3d(self, x: float, y: float, z: float) -> None:
        pair = self._workspace.vmf_editing.add_resource_node(x, y, z=z)
        if pair is not None:
            self._sync_views(True)
            self._window.statusBar().showMessage(
                f"Added Empires resource node on 3D mesh ({pair[0].object_id} + {pair[1].object_id})"
            )


__all__ = ["VmfEmpiresPresenter"]
