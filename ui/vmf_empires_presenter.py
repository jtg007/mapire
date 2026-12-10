"""Qt presenter coordinator for VMF 4 Empires Map Setup, Minimap/Config Export, Entity I/O & Balance Audit.

Zero ``source.*`` or ``tools.*`` imports. Keeps ``ui/vmf_overlay_presenter.py`` strictly below
its 1,000-line ratchet while routing async minimap/config disk I/O through a cancellable
:class:`ui.vmf_io_worker.VmfSceneIoWorker` off the Qt main thread.
"""

from __future__ import annotations

from threading import Event
from typing import TYPE_CHECKING, Callable

from PySide6.QtCore import QObject, Qt, QThread, Slot
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox

from core.scene import (
    EntityOutputEntry,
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
    drain_vmf_io_thread,
    finalize_vmf_io_thread,
    start_vmf_io_thread,
    stop_vmf_io_thread,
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
        self._last_broken_io_count: int = 0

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
        cancel_vmf_io_worker(self._worker)

    def wait_for_bg(self) -> None:
        drain_vmf_io_thread(lambda: self._thread, on_idle=self._on_bg_finished)

    def shutdown(self) -> None:
        self.cancel_active_bg()
        thread = self._thread
        worker = self._worker
        self._thread = None
        self._worker = None
        self._cancel_event = None
        stop_vmf_io_thread(thread, worker, disconnect_finished=True)

    def connect_signals(self) -> None:
        ep = self._inspector.empires_panel
        ep.empires_params_applied.connect(self.on_params_applied)
        ep.empires_overview_applied.connect(self.on_overview_applied)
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
        self._map_editor.tool_options_bar.vmf_base_building_requested.connect(self.on_quick_place_catalog_entry)
        tool_rail = getattr(self._window, "tool_rail", None)
        if tool_rail is not None and hasattr(tool_rail, "vmf_building_requested"):
            tool_rail.vmf_building_requested.connect(self.on_quick_place_catalog_entry)

    def connect_viewport_3d(self, vp: TerrainViewport3D) -> None:
        vp.tool_options_bar.vmf_base_building_requested.connect(self.on_quick_place_catalog_entry)

    def on_quick_place_catalog_entry(self, entry_id: str) -> None:
        if not self._inspector.catalog_entries:
            self._inspector.set_catalog_entries(self._workspace.vmf_editing.placeable_catalog())
        entry = self._inspector.select_catalog_entry_by_id(entry_id)
        if entry is None:
            return
        self._map_editor.set_tool(EditorTool.PROP)
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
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
        if be is None:
            self._last_broken_io_count = 0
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
        graph = emp.build_io_graph()
        axis = emp.mirror_axis

        self._map_editor.set_vmf_io_overlay(graph, axis)
        self._map_editor.tool_options_bar.vmf_base_options.refresh_backend(be)
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            vp3d.set_vmf_io_overlay(graph, axis, be.surface.bounds)
            vp3d.tool_options_bar.vmf_base_options.refresh_backend(be)

        if refresh_panel:
            self._inspector.empires_panel.set_map_setup(emp.read_map_setup())
            self._inspector.empires_panel.set_mirror_axis(axis)
            self._inspector.empires_panel.set_balance_report(emp.audit_spawns_and_balance())
            sel = self._workspace.scene_controller.selected_object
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

    def on_params_applied(self, params: object) -> None:
        if not isinstance(params, VmfEmpiresParams):
            return
        if self._empires.apply_empires_params(params):
            self._sync_views(True)
            self._window.statusBar().showMessage(
                f"Updated emp_info_params (Tickets BE={params.be_tickets}/NF={params.nf_tickets}, "
                f"Res BE={params.be_resources}/NF={params.nf_resources} · Ctrl+Z to undo)"
            )

    def on_overview_applied(self, overview: object) -> None:
        if not isinstance(overview, VmfEmpiresOverviewSpec):
            return
        if self._empires.apply_empires_overview(overview):
            self._sync_views(True)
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
            prev = self._thread
            prev_worker = self._worker
            self.cancel_active_bg()
            self._thread = None
            self._worker = None
            self._cancel_event = None
            stop_vmf_io_thread(prev, prev_worker, disconnect_finished=True)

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
        self._cancel_event = snap.cancel_event
        self._inspector.empires_panel.set_export_busy(True, "Exporting minimap (.vtf/.txt) & map config (.cfg)…")
        self._window.statusBar().showMessage("Exporting Empires minimap & map config off-main-thread…")
        thread, worker = start_vmf_io_thread(
            snap,
            on_succeeded=self._on_bg_succeeded,
            on_failed=self._on_bg_failed,
            on_finished=self._on_bg_finished,
        )
        self._worker = worker
        self._thread = thread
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
        if thread is None or thread is self._thread:
            self._worker = None
            self._thread = None
            self._cancel_event = None
        finalize_vmf_io_thread(thread)

    # ------------------------------------------------------------------ 4c: Entity I/O Slots

    def on_io_scope_changed(self, scope: str) -> None:
        self._empires.set_io_overlay_scope(scope)  # type: ignore[arg-type]
        self.sync_scene_and_overlays(refresh_panel=False)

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

    def on_run_balance_audit(self) -> None:
        rep = self._empires.audit_spawns_and_balance()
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

    def on_mirror_axis_changed(self, axis: object) -> None:
        if not isinstance(axis, VmfMirrorAxis):
            return
        self._empires.set_mirror_axis(axis)
        self.sync_scene_and_overlays(refresh_panel=False)
        if axis.enabled:
            self._window.statusBar().showMessage(
                f"Mirror placement enabled ({axis.mode} around {axis.center_x:.0f}, {axis.center_y:.0f})"
            )

    def on_auto_detect_mirror_axis(self) -> None:
        axis = self._empires.auto_detect_mirror_axis()
        if axis is not None:
            self._inspector.empires_panel.set_mirror_axis(axis)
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


__all__ = ["VmfEmpiresPresenter"]
