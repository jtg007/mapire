"""Qt view presenter for non-destructive Source VMF overlay inspection and editing (Stage 6c).

Routes Qt dialogs, inspector controls, and 2D/3D viewport signals cleanly to
:class:`ui.workspace_coordinator.WorkspaceCoordinator` and
:class:`ui.editor_session.EditorSession` without holding domain/preview side
caches or importing ``source.*`` directly.
"""

from __future__ import annotations

from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Any, Callable

from PySide6.QtCore import QObject, Qt, QThread, Slot
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QMainWindow, QMessageBox,
    QScrollArea, QStackedWidget, QTabWidget, QWidget,
)

from core.scene import ProceduralZone, has_displacement_alpha_deltas

from .bsp_import_dialog import prompt_bsp_import_dialog, prompt_open_source_map_path
from .prop_picker_dialog import PropPickerDialog
from .tools import EditorTool
from .vmf_empires_presenter import VmfEmpiresPresenter
from .vmf_io_worker import (
    VmfIoWorkerFailure, VmfIoWorkerOutcome, VmfSceneIoWorker,
    cancel_vmf_io_worker, drain_vmf_io_thread, finalize_vmf_io_thread, start_vmf_io_thread, stop_vmf_io_thread,
)
from .vmf_optimization_presenter import VmfOptimizationPresenter
from .vmf_tools_presenter import VmfToolsPresenter
from .vmf_workflow_presenter import VmfWorkflowPresenter
from .vmf_workflow_service import BspSceneImportSnapshot
from .workspace_coordinator import WorkspaceCoordinator
from .workspace_io_snapshots import VmfSceneExportSnapshot, VmfSceneLoadSnapshot, WorkspaceAsyncIoGateway

if TYPE_CHECKING:
    from .map_editor import MapEditor
    from .minimap_dock import MinimapPanel
    from .viewport_3d import TerrainViewport3D
    from .vmf_inspector_panel import VmfInspectorPanel


class VmfOverlayViewPresenter(QObject):
    """Stateless Qt view coordinator binding VMF overlay UI controls to ``WorkspaceCoordinator``."""

    def __init__(
        self, window: QMainWindow, workspace: WorkspaceCoordinator, *, product_name: str,
        actions: dict[str, QAction], map_editor: MapEditor, map_stack: QStackedWidget,
        workflow_tabs: QTabWidget, vmf_inspector_panel: VmfInspectorPanel,
        get_viewport_3d: Callable[[], TerrainViewport3D | None], sync_viewport_3d_scene: Callable[[], None],
        refresh_window: Callable[[], None], refresh_tool_banner: Callable[[], None],
        cancel_appearance: Callable[[], None], compile_vmf_scene: Callable[[], None],
        minimap_panel: MinimapPanel | None = None,
        cancel_terrain_generation: Callable[[], None] = lambda: None,
        is_closing: Callable[[], bool] = lambda: False,
    ) -> None:
        super().__init__(window)
        self._window = window
        self._workspace = workspace
        self._product_name = product_name
        self._actions = actions
        self._map_editor = map_editor
        self._map_stack = map_stack
        self._workflow_tabs = workflow_tabs
        self._inspector = vmf_inspector_panel
        self._minimap_panel = minimap_panel
        self._get_viewport_3d = get_viewport_3d
        self._sync_viewport_3d_scene = sync_viewport_3d_scene
        self._refresh_window = refresh_window
        self._refresh_tool_banner = refresh_tool_banner
        self._cancel_appearance = cancel_appearance
        self._compile_vmf_scene = compile_vmf_scene
        self._cancel_terrain_generation = cancel_terrain_generation
        self._is_closing = is_closing
        self._vmf_tab_widget: QWidget | None = None

        self._io_job_id: int = 0
        self._io_busy_kind: str | None = None
        self._io_thread: QThread | None = None
        self._io_worker: VmfSceneIoWorker | None = None
        self._io_cancel_event: Event | None = None
        self._tools_presenter = VmfToolsPresenter(
            window, workspace, inspector=vmf_inspector_panel, get_viewport_3d=get_viewport_3d,
            sync_views=lambda refresh_panel: self.sync_views(refresh_panel=refresh_panel),
            focus_object=self.on_focus_object, focus_position=self.on_focus_position, is_closing=is_closing,
        )
        self._empires_presenter = VmfEmpiresPresenter(
            window, workspace, inspector=vmf_inspector_panel, map_editor=map_editor,
            get_viewport_3d=get_viewport_3d, sync_views=lambda refresh_panel: self.sync_views(refresh_panel=refresh_panel),
            focus_object=self.on_focus_object, focus_position=self.on_focus_position, is_closing=is_closing,
        )
        self._opt_presenter = VmfOptimizationPresenter(
            window, workspace, inspector=vmf_inspector_panel, map_editor=map_editor,
            get_viewport_3d=get_viewport_3d, sync_views=lambda refresh_panel: self.sync_views(refresh_panel=refresh_panel),
            focus_position=self.on_focus_position, is_closing=is_closing,
        )
        self._workflow_presenter = VmfWorkflowPresenter(
            window, workspace, inspector=vmf_inspector_panel, map_editor=map_editor,
            get_viewport_3d=get_viewport_3d, sync_views=lambda refresh_panel: self.sync_views(refresh_panel=refresh_panel),
            focus_position=self.on_focus_position, is_closing=is_closing,
        )

    @property
    def tools_presenter(self) -> VmfToolsPresenter:
        return self._tools_presenter

    @property
    def empires_presenter(self) -> VmfEmpiresPresenter:
        return self._empires_presenter

    @property
    def optimization_presenter(self) -> VmfOptimizationPresenter:
        return self._opt_presenter

    @property
    def workflow_presenter(self) -> VmfWorkflowPresenter:
        return self._workflow_presenter

    def on_compile_leak_detected(self, lin_path: Path, vbsp_log: str) -> None:
        self._tools_presenter.on_compile_leak_detected(lin_path, vbsp_log)

    def connect_signals(self) -> None:
        """Wire ``VmfInspectorPanel`` and 2D ``MapEditor`` VMF signals."""

        p = self._inspector
        if not p.catalog_entries:
            p.set_catalog_entries(self._workspace.vmf_editing.placeable_catalog())
        p.inspection_layers_changed.connect(self.on_inspection_layers_changed)
        p.save_sidecar_requested.connect(self.save_sidecar_dialog)
        p.load_sidecar_requested.connect(self.load_sidecar_dialog)
        p.export_vmf_requested.connect(self.export_vmf_scene_dialog)
        p.compile_vmf_requested.connect(self._compile_vmf_scene)
        p.close_vmf_requested.connect(self.close_vmf_scene)
        p.entity_transform_applied.connect(self.on_entity_transform_applied)
        p.entity_kv_applied.connect(self.on_entity_kv_applied)
        p.entity_kv_reset_requested.connect(self.on_entity_kv_reset)
        p.entity_delete_requested.connect(self.on_object_delete)
        p.entity_restore_requested.connect(self.on_object_restore)
        p.objects_selection_changed.connect(self.on_objects_selected)
        p.focus_object_requested.connect(self.on_focus_object)
        p.focus_position_requested.connect(self.on_focus_position)
        p.select_same_model_requested.connect(lambda: self.on_select_matching("model"))
        p.select_same_class_requested.connect(lambda: self.on_select_matching("classname"))
        p.duplicate_selected_requested.connect(self.on_duplicate_selected)
        p.delete_selected_batch_requested.connect(self.on_delete_selected_batch)
        p.randomize_yaw_batch_requested.connect(self.on_randomize_yaw_batch)
        p.snap_ground_batch_requested.connect(self.on_snap_ground_batch)
        p.align_normal_batch_requested.connect(self.on_align_normal_batch)
        p.swap_model_batch_requested.connect(self.on_swap_model_batch)
        p.browse_swap_model_requested.connect(self.browse_3d_swap_model)
        p.batch_kv_requested.connect(self.on_batch_kv_applied)
        p.place_catalog_mode_requested.connect(self.on_place_mode_requested)
        p.browse_3d_models_requested.connect(self.browse_3d_prop_model)
        p.auto_slope_alpha_requested.connect(self.on_auto_slope_alpha)
        p.draw_zone_requested.connect(self.on_draw_zone_requested)
        p.create_center_zone_requested.connect(self.on_create_center_zone)
        p.zone_upserted.connect(self.on_zone_upserted)
        p.zone_delete_requested.connect(self.on_zone_deleted)
        p.clear_sculpts_requested.connect(self.on_clear_sculpts)
        self._tools_presenter.connect_signals()
        self._empires_presenter.connect_signals()
        self._opt_presenter.connect_signals()
        self._workflow_presenter.connect_signals()

        ed = self._map_editor
        ed.vmf_object_selected.connect(self.on_object_selected)
        ed.vmf_object_toggled.connect(self.on_object_toggled)
        ed.vmf_objects_selected.connect(self.on_objects_selected)
        ed.vmf_object_moved.connect(self.on_object_moved_2d)
        ed.vmf_place_requested.connect(self.on_place_2d)
        ed.vmf_object_delete_requested.connect(self.on_object_delete)
        ed.vmf_objects_delete_requested.connect(self.on_objects_delete)
        ed.vmf_duplicate_requested.connect(self.on_duplicate_selected)
        ed.vmf_zone_polygon_drawn.connect(self.on_zone_polygon_drawn)
        ed.vmf_sculpt_stroke.connect(self.on_sculpt_stroke_2d)
        ed.vmf_base_requested.connect(self.on_base_2d)
        ed.vmf_resource_requested.connect(self.on_resource_2d)
        ed.vmf_build_plot_requested.connect(self.on_build_plot_2d)
        ed.vmf_route_finished.connect(self.on_route_finished)
        ed.vmf_clear_sculpts_requested.connect(self.on_clear_sculpts)
        ed.vmf_block_zone_box_requested.connect(self.on_block_zone_box)
        ed.vmf_block_zone_polygon_requested.connect(self.on_block_zone_polygon)
        ed.vmf_block_zone_erase_requested.connect(self.on_block_zone_erase)
        ed.vmf_clear_block_zones_requested.connect(self.on_clear_block_zones)
        self._tools_presenter.connect_vmf3_map_editor(ed)

    def connect_viewport_3d(self, vp: TerrainViewport3D) -> None:
        """Wire 3D viewport VMF overlay editing signals when lazily created."""

        vp.vmf_object_selected.connect(self.on_object_selected)
        vp.vmf_object_toggled.connect(self.on_object_toggled)
        vp.vmf_object_moved.connect(self.on_object_moved_3d)
        vp.vmf_place_requested.connect(self.on_place_3d)
        vp.vmf_object_delete_requested.connect(self.on_object_delete)
        vp.vmf_objects_delete_requested.connect(self.on_objects_delete)
        vp.vmf_duplicate_requested.connect(self.on_duplicate_selected)
        vp.vmf_sculpt_dab.connect(self.on_sculpt_dab_3d)
        vp.vmf_sculpt_committed.connect(self.on_sculpt_committed_3d)
        vp.vmf_sculpt_cancelled.connect(self.on_sculpt_cancelled_3d)
        vp.vmf_base_requested.connect(self.on_base_3d)
        vp.vmf_resource_requested.connect(self.on_resource_3d)
        vp.vmf_build_plot_requested.connect(self.on_build_plot_3d)
        vp.vmf_route_finished.connect(self.on_route_finished)
        vp.vmf_clear_sculpts_requested.connect(self.on_clear_sculpts)
        vp.vmf_block_zone_box_requested.connect(self.on_block_zone_box)
        vp.vmf_block_zone_polygon_requested.connect(self.on_block_zone_polygon)
        vp.vmf_block_zone_erase_requested.connect(self.on_block_zone_erase)
        vp.vmf_clear_block_zones_requested.connect(self.on_clear_block_zones)
        self._tools_presenter.connect_vmf3_viewport_3d(vp)
        self._opt_presenter.connect_viewport_3d(vp)
        self._workflow_presenter.connect_viewport_3d(vp)
        active_leak = self._workspace.vmf_editing.active_leak_pointfile
        if active_leak is not None:
            vp.set_vmf_leak_pointfile(active_leak)
        self._empires_presenter.connect_viewport_3d(vp)
        self._empires_presenter.sync_scene_and_overlays(refresh_panel=False)

    # ------------------------------------------------------------------ Async I/O Lifecycle & File Dialogs

    @property
    def io_running(self) -> bool:
        return self._io_thread is not None

    @property
    def io_busy_kind(self) -> str | None:
        return self._io_busy_kind

    @property
    def io_thread(self) -> QThread | None:
        return self._io_thread

    def cancel_active_io(self) -> None:
        self._tools_presenter.cancel_active_bg()
        self._empires_presenter.cancel_active_bg()
        self._opt_presenter.cancel_active_bg()
        self._workflow_presenter.cancel_active_bg()
        self._io_job_id += 1
        if self._io_cancel_event is not None:
            self._io_cancel_event.set()
        cancel_vmf_io_worker(self._io_worker)

    def wait_for_io(self) -> None:
        """Deterministically drain any active VMF load/export worker without sleeping."""
        drain_vmf_io_thread(lambda: self._io_thread, on_idle=self._on_io_finished)

    def shutdown(self) -> None:
        self._tools_presenter.shutdown()
        self._empires_presenter.shutdown()
        self._opt_presenter.shutdown()
        self._workflow_presenter.shutdown()
        self.cancel_active_io()
        thread, worker = self._io_thread, self._io_worker
        self._io_thread = self._io_worker = self._io_cancel_event = self._io_busy_kind = None
        stop_vmf_io_thread(thread, worker, disconnect_finished=True, delete_later=False)

    def _start_io_worker(
        self,
        snapshot: VmfSceneLoadSnapshot | BspSceneImportSnapshot | VmfSceneExportSnapshot,
        *,
        busy_kind: str,
        status_message: str,
    ) -> None:
        self._io_busy_kind = busy_kind
        self._io_cancel_event = snapshot.cancel_event
        thread, worker = start_vmf_io_thread(
            snapshot,
            on_succeeded=self._on_io_succeeded,
            on_failed=self._on_io_failed,
            on_finished=self._on_io_finished,
        )
        self._io_worker, self._io_thread = worker, thread
        self._inspector.setEnabled(False)
        self._window.statusBar().showMessage(status_message)
        self._refresh_window()

    def _prepare_load_io(self) -> bool:
        if self._is_closing() or self.io_running or self._workspace.session.compile_state.running:
            return False
        self._cancel_appearance()
        self._cancel_terrain_generation()
        self._io_job_id += 1
        return True

    def open_vmf_scene(self, vmf_path: str | Path, *, use_disk_cache: bool = True) -> bool:
        target = Path(vmf_path)
        if target.suffix.lower() == ".bsp":
            return self.import_bsp_scene(target, use_disk_cache=use_disk_cache)
        if not self._prepare_load_io():
            return False
        snap = WorkspaceAsyncIoGateway.capture_vmf_load(
            self._workspace, target, job_id=self._io_job_id, use_disk_cache=use_disk_cache, cancel_event=Event(),
        )
        self._start_io_worker(snap, busy_kind="load", status_message=f"Loading VMF scene '{target.name}'…")
        return True

    def import_bsp_scene(
        self, bsp_path: str | Path, *, output_vmf_path: str | Path | None = None, use_disk_cache: bool = True, **opts: Any,
    ) -> bool:
        if not self._prepare_load_io():
            return False
        target = Path(bsp_path)
        snap = self._workspace.vmf_editing.workflow.capture_bsp_import(
            target, job_id=self._io_job_id, output_vmf_path=output_vmf_path,
            use_disk_cache=use_disk_cache, cancel_event=Event(), **opts,
        )
        self._start_io_worker(snap, busy_kind="load", status_message=f"Decompiling & loading BSP '{target.name}'…")
        return True

    def open_vmf_scene_dialog(self) -> None:
        if self.io_running or self._workspace.session.compile_state.running:
            return
        selected = prompt_open_source_map_path(self._window, project_dir=self._workspace.session.project_dir)
        if selected is None:
            return
        if selected.suffix.lower() == ".bsp":
            self.import_bsp_scene_dialog(selected)
        else:
            self.open_vmf_scene(selected)

    def import_bsp_scene_dialog(self, initial_bsp_path: Path | None = None) -> None:
        if self.io_running or self._workspace.session.compile_state.running:
            return
        sel = prompt_bsp_import_dialog(
            self._window, suggest_output_vmf=self._workspace.vmf_editing.workflow.suggest_bsp_output_vmf_path,
            initial_bsp_path=initial_bsp_path, game_dir=self._workspace.session.game_dir,
            project_dir=self._workspace.session.project_dir,
        )
        if sel is not None:
            self.import_bsp_scene(sel.bsp_path, **sel.to_import_kwargs())

    def export_vmf_scene(self, output_path: str | Path) -> bool:
        if (
            self._is_closing() or self.io_running
            or self._workspace.session.compile_state.running
            or not self._workspace.session.is_vmf_overlay_mode
        ):
            return False
        self._io_job_id += 1
        target = Path(output_path)
        snapshot = WorkspaceAsyncIoGateway.capture_vmf_export(
            self._workspace, target, job_id=self._io_job_id, cancel_event=Event(),
        )
        self._start_io_worker(snapshot, busy_kind="export", status_message=f"Exporting VMF scene to {target.name}…")
        return True

    def export_vmf_scene_dialog(self) -> None:
        if self.io_running or self._workspace.session.compile_state.running:
            return
        default_out = self._workspace.vmf_editing.default_export_path()
        if default_out is None:
            return
        selected, _ = QFileDialog.getSaveFileName(
            self._window,
            "Export VMF Scene (Non-Destructive)",
            str(default_out),
            "Valve Map Files (*.vmf)",
        )
        if not selected:
            return
        self.export_vmf_scene(selected)

    @Slot(object)
    def _on_io_succeeded(self, outcome: VmfIoWorkerOutcome) -> None:
        if self._is_closing() or outcome.snapshot.job_id != self._io_job_id:
            return
        if isinstance(outcome.snapshot, (VmfSceneLoadSnapshot, BspSceneImportSnapshot)):
            loaded: Any = outcome.result
            if not WorkspaceAsyncIoGateway.commit_vmf_load(self._workspace, outcome.snapshot, loaded):
                return
            self._apply_loaded_vmf_views(loaded)
            return
        if isinstance(outcome.snapshot, VmfSceneExportSnapshot):
            exported: Any = outcome.result
            WorkspaceAsyncIoGateway.commit_vmf_export(self._workspace, outcome.snapshot, exported)
            if self._workspace.session.is_vmf_overlay_mode:
                self._window.statusBar().showMessage(exported.status_message)

    def _apply_loaded_vmf_views(self, loaded: Any) -> None:
        self._map_editor.set_tool(EditorTool.SELECT)
        self._map_editor.set_scene_backend(loaded.backend, preview_package=loaded.preview_package)
        self._map_editor.view_switch.set_view(self._map_editor.view_mode, True)
        self._inspector.set_scene(
            loaded.backend,
            loaded.analysis_report,
            entity_catalog=self._workspace.vmf_editing.entity_metadata_catalog(),
        )
        self._inspector.setEnabled(True)
        self._inspector.show()
        if self._vmf_tab_widget is None:
            area = QScrollArea(self._window)
            area.setWidgetResizable(True)
            area.setFrameShape(QFrame.Shape.NoFrame)
            area.setWidget(self._inspector)
            self._vmf_tab_widget = area
            self._workflow_tabs.addTab(self._vmf_tab_widget, "VMF Scene")
        self._workflow_tabs.setCurrentWidget(self._vmf_tab_widget)
        if self._get_viewport_3d() is not None:
            self._workspace.session.invalidate_viewport_3d_sync()
            self._sync_viewport_3d_scene()
        self._empires_presenter.sync_scene_and_overlays(refresh_panel=True)
        self._opt_presenter.sync_scene_and_overlays(refresh_dialog=True)
        self._workflow_presenter.sync_scene_and_overlays(refresh_dialogs=True)
        self._refresh_window()
        self._window.statusBar().showMessage(loaded.status_message)

    @Slot(object)
    def _on_io_failed(self, failure: VmfIoWorkerFailure) -> None:
        if self._is_closing() or failure.snapshot.job_id != self._io_job_id:
            return
        is_bsp = isinstance(failure.snapshot, BspSceneImportSnapshot)
        is_load = isinstance(failure.snapshot, VmfSceneLoadSnapshot)
        title = "Failed to import BSP scene" if is_bsp else ("Failed to load VMF scene" if is_load else "VMF export failed")
        self._window.statusBar().showMessage(f"{title}: {failure.message}")
        QMessageBox.critical(self._window, title, failure.message)

    @Slot()
    def _on_io_finished(self) -> None:
        sender = self.sender()
        thread = sender if isinstance(sender, QThread) else self._io_thread
        if thread is None or thread is self._io_thread:
            self._io_worker = None
            self._io_thread = None
            self._io_cancel_event = None
            self._io_busy_kind = None
        finalize_vmf_io_thread(thread)
        if not self._is_closing():
            self._inspector.setEnabled(self._workspace.session.is_vmf_overlay_mode)
            self._refresh_window()

    def save_sidecar_dialog(self) -> bool:
        if self.io_running:
            return False
        default_sc = self._workspace.vmf_editing.default_sidecar_path()
        if default_sc is None:
            return False
        selected, _ = QFileDialog.getSaveFileName(
            self._window,
            "Save VMF Overlay Sidecar (*.mapire.json)",
            str(default_sc),
            "Mapire Overlay (*.mapire.json);;JSON (*.json)",
        )
        if not selected:
            return False
        try:
            saved = self._workspace.vmf_editing.save_sidecar(selected)
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(saved.status_message)
            return True
        except Exception as error:
            QMessageBox.critical(self._window, "Overlay save failed", str(error))
            return False

    def load_sidecar_dialog(self) -> None:
        if self.io_running:
            return
        vmf_src = self._workspace.session.vmf_source_path
        if vmf_src is None:
            return
        selected, _ = QFileDialog.getOpenFileName(
            self._window,
            "Load VMF Overlay Sidecar (*.mapire.json)",
            str(vmf_src.parent),
            "Mapire Overlay (*.mapire.json);;JSON (*.json)",
        )
        if not selected:
            return
        try:
            applied = self._workspace.vmf_editing.load_sidecar(selected)
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(applied.status_message)
        except Exception as error:
            QMessageBox.critical(self._window, "Overlay load failed", str(error))

    def close_vmf_scene(self) -> None:
        self.cancel_active_io()
        if not self._workspace.session.is_vmf_overlay_mode:
            return
        self._workspace.vmf_editing.close_scene()
        self._map_editor.set_scene_backend(None)
        self._inspector.set_scene(None, None)
        self._empires_presenter.sync_scene_and_overlays(refresh_panel=True)
        self._opt_presenter.sync_scene_and_overlays(refresh_dialog=True)
        self._workflow_presenter.sync_scene_and_overlays(refresh_dialogs=True)
        if self._vmf_tab_widget is not None:
            tab_widget = self._vmf_tab_widget
            self._vmf_tab_widget = None
            idx = self._workflow_tabs.indexOf(tab_widget)
            if idx >= 0:
                self._workflow_tabs.removeTab(idx)
            self._inspector.setParent(self._window)
            self._inspector.hide()
            tab_widget.hide()
            tab_widget.deleteLater()
        else:
            self._inspector.hide()
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            self._workspace.session.invalidate_viewport_3d_sync()
            vp3d.set_vmf_leak_pointfile(None)
            vp3d.set_scene_backend(None)
            cache = self._workspace.session.appearance_cache
            if cache.rgb_3d is not None and cache.terrain_ref is self._workspace.project_controller.terrain_result:
                vp3d.set_appearance_rgb(cache.rgb_3d, cache.terrain_ref)
        self._refresh_window()
        self._window.statusBar().showMessage("Returned to procedural project mode.")

    def sync_views(self, *, refresh_panel: bool = True) -> None:
        sc = self._workspace.scene_controller
        backend = sc.vmf_backend
        if backend is None:
            return
        sel_id = sc.selected_object_id
        sel_ids = sc.selected_object_ids
        self._map_editor.set_vmf_selected_object(sel_id, sel_ids)
        self._map_editor.update()
        if self._minimap_panel is not None:
            self._minimap_panel.set_scene_backend(
                backend, preview_package=self._workspace.session.vmf_preview_package
            )
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            vp3d.set_scene_backend(
                backend, sc.enabled_inspection_layers, reset_camera=False,
                selected_object_id=sel_id, selected_object_ids=sel_ids,
                preview_package=self._workspace.session.vmf_preview_package,
            )
        if refresh_panel:
            bar = self._map_editor.tool_options_bar
            bar.clear_sculpts_button.setEnabled(bool(backend.overlay.displacement_deltas))
            bar.clear_paint_button.setEnabled(has_displacement_alpha_deltas(backend.overlay))
            bar.clear_walkability_button.setEnabled(bool(backend.overlay.block_volumes()))
            self._inspector.set_scene(
                backend, sc.analysis_report, selected_object=sc.selected_object,
                selected_objects=sc.selected_objects, entity_catalog=sc.entity_catalog,
            )
            self._actions["undo"].setEnabled(self._workspace.can_undo)
            self._actions["redo"].setEnabled(self._workspace.can_redo)
            self._window.setWindowTitle(self._workspace.session.window_title(self._product_name))
        self._empires_presenter.sync_scene_and_overlays(refresh_panel=refresh_panel)
        self._opt_presenter.sync_scene_and_overlays(refresh_dialog=refresh_panel)
        self._workflow_presenter.sync_scene_and_overlays(refresh_dialogs=refresh_panel)

    # ------------------------------------------------------------------ Interactive Overlay Handlers

    def on_object_selected(self, object_id: str | None) -> None:
        self._workspace.vmf_editing.select_object(object_id)
        self.sync_views(refresh_panel=True)

    def on_object_toggled(self, object_id: str) -> None:
        objs = self._workspace.vmf_editing.toggle_object_selection(object_id)
        self.sync_views(refresh_panel=True)
        self._window.statusBar().showMessage(f"Selected {len(objs)} VMF entit{'y' if len(objs) == 1 else 'ies'}")

    def on_objects_selected(self, object_ids: object) -> None:
        ids = tuple(str(x) for x in object_ids) if object_ids else ()
        objs = self._workspace.vmf_editing.select_objects(ids)
        self.sync_views(refresh_panel=True)
        if len(objs) > 1:
            self._window.statusBar().showMessage(f"Selected {len(objs)} VMF entities (Ctrl+D duplicates · Del deletes)")

    def on_select_matching(self, by: str) -> None:
        mode = "model" if by == "model" else "classname"
        objs = self._workspace.vmf_editing.select_matching_objects(by=mode)
        self.sync_views(refresh_panel=True)
        if objs:
            self._window.statusBar().showMessage(f"Selected {len(objs)} VMF entities with matching {mode}")

    def on_focus_position(self, x: float, y: float, z: float) -> None:
        self._map_editor._apply_viewport()
        if self._map_editor.transform.zoom_factor < 2.0:
            self._map_editor.transform.zoom_at(
                2.0 / max(self._map_editor.transform.zoom_factor, 1e-6),
                self._map_editor.width() / 2.0, self._map_editor.height() / 2.0,
            )
        self._map_editor.pan_to_world(float(x), float(y))
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            vp3d.focus_world(float(x), float(y), float(z))

    def on_focus_object(self, object_id: str) -> None:
        be = self._workspace.scene_controller.vmf_backend
        obj = be.objects.get(object_id) if be is not None else None
        if obj is None:
            return
        if object_id not in self._workspace.vmf_editing.selected_object_ids:
            self._workspace.vmf_editing.select_object(object_id)
            self.sync_views(refresh_panel=True)
        self.on_focus_position(float(obj.origin[0]), float(obj.origin[1]), float(obj.origin[2]))
        self._window.statusBar().showMessage(f"Focused {obj.classname} ({obj.object_id})")

    def on_object_moved_2d(self, object_id: str, x: float, y: float, record_history: bool) -> None:
        if self._workspace.vmf_editing.move_object_2d(object_id, x, y, record_history=record_history) is None:
            return
        self.sync_views(refresh_panel=record_history)

    def on_object_moved_3d(self, object_id: str, x: float, y: float, z: float, record_history: bool) -> None:
        self._workspace.vmf_editing.move_object(
            object_id, origin=(x, y, z), ground_snap=False, record_history=record_history
        )
        self.sync_views(refresh_panel=record_history)

    def on_entity_transform_applied(
        self, object_id: str, origin: tuple[float, float, float], angles: tuple[float, float, float], ground_snap: bool,
    ) -> None:
        self._workspace.vmf_editing.move_object(object_id, origin=origin, angles=angles, ground_snap=ground_snap, record_history=True)
        self.sync_views(refresh_panel=True)

    def on_entity_kv_applied(self, object_id: str, values: dict[str, str]) -> None:
        self._workspace.vmf_editing.set_object_kv(object_id, values)
        self.sync_views(refresh_panel=True)
        self._window.statusBar().showMessage(f"Updated KV on {object_id}: {values}")

    def on_entity_kv_reset(self, object_id: str, key: str) -> None:
        if self._workspace.vmf_editing.reset_object_kv(object_id, key) is not None:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(f"Reset '{key}' on {object_id} (Ctrl+Z to undo)")

    def on_object_delete(self, object_id: str) -> None:
        if self._workspace.vmf_editing.delete_object(object_id):
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(f"Deleted {object_id} in overlay (Ctrl+Z to undo)")

    def on_objects_delete(self, object_ids: object) -> None:
        ids = tuple(str(x) for x in object_ids) if object_ids else ()
        res = self._workspace.vmf_editing.delete_objects(ids)
        if res.changed:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(res.description)

    def on_delete_selected_batch(self) -> None:
        res = self._workspace.vmf_editing.delete_objects()
        if res.changed:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(res.description)

    def on_duplicate_selected(self) -> None:
        res = self._workspace.vmf_editing.duplicate_objects()
        if res.changed:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(res.description)

    def on_randomize_yaw_batch(self) -> None:
        res = self._workspace.vmf_editing.randomize_yaw_batch()
        if res.changed:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(res.description)

    def on_snap_ground_batch(self) -> None:
        res = self._workspace.vmf_editing.snap_to_ground_batch()
        if res.changed:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(res.description)

    def on_align_normal_batch(self) -> None:
        res = self._workspace.vmf_editing.align_to_surface_normal_batch()
        if res.changed:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(res.description)

    def on_swap_model_batch(self, new_model: str) -> None:
        low = str(new_model).lower()
        is_foliage = any(tok in low for tok in ("/trees/", "/foliage/", "bush", "fern", "shrub"))
        res = self._workspace.vmf_editing.swap_model_batch(new_model, apply_foliage_flags=is_foliage)
        if res.changed:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(res.description)

    def browse_3d_swap_model(self) -> None:
        dlg = PropPickerDialog(game_dir=self._workspace.session.game_dir, parent=self._window)
        if dlg.exec() != dlg.DialogCode.Accepted or dlg.selected_entry is None:
            return
        entry = dlg.selected_entry
        low = entry.model_path.lower()
        is_foliage = entry.kind_id in ("tree", "tree_small", "bush") or "foliage" in low or "/trees/" in low
        self._inspector.batch_edit_bar.swap_model_edit.setText(entry.model_path)
        res = self._workspace.vmf_editing.swap_model_batch(
            entry.model_path,
            skin=entry.skin if entry.skin > 0 else None,
            apply_foliage_flags=is_foliage,
        )
        if res.changed:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(res.description)

    def on_batch_kv_applied(self, values: dict[str, str]) -> None:
        res = self._workspace.vmf_editing.set_kv_batch(values)
        if res.changed:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(res.description)

    def on_object_restore(self, hammer_id: int) -> None:
        if self._workspace.vmf_editing.restore_base_object(hammer_id):
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(f"Reverted Hammer ID #{hammer_id} to base VMF")

    def on_place_mode_requested(self) -> None:
        self._map_editor.set_tool(EditorTool.PROP)
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            vp3d.set_tool(EditorTool.PROP, emit=False)
        self._refresh_tool_banner()

    def browse_3d_prop_model(self) -> None:
        dlg = PropPickerDialog(game_dir=self._workspace.session.game_dir, parent=self._window)
        if dlg.exec() != dlg.DialogCode.Accepted or dlg.selected_entry is None:
            return
        entry = dlg.selected_entry
        low = entry.model_path.lower()
        is_foliage = entry.kind_id in ("tree", "tree_small", "bush") or "foliage" in low or "/trees/" in low
        self._inspector.set_custom_catalog_model(entry.model_path, skin=entry.skin, is_foliage=is_foliage)
        self.on_place_mode_requested()
        self._window.statusBar().showMessage(
            f"Selected 3D prop model: {entry.model_path} (click in 2D/3D to place)"
        )

    def on_auto_slope_alpha(self, slope_start: float, slope_full: float, invert: bool) -> None:
        count = self._workspace.vmf_editing.apply_auto_slope_alpha(
            slope_start_deg=slope_start, slope_full_deg=slope_full, invert=invert
        )
        if count > 0:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(
                f"Applied slope blend alpha ({slope_start:.0f}°–{slope_full:.0f}°"
                f"{', inverted' if invert else ''}) to {count:,} displacement vertices. Ctrl+Z undoes."
            )
        else:
            self._window.statusBar().showMessage("No VMF displacement vertices available for slope blend alpha.")

    def on_route_finished(self, points_xy: tuple[tuple[float, float], ...]) -> None:
        route = self._workspace.vmf_editing.add_overlay_route(points_xy, add_decal=True, paint_blend_alpha=True)
        if route is not None:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(
                f"Placed VMF overlay route {route.route_id} ({len(points_xy)} pts). Ctrl+Z undoes."
            )

    def on_place_2d(self, x: float, y: float) -> None:
        entry = self._inspector.active_catalog_entry()
        if entry is None:
            return
        created = self._workspace.vmf_editing.place_catalog_entry(entry, x, y)
        if created is not None:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(
                f"Placed {created.classname} ({created.object_id}) at "
                f"({created.origin[0]:.0f}, {created.origin[1]:.0f}, {created.origin[2]:.0f})"
            )

    def on_place_3d(self, x: float, y: float, z: float) -> None:
        entry = self._inspector.active_catalog_entry()
        if entry is None:
            return
        created = self._workspace.vmf_editing.place_catalog_entry(entry, x, y, z=z)
        if created is not None:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(
                f"Placed {created.classname} ({created.object_id}) on 3D mesh"
            )

    def on_sculpt_dab_3d(
        self, mode: str, x: float, y: float, radius_hu: float, strength: float, target_z: float | None, falloff: str = "soft"
    ) -> None:
        if self._workspace.vmf_editing.preview_displacement_brush(
            mode, x, y, radius_hu=radius_hu, strength=strength, target_z=target_z, falloff=falloff
        ):
            self.sync_views(refresh_panel=False)

    def on_sculpt_committed_3d(self) -> None:
        vmf = self._workspace.vmf_editing
        if vmf.commit_displacement_preview():
            self.sync_views(refresh_panel=True)
            be = vmf.scene_controller.vmf_backend
            cnt = len(be.overlay.displacement_deltas) if be is not None else 0
            rg = vmf.last_reground_result
            rg_txt = f", re-grounded {rg.regrounded_count} prop(s)" if rg.changed else ""
            self._window.statusBar().showMessage(
                f"Sculpted VMF terrain ({cnt} displacement(s) modified{rg_txt} · Ctrl+Z to undo)"
            )

    def on_sculpt_cancelled_3d(self) -> None:
        self._workspace.vmf_editing.cancel_displacement_preview()
        self.sync_views(refresh_panel=False)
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
            self.sync_views(refresh_panel=True)
            be = vmf.scene_controller.vmf_backend
            cnt = len(be.overlay.displacement_deltas) if be is not None else 0
            rg = vmf.last_reground_result
            rg_txt = f", re-grounded {rg.regrounded_count} prop(s)" if rg.changed else ""
            self._window.statusBar().showMessage(
                f"Sculpted VMF terrain ({mode}, {cnt} displacement(s) modified{rg_txt} · Ctrl+Z to undo)"
            )

    def on_clear_sculpts(self) -> None:
        if self._workspace.vmf_editing.clear_displacement_deltas():
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(
                "Reverted all VMF displacement sculpt & blend-alpha edits (Ctrl+Z to redo)"
            )

    def _active_zone_options_bar(self):
        vp = self._window._viewport_3d
        if vp is not None and self._window.map_stack.currentWidget() is vp:
            return vp.tool_options_bar
        return self._window.map_editor.tool_options_bar

    def on_block_zone_box(
        self, x0: float, y0: float, x1: float, y1: float, ref_z: object, full_height: bool
    ) -> None:
        rz = float(ref_z) if isinstance(ref_z, (int, float)) else None
        bar = self._active_zone_options_bar()
        zkind = bar.walkability_zone_kind.value
        zteam = bar.walkability_zone_team
        zdmg = bar.walkability_zone_damage
        vol = self._workspace.vmf_editing.add_block_volume_box(
            x0, y0, x1, y1, ref_z=rz, full_height=bool(full_height),
            zone_kind=zkind, team=zteam, damage=zdmg, nav_tags=bar.walkability_nav_tags,
        )
        if vol is None:
            return
        self.sync_views(refresh_panel=True)
        w = vol.bounds_max[0] - vol.bounds_min[0]
        h = vol.bounds_max[1] - vol.bounds_min[1]
        z_desc = "Full Height" if full_height else f"Z={vol.bounds_min[2]:.0f}→{vol.bounds_max[2]:.0f}"
        self._window.statusBar().showMessage(
            f"Added VMF {vol.label} ({vol.volume_id}: {w:.0f}×{h:.0f} HU, {z_desc} · Ctrl+Z to undo)"
        )

    def on_block_zone_polygon(
        self, points_xy: object, ref_z: object, full_height: bool
    ) -> None:
        pts = tuple((float(p[0]), float(p[1])) for p in points_xy) if points_xy else ()
        if len(pts) < 3:
            return
        rz = float(ref_z) if isinstance(ref_z, (int, float)) else None
        bar = self._active_zone_options_bar()
        zkind = bar.walkability_zone_kind.value
        zteam = bar.walkability_zone_team
        zdmg = bar.walkability_zone_damage
        vol = self._workspace.vmf_editing.add_block_volume_polygon(
            pts, ref_z=rz, full_height=bool(full_height),
            zone_kind=zkind, team=zteam, damage=zdmg, nav_tags=bar.walkability_nav_tags,
        )
        if vol is None:
            return
        self.sync_views(refresh_panel=True)
        z_desc = "Full Height" if full_height else f"Z={vol.bounds_min[2]:.0f}→{vol.bounds_max[2]:.0f}"
        self._window.statusBar().showMessage(
            f"Added VMF {vol.label} polygon ({vol.volume_id}, {len(pts)} pts, {z_desc} · Ctrl+Z to undo)"
        )

    def on_block_zone_erase(self, x: float, y: float, radius_hu: float, ref_z: object) -> None:
        rz = float(ref_z) if isinstance(ref_z, (int, float)) else None
        removed = self._workspace.vmf_editing.remove_block_volumes_at(x, y, radius_hu=radius_hu, z=rz)
        if removed > 0:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(
                f"Removed {removed} VMF Block Zone clip{'s' if removed != 1 else ''} (Ctrl+Z to undo)"
            )
        else:
            self._window.statusBar().showMessage("No Mapire Block Zone clip found at click position.")

    def on_clear_block_zones(self) -> None:
        removed = self._workspace.vmf_editing.clear_block_volumes()
        if removed > 0:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(
                f"Cleared {removed} VMF Block Zone clip{'s' if removed != 1 else ''} (Ctrl+Z to undo)"
            )

    def on_build_plot_2d(self, x: float, y: float, radius_hu: float) -> None:
        if self._workspace.vmf_editing.flatten_build_pad(x, y, radius_hu):
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(
                f"Flattened VMF build pad (radius {radius_hu:.0f} HU · Ctrl+Z to undo)"
            )

    def on_build_plot_3d(self, x: float, y: float, z: float, radius_hu: float) -> None:
        if self._workspace.vmf_editing.flatten_build_pad(x, y, radius_hu, z=z):
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(
                f"Flattened VMF build pad at Z={z:.0f} (radius {radius_hu:.0f} HU · Ctrl+Z to undo)"
            )

    def on_base_2d(self, faction: str, x: float, y: float) -> None:
        obj = self._workspace.vmf_editing.place_commander(faction, x, y)
        if obj is not None:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(
                f"Placed/moved {faction} commander ({obj.classname}) to "
                f"({obj.origin[0]:.0f}, {obj.origin[1]:.0f}, {obj.origin[2]:.0f})"
            )

    def on_base_3d(self, faction: str, x: float, y: float, z: float) -> None:
        obj = self._workspace.vmf_editing.place_commander(faction, x, y, z=z)
        if obj is not None:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(
                f"Placed/moved {faction} commander ({obj.classname}) on 3D mesh"
            )

    def on_resource_2d(self, x: float, y: float) -> None:
        pair = self._workspace.vmf_editing.add_resource_node(x, y)
        if pair is not None:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(
                f"Added Empires resource node ({pair[0].object_id} + {pair[1].object_id})"
            )

    def on_resource_3d(self, x: float, y: float, z: float) -> None:
        pair = self._workspace.vmf_editing.add_resource_node(x, y, z=z)
        if pair is not None:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(
                f"Added Empires resource node on 3D mesh ({pair[0].object_id} + {pair[1].object_id})"
            )

    def on_draw_zone_requested(self) -> None:
        self._map_stack.setCurrentWidget(self._map_editor)
        self._map_editor.start_vmf_zone_draw()

    def on_zone_polygon_drawn(self, polygon: tuple[tuple[float, float], ...]) -> None:
        created = self._workspace.vmf_editing.create_procedural_zone(
            polygon,
            preset_id=self._inspector.active_zone_preset_id(),
            seed=int(self._inspector.zone_seed_spin.value()),
        )
        if created is None:
            return
        zone, objs = created
        self.sync_views(refresh_panel=True)
        self._window.statusBar().showMessage(
            f"Created procedural zone '{zone.zone_id}' ({len(objs)} props placed on 3D mesh)"
        )

    def on_create_center_zone(self) -> None:
        created = self._workspace.vmf_editing.create_center_procedural_zone(
            preset_id=self._inspector.active_zone_preset_id(),
            seed=int(self._inspector.zone_seed_spin.value()),
        )
        if created is None:
            return
        zone, objs = created
        self.sync_views(refresh_panel=True)
        self._window.statusBar().showMessage(
            f"Created procedural zone '{zone.zone_id}' ({len(objs)} props placed on 3D mesh)"
        )

    def on_zone_upserted(self, zone: ProceduralZone) -> None:
        objs = self._workspace.vmf_editing.upsert_procedural_zone(zone)
        self.sync_views(refresh_panel=True)
        self._window.statusBar().showMessage(f"Updated zone '{zone.zone_id}' ({len(objs)} props)")

    def on_zone_deleted(self, zone_id: str) -> None:
        if self._workspace.vmf_editing.delete_procedural_zone(zone_id):
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(f"Deleted procedural zone '{zone_id}'")

    def on_inspection_layers_changed(self, categories: frozenset[str]) -> None:
        vmf = self._workspace.vmf_editing
        vmf.set_enabled_inspection_layers(categories)
        self._map_editor.set_inspection_layers(categories)
        vp3d = self._get_viewport_3d()
        be = vmf.scene_controller.vmf_backend
        if vp3d is not None and be is not None:
            vp3d.set_scene_backend(
                be,
                categories,
                reset_camera=False,
                preview_package=self._workspace.session.vmf_preview_package,
            )


__all__ = ["VmfOverlayViewPresenter"]
