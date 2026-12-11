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
    QApplication, QFileDialog, QMainWindow, QMessageBox,
    QStackedWidget, QTabWidget,
)

from core.scene import has_displacement_alpha_deltas, is_light_only_overlay_diff

from .bsp_import_dialog import prompt_bsp_import_dialog, prompt_open_source_map_path
from .tools import EditorTool
from .vmf_empires_presenter import VmfEmpiresPresenter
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
from .vmf_live_lights_3d import sync_vmf_light_only_canvas_3d
from .vmf_optimization_presenter import VmfOptimizationPresenter
from .vmf_selection_presenter import VmfSelectionPresenter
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
        set_studio_vmf_mode: Callable[[bool, str], None] | None = None,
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
        self._set_studio_vmf_mode = set_studio_vmf_mode
        self._is_closing = is_closing

        self._io_job_id: int = 0
        self._io_thread: QThread | None = None
        self._io_worker: VmfSceneIoWorker | None = None
        self._io_cancel_event: Event | None = None
        self._selection_presenter = VmfSelectionPresenter(
            window, workspace, inspector=vmf_inspector_panel, map_editor=map_editor, map_stack=map_stack,
            get_viewport_3d=get_viewport_3d, sync_views=lambda rp: self.sync_views(refresh_panel=rp),
            refresh_tool_banner=refresh_tool_banner,
            sync_light_only_views=lambda rp: self.sync_light_only_views(refresh_panel=rp),
        )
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
            on_shared_balance_report=self._empires_presenter.apply_shared_balance_report,
        )

    @property
    def selection_presenter(self) -> VmfSelectionPresenter:
        return self._selection_presenter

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
        p.compile_cordon_requested.connect(self.on_compile_cordon)
        p.cordon_toggled.connect(self.on_cordon_toggled)
        p.cordon_changed.connect(self.on_cordon_changed)
        p.cordon_fit_selection_requested.connect(self.on_cordon_fit_selection)
        p.cordon_fit_camera_requested.connect(self.on_cordon_fit_camera)
        p.cordon_reset_requested.connect(self.on_cordon_reset)
        p.close_vmf_requested.connect(self._actions["close_vmf_scene"].trigger)
        p.preview_commit_requested.connect(lambda: self.commit_active_preview(refresh_panel=False))
        self._map_editor.vmf_cordon_changed.connect(self.on_cordon_changed)
        self._map_editor.vmf_preview_cancelled.connect(lambda: self.cancel_active_preview(refresh_panel=True))
        self._selection_presenter.connect_signals()
        self._tools_presenter.connect_signals()
        self._empires_presenter.connect_signals()
        self._opt_presenter.connect_signals()
        self._workflow_presenter.connect_signals()
        self._tools_presenter.connect_vmf3_map_editor(self._map_editor)

    def connect_viewport_3d(self, vp: TerrainViewport3D) -> None:
        """Wire 3D viewport VMF overlay editing signals when lazily created."""

        self._selection_presenter.connect_viewport_3d(vp)
        self._tools_presenter.connect_vmf3_viewport_3d(vp)
        self._opt_presenter.connect_viewport_3d(vp)
        self._workflow_presenter.connect_viewport_3d(vp)
        active_leak = self._workspace.vmf_editing.active_leak_pointfile
        if active_leak is not None:
            vp.set_vmf_leak_pointfile(active_leak)
        self._empires_presenter.connect_viewport_3d(vp)
        self._empires_presenter.sync_scene_and_overlays(refresh_panel=False)
        vp.vmf_cordon_changed.connect(self.on_cordon_changed)
        vp.selection_3d.vmf_preview_cancelled.connect(lambda: self.cancel_active_preview(refresh_panel=True))
        be = self._workspace.scene_controller.vmf_backend
        vp.set_vmf_cordon(be.overlay.cordon if be is not None else None)

    # ------------------------------------------------------------------ Async I/O Lifecycle & File Dialogs

    @property
    def io_running(self) -> bool:
        return self._io_thread is not None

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
        """Deterministically drain any active VMF load/export or post-load workflow worker without sleeping."""
        while self._io_thread is not None or self._workflow_presenter.bg_running:
            if self._io_thread is not None:
                drain_vmf_io_thread(lambda: self._io_thread, on_idle=self._on_io_finished)
            if self._workflow_presenter.bg_running:
                self._workflow_presenter.wait_for_bg()
            QApplication.processEvents()

    def shutdown(self) -> None:
        self._tools_presenter.shutdown()
        self._empires_presenter.shutdown()
        self._opt_presenter.shutdown()
        self._workflow_presenter.shutdown()
        self.cancel_active_io()
        th, wk = self._io_thread, self._io_worker
        self._io_thread = None
        self._io_worker = None
        self._io_cancel_event = None
        stop_vmf_io_thread(th, wk, disconnect_finished=True, delete_later=False)

    def _start_io_worker(
        self,
        snapshot: VmfSceneLoadSnapshot | BspSceneImportSnapshot | VmfSceneExportSnapshot,
        *,
        status_message: str,
    ) -> None:
        thread, worker = start_vmf_io_thread(
            snapshot,
            on_succeeded=self._on_io_succeeded,
            on_failed=self._on_io_failed,
            on_finished=self._on_io_finished,
        )
        self._io_cancel_event = snapshot.cancel_event
        self._io_worker = worker
        self._io_thread = thread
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
        self._start_io_worker(snap, status_message=f"Loading VMF scene '{target.name}'…")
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
        self._start_io_worker(snap, status_message=f"Decompiling & loading BSP '{target.name}'…")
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
        self._start_io_worker(snapshot, status_message=f"Exporting VMF scene to {target.name}…")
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
            self._apply_loaded_vmf_views(
                loaded,
                is_bsp_import=isinstance(outcome.snapshot, BspSceneImportSnapshot),
            )
            return
        if isinstance(outcome.snapshot, VmfSceneExportSnapshot):
            exported: Any = outcome.result
            WorkspaceAsyncIoGateway.commit_vmf_export(self._workspace, outcome.snapshot, exported)
            if self._workspace.session.is_vmf_overlay_mode:
                self._window.statusBar().showMessage(exported.status_message)

    def _apply_loaded_vmf_views(self, loaded: Any, *, is_bsp_import: bool = False) -> None:
        self._map_editor.set_tool(EditorTool.SELECT)
        self._map_editor.set_scene_backend(loaded.backend, preview_package=loaded.preview_package)
        self._map_editor.set_vmf_selected_refs(self._workspace.scene_controller.selected_refs)
        self._map_editor.view_switch.set_view(self._map_editor.view_mode, True)
        self._inspector.set_preview_asset_context(
            self._workspace.session.game_dir,
            getattr(loaded.preview_package, "model_library", None),
        )
        self._inspector.set_scene(
            loaded.backend,
            loaded.analysis_report,
            entity_catalog=self._workspace.vmf_editing.entity_metadata_catalog(),
        )
        self._selection_presenter.sync_catalog_to_strips()
        self._inspector.setEnabled(True)
        if self._set_studio_vmf_mode is not None:
            self._set_studio_vmf_mode(True, loaded.backend.base_data.scene_name)
        if self._get_viewport_3d() is not None:
            self._workspace.session.invalidate_viewport_3d_sync()
            self._sync_viewport_3d_scene()
        self._empires_presenter.sync_scene_and_overlays(refresh_panel=True)
        self._opt_presenter.sync_scene_and_overlays(refresh_dialog=True)
        self._workflow_presenter.sync_scene_and_overlays(refresh_dialogs=True)
        self._selection_presenter._prefetch_vmf_mprefabs_for_window()
        cordon = loaded.backend.overlay.cordon
        self._map_editor.set_vmf_cordon(cordon)
        vp_c = self._get_viewport_3d()
        if vp_c is not None:
            vp_c.set_vmf_cordon(cordon)
        tabs_ctrl = getattr(self._window, "_studio_tabs", None)
        if tabs_ctrl is not None and hasattr(tabs_ctrl, "z_cutaway_controller"):
            b = loaded.backend.surface.bounds
            tabs_ctrl.z_cutaway_controller.set_scene_bounds(b.min_z, b.max_z, reset_enabled=True)
        self._refresh_window()
        self._window.statusBar().showMessage(loaded.status_message)
        self._workflow_presenter.run_bsp_rescue_check_async(
            is_bsp_import=True if is_bsp_import else None,
            silent=True,
        )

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
        thread = self._io_thread
        self._io_worker = None
        self._io_thread = None
        self._io_cancel_event = None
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
        self._map_editor.set_vmf_cordon(None)
        self._inspector.set_preview_asset_context(self._workspace.session.game_dir, None)
        self._inspector.set_scene(None, None)
        self._empires_presenter.sync_scene_and_overlays(refresh_panel=True)
        self._opt_presenter.sync_scene_and_overlays(refresh_dialog=True)
        self._workflow_presenter.sync_scene_and_overlays(refresh_dialogs=True)
        tabs_ctrl = getattr(self._window, "_studio_tabs", None)
        if tabs_ctrl is not None and hasattr(tabs_ctrl, "z_cutaway_controller"):
            tabs_ctrl.z_cutaway_controller.reset()
        if self._set_studio_vmf_mode is not None:
            self._set_studio_vmf_mode(False, "")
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

    def commit_active_preview(self, *, refresh_panel: bool = True) -> bool:
        """Deterministically finalize any uncommitted live-preview overlay edit."""
        be = self._workspace.scene_controller.vmf_backend
        if be is None or not be.history.has_active_preview:
            return False
        before_doc = getattr(be.history, "_preview_base", None) or be.overlay
        committed = be.commit_overlay_preview()
        if is_light_only_overlay_diff(be, before_doc, be.overlay):
            self.sync_light_only_views(refresh_panel=refresh_panel)
        else:
            self.sync_views(refresh_panel=refresh_panel)
        return committed

    def cancel_active_preview(self, *, refresh_panel: bool = True) -> bool:
        """Discard any uncommitted live-preview overlay edit and re-sync views to the stable baseline."""
        be = self._workspace.scene_controller.vmf_backend
        if be is None or not be.history.has_active_preview:
            return False
        before_doc = be.overlay
        if not self._workspace.vmf_editing.cancel_overlay_preview():
            return False
        if is_light_only_overlay_diff(be, before_doc, be.overlay):
            self.sync_light_only_views(refresh_panel=refresh_panel)
        else:
            self.sync_views(refresh_panel=refresh_panel)
        return True

    def undo_overlay_edit(self) -> bool:
        """Undo one VMF overlay step, using the zero-mesh-rebuild fast-path for light-only edits."""
        be = self._workspace.scene_controller.vmf_backend
        before_doc = be.overlay if be is not None else None
        if not self._workspace.undo():
            return False
        if be is not None and is_light_only_overlay_diff(be, before_doc, be.overlay):
            self.sync_light_only_views(refresh_panel=True)
        else:
            self.sync_views(refresh_panel=True)
        return True

    def redo_overlay_edit(self) -> bool:
        """Redo one VMF overlay step, using the zero-mesh-rebuild fast-path for light-only edits."""
        be = self._workspace.scene_controller.vmf_backend
        before_doc = be.overlay if be is not None else None
        if not self._workspace.redo():
            return False
        if be is not None and is_light_only_overlay_diff(be, before_doc, be.overlay):
            self.sync_light_only_views(refresh_panel=True)
        else:
            self.sync_views(refresh_panel=True)
        return True

    def sync_light_only_views(self, *, refresh_panel: bool = True) -> None:
        """Fast-path sync for VMF light-only edits/undo/redo (ZERO VMF mesh, prop, or BVH rebuild)."""
        sc = self._workspace.scene_controller
        backend = sc.vmf_backend
        if backend is None:
            return
        sel_refs = sc.selected_refs
        sel_id = sc.selected_object_id
        sel_ids = sc.selected_object_ids
        self._map_editor.set_vmf_selected_refs(sel_refs)
        self._map_editor.update()
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            sync_vmf_light_only_canvas_3d(vp3d.canvas, backend, sel_id, sel_ids, selected_refs=sel_refs)
        self._actions["undo"].setEnabled(self._workspace.can_undo)
        self._actions["redo"].setEnabled(self._workspace.can_redo)
        self._window.setWindowTitle(self._workspace.session.window_title(self._product_name))
        if refresh_panel:
            self._inspector.set_preview_asset_context(
                self._workspace.session.game_dir,
                getattr(self._workspace.session.vmf_preview_package, "model_library", None),
            )
            self._inspector.set_scene(
                backend, sc.analysis_report, selected_object=sc.selected_object,
                selected_objects=sc.selected_objects, entity_catalog=sc.entity_catalog,
            )

    def sync_views(self, *, refresh_panel: bool = True) -> None:
        sc = self._workspace.scene_controller
        backend = sc.vmf_backend
        if backend is None:
            return
        sel_refs = sc.selected_refs
        sel_id = sc.selected_object_id
        sel_ids = sc.selected_object_ids
        self._map_editor.set_vmf_selected_refs(sel_refs)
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
                selected_refs=sel_refs,
                preview_package=self._workspace.session.vmf_preview_package,
            )
            vp3d.set_vmf_cordon(backend.overlay.cordon)
        self._map_editor.set_vmf_cordon(backend.overlay.cordon)
        self._actions["undo"].setEnabled(self._workspace.can_undo)
        self._actions["redo"].setEnabled(self._workspace.can_redo)
        self._window.setWindowTitle(self._workspace.session.window_title(self._product_name))
        if refresh_panel:
            bar = self._map_editor.tool_options_bar
            bar.clear_sculpts_button.setEnabled(bool(backend.overlay.displacement_deltas))
            bar.clear_paint_button.setEnabled(has_displacement_alpha_deltas(backend.overlay))
            bar.clear_walkability_button.setEnabled(bool(backend.overlay.block_volumes()))
            self._inspector.set_preview_asset_context(
                self._workspace.session.game_dir,
                getattr(self._workspace.session.vmf_preview_package, "model_library", None),
            )
            self._inspector.set_scene(
                backend, sc.analysis_report, selected_object=sc.selected_object,
                selected_objects=sc.selected_objects, entity_catalog=sc.entity_catalog,
            )
            sel_zone = next((r.item_id for r in sel_refs if r.kind == "block_volume"), None)
            sel_route = next((r.item_id for r in sel_refs if r.kind == "overlay_route"), None)
            self._inspector.zone_route_inspector.select_zone(sel_zone)
            self._inspector.zone_route_inspector.select_route(sel_route)
        self._empires_presenter.sync_scene_and_overlays(refresh_panel=refresh_panel)
        self._opt_presenter.sync_scene_and_overlays(refresh_dialog=refresh_panel)
        self._workflow_presenter.sync_scene_and_overlays(refresh_dialogs=refresh_panel)

    # ------------------------------------------------------------------ Selection, Batch & Placement Delegation

    def __getattr__(self, name: str) -> Any:
        if name.startswith(("on_", "browse_")):
            for sub in (self._selection_presenter, self._tools_presenter, self._empires_presenter):
                if hasattr(sub, name):
                    return getattr(sub, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def on_focus_position(self, x: float, y: float, z: float) -> None:
        self._selection_presenter.on_focus_position(x, y, z)

    def on_focus_object(self, object_id: str) -> None:
        self._selection_presenter.on_focus_object(object_id)

    def on_object_selected(self, object_id: str | None) -> None:
        self._selection_presenter.on_object_selected(object_id)

    def on_objects_selected(self, object_ids: object) -> None:
        self._selection_presenter.on_objects_selected(object_ids)

    def on_select_matching(self, by: str) -> None:
        self._selection_presenter.on_select_matching(by)

    def on_object_moved_2d(self, object_id: str, x: float, y: float, record_history: bool) -> None:
        self._selection_presenter.on_object_moved_2d(object_id, x, y, record_history)

    def on_entity_kv_changed(
        self, object_id: str, values: dict[str, str], record_history: bool = True
    ) -> None:
        self._selection_presenter.on_entity_kv_changed(object_id, values, record_history)

    def on_object_delete(self, object_id: str) -> None:
        self._selection_presenter.on_object_delete(object_id)

    def on_duplicate_selected(self) -> None:
        self._selection_presenter.on_duplicate_selected()

    def on_place_2d(self, x: float, y: float) -> None:
        self._selection_presenter.on_place_2d(x, y)

    def on_block_zone_box(
        self, x0: float, y0: float, x1: float, y1: float, ref_z: object, full_height: bool
    ) -> None:
        self._selection_presenter.on_block_zone_box(x0, y0, x1, y1, ref_z, full_height)

    def on_create_center_zone(self) -> None:
        self._selection_presenter.on_create_center_zone()

    # ------------------------------------------------------------------ Region-Compile Cordon Box

    def on_cordon_toggled(self, enabled: bool) -> None:
        box = self._workspace.vmf_editing.toggle_cordon(bool(enabled))
        self.sync_views(refresh_panel=True)
        if box is not None and box.enabled:
            self._window.statusBar().showMessage(
                f"Cordon Box enabled ({box.width_hu:.0f} × {box.depth_hu:.0f} × {box.height_hu:.0f} HU · drag handles in 2D/3D)."
            )
        else:
            self._window.statusBar().showMessage("Cordon Box hidden (bounds saved in overlay).")

    def on_cordon_changed(self, cordon: object, record_history: bool = True) -> None:
        from core.scene import VmfCordonBox

        if not isinstance(cordon, VmfCordonBox):
            return
        if self._workspace.vmf_editing.set_cordon(cordon, record_history=bool(record_history)):
            self._map_editor.set_vmf_cordon(cordon)
            vp3d = self._get_viewport_3d()
            if vp3d is not None:
                vp3d.set_vmf_cordon(cordon)
            self._inspector.build_tab.set_cordon(cordon)
            if record_history:
                self._actions["undo"].setEnabled(self._workspace.can_undo)
                self._actions["redo"].setEnabled(self._workspace.can_redo)
                self._window.setWindowTitle(self._workspace.session.window_title(self._product_name))
                self._window.statusBar().showMessage(
                    f"Cordon Box resized: {cordon.width_hu:.0f} × {cordon.depth_hu:.0f} × {cordon.height_hu:.0f} HU (Ctrl+Z to undo)"
                )

    def on_cordon_fit_selection(self) -> None:
        box = self._workspace.vmf_editing.fit_cordon_to_selection()
        if box is not None:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(
                f"Fitted Cordon Box to selection ({box.width_hu:.0f} × {box.depth_hu:.0f} × {box.height_hu:.0f} HU)."
            )

    def on_cordon_fit_camera(self) -> None:
        be = self._workspace.scene_controller.vmf_backend
        if be is None:
            return
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            cam = vp3d.canvas.camera
            zs = max(0.05, float(vp3d.canvas.z_scale))
            pt = (float(cam.target_x), float(cam.target_y), float(cam.target_z) / zs)
        else:
            b = be.surface.bounds
            pt = (float(b.center_x), float(b.center_y), float(b.center_z))
        box = self._workspace.vmf_editing.fit_cordon_to_point(pt)
        if box is not None:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage(
                f"Centered Cordon Box on camera ({box.width_hu:.0f} × {box.depth_hu:.0f} × {box.height_hu:.0f} HU)."
            )

    def on_cordon_reset(self) -> None:
        box = self._workspace.vmf_editing.reset_cordon()
        if box is not None:
            self.sync_views(refresh_panel=True)
            self._window.statusBar().showMessage("Reset Cordon Box to scene center.")

    def on_compile_cordon(self) -> None:
        be = self._workspace.scene_controller.vmf_backend
        if be is None:
            return
        if be.overlay.cordon is None or not be.overlay.cordon.enabled:
            self._workspace.vmf_editing.toggle_cordon(True)
            self.sync_views(refresh_panel=True)
        self._workspace.set_compile_profile("fast_region_cordon")
        self._compile_vmf_scene()

    # ------------------------------------------------------------------ Inspection Layers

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
