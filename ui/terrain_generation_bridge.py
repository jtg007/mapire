"""Qt worker and debounce-timer bridge for staged procedural terrain generation (Stage 6c).

Manages the existing ``TerrainWorkflowWorker`` ``QThread`` (Stage A terrain ->
Stage B1 props -> Stage B2 analysis/minimap/sightlines) and the 110 ms
``_auto_regen_timer`` debounce against :class:`ui.workspace_coordinator.WorkspaceCoordinator`.

Holds zero domain/project side caches and imports zero ``source.*`` or ``tools.*`` modules.
"""

from __future__ import annotations

from threading import Event
import time
from typing import TYPE_CHECKING, Any, Callable

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Slot
from PySide6.QtWidgets import QMainWindow, QMessageBox

from core import TerrainResult, generation_inputs

from .notifications import DesktopNotifier
from .terrain_worker import (
    TerrainPropsReadyResult,
    TerrainStageAResult,
    TerrainWorkflowFailure,
    TerrainWorkflowRequest,
    TerrainWorkflowResult,
    TerrainWorkflowWorker,
)
from .workspace_coordinator import WorkspaceCoordinator
from .workspace_io_snapshots import rush_timing_key

if TYPE_CHECKING:
    from .map_editor import MapEditor
    from .map_overlay import ActiveToolBanner
    from .terrain_panel import TerrainWorkflowPanel
    from .viewport_3d import TerrainViewport3D


class TerrainGenerationViewBridge(QObject):
    """Pure Qt worker/timer bridge connecting ``TerrainWorkflowWorker`` to ``WorkspaceCoordinator``."""

    def __init__(
        self,
        window: QMainWindow,
        workspace: WorkspaceCoordinator,
        *,
        debounce_ms: int,
        map_editor: MapEditor,
        terrain_workflow_panel: TerrainWorkflowPanel,
        active_tool_banner: ActiveToolBanner | None = None,
        get_viewport_3d: Callable[[], TerrainViewport3D | None],
        is_viewport_3d_active: Callable[[], bool],
        sync_viewport_3d_scene: Callable[[], None],
        get_notifier: Callable[[], DesktopNotifier],
        is_closing: Callable[[], bool],
        refresh_window: Callable[[], None],
        request_appearance: Callable[[], None],
        worker_factory: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(window)
        self._window = window
        self._workspace = workspace
        self._map_editor = map_editor
        self._terrain_panel = terrain_workflow_panel
        self._banner = active_tool_banner
        self._get_viewport_3d = get_viewport_3d
        self._is_viewport_3d_active = is_viewport_3d_active
        self._sync_viewport_3d_scene = sync_viewport_3d_scene
        self._get_notifier = get_notifier
        self._is_closing = is_closing
        self._refresh_window = refresh_window
        self._request_appearance = request_appearance
        self._worker_factory = worker_factory or TerrainWorkflowWorker

        self._running: bool = False
        self._started_at: float | None = None
        self._is_auto: bool = False
        self._thread: QThread | None = None
        self._worker: TerrainWorkflowWorker | None = None
        self._generation_id: int = 0
        self._cancel_event: Event | None = None
        self._stage_a_committed_id: int | None = None
        self._expected_terrain: TerrainResult | None = None
        self._committing_stage_a: bool = False
        self._regenerate_again_after_finish: bool = False

        self._auto_regen_timer = QTimer(window)
        self._auto_regen_timer.setSingleShot(True)
        self._auto_regen_timer.setInterval(debounce_ms)
        self._auto_regen_timer.timeout.connect(self._run_auto_update)

    @property
    def auto_regen_timer(self) -> QTimer:
        return self._auto_regen_timer

    @property
    def running(self) -> bool:
        return self._running

    @property
    def generation_id(self) -> int:
        return self._generation_id

    @generation_id.setter
    def generation_id(self, value: int) -> None:
        self._generation_id = int(value)

    @property
    def active_thread(self) -> Any:
        return self._thread

    @active_thread.setter
    def active_thread(self, thread: Any) -> None:
        self._thread = thread

    @property
    def active_worker(self) -> TerrainWorkflowWorker | None:
        return self._worker

    def cancel_active(self, *, bump_id: bool = True) -> None:
        if bump_id:
            self._generation_id += 1
        if self._cancel_event is not None:
            self._cancel_event.set()
        self._stage_a_committed_id = None

    def on_project_changed(self) -> None:
        """Cancel any stale in-flight generation worker when user edits supersede its inputs."""

        if not self._running or self._committing_stage_a or self._worker is None:
            return
        ctrl = self._workspace.project_controller
        req = self._worker.request
        terrain_replaced = ctrl.terrain_result is not self._expected_terrain
        revision_changed = (
            req.generation_revision is not None and ctrl.generation_revision != req.generation_revision
        ) or generation_inputs(ctrl.state) != generation_inputs(req.state)
        if terrain_replaced or revision_changed:
            self.cancel_active()

    def shutdown(self) -> None:
        self._auto_regen_timer.stop()
        self._regenerate_again_after_finish = False
        self.cancel_active()
        if self._thread is not None and isinstance(self._thread, QThread) and self._thread.isRunning():
            self._thread.wait()

    def schedule_auto_update(self) -> None:
        if self._is_closing():
            return
        ctrl = self._workspace.project_controller
        if ctrl.terrain_result is None or not ctrl.terrain_generation_pending:
            return
        self._map_editor.set_terrain_updating(True)
        if self._running:
            self.cancel_active()
            self._regenerate_again_after_finish = True
            return
        self._auto_regen_timer.start()

    def _run_auto_update(self) -> None:
        ctrl = self._workspace.project_controller
        if self._is_closing() or ctrl.terrain_result is None or not ctrl.terrain_generation_pending:
            self._map_editor.set_terrain_updating(False)
            return
        if self._banner is not None:
            self._banner.show_feedback("Updating terrain & cleared areas…")
        else:
            self._window.statusBar().showMessage("Updating terrain & cleared areas…", 4500)
        self.generate_terrain(auto=True)

    def on_random_variant_applied(self, message: str) -> None:
        self._window.statusBar().showMessage(message)
        if self._banner is not None:
            self._banner.show_feedback(message)
        if self._running:
            self.cancel_active()
            self._regenerate_again_after_finish = True
            return
        self.generate_terrain()

    def generate_terrain(self, _checked: bool = False, *, auto: bool = False) -> None:
        if self._running:
            return
        self._auto_regen_timer.stop()
        self._regenerate_again_after_finish = False
        if not self._terrain_panel.settings_panel.apply_controls_to_draft():
            if not auto:
                self._map_editor.set_terrain_updating(False)
                return
        ctrl = self._workspace.project_controller
        self._generation_id += 1
        generation_id = self._generation_id
        cancel_event = Event()
        self._cancel_event = cancel_event
        self._stage_a_committed_id = None
        self._expected_terrain = ctrl.terrain_result
        request = TerrainWorkflowRequest(
            ctrl.generation_state,
            generation_id=generation_id,
            generation_revision=ctrl.generation_revision,
            cancel_event=cancel_event,
        )
        self._running = True
        self._started_at = time.monotonic()
        self._is_auto = bool(auto)
        self._map_editor.set_terrain_updating(True)
        self._terrain_panel.set_generation_progress(8, "Shaping terrain…")
        self._refresh_window()

        worker = self._worker_factory(request)
        if not isinstance(worker, TerrainWorkflowWorker):
            # Test spy factory intercepted worker construction without returning a QObject worker.
            self._running = False
            self._map_editor.set_terrain_updating(False)
            return
        thread = QThread(self._window)
        worker.moveToThread(thread)
        worker.progress.connect(self._on_worker_progress, Qt.ConnectionType.QueuedConnection)
        worker.terrain_ready.connect(self.on_stage_a_ready, Qt.ConnectionType.QueuedConnection)
        worker.props_ready.connect(self.on_props_ready, Qt.ConnectionType.QueuedConnection)
        worker.succeeded.connect(self.on_succeeded, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self.on_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self.on_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._worker = worker
        self._thread = thread
        thread.start()

    @Slot(int, str)
    def _on_worker_progress(self, percent: int, label: str) -> None:
        self.on_progress(self._generation_id, percent, label)

    def on_progress(self, generation_id: int, percent: int, label: str) -> None:
        if self._is_closing() or not self._running or generation_id != self._generation_id:
            return
        self._terrain_panel.set_generation_progress(percent, label)

    @Slot(object)
    def on_stage_a_ready(self, stage_a: TerrainStageAResult) -> None:
        if self._is_closing() or self._thread is None or stage_a.request.generation_id != self._generation_id:
            return
        self._committing_stage_a = True
        try:
            committed = self._workspace.project_controller.commit_terrain_stage_a(
                stage_a.request.state,
                stage_a.terrain,
                generation_revision=stage_a.request.generation_revision,
            )
        finally:
            self._committing_stage_a = False
        if not committed:
            self.cancel_active()
            self._regenerate_again_after_finish = True
            self._window.statusBar().showMessage(
                "Terrain generation finished for an older project snapshot; updating…"
            )
            return
        self._stage_a_committed_id = stage_a.request.generation_id
        self._expected_terrain = stage_a.terrain
        self._map_editor.set_terrain_updating(False)
        self._window.statusBar().showMessage("Terrain generated; finishing analysis, minimap, and props…")
        if self._banner is not None:
            self._banner.show_feedback("Terrain & cleared areas updated")

    @Slot(object)
    def on_props_ready(self, props_ready: TerrainPropsReadyResult) -> None:
        if self._is_closing() or self._thread is None or props_ready.request.generation_id != self._generation_id:
            return
        ctrl = self._workspace.project_controller
        if ctrl.attach_base_props(props_ready.terrain, props_ready.base_props):
            self._map_editor.update()
            vp3d = self._get_viewport_3d()
            if vp3d is not None:
                if (
                    self._is_viewport_3d_active()
                    and vp3d._terrain is props_ready.terrain
                    and vp3d.canvas._scene_backend is None
                ):
                    vp3d.update_props_only(ctrl.state, props_ready.terrain)
                else:
                    self._workspace.session.invalidate_viewport_3d_sync()
                    self._sync_viewport_3d_scene()
            self._request_appearance()

    def _notify_manual_terrain_ready(self) -> None:
        if (
            not self._is_auto
            and not self._window.isActiveWindow()
            and self._started_at is not None
            and (time.monotonic() - self._started_at) >= 2.5
        ):
            self._get_notifier().notify(
                "Mapire — Terrain Ready",
                f"{self._workspace.project_controller.state.map_name} terrain generation finished.",
                level="info",
            )

    @Slot(object)
    def on_succeeded(self, result: TerrainWorkflowResult) -> None:
        if self._is_closing() or self._thread is None or result.request.generation_id != self._generation_id:
            return
        ctrl = self._workspace.project_controller
        session = self._workspace.session
        expected_rush_key = rush_timing_key(ctrl.document_revision, result.request.state, result.terrain)
        if (
            self._stage_a_committed_id == result.request.generation_id
            and ctrl.state.terrain_result is result.terrain
        ):
            if session.current_rush_timing_key() == expected_rush_key:
                session.bind_rush_timing(expected_rush_key, ctrl.state, result.terrain, result.rush_timing)
            ctrl.attach_terrain_views(
                result.terrain,
                terrain_analysis=result.analysis,
                minimap_result=result.minimap,
                sightlines=result.sightlines,
                base_props=result.base_props,
                source_state=result.request.state,
            )
            self._terrain_panel.finish_generation_progress(success=True)
            self._notify_manual_terrain_ready()
            self._window.statusBar().showMessage("Terrain generated; preview, analysis, and minimap updated.")
            return
        committed = ctrl.attach_terrain_result(
            result.terrain,
            generation_revision=result.request.generation_revision,
            generation_state=result.request.state,
            terrain_analysis=result.analysis,
            minimap_result=result.minimap,
            sightlines=result.sightlines,
            base_props=result.base_props,
        )
        if not committed:
            self._regenerate_again_after_finish = True
            self._window.statusBar().showMessage(
                "Terrain generation finished for an older project snapshot; updating…"
            )
            return
        if session.current_rush_timing_key() == expected_rush_key:
            session.bind_rush_timing(expected_rush_key, ctrl.state, result.terrain, result.rush_timing)
            self._refresh_window()
        self._terrain_panel.finish_generation_progress(success=True)
        self._notify_manual_terrain_ready()
        self._window.statusBar().showMessage("Terrain generated; preview, analysis, and minimap updated.")
        if self._banner is not None:
            self._banner.show_feedback("Terrain & cleared areas updated")

    @Slot(object)
    def on_failed(self, failure: TerrainWorkflowFailure) -> None:
        if self._is_closing() or failure.request.generation_id != self._generation_id:
            return
        ctrl = self._workspace.project_controller
        if ctrl.terrain_views_pending:
            ctrl.clear_terrain_views_pending()
        self._terrain_panel.finish_generation_progress(success=False)
        self._window.statusBar().showMessage(f"Terrain generation failed: {failure.message}")
        QMessageBox.critical(self._window, "Terrain generation failed", failure.message)

    @Slot()
    def on_finished(self) -> None:
        self._running = False
        thread = self._thread
        self._worker = None
        self._thread = None
        self._cancel_event = None
        self._stage_a_committed_id = None
        self._expected_terrain = None
        ctrl = self._workspace.project_controller
        if ctrl.terrain_views_pending:
            ctrl.clear_terrain_views_pending()
        if thread is not None and isinstance(thread, QThread):
            thread.deleteLater()
        if (
            not self._is_closing()
            and self._regenerate_again_after_finish
            and (ctrl.terrain_result is None or ctrl.terrain_generation_pending)
        ):
            self._regenerate_again_after_finish = False
            self.generate_terrain()
            return
        self._regenerate_again_after_finish = False
        self._map_editor.set_terrain_updating(False)
        self._refresh_window()
        if not self._is_closing() and self._map_editor._appearance_pending:
            self._request_appearance()


__all__ = ["TerrainGenerationViewBridge"]
