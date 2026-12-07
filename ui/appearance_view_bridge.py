"""Qt worker lifecycle bridge for asynchronous in-game terrain appearance rendering (Stage 6c).

Manages the existing ``AppearanceWorker`` ``QThread`` (progressive 1024 -> 2048 px
rendering and fast prop-only compositing) and delivers rendered frames to
``MapEditor``, ``MinimapPreviewWidget``, and ``TerrainViewport3D``.

Holds zero domain or RGB side caches of its own: all cached RGB buffers, terrain
identity, resolution, and prop-key state reside exclusively in
:attr:`ui.editor_session.EditorSession.appearance_cache`.
"""

from __future__ import annotations

from threading import Event
from typing import TYPE_CHECKING, Callable

from PySide6.QtCore import QObject, Qt, QThread, Slot
from PySide6.QtWidgets import QApplication, QMainWindow

from .appearance_worker import (
    AppearanceRequest,
    AppearanceResult,
    AppearanceWorker,
    appearance_base_inputs,
    appearance_prop_key,
)
from .workspace_coordinator import WorkspaceCoordinator

if TYPE_CHECKING:
    from .map_editor import MapEditor
    from .minimap_dock import MinimapPreviewWidget
    from .viewport_3d import TerrainViewport3D


APPEARANCE_PREVIEW_PX = 1024
APPEARANCE_FULL_PX = 2048


class AppearanceViewBridge(QObject):
    """Pure Qt worker/view bridge synchronizing ``AppearanceWorker`` with ``EditorSession``."""

    def __init__(
        self,
        window: QMainWindow,
        workspace: WorkspaceCoordinator,
        *,
        map_editor: MapEditor,
        minimap_widget: MinimapPreviewWidget,
        get_viewport_3d: Callable[[], TerrainViewport3D | None],
        is_closing: Callable[[], bool],
        is_generation_running: Callable[[], bool],
        request_appearance_callback: Callable[[], None],
    ) -> None:
        super().__init__(window)
        self._window = window
        self._workspace = workspace
        self._map_editor = map_editor
        self._minimap_widget = minimap_widget
        self._get_viewport_3d = get_viewport_3d
        self._is_closing = is_closing
        self._is_generation_running = is_generation_running
        self._request_appearance_cb = request_appearance_callback

        self._thread: QThread | None = None
        self._worker: AppearanceWorker | None = None
        self._request: AppearanceRequest | None = None
        self._generation_id: int = 0
        self._cancel_event: Event | None = None

    @property
    def current_request(self) -> AppearanceRequest | None:
        return self._request

    @property
    def active_thread(self) -> QThread | None:
        return self._thread

    @active_thread.setter
    def active_thread(self, thread: QThread | None) -> None:
        self._thread = thread

    def cancel_active(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()

    def shutdown(self) -> None:
        self.cancel_active()
        if self._thread is not None and isinstance(self._thread, QThread) and self._thread.isRunning():
            self._thread.wait()

    def wait_for_appearance(self) -> None:
        """Wait for any running appearance render and any queued progressive upgrade."""

        while self._thread is not None:
            if isinstance(self._thread, QThread):
                self._thread.wait()
            QApplication.processEvents()

    def request_appearance(self) -> None:
        session = self._workspace.session
        ctrl = self._workspace.project_controller
        if self._is_closing() or ctrl.terrain_generation_pending:
            return
        state = ctrl.state
        terrain = state.terrain_result
        game_dir = session.game_dir
        previous = self._request
        views_pending = ctrl.terrain_views_pending
        props_ready = (not views_pending) or ctrl.has_cached_base_props()
        includes_generated = props_ready

        # When Stage A just committed and procedural props are ~90 ms away in Stage B1,
        # hold the previous textured frame rather than flashing a bare treeless map.
        if (
            terrain is not None
            and game_dir is not None
            and views_pending
            and not props_ready
            and self._is_generation_running()
            and float(state.terrain_settings.cover_density) > 0.0
        ):
            self._map_editor.set_appearance_pending(True)
            self._minimap_widget.set_appearance_pending(True)
            return

        same_base = (
            previous is not None
            and terrain is previous.terrain
            and appearance_base_inputs(state, game_dir) == previous.base_inputs
        )
        prop_key = appearance_prop_key(state, includes_generated_props=includes_generated)
        if same_base and prop_key == previous.prop_key:
            return

        cache = session.appearance_cache
        reuse_base_rgb = (
            cache.rgb_3d
            if same_base and cache.rgb_3d is not None and cache.terrain_ref is terrain
            else None
        )
        if terrain is None:
            placements = None
        elif ctrl.has_cached_base_props():
            placements = ctrl.prop_placements()
        elif views_pending:
            placements = ctrl.prop_placements(allow_compute=False)
        else:
            placements = None

        if terrain is None or game_dir is None:
            request = None
            cancel_event = None
        else:
            target_px = (
                cache.longest_side_px
                if reuse_base_rgb is not None and cache.longest_side_px > 0
                else APPEARANCE_PREVIEW_PX
            )
            self._generation_id += 1
            cancel_event = Event()
            request = AppearanceRequest(
                state,
                terrain,
                game_dir,
                longest_side_px=target_px,
                placements=placements,
                base_rgb=reuse_base_rgb,
                generation_id=self._generation_id,
                cancel_event=cancel_event,
                includes_generated_props=includes_generated,
            )

        if request is None and previous is None:
            return
        if self._cancel_event is not None:
            self._cancel_event.set()
        if request is None:
            self._generation_id += 1
        self._request = request
        self._cancel_event = cancel_event

        hold_visual = (
            request is not None
            and previous is not None
            and previous.game_dir == game_dir
            and (cache.terrain_ref is not None or self._map_editor.showing_game_look)
        )
        self._map_editor.set_appearance_pending(hold_visual)
        self._minimap_widget.set_appearance_pending(hold_visual)

        vp3d = self._get_viewport_3d()
        if not same_base:
            session.clear_appearance_cache()
            if vp3d is not None and not hold_visual:
                vp3d.set_appearance_rgb(None, terrain)
        if not same_base or reuse_base_rgb is None:
            cur_cache = session.appearance_cache
            self._map_editor.set_terrain_appearance(cur_cache.rgb_3d, cur_cache.terrain_ref)
            self._minimap_widget.set_appearance_image(
                self._map_editor.appearance_qimage, cur_cache.terrain_ref
            )
        if request is not None and self._thread is None:
            self._start_worker(request)

    def apply_2d_appearance_for_props(self, *, force: bool = False) -> None:
        session = self._workspace.session
        ctrl = self._workspace.project_controller
        cache = session.appearance_cache
        terrain = cache.terrain_ref
        if terrain is None or terrain is not ctrl.terrain_result:
            return
        show_props = bool(self._map_editor.overlay_flags.props)
        if not force and cache.props_shown == show_props:
            return
        if (
            not force
            and show_props
            and self._thread is not None
            and self._request is not None
            and cache.prop_key != self._request.prop_key
        ):
            return
        if show_props or cache.rgb_3d is None:
            rgb = cache.rgb_2d
            if rgb is None:
                return
        else:
            rgb = cache.rgb_3d

        session.bind_appearance_cache(
            rgb_2d=cache.rgb_2d,
            rgb_3d=cache.rgb_3d,
            terrain=terrain,
            prop_key=cache.prop_key,
            longest_side_px=cache.longest_side_px,
            props_shown=show_props,
        )
        self._map_editor.set_terrain_appearance(rgb, terrain)
        self._minimap_widget.set_appearance_image(
            self._map_editor.appearance_qimage, terrain
        )

    def _start_worker(self, request: AppearanceRequest) -> None:
        worker = AppearanceWorker(request)
        thread = QThread(self._window)
        worker.moveToThread(thread)
        worker.succeeded.connect(self._on_succeeded, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._on_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._worker = worker
        self._thread = thread
        self._map_editor.hint.show_text("Rendering the in-game look from the Empires textures…")
        thread.start()

    @Slot(object)
    def _on_succeeded(self, result: AppearanceResult) -> None:
        if (
            self._is_closing()
            or result.request is not self._request
            or result.request.generation_id != self._generation_id
        ):
            return
        session = self._workspace.session
        longest_px = max(result.image.rgb.shape[:2])
        session.bind_appearance_cache(
            rgb_2d=result.image.rgb,
            rgb_3d=result.image.rgb_without_props,
            terrain=result.request.terrain,
            prop_key=result.request.prop_key,
            longest_side_px=longest_px,
            props_shown=None,
        )
        if (
            bool(self._map_editor.overlay_flags.props) or result.image.rgb_without_props is None
        ) and result.qimage is not None:
            self._map_editor.stage_appearance_qimage(result.image.rgb, result.qimage)
        self._minimap_widget.set_appearance_pending(False)
        self.apply_2d_appearance_for_props(force=True)

        vp3d = self._get_viewport_3d()
        if vp3d is not None and not session.is_vmf_overlay_mode:
            vp3d.set_appearance_rgb(result.image.rgb_without_props, result.request.terrain)

        if (
            result.request.includes_generated_props
            and result.request.longest_side_px < APPEARANCE_FULL_PX
            and longest_px >= APPEARANCE_PREVIEW_PX
        ):
            self._generation_id += 1
            upgrade_cancel = Event()
            self._cancel_event = upgrade_cancel
            self._request = AppearanceRequest(
                result.request.state,
                result.request.terrain,
                result.request.game_dir,
                longest_side_px=APPEARANCE_FULL_PX,
                placements=result.request.placements,
                base_rgb=None,
                generation_id=self._generation_id,
                cancel_event=upgrade_cancel,
                includes_generated_props=True,
            )
            self._map_editor.hint.show_text("Terrain preview ready – refining detail…")
            return
        self._map_editor.hint.show_text("Terrain view previews materials, lighting, tracks and props.")

    @Slot(object, str)
    def _on_failed(self, request: AppearanceRequest, message: str) -> None:
        if (
            self._is_closing()
            or request is not self._request
            or request.generation_id != self._generation_id
        ):
            return
        self._workspace.session.clear_appearance_cache()
        self._map_editor.set_appearance_pending(False)
        self._minimap_widget.set_appearance_pending(False)
        self._minimap_widget.set_appearance_image(None, None)
        vp3d = self._get_viewport_3d()
        if vp3d is not None:
            vp3d.set_appearance_rgb(None, self._workspace.project_controller.terrain_result)
        self._map_editor.hint.show_text(f"In-game look unavailable: {message} – showing relief shading.")

    @Slot()
    def _on_finished(self) -> None:
        thread = self._thread
        worker = self._worker
        self._thread = None
        self._worker = None
        if thread is not None and isinstance(thread, QThread):
            thread.deleteLater()
        request = self._request
        if not self._is_closing() and request is not None and worker is not None and request is not worker.request:
            self._start_worker(request)
        elif not self._is_closing() and self._thread is None and self._map_editor._appearance_pending:
            self._request_appearance_cb()


__all__ = [
    "APPEARANCE_FULL_PX",
    "APPEARANCE_PREVIEW_PX",
    "AppearanceViewBridge",
]
