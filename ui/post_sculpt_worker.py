"""Debounced background Qt worker and coalescing bridge for post-sculpt refreshes (AP 9c).

Offloads heavy post-sculpt derived views (sightlines, terrain analysis, minimap)
and optional 3D GPU splat/texture + grass tuft generation off the Qt main thread
behind a single-shot debounce timer and single-flight ``QThread`` worker.

Worker ``QObject``s remain owned by Python only; only ``thread.deleteLater()`` is
scheduled in ``_on_finished`` (per ``tests/test_qt_worker_ownership.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Callable

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtWidgets import QApplication, QMainWindow

from core import (
    CoreError,
    MinimapResult,
    MinimapSettings,
    ProjectState,
    PropZoneKind,
    TerrainAnalysisResult,
    TerrainResult,
    analyze_terrain,
    render_minimap,
)
from core.analysis.sightlines import SightlineResult, analyze_sightlines
from core.props import PropPlacement
from source.preview_assets import TerrainGPUAssets, build_terrain_gpu_assets
from source.skybox_assets import gui_starter_profile

from .gl_shadows_3d import GrassTuftMesh, build_grass_tuft_mesh
from .workspace_coordinator import WorkspaceCoordinator

if TYPE_CHECKING:
    from .viewport_3d import TerrainViewport3D


DEFAULT_POST_SCULPT_DEBOUNCE_MS = 200


@dataclass(frozen=True)
class PostSculptRefreshSnapshot:
    """Immutable snapshot passed to :class:`PostSculptRefreshWorker`."""

    job_id: int
    state: ProjectState
    terrain: TerrainResult
    placements: tuple[PropPlacement, ...]
    game_dir: Path | None
    include_3d_gpu: bool
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)


@dataclass(frozen=True)
class PostSculptRefreshResult:
    """Immutable background refresh payload delivered to the Qt main thread."""

    snapshot: PostSculptRefreshSnapshot
    analysis: TerrainAnalysisResult | None
    minimap: MinimapResult | None
    sightlines: SightlineResult | None
    gpu_assets: TerrainGPUAssets | None
    grass_mesh: GrassTuftMesh | None


class PostSculptRefreshWorker(QObject):
    """Stateless worker evaluating one :class:`PostSculptRefreshSnapshot` on a ``QThread``."""

    succeeded = Signal(object)
    finished = Signal()

    def __init__(self, snapshot: PostSculptRefreshSnapshot) -> None:
        super().__init__()
        self._snapshot = snapshot

    @property
    def snapshot(self) -> PostSculptRefreshSnapshot:
        return self._snapshot

    def cancel(self) -> None:
        self._snapshot.cancel_event.set()

    @Slot()
    def run(self) -> None:
        try:
            snap = self._snapshot
            cancel_event = snap.cancel_event
            if cancel_event.is_set():
                return
            state = snap.state
            terrain = snap.terrain

            # Step 1: Sightlines
            try:
                sightlines: SightlineResult | None = analyze_sightlines(state, terrain)
            except (CoreError, ValueError):
                sightlines = None
            if cancel_event.is_set():
                return

            # Step 2: Terrain analysis
            try:
                analysis: TerrainAnalysisResult | None = analyze_terrain(
                    state,
                    terrain,
                    settings=state.terrain_analysis_settings,
                )
            except (CoreError, ValueError):
                analysis = None
            if cancel_event.is_set():
                return

            # Step 3: Minimap
            try:
                minimap: MinimapResult | None = render_minimap(
                    state,
                    terrain,
                    MinimapSettings(state.minimap_width_px, state.minimap_height_px),
                )
            except (CoreError, ValueError):
                minimap = None
            if cancel_event.is_set():
                return

            # Step 4 & 5: Optional 3D GPU splat/textures + grass tuft mesh
            gpu_assets: TerrainGPUAssets | None = None
            grass_mesh: GrassTuftMesh | None = None
            if snap.include_3d_gpu:
                eff_state = state if state.terrain_result is terrain else replace(state, terrain_result=terrain)
                profile = gui_starter_profile(eff_state)
                gpu_assets = build_terrain_gpu_assets(
                    eff_state,
                    terrain,
                    profile,
                    snap.game_dir,
                    placements=snap.placements,
                    control_size_px=1024,
                    max_texture_px=1024,
                )
                if cancel_event.is_set():
                    return
                excl_zones = tuple(z for z in eff_state.prop_zones if z.kind == PropZoneKind.EXCLUSION)
                grass_mesh = build_grass_tuft_mesh(
                    terrain.heightfield,
                    style=eff_state.terrain_settings.style,
                    water_level_hu=terrain.water_level_hu,
                    seed=eff_state.seed,
                    splat_rgba=gpu_assets.splat_rgba if gpu_assets is not None else None,
                    structures=eff_state.structures,
                    exclusion_zones=excl_zones,
                    erase_strokes=eff_state.foliage_erase_strokes,
                    textures=eff_state.textures,
                )
                if cancel_event.is_set():
                    return

            self.succeeded.emit(
                PostSculptRefreshResult(
                    snapshot=snap,
                    analysis=analysis,
                    minimap=minimap,
                    sightlines=sightlines,
                    gpu_assets=gpu_assets,
                    grass_mesh=grass_mesh,
                )
            )
        finally:
            self.finished.emit()


class PostSculptRefreshBridge(QObject):
    """Debounced, coalescing single-flight bridge for post-sculpt views and 3D GPU/grass assets."""

    def __init__(
        self,
        window: QMainWindow,
        workspace: WorkspaceCoordinator,
        *,
        get_viewport_3d: Callable[[], TerrainViewport3D | None],
        is_closing: Callable[[], bool],
        debounce_ms: int = DEFAULT_POST_SCULPT_DEBOUNCE_MS,
        worker_factory: Callable[[PostSculptRefreshSnapshot], PostSculptRefreshWorker] | None = None,
    ) -> None:
        super().__init__(window)
        self._window = window
        self._workspace = workspace
        self._get_viewport_3d = get_viewport_3d
        self._is_closing = is_closing
        self._worker_factory = worker_factory or PostSculptRefreshWorker

        self._job_id: int = 0
        self._thread: QThread | None = None
        self._worker: PostSculptRefreshWorker | None = None
        self._active_snapshot: PostSculptRefreshSnapshot | None = None
        self._pending_snapshot: PostSculptRefreshSnapshot | None = None
        self._pending_include_3d_gpu: bool = False
        self._scheduled_terrain: TerrainResult | None = None

        self._debounce_timer = QTimer(window)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.setInterval(max(0, int(debounce_ms)))
        self._debounce_timer.timeout.connect(self._start_debounced_refresh)

    @property
    def debounce_timer(self) -> QTimer:
        return self._debounce_timer

    @property
    def running(self) -> bool:
        return self._thread is not None

    @property
    def has_pending_work(self) -> bool:
        return (
            self._debounce_timer.isActive()
            or self._thread is not None
            or self._pending_snapshot is not None
        )

    def is_obsolete_for(self, terrain: TerrainResult | None) -> bool:
        """Return True when active or scheduled post-sculpt work targets a different terrain."""

        if terrain is None:
            return self.has_pending_work
        if self._active_snapshot is not None and self._active_snapshot.terrain is not terrain:
            return True
        if self._pending_snapshot is not None and self._pending_snapshot.terrain is not terrain:
            return True
        if self._debounce_timer.isActive() and self._scheduled_terrain is not terrain:
            return True
        return False

    def schedule_refresh(self, *, include_3d_gpu: bool = False) -> None:
        """Record 3D GPU need, cancel outdated work, and restart the debounce timer."""

        if self._is_closing():
            return
        if self._workspace.session.is_vmf_overlay_mode:
            self.cancel_active()
            return
        ctrl = self._workspace.project_controller
        terrain = ctrl.terrain_result
        if terrain is None or ctrl.terrain_generation_pending:
            self.cancel_active()
            return
        self._pending_include_3d_gpu = self._pending_include_3d_gpu or bool(include_3d_gpu)
        self._scheduled_terrain = terrain
        if (
            self._active_snapshot is not None
            and not self._debounce_timer.isActive()
            and self._pending_snapshot is None
            and self._active_snapshot.terrain is terrain
            and self._active_snapshot.state == ctrl.state
            and (self._active_snapshot.include_3d_gpu or not self._pending_include_3d_gpu)
        ):
            return
        if self._active_snapshot is not None:
            self._job_id += 1
            self._active_snapshot.cancel_event.set()
        self._pending_snapshot = None
        self._debounce_timer.start()

    def cancel_active(self) -> None:
        """Stop debounce timer, bump job revision, cancel any in-flight worker, and clear queued work."""

        self._debounce_timer.stop()
        self._job_id += 1
        self._pending_snapshot = None
        self._pending_include_3d_gpu = False
        self._scheduled_terrain = None
        if self._active_snapshot is not None:
            self._active_snapshot.cancel_event.set()

    def wait_for_refresh(self) -> None:
        """Deterministically trigger any pending debounce timer and drain in-flight post-sculpt work."""

        while (
            self._debounce_timer.isActive()
            or self._thread is not None
            or self._pending_snapshot is not None
        ):
            if self._debounce_timer.isActive():
                self._debounce_timer.stop()
                self._start_debounced_refresh()
            if isinstance(self._thread, QThread):
                self._thread.wait()
            elif self._thread is not None:
                self._thread = None
            QApplication.processEvents()

    def flush_sync(self) -> bool:
        """Cancel pending async work and synchronously materialize deferred views and 3D GPU/grass."""

        self.cancel_active()
        while self._thread is not None:
            thread = self._thread
            if isinstance(thread, QThread):
                if thread.isRunning():
                    thread.quit()
                thread.wait()
            else:
                self._thread = None
            QApplication.processEvents()
        flushed = False
        vp3d = self._get_viewport_3d()
        if vp3d is not None and vp3d.has_deferred_gpu_grass():
            if vp3d.flush_deferred_gpu_and_grass_sync():
                flushed = True
        ctrl = self._workspace.project_controller
        if ctrl.flush_pending_terrain_views():
            flushed = True
        return flushed

    def shutdown(self) -> None:
        """Stop debounce timer, cancel any running worker, and join the thread cleanly."""

        self.cancel_active()
        if self._thread is not None and isinstance(self._thread, QThread) and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait()

    def _start_debounced_refresh(self) -> None:
        include_3d_gpu = self._pending_include_3d_gpu
        self._pending_include_3d_gpu = False
        self._scheduled_terrain = None
        if self._is_closing():
            return
        session = self._workspace.session
        if session.is_vmf_overlay_mode:
            return
        ctrl = self._workspace.project_controller
        terrain = ctrl.terrain_result
        if terrain is None or ctrl.terrain_generation_pending:
            return
        vp3d = self._get_viewport_3d()
        if vp3d is not None and vp3d.has_deferred_gpu_grass():
            include_3d_gpu = True
        self._job_id += 1
        snapshot = PostSculptRefreshSnapshot(
            job_id=self._job_id,
            state=ctrl.state,
            terrain=terrain,
            placements=ctrl.prop_placements(),
            game_dir=session.game_dir,
            include_3d_gpu=include_3d_gpu,
            cancel_event=Event(),
        )
        if self._thread is not None:
            if self._active_snapshot is not None:
                self._active_snapshot.cancel_event.set()
            self._pending_snapshot = snapshot
            return
        self._start_worker(snapshot)

    def _start_worker(self, snapshot: PostSculptRefreshSnapshot) -> None:
        worker = self._worker_factory(snapshot)
        thread = QThread(self._window)
        worker.moveToThread(thread)
        worker.succeeded.connect(self._on_succeeded, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._active_snapshot = snapshot
        self._worker = worker
        self._thread = thread
        thread.start()

    @Slot(object)
    def _on_succeeded(self, result: PostSculptRefreshResult) -> None:
        if self._is_closing():
            return
        snap = result.snapshot
        if snap.job_id != self._job_id:
            return
        if self._workspace.session.is_vmf_overlay_mode:
            return
        ctrl = self._workspace.project_controller
        if ctrl.terrain_result is not snap.terrain:
            return
        if snap.include_3d_gpu or result.gpu_assets is not None or result.grass_mesh is not None:
            vp3d = self._get_viewport_3d()
            if vp3d is not None and vp3d._terrain is snap.terrain:
                vp3d.apply_deferred_gpu_and_grass(
                    snap.terrain,
                    result.gpu_assets,
                    result.grass_mesh,
                )
        ctrl.attach_terrain_views(
            snap.terrain,
            terrain_analysis=result.analysis,
            minimap_result=result.minimap,
            sightlines=result.sightlines,
            source_state=snap.state,
        )

    @Slot()
    def _on_finished(self) -> None:
        thread = self._thread
        self._thread = None
        self._worker = None
        self._active_snapshot = None
        if thread is not None and isinstance(thread, QThread):
            thread.deleteLater()
        next_snapshot = self._pending_snapshot
        self._pending_snapshot = None
        if not self._is_closing() and next_snapshot is not None:
            session = self._workspace.session
            ctrl = self._workspace.project_controller
            if (
                session.is_procedural_mode
                and ctrl.terrain_result is next_snapshot.terrain
                and next_snapshot.job_id == self._job_id
            ):
                self._start_worker(next_snapshot)


__all__ = [
    "DEFAULT_POST_SCULPT_DEBOUNCE_MS",
    "PostSculptRefreshBridge",
    "PostSculptRefreshResult",
    "PostSculptRefreshSnapshot",
    "PostSculptRefreshWorker",
]
