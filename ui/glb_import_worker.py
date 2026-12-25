"""Cancellable background ``QThread`` workers for Direct ``.glb`` inspection & compilation.

Guarantees **0 synchronous disk I/O or StudioMDL blocking** on the Qt main thread.
Imports only ``core``, ``PySide6``, and :mod:`ui.mprefab_service` (0 ``source.*`` or ``tools.*``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any, Callable, Sequence

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot

from core import MprefabDefinition

from .mprefab_service import (
    DEFAULT_GLB_SCALE_PRESET,
    GlbImportOutcome,
    MprefabLibraryService,
)


@dataclass(frozen=True)
class _GlbInspectJob:
    job_id: int
    glb_path: Path
    asset_id: str | None
    scale_preset: str | float
    collision_mode: str
    cancel_event: Event


class _GlbInspectWorker(QObject):
    completed = Signal(int, object, str)  # (job_id, GlbInspectionReport | None, err)
    finished = Signal()

    def __init__(self, service: MprefabLibraryService, job: _GlbInspectJob) -> None:
        super().__init__()
        self._service = service
        self._job = job

    @Slot()
    def run(self) -> None:
        report: Any = None
        err = ""
        try:
            if not self._job.cancel_event.is_set():
                report = self._service.inspect_glb(
                    self._job.glb_path,
                    asset_id=self._job.asset_id,
                    scale_preset=self._job.scale_preset,
                    collision_mode=self._job.collision_mode,
                )
        except Exception as exc:
            err = str(exc)
        finally:
            if not self._job.cancel_event.is_set():
                self.completed.emit(self._job.job_id, report, err)
            self.finished.emit()


@dataclass(frozen=True)
class _GlbCompileJob:
    glb_path: Path
    asset_id: str | None
    output_path: Path | None
    cache_root: Path | None
    scale_preset: str | float
    collision_mode: str
    kind: str
    surfaceprop: str
    max_texture_px: int
    force_rebuild: bool
    game_dir: Path | None
    studiomdl_executable: Path | None
    imported_defs: tuple[MprefabDefinition, ...]
    auto_place: bool
    hot_reload: bool
    cancel_event: Event
    compile_runner: Callable[..., Any] | None = None


class _GlbCompileWorker(QObject):
    completed = Signal(object, bool, bool)  # (GlbImportOutcome, auto_place, hot_reload)
    finished = Signal()

    def __init__(self, service: MprefabLibraryService, job: _GlbCompileJob) -> None:
        super().__init__()
        self._service = service
        self._job = job

    @Slot()
    def run(self) -> None:
        outcome = GlbImportOutcome(ok=False, error="Cancelled", error_code="CANCELLED")
        try:
            if not self._job.cancel_event.is_set():
                outcome = self._service.compile_glb_to_mprefab(
                    self._job.glb_path,
                    asset_id=self._job.asset_id,
                    output_path=self._job.output_path,
                    cache_root=self._job.cache_root,
                    scale_preset=self._job.scale_preset,
                    collision_mode=self._job.collision_mode,
                    kind=self._job.kind,
                    surfaceprop=self._job.surfaceprop,
                    max_texture_px=self._job.max_texture_px,
                    force_rebuild=self._job.force_rebuild,
                    game_dir=self._job.game_dir,
                    studiomdl_executable=self._job.studiomdl_executable,
                    imported_defs=self._job.imported_defs,
                    compile_runner=self._job.compile_runner,
                )
        except Exception as exc:
            outcome = GlbImportOutcome(ok=False, error=str(exc), error_code="GLB_IMPORT_ERROR")
        finally:
            if not self._job.cancel_event.is_set():
                self.completed.emit(outcome, self._job.auto_place, self._job.hot_reload)
            self.finished.emit()


class GlbImportRunner(QObject):
    """Cancellable off-thread runner for ``.glb`` inspection and ``.glb -> .mprefab`` compilation."""

    inspect_completed = Signal(object, str)  # (GlbInspectionReport | None, error_text)
    compile_completed = Signal(object, bool, bool)  # (GlbImportOutcome, auto_place, hot_reload)
    status_changed = Signal(str)

    def __init__(
        self,
        service: MprefabLibraryService,
        parent: QObject | None = None,
        *,
        compile_runner: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._compile_runner = compile_runner
        self._closing = False

        # Latest-wins inspect worker
        self._inspect_id = 0
        self._inspect_thread: QThread | None = None
        self._inspect_worker: _GlbInspectWorker | None = None
        self._active_inspect: _GlbInspectJob | None = None
        self._pending_inspect: _GlbInspectJob | None = None

        # Single-flight compile worker
        self._compile_thread: QThread | None = None
        self._compile_worker: _GlbCompileWorker | None = None
        self._compile_cancel: Event | None = None

    @property
    def is_compiling(self) -> bool:
        return self._compile_thread is not None

    @property
    def is_inspecting(self) -> bool:
        return self._inspect_thread is not None

    def set_compile_runner(self, runner: Callable[..., Any] | None) -> None:
        """Inject a mock compile runner (used by headless/unit tests)."""

        self._compile_runner = runner

    def start_inspect(
        self,
        glb_path: str | Path,
        *,
        asset_id: str | None = None,
        scale_preset: str | float = DEFAULT_GLB_SCALE_PRESET,
        collision_mode: str = "auto",
    ) -> int:
        if self._closing:
            return 0
        self._inspect_id += 1
        job = _GlbInspectJob(
            job_id=self._inspect_id,
            glb_path=Path(glb_path),
            asset_id=asset_id,
            scale_preset=scale_preset,
            collision_mode=collision_mode,
            cancel_event=Event(),
        )
        if self._inspect_thread is not None:
            if self._active_inspect is not None:
                self._active_inspect.cancel_event.set()
            self._pending_inspect = job
            return job.job_id
        self._start_inspect_job(job)
        return job.job_id

    def _start_inspect_job(self, job: _GlbInspectJob) -> None:
        worker = _GlbInspectWorker(self._service, job)
        thread = QThread(self)
        worker.moveToThread(thread)
        worker.completed.connect(self._on_inspect_completed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._on_inspect_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._inspect_worker = worker
        self._inspect_thread = thread
        self._active_inspect = job
        thread.start()

    @Slot(int, object, str)
    def _on_inspect_completed(self, job_id: int, report: Any, err: str) -> None:
        if self._closing or self._active_inspect is None or job_id != self._active_inspect.job_id:
            return
        self.inspect_completed.emit(report, err)

    @Slot()
    def _on_inspect_finished(self) -> None:
        thread = self._inspect_thread
        self._inspect_worker = None
        self._inspect_thread = None
        self._active_inspect = None
        if thread is not None and isinstance(thread, QThread):
            thread.deleteLater()
        nxt = self._pending_inspect
        self._pending_inspect = None
        if not self._closing and nxt is not None:
            self._start_inspect_job(nxt)

    def start_compile(
        self,
        glb_path: str | Path,
        *,
        asset_id: str | None = None,
        output_path: str | Path | None = None,
        cache_root: str | Path | None = None,
        scale_preset: str | float = DEFAULT_GLB_SCALE_PRESET,
        collision_mode: str = "auto",
        kind: str = "auto",
        surfaceprop: str = "concrete",
        max_texture_px: int = 1024,
        force_rebuild: bool = False,
        game_dir: str | Path | None = None,
        studiomdl_executable: str | Path | None = None,
        imported_defs: Sequence[MprefabDefinition] = (),
        auto_place: bool = True,
        hot_reload: bool = False,
    ) -> bool:
        if self._closing or self._compile_thread is not None:
            return False
        gp = Path(glb_path)
        cancel = Event()
        job = _GlbCompileJob(
            glb_path=gp,
            asset_id=asset_id,
            output_path=Path(output_path) if output_path is not None else None,
            cache_root=Path(cache_root) if cache_root is not None else None,
            scale_preset=scale_preset,
            collision_mode=collision_mode,
            kind=kind,
            surfaceprop=surfaceprop,
            max_texture_px=int(max_texture_px),
            force_rebuild=bool(force_rebuild),
            game_dir=Path(game_dir) if game_dir is not None else None,
            studiomdl_executable=Path(studiomdl_executable) if studiomdl_executable is not None else None,
            imported_defs=tuple(imported_defs),
            auto_place=bool(auto_place),
            hot_reload=bool(hot_reload),
            cancel_event=cancel,
            compile_runner=self._compile_runner,
        )
        worker = _GlbCompileWorker(self._service, job)
        thread = QThread(self)
        worker.moveToThread(thread)
        worker.completed.connect(self._on_compile_completed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._on_compile_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._compile_cancel = cancel
        self._compile_worker = worker
        self._compile_thread = thread
        verb = "Hot-reloading" if hot_reload else "Importing"
        self.status_changed.emit(f"{verb} {gp.name} (PBR -> DX9 + collision audit)…")
        thread.start()
        return True

    @Slot(object, bool, bool)
    def _on_compile_completed(self, outcome: GlbImportOutcome, auto_place: bool, hot_reload: bool) -> None:
        if not self._closing:
            self.compile_completed.emit(outcome, auto_place, hot_reload)

    @Slot()
    def _on_compile_finished(self) -> None:
        thread = self._compile_thread
        self._compile_worker = None
        self._compile_thread = None
        self._compile_cancel = None
        if thread is not None and isinstance(thread, QThread):
            thread.deleteLater()

    def wait_for_idle(self, timeout_ms: int = 10000) -> None:
        ms = max(50, int(timeout_ms))
        if self._inspect_thread is not None and self._inspect_thread.isRunning():
            self._inspect_thread.wait(ms)
        if self._compile_thread is not None and self._compile_thread.isRunning():
            self._compile_thread.wait(ms)

    def shutdown(self) -> None:
        self._closing = True
        self._pending_inspect = None
        if self._active_inspect is not None:
            self._active_inspect.cancel_event.set()
        if self._compile_cancel is not None:
            self._compile_cancel.set()
        for thr in (self._inspect_thread, self._compile_thread):
            if thr is not None:
                thr.quit()
                thr.wait(3000)
        self._inspect_worker = None
        self._inspect_thread = None
        self._active_inspect = None
        self._compile_worker = None
        self._compile_thread = None
        self._compile_cancel = None


__all__ = ["GlbImportRunner"]
