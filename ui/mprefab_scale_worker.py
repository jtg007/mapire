"""Cancellable background QThread worker for prewarming scaled ``.mprefab`` StudioMDL caches.

Guarantees **0 synchronous disk I/O or UI stalls** on the Qt main thread while warming
content-addressed SHA-256 baked ``.mdl``/``.vvd``/``.vtx``/``.phy`` variants off-thread.

Imports only ``core``, ``PySide6``, and :mod:`ui.mprefab_service` (0 ``source.*`` or ``tools.*``).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import os
from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot

from core import MprefabDefinition, MprefabInstance, ProjectState, is_identity_scale, quantize_mprefab_scale

from .mprefab_service import (
    MprefabLibraryService,
    bake_scaled_mprefab_variant,
    get_mprefab_bake_status,
)


@dataclass(frozen=True)
class _ScaleBakeJob:
    bundle_path: Path
    scale: float
    game_dir: Path | None
    compiler_executable: Path | None
    studiomdl_executable: Path | None
    cache_root: Path | None
    cancel_event: Event


class _ScaleBakeWorker(QObject):
    completed = Signal(object, bool, str, bool)  # (_ScaleBakeJob, ok, model_path_or_err, cache_hit)
    finished = Signal()

    def __init__(self, job: _ScaleBakeJob) -> None:
        super().__init__()
        self._job = job

    @Slot()
    def run(self) -> None:
        ok = False
        detail = ""
        cache_hit = False
        try:
            if self._job.cancel_event.is_set():
                return
            res = bake_scaled_mprefab_variant(
                self._job.bundle_path,
                self._job.scale,
                cache_root=self._job.cache_root,
                game_dir=self._job.game_dir,
                compiler_executable=self._job.compiler_executable,
                studiomdl_executable=self._job.studiomdl_executable,
            )
            ok = True
            detail = res.model_path
            cache_hit = bool(res.cache_hit)
        except Exception as exc:
            ok = False
            detail = str(exc)
        finally:
            if not self._job.cancel_event.is_set():
                self.completed.emit(self._job, ok, detail, cache_hit)
            self.finished.emit()


class MprefabScaleBakeRunner(QObject):
    """Deduplicated, cancellable ``QThread`` prewarm queue for scaled ``.mprefab`` variants."""

    bake_completed = Signal(str, float, bool, str, bool)  # (bundle_path, scale, ok, model_path_or_err, cache_hit)

    def __init__(
        self,
        service: MprefabLibraryService | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service or MprefabLibraryService()
        self._closing = False
        self._thread: QThread | None = None
        self._worker: _ScaleBakeWorker | None = None
        self._inflight: _ScaleBakeJob | None = None
        self._queue: deque[_ScaleBakeJob] = deque()
        self._queued_keys: set[tuple[str, float]] = set()

    @property
    def is_running(self) -> bool:
        return self._thread is not None

    @staticmethod
    def _job_key(bundle_path: str | Path, scale: float) -> tuple[str, float]:
        norm = os.path.normcase(os.path.normpath(os.path.abspath(str(bundle_path))))
        return (norm, quantize_mprefab_scale(scale))

    def enqueue_prewarm(
        self,
        bundle_path: str | Path | None,
        scale: float,
        *,
        game_dir: str | Path | None = None,
        compiler_executable: str | Path | None = None,
        studiomdl_executable: str | Path | None = None,
        cache_root: str | Path | None = None,
    ) -> bool:
        """Schedule off-thread cache prewarm for ``(bundle_path, scale)`` (no-op for ``1.00×``)."""

        if self._closing or not bundle_path:
            return False
        q_scale = quantize_mprefab_scale(scale)
        if is_identity_scale(q_scale):
            return False
        key = self._job_key(bundle_path, q_scale)
        if get_mprefab_bake_status(key[0], q_scale) == "cached":
            return False
        if key in self._queued_keys:
            return False
        if self._inflight is not None and self._job_key(self._inflight.bundle_path, self._inflight.scale) == key:
            return False
        job = _ScaleBakeJob(
            bundle_path=Path(key[0]),
            scale=q_scale,
            game_dir=Path(game_dir).resolve() if game_dir else None,
            compiler_executable=Path(compiler_executable).resolve() if compiler_executable else None,
            studiomdl_executable=Path(studiomdl_executable).resolve() if studiomdl_executable else None,
            cache_root=Path(cache_root).resolve() if cache_root else None,
            cancel_event=Event(),
        )
        if self._thread is not None:
            self._queue.append(job)
            self._queued_keys.add(key)
        else:
            self._start_job(job)
        return True

    def cancel_all(self) -> None:
        """Cancel all queued and in-flight scale prewarm jobs cleanly."""

        self._queue.clear()
        self._queued_keys.clear()
        if self._inflight is not None:
            self._inflight.cancel_event.set()

    def _start_job(self, job: _ScaleBakeJob) -> None:
        worker = _ScaleBakeWorker(job)
        thread = QThread(self)
        worker.moveToThread(thread)
        worker.completed.connect(self._on_completed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._worker = worker
        self._thread = thread
        self._inflight = job
        thread.start()

    @Slot(object, bool, str, bool)
    def _on_completed(self, job: _ScaleBakeJob, ok: bool, detail: str, cache_hit: bool) -> None:
        if self._closing:
            return
        self.bake_completed.emit(str(job.bundle_path), float(job.scale), bool(ok), str(detail), bool(cache_hit))

    @Slot()
    def _on_finished(self) -> None:
        thread = self._thread
        self._worker = None
        self._thread = None
        self._inflight = None
        if thread is not None and isinstance(thread, QThread):
            thread.deleteLater()
        if self._closing:
            self._queue.clear()
            self._queued_keys.clear()
            return
        while self._queue:
            nxt = self._queue.popleft()
            key = self._job_key(nxt.bundle_path, nxt.scale)
            self._queued_keys.discard(key)
            if get_mprefab_bake_status(key[0], nxt.scale) == "cached":
                continue
            self._start_job(nxt)
            break

    def wait_for_idle(self, timeout_ms: int = 5000) -> None:
        if self._thread is not None and self._thread.isRunning():
            self._thread.wait(max(50, int(timeout_ms)))

    def shutdown(self) -> None:
        self._closing = True
        self.cancel_all()
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(3000)
        self._worker = None
        self._thread = None
        self._inflight = None


def prewarm_widget_mprefab_scales(
    widget: object,
    state: ProjectState | None,
    instance_ids: tuple[str, ...] | list[str],
) -> int:
    """Queue off-thread StudioMDL cache prewarm via the enclosing window's prefetcher (0 main-thread I/O)."""

    if widget is None or state is None or not instance_ids:
        return 0
    win_fn = getattr(widget, "window", None)
    win = win_fn() if callable(win_fn) else None
    prefetcher = getattr(win, "_mprefab_prefetcher", None) if win is not None else None
    if prefetcher is None or not hasattr(prefetcher, "prewarm_scaled_mprefab"):
        return 0
    sess = getattr(win, "session", None)
    gdir = getattr(sess, "game_dir", None) if sess is not None else None
    by_id: dict[str, MprefabInstance] = {m.instance_id: m for m in state.mprefab_instances}
    dmap: dict[str, MprefabDefinition] = {d.asset_id: d for d in state.mprefab_definitions}
    queued = 0
    for iid in instance_ids:
        inst = by_id.get(str(iid))
        if inst is None or is_identity_scale(inst.scale):
            continue
        defn = dmap.get(inst.asset_id)
        if defn is not None and defn.bundle_path:
            if prefetcher.prewarm_scaled_mprefab(defn.bundle_path, float(inst.scale), game_dir=gdir):
                queued += 1
    return queued


__all__ = ["MprefabScaleBakeRunner", "prewarm_widget_mprefab_scales"]
