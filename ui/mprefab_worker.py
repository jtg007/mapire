"""Cancellable background QThread workers for ``.mprefab`` scanning, hot-reload, and 3D model staging.

Guarantees **0 synchronous disk I/O** on the Qt main thread or inside ``mouseMoveEvent``:
- :class:`MprefabScanRunner`: scans directories or loads a single ``.mprefab`` archive off-thread.
- :class:`MprefabForgeBuildRunner`: runs optional ``forge build`` (``.blend -> .mprefab``) off-thread.
- :class:`MprefabModelPrefetcher`: queues StudioMDL + VTF/VMT decoding from ``.mprefab`` bundles
  off-thread and emits ``model_ready`` so the main thread stages the mesh into ``GLPropCache``.

Imports only ``core``, ``PySide6``, and :mod:`ui.mprefab_service` (0 ``source.*`` or ``tools.*``).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any, Callable, Sequence

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot

from core import MprefabDefinition, ProjectState

from .mprefab_scale_worker import MprefabScaleBakeRunner
from .stock_prop_scale_worker import StockPropScaleBakeRunner
from .mprefab_service import (
    MPREFAB_GL_SCOPE,
    MprefabBuildOutcome,
    MprefabCatalogItem,
    MprefabLibraryService,
)


def _norm_mdl_path(path: str) -> str:
    return str(path or "").replace("\\", "/").lstrip("/").lower()


# ------------------------------------------------------------------ Async Catalog Scan / Import


@dataclass(frozen=True)
class _MprefabScanJob:
    job_id: int
    search_dirs: tuple[Path, ...]
    single_bundle_path: Path | None
    imported_defs: tuple[MprefabDefinition, ...]
    cancel_event: Event


class _MprefabScanWorker(QObject):
    completed = Signal(int, object, str)  # (job_id, tuple[MprefabCatalogItem, ...], error_text)
    finished = Signal()

    def __init__(self, service: MprefabLibraryService, job: _MprefabScanJob) -> None:
        super().__init__()
        self._service = service
        self._job = job

    @Slot()
    def run(self) -> None:
        items: tuple[MprefabCatalogItem, ...] = ()
        err = ""
        try:
            if self._job.cancel_event.is_set():
                return
            if self._job.single_bundle_path is not None:
                item = self._service.load_bundle_item(
                    self._job.single_bundle_path,
                    imported_defs=self._job.imported_defs,
                )
                items = (item,)
            else:
                items = self._service.scan_catalog(
                    self._job.search_dirs,
                    imported_defs=self._job.imported_defs,
                )
        except Exception as exc:
            err = str(exc)
        finally:
            if not self._job.cancel_event.is_set():
                self.completed.emit(self._job.job_id, items, err)
            self.finished.emit()


class MprefabScanRunner(QObject):
    """Latest-wins cancellable ``QThread`` runner for ``.mprefab`` scanning and single-file import."""

    scan_completed = Signal(object, str)  # (tuple[MprefabCatalogItem, ...], error_text)
    import_completed = Signal(object, str)  # (MprefabCatalogItem | None, error_text)

    def __init__(
        self,
        service: MprefabLibraryService,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._job_id = 0
        self._closing = False
        self._thread: QThread | None = None
        self._worker: _MprefabScanWorker | None = None
        self._active_job: _MprefabScanJob | None = None
        self._pending_job: _MprefabScanJob | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None

    def scan_directories(
        self,
        search_dirs: Sequence[str | Path],
        *,
        imported_defs: Sequence[MprefabDefinition] = (),
    ) -> int:
        if self._closing:
            return 0
        self._job_id += 1
        job = _MprefabScanJob(
            job_id=self._job_id,
            search_dirs=tuple(Path(d) for d in search_dirs),
            single_bundle_path=None,
            imported_defs=tuple(imported_defs),
            cancel_event=Event(),
        )
        self._enqueue(job)
        return job.job_id

    def load_single_bundle(
        self,
        bundle_path: str | Path,
        *,
        imported_defs: Sequence[MprefabDefinition] = (),
    ) -> int:
        if self._closing:
            return 0
        self._job_id += 1
        job = _MprefabScanJob(
            job_id=self._job_id,
            search_dirs=(),
            single_bundle_path=Path(bundle_path),
            imported_defs=tuple(imported_defs),
            cancel_event=Event(),
        )
        self._enqueue(job)
        return job.job_id

    def _enqueue(self, job: _MprefabScanJob) -> None:
        if self._thread is not None:
            if self._active_job is not None:
                self._active_job.cancel_event.set()
            self._pending_job = job
            return
        self._start_job(job)

    def _start_job(self, job: _MprefabScanJob) -> None:
        worker = _MprefabScanWorker(self._service, job)
        thread = QThread(self)
        worker.moveToThread(thread)
        worker.completed.connect(self._on_completed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._worker = worker
        self._thread = thread
        self._active_job = job
        thread.start()

    @Slot(int, object, str)
    def _on_completed(self, job_id: int, items: tuple[MprefabCatalogItem, ...], err: str) -> None:
        if self._closing or self._active_job is None or job_id != self._active_job.job_id:
            return
        is_single = self._active_job.single_bundle_path is not None
        if is_single:
            self.import_completed.emit(items[0] if items else None, err)
        else:
            self.scan_completed.emit(items, err)

    @Slot()
    def _on_finished(self) -> None:
        thread = self._thread
        self._worker = None
        self._thread = None
        self._active_job = None
        if thread is not None and isinstance(thread, QThread):
            thread.deleteLater()
        next_job = self._pending_job
        self._pending_job = None
        if not self._closing and next_job is not None:
            self._start_job(next_job)

    def wait_for_idle(self, timeout_ms: int = 5000) -> None:
        if self._thread is not None and self._thread.isRunning():
            self._thread.wait(max(50, int(timeout_ms)))

    def shutdown(self) -> None:
        self._closing = True
        self._pending_job = None
        if self._active_job is not None:
            self._active_job.cancel_event.set()
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(3000)
        self._worker = None
        self._thread = None
        self._active_job = None


# ------------------------------------------------------------------ Async .blend -> .mprefab Build


class _MprefabForgeBuildWorker(QObject):
    completed = Signal(object)  # MprefabBuildOutcome
    finished = Signal()

    def __init__(
        self,
        service: MprefabLibraryService,
        *,
        blend_path: Path,
        output_path: Path | None,
        asset_id: str | None,
        imported_defs: tuple[MprefabDefinition, ...],
        cancel_event: Event,
        runner: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__()
        self._service = service
        self._blend_path = blend_path
        self._output_path = output_path
        self._asset_id = asset_id
        self._imported_defs = imported_defs
        self._cancel_event = cancel_event
        self._runner = runner

    @Slot()
    def run(self) -> None:
        outcome = MprefabBuildOutcome(ok=False, error="Cancelled")
        try:
            if not self._cancel_event.is_set():
                outcome = self._service.compile_blend_to_mprefab(
                    self._blend_path,
                    output_path=self._output_path,
                    asset_id=self._asset_id,
                    imported_defs=self._imported_defs,
                    runner=self._runner,
                )
        except Exception as exc:
            outcome = MprefabBuildOutcome(ok=False, error=str(exc))
        finally:
            if not self._cancel_event.is_set():
                self.completed.emit(outcome)
            self.finished.emit()


class MprefabForgeBuildRunner(QObject):
    """Cancellable single-flight ``QThread`` runner for ``forge build`` hot-reload."""

    build_completed = Signal(object)  # MprefabBuildOutcome

    def __init__(
        self,
        service: MprefabLibraryService,
        parent: QObject | None = None,
        *,
        subprocess_runner: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._subprocess_runner = subprocess_runner
        self._closing = False
        self._thread: QThread | None = None
        self._worker: _MprefabForgeBuildWorker | None = None
        self._cancel_event: Event | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None

    def start_build(
        self,
        blend_path: str | Path,
        *,
        output_path: str | Path | None = None,
        asset_id: str | None = None,
        imported_defs: Sequence[MprefabDefinition] = (),
    ) -> bool:
        if self._closing or self._thread is not None:
            return False
        cancel = Event()
        worker = _MprefabForgeBuildWorker(
            self._service,
            blend_path=Path(blend_path),
            output_path=Path(output_path) if output_path is not None else None,
            asset_id=asset_id,
            imported_defs=tuple(imported_defs),
            cancel_event=cancel,
            runner=self._subprocess_runner,
        )
        thread = QThread(self)
        worker.moveToThread(thread)
        worker.completed.connect(self._on_completed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._cancel_event = cancel
        self._worker = worker
        self._thread = thread
        thread.start()
        return True

    @Slot(object)
    def _on_completed(self, outcome: MprefabBuildOutcome) -> None:
        if not self._closing:
            self.build_completed.emit(outcome)

    @Slot()
    def _on_finished(self) -> None:
        thread = self._thread
        self._worker = None
        self._thread = None
        self._cancel_event = None
        if thread is not None and isinstance(thread, QThread):
            thread.deleteLater()

    def wait_for_idle(self, timeout_ms: int = 10000) -> None:
        if self._thread is not None and self._thread.isRunning():
            self._thread.wait(max(50, int(timeout_ms)))

    def shutdown(self) -> None:
        self._closing = True
        if self._cancel_event is not None:
            self._cancel_event.set()
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(3000)
        self._worker = None
        self._thread = None
        self._cancel_event = None


# ------------------------------------------------------------------ Async 3D Model Prefetcher


@dataclass(frozen=True)
class _MprefabModelRequest:
    bundle_path: Path
    model_path: str
    skin: int
    max_texture_px: int
    force_replace: bool
    cancel_event: Event


class _MprefabModelWorker(QObject):
    completed = Signal(object, object)  # (_MprefabModelRequest, ParsedModel | None)
    finished = Signal()

    def __init__(self, service: MprefabLibraryService, req: _MprefabModelRequest) -> None:
        super().__init__()
        self._service = service
        self._req = req

    @Slot()
    def run(self) -> None:
        parsed: Any = None
        try:
            if not self._req.cancel_event.is_set():
                parsed = self._service.load_parsed_model(
                    self._req.bundle_path,
                    model_path=self._req.model_path,
                    skin=self._req.skin,
                    max_texture_px=self._req.max_texture_px,
                )
        except Exception:
            parsed = None
        finally:
            if not self._req.cancel_event.is_set():
                self.completed.emit(self._req, parsed)
            self.finished.emit()


class MprefabModelPrefetcher(QObject):
    """Queued cancellable background prefetcher for ``.mprefab`` 3D models & textures.

    Decodes ``.mdl`` + ``.vmt``/``.vtf`` off the Qt main thread and emits ``model_ready``
    so the viewport stages ``ParsedModel`` into ``GLPropCache`` under ``scope="mprefab"``.
    """

    model_ready = Signal(str, int, object, bool)  # (norm_model_path, skin, ParsedModel | None, force_replace)

    def __init__(
        self,
        service: MprefabLibraryService | None = None,
        parent: QObject | None = None,
        *,
        max_texture_px: int = 512,
    ) -> None:
        super().__init__(parent)
        self._service = service or MprefabLibraryService()
        self._max_texture_px = max(64, int(max_texture_px))
        self._closing = False
        self._thread: QThread | None = None
        self._worker: _MprefabModelWorker | None = None
        self._inflight_req: _MprefabModelRequest | None = None
        self._queue: deque[_MprefabModelRequest] = deque()
        self._queued_keys: set[tuple[str, str, int]] = set()
        self._cache: dict[tuple[str, str, int], Any] = {}
        self._scale_baker = MprefabScaleBakeRunner(self._service, self)
        self._stock_prop_baker = StockPropScaleBakeRunner(self)

    @property
    def scale_baker(self) -> MprefabScaleBakeRunner:
        return self._scale_baker

    @property
    def stock_prop_baker(self) -> StockPropScaleBakeRunner:
        return self._stock_prop_baker

    def prewarm_scaled_mprefab(
        self,
        bundle_path: str | Path | None,
        scale: float,
        *,
        game_dir: str | Path | None = None,
        compiler_executable: str | Path | None = None,
        studiomdl_executable: str | Path | None = None,
        cache_root: str | Path | None = None,
    ) -> bool:
        """Schedule off-thread ``studiomdl`` cache prewarm for a non-identity scaled ``.mprefab``."""

        return self._scale_baker.enqueue_prewarm(
            bundle_path,
            scale,
            game_dir=game_dir,
            compiler_executable=compiler_executable,
            studiomdl_executable=studiomdl_executable,
            cache_root=cache_root,
        )

    def prewarm_scaled_stock_prop(
        self,
        model_path: str | None,
        scale: float,
        *,
        skin: int = 0,
        kind_id: str | None = None,
        source_vmf_path: str | Path | None = None,
        game_dir: str | Path | None = None,
        compiler_executable: str | Path | None = None,
        studiomdl_executable: str | Path | None = None,
        cache_root: str | Path | None = None,
    ) -> bool:
        """Schedule off-thread ``studiomdl`` cache prewarm for a non-identity scaled stock prop."""

        return self._stock_prop_baker.enqueue_prewarm(
            model_path,
            scale,
            skin=skin,
            kind_id=kind_id,
            source_vmf_path=source_vmf_path,
            game_dir=game_dir,
            compiler_executable=compiler_executable,
            studiomdl_executable=studiomdl_executable,
            cache_root=cache_root,
        )

    @staticmethod
    def _cache_key(bundle_path: str | Path, model_path: str, skin: int) -> tuple[str, str, int]:
        return (str(Path(bundle_path).resolve()), _norm_mdl_path(model_path), max(0, int(skin)))

    def cached_entry(
        self,
        bundle_path: str | Path | None,
        model_path: str | None,
        skin: int = 0,
    ) -> tuple[bool, Any]:
        """Return ``(is_known, ParsedModel | None)`` purely from RAM (0 disk I/O)."""

        if not bundle_path or not model_path:
            return False, None
        key = self._cache_key(bundle_path, model_path, skin)
        if key in self._cache:
            return True, self._cache[key]
        return False, None

    def invalidate_bundle(self, bundle_path: str | Path) -> None:
        """Drop cached RAM meshes for ``bundle_path`` (used before hot-reload prefetch)."""

        target = str(Path(bundle_path).resolve())
        for key in [k for k in self._cache if k[0] == target]:
            self._cache.pop(key, None)

    def request_prefetch(
        self,
        bundle_path: str | Path | None,
        model_path: str | None,
        *,
        skin: int = 0,
        force_reload: bool = False,
        canvas: Any = None,
    ) -> bool:
        """Schedule background decoding for one ``.mprefab`` model (or stage immediately from RAM)."""

        if self._closing or not bundle_path or not model_path:
            return False
        norm = _norm_mdl_path(model_path)
        skin_i = max(0, int(skin))
        bpath = Path(bundle_path).resolve()
        key = self._cache_key(bpath, norm, skin_i)
        if force_reload:
            self._cache.pop(key, None)
        elif key in self._cache:
            cached = self._cache[key]
            if cached is not None and canvas is not None:
                if not canvas.has_cached_prop_model(norm, skin_i, scope=MPREFAB_GL_SCOPE):
                    canvas.stage_parsed_prop_model(norm, cached, skin=skin_i, scope=MPREFAB_GL_SCOPE)
                    if hasattr(canvas, "refresh_mprefab_render"):
                        canvas.refresh_mprefab_render()
            return False
        elif canvas is not None and canvas.has_cached_prop_model(norm, skin_i, scope=MPREFAB_GL_SCOPE):
            return False
        if not force_reload and key in self._queued_keys:
            return False
        if (
            not force_reload
            and self._inflight_req is not None
            and self._cache_key(self._inflight_req.bundle_path, self._inflight_req.model_path, self._inflight_req.skin) == key
        ):
            return False
        req = _MprefabModelRequest(
            bundle_path=bpath,
            model_path=norm,
            skin=skin_i,
            max_texture_px=self._max_texture_px,
            force_replace=bool(force_reload),
            cancel_event=Event(),
        )
        if self._thread is not None:
            self._queue.append(req)
            self._queued_keys.add(key)
            return True
        self._start_worker(req)
        return True

    def prefetch_definition(
        self,
        defn: MprefabDefinition | None,
        *,
        skin: int = 0,
        force_reload: bool = False,
        canvas: Any = None,
    ) -> bool:
        if defn is None or not defn.bundle_path:
            return False
        return self.request_prefetch(
            defn.bundle_path,
            defn.model_path,
            skin=skin,
            force_reload=force_reload,
            canvas=canvas,
        )

    def prefetch_state_definitions(
        self,
        state: ProjectState | None,
        *,
        canvas: Any = None,
    ) -> int:
        """Prefetch all ``.mprefab`` definitions registered in ``state`` (plus counterpart models)."""

        if state is None or not state.mprefab_definitions:
            return 0
        started = 0
        for defn in state.mprefab_definitions:
            if self.prefetch_definition(defn, skin=0, canvas=canvas):
                started += 1
        return started

    def apply_ready_to_canvas(
        self,
        canvas: Any,
        model_path: str,
        skin: int,
        parsed: Any,
        force_replace: bool,
    ) -> None:
        if canvas is not None:
            canvas.stage_parsed_prop_model(
                model_path,
                parsed,
                skin=skin,
                scope=MPREFAB_GL_SCOPE,
                force_replace=bool(force_replace),
            )

    def _start_worker(self, req: _MprefabModelRequest) -> None:
        worker = _MprefabModelWorker(self._service, req)
        thread = QThread(self)
        worker.moveToThread(thread)
        worker.completed.connect(self._on_completed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._worker = worker
        self._thread = thread
        self._inflight_req = req
        thread.start()

    @Slot(object, object)
    def _on_completed(self, req: _MprefabModelRequest, parsed: Any) -> None:
        if self._closing:
            return
        key = self._cache_key(req.bundle_path, req.model_path, req.skin)
        self._cache[key] = parsed
        self.model_ready.emit(req.model_path, req.skin, parsed, req.force_replace)

    @Slot()
    def _on_finished(self) -> None:
        thread = self._thread
        self._worker = None
        self._thread = None
        self._inflight_req = None
        if thread is not None and isinstance(thread, QThread):
            thread.deleteLater()
        if self._closing:
            self._queue.clear()
            self._queued_keys.clear()
            return
        while self._queue:
            nxt = self._queue.popleft()
            key = self._cache_key(nxt.bundle_path, nxt.model_path, nxt.skin)
            self._queued_keys.discard(key)
            if not nxt.force_replace and key in self._cache:
                continue
            self._start_worker(nxt)
            break

    def wait_for_idle(self, timeout_ms: int = 5000) -> None:
        if self._thread is not None and self._thread.isRunning():
            self._thread.wait(max(50, int(timeout_ms)))
        self._scale_baker.wait_for_idle(timeout_ms)
        self._stock_prop_baker.wait_for_idle(timeout_ms)

    def shutdown(self) -> None:
        self._closing = True
        self._queue.clear()
        self._queued_keys.clear()
        if self._inflight_req is not None:
            self._inflight_req.cancel_event.set()
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(3000)
        self._worker = None
        self._thread = None
        self._inflight_req = None
        self._scale_baker.shutdown()
        self._stock_prop_baker.shutdown()


__all__ = [
    "MprefabForgeBuildRunner",
    "MprefabModelPrefetcher",
    "MprefabScanRunner",
]
