"""Cancellable background QThread worker for prewarming scaled stock-VPK StudioMDL caches.

Guarantees **0 synchronous disk I/O or UI stalls** on the Qt main thread while warming
content-addressed SHA-256 baked stock-prop ``.mdl``/``.vvd``/``.dx90.vtx``/optional ``.phy``
variants off-thread.

Imports only ``core``, ``PySide6``, and :mod:`ui.mprefab_service` (0 ``source.*`` or ``tools.*``).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot

from core.layout import decode_prop_model_ref
from core.project_state import ProjectState
from core.stock_prop_scaling import (
    is_identity_prop_scale,
    normalize_canonical_prop_model_path,
    parse_prop_skin_index,
    quantize_stock_prop_scale,
)

from .mprefab_service import (
    bake_scaled_stock_prop_variant,
    get_stock_prop_bake_status,
)


@dataclass(frozen=True)
class _StockPropScaleJob:
    model_path: str
    scale: float
    skin: int
    kind_id: str | None
    source_vmf_path: Path | None
    game_dir: Path | None
    compiler_executable: Path | None
    studiomdl_executable: Path | None
    cache_root: Path | None
    cancel_event: Event


class _StockPropScaleWorker(QObject):
    completed = Signal(object, bool, str, bool)  # (_StockPropScaleJob, ok, model_path_or_err, cache_hit)
    finished = Signal()

    def __init__(self, job: _StockPropScaleJob) -> None:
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
            res = bake_scaled_stock_prop_variant(
                self._job.model_path,
                self._job.scale,
                skin=self._job.skin,
                kind_id=self._job.kind_id,
                source_vmf_path=self._job.source_vmf_path,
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


class StockPropScaleBakeRunner(QObject):
    """Deduplicated, cancellable ``QThread`` prewarm queue for scaled stock-VPK props."""

    bake_completed = Signal(str, float, bool, str, bool)  # (canonical_model, scale, ok, detail, cache_hit)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._closing = False
        self._thread: QThread | None = None
        self._worker: _StockPropScaleWorker | None = None
        self._inflight: _StockPropScaleJob | None = None
        self._queue: deque[_StockPropScaleJob] = deque()
        self._queued_keys: set[tuple[str, float]] = set()

    @property
    def is_running(self) -> bool:
        return self._thread is not None

    @staticmethod
    def _job_key(model_path: str, scale: float) -> tuple[str, float]:
        return (normalize_canonical_prop_model_path(model_path), quantize_stock_prop_scale(scale))

    def enqueue_prewarm(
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
        """Schedule off-thread rebake cache prewarm for ``(model_path, scale)`` (no-op for ``1.00×``)."""

        if self._closing or not model_path:
            return False
        norm = normalize_canonical_prop_model_path(model_path)
        if not norm.endswith(".mdl"):
            return False
        q_scale = quantize_stock_prop_scale(scale)
        if is_identity_prop_scale(q_scale):
            return False
        key = (norm, q_scale)
        if get_stock_prop_bake_status(norm, q_scale) == "cached":
            return False
        if key in self._queued_keys:
            return False
        if self._inflight is not None and self._job_key(self._inflight.model_path, self._inflight.scale) == key:
            return False
        job = _StockPropScaleJob(
            model_path=norm,
            scale=q_scale,
            skin=max(0, int(skin)),
            kind_id=str(kind_id) if kind_id else None,
            source_vmf_path=Path(source_vmf_path).resolve() if source_vmf_path else None,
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
        """Cancel all queued and in-flight stock-prop prewarm jobs cleanly."""

        self._queue.clear()
        self._queued_keys.clear()
        if self._inflight is not None:
            self._inflight.cancel_event.set()

    def _start_job(self, job: _StockPropScaleJob) -> None:
        worker = _StockPropScaleWorker(job)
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
    def _on_completed(self, job: _StockPropScaleJob, ok: bool, detail: str, cache_hit: bool) -> None:
        if self._closing:
            return
        self.bake_completed.emit(str(job.model_path), float(job.scale), bool(ok), str(detail), bool(cache_hit))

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
            key = self._job_key(nxt.model_path, nxt.scale)
            self._queued_keys.discard(key)
            if get_stock_prop_bake_status(key[0], nxt.scale) == "cached":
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


def prewarm_widget_stock_prop_scales(
    widget: object,
    state: ProjectState | None,
    prop_ids: Sequence[str],
) -> int:
    """Queue off-thread stock-prop rebake prewarm for procedural manual props (0 main-thread I/O)."""

    if widget is None or state is None or not prop_ids:
        return 0
    win_fn = getattr(widget, "window", None)
    win = win_fn() if callable(win_fn) else None
    prefetcher = getattr(win, "_mprefab_prefetcher", None) if win is not None else None
    if prefetcher is None or not hasattr(prefetcher, "prewarm_scaled_stock_prop"):
        return 0
    sess = getattr(win, "session", None)
    gdir = getattr(sess, "game_dir", None) if sess is not None else None
    by_id = {p.prop_id: p for p in state.manual_props}
    for ov in state.generated_prop_overrides:
        if ov.replacement is not None:
            by_id[ov.prop_id] = ov.replacement
    queued = 0
    for pid in prop_ids:
        prop = by_id.get(str(pid))
        if prop is None or is_identity_prop_scale(prop.scale):
            continue
        decoded_path, _decoded_id = decode_prop_model_ref(prop.model_path)
        if not decoded_path:
            continue
        if prefetcher.prewarm_scaled_stock_prop(
            decoded_path, float(prop.scale), kind_id=prop.kind_id, game_dir=gdir
        ):
            queued += 1
    return queued


def prewarm_vmf_stock_prop_scales(
    window: Any,
    objects: Sequence[Any],
    *,
    source_vmf_path: str | Path | None = None,
) -> int:
    """Queue off-thread stock-prop rebake prewarm for scaled VMF ``prop_static`` objects (0 main-thread I/O)."""

    prefetcher = getattr(window, "_mprefab_prefetcher", None) if window is not None else None
    if prefetcher is None or not hasattr(prefetcher, "prewarm_scaled_stock_prop") or not objects:
        return 0
    sess = getattr(window, "session", None)
    gdir = getattr(sess, "game_dir", None) if sess is not None else None
    queued = 0
    for obj in objects:
        if obj is None or str(getattr(obj, "classname", "")).strip().lower() != "prop_static":
            continue
        sc = float(getattr(obj, "scale", 1.0))
        mdl = str(getattr(obj, "model", "") or "").strip()
        if not mdl or is_identity_prop_scale(sc):
            continue
        skin = parse_prop_skin_index(None, getattr(obj, "kv", ()))
        if prefetcher.prewarm_scaled_stock_prop(
            mdl, sc, skin=skin, source_vmf_path=source_vmf_path, game_dir=gdir
        ):
            queued += 1
    return queued


__all__ = [
    "StockPropScaleBakeRunner",
    "prewarm_vmf_stock_prop_scales",
    "prewarm_widget_stock_prop_scales",
]
