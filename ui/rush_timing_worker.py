"""Asynchronous worker and coalescing Qt view bridge for 3-unit Rush-Timing analysis (Stage 7a).

Offloads 3-unit heightfield Dijkstra ``analyze_rush_timing`` off the Qt main thread
using the 3-phase snapshot -> stateless ``QThread`` worker -> revision-checked commit
pattern.  Contains zero ``source.*`` or ``tools.*`` dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from threading import Event
from typing import TYPE_CHECKING, Callable

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtWidgets import QApplication, QMainWindow

from core import RushTimingResult

from .workspace_coordinator import WorkspaceCoordinator
from .workspace_io_snapshots import RushTimingSnapshot, WorkspaceAsyncIoGateway

if TYPE_CHECKING:
    from .analysis_panel import AnalysisPanel


@dataclass(frozen=True)
class RushTimingWorkerResult:
    """Immutable rush-timing result delivered from ``RushTimingWorker`` to the main thread."""

    snapshot: RushTimingSnapshot
    report: RushTimingResult | None


class RushTimingWorker(QObject):
    """Stateless worker evaluating one frozen :class:`RushTimingSnapshot` on a ``QThread``."""

    completed = Signal(object)
    finished = Signal()

    def __init__(self, snapshot: RushTimingSnapshot) -> None:
        super().__init__()
        self._snapshot = snapshot

    @property
    def snapshot(self) -> RushTimingSnapshot:
        return self._snapshot

    def cancel(self) -> None:
        self._snapshot.cancel_event.set()

    @Slot()
    def run(self) -> None:
        try:
            if self._snapshot.cancel_event.is_set():
                return
            report = self._snapshot.execute()
            if self._snapshot.cancel_event.is_set():
                return
            self.completed.emit(RushTimingWorkerResult(self._snapshot, report))
        finally:
            self.finished.emit()


class RushTimingViewBridge(QObject):
    """Coalescing Qt worker bridge syncing background rush-timing evaluations to ``AnalysisPanel``."""

    def __init__(
        self,
        window: QMainWindow,
        workspace: WorkspaceCoordinator,
        *,
        analysis_panel: AnalysisPanel,
        is_closing: Callable[[], bool],
    ) -> None:
        super().__init__(window)
        self._window = window
        self._workspace = workspace
        self._analysis_panel = analysis_panel
        self._is_closing = is_closing

        self._job_id: int = 0
        self._thread: QThread | None = None
        self._worker: RushTimingWorker | None = None
        self._active_snapshot: RushTimingSnapshot | None = None
        self._pending_snapshot: RushTimingSnapshot | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None

    def cancel_active(self) -> None:
        self._job_id += 1
        self._pending_snapshot = None
        if self._active_snapshot is not None:
            self._active_snapshot.cancel_event.set()

    def shutdown(self) -> None:
        self.cancel_active()
        if self._thread is not None and isinstance(self._thread, QThread) and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait()

    def wait_for_rush_timing(self) -> None:
        """Deterministically drain any in-flight or coalesced rush-timing worker without sleeping."""
        while self._thread is not None or self._pending_snapshot is not None:
            if isinstance(self._thread, QThread):
                self._thread.wait()
            QApplication.processEvents()

    def sync_or_request(self) -> None:
        """Apply cached rush timing immediately on O(1) hit, or queue an async worker on miss."""
        if self._is_closing():
            return
        session = self._workspace.session
        if session.is_vmf_overlay_mode:
            self.cancel_active()
            self._analysis_panel.set_rush_timing(None)
            return

        hit, cached = session.cached_rush_timing()
        if hit:
            self._pending_snapshot = None
            if self._active_snapshot is not None and self._active_snapshot.key != session.current_rush_timing_key():
                self._active_snapshot.cancel_event.set()
            self._analysis_panel.set_rush_timing(cached)
            return

        cur_key = session.current_rush_timing_key()
        if self._active_snapshot is not None and self._active_snapshot.key == cur_key and self._pending_snapshot is None:
            return
        if self._pending_snapshot is not None and self._pending_snapshot.key == cur_key:
            return

        self._job_id += 1
        snapshot = WorkspaceAsyncIoGateway.capture_rush_timing(
            self._workspace,
            job_id=self._job_id,
            cancel_event=Event(),
        )
        if snapshot is None:
            return
        if self._thread is not None:
            if self._active_snapshot is not None:
                self._active_snapshot.cancel_event.set()
            self._pending_snapshot = snapshot
            return
        self._start_worker(snapshot)

    def _start_worker(self, snapshot: RushTimingSnapshot) -> None:
        worker = RushTimingWorker(snapshot)
        thread = QThread(self._window)
        worker.moveToThread(thread)
        worker.completed.connect(self._on_completed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._active_snapshot = snapshot
        self._worker = worker
        self._thread = thread
        thread.start()

    @Slot(object)
    def _on_completed(self, result: RushTimingWorkerResult) -> None:
        if self._is_closing():
            return
        if self._pending_snapshot is not None:
            return
        if WorkspaceAsyncIoGateway.commit_rush_timing(self._workspace, result.snapshot, result.report):
            self._analysis_panel.set_rush_timing(result.report)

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
            if session.is_procedural_mode and session.current_rush_timing_key() == next_snapshot.key:
                self._start_worker(next_snapshot)


__all__ = [
    "RushTimingViewBridge",
    "RushTimingWorker",
    "RushTimingWorkerResult",
]
