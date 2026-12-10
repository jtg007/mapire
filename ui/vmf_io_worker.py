"""Stateless QObject worker for asynchronous VMF scene loading and merge exports (Stage 7a).

Executes pure :class:`ui.workspace_io_snapshots.VmfSceneLoadSnapshot` and
:class:`ui.workspace_io_snapshots.VmfSceneExportSnapshot` DTOs off the Qt main
thread with zero references to ``EditorSession``, ``WorkspaceCoordinator``,
``QWidget``, ``QPixmap``, or OpenGL objects.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtWidgets import QApplication
import shiboken6

from .vmf_empires_service import VmfMinimapConfigExportSnapshot
from .vmf_optimization_service import (
    VmfAutoCubemapPlanSnapshot,
    VmfMaterialInventorySnapshot,
    VmfPreviewMaterialRefreshSnapshot,
)
from .vmf_workflow_service import (
    BspSceneImportSnapshot,
    VmfInstanceInspectSnapshot,
    VmfSanitizerDryRunSnapshot,
)
from .workspace_io_snapshots import (
    VmfLeakLoadSnapshot,
    VmfSceneAuditSnapshot,
    VmfSceneExportSnapshot,
    VmfSceneLoadSnapshot,
    VmfSkyboxReloadSnapshot,
)

VmfIoSnapshot = (
    VmfSceneLoadSnapshot
    | BspSceneImportSnapshot
    | VmfSceneExportSnapshot
    | VmfSceneAuditSnapshot
    | VmfLeakLoadSnapshot
    | VmfSkyboxReloadSnapshot
    | VmfMinimapConfigExportSnapshot
    | VmfMaterialInventorySnapshot
    | VmfPreviewMaterialRefreshSnapshot
    | VmfAutoCubemapPlanSnapshot
    | VmfSanitizerDryRunSnapshot
    | VmfInstanceInspectSnapshot
)


@dataclass(frozen=True)
class VmfIoWorkerOutcome:
    """Immutable completion payload delivered from ``VmfSceneIoWorker`` to the main thread."""

    snapshot: VmfIoSnapshot
    result: object


@dataclass(frozen=True)
class VmfIoWorkerFailure:
    """Immutable error payload delivered from ``VmfSceneIoWorker`` to the main thread."""

    snapshot: VmfIoSnapshot
    message: str


class VmfSceneIoWorker(QObject):
    """Run one frozen VMF scene load, export, audit, leak, or skybox snapshot on a ``QThread``."""

    succeeded = Signal(object)
    failed = Signal(object)
    finished = Signal()

    def __init__(self, snapshot: VmfIoSnapshot) -> None:
        super().__init__()
        self._snapshot = snapshot

    @property
    def snapshot(self) -> VmfIoSnapshot:
        return self._snapshot

    def cancel(self) -> None:
        self._snapshot.cancel_event.set()

    @staticmethod
    def _error_text(error: BaseException) -> str:
        return str(error).strip() or error.__class__.__name__

    @Slot()
    def run(self) -> None:
        try:
            if self._snapshot.cancel_event.is_set():
                return
            try:
                result = self._snapshot.execute()
            except Exception as error:
                if not self._snapshot.cancel_event.is_set():
                    self.failed.emit(VmfIoWorkerFailure(self._snapshot, self._error_text(error)))
                return
            if self._snapshot.cancel_event.is_set():
                return
            self.succeeded.emit(VmfIoWorkerOutcome(self._snapshot, result))
        finally:
            self.finished.emit()


def start_vmf_io_thread(
    snapshot: VmfIoSnapshot,
    *,
    on_succeeded: Callable[[VmfIoWorkerOutcome], None],
    on_failed: Callable[[VmfIoWorkerFailure], None],
    on_finished: Callable[[], None],
) -> tuple[QThread, VmfSceneIoWorker]:
    """Start one ``VmfSceneIoWorker`` on a parentless ``QThread`` with race-free Qt teardown.

    Using ``QueuedConnection`` for ``thread.started -> worker.run`` guarantees ``worker.run()``
    executes strictly inside ``QThread.exec()`` so ``worker.finished -> thread.quit`` can never
    fire before the worker event loop begins.  Scheduling ``worker.deleteLater`` via
    ``DirectConnection`` on ``worker.finished`` ensures ``~QObject`` runs on the worker's own
    thread instead of cross-thread on the Qt main thread.
    """

    worker = VmfSceneIoWorker(snapshot)
    thread = QThread()
    worker.moveToThread(thread)
    worker.succeeded.connect(on_succeeded, Qt.ConnectionType.QueuedConnection)
    worker.failed.connect(on_failed, Qt.ConnectionType.QueuedConnection)
    worker.finished.connect(worker.deleteLater, Qt.ConnectionType.DirectConnection)
    worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
    thread.finished.connect(on_finished, Qt.ConnectionType.QueuedConnection)
    thread.started.connect(worker.run, Qt.ConnectionType.QueuedConnection)
    thread.start()
    return thread, worker


def cancel_vmf_io_worker(worker: VmfSceneIoWorker | None) -> None:
    """Safely cancel a ``VmfSceneIoWorker`` even if its C++ QObject was already deleted."""

    if worker is not None and shiboken6.isValid(worker):
        worker.cancel()


def stop_vmf_io_thread(
    thread: QThread | None,
    worker: VmfSceneIoWorker | None = None,
    *,
    disconnect_finished: bool = False,
    delete_later: bool = True,
) -> None:
    """Cooperatively cancel, join, and optionally schedule deletion for a VMF background ``QThread``."""

    cancel_vmf_io_worker(worker)
    if thread is None or not isinstance(thread, QThread) or not shiboken6.isValid(thread):
        return
    if disconnect_finished:
        try:
            thread.finished.disconnect()
        except (RuntimeError, TypeError):
            pass
    if thread.isRunning():
        thread.quit()
        thread.wait()
    if delete_later:
        thread.deleteLater()


def finalize_vmf_io_thread(thread: QThread | None) -> None:
    """Join an already-exiting ``QThread`` safely on the main thread before ``deleteLater()``."""

    if thread is None or not isinstance(thread, QThread) or not shiboken6.isValid(thread):
        return
    if thread.isRunning():
        thread.wait(5000)
    thread.deleteLater()


def drain_vmf_io_thread(
    get_thread: Callable[[], QThread | None],
    *,
    on_idle: Callable[[], None] | None = None,
    timeout_seconds: float = 30.0,
) -> None:
    """Deterministically wait for an active VMF ``QThread`` and flush its queued Qt signals."""

    deadline = time.monotonic() + max(1.0, float(timeout_seconds))
    while True:
        thread = get_thread()
        if thread is None:
            return
        if isinstance(thread, QThread) and shiboken6.isValid(thread):
            if thread.isRunning():
                thread.wait(50)
            QApplication.processEvents()
            if get_thread() is None:
                return
            if not thread.isRunning():
                # Drain any pending queued succeeded/failed/finished slots.
                QApplication.processEvents()
                QApplication.processEvents()
                if get_thread() is thread and on_idle is not None:
                    on_idle()
                    return
        else:
            QApplication.processEvents()
        if time.monotonic() >= deadline:
            if on_idle is not None:
                on_idle()
            return


__all__ = [
    "VmfIoWorkerFailure",
    "VmfIoWorkerOutcome",
    "VmfSceneIoWorker",
    "cancel_vmf_io_worker",
    "drain_vmf_io_thread",
    "finalize_vmf_io_thread",
    "start_vmf_io_thread",
    "stop_vmf_io_thread",
]
