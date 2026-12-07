"""Stateless QObject worker for asynchronous minimap, terrain-VMF, and starter-VMF disk exports (Stage 7a).

Executes pure :class:`ui.workspace_io_snapshots.ExportJobSnapshot` DTOs off the Qt
main thread with zero references to ``EditorSession``, ``WorkspaceCoordinator``,
``QWidget``, ``QPixmap``, or OpenGL objects.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QObject, Signal, Slot

from .workspace_io_snapshots import ExportJobSnapshot


@dataclass(frozen=True)
class ExportIoWorkerOutcome:
    """Immutable completion payload delivered from ``ExportIoWorker`` to the main thread."""

    snapshot: ExportJobSnapshot
    result: object


@dataclass(frozen=True)
class ExportIoWorkerFailure:
    """Immutable error payload delivered from ``ExportIoWorker`` to the main thread."""

    snapshot: ExportJobSnapshot
    message: str


class ExportIoWorker(QObject):
    """Run one frozen minimap, terrain-VMF, or starter-VMF export snapshot on a ``QThread``."""

    succeeded = Signal(object)
    failed = Signal(object)
    finished = Signal()

    def __init__(self, snapshot: ExportJobSnapshot) -> None:
        super().__init__()
        self._snapshot = snapshot

    @property
    def snapshot(self) -> ExportJobSnapshot:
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
                    self.failed.emit(ExportIoWorkerFailure(self._snapshot, self._error_text(error)))
                return
            if self._snapshot.cancel_event.is_set():
                return
            self.succeeded.emit(ExportIoWorkerOutcome(self._snapshot, result))
        finally:
            self.finished.emit()


__all__ = [
    "ExportIoWorker",
    "ExportIoWorkerFailure",
    "ExportIoWorkerOutcome",
]
