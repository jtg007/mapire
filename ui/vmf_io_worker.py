"""Stateless QObject worker for asynchronous VMF scene loading and merge exports (Stage 7a).

Executes pure :class:`ui.workspace_io_snapshots.VmfSceneLoadSnapshot` and
:class:`ui.workspace_io_snapshots.VmfSceneExportSnapshot` DTOs off the Qt main
thread with zero references to ``EditorSession``, ``WorkspaceCoordinator``,
``QWidget``, ``QPixmap``, or OpenGL objects.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QObject, Signal, Slot

from .vmf_empires_service import VmfMinimapConfigExportSnapshot
from .vmf_optimization_service import (
    VmfAutoCubemapPlanSnapshot,
    VmfMaterialInventorySnapshot,
    VmfPreviewMaterialRefreshSnapshot,
)
from .vmf_workflow_service import (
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


__all__ = [
    "VmfIoWorkerFailure",
    "VmfIoWorkerOutcome",
    "VmfSceneIoWorker",
]
