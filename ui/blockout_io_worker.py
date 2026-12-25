"""Cancellable background ``QThread`` runners for Blockout ``.glb`` export & model-load (Etappe 4a.4).

Guarantees **0 synchronous disk I/O or StudioMDL blocking** on the Qt main thread.
Imports only ``core``, ``PySide6``, :mod:`ui.blockout_service`, and :mod:`ui.mprefab_service`
(0 ``source.*`` or ``tools.*`` imports).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any, Callable, Sequence

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot

from core.convex_brush import ConvexBrush
from core.mprefab import MprefabDefinition

from .blockout_service import BlockoutGlbService, DEFAULT_GLB_SCALE_PRESET
from .mprefab_service import MprefabLibraryService


@dataclass(frozen=True)
class BlockoutExportJob:
    brushes: tuple[ConvexBrush, ...]
    output_path: Path
    scale_preset: str | float | int
    include_collision_hulls: bool
    write_sidecar: bool
    cancel_event: Event


class _BlockoutExportWorker(QObject):
    succeeded = Signal(object)  # BlockoutGlbExportResult
    failed = Signal(str)
    finished = Signal()

    def __init__(self, service: BlockoutGlbService, job: BlockoutExportJob) -> None:
        super().__init__()
        self._service = service
        self._job = job

    @Slot()
    def run(self) -> None:
        try:
            if self._job.cancel_event.is_set():
                return
            res = self._service.export_brushes_to_glb(
                self._job.brushes,
                self._job.output_path,
                scale_preset=self._job.scale_preset,
                include_collision_hulls=self._job.include_collision_hulls,
                write_sidecar=self._job.write_sidecar,
            )
            if not self._job.cancel_event.is_set():
                self.succeeded.emit(res)
        except Exception as exc:
            if not self._job.cancel_event.is_set():
                self.failed.emit(str(exc) or exc.__class__.__name__)
        finally:
            self.finished.emit()


@dataclass(frozen=True)
class BlockoutModelLoadJob:
    asset_path: Path
    brush_ids: tuple[str, ...]
    sealer_mode: str
    inset_hu: float
    scale: float
    yaw_degrees: float
    game_dir: Path | None
    imported_defs: tuple[MprefabDefinition, ...]
    cancel_event: Event
    compile_runner: Callable[..., Any] | None = None


@dataclass(frozen=True)
class BlockoutModelLoadOutcome:
    ok: bool
    job: BlockoutModelLoadJob
    definition: MprefabDefinition | None = None
    error: str = ""


class _BlockoutModelLoadWorker(QObject):
    completed = Signal(object)  # BlockoutModelLoadOutcome
    finished = Signal()

    def __init__(self, mprefab_service: MprefabLibraryService, job: BlockoutModelLoadJob) -> None:
        super().__init__()
        self._mprefab_service = mprefab_service
        self._job = job

    @Slot()
    def run(self) -> None:
        outcome = BlockoutModelLoadOutcome(ok=False, job=self._job, error="Cancelled")
        try:
            if self._job.cancel_event.is_set():
                return
            p = self._job.asset_path
            if p.suffix.lower() == ".glb":
                res = self._mprefab_service.compile_glb_to_mprefab(
                    p,
                    game_dir=self._job.game_dir,
                    imported_defs=self._job.imported_defs,
                    compile_runner=self._job.compile_runner,
                )
                if not res.ok or res.item is None:
                    outcome = BlockoutModelLoadOutcome(
                        ok=False,
                        job=self._job,
                        error=res.error or f"Failed to compile {p.name}",
                    )
                else:
                    outcome = BlockoutModelLoadOutcome(ok=True, job=self._job, definition=res.item.definition)
            else:
                item = self._mprefab_service.load_bundle_item(p, imported_defs=self._job.imported_defs)
                outcome = BlockoutModelLoadOutcome(ok=True, job=self._job, definition=item.definition)
        except Exception as exc:
            outcome = BlockoutModelLoadOutcome(ok=False, job=self._job, error=str(exc) or exc.__class__.__name__)
        finally:
            if not self._job.cancel_event.is_set():
                self.completed.emit(outcome)
            self.finished.emit()


class BlockoutIoRunner(QObject):
    """Owns cancellable background ``QThread`` jobs for Blockout ``.glb`` export & model loading."""

    export_succeeded = Signal(object)  # BlockoutGlbExportResult
    export_failed = Signal(str)
    model_load_completed = Signal(object)  # BlockoutModelLoadOutcome

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        blockout_service: BlockoutGlbService | None = None,
        mprefab_service: MprefabLibraryService | None = None,
    ) -> None:
        super().__init__(parent)
        self._blockout_service = blockout_service or BlockoutGlbService()
        self._mprefab_service = mprefab_service or MprefabLibraryService()
        self._export_thread: QThread | None = None
        self._export_worker: _BlockoutExportWorker | None = None
        self._export_cancel: Event | None = None
        self._load_thread: QThread | None = None
        self._load_worker: _BlockoutModelLoadWorker | None = None
        self._load_cancel: Event | None = None

    def start_export(
        self,
        brushes: Sequence[ConvexBrush],
        output_path: str | Path,
        *,
        scale_preset: str | float | int = DEFAULT_GLB_SCALE_PRESET,
        include_collision_hulls: bool = True,
        write_sidecar: bool = True,
    ) -> None:
        """Start an off-main-thread ``.glb`` blockout export (cancelling any prior export)."""
        self.cancel_export()
        cancel = Event()
        job = BlockoutExportJob(
            brushes=tuple(brushes),
            output_path=Path(output_path).expanduser().resolve(),
            scale_preset=scale_preset,
            include_collision_hulls=bool(include_collision_hulls),
            write_sidecar=bool(write_sidecar),
            cancel_event=cancel,
        )
        thread = QThread(self)
        worker = _BlockoutExportWorker(self._blockout_service, job)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.succeeded.connect(self.export_succeeded, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self.export_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(lambda t=thread: self._clear_export_thread(t))
        self._export_thread = thread
        self._export_worker = worker
        self._export_cancel = cancel
        thread.start()

    def start_model_load(
        self,
        asset_path: str | Path,
        brush_ids: Sequence[str],
        *,
        sealer_mode: str = "worldspawn_vis_nodraw",
        inset_hu: float = 16.0,
        scale: float = 1.0,
        yaw_degrees: float = 0.0,
        game_dir: Path | None = None,
        imported_defs: Sequence[MprefabDefinition] = (),
        compile_runner: Callable[..., Any] | None = None,
    ) -> None:
        """Load/compile a ``.mprefab`` or ``.glb`` off the Qt main thread for blockout replacement."""
        self.cancel_model_load()
        cancel = Event()
        job = BlockoutModelLoadJob(
            asset_path=Path(asset_path).expanduser().resolve(),
            brush_ids=tuple(str(b) for b in brush_ids),
            sealer_mode=str(sealer_mode),
            inset_hu=float(inset_hu),
            scale=float(scale),
            yaw_degrees=float(yaw_degrees),
            game_dir=game_dir,
            imported_defs=tuple(imported_defs),
            cancel_event=cancel,
            compile_runner=compile_runner,
        )
        thread = QThread(self)
        worker = _BlockoutModelLoadWorker(self._mprefab_service, job)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.completed.connect(self.model_load_completed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(lambda t=thread: self._clear_load_thread(t))
        self._load_thread = thread
        self._load_worker = worker
        self._load_cancel = cancel
        thread.start()

    def _clear_export_thread(self, thread: QThread) -> None:
        if self._export_thread is thread:
            self._export_thread = None
            self._export_worker = None
            self._export_cancel = None

    def _clear_load_thread(self, thread: QThread) -> None:
        if self._load_thread is thread:
            self._load_thread = None
            self._load_worker = None
            self._load_cancel = None

    def cancel_export(self) -> None:
        if self._export_cancel is not None:
            self._export_cancel.set()
        if self._export_thread is not None and self._export_thread.isRunning():
            self._export_thread.quit()
            self._export_thread.wait(2000)

    def cancel_model_load(self) -> None:
        if self._load_cancel is not None:
            self._load_cancel.set()
        if self._load_thread is not None and self._load_thread.isRunning():
            self._load_thread.quit()
            self._load_thread.wait(2000)

    def shutdown(self) -> None:
        self.cancel_export()
        self.cancel_model_load()


__all__ = [
    "BlockoutExportJob",
    "BlockoutIoRunner",
    "BlockoutModelLoadJob",
    "BlockoutModelLoadOutcome",
]
