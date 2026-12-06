"""Asynchronous Qt worker around ``source.compiler.cubemap_builder``."""

from __future__ import annotations

from threading import Event

from PySide6.QtCore import QObject, Signal, Slot

from source.compiler import CubemapBuildPlan, CubemapBuildResult, run_cubemap_build


class CubemapBuildWorker(QObject):
    """Run automated DX9 HDR+LDR ``buildcubemaps`` passes on a background QThread."""

    completed = Signal(object)
    failed = Signal(str)
    finished = Signal()

    def __init__(
        self,
        plan: CubemapBuildPlan,
        *,
        cancel_event: Event | None = None,
    ) -> None:
        super().__init__()
        self.plan = plan
        self._cancel_event = cancel_event if cancel_event is not None else Event()

    @property
    def cancel_event(self) -> Event:
        return self._cancel_event

    def cancel(self) -> None:
        self._cancel_event.set()

    @Slot()
    def run(self) -> None:
        try:
            try:
                result: CubemapBuildResult = run_cubemap_build(
                    self.plan,
                    cancel_event=self._cancel_event,
                )
            except Exception as error:
                message = str(error).strip() or error.__class__.__name__
                self.failed.emit(f"Cubemap build error: {message}")
                return
            self.completed.emit(result)
        finally:
            self.finished.emit()


__all__ = ["CubemapBuildWorker"]
