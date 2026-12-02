"""Asynchronous adapter around the VBSP and VVIS/VRAD compile services (D-106)."""

from __future__ import annotations

from dataclasses import dataclass, replace

from PySide6.QtCore import QObject, Signal, Slot

from source.compiler import (
    CompileDiagnostic,
    CompileResult,
    CompileStage,
    LightingCompileRequest,
    LightingCompileService,
    PakRequest,
    VBSPCompileRequest,
    VBSPCompileService,
    pack_custom_assets,
)


@dataclass(frozen=True)
class CompileWorkerFailure:
    request: VBSPCompileRequest
    message: str


class CompileWorker(QObject):
    progress = Signal(int, str)
    succeeded = Signal(object)
    failed = Signal(object)
    finished = Signal()

    def __init__(
        self,
        request: VBSPCompileRequest,
        service: VBSPCompileService | None = None,
        lighting_request: LightingCompileRequest | None = None,
        lighting_service: LightingCompileService | None = None,
        lighting_warning: CompileDiagnostic | None = None,
        pak_request: PakRequest | None = None,
    ):
        super().__init__()
        self.request = request
        self.service = service or VBSPCompileService()
        self.lighting_request = lighting_request
        self.lighting_service = lighting_service or LightingCompileService()
        self.lighting_warning = lighting_warning
        self.pak_request = pak_request

    def _with_lighting(self, vbsp: CompileResult) -> CompileResult:
        """Run VVIS/VRAD after a successful VBSP; the UI still receives one CompileResult."""

        if not vbsp.success:
            return vbsp
        if self.lighting_request is None:
            if self.lighting_warning is None:
                return vbsp
            return replace(vbsp, diagnostics=(*vbsp.diagnostics, self.lighting_warning))
        self.progress.emit(55, "Lighting map (VVIS / VRAD)…")
        light = self.lighting_service.compile(self.lighting_request)
        if not light.success:
            return light.stages[-1]
        logs = "".join(f"\n--- {stage.stage.value} ---\n{stage.stdout}" for stage in light.stages)
        return replace(
            vbsp,
            stdout=vbsp.stdout + logs,
            duration_seconds=vbsp.duration_seconds + light.duration_seconds,
        )

    def _with_pakfile(self, result: CompileResult) -> CompileResult:
        """D-152: embed non-official assets (custom sky, minimap, …) so the BSP can be shared alone."""

        if not result.success or self.pak_request is None:
            return result
        self.progress.emit(88, "Packing custom assets…")
        pak = pack_custom_assets(self.pak_request)
        log = f"\n--- {CompileStage.PAKFILE.value} ---\n{pak.log_text()}"
        if not pak.success:
            return replace(
                result,
                success=False,
                stage=CompileStage.PAKFILE,
                stdout=result.stdout + log,
                output_bsp_path=None,
                diagnostics=(*result.diagnostics, *pak.diagnostics),
            )
        return replace(
            result,
            stdout=result.stdout + log,
            duration_seconds=result.duration_seconds + pak.duration_seconds,
            diagnostics=(*result.diagnostics, *pak.diagnostics),
        )

    @Slot()
    def run(self) -> None:
        try:
            try:
                self.progress.emit(15, "Compiling geometry (VBSP)…")
                result: CompileResult = self._with_pakfile(self._with_lighting(self.service.compile(self.request)))
            except Exception as error:
                message = str(error).strip() or error.__class__.__name__
                self.failed.emit(CompileWorkerFailure(self.request, f"Compile application error: {message}"))
                return
            if result.success:
                self.progress.emit(100, "Compile complete")
            self.succeeded.emit(result)
        finally:
            self.finished.emit()


__all__ = ["CompileWorker", "CompileWorkerFailure"]
