"""Asynchronous adapter around the VBSP and VVIS/VRAD compile services (D-106)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot

from source.compiler import (
    CompileDiagnostic,
    CompileResult,
    CompileStage,
    DiagnosticSeverity,
    LightingCompileRequest,
    LightingCompileService,
    PakRequest,
    VBSPCompileRequest,
    VBSPCompileService,
    pack_custom_assets,
)
from source.minimap_overview import ClientDeployResult, deploy_client_map_bundle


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
        deploy_config: tuple[Path, str, Path] | None = None,
    ):
        super().__init__()
        self.request = request
        self.service = service or VBSPCompileService()
        self.lighting_request = lighting_request
        self.lighting_service = lighting_service or LightingCompileService()
        self.lighting_warning = lighting_warning
        self.pak_request = pak_request
        self.deploy_config = deploy_config
        self.deployed_bundle: ClientDeployResult | None = None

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

    def _with_deploy(self, result: CompileResult) -> CompileResult:
        """Copy compiled BSP and minimap assets into ``<game>/maps``, ``materials/maps``, ``resource/maps``."""

        if not result.success or self.deploy_config is None or result.output_bsp_path is None:
            return result
        game_dir, map_name, overview_root = self.deploy_config
        self.progress.emit(95, "Deploying BSP & minimap to Empires folders…")
        try:
            bundle = deploy_client_map_bundle(
                result.output_bsp_path,
                game_dir,
                map_name,
                overview_source_root=overview_root,
            )
        except OSError as error:
            warning = CompileDiagnostic(
                "client_deploy_failed",
                f"Could not copy compiled map/minimap into {game_dir}: {error}",
                DiagnosticSeverity.WARNING,
            )
            return replace(result, diagnostics=(*result.diagnostics, warning))
        self.deployed_bundle = bundle
        lines = ["\n--- deploy ---", f"map name: {bundle.map_name}"]
        lines.extend(f"  deployed {path}" for path in bundle.all_paths)
        return replace(result, stdout=result.stdout + "\n".join(lines) + "\n")

    @Slot()
    def run(self) -> None:
        try:
            try:
                self.progress.emit(15, "Compiling geometry (VBSP)…")
                result: CompileResult = self._with_deploy(
                    self._with_pakfile(self._with_lighting(self.service.compile(self.request)))
                )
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
