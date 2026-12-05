"""Asynchronous adapter around the VBSP and VVIS/VRAD compile services (D-106)."""

from __future__ import annotations

from dataclasses import dataclass, replace
import inspect
from pathlib import Path
from threading import Event
from typing import Any, Callable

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
    cleanup_compile_artifacts,
    pack_custom_assets,
)
from source.minimap_overview import ClientDeployResult, deploy_client_map_bundle


def _call_optional_kwargs(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call *fn* forwarding only keyword arguments accepted by its signature (preserves test fakes)."""

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    filtered = kwargs if accepts_var_kw else {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **filtered)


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
        cancel_event: Event | None = None,
    ):
        super().__init__()
        self.request = request
        self.service = service or VBSPCompileService()
        self.lighting_request = lighting_request
        self.lighting_service = lighting_service or LightingCompileService()
        self.lighting_warning = lighting_warning
        self.pak_request = pak_request
        self.deploy_config = deploy_config
        self._cancel_event = cancel_event if cancel_event is not None else Event()
        self.deployed_bundle: ClientDeployResult | None = None

    @property
    def cancel_event(self) -> Event:
        return self._cancel_event

    def cancel(self) -> None:
        self._cancel_event.set()

    def _cancelled_result(self, prior: CompileResult | None, stage: CompileStage) -> CompileResult:
        diag = CompileDiagnostic("compile_cancelled", "Compile cancelled by user", DiagnosticSeverity.WARNING)
        if prior is None:
            return CompileResult(
                success=False,
                stage=stage,
                return_code=None,
                command=self.request.command,
                stdout="",
                stderr="",
                output_bsp_path=None,
                duration_seconds=0.0,
                diagnostics=(diag,),
                cancelled=True,
            )
        diagnostics = prior.diagnostics if any(d.code == "compile_cancelled" for d in prior.diagnostics) else (*prior.diagnostics, diag)
        return replace(
            prior,
            success=False,
            stage=stage,
            output_bsp_path=None,
            diagnostics=diagnostics,
            cancelled=True,
        )

    def _with_lighting(self, vbsp: CompileResult) -> CompileResult:
        """Run VVIS/VRAD after a successful VBSP; the UI still receives one CompileResult."""

        if not vbsp.success or vbsp.cancelled:
            return vbsp
        if self._cancel_event.is_set():
            return self._cancelled_result(vbsp, CompileStage.VVIS)
        if self.lighting_request is None:
            if self.lighting_warning is None:
                return vbsp
            return replace(vbsp, diagnostics=(*vbsp.diagnostics, self.lighting_warning))

        vvis_tag = "VVIS -fast" if self.lighting_request.fast else "VVIS full"
        vrad_tag = (
            "VRAD -fast"
            if getattr(self.lighting_request, "vrad_fast", False)
            else ("VRAD HDR+LDR" if self.lighting_request.hdr else "VRAD LDR")
        )

        def _on_stage(stage: CompileStage) -> None:
            if stage is CompileStage.VVIS:
                self.progress.emit(45, f"Computing visibility ({vvis_tag})…")
            elif stage is CompileStage.VRAD:
                self.progress.emit(68, f"Computing lighting ({vrad_tag})…")

        self.progress.emit(45, f"Computing visibility ({vvis_tag})…")
        light = _call_optional_kwargs(
            self.lighting_service.compile,
            self.lighting_request,
            cancel_event=self._cancel_event,
            stage_callback=_on_stage,
        )
        prior_logs = "".join(
            f"\n--- {stage.stage.value} ---\n{stage.stdout}" for stage in light.stages[:-1]
        )
        if not light.success:
            failing = light.stages[-1]
            combined_stdout = vbsp.stdout + prior_logs + (
                f"\n--- {failing.stage.value} ---\n{failing.stdout}" if failing.stdout else ""
            )
            return replace(
                failing,
                stdout=combined_stdout,
                duration_seconds=vbsp.duration_seconds + light.duration_seconds,
                cancelled=bool(getattr(light, "cancelled", False) or failing.cancelled or self._cancel_event.is_set()),
            )
        logs = "".join(f"\n--- {stage.stage.value} ---\n{stage.stdout}" for stage in light.stages)
        return replace(
            vbsp,
            stdout=vbsp.stdout + logs,
            duration_seconds=vbsp.duration_seconds + light.duration_seconds,
        )

    def _with_pakfile(self, result: CompileResult) -> CompileResult:
        """D-152: embed non-official assets (custom sky, minimap, …) so the BSP can be shared alone."""

        if not result.success or result.cancelled or self.pak_request is None:
            return result
        if self._cancel_event.is_set():
            return self._cancelled_result(result, CompileStage.PAKFILE)
        self.progress.emit(88, "Packing custom assets…")
        pak = _call_optional_kwargs(pack_custom_assets, self.pak_request, cancel_event=self._cancel_event)
        log = f"\n--- {CompileStage.PAKFILE.value} ---\n{pak.log_text()}"
        if getattr(pak, "cancelled", False) or self._cancel_event.is_set():
            return self._cancelled_result(
                replace(result, stdout=result.stdout + log, duration_seconds=result.duration_seconds + pak.duration_seconds),
                CompileStage.PAKFILE,
            )
        if not pak.success:
            return replace(
                result,
                success=False,
                stage=CompileStage.PAKFILE,
                return_code=None,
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

        if not result.success or result.cancelled or self.deploy_config is None or result.output_bsp_path is None:
            return result
        if self._cancel_event.is_set():
            return self._cancelled_result(result, result.stage)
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
                if self._cancel_event.is_set():
                    result = self._cancelled_result(None, CompileStage.VBSP)
                else:
                    self.progress.emit(15, "Compiling geometry (VBSP)…")
                    vbsp = _call_optional_kwargs(
                        self.service.compile,
                        self.request,
                        cancel_event=self._cancel_event,
                    )
                    result = self._with_deploy(self._with_pakfile(self._with_lighting(vbsp)))
            except Exception as error:
                message = str(error).strip() or error.__class__.__name__
                self.failed.emit(CompileWorkerFailure(self.request, f"Compile application error: {message}"))
                return
            if result.cancelled or self._cancel_event.is_set():
                cleanup_compile_artifacts(self.request.input_vmf_path, strict_bsp=False)
                result = self._cancelled_result(result, result.stage)
            elif result.success:
                self.progress.emit(100, "Compile complete")
            self.succeeded.emit(result)
        finally:
            self.finished.emit()


__all__ = ["CompileWorker", "CompileWorkerFailure"]
