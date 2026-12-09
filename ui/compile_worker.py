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
    attach_compile_performance_telemetry,
    cleanup_compile_artifacts,
    pack_custom_assets,
)
from source.cubemaps import inject_fallback_cubemaps_into_bsp
from source.map_config import deploy_map_config, is_map_config_blank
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
    request: VBSPCompileRequest | None
    message: str
    error_code: str | None = None


class CompileWorker(QObject):
    progress = Signal(int, str)
    job_prepared = Signal(object)
    succeeded = Signal(object)
    failed = Signal(object)
    finished = Signal()

    def __init__(
        self,
        request: VBSPCompileRequest | None = None,
        service: VBSPCompileService | None = None,
        lighting_request: LightingCompileRequest | None = None,
        lighting_service: LightingCompileService | None = None,
        lighting_warning: CompileDiagnostic | None = None,
        pak_request: PakRequest | None = None,
        deploy_config: tuple[Path, str, Path] | None = None,
        cancel_event: Event | None = None,
        map_config_text: str = "",
        cubemap_fallback_fog_color: str | None = None,
        *,
        prep_callable: Callable[[], Any] | None = None,
    ):
        super().__init__()
        self.request = request
        self._prep_callable = prep_callable
        self.service = service or VBSPCompileService()
        self.lighting_request = lighting_request
        self.lighting_service = lighting_service or LightingCompileService()
        self.lighting_warning = lighting_warning
        self.pak_request = pak_request
        self.deploy_config = deploy_config
        self.map_config_text = str(map_config_text or "")
        self.cubemap_fallback_fog_color = cubemap_fallback_fog_color
        self._cancel_event = cancel_event if cancel_event is not None else Event()
        self.deployed_bundle: ClientDeployResult | None = None
        self.deployed_map_cfg_path: Path | None = None
        self.fallback_cubemaps_added: tuple[str, ...] = ()
        self.compile_profile: Any = None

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
                command=self.request.command if self.request is not None else (),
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
            else (
                "VRAD -hdr"
                if (self.lighting_request.hdr and getattr(self.lighting_request, "hdr_only", False))
                else ("VRAD HDR+LDR" if self.lighting_request.hdr else "VRAD LDR")
            )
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
                leak_pointfile_path=vbsp.leak_pointfile_path,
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
        extra_diagnostics = list(pak.diagnostics)
        cubemap_log = ""
        if self.cubemap_fallback_fog_color is not None and result.output_bsp_path is not None:
            try:
                added = inject_fallback_cubemaps_into_bsp(
                    result.output_bsp_path,
                    map_name=self.pak_request.map_name,
                    fog_color=self.cubemap_fallback_fog_color,
                    overwrite_existing=False,
                )
                self.fallback_cubemaps_added = added
                if added:
                    cubemap_log = f"Seeded {len(added)} offline HDR/LDR fallback cubemap VTF entries.\n"
            except (OSError, ValueError) as error:
                extra_diagnostics.append(
                    CompileDiagnostic(
                        "cubemap_fallback_failed",
                        f"Could not seed fallback cubemaps into BSP: {error}",
                        DiagnosticSeverity.WARNING,
                    )
                )
        return replace(
            result,
            stdout=result.stdout + log + cubemap_log,
            duration_seconds=result.duration_seconds + pak.duration_seconds,
            diagnostics=(*result.diagnostics, *extra_diagnostics),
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
        extra_diagnostics: list[CompileDiagnostic] = []
        if not is_map_config_blank(self.map_config_text):
            try:
                local_root = overview_root if overview_root != game_dir else None
                cfg_res = deploy_map_config(
                    map_name,
                    self.map_config_text,
                    game_dir=game_dir,
                    local_output_root=local_root,
                    remove_if_blank=False,
                    overwrite=True,
                )
                self.deployed_map_cfg_path = cfg_res.primary_path
                for cfg_path in (cfg_res.game_cfg_path, cfg_res.local_cfg_path):
                    if cfg_path is not None:
                        lines.append(f"  deployed {cfg_path}")
            except (OSError, ValueError) as error:
                extra_diagnostics.append(
                    CompileDiagnostic(
                        "map_config_deploy_failed",
                        f"Could not write cfg/maps/{map_name}.cfg: {error}",
                        DiagnosticSeverity.WARNING,
                    )
                )
        return replace(
            result,
            stdout=result.stdout + "\n".join(lines) + "\n",
            diagnostics=(*result.diagnostics, *extra_diagnostics),
        )

    def _apply_prepared_job(self, job: Any) -> None:
        self.request = job.vbsp_request
        self.lighting_request = job.lighting_request
        self.lighting_warning = job.lighting_warning
        self.pak_request = job.pak_request
        self.deploy_config = job.deploy_config
        self.map_config_text = str(job.map_config_text or "")
        self.cubemap_fallback_fog_color = job.cubemap_fallback_fog_color
        self.compile_profile = getattr(job, "compile_profile", None)

    @Slot()
    def run(self) -> None:
        try:
            try:
                if self._cancel_event.is_set():
                    result = self._cancelled_result(None, CompileStage.VBSP)
                else:
                    if self._prep_callable is not None:
                        self.progress.emit(8, "Staging VMF & custom assets…")
                        prep = self._prep_callable()
                        if self._cancel_event.is_set():
                            if getattr(prep, "job", None) is not None:
                                cleanup_compile_artifacts(prep.job.vbsp_request.input_vmf_path, strict_bsp=False)
                            result = self._cancelled_result(None, CompileStage.VBSP)
                            self.succeeded.emit(result)
                            return
                        if not getattr(prep, "success", False) or getattr(prep, "job", None) is None:
                            err_msg = getattr(prep, "error_message", None) or "Compiler launch is unavailable."
                            err_code = getattr(prep, "error_code", None)
                            self.failed.emit(CompileWorkerFailure(self.request, err_msg, error_code=err_code))
                            return
                        self._apply_prepared_job(prep.job)
                        self.job_prepared.emit(prep.job)
                    if self.request is None:
                        self.failed.emit(CompileWorkerFailure(None, "Compile application error: missing VBSP request"))
                        return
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
                if self.request is not None:
                    cleanup_compile_artifacts(self.request.input_vmf_path, strict_bsp=False)
                result = self._cancelled_result(result, result.stage)
            elif result.success:
                result = attach_compile_performance_telemetry(
                    result,
                    vvis_fast_requested=bool(self.lighting_request.fast) if self.lighting_request is not None else None,
                    compile_profile=self.compile_profile,
                    vvis_ran_hint=self.lighting_request is not None,
                )
                self.progress.emit(100, "Compile complete")
            self.succeeded.emit(result)
        finally:
            self.finished.emit()


__all__ = ["CompileWorker", "CompileWorkerFailure"]
