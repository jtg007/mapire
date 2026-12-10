"""Qt-free compile-job DTOs and synchronous headless VBSP/VVIS/VRAD/pakfile/deploy runner (Stage 6b).

Used by :class:`source.export_and_compile_service.ExportAndCompileService` so
both synchronous headless verification and background ``QThread`` workers share
one immutable compile-job contract without ``ui/`` or ``PySide6`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import inspect
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Any, Callable, Literal

import numpy as np

from core import ProjectState, TerrainResult
from core.scene import SceneObject, VmfOverlayDocument, VmfOverlaySceneBackend

from .compiler import (
    CompileDiagnostic,
    CompileProfile,
    CompileResult,
    CompileStage,
    DEFAULT_COMPILE_PROFILE,
    DiagnosticSeverity,
    GameLaunchOptions,
    GameLaunchPlan,
    LightingCompileRequest,
    LightingCompileService,
    PakRequest,
    PakResult,
    VBSPCompileRequest,
    VBSPCompileService,
    VBSPLaunchResolution,
    attach_compile_performance_telemetry,
    cleanup_compile_artifacts,
    pack_custom_assets,
)
from .cubemaps import inject_fallback_cubemaps_into_bsp
from .map_config import deploy_map_config, is_map_config_blank
from .minimap_overview import ClientDeployResult, deploy_client_map_bundle
from .vmf.document import VMFDocument
from .vmf_scene.compile_delta import CompileDeltaReport, run_vbsp_delta_against_baseline
from .vmf_scene_io_service import VmfSceneExportResult

if TYPE_CHECKING:
    pass

CompileTargetKind = Literal["terrain", "starter", "vmf_scene"]
ArtifactCompileTarget = Literal["terrain", "starter"]


def _call_optional_kwargs(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke *fn* passing only supported keyword arguments (preserves lightweight test fakes)."""

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    return fn(*args, **{k: v for k, v in kwargs.items() if k in params})


@dataclass(frozen=True)
class TerrainCompilePrepRequest:
    """Immutable request to validate toolchain and stage a smoke-enclosed terrain VMF compile."""

    state: ProjectState
    terrain: TerrainResult
    source_vmf_path: Path
    source_document: VMFDocument
    compiler_executable: Path
    game_dir: Path
    host_platform: str | None = None
    configured_launcher: tuple[str, ...] | None = None
    wine_executable: Path | str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_vmf_path", Path(self.source_vmf_path))
        object.__setattr__(self, "compiler_executable", Path(self.compiler_executable))
        object.__setattr__(self, "game_dir", Path(self.game_dir))


@dataclass(frozen=True)
class StarterCompilePrepRequest:
    """Immutable request to validate toolchain, auto-stage if needed, and prepare a starter BSP compile."""

    state: ProjectState
    terrain: TerrainResult
    compiler_executable: Path
    game_dir: Path
    compile_profile: CompileProfile = DEFAULT_COMPILE_PROFILE
    existing_vmf_path: Path | None = None
    existing_document: VMFDocument | None = None
    catalog: object | None = None
    appearance_rgb: np.ndarray | None = None
    staging_base_dir: Path | None = None
    host_platform: str | None = None
    configured_launcher: tuple[str, ...] | None = None
    wine_executable: Path | str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "compiler_executable", Path(self.compiler_executable))
        object.__setattr__(self, "game_dir", Path(self.game_dir))
        if self.existing_vmf_path is not None:
            object.__setattr__(self, "existing_vmf_path", Path(self.existing_vmf_path))
        if self.staging_base_dir is not None:
            object.__setattr__(self, "staging_base_dir", Path(self.staging_base_dir))


@dataclass(frozen=True)
class VmfSceneCompilePrepRequest:
    """Immutable request to stage and prepare a non-destructive VMF overlay BSP compile."""

    backend: VmfOverlaySceneBackend | None = None
    compiler_executable: Path = Path()
    game_dir: Path = Path()
    compile_profile: CompileProfile = DEFAULT_COMPILE_PROFILE
    staging_base_dir: Path | None = None
    host_platform: str | None = None
    configured_launcher: tuple[str, ...] | None = None
    wine_executable: Path | str | None = None
    scene_name: str | None = None
    source_vmf_path: Path | None = None
    overlay: VmfOverlayDocument | None = None
    procedural_objects: tuple[SceneObject, ...] | None = None
    minimap_snapshot: Any | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "compiler_executable", Path(self.compiler_executable))
        object.__setattr__(self, "game_dir", Path(self.game_dir))
        if self.staging_base_dir is not None:
            object.__setattr__(self, "staging_base_dir", Path(self.staging_base_dir))
        if self.backend is not None:
            if self.scene_name is None:
                object.__setattr__(self, "scene_name", self.backend.base_data.scene_name)
            if self.source_vmf_path is None:
                object.__setattr__(self, "source_vmf_path", Path(self.backend.base_data.source_vmf_path))
            if self.overlay is None:
                object.__setattr__(self, "overlay", self.backend.overlay)
            if self.procedural_objects is None:
                object.__setattr__(self, "procedural_objects", tuple(self.backend.evaluated_procedural_objects()))
            if self.minimap_snapshot is None:
                from .vmf_scene.compile_staging import capture_vmf_minimap_snapshot

                object.__setattr__(self, "minimap_snapshot", capture_vmf_minimap_snapshot(self.backend))
        else:
            if self.source_vmf_path is None or self.overlay is None or not self.scene_name:
                raise ValueError(
                    "VmfSceneCompilePrepRequest requires either backend or (scene_name, source_vmf_path, overlay)"
                )
            object.__setattr__(self, "source_vmf_path", Path(self.source_vmf_path))
            object.__setattr__(self, "procedural_objects", tuple(self.procedural_objects or ()))


@dataclass(frozen=True)
class PreparedCompileJob:
    """Complete immutable compile job specification ready for ``CompileWorker`` or headless execution."""

    target_kind: CompileTargetKind
    artifact_compile_target: ArtifactCompileTarget
    source_vmf_path: Path
    compile_input_vmf_path: Path
    clean_map_name: str
    overview_root: Path
    staged_in_temp: bool
    compile_profile: CompileProfile
    compile_profile_label: str | None
    launch_resolution: VBSPLaunchResolution
    vbsp_request: VBSPCompileRequest
    lighting_request: LightingCompileRequest | None
    lighting_warning: CompileDiagnostic | None
    pak_request: PakRequest | None
    deploy_config: tuple[Path, str, Path] | None
    map_config_text: str = ""
    cubemap_fallback_fog_color: str | None = None
    staged_starter_document: VMFDocument | None = None
    vmf_export_result: VmfSceneExportResult | None = None
    status_message: str = ""
    delta_baseline_vmf_path: Path | None = None
    fail_on_delta_regression: bool = False


@dataclass(frozen=True)
class CompilePreparationResult:
    """Immutable result of compile preflight validation and staging."""

    success: bool
    job: PreparedCompileJob | None = None
    launch_resolution: VBSPLaunchResolution | None = None
    error_code: str | None = None
    error_message: str | None = None

    def require_job(self) -> PreparedCompileJob:
        if not self.success or self.job is None:
            raise ValueError(self.error_message or "Compile preparation did not succeed.")
        return self.job


@dataclass(frozen=True)
class ExecutedCompileJobResult:
    """Immutable outcome of running a :class:`PreparedCompileJob` synchronously end-to-end."""

    job: PreparedCompileJob
    compile_result: CompileResult
    deployed_bundle: ClientDeployResult | None = None
    deployed_map_cfg_path: Path | None = None
    fallback_cubemaps_added: tuple[str, ...] = ()
    compile_delta_report: CompileDeltaReport | None = None
    pak_result: PakResult | None = None


@dataclass(frozen=True)
class EmpiresLaunchPlanRequest:
    """Immutable inputs required to resolve the Empires client launch plan for the active map."""

    game_dir: Path | None
    map_name: str
    deployed_bsp_path: Path | None = None
    starter_vmf_path: Path | None = None
    project_path: Path | None = None
    host_platform: str | None = None
    wine_executable: Path | str | None = None
    options: GameLaunchOptions = GameLaunchOptions()


@dataclass(frozen=True)
class CubemapPlanRequest:
    """Immutable inputs required to plan an optional Empires DX9 cubemap bake."""

    game_dir: Path | None
    launch_plan: GameLaunchPlan | None
    host_platform: str | None = None
    wine_executable: Path | str | None = None


def format_compile_failure(result: CompileResult) -> tuple[str, str]:
    """Return ``(headline, details_text)`` summarizing a failed :class:`CompileResult`."""

    stage_label = result.stage.value
    first_diag = result.diagnostics[0] if result.diagnostics else None
    headline = (
        f"Compile failed at {stage_label}: {first_diag.message}"
        if first_diag is not None
        else f"Compile failed at {stage_label} (exit code {result.return_code})"
    )
    lines = [f"Stage: {stage_label}", f"Exit code: {result.return_code}"]
    if result.diagnostics:
        lines.extend(["", "Diagnostics:"])
        lines.extend(f"  [{d.code}] {d.message}" for d in result.diagnostics)
    tail_lines: list[str] = []
    for label, text in (("stderr", result.stderr), ("stdout", result.stdout)):
        non_empty = [ln.rstrip() for ln in (text or "").splitlines() if ln.strip()]
        if non_empty:
            tail_lines.append(f"--- {label} (last lines) ---")
            tail_lines.extend(non_empty[-30:])
    if tail_lines:
        lines.extend(["", *tail_lines])
    return headline, "\n".join(lines)


def execute_prepared_compile_job(
    job: PreparedCompileJob,
    *,
    vbsp_service: VBSPCompileService | None = None,
    lighting_service: LightingCompileService | None = None,
    cancel_event: Event | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
) -> ExecutedCompileJobResult:
    """Run VBSP -> VVIS/VRAD -> Pakfile -> Cubemap Fallback -> Client Deploy synchronously (Qt-free)."""

    cancel = cancel_event if cancel_event is not None else Event()
    vbsp_svc = vbsp_service or VBSPCompileService()
    light_svc = lighting_service or LightingCompileService()
    emit = progress_callback if progress_callback is not None else (lambda _pct, _msg: None)

    def _cancelled(prior: CompileResult | None, stage: CompileStage) -> CompileResult:
        diag = CompileDiagnostic("compile_cancelled", "Compile cancelled by user", DiagnosticSeverity.WARNING)
        if prior is None:
            return CompileResult(
                False, stage, None, job.vbsp_request.command, "", "", None, 0.0, (diag,), cancelled=True
            )
        diags = (
            prior.diagnostics
            if any(d.code == "compile_cancelled" for d in prior.diagnostics)
            else (*prior.diagnostics, diag)
        )
        return replace(prior, success=False, stage=stage, output_bsp_path=None, diagnostics=diags, cancelled=True)

    if cancel.is_set():
        cleanup_compile_artifacts(job.vbsp_request.input_vmf_path, strict_bsp=False)
        return ExecutedCompileJobResult(job=job, compile_result=_cancelled(None, CompileStage.VBSP))

    emit(15, "Compiling geometry (VBSP)…")
    result: CompileResult = _call_optional_kwargs(vbsp_svc.compile, job.vbsp_request, cancel_event=cancel)

    compile_delta_report: CompileDeltaReport | None = None
    if job.delta_baseline_vmf_path is not None and not result.cancelled and not cancel.is_set():
        emit(32, "Comparing VBSP output against baseline VMF…")
        compile_delta_report = run_vbsp_delta_against_baseline(
            job.delta_baseline_vmf_path,
            result,
            compiler_executable=job.vbsp_request.compiler_executable,
            game_path=job.vbsp_request.game_path,
            launcher=job.vbsp_request.launcher,
            timeout_seconds=job.vbsp_request.timeout_seconds,
            vbsp_service=vbsp_svc,
            cancel_event=cancel,
        )
        delta_lines = [
            "\n--- vbsp-delta ---",
            f"baseline: {job.delta_baseline_vmf_path}",
            f"no_regressions: {compile_delta_report.no_regressions}",
        ]
        if compile_delta_report.new_error_codes:
            delta_lines.append("new_error_codes: " + ", ".join(compile_delta_report.new_error_codes))
        if compile_delta_report.new_leak:
            delta_lines.append("new_leak: true")
        if compile_delta_report.new_areaportal_errors:
            delta_lines.append("new_areaportal_errors: " + "; ".join(compile_delta_report.new_areaportal_errors))
        result = replace(result, stdout=result.stdout + "\n".join(delta_lines) + "\n")
        if not compile_delta_report.no_regressions:
            reasons: list[str] = []
            if compile_delta_report.new_leak:
                reasons.append("new leak introduced")
            if compile_delta_report.new_areaportal_errors:
                reasons.append(f"{len(compile_delta_report.new_areaportal_errors)} new areaportal error(s)")
            if compile_delta_report.new_error_codes:
                reasons.append("new error code(s): " + ", ".join(compile_delta_report.new_error_codes))
            if not reasons:
                reasons.append("exported VMF failed VBSP where baseline succeeded")
            severity = DiagnosticSeverity.ERROR if job.fail_on_delta_regression else DiagnosticSeverity.WARNING
            delta_diag = CompileDiagnostic(
                "vbsp_delta_regression",
                "VBSP baseline regression detected: " + "; ".join(reasons),
                severity,
            )
            result = replace(
                result,
                diagnostics=(*result.diagnostics, delta_diag),
                success=False if job.fail_on_delta_regression else result.success,
                output_bsp_path=None if job.fail_on_delta_regression else result.output_bsp_path,
            )

    if result.success and not result.cancelled:
        if cancel.is_set():
            result = _cancelled(result, CompileStage.VVIS)
        elif job.lighting_request is None:
            if job.lighting_warning is not None:
                result = replace(result, diagnostics=(*result.diagnostics, job.lighting_warning))
        else:
            vvis_tag = "VVIS -fast" if job.lighting_request.fast else "VVIS full"
            vrad_tag = (
                "VRAD -fast"
                if getattr(job.lighting_request, "vrad_fast", False)
                else (
                    "VRAD -hdr"
                    if (job.lighting_request.hdr and getattr(job.lighting_request, "hdr_only", False))
                    else ("VRAD HDR+LDR" if job.lighting_request.hdr else "VRAD LDR")
                )
            )

            def _on_stage(stage: CompileStage) -> None:
                if stage is CompileStage.VVIS:
                    emit(45, f"Computing visibility ({vvis_tag})…")
                elif stage is CompileStage.VRAD:
                    emit(68, f"Computing lighting ({vrad_tag})…")

            emit(45, f"Computing visibility ({vvis_tag})…")
            light = _call_optional_kwargs(
                light_svc.compile, job.lighting_request, cancel_event=cancel, stage_callback=_on_stage
            )
            prior_logs = "".join(f"\n--- {s.stage.value} ---\n{s.stdout}" for s in light.stages[:-1])
            if not light.success:
                failing = light.stages[-1]
                combined = result.stdout + prior_logs + (
                    f"\n--- {failing.stage.value} ---\n{failing.stdout}" if failing.stdout else ""
                )
                result = replace(
                    failing,
                    stdout=combined,
                    duration_seconds=result.duration_seconds + light.duration_seconds,
                    cancelled=bool(getattr(light, "cancelled", False) or failing.cancelled or cancel.is_set()),
                    leak_pointfile_path=result.leak_pointfile_path,
                )
            else:
                logs = "".join(f"\n--- {s.stage.value} ---\n{s.stdout}" for s in light.stages)
                result = replace(
                    result,
                    stdout=result.stdout + logs,
                    duration_seconds=result.duration_seconds + light.duration_seconds,
                )

    fallback_added: tuple[str, ...] = ()
    pak_result: PakResult | None = None
    if result.success and not result.cancelled and job.pak_request is not None:
        if cancel.is_set():
            result = _cancelled(result, CompileStage.PAKFILE)
        else:
            emit(88, "Packing custom assets…")
            pak = _call_optional_kwargs(pack_custom_assets, job.pak_request, cancel_event=cancel)
            pak_result = pak
            log = f"\n--- {CompileStage.PAKFILE.value} ---\n{pak.log_text()}"
            if getattr(pak, "cancelled", False) or cancel.is_set():
                result = _cancelled(
                    replace(
                        result,
                        stdout=result.stdout + log,
                        duration_seconds=result.duration_seconds + pak.duration_seconds,
                    ),
                    CompileStage.PAKFILE,
                )
            elif not pak.success:
                result = replace(
                    result,
                    success=False,
                    stage=CompileStage.PAKFILE,
                    return_code=None,
                    stdout=result.stdout + log,
                    output_bsp_path=None,
                    diagnostics=(*result.diagnostics, *pak.diagnostics),
                )
            else:
                extra_diags = list(pak.diagnostics)
                cubemap_log = ""
                if job.cubemap_fallback_fog_color is not None and result.output_bsp_path is not None:
                    try:
                        fallback_added = inject_fallback_cubemaps_into_bsp(
                            result.output_bsp_path,
                            map_name=job.pak_request.map_name,
                            fog_color=job.cubemap_fallback_fog_color,
                            overwrite_existing=False,
                        )
                        if fallback_added:
                            cubemap_log = f"Seeded {len(fallback_added)} offline HDR/LDR fallback cubemap VTF entries.\n"
                    except (OSError, ValueError) as exc:
                        extra_diags.append(
                            CompileDiagnostic(
                                "cubemap_fallback_failed",
                                f"Could not seed fallback cubemaps into BSP: {exc}",
                                DiagnosticSeverity.WARNING,
                            )
                        )
                result = replace(
                    result,
                    stdout=result.stdout + log + cubemap_log,
                    duration_seconds=result.duration_seconds + pak.duration_seconds,
                    diagnostics=(*result.diagnostics, *extra_diags),
                )

    deployed_bundle: ClientDeployResult | None = None
    deployed_cfg_path: Path | None = None
    if result.success and not result.cancelled and job.deploy_config is not None and result.output_bsp_path is not None:
        if cancel.is_set():
            result = _cancelled(result, result.stage)
        else:
            game_dir, map_name, overview_root = job.deploy_config
            emit(95, "Deploying BSP & minimap to Empires folders…")
            try:
                deployed_bundle = deploy_client_map_bundle(
                    result.output_bsp_path, game_dir, map_name, overview_source_root=overview_root
                )
            except OSError as exc:
                warning = CompileDiagnostic(
                    "client_deploy_failed",
                    f"Could not copy compiled map/minimap into {game_dir}: {exc}",
                    DiagnosticSeverity.WARNING,
                )
                result = replace(result, diagnostics=(*result.diagnostics, warning))
            else:
                lines = ["\n--- deploy ---", f"map name: {deployed_bundle.map_name}"]
                lines.extend(f"  deployed {p}" for p in deployed_bundle.all_paths)
                cfg_diags: list[CompileDiagnostic] = []
                if not is_map_config_blank(job.map_config_text):
                    try:
                        local_root = overview_root if overview_root != game_dir else None
                        cfg_res = deploy_map_config(
                            map_name,
                            job.map_config_text,
                            game_dir=game_dir,
                            local_output_root=local_root,
                            remove_if_blank=False,
                            overwrite=True,
                        )
                        deployed_cfg_path = cfg_res.primary_path
                        for cfg_path in (cfg_res.game_cfg_path, cfg_res.local_cfg_path):
                            if cfg_path is not None:
                                lines.append(f"  deployed {cfg_path}")
                    except (OSError, ValueError) as exc:
                        cfg_diags.append(
                            CompileDiagnostic(
                                "map_config_deploy_failed",
                                f"Could not write cfg/maps/{map_name}.cfg: {exc}",
                                DiagnosticSeverity.WARNING,
                            )
                        )
                result = replace(
                    result,
                    stdout=result.stdout + "\n".join(lines) + "\n",
                    diagnostics=(*result.diagnostics, *cfg_diags),
                )

    if result.cancelled or cancel.is_set():
        cleanup_compile_artifacts(job.vbsp_request.input_vmf_path, strict_bsp=False)
        result = _cancelled(result, result.stage)
    elif result.success:
        result = attach_compile_performance_telemetry(
            result,
            vvis_fast_requested=bool(job.lighting_request.fast) if job.lighting_request is not None else None,
            compile_profile=job.compile_profile,
            vvis_ran_hint=job.lighting_request is not None,
        )
        emit(100, "Compile complete")

    return ExecutedCompileJobResult(
        job=job,
        compile_result=result,
        deployed_bundle=deployed_bundle,
        deployed_map_cfg_path=deployed_cfg_path,
        fallback_cubemaps_added=fallback_added,
        compile_delta_report=compile_delta_report,
        pak_result=pak_result,
    )


__all__ = [
    "ArtifactCompileTarget",
    "CompilePreparationResult",
    "CompileTargetKind",
    "CubemapPlanRequest",
    "EmpiresLaunchPlanRequest",
    "ExecutedCompileJobResult",
    "PreparedCompileJob",
    "StarterCompilePrepRequest",
    "TerrainCompilePrepRequest",
    "VmfSceneCompilePrepRequest",
    "execute_prepared_compile_job",
    "format_compile_failure",
]
