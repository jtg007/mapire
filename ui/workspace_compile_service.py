"""Qt-free compile, cubemap, launch, and declarative action-state coordinator helper.

Extracted from ``ui/workspace_coordinator.py`` in Etappe 0 to keep ``WorkspaceCoordinator``
well under its 900-line ratchet with zero Qt/widget coupling and zero behavioral changes.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event
from typing import Any, Callable

import numpy as np

from source.compiler import (
    CompileProfile,
    CompileResult,
    CubemapBuildPlan,
    CubemapBuildResult,
    GameLaunchPlan,
    GameLaunchResult,
    LightingCompileService,
    VBSPCompileService,
    VBSPLaunchMode,
    VBSPLaunchResolution,
)
from source.export_and_compile_service import (
    CompilePreparationResult,
    CubemapPlanRequest,
    EmpiresLaunchPlanRequest,
    ExecutedCompileJobResult,
    ExportAndCompileService,
    MinimapExportRequest,
    MinimapExportResult,
    PreparedCompileJob,
    StarterCompilePrepRequest,
    StarterVmfExportRequest,
    StarterVmfExportResult,
    TerrainCompilePrepRequest,
    TerrainVmfExportRequest,
    TerrainVmfExportResult,
    format_compile_failure,
)
from source.minimap_overview import ClientDeployResult

from .editor_session import ActiveCompileState, ArtifactState, EditorMode, EditorSession
from .tools import EditorTool
from .vmf_editing_service import VmfEditingService


@dataclass(frozen=True)
class WorkspaceSaveResult:
    """Immutable outcome of a unified ``WorkspaceCoordinator.save(...)`` operation."""

    mode: EditorMode
    saved_path: Path
    status_message: str


@dataclass(frozen=True)
class CompileOutcomeSummary:
    """Immutable summary produced when applying a completed :class:`CompileResult` to the session."""

    succeeded: bool
    cancelled: bool
    starter: bool
    artifacts: ArtifactState
    status_message: str
    error_headline: str | None = None
    error_details: str | None = None
    deploy_warning_message: str | None = None


@dataclass(frozen=True)
class WorkspaceActionState:
    """UI-agnostic action enablement and tooltip snapshot computed from :class:`EditorSession`."""

    mode: EditorMode
    procedural_active: bool
    vmf_overlay_active: bool
    can_save: bool
    can_undo: bool
    can_redo: bool
    can_export_minimap: bool
    can_export_terrain_vmf: bool
    can_export_starter_vmf: bool
    can_export_vmf_scene: bool
    compile_terrain_available: bool
    compile_starter_available: bool
    compile_vmf_action_enabled: bool
    cancel_compile_enabled: bool
    launch_empires_available: bool
    launch_empires_tooltip: str
    launch_plan: GameLaunchPlan | None
    build_cubemaps_available: bool
    build_cubemaps_tooltip: str
    cubemap_plan: CubemapBuildPlan | None
    window_title: str
    allowed_tools: frozenset[EditorTool] | None = None


class WorkspaceCompileService:
    """Qt-free delegate for compile preparation/recording, Empires launch, cubemaps, and action state."""

    def __init__(
        self,
        session: EditorSession,
        export_service: ExportAndCompileService,
        vmf_editing: VmfEditingService,
        *,
        flush_pending_map_config: Callable[[], str | None],
    ) -> None:
        self._session = session
        self._export_svc = export_service
        self._vmf_editing = vmf_editing
        self._flush_pending_map_config = flush_pending_map_config

    def require_fresh_procedural_terrain(self):
        if self._session.is_vmf_overlay_mode:
            raise ValueError("Procedural exports are unavailable while a VMF overlay scene is active.")
        ctrl = self._session.project_controller
        if ctrl.terrain_generation_pending:
            raise ValueError("Terrain settings changed — generate again before exporting.")
        terrain = ctrl.terrain_result
        if terrain is None:
            raise ValueError("No terrain generated.")
        ctrl.flush_pending_terrain_views()
        return terrain

    def export_terrain_vmf(
        self,
        output_path: str | Path,
        *,
        catalog: object | None = None,
        overwrite: bool = True,
    ) -> TerrainVmfExportResult:
        terrain = self.require_fresh_procedural_terrain()
        res = self._export_svc.export_terrain_vmf(
            TerrainVmfExportRequest(
                state=self._session.project_controller.state,
                terrain=terrain,
                output_path=Path(output_path),
                game_dir=self._session.game_dir,
                catalog=catalog,
                overwrite=overwrite,
            )
        )
        self._session.bind_terrain_vmf_export(res.document, res.output_path, vis_status_text=res.vis_status_text)
        return res

    def export_starter_vmf(
        self,
        output_path: str | Path,
        *,
        catalog: object | None = None,
        overwrite: bool = True,
        populate_structures: bool = True,
        stage_game_assets: bool = True,
    ) -> StarterVmfExportResult:
        terrain = self.require_fresh_procedural_terrain()
        self._flush_pending_map_config()
        res = self._export_svc.export_starter_vmf(
            StarterVmfExportRequest(
                state=self._session.project_controller.state,
                terrain=terrain,
                output_path=Path(output_path),
                game_dir=self._session.game_dir,
                compile_profile=self._session.compile_profile,
                catalog=catalog,
                appearance_rgb=self._session.cached_appearance_rgb_for(terrain),
                overwrite=overwrite,
                populate_structures=bool(populate_structures),
                stage_game_assets=bool(stage_game_assets),
            )
        )
        self._session.bind_starter_vmf_export(
            res.document,
            res.output_path,
            deployed_minimap_path=res.overview_txt_path,
            deployed_map_cfg_path=res.deployed_map_cfg_path,
            vis_status_text=res.vis_status_text,
            cubemap_status_text=res.cubemap_status_text,
        )
        return res

    def export_minimap(
        self,
        output_path: str | Path,
        *,
        include_overlays: bool = True,
        rendered_rgb_override: np.ndarray | None = None,
        size_px: int | None = None,
    ) -> MinimapExportResult:
        terrain = self.require_fresh_procedural_terrain()
        res = self._export_svc.export_minimap(
            MinimapExportRequest(
                state=self._session.project_controller.state,
                terrain=terrain,
                output_path=Path(output_path),
                game_dir=self._session.game_dir,
                appearance_rgb=self._session.cached_appearance_rgb_for(terrain),
                rendered_rgb_override=rendered_rgb_override,
                include_overlays=include_overlays,
                size_px=size_px,
            )
        )
        self._session.bind_minimap_export(res.output_path)
        return res

    def record_compile_preflight_unavailable(
        self,
        compiler_path: str | Path,
        code: str,
        message: str,
    ) -> ArtifactState:
        cp = Path(compiler_path)
        resolution = VBSPLaunchResolution(
            launcher=(),
            mode=VBSPLaunchMode.UNAVAILABLE,
            compiler_path=cp,
            display_text=f"Unavailable — {message}",
            diagnostic_code=code,
            diagnostic_message=message,
        )
        return self._session.update_artifacts(replace(self._session.artifacts, launch_resolution=resolution))

    def prepare_compile(
        self,
        *,
        starter: bool = False,
        compiler_executable: str | Path,
        game_dir: str | Path | None = None,
        catalog: object | None = None,
        staging_base_dir: str | Path | None = None,
    ) -> CompilePreparationResult:
        if self._session.compile_state.running:
            return CompilePreparationResult(
                False, error_code="compile_already_running", error_message="A map compile is already running."
            )
        resolved_game_dir = Path(game_dir) if game_dir is not None else self._session.game_dir
        if resolved_game_dir is None:
            return CompilePreparationResult(
                False, error_code="game_path_missing", error_message="selected game directory does not exist"
            )
        staging_base = Path(staging_base_dir) if staging_base_dir is not None else None
        ctrl = self._session.project_controller

        if self._session.is_vmf_overlay_mode:
            prep = self._vmf_editing.prepare_compile(
                compiler_executable=compiler_executable, game_dir=resolved_game_dir, staging_base_dir=staging_base
            )
        else:
            self._flush_pending_map_config()
            ctrl.flush_pending_terrain_views()
            if ctrl.terrain_generation_pending:
                return CompilePreparationResult(
                    False,
                    error_code="terrain_stale",
                    error_message="Terrain settings changed — generate again before compiling.",
                )
            terrain = ctrl.terrain_result
            if terrain is None:
                return CompilePreparationResult(
                    False, error_code="terrain_missing", error_message="Generate terrain before compiling."
                )
            if starter:
                prep = self._export_svc.prepare_starter_compile(
                    StarterCompilePrepRequest(
                        state=ctrl.state,
                        terrain=terrain,
                        compiler_executable=Path(compiler_executable),
                        game_dir=resolved_game_dir,
                        compile_profile=self._session.compile_profile,
                        existing_vmf_path=self._session.artifacts.starter_vmf_path,
                        existing_document=self._session.starter_vmf_document,
                        catalog=catalog,
                        appearance_rgb=self._session.cached_appearance_rgb_for(terrain),
                        staging_base_dir=staging_base,
                        host_platform=self._session.host_platform,
                        configured_launcher=self._session.configured_launcher,
                        wine_executable=self._session.wine_executable,
                    )
                )
            else:
                src_vmf = self._session.artifacts.terrain_vmf_path
                src_doc = self._session.terrain_vmf_document
                if src_vmf is None or not src_vmf.is_file() or src_doc is None:
                    return CompilePreparationResult(
                        False, error_code="terrain_vmf_missing", error_message="Export a terrain VMF before compiling."
                    )
                prep = self._export_svc.prepare_terrain_compile(
                    TerrainCompilePrepRequest(
                        state=ctrl.state,
                        terrain=terrain,
                        source_vmf_path=src_vmf,
                        source_document=src_doc,
                        compiler_executable=Path(compiler_executable),
                        game_dir=resolved_game_dir,
                        host_platform=self._session.host_platform,
                        configured_launcher=self._session.configured_launcher,
                        wine_executable=self._session.wine_executable,
                    )
                )

        if prep.launch_resolution is not None:
            self._session.update_artifacts(replace(self._session.artifacts, launch_resolution=prep.launch_resolution))
        return prep

    def record_compile_started(self, job: PreparedCompileJob) -> ArtifactState:
        prev = self._session.compile_state
        self._session.set_compile_state(
            ActiveCompileState(
                True,
                prev.run_id + 1,
                job.target_kind,
                job.artifact_compile_target,
                job.staged_in_temp,
                prev.last_error_details,
            )
        )
        if job.artifact_compile_target == "starter":
            return self._session.update_artifacts(
                replace(
                    self._session.artifacts,
                    launch_resolution=job.launch_resolution,
                    starter_compile_input_vmf_path=job.compile_input_vmf_path,
                    starter_compile_result=None,
                    compile_target="starter",
                    compile_profile_label=job.compile_profile_label,
                )
            )
        return self._session.update_artifacts(
            replace(
                self._session.artifacts,
                launch_resolution=job.launch_resolution,
                compile_input_vmf_path=job.compile_input_vmf_path,
                compile_result=None,
                compile_target="terrain",
                compile_profile_label=None,
            )
        )

    @staticmethod
    def with_compile_result(cur_art: ArtifactState, starter: bool, result: CompileResult | None) -> ArtifactState:
        if starter:
            return replace(cur_art, starter_compile_result=result, compile_target="starter")
        return replace(cur_art, compile_result=result, compile_target="terrain")

    def record_compile_outcome(
        self,
        result: CompileResult,
        *,
        deployed_bundle: ClientDeployResult | None = None,
        deployed_map_cfg_path: Path | None = None,
        fallback_cubemaps_added: tuple[str, ...] = (),
    ) -> CompileOutcomeSummary:
        cstate = self._session.compile_state
        starter = cstate.artifact_target == "starter"
        cur_art = self._session.artifacts

        if getattr(result, "cancelled", False):
            self._session.update_artifacts(self.with_compile_result(cur_art, starter, result))
            return CompileOutcomeSummary(False, True, starter, self._session.artifacts, "Compile cancelled.")

        if not result.success:
            self._session.update_artifacts(self.with_compile_result(cur_art, starter, result))
            headline, details = format_compile_failure(result)
            self._session.set_compile_state(replace(cstate, last_error_details=details))
            return CompileOutcomeSummary(
                False,
                False,
                starter,
                self._session.artifacts,
                headline,
                error_headline=headline,
                error_details=details,
            )

        if starter:
            cubemap_status = (
                f"Cubemaps: seeded {len(fallback_cubemaps_added)} offline HDR/LDR fallback entries "
                "(optional DX9 bake available)."
                if len(fallback_cubemaps_added) > 0
                else cur_art.cubemap_status_text
            )
            updated = replace(
                cur_art,
                starter_bsp_path=(
                    (deployed_bundle.local_bsp_path or deployed_bundle.bsp_path)
                    if (cstate.staged_in_temp and deployed_bundle is not None)
                    else result.output_bsp_path
                ),
                deployed_bsp_path=deployed_bundle.bsp_path if deployed_bundle is not None else None,
                deployed_minimap_path=(
                    deployed_bundle.txt_path if deployed_bundle is not None else cur_art.deployed_minimap_path
                ),
                deployed_map_cfg_path=(
                    deployed_map_cfg_path if deployed_map_cfg_path is not None else cur_art.deployed_map_cfg_path
                ),
                cubemap_status_text=cubemap_status,
                starter_compile_result=result,
                compile_target="starter",
            )
        else:
            updated = replace(
                cur_art,
                bsp_path=result.output_bsp_path,
                compile_result=result,
                compile_target="terrain",
            )
        self._session.update_artifacts(updated)

        deploy_warning = next(
            (d for d in getattr(result, "diagnostics", ()) if d.code == "client_deploy_failed"),
            None,
        )
        warn_msg: str | None = None
        if starter and deploy_warning is not None:
            warn_msg = (
                f"BSP compiled to {result.output_bsp_path}, but copying to the Empires maps folder failed: "
                f"{deploy_warning.message} (Close Empires if the .bsp file is locked, then recompile.)"
            )
            status = warn_msg
        elif starter and deployed_bundle is not None:
            has_minimap = bool(
                getattr(
                    deployed_bundle,
                    "has_minimap",
                    deployed_bundle.vtf_path is not None and deployed_bundle.txt_path is not None,
                )
            )
            minimap_tag = " (+ minimap)" if has_minimap else ""
            status = (
                f"Compiled & installed {deployed_bundle.bsp_path.name}{minimap_tag} "
                f"into {deployed_bundle.bsp_path.parent}"
            )
        else:
            status = f"Compiled BSP to {result.output_bsp_path}"

        return CompileOutcomeSummary(
            True, False, starter, self._session.artifacts, status, deploy_warning_message=warn_msg
        )

    def record_compile_worker_failure(self, message: str) -> ArtifactState:
        starter = self._session.compile_state.artifact_target == "starter"
        updated = self.with_compile_result(self._session.artifacts, starter, None)
        self._session.set_compile_state(replace(self._session.compile_state, last_error_details=message))
        return self._session.update_artifacts(updated)

    def record_compile_finished(self) -> None:
        self._session.set_compile_state(replace(self._session.compile_state, running=False))

    def execute_compile_job(
        self,
        job: PreparedCompileJob,
        *,
        vbsp_service: VBSPCompileService | None = None,
        lighting_service: LightingCompileService | None = None,
        cancel_event: Event | None = None,
        progress_callback: Callable[[int, str], None] | None = None,
    ) -> tuple[ExecutedCompileJobResult, CompileOutcomeSummary]:
        self.record_compile_started(job)
        try:
            executed = self._export_svc.execute_compile_job(
                job,
                vbsp_service=vbsp_service,
                lighting_service=lighting_service,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
            )
            summary = self.record_compile_outcome(
                executed.compile_result,
                deployed_bundle=executed.deployed_bundle,
                deployed_map_cfg_path=executed.deployed_map_cfg_path,
                fallback_cubemaps_added=executed.fallback_cubemaps_added,
            )
        finally:
            self.record_compile_finished()
        return executed, summary

    def current_empires_launch_plan(self) -> GameLaunchPlan | None:
        ctrl = self._session.project_controller
        if self._session.is_vmf_overlay_mode:
            be = self._session.scene_controller.vmf_backend
            if be is None:
                return None
            use_cordon = (
                self._session.compile_profile is CompileProfile.FAST_REGION_CORDON
                and be.overlay.cordon is not None
                and be.overlay.cordon.enabled
            )
            vmf_map_name = f"{be.scene_name}{'_cordon' if use_cordon else '_mapire'}"
            return self._export_svc.resolve_empires_launch_plan(
                EmpiresLaunchPlanRequest(
                    game_dir=self._session.game_dir,
                    map_name=vmf_map_name,
                    deployed_bsp_path=self._session.artifacts.deployed_bsp_path,
                    starter_vmf_path=None,
                    project_path=None,
                    host_platform=self._session.host_platform,
                    wine_executable=self._session.wine_executable,
                    options=self._session.launch_options,
                )
            )
        return self._export_svc.resolve_empires_launch_plan(
            EmpiresLaunchPlanRequest(
                game_dir=self._session.game_dir,
                map_name=ctrl.state.map_name,
                deployed_bsp_path=self._session.artifacts.deployed_bsp_path,
                starter_vmf_path=self._session.artifacts.starter_vmf_path,
                project_path=ctrl.project_path,
                host_platform=self._session.host_platform,
                wine_executable=self._session.wine_executable,
                options=self._session.launch_options,
            )
        )

    def launch_map_in_empires(self, *, popen_fn: Callable[..., Any] | None = None) -> GameLaunchResult:
        plan = self.current_empires_launch_plan()
        if plan is None:
            raise ValueError("Compile and deploy the map into the Empires folder first.")
        if not plan.available:
            raise ValueError(plan.diagnostic_message or "Empires launch plan is unavailable.")
        return self._export_svc.launch_empires(plan, popen_fn=popen_fn)

    def current_cubemap_build_plan(self) -> CubemapBuildPlan | None:
        return self._export_svc.plan_cubemap_build(
            CubemapPlanRequest(
                game_dir=self._session.game_dir,
                launch_plan=self.current_empires_launch_plan(),
                host_platform=self._session.host_platform,
                wine_executable=self._session.wine_executable,
            )
        )

    def record_cubemap_build_started(self, map_name: str) -> ArtifactState:
        return self._session.update_artifacts(
            replace(
                self._session.artifacts,
                cubemap_status_text=f"Cubemaps: baking HDR+LDR reflections via Empires DX9 ({map_name})…",
            )
        )

    def record_cubemap_build_completed(self, result: CubemapBuildResult) -> str:
        if result.success:
            status = (
                f"Cubemaps: baked via Empires DX9 "
                f"({int(result.hdr_cubemaps_packed)} HDR, {int(result.ldr_cubemaps_packed)} LDR "
                f"in {result.duration_seconds:.1f}s)."
            )
            self._session.update_artifacts(replace(self._session.artifacts, cubemap_status_text=status))
            return status
        msg = result.diagnostic_message or (
            "Cubemap build cancelled." if result.cancelled else "Empires DX9 cubemap build failed."
        )
        self._session.update_artifacts(replace(self._session.artifacts, cubemap_status_text=f"Cubemaps: {msg}"))
        return msg

    def record_cubemap_build_failed(self, message: str) -> ArtifactState:
        return self._session.update_artifacts(
            replace(self._session.artifacts, cubemap_status_text=f"Cubemaps: {message}")
        )

    def action_state(
        self,
        *,
        generation_running: bool = False,
        cubemap_running: bool = False,
        io_running: bool = False,
        product_name: str = "Mapire",
    ) -> WorkspaceActionState:
        caps = self._session.capabilities
        proc_ok = caps.supports_procedural_generation
        vmf_active = self._session.is_vmf_overlay_mode
        compile_running = self._session.compile_state.running
        ctrl = self._session.project_controller
        terrain = ctrl.terrain_result
        terrain_stale = ctrl.terrain_generation_pending
        art = self._session.artifacts

        resolution_ok = art.launch_resolution is None or art.launch_resolution.available
        compile_terrain_ok = (
            proc_ok
            and not terrain_stale
            and terrain is not None
            and not io_running
            and self._session.terrain_vmf_document is not None
            and art.terrain_vmf_path is not None
            and art.terrain_vmf_path.is_file()
            and resolution_ok
            and not compile_running
        )
        compile_starter_ok = (
            proc_ok
            and not terrain_stale
            and terrain is not None
            and resolution_ok
            and not compile_running
            and not io_running
        )

        launch_plan = self.current_empires_launch_plan()
        launch_ok = (
            (proc_ok or vmf_active)
            and not compile_running
            and not generation_running
            and not io_running
            and launch_plan is not None
            and launch_plan.available
        )
        stale_note = (
            " (Project has uncompiled changes — recompile to test latest edits.)"
            if (terrain_stale or self._session.is_dirty)
            else ""
        )
        launch_tip = (
            f"Launch Empires directly into {launch_plan.map_name} ({launch_plan.display_text}).{stale_note}"
            if launch_plan is not None and launch_plan.available
            else (
                launch_plan.diagnostic_message
                if launch_plan is not None and launch_plan.diagnostic_message
                else "Compile & deploy the map first to enable Launch Map in Empires."
            )
        )

        cubemap_plan = self.current_cubemap_build_plan()
        cubemap_ok = (
            (proc_ok or vmf_active)
            and not compile_running
            and not generation_running
            and not io_running
            and not cubemap_running
            and cubemap_plan is not None
            and cubemap_plan.available
        )
        cubemap_tip = (
            f"Run Empires DX9 client to bake real HDR+LDR cubemaps for {cubemap_plan.map_name} ({cubemap_plan.display_text})."
            if cubemap_plan is not None and cubemap_plan.available
            else (
                cubemap_plan.diagnostic_message
                if cubemap_plan is not None and cubemap_plan.diagnostic_message
                else "Compile & deploy the map first to enable optional DX9 cubemap baking."
            )
        )

        fresh_proc_export_ok = (
            proc_ok and not generation_running and not io_running and not terrain_stale and terrain is not None
        )
        return WorkspaceActionState(
            mode=self._session.mode,
            procedural_active=proc_ok,
            vmf_overlay_active=vmf_active,
            can_save=(not io_running)
            and ((proc_ok and (self._session.is_procedural_dirty or self._session.project_path is not None)) or vmf_active),
            can_undo=self._session.can_undo and not io_running,
            can_redo=self._session.can_redo and not io_running,
            can_export_minimap=(fresh_proc_export_ok or (vmf_active and not io_running and not compile_running)),
            can_export_terrain_vmf=fresh_proc_export_ok,
            can_export_starter_vmf=fresh_proc_export_ok,
            can_export_vmf_scene=vmf_active and not io_running,
            compile_terrain_available=compile_terrain_ok,
            compile_starter_available=compile_starter_ok,
            compile_vmf_action_enabled=(
                (proc_ok and not generation_running and compile_terrain_ok)
                or (vmf_active and not compile_running and not io_running)
            ),
            cancel_compile_enabled=compile_running,
            launch_empires_available=launch_ok,
            launch_empires_tooltip=launch_tip,
            launch_plan=launch_plan,
            build_cubemaps_available=cubemap_ok,
            build_cubemaps_tooltip=cubemap_tip,
            cubemap_plan=cubemap_plan,
            window_title=self._session.window_title(product_name),
            allowed_tools=self._session.allowed_editor_tools(),
        )


class WorkspaceCompileDelegateMixin:
    """Thin Qt-free forwarding mixin connecting ``WorkspaceCoordinator`` to ``self._compile``."""

    _compile: WorkspaceCompileService

    def _require_fresh_procedural_terrain(self):
        return self._compile.require_fresh_procedural_terrain()

    def export_terrain_vmf(
        self, output_path: str | Path, *, catalog: object | None = None, overwrite: bool = True
    ) -> TerrainVmfExportResult:
        return self._compile.export_terrain_vmf(output_path, catalog=catalog, overwrite=overwrite)

    def export_starter_vmf(
        self,
        output_path: str | Path,
        *,
        catalog: object | None = None,
        overwrite: bool = True,
        populate_structures: bool = True,
        stage_game_assets: bool = True,
    ) -> StarterVmfExportResult:
        return self._compile.export_starter_vmf(
            output_path,
            catalog=catalog,
            overwrite=overwrite,
            populate_structures=populate_structures,
            stage_game_assets=stage_game_assets,
        )

    def export_minimap(
        self,
        output_path: str | Path,
        *,
        include_overlays: bool = True,
        rendered_rgb_override: np.ndarray | None = None,
        size_px: int | None = None,
    ) -> MinimapExportResult:
        return self._compile.export_minimap(
            output_path,
            include_overlays=include_overlays,
            rendered_rgb_override=rendered_rgb_override,
            size_px=size_px,
        )

    def record_compile_preflight_unavailable(
        self, compiler_path: str | Path, code: str, message: str,
    ) -> ArtifactState:
        return self._compile.record_compile_preflight_unavailable(compiler_path, code, message)

    def prepare_compile(
        self,
        *,
        starter: bool = False,
        compiler_executable: str | Path,
        game_dir: str | Path | None = None,
        catalog: object | None = None,
        staging_base_dir: str | Path | None = None,
    ) -> CompilePreparationResult:
        return self._compile.prepare_compile(
            starter=starter,
            compiler_executable=compiler_executable,
            game_dir=game_dir,
            catalog=catalog,
            staging_base_dir=staging_base_dir,
        )

    def record_compile_started(self, job: PreparedCompileJob) -> ArtifactState:
        return self._compile.record_compile_started(job)

    def record_compile_outcome(
        self,
        result: CompileResult,
        *,
        deployed_bundle: ClientDeployResult | None = None,
        deployed_map_cfg_path: Path | None = None,
        fallback_cubemaps_added: tuple[str, ...] = (),
    ) -> CompileOutcomeSummary:
        return self._compile.record_compile_outcome(
            result,
            deployed_bundle=deployed_bundle,
            deployed_map_cfg_path=deployed_map_cfg_path,
            fallback_cubemaps_added=fallback_cubemaps_added,
        )

    def record_compile_worker_failure(self, message: str) -> ArtifactState:
        return self._compile.record_compile_worker_failure(message)

    def record_compile_finished(self) -> None:
        self._compile.record_compile_finished()

    def execute_compile_job(
        self,
        job: PreparedCompileJob,
        *,
        vbsp_service: VBSPCompileService | None = None,
        lighting_service: LightingCompileService | None = None,
        cancel_event: Event | None = None,
        progress_callback: Callable[[int, str], None] | None = None,
    ) -> tuple[ExecutedCompileJobResult, CompileOutcomeSummary]:
        return self._compile.execute_compile_job(
            job,
            vbsp_service=vbsp_service,
            lighting_service=lighting_service,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
        )

    def current_empires_launch_plan(self) -> GameLaunchPlan | None:
        return self._compile.current_empires_launch_plan()

    def launch_map_in_empires(self, *, popen_fn: Callable[..., Any] | None = None) -> GameLaunchResult:
        return self._compile.launch_map_in_empires(popen_fn=popen_fn)

    def current_cubemap_build_plan(self) -> CubemapBuildPlan | None:
        return self._compile.current_cubemap_build_plan()

    def record_cubemap_build_started(self, map_name: str) -> ArtifactState:
        return self._compile.record_cubemap_build_started(map_name)

    def record_cubemap_build_completed(self, result: CubemapBuildResult) -> str:
        return self._compile.record_cubemap_build_completed(result)

    def record_cubemap_build_failed(self, message: str) -> ArtifactState:
        return self._compile.record_cubemap_build_failed(message)

    def action_state(
        self,
        *,
        generation_running: bool = False,
        cubemap_running: bool = False,
        io_running: bool = False,
        product_name: str = "Mapire",
    ) -> WorkspaceActionState:
        return self._compile.action_state(
            generation_running=generation_running,
            cubemap_running=cubemap_running,
            io_running=io_running,
            product_name=product_name,
        )


__all__ = [
    "CompileOutcomeSummary",
    "WorkspaceActionState",
    "WorkspaceCompileDelegateMixin",
    "WorkspaceCompileService",
    "WorkspaceSaveResult",
]
