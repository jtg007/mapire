"""Qt-free workspace coordinator unifying EditorSession, ExportAndCompileService, and VmfSceneIoService.

Provides the complete headless application facade that ``MainWindow`` (Stage 6c)
and future background ``QThread`` workers (Stage 7a) delegate to without holding
local document/artifact side caches or importing ``source.*`` directly in Qt widgets.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from core import Command, CoreError, ProjectState, RushTimingResult, SkyboxSettings
from core.analysis import SceneAnalysisReport
from core.scene import OverlayReconciliation, SceneBackend, SceneCapabilities, VmfOverlayRoute
from source.compiler import (
    CompileProfile, CompileProfileSpec, CompileResult, CubemapBuildPlan, CubemapBuildResult,
    DEFAULT_COMPILE_PROFILE, GameLaunchOptions, GameLaunchPlan, GameLaunchResult,
    LightingCompileService, VBSPCompileService, VBSPLaunchMode, VBSPLaunchResolution,
)
from source.export_and_compile_service import (
    CompilePreparationResult, CubemapPlanRequest, EmpiresLaunchPlanRequest,
    ExecutedCompileJobResult, ExportAndCompileService, MinimapExportRequest,
    MinimapExportResult, PreparedCompileJob, StarterCompilePrepRequest,
    StarterVmfExportRequest, StarterVmfExportResult, TerrainCompilePrepRequest,
    TerrainVmfExportRequest, TerrainVmfExportResult, VmfSceneCompilePrepRequest,
    format_compile_failure,
)
from source.minimap_overview import ClientDeployResult
from source.qa_scenarios import QAScenarioDefinition
from source.vmf_scene_io_service import (
    VmfSceneExportResult, VmfSceneIoService, VmfSceneLoadResult, VmfSidecarApplyResult,
    VmfSkyboxPatchRequest, VmfSkyboxPatchServiceResult, format_sidecar_reconciliation_status,
)

from .editor_session import ActiveCompileState, ArtifactState, EditorMode, EditorSession
from .project_controller import ProjectController, new_project_state
from .scene_controller import SceneController
from .tools import EditorTool

if TYPE_CHECKING:
    from source.vmf_scene import VmfPreviewPackage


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


class WorkspaceCoordinator:
    """Qt-widget-free coordinator over :class:`EditorSession` and the two ``source`` services."""

    def __init__(
        self,
        project_controller: ProjectController | None = None,
        *,
        session: EditorSession | None = None,
        export_service: ExportAndCompileService | None = None,
        vmf_io_service: VmfSceneIoService | None = None,
        game_dir: str | Path | None = None,
        project_dir: str | Path | None = None,
        compile_profile: CompileProfile | str | None = None,
        launch_options: GameLaunchOptions | None = None,
        host_platform: str | None = None,
        configured_launcher: tuple[str, ...] | None = None,
        wine_executable: str | Path | None = None,
    ) -> None:
        self._vmf_io = vmf_io_service if vmf_io_service is not None else VmfSceneIoService()
        self._export_svc = (
            export_service
            if export_service is not None
            else ExportAndCompileService(vmf_io_service=self._vmf_io)
        )
        resolved_game_dir: Path | None = None
        if game_dir is not None and self._export_svc.is_empires_game_dir(game_dir):
            resolved_game_dir = Path(game_dir)

        resolved_profile = (
            DEFAULT_COMPILE_PROFILE
            if compile_profile is None or compile_profile == ""
            else (
                compile_profile
                if isinstance(compile_profile, CompileProfile)
                else self._export_svc.parse_compile_profile(str(compile_profile))
            )
        )
        if session is not None:
            self._session = session
            if game_dir is not None:
                self._session.set_game_dir(resolved_game_dir)
        else:
            ctrl = (
                project_controller
                if project_controller is not None
                else ProjectController(new_project_state())
            )
            scene_ctrl = SceneController(ctrl, vmf_io_service=self._vmf_io)
            self._session = EditorSession(
                ctrl,
                scene_ctrl,
                game_dir=resolved_game_dir,
                project_dir=Path(project_dir) if project_dir is not None else None,
                compile_profile=resolved_profile,
                launch_options=launch_options,
                host_platform=host_platform,
                configured_launcher=configured_launcher,
                wine_executable=wine_executable,
            )

    def dispose(self) -> None:
        self._session.dispose()

    # ------------------------------------------------------------------ Core Properties

    @property
    def session(self) -> EditorSession:
        return self._session

    @property
    def project_controller(self) -> ProjectController:
        return self._session.project_controller

    @property
    def scene_controller(self) -> SceneController:
        return self._session.scene_controller

    @property
    def export_service(self) -> ExportAndCompileService:
        return self._export_svc

    @property
    def vmf_io_service(self) -> VmfSceneIoService:
        return self._vmf_io

    @property
    def mode(self) -> EditorMode:
        return self._session.mode

    @property
    def capabilities(self) -> SceneCapabilities:
        return self._session.capabilities

    def active_backend(self) -> SceneBackend | None:
        return self._session.active_backend()

    @property
    def artifacts(self) -> ArtifactState:
        return self._session.artifacts

    @property
    def is_dirty(self) -> bool:
        return self._session.is_dirty

    @property
    def can_undo(self) -> bool:
        return self._session.can_undo

    @property
    def can_redo(self) -> bool:
        return self._session.can_redo

    # ------------------------------------------------------------------ Environment & Options

    def validate_game_dir(self, path: str | Path | None) -> bool:
        return self._export_svc.is_empires_game_dir(path)

    def detect_game_dir(self) -> Path | None:
        return self._export_svc.find_empires_game_dir()

    def set_game_dir(self, path: str | Path | None, *, fallback_to_autodetect: bool = False) -> Path | None:
        resolved: Path | None = None
        if path is not None and self._export_svc.is_empires_game_dir(path):
            resolved = Path(path)
        elif fallback_to_autodetect:
            resolved = self._export_svc.find_empires_game_dir()
        self._session.set_game_dir(resolved)
        return resolved

    def find_vbsp_executable(self, game_dir: str | Path | None = None) -> Path | None:
        return self._export_svc.find_vbsp_executable(Path(game_dir) if game_dir is not None else self._session.game_dir)

    def sanitize_map_name(self, raw_name: str) -> str:
        return self._export_svc.sanitize_map_name(raw_name)

    def set_compile_profile(self, profile: CompileProfile | str) -> CompileProfileSpec:
        parsed = profile if isinstance(profile, CompileProfile) else self._export_svc.parse_compile_profile(str(profile))
        self._session.set_compile_profile(parsed)
        return self._export_svc.get_compile_profile_spec(parsed)

    def set_launch_options(self, options: GameLaunchOptions) -> GameLaunchOptions:
        self._session.set_launch_options(options)
        return self._session.launch_options

    @staticmethod
    def serialize_launch_options(options: GameLaunchOptions) -> str:
        return json.dumps(options.to_dict(), sort_keys=True)

    @staticmethod
    def deserialize_launch_options(raw_json: str) -> GameLaunchOptions:
        if not raw_json:
            return GameLaunchOptions()
        try:
            payload = json.loads(raw_json)
            if isinstance(payload, dict):
                return GameLaunchOptions.from_dict(payload)
        except (ValueError, TypeError):
            pass
        return GameLaunchOptions()

    def suggested_project_filename(self) -> str:
        if self.project_controller.project_path is not None:
            return self.project_controller.project_path.name
        raw_name = (self.project_controller.state.map_name or "untitled").strip()
        return f"{Path(raw_name).name.removesuffix('.json') or 'untitled'}.json"

    def starter_export_default_path(self, *, auto_detect_game_dir: bool = False) -> Path:
        suggested, detected = self._export_svc.default_starter_export_path(
            self.project_controller.state, game_dir=self._session.game_dir,
            previous_starter_vmf_path=self._session.artifacts.starter_vmf_path,
            auto_detect_game_dir=auto_detect_game_dir,
        )
        if detected is not None and self._session.game_dir is None:
            self._session.set_game_dir(detected)
        return suggested

    def vmf_scene_export_default_path(self) -> Path | None:
        src = self._session.vmf_source_path
        if src is None:
            return None
        return self._vmf_io.default_export_path(src)

    def vmf_sidecar_default_path(self) -> Path | None:
        if self._session.vmf_sidecar_path is not None:
            return self._session.vmf_sidecar_path
        src = self._session.vmf_source_path
        if src is None:
            return None
        return self._vmf_io.default_sidecar_path(src)

    # ------------------------------------------------------------------ Lifecycle & Mode Switching

    def new_project(self, state: ProjectState | None = None) -> ProjectState:
        """Close any active VMF overlay, replace procedural project state, and clear all artifacts."""
        if self.scene_controller.is_external_scene_active:
            self.close_vmf_scene()
        target_state = state if state is not None else new_project_state()
        created = self.project_controller.new_project(target_state)
        self._session.invalidate_all_artifacts()
        self._session.mark_symmetry_synced()
        return created

    def open_project(self, path: str | Path) -> ProjectState:
        """Close any active VMF overlay, open a ``.json`` project, and reset session artifacts."""
        if self.scene_controller.is_external_scene_active:
            self.close_vmf_scene()
        target = Path(path)
        loaded = self.project_controller.open(target)
        self._session.remember_project_dir(target)
        self._session.invalidate_all_artifacts()
        self._session.mark_symmetry_synced()
        return loaded

    def list_qa_scenarios(self) -> tuple[tuple[str, str], ...]:
        return self._export_svc.list_qa_scenarios()

    def open_qa_scenario(self, identifier: str) -> QAScenarioDefinition:
        """Close any active VMF overlay and load a data-driven QA scenario into procedural mode."""
        definition = self._export_svc.load_qa_scenario(identifier)
        self.new_project(definition.project_state)
        return definition

    def open_vmf_scene(
        self,
        vmf_path: str | Path,
        *,
        fgd_path: str | Path | None = None,
        bsp_path: str | Path | None = None,
        use_disk_cache: bool = True,
        load_sidecar: bool = True,
        build_preview_package: bool = True,
        max_preview_texture_px: int = 512,
    ) -> VmfSceneLoadResult:
        """Open a non-destructive Source VMF scene and bind its preview package onto the session."""
        loaded = self.scene_controller.open_vmf_scene_with_preview(
            vmf_path, game_dir=self._session.game_dir, fgd_path=fgd_path, bsp_path=bsp_path,
            use_disk_cache=use_disk_cache, load_sidecar=load_sidecar,
            build_preview_package=build_preview_package, max_preview_texture_px=max_preview_texture_px,
        )
        self._session.bind_vmf_preview(loaded.backend, loaded.preview_package, loaded.preview_error)
        return loaded

    def close_vmf_scene(self) -> None:
        """Exit non-destructive VMF overlay mode and return cleanly to procedural project mode."""
        if self.scene_controller.is_external_scene_active:
            self.scene_controller.close_vmf_scene()

    def refresh_vmf_preview_prop_overlay(self) -> VmfPreviewPackage | None:
        """Rebuild the O(active_objects) prop overlay inside the active VMF preview package if stale."""
        be = self.scene_controller.vmf_backend
        pkg = self._session.vmf_preview_package
        if be is None or pkg is None:
            return None
        if self._session.is_vmf_preview_overlay_current:
            return pkg
        updated = self._vmf_io.refresh_preview_prop_overlay(be, pkg, game_dir=self._session.game_dir)
        self._session.bind_vmf_preview(be, updated, self._session.vmf_preview_error)
        return updated

    # ------------------------------------------------------------------ Unified Commands, History, Reset & Save

    def execute(self, command: Command) -> ProjectState:
        """Execute one command on the procedural project timeline (rejected while VMF overlay is active)."""
        if self._session.is_vmf_overlay_mode:
            raise RuntimeError("Procedural project commands are locked while a VMF overlay scene is active.")
        return self.project_controller.execute(command)

    def undo(self) -> bool:
        """Undo one step in whichever editing mode is currently active without cross-polluting the inactive mode."""
        if self._session.is_vmf_overlay_mode:
            return self.scene_controller.undo_overlay()
        if not self.project_controller.can_undo:
            return False
        self.project_controller.undo()
        return True

    def redo(self) -> bool:
        """Redo one step in whichever editing mode is currently active without cross-polluting the inactive mode."""
        if self._session.is_vmf_overlay_mode:
            return self.scene_controller.redo_overlay()
        if not self.project_controller.can_redo:
            return False
        self.project_controller.redo()
        return True

    def reset_active_document(self) -> OverlayReconciliation | ProjectState:
        """Reset the active mode cleanly (clears VMF overlay edits or resets procedural project)."""
        if self._session.is_vmf_overlay_mode:
            recon = self.scene_controller.reset_overlay()
            assert recon is not None
            return recon
        return self.new_project()

    def stage_pending_map_config(self, text: str) -> None:
        self._session.set_pending_map_config_text(text)

    def flush_pending_map_config(self) -> str | None:
        """Commit buffered map-config text to ``ProjectController``; returns error message if invalid."""
        pending = self._session.pending_map_config_text
        self._session.set_pending_map_config_text(None)
        if pending is None:
            return None
        normalized = pending.replace("\r\n", "\n").replace("\r", "\n")
        if normalized == self.project_controller.state.map_config_text:
            return None
        try:
            self.project_controller.set_map_config(normalized)
            return None
        except (CoreError, ValueError) as exc:
            return f"Map config invalid: {exc}"

    def save(self, path: str | Path | None = None) -> WorkspaceSaveResult:
        """Unified Save routing: writes ``*.mapire.json`` sidecar in VMF mode or ``*.json`` project in procedural mode."""
        if self._session.is_vmf_overlay_mode:
            saved = self.scene_controller.save_sidecar(path)
            return WorkspaceSaveResult(
                mode=EditorMode.VMF_OVERLAY,
                saved_path=saved,
                status_message=f"Saved VMF overlay sidecar to {saved}",
            )
        err = self.flush_pending_map_config()
        if err is not None:
            raise ValueError(err)
        saved_proj = self.project_controller.save(path)
        self._session.remember_project_dir(saved_proj)
        self._session.update_artifacts(self._session.artifacts.with_project_path(saved_proj))
        return WorkspaceSaveResult(
            mode=EditorMode.PROCEDURAL,
            saved_path=saved_proj,
            status_message=f"Saved {saved_proj}",
        )

    def save_vmf_sidecar(self, path: str | Path | None = None) -> WorkspaceSaveResult:
        if not self._session.is_vmf_overlay_mode:
            raise ValueError("No VMF scene is currently open")
        saved = self.scene_controller.save_sidecar(path)
        return WorkspaceSaveResult(
            mode=EditorMode.VMF_OVERLAY,
            saved_path=saved,
            status_message=f"Saved VMF overlay sidecar to {saved}",
        )

    def load_vmf_sidecar(self, sidecar_path: str | Path) -> VmfSidecarApplyResult:
        if not self._session.is_vmf_overlay_mode or self.scene_controller.vmf_backend is None:
            raise ValueError("No VMF scene is currently open")
        target = Path(sidecar_path)
        recon = self.scene_controller.load_sidecar(target)
        return VmfSidecarApplyResult(
            sidecar_path=target,
            overlay=self.scene_controller.vmf_backend.overlay,
            reconciliation=recon,
            status_message=format_sidecar_reconciliation_status(target, recon),
        )

    def add_vmf_overlay_route(
        self,
        points_xy: tuple[tuple[float, float], ...],
        *,
        add_decal: bool = True,
        paint_blend_alpha: bool = True,
    ) -> VmfOverlayRoute | None:
        if len(points_xy) < 2 or not self._session.is_vmf_overlay_mode:
            return None
        width_hu = self._vmf_io.resolve_overlay_route_width(self.project_controller.state)
        return self.scene_controller.add_vmf_overlay_route(
            points_xy,
            width_hu=width_hu,
            add_decal=add_decal,
            paint_blend_alpha=paint_blend_alpha,
        )

    # ------------------------------------------------------------------ Exports & Skybox Patching

    def _require_fresh_procedural_terrain(self):
        if self._session.is_vmf_overlay_mode:
            raise ValueError("Procedural exports are unavailable while a VMF overlay scene is active.")
        if self.project_controller.terrain_generation_pending:
            raise ValueError("Terrain settings changed — generate again before exporting.")
        terrain = self.project_controller.terrain_result
        if terrain is None:
            raise ValueError("No terrain generated.")
        self.project_controller.flush_pending_terrain_views()
        return terrain

    def export_terrain_vmf(
        self, output_path: str | Path, *, catalog: object | None = None, overwrite: bool = True
    ) -> TerrainVmfExportResult:
        terrain = self._require_fresh_procedural_terrain()
        res = self._export_svc.export_terrain_vmf(
            TerrainVmfExportRequest(
                state=self.project_controller.state, terrain=terrain, output_path=Path(output_path),
                game_dir=self._session.game_dir, catalog=catalog, overwrite=overwrite,
            )
        )
        self._session.bind_terrain_vmf_export(res.document, res.output_path, vis_status_text=res.vis_status_text)
        return res

    def export_starter_vmf(
        self, output_path: str | Path, *, catalog: object | None = None, overwrite: bool = True
    ) -> StarterVmfExportResult:
        terrain = self._require_fresh_procedural_terrain()
        self.flush_pending_map_config()
        res = self._export_svc.export_starter_vmf(
            StarterVmfExportRequest(
                state=self.project_controller.state, terrain=terrain, output_path=Path(output_path),
                game_dir=self._session.game_dir, compile_profile=self._session.compile_profile,
                catalog=catalog, appearance_rgb=self._session.cached_appearance_rgb_for(terrain), overwrite=overwrite,
            )
        )
        self._session.bind_starter_vmf_export(
            res.document, res.output_path, deployed_minimap_path=res.overview_txt_path,
            deployed_map_cfg_path=res.deployed_map_cfg_path, vis_status_text=res.vis_status_text,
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
        terrain = self._require_fresh_procedural_terrain()
        res = self._export_svc.export_minimap(
            MinimapExportRequest(
                state=self.project_controller.state, terrain=terrain, output_path=Path(output_path),
                game_dir=self._session.game_dir, appearance_rgb=self._session.cached_appearance_rgb_for(terrain),
                rendered_rgb_override=rendered_rgb_override, include_overlays=include_overlays, size_px=size_px,
            )
        )
        self._session.bind_minimap_export(res.output_path)
        return res

    def export_vmf_scene(self, output_path: str | Path | None = None) -> VmfSceneExportResult:
        if not self._session.is_vmf_overlay_mode:
            raise ValueError("No VMF scene is currently open")
        result = self.scene_controller.export_vmf_scene_result(output_path)
        self._session.bind_vmf_export_result(result)
        return result

    def patch_vmf_skybox(
        self,
        vmf_path: str | Path,
        *,
        skybox: SkyboxSettings | None = None,
        output_path: str | Path | None = None,
        deploy_skybox_files: bool = False,
    ) -> VmfSkyboxPatchServiceResult:
        effective_skybox = skybox if skybox is not None else self.project_controller.state.skybox
        if effective_skybox is None:
            raise ValueError("Project has no custom skybox settings configured.")
        return self._export_svc.patch_vmf_skybox(
            VmfSkyboxPatchRequest(
                vmf_path=Path(vmf_path),
                skybox=effective_skybox,
                output_path=Path(output_path) if output_path is not None else None,
                game_dir=self._session.game_dir,
                deploy_skybox_files=deploy_skybox_files,
            )
        )

    # ------------------------------------------------------------------ Compile Preparation, Execution & Recording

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
        """Prepare a terrain, starter, or VMF-overlay compile job and sync preflight resolution to session."""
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

        if self._session.is_vmf_overlay_mode:
            be = self.scene_controller.vmf_backend
            if be is None:
                return CompilePreparationResult(
                    False, error_code="vmf_scene_missing", error_message="No VMF scene is currently open."
                )
            prep = self._export_svc.prepare_vmf_scene_compile(
                VmfSceneCompilePrepRequest(
                    backend=be, compiler_executable=Path(compiler_executable), game_dir=resolved_game_dir,
                    compile_profile=self._session.compile_profile, staging_base_dir=staging_base,
                    host_platform=self._session.host_platform,
                    configured_launcher=self._session.configured_launcher,
                    wine_executable=self._session.wine_executable,
                )
            )
        else:
            self.flush_pending_map_config()
            self.project_controller.flush_pending_terrain_views()
            if self.project_controller.terrain_generation_pending:
                return CompilePreparationResult(
                    False,
                    error_code="terrain_stale",
                    error_message="Terrain settings changed — generate again before compiling.",
                )
            terrain = self.project_controller.terrain_result
            if terrain is None:
                return CompilePreparationResult(
                    False, error_code="terrain_missing", error_message="Generate terrain before compiling."
                )
            if starter:
                prep = self._export_svc.prepare_starter_compile(
                    StarterCompilePrepRequest(
                        state=self.project_controller.state, terrain=terrain,
                        compiler_executable=Path(compiler_executable), game_dir=resolved_game_dir,
                        compile_profile=self._session.compile_profile,
                        existing_vmf_path=self._session.artifacts.starter_vmf_path,
                        existing_document=self._session.starter_vmf_document,
                        catalog=catalog, appearance_rgb=self._session.cached_appearance_rgb_for(terrain),
                        staging_base_dir=staging_base, host_platform=self._session.host_platform,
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
                        state=self.project_controller.state, terrain=terrain,
                        source_vmf_path=src_vmf, source_document=src_doc,
                        compiler_executable=Path(compiler_executable), game_dir=resolved_game_dir,
                        host_platform=self._session.host_platform,
                        configured_launcher=self._session.configured_launcher,
                        wine_executable=self._session.wine_executable,
                    )
                )

        if prep.launch_resolution is not None:
            self._session.update_artifacts(replace(self._session.artifacts, launch_resolution=prep.launch_resolution))
        return prep

    def record_compile_started(self, job: PreparedCompileJob) -> ArtifactState:
        """Mark *job* as running in :class:`EditorSession` and record its staged input VMF paths."""
        prev = self._session.compile_state
        self._session.set_compile_state(
            ActiveCompileState(
                True, prev.run_id + 1, job.target_kind, job.artifact_compile_target,
                job.staged_in_temp, prev.last_error_details,
            )
        )
        if job.artifact_compile_target == "starter":
            return self._session.update_artifacts(
                replace(
                    self._session.artifacts, launch_resolution=job.launch_resolution,
                    starter_compile_input_vmf_path=job.compile_input_vmf_path,
                    starter_compile_result=None, compile_target="starter",
                    compile_profile_label=job.compile_profile_label,
                )
            )
        return self._session.update_artifacts(
            replace(
                self._session.artifacts, launch_resolution=job.launch_resolution,
                compile_input_vmf_path=job.compile_input_vmf_path,
                compile_result=None, compile_target="terrain", compile_profile_label=None,
            )
        )

    def record_compile_outcome(
        self,
        result: CompileResult,
        *,
        deployed_bundle: ClientDeployResult | None = None,
        deployed_map_cfg_path: Path | None = None,
        fallback_cubemaps_added: tuple[str, ...] = (),
    ) -> CompileOutcomeSummary:
        """Apply a completed :class:`CompileResult` to :class:`EditorSession` artifacts."""
        cstate = self._session.compile_state
        starter = cstate.artifact_target == "starter"
        cur_art = self._session.artifacts

        if getattr(result, "cancelled", False):
            updated = (
                replace(cur_art, starter_compile_result=result, compile_target="starter")
                if starter
                else replace(cur_art, compile_result=result, compile_target="terrain")
            )
            self._session.update_artifacts(updated)
            return CompileOutcomeSummary(False, True, starter, self._session.artifacts, "Compile cancelled.")

        if not result.success:
            updated = (
                replace(cur_art, starter_compile_result=result, compile_target="starter")
                if starter
                else replace(cur_art, compile_result=result, compile_target="terrain")
            )
            self._session.update_artifacts(updated)
            headline, details = format_compile_failure(result)
            self._session.set_compile_state(replace(cstate, last_error_details=details))
            return CompileOutcomeSummary(
                False, False, starter, self._session.artifacts, headline,
                error_headline=headline, error_details=details,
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
            status = (
                f"Compiled & installed {deployed_bundle.bsp_path.name} (+ minimap) "
                f"into {deployed_bundle.bsp_path.parent}"
            )
        else:
            status = f"Compiled BSP to {result.output_bsp_path}"

        return CompileOutcomeSummary(
            succeeded=True,
            cancelled=False,
            starter=starter,
            artifacts=self._session.artifacts,
            status_message=status,
            deploy_warning_message=warn_msg,
        )

    def record_compile_worker_failure(self, message: str) -> ArtifactState:
        starter = self._session.compile_state.artifact_target == "starter"
        updated = (
            replace(self._session.artifacts, starter_compile_result=None, compile_target="starter")
            if starter
            else replace(self._session.artifacts, compile_result=None, compile_target="terrain")
        )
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
        """Run *job* synchronously and record start/outcome/finish transitions onto :class:`EditorSession`."""
        self.record_compile_started(job)
        try:
            executed = self._export_svc.execute_compile_job(
                job, vbsp_service=vbsp_service, lighting_service=lighting_service,
                cancel_event=cancel_event, progress_callback=progress_callback,
            )
            summary = self.record_compile_outcome(
                executed.compile_result, deployed_bundle=executed.deployed_bundle,
                deployed_map_cfg_path=executed.deployed_map_cfg_path,
                fallback_cubemaps_added=executed.fallback_cubemaps_added,
            )
        finally:
            self.record_compile_finished()
        return executed, summary

    @staticmethod
    def format_compile_failure(result: CompileResult) -> tuple[str, str]:
        return format_compile_failure(result)

    # ------------------------------------------------------------------ Launch, Cubemaps & Action State

    def current_empires_launch_plan(self) -> GameLaunchPlan | None:
        return self._export_svc.resolve_empires_launch_plan(
            EmpiresLaunchPlanRequest(
                game_dir=self._session.game_dir, map_name=self.project_controller.state.map_name,
                deployed_bsp_path=self._session.artifacts.deployed_bsp_path,
                starter_vmf_path=self._session.artifacts.starter_vmf_path,
                project_path=self.project_controller.project_path,
                host_platform=self._session.host_platform, wine_executable=self._session.wine_executable,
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
                game_dir=self._session.game_dir, launch_plan=self.current_empires_launch_plan(),
                host_platform=self._session.host_platform, wine_executable=self._session.wine_executable,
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

    def cached_rush_timing(self) -> tuple[bool, RushTimingResult | None]:
        return self._session.cached_rush_timing()

    def rush_timing(self) -> RushTimingResult | None:
        return self._session.rush_timing()

    def vis_status_text(self) -> str:
        return self._session.vis_status_text(self._export_svc.summarize_vis_status)

    def scene_analysis(self) -> SceneAnalysisReport | None:
        return self._session.scene_analysis()

    def action_state(
        self,
        *,
        generation_running: bool = False,
        cubemap_running: bool = False,
        io_running: bool = False,
        product_name: str = "Mapire",
    ) -> WorkspaceActionState:
        """Compute declarative UI action availability and tooltips without touching Qt widgets."""
        caps = self._session.capabilities
        proc_ok = caps.supports_procedural_generation
        vmf_active = self._session.is_vmf_overlay_mode
        compile_running = self._session.compile_state.running
        terrain = self.project_controller.terrain_result
        terrain_stale = self.project_controller.terrain_generation_pending
        art = self._session.artifacts

        resolution_ok = art.launch_resolution is None or art.launch_resolution.available
        compile_terrain_ok = (
            proc_ok and not terrain_stale and terrain is not None and not io_running
            and self._session.terrain_vmf_document is not None
            and art.terrain_vmf_path is not None and art.terrain_vmf_path.is_file()
            and resolution_ok and not compile_running
        )
        compile_starter_ok = (
            proc_ok and not terrain_stale and terrain is not None
            and resolution_ok and not compile_running and not io_running
        )

        launch_plan = self.current_empires_launch_plan()
        launch_ok = (
            proc_ok and not compile_running and not generation_running
            and launch_plan is not None and launch_plan.available
        )
        stale_note = (
            " (Project has uncompiled changes — recompile to test latest edits.)"
            if (terrain_stale or self._session.is_procedural_dirty)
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
            proc_ok and not compile_running and not generation_running
            and not cubemap_running and cubemap_plan is not None and cubemap_plan.available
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
            mode=self._session.mode, procedural_active=proc_ok, vmf_overlay_active=vmf_active,
            can_save=(not io_running) and ((proc_ok and (self._session.is_procedural_dirty or self._session.project_path is not None)) or vmf_active),
            can_undo=self._session.can_undo and not io_running, can_redo=self._session.can_redo and not io_running,
            can_export_minimap=fresh_proc_export_ok, can_export_terrain_vmf=fresh_proc_export_ok,
            can_export_starter_vmf=fresh_proc_export_ok, can_export_vmf_scene=vmf_active and not io_running,
            compile_terrain_available=compile_terrain_ok, compile_starter_available=compile_starter_ok,
            compile_vmf_action_enabled=((proc_ok and not generation_running and compile_terrain_ok) or (vmf_active and not compile_running and not io_running)),
            cancel_compile_enabled=compile_running,
            launch_empires_available=launch_ok, launch_empires_tooltip=launch_tip, launch_plan=launch_plan,
            build_cubemaps_available=cubemap_ok, build_cubemaps_tooltip=cubemap_tip, cubemap_plan=cubemap_plan,
            window_title=self._session.window_title(product_name),
            allowed_tools=self._session.allowed_editor_tools(),
        )


__all__ = [
    "CompileOutcomeSummary",
    "WorkspaceActionState",
    "WorkspaceCoordinator",
    "WorkspaceSaveResult",
]
