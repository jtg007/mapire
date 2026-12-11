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
from typing import TYPE_CHECKING, Any, Callable, Sequence

import numpy as np

from core import Command, CoreError, ProjectState, RushTimingResult
from core.analysis import SceneAnalysisReport
from core.scene import (
    OverlayReconciliation, PlaceableCatalogEntry, SceneBackend, SceneCapabilities, VmfOverlayRoute,
)
from source.compiler import (
    CompileProfile, CompileProfileSpec, CompileResult, CubemapBuildPlan, CubemapBuildResult,
    DEFAULT_COMPILE_PROFILE, GameLaunchOptions, GameLaunchPlan, GameLaunchResult,
    LightingCompileService, VBSPCompileService,
)
from source.export_and_compile_service import (
    CompilePreparationResult, ExecutedCompileJobResult, ExportAndCompileService, MinimapExportRequest,
    MinimapExportResult, PreparedCompileJob, StarterVmfExportRequest, StarterVmfExportResult,
    TerrainVmfExportRequest, TerrainVmfExportResult, format_compile_failure,
)
from source.minimap_overview import ClientDeployResult
from source.qa_scenarios import QAScenarioDefinition
from source.vmf_scene_io_service import (
    VmfSceneExportResult, VmfSceneIoService, VmfSceneLoadResult,
    VmfSidecarApplyResult, VmfSkyboxPatchServiceResult,
)

from .editor_session import ArtifactState, EditorMode, EditorSession
from .project_controller import ProjectController, new_project_state
from .scene_controller import SceneController
from .vmf_editing_service import VmfEditingService
from .workspace_compile_service import (
    CompileOutcomeSummary,
    WorkspaceActionState,
    WorkspaceCompileService,
    WorkspaceSaveResult,
)
from .workspace_io_types import (
    UNIFIED_OPEN_FILE_FILTER,
    WorkspaceCloseVmfPlan,
    WorkspaceFileKind,
    WorkspaceOpenPlan,
    classify_workspace_file,
    select_first_supported_workspace_file,
)

if TYPE_CHECKING:
    from source.vmf_scene import VmfPreviewPackage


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
        self._vmf_editing = VmfEditingService(self._session, self._vmf_io, self._export_svc)
        self._compile = WorkspaceCompileService(
            self._session,
            self._export_svc,
            self._vmf_editing,
            flush_pending_map_config=self.flush_pending_map_config,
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
    def vmf_editing(self) -> VmfEditingService:
        return self._vmf_editing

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

    def vmf_placeable_catalog(self) -> tuple[PlaceableCatalogEntry, ...]:
        return self._vmf_editing.placeable_catalog()

    # ------------------------------------------------------------------ Lifecycle & Mode Switching

    def new_project(self, state: ProjectState | None = None) -> ProjectState:
        """Close any active VMF overlay, replace procedural project state, and clear all artifacts."""
        self._vmf_editing.close_scene()
        target_state = state if state is not None else new_project_state()
        created = self.project_controller.new_project(target_state)
        self._session.invalidate_all_artifacts()
        self._session.mark_symmetry_synced()
        return created

    def open_project(self, path: str | Path) -> ProjectState:
        """Close any active VMF overlay, open a ``.json`` project, and reset session artifacts."""
        self._vmf_editing.close_scene()
        target = Path(path)
        loaded = self.project_controller.open(target)
        self._session.remember_project_dir(target)
        self._session.invalidate_all_artifacts()
        self._session.mark_symmetry_synced()
        return loaded

    def select_dropped_file(
        self,
        paths: Sequence[str | Path],
        *,
        require_existing_file: bool = False,
    ) -> Path | None:
        """Select the first supported ``.json`` / ``.vmf`` / ``.bsp`` path from a drop payload."""
        return select_first_supported_workspace_file(paths, require_existing_file=require_existing_file)

    def plan_open_file(self, path: str | Path, *, check_exists: bool = True) -> WorkspaceOpenPlan:
        """Headless format detection, dirty-state check, and mode-switch routing for unified Open / Drop."""
        target = Path(path)
        kind = classify_workspace_file(target)
        if self._session.compile_state.running:
            return WorkspaceOpenPlan(
                path=target,
                kind=kind,
                supported=False,
                error_message="Cannot open a file while a map compile is running.",
            )
        if kind == "unsupported":
            return WorkspaceOpenPlan(
                path=target,
                kind=kind,
                supported=False,
                error_message=f"Unsupported file type '{target.suffix or target.name}'. Expected .json, .vmf, or .bsp.",
            )
        if check_exists and not target.is_file():
            return WorkspaceOpenPlan(
                path=target,
                kind=kind,
                supported=False,
                error_message=f"File does not exist: {target}",
            )
        if kind == "sidecar_json" and not self._session.is_vmf_overlay_mode:
            return WorkspaceOpenPlan(
                path=target,
                kind=kind,
                supported=False,
                error_message="Overlay sidecars (*.mapire.json) require an open VMF scene — open the base .vmf first.",
            )

        in_vmf = self._session.is_vmf_overlay_mode
        vmf_dirty = in_vmf and self._session.is_vmf_overlay_dirty
        proc_dirty = self.project_controller.dirty
        dirty_mode: str | None = None
        if kind == "project_json":
            if vmf_dirty:
                dirty_mode = EditorMode.VMF_OVERLAY.value
            elif proc_dirty:
                dirty_mode = EditorMode.PROCEDURAL.value
        elif kind in ("vmf_scene", "bsp_scene", "sidecar_json"):
            if vmf_dirty:
                dirty_mode = EditorMode.VMF_OVERLAY.value

        requires_switch = (kind == "project_json" and in_vmf) or (
            kind in ("vmf_scene", "bsp_scene") and not in_vmf
        )
        return WorkspaceOpenPlan(
            path=target,
            kind=kind,
            supported=True,
            requires_dirty_confirmation=dirty_mode is not None,
            dirty_mode_value=dirty_mode,
            requires_mode_switch=requires_switch,
        )

    def list_qa_scenarios(self) -> tuple[tuple[str, str], ...]:
        return self._export_svc.list_qa_scenarios()

    def open_qa_scenario(self, identifier: str) -> QAScenarioDefinition:
        """Close any active VMF overlay and load a data-driven QA scenario into procedural mode."""
        definition = self._export_svc.load_qa_scenario(identifier)
        self.new_project(definition.project_state)
        return definition

    def open_vmf_scene(self, vmf_path: str | Path, **kwargs: Any) -> VmfSceneLoadResult:
        return self._vmf_editing.open_scene(vmf_path, **kwargs)

    def plan_close_vmf_scene(self) -> WorkspaceCloseVmfPlan:
        """Headless compile-busy and dirty-state plan for closing the active VMF overlay scene."""
        if not self._session.is_vmf_overlay_mode:
            return WorkspaceCloseVmfPlan(allowed=False)
        if self._session.compile_state.running:
            return WorkspaceCloseVmfPlan(
                allowed=False,
                error_message="Cannot close the VMF scene while a map compile is running.",
            )
        vmf_dirty = bool(self._session.is_vmf_overlay_dirty)
        return WorkspaceCloseVmfPlan(
            allowed=True,
            requires_dirty_confirmation=vmf_dirty,
            dirty_mode_value=EditorMode.VMF_OVERLAY.value if vmf_dirty else None,
        )

    def close_vmf_scene(self) -> None:
        self._vmf_editing.close_scene()

    def refresh_vmf_preview_prop_overlay(self) -> VmfPreviewPackage | None:
        return self._vmf_editing.refresh_preview_prop_overlay()

    # ------------------------------------------------------------------ Unified Commands, History, Reset & Save

    def execute(self, command: Command) -> ProjectState:
        """Execute one command on the procedural project timeline (rejected while VMF overlay is active)."""
        if self._session.is_vmf_overlay_mode:
            raise RuntimeError("Procedural project commands are locked while a VMF overlay scene is active.")
        return self.project_controller.execute(command)

    def undo(self) -> bool:
        """Undo one step in whichever editing mode is currently active without cross-polluting the inactive mode."""
        if self._session.is_vmf_overlay_mode:
            return self._vmf_editing.undo()
        if not self.project_controller.can_undo:
            return False
        self.project_controller.undo()
        return True

    def redo(self) -> bool:
        """Redo one step in whichever editing mode is currently active without cross-polluting the inactive mode."""
        if self._session.is_vmf_overlay_mode:
            return self._vmf_editing.redo()
        if not self.project_controller.can_redo:
            return False
        self.project_controller.redo()
        return True

    def reset_active_document(self) -> OverlayReconciliation | ProjectState:
        """Reset the active mode cleanly (clears VMF overlay edits or resets procedural project)."""
        if self._session.is_vmf_overlay_mode:
            recon = self._vmf_editing.reset_overlay()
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
            return self.save_vmf_sidecar(path)
        err = self.flush_pending_map_config()
        if err is not None:
            raise ValueError(err)
        saved_proj = self.project_controller.save(path)
        self._session.remember_project_dir(saved_proj)
        self._session.update_artifacts(self._session.artifacts.with_project_path(saved_proj))
        return WorkspaceSaveResult(EditorMode.PROCEDURAL, saved_proj, f"Saved {saved_proj}")

    def save_vmf_sidecar(self, path: str | Path | None = None) -> WorkspaceSaveResult:
        saved = self._vmf_editing.save_sidecar(path)
        return WorkspaceSaveResult(EditorMode.VMF_OVERLAY, saved.saved_path, saved.status_message)

    def load_vmf_sidecar(self, sidecar_path: str | Path) -> VmfSidecarApplyResult:
        return self._vmf_editing.load_sidecar(sidecar_path)

    def add_vmf_overlay_route(
        self, points_xy: tuple[tuple[float, float], ...], **kwargs: Any
    ) -> VmfOverlayRoute | None:
        return self._vmf_editing.add_overlay_route(points_xy, **kwargs)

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
        return self._vmf_editing.export_scene(output_path)

    def patch_vmf_skybox(self, vmf_path: str | Path, **kwargs: Any) -> VmfSkyboxPatchServiceResult:
        return self._vmf_editing.patch_skybox(vmf_path, **kwargs)

    # ------------------------------------------------------------------ Compile Preparation, Execution & Recording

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

    @staticmethod
    def format_compile_failure(result: CompileResult) -> tuple[str, str]:
        return format_compile_failure(result)

    # ------------------------------------------------------------------ Launch, Cubemaps & Action State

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
        return self._compile.action_state(
            generation_running=generation_running,
            cubemap_running=cubemap_running,
            io_running=io_running,
            product_name=product_name,
        )


__all__ = [
    "CompileOutcomeSummary",
    "UNIFIED_OPEN_FILE_FILTER",
    "WorkspaceActionState",
    "WorkspaceCloseVmfPlan",
    "WorkspaceCoordinator",
    "WorkspaceFileKind",
    "WorkspaceOpenPlan",
    "WorkspaceSaveResult",
]
