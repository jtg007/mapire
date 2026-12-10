"""Qt-free 3-phase asynchronous I/O snapshots and revision-checked session committers (Stage 7a).

Isolates background ``QThread`` workers from :class:`ui.editor_session.EditorSession`
and :class:`ui.workspace_coordinator.WorkspaceCoordinator`:

1. **Phase 1 (Main-Thread)**: Capture an immutable request snapshot + session/export
   revision token without retaining any reference to ``EditorSession``, controllers,
   or Qt widgets inside the snapshot DTO.
2. **Phase 2 (Worker Thread)**: Execute stateless ``source.*`` or ``core.*`` DTO
   services exclusively against the frozen snapshot.
3. **Phase 3 (Main-Thread)**: Validate that the active session mode and revision
   token still match the snapshot before atomically committing artifacts; discard
   stale results after ``new_project``, ``open_project``, ``close_vmf_scene``, or
   superseding edits.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from core import CoreError, ProjectState, RushTimingResult, TerrainResult, analyze_rush_timing
from source.compiler import VBSPLaunchResolution, get_compile_profile_spec
from source.export_and_compile_service import (
    ArtifactCompileTarget,
    CompilePreparationResult,
    CompileTargetKind,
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
    VmfSceneCompilePrepRequest,
)
from source.minimap_overview import ClientDeployResult
from source.vmf_scene_io_service import (
    VmfLeakLoadRequest,
    VmfSceneAuditRequest,
    VmfSceneExportRequest,
    VmfSceneExportResult,
    VmfSceneIoService,
    VmfSceneLoadRequest,
    VmfSceneLoadResult,
    VmfSkyboxReloadRequest,
)

if TYPE_CHECKING:
    from source.compiler import CompileResult

    from .workspace_coordinator import CompileOutcomeSummary, WorkspaceCoordinator


# ---------------------------------------------------------------------------
# Revision Keys (Shared with EditorSession)
# ---------------------------------------------------------------------------


class ObjectIdentity:
    """Retains *target* alive and compares strictly by object identity inside cache keys."""

    __slots__ = ("target",)

    def __init__(self, target: object) -> None:
        self.target = target

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ObjectIdentity) and other.target is self.target

    __hash__ = None


def terrain_export_key(
    doc_rev: int,
    gen_rev: int,
    state: ProjectState,
    terrain: TerrainResult | None,
) -> tuple[object, ...] | None:
    if terrain is None:
        return None
    return (
        doc_rev,
        gen_rev,
        id(terrain),
        state.export_disp_power,
        float(state.export_tile_width_hu),
        float(state.export_brush_depth_hu),
        float(state.export_z_offset_hu),
        bool(state.enable_terrain_vis_blockers),
        state.textures,
    )


def starter_export_key(
    doc_rev: int,
    gen_rev: int,
    state: ProjectState,
    terrain: TerrainResult | None,
    *,
    enable_vis_optimization: bool = True,
) -> tuple[object, ...] | None:
    t_key = terrain_export_key(doc_rev, gen_rev, state, terrain)
    if t_key is None:
        return None
    return (
        t_key,
        bool(enable_vis_optimization),
        state.border_style,
        state.skybox,
        bool(state.skybox_3d_enabled),
        float(state.skybox_3d_ridge_scale),
        int(state.skybox_3d_inner_power),
        state.bases,
        state.resources,
        state.build_plots,
        state.routes,
        state.junctions,
        state.manual_props,
        state.generated_prop_overrides,
        state.starter_building_overrides,
        state.prop_category_models,
        state.allowed_spawn_models,
        state.prop_zones,
        state.foliage_erase_strokes,
        state.structures,
        int(state.starting_tickets),
        int(state.starting_resources),
        state.map_name,
        bool(state.auto_cubemaps_enabled),
        state.map_config_text,
    )


def minimap_export_key(
    doc_rev: int,
    gen_rev: int,
    state: ProjectState,
    terrain: TerrainResult | None,
) -> tuple[object, ...] | None:
    t_key = terrain_export_key(doc_rev, gen_rev, state, terrain)
    if t_key is None:
        return None
    return (
        t_key,
        int(state.minimap_width_px),
        int(state.minimap_height_px),
        state.border_style,
        state.bases,
        state.resources,
        state.build_plots,
        state.routes,
        state.junctions,
        state.manual_props,
        state.generated_prop_overrides,
        state.starter_building_overrides,
        state.allowed_spawn_models,
        state.prop_zones,
        state.foliage_erase_strokes,
        state.structures,
    )


def appearance_base_key(
    state: ProjectState,
    terrain: TerrainResult | None,
    game_dir: Path | None,
) -> tuple[object, ...] | None:
    if terrain is None:
        return None
    gd = str(game_dir) if game_dir is not None else None
    return (id(terrain), gd, state.skybox, state.textures, state.border_style)


def rush_timing_key(
    doc_rev: int,
    state: ProjectState,
    terrain: TerrainResult | None,
) -> tuple[object, ...]:
    return (
        doc_rev,
        id(terrain) if terrain is not None else 0,
        float(state.map_width_hu),
        float(state.map_height_hu),
        state.bases,
        state.resources,
        state.junctions,
        state.routes,
        state.structures,
        state.allowed_spawn_models,
        state.prop_zones,
        state.terrain_settings.walkability_brush_strokes,
    )


# ---------------------------------------------------------------------------
# Phase-1 Immutable Worker Snapshots (Zero Session / Controller References)
# ---------------------------------------------------------------------------

ExportJobKind = Literal["minimap", "terrain_vmf", "starter_vmf"]


@dataclass(frozen=True)
class VmfSceneLoadSnapshot:
    """Immutable snapshot for loading and analyzing a VMF scene on a worker thread."""

    job_id: int
    request: VmfSceneLoadRequest
    service: VmfSceneIoService
    expected_revision_token: tuple[object, ...]
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def execute(self) -> VmfSceneLoadResult:
        return self.service.load_scene(self.request)


@dataclass(frozen=True)
class VmfSceneExportSnapshot:
    """Immutable snapshot for non-destructive VMF overlay merge export on a worker thread."""

    job_id: int
    request: VmfSceneExportRequest
    service: VmfSceneIoService
    expected_revision_token: tuple[object, ...]
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def execute(self) -> VmfSceneExportResult:
        return self.service.export_scene(self.request)


@dataclass(frozen=True)
class VmfSceneAuditSnapshot:
    """Immutable snapshot for running the VMF Pre-Compile Limit Auditor on a worker thread."""

    job_id: int
    request: VmfSceneAuditRequest
    service: VmfSceneIoService
    expected_backend_id: int
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def execute(self) -> Any:
        return self.service.audit_scene(self.request)


@dataclass(frozen=True)
class VmfLeakLoadSnapshot:
    """Immutable snapshot for parsing a VBSP ``.lin`` leak pointfile on a worker thread."""

    job_id: int
    request: VmfLeakLoadRequest
    service: VmfSceneIoService
    expected_backend_id: int
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def execute(self) -> Any:
        return self.service.load_leak_pointfile(self.request)


@dataclass(frozen=True)
class VmfSkyboxReloadSnapshot:
    """Immutable snapshot for decoding a live-switched VMF skybox cubemap on a worker thread."""

    job_id: int
    request: VmfSkyboxReloadRequest
    service: VmfSceneIoService
    expected_backend_id: int
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def execute(self) -> Any:
        return self.service.load_skybox_cubemap(self.request)


@dataclass(frozen=True)
class ExportJobSnapshot:
    """Immutable snapshot for minimap, terrain-VMF, or starter-VMF export on a worker thread."""

    job_id: int
    kind: ExportJobKind
    output_path: Path
    request: MinimapExportRequest | TerrainVmfExportRequest | StarterVmfExportRequest
    service: ExportAndCompileService
    expected_export_key: tuple[object, ...]
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def execute(self) -> MinimapExportResult | TerrainVmfExportResult | StarterVmfExportResult:
        if self.kind == "minimap":
            assert isinstance(self.request, MinimapExportRequest)
            return self.service.export_minimap(self.request)
        if self.kind == "terrain_vmf":
            assert isinstance(self.request, TerrainVmfExportRequest)
            return self.service.export_terrain_vmf(self.request)
        assert isinstance(self.request, StarterVmfExportRequest)
        return self.service.export_starter_vmf(self.request)


@dataclass(frozen=True)
class CompileJobStagingSnapshot:
    """Immutable snapshot for background VMF/asset/skybox/minimap staging prior to VBSP."""

    run_id: int
    target_kind: CompileTargetKind
    artifact_target: ArtifactCompileTarget
    source_label: str
    prep_request: TerrainCompilePrepRequest | StarterCompilePrepRequest | VmfSceneCompilePrepRequest
    service: ExportAndCompileService
    launch_resolution: VBSPLaunchResolution
    expected_mode_value: str
    expected_doc_revision: int
    expected_vmf_backend_id: int | None
    compile_profile_label: str | None = None
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def prepare(self) -> CompilePreparationResult:
        if isinstance(self.prep_request, TerrainCompilePrepRequest):
            return self.service.prepare_terrain_compile(self.prep_request)
        if isinstance(self.prep_request, StarterCompilePrepRequest):
            return self.service.prepare_starter_compile(self.prep_request)
        return self.service.prepare_vmf_scene_compile(self.prep_request)


@dataclass(frozen=True)
class CompileStagingPreflight:
    """Synchronous preflight result returning either a ready staging snapshot or an actionable error."""

    ok: bool
    snapshot: CompileJobStagingSnapshot | None = None
    error_code: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class RushTimingSnapshot:
    """Immutable snapshot for background 3-unit rush-timing analysis."""

    job_id: int
    key: tuple[object, ...]
    state: ProjectState
    terrain: TerrainResult | None
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def execute(self) -> RushTimingResult | None:
        try:
            return analyze_rush_timing(self.state, terrain=self.terrain)
        except (CoreError, ValueError):
            return None


# ---------------------------------------------------------------------------
# Phase-1 Capture & Phase-3 Revision-Checked Commit Gateway
# ---------------------------------------------------------------------------


class WorkspaceAsyncIoGateway:
    """Qt-free Phase-1 snapshot builder and Phase-3 revision-checked session committer."""

    @staticmethod
    def capture_vmf_load(
        workspace: WorkspaceCoordinator,
        vmf_path: str | Path,
        *,
        job_id: int,
        use_disk_cache: bool = True,
        cancel_event: Event | None = None,
    ) -> VmfSceneLoadSnapshot:
        session = workspace.session
        req = VmfSceneLoadRequest(
            vmf_path=Path(vmf_path),
            game_dir=session.game_dir,
            use_disk_cache=use_disk_cache,
            load_sidecar=True,
            build_preview_package=True,
            max_preview_texture_px=512,
        )
        return VmfSceneLoadSnapshot(
            job_id=int(job_id),
            request=req,
            service=workspace.vmf_io_service,
            expected_revision_token=session.active_revision_token,
            cancel_event=cancel_event if cancel_event is not None else Event(),
        )

    @staticmethod
    def commit_vmf_load(
        workspace: WorkspaceCoordinator,
        snapshot: VmfSceneLoadSnapshot,
        result: VmfSceneLoadResult,
    ) -> bool:
        if snapshot.cancel_event.is_set():
            return False
        if workspace.session.active_revision_token != snapshot.expected_revision_token:
            return False
        workspace.scene_controller.commit_loaded_vmf_scene(result)
        workspace.session.bind_vmf_preview(result.backend, result.preview_package, result.preview_error)
        return True

    @staticmethod
    def capture_vmf_export(
        workspace: WorkspaceCoordinator,
        output_path: str | Path | None,
        *,
        job_id: int,
        cancel_event: Event | None = None,
    ) -> VmfSceneExportSnapshot:
        session = workspace.session
        be = workspace.scene_controller.vmf_backend
        if not session.is_vmf_overlay_mode or be is None:
            raise ValueError("No VMF scene is currently open")
        req = VmfSceneExportRequest(
            source_vmf_path=Path(be.base_data.source_vmf_path),
            overlay=be.overlay,
            procedural_objects=be.evaluated_procedural_objects(),
            output_vmf_path=Path(output_path) if output_path is not None else None,
        )
        return VmfSceneExportSnapshot(
            job_id=int(job_id),
            request=req,
            service=workspace.vmf_io_service,
            expected_revision_token=session.active_revision_token,
            cancel_event=cancel_event if cancel_event is not None else Event(),
        )

    @staticmethod
    def commit_vmf_export(
        workspace: WorkspaceCoordinator,
        snapshot: VmfSceneExportSnapshot,
        result: VmfSceneExportResult,
    ) -> bool:
        if snapshot.cancel_event.is_set():
            return False
        session = workspace.session
        if not session.is_vmf_overlay_mode or session.active_revision_token != snapshot.expected_revision_token:
            return False
        workspace.scene_controller.record_export_report(result.report)
        session.bind_vmf_export_result(result)
        return True

    @staticmethod
    def capture_vmf_audit(
        workspace: WorkspaceCoordinator,
        *,
        job_id: int,
        cancel_event: Event | None = None,
    ) -> VmfSceneAuditSnapshot:
        session = workspace.session
        be = workspace.scene_controller.vmf_backend
        if not session.is_vmf_overlay_mode or be is None:
            raise ValueError("No VMF scene is currently open")
        req = VmfSceneAuditRequest(backend=be, game_dir=session.game_dir)
        return VmfSceneAuditSnapshot(
            job_id=int(job_id),
            request=req,
            service=workspace.vmf_io_service,
            expected_backend_id=id(be),
            cancel_event=cancel_event if cancel_event is not None else Event(),
        )

    @staticmethod
    def capture_vmf_leak_load(
        workspace: WorkspaceCoordinator,
        lin_path: str | Path,
        *,
        job_id: int,
        vbsp_log: str = "",
        cancel_event: Event | None = None,
    ) -> VmfLeakLoadSnapshot:
        session = workspace.session
        be = workspace.scene_controller.vmf_backend
        if not session.is_vmf_overlay_mode or be is None:
            raise ValueError("No VMF scene is currently open")
        req = VmfLeakLoadRequest(lin_path=Path(lin_path), backend=be, vbsp_log=vbsp_log)
        return VmfLeakLoadSnapshot(
            job_id=int(job_id),
            request=req,
            service=workspace.vmf_io_service,
            expected_backend_id=id(be),
            cancel_event=cancel_event if cancel_event is not None else Event(),
        )

    @staticmethod
    def capture_vmf_skybox_reload(
        workspace: WorkspaceCoordinator,
        skyname: str,
        *,
        job_id: int,
        cancel_event: Event | None = None,
    ) -> VmfSkyboxReloadSnapshot:
        session = workspace.session
        be = workspace.scene_controller.vmf_backend
        if not session.is_vmf_overlay_mode or be is None:
            raise ValueError("No VMF scene is currently open")
        req = VmfSkyboxReloadRequest(backend=be, skyname=skyname, game_dir=session.game_dir)
        return VmfSkyboxReloadSnapshot(
            job_id=int(job_id),
            request=req,
            service=workspace.vmf_io_service,
            expected_backend_id=id(be),
            cancel_event=cancel_event if cancel_event is not None else Event(),
        )

    @staticmethod
    def capture_minimap_export(
        workspace: WorkspaceCoordinator,
        output_path: str | Path,
        *,
        job_id: int,
        include_overlays: bool = True,
        rendered_rgb_override: np.ndarray | None = None,
        size_px: int | None = None,
        cancel_event: Event | None = None,
    ) -> ExportJobSnapshot:
        session = workspace.session
        target = Path(output_path)
        if session.is_vmf_overlay_mode:
            be = workspace.scene_controller.vmf_backend
            if be is None or rendered_rgb_override is None:
                raise ValueError("No rendered VMF/BSP minimap image available for export.")
            req = MinimapExportRequest(
                state=workspace.project_controller.state, terrain=None, output_path=target,
                game_dir=session.game_dir, rendered_rgb_override=rendered_rgb_override,
                include_overlays=include_overlays, size_px=size_px,
            )
            return ExportJobSnapshot(
                job_id=int(job_id), kind="minimap", output_path=target, request=req,
                service=workspace.export_service, expected_export_key=("vmf_minimap", id(be)),
                cancel_event=cancel_event if cancel_event is not None else Event(),
            )
        terrain = workspace._require_fresh_procedural_terrain()
        key = session.current_minimap_export_key()
        if key is None:
            raise ValueError("No fresh procedural terrain available for minimap export.")
        req = MinimapExportRequest(
            state=workspace.project_controller.state,
            terrain=terrain,
            output_path=target,
            game_dir=session.game_dir,
            appearance_rgb=session.cached_appearance_rgb_for(terrain),
            rendered_rgb_override=rendered_rgb_override,
            include_overlays=include_overlays,
            size_px=size_px,
        )
        return ExportJobSnapshot(
            job_id=int(job_id),
            kind="minimap",
            output_path=target,
            request=req,
            service=workspace.export_service,
            expected_export_key=key,
            cancel_event=cancel_event if cancel_event is not None else Event(),
        )

    @staticmethod
    def capture_terrain_vmf_export(
        workspace: WorkspaceCoordinator,
        output_path: str | Path,
        *,
        job_id: int,
        catalog: object | None = None,
        overwrite: bool = True,
        cancel_event: Event | None = None,
    ) -> ExportJobSnapshot:
        terrain = workspace._require_fresh_procedural_terrain()
        session = workspace.session
        key = session.current_terrain_export_key()
        if key is None:
            raise ValueError("No fresh procedural terrain available for terrain VMF export.")
        target = Path(output_path)
        req = TerrainVmfExportRequest(
            state=workspace.project_controller.state,
            terrain=terrain,
            output_path=target,
            game_dir=session.game_dir,
            catalog=catalog,
            overwrite=overwrite,
        )
        return ExportJobSnapshot(
            job_id=int(job_id),
            kind="terrain_vmf",
            output_path=target,
            request=req,
            service=workspace.export_service,
            expected_export_key=key,
            cancel_event=cancel_event if cancel_event is not None else Event(),
        )

    @staticmethod
    def capture_starter_vmf_export(
        workspace: WorkspaceCoordinator,
        output_path: str | Path,
        *,
        job_id: int,
        catalog: object | None = None,
        overwrite: bool = True,
        cancel_event: Event | None = None,
    ) -> ExportJobSnapshot:
        terrain = workspace._require_fresh_procedural_terrain()
        workspace.flush_pending_map_config()
        session = workspace.session
        key = session.current_starter_export_key()
        if key is None:
            raise ValueError("No fresh procedural terrain available for starter VMF export.")
        target = Path(output_path)
        req = StarterVmfExportRequest(
            state=workspace.project_controller.state,
            terrain=terrain,
            output_path=target,
            game_dir=session.game_dir,
            compile_profile=session.compile_profile,
            catalog=catalog,
            appearance_rgb=session.cached_appearance_rgb_for(terrain),
            overwrite=overwrite,
        )
        return ExportJobSnapshot(
            job_id=int(job_id),
            kind="starter_vmf",
            output_path=target,
            request=req,
            service=workspace.export_service,
            expected_export_key=key,
            cancel_event=cancel_event if cancel_event is not None else Event(),
        )

    @staticmethod
    def commit_export(
        workspace: WorkspaceCoordinator,
        snapshot: ExportJobSnapshot,
        result: MinimapExportResult | TerrainVmfExportResult | StarterVmfExportResult,
    ) -> bool:
        if snapshot.cancel_event.is_set():
            return False
        session = workspace.session
        if snapshot.kind == "minimap" and snapshot.expected_export_key[:1] == ("vmf_minimap",):
            be = workspace.scene_controller.vmf_backend
            return session.is_vmf_overlay_mode and be is not None and ("vmf_minimap", id(be)) == snapshot.expected_export_key
        if not session.is_procedural_mode:
            return False
        if snapshot.kind == "minimap":
            assert isinstance(result, MinimapExportResult)
            if session.current_minimap_export_key() != snapshot.expected_export_key:
                return False
            session.bind_minimap_export(result.output_path)
            return True
        if snapshot.kind == "terrain_vmf":
            assert isinstance(result, TerrainVmfExportResult)
            if session.current_terrain_export_key() != snapshot.expected_export_key:
                return False
            session.bind_terrain_vmf_export(result.document, result.output_path, vis_status_text=result.vis_status_text)
            return True
        assert isinstance(result, StarterVmfExportResult)
        if session.current_starter_export_key() != snapshot.expected_export_key:
            return False
        session.bind_starter_vmf_export(
            result.document,
            result.output_path,
            deployed_minimap_path=result.overview_txt_path,
            deployed_map_cfg_path=result.deployed_map_cfg_path,
            vis_status_text=result.vis_status_text,
            cubemap_status_text=result.cubemap_status_text,
        )
        return True

    @staticmethod
    def preflight_and_capture_compile(
        workspace: WorkspaceCoordinator,
        *,
        starter: bool = False,
        compiler_executable: str | Path,
        game_dir: str | Path | None = None,
        catalog: object | None = None,
        staging_base_dir: str | Path | None = None,
        vmf_minimap_rgb: np.ndarray | None = None,
        cancel_event: Event | None = None,
    ) -> CompileStagingPreflight:
        """Validate fast preconditions + compiler toolchain on main thread and snapshot immutable staging inputs."""

        from .editor_session import ActiveCompileState

        session = workspace.session
        if session.compile_state.running:
            return CompileStagingPreflight(False, error_code="compile_already_running", error_message="A map compile is already running.")
        resolved_game_dir = Path(game_dir) if game_dir is not None else session.game_dir
        if resolved_game_dir is None:
            return CompileStagingPreflight(False, error_code="game_path_missing", error_message="selected game directory does not exist")
        compiler_path = Path(compiler_executable)
        staging_base = Path(staging_base_dir) if staging_base_dir is not None else None

        if session.is_vmf_overlay_mode:
            be = workspace.scene_controller.vmf_backend
            if be is None:
                return CompileStagingPreflight(False, error_code="vmf_scene_missing", error_message="No VMF scene is currently open.")
        else:
            workspace.flush_pending_map_config()
            workspace.project_controller.flush_pending_terrain_views()
            if workspace.project_controller.terrain_generation_pending:
                return CompileStagingPreflight(
                    False,
                    error_code="terrain_stale",
                    error_message="Terrain settings changed — generate again before compiling.",
                )
            if workspace.project_controller.terrain_result is None:
                return CompileStagingPreflight(
                    False,
                    error_code="terrain_missing",
                    error_message="Generate terrain before compiling.",
                )
            if not starter:
                src_vmf = session.artifacts.terrain_vmf_path
                src_doc = session.terrain_vmf_document
                if src_vmf is None or not src_vmf.is_file() or src_doc is None:
                    return CompileStagingPreflight(
                        False,
                        error_code="terrain_vmf_missing",
                        error_message="Export a terrain VMF before compiling.",
                    )

        resolution, err_code, err_msg = workspace.export_service.validate_compile_toolchain(
            compiler_path,
            resolved_game_dir,
            host_platform=session.host_platform,
            configured_launcher=session.configured_launcher,
            wine_executable=session.wine_executable,
        )
        session.update_artifacts(replace(session.artifacts, launch_resolution=resolution))
        if err_code is not None:
            return CompileStagingPreflight(False, error_code=err_code, error_message=err_msg)

        profile_spec = workspace.export_service.get_compile_profile_spec(session.compile_profile)
        prep_req: TerrainCompilePrepRequest | StarterCompilePrepRequest | VmfSceneCompilePrepRequest
        target_kind: CompileTargetKind
        artifact_target: ArtifactCompileTarget
        profile_label: str | None = None

        if session.is_vmf_overlay_mode:
            be = workspace.scene_controller.vmf_backend
            assert be is not None
            target_kind = "vmf_scene"
            artifact_target = "starter"
            profile_label = profile_spec.short_label
            source_label = f"{be.base_data.scene_name}.vmf"
            vmf_be_id: int | None = id(be)
            prep_req = VmfSceneCompilePrepRequest(
                backend=None,
                compiler_executable=compiler_path,
                game_dir=resolved_game_dir,
                compile_profile=session.compile_profile,
                staging_base_dir=staging_base,
                host_platform=session.host_platform,
                configured_launcher=session.configured_launcher,
                wine_executable=session.wine_executable,
                scene_name=be.base_data.scene_name,
                source_vmf_path=Path(be.base_data.source_vmf_path),
                overlay=be.overlay,
                procedural_objects=be.evaluated_procedural_objects(),
                minimap_snapshot=workspace.export_service.capture_vmf_minimap_snapshot(be, rendered_rgb=vmf_minimap_rgb),
            )
        elif starter:
            terrain = workspace.project_controller.terrain_result
            assert terrain is not None
            target_kind = "starter"
            artifact_target = "starter"
            profile_label = profile_spec.short_label
            source_label = session.artifacts.starter_vmf_path.name if session.artifacts.starter_vmf_path else (
                workspace.project_controller.state.map_name or "starter"
            )
            vmf_be_id = None
            prep_req = StarterCompilePrepRequest(
                state=workspace.project_controller.state,
                terrain=terrain,
                compiler_executable=compiler_path,
                game_dir=resolved_game_dir,
                compile_profile=session.compile_profile,
                existing_vmf_path=session.artifacts.starter_vmf_path,
                existing_document=session.starter_vmf_document,
                catalog=catalog,
                appearance_rgb=session.cached_appearance_rgb_for(terrain),
                staging_base_dir=staging_base,
                host_platform=session.host_platform,
                configured_launcher=session.configured_launcher,
                wine_executable=session.wine_executable,
            )
        else:
            terrain = workspace.project_controller.terrain_result
            src_vmf = session.artifacts.terrain_vmf_path
            src_doc = session.terrain_vmf_document
            assert terrain is not None and src_vmf is not None and src_doc is not None
            target_kind = "terrain"
            artifact_target = "terrain"
            source_label = src_vmf.name
            vmf_be_id = None
            prep_req = TerrainCompilePrepRequest(
                state=workspace.project_controller.state,
                terrain=terrain,
                source_vmf_path=src_vmf,
                source_document=src_doc,
                compiler_executable=compiler_path,
                game_dir=resolved_game_dir,
                host_platform=session.host_platform,
                configured_launcher=session.configured_launcher,
                wine_executable=session.wine_executable,
            )

        prev = session.compile_state
        run_id = prev.run_id + 1
        session.set_compile_state(
            ActiveCompileState(
                running=True,
                run_id=run_id,
                target_kind=target_kind,
                artifact_target=artifact_target,
                staged_in_temp=(target_kind == "vmf_scene"),
                last_error_details=prev.last_error_details,
            )
        )
        if artifact_target == "starter":
            session.update_artifacts(
                replace(
                    session.artifacts,
                    launch_resolution=resolution,
                    starter_compile_result=None,
                    compile_target="starter",
                    compile_profile_label=profile_label,
                )
            )
        else:
            session.update_artifacts(
                replace(
                    session.artifacts,
                    launch_resolution=resolution,
                    compile_result=None,
                    compile_target="terrain",
                    compile_profile_label=None,
                )
            )

        ev = cancel_event if cancel_event is not None else Event()
        snapshot = CompileJobStagingSnapshot(
            run_id=run_id,
            target_kind=target_kind,
            artifact_target=artifact_target,
            source_label=source_label,
            prep_request=prep_req,
            service=workspace.export_service,
            launch_resolution=resolution,
            expected_mode_value=session.mode.value,
            expected_doc_revision=workspace.project_controller.document_revision,
            expected_vmf_backend_id=vmf_be_id,
            compile_profile_label=profile_label,
            cancel_event=ev,
        )
        return CompileStagingPreflight(True, snapshot=snapshot)

    @staticmethod
    def is_compile_snapshot_valid(
        workspace: WorkspaceCoordinator,
        snapshot: CompileJobStagingSnapshot,
    ) -> bool:
        session = workspace.session
        if session.compile_state.run_id != snapshot.run_id:
            return False
        if session.mode.value != snapshot.expected_mode_value:
            return False
        if workspace.project_controller.document_revision != snapshot.expected_doc_revision:
            return False
        cur_be = workspace.scene_controller.vmf_backend
        cur_be_id = id(cur_be) if cur_be is not None else None
        return cur_be_id == snapshot.expected_vmf_backend_id

    @classmethod
    def commit_prepared_compile_job(
        cls,
        workspace: WorkspaceCoordinator,
        snapshot: CompileJobStagingSnapshot,
        job: PreparedCompileJob,
    ) -> bool:
        if snapshot.cancel_event.is_set() or not cls.is_compile_snapshot_valid(workspace, snapshot):
            snapshot.cancel_event.set()
            return False
        session = workspace.session
        session.set_compile_state(
            replace(session.compile_state, staged_in_temp=job.staged_in_temp)
        )
        if job.artifact_compile_target == "starter":
            session.update_artifacts(
                replace(
                    session.artifacts,
                    launch_resolution=job.launch_resolution,
                    starter_compile_input_vmf_path=job.compile_input_vmf_path,
                    starter_compile_result=None,
                    compile_target="starter",
                    compile_profile_label=job.compile_profile_label,
                )
            )
        else:
            session.update_artifacts(
                replace(
                    session.artifacts,
                    launch_resolution=job.launch_resolution,
                    compile_input_vmf_path=job.compile_input_vmf_path,
                    compile_result=None,
                    compile_target="terrain",
                    compile_profile_label=None,
                )
            )
        return True

    @classmethod
    def commit_compile_outcome(
        cls,
        workspace: WorkspaceCoordinator,
        snapshot: CompileJobStagingSnapshot,
        result: CompileResult,
        *,
        deployed_bundle: ClientDeployResult | None = None,
        deployed_map_cfg_path: Path | None = None,
        fallback_cubemaps_added: tuple[str, ...] = (),
    ) -> CompileOutcomeSummary | None:
        if not cls.is_compile_snapshot_valid(workspace, snapshot):
            return None
        return workspace.record_compile_outcome(
            result,
            deployed_bundle=deployed_bundle,
            deployed_map_cfg_path=deployed_map_cfg_path,
            fallback_cubemaps_added=fallback_cubemaps_added,
        )

    @staticmethod
    def capture_rush_timing(
        workspace: WorkspaceCoordinator,
        *,
        job_id: int,
        cancel_event: Event | None = None,
    ) -> RushTimingSnapshot | None:
        session = workspace.session
        if session.is_vmf_overlay_mode:
            return None
        hit, _cached = session.cached_rush_timing()
        if hit:
            return None
        ctrl = workspace.project_controller
        state = ctrl.state
        terrain = state.terrain_result
        key = session.current_rush_timing_key()
        return RushTimingSnapshot(
            job_id=int(job_id),
            key=key,
            state=state,
            terrain=terrain,
            cancel_event=cancel_event if cancel_event is not None else Event(),
        )

    @staticmethod
    def commit_rush_timing(
        workspace: WorkspaceCoordinator,
        snapshot: RushTimingSnapshot,
        report: RushTimingResult | None,
    ) -> bool:
        if snapshot.cancel_event.is_set():
            return False
        session = workspace.session
        if session.is_vmf_overlay_mode or session.current_rush_timing_key() != snapshot.key:
            return False
        session.bind_rush_timing(snapshot.key, snapshot.state, snapshot.terrain, report)
        return True


__all__ = [
    "CompileJobStagingSnapshot",
    "CompileStagingPreflight",
    "ExportJobKind",
    "ExportJobSnapshot",
    "ObjectIdentity",
    "RushTimingSnapshot",
    "VmfLeakLoadSnapshot",
    "VmfSceneAuditSnapshot",
    "VmfSceneExportSnapshot",
    "VmfSceneLoadSnapshot",
    "VmfSkyboxReloadSnapshot",
    "WorkspaceAsyncIoGateway",
    "appearance_base_key",
    "minimap_export_key",
    "rush_timing_key",
    "starter_export_key",
    "terrain_export_key",
]
