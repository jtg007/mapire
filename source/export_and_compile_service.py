"""Qt-free application service for VMF/minimap exports, asset staging, compile preparation, and game launch.

Encapsulates all ``source.*`` export, staging, skybox, minimap/overview, QA scenario,
compiler preflight, compile execution, cubemap planning, and Empires launch operations
behind immutable request/result DTOs.  Contains zero ``PySide6``, ``Qt``, ``ui/``, or
``tools/`` dependencies so identical service calls run synchronously in Stage 6c and
on background ``QThread`` workers in Stage 7a.
"""

from __future__ import annotations

from dataclasses import replace
import platform
from pathlib import Path
import tempfile
from threading import Event
from typing import Any, Callable, Sequence

import numpy as np

from core import CoreError, ProjectState, TerrainResult

from .compile_job_runner import (
    ArtifactCompileTarget,
    CompilePreparationResult,
    CompileTargetKind,
    CubemapPlanRequest,
    EmpiresLaunchPlanRequest,
    ExecutedCompileJobResult,
    PreparedCompileJob,
    StarterCompilePrepRequest,
    TerrainCompilePrepRequest,
    VmfSceneCompilePrepRequest,
    execute_prepared_compile_job,
    format_compile_failure,
)
from .compiler import (
    CompileDiagnostic,
    CompileProfile,
    CompileProfileSpec,
    CubemapBuildPlan,
    DEFAULT_COMPILE_PROFILE,
    DiagnosticSeverity,
    GameLaunchPlan,
    GameLaunchResult,
    LightingCompileRequest,
    LightingCompileService,
    PakRequest,
    VBSPCompileRequest,
    VBSPCompileService,
    VBSPLaunchMode,
    VBSPLaunchResolution,
    cleanup_compile_artifacts,
    get_compile_profile_spec,
    launch_map_in_empires,
    parse_compile_profile,
    plan_cubemap_build,
    resolve_empires_launch_plan,
    resolve_vbsp_launcher,
)
from .empires_starter import build_empires_starter_document
from .export_compile_types import (
    InstalledVmfAssetsResult,
    MinimapExportRequest,
    MinimapExportResult,
    StarterVmfExportRequest,
    StarterVmfExportResult,
    TerrainVmfExportRequest,
    TerrainVmfExportResult,
)
from .errors import SourceExportError
from .export import summarize_terrain_vis_blockers, write_vmf_file
from .game_paths import (
    find_empires_game_dir,
    find_lighting_executables,
    find_vbsp_executable,
    is_empires_game_dir,
)
from .map_config import sanitize_map_name
from .minimap_overview import overview_root_for_vmf, write_overview_assets
from .alpine_env_pack import resolve_alpine_compile_context
from .mprefab_bundle import (
    collect_referenced_mprefab_bundle_paths,
    collect_vmf_mprefab_bundle_paths,
    resolve_isolated_mprefab_compile_context,
)
from .mprefab_scale_bake import (
    MprefabScaleBakeError,
    ResolvedScaledMprefabBatch,
    resolve_scaled_mprefab_variants_for_procedural,
    resolve_scaled_mprefab_variants_for_vmf,
)
from .stock_prop_scale_bake import (
    ResolvedScaledStockPropBatch,
    StockPropScaleBakeError,
    filter_stock_prop_pak_files_for_vmf,
    resolve_scaled_stock_props_for_procedural,
    resolve_scaled_stock_props_for_vmf,
)
from .procedural_export_ops import (
    default_starter_export_path as _default_starter_export_path,
    export_minimap as _export_minimap,
    export_starter_vmf as _export_starter_vmf,
    export_terrain_vmf as _export_terrain_vmf,
    install_exported_vmf_assets as _install_exported_vmf_assets,
    resolve_material_catalog as _resolve_material_catalog,
)
from .qa_scenarios import QAScenarioDefinition, list_qa_scenarios, load_qa_scenario
from .skybox_assets import (
    SKYBOX_GAME_SUBDIR,
    SkyboxAssetError,
    copy_skybox_files,
    ensure_skybox_files,
    gui_starter_profile,
)
from .smoke import add_smoke_enclosure
from .terrain_materials import install_custom_terrain_materials
from .vmf.document import VMFDocument
from .vmf_scene_io_service import (
    VmfSceneExportRequest,
    VmfSceneIoService,
    VmfSkyboxPatchRequest,
    VmfSkyboxPatchServiceResult,
)


class ExportAndCompileService:
    """Stateless, Qt-free service facade for Source exports, staging, compile preparation, and launch."""

    def __init__(self, *, vmf_io_service: VmfSceneIoService | None = None) -> None:
        self._vmf_io = vmf_io_service if vmf_io_service is not None else VmfSceneIoService()

    @property
    def vmf_io_service(self) -> VmfSceneIoService:
        return self._vmf_io

    # ------------------------------------------------------------------ Game paths, profiles & QA scenarios

    def is_empires_game_dir(self, path: str | Path | None) -> bool:
        return is_empires_game_dir(path)

    def find_empires_game_dir(self) -> Path | None:
        return find_empires_game_dir()

    def find_vbsp_executable(self, game_dir: str | Path | None = None) -> Path | None:
        return find_vbsp_executable(game_dir)

    def find_lighting_executables(
        self, vbsp_path: str | Path, game_dir: str | Path | None = None
    ) -> tuple[Path | None, Path | None]:
        return find_lighting_executables(vbsp_path, game_dir)

    def sanitize_map_name(self, raw_name: str) -> str:
        return sanitize_map_name(raw_name)

    def parse_compile_profile(self, value: str) -> CompileProfile:
        return parse_compile_profile(value)

    def get_compile_profile_spec(self, profile: CompileProfile) -> CompileProfileSpec:
        return get_compile_profile_spec(profile)

    def list_qa_scenarios(self) -> tuple[tuple[str, str], ...]:
        return list_qa_scenarios()

    def load_qa_scenario(self, identifier: str) -> QAScenarioDefinition:
        return load_qa_scenario(identifier)

    def summarize_vis_status(self, state: ProjectState, terrain: TerrainResult | None) -> str:
        if terrain is None:
            return "VIS blockers: generate terrain to inspect coverage."
        try:
            return summarize_terrain_vis_blockers(state, terrain.heightfield).status_text
        except (CoreError, SourceExportError, ValueError):
            return "VIS blockers: status unavailable for current terrain."

    def default_starter_export_path(
        self,
        state: ProjectState,
        *,
        game_dir: Path | None = None,
        previous_starter_vmf_path: Path | None = None,
        auto_detect_game_dir: bool = False,
    ) -> tuple[Path, Path | None]:
        return _default_starter_export_path(
            state,
            game_dir=game_dir,
            previous_starter_vmf_path=previous_starter_vmf_path,
            auto_detect_game_dir=auto_detect_game_dir,
        )

    # ------------------------------------------------------------------ Asset Staging & Exports

    @staticmethod
    def _resolve_catalog(catalog: object | None, game_dir: Path | None) -> object | None:
        return _resolve_material_catalog(catalog, game_dir)

    def install_exported_vmf_assets(
        self,
        vmf_path: str | Path,
        document: VMFDocument,
        *,
        game_dir: str | Path | None = None,
        include_detail_vbsp: bool = False,
    ) -> InstalledVmfAssetsResult:
        return _install_exported_vmf_assets(
            vmf_path, document, game_dir=game_dir, include_detail_vbsp=include_detail_vbsp
        )

    def export_terrain_vmf(self, request: TerrainVmfExportRequest) -> TerrainVmfExportResult:
        return _export_terrain_vmf(request, write_vmf_file_fn=write_vmf_file)

    def export_starter_vmf(self, request: StarterVmfExportRequest) -> StarterVmfExportResult:
        return _export_starter_vmf(request, write_vmf_file_fn=write_vmf_file)

    def export_minimap(self, request: MinimapExportRequest) -> MinimapExportResult:
        return _export_minimap(request)

    def patch_vmf_skybox(self, request: VmfSkyboxPatchRequest) -> VmfSkyboxPatchServiceResult:
        return self._vmf_io.patch_vmf_skybox(request)

    # ------------------------------------------------------------------ Compile Preflight & Job Preparation

    @staticmethod
    def _unavailable_resolution(compiler_path: Path, code: str, message: str) -> VBSPLaunchResolution:
        return VBSPLaunchResolution(
            launcher=(),
            mode=VBSPLaunchMode.UNAVAILABLE,
            compiler_path=compiler_path,
            display_text=f"Unavailable — {message}",
            diagnostic_code=code,
            diagnostic_message=message,
        )

    def validate_compile_toolchain(
        self,
        compiler_executable: str | Path,
        game_dir: str | Path,
        *,
        host_platform: str | None = None,
        configured_launcher: tuple[str, ...] | None = None,
        wine_executable: str | Path | None = None,
    ) -> tuple[VBSPLaunchResolution, str | None, str | None]:
        compiler_path = Path(compiler_executable)
        game_path = Path(game_dir)
        effective_platform = host_platform or platform.system()
        if not compiler_path.is_file():
            resolution = resolve_vbsp_launcher(
                compiler_path,
                host_platform=effective_platform,
                configured_launcher=configured_launcher,
                wine_executable=wine_executable,
            )
            msg = resolution.diagnostic_message or "Selected VBSP executable is unavailable."
            return resolution, resolution.diagnostic_code or "compiler_missing", msg
        if not game_path.is_dir():
            msg = "selected game directory does not exist"
            return self._unavailable_resolution(compiler_path, "game_path_missing", msg), "game_path_missing", msg
        if not (game_path / "gameinfo.txt").is_file():
            msg = "selected game directory must contain gameinfo.txt"
            return self._unavailable_resolution(compiler_path, "gameinfo_missing", msg), "gameinfo_missing", msg
        resolution = resolve_vbsp_launcher(
            compiler_path,
            host_platform=effective_platform,
            configured_launcher=configured_launcher,
            wine_executable=wine_executable,
        )
        if not resolution.available:
            msg = resolution.diagnostic_message or "Compiler launch is unavailable."
            return resolution, resolution.diagnostic_code or "launcher_unavailable", msg
        return resolution, None, None

    @staticmethod
    def _build_lighting_stage(
        profile: CompileProfile,
        *,
        bsp_path: Path,
        compiler_path: Path,
        game_path: Path,
        launcher: tuple[str, ...],
        working_directory: Path,
        extra_foliage_models: Sequence[str] = (),
    ) -> tuple[LightingCompileRequest | None, CompileDiagnostic | None]:
        vvis, vrad = find_lighting_executables(compiler_path, game_path)
        if vvis is not None and vrad is not None:
            return (
                LightingCompileRequest.from_profile(
                    profile,
                    bsp_path=bsp_path,
                    vvis_executable=vvis,
                    vrad_executable=vrad,
                    game_path=game_path,
                    launcher=launcher,
                    working_directory=working_directory,
                    extra_foliage_models=tuple(extra_foliage_models),
                ),
                None,
            )
        return (
            None,
            CompileDiagnostic(
                "lighting_tools_missing",
                "vvis.exe/vrad.exe not found beside VBSP or in the Empires bin folder; the BSP is not lit",
                DiagnosticSeverity.WARNING,
            ),
        )

    def prepare_terrain_compile(self, request: TerrainCompilePrepRequest) -> CompilePreparationResult:
        if not request.source_vmf_path.is_file():
            return CompilePreparationResult(
                False, error_code="terrain_vmf_missing", error_message="Export a terrain VMF before compiling."
            )
        resolution, err_code, err_msg = self.validate_compile_toolchain(
            request.compiler_executable,
            request.game_dir,
            host_platform=request.host_platform,
            configured_launcher=request.configured_launcher,
            wine_executable=request.wine_executable,
        )
        if err_code is not None:
            return CompilePreparationResult(
                False, launch_resolution=resolution, error_code=err_code, error_message=err_msg
            )
        wrapper_path = request.source_vmf_path.with_name(f"{request.source_vmf_path.stem}.compile-smoke.vmf")
        try:
            cleanup_compile_artifacts(wrapper_path, strict_bsp=True)
        except OSError as lock_error:
            return CompilePreparationResult(
                False,
                launch_resolution=resolution,
                error_code="bsp_locked",
                error_message=(
                    "Previous compiled BSP is locked by another process "
                    f"(close Empires if the map is loaded): {lock_error}"
                ),
            )
        try:
            wrapper = add_smoke_enclosure(request.source_document, request.terrain.heightfield)
            write_vmf_file(wrapper, wrapper_path, overwrite=True)
            vbsp_request = VBSPCompileRequest(
                input_vmf_path=wrapper_path,
                compiler_executable=request.compiler_executable,
                game_path=request.game_dir,
                launcher=resolution.launcher,
                working_directory=wrapper_path.parent,
                reject_leaks=False,
            )
        except (CoreError, OSError, ValueError) as exc:
            return CompilePreparationResult(
                False, launch_resolution=resolution, error_code="compile_setup_failed", error_message=str(exc)
            )
        job = PreparedCompileJob(
            target_kind="terrain",
            artifact_compile_target="terrain",
            source_vmf_path=request.source_vmf_path,
            compile_input_vmf_path=wrapper_path,
            clean_map_name=sanitize_map_name(request.source_vmf_path.stem),
            overview_root=wrapper_path.parent,
            staged_in_temp=False,
            compile_profile=DEFAULT_COMPILE_PROFILE,
            compile_profile_label=None,
            launch_resolution=resolution,
            vbsp_request=vbsp_request,
            lighting_request=None,
            lighting_warning=None,
            pak_request=None,
            deploy_config=None,
            status_message=f"Compiling {request.source_vmf_path.name} with {request.compiler_executable}…",
        )
        return CompilePreparationResult(True, job=job, launch_resolution=resolution)

    def prepare_starter_compile(self, request: StarterCompilePrepRequest) -> CompilePreparationResult:
        resolution, err_code, err_msg = self.validate_compile_toolchain(
            request.compiler_executable,
            request.game_dir,
            host_platform=request.host_platform,
            configured_launcher=request.configured_launcher,
            wine_executable=request.wine_executable,
        )
        if err_code is not None:
            return CompilePreparationResult(
                False, launch_resolution=resolution, error_code=err_code, error_message=err_msg
            )

        vmf_path = request.existing_vmf_path
        source_document = request.existing_document
        staged_starter_doc: VMFDocument | None = None
        temp_base = request.staging_base_dir or (Path(tempfile.gettempdir()) / "mapire_compile")
        profile_spec = get_compile_profile_spec(request.compile_profile)

        scaled_batch = ResolvedScaledMprefabBatch(model_path_overrides={}, extra_pak_files={}, results=())
        if any(abs(float(m.scale) - 1.0) >= 1e-6 for m in request.state.mprefab_instances):
            try:
                scaled_batch = resolve_scaled_mprefab_variants_for_procedural(
                    request.state.mprefab_definitions,
                    request.state.mprefab_instances,
                    game_dir=request.game_dir,
                    compiler_executable=request.compiler_executable,
                    configured_launcher=resolution.launcher,
                    wine_executable=request.wine_executable,
                    host_platform=request.host_platform,
                )
            except (CoreError, MprefabScaleBakeError, OSError, ValueError) as exc:
                return CompilePreparationResult(
                    False,
                    launch_resolution=resolution,
                    error_code="mprefab_scale_bake_failed",
                    error_message=f"Scaled .mprefab bake failed: {exc}",
                )

        starter_profile_for_props = replace(
            gui_starter_profile(request.state),
            enable_vis_optimization=bool(profile_spec.enable_vis_optimization),
        )
        stock_batch = ResolvedScaledStockPropBatch(
            model_path_overrides={}, extra_pak_files={}, foliage_model_paths=(), results=()
        )
        if any(abs(float(p.scale) - 1.0) >= 1e-6 for p in request.state.manual_props) or any(
            ov.replacement is not None and abs(float(ov.replacement.scale) - 1.0) >= 1e-6
            for ov in request.state.generated_prop_overrides
        ):
            try:
                stock_batch = resolve_scaled_stock_props_for_procedural(
                    request.state,
                    request.terrain.heightfield,
                    starter_profile_for_props,
                    game_dir=request.game_dir,
                    compiler_executable=request.compiler_executable,
                    configured_launcher=resolution.launcher,
                    wine_executable=request.wine_executable,
                    host_platform=request.host_platform,
                )
            except (CoreError, StockPropScaleBakeError, OSError, ValueError) as exc:
                return CompilePreparationResult(
                    False,
                    launch_resolution=resolution,
                    error_code="stock_prop_scale_bake_failed",
                    error_message=f"Scaled stock-prop bake failed: {exc}",
                )

        if (
            vmf_path is None
            or not vmf_path.is_file()
            or source_document is None
            or scaled_batch.model_path_overrides
            or stock_batch.model_path_overrides
        ):
            starter_res = build_empires_starter_document(
                request.state,
                request.terrain,
                starter_profile_for_props,
                catalog=self._resolve_catalog(request.catalog, request.game_dir),
                scaled_mprefab_models=scaled_batch.model_path_overrides or None,
                scaled_prop_models=stock_batch.model_path_overrides or None,
            )
            if not starter_res.success or starter_res.document is None:
                detail = "; ".join(f"{d.code}: {d.message}" for d in starter_res.diagnostics)
                return CompilePreparationResult(
                    False,
                    launch_resolution=resolution,
                    error_code="starter_build_failed",
                    error_message=detail or "Empires starter candidate could not be built.",
                )
            source_document = starter_res.document
            staged_starter_doc = source_document
            raw_name = (request.state.map_name or "untitled").strip()
            clean_name = sanitize_map_name(Path(raw_name).name.removesuffix(".vmf") or "untitled")
            staging_dir = temp_base / clean_name
            staging_dir.mkdir(parents=True, exist_ok=True)
            vmf_path = staging_dir / f"{clean_name}.vmf"
            try:
                write_vmf_file(source_document, vmf_path, overwrite=True)
                self.install_exported_vmf_assets(
                    vmf_path, source_document, game_dir=request.game_dir, include_detail_vbsp=True
                )
            except (CoreError, OSError, ValueError) as exc:
                return CompilePreparationResult(
                    False,
                    launch_resolution=resolution,
                    error_code="starter_stage_failed",
                    error_message=f"Starter VMF staging failed: {exc}",
                )

        if request.state.skybox is not None:
            try:
                copy_skybox_files(
                    ensure_skybox_files(request.state.skybox), request.game_dir / SKYBOX_GAME_SUBDIR
                )
            except (OSError, SkyboxAssetError) as exc:
                return CompilePreparationResult(
                    False,
                    launch_resolution=resolution,
                    error_code="skybox_deploy_failed",
                    error_message=f"Skybox files could not be deployed: {exc}",
                )

        clean_map_name = sanitize_map_name(vmf_path.stem)
        try:
            resolved_parent = vmf_path.parent.resolve()
            saving_in_game_maps = resolved_parent == (request.game_dir / "maps").resolve()
            custom_root = (request.game_dir / "custom").resolve()
            saving_in_game_custom = resolved_parent == custom_root or custom_root in resolved_parent.parents
        except OSError:
            saving_in_game_maps = False
            saving_in_game_custom = False

        wrapper_name = f"{vmf_path.stem.replace('.', '_')}_compile_starter.vmf"
        staged_in_temp = bool(saving_in_game_maps or saving_in_game_custom)
        if staged_in_temp:
            staging_dir = temp_base / clean_map_name
            staging_dir.mkdir(parents=True, exist_ok=True)
            wrapper_path = staging_dir / wrapper_name
            overview_root = (
                request.game_dir if saving_in_game_maps else overview_root_for_vmf(vmf_path, request.game_dir)
            )
        else:
            wrapper_path = vmf_path.with_name(wrapper_name)
            overview_root = overview_root_for_vmf(wrapper_path, request.game_dir)

        try:
            eff_appearance = None if is_empires_game_dir(request.game_dir) else request.appearance_rgb
            write_overview_assets(
                request.state,
                request.terrain.heightfield,
                clean_map_name,
                overview_root,
                terrain=request.terrain,
                appearance_rgb=eff_appearance,
                texture_game_dir=request.game_dir,
                profile=gui_starter_profile(request.state),
            )
        except (CoreError, OSError, ValueError) as exc:
            return CompilePreparationResult(
                False,
                launch_resolution=resolution,
                error_code="minimap_overview_failed",
                error_message=f"Minimap overview files could not be generated: {exc}",
            )

        try:
            cleanup_compile_artifacts(wrapper_path, strict_bsp=True)
        except OSError as lock_error:
            return CompilePreparationResult(
                False,
                launch_resolution=resolution,
                error_code="bsp_locked",
                error_message=(
                    "Previous compiled BSP is locked by another process "
                    f"(close Empires if the map is loaded): {lock_error}"
                ),
            )

        merged_extra_pak = {**scaled_batch.extra_pak_files, **stock_batch.extra_pak_files}
        base_roots = (overview_root,) if overview_root == wrapper_path.parent else (overview_root, wrapper_path.parent)
        compile_game_dir, pak_roots, mprefab_bundles = resolve_alpine_compile_context(
            request.state,
            request.game_dir,
            temp_base / clean_map_name,
            collect_referenced_mprefab_bundle_paths(request.state.mprefab_definitions, request.state.mprefab_instances),
            resolution.launcher,
            base_roots,
            extra_game_files=merged_extra_pak or None,
        )

        try:
            write_vmf_file(source_document, wrapper_path, overwrite=True)
            vbsp_request = VBSPCompileRequest(
                input_vmf_path=wrapper_path,
                compiler_executable=request.compiler_executable,
                game_path=compile_game_dir,
                launcher=resolution.launcher,
                working_directory=wrapper_path.parent,
                reject_leaks=True,
            )
        except (CoreError, OSError, ValueError) as exc:
            return CompilePreparationResult(
                False, launch_resolution=resolution, error_code="compile_setup_failed", error_message=str(exc)
            )

        lighting_request, lighting_warning = self._build_lighting_stage(
            request.compile_profile,
            bsp_path=vbsp_request.output_bsp_path,
            compiler_path=request.compiler_executable,
            game_path=compile_game_dir,
            launcher=resolution.launcher,
            working_directory=wrapper_path.parent,
            extra_foliage_models=stock_batch.foliage_model_paths,
        )
        pak_request = (
            PakRequest(
                vbsp_request.output_bsp_path,
                request.game_dir,
                search_roots=pak_roots,
                map_name=clean_map_name,
                mprefab_bundles=mprefab_bundles,
                extra_pak_entries=tuple(sorted(merged_extra_pak.items())),
            )
            if lighting_request is not None
            else None
        )
        cubemap_fog = gui_starter_profile(request.state).fog_color if request.state.auto_cubemaps_enabled else None
        status = (
            f"Compiling & lighting ({profile_spec.short_label}) {vmf_path.name} with {request.compiler_executable}…"
            if lighting_request is not None
            else f"Compiling {vmf_path.name} with {request.compiler_executable}…"
        )
        job = PreparedCompileJob(
            target_kind="starter",
            artifact_compile_target="starter",
            source_vmf_path=vmf_path,
            compile_input_vmf_path=wrapper_path,
            clean_map_name=clean_map_name,
            overview_root=overview_root,
            staged_in_temp=staged_in_temp,
            compile_profile=request.compile_profile,
            compile_profile_label=profile_spec.short_label,
            launch_resolution=resolution,
            vbsp_request=vbsp_request,
            lighting_request=lighting_request,
            lighting_warning=lighting_warning,
            pak_request=pak_request,
            deploy_config=(request.game_dir, clean_map_name, overview_root),
            map_config_text=request.state.map_config_text,
            cubemap_fallback_fog_color=cubemap_fog,
            staged_starter_document=staged_starter_doc,
            status_message=status,
        )
        return CompilePreparationResult(True, job=job, launch_resolution=resolution)

    def capture_vmf_minimap_snapshot(self, backend: Any, *, rendered_rgb: np.ndarray | None = None) -> Any:
        from .vmf_scene.compile_staging import capture_vmf_minimap_snapshot

        return capture_vmf_minimap_snapshot(backend, rendered_rgb=rendered_rgb)

    def prepare_vmf_scene_compile(self, request: VmfSceneCompilePrepRequest) -> CompilePreparationResult:
        resolution, err_code, err_msg = self.validate_compile_toolchain(
            request.compiler_executable,
            request.game_dir,
            host_platform=request.host_platform,
            configured_launcher=request.configured_launcher,
            wine_executable=request.wine_executable,
        )
        if err_code is not None:
            return CompilePreparationResult(
                False, launch_resolution=resolution, error_code=err_code, error_message=err_msg
            )
        temp_base = request.staging_base_dir or (Path(tempfile.gettempdir()) / "mapire_compile")
        assert request.scene_name is not None and request.source_vmf_path is not None and request.overlay is not None
        use_cordon = (
            request.compile_profile is CompileProfile.FAST_REGION_CORDON
            and request.overlay.cordon is not None
            and request.overlay.cordon.enabled
        )
        if request.compile_profile is CompileProfile.FAST_REGION_CORDON and not use_cordon:
            return CompilePreparationResult(
                False,
                launch_resolution=resolution,
                error_code="compile_setup_failed",
                error_message="Fast Region (Cordon) compile requires an enabled Cordon Box (enable it in the Build tab).",
            )
        suffix = "_cordon" if use_cordon else "_mapire"
        clean_map_name = sanitize_map_name(f"{request.scene_name}{suffix}")
        staging_dir = temp_base / clean_map_name
        staging_dir.mkdir(parents=True, exist_ok=True)
        staged_vmf_path = staging_dir / f"{clean_map_name}.vmf"
        from .vmf_scene.compile_staging import (
            discover_and_stage_vmf_custom_asset_dirs,
            extract_vmf_cubemap_fog_color,
            collect_referenced_alpine_mprefab_bundle_paths,
            stage_referenced_alpine_moon_assets,
            stage_vmf_compile_minimap,
        )
        try:
            vmf_mp_instances = request.overlay.mprefab_instances()
            vmf_scaled_batch = (
                resolve_scaled_mprefab_variants_for_vmf(
                    vmf_mp_instances,
                    game_dir=request.game_dir,
                    compiler_executable=request.compiler_executable,
                    configured_launcher=resolution.launcher,
                    wine_executable=request.wine_executable,
                    host_platform=request.host_platform,
                )
                if any(abs(float(m.scale) - 1.0) >= 1e-6 for m in vmf_mp_instances)
                else ResolvedScaledMprefabBatch(model_path_overrides={}, extra_pak_files={}, results=())
            )
            vmf_stock_batch = resolve_scaled_stock_props_for_vmf(
                request.source_vmf_path,
                request.overlay,
                apply_cordon=use_cordon,
                game_dir=request.game_dir,
                compiler_executable=request.compiler_executable,
                configured_launcher=resolution.launcher,
                wine_executable=request.wine_executable,
                host_platform=request.host_platform,
            )
            vmf_export = self._vmf_io.export_scene(
                VmfSceneExportRequest(
                    source_vmf_path=request.source_vmf_path,
                    overlay=request.overlay,
                    procedural_objects=request.procedural_objects or (),
                    output_vmf_path=staged_vmf_path,
                    apply_cordon=use_cordon,
                    scaled_mprefab_models=vmf_scaled_batch.model_path_overrides or None,
                    scaled_stock_props=vmf_stock_batch.model_path_overrides or None,
                )
            )
            stock_pak_files = (
                filter_stock_prop_pak_files_for_vmf(staged_vmf_path, vmf_stock_batch.extra_pak_files)
                if use_cordon
                else dict(vmf_stock_batch.extra_pak_files)
            )
            vmf_merged_extra_pak = {**vmf_scaled_batch.extra_pak_files, **stock_pak_files}
            install_custom_terrain_materials(staging_dir, source_game_dir=request.game_dir if is_empires_game_dir(request.game_dir) else None)
            stage_vmf_compile_minimap(staging_dir, clean_map_name, request.minimap_snapshot)
            cleanup_compile_artifacts(staged_vmf_path, strict_bsp=True)
            custom_asset_dirs = discover_and_stage_vmf_custom_asset_dirs(Path(request.source_vmf_path), request.game_dir, staging_dir)
            alpine_staged = stage_referenced_alpine_moon_assets(staged_vmf_path, staging_dir)
            vmf_search_dirs = (*custom_asset_dirs, staging_dir) if (alpine_staged and staging_dir not in custom_asset_dirs) else custom_asset_dirs
            vmf_bundle_paths = tuple(
                dict.fromkeys(
                    (
                        *collect_vmf_mprefab_bundle_paths(vmf_mp_instances),
                        *collect_referenced_alpine_mprefab_bundle_paths(staged_vmf_path),
                    )
                )
            )
            vmf_compile_game_dir, vmf_pak_roots, vmf_mp_bundles = resolve_isolated_mprefab_compile_context(
                request.game_dir,
                staging_dir,
                vmf_bundle_paths,
                resolution.launcher,
                (staging_dir,),
                extra_search_dirs=vmf_search_dirs,
                extra_game_files=vmf_merged_extra_pak or None,
            )
            vbsp_request = VBSPCompileRequest(
                input_vmf_path=staged_vmf_path, compiler_executable=request.compiler_executable,
                game_path=vmf_compile_game_dir, launcher=resolution.launcher,
                working_directory=staging_dir, reject_leaks=bool(use_cordon),
            )
        except (CoreError, MprefabScaleBakeError, StockPropScaleBakeError, OSError, ValueError, RuntimeError) as exc:
            return CompilePreparationResult(False, launch_resolution=resolution, error_code="compile_setup_failed", error_message=str(exc))
        profile_spec = get_compile_profile_spec(request.compile_profile)
        lighting_request, lighting_warning = self._build_lighting_stage(
            request.compile_profile,
            bsp_path=vbsp_request.output_bsp_path,
            compiler_path=request.compiler_executable,
            game_path=vmf_compile_game_dir,
            launcher=resolution.launcher,
            working_directory=staging_dir,
            extra_foliage_models=vmf_stock_batch.foliage_model_paths,
        )
        pak_search_roots = tuple(dict.fromkeys((*vmf_pak_roots, *custom_asset_dirs)))
        pak_request = (
            PakRequest(
                vbsp_request.output_bsp_path,
                request.game_dir,
                search_roots=pak_search_roots,
                map_name=clean_map_name,
                mprefab_bundles=vmf_mp_bundles,
                extra_pak_entries=tuple(sorted(vmf_merged_extra_pak.items())),
            )
            if lighting_request is not None
            else None
        )
        job = PreparedCompileJob(
            target_kind="vmf_scene",
            artifact_compile_target="starter",
            source_vmf_path=Path(request.source_vmf_path),
            compile_input_vmf_path=staged_vmf_path,
            clean_map_name=clean_map_name,
            overview_root=staging_dir,
            staged_in_temp=True,
            compile_profile=request.compile_profile,
            compile_profile_label=profile_spec.short_label,
            launch_resolution=resolution,
            vbsp_request=vbsp_request,
            lighting_request=lighting_request,
            lighting_warning=lighting_warning,
            pak_request=pak_request,
            deploy_config=(request.game_dir, clean_map_name, staging_dir),
            cubemap_fallback_fog_color=extract_vmf_cubemap_fog_color(staged_vmf_path),
            vmf_export_result=vmf_export,
            status_message=f"Compiling VMF overlay {staged_vmf_path.name} ({profile_spec.short_label})…",
        )
        return CompilePreparationResult(True, job=job, launch_resolution=resolution)

    def execute_compile_job(
        self,
        job: PreparedCompileJob,
        *,
        vbsp_service: VBSPCompileService | None = None,
        lighting_service: LightingCompileService | None = None,
        cancel_event: Event | None = None,
        progress_callback: Callable[[int, str], None] | None = None,
    ) -> ExecutedCompileJobResult:
        return execute_prepared_compile_job(
            job,
            vbsp_service=vbsp_service,
            lighting_service=lighting_service,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
        )

    # ------------------------------------------------------------------ Empires Launch & DX9 Cubemap Plans

    def resolve_empires_launch_plan(self, request: EmpiresLaunchPlanRequest) -> GameLaunchPlan | None:
        if not is_empires_game_dir(request.game_dir):
            return None
        game_dir = Path(request.game_dir)  # type: ignore[arg-type]
        deployed = request.deployed_bsp_path
        if deployed is None:
            raw_stem = (
                request.starter_vmf_path.stem
                if request.starter_vmf_path is not None
                else (request.project_path.stem if request.project_path is not None else request.map_name)
            )
            candidate_bsp = game_dir / "maps" / f"{sanitize_map_name(raw_stem)}.bsp"
            if not candidate_bsp.is_file():
                return None
            deployed = candidate_bsp
        return resolve_empires_launch_plan(
            game_dir,
            deployed.stem,
            deployed_bsp_path=deployed,
            host_platform=request.host_platform or platform.system(),
            wine_executable=request.wine_executable,
            options=request.options,
        )

    def launch_empires(
        self, plan: GameLaunchPlan, *, popen_fn: Callable[..., Any] | None = None
    ) -> GameLaunchResult:
        if popen_fn is not None:
            return launch_map_in_empires(plan, popen_fn=popen_fn)
        return launch_map_in_empires(plan)

    def plan_cubemap_build(self, request: CubemapPlanRequest) -> CubemapBuildPlan | None:
        if not is_empires_game_dir(request.game_dir) or request.launch_plan is None or request.launch_plan.bsp_path is None:
            return None
        return plan_cubemap_build(
            Path(request.game_dir),  # type: ignore[arg-type]
            request.launch_plan.map_name,
            deployed_bsp_path=request.launch_plan.bsp_path,
            host_platform=request.host_platform or platform.system(),
            wine_executable=request.wine_executable,
        )


__all__ = [
    "ArtifactCompileTarget",
    "CompilePreparationResult",
    "CompileTargetKind",
    "CubemapPlanRequest",
    "EmpiresLaunchPlanRequest",
    "ExecutedCompileJobResult",
    "ExportAndCompileService",
    "InstalledVmfAssetsResult",
    "MinimapExportRequest",
    "MinimapExportResult",
    "PreparedCompileJob",
    "StarterCompilePrepRequest",
    "StarterVmfExportRequest",
    "StarterVmfExportResult",
    "TerrainCompilePrepRequest",
    "TerrainVmfExportRequest",
    "TerrainVmfExportResult",
    "VmfSceneCompilePrepRequest",
    "format_compile_failure",
]
