"""Qt-free application service for non-destructive VMF scene I/O, previews, sidecars, and skybox patching.

Encapsulates all ``source.vmf_scene``, ``source.vmf_skybox_patch``, and related
``source.*`` operations behind immutable, thread-safe request/result DTOs so
both synchronous UI coordinators (Stage 6c) and background ``QThread`` workers
(Stage 7a) execute the exact same headless domain pipeline without coupling Qt
widgets to ``source.*``.
"""

from __future__ import annotations

from dataclasses import replace
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from core.analysis import analyze_scene
from core.project_state import ProjectState
from core.scene import (
    EntityMetadataCatalog,
    OverlayReconciliation,
    PlaceableCatalogEntry,
    SceneWarning,
    VmfAuditReport,
    VmfAutoCubemapPlan,
    VmfLeakPointfile,
    VmfMaterialInventory,
    VmfOverlayDocument,
    VmfOverlaySceneBackend,
    VmfSanitizerDryRunReport,
    default_entity_metadata_catalog,
    default_sidecar_path,
    load_overlay_sidecar,
    save_overlay_sidecar,
)

from .empires_starter import effective_track_options
from .minimap_overview import overview_root_for_vmf
from .skybox_assets import (
    SKYBOX_GAME_SUBDIR,
    atmosphere_from_settings,
    copy_skybox_files,
    ensure_skybox_files,
)
from .vmf_scene_io_types import (
    BspSceneImportRequest,
    VmfAutoCubemapPlanRequest,
    VmfInstanceInspectRequest,
    VmfLeakLoadRequest,
    VmfMaterialInventoryRequest,
    VmfPreviewBuildRequest,
    VmfPreviewBuildResult,
    VmfPreviewMaterialRefreshRequest,
    VmfSanitizerDryRunRequest,
    VmfSceneAuditRequest,
    VmfSceneExportRequest,
    VmfSceneExportResult,
    VmfSceneLoadRequest,
    VmfSceneLoadResult,
    VmfSidecarApplyResult,
    VmfSidecarLoadRequest,
    VmfSidecarLoadResult,
    VmfSidecarSaveRequest,
    VmfSidecarSaveResult,
    VmfSkyboxPatchRequest,
    VmfSkyboxPatchServiceResult,
    VmfSkyboxReloadRequest,
    format_sidecar_reconciliation_status,
    format_vmf_export_status,
)
from .vmf_skybox_patch import patch_vmf_skybox_file

if TYPE_CHECKING:
    from .preview_assets import SkyboxCubemap
    from .vmf_scene import (
        InstanceVmfInspection,
        VmfMinimapConfigExportRequest,
        VmfMinimapConfigExportResult,
        VmfPreviewPackage,
    )

_LOGGER = logging.getLogger(__name__)

_SRCTOOLS_INSTALL_HINT = (
    "VMF scene mode requires 'srctools'. "
    "Run './terrain.sh --repair-v2' or install requirements.txt into .venv."
)


def _import_vmf_scene_module():
    try:
        from . import vmf_scene
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".", 1)[0] == "srctools":
            raise RuntimeError(_SRCTOOLS_INSTALL_HINT) from exc
        raise
    return vmf_scene


class VmfSceneIoService:
    """Stateless, Qt-free service facade for non-destructive VMF scene operations."""

    def __init__(self) -> None:
        self._fgd_catalog_cache: dict[tuple[str, int], EntityMetadataCatalog] = {}

    def load_entity_metadata_catalog(
        self,
        *,
        fgd_path: str | Path | None = None,
        game_dir: str | Path | None = None,
    ) -> EntityMetadataCatalog:
        """Load & cache FGD entity metadata (runs in worker threads during VMF load, never UI main thread)."""

        try:
            vmf_scene = _import_vmf_scene_module()
            resolved = Path(fgd_path) if fgd_path is not None else vmf_scene.find_empires_fgd(game_dir)
            if resolved is None or not resolved.is_file():
                return default_entity_metadata_catalog()
            try:
                mtime_ns = int(resolved.stat().st_mtime_ns)
            except OSError:
                mtime_ns = 0
            cache_key = (str(resolved.resolve()), mtime_ns)
            cached = self._fgd_catalog_cache.get(cache_key)
            if cached is not None:
                return cached
            mapping = vmf_scene.EmpiresEntityMapping.from_fgd(resolved)
            catalog = mapping.to_metadata_catalog()
            self._fgd_catalog_cache[cache_key] = catalog
            return catalog
        except Exception as exc:
            _LOGGER.warning("Failed to load FGD entity metadata catalog: %s", exc)
            return default_entity_metadata_catalog()

    def build_preview_package(self, request: VmfPreviewBuildRequest) -> VmfPreviewBuildResult:
        """Build a VTF/VMT/StudioMDL preview package, capturing failures as explicit diagnostics."""

        vmf_scene = _import_vmf_scene_module()
        from .vmf_scene import vmf_preview_assets as preview_mod

        def _is_canonical_preview_builder(fn: object) -> bool:
            return (
                getattr(fn, "__module__", None) == "source.vmf_scene.vmf_preview_assets"
                and getattr(fn, "__qualname__", None) == "build_vmf_preview_package"
            )

        if not _is_canonical_preview_builder(preview_mod.build_vmf_preview_package):
            build_fn = preview_mod.build_vmf_preview_package
        elif not _is_canonical_preview_builder(vmf_scene.build_vmf_preview_package):
            build_fn = vmf_scene.build_vmf_preview_package
        else:
            build_fn = preview_mod.build_vmf_preview_package
        try:
            pkg = build_fn(
                request.backend,
                game_dir=request.game_dir,
                max_texture_px=request.max_texture_px,
            )
            return VmfPreviewBuildResult(preview_package=pkg, error_message=None)
        except Exception as exc:
            _LOGGER.warning(
                "Failed to build VMF preview asset package for '%s': %s",
                request.backend.scene_name,
                exc,
            )
            return VmfPreviewBuildResult(
                preview_package=None,
                error_message=f"{type(exc).__name__}: {exc}",
            )

    def refresh_preview_prop_overlay(
        self,
        backend: VmfOverlaySceneBackend,
        preview_package: VmfPreviewPackage,
        *,
        game_dir: str | Path | None = None,
    ) -> VmfPreviewPackage:
        """Rebuild only the O(active_objects) prop overlay inside an existing preview package."""

        vmf_scene = _import_vmf_scene_module()
        prop_groups, fallback_objects, resolved_count = vmf_scene.build_vmf_prop_overlay(
            backend,
            game_dir=Path(game_dir) if game_dir is not None else None,
            model_library=preview_package.model_library,
        )
        return replace(
            preview_package,
            prop_groups=prop_groups,
            fallback_objects=fallback_objects,
            resolved_prop_count=resolved_count,
        )

    def load_scene(self, request: VmfSceneLoadRequest) -> VmfSceneLoadResult:
        """Load a read-only VMF via ``srctools``, analyze it, and optionally build preview assets."""

        if request.vmf_path.suffix.lower() == ".bsp":
            return self.import_bsp_scene(
                BspSceneImportRequest(
                    bsp_path=request.vmf_path,
                    game_dir=request.game_dir,
                    fgd_path=request.fgd_path,
                    use_disk_cache=request.use_disk_cache,
                    load_sidecar=request.load_sidecar,
                    build_preview_package=request.build_preview_package,
                    max_preview_texture_px=request.max_preview_texture_px,
                )
            )
        vmf_scene = _import_vmf_scene_module()
        backend = vmf_scene.load_vmf_scene(
            request.vmf_path,
            game_dir=request.game_dir,
            fgd_path=request.fgd_path,
            bsp_path=request.bsp_path,
            use_disk_cache=request.use_disk_cache,
            load_sidecar=request.load_sidecar,
        )
        report = analyze_scene(backend)
        sidecar_path = default_sidecar_path(backend.base_data.source_vmf_path)

        preview_pkg = None
        preview_err: str | None = None
        if request.build_preview_package:
            preview_res = self.build_preview_package(
                VmfPreviewBuildRequest(
                    backend=backend,
                    game_dir=request.game_dir,
                    max_texture_px=request.max_preview_texture_px,
                )
            )
            preview_pkg = preview_res.preview_package
            preview_err = preview_res.error_message

        status = (
            f"Loaded VMF scene '{backend.scene_name}' "
            f"({backend.base_data.stats.triangles:,} tris, "
            f"{backend.base_data.stats.load_time_ms:.0f} ms)"
        )
        if preview_err is not None:
            status += f" — Warning: VMF preview assets unavailable ({preview_err})"

        entity_catalog = self.load_entity_metadata_catalog(
            fgd_path=request.fgd_path,
            game_dir=request.game_dir,
        )

        return VmfSceneLoadResult(
            backend=backend,
            analysis_report=report,
            sidecar_path=sidecar_path,
            preview_package=preview_pkg,
            preview_error=preview_err,
            status_message=status,
            entity_catalog=entity_catalog,
        )

    def create_blank_vmf_file(
        self,
        target_path: str | Path,
        *,
        skyname: str | None = None,
        structural_grid_hu: int | None = 16,
        overwrite: bool = False,
        write_initial_sidecar: bool = True,
    ):
        """Write a persistent minimal blank ``.vmf`` + initial sidecar via ``source.vmf_scene.blank_vmf``."""
        from .vmf_scene.blank_vmf import write_blank_vmf_file

        return write_blank_vmf_file(
            target_path,
            skyname=skyname,
            structural_grid_hu=structural_grid_hu,
            overwrite=overwrite,
            write_initial_sidecar=write_initial_sidecar,
        )

    def default_decompiled_vmf_path(
        self,
        bsp_path: str | Path,
        *,
        target_dir: str | Path | None = None,
    ) -> Path:
        """Return the canonical ``<map>_decompiled.vmf`` path for *bsp_path*."""

        vmf_scene = _import_vmf_scene_module()
        return vmf_scene.default_decompiled_vmf_path(bsp_path, target_dir=target_dir)

    def import_bsp_scene(self, request: BspSceneImportRequest) -> VmfSceneLoadResult:
        """Decompile a Source ``.bsp`` into a ``.vmf`` and open it as a standard non-destructive VMF scene."""

        vmf_scene = _import_vmf_scene_module()
        opts = vmf_scene.BspDecompileOptions(
            fix_cubemap_textures=request.fix_cubemap_textures,
            restore_tool_materials=request.restore_tool_materials,
            separate_func_detail=request.separate_func_detail,
            merge_touching_func_detail=request.merge_touching_func_detail,
            include_displacements=request.include_displacements,
            include_static_props=request.include_static_props,
            include_overlays=request.include_overlays,
            include_cubemaps=request.include_cubemaps,
            include_areaportals_and_occluders=request.include_areaportals_and_occluders,
            extract_pakfile_assets=request.extract_pakfile_assets,
        )
        decompiled = vmf_scene.decompile_bsp_to_vmf(
            request.bsp_path,
            output_vmf_path=request.output_vmf_path,
            options=opts,
        )
        loaded = self.load_scene(
            VmfSceneLoadRequest(
                vmf_path=decompiled.output_vmf_path,
                game_dir=request.game_dir,
                fgd_path=request.fgd_path,
                bsp_path=decompiled.source_bsp_path,
                use_disk_cache=request.use_disk_cache,
                load_sidecar=request.load_sidecar,
                build_preview_package=request.build_preview_package,
                max_preview_texture_px=request.max_preview_texture_px,
            )
        )
        if decompiled.warnings:
            extra_warnings = tuple(
                SceneWarning(code="BSP_DECOMPILE_NOTICE", message=msg, severity="info")
                for msg in decompiled.warnings
            )
            loaded.backend._base = replace(
                loaded.backend.base_data,
                warnings=(*loaded.backend.base_data.warnings, *extra_warnings),
            )
        st = decompiled.stats
        total_brushes = st.world_brushes + st.detail_brushes + st.entity_brushes
        status = (
            f"Imported BSP '{decompiled.source_bsp_path.name}' → '{decompiled.output_vmf_path.name}' "
            f"({total_brushes:,} brushes, {st.displacements:,} disps, {st.static_props:,} props · "
            f"{loaded.backend.base_data.stats.triangles:,} tris, {st.elapsed_ms:.0f} ms)"
        )
        if loaded.preview_error is not None:
            status += f" — Warning: VMF preview assets unavailable ({loaded.preview_error})"
        return replace(loaded, status_message=status)

    def default_sidecar_path(self, source_vmf_path: str | Path) -> Path:
        """Return the canonical ``<map>.mapire.json`` sidecar path for *source_vmf_path*."""

        return default_sidecar_path(source_vmf_path)

    def default_export_path(self, source_vmf_path: str | Path) -> Path:
        """Return the canonical non-destructive ``<map>_mapire.vmf`` export path."""

        vmf_scene = _import_vmf_scene_module()
        return vmf_scene.default_mapire_export_path(source_vmf_path)

    def save_sidecar(self, request: VmfSidecarSaveRequest) -> VmfSidecarSaveResult:
        """Atomically persist an overlay document to ``*.mapire.json``."""

        target = (
            request.target_path
            if request.target_path is not None
            else default_sidecar_path(request.source_vmf_path)
        )
        saved = save_overlay_sidecar(request.overlay, target)
        return VmfSidecarSaveResult(
            saved_path=saved,
            status_message=f"Saved VMF overlay sidecar to {saved}",
        )

    def load_sidecar(self, request: VmfSidecarLoadRequest) -> VmfSidecarLoadResult:
        """Load and validate an immutable :class:`VmfOverlayDocument` from disk."""

        overlay = load_overlay_sidecar(request.sidecar_path)
        return VmfSidecarLoadResult(
            sidecar_path=request.sidecar_path,
            overlay=overlay,
        )

    def apply_sidecar(
        self,
        backend: VmfOverlaySceneBackend,
        sidecar_path: str | Path,
        *,
        reset_history: bool = True,
    ) -> VmfSidecarApplyResult:
        """Load a sidecar file and reconcile it onto an active :class:`VmfOverlaySceneBackend`."""

        loaded = self.load_sidecar(VmfSidecarLoadRequest(Path(sidecar_path)))
        recon = backend.replace_overlay(loaded.overlay, reset_history=reset_history)
        return VmfSidecarApplyResult(
            sidecar_path=loaded.sidecar_path,
            overlay=loaded.overlay,
            reconciliation=recon,
            status_message=format_sidecar_reconciliation_status(loaded.sidecar_path, recon),
        )

    def export_scene(self, request: VmfSceneExportRequest) -> VmfSceneExportResult:
        """Deterministically merge overlay edits + procedural zones into a new VMF file."""

        vmf_scene = _import_vmf_scene_module()
        report = vmf_scene.export_vmf_with_overlay(
            request.source_vmf_path,
            request.overlay,
            procedural_objects=request.procedural_objects,
            output_vmf_path=request.output_vmf_path,
            apply_cordon=bool(request.apply_cordon),
            scaled_mprefab_models=request.scaled_mprefab_models,
            scaled_stock_props=request.scaled_stock_props,
        )
        return VmfSceneExportResult(
            output_path=report.output_path,
            report=report,
            status_message=format_vmf_export_status(report),
        )

    def export_backend(
        self,
        backend: VmfOverlaySceneBackend,
        output_vmf_path: str | Path | None = None,
    ) -> VmfSceneExportResult:
        """Export an active :class:`VmfOverlaySceneBackend` to *output_vmf_path* (or default ``*_mapire.vmf``)."""

        return self.export_scene(
            VmfSceneExportRequest(
                source_vmf_path=Path(backend.base_data.source_vmf_path),
                overlay=backend.overlay,
                procedural_objects=backend.evaluated_procedural_objects(),
                output_vmf_path=Path(output_vmf_path) if output_vmf_path is not None else None,
            )
        )

    def placeable_catalog(self) -> tuple[PlaceableCatalogEntry, ...]:
        """Return curated verified Empires props + gameplay entities as core DTOs."""

        try:
            vmf_scene = _import_vmf_scene_module()
            return tuple(vmf_scene.build_empires_placeable_catalog())
        except Exception as exc:
            _LOGGER.warning("Failed to build Empires VMF placeable catalog: %s", exc)
            return ()

    def resolve_overlay_route_width(
        self,
        state: ProjectState,
        *,
        minimum_width_hu: float = 64.0,
        fallback_width_hu: float = 384.0,
    ) -> float:
        """Resolve effective road/track width for VMF overlay route drawing from *state*."""

        track_w, _enabled = effective_track_options(state)
        return float(track_w) if float(track_w) >= float(minimum_width_hu) else float(fallback_width_hu)

    def patch_vmf_skybox(self, request: VmfSkyboxPatchRequest) -> VmfSkyboxPatchServiceResult:
        """Patch custom 2D skybox & synced atmosphere into an existing VMF and optionally deploy sky VTFs."""

        atmosphere = atmosphere_from_settings(request.skybox)
        patch_result = patch_vmf_skybox_file(
            request.vmf_path,
            request.skybox.skyname,
            atmosphere,
            output_path=request.output_path,
            apply_atmosphere=bool(request.skybox.match_atmosphere),
            include_env_sun=bool(request.skybox.env_sun_enabled),
        )
        deployed: tuple[Path, ...] = ()
        if request.deploy_skybox_files:
            target_vmf = patch_result.output_path or request.vmf_path
            overview_root = overview_root_for_vmf(target_vmf, request.game_dir)
            copied = copy_skybox_files(
                ensure_skybox_files(request.skybox),
                overview_root / SKYBOX_GAME_SUBDIR,
            )
            deployed = tuple(copied)
        return VmfSkyboxPatchServiceResult(
            patch_result=patch_result,
            deployed_skybox_files=deployed,
        )

    def audit_scene(self, request: VmfSceneAuditRequest) -> VmfAuditReport:
        """Run the VMF Pre-Compile Limit Auditor + Prop Optimizer planner off the Qt main thread."""

        vmf_scene = _import_vmf_scene_module()
        return vmf_scene.audit_vmf_scene(
            request.backend,
            game_dir=request.game_dir,
            bsp_path=request.bsp_path,
            use_disk_cache=request.use_disk_cache,
        )

    def load_leak_pointfile(self, request: VmfLeakLoadRequest) -> VmfLeakPointfile:
        """Parse a VBSP ``.lin`` leak pointfile and match its leaking entity off the Qt main thread."""

        vmf_scene = _import_vmf_scene_module()
        return vmf_scene.load_lin_pointfile(
            request.lin_path,
            backend=request.backend,
            vbsp_log=request.vbsp_log,
        )

    def discover_leak_pointfile(
        self,
        vmf_path: str | Path | None = None,
        *,
        compile_input_vmf_path: str | Path | None = None,
        explicit_path: str | Path | None = None,
    ) -> Path | None:
        """Find the newest non-empty ``.lin`` pointfile beside a VMF or staged compile input."""

        vmf_scene = _import_vmf_scene_module()
        return vmf_scene.discover_leak_pointfile(
            vmf_path,
            compile_input_vmf_path=compile_input_vmf_path,
            explicit_path=explicit_path,
        )

    def load_skybox_cubemap(self, request: VmfSkyboxReloadRequest) -> SkyboxCubemap | None:
        """Decode only the 6 faces of ``request.skyname`` for live 3D skybox switching."""

        vmf_scene = _import_vmf_scene_module()
        return vmf_scene.load_vmf_skybox_cubemap(
            request.backend,
            request.skyname,
            game_dir=request.game_dir,
            max_face_px=request.max_face_px,
        )

    def export_minimap_and_config(
        self,
        request: VmfMinimapConfigExportRequest,
    ) -> VmfMinimapConfigExportResult:
        """Render & atomically export Empires minimap VTF/VMT, overview ``.txt`` & ``.cfg`` off-main-thread."""

        vmf_scene = _import_vmf_scene_module()
        return vmf_scene.export_vmf_minimap_and_config(request)

    def collect_material_inventory(
        self,
        request: VmfMaterialInventoryRequest,
    ) -> VmfMaterialInventory:
        """Collect all referenced VMF face materials & ``MaterialCatalog`` status off-main-thread."""

        vmf_scene = _import_vmf_scene_module()
        return vmf_scene.collect_vmf_material_inventory(
            request.backend,
            game_dir=request.game_dir,
            bsp_path=request.bsp_path,
            include_catalog_candidates=request.include_catalog_candidates,
        )

    def refresh_preview_materials(
        self,
        request: VmfPreviewMaterialRefreshRequest,
    ) -> VmfPreviewBuildResult:
        """Rebuild VMF preview material batches after ``face_material_overrides`` off-main-thread."""

        vmf_scene = _import_vmf_scene_module()
        try:
            pkg = vmf_scene.refresh_vmf_preview_materials(
                request.backend,
                request.existing_package,
                game_dir=request.game_dir,
                max_texture_px=request.max_texture_px,
            )
            return VmfPreviewBuildResult(preview_package=pkg, error_message=None)
        except Exception as exc:
            _LOGGER.warning("Failed to refresh VMF preview material batches: %s", exc)
            return VmfPreviewBuildResult(
                preview_package=request.existing_package,
                error_message=f"{type(exc).__name__}: {exc}",
            )

    def plan_auto_cubemaps(
        self,
        request: VmfAutoCubemapPlanRequest,
    ) -> VmfAutoCubemapPlan:
        """Plan deterministic Auto-``env_cubemap`` placements for a VMF scene via ``source.cubemaps``."""

        vmf_scene = _import_vmf_scene_module()
        return vmf_scene.plan_vmf_auto_cubemaps(
            request.backend,
            height_offset_hu=request.height_offset_hu,
            cubemap_size=request.cubemap_size,
            min_spacing_hu=request.min_spacing_hu,
            max_cubemaps=request.max_cubemaps,
            avoid_existing_cubemaps=request.avoid_existing_cubemaps,
        )

    def run_sanitizer_dry_run(
        self,
        request: VmfSanitizerDryRunRequest,
    ) -> VmfSanitizerDryRunReport:
        """Analyze BSPSource-Decompile-Sanitizer actions off the Qt main thread (VMF 6c)."""

        vmf_scene = _import_vmf_scene_module()
        return vmf_scene.analyze_vmf_sanitizer_dry_run(request.backend, request.config)

    def inspect_instance_vmf(
        self,
        request: VmfInstanceInspectRequest,
    ) -> InstanceVmfInspection:
        """Inspect a sub-VMF file for bounds & ``$param`` fixup tokens off the Qt main thread (VMF 6b)."""

        vmf_scene = _import_vmf_scene_module()
        return vmf_scene.inspect_instance_vmf_file(request.instance_vmf_path)


__all__ = [
    "BspSceneImportRequest",
    "VmfAutoCubemapPlanRequest",
    "VmfInstanceInspectRequest",
    "VmfLeakLoadRequest",
    "VmfMaterialInventoryRequest",
    "VmfPreviewBuildRequest",
    "VmfPreviewBuildResult",
    "VmfPreviewMaterialRefreshRequest",
    "VmfSanitizerDryRunRequest",
    "VmfSceneAuditRequest",
    "VmfSceneExportRequest",
    "VmfSceneExportResult",
    "VmfSceneIoService",
    "VmfSceneLoadRequest",
    "VmfSceneLoadResult",
    "VmfSidecarApplyResult",
    "VmfSidecarLoadRequest",
    "VmfSidecarLoadResult",
    "VmfSidecarSaveRequest",
    "VmfSidecarSaveResult",
    "VmfSkyboxPatchRequest",
    "VmfSkyboxPatchServiceResult",
    "VmfSkyboxReloadRequest",
    "format_sidecar_reconciliation_status",
    "format_vmf_export_status",
]
