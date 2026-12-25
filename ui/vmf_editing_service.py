"""Qt-free headless orchestration service for non-destructive VMF overlay scenes (VMF 0).

Isolates VMF scene lifecycle, catalog DTO lookups, sidecar/export/compile routing,
and interactive overlay editing delegation from :class:`ui.workspace_coordinator.WorkspaceCoordinator`
so ``WorkspaceCoordinator`` stays well below its line ratchet and upcoming ``VMF 1``–``VMF 6``
workflows have a dedicated Qt-free application boundary.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal, Mapping, Sequence

from core.scene import (
    ZONE_RULE_PRESETS,
    EntityMetadataCatalog,
    OverlayReconciliation,
    PlaceableCatalogEntry,
    ProceduralZone,
    PropOptimizationPlan,
    ResolvedVmfAtmosphere,
    SceneObject,
    VmfAuditReport,
    VmfBatchResult,
    VmfCordonBox,
    VmfLeakPointfile,
    VmfOutlinerFilter,
    VmfOutlinerItem,
    VmfOverlayDiffEntry,
    VmfOverlayRoute,
    VmfRegroundResult,
    VmfSelectionRef,
    VmfWorldOverrides,
    build_safe_farz_override,
    build_sync_sky_camera_fog_override,
    clear_displacement_alpha_deltas,
    default_cordon_for_bounds,
    fit_cordon_around_point,
    fit_cordon_around_points,
    preview_displacement_stroke_on_backend,
    resolve_vmf_atmosphere,
)
from core.skybox_settings import SkyboxSettings
from source.export_and_compile_service import (
    CompilePreparationResult,
    ExportAndCompileService,
    VmfSceneCompilePrepRequest,
)
from source.vmf_scene_io_service import (
    VmfLeakLoadRequest,
    VmfSceneAuditRequest,
    VmfSceneExportResult,
    VmfSceneIoService,
    VmfSceneLoadResult,
    VmfSidecarApplyResult,
    VmfSidecarSaveResult,
    VmfSkyboxPatchRequest,
    VmfSkyboxPatchServiceResult,
    format_sidecar_reconciliation_status,
)

from .editor_session import EditorSession
from .scene_controller import SceneController
from .vmf_empires_service import VmfEmpiresService
from .vmf_optimization_service import VmfOptimizationService
from .vmf_selection_service import VmfSelectionService
from .vmf_workflow_service import VmfWorkflowService

if TYPE_CHECKING:
    from source.vmf_scene import VmfPreviewPackage


class VmfEditingService:
    """Qt-free headless facade for VMF overlay scene orchestration and interactive editing."""

    def __init__(
        self,
        session: EditorSession,
        vmf_io_service: VmfSceneIoService,
        export_service: ExportAndCompileService,
    ) -> None:
        self._session = session
        self._vmf_io = vmf_io_service
        self._export_svc = export_service
        self._placeable_catalog_cache: tuple[PlaceableCatalogEntry, ...] | None = None
        self._auto_reground_on_sculpt: bool = True
        self._empires = VmfEmpiresService(session, vmf_io_service)
        self._optimization = VmfOptimizationService(session, vmf_io_service)
        self._selection = VmfSelectionService(session, get_mirror_axis=lambda: self._empires.mirror_axis)
        self._workflow = VmfWorkflowService(session, vmf_io_service, get_mirror_axis=lambda: self._empires.mirror_axis)
        self._bound_backend_id: int = id(session.scene_controller.vmf_backend) if session.scene_controller.vmf_backend is not None else 0
        session.scene_controller.subscribe(self._on_scene_backend_changed)

    def _on_scene_backend_changed(self, backend: object | None) -> None:
        new_id = id(backend) if backend is not None else 0
        if new_id == self._bound_backend_id:
            return
        self._bound_backend_id = new_id
        self._workflow.clear_transient_state()
        self._optimization.clear_transient_state()
        self._empires.clear_transient_state()

    # ------------------------------------------------------------------ Properties

    @property
    def session(self) -> EditorSession:
        return self._session

    @property
    def scene_controller(self) -> SceneController:
        return self._session.scene_controller

    @property
    def vmf_io_service(self) -> VmfSceneIoService:
        return self._vmf_io

    @property
    def is_active(self) -> bool:
        return self._session.is_vmf_overlay_mode

    @property
    def auto_reground_on_sculpt(self) -> bool:
        return self._auto_reground_on_sculpt

    def set_auto_reground_on_sculpt(self, enabled: bool) -> None:
        self._auto_reground_on_sculpt = bool(enabled)

    @property
    def last_reground_result(self) -> VmfRegroundResult:
        return self.scene_controller.last_reground_result

    @property
    def empires(self) -> VmfEmpiresService:
        return self._empires

    @property
    def optimization(self) -> VmfOptimizationService:
        return self._optimization

    @property
    def selection(self) -> VmfSelectionService:
        return self._selection

    @property
    def workflow(self) -> VmfWorkflowService:
        return self._workflow

    # ------------------------------------------------------------------ Paths & Catalog

    def default_export_path(self) -> Path | None:
        src = self._session.vmf_source_path
        if src is None:
            return None
        return self._vmf_io.default_export_path(src)

    def default_sidecar_path(self) -> Path | None:
        if self._session.vmf_sidecar_path is not None:
            return self._session.vmf_sidecar_path
        src = self._session.vmf_source_path
        if src is None:
            return None
        return self._vmf_io.default_sidecar_path(src)

    def placeable_catalog(self) -> tuple[PlaceableCatalogEntry, ...]:
        """Return curated verified Empires props + gameplay entities as core DTOs."""
        if self._placeable_catalog_cache is None:
            entries = self._vmf_io.placeable_catalog()
            if entries:
                self._placeable_catalog_cache = entries
            return entries
        return self._placeable_catalog_cache

    def entity_metadata_catalog(self) -> EntityMetadataCatalog:
        """Return the active FGD-backed entity metadata catalog (zero main-thread disk I/O)."""
        return self.scene_controller.entity_catalog

    # ------------------------------------------------------------------ Lifecycle & Preview

    def open_scene(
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
            vmf_path,
            game_dir=self._session.game_dir,
            fgd_path=fgd_path,
            bsp_path=bsp_path,
            use_disk_cache=use_disk_cache,
            load_sidecar=load_sidecar,
            build_preview_package=build_preview_package,
            max_preview_texture_px=max_preview_texture_px,
        )
        self._session.bind_vmf_preview(loaded.backend, loaded.preview_package, loaded.preview_error)
        return loaded

    def create_blank_vmf_file(
        self,
        target_path: str | Path,
        *,
        skyname: str | None = None,
        structural_grid_hu: int | None = 16,
        overwrite: bool = False,
        write_initial_sidecar: bool = True,
    ):
        """Write a persistent minimal blank ``.vmf`` + initial sidecar via ``VmfSceneIoService``."""
        return self._vmf_io.create_blank_vmf_file(
            target_path,
            skyname=skyname,
            structural_grid_hu=structural_grid_hu,
            overwrite=overwrite,
            write_initial_sidecar=write_initial_sidecar,
        )

    def create_blank_scene(
        self,
        target_path: str | Path,
        *,
        skyname: str | None = None,
        structural_grid_hu: int | None = 16,
        overwrite: bool = False,
        build_preview_package: bool = True,
    ) -> VmfSceneLoadResult:
        """Create a persistent blank VMF on disk and open it in non-destructive VMF overlay mode."""
        written = self.create_blank_vmf_file(
            target_path,
            skyname=skyname,
            structural_grid_hu=structural_grid_hu,
            overwrite=overwrite,
            write_initial_sidecar=True,
        )
        return self.open_scene(
            written.vmf_path,
            load_sidecar=True,
            build_preview_package=build_preview_package,
        )

    def close_scene(self) -> None:
        """Exit non-destructive VMF overlay mode and return cleanly to procedural project mode."""
        if self.scene_controller.is_external_scene_active:
            self.scene_controller.close_vmf_scene()

    def refresh_preview_prop_overlay(self) -> VmfPreviewPackage | None:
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

    # ------------------------------------------------------------------ Sidecar, Export, Patch & Compile

    def save_sidecar(self, path: str | Path | None = None) -> VmfSidecarSaveResult:
        if not self._session.is_vmf_overlay_mode:
            raise ValueError("No VMF scene is currently open")
        saved = self.scene_controller.save_sidecar(path)
        return VmfSidecarSaveResult(
            saved_path=saved,
            status_message=f"Saved VMF overlay sidecar to {saved}",
        )

    def load_sidecar(self, sidecar_path: str | Path) -> VmfSidecarApplyResult:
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

    def export_scene(self, output_path: str | Path | None = None) -> VmfSceneExportResult:
        if not self._session.is_vmf_overlay_mode:
            raise ValueError("No VMF scene is currently open")
        result = self.scene_controller.export_vmf_scene_result(output_path)
        self._session.bind_vmf_export_result(result)
        return result

    def patch_skybox(
        self,
        vmf_path: str | Path,
        *,
        skybox: SkyboxSettings | None = None,
        output_path: str | Path | None = None,
        deploy_skybox_files: bool = False,
    ) -> VmfSkyboxPatchServiceResult:
        effective_skybox = skybox if skybox is not None else self._session.project_controller.state.skybox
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

    def prepare_compile(
        self,
        *,
        compiler_executable: str | Path,
        game_dir: Path,
        staging_base_dir: Path | None = None,
    ) -> CompilePreparationResult:
        be = self.scene_controller.vmf_backend
        if be is None:
            return CompilePreparationResult(
                False,
                error_code="vmf_scene_missing",
                error_message="No VMF scene is currently open.",
            )
        return self._export_svc.prepare_vmf_scene_compile(
            VmfSceneCompilePrepRequest(
                backend=be,
                compiler_executable=Path(compiler_executable),
                game_dir=game_dir,
                compile_profile=self._session.compile_profile,
                staging_base_dir=staging_base_dir,
                host_platform=self._session.host_platform,
                configured_launcher=self._session.configured_launcher,
                wine_executable=self._session.wine_executable,
            )
        )

    # ------------------------------------------------------------------ History & Reset

    def undo(self) -> bool:
        return self.scene_controller.undo_overlay()

    def redo(self) -> bool:
        return self.scene_controller.redo_overlay()

    def cancel_overlay_preview(self) -> bool:
        return self.scene_controller.cancel_overlay_preview()

    def reset_overlay(self) -> OverlayReconciliation | None:
        return self.scene_controller.reset_overlay()

    # ------------------------------------------------------------------ Interactive Overlay Editing

    @property
    def selected_object_ids(self) -> tuple[str, ...]:
        return self._selection.selected_object_ids

    @property
    def selected_objects(self) -> tuple[SceneObject, ...]:
        return self._selection.selected_objects

    def select_object(self, object_id: str | None) -> SceneObject | None:
        return self._selection.select_object(object_id)

    def select_objects(self, object_ids: Sequence[str], *, primary_id: str | None = None) -> tuple[SceneObject, ...]:
        return self._selection.select_objects(object_ids, primary_id=primary_id)

    def toggle_object_selection(self, object_id: str) -> tuple[SceneObject, ...]:
        return self._selection.toggle_object_selection(object_id)

    def select_matching_objects(self, *, by: Literal["model", "classname"]) -> tuple[SceneObject, ...]:
        return self._selection.select_matching_objects(by=by)

    def query_entities(self, flt: VmfOutlinerFilter | None = None) -> tuple[VmfOutlinerItem, ...]:
        return self._selection.query_entities(flt)

    def overlay_diff(self) -> tuple[VmfOverlayDiffEntry, ...]:
        return self._selection.overlay_diff()

    def move_object(
        self, object_id: str, *, origin: tuple[float, float, float] | None = None,
        angles: tuple[float, float, float] | None = None, ground_snap: bool = False,
        record_history: bool = True, sync_light_pitch: bool = False,
    ) -> SceneObject | None:
        return self._selection.move_object(
            object_id, origin=origin, angles=angles, ground_snap=ground_snap,
            record_history=record_history, sync_light_pitch=sync_light_pitch,
        )

    def move_object_2d(self, object_id: str, x: float, y: float, *, record_history: bool = True) -> SceneObject | None:
        return self._selection.move_object_2d(object_id, x, y, record_history=record_history)

    def set_object_kv(
        self, object_id: str, values: dict[str, str], *, record_history: bool = True,
    ) -> SceneObject | None:
        return self._selection.set_object_kv(object_id, values, record_history=record_history)

    def reset_object_kv(self, object_id: str, key: str) -> SceneObject | None:
        return self._selection.reset_object_kv(object_id, key)

    def delete_object(self, object_id: str) -> bool:
        return self._selection.delete_object(object_id)

    def delete_objects(self, object_ids: Sequence[str] | None = None) -> VmfBatchResult:
        return self._selection.delete_objects(object_ids)

    def duplicate_objects(
        self, object_ids: Sequence[str] | None = None, *, offset_xy: tuple[float, float] = (64.0, 64.0), ground_snap: bool = True,
    ) -> VmfBatchResult:
        return self._selection.duplicate_objects(object_ids, offset_xy=offset_xy, ground_snap=ground_snap)

    def set_kv_batch(self, values: Mapping[str, str], object_ids: Sequence[str] | None = None) -> VmfBatchResult:
        return self._selection.set_kv_batch(values, object_ids)

    def swap_model_batch(
        self, new_model: str, object_ids: Sequence[str] | None = None, *, skin: int | None = None, apply_foliage_flags: bool = False,
    ) -> VmfBatchResult:
        return self._selection.swap_model_batch(new_model, object_ids, skin=skin, apply_foliage_flags=apply_foliage_flags)

    def randomize_yaw_batch(
        self, object_ids: Sequence[str] | None = None, *, seed: int | None = None, step_deg: float = 0.0,
    ) -> VmfBatchResult:
        return self._selection.randomize_yaw_batch(object_ids, seed=seed, step_deg=step_deg)

    def snap_to_ground_batch(
        self, object_ids: Sequence[str] | None = None, *, z_offset_hu: float = 0.0, preserve_offset: bool = False,
    ) -> VmfBatchResult:
        return self._selection.snap_to_ground_batch(object_ids, z_offset_hu=z_offset_hu, preserve_offset=preserve_offset)

    def align_to_surface_normal_batch(
        self, object_ids: Sequence[str] | None = None, *, snap_ground: bool = False,
    ) -> VmfBatchResult:
        return self._selection.align_to_surface_normal_batch(object_ids, snap_ground=snap_ground)

    def restore_base_object(self, hammer_id: int) -> bool:
        return self._selection.restore_base_object(hammer_id)

    def add_entity(
        self,
        classname: str,
        origin: tuple[float, float, float],
        *,
        angles: tuple[float, float, float] = (0.0, 0.0, 0.0),
        model: str = "",
        keyvalues: tuple[tuple[str, str], ...] = (),
        kind: str = "prop",
        ground_snap: bool = True,
        z_offset_hu: float = 0.0,
    ) -> SceneObject | None:
        return self.scene_controller.add_entity(
            classname,
            origin,
            angles=angles,
            model=model,
            keyvalues=keyvalues,
            kind=kind,
            ground_snap=ground_snap,
            z_offset_hu=z_offset_hu,
        )

    def place_catalog_entry(
        self,
        entry: PlaceableCatalogEntry,
        x: float,
        y: float,
        *,
        z: float | None = None,
        yaw_deg: float = 0.0,
        z_offset_hu: float = 0.0,
        scale: float = 1.0,
    ) -> SceneObject | None:
        return self._empires.place_catalog_entry(
            entry, x, y, z=z, yaw_deg=yaw_deg, z_offset_hu=z_offset_hu, scale=scale
        )

    def place_catalog_spray_cluster(
        self,
        entry: PlaceableCatalogEntry,
        x: float,
        y: float,
        *,
        z: float | None = None,
        radius_hu: float = 320.0,
        count: int = 6,
        z_offset_hu: float = 0.0,
        scale: float = 1.0,
    ) -> tuple[SceneObject, ...]:
        return self._empires.place_catalog_spray_cluster(
            entry, x, y, z=z, radius_hu=radius_hu, count=count, z_offset_hu=z_offset_hu, scale=scale
        )

    def add_overlay_route(
        self,
        points_xy: tuple[tuple[float, float], ...],
        *,
        width_hu: float | None = None,
        add_decal: bool = True,
        paint_blend_alpha: bool = True,
        overlay_material: str = "",
    ) -> VmfOverlayRoute | None:
        if len(points_xy) < 2 or not self._session.is_vmf_overlay_mode:
            return None
        eff_width = (
            float(width_hu)
            if width_hu is not None and float(width_hu) > 0.0
            else self._vmf_io.resolve_overlay_route_width(self._session.project_controller.state)
        )
        return self.scene_controller.add_vmf_overlay_route(
            points_xy,
            width_hu=eff_width,
            add_decal=add_decal,
            paint_blend_alpha=paint_blend_alpha,
            overlay_material=overlay_material,
            mirror_axis=self._empires.mirror_axis,
        )

    def apply_auto_slope_alpha(
        self,
        *,
        slope_start_deg: float = 22.0,
        slope_full_deg: float = 42.0,
        min_z_hu: float | None = None,
        max_z_hu: float | None = None,
        invert: bool = False,
    ) -> int:
        return self.scene_controller.apply_vmf_auto_slope_alpha(
            slope_start_deg=slope_start_deg,
            slope_full_deg=slope_full_deg,
            min_z_hu=min_z_hu,
            max_z_hu=max_z_hu,
            invert=invert,
        )

    def preview_displacement_brush(
        self,
        mode: str,
        x: float,
        y: float,
        *,
        radius_hu: float,
        strength: float,
        target_z: float | None = None,
        falloff: str = "soft",
    ) -> bool:
        return self.scene_controller.preview_vmf_displacement_brush(
            mode, x, y, radius_hu=radius_hu, strength=strength, target_z=target_z, falloff=falloff,
        )

    def preview_displacement_stroke(
        self,
        mode: str,
        points: tuple[tuple[float, float], ...],
        *,
        radius_hu: float,
        strength: float,
        target_z: float | None = None,
        falloff: str = "soft",
    ) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        return preview_displacement_stroke_on_backend(
            be, mode, points, radius_hu=radius_hu, strength=strength, target_z=target_z, falloff=falloff,
        )

    def commit_displacement_preview(self, *, reground_objects: bool | None = None) -> bool:
        do_reground = self._auto_reground_on_sculpt if reground_objects is None else bool(reground_objects)
        return self.scene_controller.commit_vmf_displacement_preview(reground_objects=do_reground)

    def cancel_displacement_preview(self) -> None:
        self.scene_controller.cancel_vmf_displacement_preview()

    def apply_displacement_stroke(
        self,
        mode: str,
        points: tuple[tuple[float, float], ...],
        *,
        radius_hu: float,
        strength: float,
        target_z: float | None = None,
        falloff: str = "soft",
        reground_objects: bool | None = None,
    ) -> bool:
        do_reground = self._auto_reground_on_sculpt if reground_objects is None else bool(reground_objects)
        return self.scene_controller.apply_vmf_displacement_stroke(
            mode, points, radius_hu=radius_hu, strength=strength, target_z=target_z,
            falloff=falloff, reground_objects=do_reground,
        )

    def clear_displacement_deltas(self) -> bool:
        return self.scene_controller.clear_vmf_displacement_deltas()

    def clear_displacement_alpha_deltas(self) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        if clear_displacement_alpha_deltas(be, record_history=True):
            self.scene_controller.notify_vmf_overlay_mutated()
            return True
        return False

    def flatten_build_pad(
        self,
        x: float,
        y: float,
        radius_hu: float,
        *,
        z: float | None = None,
    ) -> bool:
        sc = self.scene_controller
        if sc.vmf_backend is None:
            return False
        if z is None:
            hit = sc.vmf_backend.surface.sample_ground(x, y)
            target_z: float | None = float(hit.z) if hit is not None else None
        else:
            target_z = float(z)
        return sc.apply_vmf_displacement_stroke(
            "build_plot",
            ((x, y),),
            radius_hu=radius_hu,
            strength=100.0,
            target_z=target_z,
        )

    def add_block_volume_box(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        *,
        ref_z: float | None = None,
        full_height: bool = False,
        material: str = "tools/toolsclip",
        height_hu: float | None = None,
        label: str | None = None,
        zone_kind: str | None = None,
        team: str = "ALL",
        damage: int = 200,
        nav_tags: str = "",
        points_xy: tuple[tuple[float, float], ...] = (),
    ):
        return self.scene_controller.add_vmf_block_volume_box(
            x0, y0, x1, y1,
            ref_z=ref_z, full_height=full_height, material=material, height_hu=height_hu,
            label=label, zone_kind=zone_kind, team=team, damage=damage, nav_tags=nav_tags,
            points_xy=points_xy, mirror_axis=self._empires.mirror_axis,
        )

    def add_block_volume_polygon(
        self, points_xy: tuple[tuple[float, float], ...], *, ref_z: float | None = None,
        full_height: bool = False, material: str = "tools/toolsclip", height_hu: float | None = None,
        label: str | None = None, zone_kind: str | None = None, team: str = "ALL", damage: int = 200, nav_tags: str = "",
    ):
        return self.scene_controller.add_vmf_block_volume_polygon(
            points_xy,
            ref_z=ref_z, full_height=full_height, material=material, height_hu=height_hu,
            label=label, zone_kind=zone_kind, team=team, damage=damage, nav_tags=nav_tags,
            mirror_axis=self._empires.mirror_axis,
        )

    def remove_block_volumes_at(
        self, x: float, y: float, *, radius_hu: float = 0.0, z: float | None = None,
    ) -> int:
        axis = self._empires.mirror_axis
        be = self.scene_controller.vmf_backend
        if axis.enabled and be is not None:
            from core.scene import mirror_point_and_yaw

            mx, my, _ = mirror_point_and_yaw(x, y, 0.0, axis)
            pad = max(0.0, float(radius_hu))
            hit_ids = [
                vol.volume_id
                for vol in be.overlay.block_volumes()
                if (vol.contains_xy(x, y, margin_hu=pad) or vol.contains_xy(mx, my, margin_hu=pad))
                and (z is None or vol.bounds_min[2] - 64.0 <= z <= vol.bounds_max[2] + 64.0)
            ]
            if not hit_ids:
                return 0
            nxt = be.overlay.without_block_volumes(hit_ids)
            if nxt == be.overlay:
                return 0
            be.apply_overlay(nxt, record_history=True)
            self.scene_controller.notify_vmf_overlay_mutated()
            return len(hit_ids)
        return self.scene_controller.remove_vmf_block_volumes_at(x, y, radius_hu=radius_hu, z=z)

    def clear_block_volumes(self) -> int:
        return self.scene_controller.clear_vmf_block_volumes()

    # ------------------------------------------------------------------ VMF 3c: Zone & Route Post-Editing

    def update_block_volume(self, volume_id: str, *, record_history: bool = True, **kwargs):
        return self._selection.update_block_volume(volume_id, record_history=record_history, **kwargs)

    def move_block_volume_vertex(
        self, volume_id: str, vertex_index: int, x: float, y: float, *, record_history: bool = True
    ):
        return self._selection.move_block_volume_vertex(
            volume_id, vertex_index, x, y, record_history=record_history
        )

    def insert_block_volume_vertex(self, volume_id: str, after_edge_index: int, x: float, y: float):
        return self._selection.insert_block_volume_vertex(volume_id, after_edge_index, x, y)

    def delete_block_volume_vertex(self, volume_id: str, vertex_index: int):
        return self._selection.delete_block_volume_vertex(volume_id, vertex_index)

    def delete_block_volume(self, volume_id: str) -> bool:
        return self._selection.delete_block_volume(volume_id)

    def update_overlay_route(
        self, route_id: str, *, record_history: bool = True, **kwargs
    ) -> VmfOverlayRoute | None:
        return self._selection.update_overlay_route(route_id, record_history=record_history, **kwargs)

    def move_overlay_route_waypoint(
        self, route_id: str, waypoint_index: int, x: float, y: float, *, record_history: bool = True
    ) -> VmfOverlayRoute | None:
        return self._selection.move_overlay_route_waypoint(
            route_id, waypoint_index, x, y, record_history=record_history
        )

    def insert_overlay_route_waypoint(
        self, route_id: str, after_segment_index: int, x: float, y: float
    ) -> VmfOverlayRoute | None:
        return self._selection.insert_overlay_route_waypoint(route_id, after_segment_index, x, y)

    def delete_overlay_route_waypoint(self, route_id: str, waypoint_index: int) -> VmfOverlayRoute | None:
        return self._selection.delete_overlay_route_waypoint(route_id, waypoint_index)

    def delete_overlay_route(self, route_id: str) -> bool:
        return self._selection.delete_overlay_route(route_id)

    def place_commander(self, faction: str, x: float, y: float, *, z: float | None = None) -> SceneObject | None:
        return self.scene_controller.place_vmf_commander(faction, x, y, z=z, mirror_axis=self._empires.mirror_axis)

    def add_resource_node(self, x: float, y: float, *, z: float | None = None) -> tuple[SceneObject, SceneObject] | None:
        return self.scene_controller.add_vmf_resource_node(x, y, z=z, mirror_axis=self._empires.mirror_axis)

    def create_procedural_zone(
        self, polygon: tuple[tuple[float, float], ...], *, preset_id: str, seed: int,
    ) -> tuple[ProceduralZone, tuple[SceneObject, ...]] | None:
        sc = self.scene_controller
        be = sc.vmf_backend
        if be is None or len(polygon) < 3:
            return None
        preset = ZONE_RULE_PRESETS.get(preset_id, ZONE_RULE_PRESETS["temperate_forest"])
        zone = ProceduralZone(
            zone_id=be.overlay.next_zone_id(),
            polygon=polygon,
            rule_preset=preset.preset_id,
            seed=int(seed),
            density=float(preset.default_density),
            min_spacing_hu=float(preset.default_spacing_hu),
            max_slope_deg=float(preset.default_max_slope_deg),
        )
        axis = self._empires.mirror_axis
        if axis.enabled:
            from core.scene.vmf_symmetry import append_mirrored_procedural_zone_to_doc

            doc = be.overlay.with_procedural_zone(zone)
            doc, _partner = append_mirrored_procedural_zone_to_doc(doc, zone, axis)
            be.apply_overlay(doc, record_history=True)
            sc.notify_vmf_overlay_mutated()
            objs = tuple(o for o in be.objects.active_objects() if o.origin_layer == "procedural_zone")
            return zone, objs
        objs = sc.upsert_procedural_zone(zone)
        return zone, objs

    def create_center_procedural_zone(
        self,
        *,
        preset_id: str,
        seed: int,
    ) -> tuple[ProceduralZone, tuple[SceneObject, ...]] | None:
        backend = self.scene_controller.vmf_backend
        if backend is None:
            return None
        b = backend.surface.bounds
        half = min(b.width_hu, b.height_hu) * 0.12
        cx, cy = b.center_x, b.center_y
        polygon = (
            (cx - half, cy - half),
            (cx + half, cy - half),
            (cx + half, cy + half),
            (cx - half, cy + half),
        )
        return self.create_procedural_zone(polygon, preset_id=preset_id, seed=seed)

    def upsert_procedural_zone(
        self,
        zone: ProceduralZone,
        *,
        record_history: bool = True,
    ) -> tuple[SceneObject, ...]:
        return self.scene_controller.upsert_procedural_zone(zone, record_history=record_history)

    def delete_procedural_zone(self, zone_id: str) -> bool:
        return self._selection.delete_ref(VmfSelectionRef("procedural_zone", str(zone_id)))

    def set_enabled_inspection_layers(self, categories: frozenset[str]) -> None:
        self.scene_controller.set_enabled_inspection_layers(categories)

    # ------------------------------------------------------------------ VMF 2: Atmosphere, Audit & Leaks

    def resolved_atmosphere(self) -> ResolvedVmfAtmosphere | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        return resolve_vmf_atmosphere(be)

    def set_world_overrides(
        self,
        overrides: VmfWorldOverrides | None,
        *,
        record_history: bool = True,
    ) -> bool:
        return self.scene_controller.set_world_overrides(overrides, record_history=record_history)

    def fix_farz(self) -> VmfWorldOverrides | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        ov = build_safe_farz_override(be)
        self.scene_controller.set_world_overrides(ov)
        return ov

    def sync_sky_camera_fog(self) -> VmfWorldOverrides | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        ov = build_sync_sky_camera_fog_override(be)
        self.scene_controller.set_world_overrides(ov)
        return ov

    def reset_world_overrides(self) -> bool:
        return self.scene_controller.reset_world_overrides()

    def audit_scene(self) -> VmfAuditReport | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        return self._vmf_io.audit_scene(
            VmfSceneAuditRequest(backend=be, game_dir=self._session.game_dir)
        )

    def apply_prop_optimization_plan(self, plan: PropOptimizationPlan) -> int:
        return self.scene_controller.apply_prop_optimization_plan(plan)

    def apply_rockcliff_skin_fix(self, object_ids: Sequence[str], *, safe_skin: int = 2) -> int:
        return self.scene_controller.apply_rockcliff_skin_fix(object_ids, safe_skin=safe_skin)

    @property
    def active_leak_pointfile(self) -> VmfLeakPointfile | None:
        return self.scene_controller.active_leak_pointfile

    def set_leak_pointfile(self, pointfile: VmfLeakPointfile | None) -> None:
        self.scene_controller.set_active_leak_pointfile(pointfile)

    def clear_leak_pointfile(self) -> None:
        self.scene_controller.set_active_leak_pointfile(None)

    def load_leak_pointfile(
        self,
        lin_path: str | Path,
        *,
        vbsp_log: str = "",
    ) -> VmfLeakPointfile:
        be = self.scene_controller.vmf_backend
        pf = self._vmf_io.load_leak_pointfile(
            VmfLeakLoadRequest(lin_path=Path(lin_path), backend=be, vbsp_log=vbsp_log)
        )
        self.scene_controller.set_active_leak_pointfile(pf)
        return pf

    def discover_leak_pointfile(
        self,
        *,
        compile_input_vmf_path: str | Path | None = None,
        explicit_path: str | Path | None = None,
    ) -> Path | None:
        return self._vmf_io.discover_leak_pointfile(
            self._session.vmf_source_path,
            compile_input_vmf_path=compile_input_vmf_path,
            explicit_path=explicit_path,
        )

    # ------------------------------------------------------------------ Region-Compile Cordon Box

    def set_cordon(self, cordon: VmfCordonBox | None, *, record_history: bool = True) -> bool:
        """Persist or live-preview the Region-Compile Cordon Box in the VMF overlay."""
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        had_preview = be.history.has_active_preview
        nxt = be.overlay.with_cordon(cordon)
        if nxt == be.overlay and not (record_history and had_preview):
            return False
        be.apply_overlay(nxt, record_history=bool(record_history), preview_key="cordon_box")
        self.scene_controller.notify_vmf_overlay_mutated()
        return True

    def toggle_cordon(self, enabled: bool) -> VmfCordonBox | None:
        """Toggle Cordon Box visibility/use, initializing a centered default box on first enable."""
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        cur = be.overlay.cordon
        if cur is None:
            if not enabled:
                return None
            nxt_box = default_cordon_for_bounds(be.surface.bounds, enabled=True)
        else:
            nxt_box = VmfCordonBox(
                enabled=bool(enabled),
                min_xyz=cur.min_xyz,
                max_xyz=cur.max_xyz,
                skybox_thickness_hu=cur.skybox_thickness_hu,
            )
        self.set_cordon(nxt_box, record_history=True)
        return nxt_box

    def fit_cordon_to_selection(self) -> VmfCordonBox | None:
        """Fit the Cordon Box tightly around the currently selected VMF entity/entities (or default)."""
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        pts = [obj.origin for obj in self.scene_controller.selected_objects]
        if not pts:
            summary = self.selection.active_selection_summary()
            if summary is not None:
                pts = [summary[1]]
        box = fit_cordon_around_points(pts, be.surface.bounds, enabled=True)
        if box is None:
            return None
        self.set_cordon(box, record_history=True)
        return box

    def fit_cordon_to_point(self, point_xyz: tuple[float, float, float]) -> VmfCordonBox | None:
        """Center the Cordon Box around *point_xyz* (e.g. current 3D/2D camera target)."""
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        box = fit_cordon_around_point(point_xyz, be.surface.bounds, enabled=True)
        self.set_cordon(box, record_history=True)
        return box

    def reset_cordon(self) -> VmfCordonBox | None:
        """Reset the Cordon Box to a centered default region of the active VMF scene."""
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        box = default_cordon_for_bounds(be.surface.bounds, enabled=True)
        self.set_cordon(box, record_history=True)
        return box


__all__ = ["VmfEditingService"]
