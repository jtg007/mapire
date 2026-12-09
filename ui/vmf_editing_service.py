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
    VmfLeakPointfile,
    VmfOutlinerFilter,
    VmfOutlinerItem,
    VmfOverlayDiffEntry,
    VmfOverlayRoute,
    VmfRegroundResult,
    VmfWorldOverrides,
    build_safe_farz_override,
    build_sync_sky_camera_fog_override,
    clear_displacement_alpha_deltas,
    compute_vmf_overlay_diff,
    delete_block_volume,
    delete_block_volume_vertex,
    delete_overlay_route,
    delete_overlay_route_waypoint,
    insert_block_volume_vertex,
    insert_overlay_route_waypoint,
    move_block_volume_vertex,
    move_overlay_route_waypoint,
    preview_displacement_stroke_on_backend,
    query_vmf_entities,
    resolve_vmf_atmosphere,
    select_matching_object_ids,
    update_block_volume,
    update_overlay_route,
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
        self._workflow = VmfWorkflowService(session, vmf_io_service)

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

    def reset_overlay(self) -> OverlayReconciliation | None:
        return self.scene_controller.reset_overlay()

    # ------------------------------------------------------------------ Interactive Overlay Editing

    @property
    def selected_object_ids(self) -> tuple[str, ...]:
        return self.scene_controller.selected_object_ids

    @property
    def selected_objects(self) -> tuple[SceneObject, ...]:
        return self.scene_controller.selected_objects

    def select_object(self, object_id: str | None) -> SceneObject | None:
        return self.scene_controller.select_object(object_id)

    def select_objects(
        self,
        object_ids: Sequence[str],
        *,
        primary_id: str | None = None,
    ) -> tuple[SceneObject, ...]:
        return self.scene_controller.select_objects(object_ids, primary_id=primary_id)

    def toggle_object_selection(self, object_id: str) -> tuple[SceneObject, ...]:
        return self.scene_controller.toggle_object_selection(object_id)

    def select_matching_objects(self, *, by: Literal["model", "classname"]) -> tuple[SceneObject, ...]:
        be = self.scene_controller.vmf_backend
        seeds = self.scene_controller.selected_object_ids
        if be is None or not seeds:
            return ()
        matched = select_matching_object_ids(be, seeds, by=by)
        if not matched:
            return ()
        primary = self.scene_controller.selected_object_id
        return self.scene_controller.select_objects(
            matched,
            primary_id=primary if primary in matched else matched[0],
        )

    def query_entities(self, flt: VmfOutlinerFilter | None = None) -> tuple[VmfOutlinerItem, ...]:
        be = self.scene_controller.vmf_backend
        if be is None:
            return ()
        return query_vmf_entities(be, flt)

    def overlay_diff(self) -> tuple[VmfOverlayDiffEntry, ...]:
        be = self.scene_controller.vmf_backend
        if be is None:
            return ()
        return compute_vmf_overlay_diff(be)

    def move_object(
        self,
        object_id: str,
        *,
        origin: tuple[float, float, float] | None = None,
        angles: tuple[float, float, float] | None = None,
        ground_snap: bool = False,
        record_history: bool = True,
    ) -> SceneObject | None:
        return self.scene_controller.move_object(
            object_id,
            origin=origin,
            angles=angles,
            ground_snap=ground_snap,
            record_history=record_history,
        )

    def move_object_2d(
        self,
        object_id: str,
        x: float,
        y: float,
        *,
        record_history: bool = True,
    ) -> SceneObject | None:
        sc = self.scene_controller
        cur = sc.vmf_backend.objects.get(object_id) if sc.vmf_backend is not None else None
        if cur is None:
            return None
        return sc.move_object(
            object_id,
            origin=(x, y, cur.origin[2]),
            ground_snap=True,
            record_history=record_history,
        )

    def set_object_kv(self, object_id: str, values: dict[str, str]) -> SceneObject | None:
        return self.scene_controller.set_object_kv(object_id, values)

    def reset_object_kv(self, object_id: str, key: str) -> SceneObject | None:
        return self.scene_controller.reset_object_kv(object_id, key)

    def delete_object(self, object_id: str) -> bool:
        return self.scene_controller.delete_object(object_id)

    def delete_objects(self, object_ids: Sequence[str] | None = None) -> VmfBatchResult:
        ids = tuple(object_ids) if object_ids is not None else self.scene_controller.selected_object_ids
        return self.scene_controller.delete_objects(ids)

    def duplicate_objects(
        self,
        object_ids: Sequence[str] | None = None,
        *,
        offset_xy: tuple[float, float] = (64.0, 64.0),
        ground_snap: bool = True,
    ) -> VmfBatchResult:
        ids = tuple(object_ids) if object_ids is not None else self.scene_controller.selected_object_ids
        return self.scene_controller.duplicate_objects(ids, offset_xy=offset_xy, ground_snap=ground_snap)

    def set_kv_batch(
        self,
        values: Mapping[str, str],
        object_ids: Sequence[str] | None = None,
    ) -> VmfBatchResult:
        ids = tuple(object_ids) if object_ids is not None else self.scene_controller.selected_object_ids
        return self.scene_controller.set_kv_batch(ids, values)

    def swap_model_batch(
        self,
        new_model: str,
        object_ids: Sequence[str] | None = None,
        *,
        skin: int | None = None,
        apply_foliage_flags: bool = False,
    ) -> VmfBatchResult:
        ids = tuple(object_ids) if object_ids is not None else self.scene_controller.selected_object_ids
        return self.scene_controller.swap_model_batch(
            ids,
            new_model,
            skin=skin,
            apply_foliage_flags=apply_foliage_flags,
        )

    def randomize_yaw_batch(
        self,
        object_ids: Sequence[str] | None = None,
        *,
        seed: int | None = None,
        step_deg: float = 0.0,
    ) -> VmfBatchResult:
        ids = tuple(object_ids) if object_ids is not None else self.scene_controller.selected_object_ids
        return self.scene_controller.randomize_yaw_batch(ids, seed=seed, step_deg=step_deg)

    def snap_to_ground_batch(
        self,
        object_ids: Sequence[str] | None = None,
        *,
        z_offset_hu: float = 0.0,
        preserve_offset: bool = False,
    ) -> VmfBatchResult:
        ids = tuple(object_ids) if object_ids is not None else self.scene_controller.selected_object_ids
        return self.scene_controller.snap_to_ground_batch(
            ids,
            z_offset_hu=z_offset_hu,
            preserve_offset=preserve_offset,
        )

    def align_to_surface_normal_batch(
        self,
        object_ids: Sequence[str] | None = None,
        *,
        snap_ground: bool = False,
    ) -> VmfBatchResult:
        ids = tuple(object_ids) if object_ids is not None else self.scene_controller.selected_object_ids
        return self.scene_controller.align_to_surface_normal_batch(ids, snap_ground=snap_ground)

    def restore_base_object(self, hammer_id: int) -> bool:
        return self.scene_controller.restore_base_object(hammer_id)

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
    ) -> SceneObject | None:
        return self._empires.place_catalog_entry(entry, x, y, z=z)

    def add_overlay_route(
        self,
        points_xy: tuple[tuple[float, float], ...],
        *,
        add_decal: bool = True,
        paint_blend_alpha: bool = True,
    ) -> VmfOverlayRoute | None:
        if len(points_xy) < 2 or not self._session.is_vmf_overlay_mode:
            return None
        width_hu = self._vmf_io.resolve_overlay_route_width(self._session.project_controller.state)
        return self.scene_controller.add_vmf_overlay_route(
            points_xy,
            width_hu=width_hu,
            add_decal=add_decal,
            paint_blend_alpha=paint_blend_alpha,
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
            x0,
            y0,
            x1,
            y1,
            ref_z=ref_z,
            full_height=full_height,
            material=material,
            height_hu=height_hu,
            label=label,
            zone_kind=zone_kind,
            team=team,
            damage=damage,
            nav_tags=nav_tags,
            points_xy=points_xy,
        )

    def add_block_volume_polygon(
        self,
        points_xy: tuple[tuple[float, float], ...],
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
    ):
        return self.scene_controller.add_vmf_block_volume_polygon(
            points_xy,
            ref_z=ref_z,
            full_height=full_height,
            material=material,
            height_hu=height_hu,
            label=label,
            zone_kind=zone_kind,
            team=team,
            damage=damage,
            nav_tags=nav_tags,
        )

    def remove_block_volumes_at(
        self,
        x: float,
        y: float,
        *,
        radius_hu: float = 0.0,
        z: float | None = None,
    ) -> int:
        return self.scene_controller.remove_vmf_block_volumes_at(x, y, radius_hu=radius_hu, z=z)

    def clear_block_volumes(self) -> int:
        return self.scene_controller.clear_vmf_block_volumes()

    # ------------------------------------------------------------------ VMF 3c: Zone & Route Post-Editing

    def update_block_volume(self, volume_id: str, **kwargs):
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        prev = be.overlay
        vol = update_block_volume(be, volume_id, **kwargs)
        if vol is not None and be.overlay != prev:
            self.scene_controller.notify_vmf_overlay_mutated()
        return vol

    def move_block_volume_vertex(
        self, volume_id: str, vertex_index: int, x: float, y: float, *, record_history: bool = True
    ):
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        vol = move_block_volume_vertex(be, volume_id, vertex_index, x, y, record_history=record_history)
        if vol is not None:
            self.scene_controller.notify_vmf_overlay_mutated()
        return vol

    def insert_block_volume_vertex(self, volume_id: str, after_edge_index: int, x: float, y: float):
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        vol = insert_block_volume_vertex(be, volume_id, after_edge_index, x, y, record_history=True)
        if vol is not None:
            self.scene_controller.notify_vmf_overlay_mutated()
        return vol

    def delete_block_volume_vertex(self, volume_id: str, vertex_index: int):
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        vol = delete_block_volume_vertex(be, volume_id, vertex_index, record_history=True)
        if vol is not None:
            self.scene_controller.notify_vmf_overlay_mutated()
        return vol

    def delete_block_volume(self, volume_id: str) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        if delete_block_volume(be, volume_id, record_history=True):
            self.scene_controller.notify_vmf_overlay_mutated()
            return True
        return False

    def update_overlay_route(self, route_id: str, **kwargs) -> VmfOverlayRoute | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        prev = be.overlay
        rt = update_overlay_route(be, route_id, **kwargs)
        if rt is not None and be.overlay != prev:
            self.scene_controller.notify_vmf_overlay_mutated()
        return rt

    def move_overlay_route_waypoint(
        self, route_id: str, waypoint_index: int, x: float, y: float, *, record_history: bool = True
    ) -> VmfOverlayRoute | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        rt = move_overlay_route_waypoint(be, route_id, waypoint_index, x, y, record_history=record_history)
        if rt is not None:
            self.scene_controller.notify_vmf_overlay_mutated()
        return rt

    def insert_overlay_route_waypoint(
        self, route_id: str, after_segment_index: int, x: float, y: float
    ) -> VmfOverlayRoute | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        rt = insert_overlay_route_waypoint(be, route_id, after_segment_index, x, y, record_history=True)
        if rt is not None:
            self.scene_controller.notify_vmf_overlay_mutated()
        return rt

    def delete_overlay_route_waypoint(self, route_id: str, waypoint_index: int) -> VmfOverlayRoute | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        rt = delete_overlay_route_waypoint(be, route_id, waypoint_index, record_history=True)
        if rt is not None:
            self.scene_controller.notify_vmf_overlay_mutated()
        return rt

    def delete_overlay_route(self, route_id: str) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        if delete_overlay_route(be, route_id, record_history=True):
            self.scene_controller.notify_vmf_overlay_mutated()
            return True
        return False

    def place_commander(
        self,
        faction: str,
        x: float,
        y: float,
        *,
        z: float | None = None,
    ) -> SceneObject | None:
        return self.scene_controller.place_vmf_commander(faction, x, y, z=z)

    def add_resource_node(
        self,
        x: float,
        y: float,
        *,
        z: float | None = None,
    ) -> tuple[SceneObject, SceneObject] | None:
        return self.scene_controller.add_vmf_resource_node(x, y, z=z)

    def create_procedural_zone(
        self,
        polygon: tuple[tuple[float, float], ...],
        *,
        preset_id: str,
        seed: int,
    ) -> tuple[ProceduralZone, tuple[SceneObject, ...]] | None:
        sc = self.scene_controller
        if sc.vmf_backend is None or len(polygon) < 3:
            return None
        preset = ZONE_RULE_PRESETS.get(preset_id, ZONE_RULE_PRESETS["temperate_forest"])
        zid = sc.vmf_backend.overlay.next_zone_id()
        zone = ProceduralZone(
            zone_id=zid,
            polygon=polygon,
            rule_preset=preset.preset_id,
            seed=int(seed),
            density=float(preset.default_density),
            min_spacing_hu=float(preset.default_spacing_hu),
            max_slope_deg=float(preset.default_max_slope_deg),
        )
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

    def upsert_procedural_zone(self, zone: ProceduralZone) -> tuple[SceneObject, ...]:
        return self.scene_controller.upsert_procedural_zone(zone)

    def delete_procedural_zone(self, zone_id: str) -> bool:
        return self.scene_controller.delete_procedural_zone(zone_id)

    def set_enabled_inspection_layers(self, categories: frozenset[str]) -> None:
        self.scene_controller.set_enabled_inspection_layers(categories)

    # ------------------------------------------------------------------ VMF 2: Atmosphere, Audit & Leaks

    def resolved_atmosphere(self) -> ResolvedVmfAtmosphere | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        return resolve_vmf_atmosphere(be)

    def set_world_overrides(self, overrides: VmfWorldOverrides | None) -> bool:
        return self.scene_controller.set_world_overrides(overrides)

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


__all__ = ["VmfEditingService"]
