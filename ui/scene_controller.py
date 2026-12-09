"""Qt-free scene controller unifying procedural projects and non-destructive VMF scenes (D-160, D-161)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Mapping, Sequence

from core.analysis import SceneAnalysisReport, analyze_scene
from core.props import PropPlacement
from core.scene import (
    PROCEDURAL_CAPABILITIES,
    EntityMetadataCatalog,
    OverlayReconciliation,
    ProceduralSceneBackend,
    ProceduralZone,
    PropOptimizationPlan,
    SceneBackend,
    SceneCapabilities,
    SceneObject,
    VmfBatchResult,
    VmfLeakPointfile,
    VmfOverlayDocument,
    VmfOverlayRoute,
    VmfOverlaySceneBackend,
    VmfRegroundResult,
    VmfWorldOverrides,
    align_to_surface_normal_batch,
    apply_prop_optimization_plan,
    apply_rockcliff_skin_fix,
    apply_world_overrides,
    commit_displacement_preview_with_reground,
    default_entity_metadata_catalog,
    default_sidecar_path,
    delete_objects,
    duplicate_objects,
    randomize_yaw_batch,
    reset_object_kv,
    reset_world_overrides,
    set_kv_batch,
    snap_to_ground_batch,
    swap_model_batch,
)
from core.terrain.results import TerrainResult
from source.vmf_scene_io_service import (
    VmfSceneExportResult,
    VmfSceneIoService,
    VmfSceneLoadRequest,
    VmfSceneLoadResult,
    VmfSidecarSaveRequest,
)

from .project_controller import ProjectController

SceneListener = Callable[[SceneBackend | None], None]


class SceneController:
    """Owns the active external ``SceneBackend`` (if any) and coordinates with ``ProjectController``."""

    def __init__(
        self,
        project_controller: ProjectController,
        *,
        vmf_io_service: VmfSceneIoService | None = None,
    ) -> None:
        self._project_controller = project_controller
        self._vmf_io_service = vmf_io_service if vmf_io_service is not None else VmfSceneIoService()
        self._vmf_backend: VmfOverlaySceneBackend | None = None
        self._procedural_backend_cache: tuple[
            tuple[int, int, int, tuple[PropPlacement, ...]],
            ProceduralSceneBackend,
        ] | None = None
        self._analysis_report: SceneAnalysisReport | None = None
        self._enabled_inspection_layers: frozenset[str] = frozenset()
        self._selected_object_id: str | None = None
        self._selected_object_ids: tuple[str, ...] = ()
        self._entity_catalog: EntityMetadataCatalog = default_entity_metadata_catalog()
        self._sidecar_path: Path | None = None
        self._last_export_report = None
        self._active_leak_pointfile: VmfLeakPointfile | None = None
        self._last_reground_result: VmfRegroundResult = VmfRegroundResult()
        self._listeners: list[SceneListener] = []

    @property
    def vmf_io_service(self) -> VmfSceneIoService:
        return self._vmf_io_service

    @property
    def project_controller(self) -> ProjectController:
        return self._project_controller

    @property
    def vmf_backend(self) -> VmfOverlaySceneBackend | None:
        return self._vmf_backend

    @property
    def is_external_scene_active(self) -> bool:
        return self._vmf_backend is not None

    @property
    def capabilities(self) -> SceneCapabilities:
        if self._vmf_backend is not None:
            return self._vmf_backend.capabilities
        return PROCEDURAL_CAPABILITIES

    @property
    def analysis_report(self) -> SceneAnalysisReport | None:
        return self._analysis_report

    @property
    def enabled_inspection_layers(self) -> frozenset[str]:
        return self._enabled_inspection_layers

    @property
    def selected_object_id(self) -> str | None:
        return self._selected_object_id

    @property
    def selected_object_ids(self) -> tuple[str, ...]:
        return self._selected_object_ids

    @property
    def selected_object(self) -> SceneObject | None:
        if self._vmf_backend is None or self._selected_object_id is None:
            return None
        return self._vmf_backend.objects.get(self._selected_object_id)

    @property
    def selected_objects(self) -> tuple[SceneObject, ...]:
        if self._vmf_backend is None or not self._selected_object_ids:
            return ()
        out: list[SceneObject] = []
        for oid in self._selected_object_ids:
            obj = self._vmf_backend.objects.get(oid)
            if obj is not None:
                out.append(obj)
        return tuple(out)

    @property
    def entity_catalog(self) -> EntityMetadataCatalog:
        return self._entity_catalog

    @property
    def sidecar_path(self) -> Path | None:
        return self._sidecar_path

    @property
    def last_export_report(self):
        return self._last_export_report

    @property
    def active_leak_pointfile(self) -> VmfLeakPointfile | None:
        return self._active_leak_pointfile

    @property
    def last_reground_result(self) -> VmfRegroundResult:
        return self._last_reground_result

    def notify_vmf_overlay_mutated(self) -> None:
        """Prune stale selections and broadcast a VMF overlay mutation to listeners."""
        self._prune_selection()
        self._notify_overlay_mutated()

    def notify_vmf_view_changed(self) -> None:
        """Broadcast a view-only VMF filter change (e.g. visgroups) without invalidating export state."""
        self._notify()

    def set_active_leak_pointfile(self, pointfile: VmfLeakPointfile | None) -> None:
        self._active_leak_pointfile = pointfile
        self._notify()

    @property
    def can_undo_overlay(self) -> bool:
        return self._vmf_backend is not None and self._vmf_backend.history.can_undo

    @property
    def can_redo_overlay(self) -> bool:
        return self._vmf_backend is not None and self._vmf_backend.history.can_redo

    @property
    def is_overlay_dirty(self) -> bool:
        return self._vmf_backend is not None and self._vmf_backend.history.is_dirty

    def active_backend(self) -> SceneBackend | None:
        """Return the active ``SceneBackend`` (VMF backend or revision-cached procedural adapter)."""
        if self._vmf_backend is not None:
            return self._vmf_backend
        terrain: TerrainResult | None = self._project_controller.terrain_result
        if terrain is None:
            self._procedural_backend_cache = None
            return None
        placements = self._project_controller.prop_placements()
        cache_key = (
            self._project_controller.document_revision,
            self._project_controller.state_revision,
            id(terrain),
            placements,
        )
        if self._procedural_backend_cache is not None and self._procedural_backend_cache[0] == cache_key:
            return self._procedural_backend_cache[1]
        backend = ProceduralSceneBackend(
            self._project_controller.state,
            terrain,
            placements,
            revision=self._project_controller.state_revision,
        )
        self._procedural_backend_cache = (cache_key, backend)
        return backend

    def invalidate_procedural_backend(self) -> None:
        """Drop any cached procedural ``SceneBackend`` snapshot immediately."""
        self._procedural_backend_cache = None

    def subscribe(self, listener: SceneListener) -> None:
        if listener not in self._listeners:
            self._listeners.append(listener)

    def unsubscribe(self, listener: SceneListener) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def _notify(self) -> None:
        for listener in tuple(self._listeners):
            listener(self._vmf_backend)

    def _notify_overlay_mutated(self) -> None:
        """Invalidate export report on overlay changes and notify listeners."""
        self._last_export_report = None
        self._notify()

    # ------------------------------------------------------------------ Lifecycle

    def commit_loaded_vmf_scene(self, loaded: VmfSceneLoadResult) -> VmfSceneLoadResult:
        """Atomically bind a freshly loaded :class:`VmfSceneLoadResult` onto this controller."""
        self._vmf_backend = loaded.backend
        self._analysis_report = loaded.analysis_report
        self._enabled_inspection_layers = frozenset()
        self._selected_object_id = None
        self._selected_object_ids = ()
        self._entity_catalog = (
            loaded.entity_catalog if loaded.entity_catalog is not None else default_entity_metadata_catalog()
        )
        self._last_export_report = None
        self._active_leak_pointfile = None
        self._sidecar_path = loaded.sidecar_path
        self._notify()
        return loaded

    def record_export_report(self, report) -> None:
        """Store the latest non-destructive merge export report on this controller."""
        self._last_export_report = report

    def open_vmf_scene_with_preview(
        self,
        vmf_path: str | Path,
        *,
        game_dir: str | Path | None = None,
        fgd_path: str | Path | None = None,
        bsp_path: str | Path | None = None,
        use_disk_cache: bool = True,
        load_sidecar: bool = True,
        build_preview_package: bool = True,
        max_preview_texture_px: int = 512,
    ) -> VmfSceneLoadResult:
        """Load a read-only VMF via :class:`VmfSceneIoService`, analyze it, and optionally build previews."""
        loaded = self._vmf_io_service.load_scene(
            VmfSceneLoadRequest(
                vmf_path=Path(vmf_path),
                game_dir=Path(game_dir) if game_dir is not None else None,
                fgd_path=Path(fgd_path) if fgd_path is not None else None,
                bsp_path=Path(bsp_path) if bsp_path is not None else None,
                use_disk_cache=use_disk_cache,
                load_sidecar=load_sidecar,
                build_preview_package=build_preview_package,
                max_preview_texture_px=max_preview_texture_px,
            )
        )
        return self.commit_loaded_vmf_scene(loaded)

    def open_vmf_scene(
        self,
        vmf_path: str | Path,
        *,
        game_dir: str | Path | None = None,
        fgd_path: str | Path | None = None,
        bsp_path: str | Path | None = None,
        use_disk_cache: bool = True,
        load_sidecar: bool = True,
    ) -> tuple[VmfOverlaySceneBackend, SceneAnalysisReport]:
        """Load a read-only VMF via ``srctools``, auto-load sibling ``*.mapire.json`` if present, and analyze."""
        loaded = self.open_vmf_scene_with_preview(
            vmf_path,
            game_dir=game_dir,
            fgd_path=fgd_path,
            bsp_path=bsp_path,
            use_disk_cache=use_disk_cache,
            load_sidecar=load_sidecar,
            build_preview_package=False,
        )
        return loaded.backend, loaded.analysis_report

    def close_vmf_scene(self) -> None:
        """Return cleanly to procedural ``.project.json`` mode."""
        if self._vmf_backend is None:
            return
        self._vmf_backend = None
        self._analysis_report = None
        self._enabled_inspection_layers = frozenset()
        self._selected_object_id = None
        self._selected_object_ids = ()
        self._entity_catalog = default_entity_metadata_catalog()
        self._sidecar_path = None
        self._last_export_report = None
        self._active_leak_pointfile = None
        self._notify()

    def set_enabled_inspection_layers(self, categories: frozenset[str]) -> None:
        self._enabled_inspection_layers = frozenset(categories)
        self._notify()

    # ------------------------------------------------------------------ Wave-2 Overlay Editing

    def _prune_selection(self) -> None:
        if self._vmf_backend is None:
            self._selected_object_id = None
            self._selected_object_ids = ()
            return
        kept = tuple(oid for oid in self._selected_object_ids if self._vmf_backend.objects.get(oid) is not None)
        self._selected_object_ids = kept
        if self._selected_object_id not in kept:
            self._selected_object_id = kept[0] if kept else None

    def select_object(self, object_id: str | None) -> SceneObject | None:
        if self._vmf_backend is None:
            self._selected_object_id = None
            self._selected_object_ids = ()
            return None
        if object_id is None:
            self._selected_object_id = None
            self._selected_object_ids = ()
            self._notify()
            return None
        obj = self._vmf_backend.objects.get(object_id)
        self._selected_object_id = obj.object_id if obj is not None else None
        self._selected_object_ids = (obj.object_id,) if obj is not None else ()
        self._notify()
        return obj

    def select_objects(
        self,
        object_ids: Sequence[str],
        *,
        primary_id: str | None = None,
    ) -> tuple[SceneObject, ...]:
        if self._vmf_backend is None:
            self._selected_object_id = None
            self._selected_object_ids = ()
            return ()
        resolved_ids: list[str] = []
        resolved_objs: list[SceneObject] = []
        seen: set[str] = set()
        for raw_id in object_ids:
            oid = str(raw_id)
            if not oid or oid in seen:
                continue
            obj = self._vmf_backend.objects.get(oid)
            if obj is None:
                continue
            seen.add(oid)
            resolved_ids.append(obj.object_id)
            resolved_objs.append(obj)
        self._selected_object_ids = tuple(resolved_ids)
        if primary_id is not None and primary_id in seen:
            self._selected_object_id = primary_id
        else:
            self._selected_object_id = resolved_ids[0] if resolved_ids else None
        self._notify()
        return tuple(resolved_objs)

    def toggle_object_selection(self, object_id: str) -> tuple[SceneObject, ...]:
        if self._vmf_backend is None:
            return ()
        obj = self._vmf_backend.objects.get(object_id)
        if obj is None:
            return self.selected_objects
        cur = list(self._selected_object_ids)
        if obj.object_id in cur:
            cur.remove(obj.object_id)
            primary = cur[-1] if cur else None
        else:
            cur.append(obj.object_id)
            primary = obj.object_id
        return self.select_objects(cur, primary_id=primary)

    def move_object(
        self,
        object_id: str,
        *,
        origin: tuple[float, float, float] | None = None,
        angles: tuple[float, float, float] | None = None,
        ground_snap: bool = False,
        record_history: bool = True,
    ) -> SceneObject | None:
        if self._vmf_backend is None:
            return None
        updated = self._vmf_backend.move_object(
            object_id,
            origin=origin,
            angles=angles,
            ground_snap=ground_snap,
            record_history=record_history,
        )
        if updated is not None:
            self._notify_overlay_mutated()
        return updated

    def set_object_kv(self, object_id: str, values: dict[str, str]) -> SceneObject | None:
        if self._vmf_backend is None:
            return None
        updated = self._vmf_backend.set_object_kv(object_id, values, record_history=True)
        if updated is not None:
            self._notify_overlay_mutated()
        return updated

    def reset_object_kv(self, object_id: str, key: str) -> SceneObject | None:
        if self._vmf_backend is None:
            return None
        updated = reset_object_kv(self._vmf_backend, object_id, key, record_history=True)
        if updated is not None:
            self._notify_overlay_mutated()
        return updated

    def duplicate_objects(
        self,
        object_ids: Sequence[str],
        *,
        offset_xy: tuple[float, float] = (64.0, 64.0),
        ground_snap: bool = True,
    ) -> VmfBatchResult:
        if self._vmf_backend is None:
            return VmfBatchResult(0, (), 0, "No VMF scene is currently open.")
        res = duplicate_objects(
            self._vmf_backend,
            object_ids,
            offset_xy=offset_xy,
            ground_snap=ground_snap,
            record_history=True,
        )
        if res.changed:
            self._selected_object_ids = res.affected_ids
            self._selected_object_id = res.affected_ids[0] if res.affected_ids else None
            self._notify_overlay_mutated()
        return res

    def delete_objects(self, object_ids: Sequence[str]) -> VmfBatchResult:
        if self._vmf_backend is None:
            return VmfBatchResult(0, (), 0, "No VMF scene is currently open.")
        res = delete_objects(self._vmf_backend, object_ids, record_history=True)
        if res.changed:
            self._prune_selection()
            self._notify_overlay_mutated()
        return res

    def set_kv_batch(self, object_ids: Sequence[str], values: Mapping[str, str]) -> VmfBatchResult:
        if self._vmf_backend is None:
            return VmfBatchResult(0, (), 0, "No VMF scene is currently open.")
        res = set_kv_batch(self._vmf_backend, object_ids, values, record_history=True)
        if res.changed:
            self._notify_overlay_mutated()
        return res

    def swap_model_batch(
        self,
        object_ids: Sequence[str],
        new_model: str,
        *,
        skin: int | None = None,
        apply_foliage_flags: bool = False,
    ) -> VmfBatchResult:
        if self._vmf_backend is None:
            return VmfBatchResult(0, (), 0, "No VMF scene is currently open.")
        res = swap_model_batch(
            self._vmf_backend,
            object_ids,
            new_model,
            skin=skin,
            apply_foliage_flags=apply_foliage_flags,
            record_history=True,
        )
        if res.changed:
            self._notify_overlay_mutated()
        return res

    def randomize_yaw_batch(
        self,
        object_ids: Sequence[str],
        *,
        seed: int | None = None,
        step_deg: float = 0.0,
    ) -> VmfBatchResult:
        if self._vmf_backend is None:
            return VmfBatchResult(0, (), 0, "No VMF scene is currently open.")
        res = randomize_yaw_batch(
            self._vmf_backend,
            object_ids,
            seed=seed,
            step_deg=step_deg,
            record_history=True,
        )
        if res.changed:
            self._notify_overlay_mutated()
        return res

    def snap_to_ground_batch(
        self,
        object_ids: Sequence[str],
        *,
        z_offset_hu: float = 0.0,
        preserve_offset: bool = False,
    ) -> VmfBatchResult:
        if self._vmf_backend is None:
            return VmfBatchResult(0, (), 0, "No VMF scene is currently open.")
        res = snap_to_ground_batch(
            self._vmf_backend,
            object_ids,
            z_offset_hu=z_offset_hu,
            preserve_offset=preserve_offset,
            record_history=True,
        )
        if res.changed:
            self._notify_overlay_mutated()
        return res

    def align_to_surface_normal_batch(
        self,
        object_ids: Sequence[str],
        *,
        snap_ground: bool = False,
    ) -> VmfBatchResult:
        if self._vmf_backend is None:
            return VmfBatchResult(0, (), 0, "No VMF scene is currently open.")
        res = align_to_surface_normal_batch(
            self._vmf_backend,
            object_ids,
            snap_ground=snap_ground,
            record_history=True,
        )
        if res.changed:
            self._notify_overlay_mutated()
        return res

    def delete_object(self, object_id: str) -> bool:
        if self._vmf_backend is None:
            return False
        ok = self._vmf_backend.delete_object(object_id, record_history=True)
        if ok:
            self._prune_selection()
            self._notify_overlay_mutated()
        return ok

    def restore_base_object(self, hammer_id: int) -> bool:
        if self._vmf_backend is None:
            return False
        ok = self._vmf_backend.restore_base_object(hammer_id)
        if ok:
            self._notify_overlay_mutated()
        return ok

    def set_world_overrides(self, overrides: VmfWorldOverrides | None) -> bool:
        if self._vmf_backend is None:
            return False
        prev = self._vmf_backend.overlay
        nxt = apply_world_overrides(self._vmf_backend, overrides, record_history=True)
        if nxt != prev:
            self._notify_overlay_mutated()
            return True
        return False

    def reset_world_overrides(self) -> bool:
        if self._vmf_backend is None:
            return False
        prev = self._vmf_backend.overlay
        nxt = reset_world_overrides(self._vmf_backend, record_history=True)
        if nxt != prev:
            self._notify_overlay_mutated()
            return True
        return False

    def apply_prop_optimization_plan(self, plan: PropOptimizationPlan) -> int:
        if self._vmf_backend is None:
            return 0
        count = apply_prop_optimization_plan(self._vmf_backend, plan, record_history=True)
        if count > 0:
            self._notify_overlay_mutated()
        return count

    def apply_rockcliff_skin_fix(self, object_ids: Sequence[str], *, safe_skin: int = 2) -> int:
        if self._vmf_backend is None:
            return 0
        count = apply_rockcliff_skin_fix(self._vmf_backend, object_ids, safe_skin=safe_skin, record_history=True)
        if count > 0:
            self._notify_overlay_mutated()
        return count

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
        if self._vmf_backend is None:
            return None
        created = self._vmf_backend.add_entity(
            classname,
            origin,
            angles=angles,
            model=model,
            keyvalues=keyvalues,
            kind=kind,
            ground_snap=ground_snap,
            z_offset_hu=z_offset_hu,
        )
        self._selected_object_id = created.object_id
        self._selected_object_ids = (created.object_id,)
        self._notify_overlay_mutated()
        return created

    def upsert_procedural_zone(self, zone: ProceduralZone) -> tuple[SceneObject, ...]:
        if self._vmf_backend is None:
            return ()
        objs = self._vmf_backend.upsert_procedural_zone(zone)
        self._notify_overlay_mutated()
        return objs

    def delete_procedural_zone(self, zone_id: str) -> bool:
        if self._vmf_backend is None:
            return False
        ok = self._vmf_backend.delete_procedural_zone(zone_id)
        if ok:
            self._notify_overlay_mutated()
        return ok

    # ------------------------------------------------------------------ Wave-3 Displacement & Gameplay Tools

    def preview_vmf_displacement_brush(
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
        if self._vmf_backend is None:
            return False
        return self._vmf_backend.preview_displacement_brush(
            mode, x, y, radius_hu=radius_hu, strength=strength, target_z=target_z, falloff=falloff,
        )

    def commit_vmf_displacement_preview(self, *, reground_objects: bool = True) -> bool:
        if self._vmf_backend is None:
            return False
        ok, res = commit_displacement_preview_with_reground(
            self._vmf_backend, reground_objects=reground_objects
        )
        self._last_reground_result = res
        if ok:
            self._notify_overlay_mutated()
        return ok

    def cancel_vmf_displacement_preview(self) -> None:
        if self._vmf_backend is not None:
            self._vmf_backend.cancel_displacement_preview()

    def apply_vmf_displacement_stroke(
        self,
        mode: str,
        points: tuple[tuple[float, float], ...],
        *,
        radius_hu: float,
        strength: float,
        target_z: float | None = None,
        falloff: str = "soft",
        reground_objects: bool = True,
    ) -> bool:
        if self._vmf_backend is None:
            return False
        if not self._vmf_backend.displacement_engine.apply_stroke_points(
            mode, points, radius_hu=radius_hu, strength=strength, target_z=target_z, falloff=falloff,
        ):
            return False
        return self.commit_vmf_displacement_preview(reground_objects=reground_objects)

    def clear_vmf_displacement_deltas(self) -> bool:
        if self._vmf_backend is None:
            return False
        ok = self._vmf_backend.clear_displacement_deltas()
        if ok:
            self._notify_overlay_mutated()
        return ok

    def add_vmf_block_volume_box(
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
        if self._vmf_backend is None:
            return None
        created = self._vmf_backend.add_block_volume_box(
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
        self._notify_overlay_mutated()
        return created

    def add_vmf_block_volume_polygon(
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
        if self._vmf_backend is None or len(points_xy) < 3:
            return None
        created = self._vmf_backend.add_block_volume_polygon(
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
        self._notify_overlay_mutated()
        return created

    def add_vmf_block_volumes(
        self,
        specs: tuple[tuple[tuple[float, float, float], tuple[float, float, float], str, str], ...],
    ):
        if self._vmf_backend is None or not specs:
            return ()
        created = self._vmf_backend.add_block_volumes(specs)
        if created:
            self._notify_overlay_mutated()
        return created

    def remove_vmf_block_volumes_at(
        self,
        x: float,
        y: float,
        *,
        radius_hu: float = 0.0,
        z: float | None = None,
    ) -> int:
        if self._vmf_backend is None:
            return 0
        removed = self._vmf_backend.remove_block_volumes_at(x, y, radius_hu=radius_hu, z=z)
        if removed > 0:
            self._notify_overlay_mutated()
        return removed

    def clear_vmf_block_volumes(self) -> int:
        if self._vmf_backend is None:
            return 0
        removed = self._vmf_backend.clear_block_volumes()
        if removed > 0:
            self._notify_overlay_mutated()
        return removed

    def apply_vmf_auto_slope_alpha(
        self,
        *,
        slope_start_deg: float = 22.0,
        slope_full_deg: float = 42.0,
        min_z_hu: float | None = None,
        max_z_hu: float | None = None,
        invert: bool = False,
    ) -> int:
        if self._vmf_backend is None:
            return 0
        count = self._vmf_backend.apply_auto_slope_alpha(
            slope_start_deg=slope_start_deg,
            slope_full_deg=slope_full_deg,
            min_z_hu=min_z_hu,
            max_z_hu=max_z_hu,
            invert=invert,
        )
        if count > 0:
            self._notify_overlay_mutated()
        return count

    def add_vmf_overlay_route(
        self,
        points: tuple[tuple[float, float], ...],
        *,
        width_hu: float = 512.0,
        add_decal: bool = True,
        paint_blend_alpha: bool = True,
    ) -> VmfOverlayRoute | None:
        if self._vmf_backend is None:
            return None
        route = self._vmf_backend.add_overlay_route(
            points,
            width_hu=width_hu,
            add_decal=add_decal,
            paint_blend_alpha=paint_blend_alpha,
        )
        self._notify_overlay_mutated()
        return route

    def place_vmf_commander(
        self,
        faction: str,
        x: float,
        y: float,
        *,
        z: float | None = None,
    ) -> SceneObject | None:
        if self._vmf_backend is None:
            return None
        obj = self._vmf_backend.place_faction_commander(faction, x, y, z=z)
        self._selected_object_id = obj.object_id
        self._selected_object_ids = (obj.object_id,)
        self._notify_overlay_mutated()
        return obj

    def add_vmf_resource_node(
        self,
        x: float,
        y: float,
        *,
        z: float | None = None,
    ) -> tuple[SceneObject, SceneObject] | None:
        if self._vmf_backend is None:
            return None
        pair = self._vmf_backend.add_resource_node(x, y, z=z)
        self._selected_object_id = pair[1].object_id
        self._selected_object_ids = (pair[1].object_id,)
        self._notify_overlay_mutated()
        return pair

    def undo_overlay(self) -> bool:
        if self._vmf_backend is None:
            return False
        ok = self._vmf_backend.undo()
        if ok:
            self._prune_selection()
            self._notify_overlay_mutated()
        return ok

    def redo_overlay(self) -> bool:
        if self._vmf_backend is None:
            return False
        ok = self._vmf_backend.redo()
        if ok:
            self._prune_selection()
            self._notify_overlay_mutated()
        return ok

    def reset_overlay(self) -> OverlayReconciliation | None:
        """Reset all overlay edits back to the untouched base VMF with a clean history stack."""
        if self._vmf_backend is None:
            return None
        base = self._vmf_backend.base_data
        clean_doc = VmfOverlayDocument(
            source_vmf=Path(base.source_vmf_path).name,
            source_vmf_sha256=base.source_vmf_sha256,
        )
        recon = self._vmf_backend.replace_overlay(clean_doc, reset_history=True)
        self._selected_object_id = None
        self._selected_object_ids = ()
        self._notify_overlay_mutated()
        return recon

    # ------------------------------------------------------------------ Sidecar & Merge Export

    def save_sidecar(self, path: str | Path | None = None) -> Path:
        if self._vmf_backend is None:
            raise ValueError("No VMF scene is currently open")
        target = Path(path) if path is not None else (
            self._sidecar_path or default_sidecar_path(self._vmf_backend.base_data.source_vmf_path)
        )
        res = self._vmf_io_service.save_sidecar(
            VmfSidecarSaveRequest(
                overlay=self._vmf_backend.overlay,
                source_vmf_path=Path(self._vmf_backend.base_data.source_vmf_path),
                target_path=target,
            )
        )
        self._sidecar_path = res.saved_path
        self._vmf_backend.history.mark_saved()
        self._notify()
        return res.saved_path

    def load_sidecar(self, path: str | Path) -> OverlayReconciliation:
        if self._vmf_backend is None:
            raise ValueError("No VMF scene is currently open")
        applied = self._vmf_io_service.apply_sidecar(self._vmf_backend, path, reset_history=True)
        self._sidecar_path = applied.sidecar_path
        self._selected_object_id = None
        self._selected_object_ids = ()
        self._notify_overlay_mutated()
        return applied.reconciliation

    def export_vmf_scene_result(self, output_path: str | Path | None = None) -> VmfSceneExportResult:
        """Deterministically merge overlay + procedural zones and return the typed export result DTO."""
        if self._vmf_backend is None:
            raise ValueError("No VMF scene is currently open")
        result = self._vmf_io_service.export_backend(self._vmf_backend, output_path)
        self._last_export_report = result.report
        return result

    def export_vmf_scene(self, output_path: str | Path | None = None) -> Path:
        """Deterministically merge overlay + procedural zones and export to a new VMF file."""
        return self.export_vmf_scene_result(output_path).output_path


__all__ = ["SceneController"]
