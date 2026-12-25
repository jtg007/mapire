"""Qt-free scene controller unifying procedural projects and non-destructive VMF scenes (D-160, D-161)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

from core.analysis import SceneAnalysisReport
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
    VmfLeakPointfile,
    VmfOverlayDocument,
    VmfOverlaySceneBackend,
    VmfRegroundResult,
    VmfSelectionRef,
    VmfWorldOverrides,
    apply_prop_optimization_plan,
    apply_rockcliff_skin_fix,
    apply_world_overrides,
    default_entity_metadata_catalog,
    default_sidecar_path,
    describe_vmf_selection_ref,
    reset_object_kv,
    reset_world_overrides,
)
from core.scene.overlay_history import checkpoint_sidecar_path, validate_checkpoint_label
from core.terrain.results import TerrainResult
from source.vmf_scene_io_service import (
    VmfSceneExportResult,
    VmfSceneIoService,
    VmfSceneLoadRequest,
    VmfSceneLoadResult,
    VmfSidecarSaveRequest,
)

from .project_controller import ProjectController
from .scene_controller_vmf_ops import SceneControllerVmfOpsMixin

SceneListener = Callable[[SceneBackend | None], None]


class SceneController(SceneControllerVmfOpsMixin):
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
        self._selected_refs: tuple[VmfSelectionRef, ...] = ()
        self._entity_catalog: EntityMetadataCatalog = default_entity_metadata_catalog()
        self._sidecar_path: Path | None = None
        self._last_saved_revision: int | None = None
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
    def selected_refs(self) -> tuple[VmfSelectionRef, ...]:
        """Single authoritative selection source covering all 7 VMF object types."""
        return self._selected_refs

    @property
    def primary_selected_ref(self) -> VmfSelectionRef | None:
        return self._selected_refs[0] if self._selected_refs else None

    @property
    def selected_object_ids(self) -> tuple[str, ...]:
        """Derived read-only entity-ID view over :attr:`selected_refs`."""
        return tuple(ref.item_id for ref in self._selected_refs if ref.kind == "entity")

    @property
    def selected_object_id(self) -> str | None:
        """Derived primary selected entity ID (``None`` when no entity is selected)."""
        for ref in self._selected_refs:
            if ref.kind == "entity":
                return ref.item_id
        return None

    @property
    def selected_object(self) -> SceneObject | None:
        oid = self.selected_object_id
        if self._vmf_backend is None or oid is None:
            return None
        return self._vmf_backend.objects.get(oid)

    @property
    def selected_objects(self) -> tuple[SceneObject, ...]:
        oids = self.selected_object_ids
        if self._vmf_backend is None or not oids:
            return ()
        out: list[SceneObject] = []
        for oid in oids:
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
    def scene_revision(self) -> int:
        """Monotonic integer revision of the active VMF overlay or procedural project."""
        if self._vmf_backend is not None:
            return int(self._vmf_backend.objects.overlay_revision)
        return int(self._project_controller.state_revision)

    @property
    def last_saved_revision(self) -> int | None:
        """Scene revision recorded at the most recent sidecar save/load (``None`` if never saved)."""
        return self._last_saved_revision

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

    def cancel_overlay_preview(self) -> bool:
        """Discard any active uncommitted VMF live preview and restore the stable baseline."""
        if self._vmf_backend is None or not self._vmf_backend.cancel_overlay_preview():
            return False
        self._prune_selection()
        self._notify()
        return True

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
        return self._vmf_backend is not None and self._vmf_backend.is_dirty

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
        if self._vmf_backend is not None and self._vmf_backend is not loaded.backend:
            self._vmf_backend.quick_unhide_all()
        if loaded.backend.quick_hide_active:
            loaded.backend.quick_unhide_all()
        self._vmf_backend = loaded.backend
        self._analysis_report = loaded.analysis_report
        self._enabled_inspection_layers = frozenset()
        self._selected_refs = ()
        self._last_reground_result = VmfRegroundResult()
        self._entity_catalog = (
            loaded.entity_catalog if loaded.entity_catalog is not None else default_entity_metadata_catalog()
        )
        self._last_export_report = None
        self._active_leak_pointfile = None
        self._sidecar_path = loaded.sidecar_path
        self._last_saved_revision = (
            int(loaded.backend.objects.overlay_revision) if loaded.sidecar_path is not None else None
        )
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
        self._vmf_backend.quick_unhide_all()
        self._vmf_backend = None
        self._analysis_report = None
        self._enabled_inspection_layers = frozenset()
        self._selected_refs = ()
        self._last_reground_result = VmfRegroundResult()
        self._entity_catalog = default_entity_metadata_catalog()
        self._sidecar_path = None
        self._last_saved_revision = None
        self._last_export_report = None
        self._active_leak_pointfile = None
        self._notify()

    def set_enabled_inspection_layers(self, categories: frozenset[str]) -> None:
        self._enabled_inspection_layers = frozenset(categories)
        self._notify()

    # ------------------------------------------------------------------ Wave-2 Overlay Editing

    def _prune_selection(self) -> None:
        if self._vmf_backend is None:
            self._selected_refs = ()
            return
        self._selected_refs = tuple(
            ref
            for ref in self._selected_refs
            if describe_vmf_selection_ref(self._vmf_backend, ref) is not None
        )

    def remap_and_prune_selection_after_rebase(
        self,
        id_map: dict[str, str],
        drop_ids: frozenset[str] = frozenset(),
    ) -> bool:
        """Remap renamed base-entity IDs in :attr:`selected_refs` and prune removed refs."""
        if self._vmf_backend is None:
            changed = bool(self._selected_refs)
            self._selected_refs = ()
            return changed
        updated: list[VmfSelectionRef] = []
        seen: set[VmfSelectionRef] = set()
        for ref in self._selected_refs:
            if ref.kind == "entity":
                if ref.item_id in drop_ids:
                    continue
                mapped_id = id_map.get(ref.item_id, ref.item_id)
                ref = VmfSelectionRef("entity", mapped_id)
            if ref in seen:
                continue
            if describe_vmf_selection_ref(self._vmf_backend, ref) is None:
                continue
            seen.add(ref)
            updated.append(ref)
        new_refs = tuple(updated)
        if new_refs == self._selected_refs:
            return False
        self._selected_refs = new_refs
        self._notify()
        return True

    def select_ref(self, ref: VmfSelectionRef | None) -> VmfSelectionRef | None:
        """Select one unified VMF object reference (or clear selection when ``None``)."""
        if self._vmf_backend is None:
            self._selected_refs = ()
            return None
        if self._vmf_backend.history.has_active_preview:
            self._vmf_backend.commit_overlay_preview()
        if ref is None:
            self._selected_refs = ()
            self._notify()
            return None
        if describe_vmf_selection_ref(self._vmf_backend, ref) is None:
            self._selected_refs = ()
            self._notify()
            return None
        self._selected_refs = (ref,)
        self._notify()
        return ref

    def select_refs(
        self,
        refs: Sequence[VmfSelectionRef],
        *,
        primary_ref: VmfSelectionRef | None = None,
    ) -> tuple[VmfSelectionRef, ...]:
        """Select zero or more unified VMF references across any of the 7 object types."""
        if self._vmf_backend is None:
            self._selected_refs = ()
            return ()
        if self._vmf_backend.history.has_active_preview:
            self._vmf_backend.commit_overlay_preview()
        resolved: list[VmfSelectionRef] = []
        seen: set[VmfSelectionRef] = set()
        for ref in refs:
            if not isinstance(ref, VmfSelectionRef) or not ref.item_id or ref in seen:
                continue
            if describe_vmf_selection_ref(self._vmf_backend, ref) is None:
                continue
            seen.add(ref)
            resolved.append(ref)
        if primary_ref is not None and primary_ref in seen:
            resolved.remove(primary_ref)
            resolved.insert(0, primary_ref)
        self._selected_refs = tuple(resolved)
        self._notify()
        return self._selected_refs

    def toggle_ref_selection(self, ref: VmfSelectionRef) -> tuple[VmfSelectionRef, ...]:
        """Toggle membership of *ref* in :attr:`selected_refs`."""
        if self._vmf_backend is None:
            return ()
        if describe_vmf_selection_ref(self._vmf_backend, ref) is None:
            return self._selected_refs
        cur = list(self._selected_refs)
        if ref in cur:
            cur.remove(ref)
            primary = cur[0] if cur else None
        else:
            cur.insert(0, ref)
            primary = ref
        return self.select_refs(cur, primary_ref=primary)

    def select_object(self, object_id: str | None) -> SceneObject | None:
        if self._vmf_backend is None:
            self._selected_refs = ()
            return None
        if object_id is None:
            self.select_ref(None)
            return None
        ref = self.select_ref(VmfSelectionRef("entity", str(object_id)))
        return self._vmf_backend.objects.get(ref.item_id) if ref is not None else None

    def select_objects(
        self,
        object_ids: Sequence[str],
        *,
        primary_id: str | None = None,
    ) -> tuple[SceneObject, ...]:
        if self._vmf_backend is None:
            self._selected_refs = ()
            return ()
        refs = [VmfSelectionRef("entity", str(raw_id)) for raw_id in object_ids if str(raw_id)]
        prim = VmfSelectionRef("entity", str(primary_id)) if primary_id is not None else None
        self.select_refs(refs, primary_ref=prim)
        return self.selected_objects

    def toggle_object_selection(self, object_id: str) -> tuple[SceneObject, ...]:
        if self._vmf_backend is None:
            return ()
        obj = self._vmf_backend.objects.get(object_id)
        if obj is None:
            return self.selected_objects
        self.toggle_ref_selection(VmfSelectionRef("entity", obj.object_id))
        return self.selected_objects

    def move_object(
        self,
        object_id: str,
        *,
        origin: tuple[float, float, float] | None = None,
        angles: tuple[float, float, float] | None = None,
        ground_snap: bool = False,
        record_history: bool = True,
        sync_light_pitch: bool = False,
    ) -> SceneObject | None:
        if self._vmf_backend is None:
            return None
        updated = self._vmf_backend.move_object(
            object_id,
            origin=origin,
            angles=angles,
            ground_snap=ground_snap,
            record_history=record_history,
            sync_light_pitch=sync_light_pitch,
        )
        if updated is not None:
            self._notify_overlay_mutated()
        return updated

    def set_object_kv(
        self,
        object_id: str,
        values: dict[str, str],
        *,
        record_history: bool = True,
    ) -> SceneObject | None:
        if self._vmf_backend is None:
            return None
        updated = self._vmf_backend.set_object_kv(object_id, values, record_history=record_history)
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

    def set_world_overrides(
        self,
        overrides: VmfWorldOverrides | None,
        *,
        record_history: bool = True,
    ) -> bool:
        if self._vmf_backend is None:
            return False
        prev = self._vmf_backend.overlay
        had_preview = self._vmf_backend.history.has_active_preview
        nxt = apply_world_overrides(self._vmf_backend, overrides, record_history=record_history)
        if nxt != prev or (record_history and had_preview):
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
        self._selected_refs = (VmfSelectionRef("entity", created.object_id),)
        self._notify_overlay_mutated()
        return created

    def upsert_procedural_zone(
        self,
        zone: ProceduralZone,
        *,
        record_history: bool = True,
    ) -> tuple[SceneObject, ...]:
        if self._vmf_backend is None:
            return ()
        objs = self._vmf_backend.upsert_procedural_zone(zone, record_history=record_history)
        self._notify_overlay_mutated()
        return objs

    def delete_procedural_zone(self, zone_id: str) -> bool:
        if self._vmf_backend is None:
            return False
        ok = self._vmf_backend.delete_procedural_zone(zone_id)
        if ok:
            self._notify_overlay_mutated()
        return ok

    def undo_overlay(self) -> bool:
        if self._vmf_backend is None:
            return False
        ok = self._vmf_backend.undo()
        if ok:
            self._vmf_backend.prune_quick_hide()
            self._prune_selection()
            self._notify_overlay_mutated()
        return ok

    def redo_overlay(self) -> bool:
        if self._vmf_backend is None:
            return False
        ok = self._vmf_backend.redo()
        if ok:
            self._vmf_backend.prune_quick_hide()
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
        self._selected_refs = ()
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
        self._vmf_backend.mark_sidecar_saved()
        self._last_saved_revision = int(self._vmf_backend.objects.overlay_revision)
        self._notify()
        return res.saved_path

    def save_checkpoint(
        self,
        *,
        path: str | Path | None = None,
        checkpoint_label: str | None = None,
    ) -> dict[str, object]:
        """Atomically persist the active ``.mapire.json`` overlay plus optional named snapshot."""
        if self._vmf_backend is None:
            raise ValueError("No VMF scene is currently open")
        clean_label = validate_checkpoint_label(checkpoint_label) if checkpoint_label else None
        main_saved = self.save_sidecar(path)
        checkpoint_saved: Path | None = None
        if clean_label is not None:
            snap_target = checkpoint_sidecar_path(main_saved, clean_label)
            snap_res = self._vmf_io_service.save_sidecar(
                VmfSidecarSaveRequest(
                    overlay=self._vmf_backend.overlay,
                    source_vmf_path=Path(self._vmf_backend.base_data.source_vmf_path),
                    target_path=snap_target,
                )
            )
            checkpoint_saved = snap_res.saved_path
        return {
            "ok": True,
            "workflow": "vmf_overlay",
            "overlay_path": str(main_saved),
            "checkpoint_path": str(checkpoint_saved) if checkpoint_saved is not None else None,
            "checkpoint_label": clean_label,
            "scene_revision": self.scene_revision,
            "last_saved_revision": self._last_saved_revision,
            "has_unsaved_changes": bool(self.is_overlay_dirty),
        }

    def load_sidecar(self, path: str | Path) -> OverlayReconciliation:
        if self._vmf_backend is None:
            raise ValueError("No VMF scene is currently open")
        applied = self._vmf_io_service.apply_sidecar(self._vmf_backend, path, reset_history=True)
        self._sidecar_path = applied.sidecar_path
        self._last_saved_revision = int(self._vmf_backend.objects.overlay_revision)
        self._selected_refs = ()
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
