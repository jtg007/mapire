"""Read-only base cache + fast overlay-layered ``SceneBackend`` for loaded Source VMFs (D-160, D-161).

Pure Python + NumPy only: receives already-parsed immutable geometry, anchors,
objects, inspection volumes, and warnings from ``source/vmf_scene/loader.py``.

Performance invariant:
- Base geometry (``TriangleBVH``, ``primary_heightfield``) and base objects
  (``LayeredObjectStore._base_index``) are compiled ONCE on VMF load and NEVER
  rebuilt during interactive overlay edits.
- Applying an entity move/rotate/delete/KV edit is ``O(overlay_size)`` and reuses
  cached procedural-zone outputs unless a zone's parameters actually changed.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from ..block_zones import CLIP_MATERIAL_ALL, VmfBlockVolume
from ..convex_brush import ConvexBrush
from ..map_zones import DEFAULT_HURT_DAMAGE, MapZoneKind
from .bvh_composite import CompositeBVH, displacement_z_deltas_changed
from .interfaces import (
    InspectionVolume, SceneAnchors, SceneCapabilities,
    SceneObject, SceneWarning, TriangleMeshData,
)
from .overlay import (
    AddedEntity, OverlayConflict, OverlayHistory, OverlayReconciliation,
    ProceduralZone, VmfCameraBookmark, VmfOverlayDocument,
    reconcile_overlay_with_base,
)
from .overlay_history import OverlaySidecarMetadata
from .procedural_zones import ZoneModelResolver
from .vmf_backend_ops import (
    VmfBackendWave3OpsMixin,
    build_move_object_overlay, build_set_object_kv_overlay,
    compute_analysis_anchors, rebuild_surface_from_displacements,
)
from .vmf_balance_audit import VmfMirrorAxis
from .vmf_displacements import VmfDisplacementEngine
from .vmf_effective_bounds import (
    rebuild_surface_for_convex_brushes,
    rebuild_surface_for_mprefabs,
    sync_effective_surface_bounds,
)
from .vmf_materials import FaceMaterialOverride, apply_face_material_overrides_to_mesh
from .vmf_overlay_domains import (
    OverlayChangeMask,
    OverlayDomainRevisions,
    OverlayDomainTracker,
    added_entity_to_scene_object as _added_entity_to_scene_object,
    compile_manual_overlay_objects,
    evaluate_overlay_procedural_zones,
)
from .vmf_prefabs import commander_ground_clearance_hu
from .vmf_quick_hide import (
    VmfQuickHideState, build_solid_side_lookup,
    quick_hide_apply_hide, quick_hide_apply_isolate,
    quick_hide_remap_object_ids, quick_hide_unhide_all,
)
from .vmf_visibility import (
    compute_effective_hidden_side_ids,
    compute_effective_isolated_side_ids,
    compute_filtered_display_mesh,
    compute_hidden_object_ids,
    compute_valid_mesh_side_ids,
    compute_vmf_inspection_volumes,
    filter_visible_inspection_volumes,
    prune_backend_quick_hide_state,
)
from .vmf_rebase import sync_entity_fingerprints_for_overlay
from .vmf_routes import VmfOverlayRoute
from .vmf_world_brush_thaw import (
    BaseVmfSolidSnapshot,
    compute_replaced_side_ids,
    index_base_solids_lookup,
    rebuild_surface_for_replaced_solids,
    sync_replaced_solid_fingerprints,
)
from .vmf_surface_store import (
    LayeredObjectStore, MeshSurfaceQuery, VMF_WAVE1_CAPABILITIES, VMF_WAVE2_CAPABILITIES,
    VMF_WAVE3_CAPABILITIES, VMF_WAVE4_CAPABILITIES, VmfBaseSceneData, VmfLoadStats,
)


class VmfOverlaySceneBackend(VmfBackendWave3OpsMixin):
    """``SceneBackend`` backed by a compiled read-only VMF base + non-destructive overlay layer."""

    def __init__(
        self,
        base: VmfBaseSceneData,
        *,
        capabilities: SceneCapabilities = VMF_WAVE4_CAPABILITIES,
        initial_overlay: VmfOverlayDocument | None = None,
        zone_model_resolver: ZoneModelResolver | None = None,
    ) -> None:
        self._base = base
        self._capabilities = capabilities
        self._disp_engine = VmfDisplacementEngine(base.mesh, base.displacement_patches)
        self._applied_disp_deltas: tuple[dict[str, object], ...] = ()
        self._applied_face_mat_overrides: tuple[FaceMaterialOverride, ...] = ()
        self._applied_convex_brushes: tuple[ConvexBrush, ...] = ()
        self._applied_brush_entities: tuple[Any, ...] = ()
        self._applied_mprefabs: tuple[Any, ...] = ()
        self._applied_replaced_solid_ids: tuple[int, ...] = ()
        self._replaced_side_ids: frozenset[int] = frozenset()
        self._base_solids_by_id, self._side_to_base_solid_id, self._solid_id_to_side_ids = index_base_solids_lookup(base)
        self._live_disp_revision: int = 0
        self._material_revision: int = 0
        self._convex_brush_revision: int = 0
        self._hidden_visgroup_ids: frozenset[int] = frozenset()
        self._isolated_visgroup_id: int | None = None
        self._visgroup_revision: int = 0
        self._domain_tracker = OverlayDomainTracker()
        self._side_to_solid_sides: dict[int, frozenset[int]] = build_solid_side_lookup(base.solid_side_groups)
        self._quick_hide: VmfQuickHideState = VmfQuickHideState()
        self._valid_side_ids_cache: tuple[int, frozenset[int]] | None = None
        bvh = base.bvh if base.bvh is not None else CompositeBVH.from_mesh(base.mesh)
        self._base_has_mesh: bool = bool(base.mesh is not None and int(base.mesh.triangle_count) > 0)
        self._base_full_static_bvh = bvh.static_bvh if isinstance(bvh, CompositeBVH) else bvh
        self._surface = MeshSurfaceQuery(bvh, base.bounds, base.primary_heightfield, revision=1)
        self._objects = LayeredObjectStore(base.objects, base_revision=1, overlay_revision=0)
        self._base_by_hammer_id: dict[int, SceneObject] = {
            obj.hammer_id: obj for obj in base.objects if obj.hammer_id is not None
        }
        self._base_hammer_ids: frozenset[int] = frozenset(self._base_by_hammer_id.keys())
        self._zone_model_resolver = zone_model_resolver
        self._zone_cache: dict[ProceduralZone, tuple[SceneObject, ...]] = {}
        self._procedural_objects: tuple[SceneObject, ...] = ()

        vmf_name = Path(base.source_vmf_path).name if base.source_vmf_path else f"{base.scene_name}.vmf"
        empty_doc = VmfOverlayDocument(
            source_vmf=vmf_name,
            source_vmf_sha256=base.source_vmf_sha256,
        )
        start_doc = initial_overlay if initial_overlay is not None else empty_doc
        self._sidecar_meta = OverlaySidecarMetadata(start_doc.camera_bookmarks, start_doc.mirror_axis)
        hist_init = replace(start_doc, camera_bookmarks=(), mirror_axis=None) if (start_doc.camera_bookmarks or start_doc.mirror_axis is not None) else start_doc
        self._history = OverlayHistory(hist_init)
        self._reconciliation = OverlayReconciliation(
            sha256_matches=True,
            expected_sha256=base.source_vmf_sha256,
            actual_sha256=base.source_vmf_sha256,
            conflicts=(),
            warnings=(),
            applied_override_count=0,
        )
        self._compile_overlay(start_doc)

    @property
    def displacement_engine(self) -> VmfDisplacementEngine: return self._disp_engine

    @property
    def effective_bounds(self):
        """Authoritative live playable ``SceneBounds`` (Single Source of Truth)."""
        return self._surface.bounds

    @property
    def displacement_revision(self) -> int: return self._live_disp_revision

    @property
    def material_revision(self) -> int: return self._material_revision

    @property
    def convex_brush_revision(self) -> int: return self._convex_brush_revision

    @property
    def hidden_visgroup_ids(self) -> frozenset[int]: return self._hidden_visgroup_ids

    @property
    def isolated_visgroup_id(self) -> int | None: return self._isolated_visgroup_id

    @property
    def visgroup_revision(self) -> int: return self._visgroup_revision

    @property
    def solid_visibility_revision(self) -> int: return self._domain_tracker.solid_visibility_revision

    @property
    def has_active_solid_vis_filter(self) -> bool: return self._domain_tracker.has_active_solid_vis_filter

    @property
    def last_overlay_change_mask(self) -> OverlayChangeMask:
        return self._domain_tracker.last_mask

    @property
    def overlay_domain_revisions(self) -> OverlayDomainRevisions:
        return self._domain_tracker.revisions

    @property
    def visgroup_filter_active(self) -> bool:
        return bool(self._hidden_visgroup_ids or self._isolated_visgroup_id is not None)

    @property
    def quick_hide_state(self) -> VmfQuickHideState:
        return self._quick_hide

    @property
    def quick_hide_active(self) -> bool:
        return self._quick_hide.is_active

    def solid_side_ids_for_side(self, side_id: int) -> frozenset[int]:
        sid = int(side_id)
        if sid < 0:
            return frozenset()
        return self._side_to_solid_sides.get(sid, frozenset((sid,)))

    def replaced_side_ids(self) -> frozenset[int]: return self._replaced_side_ids

    def base_solid_by_id(self, solid_id: int) -> BaseVmfSolidSnapshot | None:
        return self._base_solids_by_id.get(int(solid_id))

    def base_solid_for_side_id(self, side_id: int) -> BaseVmfSolidSnapshot | None:
        sid = self._side_to_base_solid_id.get(int(side_id))
        return self._base_solids_by_id.get(sid) if sid is not None else None

    def effective_hidden_side_ids(self) -> frozenset[int]:
        return compute_effective_hidden_side_ids(
            self._base.visgroups,
            hidden_visgroup_ids=self._hidden_visgroup_ids,
            isolated_visgroup_id=self._isolated_visgroup_id,
            quick_hide=self._quick_hide,
            replaced_side_ids=self._replaced_side_ids,
        )

    def effective_isolated_side_ids(self) -> frozenset[int] | None:
        return compute_effective_isolated_side_ids(
            self._base.visgroups,
            hidden_visgroup_ids=self._hidden_visgroup_ids,
            isolated_visgroup_id=self._isolated_visgroup_id,
            quick_hide=self._quick_hide,
            replaced_side_ids=self._replaced_side_ids,
        )

    def _compute_display_mesh(
        self, base_mesh: TriangleMeshData, face_mat_overrides: tuple[FaceMaterialOverride, ...]
    ) -> TriangleMeshData | None:
        return compute_filtered_display_mesh(
            base_mesh,
            face_mat_overrides,
            visgroups=self._base.visgroups,
            hidden_visgroup_ids=self._hidden_visgroup_ids,
            isolated_visgroup_id=self._isolated_visgroup_id,
            quick_hide=self._quick_hide,
            replaced_side_ids=self._replaced_side_ids,
        )

    def _sync_solid_visibility_mesh(self) -> None:
        if self._domain_tracker.record_solid_visibility(
            self.effective_hidden_side_ids(), self.effective_isolated_side_ids()
        ):
            self._surface = self._surface.with_display_mesh(
                self._compute_display_mesh(self._surface.bvh.mesh, self._applied_face_mat_overrides)
            )

    def _apply_quick_hide_state(self, new_state: VmfQuickHideState) -> bool:
        if new_state == self._quick_hide:
            return False
        self._quick_hide = new_state
        self._visgroup_revision += 1
        self._sync_solid_visibility_mesh()
        return True

    def quick_hide(self, *, object_ids: Sequence[str] = (), side_ids: Sequence[int] = (), refs: Sequence[Any] = ()) -> bool:
        return self._apply_quick_hide_state(
            quick_hide_apply_hide(self._quick_hide, object_ids=object_ids, side_ids=side_ids, refs=refs, side_to_solid_sides=self._side_to_solid_sides)
        )

    def quick_isolate(self, *, object_ids: Sequence[str] = (), side_ids: Sequence[int] = (), refs: Sequence[Any] = ()) -> bool:
        return self._apply_quick_hide_state(
            quick_hide_apply_isolate(self._quick_hide, object_ids=object_ids, side_ids=side_ids, refs=refs, side_to_solid_sides=self._side_to_solid_sides)
        )

    def quick_unhide_all(self) -> bool:
        return self._apply_quick_hide_state(quick_hide_unhide_all())

    def _valid_mesh_side_ids(self) -> frozenset[int]:
        valid, self._valid_side_ids_cache = compute_valid_mesh_side_ids(
            self._surface.bvh, self._valid_side_ids_cache
        )
        return valid

    def _prune_quick_hide_state(self, state: VmfQuickHideState) -> VmfQuickHideState:
        valid_sides = self._valid_mesh_side_ids() if (state.hidden_side_ids or state.isolated_side_ids) else None
        return prune_backend_quick_hide_state(self, state, valid_sides=valid_sides)

    def prune_quick_hide(self) -> bool:
        """Remove Quick-Hide references to non-existent entity/non-entity/solid IDs."""
        return self._apply_quick_hide_state(self._prune_quick_hide_state(self._quick_hide)) if self._quick_hide.is_active else False

    def remap_quick_hide_after_rebase(self, id_map: dict[str, str], drop_ids: frozenset[str] = frozenset()) -> bool:
        """Remap or drop Quick-Hide entity IDs after Hammer++ Smart-Rebase."""
        if not self._quick_hide.is_active:
            return False
        return self._apply_quick_hide_state(self._prune_quick_hide_state(quick_hide_remap_object_ids(self._quick_hide, id_map, drop_ids)))

    def set_visgroup_filter(self, *, hidden_ids: Sequence[int] | frozenset[int] | set[int] = (), isolated_id: int | None = None) -> bool:
        norm_hidden = frozenset(int(v) for v in hidden_ids)
        norm_iso = int(isolated_id) if isolated_id is not None else None
        if norm_hidden == self._hidden_visgroup_ids and norm_iso == self._isolated_visgroup_id:
            return False
        self._hidden_visgroup_ids = norm_hidden
        self._isolated_visgroup_id = norm_iso
        self._visgroup_revision += 1
        self._sync_solid_visibility_mesh()
        return True

    def reset_visgroup_filter(self) -> bool:
        return self.set_visgroup_filter(hidden_ids=(), isolated_id=None)

    def visgroup_hidden_object_ids(self) -> frozenset[str]:
        return compute_hidden_object_ids(
            self._objects.active_objects(),
            visgroups=self._base.visgroups,
            hidden_visgroup_ids=self._hidden_visgroup_ids,
            isolated_visgroup_id=self._isolated_visgroup_id,
            quick_hide=self._quick_hide,
        )

    def visible_inspection_volumes(self) -> tuple[InspectionVolume, ...]:
        return filter_visible_inspection_volumes(
            self.inspection_volumes(),
            visgroups=self._base.visgroups,
            hidden_visgroup_ids=self._hidden_visgroup_ids,
            isolated_visgroup_id=self._isolated_visgroup_id,
        )

    @property
    def base_data(self) -> VmfBaseSceneData:
        return self._base

    @property
    def scene_name(self) -> str:
        return self._base.scene_name

    @property
    def capabilities(self) -> SceneCapabilities:
        return self._capabilities

    @property
    def surface(self) -> MeshSurfaceQuery:
        return self._surface

    @property
    def objects(self) -> LayeredObjectStore:
        return self._objects

    @property
    def overlay(self) -> VmfOverlayDocument:
        return self._sidecar_meta.attach_to(self._history.current)

    @property
    def camera_bookmarks(self) -> tuple[VmfCameraBookmark, ...]:
        return self._sidecar_meta.camera_bookmarks

    @property
    def mirror_axis(self) -> VmfMirrorAxis:
        return self._sidecar_meta.mirror_axis

    def set_mirror_axis(self, axis: VmfMirrorAxis | None) -> VmfMirrorAxis:
        return self._sidecar_meta.set_mirror_axis(axis)

    @property
    def is_sidecar_metadata_dirty(self) -> bool:
        return self._sidecar_meta.is_dirty

    @property
    def is_dirty(self) -> bool:
        return self._history.is_dirty or self._sidecar_meta.is_dirty

    def mark_sidecar_saved(self) -> None:
        self._history.mark_saved()
        self._sidecar_meta.mark_saved()

    def set_camera_bookmark(self, bookmark: VmfCameraBookmark) -> tuple[VmfCameraBookmark, ...]:
        return self._sidecar_meta.set_camera_bookmark(bookmark)

    def remove_camera_bookmark(self, slot: int) -> bool:
        return self._sidecar_meta.remove_camera_bookmark(slot)

    @property
    def history(self) -> OverlayHistory:
        return self._history

    @property
    def reconciliation(self) -> OverlayReconciliation:
        return self._reconciliation

    @property
    def conflicts(self) -> tuple[OverlayConflict, ...]:
        return self._reconciliation.conflicts

    def analysis_anchors(self) -> SceneAnchors:
        return compute_analysis_anchors(self._objects.active_objects(), self._base.anchors)

    def inspection_volumes(self) -> tuple[InspectionVolume, ...]:
        return compute_vmf_inspection_volumes(self._base.inspection_volumes, self.overlay)

    def load_warnings(self) -> tuple[SceneWarning, ...]:
        return self._base.warnings + self._reconciliation.warnings

    def evaluated_procedural_objects(self) -> tuple[SceneObject, ...]:
        return self._procedural_objects

    def base_object_by_hammer_id(self, hammer_id: int) -> SceneObject | None:
        return self._base_by_hammer_id.get(int(hammer_id))

    # ------------------------------------------------------------------ Overlay compilation (O(overlay_size))

    def _rebuild_surface_from_displacements(
        self, face_mat_overrides: tuple[FaceMaterialOverride, ...] = (), *,
        changed_xy_aabb: tuple[float, float, float, float] | None = None, z_changed: bool = True,
    ) -> None:
        mesh = self._disp_engine.current_mesh()
        self._surface = rebuild_surface_from_displacements(
            self._surface, mesh=mesh, base_bounds=self._surface.bounds,
            display_mesh=self._compute_display_mesh(mesh, face_mat_overrides),
            changed_xy_aabb=changed_xy_aabb, z_changed=z_changed,
        )
        if z_changed:
            self._zone_cache.clear()
        self._live_disp_revision += 1

    def _compile_overlay(self, doc: VmfOverlayDocument) -> None:
        self._domain_tracker.record_overlay(doc, self._base_by_hammer_id)
        geom_changed = False
        brush_hf_refreshed = False

        disp_changed = doc.displacement_deltas != self._applied_disp_deltas
        mat_changed = doc.face_material_overrides != self._applied_face_mat_overrides
        if disp_changed:
            z_changed = displacement_z_deltas_changed(self._applied_disp_deltas, doc.displacement_deltas)
            self._disp_engine.load_overlay_deltas(doc.displacement_deltas)
            self._applied_disp_deltas = doc.displacement_deltas
            self._applied_face_mat_overrides = doc.face_material_overrides
            self._rebuild_surface_from_displacements(doc.face_material_overrides, z_changed=z_changed)
            geom_changed = True
            if mat_changed:
                self._material_revision += 1
        elif mat_changed:
            self._applied_face_mat_overrides = doc.face_material_overrides
            self._surface = self._surface.with_display_mesh(
                self._compute_display_mesh(self._surface.bvh.mesh, doc.face_material_overrides)
            )
            self._material_revision += 1

        if doc.replaced_world_solid_ids != self._applied_replaced_solid_ids:
            self._applied_replaced_solid_ids = doc.replaced_world_solid_ids
            self._replaced_side_ids = compute_replaced_side_ids(doc.replaced_world_solid_ids, self._solid_id_to_side_ids)
            self._surface = rebuild_surface_for_replaced_solids(
                self._surface, base_full_static_bvh=self._base_full_static_bvh, replaced_side_ids=self._replaced_side_ids,
                base_bounds=self._surface.bounds,
                display_mesh=self._compute_display_mesh(self._surface.bvh.mesh, doc.face_material_overrides),
            )
            self._visgroup_revision += 1
            self._zone_cache.clear()
            self._sync_solid_visibility_mesh()
            geom_changed = True

        if doc.convex_brushes != self._applied_convex_brushes or doc.brush_entities != self._applied_brush_entities:
            self._applied_convex_brushes, self._applied_brush_entities = doc.convex_brushes, doc.brush_entities
            self._surface, brush_hf_refreshed = rebuild_surface_for_convex_brushes(self._surface, self._base, doc, base_has_mesh=self._base_has_mesh)
            self._zone_cache.clear()
            self._convex_brush_revision += 1
            geom_changed = True
        cur_mps = doc.mprefab_instances()
        if cur_mps != self._applied_mprefabs:
            self._applied_mprefabs = cur_mps
            self._surface = rebuild_surface_for_mprefabs(self._surface, doc)
            geom_changed = True

        self._reconciliation = reconcile_overlay_with_base(
            doc,
            base_sha256=self._base.source_vmf_sha256,
            base_hammer_ids=self._base_hammer_ids,
            base_solid_ids=frozenset(self._base_solids_by_id.keys()) if self._base_solids_by_id else None,
        )

        overlay_objs, hidden_base_ids = compile_manual_overlay_objects(doc, self._base_by_hammer_id)
        hidden_frozen = frozenset(hidden_base_ids)
        proc_all = evaluate_overlay_procedural_zones(
            doc,
            surface=self._surface,
            objects_store=self._objects,
            manual_overlay_objs=overlay_objs,
            hidden_base_ids=hidden_frozen,
            zone_cache=self._zone_cache,
            zone_model_resolver=self._zone_model_resolver,
            base_inspection_volumes=self._base.inspection_volumes,
        )
        self._procedural_objects = proc_all
        if proc_all:
            overlay_objs.extend(proc_all)
        self._objects = self._objects.with_overlay(tuple(overlay_objs), hidden_frozen)
        self._surface = sync_effective_surface_bounds(
            self._surface, self._base, doc,
            active_objects=self._objects.active_objects(),
            geometry_changed=(geom_changed and not brush_hf_refreshed),
            base_has_mesh=self._base_has_mesh,
        )
        if self._quick_hide.is_active:
            self.prune_quick_hide()

    # ------------------------------------------------------------------ High-level Wave-2 mutations

    def replace_overlay(self, doc: VmfOverlayDocument, *, reset_history: bool = True) -> OverlayReconciliation:
        """Load or replace the active overlay document (e.g. from ``*.mapire.json``)."""
        self._sidecar_meta.reset(doc.camera_bookmarks, doc.mirror_axis, mark_saved=bool(reset_history))
        hist_doc = replace(doc, camera_bookmarks=(), mirror_axis=None) if (doc.camera_bookmarks or doc.mirror_axis is not None) else doc
        if reset_history:
            self._history = OverlayHistory(hist_doc)
            if self._quick_hide.is_active:
                self._apply_quick_hide_state(quick_hide_unhide_all())
        else:
            self._history.push(hist_doc)
        self._zone_cache.clear()
        self._compile_overlay(self._history.current)
        return self._reconciliation

    def apply_overlay(self, doc: VmfOverlayDocument, *, record_history: bool = True, preview_key: str | None = None) -> None:
        """Apply a new immutable overlay snapshot without rebuilding base geometry or base spatial index."""
        doc = replace(doc, camera_bookmarks=(), mirror_axis=None) if (doc.camera_bookmarks or doc.mirror_axis is not None) else doc
        doc = sync_entity_fingerprints_for_overlay(doc, self._base_by_hammer_id)
        doc = sync_replaced_solid_fingerprints(doc, self._base_solids_by_id)
        if record_history:
            self._history.commit(doc, transaction_key=preview_key)
        else:
            self._history.preview(doc, transaction_key=preview_key)
        self._compile_overlay(self._history.current)

    def commit_overlay_preview(self) -> bool:
        """Finalize any uncommitted live-preview overlay edit into one atomic undo step."""
        if not self._history.has_active_preview:
            return False
        before_rev = self._history.current_rev
        self._history.commit()
        self._compile_overlay(self._history.current)
        return self._history.current_rev != before_rev

    def cancel_overlay_preview(self) -> bool:
        """Discard any uncommitted live-preview overlay edit and recompile back to the stable baseline."""
        if self._history.cancel_preview() is None:
            return False
        self._compile_overlay(self._history.current)
        return True

    def rewrite_overlay_snapshots(self, transform: Callable[[VmfOverlayDocument], VmfOverlayDocument]) -> bool:
        """Update all retained overlay snapshots in-place without pushing an undo step."""
        if not self._history.rewrite_snapshots(transform):
            return False
        self._sidecar_meta.mark_external_dirty()
        self._compile_overlay(self._history.current)
        return True

    def move_object(
        self,
        object_id: str,
        *,
        origin: tuple[float, float, float] | None = None,
        angles: tuple[float, float, float] | None = None,
        ground_snap: bool = False,
        record_history: bool = True, sync_light_pitch: bool = False,
    ) -> SceneObject | None:
        """Move and/or rotate an existing base entity or overlay-added entity."""
        cur = self._objects.get(object_id)
        if cur is None or cur.locked or cur.origin_layer == "procedural_zone":
            return None
        nxt = build_move_object_overlay(
            self.overlay, cur, self._base_by_hammer_id, self._surface,
            origin=origin, angles=angles, ground_snap=ground_snap, sync_light_pitch=sync_light_pitch,
        )
        if nxt is None:
            return None
        self.apply_overlay(nxt, record_history=record_history, preview_key=f"move:{object_id}")
        return self._objects.get(object_id)

    def set_object_kv(
        self,
        object_id: str,
        values: dict[str, str],
        *,
        record_history: bool = True,
    ) -> SceneObject | None:
        """Edit keyvalues on a base entity or overlay-added entity."""
        cur = self._objects.get(object_id)
        if cur is None or cur.locked or cur.origin_layer == "procedural_zone" or not values:
            return None
        nxt = build_set_object_kv_overlay(self.overlay, cur, values)
        if nxt is None:
            return None
        self.apply_overlay(nxt, record_history=record_history, preview_key=f"kv:{object_id}")
        return self._objects.get(object_id)

    def delete_object(self, object_id: str, *, record_history: bool = True) -> bool:
        """Delete a base entity (non-destructively via override) or remove an overlay-added entity."""
        cur = self._objects.get(object_id)
        if cur is None or cur.locked or cur.origin_layer == "procedural_zone":
            return False
        doc = self.overlay
        if cur.hammer_id is not None:
            nxt = doc.with_entity_delete(cur.hammer_id)
        else:
            nxt = doc.without_added_entity(object_id)
        self.apply_overlay(nxt, record_history=record_history)
        return True

    def restore_base_object(self, hammer_id: int) -> bool:
        """Revert all overlay overrides on ``hammer_id``."""
        if hammer_id not in self._base_by_hammer_id:
            return False
        nxt = self.overlay.without_entity_overrides(hammer_id)
        if nxt == self.overlay:
            return False
        self.apply_overlay(nxt, record_history=True)
        return True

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
    ) -> SceneObject:
        """Create a new entity in the overlay layer, optionally ground-snapped on the 3D mesh."""
        ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
        if ground_snap:
            hit = self._surface.sample_ground(ox, oy, ref_z=oz if oz != 0.0 else None)
            if hit is not None:
                oz = float(hit.z + z_offset_hu)
        doc = self.overlay
        eid = doc.next_added_entity_id()
        ent = AddedEntity(
            entity_id=eid,
            classname=classname,
            origin=(ox, oy, oz),
            angles=(float(angles[0]), float(angles[1]), float(angles[2])),
            model=model,
            keyvalues=tuple(keyvalues),
            kind=kind,
        )
        self.apply_overlay(doc.with_added_entity(ent), record_history=True)
        obj = self._objects.get(eid)
        assert obj is not None
        return obj

    def upsert_procedural_zone(
        self,
        zone: ProceduralZone,
        *,
        record_history: bool = True,
    ) -> tuple[SceneObject, ...]:
        """Add or update a procedural polygon zone and immediately evaluate it on the 3D mesh."""
        nxt = self.overlay.with_procedural_zone(zone)
        self.apply_overlay(nxt, record_history=record_history, preview_key=f"proc_zone:{zone.zone_id}")
        return self._zone_cache.get(zone, ())

    def delete_procedural_zone(self, zone_id: str) -> bool:
        nxt = self.overlay.without_procedural_zone(zone_id)
        if nxt == self.overlay:
            return False
        self.apply_overlay(nxt, record_history=True)
        return True

    def undo(self) -> bool:
        prev = self._history.undo()
        if prev is None:
            return False
        self._compile_overlay(prev)
        return True

    def redo(self) -> bool:
        nxt = self._history.redo()
        if nxt is None:
            return False
        self._compile_overlay(nxt)
        return True


__all__ = [
    "LayeredObjectStore", "MeshSurfaceQuery", "VMF_WAVE1_CAPABILITIES",
    "VMF_WAVE2_CAPABILITIES", "VMF_WAVE3_CAPABILITIES", "VMF_WAVE4_CAPABILITIES",
    "VmfBaseSceneData", "VmfLoadStats", "VmfOverlaySceneBackend",
]
