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
    build_add_overlay_route, build_block_volume_box,
    build_move_object_overlay, build_place_faction_commander_overlay,
    build_resource_node_overlay, build_set_object_kv_overlay,
    compute_analysis_anchors, find_block_volume_ids_at, rebuild_surface_from_displacements,
)
from .vmf_balance_audit import VmfMirrorAxis
from .vmf_displacements import VmfDisplacementEngine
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
    VmfQuickHideState, build_solid_side_lookup, filter_triangle_mesh_quick_hide,
    quick_hide_apply_hide, quick_hide_apply_isolate, quick_hide_hidden_object_ids,
    quick_hide_prune, quick_hide_remap_object_ids, quick_hide_unhide_all,
)
from .vmf_rebase import sync_entity_fingerprints_for_overlay
from .vmf_routes import VmfOverlayRoute
from .vmf_surface_store import (
    LayeredObjectStore, MeshSurfaceQuery, VMF_WAVE1_CAPABILITIES, VMF_WAVE2_CAPABILITIES,
    VMF_WAVE3_CAPABILITIES, VMF_WAVE4_CAPABILITIES, VmfBaseSceneData, VmfLoadStats,
)


class VmfOverlaySceneBackend:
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
        self._live_disp_revision: int = 0
        self._material_revision: int = 0
        self._hidden_visgroup_ids: frozenset[int] = frozenset()
        self._isolated_visgroup_id: int | None = None
        self._visgroup_revision: int = 0
        self._domain_tracker = OverlayDomainTracker()
        self._side_to_solid_sides: dict[int, frozenset[int]] = build_solid_side_lookup(base.solid_side_groups)
        self._quick_hide: VmfQuickHideState = VmfQuickHideState()
        self._valid_side_ids_cache: tuple[int, frozenset[int]] | None = None
        bvh = base.bvh if base.bvh is not None else CompositeBVH.from_mesh(base.mesh)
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
    def displacement_revision(self) -> int: return self._live_disp_revision

    @property
    def material_revision(self) -> int: return self._material_revision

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

    def effective_hidden_side_ids(self) -> frozenset[int]:
        vg_hidden = (
            self._base.visgroups.hidden_side_ids(
                hidden_ids=self._hidden_visgroup_ids, isolated_id=self._isolated_visgroup_id
            )
            if (self._base.visgroups is not None and self.visgroup_filter_active)
            else frozenset()
        )
        return vg_hidden | self._quick_hide.hidden_side_ids

    def effective_isolated_side_ids(self) -> frozenset[int] | None:
        vg_iso: frozenset[int] | None = None
        if self._base.visgroups is not None and self._isolated_visgroup_id is not None:
            exp_h, iso_a = self._base.visgroups.resolve_filter_sets(
                hidden_ids=self._hidden_visgroup_ids, isolated_id=self._isolated_visgroup_id
            )
            eff_a = (iso_a - exp_h) if iso_a is not None else frozenset()
            vg_iso = frozenset(
                int(sid)
                for sid, vgs in self._base.visgroups.side_visgroup_map().items()
                if bool(vgs & eff_a)
            )
        qh_iso = self._quick_hide.isolated_side_ids if self._quick_hide.isolated_active else None
        if vg_iso is None:
            return qh_iso
        if qh_iso is None:
            return vg_iso
        return vg_iso & qh_iso

    def _compute_display_mesh(
        self, base_mesh: TriangleMeshData, face_mat_overrides: tuple[FaceMaterialOverride, ...]
    ) -> TriangleMeshData | None:
        cur: TriangleMeshData | None = (
            apply_face_material_overrides_to_mesh(base_mesh, face_mat_overrides) if face_mat_overrides else None
        )
        if self._base.visgroups is not None and self.visgroup_filter_active:
            src = cur if cur is not None else base_mesh
            filtered = self._base.visgroups.filter_triangle_mesh(
                src, hidden_ids=self._hidden_visgroup_ids, isolated_id=self._isolated_visgroup_id,
            )
            if filtered is not None and filtered is not base_mesh:
                cur = filtered
        if self._quick_hide.is_active:
            src = cur if cur is not None else base_mesh
            filtered_qh = filter_triangle_mesh_quick_hide(src, self._quick_hide)
            if filtered_qh is not base_mesh:
                cur = filtered_qh
        return cur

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
        bvh_id = id(self._surface.bvh)
        if self._valid_side_ids_cache is not None and self._valid_side_ids_cache[0] == bvh_id:
            return self._valid_side_ids_cache[1]
        sids = self._surface.bvh.mesh.source_ids
        valid = frozenset(int(x) for x in np.unique(sids[sids >= 0])) if sids.size > 0 else frozenset()
        self._valid_side_ids_cache = (bvh_id, valid)
        return valid

    def _prune_quick_hide_state(self, state: VmfQuickHideState) -> VmfQuickHideState:
        from .vmf_object_adapters import iter_all_vmf_selection_refs
        valid_objs = frozenset(obj.object_id for obj in self._objects.active_objects())
        valid_sides = self._valid_mesh_side_ids() if (state.hidden_side_ids or state.isolated_side_ids) else None
        valid_refs = frozenset(iter_all_vmf_selection_refs(self, include_entities=False)) if (state.hidden_refs or state.isolated_refs) else None
        return quick_hide_prune(state, valid_object_ids=valid_objs, valid_side_ids=valid_sides, valid_refs=valid_refs)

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
        active = self._objects.active_objects()
        vg_hidden = (
            self._base.visgroups.hidden_object_ids(
                active, hidden_ids=self._hidden_visgroup_ids, isolated_id=self._isolated_visgroup_id,
            )
            if (self._base.visgroups is not None and self.visgroup_filter_active)
            else frozenset()
        )
        qh_hidden = quick_hide_hidden_object_ids(active, self._quick_hide) if self._quick_hide.is_active else frozenset()
        if not vg_hidden:
            return qh_hidden
        if not qh_hidden:
            return vg_hidden
        return vg_hidden | qh_hidden

    def visible_inspection_volumes(self) -> tuple[InspectionVolume, ...]:
        vols = self.inspection_volumes()
        if self._base.visgroups is None or not self.visgroup_filter_active:
            return vols
        hidden_vids = self._base.visgroups.hidden_volume_ids(
            vols, hidden_ids=self._hidden_visgroup_ids, isolated_id=self._isolated_visgroup_id,
        )
        return tuple(v for v in vols if v.volume_id not in hidden_vids) if hidden_vids else vols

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
        overlay_vols = tuple(
            InspectionVolume(
                volume_id=vol.volume_id,
                category=vol.category,
                classname="worldspawn",
                bounds_min=vol.bounds_min,
                bounds_max=vol.bounds_max,
                label=vol.label,
            )
            for vol in self.overlay.block_volumes()
        )
        if not overlay_vols:
            return self._base.inspection_volumes
        return self._base.inspection_volumes + overlay_vols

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
            self._surface, mesh=mesh, base_bounds=self._base.bounds,
            display_mesh=self._compute_display_mesh(mesh, face_mat_overrides),
            changed_xy_aabb=changed_xy_aabb, z_changed=z_changed,
        )
        if z_changed:
            self._zone_cache.clear()
        self._live_disp_revision += 1

    def _compile_overlay(self, doc: VmfOverlayDocument) -> None:
        self._domain_tracker.record_overlay(doc, self._base_by_hammer_id)

        disp_changed = doc.displacement_deltas != self._applied_disp_deltas
        mat_changed = doc.face_material_overrides != self._applied_face_mat_overrides
        if disp_changed:
            z_changed = displacement_z_deltas_changed(self._applied_disp_deltas, doc.displacement_deltas)
            self._disp_engine.load_overlay_deltas(doc.displacement_deltas)
            self._applied_disp_deltas = doc.displacement_deltas
            self._applied_face_mat_overrides = doc.face_material_overrides
            self._rebuild_surface_from_displacements(doc.face_material_overrides, z_changed=z_changed)
            if mat_changed:
                self._material_revision += 1
        elif mat_changed:
            self._applied_face_mat_overrides = doc.face_material_overrides
            self._surface = self._surface.with_display_mesh(
                self._compute_display_mesh(self._surface.bvh.mesh, doc.face_material_overrides)
            )
            self._material_revision += 1

        self._reconciliation = reconcile_overlay_with_base(
            doc,
            base_sha256=self._base.source_vmf_sha256,
            base_hammer_ids=self._base_hammer_ids,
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

    # ------------------------------------------------------------------ Wave-3 Displacement & Gameplay Tools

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
        """Fast in-place displacement brush dab for 60 FPS live 3D sculpting (does not push undo)."""
        if not self._disp_engine.has_displacements:
            return False
        changed = self._disp_engine.apply_brush(
            mode, x, y, radius_hu=radius_hu, strength=strength, target_z=target_z, falloff=falloff,
        )
        if changed:
            self._live_disp_revision += 1
        return changed

    def commit_displacement_preview(self, *, reground_objects: bool = True) -> bool:
        """Commit live displacement edits (+ optional auto-reground) in one atomic Undo step."""
        from .vmf_reground import commit_displacement_preview_with_reground

        committed, _res = commit_displacement_preview_with_reground(self, reground_objects=reground_objects)
        return committed

    def cancel_displacement_preview(self) -> None:
        """Discard uncommitted live displacement drag dabs and restore last committed deltas."""
        self._disp_engine.load_overlay_deltas(self._applied_disp_deltas)
        self._live_disp_revision += 1

    def apply_displacement_stroke(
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
        """Apply a full displacement sculpt/alpha/ramp/cliff/roughen stroke as one atomic Undo step."""
        if not self._disp_engine.has_displacements or not points:
            return False
        if not self._disp_engine.apply_stroke_points(
            mode, points, radius_hu=radius_hu, strength=strength, target_z=target_z, falloff=falloff,
        ):
            return False
        return self.commit_displacement_preview(reground_objects=reground_objects)

    def clear_displacement_deltas(self) -> bool:
        """Revert all non-destructive displacement sculpt/alpha deltas back to base VMF."""
        if not self.overlay.displacement_deltas:
            return False
        self.apply_overlay(self.overlay.with_displacement_deltas(()), record_history=True)
        return True

    def apply_auto_slope_alpha(
        self,
        *,
        slope_start_deg: float = 22.0,
        slope_full_deg: float = 42.0,
        min_z_hu: float | None = None,
        max_z_hu: float | None = None,
        invert: bool = False,
    ) -> int:
        """Compute displacement blend alpha from slope/altitude and commit as one atomic Undo step."""
        if not self._disp_engine.has_displacements:
            return 0
        updated = self._disp_engine.apply_auto_slope_alpha(
            slope_start_deg=slope_start_deg,
            slope_full_deg=slope_full_deg,
            min_z_hu=min_z_hu,
            max_z_hu=max_z_hu,
            invert=invert,
        )
        if updated > 0:
            self.commit_displacement_preview()
        return updated

    def carve_cliff_pocket(self, spec: Any, *, record_history: bool = True) -> int:
        """Carve a flat Z=0 pad + U-shaped cliff pocket into VMF displacements in 1 atomic Undo step."""
        if not self._disp_engine.has_displacements:
            return 0
        updated = self._disp_engine.apply_cliff_pocket(spec)
        if updated > 0:
            deltas = self._disp_engine.to_overlay_deltas()
            self.apply_overlay(self.overlay.with_displacement_deltas(deltas), record_history=record_history)
        return updated

    def add_overlay_route(
        self,
        points: tuple[tuple[float, float], ...],
        *,
        width_hu: float = 512.0,
        add_decal: bool = True,
        paint_blend_alpha: bool = True,
        overlay_material: str = "",
    ) -> VmfOverlayRoute:
        """Record a non-destructive route polyline (optionally painting blend alpha) as one Undo step."""
        new_doc, route = build_add_overlay_route(
            self.overlay, self._disp_engine, points,
            width_hu=width_hu, add_decal=add_decal,
            paint_blend_alpha=paint_blend_alpha, overlay_material=overlay_material,
        )
        self.apply_overlay(new_doc, record_history=True)
        return route

    def place_faction_commander(self, faction: str, x: float, y: float, *, z: float | None = None) -> SceneObject:
        """Move existing BE/NF commander or create one with safe Empires ground clearance."""
        nxt, oid = build_place_faction_commander_overlay(
            self.overlay, self._objects.active_objects(kind="commander"),
            self._base_by_hammer_id, self._surface, faction, x, y, z=z,
        )
        self.apply_overlay(nxt, record_history=True)
        obj = self._objects.get(oid)
        assert obj is not None
        return obj

    def add_resource_node(
        self, x: float, y: float, *, z: float | None = None, rate_per_second: float = 2.0,
        prop_model: str = "models/props_wasteland/rockcliff01b.mdl",
    ) -> tuple[SceneObject, SceneObject]:
        """Add a linked ``emp_resource_point`` + ``emp_resource_point_prop`` pair as one Undo step."""
        doc3, pt_id, prop_id = build_resource_node_overlay(
            self.overlay, self._surface, x, y, z=z, rate_per_second=rate_per_second, prop_model=prop_model,
        )
        self.apply_overlay(doc3, record_history=True)
        pt_obj = self._objects.get(pt_id)
        prop_obj = self._objects.get(prop_id)
        assert pt_obj is not None and prop_obj is not None
        return pt_obj, prop_obj

    def add_block_volume_box(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        *,
        ref_z: float | None = None,
        full_height: bool = False,
        material: str = CLIP_MATERIAL_ALL,
        height_hu: float | None = None,
        label: str | None = None,
        zone_kind: MapZoneKind | str | None = None,
        team: str = "ALL",
        damage: int = DEFAULT_HURT_DAMAGE,
        nav_tags: str = "",
        points_xy: Sequence[tuple[float, float]] = (),
    ) -> VmfBlockVolume:
        """Add one non-destructive zone volume (clip, Empires rule, or bot nav) in 1 Undo step."""
        doc = self.overlay
        vol = build_block_volume_box(
            doc, self._surface, x0, y0, x1, y1,
            ref_z=ref_z, full_height=full_height, material=material, height_hu=height_hu,
            label=label, zone_kind=zone_kind, team=team, damage=damage, nav_tags=nav_tags, points_xy=points_xy,
        )
        self.apply_overlay(doc.with_block_volumes((vol,)), record_history=True)
        return vol

    def add_block_volume_polygon(
        self, points_xy: Sequence[tuple[float, float]], *, ref_z: float | None = None, full_height: bool = False,
        material: str = CLIP_MATERIAL_ALL, height_hu: float | None = None, label: str | None = None,
        zone_kind: MapZoneKind | str | None = None, team: str = "ALL", damage: int = DEFAULT_HURT_DAMAGE, nav_tags: str = "",
    ) -> VmfBlockVolume:
        """Add one polygon-footprint non-destructive zone volume to the VMF overlay (1 Undo step)."""
        if len(points_xy) < 3:
            raise ValueError("Polygon zone requires at least 3 vertices")
        xs, ys = [float(p[0]) for p in points_xy], [float(p[1]) for p in points_xy]
        return self.add_block_volume_box(
            min(xs), min(ys), max(xs), max(ys), ref_z=ref_z, full_height=full_height, material=material,
            height_hu=height_hu, label=label, zone_kind=zone_kind, team=team, damage=damage, nav_tags=nav_tags, points_xy=points_xy,
        )

    def remove_block_volumes_at(
        self, x: float, y: float, *, radius_hu: float = 0.0, z: float | None = None, max_z: float | None = None
    ) -> int:
        """Remove visible Mapire-created block volumes intersecting ``(x, y)`` (optionally filtered by ``z``/``max_z``)."""
        hits = find_block_volume_ids_at(
            self.overlay, x, y, radius_hu=radius_hu, z=z, max_z=max_z, quick_hide=self._quick_hide
        )
        if not hits:
            return 0
        self.apply_overlay(self.overlay.without_block_volumes(hits), record_history=True)
        return len(hits)

    def clear_block_volumes(self) -> int:
        """Remove all Mapire-created block volumes in one Undo step."""
        count = len(self.overlay.block_volumes())
        if count == 0:
            return 0
        self.apply_overlay(self.overlay.without_all_block_volumes(), record_history=True)
        return count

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
