"""Qt-free headless service for VMF selection, query, batch transforms, and zone/route post-editing.

Extracted from ``ui/vmf_editing_service.py`` to keep every headless UI service
well below its ``< 1,000``-line ratchet while providing a dedicated home for
unified selection, clipboard, cloning, and delete orchestration.
"""

from __future__ import annotations

from typing import Callable, Literal, Mapping, Sequence

from core import MprefabDefinition, VmfMprefabInstance
from core.scene import (
    SceneObject,
    VmfBatchResult,
    VmfClipboardSnapshot,
    VmfMirrorAxis,
    VmfOutlinerFilter,
    VmfOutlinerItem,
    VmfOverlayDiffEntry,
    VmfOverlayRoute,
    VmfSelectionKind,
    VmfSelectionRef,
    apply_vmf_gizmo_transform_in_overlay,
    carve_vmf_mprefab_cliff_pocket,
    compute_vmf_overlay_diff,
    copy_vmf_selection_to_clipboard,
    delete_block_volume,
    delete_block_volume_vertex,
    delete_overlay_route,
    delete_overlay_route_waypoint,
    delete_vmf_selection_refs,
    describe_vmf_selection_ref,
    expand_vmf_refs_with_mirror_partners,
    insert_block_volume_vertex,
    insert_overlay_route_waypoint,
    move_block_volume_vertex,
    move_overlay_route_waypoint,
    move_vmf_selection_ref,
    paste_vmf_clipboard_at,
    place_vmf_mprefab_in_overlay,
    query_vmf_entities,
    rotate_vmf_mprefab_in_overlay,
    scale_objects_in_overlay,
    scale_vmf_mprefabs_in_overlay,
    select_matching_object_ids,
    update_block_volume,
    update_overlay_route,
)
from core.scene.vmf_mprefab import refresh_vmf_mprefabs_in_backend

from .editor_session import EditorSession
from .scene_controller import SceneController


class VmfSelectionService:
    """Qt-free headless orchestrator for VMF selection, batch edits, and zone/route post-edits."""

    def __init__(
        self,
        session: EditorSession,
        *,
        get_mirror_axis: Callable[[], VmfMirrorAxis | None] | None = None,
    ) -> None:
        self._session = session
        self._get_mirror_axis = get_mirror_axis
        self._clipboard: VmfClipboardSnapshot | None = None

    def _active_mirror_axis(self) -> VmfMirrorAxis | None:
        if self._get_mirror_axis is None:
            return None
        axis = self._get_mirror_axis()
        return axis if (axis is not None and axis.enabled) else None

    @property
    def scene_controller(self) -> SceneController:
        return self._session.scene_controller

    # ------------------------------------------------------------------ Selection, Query & Diff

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

    # ------------------------------------------------------------------ Unified Selection, Clipboard & Clone

    @property
    def active_selection_ref(self) -> VmfSelectionRef | None:
        """Return the primary authoritative VMF selection from ``SceneController.selected_refs``."""
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        primary = self.scene_controller.primary_selected_ref
        if primary is not None and describe_vmf_selection_ref(be, primary) is None:
            self.scene_controller._prune_selection()
            return self.scene_controller.primary_selected_ref
        return primary

    def select_ref(self, ref: VmfSelectionRef | None) -> VmfSelectionRef | None:
        """Select any unified VMF object reference (or clear selection when ``None``)."""
        return self.scene_controller.select_ref(ref)

    def select_refs(
        self,
        refs: Sequence[VmfSelectionRef],
        *,
        primary_ref: VmfSelectionRef | None = None,
    ) -> tuple[VmfSelectionRef, ...]:
        """Select zero or more unified VMF references across any of the 7 object types."""
        return self.scene_controller.select_refs(refs, primary_ref=primary_ref)

    def toggle_ref_selection(self, ref: VmfSelectionRef) -> tuple[VmfSelectionRef, ...]:
        """Toggle membership of any unified VMF reference in ``SceneController.selected_refs``."""
        return self.scene_controller.toggle_ref_selection(ref)

    def active_selection_refs(self) -> tuple[VmfSelectionRef, ...]:
        """Return all currently selected unified VMF references from ``SceneController.selected_refs``."""
        be = self.scene_controller.vmf_backend
        if be is None:
            return ()
        return self.scene_controller.selected_refs

    def active_selection_summary(self) -> tuple[str, tuple[float, float, float]] | None:
        """Return ``(label, center_xyz)`` for the active unified VMF selection, if any."""
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        refs = self.active_selection_refs()
        if not refs:
            return None
        if len(refs) > 1:
            first = describe_vmf_selection_ref(be, refs[0])
            origin = first[1] if first is not None else (0.0, 0.0, 0.0)
            return (f"{len(refs)} VMF objects", origin)
        return describe_vmf_selection_ref(be, refs[0])

    @property
    def clipboard(self) -> VmfClipboardSnapshot | None:
        return self._clipboard

    @property
    def has_clipboard(self) -> bool:
        return self._clipboard is not None and not self._clipboard.is_empty

    def copy_active_selection(self) -> VmfClipboardSnapshot | None:
        """Copy the active unified VMF selection (entities, structures, instances, zones, routes, mprefabs)."""
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        refs = self.active_selection_refs()
        if not refs:
            return None
        snap = copy_vmf_selection_to_clipboard(be, refs)
        if snap is not None and not snap.is_empty:
            self._clipboard = snap
        return snap

    def _mprefab_defs_map(self) -> dict[str, MprefabDefinition]:
        return {d.asset_id: d for d in self._session.project_controller.draft_state.mprefab_definitions}

    def paste_clipboard_at(
        self,
        target_xyz: tuple[float, float, float],
        *,
        ground_snap: bool = True,
    ) -> tuple[VmfSelectionRef, ...]:
        """Paste the VMF clipboard centered at *target_xyz* (with active Sym mirror deduplication) in 1 atomic Undo step."""
        be = self.scene_controller.vmf_backend
        if be is None or self._clipboard is None or self._clipboard.is_empty:
            return ()
        created = paste_vmf_clipboard_at(
            be,
            self._clipboard,
            target_xyz,
            ground_snap=ground_snap,
            record_history=True,
            mirror_axis=self._active_mirror_axis(),
            definitions_by_id=self._mprefab_defs_map(),
        )
        if not created:
            return ()
        self.select_refs(created, primary_ref=created[0])
        self.scene_controller.notify_vmf_overlay_mutated()
        return created

    def apply_gizmo_transform(
        self,
        refs: Sequence[VmfSelectionRef],
        *,
        delta_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
        origin: tuple[float, float, float] | None = None,
        angles: tuple[float, float, float] | None = None,
        record_history: bool = True,
    ) -> bool:
        """Apply a 3D Transform Gizmo drag (single non-entity or multi-ref move) in 1 Undo."""
        be = self.scene_controller.vmf_backend
        if be is None or not refs:
            return False
        prev = be.overlay
        had_preview = be.history.has_active_preview
        ok = apply_vmf_gizmo_transform_in_overlay(
            be,
            refs,
            delta_xyz=delta_xyz,
            origin=origin,
            angles=angles,
            record_history=record_history,
        )
        if ok and (be.overlay != prev or (record_history and had_preview)):
            self.scene_controller.notify_vmf_overlay_mutated()
        return ok

    def move_selection_ref(
        self,
        ref: VmfSelectionRef,
        target_xyz: tuple[float, float, float],
        *,
        ground_snap: bool = True,
        record_history: bool = True,
    ) -> bool:
        """Move any unified VMF selection reference (live preview or 1-Undo commit)."""
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        prev = be.overlay
        had_preview = be.history.has_active_preview
        ok = move_vmf_selection_ref(
            be,
            ref,
            target_xyz,
            ground_snap=ground_snap,
            record_history=record_history,
        )
        if ok and (be.overlay != prev or (record_history and had_preview)):
            self.scene_controller.notify_vmf_overlay_mutated()
        return ok

    def clone_ref_to(
        self,
        ref: VmfSelectionRef,
        target_xyz: tuple[float, float, float],
        *,
        ground_snap: bool = True,
    ) -> VmfSelectionRef | None:
        """Shift+Drag clone a unified VMF object (or active entity multi-selection) in 1 atomic Undo step."""
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        axis = self._active_mirror_axis()
        sel_ids = self.scene_controller.selected_object_ids
        if ref.kind == "entity" and len(sel_ids) > 1 and ref.item_id in sel_ids:
            refs_to_clone = tuple(VmfSelectionRef("entity", oid) for oid in sel_ids)
            anchor_info = describe_vmf_selection_ref(be, ref)
            snap = copy_vmf_selection_to_clipboard(be, refs_to_clone)
            if snap is None or snap.is_empty:
                return None
            if anchor_info is not None:
                anchors = [
                    o.origin
                    for oid in sel_ids
                    if (o := be.objects.get(oid)) is not None and not o.locked and o.origin_layer != "procedural_zone"
                ]
                if anchors:
                    cx = sum(a[0] for a in anchors) / len(anchors)
                    cy = sum(a[1] for a in anchors) / len(anchors)
                    cz = sum(a[2] for a in anchors) / len(anchors)
                    ax, ay, az = anchor_info[1]
                    target_xyz = (
                        cx + (float(target_xyz[0]) - ax),
                        cy + (float(target_xyz[1]) - ay),
                        cz + (float(target_xyz[2]) - az),
                    )
            created = paste_vmf_clipboard_at(
                be,
                snap,
                target_xyz,
                ground_snap=ground_snap,
                record_history=True,
                mirror_axis=axis,
                definitions_by_id=self._mprefab_defs_map(),
            )
            if not created:
                return None
            ent_ids = [r.item_id for r in created if r.kind == "entity"]
            if ent_ids:
                self.select_objects(ent_ids, primary_id=ent_ids[0])
            else:
                self.select_ref(created[0])
            self.scene_controller.notify_vmf_overlay_mutated()
            return created[0]

        snap = copy_vmf_selection_to_clipboard(be, (ref,))
        if snap is None or snap.is_empty:
            return None
        created = paste_vmf_clipboard_at(
            be,
            snap,
            target_xyz,
            ground_snap=ground_snap,
            record_history=True,
            mirror_axis=axis,
            definitions_by_id=self._mprefab_defs_map(),
        )
        if not created:
            return None
        self.select_ref(created[0])
        self.scene_controller.notify_vmf_overlay_mutated()
        return created[0]

    def delete_ref(self, ref: VmfSelectionRef) -> bool:
        """Delete one explicit unified VMF selection reference (plus Sym mirror partner) in 1 Undo step."""
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        expanded = expand_vmf_refs_with_mirror_partners(be, (ref,), self._active_mirror_axis())
        count = delete_vmf_selection_refs(be, expanded, record_history=True)
        if count <= 0:
            return False
        removed_set = set(expanded)
        cur_refs = self.scene_controller.selected_refs
        if any(r in removed_set for r in cur_refs):
            remaining = [r for r in cur_refs if r not in removed_set]
            self.scene_controller.select_refs(remaining)
        self.scene_controller.notify_vmf_overlay_mutated()
        return True

    def delete_active_selection(self) -> int:
        """Delete the active unified VMF selection (plus Sym mirror partners) in 1 Undo step."""
        be = self.scene_controller.vmf_backend
        if be is None:
            return 0
        refs = self.active_selection_refs()
        if not refs:
            return 0
        expanded = expand_vmf_refs_with_mirror_partners(be, refs, self._active_mirror_axis())
        count = delete_vmf_selection_refs(be, expanded, record_history=True)
        if count > 0:
            self.select_ref(None)
            self.scene_controller.notify_vmf_overlay_mutated()
        return count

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

    # ------------------------------------------------------------------ Transform, KV & Batch Ops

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
        return self.scene_controller.move_object(
            object_id,
            origin=origin,
            angles=angles,
            ground_snap=ground_snap,
            record_history=record_history,
            sync_light_pitch=sync_light_pitch,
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

    def set_object_kv(
        self,
        object_id: str,
        values: dict[str, str],
        *,
        record_history: bool = True,
    ) -> SceneObject | None:
        return self.scene_controller.set_object_kv(object_id, values, record_history=record_history)

    def reset_object_kv(self, object_id: str, key: str) -> SceneObject | None:
        return self.scene_controller.reset_object_kv(object_id, key)

    def delete_object(self, object_id: str) -> bool:
        axis = self._active_mirror_axis()
        if axis is not None:
            return self.delete_ref(VmfSelectionRef("entity", object_id))
        return self.scene_controller.delete_object(object_id)

    def delete_objects(self, object_ids: Sequence[str] | None = None) -> VmfBatchResult:
        ids = tuple(object_ids) if object_ids is not None else self.scene_controller.selected_object_ids
        axis = self._active_mirror_axis()
        be = self.scene_controller.vmf_backend
        if axis is not None and be is not None and ids:
            refs = tuple(VmfSelectionRef("entity", oid) for oid in ids)
            expanded = expand_vmf_refs_with_mirror_partners(be, refs, axis)
            exp_ids = tuple(r.item_id for r in expanded if r.kind == "entity")
            return self.scene_controller.delete_objects(exp_ids)
        return self.scene_controller.delete_objects(ids)

    def duplicate_objects(
        self,
        object_ids: Sequence[str] | None = None,
        *,
        offset_xy: tuple[float, float] = (64.0, 64.0),
        ground_snap: bool = True,
    ) -> VmfBatchResult:
        ids = tuple(object_ids) if object_ids is not None else self.scene_controller.selected_object_ids
        axis = self._active_mirror_axis()
        be = self.scene_controller.vmf_backend
        if axis is not None and be is not None and ids:
            refs = tuple(VmfSelectionRef("entity", oid) for oid in ids)
            snap = copy_vmf_selection_to_clipboard(be, refs)
            if snap is None or snap.is_empty:
                return VmfBatchResult(0, (), 0, "No editable entities selected to duplicate.")
            origins = [
                o.origin
                for oid in ids
                if (o := be.objects.get(oid)) is not None and not o.locked and o.origin_layer != "procedural_zone"
            ]
            cx = sum(a[0] for a in origins) / len(origins) + float(offset_xy[0])
            cy = sum(a[1] for a in origins) / len(origins) + float(offset_xy[1])
            cz = sum(a[2] for a in origins) / len(origins)
            created = paste_vmf_clipboard_at(
                be, snap, (cx, cy, cz), ground_snap=ground_snap, record_history=True, mirror_axis=axis
            )
            ent_ids = tuple(r.item_id for r in created if r.kind == "entity")
            if ent_ids:
                self.select_objects(ent_ids, primary_id=ent_ids[0])
                self.scene_controller.notify_vmf_overlay_mutated()
            n = len(ent_ids)
            return VmfBatchResult(n, ent_ids, 0, f"Duplicated {n} VMF entit{'y' if n == 1 else 'ies'} (Ctrl+Z undoes)")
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

    # ------------------------------------------------------------------ Zone & Route Post-Editing

    def update_block_volume(self, volume_id: str, *, record_history: bool = True, **kwargs):
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        prev = be.overlay
        had_preview = be.history.has_active_preview
        vol = update_block_volume(be, volume_id, record_history=record_history, **kwargs)
        if vol is not None and (be.overlay != prev or (record_history and had_preview)):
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
        return self.delete_ref(VmfSelectionRef("block_volume", str(volume_id)))

    def update_overlay_route(
        self, route_id: str, *, record_history: bool = True, **kwargs
    ) -> VmfOverlayRoute | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        prev = be.overlay
        had_preview = be.history.has_active_preview
        rt = update_overlay_route(be, route_id, record_history=record_history, **kwargs)
        if rt is not None and (be.overlay != prev or (record_history and had_preview)):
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
        return self.delete_ref(VmfSelectionRef("overlay_route", str(route_id)))

    # ------------------------------------------------------------------ Blender .mprefab in VMF Mode

    def place_mprefab(
        self,
        definition: MprefabDefinition,
        origin_xyz: tuple[float, float, float],
        *,
        yaw_degrees: float = 0.0,
        z_offset_hu: float = 0.0,
        scale: float = 1.0,
        ground_snap: bool = True,
        definitions_by_id: Mapping[str, MprefabDefinition] | None = None,
        skin: int = 0,
    ) -> tuple[VmfMprefabInstance, ...]:
        """Place one Blender ``.mprefab`` (+ optional mirrored partner) into the VMF overlay in 1 Undo."""
        be = self.scene_controller.vmf_backend
        if be is None:
            return ()
        nxt, placed = place_vmf_mprefab_in_overlay(
            be,
            definition,
            origin_xyz,
            yaw_degrees=yaw_degrees,
            z_offset_hu=z_offset_hu,
            scale=scale,
            ground_snap=ground_snap,
            mirror_axis=self._active_mirror_axis(),
            definitions_by_id=definitions_by_id,
            skin=skin,
        )
        if not placed or nxt == be.overlay:
            return ()
        be.apply_overlay(nxt, record_history=True)
        self.select_ref(VmfSelectionRef("mprefab", placed[0].instance_id))
        self.scene_controller.notify_vmf_overlay_mutated()
        return placed

    def preview_mprefab_scale(
        self,
        instance_ids: Sequence[str],
        scale: float,
        *,
        transaction_key: str = "vmf_mprefab_scale",
    ) -> tuple[VmfMprefabInstance, ...]:
        """Apply live 0.05-grid scale preview on VMF ``.mprefab`` instance(s) without pushing Undo."""
        be = self.scene_controller.vmf_backend
        if be is None or not instance_ids:
            return ()
        nxt, updated = scale_vmf_mprefabs_in_overlay(be.overlay, instance_ids, scale)
        if not updated:
            return ()
        be.apply_overlay(nxt, record_history=False, preview_key=transaction_key)
        self.scene_controller.notify_vmf_overlay_mutated()
        return updated

    def commit_mprefab_scale_preview(
        self,
        instance_ids: Sequence[str] | None = None,
        scale: float | None = None,
        *,
        transaction_key: str = "vmf_mprefab_scale",
    ) -> tuple[VmfMprefabInstance, ...]:
        """Commit an active VMF ``.mprefab`` scale preview (or discrete edit) in 1 atomic Undo step."""
        be = self.scene_controller.vmf_backend
        if be is None:
            return ()
        if instance_ids is not None and scale is not None:
            nxt, updated = scale_vmf_mprefabs_in_overlay(be.overlay, instance_ids, scale)
            if not updated:
                if be.history.has_active_preview:
                    be.commit_overlay_preview()
                return ()
            be.apply_overlay(nxt, record_history=True, preview_key=transaction_key)
            self.scene_controller.notify_vmf_overlay_mutated()
            return updated
        if be.history.has_active_preview:
            be.commit_overlay_preview()
            self.scene_controller.notify_vmf_overlay_mutated()
        return ()

    def cancel_mprefab_scale_preview(self) -> bool:
        """Cancel an uncommitted VMF ``.mprefab`` scale preview and restore pre-drag overlay state."""
        be = self.scene_controller.vmf_backend
        if be is None or not be.history.has_active_preview:
            return False
        if be.cancel_overlay_preview():
            self.scene_controller.notify_vmf_overlay_mutated()
            return True
        return False

    def preview_prop_scale(
        self,
        object_ids: Sequence[str],
        scale: float,
        *,
        transaction_key: str = "vmf_prop_scale",
    ) -> VmfBatchResult | None:
        """Apply live 0.05-grid stock-prop scale preview without pushing an Undo entry."""
        be = self.scene_controller.vmf_backend
        if be is None or not object_ids:
            return None
        res = scale_objects_in_overlay(
            be, object_ids, scale, strict_grid=False, strict_targets=False, record_history=False, preview_key=transaction_key
        )
        if res.changed_count > 0:
            self.scene_controller.notify_vmf_overlay_mutated()
        return res

    def commit_prop_scale_preview(
        self,
        object_ids: Sequence[str] | None = None,
        scale: float | None = None,
        *,
        transaction_key: str = "vmf_prop_scale",
    ) -> tuple[SceneObject, ...]:
        """Commit an active stock-prop scale preview (or discrete edit) in 1 atomic Undo step."""
        be = self.scene_controller.vmf_backend
        if be is None:
            return ()
        target_ids = tuple(object_ids) if object_ids is not None else tuple(self.scene_controller.selected_object_ids)
        if target_ids and scale is not None:
            res = scale_objects_in_overlay(
                be, target_ids, scale, strict_grid=False, strict_targets=False, record_history=True, preview_key=transaction_key
            )
            if res.changed_count == 0 and be.history.has_active_preview:
                be.commit_overlay_preview()
            self.scene_controller.notify_vmf_overlay_mutated()
            return tuple(obj for oid in target_ids if (obj := be.objects.get(oid)) is not None)
        if be.history.has_active_preview:
            be.commit_overlay_preview()
            self.scene_controller.notify_vmf_overlay_mutated()
            return tuple(obj for oid in target_ids if (obj := be.objects.get(oid)) is not None)
        return ()

    def cancel_prop_scale_preview(self) -> bool:
        """Cancel an uncommitted VMF stock-prop scale preview and restore pre-drag overlay state."""
        be = self.scene_controller.vmf_backend
        if be is None or not be.history.has_active_preview:
            return False
        if be.cancel_overlay_preview():
            self.scene_controller.notify_vmf_overlay_mutated()
            return True
        return False

    def rotate_mprefab(self, instance_id: str, delta_yaw_deg: float) -> VmfMprefabInstance | None:
        """Rotate a placed VMF ``.mprefab`` by *delta_yaw_deg* around Z in 1 Undo."""
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        nxt, updated = rotate_vmf_mprefab_in_overlay(be.overlay, instance_id, delta_yaw_deg)
        if updated is None or nxt == be.overlay:
            return None
        be.apply_overlay(nxt, record_history=True)
        self.scene_controller.notify_vmf_overlay_mutated()
        return updated

    def refresh_mprefabs_for_definition(self, definition: MprefabDefinition) -> int:
        """Hot-reload placed VMF ``.mprefab`` metadata/bounds/VIS/zones without polluting Undo."""
        be = self.scene_controller.vmf_backend
        if be is None:
            return 0
        count = refresh_vmf_mprefabs_in_backend(be, definition)
        if count > 0:
            self.scene_controller.notify_vmf_overlay_mutated()
        return count

    def carve_mprefab_cliff_pocket(self, instance_id: str | None = None) -> int:
        """Carve a flat Z=0 pad + U-shaped cliff pocket into VMF displacements for a placed ``.mprefab``."""
        be = self.scene_controller.vmf_backend
        if be is None:
            return 0
        target_id = instance_id
        if not target_id:
            ref = self.active_selection_ref
            if ref is not None and ref.kind == "mprefab":
                target_id = ref.item_id
        if not target_id:
            return 0
        updated_verts = carve_vmf_mprefab_cliff_pocket(be, target_id, record_history=True)
        if updated_verts > 0:
            self.scene_controller.notify_vmf_overlay_mutated()
        return updated_verts


__all__ = ["VmfSelectionService"]
