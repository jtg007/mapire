"""Qt-free VMF batch, displacement, zone, and gameplay delegation mixin for ``SceneController``.

Behavior-neutral structural extraction from ``ui/scene_controller.py`` keeping both
headless application modules strictly below 1,000 lines and 100% free of Qt, OpenGL,
and widget imports.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from core.scene import (
    SceneObject,
    VmfBatchResult,
    VmfOverlayRoute,
    VmfSelectionRef,
    align_to_surface_normal_batch,
    commit_displacement_preview_with_reground,
    delete_objects,
    duplicate_objects,
    randomize_yaw_batch,
    set_kv_batch,
    snap_to_ground_batch,
    swap_model_batch,
)


class SceneControllerVmfOpsMixin:
    """Stateless VMF batch/displacement/zone/gameplay operations mixed into ``SceneController``."""

    _vmf_backend: Any
    _selected_refs: tuple[VmfSelectionRef, ...]
    _last_reground_result: Any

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
            self._selected_refs = tuple(VmfSelectionRef("entity", oid) for oid in res.affected_ids)
            self._notify_overlay_mutated()  # type: ignore[attr-defined]
        return res

    def delete_objects(self, object_ids: Sequence[str]) -> VmfBatchResult:
        if self._vmf_backend is None:
            return VmfBatchResult(0, (), 0, "No VMF scene is currently open.")
        res = delete_objects(self._vmf_backend, object_ids, record_history=True)
        if res.changed:
            self._prune_selection()  # type: ignore[attr-defined]
            self._notify_overlay_mutated()  # type: ignore[attr-defined]
        return res

    def set_kv_batch(self, object_ids: Sequence[str], values: Mapping[str, str]) -> VmfBatchResult:
        if self._vmf_backend is None:
            return VmfBatchResult(0, (), 0, "No VMF scene is currently open.")
        res = set_kv_batch(self._vmf_backend, object_ids, values, record_history=True)
        if res.changed:
            self._notify_overlay_mutated()  # type: ignore[attr-defined]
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
            self._notify_overlay_mutated()  # type: ignore[attr-defined]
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
            self._notify_overlay_mutated()  # type: ignore[attr-defined]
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
            self._notify_overlay_mutated()  # type: ignore[attr-defined]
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
            self._notify_overlay_mutated()  # type: ignore[attr-defined]
        return res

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
            mode,
            x,
            y,
            radius_hu=radius_hu,
            strength=strength,
            target_z=target_z,
            falloff=falloff,
        )

    def commit_vmf_displacement_preview(self, *, reground_objects: bool = True) -> bool:
        if self._vmf_backend is None:
            return False
        ok, res = commit_displacement_preview_with_reground(
            self._vmf_backend, reground_objects=reground_objects
        )
        self._last_reground_result = res
        if ok:
            self._notify_overlay_mutated()  # type: ignore[attr-defined]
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
            mode,
            points,
            radius_hu=radius_hu,
            strength=strength,
            target_z=target_z,
            falloff=falloff,
        ):
            return False
        return self.commit_vmf_displacement_preview(reground_objects=reground_objects)

    def clear_vmf_displacement_deltas(self) -> bool:
        if self._vmf_backend is None:
            return False
        ok = self._vmf_backend.clear_displacement_deltas()
        if ok:
            self._notify_overlay_mutated()  # type: ignore[attr-defined]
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
        mirror_axis: Any = None,
    ):
        if self._vmf_backend is None:
            return None
        if mirror_axis is not None and mirror_axis.enabled:
            from core.scene.vmf_backend_ops import build_block_volume_box
            from core.scene.vmf_symmetry import append_mirrored_block_volume_to_doc

            be = self._vmf_backend
            vol = build_block_volume_box(
                be.overlay, be.surface, x0, y0, x1, y1,
                ref_z=ref_z, full_height=full_height, material=material, height_hu=height_hu,
                label=label, zone_kind=zone_kind, team=team, damage=damage, nav_tags=nav_tags, points_xy=points_xy,
            )
            doc = be.overlay.with_block_volumes((vol,))
            doc, _partner = append_mirrored_block_volume_to_doc(doc, vol, mirror_axis)
            be.apply_overlay(doc, record_history=True)
            self._notify_overlay_mutated()  # type: ignore[attr-defined]
            return vol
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
        self._notify_overlay_mutated()  # type: ignore[attr-defined]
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
        mirror_axis: Any = None,
    ):
        if self._vmf_backend is None or len(points_xy) < 3:
            return None
        xs, ys = [float(p[0]) for p in points_xy], [float(p[1]) for p in points_xy]
        return self.add_vmf_block_volume_box(
            min(xs), min(ys), max(xs), max(ys),
            ref_z=ref_z, full_height=full_height, material=material, height_hu=height_hu,
            label=label, zone_kind=zone_kind, team=team, damage=damage, nav_tags=nav_tags,
            points_xy=points_xy, mirror_axis=mirror_axis,
        )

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
            self._notify_overlay_mutated()  # type: ignore[attr-defined]
        return removed

    def clear_vmf_block_volumes(self) -> int:
        if self._vmf_backend is None:
            return 0
        removed = self._vmf_backend.clear_block_volumes()
        if removed > 0:
            self._notify_overlay_mutated()  # type: ignore[attr-defined]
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
            self._notify_overlay_mutated()  # type: ignore[attr-defined]
        return count

    def add_vmf_overlay_route(
        self,
        points: tuple[tuple[float, float], ...],
        *,
        width_hu: float = 512.0,
        add_decal: bool = True,
        paint_blend_alpha: bool = True,
        overlay_material: str = "",
        mirror_axis: Any = None,
    ) -> VmfOverlayRoute | None:
        if self._vmf_backend is None:
            return None
        if mirror_axis is not None and mirror_axis.enabled:
            from core.scene.vmf_backend_ops import build_add_overlay_route
            from core.scene.vmf_symmetry import append_mirrored_overlay_route_to_doc

            be = self._vmf_backend
            doc, route = build_add_overlay_route(
                be.overlay, be.displacement_engine, points,
                width_hu=width_hu, add_decal=add_decal, paint_blend_alpha=paint_blend_alpha, overlay_material=overlay_material,
            )
            doc, _partner = append_mirrored_overlay_route_to_doc(doc, be.displacement_engine, route, mirror_axis)
            be.apply_overlay(doc, record_history=True)
            self._notify_overlay_mutated()  # type: ignore[attr-defined]
            return route
        route = self._vmf_backend.add_overlay_route(
            points,
            width_hu=width_hu,
            add_decal=add_decal,
            paint_blend_alpha=paint_blend_alpha,
            overlay_material=overlay_material,
        )
        self._notify_overlay_mutated()  # type: ignore[attr-defined]
        return route

    def place_vmf_commander(
        self,
        faction: str,
        x: float,
        y: float,
        *,
        z: float | None = None,
        mirror_axis: Any = None,
    ) -> SceneObject | None:
        if self._vmf_backend is None:
            return None
        if mirror_axis is not None and mirror_axis.enabled and mirror_axis.swap_faction:
            from core.scene.vmf_backend_ops import build_place_faction_commander_overlay
            from core.scene.vmf_symmetry import append_mirrored_commander_to_doc

            be = self._vmf_backend
            active = be.objects.active_objects()
            doc, oid = build_place_faction_commander_overlay(be.overlay, active, be.surface, faction, x, y, z=z)
            doc = append_mirrored_commander_to_doc(
                doc, be.surface, active, faction, x, y, z, mirror_axis,
                base_by_hammer_id=getattr(be, "_base_by_hammer_id", {}),
            )
            be.apply_overlay(doc, record_history=True)
            obj = be.objects.get(oid)
            if obj is not None:
                self._selected_refs = (VmfSelectionRef("entity", obj.object_id),)
            self._notify_overlay_mutated()  # type: ignore[attr-defined]
            return obj
        obj = self._vmf_backend.place_faction_commander(faction, x, y, z=z)
        self._selected_refs = (VmfSelectionRef("entity", obj.object_id),)
        self._notify_overlay_mutated()  # type: ignore[attr-defined]
        return obj

    def add_vmf_resource_node(
        self,
        x: float,
        y: float,
        *,
        z: float | None = None,
        mirror_axis: Any = None,
    ) -> tuple[SceneObject, SceneObject] | None:
        if self._vmf_backend is None:
            return None
        if mirror_axis is not None and mirror_axis.enabled:
            from core.scene.vmf_backend_ops import build_resource_node_overlay
            from core.scene.vmf_symmetry import append_mirrored_resource_node_to_doc

            be = self._vmf_backend
            doc, res_id, prop_id = build_resource_node_overlay(be.overlay, be.surface, x, y, z=z)
            doc = append_mirrored_resource_node_to_doc(doc, be.surface, x, y, z, mirror_axis)
            be.apply_overlay(doc, record_history=True)
            p_res, p_prop = be.objects.get(res_id), be.objects.get(prop_id)
            if p_res is not None and p_prop is not None:
                self._selected_refs = (VmfSelectionRef("entity", p_prop.object_id),)
                self._notify_overlay_mutated()  # type: ignore[attr-defined]
                return (p_res, p_prop)
            return None
        pair = self._vmf_backend.add_resource_node(x, y, z=z)
        self._selected_refs = (VmfSelectionRef("entity", pair[1].object_id),)
        self._notify_overlay_mutated()  # type: ignore[attr-defined]
        return pair


__all__ = ["SceneControllerVmfOpsMixin"]
