"""Qt-free headless orchestration service for VMF 5 Material Swap, Lightmap Tuning, VIS Helpers & Auto-Cubemaps.

Stays 100% free of Qt, widgets, and OpenGL (registered in ``ALLOWED_HEADLESS_UI_MODULES``) while
routing every disk/VPK/cubemap operation through immutable phase-1 worker snapshots executed off
the Qt main thread by :class:`ui.vmf_io_worker.VmfSceneIoWorker`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Event
from typing import Literal, Sequence

from core.scene import (
    FaceMaterialOverride,
    FaceMaterialScope,
    VisHelperKind,
    VmfAutoCubemapPlan,
    VmfLightmapOptimizationPlan,
    VmfMaterialInventory,
    VmfPickedFaceInfo,
    VmfVisHelperPlan,
    VmfVisHelperVolume,
    apply_auto_cubemap_plan_to_overlay,
    apply_lightmap_overrides_to_overlay,
    clear_auto_cubemaps_from_overlay,
    clear_face_material_overrides,
    clear_lightmap_overrides,
    clear_vis_helper_volumes,
    get_side_material_override,
    next_vis_helper_id,
    pick_face_from_backend,
    plan_vmf_displacement_lightmap_optimization,
    plan_vmf_vis_helpers,
    remove_face_material_override,
    remove_vis_helper_volumes,
    upsert_global_material_swap,
    upsert_side_material_override,
    upsert_side_uv_override,
    upsert_vis_helper_volumes,
)
from source.vmf_scene_io_service import (
    VmfAutoCubemapPlanRequest,
    VmfMaterialInventoryRequest,
    VmfPreviewBuildResult,
    VmfPreviewMaterialRefreshRequest,
    VmfSceneIoService,
)

from .editor_session import EditorSession
from .scene_controller import SceneController

FacePickMode = Literal["off", "eyedropper", "paint"]


@dataclass(frozen=True)
class VmfMaterialInventorySnapshot:
    """Immutable worker snapshot for off-main-thread VMF material & ``MaterialCatalog`` inventory."""

    job_id: int
    request: VmfMaterialInventoryRequest
    service: VmfSceneIoService
    expected_backend_id: int
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def execute(self) -> VmfMaterialInventory:
        return self.service.collect_material_inventory(self.request)


@dataclass(frozen=True)
class VmfPreviewMaterialRefreshSnapshot:
    """Immutable worker snapshot for off-main-thread VMF preview material batch rebuild."""

    job_id: int
    request: VmfPreviewMaterialRefreshRequest
    service: VmfSceneIoService
    expected_backend_id: int
    expected_material_revision: int
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def execute(self) -> VmfPreviewBuildResult:
        return self.service.refresh_preview_materials(self.request)


@dataclass(frozen=True)
class VmfAutoCubemapPlanSnapshot:
    """Immutable worker snapshot for off-main-thread VMF Auto-``env_cubemap`` planning."""

    job_id: int
    request: VmfAutoCubemapPlanRequest
    service: VmfSceneIoService
    expected_backend_id: int
    replace_previous_auto: bool = True
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def execute(self) -> VmfAutoCubemapPlan:
        return self.service.plan_auto_cubemaps(self.request)


class VmfOptimizationService:
    """Qt-free headless facade for VMF 5a material swaps, 5b lightmap tuning & 5c VIS/cubemaps."""

    def __init__(
        self,
        session: EditorSession,
        vmf_io_service: VmfSceneIoService,
    ) -> None:
        self._session = session
        self._vmf_io = vmf_io_service
        self._face_pick_mode: FacePickMode = "off"
        self._show_vis_helpers_overlay: bool = True
        self._last_inventory: VmfMaterialInventory | None = None
        self._last_picked_face: VmfPickedFaceInfo | None = None

    @property
    def scene_controller(self) -> SceneController:
        return self._session.scene_controller

    @property
    def face_pick_mode(self) -> FacePickMode:
        return self._face_pick_mode

    def set_face_pick_mode(self, mode: FacePickMode) -> None:
        if mode in ("off", "eyedropper", "paint"):
            self._face_pick_mode = mode

    @property
    def show_vis_helpers_overlay(self) -> bool:
        return self._show_vis_helpers_overlay

    def set_show_vis_helpers_overlay(self, visible: bool) -> None:
        self._show_vis_helpers_overlay = bool(visible)

    @property
    def last_inventory(self) -> VmfMaterialInventory | None:
        return self._last_inventory

    def set_last_inventory(self, inv: VmfMaterialInventory | None) -> None:
        self._last_inventory = inv

    @property
    def last_picked_face(self) -> VmfPickedFaceInfo | None:
        return self._last_picked_face

    def clear_transient_state(self) -> None:
        self._face_pick_mode = "off"
        self._last_inventory = None
        self._last_picked_face = None

    # ------------------------------------------------------------------ 5a: Material Inventory & Swap

    def capture_material_inventory_snapshot(
        self,
        *,
        job_id: int,
        include_catalog_candidates: bool = True,
        cancel_event: Event | None = None,
    ) -> VmfMaterialInventorySnapshot:
        be = self.scene_controller.vmf_backend
        if be is None:
            raise ValueError("No VMF scene is currently open.")
        req = VmfMaterialInventoryRequest(
            backend=be,
            game_dir=self._session.game_dir,
            include_catalog_candidates=bool(include_catalog_candidates),
        )
        return VmfMaterialInventorySnapshot(
            job_id=int(job_id),
            request=req,
            service=self._vmf_io,
            expected_backend_id=id(be),
            cancel_event=cancel_event if cancel_event is not None else Event(),
        )

    def capture_preview_material_refresh_snapshot(
        self,
        *,
        job_id: int,
        max_texture_px: int = 512,
        cancel_event: Event | None = None,
    ) -> VmfPreviewMaterialRefreshSnapshot:
        be = self.scene_controller.vmf_backend
        if be is None:
            raise ValueError("No VMF scene is currently open.")
        req = VmfPreviewMaterialRefreshRequest(
            backend=be,
            existing_package=self._session.vmf_preview_package,
            game_dir=self._session.game_dir,
            max_texture_px=max_texture_px,
        )
        return VmfPreviewMaterialRefreshSnapshot(
            job_id=int(job_id),
            request=req,
            service=self._vmf_io,
            expected_backend_id=id(be),
            expected_material_revision=be.material_revision,
            cancel_event=cancel_event if cancel_event is not None else Event(),
        )

    def pick_face(
        self,
        side_id: int,
        hit_xyz: tuple[float, float, float],
        *,
        surface_kind: str = "world_brush",
    ) -> VmfPickedFaceInfo | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        info = pick_face_from_backend(be, side_id=side_id, hit_xyz=hit_xyz, surface_kind=surface_kind)
        self._last_picked_face = info
        return info

    def apply_global_material_swap(self, source_material: str, target_material: str) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        nxt = upsert_global_material_swap(be.overlay, source_material, target_material)
        if nxt == be.overlay:
            return False
        be.apply_overlay(nxt, record_history=True)
        return True

    def apply_side_material_override(
        self,
        side_id: int,
        target_material: str,
        *,
        source_material: str = "",
    ) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        nxt = upsert_side_material_override(
            be.overlay,
            side_id,
            target_material,
            source_material=source_material,
        )
        if nxt == be.overlay:
            return False
        be.apply_overlay(nxt, record_history=True)
        return True

    def remove_material_override(
        self,
        *,
        scope: FaceMaterialScope,
        source_material: str = "",
        side_id: int | None = None,
    ) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        nxt = remove_face_material_override(
            be.overlay,
            scope=scope,
            source_material=source_material,
            side_id=side_id,
        )
        if nxt == be.overlay:
            return False
        be.apply_overlay(nxt, record_history=True)
        return True

    def get_side_uv_override(self, side_id: int) -> FaceMaterialOverride | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        return get_side_material_override(be.overlay, side_id)

    def apply_side_uv_override(
        self,
        side_id: int,
        base_material: str,
        *,
        u_shift: float | None = None,
        v_shift: float | None = None,
        u_scale: float | None = None,
        v_scale: float | None = None,
        rotation_deg: float | None = None,
        record_history: bool = True,
    ) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        nxt = upsert_side_uv_override(
            be.overlay,
            side_id,
            base_material,
            u_shift=u_shift,
            v_shift=v_shift,
            u_scale=u_scale,
            v_scale=v_scale,
            rotation_deg=rotation_deg,
        )
        tx_key = f"face_uv:{int(side_id)}"
        has_matching_preview = (
            be.history.has_active_preview and be.history.active_preview_key == tx_key
        )
        if nxt == be.overlay and not (record_history and has_matching_preview):
            return False
        be.apply_overlay(nxt, record_history=bool(record_history), preview_key=tx_key)
        return True

    def clear_material_overrides(self) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        nxt = clear_face_material_overrides(be.overlay)
        if nxt == be.overlay:
            return False
        be.apply_overlay(nxt, record_history=True)
        return True

    # ------------------------------------------------------------------ 5b: Displacement Lightmap Tuning

    def plan_displacement_lightmap_optimization(
        self,
        *,
        playable_scale: int = 16,
        cliff_scale: int = 32,
        outer_scale: int = 64,
        max_lightmap_dim: int = 124,
    ) -> VmfLightmapOptimizationPlan | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        return plan_vmf_displacement_lightmap_optimization(
            be,
            playable_scale=playable_scale,
            cliff_scale=cliff_scale,
            outer_scale=outer_scale,
            max_lightmap_dim=max_lightmap_dim,
        )

    def apply_displacement_lightmap_optimization(
        self,
        plan: VmfLightmapOptimizationPlan,
        *,
        vbsp_violations_only: bool = False,
    ) -> int:
        be = self.scene_controller.vmf_backend
        if be is None:
            return 0
        ovs = plan.to_overrides(only_changed=True, vbsp_violations_only=vbsp_violations_only)
        if not ovs and not vbsp_violations_only and not be.overlay.face_lightmap_overrides:
            return 0
        nxt = apply_lightmap_overrides_to_overlay(
            be.overlay,
            ovs,
            replace_existing=not vbsp_violations_only,
        )
        if nxt == be.overlay:
            return 0
        be.apply_overlay(nxt, record_history=True)
        return len(ovs)

    def clear_lightmap_overrides(self) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        nxt = clear_lightmap_overrides(be.overlay)
        if nxt == be.overlay:
            return False
        be.apply_overlay(nxt, record_history=True)
        return True

    # ------------------------------------------------------------------ 5c: VIS Helpers & Auto-Cubemaps

    def plan_vis_helpers(
        self,
        *,
        include_blockers: bool = True,
        include_hint_plane: bool = True,
        include_visclusters: bool = True,
        blocker_clearance_hu: float = 32.0,
        blocker_min_relief_hu: float = 192.0,
        blocker_max_solids: int = 96,
        hint_plane_z_override: float | None = None,
        viscluster_max_span_hu: float = 8192.0,
        viscluster_max_entities: int = 16,
    ) -> VmfVisHelperPlan | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        return plan_vmf_vis_helpers(
            be,
            include_blockers=include_blockers,
            include_hint_plane=include_hint_plane,
            include_visclusters=include_visclusters,
            blocker_clearance_hu=blocker_clearance_hu,
            blocker_min_relief_hu=blocker_min_relief_hu,
            blocker_max_solids=blocker_max_solids,
            hint_plane_z_override=hint_plane_z_override,
            viscluster_max_span_hu=viscluster_max_span_hu,
            viscluster_max_entities=viscluster_max_entities,
        )

    def apply_vis_helper_plan(
        self,
        plan: VmfVisHelperPlan,
        *,
        replace_existing: bool = True,
    ) -> int:
        be = self.scene_controller.vmf_backend
        if be is None:
            return 0
        nxt = upsert_vis_helper_volumes(be.overlay, plan.volumes, replace_existing=replace_existing)
        if nxt == be.overlay:
            return 0
        be.apply_overlay(nxt, record_history=True)
        return len(plan.volumes)

    def add_custom_vis_helper(
        self,
        kind: VisHelperKind,
        bounds_min: tuple[float, float, float],
        bounds_max: tuple[float, float, float],
        *,
        label: str = "",
    ) -> VmfVisHelperVolume | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        vid = next_vis_helper_id(be.overlay.vis_helper_volumes, kind)
        vol = VmfVisHelperVolume(
            volume_id=vid,
            kind=kind,
            bounds_min=bounds_min,
            bounds_max=bounds_max,
            label=label or f"Custom {kind} ({vid})",
        )
        nxt = upsert_vis_helper_volumes(be.overlay, (vol,), replace_existing=False)
        if nxt == be.overlay:
            return None
        be.apply_overlay(nxt, record_history=True)
        return vol

    def remove_vis_helpers(self, volume_ids: Sequence[str]) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        nxt = remove_vis_helper_volumes(be.overlay, volume_ids)
        if nxt == be.overlay:
            return False
        be.apply_overlay(nxt, record_history=True)
        return True

    def clear_vis_helpers(self) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        nxt = clear_vis_helper_volumes(be.overlay)
        if nxt == be.overlay:
            return False
        be.apply_overlay(nxt, record_history=True)
        return True

    def capture_auto_cubemap_plan_snapshot(
        self,
        *,
        job_id: int,
        height_offset_hu: float = 96.0,
        cubemap_size: int = 0,
        min_spacing_hu: float | None = None,
        max_cubemaps: int | None = None,
        avoid_existing_cubemaps: bool = True,
        replace_previous_auto: bool = True,
        cancel_event: Event | None = None,
    ) -> VmfAutoCubemapPlanSnapshot:
        be = self.scene_controller.vmf_backend
        if be is None:
            raise ValueError("No VMF scene is currently open.")
        req = VmfAutoCubemapPlanRequest(
            backend=be,
            height_offset_hu=float(height_offset_hu),
            cubemap_size=int(cubemap_size),
            min_spacing_hu=float(min_spacing_hu) if min_spacing_hu is not None else None,
            max_cubemaps=int(max_cubemaps) if max_cubemaps is not None else None,
            avoid_existing_cubemaps=bool(avoid_existing_cubemaps),
        )
        return VmfAutoCubemapPlanSnapshot(
            job_id=int(job_id),
            request=req,
            service=self._vmf_io,
            expected_backend_id=id(be),
            replace_previous_auto=bool(replace_previous_auto),
            cancel_event=cancel_event if cancel_event is not None else Event(),
        )

    def apply_auto_cubemap_plan(
        self,
        plan: VmfAutoCubemapPlan,
        *,
        replace_previous_auto: bool = True,
    ) -> tuple[str, ...]:
        be = self.scene_controller.vmf_backend
        if be is None:
            return ()
        nxt, created = apply_auto_cubemap_plan_to_overlay(
            be.overlay,
            plan,
            replace_previous_auto=replace_previous_auto,
        )
        if nxt == be.overlay:
            return ()
        be.apply_overlay(nxt, record_history=True)
        if created:
            self.scene_controller.select_objects(created, primary_id=created[0])
        return created

    def clear_auto_cubemaps(self) -> int:
        be = self.scene_controller.vmf_backend
        if be is None:
            return 0
        nxt, removed = clear_auto_cubemaps_from_overlay(be.overlay)
        if removed <= 0 or nxt == be.overlay:
            return 0
        be.apply_overlay(nxt, record_history=True)
        return removed


__all__ = [
    "FacePickMode",
    "VmfAutoCubemapPlanSnapshot",
    "VmfMaterialInventorySnapshot",
    "VmfOptimizationService",
    "VmfPreviewMaterialRefreshSnapshot",
]
