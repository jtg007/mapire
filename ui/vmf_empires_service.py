"""Qt-free headless orchestration service for VMF 4 Empires gameplay, I/O & balance tools.

Keeps ``ui/vmf_editing_service.py`` and ``ui/workspace_coordinator.py`` well below their
line-count ratchets while staying 100% free of Qt, widgets, and OpenGL so every VMF 4
workflow is testable headlessly and async minimap/config exports run cleanly off-main-thread.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import Any, Literal, Sequence

from core.scene import (
    EntityOutputEntry,
    PlaceableCatalogEntry,
    ResolvedEntityOutput,
    SceneObject,
    VmfBalanceAuditReport,
    VmfEmpiresMapSetup,
    VmfEmpiresOverviewSpec,
    VmfEmpiresParams,
    VmfIoGraph,
    VmfMirrorAxis,
    VmfPrefabPlacementResult,
    add_entity_output_to_overlay,
    apply_empires_overview_to_overlay,
    apply_empires_params_to_overlay,
    audit_vmf_spawns_and_balance,
    auto_detect_mirror_axis,
    build_unstick_spawns_overlay,
    build_vmf_io_graph,
    compute_auto_overview_bounds,
    detect_broken_io_targets,
    mirror_selection_in_overlay,
    place_catalog_entry_or_prefab,
    read_vmf_empires_map_setup,
    remove_entity_output_from_overlay,
    resolve_entity_connections,
    resolve_incoming_connections,
    restore_base_output_in_overlay,
    update_entity_output_in_overlay,
)
from source.vmf_scene.minimap_bridge import (
    VmfMinimapConfigExportRequest,
    VmfMinimapConfigExportResult,
)
from source.vmf_scene_io_service import VmfSceneIoService

from .editor_session import EditorSession
from .scene_controller import SceneController

IoOverlayScope = Literal["selected", "all", "broken", "off"]


@dataclass(frozen=True)
class VmfMinimapConfigExportSnapshot:
    """Immutable Phase-1 worker snapshot for off-main-thread Empires minimap + config export."""

    job_id: int
    request: VmfMinimapConfigExportRequest
    service: VmfSceneIoService
    expected_backend_id: int
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def execute(self) -> VmfMinimapConfigExportResult:
        return self.service.export_minimap_and_config(self.request)


class VmfEmpiresService:
    """Qt-free headless facade for VMF 4a–4d Empires gameplay, prefabs, I/O & balance."""

    def __init__(
        self,
        session: EditorSession,
        vmf_io_service: VmfSceneIoService,
    ) -> None:
        self._session = session
        self._vmf_io = vmf_io_service
        self._io_overlay_scope: IoOverlayScope = "selected"
        self._mirror_axis: VmfMirrorAxis = VmfMirrorAxis(enabled=False)
        self._last_placement_result: VmfPrefabPlacementResult | None = None

    @property
    def scene_controller(self) -> SceneController:
        return self._session.scene_controller

    @property
    def io_overlay_scope(self) -> IoOverlayScope:
        return self._io_overlay_scope

    def set_io_overlay_scope(self, scope: IoOverlayScope) -> None:
        if scope in ("selected", "all", "broken", "off"):
            self._io_overlay_scope = scope

    @property
    def mirror_axis(self) -> VmfMirrorAxis:
        return self._mirror_axis

    def set_mirror_axis(self, axis: VmfMirrorAxis) -> None:
        self._mirror_axis = axis

    @property
    def last_placement_result(self) -> VmfPrefabPlacementResult | None:
        return self._last_placement_result

    # ------------------------------------------------------------------ 4a: Map Setup & Minimap/Config Export

    def read_map_setup(self) -> VmfEmpiresMapSetup | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        return read_vmf_empires_map_setup(be)

    def apply_empires_params(self, params: VmfEmpiresParams) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        nxt = apply_empires_params_to_overlay(be, params)
        if nxt == be.overlay:
            return False
        be.apply_overlay(nxt, record_history=True)
        return True

    def apply_empires_overview(self, overview: VmfEmpiresOverviewSpec) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        nxt = apply_empires_overview_to_overlay(be, overview)
        if nxt == be.overlay:
            return False
        be.apply_overlay(nxt, record_history=True)
        return True

    def auto_fit_overview(self) -> VmfEmpiresOverviewSpec | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        auto = compute_auto_overview_bounds(be.surface.bounds)
        nxt = apply_empires_overview_to_overlay(be, auto)
        if nxt != be.overlay:
            be.apply_overlay(nxt, record_history=True)
        return auto

    def capture_minimap_config_export_snapshot(
        self,
        *,
        job_id: int,
        map_name: str = "",
        output_root: str | Path | None = None,
        also_deploy_to_game_dir: bool = False,
        map_config_text: str | None = None,
        topdown_rgb: Any = None,
        cancel_event: Event | None = None,
    ) -> VmfMinimapConfigExportSnapshot:
        be = self.scene_controller.vmf_backend
        if be is None:
            raise ValueError("No VMF scene is currently open.")
        req = VmfMinimapConfigExportRequest(
            backend=be,
            map_name=map_name,
            output_root=Path(output_root) if output_root is not None else None,
            game_dir=self._session.game_dir,
            also_deploy_to_game_dir=bool(also_deploy_to_game_dir),
            map_config_text=map_config_text,
            topdown_rgb=topdown_rgb,
        )
        return VmfMinimapConfigExportSnapshot(
            job_id=int(job_id),
            request=req,
            service=self._vmf_io,
            expected_backend_id=id(be),
            cancel_event=cancel_event if cancel_event is not None else Event(),
        )

    # ------------------------------------------------------------------ 4b + 4d: Prefab & Mirrored Placement

    def place_catalog_entry(
        self,
        entry: PlaceableCatalogEntry,
        x: float,
        y: float,
        *,
        z: float | None = None,
        yaw_deg: float = 0.0,
    ) -> SceneObject | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        res = place_catalog_entry_or_prefab(
            be,
            entry,
            x,
            y,
            z=z,
            yaw_deg=yaw_deg,
            mirror_axis=self._mirror_axis if self._mirror_axis.enabled else None,
        )
        self._last_placement_result = res
        if not res.primary_object_ids:
            return None
        primary_id = res.primary_object_ids[0]
        self.scene_controller.select_objects(res.all_object_ids, primary_id=primary_id)
        return be.objects.get(primary_id)

    # ------------------------------------------------------------------ 4c: Entity I/O Graph & Overrides

    def resolve_connections(
        self,
        object_id: str | None = None,
        *,
        include_removed: bool = True,
    ) -> tuple[ResolvedEntityOutput, ...]:
        be = self.scene_controller.vmf_backend
        oid = object_id or self.scene_controller.selected_object_id
        if be is None or not oid:
            return ()
        return resolve_entity_connections(be, oid, include_removed=include_removed)

    def resolve_incoming(self, object_id: str | None = None) -> tuple[ResolvedEntityOutput, ...]:
        be = self.scene_controller.vmf_backend
        oid = object_id or self.scene_controller.selected_object_id
        if be is None or not oid:
            return ()
        return resolve_incoming_connections(be, oid)

    def build_io_graph(
        self,
        *,
        scope: IoOverlayScope | None = None,
        selected_object_ids: Sequence[str] | None = None,
    ) -> VmfIoGraph:
        be = self.scene_controller.vmf_backend
        if be is None:
            return VmfIoGraph(links=(), broken_outputs=(), all_targetnames=(), total_output_count=0)
        eff_scope = scope if scope is not None else self._io_overlay_scope
        sel_ids = (
            tuple(selected_object_ids)
            if selected_object_ids is not None
            else self.scene_controller.selected_object_ids
        )
        return build_vmf_io_graph(be, selected_object_ids=sel_ids, scope=eff_scope)

    def detect_broken_io_targets(self) -> tuple[ResolvedEntityOutput, ...]:
        be = self.scene_controller.vmf_backend
        if be is None:
            return ()
        return detect_broken_io_targets(be)

    def add_entity_output(self, object_id: str, entry: EntityOutputEntry) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        nxt = add_entity_output_to_overlay(be, object_id, entry)
        if nxt is None or nxt == be.overlay:
            return False
        be.apply_overlay(nxt, record_history=True)
        return True

    def update_entity_output(
        self,
        object_id: str,
        entry: EntityOutputEntry,
        *,
        base_index: int | None = None,
        override_entry_id: str = "",
        added_index: int | None = None,
    ) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        nxt = update_entity_output_in_overlay(
            be,
            object_id,
            entry,
            base_index=base_index,
            override_entry_id=override_entry_id,
            added_index=added_index,
        )
        if nxt is None or nxt == be.overlay:
            return False
        be.apply_overlay(nxt, record_history=True)
        return True

    def remove_entity_output(
        self,
        object_id: str,
        *,
        base_index: int | None = None,
        override_entry_id: str = "",
        added_index: int | None = None,
    ) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        nxt = remove_entity_output_from_overlay(
            be,
            object_id,
            base_index=base_index,
            override_entry_id=override_entry_id,
            added_index=added_index,
        )
        if nxt is None or nxt == be.overlay:
            return False
        be.apply_overlay(nxt, record_history=True)
        return True

    def restore_base_output(self, object_id: str, base_index: int) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        nxt = restore_base_output_in_overlay(be, object_id, base_index)
        if nxt is None or nxt == be.overlay:
            return False
        be.apply_overlay(nxt, record_history=True)
        return True

    # ------------------------------------------------------------------ 4d: Spawn/Balance Audit & Symmetry

    def audit_spawns_and_balance(self) -> VmfBalanceAuditReport | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        return audit_vmf_spawns_and_balance(be)

    def unstick_spawns(self, *, lift_hu: float = 8.0) -> int:
        be = self.scene_controller.vmf_backend
        if be is None:
            return 0
        nxt, fixed = build_unstick_spawns_overlay(be, lift_hu=lift_hu)
        if fixed <= 0 or nxt == be.overlay:
            return 0
        be.apply_overlay(nxt, record_history=True)
        return fixed

    def auto_detect_mirror_axis(self) -> VmfMirrorAxis | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        detected = auto_detect_mirror_axis(be)
        self._mirror_axis = detected
        return detected

    def mirror_selected_objects(self, object_ids: Sequence[str] | None = None) -> tuple[str, ...]:
        be = self.scene_controller.vmf_backend
        if be is None:
            return ()
        ids = tuple(object_ids) if object_ids is not None else self.scene_controller.selected_object_ids
        if not ids:
            return ()
        nxt, created = mirror_selection_in_overlay(be, ids, self._mirror_axis)
        if not created or nxt == be.overlay:
            return ()
        be.apply_overlay(nxt, record_history=True)
        self.scene_controller.select_objects(created, primary_id=created[0])
        return created


__all__ = [
    "IoOverlayScope",
    "VmfEmpiresService",
    "VmfMinimapConfigExportSnapshot",
]
