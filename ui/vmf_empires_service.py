"""Qt-free headless orchestration service for VMF 4 Empires gameplay, I/O & balance tools.

Keeps ``ui/vmf_editing_service.py`` and ``ui/workspace_coordinator.py`` well below their
line-count ratchets while staying 100% free of Qt, widgets, and OpenGL so every VMF 4
workflow is testable headlessly and async minimap/config exports run cleanly off-main-thread.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import random

from core.stock_prop_scaling import (
    is_identity_prop_scale,
    parse_prop_skin_index,
    validate_scalable_stock_prop,
)
from threading import Event
from typing import Any, Literal, Sequence

from core.scene import (
    AddedEntity,
    EntityOutputEntry,
    IoPickedTargetResult,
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
    mirror_added_entities_in_overlay,
    mirror_selection_in_overlay,
    place_catalog_entry_or_prefab,
    read_vmf_empires_map_setup,
    remove_entity_output_from_overlay,
    resolve_entity_connections,
    resolve_incoming_connections,
    resolve_io_picked_target,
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
        self._io_pick_active: bool = False
        self._detached_mirror_axis: VmfMirrorAxis = VmfMirrorAxis(enabled=False)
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
    def io_pick_active(self) -> bool:
        return self._io_pick_active

    def set_io_pick_active(self, active: bool) -> None:
        self._io_pick_active = bool(active)

    def pick_io_target(
        self,
        object_id: str,
        *,
        auto_assign_targetname: bool = True,
    ) -> IoPickedTargetResult | None:
        """Resolve a 2D/3D I/O Pipette click into targetname + FGD inputs (auto-naming in 1 Undo if needed)."""
        be = self.scene_controller.vmf_backend
        if be is None:
            self._io_pick_active = False
            return None
        res, updated_doc = resolve_io_picked_target(
            be, object_id, auto_assign_targetname=bool(auto_assign_targetname)
        )
        self._io_pick_active = False
        if res is None:
            return None
        if updated_doc is not None and updated_doc != be.overlay:
            be.apply_overlay(updated_doc, record_history=True)
        return res

    @property
    def mirror_axis(self) -> VmfMirrorAxis:
        be = self.scene_controller.vmf_backend
        if be is not None:
            return be.mirror_axis
        return self._detached_mirror_axis

    def set_mirror_axis(self, axis: VmfMirrorAxis) -> None:
        be = self.scene_controller.vmf_backend
        if be is not None:
            be.set_mirror_axis(axis)
        else:
            self._detached_mirror_axis = axis

    def clear_transient_state(self) -> None:
        self._io_pick_active = False
        self._last_placement_result = None
        self._detached_mirror_axis = VmfMirrorAxis(enabled=False)

    @property
    def last_placement_result(self) -> VmfPrefabPlacementResult | None:
        return self._last_placement_result

    # ------------------------------------------------------------------ 4a: Map Setup & Minimap/Config Export

    def read_map_setup(self) -> VmfEmpiresMapSetup | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        return read_vmf_empires_map_setup(be)

    def apply_empires_params(self, params: VmfEmpiresParams, *, record_history: bool = True) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        had_preview = be.history.has_active_preview
        nxt = apply_empires_params_to_overlay(be, params)
        if nxt == be.overlay and not (record_history and had_preview):
            return False
        be.apply_overlay(nxt, record_history=record_history, preview_key="empires_params")
        return True

    def apply_empires_overview(
        self,
        overview: VmfEmpiresOverviewSpec,
        *,
        record_history: bool = True,
    ) -> bool:
        be = self.scene_controller.vmf_backend
        if be is None:
            return False
        had_preview = be.history.has_active_preview
        nxt = apply_empires_overview_to_overlay(be, overview)
        if nxt == be.overlay and not (record_history and had_preview):
            return False
        be.apply_overlay(nxt, record_history=record_history, preview_key="empires_overview")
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
        z_offset_hu: float = 0.0,
        scale: float = 1.0,
    ) -> SceneObject | None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return None
        eff_z = z
        if eff_z is None and abs(float(z_offset_hu)) > 1e-4:
            hit = be.surface.sample_ground(float(x), float(y))
            base_z = float(hit.z) if hit is not None else float(be.surface.bounds.min_z)
            eff_z = base_z + float(z_offset_hu)
        elif eff_z is not None:
            eff_z = float(eff_z) + float(z_offset_hu)
        res = place_catalog_entry_or_prefab(
            be,
            entry,
            x,
            y,
            z=eff_z,
            yaw_deg=yaw_deg,
            mirror_axis=self.mirror_axis if self.mirror_axis.enabled else None,
            scale=scale,
        )
        self._last_placement_result = res
        if not res.primary_object_ids:
            return None
        primary_id = res.primary_object_ids[0]
        self.scene_controller.select_objects(res.all_object_ids, primary_id=primary_id)
        return be.objects.get(primary_id)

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
        """Scatter a deterministic ground-snapped VMF prop cluster in 1 atomic Undo step."""
        be = self.scene_controller.vmf_backend
        if be is None:
            return ()
        n = max(1, min(24, int(count)))
        rad = max(32.0, float(radius_hu))
        seed_val = (int(round(float(x))) * 73856093) ^ (int(round(float(y))) * 19349663) ^ (len(be.overlay.added_entities) * 83492791)
        rng = random.Random(seed_val)
        doc = be.overlay
        created_entities: list[AddedEntity] = []
        created_ids: list[str] = []
        base_kv = tuple((str(k), str(v)) for k, v in entry.default_keyvalues)
        eff_scale = 1.0
        if not is_identity_prop_scale(scale) and entry.classname.strip().lower() == "prop_static":
            eff_scale = validate_scalable_stock_prop(
                entry.classname, entry.model, scale, skin=parse_prop_skin_index(None, base_kv), require_model=True, strict_grid=False
            )
        for i in range(n):
            angle = (2.0 * math.pi * i / float(n)) + rng.uniform(-0.35, 0.35)
            dist = 0.0 if i == 0 else rad * math.sqrt(rng.uniform(0.15, 1.0))
            px = float(x) + math.cos(angle) * dist
            py = float(y) + math.sin(angle) * dist
            hit = be.surface.sample_ground(px, py, ref_z=z)
            pz = (float(hit.z) if hit is not None else (float(z) if z is not None else float(be.surface.bounds.min_z))) + float(z_offset_hu)
            yaw = round(rng.uniform(0.0, 359.0), 1)
            eid = doc.next_added_entity_id()
            ent = AddedEntity(
                entity_id=eid,
                classname=entry.classname,
                origin=(px, py, pz),
                angles=(0.0, yaw, 0.0),
                model=entry.model,
                keyvalues=base_kv,
                kind=entry.kind,
                scale=eff_scale,
            )
            doc = doc.with_added_entity(ent)
            created_entities.append(ent)
            created_ids.append(eid)
        if not created_ids:
            return ()
        axis = self.mirror_axis
        if axis.enabled:
            doc, mirrored = mirror_added_entities_in_overlay(
                doc, be.surface, created_entities, axis
            )
            created_ids.extend(mirrored)
        be.apply_overlay(doc, record_history=True)
        self.scene_controller.select_objects(created_ids, primary_id=created_ids[0])
        self.scene_controller.notify_vmf_overlay_mutated()
        return tuple(obj for oid in created_ids if (obj := be.objects.get(oid)) is not None)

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
        be.set_mirror_axis(detected)
        return detected

    def mirror_selected_objects(self, object_ids: Sequence[object] | None = None) -> tuple[object, ...]:
        be = self.scene_controller.vmf_backend
        if be is None:
            return ()
        def_map = {d.asset_id: d for d in self._session.project_controller.draft_state.mprefab_definitions}
        if object_ids is not None:
            items = tuple(object_ids)
            if not items:
                return ()
            nxt, created = mirror_selection_in_overlay(be, items, self.mirror_axis, definitions_by_id=def_map)
            if not created or nxt == be.overlay:
                return ()
            be.apply_overlay(nxt, record_history=True)
            if all(isinstance(x, str) for x in created):
                self.scene_controller.select_objects(created, primary_id=created[0])  # type: ignore[arg-type]
            else:
                self.scene_controller.select_refs(created, primary_ref=created[0])  # type: ignore[arg-type]
            self.scene_controller.notify_vmf_overlay_mutated()
            return created
        sel_refs = self.scene_controller.selected_refs
        if not sel_refs:
            return ()
        nxt, created_refs = mirror_selection_in_overlay(
            be, sel_refs, self.mirror_axis, definitions_by_id=def_map, return_refs=True
        )
        if not created_refs or nxt == be.overlay:
            return ()
        be.apply_overlay(nxt, record_history=True)
        self.scene_controller.select_refs(created_refs, primary_ref=created_refs[0])
        self.scene_controller.notify_vmf_overlay_mutated()
        if all(r.kind == "entity" for r in created_refs):
            return tuple(r.item_id for r in created_refs)
        return created_refs


__all__ = [
    "IoOverlayScope",
    "VmfEmpiresService",
    "VmfMinimapConfigExportSnapshot",
]
