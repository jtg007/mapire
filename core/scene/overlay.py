"""Non-destructive VMF overlay sidecar document (``*.mapire.json``), reconciliation & undo history (D-161).

Pure Python only — no Qt, ``srctools``, Steam/Empires paths, or VMF text generation.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Sequence

from ..block_zones import VmfBlockVolume
from ..brush_entities import (
    BrushEntityRecord,
    next_brush_entity_id,
    prune_orphaned_brush_entities,
    upsert_brush_entity,
)
from ..convex_brush import (
    ConvexBrush,
    next_convex_brush_id,
    remove_convex_brushes,
    upsert_convex_brush,
)
from ..mprefab import VmfMprefabInstance, extract_vmf_mprefabs
from ..mprefab_scaling import is_identity_scale, validate_mprefab_scale
from ..structural_grid_guard import normalize_structural_grid_hu
from .overlay_history import (
    EntityOverrideOp,
    OverlayConflict,
    OverlayHistory,
    OverlayReconciliation,
    default_sidecar_path,
    load_overlay_sidecar,
    reconcile_overlay_with_base,
    save_overlay_sidecar,
)
from .overlay_types import (
    AddedEntity,
    EntityOverride,
    ProceduralZone,
    VmfCameraBookmark,
    _IO_OP_ORDER,
    _OVERRIDE_OP_ORDER,
    _VALID_OPS,
    _canonical_dict_entries,
    _dict_entry_sort_key,
    _kv_pairs,
    _vec3,
    merge_kv_case_insensitive,
)
from .vmf_atmosphere import VmfWorldOverrides
from .vmf_balance_audit import VmfMirrorAxis
from .vmf_cordon import VmfCordonBox
from .vmf_io_graph import EntityIoOverride
from .vmf_lightmap_opt import FaceLightmapOverride
from .vmf_materials import FaceMaterialOverride
from .vmf_rebase import EntityFingerprint
from .vmf_routes import VmfOverlayRoute
from .vmf_sanitizer import VmfSanitizerConfig
from .vmf_structures import (
    VmfBrushStructure,
    VmfPrefabInstance,
    extract_vmf_instances,
    extract_vmf_structures,
)
from .vmf_vis_helpers import VmfVisHelperVolume
from .vmf_world_brush_thaw import ReplacedSolidFingerprint

OVERLAY_SCHEMA_VERSION = 1

_NEXT_OVERLAY_DOC_REVISION: int = 0


@dataclass(frozen=True)
class VmfOverlayDocument:
    """Complete immutable sidecar document (``*.mapire.json``) for a loaded VMF."""

    source_vmf: str
    source_vmf_sha256: str
    schema_version: int = OVERLAY_SCHEMA_VERSION
    entity_overrides: tuple[EntityOverride, ...] = ()
    added_entities: tuple[AddedEntity, ...] = ()
    procedural_zones: tuple[ProceduralZone, ...] = ()
    # Preserved future-wave slots (Waves 3 & 4) so forward data is never silently dropped
    displacement_deltas: tuple[dict[str, Any], ...] = ()
    routes: tuple[VmfOverlayRoute, ...] = ()
    brush_group_ops: tuple[dict[str, Any], ...] = ()
    prefab_instances: tuple[dict[str, Any], ...] = ()
    helper_volumes: tuple[dict[str, Any], ...] = ()
    world_overrides: VmfWorldOverrides | None = None
    entity_io_overrides: tuple[EntityIoOverride, ...] = ()
    face_material_overrides: tuple[FaceMaterialOverride, ...] = ()
    face_lightmap_overrides: tuple[FaceLightmapOverride, ...] = ()
    vis_helper_volumes: tuple[VmfVisHelperVolume, ...] = ()
    sanitizer_ops: VmfSanitizerConfig | None = None
    entity_fingerprints: tuple[EntityFingerprint, ...] = ()
    camera_bookmarks: tuple[VmfCameraBookmark, ...] = ()
    cordon: VmfCordonBox | None = None
    mirror_axis: VmfMirrorAxis | None = None
    convex_brushes: tuple[ConvexBrush, ...] = ()
    brush_entities: tuple[BrushEntityRecord, ...] = ()
    replaced_world_solid_ids: tuple[int, ...] = ()
    replaced_solid_fingerprints: tuple[ReplacedSolidFingerprint, ...] = ()
    structural_grid_hu: int | None = None
    _doc_revision: int = field(default=0, init=False, repr=False, compare=False)
    _non_entity_pick_index_3d: Any = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        global _NEXT_OVERLAY_DOC_REVISION
        _NEXT_OVERLAY_DOC_REVISION += 1
        object.__setattr__(self, "_doc_revision", _NEXT_OVERLAY_DOC_REVISION)
        if self.structural_grid_hu is not None:
            object.__setattr__(self, "structural_grid_hu", normalize_structural_grid_hu(self.structural_grid_hu))
        if len(self.entity_overrides) > 1:
            norm_ov = tuple(
                sorted(
                    self.entity_overrides,
                    key=lambda ov: (int(ov.hammer_id), _OVERRIDE_OP_ORDER.get(ov.op, 99)),
                )
            )
            if norm_ov != self.entity_overrides:
                object.__setattr__(self, "entity_overrides", norm_ov)
        if len(self.added_entities) > 1:
            norm_added = tuple(sorted(self.added_entities, key=lambda e: e.entity_id))
            if norm_added != self.added_entities:
                object.__setattr__(self, "added_entities", norm_added)
        if len(self.procedural_zones) > 1:
            norm_zones = tuple(sorted(self.procedural_zones, key=lambda z: z.zone_id))
            if norm_zones != self.procedural_zones:
                object.__setattr__(self, "procedural_zones", norm_zones)
        if len(self.routes) > 1:
            norm_routes = tuple(sorted(self.routes, key=lambda r: r.route_id))
            if norm_routes != self.routes:
                object.__setattr__(self, "routes", norm_routes)
        if len(self.entity_io_overrides) > 1:
            norm_io = tuple(
                sorted(
                    self.entity_io_overrides,
                    key=lambda ov: (
                        int(ov.hammer_id),
                        _IO_OP_ORDER.get(ov.op, 99),
                        -1 if ov.base_index is None else int(ov.base_index),
                        ov.entry_id,
                    ),
                )
            )
            if norm_io != self.entity_io_overrides:
                object.__setattr__(self, "entity_io_overrides", norm_io)
        if len(self.brush_group_ops) > 1:
            norm_bops = _canonical_dict_entries(self.brush_group_ops)
            if norm_bops != self.brush_group_ops:
                object.__setattr__(self, "brush_group_ops", norm_bops)
        if len(self.prefab_instances) > 1:
            norm_prefabs = _canonical_dict_entries(self.prefab_instances)
            if norm_prefabs != self.prefab_instances:
                object.__setattr__(self, "prefab_instances", norm_prefabs)
        if len(self.helper_volumes) > 1:
            norm_helpers = _canonical_dict_entries(self.helper_volumes)
            if norm_helpers != self.helper_volumes:
                object.__setattr__(self, "helper_volumes", norm_helpers)
        if len(self.convex_brushes) > 1:
            norm_brushes = tuple(sorted(self.convex_brushes, key=lambda b: b.brush_id))
            if norm_brushes != self.convex_brushes:
                object.__setattr__(self, "convex_brushes", norm_brushes)
        if len(self.brush_entities) > 1:
            norm_bents = tuple(sorted(self.brush_entities, key=lambda e: e.brush_entity_id))
            if norm_bents != self.brush_entities:
                object.__setattr__(self, "brush_entities", norm_bents)
        if self.replaced_world_solid_ids:
            norm_rep = tuple(sorted({int(s) for s in self.replaced_world_solid_ids}))
            if norm_rep != self.replaced_world_solid_ids:
                object.__setattr__(self, "replaced_world_solid_ids", norm_rep)
        if len(self.replaced_solid_fingerprints) > 1:
            norm_rfps = tuple(sorted(self.replaced_solid_fingerprints, key=lambda f: f.solid_id))
            if norm_rfps != self.replaced_solid_fingerprints:
                object.__setattr__(self, "replaced_solid_fingerprints", norm_rfps)

    @property
    def is_empty(self) -> bool:
        return (
            not self.entity_overrides
            and not self.added_entities
            and not self.procedural_zones
            and not self.displacement_deltas
            and not self.routes
            and not self.brush_group_ops
            and not self.prefab_instances
            and not self.helper_volumes
            and (self.world_overrides is None or self.world_overrides.is_empty)
            and not self.entity_io_overrides
            and not self.face_material_overrides
            and not self.face_lightmap_overrides
            and not self.vis_helper_volumes
            and (self.sanitizer_ops is None or self.sanitizer_ops.is_empty)
            and not self.camera_bookmarks
            and self.cordon is None
            and (self.mirror_axis is None or self.mirror_axis.is_default)
            and not self.convex_brushes
            and not self.brush_entities
            and not self.replaced_world_solid_ids
        )

    def deleted_hammer_ids(self) -> frozenset[int]:
        return frozenset(ov.hammer_id for ov in self.entity_overrides if ov.op == "delete")

    def overrides_for(self, hammer_id: int) -> tuple[EntityOverride, ...]:
        return tuple(ov for ov in self.entity_overrides if ov.hammer_id == hammer_id)

    def next_added_entity_id(self) -> str:
        used = {e.entity_id for e in self.added_entities}
        idx = 1
        while f"add_{idx:04d}" in used:
            idx += 1
        return f"add_{idx:04d}"

    def next_zone_id(self) -> str:
        used = {z.zone_id for z in self.procedural_zones}
        idx = 1
        while f"zone_{idx:02d}" in used:
            idx += 1
        return f"zone_{idx:02d}"

    def with_entity_move(
        self,
        hammer_id: int,
        origin: tuple[float, float, float] | None = None,
        angles: tuple[float, float, float] | None = None,
    ) -> "VmfOverlayDocument":
        """Upsert a ``move`` override for ``hammer_id`` (preserves any existing ``set_kv``)."""
        existing_move = next(
            (ov for ov in self.entity_overrides if ov.hammer_id == hammer_id and ov.op == "move"),
            None,
        )
        new_origin = origin if origin is not None else (existing_move.origin if existing_move else None)
        new_angles = angles if angles is not None else (existing_move.angles if existing_move else None)
        kept = [
            ov
            for ov in self.entity_overrides
            if not (ov.hammer_id == hammer_id and ov.op in ("move", "delete"))
        ]
        kept.append(EntityOverride(hammer_id=int(hammer_id), op="move", origin=new_origin, angles=new_angles))
        return replace(self, entity_overrides=tuple(kept))

    def with_entity_scale(self, hammer_id: int, scale: float) -> "VmfOverlayDocument":
        """Upsert or clear (when ``1.00``) a non-destructive uniform ``scale`` override on ``hammer_id``."""
        q_scale = validate_mprefab_scale(scale, strict_grid=False)
        kept = [
            ov
            for ov in self.entity_overrides
            if not (ov.hammer_id == hammer_id and ov.op in ("scale", "delete"))
        ]
        if not is_identity_scale(q_scale):
            kept.append(EntityOverride(hammer_id=int(hammer_id), op="scale", scale=q_scale))
        nxt = tuple(kept)
        return self if nxt == self.entity_overrides else replace(self, entity_overrides=nxt)

    def with_entity_delete(self, hammer_id: int) -> "VmfOverlayDocument":
        """Mark ``hammer_id`` deleted in the overlay (replaces prior move/set_kv/I/O on that ID)."""
        kept = [ov for ov in self.entity_overrides if ov.hammer_id != hammer_id]
        kept.append(EntityOverride(hammer_id=int(hammer_id), op="delete"))
        kept_io = tuple(ov for ov in self.entity_io_overrides if ov.hammer_id != hammer_id)
        return replace(self, entity_overrides=tuple(kept), entity_io_overrides=kept_io)

    def with_entity_set_kv(self, hammer_id: int, values: dict[str, str]) -> "VmfOverlayDocument":
        """Merge ``values`` into a ``set_kv`` override for ``hammer_id`` (case-insensitive keys)."""
        if not values:
            return self
        merged: dict[str, str] = {}
        kept: list[EntityOverride] = []
        for ov in self.entity_overrides:
            if ov.hammer_id == hammer_id and ov.op == "set_kv":
                merged = merge_kv_case_insensitive(merged, ov.values)
            elif ov.hammer_id == hammer_id and ov.op == "delete":
                continue
            else:
                kept.append(ov)
        merged = merge_kv_case_insensitive(merged, values)
        kept.append(
            EntityOverride(
                hammer_id=int(hammer_id),
                op="set_kv",
                values=tuple(sorted(merged.items())),
            )
        )
        return replace(self, entity_overrides=tuple(kept))

    def without_entity_kv(self, hammer_id: int, keys: Iterable[str]) -> "VmfOverlayDocument":
        """Remove specific overridden key(s) from ``hammer_id``'s ``set_kv`` patch, keeping other overrides."""
        drop = frozenset(str(k).strip().lower() for k in keys if str(k).strip())
        if not drop:
            return self
        changed = False
        kept: list[EntityOverride] = []
        for ov in self.entity_overrides:
            if ov.hammer_id == hammer_id and ov.op == "set_kv":
                remaining = tuple((k, v) for k, v in ov.values if str(k).lower() not in drop)
                if len(remaining) != len(ov.values):
                    changed = True
                if remaining:
                    kept.append(EntityOverride(hammer_id=int(hammer_id), op="set_kv", values=remaining))
            else:
                kept.append(ov)
        if not changed:
            return self
        return replace(self, entity_overrides=tuple(kept))

    def without_entity_overrides(self, hammer_id: int) -> "VmfOverlayDocument":
        """Revert all overlay patches (including I/O overrides) on ``hammer_id`` back to the read-only base VMF."""
        kept = tuple(ov for ov in self.entity_overrides if ov.hammer_id != hammer_id)
        kept_io = tuple(ov for ov in self.entity_io_overrides if ov.hammer_id != hammer_id)
        return replace(self, entity_overrides=kept, entity_io_overrides=kept_io)

    def with_entity_io_overrides(self, overrides: Sequence[EntityIoOverride]) -> "VmfOverlayDocument":
        norm = tuple(overrides)
        if norm == self.entity_io_overrides:
            return self
        return replace(self, entity_io_overrides=norm)

    def without_entity_io_overrides(self, hammer_id: int) -> "VmfOverlayDocument":
        kept = tuple(ov for ov in self.entity_io_overrides if ov.hammer_id != hammer_id)
        if len(kept) == len(self.entity_io_overrides):
            return self
        return replace(self, entity_io_overrides=kept)

    def with_added_entity(self, entity: AddedEntity) -> "VmfOverlayDocument":
        kept = [e for e in self.added_entities if e.entity_id != entity.entity_id]
        kept.append(entity)
        return replace(self, added_entities=tuple(kept))

    def without_added_entity(self, entity_id: str) -> "VmfOverlayDocument":
        kept = tuple(e for e in self.added_entities if e.entity_id != entity_id)
        return replace(self, added_entities=kept)

    def with_procedural_zone(self, zone: ProceduralZone) -> "VmfOverlayDocument":
        kept = [z for z in self.procedural_zones if z.zone_id != zone.zone_id]
        kept.append(zone)
        return replace(self, procedural_zones=tuple(kept))

    def without_procedural_zone(self, zone_id: str) -> "VmfOverlayDocument":
        kept = tuple(z for z in self.procedural_zones if z.zone_id != zone_id)
        return replace(self, procedural_zones=kept)

    def with_displacement_deltas(self, deltas: tuple[dict[str, Any], ...]) -> "VmfOverlayDocument":
        return replace(self, displacement_deltas=tuple(copy.deepcopy(d) for d in deltas))

    def next_route_id(self) -> str:
        used = {r.route_id for r in self.routes}
        idx = 1
        while f"route_{idx:03d}" in used:
            idx += 1
        return f"route_{idx:03d}"

    def with_route(self, route: VmfOverlayRoute) -> "VmfOverlayDocument":
        kept = [r for r in self.routes if r.route_id != route.route_id]
        kept.append(route)
        return replace(self, routes=tuple(kept))

    def without_route(self, route_id: str) -> "VmfOverlayDocument":
        kept = tuple(r for r in self.routes if r.route_id != route_id)
        return replace(self, routes=kept)

    def with_routes(self, routes: tuple[VmfOverlayRoute, ...]) -> "VmfOverlayDocument":
        return replace(self, routes=tuple(routes))

    def block_volumes(self) -> tuple[VmfBlockVolume, ...]:
        """Return all typed ``VmfBlockVolume`` entries stored inside ``helper_volumes``."""
        out: list[VmfBlockVolume] = []
        for item in self.helper_volumes:
            parsed = VmfBlockVolume.from_helper_dict(item)
            if parsed is not None:
                out.append(parsed)
        return tuple(out)

    def next_block_volume_id(self) -> str:
        used = {v.volume_id for v in self.block_volumes()}
        idx = 1
        while f"block_{idx:03d}" in used:
            idx += 1
        return f"block_{idx:03d}"

    def with_block_volumes(self, volumes: Sequence[VmfBlockVolume]) -> "VmfOverlayDocument":
        if not volumes:
            return self
        incoming_ids = {v.volume_id for v in volumes}
        kept: list[dict[str, Any]] = []
        for item in self.helper_volumes:
            parsed = VmfBlockVolume.from_helper_dict(item)
            if parsed is not None and parsed.volume_id in incoming_ids:
                continue
            kept.append(item)
        for vol in volumes:
            kept.append(vol.to_helper_dict())
        return replace(self, helper_volumes=tuple(kept))

    def without_block_volumes(self, volume_ids: Iterable[str]) -> "VmfOverlayDocument":
        drop = frozenset(str(v) for v in volume_ids)
        if not drop:
            return self
        kept = tuple(
            item
            for item in self.helper_volumes
            if (parsed := VmfBlockVolume.from_helper_dict(item)) is None or parsed.volume_id not in drop
        )
        if len(kept) == len(self.helper_volumes):
            return self
        return replace(self, helper_volumes=kept)

    def without_all_block_volumes(self) -> "VmfOverlayDocument":
        kept = tuple(item for item in self.helper_volumes if VmfBlockVolume.from_helper_dict(item) is None)
        if len(kept) == len(self.helper_volumes):
            return self
        return replace(self, helper_volumes=kept)

    def with_world_overrides(self, overrides: VmfWorldOverrides | None) -> "VmfOverlayDocument":
        norm = None if (overrides is None or overrides.is_empty) else overrides
        if norm == self.world_overrides:
            return self
        return replace(self, world_overrides=norm)

    def without_world_overrides(self) -> "VmfOverlayDocument":
        if self.world_overrides is None:
            return self
        return replace(self, world_overrides=None)

    def with_face_material_overrides(self, overrides: Sequence[FaceMaterialOverride]) -> "VmfOverlayDocument":
        norm = tuple(sorted(overrides, key=lambda o: o.sort_key()))
        return self if norm == self.face_material_overrides else replace(self, face_material_overrides=norm)

    def with_face_lightmap_overrides(self, overrides: Sequence[FaceLightmapOverride]) -> "VmfOverlayDocument":
        norm = tuple(sorted(overrides, key=lambda o: o.side_id))
        return self if norm == self.face_lightmap_overrides else replace(self, face_lightmap_overrides=norm)

    def with_vis_helper_volumes(self, volumes: Sequence[VmfVisHelperVolume]) -> "VmfOverlayDocument":
        norm = tuple(sorted(volumes, key=lambda v: v.volume_id))
        return self if norm == self.vis_helper_volumes else replace(self, vis_helper_volumes=norm)

    def structures(self) -> tuple[VmfBrushStructure, ...]:
        """Return all typed ``VmfBrushStructure`` entries stored inside ``brush_group_ops``."""
        return extract_vmf_structures(self)

    def prefab_instance_items(self) -> tuple[VmfPrefabInstance, ...]:
        """Return all typed ``VmfPrefabInstance`` entries stored inside ``prefab_instances``."""
        return extract_vmf_instances(self)

    def mprefab_instances(self) -> tuple[VmfMprefabInstance, ...]:
        """Return all typed ``VmfMprefabInstance`` (``kind='mprefab'``) entries inside ``prefab_instances``."""
        return extract_vmf_mprefabs(self)

    def with_sanitizer_ops(self, config: VmfSanitizerConfig | None) -> "VmfOverlayDocument":
        norm = None if (config is None or config.is_empty) else config
        return self if norm == self.sanitizer_ops else replace(self, sanitizer_ops=norm)

    def without_sanitizer_ops(self) -> "VmfOverlayDocument":
        return self if self.sanitizer_ops is None else replace(self, sanitizer_ops=None)

    def with_camera_bookmark(self, bookmark: VmfCameraBookmark) -> "VmfOverlayDocument":
        """Upsert a camera bookmark by slot (1..9), keeping entries deterministically sorted."""
        kept = [bm for bm in self.camera_bookmarks if bm.slot != bookmark.slot]
        kept.append(bookmark)
        norm = tuple(sorted(kept, key=lambda bm: bm.slot))
        return self if norm == self.camera_bookmarks else replace(self, camera_bookmarks=norm)

    def without_camera_bookmark(self, slot: int) -> "VmfOverlayDocument":
        """Remove the camera bookmark in *slot*, if present."""
        target = int(slot)
        kept = tuple(bm for bm in self.camera_bookmarks if bm.slot != target)
        return self if len(kept) == len(self.camera_bookmarks) else replace(self, camera_bookmarks=kept)

    def with_cordon(self, cordon: VmfCordonBox | None) -> "VmfOverlayDocument":
        """Set or clear the persisted Region-Compile Cordon Box."""
        return self if cordon == self.cordon else replace(self, cordon=cordon)

    def without_cordon(self) -> "VmfOverlayDocument":
        return self if self.cordon is None else replace(self, cordon=None)

    def with_mirror_axis(self, axis: VmfMirrorAxis | None) -> "VmfOverlayDocument":
        norm = axis if (axis is not None and not axis.is_default) else None
        return self if norm == self.mirror_axis else replace(self, mirror_axis=norm)

    def next_convex_brush_id(self) -> str:
        return next_convex_brush_id(self.convex_brushes)

    def with_convex_brush(self, brush: ConvexBrush) -> "VmfOverlayDocument":
        nxt = upsert_convex_brush(self.convex_brushes, brush)
        return self if nxt == self.convex_brushes else replace(self, convex_brushes=nxt)

    def with_convex_brushes(self, brushes: Sequence[ConvexBrush]) -> "VmfOverlayDocument":
        cur = self.convex_brushes
        for brush in brushes:
            cur = upsert_convex_brush(cur, brush)
        return self if cur == self.convex_brushes else replace(self, convex_brushes=cur)

    def without_convex_brush(self, brush_id: str) -> "VmfOverlayDocument":
        return self.without_convex_brushes((brush_id,))

    def without_convex_brushes(self, brush_ids: Iterable[str]) -> "VmfOverlayDocument":
        nxt = remove_convex_brushes(self.convex_brushes, brush_ids)
        if len(nxt) == len(self.convex_brushes):
            return self
        nxt_ents = prune_orphaned_brush_entities(nxt, self.brush_entities)
        return replace(self, convex_brushes=nxt, brush_entities=nxt_ents)

    def next_brush_entity_id(self) -> str:
        return next_brush_entity_id(self.brush_entities)

    def brush_entity_by_id(self, brush_entity_id: str) -> BrushEntityRecord | None:
        eid = str(brush_entity_id or "").strip()
        if not eid:
            return None
        return next((e for e in self.brush_entities if e.brush_entity_id == eid), None)

    def with_brush_entity(self, record: BrushEntityRecord) -> "VmfOverlayDocument":
        nxt = upsert_brush_entity(self.brush_entities, record)
        return self if nxt == self.brush_entities else replace(self, brush_entities=nxt)

    def with_brushes_and_entities(
        self,
        brushes: Sequence[ConvexBrush],
        brush_entities: Sequence[BrushEntityRecord],
    ) -> "VmfOverlayDocument":
        norm_b = tuple(brushes)
        norm_e = prune_orphaned_brush_entities(norm_b, brush_entities)
        if norm_b == self.convex_brushes and norm_e == self.brush_entities:
            return self
        return replace(self, convex_brushes=norm_b, brush_entities=norm_e)

    def with_structural_grid_hu(self, grid_hu: int | None) -> "VmfOverlayDocument":
        norm = normalize_structural_grid_hu(grid_hu)
        return self if norm == self.structural_grid_hu else replace(self, structural_grid_hu=norm)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": int(self.schema_version),
            "source_vmf": self.source_vmf,
            "source_vmf_sha256": self.source_vmf_sha256,
            "entity_overrides": [ov.to_dict() for ov in self.entity_overrides],
            "added_entities": [e.to_dict() for e in self.added_entities],
            "procedural_zones": [z.to_dict() for z in self.procedural_zones],
            "displacement_deltas": [copy.deepcopy(d) for d in self.displacement_deltas],
            "brush_group_ops": [copy.deepcopy(b) for b in self.brush_group_ops],
            "prefab_instances": [copy.deepcopy(p) for p in self.prefab_instances],
            "helper_volumes": [copy.deepcopy(h) for h in self.helper_volumes],
        }
        if self.routes:
            payload["routes"] = [r.to_dict() for r in self.routes]
        if self.world_overrides is not None and not self.world_overrides.is_empty:
            payload["world_overrides"] = self.world_overrides.to_dict()
        if self.entity_io_overrides:
            payload["entity_io_overrides"] = [ov.to_dict() for ov in self.entity_io_overrides]
        if self.face_material_overrides:
            payload["face_material_overrides"] = [ov.to_dict() for ov in self.face_material_overrides]
        if self.face_lightmap_overrides:
            payload["face_lightmap_overrides"] = [ov.to_dict() for ov in self.face_lightmap_overrides]
        if self.vis_helper_volumes:
            payload["vis_helper_volumes"] = [v.to_dict() for v in self.vis_helper_volumes]
        if self.sanitizer_ops is not None and not self.sanitizer_ops.is_empty:
            payload["sanitizer_ops"] = self.sanitizer_ops.to_dict()
        if self.entity_fingerprints:
            payload["entity_fingerprints"] = [fp.to_dict() for fp in self.entity_fingerprints]
        if self.camera_bookmarks:
            payload["camera_bookmarks"] = [bm.to_dict() for bm in self.camera_bookmarks]
        if self.cordon is not None:
            payload["cordon"] = self.cordon.to_dict()
        if self.mirror_axis is not None and not self.mirror_axis.is_default:
            payload["mirror_axis"] = self.mirror_axis.to_dict()
        if self.convex_brushes:
            payload["convex_brushes"] = [b.to_dict() for b in self.convex_brushes]
        if self.brush_entities:
            payload["brush_entities"] = [e.to_dict() for e in self.brush_entities]
        if self.replaced_world_solid_ids:
            payload["replaced_world_solid_ids"] = [int(s) for s in self.replaced_world_solid_ids]
        if self.replaced_solid_fingerprints:
            payload["replaced_solid_fingerprints"] = [fp.to_dict() for fp in self.replaced_solid_fingerprints]
        if self.structural_grid_hu is not None:
            payload["structural_grid_hu"] = int(self.structural_grid_hu)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VmfOverlayDocument":
        if not isinstance(data, dict):
            raise ValueError("Overlay sidecar root must be a JSON object")
        ver = int(data.get("schema_version", 0))
        if ver != OVERLAY_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported *.mapire.json schema_version={ver} (expected {OVERLAY_SCHEMA_VERSION})"
            )
        source_vmf = str(data.get("source_vmf") or "")
        source_sha = str(data.get("source_vmf_sha256") or "")
        overrides = tuple(EntityOverride.from_dict(item) for item in data.get("entity_overrides", ()))
        added = tuple(AddedEntity.from_dict(item) for item in data.get("added_entities", ()))
        zones = tuple(ProceduralZone.from_dict(item) for item in data.get("procedural_zones", ()))
        disp_deltas = tuple(copy.deepcopy(x) for x in data.get("displacement_deltas", ()) if isinstance(x, dict))
        routes = tuple(VmfOverlayRoute.from_dict(item) for item in data.get("routes", ()) if isinstance(item, dict))
        brush_ops = tuple(copy.deepcopy(x) for x in data.get("brush_group_ops", ()) if isinstance(x, dict))
        prefabs = tuple(copy.deepcopy(x) for x in data.get("prefab_instances", ()) if isinstance(x, dict))
        helpers = tuple(copy.deepcopy(x) for x in data.get("helper_volumes", ()) if isinstance(x, dict))
        world_ov = VmfWorldOverrides.from_dict(data.get("world_overrides"))
        io_ovs = tuple(
            EntityIoOverride.from_dict(item)
            for item in data.get("entity_io_overrides", ())
            if isinstance(item, dict)
        )
        face_mat_ovs = tuple(
            sorted(
                (FaceMaterialOverride.from_dict(item) for item in data.get("face_material_overrides", ()) if isinstance(item, dict)),
                key=lambda o: o.sort_key(),
            )
        )
        face_lm_ovs = tuple(
            sorted(
                (FaceLightmapOverride.from_dict(item) for item in data.get("face_lightmap_overrides", ()) if isinstance(item, dict)),
                key=lambda o: o.side_id,
            )
        )
        vis_helpers = tuple(
            sorted(
                (VmfVisHelperVolume.from_dict(item) for item in data.get("vis_helper_volumes", ()) if isinstance(item, dict)),
                key=lambda v: v.volume_id,
            )
        )
        sanitizer_ops = VmfSanitizerConfig.from_dict(data.get("sanitizer_ops"))
        fingerprints = tuple(
            sorted(
                (
                    fp
                    for item in data.get("entity_fingerprints", ())
                    if (fp := EntityFingerprint.from_dict(item)) is not None
                ),
                key=lambda f: f.hammer_id,
            )
        )
        bookmarks = tuple(
            sorted(
                (
                    VmfCameraBookmark.from_dict(item)
                    for item in data.get("camera_bookmarks", ())
                    if isinstance(item, dict)
                ),
                key=lambda bm: bm.slot,
            )
        )
        cordon = VmfCordonBox.from_dict(data.get("cordon"))
        raw_axis = VmfMirrorAxis.from_dict(data.get("mirror_axis"))
        mirror_axis = raw_axis if (raw_axis is not None and not raw_axis.is_default) else None
        convex_brushes = tuple(
            sorted(
                (ConvexBrush.from_dict(item) for item in data.get("convex_brushes", ()) if isinstance(item, dict)),
                key=lambda b: b.brush_id,
            )
        )
        brush_entities = tuple(
            sorted(
                (BrushEntityRecord.from_dict(item) for item in data.get("brush_entities", ()) if isinstance(item, dict)),
                key=lambda e: e.brush_entity_id,
            )
        )
        replaced_solids = tuple(
            sorted({int(x) for x in data.get("replaced_world_solid_ids", ()) if isinstance(x, (int, str))})
        )
        replaced_fps = tuple(
            sorted(
                (
                    fp
                    for item in data.get("replaced_solid_fingerprints", ())
                    if (fp := ReplacedSolidFingerprint.from_dict(item)) is not None
                ),
                key=lambda f: f.solid_id,
            )
        )
        structural_grid_hu = normalize_structural_grid_hu(data.get("structural_grid_hu"))
        return cls(
            schema_version=ver,
            source_vmf=source_vmf,
            source_vmf_sha256=source_sha,
            entity_overrides=overrides,
            added_entities=added,
            procedural_zones=zones,
            displacement_deltas=disp_deltas,
            routes=routes,
            brush_group_ops=brush_ops,
            prefab_instances=prefabs,
            helper_volumes=helpers,
            world_overrides=world_ov,
            entity_io_overrides=io_ovs,
            face_material_overrides=face_mat_ovs,
            face_lightmap_overrides=face_lm_ovs,
            vis_helper_volumes=vis_helpers,
            sanitizer_ops=sanitizer_ops,
            entity_fingerprints=fingerprints,
            camera_bookmarks=bookmarks,
            cordon=cordon,
            mirror_axis=mirror_axis,
            convex_brushes=convex_brushes,
            brush_entities=brush_entities,
            replaced_world_solid_ids=replaced_solids,
            replaced_solid_fingerprints=replaced_fps,
            structural_grid_hu=structural_grid_hu,
        )


__all__ = [
    "AddedEntity",
    "EntityOverride",
    "EntityOverrideOp",
    "OVERLAY_SCHEMA_VERSION",
    "OverlayConflict",
    "OverlayHistory",
    "OverlayReconciliation",
    "ProceduralZone",
    "VmfCameraBookmark",
    "VmfOverlayDocument",
    "default_sidecar_path",
    "load_overlay_sidecar",
    "merge_kv_case_insensitive",
    "reconcile_overlay_with_base",
    "save_overlay_sidecar",
]
