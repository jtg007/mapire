"""Non-destructive VMF overlay sidecar document (``*.mapire.json``), reconciliation & undo history (D-161).

Pure Python only — no Qt, ``srctools``, Steam/Empires paths, or VMF text generation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

from ..block_zones import VmfBlockVolume
from .interfaces import SceneWarning
from .vmf_atmosphere import VmfWorldOverrides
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

OVERLAY_SCHEMA_VERSION = 1

EntityOverrideOp = Literal["move", "delete", "set_kv"]
_VALID_OPS = frozenset(("move", "delete", "set_kv"))


def _vec3(raw: Any, field_name: str) -> tuple[float, float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError(f"Expected 3-element vector for '{field_name}'")
    return (float(raw[0]), float(raw[1]), float(raw[2]))


def _kv_pairs(raw: Any) -> tuple[tuple[str, str], ...]:
    if raw is None:
        return ()
    if isinstance(raw, dict):
        return tuple((str(k), str(v)) for k, v in raw.items())
    if isinstance(raw, (list, tuple)):
        out: list[tuple[str, str]] = []
        for item in raw:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError("Keyvalues list must contain [key, value] pairs")
            out.append((str(item[0]), str(item[1])))
        return tuple(out)
    raise ValueError("Keyvalues must be a JSON object or list of pairs")


@dataclass(frozen=True)
class EntityOverride:
    """One deterministic patch applied to an existing base-VMF entity by Hammer ID."""

    hammer_id: int
    op: EntityOverrideOp
    origin: tuple[float, float, float] | None = None
    angles: tuple[float, float, float] | None = None
    values: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.op not in _VALID_OPS:
            raise ValueError(f"Unsupported entity override op: {self.op!r}")
        if self.op == "move" and self.origin is None and self.angles is None:
            raise ValueError("EntityOverride(op='move') requires origin and/or angles")
        if self.op == "set_kv" and not self.values:
            raise ValueError("EntityOverride(op='set_kv') requires at least one key/value")

    def values_dict(self) -> dict[str, str]:
        return dict(self.values)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"hammer_id": int(self.hammer_id), "op": self.op}
        if self.op == "move":
            if self.origin is not None:
                out["origin"] = [round(self.origin[0], 4), round(self.origin[1], 4), round(self.origin[2], 4)]
            if self.angles is not None:
                out["angles"] = [round(self.angles[0], 4), round(self.angles[1], 4), round(self.angles[2], 4)]
        elif self.op == "set_kv":
            out["values"] = dict(self.values)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EntityOverride":
        if not isinstance(data, dict):
            raise ValueError("Entity override entry must be a JSON object")
        op = str(data.get("op", ""))
        if op not in _VALID_OPS:
            raise ValueError(f"Unknown entity override op {op!r}")
        hid = int(data["hammer_id"])
        origin = _vec3(data["origin"], "origin") if "origin" in data and data["origin"] is not None else None
        angles = _vec3(data["angles"], "angles") if "angles" in data and data["angles"] is not None else None
        values = _kv_pairs(data.get("values")) if op == "set_kv" else ()
        return cls(
            hammer_id=hid,
            op=op,  # type: ignore[arg-type]
            origin=origin,
            angles=angles,
            values=values,
        )


@dataclass(frozen=True)
class AddedEntity:
    """One entity newly created in Mapire's overlay layer (never written to original VMF)."""

    entity_id: str
    classname: str
    origin: tuple[float, float, float]
    angles: tuple[float, float, float] = (0.0, 0.0, 0.0)
    model: str = ""
    keyvalues: tuple[tuple[str, str], ...] = ()
    kind: str = "prop"
    connections: tuple[tuple[str, str], ...] = ()

    def keyvalues_dict(self) -> dict[str, str]:
        return dict(self.keyvalues)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.entity_id,
            "classname": self.classname,
            "origin": [round(self.origin[0], 4), round(self.origin[1], 4), round(self.origin[2], 4)],
            "angles": [round(self.angles[0], 4), round(self.angles[1], 4), round(self.angles[2], 4)],
            "kind": self.kind,
        }
        if self.model:
            out["model"] = self.model
        if self.keyvalues:
            out["keyvalues"] = dict(self.keyvalues)
        if self.connections:
            out["connections"] = [[out_name, spec] for out_name, spec in self.connections]
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AddedEntity":
        if not isinstance(data, dict):
            raise ValueError("Added entity entry must be a JSON object")
        eid = str(data.get("id") or data.get("entity_id") or "").strip()
        cname = str(data.get("classname") or "").strip()
        if not eid or not cname:
            raise ValueError("Added entity requires non-empty 'id' and 'classname'")
        origin = _vec3(data["origin"], "origin")
        angles = _vec3(data["angles"], "angles") if "angles" in data and data["angles"] is not None else (0.0, 0.0, 0.0)
        model = str(data.get("model") or "")
        kvs = _kv_pairs(data.get("keyvalues"))
        conns = _kv_pairs(data.get("connections"))
        kind = str(data.get("kind") or ("prop" if cname.startswith("prop_") else "entity"))
        return cls(
            entity_id=eid,
            classname=cname,
            origin=origin,
            angles=angles,
            model=model,
            keyvalues=kvs,
            kind=kind,
            connections=conns,
        )


@dataclass(frozen=True)
class ProceduralZone:
    """Polygon region evaluated live on the 3D ``SurfaceQuery`` mesh to generate deterministic props."""

    zone_id: str
    polygon: tuple[tuple[float, float], ...]
    rule_preset: str = "temperate_forest"
    seed: int = 42
    name: str = ""
    density: float = 1.0
    min_spacing_hu: float = 220.0
    max_slope_deg: float = 28.0
    min_height_hu: float | None = None
    max_height_hu: float | None = None
    avoid_existing_radius_hu: float = 180.0
    allowed_models: tuple[str, ...] = ()
    enabled: bool = True

    def __post_init__(self) -> None:
        if len(self.polygon) < 3:
            raise ValueError(f"ProceduralZone '{self.zone_id}' requires at least 3 polygon vertices")
        if self.min_spacing_hu <= 0.0:
            raise ValueError("min_spacing_hu must be positive")
        if self.density < 0.0:
            raise ValueError("density must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "density": round(float(self.density), 4),
            "min_spacing_hu": round(float(self.min_spacing_hu), 2),
            "max_slope_deg": round(float(self.max_slope_deg), 2),
            "avoid_existing_radius_hu": round(float(self.avoid_existing_radius_hu), 2),
            "enabled": bool(self.enabled),
        }
        if self.min_height_hu is not None:
            params["min_height_hu"] = round(float(self.min_height_hu), 2)
        if self.max_height_hu is not None:
            params["max_height_hu"] = round(float(self.max_height_hu), 2)
        if self.allowed_models:
            params["allowed_models"] = list(self.allowed_models)
        out: dict[str, Any] = {
            "id": self.zone_id,
            "polygon": [[round(float(x), 2), round(float(y), 2)] for x, y in self.polygon],
            "rule_preset": self.rule_preset,
            "seed": int(self.seed),
            "params": params,
        }
        if self.name:
            out["name"] = self.name
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProceduralZone":
        if not isinstance(data, dict):
            raise ValueError("Procedural zone entry must be a JSON object")
        zid = str(data.get("id") or data.get("zone_id") or "").strip()
        if not zid:
            raise ValueError("Procedural zone requires non-empty 'id'")
        raw_poly = data.get("polygon")
        if not isinstance(raw_poly, (list, tuple)) or len(raw_poly) < 3:
            raise ValueError(f"Procedural zone '{zid}' requires a polygon with >= 3 vertices")
        poly = tuple((float(pt[0]), float(pt[1])) for pt in raw_poly)
        params = data.get("params") if isinstance(data.get("params"), dict) else {}
        allowed = tuple(str(m) for m in params.get("allowed_models", ()) if str(m).strip())
        min_h = float(params["min_height_hu"]) if params.get("min_height_hu") is not None else None
        max_h = float(params["max_height_hu"]) if params.get("max_height_hu") is not None else None
        return cls(
            zone_id=zid,
            name=str(data.get("name") or ""),
            polygon=poly,
            rule_preset=str(data.get("rule_preset") or "temperate_forest"),
            seed=int(data.get("seed", 42)),
            density=float(params.get("density", 1.0)),
            min_spacing_hu=float(params.get("min_spacing_hu", 220.0)),
            max_slope_deg=float(params.get("max_slope_deg", 28.0)),
            min_height_hu=min_h,
            max_height_hu=max_h,
            avoid_existing_radius_hu=float(params.get("avoid_existing_radius_hu", 180.0)),
            allowed_models=allowed,
            enabled=bool(params.get("enabled", True)),
        )


@dataclass(frozen=True)
class OverlayConflict:
    """One orphaned Hammer ID detected when reconciling ``*.mapire.json`` with a changed VMF."""

    hammer_id: int
    op: EntityOverrideOp
    reason: str


@dataclass(frozen=True)
class OverlayReconciliation:
    """Result of checking a loaded ``*.mapire.json`` against the current read-only base VMF."""

    sha256_matches: bool
    expected_sha256: str
    actual_sha256: str
    conflicts: tuple[OverlayConflict, ...]
    warnings: tuple[SceneWarning, ...]
    applied_override_count: int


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

    def with_entity_delete(self, hammer_id: int) -> "VmfOverlayDocument":
        """Mark ``hammer_id`` deleted in the overlay (replaces prior move/set_kv/I/O on that ID)."""
        kept = [ov for ov in self.entity_overrides if ov.hammer_id != hammer_id]
        kept.append(EntityOverride(hammer_id=int(hammer_id), op="delete"))
        kept_io = tuple(ov for ov in self.entity_io_overrides if ov.hammer_id != hammer_id)
        return replace(self, entity_overrides=tuple(kept), entity_io_overrides=kept_io)

    def with_entity_set_kv(self, hammer_id: int, values: dict[str, str]) -> "VmfOverlayDocument":
        """Merge ``values`` into a ``set_kv`` override for ``hammer_id``."""
        if not values:
            return self
        merged: dict[str, str] = {}
        kept: list[EntityOverride] = []
        for ov in self.entity_overrides:
            if ov.hammer_id == hammer_id and ov.op == "set_kv":
                merged.update(ov.values)
            elif ov.hammer_id == hammer_id and ov.op == "delete":
                continue
            else:
                kept.append(ov)
        for k, v in values.items():
            merged[str(k)] = str(v)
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
        return replace(self, displacement_deltas=tuple(deltas))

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

    def with_sanitizer_ops(self, config: VmfSanitizerConfig | None) -> "VmfOverlayDocument":
        norm = None if (config is None or config.is_empty) else config
        return self if norm == self.sanitizer_ops else replace(self, sanitizer_ops=norm)

    def without_sanitizer_ops(self) -> "VmfOverlayDocument":
        return self if self.sanitizer_ops is None else replace(self, sanitizer_ops=None)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": int(self.schema_version),
            "source_vmf": self.source_vmf,
            "source_vmf_sha256": self.source_vmf_sha256,
            "entity_overrides": [ov.to_dict() for ov in self.entity_overrides],
            "added_entities": [e.to_dict() for e in self.added_entities],
            "procedural_zones": [z.to_dict() for z in self.procedural_zones],
            "displacement_deltas": list(self.displacement_deltas),
            "brush_group_ops": list(self.brush_group_ops),
            "prefab_instances": list(self.prefab_instances),
            "helper_volumes": list(self.helper_volumes),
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
        disp_deltas = tuple(dict(x) for x in data.get("displacement_deltas", ()) if isinstance(x, dict))
        routes = tuple(VmfOverlayRoute.from_dict(item) for item in data.get("routes", ()) if isinstance(item, dict))
        brush_ops = tuple(dict(x) for x in data.get("brush_group_ops", ()) if isinstance(x, dict))
        prefabs = tuple(dict(x) for x in data.get("prefab_instances", ()) if isinstance(x, dict))
        helpers = tuple(dict(x) for x in data.get("helper_volumes", ()) if isinstance(x, dict))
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
        )


def default_sidecar_path(source_vmf_path: str | Path) -> Path:
    """Return ``<mapname>.mapire.json`` sitting alongside ``source_vmf_path``."""
    src = Path(source_vmf_path)
    return src.with_name(f"{src.stem}.mapire.json")


def save_overlay_sidecar(overlay: VmfOverlayDocument, path: str | Path) -> Path:
    """Atomically write ``overlay`` as formatted deterministic JSON."""
    from ..atomic_io import atomic_write_text

    out = Path(path)
    text = json.dumps(overlay.to_dict(), indent=2, ensure_ascii=False) + "\n"
    return atomic_write_text(out, text, encoding="utf-8", newline="\n")


def load_overlay_sidecar(path: str | Path) -> VmfOverlayDocument:
    """Load and validate a ``*.mapire.json`` sidecar file."""
    p = Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in sidecar {p.name}: {exc}") from exc
    return VmfOverlayDocument.from_dict(raw)


def reconcile_overlay_with_base(
    overlay: VmfOverlayDocument,
    *,
    base_sha256: str,
    base_hammer_ids: frozenset[int],
) -> OverlayReconciliation:
    """Validate SHA-256 and detect orphaned Hammer IDs when loading an overlay over a base VMF."""
    warnings: list[SceneWarning] = []
    conflicts: list[OverlayConflict] = []

    sha_ok = (not overlay.source_vmf_sha256) or (overlay.source_vmf_sha256 == base_sha256)
    if not sha_ok:
        warnings.append(
            SceneWarning(
                code="VMF_SHA256_MISMATCH",
                severity="warning",
                message=(
                    f"Base VMF SHA-256 changed (sidecar expects {overlay.source_vmf_sha256[:12]}…, "
                    f"loaded {base_sha256[:12]}…). If the VMF was edited in Hammer or re-decompiled "
                    "with BSPSource, Hammer IDs may have shifted."
                ),
            )
        )

    applied = 0
    seen_conflict_hids: set[int] = set()
    for ov in overlay.entity_overrides:
        if ov.hammer_id not in base_hammer_ids:
            seen_conflict_hids.add(int(ov.hammer_id))
            conflicts.append(
                OverlayConflict(
                    hammer_id=ov.hammer_id,
                    op=ov.op,
                    reason=f"Hammer ID {ov.hammer_id} no longer exists in the current base VMF (skipped).",
                )
            )
        else:
            applied += 1
    for iov in overlay.entity_io_overrides:
        hid = int(iov.hammer_id)
        if hid not in base_hammer_ids and hid not in seen_conflict_hids:
            seen_conflict_hids.add(hid)
            conflicts.append(
                OverlayConflict(
                    hammer_id=hid,
                    op="set_kv",
                    reason=f"Hammer ID {hid} (I/O override) no longer exists in the current base VMF (skipped).",
                )
            )

    if conflicts:
        sample = ", ".join(str(c.hammer_id) for c in conflicts[:8])
        more = f" (+{len(conflicts) - 8} more)" if len(conflicts) > 8 else ""
        warnings.append(
            SceneWarning(
                code="OVERLAY_ORPHANED_HAMMER_IDS",
                severity="warning",
                message=(
                    f"{len(conflicts)} orphaned Hammer ID override(s) found in sidecar and safely "
                    f"skipped: {sample}{more}."
                ),
            )
        )

    return OverlayReconciliation(
        sha256_matches=sha_ok,
        expected_sha256=overlay.source_vmf_sha256,
        actual_sha256=base_sha256,
        conflicts=tuple(conflicts),
        warnings=tuple(warnings),
        applied_override_count=applied,
    )


class OverlayHistory:
    """Deterministic undo/redo history stack over immutable ``VmfOverlayDocument`` snapshots."""

    def __init__(self, initial: VmfOverlayDocument, *, max_depth: int = 200) -> None:
        self._stack: list[VmfOverlayDocument] = [initial]
        self._index: int = 0
        self._saved_index: int = 0
        self._max_depth = max(10, int(max_depth))

    @property
    def current(self) -> VmfOverlayDocument:
        return self._stack[self._index]

    @property
    def can_undo(self) -> bool:
        return self._index > 0

    @property
    def can_redo(self) -> bool:
        return self._index < len(self._stack) - 1

    @property
    def is_dirty(self) -> bool:
        return self._index != self._saved_index

    def push(self, nxt: VmfOverlayDocument) -> VmfOverlayDocument:
        if nxt == self.current:
            return self.current
        del self._stack[self._index + 1 :]
        self._stack.append(nxt)
        self._index += 1
        if len(self._stack) > self._max_depth:
            overflow = len(self._stack) - self._max_depth
            del self._stack[:overflow]
            self._index -= overflow
            self._saved_index = max(-1, self._saved_index - overflow)
        return nxt

    def undo(self) -> VmfOverlayDocument | None:
        if not self.can_undo:
            return None
        self._index -= 1
        return self._stack[self._index]

    def redo(self) -> VmfOverlayDocument | None:
        if not self.can_redo:
            return None
        self._index += 1
        return self._stack[self._index]

    def mark_saved(self) -> None:
        self._saved_index = self._index


__all__ = [
    "AddedEntity",
    "EntityOverride",
    "EntityOverrideOp",
    "OVERLAY_SCHEMA_VERSION",
    "OverlayConflict",
    "OverlayHistory",
    "OverlayReconciliation",
    "ProceduralZone",
    "VmfOverlayDocument",
    "default_sidecar_path",
    "load_overlay_sidecar",
    "reconcile_overlay_with_base",
    "save_overlay_sidecar",
]
