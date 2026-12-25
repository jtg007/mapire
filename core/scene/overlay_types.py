"""Immutable VMF overlay record types and keyvalue helpers (structural extraction).

Behavior-neutral structural extraction from ``core/scene/overlay.py`` keeping both
modules well below their 1,000-line ratchets with zero Qt, OpenGL, ``srctools``,
``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from ..mprefab_scaling import is_identity_scale, validate_mprefab_scale
from .overlay_history import EntityOverrideOp

_VALID_OPS = frozenset(("move", "delete", "set_kv", "scale"))
_OVERRIDE_OP_ORDER: dict[str, int] = {"delete": 0, "move": 1, "set_kv": 2, "scale": 3}
_IO_OP_ORDER: dict[str, int] = {"remove": 0, "replace": 1, "add": 2}


def _dict_entry_sort_key(item: dict[str, Any]) -> tuple[str, str]:
    return (
        str(item.get("kind", "")),
        str(item.get("id") or item.get("volume_id") or item.get("structure_id") or item.get("instance_id") or ""),
    )


def _canonical_dict_entries(items: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    if len(items) <= 1:
        return tuple(items)
    if all(isinstance(x, dict) and _dict_entry_sort_key(x)[1] for x in items):
        return tuple(sorted(items, key=_dict_entry_sort_key))
    return tuple(items)


def _vec3(raw: Any, field_name: str) -> tuple[float, float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError(f"Expected 3-element vector for '{field_name}'")
    return (float(raw[0]), float(raw[1]), float(raw[2]))


def merge_kv_case_insensitive(
    base: Iterable[tuple[str, str]] | dict[str, str],
    updates: Iterable[tuple[str, str]] | dict[str, str],
) -> dict[str, str]:
    """Merge Source entity keyvalues case-insensitively so keys like ``Targetname`` never duplicate."""
    merged: dict[str, str] = {}
    low_to_key: dict[str, str] = {}
    for src in (base, updates):
        items = src.items() if isinstance(src, dict) else src
        for k, v in items:
            ks = str(k)
            low = ks.lower()
            prev = low_to_key.get(low)
            if prev is not None and prev != ks:
                del merged[prev]
            merged[ks] = str(v)
            low_to_key[low] = ks
    return merged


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
    scale: float | None = None

    def __post_init__(self) -> None:
        if self.op not in _VALID_OPS:
            raise ValueError(f"Unsupported entity override op: {self.op!r}")
        if self.op == "move" and self.origin is None and self.angles is None:
            raise ValueError("EntityOverride(op='move') requires origin and/or angles")
        if self.op == "set_kv" and not self.values:
            raise ValueError("EntityOverride(op='set_kv') requires at least one key/value")
        if self.op == "set_kv":
            norm_vals = tuple(sorted((str(k), str(v)) for k, v in self.values))
            if norm_vals != self.values:
                object.__setattr__(self, "values", norm_vals)
        if self.op == "scale":
            if self.scale is None:
                raise ValueError("EntityOverride(op='scale') requires a scale value")
            q_scale = validate_mprefab_scale(self.scale, strict_grid=False)
            object.__setattr__(self, "scale", q_scale)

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
        elif self.op == "scale" and self.scale is not None:
            out["scale"] = round(float(self.scale), 2)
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
        scale = float(data["scale"]) if op == "scale" and data.get("scale") is not None else None
        return cls(
            hammer_id=hid,
            op=op,  # type: ignore[arg-type]
            origin=origin,
            angles=angles,
            values=values,
            scale=scale,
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
    scale: float = 1.0

    def __post_init__(self) -> None:
        q_scale = validate_mprefab_scale(self.scale, strict_grid=False)
        if q_scale != self.scale:
            object.__setattr__(self, "scale", q_scale)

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
        if not is_identity_scale(self.scale):
            out["scale"] = round(float(self.scale), 2)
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
        raw_scale = data.get("scale", 1.0)
        scale = 1.0 if raw_scale is None else float(raw_scale)
        return cls(
            entity_id=eid,
            classname=cname,
            origin=origin,
            angles=angles,
            model=model,
            keyvalues=kvs,
            kind=kind,
            connections=conns,
            scale=scale,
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
class VmfCameraBookmark:
    """One persisted 3D/2D camera bookmark slot (1..9) stored in ``*.mapire.json``."""

    slot: int
    name: str
    target_xyz: tuple[float, float, float]
    yaw_deg: float = -45.0
    pitch_deg: float = 38.0
    distance_hu: float = 2400.0
    fov_deg: float = 55.0

    def __post_init__(self) -> None:
        slot = int(self.slot)
        if slot < 1 or slot > 9:
            raise ValueError(f"Camera bookmark slot must be 1..9 (got {self.slot!r})")
        object.__setattr__(self, "slot", slot)
        label = str(self.name or "").strip() or f"Bookmark {slot}"
        object.__setattr__(self, "name", label)
        tx, ty, tz = self.target_xyz
        object.__setattr__(self, "target_xyz", (float(tx), float(ty), float(tz)))
        object.__setattr__(self, "yaw_deg", float(self.yaw_deg))
        object.__setattr__(self, "pitch_deg", float(self.pitch_deg))
        object.__setattr__(self, "distance_hu", max(64.0, float(self.distance_hu)))
        object.__setattr__(self, "fov_deg", max(20.0, min(110.0, float(self.fov_deg))))

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot": int(self.slot),
            "name": self.name,
            "target_xyz": [
                round(self.target_xyz[0], 3),
                round(self.target_xyz[1], 3),
                round(self.target_xyz[2], 3),
            ],
            "yaw_deg": round(self.yaw_deg, 3),
            "pitch_deg": round(self.pitch_deg, 3),
            "distance_hu": round(self.distance_hu, 3),
            "fov_deg": round(self.fov_deg, 3),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VmfCameraBookmark":
        if not isinstance(data, dict):
            raise ValueError("Camera bookmark entry must be a JSON object")
        slot = int(data.get("slot", 0))
        target = _vec3(data.get("target_xyz"), "target_xyz")
        return cls(
            slot=slot,
            name=str(data.get("name") or f"Bookmark {slot}"),
            target_xyz=target,
            yaw_deg=float(data.get("yaw_deg", -45.0)),
            pitch_deg=float(data.get("pitch_deg", 38.0)),
            distance_hu=float(data.get("distance_hu", 2400.0)),
            fov_deg=float(data.get("fov_deg", 55.0)),
        )


__all__ = [
    "AddedEntity",
    "EntityOverride",
    "ProceduralZone",
    "VmfCameraBookmark",
    "_IO_OP_ORDER",
    "_OVERRIDE_OP_ORDER",
    "_VALID_OPS",
    "_canonical_dict_entries",
    "_dict_entry_sort_key",
    "_kv_pairs",
    "_vec3",
    "merge_kv_case_insensitive",
]
