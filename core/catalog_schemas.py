"""Pure-core immutable schemas & <1 ms in-RAM index DTOs for FGD, VPK materials & MDL props.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

from .scene.entity_catalog import EntityKvChoice, EntityKvSpec, EntitySpawnflagBit
from .scene.vmf_audit import is_banned_prop_model_path
from .source_paths import normalize_material_name, normalize_model_path

FgdClassKind = Literal["point", "solid", "npc", "filter"]
CATALOG_CACHE_SCHEMA_VERSION: int = 2


def _r2_v3(v: Sequence[float] | None) -> list[float] | None:
    return [round(float(v[0]), 2), round(float(v[1]), 2), round(float(v[2]), 2)] if (v is not None and len(v) >= 3) else None


def _p_v3(raw: Any) -> tuple[float, float, float] | None:
    return (float(raw[0]), float(raw[1]), float(raw[2])) if (isinstance(raw, (list, tuple)) and len(raw) >= 3) else None


@dataclass(frozen=True)
class FgdIoPort:
    """One Source Engine FGD entity ``input`` or ``output`` signature."""

    name: str
    value_type: str = "void"
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "type": self.value_type, **({"description": self.description} if self.description else {})}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "FgdIoPort":
        return cls(str(d.get("name") or ""), str(d.get("type") or "void"), str(d.get("description") or ""))


@dataclass(frozen=True)
class FgdEntitySchema:
    """Flattened FGD entity class schema with inherited BaseClass KVs, spawnflags & I/O."""

    classname: str
    class_kind: FgdClassKind = "point"
    is_solid: bool = False
    role: str = "entity"
    faction: str | None = None
    description: str = ""
    bbox_min_hu: tuple[float, float, float] | None = None
    bbox_max_hu: tuple[float, float, float] | None = None
    bbox_size_hu: tuple[float, float, float] | None = None
    default_model: str | None = None
    model_valid_in_vpk: bool | None = None
    model_invalid_reason: str | None = None
    base_classes: tuple[str, ...] = ()
    keyvalues: tuple[EntityKvSpec, ...] = ()
    spawnflags: tuple[EntitySpawnflagBit, ...] = ()
    inputs: tuple[FgdIoPort, ...] = ()
    outputs: tuple[FgdIoPort, ...] = ()

    def input_names_lower(self) -> frozenset[str]:
        return frozenset(p.name.lower() for p in self.inputs if p.name)

    def to_compact_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"classname": self.classname, "class_kind": self.class_kind}
        if self.model_valid_in_vpk is False:
            out["model_valid_in_vpk"] = False
            if self.default_model:
                out["default_model"] = self.default_model
        return out

    def to_full_dict(self) -> dict[str, Any]:
        kvs = [
            {
                "name": kv.name, "type": kv.value_type, "default": kv.default,
                **({"display_name": kv.display_name} if kv.display_name else {}),
                **({"description": kv.description} if kv.description else {}),
                **({"choices": [{"value": c.value, "label": c.label} for c in kv.choices]} if kv.choices else {}),
            }
            for kv in self.keyvalues
        ]
        return {
            "classname": self.classname, "class_kind": self.class_kind, "is_solid": self.is_solid,
            "role": self.role, "faction": self.faction, "description": self.description,
            "bbox_min_hu": _r2_v3(self.bbox_min_hu), "bbox_max_hu": _r2_v3(self.bbox_max_hu), "bbox_size_hu": _r2_v3(self.bbox_size_hu),
            "default_model": self.default_model, "model_valid_in_vpk": self.model_valid_in_vpk, "model_invalid_reason": self.model_invalid_reason,
            "base_classes": list(self.base_classes), "keyvalues": kvs,
            "spawnflags": [{"bit": int(s.bit), "label": s.label, "default_on": bool(s.default_on)} for s in self.spawnflags],
            "inputs": [p.to_dict() for p in self.inputs], "outputs": [p.to_dict() for p in self.outputs],
        }

    @classmethod
    def from_cache_dict(cls, d: Mapping[str, Any]) -> "FgdEntitySchema":
        kvs = tuple(
            EntityKvSpec(
                str(k.get("name") or ""), str(k.get("type") or "string"), str(k.get("display_name") or ""),
                str(k.get("default") or ""), str(k.get("description") or ""),
                tuple(EntityKvChoice(str(c.get("value") or ""), str(c.get("label") or "")) for c in (k.get("choices") or ())),
            )
            for k in (d.get("keyvalues") or ())
        )
        sfs = tuple(EntitySpawnflagBit(int(s["bit"]), str(s.get("label") or ""), bool(s.get("default_on", False))) for s in (d.get("spawnflags") or ()))
        ck_raw = str(d.get("class_kind") or ("solid" if d.get("is_solid") else "point")).lower()
        ck: FgdClassKind = ck_raw if ck_raw in ("point", "solid", "npc", "filter") else "point"  # type: ignore[assignment]
        return cls(
            classname=str(d.get("classname") or ""), class_kind=ck, is_solid=bool(d.get("is_solid", ck == "solid")),
            role=str(d.get("role") or "entity"), faction=d.get("faction"), description=str(d.get("description") or ""),
            bbox_min_hu=_p_v3(d.get("bbox_min_hu")), bbox_max_hu=_p_v3(d.get("bbox_max_hu")), bbox_size_hu=_p_v3(d.get("bbox_size_hu")),
            default_model=d.get("default_model"), model_valid_in_vpk=d.get("model_valid_in_vpk"), model_invalid_reason=d.get("model_invalid_reason"),
            base_classes=tuple(str(b) for b in (d.get("base_classes") or ())), keyvalues=kvs, spawnflags=sfs,
            inputs=tuple(FgdIoPort.from_dict(p) for p in (d.get("inputs") or ())),
            outputs=tuple(FgdIoPort.from_dict(p) for p in (d.get("outputs") or ())),
        )


@dataclass(frozen=True)
class MaterialIndexEntry:
    """Compact VMT material catalog record with shader, ``$surfaceprop``, and semantic tags."""

    material: str
    shader: str
    surfaceprop: str | None = None
    surfaceprop2: str | None = None
    tags: tuple[str, ...] = ()
    source: str = "vpk"
    is_blend: bool = False
    is_tool: bool = False

    def to_compact_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"material": self.material, "shader": self.shader}
        if self.surfaceprop:
            out["surfaceprop"] = self.surfaceprop
        if self.tags:
            out["tags"] = list(self.tags)
        return out

    def to_full_dict(self) -> dict[str, Any]:
        return {
            "material": self.material, "shader": self.shader, "surfaceprop": self.surfaceprop,
            "surfaceprop2": self.surfaceprop2, "tags": list(self.tags),
            "source": self.source, "is_blend": self.is_blend, "is_tool": self.is_tool,
        }

    @classmethod
    def from_cache_dict(cls, d: Mapping[str, Any]) -> "MaterialIndexEntry":
        return cls(
            str(d.get("material") or ""), str(d.get("shader") or ""), d.get("surfaceprop"), d.get("surfaceprop2"),
            tuple(str(t) for t in (d.get("tags") or ())), str(d.get("source") or "vpk"),
            bool(d.get("is_blend", False)), bool(d.get("is_tool", False)),
        )


@dataclass(frozen=True)
class PropModelIndexEntry:
    """Compact ``.mdl`` prop catalog record with header-parsed bounds and PHY status."""

    model_path: str
    bbox_min_hu: tuple[float, float, float]
    bbox_max_hu: tuple[float, float, float]
    dimensions_hu: tuple[float, float, float]
    has_phy_collision: bool
    valid_mdl: bool
    is_banned: bool = False
    invalid_reason: str | None = None
    tags: tuple[str, ...] = ()
    source: str = "vpk"

    def to_compact_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "model_path": self.model_path, "dimensions_hu": _r2_v3(self.dimensions_hu),
            "has_phy_collision": self.has_phy_collision, "valid_mdl": self.valid_mdl,
        }
        if self.invalid_reason:
            out["invalid_reason"] = self.invalid_reason
        return out

    def to_full_dict(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path, "bbox_min_hu": _r2_v3(self.bbox_min_hu), "bbox_max_hu": _r2_v3(self.bbox_max_hu),
            "dimensions_hu": _r2_v3(self.dimensions_hu), "has_phy_collision": self.has_phy_collision,
            "valid_mdl": self.valid_mdl, "is_banned": self.is_banned, "invalid_reason": self.invalid_reason,
            "tags": list(self.tags), "source": self.source,
        }

    @classmethod
    def from_cache_dict(cls, d: Mapping[str, Any]) -> "PropModelIndexEntry":
        bmin = _p_v3(d.get("bbox_min_hu")) or (0.0, 0.0, 0.0)
        bmax = _p_v3(d.get("bbox_max_hu")) or (0.0, 0.0, 0.0)
        dims = _p_v3(d.get("dimensions_hu")) or (max(0.0, bmax[0] - bmin[0]), max(0.0, bmax[1] - bmin[1]), max(0.0, bmax[2] - bmin[2]))
        return cls(
            str(d.get("model_path") or ""), bmin, bmax, dims, bool(d.get("has_phy_collision", False)),
            bool(d.get("valid_mdl", False)), bool(d.get("is_banned", False)), d.get("invalid_reason"),
            tuple(str(t) for t in (d.get("tags") or ())), str(d.get("source") or "vpk"),
        )


@dataclass(frozen=True)
class UnifiedCatalogIndex:
    """Warm in-RAM unified FGD + VPK Material + StudioMDL Prop index for ``< 1 ms`` queries."""

    fingerprint: str
    game_dir: str | None = None
    fgd_paths: tuple[str, ...] = ()
    entities: Mapping[str, FgdEntitySchema] = field(default_factory=dict)
    materials: Mapping[str, MaterialIndexEntry] = field(default_factory=dict)
    props: Mapping[str, PropModelIndexEntry] = field(default_factory=dict)
    entity_search: tuple[tuple[str, str, FgdEntitySchema], ...] = field(init=False, repr=False)
    material_search: tuple[tuple[str, frozenset[str], MaterialIndexEntry], ...] = field(init=False, repr=False)
    prop_search: tuple[tuple[str, frozenset[str], PropModelIndexEntry], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        ents = {k.lower(): v for k, v in self.entities.items()}
        mats = {normalize_material_name(k): v for k, v in self.materials.items()}
        prps = {normalize_model_path(k, ensure_mdl_suffix=True): v for k, v in self.props.items()}
        object.__setattr__(self, "entities", ents)
        object.__setattr__(self, "materials", mats)
        object.__setattr__(self, "props", prps)
        object.__setattr__(self, "entity_search", tuple(
            (k, f"{k} {v.role} {v.faction or ''} {v.default_model or ''} {v.description}".lower(), v) for k, v in sorted(ents.items())
        ))
        object.__setattr__(self, "material_search", tuple(
            (f"{k} {v.shader} {v.surfaceprop or ''} {' '.join(v.tags)}".lower(), frozenset(t.lower() for t in v.tags), v)
            for k, v in sorted(mats.items())
        ))
        object.__setattr__(self, "prop_search", tuple(
            (f"{k} {' '.join(v.tags)}".lower(), frozenset(t.lower() for t in v.tags), v) for k, v in sorted(prps.items())
        ))

    def get_entity(self, classname: str) -> FgdEntitySchema | None:
        return self.entities.get(str(classname or "").strip().lower())

    def get_material(self, material: str) -> MaterialIndexEntry | None:
        return self.materials.get(normalize_material_name(material))

    def get_prop(self, model_path: str) -> PropModelIndexEntry | None:
        norm = normalize_model_path(model_path, ensure_mdl_suffix=True)
        return self.props.get(norm) if norm else None

    def is_model_valid(self, model_path: str) -> tuple[bool, str | None]:
        norm = normalize_model_path(model_path, ensure_mdl_suffix=True)
        if not norm:
            return False, "empty_model_path"
        if is_banned_prop_model_path(norm):
            return False, "banned_broken_model"
        entry = self.props.get(norm)
        return ((False, "missing_in_vpk") if self.props else (True, None)) if entry is None else (bool(entry.valid_mdl), entry.invalid_reason)

    def resolve_bounds(
        self, classname: str, model_path: str | None = None
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
        if model_path and (prop := self.get_prop(model_path)) is not None and prop.valid_mdl:
            return prop.bbox_min_hu, prop.bbox_max_hu
        if (ent := self.get_entity(classname)) is not None:
            if ent.bbox_min_hu is not None and ent.bbox_max_hu is not None:
                return ent.bbox_min_hu, ent.bbox_max_hu
            if ent.default_model and (prop := self.get_prop(ent.default_model)) is not None and prop.valid_mdl:
                return prop.bbox_min_hu, prop.bbox_max_hu
        return None

    def to_cache_dict(self) -> dict[str, Any]:
        return {
            "schema_version": CATALOG_CACHE_SCHEMA_VERSION, "fingerprint": self.fingerprint,
            "game_dir": self.game_dir, "fgd_paths": list(self.fgd_paths),
            "entities": [v.to_full_dict() for _, v in sorted(self.entities.items())],
            "materials": [v.to_full_dict() for _, v in sorted(self.materials.items())],
            "props": [v.to_full_dict() for _, v in sorted(self.props.items())],
        }

    @classmethod
    def from_cache_dict(cls, d: Mapping[str, Any]) -> "UnifiedCatalogIndex | None":
        if int(d.get("schema_version") or 0) != CATALOG_CACHE_SCHEMA_VERSION:
            return None
        return cls(
            fingerprint=str(d.get("fingerprint") or ""), game_dir=d.get("game_dir"),
            fgd_paths=tuple(str(p) for p in (d.get("fgd_paths") or ())),
            entities={e.classname.lower(): e for e in (FgdEntitySchema.from_cache_dict(r) for r in (d.get("entities") or ())) if e.classname},
            materials={m.material.lower(): m for m in (MaterialIndexEntry.from_cache_dict(r) for r in (d.get("materials") or ())) if m.material},
            props={p.model_path.lower(): p for p in (PropModelIndexEntry.from_cache_dict(r) for r in (d.get("props") or ())) if p.model_path},
        )


__all__ = [
    "CATALOG_CACHE_SCHEMA_VERSION", "FgdClassKind", "FgdEntitySchema",
    "FgdIoPort", "MaterialIndexEntry", "PropModelIndexEntry", "UnifiedCatalogIndex",
]
