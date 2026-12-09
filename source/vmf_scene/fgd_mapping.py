"""Data-driven Empires entity mapping loaded from ``empires.fgd`` (D-160, VMF 1a).

Avoids guessing Empires entity definitions: reads ``empires.fgd`` (and valid
``@include`` base FGDs such as ``base.fgd``) via ``srctools.fgd`` with resilient
per-include fallback when Valve base FGDs contain syntax quirks, and exposes
KV types, default values, ``choices`` options, and ``spawnflags`` bits as pure
``core.scene.entity_catalog`` DTOs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from srctools.fgd import EntityDef, EntityTypes, FGD, FGDParseError, ValueTypes
from srctools.filesys import RawFileSystem, VirtualFileSystem

from core.scene.entity_catalog import (
    EntityClassMetadata,
    EntityKvChoice,
    EntityKvSpec,
    EntityMetadataCatalog,
    EntitySpawnflagBit,
)

from ..game_paths import find_empires_game_dir
from ._locale import c_numeric_locale

_STUDIO_RE = re.compile(r'studio\(\s*"([^"]+)"\s*\)', re.IGNORECASE)
_INCLUDE_RE = re.compile(r'^\s*@include\s+"([^"]+)"', re.IGNORECASE)

# Verified Empires 2.39 SDK 2013 default models for entities whose FGD entries omit studio(...)
# or when empires.fgd is unavailable.
_VERIFIED_EMPIRES_DEFAULT_MODELS: dict[str, str] = {
    "emp_imp_commander": "models/imperial/vehicles/ground/command/imp_command.mdl",
    "emp_nf_commander": "models/nf/vehicles/ground/command/nf_command.mdl",
    "emp_building_imp_airfactory": "models/imperial/buildings/airfactory/imp_airfactory.mdl",
    "emp_building_imp_armory": "models/imperial/buildings/armory/imp_armory.mdl",
    "emp_building_imp_barracks": "models/imperial/buildings/barracks/imp_barracks.mdl",
    "emp_building_imp_eng_camera": "models/imperial/turrets/camera/imp_camera.mdl",
    "emp_building_imp_eng_radar": "models/imperial/turrets/radar/imp_radar.mdl",
    "emp_building_imp_mgturret": "models/imperial/turrets/mg_lvl1/imp_turret_mg_lvl1.mdl",
    "emp_building_imp_mlturret": "models/imperial/turrets/ml_lvl1/imp_turret_ml_lvl1.mdl",
    "emp_building_imp_radar": "models/imperial/buildings/radar/imp_radar.mdl",
    "emp_building_imp_refinery": "models/imperial/buildings/refinery/imp_refinery.mdl",
    "emp_building_imp_repairstation": "models/imperial/buildings/repairpad/imp_repairpad.mdl",
    "emp_building_imp_vehiclefactory": "models/imperial/buildings/vehiclefactory/imp_vehiclefactory.mdl",
    "emp_building_nf_armory": "models/nf/buildings/armory/nf_armory.mdl",
    "emp_building_nf_barracks": "models/nf/buildings/barracks/nf_barracks.mdl",
    "emp_building_nf_eng_camera": "models/nf/turrets/camera/nf_camera.mdl",
    "emp_building_nf_eng_radar": "models/nf/turrets/radar/nf_radar.mdl",
    "emp_building_nf_mgturret": "models/nf/turrets/mg_lvl1/nf_turret_mg_lvl1.mdl",
    "emp_building_nf_mlturret": "models/nf/turrets/ml_lvl1/nf_turret_ml_lvl1.mdl",
    "emp_building_nf_radar": "models/nf/buildings/radar/nf_radar.mdl",
    "emp_building_nf_refinery": "models/nf/buildings/refinery/nf_refinery.mdl",
    "emp_building_nf_repairstation": "models/nf/buildings/repairpad/nf_repairpad.mdl",
    "emp_building_nf_vehiclefactory": "models/nf/buildings/vehiclefactory/nf_vehiclefactory.mdl",
    "emp_imp_ammo_crate": "models/imperial/props/imp_crateammo.mdl",
    "emp_nf_ammo_crate": "models/nf/props/nf_crateammo.mdl",
    "emp_imp_health_crate": "models/imperial/props/imp_cratehealth.mdl",
    "emp_nf_health_crate": "models/nf/props/nf_cratehealth.mdl",
    "emp_resource_point_prop": "models/props_wasteland/rockcliff01b.mdl",
    "emp_cap_model": "models/common/props_system/flagpole01_neutral.mdl",
}


@dataclass(frozen=True)
class EntityClassSpec:
    """Metadata for one entity classname (all lookups are case-insensitive)."""

    classname: str
    role: str  # "commander", "spawn", "resource", "cap_point", "building", "overview", "prop", "restrict", "crate", "instance", "light", "sky", "entity"
    is_solid: bool = False
    faction: str | None = None  # "BE", "NF", or None
    default_model: str | None = None
    description: str = ""
    kv_names: tuple[str, ...] = ()
    kv_specs: tuple[EntityKvSpec, ...] = ()
    spawnflags: tuple[EntitySpawnflagBit, ...] = ()

    def to_metadata(self) -> EntityClassMetadata:
        return EntityClassMetadata(
            classname=self.classname,
            role=self.role,
            is_solid=self.is_solid,
            faction=self.faction,
            default_model=self.default_model,
            description=self.description,
            keyvalues=self.kv_specs,
            spawnflags=self.spawnflags,
        )


def _infer_role_and_faction(classname_lower: str, is_solid: bool) -> tuple[str, str | None]:
    c = classname_lower
    faction: str | None = None
    if "_imp_" in c or c.endswith("_imp") or "_be_" in c or c.endswith("_be"):
        faction = "BE"
    elif "_nf_" in c or c.endswith("_nf"):
        faction = "NF"

    if c in ("emp_imp_commander", "emp_nf_commander"):
        return "commander", ("BE" if "imp" in c else "NF")
    if c in ("emp_info_player_imp", "emp_info_player_nf", "info_player_start"):
        return "spawn", faction
    if c == "emp_resource_point":
        return "resource", None
    if c == "emp_resource_point_prop":
        return "resource_prop", None
    if c in ("emp_cap_point", "emp_cap_model"):
        return "cap_point", None
    if c.startswith("emp_building_"):
        return "building", faction
    if c in ("emp_info_params", "emp_info_map_overview"):
        return "overview", None
    if c in ("emp_comm_restrict", "emp_eng_restrict", "emp_infantry_restrict", "emp_mine_restrict"):
        return "restrict", None
    if c.endswith("_ammo_crate") or c.endswith("_health_crate"):
        return "crate", faction
    if c in (
        "prop_static",
        "prop_dynamic",
        "prop_dynamic_override",
        "prop_physics",
        "prop_physics_multiplayer",
        "prop_physics_respawnable",
        "prop_detail",
        "cycler",
        "cycler_actor",
    ):
        return "prop", None
    if c == "func_instance":
        return "instance", None
    if c == "sky_camera":
        return "sky", None
    if c in ("light_environment", "env_sun", "env_fog_controller"):
        return "light", None
    if c in (
        "func_detail",
        "func_brush",
        "func_wall",
        "func_wall_toggle",
        "func_breakable",
        "func_door",
        "func_rotating",
        "func_physbox",
    ):
        return "brush_entity", None
    if c in ("func_areaportal", "func_occluder", "func_viscluster", "func_ladder"):
        return "technical_brush", None
    if c.startswith("trigger_"):
        return "trigger", None
    if is_solid:
        return "brush_entity", faction
    return "entity", faction


def _extract_studio_model(ed: EntityDef) -> str | None:
    for helper in ed.helpers:
        model = getattr(helper, "model", None)
        if isinstance(model, str) and model.strip():
            return model.strip().replace("\\", "/")
    return None


def _normalize_value_type(vtype: ValueTypes | str) -> str:
    if isinstance(vtype, ValueTypes):
        val = str(vtype.value).strip().lower()
        if val in ("bool", "boolean"):
            return "boolean"
        if val in ("int", "integer"):
            return "integer"
        return val or vtype.name.lower()
    return str(vtype).strip().lower() or "string"


def _collect_inherited_kvs_and_model(
    fgd: FGD,
    ed: EntityDef,
    *,
    visited: set[str] | None = None,
) -> tuple[dict[str, object], str | None]:
    """Safely collect inherited keyvalue definitions and studio model without failing on missing bases."""

    seen = visited if visited is not None else set()
    cname_l = str(ed.classname).lower()
    if cname_l in seen:
        return {}, None
    seen.add(cname_l)

    merged: dict[str, object] = {}
    studio_model: str | None = None

    for base_ref in getattr(ed, "bases", ()):
        base_name = base_ref.classname if hasattr(base_ref, "classname") else str(base_ref)
        base_ed = fgd.entities.get(base_name.lower())
        if base_ed is None:
            continue
        base_kvs, base_model = _collect_inherited_kvs_and_model(fgd, base_ed, visited=seen)
        merged.update(base_kvs)
        if base_model and studio_model is None:
            studio_model = base_model

    own_model = _extract_studio_model(ed)
    if own_model:
        studio_model = own_model

    for k, tag_map in getattr(ed, "keyvalues", {}).items():
        if not tag_map:
            continue
        # Prefer untagged entry when present, otherwise first deterministic entry
        kv_def = tag_map.get(frozenset()) if isinstance(tag_map, dict) else None
        if kv_def is None and isinstance(tag_map, dict):
            kv_def = next(iter(tag_map.values()))
        if kv_def is not None:
            merged[str(k)] = kv_def

    return merged, studio_model


def _convert_kv_defs(raw_kvs: dict[str, object]) -> tuple[tuple[EntityKvSpec, ...], tuple[EntitySpawnflagBit, ...]]:
    """Convert srctools ``KVDef`` entries into immutable ``core.scene.entity_catalog`` DTOs."""

    specs: list[EntityKvSpec] = []
    spawnflags: list[EntitySpawnflagBit] = []

    for key_name in sorted(raw_kvs.keys(), key=lambda s: s.lower()):
        kv_def = raw_kvs[key_name]
        vtype = getattr(kv_def, "type", ValueTypes.STRING)
        vtype_str = _normalize_value_type(vtype)
        disp = str(getattr(kv_def, "disp_name", "") or "").strip()
        default_val = str(getattr(kv_def, "default", "") or "")
        desc = str(getattr(kv_def, "desc", "") or "").strip()
        read_only = bool(getattr(kv_def, "readonly", False))
        raw_options = getattr(kv_def, "options", None)

        choices: list[EntityKvChoice] = []
        kv_flags: list[EntitySpawnflagBit] = []

        if vtype is ValueTypes.SPAWNFLAGS and raw_options:
            for opt in raw_options:
                bit = int(getattr(opt, "bitflag", 0) or 0)
                if bit <= 0:
                    continue
                lbl = str(getattr(opt, "name", "") or "").strip() or f"Flag {bit}"
                def_on = bool(getattr(opt, "default", False))
                kv_flags.append(EntitySpawnflagBit(bit=bit, label=lbl, default_on=def_on))
            kv_flags.sort(key=lambda b: b.bit)
            if key_name.lower() == "spawnflags":
                spawnflags = kv_flags
        elif vtype is ValueTypes.CHOICES and raw_options:
            for opt in raw_options:
                val = str(getattr(opt, "value", "") or "")
                lbl = str(getattr(opt, "name", "") or "").strip()
                choices.append(EntityKvChoice(value=val, label=lbl))

        specs.append(
            EntityKvSpec(
                name=str(getattr(kv_def, "name", key_name) or key_name),
                value_type=vtype_str,
                display_name=disp,
                default=default_val,
                description=desc,
                choices=tuple(choices),
                spawnflags=tuple(kv_flags),
                read_only=read_only,
            )
        )

    return tuple(specs), tuple(spawnflags)


def find_empires_fgd(game_dir: str | Path | None = None) -> Path | None:
    """Locate ``empires.fgd`` next to the configured Empires game directory."""
    gd = Path(game_dir) if game_dir is not None else find_empires_game_dir()
    if gd is None:
        return None
    for candidate in (gd.parent / "bin" / "empires.fgd", gd / "bin" / "empires.fgd"):
        if candidate.is_file():
            return candidate
    return None


class EmpiresEntityMapping:
    """Case-insensitive mapping of Empires/Source entity classes."""

    def __init__(self, specs: dict[str, EntityClassSpec], *, fgd_path: Path | None = None) -> None:
        self._specs = {k.lower(): v for k, v in specs.items()}
        self.fgd_path = fgd_path

    @classmethod
    def from_fgd(cls, fgd_path: str | Path | None = None) -> "EmpiresEntityMapping":
        specs: dict[str, EntityClassSpec] = {}
        resolved_path = Path(fgd_path) if fgd_path is not None else find_empires_fgd()
        loaded_path: Path | None = None

        if resolved_path is not None and resolved_path.is_file():
            fgd = cls._parse_fgd_resilient(resolved_path)
            if fgd is not None:
                loaded_path = resolved_path
                for name, ed in fgd.entities.items():
                    if ed.type is EntityTypes.BASE:
                        continue
                    key = name.lower()
                    is_solid = ed.type is EntityTypes.BRUSH
                    role, faction = _infer_role_and_faction(key, is_solid)
                    raw_kvs, model = _collect_inherited_kvs_and_model(fgd, ed)
                    kv_specs, spawnflags = _convert_kv_defs(raw_kvs)
                    kv_names = tuple(spec.name for spec in kv_specs)
                    specs[key] = EntityClassSpec(
                        classname=name,
                        role=role,
                        is_solid=is_solid,
                        faction=faction,
                        default_model=model,
                        description=(ed.desc or "").strip(),
                        kv_names=kv_names,
                        kv_specs=kv_specs,
                        spawnflags=spawnflags,
                    )

            # Supplement studio("...") helpers via lightweight regex if any FGD entry lacked model
            try:
                raw_text = resolved_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                raw_text = ""
            if raw_text:
                for match in re.finditer(
                    r"@(PointClass|SolidClass|NPCClass)\b([^=]*)=\s*([A-Za-z0-9_]+)",
                    raw_text,
                ):
                    kind_tok, header, cname = match.group(1), match.group(2), match.group(3)
                    key = cname.lower()
                    is_solid = kind_tok.lower() == "solidclass"
                    studio_m = _STUDIO_RE.search(header)
                    studio_path = studio_m.group(1).replace("\\", "/") if studio_m else None
                    if key not in specs:
                        role, faction = _infer_role_and_faction(key, is_solid)
                        specs[key] = EntityClassSpec(
                            classname=cname,
                            role=role,
                            is_solid=is_solid,
                            faction=faction,
                            default_model=studio_path,
                        )
                    elif specs[key].default_model is None and studio_path is not None:
                        prev = specs[key]
                        specs[key] = EntityClassSpec(
                            classname=prev.classname,
                            role=prev.role,
                            is_solid=prev.is_solid,
                            faction=prev.faction,
                            default_model=studio_path,
                            description=prev.description,
                            kv_names=prev.kv_names,
                            kv_specs=prev.kv_specs,
                            spawnflags=prev.spawnflags,
                        )

        return cls(specs, fgd_path=loaded_path)

    @staticmethod
    def _parse_fgd_resilient(fgd_path: Path) -> FGD | None:
        """Parse FGD via ``srctools.fgd``; if an ``@include`` fails, parse valid includes + main file."""
        fgd = FGD()
        try:
            with c_numeric_locale():
                fsys = RawFileSystem(fgd_path.parent)
                fgd.parse_file(fsys, fsys[fgd_path.name], eval_bases=True, ignore_unknown_valuetype=True)
            return fgd
        except (FGDParseError, OSError, KeyError, ValueError):
            pass

        # Selective fallback: parse valid @include files (e.g. base.fgd) individually so a single
        # broken Valve include (such as halflife2.fgd) never drops standard base entities/KVs.
        try:
            text = fgd_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

        include_names: list[str] = []
        stripped_lines: list[str] = []
        for line in text.splitlines():
            m = _INCLUDE_RE.match(line)
            if m:
                include_names.append(m.group(1).strip())
            else:
                stripped_lines.append(line)

        fgd_merged = FGD()
        fsys = RawFileSystem(fgd_path.parent)
        with c_numeric_locale():
            for inc_name in include_names:
                inc_path = fgd_path.parent / inc_name
                if not inc_path.is_file():
                    continue
                try:
                    fgd_merged.parse_file(
                        fsys,
                        fsys[inc_name],
                        eval_bases=False,
                        ignore_unknown_valuetype=True,
                    )
                except (FGDParseError, OSError, KeyError, ValueError):
                    continue
            try:
                vfs = VirtualFileSystem({fgd_path.name: "\n".join(stripped_lines)})
                fgd_merged.parse_file(
                    vfs,
                    vfs[fgd_path.name],
                    eval_bases=False,
                    ignore_unknown_valuetype=True,
                )
            except (FGDParseError, OSError, KeyError, ValueError):
                return fgd_merged if fgd_merged.entities else None
        return fgd_merged

    def classify(self, classname: str, *, has_solids: bool = False) -> EntityClassSpec:
        key = classname.strip().lower()
        found = self._specs.get(key)
        if found is not None:
            if found.default_model is None and key in _VERIFIED_EMPIRES_DEFAULT_MODELS:
                return EntityClassSpec(
                    classname=found.classname,
                    role=found.role,
                    is_solid=found.is_solid,
                    faction=found.faction,
                    default_model=_VERIFIED_EMPIRES_DEFAULT_MODELS[key],
                    description=found.description,
                    kv_names=found.kv_names,
                    kv_specs=found.kv_specs,
                    spawnflags=found.spawnflags,
                )
            return found
        role, faction = _infer_role_and_faction(key, has_solids)
        return EntityClassSpec(
            classname=classname,
            role=role,
            is_solid=has_solids,
            faction=faction,
            default_model=_VERIFIED_EMPIRES_DEFAULT_MODELS.get(key),
        )

    def to_metadata_catalog(self) -> EntityMetadataCatalog:
        """Export parsed FGD entity specs as pure ``core.scene.EntityMetadataCatalog`` DTOs."""

        meta_map: dict[str, EntityClassMetadata] = {}
        for key, spec in self._specs.items():
            resolved = self.classify(spec.classname, has_solids=spec.is_solid)
            meta_map[key] = resolved.to_metadata()
        return EntityMetadataCatalog(
            meta_map,
            fgd_path=str(self.fgd_path) if self.fgd_path is not None else None,
            include_builtins=True,
        )

    def __len__(self) -> int:
        return len(self._specs)


__all__ = [
    "EmpiresEntityMapping",
    "EntityClassSpec",
    "find_empires_fgd",
]
