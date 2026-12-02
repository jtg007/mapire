"""Data-driven Empires entity mapping loaded from ``empires.fgd`` (D-160).

Avoids guessing Empires entity definitions: reads ``empires.fgd`` via
``srctools.fgd`` (with a resilient fallback when included Valve base FGDs
contain syntax quirks) and combines it with known Empires gameplay roles
verified against real VMFs and official templates.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from srctools.fgd import EntityDef, EntityTypes, FGD, FGDParseError
from srctools.filesys import RawFileSystem, VirtualFileSystem

from ..game_paths import find_empires_game_dir
from ._locale import c_numeric_locale
from ._locale import c_numeric_locale

_STUDIO_RE = re.compile(r'studio\(\s*"([^"]+)"\s*\)', re.IGNORECASE)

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
    if c in ("prop_static", "prop_dynamic", "prop_dynamic_override", "prop_physics", "prop_physics_multiplayer", "prop_physics_respawnable", "prop_detail", "cycler", "cycler_actor"):
        return "prop", None
    if c == "func_instance":
        return "instance", None
    if c == "sky_camera":
        return "sky", None
    if c in ("light_environment", "env_sun", "env_fog_controller"):
        return "light", None
    if c in ("func_detail", "func_brush", "func_wall", "func_wall_toggle", "func_breakable", "func_door", "func_rotating", "func_physbox"):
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
        # srctools HelperModel stores model path in .model or string repr
        model = getattr(helper, "model", None)
        if isinstance(model, str) and model.strip():
            return model.strip().replace("\\", "/")
    return None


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
                    model = _extract_studio_model(ed)
                    kv_names = tuple(sorted(k for k in ed.keyvalues)) if hasattr(ed, "keyvalues") else ()
                    specs[key] = EntityClassSpec(
                        classname=name,
                        role=role,
                        is_solid=is_solid,
                        faction=faction,
                        default_model=model,
                        description=(ed.desc or "").strip(),
                        kv_names=kv_names,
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
                        )

        return cls(specs, fgd_path=loaded_path)

    @staticmethod
    def _parse_fgd_resilient(fgd_path: Path) -> FGD | None:
        """Parse FGD via ``srctools.fgd``; if an ``@include`` fails, parse standalone."""
        fgd = FGD()
        try:
            with c_numeric_locale():
                fsys = RawFileSystem(fgd_path.parent)
                fgd.parse_file(fsys, fsys[fgd_path.name], eval_bases=True, ignore_unknown_valuetype=True)
            return fgd
        except (FGDParseError, OSError, KeyError, ValueError):
            pass

        # Fallback: strip @include lines (e.g. broken Valve halflife2.fgd shipped with Empires)
        try:
            text = fgd_path.read_text(encoding="utf-8", errors="replace")
            stripped = "\n".join(
                line for line in text.splitlines() if not line.strip().lower().startswith("@include")
            )
            with c_numeric_locale():
                vfs = VirtualFileSystem({fgd_path.name: stripped})
                fgd_solo = FGD()
                fgd_solo.parse_file(vfs, vfs[fgd_path.name], eval_bases=False, ignore_unknown_valuetype=True)
            return fgd_solo
        except (FGDParseError, OSError, KeyError, ValueError):
            return None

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

    def __len__(self) -> int:
        return len(self._specs)


__all__ = [
    "EmpiresEntityMapping",
    "EntityClassSpec",
    "find_empires_fgd",
]
