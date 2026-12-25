"""Pure-domain FGD entity metadata DTOs, keyvalue diff rows, and spawnflag helpers (VMF 1a).

Strictly free of Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, and ``tools/``.
``source/vmf_scene/fgd_mapping.py`` populates :class:`EntityMetadataCatalog` from
``empires.fgd`` + ``base.fgd`` and merges it over built-in verified Empires/Source
fallbacks so the UI works identically with or without an installed Empires FGD.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Mapping

from .interfaces import SceneObject

# Structural/internal keys shown in dedicated controls or suppressed from raw KV editing
_DEDICATED_KV_KEYS = frozenset(("classname", "origin", "angles", "id", "hammerid", "spawnflags"))


@dataclass(frozen=True)
class EntityKvChoice:
    """One allowed ``choices`` option for a Source Engine entity keyvalue."""

    value: str
    label: str

    @property
    def display_text(self) -> str:
        return f"{self.value} — {self.label}" if self.label else self.value


@dataclass(frozen=True)
class EntitySpawnflagBit:
    """One bit flag definition inside an entity's ``spawnflags`` bitmask."""

    bit: int
    label: str
    default_on: bool = False


@dataclass(frozen=True)
class EntityKvSpec:
    """Typed schema for a single entity keyvalue from FGD metadata."""

    name: str
    value_type: str = "string"
    display_name: str = ""
    default: str = ""
    description: str = ""
    choices: tuple[EntityKvChoice, ...] = ()
    spawnflags: tuple[EntitySpawnflagBit, ...] = ()
    read_only: bool = False

    @property
    def label(self) -> str:
        return self.display_name or self.name

    def choice_label(self, value: str) -> str | None:
        val_s = str(value).strip()
        for ch in self.choices:
            if ch.value == val_s:
                return ch.label
        return None


@dataclass(frozen=True)
class EntityClassMetadata:
    """FGD-backed metadata contract for one Source/Empires entity classname."""

    classname: str
    role: str = "entity"
    is_solid: bool = False
    faction: str | None = None
    default_model: str | None = None
    description: str = ""
    keyvalues: tuple[EntityKvSpec, ...] = ()
    spawnflags: tuple[EntitySpawnflagBit, ...] = ()

    def kv_by_name(self, name: str) -> EntityKvSpec | None:
        key_l = str(name).strip().lower()
        for spec in self.keyvalues:
            if spec.name.lower() == key_l:
                return spec
        return None

    def kv_names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.keyvalues)


@dataclass(frozen=True)
class EntityKvRow:
    """One inspected keyvalue row comparing read-only base VMF vs. active overlay state."""

    key: str
    effective_value: str
    base_value: str | None
    is_overridden: bool
    is_added: bool
    is_from_fgd_only: bool = False
    spec: EntityKvSpec | None = None

    @property
    def status_label(self) -> str:
        if self.is_overridden:
            return "Override"
        if self.is_added:
            return "Added"
        if self.is_from_fgd_only:
            return "Default"
        return "Base"


def _choices(*pairs: tuple[str, str]) -> tuple[EntityKvChoice, ...]:
    return tuple(EntityKvChoice(value=v, label=lbl) for v, lbl in pairs)


def _bool_choices() -> tuple[EntityKvChoice, ...]:
    return _choices(("0", "No"), ("1", "Yes"))


def _builtin_specs() -> dict[str, EntityClassMetadata]:
    """Verified Empires 2.39 / Source 2013 fallback metadata when empires.fgd is absent."""

    prop_common_kvs = (
        EntityKvSpec("model", "studio", "World Model", "", "Path to the StudioMDL .mdl asset."),
        EntityKvSpec("skin", "integer", "Skin", "0", "Model skin index (avoid skin 0 on rockcliff_cluster*)."),
        EntityKvSpec(
            "solid",
            "choices",
            "Collisions",
            "6",
            "Collision type used by VBSP/VPhysics.",
            choices=_choices(("0", "Not Solid"), ("2", "Use Bounding Box"), ("6", "Use VPhysics")),
        ),
        EntityKvSpec(
            "disableshadows",
            "choices",
            "Disable Shadows",
            "0",
            "Prevent prop from casting dynamic/lightmap shadows.",
            choices=_bool_choices(),
        ),
        EntityKvSpec(
            "disableselfshadowing",
            "choices",
            "Disable Self-Shadowing",
            "0",
            "Required (=1) for foliage under VRAD -StaticPropPolys.",
            choices=_bool_choices(),
        ),
        EntityKvSpec(
            "ignorenormals",
            "choices",
            "Ignore Surface Normals",
            "0",
            "Required (=1) for foliage to avoid dark foliage faces.",
            choices=_bool_choices(),
        ),
        EntityKvSpec(
            "fademindist",
            "float",
            "Start Fade Dist",
            "-1",
            "Distance (HU) where prop starts fading (-1 disables).",
        ),
        EntityKvSpec(
            "fademaxdist",
            "float",
            "End Fade Dist",
            "0",
            "Distance (HU) where prop completely fades out (0 disables).",
        ),
        EntityKvSpec(
            "fadescale",
            "float",
            "Fade Scale",
            "1",
            "Multiplier for fade distances across DX levels.",
        ),
        EntityKvSpec(
            "screenspacefade",
            "choices",
            "Screen Space Fade",
            "0",
            "Interpret fade distances as screen-space pixels instead of HU.",
            choices=_bool_choices(),
        ),
        EntityKvSpec("rendercolor", "color255", "Render Color", "255 255 255", "RGB tint (0-255)."),
        EntityKvSpec("targetname", "target_source", "Name", "", "Entity targetname for I/O."),
    )

    fog_spawnflags = (
        EntitySpawnflagBit(1, "Master (Has priority if multiple env_fog_controllers exist)", False),
    )
    trigger_hurt_spawnflags = (
        EntitySpawnflagBit(1, "Clients", True),
        EntitySpawnflagBit(2, "NPCs", False),
        EntitySpawnflagBit(4, "Pushables", False),
        EntitySpawnflagBit(8, "Physics Objects", False),
        EntitySpawnflagBit(16, "Only player ally NPCs", False),
        EntitySpawnflagBit(32, "Only clients in vehicles", False),
        EntitySpawnflagBit(64, "Everything (not including physics debris)", False),
        EntitySpawnflagBit(512, "Only clients *not* in vehicles", False),
        EntitySpawnflagBit(1024, "Physics debris", False),
    )

    entries: tuple[EntityClassMetadata, ...] = (
        EntityClassMetadata(
            classname="prop_static",
            role="prop",
            description="Static world geometry prop baked into BSP.",
            keyvalues=prop_common_kvs,
        ),
        EntityClassMetadata(
            classname="prop_dynamic",
            role="prop",
            description="Dynamic/animated StudioMDL prop (uses 1 edict).",
            keyvalues=prop_common_kvs,
        ),
        EntityClassMetadata(
            classname="prop_dynamic_override",
            role="prop",
            description="Dynamic StudioMDL prop allowing physics-compiled models.",
            keyvalues=prop_common_kvs,
        ),
        EntityClassMetadata(
            classname="light_environment",
            role="light",
            description="Directional sunlight and skylight ambient illumination.",
            keyvalues=(
                EntityKvSpec("pitch", "float", "Sun Pitch", "-45", "Downward sun elevation angle (-90 to 0)."),
                EntityKvSpec("_light", "color255", "Brightness", "255 255 255 200", "Sun RGB + intensity."),
                EntityKvSpec("_ambient", "color255", "Ambient", "255 255 255 20", "Sky ambient RGB + intensity."),
                EntityKvSpec("_lightHDR", "color255", "Brightness HDR", "-1 -1 -1 1", "HDR sunlight override."),
                EntityKvSpec("_lightscaleHDR", "float", "Brightness Scale HDR", "1", "HDR sun intensity multiplier."),
                EntityKvSpec("_ambientHDR", "color255", "Ambient HDR", "-1 -1 -1 1", "HDR ambient override."),
                EntityKvSpec("_AmbientScaleHDR", "float", "Ambient Scale HDR", "1", "HDR ambient multiplier."),
                EntityKvSpec("SunSpreadAngle", "float", "Sun Spread Angle", "0", "Angular softness of sun shadows."),
            ),
        ),
        EntityClassMetadata(
            classname="env_fog_controller",
            role="light",
            description="Controls atmospheric distance fog and far-clip plane (farz).",
            keyvalues=(
                EntityKvSpec("targetname", "target_source", "Name", ""),
                EntityKvSpec("fogenable", "choices", "Fog Enable", "1", choices=_bool_choices()),
                EntityKvSpec("fogblend", "choices", "Fog Blend", "0", choices=_bool_choices()),
                EntityKvSpec("fogcolor", "color255", "Primary Fog Color", "255 255 255"),
                EntityKvSpec("fogcolor2", "color255", "Secondary Fog Color", "255 255 255"),
                EntityKvSpec("fogstart", "float", "Fog Start", "500", "Distance (HU) where fog begins."),
                EntityKvSpec("fogend", "float", "Fog End", "2000", "Distance (HU) where fog reaches max density."),
                EntityKvSpec("fogmaxdensity", "float", "Fog Max Density", "1", "Maximum fog opacity (0.0 - 1.0)."),
                EntityKvSpec(
                    "farz",
                    "float",
                    "Far Z Clip Plane",
                    "49152",
                    "Must be positive (>= 49152 HU on large Empires maps; never -1).",
                ),
            ),
            spawnflags=fog_spawnflags,
        ),
        EntityClassMetadata(
            classname="env_sun",
            role="light",
            description="Visible sun sprite glow in the skybox.",
            keyvalues=(
                EntityKvSpec("targetname", "target_source", "Name", ""),
                EntityKvSpec("pitch", "float", "Pitch", "-45"),
                EntityKvSpec("rendercolor", "color255", "Sun Color", "255 240 200"),
                EntityKvSpec("overlaycolor", "color255", "Overlay Color", "255 240 200"),
                EntityKvSpec("size", "integer", "Size", "16"),
                EntityKvSpec("overlaysize", "integer", "Overlay Size", "32"),
                EntityKvSpec("use_angles", "choices", "Use Angles", "1", choices=_bool_choices()),
            ),
        ),
        EntityClassMetadata(
            classname="env_cubemap",
            role="entity",
            description="Specular reflection cubemap sample point.",
            keyvalues=(
                EntityKvSpec(
                    "cubemapsize",
                    "choices",
                    "Cubemap Size",
                    "0",
                    choices=_choices(
                        ("0", "Default"),
                        ("1", "1x1"),
                        ("2", "2x2"),
                        ("3", "4x4"),
                        ("4", "8x8"),
                        ("5", "16x16"),
                        ("6", "32x32"),
                        ("7", "64x64"),
                        ("8", "128x128"),
                        ("9", "256x256"),
                    ),
                ),
                EntityKvSpec("sides", "string", "Brush Faces", "", "Space-separated side IDs."),
            ),
        ),
        EntityClassMetadata(
            classname="emp_info_params",
            role="overview",
            description="Empires global match parameters (tickets, resources, teams, commander).",
            keyvalues=(
                EntityKvSpec("targetname", "target_source", "Name", ""),
                EntityKvSpec(
                    "allowedteams",
                    "choices",
                    "Allowed Teams",
                    "0",
                    choices=_choices(("0", "NF vs BE"), ("1", "NF Only"), ("2", "BE Only")),
                ),
                EntityKvSpec("nfres", "integer", "NF Starting Resources", "400"),
                EntityKvSpec("impres", "integer", "BE Starting Resources", "400"),
                EntityKvSpec("nfreinf", "integer", "NF Starting Tickets", "200"),
                EntityKvSpec("impreinf", "integer", "BE Starting Tickets", "200"),
                EntityKvSpec("autoresearch", "choices", "Auto Research", "0", choices=_bool_choices()),
                EntityKvSpec("commander", "choices", "Commander Mode", "1", choices=_bool_choices()),
            ),
        ),
        EntityClassMetadata(
            classname="emp_info_map_overview",
            role="overview",
            description="Empires minimap coordinate bounds and zoom metadata.",
            keyvalues=(
                EntityKvSpec("targetname", "target_source", "Name", ""),
                EntityKvSpec("pos_x", "float", "Overview Origin X", "0"),
                EntityKvSpec("pos_y", "float", "Overview Origin Y", "0"),
                EntityKvSpec("scale", "float", "Overview Scale", "16"),
            ),
        ),
        EntityClassMetadata(
            classname="emp_resource_point",
            role="resource",
            description="Empires refinery resource node.",
            keyvalues=(
                EntityKvSpec("targetname", "target_source", "Name", ""),
                EntityKvSpec("res_amt", "integer", "Resources per Second", "2"),
            ),
        ),
        EntityClassMetadata(
            classname="emp_resource_point_prop",
            role="resource_prop",
            description="Visual model prop linked to an Empires resource point.",
            keyvalues=(
                EntityKvSpec("targetname", "target_source", "Name", ""),
                EntityKvSpec("model", "studio", "Model", "models/props_wasteland/rockcliff01b.mdl"),
                EntityKvSpec("Enabled", "choices", "Enabled", "1", choices=_bool_choices()),
            ),
        ),
        EntityClassMetadata(
            classname="emp_cap_point",
            role="cap_point",
            is_solid=True,
            description="Empires capture point / flag objective.",
            keyvalues=(
                EntityKvSpec("targetname", "target_source", "Name", ""),
                EntityKvSpec("pointnumber", "integer", "Point Number", "1"),
                EntityKvSpec("locationName", "string", "Location Name", ""),
                EntityKvSpec("timetocap", "float", "Time to Capture (s)", "10"),
                EntityKvSpec("timetoneutral", "float", "Time to Neutral (s)", "5"),
                EntityKvSpec("playersRequiredNF", "integer", "Players Required (NF)", "1"),
                EntityKvSpec("playersRequiredImp", "integer", "Players Required (BE)", "1"),
                EntityKvSpec("canNFCap", "choices", "NF Can Capture", "1", choices=_bool_choices()),
                EntityKvSpec("canImpCap", "choices", "BE Can Capture", "1", choices=_bool_choices()),
            ),
        ),
        EntityClassMetadata(
            classname="trigger_hurt",
            role="trigger",
            is_solid=True,
            description="Trigger volume dealing periodic damage to touching players/entities.",
            keyvalues=(
                EntityKvSpec("targetname", "target_source", "Name", ""),
                EntityKvSpec("StartDisabled", "choices", "Start Disabled", "0", choices=_bool_choices()),
                EntityKvSpec("damage", "integer", "Damage", "20"),
                EntityKvSpec("damagecap", "integer", "Damage Cap", "20"),
                EntityKvSpec(
                    "damagetype",
                    "choices",
                    "Damage Type",
                    "0",
                    choices=_choices(
                        ("0", "GENERIC"),
                        ("1", "CRUSH"),
                        ("2", "BULLET"),
                        ("4", "SLASH"),
                        ("8", "BURN"),
                        ("16", "VEHICLE"),
                        ("32", "FALL"),
                        ("64", "BLAST"),
                        ("16384", "DROWN"),
                    ),
                ),
            ),
            spawnflags=trigger_hurt_spawnflags,
        ),
    )
    from ..brush_entities import builtin_solid_entity_specs

    out = {e.classname.lower(): e for e in entries}
    for spec in builtin_solid_entity_specs():
        key = spec.classname.lower()
        if key not in out:
            out[key] = spec
    return out


def _merge_class_metadata(
    primary: EntityClassMetadata,
    fallback: EntityClassMetadata | None,
) -> EntityClassMetadata:
    """Merge primary (FGD) metadata with fallback defaults so neither loses helpful specs."""

    if fallback is None:
        return primary
    merged_kvs: list[EntityKvSpec] = list(primary.keyvalues)
    seen = {spec.name.lower() for spec in merged_kvs}
    for fb_kv in fallback.keyvalues:
        if fb_kv.name.lower() not in seen:
            merged_kvs.append(fb_kv)
            seen.add(fb_kv.name.lower())
    return replace(
        primary,
        default_model=primary.default_model or fallback.default_model,
        description=primary.description or fallback.description,
        keyvalues=tuple(merged_kvs),
        spawnflags=primary.spawnflags if primary.spawnflags else fallback.spawnflags,
    )


class EntityMetadataCatalog:
    """Case-insensitive lookup table of :class:`EntityClassMetadata` backed by FGD + built-in defaults."""

    def __init__(
        self,
        specs: Mapping[str, EntityClassMetadata] | Iterable[EntityClassMetadata] = (),
        *,
        fgd_path: str | None = None,
        include_builtins: bool = True,
    ) -> None:
        builtins = _builtin_specs() if include_builtins else {}
        merged: dict[str, EntityClassMetadata] = dict(builtins)
        items: Iterable[EntityClassMetadata]
        if isinstance(specs, Mapping):
            items = specs.values()
        else:
            items = specs
        for spec in items:
            key = spec.classname.strip().lower()
            if not key:
                continue
            merged[key] = _merge_class_metadata(spec, builtins.get(key))
        self._specs = merged
        self._fgd_path = fgd_path

    @property
    def fgd_path(self) -> str | None:
        return self._fgd_path

    def __len__(self) -> int:
        return len(self._specs)

    def get(self, classname: str) -> EntityClassMetadata | None:
        return self._specs.get(str(classname).strip().lower())

    def describe(self, classname: str, *, is_solid: bool = False) -> EntityClassMetadata:
        found = self.get(classname)
        if found is not None:
            return found
        return EntityClassMetadata(classname=str(classname), is_solid=bool(is_solid))

    def kv_spec(self, classname: str, key: str) -> EntityKvSpec | None:
        meta = self.get(classname)
        return meta.kv_by_name(key) if meta is not None else None

    def all_classnames(self) -> tuple[str, ...]:
        return tuple(sorted(meta.classname for meta in self._specs.values()))

    def solid_classnames(self) -> tuple[str, ...]:
        """Return all FGD SolidClass names sorted with ``func_detail`` first."""
        solids = sorted(
            (meta.classname for meta in self._specs.values() if meta.is_solid),
            key=lambda name: (0 if name.lower() == "func_detail" else 1, name.lower()),
        )
        return tuple(solids)


_DEFAULT_CATALOG: EntityMetadataCatalog | None = None


def default_entity_metadata_catalog() -> EntityMetadataCatalog:
    """Return the built-in zero-disk-I/O Empires/Source entity metadata catalog."""
    global _DEFAULT_CATALOG
    if _DEFAULT_CATALOG is None:
        _DEFAULT_CATALOG = EntityMetadataCatalog()
    return _DEFAULT_CATALOG


def parse_spawnflags_int(kv_map: Mapping[str, str]) -> int:
    """Extract the integer ``spawnflags`` bitmask from an entity KV mapping (case-insensitive)."""

    for k, v in kv_map.items():
        if str(k).lower() == "spawnflags":
            try:
                return max(0, int(float(str(v).strip())))
            except (TypeError, ValueError):
                return 0
    return 0


def toggle_spawnflag_bit(flags: int, bit: int, enabled: bool) -> int:
    """Return *flags* with *bit* set or cleared."""

    mask = int(bit)
    cur = max(0, int(flags))
    if enabled:
        return cur | mask
    return cur & ~mask


def build_entity_kv_rows(
    obj: SceneObject,
    *,
    base_obj: SceneObject | None = None,
    meta: EntityClassMetadata | None = None,
    include_fgd_unset: bool = False,
    include_spawnflags: bool = False,
) -> tuple[EntityKvRow, ...]:
    """Build deterministic inspected keyvalue rows distinguishing base vs. overlay overrides."""

    excluded = _DEDICATED_KV_KEYS - ({"spawnflags"} if include_spawnflags else set())

    eff_map: dict[str, tuple[str, str]] = {}
    for k, v in obj.kv:
        ks = str(k)
        kl = ks.lower()
        if kl.startswith("_mapire_") or kl in excluded:
            continue
        eff_map[kl] = (ks, str(v))
    if obj.model and "model" not in eff_map:
        eff_map["model"] = ("model", str(obj.model))

    base_map: dict[str, tuple[str, str]] = {}
    if base_obj is not None:
        for k, v in base_obj.kv:
            ks = str(k)
            kl = ks.lower()
            if kl.startswith("_mapire_") or kl in excluded:
                continue
            base_map[kl] = (ks, str(v))
        if base_obj.model and "model" not in base_map:
            base_map["model"] = ("model", str(base_obj.model))

    is_added_ent = obj.origin_layer == "added" or obj.hammer_id is None
    rows: list[EntityKvRow] = []
    seen: set[str] = set()

    # 1) All effective keys currently present on the entity (preserving deterministic sorted order)
    for kl in sorted(eff_map.keys()):
        orig_key, eff_val = eff_map[kl]
        spec = meta.kv_by_name(orig_key) if meta is not None else None
        if is_added_ent:
            rows.append(
                EntityKvRow(
                    key=orig_key,
                    effective_value=eff_val,
                    base_value=None,
                    is_overridden=False,
                    is_added=True,
                    spec=spec,
                )
            )
        else:
            base_entry = base_map.get(kl)
            base_val = base_entry[1] if base_entry is not None else None
            is_ovr = (base_entry is None) or (eff_val != base_val)
            rows.append(
                EntityKvRow(
                    key=orig_key,
                    effective_value=eff_val,
                    base_value=base_val,
                    is_overridden=is_ovr,
                    is_added=False,
                    spec=spec,
                )
            )
        seen.add(kl)

    # 2) Optional unset FGD keys so mappers can browse defaults directly
    if include_fgd_unset and meta is not None:
        for spec in meta.keyvalues:
            kl = spec.name.lower()
            if kl in seen or kl in excluded:
                continue
            rows.append(
                EntityKvRow(
                    key=spec.name,
                    effective_value=spec.default,
                    base_value=None,
                    is_overridden=False,
                    is_added=False,
                    is_from_fgd_only=True,
                    spec=spec,
                )
            )
            seen.add(kl)

    return tuple(rows)


__all__ = [
    "EntityClassMetadata",
    "EntityKvChoice",
    "EntityKvRow",
    "EntityKvSpec",
    "EntityMetadataCatalog",
    "EntitySpawnflagBit",
    "build_entity_kv_rows",
    "default_entity_metadata_catalog",
    "parse_spawnflags_int",
    "toggle_spawnflag_bit",
]
