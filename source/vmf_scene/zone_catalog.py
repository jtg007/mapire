"""Empires VPK model & entity catalog bridge for Wave-2 procedural zones and prop placement (D-161).

Connects ``core/scene/procedural_zones.py`` to the verified Empires VPK models in
``source/prop_catalog.py`` without leaking Empires paths into ``core/``.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.props import PROP_KINDS
from core.scene.overlay import ProceduralZone
from core.scene.procedural_zones import ZONE_RULE_PRESETS, ZoneModelSpec
from source.prop_catalog import ECOLOGY_PROP_MODELS, PROP_MODELS


_PROP_KIND_BY_ID = {k.kind_id: k for k in PROP_KINDS}


@dataclass(frozen=True)
class PlaceableCatalogEntry:
    """One verified Empires prop or gameplay entity available in Mapire's Wave-2 Add-Entity picker."""

    entry_id: str
    label: str
    category: str
    classname: str
    kind: str
    model: str = ""
    z_offset_hu: float = 0.0
    footprint_radius_hu: float = 64.0
    default_keyvalues: tuple[tuple[str, str], ...] = ()


def resolve_empires_zone_models(zone: ProceduralZone) -> tuple[ZoneModelSpec, ...]:
    """Resolve ``zone.rule_preset`` into verified Empires VPK ``ZoneModelSpec`` entries."""
    preset = ZONE_RULE_PRESETS.get(zone.rule_preset, ZONE_RULE_PRESETS["temperate_forest"])
    eco_map = ECOLOGY_PROP_MODELS.get(preset.ecology, PROP_MODELS)
    specs: list[ZoneModelSpec] = []
    for kind_id, kind_weight in preset.kind_weights:
        models = eco_map.get(kind_id) or PROP_MODELS.get(kind_id) or ()
        if not models:
            continue
        kind_meta = _PROP_KIND_BY_ID.get(kind_id)
        radius = float(kind_meta.footprint_radius_hu) if kind_meta is not None else 96.0
        per_model_weight = float(kind_weight) / float(len(models))
        for pm in models:
            specs.append(
                ZoneModelSpec(
                    model=pm.model,
                    z_offset_hu=float(pm.z_offset_hu),
                    footprint_radius_hu=radius,
                    fade_min_hu=float(pm.fade_min_hu),
                    fade_max_hu=float(pm.fade_max_hu),
                    no_shadow=bool(pm.no_shadow),
                    weight=per_model_weight,
                )
            )
    return tuple(specs)


def build_empires_placeable_catalog() -> tuple[PlaceableCatalogEntry, ...]:
    """Return curated verified Empires props + core gameplay entities for interactive placement."""
    entries: list[PlaceableCatalogEntry] = []
    seen_models: set[str] = set()

    # 1) Verified Empires static props grouped by ecology & kind
    for ecology_name, eco_dict in (
        ("Temperate", ECOLOGY_PROP_MODELS["temperate_canyon"]),
        ("Tropical", ECOLOGY_PROP_MODELS["tropical_archipelago"]),
        ("Coast", ECOLOGY_PROP_MODELS["maritime_coast"]),
    ):
        for kind_id in ("tree", "tree_small", "bush", "rock_large", "rock_medium", "cliff_rock"):
            models = eco_dict.get(kind_id, ())
            kind_meta = _PROP_KIND_BY_ID.get(kind_id)
            radius = float(kind_meta.footprint_radius_hu) if kind_meta is not None else 96.0
            for pm in models:
                if pm.model in seen_models:
                    continue
                seen_models.add(pm.model)
                short = pm.model.rsplit("/", 1)[-1].replace(".mdl", "")
                kvs: list[tuple[str, str]] = [("solid", "6")]
                if pm.fade_min_hu > 0.0:
                    kvs.append(("fademindist", f"{pm.fade_min_hu:.0f}"))
                if pm.fade_max_hu > 0.0:
                    kvs.append(("fademaxdist", f"{pm.fade_max_hu:.0f}"))
                if pm.no_shadow:
                    kvs.append(("disableshadows", "1"))
                entries.append(
                    PlaceableCatalogEntry(
                        entry_id=f"prop:{short}",
                        label=f"{ecology_name} · {kind_id}: {short}",
                        category=f"Props ({ecology_name})",
                        classname="prop_static",
                        kind="prop",
                        model=pm.model,
                        z_offset_hu=float(pm.z_offset_hu),
                        footprint_radius_hu=radius,
                        default_keyvalues=tuple(kvs),
                    )
                )

    # 2) Verified Empires gameplay entities (from empires.fgd)
    entries.extend(
        (
            PlaceableCatalogEntry(
                entry_id="ent:emp_resource_point",
                label="Empires · Resource Node (emp_resource_point)",
                category="Empires Entities",
                classname="emp_resource_point",
                kind="resource",
                z_offset_hu=4.0,
                footprint_radius_hu=96.0,
                default_keyvalues=(("resource_amount", "2"),),
            ),
            PlaceableCatalogEntry(
                entry_id="ent:info_player_imp",
                label="Empires · Brenodi Spawn (info_player_imp)",
                category="Empires Entities",
                classname="info_player_imp",
                kind="spawn",
                z_offset_hu=8.0,
                footprint_radius_hu=32.0,
            ),
            PlaceableCatalogEntry(
                entry_id="ent:info_player_nf",
                label="Empires · Northern Faction Spawn (info_player_nf)",
                category="Empires Entities",
                classname="info_player_nf",
                kind="spawn",
                z_offset_hu=8.0,
                footprint_radius_hu=32.0,
            ),
            PlaceableCatalogEntry(
                entry_id="ent:emp_imp_commander",
                label="Empires · BE Commander Start (emp_imp_commander)",
                category="Empires Entities",
                classname="emp_imp_commander",
                kind="commander",
                z_offset_hu=16.0,
                footprint_radius_hu=160.0,
            ),
            PlaceableCatalogEntry(
                entry_id="ent:emp_nf_commander",
                label="Empires · NF Commander Start (emp_nf_commander)",
                category="Empires Entities",
                classname="emp_nf_commander",
                kind="commander",
                z_offset_hu=16.0,
                footprint_radius_hu=160.0,
            ),
            PlaceableCatalogEntry(
                entry_id="ent:emp_ammo_crate",
                label="Empires · Ammo Crate (emp_ammo_crate)",
                category="Empires Entities",
                classname="emp_ammo_crate",
                kind="crate",
                z_offset_hu=4.0,
                footprint_radius_hu=40.0,
            ),
        )
    )
    return tuple(entries)


__all__ = [
    "PlaceableCatalogEntry",
    "build_empires_placeable_catalog",
    "resolve_empires_zone_models",
]
