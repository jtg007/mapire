"""Pure-core 64-player Empires multiplayer performance optimizers.

Provides deterministic, 1-Undo ACID helpers for:
- ``auto_populate_prop_static_fade``: automatically fills Empires-safe 4-tier
  ``fademindist``/``fademaxdist`` on newly placed ``prop_static`` entities unless
  explicitly overridden by the caller (or Tier 4 terrain silhouette models).
- ``optimize_props_for_vmf``: applies :func:`build_prop_optimization_plan`
  non-destructively across all ``prop_static`` entities in a VMF overlay
  (bounding-box fade distances + VRAD foliage ``disableselfshadowing``/``ignorenormals``).
- ``convert_dynamic_lights_for_vmf`` / ``convert_dynamic_lights_for_procedural``:
  replaces costly DX9 per-frame ``light_dynamic`` entities with zero-runtime-cost
  unnamed baked ``light_spot`` entities plus switchable ``env_sprite`` status beacons
  (rewriting ``TurnOn``/``TurnOff``/``Toggle`` I/O targets to ``ShowSprite``/``HideSprite``/``ToggleSprite``).

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

from .project_state import ProjectState
from .scene.overlay import AddedEntity, VmfOverlayDocument
from .scene.vmf_atmosphere import resolve_vmf_atmosphere
from .scene.vmf_audit import (
    build_prop_optimization_plan,
    compute_prop_fade_from_bounds,
    normalize_asset_path,
)
from .scene.vmf_math import kv_ci as _kv_ci

DEFAULT_SIGNAL_SPRITE_MODEL: str = "sprites/glow01.spr"

_LIGHT_INPUT_TO_SPRITE: Mapping[str, str] = {
    "turnon": "ShowSprite",
    "turnoff": "HideSprite",
    "toggle": "ToggleSprite",
}


@dataclass(frozen=True)
class PropOptBatchOutcome:
    """Receipt returned by ``optimize_props`` finish op."""

    optimized_count: int
    fade_updated_count: int
    foliage_flagged_count: int
    skipped_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "optimized_count": int(self.optimized_count),
            "fade_updated_count": int(self.fade_updated_count),
            "foliage_flagged_count": int(self.foliage_flagged_count),
            "skipped_count": int(self.skipped_count),
        }


@dataclass(frozen=True)
class DynamicLightOptOutcome:
    """Receipt returned by ``convert_dynamic_lights`` finish op."""

    converted_count: int
    created_baked_light_ids: tuple[str, ...]
    created_sprite_ids: tuple[str, ...]
    rewritten_io_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "converted_count": int(self.converted_count),
            "created_baked_light_ids": list(self.created_baked_light_ids),
            "created_sprite_ids": list(self.created_sprite_ids),
            "rewritten_io_count": int(self.rewritten_io_count),
        }


def auto_populate_prop_static_fade(
    kvs: dict[str, str],
    *,
    classname: str,
    model: str,
    scale: float = 1.0,
    catalog_index: Any | None = None,
    fog_end_hu: float | None = None,
    fog_max_density: float = 0.82,
) -> bool:
    """Populate Empires-safe 4-tier ``fademindist``/``fademaxdist`` on ``prop_static`` if unset.

    Mutates *kvs* in place only when neither ``fademindist`` nor ``fademaxdist`` was
    explicitly supplied by the caller. Returns True if fade keys were added.
    """
    if classname.strip().lower() != "prop_static" or not str(model or "").strip():
        return False
    lower_keys = {k.lower() for k in kvs}
    if "fademindist" in lower_keys or "fademaxdist" in lower_keys:
        return False

    bmin: tuple[float, float, float] | None = None
    bmax: tuple[float, float, float] | None = None
    if catalog_index is not None and hasattr(catalog_index, "resolve_bounds"):
        bb = catalog_index.resolve_bounds("prop_static", model)
        if bb is not None:
            sc = max(0.05, float(scale))
            bmin = (float(bb[0][0]) * sc, float(bb[0][1]) * sc, float(bb[0][2]) * sc)
            bmax = (float(bb[1][0]) * sc, float(bb[1][1]) * sc, float(bb[1][2]) * sc)

    rec_min, rec_max = compute_prop_fade_from_bounds(
        bmin,
        bmax,
        model_path=model,
        fog_end_hu=fog_end_hu,
        fog_max_density=fog_max_density,
    )
    if rec_max > 0.0:
        kvs["fademindist"] = f"{int(round(rec_min))}"
        kvs["fademaxdist"] = f"{int(round(rec_max))}"
        return True
    return False


def _parse_rgb_and_intensity(light_kv: str) -> tuple[str, str]:
    """Extract ``(rgb_str, full_light_kv)`` from a Source ``_light`` string."""
    parts = [p for p in str(light_kv or "").strip().split() if p]
    if len(parts) >= 4:
        return f"{parts[0]} {parts[1]} {parts[2]}", f"{parts[0]} {parts[1]} {parts[2]} {parts[3]}"
    if len(parts) == 3:
        return f"{parts[0]} {parts[1]} {parts[2]}", f"{parts[0]} {parts[1]} {parts[2]} 140"
    return "255 210 140", "255 210 140 140"


def _rewrite_connections_for_sprites(
    connections: Sequence[tuple[str, str]],
    sprite_targets_lower: frozenset[str],
) -> tuple[tuple[tuple[str, str], ...], int]:
    """Rewrite ``TurnOn``/``TurnOff``/``Toggle`` targeting converted sprites -> ``ShowSprite``/``HideSprite``/``ToggleSprite``."""
    out: list[tuple[str, str]] = []
    rewritten = 0
    for output_name, raw_val in connections:
        sep = "\x1b" if "\x1b" in raw_val else ","
        parts = raw_val.split(sep)
        if len(parts) >= 2:
            tgt = parts[0].strip().lower()
            inp = parts[1].strip().lower()
            if tgt in sprite_targets_lower and inp in _LIGHT_INPUT_TO_SPRITE:
                parts[1] = _LIGHT_INPUT_TO_SPRITE[inp]
                out.append((output_name, sep.join(parts)))
                rewritten += 1
                continue
        out.append((output_name, raw_val))
    return tuple(out), rewritten


def _build_baked_spot_and_sprite(
    *,
    spot_id: str,
    sprite_id: str | None,
    origin: tuple[float, float, float],
    angles: tuple[float, float, float],
    kv: Mapping[str, str],
    add_signal_sprite: bool,
) -> tuple[AddedEntity, AddedEntity | None]:
    rgb, full_light = _parse_rgb_and_intensity(kv.get("_light", "255 210 140 140"))
    try:
        dist = max(128.0, min(768.0, float(kv.get("distance", "256"))))
    except ValueError:
        dist = 256.0
    try:
        sf = int(float(kv.get("spawnflags", "0") or "0"))
    except ValueError:
        sf = 0
    started_dark = bool(sf & 1)
    tname = str(kv.get("targetname") or "").strip()

    # Unnamed baked light_spot: 0 runtime edicts, 0.0 ms DX9 runtime GPU cost, 0 VRAD lightstyles!
    baked_spot = AddedEntity(
        entity_id=spot_id,
        classname="light_spot",
        origin=origin,
        angles=(0.0, float(angles[1]) % 360.0, 0.0),
        keyvalues=(
            ("_cone", "72"),
            ("_exponent", "1"),
            ("_fifty_percent_distance", f"{int(round(dist * 0.65))}"),
            ("_inner_cone", "40"),
            ("_light", full_light),
            ("_lightHDR", "-1 -1 -1 1"),
            ("_lightscaleHDR", "1"),
            ("_zero_percent_distance", f"{int(round(dist * 1.45))}"),
            ("pitch", "-55"),
        ),
        kind="light",
    )

    sprite_ent: AddedEntity | None = None
    if add_signal_sprite and sprite_id is not None and tname:
        sprite_ent = AddedEntity(
            entity_id=sprite_id,
            classname="env_sprite",
            origin=origin,
            angles=(0.0, 0.0, 0.0),
            model=DEFAULT_SIGNAL_SPRITE_MODEL,
            keyvalues=(
                ("GlowProxySize", "16.0"),
                ("HDRColorScale", "1.0"),
                ("model", DEFAULT_SIGNAL_SPRITE_MODEL),
                ("renderamt", "230"),
                ("rendercolor", rgb),
                ("rendermode", "9"),
                ("scale", "1.25"),
                ("spawnflags", "0" if started_dark else "1"),
                ("targetname", tname),
            ),
            kind="entity",
        )
    return baked_spot, sprite_ent


def optimize_props_for_vmf(
    backend: Any,
    doc: VmfOverlayDocument,
    *,
    overwrite_existing_fade: bool = False,
    catalog_index: Any | None = None,
) -> tuple[VmfOverlayDocument, PropOptBatchOutcome]:
    """Apply bounding-box ``fademindist``/``fademaxdist`` and VRAD foliage flags onto *doc*."""
    atm = resolve_vmf_atmosphere(backend)
    bounds_by_model: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {}
    active_objs = list(backend.objects.active_objects())
    if catalog_index is not None and hasattr(catalog_index, "resolve_bounds"):
        for obj in active_objs:
            if obj.classname.lower() == "prop_static" and obj.model:
                norm = normalize_asset_path(obj.model)
                if norm not in bounds_by_model:
                    bb = catalog_index.resolve_bounds("prop_static", obj.model)
                    if bb is not None:
                        bounds_by_model[norm] = bb

    # Reflect any added_entities already staged in candidate *doc*
    added_by_id = {e.entity_id: e for e in doc.added_entities}
    plan = build_prop_optimization_plan(
        active_objs,
        bounds_by_model,
        fog_end_hu=atm.fog_end_hu,
        fog_max_density=atm.fog_max_density,
        overwrite_existing_fade=overwrite_existing_fade,
    )
    applied = 0
    for patch in plan.patches:
        val_dict = dict(patch.values)
        if not val_dict:
            continue
        if patch.hammer_id is not None:
            doc = doc.with_entity_set_kv(patch.hammer_id, val_dict)
            applied += 1
        elif patch.object_id in added_by_id:
            ent = added_by_id[patch.object_id]
            merged = dict(ent.keyvalues)
            merged.update(val_dict)
            updated = replace(ent, keyvalues=tuple(sorted(merged.items())))
            added_by_id[patch.object_id] = updated
            doc = doc.with_added_entity(updated)
            applied += 1

    return doc, PropOptBatchOutcome(
        optimized_count=applied,
        fade_updated_count=plan.fade_updated_count,
        foliage_flagged_count=plan.foliage_flagged_count,
        skipped_count=plan.skipped_count,
    )


def convert_dynamic_lights_for_vmf(
    backend: Any,
    doc: VmfOverlayDocument,
    *,
    add_signal_sprite: bool = True,
) -> tuple[VmfOverlayDocument, DynamicLightOptOutcome]:
    """Convert all ``light_dynamic`` entities in *doc*/*backend* to baked ``light_spot`` + ``env_sprite``."""
    created_spots: list[str] = []
    created_sprites: list[str] = []
    sprite_targets_lower: set[str] = set()
    converted = 0

    # 1) Convert added overlay light_dynamic entities
    for ent in list(doc.added_entities):
        if ent.classname.strip().lower() != "light_dynamic":
            continue
        kv = {k.lower(): v for k, v in ent.keyvalues}
        tname = str(kv.get("targetname") or "").strip()
        doc = doc.without_added_entity(ent.entity_id)
        spot_id = doc.next_added_entity_id()
        # Allocate provisional doc with spot first so sprite_id gets the next unique ID
        baked_spot, _ = _build_baked_spot_and_sprite(
            spot_id=spot_id, sprite_id=None, origin=ent.origin, angles=ent.angles, kv=kv, add_signal_sprite=False,
        )
        doc = doc.with_added_entity(baked_spot)
        created_spots.append(spot_id)
        if add_signal_sprite and tname:
            sprite_id = doc.next_added_entity_id()
            _, sprite_ent = _build_baked_spot_and_sprite(
                spot_id=spot_id, sprite_id=sprite_id, origin=ent.origin, angles=ent.angles, kv=kv, add_signal_sprite=True,
            )
            if sprite_ent is not None:
                doc = doc.with_added_entity(sprite_ent)
                created_sprites.append(sprite_id)
                sprite_targets_lower.add(tname.lower())
        converted += 1

    # 2) Convert any base-VMF light_dynamic entities non-destructively (delete base + add baked/sprite)
    deleted_hids = set(doc.deleted_hammer_ids())
    for obj in sorted(backend.objects.active_objects(), key=lambda o: o.object_id):
        if obj.classname.strip().lower() != "light_dynamic":
            continue
        if obj.hammer_id is None or obj.hammer_id in deleted_hids:
            continue
        kv = _kv_ci(obj)
        tname = str(kv.get("targetname") or "").strip()
        doc = doc.with_entity_delete(obj.hammer_id)
        deleted_hids.add(obj.hammer_id)
        spot_id = doc.next_added_entity_id()
        baked_spot, _ = _build_baked_spot_and_sprite(
            spot_id=spot_id, sprite_id=None, origin=obj.origin, angles=obj.angles, kv=kv, add_signal_sprite=False,
        )
        doc = doc.with_added_entity(baked_spot)
        created_spots.append(spot_id)
        if add_signal_sprite and tname:
            sprite_id = doc.next_added_entity_id()
            _, sprite_ent = _build_baked_spot_and_sprite(
                spot_id=spot_id, sprite_id=sprite_id, origin=obj.origin, angles=obj.angles, kv=kv, add_signal_sprite=True,
            )
            if sprite_ent is not None:
                doc = doc.with_added_entity(sprite_ent)
                created_sprites.append(sprite_id)
                sprite_targets_lower.add(tname.lower())
        converted += 1

    # 3) Rewrite TurnOn/TurnOff/Toggle I/O connections on added entities targeting converted sprites
    rewritten_total = 0
    if sprite_targets_lower:
        frozen_tgts = frozenset(sprite_targets_lower)
        for ent in list(doc.added_entities):
            if not ent.connections:
                continue
            new_conns, n_rw = _rewrite_connections_for_sprites(ent.connections, frozen_tgts)
            if n_rw > 0:
                doc = doc.with_added_entity(replace(ent, connections=new_conns))
                rewritten_total += n_rw

    return doc, DynamicLightOptOutcome(
        converted_count=converted,
        created_baked_light_ids=tuple(created_spots),
        created_sprite_ids=tuple(created_sprites),
        rewritten_io_count=rewritten_total,
    )


def convert_dynamic_lights_for_procedural(
    state: ProjectState,
    *,
    add_signal_sprite: bool = True,
) -> tuple[ProjectState, DynamicLightOptOutcome]:
    """Convert all ``light_dynamic`` entities in a procedural ``ProjectState``."""
    used_ids = {e.entity_id for e in state.added_entities}

    def _alloc(prefix: str) -> str:
        n = 1
        while f"{prefix}_{n:04d}" in used_ids:
            n += 1
        eid = f"{prefix}_{n:04d}"
        used_ids.add(eid)
        return eid

    next_ents: list[AddedEntity] = []
    created_spots: list[str] = []
    created_sprites: list[str] = []
    sprite_targets_lower: set[str] = set()
    converted = 0

    for ent in state.added_entities:
        if ent.classname.strip().lower() != "light_dynamic":
            next_ents.append(ent)
            continue
        kv = {k.lower(): v for k, v in ent.keyvalues}
        tname = str(kv.get("targetname") or "").strip()
        spot_id = _alloc("baked_spot")
        sprite_id = _alloc("signal_sprite") if (add_signal_sprite and tname) else None
        baked_spot, sprite_ent = _build_baked_spot_and_sprite(
            spot_id=spot_id, sprite_id=sprite_id, origin=ent.origin, angles=ent.angles, kv=kv, add_signal_sprite=add_signal_sprite,
        )
        next_ents.append(baked_spot)
        created_spots.append(spot_id)
        if sprite_ent is not None:
            next_ents.append(sprite_ent)
            created_sprites.append(sprite_ent.entity_id)
            sprite_targets_lower.add(tname.lower())
        converted += 1

    rewritten_total = 0
    if sprite_targets_lower:
        frozen_tgts = frozenset(sprite_targets_lower)
        rewritten_ents: list[AddedEntity] = []
        for ent in next_ents:
            if ent.connections:
                new_conns, n_rw = _rewrite_connections_for_sprites(ent.connections, frozen_tgts)
                if n_rw > 0:
                    rewritten_ents.append(replace(ent, connections=new_conns))
                    rewritten_total += n_rw
                    continue
            rewritten_ents.append(ent)
        next_ents = rewritten_ents

    nxt_state = replace(state, added_entities=tuple(next_ents))
    return nxt_state, DynamicLightOptOutcome(
        converted_count=converted,
        created_baked_light_ids=tuple(created_spots),
        created_sprite_ids=tuple(created_sprites),
        rewritten_io_count=rewritten_total,
    )


__all__ = [
    "DEFAULT_SIGNAL_SPRITE_MODEL",
    "DynamicLightOptOutcome",
    "PropOptBatchOutcome",
    "auto_populate_prop_static_fade",
    "convert_dynamic_lights_for_procedural",
    "convert_dynamic_lights_for_vmf",
    "optimize_props_for_vmf",
]
