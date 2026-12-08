"""JSON serialization helpers for V2 non-destructive overlay layers.

Covers skybox, textures & paint strokes, prop zones, foliage erase strokes,
and architectural structures so ``core/serialization.py`` stays compact and modular.
Pure Python; zero Qt or Source I/O imports.
"""

from __future__ import annotations

from typing import Any

from .errors import SerializationError
from .layout import Faction, Point2D
from .map_zones import DEFAULT_HURT_DAMAGE, MapZone, MapZoneKind
from .prop_zones import DEFAULT_PROP_ZONE_DENSITY, FoliageEraseStroke, PropMixEntry, PropZone, PropZoneKind
from .skybox_settings import SkyboxSettings
from .structures import StructurePrefab, parse_structure_kind
from .texture_paint import (
    DEFAULT_TEXTURE_PAINT_HARDNESS,
    TexturePaintStroke,
    parse_texture_paint_mode,
)
from .texture_settings import (
    TextureSettings,
    _atmosphere_from_dict,
    _atmosphere_to_dict,
    _look_from_dict,
    _look_to_dict,
    _slots_from_dict,
    _slots_to_dict,
)


def _required(mapping: dict[str, Any], key: str, path: str) -> Any:
    if key not in mapping:
        raise SerializationError("missing_field", f"required field {key!r} is missing", path)
    return mapping[key]


def _mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SerializationError("invalid_type", "expected an object", path)
    return value


def _list(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise SerializationError("invalid_type", "expected an array", path)
    return value


def _enum(value: Any, enum_type: type[Any], path: str) -> Any:
    if not isinstance(value, str):
        raise SerializationError("invalid_type", "expected an enum string", path)
    try:
        return enum_type(value)
    except ValueError as error:
        raise SerializationError("invalid_enum", f"unsupported value {value!r}", path) from error


_SKYBOX_FIELDS: tuple[str, ...] = (
    "panorama_path",
    "panorama_sha256",
    "skyname",
    "face_size_px",
    "vtf_format",
    "sun_pitch_degrees",
    "sun_yaw_degrees",
    "sun_light",
    "ambient_light",
    "env_sun_color",
    "fog_color",
    "exposure_ev",
    "rotation_degrees",
    "sun_brightness",
    "ambient_brightness",
    "match_atmosphere",
    "env_sun_enabled",
)
_SKYBOX_REQUIRED: tuple[str, ...] = _SKYBOX_FIELDS[:11]


def _skybox_to_dict(skybox: SkyboxSettings | None) -> dict[str, Any] | None:
    if skybox is None:
        return None
    return {name: getattr(skybox, name) for name in _SKYBOX_FIELDS}


def _parse_skybox(value: Any, path: str) -> SkyboxSettings | None:
    if value is None:
        return None
    raw = _mapping(value, path)
    unknown = sorted(set(raw) - set(_SKYBOX_FIELDS))
    if unknown:
        raise SerializationError("unknown_field", f"unknown skybox field {unknown[0]!r}", f"{path}.{unknown[0]}")
    values = {name: _required(raw, name, path) for name in _SKYBOX_REQUIRED}
    values.update({name: raw[name] for name in _SKYBOX_FIELDS[len(_SKYBOX_REQUIRED):] if name in raw})
    return SkyboxSettings(**values)


def _texture_paint_stroke_to_dict(stroke: TexturePaintStroke) -> dict[str, Any]:
    data: dict[str, Any] = {
        "mode": stroke.mode.value,
        "points": [{"x": pt.x, "y": pt.y} for pt in stroke.points],
        "radius_hu": stroke.radius_hu,
        "strength": stroke.strength,
    }
    if abs(float(stroke.hardness) - DEFAULT_TEXTURE_PAINT_HARDNESS) > 1e-9:
        data["hardness"] = stroke.hardness
    return data


def _parse_texture_paint_stroke(value: Any, path: str) -> TexturePaintStroke:
    raw = _mapping(value, path)
    raw_mode = _required(raw, "mode", path)
    mode = parse_texture_paint_mode(raw_mode)
    if mode is None:
        raise SerializationError("invalid_enum", f"unsupported paint mode {raw_mode!r}", f"{path}.mode")
    pts_raw = _list(_required(raw, "points", path), f"{path}.points")
    points = tuple(
        Point2D(
            x=_required(_mapping(pt, f"{path}.points[{idx}]"), "x", f"{path}.points[{idx}]"),
            y=_required(_mapping(pt, f"{path}.points[{idx}]"), "y", f"{path}.points[{idx}]"),
        )
        for idx, pt in enumerate(pts_raw)
    )
    return TexturePaintStroke(
        mode=mode,
        points=points,
        radius_hu=_required(raw, "radius_hu", path),
        strength=raw.get("strength", 0.85),
        hardness=raw.get("hardness", DEFAULT_TEXTURE_PAINT_HARDNESS),
    )


def _textures_to_dict(textures: TextureSettings | None) -> dict[str, Any] | None:
    if textures is None or textures.is_empty():
        return None
    data: dict[str, Any] = {
        "slots": _slots_to_dict(textures.slots),
        "look": _look_to_dict(textures.look),
        "atmosphere": _atmosphere_to_dict(textures.atmosphere),
        "preset_key": textures.preset_key,
    }
    if textures.paint_strokes:
        data["paint_strokes"] = [_texture_paint_stroke_to_dict(stroke) for stroke in textures.paint_strokes]
    return data


def _parse_textures(value: Any, path: str) -> TextureSettings | None:
    if value is None:
        return None
    raw = _mapping(value, path)
    slots_raw = _mapping(raw.get("slots", {}), f"{path}.slots")
    slots = _slots_from_dict(slots_raw, f"{path}.slots")
    look = _look_from_dict(raw.get("look"), f"{path}.look")
    atmosphere = _atmosphere_from_dict(raw.get("atmosphere"), f"{path}.atmosphere")
    preset_key = raw.get("preset_key")
    if preset_key is not None and not isinstance(preset_key, str):
        raise SerializationError("invalid_type", "preset_key must be a string or null", f"{path}.preset_key")
    raw_strokes = raw.get("paint_strokes")
    paint_strokes: tuple[TexturePaintStroke, ...] = ()
    if raw_strokes is not None:
        strokes_list = _list(raw_strokes, f"{path}.paint_strokes")
        paint_strokes = tuple(
            _parse_texture_paint_stroke(item, f"{path}.paint_strokes[{idx}]")
            for idx, item in enumerate(strokes_list)
        )
    # Legacy tile_overrides key (if present in older files) is ignored cleanly.
    parsed = TextureSettings(
        slots=slots,
        look=look,
        atmosphere=atmosphere,
        preset_key=preset_key,
        paint_strokes=paint_strokes,
    )
    return None if parsed.is_empty() else parsed


def _prop_zone_to_dict(zone: PropZone) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": zone.zone_id,
        "kind": zone.kind.value,
        "points": [{"x": pt.x, "y": pt.y} for pt in zone.points],
    }
    if abs(float(zone.density) - DEFAULT_PROP_ZONE_DENSITY) > 1e-9:
        data["density"] = zone.density
    if int(zone.seed_offset) != 0:
        data["seed_offset"] = int(zone.seed_offset)
    if zone.mix:
        data["mix"] = [
            {
                "kind_id": item.kind_id,
                **({"model_path": item.model_path} if item.model_path is not None else {}),
                "weight": float(item.weight),
            }
            for item in zone.mix
        ]
    return data


def _parse_prop_zone(value: Any, path: str) -> PropZone:
    raw = _mapping(value, path)
    pts_raw = _list(_required(raw, "points", path), f"{path}.points")
    points = tuple(
        Point2D(
            x=_required(_mapping(pt, f"{path}.points[{idx}]"), "x", f"{path}.points[{idx}]"),
            y=_required(_mapping(pt, f"{path}.points[{idx}]"), "y", f"{path}.points[{idx}]"),
        )
        for idx, pt in enumerate(pts_raw)
    )
    mix_items: list[PropMixEntry] = []
    if "mix" in raw and raw["mix"] is not None:
        for idx, entry_raw in enumerate(_list(raw["mix"], f"{path}.mix")):
            m = _mapping(entry_raw, f"{path}.mix[{idx}]")
            mix_items.append(
                PropMixEntry(
                    kind_id=_required(m, "kind_id", f"{path}.mix[{idx}]"),
                    model_path=m.get("model_path"),
                    weight=m.get("weight", 1.0),
                )
            )
    return PropZone(
        zone_id=_required(raw, "id", path),
        kind=_enum(_required(raw, "kind", path), PropZoneKind, f"{path}.kind"),
        points=points,
        density=raw.get("density", DEFAULT_PROP_ZONE_DENSITY),
        seed_offset=raw.get("seed_offset", 0),
        mix=tuple(mix_items),
    )


def _foliage_erase_stroke_to_dict(stroke: FoliageEraseStroke) -> dict[str, Any]:
    data: dict[str, Any] = {
        "points": [{"x": pt.x, "y": pt.y} for pt in stroke.points],
        "radius_hu": stroke.radius_hu,
    }
    if stroke.kinds:
        data["kinds"] = list(stroke.kinds)
    return data


def _parse_foliage_erase_stroke(value: Any, path: str) -> FoliageEraseStroke:
    raw = _mapping(value, path)
    pts_raw = _list(_required(raw, "points", path), f"{path}.points")
    points = tuple(
        Point2D(
            x=_required(_mapping(pt, f"{path}.points[{idx}]"), "x", f"{path}.points[{idx}]"),
            y=_required(_mapping(pt, f"{path}.points[{idx}]"), "y", f"{path}.points[{idx}]"),
        )
        for idx, pt in enumerate(pts_raw)
    )
    kinds_raw = _list(raw.get("kinds", []), f"{path}.kinds")
    if not all(isinstance(k, str) for k in kinds_raw):
        raise SerializationError("invalid_type", "kinds must contain strings", f"{path}.kinds")
    return FoliageEraseStroke(
        points=points,
        radius_hu=_required(raw, "radius_hu", path),
        kinds=tuple(kinds_raw),
    )


def _map_zone_to_dict(zone: MapZone) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": zone.zone_id,
        "kind": zone.kind.value,
        "points": [{"x": pt.x, "y": pt.y} for pt in zone.points],
    }
    if zone.team != "ALL":
        data["team"] = zone.team
    if zone.z_min_hu is not None:
        data["z_min_hu"] = zone.z_min_hu
    if zone.z_max_hu is not None:
        data["z_max_hu"] = zone.z_max_hu
    if zone.damage != DEFAULT_HURT_DAMAGE:
        data["damage"] = int(zone.damage)
    if zone.nav_tags:
        data["nav_tags"] = zone.nav_tags
    if zone.label:
        data["label"] = zone.label
    return data


def _parse_map_zone(value: Any, path: str) -> MapZone:
    raw = _mapping(value, path)
    pts_raw = _list(_required(raw, "points", path), f"{path}.points")
    points = tuple(
        Point2D(
            x=_required(_mapping(pt, f"{path}.points[{idx}]"), "x", f"{path}.points[{idx}]"),
            y=_required(_mapping(pt, f"{path}.points[{idx}]"), "y", f"{path}.points[{idx}]"),
        )
        for idx, pt in enumerate(pts_raw)
    )
    return MapZone(
        zone_id=_required(raw, "id", path),
        kind=_enum(_required(raw, "kind", path), MapZoneKind, f"{path}.kind"),
        points=points,
        team=str(raw.get("team", "ALL")),
        z_min_hu=raw.get("z_min_hu"),
        z_max_hu=raw.get("z_max_hu"),
        damage=int(raw.get("damage", DEFAULT_HURT_DAMAGE)),
        nav_tags=str(raw.get("nav_tags", "")),
        label=str(raw.get("label", "")),
    )


def _structure_to_dict(structure: StructurePrefab) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": structure.structure_id,
        "kind": structure.kind.value,
        "x": structure.x,
        "y": structure.y,
        "yaw_degrees": structure.yaw_degrees,
        "length_hu": structure.length_hu,
        "width_hu": structure.width_hu,
        "height_hu": structure.height_hu,
    }
    if abs(float(structure.z_offset_hu)) > 1e-9:
        data["z_offset_hu"] = structure.z_offset_hu
    if structure.faction is not None:
        data["faction"] = structure.faction.value
    return data


def _parse_structure(value: Any, path: str) -> StructurePrefab:
    raw = _mapping(value, path)
    raw_kind = _required(raw, "kind", path)
    kind = parse_structure_kind(raw_kind)
    if kind is None:
        raise SerializationError("invalid_enum", f"unsupported structure kind {raw_kind!r}", f"{path}.kind")
    raw_faction = raw.get("faction")
    faction = _enum(raw_faction, Faction, f"{path}.faction") if raw_faction is not None else None
    return StructurePrefab(
        structure_id=_required(raw, "id", path),
        kind=kind,
        x=_required(raw, "x", path),
        y=_required(raw, "y", path),
        yaw_degrees=raw.get("yaw_degrees", 0.0),
        length_hu=raw.get("length_hu", 0.0),
        width_hu=raw.get("width_hu", 0.0),
        height_hu=raw.get("height_hu", 0.0),
        z_offset_hu=raw.get("z_offset_hu", 0.0),
        faction=faction,
    )
