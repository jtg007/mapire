"""Explicit, GUI-independent procedural texture slots, look controls, and biome presets.

Stored optionally on ``ProjectState.textures`` outside ``generation_inputs`` so
changing materials, procedural look sliders, or biome presets never invalidates
a committed heightfield while remaining fully serializable, validatable, and
undo/redo-capable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from .app_paths import user_config_dir
from .atomic_io import atomic_replace, safe_unlink
from .errors import CoreError, SerializationError
from .source_paths import normalize_material_name
from .texture_paint import TexturePaintMode, TexturePaintStroke

SEAMLESS_REPEAT_HU_RANGE: tuple[float, float] = (64.0, 4096.0)
DEFAULT_SEAMLESS_REPEAT_HU: float = 512.0
SLOPE_THRESHOLD_RANGE_DEG: tuple[float, float] = (5.0, 55.0)
DEFAULT_SLOPE_THRESHOLD_DEG: float = 20.0
SLOPE_BLEND_BAND_DEG: float = 20.0
ALTITUDE_BLEND_RANGE: tuple[float, float] = (0.0, 1.0)
CONCAVITY_SNOW_RANGE: tuple[float, float] = (0.0, 1.0)
WIND_LEE_SNOW_RANGE: tuple[float, float] = (0.0, 1.0)
GROUND_NOISE_RANGE: tuple[float, float] = (0.0, 1.0)
ROUTE_BASE_WEAR_RANGE: tuple[float, float] = (0.0, 2.0)
TRACK_OVERLAY_MODES: tuple[str, ...] = ("all", "main", "none")
TRACK_WIDTH_SCALE_RANGE: tuple[float, float] = (0.0, 1.5)

_SKYNAME_RE = re.compile(r"^[a-zA-Z0-9_/]+$")


def is_valid_material_name(name: object) -> bool:
    """True when ``name`` is a non-empty, VMF-safe Source material path."""

    if not isinstance(name, str):
        return False
    if any(ch in name for ch in ('"', "\r", "\n", "\t", "\0")):
        return False
    normalized = normalize_material_name(name)
    if not normalized:
        return False
    parts = normalized.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return False
    return True


def _colour_ok(value: object, channels: tuple[int, ...]) -> bool:
    if not isinstance(value, str):
        return False
    parts = value.split()
    if len(parts) not in channels:
        return False
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return False
    return all(0 <= n <= 255 for n in nums[:3]) and all(n >= 0 for n in nums)


@dataclass(frozen=True)
class TextureBlendLook:
    """Non-destructive procedural surface-blend rules (defaults = unchanged legacy look).

    - ``slope_threshold_degrees``: slope angle where floor starts blending into cliff rock/snow.
    - ``altitude_blend_strength``: how strongly upper ridges/peaks blend to secondary rock/snow.
    - ``ground_noise_strength``: optional organic ground variation override (``None`` = terrain setting).
    - ``route_base_wear``: intensity multiplier for worn base aprons & dirt route beds (``1.0`` = default).
    - ``concavity_snow_strength``: curvature/couloir snow accumulation (``0.0`` = off/legacy; ``>0`` keeps
      convex arêtes & ``>38°`` walls dark bare granite while collecting snow sharply inside carved couloirs & saddles).
    - ``wind_lee_snow_strength``: directional wind-lee snow drift strength (``0.0`` = off/legacy).
    """

    slope_threshold_degrees: float = DEFAULT_SLOPE_THRESHOLD_DEG
    altitude_blend_strength: float = 0.0
    ground_noise_strength: float | None = None
    route_base_wear: float = 1.0
    track_overlay_mode: str = "all"
    track_width_scale: float = 1.0
    concavity_snow_strength: float = 0.0
    wind_lee_snow_strength: float = 0.0

    def is_default(self) -> bool:
        return (
            abs(float(self.slope_threshold_degrees) - DEFAULT_SLOPE_THRESHOLD_DEG) < 1e-6
            and abs(float(self.altitude_blend_strength)) < 1e-6
            and self.ground_noise_strength is None
            and abs(float(self.route_base_wear) - 1.0) < 1e-6
            and self.track_overlay_mode == "all"
            and abs(float(self.track_width_scale) - 1.0) < 1e-6
            and abs(float(self.concavity_snow_strength)) < 1e-6
            and abs(float(self.wind_lee_snow_strength)) < 1e-6
        )


# Domain alias for procedural terrain auto-splatting rules.
AutoBlendRules = TextureBlendLook


@dataclass(frozen=True)
class BiomeAtmosphere:
    """Verified stock-VPK 2D skybox + sun/ambient/fog profile paired with a biome preset."""

    skyname: str
    sun_pitch_degrees: float = -28.0
    sun_yaw_degrees: float = 138.0
    sun_light: str = "255 224 176 460"
    ambient_light: str = "150 182 222 215"
    env_sun_enabled: bool = True
    env_sun_color: str = "255 240 186"
    fog_enabled: bool = True
    fog_color: str = "162 178 196"
    fog_start_hu: float = 3500.0
    fog_end_hu: float = 16000.0

    def issues(self) -> tuple[tuple[str, str, str], ...]:
        found: list[tuple[str, str, str]] = []
        if not isinstance(self.skyname, str) or not _SKYNAME_RE.match(self.skyname):
            found.append(("invalid_value", "skyname", "skyname must be a non-empty VMF-safe path"))
        for name in ("sun_pitch_degrees", "sun_yaw_degrees", "fog_start_hu", "fog_end_hu"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                found.append(("invalid_value", name, "must be a finite number"))
        if isinstance(self.sun_pitch_degrees, (int, float)) and not (-90.0 <= float(self.sun_pitch_degrees) <= 90.0):
            found.append(("invalid_value", "sun_pitch_degrees", "pitch must lie in [-90, 90]"))
        if not isinstance(self.env_sun_enabled, bool):
            found.append(("invalid_type", "env_sun_enabled", "must be a bool"))
        if not isinstance(self.fog_enabled, bool):
            found.append(("invalid_type", "fog_enabled", "must be a bool"))
        if self.fog_enabled and isinstance(self.fog_start_hu, (int, float)) and isinstance(self.fog_end_hu, (int, float)):
            if not (0.0 <= float(self.fog_start_hu) < float(self.fog_end_hu)):
                found.append(("invalid_value", "fog_range", "fog needs 0 <= fog_start_hu < fog_end_hu"))
        for name in ("sun_light", "ambient_light"):
            if not _colour_ok(getattr(self, name), (4,)):
                found.append(("invalid_value", name, "expected 'R G B brightness'"))
        for name in ("env_sun_color", "fog_color"):
            if not _colour_ok(getattr(self, name), (3,)):
                found.append(("invalid_value", name, "expected 'R G B'"))
        return tuple(found)


@dataclass(frozen=True)
class TextureSlots:
    """Optional material slot overrides; ``None`` inherits the active export profile default."""

    main_material: str | None = None
    path_material: str | None = None
    skybox_3d_material: str | None = None
    track_overlay_material: str | None = None
    border_material: str | None = None
    decal_materials: tuple[str, ...] | None = None
    auto_seamless: bool = True
    seamless_repeat_hu: float | None = None

    def __post_init__(self) -> None:
        for attr in (
            "main_material",
            "path_material",
            "skybox_3d_material",
            "track_overlay_material",
            "border_material",
        ):
            value = getattr(self, attr)
            if isinstance(value, str):
                cleaned = normalize_material_name(value)
                object.__setattr__(self, attr, cleaned or None)
        if isinstance(self.decal_materials, (list, tuple)):
            object.__setattr__(
                self,
                "decal_materials",
                tuple(normalize_material_name(item) if isinstance(item, str) else item for item in self.decal_materials),
            )

    def is_default(self) -> bool:
        return (
            self.main_material is None
            and self.path_material is None
            and self.skybox_3d_material is None
            and self.track_overlay_material is None
            and self.border_material is None
            and self.decal_materials is None
            and self.auto_seamless is True
            and self.seamless_repeat_hu is None
        )


@dataclass(frozen=True)
class TextureSettings:
    """Complete non-destructive procedural texture, look, paint, and optional biome atmosphere configuration."""

    slots: TextureSlots = field(default_factory=TextureSlots)
    look: TextureBlendLook = field(default_factory=TextureBlendLook)
    atmosphere: BiomeAtmosphere | None = None
    preset_key: str | None = None
    paint_strokes: tuple[TexturePaintStroke, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if isinstance(self.preset_key, str):
            stripped = self.preset_key.strip()
            object.__setattr__(self, "preset_key", stripped or None)
        if isinstance(self.paint_strokes, (list, tuple)):
            object.__setattr__(self, "paint_strokes", tuple(self.paint_strokes))

    def is_empty(self) -> bool:
        return (
            self.slots.is_default()
            and self.look.is_default()
            and self.atmosphere is None
            and self.preset_key is None
            and not self.paint_strokes
        )

    def has_surface_overrides(self) -> bool:
        """True when slots, look, atmosphere, or preset_key override biome defaults (ignoring paint_strokes)."""

        return not (
            self.slots.is_default()
            and self.look.is_default()
            and self.atmosphere is None
            and self.preset_key is None
        )


@dataclass(frozen=True)
class TexturePreset:
    """Named biome/material preset setting all relevant terrain slots, look sliders, and sky/light."""

    key: str
    title: str
    description: str
    slots: TextureSlots
    look: TextureBlendLook = field(default_factory=TextureBlendLook)
    atmosphere: BiomeAtmosphere | None = None
    builtin: bool = False


# All material paths AND 2D skybox names below are 100% verified present & complete in the local
# Empires VPKs (or generated deterministically by source.terrain_materials from official VPK VTFs).
BUILTIN_TEXTURE_PRESETS: tuple[TexturePreset, ...] = (
    TexturePreset(
        key="canyon_grass",
        title="Canyon Grass",
        description="Default temperate canyon: lush grass floor, layered cliff rock, worn dirt base aprons & bright clear sky.",
        slots=TextureSlots(
            main_material="terrain_generator/blend_rocklayered01grass_01_seamless",
            path_material="terrain_generator/blend_dirt01grass_01_seamless",
            skybox_3d_material=None,  # Auto shader-matched 3D-skybox twin derived from main_material
            track_overlay_material="terrain_generator/country_dirt_track",
            border_material="common/terrain/terrain_rock_02",
            auto_seamless=True,
        ),
        look=TextureBlendLook(
            slope_threshold_degrees=20.0,
            altitude_blend_strength=0.0,
            ground_noise_strength=None,
            route_base_wear=0.60,
            track_overlay_mode="all",
            track_width_scale=0.82,
        ),
        atmosphere=BiomeAtmosphere(
            skyname="sky20",
            sun_pitch_degrees=-38.0,
            sun_yaw_degrees=138.0,
            sun_light="255 222 170 450",
            ambient_light="142 174 210 220",
            env_sun_enabled=True,
            env_sun_color="244 214 166",
            fog_enabled=True,
            fog_color="126 154 184",
            fog_start_hu=1200.0,
            fog_end_hu=22000.0,
        ),
        builtin=True,
    ),
    TexturePreset(
        key="arid_sand_rock",
        title="Arid Sand / Rock",
        description="Dry desert dunes and steep sandstone cliffs with packed-earth roads & warm desert daylight.",
        slots=TextureSlots(
            main_material="common/terrain/blend_sand02a_rock01a",
            path_material="silk/silk_sand03a_ground06b",
            skybox_3d_material=None,  # Auto detail-free 3D-skybox wrapper derived from main_material
            track_overlay_material="maps/emp_mvalley/road_overlay",
            border_material="common/terrain/terrain_rock_02",
            auto_seamless=True,
        ),
        look=TextureBlendLook(
            slope_threshold_degrees=18.0,
            altitude_blend_strength=0.25,
            ground_noise_strength=0.22,
            route_base_wear=0.50,
            track_overlay_mode="main",
            track_width_scale=0.58,
        ),
        atmosphere=BiomeAtmosphere(
            skyname="empsky_day1",
            sun_pitch_degrees=-38.0,
            sun_yaw_degrees=125.0,
            sun_light="255 232 184 540",
            ambient_light="188 182 164 210",
            env_sun_enabled=True,
            env_sun_color="255 242 198",
            fog_enabled=True,
            fog_color="214 198 168",
            fog_start_hu=4200.0,
            fog_end_hu=18500.0,
        ),
        builtin=True,
    ),
    TexturePreset(
        key="alpine_snow",
        title="Alpine Snow",
        description="High-altitude snowfields, dark alpine rock faces, packed frozen roads & crisp overcast winter sky.",
        slots=TextureSlots(
            main_material="terrain_generator/blend_alpine_snow_rock_seamless",
            path_material="terrain_generator/blend_alpine_snow_road_seamless",
            skybox_3d_material=None,  # Auto detail-free 3D-skybox wrapper derived from main_material
            track_overlay_material="maps/emp_mvalley/road_overlay",
            border_material="common/terrain/terrain_rock_02",
            auto_seamless=True,
        ),
        look=TextureBlendLook(
            slope_threshold_degrees=21.0,
            altitude_blend_strength=0.14,
            ground_noise_strength=0.12,
            route_base_wear=0.35,
            track_overlay_mode="main",
            track_width_scale=0.55,
        ),
        atmosphere=BiomeAtmosphere(
            skyname="empsky_overcast1",
            sun_pitch_degrees=-36.0,
            sun_yaw_degrees=145.0,
            sun_light="232 242 255 320",
            ambient_light="144 174 208 260",
            env_sun_enabled=True,
            env_sun_color="228 238 252",
            fog_enabled=True,
            fog_color="154 172 190",
            fog_start_hu=1000.0,
            fog_end_hu=18500.0,
        ),
        builtin=True,
    ),
    TexturePreset(
        key="coastal_sand_grass",
        title="Coastal Sand / Grass",
        description="Golden shoreline beaches seamlessly meeting lush coastal grass & grey sea-cliff rock under maritime sky.",
        slots=TextureSlots(
            main_material="terrain_generator/blend_coast_rock_grass_seamless",
            path_material="terrain_generator/blend_coast_sand_grass_seamless",
            skybox_3d_material=None,  # Auto detail-free 3D-skybox wrapper derived from main_material
            track_overlay_material="maps/emp_mvalley/road_overlay",
            border_material="common/terrain/terrain_rock_02",
            auto_seamless=True,
        ),
        look=TextureBlendLook(
            slope_threshold_degrees=23.0,
            altitude_blend_strength=0.0,
            ground_noise_strength=0.0,
            route_base_wear=0.45,
            track_overlay_mode="main",
            track_width_scale=0.58,
        ),
        atmosphere=BiomeAtmosphere(
            skyname="empsky_day2",
            sun_pitch_degrees=-40.0,
            sun_yaw_degrees=118.0,
            sun_light="255 230 186 420",
            ambient_light="136 172 206 215",
            env_sun_enabled=True,
            env_sun_color="248 230 188",
            fog_enabled=True,
            fog_color="138 172 198",
            fog_start_hu=1400.0,
            fog_end_hu=22000.0,
        ),
        builtin=True,
    ),
    TexturePreset(
        key="tropical_archipelago",
        title="Tropical Archipelago",
        description="Golden island beaches, lush emerald tropical interiors, dark coastal basalt & bright maritime sky.",
        slots=TextureSlots(
            main_material="terrain_generator/blend_coast_rock_grass_seamless",
            path_material="terrain_generator/blend_coast_sand_grass_seamless",
            skybox_3d_material=None,
            track_overlay_material="maps/emp_mvalley/road_overlay",
            border_material="common/terrain/terrain_rock_02",
            auto_seamless=True,
        ),
        look=TextureBlendLook(
            slope_threshold_degrees=24.0,
            altitude_blend_strength=0.0,
            ground_noise_strength=0.0,
            route_base_wear=0.40,
            track_overlay_mode="main",
            track_width_scale=0.55,
        ),
        atmosphere=BiomeAtmosphere(
            skyname="empsky_day2",
            sun_pitch_degrees=-44.0,
            sun_yaw_degrees=122.0,
            sun_light="255 236 198 450",
            ambient_light="136 186 220 225",
            env_sun_enabled=True,
            env_sun_color="252 240 206",
            fog_enabled=True,
            fog_color="142 186 210",
            fog_start_hu=1800.0,
            fog_end_hu=24000.0,
        ),
        builtin=True,
    ),
    TexturePreset(
        key="colorado_cliff",
        title="Colorado Cliff",
        description="Reddish-brown Colorado cliff stone and dusty earth floors with golden-hour sunset lighting.",
        slots=TextureSlots(
            main_material="terrain_generator/blend_mesa_cliff_dirt_seamless",
            path_material="terrain_generator/blend_mesa_dirt_road_seamless",
            skybox_3d_material=None,  # Auto detail-free 3D-skybox wrapper derived from main_material
            track_overlay_material="maps/emp_mvalley/road_overlay",
            border_material="common/terrain/terrain_rock_02",
            auto_seamless=True,
        ),
        look=TextureBlendLook(
            slope_threshold_degrees=17.0,
            altitude_blend_strength=0.30,
            ground_noise_strength=0.25,
            route_base_wear=0.42,
            track_overlay_mode="main",
            track_width_scale=0.58,
        ),
        atmosphere=BiomeAtmosphere(
            skyname="empsky_sunset1",
            sun_pitch_degrees=-24.0,
            sun_yaw_degrees=155.0,
            sun_light="255 184 122 365",
            ambient_light="138 130 166 225",
            env_sun_enabled=True,
            env_sun_color="255 196 132",
            fog_enabled=True,
            fog_color="176 138 122",
            fog_start_hu=1400.0,
            fog_end_hu=20500.0,
        ),
        builtin=True,
    ),
)

_BUILTIN_PRESET_KEYS = frozenset(preset.key for preset in BUILTIN_TEXTURE_PRESETS)
_BUILTIN_PRESETS_BY_KEY: dict[str, TexturePreset] = {preset.key: preset for preset in BUILTIN_TEXTURE_PRESETS}


def _mountain_fortress_alpine_preset() -> TexturePreset:
    """Mountain Fortress alpine preset: dark granite/snow/road slots + curvature/couloir & wind-lee snow physics."""

    base = _BUILTIN_PRESETS_BY_KEY["alpine_snow"]
    return TexturePreset(
        key=base.key,
        title=base.title,
        description=(
            "High-altitude alpine summit fortress: bare dark granite ridges & steep walls (>38°), "
            "crisp couloir/concave snow accumulation, and frozen fortress roads."
        ),
        slots=base.slots,
        look=TextureBlendLook(
            slope_threshold_degrees=24.0,
            altitude_blend_strength=0.0,
            ground_noise_strength=0.0,
            route_base_wear=0.28,
            track_overlay_mode="main",
            track_width_scale=0.55,
            concavity_snow_strength=0.88,
            wind_lee_snow_strength=0.35,
        ),
        atmosphere=base.atmosphere,
        builtin=True,
    )


def archetype_default_texture_preset(style: Any) -> TexturePreset | None:
    """Return the canonical built-in biome material/splatting preset for a landscape archetype."""

    from .terrain.archetypes import landscape_profile
    from .terrain_settings import TerrainStyle

    if style is TerrainStyle.MOUNTAIN_FORTRESS:
        return _mountain_fortress_alpine_preset()
    lprofile = landscape_profile(style)
    if not lprofile.default_texture_preset:
        return None
    return _BUILTIN_PRESETS_BY_KEY.get(lprofile.default_texture_preset)


def implicit_biome_preset(style: Any, textures: TextureSettings | None) -> TexturePreset | None:
    """Return the active implicit biome preset when ``textures`` has no explicit surface overrides.

    Non-Canyon V2 landscape styles (Coast, Islands, Highlands, Mesa, Mountain Fortress) inherit their
    archetype default preset whenever ``textures`` is ``None`` or carries only ``paint_strokes``.
    """

    if textures is not None and textures.has_surface_overrides():
        return None
    from .terrain_settings import TerrainStyle

    if style not in (TerrainStyle.COAST, TerrainStyle.ISLANDS, TerrainStyle.HIGHLANDS, TerrainStyle.MESA, TerrainStyle.MOUNTAIN_FORTRESS):
        return None
    return archetype_default_texture_preset(style)


def default_custom_presets_path() -> Path:
    """Default per-user JSON store for custom texture presets."""

    return user_config_dir("terrain_generator") / "texture_presets.json"


def _slugify_preset_key(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", title.strip().lower()).strip("_")
    return f"custom_{slug}" if slug else "custom_preset"


def _slots_to_dict(slots: TextureSlots) -> dict[str, Any]:
    return {
        "main_material": slots.main_material,
        "path_material": slots.path_material,
        "skybox_3d_material": slots.skybox_3d_material,
        "track_overlay_material": slots.track_overlay_material,
        "border_material": slots.border_material,
        "decal_materials": list(slots.decal_materials) if slots.decal_materials is not None else None,
        "auto_seamless": bool(slots.auto_seamless),
        "seamless_repeat_hu": slots.seamless_repeat_hu,
    }


def _slots_from_dict(raw: dict[str, Any], path: str) -> TextureSlots:
    decal_raw = raw.get("decal_materials")
    decals: tuple[str, ...] | None = None
    if decal_raw is not None:
        if not isinstance(decal_raw, list) or not all(isinstance(item, str) for item in decal_raw):
            raise SerializationError("invalid_type", "decal_materials must be a list of strings or null", f"{path}.decal_materials")
        decals = tuple(decal_raw)
    repeat_raw = raw.get("seamless_repeat_hu")
    if repeat_raw is not None:
        if isinstance(repeat_raw, bool) or not isinstance(repeat_raw, (int, float)) or not math.isfinite(float(repeat_raw)):
            raise SerializationError("invalid_type", "seamless_repeat_hu must be a finite number or null", f"{path}.seamless_repeat_hu")
        low, high = SEAMLESS_REPEAT_HU_RANGE
        if not (low <= float(repeat_raw) <= high):
            raise SerializationError("invalid_range", f"seamless_repeat_hu must lie in [{low}, {high}]", f"{path}.seamless_repeat_hu")
        repeat_val: float | None = float(repeat_raw)
    else:
        repeat_val = None
    auto_seamless = raw.get("auto_seamless", True)
    if not isinstance(auto_seamless, bool):
        raise SerializationError("invalid_type", "auto_seamless must be a boolean", f"{path}.auto_seamless")
    for key in ("main_material", "path_material", "skybox_3d_material", "track_overlay_material", "border_material"):
        val = raw.get(key)
        if val is not None and not is_valid_material_name(val):
            raise SerializationError("invalid_material", f"invalid material name for {key}", f"{path}.{key}")
    if decals is not None and not all(is_valid_material_name(item) for item in decals):
        raise SerializationError("invalid_material", "invalid decal material name", f"{path}.decal_materials")
    return TextureSlots(
        main_material=raw.get("main_material"),
        path_material=raw.get("path_material"),
        skybox_3d_material=raw.get("skybox_3d_material"),
        track_overlay_material=raw.get("track_overlay_material"),
        border_material=raw.get("border_material"),
        decal_materials=decals,
        auto_seamless=auto_seamless,
        seamless_repeat_hu=repeat_val,
    )


def _look_to_dict(look: TextureBlendLook) -> dict[str, Any]:
    data: dict[str, Any] = {
        "slope_threshold_degrees": float(look.slope_threshold_degrees),
        "altitude_blend_strength": float(look.altitude_blend_strength),
        "ground_noise_strength": None if look.ground_noise_strength is None else float(look.ground_noise_strength),
        "route_base_wear": float(look.route_base_wear),
        "track_overlay_mode": str(look.track_overlay_mode),
        "track_width_scale": float(look.track_width_scale),
    }
    if abs(float(look.concavity_snow_strength)) >= 1e-6:
        data["concavity_snow_strength"] = float(look.concavity_snow_strength)
    if abs(float(look.wind_lee_snow_strength)) >= 1e-6:
        data["wind_lee_snow_strength"] = float(look.wind_lee_snow_strength)
    return data


def _look_from_dict(raw: Any, path: str) -> TextureBlendLook:
    if raw is None:
        return TextureBlendLook()
    if not isinstance(raw, dict):
        raise SerializationError("invalid_type", "look must be an object", path)

    def _num(key: str, default: float, bounds: tuple[float, float]) -> float:
        val = raw.get(key, default)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise SerializationError("invalid_type", f"{key} must be a finite number", f"{path}.{key}")
        fval = float(val)
        if not (bounds[0] <= fval <= bounds[1]):
            raise SerializationError("invalid_range", f"{key} must lie in [{bounds[0]}, {bounds[1]}]", f"{path}.{key}")
        return fval

    noise_raw = raw.get("ground_noise_strength")
    noise_val: float | None = None
    if noise_raw is not None:
        noise_val = _num("ground_noise_strength", 0.0, GROUND_NOISE_RANGE)

    mode_raw = raw.get("track_overlay_mode", "all")
    if not isinstance(mode_raw, str) or mode_raw not in TRACK_OVERLAY_MODES:
        raise SerializationError(
            "invalid_value",
            f"track_overlay_mode must be one of {TRACK_OVERLAY_MODES}",
            f"{path}.track_overlay_mode",
        )

    return TextureBlendLook(
        slope_threshold_degrees=_num("slope_threshold_degrees", DEFAULT_SLOPE_THRESHOLD_DEG, SLOPE_THRESHOLD_RANGE_DEG),
        altitude_blend_strength=_num("altitude_blend_strength", 0.0, ALTITUDE_BLEND_RANGE),
        ground_noise_strength=noise_val,
        route_base_wear=_num("route_base_wear", 1.0, ROUTE_BASE_WEAR_RANGE),
        track_overlay_mode=mode_raw,
        track_width_scale=_num("track_width_scale", 1.0, TRACK_WIDTH_SCALE_RANGE),
        concavity_snow_strength=_num("concavity_snow_strength", 0.0, CONCAVITY_SNOW_RANGE),
        wind_lee_snow_strength=_num("wind_lee_snow_strength", 0.0, WIND_LEE_SNOW_RANGE),
    )


_ATMOS_FIELDS: tuple[str, ...] = (
    "skyname",
    "sun_pitch_degrees",
    "sun_yaw_degrees",
    "sun_light",
    "ambient_light",
    "env_sun_enabled",
    "env_sun_color",
    "fog_enabled",
    "fog_color",
    "fog_start_hu",
    "fog_end_hu",
)


def _atmosphere_to_dict(atmosphere: BiomeAtmosphere | None) -> dict[str, Any] | None:
    if atmosphere is None:
        return None
    return {name: getattr(atmosphere, name) for name in _ATMOS_FIELDS}


def _atmosphere_from_dict(raw: Any, path: str) -> BiomeAtmosphere | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise SerializationError("invalid_type", "atmosphere must be an object or null", path)
    if "skyname" not in raw:
        raise SerializationError("missing_field", "required field 'skyname' is missing", path)
    kwargs = {name: raw[name] for name in _ATMOS_FIELDS if name in raw}
    atmos = BiomeAtmosphere(**kwargs)
    issues = atmos.issues()
    if issues:
        code, field_name, msg = issues[0]
        raise SerializationError(code, msg, f"{path}.{field_name}")
    return atmos


def load_custom_presets(path: str | Path | None = None) -> tuple[TexturePreset, ...]:
    """Load user-saved custom texture presets; returns empty tuple when the store does not exist yet."""

    target = Path(path) if path is not None else default_custom_presets_path()
    if not target.is_file():
        return ()
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SerializationError("preset_read_failed", f"could not read custom presets: {error}", str(target)) from error
    if not isinstance(payload, dict) or not isinstance(payload.get("presets"), list):
        raise SerializationError("invalid_preset_file", "expected a JSON object with a 'presets' array", str(target))
    presets: list[TexturePreset] = []
    seen_keys: set[str] = set()
    for idx, entry in enumerate(payload["presets"]):
        entry_path = f"presets[{idx}]"
        if not isinstance(entry, dict):
            raise SerializationError("invalid_type", "preset entry must be an object", entry_path)
        key = str(entry.get("key", "")).strip()
        title = str(entry.get("title", "")).strip()
        description = str(entry.get("description", "")).strip()
        slots_raw = entry.get("slots")
        if not key or not title or not isinstance(slots_raw, dict):
            raise SerializationError("invalid_preset", "preset needs non-empty key, title, and slots", entry_path)
        if key in _BUILTIN_PRESET_KEYS or key in seen_keys:
            continue
        seen_keys.add(key)
        presets.append(
            TexturePreset(
                key=key,
                title=title,
                description=description or "Custom saved texture preset.",
                slots=_slots_from_dict(slots_raw, f"{entry_path}.slots"),
                look=_look_from_dict(entry.get("look"), f"{entry_path}.look"),
                atmosphere=_atmosphere_from_dict(entry.get("atmosphere"), f"{entry_path}.atmosphere"),
                builtin=False,
            )
        )
    return tuple(presets)


def _write_custom_presets(presets: tuple[TexturePreset, ...], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "terrain-generator-v2-texture-presets",
        "version": 1,
        "presets": [
            {
                "key": preset.key,
                "title": preset.title,
                "description": preset.description,
                "slots": _slots_to_dict(preset.slots),
                "look": _look_to_dict(preset.look),
                "atmosphere": _atmosphere_to_dict(preset.atmosphere),
            }
            for preset in presets
        ],
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        atomic_replace(tmp_name, target)
    except OSError as error:
        safe_unlink(tmp_name, ignore_errors=True)
        raise SerializationError("preset_write_failed", f"could not save custom presets: {error}", str(target)) from error


def save_custom_preset(
    title: str,
    slots: TextureSlots,
    *,
    look: TextureBlendLook | None = None,
    atmosphere: BiomeAtmosphere | None = None,
    description: str = "",
    key: str | None = None,
    path: str | Path | None = None,
) -> TexturePreset:
    """Create or update a custom texture preset atomically on disk."""

    clean_title = title.strip()
    if not clean_title:
        raise CoreError("Preset title must not be empty.")
    preset_key = (key or _slugify_preset_key(clean_title)).strip()
    if preset_key in _BUILTIN_PRESET_KEYS:
        preset_key = f"custom_{preset_key}"
    target = Path(path) if path is not None else default_custom_presets_path()
    existing = list(load_custom_presets(target))
    preset = TexturePreset(
        key=preset_key,
        title=clean_title,
        description=description.strip() or "Custom saved texture preset.",
        slots=slots,
        look=look if look is not None else TextureBlendLook(),
        atmosphere=atmosphere,
        builtin=False,
    )
    replaced = False
    for idx, item in enumerate(existing):
        if item.key == preset.key:
            existing[idx] = preset
            replaced = True
            break
    if not replaced:
        existing.append(preset)
    _write_custom_presets(tuple(existing), target)
    return preset


def delete_custom_preset(key: str, *, path: str | Path | None = None) -> bool:
    """Remove a user-saved custom preset by key. Built-in presets cannot be deleted."""

    if key in _BUILTIN_PRESET_KEYS:
        return False
    target = Path(path) if path is not None else default_custom_presets_path()
    existing = load_custom_presets(target)
    kept = tuple(item for item in existing if item.key != key)
    if len(kept) == len(existing):
        return False
    _write_custom_presets(kept, target)
    return True


def all_texture_presets(path: str | Path | None = None) -> tuple[TexturePreset, ...]:
    """Return built-in presets followed by any user-saved custom presets."""

    return BUILTIN_TEXTURE_PRESETS + load_custom_presets(path)


__all__ = [
    "ALTITUDE_BLEND_RANGE",
    "AutoBlendRules",
    "BUILTIN_TEXTURE_PRESETS",
    "BiomeAtmosphere",
    "CONCAVITY_SNOW_RANGE",
    "DEFAULT_SEAMLESS_REPEAT_HU",
    "DEFAULT_SLOPE_THRESHOLD_DEG",
    "GROUND_NOISE_RANGE",
    "ROUTE_BASE_WEAR_RANGE",
    "SEAMLESS_REPEAT_HU_RANGE",
    "SLOPE_BLEND_BAND_DEG",
    "SLOPE_THRESHOLD_RANGE_DEG",
    "TRACK_OVERLAY_MODES",
    "TRACK_WIDTH_SCALE_RANGE",
    "TextureBlendLook",
    "TexturePreset",
    "TextureSettings",
    "TextureSlots",
    "WIND_LEE_SNOW_RANGE",
    "all_texture_presets",
    "archetype_default_texture_preset",
    "default_custom_presets_path",
    "delete_custom_preset",
    "implicit_biome_preset",
    "is_valid_material_name",
    "load_custom_presets",
    "normalize_material_name",
    "save_custom_preset",
]
