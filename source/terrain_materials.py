"""Generated Source-2013-compatible custom terrain materials (e.g. ``$seamless_scale`` blends).

The stock ``generic/l01/blend_rocklayered01grass_01`` VMT in ``materials_legacy_dir.vpk`` uses
planar UVs with normal ``$bumpmap``/``$bumpmap2`` (no ``$ssbump``) and ``$detail``, causing steep
main-map canyon cliffs to stretch vertically.

All five biome families (Canyon, Coast, Islands, Highlands/Alpine, and Mesa) use textures
synthesised from the stock ones (:mod:`source.texture_synthesis`): 1280 HU per repeat at the
stock texel density, without a recurring feature inside the tile.  Both blend layers share one
``$seamless_scale``, so all of them switch together.

Source 2013 compatibility: ``$seamless_scale`` on ``WorldVertexTransition`` must NOT be combined
with non-ssbump ``$bumpmap``/``$bumpmap2`` or ``$detail``/``$seamless_detail`` (0/all Empires VPK
VMTs combine them; Empires itself comments out ``$detail`` in every ``$seamless_scale`` VMT).
``%detailtype`` is a VBSP-only directive (not a shader parameter) and is preserved so grass tufts
from ``detail_tg.vbsp`` keep working on flat grass.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import re
import tempfile
from typing import TYPE_CHECKING

from core.source_paths import normalize_material_name, normalize_texture_name

from .compiler.errors import CompileRequestError
from .material_catalog import vmt_parameters, vmt_shader
from .texture_synthesis import (
    ALPINE_ROAD_SSBUMP,
    ALPINE_ROAD_TEXTURE,
    ALPINE_ROCK_SSBUMP,
    ALPINE_ROCK_TEXTURE,
    ALPINE_SNOW_BLEND_MODULATE_TEXTURE,
    ALPINE_SNOW_SSBUMP,
    ALPINE_SNOW_TEXTURE,
    CANYON_ROCK_SSBUMP,
    CANYON_ROCK_TEXTURE,
    COAST_ROCK_SSBUMP,
    COAST_ROCK_TEXTURE,
    COAST_SAND_SSBUMP,
    COAST_SAND_TEXTURE,
    EARTH_SSBUMP,
    EARTH_TEXTURE,
    GRASS_SSBUMP,
    GRASS_TEXTURE,
    MESA_CLIFF_SSBUMP,
    MESA_CLIFF_TEXTURE,
    MESA_FLOOR_SSBUMP,
    MESA_FLOOR_TEXTURE,
    MESA_ROAD_SSBUMP,
    MESA_ROAD_TEXTURE,
    SYNTHESIZED_SSBUMP_TO_ALBEDO,
    SYNTHESIZED_TEXTURES,
    VTF_SSBUMP_FLAGS,
    alpine_blend_modulate_vtf_bytes,
    compute_ssbump_from_albedo,
    encode_vtf_dxt1_mipmapped,
    synthesize_ssbump_rgb,
    synthesize_texture_rgb,
    synthesized_cache_filename,
    synthesized_texture_cache_dir,
)
from .procedural_textures import (
    COUNTRY_DIRT_TRACK_MATERIAL,
    country_dirt_track_vmt_text,
    country_dirt_track_vtf_bytes,
)
from .skybox_detailsprites import (
    COMBINED_DETAIL_MATERIAL,
    SKYBOX_TREES_DETAIL_TYPE,
    build_combined_detail_sprites_vtf_bytes,
    combined_detail_vmt_text,
)

# Blend-modulation masks for crisp organic rock/grass/dirt/snow transition edges.
# Alpine snow/granite blends use our synthesized periodic crystalline crust mask (auto-packed into .bsp).
DEFAULT_BLEND_MODULATE_TEXTURE = "nature/terrain/blend_dirt_rock_genericmodulate"
SNOW_BLEND_MODULATE_TEXTURE = ALPINE_SNOW_BLEND_MODULATE_TEXTURE

# Official Empires surfaceprop names from scripts/surfaceproperties.txt + hl2/scripts/surfaceproperties_hl2.txt.
EMPIRES_VALID_SURFACEPROPS: frozenset[str] = frozenset({
    "alienflesh", "antlion", "antlionsand", "armorflesh", "bloodyflesh", "boulder",
    "brakingrubbertire", "brick", "canister", "cardboard", "carpet", "ceiling_tile",
    "chain", "chainlink", "combine_glass", "combine_metal", "computer", "concrete",
    "concrete_block", "crowbar", "default", "default_silent", "dirt", "flesh",
    "floating_metal_barrel", "floatingstandable", "foliage", "glass", "glassbottle",
    "grass", "gravel", "grenade", "gunship", "ice", "item", "jeeptire", "ladder",
    "metal", "metal_barrel", "metal_bouncy", "metal_box", "metal_seafloorcar",
    "metalgrate", "metalpanel", "metalvehicle", "metalvent", "mud", "no_decal",
    "paintcan", "paper", "papercup", "plaster", "plastic", "plastic_barrel",
    "plastic_barrel_buoyant", "plastic_box", "player", "player_control_clip",
    "popcan", "porcelain", "pottery", "quicksand", "rock", "roller", "rubber",
    "rubbertire", "sand", "slidingrubbertire", "slidingrubbertire_front",
    "slidingrubbertire_rear", "slime", "slipperymetal", "slipperyslime", "snow",
    "solidmetal", "strider", "tile", "wade", "water", "watermelon", "weapon", "wood",
    "wood_box", "wood_crate", "wood_furniture", "wood_lowdensity", "wood_panel",
    "wood_plank", "wood_solid", "woodladder", "zombieflesh",
})

_SURFACEPROP_ALIASES: dict[str, str] = {
    "stone": "rock", "cliff": "boulder", "granite": "rock", "soil": "dirt",
    "earth": "dirt", "pebble": "gravel", "pebbles": "gravel", "asphalt": "concrete",
    "pavement": "concrete", "road": "gravel", "turf": "grass", "meadow": "grass",
}

_CUSTOM_VMT_TEXTURE_KEYS: tuple[str, ...] = (
    "$basetexture", "$basetexture2", "$bumpmap", "$bumpmap2", "$normalmap",
    "$normalmap2", "$blendmodulatetexture", "$detail", "$detail2", "$envmap", "$envmapmask",
)


def sanitize_surfaceprop(value: str | None, *, texture_hint: str = "", fallback: str = "dirt") -> str:
    """Return a verified Empires ``scripts/surfaceproperties.txt`` name for a terrain layer."""

    cleaned = (value or "").strip().lower()
    if cleaned in EMPIRES_VALID_SURFACEPROPS:
        return cleaned
    if cleaned in _SURFACEPROP_ALIASES:
        return _SURFACEPROP_ALIASES[cleaned]
    hint = texture_hint.strip().replace("\\", "/").lower()
    for token, prop in (
        ("snow", "snow"), ("ice", "ice"), ("sand", "sand"), ("beach", "sand"),
        ("mud", "mud"), ("grass", "grass"), ("meadow", "grass"), ("cliff", "boulder"),
        ("boulder", "boulder"), ("rock", "rock"), ("stone", "rock"), ("gravel", "gravel"),
        ("road", "gravel"), ("concrete", "concrete"), ("asphalt", "concrete"),
        ("dirt", "dirt"), ("earth", "dirt"),
    ):
        if token in hint:
            return prop
    fb = fallback.strip().lower()
    return fb if fb in EMPIRES_VALID_SURFACEPROPS else "dirt"

if TYPE_CHECKING:
    from .material_catalog import MaterialCatalog

ORIGINAL_CLIFF_GRASS_MATERIAL = "generic/l01/blend_rocklayered01grass_01"
LEGACY_STOCK_SKYBOX_MATERIAL = "generic/l01/blend_rocklayered01grass_01skybox"
SEAMLESS_CLIFF_GRASS_MATERIAL = "terrain_generator/blend_rocklayered01grass_01_seamless"
SEAMLESS_CLIFF_GRASS_SKYBOX_MATERIAL = "terrain_generator/blend_rocklayered01grass_01_skybox3d"
SEAMLESS_CLIFF_GRASS_SKYBOX_FOREST_MATERIAL = "terrain_generator/blend_rocklayered01grass_01_skybox3d_forest"
SEAMLESS_DIRT_GRASS_MATERIAL = "terrain_generator/blend_dirt01grass_01_seamless"
SEAMLESS_COAST_ROCK_GRASS_MATERIAL = "terrain_generator/blend_coast_rock_grass_seamless"
SEAMLESS_COAST_ROCK_GRASS_SKYBOX_MATERIAL = "terrain_generator/blend_coast_rock_grass_skybox3d"
SEAMLESS_COAST_ROCK_GRASS_SKYBOX_FOREST_MATERIAL = "terrain_generator/blend_coast_rock_grass_skybox3d_forest"
SEAMLESS_COAST_SAND_GRASS_MATERIAL = "terrain_generator/blend_coast_sand_grass_seamless"
SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL = "terrain_generator/blend_alpine_snow_rock_seamless"
SEAMLESS_ALPINE_SNOW_ROCK_SKYBOX_MATERIAL = "terrain_generator/blend_alpine_snow_rock_skybox3d"
SEAMLESS_ALPINE_SNOW_ROCK_SKYBOX_FOREST_MATERIAL = "terrain_generator/blend_alpine_snow_rock_skybox3d_forest"
SEAMLESS_ALPINE_SNOW_ROAD_MATERIAL = "terrain_generator/blend_alpine_snow_road_seamless"
SEAMLESS_MESA_CLIFF_DIRT_MATERIAL = "terrain_generator/blend_mesa_cliff_dirt_seamless"
SEAMLESS_MESA_CLIFF_DIRT_SKYBOX_MATERIAL = "terrain_generator/blend_mesa_cliff_dirt_skybox3d"
SEAMLESS_MESA_DIRT_ROAD_MATERIAL = "terrain_generator/blend_mesa_dirt_road_seamless"
CLIFF_BASETEXTURE = "johnshandy/world/isle_hilltopgrass01"
CLIFF_BASETEXTURE2 = "generic/l04/l04_cliff_a01"
DIRT_BASETEXTURE = CLIFF_BASETEXTURE
DIRT_BASETEXTURE2 = "generic/l01/l01_earth_01"
COAST_ROCK_BASETEXTURE2 = "johnshandy/world/keefrock07"
COAST_SAND_BASETEXTURE2 = "johnshandy/world/keefsand01"
ALPINE_SNOW_BASETEXTURE = "common/emp_snow/snowfloor003b"
ALPINE_ROCK_BASETEXTURE2 = "maps/emp_chain/silk_rock9bb"
ALPINE_ROAD_BASETEXTURE2 = "common/road/roadfloor06"
MESA_FLOOR_BASETEXTURE = "nature/ground/ground_dirt_pebbles"
MESA_CLIFF_BASETEXTURE2 = "nature/cliff/stone_cliff_colorado"
MESA_ROAD_BASETEXTURE2 = "silk/silk_ground_06b"
CLIFF_BASETEXTURE_SIZE_PX = 2048
CLIFF_BASETEXTURE2_SIZE_PX = 1024
SEAMLESS_CLIFF_REPEAT_HU = 640.0  # 0.3125 HU/texel on 2048 grass; 6.25x fewer cliff repeats vs 256 HU on tall walls
SEAMLESS_CLIFF_GRASS_SCALE = 1.0 / SEAMLESS_CLIFF_REPEAT_HU  # 0.0015625
# Synthesised grass-family textures show twice the area of the stock ones.
GRASS_FAMILY_REPEAT_HU = 2.0 * SEAMLESS_CLIFF_REPEAT_HU
GRASS_FAMILY_SCALE = 1.0 / GRASS_FAMILY_REPEAT_HU
SKYBOX_3D_SCALE = 16.0
# Mountains are only ever seen from thousands of HU away, where the 640 HU cliff repeat turns into a
# visible "corduroy" grid; a 2048 HU repeat keeps the same textures without the pattern.
SKYBOX_MOUNTAIN_REPEAT_FACTOR = 3.2
SKYBOX_3D_TEXTURE_SCALE = SKYBOX_3D_SCALE / SKYBOX_MOUNTAIN_REPEAT_FACTOR
SEAMLESS_SKYBOX_3D_SCALE = SEAMLESS_CLIFF_GRASS_SCALE * SKYBOX_3D_TEXTURE_SCALE


def _seamless_wvt_vmt(
    base1: str,
    bump1: str,
    base2: str,
    bump2: str,
    *,
    modulate: str,
    detailtype: str,
    surfaceprop: str,
    surfaceprop2: str,
    tooltexture: str | None = None,
) -> str:
    tool_line = f'\t"%tooltexture" "{tooltexture}"\n' if tooltexture else ""
    return (
        '"WorldVertexTransition"\n'
        "{\n"
        f'\t"$basetexture" "{base1}"\n'
        f'\t"$bumpmap" "{bump1}"\n'
        f'\t"$basetexture2" "{base2}"\n'
        f'\t"$bumpmap2" "{bump2}"\n'
        f'\t"$blendmodulatetexture" "{modulate}"\n'
        '\t"$ssbump" "1"\n'
        f'\t"$seamless_scale" "{GRASS_FAMILY_SCALE:.8f}"\n'
        f'\t"%detailtype" "{detailtype}"\n'
        f'\t"$surfaceprop" "{surfaceprop}"\n'
        f'\t"$surfaceprop2" "{surfaceprop2}"\n'
        f"{tool_line}"
        '\t"%keywords" "empires"\n'
        "}\n"
    )


def _skybox_wvt_vmt(
    base1: str,
    base2: str,
    *,
    surfaceprop: str,
    surfaceprop2: str,
    with_forest_detail: bool = False,
    tooltexture: str | None = None,
    modulate: str | None = None,
) -> str:
    detail_line = f'\t"%detailtype" "{SKYBOX_TREES_DETAIL_TYPE}"\n' if with_forest_detail else ""
    tool_line = f'\t"%tooltexture" "{tooltexture}"\n' if tooltexture else ""
    mod_line = f'\t"$blendmodulatetexture" "{modulate}"\n' if modulate else ""
    return (
        '"WorldVertexTransition"\n'
        "{\n"
        f'\t"$basetexture" "{base1}"\n'
        f'\t"$basetexture2" "{base2}"\n'
        f"{mod_line}"
        f'\t"$seamless_scale" "{SEAMLESS_SKYBOX_3D_SCALE:.8f}"\n'
        f"{detail_line}"
        f'\t"$surfaceprop" "{surfaceprop}"\n'
        f'\t"$surfaceprop2" "{surfaceprop2}"\n'
        f"{tool_line}"
        '\t"%keywords" "empires"\n'
        "}\n"
    )


def seamless_cliff_grass_vmt_text() -> str:
    """Return the Source-2013-safe ``$seamless_scale`` + ``$ssbump 1`` WorldVertexTransition VMT."""

    return _seamless_wvt_vmt(
        GRASS_TEXTURE, GRASS_SSBUMP, CANYON_ROCK_TEXTURE, CANYON_ROCK_SSBUMP,
        modulate=DEFAULT_BLEND_MODULATE_TEXTURE, detailtype="tropicvendetta_grass01",
        surfaceprop="grass", surfaceprop2="boulder", tooltexture="Generic/L01/L01_grass_01",
    )


def seamless_dirt_grass_vmt_text() -> str:
    """Return a shader-matched ``$seamless_scale`` + ``$ssbump 1`` grass/dirt VMT for base aprons & road beds."""

    return _seamless_wvt_vmt(
        GRASS_TEXTURE, GRASS_SSBUMP, EARTH_TEXTURE, EARTH_SSBUMP,
        modulate=DEFAULT_BLEND_MODULATE_TEXTURE, detailtype="tropicvendetta_grass01",
        surfaceprop="grass", surfaceprop2="dirt", tooltexture="Generic/L01/L01_grass_01",
    )


def seamless_coast_rock_grass_vmt_text() -> str:
    """Seamless coastal lush-grass (alpha 0) to grey coastal cliff rock (alpha 1) blend with SSBump."""

    return _seamless_wvt_vmt(
        GRASS_TEXTURE, GRASS_SSBUMP, COAST_ROCK_TEXTURE, COAST_ROCK_SSBUMP,
        modulate=DEFAULT_BLEND_MODULATE_TEXTURE, detailtype="tropicvendetta_grass01",
        surfaceprop="grass", surfaceprop2="boulder", tooltexture="Generic/L01/L01_grass_01",
    )


def seamless_coast_sand_grass_vmt_text() -> str:
    """Seamless coastal lush-grass (alpha 0) to golden beach sand (alpha 1) blend with SSBump."""

    return _seamless_wvt_vmt(
        GRASS_TEXTURE, GRASS_SSBUMP, COAST_SAND_TEXTURE, COAST_SAND_SSBUMP,
        modulate=DEFAULT_BLEND_MODULATE_TEXTURE, detailtype="tropicvendetta_grass01",
        surfaceprop="grass", surfaceprop2="sand", tooltexture="Generic/L01/L01_grass_01",
    )


def seamless_alpine_snow_rock_vmt_text() -> str:
    """Seamless alpine snow (alpha 0) to dark alpine granite rock (alpha 1) blend with SSBump."""

    return _seamless_wvt_vmt(
        ALPINE_SNOW_TEXTURE, ALPINE_SNOW_SSBUMP, ALPINE_ROCK_TEXTURE, ALPINE_ROCK_SSBUMP,
        modulate=SNOW_BLEND_MODULATE_TEXTURE, detailtype="auto_grass_profile",
        surfaceprop="snow", surfaceprop2="boulder",
    )


def seamless_alpine_snow_road_vmt_text() -> str:
    """Seamless alpine snow (alpha 0) to packed frozen road gravel (alpha 1) for base aprons."""

    return _seamless_wvt_vmt(
        ALPINE_SNOW_TEXTURE, ALPINE_SNOW_SSBUMP, ALPINE_ROAD_TEXTURE, ALPINE_ROAD_SSBUMP,
        modulate=SNOW_BLEND_MODULATE_TEXTURE, detailtype="auto_grass_profile",
        surfaceprop="snow", surfaceprop2="gravel",
    )


def seamless_mesa_cliff_dirt_vmt_text() -> str:
    """Seamless warm Colorado desert floor (alpha 0) to red sandstone cliff rock (alpha 1) blend."""

    return _seamless_wvt_vmt(
        MESA_FLOOR_TEXTURE, MESA_FLOOR_SSBUMP, MESA_CLIFF_TEXTURE, MESA_CLIFF_SSBUMP,
        modulate=DEFAULT_BLEND_MODULATE_TEXTURE, detailtype="auto_mesa_scrub",
        surfaceprop="dirt", surfaceprop2="boulder",
    )


def seamless_mesa_dirt_road_vmt_text() -> str:
    """Seamless Colorado desert floor (alpha 0) to packed earth trail (alpha 1) for base aprons & roads."""

    return _seamless_wvt_vmt(
        MESA_FLOOR_TEXTURE, MESA_FLOOR_SSBUMP, MESA_ROAD_TEXTURE, MESA_ROAD_SSBUMP,
        modulate=DEFAULT_BLEND_MODULATE_TEXTURE, detailtype="auto_mesa_scrub",
        surfaceprop="dirt", surfaceprop2="dirt",
    )


def seamless_cliff_grass_skybox_vmt_text(*, with_forest_detail: bool = False) -> str:
    """Shader-identical 1:16 3D-skybox twin of :func:`seamless_cliff_grass_vmt_text`."""

    return _skybox_wvt_vmt(
        GRASS_TEXTURE, CANYON_ROCK_TEXTURE, surfaceprop="grass", surfaceprop2="boulder",
        with_forest_detail=with_forest_detail, tooltexture="Generic/L01/L01_grass_01",
    )


def seamless_coast_rock_grass_skybox_vmt_text(*, with_forest_detail: bool = False) -> str:
    """Shader-identical 1:16 3D-skybox twin of :func:`seamless_coast_rock_grass_vmt_text`."""

    return _skybox_wvt_vmt(
        GRASS_TEXTURE, COAST_ROCK_TEXTURE, surfaceprop="grass", surfaceprop2="boulder",
        with_forest_detail=with_forest_detail, tooltexture="Generic/L01/L01_grass_01",
    )


def seamless_alpine_snow_rock_skybox_vmt_text(*, with_forest_detail: bool = False) -> str:
    """Shader-identical 1:16 3D-skybox twin of :func:`seamless_alpine_snow_rock_vmt_text`."""

    return _skybox_wvt_vmt(
        ALPINE_SNOW_TEXTURE, ALPINE_ROCK_TEXTURE, surfaceprop="snow", surfaceprop2="boulder",
        with_forest_detail=with_forest_detail, modulate=SNOW_BLEND_MODULATE_TEXTURE,
    )


def seamless_mesa_cliff_dirt_skybox_vmt_text() -> str:
    """Shader-identical 1:16 3D-skybox twin of :func:`seamless_mesa_cliff_dirt_vmt_text`."""

    return _skybox_wvt_vmt(
        MESA_FLOOR_TEXTURE, MESA_CLIFF_TEXTURE, surfaceprop="dirt", surfaceprop2="boulder",
    )


CUSTOM_TERRAIN_MATERIALS: dict[str, str] = {
    SEAMLESS_CLIFF_GRASS_MATERIAL: seamless_cliff_grass_vmt_text(),
    SEAMLESS_CLIFF_GRASS_SKYBOX_MATERIAL: seamless_cliff_grass_skybox_vmt_text(with_forest_detail=False),
    SEAMLESS_CLIFF_GRASS_SKYBOX_FOREST_MATERIAL: seamless_cliff_grass_skybox_vmt_text(with_forest_detail=True),
    SEAMLESS_DIRT_GRASS_MATERIAL: seamless_dirt_grass_vmt_text(),
    SEAMLESS_COAST_ROCK_GRASS_MATERIAL: seamless_coast_rock_grass_vmt_text(),
    SEAMLESS_COAST_ROCK_GRASS_SKYBOX_MATERIAL: seamless_coast_rock_grass_skybox_vmt_text(with_forest_detail=False),
    SEAMLESS_COAST_ROCK_GRASS_SKYBOX_FOREST_MATERIAL: seamless_coast_rock_grass_skybox_vmt_text(with_forest_detail=True),
    SEAMLESS_COAST_SAND_GRASS_MATERIAL: seamless_coast_sand_grass_vmt_text(),
    SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL: seamless_alpine_snow_rock_vmt_text(),
    SEAMLESS_ALPINE_SNOW_ROCK_SKYBOX_MATERIAL: seamless_alpine_snow_rock_skybox_vmt_text(with_forest_detail=False),
    SEAMLESS_ALPINE_SNOW_ROCK_SKYBOX_FOREST_MATERIAL: seamless_alpine_snow_rock_skybox_vmt_text(with_forest_detail=True),
    SEAMLESS_ALPINE_SNOW_ROAD_MATERIAL: seamless_alpine_snow_road_vmt_text(),
    SEAMLESS_MESA_CLIFF_DIRT_MATERIAL: seamless_mesa_cliff_dirt_vmt_text(),
    SEAMLESS_MESA_CLIFF_DIRT_SKYBOX_MATERIAL: seamless_mesa_cliff_dirt_skybox_vmt_text(),
    SEAMLESS_MESA_DIRT_ROAD_MATERIAL: seamless_mesa_dirt_road_vmt_text(),
    COUNTRY_DIRT_TRACK_MATERIAL: country_dirt_track_vmt_text(),
    COMBINED_DETAIL_MATERIAL: combined_detail_vmt_text(),
}

_DETAILTYPE_LINE_RE = re.compile(r'^[ \t]*"%detailtype"[ \t]+"[^"]*"[ \t]*\r?\n', re.IGNORECASE | re.MULTILINE)


def _strip_detailtype_from_vmt(vmt_text: str) -> str:
    return _DETAILTYPE_LINE_RE.sub("", vmt_text)


_NODETAIL_BASE_MATERIALS: tuple[str, ...] = (
    SEAMLESS_CLIFF_GRASS_MATERIAL,
    SEAMLESS_DIRT_GRASS_MATERIAL,
    SEAMLESS_COAST_ROCK_GRASS_MATERIAL,
    SEAMLESS_COAST_SAND_GRASS_MATERIAL,
    SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL,
    SEAMLESS_ALPINE_SNOW_ROAD_MATERIAL,
    SEAMLESS_MESA_CLIFF_DIRT_MATERIAL,
    SEAMLESS_MESA_DIRT_ROAD_MATERIAL,
)

for _base_mat in _NODETAIL_BASE_MATERIALS:
    CUSTOM_TERRAIN_MATERIALS[f"{_base_mat}_nodetail"] = _strip_detailtype_from_vmt(CUSTOM_TERRAIN_MATERIALS[_base_mat])

_SKYBOX_FOREST_TWINS: dict[str, str] = {
    SEAMLESS_CLIFF_GRASS_SKYBOX_MATERIAL: SEAMLESS_CLIFF_GRASS_SKYBOX_FOREST_MATERIAL,
    SEAMLESS_COAST_ROCK_GRASS_SKYBOX_MATERIAL: SEAMLESS_COAST_ROCK_GRASS_SKYBOX_FOREST_MATERIAL,
    SEAMLESS_ALPINE_SNOW_ROCK_SKYBOX_MATERIAL: SEAMLESS_ALPINE_SNOW_ROCK_SKYBOX_FOREST_MATERIAL,
}


def skybox_forest_material_for(skybox_material: str) -> str | None:
    """Return the Ring 2/3 forested ``%detailtype`` twin for a 3D-skybox material, or ``None`` for arid/custom."""

    return _SKYBOX_FOREST_TWINS.get(normalize_material_name(skybox_material))

_CUSTOM_TERRAIN_VTFS = {
    COUNTRY_DIRT_TRACK_MATERIAL: country_dirt_track_vtf_bytes,
    ALPINE_SNOW_BLEND_MODULATE_TEXTURE: alpine_blend_modulate_vtf_bytes,
}

_STATIC_SKYBOX_3D_TWINS: dict[str, str] = {
    ORIGINAL_CLIFF_GRASS_MATERIAL: SEAMLESS_CLIFF_GRASS_SKYBOX_MATERIAL,
    LEGACY_STOCK_SKYBOX_MATERIAL: SEAMLESS_CLIFF_GRASS_SKYBOX_MATERIAL,
    SEAMLESS_CLIFF_GRASS_MATERIAL: SEAMLESS_CLIFF_GRASS_SKYBOX_MATERIAL,
    SEAMLESS_CLIFF_GRASS_SKYBOX_MATERIAL: SEAMLESS_CLIFF_GRASS_SKYBOX_MATERIAL,
    SEAMLESS_COAST_ROCK_GRASS_MATERIAL: SEAMLESS_COAST_ROCK_GRASS_SKYBOX_MATERIAL,
    SEAMLESS_COAST_ROCK_GRASS_SKYBOX_MATERIAL: SEAMLESS_COAST_ROCK_GRASS_SKYBOX_MATERIAL,
    SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL: SEAMLESS_ALPINE_SNOW_ROCK_SKYBOX_MATERIAL,
    SEAMLESS_ALPINE_SNOW_ROCK_SKYBOX_MATERIAL: SEAMLESS_ALPINE_SNOW_ROCK_SKYBOX_MATERIAL,
    SEAMLESS_MESA_CLIFF_DIRT_MATERIAL: SEAMLESS_MESA_CLIFF_DIRT_SKYBOX_MATERIAL,
    SEAMLESS_MESA_CLIFF_DIRT_SKYBOX_MATERIAL: SEAMLESS_MESA_CLIFF_DIRT_SKYBOX_MATERIAL,
}

# Deterministic runtime-registered wrapper VMTs and procedural VTF providers.
_DYNAMIC_TERRAIN_MATERIALS: dict[str, str] = {}
_DYNAMIC_SOURCE_ORIGIN: dict[str, str] = {}
_DYNAMIC_TERRAIN_VTFS: dict[str, object] = {}


def register_dynamic_terrain_vtf(texture_name: str, provider) -> str:
    """Register a callable returning VTF bytes (or ``bytes``) for a dynamically created material."""

    key = normalize_texture_name(texture_name)
    _DYNAMIC_TERRAIN_VTFS[key] = provider
    return key


def _all_custom_materials() -> dict[str, str]:
    merged = dict(CUSTOM_TERRAIN_MATERIALS)
    merged.update(_DYNAMIC_TERRAIN_MATERIALS)
    return merged


def build_seamless_wrapper_vmt(source_vmt_text: str, *, repeat_hu: float = SEAMLESS_CLIFF_REPEAT_HU) -> str:
    """Wrap any WorldVertexTransition/LightmappedGeneric VMT with Source-2013-safe ``$seamless_scale``."""

    repeat = float(repeat_hu)
    if not math.isfinite(repeat) or repeat <= 0.0:
        raise ValueError("repeat_hu must be finite and > 0")
    shader = vmt_shader(source_vmt_text) or "WorldVertexTransition"
    params = vmt_parameters(source_vmt_text)
    raw_base1 = params.get("$basetexture")
    if not raw_base1:
        raise ValueError("source VMT has no $basetexture")
    base1 = normalize_texture_name(raw_base1)
    base2 = normalize_texture_name(params["$basetexture2"]) if "$basetexture2" in params else None
    scale = 1.0 / repeat
    lines = [f'"{shader}"', "{", f'\t"$basetexture" "{base1}"']
    if base2:
        lines.append(f'\t"$basetexture2" "{base2}"')
    lines.append(f'\t"$seamless_scale" "{scale:.8f}"')
    has_detail = "%detailtype" in params
    if has_detail:
        lines.append(f'\t"%detailtype" "{params["%detailtype"]}"')
    sp1 = sanitize_surfaceprop(params.get("$surfaceprop"), texture_hint=base1)
    lines.append(f'\t"$surfaceprop" "{sp1}"')
    if base2 or "$surfaceprop2" in params:
        sp2 = sanitize_surfaceprop(params.get("$surfaceprop2"), texture_hint=base2 or "", fallback=sp1)
        lines.append(f'\t"$surfaceprop2" "{sp2}"')
    if "%tooltexture" in params:
        lines.append(f'\t"%tooltexture" "{normalize_texture_name(params["%tooltexture"])}"')
    if not has_detail and sp1 == "grass":
        lines.append('\t"%detailtype" "tropicvendetta_grass01"')
    lines.append(f'\t"%keywords" "{params.get("%keywords", "empires")}"')
    lines.append("}")
    return "\n".join(lines) + "\n"


def build_skybox_3d_wrapper_vmt(
    source_vmt_text: str,
    *,
    skybox_scale: float = SKYBOX_3D_TEXTURE_SCALE,
    main_repeat_hu: float | None = None,
) -> str:
    """Create a shader-matched 1:16 3D-skybox VMT with exact textures & triplanar scale.

    Strips ``%detailtype`` (no giant 16x grass sprites in skybox), ``$bumpmap*``, ``$detail*``,
    and HDR-washout sub-blocks, and applies ``$seamless_scale`` scaled by ``skybox_scale``
    so 1:16 mountain slopes share identical color, lighting response, and texel density with
    the main map without vertical UV stretching.
    """

    shader = vmt_shader(source_vmt_text) or "WorldVertexTransition"
    params = vmt_parameters(source_vmt_text)
    raw_base1 = params.get("$basetexture")
    if not raw_base1:
        raise ValueError("source VMT has no $basetexture")
    base1 = normalize_texture_name(raw_base1)
    base2 = normalize_texture_name(params["$basetexture2"]) if "$basetexture2" in params else None
    if main_repeat_hu is not None and math.isfinite(float(main_repeat_hu)) and float(main_repeat_hu) > 0.0:
        main_scale = 1.0 / float(main_repeat_hu)
    else:
        raw_scale = params.get("$seamless_scale")
        try:
            parsed_scale = float(raw_scale) if raw_scale is not None else SEAMLESS_CLIFF_GRASS_SCALE
        except ValueError:
            parsed_scale = SEAMLESS_CLIFF_GRASS_SCALE
        main_scale = parsed_scale if math.isfinite(parsed_scale) and parsed_scale > 0.0 else SEAMLESS_CLIFF_GRASS_SCALE
    sky_seamless_scale = main_scale * float(skybox_scale)
    lines = [f'"{shader}"', "{", f'\t"$basetexture" "{base1}"']
    if base2:
        lines.append(f'\t"$basetexture2" "{base2}"')
    lines.append(f'\t"$seamless_scale" "{sky_seamless_scale:.8f}"')
    sp1 = sanitize_surfaceprop(params.get("$surfaceprop"), texture_hint=base1)
    lines.append(f'\t"$surfaceprop" "{sp1}"')
    if base2 or "$surfaceprop2" in params:
        sp2 = sanitize_surfaceprop(params.get("$surfaceprop2"), texture_hint=base2 or "", fallback=sp1)
        lines.append(f'\t"$surfaceprop2" "{sp2}"')
    if "%tooltexture" in params:
        lines.append(f'\t"%tooltexture" "{normalize_texture_name(params["%tooltexture"])}"')
    lines.append(f'\t"%keywords" "{params.get("%keywords", "empires")}"')
    lines.append("}")
    return "\n".join(lines) + "\n"


def register_dynamic_terrain_material(material_name: str, vmt_text: str) -> str:
    """Register a generated wrapper VMT so preview, compile, and pakfile packing find it."""

    key = normalize_material_name(material_name)
    _DYNAMIC_TERRAIN_MATERIALS[key] = vmt_text
    return key


def _lookup_vmt_text(key: str, catalog: MaterialCatalog | None) -> str | None:
    existing = _all_custom_materials().get(key)
    if existing is not None:
        return existing
    if catalog is not None:
        raw = catalog.read_file(f"materials/{key}.vmt")
        if raw is not None:
            return raw.decode("latin-1", errors="replace")
    return None


def resolve_seamless_material(
    material: str,
    *,
    catalog: MaterialCatalog | None = None,
    repeat_hu: float | None = None,
    auto_seamless: bool = True,
) -> str:
    """Return a Source-2013-safe ``$seamless_scale`` material for ``material`` when needed."""

    key = normalize_material_name(material)
    if not key:
        return key
    if key.startswith("mapire_alpine_moon/"):
        return key
    if not auto_seamless and repeat_hu is None:
        return key
    target_repeat = SEAMLESS_CLIFF_REPEAT_HU if repeat_hu is None else float(repeat_hu)
    if key in (
        SEAMLESS_CLIFF_GRASS_MATERIAL,
        SEAMLESS_DIRT_GRASS_MATERIAL,
        SEAMLESS_COAST_ROCK_GRASS_MATERIAL,
        SEAMLESS_COAST_SAND_GRASS_MATERIAL,
        SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL,
        SEAMLESS_ALPINE_SNOW_ROAD_MATERIAL,
        SEAMLESS_MESA_CLIFF_DIRT_MATERIAL,
        SEAMLESS_MESA_DIRT_ROAD_MATERIAL,
    ) and abs(target_repeat - SEAMLESS_CLIFF_REPEAT_HU) < 1e-6:
        return key
    vmt_text = _lookup_vmt_text(key, catalog)
    if vmt_text is None:
        return key
    params = vmt_parameters(vmt_text)
    if "$seamless_scale" in params and repeat_hu is None:
        return key
    # Source 2013 DX9 guard: never blindly wrap WorldVertexTransition VMTs that rely on
    # non-$ssbump $bumpmap/$bumpmap2 or $blendmodulatetexture when repeat_hu is not explicitly forced.
    is_wvt = (vmt_shader(vmt_text) or "").strip().lower() == "worldvertextransition"
    has_ssbump = str(params.get("$ssbump", "")).strip() == "1"
    has_std_bump = ("$bumpmap" in params or "$bumpmap2" in params) and not has_ssbump
    has_modulate = "$blendmodulatetexture" in params and not has_ssbump
    if is_wvt and repeat_hu is None and (has_std_bump or has_modulate):
        return key
    if "$basetexture" not in params:
        return key
    if params["$basetexture"] in SYNTHESIZED_TEXTURES:
        target_repeat *= GRASS_FAMILY_REPEAT_HU / SEAMLESS_CLIFF_REPEAT_HU  # same texel density as a stock texture
    wrapped = build_seamless_wrapper_vmt(vmt_text, repeat_hu=target_repeat)
    digest = hashlib.sha256(f"{key}:{target_repeat:.4f}".encode("utf-8")).hexdigest()[:8]
    # Keep material path short (<= 28 chars) so VBSP's ``maps/<map>/<mat>_wvt_patch`` stays well under 128 chars.
    out_name = f"terrain_generator/s_{digest}"
    _DYNAMIC_SOURCE_ORIGIN[out_name] = key
    return register_dynamic_terrain_material(out_name, wrapped)


def resolve_skybox_3d_material(
    material: str,
    *,
    catalog: MaterialCatalog | None = None,
) -> str:
    """Return a shader-matched, ``%detailtype``-free 1:16 3D-skybox material for ``material``."""

    raw_key = normalize_material_name(material)
    if not raw_key:
        return raw_key
    # Keep custom repeat scale if caller passed a dynamic seamless wrapper (`terrain_generator/s_*`).
    dynamic_vmt = _DYNAMIC_TERRAIN_MATERIALS.get(raw_key)
    origin_key = _DYNAMIC_SOURCE_ORIGIN.get(raw_key, raw_key)
    if origin_key in (
        "mapire_alpine_moon/blend_alpine_snow_slate_01",
        "mapire_alpine_moon/blend_alpine_snow_slate_01_skybox3d",
    ):
        return "mapire_alpine_moon/blend_alpine_snow_slate_01_skybox3d"
    if dynamic_vmt is None and origin_key in _STATIC_SKYBOX_3D_TWINS:
        return _STATIC_SKYBOX_3D_TWINS[origin_key]
    vmt_text = dynamic_vmt if dynamic_vmt is not None else _lookup_vmt_text(origin_key, catalog)
    if vmt_text is None:
        if origin_key in _STATIC_SKYBOX_3D_TWINS:
            return _STATIC_SKYBOX_3D_TWINS[origin_key]
        return origin_key
    params = vmt_parameters(vmt_text)
    if "$basetexture" not in params:
        return origin_key
    wrapped = build_skybox_3d_wrapper_vmt(vmt_text)
    # Include scale in digest so custom main repeat_hu gets its own matched 1:16 skybox wrapper.
    scale_sig = params.get("$seamless_scale", f"{SEAMLESS_CLIFF_GRASS_SCALE:.8f}")
    digest = hashlib.sha256(f"skybox3d:{origin_key}:{scale_sig}".encode("utf-8")).hexdigest()[:8]
    out_name = f"terrain_generator/k_{digest}"
    return register_dynamic_terrain_material(out_name, wrapped)


def custom_terrain_vmt_text(material_name: str) -> str | None:
    """Return generated VMT contents for ``material_name``, or ``None`` if not a custom terrain material."""

    key = normalize_material_name(material_name)
    found = _all_custom_materials().get(key)
    if found is not None:
        return found
    if key.startswith("mapire_alpine_moon/") or key.startswith("skybox/mapire_alpine_moon"):
        from .alpine_env_pack import read_alpine_moon_vmt_text

        return read_alpine_moon_vmt_text(key)
    return None


def custom_terrain_vtf_bytes(texture_name: str) -> bytes | None:
    """Return generated VTF bytes for a procedural custom texture, or ``None``."""

    key = normalize_texture_name(texture_name)
    provider = _CUSTOM_TERRAIN_VTFS.get(key) or _DYNAMIC_TERRAIN_VTFS.get(key)
    if provider is not None:
        return provider if isinstance(provider, (bytes, bytearray)) else provider()
    if key.startswith("mapire_alpine_moon/") or key.startswith("skybox/mapire_alpine_moon"):
        from .alpine_env_pack import read_alpine_moon_vtf_bytes

        return read_alpine_moon_vtf_bytes(key)
    return None


def resolve_nodetail_terrain_material(material: str) -> str:
    """Return a visually identical ``%detailtype``-free twin for unreachable outer-rim mountain tiles."""

    key = normalize_material_name(material)
    if not key or key.endswith("_nodetail"):
        return key
    twin_key = f"{key}_nodetail"
    if twin_key in CUSTOM_TERRAIN_MATERIALS or twin_key in _DYNAMIC_TERRAIN_MATERIALS:
        return twin_key
    src = _all_custom_materials().get(key)
    if src is None or "%detailtype" not in src.lower():
        return key
    return register_dynamic_terrain_material(twin_key, _strip_detailtype_from_vmt(src))


_SKYBOX_FADE_RE = re.compile(r"terrain_generator/skyboxfade_([0-9a-f]{6})")
_CLOUD_ABYSS_SEA_RE = re.compile(r"terrain_generator/cloud_abyss_sea_l([0-3])_([0-9a-f]{6})")
_CANYON_MIST_CARD_RE = re.compile(r"terrain_generator/canyon_mist_card_([0-9a-f]{6})")
_WATER_WRAPPED_RE = re.compile(r"terrain_generator/water_(tropical|lake|ocean)_([0-9a-f]{6})")
_WATER_SKYBOX_RE = re.compile(r"terrain_generator/water_skybox_(tropical|lake|ocean)_([0-9a-f]{6})")


def _auto_register_stateless_materials(vmf_text: str) -> None:
    """Register deterministic color-encoded procedural materials (``skyboxfade`` & wrapped/cheap ``water``) from VMF text."""

    lowered = vmf_text.replace("\\", "/").lower()
    for hex_rgb in sorted(set(_SKYBOX_FADE_RE.findall(lowered))):
        r = int(hex_rgb[0:2], 16)
        g = int(hex_rgb[2:4], 16)
        b = int(hex_rgb[4:6], 16)
        mat_name = f"terrain_generator/skyboxfade_{hex_rgb}"
        if mat_name not in _DYNAMIC_TERRAIN_MATERIALS:
            from .skybox_fade import generate_skybox_fade_vtf_bytes, skybox_fade_vmt_text

            register_dynamic_terrain_material(mat_name, skybox_fade_vmt_text(f"{r} {g} {b}"))
            register_dynamic_terrain_vtf(
                mat_name,
                lambda _r=r, _g=g, _b=b: generate_skybox_fade_vtf_bytes(_r, _g, _b),
            )
    for layer_str, hex_rgb in sorted(set(_CLOUD_ABYSS_SEA_RE.findall(lowered))):
        layer_idx = int(layer_str)
        r = int(hex_rgb[0:2], 16)
        g = int(hex_rgb[2:4], 16)
        b = int(hex_rgb[4:6], 16)
        mat_name = f"terrain_generator/cloud_abyss_sea_l{layer_idx}_{hex_rgb}"
        if mat_name not in _DYNAMIC_TERRAIN_MATERIALS:
            from .cloud_abyss_fog import register_cloud_abyss_sea_materials

            register_cloud_abyss_sea_materials(f"{r} {g} {b}")
    for hex_rgb in sorted(set(_CANYON_MIST_CARD_RE.findall(lowered))):
        r, g, b = int(hex_rgb[0:2], 16), int(hex_rgb[2:4], 16), int(hex_rgb[4:6], 16)
        mat_name = f"terrain_generator/canyon_mist_card_{hex_rgb}"
        if mat_name not in _DYNAMIC_TERRAIN_MATERIALS:
            from .cloud_abyss_fog import register_canyon_mist_card_material

            register_canyon_mist_card_material(f"{r} {g} {b}")
    for style, hex_rgb in sorted(set(_WATER_WRAPPED_RE.findall(lowered))):
        r = int(hex_rgb[0:2], 16)
        g = int(hex_rgb[2:4], 16)
        b = int(hex_rgb[4:6], 16)
        mat_name = f"terrain_generator/water_{style}_{hex_rgb}"
        cubemap_name = f"terrain_generator/water_cubemap_{hex_rgb}"
        if mat_name not in _DYNAMIC_TERRAIN_MATERIALS:
            from .water_cubemap import build_wrapped_water_vmt_text, generate_water_cubemap_vtf_bytes

            register_dynamic_terrain_material(mat_name, build_wrapped_water_vmt_text(style, f"{r} {g} {b}"))
            register_dynamic_terrain_vtf(
                cubemap_name,
                lambda _r=r, _g=g, _b=b: generate_water_cubemap_vtf_bytes(_r, _g, _b),
            )
    for style, hex_rgb in sorted(set(_WATER_SKYBOX_RE.findall(lowered))):
        r = int(hex_rgb[0:2], 16)
        g = int(hex_rgb[2:4], 16)
        b = int(hex_rgb[4:6], 16)
        mat_name = f"terrain_generator/water_skybox_{style}_{hex_rgb}"
        cubemap_name = f"terrain_generator/water_cubemap_{hex_rgb}"
        if mat_name not in _DYNAMIC_TERRAIN_MATERIALS:
            from .water_cubemap import build_cheap_skybox_water_vmt_text, generate_water_cubemap_vtf_bytes

            register_dynamic_terrain_material(mat_name, build_cheap_skybox_water_vmt_text(style, f"{r} {g} {b}"))
            register_dynamic_terrain_vtf(
                cubemap_name,
                lambda _r=r, _g=g, _b=b: generate_water_cubemap_vtf_bytes(_r, _g, _b),
            )


def referenced_custom_terrain_materials(vmf_text: str) -> tuple[str, ...]:
    """Return sorted custom terrain material names referenced inside ``vmf_text``."""

    _auto_register_stateless_materials(vmf_text)
    lowered = vmf_text.replace("\\", "/").lower()
    merged = _all_custom_materials()
    return tuple(name for name in sorted(merged) if name in lowered)


def _write_if_changed(target: Path, content: bytes, error_code: str) -> None:
    """Atomically write ``content`` unless ``target`` already holds it."""

    from .compiler.fs_utils import atomic_replace, safe_unlink

    try:
        if target.is_file() and target.read_bytes() == content:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
        temporary_path = Path(temporary)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(content)
            atomic_replace(temporary_path, target)
        except BaseException:
            safe_unlink(temporary_path, ignore_errors=True)
            raise
    except OSError as error:
        raise CompileRequestError(error_code, f"cannot write {target}: {error}") from error


def _is_valid_vtf_bytes(raw: bytes) -> bool:
    if len(raw) < 80 or raw[:4] != b"VTF\x00":
        return False
    from .vtf_read import VTFError, read_header

    try:
        hdr = read_header(raw)
    except VTFError:
        return False
    return hdr.width > 0 and hdr.height > 0 and hdr.mip_count >= 1


def _is_valid_vtf_file(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with path.open("rb") as handle:
            head = handle.read(80)
    except OSError:
        return False
    return _is_valid_vtf_bytes(head)


def _install_synthesized_textures(
    root_dir: Path,
    vmt_texts: list[str],
    *,
    cache_dir: Path | None = None,
    source_game_dir: Path | None = None,
) -> list[Path]:
    """Generate the textures used by ``vmt_texts`` from the stock textures below ``root_dir``.

    Generation takes seconds, so an existing valid file is kept: its versioned name identifies the recipe.
    Synthesized VTFs are also cached under :func:`synthesized_texture_cache_dir` (a writable per-user
    directory via ``core.app_paths.user_cache_dir``) so installed/frozen Windows builds never write
    caches into read-only program directories and repeat installs across game directories are instant.
    Folders without the stock textures (e.g. a pakfile staging folder) are skipped; the packer finds
    the game's copy.
    """

    from concurrent.futures import ThreadPoolExecutor
    import os
    from threading import Lock

    from .material_catalog import MaterialCatalog, MaterialCatalogError

    used_albedos = {
        normalize_texture_name(params.get(key, ""))
        for text in vmt_texts
        for params in (vmt_parameters(text),)
        for key in ("$basetexture", "$basetexture2")
        if params.get(key)
    }
    used_ssbumps = {
        normalize_texture_name(params.get(key, ""))
        for text in vmt_texts
        for params in (vmt_parameters(text),)
        for key in ("$bumpmap", "$bumpmap2")
        if params.get(key)
    }
    written: list[Path] = []
    catalog: MaterialCatalog | None = None
    catalog_lock = Lock()
    cache_root = synthesized_texture_cache_dir() if cache_dir is None else Path(cache_dir)
    computed_albedo_rgb: dict[str, object] = {}

    def _ensure_catalog() -> MaterialCatalog | None:
        nonlocal catalog
        if catalog is None:
            try:
                catalog = MaterialCatalog(source_game_dir if source_game_dir is not None else root_dir)
            except MaterialCatalogError:
                return None
        return catalog

    def _thread_safe_read_file(path: str) -> bytes | None:
        cat = _ensure_catalog()
        if cat is None:
            return None
        with catalog_lock:
            return cat.read_file(path)

    def _read_recipe_sources(recipe) -> tuple[bytes, bytes | None] | None:
        src = _thread_safe_read_file(f"materials/{recipe.source}.vtf")
        if src is None:
            return None
        det = _thread_safe_read_file(f"materials/{recipe.detail_source}.vtf") if recipe.detail_source else None
        if recipe.detail_source is not None and det is None:
            return None
        return src, det

    def _resolve_cache_or_miss(name: str, recipe) -> tuple[Path | None, bytes | None]:
        loaded = _read_recipe_sources(recipe)
        if loaded is None:
            return None, None
        source_bytes, detail_bytes = loaded
        cache_file = cache_root / synthesized_cache_filename(name, recipe, source_bytes, detail_bytes)
        if cache_file.is_file():
            try:
                cached = cache_file.read_bytes()
                if _is_valid_vtf_bytes(cached):
                    return cache_file, cached
            except OSError:
                pass
        return cache_file, None

    def _save_cache_best_effort(cache_file: Path, vtf_bytes: bytes) -> None:
        try:
            _write_if_changed(cache_file, vtf_bytes, "synthesized_vtf_cache_write_failed")
        except CompileRequestError:
            pass

    albedo_names = sorted(used_albedos & set(SYNTHESIZED_TEXTURES))
    albedo_pending: list[tuple[str, Path, Path]] = []
    albedo_ready: dict[str, Path] = {}
    for name in albedo_names:
        target = root_dir / "materials" / f"{name}.vtf"
        if _is_valid_vtf_file(target):
            albedo_ready[name] = target
            continue
        if _ensure_catalog() is None:
            break
        recipe = SYNTHESIZED_TEXTURES[name]
        cache_file, cached = _resolve_cache_or_miss(name, recipe)
        if cache_file is None:
            continue
        if cached is not None:
            _write_if_changed(target, cached, "custom_terrain_vtf_write_failed")
            albedo_ready[name] = target
        else:
            albedo_pending.append((name, target, cache_file))

    def _build_one_albedo(item: tuple[str, Path, Path]) -> tuple[str, Path, Path, bytes | None]:
        _name, _target, _cache_file = item
        rgb = synthesize_texture_rgb(_name, _thread_safe_read_file)
        if rgb is None:
            return _name, _target, _cache_file, None
        computed_albedo_rgb[_name] = rgb
        return _name, _target, _cache_file, encode_vtf_dxt1_mipmapped(rgb)

    if len(albedo_pending) >= 2:
        workers = min(4, len(albedo_pending), os.cpu_count() or 1)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            albedo_results = list(pool.map(_build_one_albedo, albedo_pending))
    else:
        albedo_results = [_build_one_albedo(item) for item in albedo_pending]

    for name, target, cache_file, vtf_bytes in albedo_results:
        if vtf_bytes is None:
            continue
        _save_cache_best_effort(cache_file, vtf_bytes)
        _write_if_changed(target, vtf_bytes, "custom_terrain_vtf_write_failed")
        albedo_ready[name] = target

    for name in albedo_names:
        if name in albedo_ready:
            written.append(albedo_ready[name])

    ssbump_names = sorted(used_ssbumps & set(SYNTHESIZED_SSBUMP_TO_ALBEDO))
    ssbump_pending: list[tuple[str, str, SynthesizedTexture, Path, Path]] = []
    ssbump_ready: dict[str, Path] = {}
    for ssbump_name in ssbump_names:
        target = root_dir / "materials" / f"{ssbump_name}.vtf"
        if _is_valid_vtf_file(target):
            ssbump_ready[ssbump_name] = target
            continue
        if _ensure_catalog() is None:
            break
        albedo_name = SYNTHESIZED_SSBUMP_TO_ALBEDO[ssbump_name]
        recipe = SYNTHESIZED_TEXTURES[albedo_name]
        cache_file, cached = _resolve_cache_or_miss(ssbump_name, recipe)
        if cache_file is None:
            continue
        if cached is not None:
            _write_if_changed(target, cached, "custom_terrain_vtf_write_failed")
            ssbump_ready[ssbump_name] = target
        else:
            ssbump_pending.append((ssbump_name, albedo_name, recipe, target, cache_file))

    def _build_one_ssbump(
        item: tuple[str, str, SynthesizedTexture, Path, Path],
    ) -> tuple[str, Path, Path, bytes | None]:
        _ss, _alb, _rec, _target, _cache_file = item
        cached_rgb = computed_albedo_rgb.get(_alb)
        ss_rgb = (
            compute_ssbump_from_albedo(cached_rgb, strength=_rec.ssbump_strength)
            if cached_rgb is not None
            else synthesize_ssbump_rgb(_ss, _thread_safe_read_file)
        )
        vtf = None if ss_rgb is None else encode_vtf_dxt1_mipmapped(ss_rgb, flags=VTF_SSBUMP_FLAGS)
        return _ss, _target, _cache_file, vtf

    if len(ssbump_pending) >= 2:
        workers = min(4, len(ssbump_pending), os.cpu_count() or 1)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            ssbump_results = list(pool.map(_build_one_ssbump, ssbump_pending))
    else:
        ssbump_results = [_build_one_ssbump(item) for item in ssbump_pending]

    for ssbump_name, target, cache_file, vtf_bytes in ssbump_results:
        if vtf_bytes is None:
            continue
        _save_cache_best_effort(cache_file, vtf_bytes)
        _write_if_changed(target, vtf_bytes, "custom_terrain_vtf_write_failed")
        ssbump_ready[ssbump_name] = target

    for ssbump_name in ssbump_names:
        if ssbump_name in ssbump_ready:
            written.append(ssbump_ready[ssbump_name])
    return written


def install_custom_terrain_materials(
    root_dir: Path,
    vmf_text: str | None = None,
    *,
    cache_dir: Path | None = None,
    source_game_dir: Path | None = None,
) -> tuple[Path, ...]:
    """Write referenced custom terrain VMTs and their textures atomically under ``<root_dir>/materials/``.

    If ``vmf_text`` is ``None``, all registered custom terrain materials are written.
    Existing files with identical content are left untouched.
    """

    if vmf_text is None:
        merged = _all_custom_materials()
        names = sorted(merged)
    else:
        names = referenced_custom_terrain_materials(vmf_text)
        merged = _all_custom_materials()
    written: list[Path] = []
    for name in names:
        target = Path(root_dir) / "materials" / f"{name}.vmt"
        _write_if_changed(target, merged[name].encode("utf-8"), "custom_terrain_vmt_write_failed")
        written.append(target)
        if name == COMBINED_DETAIL_MATERIAL:
            vtf_target = target.with_suffix(".vtf")
            stock_bytes: bytes | None = None
            try:
                from .material_catalog import MaterialCatalog, MaterialCatalogError

                cat = MaterialCatalog(source_game_dir if source_game_dir is not None else Path(root_dir))
                stock_bytes = cat.read_file("materials/detail/detailsprites.vtf")
            except MaterialCatalogError:
                stock_bytes = None
            if stock_bytes is not None:
                if not _is_valid_vtf_file(vtf_target):
                    vtf_bytes = build_combined_detail_sprites_vtf_bytes(stock_bytes)
                    _write_if_changed(vtf_target, vtf_bytes, "custom_terrain_vtf_write_failed")
                written.append(vtf_target)
            continue
        vtf_data = custom_terrain_vtf_bytes(name)
        if vtf_data is not None:
            vtf_target = target.with_suffix(".vtf")
            _write_if_changed(vtf_target, vtf_data, "custom_terrain_vtf_write_failed")
            written.append(vtf_target)
        # Also write any dynamically registered texture referenced by this VMT.
        params = vmt_parameters(merged[name])
        for key in _CUSTOM_VMT_TEXTURE_KEYS:
            tex_ref = params.get(key)
            if not tex_ref:
                continue
            norm_ref = normalize_texture_name(tex_ref)
            if not norm_ref or norm_ref == name or norm_ref == "env_cubemap":
                continue
            ref_data = custom_terrain_vtf_bytes(norm_ref)
            if ref_data is not None:
                ref_target = Path(root_dir) / "materials" / f"{norm_ref}.vtf"
                _write_if_changed(ref_target, ref_data, "custom_terrain_vtf_write_failed")
                written.append(ref_target)
    written.extend(
        _install_synthesized_textures(
            Path(root_dir),
            [merged[name] for name in names],
            cache_dir=cache_dir,
            source_game_dir=source_game_dir,
        )
    )
    return tuple(written)


__all__ = [
    "CLIFF_BASETEXTURE",
    "CLIFF_BASETEXTURE2",
    "CLIFF_BASETEXTURE_SIZE_PX",
    "CLIFF_BASETEXTURE2_SIZE_PX",
    "COUNTRY_DIRT_TRACK_MATERIAL",
    "CUSTOM_TERRAIN_MATERIALS",
    "DEFAULT_BLEND_MODULATE_TEXTURE",
    "DIRT_BASETEXTURE",
    "DIRT_BASETEXTURE2",
    "EMPIRES_VALID_SURFACEPROPS",
    "GRASS_FAMILY_REPEAT_HU",
    "GRASS_FAMILY_SCALE",
    "LEGACY_STOCK_SKYBOX_MATERIAL",
    "ORIGINAL_CLIFF_GRASS_MATERIAL",
    "SNOW_BLEND_MODULATE_TEXTURE",
    "SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL",
    "SEAMLESS_ALPINE_SNOW_ROCK_SKYBOX_MATERIAL",
    "SEAMLESS_CLIFF_GRASS_MATERIAL",
    "SEAMLESS_CLIFF_GRASS_SCALE",
    "SEAMLESS_CLIFF_GRASS_SKYBOX_MATERIAL",
    "SEAMLESS_CLIFF_REPEAT_HU",
    "SEAMLESS_COAST_ROCK_GRASS_MATERIAL",
    "SEAMLESS_COAST_ROCK_GRASS_SKYBOX_MATERIAL",
    "SEAMLESS_DIRT_GRASS_MATERIAL",
    "SEAMLESS_MESA_CLIFF_DIRT_MATERIAL",
    "SEAMLESS_MESA_CLIFF_DIRT_SKYBOX_MATERIAL",
    "SEAMLESS_SKYBOX_3D_SCALE",
    "SKYBOX_3D_SCALE",
    "build_seamless_wrapper_vmt",
    "build_skybox_3d_wrapper_vmt",
    "custom_terrain_vmt_text",
    "custom_terrain_vtf_bytes",
    "install_custom_terrain_materials",
    "referenced_custom_terrain_materials",
    "register_dynamic_terrain_material",
    "register_dynamic_terrain_vtf",
    "resolve_nodetail_terrain_material",
    "resolve_seamless_material",
    "resolve_skybox_3d_material",
    "sanitize_surfaceprop",
    "seamless_alpine_snow_rock_skybox_vmt_text",
    "seamless_cliff_grass_skybox_vmt_text",
    "seamless_cliff_grass_vmt_text",
    "seamless_coast_rock_grass_skybox_vmt_text",
    "seamless_dirt_grass_vmt_text",
    "seamless_mesa_cliff_dirt_skybox_vmt_text",
]
