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

from .compiler.errors import CompileRequestError
from .material_catalog import vmt_parameters, vmt_shader
from .texture_synthesis import (
    ALPINE_ROAD_TEXTURE,
    ALPINE_ROCK_TEXTURE,
    ALPINE_SNOW_TEXTURE,
    CANYON_ROCK_TEXTURE,
    COAST_ROCK_TEXTURE,
    COAST_SAND_TEXTURE,
    EARTH_TEXTURE,
    GRASS_TEXTURE,
    MESA_CLIFF_TEXTURE,
    MESA_FLOOR_TEXTURE,
    MESA_ROAD_TEXTURE,
    SYNTHESIZED_TEXTURES,
    encode_vtf_dxt1_mipmapped,
    synthesize_texture_rgb,
    synthesized_cache_filename,
    synthesized_texture_cache_dir,
)
from .procedural_textures import (
    COUNTRY_DIRT_TRACK_MATERIAL,
    country_dirt_track_vmt_text,
    country_dirt_track_vtf_bytes,
)

if TYPE_CHECKING:
    from .material_catalog import MaterialCatalog

ORIGINAL_CLIFF_GRASS_MATERIAL = "generic/l01/blend_rocklayered01grass_01"
LEGACY_STOCK_SKYBOX_MATERIAL = "generic/l01/blend_rocklayered01grass_01skybox"
SEAMLESS_CLIFF_GRASS_MATERIAL = "terrain_generator/blend_rocklayered01grass_01_seamless"
SEAMLESS_CLIFF_GRASS_SKYBOX_MATERIAL = "terrain_generator/blend_rocklayered01grass_01_skybox3d"
SEAMLESS_DIRT_GRASS_MATERIAL = "terrain_generator/blend_dirt01grass_01_seamless"
SEAMLESS_COAST_ROCK_GRASS_MATERIAL = "terrain_generator/blend_coast_rock_grass_seamless"
SEAMLESS_COAST_ROCK_GRASS_SKYBOX_MATERIAL = "terrain_generator/blend_coast_rock_grass_skybox3d"
SEAMLESS_COAST_SAND_GRASS_MATERIAL = "terrain_generator/blend_coast_sand_grass_seamless"
SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL = "terrain_generator/blend_alpine_snow_rock_seamless"
SEAMLESS_ALPINE_SNOW_ROCK_SKYBOX_MATERIAL = "terrain_generator/blend_alpine_snow_rock_skybox3d"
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


def seamless_cliff_grass_vmt_text() -> str:
    """Return the Source-2013-safe ``$seamless_scale`` WorldVertexTransition VMT."""

    return (
        '"WorldVertexTransition"\n'
        "{\n"
        f'\t"$basetexture" "{GRASS_TEXTURE}"\n'
        f'\t"$basetexture2" "{CANYON_ROCK_TEXTURE}"\n'
        f'\t"$seamless_scale" "{GRASS_FAMILY_SCALE:.8f}"\n'
        '\t"%detailtype" "tropicvendetta_grass01"\n'
        '\t"$surfaceprop" "grass"\n'
        '\t"$surfaceprop2" "boulder"\n'
        '\t"%tooltexture" "Generic/L01/L01_grass_01"\n'
        '\t"%keywords" "empires"\n'
        "}\n"
    )


def seamless_dirt_grass_vmt_text() -> str:
    """Return a shader-matched ``$seamless_scale`` grass/dirt VMT for base aprons & road beds.

    Shares the exact ``$basetexture``, ``$seamless_scale``, and shader flags (no ``$bumpmap``/``$detail``)
    with ``seamless_cliff_grass_vmt_text()`` so flat grass tile boundaries have zero lighting seam.
    """

    return (
        '"WorldVertexTransition"\n'
        "{\n"
        f'\t"$basetexture" "{GRASS_TEXTURE}"\n'
        f'\t"$basetexture2" "{EARTH_TEXTURE}"\n'
        f'\t"$seamless_scale" "{GRASS_FAMILY_SCALE:.8f}"\n'
        '\t"%detailtype" "tropicvendetta_grass01"\n'
        '\t"$surfaceprop" "grass"\n'
        '\t"$surfaceprop2" "dirt"\n'
        '\t"%tooltexture" "Generic/L01/L01_grass_01"\n'
        '\t"%keywords" "empires"\n'
        "}\n"
    )


def seamless_coast_rock_grass_vmt_text() -> str:
    """Seamless coastal lush-grass (alpha 0) to grey coastal cliff rock (alpha 1) blend."""

    return (
        '"WorldVertexTransition"\n'
        "{\n"
        f'\t"$basetexture" "{GRASS_TEXTURE}"\n'
        f'\t"$basetexture2" "{COAST_ROCK_TEXTURE}"\n'
        f'\t"$seamless_scale" "{GRASS_FAMILY_SCALE:.8f}"\n'
        '\t"%detailtype" "tropicvendetta_grass01"\n'
        '\t"$surfaceprop" "grass"\n'
        '\t"$surfaceprop2" "boulder"\n'
        '\t"%tooltexture" "Generic/L01/L01_grass_01"\n'
        '\t"%keywords" "empires"\n'
        "}\n"
    )


def seamless_coast_sand_grass_vmt_text() -> str:
    """Seamless coastal lush-grass (alpha 0) to golden beach sand (alpha 1) blend.

    Shares the exact ``$basetexture`` (``isle_hilltopgrass01``) and ``$seamless_scale``
    with :func:`seamless_coast_rock_grass_vmt_text` so beach tiles blend invisibly into
    inland hills with zero hard tile edges.
    """

    return (
        '"WorldVertexTransition"\n'
        "{\n"
        f'\t"$basetexture" "{GRASS_TEXTURE}"\n'
        f'\t"$basetexture2" "{COAST_SAND_TEXTURE}"\n'
        f'\t"$seamless_scale" "{GRASS_FAMILY_SCALE:.8f}"\n'
        '\t"%detailtype" "tropicvendetta_grass01"\n'
        '\t"$surfaceprop" "grass"\n'
        '\t"$surfaceprop2" "sand"\n'
        '\t"%tooltexture" "Generic/L01/L01_grass_01"\n'
        '\t"%keywords" "empires"\n'
        "}\n"
    )


def seamless_alpine_snow_rock_vmt_text() -> str:
    """Seamless alpine snow (alpha 0) to dark alpine granite rock (alpha 1) blend."""

    return (
        '"WorldVertexTransition"\n'
        "{\n"
        f'\t"$basetexture" "{ALPINE_SNOW_TEXTURE}"\n'
        f'\t"$basetexture2" "{ALPINE_ROCK_TEXTURE}"\n'
        f'\t"$seamless_scale" "{GRASS_FAMILY_SCALE:.8f}"\n'
        '\t"%detailtype" "auto_grass_profile"\n'
        '\t"$surfaceprop" "snow"\n'
        '\t"$surfaceprop2" "boulder"\n'
        '\t"%keywords" "empires"\n'
        "}\n"
    )


def seamless_alpine_snow_road_vmt_text() -> str:
    """Seamless alpine snow (alpha 0) to packed frozen road gravel (alpha 1) for base aprons."""

    return (
        '"WorldVertexTransition"\n'
        "{\n"
        f'\t"$basetexture" "{ALPINE_SNOW_TEXTURE}"\n'
        f'\t"$basetexture2" "{ALPINE_ROAD_TEXTURE}"\n'
        f'\t"$seamless_scale" "{GRASS_FAMILY_SCALE:.8f}"\n'
        '\t"%detailtype" "auto_grass_profile"\n'
        '\t"$surfaceprop" "snow"\n'
        '\t"$surfaceprop2" "gravel"\n'
        '\t"%keywords" "empires"\n'
        "}\n"
    )


def seamless_mesa_cliff_dirt_vmt_text() -> str:
    """Seamless warm Colorado desert floor (alpha 0) to red sandstone cliff rock (alpha 1) blend."""

    return (
        '"WorldVertexTransition"\n'
        "{\n"
        f'\t"$basetexture" "{MESA_FLOOR_TEXTURE}"\n'
        f'\t"$basetexture2" "{MESA_CLIFF_TEXTURE}"\n'
        f'\t"$seamless_scale" "{GRASS_FAMILY_SCALE:.8f}"\n'
        '\t"%detailtype" "auto_mesa_scrub"\n'
        '\t"$surfaceprop" "dirt"\n'
        '\t"$surfaceprop2" "boulder"\n'
        '\t"%keywords" "empires"\n'
        "}\n"
    )


def seamless_mesa_dirt_road_vmt_text() -> str:
    """Seamless Colorado desert floor (alpha 0) to packed earth trail (alpha 1) for base aprons & roads."""

    return (
        '"WorldVertexTransition"\n'
        "{\n"
        f'\t"$basetexture" "{MESA_FLOOR_TEXTURE}"\n'
        f'\t"$basetexture2" "{MESA_ROAD_TEXTURE}"\n'
        f'\t"$seamless_scale" "{GRASS_FAMILY_SCALE:.8f}"\n'
        '\t"%detailtype" "auto_mesa_scrub"\n'
        '\t"$surfaceprop" "dirt"\n'
        '\t"$surfaceprop2" "dirt"\n'
        '\t"%keywords" "empires"\n'
        "}\n"
    )


def seamless_cliff_grass_skybox_vmt_text() -> str:
    """Shader-identical 1:16 3D-skybox twin of :func:`seamless_cliff_grass_vmt_text`.

    Uses the exact same ``$basetexture``, ``$basetexture2``, and Source-2013 ``$seamless_scale``
    triplanar shader (scaled by 16x for 1:16 skybox coordinates) without ``%detailtype``,
    ``$bumpmap``, or ``WorldVertexTransition_HDR_DX9`` ``detail/detailhdr`` wash-out, so the
    3D skybox mountains match the main canyon walls seamlessly in color, scale, and lighting.
    """

    return (
        '"WorldVertexTransition"\n'
        "{\n"
        f'\t"$basetexture" "{GRASS_TEXTURE}"\n'
        f'\t"$basetexture2" "{CANYON_ROCK_TEXTURE}"\n'
        f'\t"$seamless_scale" "{SEAMLESS_SKYBOX_3D_SCALE:.8f}"\n'
        '\t"$surfaceprop" "grass"\n'
        '\t"$surfaceprop2" "boulder"\n'
        '\t"%tooltexture" "Generic/L01/L01_grass_01"\n'
        '\t"%keywords" "empires"\n'
        "}\n"
    )


def seamless_coast_rock_grass_skybox_vmt_text() -> str:
    """Shader-identical 1:16 3D-skybox twin of :func:`seamless_coast_rock_grass_vmt_text`."""

    return (
        '"WorldVertexTransition"\n'
        "{\n"
        f'\t"$basetexture" "{GRASS_TEXTURE}"\n'
        f'\t"$basetexture2" "{COAST_ROCK_TEXTURE}"\n'
        f'\t"$seamless_scale" "{SEAMLESS_SKYBOX_3D_SCALE:.8f}"\n'
        '\t"$surfaceprop" "grass"\n'
        '\t"$surfaceprop2" "boulder"\n'
        '\t"%tooltexture" "Generic/L01/L01_grass_01"\n'
        '\t"%keywords" "empires"\n'
        "}\n"
    )


def seamless_alpine_snow_rock_skybox_vmt_text() -> str:
    """Shader-identical 1:16 3D-skybox twin of :func:`seamless_alpine_snow_rock_vmt_text`."""

    return (
        '"WorldVertexTransition"\n'
        "{\n"
        f'\t"$basetexture" "{ALPINE_SNOW_TEXTURE}"\n'
        f'\t"$basetexture2" "{ALPINE_ROCK_TEXTURE}"\n'
        f'\t"$seamless_scale" "{SEAMLESS_SKYBOX_3D_SCALE:.8f}"\n'
        '\t"$surfaceprop" "snow"\n'
        '\t"$surfaceprop2" "boulder"\n'
        '\t"%keywords" "empires"\n'
        "}\n"
    )


def seamless_mesa_cliff_dirt_skybox_vmt_text() -> str:
    """Shader-identical 1:16 3D-skybox twin of :func:`seamless_mesa_cliff_dirt_vmt_text`."""

    return (
        '"WorldVertexTransition"\n'
        "{\n"
        f'\t"$basetexture" "{MESA_FLOOR_TEXTURE}"\n'
        f'\t"$basetexture2" "{MESA_CLIFF_TEXTURE}"\n'
        f'\t"$seamless_scale" "{SEAMLESS_SKYBOX_3D_SCALE:.8f}"\n'
        '\t"$surfaceprop" "dirt"\n'
        '\t"$surfaceprop2" "boulder"\n'
        '\t"%keywords" "empires"\n'
        "}\n"
    )


CUSTOM_TERRAIN_MATERIALS: dict[str, str] = {
    SEAMLESS_CLIFF_GRASS_MATERIAL: seamless_cliff_grass_vmt_text(),
    SEAMLESS_CLIFF_GRASS_SKYBOX_MATERIAL: seamless_cliff_grass_skybox_vmt_text(),
    SEAMLESS_DIRT_GRASS_MATERIAL: seamless_dirt_grass_vmt_text(),
    SEAMLESS_COAST_ROCK_GRASS_MATERIAL: seamless_coast_rock_grass_vmt_text(),
    SEAMLESS_COAST_ROCK_GRASS_SKYBOX_MATERIAL: seamless_coast_rock_grass_skybox_vmt_text(),
    SEAMLESS_COAST_SAND_GRASS_MATERIAL: seamless_coast_sand_grass_vmt_text(),
    SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL: seamless_alpine_snow_rock_vmt_text(),
    SEAMLESS_ALPINE_SNOW_ROCK_SKYBOX_MATERIAL: seamless_alpine_snow_rock_skybox_vmt_text(),
    SEAMLESS_ALPINE_SNOW_ROAD_MATERIAL: seamless_alpine_snow_road_vmt_text(),
    SEAMLESS_MESA_CLIFF_DIRT_MATERIAL: seamless_mesa_cliff_dirt_vmt_text(),
    SEAMLESS_MESA_CLIFF_DIRT_SKYBOX_MATERIAL: seamless_mesa_cliff_dirt_skybox_vmt_text(),
    SEAMLESS_MESA_DIRT_ROAD_MATERIAL: seamless_mesa_dirt_road_vmt_text(),
    COUNTRY_DIRT_TRACK_MATERIAL: country_dirt_track_vmt_text(),
}

_CUSTOM_TERRAIN_VTFS = {
    COUNTRY_DIRT_TRACK_MATERIAL: country_dirt_track_vtf_bytes,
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

# Deterministic runtime-registered wrapper VMTs for arbitrary user-selected materials.
_DYNAMIC_TERRAIN_MATERIALS: dict[str, str] = {}
_DYNAMIC_SOURCE_ORIGIN: dict[str, str] = {}


def _all_custom_materials() -> dict[str, str]:
    merged = dict(CUSTOM_TERRAIN_MATERIALS)
    merged.update(_DYNAMIC_TERRAIN_MATERIALS)
    return merged


def _slug(name: str) -> str:
    leaf = name.rsplit("/", 1)[-1]
    clean = re.sub(r"[^a-z0-9_]+", "_", leaf.lower()).strip("_")
    return clean[:28] or "mat"


def build_seamless_wrapper_vmt(source_vmt_text: str, *, repeat_hu: float = SEAMLESS_CLIFF_REPEAT_HU) -> str:
    """Wrap any WorldVertexTransition/LightmappedGeneric VMT with Source-2013-safe ``$seamless_scale``."""

    repeat = float(repeat_hu)
    if not math.isfinite(repeat) or repeat <= 0.0:
        raise ValueError("repeat_hu must be finite and > 0")
    shader = vmt_shader(source_vmt_text) or "WorldVertexTransition"
    params = vmt_parameters(source_vmt_text)
    base1 = params.get("$basetexture")
    if not base1:
        raise ValueError("source VMT has no $basetexture")
    scale = 1.0 / repeat
    lines = [f'"{shader}"', "{", f'\t"$basetexture" "{base1}"']
    if "$basetexture2" in params:
        lines.append(f'\t"$basetexture2" "{params["$basetexture2"]}"')
    lines.append(f'\t"$seamless_scale" "{scale:.8f}"')
    has_detail = "%detailtype" in params
    for key in ("%detailtype", "$surfaceprop", "$surfaceprop2", "%tooltexture", "%keywords"):
        if key in params:
            lines.append(f'\t"{key}" "{params[key]}"')
    if not has_detail and params.get("$surfaceprop", "").strip().lower() == "grass":
        lines.append('\t"%detailtype" "tropicvendetta_grass01"')
    if "%keywords" not in params:
        lines.append('\t"%keywords" "empires"')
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
    base1 = params.get("$basetexture")
    if not base1:
        raise ValueError("source VMT has no $basetexture")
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
    if "$basetexture2" in params:
        lines.append(f'\t"$basetexture2" "{params["$basetexture2"]}"')
    lines.append(f'\t"$seamless_scale" "{sky_seamless_scale:.8f}"')
    for key in ("$surfaceprop", "$surfaceprop2", "%tooltexture", "%keywords"):
        if key in params:
            lines.append(f'\t"{key}" "{params[key]}"')
    if "%keywords" not in params:
        lines.append('\t"%keywords" "empires"')
    lines.append("}")
    return "\n".join(lines) + "\n"


def register_dynamic_terrain_material(material_name: str, vmt_text: str) -> str:
    """Register a generated wrapper VMT so preview, compile, and pakfile packing find it."""

    key = _normalize_material(material_name)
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

    key = _normalize_material(material)
    if not key:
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

    raw_key = _normalize_material(material)
    if not raw_key:
        return raw_key
    # Keep custom repeat scale if caller passed a dynamic seamless wrapper (`terrain_generator/s_*`).
    dynamic_vmt = _DYNAMIC_TERRAIN_MATERIALS.get(raw_key)
    origin_key = _DYNAMIC_SOURCE_ORIGIN.get(raw_key, raw_key)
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


def _normalize_material(name: str) -> str:
    clean = name.strip().replace("\\", "/").lower().lstrip("/")
    if clean.startswith("materials/"):
        clean = clean[len("materials/") :]
    if clean.endswith(".vmt"):
        clean = clean[:-4]
    return clean


def custom_terrain_vmt_text(material_name: str) -> str | None:
    """Return generated VMT contents for ``material_name``, or ``None`` if not a custom terrain material."""

    return _all_custom_materials().get(_normalize_material(material_name))


def custom_terrain_vtf_bytes(texture_name: str) -> bytes | None:
    """Return generated VTF bytes for a procedural custom texture, or ``None``."""

    key = _normalize_material(texture_name)
    if key.endswith(".vtf"):
        key = key[:-4]
    provider = _CUSTOM_TERRAIN_VTFS.get(key)
    return None if provider is None else provider()


def referenced_custom_terrain_materials(vmf_text: str) -> tuple[str, ...]:
    """Return sorted custom terrain material names referenced inside ``vmf_text``."""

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


def _install_synthesized_textures(
    root_dir: Path,
    vmt_texts: list[str],
    *,
    cache_dir: Path | None = None,
    source_game_dir: Path | None = None,
) -> list[Path]:
    """Generate the textures used by ``vmt_texts`` from the stock textures below ``root_dir``.

    Generation takes seconds, so an existing file is kept: its versioned name identifies the recipe.
    Synthesized VTFs are also cached under :func:`synthesized_texture_cache_dir` (a writable per-user
    directory via ``core.app_paths.user_cache_dir``) so installed/frozen Windows builds never write
    caches into read-only program directories and repeat installs across game directories are instant.
    Folders without the stock textures (e.g. a pakfile staging folder) are skipped; the packer finds
    the game's copy.
    """

    from .material_catalog import MaterialCatalog, MaterialCatalogError

    used = {params.get(key, "") for text in vmt_texts for params in (vmt_parameters(text),) for key in ("$basetexture", "$basetexture2")}
    written: list[Path] = []
    catalog: MaterialCatalog | None = None
    cache_root = synthesized_texture_cache_dir() if cache_dir is None else Path(cache_dir)
    for name in sorted(used & set(SYNTHESIZED_TEXTURES)):
        target = root_dir / "materials" / f"{name}.vtf"
        if not target.is_file():
            if catalog is None:
                try:
                    catalog = MaterialCatalog(source_game_dir if source_game_dir is not None else root_dir)
                except MaterialCatalogError:
                    break
            recipe = SYNTHESIZED_TEXTURES[name]
            source_bytes = catalog.read_file(f"materials/{recipe.source}.vtf")
            if source_bytes is None:
                continue
            detail_bytes: bytes | None = None
            if recipe.detail_source is not None:
                detail_bytes = catalog.read_file(f"materials/{recipe.detail_source}.vtf")
                if detail_bytes is None:
                    continue
            cache_file = cache_root / synthesized_cache_filename(name, recipe, source_bytes, detail_bytes)
            vtf_bytes: bytes | None = None
            if cache_file.is_file():
                try:
                    vtf_bytes = cache_file.read_bytes()
                except OSError:
                    vtf_bytes = None
            if vtf_bytes is None:
                rgb = synthesize_texture_rgb(name, catalog.read_file)
                if rgb is None:
                    continue
                vtf_bytes = encode_vtf_dxt1_mipmapped(rgb)
                try:
                    _write_if_changed(cache_file, vtf_bytes, "synthesized_vtf_cache_write_failed")
                except CompileRequestError:
                    pass
            _write_if_changed(target, vtf_bytes, "custom_terrain_vtf_write_failed")
        written.append(target)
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

    merged = _all_custom_materials()
    names = sorted(merged) if vmf_text is None else referenced_custom_terrain_materials(vmf_text)
    written: list[Path] = []
    for name in names:
        target = Path(root_dir) / "materials" / f"{name}.vmt"
        _write_if_changed(target, merged[name].encode("utf-8"), "custom_terrain_vmt_write_failed")
        written.append(target)
        vtf_provider = _CUSTOM_TERRAIN_VTFS.get(name)
        if vtf_provider is not None:
            vtf_target = target.with_suffix(".vtf")
            _write_if_changed(vtf_target, vtf_provider(), "custom_terrain_vtf_write_failed")
            written.append(vtf_target)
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
    "DIRT_BASETEXTURE",
    "DIRT_BASETEXTURE2",
    "GRASS_FAMILY_REPEAT_HU",
    "GRASS_FAMILY_SCALE",
    "LEGACY_STOCK_SKYBOX_MATERIAL",
    "ORIGINAL_CLIFF_GRASS_MATERIAL",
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
    "resolve_seamless_material",
    "resolve_skybox_3d_material",
    "seamless_alpine_snow_rock_skybox_vmt_text",
    "seamless_cliff_grass_skybox_vmt_text",
    "seamless_cliff_grass_vmt_text",
    "seamless_coast_rock_grass_skybox_vmt_text",
    "seamless_dirt_grass_vmt_text",
    "seamless_mesa_cliff_dirt_skybox_vmt_text",
]
