"""Generated Source-2013-compatible custom terrain materials (e.g. ``$seamless_scale`` blends).

The stock ``generic/l01/blend_rocklayered01grass_01`` VMT in ``materials_legacy_dir.vpk`` uses
planar UVs with normal ``$bumpmap``/``$bumpmap2`` (no ``$ssbump``) and ``$detail``, causing steep
main-map canyon cliffs to stretch vertically.

Our generated ``terrain_generator/blend_rocklayered01grass_01_seamless`` VMT references the exact
same official VPK VTF textures (so zero VTFs need to be duplicated into the BSP pakfile):
- ``$basetexture``  ``johnshandy/world/isle_hilltopgrass01`` (2048x2048 DXT1 in ``materials_legacy_dir.vpk``)
- ``$basetexture2`` ``generic/l04/l04_cliff_a01`` (1024x1024 DXT1 in ``materials_legacy_dir.vpk``)

Scale calculation: ``isle_hilltopgrass01`` is 2048x2048 (native 0.25 HU/texel = 512 HU/repeat),
and using ``512 HU/repeat`` (``$seamless_scale = 1 / 512 = 0.001953125``) keeps flat grass at its
exact native 0.25 texel density while doubling the cliff repeat size from 256 HU to 512 HU
(4x fewer tiles per area on tall canyon walls, avoiding "wallpaper" tiling without introducing a
material seam between floor and cliff tiles).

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

if TYPE_CHECKING:
    from .material_catalog import MaterialCatalog

ORIGINAL_CLIFF_GRASS_MATERIAL = "generic/l01/blend_rocklayered01grass_01"
SEAMLESS_CLIFF_GRASS_MATERIAL = "terrain_generator/blend_rocklayered01grass_01_seamless"
SEAMLESS_DIRT_GRASS_MATERIAL = "terrain_generator/blend_dirt01grass_01_seamless"
SEAMLESS_COAST_ROCK_GRASS_MATERIAL = "terrain_generator/blend_coast_rock_grass_seamless"
SEAMLESS_COAST_SAND_GRASS_MATERIAL = "terrain_generator/blend_coast_sand_grass_seamless"
SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL = "terrain_generator/blend_alpine_snow_rock_seamless"
SEAMLESS_ALPINE_SNOW_ROAD_MATERIAL = "terrain_generator/blend_alpine_snow_road_seamless"
SEAMLESS_MESA_CLIFF_DIRT_MATERIAL = "terrain_generator/blend_mesa_cliff_dirt_seamless"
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
SEAMLESS_CLIFF_REPEAT_HU = 512.0  # 0.25 HU/texel on 2048 grass; 4x fewer cliff repeats on tall walls
SEAMLESS_CLIFF_GRASS_SCALE = 1.0 / SEAMLESS_CLIFF_REPEAT_HU  # 0.001953125


def seamless_cliff_grass_vmt_text() -> str:
    """Return the Source-2013-safe ``$seamless_scale`` WorldVertexTransition VMT."""

    return (
        '"WorldVertexTransition"\n'
        "{\n"
        f'\t"$basetexture" "{CLIFF_BASETEXTURE}"\n'
        f'\t"$basetexture2" "{CLIFF_BASETEXTURE2}"\n'
        f'\t"$seamless_scale" "{SEAMLESS_CLIFF_GRASS_SCALE:.8f}"\n'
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
        f'\t"$basetexture" "{DIRT_BASETEXTURE}"\n'
        f'\t"$basetexture2" "{DIRT_BASETEXTURE2}"\n'
        f'\t"$seamless_scale" "{SEAMLESS_CLIFF_GRASS_SCALE:.8f}"\n'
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
        f'\t"$basetexture" "{CLIFF_BASETEXTURE}"\n'
        f'\t"$basetexture2" "{COAST_ROCK_BASETEXTURE2}"\n'
        f'\t"$seamless_scale" "{SEAMLESS_CLIFF_GRASS_SCALE:.8f}"\n'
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
        f'\t"$basetexture" "{CLIFF_BASETEXTURE}"\n'
        f'\t"$basetexture2" "{COAST_SAND_BASETEXTURE2}"\n'
        f'\t"$seamless_scale" "{SEAMLESS_CLIFF_GRASS_SCALE:.8f}"\n'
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
        f'\t"$basetexture" "{ALPINE_SNOW_BASETEXTURE}"\n'
        f'\t"$basetexture2" "{ALPINE_ROCK_BASETEXTURE2}"\n'
        f'\t"$seamless_scale" "{SEAMLESS_CLIFF_GRASS_SCALE:.8f}"\n'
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
        f'\t"$basetexture" "{ALPINE_SNOW_BASETEXTURE}"\n'
        f'\t"$basetexture2" "{ALPINE_ROAD_BASETEXTURE2}"\n'
        f'\t"$seamless_scale" "{SEAMLESS_CLIFF_GRASS_SCALE:.8f}"\n'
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
        f'\t"$basetexture" "{MESA_FLOOR_BASETEXTURE}"\n'
        f'\t"$basetexture2" "{MESA_CLIFF_BASETEXTURE2}"\n'
        f'\t"$seamless_scale" "{SEAMLESS_CLIFF_GRASS_SCALE:.8f}"\n'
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
        f'\t"$basetexture" "{MESA_FLOOR_BASETEXTURE}"\n'
        f'\t"$basetexture2" "{MESA_ROAD_BASETEXTURE2}"\n'
        f'\t"$seamless_scale" "{SEAMLESS_CLIFF_GRASS_SCALE:.8f}"\n'
        '\t"$surfaceprop" "dirt"\n'
        '\t"$surfaceprop2" "dirt"\n'
        '\t"%keywords" "empires"\n'
        "}\n"
    )


CUSTOM_TERRAIN_MATERIALS: dict[str, str] = {
    SEAMLESS_CLIFF_GRASS_MATERIAL: seamless_cliff_grass_vmt_text(),
    SEAMLESS_DIRT_GRASS_MATERIAL: seamless_dirt_grass_vmt_text(),
    SEAMLESS_COAST_ROCK_GRASS_MATERIAL: seamless_coast_rock_grass_vmt_text(),
    SEAMLESS_COAST_SAND_GRASS_MATERIAL: seamless_coast_sand_grass_vmt_text(),
    SEAMLESS_ALPINE_SNOW_ROCK_MATERIAL: seamless_alpine_snow_rock_vmt_text(),
    SEAMLESS_ALPINE_SNOW_ROAD_MATERIAL: seamless_alpine_snow_road_vmt_text(),
    SEAMLESS_MESA_CLIFF_DIRT_MATERIAL: seamless_mesa_cliff_dirt_vmt_text(),
    SEAMLESS_MESA_DIRT_ROAD_MATERIAL: seamless_mesa_dirt_road_vmt_text(),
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
    for key in ("%detailtype", "$surfaceprop", "$surfaceprop2", "%tooltexture", "%keywords"):
        if key in params:
            lines.append(f'\t"{key}" "{params[key]}"')
    if "%keywords" not in params:
        lines.append('\t"%keywords" "empires"')
    lines.append("}")
    return "\n".join(lines) + "\n"


def build_skybox_3d_wrapper_vmt(source_vmt_text: str) -> str:
    """Create a 3D-skybox-safe VMT without ``%detailtype`` (no giant 16x grass sprites in skybox)."""

    shader = vmt_shader(source_vmt_text) or "WorldVertexTransition"
    params = vmt_parameters(source_vmt_text)
    base1 = params.get("$basetexture")
    if not base1:
        raise ValueError("source VMT has no $basetexture")
    lines = [f'"{shader}"', "{", f'\t"$basetexture" "{base1}"']
    if "$basetexture2" in params:
        lines.append(f'\t"$basetexture2" "{params["$basetexture2"]}"')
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
    if key in (SEAMLESS_CLIFF_GRASS_MATERIAL, SEAMLESS_DIRT_GRASS_MATERIAL) and abs(target_repeat - SEAMLESS_CLIFF_REPEAT_HU) < 1e-6:
        return key
    vmt_text = _lookup_vmt_text(key, catalog)
    if vmt_text is None:
        return key
    params = vmt_parameters(vmt_text)
    if "$seamless_scale" in params and repeat_hu is None:
        return key
    if "$basetexture" not in params:
        return key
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
    """Return a ``%detailtype``-free material suitable for the 1:16 3D skybox ring."""

    key = _normalize_material(material)
    key = _DYNAMIC_SOURCE_ORIGIN.get(key, key)
    if key in (ORIGINAL_CLIFF_GRASS_MATERIAL, SEAMLESS_CLIFF_GRASS_MATERIAL):
        return "generic/l01/blend_rocklayered01grass_01skybox"
    vmt_text = _lookup_vmt_text(key, catalog)
    if vmt_text is None:
        return key
    params = vmt_parameters(vmt_text)
    if "%detailtype" not in params and "$seamless_scale" not in params:
        return key
    if "$basetexture" not in params:
        return key
    wrapped = build_skybox_3d_wrapper_vmt(vmt_text)
    digest = hashlib.sha256(f"skybox3d:{key}".encode("utf-8")).hexdigest()[:8]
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


def referenced_custom_terrain_materials(vmf_text: str) -> tuple[str, ...]:
    """Return sorted custom terrain material names referenced inside ``vmf_text``."""

    lowered = vmf_text.replace("\\", "/").lower()
    merged = _all_custom_materials()
    return tuple(name for name in sorted(merged) if name in lowered)


def install_custom_terrain_materials(root_dir: Path, vmf_text: str | None = None) -> tuple[Path, ...]:
    """Write referenced custom terrain VMTs atomically under ``<root_dir>/materials/``.

    If ``vmf_text`` is ``None``, all registered custom terrain materials are written.
    Existing files with identical content are left untouched.
    """

    merged = _all_custom_materials()
    names = sorted(merged) if vmf_text is None else referenced_custom_terrain_materials(vmf_text)
    written: list[Path] = []
    for name in names:
        content = merged[name]
        target = Path(root_dir) / "materials" / f"{name}.vmt"
        try:
            if target.is_file() and target.read_text(encoding="utf-8", errors="replace") == content:
                written.append(target)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                    handle.write(content)
                os.replace(temporary, target)
            except BaseException:
                Path(temporary).unlink(missing_ok=True)
                raise
        except OSError as error:
            raise CompileRequestError("custom_terrain_vmt_write_failed", f"cannot write {target}: {error}") from error
        written.append(target)
    return tuple(written)


__all__ = [
    "CLIFF_BASETEXTURE",
    "CLIFF_BASETEXTURE2",
    "CLIFF_BASETEXTURE_SIZE_PX",
    "CLIFF_BASETEXTURE2_SIZE_PX",
    "CUSTOM_TERRAIN_MATERIALS",
    "DIRT_BASETEXTURE",
    "DIRT_BASETEXTURE2",
    "ORIGINAL_CLIFF_GRASS_MATERIAL",
    "SEAMLESS_CLIFF_GRASS_MATERIAL",
    "SEAMLESS_CLIFF_GRASS_SCALE",
    "SEAMLESS_CLIFF_REPEAT_HU",
    "SEAMLESS_DIRT_GRASS_MATERIAL",
    "build_seamless_wrapper_vmt",
    "build_skybox_3d_wrapper_vmt",
    "custom_terrain_vmt_text",
    "install_custom_terrain_materials",
    "referenced_custom_terrain_materials",
    "register_dynamic_terrain_material",
    "resolve_seamless_material",
    "resolve_skybox_3d_material",
    "seamless_cliff_grass_vmt_text",
    "seamless_dirt_grass_vmt_text",
]
