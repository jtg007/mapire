"""Multi-layer faux-volumetric height-fog cloud sea for ``Cloud Abyss`` (Mountain Fortress).

Emits four strictly Z-separated translucent ``UnlitGeneric`` ``func_brush`` strata spanning
both the main playable world's deep abyss chasms (``[-hx, +hx] × [-hy, +hy]``) and a matching
non-overlapping outer ring in the 1:16 3D skybox (``sky_camera`` space) with bit-identical
world-space UV mapping and a C2 quintic outer horizon fade into the 2D skybox.

Layer boundary: pure ``source/`` module — imports ``core/`` and ``source/`` only (zero Qt,
OpenGL, ``ui/``, or ``tools/`` imports).
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from typing import Sequence

from core.abyss_cloud_ops import synthesize_canyon_mist_card_rgba
from core.skybox_settings import parse_rgb
from core.terrain.cloud_abyss_ring import (
    CLOUD_ABYSS_FOG_LAYERS,
    CLOUD_ABYSS_SEA_TEX_SIZE_PX,
    CloudAbyssFogLayer,
    synthesize_cloud_abyss_sea_rgba,
)
from core.terrain.heightfield import HeightField

from .procedural_textures import encode_vtf_bgra8888_mipmapped
from .terrain_materials import register_dynamic_terrain_material, register_dynamic_terrain_vtf
from .vmf.brush import box_solid
from .vmf.document import Solid, VMFEntity
from .vmf.ids import DeterministicIdAllocator
from .vmf.writer import format_float

# TRILINEAR (0x0002) | CLAMPS (0x0004) | CLAMPT (0x0008) | EIGHTBITALPHA (0x2000)
_VTF_CLOUD_SEA_FLAGS: int = 0x0002 | 0x0004 | 0x0008 | 0x2000
_NODRAW: str = "tools/toolsnodraw"
_WORLD_CLOUD_THICKNESS_HU: float = 4.0
_SKYBOX_CLOUD_THICKNESS_HU: float = 0.5
_WORLD_CLOUD_LIGHTMAP_SCALE: int = 256
_SKYBOX_CLOUD_LIGHTMAP_SCALE: int = 64


def _layer_spec(layer_index: int) -> CloudAbyssFogLayer:
    idx = max(0, min(len(CLOUD_ABYSS_FOG_LAYERS) - 1, int(layer_index)))
    return CLOUD_ABYSS_FOG_LAYERS[idx]


def cloud_abyss_sea_texture_name(fog_color: str, variant: str = "deep") -> str:
    """Return deterministic VTF texture name ``terrain_generator/cloud_abyss_sea_<var>_<rrggbb>``."""

    r, g, b = parse_rgb(fog_color)
    var = "wisp" if str(variant).strip().lower() == "wisp" else "deep"
    return f"terrain_generator/cloud_abyss_sea_{var}_{r:02x}{g:02x}{b:02x}"


def cloud_abyss_sea_material_name(fog_color: str, layer_index: int) -> str:
    """Return deterministic VMT material name ``terrain_generator/cloud_abyss_sea_l<i>_<rrggbb>``."""

    r, g, b = parse_rgb(fog_color)
    layer = _layer_spec(layer_index)
    return f"terrain_generator/cloud_abyss_sea_l{layer.layer_index}_{r:02x}{g:02x}{b:02x}"


def cloud_abyss_sea_vmt_text(fog_color: str, layer_index: int, *, scroll_rate: float = 0.008) -> str:
    """Return DX9-safe ``UnlitGeneric`` translucent VMT with slow ``TextureScroll`` drift."""

    layer = _layer_spec(layer_index)
    tex = cloud_abyss_sea_texture_name(fog_color, layer.variant)
    angle = 90.0 if layer.rotate_90 else 18.0
    rate = max(0.0, float(scroll_rate)) * (1.0 + 0.25 * layer.layer_index)
    return (
        '"UnlitGeneric"\n'
        "{\n"
        f'\t"$basetexture" "{tex}"\n'
        '\t"$translucent" "1"\n'
        f'\t"$alpha" "{layer.alpha:.2f}"\n'
        '\t"$nocull" "1"\n'
        '\t"Proxies"\n'
        "\t{\n"
        '\t\t"TextureScroll"\n'
        "\t\t{\n"
        '\t\t\t"texturescrollvar" "$basetexturetransform"\n'
        f'\t\t\t"texturescrollrate" "{rate:.4f}"\n'
        f'\t\t\t"texturescrollangle" "{angle:.1f}"\n'
        "\t\t}\n"
        "\t}\n"
        "}\n"
    )


def canyon_mist_card_texture_name(fog_color: str) -> str:
    """Return deterministic VTF name ``terrain_generator/canyon_mist_card_<rrggbb>``."""
    r, g, b = parse_rgb(fog_color)
    return f"terrain_generator/canyon_mist_card_{r:02x}{g:02x}{b:02x}"


def canyon_mist_card_material_name(fog_color: str) -> str:
    """Return deterministic VMT name ``terrain_generator/canyon_mist_card_<rrggbb>``."""
    return canyon_mist_card_texture_name(fog_color)


def canyon_mist_card_vmt_text(fog_color: str, *, scroll_rate: float = 0.012) -> str:
    """Return 0-edict DX9 ``UnlitGeneric`` ``$additive 1`` canyon mist card VMT (zero sort flicker)."""
    tex = canyon_mist_card_texture_name(fog_color)
    return (
        '"UnlitGeneric"\n'
        "{\n"
        f'\t"$basetexture" "{tex}"\n'
        '\t"$additive" "1"\n'
        '\t"$vertexalpha" "1"\n'
        '\t"$nocull" "1"\n'
        '\t"Proxies"\n'
        "\t{\n"
        '\t\t"TextureScroll"\n'
        "\t\t{\n"
        '\t\t\t"texturescrollvar" "$basetexturetransform"\n'
        f'\t\t\t"texturescrollrate" "{max(0.0, float(scroll_rate)):.4f}"\n'
        '\t\t\t"texturescrollangle" "12.0"\n'
        "\t\t}\n"
        "\t}\n"
        "}\n"
    )


@lru_cache(maxsize=32)
def generate_canyon_mist_card_vtf_bytes(
    r: int, g: int, b: int, size: int = CLOUD_ABYSS_SEA_TEX_SIZE_PX,
) -> bytes:
    """Encode the radial soft-alpha canyon mist card RGBA into a mipmapped BGRA8888 VTF."""
    rgba = synthesize_canyon_mist_card_rgba(r, g, b, size=size)
    return encode_vtf_bgra8888_mipmapped(rgba, flags=_VTF_CLOUD_SEA_FLAGS)


def register_canyon_mist_card_material(fog_color: str) -> str:
    """Register the ``$additive 1`` canyon mist card VMT + VTF provider dynamically."""
    r, g, b = parse_rgb(fog_color)
    mat_name = canyon_mist_card_material_name(fog_color)
    register_dynamic_terrain_material(mat_name, canyon_mist_card_vmt_text(fog_color))
    register_dynamic_terrain_vtf(
        mat_name,
        lambda _r=r, _g=g, _b=b: generate_canyon_mist_card_vtf_bytes(_r, _g, _b),
    )
    return mat_name


@lru_cache(maxsize=32)
def generate_cloud_abyss_sea_vtf_bytes(
    r: int,
    g: int,
    b: int,
    variant: str = "deep",
    size: int = CLOUD_ABYSS_SEA_TEX_SIZE_PX,
) -> bytes:
    """Encode the shared NumPy cloud-sea RGBA array into a mipmapped BGRA8888 VTF."""

    rgba = synthesize_cloud_abyss_sea_rgba(r, g, b, variant=variant, size=size)
    return encode_vtf_bgra8888_mipmapped(rgba, flags=_VTF_CLOUD_SEA_FLAGS)


def register_cloud_abyss_sea_materials(
    fog_color: str,
    layers: Sequence[CloudAbyssFogLayer] = CLOUD_ABYSS_FOG_LAYERS,
) -> dict[int, str]:
    """Register all layer VMTs and their shared VTF providers dynamically; return ``{idx: mat}``."""

    r, g, b = parse_rgb(fog_color)
    registered_variants: set[str] = set()
    material_by_layer: dict[int, str] = {}
    for layer in layers:
        mat_name = cloud_abyss_sea_material_name(fog_color, layer.layer_index)
        register_dynamic_terrain_material(mat_name, cloud_abyss_sea_vmt_text(fog_color, layer.layer_index))
        material_by_layer[layer.layer_index] = mat_name
        if layer.variant not in registered_variants:
            tex_name = cloud_abyss_sea_texture_name(fog_color, layer.variant)
            register_dynamic_terrain_vtf(
                tex_name,
                lambda _r=r, _g=g, _b=b, _v=layer.variant: generate_cloud_abyss_sea_vtf_bytes(_r, _g, _b, variant=_v),
            )
            registered_variants.add(layer.variant)
    return material_by_layer


def cloud_abyss_sea_uv_axes(
    half_extent_hu: float,
    *,
    rotate_90: bool = False,
    tex_size_px: int = CLOUD_ABYSS_SEA_TEX_SIZE_PX,
) -> tuple[str, str]:
    """Return ``(uaxis, vaxis)`` mapping ``[-half_extent, +half_extent]²`` onto ``[0, 1]²``."""

    size = max(32.0, float(tex_size_px))
    scale = (2.0 * max(float(half_extent_hu), 64.0)) / size
    offset = size * 0.5
    s_txt = format_float(scale)
    o_txt = format_float(offset)
    if rotate_90:
        return (f"[0 1 0 {o_txt}] {s_txt}", f"[1 0 0 {o_txt}] {s_txt}")
    return (f"[1 0 0 {o_txt}] {s_txt}", f"[0 -1 0 {o_txt}] {s_txt}")


def _allocate_box_solid(
    ids: DeterministicIdAllocator,
    *,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z_top: float,
    thickness: float,
    material: str,
    uaxis: str,
    vaxis: str,
    lightmapscale: int,
    visgroup_id: int | None,
) -> Solid:
    first_id = ids.allocate()
    for _ in range(6):
        ids.allocate()
    solid = box_solid(
        next_id=first_id,
        min_x_hu=x0,
        max_x_hu=x1,
        min_y_hu=y0,
        max_y_hu=y1,
        min_z_hu=z_top - thickness,
        max_z_hu=z_top,
        material=_NODRAW,
    )
    sides = list(solid.sides)
    sides[0] = replace(
        sides[0],
        material=material,
        uaxis=uaxis,
        vaxis=vaxis,
        lightmapscale=int(lightmapscale),
    )
    return replace(solid, sides=tuple(sides), visgroup_id=visgroup_id)


def _build_cloud_func_brush(
    ids: DeterministicIdAllocator,
    *,
    targetname: str,
    origin_z: float,
    solids: Sequence[Solid],
    visgroup_id: int | None,
) -> VMFEntity:
    return VMFEntity(
        entity_id=ids.allocate(),
        classname="func_brush",
        properties=(
            ("targetname", targetname),
            ("origin", f"0 0 {format_float(origin_z)}"),
            ("Solidity", "1"),
            ("solidbsp", "0"),
            ("disableshadows", "1"),
            ("disablereceiveshadows", "1"),
            ("vrad_brush_cast_shadows", "0"),
            ("StartDisabled", "0"),
        ),
        solids=tuple(solids),
        visgroup_id=visgroup_id,
    )


def build_cloud_abyss_skybox_sea_entities(
    field: HeightField,
    *,
    sky_z: float,
    scale: float,
    z_offset_hu: float,
    outer_half_extent_world_hu: float,
    fog_color: str,
    ids: DeterministicIdAllocator,
    visgroup_id: int | None = None,
    layers: Sequence[CloudAbyssFogLayer] = CLOUD_ABYSS_FOG_LAYERS,
) -> tuple[VMFEntity, ...]:
    """Emit 1:16 ``func_brush`` outer-ring cloud-sea layers surrounding the playable map cutout.

    Each layer uses 4 non-overlapping rectangular outer strips leaving an exact cutout over
    ``[-hx/16, +hx/16] × [-hy/16, +hy/16]`` so main-world and 3D-skybox cloud layers never
    double-draw across the border and meet with bit-exact UV continuity.
    """

    inv_scale = 1.0 / max(float(scale), 1e-6)
    map_hx = (float(field.world_width_hu) * 0.5) * inv_scale
    map_hy = (float(field.world_height_hu) * 0.5) * inv_scale
    outer_sky = max(float(outer_half_extent_world_hu) * inv_scale, max(map_hx, map_hy) + 64.0)
    z_off = float(z_offset_hu)

    mats = register_cloud_abyss_sea_materials(fog_color, layers)
    strips: tuple[tuple[float, float, float, float], ...] = (
        (-outer_sky, -map_hx, -outer_sky, outer_sky),  # West outer strip
        (map_hx, outer_sky, -outer_sky, outer_sky),   # East outer strip
        (-map_hx, map_hx, -outer_sky, -map_hy),       # South strip between West & East
        (-map_hx, map_hx, map_hy, outer_sky),         # North strip between West & East
    )

    entities: list[VMFEntity] = []
    for layer in sorted(layers, key=lambda item: item.z_hu):
        z_top = float(sky_z) + (float(layer.z_hu) + z_off) * inv_scale
        uaxis, vaxis = cloud_abyss_sea_uv_axes(outer_sky, rotate_90=layer.rotate_90)
        mat = mats[layer.layer_index]
        solids = [
            _allocate_box_solid(
                ids,
                x0=x0,
                x1=x1,
                y0=y0,
                y1=y1,
                z_top=z_top,
                thickness=_SKYBOX_CLOUD_THICKNESS_HU,
                material=mat,
                uaxis=uaxis,
                vaxis=vaxis,
                lightmapscale=_SKYBOX_CLOUD_LIGHTMAP_SCALE,
                visgroup_id=visgroup_id,
            )
            for x0, x1, y0, y1 in strips
            if x1 > x0 + 0.25 and y1 > y0 + 0.25
        ]
        if solids:
            entities.append(
                _build_cloud_func_brush(
                    ids,
                    targetname=f"tg_cloud_sea_sky_l{layer.layer_index}",
                    origin_z=z_top,
                    solids=solids,
                    visgroup_id=visgroup_id,
                )
            )
    return tuple(entities)


def build_cloud_abyss_world_sea_entities(
    field: HeightField,
    *,
    z_offset_hu: float,
    outer_half_extent_world_hu: float,
    fog_color: str,
    ids: DeterministicIdAllocator,
    visgroup_id: int | None = None,
    layers: Sequence[CloudAbyssFogLayer] = CLOUD_ABYSS_FOG_LAYERS,
) -> tuple[VMFEntity, ...]:
    """Emit matching main-world ``func_brush`` cloud-sea layers inside ``[-hx, +hx] × [-hy, +hy]``.

    Submerges deep playable-side abyss chasms (under viaduct bridges and corner precipices) in
    the exact same Z-ordered mist layers as the 3D skybox so Source's between-pass depth clear
    produces zero rectangular clipping along the playable border.
    """

    hx = float(field.world_width_hu) * 0.5
    hy = float(field.world_height_hu) * 0.5
    min_field_z = float(field.values.min())
    z_off = float(z_offset_hu)
    outer_world = max(float(outer_half_extent_world_hu), max(hx, hy) + 1024.0)

    mats = register_cloud_abyss_sea_materials(fog_color, layers)
    # Split into a 2x2 quadrant grid so each brush face stays <= 64 luxels at lightmapscale 256.
    quadrants: tuple[tuple[float, float, float, float], ...] = (
        (-hx, 0.0, -hy, 0.0),
        (0.0, hx, -hy, 0.0),
        (-hx, 0.0, 0.0, hy),
        (0.0, hx, 0.0, hy),
    )

    entities: list[VMFEntity] = []
    for layer in sorted(layers, key=lambda item: item.z_hu):
        # Skip layers strictly below the deepest abyss terrain vertex (invisible everywhere).
        if float(layer.z_hu) <= min_field_z + 8.0:
            continue
        z_top = float(layer.z_hu) + z_off
        uaxis, vaxis = cloud_abyss_sea_uv_axes(outer_world, rotate_90=layer.rotate_90)
        mat = mats[layer.layer_index]
        solids = [
            _allocate_box_solid(
                ids,
                x0=x0,
                x1=x1,
                y0=y0,
                y1=y1,
                z_top=z_top,
                thickness=_WORLD_CLOUD_THICKNESS_HU,
                material=mat,
                uaxis=uaxis,
                vaxis=vaxis,
                lightmapscale=_WORLD_CLOUD_LIGHTMAP_SCALE,
                visgroup_id=visgroup_id,
            )
            for x0, x1, y0, y1 in quadrants
        ]
        entities.append(
            _build_cloud_func_brush(
                ids,
                targetname=f"tg_cloud_sea_world_l{layer.layer_index}",
                origin_z=z_top,
                solids=solids,
                visgroup_id=visgroup_id,
            )
        )
    return tuple(entities)


__all__ = [
    "build_cloud_abyss_skybox_sea_entities",
    "build_cloud_abyss_world_sea_entities",
    "canyon_mist_card_material_name",
    "canyon_mist_card_texture_name",
    "canyon_mist_card_vmt_text",
    "cloud_abyss_sea_material_name",
    "cloud_abyss_sea_texture_name",
    "cloud_abyss_sea_uv_axes",
    "cloud_abyss_sea_vmt_text",
    "generate_canyon_mist_card_vtf_bytes",
    "generate_cloud_abyss_sea_vtf_bytes",
    "register_canyon_mist_card_material",
    "register_cloud_abyss_sea_materials",
]
