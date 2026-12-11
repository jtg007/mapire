"""Procedural sky-tinted generic water cubemap VTF & wrapped Water VMT (``gm_fork`` water technique).

Without running in-client ``buildcubemaps``, stock ``Water`` VMTs referencing ``$envmap "env_cubemap"``
either fall back flatly or risk missing cubemap references on cheap/distant water.  Just like
``gm_fork``'s ``fork/cubemap_generic.vtf`` + ``fork/water.vmt``, this module encodes a tiny (4.9 KB)
deterministic 32x32 7-face DXT1 cubemap VTF graded from sky zenith -> horizon fog -> deep water
and wraps the active Empires Water VMT to reference it directly (packed into the BSP automatically).
"""

from __future__ import annotations

from functools import lru_cache
import math
import re
import struct
from typing import Sequence

import numpy as np

from core.skybox_settings import parse_rgb

from .skybox_2d import encode_dxt1

_VTF_HEADER_SIZE = 80
_VTF_FMT_DXT1 = 13
_VTF_FMT_NONE = -1
# CLAMPS (0x0004) | CLAMPT (0x0008) | ENVMAP (0x4000) — matches gm_fork/cubemap_generic.vtf (0x400c).
_VTF_CUBEMAP_FLAGS = 0x0004 | 0x0008 | 0x4000
_UNSAFE_MAP_CHARS = re.compile(r"[^a-z0-9_]+")


def water_cubemap_texture_name(fog_color: str) -> str:
    """Return deterministic cubemap VTF path ``terrain_generator/water_cubemap_<rrggbb>``."""

    r, g, b = parse_rgb(fog_color)
    return f"terrain_generator/water_cubemap_{r:02x}{g:02x}{b:02x}"


def _water_style_for(base_water_material: str) -> str:
    low = base_water_material.lower()
    if "tropical" in low:
        return "tropical"
    if "lake" in low:
        return "lake"
    return "ocean"


def _water_style_params(base_water_material: str) -> tuple[str, str, str, str, str, str]:
    style = _water_style_for(base_water_material)
    if style == "tropical":
        return (
            "common/nature/water/emp_water_01_normal",
            "common/nature/water/emp_water_01_lake_beneath",
            "22 58 64",
            "320",
            "[0.90 0.96 0.94]",
            "[0.92 0.96 0.98]",
        )
    if style == "lake":
        return (
            "common/nature/water/emp_water_01_normal",
            "common/nature/water/emp_water_01_lake_beneath",
            "34 44 42",
            "256",
            "[0.88 0.92 0.90]",
            "[0.90 0.94 0.96]",
        )
    return (
        "nature/water/water_ocean_normal_anim",
        "nature/water/water_ocean_beneath",
        "24 44 56",
        "340",
        "[0.84 0.90 0.92]",
        "[0.90 0.94 0.96]",
    )


def water_material_name_for(base_water_material: str, fog_color: str) -> str:
    """Return deterministic wrapped Water VMT name keyed by base style + horizon color."""

    r, g, b = parse_rgb(fog_color)
    return f"terrain_generator/water_{_water_style_for(base_water_material)}_{r:02x}{g:02x}{b:02x}"


def skybox_water_material_name_for(base_water_material: str, fog_color: str) -> str:
    """Return deterministic cheap-water VMT name (``$forcecheap 1``) for 3D skybox or secondary water."""

    r, g, b = parse_rgb(fog_color)
    return f"terrain_generator/water_skybox_{_water_style_for(base_water_material)}_{r:02x}{g:02x}{b:02x}"


def build_wrapped_water_vmt_text(
    base_water_material: str,
    fog_color: str,
) -> str:
    """Return a Source-2013 DX9 Water VMT using our packed sky-tinted generic cubemap & rich depth fog."""

    cubemap = water_cubemap_texture_name(fog_color)
    normal, bottom, water_fog_rgb, fog_end, refract_tint, reflect_tint = _water_style_params(base_water_material)

    return (
        '"Water"\n'
        "{\n"
        '\t"$abovewater" "1"\n'
        '\t"%compilewater" "1"\n'
        '\t"$reflectentities" "0"\n'
        f'\t"$envmap" "{cubemap}"\n'
        '\t"$envmapcontrast" "0.6"\n'
        '\t"$reflecttexture" "_rt_WaterReflection"\n'
        '\t"$reflectamount" "0.45"\n'
        f'\t"$reflecttint" "{reflect_tint}"\n'
        '\t"$refracttexture" "_rt_WaterRefraction"\n'
        '\t"$refractamount" "0.35"\n'
        f'\t"$refracttint" "{refract_tint}"\n'
        '\t"$scale" "[1 1]"\n'
        '\t"$bumpmap" "dev/water_dudv"\n'
        f'\t"$normalmap" "{normal}"\n'
        f'\t"%tooltexture" "{normal}"\n'
        '\t"$surfaceprop" "water"\n'
        f'\t"$bottommaterial" "{bottom}"\n'
        '\t"$bumpframe" "0"\n'
        '\t"$fogenable" "1"\n'
        f'\t"$fogcolor" "{{{water_fog_rgb}}}"\n'
        '\t"$fogstart" "1"\n'
        f'\t"$fogend" "{fog_end}"\n'
        '\t"$scroll1" "[.01 .01]"\n'
        '\t"$scroll2" "[.04 .04]"\n'
        '\t"Proxies"\n'
        "\t{\n"
        '\t\t"AnimatedTexture"\n'
        "\t\t{\n"
        '\t\t\t"animatedtexturevar" "$normalmap"\n'
        '\t\t\t"animatedtextureframenumvar" "$bumpframe"\n'
        '\t\t\t"animatedtextureframerate" "30.00"\n'
        "\t\t}\n"
        '\t\t"TextureScroll"\n'
        "\t\t{\n"
        '\t\t\t"texturescrollvar" "$bumptransform"\n'
        '\t\t\t"texturescrollrate" ".025"\n'
        '\t\t\t"texturescrollangle" "35.00"\n'
        "\t\t}\n"
        '\t\t"WaterLOD"\n'
        "\t\t{\n"
        "\t\t}\n"
        "\t}\n"
        "}\n"
    )


def build_cheap_skybox_water_vmt_text(
    base_water_material: str,
    fog_color: str,
) -> str:
    """Return a strictly cheap (``$forcecheap 1``) Water VMT that NEVER triggers real-time reflection/refraction passes.

    Used unconditionally for 1:16 3D-skybox ocean strips and any secondary water elevation so
    Source never renders competing ``_rt_WaterReflection`` / ``_rt_WaterRefraction`` passes.
    """

    cubemap = water_cubemap_texture_name(fog_color)
    normal, bottom, water_fog_rgb, fog_end, _refract_tint, reflect_tint = _water_style_params(base_water_material)

    return (
        '"Water"\n'
        "{\n"
        '\t"$forcecheap" "1"\n'
        '\t"$abovewater" "1"\n'
        '\t"%compilewater" "1"\n'
        '\t"$reflectentities" "0"\n'
        f'\t"$envmap" "{cubemap}"\n'
        '\t"$envmapcontrast" "0.6"\n'
        '\t"$reflectamount" "0.45"\n'
        f'\t"$reflecttint" "{reflect_tint}"\n'
        '\t"$scale" "[1 1]"\n'
        '\t"$bumpmap" "dev/water_dudv"\n'
        f'\t"$normalmap" "{normal}"\n'
        f'\t"%tooltexture" "{normal}"\n'
        '\t"$surfaceprop" "water"\n'
        f'\t"$bottommaterial" "{bottom}"\n'
        '\t"$bumpframe" "0"\n'
        '\t"$fogenable" "1"\n'
        f'\t"$fogcolor" "{{{water_fog_rgb}}}"\n'
        '\t"$fogstart" "1"\n'
        f'\t"$fogend" "{fog_end}"\n'
        '\t"$scroll1" "[.01 .01]"\n'
        '\t"$scroll2" "[.04 .04]"\n'
        '\t"Proxies"\n'
        "\t{\n"
        '\t\t"AnimatedTexture"\n'
        "\t\t{\n"
        '\t\t\t"animatedtexturevar" "$normalmap"\n'
        '\t\t\t"animatedtextureframenumvar" "$bumpframe"\n'
        '\t\t\t"animatedtextureframerate" "30.00"\n'
        "\t\t}\n"
        '\t\t"TextureScroll"\n'
        "\t\t{\n"
        '\t\t\t"texturescrollvar" "$bumptransform"\n'
        '\t\t\t"texturescrollrate" ".025"\n'
        '\t\t\t"texturescrollangle" "35.00"\n'
        "\t\t}\n"
        "\t}\n"
        "}\n"
    )


def is_cheap_water_vmt(vmt_text: str) -> bool:
    """Return True when *vmt_text* forces cheap water without real-time reflection/refraction targets."""

    low = vmt_text.lower()
    has_forcecheap = bool(re.search(r'"\$forcecheap"\s+"1"', low))
    has_rt_pass = ("_rt_waterreflection" in low) or ("_rt_waterrefraction" in low)
    return has_forcecheap and not has_rt_pass


def _sky_gradient_face(
    size: int,
    face_index: int,
    horizon_rgb: np.ndarray,
    zenith_rgb: np.ndarray,
    nadir_rgb: np.ndarray,
) -> np.ndarray:
    """Synthesize one ``(size, size, 3)`` float32 face of a realistic outdoor sky/water cubemap."""

    # Source cubemap face order: 0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z (up/zenith), 5=-Z (down/nadir), 6=spheremap.
    n = int(size)
    if face_index == 4:
        # Sky zenith dome with subtle brightening toward horizon edges.
        c = np.linspace(-1.0, 1.0, n, dtype=np.float32)
        xx, yy = np.meshgrid(c, c)
        t = np.clip(np.hypot(xx, yy) * 0.45, 0.0, 1.0)[..., None]
        return zenith_rgb * (1.0 - t) + horizon_rgb * t
    if face_index == 5:
        return np.broadcast_to(nadir_rgb, (n, n, 3)).copy()
    if face_index == 6:
        # Fallback spheremap face (required by VTF v7.2-v7.4 ENVMAP loader).
        c = np.linspace(-1.0, 1.0, n, dtype=np.float32)
        xx, yy = np.meshgrid(c, c)
        t = np.clip(1.0 - np.hypot(xx, yy), 0.0, 1.0)[..., None]
        return horizon_rgb * (1.0 - t) + zenith_rgb * t
    # Lateral faces 0..3: top half sky (zenith -> horizon), bottom half dark water (horizon -> nadir).
    v = np.linspace(1.0, -1.0, n, dtype=np.float32)[:, None]  # +1 top, -1 bottom
    up_t = np.clip(v, 0.0, 1.0) ** 0.72
    dn_t = np.clip(-v, 0.0, 1.0) ** 0.55
    sky_part = horizon_rgb * (1.0 - up_t[..., None]) + zenith_rgb * up_t[..., None]
    gnd_part = horizon_rgb * (1.0 - dn_t[..., None]) + nadir_rgb * dn_t[..., None]
    col = np.where((v >= 0.0)[..., None], sky_part, gnd_part)
    return np.broadcast_to(col, (n, n, 3)).copy()


def _encode_cubemap_vtf_bytes(
    horizon: np.ndarray,
    zenith: np.ndarray,
    nadir: np.ndarray,
    size: int = 32,
) -> bytes:
    """Encode a Source VTF v7.2 7-face DXT1 cubemap from horizon/zenith/nadir RGB triples."""

    n = int(size)
    if n < 4 or (n & (n - 1)) != 0:
        raise ValueError(f"cubemap size must be a power of two >= 4, got {n}")

    faces_mip0 = [_sky_gradient_face(n, idx, horizon, zenith, nadir) for idx in range(7)]
    # Build mip chain from full-res down to 1x1; VTF stores smallest mip first, all 7 faces per mip.
    mip_levels: list[list[bytes]] = []
    cur_faces = faces_mip0
    while True:
        edge = cur_faces[0].shape[0]
        encoded_faces: list[bytes] = []
        for face in cur_faces:
            block = face if edge >= 4 else np.pad(face, ((0, 4 - edge), (0, 4 - edge), (0, 0)), mode="edge")
            encoded_faces.append(encode_dxt1(np.round(np.clip(block, 0.0, 255.0)).astype(np.uint8)))
        mip_levels.append(encoded_faces)
        if edge == 1:
            break
        cur_faces = [
            0.25 * (f[0::2, 0::2] + f[1::2, 0::2] + f[0::2, 1::2] + f[1::2, 1::2])
            for f in cur_faces
        ]

    refl = np.clip(horizon / 255.0, 0.0, 1.0)
    hdr = bytearray(_VTF_HEADER_SIZE)
    struct.pack_into("<4sIIIHHIHH", hdr, 0, b"VTF\x00", 7, 2, _VTF_HEADER_SIZE, n, n, _VTF_CUBEMAP_FLAGS, 1, 0)
    struct.pack_into("<3f", hdr, 32, float(refl[0]), float(refl[1]), float(refl[2]))
    struct.pack_into("<fiB", hdr, 48, 1.0, _VTF_FMT_DXT1, len(mip_levels))
    struct.pack_into("<iBBH", hdr, 57, _VTF_FMT_NONE, 0, 0, 1)

    payload = [bytes(hdr)]
    for face_list in reversed(mip_levels):
        payload.extend(face_list)
    return b"".join(payload)


@lru_cache(maxsize=32)
def generate_water_cubemap_vtf_bytes(r: int, g: int, b: int, size: int = 32) -> bytes:
    """Encode a Source VTF v7.2 7-face DXT1 sky cubemap (exact binary match to ``cubemap_generic.vtf``)."""

    horizon = np.array([float(r), float(g), float(b)], dtype=np.float32)
    luma = 0.2126 * float(r) + 0.7152 * float(g) + 0.0722 * float(b)
    if luma < 75.0:
        zenith = np.clip(horizon * np.array([0.36, 0.44, 0.58], dtype=np.float32), 4.0, 56.0)
        nadir = np.clip(horizon * np.array([0.22, 0.28, 0.34], dtype=np.float32), 4.0, 36.0)
    else:
        zenith = np.clip(horizon * np.array([0.62, 0.78, 1.04], dtype=np.float32) + np.array([10.0, 18.0, 32.0], dtype=np.float32), 0.0, 255.0)
        nadir = np.clip(horizon * np.array([0.24, 0.32, 0.36], dtype=np.float32), 8.0, 90.0)
    return _encode_cubemap_vtf_bytes(horizon, zenith, nadir, size=size)


def fallback_cubemap_texture_name(fog_color: str, *, ground_color: str | None = None) -> str:
    """Return deterministic general sky/ground fallback cubemap VTF path."""

    r, g, b = parse_rgb(fog_color)
    if ground_color is not None and str(ground_color).strip():
        gr, gg, gb = parse_rgb(ground_color)
        return f"terrain_generator/sky_cubemap_{r:02x}{g:02x}{b:02x}_{gr:02x}{gg:02x}{gb:02x}"
    return f"terrain_generator/sky_cubemap_{r:02x}{g:02x}{b:02x}"


@lru_cache(maxsize=64)
def generate_fallback_cubemap_vtf_bytes(
    r: int,
    g: int,
    b: int,
    *,
    ground_rgb: tuple[int, int, int] | None = None,
    size: int = 32,
    exposure_scale: float = 0.82,
) -> bytes:
    """Encode a glare-free outdoor sky+horizon+ground VTF v7.2 7-face DXT1 fallback cubemap.

    Unlike bright unbaked cubemaps that blow out specular props/vehicles in DX9 HDR, this
    attenuates the sky hemisphere smoothly via *exposure_scale* and pairs it with a natural
    earthy nadir hemisphere so unbaked maps never show glare or purple-black checkerboards.
    """

    scale = float(exposure_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"exposure_scale must be finite and > 0, got {exposure_scale!r}")
    clamped_scale = min(1.0, max(0.1, scale))

    base_horizon = np.array([float(r), float(g), float(b)], dtype=np.float32)
    luma = 0.2126 * float(r) + 0.7152 * float(g) + 0.0722 * float(b)
    if luma < 75.0:
        # Nocturnal moonlight indigo calibration (zenith darker than misty horizon, deep slate nadir).
        horizon = np.clip(base_horizon * clamped_scale, 6.0, 96.0)
        zenith = np.clip(
            base_horizon * np.array([0.34, 0.42, 0.56], dtype=np.float32) * clamped_scale,
            4.0,
            48.0,
        )
        if ground_rgb is not None:
            gr, gg, gb = ground_rgb
            nadir = np.clip(
                np.array([float(gr), float(gg), float(gb)], dtype=np.float32) * (clamped_scale * 0.55),
                4.0,
                44.0,
            )
        else:
            nadir = np.clip(
                base_horizon * np.array([0.24, 0.28, 0.34], dtype=np.float32) * clamped_scale,
                4.0,
                32.0,
            )
    else:
        horizon = np.clip(base_horizon * clamped_scale, 12.0, 224.0)
        zenith = np.clip(
            (base_horizon * np.array([0.60, 0.76, 1.02], dtype=np.float32) + np.array([8.0, 14.0, 26.0], dtype=np.float32))
            * clamped_scale,
            12.0,
            228.0,
        )
        if ground_rgb is not None:
            gr, gg, gb = ground_rgb
            nadir = np.clip(np.array([float(gr), float(gg), float(gb)], dtype=np.float32) * clamped_scale, 10.0, 140.0)
        else:
            nadir = np.clip(base_horizon * np.array([0.34, 0.35, 0.31], dtype=np.float32) * clamped_scale, 14.0, 108.0)
    return _encode_cubemap_vtf_bytes(horizon, zenith, nadir, size=size)


def build_cubemap_pakfile_entries(
    map_name: str,
    origins: Sequence[tuple[int, int, int]],
    *,
    fog_color: str = "180 200 220",
    ground_color: str | None = None,
    include_hdr: bool = True,
    include_default: bool = True,
    size: int = 32,
    exposure_scale: float = 0.82,
) -> dict[str, bytes]:
    """Return deterministic BSP pakfile paths -> fallback cubemap VTF bytes for *map_name*.

    Generates ``materials/maps/<mapname>/c<x>_<y>_<z>.vtf`` (plus ``.hdr.vtf`` when *include_hdr*
    is True) for each integer origin, plus ``cubemapdefault.vtf`` / ``cubemapdefault.hdr.vtf``.
    """

    clean_map = _UNSAFE_MAP_CHARS.sub("_", str(map_name or "").strip().lower()).strip("_")
    if not clean_map:
        raise ValueError("map_name must contain at least one alphanumeric or underscore character")
    r, g, b = parse_rgb(fog_color)
    ground_rgb = parse_rgb(ground_color) if ground_color is not None and str(ground_color).strip() else None
    vtf = generate_fallback_cubemap_vtf_bytes(
        r,
        g,
        b,
        ground_rgb=ground_rgb,
        size=size,
        exposure_scale=exposure_scale,
    )
    prefix = f"materials/maps/{clean_map}"
    entries: dict[str, bytes] = {}
    if include_default:
        entries[f"{prefix}/cubemapdefault.vtf"] = vtf
        if include_hdr:
            entries[f"{prefix}/cubemapdefault.hdr.vtf"] = vtf
    seen: set[tuple[int, int, int]] = set()
    for ox, oy, oz in origins:
        key = (int(round(ox)), int(round(oy)), int(round(oz)))
        if key in seen:
            continue
        seen.add(key)
        stem = f"{prefix}/c{key[0]}_{key[1]}_{key[2]}"
        entries[f"{stem}.vtf"] = vtf
        if include_hdr:
            entries[f"{stem}.hdr.vtf"] = vtf
    return entries


__all__ = [
    "build_cheap_skybox_water_vmt_text",
    "build_cubemap_pakfile_entries",
    "build_wrapped_water_vmt_text",
    "fallback_cubemap_texture_name",
    "generate_fallback_cubemap_vtf_bytes",
    "generate_water_cubemap_vtf_bytes",
    "is_cheap_water_vmt",
    "skybox_water_material_name_for",
    "water_cubemap_texture_name",
    "water_material_name_for",
]
