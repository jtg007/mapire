"""Procedural sky-tinted generic water cubemap VTF & wrapped Water VMT (``gm_fork`` water technique).

Without running in-client ``buildcubemaps``, stock ``Water`` VMTs referencing ``$envmap "env_cubemap"``
either fall back flatly or risk missing cubemap references on cheap/distant water.  Just like
``gm_fork``'s ``fork/cubemap_generic.vtf`` + ``fork/water.vmt``, this module encodes a tiny (4.9 KB)
deterministic 32x32 7-face DXT1 cubemap VTF graded from sky zenith -> horizon fog -> deep water
and wraps the active Empires Water VMT to reference it directly (packed into the BSP automatically).
"""

from __future__ import annotations

from functools import lru_cache
import re
import struct

import numpy as np

from core.skybox_settings import parse_rgb

from .skybox_2d import encode_dxt1

_VTF_HEADER_SIZE = 80
_VTF_FMT_DXT1 = 13
_VTF_FMT_NONE = -1
# CLAMPS (0x0004) | CLAMPT (0x0008) | ENVMAP (0x4000) — matches gm_fork/cubemap_generic.vtf (0x400c).
_VTF_CUBEMAP_FLAGS = 0x0004 | 0x0008 | 0x4000


def water_cubemap_texture_name(fog_color: str) -> str:
    """Return deterministic cubemap VTF path ``terrain_generator/water_cubemap_<rrggbb>``."""

    r, g, b = parse_rgb(fog_color)
    return f"terrain_generator/water_cubemap_{r:02x}{g:02x}{b:02x}"


def water_material_name_for(base_water_material: str, fog_color: str) -> str:
    """Return deterministic wrapped Water VMT name keyed by base style + horizon color."""

    r, g, b = parse_rgb(fog_color)
    low = base_water_material.lower()
    if "tropical" in low:
        style = "tropical"
    elif "lake" in low:
        style = "lake"
    else:
        style = "ocean"
    return f"terrain_generator/water_{style}_{r:02x}{g:02x}{b:02x}"


def build_wrapped_water_vmt_text(
    base_water_material: str,
    fog_color: str,
) -> str:
    """Return a Source-2013 DX9 Water VMT using our packed sky-tinted generic cubemap & rich depth fog."""

    cubemap = water_cubemap_texture_name(fog_color)
    low = base_water_material.lower()
    if "tropical" in low:
        normal = "common/nature/water/emp_water_01_normal"
        bottom = "common/nature/water/emp_water_01_lake_beneath"
        water_fog_rgb = "22 58 64"
        fog_end = "320"
        refract_tint = "[0.90 0.96 0.94]"
        reflect_tint = "[0.92 0.96 0.98]"
    elif "lake" in low:
        normal = "common/nature/water/emp_water_01_normal"
        bottom = "common/nature/water/emp_water_01_lake_beneath"
        water_fog_rgb = "34 44 42"
        fog_end = "256"
        refract_tint = "[0.88 0.92 0.90]"
        reflect_tint = "[0.90 0.94 0.96]"
    else:
        normal = "nature/water/water_ocean_normal_anim"
        bottom = "nature/water/water_ocean_beneath"
        water_fog_rgb = "24 44 56"
        fog_end = "340"
        refract_tint = "[0.84 0.90 0.92]"
        reflect_tint = "[0.90 0.94 0.96]"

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


@lru_cache(maxsize=32)
def generate_water_cubemap_vtf_bytes(r: int, g: int, b: int, size: int = 32) -> bytes:
    """Encode a Source VTF v7.2 7-face DXT1 sky cubemap (exact binary match to ``cubemap_generic.vtf``)."""

    n = int(size)
    if n < 4 or (n & (n - 1)) != 0:
        raise ValueError(f"cubemap size must be a power of two >= 4, got {n}")
    horizon = np.array([float(r), float(g), float(b)], dtype=np.float32)
    zenith = np.clip(horizon * np.array([0.62, 0.78, 1.04], dtype=np.float32) + np.array([10.0, 18.0, 32.0], dtype=np.float32), 0.0, 255.0)
    nadir = np.clip(horizon * np.array([0.24, 0.32, 0.36], dtype=np.float32), 8.0, 90.0)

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

    refl = horizon / 255.0
    hdr = bytearray(_VTF_HEADER_SIZE)
    struct.pack_into("<4sIIIHHIHH", hdr, 0, b"VTF\x00", 7, 2, _VTF_HEADER_SIZE, n, n, _VTF_CUBEMAP_FLAGS, 1, 0)
    struct.pack_into("<3f", hdr, 32, float(refl[0]), float(refl[1]), float(refl[2]))
    struct.pack_into("<fiB", hdr, 48, 1.0, _VTF_FMT_DXT1, len(mip_levels))
    struct.pack_into("<iBBH", hdr, 57, _VTF_FMT_NONE, 0, 0, 1)

    payload = [bytes(hdr)]
    for face_list in reversed(mip_levels):
        payload.extend(face_list)
    return b"".join(payload)


__all__ = [
    "build_wrapped_water_vmt_text",
    "generate_water_cubemap_vtf_bytes",
    "water_cubemap_texture_name",
    "water_material_name_for",
]
