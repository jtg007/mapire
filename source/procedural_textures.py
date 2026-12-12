"""Deterministic procedural Source VTF v7.2 textures for Mapire custom terrain/road materials.

Generates high-craft seamless RGBA textures (BGRA8888 VTF v7.2 with complete mipmap chain)
when stock game textures are overly bright, tiled, or lack natural twin-rut road detail.
Pure NumPy + stdlib ``struct`` (cross-platform Windows & Linux, zero external binaries).
"""

from __future__ import annotations

from functools import lru_cache
import struct

import numpy as np

from core.native_backend import get_native_submodule

# VTF v7.2 constants (Source SDK 2013 vtf.h)
_VTF_HEADER_SIZE = 80
_VTF_FMT_BGRA8888 = 12
_VTF_FMT_NONE = -1
# TRILINEAR (0x0002) | ANISOTROPIC (0x0010) | EIGHTBITALPHA (0x2000) | CLAMPT (0x0008)
_VTF_TRACK_FLAGS = 0x0002 | 0x0008 | 0x0010 | 0x2000

COUNTRY_DIRT_TRACK_MATERIAL = "terrain_generator/country_dirt_track"


def _periodic_value_noise(h: int, w: int, freq_y: int, freq_x: int, seed: int) -> np.ndarray:
    """Smooth tileable 2D value noise in [0, 1] with exact periodicity in both X and Y."""

    rng = np.random.default_rng(int(seed))
    grid = rng.random((freq_y, freq_x), dtype=np.float32)
    y = np.linspace(0.0, float(freq_y), h, endpoint=False, dtype=np.float32)
    x = np.linspace(0.0, float(freq_x), w, endpoint=False, dtype=np.float32)
    y0 = np.floor(y).astype(np.int32) % freq_y
    x0 = np.floor(x).astype(np.int32) % freq_x
    y1 = (y0 + 1) % freq_y
    x1 = (x0 + 1) % freq_x
    fy = y - np.floor(y)
    fx = x - np.floor(x)
    # Quintic smoothstep for C2 continuity
    sy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
    sx = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    top = grid[y0[:, None], x0[None, :]] * (1.0 - sx[None, :]) + grid[y0[:, None], x1[None, :]] * sx[None, :]
    bot = grid[y1[:, None], x0[None, :]] * (1.0 - sx[None, :]) + grid[y1[:, None], x1[None, :]] * sx[None, :]
    return top * (1.0 - sy[:, None]) + bot * sy[:, None]


def _fbm_periodic(h: int, w: int, octaves: tuple[tuple[int, int, float], ...], seed: int) -> np.ndarray:
    acc = np.zeros((h, w), dtype=np.float32)
    wsum = 0.0
    for idx, (fy, fx, weight) in enumerate(octaves):
        acc += _periodic_value_noise(h, w, fy, fx, seed + idx * 97) * np.float32(weight)
        wsum += weight
    return acc / np.float32(max(wsum, 1e-6))


def _encode_vtf_bgra8888_mipmapped_python(rgba_u8: np.ndarray, *, flags: int = _VTF_TRACK_FLAGS) -> bytes:
    """Pure-NumPy VTF 7.2 BGRA8888 mipmapped reference encoder."""

    arr = np.ascontiguousarray(rgba_u8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"VTF requires power-of-two RGBA image, got {arr.shape}")
    h, w, _ = arr.shape
    if (h & (h - 1)) != 0 or (w & (w - 1)) != 0 or h < 1 or w < 1:
        raise ValueError(f"VTF requires power-of-two RGBA image, got {arr.shape}")

    # Build full mipmap pyramid from full-res down to 1x1 (box filter), stored smallest-first in VTF!
    mips_largest_first: list[np.ndarray] = [arr]
    cur = arr.astype(np.float32)
    while cur.shape[0] > 1 or cur.shape[1] > 1:
        if cur.shape[0] > 1 and cur.shape[1] > 1:
            # Premultiply alpha during downsample so transparent borders never bleed bright fringes!
            a = cur[..., 3:4] * np.float32(1.0 / 255.0)
            rgb_pm = cur[..., :3] * a
            a_ds = 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])
            rgb_ds = 0.25 * (rgb_pm[0::2, 0::2] + rgb_pm[1::2, 0::2] + rgb_pm[0::2, 1::2] + rgb_pm[1::2, 1::2])
            safe_a = np.maximum(a_ds, np.float32(1e-4))
            # Where alpha is ~0, keep plain average RGB so mip color stays earthy dark
            rgb_plain = 0.25 * (cur[0::2, 0::2, :3] + cur[1::2, 0::2, :3] + cur[0::2, 1::2, :3] + cur[1::2, 1::2, :3])
            rgb_out = np.where(a_ds > np.float32(0.01), rgb_ds / safe_a, rgb_plain)
            cur = np.concatenate([np.clip(rgb_out, 0.0, 255.0), np.clip(a_ds * 255.0, 0.0, 255.0)], axis=-1)
        elif cur.shape[0] > 1:
            cur = 0.5 * (cur[0::2, :] + cur[1::2, :])
        else:
            cur = 0.5 * (cur[:, 0::2] + cur[:, 1::2])
        mips_largest_first.append(np.clip(cur + 0.5, 0.0, 255.0).astype(np.uint8))

    mipmap_count = len(mips_largest_first)
    mean_rgb = arr[..., :3].reshape(-1, 3).mean(axis=0) / 255.0

    # Exact Source SDK 2013 VTFFileHeader_t (7.2, 80 bytes):
    #  0.. 4: signature "VTF\0"
    #  4..12: version[2] (uint32, uint32) = (7, 2)
    # 12..16: headerSize (uint32) = 80
    # 16..20: width (uint16), height (uint16)
    # 20..24: flags (uint32)
    # 24..28: frames (uint16), firstFrame (uint16)
    # 28..32: padding0 (4 bytes)
    # 32..44: reflectivity (3x float32)
    # 44..48: padding1 (4 bytes)
    # 48..52: bumpmapScale (float32) = 1.0
    # 52..56: highResImageFormat (int32) = 12 (BGRA8888)
    # 56..57: mipmapCount (uint8)
    # 57..61: lowResImageFormat (int32) = -1 (NONE)
    # 61..63: lowResImageWidth (uint8) = 0, lowResImageHeight (uint8) = 0
    # 63..65: depth (uint16) = 1
    # 65..80: 15 zero padding bytes (total 80 bytes)
    hdr = bytearray(_VTF_HEADER_SIZE)
    struct.pack_into("<4sIIIHHII", hdr, 0, b"VTF\x00", 7, 2, _VTF_HEADER_SIZE, w, h, int(flags), 1)
    struct.pack_into("<H", hdr, 26, 0)
    struct.pack_into("<3f", hdr, 32, float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2]))
    struct.pack_into("<fiB", hdr, 48, 1.0, _VTF_FMT_BGRA8888, mipmap_count)
    struct.pack_into("<iBBH", hdr, 57, _VTF_FMT_NONE, 0, 0, 1)

    chunks = [bytes(hdr)]
    for mip in reversed(mips_largest_first):
        # Convert RGBA -> BGRA
        bgra = np.ascontiguousarray(mip[..., [2, 1, 0, 3]], dtype=np.uint8)
        chunks.append(bgra.tobytes())
    return b"".join(chunks)


def encode_vtf_bgra8888_mipmapped(rgba_u8: np.ndarray, *, flags: int = _VTF_TRACK_FLAGS) -> bytes:
    """Encode a power-of-two ``(H, W, 4)`` uint8 RGBA image to a valid Source VTF v7.2 with mipmaps."""

    arr = np.ascontiguousarray(rgba_u8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"VTF requires power-of-two RGBA image, got {arr.shape}")
    h, w, _ = arr.shape
    if (h & (h - 1)) != 0 or (w & (w - 1)) != 0 or h < 1 or w < 1:
        raise ValueError(f"VTF requires power-of-two RGBA image, got {arr.shape}")
    native_textures = get_native_submodule("textures")
    if native_textures is not None:
        return bytes(native_textures.encode_vtf_bgra8888_mipmapped(arr, int(flags)))
    return _encode_vtf_bgra8888_mipmapped_python(arr, flags=flags)


def generate_country_dirt_track_rgba(size: int = 512) -> np.ndarray:
    """Generate a photo-organic twin-rut worn country dirt road RGBA texture.

    Designed as a 1:1 drop-in for ``source/path_overlays.py``:
    - Both V halves ``[0.0, 0.5]`` and ``[0.5, 1.0]`` contain detailed track bands.
    - Seamless along U in ``[0.25, 0.75]`` (matched periodic frequencies in multiples of 2)
      with organic tapered fading at ``u -> 0.0`` and ``u -> 1.0`` for line endpoints.
    - Earthy warm-dark loamy soil + fine pebble grit in two compacted vehicle wheel ruts,
      a mossy grassy crown strip down the center, and organically frayed dark-olive edges
      calibrated to blend invisibly into Empires' ``isle_hilltopgrass01`` (ZERO bright halo!).
    """

    h = w = int(size)
    u = np.linspace(0.0, 1.0, w, endpoint=False, dtype=np.float32)[None, :]  # (1, W)
    v_full = np.linspace(0.0, 1.0, h, endpoint=False, dtype=np.float32)[:, None]  # (H, 1)
    # Local V within each half-band [0..1], mirrored slightly between top & bottom halves
    v_band = (v_full * 2.0) % 1.0

    # Multi-scale periodic noise fields (even X frequencies ensure seamless U tiling over [0.25, 0.75]!)
    n_macro = _fbm_periodic(h, w, ((4, 4, 0.55), (8, 8, 0.30), (16, 16, 0.15)), seed=3101)
    n_mid = _fbm_periodic(h, w, ((12, 12, 0.50), (24, 24, 0.32), (48, 48, 0.18)), seed=3109)
    n_grit = _fbm_periodic(h, w, ((32, 32, 0.42), (64, 64, 0.34), (128, 128, 0.24)), seed=3119)
    n_pebble = _periodic_value_noise(h, w, 256, 256, seed=3163)
    # Longitudinal wheel-drag streaks along U (high Y freq, lower X freq)
    n_streak = _fbm_periodic(h, w, ((44, 6, 0.55), (88, 12, 0.45)), seed=3137)

    # Organic lateral wobble of the two vehicle wheel ruts & shoulders
    wobble = (n_macro - 0.5) * 0.075 + (n_mid - 0.5) * 0.032
    vd = v_band - 0.5 + wobble  # centered at 0.0 in [-0.5, +0.5]

    # Two compacted vehicle wheel ruts at vd = ±0.145 (half-width ~0.075), grassy crown at vd = 0
    rut_l = np.exp(-0.5 * ((vd + 0.145) / 0.076) ** 2)
    rut_r = np.exp(-0.5 * ((vd - 0.145) / 0.076) ** 2)
    ruts = np.clip(np.maximum(rut_l, rut_r) * (0.80 + 0.40 * n_streak), 0.0, 1.0)
    center_crown = np.exp(-0.5 * (vd / 0.085) ** 2)
    # Overall road body envelope with deeply frayed organic grassy edges (visible half-width ~0.27 -> 54% of band)
    edge_dist = np.abs(vd) + (n_mid - 0.5) * 0.115 + (n_grit - 0.5) * 0.060
    body = np.clip((0.295 - edge_dist) / 0.132, 0.0, 1.0)
    body = body * body * (3.0 - 2.0 * body)

    # Natural endpoint taper ONLY in u < 0.20 and u > 0.80 (leaves repeating middle [0.25, 0.75] 100% untouched!)
    u_fade_l = np.clip((u - 0.03 + (n_mid - 0.5) * 0.06) / 0.17, 0.0, 1.0)
    u_fade_r = np.clip((0.97 - u + (n_mid - 0.5) * 0.06) / 0.17, 0.0, 1.0)
    u_env = (u_fade_l * u_fade_l * (3.0 - 2.0 * u_fade_l)) * (u_fade_r * u_fade_r * (3.0 - 2.0 * u_fade_r))

    # Alpha: strong compacted soil inside wheel ruts (0.82..0.95), breathable grassy crown (0.34..0.66),
    # tapering organically to 0 along ragged tufts at shoulders & endpoints!
    crown_grass_cut = center_crown * (0.30 + 0.36 * n_macro) * (0.65 + 0.35 * n_mid)
    alpha = body * u_env * np.clip(0.56 + 0.44 * ruts - crown_grass_cut, 0.0, 0.95)
    alpha = np.where(alpha < 0.015, 0.0, alpha)

    # Calibrated earthy palette harmonized with Empires' isle_hilltopgrass01 ([88,95,40]) & l01_earth_01 ([40,32,16]):
    rut_soil = np.array([62.0, 51.0, 35.0], dtype=np.float32)
    dry_earth = np.array([96.0, 82.0, 56.0], dtype=np.float32)
    pebble_hi = np.array([124.0, 112.0, 88.0], dtype=np.float32)
    moss_grass = np.array([72.0, 80.0, 35.0], dtype=np.float32)

    soil_mix = np.clip(0.24 + 0.64 * ruts + 0.22 * (n_streak - 0.5), 0.0, 1.0)[..., None]
    rgb = dry_earth * (1.0 - soil_mix) + rut_soil * soil_mix

    # Crisp fine pebbles & grit speckles inside the worn soil & shoulders
    grit_hi = np.clip((n_grit * 0.65 + n_pebble * 0.35 - 0.58) / 0.30, 0.0, 1.0)[..., None]
    pebbles = grit_hi * (0.45 + 0.55 * ruts[..., None])
    rgb = rgb * (1.0 - pebbles * 0.62) + pebble_hi * (pebbles * 0.62)

    # Subtle dark soil-clod & tire-tread micro-contrast
    clod = np.clip((0.38 - (n_grit * 0.6 + n_pebble * 0.4)) / 0.28, 0.0, 1.0)[..., None]
    rgb *= (1.0 - clod * 0.32)

    # Blend olive grass/moss tufts on the center median strip AND along outer feathered shoulders
    shoulder_moss = np.clip(1.0 - body * 1.15, 0.0, 1.0)
    crown_moss = center_crown * np.clip(0.35 + 0.65 * n_mid, 0.0, 1.0)
    moss_w = np.clip(np.maximum(crown_moss * 0.72, shoulder_moss * 0.85) * (0.55 + 0.45 * n_grit), 0.0, 0.88)[..., None]
    rgb = rgb * (1.0 - moss_w) + moss_grass * moss_w

    # Gentle macro value variation along the track so repeats never look uniform
    rgb *= (0.88 + 0.24 * n_macro[..., None])

    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(rgb + 0.5, 0.0, 255.0).astype(np.uint8)
    rgba[..., 3] = np.clip(alpha * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(rgba)


@lru_cache(maxsize=4)
def country_dirt_track_vtf_bytes(size: int = 512) -> bytes:
    """Return cached Source VTF v7.2 bytes for ``terrain_generator/country_dirt_track``."""

    return encode_vtf_bgra8888_mipmapped(generate_country_dirt_track_rgba(size=size))


def country_dirt_track_vmt_text() -> str:
    """Return Source ``LightmappedGeneric`` overlay VMT for ``terrain_generator/country_dirt_track``."""

    return (
        '"LightmappedGeneric"\n'
        "{\n"
        f'\t"$basetexture" "{COUNTRY_DIRT_TRACK_MATERIAL}"\n'
        '\t"$translucent" "1"\n'
        '\t"$decal" "1"\n'
        '\t"$surfaceprop" "dirt"\n'
        '\t"%keywords" "empires"\n'
        "}\n"
    )


__all__ = [
    "COUNTRY_DIRT_TRACK_MATERIAL",
    "country_dirt_track_vmt_text",
    "country_dirt_track_vtf_bytes",
    "encode_vtf_bgra8888_mipmapped",
    "generate_country_dirt_track_rgba",
]
