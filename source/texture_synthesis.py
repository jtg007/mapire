"""Large non-repeating terrain textures synthesised from the official Empires textures.

``WorldVertexTransition`` applies one ``$seamless_scale`` to both blend layers, so a stock cliff texture cannot
repeat less often without blurring the grass.  These 4096 px textures cover 1280 HU instead of 640 HU at the same
texel density: random crops of the stock texture are blended on a periodic lattice (histogram-preserving blending
after Heitz & Neyret 2018), which keeps the original look and leaves no recurring feature inside the tile.

Everything is deterministic NumPy; the stock pixels are read from the user's own game installation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
import struct

import numpy as np

from core.app_paths import user_cache_dir
from core.native_backend import get_native_submodule

from .pbr_textures import (
    VTF_DXT5_FLAGS,
    VTF_FLAG_NORMAL,
    _renormalize_normal_rgb_f32,
    encode_dxt5,
    encode_vtf_dxt5_mipmapped,
    nearest_pot_capped,
    prepare_pbr_texture,
)
from .procedural_textures import _fbm_periodic
from .skybox_2d import _encode_dxt1_python
from .vtf_read import read_header, read_vtf_mip

_VTF_FMT_DXT1 = 13
# TRILINEAR (0x0002) | ANISOTROPIC (0x0010)
_VTF_FLAGS = 0x0002 | 0x0010
# Source SDK 2013 TEXTUREFLAGS_SSBUMP (matches 100% of Empires stock *_ssbump.vtf assets)
VTF_FLAG_SSBUMP = 0x08000000
VTF_SSBUMP_FLAGS = _VTF_FLAGS | VTF_FLAG_SSBUMP
_VTF_LOWRES_MAX_DIM = 16
_VTF_CACHE_FORMAT_TAG = "vtf72_lowres16_ssbump"
_LUT_SIZE = 1024


def _gaussian_quantiles(count: int) -> np.ndarray:
    """Standard-normal quantiles at ``(i + 0.5) / count`` (Acklam's central/tail rational approximation)."""

    from statistics import NormalDist

    normal = NormalDist()
    return np.array([normal.inv_cdf((index + 0.5) / count) for index in range(count)], dtype=np.float32)


def _fast_power(base: np.ndarray, exponent: float) -> np.ndarray:
    """Fast exact-or-equivalent float32 power avoiding transcendental powf for common exponents."""

    if exponent == 3.0:
        return base * base * base
    if exponent == 4.0:
        b2 = base * base
        return b2 * b2
    if exponent == 6.0:
        b2 = base * base
        return b2 * b2 * b2
    if exponent == 7.0:
        b2 = base * base
        return b2 * b2 * b2 * base
    if exponent == 3.5:
        return base * base * base * np.sqrt(base)
    return base ** np.float32(exponent)


def synthesize_tile(exemplar: np.ndarray, size: int, *, cells: int, seed: int, sharpness: float = 4.0) -> np.ndarray:
    """Return a periodic ``(size, size, 3)`` float32 texture that looks like ``exemplar`` without repeating it.

    ``cells`` lattice cells per axis each show a different random crop at the exemplar's own pixel density.
    Higher ``sharpness`` narrows the blend zones, which keeps cracks and ledges intact.
    """

    source = np.asarray(exemplar, dtype=np.float32)[..., :3]
    height, width = source.shape[:2]
    # Work in decorrelated colour axes so that the per-channel histogram transform cannot invent new hues.
    mean = source.reshape(-1, 3).mean(axis=0, dtype=np.float64).astype(np.float32)
    centred = source.reshape(-1, 3) - mean
    _values, axes = np.linalg.eigh(np.cov(centred[:: max(1, centred.shape[0] // 262144)], rowvar=False).astype(np.float64))
    axes = axes.astype(np.float32)
    coords = centred @ axes
    quantiles = _gaussian_quantiles(_LUT_SIZE)
    levels = (np.arange(_LUT_SIZE) + 0.5) / _LUT_SIZE
    luts = [np.quantile(coords[:, channel], levels).astype(np.float32) for channel in range(3)]
    gaussian = np.stack(
        [np.interp(coords[:, channel], luts[channel], quantiles) for channel in range(3)], axis=-1
    ).astype(np.float32).reshape(height, width, 3)

    rng = np.random.default_rng(seed)
    # Relative shifts: a small preview shows the same crops as the full texture.
    shift_y = (rng.random((cells, cells)) * height).astype(np.int32)
    shift_x = (rng.random((cells, cells)) * width).astype(np.int32)
    position = (np.arange(size, dtype=np.float32) + np.float32(0.5)) * np.float32(cells / size)
    # Wobble the lattice so that blend zones are not straight lines.
    wobble_x = (_fbm_periodic(size, size, ((2 * cells, 2 * cells, 0.6), (5 * cells, 5 * cells, 0.4)), seed + 11) - np.float32(0.5)) * np.float32(0.9)
    wobble_y = (_fbm_periodic(size, size, ((2 * cells, 2 * cells, 0.6), (5 * cells, 5 * cells, 0.4)), seed + 23) - np.float32(0.5)) * np.float32(0.9)
    out = np.empty((size, size, 3), dtype=np.float32)
    columns = np.arange(size, dtype=np.int32)
    band = max(64, size // 16)
    axes_t = axes.T
    for start in range(0, size, band):
        rows = np.arange(start, min(start + band, size), dtype=np.int32)
        u = position[None, :] + wobble_x[rows]
        v = position[rows][:, None] + wobble_y[rows]
        cell_x = np.floor(u).astype(np.int32)
        cell_y = np.floor(v).astype(np.int32)
        fx = u - cell_x
        fy = v - cell_y
        wx = (_fast_power(np.float32(1.0) - fx, sharpness), _fast_power(fx, sharpness))
        wy = (_fast_power(np.float32(1.0) - fy, sharpness), _fast_power(fy, sharpness))
        ix_pair = (cell_x % cells, (cell_x + 1) % cells)
        iy_pair = (cell_y % cells, (cell_y + 1) % cells)
        total = np.zeros((rows.size, size, 3), dtype=np.float32)
        energy = np.zeros((rows.size, size), dtype=np.float32)
        for dy in (0, 1):
            iy = iy_pair[dy]
            wy_d = wy[dy]
            for dx in (0, 1):
                weight = wx[dx] * wy_d
                ix = ix_pair[dx]
                sample = gaussian[(rows[:, None] + shift_y[iy, ix]) % height, (columns[None, :] + shift_x[iy, ix]) % width]
                total += weight[..., None] * sample
                energy += weight * weight
        inv_norm = np.float32(1.0) / np.sqrt(np.maximum(energy, np.float32(1e-20)))
        total *= inv_norm[..., None]
        for channel in range(3):
            total[..., channel] = np.interp(total[..., channel], quantiles, luts[channel])
        out[rows] = total @ axes_t + mean
    return out


def _periodic_blur(image: np.ndarray, radius: int) -> np.ndarray:
    """Three wrapped box passes per axis (close to a Gaussian), so tiles stay seamless."""

    out = np.asarray(image, dtype=np.float32)
    width = 2 * radius + 1
    inv_width = 1.0 / width
    if out.ndim == 2:
        for _ in range(3):
            padded = np.pad(out, ((radius + 1, radius), (0, 0)), mode="wrap")
            total = np.cumsum(padded, axis=0, dtype=np.float64)
            out = ((total[width:] - total[:-width]) * inv_width).astype(np.float32)
        for _ in range(3):
            padded = np.pad(out, ((0, 0), (radius + 1, radius)), mode="wrap")
            total = np.cumsum(padded, axis=1, dtype=np.float64)
            out = ((total[:, width:] - total[:, :-width]) * inv_width).astype(np.float32)
        return out
    for axis in (0, 1):
        pad_spec = [(0, 0)] * out.ndim
        pad_spec[axis] = (radius + 1, radius)
        for _ in range(3):
            padded = np.pad(out, pad_spec, mode="wrap")
            total = np.cumsum(padded, axis=axis, dtype=np.float64)
            hi = [slice(None)] * out.ndim
            lo = [slice(None)] * out.ndim
            hi[axis] = slice(width, None)
            lo[axis] = slice(None, -width)
            out = ((total[tuple(hi)] - total[tuple(lo)]) * inv_width).astype(np.float32)
    return out


def _upsample_periodic(image: np.ndarray, factor: int) -> np.ndarray:
    """Bilinear magnification with wrap-around edges."""

    out = np.asarray(image, dtype=np.float32)
    for axis in (0, 1):
        count = out.shape[axis]
        position = (np.arange(count * factor) + 0.5) / factor - 0.5
        low = np.floor(position).astype(np.int64)
        shape = [1, 1, 1]
        shape[axis] = -1
        fraction = (position - low).astype(np.float32).reshape(shape)
        out = out.take(low % count, axis=axis) * (1.0 - fraction) + out.take((low + 1) % count, axis=axis) * fraction
    return out


def grade_canyon_rock(rock: np.ndarray, detail: np.ndarray, *, seed: int) -> np.ndarray:
    """Add crisp stone grain from ``detail`` to the large cracks and ledges of ``rock``.

    Variation stays isotropic on purpose: ``$seamless_scale`` turns the texture by 90 degrees between walls
    facing X and Y, so baked strata would run vertically on half of all cliffs.
    """

    size = rock.shape[0]
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    grain = detail @ weights
    grain = grain - _periodic_blur(grain, max(2, size // 170))
    grain = np.clip(grain / max(float(grain.std(dtype=np.float64)), 1e-3), -3.0, 2.5)
    luma = rock @ weights
    mean = float(luma.mean(dtype=np.float64))
    relief = luma - _periodic_blur(luma, max(2, size // 40))
    blotch = _fbm_periodic(size, size, ((3, 3, 0.45), (7, 7, 0.30), (15, 15, 0.15), (31, 31, 0.10)), seed) - 0.5
    shade = 1.0 + 0.13 * grain + 0.42 * relief / max(mean, 1.0) + 0.24 * blotch
    warm = np.array([0.84, 0.80, 0.76], dtype=np.float32)
    return rock * warm * np.clip(shade, 0.32, 1.65)[..., None]


def grade_terrain_albedo(
    rgb: np.ndarray,
    *,
    seed: int,
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
    macro_luma_amp: float = 0.20,
    macro_hue_amp: float = 0.06,
    micro_contrast: float = 0.12,
) -> np.ndarray:
    """Apply natural outdoor albedo grounding and isotropic multi-scale macro variation.

    Breaks up mid-distance waffle/checkerboard repetition on large open valleys and distant
    3D-skybox slopes while keeping every texture strictly periodic and direction-invariant.
    """

    size = rgb.shape[0]
    image = np.asarray(rgb, dtype=np.float32)
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    luma = image @ weights
    mean_luma = max(float(luma.mean(dtype=np.float64)), 1.0)

    # Low-frequency isotropic organic blotches (2..11 cycles per 1280 HU tile -> ~115..640 HU patches).
    macro_luma = _fbm_periodic(size, size, ((2, 2, 0.46), (5, 5, 0.34), (11, 11, 0.20)), seed + 17) - 0.5
    macro_warm = _fbm_periodic(size, size, ((3, 3, 0.58), (7, 7, 0.42)), seed + 43) - 0.5
    # Gentle local relief enhancement without inventing directional stripes.
    detail_relief = (luma - _periodic_blur(luma, max(2, size // 64))) / mean_luma

    shade = 1.0 + float(macro_luma_amp) * 2.0 * macro_luma + float(micro_contrast) * detail_relief
    tint_vec = np.array(tint, dtype=np.float32)
    # Subtle warm/cool mineral or dry-grass/moss shift along the independent macro_warm field.
    hue_shift = np.stack(
        (
            1.0 + float(macro_hue_amp) * macro_warm,
            1.0 + float(macro_hue_amp) * 0.25 * macro_warm,
            1.0 - float(macro_hue_amp) * macro_warm,
        ),
        axis=-1,
    )
    return np.clip(image * tint_vec * hue_shift * np.clip(shade, 0.55, 1.45)[..., None], 0.0, 255.0)


def _compute_ssbump_from_albedo_python(
    rgb: np.ndarray,
    *,
    strength: float = 2.4,
    ao_strength: float = 0.22,
    out_size: int = 1024,
) -> np.ndarray:
    """Pure-NumPy reference for Source-2013 energy-conserving HL2 3-basis ``$ssbump 1`` synthesis."""

    image = np.asarray(rgb, dtype=np.float32)[..., :3]
    # Box-downsample cleanly to out_size (power of two) for crisp yet compact SSBump VTFs.
    while image.shape[0] > max(64, int(out_size)):
        image = 0.25 * (image[0::2, 0::2] + image[1::2, 0::2] + image[0::2, 1::2] + image[1::2, 1::2])
    size = image.shape[0]
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    luma = image @ weights
    # Strip low-frequency color blotches so normals capture physical rock/soil micro-relief only.
    fine = luma - _periodic_blur(luma, max(2, size // 64))
    mid = _periodic_blur(luma, max(1, size // 256)) - _periodic_blur(luma, max(4, size // 24))
    height = 0.65 * fine + 0.35 * mid
    std = max(float(height.std(dtype=np.float64)), 1e-3)
    height = np.clip(height / std, -3.5, 3.5)

    # Periodic central differences (Sobel-like smooth gradient).
    gx = 0.5 * (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1))
    gy = 0.5 * (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0))
    nx = -gx * float(strength)
    ny = -gy * float(strength)
    nz = np.ones_like(nx, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    # Valve Source HL2 orthonormal 3-basis radiosity vectors (utils/height2ssbump).
    b0x, b0y, b0z = 0.81649658, 0.0, 0.57735027
    b1x, b1y, b1z = -0.40824829, 0.70710678, 0.57735027
    b2x, b2y, b2z = -0.40824829, -0.70710678, 0.57735027

    w0 = np.maximum(0.0, nx * b0x + ny * b0y + nz * b0z) ** 2
    w1 = np.maximum(0.0, nx * b1x + ny * b1y + nz * b1z) ** 2
    w2 = np.maximum(0.0, nx * b2x + ny * b2y + nz * b2z) ** 2
    wsum = np.maximum(w0 + w1 + w2, 1e-6)
    w0 /= wsum
    w1 /= wsum
    w2 /= wsum

    # Subtle crevice self-occlusion: recessed cracks darken slightly, ridges stay ~0.96.
    crevice = np.clip(-height * 0.25, 0.0, 1.0)
    ao = np.clip(0.95 - float(ao_strength) * crevice, 0.62, 0.98)

    out = np.stack((w0 * ao, w1 * ao, w2 * ao), axis=-1) * 255.0
    return np.round(np.clip(out, 0.0, 255.0)).astype(np.uint8)


def compute_ssbump_from_albedo(
    rgb: np.ndarray,
    *,
    strength: float = 2.4,
    ao_strength: float = 0.22,
    out_size: int = 1024,
) -> np.ndarray:
    """Synthesize a Source-2013 energy-conserving HL2 3-basis ``$ssbump 1`` map from a periodic albedo.

    Uses only high/mid-frequency luminance detail (filtering out macro color blotches so large
    tonal patches never warp surface normals) and projects unit normals onto Valve's orthonormal
    radiosity basis ``B0..B2``, storing ``(N·B_i)^2 * AO`` so flat surfaces sum to ``~0.92``
    (matching Empires' official ``silk_*_ssbump.vtf`` maps with zero brightness inflation).
    """

    native_textures = get_native_submodule("textures")
    if native_textures is not None:
        arr = np.asarray(rgb)
        if (
            arr.ndim == 3
            and arr.shape[0] == arr.shape[1]
            and arr.shape[2] >= 3
            and arr.shape[0] >= 1
            and (arr.shape[0] & (arr.shape[0] - 1)) == 0
        ):
            rgb_u8 = (
                np.ascontiguousarray(arr[..., :3], dtype=np.uint8)
                if arr.dtype == np.uint8
                else np.ascontiguousarray(np.round(np.clip(arr[..., :3], 0.0, 255.0)), dtype=np.uint8)
            )
            return np.asarray(
                native_textures.compute_ssbump_from_albedo(
                    rgb_u8,
                    float(strength),
                    float(ao_strength),
                    int(out_size),
                ),
                dtype=np.uint8,
            )
    return _compute_ssbump_from_albedo_python(rgb, strength=strength, ao_strength=ao_strength, out_size=out_size)


def _encode_vtf_dxt1_mipmapped_python(
    rgb: np.ndarray,
    *,
    flags: int = _VTF_FLAGS,
    lowres_max: int = _VTF_LOWRES_MAX_DIM,
    normal_map: bool = False,
) -> bytes:
    """Pure-NumPy VTF 7.2 DXT1 mipmapped reference encoder."""

    image = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 255.0)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected a power-of-two RGB image, got {image.shape}")
    h, w, _ = image.shape
    if h < 1 or w < 1 or (h & (h - 1)) != 0 or (w & (w - 1)) != 0:
        raise ValueError(f"expected a power-of-two RGB image, got {image.shape}")
    reflectivity = image.reshape(-1, 3).mean(axis=0, dtype=np.float64) / 255.0
    low_fmt = -1
    low_w = 0
    low_h = 0
    low_res_bytes = b""
    mips: list[bytes] = []
    while True:
        ch, cw = image.shape[0], image.shape[1]
        pad_h = max(0, 4 - ch)
        pad_w = max(0, 4 - cw)
        block = image if (pad_h == 0 and pad_w == 0) else np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        encoded = _encode_dxt1_python(np.round(block).astype(np.uint8))
        mips.append(encoded)
        if lowres_max > 0 and low_fmt == -1 and cw <= lowres_max and ch <= lowres_max:
            low_fmt = _VTF_FMT_DXT1
            low_w, low_h = cw, ch
            low_res_bytes = encoded
        if ch == 1 and cw == 1:
            break
        if ch > 1 and cw > 1:
            image = 0.25 * (image[0::2, 0::2] + image[1::2, 0::2] + image[0::2, 1::2] + image[1::2, 1::2])
        elif ch > 1:
            image = 0.5 * (image[0::2, :] + image[1::2, :])
        else:
            image = 0.5 * (image[:, 0::2] + image[:, 1::2])
        if normal_map:
            image = _renormalize_normal_rgb_f32(image)
    header = bytearray(80)
    struct.pack_into("<4sIIIHHIHH", header, 0, b"VTF\x00", 7, 2, 80, w, h, int(flags), 1, 0)
    struct.pack_into("<3f", header, 32, *(float(value) for value in reflectivity))
    struct.pack_into("<fiB", header, 48, 1.0, _VTF_FMT_DXT1, len(mips))
    struct.pack_into("<iBBH", header, 57, low_fmt, low_w, low_h, 1)
    return bytes(header) + low_res_bytes + b"".join(reversed(mips))


def encode_vtf_dxt1_mipmapped(
    rgb: np.ndarray,
    *,
    flags: int = _VTF_FLAGS,
    lowres_max: int = _VTF_LOWRES_MAX_DIM,
    normal_map: bool = False,
) -> bytes:
    """Encode a power-of-two RGB image as VTF 7.2 DXT1 with low-res thumbnail and full mip chain.

    Embedding the DXT1 low-resolution thumbnail (matching Valve's ``vtex`` and Empires' stock terrain VTFs) is
    critical for Source Engine runtime impact effects: ``client.dll``'s ``GetColorForSurface`` calls
    ``engine->TraceLineMaterialAndLighting`` -> ``CTexture::GetLowResColorSample``, which leaves ``baseColor``
    untouched as raw ``trace->endpos`` world coordinates when ``lowResImageWidth == 0``, producing neon purple /
    black / corrupted bullet impact dust and debris particles.
    """

    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected a power-of-two RGB image, got {arr.shape}")
    h, w, _ = arr.shape
    if h < 1 or w < 1 or (h & (h - 1)) != 0 or (w & (w - 1)) != 0:
        raise ValueError(f"expected a power-of-two RGB image, got {arr.shape}")

    native_textures = get_native_submodule("textures")
    if native_textures is not None:
        rgb_u8 = (
            np.ascontiguousarray(arr, dtype=np.uint8)
            if arr.dtype == np.uint8
            else np.ascontiguousarray(np.round(np.clip(arr, 0.0, 255.0)), dtype=np.uint8)
        )
        return bytes(
            native_textures.encode_vtf_dxt1_mipmapped(
                rgb_u8,
                int(flags),
                int(lowres_max),
                bool(normal_map),
            )
        )
    return _encode_vtf_dxt1_mipmapped_python(arr, flags=flags, lowres_max=lowres_max, normal_map=normal_map)


@dataclass(frozen=True)
class SynthesizedTexture:
    """Recipe for one generated texture; bump the ``_vN`` suffix of its name whenever the pixels change."""

    source: str
    size: int
    cells: int
    sharpness: float
    seed: int
    detail_source: str | None = None  # second stock texture whose fine grain ``grade_canyon_rock`` adds
    magnify: int = 1  # enlarge a low-resolution source to the output's texel density
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    macro_luma_amp: float = 0.20
    macro_hue_amp: float = 0.06
    micro_contrast: float = 0.12
    ssbump_strength: float = 2.0


GRASS_TEXTURE = "terrain_generator/meadow_grass_v3"
CANYON_ROCK_TEXTURE = "terrain_generator/canyon_rock_v3"
EARTH_TEXTURE = "terrain_generator/earth_v4"
COAST_ROCK_TEXTURE = "terrain_generator/coast_rock_v3"
COAST_SAND_TEXTURE = "terrain_generator/coast_sand_v3"
ALPINE_SNOW_TEXTURE = "terrain_generator/alpine_snow_v3"
ALPINE_ROCK_TEXTURE = "terrain_generator/alpine_rock_v3"
ALPINE_ROAD_TEXTURE = "terrain_generator/alpine_road_v3"
MESA_FLOOR_TEXTURE = "terrain_generator/mesa_floor_v3"
MESA_CLIFF_TEXTURE = "terrain_generator/mesa_cliff_v3"
MESA_ROAD_TEXTURE = "terrain_generator/mesa_road_v3"


def ssbump_texture_name(albedo_name: str) -> str:
    """Return the companion Source-2013 ``$ssbump 1`` texture path for a synthesized albedo."""

    return f"{albedo_name}_ssbump"


GRASS_SSBUMP = ssbump_texture_name(GRASS_TEXTURE)
CANYON_ROCK_SSBUMP = ssbump_texture_name(CANYON_ROCK_TEXTURE)
EARTH_SSBUMP = ssbump_texture_name(EARTH_TEXTURE)
COAST_ROCK_SSBUMP = ssbump_texture_name(COAST_ROCK_TEXTURE)
COAST_SAND_SSBUMP = ssbump_texture_name(COAST_SAND_TEXTURE)
ALPINE_SNOW_SSBUMP = ssbump_texture_name(ALPINE_SNOW_TEXTURE)
ALPINE_ROCK_SSBUMP = ssbump_texture_name(ALPINE_ROCK_TEXTURE)
ALPINE_ROAD_SSBUMP = ssbump_texture_name(ALPINE_ROAD_TEXTURE)
MESA_FLOOR_SSBUMP = ssbump_texture_name(MESA_FLOOR_TEXTURE)
MESA_CLIFF_SSBUMP = ssbump_texture_name(MESA_CLIFF_TEXTURE)
MESA_ROAD_SSBUMP = ssbump_texture_name(MESA_ROAD_TEXTURE)

# ``size`` keeps the texel density of the stock texture at twice its repeat distance (1280 HU vs 640 HU).
# Natural outdoor albedos & isotropic macro patches are calibrated against gm_fork's dark rich
# forest-floor/granite baseline so HDR daylight stays grounded and free of mid-distance grid tiling.
SYNTHESIZED_TEXTURES: dict[str, SynthesizedTexture] = {
    GRASS_TEXTURE: SynthesizedTexture(
        "johnshandy/world/isle_hilltopgrass01", 4096, 5, 3.0, 7,
        tint=(0.82, 0.85, 0.90), macro_luma_amp=0.22, macro_hue_amp=0.10, micro_contrast=0.14, ssbump_strength=1.5,
    ),
    CANYON_ROCK_TEXTURE: SynthesizedTexture(
        "generic/l04/l04_cliff_a01", 4096, 5, 7.0, 3,
        detail_source="silk/silk_rock_04a", magnify=2,
        tint=(1.0, 1.0, 1.0), macro_luma_amp=0.0, macro_hue_amp=0.0, micro_contrast=0.0, ssbump_strength=2.8,
    ),
    EARTH_TEXTURE: SynthesizedTexture(
        "generic/l01/l01_earth_01", 2048, 5, 3.0, 13,
        # Stock l01_earth_01 is very dark wet mud (~RGB [40,33,16]); lift to warm loamy earth
        # (~RGB [68,57,33]) harmonized with country_dirt_track (~[71,62,40]) & meadow_grass_v3.
        tint=(1.68, 1.76, 2.05), macro_luma_amp=0.18, macro_hue_amp=0.06, micro_contrast=0.14, ssbump_strength=1.9,
    ),
    COAST_ROCK_TEXTURE: SynthesizedTexture(
        "johnshandy/world/keefrock07", 2048, 4, 6.0, 17,
        tint=(0.76, 0.78, 0.80), macro_luma_amp=0.24, macro_hue_amp=0.06, micro_contrast=0.20, ssbump_strength=2.8,
    ),
    COAST_SAND_TEXTURE: SynthesizedTexture(
        "johnshandy/world/keefsand01", 2048, 5, 3.0, 19,
        tint=(0.82, 0.81, 0.79), macro_luma_amp=0.16, macro_hue_amp=0.05, micro_contrast=0.10, ssbump_strength=1.3,
    ),
    ALPINE_SNOW_TEXTURE: SynthesizedTexture(
        "common/emp_snow/snowfloor003b", 1024, 5, 3.0, 29,
        tint=(0.93, 0.95, 0.98), macro_luma_amp=0.14, macro_hue_amp=0.03, micro_contrast=0.08, ssbump_strength=1.2,
    ),
    ALPINE_ROCK_TEXTURE: SynthesizedTexture(
        "maps/emp_chain/silk_rock9bb", 4096, 4, 6.0, 31,
        tint=(0.82, 0.84, 0.87), macro_luma_amp=0.24, macro_hue_amp=0.05, micro_contrast=0.22, ssbump_strength=2.8,
    ),
    ALPINE_ROAD_TEXTURE: SynthesizedTexture(
        "common/road/roadfloor06", 2048, 5, 3.5, 37,
        tint=(0.92, 0.93, 0.95), macro_luma_amp=0.18, macro_hue_amp=0.04, micro_contrast=0.14, ssbump_strength=1.8,
    ),
    MESA_FLOOR_TEXTURE: SynthesizedTexture(
        "nature/ground/ground_dirt_pebbles", 4096, 5, 3.5, 41,
        tint=(0.84, 0.81, 0.78), macro_luma_amp=0.26, macro_hue_amp=0.11, micro_contrast=0.16, ssbump_strength=1.9,
    ),
    MESA_CLIFF_TEXTURE: SynthesizedTexture(
        "nature/cliff/stone_cliff_colorado", 4096, 4, 6.0, 43,
        tint=(0.86, 0.81, 0.77), macro_luma_amp=0.24, macro_hue_amp=0.08, micro_contrast=0.20, ssbump_strength=2.8,
    ),
    MESA_ROAD_TEXTURE: SynthesizedTexture(
        "silk/silk_ground_06b", 4096, 5, 3.0, 47,
        tint=(0.88, 0.86, 0.83), macro_luma_amp=0.20, macro_hue_amp=0.07, micro_contrast=0.14, ssbump_strength=1.9,
    ),
}

SYNTHESIZED_SSBUMP_TO_ALBEDO: dict[str, str] = {
    ssbump_texture_name(name): name for name in SYNTHESIZED_TEXTURES
}

ReadFile = Callable[[str], bytes | None]


def synthesized_texture_cache_dir() -> Path:
    """Return the writable per-user cache directory for synthesized VTF files.

    Resolves via :func:`core.app_paths.user_cache_dir` (``%LOCALAPPDATA%\\Mapire\\Cache\\synthesized_vtf``
    on Windows, ``~/.cache/terrain_generator/synthesized_vtf`` on Linux/macOS) so installed/frozen
    builds never attempt to write cache files into a read-only program directory.
    """

    return user_cache_dir("terrain_generator") / "synthesized_vtf"


def synthesized_cache_filename(
    name: str,
    recipe: SynthesizedTexture,
    source_bytes: bytes,
    detail_bytes: bytes | None = None,
) -> str:
    """Return a deterministic cache filename keyed by recipe parameters and stock source bytes."""

    hasher = hashlib.sha256()
    hasher.update(
        (
            f"{_VTF_CACHE_FORMAT_TAG}|{name}|{recipe.source}|{recipe.size}|{recipe.cells}|{recipe.sharpness:.4f}"
            f"|{recipe.seed}|{recipe.magnify}|{recipe.tint}|{recipe.macro_luma_amp:.4f}|{recipe.macro_hue_amp:.4f}"
            f"|{recipe.micro_contrast:.4f}|{recipe.ssbump_strength:.4f}"
        ).encode("utf-8")
    )
    hasher.update(struct.pack("<Q", len(source_bytes)))
    hasher.update(source_bytes)
    if detail_bytes is not None:
        hasher.update(struct.pack("<Q", len(detail_bytes)))
        hasher.update(detail_bytes)
    safe_name = name.strip("/").replace("/", "__")
    return f"{safe_name}_{recipe.size}_{hasher.hexdigest()[:12]}.vtf"


def synthesize_texture_rgb(name: str, read_file: ReadFile, *, max_size: int | None = None) -> np.ndarray | None:
    """Return generated uint8 RGB pixels, or ``None`` if ``name`` is unknown or its stock source is missing.

    ``max_size`` yields a smaller version with the same layout, fast enough for the editor preview.
    """

    recipe = SYNTHESIZED_TEXTURES.get(name)
    if recipe is None:
        return None
    size = recipe.size
    while max_size is not None and size > max(64, int(max_size)):
        size //= 2

    def layer(source: str, magnify: int, seed: int) -> np.ndarray | None:
        raw = read_file(f"materials/{source}.vtf")
        if raw is None:
            return None
        edge = read_header(raw).width * magnify * size // recipe.size
        exemplar = read_vtf_mip(raw, max_size=max(16, edge))[..., :3]
        if edge > exemplar.shape[0]:
            exemplar = _upsample_periodic(exemplar, edge // exemplar.shape[0])
        return synthesize_tile(exemplar, size, cells=recipe.cells, seed=seed, sharpness=recipe.sharpness)

    rgb = layer(recipe.source, recipe.magnify, recipe.seed)
    if rgb is None:
        return None
    if recipe.detail_source is not None:
        detail = layer(recipe.detail_source, 1, recipe.seed + 50)
        if detail is None:
            return None
        rgb = grade_canyon_rock(rgb, detail, seed=recipe.seed + 101)
    elif recipe.tint != (1.0, 1.0, 1.0) or recipe.macro_luma_amp > 0.0 or recipe.micro_contrast > 0.0:
        rgb = grade_terrain_albedo(
            rgb,
            seed=recipe.seed + 101,
            tint=recipe.tint,
            macro_luma_amp=recipe.macro_luma_amp,
            macro_hue_amp=recipe.macro_hue_amp,
            micro_contrast=recipe.micro_contrast,
        )
    return np.round(np.clip(rgb, 0.0, 255.0)).astype(np.uint8)


def synthesize_ssbump_rgb(
    ssbump_name: str,
    read_file: ReadFile,
    *,
    albedo_rgb: np.ndarray | None = None,
    out_size: int = 1024,
) -> np.ndarray | None:
    """Return uint8 Source-2013 ``$ssbump 1`` RGB pixels for ``ssbump_name``."""

    albedo_name = SYNTHESIZED_SSBUMP_TO_ALBEDO.get(ssbump_name)
    if albedo_name is None:
        return None
    recipe = SYNTHESIZED_TEXTURES[albedo_name]
    source_rgb = albedo_rgb
    if source_rgb is None:
        source_rgb = synthesize_texture_rgb(albedo_name, read_file, max_size=max(out_size, 1024))
    if source_rgb is None:
        return None
    return compute_ssbump_from_albedo(source_rgb, strength=recipe.ssbump_strength, out_size=out_size)


ALPINE_SNOW_BLEND_MODULATE_TEXTURE = "terrain_generator/alpine_snow_blendmodulate_v1"


def synthesize_alpine_blend_modulate_rgb(size: int = 512, *, seed: int = 73) -> np.ndarray:
    """Synthesize a strictly periodic, isotropic Source-2013 ``$blendmodulatetexture`` for alpine snow crusts.

    Source Engine ``WorldVertexTransition`` evaluates:
        ``minb = clamp(G - R, 0.01, 0.98)``
        ``maxb = clamp(G + R, minb + 0.01, 0.99)``
        ``alpha = smoothstep(minb, maxb, vertex_alpha)``
    - Green channel (``G``): multi-octave fractured crystalline snow-crust & granite-crevice threshold mask
      spanning ``[0.12, 0.88]`` so snow/rock boundaries snap along crisp angular mineral/ice edges.
    - Red channel (``R``): tight feather half-width spanning ``[0.04, 0.11]`` (zero mushy grey gradients).
    - Blue channel (``B``): ``0`` (unused by Source blend modulation).
    Strictly isotropic (no horizontal strata) so ``$seamless_scale`` 90° X/Y rotations stay artifact-free.
    """

    dim = max(64, int(size))
    # Macro fractured crust pockets + medium angular ice plates + fine crystalline grain (all periodic).
    f_macro = _fbm_periodic(dim, dim, ((3, 3, 0.52), (6, 6, 0.30), (12, 12, 0.18)), seed)
    f_ridge_a = 1.0 - np.abs(
        np.float32(2.0) * _fbm_periodic(dim, dim, ((5, 5, 0.55), (11, 11, 0.30), (23, 23, 0.15)), seed + 19)
        - np.float32(1.0)
    )
    f_ridge_b = 1.0 - np.abs(
        np.float32(2.0) * _fbm_periodic(dim, dim, ((8, 8, 0.50), (17, 17, 0.32), (35, 35, 0.18)), seed + 41)
        - np.float32(1.0)
    )
    f_crystal = _fbm_periodic(dim, dim, ((24, 24, 0.55), (48, 48, 0.45)), seed + 67)

    # Combine into fractured angular snow-crust height (high contrast between rock ribs & snow crevices).
    crust = (
        np.float32(0.42) * f_macro
        + np.float32(0.28) * (f_ridge_a * f_ridge_a)
        + np.float32(0.18) * (f_ridge_b * f_ridge_b)
        + np.float32(0.12) * f_crystal
    )
    lo = float(np.percentile(crust, 2.0))
    hi = float(np.percentile(crust, 98.0))
    norm_g = np.clip((crust - np.float32(lo)) / np.float32(max(hi - lo, 1e-4)), np.float32(0.0), np.float32(1.0))
    # S-curve contrast boost so snow crust snaps sharply along mineral fractures instead of soft blobs.
    sharp_g = norm_g * norm_g * (np.float32(3.0) - np.float32(2.0) * norm_g)
    g_val = np.float32(0.12) + np.float32(0.76) * (np.float32(0.45) * norm_g + np.float32(0.55) * sharp_g)

    # Tight feather half-width in Red channel: crisp 0.045..0.105 crystalline transition band.
    r_noise = _fbm_periodic(dim, dim, ((4, 4, 0.58), (10, 10, 0.42)), seed + 97)
    r_val = np.float32(0.045) + np.float32(0.060) * r_noise

    out = np.zeros((dim, dim, 3), dtype=np.uint8)
    out[..., 0] = np.round(np.clip(r_val * np.float32(255.0), 8.0, 240.0)).astype(np.uint8)
    out[..., 1] = np.round(np.clip(g_val * np.float32(255.0), 16.0, 240.0)).astype(np.uint8)
    return out


@lru_cache(maxsize=1)
def alpine_blend_modulate_vtf_bytes() -> bytes:
    """Return mipmapped DXT1 VTF 7.2 bytes for ``terrain_generator/alpine_snow_blendmodulate_v1``."""

    return encode_vtf_dxt1_mipmapped(synthesize_alpine_blend_modulate_rgb(512), flags=_VTF_FLAGS)


__all__ = [
    "ALPINE_ROAD_SSBUMP",
    "ALPINE_ROAD_TEXTURE",
    "ALPINE_ROCK_SSBUMP",
    "ALPINE_ROCK_TEXTURE",
    "ALPINE_SNOW_BLEND_MODULATE_TEXTURE",
    "ALPINE_SNOW_SSBUMP",
    "ALPINE_SNOW_TEXTURE",
    "CANYON_ROCK_SSBUMP",
    "CANYON_ROCK_TEXTURE",
    "COAST_ROCK_SSBUMP",
    "COAST_ROCK_TEXTURE",
    "COAST_SAND_SSBUMP",
    "COAST_SAND_TEXTURE",
    "EARTH_SSBUMP",
    "EARTH_TEXTURE",
    "GRASS_SSBUMP",
    "GRASS_TEXTURE",
    "MESA_CLIFF_SSBUMP",
    "MESA_CLIFF_TEXTURE",
    "MESA_FLOOR_SSBUMP",
    "MESA_FLOOR_TEXTURE",
    "MESA_ROAD_SSBUMP",
    "MESA_ROAD_TEXTURE",
    "SYNTHESIZED_SSBUMP_TO_ALBEDO",
    "SYNTHESIZED_TEXTURES",
    "SynthesizedTexture",
    "VTF_DXT5_FLAGS",
    "VTF_FLAG_NORMAL",
    "VTF_FLAG_SSBUMP",
    "VTF_SSBUMP_FLAGS",
    "alpine_blend_modulate_vtf_bytes",
    "compute_ssbump_from_albedo",
    "encode_dxt5",
    "encode_vtf_dxt1_mipmapped",
    "encode_vtf_dxt5_mipmapped",
    "grade_canyon_rock",
    "grade_terrain_albedo",
    "nearest_pot_capped",
    "prepare_pbr_texture",
    "ssbump_texture_name",
    "synthesize_alpine_blend_modulate_rgb",
    "synthesize_ssbump_rgb",
    "synthesize_texture_rgb",
    "synthesize_tile",
    "synthesized_cache_filename",
    "synthesized_texture_cache_dir",
]
