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
import hashlib
from pathlib import Path
import struct

import numpy as np

from core.app_paths import user_cache_dir

from .procedural_textures import _fbm_periodic
from .skybox_2d import encode_dxt1
from .vtf_read import read_header, read_vtf_mip

_VTF_FMT_DXT1 = 13
# TRILINEAR | ANISOTROPIC
_VTF_FLAGS = 0x0002 | 0x0010
_LUT_SIZE = 1024


def _gaussian_quantiles(count: int) -> np.ndarray:
    """Standard-normal quantiles at ``(i + 0.5) / count`` (Acklam's central/tail rational approximation)."""

    from statistics import NormalDist

    normal = NormalDist()
    return np.array([normal.inv_cdf((index + 0.5) / count) for index in range(count)], dtype=np.float32)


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
    shift_y = (rng.random((cells, cells)) * height).astype(np.int64)
    shift_x = (rng.random((cells, cells)) * width).astype(np.int64)
    position = (np.arange(size, dtype=np.float32) + 0.5) * cells / size
    # Wobble the lattice so that blend zones are not straight lines.
    wobble_x = (_fbm_periodic(size, size, ((2 * cells, 2 * cells, 0.6), (5 * cells, 5 * cells, 0.4)), seed + 11) - 0.5) * 0.9
    wobble_y = (_fbm_periodic(size, size, ((2 * cells, 2 * cells, 0.6), (5 * cells, 5 * cells, 0.4)), seed + 23) - 0.5) * 0.9
    out = np.empty((size, size, 3), dtype=np.float32)
    columns = np.arange(size)
    band = max(64, size // 16)
    for start in range(0, size, band):
        rows = np.arange(start, min(start + band, size))
        u = position[None, :] + wobble_x[rows]
        v = position[rows][:, None] + wobble_y[rows]
        cell_x, cell_y = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        fx, fy = u - cell_x, v - cell_y
        total = np.zeros((rows.size, size, 3), dtype=np.float32)
        energy = np.zeros((rows.size, size), dtype=np.float32)
        for dy in (0, 1):
            for dx in (0, 1):
                weight = ((fx if dx else 1.0 - fx) * (fy if dy else 1.0 - fy)) ** sharpness
                ix, iy = (cell_x + dx) % cells, (cell_y + dy) % cells
                sample = gaussian[(rows[:, None] + shift_y[iy, ix]) % height, (columns[None, :] + shift_x[iy, ix]) % width]
                total += weight[..., None] * sample
                energy += weight * weight
        total /= np.sqrt(np.maximum(energy, 1e-20))[..., None]
        for channel in range(3):
            total[..., channel] = np.interp(total[..., channel], quantiles, luts[channel])
        out[rows] = total @ axes.T + mean
    return out


def _periodic_blur(image: np.ndarray, radius: int) -> np.ndarray:
    """Three wrapped box passes per axis (close to a Gaussian), so tiles stay seamless."""

    out = image
    width = 2 * radius + 1
    for axis in (0, 1):
        for _ in range(3):
            padded = np.concatenate(
                (out.take(range(-radius - 1, 0), axis=axis, mode="wrap"), out, out.take(range(radius), axis=axis)), axis=axis
            )
            total = np.cumsum(padded, axis=axis, dtype=np.float64)
            upper = total.take(range(width, total.shape[axis]), axis=axis)
            lower = total.take(range(0, total.shape[axis] - width), axis=axis)
            out = ((upper - lower) / width).astype(np.float32)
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
    blotch = _fbm_periodic(size, size, ((7, 7, 0.5), (15, 15, 0.3), (31, 31, 0.2)), seed) - 0.5
    shade = 1.0 + 0.11 * grain + 0.38 * relief / mean + 0.10 * blotch
    warm = np.array([0.99, 0.94, 0.87], dtype=np.float32)
    return rock * warm * np.clip(shade, 0.35, 1.7)[..., None]


def encode_vtf_dxt1_mipmapped(rgb: np.ndarray) -> bytes:
    """Encode a square power-of-two RGB image as VTF 7.2 DXT1 with a complete mip chain."""

    image = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 255.0)
    size = image.shape[0]
    if image.shape != (size, size, 3) or size < 4 or size & (size - 1):
        raise ValueError(f"expected a square power-of-two RGB image, got {image.shape}")
    reflectivity = image.reshape(-1, 3).mean(axis=0, dtype=np.float64) / 255.0
    mips: list[bytes] = []
    while True:
        edge = image.shape[0]
        block = image if edge >= 4 else np.pad(image, ((0, 4 - edge), (0, 4 - edge), (0, 0)), mode="edge")
        mips.append(encode_dxt1(np.round(block).astype(np.uint8)))
        if edge == 1:
            break
        image = 0.25 * (image[0::2, 0::2] + image[1::2, 0::2] + image[0::2, 1::2] + image[1::2, 1::2])
    header = bytearray(80)
    struct.pack_into("<4sIIIHHIHH", header, 0, b"VTF\x00", 7, 2, 80, size, size, _VTF_FLAGS, 1, 0)
    struct.pack_into("<3f", header, 32, *(float(value) for value in reflectivity))
    struct.pack_into("<fiB", header, 48, 1.0, _VTF_FMT_DXT1, len(mips))
    struct.pack_into("<iBBH", header, 57, -1, 0, 0, 1)
    return bytes(header) + b"".join(reversed(mips))


@dataclass(frozen=True)
class SynthesizedTexture:
    """Recipe for one generated texture; bump the ``_v1`` suffix of its name whenever the pixels change."""

    source: str
    size: int
    cells: int
    sharpness: float
    seed: int
    detail_source: str | None = None  # second stock texture whose fine grain ``grade_canyon_rock`` adds
    magnify: int = 1  # enlarge a low-resolution source to the output's texel density


GRASS_TEXTURE = "terrain_generator/meadow_grass_v1"
CANYON_ROCK_TEXTURE = "terrain_generator/canyon_rock_v1"
EARTH_TEXTURE = "terrain_generator/earth_v1"
COAST_ROCK_TEXTURE = "terrain_generator/coast_rock_v1"
COAST_SAND_TEXTURE = "terrain_generator/coast_sand_v1"
ALPINE_SNOW_TEXTURE = "terrain_generator/alpine_snow_v1"
ALPINE_ROCK_TEXTURE = "terrain_generator/alpine_rock_v1"
ALPINE_ROAD_TEXTURE = "terrain_generator/alpine_road_v1"
MESA_FLOOR_TEXTURE = "terrain_generator/mesa_floor_v1"
MESA_CLIFF_TEXTURE = "terrain_generator/mesa_cliff_v1"
MESA_ROAD_TEXTURE = "terrain_generator/mesa_road_v1"

# ``size`` keeps the texel density of the stock texture at twice its repeat distance (1280 HU vs 640 HU).
SYNTHESIZED_TEXTURES: dict[str, SynthesizedTexture] = {
    GRASS_TEXTURE: SynthesizedTexture("johnshandy/world/isle_hilltopgrass01", 4096, 5, 3.0, 7),
    CANYON_ROCK_TEXTURE: SynthesizedTexture(
        "generic/l04/l04_cliff_a01", 4096, 5, 7.0, 3, detail_source="silk/silk_rock_04a", magnify=2
    ),
    EARTH_TEXTURE: SynthesizedTexture("generic/l01/l01_earth_01", 2048, 5, 3.0, 13),
    COAST_ROCK_TEXTURE: SynthesizedTexture("johnshandy/world/keefrock07", 2048, 4, 6.0, 17),
    COAST_SAND_TEXTURE: SynthesizedTexture("johnshandy/world/keefsand01", 2048, 5, 3.0, 19),
    ALPINE_SNOW_TEXTURE: SynthesizedTexture("common/emp_snow/snowfloor003b", 1024, 5, 3.0, 29),
    ALPINE_ROCK_TEXTURE: SynthesizedTexture("maps/emp_chain/silk_rock9bb", 4096, 4, 6.0, 31),
    ALPINE_ROAD_TEXTURE: SynthesizedTexture("common/road/roadfloor06", 2048, 5, 3.5, 37),
    MESA_FLOOR_TEXTURE: SynthesizedTexture("nature/ground/ground_dirt_pebbles", 4096, 5, 3.5, 41),
    MESA_CLIFF_TEXTURE: SynthesizedTexture("nature/cliff/stone_cliff_colorado", 4096, 4, 6.0, 43),
    MESA_ROAD_TEXTURE: SynthesizedTexture("silk/silk_ground_06b", 4096, 5, 3.0, 47),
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
        f"{name}|{recipe.source}|{recipe.size}|{recipe.cells}|{recipe.sharpness:.4f}|{recipe.seed}|{recipe.magnify}".encode(
            "utf-8"
        )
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
    return np.round(np.clip(rgb, 0.0, 255.0)).astype(np.uint8)


__all__ = [
    "ALPINE_ROAD_TEXTURE",
    "ALPINE_ROCK_TEXTURE",
    "ALPINE_SNOW_TEXTURE",
    "CANYON_ROCK_TEXTURE",
    "COAST_ROCK_TEXTURE",
    "COAST_SAND_TEXTURE",
    "EARTH_TEXTURE",
    "GRASS_TEXTURE",
    "MESA_CLIFF_TEXTURE",
    "MESA_FLOOR_TEXTURE",
    "MESA_ROAD_TEXTURE",
    "SYNTHESIZED_TEXTURES",
    "SynthesizedTexture",
    "encode_vtf_dxt1_mipmapped",
    "grade_canyon_rock",
    "synthesize_texture_rgb",
    "synthesize_tile",
    "synthesized_cache_filename",
    "synthesized_texture_cache_dir",
]
