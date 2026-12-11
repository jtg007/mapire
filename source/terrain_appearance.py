"""Top-down "as in game" picture of the exported terrain (D-144).

Everything that decides *what* is shown comes from the export itself:

- the terrain materials and per-node blend from :func:`source.empires_starter.starter_surface`,
- the real textures of those materials from the local Empires installation (VPK/loose),
  tiled at the exported 0.25 HU/texel and each VMT's ``$basetexturetransform`` scale,
- sun direction, sun and ambient colour/brightness from the export profile (default or skybox),
- route track decals (``maps/emp_bush/silk_pathway2``) along :func:`core.track_geometry.track_polylines`,
- props at exactly the positions of :func:`core.props.propose_props`.

Light gains are calibrated, not guessed: on the in-game overhead capture
``temp/tg_wave2e_20261130/overhead_clean/tg_wave2d_20261130-overhead.png`` (default light
``245 225 180 450`` / ``175 195 205 170``, sun pitch -45°) sunlit flat grass shows 1.35/1.27/1.08 × the
texture mean and cliff faces in shadow 0.49–0.55 ×, which gives sun gain 1.28 and ambient gain 0.70
at brightness 450/170.  Display-only assumptions: a 3×3 shadow softening, prop colours and their
shadow length.  Nothing here feeds back into core or export.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field as dataclass_field
from functools import lru_cache
import math
from pathlib import Path
import re
import threading
from typing import Protocol
import weakref

import numpy as np

from core import HeightField, ProjectState, TerrainResult
from core.props import PROP_KINDS, PropPlacement, PropSettings, all_prop_placements, propose_props
from core.track_geometry import meander_polyline, track_polylines

from .displacement.builder import BASE_TEXTURE_SCALE
from .empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE, EmpiresStarterProfile, starter_surface
from .material_catalog import MaterialCatalog, MaterialCatalogError
from .path_overlays import (
    TRACK_MATERIAL,
    TRACK_OVERLAY_MEANDER_HU,
    TRACK_REPEAT_U,
    TRACK_V_RANGE,
    TRACK_VISIBLE_WIDTH_FRACTION,
    track_v_range_for_material,
)
from .terrain_materials import custom_terrain_vmt_text, custom_terrain_vtf_bytes
from .texture_synthesis import (
    SYNTHESIZED_SSBUMP_TO_ALBEDO,
    SYNTHESIZED_TEXTURES,
    synthesize_ssbump_rgb,
    synthesize_texture_rgb,
)
from .vtf_read import VTFError, read_header, read_vtf_mip

# Calibrated on the in-game overhead (see module docstring): gain per brightness unit.
SUN_GAIN_PER_BRIGHTNESS = 1.28 / 450.0
AMBIENT_GAIN_PER_BRIGHTNESS = 0.70 / 170.0
_PROP_LOOK = {  # RGB as seen in the overhead capture, height factor for the shadow (display assumption)
    "tree": ((44, 62, 28), 2.6),
    "tree_small": ((52, 72, 32), 2.0),
    "rock_large": ((84, 84, 88), 0.8),
    "rock_medium": ((80, 80, 85), 0.7),
    "bush": ((58, 76, 30), 0.6),
    "cliff_rock": ((96, 92, 86), 1.1),
}
_ECOLOGY_PROP_LOOK: dict[str, dict[str, tuple[tuple[int, int, int], float, str]]] = {
    "temperate_canyon": {
        "tree": ((44, 62, 28), 2.6, "conifer"),
        "tree_small": ((52, 72, 32), 2.0, "conifer"),
        "rock_large": ((92, 86, 78), 0.8, "rock"),
        "rock_medium": ((88, 82, 74), 0.7, "rock"),
        "cliff_rock": ((98, 90, 80), 1.1, "rock"),
        "bush": ((58, 76, 30), 0.6, "bush"),
    },
    "maritime_coast": {
        "tree": ((46, 76, 34), 2.5, "broadleaf"),
        "tree_small": ((44, 88, 34), 2.1, "palm"),
        "rock_large": ((102, 106, 108), 0.8, "rock"),
        "rock_medium": ((96, 100, 104), 0.7, "rock"),
        "cliff_rock": ((104, 108, 110), 1.1, "rock"),
        "bush": ((56, 84, 34), 0.6, "bush"),
    },
    "tropical_archipelago": {
        "tree": ((42, 92, 34), 2.7, "palm"),
        "tree_small": ((50, 98, 36), 2.1, "palm"),
        "rock_large": ((94, 96, 94), 0.8, "rock"),
        "rock_medium": ((90, 92, 90), 0.7, "rock"),
        "cliff_rock": ((96, 98, 96), 1.1, "rock"),
        "bush": ((48, 88, 32), 0.55, "palm"),
    },
    "alpine_highlands": {
        "tree": ((28, 48, 34), 2.8, "conifer"),
        "tree_small": ((34, 54, 38), 2.1, "conifer"),
        "rock_large": ((112, 118, 126), 0.85, "rock"),
        "rock_medium": ((106, 112, 120), 0.7, "rock"),
        "cliff_rock": ((116, 122, 130), 1.1, "rock"),
        "bush": ((48, 60, 44), 0.55, "bush"),
    },
    "arid_mesa": {
        "tree": ((92, 78, 58), 2.1, "dead"),
        "tree_small": ((86, 74, 54), 1.7, "dead"),
        "rock_large": ((136, 90, 66), 0.9, "rock"),
        "rock_medium": ((128, 84, 62), 0.75, "rock"),
        "cliff_rock": ((142, 94, 68), 1.15, "rock"),
        "bush": ((96, 98, 58), 0.55, "bush"),
    },
}
_ROCKS = {"rock_large", "rock_medium", "cliff_rock"}
_PROP_RADIUS = {kind.kind_id: kind.footprint_radius_hu for kind in PROP_KINDS}


class AppearanceError(ValueError):
    """The appearance cannot be rendered (for example a texture is missing)."""


class TextureSource(Protocol):
    def material(self, name: str) -> "BlendMaterial | None": ...

    def texture(self, name: str, max_size: int) -> "Texture | None": ...


@dataclass(frozen=True)
class BlendMaterial:
    base: str
    base2: str | None
    scale: float = 1.0
    scale2: float = 1.0
    seamless_scale: float | None = None
    bumpmap: str | None = None
    bumpmap2: str | None = None
    ssbump: bool = False
    blend_modulate: str | None = None


@dataclass(frozen=True)
class Texture:
    rgba: np.ndarray  # float32 0..1, (h, w, 4), one mip level
    full_width: int
    full_height: int


@dataclass(frozen=True)
class AppearanceImage:
    rgb: np.ndarray  # uint8 (h, w, 3), row 0 = north
    world_width_hu: float
    world_height_hu: float
    notes: tuple[str, ...] = dataclass_field(default=())
    rgb_without_props: np.ndarray | None = None  # optional same-pass 3D albedo, row 0 = north


_KEY = re.compile(r'^\s*"?(\$[a-z0-9_]+)"?\s+"?([^"\r\n]*)"?', re.IGNORECASE | re.MULTILINE)


def parse_blend_material(vmt_text: str) -> BlendMaterial:
    values: dict[str, str] = {}
    for line in vmt_text.splitlines():
        if line.strip().startswith("//"):
            continue
        match = _KEY.match(line)
        if match:
            values.setdefault(match.group(1).lower(), match.group(2).strip())

    def scale(key: str) -> float:
        found = re.search(r"scale\s+([0-9.]+)", values.get(key, ""))
        return float(found.group(1)) if found else 1.0

    base = values.get("$basetexture")
    if not base:
        raise AppearanceError("material has no $basetexture")
    seamless_raw = values.get("$seamless_scale")
    seamless_scale: float | None = None
    if seamless_raw:
        try:
            parsed_s = float(seamless_raw.split()[0])
            if parsed_s > 0.0:
                seamless_scale = parsed_s
        except ValueError:
            seamless_scale = None
    ssbump_raw = values.get("$ssbump", "").strip().lower()
    is_ssbump = ssbump_raw in ("1", "true", "yes")
    return BlendMaterial(
        base=base.replace("\\", "/").lower(),
        base2=values.get("$basetexture2", "").replace("\\", "/").lower() or None,
        scale=scale("$basetexturetransform"),
        scale2=scale("$basetexturetransform2"),
        seamless_scale=seamless_scale,
        bumpmap=values.get("$bumpmap", "").replace("\\", "/").lower() or None,
        bumpmap2=values.get("$bumpmap2", "").replace("\\", "/").lower() or None,
        ssbump=is_ssbump,
        blend_modulate=values.get("$blendmodulatetexture", "").replace("\\", "/").lower() or None,
    )


class GameTextureSource:
    """Materials and textures read from one game directory (VPKs and loose files)."""

    def __init__(self, game_dir: str | Path):
        try:
            self._catalog = MaterialCatalog(game_dir)
        except MaterialCatalogError as error:
            raise AppearanceError(str(error)) from error
        self._game_dir_key = str(Path(game_dir).resolve())
        self._materials: dict[str, BlendMaterial | None] = {}
        self._textures: dict[tuple[str, int], Texture | None] = {}
        self._lock = threading.Lock()

    @property
    def game_dir_key(self) -> str:
        return self._game_dir_key

    def material(self, name: str) -> BlendMaterial | None:
        key = name.lower()
        with self._lock:
            if key in self._materials:
                return self._materials[key]
        # Our own materials first: a loose copy in the game folder may stem from an older export.
        text = custom_terrain_vmt_text(key)
        if text is None:
            raw = self._catalog.read_file(f"materials/{key}.vmt")
            text = None if raw is None else raw.decode("latin-1")
        parsed: BlendMaterial | None = None if text is None else parse_blend_material(text)
        with self._lock:
            self._materials.setdefault(key, parsed)
            return self._materials[key]

    def texture(self, name: str, max_size: int) -> Texture | None:
        key = (name.lower(), int(max_size))
        with self._lock:
            if key in self._textures:
                return self._textures[key]
        raw = custom_terrain_vtf_bytes(key[0])
        if raw is None:
            raw = self._catalog.read_file(f"materials/{key[0]}.vtf")
        if raw is None:
            rgb = synthesize_texture_rgb(key[0], self._catalog.read_file, max_size=max_size)
            loaded: Texture | None = None
            if rgb is not None:
                full = SYNTHESIZED_TEXTURES[key[0]].size
                rgba = np.ones((*rgb.shape[:2], 4), dtype=np.float32)
                rgba[..., :3] = rgb.astype(np.float32) * np.float32(1.0 / 255.0)
                loaded = Texture(rgba, full, full)
            elif key[0] in SYNTHESIZED_SSBUMP_TO_ALBEDO:
                ssbump_rgb = synthesize_ssbump_rgb(key[0], self._catalog.read_file, out_size=min(int(max_size), 1024))
                if ssbump_rgb is not None:
                    albedo_key = SYNTHESIZED_SSBUMP_TO_ALBEDO[key[0]]
                    full = SYNTHESIZED_TEXTURES[albedo_key].size
                    rgba = np.ones((*ssbump_rgb.shape[:2], 4), dtype=np.float32)
                    rgba[..., :3] = ssbump_rgb.astype(np.float32) * np.float32(1.0 / 255.0)
                    loaded = Texture(rgba, full, full)
        else:
            try:
                header = read_header(raw)
                rgba = read_vtf_mip(raw, max_size=max_size).astype(np.float32) * np.float32(1.0 / 255.0)
            except VTFError as error:
                raise AppearanceError(f"{name}: {error}") from error
            loaded = Texture(rgba, header.width, header.height)
        with self._lock:
            self._textures.setdefault(key, loaded)
            return self._textures[key]


class _TiledLayerCache:
    """Thread-safe bounded LRU cache of pre-tiled RGB base texture layers (float32)."""

    def __init__(self, max_entries: int = 16):
        self._max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[tuple[object, ...], np.ndarray] = OrderedDict()
        self._finalizers: dict[int, weakref.finalize] = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def _evict_source(self, source_id: int) -> None:
        tag = ("source_id", source_id)
        with self._lock:
            self._finalizers.pop(source_id, None)
            stale_keys = [key for key in self._entries if key[0] == tag]
            for key in stale_keys:
                self._entries.pop(key, None)

    def source_key(self, textures: TextureSource) -> tuple[str, object] | None:
        game_dir_key = getattr(textures, "game_dir_key", None)
        if isinstance(game_dir_key, str):
            return ("game_dir", game_dir_key)
        src_id = id(textures)
        with self._lock:
            if src_id not in self._finalizers:
                try:
                    self._finalizers[src_id] = weakref.finalize(textures, self._evict_source, src_id)
                except TypeError:
                    return None
        return ("source_id", src_id)

    def get(self, key: tuple[object, ...]) -> np.ndarray | None:
        with self._lock:
            cached = self._entries.get(key)
            if cached is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return cached

    def put(self, key: tuple[object, ...], value: np.ndarray) -> np.ndarray:
        value.setflags(write=False)
        with self._lock:
            self._entries[key] = value
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
        return value

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.hits = 0
            self.misses = 0

    def stats(self) -> tuple[int, int, int]:
        with self._lock:
            return self.hits, self.misses, len(self._entries)


# ---------------------------------------------------------------- sampling helpers


def _grid_coords(field: HeightField, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inv_w = np.float32((field.grid_width - 1) / field.world_width_hu)
    inv_h = np.float32((field.grid_height - 1) / field.world_height_hu)
    gx = (np.asarray(x, dtype=np.float32) + np.float32(field.world_width_hu * 0.5)) * inv_w
    gy = (np.asarray(y, dtype=np.float32) + np.float32(field.world_height_hu * 0.5)) * inv_h
    return gx, gy


def _bilinear(grid: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Sample ``grid[row=y, col=x, ...]`` at continuous grid coordinates, clamped at the border."""

    rows, cols = grid.shape[:2]
    gxf = np.clip(np.asarray(gx, dtype=np.float32), np.float32(0.0), np.float32(cols - 1.0))
    gyf = np.clip(np.asarray(gy, dtype=np.float32), np.float32(0.0), np.float32(rows - 1.0))
    x0 = np.minimum(gxf.astype(np.int32), cols - 2) if cols > 1 else np.zeros_like(gxf, dtype=np.int32)
    y0 = np.minimum(gyf.astype(np.int32), rows - 2) if rows > 1 else np.zeros_like(gyf, dtype=np.int32)
    fx = (gxf - x0).astype(np.float32)
    fy = (gyf - y0).astype(np.float32)
    x1 = np.minimum(x0 + 1, cols - 1)
    y1 = np.minimum(y0 + 1, rows - 1)
    if grid.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    top = grid[y0, x0] + (grid[y0, x1] - grid[y0, x0]) * fx
    bottom = grid[y1, x0] + (grid[y1, x1] - grid[y1, x0]) * fx
    return top + (bottom - top) * fy


def _bilinear_separable(grid: np.ndarray, gx_1d: np.ndarray, gy_1d: np.ndarray) -> np.ndarray:
    """Exact separable bilinear sample of ``grid[row, col, ...]`` on a regular 1D coordinate grid."""

    grid_f = np.asarray(grid, dtype=np.float32)
    rows, cols = grid_f.shape[:2]
    gxf = np.clip(np.asarray(gx_1d, dtype=np.float32), np.float32(0.0), np.float32(cols - 1.0))
    gyf = np.clip(np.asarray(gy_1d, dtype=np.float32), np.float32(0.0), np.float32(rows - 1.0))
    x0 = np.minimum(gxf.astype(np.int32), cols - 2) if cols > 1 else np.zeros_like(gxf, dtype=np.int32)
    y0 = np.minimum(gyf.astype(np.int32), rows - 2) if rows > 1 else np.zeros_like(gyf, dtype=np.int32)
    x1 = np.minimum(x0 + 1, cols - 1)
    y1 = np.minimum(y0 + 1, rows - 1)
    fx = (gxf - x0).astype(np.float32)
    fy = (gyf - y0).astype(np.float32)
    if grid_f.ndim == 3:
        tmp = grid_f[:, x0, :] + (grid_f[:, x1, :] - grid_f[:, x0, :]) * fx[None, :, None]
        return tmp[y0] + (tmp[y1] - tmp[y0]) * fy[:, None, None]
    tmp = grid_f[:, x0] + (grid_f[:, x1] - grid_f[:, x0]) * fx[None, :]
    return tmp[y0] + (tmp[y1] - tmp[y0]) * fy[:, None]


def _tiled(texture: Texture, u_texels: np.ndarray, v_texels: np.ndarray) -> np.ndarray:
    """Bilinear, wrapping lookup; ``u/v`` in full-resolution texels."""

    h, w = texture.rgba.shape[:2]
    u = np.mod(np.asarray(u_texels, dtype=np.float32) * np.float32(w / texture.full_width) - np.float32(0.5), np.float32(w))
    v = np.mod(np.asarray(v_texels, dtype=np.float32) * np.float32(h / texture.full_height) - np.float32(0.5), np.float32(h))
    x0 = u.astype(np.int32) % w
    y0 = v.astype(np.int32) % h
    fx = (u - np.floor(u)).astype(np.float32)[..., None]
    fy = (v - np.floor(v)).astype(np.float32)[..., None]
    x1 = (x0 + 1) % w
    y1 = (y0 + 1) % h
    t = texture.rgba
    top = t[y0, x0] + (t[y0, x1] - t[y0, x0]) * fx
    bottom = t[y1, x0] + (t[y1, x1] - t[y1, x0]) * fx
    return top + (bottom - top) * fy


def _tiled_separable_rgb(texture: Texture, u_1d: np.ndarray, v_1d: np.ndarray) -> np.ndarray:
    """Separable bilinear wrapping lookup for regular top-down RGB grids (avoids 2D gather & alpha channel)."""

    t = texture.rgba[..., :3]
    h, w = t.shape[:2]
    # 1D arrays are tiny (<= 2048); float64 modulo avoids precision drift at large HU coordinates.
    u = np.mod(np.asarray(u_1d, dtype=np.float64) * (w / texture.full_width) - 0.5, float(w))
    v = np.mod(np.asarray(v_1d, dtype=np.float64) * (h / texture.full_height) - 0.5, float(h))
    x0 = u.astype(np.int32) % w
    y0 = v.astype(np.int32) % h
    x1 = (x0 + 1) % w
    y1 = (y0 + 1) % h
    fx = (u - np.floor(u)).astype(np.float32)[None, :, None]
    fy = (v - np.floor(v)).astype(np.float32)[:, None, None]
    tmp = t[:, x0, :] + (t[:, x1, :] - t[:, x0, :]) * fx
    return tmp[y0] + (tmp[y1] - tmp[y0]) * fy


def _mip_budget(full_size: int, texels_per_pixel: float) -> int:
    """Largest mip edge that keeps about one texel per output pixel (box-filtered by the mip chain)."""

    target = full_size / max(texels_per_pixel, 1.0)
    # Round down: one mip coarser than the pixel grid avoids moiré on finely tiled rock.
    return max(4, int(2 ** math.floor(math.log2(max(target, 1.0)))))


def _layer_cached(
    textures: TextureSource,
    material_name: str,
    texture_name: str,
    scale: float,
    px_hu: float,
    xs: np.ndarray,
    ys: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    tile_cache: _TiledLayerCache | None,
    *,
    seamless_scale: float | None = None,
) -> np.ndarray:
    rows, cols = int(ys.shape[0]), int(xs.shape[0])
    cache_key: tuple[object, ...] | None = None
    if tile_cache is not None:
        src_key = tile_cache.source_key(textures)
        if src_key is not None:
            cache_key = (
                src_key,
                material_name.lower(),
                texture_name.lower(),
                round(float(scale), 6),
                None if seamless_scale is None else round(float(seamless_scale), 8),
                cols,
                rows,
                round(float(world_width_hu), 3),
                round(float(world_height_hu), 3),
            )
            cached = tile_cache.get(cache_key)
            if cached is not None:
                return cached
    probe = textures.texture(texture_name, 1 << 16)
    if probe is None:
        raise AppearanceError(f"texture not found in the game files: {texture_name}")
    if seamless_scale is not None and seamless_scale > 0.0:
        texels_per_hu = float(seamless_scale) * float(probe.full_width)
    else:
        texels_per_hu = float(scale) / BASE_TEXTURE_SCALE
    texels_per_pixel = px_hu * texels_per_hu
    texture = textures.texture(texture_name, _mip_budget(max(probe.full_width, probe.full_height), texels_per_pixel))
    # Top faces: uaxis [1 0 0], vaxis [0 -1 0] at 0.25 HU per texel (or $seamless_scale repeats/HU).
    tiled = _tiled_separable_rgb(
        texture,
        xs.astype(np.float64) * texels_per_hu,
        (-ys.astype(np.float64)) * texels_per_hu,
    )
    if tile_cache is not None and cache_key is not None:
        return tile_cache.put(cache_key, tiled)
    return tiled


def _modulate_blend_alpha(alpha: np.ndarray, mod_rgb: np.ndarray) -> np.ndarray:
    """Apply exact Source-2013 ``WorldVertexTransition`` ``$blendmodulatetexture`` formula."""

    mod_r = mod_rgb[..., 0]
    mod_g = mod_rgb[..., 1]
    minb = np.clip(mod_g - mod_r, np.float32(0.01), np.float32(0.98))
    maxb = np.clip(mod_g + mod_r, minb + np.float32(0.01), np.float32(0.99))
    t = np.clip((alpha - minb) / (maxb - minb), np.float32(0.0), np.float32(1.0))
    return t * t * (np.float32(3.0) - np.float32(2.0) * t)


def _try_load_modulate_layer(
    textures: TextureSource,
    name: str,
    material: BlendMaterial,
    px_hu: float,
    xs: np.ndarray,
    ys: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    tile_cache: _TiledLayerCache | None,
) -> np.ndarray | None:
    if not material.blend_modulate:
        return None
    try:
        return _layer_cached(
            textures,
            name,
            material.blend_modulate,
            material.scale,
            px_hu,
            xs,
            ys,
            world_width_hu,
            world_height_hu,
            tile_cache,
            seamless_scale=material.seamless_scale,
        )
    except AppearanceError:
        return None


def _material_colour(
    textures: TextureSource,
    name: str,
    alpha: np.ndarray,
    px_hu: float,
    xs: np.ndarray,
    ys: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    tile_cache: _TiledLayerCache | None,
) -> np.ndarray:
    material = textures.material(name)
    if material is None:
        raise AppearanceError(f"material not found in the game files: {name}")
    first = _layer_cached(
        textures,
        name,
        material.base,
        material.scale,
        px_hu,
        xs,
        ys,
        world_width_hu,
        world_height_hu,
        tile_cache,
        seamless_scale=material.seamless_scale,
    )
    if material.base2 is None:
        return first.copy()
    second = _layer_cached(
        textures,
        name,
        material.base2,
        material.scale2,
        px_hu,
        xs,
        ys,
        world_width_hu,
        world_height_hu,
        tile_cache,
        seamless_scale=material.seamless_scale,
    )
    eff_alpha = alpha
    mod_rgb = _try_load_modulate_layer(
        textures, name, material, px_hu, xs, ys, world_width_hu, world_height_hu, tile_cache
    )
    if mod_rgb is not None:
        eff_alpha = _modulate_blend_alpha(alpha, mod_rgb)
    return first + (second - first) * eff_alpha[..., None]


def _apply_masked_material(
    colour: np.ndarray,
    mask: np.ndarray,
    textures: TextureSource,
    name: str,
    alpha: np.ndarray,
    px_hu: float,
    xs: np.ndarray,
    ys: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    tile_cache: _TiledLayerCache | None,
    *,
    blend_weight: np.ndarray | None = None,
) -> None:
    material = textures.material(name)
    if material is None:
        raise AppearanceError(f"material not found in the game files: {name}")
    first = _layer_cached(
        textures,
        name,
        material.base,
        material.scale,
        px_hu,
        xs,
        ys,
        world_width_hu,
        world_height_hu,
        tile_cache,
        seamless_scale=material.seamless_scale,
    )
    if material.base2 is None:
        blended = first[mask]
    else:
        second = _layer_cached(
            textures,
            name,
            material.base2,
            material.scale2,
            px_hu,
            xs,
            ys,
            world_width_hu,
            world_height_hu,
            tile_cache,
            seamless_scale=material.seamless_scale,
        )
        first_m = first[mask]
        alpha_m = alpha[mask]
        mod_rgb = _try_load_modulate_layer(
            textures, name, material, px_hu, xs, ys, world_width_hu, world_height_hu, tile_cache
        )
        if mod_rgb is not None:
            alpha_m = _modulate_blend_alpha(alpha_m, mod_rgb[mask])
        blended = first_m + (second[mask] - first_m) * alpha_m[:, None]
    if blend_weight is None:
        colour[mask] = blended
    else:
        w = blend_weight[mask, None]
        colour[mask] = colour[mask] * (np.float32(1.0) - w) + blended * w


# ---------------------------------------------------------------- light


def _parse_light(text: str) -> tuple[np.ndarray, float]:
    parts = [float(value) for value in text.split()]
    return np.array(parts[:3], dtype=np.float32) * np.float32(1.0 / 255.0), (parts[3] if len(parts) > 3 else 200.0)


def sun_vector(profile: EmpiresStarterProfile) -> np.ndarray:
    """Unit vector towards the sun (Source: pitch < 0 points the light down, yaw from +X counter-clockwise)."""

    elevation = math.radians(-profile.sun_pitch_degrees)
    yaw = math.radians(profile.sun_yaw_degrees)
    return np.array([-math.cos(elevation) * math.cos(yaw), -math.cos(elevation) * math.sin(yaw), math.sin(elevation)])


def lighting_components(
    field: HeightField,
    profile: EmpiresStarterProfile,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float], float, tuple[float, float, float], float]:
    """Per grid node: ``(light_rgb, sun_visibility, ao, sun_rgb, sun_gain, ambient_rgb, ambient_gain)``."""

    heights = np.asarray(field.values, dtype=np.float32)
    rows, cols = heights.shape
    sx = float(field.world_width_hu) / max(1, cols - 1)
    sy = float(field.world_height_hu) / max(1, rows - 1)
    dzdy, dzdx = np.gradient(heights, sy, sx)
    dzdx = np.asarray(dzdx, dtype=np.float32)
    dzdy = np.asarray(dzdy, dtype=np.float32)
    inv_len = np.float32(1.0) / np.sqrt(dzdx * dzdx + dzdy * dzdy + np.float32(1.0))
    to_sun = sun_vector(profile).astype(np.float32)
    lambert = np.clip((-dzdx * to_sun[0] - dzdy * to_sun[1] + to_sun[2]) * inv_len, np.float32(0.0), np.float32(1.0))

    visible = np.ones((rows, cols), dtype=np.float32)
    horizontal = math.hypot(float(to_sun[0]), float(to_sun[1]))
    if horizontal > 1e-6 and float(to_sun[2]) > 0.0:
        step_x, step_y = float(to_sun[0]) / horizontal, float(to_sun[1]) / horizontal  # one HU-direction unit
        step_hu = min(sx, sy)
        rise = step_hu * float(to_sun[2]) / horizontal
        span = float(heights.max() - heights.min())
        steps = min(600, int(math.ceil(span / max(rise, 1e-6))) + 1)
        jj, ii = np.meshgrid(np.arange(cols, dtype=np.int32), np.arange(rows, dtype=np.int32))
        occluded = np.zeros((rows, cols), dtype=bool)
        dx_step = step_hu * step_x / sx
        dy_step = step_hu * step_y / sy
        for k in range(1, steps + 1):
            ox = int(round(k * dx_step))
            oy = int(round(k * dy_step))
            cx = jj + ox
            cy = ii + oy
            inside = (cx >= 0) & (cx < cols) & (cy >= 0) & (cy < rows)
            if not inside.any():
                break
            ray = heights + np.float32(k * rise + 1.0)
            hit = np.zeros_like(occluded)
            hit[inside] = heights[cy[inside], cx[inside]] > ray[inside]
            occluded |= hit
        visible = np.float32(1.0) - occluded.astype(np.float32)
        padded = np.pad(visible, 1, mode="edge")  # soft edge (display choice)
        visible = sum(padded[r:r + rows, c:c + cols] for r in range(3) for c in range(3)) * np.float32(1.0 / 9.0)

    sun_rgb, sun_brightness = _parse_light(profile.sun_light)
    ambient_rgb, ambient_brightness = _parse_light(profile.ambient_light)
    # Geometric cavity / ambient occlusion from the exact heightfield (darkens gullies/cliff bases, lifts ridges).
    padded_h = np.pad(heights, 2, mode="edge")
    local_mean = (
        padded_h[0:rows, 0:cols] + padded_h[0:rows, 2:cols + 2] + padded_h[0:rows, 4:cols + 4]
        + padded_h[2:rows + 2, 0:cols] + padded_h[2:rows + 2, 4:cols + 4]
        + padded_h[4:rows + 4, 0:cols] + padded_h[4:rows + 4, 2:cols + 2] + padded_h[4:rows + 4, 4:cols + 4]
    ) * np.float32(0.125)
    inv_scale = np.float32(1.0 / (max(sx, sy, 1.0) * 1.4))
    cavity = np.clip((heights - local_mean) * inv_scale, np.float32(-1.0), np.float32(1.0))
    ao = np.float32(1.0) + np.float32(0.14) * cavity - np.float32(0.08) * np.maximum(-cavity, np.float32(0.0))

    # Tangentially smooth the outermost 1-cell border of sun visibility & AO so clamped border
    # sampling in the 3D horizon shader never extrudes harsh dark shadow stripes across the outer ring.
    if rows >= 5 and cols >= 5:
        k_edge = min(15, max(5, (min(rows, cols) // 12) * 2 + 1))
        ker = np.ones(k_edge, dtype=np.float32) / np.float32(k_edge)
        pad = k_edge // 2
        for arr, target_val in ((visible, np.float32(0.92)), (ao, np.float32(1.0))):
            for r_idx in (0, rows - 1):
                sm = np.convolve(np.pad(arr[r_idx, :], pad, mode="edge"), ker, mode="valid")
                arr[r_idx, :] = np.float32(0.35) * sm + np.float32(0.65) * target_val
            for c_idx in (0, cols - 1):
                sm = np.convolve(np.pad(arr[:, c_idx], pad, mode="edge"), ker, mode="valid")
                arr[:, c_idx] = np.float32(0.35) * sm + np.float32(0.65) * target_val

    sun_gain = float(sun_brightness * SUN_GAIN_PER_BRIGHTNESS)
    ambient_gain = float(ambient_brightness * AMBIENT_GAIN_PER_BRIGHTNESS)
    # Match Source DX9 env_tonemap_controller HDR auto-exposure (SetAutoExposureMax 1.22) +
    # VRAD multi-bounce snow radiosity for calibrated nocturnal moonlight without altering daytime maps.
    if sun_brightness < 350.0 and ambient_brightness < 160.0:
        sun_gain *= 1.48
        ambient_gain *= 1.95
        ambient_rgb = np.clip(
            ambient_rgb * np.float32(1.18) + np.array([0.04, 0.06, 0.09], dtype=np.float32),
            np.float32(0.0),
            np.float32(1.0),
        )
    light = (
        sun_rgb * np.float32(sun_gain) * (lambert * visible)[..., None]
        + ambient_rgb * np.float32(ambient_gain) * ao[..., None]
    )
    return (
        light.astype(np.float32),
        visible.astype(np.float32),
        ao.astype(np.float32),
        (float(sun_rgb[0]), float(sun_rgb[1]), float(sun_rgb[2])),
        sun_gain,
        (float(ambient_rgb[0]), float(ambient_rgb[1]), float(ambient_rgb[2])),
        ambient_gain,
    )


def _lighting(field: HeightField, profile: EmpiresStarterProfile) -> tuple[np.ndarray, np.ndarray]:
    """Per grid node: RGB light factor and the 0..1 sun visibility (cast shadow)."""

    light, visible, _ao, _sr, _sg, _ar, _ag = lighting_components(field, profile)
    return light, visible


# ---------------------------------------------------------------- overlays


def _paint_tracks(colour, state, textures, px_hu, xs, ys, width_hu, *, main_only: bool = False) -> None:
    """Track decals as the export lays them: lower stamp (V 0.5..1) across, U pieces 0→0.75↔0.25…→1 along."""

    from core import implicit_biome_preset

    implicit_preset = implicit_biome_preset(state.terrain_settings.style, state.textures)
    implicit_track = implicit_preset.slots.track_overlay_material if implicit_preset is not None else None
    track_material = (
        state.textures.slots.track_overlay_material
        if state.textures is not None and state.textures.slots.track_overlay_material
        else (implicit_track or TRACK_MATERIAL)
    )
    texture_probe = textures.texture(track_material, 1 << 16)
    if texture_probe is None:
        raise AppearanceError(f"texture not found in the game files: {track_material}")
    decal_width = width_hu / TRACK_VISIBLE_WIDTH_FRACTION
    half = decal_width / 2.0
    raw_lines = track_polylines(state, clearance_hu=width_hu * 0.4, main_only=main_only)
    if not raw_lines:
        return
    lines = tuple(
        meander_polyline(line, amplitude_hu=min(TRACK_OVERLAY_MEANDER_HU, half * 0.65), seed=int(state.seed))
        for line in raw_lines
    )
    texture = textures.texture(track_material, _mip_budget(texture_probe.full_width, decal_width / px_hu))
    half_f32 = np.float32(half)
    x0, y0 = float(xs[0]), float(ys[0])
    rows, cols = int(ys.shape[0]), int(xs.shape[0])
    best_rgb = np.zeros_like(colour)
    best_a = np.zeros((rows, cols), dtype=np.float32)
    full_w_f32 = np.float32(texture.full_width)
    full_h_f32 = np.float32(texture.full_height)
    v_range = track_v_range_for_material(track_material)
    v0_f32 = np.float32(v_range[0])
    v_span_f32 = np.float32(v_range[1] - v_range[0])
    for line in lines:
        lengths = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(line, line[1:])]
        # Piece boundaries along the whole line, as build_path_overlays cuts them (repeat = decal width).
        bounds = [0.0]
        for length in lengths:
            count = max(1, math.ceil(length / decal_width))
            bounds.extend(bounds[-1] + length * step / count for step in range(1, count + 1))
        bounds_array = np.array(bounds, dtype=np.float32)
        pieces = len(bounds) - 1
        us = np.array([0.0] + [TRACK_REPEAT_U[i % 2] for i in range(1, pieces)] + [1.0], dtype=np.float32)
        travelled = 0.0
        for (ax, ay), (bx, by), length in zip(line, line[1:], lengths):
            if length <= 0:
                continue
            ux, uy = np.float32((bx - ax) / length), np.float32((by - ay) / length)
            c0 = max(0, int((min(ax, bx) - half - x0) / px_hu))
            c1 = min(cols, int((max(ax, bx) + half - x0) / px_hu) + 2)
            r0 = max(0, int((y0 - max(ay, by) - half) / px_hu))
            r1 = min(rows, int((y0 - min(ay, by) + half) / px_hu) + 2)
            if c0 < c1 and r0 < r1:
                px = xs[None, c0:c1] - np.float32(ax)
                py = ys[r0:r1, None] - np.float32(ay)
                along = px * ux + py * uy
                across = -px * uy + py * ux
                inside = (
                    (along >= np.float32(-half * 0.5))
                    & (along <= np.float32(length + half * 0.5))
                    & (np.abs(across) <= half_f32)
                )
                if inside.any():
                    s = np.clip(np.float32(travelled) + along[inside], np.float32(0.0), np.float32(bounds_array[-1] - 1e-4))
                    k = np.clip(np.searchsorted(bounds_array, s, side="right") - 1, 0, pieces - 1)
                    f = (s - bounds_array[k]) / np.maximum(bounds_array[k + 1] - bounds_array[k], np.float32(1e-6))
                    u = us[k] + (us[k + 1] - us[k]) * f
                    v = v0_f32 + v_span_f32 * (across[inside] / half_f32 + np.float32(1.0)) * np.float32(0.5)
                    sample = _tiled(texture, u * full_w_f32, v * full_h_f32)
                    ri, ci = np.nonzero(inside)
                    ri, ci = ri + r0, ci + c0
                    better = sample[:, 3] > best_a[ri, ci]
                    best_a[ri[better], ci[better]] = sample[better, 3]
                    best_rgb[ri[better], ci[better]] = sample[better, :3]
            travelled += length
    painted = best_a > np.float32(0.0)
    if painted.any():
        a = best_a[painted, None]
        colour[painted] = colour[painted] * (np.float32(1.0) - a) + best_rgb[painted] * a


def _prop_shape_distance(
    dx: np.ndarray,
    dy: np.ndarray,
    r_px32: np.float32,
    yaw_rad: np.float32,
    variant: int,
    shape_kind: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized shape-relative distance ``d`` and polar angle for one prop."""

    angle = np.arctan2(dy, dx) + yaw_rad
    if shape_kind == "rock":
        edge = (
            np.float32(1.0)
            + np.float32(0.18) * np.cos(np.float32(3.0) * angle + np.float32(variant))
            + np.float32(0.09) * np.sin(np.float32(5.0) * angle - np.float32(variant))
        )
    elif shape_kind == "palm":
        fronds = np.float32(6.0 + (variant % 3))
        edge = np.float32(0.68) + np.float32(0.38) * np.power(
            np.abs(np.cos(fronds * np.float32(0.5) * angle + np.float32(variant))),
            np.float32(1.35),
        )
    elif shape_kind == "dead":
        edge = np.float32(0.52) + np.float32(0.28) * np.abs(np.sin(np.float32(4.0) * angle + np.float32(variant)))
    else:
        edge = (
            np.float32(1.0)
            + np.float32(0.12) * np.sin(np.float32(5.0) * angle + np.float32(variant))
            + np.float32(0.06) * np.cos(np.float32(7.0) * angle - np.float32(2 * variant))
        )
    return np.hypot(dx, dy) / (r_px32 * edge), angle


def _paint_props(
    rgb,
    state,
    field,
    profile,
    px_hu,
    to_sun,
    *,
    placements: tuple[PropPlacement, ...] | None = None,
) -> int:
    if placements is None:
        placements = all_prop_placements(
            state,
            field,
            PropSettings(density=float(profile.prop_density), seed_offset=int(profile.prop_seed_offset)),
        )
    if not placements:
        return 0
    rows, cols = rgb.shape[:2]
    to_sun_x, to_sun_y, to_sun_z = float(to_sun[0]), float(to_sun[1]), float(to_sun[2])
    horizontal = math.hypot(to_sun_x, to_sun_y)
    cot = min(1.35, horizontal / max(to_sun_z, 0.12))
    shadow_dx, shadow_dy = (-to_sun_x / horizontal, -to_sun_y / horizontal) if horizontal > 1e-6 else (0.0, 0.0)
    left, top = -field.world_width_hu / 2.0, field.world_height_hu / 2.0
    sun_x32 = np.float32(to_sun_x)
    sun_y32 = np.float32(to_sun_y)
    ecology = getattr(profile, "prop_ecology", None) or getattr(profile, "ecology", None)
    if not ecology:
        from core import landscape_profile
        ecology = landscape_profile(state.terrain_settings.style).ecology
    eco_table = _ECOLOGY_PROP_LOOK.get(str(ecology), _ECOLOGY_PROP_LOOK["temperate_canyon"])

    resolved = []
    for prop in placements:
        if prop.kind_id in eco_table:
            canopy, height_factor, shape_kind = eco_table[prop.kind_id]
        else:
            canopy, height_factor = _PROP_LOOK.get(prop.kind_id, ((90, 90, 80), 1.0))
            shape_kind = "rock" if prop.kind_id in _ROCKS else "conifer"
        radius = _PROP_RADIUS.get(prop.kind_id, 100.0)
        r_px = max(1.0, radius / px_hu)
        r_px32 = np.float32(r_px)
        cast_offset = min(radius * 1.15, radius * height_factor * cot * 0.28)
        yaw_rad = np.float32(math.radians(prop.yaw_degrees))
        resolved.append((prop, canopy, shape_kind, r_px, r_px32, cast_offset, yaw_rad))

    # Pass 1: grounded contact shadows + bounded directional cast shadows before any canopy.
    for prop, _canopy, shape_kind, r_px, r_px32, cast_offset, yaw_rad in resolved:
        is_dead = shape_kind == "dead"
        contact_r = max(1.0, r_px * 0.85)
        cx_c = (prop.x - left) / px_hu
        cy_c = (top - prop.y) / px_hu
        c0, c1 = max(0, int(cx_c - contact_r - 1)), min(cols, int(cx_c + contact_r + 2))
        r0, r1 = max(0, int(cy_c - contact_r - 1)), min(rows, int(cy_c + contact_r + 2))
        if c0 < c1 and r0 < r1:
            dx = np.arange(c0, c1, dtype=np.float32)[None, :] + np.float32(0.5 - cx_c)
            dy = np.arange(r0, r1, dtype=np.float32)[:, None] + np.float32(0.5 - cy_c)
            falloff = np.clip(np.float32(1.0) - np.hypot(dx, dy) / np.float32(contact_r), np.float32(0.0), np.float32(1.0))
            rgb[r0:r1, c0:c1] *= np.float32(1.0) - np.float32(0.18 if is_dead else 0.26) * (falloff * falloff)[..., None]

        cx = (prop.x + shadow_dx * cast_offset - left) / px_hu
        cy = (top - (prop.y + shadow_dy * cast_offset)) / px_hu
        c0, c1 = max(0, int(cx - r_px - 1)), min(cols, int(cx + r_px + 2))
        r0, r1 = max(0, int(cy - r_px - 1)), min(rows, int(cy + r_px + 2))
        if c0 < c1 and r0 < r1:
            dx = np.arange(c0, c1, dtype=np.float32)[None, :] + np.float32(0.5 - cx)
            dy = np.arange(r0, r1, dtype=np.float32)[:, None] + np.float32(0.5 - cy)
            d, _angle = _prop_shape_distance(dx, dy, r_px32, yaw_rad, prop.variant, shape_kind)
            soft_mask = np.clip((np.float32(1.0) - d) * np.float32(max(r_px * 0.7, 1.0)), np.float32(0.0), np.float32(1.0))[..., None]
            rgb[r0:r1, c0:c1] *= np.float32(1.0) - np.float32(0.22 if is_dead else 0.34) * soft_mask

    # Pass 2: canopies on top of all ground shadows.
    for prop, canopy, shape_kind, r_px, r_px32, _cast_offset, yaw_rad in resolved:
        is_rock = shape_kind == "rock"
        is_palm = shape_kind == "palm"
        cx = (prop.x - left) / px_hu
        cy = (top - prop.y) / px_hu
        c0, c1 = max(0, int(cx - r_px - 1)), min(cols, int(cx + r_px + 2))
        r0, r1 = max(0, int(cy - r_px - 1)), min(rows, int(cy + r_px + 2))
        if c0 >= c1 or r0 >= r1:
            continue
        dx = np.arange(c0, c1, dtype=np.float32)[None, :] + np.float32(0.5 - cx)
        dy = np.arange(r0, r1, dtype=np.float32)[:, None] + np.float32(0.5 - cy)
        d, angle = _prop_shape_distance(dx, dy, r_px32, yaw_rad, prop.variant, shape_kind)
        block = rgb[r0:r1, c0:c1]
        mask = np.clip((np.float32(1.0) - d) * np.float32(max(r_px * 1.35, 1.0)), np.float32(0.0), np.float32(1.0))[..., None]
        jitter = np.float32(0.88 + 0.24 * ((prop.variant * 37 + int(prop.yaw_degrees)) % 10) / 10.0)
        lit = np.array(canopy, dtype=np.float32) * (jitter * np.float32(1.0 / 255.0))
        # Directional sunlight + subtle leaf/facet texture + dark contact outline.
        toward = (dx * sun_x32 - dy * sun_y32) * np.float32(1.0 / max(r_px, 1.0))
        if is_rock:
            facet = np.float32(0.12) * np.sign(np.sin(np.float32(3.0) * angle + np.float32(prop.variant * 0.7))) * np.clip(d, np.float32(0.0), np.float32(1.0))
            shade = np.clip(np.float32(0.92) + np.float32(0.36) * toward - np.float32(0.18) * d + facet, np.float32(0.45), np.float32(1.25))[..., None]
        elif is_palm:
            frond_rib = np.float32(0.16) * np.abs(np.cos(np.float32(3.5) * angle + np.float32(prop.variant))) * np.clip(d, np.float32(0.1), np.float32(1.0))
            shade = np.clip(np.float32(0.98) + np.float32(0.36) * toward - np.float32(0.16) * d + frond_rib, np.float32(0.50), np.float32(1.32))[..., None]
        else:
            foliage = np.float32(0.09) * np.sin(np.float32(6.0) * angle + np.float32(prop.variant)) * np.clip(d, np.float32(0.2), np.float32(1.0))
            rim_ao = np.where(d > np.float32(0.84), np.float32(0.82), np.float32(1.0))
            shade = np.clip((np.float32(1.02) + np.float32(0.34) * toward - np.float32(0.22) * d + foliage) * rim_ao, np.float32(0.48), np.float32(1.28))[..., None]
        block[:] = block * (np.float32(1.0) - mask) + lit * shade * mask
    return len(placements)


# ---------------------------------------------------------------- pluggable renderer interface


class AppearanceRenderer(Protocol):
    """Pluggable renderer protocol for top-down terrain appearance (CPU software or future OpenGL)."""

    def render(
        self,
        state: ProjectState,
        terrain: TerrainResult,
        textures: TextureSource,
        profile: EmpiresStarterProfile,
        *,
        longest_side_px: int = 2048,
        include_clean_rgb: bool = False,
        placements: tuple[PropPlacement, ...] | None = None,
        include_tracks: bool = True,
        include_props: bool = True,
    ) -> AppearanceImage: ...

    def composite_props(
        self,
        state: ProjectState,
        terrain: TerrainResult,
        profile: EmpiresStarterProfile,
        base_rgb: np.ndarray,
        *,
        placements: tuple[PropPlacement, ...] | None = None,
    ) -> AppearanceImage: ...


def _composite_water_surface(
    rgb: np.ndarray,
    field: HeightField,
    gx_1d: np.ndarray,
    gy_1d: np.ndarray,
    *,
    water_level_hu: float,
    tropical: bool = False,
) -> None:
    """In-place depth-tinted translucent water and shoreline foam overlay for 2D/3D appearance previews."""

    z_px = _bilinear_separable(np.asarray(field.values, dtype=np.float32), gx_1d, gy_1d)
    wl = np.float32(water_level_hu)
    depth = wl - z_px
    submerged = depth > np.float32(0.0)
    if not np.any(submerged):
        return
    d = np.maximum(depth, np.float32(0.0))
    shallow_rgb = np.array((0.18, 0.64, 0.68) if tropical else (0.14, 0.46, 0.56), dtype=np.float32)
    deep_rgb = np.array((0.05, 0.24, 0.40) if tropical else (0.05, 0.16, 0.28), dtype=np.float32)
    depth_t = np.clip(d / np.float32(160.0), np.float32(0.0), np.float32(1.0))
    water_col = shallow_rgb[None, None, :] * (np.float32(1.0) - depth_t[:, :, None]) + deep_rgb[None, None, :] * depth_t[:, :, None]
    # Subtle broad ocean swell variation without high-frequency diagonal striping.
    rows, cols = rgb.shape[:2]
    wx = np.linspace(0.0, float(field.world_width_hu) * 0.0022, cols, dtype=np.float32)[None, :]
    wy = np.linspace(0.0, float(field.world_height_hu) * 0.0022, rows, dtype=np.float32)[:, None]
    ripple = (
        np.sin(wx + wy * np.float32(0.73)) * np.float32(0.5)
        + np.cos(wx * np.float32(1.61) - wy * np.float32(1.17)) * np.float32(0.3)
        + np.sin(wx * np.float32(0.47) + wy * np.float32(1.93)) * np.float32(0.2)
    )
    water_col = np.clip(water_col + (ripple * np.float32(0.014))[..., None], np.float32(0.0), np.float32(1.0))
    opacity = np.clip(np.float32(0.32) + np.float32(0.60) * np.sqrt(depth_t), np.float32(0.0), np.float32(0.92))
    # Subtle bright surf foam right along the shoreline (0..14 HU depth)
    foam = np.clip((np.float32(14.0) - d) / np.float32(14.0), np.float32(0.0), np.float32(1.0))
    foam = foam * foam * np.float32(0.48)
    mask3 = submerged[:, :, None]
    blended = rgb * (np.float32(1.0) - opacity[:, :, None]) + water_col * opacity[:, :, None]
    blended = blended * (np.float32(1.0) - foam[:, :, None]) + np.float32(0.95) * foam[:, :, None]
    rgb[...] = np.where(mask3, blended, rgb)


def _render_terrain_appearance_impl(
    state: ProjectState,
    terrain: TerrainResult,
    textures: TextureSource,
    profile: EmpiresStarterProfile,
    *,
    longest_side_px: int = 2048,
    include_clean_rgb: bool = False,
    placements: tuple[PropPlacement, ...] | None = None,
    tile_cache: _TiledLayerCache | None = None,
    include_tracks: bool = True,
    include_props: bool = True,
) -> AppearanceImage:
    field = terrain.heightfield
    width_hu, height_hu = field.world_width_hu, field.world_height_hu
    px_hu = max(width_hu, height_hu) / float(longest_side_px)
    cols = max(2, int(round(width_hu / px_hu)))
    rows = max(2, int(round(height_hu / px_hu)))
    xs = (-width_hu / 2.0 + (np.arange(cols, dtype=np.float64) + 0.5) * px_hu).astype(np.float32)
    ys = (height_hu / 2.0 - (np.arange(rows, dtype=np.float64) + 0.5) * px_hu).astype(np.float32)
    gx_1d, gy_1d = _grid_coords(field, xs, ys)

    surface = starter_surface(
        state, field, profile, catalog=getattr(textures, "_catalog", None)
    )
    alpha = (
        _bilinear_separable(np.asarray(surface.alpha_mask.values, dtype=np.float32), gx_1d, gy_1d)
        if surface.alpha_mask is not None else np.zeros((rows, cols), dtype=np.float32)
    )
    colour = _material_colour(
        textures, surface.material, alpha, px_hu, xs, ys, width_hu, height_hu, tile_cache
    )
    notes: list[str] = []
    if surface.path_mask is not None and surface.path_material is not None:
        path_val = np.clip(
            _bilinear_separable(np.asarray(surface.path_mask.values, dtype=np.float32), gx_1d, gy_1d),
            np.float32(0.0),
            np.float32(1.0),
        )
        # Match 3D GPU shader & VMF export cliff protection: smooth path/dirt blending that
        # never replaces steep rock cliff walls (>= 32 deg or high rock alpha) with grass/dirt.
        t_path = np.clip((path_val - np.float32(0.02)) / np.float32(0.26), np.float32(0.0), np.float32(1.0))
        t_path = t_path * t_path * (np.float32(3.0) - np.float32(2.0) * t_path)
        t_rock = np.clip((alpha - np.float32(0.42)) / np.float32(0.30), np.float32(0.0), np.float32(1.0))
        rock_protect = np.float32(1.0) - t_rock * t_rock * (np.float32(3.0) - np.float32(2.0) * t_rock)
        gy_f, gx_f = np.gradient(
            np.asarray(field.values, dtype=np.float64),
            field.world_height_hu / max(field.grid_height - 1, 1),
            field.world_width_hu / max(field.grid_width - 1, 1),
        )
        slope_grid = np.degrees(np.arctan(np.hypot(gx_f, gy_f))).astype(np.float32)
        slope_px = _bilinear_separable(slope_grid, gx_1d, gy_1d)
        slope_protect = np.clip((np.float32(32.0) - slope_px) / np.float32(8.0), np.float32(0.0), np.float32(1.0))
        path_blend = t_path * rock_protect * slope_protect
        path = path_blend > np.float32(1e-4)
        if path.any():
            path_alpha = (
                _bilinear_separable(np.asarray(surface.path_alpha_mask.values, dtype=np.float32), gx_1d, gy_1d)
                if surface.path_alpha_mask is not None
                else alpha
            )
            _apply_masked_material(
                colour,
                path,
                textures,
                surface.path_material,
                path_alpha,
                px_hu,
                xs,
                ys,
                width_hu,
                height_hu,
                tile_cache,
                blend_weight=path_blend,
            )
            notes.append("dirt-path tiles approximated per pixel (export switches whole displacement tiles)")

    from .empires_starter import effective_track_options

    if include_tracks:
        track_width, track_main_only = effective_track_options(state)
        if track_width > 0.0:
            _paint_tracks(colour, state, textures, px_hu, xs, ys, track_width, main_only=track_main_only)

    light, _visible = _lighting(field, profile)
    colour *= _bilinear_separable(light, gx_1d, gy_1d)
    if surface.water_level_hu is not None:
        _composite_water_surface(
            colour,
            field,
            gx_1d,
            gy_1d,
            water_level_hu=float(surface.water_level_hu),
            tropical=(state.terrain_settings.style.value in ("ISLANDS", "COAST")),
        )
    rgb = colour
    clean_rgb = (
        np.clip(rgb * np.float32(255.0) + np.float32(0.5), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
        if include_clean_rgb else None
    )
    count = (
        _paint_props(rgb, state, field, profile, px_hu, sun_vector(profile), placements=placements)
        if include_props
        else 0
    )
    if count:
        notes.append(f"{count} props drawn as canopies at their exported positions")
    out = np.clip(rgb * np.float32(255.0) + np.float32(0.5), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
    return AppearanceImage(
        np.ascontiguousarray(out), width_hu, height_hu, tuple(notes),
        None if clean_rgb is None else np.ascontiguousarray(clean_rgb),
    )


class SoftwareAppearanceRenderer:
    """Default CPU/NumPy :class:`AppearanceRenderer` with a thread-safe tiled-layer LRU cache."""

    def __init__(self, *, max_cached_layers: int = 16):
        self._tile_cache = _TiledLayerCache(max_entries=max_cached_layers)

    def clear_cache(self) -> None:
        self._tile_cache.clear()

    def cache_stats(self) -> tuple[int, int, int]:
        """Return ``(hits, misses, entry_count)`` for tiled base-layer lookups."""

        return self._tile_cache.stats()

    def render(
        self,
        state: ProjectState,
        terrain: TerrainResult,
        textures: TextureSource,
        profile: EmpiresStarterProfile,
        *,
        longest_side_px: int = 2048,
        include_clean_rgb: bool = False,
        placements: tuple[PropPlacement, ...] | None = None,
        include_tracks: bool = True,
        include_props: bool = True,
    ) -> AppearanceImage:
        return _render_terrain_appearance_impl(
            state,
            terrain,
            textures,
            profile,
            longest_side_px=longest_side_px,
            include_clean_rgb=include_clean_rgb,
            placements=placements,
            tile_cache=self._tile_cache,
            include_tracks=include_tracks,
            include_props=include_props,
        )

    def composite_props(
        self,
        state: ProjectState,
        terrain: TerrainResult,
        profile: EmpiresStarterProfile,
        base_rgb: np.ndarray,
        *,
        placements: tuple[PropPlacement, ...] | None = None,
    ) -> AppearanceImage:
        return composite_props_on_appearance(
            state,
            terrain,
            profile,
            base_rgb,
            placements=placements,
        )


_DEFAULT_RENDERER = SoftwareAppearanceRenderer()


def clear_appearance_tile_cache() -> None:
    """Clear the default renderer's cached tiled base texture layers."""

    _DEFAULT_RENDERER.clear_cache()


def appearance_tile_cache_stats() -> tuple[int, int, int]:
    """Return ``(hits, misses, entry_count)`` for the default tiled base-layer cache."""

    return _DEFAULT_RENDERER.cache_stats()


# ---------------------------------------------------------------- entry point


def render_terrain_appearance(
    state: ProjectState,
    terrain: TerrainResult,
    textures: TextureSource,
    profile: EmpiresStarterProfile,
    *,
    longest_side_px: int = 2048,
    include_clean_rgb: bool = False,
    placements: tuple[PropPlacement, ...] | None = None,
    include_tracks: bool = True,
    include_props: bool = True,
) -> AppearanceImage:
    """Render committed terrain from above with the exported materials and lighting.

    ``include_clean_rgb=True`` also returns an unpainted ``rgb_without_props`` from the same
    material and lighting pass. The primary ``rgb`` keeps props painted for the 2D preview.
    """

    return _DEFAULT_RENDERER.render(
        state,
        terrain,
        textures,
        profile,
        longest_side_px=longest_side_px,
        include_clean_rgb=include_clean_rgb,
        placements=placements,
        include_tracks=include_tracks,
        include_props=include_props,
    )


def composite_props_on_appearance(
    state: ProjectState,
    terrain: TerrainResult,
    profile: EmpiresStarterProfile,
    base_rgb: np.ndarray,
    *,
    placements: tuple[PropPlacement, ...] | None = None,
) -> AppearanceImage:
    """Re-composite prop canopies and shadows onto an already-rendered clean terrain RGB image."""

    field = terrain.heightfield
    width_hu, height_hu = field.world_width_hu, field.world_height_hu
    rgb = np.asarray(base_rgb, dtype=np.float32) * np.float32(1.0 / 255.0)
    px_hu = max(width_hu, height_hu) / float(max(rgb.shape[0], rgb.shape[1]))
    count = _paint_props(rgb, state, field, profile, px_hu, sun_vector(profile), placements=placements)
    notes = (f"{count} props drawn as canopies at their exported positions",) if count else ()
    out = np.clip(rgb * np.float32(255.0) + np.float32(0.5), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
    return AppearanceImage(
        np.ascontiguousarray(out),
        width_hu,
        height_hu,
        notes,
        np.ascontiguousarray(base_rgb),
    )


@lru_cache(maxsize=2)
def game_texture_source(game_dir: str) -> GameTextureSource:
    """One cached reader per game directory (VPK trees are parsed once)."""

    return GameTextureSource(game_dir)


__all__ = [
    "AppearanceError",
    "AppearanceImage",
    "AppearanceRenderer",
    "BlendMaterial",
    "GameTextureSource",
    "SoftwareAppearanceRenderer",
    "Texture",
    "TextureSource",
    "appearance_tile_cache_stats",
    "clear_appearance_tile_cache",
    "composite_props_on_appearance",
    "game_texture_source",
    "parse_blend_material",
    "render_terrain_appearance",
    "sun_vector",
]
