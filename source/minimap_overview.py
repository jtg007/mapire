"""Deterministic Empires overview assets for one candidate map.

Empires shows an ingame minimap from three deployed files: a ``.vtf``
image (VTF 7.2, BGR888, 1024x1024) plus ``.vmt`` under
``materials/maps/``, and a ``resource/maps/<map>.txt`` descriptor mapping
image pixels to world bounds.  This module renders all three from core
truth (HeightField, layout routes/ramps, water, props, bases, resources)
without new dependencies.

D-133, measured on the official ``materials/maps/emp_bush.vtf`` (decoded and
compared with its navmesh): the first stored row is the *north* edge, so the
image is written north-up without flipping (V1 flipped the rows).  Official
descriptors use square bounds; so do these (side = the longer map side, the
map centred), so the picture is never stretched.
"""

from __future__ import annotations

import io
import math
import os
import re
import shutil
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.atomic_io import atomic_replace, atomic_write_bytes, safe_unlink
from core.terrain.heightfield import HeightField

from .map_config import sanitize_map_name

OVERVIEW_SIZE_PX = 1024
OVERVIEW_PADDING_RGB = (14, 16, 18)

# Official Empires minimap VTF 7.2 flags (Source SDK 2013 vtf.h):
# CLAMPS (0x0004) | CLAMPT (0x0008) | NOMIP (0x0100) | NOLOD (0x0200) = 0x030C (780).
# Matches emp_canyon / emp_arid / emp_bush / emp_coast / emp_mvalley / emp_isle.
VTF_OVERVIEW_FLAGS = 0x0004 | 0x0008 | 0x0100 | 0x0200

# Natural biome terrain palettes (low, mid, high, cliff, road) for fallback / tinting.
_BIOME_PALETTES: dict[str, tuple[tuple[int, int, int], ...]] = {
    "CANYON": (
        (106, 126, 74),   # valley grass
        (124, 134, 82),   # upland grass
        (142, 134, 108),  # rocky rim
        (98, 94, 88),     # steep canyon cliff
        (174, 154, 118),  # warm packed dirt road
    ),
    "COAST": (
        (178, 162, 122),  # beach / coastal sand
        (114, 134, 80),   # coastal meadow
        (128, 128, 104),  # headland rock-grass
        (94, 96, 94),     # sea cliff
        (182, 166, 130),  # warm sandy coastal track
    ),
    "ISLANDS": (
        (190, 174, 130),  # tropical beach
        (94, 136, 70),    # lush island interior
        (104, 122, 76),   # island ridge
        (88, 92, 86),     # volcanic/coastal cliff
        (186, 168, 132),  # sand-dirt causeway
    ),
    "HIGHLANDS": (
        (98, 122, 82),    # alpine meadow
        (118, 124, 98),   # highland heather
        (156, 158, 160),  # granite / snow-dusted ridge
        (96, 100, 106),   # slate cliff
        (126, 124, 118),  # dark gravel mountain road (reads cleanly on snow)
    ),
    "MESA": (
        (176, 144, 102),  # desert floor
        (168, 122, 84),   # ochre bench
        (156, 104, 72),   # terracotta mesa top
        (116, 78, 58),    # red sandstone cliff
        (202, 174, 132),  # sunlit desert trail
    ),
}

_PROP_MINIMAP_PALETTES: dict[str, dict[str, tuple[int, int, int]]] = {
    "CANYON": {
        "tree": (42, 62, 32),
        "tree_small": (50, 72, 36),
        "bush": (56, 76, 38),
        "rock": (92, 88, 82),
    },
    "COAST": {
        "tree": (46, 74, 38),
        "tree_small": (48, 82, 40),
        "bush": (58, 82, 42),
        "rock": (96, 100, 102),
    },
    "ISLANDS": {
        "tree": (40, 84, 38),
        "tree_small": (48, 92, 42),
        "bush": (52, 86, 40),
        "rock": (92, 94, 92),
    },
    "HIGHLANDS": {
        "tree": (32, 52, 38),
        "tree_small": (38, 58, 42),
        "bush": (48, 62, 46),
        "rock": (106, 110, 116),
    },
    "MESA": {
        "tree": (86, 74, 56),
        "tree_small": (82, 70, 54),
        "bush": (94, 92, 58),
        "rock": (124, 84, 64),
    },
}

_ROCK_KINDS = frozenset({"rock_large", "rock_medium", "cliff_rock"})


def overview_root_for_vmf(vmf_path: Path, game_dir: Path | None = None) -> Path:
    """Return the game-layout root for overview assets beside ``vmf_path``.

    If the user saved their VMF directly inside ``<empires>/maps/``, return
    ``<empires>`` so overview files go cleanly into ``materials/maps/`` and
    ``resource/maps/`` instead of polluting ``maps/materials/``.
    """

    parent = Path(vmf_path).parent
    if parent.name.lower() == "maps":
        if (parent.parent / "gameinfo.txt").is_file():
            return parent.parent
        if (
            parent.parent.parent.name.lower() == "custom"
            and (parent.parent.parent.parent / "gameinfo.txt").is_file()
        ):
            return parent.parent
    if game_dir is not None:
        try:
            if parent.resolve() == (Path(game_dir) / "maps").resolve():
                return Path(game_dir)
        except OSError:
            pass
    return parent


def overview_sector_size_px(map_width_hu: float, map_height_hu: float) -> int:
    """Return Empires minimap sector size in pixels (256 -> 4x4, 205 -> 5x5 like official maps)."""

    side = overview_side_hu(map_width_hu, map_height_hu)
    return 256 if side <= 20480.0 else 205


@dataclass(frozen=True)
class SectorGrid:
    """The sector grid players see on the in-game minimap (descriptor of :func:`overview_txt_text`).

    Columns are lettered from west to east; rows are numbered from south to north, so the north-east corner of a
    5x5 grid is ``E5``.  The grid covers the square overview area, which is larger than a non-square map.
    """

    left_hu: float
    top_hu: float
    step_hu: float
    count: int

    def column(self, x_hu: float) -> int:
        return max(0, min(self.count - 1, math.floor((float(x_hu) - self.left_hu) / self.step_hu)))

    def row_from_top(self, y_hu: float) -> int:
        return max(0, min(self.count - 1, math.floor((self.top_hu - float(y_hu)) / self.step_hu)))

    @staticmethod
    def column_label(column: int) -> str:
        return chr(ord("A") + column)

    def row_label(self, row_from_top: int) -> str:
        return str(self.count - row_from_top)

    def code_at(self, x_hu: float, y_hu: float) -> str:
        return self.column_label(self.column(x_hu)) + self.row_label(self.row_from_top(y_hu))


def overview_sector_grid(
    map_width_hu: float, map_height_hu: float, *, center_x_hu: float = 0.0, center_y_hu: float = 0.0
) -> SectorGrid:
    """Sector grid of the exported minimap for a map of this size."""

    side = overview_side_hu(map_width_hu, map_height_hu)
    sector_px = overview_sector_size_px(map_width_hu, map_height_hu)
    return SectorGrid(
        left_hu=float(center_x_hu) - side / 2.0,
        top_hu=float(center_y_hu) + side / 2.0,
        step_hu=side * sector_px / OVERVIEW_SIZE_PX,
        count=round(OVERVIEW_SIZE_PX / sector_px),
    )


@dataclass(frozen=True)
class ClientDeployResult:
    """Files written into an Empires client game directory (``maps/``, ``materials/maps/``, ``resource/maps/``)."""

    map_name: str
    bsp_path: Path
    vtf_path: Path | None = None
    vmt_path: Path | None = None
    txt_path: Path | None = None
    res_path: Path | None = None
    local_bsp_path: Path | None = None
    local_res_path: Path | None = None
    vgui_vtf_path: Path | None = None
    vgui_vmt_path: Path | None = None

    @property
    def has_minimap(self) -> bool:
        return self.vtf_path is not None and self.txt_path is not None

    @property
    def all_paths(self) -> tuple[Path, ...]:
        paths: list[Path] = []
        seen: set[Path] = set()
        for p in (
            self.bsp_path,
            self.res_path,
            self.vtf_path,
            self.vmt_path,
            self.vgui_vtf_path,
            self.vgui_vmt_path,
            self.txt_path,
            self.local_bsp_path,
            self.local_res_path,
        ):
            if p is not None and p not in seen:
                seen.add(p)
                paths.append(p)
        return tuple(paths)


def _atomic_write_bytes(path: Path, data: bytes) -> Path:
    return atomic_write_bytes(path, data)


def _atomic_copy_file(source: Path, target: Path) -> Path:
    source_res = source.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.resolve() == source_res:
        return target
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out_stream, source.open("rb") as in_stream:
            shutil.copyfileobj(in_stream, out_stream, length=1024 * 1024)
            out_stream.flush()
            os.fsync(out_stream.fileno())
        atomic_replace(tmp, target)
    except BaseException:
        safe_unlink(tmp, ignore_errors=True)
        raise
    return target


@dataclass(frozen=True)
class OverviewPoint:
    kind: str  # "be_base" | "nf_base" | "resource"
    x_hu: float
    y_hu: float


def overview_side_hu(world_width_hu: float, world_height_hu: float) -> float:
    """Side of the square world area the overview shows (the longer map side)."""

    return float(max(world_width_hu, world_height_hu))


def _world_samples(field: HeightField, size_px: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World x, y of every pixel centre (row 0 = north) and whether it lies inside the map."""

    side = overview_side_hu(field.world_width_hu, field.world_height_hu)
    centres = (np.arange(size_px) + 0.5) / size_px * side - side / 2.0
    xs, ys = np.meshgrid(centres, -centres)
    inside = (np.abs(xs) <= field.world_width_hu / 2.0) & (np.abs(ys) <= field.world_height_hu / 2.0)
    return xs, ys, inside


def _sample_grid(values: np.ndarray, field: HeightField, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    rows, cols = values.shape
    gx = np.clip((xs + field.world_width_hu / 2.0) / field.world_width_hu * (cols - 1), 0.0, cols - 1.0)
    gy = np.clip((ys + field.world_height_hu / 2.0) / field.world_height_hu * (rows - 1), 0.0, rows - 1.0)
    x0 = np.minimum(np.floor(gx).astype(int), max(cols - 2, 0))
    y0 = np.minimum(np.floor(gy).astype(int), max(rows - 2, 0))
    x1, y1 = np.minimum(x0 + 1, cols - 1), np.minimum(y0 + 1, rows - 1)
    tx, ty = gx - x0, gy - y0
    top = values[y0, x0] * (1.0 - tx) + values[y0, x1] * tx
    bottom = values[y1, x0] * (1.0 - tx) + values[y1, x1] * tx
    return top * (1.0 - ty) + bottom * ty


def world_to_pixel(field: HeightField, x_hu: float, y_hu: float, size_px: int) -> tuple[float, float]:
    side = overview_side_hu(field.world_width_hu, field.world_height_hu)
    return (x_hu + side / 2.0) / side * size_px, (side / 2.0 - y_hu) / side * size_px


def render_overview_image(
    field: HeightField,
    road_mask: np.ndarray | None,
    points: tuple[OverviewPoint, ...] = (),
    *,
    size_px: int = OVERVIEW_SIZE_PX,
    tracks: tuple[tuple[tuple[float, float], ...], ...] = (),
    track_width_hu: float = 0.0,
) -> Image.Image:
    """Render a north-up overview of the square world area: height grayscale, roads tinted, tracks, markers.

    ``road_mask`` is sampled on the height-field grid (row 0 = south, like the height field).
    """

    values = np.asarray(field.values, dtype=np.float64)
    relief = float(values.max() - values.min())
    xs, ys, inside = _world_samples(field, size_px)
    normalized = (_sample_grid(values, field, xs, ys) - values.min()) / (relief if relief > 0 else 1.0)
    gray = np.clip(normalized, 0.0, 1.0) * 255.0
    pixels = np.repeat(gray[..., np.newaxis], 3, axis=2).astype(np.float32)
    if road_mask is not None:
        road = np.clip(_sample_grid(np.asarray(road_mask, dtype=np.float64), field, xs, ys), 0.0, 1.0) * 0.45
        road = road[..., np.newaxis].astype(np.float32)
        pixels = pixels * (1.0 - road) + np.array([150.0, 60.0, 30.0], dtype=np.float32) * road
    pixels[~inside] = 0.0
    image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(image)
    side = overview_side_hu(field.world_width_hu, field.world_height_hu)
    track_px = max(2, int(round(track_width_hu / side * size_px)))
    for line in tracks:
        draw.line([world_to_pixel(field, x, y, size_px) for x, y in line], fill=(150, 110, 60), width=track_px)
    colors = {"be_base": (70, 140, 255), "nf_base": (255, 220, 60), "resource": (255, 255, 255)}
    for point in points:
        x_px, y_px = (int(v) for v in world_to_pixel(field, float(point.x_hu), float(point.y_hu), size_px))
        color = colors.get(point.kind, (255, 255, 255))
        radius = 10 if point.kind in ("be_base", "nf_base") else 6
        draw.ellipse([x_px - radius, y_px - radius, x_px + radius, y_px + radius], fill=color)
    return image


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - np.float32(edge0)) / np.float32(max(edge1 - edge0, 1e-6)), np.float32(0.0), np.float32(1.0))
    return t * t * (np.float32(3.0) - np.float32(2.0) * t)


def _box_blur_f32(grid: np.ndarray, radius: float) -> np.ndarray:
    """Fast deterministic separable 2D box blur on a float32 scalar grid (pure NumPy)."""

    r = int(round(radius))
    if r <= 0 or float(grid.max() - grid.min()) <= 1e-6:
        return grid.astype(np.float32, copy=True)
    # Horizontal pass
    h, w = grid.shape
    padded = np.pad(grid.astype(np.float64, copy=False), ((0, 0), (r, r)), mode="edge")
    cs = np.empty((h, w + 2 * r + 1), dtype=np.float64)
    cs[:, 0] = 0.0
    np.cumsum(padded, axis=1, out=cs[:, 1:])
    horiz = (cs[:, 2 * r + 1 :] - cs[:, :w]) / float(2 * r + 1)
    # Vertical pass
    padded_v = np.pad(horiz, ((r, r), (0, 0)), mode="edge")
    cs_v = np.empty((h + 2 * r + 1, w), dtype=np.float64)
    cs_v[0, :] = 0.0
    np.cumsum(padded_v, axis=0, out=cs_v[1:, :])
    out = (cs_v[2 * r + 1 :, :] - cs_v[:h, :]) / float(2 * r + 1)
    return out.astype(np.float32)


def _contour_interval_hu(land_span_hu: float) -> tuple[float, float]:
    span = max(0.0, float(land_span_hu))
    if span <= 256.0:
        return 32.0, 128.0
    if span <= 768.0:
        return 64.0, 256.0
    if span <= 2048.0:
        return 128.0, 512.0
    if span <= 4096.0:
        return 256.0, 1024.0
    return 512.0, 2048.0


def _style_name(state) -> str:
    style = getattr(getattr(state, "terrain_settings", None), "style", None)
    if style is None:
        return "CANYON"
    return str(getattr(style, "value", style)).upper()


def _synthesize_biome_base(
    z: np.ndarray,
    slope_deg: np.ndarray,
    style_key: str,
    water_level_hu: float | None,
) -> np.ndarray:
    """Natural biome-coloured terrain base when Empires textures are unavailable."""

    low_c, mid_c, high_c, cliff_c, _road_c = _BIOME_PALETTES.get(style_key, _BIOME_PALETTES["CANYON"])
    low = np.array(low_c, dtype=np.float32) / np.float32(255.0)
    mid = np.array(mid_c, dtype=np.float32) / np.float32(255.0)
    high = np.array(high_c, dtype=np.float32) / np.float32(255.0)
    cliff = np.array(cliff_c, dtype=np.float32) / np.float32(255.0)

    land_mask = (z >= np.float32(water_level_hu)) if water_level_hu is not None else np.ones_like(z, dtype=bool)
    if np.any(land_mask):
        z_lo = float(np.percentile(z[land_mask], 3))
        z_hi = float(np.percentile(z[land_mask], 97))
    else:
        z_lo, z_hi = float(z.min()), float(z.max())
    span = max(z_hi - z_lo, 1.0)
    h_t = np.clip((z - np.float32(z_lo)) / np.float32(span), np.float32(0.0), np.float32(1.0))

    t1 = np.clip(h_t * np.float32(2.0), np.float32(0.0), np.float32(1.0))[..., None]
    t2 = np.clip((h_t - np.float32(0.5)) * np.float32(2.0), np.float32(0.0), np.float32(1.0))[..., None]
    base = np.where(
        h_t[..., None] < np.float32(0.5),
        low * (np.float32(1.0) - t1) + mid * t1,
        mid * (np.float32(1.0) - t2) + high * t2,
    )
    rock_t = _smoothstep(22.0, 42.0, slope_deg)[..., None]
    base = base * (np.float32(1.0) - rock_t) + cliff * rock_t
    return base.astype(np.float32)


def _paint_smooth_roads(
    rgb: np.ndarray,
    state,
    field: HeightField,
    slope_deg: np.ndarray,
    water_mask: np.ndarray,
    *,
    left: int,
    top: int,
    target_w: int,
    target_h: int,
    size_px: int,
    style_key: str,
) -> None:
    """Paint smooth, round-capped roads and clearly readable ramps with zero blunt decal stubs."""

    from core.track_geometry import track_polylines
    from .empires_starter import effective_track_options

    try:
        track_width_hu, main_only = effective_track_options(state)
    except Exception:
        track_width_hu = float(getattr(getattr(state, "terrain_settings", None), "route_track_width_hu", 0.0) or 0.0)
        main_only = False
    if track_width_hu <= 0.0:
        return
    lines = track_polylines(state, clearance_hu=track_width_hu * 0.35, main_only=main_only)
    if not lines:
        return

    side = overview_side_hu(field.world_width_hu, field.world_height_hu)
    px_per_hu = float(size_px) / side
    res_scale = float(size_px) / float(OVERVIEW_SIZE_PX)
    # Subtle natural road width (readable when scaled down in the corner HUD without looking like tape).
    half_px = max(2.2 * res_scale, min(14.0 * res_scale, (track_width_hu * 0.52) * px_per_hu))
    outer_px = half_px * 1.65

    dist_sq = np.full((target_h, target_w), np.float32(1e12), dtype=np.float32)
    for line in lines:
        if len(line) < 2:
            continue
        pts = [world_to_pixel(field, x, y, size_px) for x, y in line]
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            ax_l, ay_l = ax - left, ay - top
            bx_l, by_l = bx - left, by - top
            dx, dy = bx_l - ax_l, by_l - ay_l
            seg_len_sq = dx * dx + dy * dy
            if seg_len_sq < 1e-6:
                continue
            pad = int(math.ceil(outer_px)) + 2
            c0 = max(0, int(math.floor(min(ax_l, bx_l))) - pad)
            c1 = min(target_w, int(math.ceil(max(ax_l, bx_l))) + pad + 1)
            r0 = max(0, int(math.floor(min(ay_l, by_l))) - pad)
            r1 = min(target_h, int(math.ceil(max(ay_l, by_l))) + pad + 1)
            if c0 >= c1 or r0 >= r1:
                continue
            xs_blk = np.arange(c0, c1, dtype=np.float32)[None, :] + np.float32(0.5 - ax_l)
            ys_blk = np.arange(r0, r1, dtype=np.float32)[:, None] + np.float32(0.5 - ay_l)
            t = np.clip((xs_blk * np.float32(dx) + ys_blk * np.float32(dy)) / np.float32(seg_len_sq), np.float32(0.0), np.float32(1.0))
            ex = xs_blk - t * np.float32(dx)
            ey = ys_blk - t * np.float32(dy)
            d2 = ex * ex + ey * ey
            block = dist_sq[r0:r1, c0:c1]
            np.minimum(block, d2, out=block)

    dist = np.sqrt(dist_sq)
    dry = ~water_mask
    if not np.any((dist < np.float32(outer_px)) & dry):
        return

    _low, _mid, _high, _cliff, road_c = _BIOME_PALETTES.get(style_key, _BIOME_PALETTES["CANYON"])
    road_col = np.array(road_c, dtype=np.float32) / np.float32(255.0)
    shoulder_col = road_col * np.float32(0.84)

    # Smooth shoulder + core road blend so ground lighting & terrain remain organic.
    shoulder_a = (np.float32(1.0) - _smoothstep(half_px * 0.75, outer_px, dist)) * np.float32(0.24)
    core_a = (np.float32(1.0) - _smoothstep(half_px * 0.45, half_px * 1.05, dist)) * np.float32(0.46)
    shoulder_a = np.where(dry, shoulder_a, np.float32(0.0))
    core_a = np.where(dry, core_a, np.float32(0.0))

    # Subtle dark edge casing on sloped ramps (slope > 10 deg) so climbable ramps pop against cliffs.
    ramp_factor = _smoothstep(9.0, 18.0, slope_deg)
    edge_band = (
        _smoothstep(half_px * 0.75, half_px * 1.02, dist)
        * (np.float32(1.0) - _smoothstep(half_px * 1.08, half_px * 1.50, dist))
        * ramp_factor
        * np.float32(0.32)
    )
    edge_band = np.where(dry, edge_band, np.float32(0.0))

    # Preserve underlying terrain shading contrast on roads without letting shadows bury dirt tracks.
    luma = (rgb[..., 0] * np.float32(0.299) + rgb[..., 1] * np.float32(0.587) + rgb[..., 2] * np.float32(0.114))
    shade_mod = np.clip(luma / np.float32(0.52), np.float32(0.80), np.float32(1.16))[..., None]
    road_lit = np.clip(road_col * shade_mod, np.float32(0.0), np.float32(1.0))
    shoulder_lit = np.clip(shoulder_col * shade_mod, np.float32(0.0), np.float32(1.0))

    # Slight warm lift on ramp treads so ramps crossing dark cliffs stay legible.
    ramp_lift = (core_a * ramp_factor * np.float32(0.14))[..., None]

    rgb[...] = rgb * (np.float32(1.0) - shoulder_a[..., None]) + shoulder_lit * shoulder_a[..., None]
    rgb[...] = rgb * (np.float32(1.0) - core_a[..., None]) + road_lit * core_a[..., None]
    rgb[...] = np.clip(rgb + ramp_lift, np.float32(0.0), np.float32(1.0))
    rgb[...] = rgb * (np.float32(1.0) - edge_band[..., None]) + np.float32(0.08) * edge_band[..., None]


def _paint_minimap_props(
    rgb: np.ndarray,
    state,
    field: HeightField,
    profile,
    *,
    left: int,
    top: int,
    target_w: int,
    target_h: int,
    size_px: int,
    style_key: str,
) -> None:
    """Paint crisp, natural-scale overhead trees and rock cover (matching official Empires maps)."""

    has_manual_or_zones = bool(getattr(state, "manual_props", ()) or getattr(state, "prop_zones", ()))
    if (profile is None or float(getattr(profile, "prop_density", 0.0)) <= 0.0) and not has_manual_or_zones:
        return
    try:
        from core.props import PROP_KINDS, PropSettings, all_prop_placements
    except Exception:
        return

    density = float(getattr(profile, "prop_density", 0.0)) if profile is not None else 0.0
    seed_offset = int(getattr(profile, "prop_seed_offset", 0)) if profile is not None else 0
    placements = all_prop_placements(
        state,
        field,
        PropSettings(density=density, seed_offset=seed_offset),
    )
    if not placements:
        return

    side = overview_side_hu(field.world_width_hu, field.world_height_hu)
    px_per_hu = float(size_px) / side
    res_scale = float(size_px) / float(OVERVIEW_SIZE_PX)
    radius_map = {kind.kind_id: kind.footprint_radius_hu for kind in PROP_KINDS}
    palette = _PROP_MINIMAP_PALETTES.get(style_key, _PROP_MINIMAP_PALETTES["CANYON"])

    # Pass 1: subtle soft shadows toward SE (consistent with NW cartographic lighting).
    shadow_dx, shadow_dy = 1.6 * res_scale, 1.8 * res_scale
    cull_pad = max(10.0, 10.0 * res_scale)
    resolved = []
    for prop in placements:
        is_rock = prop.kind_id in _ROCK_KINDS
        world_r = radius_map.get(prop.kind_id, 90.0)
        # Keep minimap prop silhouettes compact and refined (never giant polygon blobs).
        scale = 0.42 if is_rock else 0.56
        r_px = max(
            1.6 * res_scale,
            min((6.5 if is_rock else 8.0) * res_scale, world_r * px_per_hu * scale),
        )
        px_x, px_y = world_to_pixel(field, prop.x, prop.y, size_px)
        cx, cy = px_x - left, px_y - top
        if cx < -cull_pad or cx > target_w + cull_pad or cy < -cull_pad or cy > target_h + cull_pad:
            continue
        if is_rock:
            col = palette["rock"]
        elif prop.kind_id == "bush":
            col = palette["bush"]
        elif prop.kind_id == "tree_small":
            col = palette["tree_small"]
        else:
            col = palette["tree"]
        resolved.append((cx, cy, r_px, col, is_rock, prop.variant, prop.yaw_degrees))

    for cx, cy, r_px, _col, is_rock, _var, _yaw in resolved:
        scx = cx + (shadow_dx * 0.65 if is_rock else shadow_dx)
        scy = cy + (shadow_dy * 0.65 if is_rock else shadow_dy)
        sr = r_px * (0.95 if is_rock else 1.05)
        c0 = max(0, int(scx - sr - 1))
        c1 = min(target_w, int(scx + sr + 2))
        r0 = max(0, int(scy - sr - 1))
        r1 = min(target_h, int(scy + sr + 2))
        if c0 >= c1 or r0 >= r1:
            continue
        dx = np.arange(c0, c1, dtype=np.float32)[None, :] + np.float32(0.5 - scx)
        dy = np.arange(r0, r1, dtype=np.float32)[:, None] + np.float32(0.5 - scy)
        d = np.hypot(dx, dy) / np.float32(max(sr, 1.0))
        a = np.clip((np.float32(1.0) - d) * np.float32(1.3), np.float32(0.0), np.float32(1.0))
        strength = np.float32(0.24 if is_rock else 0.34)
        rgb[r0:r1, c0:c1] *= np.float32(1.0) - (a * a * strength)[..., None]

    # Pass 2: crisp overhead canopies & rocks.
    for cx, cy, r_px, col, is_rock, variant, yaw in resolved:
        c0 = max(0, int(cx - r_px - 1))
        c1 = min(target_w, int(cx + r_px + 2))
        r0 = max(0, int(cy - r_px - 1))
        r1 = min(target_h, int(cy + r_px + 2))
        if c0 >= c1 or r0 >= r1:
            continue
        dx = np.arange(c0, c1, dtype=np.float32)[None, :] + np.float32(0.5 - cx)
        dy = np.arange(r0, r1, dtype=np.float32)[:, None] + np.float32(0.5 - cy)
        angle = np.arctan2(dy, dx) + np.float32(math.radians(yaw))
        wobble = (
            np.float32(1.0) + np.float32(0.14) * np.cos(np.float32(3.0 if is_rock else 5.0) * angle + np.float32(variant))
        )
        d = np.hypot(dx, dy) / (np.float32(r_px) * wobble)
        mask = np.clip((np.float32(1.0) - d) * np.float32(max(r_px * 1.15, 1.2)), np.float32(0.0), np.float32(1.0))
        if not np.any(mask > 0):
            continue
        jitter = np.float32(0.90 + 0.20 * ((variant * 31 + int(yaw)) % 10) / 10.0)
        base_col = (np.array(col, dtype=np.float32) * (jitter / np.float32(255.0)))
        # NW lit highlight + subtle rim darkening for crisp overhead depth.
        toward = (-dx * np.float32(0.707) - dy * np.float32(0.707)) / np.float32(max(r_px, 1.0))
        shade = np.clip(np.float32(0.98) + np.float32(0.28) * toward - np.float32(0.18) * d, np.float32(0.52), np.float32(1.22))
        a = (mask * np.float32(0.78 if is_rock else 0.86))[..., None]
        block = rgb[r0:r1, c0:c1]
        block[:] = block * (np.float32(1.0) - a) + (base_col * shade[..., None]) * a


def _paint_minimap_structures(
    rgb: np.ndarray,
    state,
    field: HeightField,
    *,
    left: int,
    top: int,
    target_w: int,
    target_h: int,
    size_px: int,
) -> None:
    """Render placed ``StructurePrefab``s (bridges, bunkers, retaining walls) crisply onto the minimap."""

    structures = tuple(getattr(state, "structures", ()) or ())
    if not structures:
        return
    try:
        from core.structures import StructureKind, structure_footprint_xy
    except Exception:
        return

    layer = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer, "RGBA")
    res_scale = float(size_px) / float(OVERVIEW_SIZE_PX)
    shadow_off = 2.0 * res_scale
    line_w = max(1, int(round(res_scale)))
    for item in structures:
        corners = structure_footprint_xy(item)
        pts = [
            (world_to_pixel(field, x, y, size_px)[0] - left, world_to_pixel(field, x, y, size_px)[1] - top)
            for x, y in corners
        ]
        # Subtle SE drop shadow for immediate tactical contrast over water & terrain
        shadow_pts = [(px + shadow_off, py + shadow_off) for px, py in pts]
        draw.polygon(shadow_pts, fill=(14, 16, 20, 120))
        if item.kind is StructureKind.BRIDGE:
            draw.polygon(pts, fill=(122, 126, 132, 245), outline=(218, 222, 226, 240))
            # Center dashed road cue so commanders immediately spot tank crossings over rivers/oceans
            p_w = (0.5 * (pts[0][0] + pts[3][0]), 0.5 * (pts[0][1] + pts[3][1]))
            p_e = (0.5 * (pts[1][0] + pts[2][0]), 0.5 * (pts[1][1] + pts[2][1]))
            draw.line([p_w, p_e], fill=(228, 214, 152, 220), width=line_w)
        elif item.kind is StructureKind.BUNKER:
            draw.polygon(pts, fill=(166, 156, 138, 245), outline=(56, 52, 46, 240))
        else:
            draw.polygon(pts, fill=(144, 134, 122, 245), outline=(52, 48, 44, 235))

    arr = np.asarray(layer, dtype=np.float32) * np.float32(1.0 / 255.0)
    alpha = arr[..., 3:4]
    rgb[:] = rgb * (np.float32(1.0) - alpha) + arr[..., :3] * alpha


def _draw_tactical_hud_overlays(
    image: Image.Image,
    state,
    field: HeightField,
    *,
    size_px: int,
    left: int,
    top: int,
    target_w: int,
    target_h: int,
) -> Image.Image:
    """Draw restrained, high-utility Empires overlays (subtle base rings, resource halos, sector labels)."""

    overlay = Image.new("RGBA", (size_px, size_px), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    side = overview_side_hu(field.world_width_hu, field.world_height_hu)
    px_per_hu = float(size_px) / side
    res_scale = float(size_px) / float(OVERVIEW_SIZE_PX)

    # 1. Subtle inner frame on rectangular maps so the playable boundary reads cleanly.
    if left > 2 or top > 2:
        draw.rectangle(
            [left, top, left + target_w - 1, top + target_h - 1],
            outline=(92, 104, 116, 85),
            width=max(1, int(round(res_scale))),
        )

    # 2. Understated main-base orientation rings (cool slate-blue for BE, warm muted crimson for NF).
    base_specs = (
        (getattr(state, "be_base", None), (86, 154, 232, 92), (86, 154, 232, 22)),
        (getattr(state, "nf_base", None), (226, 98, 78, 92), (226, 98, 78, 22)),
    )
    base_r_min = max(4, int(round(16.0 * res_scale)))
    base_r_max = max(base_r_min, int(round(36.0 * res_scale)))
    base_stroke_w = max(1, int(round(2.0 * res_scale)))
    base_pad = max(1, int(round(res_scale)))
    for base, ring_rgba, fill_rgba in base_specs:
        if base is None:
            continue
        bx, by = world_to_pixel(field, float(base.x), float(base.y), size_px)
        rad_hu = float(getattr(base, "radius_hu", 0.0) or 1100.0)
        r_px = max(base_r_min, min(base_r_max, int(round(rad_hu * px_per_hu * 0.65))))
        draw.ellipse([bx - r_px, by - r_px, bx + r_px, by + r_px], fill=fill_rgba)
        draw.ellipse(
            [bx - r_px - base_pad, by - r_px - base_pad, bx + r_px + base_pad, by + r_px + base_pad],
            outline=(12, 14, 18, 95),
            width=base_stroke_w,
        )
        draw.ellipse([bx - r_px, by - r_px, bx + r_px, by + r_px], outline=ring_rgba, width=base_stroke_w)

    # 3. Crisp, hollow warm-gold rings around resource nodes (like emp_coast: readable, zero clutter).
    resources = tuple(getattr(state, "resources", ()) or ())
    ring_r = max(5, int(round(size_px * 0.0075)))  # ~8 px at 1024x1024
    res_outer_w = max(2, int(round(3.0 * res_scale)))
    res_inner_w = max(1, int(round(2.0 * res_scale)))
    res_pad = max(1, int(round(res_scale)))
    for res in resources:
        rx, ry = world_to_pixel(field, float(res.x), float(res.y), size_px)
        draw.ellipse(
            [rx - ring_r - res_pad, ry - ring_r - res_pad, rx + ring_r + res_pad, ry + ring_r + res_pad],
            outline=(12, 14, 18, 190),
            width=res_outer_w,
        )
        draw.ellipse(
            [rx - ring_r, ry - ring_r, rx + ring_r, ry + ring_r],
            outline=(238, 204, 78, 215),
            width=res_inner_w,
        )

    # 4. Subtle perimeter sector labels (A1..E5 or A1..D4) aligned 1:1 with resource/maps/<map>.txt.
    # Empires numbers columns A..Z left-to-right and rows 1..N bottom-to-top (verified on emp_canyon / emp_mvalley / emp_isle).
    # ``overview_sector_size_px`` is defined in 1024-px VTF space, so scale it to the target render size.
    sector_px = float(overview_sector_size_px(state.map_width_hu, state.map_height_hu)) * res_scale
    grid = overview_sector_grid(state.map_width_hu, state.map_height_hu)
    cols = rows = grid.count
    font_px = max(14, int(round(size_px * 0.023)))
    try:
        font = ImageFont.load_default(size=font_px)
    except TypeError:
        font = ImageFont.load_default()
    inset = max(6, int(round(size_px * 0.010)))
    outline_px = max(1, int(round(res_scale)))
    outline_offsets = (
        (-outline_px, 0),
        (outline_px, 0),
        (0, -outline_px),
        (0, outline_px),
        (outline_px, outline_px),
    )
    for r_idx in range(rows):
        for c_idx in range(cols):
            # Perimeter cells only — keep the center battlefield completely clean and unobstructed.
            if 0 < r_idx < rows - 1 and 0 < c_idx < cols - 1:
                continue
            label = grid.column_label(c_idx) + grid.row_label(r_idx)
            tx = int(round(c_idx * sector_px)) + inset
            ty = int(round(r_idx * sector_px)) + inset
            for ox, oy in outline_offsets:
                draw.text((tx + ox, ty + oy), label, fill=(10, 12, 16, 150), font=font)
            draw.text((tx, ty), label, fill=(232, 238, 244, 168), font=font)

    composited = Image.alpha_composite(image.convert("RGBA"), overlay)
    return composited.convert("RGB")


def render_tactical_overview_image(
    state,
    field: HeightField,
    *,
    terrain=None,
    appearance_rgb: np.ndarray | None = None,
    profile=None,
    size_px: int = OVERVIEW_SIZE_PX,
    include_overlays: bool = True,
) -> Image.Image:
    """Render an official-grade Empires tactical minimap (north-up, 1024x1024, square world bounds).

    Combines real Empires ground textures (or a biome palette fallback) with:
    - crisp directional hillshade, cliff-rim contrast, and steep-slope playability separation,
    - very subtle land contour lines for instant high-ground awareness,
    - clear water shoreline and shallow/deep fordability bathymetry,
    - smooth round-capped roads with highlighted climbable ramps,
    - natural-scale overhead foliage/rock silhouettes,
    - graceful dark outer border vignette,
    - understated base rings, hollow resource node halos, and aligned perimeter sector labels.
    """

    side = overview_side_hu(field.world_width_hu, field.world_height_hu)
    target_w = max(1, min(size_px, int(round(float(field.world_width_hu) / side * size_px))))
    target_h = max(1, min(size_px, int(round(float(field.world_height_hu) / side * size_px))))
    left = (size_px - target_w) // 2
    top = (size_px - target_h) // 2
    style_key = _style_name(state)

    # Sample world height on every pixel inside the active map rectangle (row 0 = north).
    xs_1d = -field.world_width_hu / 2.0 + (np.arange(target_w, dtype=np.float64) + 0.5) / target_w * field.world_width_hu
    ys_1d = field.world_height_hu / 2.0 - (np.arange(target_h, dtype=np.float64) + 0.5) / target_h * field.world_height_hu
    xs_grid, ys_grid = np.meshgrid(xs_1d, ys_1d)
    z = _sample_grid(np.asarray(field.values, dtype=np.float64), field, xs_grid, ys_grid).astype(np.float32)

    hu_per_px = float(side) / float(size_px)
    dz_drow, dz_dcol = np.gradient(z, np.float32(hu_per_px))
    dz_dx = dz_dcol
    dz_dy = -dz_drow  # north is up (negative row direction)
    grad_mag = np.hypot(dz_dx, dz_dy)
    slope_deg = np.degrees(np.arctan(grad_mag)).astype(np.float32)

    water_level_hu: float | None = None
    if terrain is not None and getattr(terrain, "water_level_hu", None) is not None:
        water_level_hu = float(terrain.water_level_hu)
    elif getattr(getattr(state, "terrain_result", None), "water_level_hu", None) is not None:
        water_level_hu = float(state.terrain_result.water_level_hu)
    else:
        try:
            from core import landscape_profile

            if landscape_profile(state.terrain_settings.style).uses_water:
                water_level_hu = 280.0
        except Exception:
            water_level_hu = None
    water_mask = (z < np.float32(water_level_hu)) if water_level_hu is not None else np.zeros_like(z, dtype=bool)
    land_mask = ~water_mask

    has_appearance = appearance_rgb is not None
    if has_appearance:
        src_arr = np.asarray(appearance_rgb, dtype=np.uint8)
        if src_arr.ndim != 3 or src_arr.shape[2] < 3:
            raise ValueError("appearance_rgb must be an (H, W, 3) uint8 RGB array")
        resized = Image.fromarray(src_arr[:, :, :3], mode="RGB").resize((target_w, target_h), Image.LANCZOS)
        rgb = np.asarray(resized, dtype=np.float32) * np.float32(1.0 / 255.0)
    else:
        rgb = _synthesize_biome_base(z, slope_deg, style_key, water_level_hu)

    # --- Cartographic relief, cliff-rim AO & steep-slope playability separation ---
    inv_len = np.float32(1.0) / np.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + np.float32(1.0))
    nx = -dz_dx * inv_len
    ny = -dz_dy * inv_len
    nz = inv_len

    # NW primary light (-0.60, +0.60, 0.53) + soft NE fill (0.30, +0.35, 0.89).
    shade_nw = np.clip(nx * np.float32(-0.60) + ny * np.float32(0.60) + nz * np.float32(0.53), np.float32(0.0), np.float32(1.0))
    shade_fill = np.clip(nx * np.float32(0.30) + ny * np.float32(0.35) + nz * np.float32(0.89), np.float32(0.0), np.float32(1.0))
    hill = shade_nw * np.float32(0.68) + shade_fill * np.float32(0.32)

    # Strong hillshade on synthesized fallback; refined boost on already-lit Empires appearance.
    if has_appearance:
        relief_gain = np.float32(0.88) + hill * np.float32(0.24)
    else:
        relief_gain = np.float32(0.58) + hill * np.float32(0.66)

    z_relief = max(float(z.max() - z.min()), 1.0)
    local_mean_z = _box_blur_f32(z, max(4.0, size_px * 0.011))
    local_scale = np.float32(max(160.0, z_relief * 0.14))
    concavity = np.clip((local_mean_z - z) / local_scale, np.float32(0.0), np.float32(1.0))
    convexity = np.clip((z - local_mean_z) / local_scale, np.float32(0.0), np.float32(1.0))

    # Vehicle-climbability cliff emphasis (~28..45 deg): impassable cliffs darken & get a crisp base shadow.
    steep_t = _smoothstep(27.0, 45.0, slope_deg)
    near_cliff = _box_blur_f32(steep_t, max(3.0, size_px * 0.006))
    cliff_foot_ao = concavity * np.clip(near_cliff * np.float32(2.4), np.float32(0.0), np.float32(1.0))
    crest_rim = convexity * np.clip(near_cliff * np.float32(1.8), np.float32(0.0), np.float32(1.0))

    # Apply land-only relief & cliff contrast (keep water clean).
    land_gain = relief_gain * (np.float32(1.0) - np.float32(0.26) * steep_t) * (np.float32(1.0) - np.float32(0.36) * cliff_foot_ao)
    land_gain = land_gain + np.float32(0.07) * crest_rim
    gain = np.where(land_mask, land_gain, np.float32(1.0))
    rgb *= gain[..., None]

    # Subtle desaturation toward cool stone on very steep impassable cliffs so flat playable zones pop.
    luma_pre = rgb[..., 0] * np.float32(0.299) + rgb[..., 1] * np.float32(0.587) + rgb[..., 2] * np.float32(0.114)
    cliff_desat = np.where(land_mask, steep_t * np.float32(0.26), np.float32(0.0))[..., None]
    stone_tone = np.stack([luma_pre * np.float32(0.97), luma_pre * np.float32(0.98), luma_pre * np.float32(1.02)], axis=-1)
    rgb = rgb * (np.float32(1.0) - cliff_desat) + stone_tone * cliff_desat

    # Very subtle elevation contour lines on climbable land (high-ground cue without clutter).
    if np.any(land_mask):
        land_span = float(z[land_mask].max() - z[land_mask].min())
        if land_span >= 96.0:
            minor_hu, major_hu = _contour_interval_hu(land_span)
            px_grad = np.maximum(np.hypot(dz_drow, dz_dcol) * np.float32(hu_per_px), np.float32(1e-3))
            usable = land_mask & (slope_deg < np.float32(40.0)) & (slope_deg > np.float32(2.5))

            def _contour_mask(step_hu: float, width_px: float) -> np.ndarray:
                phase = np.mod(z, np.float32(step_hu))
                dist_hu = np.minimum(phase, np.float32(step_hu) - phase)
                dist_px = dist_hu / px_grad
                return np.clip(np.float32(width_px) - dist_px, np.float32(0.0), np.float32(1.0))

            minor_m = np.where(usable, _contour_mask(minor_hu, 0.85), np.float32(0.0)) * np.float32(0.055)
            major_m = np.where(usable, _contour_mask(major_hu, 1.15), np.float32(0.0)) * np.float32(0.115)
            contour_a = np.maximum(minor_m, major_m)[..., None]
            sepia = np.array((0.14, 0.12, 0.09), dtype=np.float32)
            rgb = rgb * (np.float32(1.0) - contour_a) + sepia * contour_a

    # --- Water shoreline & fordability bathymetry ---
    if water_level_hu is not None and np.any(water_mask):
        depth = np.maximum(np.float32(water_level_hu) - z, np.float32(0.0))
        tropical = style_key in ("ISLANDS", "COAST")
        shallow_col = np.array((0.26, 0.62, 0.68) if tropical else (0.20, 0.48, 0.58), dtype=np.float32)
        deep_col = np.array((0.08, 0.24, 0.40) if tropical else (0.07, 0.18, 0.30), dtype=np.float32)
        depth_t = np.clip(depth / np.float32(150.0), np.float32(0.0), np.float32(1.0))
        water_col = shallow_col * (np.float32(1.0) - depth_t[..., None]) + deep_col * depth_t[..., None]
        if not has_appearance:
            w_opacity = np.clip(np.float32(0.45) + np.float32(0.50) * np.sqrt(depth_t), np.float32(0.0), np.float32(0.94))[..., None]
            blended_w = rgb * (np.float32(1.0) - w_opacity) + water_col * w_opacity
            rgb = np.where(water_mask[..., None], blended_w, rgb)
        else:
            # Gently reinforce depth clarity so shallow vs deep water always reads cleanly on the HUD.
            reinforce = np.where(water_mask, np.float32(0.22), np.float32(0.0))[..., None]
            rgb = rgb * (np.float32(1.0) - reinforce) + water_col * reinforce

        # Crisp shoreline foam/edge (0..10 HU) + subtle fordability threshold line (~48 HU).
        shore = np.where(water_mask, np.clip((np.float32(10.0) - depth) / np.float32(10.0), np.float32(0.0), np.float32(1.0)), np.float32(0.0))
        shore = (shore * shore * np.float32(0.32))[..., None]
        rgb = rgb * (np.float32(1.0) - shore) + np.array((0.86, 0.90, 0.88), dtype=np.float32) * shore

        ford_band = np.where(
            water_mask,
            np.clip(np.float32(1.0) - np.abs(depth - np.float32(48.0)) / np.float32(8.0), np.float32(0.0), np.float32(1.0)) * np.float32(0.18),
            np.float32(0.0),
        )[..., None]
        rgb = rgb * (np.float32(1.0) - ford_band) + np.array((0.05, 0.14, 0.24), dtype=np.float32) * ford_band

    # --- Smooth roads & ramps (no sticking-out rectangular decal ends) ---
    _paint_smooth_roads(
        rgb,
        state,
        field,
        slope_deg,
        water_mask,
        left=left,
        top=top,
        target_w=target_w,
        target_h=target_h,
        size_px=size_px,
        style_key=style_key,
    )

    # --- Architectural structures (bridges, bunkers, retaining walls) above roads & water ---
    _paint_minimap_structures(
        rgb,
        state,
        field,
        left=left,
        top=top,
        target_w=target_w,
        target_h=target_h,
        size_px=size_px,
    )

    # --- Natural-scale overhead props (trees & rock cover) ---
    _paint_minimap_props(
        rgb,
        state,
        field,
        profile,
        left=left,
        top=top,
        target_w=target_w,
        target_h=target_h,
        size_px=size_px,
        style_key=style_key,
    )

    # --- Balanced HUD-friendly luminance roll-off (keeps live HUD icons ultra-legible) ---
    # Soft knee above 0.72 caps peak brightness around ~0.84 so white HUD icons remain sharp even on snow.
    rgb = np.where(
        rgb > np.float32(0.72),
        np.float32(0.72) + (rgb - np.float32(0.72)) * np.float32(0.42),
        rgb,
    )

    # --- Crisp, tight outer edge vignette into dark HUD frame ---
    fade_px = max(6.0, size_px * 0.011)
    dx_edge = np.minimum(np.arange(target_w, dtype=np.float32), np.arange(target_w - 1, -1, -1, dtype=np.float32))[None, :]
    dy_edge = np.minimum(np.arange(target_h, dtype=np.float32), np.arange(target_h - 1, -1, -1, dtype=np.float32))[:, None]
    edge_dist = np.minimum(dx_edge, dy_edge)
    edge_t = _smoothstep(0.0, fade_px, edge_dist)[..., None]
    pad_rgb = np.array(OVERVIEW_PADDING_RGB, dtype=np.float32) / np.float32(255.0)
    rgb = pad_rgb * (np.float32(1.0) - edge_t) + rgb * edge_t

    canvas = Image.new("RGB", (size_px, size_px), OVERVIEW_PADDING_RGB)
    active_img = Image.fromarray(np.clip(rgb * np.float32(255.0) + np.float32(0.5), 0, 255).astype(np.uint8), mode="RGB")
    canvas.paste(active_img, (left, top))

    if include_overlays:
        canvas = _draw_tactical_hud_overlays(
            canvas,
            state,
            field,
            size_px=size_px,
            left=left,
            top=top,
            target_w=target_w,
            target_h=target_h,
        )
    return canvas


def write_vtf_72(image: Image.Image, path: Path) -> Path:
    """Write one 1024x1024 BGR888 VTF 7.2 file (row 0 = north, official CLAMPS|CLAMPT|NOMIP|NOLOD flags)."""

    rgb = image.convert("RGB").resize((OVERVIEW_SIZE_PX, OVERVIEW_SIZE_PX), Image.LANCZOS)
    # First stored row = north edge, like the official overviews (D-133); no flip.
    bgr_data = np.array(rgb)[..., ::-1].tobytes()
    header = struct.pack(
        "<4s 2I I 2H I 2H 4s 3f 4s f I B i 2B H",
        b"VTF\0",
        7,
        2,
        80,
        OVERVIEW_SIZE_PX,
        OVERVIEW_SIZE_PX,
        VTF_OVERVIEW_FLAGS,
        1,
        0,
        b"\0\0\0\0",
        0.0,
        0.0,
        0.0,
        b"\0\0\0\0",
        1.0,
        3,
        1,
        -1,
        0,
        0,
        1,
    )
    header += b"\0" * (80 - len(header))
    return _atomic_write_bytes(path, header + bgr_data)


def render_appearance_overview_image(
    appearance_rgb: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    *,
    size_px: int = OVERVIEW_SIZE_PX,
) -> Image.Image:
    """Fit a north-up textured top-down appearance render into the square Empires overview frame.

    Matches the exact square world bounds written by :func:`overview_txt_text` so
    world coordinates map 1:1 to overview pixels without stretching.
    """

    rgb = np.asarray(appearance_rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("appearance_rgb must be an (H, W, 3) uint8 RGB array")
    src = Image.fromarray(rgb[:, :, :3], mode="RGB")
    side = overview_side_hu(world_width_hu, world_height_hu)
    target_w = max(1, min(size_px, int(round(float(world_width_hu) / side * size_px))))
    target_h = max(1, min(size_px, int(round(float(world_height_hu) / side * size_px))))
    resized = src.resize((target_w, target_h), Image.LANCZOS)
    canvas = Image.new("RGB", (size_px, size_px), OVERVIEW_PADDING_RGB)
    left = (size_px - target_w) // 2
    top = (size_px - target_h) // 2
    canvas.paste(resized, (left, top))
    return canvas


def overview_vmt_text(map_name: str) -> str:
    """Return the UnlitGeneric overview material following deployed maps."""

    if not map_name or any(character in map_name for character in '"\r\n'):
        raise ValueError("map_name must be a non-empty VMT-safe string")
    return f'''"UnlitGeneric"
{{
    "$baseTexture" "maps/{map_name}"
    "$vertexcolor" 1
    "$vertexalpha" 1
    "$no_fullbright" 1
    "$ignorez" 1
    "%keywords" "empires"
}}'''


def overview_txt_text(
    map_name: str,
    map_width_hu: float,
    map_height_hu: float,
) -> str:
    """Return the ``resource/maps`` descriptor: square bounds around the map centre (D-133)."""

    side = overview_side_hu(map_width_hu, map_height_hu)
    sector = overview_sector_size_px(map_width_hu, map_height_hu)

    def _number(value: float) -> str:
        number = float(value)
        return str(int(number)) if number.is_integer() else str(number)

    min_bounds_x = _number(-side / 2.0)
    min_bounds_y = _number(side / 2.0)
    max_bounds_x = _number(side / 2.0)
    max_bounds_y = _number(-side / 2.0)
    return f'''"{map_name}"
{{
\t"image"\t\t"maps/{map_name}"

\t"min_image_x"\t"0"
\t"min_image_y"\t"0"

\t"max_image_x"\t"1024"
\t"max_image_y"\t"1024"

\t"min_bounds_x"\t"{min_bounds_x}"
\t"min_bounds_y"\t"{min_bounds_y}"

\t"max_bounds_x"\t"{max_bounds_x}"
\t"max_bounds_y"\t"{max_bounds_y}"

\t"sector_width"\t"{sector}"
\t"sector_height"\t"{sector}"

\t"min_zoom"\t"1"
\t"max_zoom"\t"0.25"

\t"nf_description" "Generated with Mapire."
\t"nf_objective" "Build refineries to gain resources and destroy the enemy command vehicle."
\t"imp_description" "Generated with Mapire."
\t"imp_objective" "Build refineries to gain resources and destroy the enemy command vehicle."
}}
'''


def _try_render_clean_appearance_image(
    state,
    terrain,
    texture_game_dir: Path | None,
    profile=None,
    *,
    longest_side_px: int = OVERVIEW_SIZE_PX,
) -> tuple[np.ndarray | None, object | None]:
    """Render clean Empires ground textures without chunky preview tracks/props for the minimap."""

    if terrain is None or texture_game_dir is None:
        return None, profile
    from .game_paths import is_empires_game_dir

    if not is_empires_game_dir(texture_game_dir):
        return None, profile
    try:
        from .skybox_assets import gui_starter_profile
        from .terrain_appearance import AppearanceError, game_texture_source, render_terrain_appearance

        resolved_profile = profile if profile is not None else gui_starter_profile(state)
        rendered = render_terrain_appearance(
            state,
            terrain,
            game_texture_source(str(texture_game_dir)),
            resolved_profile,
            longest_side_px=max(64, int(longest_side_px)),
            include_tracks=False,
            include_props=False,
        )
        return rendered.rgb, resolved_profile
    except (AppearanceError, OSError, ValueError):
        return None, profile


def render_minimap_overview_image(
    state,
    field: HeightField,
    *,
    terrain=None,
    appearance_rgb: np.ndarray | None = None,
    texture_game_dir: Path | None = None,
    profile=None,
    size_px: int = OVERVIEW_SIZE_PX,
    include_overlays: bool = True,
) -> Image.Image:
    """Render the colored, shaded in-game tactical minimap overview image.

    Shared by both BSP overview asset generation (:func:`write_overview_assets`)
    and standalone PNG/TGA export (:func:`export_minimap_image`) so exported
    minimaps match what Empires displays in-game.
    """

    resolved_profile = profile
    rgb = appearance_rgb
    # Prefer clean ground textures (without chunky 2D preview decals/blobs) whenever
    # Empires textures are accessible, so roads/ramps/props render cleanly for the minimap.
    if rgb is None:
        rgb, resolved_profile = _try_render_clean_appearance_image(
            state,
            terrain,
            texture_game_dir,
            profile=profile,
            longest_side_px=int(size_px),
        )
    if resolved_profile is None:
        try:
            from .skybox_assets import gui_starter_profile

            resolved_profile = gui_starter_profile(state)
        except Exception:
            resolved_profile = None

    return render_tactical_overview_image(
        state,
        field,
        terrain=terrain,
        appearance_rgb=rgb,
        profile=resolved_profile if terrain is not None else None,
        size_px=size_px,
        include_overlays=include_overlays,
    )


def export_minimap_image(
    state,
    field: HeightField,
    path: Path,
    *,
    terrain=None,
    appearance_rgb: np.ndarray | None = None,
    texture_game_dir: Path | None = None,
    profile=None,
    size_px: int = OVERVIEW_SIZE_PX,
    include_overlays: bool = True,
) -> Path:
    """Render and atomically write the colored tactical minimap overview as PNG or TGA."""

    target = Path(path)
    suffix = target.suffix.lower()
    if suffix not in (".png", ".tga"):
        target = target.with_suffix(".png")
        suffix = ".png"
    image = render_minimap_overview_image(
        state,
        field,
        terrain=terrain,
        appearance_rgb=appearance_rgb,
        texture_game_dir=texture_game_dir,
        profile=profile,
        size_px=size_px,
        include_overlays=include_overlays,
    )
    buf = io.BytesIO()
    fmt = "TGA" if suffix == ".tga" else "PNG"
    image.convert("RGB").save(buf, format=fmt)
    return _atomic_write_bytes(target, buf.getvalue())


def write_overview_assets(
    state,
    field: HeightField,
    map_name: str,
    game_dir: Path,
    *,
    terrain=None,
    appearance_rgb: np.ndarray | None = None,
    texture_game_dir: Path | None = None,
    profile=None,
) -> tuple[Path, Path, Path]:
    """Write ``materials/maps/<map>.vtf/.vmt`` and ``resource/maps/<map>.txt`` below ``game_dir``.

    Always renders a crisp Empires tactical minimap combining real Empires ground
    textures (when available) or a biome terrain base with cliff/slope relief,
    water bathymetry, smooth roads/ramps, natural-scale props, subtle base/resource
    markers, and perimeter sector coordinates aligned with ``resource/maps/<map>.txt``.
    """

    image = render_minimap_overview_image(
        state,
        field,
        terrain=terrain,
        appearance_rgb=appearance_rgb,
        texture_game_dir=texture_game_dir,
        profile=profile,
        size_px=OVERVIEW_SIZE_PX,
        include_overlays=True,
    )
    root = Path(game_dir)
    material_dir = root / "materials" / "maps"
    resource_dir = root / "resource" / "maps"
    material_dir.mkdir(parents=True, exist_ok=True)
    resource_dir.mkdir(parents=True, exist_ok=True)
    vtf = write_vtf_72(image, material_dir / f"{map_name}.vtf")
    vmt = _atomic_write_bytes(
        material_dir / f"{map_name}.vmt",
        (overview_vmt_text(map_name) + "\n").encode("utf-8"),
    )
    txt = _atomic_write_bytes(
        resource_dir / f"{map_name}.txt",
        overview_txt_text(map_name, state.map_width_hu, state.map_height_hu).encode("utf-8"),
    )
    return vtf, vmt, txt


def map_res_text(
    map_name: str,
    *,
    include_overview: bool = True,
    extra_files: tuple[str, ...] | list[str] = (),
) -> str:
    """Return the Source/Empires ``maps/<map>.res`` download list in KeyValues format."""

    clean_name = sanitize_map_name(map_name)
    entries: list[str] = [
        f"maps/{clean_name}.bsp",
        f"maps/{clean_name}.res",
    ]
    if include_overview:
        entries.extend(
            (
                f"materials/maps/{clean_name}.vmt",
                f"materials/maps/{clean_name}.vtf",
                f"resource/maps/{clean_name}.txt",
            )
        )
    seen = set(entries)
    for raw in extra_files:
        normalized = str(raw).replace("\\", "/").lstrip("/")
        if normalized and normalized not in seen:
            seen.add(normalized)
            entries.append(normalized)
    lines = ['"Resources"', "{"]
    lines.extend(f'\t"{entry}" "file"' for entry in entries)
    lines.append("}")
    return "\n".join(lines) + "\n"


def write_map_res_file(
    map_name: str,
    game_dir: Path,
    *,
    include_overview: bool = True,
    extra_files: tuple[str, ...] | list[str] = (),
) -> Path:
    """Write ``<game_dir>/maps/<map>.res`` download list atomically."""

    clean_name = sanitize_map_name(map_name)
    res_path = Path(game_dir) / "maps" / f"{clean_name}.res"
    return _atomic_write_bytes(
        res_path,
        map_res_text(clean_name, include_overview=include_overview, extra_files=extra_files).encode("utf-8"),
    )


def deploy_client_map_bundle(
    bsp_path: Path,
    game_dir: Path,
    map_name: str,
    *,
    overview_source_root: Path | None = None,
) -> ClientDeployResult:
    """Copy a compiled BSP, its minimap overview files, and ``maps/<map>.res`` into Empires' client folders.

    Places:
    - ``<game_dir>/maps/<map_name>.bsp``
    - ``<game_dir>/maps/<map_name>.res``
    - ``<game_dir>/materials/maps/<map_name>.vtf``
    - ``<game_dir>/materials/maps/<map_name>.vmt``
    - ``<game_dir>/resource/maps/<map_name>.txt``
    """

    clean_name = sanitize_map_name(map_name)
    root = Path(game_dir)
    local_bsp: Path | None = None
    local_res: Path | None = None
    distinct_local_root = False
    if overview_source_root is not None:
        src_root = Path(overview_source_root)
        try:
            distinct_local_root = src_root.resolve() != root.resolve()
        except OSError:
            distinct_local_root = src_root != root
        if distinct_local_root:
            # Place clean <map>.bsp + <map>.res directly in <save_folder>/maps/ before copying to <game>/maps/
            # so self-contained map/custom folders are always complete even if <game>/maps/<map>.bsp is locked.
            local_bsp = _atomic_copy_file(Path(bsp_path), src_root / "maps" / f"{clean_name}.bsp")
            local_extras: list[str] = []
            for rel_str in (
                f"materials/maps/{clean_name}.vmt",
                f"materials/maps/{clean_name}.vtf",
                f"materials/vgui/maps/{clean_name}.vmt",
                f"materials/vgui/maps/{clean_name}.vtf",
                f"resource/maps/{clean_name}.txt",
            ):
                if (src_root / Path(rel_str)).is_file():
                    local_extras.append(rel_str)
            local_res = write_map_res_file(clean_name, src_root, include_overview=False, extra_files=local_extras)

    deployed_bsp = _atomic_copy_file(Path(bsp_path), root / "maps" / f"{clean_name}.bsp")
    vtf_out: Path | None = None
    vmt_out: Path | None = None
    vgui_vtf_out: Path | None = None
    vgui_vmt_out: Path | None = None
    txt_out: Path | None = None
    if overview_source_root is not None:
        src_root = Path(overview_source_root)
        rel_targets = (
            ("vtf", Path("materials") / "maps" / f"{clean_name}.vtf"),
            ("vmt", Path("materials") / "maps" / f"{clean_name}.vmt"),
            ("vgui_vtf", Path("materials") / "vgui" / "maps" / f"{clean_name}.vtf"),
            ("vgui_vmt", Path("materials") / "vgui" / "maps" / f"{clean_name}.vmt"),
            ("txt", Path("resource") / "maps" / f"{clean_name}.txt"),
        )
        copied: dict[str, Path] = {}
        for key, rel in rel_targets:
            src_file = src_root / rel
            if src_file.is_file():
                copied[key] = _atomic_copy_file(src_file, root / rel)
        vtf_out = copied.get("vtf")
        vmt_out = copied.get("vmt")
        vgui_vtf_out = copied.get("vgui_vtf")
        vgui_vmt_out = copied.get("vgui_vmt")
        txt_out = copied.get("txt")
    res_extras: list[str] = []
    if vmt_out is not None:
        res_extras.append(f"materials/maps/{clean_name}.vmt")
    if vtf_out is not None:
        res_extras.append(f"materials/maps/{clean_name}.vtf")
    if vgui_vmt_out is not None:
        res_extras.append(f"materials/vgui/maps/{clean_name}.vmt")
    if vgui_vtf_out is not None:
        res_extras.append(f"materials/vgui/maps/{clean_name}.vtf")
    if txt_out is not None:
        res_extras.append(f"resource/maps/{clean_name}.txt")
    res_out = write_map_res_file(clean_name, root, include_overview=False, extra_files=res_extras)
    return ClientDeployResult(
        map_name=clean_name,
        bsp_path=deployed_bsp,
        vtf_path=vtf_out,
        vmt_path=vmt_out,
        txt_path=txt_out,
        res_path=res_out,
        local_bsp_path=local_bsp,
        local_res_path=local_res,
        vgui_vtf_path=vgui_vtf_out,
        vgui_vmt_path=vgui_vmt_out,
    )


__all__ = [
    "ClientDeployResult",
    "OVERVIEW_PADDING_RGB",
    "OVERVIEW_SIZE_PX",
    "OverviewPoint",
    "VTF_OVERVIEW_FLAGS",
    "deploy_client_map_bundle",
    "export_minimap_image",
    "map_res_text",
    "overview_root_for_vmf",
    "SectorGrid",
    "overview_sector_grid",
    "overview_sector_size_px",
    "overview_side_hu",
    "overview_txt_text",
    "overview_vmt_text",
    "render_appearance_overview_image",
    "render_minimap_overview_image",
    "render_overview_image",
    "render_tactical_overview_image",
    "sanitize_map_name",
    "write_map_res_file",
    "write_overview_assets",
    "write_vtf_72",
]
