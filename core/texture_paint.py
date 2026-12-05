"""Non-destructive 2D/3D procedural texture-alpha paint strokes (Preview = Export).

Pure Python + NumPy, zero Qt or Source I/O imports.  Strokes live on
``TextureSettings.paint_strokes`` (outside ``generation_inputs``), so painting
never invalidates a committed heightfield or procedural props while feeding
``starter_surface()`` identically for VMF displacement export, the 3D GPU
splat texture, and the 2D Game-Look preview.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .layout import Point2D

if TYPE_CHECKING:
    from .symmetry.types import SymmetryMode

TEXTURE_PAINT_STRENGTH_RANGE: tuple[float, float] = (0.01, 1.0)
TEXTURE_PAINT_HARDNESS_RANGE: tuple[float, float] = (0.0, 1.0)
DEFAULT_TEXTURE_PAINT_HARDNESS: float = 0.35

_PATH_EPSILON = 1e-3


class TexturePaintMode(str, Enum):
    """Non-destructive terrain surface paint brush modes."""

    CLIFF_ROCK = "CLIFF_ROCK"      # Paint cliff/rock (alpha_main -> 1, clears dirt/path)
    GRASS_FLOOR = "GRASS_FLOOR"    # Restore grass/floor (alpha_main -> 0, clears dirt/path)
    DIRT_GRAVEL = "DIRT_GRAVEL"    # Paint dirt/gravel/sand (path_mask & path_alpha -> 1, clears rock)
    ERASE_PAINT = "ERASE_PAINT"    # Erase painted overrides back toward procedural starter_surface()


LEGACY_PAINT_MODE_ALIASES: dict[str, TexturePaintMode] = {
    "BLEND_TO_SECOND": TexturePaintMode.CLIFF_ROCK,
    "BLEND_TO_FIRST": TexturePaintMode.GRASS_FLOOR,
}


def parse_texture_paint_mode(raw: object) -> TexturePaintMode | None:
    """Parse canonical or legacy serialized paint mode string, or return ``None`` if unknown."""

    if isinstance(raw, TexturePaintMode):
        return raw
    if not isinstance(raw, str):
        return None
    key = raw.strip().upper()
    if key in LEGACY_PAINT_MODE_ALIASES:
        return LEGACY_PAINT_MODE_ALIASES[key]
    try:
        return TexturePaintMode(key)
    except ValueError:
        return None


@dataclass(frozen=True)
class TexturePaintStroke:
    """One deterministic world-space texture-alpha paint stroke."""

    mode: TexturePaintMode
    points: tuple[Point2D, ...]
    radius_hu: float
    strength: float = 0.85
    hardness: float = DEFAULT_TEXTURE_PAINT_HARDNESS

    def __post_init__(self) -> None:
        if isinstance(self.points, (list, tuple)):
            object.__setattr__(self, "points", tuple(self.points))


def mirror_texture_paint_strokes(
    stroke: TexturePaintStroke,
    symmetry_mode: SymmetryMode,
) -> tuple[TexturePaintStroke, ...]:
    """Return ``(stroke, *mirrored_partners)`` for ``180°``, ``X``, ``Y``, and ``4-way`` symmetry."""

    from .symmetry.geometry import symmetric_polylines

    partners = symmetric_polylines(stroke.points, symmetry_mode)
    if not partners:
        return (stroke,)
    return (
        stroke,
        *(
            TexturePaintStroke(
                mode=stroke.mode,
                points=pts,
                radius_hu=stroke.radius_hu,
                strength=stroke.strength,
                hardness=stroke.hardness,
            )
            for pts in partners
        ),
    )


def _distance_to_polyline(
    xs: np.ndarray,
    ys: np.ndarray,
    points: Sequence[Point2D],
) -> np.ndarray:
    """Minimum Euclidean distance (HU) from every grid sample to ``points``."""

    if len(points) == 1:
        p0 = points[0]
        return np.hypot(xs - float(p0.x), ys - float(p0.y))
    best_sq = np.full(xs.shape, np.inf, dtype=np.float64)
    for first, second in zip(points, points[1:]):
        ax, ay = float(first.x), float(first.y)
        bx, by = float(second.x), float(second.y)
        dx, dy = bx - ax, by - ay
        len_sq = dx * dx + dy * dy
        if len_sq <= 1e-12:
            d_sq = (xs - ax) ** 2 + (ys - ay) ** 2
        else:
            t = np.clip(((xs - ax) * dx + (ys - ay) * dy) / len_sq, 0.0, 1.0)
            px = ax + t * dx
            py = ay + t * dy
            d_sq = (xs - px) ** 2 + (ys - py) ** 2
        best_sq = np.minimum(best_sq, d_sq)
    return np.sqrt(best_sq)


def _brush_falloff(dist: np.ndarray, radius: float, hardness: float) -> np.ndarray:
    """C2 quintic brush falloff: flat ``1.0`` inside ``hardness * radius``, smooth fade to ``0`` at ``radius``."""

    hard = float(np.clip(hardness, 0.0, 0.95))
    inner = radius * hard
    span = max(radius - inner, 1e-6)
    u = np.clip((dist - inner) / span, 0.0, 1.0)
    quintic = u * u * u * (u * (6.0 * u - 15.0) + 10.0)
    return np.where(dist <= inner, 1.0, 1.0 - quintic)


def _grid_bbox_indices(
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
    world_width_hu: float,
    world_height_hu: float,
    rows: int,
    cols: int,
    *,
    y_top_down: bool,
) -> tuple[int, int, int, int, np.ndarray, np.ndarray]:
    """Return clipped ``(r0, r1, c0, c1, grid_x, grid_y)`` matching either HeightField or north-up splat layout."""

    half_w = world_width_hu / 2.0
    half_h = world_height_hu / 2.0
    if y_top_down:
        # Pixel centers matching source/preview_assets.py splat_rgba layout (row 0 = north +half_h).
        px_x = world_width_hu / float(cols)
        px_y = world_height_hu / float(rows)
        c0 = max(0, int(math.floor((min_x + half_w) / px_x - 0.5)) - 1)
        c1 = min(cols, int(math.ceil((max_x + half_w) / px_x - 0.5)) + 2)
        r0 = max(0, int(math.floor((half_h - max_y) / px_y - 0.5)) - 1)
        r1 = min(rows, int(math.ceil((half_h - min_y) / px_y - 0.5)) + 2)
        grid_x = -half_w + (np.arange(c0, c1, dtype=np.float64) + 0.5) * px_x
        grid_y = half_h - (np.arange(r0, r1, dtype=np.float64) + 0.5) * px_y
    else:
        # Node centers matching HeightField layout (row 0 = south -half_h).
        step_x = world_width_hu / max(cols - 1, 1)
        step_y = world_height_hu / max(rows - 1, 1)
        c0 = max(0, int(math.floor((min_x + half_w) / step_x)) - 1)
        c1 = min(cols, int(math.ceil((max_x + half_w) / step_x)) + 2)
        r0 = max(0, int(math.floor((min_y + half_h) / step_y)) - 1)
        r1 = min(rows, int(math.ceil((max_y + half_h) / step_y)) + 2)
        grid_x = -half_w + np.arange(c0, c1, dtype=np.float64) * step_x
        grid_y = -half_h + np.arange(r0, r1, dtype=np.float64) * step_y
    return r0, r1, c0, c1, grid_x, grid_y


def apply_texture_paint_strokes(
    alpha_main: np.ndarray,
    path_mask: np.ndarray | None,
    path_alpha: np.ndarray | None,
    world_width_hu: float,
    world_height_hu: float,
    strokes: Sequence[TexturePaintStroke],
    *,
    procedural_alpha_main: np.ndarray | None = None,
    procedural_path_mask: np.ndarray | None = None,
    procedural_path_alpha: np.ndarray | None = None,
    y_top_down: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, bool]:
    """Apply ``strokes`` non-destructively to ``(alpha_main, path_mask, path_alpha)``.

    Returns ``(out_alpha, out_path_mask, out_path_alpha, has_dirt_layer)``.
    ``procedural_*`` optionally supply the pre-paint baseline used by
    :attr:`TexturePaintMode.ERASE_PAINT` (defaulting to the input arrays).
    """

    cur_alpha = np.clip(np.array(alpha_main, dtype=np.float64, copy=True), 0.0, 1.0)
    rows, cols = cur_alpha.shape
    had_path = path_mask is not None
    cur_path = (
        np.clip(np.array(path_mask, dtype=np.float64, copy=True), 0.0, 1.0)
        if path_mask is not None
        else np.zeros((rows, cols), dtype=np.float64)
    )
    if path_alpha is not None:
        cur_path_alpha = np.clip(np.array(path_alpha, dtype=np.float64, copy=True), 0.0, 1.0)
    elif path_mask is not None:
        cur_path_alpha = cur_path.copy()
    else:
        cur_path_alpha = np.zeros((rows, cols), dtype=np.float64)

    if not strokes or rows < 2 or cols < 2:
        return (
            cur_alpha,
            cur_path if had_path else None,
            cur_path_alpha if had_path else None,
            had_path,
        )

    base_alpha = (
        np.clip(np.asarray(procedural_alpha_main, dtype=np.float64), 0.0, 1.0)
        if procedural_alpha_main is not None
        else cur_alpha.copy()
    )
    base_path = (
        np.clip(np.asarray(procedural_path_mask, dtype=np.float64), 0.0, 1.0)
        if procedural_path_mask is not None
        else cur_path.copy()
    )
    base_path_alpha = (
        np.clip(np.asarray(procedural_path_alpha, dtype=np.float64), 0.0, 1.0)
        if procedural_path_alpha is not None
        else cur_path_alpha.copy()
    )

    any_dirt_touched = had_path
    for stroke in strokes:
        if not stroke.points or stroke.radius_hu <= 0.0 or stroke.strength <= 0.0:
            continue
        radius = float(stroke.radius_hu)
        strength = float(np.clip(stroke.strength, 0.0, 1.0))
        xs_pts = [float(p.x) for p in stroke.points]
        ys_pts = [float(p.y) for p in stroke.points]
        r0, r1, c0, c1, grid_x, grid_y = _grid_bbox_indices(
            min(xs_pts) - radius,
            max(xs_pts) + radius,
            min(ys_pts) - radius,
            max(ys_pts) + radius,
            world_width_hu,
            world_height_hu,
            rows,
            cols,
            y_top_down=y_top_down,
        )
        if c0 >= c1 or r0 >= r1:
            continue
        xx, yy = np.meshgrid(grid_x, grid_y)
        dist = _distance_to_polyline(xx, yy, stroke.points)
        weight = _brush_falloff(dist, radius, stroke.hardness) * strength
        if not np.any(weight > 0.0):
            continue

        a_patch = cur_alpha[r0:r1, c0:c1]
        p_patch = cur_path[r0:r1, c0:c1]
        pa_patch = cur_path_alpha[r0:r1, c0:c1]

        if stroke.mode is TexturePaintMode.CLIFF_ROCK:
            a_patch[:] = a_patch + (1.0 - a_patch) * weight
            p_patch[:] = p_patch * (1.0 - weight)
            pa_patch[:] = pa_patch * (1.0 - weight)
        elif stroke.mode is TexturePaintMode.GRASS_FLOOR:
            a_patch[:] = a_patch * (1.0 - weight)
            p_patch[:] = p_patch * (1.0 - weight)
            pa_patch[:] = pa_patch * (1.0 - weight)
        elif stroke.mode is TexturePaintMode.DIRT_GRAVEL:
            p_patch[:] = p_patch + (1.0 - p_patch) * weight
            pa_patch[:] = pa_patch + (1.0 - pa_patch) * weight
            a_patch[:] = a_patch * (1.0 - weight)
            any_dirt_touched = True
        elif stroke.mode is TexturePaintMode.ERASE_PAINT:
            ba_patch = base_alpha[r0:r1, c0:c1]
            bp_patch = base_path[r0:r1, c0:c1]
            bpa_patch = base_path_alpha[r0:r1, c0:c1]
            a_patch[:] = a_patch * (1.0 - weight) + ba_patch * weight
            p_patch[:] = p_patch * (1.0 - weight) + bp_patch * weight
            pa_patch[:] = pa_patch * (1.0 - weight) + bpa_patch * weight

    cur_alpha = np.clip(cur_alpha, 0.0, 1.0)
    cur_path = np.where(cur_path < _PATH_EPSILON, 0.0, np.clip(cur_path, 0.0, 1.0))
    cur_path_alpha = np.where(cur_path <= 0.0, 0.0, np.clip(cur_path_alpha, 0.0, 1.0))

    has_path_values = any_dirt_touched and bool(np.any(cur_path > 0.0))
    return (
        cur_alpha,
        cur_path if has_path_values else None,
        cur_path_alpha if has_path_values else None,
        has_path_values,
    )


def apply_texture_paint_to_splat_rgba(
    current_splat_rgba: np.ndarray,
    procedural_splat_rgba: np.ndarray | None,
    world_width_hu: float,
    world_height_hu: float,
    strokes: Sequence[TexturePaintStroke],
) -> np.ndarray:
    """Fast live-drag update for north-up uint8 ``(H, W, 4)`` GPU ``splat_rgba``.

    Channels match ``source/preview_assets.py``:
    ``0 = alpha_main``, ``1 = path_mask``, ``2 = alpha_path``, ``3 = water_depth_norm``.
    """

    src = np.asarray(current_splat_rgba, dtype=np.uint8)
    if not strokes or src.ndim != 3 or src.shape[2] != 4:
        return np.ascontiguousarray(src.copy())

    inv255 = 1.0 / 255.0
    cur_a = src[..., 0].astype(np.float64) * inv255
    cur_p = src[..., 1].astype(np.float64) * inv255
    cur_pa = src[..., 2].astype(np.float64) * inv255

    if procedural_splat_rgba is not None and procedural_splat_rgba.shape == src.shape:
        proc = np.asarray(procedural_splat_rgba, dtype=np.uint8)
        proc_a = proc[..., 0].astype(np.float64) * inv255
        proc_p = proc[..., 1].astype(np.float64) * inv255
        proc_pa = proc[..., 2].astype(np.float64) * inv255
    else:
        proc_a, proc_p, proc_pa = cur_a, cur_p, cur_pa

    out_a, out_p, out_pa, _ = apply_texture_paint_strokes(
        cur_a,
        cur_p,
        cur_pa,
        world_width_hu,
        world_height_hu,
        strokes,
        procedural_alpha_main=proc_a,
        procedural_path_mask=proc_p,
        procedural_path_alpha=proc_pa,
        y_top_down=True,
    )

    out = np.empty_like(src)
    out[..., 0] = np.clip(out_a * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    if out_p is not None and out_pa is not None:
        out[..., 1] = np.clip(out_p * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        out[..., 2] = np.clip(out_pa * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    else:
        out[..., 1] = 0
        out[..., 2] = out[..., 0]
    out[..., 3] = src[..., 3]
    return np.ascontiguousarray(out)


__all__ = [
    "DEFAULT_TEXTURE_PAINT_HARDNESS",
    "LEGACY_PAINT_MODE_ALIASES",
    "TEXTURE_PAINT_HARDNESS_RANGE",
    "TEXTURE_PAINT_STRENGTH_RANGE",
    "TexturePaintMode",
    "TexturePaintStroke",
    "apply_texture_paint_strokes",
    "apply_texture_paint_to_splat_rgba",
    "mirror_texture_paint_strokes",
    "parse_texture_paint_mode",
]
