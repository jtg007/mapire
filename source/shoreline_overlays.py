"""Animated scrolling surf-wave overlays tracing beaches & lakeshores (``gm_fork`` shoreline technique).

Uses Empires' verified ``desert/shore_wave_001`` (``UnlitTwoTexture`` + ``$additive 1`` +
``TextureScroll``) projected along gentle shoreline contours just inland/astride ``water_level_hu``
so beaches have living surf foam instead of a razor-sharp water-to-sand cutoff.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from core.terrain.heightfield import HeightField

from .vmf.document import Solid, VMFEntity
from .vmf.ids import DeterministicIdAllocator
from .vmf.writer import format_float

SHORE_WAVE_MATERIAL = "desert/shore_wave_001"
MAX_FACES_PER_OVERLAY = 64


def _displacement_faces(solids: Sequence[Solid]) -> list[tuple[int, float, float, float, float]]:
    faces: list[tuple[int, float, float, float, float]] = []
    for solid in solids:
        for side in solid.sides:
            if side.displacement is not None:
                xs = [pt.x for pt in side.plane]
                ys = [pt.y for pt in side.plane]
                faces.append((side.vmf_id, min(xs), max(xs), min(ys), max(ys)))
    return faces


def build_shoreline_wave_overlays(
    field: HeightField,
    water_level_hu: float,
    solids: Sequence[Solid],
    ids: DeterministicIdAllocator,
    *,
    material: str = SHORE_WAVE_MATERIAL,
    max_overlays: int = 72,
    spacing_hu: float = 420.0,
    strip_half_length_hu: float = 240.0,
    strip_half_width_hu: float = 96.0,
    visgroup_id: int | None = None,
) -> tuple[VMFEntity, ...]:
    """Place animated scrolling surf-wave ``info_overlay`` bands along gentle beach shorelines."""

    budget = max(0, int(max_overlays))
    if budget == 0:
        return ()
    faces = _displacement_faces(solids)
    if not faces:
        return ()

    wl = float(water_level_hu)
    values = np.asarray(field.values, dtype=np.float64)
    rows, cols = values.shape
    if rows < 4 or cols < 4:
        return ()

    dx = field.world_width_hu / max(cols - 1, 1)
    dy = field.world_height_hu / max(rows - 1, 1)
    gy, gx = np.gradient(values, dy, dx)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    half_w = field.world_width_hu / 2.0
    half_h = field.world_height_hu / 2.0
    xs_grid = np.linspace(-half_w, half_w, cols)
    ys_grid = np.linspace(-half_h, half_h, rows)

    # Identify gentle shoreline band straddling water_level_hu (only beaches & gentle coves, never sheer cliffs).
    shore_band = (values >= wl - 18.0) & (values <= wl + 36.0) & (slope_deg >= 1.2) & (slope_deg <= 24.0)
    shore_band[:1, :] = shore_band[-1:, :] = shore_band[:, :1] = shore_band[:, -1:] = False
    cells = np.argwhere(shore_band)
    if cells.size == 0:
        return ()

    # Deterministic spatial ordering sorted by distance from water_level_hu so exact waterline cells win first.
    err = np.abs(values[cells[:, 0], cells[:, 1]] - (wl + 6.0))
    order = np.argsort(err, kind="mergesort")

    placed_xy: list[tuple[float, float]] = []
    entities: list[VMFEntity] = []
    edge_margin = 256.0

    for idx in order:
        if len(entities) >= budget:
            break
        r, c = int(cells[idx, 0]), int(cells[idx, 1])
        cx = float(xs_grid[c])
        cy = float(ys_grid[r])
        if abs(cx) > half_w - edge_margin or abs(cy) > half_h - edge_margin:
            continue
        if any(math.hypot(cx - ox, cy - oy) < spacing_hu for ox, oy in placed_xy):
            continue

        # Gradient points uphill (inland); V points inland so scrolling waves wash up onto the sand.
        g_mag = math.hypot(float(gx[r, c]), float(gy[r, c]))
        if g_mag < 1e-4:
            continue
        in_x, in_y = float(gx[r, c]) / g_mag, float(gy[r, c]) / g_mag
        # Tangent along shoreline contour.
        tan_x, tan_y = -in_y, in_x

        ux, uy = tan_x * strip_half_length_hu, tan_y * strip_half_length_hu
        vx, vy = in_x * strip_half_width_hu, in_y * strip_half_width_hu
        corners = (
            (cx - ux - vx, cy - uy - vy),
            (cx - ux + vx, cy - uy + vy),
            (cx + ux + vx, cy + uy + vy),
            (cx + ux - vx, cy + uy - vy),
        )
        cxs, cys = zip(*corners)
        min_x, max_x = min(cxs), max(cxs)
        min_y, max_y = min(cys), max(cys)
        hit_sides = [
            fid for fid, x0, x1, y0, y1 in faces
            if x0 < max_x and x1 > min_x and y0 < max_y and y1 > min_y
        ]
        if not hit_sides or len(hit_sides) > MAX_FACES_PER_OVERLAY:
            continue

        origin = f"{format_float(cx)} {format_float(cy)} 0"
        props = [
            ("material", material),
            ("sides", " ".join(str(fid) for fid in hit_sides)),
            ("RenderOrder", "1"),
            ("StartU", "0"),
            ("EndU", "1"),
            ("StartV", "0"),
            ("EndV", "1"),
            ("BasisOrigin", origin),
            ("BasisU", "1 0 0"),
            ("BasisV", "0 1 0"),
            ("BasisNormal", "0 0 1"),
        ]
        for corner_idx, (px, py) in enumerate(corners):
            props.append((f"uv{corner_idx}", f"{format_float(px - cx)} {format_float(py - cy)} 0"))
        props.extend((("fademindist", "9000"), ("fademaxdist", "11500"), ("origin", origin)))
        entities.append(
            VMFEntity(
                entity_id=ids.allocate(),
                classname="info_overlay",
                properties=tuple(props),
                visgroup_id=visgroup_id,
            )
        )
        placed_xy.append((cx, cy))

    return tuple(entities)


__all__ = [
    "SHORE_WAVE_MATERIAL",
    "build_shoreline_wave_overlays",
]
