"""Automatic Source VIS optimization: buried ``toolsnodraw`` ridge cores & ``func_viscluster`` volumes.

This module promotes the buried-blocker prototype from ``tools/prepare_vis_blockers.py``
into the V2 export pipeline and pairs it with safe open-valley ``func_viscluster`` air
volumes:

1. **Buried VIS blockers (``tools/toolsnodraw`` world brushes):**
   Reads the exact emitted displacement vertices from the terrain solids, decomposes
   high-elevation ridges into non-overlapping grid-snapped rectangles, and buries solid
   ``tools/toolsnodraw`` cores strictly below the minimum displacement vertex of every
   covered tile (default ``>= 128 HU`` clearance) down to the world hull floor.  Because
   displacements do not block VIS on their own in Source Engine, these opaque buried cores
   split the map's PVS across ridges and mountains, cutting in-game draw calls and VVIS
   portal flow.

2. **Open-valley ``func_viscluster`` entities (``tools/toolstrigger`` brush entities):**
   Groups open sky air columns over unobstructed valley basins—strictly above terrain,
   water, and structures, strictly below the sky ceiling, and padded away from every
   buried ridge blocker—so ``vvis`` merges empty sky visleaves instead of computing
   thousands of redundant open-air visibility portals.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import math
from typing import Sequence

import numpy as np

from core.terrain.heightfield import HeightField

from .vmf.brush import box_solid
from .vmf.document import Solid, VMFEntity
from .vmf.ids import DeterministicIdAllocator
from .world_hull import (
    HULL_CEILING_CLEARANCE_HU,
    HULL_FLOOR_CLEARANCE_HU,
    HULL_MIN_THICKNESS_HU,
    HULL_THICKNESS_HU,
    SOURCE_MAX_COORD_HU,
)

# Half-open displacement tile rectangle: (south, north, west, east).
TileRectangle = tuple[int, int, int, int]

VIS_BLOCKER_MATERIAL = "tools/toolsnodraw"
VIS_CLUSTER_MATERIAL = "tools/toolstrigger"
VIS_GRID_SNAP_HU = 64.0


@dataclass(frozen=True)
class VisOptimizationSettings:
    """Deterministic configuration for buried VIS blockers and ``func_viscluster`` volumes."""

    enabled: bool = True
    blocker_enabled: bool = True
    blocker_min_relief_hu: float = 192.0
    blocker_clearance_hu: float = 64.0
    blocker_min_tiles: int = 1
    blocker_max_solids: int = 64
    blocker_height_tiers: tuple[float, ...] = (0.70, 0.42, 0.20)
    blocker_interior_only: bool = False
    blocker_subdivisions: int = 2
    viscluster_enabled: bool = True
    viscluster_min_open_tiles: int = 4
    viscluster_max_span_hu: float = 4096.0
    viscluster_floor_clearance_hu: float = 128.0
    viscluster_ceiling_clearance_hu: float = 256.0
    viscluster_perimeter_inset_hu: float = 64.0
    viscluster_min_height_hu: float = 256.0
    viscluster_max_entities: int = 24
    viscluster_min_map_extent_hu: float = 6144.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be a bool")
        if not isinstance(self.blocker_enabled, bool):
            raise ValueError("blocker_enabled must be a bool")
        if not isinstance(self.viscluster_enabled, bool):
            raise ValueError("viscluster_enabled must be a bool")
        if not isinstance(self.blocker_interior_only, bool):
            raise ValueError("blocker_interior_only must be a bool")
        if isinstance(self.blocker_subdivisions, bool) or self.blocker_subdivisions not in (1, 2):
            raise ValueError("blocker_subdivisions must be 1 or 2")
        for name in (
            "blocker_min_relief_hu",
            "blocker_clearance_hu",
            "viscluster_max_span_hu",
            "viscluster_floor_clearance_hu",
            "viscluster_ceiling_clearance_hu",
            "viscluster_perimeter_inset_hu",
            "viscluster_min_height_hu",
            "viscluster_min_map_extent_hu",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0")
        if self.blocker_clearance_hu < 16.0:
            raise ValueError("blocker_clearance_hu must be >= 16 HU to guarantee buried solids")
        for name in (
            "blocker_min_tiles",
            "blocker_max_solids",
            "viscluster_min_open_tiles",
            "viscluster_max_entities",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be a positive integer")
        tiers = tuple(float(t) for t in self.blocker_height_tiers)
        if any(not math.isfinite(t) or not (0.0 < t < 1.0) for t in tiers):
            raise ValueError("blocker_height_tiers values must lie strictly in (0, 1)")
        object.__setattr__(self, "blocker_height_tiers", tiers)


DEFAULT_VIS_OPTIMIZATION_SETTINGS = VisOptimizationSettings()


@dataclass(frozen=True)
class DisplacementTileGrid:
    """Exact tile-boundary coordinates and per-tile vertex Z bounds from emitted displacements.

    Heights are stored in true Source world Z (``start_position.z + distance``) so any export
    Z-offset is automatically reflected in both tile and 2x2 sub-tile bounds.
    """

    xs: tuple[float, ...]
    ys: tuple[float, ...]
    tile_min_z: np.ndarray  # shape (rows, cols)
    tile_max_z: np.ndarray  # shape (rows, cols)
    base_z_hu: float = 0.0
    sub_xs: tuple[float, ...] = ()
    sub_ys: tuple[float, ...] = ()
    sub_tile_min_z: np.ndarray | None = None  # shape (2*rows, 2*cols)
    sub_tile_max_z: np.ndarray | None = None  # shape (2*rows, 2*cols)

    @property
    def rows(self) -> int:
        return int(self.tile_min_z.shape[0])

    @property
    def cols(self) -> int:
        return int(self.tile_min_z.shape[1])


@dataclass(frozen=True)
class VisBoxSpec:
    """One planned axis-aligned VIS solid (blocker or viscluster) prior to VMF ID allocation."""

    rectangle: TileRectangle
    min_x_hu: float
    max_x_hu: float
    min_y_hu: float
    max_y_hu: float
    min_z_hu: float
    max_z_hu: float
    clearance_hu: float


@dataclass(frozen=True)
class VisOptimizationSummary:
    """UI-ready status and coverage statistics for buried VIS blockers and ``func_viscluster`` volumes."""

    enabled: bool
    blocker_count: int
    viscluster_count: int
    total_tiles: int
    blocker_tiles_covered: int
    viscluster_tiles_covered: int
    blocker_tile_ratio: float
    viscluster_tile_ratio: float
    blocker_area_hu2: float
    viscluster_area_hu2: float
    total_map_area_hu2: float
    min_blocker_clearance_hu: float | None
    status_text: str


@dataclass(frozen=True)
class VisOptimizationPlan:
    """ID-free deterministic plan of buried blockers and ``func_viscluster`` air boxes."""

    blockers: tuple[VisBoxSpec, ...]
    visclusters: tuple[VisBoxSpec, ...]
    blocker_tiles_covered: int
    viscluster_tiles_covered: int
    min_blocker_clearance_hu: float | None
    warnings: tuple[str, ...] = ()
    total_tiles: int = 0
    blocker_area_hu2: float = 0.0
    viscluster_area_hu2: float = 0.0
    total_map_area_hu2: float = 0.0

    def summary(self, *, enabled: bool = True) -> VisOptimizationSummary:
        """Build a UI-ready :class:`VisOptimizationSummary` from this plan."""

        return summarize_vis_optimization(self, enabled=enabled)


def summarize_vis_optimization(
    plan: VisOptimizationPlan | None,
    *,
    enabled: bool = True,
) -> VisOptimizationSummary:
    """Return UI-ready status/statistics metadata for one VIS optimization plan (or disabled state)."""

    if not enabled or plan is None:
        return VisOptimizationSummary(
            enabled=False,
            blocker_count=0,
            viscluster_count=0,
            total_tiles=0,
            blocker_tiles_covered=0,
            viscluster_tiles_covered=0,
            blocker_tile_ratio=0.0,
            viscluster_tile_ratio=0.0,
            blocker_area_hu2=0.0,
            viscluster_area_hu2=0.0,
            total_map_area_hu2=0.0,
            min_blocker_clearance_hu=None,
            status_text="VIS optimization disabled",
        )

    b_count = len(plan.blockers)
    v_count = len(plan.visclusters)
    b_area = float(plan.blocker_area_hu2)
    if b_area <= 0.0 and plan.blockers:
        b_area = sum(
            max(0.0, float(spec.max_x_hu) - float(spec.min_x_hu))
            * max(0.0, float(spec.max_y_hu) - float(spec.min_y_hu))
            for spec in plan.blockers
        )
    v_area = float(plan.viscluster_area_hu2)
    if v_area <= 0.0 and plan.visclusters:
        v_area = sum(
            max(0.0, float(spec.max_x_hu) - float(spec.min_x_hu))
            * max(0.0, float(spec.max_y_hu) - float(spec.min_y_hu))
            for spec in plan.visclusters
        )
    total_area = float(plan.total_map_area_hu2)
    total_tiles = int(plan.total_tiles)
    if total_area > 0.0:
        b_ratio = min(1.0, max(0.0, b_area / total_area))
        v_ratio = min(1.0, max(0.0, v_area / total_area))
    elif total_tiles > 0:
        b_ratio = min(1.0, max(0.0, float(plan.blocker_tiles_covered) / float(total_tiles)))
        v_ratio = min(1.0, max(0.0, float(plan.viscluster_tiles_covered) / float(total_tiles)))
    else:
        b_ratio = 0.0
        v_ratio = 0.0

    b_pct = int(round(b_ratio * 100.0))
    v_pct = int(round(v_ratio * 100.0))
    clr_note = (
        f", >={int(round(plan.min_blocker_clearance_hu))} HU clearance"
        if plan.min_blocker_clearance_hu is not None
        else ""
    )
    if b_count > 0 and v_count > 0:
        status = (
            f"VIS active: {b_count} buried blocker{'s' if b_count != 1 else ''} "
            f"({b_pct}% terrain{clr_note}), {v_count} viscluster{'s' if v_count != 1 else ''} ({v_pct}% open sky)"
        )
    elif b_count > 0:
        status = (
            f"VIS blockers active: {b_count} buried nodraw core{'s' if b_count != 1 else ''} "
            f"({b_pct}% terrain{clr_note})"
        )
    elif v_count > 0:
        status = (
            f"VIS active: 0 blockers (low terrain relief), "
            f"{v_count} viscluster{'s' if v_count != 1 else ''} ({v_pct}% open sky)"
        )
    else:
        status = "VIS active: 0 blockers (terrain relief below threshold)"

    return VisOptimizationSummary(
        enabled=True,
        blocker_count=b_count,
        viscluster_count=v_count,
        total_tiles=total_tiles,
        blocker_tiles_covered=int(plan.blocker_tiles_covered),
        viscluster_tiles_covered=int(plan.viscluster_tiles_covered),
        blocker_tile_ratio=b_ratio,
        viscluster_tile_ratio=v_ratio,
        blocker_area_hu2=b_area,
        viscluster_area_hu2=v_area,
        total_map_area_hu2=total_area,
        min_blocker_clearance_hu=plan.min_blocker_clearance_hu,
        status_text=status,
    )


@dataclass(frozen=True)
class VisOptimizationResult:
    """Materialized VMF world blocker solids and ``func_viscluster`` brush entities."""

    blocker_solids: tuple[Solid, ...]
    viscluster_entities: tuple[VMFEntity, ...]
    plan: VisOptimizationPlan

    @property
    def blocker_count(self) -> int:
        return len(self.blocker_solids)

    @property
    def viscluster_count(self) -> int:
        return len(self.viscluster_entities)


def extract_displacement_tile_grid(solids: Sequence[Solid]) -> DisplacementTileGrid | None:
    """Extract exact displacement tile coordinates and vertex min/max world Z from playable terrain solids.

    3D-skybox displacements carry non-zero collision-disable flags (``DISP_FLAGS_NO_COLLISION = 14``)
    and are ignored so callers may safely pass either ``terrain_solids`` or the full ``world.solids``.
    """

    tile_arrays: dict[tuple[float, float], np.ndarray] = {}
    base_zs: list[float] = []
    xs_set: set[float] = set()
    ys_set: set[float] = set()
    for solid in solids:
        for side in solid.sides:
            disp = side.displacement
            if disp is None or int(disp.flags) != 0:
                continue
            xs_set.update(float(pt.x) for pt in side.plane)
            ys_set.update(float(pt.y) for pt in side.plane)
            key = (float(disp.start_position.x), float(disp.start_position.y))
            base_z = float(disp.start_position.z)
            base_zs.append(base_z)
            world_z = np.asarray(disp.distances, dtype=np.float64) + base_z
            tile_arrays[key] = world_z

    if not tile_arrays:
        return None
    xs = tuple(sorted(xs_set))
    ys = tuple(sorted(ys_set))
    if len(xs) < 2 or len(ys) < 2:
        return None

    rows = len(ys) - 1
    cols = len(xs) - 1
    tile_min = np.empty((rows, cols), dtype=np.float64)
    tile_max = np.empty((rows, cols), dtype=np.float64)
    can_subdivide = True
    for row, south in enumerate(ys[:-1]):
        for col, west in enumerate(xs[:-1]):
            key = (west, south)
            if key not in tile_arrays:
                return None
            arr = tile_arrays[key]
            tile_min[row, col] = float(arr.min())
            tile_max[row, col] = float(arr.max())
            if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 3 or (arr.shape[0] - 1) % 2 != 0:
                can_subdivide = False

    sub_xs: tuple[float, ...] = ()
    sub_ys: tuple[float, ...] = ()
    sub_min: np.ndarray | None = None
    sub_max: np.ndarray | None = None
    if can_subdivide:
        sxs: list[float] = []
        for idx in range(cols):
            sxs.append(xs[idx])
            sxs.append(0.5 * (xs[idx] + xs[idx + 1]))
        sxs.append(xs[-1])
        sys_: list[float] = []
        for idx in range(rows):
            sys_.append(ys[idx])
            sys_.append(0.5 * (ys[idx] + ys[idx + 1]))
        sys_.append(ys[-1])
        sub_xs = tuple(sxs)
        sub_ys = tuple(sys_)
        sub_min = np.empty((rows * 2, cols * 2), dtype=np.float64)
        sub_max = np.empty((rows * 2, cols * 2), dtype=np.float64)
        for row, south in enumerate(ys[:-1]):
            for col, west in enumerate(xs[:-1]):
                arr = tile_arrays[(west, south)]
                mid = (arr.shape[0] - 1) // 2
                q00 = arr[: mid + 1, : mid + 1]
                q01 = arr[: mid + 1, mid:]
                q10 = arr[mid:, : mid + 1]
                q11 = arr[mid:, mid:]
                sub_min[2 * row, 2 * col] = float(q00.min())
                sub_min[2 * row, 2 * col + 1] = float(q01.min())
                sub_min[2 * row + 1, 2 * col] = float(q10.min())
                sub_min[2 * row + 1, 2 * col + 1] = float(q11.min())
                sub_max[2 * row, 2 * col] = float(q00.max())
                sub_max[2 * row, 2 * col + 1] = float(q01.max())
                sub_max[2 * row + 1, 2 * col] = float(q10.max())
                sub_max[2 * row + 1, 2 * col + 1] = float(q11.max())

    base_z_hu = float(base_zs[0]) if base_zs else 0.0
    return DisplacementTileGrid(
        xs=xs,
        ys=ys,
        tile_min_z=tile_min,
        tile_max_z=tile_max,
        base_z_hu=base_z_hu,
        sub_xs=sub_xs,
        sub_ys=sub_ys,
        sub_tile_min_z=sub_min,
        sub_tile_max_z=sub_max,
    )


def _interior_ridges(tiles: np.ndarray) -> np.ndarray:
    """Keep only high-terrain islands disconnected from the map perimeter."""

    interior = tiles.copy()
    rows, cols = tiles.shape
    border = deque(
        (int(y), int(x))
        for y, x in zip(*np.nonzero(tiles))
        if y in {0, rows - 1} or x in {0, cols - 1}
    )
    while border:
        y, x = border.popleft()
        if not interior[y, x]:
            continue
        interior[y, x] = False
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < rows and 0 <= nx < cols and interior[ny, nx]:
                border.append((ny, nx))
    return interior


def _dilate_mask(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Expand a boolean tile mask by ``radius`` tiles in Chebyshev (8-neighbor) metric."""

    if radius <= 0 or not mask.any():
        return mask.copy()
    rows, cols = mask.shape
    out = np.zeros_like(mask, dtype=bool)
    for dy in range(-radius, radius + 1):
        y0_src = max(0, -dy)
        y1_src = min(rows, rows - dy)
        y0_dst = max(0, dy)
        y1_dst = min(rows, rows + dy)
        for dx in range(-radius, radius + 1):
            x0_src = max(0, -dx)
            x1_src = min(cols, cols - dx)
            x0_dst = max(0, dx)
            x1_dst = min(cols, cols + dx)
            out[y0_dst:y1_dst, x0_dst:x1_dst] |= mask[y0_src:y1_src, x0_src:x1_src]
    return out


def _largest_rectangle(
    tiles: np.ndarray,
    *,
    max_rows: int | None = None,
    max_cols: int | None = None,
) -> tuple[int, TileRectangle]:
    """Find the maximal-area all-True subrectangle, optionally bounded in rows/cols."""

    best_area = 0
    best: TileRectangle = (0, 0, 0, 0)
    total_rows, total_cols = tiles.shape
    row_limit = total_rows if max_rows is None else max(1, min(total_rows, int(max_rows)))
    col_limit = total_cols if max_cols is None else max(1, min(total_cols, int(max_cols)))

    for south in range(total_rows):
        strip = tiles[south].copy()
        north_end = min(total_rows, south + row_limit)
        for north in range(south, north_end):
            strip &= tiles[north]
            if not strip.any():
                break
            height_tiles = north - south + 1
            edges = np.flatnonzero(np.diff(np.r_[False, strip, False]))
            for west_raw, east_raw in zip(edges[::2], edges[1::2]):
                west = int(west_raw)
                east = int(east_raw)
                width_tiles = min(east - west, col_limit)
                area = height_tiles * width_tiles
                if area > best_area:
                    best_area = int(area)
                    best = (south, north + 1, west, west + width_tiles)
    return best_area, best


def _decompose_rectangles(
    tiles: np.ndarray,
    *,
    min_tiles: int,
    max_count: int,
    max_rows: int | None = None,
    max_cols: int | None = None,
) -> list[TileRectangle]:
    """Greedily partition a boolean tile mask into non-overlapping rectangles."""

    remaining = tiles.copy()
    rectangles: list[TileRectangle] = []
    while len(rectangles) < max_count:
        area, rect = _largest_rectangle(remaining, max_rows=max_rows, max_cols=max_cols)
        if area < min_tiles:
            break
        south, north, west, east = rect
        remaining[south:north, west:east] = False
        rectangles.append(rect)
    return rectangles


def _snap_down(value: float, grid: float = VIS_GRID_SNAP_HU) -> float:
    return math.floor(float(value) / grid) * grid


def _snap_up(value: float, grid: float = VIS_GRID_SNAP_HU) -> float:
    return math.ceil(float(value) / grid) * grid


def _world_hull_z_bounds(heightfield: HeightField, *, z_offset_hu: float = 0.0) -> tuple[float, float]:
    """Match ``source/world_hull.py`` exact interior floor and ceiling Z coordinates."""

    values = heightfield.values
    z_off = float(z_offset_hu)
    floor_z = max(float(values.min()) + z_off - HULL_FLOOR_CLEARANCE_HU, -SOURCE_MAX_COORD_HU + HULL_THICKNESS_HU)
    ceiling_z = min(float(values.max()) + z_off + HULL_CEILING_CLEARANCE_HU, SOURCE_MAX_COORD_HU - HULL_THICKNESS_HU)
    return floor_z, ceiling_z


def _world_hull_xy_inner_bounds(heightfield: HeightField) -> tuple[float, float]:
    """Match ``source/world_hull.py`` exact interior XY half-extents."""

    half_x = heightfield.world_width_hu / 2.0
    half_y = heightfield.world_height_hu / 2.0
    outer_x = min(half_x + HULL_THICKNESS_HU, SOURCE_MAX_COORD_HU)
    outer_y = min(half_y + HULL_THICKNESS_HU, SOURCE_MAX_COORD_HU)
    inner_x = min(half_x, outer_x - HULL_MIN_THICKNESS_HU)
    inner_y = min(half_y, outer_y - HULL_MIN_THICKNESS_HU)
    return inner_x, inner_y


def _submerged_water_cell_boxes(
    heightfield: HeightField,
    water_level_hu: float,
) -> tuple[tuple[float, float, float, float], ...]:
    """Return exact ``(x0, x1, y0, y1)`` XY boxes of ``CONTENTS_WATER`` solids emitted by ``source/water.py``."""

    from .water import WATER_TILE_SIZE_HU

    half_x = heightfield.world_width_hu / 2.0
    half_y = heightfield.world_height_hu / 2.0
    values = np.asarray(heightfield.values, dtype=np.float64)
    rows, cols = values.shape
    nx = max(1, int(math.ceil(heightfield.world_width_hu / WATER_TILE_SIZE_HU)))
    ny = max(1, int(math.ceil(heightfield.world_height_hu / WATER_TILE_SIZE_HU)))
    x_edges = np.linspace(-half_x, half_x, nx + 1)
    y_edges = np.linspace(-half_y, half_y, ny + 1)
    wl = float(water_level_hu)
    boxes: list[tuple[float, float, float, float]] = []
    for iy in range(ny):
        y0, y1 = float(y_edges[iy]), float(y_edges[iy + 1])
        r0 = max(0, int(math.floor((y0 + half_y) / heightfield.world_height_hu * (rows - 1))))
        r1 = min(rows - 1, int(math.ceil((y1 + half_y) / heightfield.world_height_hu * (rows - 1))))
        for ix in range(nx):
            x0, x1 = float(x_edges[ix]), float(x_edges[ix + 1])
            c0 = max(0, int(math.floor((x0 + half_x) / heightfield.world_width_hu * (cols - 1))))
            c1 = min(cols - 1, int(math.ceil((x1 + half_x) / heightfield.world_width_hu * (cols - 1))))
            if float(values[r0 : r1 + 1, c0 : c1 + 1].min()) < wl + 16.0:
                boxes.append((x0, x1, y0, y1))
    return tuple(boxes)


def plan_vis_optimization(
    terrain_solids: Sequence[Solid],
    heightfield: HeightField,
    *,
    settings: VisOptimizationSettings = DEFAULT_VIS_OPTIMIZATION_SETTINGS,
    water_level_hu: float | None = None,
    structure_max_z_hu: float | None = None,
    structure_bounds: Sequence[tuple[float, float, float, float, float]] = (),
    z_offset_hu: float | None = None,
    blocker_floor_z_hu: float | None = None,
) -> VisOptimizationPlan:
    """Compute a deterministic VIS optimization plan from emitted displacement solids."""

    total_map_area = float(heightfield.world_width_hu) * float(heightfield.world_height_hu)
    if not settings.enabled:
        return VisOptimizationPlan((), (), 0, 0, None, total_tiles=0, total_map_area_hu2=total_map_area)

    grid = extract_displacement_tile_grid(terrain_solids)
    if grid is None:
        return VisOptimizationPlan(
            (), (), 0, 0, None,
            warnings=("vis_optimization_skipped: no contiguous displacement tile grid found",),
            total_tiles=0,
            total_map_area_hu2=total_map_area,
        )

    effective_z_offset = float(grid.base_z_hu) if z_offset_hu is None else float(z_offset_hu)
    floor_z, ceiling_z = _world_hull_z_bounds(heightfield, z_offset_hu=effective_z_offset)
    effective_blocker_floor = (
        max(float(blocker_floor_z_hu), -SOURCE_MAX_COORD_HU + HULL_THICKNESS_HU)
        if blocker_floor_z_hu is not None
        else floor_z
    )
    inner_x, inner_y = _world_hull_xy_inner_bounds(heightfield)
    warnings: list[str] = []

    tile_min = grid.tile_min_z
    tile_max = grid.tile_max_z
    total_tiles = int(grid.rows * grid.cols)
    world_water_z = None if water_level_hu is None else float(water_level_hu) + effective_z_offset

    use_sub = (
        int(settings.blocker_subdivisions) == 2
        and grid.sub_tile_min_z is not None
        and len(grid.sub_xs) == grid.cols * 2 + 1
        and len(grid.sub_ys) == grid.rows * 2 + 1
    )
    sub = 2 if use_sub else 1
    b_min = grid.sub_tile_min_z if use_sub else tile_min
    assert b_min is not None
    b_xs = grid.sub_xs if use_sub else grid.xs
    b_ys = grid.sub_ys if use_sub else grid.ys

    valley_baseline = float(np.percentile(b_min, 25))
    if world_water_z is not None:
        valley_baseline = max(valley_baseline, world_water_z + 64.0)
    peak_min_z = float(np.max(b_min))
    relief = peak_min_z - valley_baseline

    water_boxes = (
        _submerged_water_cell_boxes(heightfield, float(water_level_hu))
        if water_level_hu is not None
        else ()
    )

    blockers: list[VisBoxSpec] = []
    sub_blocker_mask = np.zeros(b_min.shape, dtype=bool)
    blocker_tile_mask = np.zeros((grid.rows, grid.cols), dtype=bool)
    min_clearance: float | None = None

    if settings.blocker_enabled and relief >= settings.blocker_min_relief_hu:
        tiers = sorted(set(settings.blocker_height_tiers), reverse=True)
        # Decompose large multi-cell blocks across all height tiers first so brush budget goes to
        # major canyon walls/hills before filling narrower 1-cell ridges and small hills.
        if use_sub:
            min_sub_req = max(1, int(settings.blocker_min_tiles))
            size_stages = tuple(s for s in (4, 2, 1) if s >= min_sub_req) or (min_sub_req,)
        else:
            min_tile_req = max(1, int(settings.blocker_min_tiles))
            size_stages = tuple(s for s in (2, 1) if s >= min_tile_req) or (min_tile_req,)

        min_useful_top_z = _snap_down(valley_baseline) + VIS_GRID_SNAP_HU
        for stage_min_cells in size_stages:
            for tier_frac in tiers:
                remaining_budget = settings.blocker_max_solids - len(blockers)
                if remaining_budget <= 0:
                    break
                tier_z = _snap_down(valley_baseline + tier_frac * relief)
                if tier_z < min_useful_top_z or tier_z - effective_blocker_floor < VIS_GRID_SNAP_HU:
                    continue
                eligible = (b_min >= tier_z + settings.blocker_clearance_hu) & (~sub_blocker_mask)
                if world_water_z is not None:
                    eligible &= b_min >= world_water_z + 64.0
                if settings.blocker_interior_only:
                    if b_min.shape[0] <= 2 * sub or b_min.shape[1] <= 2 * sub:
                        eligible[:, :] = False
                    else:
                        eligible[:sub, :] = False
                        eligible[-sub:, :] = False
                        eligible[:, :sub] = False
                        eligible[:, -sub:] = False
                        eligible = _interior_ridges(eligible)
                rects = _decompose_rectangles(
                    eligible,
                    min_tiles=stage_min_cells,
                    max_count=remaining_budget,
                )
                for rect in rects:
                    south, north, west, east = rect
                    rect_cell_min = float(b_min[south:north, west:east].min())
                    # Raise each rectangle's cap as high as safely permitted on the 64-HU VIS grid.
                    safe_top_z = _snap_down(rect_cell_min - settings.blocker_clearance_hu)
                    if safe_top_z <= valley_baseline:
                        continue
                    x0 = max(-inner_x, float(b_xs[west]))
                    x1 = min(inner_x, float(b_xs[east]))
                    y0 = max(-inner_y, float(b_ys[south]))
                    y1 = min(inner_y, float(b_ys[north]))
                    if x1 - x0 < VIS_GRID_SNAP_HU or y1 - y0 < VIS_GRID_SNAP_HU:
                        continue
                    # Never let a CONTENTS_SOLID buried blocker intersect a CONTENTS_WATER world brush.
                    blocker_min_z = effective_blocker_floor
                    if world_water_z is not None and water_boxes:
                        if any(x0 < wx1 and x1 > wx0 and y0 < wy1 and y1 > wy0 for wx0, wx1, wy0, wy1 in water_boxes):
                            blocker_min_z = max(blocker_min_z, _snap_up(world_water_z + 16.0))
                    if safe_top_z - blocker_min_z < VIS_GRID_SNAP_HU:
                        continue
                    clearance = rect_cell_min - safe_top_z
                    if clearance < settings.blocker_clearance_hu - 1e-6:
                        continue
                    tile_rect = (
                        south // sub,
                        (north + sub - 1) // sub,
                        west // sub,
                        (east + sub - 1) // sub,
                    )
                    blockers.append(
                        VisBoxSpec(
                            rectangle=tile_rect,
                            min_x_hu=x0,
                            max_x_hu=x1,
                            min_y_hu=y0,
                            max_y_hu=y1,
                            min_z_hu=blocker_min_z,
                            max_z_hu=safe_top_z,
                            clearance_hu=clearance,
                        )
                    )
                    sub_blocker_mask[south:north, west:east] = True
                    blocker_tile_mask[tile_rect[0] : tile_rect[1], tile_rect[2] : tile_rect[3]] = True
                    min_clearance = clearance if min_clearance is None else min(min_clearance, clearance)

    visclusters: list[VisBoxSpec] = []
    viscluster_tiles = 0
    map_extent = max(float(heightfield.world_width_hu), float(heightfield.world_height_hu))
    if settings.viscluster_enabled and map_extent >= settings.viscluster_min_map_extent_hu:
        # Never let a func_viscluster straddle or touch a buried ridge blocker.
        padded_blockers = _dilate_mask(blocker_tile_mask, radius=1)
        valley_cap_z = valley_baseline + max(384.0, 0.35 * max(relief, 0.0))
        open_valley = (~padded_blockers) & (tile_max <= valley_cap_z)
        tile_w_hu = max(1.0, float(heightfield.world_width_hu) / max(1, grid.cols))
        tile_h_hu = max(1.0, float(heightfield.world_height_hu) / max(1, grid.rows))
        max_cols = max(1, int(math.floor(settings.viscluster_max_span_hu / tile_w_hu)))
        max_rows = max(1, int(math.floor(settings.viscluster_max_span_hu / tile_h_hu)))

        cluster_rects = _decompose_rectangles(
            open_valley,
            min_tiles=settings.viscluster_min_open_tiles,
            max_count=settings.viscluster_max_entities,
            max_rows=max_rows,
            max_cols=max_cols,
        )
        inset = settings.viscluster_perimeter_inset_hu
        top_z = _snap_down(ceiling_z - settings.viscluster_ceiling_clearance_hu)
        for rect in cluster_rects:
            south, north, west, east = rect
            x0 = max(-inner_x + inset, float(grid.xs[west]) + 8.0)
            x1 = min(inner_x - inset, float(grid.xs[east]) - 8.0)
            y0 = max(-inner_y + inset, float(grid.ys[south]) + 8.0)
            y1 = min(inner_y - inset, float(grid.ys[north]) - 8.0)
            if x1 - x0 < VIS_GRID_SNAP_HU or y1 - y0 < VIS_GRID_SNAP_HU:
                continue
            local_high = float(tile_max[south:north, west:east].max())
            if world_water_z is not None:
                local_high = max(local_high, world_water_z)
            if structure_bounds:
                pad = 128.0
                for smin_x, smax_x, smin_y, smax_y, smax_z in structure_bounds:
                    if x0 <= smax_x + pad and x1 >= smin_x - pad and y0 <= smax_y + pad and y1 >= smin_y - pad:
                        local_high = max(local_high, float(smax_z))
            elif structure_max_z_hu is not None:
                local_high = max(local_high, float(structure_max_z_hu))
            bottom_z = _snap_up(local_high + settings.viscluster_floor_clearance_hu)
            if top_z - bottom_z < settings.viscluster_min_height_hu:
                continue
            visclusters.append(
                VisBoxSpec(
                    rectangle=rect,
                    min_x_hu=x0,
                    max_x_hu=x1,
                    min_y_hu=y0,
                    max_y_hu=y1,
                    min_z_hu=bottom_z,
                    max_z_hu=top_z,
                    clearance_hu=bottom_z - local_high,
                )
            )
            viscluster_tiles += (north - south) * (east - west)

    blocker_tiles = int(np.count_nonzero(blocker_tile_mask))
    blocker_area = sum(
        max(0.0, spec.max_x_hu - spec.min_x_hu) * max(0.0, spec.max_y_hu - spec.min_y_hu)
        for spec in blockers
    )
    viscluster_area = sum(
        max(0.0, spec.max_x_hu - spec.min_x_hu) * max(0.0, spec.max_y_hu - spec.min_y_hu)
        for spec in visclusters
    )
    return VisOptimizationPlan(
        blockers=tuple(blockers),
        visclusters=tuple(visclusters),
        blocker_tiles_covered=blocker_tiles,
        viscluster_tiles_covered=viscluster_tiles,
        min_blocker_clearance_hu=min_clearance,
        warnings=tuple(warnings),
        total_tiles=total_tiles,
        blocker_area_hu2=blocker_area,
        viscluster_area_hu2=viscluster_area,
        total_map_area_hu2=total_map_area,
    )


def _allocate_box_solid(
    ids: DeterministicIdAllocator,
    spec: VisBoxSpec,
    *,
    material: str,
    visgroup_id: int | None = None,
) -> Solid:
    first_id = ids.allocate()
    for _ in range(6):
        ids.allocate()
    solid = box_solid(
        next_id=first_id,
        min_x_hu=spec.min_x_hu,
        max_x_hu=spec.max_x_hu,
        min_y_hu=spec.min_y_hu,
        max_y_hu=spec.max_y_hu,
        min_z_hu=spec.min_z_hu,
        max_z_hu=spec.max_z_hu,
        material=material,
    )
    return replace(solid, visgroup_id=visgroup_id) if visgroup_id is not None else solid


def materialize_vis_optimization(
    plan: VisOptimizationPlan,
    *,
    ids: DeterministicIdAllocator,
    visgroup_id: int | None = None,
    viscluster_entity_ids: Sequence[int] | None = None,
) -> VisOptimizationResult:
    """Convert a ``VisOptimizationPlan`` into VMF blocker solids and ``func_viscluster`` entities."""

    if viscluster_entity_ids is not None and len(viscluster_entity_ids) != len(plan.visclusters):
        raise ValueError("viscluster_entity_ids length must match plan.visclusters")

    blocker_solids = tuple(
        _allocate_box_solid(ids, spec, material=VIS_BLOCKER_MATERIAL, visgroup_id=visgroup_id)
        for spec in plan.blockers
    )
    viscluster_entities: list[VMFEntity] = []
    for idx, spec in enumerate(plan.visclusters):
        ent_id = int(viscluster_entity_ids[idx]) if viscluster_entity_ids is not None else ids.allocate()
        brush = _allocate_box_solid(ids, spec, material=VIS_CLUSTER_MATERIAL, visgroup_id=None)
        viscluster_entities.append(
            VMFEntity(
                entity_id=ent_id,
                classname="func_viscluster",
                properties=(),
                visgroup_id=visgroup_id,
                solids=(brush,),
            )
        )
    return VisOptimizationResult(
        blocker_solids=blocker_solids,
        viscluster_entities=tuple(viscluster_entities),
        plan=plan,
    )


def build_vis_optimization(
    terrain_solids: Sequence[Solid],
    heightfield: HeightField,
    *,
    ids: DeterministicIdAllocator,
    settings: VisOptimizationSettings = DEFAULT_VIS_OPTIMIZATION_SETTINGS,
    visgroup_id: int | None = None,
    water_level_hu: float | None = None,
    structure_max_z_hu: float | None = None,
    z_offset_hu: float | None = None,
    blocker_floor_z_hu: float | None = None,
) -> VisOptimizationResult:
    """Plan and materialize buried ``toolsnodraw`` blockers and ``func_viscluster`` entities."""

    plan = plan_vis_optimization(
        terrain_solids,
        heightfield,
        settings=settings,
        water_level_hu=water_level_hu,
        structure_max_z_hu=structure_max_z_hu,
        z_offset_hu=z_offset_hu,
        blocker_floor_z_hu=blocker_floor_z_hu,
    )
    return materialize_vis_optimization(plan, ids=ids, visgroup_id=visgroup_id)


__all__ = [
    "DEFAULT_VIS_OPTIMIZATION_SETTINGS",
    "DisplacementTileGrid",
    "TileRectangle",
    "VIS_BLOCKER_MATERIAL",
    "VIS_CLUSTER_MATERIAL",
    "VIS_GRID_SNAP_HU",
    "VisBoxSpec",
    "VisOptimizationPlan",
    "VisOptimizationResult",
    "VisOptimizationSettings",
    "VisOptimizationSummary",
    "build_vis_optimization",
    "extract_displacement_tile_grid",
    "materialize_vis_optimization",
    "plan_vis_optimization",
    "summarize_vis_optimization",
]
