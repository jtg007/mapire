"""Automatic Source VIS optimization: axis-aligned ``toolsnodraw`` mountain cores,
horizontal ``toolshint`` separation plane, and upper-air ``func_viscluster`` volumes.

1. **Buried VIS blockers (``tools/toolsnodraw`` world brushes):**
   Reads the exact emitted displacement vertices from playable terrain solids, extracts
   axis-aligned 4x4 sub-tiles (grid-snapped in XY and quantized on a 16/32 HU Z ladder
   strictly below each sub-cell's local vertex minimum), merges adjacent sub-cells of the
   same quantized top elevation into 2D rectangles, and seals each core continuously down
   to the world hull floor (eliminating the 4096-HU water-cell under-gap on coastal/river
   mountains).

2. **Single horizontal ``tools/toolshint`` separation plane:**
   Inserts exactly one clean axis-aligned horizontal ``tools/toolshint`` plane (remaining
   5 faces ``tools/toolsskip``, snapped to the 128-HU grid) so ground/valley visleaves stay
   capped cleanly below mountain blocker crests instead of stretching up into the high
   skybox ceiling and seeing over ridges into neighboring valleys.

3. **Upper-air ``func_viscluster`` volumes (``tools/toolstrigger`` brush entities):**
   Placed exclusively in the open airspace strictly *above* both the horizontal hint plane
   and the highest terrain/water crest (and safely below the skybox ceiling, aligned to
   1024-HU BSP grid blocks) so open-sky leaves collapse cheaply in ``vvis`` without ever
   descending into valleys or short-circuiting visibility across mountain ridges.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import math
from typing import Sequence

import numpy as np

from core.scene.vmf_math import snap_down as _math_snap_down, snap_up as _math_snap_up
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
VIS_HINT_MATERIAL = "tools/toolshint"
VIS_SKIP_MATERIAL = "tools/toolsskip"
VIS_GRID_SNAP_HU = 64.0
VIS_BLOCKER_XY_SNAP_HU = 16.0
VIS_BLOCKER_Z_SNAP_HU = 32.0
VIS_HINT_GRID_SNAP_HU = 128.0
VIS_HINT_CLEARANCE_HU = 128.0
VIS_HINT_BRUSH_THICKNESS_HU = 64.0
VIS_WORLD_BSP_GRID_HU = 1024.0


@dataclass(frozen=True)
class VisOptimizationSettings:
    """Deterministic configuration for buried VIS blockers, hint plane, and sky visclusters."""

    enabled: bool = True
    blocker_enabled: bool = True
    blocker_min_relief_hu: float = 192.0
    blocker_clearance_hu: float = 24.0
    blocker_z_snap_hu: float = VIS_BLOCKER_Z_SNAP_HU
    blocker_min_tiles: int = 1
    blocker_max_solids: int = 224
    blocker_height_tiers: tuple[float, ...] = (0.86, 0.62, 0.38, 0.18)
    blocker_interior_only: bool = False
    blocker_subdivisions: int = 4
    hint_plane_enabled: bool = True
    hint_plane_clearance_hu: float = VIS_HINT_CLEARANCE_HU
    hint_plane_grid_snap_hu: float = VIS_HINT_GRID_SNAP_HU
    viscluster_enabled: bool = True
    viscluster_min_open_tiles: int = 4
    viscluster_max_span_hu: float = 8192.0
    viscluster_floor_clearance_hu: float = 128.0
    viscluster_ceiling_clearance_hu: float = 256.0
    viscluster_perimeter_inset_hu: float = 64.0
    viscluster_min_height_hu: float = 256.0
    viscluster_max_entities: int = 24
    viscluster_min_map_extent_hu: float = 6144.0

    def __post_init__(self) -> None:
        for flag in ("enabled", "blocker_enabled", "hint_plane_enabled", "viscluster_enabled", "blocker_interior_only"):
            if not isinstance(getattr(self, flag), bool):
                raise ValueError(f"{flag} must be a bool")
        if isinstance(self.blocker_subdivisions, bool) or self.blocker_subdivisions not in (1, 2, 4):
            raise ValueError("blocker_subdivisions must be 1, 2, or 4")
        for name in (
            "blocker_min_relief_hu", "blocker_clearance_hu", "blocker_z_snap_hu",
            "hint_plane_clearance_hu", "hint_plane_grid_snap_hu", "viscluster_max_span_hu",
            "viscluster_floor_clearance_hu", "viscluster_ceiling_clearance_hu",
            "viscluster_perimeter_inset_hu", "viscluster_min_height_hu", "viscluster_min_map_extent_hu",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0")
        if self.blocker_clearance_hu < 16.0:
            raise ValueError("blocker_clearance_hu must be >= 16 HU to guarantee buried solids")
        if self.blocker_z_snap_hu < 1.0:
            raise ValueError("blocker_z_snap_hu must be >= 1 HU")
        if self.hint_plane_grid_snap_hu < 16.0:
            raise ValueError("hint_plane_grid_snap_hu must be >= 16 HU")
        for name in ("blocker_min_tiles", "blocker_max_solids", "viscluster_min_open_tiles", "viscluster_max_entities"):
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
    Z-offset is automatically reflected across 1x1, 2x2, and 4x4 sub-tile bounds.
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
    sub4_xs: tuple[float, ...] = ()
    sub4_ys: tuple[float, ...] = ()
    sub4_tile_min_z: np.ndarray | None = None  # shape (4*rows, 4*cols)
    sub4_tile_max_z: np.ndarray | None = None  # shape (4*rows, 4*cols)

    @property
    def rows(self) -> int:
        return int(self.tile_min_z.shape[0])

    @property
    def cols(self) -> int:
        return int(self.tile_min_z.shape[1])


@dataclass(frozen=True)
class VisBoxSpec:
    """One planned axis-aligned VIS solid (blocker, hint plane, or viscluster) prior to ID allocation."""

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
    """UI-ready status and coverage statistics for VIS blockers, hint plane, and sky visclusters."""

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
    hint_count: int = 0
    hint_plane_z_hu: float | None = None


@dataclass(frozen=True)
class VisOptimizationPlan:
    """ID-free deterministic plan of buried blockers, horizontal hint plane, and sky visclusters."""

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
    hint_brushes: tuple[VisBoxSpec, ...] = ()
    hint_plane_z_hu: float | None = None

    def summary(self, *, enabled: bool = True) -> VisOptimizationSummary:
        """Build a UI-ready :class:`VisOptimizationSummary` from this plan."""

        return summarize_vis_optimization(self, enabled=enabled)


def summarize_vis_optimization(plan: VisOptimizationPlan | None, *, enabled: bool = True) -> VisOptimizationSummary:
    """Return UI-ready status/statistics metadata for one VIS optimization plan (or disabled state)."""

    if not enabled or plan is None:
        return VisOptimizationSummary(
            False, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, None, "VIS optimization disabled", 0, None,
        )

    b_count, v_count, h_count = len(plan.blockers), len(plan.visclusters), len(plan.hint_brushes)
    b_area = float(plan.blocker_area_hu2) or sum(
        max(0.0, float(s.max_x_hu) - float(s.min_x_hu)) * max(0.0, float(s.max_y_hu) - float(s.min_y_hu))
        for s in plan.blockers
    )
    v_area = float(plan.viscluster_area_hu2) or sum(
        max(0.0, float(s.max_x_hu) - float(s.min_x_hu)) * max(0.0, float(s.max_y_hu) - float(s.min_y_hu))
        for s in plan.visclusters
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
        b_ratio = v_ratio = 0.0

    b_pct, v_pct = int(round(b_ratio * 100.0)), int(round(v_ratio * 100.0))
    clr_note = f", >={int(round(plan.min_blocker_clearance_hu))} HU clearance" if plan.min_blocker_clearance_hu is not None else ""
    hint_note = f", hint@Z={int(round(plan.hint_plane_z_hu))}" if h_count > 0 and plan.hint_plane_z_hu is not None else ""
    if b_count > 0 and v_count > 0:
        status = (
            f"VIS active: {b_count} buried blocker{'s' if b_count != 1 else ''} "
            f"({b_pct}% terrain{clr_note}){hint_note}, {v_count} sky viscluster{'s' if v_count != 1 else ''} ({v_pct}%)"
        )
    elif b_count > 0:
        status = f"VIS blockers active: {b_count} buried nodraw core{'s' if b_count != 1 else ''} ({b_pct}% terrain{clr_note}){hint_note}"
    elif v_count > 0:
        status = f"VIS active: 0 blockers (low terrain relief){hint_note}, {v_count} sky viscluster{'s' if v_count != 1 else ''} ({v_pct}%)"
    else:
        status = "VIS active: 0 blockers (terrain relief below threshold)"

    return VisOptimizationSummary(
        enabled=True, blocker_count=b_count, viscluster_count=v_count, total_tiles=total_tiles,
        blocker_tiles_covered=int(plan.blocker_tiles_covered), viscluster_tiles_covered=int(plan.viscluster_tiles_covered),
        blocker_tile_ratio=b_ratio, viscluster_tile_ratio=v_ratio, blocker_area_hu2=b_area,
        viscluster_area_hu2=v_area, total_map_area_hu2=total_area,
        min_blocker_clearance_hu=plan.min_blocker_clearance_hu, status_text=status,
        hint_count=h_count, hint_plane_z_hu=plan.hint_plane_z_hu,
    )


@dataclass(frozen=True)
class VisOptimizationResult:
    """Materialized VMF world blocker solids, horizontal hint solid, and ``func_viscluster`` entities."""

    blocker_solids: tuple[Solid, ...]
    viscluster_entities: tuple[VMFEntity, ...]
    plan: VisOptimizationPlan
    hint_solids: tuple[Solid, ...] = ()

    @property
    def blocker_count(self) -> int:
        return len(self.blocker_solids)

    @property
    def viscluster_count(self) -> int:
        return len(self.viscluster_entities)

    @property
    def hint_count(self) -> int:
        return len(self.hint_solids)


def _extract_subgrid(
    xs: tuple[float, ...],
    ys: tuple[float, ...],
    tile_arrays: dict[tuple[float, float], np.ndarray],
    factor: int,
) -> tuple[tuple[float, ...], tuple[float, ...], np.ndarray, np.ndarray] | None:
    """Build exact ``factor x factor`` sub-tile bounds aligned to displacement vertices."""

    rows, cols = len(ys) - 1, len(xs) - 1
    for arr in tile_arrays.values():
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < factor + 1 or (arr.shape[0] - 1) % factor != 0:
            return None

    sxs = [xs[i] + (xs[i + 1] - xs[i]) * (k / factor) for i in range(cols) for k in range(factor)] + [xs[-1]]
    sys_ = [ys[i] + (ys[i + 1] - ys[i]) * (k / factor) for i in range(rows) for k in range(factor)] + [ys[-1]]
    sub_min = np.empty((rows * factor, cols * factor), dtype=np.float64)
    sub_max = np.empty((rows * factor, cols * factor), dtype=np.float64)
    for row, south in enumerate(ys[:-1]):
        for col, west in enumerate(xs[:-1]):
            arr = tile_arrays[(west, south)]
            step = (arr.shape[0] - 1) // factor
            for sr in range(factor):
                r0 = sr * step
                for sc in range(factor):
                    c0 = sc * step
                    patch = arr[r0 : r0 + step + 1, c0 : c0 + step + 1]
                    sub_min[row * factor + sr, col * factor + sc] = float(patch.min())
                    sub_max[row * factor + sr, col * factor + sc] = float(patch.max())
    return tuple(sxs), tuple(sys_), sub_min, sub_max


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
            base_z = float(disp.start_position.z)
            base_zs.append(base_z)
            tile_arrays[(float(disp.start_position.x), float(disp.start_position.y))] = (
                np.asarray(disp.distances, dtype=np.float64) + base_z
            )

    if not tile_arrays:
        return None
    xs, ys = tuple(sorted(xs_set)), tuple(sorted(ys_set))
    if len(xs) < 2 or len(ys) < 2:
        return None

    rows, cols = len(ys) - 1, len(xs) - 1
    tile_min = np.empty((rows, cols), dtype=np.float64)
    tile_max = np.empty((rows, cols), dtype=np.float64)
    for row, south in enumerate(ys[:-1]):
        for col, west in enumerate(xs[:-1]):
            arr = tile_arrays.get((west, south))
            if arr is None:
                return None
            tile_min[row, col] = float(arr.min())
            tile_max[row, col] = float(arr.max())

    sub2 = _extract_subgrid(xs, ys, tile_arrays, 2)
    sub4 = _extract_subgrid(xs, ys, tile_arrays, 4)
    return DisplacementTileGrid(
        xs=xs, ys=ys, tile_min_z=tile_min, tile_max_z=tile_max,
        base_z_hu=float(base_zs[0]) if base_zs else 0.0,
        sub_xs=sub2[0] if sub2 is not None else (),
        sub_ys=sub2[1] if sub2 is not None else (),
        sub_tile_min_z=sub2[2] if sub2 is not None else None,
        sub_tile_max_z=sub2[3] if sub2 is not None else None,
        sub4_xs=sub4[0] if sub4 is not None else (),
        sub4_ys=sub4[1] if sub4 is not None else (),
        sub4_tile_min_z=sub4[2] if sub4 is not None else None,
        sub4_tile_max_z=sub4[3] if sub4 is not None else None,
    )


def _interior_ridges(tiles: np.ndarray) -> np.ndarray:
    """Keep only high-terrain islands disconnected from the map perimeter."""

    interior = tiles.copy()
    rows, cols = tiles.shape
    border = deque((int(y), int(x)) for y, x in zip(*np.nonzero(tiles)) if y in {0, rows - 1} or x in {0, cols - 1})
    while border:
        y, x = border.popleft()
        if not interior[y, x]:
            continue
        interior[y, x] = False
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < rows and 0 <= nx < cols and interior[ny, nx]:
                border.append((ny, nx))
    return interior


def _largest_rectangle(
    tiles: np.ndarray, *, max_rows: int | None = None, max_cols: int | None = None,
) -> tuple[int, TileRectangle]:
    """Find the maximal-area all-True subrectangle, optionally bounded in rows/cols."""

    best_area = 0
    best: TileRectangle = (0, 0, 0, 0)
    total_rows, total_cols = tiles.shape
    row_limit = total_rows if max_rows is None else max(1, min(total_rows, int(max_rows)))
    col_limit = total_cols if max_cols is None else max(1, min(total_cols, int(max_cols)))
    for south in range(total_rows):
        strip = tiles[south].copy()
        for north in range(south, min(total_rows, south + row_limit)):
            strip &= tiles[north]
            if not strip.any():
                break
            height_tiles = north - south + 1
            edges = np.flatnonzero(np.diff(np.r_[False, strip, False]))
            for west_raw, east_raw in zip(edges[::2], edges[1::2]):
                west, east = int(west_raw), int(east_raw)
                width_tiles = min(east - west, col_limit)
                area = height_tiles * width_tiles
                if area > best_area:
                    best_area = int(area)
                    best = (south, north + 1, west, west + width_tiles)
    return best_area, best


def _decompose_rectangles(
    tiles: np.ndarray, *, min_tiles: int, max_count: int, max_rows: int | None = None, max_cols: int | None = None,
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
    return _math_snap_down(value, grid)


def _snap_up(value: float, grid: float = VIS_GRID_SNAP_HU) -> float:
    return _math_snap_up(value, grid)


def _world_hull_z_bounds(heightfield: HeightField, *, z_offset_hu: float = 0.0) -> tuple[float, float]:
    """Match ``source/world_hull.py`` exact interior floor and ceiling Z coordinates."""

    values, z_off = heightfield.values, float(z_offset_hu)
    floor_z = max(float(values.min()) + z_off - HULL_FLOOR_CLEARANCE_HU, -SOURCE_MAX_COORD_HU + HULL_THICKNESS_HU)
    ceiling_z = min(float(values.max()) + z_off + HULL_CEILING_CLEARANCE_HU, SOURCE_MAX_COORD_HU - HULL_THICKNESS_HU)
    return floor_z, ceiling_z


def _world_hull_xy_inner_bounds(heightfield: HeightField) -> tuple[float, float]:
    """Match ``source/world_hull.py`` exact interior XY half-extents."""

    half_x, half_y = heightfield.world_width_hu / 2.0, heightfield.world_height_hu / 2.0
    outer_x = min(half_x + HULL_THICKNESS_HU, SOURCE_MAX_COORD_HU)
    outer_y = min(half_y + HULL_THICKNESS_HU, SOURCE_MAX_COORD_HU)
    return min(half_x, outer_x - HULL_MIN_THICKNESS_HU), min(half_y, outer_y - HULL_MIN_THICKNESS_HU)


def _select_blocker_subgrid(
    grid: DisplacementTileGrid, requested_subdivisions: int,
) -> tuple[int, tuple[float, ...], tuple[float, ...], np.ndarray]:
    """Pick the finest available displacement sub-grid up to ``requested_subdivisions``."""

    if requested_subdivisions >= 4 and grid.sub4_tile_min_z is not None and len(grid.sub4_xs) == grid.cols * 4 + 1 and len(grid.sub4_ys) == grid.rows * 4 + 1:
        return 4, grid.sub4_xs, grid.sub4_ys, grid.sub4_tile_min_z
    if requested_subdivisions >= 2 and grid.sub_tile_min_z is not None and len(grid.sub_xs) == grid.cols * 2 + 1 and len(grid.sub_ys) == grid.rows * 2 + 1:
        return 2, grid.sub_xs, grid.sub_ys, grid.sub_tile_min_z
    return 1, grid.xs, grid.ys, grid.tile_min_z


def _snap_subgrid_xy(
    raw_xs: tuple[float, ...],
    raw_ys: tuple[float, ...],
    raw_min: np.ndarray,
    *,
    inner_x: float,
    inner_y: float,
    grid_hu: float = VIS_BLOCKER_XY_SNAP_HU,
) -> tuple[tuple[float, ...], tuple[float, ...], np.ndarray]:
    """Snap shared sub-tile grid lines to ``grid_hu`` while keeping cell minima conservative."""

    snapped_xs = tuple(max(-inner_x, min(inner_x, round(float(x) / grid_hu) * grid_hu)) for x in raw_xs)
    snapped_ys = tuple(max(-inner_y, min(inner_y, round(float(y) / grid_hu) * grid_hu)) for y in raw_ys)
    if all(abs(a - b) <= 1e-6 for a, b in zip(raw_xs, snapped_xs)) and all(abs(a - b) <= 1e-6 for a, b in zip(raw_ys, snapped_ys)):
        return snapped_xs, snapped_ys, raw_min

    rows, cols = raw_min.shape
    x_safe = raw_min.copy()
    for c in range(cols):
        if c > 0 and snapped_xs[c] < raw_xs[c] - 1e-6:
            x_safe[:, c] = np.minimum(x_safe[:, c], raw_min[:, c - 1])
        if c + 1 < cols and snapped_xs[c + 1] > raw_xs[c + 1] + 1e-6:
            x_safe[:, c] = np.minimum(x_safe[:, c], raw_min[:, c + 1])
    safe_min = x_safe.copy()
    for r in range(rows):
        if r > 0 and snapped_ys[r] < raw_ys[r] - 1e-6:
            safe_min[r, :] = np.minimum(safe_min[r, :], x_safe[r - 1, :])
        if r + 1 < rows and snapped_ys[r + 1] > raw_ys[r + 1] + 1e-6:
            safe_min[r, :] = np.minimum(safe_min[r, :], x_safe[r + 1, :])
    return snapped_xs, snapped_ys, safe_min


def _resolve_blocker_budget(settings: VisOptimizationSettings, heightfield: HeightField) -> int:
    """Scale merged blocker solid budget sensibly with map area (192 on 24k, up to 224 on 28k+)."""

    ratio = (float(heightfield.world_width_hu) * float(heightfield.world_height_hu)) / (24576.0 * 24576.0)
    if ratio <= 1.0:
        scaled = max(64, int(round(64.0 + 128.0 * ratio)))
    else:
        scaled = min(256, int(round(192.0 + 64.0 * min(1.0, (ratio - 1.0) / 0.5))))
    return min(int(settings.blocker_max_solids), scaled)


def _quantized_blocker_levels(
    *, valley_baseline: float, peak_min_z: float, relief: float,
    effective_blocker_floor: float, settings: VisOptimizationSettings,
) -> tuple[float, ...]:
    """Build descending quantized Z levels snapped to ``blocker_z_snap_hu``."""

    z_snap, clearance = float(settings.blocker_z_snap_hu), float(settings.blocker_clearance_hu)
    min_useful_top_z = max(_snap_up(valley_baseline + 96.0, z_snap), _snap_up(effective_blocker_floor + VIS_GRID_SNAP_HU, z_snap))
    raw_levels: list[float] = []
    peak_safe_top = _snap_down(peak_min_z - clearance, z_snap)
    if peak_safe_top >= min_useful_top_z:
        raw_levels.append(peak_safe_top)
    for tier_frac in sorted(set(settings.blocker_height_tiers), reverse=True):
        level_z = _snap_down(valley_baseline + tier_frac * relief, z_snap)
        if level_z >= min_useful_top_z:
            raw_levels.append(level_z)

    levels: list[float] = []
    for z in sorted(set(raw_levels), reverse=True):
        if not levels or levels[-1] - z >= z_snap - 1e-6:
            levels.append(z)
    return tuple(levels)


def _compute_horizontal_hint_z(
    *, blockers: Sequence[VisBoxSpec], valley_baseline: float,
    max_peak_z: float, ceiling_z: float, settings: VisOptimizationSettings,
) -> float | None:
    """Compute the single 128-HU-snapped horizontal ``tools/toolshint`` plane elevation.

    On flat/low-relief maps without blockers, places the plane at ``max_peak_z + 128 HU``.
    On mountain/valley maps with buried ``toolsnodraw`` cores, places the plane cleanly
    *below* the primary ridge blocker crests so ground visleaves stay trapped behind
    mountains instead of reaching over the crests into adjacent valleys, while upper-air
    visleaves above the plane merge into the sky ``func_viscluster`` layer.
    """

    snap = float(settings.hint_plane_grid_snap_hu)
    peak_hint_z = _snap_up(max_peak_z + float(settings.hint_plane_clearance_hu), snap)
    if blockers:
        b_tops = np.array([float(b.max_z_hu) for b in blockers], dtype=np.float64)
        b_areas = np.array(
            [max(1.0, (float(b.max_x_hu) - float(b.min_x_hu)) * (float(b.max_y_hu) - float(b.min_y_hu))) for b in blockers],
            dtype=np.float64,
        )
        order = np.argsort(b_tops, kind="mergesort")
        cum = np.cumsum(b_areas[order])
        med_top = float(b_tops[order[int(np.searchsorted(cum, 0.50 * float(cum[-1])))]])
        relief = max(0.0, max_peak_z - valley_baseline)
        candidate = max(_snap_down(min(med_top - snap, valley_baseline + 0.45 * relief), snap), _snap_up(valley_baseline + 256.0, snap))
        hint_z = candidate if candidate < float(b_tops.max()) - VIS_GRID_SNAP_HU else peak_hint_z
    else:
        hint_z = peak_hint_z

    return None if hint_z + VIS_HINT_BRUSH_THICKNESS_HU > ceiling_z - VIS_GRID_SNAP_HU else hint_z


def _grid_aligned_spans(lo: float, hi: float, max_span: float, max_segments: int) -> list[tuple[float, float]]:
    """Split ``[lo, hi]`` on 1024-HU Source BSP grid boundaries so adjacent sky visclusters stay disjoint."""

    total = hi - lo
    if total < VIS_GRID_SNAP_HU:
        return []
    step = max(VIS_WORLD_BSP_GRID_HU, _snap_down(max_span, VIS_WORLD_BSP_GRID_HU))
    count = min(max(1, int(math.ceil(total / step))), max(1, int(max_segments)))
    if count == 1:
        return [(lo, hi)]
    edges: list[float] = [lo]
    for i in range(1, count):
        raw = lo + total * (i / count)
        snapped = round(raw / VIS_WORLD_BSP_GRID_HU) * VIS_WORLD_BSP_GRID_HU
        if snapped <= edges[-1] + 256.0 or snapped >= hi - 256.0:
            snapped = _snap_down(raw, VIS_GRID_SNAP_HU)
        if edges[-1] + 128.0 < snapped < hi - 128.0:
            edges.append(float(snapped))
    edges.append(hi)
    return list(zip(edges[:-1], edges[1:]))


def _plan_upper_sky_visclusters(
    *, grid: DisplacementTileGrid, inner_x: float, inner_y: float, sky_floor_z: float,
    ceiling_z: float, settings: VisOptimizationSettings, structure_max_z_hu: float | None,
    structure_bounds: Sequence[tuple[float, float, float, float, float]],
) -> tuple[list[VisBoxSpec], int]:
    """Place ``func_viscluster`` boxes strictly above the hint plane & terrain crest (never in valleys)."""

    inset = float(settings.viscluster_perimeter_inset_hu)
    top_z = _snap_down(ceiling_z - settings.viscluster_ceiling_clearance_hu, VIS_GRID_SNAP_HU)
    if top_z - sky_floor_z < settings.viscluster_min_height_hu:
        return [], 0

    span = max(VIS_WORLD_BSP_GRID_HU, float(settings.viscluster_max_span_hu))
    nx = max(1, int(math.ceil((2.0 * inner_x) / span)))
    ny = max(1, int(math.ceil((2.0 * inner_y) / span)))
    while nx * ny > int(settings.viscluster_max_entities):
        if nx >= ny and nx > 1:
            nx -= 1
        elif ny > 1:
            ny -= 1
        else:
            break

    x_spans = _grid_aligned_spans(-inner_x, inner_x, span, nx)
    y_spans = _grid_aligned_spans(-inner_y, inner_y, span, ny)
    nx_eff, ny_eff = len(x_spans), len(y_spans)
    if nx_eff == 0 or ny_eff == 0:
        return [], 0

    visclusters: list[VisBoxSpec] = []
    for iy, (sy0, sy1) in enumerate(y_spans):
        y0, y1 = _snap_up(sy0 + inset, VIS_GRID_SNAP_HU), _snap_down(sy1 - inset, VIS_GRID_SNAP_HU)
        if y1 - y0 < VIS_GRID_SNAP_HU:
            continue
        row0 = int(round(grid.rows * (iy / ny_eff)))
        row1 = max(row0 + 1, int(round(grid.rows * ((iy + 1) / ny_eff))))
        for ix, (sx0, sx1) in enumerate(x_spans):
            x0, x1 = _snap_up(sx0 + inset, VIS_GRID_SNAP_HU), _snap_down(sx1 - inset, VIS_GRID_SNAP_HU)
            if x1 - x0 < VIS_GRID_SNAP_HU:
                continue
            col0 = int(round(grid.cols * (ix / nx_eff)))
            col1 = max(col0 + 1, int(round(grid.cols * ((ix + 1) / nx_eff))))
            bottom_z = sky_floor_z
            if structure_bounds:
                pad = 128.0
                for smin_x, smax_x, smin_y, smax_y, smax_z in structure_bounds:
                    if x0 <= smax_x + pad and x1 >= smin_x - pad and y0 <= smax_y + pad and y1 >= smin_y - pad:
                        bottom_z = max(bottom_z, _snap_up(float(smax_z) + settings.viscluster_floor_clearance_hu))
            elif structure_max_z_hu is not None:
                bottom_z = max(bottom_z, _snap_up(float(structure_max_z_hu) + settings.viscluster_floor_clearance_hu))
            if top_z - bottom_z < settings.viscluster_min_height_hu:
                continue
            visclusters.append(
                VisBoxSpec(
                    (min(row0, grid.rows - 1), min(row1, grid.rows), min(col0, grid.cols - 1), min(col1, grid.cols)),
                    x0, x1, y0, y1, bottom_z, top_z, bottom_z - sky_floor_z,
                )
            )
    return visclusters, (grid.rows * grid.cols if visclusters else 0)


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
            total_tiles=0, total_map_area_hu2=total_map_area,
        )

    effective_z_offset = float(grid.base_z_hu) if z_offset_hu is None else float(z_offset_hu)
    floor_z, ceiling_z = _world_hull_z_bounds(heightfield, z_offset_hu=effective_z_offset)
    effective_blocker_floor = (
        max(float(blocker_floor_z_hu), -SOURCE_MAX_COORD_HU + HULL_THICKNESS_HU)
        if blocker_floor_z_hu is not None
        else floor_z
    )
    inner_x, inner_y = _world_hull_xy_inner_bounds(heightfield)
    total_tiles = int(grid.rows * grid.cols)
    world_water_z = None if water_level_hu is None else float(water_level_hu) + effective_z_offset

    sub, raw_b_xs, raw_b_ys, raw_b_min = _select_blocker_subgrid(grid, int(settings.blocker_subdivisions))
    b_xs, b_ys, b_min = _snap_subgrid_xy(raw_b_xs, raw_b_ys, raw_b_min, inner_x=inner_x, inner_y=inner_y)

    # Use 10th percentile of dry terrain for true valley floor (25th climbs canyon walls on tight maps).
    if world_water_z is not None:
        dry_cells = b_min[b_min >= world_water_z]
        valley_baseline = max(float(np.percentile(dry_cells, 10)) if dry_cells.size else world_water_z, world_water_z)
    else:
        valley_baseline = float(np.percentile(b_min, 10))
    peak_min_z = float(np.max(b_min))
    relief = peak_min_z - valley_baseline

    blockers: list[VisBoxSpec] = []
    sub_blocker_mask = np.zeros(b_min.shape, dtype=bool)
    blocker_tile_mask = np.zeros((grid.rows, grid.cols), dtype=bool)
    min_clearance: float | None = None

    if settings.blocker_enabled and relief >= settings.blocker_min_relief_hu:
        clearance, z_snap = float(settings.blocker_clearance_hu), float(settings.blocker_z_snap_hu)
        levels = _quantized_blocker_levels(
            valley_baseline=valley_baseline, peak_min_z=peak_min_z, relief=relief,
            effective_blocker_floor=effective_blocker_floor, settings=settings,
        )
        effective_budget = _resolve_blocker_budget(settings, heightfield)
        raw_top = b_min - clearance
        valid_mask = np.ones(b_min.shape, dtype=bool)
        if world_water_z is not None:
            valid_mask &= b_min >= world_water_z + clearance
        if settings.blocker_interior_only:
            if b_min.shape[0] <= 2 * sub or b_min.shape[1] <= 2 * sub:
                valid_mask[:, :] = False
            else:
                valid_mask[:sub, :] = valid_mask[-sub:, :] = valid_mask[:, :sub] = valid_mask[:, -sub:] = False

        # Quantize sub-cells onto discrete Z levels so adjacent equal-height cells merge into 2D rectangles.
        q_top = np.full(b_min.shape, -np.inf, dtype=np.float64)
        for level_z in levels:
            q_top[valid_mask & (q_top == -np.inf) & (raw_top >= level_z - 1e-6)] = level_z

        min_req = max(1, int(settings.blocker_min_tiles))
        if sub >= 4:
            primary_stages = tuple(s for s in (8, 4, 2) if s >= min_req) or (min_req,)
            fallback_stages = (1,) if min_req == 1 and 1 not in primary_stages else ()
        elif sub == 2:
            primary_stages, fallback_stages = (tuple(s for s in (4, 2, 1) if s >= min_req) or (min_req,)), ()
        else:
            primary_stages, fallback_stages = (tuple(s for s in (2, 1) if s >= min_req) or (min_req,)), ()

        def _extract_stage(stage_min_cells: int) -> None:
            nonlocal min_clearance
            for level_z in levels:
                remaining_budget = effective_budget - len(blockers)
                if remaining_budget <= 0:
                    break
                eligible = (q_top >= level_z - 1e-6) & (~sub_blocker_mask) & valid_mask
                if settings.blocker_interior_only:
                    eligible = _interior_ridges(eligible)
                if not eligible.any():
                    continue
                for south, north, west, east in _decompose_rectangles(eligible, min_tiles=stage_min_cells, max_count=remaining_budget):
                    rect_cell_min = float(b_min[south:north, west:east].min())
                    safe_cap = _snap_down(rect_cell_min - clearance, z_snap)
                    safe_top_z = next((lz for lz in levels if lz <= safe_cap + 1e-6), level_z)
                    if safe_top_z > safe_cap + 1e-6:
                        safe_top_z = safe_cap
                    if safe_top_z <= valley_baseline:
                        continue
                    x0, x1 = max(-inner_x, float(b_xs[west])), min(inner_x, float(b_xs[east]))
                    y0, y1 = max(-inner_y, float(b_ys[south])), min(inner_y, float(b_ys[north]))
                    if x1 - x0 < VIS_BLOCKER_XY_SNAP_HU or y1 - y0 < VIS_BLOCKER_XY_SNAP_HU:
                        continue
                    # Seal coastal & river mountain cores continuously down to effective_blocker_floor.
                    blocker_min_z = effective_blocker_floor
                    actual_clearance = rect_cell_min - safe_top_z
                    if safe_top_z - blocker_min_z < VIS_GRID_SNAP_HU or actual_clearance < clearance - 1e-6:
                        continue
                    tile_rect = (south // sub, (north + sub - 1) // sub, west // sub, (east + sub - 1) // sub)
                    blockers.append(VisBoxSpec(tile_rect, x0, x1, y0, y1, blocker_min_z, safe_top_z, actual_clearance))
                    sub_blocker_mask[south:north, west:east] = True
                    blocker_tile_mask[tile_rect[0] : tile_rect[1], tile_rect[2] : tile_rect[3]] = True
                    min_clearance = actual_clearance if min_clearance is None else min(min_clearance, actual_clearance)

        for stage_cells in primary_stages:
            _extract_stage(stage_cells)
        if not blockers and fallback_stages:
            for stage_cells in fallback_stages:
                _extract_stage(stage_cells)

    # Single clean axis-aligned horizontal tools/toolshint separation plane (5 other faces toolsskip).
    max_peak_z = max(float(grid.tile_max_z.max()), world_water_z) if world_water_z is not None else float(grid.tile_max_z.max())
    hint_brushes: list[VisBoxSpec] = []
    hint_plane_z: float | None = None
    if settings.hint_plane_enabled and inner_x > VIS_GRID_SNAP_HU and inner_y > VIS_GRID_SNAP_HU:
        hint_plane_z = _compute_horizontal_hint_z(
            blockers=blockers, valley_baseline=valley_baseline, max_peak_z=max_peak_z, ceiling_z=ceiling_z, settings=settings,
        )
        if hint_plane_z is not None:
            hint_brushes.append(
                VisBoxSpec(
                    (0, grid.rows, 0, grid.cols), -inner_x, inner_x, -inner_y, inner_y,
                    hint_plane_z, hint_plane_z + VIS_HINT_BRUSH_THICKNESS_HU, hint_plane_z - valley_baseline,
                )
            )

    # Upper-air func_viscluster volumes strictly ABOVE both the horizontal hint plane AND max terrain crest.
    visclusters: list[VisBoxSpec] = []
    viscluster_tiles = 0
    if settings.viscluster_enabled and max(float(heightfield.world_width_hu), float(heightfield.world_height_hu)) >= settings.viscluster_min_map_extent_hu:
        peak_sky_floor = _snap_up(max_peak_z + float(settings.viscluster_floor_clearance_hu), VIS_HINT_GRID_SNAP_HU)
        sky_floor_z = (
            max(peak_sky_floor, _snap_up(hint_plane_z + VIS_HINT_BRUSH_THICKNESS_HU, VIS_GRID_SNAP_HU))
            if hint_plane_z is not None
            else peak_sky_floor
        )
        visclusters, viscluster_tiles = _plan_upper_sky_visclusters(
            grid=grid, inner_x=inner_x, inner_y=inner_y, sky_floor_z=sky_floor_z, ceiling_z=ceiling_z,
            settings=settings, structure_max_z_hu=structure_max_z_hu, structure_bounds=structure_bounds,
        )

    blocker_area = sum(max(0.0, s.max_x_hu - s.min_x_hu) * max(0.0, s.max_y_hu - s.min_y_hu) for s in blockers)
    viscluster_area = sum(max(0.0, s.max_x_hu - s.min_x_hu) * max(0.0, s.max_y_hu - s.min_y_hu) for s in visclusters)
    return VisOptimizationPlan(
        blockers=tuple(blockers), visclusters=tuple(visclusters),
        blocker_tiles_covered=int(np.count_nonzero(blocker_tile_mask)), viscluster_tiles_covered=viscluster_tiles,
        min_blocker_clearance_hu=min_clearance, warnings=(), total_tiles=total_tiles,
        blocker_area_hu2=blocker_area, viscluster_area_hu2=viscluster_area, total_map_area_hu2=total_map_area,
        hint_brushes=tuple(hint_brushes), hint_plane_z_hu=hint_plane_z,
    )


def _allocate_box_solid(
    ids: DeterministicIdAllocator, spec: VisBoxSpec, *, material: str, visgroup_id: int | None = None,
) -> Solid:
    first_id = ids.allocate()
    for _ in range(6):
        ids.allocate()
    solid = box_solid(
        next_id=first_id, min_x_hu=spec.min_x_hu, max_x_hu=spec.max_x_hu,
        min_y_hu=spec.min_y_hu, max_y_hu=spec.max_y_hu, min_z_hu=spec.min_z_hu,
        max_z_hu=spec.max_z_hu, material=material,
    )
    return replace(solid, visgroup_id=visgroup_id) if visgroup_id is not None else solid


def _allocate_hint_plane_solid(
    ids: DeterministicIdAllocator, spec: VisBoxSpec, *, visgroup_id: int | None = None,
) -> Solid:
    """Build one horizontal axis-aligned hint/skip brush (bottom face ``toolshint``, other 5 ``toolsskip``)."""

    first_id = ids.allocate()
    for _ in range(6):
        ids.allocate()
    solid = box_solid(
        next_id=first_id, min_x_hu=spec.min_x_hu, max_x_hu=spec.max_x_hu,
        min_y_hu=spec.min_y_hu, max_y_hu=spec.max_y_hu, min_z_hu=spec.min_z_hu,
        max_z_hu=spec.max_z_hu, material=VIS_SKIP_MATERIAL,
    )
    sides = list(solid.sides)
    sides[1] = replace(sides[1], material=VIS_HINT_MATERIAL)
    return replace(solid, sides=tuple(sides), visgroup_id=visgroup_id)


def materialize_vis_optimization(
    plan: VisOptimizationPlan,
    *,
    ids: DeterministicIdAllocator,
    visgroup_id: int | None = None,
    viscluster_entity_ids: Sequence[int] | None = None,
) -> VisOptimizationResult:
    """Convert a ``VisOptimizationPlan`` into VMF blocker/hint solids and ``func_viscluster`` entities."""

    if viscluster_entity_ids is not None and len(viscluster_entity_ids) != len(plan.visclusters):
        raise ValueError("viscluster_entity_ids length must match plan.visclusters")

    blocker_solids = tuple(_allocate_box_solid(ids, spec, material=VIS_BLOCKER_MATERIAL, visgroup_id=visgroup_id) for spec in plan.blockers)
    hint_solids = tuple(_allocate_hint_plane_solid(ids, spec, visgroup_id=visgroup_id) for spec in plan.hint_brushes)
    viscluster_entities: list[VMFEntity] = []
    for idx, spec in enumerate(plan.visclusters):
        ent_id = int(viscluster_entity_ids[idx]) if viscluster_entity_ids is not None else ids.allocate()
        brush = _allocate_box_solid(ids, spec, material=VIS_CLUSTER_MATERIAL, visgroup_id=None)
        viscluster_entities.append(VMFEntity(entity_id=ent_id, classname="func_viscluster", properties=(), visgroup_id=visgroup_id, solids=(brush,)))
    return VisOptimizationResult(
        blocker_solids=blocker_solids, viscluster_entities=tuple(viscluster_entities), plan=plan, hint_solids=hint_solids,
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
    """Plan and materialize buried ``toolsnodraw`` blockers, horizontal hint plane, and sky visclusters."""

    plan = plan_vis_optimization(
        terrain_solids, heightfield, settings=settings, water_level_hu=water_level_hu,
        structure_max_z_hu=structure_max_z_hu, z_offset_hu=z_offset_hu, blocker_floor_z_hu=blocker_floor_z_hu,
    )
    return materialize_vis_optimization(plan, ids=ids, visgroup_id=visgroup_id)


__all__ = [
    "DEFAULT_VIS_OPTIMIZATION_SETTINGS",
    "DisplacementTileGrid",
    "TileRectangle",
    "VIS_BLOCKER_MATERIAL",
    "VIS_BLOCKER_XY_SNAP_HU",
    "VIS_BLOCKER_Z_SNAP_HU",
    "VIS_CLUSTER_MATERIAL",
    "VIS_GRID_SNAP_HU",
    "VIS_HINT_BRUSH_THICKNESS_HU",
    "VIS_HINT_CLEARANCE_HU",
    "VIS_HINT_GRID_SNAP_HU",
    "VIS_HINT_MATERIAL",
    "VIS_SKIP_MATERIAL",
    "VIS_WORLD_BSP_GRID_HU",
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
