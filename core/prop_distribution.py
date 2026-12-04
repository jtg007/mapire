"""Where vegetation belongs on a map driven by tanks, and how much of it stays.

``core.props`` proposes a full, deterministic set of placements.  This module decides

- which ground may carry solid trees at all (:func:`tree_ground_mask`): woods stand on terrain vehicles cannot use
  anyway (plateaus, rims, divider hills) and as a narrow fringe along walls and shores; the open field stays free;
- which of the proposed placements are kept for the chosen amounts (:func:`thin_placements`).  Thinning only removes
  placements, and a higher amount always keeps everything a lower one kept, so a slider never re-rolls the map and
  saved edits of single props stay attached;
- where the optional compact groves in the open field stand (:func:`open_grove_centres`).
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

from .terrain.heightfield import HeightField
from .terrain.noise import _rng, smooth_value_noise
from .terrain.walkability import _label_mask

DRIVABLE_MAX_SLOPE_DEGREES = 18.0   # gentler ground connected to the routes counts as vehicle space
MIN_OBSTACLE_AREA_HU2 = 1.6e6       # smaller steep spots inside the field are bumps, not walls with a tree line
TREE_FRINGE_HU = 620.0              # depth of the tree line in front of a wall or shore
WOOD_WAVELENGTH_HU = 3000.0         # size of one wood / one clearing
WOOD_NOISE_MIN = 0.38               # below: clearing
WOOD_LINK_HU = 950.0                # trees closer than this belong to the same wood
WOOD_MIN_TREES = 3                  # smaller leftovers are scattered single trees and are dropped

OPEN_GROVE_MAX_PAIRS = 10           # grove pairs at amount 1, map space permitting
OPEN_GROVE_RADIUS_HU = 380.0
OPEN_GROVE_PASSAGE_HU = 640.0       # free width between a grove and any wall, pad or route corridor
OPEN_GROVE_GAP_HU = 2400.0          # between grove centres

# Share of the proposed placements removed per unit of amount: amount 1 keeps ``1 - x``, amount 2 ``1 - x**2``, ...
# Calibrated so a normal 22k-28k map lands at 250-650 props; official Empires maps carry 0-873.
_REMOVED_AT_NORMAL = {"tree": 0.3, "tree_small": 0.3, "bush": 0.45, "rock_medium": 0.3, "rock_large": 0.3, "cliff_rock": 0.3}


def keep_fraction(kind_id: str, amount: float) -> float:
    """Kept share of the proposed placements: 0 at amount 0, strictly rising, below 1."""

    return 1.0 - _REMOVED_AT_NORMAL[kind_id] ** max(0.0, float(amount))


def wood_noise(seed: int, field: HeightField, *, mirror_x: bool = False) -> np.ndarray:
    """Smooth field in [0, 1], equal for both teams: high values are woods, low values clearings.

    ``mirror_x`` adds the left/right mirror for coast maps, whose teams face each other across the x axis.
    """

    noise = smooth_value_noise(
        int(seed), 431, field.world_width_hu, field.world_height_hu, field.grid_width, field.grid_height,
        WOOD_WAVELENGTH_HU,
    )
    noise = 0.5 * (noise + noise[::-1, ::-1])
    return 0.5 * (noise + noise[:, ::-1]) if mirror_x else noise


def _within(mask: np.ndarray, reach_hu: float, cell_w: float, cell_h: float) -> np.ndarray:
    """Cells within ``reach_hu`` of a ``mask`` cell (exact Euclidean disc on the grid)."""

    rows, cols = mask.shape
    reach_y = int(reach_hu // cell_h)
    result = np.zeros_like(mask)
    # Horizontal runs through cumulative sums: one pass per disc row instead of one per disc cell.
    sums = np.zeros((rows, cols + 1), dtype=np.int32)
    np.cumsum(mask, axis=1, out=sums[:, 1:])
    columns = np.arange(cols)
    for dy in range(-reach_y, reach_y + 1):
        reach_x = int(math.sqrt(max(0.0, reach_hu * reach_hu - (dy * cell_h) ** 2)) // cell_w)
        run = sums[:, np.minimum(columns + reach_x + 1, cols)] > sums[:, np.maximum(columns - reach_x, 0)]
        if dy >= 0:
            result[dy:] |= run[: rows - dy]
        else:
            result[:dy] |= run[-dy:]
    return result


def drivable_ground(
    field: HeightField,
    slope_degrees: np.ndarray,
    route_edge_clearance: np.ndarray,
    base_distance: np.ndarray,
    water_level_hu: float | None,
) -> np.ndarray:
    """Dry gentle ground connected to a route corridor or base; small steep spots inside it are filled in."""

    dry = np.ones(slope_degrees.shape, dtype=bool) if water_level_hu is None else field.values >= water_level_hu
    gentle = dry & (slope_degrees <= DRIVABLE_MAX_SLOPE_DEGREES)
    seeds = gentle & ((route_edge_clearance <= 0.0) | (base_distance <= 512.0))
    if not seeds.any():
        return np.zeros_like(gentle)
    labels, _ = _label_mask(gentle)
    drivable = gentle & np.isin(labels, np.unique(labels[seeds]))
    if drivable.all():
        return drivable
    obstacles, _ = _label_mask(~drivable)
    cell_area = field.world_width_hu * field.world_height_hu / ((field.grid_width - 1) * (field.grid_height - 1))
    sizes = np.bincount(obstacles[~drivable].ravel(), minlength=int(obstacles.max()) + 1)
    return drivable | ((~drivable) & (sizes[obstacles] * cell_area < MIN_OBSTACLE_AREA_HU2))


def tree_ground_mask(field: HeightField, noise: np.ndarray, drivable: np.ndarray, pad_clearance: np.ndarray) -> np.ndarray:
    """Cells that may carry solid trees: woods (with clearings) off the vehicle space plus a fringe along its edge."""

    cell_w = field.world_width_hu / (field.grid_width - 1)
    cell_h = field.world_height_hu / (field.grid_height - 1)
    obstacles = ~drivable
    obstacles[[0, -1], :] = obstacles[:, [0, -1]] = True  # the map border stops vehicles like a wall does
    fringe = drivable & _within(obstacles, TREE_FRINGE_HU, cell_w, cell_h) & (pad_clearance >= 0.0)
    return (noise >= WOOD_NOISE_MIN) & (~drivable | fringe)


def open_grove_centres(
    seed: int,
    field: HeightField,
    drivable: np.ndarray,
    slope_degrees: np.ndarray,
    pad_clearance: np.ndarray,
    route_edge_clearance: np.ndarray,
    amount: float,
    mirror_y: float = -1.0,
) -> list[tuple[float, float]]:
    """One centre per grove pair in the open field, every side passable for vehicles.

    The partner of ``(x, y)`` is ``(-x, mirror_y * y)``: the point mirror by default, the left/right mirror with ``1``.
    """

    wanted = int(round(OPEN_GROVE_MAX_PAIRS * min(1.0, max(0.0, float(amount)))))
    if wanted == 0:
        return []
    cell_w = field.world_width_hu / (field.grid_width - 1)
    cell_h = field.world_height_hu / (field.grid_height - 1)
    reach = OPEN_GROVE_RADIUS_HU + OPEN_GROVE_PASSAGE_HU
    open_field = (
        drivable
        & ~_within(~drivable, reach, cell_w, cell_h)
        & (slope_degrees <= 14.0)
        & (pad_clearance >= reach)
        & (route_edge_clearance >= OPEN_GROVE_RADIUS_HU + 320.0)
    )
    open_field &= open_field[::-1, ::-1] if mirror_y < 0.0 else open_field[:, ::-1]
    half_w, half_h = field.world_width_hu / 2.0, field.world_height_hu / 2.0
    cells = np.argwhere(open_field)
    centres: list[tuple[float, float]] = []
    for index in _rng(int(seed), 433).permutation(len(cells)):
        if len(centres) >= wanted:
            break
        x, y = -half_w + cells[index][1] * cell_w, -half_h + cells[index][0] * cell_h
        if max(abs(x) - half_w, abs(y) - half_h) > -reach or math.hypot(2.0 * x, (1.0 - mirror_y) * y) < OPEN_GROVE_GAP_HU:
            continue
        if all(
            min(math.hypot(x - ox, y - oy), math.hypot(x + ox, y - mirror_y * oy)) >= OPEN_GROVE_GAP_HU for ox, oy in centres
        ):
            centres.append((float(x), float(y)))
    return centres


def _jitter(x: float, y: float) -> float:
    """Stable value in [0, 1) that is equal for a point and its mirror image."""

    if (x, y) < (-x, -y):
        x, y = -x, -y
    return int.from_bytes(hashlib.sha256(f"{x:.3f}|{y:.3f}".encode("ascii")).digest()[:4], "big") / 2.0**32


def thin_placements(field: HeightField, noise: np.ndarray, placed: list, amounts: dict[str, float]) -> list:
    """Keep the share of every kind that its amount asks for; ``placed`` holds (point, mirror) pairs.

    Whole woods and rock groups disappear before single members do: the rank is a smooth field plus a little jitter.
    Bushes next to a kept tree or rock outrank bushes standing alone.
    """

    cols, rows = field.grid_width - 1, field.grid_height - 1

    def coherent(prop) -> float:
        col = int(round((prop.x / field.world_width_hu + 0.5) * cols))
        row = int(round((prop.y / field.world_height_hu + 0.5) * rows))
        value = noise[min(max(row, 0), rows), min(max(col, 0), cols)]
        return float(value) + 0.22 * _jitter(float(prop.x), float(prop.y))

    pairs = [placed[index:index + 2] for index in range(0, len(placed) - 1, 2)]
    kept: set[int] = set()
    for kind_id in ("cliff_rock", "rock_large", "rock_medium", "tree", "tree_small", "bush"):
        members = [index for index, pair in enumerate(pairs) if pair[0].kind_id == kind_id]
        if not members:
            continue
        rank = {index: coherent(pairs[index][0]) for index in members}
        if kind_id == "bush":
            solids = np.array([(prop.x, prop.y) for index in sorted(kept) for prop in pairs[index]]).reshape(-1, 2)
            for index in members:
                prop = pairs[index][0]
                if len(solids) and float(np.hypot(solids[:, 0] - prop.x, solids[:, 1] - prop.y).min()) <= 520.0:
                    rank[index] += 1.0
        count = int(round(keep_fraction(kind_id, amounts[kind_id]) * len(members)))
        kept.update(sorted(members, key=lambda index: (-rank[index], index))[:count])
    return [prop for index, pair in enumerate(pairs) if index in kept for prop in pair]


def drop_scattered_trees(placed: list, tree_kinds: frozenset[str]) -> list:
    """Remove trees that are not part of a wood of at least ``WOOD_MIN_TREES``."""

    trees = [index for index, prop in enumerate(placed) if prop.kind_id in tree_kinds]
    if not trees:
        return placed
    points = np.array([(placed[index].x, placed[index].y) for index in trees])
    near = np.hypot(*(points[:, None, :] - points[None, :, :]).transpose(2, 0, 1)) <= WOOD_LINK_HU
    open_ids = set(range(len(trees)))
    dropped: set[int] = set()
    while open_ids:
        wood, stack = set(), [open_ids.pop()]
        while stack:
            current = stack.pop()
            wood.add(current)
            for other in np.flatnonzero(near[current]):
                if int(other) in open_ids:
                    open_ids.remove(int(other))
                    stack.append(int(other))
        if len(wood) < WOOD_MIN_TREES:
            dropped.update(trees[index] for index in wood)
    return [prop for index, prop in enumerate(placed) if index not in dropped]
