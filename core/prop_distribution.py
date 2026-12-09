"""Where vegetation belongs on a map driven by tanks, and how much of it stays.

``core.props`` proposes a full, deterministic set of placements.  This module decides

- which ground may carry solid trees at all (:func:`tree_ground_mask`): woods stand on terrain vehicles cannot use
  anyway (plateaus, rims, divider hills) and as a narrow fringe along walls and shores; the open field stays free;
- which of the proposed placements are kept for the chosen amounts (:func:`thin_placements`).  Thinning only removes
  placements, and a higher amount always keeps everything a lower one kept, so a slider never re-rolls the map and
  saved edits of single props stay attached;
- where the few loose trees in the open field stand (:func:`field_tree_spots`).
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

from .terrain.heightfield import HeightField
from .terrain.noise import _rng, smooth_value_noise
from .terrain.walkability import _label_mask

_MASK64 = 0xFFFFFFFFFFFFFFFF
_U64_A = np.uint64(0x9E3779B97F4A7C15)
_U64_B = np.uint64(0xBF58476D1CE4E5B9)
_U64_C = np.uint64(0x94D049BB133111EB)
_U64_D = np.uint64(0xD6E8FEB86659FD93)
_INV_2_53 = 1.0 / float(1 << 53)


def _mix64(value: int) -> int:
    z = value & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def spatial_site_seed(base_seed: int, tag: int, key_a: int, key_b: int) -> int:
    """Deterministic 64-bit SplitMix64 seed bound strictly to one spatial site ``(key_a, key_b)``."""

    h = (
        ((int(base_seed) & _MASK64) * 0x9E3779B97F4A7C15)
        ^ ((int(tag) & _MASK64) * 0xBF58476D1CE4E5B9)
        ^ ((int(key_a) & _MASK64) * 0x94D049BB133111EB)
        ^ ((int(key_b) & _MASK64) * 0xD6E8FEB86659FD93)
    ) & _MASK64
    return _mix64(h)


def spatial_site_rng(base_seed: int, tag: int, key_a: int, key_b: int) -> np.random.Generator:
    """Deterministic per-site ``Generator`` independent of other sites or candidate-list lengths."""

    return np.random.default_rng(spatial_site_seed(base_seed, tag, key_a, key_b))


def spatial_cell_hash_u01(
    base_seed: int,
    tag: int,
    rows: np.ndarray,
    cols: np.ndarray,
) -> np.ndarray:
    """Vectorized deterministic per-cell hash in ``[0, 1)`` independent of candidate list length."""

    r_arr = np.asarray(rows, dtype=np.int64).view(np.uint64)
    c_arr = np.asarray(cols, dtype=np.int64).view(np.uint64)
    if r_arr.size == 0:
        return np.empty(0, dtype=np.float64)
    with np.errstate(over="ignore"):
        h = (
            np.uint64(int(base_seed) & _MASK64) * _U64_A
            ^ np.uint64(int(tag) & _MASK64) * _U64_B
            ^ r_arr * _U64_C
            ^ c_arr * _U64_D
        )
        h ^= h >> np.uint64(30)
        h *= _U64_B
        h ^= h >> np.uint64(27)
        h *= _U64_C
        h ^= h >> np.uint64(31)
    return (h >> np.uint64(11)).astype(np.float64) * _INV_2_53


def cells_to_world_keys(field: HeightField, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map ``(N, 2)`` ``(row, col)`` indices to resolution-invariant integer world HU keys ``(wx, wy)``."""

    if len(cells) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    cell_w = field.world_width_hu / max(field.grid_width - 1, 1)
    cell_h = field.world_height_hu / max(field.grid_height - 1, 1)
    half_w = field.world_width_hu * 0.5
    half_h = field.world_height_hu * 0.5
    wx = np.rint(-half_w + cells[:, 1].astype(np.float64) * cell_w).astype(np.int64)
    wy = np.rint(-half_h + cells[:, 0].astype(np.float64) * cell_h).astype(np.int64)
    return wx, wy


def spatial_world_hash_u01(
    base_seed: int,
    tag: int,
    field: HeightField,
    cells: np.ndarray,
) -> np.ndarray:
    """Vectorized resolution-invariant hash in ``[0, 1)`` keyed by integer world coordinates."""

    wx, wy = cells_to_world_keys(field, cells)
    return spatial_cell_hash_u01(base_seed, tag, wy, wx)


def spatial_world_order(base_seed: int, tag: int, field: HeightField, cells: np.ndarray) -> np.ndarray:
    """Return a deterministic world-coordinate-hashed ordering of ``(N, 2)`` cell indices."""

    if len(cells) == 0:
        return np.empty(0, dtype=np.intp)
    keys = spatial_world_hash_u01(base_seed, tag, field, cells)
    return np.argsort(keys, kind="mergesort")

DRIVABLE_MAX_SLOPE_DEGREES = 18.0   # gentler ground connected to the routes counts as vehicle space
MIN_OBSTACLE_AREA_HU2 = 4.5e5       # smaller steep spots inside the field are bumps, not divider hills or walls
TREE_FRINGE_HU = 760.0              # depth of the tree line in front of a wall or shore
ROADSIDE_WOOD_MIN_CLEARANCE_HU = 64.0   # minimum shoulder outside route corridor edge for roadside woods
ROADSIDE_WOOD_MAX_DISTANCE_HU = 2800.0  # reach beside routes for playable woodland copses
WOOD_WAVELENGTH_HU = 2600.0         # size of one wood / one clearing
WOOD_NOISE_MIN = 0.43               # below: clearing along the wall/shore fringe
ROADSIDE_WOOD_NOISE_MIN = 0.45      # below: open tactical clearing beside routes
HILL_WOOD_NOISE_MIN = 0.62          # unreachable hilltops get light skyline groves so props focus on playable areas
WOOD_LINK_HU = 680.0                # trees closer than this belong to the same wood
WOOD_MIN_TREES = 3                  # smaller leftovers are scattered single trees and are dropped

FIELD_SPOT_AREA_HU2 = 3.0e6         # driving area per tree spot at amount 1
FIELD_SPOT_RADIUS_HU = 300.0        # a spot holds one to three trees, never a wood
FIELD_SPOT_PASSAGE_HU = 320.0       # free width between a spot and any wall
FIELD_LANE_HALF_HU = 480.0          # kept free on both sides of every route centre line (tanks are ~250 HU wide)
FIELD_SPOT_GAP_HU = 820.0           # between spot centres

# Share of the proposed placements removed per unit of amount: amount 1 keeps ``1 - x``, amount 2 ``1 - x**2``, ...
# Calibrated so normal (amount 1) yields cohesive forested hills & edges while turning sliders up to maximum
# (cover_density=4, tree_amount=2 -> amount 4) continuously scales up into dense woodland without re-rolling.
_REMOVED_AT_NORMAL = {
    "tree": 0.57,
    "tree_small": 0.57,
    "bush": 0.65,
    "rock_medium": 0.30,
    "rock_large": 0.30,
    "cliff_rock": 0.30,
}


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


def large_map_forest_scale(field: HeightField) -> float:
    """Area multiplier (> 1.0 only for maps larger than 600M HU², e.g. 26k–32k maps).

    Keeps Small/Medium/reference maps (<= 600M HU²) unchanged while preventing huge 32×32k maps
    from starving for forest cover.
    """

    area_hu2 = float(field.world_width_hu) * float(field.world_height_hu)
    return max(1.0, area_hu2 / 6.0e8)


def tree_ground_mask(
    field: HeightField,
    noise: np.ndarray,
    drivable: np.ndarray,
    pad_clearance: np.ndarray,
    *,
    route_edge_clearance: np.ndarray | None = None,
    route_centre_distance: np.ndarray | None = None,
) -> np.ndarray:
    """Cells that may carry solid trees: playable roadside/fringe woods (with clearings) plus hill woods."""

    cell_w = field.world_width_hu / (field.grid_width - 1)
    cell_h = field.world_height_hu / (field.grid_height - 1)
    scale = large_map_forest_scale(field)
    # On huge maps (> 600M HU²), focus extra woodland density into PLAYABLE valley fringes and roadside
    # flanking belts (keeping unreachable hilltops lighter so tactical playable woods always dominate).
    fringe_reach = TREE_FRINGE_HU * math.sqrt(scale)
    roadside_reach = ROADSIDE_WOOD_MAX_DISTANCE_HU * math.sqrt(scale)
    fringe_noise_min = max(0.35, WOOD_NOISE_MIN - 0.11 * (scale - 1.0))
    roadside_noise_min = max(0.36, ROADSIDE_WOOD_NOISE_MIN - 0.12 * (scale - 1.0))
    obstacles = ~drivable
    obstacles[[0, -1], :] = obstacles[:, [0, -1]] = True  # the map border stops vehicles like a wall does
    fringe = drivable & _within(obstacles, fringe_reach, cell_w, cell_h) & (pad_clearance >= 0.0)
    mask = ((~drivable) & (noise >= HILL_WOOD_NOISE_MIN)) | (fringe & (noise >= fringe_noise_min))
    if route_centre_distance is not None:
        roadside = (
            drivable
            & (pad_clearance >= 0.0)
            & (route_centre_distance >= 300.0)
            & (route_centre_distance <= roadside_reach)
            & (noise >= roadside_noise_min)
        )
        mask |= roadside
    elif route_edge_clearance is not None:
        roadside = (
            drivable
            & (pad_clearance >= 0.0)
            & (route_edge_clearance >= ROADSIDE_WOOD_MIN_CLEARANCE_HU)
            & (route_edge_clearance <= roadside_reach)
            & (noise >= roadside_noise_min)
        )
        mask |= roadside
    return mask


def field_tree_spots(
    seed: int,
    field: HeightField,
    drivable: np.ndarray,
    slope_degrees: np.ndarray,
    pad_clearance: np.ndarray,
    route_centre_distance: np.ndarray,
    amount: float,
    *,
    mirror_y: float = -1.0,
    water_level_hu: float | None = None,
) -> list[tuple[float, float]]:
    """One centre per pair of loose tree spots in the open field; a higher amount only appends spots.

    The partner of ``(x, y)`` is ``(-x, mirror_y * y)``: the point mirror by default, the left/right mirror with ``1``.
    """

    if amount <= 0.0:
        return []
    cell_w = field.world_width_hu / (field.grid_width - 1)
    cell_h = field.world_height_hu / (field.grid_height - 1)
    reach = FIELD_SPOT_RADIUS_HU + FIELD_SPOT_PASSAGE_HU
    open_field = (
        drivable
        & ~_within(~drivable, reach, cell_w, cell_h)
        & (slope_degrees <= 14.0)
        & (pad_clearance >= FIELD_SPOT_RADIUS_HU + 160.0)
        & (route_centre_distance >= FIELD_LANE_HALF_HU + FIELD_SPOT_RADIUS_HU)
    )
    if water_level_hu is not None:
        dry = field.values >= water_level_hu + 96.0  # not on the beach
        open_field &= dry
        drivable = drivable & dry
    open_field &= open_field[::-1, ::-1] if mirror_y < 0.0 else open_field[:, ::-1]
    half_w, half_h = field.world_width_hu / 2.0, field.world_height_hu / 2.0
    cells = np.argwhere(open_field)
    wanted = math.ceil(float(amount) * np.count_nonzero(drivable) * cell_w * cell_h / FIELD_SPOT_AREA_HU2 / 2.0)
    centres: list[tuple[float, float]] = []
    for index in spatial_world_order(int(seed), 433, field, cells):
        if len(centres) >= wanted:
            break
        x, y = -half_w + cells[index][1] * cell_w, -half_h + cells[index][0] * cell_h
        if max(abs(x) - half_w, abs(y) - half_h) > -reach or math.hypot(2.0 * x, (1.0 - mirror_y) * y) < FIELD_SPOT_GAP_HU:
            continue
        if all(
            min(math.hypot(x - ox, y - oy), math.hypot(x + ox, y - mirror_y * oy)) >= FIELD_SPOT_GAP_HU
            for ox, oy in centres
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
    large_scale = large_map_forest_scale(field)

    def coherent(prop) -> float:
        col = int(round((prop.x / field.world_width_hu + 0.5) * cols))
        row = int(round((prop.y / field.world_height_hu + 0.5) * rows))
        value = noise[min(max(row, 0), rows), min(max(col, 0), cols)]
        # Prioritize multi-tiered forest groves slightly over scattered single-pass trees, and on
        # large maps (> 600M HU²) prioritize playable valley/roadside woodland copses over
        # unreachable outer-rim crest trees (strictly monotonic across slider steps).
        zone_bias = 0.0
        if prop.zone == "forest":
            zone_bias = 0.02
        elif large_scale > 1.0:
            if prop.zone == "cover":
                zone_bias = 0.18
            elif prop.zone == "crest":
                zone_bias = -0.14
        return float(value) + zone_bias + 0.04 * _jitter(float(prop.x), float(prop.y))

    pairs = [placed[index:index + 2] for index in range(0, len(placed) - 1, 2)]
    kept: set[int] = set()
    for kind_id in ("cliff_rock", "rock_large", "rock_medium", "tree", "tree_small", "bush"):
        members = [index for index, pair in enumerate(pairs) if pair[0].kind_id == kind_id]
        if not members:
            continue
        rank = {index: coherent(pairs[index][0]) for index in members}
        if kind_id == "bush":
            solids = np.array([(prop.x, prop.y) for index in sorted(kept) for prop in pairs[index]]).reshape(-1, 2)
            if len(solids):
                sx, sy = solids[:, 0], solids[:, 1]
                lim2 = 520.0 * 520.0
                for index in members:
                    prop = pairs[index][0]
                    dx = sx - prop.x
                    dy = sy - prop.y
                    if float((dx * dx + dy * dy).min()) <= lim2:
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
