"""Per-route/per-junction prop density tuning and high-slider rock scaling (AP-4).

Kept in a dedicated pure-core module (zero Qt / Source I/O) to keep ``core/props.py`` focused.
All functions preserve determinism, point symmetry when inputs are symmetric, monotonic slider
nesting (no rerolling), and exact zero-cost pass-through on default maps.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

from .layout import EndpointKind, Junction, Point2D, Route
from .project_state import ProjectState
from .prop_distribution import _jitter, keep_fraction, large_map_forest_scale
from .terrain.heightfield import HeightField
from .terrain.noise import _rng
from .terrain_settings import TerrainStyle

ROUTE_PROP_CORE_BAND_HU = 1100.0
ROUTE_PROP_FEATHER_HU = 450.0
JUNCTION_PROP_CORE_BAND_HU = 950.0
JUNCTION_PROP_FEATHER_HU = 400.0

EXTRA_ROCK_POOL_MAX_PAIRS = 260
EXTRA_ROCK_DECAY = 0.62
LOCAL_BOOST_MAX_PAIRS_PER_FAMILY = 220
LOCAL_BOOST_MAX_BUSH_PAIRS = 96
LOCAL_BOOST_BUSH_RADIUS_HU = 84.0

_TREE_KINDS = frozenset({"tree", "tree_small"})
_ROCK_KINDS = frozenset({"cliff_rock", "rock_large", "rock_medium"})
_BUSH_KINDS = frozenset({"bush"})


def kind_to_prop_family(kind_id: str) -> str:
    """Map an abstract prop kind to its route/junction tuning family (``tree``/``rock``/``bush``)."""

    if kind_id in _TREE_KINDS:
        return "tree"
    if kind_id in _ROCK_KINDS:
        return "rock"
    return "bush"


def has_local_prop_multipliers(state: ProjectState) -> bool:
    """True when any route or junction overrides a local prop multiplier away from 1.0."""

    for route in state.routes:
        if (
            abs(float(route.prop_tree_multiplier) - 1.0) > 1e-6
            or abs(float(route.prop_rock_multiplier) - 1.0) > 1e-6
            or abs(float(route.prop_bush_multiplier) - 1.0) > 1e-6
        ):
            return True
    for junction in state.junctions:
        if (
            abs(float(junction.prop_tree_multiplier) - 1.0) > 1e-6
            or abs(float(junction.prop_rock_multiplier) - 1.0) > 1e-6
            or abs(float(junction.prop_bush_multiplier) - 1.0) > 1e-6
        ):
            return True
    return False


def extra_rock_keep_fraction(effective_rock_amount: float) -> float:
    """Monotonic share in ``[0, 1)`` of the high-slider extra-rock pool kept above amount 1.0."""

    excess = max(0.0, float(effective_rock_amount) - 1.0)
    if excess <= 1e-9:
        return 0.0
    return 1.0 - (EXTRA_ROCK_DECAY ** excess)


def _quintic_falloff(t: float) -> float:
    if t <= 0.0:
        return 1.0
    if t >= 1.0:
        return 0.0
    s = t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    return 1.0 - s


def _quintic_falloff_array(t: np.ndarray) -> np.ndarray:
    c = np.clip(t, 0.0, 1.0)
    return 1.0 - c * c * c * (c * (c * 6.0 - 15.0) + 10.0)


def _point_to_polyline_dist(x: float, y: float, pts: tuple[tuple[float, float], ...]) -> float:
    best_sq = math.inf
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        dx, dy = bx - ax, by - ay
        lsq = dx * dx + dy * dy
        if lsq <= 1e-9:
            dsq = (x - ax) ** 2 + (y - ay) ** 2
        else:
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / lsq))
            qx, qy = ax + t * dx, ay + t * dy
            dsq = (x - qx) ** 2 + (y - qy) ** 2
        if dsq < best_sq:
            best_sq = dsq
    return math.sqrt(best_sq) if math.isfinite(best_sq) else math.inf


def _grid_to_polyline_dist(
    grid_x: np.ndarray, grid_y: np.ndarray, pts: tuple[tuple[float, float], ...]
) -> np.ndarray:
    best_sq = np.full(grid_x.shape, np.inf, dtype=np.float64)
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        dx, dy = bx - ax, by - ay
        lsq = dx * dx + dy * dy
        if lsq <= 1e-9:
            dsq = (grid_x - ax) ** 2 + (grid_y - ay) ** 2
        else:
            t = np.clip(((grid_x - ax) * dx + (grid_y - ay) * dy) / lsq, 0.0, 1.0)
            qx = ax + t * dx
            qy = ay + t * dy
            dsq = (grid_x - qx) ** 2 + (grid_y - qy) ** 2
        best_sq = np.minimum(best_sq, dsq)
    return np.sqrt(best_sq)


def _resolve_route_points(
    route: Route, ep_points: dict[tuple[EndpointKind, str], Point2D]
) -> tuple[tuple[float, float], ...]:
    pts = [(float(p.x), float(p.y)) for p in route.points]
    if route.start_endpoint is not None:
        sp = ep_points.get((route.start_endpoint.kind, route.start_endpoint.node_id))
        if sp is not None:
            sxy = (float(sp.x), float(sp.y))
            if not pts or math.hypot(pts[0][0] - sxy[0], pts[0][1] - sxy[1]) > 1.0:
                pts.insert(0, sxy)
    if route.end_endpoint is not None:
        ep = ep_points.get((route.end_endpoint.kind, route.end_endpoint.node_id))
        if ep is not None:
            exy = (float(ep.x), float(ep.y))
            if not pts or math.hypot(pts[-1][0] - exy[0], pts[-1][1] - exy[1]) > 1.0:
                pts.append(exy)
    return tuple(pts)


def _endpoint_points(state: ProjectState) -> dict[tuple[EndpointKind, str], Point2D]:
    points: dict[tuple[EndpointKind, str], Point2D] = {}
    if state.be_base is not None:
        points[(EndpointKind.BASE, state.be_base.faction.value)] = Point2D(state.be_base.x, state.be_base.y)
    if state.nf_base is not None:
        points[(EndpointKind.BASE, state.nf_base.faction.value)] = Point2D(state.nf_base.x, state.nf_base.y)
    for resource in state.resources:
        points[(EndpointKind.RESOURCE, resource.resource_id)] = Point2D(resource.x, resource.y)
    for junction in state.junctions:
        points[(EndpointKind.JUNCTION, junction.junction_id)] = Point2D(junction.x, junction.y)
    return points


class LocalPropMultiplierField:
    """Spatial evaluator for per-route and per-junction Tree/Rock/Bush multipliers."""

    def __init__(self, state: ProjectState) -> None:
        ep_pts = _endpoint_points(state)
        default_j_r = max(float(state.terrain_settings.junction_basin_radius_hu or 0.0), 640.0)

        self._route_entries: dict[str, list[tuple[tuple[tuple[float, float], ...], float, float, float]]] = {
            "tree": [],
            "rock": [],
            "bush": [],
        }
        self._junction_entries: dict[str, list[tuple[float, float, float, float, float]]] = {
            "tree": [],
            "rock": [],
            "bush": [],
        }

        for route in sorted(state.routes, key=lambda r: r.route_id):
            pts = _resolve_route_points(route, ep_pts)
            if len(pts) < 2:
                continue
            core_r = max(float(route.width_hu) * 0.5, 128.0) + ROUTE_PROP_CORE_BAND_HU
            for fam, attr in (
                ("tree", "prop_tree_multiplier"),
                ("rock", "prop_rock_multiplier"),
                ("bush", "prop_bush_multiplier"),
            ):
                mult = max(0.0, float(getattr(route, attr)))
                if abs(mult - 1.0) > 1e-6:
                    self._route_entries[fam].append((pts, core_r, ROUTE_PROP_FEATHER_HU, mult))

        for junction in sorted(state.junctions, key=lambda j: j.junction_id):
            rad = float(junction.radius) if junction.radius is not None else default_j_r
            core_r = max(rad, 384.0) + JUNCTION_PROP_CORE_BAND_HU
            for fam, attr in (
                ("tree", "prop_tree_multiplier"),
                ("rock", "prop_rock_multiplier"),
                ("bush", "prop_bush_multiplier"),
            ):
                mult = max(0.0, float(getattr(junction, attr)))
                if abs(mult - 1.0) > 1e-6:
                    self._junction_entries[fam].append(
                        (float(junction.x), float(junction.y), core_r, JUNCTION_PROP_FEATHER_HU, mult)
                    )

    def has_overrides(self, family: str | None = None) -> bool:
        if family is not None:
            return bool(self._route_entries[family] or self._junction_entries[family])
        return any(self._route_entries[f] or self._junction_entries[f] for f in ("tree", "rock", "bush"))

    def has_boost(self, family: str) -> bool:
        return any(m > 1.0 + 1e-6 for *_r, m in self._route_entries[family]) or any(
            m > 1.0 + 1e-6 for *_j, m in self._junction_entries[family]
        )

    def multiplier_at_family(self, x: float, y: float, family: str) -> float:
        routes = self._route_entries[family]
        junctions = self._junction_entries[family]
        if not routes and not junctions:
            return 1.0
        w_sum = 0.0
        wm_sum = 0.0
        max_w = 0.0
        for pts, core_r, feather, mult in routes:
            d = _point_to_polyline_dist(x, y, pts)
            if d >= core_r + feather:
                continue
            w = _quintic_falloff((d - core_r) / feather)
            if w > 1e-6:
                w_sum += w
                wm_sum += w * mult
                if w > max_w:
                    max_w = w
        for jx, jy, core_r, feather, mult in junctions:
            d = math.hypot(x - jx, y - jy)
            if d >= core_r + feather:
                continue
            w = _quintic_falloff((d - core_r) / feather)
            if w > 1e-6:
                w_sum += w
                wm_sum += w * mult
                if w > max_w:
                    max_w = w
        if max_w <= 1e-6 or w_sum <= 1e-9:
            return 1.0
        target = wm_sum / w_sum
        return max(0.0, 1.0 + max_w * (target - 1.0))

    def multiplier_at(self, x: float, y: float, kind_id: str) -> float:
        return self.multiplier_at_family(x, y, kind_to_prop_family(kind_id))

    def multiplier_grid(self, field: HeightField, family: str) -> np.ndarray:
        shape = (field.grid_height, field.grid_width)
        routes = self._route_entries[family]
        junctions = self._junction_entries[family]
        if not routes and not junctions:
            return np.ones(shape, dtype=np.float64)
        half_w = field.world_width_hu / 2.0
        half_h = field.world_height_hu / 2.0
        xs = np.linspace(-half_w, half_w, field.grid_width)
        ys = np.linspace(-half_h, half_h, field.grid_height)
        grid_x, grid_y = np.meshgrid(xs, ys)
        w_sum = np.zeros(shape, dtype=np.float64)
        wm_sum = np.zeros(shape, dtype=np.float64)
        max_w = np.zeros(shape, dtype=np.float64)
        for pts, core_r, feather, mult in routes:
            d = _grid_to_polyline_dist(grid_x, grid_y, pts)
            w = _quintic_falloff_array((d - core_r) / feather)
            active = w > 1e-6
            if active.any():
                w_sum = np.where(active, w_sum + w, w_sum)
                wm_sum = np.where(active, wm_sum + w * mult, wm_sum)
                max_w = np.maximum(max_w, w)
        for jx, jy, core_r, feather, mult in junctions:
            d = np.hypot(grid_x - jx, grid_y - jy)
            w = _quintic_falloff_array((d - core_r) / feather)
            active = w > 1e-6
            if active.any():
                w_sum = np.where(active, w_sum + w, w_sum)
                wm_sum = np.where(active, wm_sum + w * mult, wm_sum)
                max_w = np.maximum(max_w, w)
        valid = w_sum > 1e-9
        target = np.where(valid, wm_sum / np.where(valid, w_sum, 1.0), 1.0)
        return np.maximum(0.0, 1.0 + max_w * (target - 1.0))


def thin_placements_with_local_multipliers(
    field: HeightField,
    noise: np.ndarray,
    placed: list,
    amounts: dict[str, float],
    mult_field: LocalPropMultiplierField,
) -> list:
    """Thin ``placed`` (point, mirror) pairs using per-placement local route/junction multipliers.

    - Uses pair-normalized rank percentiles ``(pos + 0.5) / N`` so symmetric multipliers always
      keep or drop symmetric pairs together, while asymmetric single-route edits act locally.
    - Strictly monotonic & nested as local or global multipliers change.
    """

    cols, rows = field.grid_width - 1, field.grid_height - 1
    large_scale = large_map_forest_scale(field)

    def coherent(prop) -> float:
        col = int(round((prop.x / field.world_width_hu + 0.5) * cols))
        row = int(round((prop.y / field.world_height_hu + 0.5) * rows))
        value = noise[min(max(row, 0), rows), min(max(col, 0), cols)]
        zone_bias = 0.0
        if prop.zone == "forest":
            zone_bias = 0.02
        elif large_scale > 1.0:
            if prop.zone == "cover":
                zone_bias = 0.18
            elif prop.zone == "crest":
                zone_bias = -0.14
        return float(value) + zone_bias + 0.04 * _jitter(float(prop.x), float(prop.y))

    pairs = [placed[index : index + 2] for index in range(0, len(placed) - 1, 2)]
    kept_props: list = []
    kept_solids_xy: list[tuple[float, float]] = []

    # Preserve exact original index order via a boolean selection mask over ``placed``.
    keep_mask = [False] * len(placed)
    for kind_id in ("cliff_rock", "rock_large", "rock_medium", "tree", "tree_small", "bush"):
        members = [index for index, pair in enumerate(pairs) if pair[0].kind_id == kind_id]
        if not members:
            continue
        rank = {index: coherent(pairs[index][0]) for index in members}
        if kind_id == "bush" and kept_solids_xy:
            solids = np.array(kept_solids_xy, dtype=np.float64).reshape(-1, 2)
            sx, sy = solids[:, 0], solids[:, 1]
            lim2 = 520.0 * 520.0
            for index in members:
                prop = pairs[index][0]
                dx = sx - prop.x
                dy = sy - prop.y
                if float((dx * dx + dy * dy).min()) <= lim2:
                    rank[index] += 1.0
        ordered = sorted(members, key=lambda index: (-rank[index], index))
        total = len(ordered)
        base_amount = float(amounts[kind_id])
        family = kind_to_prop_family(kind_id)
        for pos, pair_idx in enumerate(ordered):
            percentile = (pos + 0.5) / total
            for sub_i, prop in enumerate(pairs[pair_idx]):
                local_m = mult_field.multiplier_at_family(float(prop.x), float(prop.y), family)
                if local_m <= 1e-6 or base_amount <= 0.0:
                    continue
                if percentile < keep_fraction(kind_id, base_amount * local_m):
                    keep_mask[pair_idx * 2 + sub_i] = True
                    if kind_id != "bush":
                        kept_solids_xy.append((float(prop.x), float(prop.y)))

    for idx, prop in enumerate(placed):
        if keep_mask[idx]:
            kept_props.append(prop)
    return kept_props


def extra_rock_dressing(
    state: ProjectState,
    field: HeightField,
    *,
    effective_rock_amount: float,
    seed_offset: int,
    occupied_snapshot: dict[int, list[tuple[float, float, float, str]]],
    bucket: float,
    tree_rock_gap: dict[str, dict[str, float]],
    kinds: dict[str, object],
    pad_all: np.ndarray,
    base_dist_all: np.ndarray,
    route_edge_all: np.ndarray,
    slope_grid: np.ndarray,
    near_wall: np.ndarray | None,
    woods: np.ndarray,
    sample_z: Callable[[float, float], float],
    cliff_contact_fn: Callable[[HeightField, float, float, float, float], bool],
    edge_margin_fn: Callable[[object], float],
    placement_cls: type,
    field_low: float,
    field_span: float,
    max_add: int,
    mult_field: LocalPropMultiplierField | None = None,
    water_level_hu: float | None = None,
) -> list:
    """Deterministic, monotonically nested extra rock dressing for ``effective_rock_amount > 1.0``.

    Generates a fixed maximum-density rock pool from a dedicated RNG against the pre-thinning
    occupancy snapshot (so trees/bushes never shift rocks), then keeps the top coherent prefix
    for ``effective_rock_amount``. Strictly grounded on steep cliff faces and wall-foot talus.
    """

    keep_share = extra_rock_keep_fraction(effective_rock_amount)
    if keep_share <= 1e-9 or max_add < 2 or field_span <= 1.0:
        return []

    rows, cols = field.grid_height, field.grid_width
    cell_w = field.world_width_hu / max(cols - 1, 1)
    cell_h = field.world_height_hu / max(rows - 1, 1)
    half_w = field.world_width_hu / 2.0
    half_h = field.world_height_hu / 2.0
    vals = np.asarray(field.values, dtype=np.float64)
    is_coast = state.terrain_settings.style is TerrainStyle.COAST
    mirror_y = 1.0 if is_coast else -1.0
    dry_low = max(field_low, float(water_level_hu)) if water_level_hu is not None else field_low
    dry_span = max(1.0, (field_low + field_span) - dry_low) if water_level_hu is not None else field_span
    dry_mask = (vals >= float(water_level_hu) + 24.0) if water_level_hu is not None else None

    # Copy occupancy buckets so extra rock checks never mutate baseline occupancy.
    occ: dict[int, list[tuple[float, float, float, str]]] = {
        k: list(v) for k, v in occupied_snapshot.items()
    }
    floor = math.floor
    hypot = math.hypot

    def _free_rock(x: float, y: float, radius: float, kind_id: str) -> bool:
        gx = floor(x / bucket)
        gy = floor(y / bucket) + 32768
        gap_map = tree_rock_gap[kind_id]
        for ix in (gx - 1, gx, gx + 1):
            base_k = ix * 65536
            for iy in (gy - 1, gy, gy + 1):
                items = occ.get(base_k + iy)
                if items is None:
                    continue
                for ox, oy, orad, okind in items:
                    gap = max(radius + orad, gap_map[okind])
                    dx = x - ox
                    if -gap < dx < gap:
                        dy = y - oy
                        if -gap < dy < gap and hypot(dx, dy) < gap:
                            return False
        return True

    def _claim_rock(x: float, y: float, radius: float, kind_id: str) -> None:
        occ.setdefault(floor(x / bucket) * 65536 + (floor(y / bucket) + 32768), []).append(
            (x, y, radius, kind_id)
        )

    def _local_slope(px: float, py: float) -> float:
        s_step = 112.0
        gx = (sample_z(min(px + s_step, half_w), py) - sample_z(max(px - s_step, -half_w), py)) / (2.0 * s_step)
        gy = (sample_z(px, min(py + s_step, half_h)) - sample_z(px, max(py - s_step, -half_h))) / (2.0 * s_step)
        return math.degrees(math.atan(math.hypot(gx, gy)))

    if near_wall is None:
        steep_wf = slope_grid >= 34.0
        wall_prox = np.zeros(steep_wf.shape, dtype=bool)
        rx_wf = max(1, int(300.0 / max(cell_w, 1.0)))
        ry_wf = max(1, int(300.0 / max(cell_h, 1.0)))
        for dy in range(-ry_wf, ry_wf + 1):
            for dx in range(-rx_wf, rx_wf + 1):
                wall_prox |= np.roll(steep_wf, (dy, dx), axis=(0, 1))
    else:
        wall_prox = near_wall

    rng = _rng(int(state.seed) + int(seed_offset) * 7919, 971)
    pad_ok = (pad_all >= 384.0) & (base_dist_all >= 1700.0)
    route_ok_cliff = route_edge_all >= 320.0 + 240.0
    route_ok_boulder = route_edge_all >= 320.0 + 64.0

    pool_pairs: list[tuple[object, object]] = []
    max_pairs = EXTRA_ROCK_POOL_MAX_PAIRS

    # 1. Steep cliff faces & noses (cliff_rock)
    cliff_mask = (
        (slope_grid >= 24.0)
        & (slope_grid <= 42.0)
        & (vals >= dry_low + 0.03 * dry_span)
        & (vals <= dry_low + 0.58 * dry_span)
        & (pad_all >= 384.0 + 240.0)
        & (base_dist_all >= 1700.0)
        & route_ok_cliff
    )
    if dry_mask is not None:
        cliff_mask &= dry_mask
    cliff_mask &= cliff_mask[:, ::-1] if is_coast else cliff_mask[::-1, ::-1]
    cliff_cells = np.argwhere(cliff_mask)
    if len(cliff_cells) > 0:
        ck = kinds["cliff_rock"]
        c_edge = edge_margin_fn(ck)
        c_rad = float(ck.footprint_radius_hu) * 0.72
        c_cap = min(max_pairs // 3, 72)
        c_made = 0
        for idx in rng.permutation(len(cliff_cells)):
            if c_made >= c_cap or len(pool_pairs) >= max_pairs:
                break
            r, c = cliff_cells[int(idx)]
            px = -half_w + (c + float(rng.random()) - 0.5) * cell_w
            py = -half_h + (r + float(rng.random()) - 0.5) * cell_h
            mx, my = -px, mirror_y * py
            if abs(px) > half_w - c_edge or abs(py) > half_h - c_edge:
                continue
            if hypot(px - mx, py - my) < 2.0 * float(ck.footprint_radius_hu):
                continue
            if water_level_hu is not None and min(sample_z(px, py), sample_z(mx, my)) < float(water_level_hu) + 24.0:
                continue
            if not (
                cliff_contact_fn(field, px, py, dry_low, dry_span)
                and cliff_contact_fn(field, mx, my, dry_low, dry_span)
            ):
                continue
            if min(_local_slope(px, py), _local_slope(mx, my)) < 22.0:
                continue
            if not (_free_rock(px, py, c_rad, "cliff_rock") and _free_rock(mx, my, c_rad, "cliff_rock")):
                continue
            gx_c = (sample_z(min(px + 112.0, half_w), py) - sample_z(max(px - 112.0, -half_w), py)) / 224.0
            gy_c = (sample_z(px, min(py + 112.0, half_h)) - sample_z(px, max(py - 112.0, -half_h))) / 224.0
            yaw = (
                (math.degrees(math.atan2(-gy_c, -gx_c)) + float(rng.uniform(-24.0, 24.0))) % 360.0
                if hypot(gx_c, gy_c) > 1e-4
                else float(rng.random() * 360.0)
            )
            myaw = (180.0 - yaw) % 360.0 if is_coast else (yaw + 180.0) % 360.0
            var = int(rng.integers(0, 1 << 16))
            z_off = -float(rng.uniform(8.0, 22.0))
            pool_pairs.append(
                (
                    placement_cls("cliff_rock", var, px, py, yaw, "cliff", z_offset_hu=z_off),
                    placement_cls("cliff_rock", var, mx, my, myaw, "cliff", z_offset_hu=z_off),
                )
            )
            _claim_rock(px, py, c_rad, "cliff_rock")
            _claim_rock(mx, my, c_rad, "cliff_rock")
            c_made += 1

    # 2. Steep wall-foot & talus boulders (rock_large & rock_medium) — never flat green meadows.
    talus_mask = (
        (wall_prox | (slope_grid >= 15.0))
        & (slope_grid >= 9.0)
        & (slope_grid <= 32.0)
        & (vals >= dry_low + 0.015 * dry_span)
        & (vals <= dry_low + 0.42 * dry_span)
        & pad_ok
        & route_ok_boulder
    )
    if dry_mask is not None:
        talus_mask &= dry_mask
    talus_mask &= talus_mask[:, ::-1] if is_coast else talus_mask[::-1, ::-1]
    talus_cells = np.argwhere(talus_mask)
    if len(talus_cells) > 0:
        for idx in rng.permutation(len(talus_cells)):
            if len(pool_pairs) >= max_pairs:
                break
            r, c = talus_cells[int(idx)]
            px = -half_w + (c + float(rng.random()) - 0.5) * cell_w
            py = -half_h + (r + float(rng.random()) - 0.5) * cell_h
            mx, my = -px, mirror_y * py
            kind_id = "rock_large" if (len(pool_pairs) % 3 == 0) else "rock_medium"
            rk = kinds[kind_id]
            r_edge = edge_margin_fn(rk)
            if abs(px) > half_w - r_edge or abs(py) > half_h - r_edge:
                continue
            if hypot(px - mx, py - my) < 2.0 * float(rk.footprint_radius_hu):
                continue
            if water_level_hu is not None and min(sample_z(px, py), sample_z(mx, my)) < float(water_level_hu) + 24.0:
                continue
            s1, s2 = _local_slope(px, py), _local_slope(mx, my)
            if min(s1, s2) < 8.5 or max(s1, s2) > float(rk.max_slope_degrees):
                continue
            rad = float(rk.footprint_radius_hu) * (0.62 if kind_id == "rock_large" else 0.70)
            if not (_free_rock(px, py, rad, kind_id) and _free_rock(mx, my, rad, kind_id)):
                continue
            yaw = float(rng.random() * 360.0)
            myaw = (180.0 - yaw) % 360.0 if is_coast else (yaw + 180.0) % 360.0
            var = int(rng.integers(0, 1 << 16))
            z_off = -float(rng.uniform(14.0, 32.0)) if kind_id == "rock_large" else -float(rng.uniform(6.0, 16.0))
            pool_pairs.append(
                (
                    placement_cls(kind_id, var, px, py, yaw, "talus", z_offset_hu=z_off),
                    placement_cls(kind_id, var, mx, my, myaw, "talus", z_offset_hu=z_off),
                )
            )
            _claim_rock(px, py, rad, kind_id)
            _claim_rock(mx, my, rad, kind_id)

    if not pool_pairs:
        return []

    # Rank deterministically by coherent wood/jitter field so upward scaling is strictly nested.
    cols_m1, rows_m1 = max(cols - 1, 1), max(rows - 1, 1)

    def _pair_rank(pair_idx: int) -> float:
        p = pool_pairs[pair_idx][0]
        c_i = min(max(int(round((p.x / field.world_width_hu + 0.5) * cols_m1)), 0), cols_m1)
        r_i = min(max(int(round((p.y / field.world_height_hu + 0.5) * rows_m1)), 0), rows_m1)
        return float(woods[r_i, c_i]) + 0.04 * _jitter(float(p.x), float(p.y))

    ordered = sorted(range(len(pool_pairs)), key=lambda i: (-_pair_rank(i), i))
    total = len(ordered)
    out: list = []
    if mult_field is None or not mult_field.has_overrides("rock"):
        wanted_pairs = min(max_add // 2, int(round(keep_share * total)))
        for pair_idx in ordered[:wanted_pairs]:
            a, b = pool_pairs[pair_idx]
            out.append(a)
            out.append(b)
        return out

    # With local route/junction rock multipliers, evaluate each placement's effective rock amount.
    for pos, pair_idx in enumerate(ordered):
        if len(out) >= max_add:
            break
        percentile = (pos + 0.5) / total
        for prop in pool_pairs[pair_idx]:
            if len(out) >= max_add:
                break
            local_m = mult_field.multiplier_at_family(float(prop.x), float(prop.y), "rock")
            local_share = extra_rock_keep_fraction(effective_rock_amount * local_m)
            if local_m > 1e-6 and percentile < local_share:
                out.append(prop)
    return out


def boost_local_route_props(
    state: ProjectState,
    field: HeightField,
    placed: list,
    mult_field: LocalPropMultiplierField,
    *,
    amounts: dict[str, float],
    seed_offset: int,
    free: Callable[[float, float, float, bool, str], bool],
    unoccupied: Callable[[float, float, float, bool, str], bool],
    claim: Callable[[float, float, float, str], None],
    kinds: dict[str, object],
    pad_all: np.ndarray,
    other_pad_all: np.ndarray,
    base_dist_all: np.ndarray,
    route_edge_all: np.ndarray,
    centre_distance: np.ndarray | None,
    slope_grid: np.ndarray,
    tree_ground: np.ndarray,
    woods: np.ndarray,
    sample_z: Callable[[float, float], float],
    edge_margin_fn: Callable[[object], float],
    placement_cls: type,
    field_low: float,
    field_span: float,
    max_props: int,
    water_level_hu: float | None = None,
) -> None:
    """Add deterministic extra props around routes/junctions whose local multiplier exceeds 1.0."""

    if len(placed) + 2 > max_props:
        return
    rows, cols = field.grid_height, field.grid_width
    cell_w = field.world_width_hu / max(cols - 1, 1)
    cell_h = field.world_height_hu / max(rows - 1, 1)
    half_w = field.world_width_hu / 2.0
    half_h = field.world_height_hu / 2.0
    vals = np.asarray(field.values, dtype=np.float64)
    is_coast = state.terrain_settings.style is TerrainStyle.COAST
    mirror_y = 1.0 if is_coast else -1.0
    dry_low = max(field_low, float(water_level_hu)) if water_level_hu is not None else field_low
    dry_span = max(1.0, (field_low + field_span) - dry_low) if water_level_hu is not None else field_span
    dry_mask = (vals >= float(water_level_hu) + 24.0) if water_level_hu is not None else None
    rng = _rng(int(state.seed) + int(seed_offset) * 7919, 983)
    hypot = math.hypot

    def _local_slope(px: float, py: float) -> float:
        s_step = 112.0
        gx = (sample_z(min(px + s_step, half_w), py) - sample_z(max(px - s_step, -half_w), py)) / (2.0 * s_step)
        gy = (sample_z(px, min(py + s_step, half_h)) - sample_z(px, max(py - s_step, -half_h))) / (2.0 * s_step)
        return math.degrees(math.atan(math.hypot(gx, gy)))

    for family, kind_cycle, base_key in (
        ("tree", ("tree", "tree_small", "tree_small"), "tree"),
        ("rock", ("rock_large", "rock_medium", "rock_medium"), "rock_large"),
        ("bush", ("bush",), "bush"),
    ):
        if not mult_field.has_boost(family) or float(amounts.get(base_key, 0.0)) <= 0.0:
            continue
        if len(placed) >= max_props:
            break
        m_grid = mult_field.multiplier_grid(field, family)
        boosted = m_grid > 1.0 + 1e-6
        if not boosted.any():
            continue

        if family == "tree":
            eligible = (
                boosted
                & tree_ground
                & (slope_grid <= 24.0)
                & (pad_all >= 384.0)
                & (base_dist_all >= 1700.0)
                & (route_edge_all >= 320.0)
            )
        elif family == "rock":
            eligible = (
                boosted
                & (slope_grid >= 8.5)
                & (slope_grid <= 32.0)
                & (pad_all >= 384.0)
                & (base_dist_all >= 1700.0)
                & (route_edge_all >= 320.0 + 64.0)
            )
            if dry_span > 1.0:
                eligible &= vals <= dry_low + 0.50 * dry_span
            if dry_mask is not None:
                eligible &= dry_mask
        else:
            # Keep boosted bushes strictly off drivable roadways (including cell-jitter margin) and above water.
            jitter_margin = 0.5 * hypot(cell_w, cell_h)
            eligible = (
                boosted
                & (slope_grid <= 26.0)
                & (other_pad_all >= 384.0)
                & (base_dist_all >= 1700.0)
                & (route_edge_all >= 24.0 + jitter_margin)
            )
            if centre_distance is not None:
                eligible &= centre_distance >= 320.0 + jitter_margin
            if dry_mask is not None:
                eligible &= dry_mask

        max_pool = LOCAL_BOOST_MAX_BUSH_PAIRS if family == "bush" else LOCAL_BOOST_MAX_PAIRS_PER_FAMILY

        # Symmetric pairs first so symmetric route/junction boosts produce exact symmetric props.
        sym_mask = eligible & (eligible[:, ::-1] if is_coast else eligible[::-1, ::-1])
        asym_mask = eligible & ~sym_mask

        sym_cells = np.argwhere(sym_mask)
        if len(sym_cells) > 0:
            pair_pool: list[tuple[object, object, float]] = []
            for idx in rng.permutation(len(sym_cells)):
                if len(pair_pool) >= max_pool:
                    break
                r, c = sym_cells[int(idx)]
                px = -half_w + (c + float(rng.random()) - 0.5) * cell_w
                py = -half_h + (r + float(rng.random()) - 0.5) * cell_h
                mx, my = -px, mirror_y * py
                kind_id = kind_cycle[len(pair_pool) % len(kind_cycle)]
                k = kinds[kind_id]
                e_m = edge_margin_fn(k)
                if abs(px) > half_w - e_m or abs(py) > half_h - e_m:
                    continue
                if hypot(px - mx, py - my) < 2.0 * float(k.footprint_radius_hu):
                    continue
                if water_level_hu is not None and min(sample_z(px, py), sample_z(mx, my)) < float(water_level_hu) + 24.0:
                    continue
                s1, s2 = _local_slope(px, py), _local_slope(mx, my)
                if max(s1, s2) > float(k.max_slope_degrees):
                    continue
                if family == "rock" and min(s1, s2) < 8.5:
                    continue
                rad = (0.58 * float(k.footprint_radius_hu)) if k.collides else LOCAL_BOOST_BUSH_RADIUS_HU
                check = free if family == "tree" else unoccupied
                if not (check(px, py, rad, k.collides, kind_id) and check(mx, my, rad, k.collides, kind_id)):
                    continue
                m_here = min(
                    mult_field.multiplier_at_family(px, py, family),
                    mult_field.multiplier_at_family(mx, my, family),
                )
                if m_here <= 1.0 + 1e-6:
                    continue
                yaw = float(rng.random() * 360.0)
                myaw = (180.0 - yaw) % 360.0 if is_coast else (yaw + 180.0) % 360.0
                var = int(rng.integers(0, 1 << 16))
                z_off = -12.0 if family == "rock" else 0.0
                pair_pool.append(
                    (
                        placement_cls(kind_id, var, px, py, yaw, "cover", z_offset_hu=z_off),
                        placement_cls(kind_id, var, mx, my, myaw, "cover", z_offset_hu=z_off),
                        m_here,
                    )
                )
            if pair_pool:
                cols_m1, rows_m1 = max(cols - 1, 1), max(rows - 1, 1)

                def _rank_sym(i: int) -> float:
                    p = pair_pool[i][0]
                    ci = min(max(int(round((p.x / field.world_width_hu + 0.5) * cols_m1)), 0), cols_m1)
                    ri = min(max(int(round((p.y / field.world_height_hu + 0.5) * rows_m1)), 0), rows_m1)
                    return float(woods[ri, ci]) + 0.04 * _jitter(float(p.x), float(p.y))

                ordered = sorted(range(len(pair_pool)), key=lambda i: (-_rank_sym(i), i))
                total = len(ordered)
                for pos, idx_p in enumerate(ordered):
                    if len(placed) + 2 > max_props:
                        break
                    a, b, m_here = pair_pool[idx_p]
                    frac = 1.0 - (0.55 ** max(0.0, m_here - 1.0))
                    if (pos + 0.5) / total < frac:
                        k = kinds[a.kind_id]
                        rad = (0.58 * float(k.footprint_radius_hu)) if k.collides else LOCAL_BOOST_BUSH_RADIUS_HU
                        if unoccupied(a.x, a.y, rad, k.collides, a.kind_id) and unoccupied(
                            b.x, b.y, rad, k.collides, b.kind_id
                        ):
                            placed.append(a)
                            placed.append(b)
                            claim(a.x, a.y, rad, a.kind_id)
                            claim(b.x, b.y, rad, b.kind_id)

        # Asymmetric single-route / single-junction boost cells (symmetry OFF edits).
        asym_cells = np.argwhere(asym_mask)
        if len(asym_cells) > 0 and len(placed) < max_props:
            rng_asym = _rng(int(state.seed) + int(seed_offset) * 7919, 989)
            single_pool: list[tuple[object, float]] = []
            for idx in rng_asym.permutation(len(asym_cells)):
                if len(single_pool) >= max_pool:
                    break
                r, c = asym_cells[int(idx)]
                px = -half_w + (c + float(rng_asym.random()) - 0.5) * cell_w
                py = -half_h + (r + float(rng_asym.random()) - 0.5) * cell_h
                kind_id = kind_cycle[len(single_pool) % len(kind_cycle)]
                k = kinds[kind_id]
                e_m = edge_margin_fn(k)
                if abs(px) > half_w - e_m or abs(py) > half_h - e_m:
                    continue
                if water_level_hu is not None and sample_z(px, py) < float(water_level_hu) + 24.0:
                    continue
                s1 = _local_slope(px, py)
                if s1 > float(k.max_slope_degrees) or (family == "rock" and s1 < 8.5):
                    continue
                rad = (0.58 * float(k.footprint_radius_hu)) if k.collides else LOCAL_BOOST_BUSH_RADIUS_HU
                check = free if family == "tree" else unoccupied
                if not check(px, py, rad, k.collides, kind_id):
                    continue
                m_here = mult_field.multiplier_at_family(px, py, family)
                if m_here <= 1.0 + 1e-6:
                    continue
                yaw = float(rng_asym.random() * 360.0)
                var = int(rng_asym.integers(0, 1 << 16))
                z_off = -12.0 if family == "rock" else 0.0
                single_pool.append((placement_cls(kind_id, var, px, py, yaw, "cover", z_offset_hu=z_off), m_here))
            if single_pool:
                cols_m1, rows_m1 = max(cols - 1, 1), max(rows - 1, 1)

                def _rank_single(i: int) -> float:
                    p = single_pool[i][0]
                    ci = min(max(int(round((p.x / field.world_width_hu + 0.5) * cols_m1)), 0), cols_m1)
                    ri = min(max(int(round((p.y / field.world_height_hu + 0.5) * rows_m1)), 0), rows_m1)
                    return float(woods[ri, ci]) + 0.04 * _jitter(float(p.x), float(p.y))

                ordered = sorted(range(len(single_pool)), key=lambda i: (-_rank_single(i), i))
                total = len(ordered)
                for pos, idx_s in enumerate(ordered):
                    if len(placed) >= max_props:
                        break
                    p, m_here = single_pool[idx_s]
                    frac = 1.0 - (0.55 ** max(0.0, m_here - 1.0))
                    if (pos + 0.5) / total < frac:
                        k = kinds[p.kind_id]
                        rad = (0.58 * float(k.footprint_radius_hu)) if k.collides else LOCAL_BOOST_BUSH_RADIUS_HU
                        if unoccupied(p.x, p.y, rad, k.collides, p.kind_id):
                            placed.append(p)
                            claim(p.x, p.y, rad, p.kind_id)


__all__ = [
    "EXTRA_ROCK_DECAY",
    "EXTRA_ROCK_POOL_MAX_PAIRS",
    "JUNCTION_PROP_CORE_BAND_HU",
    "JUNCTION_PROP_FEATHER_HU",
    "LocalPropMultiplierField",
    "ROUTE_PROP_CORE_BAND_HU",
    "ROUTE_PROP_FEATHER_HU",
    "boost_local_route_props",
    "extra_rock_dressing",
    "extra_rock_keep_fraction",
    "has_local_prop_multipliers",
    "kind_to_prop_family",
    "thin_placements_with_local_multipliers",
]
