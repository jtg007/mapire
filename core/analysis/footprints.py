"""Do the team's Vehicle Factory and Barracks fit, rotated, on flat ground, with a straight exit? (D-132)

For every base (search radius ``BASE_SEARCH_RADIUS_HU``) and every build plot (its own radius) the team's
buildings are placed one after another as rotated rectangles (``ANGLE_STEP_DEGREES``) on the flat-cell mask of
``build_areas`` (all four corners <= ``DEFAULT_BUILD_SLOPE_DEGREES``); a placed building blocks its rectangle
for the next one.  Placements closest to the anchor win; the factory's best position per angle is tried in turn
until the barracks fits too.  From the factory a straight lane (``EXIT_WIDTH_HU``)
runs to the nearest point of the drawn tracks; its steepest grade and cross slope are reported.

Measured: the collision hulls of the four models in the client VPKs (``tools/measure_model_bounds.py``).
Hypotheses (AGENTS 5.3): the 3 deg build slope, the clearance around a hull, the exclusion disc around the base
centre for the starter buildings (D-100 envelope), the exit lane width.  Measurement only: no placement is
written anywhere and no building-fit or driving claim is made beyond these numbers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np

from ..layout import Faction
from ..project_state import ProjectState
from ..terrain.heightfield import HeightField
from ..track_geometry import track_polylines
from .build_areas import BASE_SEARCH_RADIUS_HU, DEFAULT_BUILD_SLOPE_DEGREES
from .terrain_analyzer import _slope_field

# Collision hulls (x by y, HU) of models/<faction>/buildings/...mdl in the Empires 2.39 client VPKs.
HULLS_HU: dict[str, tuple[tuple[str, float, float], ...]] = {
    "BE": (("vehicle_factory", 1948.0, 1229.0), ("barracks", 1120.0, 756.0)),
    "NF": (("vehicle_factory", 1334.0, 1656.0), ("barracks", 992.0, 714.0)),
}
CLEARANCE_HU = 64.0  # hypothesis: free margin on every side of a hull
STARTER_EXCLUSION_HU = 1280.0  # hypothesis: D-100 starter envelope around the base centre
ANGLE_STEP_DEGREES = 15.0
EXIT_WIDTH_HU = 384.0  # hypothesis: one drawn track width


@dataclass(frozen=True)
class FootprintFit:
    anchor: str  # "base-BE", a plot id, ...
    faction: str
    building: str
    length_hu: float
    width_hu: float
    fits: bool
    angle_degrees: float | None = None
    centre_x_hu: float | None = None
    centre_y_hu: float | None = None
    centre_distance_hu: float | None = None
    exit_length_hu: float | None = None  # factory only: rectangle edge to the nearest track point
    exit_max_grade_degrees: float | None = None
    exit_max_cross_slope_degrees: float | None = None


@dataclass(frozen=True)
class FootprintReport:
    fits: tuple[FootprintFit, ...]

    def anchor_fits(self, anchor: str) -> tuple[FootprintFit, ...]:
        return tuple(item for item in self.fits if item.anchor == anchor)

    @property
    def all_fit(self) -> bool:
        return all(item.fits for item in self.fits)


def _flat_sampler(field: HeightField, max_slope_degrees: float):
    sample = _slope_field(field).angle_degrees <= max_slope_degrees
    cells = sample[:-1, :-1] & sample[1:, :-1] & sample[:-1, 1:] & sample[1:, 1:]
    world_w = field.world_width_hu
    world_h = field.world_height_hu
    half_w = world_w / 2.0
    half_h = world_h / 2.0
    scale_x = field.grid_width - 1
    scale_y = field.grid_height - 1
    n_rows, n_cols = cells.shape

    def flat(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        gx = (xs + half_w) / world_w * scale_x
        gy = (ys + half_h) / world_h * scale_y
        np.floor(gx, out=gx)
        np.floor(gy, out=gy)
        col = gx.astype(np.intp)
        row = gy.astype(np.intp)
        if col.size > 0 and int(col.min()) >= 0 and int(col.max()) < n_cols and int(row.min()) >= 0 and int(row.max()) < n_rows:
            return cells[row, col]
        inside = (col >= 0) & (col < n_cols) & (row >= 0) & (row < n_rows)
        out = np.zeros(xs.shape, dtype=bool)
        out[inside] = cells[row[inside], col[inside]]
        return out

    return flat


def _candidates(flat, blocked, x0: float, y0: float, radius: float, length: float, width: float, pitch: float):
    """Closest placement per angle of a rotated ``length`` x ``width`` rectangle whose centre lies within
    ``radius``, nearest first: (distance, angle, centre x, centre y)."""

    found = []
    half_extent = radius + math.hypot(length, width) / 2.0
    count = int(math.ceil(half_extent / pitch))
    offsets = np.arange(-count, count + 1) * pitch
    u, v = np.meshgrid(offsets, offsets)
    cells_l = max(1, int(math.ceil(length / pitch)))
    cells_w = max(1, int(math.ceil(width / pitch)))
    for step in range(int(round(180.0 / ANGLE_STEP_DEGREES))):
        angle = math.radians(step * ANGLE_STEP_DEGREES)
        cos, sin = math.cos(angle), math.sin(angle)
        xs, ys = x0 + u * cos - v * sin, y0 + u * sin + v * cos
        ok = flat(xs, ys) & ~blocked(xs, ys)
        integral = np.pad(ok.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        n = ok.shape[0]
        # Window [r, r + cells_w) x [c, c + cells_l): u along the length, v along the width.
        rows = n - cells_w + 1
        cols = n - cells_l + 1
        if rows <= 0 or cols <= 0:
            continue
        total = (
            integral[cells_w:cells_w + rows, cells_l:cells_l + cols]
            - integral[0:rows, cells_l:cells_l + cols]
            - integral[cells_w:cells_w + rows, 0:cols]
            + integral[0:rows, 0:cols]
        )
        full = total == cells_w * cells_l
        if not full.any():
            continue
        rr, cc = np.nonzero(full)
        cu = offsets[cc] + (cells_l - 1) * pitch / 2.0
        cv = offsets[rr] + (cells_w - 1) * pitch / 2.0
        distance = np.hypot(cu, cv)
        within = distance <= radius
        if not within.any():
            continue
        index = int(np.argmin(np.where(within, distance, np.inf)))
        found.append((float(distance[index]), step * ANGLE_STEP_DEGREES,
                      x0 + cu[index] * cos - cv[index] * sin, y0 + cu[index] * sin + cv[index] * cos))
    return sorted(found)


def _near_track(xs: np.ndarray, ys: np.ndarray, segments, distance_hu: float) -> np.ndarray:
    """Samples closer than ``distance_hu`` to a drawn track: nobody builds on the road."""

    out = np.zeros(xs.shape, dtype=bool)
    if xs.size == 0 or not segments:
        return out
    x_min = float(xs.min())
    x_max = float(xs.max())
    y_min = float(ys.min())
    y_max = float(ys.max())
    for (ax, ay), (bx, by) in segments:
        if (min(ax, bx) - distance_hu > x_max or max(ax, bx) + distance_hu < x_min
                or min(ay, by) - distance_hu > y_max or max(ay, by) + distance_hu < y_min):
            continue
        dx, dy = bx - ax, by - ay
        length_sq = dx * dx + dy * dy
        if length_sq <= 0.0:
            continue
        t = np.clip(((xs - ax) * dx + (ys - ay) * dy) / length_sq, 0.0, 1.0)
        out |= np.hypot(xs - ax - t * dx, ys - ay - t * dy) < distance_hu
    return out


def _inside_rectangle(xs, ys, cx, cy, angle_degrees, length, width):
    a = math.radians(angle_degrees)
    du, dv = xs - cx, ys - cy
    along = du * math.cos(a) + dv * math.sin(a)
    across = -du * math.sin(a) + dv * math.cos(a)
    return (np.abs(along) <= length / 2.0) & (np.abs(across) <= width / 2.0)


def _exit_lane(field: HeightField, lines, cx, cy, angle_degrees, length, width):
    best = None
    for line in lines:
        for (ax, ay), (bx, by) in zip(line, line[1:]):
            dx, dy = bx - ax, by - ay
            length_sq = dx * dx + dy * dy
            t = 0.0 if length_sq == 0.0 else max(0.0, min(1.0, ((cx - ax) * dx + (cy - ay) * dy) / length_sq))
            px, py = ax + t * dx, ay + t * dy
            d = math.hypot(px - cx, py - cy)
            if best is None or d < best[0]:
                best = (d, px, py)
    if best is None:
        return None
    total, tx, ty = best
    if total <= 0.0:
        return 0.0, 0.0, 0.0
    ux, uy = (tx - cx) / total, (ty - cy) / total
    nx, ny = -uy, ux
    # Leave the rectangle: distance from its centre to its edge along (ux, uy).
    a = math.radians(angle_degrees)
    along = abs(ux * math.cos(a) + uy * math.sin(a))
    across = abs(-ux * math.sin(a) + uy * math.cos(a))
    edge = min(length / 2.0 / along if along > 1e-9 else math.inf, width / 2.0 / across if across > 1e-9 else math.inf)
    start = min(edge, total)
    half_w, half_h = field.world_width_hu / 2.0, field.world_height_hu / 2.0

    def h(x, y):
        return field.sample_world(min(max(x, -half_w), half_w), min(max(y, -half_h), half_h))

    grade = cross = 0.0
    step = 64.0
    s = start
    while s < total:
        x, y = cx + ux * s, cy + uy * s
        ahead = h(x + ux * step / 2.0, y + uy * step / 2.0) - h(x - ux * step / 2.0, y - uy * step / 2.0)
        side = h(x + nx * EXIT_WIDTH_HU / 2.0, y + ny * EXIT_WIDTH_HU / 2.0) - h(x - nx * EXIT_WIDTH_HU / 2.0, y - ny * EXIT_WIDTH_HU / 2.0)
        grade = max(grade, math.degrees(math.atan(abs(ahead) / step)))
        cross = max(cross, math.degrees(math.atan(abs(side) / EXIT_WIDTH_HU)))
        s += step
    return max(total - start, 0.0), grade, cross


def solid_prop_obstacles(state: ProjectState, field: HeightField) -> tuple[tuple[float, float, float], ...]:
    """Discs of the solid decoration props the export places (default prop settings, D-117/D-133)."""

    from ..props import PROP_KINDS, all_prop_placements

    kinds = {kind.kind_id: kind for kind in PROP_KINDS}
    return tuple(
        (p.x, p.y, kinds[p.kind_id].footprint_radius_hu)
        for p in all_prop_placements(state, field)
        if kinds[p.kind_id].collides
    )


_PreparedSegment = tuple[float, float, float, float, float, float, float]
_AnchorSpec = tuple[str, str, float, float, float, tuple[float, float, float] | None]


def _prepare_segments(lines) -> tuple[_PreparedSegment, ...]:
    prepared: list[_PreparedSegment] = []
    for line in lines:
        for (ax, ay), (bx, by) in zip(line, line[1:]):
            dx, dy = bx - ax, by - ay
            length_sq = dx * dx + dy * dy
            if length_sq > 0.0:
                prepared.append((ax, ay, bx, by, dx, dy, length_sq))
    return tuple(prepared)


@dataclass(frozen=True)
class _BuildingGrid:
    """Precomputed rotated sample grids and static feasibility masks for one (anchor, building, angle_step)."""

    x0: float
    y0: float
    radius: float
    radius_reach: float
    pitch: float
    count: int
    n: int
    max_grid_r: float
    cells_l: int
    cells_w: int
    rows: int
    cols: int
    area: int
    cu_axis: np.ndarray
    cv_axis: np.ndarray
    dist_grid: np.ndarray
    within_grid: np.ndarray
    angles_deg: tuple[float, ...]
    cos_sin: tuple[tuple[float, float], ...]
    xs_list: tuple[np.ndarray, ...]
    ys_list: tuple[np.ndarray, ...]
    base_ok: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class _AnchorBaseGrid:
    """Shared rotated sample grid and static flat/exclusion/track mask for one anchor at its largest extent."""

    count: int
    n: int
    offsets: np.ndarray
    angles_deg: tuple[float, ...]
    cos_sin: tuple[tuple[float, float], ...]
    xs_list: tuple[np.ndarray, ...]
    ys_list: tuple[np.ndarray, ...]
    base_ok: tuple[np.ndarray, ...]


def _build_anchor_base_grid(
    flat,
    segments: tuple[_PreparedSegment, ...],
    x0: float,
    y0: float,
    exclusion: tuple[float, float, float] | None,
    count: int,
    pitch: float,
    angle_step_degrees: float,
) -> _AnchorBaseGrid:
    n = 2 * count + 1
    offsets = np.arange(-count, count + 1) * pitch
    max_grid_r = count * pitch * math.sqrt(2.0)
    track_dist = EXIT_WIDTH_HU / 2.0 + CLEARANCE_HU
    seg_reach = max_grid_r + track_dist + 1.0
    x_lo, x_hi = x0 - seg_reach, x0 + seg_reach
    y_lo, y_hi = y0 - seg_reach, y0 + seg_reach
    local_segments = tuple(
        seg for seg in segments
        if not (max(seg[0], seg[2]) < x_lo or min(seg[0], seg[2]) > x_hi
                or max(seg[1], seg[3]) < y_lo or min(seg[1], seg[3]) > y_hi)
    )

    num_steps = int(round(180.0 / angle_step_degrees))
    angles_deg: list[float] = []
    cos_sin: list[tuple[float, float]] = []
    xs_list: list[np.ndarray] = []
    ys_list: list[np.ndarray] = []
    base_ok: list[np.ndarray] = []
    floor = math.floor
    ceil = math.ceil

    for step in range(num_steps):
        deg = step * angle_step_degrees
        angle = math.radians(deg)
        cos, sin = math.cos(angle), math.sin(angle)
        u_cos = offsets * cos
        v_sin = offsets * sin
        xs = (x0 + u_cos[None, :]) - v_sin[:, None]
        ys = (y0 + v_sin[None, :]) + u_cos[:, None]
        ok = flat(xs, ys)

        if exclusion is not None and ok.any():
            ex, ey, er = exclusion
            edx, edy = ex - x0, ey - y0
            eu = edx * cos + edy * sin
            ev = -edx * sin + edy * cos
            pad = er + 1.0
            c0 = max(0, floor((eu - pad) / pitch) + count)
            c1 = min(n, ceil((eu + pad) / pitch) + count + 1)
            r0 = max(0, floor((ev - pad) / pitch) + count)
            r1 = min(n, ceil((ev + pad) / pitch) + count + 1)
            if c0 < c1 and r0 < r1:
                sub_ok = ok[r0:r1, c0:c1]
                if sub_ok.any():
                    sub_ok &= ~(np.hypot(xs[r0:r1, c0:c1] - ex, ys[r0:r1, c0:c1] - ey) < er)

        if local_segments and ok.any():
            seg_pad = track_dist + 1.0
            for ax, ay, bx, by, dx, dy, length_sq in local_segments:
                adx, ady = ax - x0, ay - y0
                bdx, bdy = bx - x0, by - y0
                au = adx * cos + ady * sin
                av = -adx * sin + ady * cos
                bu = bdx * cos + bdy * sin
                bv = -bdx * sin + bdy * cos
                u_min, u_max = (au, bu) if au <= bu else (bu, au)
                v_min, v_max = (av, bv) if av <= bv else (bv, av)
                c0 = max(0, floor((u_min - seg_pad) / pitch) + count)
                c1 = min(n, ceil((u_max + seg_pad) / pitch) + count + 1)
                r0 = max(0, floor((v_min - seg_pad) / pitch) + count)
                r1 = min(n, ceil((v_max + seg_pad) / pitch) + count + 1)
                if c0 < c1 and r0 < r1:
                    sub_ok = ok[r0:r1, c0:c1]
                    if sub_ok.any():
                        sxs = xs[r0:r1, c0:c1]
                        sys = ys[r0:r1, c0:c1]
                        t = np.minimum(np.maximum(((sxs - ax) * dx + (sys - ay) * dy) / length_sq, 0.0), 1.0)
                        sub_ok &= ~(np.hypot(sxs - ax - t * dx, sys - ay - t * dy) < track_dist)

        angles_deg.append(deg)
        cos_sin.append((cos, sin))
        xs_list.append(xs)
        ys_list.append(ys)
        base_ok.append(ok)

    return _AnchorBaseGrid(
        count=count,
        n=n,
        offsets=offsets,
        angles_deg=tuple(angles_deg),
        cos_sin=tuple(cos_sin),
        xs_list=tuple(xs_list),
        ys_list=tuple(ys_list),
        base_ok=tuple(base_ok),
    )


def _slice_building_grid(
    anchor_grid: _AnchorBaseGrid,
    x0: float,
    y0: float,
    radius: float,
    length: float,
    width: float,
    pitch: float,
) -> _BuildingGrid:
    half_extent = radius + math.hypot(length, width) / 2.0
    count = int(math.ceil(half_extent / pitch))
    n = 2 * count + 1
    d = anchor_grid.count - count
    if d == 0:
        offsets = anchor_grid.offsets
        xs_list = anchor_grid.xs_list
        ys_list = anchor_grid.ys_list
        base_ok = anchor_grid.base_ok
    else:
        hi = anchor_grid.n - d
        offsets = anchor_grid.offsets[d:hi]
        xs_list = tuple(arr[d:hi, d:hi] for arr in anchor_grid.xs_list)
        ys_list = tuple(arr[d:hi, d:hi] for arr in anchor_grid.ys_list)
        base_ok = tuple(arr[d:hi, d:hi] for arr in anchor_grid.base_ok)

    cells_l = max(1, int(math.ceil(length / pitch)))
    cells_w = max(1, int(math.ceil(width / pitch)))
    rows = n - cells_w + 1
    cols = n - cells_l + 1
    area = cells_w * cells_l
    if rows > 0 and cols > 0:
        cu_axis = offsets[:cols] + (cells_l - 1) * pitch / 2.0
        cv_axis = offsets[:rows] + (cells_w - 1) * pitch / 2.0
        dist_grid = np.hypot(cu_axis[None, :], cv_axis[:, None])
        within_grid = dist_grid <= radius
    else:
        cu_axis = np.empty(0, dtype=np.float64)
        cv_axis = np.empty(0, dtype=np.float64)
        dist_grid = np.empty((0, 0), dtype=np.float64)
        within_grid = np.empty((0, 0), dtype=bool)

    return _BuildingGrid(
        x0=x0,
        y0=y0,
        radius=radius,
        radius_reach=radius + 2500.0,
        pitch=pitch,
        count=count,
        n=n,
        max_grid_r=count * pitch * math.sqrt(2.0),
        cells_l=cells_l,
        cells_w=cells_w,
        rows=rows,
        cols=cols,
        area=area,
        cu_axis=cu_axis,
        cv_axis=cv_axis,
        dist_grid=dist_grid,
        within_grid=within_grid,
        angles_deg=anchor_grid.angles_deg,
        cos_sin=anchor_grid.cos_sin,
        xs_list=xs_list,
        ys_list=ys_list,
        base_ok=base_ok,
    )


def _apply_disc_obstacles(
    grid: _BuildingGrid,
    masks: list[np.ndarray],
    obstacles: Sequence[tuple[float, float, float]],
) -> None:
    if not obstacles:
        return
    x0, y0 = grid.x0, grid.y0
    radius_reach = grid.radius_reach
    max_grid_r = grid.max_grid_r
    pitch = grid.pitch
    count = grid.count
    n = grid.n
    hypot = math.hypot
    floor = math.floor
    ceil = math.ceil

    filtered: list[tuple[float, float, float, float, float]] = []
    for ox, oy, obs_r in obstacles:
        dx0 = ox - x0
        dy0 = oy - y0
        if abs(dx0) <= radius_reach + obs_r and abs(dy0) <= radius_reach + obs_r:
            eff_r = obs_r + CLEARANCE_HU
            if hypot(dx0, dy0) <= max_grid_r + eff_r + 1.0:
                filtered.append((ox, oy, dx0, dy0, eff_r))
    if not filtered:
        return

    for k, ok in enumerate(masks):
        if not ok.any():
            continue
        cos, sin = grid.cos_sin[k]
        xs = grid.xs_list[k]
        ys = grid.ys_list[k]
        for ox, oy, dx0, dy0, eff_r in filtered:
            ou = dx0 * cos + dy0 * sin
            ov = -dx0 * sin + dy0 * cos
            pad = eff_r + 1.0
            c0 = max(0, floor((ou - pad) / pitch) + count)
            c1 = min(n, ceil((ou + pad) / pitch) + count + 1)
            r0 = max(0, floor((ov - pad) / pitch) + count)
            r1 = min(n, ceil((ov + pad) / pitch) + count + 1)
            if c0 < c1 and r0 < r1:
                sub_ok = ok[r0:r1, c0:c1]
                if sub_ok.any():
                    sub_ok &= ~(np.hypot(xs[r0:r1, c0:c1] - ox, ys[r0:r1, c0:c1] - oy) < eff_r)


def _apply_placed_rectangles(
    grid: _BuildingGrid,
    base_masks: Sequence[np.ndarray],
    placed: Sequence[tuple[float, float, float, float, float]],
) -> Sequence[np.ndarray]:
    if not placed:
        return base_masks
    x0, y0 = grid.x0, grid.y0
    pitch = grid.pitch
    count = grid.count
    n = grid.n
    floor = math.floor
    ceil = math.ceil
    rect_specs = [
        (cx, cy, cx - x0, cy - y0, ang, ln, wd, math.hypot(ln, wd) / 2.0 + 1.0)
        for cx, cy, ang, ln, wd in placed
    ]
    out: list[np.ndarray] = []
    for k, src_ok in enumerate(base_masks):
        ok = src_ok.copy()
        if ok.any():
            cos, sin = grid.cos_sin[k]
            xs = grid.xs_list[k]
            ys = grid.ys_list[k]
            for cx, cy, dx0, dy0, ang, ln, wd, pad in rect_specs:
                ru = dx0 * cos + dy0 * sin
                rv = -dx0 * sin + dy0 * cos
                c0 = max(0, floor((ru - pad) / pitch) + count)
                c1 = min(n, ceil((ru + pad) / pitch) + count + 1)
                r0 = max(0, floor((rv - pad) / pitch) + count)
                r1 = min(n, ceil((rv + pad) / pitch) + count + 1)
                if c0 < c1 and r0 < r1:
                    sub_ok = ok[r0:r1, c0:c1]
                    if sub_ok.any():
                        sub_ok &= ~_inside_rectangle(xs[r0:r1, c0:c1], ys[r0:r1, c0:c1], cx, cy, ang, ln, wd)
        out.append(ok)
    return out


def _find_candidates_from_masks(
    grid: _BuildingGrid,
    masks: Sequence[np.ndarray],
) -> list[tuple[float, float, float, float]]:
    rows, cols = grid.rows, grid.cols
    if rows <= 0 or cols <= 0:
        return []
    cw, cl = grid.cells_w, grid.cells_l
    area = grid.area
    within_grid = grid.within_grid
    dist_grid = grid.dist_grid
    cu_axis = grid.cu_axis
    cv_axis = grid.cv_axis
    x0, y0 = grid.x0, grid.y0
    integral = np.zeros((grid.n + 1, grid.n + 1), dtype=np.int32)
    found: list[tuple[float, float, float, float]] = []

    for k, ok in enumerate(masks):
        if int(np.count_nonzero(ok)) < area:
            continue
        np.cumsum(ok, axis=0, dtype=np.int32, out=integral[1:, 1:])
        np.cumsum(integral[1:, 1:], axis=1, out=integral[1:, 1:])
        total = (
            integral[cw:cw + rows, cl:cl + cols]
            - integral[0:rows, cl:cl + cols]
            - integral[cw:cw + rows, 0:cols]
            + integral[0:rows, 0:cols]
        )
        valid = (total == area) & within_grid
        if not valid.any():
            continue
        flat_idx = int(np.argmin(np.where(valid, dist_grid, np.inf)))
        r_idx, c_idx = divmod(flat_idx, cols)
        cu = cu_axis[c_idx]
        cv = cv_axis[r_idx]
        cos, sin = grid.cos_sin[k]
        found.append((float(dist_grid[r_idx, c_idx]), grid.angles_deg[k], x0 + cu * cos - cv * sin, y0 + cu * sin + cv * cos))
    return sorted(found)


class FootprintSession:
    """Immutable-style snapshot of obstacle-masked building grids for repeated footprint queries."""

    def __init__(
        self,
        context: FootprintContext,
        anchors: tuple[_AnchorSpec, ...],
        anchor_sizes: tuple[tuple[tuple[str, float, float], ...], ...],
        anchor_grids: tuple[tuple[_BuildingGrid, ...], ...],
        anchor_masks: tuple[tuple[tuple[np.ndarray, ...], ...], ...],
    ) -> None:
        self._context = context
        self._anchors = anchors
        self._anchor_sizes = anchor_sizes
        self._anchor_grids = anchor_grids
        self._anchor_masks = anchor_masks

    def with_added_obstacles(self, obstacles: Sequence[tuple[float, float, float]]) -> FootprintSession:
        """Return a new session with additional disc obstacles applied incrementally."""

        if not obstacles:
            return self
        new_anchor_masks: list[tuple[tuple[np.ndarray, ...], ...]] = []
        for grids, b_masks in zip(self._anchor_grids, self._anchor_masks):
            largest_idx = max(range(len(grids)), key=lambda i: grids[i].count)
            largest = grids[largest_idx]
            copied = [m.copy() for m in b_masks[largest_idx]]
            _apply_disc_obstacles(largest, copied, obstacles)
            updated_buildings: list[tuple[np.ndarray, ...]] = []
            for idx, grid in enumerate(grids):
                if idx == largest_idx or grid.count == largest.count:
                    updated_buildings.append(tuple(copied))
                else:
                    d = largest.count - grid.count
                    hi = largest.n - d
                    updated_buildings.append(tuple(arr[d:hi, d:hi] for arr in copied))
            new_anchor_masks.append(tuple(updated_buildings))
        return FootprintSession(
            self._context,
            self._anchors,
            self._anchor_sizes,
            self._anchor_grids,
            tuple(new_anchor_masks),
        )

    def _solve_anchor(
        self,
        sizes: tuple[tuple[str, float, float], ...],
        grids: tuple[_BuildingGrid, ...],
        b_masks: tuple[tuple[np.ndarray, ...], ...],
    ) -> list[tuple | None]:
        first_options = _find_candidates_from_masks(grids[0], b_masks[0]) or [None]
        chosen: list[tuple | None] = []
        for option in first_options:
            placed: list[tuple[float, float, float, float, float]] = []
            attempt: list[tuple | None] = [option]
            if option is not None:
                placed.append((option[2], option[3], option[1], sizes[0][1], sizes[0][2]))
            for idx in range(1, len(sizes)):
                _, length, width = sizes[idx]
                masked = _apply_placed_rectangles(grids[idx], b_masks[idx], placed)
                options = _find_candidates_from_masks(grids[idx], masked)
                attempt.append(options[0] if options else None)
                if options:
                    placed.append((options[0][2], options[0][3], options[0][1], length, width))
            if not chosen or sum(item is not None for item in attempt) > sum(item is not None for item in chosen):
                chosen = attempt
            if all(item is not None for item in attempt):
                break
        return chosen

    def all_fit(self) -> bool:
        """True iff every building of every anchor in this session fits (skips exit-lane sampling)."""

        for sizes, grids, b_masks in zip(self._anchor_sizes, self._anchor_grids, self._anchor_masks):
            chosen = self._solve_anchor(sizes, grids, b_masks)
            if not all(item is not None for item in chosen):
                return False
        return True

    def measure(self) -> FootprintReport:
        """Measure all anchors in this session and return the full ``FootprintReport``."""

        field = self._context._field
        lines = self._context._lines
        results: list[FootprintFit] = []
        for (label, faction, _x0, _y0, _radius, _exclusion), sizes, grids, b_masks in zip(
            self._anchors, self._anchor_sizes, self._anchor_grids, self._anchor_masks
        ):
            chosen = self._solve_anchor(sizes, grids, b_masks)
            for (building, length, width), found in zip(sizes, chosen):
                if found is None:
                    results.append(FootprintFit(label, faction, building, length, width, False))
                    continue
                distance, angle, cx, cy = found
                exit_values = (None, None, None)
                if building == "vehicle_factory":
                    lane = _exit_lane(field, lines, cx, cy, angle, length, width)
                    if lane is not None:
                        exit_values = lane
                results.append(
                    FootprintFit(label, faction, building, length, width, True, angle, cx, cy, distance, *exit_values)
                )
        return FootprintReport(tuple(results))


class FootprintContext:
    """Reusable per-(state, field) workspace caching static flat/track/exclusion grids cleanly with no global state."""

    def __init__(
        self,
        state: ProjectState,
        field: HeightField,
        *,
        max_slope_degrees: float = DEFAULT_BUILD_SLOPE_DEGREES,
    ) -> None:
        self._field = field
        self._flat = _flat_sampler(field, max_slope_degrees)
        self._pitch = min(
            field.world_width_hu / (field.grid_width - 1),
            field.world_height_hu / (field.grid_height - 1),
        ) / 2.0
        self._lines = track_polylines(state)
        self._segments = _prepare_segments(self._lines)
        self._base_anchors: tuple[_AnchorSpec, ...] = tuple(
            (
                f"base-{base.faction.value}",
                base.faction.value,
                base.x,
                base.y,
                BASE_SEARCH_RADIUS_HU,
                (base.x, base.y, STARTER_EXCLUSION_HU),
            )
            for base in state.bases
            if base.faction.value in HULLS_HU
        )
        self._plot_anchors: tuple[_AnchorSpec, ...] = tuple(
            (
                plot.plot_id,
                plot.faction.value if plot.faction is not None else "",
                plot.x,
                plot.y,
                float(plot.radius_hu),
                None,
            )
            for plot in state.build_plots
            if (plot.faction.value if plot.faction is not None else "") in HULLS_HU
        )
        self._anchor_cache: dict[tuple[str, float], tuple[tuple[tuple[str, float, float], ...], tuple[_BuildingGrid, ...]]] = {}

    def _anchor_sizes_and_grids(
        self,
        anchor: _AnchorSpec,
        angle_step_degrees: float,
    ) -> tuple[tuple[tuple[str, float, float], ...], tuple[_BuildingGrid, ...]]:
        label, faction, x0, y0, radius, exclusion = anchor
        key = (label, angle_step_degrees)
        cached = self._anchor_cache.get(key)
        if cached is not None:
            return cached
        sizes = tuple(
            (building, max(hull_x, hull_y) + 2.0 * CLEARANCE_HU, min(hull_x, hull_y) + 2.0 * CLEARANCE_HU)
            for building, hull_x, hull_y in HULLS_HU[faction]
        )
        max_count = max(
            int(math.ceil((radius + math.hypot(length, width) / 2.0) / self._pitch))
            for _building, length, width in sizes
        )
        base_grid = _build_anchor_base_grid(
            self._flat,
            self._segments,
            x0,
            y0,
            exclusion,
            max_count,
            self._pitch,
            angle_step_degrees,
        )
        grids = tuple(
            _slice_building_grid(base_grid, x0, y0, radius, length, width, self._pitch)
            for _building, length, width in sizes
        )
        cached = (sizes, grids)
        self._anchor_cache[key] = cached
        return cached

    def with_obstacles(
        self,
        obstacles: Sequence[tuple[float, float, float]] = (),
        *,
        bases_only: bool = False,
    ) -> FootprintSession:
        """Create a ``FootprintSession`` with ``obstacles`` applied to the requested anchors."""

        angle_step = ANGLE_STEP_DEGREES
        anchors = self._base_anchors if bases_only else self._base_anchors + self._plot_anchors
        anchor_sizes: list[tuple[tuple[str, float, float], ...]] = []
        anchor_grids: list[tuple[_BuildingGrid, ...]] = []
        anchor_masks: list[tuple[tuple[np.ndarray, ...], ...]] = []
        for anchor in anchors:
            sizes, grids = self._anchor_sizes_and_grids(anchor, angle_step)
            if obstacles:
                # Apply disc obstacles once on the largest grid and slice smaller building grids from it!
                largest_idx = max(range(len(grids)), key=lambda i: grids[i].count)
                largest = grids[largest_idx]
                copied = [m.copy() for m in largest.base_ok]
                _apply_disc_obstacles(largest, copied, obstacles)
                b_masks = []
                for idx, grid in enumerate(grids):
                    if idx == largest_idx or grid.count == largest.count:
                        b_masks.append(tuple(copied))
                    else:
                        d = largest.count - grid.count
                        hi = largest.n - d
                        b_masks.append(tuple(arr[d:hi, d:hi] for arr in copied))
                anchor_masks.append(tuple(b_masks))
            else:
                anchor_masks.append(tuple(grid.base_ok for grid in grids))
            anchor_sizes.append(sizes)
            anchor_grids.append(grids)
        return FootprintSession(
            self,
            anchors,
            tuple(anchor_sizes),
            tuple(anchor_grids),
            tuple(anchor_masks),
        )

    def measure(
        self,
        *,
        obstacles: Sequence[tuple[float, float, float]] = (),
        bases_only: bool = False,
    ) -> FootprintReport:
        return self.with_obstacles(obstacles, bases_only=bases_only).measure()


def measure_footprints(
    state: ProjectState,
    field: HeightField,
    *,
    max_slope_degrees: float = DEFAULT_BUILD_SLOPE_DEGREES,
    obstacles: tuple[tuple[float, float, float], ...] = (),
    bases_only: bool = False,
) -> FootprintReport:
    """``obstacles``: discs (x, y, radius) nothing may be built on, e.g. the solid decoration props (D-133).
    ``bases_only`` skips the build plots (used while placing cover inside the base bowls)."""

    return FootprintContext(state, field, max_slope_degrees=max_slope_degrees).measure(
        obstacles=obstacles,
        bases_only=bases_only,
    )
