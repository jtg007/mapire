"""Automatic terrain ramp (Auffahrt) carving and longitudinal route grading.

Pure, deterministic, vectorized NumPy operator that shapes smooth, drivable
ramps along layout routes whenever a lane transitions between elevation tiers
(e.g., from a valley floor up onto a raised plateau) or crosses a steep grade.

Key invariants:
- Purely functional (never mutates input arrays or ProjectState).
- Order-independent and reversal-symmetric (preserving 180-deg and Mirror-X team symmetry).
- Exact no-op on already-gentle/flat attached routes.
- Preview = Export: runs inside ``generate_terrain`` before walkability and prop placement.
"""

from __future__ import annotations

import math

import numpy as np

from ..layout import EndpointKind, Point2D, Route
from .heightfield import GridSampling
from .road import effective_endpoint_radii

DEFAULT_RAMP_MAX_SLOPE_DEG = 18.0
DEFAULT_BANK_SLOPE_DEG = 38.0
_MIN_RAMP_ENDPOINT_DELTA_HU = 96.0


def _smoothstep_quintic(t: np.ndarray) -> np.ndarray:
    c = np.clip(t, 0.0, 1.0)
    return c * c * c * (c * (6.0 * c - 15.0) + 10.0)


def _sample_bilinear(
    heights: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
) -> np.ndarray:
    """Vectorized bilinear sample of ``heights`` at world coordinates ``(xs, ys)``."""

    rows, cols = heights.shape
    half_w = world_width_hu / 2.0
    half_h = world_height_hu / 2.0
    gx = np.clip((xs + half_w) / max(world_width_hu, 1e-9) * (cols - 1), 0.0, cols - 1.0)
    gy = np.clip((ys + half_h) / max(world_height_hu, 1e-9) * (rows - 1), 0.0, rows - 1.0)
    x0 = np.floor(gx).astype(np.intp)
    y0 = np.floor(gy).astype(np.intp)
    x1 = np.minimum(x0 + 1, cols - 1)
    y1 = np.minimum(y0 + 1, rows - 1)
    fx = gx - x0
    fy = gy - y0
    h00 = heights[y0, x0]
    h10 = heights[y0, x1]
    h01 = heights[y1, x0]
    h11 = heights[y1, x1]
    return (1.0 - fy) * ((1.0 - fx) * h00 + fx * h10) + fy * ((1.0 - fx) * h01 + fx * h11)


def _sample_endpoint_height(
    heights: np.ndarray,
    pt: Point2D,
    *,
    is_free: bool,
    half_w_hu: float,
    world_width_hu: float,
    world_height_hu: float,
) -> float:
    """Sample ambient surface height at a route endpoint (local median for free ends)."""

    cx, cy = float(pt.x), float(pt.y)
    if not is_free:
        return float(_sample_bilinear(heights, np.array([cx]), np.array([cy]), world_width_hu, world_height_hu)[0])
    probe_r = min(max(half_w_hu * 0.35, 64.0), 192.0)
    angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    xs = np.concatenate(([cx], cx + probe_r * np.cos(angles)))
    ys = np.concatenate(([cy], cy + probe_r * np.sin(angles)))
    samples = _sample_bilinear(heights, xs, ys, world_width_hu, world_height_hu)
    return float(np.median(samples))


def _polyline_stations(
    points: tuple[Point2D, ...],
    step_hu: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Sample dense arc-length stations ``(stations, xs, ys, total_length)`` along a polyline."""

    px = np.array([float(p.x) for p in points], dtype=np.float64)
    py = np.array([float(p.y) for p in points], dtype=np.float64)
    dx = px[1:] - px[:-1]
    dy = py[1:] - py[:-1]
    seg_len = np.hypot(dx, dy)
    cumulative = np.concatenate(([0.0], np.cumsum(seg_len)))
    total = float(cumulative[-1])
    if total <= 1e-6:
        return np.array([0.0]), px[:1], py[:1], 0.0
    count = max(2, int(math.ceil(total / max(step_hu, 1.0))) + 1)
    stations = np.linspace(0.0, total, count)
    sx = np.interp(stations, cumulative, px)
    sy = np.interp(stations, cumulative, py)
    return stations, sx, sy, total


def _balanced_grade_profile(
    stations: np.ndarray,
    z_raw: np.ndarray,
    z0: float,
    z1: float,
    max_grade_degrees: float,
    *,
    monotonic_ramp: bool = False,
    r_start: float = 0.0,
    r_end: float = 0.0,
) -> np.ndarray:
    """Compute an O(N), reversal-symmetric, C1-smooth grade-limited longitudinal profile.

    Uses the exact midpoint of the upper-cut and lower-fill Lipschitz envelopes:
    - Guarantees ``|dz/ds| <= tan(eff_grade)`` everywhere in one deterministic pass.
    - Balances cut and fill equally across cliff lips and toes.
    - Preserves ``z[0] == z0`` and ``z[-1] == z1`` with smooth vertical ease curves,
      keeping ``[0, r_start]`` flat at ``z0`` and ``[L - r_end, L]`` flat at ``z1``.
    - Exact identity wherever ``z_raw`` already meets the slope limit.
    """

    n = int(stations.shape[0])
    total = float(stations[-1] - stations[0])
    if n < 2 or total <= 1e-6:
        return np.full(n, 0.5 * (z0 + z1), dtype=np.float64)

    rs, re = effective_endpoint_radii(total, r_start, r_end)
    if rs > 0.0 or re > 0.0:
        s0 = float(stations[0])
        rel_s = stations - s0
        i0 = int(np.searchsorted(rel_s, rs, side="right")) - 1
        i0 = max(0, min(i0, n - 2))
        i1 = int(np.searchsorted(rel_s, total - re, side="left"))
        i1 = max(i0 + 1, min(i1, n - 1))
        out = np.empty(n, dtype=np.float64)
        out[: i0 + 1] = z0
        out[i1:] = z1
        if i1 > i0 + 1:
            inner_s = rel_s[i0 : i1 + 1] - rel_s[i0]
            out[i0 : i1 + 1] = _balanced_grade_profile(
                inner_s,
                z_raw[i0 : i1 + 1],
                z0,
                z1,
                max_grade_degrees,
                monotonic_ramp=monotonic_ramp,
            )
        return out

    ds = total / (n - 1)
    g_limit = math.tan(math.radians(max(1.0, min(60.0, float(max_grade_degrees)))))
    dz = z1 - z0
    # Ensure endpoints remain reachable with gentle vertical-curve margin even on shorter ramps.
    g_needed = abs(dz) / max(0.86 * total, 1.0)
    g_eff = max(g_limit, g_needed)
    max_step = g_eff * ds

    # Exact endpoint-anchored feasible envelope [lo, hi].
    lo = np.maximum(z0 - g_eff * stations, z1 - g_eff * (total - stations))
    hi = np.minimum(z0 + g_eff * stations, z1 + g_eff * (total - stations))
    z = np.clip(z_raw.astype(np.float64, copy=True), lo, hi)
    z[0] = z0
    z[-1] = z1

    if monotonic_ramp and abs(dz) >= _MIN_RAMP_ENDPOINT_DELTA_HU:
        z_low, z_high = (z0, z1) if z0 <= z1 else (z1, z0)
        z = np.clip(z, z_low, z_high)

    # Upper-bounded (cut-biased) Lipschitz envelope.
    z_up = z.copy()
    for i in range(1, n):
        cap = z_up[i - 1] + max_step
        if z_up[i] > cap:
            z_up[i] = cap
    for i in range(n - 2, -1, -1):
        cap = z_up[i + 1] + max_step
        if z_up[i] > cap:
            z_up[i] = cap

    # Lower-bounded (fill-biased) Lipschitz envelope.
    z_dn = z.copy()
    for i in range(1, n):
        floor = z_dn[i - 1] - max_step
        if z_dn[i] < floor:
            z_dn[i] = floor
    for i in range(n - 2, -1, -1):
        floor = z_dn[i + 1] - max_step
        if z_dn[i] < floor:
            z_dn[i] = floor

    # Convex midpoint is strictly max_step-Lipschitz and balanced cut/fill!
    z_bal = 0.5 * (z_up + z_dn)
    z_bal[0] = z0
    z_bal[-1] = z1

    # Smooth vertical curves (parabolic ease-in / ease-out at toe and crest) via HU-based Gaussian.
    sigma_hu = min(max(220.0, 0.055 * total), 480.0)
    sigma_samples = sigma_hu / max(ds, 1e-6)
    radius = int(math.ceil(3.0 * sigma_samples))
    if radius > 0 and n > 2:
        offsets = np.arange(-radius, radius + 1, dtype=np.float64) * ds
        kernel = np.exp(-0.5 * (offsets / sigma_hu) ** 2)
        kernel /= kernel.sum()
        padded = np.concatenate((np.full(radius, z0), z_bal, np.full(radius, z1)))
        smoothed = np.convolve(padded, kernel, mode="valid")[:n]
        # Pin endpoints smoothly so start/end match terrain flush with zero vertical step.
        pin_len = min(max(3, int(round(radius * 0.45))), max(1, n // 4))
        err0 = z0 - float(smoothed[0])
        err1 = z1 - float(smoothed[-1])
        if pin_len >= 2:
            t_pin = np.linspace(1.0, 0.0, pin_len)
            w_pin = _smoothstep_quintic(t_pin)
            smoothed[:pin_len] += err0 * w_pin
            smoothed[-pin_len:] += err1 * w_pin[::-1]
        smoothed[0] = z0
        smoothed[-1] = z1
        z_bal = smoothed

    if monotonic_ramp and abs(dz) >= _MIN_RAMP_ENDPOINT_DELTA_HU:
        # Enforce strict monotonicity so a valley-to-plateau Auffahrt never dips mid-climb.
        if dz > 0.0:
            z_bal = 0.5 * (np.maximum.accumulate(z_bal) + np.minimum.accumulate(z_bal[::-1])[::-1])
        else:
            z_bal = 0.5 * (np.minimum.accumulate(z_bal) + np.maximum.accumulate(z_bal[::-1])[::-1])
        z_bal[0] = z0
        z_bal[-1] = z1

    return z_bal


def _local_distance_and_station(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Vectorized closest distance and arc-length station to a polyline on a grid slice."""

    sx = px[:-1]
    sy = py[:-1]
    dx = px[1:] - px[:-1]
    dy = py[1:] - py[:-1]
    len_sq = dx * dx + dy * dy
    lengths = np.sqrt(len_sq)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    best_dist = np.full(grid_x.shape, np.inf, dtype=np.float64)
    best_station = np.zeros(grid_x.shape, dtype=np.float64)
    for idx in range(len(lengths)):
        lsq = float(len_sq[idx])
        if lsq <= 1e-9:
            continue
        t = ((grid_x - sx[idx]) * dx[idx] + (grid_y - sy[idx]) * dy[idx]) / lsq
        tc = np.clip(t, 0.0, 1.0)
        dist = np.hypot(grid_x - (sx[idx] + tc * dx[idx]), grid_y - (sy[idx] + tc * dy[idx]))
        closer = dist < best_dist
        best_dist = np.where(closer, dist, best_dist)
        best_station = np.where(closer, cumulative[idx] + tc * lengths[idx], best_station)
    return best_dist, best_station, float(cumulative[-1])


def carve_route_ramps(
    values: np.ndarray,
    routes: tuple[Route, ...],
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    *,
    max_grade_degrees: float = DEFAULT_RAMP_MAX_SLOPE_DEG,
    bank_slope_degrees: float = DEFAULT_BANK_SLOPE_DEG,
    water_level_hu: float | None = None,
    protected_pads: tuple[tuple[Point2D, float], ...] = (),
    endpoint_radii: dict[tuple[EndpointKind, str], float] | None = None,
    force_ramp_route_ids: frozenset[str] = frozenset(),
) -> tuple[np.ndarray, np.ndarray, tuple[Point2D, ...]]:
    """Carve and smoothly blend automatic drivable ramps along eligible routes.

    Returns ``(new_heights, ramp_intent_mask, ramp_landing_anchors)``:
    - ``new_heights``: copy of ``values`` with smooth steady-grade ramps and natural cut/fill banks.
    - ``ramp_intent_mask``: boolean mask of carved ramp cells for walkability intent merging.
    - ``ramp_landing_anchors``: probe points slightly past elevated ramp crests so
      ``enforce_walkability`` automatically opens plateaus reached by a ramp.
    """

    heights = np.asarray(values, dtype=np.float64)
    rows, cols = heights.shape
    ramp_intent = np.zeros((rows, cols), dtype=bool)
    if not routes or rows < 2 or cols < 2:
        return heights.copy(), ramp_intent, ()

    half_world_w = world_width_hu / 2.0
    half_world_h = world_height_hu / 2.0
    cell_x = world_width_hu / (cols - 1)
    cell_y = world_height_hu / (rows - 1)
    min_cell = min(cell_x, cell_y)
    xs_1d = np.linspace(-half_world_w, half_world_w, cols)
    ys_1d = np.linspace(-half_world_h, half_world_h, rows)

    g_trigger = math.tan(math.radians(max(1.0, float(max_grade_degrees)) + 0.5))
    bank_tan = math.tan(math.radians(max(15.0, min(65.0, float(bank_slope_degrees)))))

    # Precompute pad lock mask so nearby ramp shoulders never tilt flat base/resource/build pads.
    pad_lock = np.zeros((rows, cols), dtype=np.float64)
    if protected_pads:
        full_gx, full_gy = np.meshgrid(xs_1d, ys_1d)
        for pt, radius in protected_pads:
            r = float(radius)
            if r <= 0.0:
                continue
            d_pad = np.hypot(full_gx - float(pt.x), full_gy - float(pt.y))
            lock = 1.0 - _smoothstep_quintic((d_pad - r * 0.92) / max(r * 0.25, 128.0))
            pad_lock = np.maximum(pad_lock, lock)

    # Accumulators for order-independent, symmetry-preserving multi-ramp blending.
    weight_sum = np.zeros((rows, cols), dtype=np.float64)
    target_sum = np.zeros((rows, cols), dtype=np.float64)
    max_mask = np.zeros((rows, cols), dtype=np.float64)
    landing_anchors: list[Point2D] = []
    any_modified = False

    for route in sorted(routes, key=lambda item: item.route_id):
        if len(route.points) < 2:
            continue
        is_free_route = (
            route.route_id in force_ramp_route_ids
            or route.start_endpoint is None
            or route.end_endpoint is None
        )
        hw = max(float(route.width_hu) * 0.5, 192.0)
        stations, sx, sy, total_len = _polyline_stations(route.points, min_cell * 0.5)
        if total_len <= 1e-3 or stations.shape[0] < 2:
            continue

        z_raw = _sample_bilinear(heights, sx, sy, world_width_hu, world_height_hu)
        z0 = _sample_endpoint_height(
            heights,
            route.points[0],
            is_free=(route.start_endpoint is None),
            half_w_hu=hw,
            world_width_hu=world_width_hu,
            world_height_hu=world_height_hu,
        )
        z1 = _sample_endpoint_height(
            heights,
            route.points[-1],
            is_free=(route.end_endpoint is None),
            half_w_hu=hw,
            world_width_hu=world_width_hu,
            world_height_hu=world_height_hu,
        )
        if water_level_hu is not None:
            min_dry = float(water_level_hu) + 28.0
            z0 = max(z0, min_dry)
            z1 = max(z1, min_dry)
            z_raw = np.maximum(z_raw, min_dry)

        ds = total_len / (stations.shape[0] - 1)
        raw_grades = np.abs(np.diff(z_raw)) / max(ds, 1e-6)
        max_raw_grade = float(raw_grades.max()) if raw_grades.size else 0.0
        end_delta = abs(z1 - z0)
        # Check if raw terrain jumps steeply across a cliff/wall or dips underwater.
        needs_water_lift = water_level_hu is not None and float(_sample_bilinear(heights, sx, sy, world_width_hu, world_height_hu).min()) < float(water_level_hu) + 20.0
        needs_grading = (
            max_raw_grade > g_trigger
            or (is_free_route and end_delta >= _MIN_RAMP_ENDPOINT_DELTA_HU)
            or (is_free_route and needs_water_lift)
        )
        if not needs_grading:
            continue

        r_start = (
            float(endpoint_radii.get((route.start_endpoint.kind, route.start_endpoint.node_id), 0.0))
            if (endpoint_radii is not None and route.start_endpoint is not None)
            else 0.0
        )
        r_end = (
            float(endpoint_radii.get((route.end_endpoint.kind, route.end_endpoint.node_id), 0.0))
            if (endpoint_radii is not None and route.end_endpoint is not None)
            else 0.0
        )

        # Decide whether this route is a monotone climb/descent ramp (Auffahrt) vs general ridge/pass grading.
        z_lo, z_hi = (z0, z1) if z0 <= z1 else (z1, z0)
        monotonic_ramp = end_delta >= _MIN_RAMP_ENDPOINT_DELTA_HU and (
            is_free_route or (float(z_raw.max()) <= z_hi + 256.0 and float(z_raw.min()) >= z_lo - 256.0)
        )
        z_target = _balanced_grade_profile(
            stations,
            z_raw,
            z0,
            z1,
            max_grade_degrees,
            monotonic_ramp=monotonic_ramp,
            r_start=r_start,
            r_end=r_end,
        )
        if water_level_hu is not None:
            z_target = np.maximum(z_target, float(water_level_hu) + 28.0)

        # If the smoothed profile barely differs from raw heights everywhere on an attached route, skip.
        profile_delta = float(np.max(np.abs(z_target - z_raw)))
        if not is_free_route and profile_delta < 4.0:
            continue

        # Restrict 2-D evaluation to a generously padded bounding box around this route.
        px = np.array([float(p.x) for p in route.points], dtype=np.float64)
        py = np.array([float(p.y) for p in route.points], dtype=np.float64)
        max_possible_shoulder = hw * 3.0 + 1024.0
        pad_box = hw + max_possible_shoulder + min_cell * 2.0
        ix0 = max(0, int(math.floor((float(px.min()) - pad_box + half_world_w) / max(cell_x, 1e-6))))
        ix1 = min(cols - 1, int(math.ceil((float(px.max()) + pad_box + half_world_w) / max(cell_x, 1e-6))))
        iy0 = max(0, int(math.floor((float(py.min()) - pad_box + half_world_h) / max(cell_y, 1e-6))))
        iy1 = min(rows - 1, int(math.ceil((float(py.max()) + pad_box + half_world_h) / max(cell_y, 1e-6))))
        if ix1 < ix0 or iy1 < iy0:
            continue

        sub_gx, sub_gy = np.meshgrid(xs_1d[ix0 : ix1 + 1], ys_1d[iy0 : iy1 + 1])
        sub_h = heights[iy0 : iy1 + 1, ix0 : ix1 + 1]
        dist, cell_station, _ = _local_distance_and_station(sub_gx, sub_gy, px, py)
        cell_target = np.interp(cell_station, stations, z_target)

        # Depth-adaptive cut/fill embankment shoulder width so deep cliff cuts slope naturally (~38 deg).
        delta_h = np.abs(sub_h - cell_target)
        shoulder = np.maximum(hw * 0.85, np.minimum(delta_h / bank_tan, max_possible_shoulder))
        t_lat = (dist - hw) / np.maximum(shoulder, 1.0)
        lat_mask = 1.0 - _smoothstep_quintic(t_lat)

        # Gentle pad protection: only damp off-center shoulders inside protected pads, never blocking
        # a route that enters a pad at the pad's own elevation.
        if protected_pads:
            sub_lock = pad_lock[iy0 : iy1 + 1, ix0 : ix1 + 1]
            # Keep full mask when cell_target is already close to pad elevation or inside core of a free ramp.
            pad_mismatch = _smoothstep_quintic((delta_h - 12.0) / 48.0)
            lat_mask = lat_mask * (1.0 - sub_lock * pad_mismatch * (1.0 - _smoothstep_quintic(1.0 - t_lat)))

        if not bool((lat_mask > 1e-6).any()):
            continue

        any_modified = True
        w = lat_mask * lat_mask
        weight_sum[iy0 : iy1 + 1, ix0 : ix1 + 1] += w
        target_sum[iy0 : iy1 + 1, ix0 : ix1 + 1] += w * cell_target
        max_mask[iy0 : iy1 + 1, ix0 : ix1 + 1] = np.maximum(max_mask[iy0 : iy1 + 1, ix0 : ix1 + 1], lat_mask)
        ramp_intent[iy0 : iy1 + 1, ix0 : ix1 + 1] |= dist <= hw * 1.08

        # Register elevated landing anchor(s) slightly beyond the ramp crest so walkability opens
        # the destination plateau cleanly instead of walling off the top of the Auffahrt.
        if end_delta >= _MIN_RAMP_ENDPOINT_DELTA_HU:
            probe_offset = hw + max(min_cell * 2.0, 224.0)
            if z1 > z0:
                tx = float(route.points[-1].x - route.points[-2].x)
                ty = float(route.points[-1].y - route.points[-2].y)
                tlen = math.hypot(tx, ty) or 1.0
                lx = max(-half_world_w, min(half_world_w, float(route.points[-1].x) + (tx / tlen) * probe_offset))
                ly = max(-half_world_h, min(half_world_h, float(route.points[-1].y) + (ty / tlen) * probe_offset))
                landing_anchors.append(Point2D(lx, ly))
            else:
                tx = float(route.points[0].x - route.points[1].x)
                ty = float(route.points[0].y - route.points[1].y)
                tlen = math.hypot(tx, ty) or 1.0
                lx = max(-half_world_w, min(half_world_w, float(route.points[0].x) + (tx / tlen) * probe_offset))
                ly = max(-half_world_h, min(half_world_h, float(route.points[0].y) + (ty / tlen) * probe_offset))
                landing_anchors.append(Point2D(lx, ly))

    if not any_modified:
        return heights.copy(), ramp_intent, ()

    active = weight_sum > 1e-12
    blended_target = np.where(active, target_sum / np.where(active, weight_sum, 1.0), heights)
    result = heights * (1.0 - max_mask) + blended_target * max_mask
    return result, ramp_intent, tuple(landing_anchors)


__all__ = [
    "DEFAULT_BANK_SLOPE_DEG",
    "DEFAULT_RAMP_MAX_SLOPE_DEG",
    "carve_route_ramps",
]
