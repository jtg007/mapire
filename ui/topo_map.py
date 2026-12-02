"""Unified, Qt-free cartographic topographic map renderer & terrain analytics.

Single source of truth shared by both the main 2D ``Topo`` viewport
(``MapEditor``) and the sidebar ``MinimapPreviewWidget`` ``Topo`` tab so both
always match pixel-for-pixel in elevation palette, relief shading, cliff rock
emphasis, water bathymetry, shoreline, adaptive contour intervals, tactical
sector grid, and peak spot heights.

All calculations read the exact retained ``HeightField`` (Preview = Export),
use pure NumPy with no extra runtime dependencies, and are fully deterministic
across Windows and Linux.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from core import HeightField


# Calibrated Swiss/tactical hypsometric elevation ramp (muted mid-luminance
# natural tones so dark sepia contours, cased amber/gold routes, BE/NF bases,
# and bright emerald resources all maintain crisp visual separation).
TOPO_LAND_RAMP_STOPS: tuple[tuple[float, tuple[int, int, int]], ...] = (
    (0.00, (98, 140, 108)),    # Valley sage-green
    (0.14, (132, 162, 114)),   # Lowland meadow green
    (0.30, (172, 180, 126)),   # Rolling upland moss-ochre
    (0.48, (204, 184, 136)),   # Warm foothill ochre-sand
    (0.66, (194, 150, 114)),   # Highland sienna-terracotta
    (0.82, (164, 140, 128)),   # Alpine ridge umber-stone
    (0.93, (188, 186, 184)),   # High crag warm granite
    (1.00, (214, 210, 204)),   # Summit warm limestone
)

# Bathymetry depth ramp (0 = translucent coastal shallows -> 1 = deep ocean).
TOPO_WATER_RAMP_STOPS: tuple[tuple[float, tuple[int, int, int]], ...] = (
    (0.00, (124, 186, 204)),   # Translucent coastal shallows
    (0.24, (76, 148, 178)),    # Fordable shallow shelf
    (0.58, (42, 102, 142)),    # Coastal ocean blue
    (1.00, (20, 56, 88)),      # Deep maritime navy
)

TOPO_LAND_GAMMA: float = 0.74
TOPO_CLIFF_SLOPE_START_DEG: float = 34.0
TOPO_CLIFF_SLOPE_FULL_DEG: float = 50.0
TOPO_CLIFF_SWATCH_RGB: tuple[int, int, int] = (92, 86, 82)


@dataclass(frozen=True)
class TopoSpotHeight:
    """Prominent summit or tactical high-ground marker in World HU."""

    x_hu: float
    y_hu: float
    z_hu: float
    prominence_hu: float
    kind: str = "peak"


@dataclass(frozen=True)
class TopoContourLabel:
    """Placement point for a major index contour elevation number in World HU."""

    x_hu: float
    y_hu: float
    elevation_hu: float


@dataclass(frozen=True)
class TopoRenderResult:
    """Complete cartographic topo render and derived spatial metadata."""

    rgb: np.ndarray  # (H, W, 3) uint8, north-up (row 0 = north)
    min_hu: float
    max_hu: float
    land_min_hu: float
    land_max_hu: float
    water_level_hu: float | None
    has_water: bool
    max_water_depth_hu: float
    minor_interval_hu: float
    major_interval_hu: float
    bathymetry_interval_hu: float | None
    land_gamma: float
    grid_step_hu: float
    peaks: tuple[TopoSpotHeight, ...]
    contour_labels: tuple[TopoContourLabel, ...]


def choose_topo_intervals(span_hu: float) -> tuple[float, float]:
    """Select clean power-of-two ``(minor_hu, major_hu)`` contour steps for ``span_hu``."""

    span = max(0.0, float(span_hu))
    if span <= 160.0:
        return 16.0, 64.0
    if span <= 400.0:
        return 32.0, 128.0
    if span <= 1100.0:
        return 64.0, 256.0
    if span <= 3000.0:
        return 128.0, 512.0
    if span <= 6000.0:
        return 256.0, 1024.0
    return 512.0, 2048.0


def choose_sector_grid_step(world_width_hu: float, world_height_hu: float) -> float:
    """Select a power-of-two tactical sector grid spacing (~5-9 sectors on the long side)."""

    longest = max(float(world_width_hu), float(world_height_hu), 1.0)
    for step in (256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0):
        if longest / step <= 9.0:
            return step
    return 16384.0


def sector_code_at(
    x_hu: float,
    y_hu: float,
    world_width_hu: float,
    world_height_hu: float,
    grid_step_hu: float | None = None,
    *,
    min_x_hu: float | None = None,
    max_y_hu: float | None = None,
) -> str:
    """Return military/Empires grid sector code (e.g. ``'C2'``; A..Z east, 1..N south)."""

    step = float(grid_step_hu) if grid_step_hu and grid_step_hu > 0.0 else choose_sector_grid_step(world_width_hu, world_height_hu)
    left_hu = (-world_width_hu * 0.5) if min_x_hu is None else float(min_x_hu)
    top_hu = (world_height_hu * 0.5) if max_y_hu is None else float(max_y_hu)
    n_cols = max(1, int(math.ceil(world_width_hu / step)))
    n_rows = max(1, int(math.ceil(world_height_hu / step)))
    col = max(0, min(n_cols - 1, int(math.floor((x_hu - left_hu) / step))))
    row = max(0, min(n_rows - 1, int(math.floor((top_hu - y_hu) / step))))
    col_label = _column_letters(col)
    return f"{col_label}{row + 1}"


def _column_letters(index: int) -> str:
    """Convert 0-based column index to A..Z, AA..AZ."""

    idx = max(0, int(index))
    if idx < 26:
        return chr(ord("A") + idx)
    return chr(ord("A") + (idx // 26) - 1) + chr(ord("A") + (idx % 26))


def choose_scale_bar_hu(scale_px_per_hu: float, min_px: float = 64.0, max_px: float = 148.0) -> tuple[float, float]:
    """Return ``(length_hu, length_px)`` for a clean power-of-two cartographic scale bar."""

    scale = max(float(scale_px_per_hu), 1e-6)
    candidates = (64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0, 32768.0)
    target = (min_px + max_px) * 0.5
    best_hu = candidates[0]
    best_err = float("inf")
    for length_hu in candidates:
        px = length_hu * scale
        if min_px <= px <= max_px:
            return length_hu, px
        err = abs(px - target)
        if err < best_err:
            best_err = err
            best_hu = length_hu
    return best_hu, best_hu * scale


def _interp_ramp_scalar(t: float, stops: tuple[tuple[float, tuple[int, int, int]], ...]) -> tuple[int, int, int]:
    u = max(0.0, min(1.0, float(t)))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if u <= t1 or i == len(stops) - 2:
            f = 0.0 if t1 <= t0 else max(0.0, min(1.0, (u - t0) / (t1 - t0)))
            return (
                int(round(c0[0] + (c1[0] - c0[0]) * f)),
                int(round(c0[1] + (c1[1] - c0[1]) * f)),
                int(round(c0[2] + (c1[2] - c0[2]) * f)),
            )
    return stops[-1][1]


def topo_land_color_rgb(
    elevation_hu: float,
    land_min_hu: float,
    land_max_hu: float,
    *,
    gamma: float = TOPO_LAND_GAMMA,
) -> tuple[int, int, int]:
    """Exact hypsometric RGB color for an above-water elevation (matches the map raster)."""

    span = float(land_max_hu) - float(land_min_hu)
    if span <= 1e-3:
        return _interp_ramp_scalar(0.16, TOPO_LAND_RAMP_STOPS)
    t_lin = max(0.0, min(1.0, (float(elevation_hu) - float(land_min_hu)) / span))
    return _interp_ramp_scalar(t_lin ** float(gamma), TOPO_LAND_RAMP_STOPS)


def topo_water_color_rgb(depth_hu: float, max_depth_hu: float) -> tuple[int, int, int]:
    """Exact bathymetry RGB color for a depth below water level (matches the map raster)."""

    denom = min(max(float(max_depth_hu), 256.0), 384.0)
    t = max(0.0, min(1.0, max(0.0, float(depth_hu)) / denom)) ** 0.78
    return _interp_ramp_scalar(t, TOPO_WATER_RAMP_STOPS)


def _upsample_1d_cubic(arr: np.ndarray, out_len: int, axis: int) -> np.ndarray:
    """Separable clamped Catmull-Rom cubic upsampling along ``axis`` (C1 smooth, zero overshoot)."""

    in_len = arr.shape[axis]
    if in_len == out_len or in_len < 2:
        return arr.astype(np.float32, copy=False)
    coords = np.linspace(0.0, float(in_len - 1), out_len, dtype=np.float32)
    i1 = np.minimum(np.floor(coords).astype(np.intp), in_len - 2)
    t = coords - i1
    i0 = np.maximum(i1 - 1, 0)
    i2 = i1 + 1
    i3 = np.minimum(i1 + 2, in_len - 1)

    t2 = t * t
    t3 = t2 * t
    w0 = -0.5 * t + t2 - 0.5 * t3
    w1 = 1.0 - 2.5 * t2 + 1.5 * t3
    w2 = 0.5 * t + 2.0 * t2 - 1.5 * t3
    w3 = -0.5 * t2 + 0.5 * t3

    if axis == 1:
        p0, p1, p2, p3 = arr[:, i0], arr[:, i1], arr[:, i2], arr[:, i3]
        out = p0 * w0[None, :] + p1 * w1[None, :] + p2 * w2[None, :] + p3 * w3[None, :]
        lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
    else:
        p0, p1, p2, p3 = arr[i0, :], arr[i1, :], arr[i2, :], arr[i3, :]
        out = p0 * w0[:, None] + p1 * w1[:, None] + p2 * w2[:, None] + p3 * w3[:, None]
        lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
    return np.clip(out, lo, hi).astype(np.float32, copy=False)


def upsample_heightfield_north(field: HeightField, max_size_px: int = 1024) -> np.ndarray:
    """Return an isotropic north-up float32 height grid matching ``world_width_hu : world_height_hu``."""

    raw = np.asarray(field.values, dtype=np.float32)[::-1]  # row 0 = north
    w_hu = max(float(field.world_width_hu), 1.0)
    h_hu = max(float(field.world_height_hu), 1.0)
    cap = max(32, int(max_size_px))
    if w_hu >= h_hu:
        out_w = cap
        out_h = max(32, int(round(out_w * (h_hu / w_hu))))
    else:
        out_h = cap
        out_w = max(32, int(round(out_h * (w_hu / h_hu))))
    tmp = _upsample_1d_cubic(raw, out_w, axis=1)
    return _upsample_1d_cubic(tmp, out_h, axis=0)


def _box_blur_separable(img: np.ndarray, radius: int) -> np.ndarray:
    """Fast O(N) 2-pass separable box blur approximating a Gaussian kernel."""

    r = max(1, int(radius))
    out = img.astype(np.float32, copy=True)
    for _ in range(2):
        pad_x = np.pad(out, ((0, 0), (r, r)), mode="edge")
        cs_x = np.cumsum(pad_x, axis=1, dtype=np.float64)
        cs_x = np.pad(cs_x, ((0, 0), (1, 0)), mode="constant", constant_values=0.0)
        out = ((cs_x[:, 2 * r + 1:] - cs_x[:, :-2 * r - 1]) / float(2 * r + 1)).astype(np.float32)
        pad_y = np.pad(out, ((r, r), (0, 0)), mode="edge")
        cs_y = np.cumsum(pad_y, axis=0, dtype=np.float64)
        cs_y = np.pad(cs_y, ((1, 0), (0, 0)), mode="constant", constant_values=0.0)
        out = ((cs_y[2 * r + 1:, :] - cs_y[:-2 * r - 1, :]) / float(2 * r + 1)).astype(np.float32)
    return out


def _interp_ramp(t: np.ndarray, stops: tuple[tuple[float, tuple[int, int, int]], ...]) -> np.ndarray:
    xs = np.array([s[0] for s in stops], dtype=np.float32)
    cols = np.array([s[1] for s in stops], dtype=np.float32)
    flat = np.clip(t, 0.0, 1.0).ravel()
    rgb = np.empty((flat.size, 3), dtype=np.float32)
    for ch in range(3):
        rgb[:, ch] = np.interp(flat, xs, cols[:, ch])
    return rgb.reshape((*t.shape, 3))


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def detect_topo_peaks(
    field: HeightField,
    *,
    water_level_hu: float | None = None,
    max_peaks: int = 6,
) -> tuple[TopoSpotHeight, ...]:
    """Detect prominent, well-spaced tactical high-ground summits on ``field``."""

    vals = np.asarray(field.values, dtype=np.float64)[::-1]  # row 0 = north
    rows, cols = vals.shape
    if rows < 5 or cols < 5 or max_peaks <= 0:
        return ()

    min_hu = float(vals.min())
    max_hu = float(vals.max())
    span = max_hu - min_hu
    if span < 48.0:
        return ()

    land_floor = float(water_level_hu) if (water_level_hu is not None and float(water_level_hu) > min_hu) else min_hu
    land_span = max_hu - land_floor
    if land_span < 48.0:
        return ()

    # Local maximum in a 5x5 window (or 3x3 for very small grids)
    rad = 2 if (rows >= 9 and cols >= 9) else 1
    padded = np.pad(vals, rad, mode="edge")
    local_max = np.full_like(vals, -np.inf)
    local_min = np.full_like(vals, np.inf)
    for dr in range(-rad, rad + 1):
        for dc in range(-rad, rad + 1):
            window = padded[rad + dr : rad + dr + rows, rad + dc : rad + dc + cols]
            local_max = np.maximum(local_max, window)
            local_min = np.minimum(local_min, window)

    # Broader neighborhood prominence (~9% of grid) so gentle bumps don't trigger false peaks
    prom_r = max(3, int(round(min(rows, cols) * 0.09)))
    broad_smooth = _box_blur_separable(vals.astype(np.float32), prom_r).astype(np.float64)
    prominence = vals - broad_smooth

    min_prom = max(48.0, land_span * 0.075)
    is_peak = (vals >= local_max - 1e-6) & (vals > local_min + 12.0) & (prominence >= min_prom) & (vals > land_floor + 32.0)

    # Prefer interior tactical high ground (away from the outer 6% skybox/border rim)
    margin_r = max(2, int(round(rows * 0.065)))
    margin_c = max(2, int(round(cols * 0.065)))
    interior_mask = np.zeros_like(is_peak)
    interior_mask[margin_r : rows - margin_r, margin_c : cols - margin_c] = True

    cand_mask = is_peak & interior_mask
    if not bool(np.any(cand_mask)):
        # Fallback: relax border margin if the map has no interior peaks
        edge_r = max(1, int(round(rows * 0.02)))
        edge_c = max(1, int(round(cols * 0.02)))
        fallback_mask = np.zeros_like(is_peak)
        fallback_mask[edge_r : rows - edge_r, edge_c : cols - edge_c] = True
        cand_mask = is_peak & fallback_mask
    if not bool(np.any(cand_mask)):
        return ()

    rr, cc = np.nonzero(cand_mask)
    min_x = float(field.min_x_hu)
    max_y = float(field.min_y_hu + field.world_height_hu)
    dx_hu = float(field.world_width_hu) / max(cols - 1, 1)
    dy_hu = float(field.world_height_hu) / max(rows - 1, 1)

    candidates: list[tuple[float, float, int, int, float, float, float, float]] = []
    for r, c in zip(rr.tolist(), cc.tolist()):
        z = float(vals[r, c])
        prom = float(prominence[r, c])
        score = prom * 0.65 + (z - land_floor) * 0.35
        x_hu = min_x + c * dx_hu
        y_hu = max_y - r * dy_hu
        candidates.append((score, z, -r, -c, x_hu, y_hu, z, prom))

    candidates.sort(reverse=True)
    min_sep_hu = math.hypot(field.world_width_hu, field.world_height_hu) * 0.145
    selected: list[TopoSpotHeight] = []
    for _score, _z_sort, _nr, _nc, x_hu, y_hu, z, prom in candidates:
        if any(math.hypot(x_hu - p.x_hu, y_hu - p.y_hu) < min_sep_hu for p in selected):
            continue
        selected.append(TopoSpotHeight(x_hu=x_hu, y_hu=y_hu, z_hu=z, prominence_hu=prom, kind="peak"))
        if len(selected) >= max_peaks:
            break

    selected.sort(key=lambda item: (-item.z_hu, item.x_hu, -item.y_hu))
    return tuple(selected)


def _place_contour_labels(
    Z_north: np.ndarray,
    grad_px: np.ndarray,
    field: HeightField,
    major_hu: float,
    *,
    water_level_hu: float | None = None,
    max_labels: int = 12,
) -> tuple[TopoContourLabel, ...]:
    """Select clean, well-spaced world coordinates along major index contour lines."""

    h_px, w_px = Z_north.shape
    if h_px < 16 or w_px < 16 or major_hu <= 0.0 or max_labels <= 0:
        return ()

    z_min = float(Z_north.min())
    z_max = float(Z_north.max())
    if z_max - z_min < major_hu * 0.8:
        return ()

    land_floor = float(water_level_hu) if (water_level_hu is not None and float(water_level_hu) > z_min) else z_min
    first_k = int(math.floor((land_floor + major_hu * 0.20) / major_hu)) + 1
    last_k = int(math.floor((z_max - major_hu * 0.12) / major_hu))
    if last_k < first_k:
        return ()

    stride = max(3, int(round(max(h_px, w_px) / 140.0)))
    r0 = max(stride, int(round(h_px * 0.08)))
    r1 = min(h_px - stride, int(round(h_px * 0.92)))
    c0 = max(stride, int(round(w_px * 0.08)))
    c1 = min(w_px - stride, int(round(w_px * 0.92)))
    if r1 <= r0 or c1 <= c0:
        return ()

    sub_z = Z_north[r0:r1:stride, c0:c1:stride]
    sub_g = grad_px[r0:r1:stride, c0:c1:stride]

    # Prefer readable moderate slopes: steep enough to clearly cross the contour,
    # gentle enough that the label doesn't sit jammed onto a vertical cliff face.
    max_readable_grad = major_hu / 5.0
    min_readable_grad = max(0.35, major_hu / 220.0)
    slope_ok = (sub_g >= min_readable_grad) & (sub_g <= max_readable_grad)
    if not bool(np.any(slope_ok)):
        slope_ok = (sub_g >= 0.25) & (sub_g <= major_hu / 2.2)
    if not bool(np.any(slope_ok)):
        return ()

    min_x = float(field.min_x_hu)
    max_y = float(field.min_y_hu + field.world_height_hu)
    hu_per_px_x = float(field.world_width_hu) / max(w_px - 1, 1)
    hu_per_px_y = float(field.world_height_hu) / max(h_px - 1, 1)
    min_sep_hu = min(field.world_width_hu, field.world_height_hu) * 0.18

    levels = [k * major_hu for k in range(first_k, last_k + 1)]
    # Cap levels if terrain spans very many major intervals
    if len(levels) > 8:
        step_idx = max(1, len(levels) // 6)
        levels = levels[::step_idx]

    per_level_candidates: list[list[tuple[float, float, float, float]]] = []
    for level in levels:
        tol = np.maximum(sub_g * (stride * 0.65), major_hu * 0.025)
        dist_z = np.abs(sub_z - level)
        hit = slope_ok & (dist_z <= tol)
        if not bool(np.any(hit)):
            continue
        rr, cc = np.nonzero(hit)
        ideal_g = major_hu / 28.0
        scored: list[tuple[float, float, float, float]] = []
        for sr, sc in zip(rr.tolist(), cc.tolist()):
            g_val = float(sub_g[sr, sc])
            dz_val = float(dist_z[sr, sc])
            # Prefer exact contour crossings on gently sloping hillsides
            slope_score = 1.0 / (1.0 + abs(math.log(max(g_val, 1e-3) / max(ideal_g, 1e-3))))
            exact_score = 1.0 - min(1.0, dz_val / max(float(tol[sr, sc]), 1e-3))
            px_r = r0 + sr * stride
            px_c = c0 + sc * stride
            x_hu = min_x + px_c * hu_per_px_x
            y_hu = max_y - px_r * hu_per_px_y
            scored.append((exact_score * 0.55 + slope_score * 0.45, x_hu, y_hu, float(level)))
        scored.sort(key=lambda t: (-t[0], t[1], -t[2]))
        per_level_candidates.append(scored)

    if not per_level_candidates:
        return ()

    # Round-robin across elevation tiers so every visible major tier gets labeled evenly
    selected: list[TopoContourLabel] = []
    cursors = [0] * len(per_level_candidates)
    max_per_level = max(2, min(4, max_labels // max(1, len(per_level_candidates)) + 1))
    counts = [0] * len(per_level_candidates)

    progressed = True
    while progressed and len(selected) < max_labels:
        progressed = False
        for lvl_idx, cand_list in enumerate(per_level_candidates):
            if len(selected) >= max_labels or counts[lvl_idx] >= max_per_level:
                continue
            cur = cursors[lvl_idx]
            while cur < len(cand_list):
                _score, x_hu, y_hu, level = cand_list[cur]
                cur += 1
                if any(math.hypot(x_hu - lbl.x_hu, y_hu - lbl.y_hu) < min_sep_hu for lbl in selected):
                    continue
                selected.append(TopoContourLabel(x_hu=x_hu, y_hu=y_hu, elevation_hu=level))
                counts[lvl_idx] += 1
                progressed = True
                break
            cursors[lvl_idx] = cur

    return tuple(selected)


def render_topo_map(
    field: HeightField,
    *,
    water_level_hu: float | None = None,
    max_size_px: int = 1024,
    include_annotations: bool = True,
) -> TopoRenderResult:
    """Render the unified cartographic topographic map and its derived metadata."""

    values_raw = np.asarray(field.values, dtype=np.float64)
    min_hu = float(np.min(values_raw))
    max_hu = float(np.max(values_raw))
    span_hu = max_hu - min_hu

    has_water = water_level_hu is not None and float(water_level_hu) > min_hu
    wl = float(water_level_hu) if has_water else None

    land_min = wl if wl is not None else min_hu
    land_max = max(max_hu, land_min)
    land_span = max(land_max - land_min, 0.0)
    max_water_depth = max(0.0, (wl - min_hu) if wl is not None else 0.0)

    minor_hu, major_hu = choose_topo_intervals(land_span if (has_water and land_span > 1.0) else span_hu)
    bath_step = max(32.0, minor_hu * 0.5) if has_water else None
    grid_step = choose_sector_grid_step(field.world_width_hu, field.world_height_hu)

    Z = upsample_heightfield_north(field, max_size_px=max_size_px)
    h_px, w_px = Z.shape

    hu_per_px_x = max(float(field.world_width_hu) / max(w_px - 1, 1), 1e-6)
    hu_per_px_y = max(float(field.world_height_hu) / max(h_px - 1, 1), 1e-6)
    dz_dy_px, dz_dx_px = np.gradient(Z)
    dz_dx = dz_dx_px / hu_per_px_x
    dz_dy = -dz_dy_px / hu_per_px_y
    slope_mag = np.hypot(dz_dx, dz_dy)
    slope_deg = np.degrees(np.arctan(slope_mag))
    grad_px = np.hypot(dz_dx_px, dz_dy_px)

    # 1. Hypsometric land base (smooth elevation gradient + subtle 14% tier stepping)
    if land_span <= 1e-3:
        t_land = np.full(Z.shape, 0.16, dtype=np.float32)
    else:
        t_lin = np.clip((Z - land_min) / land_span, 0.0, 1.0)
        z_quant = np.floor(Z / minor_hu) * minor_hu + 0.5 * minor_hu
        t_step = np.clip((z_quant - land_min) / land_span, 0.0, 1.0)
        t_blend = t_lin * 0.86 + t_step * 0.14
        t_land = np.power(t_blend, TOPO_LAND_GAMMA, dtype=np.float32)
    rgb = _interp_ramp(t_land, TOPO_LAND_RAMP_STOPS)

    # 2. Nonlinear Swiss Imhof multi-directional hillshade + local relief AO
    eff_exag = 3.4 / (1.0 + 1.65 * slope_mag)
    nx = -dz_dx * eff_exag
    ny = -dz_dy * eff_exag
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
    nx *= inv_len
    ny *= inv_len
    nz = inv_len

    def _dir_vec(az_deg: float, alt_deg: float) -> tuple[float, float, float]:
        az, alt = math.radians(az_deg), math.radians(alt_deg)
        return (math.cos(alt) * math.sin(az), math.cos(alt) * math.cos(az), math.sin(alt))

    lights = (
        (*_dir_vec(315.0, 42.0), 0.56),  # Primary NW key light
        (*_dir_vec(265.0, 34.0), 0.26),  # West fill reveals N-S ridges
        (*_dir_vec(10.0, 48.0), 0.18),   # North fill reveals E-W scarps
    )
    shade = np.zeros(Z.shape, dtype=np.float32)
    flat_shade = 0.0
    for lx, ly, lz, weight in lights:
        shade += np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0) * weight
        flat_shade += lz * weight

    delta = shade - flat_shade

    blur_r = max(3, int(round(max(h_px, w_px) * 0.024)))
    z_smooth = _box_blur_separable(Z, blur_r)
    ao_scale = max(span_hu * 0.08, 56.0)
    concavity = np.tanh((Z - z_smooth) / ao_scale).astype(np.float32)

    sun = np.maximum(delta, 0.0)
    shd = np.maximum(-delta, 0.0)
    warm_tint = np.array([1.12, 1.06, 0.94], dtype=np.float32)
    cool_tint = np.array([0.58, 0.65, 0.78], dtype=np.float32)
    light_mul = 1.0 + sun[..., None] * (warm_tint * 0.56) - shd[..., None] * ((1.0 - cool_tint) * 1.12)
    light_mul *= (1.0 + concavity[..., None] * 0.11)
    rgb *= light_mul

    # 3. Matte warm-slate cliff scarp shading (>34°..50° = steep impassable walls)
    cliff_t = _smoothstep(TOPO_CLIFF_SLOPE_START_DEG, TOPO_CLIFF_SLOPE_FULL_DEG, slope_deg)
    rock_shade = np.clip(0.46 + 0.62 * shade + 0.08 * concavity, 0.24, 0.92)
    rock_col = np.stack(
        [
            rock_shade * 102.0,
            rock_shade * 96.0,
            rock_shade * 92.0,
        ],
        axis=-1,
    )
    cliff_mix = (cliff_t * 0.48)[..., None]
    rgb = rgb * (1.0 - cliff_mix) + rock_col * cliff_mix

    # 4. Crisp anti-aliased analytical sepia-espresso contours
    scale_f = max(0.78, max(h_px, w_px) / 1024.0)
    if span_hu > 1.0:
        flat_fade = _smoothstep(0.14, 0.75, grad_px)

        # Minor contours (attenuated automatically on ultra-steep cliffs so walls stay crisp)
        phase_min = np.abs(np.mod(Z + 0.5 * minor_hu, minor_hu) - 0.5 * minor_hu)
        dist_min = phase_min / np.maximum(grad_px, 1e-4)
        w_min = 0.56 * scale_f
        crowd_min = _smoothstep(2.4, 5.5, minor_hu / np.maximum(grad_px, 1e-4))
        alpha_min = np.clip(1.0 - (dist_min - (w_min - 0.5)), 0.0, 1.0) * flat_fade * crowd_min * 0.30

        # Major index contours (continuous, crisp sepia ink with delicate light halo)
        phase_maj = np.abs(np.mod(Z + 0.5 * major_hu, major_hu) - 0.5 * major_hu)
        dist_maj = phase_maj / np.maximum(grad_px, 1e-4)
        w_maj = 0.98 * scale_f
        crowd_maj = _smoothstep(1.1, 2.6, major_hu / np.maximum(grad_px, 1e-4))
        alpha_maj = np.clip(1.0 - (dist_maj - (w_maj - 0.5)), 0.0, 1.0) * flat_fade * crowd_maj * 0.66
        halo_maj = (
            np.clip(1.0 - (dist_maj - (w_maj + 0.55)), 0.0, 1.0)
            * (1.0 - alpha_maj)
            * flat_fade
            * crowd_maj
            * 0.16
        )

        if wl is not None:
            land_mask = (Z > wl + 1.0).astype(np.float32)
            alpha_min *= land_mask
            alpha_maj *= land_mask
            halo_maj *= land_mask

        minor_col = np.array([56.0, 44.0, 34.0], dtype=np.float32)
        major_col = np.array([40.0, 30.0, 24.0], dtype=np.float32)
        halo_col = np.array([246.0, 240.0, 224.0], dtype=np.float32)

        rgb = rgb * (1.0 - alpha_min[..., None]) + minor_col * alpha_min[..., None]
        rgb = rgb * (1.0 - halo_maj[..., None]) + halo_col * halo_maj[..., None]
        rgb = rgb * (1.0 - alpha_maj[..., None]) + major_col * alpha_maj[..., None]

    # 5. Water bathymetry, shallow-shelf depth contours & anti-aliased shoreline
    if wl is not None and bath_step is not None:
        submerged = Z <= wl
        depth_hu = np.maximum(0.0, wl - Z)
        denom = min(max(max_water_depth, 256.0), 384.0)
        t_depth = np.clip(np.power(depth_hu / denom, 0.78), 0.0, 1.0)
        water_rgb = _interp_ramp(t_depth, TOPO_WATER_RAMP_STOPS)
        water_rgb *= (1.0 + delta[..., None] * 0.24)

        phase_bath = np.abs(np.mod(depth_hu + 0.5 * bath_step, bath_step) - 0.5 * bath_step)
        dist_bath = phase_bath / np.maximum(grad_px, 1e-4)
        shallow_boost = np.where(depth_hu <= bath_step * 1.5, 0.40, 0.22).astype(np.float32)
        bath_alpha = (
            np.clip(1.0 - (dist_bath - 0.32), 0.0, 1.0)
            * _smoothstep(0.15, 0.8, grad_px)
            * _smoothstep(2.0, 4.5, bath_step / np.maximum(grad_px, 1e-4))
            * (depth_hu > bath_step * 0.45).astype(np.float32)
            * shallow_boost
        )
        bath_col = np.array([162.0, 218.0, 238.0], dtype=np.float32)
        water_rgb = water_rgb * (1.0 - bath_alpha[..., None]) + bath_col * bath_alpha[..., None]

        signed_dist = (Z - wl) / np.maximum(grad_px, 1e-3)
        water_cov = np.clip(0.5 - signed_dist, 0.0, 1.0)
        water_cov = np.where(grad_px < 1e-3, submerged.astype(np.float32), water_cov)
        rgb = rgb * (1.0 - water_cov[..., None]) + water_rgb * water_cov[..., None]

        shore_ink = (
            np.clip(1.0 - np.abs(signed_dist) / max(0.95, 1.05 * scale_f), 0.0, 1.0)
            * _smoothstep(0.05, 0.4, grad_px)
            * 0.78
        )
        shore_glow = (
            np.clip(1.0 - np.abs(signed_dist + 1.25 * scale_f) / (1.0 * scale_f), 0.0, 1.0)
            * _smoothstep(0.05, 0.4, grad_px)
            * 0.42
        )
        rgb = rgb * (1.0 - shore_glow[..., None]) + np.array([182.0, 234.0, 246.0], dtype=np.float32) * shore_glow[..., None]
        rgb = rgb * (1.0 - shore_ink[..., None]) + np.array([24.0, 60.0, 84.0], dtype=np.float32) * shore_ink[..., None]

    peaks: tuple[TopoSpotHeight, ...] = ()
    contour_labels: tuple[TopoContourLabel, ...] = ()
    if include_annotations:
        peaks = detect_topo_peaks(field, water_level_hu=wl)
        contour_labels = _place_contour_labels(Z, grad_px, field, major_hu, water_level_hu=wl)

    return TopoRenderResult(
        rgb=np.ascontiguousarray(np.clip(rgb, 0.0, 255.0).astype(np.uint8)),
        min_hu=min_hu,
        max_hu=max_hu,
        land_min_hu=land_min,
        land_max_hu=land_max,
        water_level_hu=wl,
        has_water=has_water,
        max_water_depth_hu=max_water_depth,
        minor_interval_hu=minor_hu,
        major_interval_hu=major_hu,
        bathymetry_interval_hu=bath_step,
        land_gamma=TOPO_LAND_GAMMA,
        grid_step_hu=grid_step,
        peaks=peaks,
        contour_labels=contour_labels,
    )


def render_contour_overlay_rgba(
    field: HeightField,
    *,
    minor_hu: float | None = None,
    major_hu: float | None = None,
    max_size_px: int | None = None,
) -> np.ndarray:
    """Return north-up anti-aliased RGBA uint8 contour lines from ``field``.

    When ``max_size_px`` is ``None``, preserves the exact ``(grid_height, grid_width, 4)``
    shape required by 3D overlay compositing and existing callers.  Pass ``max_size_px``
    (e.g. ``1024``) for razor-sharp smooth 2D isolines.
    """

    raw = np.asarray(field.values, dtype=np.float32)[::-1]
    span = float(raw.max() - raw.min())
    if max_size_px is not None:
        Z = upsample_heightfield_north(field, max_size_px=max_size_px)
    else:
        Z = raw

    h_px, w_px = Z.shape
    rgba = np.zeros((h_px, w_px, 4), dtype=np.uint8)
    if span < 1.0:
        return rgba

    auto_minor, auto_major = choose_topo_intervals(span)
    step_min = float(minor_hu) if minor_hu is not None else auto_minor
    step_maj = float(major_hu) if major_hu is not None else auto_major

    dz_dy, dz_dx = np.gradient(Z)
    grad = np.hypot(dz_dx, dz_dy)

    if max_size_px is None:
        # Native heightfield resolution: combine anti-aliased crossings with safe cell fallback
        flat_fade = _smoothstep(0.05, 0.45, grad)
        phase_min = np.abs(np.mod(Z + 0.5 * step_min, step_min) - 0.5 * step_min)
        dist_min = phase_min / np.maximum(grad, 1e-4)
        a_min = np.clip(1.0 - (dist_min - 0.15), 0.0, 1.0) * flat_fade * 0.52

        phase_maj = np.abs(np.mod(Z + 0.5 * step_maj, step_maj) - 0.5 * step_maj)
        dist_maj = phase_maj / np.maximum(grad, 1e-4)
        a_maj = np.clip(1.0 - (dist_maj - 0.45), 0.0, 1.0) * flat_fade * 0.86
    else:
        scale_f = max(0.75, max(h_px, w_px) / 1024.0)
        flat_fade = _smoothstep(0.14, 0.75, grad)
        phase_min = np.abs(np.mod(Z + 0.5 * step_min, step_min) - 0.5 * step_min)
        dist_min = phase_min / np.maximum(grad, 1e-4)
        crowd_min = _smoothstep(2.2, 5.2, step_min / np.maximum(grad, 1e-4))
        a_min = np.clip(1.0 - (dist_min - (0.55 * scale_f - 0.5)), 0.0, 1.0) * flat_fade * crowd_min * 0.48

        phase_maj = np.abs(np.mod(Z + 0.5 * step_maj, step_maj) - 0.5 * step_maj)
        dist_maj = phase_maj / np.maximum(grad, 1e-4)
        crowd_maj = _smoothstep(1.1, 2.6, step_maj / np.maximum(grad, 1e-4))
        a_maj = np.clip(1.0 - (dist_maj - (1.0 * scale_f - 0.5)), 0.0, 1.0) * flat_fade * crowd_maj * 0.85

    # Composite major (warm ivory) over minor (dark charcoal) in premultiplied RGBA
    out_a = a_maj + a_min * (1.0 - a_maj)
    safe_a = np.maximum(out_a, 1e-6)
    min_rgb = np.array([22.0, 26.0, 30.0], dtype=np.float32)
    maj_rgb = np.array([248.0, 232.0, 185.0], dtype=np.float32)
    out_rgb = (maj_rgb * a_maj[..., None] + min_rgb * (a_min * (1.0 - a_maj))[..., None]) / safe_a[..., None]

    rgba[..., :3] = np.clip(out_rgb + 0.5, 0.0, 255.0).astype(np.uint8)
    rgba[..., 3] = np.clip(out_a * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(rgba)


__all__ = [
    "TOPO_CLIFF_SLOPE_FULL_DEG",
    "TOPO_CLIFF_SLOPE_START_DEG",
    "TOPO_CLIFF_SWATCH_RGB",
    "TOPO_LAND_GAMMA",
    "TOPO_LAND_RAMP_STOPS",
    "TOPO_WATER_RAMP_STOPS",
    "TopoContourLabel",
    "TopoRenderResult",
    "TopoSpotHeight",
    "choose_scale_bar_hu",
    "choose_sector_grid_step",
    "choose_topo_intervals",
    "detect_topo_peaks",
    "render_contour_overlay_rgba",
    "render_topo_map",
    "sector_code_at",
    "topo_land_color_rgb",
    "topo_water_color_rgb",
    "upsample_heightfield_north",
]
