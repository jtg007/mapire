"""Shared, deterministic geomorphological primitives for high-end V2 landscapes.

Pure NumPy, zero Qt/Source/VMF dependencies.  Re-exports the proven Canyon
building blocks alongside domain-warped fBm, ridged multifractals, anisotropic
dunes, coastal orientation/symmetry helpers, pad elevation guarantees, and
iterative grade-clamped ramps so every high-end landscape shares one tested
mathematical foundation.
"""

from __future__ import annotations

import math

import numpy as np

from ..layout import EndpointKind, Point2D, Route
from .canyon import (
    VistaOpening,
    _fill_cliff_foot_ditches,
    _protected_pad_mask,
    _smooth_wall_creases,
    base_pad_factor,
    canyon_vista_openings,
    corridor_factor,
    distance_to_routes,
    drainage,
    edge_ridge,
    floor_mounds,
    gaussian_smooth,
    irregular_distance,
    perimeter_wall_mask,
    perimeter_wall_relief,
    relief_pad_weight,
    rock_ridges,
    sharp_pad_factor,
    terraced,
    vista_opening_mask,
    world_grid,
)
from .geology import (
    apply_symmetry,
    asymmetric_pad_angle_factor,
    harmonic_embed_pads,
    organic_coordinate_warp,
    smooth_min,
    smoothstep,
    stream_power_erosion,
    thermal_erosion,
    worley_cellular_field,
)
from .heightfield import GridSampling
from .noise import _rng, smooth_value_noise


def route_distance_and_widths(
    routes: tuple[Route, ...],
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    endpoint_points: dict[tuple[EndpointKind, str], Point2D] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(min_distance_hu, width_at_closest_route_hu)`` over the raster."""

    grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
    best_ratio = np.full(grid_x.shape, np.inf, dtype=np.float64)
    minimum = np.full(grid_x.shape, np.inf, dtype=np.float64)
    widths = np.zeros(grid_x.shape, dtype=np.float64)
    for route in sorted(routes, key=lambda item: item.route_id):
        route_distance = np.full(grid_x.shape, np.inf, dtype=np.float64)
        route_width = float(route.width_hu)
        half_w = max(route_width * 0.5, 1.0)
        segments = list(zip(route.points, route.points[1:]))
        if endpoint_points is not None:
            if route.start_endpoint is not None:
                endpoint = endpoint_points.get((route.start_endpoint.kind, route.start_endpoint.node_id))
                if endpoint is not None:
                    segments.insert(0, (endpoint, route.points[0]))
            if route.end_endpoint is not None:
                endpoint = endpoint_points.get((route.end_endpoint.kind, route.end_endpoint.node_id))
                if endpoint is not None:
                    segments.append((route.points[-1], endpoint))
        for first, second in segments:
            dx = second.x - first.x
            dy = second.y - first.y
            length_sq = dx * dx + dy * dy
            if length_sq == 0.0:
                continue
            param = np.clip(((grid_x - first.x) * dx + (grid_y - first.y) * dy) / length_sq, 0.0, 1.0)
            px = first.x + param * dx
            py = first.y + param * dy
            route_distance = np.minimum(route_distance, np.hypot(grid_x - px, grid_y - py))
        ratio = (route_distance - half_w) / half_w
        closer = ratio < best_ratio
        tied = ratio == best_ratio
        best_ratio = np.where(closer, ratio, best_ratio)
        minimum = np.where(closer, route_distance, minimum)
        widths = np.where(closer, route_width, np.where(tied, np.maximum(widths, route_width), widths))
    return minimum, widths


def organic_route_distance(
    routes: tuple[Route, ...],
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    endpoint_points: dict[tuple[EndpointKind, str], Point2D] | None = None,
    *,
    warp_fields: tuple[np.ndarray, np.ndarray],
    warp_scale: float = 0.65,
    fillet_k_hu: float = 820.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(raw_dist, organic_dist, widths)`` using domain-warped smooth-min (``smin``) union.

    Eliminates ruler-straight route corridors and sharp polygonal corners while guaranteeing
    ``organic_dist <= raw_dist`` inside the playable corridor core so routes never narrow.
    """

    raw_dist, widths = route_distance_and_widths(routes, world_width_hu, world_height_hu, sampling, endpoint_points)
    if not routes or not np.isfinite(raw_dist).any():
        return raw_dist, raw_dist, widths
    grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
    wx = grid_x + float(warp_scale) * warp_fields[0]
    wy = grid_y + float(warp_scale) * warp_fields[1]
    smin_edge = np.full(raw_dist.shape, np.inf, dtype=np.float64)
    for route in sorted(routes, key=lambda item: item.route_id):
        half_w = max(float(route.width_hu) * 0.5, 1.0)
        segments = list(zip(route.points, route.points[1:]))
        if endpoint_points is not None:
            if route.start_endpoint is not None:
                endpoint = endpoint_points.get((route.start_endpoint.kind, route.start_endpoint.node_id))
                if endpoint is not None:
                    segments.insert(0, (endpoint, route.points[0]))
            if route.end_endpoint is not None:
                endpoint = endpoint_points.get((route.end_endpoint.kind, route.end_endpoint.node_id))
                if endpoint is not None:
                    segments.append((route.points[-1], endpoint))
        for first, second in segments:
            dx = second.x - first.x
            dy = second.y - first.y
            length_sq = dx * dx + dy * dy
            if length_sq == 0.0:
                continue
            param = np.clip(((wx - first.x) * dx + (wy - first.y) * dy) / length_sq, 0.0, 1.0)
            px = first.x + param * dx
            py = first.y + param * dy
            smin_edge = smooth_min(smin_edge, np.hypot(wx - px, wy - py) - half_w, fillet_k_hu)
    radius = np.maximum(widths * 0.5, 1.0)
    smin_w = smin_edge + radius
    core_blend = smoothstep((raw_dist - radius * 0.85) / np.maximum(radius * 0.75, 160.0))
    organic_dist = np.minimum(smin_w, raw_dist) * (1.0 - 0.42 * core_blend) + smin_w * (0.42 * core_blend)
    organic_dist = np.where(raw_dist <= radius, raw_dist, np.maximum(organic_dist, radius))
    return raw_dist, organic_dist, widths


def _bilinear_sample(grid: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    rows, cols = grid.shape
    cx = np.clip(gx, 0.0, float(cols - 1))
    cy = np.clip(gy, 0.0, float(rows - 1))
    x0 = np.minimum(np.floor(cx).astype(np.intp), max(cols - 2, 0))
    y0 = np.minimum(np.floor(cy).astype(np.intp), max(rows - 2, 0))
    x1 = np.minimum(x0 + 1, cols - 1)
    y1 = np.minimum(y0 + 1, rows - 1)
    tx = cx - x0
    ty = cy - y0
    south = grid[y0, x0] * (1.0 - tx) + grid[y0, x1] * tx
    north = grid[y1, x0] * (1.0 - tx) + grid[y1, x1] * tx
    return south * (1.0 - ty) + north * ty


def domain_warped_fbm(
    seed: int,
    stream: int,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    *,
    wavelengths_hu: tuple[tuple[float, float], ...] = ((4800.0, 0.55), (2200.0, 0.30), (1050.0, 0.15)),
    warp_wavelength_hu: float = 4200.0,
    warp_amplitude_hu: float = 900.0,
    symmetry: str = "point",
) -> np.ndarray:
    """Multi-octave domain-warped fBm in [0, 1] for organic coastlines, islands, and basins."""

    rows, cols = sampling.grid_height, sampling.grid_width
    raw = np.zeros((rows, cols), dtype=np.float64)
    weight_sum = 0.0
    for idx, (wl, weight) in enumerate(wavelengths_hu):
        raw += float(weight) * smooth_value_noise(
            seed, stream + idx * 7, world_width_hu, world_height_hu, cols, rows, float(wl)
        )
        weight_sum += float(weight)
    if weight_sum > 0.0:
        raw /= weight_sum

    if warp_amplitude_hu > 0.0 and rows > 2 and cols > 2:
        wx = smooth_value_noise(seed, stream + 53, world_width_hu, world_height_hu, cols, rows, warp_wavelength_hu) - 0.5
        wy = smooth_value_noise(seed, stream + 59, world_width_hu, world_height_hu, cols, rows, warp_wavelength_hu) - 0.5
        spacing_x = world_width_hu / max(cols - 1, 1)
        spacing_y = world_height_hu / max(rows - 1, 1)
        gx, gy = np.meshgrid(np.arange(cols, dtype=np.float64), np.arange(rows, dtype=np.float64))
        warped = _bilinear_sample(raw, gx + wx * (warp_amplitude_hu / spacing_x), gy + wy * (warp_amplitude_hu / spacing_y))
    else:
        warped = raw

    sym = apply_symmetry(warped, symmetry)
    lo, hi = float(sym.min()), float(sym.max())
    if hi - lo > 1e-9:
        sym = (sym - lo) / (hi - lo)
    return np.clip(sym, 0.0, 1.0)


def ridged_multifractal(
    seed: int,
    stream: int,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    *,
    wavelengths_hu: tuple[tuple[float, float], ...] = ((3800.0, 0.52), (1800.0, 0.30), (850.0, 0.18)),
    sharpness: float = 1.65,
    symmetry: str = "point",
) -> np.ndarray:
    """Sharp serrated mountain/volcanic ridges in [0, 1]."""

    rows, cols = sampling.grid_height, sampling.grid_width
    total = np.zeros((rows, cols), dtype=np.float64)
    weight_sum = 0.0
    for idx, (wl, weight) in enumerate(wavelengths_hu):
        n = smooth_value_noise(seed, stream + idx * 11, world_width_hu, world_height_hu, cols, rows, float(wl))
        ridge = np.power(np.clip(1.0 - np.abs(2.0 * n - 1.0), 0.0, 1.0), sharpness)
        total += float(weight) * ridge
        weight_sum += float(weight)
    if weight_sum > 0.0:
        total /= weight_sum
    sym = apply_symmetry(total, symmetry)
    lo, hi = float(sym.min()), float(sym.max())
    if hi - lo > 1e-9:
        sym = (sym - lo) / (hi - lo)
    return np.clip(sym, 0.0, 1.0)


def anisotropic_dunes(
    seed: int,
    stream: int,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    *,
    wavelength_hu: float = 1900.0,
    angle_degrees: float = 28.0,
    warp_hu: float = 750.0,
    symmetry: str = "point",
) -> np.ndarray:
    """Asymmetric wind-sculpted sand dunes in [0, 1] (gentle windward rise, steeper leeward slip-face)."""

    grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
    rad = math.radians(float(angle_degrees))
    along = grid_x * math.cos(rad) + grid_y * math.sin(rad)
    warp = smooth_value_noise(
        seed, stream, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, wavelength_hu * 2.2
    )
    phase = (along + (warp - 0.5) * 2.0 * float(warp_hu)) / max(float(wavelength_hu), 64.0)
    # Asymmetric sawtooth-smoothed wave: broad windward face, crisper crest.
    frac = phase - np.floor(phase)
    # Windward 0..0.68 rises smoothly, leeward 0.68..1.0 drops slightly steeper.
    up = smoothstep(frac / 0.68)
    down = 1.0 - smoothstep((frac - 0.68) / 0.32)
    dune = np.where(frac <= 0.68, up, down)
    envelope = 0.55 + 0.45 * smooth_value_noise(
        seed, stream + 13, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, wavelength_hu * 3.1
    )
    return np.clip(apply_symmetry(dune * envelope, symmetry), 0.0, 1.0)


def coastal_axis_info(
    base_points: tuple[Point2D, ...],
    world_width_hu: float,
    world_height_hu: float,
) -> tuple[str, str]:
    """Return ``(open_sea_edge, symmetry_mode)`` aligned parallel to the BE<->NF base axis.

    When bases run West<->East, the South edge (``-Y``) opens onto the ocean and
    ``mirror_x`` symmetry keeps both teams' coastal bays and inland passes fair.
    When bases run North<->South, the East edge (``+X``) opens onto the ocean with
    ``mirror_y`` symmetry.
    """

    along_x = float(world_width_hu) >= float(world_height_hu)
    if len(base_points) >= 2:
        dx = float(base_points[1].x) - float(base_points[0].x)
        dy = float(base_points[1].y) - float(base_points[0].y)
        along_x = abs(dx) >= abs(dy)
    if along_x:
        return "south", "mirror_x"
    return "east", "mirror_y"


def grade_clamp_along_mask(
    heights: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    mask: np.ndarray,
    *,
    max_slope_degrees: float = 14.0,
    iterations: int = 24,
) -> np.ndarray:
    """Iteratively relax height steps exceeding ``max_slope_degrees`` inside ``mask`` (0..1 weight).

    Preserves multi-level elevations (ramps stay continuous between low and high
    tiers) while eliminating abrupt vehicle-blocking steps along route corridors.
    """

    rows, cols = heights.shape
    if rows < 3 or cols < 3 or iterations <= 0:
        return heights
    out = np.array(heights, dtype=np.float64, copy=True)
    w = np.clip(np.asarray(mask, dtype=np.float64), 0.0, 1.0)
    if float(w.max()) <= 0.0:
        return out
    spacing_x = world_width_hu / max(cols - 1, 1)
    spacing_y = world_height_hu / max(rows - 1, 1)
    max_dz_x = math.tan(math.radians(float(max_slope_degrees))) * spacing_x
    max_dz_y = math.tan(math.radians(float(max_slope_degrees))) * spacing_y

    for _ in range(int(iterations)):
        # Relax horizontal pairs
        diff_x = out[:, 1:] - out[:, :-1]
        excess_x = np.sign(diff_x) * np.maximum(np.abs(diff_x) - max_dz_x, 0.0)
        wx = np.minimum(w[:, 1:], w[:, :-1])
        step_x = 0.45 * wx * excess_x
        out[:, :-1] += step_x
        out[:, 1:] -= step_x

        # Relax vertical pairs
        diff_y = out[1:, :] - out[:-1, :]
        excess_y = np.sign(diff_y) * np.maximum(np.abs(diff_y) - max_dz_y, 0.0)
        wy = np.minimum(w[1:, :], w[:-1, :])
        step_y = 0.45 * wy * excess_y
        out[:-1, :] += step_y
        out[1:, :] -= step_y
    return out


def organic_pad_fields(
    seed: int,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    *,
    symmetry: str = "point",
) -> tuple[np.ndarray, np.ndarray]:
    """Return symmetric ``(lobe_field, crag_field)`` in ``[0, 1]`` for natural non-circular pads.

    Used by :func:`organic_pad_factor` and :func:`flatten_pads_to_targets` so bases,
    junctions, resources, and build plots carve irregular valley alcoves, coves, and
    rocky ledges rather than compass-drawn circles.
    """

    lobe_raw = domain_warped_fbm(
        seed, 811, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((3800.0, 0.54), (1750.0, 0.30), (820.0, 0.16)),
        warp_wavelength_hu=2800.0,
        warp_amplitude_hu=920.0,
        symmetry=symmetry,
    )
    lobe_mean = float(np.mean(lobe_raw))
    lobe_std = max(float(np.std(lobe_raw)), 0.08)
    lobe = 0.5 + 0.5 * np.tanh(((lobe_raw - lobe_mean) / lobe_std) * 1.05)

    crag_raw = domain_warped_fbm(
        seed, 827, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((1250.0, 0.60), (580.0, 0.40)),
        warp_wavelength_hu=1000.0,
        warp_amplitude_hu=340.0,
        symmetry=symmetry,
    )
    crag_mean = float(np.mean(crag_raw))
    crag_std = max(float(np.std(crag_raw)), 0.08)
    crag = 0.5 + 0.5 * np.tanh(((crag_raw - crag_mean) / crag_std) * 0.95)
    return np.clip(lobe, 0.0, 1.0), np.clip(crag, 0.0, 1.0)


def organic_pad_factor(
    points: tuple[Point2D, ...],
    radius_hu: float,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    *,
    seed: int,
    symmetry: str = "point",
    pad_fields: tuple[np.ndarray, np.ndarray] | None = None,
    warp_fields: tuple[np.ndarray, np.ndarray] | None = None,
    sharp: bool = False,
    lobe_gain: float | None = None,
    outward_damp: np.ndarray | None = None,
) -> np.ndarray:
    """Outward-only organic pad mask: strictly 1.0 inside ``radius_hu``, irregular natural rim outside.

    Combines symmetric coordinate domain warping, anisotropic elongation, multi-harmonic
    angular lobes, and domain-warped fBm rock/alcove fields (matching the Islands shoreline
    method). Because ``effective_r == raw_r`` inside ``radius_hu`` and ``local_flat_r >= radius_hu``
    everywhere, every gameplay building footprint and flat build-area requirement inside ``radius_hu``
    stays 100% intact while eliminating circular craters/pancakes in surrounding terrain.
    """

    grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
    if not points or radius_hu <= 0.0:
        return np.zeros(grid_x.shape, dtype=np.float64)

    lobe, crag = (
        pad_fields
        if pad_fields is not None
        else organic_pad_fields(seed, world_width_hu, world_height_hu, sampling, symmetry=symmetry)
    )
    warp_dx, warp_dy = (
        warp_fields
        if warp_fields is not None
        else organic_coordinate_warp(seed, world_width_hu, world_height_hu, sampling, symmetry=symmetry)
    )
    rng = _rng(int(seed), 839)
    phi_a = float(rng.uniform(0.0, math.pi))
    phi_b = float(rng.uniform(0.0, math.pi))
    strike_angle = float(rng.uniform(0.0, math.pi))
    aspect = float(rng.uniform(1.26, 1.44))
    use_axis_aligned = symmetry in ("mirror_x", "mirror_y")
    ca = 1.0 if use_axis_aligned else math.cos(strike_angle)
    sa = 0.0 if use_axis_aligned else math.sin(strike_angle)

    is_small = radius_hu <= 800.0
    is_medium = 800.0 < radius_hu <= 1650.0
    gain = float(lobe_gain) if lobe_gain is not None else ((0.46 if sharp else 0.44) if is_small else (0.48 if sharp else 0.46))
    rim_frac = 0.56 if sharp else 0.92
    small_boost = 1.55 if is_small else (1.35 if is_medium else 1.15)
    warp_gain = 0.42 if is_small else (0.52 if is_medium else 0.58)

    micro_raw = smooth_value_noise(
        seed, 887, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 540.0
    )
    micro_sym = apply_symmetry(micro_raw, symmetry)
    micro_std = max(float(np.std(micro_sym)), 0.08)
    micro_crag = np.clip(0.5 + 0.5 * np.tanh(((micro_sym - float(np.mean(micro_sym))) / micro_std) * 1.10), 0.0, 1.0)

    factor = np.zeros(grid_x.shape, dtype=np.float64)
    lobe_shaped = np.power(lobe, 1.45)
    for point in points:
        dx = grid_x - float(point.x)
        dy = grid_y - float(point.y)
        raw_r = np.hypot(dx, dy)

        pt_phase = math.sin(abs(float(point.x)) * 0.00037 + abs(float(point.y)) * 0.00053) * 0.85
        if symmetry == "mirror_x" and abs(float(point.x)) > 1.0:
            pt_ang = (strike_angle + pt_phase) * (1.0 if float(point.x) >= 0.0 else -1.0)
            pt_ca, pt_sa = math.cos(pt_ang), math.sin(pt_ang)
        elif symmetry == "mirror_y" and abs(float(point.y)) > 1.0:
            pt_ang = (strike_angle + pt_phase) * (1.0 if float(point.y) >= 0.0 else -1.0)
            pt_ca, pt_sa = math.cos(pt_ang), math.sin(pt_ang)
        elif use_axis_aligned:
            pt_ca, pt_sa = ca, sa
        else:
            pt_ang = strike_angle + pt_phase
            pt_ca, pt_sa = math.cos(pt_ang), math.sin(pt_ang)

        warp_ramp = smoothstep(raw_r / max(radius_hu * 1.10, 420.0))
        if outward_damp is not None:
            warp_ramp = warp_ramp * outward_damp
        w_dx = dx + warp_gain * warp_dx * warp_ramp
        w_dy = dy + warp_gain * warp_dy * warp_ramp
        along = w_dx * pt_ca + w_dy * pt_sa
        across = -w_dx * pt_sa + w_dy * pt_ca
        pad_aspect = (aspect * 1.14) if is_small else ((aspect * 1.10) if is_medium else (aspect * 1.06))
        stretched_r = np.hypot(along / pad_aspect, across)
        effective_r = np.where(raw_r <= radius_hu, raw_r, np.minimum(stretched_r, raw_r * 1.04))
        if outward_damp is not None:
            effective_r = raw_r + (effective_r - raw_r) * outward_damp

        ang_01 = asymmetric_pad_angle_factor(
            dx, dy, point, symmetry=symmetry, phi_a=phi_a, phi_b=phi_b, pt_phase=pt_phase, is_small_pad=is_small
        )
        ang_shaped = np.power(ang_01, 1.35)
        if is_small:
            outward = radius_hu * (
                gain * small_boost * (0.28 * lobe_shaped + 0.52 * ang_shaped + 0.20 * micro_crag)
                + 0.22 * small_boost * (0.50 * crag + 0.50 * micro_crag)
            )
            local_crag = 0.50 * crag + 0.50 * micro_crag
        elif is_medium:
            alcove = np.power(np.clip(0.36 * lobe + 0.50 * ang_01 + 0.14 * micro_crag, 0.0, 1.0), 1.60)
            local_crag = 0.58 * crag + 0.42 * micro_crag
            outward = radius_hu * (gain * 1.45 * alcove + 0.18 * local_crag * (0.25 + 0.75 * alcove))
        else:
            alcove = np.power(np.clip(0.42 * lobe + 0.46 * ang_01 + 0.12 * micro_crag, 0.0, 1.0), 1.75)
            local_crag = 0.62 * crag + 0.38 * micro_crag
            outward = radius_hu * (gain * 1.15 * alcove + 0.14 * local_crag * (0.25 + 0.75 * alcove))
        if outward_damp is not None:
            outward = outward * outward_damp
        local_flat_r = radius_hu + outward
        rim_mod = 0.58 + 0.84 * local_crag
        if outward_damp is not None:
            rim_mod = 1.0 + (rim_mod - 1.0) * outward_damp
        local_rim = np.maximum(radius_hu * rim_frac * rim_mod, 96.0)
        t = np.clip((effective_r - local_flat_r) / local_rim, 0.0, 1.0)
        mask = 1.0 - t * t * (3.0 - 2.0 * t)
        factor = np.maximum(factor, mask)
    return factor


def flatten_pads_to_targets(
    heights: np.ndarray,
    stamps: tuple[tuple[Point2D, float, float], ...],
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    *,
    sharp: bool = True,
    seed: int | None = None,
    symmetry: str = "point",
    pad_fields: tuple[np.ndarray, np.ndarray] | None = None,
    warp_fields: tuple[np.ndarray, np.ndarray] | None = None,
    anchor_mask: np.ndarray | None = None,
    use_harmonic: bool = True,
    reach_scale: float = 1.65,
) -> np.ndarray:
    """Embed each ``(point, radius_hu, target_z_hu)`` pad smoothly to its exact level height.

    When ``seed`` is provided and ``use_harmonic=True`` (default), uses 3-level Multigrid
    Harmonic PDE diffusion (:func:`harmonic_embed_pads`) so flat pads blend into surrounding
    hills and coasts with minimum curvature and zero circular rims or pancake steps.
    """

    if not stamps:
        return heights
    if seed is not None and use_harmonic:
        return harmonic_embed_pads(
            heights,
            stamps,
            world_width_hu,
            world_height_hu,
            sampling,
            seed=seed,
            symmetry=symmetry,
            pad_fields=pad_fields,
            warp_fields=warp_fields,
            anchor_mask=anchor_mask,
            reach_scale=reach_scale,
        )
    out = np.array(heights, dtype=np.float64, copy=True)
    fields = pad_fields
    warps = warp_fields
    if seed is not None:
        if fields is None:
            fields = organic_pad_fields(seed, world_width_hu, world_height_hu, sampling, symmetry=symmetry)
        if warps is None:
            warps = organic_coordinate_warp(seed, world_width_hu, world_height_hu, sampling, symmetry=symmetry)
    for point, radius, target_z in stamps:
        if radius <= 0.0:
            continue
        if fields is not None and seed is not None:
            w = organic_pad_factor(
                (point,),
                float(radius),
                world_width_hu,
                world_height_hu,
                sampling,
                seed=seed,
                symmetry=symmetry,
                pad_fields=fields,
                warp_fields=warps,
                sharp=sharp,
            )
        elif sharp:
            w = sharp_pad_factor(point, float(radius), world_width_hu, world_height_hu, sampling)
        else:
            w = base_pad_factor((point,), float(radius), world_width_hu, world_height_hu, sampling)
        out = out * (1.0 - w) + float(target_z) * w
    return out


def playable_floor_swells(
    seed: int,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    wavelength_hu: float,
    *,
    symmetry: str = "point",
) -> np.ndarray:
    """Symmetric smooth elevation swells in ``[0, 1]`` for playable floors and routes."""

    raw = smooth_value_noise(
        seed,
        31,
        world_width_hu,
        world_height_hu,
        sampling.grid_width,
        sampling.grid_height,
        max(float(wavelength_hu), 1.0),
    )
    sym = apply_symmetry(raw, symmetry)
    return np.clip(0.5 + (sym - 0.5) * 1.4, 0.0, 1.0)


def playable_floor_detail(
    seed: int,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    *,
    symmetry: str = "point",
) -> np.ndarray:
    """Symmetric multi-octave small-scale undulations in ``[0, 1]`` for tactical height variation.

    Combines ~1200 HU medium swells (62%) and ~620 HU crisp bumps/dips (38%),
    contrast-stretched around 0.5 so small height differences remain clearly visible
    along routes and open corridors without creating impassable spikes.
    """

    med = smooth_value_noise(
        seed,
        907,
        world_width_hu,
        world_height_hu,
        sampling.grid_width,
        sampling.grid_height,
        1200.0,
    )
    fine = smooth_value_noise(
        seed,
        919,
        world_width_hu,
        world_height_hu,
        sampling.grid_width,
        sampling.grid_height,
        620.0,
    )
    combined = 0.62 * apply_symmetry(med, symmetry) + 0.38 * apply_symmetry(fine, symmetry)
    return np.clip(0.5 + (combined - 0.5) * 1.75, 0.0, 1.0)


def playable_floor_mounds(
    seed: int,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    *,
    symmetry: str = "point",
) -> np.ndarray:
    """Symmetric separate cover mounds in ``[0, 1]`` (mostly 0, rising into distinct mounds)."""

    noise = smooth_value_noise(
        seed,
        83,
        world_width_hu,
        world_height_hu,
        sampling.grid_width,
        sampling.grid_height,
        1800.0,
    )
    sym = apply_symmetry(noise, symmetry)
    t = np.clip((sym - 0.52) / 0.3, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


__all__ = [
    "VistaOpening",
    "_protected_pad_mask",
    "_smooth_wall_creases",
    "anisotropic_dunes",
    "apply_symmetry",
    "base_pad_factor",
    "canyon_vista_openings",
    "coastal_axis_info",
    "corridor_factor",
    "distance_to_routes",
    "domain_warped_fbm",
    "drainage",
    "edge_ridge",
    "flatten_pads_to_targets",
    "floor_mounds",
    "gaussian_smooth",
    "grade_clamp_along_mask",
    "harmonic_embed_pads",
    "irregular_distance",
    "organic_coordinate_warp",
    "organic_pad_factor",
    "organic_pad_fields",
    "organic_route_distance",
    "perimeter_wall_mask",
    "perimeter_wall_relief",
    "playable_floor_detail",
    "playable_floor_mounds",
    "playable_floor_swells",
    "relief_pad_weight",
    "ridged_multifractal",
    "rock_ridges",
    "route_distance_and_widths",
    "sharp_pad_factor",
    "smooth_min",
    "smoothstep",
    "stream_power_erosion",
    "terraced",
    "thermal_erosion",
    "vista_opening_mask",
    "world_grid",
    "worley_cellular_field",
]
