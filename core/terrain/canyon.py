"""Layout-authoritative canyon corridor terrain."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from ..layout import EndpointKind, Point2D, Route, SymmetryMode
from ..terrain_settings import TerrainSettings, WallShape
from .geology import (
    asymmetric_pad_angle_factor,
    harmonic_embed_pads,
    organic_coordinate_warp,
    resolve_adaptive_base_heights,
    shape_inner_islands_as_mesas,
    smooth_min,
    smoothstep as _smoothstep,
    stream_power_erosion,
    worley_cellular_field,
)
from .heightfield import GridSampling
from .noise import _rng, normalized_terrain_noise, smooth_value_noise


RELIEF_SYMMETRY_GAIN = 1.4  # restores the spread lost by averaging two independent fields (1 / 0.71)


def world_grid(
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
) -> tuple[np.ndarray, np.ndarray]:
    """Return centered world coordinates for every ``values[y, x]`` sample."""

    x = np.linspace(-world_width_hu / 2.0, world_width_hu / 2.0, sampling.grid_width)
    y = np.linspace(-world_height_hu / 2.0, world_height_hu / 2.0, sampling.grid_height)
    return np.meshgrid(x, y)


def distance_to_routes(
    routes: tuple[Route, ...],
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    endpoint_points: dict[tuple[EndpointKind, str], Point2D] | None = None,
) -> np.ndarray:
    """Measure distance to actual polylines and explicit endpoint connectors.

    Endpoint connectors are only added for references already present in the
    ProjectState.  They close a small geometric gap at a declared junction;
    they do not infer or create topology from proximity.
    """

    grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
    minimum = np.full(grid_x.shape, np.inf, dtype=np.float64)
    for route in sorted(routes, key=lambda item: item.route_id):
        segments = list(zip(route.points, route.points[1:]))
        if endpoint_points is not None:
            if route.start_endpoint is not None:
                endpoint = endpoint_points.get(
                    (route.start_endpoint.kind, route.start_endpoint.node_id)
                )
                if endpoint is not None:
                    segments.insert(0, (endpoint, route.points[0]))
            if route.end_endpoint is not None:
                endpoint = endpoint_points.get(
                    (route.end_endpoint.kind, route.end_endpoint.node_id)
                )
                if endpoint is not None:
                    segments.append((route.points[-1], endpoint))
        for first, second in segments:
            delta_x = second.x - first.x
            delta_y = second.y - first.y
            length_squared = delta_x * delta_x + delta_y * delta_y
            if length_squared == 0.0:
                continue
            parameter = (
                (grid_x - first.x) * delta_x + (grid_y - first.y) * delta_y
            ) / length_squared
            parameter = np.clip(parameter, 0.0, 1.0)
            projected_x = first.x + parameter * delta_x
            projected_y = first.y + parameter * delta_y
            distance = np.hypot(grid_x - projected_x, grid_y - projected_y)
            minimum = np.minimum(minimum, distance)
    return minimum


def corridor_factor(distance: np.ndarray, width_hu: np.ndarray, wall_shape: WallShape) -> np.ndarray:
    """Return 1 in the route corridor and 0 at the outer transition edge.

    Route width is the total corridor width, so its inner influence radius is
    ``width / 2``.  The transition has the same width as the inner radius.
    GENTLE uses a linear falloff; CLIFF uses a square-root falloff and therefore
    rises more rapidly immediately outside the corridor.
    """

    radius = width_hu / 2.0
    transition = np.clip((distance - radius) / radius, 0.0, 1.0)
    if wall_shape is WallShape.GENTLE:
        falloff = 1.0 - transition
    else:
        falloff = 1.0 - np.sqrt(transition)
    return np.where(np.isfinite(distance), falloff, 0.0)


def base_pad_factor(
    base_points: tuple[Point2D, ...],
    radius_hu: float,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
) -> np.ndarray:
    """1 inside each base disc, smoothstep to 0 over one further radius."""

    grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
    factor = np.zeros(grid_x.shape, dtype=np.float64)
    for point in base_points:
        distance = np.hypot(grid_x - point.x, grid_y - point.y)
        t = np.clip((distance - radius_hu) / radius_hu, 0.0, 1.0)
        factor = np.maximum(factor, 1.0 - t * t * (3.0 - 2.0 * t))
    return factor


PAD_RIM_FRACTION = 0.5  # D-132 hypothesis: rim width as a fraction of the pad radius, centred on the old rim


def sharp_pad_factor(
    point: Point2D, radius_hu: float, world_width_hu: float, world_height_hu: float, sampling: GridSampling
) -> np.ndarray:
    """1 out to ``radius * (1 + (1 - f) / 2)``, smoothstep to 0 over ``f * radius`` (``f = PAD_RIM_FRACTION``).

    Same midpoint as :func:`base_pad_factor`, so the flat area grows and the rim is ``1 / f`` times steeper.
    """

    grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
    start = radius_hu * (1.0 + (1.0 - PAD_RIM_FRACTION) / 2.0)
    t = np.clip((np.hypot(grid_x - point.x, grid_y - point.y) - start) / (radius_hu * PAD_RIM_FRACTION), 0.0, 1.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


def _canyon_pad_fields(
    seed: int,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
) -> tuple[np.ndarray, np.ndarray]:
    """Point-symmetric multi-octave rock/alcove fields in [0, 1] for non-circular Canyon pads."""

    lobe_raw = (
        0.58 * smooth_value_noise(seed, 811, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 3600.0)
        + 0.28 * smooth_value_noise(seed, 817, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 1650.0)
        + 0.14 * smooth_value_noise(seed, 821, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 780.0)
    )
    lobe_sym = 0.5 * (lobe_raw + lobe_raw[::-1, ::-1])
    lobe_std = max(float(np.std(lobe_sym)), 0.08)
    lobe = np.clip(0.5 + 0.5 * np.tanh(((lobe_sym - float(np.mean(lobe_sym))) / lobe_std) * 1.05), 0.0, 1.0)

    crag_raw = (
        0.60 * smooth_value_noise(seed, 827, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 1200.0)
        + 0.40 * smooth_value_noise(seed, 829, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 560.0)
    )
    crag_sym = 0.5 * (crag_raw + crag_raw[::-1, ::-1])
    crag_std = max(float(np.std(crag_sym)), 0.08)
    crag = np.clip(0.5 + 0.5 * np.tanh(((crag_sym - float(np.mean(crag_sym))) / crag_std) * 0.95), 0.0, 1.0)
    return lobe, crag


def _canyon_coordinate_warp(
    seed: int,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    *,
    amplitude_hu: float | None = None,
    stream: int = 853,
) -> tuple[np.ndarray, np.ndarray]:
    """Odd point-symmetric ``(warp_dx_hu, warp_dy_hu)`` displacement fields for non-circular Canyon pads."""

    min_dim = min(float(world_width_hu), float(world_height_hu))
    amp = float(amplitude_hu) if amplitude_hu is not None else min(min_dim * 0.085, 1150.0)
    cols, rows = sampling.grid_width, sampling.grid_height
    raw_x = (
        0.58 * smooth_value_noise(seed, stream, world_width_hu, world_height_hu, cols, rows, 5200.0)
        + 0.28 * smooth_value_noise(seed, stream + 3, world_width_hu, world_height_hu, cols, rows, 2300.0)
        + 0.14 * smooth_value_noise(seed, stream + 7, world_width_hu, world_height_hu, cols, rows, 1050.0)
    )
    raw_y = (
        0.58 * smooth_value_noise(seed, stream + 13, world_width_hu, world_height_hu, cols, rows, 5200.0)
        + 0.28 * smooth_value_noise(seed, stream + 17, world_width_hu, world_height_hu, cols, rows, 2300.0)
        + 0.14 * smooth_value_noise(seed, stream + 19, world_width_hu, world_height_hu, cols, rows, 1050.0)
    )
    wx = 0.5 * (raw_x - raw_x[::-1, ::-1])
    wy = 0.5 * (raw_y - raw_y[::-1, ::-1])
    std_x = max(float(np.std(wx)), 0.05)
    std_y = max(float(np.std(wy)), 0.05)
    return np.tanh((wx / std_x) * 0.90) * amp, np.tanh((wy / std_y) * 0.90) * amp


@lru_cache(maxsize=32)
def _canyon_micro_crag_field(
    seed: int,
    world_width_hu: float,
    world_height_hu: float,
    grid_width: int,
    grid_height: int,
) -> np.ndarray:
    micro_raw = smooth_value_noise(
        seed, 887, world_width_hu, world_height_hu, grid_width, grid_height, 540.0
    )
    micro_sym = 0.5 * (micro_raw + micro_raw[::-1, ::-1])
    micro_std = max(float(np.std(micro_sym)), 0.08)
    arr = np.clip(0.5 + 0.5 * np.tanh(((micro_sym - float(np.mean(micro_sym))) / micro_std) * 1.10), 0.0, 1.0)
    arr.setflags(write=False)
    return arr


def _canyon_organic_pad_factor(
    points: tuple[Point2D, ...],
    radius_hu: float,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    *,
    seed: int,
    pad_fields: tuple[np.ndarray, np.ndarray],
    warp_fields: tuple[np.ndarray, np.ndarray] | None = None,
    sharp: bool = False,
    outward_damp: np.ndarray | None = None,
) -> np.ndarray:
    """Outward-only organic Canyon pad mask: strictly 1.0 inside ``radius_hu``, irregular rocky alcove outside."""

    grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
    if not points or radius_hu <= 0.0:
        return np.zeros(grid_x.shape, dtype=np.float64)
    lobe, crag = pad_fields
    warp_dx, warp_dy = (
        warp_fields
        if warp_fields is not None
        else _canyon_coordinate_warp(seed, world_width_hu, world_height_hu, sampling)
    )
    rng = _rng(int(seed), 839)
    phi_a = float(rng.uniform(0.0, math.pi))
    phi_b = float(rng.uniform(0.0, math.pi))
    strike_angle = float(rng.uniform(0.0, math.pi))
    aspect = float(rng.uniform(1.26, 1.44))
    is_small = radius_hu <= 800.0
    is_medium = 800.0 < radius_hu <= 1650.0
    small_boost = 1.60 if is_small else (1.40 if is_medium else 1.20)
    warp_gain = 0.36 if is_small else (0.36 if is_medium else 0.44)
    lobe_w = 0.30 if is_small else (0.36 if is_medium else 0.42)
    ang_w = 1.0 - lobe_w

    micro_crag = _canyon_micro_crag_field(
        int(seed), float(world_width_hu), float(world_height_hu), sampling.grid_width, sampling.grid_height
    )
    local_crag_full = (0.50 * crag + 0.50 * micro_crag) if is_small else (0.62 * crag + 0.38 * micro_crag)

    factor = np.zeros(grid_x.shape, dtype=np.float64)
    lobe_shaped_full = np.power(lobe, 1.45)

    # Exact conservative upper bound beyond which effective_r >= local_flat_r + local_rim
    # guarantees contribution == 0.0 identically, allowing bit-exact per-pad bounding-box slicing.
    min_scale = 0.76 if is_small else 0.91
    if sharp:
        max_reach_hu = (
            radius_hu * (1.0 + (1.0 - PAD_RIM_FRACTION) / 2.0 + 0.72 * small_boost + PAD_RIM_FRACTION * 1.40) + 96.0
        ) / min_scale + 16.0
    else:
        max_reach_hu = (radius_hu * (1.0 + 0.58 * small_boost + 1.34) + 128.0) / min_scale + 16.0
    rows, cols = grid_x.shape
    half_w = world_width_hu / 2.0
    half_h = world_height_hu / 2.0
    inv_dx = (cols - 1) / world_width_hu
    inv_dy = (rows - 1) / world_height_hu

    for point in points:
        px = float(point.x)
        py = float(point.y)
        c0 = max(0, int(math.floor((px - max_reach_hu + half_w) * inv_dx)))
        c1 = min(cols, int(math.ceil((px + max_reach_hu + half_w) * inv_dx)) + 1)
        r0 = max(0, int(math.floor((py - max_reach_hu + half_h) * inv_dy)))
        r1 = min(rows, int(math.ceil((py + max_reach_hu + half_h) * inv_dy)) + 1)
        if c0 >= c1 or r0 >= r1:
            continue

        sl = (slice(r0, r1), slice(c0, c1))
        dx = grid_x[sl] - px
        dy = grid_y[sl] - py
        raw_r = np.hypot(dx, dy)

        # Symmetric per-pad angle variation so bases, junctions, resources & plots look distinct.
        pt_phase = math.sin(abs(px) * 0.00037 + abs(py) * 0.00053) * 0.85
        pt_ang = strike_angle + pt_phase
        pt_ca, pt_sa = math.cos(pt_ang), math.sin(pt_ang)

        warp_t = np.clip(raw_r / max(radius_hu * 1.10, 420.0), 0.0, 1.0)
        warp_ramp = warp_t * warp_t * (3.0 - 2.0 * warp_t)
        od = outward_damp[sl] if outward_damp is not None else None
        if od is not None:
            warp_ramp = warp_ramp * od
        w_dx = dx + warp_gain * warp_dx[sl] * warp_ramp
        w_dy = dy + warp_gain * warp_dy[sl] * warp_ramp
        along = w_dx * pt_ca + w_dy * pt_sa
        across = -w_dx * pt_sa + w_dy * pt_ca
        pad_aspect = (aspect * 1.15) if is_small else (1.0 + (aspect - 1.0) * (0.58 if is_medium else 0.65))
        stretched_r = np.hypot(along / pad_aspect, across)
        min_eff = raw_r * min_scale
        effective_r = np.where(raw_r <= radius_hu, raw_r, np.maximum(np.minimum(stretched_r, raw_r * 1.06), min_eff))
        if od is not None:
            effective_r = raw_r + (effective_r - raw_r) * od

        ang_01 = asymmetric_pad_angle_factor(
            dx, dy, point, symmetry="point", phi_a=phi_a, phi_b=phi_b, pt_phase=pt_phase, is_small_pad=is_small
        )
        ang_shaped = np.power(ang_01, 1.35)
        lobe_sl = lobe[sl]
        lobe_shaped_sl = lobe_shaped_full[sl]
        local_crag = local_crag_full[sl]
        alcove = np.power(np.clip(lobe_w * lobe_sl + ang_w * ang_01, 0.0, 1.0), 1.80)
        if sharp:
            # Off-route rocky wall edge: strictly >= D-132 flat envelope (1.25*R), extending
            # organically outward into high-contrast asymmetric canyon alcoves & tight rock spurs.
            base_start = radius_hu * (1.0 + (1.0 - PAD_RIM_FRACTION) / 2.0)
            if is_small:
                delta = radius_hu * (0.50 * small_boost * (lobe_w * lobe_shaped_sl + ang_w * ang_shaped) + 0.22 * small_boost * local_crag)
            elif is_medium:
                delta = radius_hu * (0.34 * alcove + 0.11 * local_crag * (0.25 + 0.75 * alcove))
            else:
                delta = radius_hu * (0.32 * alcove + 0.10 * local_crag * (0.25 + 0.75 * alcove))
            if od is not None:
                delta = delta * od
            local_flat_r = base_start + delta
            rim_mod = 0.62 + 0.78 * local_crag
            if od is not None:
                rim_mod = 1.0 + (rim_mod - 1.0) * od
            local_rim = np.maximum(radius_hu * PAD_RIM_FRACTION * rim_mod, 96.0)
        else:
            # Gentle wide ramp (used along routes and pre-wall factor): tight rock spurs on low-alcove
            # sides and deep organic coves on high-alcove sides break circularity without bloating pads.
            if is_small:
                outward = radius_hu * (0.40 * small_boost * (lobe_w * lobe_shaped_sl + ang_w * ang_shaped) + 0.18 * small_boost * local_crag)
                rim_mod = 0.64 + 0.50 * lobe_sl + 0.20 * local_crag
            elif is_medium:
                outward = radius_hu * (0.22 * alcove + 0.08 * local_crag * (0.20 + 0.80 * alcove))
                rim_mod = 0.42 + 0.46 * alcove + 0.16 * local_crag
            else:
                outward = radius_hu * (0.26 * alcove + 0.08 * local_crag * (0.20 + 0.80 * alcove))
                rim_mod = 0.62 + 0.42 * alcove + 0.16 * local_crag
            if od is not None:
                outward = outward * od
            local_flat_r = radius_hu + outward
            if od is not None:
                rim_mod = 1.0 + (rim_mod - 1.0) * od
            local_rim = np.maximum(radius_hu * rim_mod, 128.0)
        t = np.clip((effective_r - local_flat_r) / local_rim, 0.0, 1.0)
        factor[sl] = np.maximum(factor[sl], 1.0 - t * t * (3.0 - 2.0 * t))
    return factor


RELIEF_FADE_HU = 1536.0  # relief rises from 0 to full over this distance beyond each flat pad (D-116)


def relief_pad_weight(
    stamps: tuple[tuple[Point2D, float], ...],
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    *,
    seed: int | None = None,
    pad_fields: tuple[np.ndarray, np.ndarray] | None = None,
    warp_fields: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """0 inside every pad's flat radius, smoothstep to 1 organically over ``RELIEF_FADE_HU`` beyond it.

    The pad stamps themselves fade over one further radius, which is too short to carry relief
    without steep flanks; this weight is the separate, longer fade for the floor relief.
    """

    grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
    weight = np.ones(grid_x.shape, dtype=np.float64)
    if not stamps:
        return weight
    use_organic = seed is not None or pad_fields is not None or warp_fields is not None
    if use_organic:
        lobe, crag = (
            pad_fields
            if pad_fields is not None
            else _canyon_pad_fields(int(seed or 0), world_width_hu, world_height_hu, sampling)
        )
        warp_dx, warp_dy = (
            warp_fields
            if warp_fields is not None
            else _canyon_coordinate_warp(int(seed or 0), world_width_hu, world_height_hu, sampling)
        )
        rng_rel = _rng(int(seed or 0), 839)
        rel_phi_a = float(rng_rel.uniform(0.0, math.pi))
        rel_phi_b = float(rng_rel.uniform(0.0, math.pi))
    for point, radius in stamps:
        dx = grid_x - float(point.x)
        dy = grid_y - float(point.y)
        raw_r = np.hypot(dx, dy)
        if use_organic:
            r_f = float(radius)
            pt_phase = math.sin(abs(float(point.x)) * 0.00037 + abs(float(point.y)) * 0.00053) * 0.85
            warp_t = np.clip(raw_r / max(r_f * 0.95, 480.0), 0.0, 1.0)
            warp_ramp = warp_t * warp_t * (3.0 - 2.0 * warp_t)
            warped_r = np.hypot(dx + 0.48 * warp_dx * warp_ramp, dy + 0.48 * warp_dy * warp_ramp)
            effective_r = np.minimum(warped_r, raw_r)
            ang_01 = asymmetric_pad_angle_factor(
                dx, dy, point, symmetry="point", phi_a=rel_phi_a, phi_b=rel_phi_b, pt_phase=pt_phase, is_small_pad=(r_f <= 800.0)
            )
            local_start = r_f + r_f * (0.18 * lobe + 0.22 * ang_01 + 0.10 * crag)
            local_fade = RELIEF_FADE_HU * (0.68 + 0.62 * (0.55 * lobe + 0.45 * ang_01))
            t = np.clip((effective_r - local_start) / np.maximum(local_fade, 256.0), 0.0, 1.0)
        else:
            t = np.clip((raw_r - float(radius)) / RELIEF_FADE_HU, 0.0, 1.0)
        weight = np.minimum(weight, t * t * (3.0 - 2.0 * t))
    return weight


IRREGULARITY_WAVELENGTH_HU = 3000.0  # D-122: size of the bulges in the wall lines


def irregular_distance(
    distance: np.ndarray,
    widths: np.ndarray,
    seed: int,
    amplitude_hu: float,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
) -> np.ndarray:
    """Bend the wall lines with point-symmetric noise (D-122).

    The offset is 0 inside the route radius and fully applied from 1.5 radii; the result never drops below
    the radius, so the corridor floor does not narrow.
    """

    broad = smooth_value_noise(
        seed, 63, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, IRREGULARITY_WAVELENGTH_HU
    )
    mid = smooth_value_noise(
        seed, 67, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, IRREGULARITY_WAVELENGTH_HU * 0.48
    )
    noise = (0.68 * (broad + broad[::-1, ::-1] - 1.0) + 0.32 * (mid + mid[::-1, ::-1] - 1.0)) * amplitude_hu
    radius = np.maximum(widths / 2.0, 1.0)
    ramp = np.clip((distance - radius) / (radius * 0.5), 0.0, 1.0)
    return np.maximum(distance + noise * ramp, radius)


def gaussian_smooth(values: np.ndarray, sigma_hu: float, world_width_hu: float, world_height_hu: float) -> np.ndarray:
    """Separable Gaussian with edge padding; ``sigma_hu`` is a World-HU length on both axes (D-122)."""

    for axis, spacing in ((0, world_height_hu / (values.shape[0] - 1)), (1, world_width_hu / (values.shape[1] - 1))):
        sigma = sigma_hu / spacing
        reach = int(3 * sigma)
        offsets = np.arange(-reach, reach + 1)
        kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
        kernel /= kernel.sum()
        values = np.apply_along_axis(
            lambda line: np.convolve(np.pad(line, reach, mode="edge"), kernel, mode="valid"), axis, values
        )
    return values


ROCK_WAVELENGTHS_HU = ((1400.0, 0.7), (600.0, 0.3))  # D-123: (ridge spacing, share of the amplitude)


def rock_ridges(seed: int, world_width_hu: float, world_height_hu: float, sampling: GridSampling) -> np.ndarray:
    """Point-symmetric ridged noise in -0.5..0.5: sharp crests, broad gullies (D-123)."""

    total = np.zeros((sampling.grid_height, sampling.grid_width))
    for octave, (wavelength, share) in enumerate(ROCK_WAVELENGTHS_HU):
        noise = smooth_value_noise(
            seed, 71 + octave, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, wavelength
        )
        ridge = 1.0 - np.abs(2.0 * noise - 1.0)
        total += share * 0.5 * (ridge + ridge[::-1, ::-1])
    return total - 0.5


HILL_WAVELENGTH_HU = 1800.0   # D-124: spacing of the floor mounds
HILL_LANE_HALF_HU = 260.0     # D-124: no mound this close to a route centre
EDGE_RIDGE_BAND_HU = 2800.0   # D-124: the skyline ridge rises over this distance towards the map edge
PERIMETER_CREST_WIDTH_HU = 224.0  # minimum crest band at the map edge so the border sits on rock
PERIMETER_WALL_RUN_HU = 1344.0    # horizontal rise of the closed outer cliff wall (room for foot talus + mid bench)
PERIMETER_WAVE_AMP_HU = 440.0     # wavy modulation so the outer rim never reads as a straight dam edge
PERIMETER_BENCH_POSITION = 0.46   # normalized height fraction of the subtle mid-wall rock bench
PERIMETER_BENCH_WIDTH = 0.15      # normalized vertical width of the bench inflection
PERIMETER_BENCH_STRENGTH = 0.105  # bench flattening amplitude (A/w = 0.70 < 1 -> strictly monotonic)
PERIMETER_RELIEF_DEPTH_HU = 220.0 # macro 3D buttress ribs and recessed alcoves on the outer cliff face
WALL_CREASE_MAX_LAP_HU = 88.0     # excess-only Laplacian cap to remove single-vertex spikes & concave VRAD shadow pits
PAD_WALL_MARGIN_HU = 384.0        # smooth fade distance outside protected base/resource pads before outer wall rises
VISTA_MIN_MAP_DIM_HU = 6144.0     # only open a vista canyon pass on maps large enough to hold one
VISTA_SADDLE_HEIGHT_FRACTION = 0.24  # gentle pass lip at the map edge so the 3D-skybox seam hides behind it


@dataclass(frozen=True)
class VistaOpening:
    """One deterministic valley opening through the outer canyon ridge into the 3D skybox."""

    edge: str  # "north" (+Y), "south" (-Y), "east" (+X), "west" (-X)
    center_hu: float
    half_width_hu: float
    transition_hu: float
    depth_hu: float

    @property
    def outward_dir(self) -> tuple[float, float]:
        return {
            "north": (0.0, 1.0),
            "south": (0.0, -1.0),
            "east": (1.0, 0.0),
            "west": (-1.0, 0.0),
        }[self.edge]


def canyon_vista_openings(
    world_width_hu: float,
    world_height_hu: float,
    seed: int,
    *,
    base_points: tuple[Point2D, ...] = (),
) -> tuple[VistaOpening, ...]:
    """Choose one deterministic canyon-end vista opening perpendicular to the main base axis."""

    min_dim = min(float(world_width_hu), float(world_height_hu))
    if min_dim < VISTA_MIN_MAP_DIM_HU:
        return ()

    # Orient perpendicular to the BE<->NF axis so bases stay sheltered behind outer ridges.
    along_x = True
    if len(base_points) >= 2:
        dx = float(base_points[1].x) - float(base_points[0].x)
        dy = float(base_points[1].y) - float(base_points[0].y)
        along_x = abs(dx) >= abs(dy)

    rng = _rng(int(seed), 149)
    if along_x:
        candidates = ("north", "south")
        edge_len, perp_len = float(world_width_hu), float(world_height_hu)
    else:
        candidates = ("east", "west")
        edge_len, perp_len = float(world_height_hu), float(world_width_hu)

    half_width = max(640.0, min(1400.0, 0.095 * edge_len))
    transition = half_width * 1.25
    depth = max(1600.0, min(3200.0, 0.18 * perp_len))
    jitter_limit = max(0.0, min(0.08 * edge_len, edge_len / 2.0 - half_width - transition - 1024.0))
    center = float((rng.random() * 2.0 - 1.0) * jitter_limit)

    def _edge_clearance(edge_name: str) -> float:
        if not base_points:
            return 0.0
        if edge_name == "north":
            px, py = center, perp_len / 2.0
        elif edge_name == "south":
            px, py = center, -perp_len / 2.0
        elif edge_name == "east":
            px, py = perp_len / 2.0, center
        else:
            px, py = -perp_len / 2.0, center
        return min(math.hypot(float(b.x) - px, float(b.y) - py) for b in base_points)

    if base_points:
        edge = max(candidates, key=_edge_clearance)
    else:
        edge = candidates[int(rng.integers(0, 2))]

    return (
        VistaOpening(
            edge=edge,
            center_hu=center,
            half_width_hu=half_width,
            transition_hu=transition,
            depth_hu=depth,
        ),
    )


def vista_opening_mask(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    openings: tuple[VistaOpening, ...],
) -> np.ndarray:
    """0..1 smooth meandering valley cut-out mask (1 inside the open canyon exit throat, 0 elsewhere)."""

    mask = np.zeros_like(grid_x, dtype=np.float64)
    half_x = float(world_width_hu) / 2.0
    half_y = float(world_height_hu) / 2.0
    for opening in openings:
        if opening.edge == "north":
            dist_from_edge = np.maximum(0.0, half_y - grid_y)
            bend = 420.0 * np.sin(dist_from_edge / 1100.0)
            along = np.abs(grid_x - (opening.center_hu + bend))
        elif opening.edge == "south":
            dist_from_edge = np.maximum(0.0, half_y + grid_y)
            bend = 420.0 * np.sin(dist_from_edge / 1100.0)
            along = np.abs(grid_x - (opening.center_hu - bend))
        elif opening.edge == "east":
            dist_from_edge = np.maximum(0.0, half_x - grid_x)
            bend = 420.0 * np.sin(dist_from_edge / 1100.0)
            along = np.abs(grid_y - (opening.center_hu + bend))
        else:
            dist_from_edge = np.maximum(0.0, half_x + grid_x)
            bend = 420.0 * np.sin(dist_from_edge / 1100.0)
            along = np.abs(grid_y - (opening.center_hu - bend))

        # Smooth funneling canyon pass throat widening subtly toward the skybox valley.
        flare = 1.0 + 0.18 * (1.0 - np.clip(dist_from_edge / max(opening.depth_hu, 1.0), 0.0, 1.0))
        rx = np.maximum(0.0, along - opening.half_width_hu * 0.35 * flare) / np.maximum(
            opening.half_width_hu * 0.65 * flare + opening.transition_hu, 1.0
        )
        ry = dist_from_edge / max(opening.depth_hu * 1.15, 1.0)
        t = np.clip(np.hypot(rx, ry), 0.0, 1.0)
        pass_shape = 1.0 - t * t * (3.0 - 2.0 * t)
        mask = np.maximum(mask, pass_shape)
    return mask


def floor_mounds(seed: int, world_width_hu: float, world_height_hu: float, sampling: GridSampling) -> np.ndarray:
    """Point-symmetric separate mounds in 0..1; most of the ground stays 0 (D-124)."""

    noise = smooth_value_noise(
        seed, 83, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, HILL_WAVELENGTH_HU
    )
    t = np.clip((0.5 * (noise + noise[::-1, ::-1]) - 0.52) / 0.3, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _protected_pad_mask(
    stamps: tuple[tuple[Point2D, float], ...],
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    *,
    seed: int | None = None,
    pad_fields: tuple[np.ndarray, np.ndarray] | None = None,
    warp_fields: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """1 inside every base/resource/plot flat pad, fading organically into surrounding cliffs.

    Uses outward-only coordinate warping and rock-alcove modulation when ``seed`` or
    precomputed fields are supplied so perimeter cliffs wrap around bases/resources in
    irregular canyon alcoves rather than circular cutouts.
    """

    grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
    protected = np.zeros(grid_x.shape, dtype=np.float64)
    if not stamps:
        return protected
    use_organic = seed is not None or pad_fields is not None or warp_fields is not None
    if use_organic:
        lobe, crag = (
            pad_fields
            if pad_fields is not None
            else _canyon_pad_fields(int(seed or 0), world_width_hu, world_height_hu, sampling)
        )
        warp_dx, warp_dy = (
            warp_fields
            if warp_fields is not None
            else _canyon_coordinate_warp(int(seed or 0), world_width_hu, world_height_hu, sampling)
        )
        rng = _rng(int(seed or 0), 839)
        phi_a = float(rng.uniform(0.0, math.pi))
        phi_b = float(rng.uniform(0.0, math.pi))
        strike = float(rng.uniform(0.0, math.pi))
        aspect = float(rng.uniform(1.18, 1.32))
        to_edge_m = np.minimum(world_width_hu / 2.0 - np.abs(grid_x), world_height_hu / 2.0 - np.abs(grid_y))
        border_room = _smoothstep((to_edge_m - 1350.0) / 950.0)
    for point, radius in stamps:
        r = float(radius)
        dx = grid_x - float(point.x)
        dy = grid_y - float(point.y)
        raw_r = np.hypot(dx, dy)
        if use_organic:
            pt_phase = math.sin(abs(float(point.x)) * 0.00037 + abs(float(point.y)) * 0.00053) * 0.85
            pt_ang = strike + pt_phase
            ca, sa = math.cos(pt_ang), math.sin(pt_ang)
            warp_t = np.clip(raw_r / max(r * 1.05, 480.0), 0.0, 1.0)
            warp_ramp = warp_t * warp_t * (3.0 - 2.0 * warp_t)
            w_dx = dx + (0.20 + 0.20 * border_room) * warp_dx * warp_ramp
            w_dy = dy + (0.20 + 0.20 * border_room) * warp_dy * warp_ramp
            along = w_dx * ca + w_dy * sa
            across = -w_dx * sa + w_dy * ca
            eff_aspect = 1.0 + (aspect - 1.0) * border_room
            stretched_r = np.hypot(along / eff_aspect, across)
            # Strictly <= raw_r inside r; near narrow outer border cliffs stay >= 0.96*raw_r so
            # the perimeter cliff keeps a gentle mossy talus run instead of compressing into a sheer wall.
            min_r_guard = raw_r * (0.96 * (1.0 - border_room))
            effective_r = np.where(raw_r <= r, raw_r, np.maximum(np.minimum(stretched_r, raw_r * 1.04), min_r_guard))
            ang_01 = asymmetric_pad_angle_factor(
                dx, dy, point, symmetry="point", phi_a=phi_a, phi_b=phi_b, pt_phase=pt_phase, is_small_pad=(r <= 800.0)
            )
            ang_shaped = np.power(ang_01, 1.35)
            outward = min(r * 0.24, 320.0) * (0.45 * lobe + 0.45 * ang_shaped + 0.10 * crag) * border_room
            local_start = r + outward
            local_margin = PAD_WALL_MARGIN_HU * (0.82 + 0.44 * (0.45 * lobe + 0.40 * ang_01 + 0.15 * crag))
            t = np.clip((effective_r - local_start) / np.maximum(local_margin, 256.0), 0.0, 1.0)
        else:
            t = np.clip((raw_r - r) / PAD_WALL_MARGIN_HU, 0.0, 1.0)
        protected = np.maximum(protected, 1.0 - t * t * (3.0 - 2.0 * t))
    return protected


def perimeter_wall_mask(
    seed: int,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    *,
    openings: tuple[VistaOpening, ...] = (),
    protected_stamps: tuple[tuple[Point2D, float], ...] = (),
    pad_fields: tuple[np.ndarray, np.ndarray] | None = None,
    warp_fields: tuple[np.ndarray, np.ndarray] | None = None,
    route_keep_clear: np.ndarray | None = None,
) -> np.ndarray:
    """Organic 0..1 outer cliff wall mask with filleted corners, deep rock promontories & side-valleys.

    Breaks up any rectangular quarry box silhouette by:
    1. Replacing the sharp 90-degree L-infinity box border with a smooth-filleted organic corner SDF.
    2. Projecting large-scale rock promontories ("Felsnasen") deeply inward into unused corners/flanks
       while carving deep recessed side-valley alcoves back toward the outer rim.
    3. Yielding smoothly around every protected base/resource/plot pad and active route corridor,
       while locking the literal outermost closed border sealed for the 3D-skybox massif transition.
    """

    grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
    dx_edge = world_width_hu / 2.0 - np.abs(grid_x)
    dy_edge = world_height_hu / 2.0 - np.abs(grid_y)
    to_edge = np.minimum(dx_edge, dy_edge)
    min_dim = min(world_width_hu, world_height_hu)

    # Smooth-min corner fillet eliminates sharp 90-degree rectangular quarry corners.
    corner_fillet = min(0.24 * min_dim, 3200.0)
    filleted_edge = np.maximum(smooth_min(dx_edge, dy_edge, corner_fillet), 0.0)

    crest_width = min(PERIMETER_CREST_WIDTH_HU, 0.028 * min_dim)
    wall_run = min(PERIMETER_WALL_RUN_HU, 0.10 * min_dim)
    # Strong multi-scale promontory & side-valley modulation breaks straight-line box edges:
    # positive lobes push massive rocky spurs ("Felsnasen") inward while negative lobes carve
    # deep recessed side-valley alcoves ("Seitental-Einschnitte") right back toward the rim.
    base_wave_amp = min(PERIMETER_WAVE_AMP_HU * 1.15, 0.46 * wall_run if min_dim >= VISTA_MIN_MAP_DIM_HU else 0.35 * wall_run)
    extra_prom_amp = min(920.0, 0.064 * min_dim) if min_dim >= VISTA_MIN_MAP_DIM_HU else 0.0
    macro = smooth_value_noise(
        seed, 87, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 5800.0
    )
    broad = smooth_value_noise(
        seed, 91, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 3600.0
    )
    mid = smooth_value_noise(
        seed, 95, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 2100.0
    )
    fine = smooth_value_noise(
        seed, 97, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 1100.0
    )
    macro_sym = macro + macro[::-1, ::-1] - 1.0   # ~[-1, +1]
    broad_sym = broad + broad[::-1, ::-1] - 1.0
    mid_sym = mid + mid[::-1, ::-1] - 1.0
    fine_sym = fine + fine[::-1, ::-1] - 1.0
    base_wave = 0.55 * broad_sym + 0.30 * mid_sym + 0.15 * fine_sym

    # Compute protected pad & route keep-clear first so big inward rock promontories jut deeply into
    # unused canyon flanks/corners without crowding the soft mossy cliff face directly behind bases.
    min_crest = min(96.0, 0.012 * min_dim)
    outer_rim_lock = np.clip(1.0 - np.maximum(to_edge - min_crest, 0.0) / max(min_crest, 1.0), 0.0, 1.0)
    keep_clear = np.zeros_like(to_edge)
    if protected_stamps:
        keep_clear = np.maximum(
            keep_clear,
            _protected_pad_mask(
                protected_stamps,
                world_width_hu,
                world_height_hu,
                sampling,
                seed=seed,
                pad_fields=pad_fields,
                warp_fields=warp_fields,
            ),
        )
    if route_keep_clear is not None:
        keep_clear = np.maximum(keep_clear, np.clip(np.asarray(route_keep_clear, dtype=np.float64), 0.0, 1.0))

    # Keep extra large-scale promontories & Worley buttresses concentrated on open canyon flanks &
    # corners (fading smoothly around bases/pads so behind-base cliff faces stay soft & mossy).
    if protected_stamps:
        pad_halo = np.zeros_like(to_edge)
        for pt, rad in protected_stamps:
            hr = max(float(rad), 512.0)
            d_h = np.hypot(grid_x - float(pt.x), grid_y - float(pt.y))
            pad_halo = np.maximum(pad_halo, 1.0 - _smoothstep((d_h - hr * 1.45) / max(hr * 0.95, 1200.0)))
        flank_free = (1.0 - np.maximum(keep_clear, pad_halo)) ** 2
    else:
        flank_free = (1.0 - keep_clear) ** 2
    macro_prom = (0.65 * macro_sym + 0.35 * broad_sym) * extra_prom_amp * flank_free
    promontory_offset = base_wave * base_wave_amp + np.where(macro_prom >= 0.0, macro_prom * 1.25, macro_prom * 0.75)
    # Extra Worley fractured buttress ribs breaking long straight flanks (only on large real maps).
    if min_dim >= VISTA_MIN_MAP_DIM_HU:
        _, worley_spur = worley_cellular_field(
            seed, 93, world_width_hu, world_height_hu, sampling,
            cell_size_hu=3800.0, symmetry="point", warp_fields=warp_fields, warp_gain=0.62,
        )
        spur_boost = np.maximum(worley_spur - 0.44, 0.0) * min(1050.0, 0.072 * min_dim) * flank_free
    else:
        spur_boost = 0.0

    min_run = min(384.0, 0.06 * min_dim)
    total_prom = promontory_offset + spur_boost
    # Advance BOTH outer_edge and inner_edge together across promontory headlands so jutting
    # canyon spurs keep crisp steep cliff faces (with forested upper rim plateaus on top) instead
    # of stretching into wide shallow ramps.
    outer_edge = np.maximum(crest_width + 0.88 * total_prom, min_crest)
    inner_edge = np.maximum(outer_edge + wall_run + 0.12 * total_prom, outer_edge + min_run)
    t = np.clip((inner_edge - filleted_edge) / np.maximum(inner_edge - outer_edge, 1.0), 0.0, 1.0)
    if float(keep_clear.max()) > 0.0:
        t = np.maximum(t * (1.0 - keep_clear), np.maximum(t, outer_rim_lock) * outer_rim_lock)
    else:
        t = np.maximum(t, outer_rim_lock)

    # Natural cliff profile: gentler talus foot apron plus a slanted, undulating mid-wall bench,
    # normalized to [0, 1] and strictly monotonic (no dips or overhangs).
    strata_wave = 0.55 * broad_sym + 0.45 * mid_sym
    bench_pos = np.clip(PERIMETER_BENCH_POSITION + 0.14 * strata_wave, 0.30, 0.64)

    def _cliff_profile(x: np.ndarray) -> np.ndarray:
        smooth = x * x * (3.0 - 2.0 * x)
        base = 0.50 * smooth + 0.50 * np.power(np.maximum(x, 0.0), 1.55)
        u = (x - bench_pos) / PERIMETER_BENCH_WIDTH
        return base - PERIMETER_BENCH_STRENGTH * u * np.exp(-u * u)

    p0 = _cliff_profile(np.zeros_like(t))
    p1 = _cliff_profile(np.ones_like(t))
    mask = np.clip((_cliff_profile(t) - p0) / np.maximum(p1 - p0, 1e-6), 0.0, 1.0)
    if openings:
        cut = vista_opening_mask(grid_x, grid_y, world_width_hu, world_height_hu, openings)
        mask = mask * (1.0 - cut)
    return mask


def perimeter_wall_relief(
    seed: int,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    wall: np.ndarray,
    *,
    amplitude_hu: float = PERIMETER_RELIEF_DEPTH_HU,
) -> np.ndarray:
    """Staggered 3D rock buttresses, diagonal erosion gullies, and recessed alcoves on outer cliffs.

    Evaluates domain-warped oblique coordinates (non-axis-aligned) weighted by
    ``4 * wall * (1 - wall)`` so long canyon walls break free of displacement-grid vertical
    corrugation while flat floors, pads (``wall == 0``), and the outer border crest (``wall == 1``)
    stay clean.
    """

    if amplitude_hu <= 0.0:
        return np.zeros_like(wall, dtype=np.float64)
    wall_face = np.clip(4.0 * wall * (1.0 - wall), 0.0, 1.0)
    if float(wall_face.max()) <= 0.0:
        return np.zeros_like(wall, dtype=np.float64)
    from .noise import smooth_value_noise_at

    grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
    span_x = float(world_width_hu) * 1.6
    span_y = float(world_height_hu) * 1.6
    # Rotate sample frame off-axis (31 deg and -26 deg) so buttresses and erosion chutes cut
    # organically across displacement grid lines instead of forming regular vertical grooves.
    c1, s1 = math.cos(math.radians(31.0)), math.sin(math.radians(31.0))
    c2, s2 = math.cos(math.radians(-26.0)), math.sin(math.radians(-26.0))
    rx1 = grid_x * c1 - grid_y * s1
    ry1 = grid_x * s1 + grid_y * c1
    rx2 = grid_x * c2 - grid_y * s2
    ry2 = grid_x * s2 + grid_y * c2

    broad = smooth_value_noise_at(
        rx1, ry1, seed=seed, stream=113, wavelength_hu=2100.0,
        origin_x=-span_x * 0.5, origin_y=-span_y * 0.5, span_x=span_x, span_y=span_y,
    )
    spur = smooth_value_noise_at(
        rx2, ry2, seed=seed, stream=119, wavelength_hu=1150.0,
        origin_x=-span_x * 0.5, origin_y=-span_y * 0.5, span_x=span_x, span_y=span_y,
    )
    gully = smooth_value_noise_at(
        rx1 + (spur - 0.5) * 640.0, ry1 + (broad - 0.5) * 640.0,
        seed=seed, stream=127, wavelength_hu=1550.0,
        origin_x=-span_x * 0.5, origin_y=-span_y * 0.5, span_x=span_x, span_y=span_y,
    )
    alcove = smooth_value_noise(
        seed, 131, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 3100.0
    )
    rib_broad = 1.0 - np.abs(2.0 * (0.5 * (broad + broad[::-1, ::-1])) - 1.0) - 0.5
    rib_spur = 1.0 - np.abs(2.0 * (0.5 * (spur + spur[::-1, ::-1])) - 1.0) - 0.5
    # Eroded chute troughs cut deeper where gully noise dips low (asymmetric buttress + chute look).
    gully_sym = 0.5 * (gully + gully[::-1, ::-1])
    chute = -np.power(np.clip(1.0 - 2.0 * gully_sym, 0.0, 1.0), 1.45) * 0.65
    alcove_wave = 0.5 * (alcove + alcove[::-1, ::-1]) - 0.5
    pattern = 0.90 * rib_broad + 0.50 * rib_spur + 0.72 * alcove_wave + chute
    return amplitude_hu * pattern * wall_face


def _fill_cliff_foot_ditches(
    heights: np.ndarray,
    pad_protect: np.ndarray,
    *,
    zone_mask: np.ndarray | None = None,
    iterations: int = 6,
) -> np.ndarray:
    """Fill narrow V-shaped cliff-foot ditches via strictly monotonic directional talus bridging.

    A vertex inside ``zone_mask`` (and outside ``pad_protect``) sitting strictly lower than
    BOTH opposite sides along any cardinal or diagonal axis is raised monotonically toward
    the lower flanking shoulder.  Being strictly monotonic in ``heights``, it never inverts
    positive floor relief, never lowers ridges/cliffs, and leaves flat pads/routes untouched.
    """

    rows, cols = heights.shape
    if rows < 5 or cols < 5:
        return heights
    out = heights.astype(np.float64, copy=True)
    editable = ~pad_protect
    if zone_mask is not None:
        editable = editable & np.asarray(zone_mask, dtype=bool)
    if not np.any(editable):
        return out
    for _ in range(iterations):
        target = out.copy()
        for step in (1, 2):
            for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
                y0, y1 = step * abs(dy), rows - step * abs(dy)
                x0, x1 = step * abs(dx), cols - step * abs(dx)
                if y1 <= y0 or x1 <= x0:
                    continue
                c = out[y0:y1, x0:x1]
                a = out[y0 - step * dy : y1 - step * dy, x0 - step * dx : x1 - step * dx]
                b = out[y0 + step * dy : y1 + step * dy, x0 + step * dx : x1 + step * dx]
                bridge = np.minimum(a, b)
                in_ditch = editable[y0:y1, x0:x1] & (bridge > c)
                if np.any(in_ditch):
                    filled = c + 0.65 * (bridge - c)
                    target[y0:y1, x0:x1] = np.where(in_ditch, np.maximum(target[y0:y1, x0:x1], filled), target[y0:y1, x0:x1])
        out = target
    return out


def _smooth_wall_creases(
    heights: np.ndarray,
    floor_protect: np.ndarray,
    *,
    max_laplacian_hu: float = WALL_CREASE_MAX_LAP_HU,
    iterations: int = 8,
    min_height_hu: float = 0.0,
    cell_spacing_hu: float = 224.0,
) -> np.ndarray:
    """Excess-only Laplacian & steep-concave-pocket relaxation to eliminate VRAD black spots.

    Preserves flat corridor floors, routes, junctions, and protected base/resource pads bit-for-bit
    (via ``floor_protect``) and leaves bold multi-cell 3D rock ribs untouched while smoothing
    extreme single-cell creases, concave cliff shadow pits, and near-vertical folded cliff steps
    that otherwise bake into pitch-black VRAD lightmap artifacts.
    """

    if heights.shape[0] < 3 or heights.shape[1] < 3 or max_laplacian_hu <= 0.0:
        return heights
    out = heights.astype(np.float64, copy=True)
    floor_cap = float(min_height_hu)
    interior_mask = (~floor_protect[1:-1, 1:-1]) & (out[1:-1, 1:-1] > floor_cap + 1.0)
    # Cap extreme single-cell cliff-step jump (~65 deg) so no displacement quad pinches/folds in VRAD.
    max_step_hu = max(float(cell_spacing_hu) * 2.15, 160.0)
    concave_cap = max_laplacian_hu * 0.36
    for _ in range(iterations):
        n_up = out[:-2, 1:-1]
        n_dn = out[2:, 1:-1]
        n_lt = out[1:-1, :-2]
        n_rt = out[1:-1, 2:]
        center = out[1:-1, 1:-1]
        avg = 0.25 * (n_up + n_dn + n_lt + n_rt)
        dev = avg - center
        # Tighter threshold ONLY on genuine concave cliff pits/troughs (3+ higher neighbors or
        # recessed between opposite wall faces) because those occlude VRAD raycasts into black holes,
        # while leaving flat valley/vista floor shoulders meeting a single wall face untouched.
        higher_count = (
            (n_up > center + 16.0).astype(np.int8)
            + (n_dn > center + 16.0).astype(np.int8)
            + (n_lt > center + 16.0).astype(np.int8)
            + (n_rt > center + 16.0).astype(np.int8)
        )
        opposing_trough = (np.minimum(n_up, n_dn) > center + 24.0) | (np.minimum(n_lt, n_rt) > center + 24.0)
        is_concave_pit = (dev > 0.0) & ((higher_count >= 3) | opposing_trough)
        local_cap = np.where(is_concave_pit, concave_cap, max_laplacian_hu)
        excess = np.maximum(np.abs(dev) - local_cap, 0.0)
        delta = np.where(interior_mask, 0.62 * np.sign(dev) * excess, 0.0)
        # Also relax extreme single-quad cliff-step pinches (> ~68 deg) on mid-cliff faces & pits
        # (never pulling flat floor/vista border cells upward).
        max_nbr_diff = np.maximum(
            np.maximum(np.abs(center - n_up), np.abs(center - n_dn)),
            np.maximum(np.abs(center - n_lt), np.abs(center - n_rt)),
        )
        min_nbr = np.minimum(np.minimum(n_up, n_dn), np.minimum(n_lt, n_rt))
        on_cliff_face = (center - min_nbr > 32.0) | is_concave_pit
        steep_pinch = interior_mask & on_cliff_face & (max_nbr_diff > max_step_hu)
        if np.any(steep_pinch):
            pinch_pull = 0.35 * dev * np.clip((max_nbr_diff - max_step_hu) / max_step_hu, 0.0, 1.0)
            delta = np.where(steep_pinch, delta + pinch_pull, delta)
        out[1:-1, 1:-1] = np.maximum(center + delta, floor_cap)
        # 1D excess-only relaxation along outer border edges (keeps skybox seam smooth without flattening).
        edge_cap = 0.80 * max_laplacian_hu
        for r in (0, -1):
            row = out[r, :]
            e_avg = 0.5 * (row[:-2] + row[2:])
            e_dev = e_avg - row[1:-1]
            e_exc = np.maximum(np.abs(e_dev) - edge_cap, 0.0)
            e_mask = (~floor_protect[r, 1:-1]) & (row[1:-1] > floor_cap + 1.0)
            out[r, 1:-1] = np.maximum(row[1:-1] + np.where(e_mask, 0.50 * np.sign(e_dev) * e_exc, 0.0), floor_cap)
        for c in (0, -1):
            col = out[:, c]
            e_avg = 0.5 * (col[:-2] + col[2:])
            e_dev = e_avg - col[1:-1]
            e_exc = np.maximum(np.abs(e_dev) - edge_cap, 0.0)
            e_mask = (~floor_protect[1:-1, c]) & (col[1:-1] > floor_cap + 1.0)
            out[1:-1, c] = np.maximum(col[1:-1] + np.where(e_mask, 0.50 * np.sign(e_dev) * e_exc, 0.0), floor_cap)
    return out


def edge_ridge(
    seed: int,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    *,
    openings: tuple[VistaOpening, ...] = (),
) -> np.ndarray:
    """0 inside the map, up to ~1.3 at its edge, with organic filleted corners and alpine peaks/saddles."""

    grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
    dx_edge = world_width_hu / 2.0 - np.abs(grid_x)
    dy_edge = world_height_hu / 2.0 - np.abs(grid_y)
    min_dim = min(world_width_hu, world_height_hu)
    organic_edge = np.maximum(smooth_min(dx_edge, dy_edge, min(0.20 * min_dim, 2600.0)), 0.0)
    broad = smooth_value_noise(
        seed, 101, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 3600.0
    )
    detail = smooth_value_noise(
        seed, 107, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 1600.0
    )
    band_wave = 1.0 + 0.28 * (broad + broad[::-1, ::-1] - 1.0)
    t = np.clip(1.0 - organic_edge / (EDGE_RIDGE_BAND_HU * np.maximum(band_wave, 0.50)), 0.0, 1.0)
    undulation = 0.65 * (0.5 * (broad + broad[::-1, ::-1])) + 0.35 * (0.5 * (detail + detail[::-1, ::-1]))
    crest = 0.55 + 0.80 * undulation + 0.95 * rock_ridges(seed + 1, world_width_hu, world_height_hu, sampling)
    result = t * t * (3.0 - 2.0 * t) * np.clip(crest, 0.25, 1.85) / 1.5
    if openings:
        cut = vista_opening_mask(grid_x, grid_y, world_width_hu, world_height_hu, openings)
        result = result * (1.0 - cut)
    return result


def terraced(heights: np.ndarray, step_hu: float, offset_hu: np.ndarray) -> np.ndarray:
    """Flatten and steepen alternately every ``step_hu`` of height; ``offset_hu`` tilts the ledges (D-126)."""

    level = (heights + offset_hu) / step_hu
    base = np.floor(level)
    t = np.clip((level - base - 0.25) / 0.5, 0.0, 1.0)
    return (base + t * t * (3.0 - 2.0 * t)) * step_hu - offset_hu


def drainage(heights: np.ndarray) -> np.ndarray:
    """0..1 share of water collected per cell when every cell drains to its lowest neighbour (D-127)."""

    rows, columns = heights.shape
    flat = heights.ravel()
    padded = np.pad(heights, 1, mode="edge")
    offsets = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    drops = np.stack([
        (heights - padded[1 + dy:1 + dy + rows, 1 + dx:1 + dx + columns]) / np.hypot(dy, dx) for dy, dx in offsets
    ])
    best = drops.argmax(axis=0)
    steps = np.array([dy * columns + dx for dy, dx in offsets])
    target = np.where(drops.max(axis=0) > 0.0, np.arange(rows * columns).reshape(rows, columns) + steps[best], -1).ravel()
    water = [1.0] * flat.size
    receivers = target.tolist()
    for cell in np.argsort(-flat, kind="stable").tolist():
        receiver = receivers[cell]
        if receiver >= 0:
            water[receiver] += water[cell]
    collected = np.log(np.array(water)).reshape(rows, columns)
    top = float(collected.max())
    return collected / top if top > 0.0 else collected


def _compute_canyon_floor_base_z(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    routes: tuple[Route, ...],
    endpoint_points: dict[tuple[EndpointKind, str], Point2D] | None,
    endpoint_heights: dict[tuple[EndpointKind, str], float] | None,
    node_stamps: tuple[tuple[Point2D, float, float], ...],
    endpoint_radii: dict[tuple[EndpointKind, str], float] | None = None,
) -> np.ndarray:
    """Build a smooth per-cell target floor elevation field from individual node heights & routes."""

    from .road import route_elevation_progress

    w_sum = np.zeros_like(grid_x, dtype=np.float64)
    z_sum = np.zeros_like(grid_x, dtype=np.float64)
    for pt, radius, target_z in node_stamps:
        r = max(float(radius), 256.0)
        d = np.hypot(grid_x - float(pt.x), grid_y - float(pt.y))
        sigma = max(r * 1.15, 512.0)
        w = np.where(d <= r, 10.0, np.exp(-0.5 * ((d - r) / sigma) ** 2) * 10.0)
        w_sum += w
        z_sum += w * float(target_z)

    if routes and endpoint_heights:
        for route in sorted(routes, key=lambda item: item.route_id):
            z0 = (
                float(endpoint_heights.get((route.start_endpoint.kind, route.start_endpoint.node_id), 0.0))
                if route.start_endpoint is not None
                else 0.0
            )
            z1 = (
                float(endpoint_heights.get((route.end_endpoint.kind, route.end_endpoint.node_id), 0.0))
                if route.end_endpoint is not None
                else 0.0
            )
            pts = list(route.points)
            if endpoint_points is not None:
                if route.start_endpoint is not None:
                    ep = endpoint_points.get((route.start_endpoint.kind, route.start_endpoint.node_id))
                    if ep is not None:
                        pts.insert(0, ep)
                if route.end_endpoint is not None:
                    ep = endpoint_points.get((route.end_endpoint.kind, route.end_endpoint.node_id))
                    if ep is not None:
                        pts.append(ep)
            if len(pts) < 2:
                continue
            seg_lens = [math.hypot(b.x - a.x, b.y - a.y) for a, b in zip(pts, pts[1:])]
            total = sum(seg_lens)
            if total <= 1e-6:
                continue
            cum = 0.0
            best_d = np.full(grid_x.shape, np.inf, dtype=np.float64)
            best_s = np.zeros(grid_x.shape, dtype=np.float64)
            for (first, second), slen in zip(zip(pts, pts[1:]), seg_lens):
                if slen <= 1e-6:
                    continue
                dx = second.x - first.x
                dy = second.y - first.y
                lsq = dx * dx + dy * dy
                t = np.clip(((grid_x - first.x) * dx + (grid_y - first.y) * dy) / lsq, 0.0, 1.0)
                d = np.hypot(grid_x - (first.x + t * dx), grid_y - (first.y + t * dy))
                closer = d < best_d
                best_d = np.where(closer, d, best_d)
                best_s = np.where(closer, cum + t * slen, best_s)
                cum += slen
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
            frac = route_elevation_progress(best_s, total, r_start, r_end)
            ease = frac * frac * frac * (frac * (6.0 * frac - 15.0) + 10.0)
            rz = z0 + (z1 - z0) * ease
            hw = max(float(route.width_hu) * 0.5, 128.0)
            sigma = max(hw * 1.4, 384.0)
            w = np.where(best_d <= hw, 6.0, np.exp(-0.5 * ((best_d - hw) / sigma) ** 2) * 6.0)
            w_sum += w
            z_sum += w * rz

    return np.where(w_sum > 1e-9, z_sum / np.where(w_sum > 1e-9, w_sum, 1.0), 0.0)


def generate_canyon(
    settings: TerrainSettings,
    routes: tuple[Route, ...],
    seed: int,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    endpoint_points: dict[tuple[EndpointKind, str], Point2D] | None = None,
    *,
    base_points: tuple[Point2D, ...] = (),
    base_pad_radius_hu: float | None = None,
    base_pad_radii_hu: tuple[float | None, ...] = (),
    base_heights: tuple[float, ...] = (),
    base_auto_flags: tuple[bool, ...] = (),
    base_connected_flags: tuple[bool, ...] = (),
    resource_points: tuple[Point2D, ...] = (),
    resource_pad_radius_hu: float | None = None,
    resource_pad_radii_hu: tuple[float | None, ...] = (),
    resource_heights: tuple[float, ...] = (),
    plot_pads: tuple[tuple[Point2D, float], ...] = (),
    plot_heights: tuple[float, ...] = (),
    plot_base_indices: tuple[int | None, ...] = (),
    junction_points: tuple[Point2D, ...] = (),
    junction_radii_hu: tuple[float | None, ...] = (),
    junction_heights: tuple[float, ...] = (),
    endpoint_heights: dict[tuple[EndpointKind, str], float] | None = None,
    endpoint_radii: dict[tuple[EndpointKind, str], float] | None = None,
    symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    return_intent: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Form high terrain around the state's explicit route polylines.

    With ``base_pad_radius_hu`` each point in ``base_points`` gets a flat disc
    of that radius at corridor height, blended to the surroundings over the
    same distance again with a smoothstep (zero slope at both edges).  The
    same stamp, with ``resource_pad_radius_hu``, levels the build pad at each
    resource point (D-112).
    """

    pad_fields = _canyon_pad_fields(seed, world_width_hu, world_height_hu, sampling)
    warp_fields = organic_coordinate_warp(seed, world_width_hu, world_height_hu, sampling, symmetry="point")
    warp_dx, warp_dy = warp_fields

    distance = distance_to_routes(
        routes,
        world_width_hu,
        world_height_hu,
        sampling,
        endpoint_points,
    )
    raw_min_distance = distance  # minimum Euclidean distance to any route centerline
    centre_distance = distance  # distance to the governing corridor (edge-aware for mixed widths)
    if routes:
        widths = np.zeros(distance.shape, dtype=np.float64)
        best_ratio = np.full(distance.shape, np.inf, dtype=np.float64)
        best_distance = np.full(distance.shape, np.inf, dtype=np.float64)
        # Evaluate per-route normalized corridor-edge distance (d - w/2) / (w/2).
        # Bit-for-bit identical to min(d) when all routes share one width, and eliminates
        # cliff notches / pinching when wide and narrow routes meet at a junction.
        grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
        use_organic_routes = float(settings.slope_irregularity_hu) > 0.0
        # Domain-warped coordinates bend ruler-straight flank corridors into meandering natural canyons
        # while strictly keeping the unwarped route core (centre_distance <= widths / 2) 100% open.
        route_warp_scale = min(float(settings.slope_irregularity_hu) / 550.0, 0.85) if use_organic_routes else 0.0
        wx_grid = grid_x + route_warp_scale * warp_dx
        wy_grid = grid_y + route_warp_scale * warp_dy
        fillet_k = min(float(settings.slope_irregularity_hu) * 1.9, 980.0) if use_organic_routes else 0.0
        smin_edge = np.full(distance.shape, np.inf, dtype=np.float64)
        for route in sorted(routes, key=lambda item: item.route_id):
            route_distance = np.full(distance.shape, np.inf, dtype=np.float64)
            route_width = float(route.width_hu)
            half_w = max(route_width * 0.5, 1.0)
            segments = list(zip(route.points, route.points[1:]))
            if endpoint_points is not None:
                if route.start_endpoint is not None:
                    endpoint = endpoint_points.get(
                        (route.start_endpoint.kind, route.start_endpoint.node_id)
                    )
                    if endpoint is not None:
                        segments.insert(0, (endpoint, route.points[0]))
                if route.end_endpoint is not None:
                    endpoint = endpoint_points.get(
                        (route.end_endpoint.kind, route.end_endpoint.node_id)
                    )
                    if endpoint is not None:
                        segments.append((route.points[-1], endpoint))
            for first, second in segments:
                delta_x = second.x - first.x
                delta_y = second.y - first.y
                length_squared = delta_x * delta_x + delta_y * delta_y
                if length_squared == 0.0:
                    continue
                parameter = ((grid_x - first.x) * delta_x + (grid_y - first.y) * delta_y) / length_squared
                parameter = np.clip(parameter, 0.0, 1.0)
                projected_x = first.x + parameter * delta_x
                projected_y = first.y + parameter * delta_y
                route_distance = np.minimum(route_distance, np.hypot(grid_x - projected_x, grid_y - projected_y))
                if use_organic_routes:
                    w_param = np.clip(((wx_grid - first.x) * delta_x + (wy_grid - first.y) * delta_y) / length_squared, 0.0, 1.0)
                    w_px = first.x + w_param * delta_x
                    w_py = first.y + w_param * delta_y
                    seg_w_dist = np.hypot(wx_grid - w_px, wy_grid - w_py)
                    smin_edge = smooth_min(smin_edge, seg_w_dist - half_w, fillet_k)
            ratio = (route_distance - half_w) / half_w
            closer = ratio < best_ratio
            tied = ratio == best_ratio
            best_ratio = np.where(closer, ratio, best_ratio)
            best_distance = np.where(closer, route_distance, best_distance)
            widths = np.where(closer, route_width, np.where(tied, np.maximum(widths, route_width), widths))
        centre_distance = best_distance
        distance = best_distance
        if use_organic_routes:
            # Blend smoothly from unwarped guaranteed corridor core into domain-warped smooth-min canyon walls!
            radius = np.maximum(widths / 2.0, 1.0)
            smin_warped = smin_edge + radius
            core_blend = _smoothstep((centre_distance - radius * 0.85) / np.maximum(radius * 0.75, 128.0))
            # Never narrow the playable corridor below radius; allow natural river bends & corner fillets outside.
            organic_d = np.minimum(smin_warped, centre_distance) * (1.0 - 0.35 * core_blend) + smin_warped * (0.35 * core_blend)
            distance = np.where(centre_distance <= radius, centre_distance, np.maximum(organic_d, radius))
            distance = irregular_distance(
                distance, widths, seed, float(settings.slope_irregularity_hu),
                world_width_hu, world_height_hu, sampling,
            )
        if settings.wall_roughness_hu > 0.0:
            # D-123: buttresses and gullies in the wall face; the floor radius is never undercut.
            ridges = rock_ridges(seed, world_width_hu, world_height_hu, sampling)
            radius = np.maximum(widths / 2.0, 1.0)
            ramp = np.clip((distance - radius) / (radius * 0.25), 0.0, 1.0)
            distance = np.maximum(distance + float(settings.wall_roughness_hu) * ridges * ramp, radius)
        factor = corridor_factor(distance, widths, settings.wall_shape)
    else:
        factor = np.zeros(distance.shape, dtype=np.float64)

    outside_noise = normalized_terrain_noise(
        seed,
        sampling.grid_width,
        sampling.grid_height,
        settings.variation,
    )
    noise_strength = 0.04 if settings.variation.value == "SMOOTH" else 0.14
    resolved_base_r_opt = tuple(
        float(base_pad_radii_hu[i])
        if (i < len(base_pad_radii_hu) and base_pad_radii_hu[i] is not None)
        else (float(base_pad_radius_hu) if base_pad_radius_hu is not None else None)
        for i in range(len(base_points))
    )
    resolved_res_r_opt = tuple(
        float(resource_pad_radii_hu[i])
        if (i < len(resource_pad_radii_hu) and resource_pad_radii_hu[i] is not None)
        else (float(resource_pad_radius_hu) if resource_pad_radius_hu is not None else None)
        for i in range(len(resource_points))
    )
    protected_stamps: list[tuple[Point2D, float]] = []
    for point, r_opt in zip(base_points, resolved_base_r_opt):
        protected_stamps.append((point, max(r_opt if r_opt is not None else 0.0, 1280.0)))
    for point, r_opt in zip(resource_points, resolved_res_r_opt):
        if r_opt is not None and r_opt > 0.0:
            protected_stamps.append((point, r_opt))
    protected_stamps.extend((point, float(radius)) for point, radius in plot_pads)

    openings = canyon_vista_openings(world_width_hu, world_height_hu, seed, base_points=base_points)
    route_keep_clear: np.ndarray | None = None
    if routes and min(float(world_width_hu), float(world_height_hu)) >= VISTA_MIN_MAP_DIM_HU:
        # Keep large inward rock promontories from ever narrowing active route corridors.
        r_half = np.maximum(widths * 0.5, 64.0)
        route_keep_clear = 1.0 - _smoothstep((centre_distance - r_half * 1.10) / np.maximum(r_half * 0.75, 128.0))
    wall = perimeter_wall_mask(
        seed,
        world_width_hu,
        world_height_hu,
        sampling,
        openings=openings,
        protected_stamps=tuple(protected_stamps),
        pad_fields=pad_fields,
        warp_fields=warp_fields,
        route_keep_clear=route_keep_clear,
    )
    gx_w, gy_w = world_grid(world_width_hu, world_height_hu, sampling)
    to_edge_w = np.minimum(world_width_hu / 2.0 - np.abs(gx_w), world_height_hu / 2.0 - np.abs(gy_w))
    # Keep full asymmetric organic alcove shaping around ALL bases, build plots, barracks spots,
    # and outer resource nodes. Yield softly on the outer perimeter cliff talus behind large bases
    # (wall_damp) while letting smaller resource/barracks/plot pads stay fully non-circular right up
    # to the outer cliff crest (small_wall_damp).
    edge_t = np.clip((to_edge_w - 2200.0) / 850.0, 0.0, 1.0)
    edge_smooth = edge_t * edge_t * (3.0 - 2.0 * edge_t)
    wall_sym = np.maximum(wall, wall[::-1, ::-1])
    wall_damp = np.clip(1.0 - wall_sym / 0.08, 0.0, 1.0) * edge_smooth
    small_edge_t = np.clip((to_edge_w - 680.0) / 720.0, 0.0, 1.0)
    small_wall_damp = np.clip(1.0 - wall_sym / 0.25, 0.0, 1.0) * (small_edge_t * small_edge_t * (3.0 - 2.0 * small_edge_t))

    resolved_base_heights = tuple(
        float(base_heights[idx]) if idx < len(base_heights) else 0.0
        for idx in range(len(base_points))
    )
    resolved_resource_heights = tuple(
        float(resource_heights[idx]) if idx < len(resource_heights) else 0.0
        for idx in range(len(resource_points))
    )
    resolved_plot_heights = tuple(
        float(plot_heights[idx]) if idx < len(plot_heights) else 0.0
        for idx in range(len(plot_pads))
    )
    resolved_junction_specs: list[tuple[Point2D, float, float]] = []
    for idx, pt in enumerate(junction_points):
        custom_r = junction_radii_hu[idx] if idx < len(junction_radii_hu) else None
        eff_r = float(custom_r) if custom_r is not None else float(settings.junction_basin_radius_hu)
        jh = float(junction_heights[idx]) if idx < len(junction_heights) else 0.0
        resolved_junction_specs.append((pt, eff_r, jh))

    resolved_base_auto = tuple(
        bool(base_auto_flags[idx]) if idx < len(base_auto_flags) else True
        for idx in range(len(base_points))
    )
    resolved_base_connected = tuple(
        bool(base_connected_flags[idx]) if idx < len(base_connected_flags) else True
        for idx in range(len(base_points))
    )
    base_is_isolated_auto = tuple(
        auto and not conn for auto, conn in zip(resolved_base_auto, resolved_base_connected)
    )
    has_isolated_auto_bases = any(base_is_isolated_auto)
    resolved_plot_base_indices = tuple(
        plot_base_indices[idx] if idx < len(plot_base_indices) else None
        for idx in range(len(plot_pads))
    )
    plot_is_isolated_auto = tuple(
        (b_idx is not None and 0 <= b_idx < len(base_is_isolated_auto) and base_is_isolated_auto[b_idx])
        for b_idx in resolved_plot_base_indices
    )
    isolated_base_ep_keys: set[tuple[EndpointKind, str]] = set()
    if has_isolated_auto_bases and endpoint_points:
        for idx, pt in enumerate(base_points):
            if not base_is_isolated_auto[idx]:
                continue
            for key, ep_pt in endpoint_points.items():
                if (
                    key[0] is EndpointKind.BASE
                    and math.hypot(float(ep_pt.x) - float(pt.x), float(ep_pt.y) - float(pt.y)) <= 1e-3
                ):
                    isolated_base_ep_keys.add(key)
    valley_endpoint_heights = (
        {k: v for k, v in endpoint_heights.items() if k not in isolated_base_ep_keys}
        if (endpoint_heights and isolated_base_ep_keys)
        else endpoint_heights
    )
    valley_base_points = (
        tuple(pt for pt, iso in zip(base_points, base_is_isolated_auto) if not iso)
        if has_isolated_auto_bases
        else base_points
    )
    valley_base_heights = (
        tuple(bh for bh, iso in zip(resolved_base_heights, base_is_isolated_auto) if not iso)
        if has_isolated_auto_bases
        else resolved_base_heights
    )
    valley_plot_heights = (
        tuple(ph for ph, iso in zip(resolved_plot_heights, plot_is_isolated_auto) if not iso)
        if has_isolated_auto_bases
        else resolved_plot_heights
    )

    all_node_heights = [0.0, *valley_base_heights, *resolved_resource_heights, *valley_plot_heights, *(jh for _pt, _r, jh in resolved_junction_specs)]
    if valley_endpoint_heights:
        all_node_heights.extend(float(v) for v in valley_endpoint_heights.values())
    has_custom_heights = any(abs(h) > 1e-6 for h in all_node_heights)
    floor_min = min(0.0, min(all_node_heights))

    valley_base_radii = (
        tuple(r for r, iso in zip(resolved_base_r_opt, base_is_isolated_auto) if not iso)
        if has_isolated_auto_bases
        else resolved_base_r_opt
    )
    pads = np.zeros(distance.shape, dtype=np.float64)
    if valley_base_points:
        vb_by_r: dict[float, list[Point2D]] = {}
        for pt, r_opt in zip(valley_base_points, valley_base_radii):
            if r_opt is not None and r_opt > 0.0:
                vb_by_r.setdefault(r_opt, []).append(pt)
        for r_val, pts in vb_by_r.items():
            pads = np.maximum(
                pads,
                _canyon_organic_pad_factor(
                    tuple(pts), r_val, world_width_hu, world_height_hu, sampling,
                    seed=seed, pad_fields=pad_fields, warp_fields=warp_fields, sharp=False, outward_damp=wall_damp,
                ),
            )
    if resource_points:
        res_by_r: dict[float, list[Point2D]] = {}
        for pt, r_opt in zip(resource_points, resolved_res_r_opt):
            if r_opt is not None and r_opt > 0.0:
                res_by_r.setdefault(r_opt, []).append(pt)
        for r_val, pts in res_by_r.items():
            pads = np.maximum(
                pads,
                _canyon_organic_pad_factor(
                    tuple(pts), r_val, world_width_hu, world_height_hu, sampling,
                    seed=seed, pad_fields=pad_fields, warp_fields=warp_fields, sharp=False, outward_damp=small_wall_damp,
                ),
            )
    for plot_idx, (plot_point, plot_radius) in enumerate(plot_pads):  # build plots (D-112 stage 3): same stamp, own radius
        if plot_is_isolated_auto[plot_idx]:
            continue
        plot_damp = wall_damp if float(plot_radius) > 1280.0 else small_wall_damp
        pads = np.maximum(
            pads,
            _canyon_organic_pad_factor(
                (plot_point,), float(plot_radius), world_width_hu, world_height_hu, sampling,
                seed=seed, pad_fields=pad_fields, warp_fields=warp_fields, sharp=False, outward_damp=plot_damp,
            ),
        )
    for j_point, j_radius, _jh in resolved_junction_specs:
        if j_radius > 0.0:
            # Carve junction basins into the canyon rock walls before roughness/erosion/terracing so
            # surrounding rock strata form organically around the junction instead of cookie-cutter circles.
            j_damp = wall_damp if j_radius > 1280.0 else small_wall_damp
            pads = np.maximum(
                pads,
                _canyon_organic_pad_factor(
                    (j_point,), j_radius, world_width_hu, world_height_hu, sampling,
                    seed=seed, pad_fields=pad_fields, warp_fields=warp_fields, sharp=False, outward_damp=j_damp,
                ),
            )
    play_factor = factor
    vista_cut: np.ndarray | None = None
    if openings:
        gx_v, gy_v = world_grid(world_width_hu, world_height_hu, sampling)
        vista_cut = vista_opening_mask(gx_v, gy_v, world_width_hu, world_height_hu, openings)
        # Carve a broad, gentle mountain pass saddle (~24% wall height at the rim) rather than
        # a sheer Z=0 canal cut, so the player looks over a natural crest into the 3D skybox valley.
        factor = np.maximum(factor, vista_cut * (1.0 - VISTA_SADDLE_HEIGHT_FRACTION))
    # Smooth-union corridor & pad alcoves when organic shaping is active (eliminates sharp junctions/spokes!).
    if float(settings.slope_irregularity_hu) > 0.0:
        merged_open = 1.0 - np.clip(smooth_min(1.0 - factor, 1.0 - pads, 0.28), 0.0, 1.0)
        factor = merged_open * (1.0 - wall)
        play_open = 1.0 - np.clip(smooth_min(1.0 - play_factor, 1.0 - pads, 0.28), 0.0, 1.0)
        play_factor = play_open * (1.0 - wall)
    else:
        factor = np.maximum(factor, pads) * (1.0 - wall)
        play_factor = np.maximum(play_factor, pads) * (1.0 - wall)
    pads = pads * (1.0 - wall)
    normalized_height = np.clip((1.0 - factor) + outside_noise * noise_strength * (1.0 - factor), 0.0, 1.0)
    floor_base_z = np.zeros(distance.shape, dtype=np.float64)
    if has_custom_heights:
        base_node_stamps: list[tuple[Point2D, float, float]] = []
        for pt, r_opt, bh in zip(valley_base_points, valley_base_radii, valley_base_heights):
            base_node_stamps.append((pt, r_opt if (r_opt is not None and r_opt > 0.0) else 1280.0, bh))
        for pt, r_opt, rh in zip(resource_points, resolved_res_r_opt, resolved_resource_heights):
            base_node_stamps.append((pt, r_opt if (r_opt is not None and r_opt > 0.0) else 512.0, rh))
        for plot_idx, ((pt, pr), ph) in enumerate(zip(plot_pads, resolved_plot_heights)):
            if plot_is_isolated_auto[plot_idx]:
                continue
            base_node_stamps.append((pt, float(pr), ph))
        for j_point, j_radius, jh in resolved_junction_specs:
            base_node_stamps.append((j_point, max(j_radius, 384.0), jh))
        floor_base_z = _compute_canyon_floor_base_z(
            gx_w,
            gy_w,
            routes,
            endpoint_points,
            valley_endpoint_heights,
            tuple(base_node_stamps),
            endpoint_radii=endpoint_radii,
        )
        terrain_h = float(settings.terrain_height_hu)
        wall_top = np.clip(1.0 + outside_noise * noise_strength, 0.0, 1.0) * terrain_h
        min_wall_above = min(terrain_h, 384.0) if terrain_h > 0.0 else 0.0
        wall_z = np.maximum(wall_top, floor_base_z + min_wall_above)
        heights = floor_base_z * factor + wall_z * (1.0 - factor)
    else:
        heights = normalized_height * float(settings.terrain_height_hu)

    # Compute exact clearance outside all route corridors and flat pads so interior terrain
    # islands are shaped into width-proportional stepped mesas & low rocky ridges (never pointy cones).
    route_clear_dist_hu: np.ndarray | None = None
    if routes and float(settings.terrain_height_hu) > 0.0:
        route_clear_dist_hu = np.maximum(centre_distance - widths * 0.5, 0.0)
        if has_isolated_auto_bases:
            all_pad_clear_specs: list[tuple[Point2D, float]] = []
            for point, r_opt in zip(valley_base_points, valley_base_radii):
                all_pad_clear_specs.append((point, max(r_opt if r_opt is not None else 0.0, 1280.0)))
            for point, r_opt in zip(resource_points, resolved_res_r_opt):
                if r_opt is not None and r_opt > 0.0:
                    all_pad_clear_specs.append((point, r_opt))
            for plot_idx, (point, radius) in enumerate(plot_pads):
                if not plot_is_isolated_auto[plot_idx]:
                    all_pad_clear_specs.append((point, float(radius)))
        else:
            all_pad_clear_specs = list(protected_stamps)
        for j_point, j_radius, _jh in resolved_junction_specs:
            if j_radius > 0.0:
                all_pad_clear_specs.append((j_point, j_radius))
        for p_pt, p_rad in all_pad_clear_specs:
            if p_rad > 0.0:
                d_pad_clr = np.maximum(np.hypot(gx_w - float(p_pt.x), gy_w - float(p_pt.y)) - float(p_rad), 0.0)
                route_clear_dist_hu = np.minimum(route_clear_dist_hu, d_pad_clr)
        heights = shape_inner_islands_as_mesas(
            heights,
            floor_base_z,
            route_clear_dist_hu,
            wall,
            world_width_hu,
            world_height_hu,
            sampling,
            terrain_height_hu=float(settings.terrain_height_hu),
            seed=seed,
            symmetry="point",
        )
    relief_lift: np.ndarray | float = 0.0
    if settings.floor_relief_hu > 0.0:
        # D-116: swells on the corridor floor only (weight factor^2 fades to 0 on the walls); pads stay level.
        relief = smooth_value_noise(
            seed, 31, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height,
            float(settings.floor_relief_wavelength_hu),
        )
        # Point-symmetric like the layouts the editor produces (core/build_plots.py), so neither team gets the
        # smoother or rougher half; the average of the field and its rotation is re-stretched around 0.5.
        relief = np.clip(0.5 + (0.5 * (relief + relief[::-1, ::-1]) - 0.5) * RELIEF_SYMMETRY_GAIN, 0.0, 1.0)
        stamps = tuple((point, r_opt) for point, r_opt in zip(base_points, resolved_base_r_opt) if r_opt is not None and r_opt > 0.0)
        stamps += tuple((point, r_opt) for point, r_opt in zip(resource_points, resolved_res_r_opt) if r_opt is not None and r_opt > 0.0)
        stamps += tuple((point, float(radius)) for point, radius in plot_pads)
        pad_weight = relief_pad_weight(
            stamps, world_width_hu, world_height_hu, sampling,
            seed=seed, pad_fields=pad_fields, warp_fields=warp_fields,
        )
        # Keep floor relief strictly outside the organic flat clearing of every protected pad.
        for pt, r in stamps:
            p_damp = wall_damp if float(r) > 1280.0 else small_wall_damp
            org = _canyon_organic_pad_factor(
                (pt,), r, world_width_hu, world_height_hu, sampling,
                seed=seed, pad_fields=pad_fields, warp_fields=warp_fields, sharp=True, outward_damp=p_damp,
            )
            pad_weight = np.minimum(pad_weight, 1.0 - org * p_damp)
        relief_lift = float(settings.floor_relief_hu) * relief * factor * factor * pad_weight
        heights = heights + relief_lift
    # Never classify the decorative 3D-skybox vista pass at the map border as playable intent.
    intent = play_factor >= 0.5
    # D-122: smooth everything, then flatten open junction basins and the protected pads back to target levels.
    stamps_with_z: list[tuple[Point2D, float, float]] = []
    for j_point, j_radius, jh in resolved_junction_specs:
        if j_radius > 0.0:
            stamps_with_z.append((j_point, j_radius, jh))
    if settings.smoothing_sigma_hu > 0.0:
        heights = gaussian_smooth(heights, float(settings.smoothing_sigma_hu), world_width_hu, world_height_hu)
        for point, r_opt, bh in zip(valley_base_points, valley_base_radii, valley_base_heights):
            if r_opt is not None and r_opt > 0.0:
                stamps_with_z.append((point, r_opt, bh))
            elif has_custom_heights and abs(bh) > 1e-6:
                stamps_with_z.append((point, 1280.0, bh))
        for point, r_opt, rh in zip(resource_points, resolved_res_r_opt, resolved_resource_heights):
            if r_opt is not None and r_opt > 0.0:
                stamps_with_z.append((point, r_opt, rh))
        stamps_with_z += [
            (point, float(radius), ph)
            for plot_idx, ((point, radius), ph) in enumerate(zip(plot_pads, resolved_plot_heights))
            if not plot_is_isolated_auto[plot_idx]
        ]
    elif has_custom_heights:
        # Ensure nodes with custom base_height are always embedded at their exact elevation even with sigma=0.
        for point, r_opt, bh in zip(valley_base_points, valley_base_radii, valley_base_heights):
            if abs(bh) > 1e-6:
                stamps_with_z.append((point, r_opt if (r_opt is not None and r_opt > 0.0) else 1280.0, bh))
        for point, r_opt, rh in zip(resource_points, resolved_res_r_opt, resolved_resource_heights):
            if r_opt is not None and r_opt > 0.0 and abs(rh) > 1e-6:
                stamps_with_z.append((point, r_opt, rh))
        for plot_idx, ((point, radius), ph) in enumerate(zip(plot_pads, resolved_plot_heights)):
            if not plot_is_isolated_auto[plot_idx] and abs(ph) > 1e-6:
                stamps_with_z.append((point, float(radius), ph))
        for j_point, j_radius, jh in resolved_junction_specs:
            if j_radius <= 0.0 and abs(jh) > 1e-6:
                stamps_with_z.append((j_point, 384.0, jh))
    stamps = [(pt, r) for pt, r, _z in stamps_with_z]
    if settings.wall_roughness_hu > 0.0:
        ridges = rock_ridges(seed, world_width_hu, world_height_hu, sampling)
        # Domain-warped Worley rock-fracture massifs break up flat gray plateaus into authentic canyon geology!
        _, worley_edge = worley_cellular_field(
            seed, 863, world_width_hu, world_height_hu, sampling,
            cell_size_hu=3400.0, symmetry="point", warp_fields=warp_fields, warp_gain=0.60,
        )
        rock_massif = 0.58 * ridges + 0.42 * ((worley_edge - 0.32) * 1.45)
        # Keep outer map border crest strictly >= baseline plateau height so closed borders never dip,
        # and prevent negative rock-fracture dips right at the cliff foot (which dig route-edge ditches).
        crest_safe = _smoothstep((to_edge_w - 192.0) / 384.0)
        foot_safe = _smoothstep((1.0 - factor - 0.04) / 0.14)
        neg_allow = crest_safe * foot_safe
        massif_delta = np.where(neg_allow < 0.99, np.maximum(rock_massif, 0.0) * (1.0 - neg_allow) + rock_massif * neg_allow, rock_massif)
        heights = np.maximum(heights + float(settings.wall_roughness_hu) * massif_delta * (1.0 - factor), floor_min)
    if settings.wall_erosion_hu > 0.0:
        # Multi-pass analytical Stream-Power fluvial erosion + thermal talus weathering strictly off corridor floors!
        # Start smoothly above the cliff foot so gullies never carve V-ditches along route edges.
        rim_lock = _smoothstep((to_edge_w - 128.0) / 320.0)
        erode_mask = np.where(factor >= 0.99, 0.0, (1.0 - _smoothstep((factor - 0.72) / 0.27)) * rim_lock)
        heights = stream_power_erosion(
            heights,
            world_width_hu,
            world_height_hu,
            erode_mask,
            strength_hu=float(settings.wall_erosion_hu) * 1.35,
            passes=3,
            talus_angle_deg=44.0,
            symmetry="point",
            min_height_hu=floor_min,
        )
    if settings.wall_terrace_hu > 0.0:
        step = float(settings.wall_terrace_hu)
        drift = smooth_value_noise(
            seed, 89, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 2200.0
        )
        shelves = np.maximum(terraced(heights, step, 0.5 * step * (drift + drift[::-1, ::-1])), floor_min)
        # Blend terrace shelves smoothly above the cliff foot (preserving steep upper walls while
        # preventing a hard drop into a cliff-foot trench at factor == 0.99).
        terrace_w = _smoothstep((1.0 - factor - 0.01) / 0.06)
        heights = heights * (1.0 - terrace_w) + shelves * terrace_w
    if route_clear_dist_hu is not None and float(settings.terrain_height_hu) > 0.0:
        # Re-enforce the width-proportional mesa/ridge ceiling softly after roughness/erosion/terracing
        # so rocky wall relief never re-inflates narrow divider islands into sharp sugarloaf spires.
        def _shape_islands(field: np.ndarray) -> np.ndarray:
            return shape_inner_islands_as_mesas(
                field,
                floor_base_z,
                route_clear_dist_hu,
                wall,
                world_width_hu,
                world_height_hu,
                sampling,
                terrain_height_hu=float(settings.terrain_height_hu),
                seed=seed,
                symmetry="point",
            )

        shaped = _shape_islands(heights)
        if return_intent and settings.floor_relief_hu > 0.0:
            # The mesa ceiling compresses the swells; keep only the lift that survives it.
            relief_lift = shaped - _shape_islands(heights - relief_lift)
        heights = shaped
    if settings.floor_hills_hu > 0.0 and routes:
        # Mounds only on open ground: the route centre lane and every pad or basin stay flat.
        # Taper smoothly into the cliff foot (instead of a hard binary cutoff at factor == 0.99)
        # so roadside berms never drop vertically into a cliff-foot ditch!
        clear = np.maximum(widths * 0.2, HILL_LANE_HALF_HU)  # beyond one raster cell of the route centre
        lane = np.clip((np.minimum(centre_distance, raw_min_distance) - clear) / np.maximum(widths * 0.3, 1.0), 0.0, 1.0)
        open_ground = _smoothstep((factor - 0.88) / 0.10)
        keep_flat = pads
        for point, radius in stamps:
            keep_flat = np.maximum(
                keep_flat,
                _canyon_organic_pad_factor(
                    (point,), radius, world_width_hu, world_height_hu, sampling,
                    seed=seed, pad_fields=pad_fields, warp_fields=warp_fields, sharp=False,
                ),
            )
        mounds = floor_mounds(seed, world_width_hu, world_height_hu, sampling)
        heights = heights + float(settings.floor_hills_hu) * mounds * lane * open_ground * (1.0 - keep_flat)
    if settings.floor_detail_hu > 0.0:
        from .primitives import grade_clamp_along_mask, playable_floor_detail

        detail = playable_floor_detail(seed, world_width_hu, world_height_hu, sampling, symmetry="point")
        detail_stamps: list[tuple[Point2D, float]] = []
        for point, r_opt in zip(base_points, resolved_base_r_opt):
            if r_opt is not None and r_opt > 0.0:
                detail_stamps.append((point, r_opt))
        for point, r_opt in zip(resource_points, resolved_res_r_opt):
            if r_opt is not None and r_opt > 0.0:
                detail_stamps.append((point, r_opt))
        detail_stamps += [(point, float(radius)) for point, radius in plot_pads]
        for j_point, j_radius, _jh in resolved_junction_specs:
            if j_radius > 0.0:
                detail_stamps.append((j_point, j_radius))
        detail_pad_weight = relief_pad_weight(
            tuple(detail_stamps), world_width_hu, world_height_hu, sampling,
            seed=seed, pad_fields=pad_fields, warp_fields=warp_fields,
        )
        for pt, r in detail_stamps:
            p_damp = wall_damp if float(r) > 1280.0 else small_wall_damp
            org = _canyon_organic_pad_factor(
                (pt,), r, world_width_hu, world_height_hu, sampling,
                seed=seed, pad_fields=pad_fields, warp_fields=warp_fields, sharp=True, outward_damp=p_damp,
            )
            detail_pad_weight = np.minimum(detail_pad_weight, 1.0 - org * p_damp)
        heights = heights + float(settings.floor_detail_hu) * detail * (play_factor * play_factor) * detail_pad_weight
        if routes:
            route_grade_mask = np.clip(
                1.0 - (centre_distance - widths * 0.55) / np.maximum(widths * 0.45, 1.0), 0.0, 1.0
            )
            heights = grade_clamp_along_mask(
                heights, world_width_hu, world_height_hu, route_grade_mask, max_slope_degrees=15.0, iterations=14
            )
    if settings.edge_ridge_hu > 0.0:
        ridge = edge_ridge(seed, world_width_hu, world_height_hu, sampling, openings=openings)
        outer_weight = np.maximum((factor <= 0.0).astype(np.float64) * (1.0 - pads), wall)
        heights = heights + float(settings.edge_ridge_hu) * ridge * outer_weight
    if float(settings.terrain_height_hu) > 0.0 and float(wall.max()) > 0.0:
        relief_scale = min(1.2, float(settings.terrain_height_hu) / 1536.0)
        heights = np.maximum(
            heights
            + perimeter_wall_relief(
                seed, world_width_hu, world_height_hu, sampling, wall, amplitude_hu=PERIMETER_RELIEF_DEPTH_HU * relief_scale
            ),
            floor_min,
        )
    # Embed every protected base, resource, plot, and junction pad to its exact target floor level
    # via harmonic PDE diffusion + organic alcove mask, releasing cleanly where outer cliffs rise.
    if routes:
        on_route = np.clip(1.0 - (centre_distance - widths / 2.0) / np.maximum(widths / 2.0, 1.0), 0.0, 1.0)
    else:
        on_route = np.zeros(heights.shape, dtype=np.float64)
    wall_r = np.clip(wall / 0.10, 0.0, 1.0)
    wall_release = wall_r * wall_r * (3.0 - 2.0 * wall_r)
    pad_protect = np.zeros(heights.shape, dtype=bool)
    stamp_reach_scales: list[float] | None = None
    stamp_is_isolated: list[bool] = [False] * len(stamps_with_z)
    embed_anchor_mask = wall_release
    if has_isolated_auto_bases:
        adaptive_base_targets = resolve_adaptive_base_heights(
            heights,
            world_width_hu,
            world_height_hu,
            base_points,
            resolved_base_heights,
            resolved_base_auto,
            resolved_base_connected,
            default_floor_z_hu=0.0,
            symmetry_mode=symmetry_mode,
        )
        stamp_reach_scales = [0.58] * len(stamps_with_z)
        for idx, (point, bh, r_opt, is_iso) in enumerate(zip(base_points, resolved_base_heights, resolved_base_r_opt, base_is_isolated_auto)):
            if not is_iso:
                continue
            if r_opt is not None and r_opt > 0.0:
                iso_r = r_opt
            elif abs(bh) > 1e-6:
                iso_r = 1280.0
            else:
                continue
            stamps_with_z.append((point, iso_r, adaptive_base_targets[idx]))
            stamp_reach_scales.append(2.4)
            stamp_is_isolated.append(True)
        for plot_idx, ((point, radius), is_iso) in enumerate(zip(plot_pads, plot_is_isolated_auto)):
            if not is_iso:
                continue
            b_idx = resolved_plot_base_indices[plot_idx]
            assert b_idx is not None
            stamps_with_z.append((point, float(radius), adaptive_base_targets[b_idx]))
            stamp_reach_scales.append(2.4)
            stamp_is_isolated.append(True)
        stamps = [(pt, r) for pt, r, _z in stamps_with_z]
        if stamps_with_z:
            floor_min = min(floor_min, *(z for _pt, _r, z in stamps_with_z))
            iso_env = np.zeros(heights.shape, dtype=np.float64)
            for (pt, rad, _tz), is_iso in zip(stamps_with_z, stamp_is_isolated):
                if not is_iso or rad <= 0.0:
                    continue
                d_iso = np.hypot(gx_w - float(pt.x), gy_w - float(pt.y))
                env_i = 1.0 - _smoothstep((d_iso - rad * 1.35) / max(rad * 1.85, 640.0))
                iso_env = np.maximum(iso_env, env_i)
            embed_anchor_mask = wall_release * (1.0 - iso_env)
    if stamps_with_z:
        heights = harmonic_embed_pads(
            heights,
            tuple(stamps_with_z),
            world_width_hu,
            world_height_hu,
            sampling,
            seed=seed,
            symmetry="point",
            pad_fields=pad_fields,
            warp_fields=warp_fields,
            anchor_mask=embed_anchor_mask,
            outward_damp=wall_damp,
            compact_outward_damp=small_wall_damp,
            reach_scale=0.58,
            reach_scales=tuple(stamp_reach_scales) if stamp_reach_scales is not None else None,
            outward_scale=0.80,
        )
        heights = np.maximum(heights, floor_min)
        for (point, radius, _target_z), is_iso in zip(stamps_with_z, stamp_is_isolated):
            p_damp = wall_damp if float(radius) > 1280.0 else small_wall_damp
            org = _canyon_organic_pad_factor(
                (point,), radius, world_width_hu, world_height_hu, sampling,
                seed=seed, pad_fields=pad_fields, warp_fields=warp_fields, sharp=True, outward_damp=p_damp,
            ) * (1.0 - embed_anchor_mask)
            if is_iso:
                pad_protect |= (org >= 0.5) | (np.hypot(gx_w - float(point.x), gy_w - float(point.y)) <= float(radius))
                cx = int(round(np.clip((float(point.x) + world_width_hu * 0.5) / max(world_width_hu, 1.0) * (sampling.grid_width - 1), 0, sampling.grid_width - 1)))
                cy = int(round(np.clip((float(point.y) + world_height_hu * 0.5) / max(world_height_hu, 1.0) * (sampling.grid_height - 1), 0, sampling.grid_height - 1)))
                if bool(intent[cy, cx]):
                    intent = intent | (org >= 0.5)
            else:
                pad_protect |= org >= 0.5
                intent = intent | (org >= 0.5)

    # Post-smoothing protected route carve + symmetric road shoulder pass:
    # ensures narrow side routes (256-384 HU) beside tall cliffs stay continuously walkable
    # and both sides of every road transition symmetrically without one-sided cliff drop-offs.
    route_walkable = np.zeros(heights.shape, dtype=bool)
    if routes and (settings.smoothing_sigma_hu > 0.0 or has_custom_heights or any(float(r.width_hu) <= 512.0 for r in routes)):
        from .road import carve_protected_routes

        pre_road_heights = heights.copy()
        canyon_ep_heights: dict[tuple[EndpointKind, str], float] = {}
        if valley_endpoint_heights:
            canyon_ep_heights.update({k: float(v) for k, v in valley_endpoint_heights.items()})
        heights, route_walkable = carve_protected_routes(
            heights,
            routes,
            world_width_hu,
            world_height_hu,
            sampling,
            endpoint_points,
            endpoint_heights=canyon_ep_heights if canyon_ep_heights else None,
            endpoint_radii=endpoint_radii,
            protected_pads=tuple(stamps),
            max_longitudinal_slope_deg=float(settings.route_ramp_max_slope_deg or 20.0),
            shoulder_slope_deg=34.0,
            preserve_gentle_wide_floor=True,
        )
        # Keep flat base/resource/build-plot cores strictly at their harmonically embedded pad height
        # so nearby wide-route swells never tilt building footprints or resource pads off level.
        flat_pad_specs: list[tuple[Point2D, float]] = []
        for pt, r_opt, bh in zip(base_points, resolved_base_r_opt, resolved_base_heights):
            if r_opt is not None and r_opt > 0.0:
                flat_pad_specs.append((pt, r_opt))
            elif has_custom_heights and abs(bh) > 1e-6:
                flat_pad_specs.append((pt, 1280.0))
        for pt, r_opt in zip(resource_points, resolved_res_r_opt):
            if r_opt is not None and r_opt > 0.0:
                flat_pad_specs.append((pt, r_opt))
        flat_pad_specs.extend((pt, float(rad)) for pt, rad in plot_pads)
        if flat_pad_specs:
            pad_pin = np.zeros(heights.shape, dtype=np.float64)
            for pt, rad in flat_pad_specs:
                if rad <= 0.0:
                    continue
                d_pad = np.hypot(gx_w - float(pt.x), gy_w - float(pt.y))
                pin = 1.0 - _smoothstep((d_pad - rad * 0.65) / max(rad * 0.35, 96.0))
                pad_pin = np.maximum(pad_pin, pin)
            heights = heights * (1.0 - pad_pin) + pre_road_heights * pad_pin
        intent = intent | route_walkable

    # Smooth isolated single-vertex spikes/pits on high walls and fill narrow V-shaped cliff-foot
    # ditches along route edges while keeping protected pads and route centerlines strictly untouched.
    route_center_protect = (
        (centre_distance <= np.maximum(widths * 0.30, 256.0)) | route_walkable
        if routes
        else np.zeros(heights.shape, dtype=bool)
    )
    # Fill narrow V-shaped ditches along the corridor/cliff-foot edge (factor >= 0.72) while keeping
    # protected pads, route centerlines, and steep upper canyon walls (factor < 0.72) untouched.
    cliff_foot_zone = factor >= 0.72
    heights = _fill_cliff_foot_ditches(heights, pad_protect | route_center_protect, zone_mask=cliff_foot_zone, iterations=8)
    floor_protect = (factor >= 0.98) | pad_protect | (on_route >= 0.5) | route_walkable
    cell_spacing = 0.5 * (
        float(world_width_hu) / max(sampling.grid_width - 1, 1)
        + float(world_height_hu) / max(sampling.grid_height - 1, 1)
    )
    heights = _smooth_wall_creases(heights, floor_protect, min_height_hu=floor_min, cell_spacing_hu=cell_spacing)
    if return_intent:
        # Intended play area (D-103): corridor floors, organic pad alcoves, and gentle lower talus
        # slopes (aligned with final smooth walls so walkability never creates 1-cell foot spikes),
        # while keeping the clipped outer 3D-skybox vista pass unwalkable.
        if float(settings.terrain_height_hu) > 0.0:
            # Floor swells must not decide walkability: measure the landform below the relief, otherwise
            # a gentle divider hill crosses the cap and the walkability pass raises it into a cliff.
            low_talus = (heights - relief_lift - floor_base_z) <= 0.22 * float(settings.terrain_height_hu)
            if vista_cut is not None:
                low_talus = low_talus & ((vista_cut < 0.15) | (play_factor >= 0.5))
            intent = intent | low_talus
        return heights, intent
    return heights
