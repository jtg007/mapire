"""High-end procedural Islands (Tropical Archipelago) landscape generator (pure NumPy).

Synthesizes a point-symmetric tropical/volcanic archipelago directly from the
layout graph using a metric signed coastal distance field (in Hammer Units) so
every island shoreline reads like a real ocean island:

- 360-degree open ocean at ``ISLANDS_WATER_LEVEL_HU`` with a two-tier submarine
  profile (broad shallow turquoise coral shelf tapering smoothly to deep pelagic
  seabed) continuing seamlessly into the 360-degree 3D-skybox ocean.
- Distinct, organically shaped islands (harbor base islands, resource islets,
  flank/center islands) combined with associative, exact-symmetry Log-Sum-Exp
  smooth-min SDF unions so bays, coves, sweeping sandy capes, and peninsulas
  curve naturally without circular stamps or sheer perimeter cliff walls.
- Single-curve geomorphological beach-to-meadow rise (``~6°–13°``) wrapping bays,
  coves, and spits continuously with zero mid-beach bevel steps or perimeter
  cliff collars, rising organically inland into lush vegetated volcanic hills,
  sheltered rear harbor ridges, and selective rocky coastal headlands.
- Routes crossing open water form sleek, natural golden sandy spits / tidal
  sandbars strictly above sea level with gentle beach skirts on both sides
  rather than steep cliff-walled highways.
- Uninhabited outer volcanic islets and elongated coral cays share the exact
  same metric coastal SDF so they rise organically from shallow turquoise reef
  aprons into golden beaches and lush volcanic peaks.
"""

from __future__ import annotations

import math

import numpy as np

from ..layout import EndpointKind, Point2D, Route, SymmetryMode
from ..terrain_settings import TerrainSettings
from .geology import resolve_adaptive_base_heights
from .heightfield import GridSampling
from .noise import _rng, smooth_value_noise
from .primitives import (
    _smooth_wall_creases,
    apply_symmetry,
    domain_warped_fbm,
    gaussian_smooth,
    grade_clamp_along_mask,
    harmonic_embed_pads,
    organic_pad_factor,
    organic_pad_fields,
    organic_route_distance,
    playable_floor_detail,
    playable_floor_mounds,
    playable_floor_swells,
    relief_pad_weight,
    ridged_multifractal,
    smooth_min,
    smoothstep,
    stream_power_erosion,
    terraced,
    world_grid,
)

ISLANDS_WATER_LEVEL_HU = 280.0
ISLANDS_SEABED_MIN_HU = 46.0
ISLANDS_CAUSEWAY_CLEARANCE_HU = 48.0   # dry sandy causeways/spits above water
ISLANDS_BASE_CLEARANCE_HU = 96.0       # dry harbor base plateaus
ISLANDS_RESOURCE_CLEARANCE_HU = 68.0   # dry resource islands


def _signed_stretch(field: np.ndarray, gain: float = 0.95) -> np.ndarray:
    """Re-center and contrast-stretch a [0, 1] fBm field into [-1, +1]."""

    mean = float(np.mean(field))
    std = max(float(np.std(field)), 0.08)
    return np.tanh(((field - mean) / std) * gain)


def _odd_point_warp(
    seed: int,
    stream: int,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    amplitude_hu: float,
) -> np.ndarray:
    """Return an odd point-symmetric displacement field W(-x,-y) = -W(x,y) in HU.

    Odd symmetry guarantees that warping ``(x, y) -> (x + Wx, y + Wy)`` preserves
    exact point symmetry ``BE <-> NF`` across every symmetric pair of islands.
    """

    raw = (
        0.58 * smooth_value_noise(seed, stream, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 5600.0)
        + 0.28 * smooth_value_noise(seed, stream + 3, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 2400.0)
        + 0.14 * smooth_value_noise(seed, stream + 7, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 1050.0)
    )
    odd = 0.5 * (raw - raw[::-1, ::-1])
    std = max(float(np.std(odd)), 0.05)
    return np.tanh((odd / std) * 0.90) * amplitude_hu


def _pair_phase_jitter(pt: Point2D, base_phase: float) -> float:
    """Point-symmetric deterministic phase offset: identical for ``(x, y)`` and ``(-x, -y)``."""

    r_key = math.hypot(float(pt.x), float(pt.y)) * 0.00043
    a_key = math.cos(2.0 * math.atan2(float(pt.y), float(pt.x))) * 0.55 if r_key > 1e-4 else 0.0
    return base_phase + math.sin(r_key + a_key) * 0.75


def _smooth_max(a: np.ndarray, b: np.ndarray, k: float | np.ndarray) -> np.ndarray:
    """C1-smooth polynomial maximum (dual of ``smooth_min``)."""

    return -smooth_min(-a, -b, k)


def _lse_smooth_min(fields: list[np.ndarray], smoothness_hu: float) -> np.ndarray:
    """Associative, commutative C-infinity Log-Sum-Exp smooth minimum of signed distances.

    Order-independent so symmetric pairs ``(x, y)`` and ``(-x, -y)`` produce exact point
    symmetry while filleting adjacent island lobes smoothly without bloating distant straits.
    """

    if not fields:
        raise ValueError("expected at least one signed distance field")
    if len(fields) == 1:
        return fields[0]
    s = max(float(smoothness_hu), 1.0)
    d_min = fields[0]
    for arr in fields[1:]:
        d_min = np.minimum(d_min, arr)
    acc = np.zeros_like(d_min, dtype=np.float64)
    for arr in fields:
        acc += np.exp(-np.clip((arr - d_min) / s, 0.0, 40.0))
    # Cap multi-overlap bulge to a 2-way fillet (~0.693 * s) so clusters of 3+ nearby pads
    # never inflate outward into a single featureless continent.
    return d_min - s * np.log(np.minimum(acc, 2.25))


def generate_islands(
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
    symmetry_mode: SymmetryMode = SymmetryMode.OFF,
) -> tuple[np.ndarray, np.ndarray, float, tuple[str, ...]]:
    """Generate ``(heights, intent_mask, water_level_hu, open_water_edges)`` for the Islands archipelago."""

    grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
    half_x = world_width_hu / 2.0
    half_y = world_height_hu / 2.0
    min_dim = min(world_width_hu, world_height_hu)
    cell_x = world_width_hu / max(sampling.grid_width - 1, 1)
    cell_y = world_height_hu / max(sampling.grid_height - 1, 1)
    max_cell = max(cell_x, cell_y)
    relief_scale = max(float(settings.terrain_height_hu), 512.0)

    rng = _rng(int(seed), 509)

    # 1. Multi-scale organic coastal geology fields (all exact point-symmetric BE <-> NF).
    warp_amp_hu = min(min_dim * 0.105, float(rng.uniform(1180.0, 1680.0)))
    warp_dx = _odd_point_warp(seed, 511, world_width_hu, world_height_hu, sampling, warp_amp_hu)
    warp_dy = _odd_point_warp(seed, 523, world_width_hu, world_height_hu, sampling, warp_amp_hu)
    warped_x = grid_x + warp_dx
    warped_y = grid_y + warp_dy
    warp_fields = (warp_dx, warp_dy)

    macro_coast_raw = domain_warped_fbm(
        seed, 503, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((6400.0, 0.52), (3100.0, 0.30), (1500.0, 0.18)),
        warp_wavelength_hu=4200.0,
        warp_amplitude_hu=float(rng.uniform(1400.0, 1950.0)),
        symmetry="point",
    )
    macro_coast = _signed_stretch(macro_coast_raw, gain=1.05)

    shore_crags_raw = domain_warped_fbm(
        seed, 533, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((1950.0, 0.56), (960.0, 0.30), (540.0, 0.14)),
        warp_wavelength_hu=1600.0,
        warp_amplitude_hu=440.0,
        symmetry="point",
    )
    shore_crags = _signed_stretch(shore_crags_raw, gain=0.90)
    crag_01 = np.clip(0.5 + 0.5 * shore_crags, 0.0, 1.0)

    # Positive [0, 1] cape/peninsula field: varies organically around every island perimeter.
    cape_field = np.clip(0.5 + 0.5 * (0.74 * macro_coast + 0.26 * shore_crags), 0.0, 1.0)
    cape_lobes = np.power(cape_field, 1.35)

    # Selective rocky volcanic headland field (raises natural inland-backed rocky promontories on
    # exposed outer capes while leaving bays, coves, and spits as continuous sweeping golden beaches).
    headland_raw = domain_warped_fbm(
        seed, 547, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((4800.0, 0.62), (2100.0, 0.38)),
        warp_wavelength_hu=3400.0,
        warp_amplitude_hu=820.0,
        symmetry="point",
    )
    headland_noise = np.clip(0.5 + 0.5 * _signed_stretch(headland_raw, gain=1.05), 0.0, 1.0)

    volcanic_ridges = ridged_multifractal(
        seed, 521, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((4400.0, 0.56), (2100.0, 0.30), (1050.0, 0.14)),
        sharpness=1.35,
        symmetry="point",
    )
    reef_noise = apply_symmetry(
        smooth_value_noise(seed, 541, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 2100.0),
        "point",
    )

    strike_angle = float(rng.uniform(0.0, math.pi))

    # Warped distance to the 360-degree outer map border (never a straight rectangle).
    to_edge = np.minimum(half_x - np.abs(grid_x), half_y - np.abs(grid_y))
    edge_warped = to_edge + 620.0 * macro_coast + 210.0 * shore_crags
    border_sea_margin_hu = max(min_dim * 0.068, 720.0)
    border_room = smoothstep((edge_warped - max(min_dim * 0.05, 480.0)) / max(min_dim * 0.14, 1400.0))

    # 2. Build metric signed coastal distance fields (in Hammer Units: >0 inland, 0 = waterline, <0 ocean).
    pad_fields = organic_pad_fields(seed, world_width_hu, world_height_hu, sampling, symmetry="point")
    island_sdfs: list[np.ndarray] = []
    core_sdfs: list[np.ndarray] = []
    pad_union = np.zeros_like(grid_x, dtype=np.float64)
    pad_interior_lock = np.zeros_like(grid_x, dtype=np.float64)
    pad_coast_guard = np.zeros_like(grid_x, dtype=np.float64)
    pad_relief_clear = np.zeros_like(grid_x, dtype=np.float64)

    def _add_organic_island(
        pt: Point2D,
        pad_radius_hu: float,
        beach_margin_hu: float,
        cape_reach_hu: float,
        *,
        aspect: float = 1.32,
        angle_offset: float = 0.0,
        harmonic_phase: float = 0.0,
        rear_promontory_dir: tuple[float, float] | None = None,
    ) -> None:
        raw_dx = grid_x - float(pt.x)
        raw_dy = grid_y - float(pt.y)
        raw_r = np.hypot(raw_dx, raw_dy)

        # Smooth asymmetric angular lobes (2 + 3 + 4 harmonics) break circular/oval silhouettes
        # while staying 100% point-symmetric between opposite BE <-> NF pairs.
        theta = np.arctan2(raw_dy, raw_dx)
        phase = _pair_phase_jitter(pt, harmonic_phase)
        if math.hypot(float(pt.x), float(pt.y)) > 1.0:
            theta_local = theta - math.atan2(float(pt.y), float(pt.x))
            ang_lobe = (
                0.44 * np.cos(3.0 * (theta_local - phase))
                + 0.34 * np.cos(2.0 * (theta_local - (strike_angle + angle_offset)))
                + 0.14 * np.sin(4.0 * theta_local + phase)
                + 0.08 * np.cos(5.0 * (theta_local - phase))
            )
        else:
            ang_lobe = (
                0.56 * np.cos(2.0 * (theta - (strike_angle + angle_offset)))
                + 0.30 * np.cos(4.0 * (theta - phase))
                + 0.14 * np.sin(2.0 * theta + phase)
            )
        ang_factor = np.clip(0.5 + 0.5 * ang_lobe, 0.0, 1.0)

        # Smooth coordinate domain warp (ramped smoothly from 0 at pad center so pad core stays intact).
        warp_ramp = smoothstep(raw_r / max(pad_radius_hu * 1.12, 620.0))
        w_dx = raw_dx + 0.54 * warp_dx * warp_ramp
        w_dy = raw_dy + 0.54 * warp_dy * warp_ramp
        ca = math.cos(strike_angle + angle_offset)
        sa = math.sin(strike_angle + angle_offset)
        along = w_dx * ca + w_dy * sa
        across = -w_dx * sa + w_dy * ca
        stretched_r = np.hypot(along / aspect, across)

        # C1-smooth minimum (no crease kink!) guarantees pad clearance while curving outward into capes.
        effective_r = smooth_min(stretched_r, raw_r * 1.05, 320.0)

        # Strictly non-negative outward variation above ``pad_radius_hu + beach_margin_hu`` so bays NEVER
        # pinch too close to a flat gameplay pad and trigger steep cliff arcs!
        cape_room = np.maximum(border_room, 0.52)
        rear_boost = np.zeros_like(raw_r, dtype=np.float64)
        if rear_promontory_dir is not None:
            ax, ay = rear_promontory_dir
            dot = (raw_dx * ax + raw_dy * ay) / np.maximum(raw_r, 1.0)
            rear_boost = smoothstep((dot - 0.05) / 0.65) * 680.0 * border_room
        shore_r = (
            pad_radius_hu
            + beach_margin_hu
            + cape_reach_hu * cape_room * (0.54 * cape_lobes + 0.46 * ang_factor)
            + 240.0 * crag_01 * cape_room * smoothstep((raw_r - pad_radius_hu * 0.72) / 440.0)
            + rear_boost
        )
        island_sdfs.append(effective_r - shore_r)
        core_sdfs.append(effective_r - np.maximum(shore_r - 480.0, pad_radius_hu + 120.0))

    def _add_pad_protection(
        pt: Point2D,
        radius_hu: float,
        min_beach_hu: float,
        clear_inner_hu: float,
        clear_fade_hu: float,
    ) -> None:
        nonlocal pad_union, pad_interior_lock, pad_coast_guard, pad_relief_clear
        pad_union = np.maximum(
            pad_union,
            organic_pad_factor(
                (pt,), radius_hu, world_width_hu, world_height_hu, sampling,
                seed=seed, symmetry="point", pad_fields=pad_fields, warp_fields=warp_fields, lobe_gain=0.34,
            ),
        )
        dx = grid_x - float(pt.x)
        dy = grid_y - float(pt.y)
        raw_r = np.hypot(dx, dy)
        # Tight lock strictly covering the guaranteed gameplay build pad (raw_r <= radius + 0.55*cell)
        # so beach relaxation keeps build footprints 100% level without creating a circular cliff rim.
        pad_interior_lock = np.maximum(pad_interior_lock, 1.0 - smoothstep((raw_r - (radius_hu + 0.55 * max_cell)) / 120.0))
        # Guard zone protecting the minimum coastal beach run around each pad from negative noise carving.
        pad_coast_guard = np.maximum(pad_coast_guard, 1.0 - smoothstep((raw_r - (radius_hu + min_beach_hu * 0.85)) / 320.0))
        ramp = smoothstep(raw_r / max(clear_inner_hu * 0.95, 480.0))
        warped_r = np.hypot(dx + 0.45 * warp_dx * ramp, dy + 0.45 * warp_dy * ramp)
        effective_r = smooth_min(warped_r, raw_r, 240.0)
        local_inner = clear_inner_hu + clear_inner_hu * 0.14 * cape_lobes
        local_fade = np.maximum(clear_fade_hu * (0.72 + 0.56 * cape_field), 320.0)
        pad_relief_clear = np.maximum(pad_relief_clear, 1.0 - smoothstep((effective_r - local_inner) / local_fade))

    # Draw symmetric island shape parameters ONCE per category so BE <-> NF remain exact point-symmetric.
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
    base_aspect = float(rng.uniform(1.24, 1.44))
    base_phase = float(rng.uniform(0.0, math.pi))
    base_cape_reach = float(rng.uniform(980.0, 1460.0))
    for idx, pt in enumerate(base_points):
        base_r = resolved_base_r_opt[idx] if resolved_base_r_opt[idx] is not None else 2048.0
        rear_dir: tuple[float, float] | None = None
        if len(base_points) >= 2:
            other = base_points[1 - idx] if idx < 2 else Point2D(0.0, 0.0)
            ax = float(pt.x) - float(other.x)
            ay = float(pt.y) - float(other.y)
            norm = max(math.hypot(ax, ay), 1.0)
            rear_dir = (ax / norm, ay / norm)
        _add_organic_island(
            pt,
            pad_radius_hu=max(base_r, 2048.0),
            beach_margin_hu=560.0,
            cape_reach_hu=base_cape_reach,
            aspect=base_aspect,
            harmonic_phase=base_phase,
            rear_promontory_dir=rear_dir,
        )
        _add_pad_protection(pt, base_r, 560.0, base_r * 1.08, 680.0)

    res_aspect = float(rng.uniform(1.28, 1.54))
    res_angle = float(rng.uniform(-0.7, 0.7))
    res_phase = float(rng.uniform(0.0, math.pi))
    res_cape_reach = float(rng.uniform(480.0, 820.0))
    for idx, pt in enumerate(resource_points):
        res_r = resolved_res_r_opt[idx] if resolved_res_r_opt[idx] is not None else 512.0
        _add_organic_island(
            pt,
            pad_radius_hu=max(res_r, 512.0),
            beach_margin_hu=460.0,
            cape_reach_hu=res_cape_reach,
            aspect=res_aspect,
            angle_offset=res_angle,
            harmonic_phase=res_phase,
        )
        _add_pad_protection(pt, res_r, 460.0, max(res_r * 1.65, 840.0), 620.0)

    plot_cape_reach = float(rng.uniform(280.0, 480.0))
    for pt, radius in plot_pads:
        r_f = float(radius)
        _add_organic_island(
            pt,
            pad_radius_hu=max(r_f, 640.0),
            beach_margin_hu=440.0,
            cape_reach_hu=plot_cape_reach,
            aspect=1.26,
            harmonic_phase=res_phase + 0.5,
        )
        _add_pad_protection(pt, r_f, 440.0, r_f * 1.30, 580.0)

    resolved_res_h = tuple(float(resource_heights[i]) if i < len(resource_heights) else 0.0 for i in range(len(resource_points)))
    resolved_plot_h = tuple(float(plot_heights[i]) if i < len(plot_heights) else 0.0 for i in range(len(plot_pads)))
    resolved_junc_h = tuple(float(junction_heights[i]) if i < len(junction_heights) else 0.0 for i in range(len(junction_points)))

    # Keep junction flat clearing compact (~680 HU) by default, honoring any individual junction.radius override.
    junc_flat_r = min(max(float(settings.junction_basin_radius_hu) * 0.50, 640.0), 740.0) if settings.junction_basin_radius_hu > 0.0 else 680.0
    junc_aspect = float(rng.uniform(1.36, 1.62))
    junc_angle = float(rng.uniform(-0.6, 0.6))
    junc_phase = float(rng.uniform(0.0, math.pi))
    junc_cape_reach = float(rng.uniform(540.0, 900.0))
    resolved_junc_radii: list[float] = []
    for idx, pt in enumerate(junction_points):
        custom_r = junction_radii_hu[idx] if idx < len(junction_radii_hu) else None
        eff_jr = float(custom_r) if custom_r is not None else junc_flat_r
        resolved_junc_radii.append(eff_jr)
        is_center = math.hypot(float(pt.x), float(pt.y)) <= 1.0
        _add_organic_island(
            pt,
            pad_radius_hu=eff_jr,
            beach_margin_hu=470.0,
            cape_reach_hu=junc_cape_reach * (1.26 if is_center else 1.0),
            aspect=junc_aspect * (1.12 if is_center else 1.0),
            angle_offset=junc_angle,
            harmonic_phase=junc_phase,
        )
        if custom_r is not None or settings.junction_basin_radius_hu > 0.0:
            _add_pad_protection(pt, eff_jr, 470.0, eff_jr * 1.25, 620.0)

    # Fallback scenic point-symmetric archipelago if a brand-new map has no bases/routes yet.
    if not base_points and not routes and not resource_points and not junction_points:
        main_x = world_width_hu * float(rng.uniform(0.22, 0.30))
        main_y = world_height_hu * float(rng.uniform(-0.18, 0.18))
        main_r = min_dim * float(rng.uniform(0.11, 0.15))
        _add_organic_island(Point2D(-main_x, main_y), main_r, 560.0, min_dim * 0.11, aspect=1.42, harmonic_phase=0.3)
        _add_organic_island(Point2D(main_x, -main_y), main_r, 560.0, min_dim * 0.11, aspect=1.42, harmonic_phase=0.3)
        if float(rng.random()) < 0.65:
            _add_organic_island(Point2D(0.0, 0.0), min_dim * 0.075, 500.0, min_dim * 0.095, aspect=1.46, angle_offset=0.6, harmonic_phase=1.1)
        flank_x = world_width_hu * float(rng.uniform(-0.18, 0.18))
        flank_y = world_height_hu * float(rng.uniform(0.20, 0.29))
        flank_r = min_dim * float(rng.uniform(0.06, 0.09))
        _add_organic_island(Point2D(flank_x, flank_y), flank_r, 460.0, min_dim * 0.085, aspect=1.50, angle_offset=-0.5, harmonic_phase=2.0)
        _add_organic_island(Point2D(-flank_x, -flank_y), flank_r, 460.0, min_dim * 0.085, aspect=1.50, angle_offset=-0.5, harmonic_phase=2.0)

    # Combine island lobes with associative, exact-symmetry Log-Sum-Exp smooth-min.
    if island_sdfs:
        neg_island_sdf = _lse_smooth_min(island_sdfs, 260.0)
        neg_core_sdf = _lse_smooth_min(core_sdfs, 220.0)
    else:
        neg_island_sdf = np.full_like(grid_x, 1e6, dtype=np.float64)
        neg_core_sdf = np.full_like(grid_x, 1e6, dtype=np.float64)

    # Positive-inland island signed distance (in HU): >0 inside island, 0 = waterline, <0 in ocean.
    d_island = -neg_island_sdf
    d_core = -neg_core_sdf

    # Broad organic coastal modulation (scalloped bays & coves) strictly outside protected pad beach runs.
    coast_mod_env = (1.0 - pad_coast_guard) * smoothstep((d_island + 1600.0) / 1300.0) * (1.0 - smoothstep((d_island - 1200.0) / 1100.0))
    d_island = d_island + (290.0 * macro_coast + 125.0 * shore_crags) * coast_mod_env

    # Route sandbars / tidal causeways linking islands across shallow turquoise ocean channels.
    route_dist, organic_route_dist, route_widths = organic_route_distance(
        routes, world_width_hu, world_height_hu, sampling, endpoint_points,
        warp_fields=warp_fields, warp_scale=0.58, fillet_k_hu=620.0,
    )
    has_routes = bool(routes) and np.isfinite(route_dist).any()
    if has_routes:
        route_radius = np.maximum(route_widths * 0.5, 256.0)
        # Cap excessive wide-canyon lane widths (e.g. 2048 HU on Canyon templates) so Islands causeways
        # stay sleek, curving golden sandbars rather than sprawling rectangular sand flats.
        spit_core_r = np.minimum(route_radius * 0.72, 440.0)
        spit_swell = (180.0 * cape_lobes + 85.0 * crag_01)
        spit_shore_r = spit_core_r + 220.0 + spit_swell
        d_spit_org = spit_shore_r - organic_route_dist
        d_spit_raw = (np.minimum(route_radius * 0.78, 460.0) + 210.0) - route_dist
        d_spit = _smooth_max(d_spit_org, d_spit_raw, 180.0)
        corridor_inner = 1.0 - smoothstep((route_dist - route_radius * 0.68) / np.maximum(route_radius * 0.52, 210.0))
        route_soft_guard = 1.0 - smoothstep((organic_route_dist - (spit_core_r * 1.15 + 320.0)) / 420.0)
    else:
        route_radius = np.zeros_like(grid_x, dtype=np.float64)
        d_spit = np.full_like(grid_x, -1e6, dtype=np.float64)
        corridor_inner = np.zeros_like(grid_x, dtype=np.float64)
        route_soft_guard = np.zeros_like(grid_x, dtype=np.float64)

    play_protect = np.maximum(corridor_inner, pad_union)

    # 2b. Uninhabited outer volcanic islets & elongated coral cays in the EXACT SAME metric SDF!
    # Because outer islets share the unified coastal SDF, they automatically receive shallow turquoise
    # coral shelves, continuous golden sandy beaches, lush forested volcanic humps, and rich seed variety.
    border_cap_hu = (edge_warped - border_sea_margin_hu) * 1.40
    pre_land_sdf = _smooth_max(d_island, d_spit, 340.0) if has_routes else d_island
    islet_sdfs: list[np.ndarray] = []
    # Noise-sculpted natural outer islets + elongated curved reef arcs across open ocean corners.
    skerry_field = domain_warped_fbm(
        seed, 557, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((4000.0, 0.56), (1800.0, 0.29), (820.0, 0.15)),
        warp_wavelength_hu=2600.0,
        warp_amplitude_hu=960.0,
        symmetry="point",
    )
    skerry_signed = _signed_stretch(skerry_field, gain=1.05)
    skerry_thresh = float(rng.uniform(0.56, 0.70))
    islet_sdfs.append((skerry_thresh - skerry_signed) * 1850.0)
    reef_count = int(rng.integers(3, 5))
    for _ in range(reef_count):
        sx = float(rng.uniform(-0.35, 0.35)) * world_width_hu
        sy = float(rng.uniform(-0.32, 0.32)) * world_height_hu
        reef_len = min_dim * float(rng.uniform(0.095, 0.148))
        reef_w = reef_len / float(rng.uniform(2.0, 2.9))
        ang = strike_angle + float(rng.uniform(-0.65, 0.65))
        ca, sa = math.cos(ang), math.sin(ang)
        for px, py in ((sx, sy), (-sx, -sy)):
            rx = warped_x - px
            ry = warped_y - py
            u_r = (rx * ca + ry * sa) / max(reef_len, 460.0)
            v_r = (-rx * sa + ry * ca) / max(reef_w, 260.0)
            ellip = np.hypot(u_r, v_r)
            d_cay = (ellip - 0.94) * reef_w - 170.0 * shore_crags
            islet_sdfs.append(d_cay)
    d_islet_raw = -_lse_smooth_min(islet_sdfs, 240.0)
    # Keep outer islets strictly in open ocean clear of main islands, routes, and the 360-deg skybox edge.
    open_sea_cap = np.minimum(-pre_land_sdf - 440.0, (edge_warped - max(min_dim * 0.088, 820.0)) * 1.25)
    d_islet = smooth_min(d_islet_raw, open_sea_cap, 480.0)
    d_islet = gaussian_smooth(d_islet, 135.0, world_width_hu, world_height_hu)
    sea_islets = smoothstep(d_islet / 640.0)

    # Smoothly pull island/spit SDFs below sea level along the 360-degree outer map border
    # BEFORE bathymetry conversion so outer coastlines get the exact same gentle beaches & coral shelves.
    d_island_bordered = smooth_min(d_island, border_cap_hu, 720.0)
    d_island = d_island_bordered * (1.0 - pad_interior_lock) + np.maximum(d_island_bordered, d_island) * pad_interior_lock

    if has_routes:
        d_spit_bordered = smooth_min(d_spit, border_cap_hu, 620.0)
        d_spit = d_spit_bordered * (1.0 - corridor_inner) + np.maximum(d_spit_bordered, d_spit) * corridor_inner

    # Gently filter SDFs (~130 HU) so interfering coastal noise waves never create grid-aliased spikes.
    d_island = gaussian_smooth(d_island, 130.0, world_width_hu, world_height_hu)
    d_core = gaussian_smooth(d_core, 165.0, world_width_hu, world_height_hu)
    if has_routes:
        d_spit = gaussian_smooth(d_spit, 105.0, world_width_hu, world_height_hu)
        d_main = _smooth_max(d_island, d_spit, 340.0)
    else:
        d_main = d_island
    d_total = _smooth_max(d_main, d_islet, 260.0)

    # 3. Unified single-curve geomorphological bathymetry & beach/headland profile from metric SDF (in HU).
    # Selective rocky headland accents sit inland behind exposed outer promontories so the lower sandy
    # shoreline stays continuous & unbroken while tall outer capes read as authentic coastal bluffs.
    pad_soft_guard = np.maximum(pad_union, pad_relief_clear * 0.72)
    headland_t = (
        smoothstep((headland_noise - 0.56) / 0.28)
        * smoothstep((d_island - 220.0) / 500.0)
        * (1.0 - route_soft_guard)
        * (1.0 - pad_soft_guard)
        * smoothstep((edge_warped - max(min_dim * 0.075, 680.0)) / 660.0)
    )

    # 3a. Underwater bathymetry (d_total < 0):
    # Broad shallow turquoise coral shelf (0..-760 HU -> 280..192 HU, ~6 deg!)
    # tapering smoothly into deep pelagic seabed (~46..74 HU, matching the 3D-skybox
    # ocean floor at wl - 234 HU so zero rectangular color seam appears at the map edge).
    seabed_z = ISLANDS_SEABED_MIN_HU + 28.0 * reef_noise
    shelf_span_hu = 760.0 * (1.0 - 0.25 * headland_t) + 150.0 * (reef_noise - 0.5)
    deep_span_hu = 1350.0 * (1.0 - 0.18 * headland_t)
    offshore_hu = np.maximum(-d_total, 0.0)
    shallow_drop = 88.0 * (1.0 - np.exp(-offshore_hu / np.maximum(shelf_span_hu, 380.0)))
    deep_t = smoothstep((offshore_hu - 280.0) / np.maximum(deep_span_hu, 820.0))
    shelf_z = ISLANDS_WATER_LEVEL_HU - shallow_drop
    underwater_z = shelf_z * (1.0 - deep_t) + np.minimum(shelf_z, seabed_z) * deep_t

    # 3b. Unified single-curve above-water rise (eliminates the two-step sand-to-grass shadow shelf!):
    # - Main islands (d_island > 0): ONE continuous gentle curve from 280 HU waterline -> 336 HU golden beach
    #   -> ~418..444 HU lush emerald interior over ~640..880 HU (~7-11 deg, zero mid-slope crease!).
    # - Route sandbars (d_spit > 0): sleek golden sandy spit rising smoothly from 280 HU -> ~332..344 HU
    #   (~6-9 deg), blending seamlessly into island beaches via C1 smooth_max!
    # - Outer coral cays/volcanic islets (d_islet > 0): gentle golden beach rising to lush volcanic peaks.
    broad_volcano = smoothstep((volcanic_ridges - 0.20) / 0.68)
    inland_island_hu = np.maximum(d_island, 0.0)
    island_run_hu = 640.0 + 230.0 * (1.0 - cape_field)
    island_plateau_gain = 136.0 + 28.0 * cape_field
    z_island = ISLANDS_WATER_LEVEL_HU + island_plateau_gain * (1.0 - np.exp(-inland_island_hu / island_run_hu))

    inland_spit_hu = np.maximum(d_spit, 0.0)
    z_spit = ISLANDS_WATER_LEVEL_HU + (ISLANDS_CAUSEWAY_CLEARANCE_HU + 10.0 + 10.0 * cape_field) * (
        1.0 - np.exp(-inland_spit_hu / 360.0)
    )

    inland_islet_hu = np.maximum(d_islet, 0.0)
    islet_gain = 135.0 + (115.0 + 0.26 * relief_scale) * (0.35 + 0.65 * broad_volcano)
    z_islet = ISLANDS_WATER_LEVEL_HU + islet_gain * (1.0 - np.exp(-inland_islet_hu / 560.0))

    # Selective coastal headland volcanic bluff behind exposed outer capes.
    bluff_t = smoothstep((d_island - 240.0) / 520.0) * (1.0 - smoothstep((d_island - 1500.0) / 760.0))
    headland_bluff = headland_t * bluff_t * (165.0 + 0.16 * relief_scale * (0.35 + 0.65 * broad_volcano))

    above_land = _smooth_max(z_island, z_spit, 34.0) if has_routes else z_island
    above_water_z = _smooth_max(above_land, z_islet, 28.0) + headland_bluff

    # C1-continuous blend right across the waterline (d_total == 0) — zero step or crease at Z=280 HU.
    shore_cross = smoothstep((d_total + 150.0) / 300.0)
    heights = underwater_z * (1.0 - shore_cross) + above_water_z * shore_cross

    # 4. Lush vegetated volcanic hills, coastal ridges & forested capes strictly outside gameplay pads
    # and routes (starting smoothly behind the sandy beach so coastlines stay gentle while island
    # interiors have genuine tropical volcanic relief and abundant palm/jungle grove habitat!).
    relief_protect = np.maximum(play_protect, pad_relief_clear)
    island_hill_env = smoothstep((d_island - 260.0) / 680.0) * (0.55 + 0.45 * smoothstep((d_core + 180.0) / 720.0))
    interior_free = np.clip(island_hill_env * (1.0 - relief_protect) * (1.0 - route_soft_guard * 0.65), 0.0, 1.0)
    peak_shape = np.power(interior_free, 1.25) * (0.32 + 0.68 * broad_volcano)
    heights = heights + peak_shape * (relief_scale * 0.52)

    # Sheltered rear volcanic ridge behind each base island (warped into a natural forested harbor backdrop).
    if len(base_points) >= 2:
        for idx, pt in enumerate(base_points):
            other = base_points[1 - idx] if idx < 2 else Point2D(0.0, 0.0)
            away_x = float(pt.x) - float(other.x)
            away_y = float(pt.y) - float(other.y)
            norm = max(float(np.hypot(away_x, away_y)), 1.0)
            ax, ay = away_x / norm, away_y / norm
            dx = (grid_x - float(pt.x)) + 0.42 * warp_dx
            dy = (grid_y - float(pt.y)) + 0.42 * warp_dy
            dist = np.hypot(dx, dy)
            dot = (dx * ax + dy * ay) / np.maximum(dist, 1.0)
            rear_arc = smoothstep((dot - 0.08) / 0.52)
            ring = smoothstep((dist - base_r * 1.06) / 520.0) * (1.0 - smoothstep((dist - base_r * 2.05) / 760.0))
            backdrop = (
                rear_arc
                * ring
                * smoothstep((d_island - 180.0) / 520.0)
                * smoothstep((edge_warped - max(min_dim * 0.07, 680.0)) / 660.0)
                * (1.0 - play_protect)
            )
            heights = heights + backdrop * (0.38 + 0.62 * broad_volcano) * (relief_scale * 0.50)

    # 5. Stream-power volcanic ravines & subtle basalt ledges strictly on tall interior volcanic slopes
    # (never chewing up beaches, shallow coral shelves, or gameplay pads/routes).
    peak_zone = (
        smoothstep((heights - (ISLANDS_WATER_LEVEL_HU + 220.0)) / 240.0)
        * smoothstep((d_island - 480.0) / 520.0)
        * (1.0 - play_protect)
    )
    if settings.wall_erosion_hu > 0.0:
        heights = stream_power_erosion(
            heights,
            world_width_hu,
            world_height_hu,
            peak_zone,
            strength_hu=min(float(settings.wall_erosion_hu), 160.0) * 0.95,
            passes=2,
            talus_angle_deg=36.0,
            symmetry="point",
            min_height_hu=ISLANDS_SEABED_MIN_HU,
        )
    if settings.wall_terrace_hu > 0.0:
        step = max(float(settings.wall_terrace_hu), 260.0)
        drift = apply_symmetry(
            smooth_value_noise(seed, 569, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 2400.0),
            "point",
        )
        shelves = terraced(heights, step, 0.36 * step * drift)
        heights = heights * (1.0 - 0.34 * peak_zone) + shelves * (0.34 * peak_zone)

    # 6. Level gameplay pads dry above sea level, add rolling inland undulations & polish coastal slopes.
    resolved_base_h = tuple(float(base_heights[i]) if i < len(base_heights) else 0.0 for i in range(len(base_points)))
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
    eff_wl = float(settings.water_level_hu) if settings.water_level_hu is not None else ISLANDS_WATER_LEVEL_HU

    relief_stamps_list: list[tuple[Point2D, float]] = []
    for pt, r_opt in zip(base_points, resolved_base_r_opt):
        if r_opt is not None and r_opt > 0.0:
            relief_stamps_list.append((pt, r_opt))
    for pt, r_opt in zip(resource_points, resolved_res_r_opt):
        if r_opt is not None and r_opt > 0.0:
            relief_stamps_list.append((pt, r_opt))
    relief_stamps_list.extend((pt, float(radius)) for pt, radius in plot_pads)
    for idx, (pt, jh) in enumerate(zip(junction_points, resolved_junc_h)):
        custom_r = junction_radii_hu[idx] if idx < len(junction_radii_hu) else None
        if custom_r is not None or settings.junction_basin_radius_hu > 0.0 or abs(jh) > 1e-6:
            relief_stamps_list.append((pt, resolved_junc_radii[idx]))

    relief_stamps = tuple(relief_stamps_list)
    pad_weight = relief_pad_weight(
        relief_stamps, world_width_hu, world_height_hu, sampling,
        seed=seed, pad_fields=pad_fields, warp_fields=warp_fields,
    )
    # Keep swells/mounds inland behind the sandy beach so cover hills never poke into the surf as steep stubs.
    inland_dry = smoothstep((d_island - 240.0) / 440.0)
    dry_playable = (
        smoothstep((heights - (ISLANDS_WATER_LEVEL_HU + 56.0)) / 56.0)
        * inland_dry
        * (1.0 - np.clip(peak_shape, 0.0, 1.0))
        * pad_weight
    )
    if settings.floor_relief_hu > 0.0:
        swells = playable_floor_swells(
            seed, world_width_hu, world_height_hu, sampling,
            float(settings.floor_relief_wavelength_hu), symmetry="point",
        )
        heights = heights + 0.28 * float(settings.floor_relief_hu) * swells * dry_playable
    if settings.floor_hills_hu > 0.0 and has_routes:
        clear = np.maximum(route_widths * 0.25, 260.0)
        lane = np.clip((route_dist - clear) / np.maximum(route_widths * 0.30, 180.0), 0.0, 1.0)
        mounds = playable_floor_mounds(seed, world_width_hu, world_height_hu, sampling, symmetry="point")
        heights = heights + 0.50 * float(settings.floor_hills_hu) * mounds * lane * dry_playable

    if settings.smoothing_sigma_hu > 0.0:
        heights = gaussian_smooth(heights, min(float(settings.smoothing_sigma_hu), 115.0), world_width_hu, world_height_hu)

    if settings.floor_detail_hu > 0.0:
        detail = playable_floor_detail(seed, world_width_hu, world_height_hu, sampling, symmetry="point")
        detail_mask = (
            smoothstep((heights - (ISLANDS_WATER_LEVEL_HU + 32.0)) / 42.0)
            * (1.0 - np.clip(peak_shape, 0.0, 1.0))
            * pad_weight
        )
        heights = heights + float(settings.floor_detail_hu) * detail * detail_mask

    if has_routes:
        causeway_target = ISLANDS_WATER_LEVEL_HU + ISLANDS_CAUSEWAY_CLEARANCE_HU + 14.0 * reef_noise
        low_route = corridor_inner * smoothstep((ISLANDS_WATER_LEVEL_HU + 82.0 - heights) / 86.0)
        heights = heights * (1.0 - low_route) + np.maximum(heights, causeway_target) * low_route
        heights = grade_clamp_along_mask(
            heights, world_width_hu, world_height_hu, np.clip(corridor_inner * 1.30, 0.0, 1.0),
            max_slope_degrees=12.0, iterations=28,
        )
        # Wide gentle safety embankment if any narrow user route passes over deep water.
        safe_spit_mask = 1.0 - smoothstep((route_dist - route_radius * 0.68) / np.maximum(route_radius * 0.75, 320.0))
        heights = np.maximum(heights, (ISLANDS_WATER_LEVEL_HU + ISLANDS_CAUSEWAY_CLEARANCE_HU) * safe_spit_mask)

    adaptive_base_targets: tuple[float, ...] = ()
    if has_isolated_auto_bases and base_points:
        adaptive_base_targets = resolve_adaptive_base_heights(
            heights,
            world_width_hu,
            world_height_hu,
            base_points,
            resolved_base_h,
            resolved_base_auto,
            resolved_base_connected,
            default_floor_z_hu=eff_wl + 152.0,
            symmetry_mode=symmetry_mode,
            min_auto_z_hu=eff_wl + ISLANDS_BASE_CLEARANCE_HU,
            min_manual_z_hu=eff_wl + 28.0,
        )
    pad_stamps: list[tuple[Point2D, float, float]] = []
    pad_reach_scales: list[float] = []
    base_z = ISLANDS_WATER_LEVEL_HU + 152.0
    for idx, (pt, bh, r_opt) in enumerate(zip(base_points, resolved_base_h, resolved_base_r_opt)):
        if r_opt is None or r_opt <= 0.0:
            continue
        if has_isolated_auto_bases:
            target_z = adaptive_base_targets[idx]
        else:
            target_z = base_z + bh
            if bh < 0.0:
                target_z = max(ISLANDS_WATER_LEVEL_HU + 28.0, target_z)
        pad_stamps.append((pt, r_opt, target_z))
        pad_reach_scales.append(2.2 if base_is_isolated_auto[idx] else 1.55)
    res_z = ISLANDS_WATER_LEVEL_HU + 128.0
    for pt, rh, r_opt in zip(resource_points, resolved_res_h, resolved_res_r_opt):
        if r_opt is None or r_opt <= 0.0:
            continue
        pad_stamps.append((pt, r_opt, res_z + rh))
        pad_reach_scales.append(1.55)
    for plot_idx, ((pt, radius), ph) in enumerate(zip(plot_pads, resolved_plot_h)):
        if plot_is_isolated_auto[plot_idx] and adaptive_base_targets:
            b_idx = resolved_plot_base_indices[plot_idx]
            assert b_idx is not None
            pad_stamps.append((pt, float(radius), adaptive_base_targets[b_idx]))
            pad_reach_scales.append(2.2)
        else:
            pad_stamps.append((pt, float(radius), ISLANDS_WATER_LEVEL_HU + 152.0 + ph))
            pad_reach_scales.append(1.55)
    for idx, (pt, jh) in enumerate(zip(junction_points, resolved_junc_h)):
        custom_r = junction_radii_hu[idx] if idx < len(junction_radii_hu) else None
        if custom_r is not None or settings.junction_basin_radius_hu > 0.0 or abs(jh) > 1e-6:
            pad_stamps.append((pt, resolved_junc_radii[idx], ISLANDS_WATER_LEVEL_HU + 124.0 + jh))
            pad_reach_scales.append(1.55)

    # Organic harmonic pad embedding: anchor offshore (d_total <= -320 HU) and damp outward pad
    # expansion near shorelines so flat gameplay pads transition at one silky-smooth ~8-12 deg slope
    # across the beach into the shallow turquoise shelf with zero pinched cliff arcs!
    if pad_stamps:
        coastal_pad_damp = smoothstep((d_island - 140.0) / 520.0)
        offshore_anchor = d_total <= -320.0
        heights = harmonic_embed_pads(
            heights,
            tuple(pad_stamps),
            world_width_hu,
            world_height_hu,
            sampling,
            seed=seed,
            symmetry="point",
            pad_fields=pad_fields,
            warp_fields=warp_fields,
            anchor_mask=offshore_anchor,
            outward_damp=coastal_pad_damp,
            reach_scale=1.55,
            reach_scales=tuple(pad_reach_scales) if has_isolated_auto_bases else None,
        )

    # Guarantee 360-degree outer map border blends smoothly down to the 3D-skybox deep pelagic seabed
    # (wl - 234 HU) without steepening any emergent island beaches near the outer rim.
    outer_border_sea = (1.0 - smoothstep(edge_warped / max(min_dim * 0.088, 900.0))) * (1.0 - play_protect)
    # Keep emergent shorelines gentle (<= wl - 115 HU near capes) while taking open border sea all the
    # way down to wl - 232 HU so zero rectangular color halo appears at the playable map edge.
    offshore_border_w = 1.0 - smoothstep((d_total + 420.0) / 480.0)
    outer_seabed_target = (
        (ISLANDS_WATER_LEVEL_HU - 115.0) * (1.0 - offshore_border_w)
        + (ISLANDS_WATER_LEVEL_HU - 232.0 + 6.0 * reef_noise) * offshore_border_w
    )
    heights = heights * (1.0 - outer_border_sea) + np.minimum(heights, outer_seabed_target) * outer_border_sea

    # Coastal beach relaxation: guarantee smooth, natural sloping beaches (zero sawtooth facets or pad-rim
    # bevel steps) strictly along the beach/foreshore outside flat gameplay pad cores and tall rocky bluffs.
    beach_relax_band = (
        smoothstep((heights - (ISLANDS_WATER_LEVEL_HU - 120.0)) / 55.0)
        * (1.0 - smoothstep((heights - (ISLANDS_WATER_LEVEL_HU + 135.0)) / 55.0))
        * (1.0 - pad_interior_lock)
        * (1.0 - np.clip(headland_t * 0.9, 0.0, 1.0))
    )
    heights = grade_clamp_along_mask(
        heights, world_width_hu, world_height_hu, beach_relax_band,
        max_slope_degrees=13.0, iterations=18,
    )

    floor_protect = (play_protect >= 0.45) | (heights <= ISLANDS_WATER_LEVEL_HU + 24.0)
    floor_min = min(ISLANDS_SEABED_MIN_HU, *(z for _pt, _r, z in pad_stamps)) if pad_stamps else ISLANDS_SEABED_MIN_HU
    heights = _smooth_wall_creases(heights, floor_protect, min_height_hu=floor_min)
    heights = np.maximum(heights, floor_min)

    # Playable intent mask: open ocean is the natural map perimeter on Islands, so keep all beaches,
    # gentle island hills, rocky coastal headlands, and smooth offshore islets natural (never force-lifting
    # 57-deg walkability fences onto shorelines or islets!). Only genuinely tall, steep inland volcanic
    # summits well away from water become independent unwalkable peak zones.
    spacing_x = world_width_hu / max(sampling.grid_width - 1, 1)
    spacing_y = world_height_hu / max(sampling.grid_height - 1, 1)
    gy, gx = np.gradient(heights, spacing_y, spacing_x)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    steep_volcanic_core = (
        (peak_shape >= 0.70)
        & (heights >= ISLANDS_WATER_LEVEL_HU + 360.0)
        & (d_island >= 750.0)
        & (slope_deg >= 26.0)
        & (play_protect < 0.15)
    )
    intent = ~steep_volcanic_core | (heights <= ISLANDS_WATER_LEVEL_HU + 6.0) | (play_protect >= 0.35)
    return heights, intent, ISLANDS_WATER_LEVEL_HU, ("north", "south", "east", "west")
