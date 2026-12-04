"""High-end procedural Islands (Tropical Archipelago) landscape generator (pure NumPy).

Synthesizes a point-symmetric tropical/volcanic archipelago directly from the
layout graph with natural, non-circular coastlines:

- 360-degree open ocean at ``ISLANDS_WATER_LEVEL_HU`` dropping smoothly from
  turquoise coral shallows to deep pelagic seabed and continuing seamlessly into
  the 360-degree 3D-skybox ocean with distant silhouette islands.
- Every gameplay pad (bases, junctions, resources, build plots) sits strictly
  inside an irregular, domain-warped coastal landmass whose shoreline extends
  organically outward into sweeping capes, curved sandy bays, rocky headlands,
  and jagged volcanic peninsulas — never revealing circular pad boundaries.
- Routes connecting islands form organic, irregular raised sandbars / tidal
  causeways strictly above sea level so all Empires vehicles, CVs, and bots
  traverse cleanly without drowning.
- Elongated volcanic skerries, reef arcs, and uninhabited outer islets punctuate
  open-water gaps outside playable lanes.
"""

from __future__ import annotations

import math

import numpy as np

from ..layout import EndpointKind, Point2D, Route
from ..terrain_settings import TerrainSettings
from .heightfield import GridSampling
from .noise import _rng, smooth_value_noise
from .primitives import (
    _smooth_wall_creases,
    apply_symmetry,
    base_pad_factor,
    domain_warped_fbm,
    drainage,
    flatten_pads_to_targets,
    gaussian_smooth,
    grade_clamp_along_mask,
    organic_pad_factor,
    organic_pad_fields,
    organic_route_distance,
    playable_floor_detail,
    playable_floor_mounds,
    playable_floor_swells,
    relief_pad_weight,
    ridged_multifractal,
    smoothstep,
    stream_power_erosion,
    terraced,
    world_grid,
)

ISLANDS_WATER_LEVEL_HU = 280.0
ISLANDS_SEABED_MIN_HU = 48.0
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
    base_heights: tuple[float, ...] = (),
    resource_points: tuple[Point2D, ...] = (),
    resource_pad_radius_hu: float | None = None,
    resource_heights: tuple[float, ...] = (),
    plot_pads: tuple[tuple[Point2D, float], ...] = (),
    plot_heights: tuple[float, ...] = (),
    junction_points: tuple[Point2D, ...] = (),
    junction_radii_hu: tuple[float | None, ...] = (),
    junction_heights: tuple[float, ...] = (),
    endpoint_heights: dict[tuple[EndpointKind, str], float] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, tuple[str, ...]]:
    """Generate ``(heights, intent_mask, water_level_hu, open_water_edges)`` for the Islands archipelago."""

    grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
    half_x = world_width_hu / 2.0
    half_y = world_height_hu / 2.0
    min_dim = min(world_width_hu, world_height_hu)
    relief_scale = max(float(settings.terrain_height_hu), 512.0)

    rng = _rng(int(seed), 509)

    # 1. Multi-scale organic coastal geology fields (all point-symmetric BE <-> NF).
    warp_amp_hu = min(min_dim * 0.105, float(rng.uniform(1250.0, 1750.0)))
    warp_dx = _odd_point_warp(seed, 511, world_width_hu, world_height_hu, sampling, warp_amp_hu)
    warp_dy = _odd_point_warp(seed, 523, world_width_hu, world_height_hu, sampling, warp_amp_hu)
    warped_x = grid_x + warp_dx
    warped_y = grid_y + warp_dy

    macro_coast_raw = domain_warped_fbm(
        seed, 503, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((6400.0, 0.50), (3000.0, 0.28), (1400.0, 0.15), (680.0, 0.07)),
        warp_wavelength_hu=4200.0,
        warp_amplitude_hu=float(rng.uniform(1450.0, 1950.0)),
        symmetry="point",
    )
    macro_coast = _signed_stretch(macro_coast_raw, gain=1.05)

    shore_crags_raw = domain_warped_fbm(
        seed, 533, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((1750.0, 0.54), (820.0, 0.30), (420.0, 0.16)),
        warp_wavelength_hu=1450.0,
        warp_amplitude_hu=480.0,
        symmetry="point",
    )
    shore_crags = _signed_stretch(shore_crags_raw, gain=0.90)

    # Positive [0, 1] peninsula/cape field: always extends land OUTWARD past circular pads by varying amounts!
    cape_field = np.clip(0.5 + 0.5 * (0.72 * macro_coast + 0.28 * shore_crags), 0.0, 1.0)
    # Sharpen capes slightly so some directions form sweeping bays close to the pad and others form long headlands.
    cape_lobes = np.power(cape_field, 1.35)

    volcanic_ridges = ridged_multifractal(
        seed, 521, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((4200.0, 0.55), (1950.0, 0.30), (920.0, 0.15)),
        sharpness=1.45,
        symmetry="point",
    )
    reef_noise = apply_symmetry(
        smooth_value_noise(seed, 541, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 1900.0),
        "point",
    )

    strike_angle = float(rng.uniform(0.0, math.pi))

    # Distance to open-ocean edges: irregular organic outer ocean margin (never a straight rectangle).
    to_edge = np.minimum(half_x - np.abs(grid_x), half_y - np.abs(grid_y))
    edge_warped = to_edge + 360.0 * macro_coast + 140.0 * shore_crags
    edge_band = max(min_dim * 0.105, 920.0)
    edge_sea_taper = smoothstep(edge_warped / edge_band)
    border_room = smoothstep((edge_warped - max(min_dim * 0.06, 560.0)) / max(min_dim * 0.14, 1400.0))

    # 2. Build organic non-circular landmass masks.
    # Key rule: every pad sits STRICTLY INSIDE an irregular warped shoreline whose minimum radius
    # exceeds the pad radius, while outward capes & peninsulas vary dramatically by direction!
    pad_fields = organic_pad_fields(seed, world_width_hu, world_height_hu, sampling, symmetry="point")
    land_mask = np.zeros_like(grid_x, dtype=np.float64)
    island_core = np.zeros_like(grid_x, dtype=np.float64)
    pad_union = np.zeros_like(grid_x, dtype=np.float64)
    pad_relief_clear = np.zeros_like(grid_x, dtype=np.float64)

    def _soft_union(current: np.ndarray, incoming: np.ndarray) -> np.ndarray:
        return 1.0 - (1.0 - current) * (1.0 - incoming)

    def _add_organic_island(
        pt: Point2D,
        min_dry_radius_hu: float,
        cape_reach_hu: float,
        beach_span_hu: float,
        *,
        aspect: float = 1.32,
        angle_offset: float = 0.0,
        harmonic_phase: float = 0.0,
    ) -> None:
        nonlocal land_mask, island_core
        raw_dx = grid_x - float(pt.x)
        raw_dy = grid_y - float(pt.y)
        raw_r = np.hypot(raw_dx, raw_dy)

        # Low-order asymmetric angular lobes (2 + 3 + 5-lobe) break oval/circular symmetry around every
        # resource islet and harbor island while staying 100% point-symmetric between BE <-> NF pairs!
        theta = np.arctan2(raw_dy, raw_dx)
        if math.hypot(float(pt.x), float(pt.y)) > 1.0:
            theta_local = theta - math.atan2(float(pt.y), float(pt.x))
            ang_lobe = (
                0.38 * np.cos(3.0 * (theta_local - harmonic_phase))
                + 0.30 * np.cos(2.0 * (theta_local - (strike_angle + angle_offset)))
                + 0.20 * np.sin(5.0 * theta_local + harmonic_phase)
                + 0.12 * np.cos(4.0 * (theta_local - harmonic_phase))
            )
        else:
            ang_lobe = (
                0.52 * np.cos(2.0 * (theta - (strike_angle + angle_offset)))
                + 0.30 * np.cos(4.0 * (theta - harmonic_phase))
                + 0.18 * np.sin(2.0 * theta + harmonic_phase)
            )
        ang_factor = np.clip(0.5 + 0.5 * ang_lobe, 0.0, 1.0)

        # Domain-warped directional radius: strictly >= min_dry_radius_hu everywhere so the flat pad NEVER
        # pokes through the beach as a circular arc, while extending outward by cape_reach_hu into irregular headlands!
        w_dx = raw_dx + 0.55 * warp_dx * smoothstep(raw_r / max(min_dry_radius_hu * 1.1, 600.0))
        w_dy = raw_dy + 0.55 * warp_dy * smoothstep(raw_r / max(min_dry_radius_hu * 1.1, 600.0))
        ca = math.cos(strike_angle + angle_offset)
        sa = math.sin(strike_angle + angle_offset)
        along = w_dx * ca + w_dy * sa
        across = -w_dx * sa + w_dy * ca
        # Gentle elongation along strike (keeps min axis >= 1.0 of raw_r via min with raw_r where needed).
        stretched_r = np.hypot(along / aspect, across)

        # Local shoreline radius in HU: guaranteed >= min_dry_radius_hu + 120 HU, swelling organically into capes!
        # Keep at least 42% cape reach even toward the outer sea so harbor base islands never look oval/rounded!
        cape_room = np.maximum(border_room, 0.42)
        shore_r = (
            min_dry_radius_hu
            + 120.0
            + cape_reach_hu * cape_room * (0.58 * cape_lobes + 0.42 * ang_factor)
            + 280.0 * shore_crags * cape_room * smoothstep((raw_r - min_dry_radius_hu * 0.68) / 420.0)
        )
        # Ensure minimum dry coverage around the pad itself (raw_r <= min_dry_radius_hu is always dry land),
        # while the outer shoreline follows the warped, anisotropic, cape-sculpted contour!
        effective_r = np.minimum(stretched_r, raw_r * 1.04)
        m = 1.0 - smoothstep((effective_r - shore_r) / max(beach_span_hu, 360.0))
        c = 1.0 - smoothstep((effective_r - shore_r * 0.76) / max(beach_span_hu * 0.88, 320.0))
        land_mask = _soft_union(land_mask, m)
        island_core = _soft_union(island_core, c)

    warp_fields = (warp_dx, warp_dy)

    def _add_relief_clear(pt: Point2D, inner_r: float, fade_r: float) -> None:
        nonlocal pad_relief_clear
        dx = grid_x - float(pt.x)
        dy = grid_y - float(pt.y)
        raw_r = np.hypot(dx, dy)
        ramp = smoothstep(raw_r / max(inner_r * 0.95, 480.0))
        warped_r = np.hypot(dx + 0.45 * warp_dx * ramp, dy + 0.45 * warp_dy * ramp)
        effective_r = np.minimum(warped_r, raw_r)
        local_inner = inner_r + inner_r * 0.16 * cape_lobes
        local_fade = np.maximum(fade_r * (0.72 + 0.56 * cape_field), 360.0)
        pad_relief_clear = np.maximum(pad_relief_clear, 1.0 - smoothstep((effective_r - local_inner) / local_fade))

    base_r = float(base_pad_radius_hu) if base_pad_radius_hu is not None else 2048.0
    base_aspect = float(rng.uniform(1.26, 1.46))
    base_phase = float(rng.uniform(0.0, math.pi))
    for pt in base_points:
        _add_organic_island(
            pt,
            min_dry_radius_hu=max(base_r * 1.02, 2060.0),
            cape_reach_hu=float(rng.uniform(1050.0, 1480.0)),
            beach_span_hu=800.0,
            aspect=base_aspect,
            harmonic_phase=base_phase,
        )
        pad_union = np.maximum(
            pad_union,
            organic_pad_factor((pt,), base_r, world_width_hu, world_height_hu, sampling, seed=seed, symmetry="point", pad_fields=pad_fields, warp_fields=warp_fields, lobe_gain=0.34),
        )
        _add_relief_clear(pt, base_r * 1.14, 820.0)

    res_r = float(resource_pad_radius_hu) if resource_pad_radius_hu is not None else 512.0
    res_aspect = float(rng.uniform(1.30, 1.56))
    res_angle = float(rng.uniform(-0.7, 0.7))
    res_phase = float(rng.uniform(0.0, math.pi))
    for pt in resource_points:
        _add_organic_island(
            pt,
            min_dry_radius_hu=max(res_r * 1.18, 640.0),
            cape_reach_hu=float(rng.uniform(720.0, 1120.0)),
            beach_span_hu=680.0,
            aspect=res_aspect,
            angle_offset=res_angle,
            harmonic_phase=res_phase,
        )
        pad_union = np.maximum(
            pad_union,
            organic_pad_factor((pt,), res_r, world_width_hu, world_height_hu, sampling, seed=seed, symmetry="point", pad_fields=pad_fields, warp_fields=warp_fields, lobe_gain=0.34),
        )
        _add_relief_clear(pt, max(res_r * 1.9, 980.0), 760.0)

    for pt, radius in plot_pads:
        _add_organic_island(
            pt,
            min_dry_radius_hu=max(float(radius) * 1.08, 820.0),
            cape_reach_hu=760.0,
            beach_span_hu=680.0,
            aspect=1.28,
        )
        pad_union = np.maximum(
            pad_union,
            organic_pad_factor((pt,), float(radius), world_width_hu, world_height_hu, sampling, seed=seed, symmetry="point", pad_fields=pad_fields, warp_fields=warp_fields, lobe_gain=0.34),
        )
        _add_relief_clear(pt, float(radius) * 1.4, 680.0)

    resolved_res_h = tuple(float(resource_heights[i]) if i < len(resource_heights) else 0.0 for i in range(len(resource_points)))
    resolved_plot_h = tuple(float(plot_heights[i]) if i < len(plot_heights) else 0.0 for i in range(len(plot_pads)))
    resolved_junc_h = tuple(float(junction_heights[i]) if i < len(junction_heights) else 0.0 for i in range(len(junction_points)))

    # Keep junction flat clearing compact (~680 HU) by default, honoring any individual junction.radius override.
    junc_flat_r = min(max(float(settings.junction_basin_radius_hu) * 0.50, 640.0), 740.0) if settings.junction_basin_radius_hu > 0.0 else 680.0
    junc_aspect = float(rng.uniform(1.32, 1.58))
    junc_angle = float(rng.uniform(-0.6, 0.6))
    junc_phase = float(rng.uniform(0.0, math.pi))
    resolved_junc_radii: list[float] = []
    for idx, pt in enumerate(junction_points):
        custom_r = junction_radii_hu[idx] if idx < len(junction_radii_hu) else None
        eff_jr = float(custom_r) if custom_r is not None else junc_flat_r
        resolved_junc_radii.append(eff_jr)
        _add_organic_island(
            pt,
            min_dry_radius_hu=eff_jr * 1.06,
            cape_reach_hu=float(rng.uniform(780.0, 1180.0)),
            beach_span_hu=700.0,
            aspect=junc_aspect,
            angle_offset=junc_angle,
            harmonic_phase=junc_phase,
        )
        if custom_r is not None or settings.junction_basin_radius_hu > 0.0:
            pad_union = np.maximum(
                pad_union,
                organic_pad_factor((pt,), eff_jr, world_width_hu, world_height_hu, sampling, seed=seed, symmetry="point", pad_fields=pad_fields, warp_fields=warp_fields, lobe_gain=0.34),
            )
            _add_relief_clear(pt, eff_jr * 1.35, 760.0)

    # Fallback scenic point-symmetric archipelago if a brand-new map has no bases/routes yet.
    if not base_points and not routes and not resource_points and not junction_points:
        main_x = world_width_hu * float(rng.uniform(0.22, 0.30))
        main_y = world_height_hu * float(rng.uniform(-0.18, 0.18))
        main_r = min_dim * float(rng.uniform(0.11, 0.15))
        _add_organic_island(Point2D(-main_x, main_y), main_r, min_dim * 0.12, 980.0, aspect=1.45, harmonic_phase=0.3)
        _add_organic_island(Point2D(main_x, -main_y), main_r, min_dim * 0.12, 980.0, aspect=1.45, harmonic_phase=0.3)
        if float(rng.random()) < 0.65:
            _add_organic_island(Point2D(0.0, 0.0), min_dim * 0.075, min_dim * 0.10, 860.0, aspect=1.40, angle_offset=0.6, harmonic_phase=1.1)
        flank_x = world_width_hu * float(rng.uniform(-0.18, 0.18))
        flank_y = world_height_hu * float(rng.uniform(0.20, 0.29))
        flank_r = min_dim * float(rng.uniform(0.06, 0.09))
        _add_organic_island(Point2D(flank_x, flank_y), flank_r, min_dim * 0.095, 820.0, aspect=1.55, angle_offset=-0.5, harmonic_phase=2.0)
        _add_organic_island(Point2D(-flank_x, -flank_y), flank_r, min_dim * 0.095, 820.0, aspect=1.55, angle_offset=-0.5, harmonic_phase=2.0)

    # Route sandbars / tidal causeways linking islands cleanly across open ocean channels.
    route_dist, organic_route_dist, route_widths = organic_route_distance(
        routes, world_width_hu, world_height_hu, sampling, endpoint_points,
        warp_fields=warp_fields, warp_scale=0.55, fillet_k_hu=760.0,
    )
    has_routes = bool(routes) and np.isfinite(route_dist).any()
    if has_routes:
        route_radius = np.maximum(route_widths * 0.42, 224.0)
        # Natural irregular sandy spits & shoals flaring along domain-warped causeways (centerline stays strictly dry!).
        spit_swell = (0.55 * cape_lobes + 0.25 * (0.5 + 0.5 * shore_crags)) * np.maximum(route_radius * 1.15, 320.0)
        causeway_mask = 1.0 - smoothstep((organic_route_dist - (route_radius * 0.62 + spit_swell)) / np.maximum(route_radius * 0.95, 360.0))
        corridor_inner = 1.0 - smoothstep((route_dist - route_radius * 0.66) / np.maximum(route_radius * 0.48, 200.0))
    else:
        causeway_mask = np.zeros_like(grid_x, dtype=np.float64)
        corridor_inner = np.zeros_like(grid_x, dtype=np.float64)

    # Protect gameplay pads & route cores, and apply smooth organic coastal bays/headlands on outer shores.
    play_protect = np.maximum(corridor_inner, pad_union)
    # Only modulate the outer coastal skirt (STRICTLY outside play_protect + halo!) so pads stay buried inside land.
    pad_safe_halo = smoothstep((land_mask - 0.12) / 0.36) * (1.0 - smoothstep((land_mask - 0.66) / 0.30)) * (1.0 - play_protect)
    land_sculpted = np.clip(
        land_mask + (0.24 * macro_coast + 0.14 * shore_crags) * pad_safe_halo,
        0.0,
        1.0,
    )
    land_mask = np.maximum(land_sculpted * edge_sea_taper, play_protect)
    combined_land = _soft_union(
        land_mask,
        causeway_mask * np.maximum(edge_sea_taper, corridor_inner),
    )
    combined_land = np.maximum(combined_land, play_protect)

    # 3. Convert landmass mask to smooth tropical bathymetry:
    # deep ocean -> turquoise coral shoals -> golden beach skirt -> lush green island plateau!
    seabed_z = ISLANDS_SEABED_MIN_HU + 64.0 * reef_noise
    reef_shelf_t = smoothstep(combined_land / 0.52)
    beach_t = smoothstep((combined_land - 0.42) / 0.30)
    lush_interior_t = smoothstep((land_mask - 0.54) / 0.32)
    heights = seabed_z + (ISLANDS_WATER_LEVEL_HU - 32.0 - seabed_z) * reef_shelf_t
    heights = heights + (ISLANDS_CAUSEWAY_CLEARANCE_HU + 18.0 + 32.0) * beach_t
    heights = heights + (92.0 + 44.0 * cape_field) * lush_interior_t

    # 4. Smooth broad volcanic hills & coastal headlands strictly outside wide pad clearance halos
    # (gentle natural ridges instead of noisy gray rock crumbs).
    relief_protect = np.maximum(play_protect, pad_relief_clear)
    interior_free = np.clip(island_core * (1.0 - relief_protect) * smoothstep((land_mask - 0.52) / 0.32), 0.0, 1.0)
    broad_volcano = smoothstep((volcanic_ridges - 0.25) / 0.65)
    peak_shape = np.power(interior_free, 1.45) * (0.25 + 0.75 * broad_volcano)
    heights = heights + peak_shape * (relief_scale * 0.62)

    # Sheltered rear volcanic ridge behind each base island (warped into a natural coastal bluff/headland).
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
            rear_arc = smoothstep((dot - 0.12) / 0.52)
            ring = smoothstep((dist - base_r * 1.12) / 520.0) * (1.0 - smoothstep((dist - base_r * 1.95) / 720.0))
            backdrop = rear_arc * ring * edge_sea_taper * (1.0 - play_protect) * smoothstep((land_mask - 0.46) / 0.34)
            heights = heights + backdrop * (0.38 + 0.62 * broad_volcano) * (relief_scale * 0.54)

    # 5. Elongated outer volcanic skerries, barrier-reef chains & uninhabited islets in open water (never round dots!).
    inner_sea_margin = smoothstep((edge_warped - max(min_dim * 0.115, 1020.0)) / 680.0)
    open_ocean = (1.0 - smoothstep((combined_land - 0.08) / 0.24)) * edge_sea_taper * inner_sea_margin * (1.0 - play_protect)
    skerry_field = domain_warped_fbm(
        seed, 557, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((3800.0, 0.56), (1650.0, 0.29), (740.0, 0.15)),
        warp_wavelength_hu=2600.0,
        warp_amplitude_hu=980.0,
        symmetry="point",
    )
    skerry_signed = _signed_stretch(skerry_field, gain=1.0)
    sea_islets = smoothstep((skerry_signed - float(rng.uniform(0.56, 0.70))) / 0.32) * open_ocean
    reef_count = int(rng.integers(2, 4))
    for _ in range(reef_count):
        sx = float(rng.uniform(-0.36, 0.36)) * world_width_hu
        sy = float(rng.uniform(-0.34, 0.34)) * world_height_hu
        reef_len = min_dim * float(rng.uniform(0.085, 0.145))
        reef_w = reef_len / float(rng.uniform(2.3, 3.3))
        ang = strike_angle + float(rng.uniform(-0.65, 0.65))
        ca, sa = math.cos(ang), math.sin(ang)
        for px, py in ((sx, sy), (-sx, -sy)):
            rx = warped_x - px
            ry = warped_y - py
            u_r = (rx * ca + ry * sa) / reef_len
            v_r = (-rx * sa + ry * ca) / reef_w
            ridge_d = np.hypot(u_r, v_r) - 0.32 * shore_crags
            skerry = (1.0 - smoothstep((ridge_d - 0.52) / 0.72)) * open_ocean
            sea_islets = np.maximum(sea_islets, skerry)
    heights = heights + sea_islets * (310.0 + 0.38 * relief_scale * (0.35 + 0.65 * broad_volcano))

    # 6. Stream-power volcanic ravines, thermal talus & cliff ledges on steep island slopes (off pads/routes).
    peak_zone = smoothstep((heights - (ISLANDS_WATER_LEVEL_HU + 160.0)) / 240.0) * (1.0 - play_protect)
    if settings.wall_erosion_hu > 0.0:
        heights = stream_power_erosion(
            heights,
            world_width_hu,
            world_height_hu,
            peak_zone,
            strength_hu=min(float(settings.wall_erosion_hu), 180.0) * 1.1,
            passes=2,
            talus_angle_deg=40.0,
            symmetry="point",
            min_height_hu=ISLANDS_SEABED_MIN_HU,
        )
    if settings.wall_terrace_hu > 0.0:
        step = max(float(settings.wall_terrace_hu), 260.0)
        drift = apply_symmetry(
            smooth_value_noise(seed, 569, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 2400.0),
            "point",
        )
        shelves = terraced(heights, step, 0.4 * step * drift)
        heights = heights * (1.0 - 0.45 * peak_zone) + shelves * (0.45 * peak_zone)

    # 7. Level all gameplay pads strictly dry above sea level & clamp route causeway grades.
    resolved_base_h = tuple(float(base_heights[i]) if i < len(base_heights) else 0.0 for i in range(len(base_points)))
    pad_stamps: list[tuple[Point2D, float, float]] = []
    if base_pad_radius_hu is not None and base_points:
        base_z = ISLANDS_WATER_LEVEL_HU + 152.0
        for pt, bh in zip(base_points, resolved_base_h):
            target_z = base_z + bh
            if bh < 0.0:
                target_z = max(ISLANDS_WATER_LEVEL_HU + 28.0, target_z)
            pad_stamps.append((pt, float(base_pad_radius_hu), target_z))
    if resource_pad_radius_hu is not None and resource_points:
        res_z = ISLANDS_WATER_LEVEL_HU + 128.0
        for pt, rh in zip(resource_points, resolved_res_h):
            pad_stamps.append((pt, float(resource_pad_radius_hu), res_z + rh))
    for (pt, radius), ph in zip(plot_pads, resolved_plot_h):
        pad_stamps.append((pt, float(radius), ISLANDS_WATER_LEVEL_HU + 152.0 + ph))
    for idx, (pt, jh) in enumerate(zip(junction_points, resolved_junc_h)):
        custom_r = junction_radii_hu[idx] if idx < len(junction_radii_hu) else None
        if custom_r is not None or settings.junction_basin_radius_hu > 0.0 or abs(jh) > 1e-6:
            pad_stamps.append((pt, resolved_junc_radii[idx], ISLANDS_WATER_LEVEL_HU + 124.0 + jh))

    relief_stamps = tuple((pt, r) for pt, r, _z in pad_stamps)
    pad_weight = relief_pad_weight(
        relief_stamps, world_width_hu, world_height_hu, sampling,
        seed=seed, pad_fields=pad_fields, warp_fields=warp_fields,
    )
    dry_playable = (
        smoothstep((heights - (ISLANDS_WATER_LEVEL_HU + 36.0)) / 48.0)
        * np.clip(combined_land, 0.0, 1.0)
        * (1.0 - np.clip(peak_shape, 0.0, 1.0))
        * pad_weight
    )
    if settings.floor_relief_hu > 0.0:
        swells = playable_floor_swells(
            seed, world_width_hu, world_height_hu, sampling,
            float(settings.floor_relief_wavelength_hu), symmetry="point",
        )
        heights = heights + 0.30 * float(settings.floor_relief_hu) * swells * dry_playable
    if settings.floor_hills_hu > 0.0 and has_routes:
        clear = np.maximum(route_widths * 0.25, 260.0)
        lane = np.clip((route_dist - clear) / np.maximum(route_widths * 0.30, 180.0), 0.0, 1.0)
        mounds = playable_floor_mounds(seed, world_width_hu, world_height_hu, sampling, symmetry="point")
        heights = heights + 0.65 * float(settings.floor_hills_hu) * mounds * lane * dry_playable

    if settings.smoothing_sigma_hu > 0.0:
        heights = gaussian_smooth(heights, min(float(settings.smoothing_sigma_hu), 105.0), world_width_hu, world_height_hu)

    if settings.floor_detail_hu > 0.0:
        detail = playable_floor_detail(seed, world_width_hu, world_height_hu, sampling, symmetry="point")
        heights = heights + float(settings.floor_detail_hu) * detail * dry_playable

    if has_routes:
        causeway_target = ISLANDS_WATER_LEVEL_HU + ISLANDS_CAUSEWAY_CLEARANCE_HU + 16.0 * reef_noise
        low_route = corridor_inner * smoothstep((ISLANDS_WATER_LEVEL_HU + 85.0 - heights) / 90.0)
        heights = heights * (1.0 - low_route) + np.maximum(heights, causeway_target) * low_route
        heights = grade_clamp_along_mask(heights, world_width_hu, world_height_hu, np.clip(corridor_inner * 1.2, 0.0, 1.0), max_slope_degrees=13.0, iterations=26)
        center_mask = 1.0 - smoothstep((route_dist - route_radius * 0.65) / np.maximum(route_radius * 0.50, 224.0))
        heights = np.maximum(heights, (ISLANDS_WATER_LEVEL_HU + ISLANDS_CAUSEWAY_CLEARANCE_HU) * center_mask)

    # Organic soft pad transitions keep gameplay interiors flat without circular rims on island hillsides.
    heights = flatten_pads_to_targets(
        heights, tuple(pad_stamps), world_width_hu, world_height_hu, sampling,
        sharp=False, seed=seed, symmetry="point", pad_fields=pad_fields, warp_fields=warp_fields,
    )

    # Guarantee 360° outer border stays cleanly submerged so main ocean docks smoothly into 3D-skybox ocean.
    outer_border_sea = 1.0 - smoothstep(edge_warped / max(min_dim * 0.055, 520.0))
    outer_border_sea = outer_border_sea * (1.0 - play_protect)
    heights = heights * (1.0 - outer_border_sea) + np.minimum(heights, ISLANDS_WATER_LEVEL_HU - 140.0) * outer_border_sea

    floor_protect = (play_protect >= 0.45) | (heights <= ISLANDS_WATER_LEVEL_HU + 24.0)
    floor_min = min(ISLANDS_SEABED_MIN_HU, *(z for _pt, _r, z in pad_stamps)) if pad_stamps else ISLANDS_SEABED_MIN_HU
    heights = _smooth_wall_creases(heights, floor_protect, min_height_hu=floor_min)
    heights = np.maximum(heights, floor_min)

    # Keep open ocean out of clickable walkability zones so clicking water never walls off
    # shorelines, while dry volcanic peaks and jagged offshore islets stay independent zones.
    intent = (
        (play_protect >= 0.35)
        | (heights <= ISLANDS_WATER_LEVEL_HU + 6.0)
        | ((sea_islets < 0.20) & (peak_shape < 0.45))
    )
    return heights, intent, ISLANDS_WATER_LEVEL_HU, ("north", "south", "east", "west")
