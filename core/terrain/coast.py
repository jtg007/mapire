"""High-end procedural Coast landscape generator (pure NumPy, layout-authoritative).

Automatically aligns the coastline parallel to the BE<->NF base axis with mirror
symmetry so both teams receive identical coastal bay/beach access and inland
highland flanks:

- Open ocean along the seaward edge (real constant-Z water at ``COAST_WATER_LEVEL_HU``),
  dropping cleanly to a submerged seabed and continuing seamlessly into the 3D skybox.
- Domain-warped scalloped coastline forming sweeping sandy crescent bays and jutting
  wave-cut rocky headlands.
- Two-tier inland coastal geography: a scenic dry coastal highway shelf overlooking
  the surf + terraced inland coastal bluffs/ridges with eroded gullies.
- Every base pad, resource pad, build plot, junction basin, and route corridor is
  guaranteed strictly dry above water with vehicle-climbable grades.
- Offshore rocky sea-stacks rise dramatically from the shallow bays outside play lanes.
"""

from __future__ import annotations

import numpy as np

from ..layout import EndpointKind, Point2D, Route, SymmetryMode
from ..terrain_settings import TerrainSettings
from .geology import harmonic_embed_pads, resolve_adaptive_base_heights
from .heightfield import GridSampling
from .noise import smooth_value_noise
from .primitives import (
    _fill_cliff_foot_ditches,
    _smooth_wall_creases,
    apply_symmetry,
    base_pad_factor,
    coastal_axis_info,
    domain_warped_fbm,
    drainage,
    flatten_pads_to_targets,
    gaussian_smooth,
    grade_clamp_along_mask,
    organic_coordinate_warp,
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
    worley_cellular_field,
)

COAST_WATER_LEVEL_HU = 280.0
COAST_SEABED_MIN_HU = 56.0
COAST_BEACH_CLEARANCE_HU = 52.0     # minimum dry route height above sea level
COAST_BASE_CLEARANCE_HU = 96.0      # bases sit comfortably dry on coastal/inland terraces
COAST_RESOURCE_CLEARANCE_HU = 68.0  # resources stay dry with safe refinery build margin


def generate_coast(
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
    """Generate ``(heights, intent_mask, water_level_hu, open_water_edges)`` for the Coast landscape."""

    grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
    half_x = world_width_hu / 2.0
    half_y = world_height_hu / 2.0
    sea_edge, sym = coastal_axis_info(base_points, world_width_hu, world_height_hu)
    relief_scale = max(float(settings.terrain_height_hu), 512.0)

    # Normalized inland progress u in [0, 1]: 0 at open sea edge, 1 at far inland edge.
    if sea_edge == "south":
        inland_u = (grid_y + half_y) / max(world_height_hu, 1.0)
        coast_span = world_height_hu
        along_norm = np.abs(grid_x) / max(half_x, 1.0)
        to_inland_edge = half_y - grid_y
        to_side_edge = half_x - np.abs(grid_x)
    else:
        inland_u = (half_x - grid_x) / max(world_width_hu, 1.0)
        coast_span = world_width_hu
        along_norm = np.abs(grid_y) / max(half_y, 1.0)
        to_inland_edge = grid_x + half_x
        to_side_edge = half_y - np.abs(grid_y)

    # 1. Domain-warped organic shoreline with sweeping bays & jutting rocky headlands.
    coast_warp = domain_warped_fbm(
        seed, 401, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((6400.0, 0.58), (2800.0, 0.28), (1200.0, 0.14)),
        warp_wavelength_hu=4800.0,
        warp_amplitude_hu=1150.0,
        symmetry=sym,
    )
    headland_noise = domain_warped_fbm(
        seed, 419, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((4200.0, 0.65), (1700.0, 0.35)),
        warp_wavelength_hu=3200.0,
        warp_amplitude_hu=650.0,
        symmetry=sym,
    )
    # Shoreline meanders between 23% and 39% inland from the ocean edge so bays & surf are prominent.
    shore_u = 0.31 + (coast_warp - 0.5) * 0.16
    # Gently curve side headlands without creating boxed-in breakwater walls at the extreme edges.
    shore_u = shore_u - 0.030 * smoothstep((along_norm - 0.74) / 0.26)
    dist_inland_hu = (inland_u - shore_u) * coast_span

    # 2. Coastal shelf profile: deep offshore seabed -> shallow surf zone -> beach/headland bluff -> inland highlands.
    seabed_detail = smooth_value_noise(
        seed, 431, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 2200.0
    )
    seabed_detail = apply_symmetry(seabed_detail, sym)

    # Underwater (dist_inland_hu < 0): gentle turquoise surf shelf dropping into deeper ocean.
    sea_depth_t = smoothstep(-dist_inland_hu / max(0.20 * coast_span, 1800.0))
    seabed_z = COAST_WATER_LEVEL_HU - (24.0 + (COAST_WATER_LEVEL_HU - COAST_SEABED_MIN_HU - 24.0) * (sea_depth_t ** 0.85))
    seabed_z = seabed_z + (seabed_detail - 0.5) * 26.0 * (1.0 - 0.5 * sea_depth_t)

    # Landward (dist_inland_hu >= 0): mix of sandy crescent bays (low beach apron) and rocky headlands (steep coastal bluffs).
    is_headland = smoothstep((headland_noise - 0.44) / 0.28)
    beach_run_hu = 1400.0 * (1.0 - 0.62 * is_headland) + 380.0
    coastal_rise_t = smoothstep(dist_inland_hu / beach_run_hu)
    bluff_height_hu = (80.0 + 210.0 * is_headland) * min(1.3, relief_scale / 1280.0)
    coastal_shelf_z = COAST_WATER_LEVEL_HU + 16.0 + bluff_height_hu * coastal_rise_t

    # Inland highlands rise smoothly beyond the coastal shelf into terraced coastal mountains.
    inland_ridge_t = smoothstep((inland_u - 0.46) / 0.50)
    ridges = ridged_multifractal(
        seed, 443, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((5200.0, 0.52), (2400.0, 0.30), (1100.0, 0.18)),
        sharpness=1.45,
        symmetry=sym,
    )
    inland_hills = (0.35 + 0.65 * ridges) * relief_scale * (inland_ridge_t ** 1.15)
    land_z = coastal_shelf_z + inland_hills

    # Smooth transition across the shoreline (no vertical seam at dist == 0).
    shore_blend = smoothstep((dist_inland_hu + 220.0) / 440.0)
    heights = seabed_z * (1.0 - shore_blend) + land_z * shore_blend

    # 3. Organic curving inland cliff amphitheater on the 3 non-ocean sides:
    #    generously filleted inland corners & deep sweeping promontories/alcoves break up any
    #    rectangular box cliff line while connecting directly into the 3D-skybox mountain range.
    land_mask = smoothstep((dist_inland_hu - 320.0) / 2400.0)
    warp_fields = organic_coordinate_warp(seed, world_width_hu, world_height_hu, sampling, symmetry=sym)
    _, headland_fracture = worley_cellular_field(
        seed, 479, world_width_hu, world_height_hu, sampling,
        cell_size_hu=3400.0, symmetry=sym, warp_fields=warp_fields, warp_gain=0.60,
    )
    rim_wave = (
        (coast_warp - 0.5) * 3200.0
        + (headland_noise - 0.5) * 1600.0
        + (headland_fracture - 0.42) * 1250.0
    )
    inland_corner_dist = np.maximum(smooth_min(to_inland_edge, to_side_edge, 3400.0), 0.0)
    inland_rim_t = smoothstep(1.0 - (inland_corner_dist + rim_wave) / max(0.24 * coast_span, 3200.0)) * land_mask
    inland_back_t = smoothstep(1.0 - (to_inland_edge + rim_wave * 0.95) / max(0.22 * coast_span, 2900.0))
    side_rim_t = smoothstep(1.0 - (to_side_edge + rim_wave * 0.90) / max(0.18 * min(world_width_hu, world_height_hu), 2400.0)) * land_mask
    rim_mask = np.maximum(np.maximum(inland_back_t, inland_rim_t), side_rim_t)
    rim_boost = (0.36 + 0.64 * ridges) * relief_scale * 0.68 * rim_mask
    heights = heights + rim_boost

    # 4. Layout-authoritative sculpting: routes, bases, resources, build plots, junctions stay dry & playable.
    pad_fields = organic_pad_fields(seed, world_width_hu, world_height_hu, sampling, symmetry=sym)
    # Sculpt fractured wave-cut coastal ridges into inland highlands before layout blending.
    heights = heights + (headland_fracture - 0.35) * 0.22 * relief_scale * (inland_ridge_t ** 1.1)

    route_dist, organic_route_dist, route_widths = organic_route_distance(
        routes, world_width_hu, world_height_hu, sampling, endpoint_points,
        warp_fields=warp_fields, warp_scale=0.65, fillet_k_hu=880.0,
    )
    has_routes = bool(routes) and np.isfinite(route_dist).any()
    if has_routes:
        route_radius = np.maximum(route_widths * 0.5, 256.0)
        # Domain-warped smooth-min corridor carved through inland hills AND raised into a coastal berm near water.
        corridor_swell = (0.50 * pad_fields[0] + 0.22 * pad_fields[1]) * np.maximum(route_radius * 0.78, 240.0)
        corridor_rim = np.maximum(route_radius * 1.15 * (0.75 + 0.50 * pad_fields[1]), 384.0)
        corridor_inner = 1.0 - smoothstep((organic_route_dist - (route_radius * 0.95 + corridor_swell)) / corridor_rim)
        # Target scenic route elevation: gentle coastal terrace near shore, smooth climbing pass inland.
        route_target_z = (
            COAST_WATER_LEVEL_HU
            + COAST_BEACH_CLEARANCE_HU
            + 36.0
            + 0.22 * relief_scale * smoothstep((inland_u - 0.42) / 0.48)
            + 65.0 * (coast_warp - 0.5) * smoothstep((inland_u - 0.35) / 0.35)
        )
        route_target_z = np.maximum(route_target_z, COAST_WATER_LEVEL_HU + COAST_BEACH_CLEARANCE_HU)
        heights = heights * (1.0 - corridor_inner) + route_target_z * corridor_inner
    else:
        corridor_inner = np.zeros_like(heights)

    # Level protected pads (bases, resources, build plots, junction basins) strictly dry above water
    # using organic non-circular coastal terraces.
    pad_stamps: list[tuple[Point2D, float, float]] = []
    pad_reach_scales: list[float] = []
    pad_union = np.zeros_like(heights)
    eff_wl = float(settings.water_level_hu) if settings.water_level_hu is not None else COAST_WATER_LEVEL_HU

    def _sample_grid_z(pt: Point2D) -> float:
        gx = int(round(np.clip((pt.x + half_x) / max(world_width_hu, 1.0) * (sampling.grid_width - 1), 0, sampling.grid_width - 1)))
        gy = int(round(np.clip((pt.y + half_y) / max(world_height_hu, 1.0) * (sampling.grid_height - 1), 0, sampling.grid_height - 1)))
        return float(heights[gy, gx])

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
    resolved_base_r = tuple(
        float(base_pad_radii_hu[i])
        if (i < len(base_pad_radii_hu) and base_pad_radii_hu[i] is not None)
        else (float(base_pad_radius_hu) if base_pad_radius_hu is not None else None)
        for i in range(len(base_points))
    )
    resolved_res_r = tuple(
        float(resource_pad_radii_hu[i])
        if (i < len(resource_pad_radii_hu) and resource_pad_radii_hu[i] is not None)
        else (float(resource_pad_radius_hu) if resource_pad_radius_hu is not None else None)
        for i in range(len(resource_points))
    )
    adaptive_base_targets: tuple[float, ...] = ()
    if base_points and any(r is not None and r > 0.0 for r in resolved_base_r):
        if not has_isolated_auto_bases and all(resolved_base_connected):
            # Keep symmetric base elevations so neither team starts higher/lower than the other.
            base_z = max(
                COAST_WATER_LEVEL_HU + COAST_BASE_CLEARANCE_HU,
                float(np.median([_sample_grid_z(pt) for pt in base_points])),
            )
            base_z = min(base_z, COAST_WATER_LEVEL_HU + COAST_BASE_CLEARANCE_HU + 0.25 * relief_scale)
            for pt, bh, r_opt in zip(base_points, resolved_base_h, resolved_base_r):
                if r_opt is None or r_opt <= 0.0:
                    continue
                target_z = base_z + bh
                if bh < 0.0:
                    target_z = max(COAST_WATER_LEVEL_HU + 28.0, target_z)
                pad_stamps.append((pt, r_opt, target_z))
                pad_reach_scales.append(1.65)
                pad_union = np.maximum(pad_union, organic_pad_factor((pt,), r_opt, world_width_hu, world_height_hu, sampling, seed=seed, symmetry=sym, pad_fields=pad_fields, warp_fields=warp_fields))
        else:
            adaptive_base_targets = resolve_adaptive_base_heights(
                heights,
                world_width_hu,
                world_height_hu,
                base_points,
                resolved_base_h,
                resolved_base_auto,
                resolved_base_connected,
                default_floor_z_hu=eff_wl + COAST_BASE_CLEARANCE_HU,
                symmetry_mode=symmetry_mode,
                min_auto_z_hu=eff_wl + COAST_BASE_CLEARANCE_HU,
                min_manual_z_hu=eff_wl + 28.0,
            )
            conn_pts = [pt for pt, conn in zip(base_points, resolved_base_connected) if conn]
            conn_base_z = 0.0
            if conn_pts:
                conn_base_z = max(
                    COAST_WATER_LEVEL_HU + COAST_BASE_CLEARANCE_HU,
                    float(np.median([_sample_grid_z(pt) for pt in conn_pts])),
                )
                conn_base_z = min(conn_base_z, COAST_WATER_LEVEL_HU + COAST_BASE_CLEARANCE_HU + 0.25 * relief_scale)
            for idx, (pt, bh, r_opt) in enumerate(zip(base_points, resolved_base_h, resolved_base_r)):
                if r_opt is None or r_opt <= 0.0:
                    continue
                if resolved_base_connected[idx]:
                    target_z = conn_base_z + bh
                    if bh < 0.0:
                        target_z = max(COAST_WATER_LEVEL_HU + 28.0, target_z)
                else:
                    target_z = adaptive_base_targets[idx]
                pad_stamps.append((pt, r_opt, target_z))
                pad_reach_scales.append(2.3 if base_is_isolated_auto[idx] else 1.65)
                pad_union = np.maximum(pad_union, organic_pad_factor((pt,), r_opt, world_width_hu, world_height_hu, sampling, seed=seed, symmetry=sym, pad_fields=pad_fields, warp_fields=warp_fields))

    resolved_res_h = tuple(float(resource_heights[i]) if i < len(resource_heights) else 0.0 for i in range(len(resource_points)))
    resolved_plot_h = tuple(float(plot_heights[i]) if i < len(plot_heights) else 0.0 for i in range(len(plot_pads)))
    resolved_junc_h = tuple(float(junction_heights[i]) if i < len(junction_heights) else 0.0 for i in range(len(junction_points)))

    for pt, rh, r_opt in zip(resource_points, resolved_res_h, resolved_res_r):
        if r_opt is None or r_opt <= 0.0:
            continue
        rz = max(COAST_WATER_LEVEL_HU + COAST_RESOURCE_CLEARANCE_HU, _sample_grid_z(pt))
        rz = min(rz, COAST_WATER_LEVEL_HU + 0.35 * relief_scale) + rh
        pad_stamps.append((pt, r_opt, rz))
        pad_reach_scales.append(1.65)
        pad_union = np.maximum(pad_union, organic_pad_factor((pt,), r_opt, world_width_hu, world_height_hu, sampling, seed=seed, symmetry=sym, pad_fields=pad_fields, warp_fields=warp_fields))

    for plot_idx, ((pt, radius), ph) in enumerate(zip(plot_pads, resolved_plot_h)):
        if plot_is_isolated_auto[plot_idx] and adaptive_base_targets:
            b_idx = resolved_plot_base_indices[plot_idx]
            assert b_idx is not None
            pz = adaptive_base_targets[b_idx]
            pad_stamps.append((pt, float(radius), pz))
            pad_reach_scales.append(2.3)
        else:
            pz = max(COAST_WATER_LEVEL_HU + COAST_BASE_CLEARANCE_HU, _sample_grid_z(pt))
            pz = min(pz, COAST_WATER_LEVEL_HU + 0.30 * relief_scale) + ph
            pad_stamps.append((pt, float(radius), pz))
            pad_reach_scales.append(1.65)
        pad_union = np.maximum(pad_union, organic_pad_factor((pt,), float(radius), world_width_hu, world_height_hu, sampling, seed=seed, symmetry=sym, pad_fields=pad_fields, warp_fields=warp_fields))

    for idx, (pt, jh) in enumerate(zip(junction_points, resolved_junc_h)):
        custom_r = junction_radii_hu[idx] if idx < len(junction_radii_hu) else None
        jr = float(custom_r) if custom_r is not None else (min(float(settings.junction_basin_radius_hu), 1400.0) if settings.junction_basin_radius_hu > 0.0 else 0.0)
        if jr > 0.0 or abs(jh) > 1e-6:
            eff_jr = jr if jr > 0.0 else 384.0
            jz = max(COAST_WATER_LEVEL_HU + COAST_RESOURCE_CLEARANCE_HU, _sample_grid_z(pt))
            jz = min(jz, COAST_WATER_LEVEL_HU + 0.35 * relief_scale) + jh
            pad_stamps.append((pt, eff_jr, jz))
            pad_reach_scales.append(1.65)
            pad_union = np.maximum(pad_union, organic_pad_factor((pt,), eff_jr, world_width_hu, world_height_hu, sampling, seed=seed, symmetry=sym, pad_fields=pad_fields, warp_fields=warp_fields))

    if has_isolated_auto_bases:
        heights = harmonic_embed_pads(
            heights,
            tuple(pad_stamps),
            world_width_hu,
            world_height_hu,
            sampling,
            seed=seed,
            symmetry=sym,
            pad_fields=pad_fields,
            warp_fields=warp_fields,
            reach_scale=1.65,
            reach_scales=tuple(pad_reach_scales),
        )
    else:
        heights = flatten_pads_to_targets(
            heights, tuple(pad_stamps), world_width_hu, world_height_hu, sampling,
            sharp=False, seed=seed, symmetry=sym, pad_fields=pad_fields, warp_fields=warp_fields,
        )

    # 5. Stream-power fluvial gullies, thermal talus & coastal cliff strata on inland cliffs & headlands.
    play_protect = 1.0 - np.clip(smooth_min(1.0 - corridor_inner, 1.0 - pad_union, 0.24), 0.0, 1.0)
    cliff_zone = np.clip((heights - (COAST_WATER_LEVEL_HU + 110.0)) / 240.0, 0.0, 1.0) * (1.0 - play_protect)
    if settings.wall_erosion_hu > 0.0:
        heights = stream_power_erosion(
            heights,
            world_width_hu,
            world_height_hu,
            cliff_zone,
            strength_hu=min(float(settings.wall_erosion_hu), 240.0) * 1.15,
            passes=3,
            talus_angle_deg=40.0,
            symmetry=sym,
            min_height_hu=COAST_SEABED_MIN_HU,
        )
    if settings.wall_terrace_hu > 0.0:
        step = max(float(settings.wall_terrace_hu), 220.0)
        drift = apply_symmetry(
            smooth_value_noise(seed, 457, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 2600.0),
            sym,
        )
        shelves = terraced(heights, step, 0.45 * step * drift)
        heights = heights * (1.0 - 0.65 * cliff_zone) + shelves * (0.65 * cliff_zone)

    # 6. Dramatic offshore jagged rocky skerries rising out of deep bay water (strictly clear of routes/pads,
    #    and offset from the mirror symmetry plane so they never form a Rorschach inkblot dead-center).
    along_axis = np.abs(grid_x) if sea_edge == "south" else np.abs(grid_y)
    axis_clear = smoothstep((along_axis - 420.0) / 960.0)
    offshore_zone = (
        smoothstep((-dist_inland_hu - 480.0) / 700.0)
        * (1.0 - smoothstep((-dist_inland_hu - 0.22 * coast_span) / 900.0))
        * axis_clear
    )
    stack_noise = domain_warped_fbm(
        seed, 467, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((2800.0, 0.55), (1200.0, 0.30), (580.0, 0.15)),
        warp_wavelength_hu=1900.0,
        warp_amplitude_hu=680.0,
        symmetry=sym,
    )
    sea_stacks = smoothstep((stack_noise - 0.69) / 0.15) * offshore_zone * (1.0 - play_protect)
    heights = heights + sea_stacks * (340.0 + 0.20 * relief_scale * (0.45 + 0.55 * ridges))

    # 7. Playable floor swells/mounds, smoothing, small terrain bumps, route grade clamp, and re-level pads.
    relief_stamps = tuple((pt, r) for pt, r, _z in pad_stamps)
    pad_weight = relief_pad_weight(
        relief_stamps, world_width_hu, world_height_hu, sampling,
        seed=seed, pad_fields=pad_fields, warp_fields=warp_fields,
    )
    dry_playable = smoothstep((heights - (COAST_WATER_LEVEL_HU + 36.0)) / 52.0) * np.clip(play_protect * 1.15, 0.0, 1.0) * pad_weight
    if settings.floor_relief_hu > 0.0:
        swells = playable_floor_swells(
            seed, world_width_hu, world_height_hu, sampling,
            float(settings.floor_relief_wavelength_hu), symmetry=sym,
        )
        heights = heights + 0.35 * float(settings.floor_relief_hu) * swells * dry_playable
    if settings.floor_hills_hu > 0.0 and has_routes:
        clear = np.maximum(route_widths * 0.25, 260.0)
        lane = np.clip((route_dist - clear) / np.maximum(route_widths * 0.30, 180.0), 0.0, 1.0)
        mounds = playable_floor_mounds(seed, world_width_hu, world_height_hu, sampling, symmetry=sym)
        heights = heights + 0.75 * float(settings.floor_hills_hu) * mounds * lane * dry_playable
    if settings.smoothing_sigma_hu > 0.0:
        heights = gaussian_smooth(heights, min(float(settings.smoothing_sigma_hu), 180.0), world_width_hu, world_height_hu)
    if settings.floor_detail_hu > 0.0:
        detail = playable_floor_detail(seed, world_width_hu, world_height_hu, sampling, symmetry=sym)
        heights = heights + float(settings.floor_detail_hu) * detail * dry_playable
    if has_routes:
        grade_mask = np.clip(corridor_inner * 1.25, 0.0, 1.0)
        heights = grade_clamp_along_mask(heights, world_width_hu, world_height_hu, grade_mask, max_slope_degrees=13.5, iterations=26)
        # Re-enforce minimum dry clearance strictly along route centerlines.
        center_mask = 1.0 - smoothstep((route_dist - route_radius * 0.65) / np.maximum(route_radius * 0.55, 256.0))
        heights = np.maximum(heights, (COAST_WATER_LEVEL_HU + COAST_BEACH_CLEARANCE_HU) * center_mask)
    if has_isolated_auto_bases:
        heights = harmonic_embed_pads(
            heights,
            tuple(pad_stamps),
            world_width_hu,
            world_height_hu,
            sampling,
            seed=seed,
            symmetry=sym,
            pad_fields=pad_fields,
            warp_fields=warp_fields,
            reach_scale=1.65,
            reach_scales=tuple(pad_reach_scales),
        )
    else:
        heights = flatten_pads_to_targets(
            heights, tuple(pad_stamps), world_width_hu, world_height_hu, sampling,
            sharp=False, seed=seed, symmetry=sym, pad_fields=pad_fields, warp_fields=warp_fields,
        )

    # Guarantee the entire open-sea border stays cleanly submerged for seamless 3D-skybox ocean docking.
    sea_border_t = smoothstep((0.08 - inland_u) / 0.08) * (1.0 - play_protect)
    heights = heights * (1.0 - sea_border_t) + np.minimum(heights, COAST_WATER_LEVEL_HU - 140.0) * sea_border_t

    floor_protect = (play_protect >= 0.45) | (heights <= COAST_WATER_LEVEL_HU + 24.0)
    ditch_protect = (pad_union >= 0.45) | (heights <= COAST_WATER_LEVEL_HU + 24.0)
    if has_routes:
        ditch_protect = ditch_protect | (route_dist <= np.maximum(route_widths * 0.30, 256.0))
    floor_min = min(COAST_SEABED_MIN_HU, *(z for _pt, _r, z in pad_stamps)) if pad_stamps else COAST_SEABED_MIN_HU
    heights = _fill_cliff_foot_ditches(heights, ditch_protect)
    heights = _smooth_wall_creases(heights, floor_protect, min_height_hu=floor_min)
    heights = np.maximum(heights, floor_min)

    # Playable intent mask: keep smooth organic coastal hills and submerged ocean out of
    # clickable walkability zones (water is never a blocked cliff wall!), isolating only
    # the steep upper outer perimeter crests and dry offshore sea-stacks.
    spacing_x = world_width_hu / max(sampling.grid_width - 1, 1)
    spacing_y = world_height_hu / max(sampling.grid_height - 1, 1)
    gy, gx = np.gradient(heights, spacing_y, spacing_x)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    intent = (
        (play_protect >= 0.30)
        | (heights <= COAST_WATER_LEVEL_HU + 6.0)
        | (
            (sea_stacks < 0.25)
            & ((rim_mask < 0.78) | ((rim_mask < 0.88) & (slope_deg < 24.0)))
        )
    )
    return heights, intent, COAST_WATER_LEVEL_HU, (sea_edge,)
