"""High-end procedural Highlands (Multi-Elevation Alpine) landscape generator.

Replaces simplistic flat-plane noise with a true multi-tier alpine battlefield:

- Lower glacial valley floors at BE/NF bases with broad glacial swells.
- Elevated central & flank tactical plateaus (junctions & mid-map resource
  ridges sitting 260..580 HU above the valley floor for real hull-down high ground).
- Grade-clamped, smoothly banked mountain pass ramps (<= 13.5 deg) connecting
  lower valleys to elevated plateaus along every route.
- Sharp serrated alpine mountain peaks (ridged multifractal + D8 glacial erosion)
  framing the perimeter with an open alpine vista pass into the 3D skybox.
"""

from __future__ import annotations

import numpy as np

from ..layout import EndpointKind, Point2D, Route, SymmetryMode
from ..terrain_settings import TerrainSettings
from .canyon import VISTA_SADDLE_HEIGHT_FRACTION, canyon_vista_openings, perimeter_wall_mask, perimeter_wall_relief, vista_opening_mask
from .geology import harmonic_embed_pads, resolve_adaptive_base_heights
from .heightfield import GridSampling
from .noise import smooth_value_noise
from .primitives import (
    _fill_cliff_foot_ditches,
    _smooth_wall_creases,
    apply_symmetry,
    base_pad_factor,
    domain_warped_fbm,
    drainage,
    edge_ridge,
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

HIGHLANDS_VALLEY_Z_HU = 128.0


def generate_highlands(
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
) -> tuple[np.ndarray, np.ndarray, float | None, tuple[str, ...]]:
    """Generate ``(heights, intent_mask, None, ())`` for the multi-elevation Highlands landscape."""

    grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
    half_x = world_width_hu / 2.0
    half_y = world_height_hu / 2.0
    relief_scale = max(float(settings.terrain_height_hu), 512.0)

    # 1. Macro multi-elevation field: broad glacial bowl rising toward the center & flank overlooks.
    broad_fbm = domain_warped_fbm(
        seed, 601, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((7200.0, 0.60), (3400.0, 0.28), (1600.0, 0.12)),
        warp_wavelength_hu=5400.0,
        warp_amplitude_hu=1100.0,
        symmetry="point",
    )
    alpine_peaks = ridged_multifractal(
        seed, 617, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((4600.0, 0.50), (2100.0, 0.32), (950.0, 0.18)),
        sharpness=1.75,
        symmetry="point",
    )

    pad_fields = organic_pad_fields(seed, world_width_hu, world_height_hu, sampling, symmetry="point")
    warp_fields = organic_coordinate_warp(seed, world_width_hu, world_height_hu, sampling, symmetry="point")
    warp_dx, warp_dy = warp_fields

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
    valley_base_points = (
        tuple(pt for pt, iso in zip(base_points, base_is_isolated_auto) if not iso)
        if has_isolated_auto_bases
        else base_points
    )

    # Distance from nearest base (domain-warped so valley basins aren't circular bowls):
    # central/mid-map zones rise naturally into elevated tactical highlands!
    if valley_base_points:
        dist_from_bases = np.full_like(grid_x, np.inf, dtype=np.float64)
        for pt in valley_base_points:
            dx = grid_x - float(pt.x)
            dy = grid_y - float(pt.y)
            raw_r = np.hypot(dx, dy)
            ramp = smoothstep(raw_r / 2000.0)
            warped_r = np.hypot(dx + 0.55 * warp_dx * ramp, dy + 0.55 * warp_dy * ramp)
            dist_from_bases = np.minimum(dist_from_bases, np.minimum(warped_r, raw_r))
        mid_rise = smoothstep((dist_from_bases - 2800.0) / max(min(world_width_hu, world_height_hu) * 0.34, 3200.0))
    else:
        radial = np.hypot(grid_x / max(half_x, 1.0), grid_y / max(half_y, 1.0))
        mid_rise = 1.0 - smoothstep((radial - 0.35) / 0.55)

    # Playable elevation tiers: valley floor (~128 HU) climbing gently onto 320..520 HU tactical plateaus.
    plateau_tier_hu = min(460.0, 0.28 * relief_scale)
    play_base_z = HIGHLANDS_VALLEY_Z_HU + plateau_tier_hu * mid_rise * (0.55 + 0.45 * broad_fbm)

    # 2. Route & pad carving through the alpine ridges (domain-warped smooth-min passes, multi-tier heights!).
    route_dist, organic_route_dist, route_widths = organic_route_distance(
        routes, world_width_hu, world_height_hu, sampling, endpoint_points,
        warp_fields=warp_fields, warp_scale=0.68, fillet_k_hu=960.0,
    )
    has_routes = bool(routes) and np.isfinite(route_dist).any()
    if has_routes:
        # Wider, winding alpine mountain passes (never ruler-straight trenches!).
        route_radius = np.maximum(route_widths * 0.65, 320.0)
        pass_swell = (0.50 * pad_fields[0] + 0.22 * pad_fields[1]) * np.maximum(route_radius * 0.85, 280.0)
        pass_rim = np.maximum(route_radius * 1.45 * (0.72 + 0.56 * pad_fields[1]), 512.0)
        corridor = 1.0 - smoothstep((organic_route_dist - (route_radius + pass_swell)) / pass_rim)
        corridor_core = 1.0 - smoothstep((route_dist - route_radius * 0.80) / np.maximum(route_radius * 0.70, 280.0))
    else:
        corridor = np.zeros_like(grid_x, dtype=np.float64)
        corridor_core = np.zeros_like(grid_x, dtype=np.float64)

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

    pad_union = np.zeros_like(grid_x, dtype=np.float64)
    protected_stamps: list[tuple[Point2D, float]] = []
    if base_points:
        vb_by_r: dict[float, list[Point2D]] = {}
        for idx, (pt, r_opt) in enumerate(zip(base_points, resolved_base_r)):
            if r_opt is None or r_opt <= 0.0:
                continue
            if not base_is_isolated_auto[idx]:
                vb_by_r.setdefault(r_opt, []).append(pt)
            protected_stamps.append((pt, max(r_opt, 1280.0)))
        for r_val, pts in vb_by_r.items():
            pad_union = np.maximum(pad_union, organic_pad_factor(tuple(pts), r_val, world_width_hu, world_height_hu, sampling, seed=seed, symmetry="point", pad_fields=pad_fields, warp_fields=warp_fields))
    if resource_points:
        res_by_r: dict[float, list[Point2D]] = {}
        for pt, r_opt in zip(resource_points, resolved_res_r):
            if r_opt is None or r_opt <= 0.0:
                continue
            res_by_r.setdefault(r_opt, []).append(pt)
            protected_stamps.append((pt, r_opt))
        for r_val, pts in res_by_r.items():
            pad_union = np.maximum(pad_union, organic_pad_factor(tuple(pts), r_val, world_width_hu, world_height_hu, sampling, seed=seed, symmetry="point", pad_fields=pad_fields, warp_fields=warp_fields))
    for plot_idx, (pt, radius) in enumerate(plot_pads):
        if not plot_is_isolated_auto[plot_idx]:
            pad_union = np.maximum(pad_union, organic_pad_factor((pt,), float(radius), world_width_hu, world_height_hu, sampling, seed=seed, symmetry="point", pad_fields=pad_fields, warp_fields=warp_fields))
        protected_stamps.append((pt, float(radius)))
    resolved_res_h = tuple(float(resource_heights[i]) if i < len(resource_heights) else 0.0 for i in range(len(resource_points)))
    resolved_plot_h = tuple(float(plot_heights[i]) if i < len(plot_heights) else 0.0 for i in range(len(plot_pads)))
    resolved_junc_r = tuple(
        float(junction_radii_hu[i])
        if (i < len(junction_radii_hu) and junction_radii_hu[i] is not None)
        else (min(float(settings.junction_basin_radius_hu), 1600.0) if settings.junction_basin_radius_hu > 0.0 else 0.0)
        for i in range(len(junction_points))
    )
    resolved_junc_h = tuple(float(junction_heights[i]) if i < len(junction_heights) else 0.0 for i in range(len(junction_points)))
    for pt, jr in zip(junction_points, resolved_junc_r):
        if jr > 0.0:
            pad_union = np.maximum(pad_union, organic_pad_factor((pt,), jr, world_width_hu, world_height_hu, sampling, seed=seed, symmetry="point", pad_fields=pad_fields, warp_fields=warp_fields))

    play_open = 1.0 - np.clip(smooth_min(1.0 - corridor, 1.0 - pad_union, 0.28), 0.0, 1.0)

    # 3. Serrated alpine mountain spines (ridged multifractal + Worley arêtes) & perimeter cirque with vista pass.
    worley_f1, worley_edge = worley_cellular_field(
        seed, 641, world_width_hu, world_height_hu, sampling,
        cell_size_hu=3800.0, symmetry="point", warp_fields=warp_fields, warp_gain=0.65,
    )
    alpine_massif = np.clip(0.62 * alpine_peaks + 0.24 * (1.0 - worley_f1) + 0.14 * worley_edge, 0.0, 1.0)

    openings = canyon_vista_openings(world_width_hu, world_height_hu, seed, base_points=base_points)
    wall = perimeter_wall_mask(
        seed, world_width_hu, world_height_hu, sampling,
        openings=openings, protected_stamps=tuple(protected_stamps),
        pad_fields=pad_fields, warp_fields=warp_fields,
    )
    vista_cut = vista_opening_mask(grid_x, grid_y, world_width_hu, world_height_hu, openings) if openings else np.zeros_like(grid_x)

    ridge_weight = np.clip((1.0 - play_open) * (1.0 - 0.72 * vista_cut), 0.0, 1.0)
    inter_route_peaks = (0.30 + 0.70 * alpine_massif) * (relief_scale * 0.88) * np.power(ridge_weight, 1.15)
    perimeter_peaks = (0.42 + 0.58 * alpine_massif) * (relief_scale * 0.96) * wall
    heights = play_base_z + np.maximum(inter_route_peaks, perimeter_peaks)

    if settings.edge_ridge_hu > 0.0:
        ridge = edge_ridge(seed, world_width_hu, world_height_hu, sampling, openings=openings)
        outer_w = np.maximum((1.0 - play_open) * (1.0 - pad_union), wall)
        heights = heights + float(settings.edge_ridge_hu) * 0.85 * ridge * outer_w

    if float(wall.max()) > 0.0:
        heights = np.maximum(
            heights + perimeter_wall_relief(seed, world_width_hu, world_height_hu, sampling, wall, amplitude_hu=240.0 * min(1.2, relief_scale / 1536.0)),
            0.0,
        )

    # 4. Stream-power glacial valley erosion + thermal scree on alpine peaks (never cutting play_open floors).
    peak_mask = np.clip((1.0 - play_open), 0.0, 1.0)
    if settings.wall_erosion_hu > 0.0:
        heights = stream_power_erosion(
            heights,
            world_width_hu,
            world_height_hu,
            peak_mask,
            strength_hu=float(settings.wall_erosion_hu) * 1.25,
            passes=3,
            talus_angle_deg=39.0,
            symmetry="point",
            min_height_hu=0.0,
        )

    # 5. Compute multi-level pad targets (bases in valley, central junctions/resources on elevated benches!).
    def _sample_play_z(pt: Point2D) -> float:
        gx = int(round(np.clip((pt.x + half_x) / max(world_width_hu, 1.0) * (sampling.grid_width - 1), 0, sampling.grid_width - 1)))
        gy = int(round(np.clip((pt.y + half_y) / max(world_height_hu, 1.0) * (sampling.grid_height - 1), 0, sampling.grid_height - 1)))
        return float(play_base_z[gy, gx])

    resolved_base_h = tuple(float(base_heights[i]) if i < len(base_heights) else 0.0 for i in range(len(base_points)))
    relief_stamps_list: list[tuple[Point2D, float]] = []
    for pt, r_opt in zip(base_points, resolved_base_r):
        if r_opt is not None and r_opt > 0.0:
            relief_stamps_list.append((pt, r_opt))
    for pt, r_opt in zip(resource_points, resolved_res_r):
        if r_opt is not None and r_opt > 0.0:
            relief_stamps_list.append((pt, r_opt))
    relief_stamps_list.extend((pt, float(radius)) for pt, radius in plot_pads)
    for idx, (pt, jh) in enumerate(zip(junction_points, resolved_junc_h)):
        custom_r = junction_radii_hu[idx] if idx < len(junction_radii_hu) else None
        jr = float(custom_r) if custom_r is not None else (min(float(settings.junction_basin_radius_hu), 1500.0) if settings.junction_basin_radius_hu > 0.0 else 0.0)
        if jr > 0.0 or abs(jh) > 1e-6:
            relief_stamps_list.append((pt, jr if jr > 0.0 else 384.0))

    relief_stamps = tuple(relief_stamps_list)
    pad_weight = relief_pad_weight(
        relief_stamps, world_width_hu, world_height_hu, sampling,
        seed=seed, pad_fields=pad_fields, warp_fields=warp_fields,
    )
    if settings.floor_relief_hu > 0.0:
        swells = playable_floor_swells(
            seed, world_width_hu, world_height_hu, sampling,
            float(settings.floor_relief_wavelength_hu), symmetry="point",
        )
        heights = heights + 0.45 * float(settings.floor_relief_hu) * swells * play_open * pad_weight
    if settings.floor_hills_hu > 0.0 and has_routes:
        clear = np.maximum(route_widths * 0.25, 260.0)
        lane = np.clip((route_dist - clear) / np.maximum(route_widths * 0.30, 180.0), 0.0, 1.0)
        mounds = playable_floor_mounds(seed, world_width_hu, world_height_hu, sampling, symmetry="point")
        heights = heights + 0.75 * float(settings.floor_hills_hu) * mounds * lane * play_open * pad_weight

    if settings.smoothing_sigma_hu > 0.0:
        heights = gaussian_smooth(heights, min(float(settings.smoothing_sigma_hu), 180.0), world_width_hu, world_height_hu)

    if settings.floor_detail_hu > 0.0:
        detail = playable_floor_detail(seed, world_width_hu, world_height_hu, sampling, symmetry="point")
        heights = heights + float(settings.floor_detail_hu) * detail * play_open * pad_weight

    # Smooth, grade-clamped alpine ramps along all routes connecting valley & elevated plateaus!
    if has_routes:
        heights = grade_clamp_along_mask(heights, world_width_hu, world_height_hu, np.clip(corridor * 1.15, 0.0, 1.0), max_slope_degrees=13.0, iterations=34)

    adaptive_base_targets = (
        resolve_adaptive_base_heights(
            heights,
            world_width_hu,
            world_height_hu,
            base_points,
            resolved_base_h,
            resolved_base_auto,
            resolved_base_connected,
            default_floor_z_hu=HIGHLANDS_VALLEY_Z_HU,
            symmetry_mode=symmetry_mode,
        )
        if has_isolated_auto_bases
        else tuple(HIGHLANDS_VALLEY_Z_HU + bh for bh in resolved_base_h)
    )
    pad_stamps: list[tuple[Point2D, float, float]] = []
    pad_reach_scales: list[float] = []
    iso_pad_specs: list[tuple[Point2D, float]] = []
    for idx, (pt, tz, r_opt) in enumerate(zip(base_points, adaptive_base_targets, resolved_base_r)):
        if r_opt is None or r_opt <= 0.0:
            continue
        pad_stamps.append((pt, r_opt, tz))
        if base_is_isolated_auto[idx]:
            pad_reach_scales.append(2.4)
            iso_pad_specs.append((pt, r_opt))
        else:
            pad_reach_scales.append(1.65)
    for pt, rh, r_opt in zip(resource_points, resolved_res_h, resolved_res_r):
        if r_opt is None or r_opt <= 0.0:
            continue
        pad_stamps.append((pt, r_opt, _sample_play_z(pt) + rh))
        pad_reach_scales.append(1.65)
    for plot_idx, ((pt, radius), ph) in enumerate(zip(plot_pads, resolved_plot_h)):
        if plot_is_isolated_auto[plot_idx]:
            b_idx = resolved_plot_base_indices[plot_idx]
            assert b_idx is not None
            pad_stamps.append((pt, float(radius), adaptive_base_targets[b_idx]))
            pad_reach_scales.append(2.4)
            iso_pad_specs.append((pt, float(radius)))
        else:
            pad_stamps.append((pt, float(radius), _sample_play_z(pt) + ph))
            pad_reach_scales.append(1.65)
    for idx, (pt, jh) in enumerate(zip(junction_points, resolved_junc_h)):
        custom_r = junction_radii_hu[idx] if idx < len(junction_radii_hu) else None
        jr = float(custom_r) if custom_r is not None else (min(float(settings.junction_basin_radius_hu), 1500.0) if settings.junction_basin_radius_hu > 0.0 else 0.0)
        if jr > 0.0 or abs(jh) > 1e-6:
            pad_stamps.append((pt, jr if jr > 0.0 else 384.0, _sample_play_z(pt) + jh))
            pad_reach_scales.append(1.65)

    if has_isolated_auto_bases:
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
            reach_scale=1.65,
            reach_scales=tuple(pad_reach_scales),
        )
    else:
        heights = flatten_pads_to_targets(
            heights, tuple(pad_stamps), world_width_hu, world_height_hu, sampling,
            sharp=False, seed=seed, symmetry="point", pad_fields=pad_fields, warp_fields=warp_fields,
        )

    # Open alpine vista saddle if present.
    if openings:
        saddle_z = HIGHLANDS_VALLEY_Z_HU + VISTA_SADDLE_HEIGHT_FRACTION * relief_scale
        heights = heights * (1.0 - 0.65 * vista_cut) + np.minimum(heights, saddle_z) * (0.65 * vista_cut)

    floor_protect = (corridor_core >= 0.45) | (pad_union >= 0.45)
    ditch_protect = pad_union >= 0.45
    if iso_pad_specs:
        for pt, rad in iso_pad_specs:
            iso_mask = np.hypot(grid_x - float(pt.x), grid_y - float(pt.y)) <= float(rad)
            floor_protect |= iso_mask
            ditch_protect |= iso_mask
    if has_routes:
        ditch_protect = ditch_protect | (route_dist <= np.maximum(route_widths * 0.30, 256.0))
    floor_min = min(0.0, *(z for _pt, _r, z in pad_stamps)) if pad_stamps else 0.0
    heights = _fill_cliff_foot_ditches(heights, ditch_protect)
    heights = _smooth_wall_creases(heights, floor_protect, min_height_hu=floor_min)
    heights = np.maximum(heights, floor_min)

    spacing_x = world_width_hu / max(sampling.grid_width - 1, 1)
    spacing_y = world_height_hu / max(sampling.grid_height - 1, 1)
    gy, gx = np.gradient(heights, spacing_y, spacing_x)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    intent = (
        (play_open >= 0.40)
        | (
            (slope_deg <= 32.0)
            & (wall < 0.62)
            & (vista_cut <= 0.10)
            & (heights <= HIGHLANDS_VALLEY_Z_HU + plateau_tier_hu * 1.45)
        )
    )
    return heights, intent, None, ()
