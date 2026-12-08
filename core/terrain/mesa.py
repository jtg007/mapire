"""High-end procedural Mesa (Arid Desert Mesas, Caprock Buttes & Sand Dunes) generator.

Creates an unmistakable arid armor-warfare landscape distinct from enclosed Canyons:

- Broad open desert basin sculpted with anisotropic wind-carved sand dunes
  (gentle 6-11 deg crests giving natural tank defilade cover across flanks).
- Iconic Monument-Valley-style flat-topped sandstone mesas & isolated buttes:
  sweeping ~24 deg talus/scree apron -> abrupt stratified vertical caprock cliff
  -> crisp flat plateau top (isolated cleanly by walkability).
- Shallow meandering dry wadi/arroyo channels carved off-route in the basin floor.
- Dramatic desert mesa perimeter with an open desert horizon pass into the 3D skybox.
"""

from __future__ import annotations

import numpy as np

from ..layout import EndpointKind, Point2D, Route, SymmetryMode
from ..terrain_settings import TerrainSettings
from .canyon import VISTA_SADDLE_HEIGHT_FRACTION, canyon_vista_openings, perimeter_wall_mask, vista_opening_mask
from .geology import harmonic_embed_pads, resolve_adaptive_base_heights
from .heightfield import GridSampling
from .noise import smooth_value_noise
from .primitives import (
    _fill_cliff_foot_ditches,
    _smooth_wall_creases,
    anisotropic_dunes,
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
    playable_floor_swells,
    relief_pad_weight,
    smooth_min,
    smoothstep,
    stream_power_erosion,
    terraced,
    world_grid,
    worley_cellular_field,
)

MESA_BASIN_Z_HU = 96.0


def _mesa_profile(u: np.ndarray) -> np.ndarray:
    """Monument-Valley cross-section: sweeping 24 deg talus skirt -> sheer caprock cliff -> flat mesa top."""

    x = np.clip(u, 0.0, 1.0)
    # 0.00..0.48: concave talus apron rising gently to 0.32 height
    talus = 0.32 * np.power(np.clip(x / 0.48, 0.0, 1.0), 1.45)
    # 0.48..0.76: sheer sandstone caprock cliff rising steeply from 0.32 to 0.96
    cliff = 0.32 + 0.64 * smoothstep((x - 0.48) / 0.28)
    # 0.76..1.00: nearly flat weathered caprock plateau (0.96 -> 1.00)
    cap = 0.96 + 0.04 * smoothstep((x - 0.76) / 0.24)
    return np.where(x < 0.48, talus, np.where(x < 0.76, cliff, cap))


def generate_mesa(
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
    """Generate ``(heights, intent_mask, None, ())`` for the arid Mesa & dunes landscape."""

    grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
    relief_scale = max(float(settings.terrain_height_hu), 512.0)

    # 1. Open desert basin + wind-sculpted anisotropic sand dunes + shallow dry wadi channels.
    dunes = anisotropic_dunes(
        seed, 701, world_width_hu, world_height_hu, sampling,
        wavelength_hu=2100.0,
        angle_degrees=26.0,
        warp_hu=820.0,
        symmetry="point",
    )
    dune_amp_hu = min(420.0, max(float(settings.floor_hills_hu), 0.0))

    butte_fbm = domain_warped_fbm(
        seed, 719, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((4800.0, 0.58), (2200.0, 0.28), (1050.0, 0.14)),
        warp_wavelength_hu=3800.0,
        warp_amplitude_hu=760.0,
        symmetry="point",
    )
    wadi_fbm = domain_warped_fbm(
        seed, 733, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((5200.0, 0.65), (2000.0, 0.35)),
        warp_wavelength_hu=3600.0,
        warp_amplitude_hu=900.0,
        symmetry="point",
    )
    # Narrow meandering dry wadi troughs where wadi_fbm crosses 0.5.
    wadi_depth = (1.0 - smoothstep(np.abs(wadi_fbm - 0.5) / 0.055)) * 56.0

    # 2. Layout-authoritative desert lanes & wide tactical basin (domain-warped smooth-min desert corridors!).
    pad_fields = organic_pad_fields(seed, world_width_hu, world_height_hu, sampling, symmetry="point")
    warp_fields = organic_coordinate_warp(seed, world_width_hu, world_height_hu, sampling, symmetry="point")
    route_dist, organic_route_dist, route_widths = organic_route_distance(
        routes, world_width_hu, world_height_hu, sampling, endpoint_points,
        warp_fields=warp_fields, warp_scale=0.68, fillet_k_hu=960.0,
    )
    has_routes = bool(routes) and np.isfinite(route_dist).any()
    if has_routes:
        route_radius = np.maximum(route_widths * 0.72, 384.0)
        lane_swell = (0.50 * pad_fields[0] + 0.22 * pad_fields[1]) * np.maximum(route_radius * 0.85, 300.0)
        lane_rim = np.maximum(route_radius * 1.35 * (0.72 + 0.56 * pad_fields[1]), 640.0)
        route_clear = 1.0 - smoothstep((organic_route_dist - (route_radius * 1.15 + lane_swell)) / lane_rim)
        route_lane = 1.0 - smoothstep((route_dist - route_radius * 0.55) / np.maximum(route_radius * 0.50, 260.0))
    else:
        route_clear = np.zeros_like(grid_x, dtype=np.float64)
        route_lane = np.zeros_like(grid_x, dtype=np.float64)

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
        else (min(float(settings.junction_basin_radius_hu), 1700.0) if settings.junction_basin_radius_hu > 0.0 else 0.0)
        for i in range(len(junction_points))
    )
    resolved_junc_h = tuple(float(junction_heights[i]) if i < len(junction_heights) else 0.0 for i in range(len(junction_points)))
    for pt, jr in zip(junction_points, resolved_junc_r):
        if jr > 0.0:
            pad_union = np.maximum(pad_union, organic_pad_factor((pt,), jr, world_width_hu, world_height_hu, sampling, seed=seed, symmetry="point", pad_fields=pad_fields, warp_fields=warp_fields))

    play_clear = 1.0 - np.clip(smooth_min(1.0 - route_clear, 1.0 - pad_union, 0.28), 0.0, 1.0)
    pad_weight = relief_pad_weight(
        tuple(protected_stamps), world_width_hu, world_height_hu, sampling,
        seed=seed, pad_fields=pad_fields, warp_fields=warp_fields,
    )

    # Basin floor: dunes on open sand away from route centerlines & pads, subtle dry wadis off-route.
    swells_term = (
        0.40
        * float(settings.floor_relief_hu)
        * playable_floor_swells(
            seed, world_width_hu, world_height_hu, sampling,
            float(settings.floor_relief_wavelength_hu), symmetry="point",
        )
        * play_clear
        * pad_weight
        if settings.floor_relief_hu > 0.0
        else 0.0
    )
    basin_z = (
        MESA_BASIN_Z_HU
        + dune_amp_hu * dunes * (1.0 - route_lane) * pad_weight
        + swells_term
        - wadi_depth * (1.0 - route_lane) * pad_weight
    )

    # 3. Sculpt Monument-Valley fractured sandstone mesas & isolated buttes using domain-warped Worley cells!
    _, worley_edge = worley_cellular_field(
        seed, 757, world_width_hu, world_height_hu, sampling,
        cell_size_hu=3800.0, symmetry="point", warp_fields=warp_fields, warp_gain=0.65,
    )
    openings = canyon_vista_openings(world_width_hu, world_height_hu, seed, base_points=base_points)
    wall = perimeter_wall_mask(
        seed, world_width_hu, world_height_hu, sampling,
        openings=openings, protected_stamps=tuple(protected_stamps),
        pad_fields=pad_fields, warp_fields=warp_fields,
    )
    vista_cut = vista_opening_mask(grid_x, grid_y, world_width_hu, world_height_hu, openings) if openings else np.zeros_like(grid_x)

    # Combine Worley cellular fracture canyons (F2 - F1) with domain-warped fBm -> blocky flat-topped sandstone mesas!
    mesa_structure = 0.56 * butte_fbm + 0.44 * worley_edge
    butte_raw = np.clip((mesa_structure - 0.46) / 0.34, 0.0, 1.0) * (1.0 - play_clear) * (1.0 - vista_cut)
    mesa_height = _mesa_profile(butte_raw) * (relief_scale * 0.94)
    rim_mesa = _mesa_profile(wall) * (relief_scale * 0.96)
    heights = basin_z + np.maximum(mesa_height, rim_mesa)

    if settings.edge_ridge_hu > 0.0:
        ridge = edge_ridge(seed, world_width_hu, world_height_hu, sampling, openings=openings)
        outer_w = np.maximum((1.0 - play_clear) * (1.0 - pad_union), wall)
        heights = heights + float(settings.edge_ridge_hu) * 0.55 * ridge * outer_w

    # 4. Pronounced horizontal sedimentary sandstone strata + stream-power / thermal talus on mesa cliffs!
    mesa_cliff = smoothstep((heights - (MESA_BASIN_Z_HU + 210.0)) / 180.0) * (1.0 - play_clear)
    step = max(float(settings.wall_terrace_hu), 220.0) if settings.wall_terrace_hu > 0.0 else 260.0
    drift = apply_symmetry(
        smooth_value_noise(seed, 743, world_width_hu, world_height_hu, sampling.grid_width, sampling.grid_height, 3200.0),
        "point",
    )
    shelves = terraced(heights, step, 0.28 * step * drift)
    heights = heights * (1.0 - 0.72 * mesa_cliff) + shelves * (0.72 * mesa_cliff)

    if settings.wall_erosion_hu > 0.0:
        heights = stream_power_erosion(
            heights,
            world_width_hu,
            world_height_hu,
            mesa_cliff,
            strength_hu=min(float(settings.wall_erosion_hu), 190.0) * 1.1,
            passes=2,
            talus_angle_deg=44.0,
            symmetry="point",
            min_height_hu=0.0,
        )

    # 5. Smooth slightly, add crisp small terrain bumps, grade-clamp routes, and level all pads cleanly.
    if settings.smoothing_sigma_hu > 0.0:
        heights = gaussian_smooth(heights, min(float(settings.smoothing_sigma_hu), 130.0), world_width_hu, world_height_hu)
    if settings.floor_detail_hu > 0.0:
        detail = playable_floor_detail(seed, world_width_hu, world_height_hu, sampling, symmetry="point")
        detail_mask = np.clip(play_clear + 0.35 * (1.0 - mesa_cliff), 0.0, 1.0) * pad_weight
        heights = heights + float(settings.floor_detail_hu) * detail * detail_mask
    if has_routes:
        heights = grade_clamp_along_mask(heights, world_width_hu, world_height_hu, np.clip(route_clear * 1.1, 0.0, 1.0), max_slope_degrees=12.0, iterations=22)

    resolved_base_h = tuple(float(base_heights[i]) if i < len(base_heights) else 0.0 for i in range(len(base_points)))
    adaptive_base_targets = (
        resolve_adaptive_base_heights(
            heights,
            world_width_hu,
            world_height_hu,
            base_points,
            resolved_base_h,
            resolved_base_auto,
            resolved_base_connected,
            default_floor_z_hu=MESA_BASIN_Z_HU,
            symmetry_mode=symmetry_mode,
        )
        if has_isolated_auto_bases
        else tuple(MESA_BASIN_Z_HU + bh for bh in resolved_base_h)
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
        pad_stamps.append((pt, r_opt, MESA_BASIN_Z_HU + rh))
        pad_reach_scales.append(1.65)
    for plot_idx, ((pt, radius), ph) in enumerate(zip(plot_pads, resolved_plot_h)):
        if plot_is_isolated_auto[plot_idx]:
            b_idx = resolved_plot_base_indices[plot_idx]
            assert b_idx is not None
            pad_stamps.append((pt, float(radius), adaptive_base_targets[b_idx]))
            pad_reach_scales.append(2.4)
            iso_pad_specs.append((pt, float(radius)))
        else:
            pad_stamps.append((pt, float(radius), MESA_BASIN_Z_HU + ph))
            pad_reach_scales.append(1.65)
    for idx, (pt, jh) in enumerate(zip(junction_points, resolved_junc_h)):
        custom_r = junction_radii_hu[idx] if idx < len(junction_radii_hu) else None
        jr = float(custom_r) if custom_r is not None else (min(float(settings.junction_basin_radius_hu), 1600.0) if settings.junction_basin_radius_hu > 0.0 else 0.0)
        if jr > 0.0 or abs(jh) > 1e-6:
            pad_stamps.append((pt, jr if jr > 0.0 else 384.0, MESA_BASIN_Z_HU + jh))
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

    if openings:
        saddle_z = MESA_BASIN_Z_HU + VISTA_SADDLE_HEIGHT_FRACTION * relief_scale * 0.65
        heights = heights * (1.0 - 0.65 * vista_cut) + np.minimum(heights, saddle_z) * (0.65 * vista_cut)

    floor_protect = (route_lane >= 0.45) | (pad_union >= 0.45)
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
        (play_clear >= 0.35)
        | (
            (heights <= MESA_BASIN_Z_HU + dune_amp_hu + 120.0)
            & (slope_deg <= 30.0)
            & (wall < 0.58)
            & (vista_cut <= 0.10)
        )
    )
    return heights, intent, None, ()
