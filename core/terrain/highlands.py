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

from ..layout import EndpointKind, Point2D, Route
from ..terrain_settings import TerrainSettings
from .canyon import VISTA_SADDLE_HEIGHT_FRACTION, canyon_vista_openings, perimeter_wall_mask, perimeter_wall_relief, vista_opening_mask
from .heightfield import GridSampling
from .noise import smooth_value_noise
from .primitives import (
    _smooth_wall_creases,
    apply_symmetry,
    base_pad_factor,
    domain_warped_fbm,
    drainage,
    edge_ridge,
    flatten_pads_to_targets,
    gaussian_smooth,
    grade_clamp_along_mask,
    organic_pad_factor,
    organic_pad_fields,
    ridged_multifractal,
    route_distance_and_widths,
    smoothstep,
    terraced,
    world_grid,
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
    resource_points: tuple[Point2D, ...] = (),
    resource_pad_radius_hu: float | None = None,
    plot_pads: tuple[tuple[Point2D, float], ...] = (),
    junction_points: tuple[Point2D, ...] = (),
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

    # Distance from nearest base: central/mid-map zones rise naturally into elevated tactical highlands!
    if base_points:
        dist_from_bases = np.full_like(grid_x, np.inf, dtype=np.float64)
        for pt in base_points:
            dist_from_bases = np.minimum(dist_from_bases, np.hypot(grid_x - float(pt.x), grid_y - float(pt.y)))
        mid_rise = smoothstep((dist_from_bases - 2800.0) / max(min(world_width_hu, world_height_hu) * 0.34, 3200.0))
    else:
        radial = np.hypot(grid_x / max(half_x, 1.0), grid_y / max(half_y, 1.0))
        mid_rise = 1.0 - smoothstep((radial - 0.35) / 0.55)

    # Playable elevation tiers: valley floor (~128 HU) climbing gently onto 320..520 HU tactical plateaus.
    plateau_tier_hu = min(460.0, 0.28 * relief_scale)
    play_base_z = HIGHLANDS_VALLEY_Z_HU + plateau_tier_hu * mid_rise * (0.55 + 0.45 * broad_fbm)

    # 2. Route & pad carving through the alpine ridges (preserves elevated multi-tier heights!).
    route_dist, route_widths = route_distance_and_widths(
        routes, world_width_hu, world_height_hu, sampling, endpoint_points
    )
    has_routes = bool(routes) and np.isfinite(route_dist).any()
    if has_routes:
        # Wider, more open alpine mountain passes than enclosed Canyon corridors!
        route_radius = np.maximum(route_widths * 0.65, 320.0)
        corridor = 1.0 - smoothstep((route_dist - route_radius) / np.maximum(route_radius * 1.45, 512.0))
        corridor_core = 1.0 - smoothstep((route_dist - route_radius * 0.80) / np.maximum(route_radius * 0.70, 280.0))
    else:
        corridor = np.zeros_like(grid_x, dtype=np.float64)
        corridor_core = np.zeros_like(grid_x, dtype=np.float64)

    pad_fields = organic_pad_fields(seed, world_width_hu, world_height_hu, sampling, symmetry="point")
    pad_union = np.zeros_like(grid_x, dtype=np.float64)
    protected_stamps: list[tuple[Point2D, float]] = []
    if base_pad_radius_hu is not None and base_points:
        r = float(base_pad_radius_hu)
        pad_union = np.maximum(pad_union, organic_pad_factor(base_points, r, world_width_hu, world_height_hu, sampling, seed=seed, symmetry="point", pad_fields=pad_fields))
        protected_stamps.extend((pt, max(r, 1280.0)) for pt in base_points)
    if resource_pad_radius_hu is not None and resource_points:
        r = float(resource_pad_radius_hu)
        pad_union = np.maximum(pad_union, organic_pad_factor(resource_points, r, world_width_hu, world_height_hu, sampling, seed=seed, symmetry="point", pad_fields=pad_fields))
        protected_stamps.extend((pt, r) for pt in resource_points)
    for pt, radius in plot_pads:
        pad_union = np.maximum(pad_union, organic_pad_factor((pt,), float(radius), world_width_hu, world_height_hu, sampling, seed=seed, symmetry="point", pad_fields=pad_fields))
        protected_stamps.append((pt, float(radius)))
    if settings.junction_basin_radius_hu > 0.0 and junction_points:
        jr = min(float(settings.junction_basin_radius_hu), 1600.0)
        pad_union = np.maximum(pad_union, organic_pad_factor(junction_points, jr, world_width_hu, world_height_hu, sampling, seed=seed, symmetry="point", pad_fields=pad_fields))

    play_open = np.maximum(corridor, pad_union)

    # 3. Serrated alpine mountain spines between routes & dramatic perimeter cirque with vista pass.
    openings = canyon_vista_openings(world_width_hu, world_height_hu, seed, base_points=base_points)
    wall = perimeter_wall_mask(
        seed, world_width_hu, world_height_hu, sampling,
        openings=openings, protected_stamps=tuple(protected_stamps),
    )
    vista_cut = vista_opening_mask(grid_x, grid_y, world_width_hu, world_height_hu, openings) if openings else np.zeros_like(grid_x)

    ridge_weight = np.clip((1.0 - play_open) * (1.0 - 0.72 * vista_cut), 0.0, 1.0)
    inter_route_peaks = (0.32 + 0.68 * alpine_peaks) * (relief_scale * 0.85) * np.power(ridge_weight, 1.15)
    perimeter_peaks = (0.45 + 0.55 * alpine_peaks) * (relief_scale * 0.95) * wall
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

    # 4. Glacial erosion gullies on alpine peaks (never terraced sandstone steps, never cutting play_open floors).
    peak_mask = np.clip((1.0 - play_open), 0.0, 1.0)
    if settings.wall_erosion_hu > 0.0:
        flow = apply_symmetry(drainage(heights), "point")
        heights = np.maximum(heights - float(settings.wall_erosion_hu) * 1.1 * np.clip(flow * 2.0, 0.0, 1.0) * peak_mask, 0.0)

    # 5. Compute multi-level pad targets (bases in valley, central junctions/resources on elevated benches!).
    def _sample_play_z(pt: Point2D) -> float:
        gx = int(round(np.clip((pt.x + half_x) / max(world_width_hu, 1.0) * (sampling.grid_width - 1), 0, sampling.grid_width - 1)))
        gy = int(round(np.clip((pt.y + half_y) / max(world_height_hu, 1.0) * (sampling.grid_height - 1), 0, sampling.grid_height - 1)))
        return float(play_base_z[gy, gx])

    pad_stamps: list[tuple[Point2D, float, float]] = []
    if base_pad_radius_hu is not None and base_points:
        base_z = HIGHLANDS_VALLEY_Z_HU
        for pt in base_points:
            pad_stamps.append((pt, float(base_pad_radius_hu), base_z))
    if resource_pad_radius_hu is not None and resource_points:
        for pt in resource_points:
            pad_stamps.append((pt, float(resource_pad_radius_hu), _sample_play_z(pt)))
    for pt, radius in plot_pads:
        pad_stamps.append((pt, float(radius), _sample_play_z(pt)))
    if settings.junction_basin_radius_hu > 0.0 and junction_points:
        jr = min(float(settings.junction_basin_radius_hu), 1500.0)
        for pt in junction_points:
            pad_stamps.append((pt, jr, _sample_play_z(pt)))

    if settings.smoothing_sigma_hu > 0.0:
        heights = gaussian_smooth(heights, min(float(settings.smoothing_sigma_hu), 180.0), world_width_hu, world_height_hu)

    # Smooth, grade-clamped alpine ramps along all routes connecting valley & elevated plateaus!
    if has_routes:
        heights = grade_clamp_along_mask(heights, world_width_hu, world_height_hu, np.clip(corridor * 1.15, 0.0, 1.0), max_slope_degrees=13.0, iterations=34)

    heights = flatten_pads_to_targets(
        heights, tuple(pad_stamps), world_width_hu, world_height_hu, sampling,
        sharp=True, seed=seed, symmetry="point", pad_fields=pad_fields,
    )

    # Open alpine vista saddle if present.
    if openings:
        saddle_z = HIGHLANDS_VALLEY_Z_HU + VISTA_SADDLE_HEIGHT_FRACTION * relief_scale
        heights = heights * (1.0 - 0.65 * vista_cut) + np.minimum(heights, saddle_z) * (0.65 * vista_cut)

    floor_protect = (corridor_core >= 0.45) | (pad_union >= 0.45)
    heights = _smooth_wall_creases(heights, floor_protect)
    heights = np.maximum(heights, 0.0)

    spacing_x = world_width_hu / max(sampling.grid_width - 1, 1)
    spacing_y = world_height_hu / max(sampling.grid_height - 1, 1)
    gy, gx = np.gradient(heights, spacing_y, spacing_x)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    intent = (play_open >= 0.45) | ((slope_deg <= 25.0) & (wall < 0.35) & (heights <= HIGHLANDS_VALLEY_Z_HU + plateau_tier_hu * 1.25))
    return heights, intent, None, ()
