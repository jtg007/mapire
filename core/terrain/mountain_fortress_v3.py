"""Pure-NumPy 4-tier organic alpine erosion geology engine for ``Mountain Fortress`` (v3).

Builds a 180-degree point-symmetric high-alpine massif via two-stage odd-symmetric
domain warping, weight-cascaded ridged multifractal tectonics, Worley fracturing,
enclosed U-cirque glacial headwalls, multi-peak summit massif (zero circular donut),
8 natural eroded transverse mountain-ridge saddles, 2 rugged wildwater viaduct gorges,
2-pass D8 hydraulic couloir erosion, 31-degree concave talus aprons, and ``<= 13.5 deg``
curved pass road grading.

Pure Core + NumPy: zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import math

import numpy as np

from ..layout import EndpointKind, Point2D, Route, SymmetryMode
from ..terrain_settings import TerrainSettings
from .alpine_geology import (
    alpine_ridged_tectonics,
    apply_terrain_symmetry,
    build_talus_aprons,
    carve_alpine_couloirs,
    pyramidal_horn_massif,
)
from .heightfield import GridSampling
from .mountain_fortress_v3_layout import (
    FOUR_TIER_ABYSS_Z_HU,
    FOUR_TIER_BASE_Z_HU,
    FOUR_TIER_GLACIER_Z_HU,
    FOUR_TIER_HIGH_PASS_Z_HU,
    FOUR_TIER_MID_PASS_Z_HU,
    FOUR_TIER_MID_SHOULDER_Z_HU,
    FOUR_TIER_SUMMIT_Z_HU,
    FourTierAlpinePlan,
    FourTierRoadSpec,
    plan_four_tier_alpine_layout,
)
from .noise import smooth_value_noise
from .primitives import (
    _fill_cliff_foot_ditches,
    _smooth_wall_creases,
    domain_warped_fbm,
    gaussian_smooth,
    grade_clamp_along_mask,
    organic_coordinate_warp,
    playable_floor_detail,
    smoothstep,
    terraced,
    world_grid,
    worley_cellular_field,
)


def _odd_sym(field: np.ndarray, sym_key: str) -> np.ndarray:
    if sym_key == "point":
        return 0.5 * (field - field[::-1, ::-1])
    if sym_key == "mirror_x":
        return 0.5 * (field - field[:, ::-1])
    return 0.5 * (field - field[::-1, :]) if sym_key == "mirror_y" else field


def _polyline_3d_distance_and_z(
    gx: np.ndarray, gy: np.ndarray, road: FourTierRoadSpec,
) -> tuple[np.ndarray, np.ndarray]:
    best_sq, best_z = np.full(gx.shape, np.inf, dtype=np.float64), np.zeros(gx.shape, dtype=np.float64)
    for (a, b), (za, zb) in zip(zip(road.points_xy, road.points_xy[1:]), zip(road.points_z_hu, road.points_z_hu[1:])):
        ax, ay, dx, dy = float(a.x), float(a.y), float(b.x) - float(a.x), float(b.y) - float(a.y)
        len_sq = dx * dx + dy * dy
        t = np.zeros_like(gx) if len_sq <= 1e-12 else np.clip(((gx - ax) * dx + (gy - ay) * dy) / len_sq, 0.0, 1.0)
        d_sq = (gx - (ax + t * dx)) ** 2 + (gy - (ay + t * dy)) ** 2
        closer = d_sq < best_sq
        best_sq = np.where(closer, d_sq, best_sq)
        best_z = np.where(closer, float(za) + t * (float(zb) - float(za)), best_z)
    return np.sqrt(best_sq), best_z


def _segment_dist_t(
    gx: np.ndarray, gy: np.ndarray, ax: float, ay: float, bx: float, by: float,
) -> tuple[np.ndarray, np.ndarray]:
    dx, dy = bx - ax, by - ay
    t = np.clip(((gx - ax) * dx + (gy - ay) * dy) / max(dx * dx + dy * dy, 1.0), 0.0, 1.0)
    return np.hypot(gx - (ax + t * dx), gy - (ay + t * dy)), t


def _warped_bowl(
    uw: np.ndarray, vw: np.ndarray, cu: float, cv: float, ru: float, rv: float,
    *, lobe_phase: float, fade: float = 0.36,
) -> np.ndarray:
    du, dv = (uw - cu) / max(ru, 1.0), (vw - cv) / max(rv, 1.0)
    r, th = np.hypot(du, dv), np.arctan2(dv, du)
    lobe = 1.0 + 0.13 * np.sin(2.0 * th + lobe_phase) + 0.09 * np.cos(3.0 * th - 0.7 * lobe_phase) + 0.06 * np.sin(5.0 * th + 1.1)
    return 1.0 - smoothstep((r / np.maximum(lobe, 0.55) - 0.86) / max(fade, 0.08))


def _build_cirque_and_massif_peaks(
    u_pk: np.ndarray, v_pk: np.ndarray, plan: FourTierAlpinePlan,
    *, ridged_spine: np.ndarray, fine_crags: np.ndarray, tectonic_crag: np.ndarray,
    worley_edge: np.ndarray, sym_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    sc = plan.scale
    be_u = float(plan.be_center_xy.x * plan.axis_cos + plan.be_center_xy.y * plan.axis_sin)
    cirque_env = np.zeros_like(u_pk, dtype=np.float64)
    for cu, cv, ru, rv, ribs, ang, wt in (
        (be_u - 3350.0 * sc, 0.0, 2900.0 * sc, 2500.0 * sc, 5, 0.42, 1.00),
        (be_u - 2950.0 * sc, 2150.0 * sc, 2550.0 * sc, 2250.0 * sc, 4, 1.15, 0.94),
        (be_u - 2950.0 * sc, -2150.0 * sc, 2550.0 * sc, 2250.0 * sc, 4, 2.05, 0.94),
        (be_u - 1950.0 * sc, 3650.0 * sc, 2350.0 * sc, 2050.0 * sc, 4, 0.78, 0.89),
        (be_u - 1850.0 * sc, -3550.0 * sc, 2350.0 * sc, 2050.0 * sc, 4, 1.62, 0.89),
        (be_u + 150.0 * sc, 2750.0 * sc, 1750.0 * sc, 1550.0 * sc, 3, 0.30, 0.78),
        (be_u + 350.0 * sc, -2650.0 * sc, 1750.0 * sc, 1550.0 * sc, 3, 2.45, 0.78),
    ):
        for sgn, a_off in ((1.0, 0.0), (-1.0, math.pi)):
            cirque_env = np.maximum(
                cirque_env, wt * pyramidal_horn_massif(u_pk, v_pk, sgn * cu, sgn * cv, ru, rv, ribs=ribs, angle_offset=ang + a_off, rib_strength=0.40, profile_power=1.34),
            )
    for sgn in (1.0, -1.0):
        du_c, dv_c = (u_pk - sgn * (be_u + 150.0 * sc)) / (3250.0 * sc), v_pk / (3350.0 * sc)
        cirque_env = np.maximum(cirque_env, 0.88 * np.exp(-0.5 * ((np.hypot(du_c, dv_c) - 1.02) / 0.34) ** 2) * smoothstep((-sgn * du_c - 0.12) / 0.32))
    cirque_z = FOUR_TIER_BASE_Z_HU + cirque_env * 1020.0 * (0.78 + 0.28 * tectonic_crag + 0.16 * ridged_spine + 0.08 * fine_crags)

    massif_env = np.zeros_like(u_pk, dtype=np.float64)
    for cu, cv, ru, rv, ribs, ang, wt in (
        (-1680.0 * sc, 1980.0 * sc, 2150.0 * sc, 1850.0 * sc, 4, 0.45, 1.00),
        (1920.0 * sc, 1520.0 * sc, 1950.0 * sc, 1700.0 * sc, 3, 1.32, 0.88),
        (-1150.0 * sc, 4250.0 * sc, 2350.0 * sc, 1950.0 * sc, 4, 0.88, 0.92),
        (-3650.0 * sc, 4350.0 * sc, 2250.0 * sc, 1950.0 * sc, 4, 1.65, 0.86),
        (2850.0 * sc, 3350.0 * sc, 2150.0 * sc, 1850.0 * sc, 3, 2.25, 0.80),
        (-7450.0 * sc, -4850.0 * sc, 2300.0 * sc, 2050.0 * sc, 4, 0.60, 0.82),
        (-5650.0 * sc, -7650.0 * sc, 2150.0 * sc, 1950.0 * sc, 3, 1.90, 0.74),
        (-8650.0 * sc, 5650.0 * sc, 2300.0 * sc, 2100.0 * sc, 4, 1.10, 0.84),
    ):
        for sgn, a_off in ((1.0, 0.0), (-1.0, math.pi)):
            massif_env = np.maximum(
                massif_env, wt * pyramidal_horn_massif(u_pk, v_pk, sgn * cu, sgn * cv, ru, rv, ribs=ribs, angle_offset=ang + a_off, rib_strength=0.44, profile_power=1.38),
            )
    massif_boost = np.power(np.clip(massif_env, 0.0, 1.0), 1.08) * 1080.0 * (0.72 + 0.42 * tectonic_crag + 0.24 * ridged_spine + 0.14 * worley_edge + 0.10 * fine_crags)
    return apply_terrain_symmetry(cirque_z, sym_key), apply_terrain_symmetry(massif_boost, sym_key)


def generate_four_tier_mountain_fortress(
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
    symmetry_mode: SymmetryMode = SymmetryMode.POINT_180,
) -> tuple[np.ndarray, np.ndarray, float | None, tuple[str, ...]]:
    """Generate ``(heights, intent_mask, None, ())`` for the 4-tier organic alpine erosion geology."""

    del routes, endpoint_points
    grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
    sym_key = (
        "mirror_x" if symmetry_mode is SymmetryMode.MIRROR_X
        else ("mirror_y" if symmetry_mode is SymmetryMode.MIRROR_Y
              else ("quad_xy" if symmetry_mode is SymmetryMode.QUAD_XY else "point"))
    )
    base_sym = "point" if sym_key == "quad_xy" else sym_key
    relief_scale = max(float(settings.terrain_height_hu), 1536.0)
    plan = plan_four_tier_alpine_layout(world_width_hu, world_height_hu, base_points=base_points, relief_scale_hu=relief_scale)
    sc, cos_a, sin_a = plan.scale, plan.axis_cos, plan.axis_sin
    half_u, half_v = plan.span_u_hu * 0.5, plan.span_v_hu * 0.5
    u, v = grid_x * cos_a + grid_y * sin_a, -grid_x * sin_a + grid_y * cos_a
    abyss_floor_min = FOUR_TIER_ABYSS_Z_HU - 220.0
    cols, rows = sampling.grid_width, sampling.grid_height

    # 1. Multi-Scale Tectonics & Exact Odd-Symmetric Domain Warping
    broad_fbm = domain_warped_fbm(
        seed, 801, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((5800.0, 0.52), (2600.0, 0.30), (1200.0, 0.18)),
        warp_wavelength_hu=4200.0, warp_amplitude_hu=740.0, symmetry=base_sym,
    )
    ridged_spine, fine_crags = alpine_ridged_tectonics(
        seed, world_width_hu, world_height_hu, sampling, symmetry=sym_key, stream=937, sharpness=2.30, warp_amplitude_hu=920.0,
    )
    warp_fields = organic_coordinate_warp(seed, world_width_hu, world_height_hu, sampling, symmetry=base_sym)
    worley_f1, worley_edge = worley_cellular_field(
        seed, 863, world_width_hu, world_height_hu, sampling, cell_size_hu=3100.0, symmetry=base_sym, warp_fields=warp_fields, warp_gain=0.55,
    )
    tectonic_crag = np.clip(0.54 * ridged_spine + 0.22 * (1.0 - worley_f1) + 0.14 * worley_edge + 0.10 * fine_crags, 0.0, 1.0)
    odd_wu = _odd_sym(
        0.65 * (smooth_value_noise(seed, 971, world_width_hu, world_height_hu, cols, rows, 4600.0) - 0.5)
        + 0.35 * (smooth_value_noise(seed, 977, world_width_hu, world_height_hu, cols, rows, 1850.0) - 0.5), sym_key
    )
    odd_wv = _odd_sym(
        0.65 * (smooth_value_noise(seed, 983, world_width_hu, world_height_hu, cols, rows, 4600.0) - 0.5)
        + 0.35 * (smooth_value_noise(seed, 991, world_width_hu, world_height_hu, cols, rows, 1850.0) - 0.5), sym_key
    )
    u_warp, v_warp = u + 920.0 * sc * odd_wu, v + 920.0 * sc * odd_wv
    odd_fbm = _odd_sym(broad_fbm - 0.5, sym_key)
    u_pk, v_pk = u + 620.0 * sc * odd_wu + 260.0 * sc * odd_fbm, v + 620.0 * sc * odd_wv - 240.0 * sc * odd_fbm
    # Moderate crag warp for ridge saddles & viaduct gorges so walls stay jagged yet aligned to pass throats!
    u_crag, v_crag = u + 210.0 * sc * odd_wu, v + 210.0 * sc * odd_wv
    gx_c, gy_c = u_crag * cos_a - v_crag * sin_a, u_crag * sin_a + v_crag * cos_a

    # 2. Organic 3D Road Corridors (tightened at the 8 natural ridge saddles)
    saddle_tight = np.zeros_like(u, dtype=np.float64)
    for sd in plan.ridge_saddles:
        ds = np.hypot(grid_x - float(sd.center_xy.x), grid_y - float(sd.center_xy.y))
        saddle_tight = np.maximum(saddle_tight, 1.0 - smoothstep((ds - 360.0 * sc) / (340.0 * sc)))
    road_w_list, road_z_list = [], []
    road_core, d_road_min = np.zeros_like(u, dtype=np.float64), np.full_like(u, np.inf, dtype=np.float64)
    for rspec in plan.roads:
        dr, zr = _polyline_3d_distance_and_z(grid_x, grid_y, rspec)
        d_road_min = np.minimum(d_road_min, dr)
        eff_hw = rspec.half_width_hu * (1.0 - 0.14 * saddle_tight)
        eff_bw = rspec.bank_width_hu * (1.0 - 0.34 * saddle_tight)
        road_w_list.append(1.0 - smoothstep((dr - eff_hw) / np.maximum(eff_bw, 96.0)))
        road_z_list.append(zr)
        road_core = np.maximum(road_core, 1.0 - smoothstep((dr - eff_hw * 0.88) / 68.0))
    road_weight = np.maximum.reduce(road_w_list)
    road_target_z = sum(w * tz for w, tz in zip(road_w_list, road_z_list)) / (sum(road_w_list) + 1e-9)

    # 3. Four-Tier Organic Base Landform + Outer Abyss Precipice
    be_u = float(plan.be_center_xy.x * cos_a + plan.be_center_xy.y * sin_a)
    cirque_floor = apply_terrain_symmetry(
        np.maximum(
            _warped_bowl(u_warp, v_warp, be_u, 0.0, 1740.0 * sc, 1620.0 * sc, lobe_phase=0.45, fade=0.34),
            _warped_bowl(u_warp, v_warp, -be_u, 0.0, 1740.0 * sc, 1620.0 * sc, lobe_phase=0.45 + math.pi, fade=0.34),
        ), sym_key,
    )
    glacier_floor = apply_terrain_symmetry(
        np.maximum(
            _warped_bowl(u_warp, v_warp, -4600.0 * sc, -4850.0 * sc, 1340.0 * sc, 1260.0 * sc, lobe_phase=1.15, fade=0.38),
            _warped_bowl(u_warp, v_warp, 4600.0 * sc, 4850.0 * sc, 1340.0 * sc, 1260.0 * sc, lobe_phase=1.15 + math.pi, fade=0.38),
        ), sym_key,
    )
    mid_floor = apply_terrain_symmetry(
        np.maximum(
            _warped_bowl(u_warp, v_warp, -4350.0 * sc, 550.0 * sc, 1520.0 * sc, 1320.0 * sc, lobe_phase=0.90, fade=0.42),
            _warped_bowl(u_warp, v_warp, 4350.0 * sc, -550.0 * sc, 1520.0 * sc, 1320.0 * sc, lobe_phase=0.90 + math.pi, fade=0.42),
        ), sym_key,
    )
    shoulder_mask = np.zeros_like(u, dtype=np.float64)
    for idx_s, spt in enumerate(plan.mid_shoulder_centers_xy):
        su, sv = float(spt.x * cos_a + spt.y * sin_a), float(-spt.x * sin_a + spt.y * cos_a)
        shoulder_mask = np.maximum(
            shoulder_mask,
            _warped_bowl(u_warp, v_warp, su, sv, 780.0 * sc, 660.0 * sc, lobe_phase=0.65 + (math.pi if idx_s % 2 else 0.0) + 0.8 * (idx_s // 2), fade=0.34),
        )
    shoulder_mask = apply_terrain_symmetry(shoulder_mask, sym_key)
    nw_cornice = (
        smoothstep((v_warp - 5400.0 * sc) / (1100.0 * sc)) * (1.0 - smoothstep((v_warp - 7450.0 * sc) / (750.0 * sc)))
        * smoothstep((u_warp + 5200.0 * sc) / (1200.0 * sc)) * (1.0 - smoothstep((u_warp - 1400.0 * sc) / (1500.0 * sc)))
    )
    cornice_shelf = apply_terrain_symmetry(np.maximum(nw_cornice, nw_cornice[::-1, ::-1]), sym_key)
    summit_floor = apply_terrain_symmetry(
        _warped_bowl(u_warp, v_warp, 0.0, 0.0, 1180.0 * sc, 1140.0 * sc, lobe_phase=0.55, fade=0.32), sym_key,
    )

    radial_norm = np.hypot(u_warp / max(half_u * 0.92, 1.0), v_warp / max(half_v * 0.88, 1.0))
    tier_floor = FOUR_TIER_BASE_Z_HU + 440.0 * (1.0 - smoothstep((radial_norm - 0.16) / 0.72)) + 160.0 * (broad_fbm - 0.5) + 110.0 * (ridged_spine - 0.45)
    for mask_t, tz in (
        (mid_floor, FOUR_TIER_MID_PASS_Z_HU), (shoulder_mask, FOUR_TIER_MID_SHOULDER_Z_HU),
        (cornice_shelf, FOUR_TIER_HIGH_PASS_Z_HU), (summit_floor, FOUR_TIER_SUMMIT_Z_HU),
        (glacier_floor, FOUR_TIER_GLACIER_Z_HU), (cirque_floor, FOUR_TIER_BASE_Z_HU),
    ):
        tier_floor = tier_floor * (1.0 - mask_t) + tz * mask_t

    rim_jag = 620.0 * sc * (ridged_spine - 0.48) + 420.0 * sc * (worley_edge - 0.48)
    nw_abyss = smoothstep((v_warp + rim_jag - 7680.0 * sc) / (640.0 * sc)) * (1.0 - smoothstep((u_warp - 3800.0 * sc) / (2600.0 * sc)))
    se_abyss = smoothstep((-v_warp + rim_jag - 7680.0 * sc) / (640.0 * sc)) * (1.0 - smoothstep((-u_warp - 3800.0 * sc) / (2600.0 * sc)))
    far_ns = smoothstep((np.abs(v_warp) + 0.8 * rim_jag - 9200.0 * sc) / (680.0 * sc)) * (1.0 - smoothstep((np.abs(u_warp) - 8200.0 * sc) / (1800.0 * sc)))
    abyss_cut = apply_terrain_symmetry(np.clip(np.maximum.reduce((nw_abyss, se_abyss, far_ns)), 0.0, 1.0), sym_key)
    abyss_cut = abyss_cut * (1.0 - np.maximum.reduce((road_core, cirque_floor, glacier_floor)))
    abyss_surface = np.maximum(FOUR_TIER_ABYSS_Z_HU + 180.0 * (broad_fbm - 0.5) + 150.0 * (ridged_spine - 0.45), abyss_floor_min)
    precipice_band = np.clip(4.0 * abyss_cut * (1.0 - abyss_cut), 0.0, 1.0)
    heights = tier_floor * (1.0 - abyss_cut) + abyss_surface * abyss_cut

    # 4. U-Cirque Headwalls, Multi-Peak Summit Massif & 8 Natural Zone-Boundary Ridge Saddles
    cirque_z, massif_boost = _build_cirque_and_massif_peaks(
        u_pk, v_pk, plan, ridged_spine=ridged_spine, fine_crags=fine_crags,
        tectonic_crag=tectonic_crag, worley_edge=worley_edge, sym_key=sym_key,
    )
    play_basins = np.maximum.reduce((cirque_floor, glacier_floor, mid_floor * 0.82, summit_floor, shoulder_mask * 0.85))
    heights = np.maximum(heights, cirque_z * (1.0 - np.maximum(cirque_floor, road_weight * 0.92)))
    heights = heights + massif_boost * (1.0 - np.maximum.reduce((play_basins, road_weight * 0.92, abyss_cut)))

    ridge_add = np.zeros_like(u, dtype=np.float64)
    for sd in plan.ridge_saddles:
        d_seg, t_seg = _segment_dist_t(gx_c, gy_c, float(sd.ridge_p0_xy.x), float(sd.ridge_p0_xy.y), float(sd.ridge_p1_xy.x), float(sd.ridge_p1_xy.y))
        half_thick = sd.thickness_hu * 0.52 * (0.90 + 0.22 * ridged_spine)
        cross = np.power(np.clip(1.0 - d_seg / np.maximum(half_thick, 160.0), 0.0, 1.0), 1.18)
        end_taper = smoothstep(t_seg / 0.10) * smoothstep((1.0 - t_seg) / 0.10)
        target_rz = sd.road_z_hu + (sd.crest_boost_hu + 90.0) * cross * end_taper * (0.84 + 0.34 * ridged_spine + 0.18 * fine_crags)
        rw_sd = cross * end_taper * (1.0 - np.maximum.reduce((cirque_floor, glacier_floor, summit_floor)))
        ridge_add = np.maximum(ridge_add, np.maximum(target_rz - heights, 0.0) * smoothstep((rw_sd - 0.03) / 0.20))
    heights = heights + apply_terrain_symmetry(ridge_add, sym_key) * (1.0 - road_core)

    wall_gate = 1.0 - np.maximum.reduce((play_basins, road_weight, abyss_cut))
    if float(settings.wall_roughness_hu) > 0.0:
        heights = heights + float(settings.wall_roughness_hu) * 0.28 * (ridged_spine - 0.38) * wall_gate
    if float(settings.wall_terrace_hu) > 0.0:
        step = max(140.0, float(settings.wall_terrace_hu))
        heights = heights * (1.0 - 0.18 * wall_gate) + terraced(heights, step, broad_fbm * (step * 0.32)) * (0.18 * wall_gate)

    # 5. Carve Curved 3D Road Corridors + 2 Rugged Natural Wildwater Viaduct Gorges
    heights = heights * (1.0 - road_weight) + road_target_z * road_weight
    heights = heights * (1.0 - road_core) + road_target_z * road_core
    gorge_protect = np.zeros(u.shape, dtype=bool)
    for gorge in plan.viaduct_gorges:
        pts = gorge.gorge_points_xy
        best_d, best_t = np.full(u.shape, np.inf, dtype=np.float64), np.zeros(u.shape, dtype=np.float64)
        n_segs = max(len(pts) - 1, 1)
        for idx_p, (a, b) in enumerate(zip(pts, pts[1:])):
            ds, ts = _segment_dist_t(gx_c, gy_c, float(a.x), float(a.y), float(b.x), float(b.y))
            closer = ds < best_d
            best_d, best_t = np.where(closer, ds, best_d), np.where(closer, (idx_p + ts) / float(n_segs), best_t)
        g_half = gorge.half_width_hu + 56.0 * sc * (ridged_spine - 0.5) + 36.0 * sc * (worley_edge - 0.5)
        gw = np.clip((1.0 - smoothstep((best_d - g_half * 0.46) / np.maximum(g_half * 0.52, 110.0))) * smoothstep(best_t / 0.18), 0.0, 1.0)
        gorge_target = gorge.floor_z_hu + 180.0 * (1.0 - smoothstep((best_t - 0.25) / 0.45)) + 90.0 * (ridged_spine - 0.5)
        heights = heights * (1.0 - gw) + np.minimum(heights, gorge_target) * gw
        gorge_protect |= (best_d < gorge.half_width_hu * 0.96) & (best_t >= 0.14)
    if sym_key == "point":
        gorge_protect = gorge_protect | gorge_protect[::-1, ::-1]

    # 6. Vectorized 2-Pass D8 Hydraulic Couloirs + 31° Concave Talus Aprons
    play_open = np.maximum.reduce((road_weight, cirque_floor, glacier_floor, mid_floor * 0.88, summit_floor, shoulder_mask * 0.88))
    erode_mask = np.clip((1.0 - play_open) * (1.0 - 0.15 * abyss_cut), 0.0, 1.0)
    erosion_depth = max(210.0, float(settings.wall_erosion_hu) * 0.92) if float(settings.wall_erosion_hu) > 0.0 else 220.0
    heights, _ = carve_alpine_couloirs(
        heights, world_width_hu, world_height_hu, erode_mask,
        depth_hu=erosion_depth, steps=14 if max(cols, rows) > 140 else 18,
        min_slope_deg=19.0, symmetry=sym_key, min_height_hu=abyss_floor_min,
    )
    above_tier = heights - tier_floor
    talus_band = (
        smoothstep((above_tier + 48.0) / 140.0) * (1.0 - smoothstep((above_tier - 760.0) / 360.0))
        * (1.0 - np.maximum.reduce((road_core, precipice_band, gorge_protect.astype(np.float64))))
    )
    heights = build_talus_aprons(
        heights, world_width_hu, world_height_hu, talus_band,
        target_angle_deg=31.0, iterations=10 if max(cols, rows) > 140 else 14, rate=0.32, symmetry=sym_key,
    )

    # 7. Flat Base Pads, Playable Tier Decks & Strict <= 13.5° Road Grade Clamp + Exact Symmetry
    base_lock = np.zeros_like(u, dtype=np.float64)
    for idx_b, bpt in enumerate(base_points if base_points else (plan.be_center_xy, plan.nf_center_xy)):
        br = float(base_pad_radii_hu[idx_b]) if (idx_b < len(base_pad_radii_hu) and base_pad_radii_hu[idx_b] is not None) else (float(base_pad_radius_hu) if base_pad_radius_hu is not None else 1350.0 * sc)
        wb = 1.0 - smoothstep((np.hypot(grid_x - float(bpt.x), grid_y - float(bpt.y)) - max(br * 0.92, 768.0 * sc)) / (320.0 * sc))
        heights, base_lock = heights * (1.0 - wb) + FOUR_TIER_BASE_Z_HU * wb, np.maximum(base_lock, wb)
    for mask_inner, tz, gain in (
        (np.clip((glacier_floor - 0.55) / 0.35, 0.0, 1.0) * (1.0 - road_core), FOUR_TIER_GLACIER_Z_HU, 0.86),
        (np.clip((summit_floor - 0.55) / 0.35, 0.0, 1.0) * (1.0 - road_core), FOUR_TIER_SUMMIT_Z_HU, 0.88),
        (np.clip((mid_floor - 0.60) / 0.35, 0.0, 1.0) * (1.0 - road_core), FOUR_TIER_MID_PASS_Z_HU, 0.72),
        (np.clip((shoulder_mask - 0.55) / 0.35, 0.0, 1.0), FOUR_TIER_MID_SHOULDER_Z_HU, 0.82),
    ):
        heights = heights * (1.0 - gain * mask_inner) + tz * (gain * mask_inner)

    eff_road = road_core * (1.0 - base_lock) * (~gorge_protect)
    heights = heights * (1.0 - eff_road) + road_target_z * eff_road
    base_inner_lock = np.clip((base_lock - 0.65) / 0.35, 0.0, 1.0)
    road_clamp = np.clip((1.0 - smoothstep((d_road_min - 390.0 * sc) / (180.0 * sc))) * (1.0 - base_inner_lock) * (~gorge_protect), 0.0, 1.0)
    heights = grade_clamp_along_mask(heights, world_width_hu, world_height_hu, road_clamp, max_slope_degrees=11.8, iterations=34 if max(cols, rows) > 140 else 44)
    if float(settings.smoothing_sigma_hu) > 0.0:
        sm = gaussian_smooth(heights, min(float(settings.smoothing_sigma_hu), 72.0), world_width_hu, world_height_hu)
        sw = np.clip((0.58 * play_open + 0.14 * talus_band) * (1.0 - precipice_band) * (~gorge_protect), 0.0, 0.62)
        heights = heights * (1.0 - sw) + sm * sw
    if float(settings.floor_detail_hu) > 0.0:
        det = playable_floor_detail(seed, world_width_hu, world_height_hu, sampling, symmetry=base_sym)
        heights = heights + float(settings.floor_detail_hu) * 0.5 * (det - 0.5) * play_open * (1.0 - base_lock) * (1.0 - road_core)
    protect = (road_core >= 0.45) | (base_lock >= 0.45) | (precipice_band >= 0.15) | gorge_protect
    heights = _smooth_wall_creases(_fill_cliff_foot_ditches(heights, protect), protect, min_height_hu=abyss_floor_min)
    heights = heights * (1.0 - 0.75 * eff_road) + road_target_z * (0.75 * eff_road)
    heights = grade_clamp_along_mask(heights, world_width_hu, world_height_hu, road_clamp, max_slope_degrees=11.5, iterations=32)
    for _ in range(5):
        nb = 0.25 * (heights[:-2, 1:-1] + heights[2:, 1:-1] + heights[1:-1, :-2] + heights[1:-1, 2:])
        ctr = heights[1:-1, 1:-1]
        spike = (ctr > 2000.0) & ((ctr - nb) > 180.0)
        if not bool(spike.any()):
            break
        heights[1:-1, 1:-1] = np.where(spike, nb + 180.0, ctr)
    heights = np.maximum(apply_terrain_symmetry(heights, sym_key), abyss_floor_min)

    gy, gx = np.gradient(heights, world_height_hu / max(rows - 1, 1), world_width_hu / max(cols - 1, 1))
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    intent = (
        ((road_weight >= 0.35) & (~gorge_protect)) | (cirque_floor >= 0.40) | (glacier_floor >= 0.40)
        | (mid_floor >= 0.45) | (summit_floor >= 0.45) | (shoulder_mask >= 0.45)
        | ((slope_deg <= 22.0) & (heights >= FOUR_TIER_GLACIER_Z_HU - 80.0) & (~gorge_protect))
    )
    if sym_key == "point":
        intent = intent | intent[::-1, ::-1]
    elif sym_key == "mirror_x":
        intent = intent | intent[:, ::-1]
    elif sym_key == "mirror_y":
        intent = intent | intent[::-1, :]
    return heights, np.asarray(intent, dtype=bool), None, ()


__all__ = ["generate_four_tier_mountain_fortress"]
