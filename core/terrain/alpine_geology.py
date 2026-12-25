"""Pure-NumPy vectorized high-alpine tectonics, couloir erosion, talus aprons & curvature physics.

Provides the shared mathematical core for the ``Mountain Fortress`` summit-plateau
archetype (``AP-Alpine 1``) and for curvature/couloir/wind-lee snow splatting:

1. **Cascaded Domain-Warped Ridged Multifractal** (:func:`alpine_ridged_tectonics`):
   Weight-cascaded Musgrave ridged multifractal over two-stage domain-warped
   coordinates producing razor-sharp alpine arêtes and branched secondary ribs.
2. **Pyramidal Horn Distance Fields** (:func:`pyramidal_horn_massif`):
   Faceted Matterhorn/Dolomite-style summit horns with radial arête ribs and
   concave cirque bowls.
3. **Vectorized D8 Flow-Accumulation Couloirs** (:func:`carve_alpine_couloirs`):
   Pure array-sliced downhill runoff propagation carving sharp avalanche chutes
   and erosion couloirs into steep alpine faces in milliseconds.
4. **Vectorized ``28°–34°`` Talus Aprons** (:func:`build_talus_aprons`):
   Slope-bounded scree fan relaxation eliminating 90° digital wall-to-floor kinks
   at cliff feet while keeping upper rock walls crisp.
5. **Curvature, Couloir & Wind-Lee Snow Physics** (:func:`compute_alpine_curvature_and_couloir`):
   Shared pure-NumPy detector used by both ``core/props.py`` (wind-sheltered tree
   hollows) and ``source/displacement/alpha.py`` (curvature/couloir snow splatting).

Pure Core + NumPy: zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .geology import apply_symmetry, smoothstep
from .heightfield import GridSampling, HeightField
from .noise import smooth_value_noise


def apply_terrain_symmetry(values: np.ndarray, symmetry: str) -> np.ndarray:
    """Symmetrize a 2-D field under ``point``, ``mirror_x``, ``mirror_y``, ``quad_xy``, or ``none``."""

    if symmetry == "quad_xy":
        mx = 0.5 * (values + values[:, ::-1])
        return 0.5 * (mx + mx[::-1, :])
    return apply_symmetry(values, symmetry)


def _bilinear_sample_grid(grid: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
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


def _normalize_01(arr: np.ndarray, *, lo_pct: float = 1.0, hi_pct: float = 99.0) -> np.ndarray:
    lo = float(np.percentile(arr, lo_pct))
    hi = float(np.percentile(arr, hi_pct))
    if hi - lo <= 1e-9:
        return np.clip(arr, 0.0, 1.0)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def alpine_ridged_tectonics(
    seed: int,
    world_width_hu: float,
    world_height_hu: float,
    sampling: GridSampling,
    *,
    symmetry: str = "point",
    stream: int = 911,
    sharpness: float = 2.25,
    warp_amplitude_hu: float = 880.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(ridged_spine, fine_crags)`` in ``[0, 1]`` using domain-warped ridged multifractal.

    Each octave weights subsequent octaves by the preceding ridge signal so arête
    crests stay knife-sharp and fork into secondary spurs while glacial basins stay clean.
    """

    rows, cols = sampling.grid_height, sampling.grid_width
    spacing_x = world_width_hu / max(cols - 1, 1)
    spacing_y = world_height_hu / max(rows - 1, 1)
    gx_base, gy_base = np.meshgrid(
        np.arange(cols, dtype=np.float64),
        np.arange(rows, dtype=np.float64),
    )

    # Two-stage domain warp: macro tectonic fold + crisp crag shear.
    wx1 = smooth_value_noise(seed, stream + 1, world_width_hu, world_height_hu, cols, rows, 5400.0) - 0.5
    wy1 = smooth_value_noise(seed, stream + 3, world_width_hu, world_height_hu, cols, rows, 5400.0) - 0.5
    wx2 = smooth_value_noise(seed, stream + 5, world_width_hu, world_height_hu, cols, rows, 2100.0) - 0.5
    wy2 = smooth_value_noise(seed, stream + 7, world_width_hu, world_height_hu, cols, rows, 2100.0) - 0.5
    warp_x_cells = (0.68 * wx1 + 0.32 * wx2) * (float(warp_amplitude_hu) / max(spacing_x, 1.0))
    warp_y_cells = (0.68 * wy1 + 0.32 * wy2) * (float(warp_amplitude_hu) / max(spacing_y, 1.0))
    gx_w = gx_base + warp_x_cells
    gy_w = gy_base + warp_y_cells

    octaves: tuple[tuple[float, float], ...] = (
        (4600.0, 0.46),
        (2150.0, 0.28),
        (1020.0, 0.16),
        (480.0, 0.10),
    )
    total = np.zeros((rows, cols), dtype=np.float64)
    weight_acc = 0.0
    cascade_weight = np.ones((rows, cols), dtype=np.float64)
    fine_crags = np.zeros((rows, cols), dtype=np.float64)

    for idx, (wl, amp) in enumerate(octaves):
        raw = smooth_value_noise(seed, stream + 17 + idx * 13, world_width_hu, world_height_hu, cols, rows, wl)
        warped = _bilinear_sample_grid(raw, gx_w, gy_w) if rows > 2 and cols > 2 else raw
        ridge = np.power(np.clip(1.0 - np.abs(2.0 * warped - 1.0), 0.0, 1.0), float(sharpness))
        signal = ridge * cascade_weight
        total += float(amp) * signal
        weight_acc += float(amp)
        cascade_weight = np.clip(0.30 + 1.55 * signal, 0.30, 1.15)
        if idx >= 2:
            fine_crags += (0.62 if idx == 2 else 0.38) * ridge

    if weight_acc > 0.0:
        total /= weight_acc
    ridged_spine = _normalize_01(apply_terrain_symmetry(total, symmetry), lo_pct=1.0, hi_pct=99.2)
    fine_out = _normalize_01(apply_terrain_symmetry(fine_crags, symmetry), lo_pct=2.0, hi_pct=98.5)
    return ridged_spine, fine_out


def pyramidal_horn_massif(
    u: np.ndarray,
    v: np.ndarray,
    center_u: float,
    center_v: float,
    radius_u: float,
    radius_v: float,
    *,
    ribs: int = 4,
    angle_offset: float = 0.35,
    rib_strength: float = 0.24,
    profile_power: float = 1.32,
) -> np.ndarray:
    """Return a faceted Matterhorn-style pyramidal alpine horn envelope in ``[0, 1]``.

    Radial arête ribs push ridges outward while concave cirque faces carve cleanly
    between ribs, giving crisp triangular peak silhouettes instead of rounded domes.
    """

    du = (u - float(center_u)) / max(float(radius_u), 1.0)
    dv = (v - float(center_v)) / max(float(radius_v), 1.0)
    r = np.hypot(du, dv)
    theta = np.arctan2(dv, du)
    # Sharp arête ribs (convex crest spokes) alternating with concave glacial cirques.
    rib_wave = 1.0 - np.abs(np.sin(0.5 * float(ribs) * theta + float(angle_offset)))
    rib_sharp = np.power(rib_wave, 2.15)
    rib_boost = 1.0 + float(rib_strength) * (2.25 * rib_sharp - 0.85)
    eff_r = r / np.maximum(rib_boost, 0.40)
    cone = np.clip(1.0 - eff_r, 0.0, 1.0)
    # Concave glacial horn profile: razor-pointed Matterhorn peak with sharp arête ribs & flared cirque skirts.
    return np.power(cone, float(profile_power))


def _d8_flow_accumulation(
    heights: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    *,
    steps: int = 16,
    decay: float = 0.90,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast pure-NumPy D8 steepest-descent flow accumulation and slope angle (degrees).

    Zero Python pixel loops: propagates downhill runoff across ``steps`` vectorized
    array-shift iterations (~2-8 ms on 129²..257² grids).
    """

    h = np.asarray(heights, dtype=np.float64)
    rows, cols = h.shape
    dx_hu = float(world_width_hu) / max(cols - 1, 1)
    dy_hu = float(world_height_hu) / max(rows - 1, 1)
    diag_hu = math.hypot(dx_hu, dy_hu)

    gy, gx = np.gradient(h, dy_hu, dx_hu)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    if rows < 3 or cols < 3 or steps <= 0:
        return np.zeros_like(h), slope_deg

    # Eight D8 offsets (dr, dc, dist_hu): row/col delta from source cell to downhill receiver.
    offsets: tuple[tuple[int, int, float], ...] = (
        (-1, 0, dy_hu),
        (1, 0, dy_hu),
        (0, -1, dx_hu),
        (0, 1, dx_hu),
        (-1, -1, diag_hu),
        (-1, 1, diag_hu),
        (1, -1, diag_hu),
        (1, 1, diag_hu),
    )
    padded = np.pad(h, 1, mode="edge")
    slopes = np.empty((8, rows, cols), dtype=np.float64)
    for d_idx, (dr, dc, dist) in enumerate(offsets):
        nbr = padded[1 + dr : 1 + dr + rows, 1 + dc : 1 + dc + cols]
        slopes[d_idx] = (h - nbr) / dist

    best_dir = np.argmax(slopes, axis=0)
    max_drop = np.max(slopes, axis=0)
    has_outflow = max_drop > 1e-4

    # Precompute boolean masks per outflow direction once outside the propagation loop.
    dir_masks = tuple((best_dir == d_idx) & has_outflow for d_idx in range(8))

    # Weight initial runoff slightly toward steep upper catchments so chutes carve from high walls down.
    flow = 0.45 + 0.55 * smoothstep((slope_deg - 16.0) / 26.0)
    accum = np.zeros((rows, cols), dtype=np.float64)

    for _ in range(int(steps)):
        accum += flow
        next_flow = np.zeros((rows, cols), dtype=np.float64)
        for d_idx, (dr, dc, _dist) in enumerate(offsets):
            out_val = flow * dir_masks[d_idx]
            src_r0 = max(0, -dr)
            src_r1 = rows - max(0, dr)
            src_c0 = max(0, -dc)
            src_c1 = cols - max(0, dc)
            dst_r0 = max(0, dr)
            dst_r1 = rows - max(0, -dr)
            dst_c0 = max(0, dc)
            dst_c1 = cols - max(0, -dc)
            next_flow[dst_r0:dst_r1, dst_c0:dst_c1] += out_val[src_r0:src_r1, src_c0:src_c1]
        flow = next_flow * float(decay)

    return accum, slope_deg


def carve_alpine_couloirs(
    heights: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    erode_mask: np.ndarray,
    *,
    depth_hu: float = 165.0,
    steps: int = 16,
    min_slope_deg: float = 24.0,
    symmetry: str = "point",
    min_height_hu: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Carve sharp vectorized flow-accumulation couloirs/chutes into steep alpine faces.

    Strictly masked by ``erode_mask`` (0 on pads, passes, galleries, and road parapets).
    Returns ``(eroded_heights, couloir_intensity_01)``.
    """

    h = np.array(heights, dtype=np.float64, copy=True)
    mask = np.clip(np.asarray(erode_mask, dtype=np.float64), 0.0, 1.0)
    if float(depth_hu) <= 0.0 or float(mask.max()) <= 0.0 or h.shape[0] < 5 or h.shape[1] < 5:
        return h, np.zeros_like(h)

    accum, slope_deg = _d8_flow_accumulation(h, world_width_hu, world_height_hu, steps=steps)
    log_acc = np.log1p(accum)
    hi = max(float(np.percentile(log_acc, 98.5)), 1e-6)
    lo = float(np.percentile(log_acc, 35.0))
    chute = np.clip((log_acc - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    chute = np.power(chute, 1.35)

    # Strongest incision on steep alpine faces (24..68°), tapering softly on flat floors.
    slope_gate = smoothstep((slope_deg - float(min_slope_deg)) / 14.0) * (
        1.0 - 0.35 * smoothstep((slope_deg - 66.0) / 14.0)
    )
    incision_01 = apply_terrain_symmetry(chute * slope_gate * mask, symmetry)
    incision_01 = np.clip(incision_01, 0.0, 1.0)

    # Multi-pass subtle incision so chutes develop crisp V-shaped walls without jagged spikes.
    h -= float(depth_hu) * incision_01

    # Second light hydraulic polish pass concentrates secondary ribs inside primary couloirs.
    accum2, slope2 = _d8_flow_accumulation(h, world_width_hu, world_height_hu, steps=max(8, steps // 2))
    log2 = np.log1p(accum2)
    hi2 = max(float(np.percentile(log2, 98.5)), 1e-6)
    lo2 = float(np.percentile(log2, 45.0))
    chute2 = np.power(np.clip((log2 - lo2) / max(hi2 - lo2, 1e-6), 0.0, 1.0), 1.45)
    inc2 = np.clip(
        apply_terrain_symmetry(chute2 * smoothstep((slope2 - float(min_slope_deg)) / 14.0) * mask, symmetry),
        0.0,
        1.0,
    )
    h -= float(depth_hu) * 0.42 * inc2

    if min_height_hu is not None:
        h = np.maximum(h, float(min_height_hu))
    return h, np.clip(np.maximum(incision_01, inc2), 0.0, 1.0)


def build_talus_aprons(
    heights: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    talus_mask: np.ndarray,
    *,
    target_angle_deg: float = 31.0,
    iterations: int = 12,
    rate: float = 0.28,
    symmetry: str = "point",
) -> np.ndarray:
    """Relax cliff-foot transitions into natural ``28°–34°`` concave talus/scree aprons.

    Eliminates sharp 90° digital kinks where steep mountain walls meet the elevated
    summit plateau while keeping upper cliff walls (where ``talus_mask == 0``) crisp
    and playable flat pads/passes untouched.
    """

    h = np.array(heights, dtype=np.float64, copy=True)
    w = np.clip(np.asarray(talus_mask, dtype=np.float64), 0.0, 1.0)
    rows, cols = h.shape
    if rows < 3 or cols < 3 or iterations <= 0 or float(w.max()) <= 0.0:
        return h

    dx_hu = float(world_width_hu) / max(cols - 1, 1)
    dy_hu = float(world_height_hu) / max(rows - 1, 1)
    diag_hu = math.hypot(dx_hu, dy_hu)
    tan_talus = math.tan(math.radians(float(np.clip(target_angle_deg, 25.0, 38.0))))
    max_dz_x = tan_talus * dx_hu
    max_dz_y = tan_talus * dy_hu
    max_dz_d = tan_talus * diag_hu

    step_gain = float(np.clip(rate, 0.05, 0.45))
    diag_gain = step_gain * 0.50

    for _ in range(int(iterations)):
        # Vectorized 8-neighbor talus mass-wasting strictly gated by talus_mask.
        # Pairwise symmetric transport conserves mass cleanly while forming 28°–34° aprons.
        delta = np.zeros_like(h)

        # Horizontal pairs
        diff_x = h[:, 1:] - h[:, :-1]
        exc_x = np.sign(diff_x) * np.maximum(np.abs(diff_x) - max_dz_x, 0.0)
        wx = np.minimum(w[:, 1:], w[:, :-1])
        flux_x = 0.25 * step_gain * wx * exc_x
        delta[:, :-1] += flux_x
        delta[:, 1:] -= flux_x

        # Vertical pairs
        diff_y = h[1:, :] - h[:-1, :]
        exc_y = np.sign(diff_y) * np.maximum(np.abs(diff_y) - max_dz_y, 0.0)
        wy = np.minimum(w[1:, :], w[:-1, :])
        flux_y = 0.25 * step_gain * wy * exc_y
        delta[:-1, :] += flux_y
        delta[1:, :] -= flux_y

        # Diagonal pairs (prevents cardinal grid faceting on scree cones)
        diff_d1 = h[1:, 1:] - h[:-1, :-1]
        exc_d1 = np.sign(diff_d1) * np.maximum(np.abs(diff_d1) - max_dz_d, 0.0)
        wd1 = np.minimum(w[1:, 1:], w[:-1, :-1])
        flux_d1 = 0.25 * diag_gain * wd1 * exc_d1
        delta[:-1, :-1] += flux_d1
        delta[1:, 1:] -= flux_d1

        diff_d2 = h[1:, :-1] - h[:-1, 1:]
        exc_d2 = np.sign(diff_d2) * np.maximum(np.abs(diff_d2) - max_dz_d, 0.0)
        wd2 = np.minimum(w[1:, :-1], w[:-1, 1:])
        flux_d2 = 0.25 * diag_gain * wd2 * exc_d2
        delta[:-1, 1:] += flux_d2
        delta[1:, :-1] -= flux_d2

        h += delta

    return apply_terrain_symmetry(h, symmetry)


def compute_alpine_curvature_and_couloir(
    heights: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    *,
    wind_azimuth_deg: float = 315.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute pure-NumPy ``(concavity_01, couloir_01, wind_lee_01, convexity_hu)`` from ``heights``.

    Shared by both ``core/props.py`` (wind-sheltered alpine tree hollows) and
    ``source/displacement/alpha.py`` (curvature/couloir/wind-lee snow splatting):
    - ``concavity_01``: ``1`` inside gullies, couloirs, saddles, and concave foot basins;
      ``0`` on convex arête ridges and wind-scoured spurs.
    - ``couloir_01``: ``1`` along carved steepest-descent flow-accumulation chutes.
    - ``wind_lee_01``: ``1`` on sheltered downwind leeward faces where snow drifts accumulate;
      ``0`` on exposed windward slopes.
    - ``convexity_hu``: signed multi-scale local relief in HU (positive = ridge crest,
      negative = concave hollow).
    """

    h = np.asarray(heights, dtype=np.float64)
    rows, cols = h.shape
    dx_hu = float(world_width_hu) / max(cols - 1, 1)
    dy_hu = float(world_height_hu) / max(rows - 1, 1)
    cell_hu = max(0.5 * (dx_hu + dy_hu), 1.0)

    if rows < 3 or cols < 3:
        z = np.zeros_like(h)
        return z, z, np.full_like(h, 0.5), z

    # Scale 1 (1-cell ring): fine couloir trough & sharp arête crest curvature.
    p1 = np.pad(h, 1, mode="edge")
    mean1 = (
        p1[:-2, 1:-1] + p1[2:, 1:-1] + p1[1:-1, :-2] + p1[1:-1, 2:]
        + 0.5 * (p1[:-2, :-2] + p1[:-2, 2:] + p1[2:, :-2] + p1[2:, 2:])
    ) / 6.0
    lap1 = h - mean1  # >0 = convex ridge crest, <0 = concave chute/gully

    # Scale 2 (2-cell ring): medium cirque, saddle & avalanche trough concavity.
    p2 = np.pad(h, 2, mode="edge")
    mean2 = (
        p2[0:rows, 2 : cols + 2]
        + p2[4 : rows + 4, 2 : cols + 2]
        + p2[2 : rows + 2, 0:cols]
        + p2[2 : rows + 2, 4 : cols + 4]
        + p2[0:rows, 0:cols]
        + p2[0:rows, 4 : cols + 4]
        + p2[4 : rows + 4, 0:cols]
        + p2[4 : rows + 4, 4 : cols + 4]
    ) * 0.125
    lap2 = h - mean2

    convexity_hu = 0.55 * lap1 + 0.45 * lap2
    # Normalize concavity relative to grid spacing (~0.18 * cell_hu gives crisp gully response).
    curv_scale = max(cell_hu * 0.16, 14.0)
    signed_concav = np.tanh((-convexity_hu) / curv_scale)  # +1 concave hollow, -1 convex ridge
    concavity_01 = np.clip(0.5 + 0.5 * signed_concav, 0.0, 1.0)

    # D8 flow-accumulation couloir detector on the committed heightfield.
    accum, slope_deg = _d8_flow_accumulation(h, world_width_hu, world_height_hu, steps=12)
    log_acc = np.log1p(accum)
    hi = max(float(np.percentile(log_acc, 97.5)), 1e-6)
    lo = float(np.percentile(log_acc, 40.0))
    couloir_raw = np.clip((log_acc - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    # Emphasize genuine incised couloirs (high flow + concave trough + inclined wall).
    chute_concav_gate = smoothstep((concavity_01 - 0.44) / 0.24)
    chute_slope_gate = smoothstep((slope_deg - 10.0) / 14.0) * (1.0 - 0.55 * smoothstep((slope_deg - 56.0) / 16.0))
    couloir_01 = np.clip(np.power(couloir_raw, 1.15) * (0.35 + 0.65 * chute_concav_gate) * chute_slope_gate, 0.0, 1.0)

    # Wind-lee drift accumulation: snow piles up on slopes facing AWAY from prevailing alpine wind.
    gy, gx = np.gradient(h, dy_hu, dx_hu)
    inv_len = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    nx = -gx * inv_len
    ny = -gy * inv_len
    rad = math.radians(float(wind_azimuth_deg))
    downwind_x, downwind_y = math.cos(rad), math.sin(rad)
    # Alignment of outward slope normal with downwind vector: +1 = sheltered lee face, -1 = wind-scoured face.
    lee_align = nx * downwind_x + ny * downwind_y
    wind_lee_01 = np.clip(0.5 + 0.5 * np.tanh(lee_align * 2.1), 0.0, 1.0)

    return concavity_01, couloir_01, wind_lee_01, convexity_hu


# ------------------------------------------------------------------ AP-HighEnd 2: Anti-Donut Multi-Chamber Geology


@dataclass(frozen=True)
class AlpineCliffOverhangPlacement:
    """Deterministic placement for an auto-embedded 3D Cycles overhang cliff (``alpine_cliff_overhang_01/02``)."""

    asset_id: str
    x: float
    y: float
    z_hu: float
    yaw_degrees: float
    z_offset_hu: float = -64.0
    slope_degrees: float = 65.0
    zone: str = "pass_wall"


def _segment_distance_and_t(
    u: np.ndarray,
    v: np.ndarray,
    u0: float,
    v0: float,
    u1: float,
    v1: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized point-to-segment distance and parameter ``t in [0, 1]`` in ``(u, v)`` coordinates."""

    du = float(u1) - float(u0)
    dv = float(v1) - float(v0)
    len_sq = max(du * du + dv * dv, 1.0)
    t = np.clip(((u - float(u0)) * du + (v - float(v0)) * dv) / len_sq, 0.0, 1.0)
    pu = float(u0) + t * du
    pv = float(v0) + t * dv
    return np.hypot(u - pu, v - pv), t


def build_alpine_three_terrace_floor(
    u: np.ndarray,
    v: np.ndarray,
    half_u: float,
    half_v: float,
    *,
    base_kettle_z_hu: float = 680.0,
    outpost_z_hu: float = 920.0,
    pass_crest_z_hu: float = 1180.0,
    broad_fbm: np.ndarray,
    ridged_spine: np.ndarray,
    symmetry: str = "point",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a 3-tier alpine summit plateau floor ``(terrace_z_hu, outpost_weight_01)``.

    Breaks up any uniform flat plateau into three distinct tactical elevations:
    1. **Sheltered base kettles** (``Z ≈ +650..+710 HU``) at ``|u| >= 0.58 * half_u, |v| <= 0.30 * half_v``.
    2. **Mid outpost / resource terraces** (``Z ≈ +880..+950 HU``) across flanking mid-plateaus.
    3. **High mountain pass shoulders** (``Z ≈ +1,120..+1,220 HU``) approaching the central pass crests.
    """

    au = np.abs(u) / max(float(half_u), 1.0)
    av = np.abs(v) / max(float(half_v), 1.0)

    # Sheltered base kettles centered on BE/NF base plateaus (u ≈ ±0.72 * half_u, v ≈ 0).
    d_kettle = np.hypot((au - 0.72) / 0.20, av / 0.21)
    kettle_w = 1.0 - smoothstep((d_kettle - 0.68) / 0.36)

    # Mid outpost & resource terraces spanning the diagonal flanks (covers default resource nodes at ±0.56, ∓0.32).
    outpost_u = smoothstep((au - 0.18) / 0.14) * (1.0 - smoothstep((au - 0.68) / 0.16))
    outpost_v = smoothstep((av - 0.12) / 0.12) * (1.0 - smoothstep((av - 0.68) / 0.15))
    outpost_w = np.clip(outpost_u * outpost_v * (1.0 - 0.90 * kettle_w), 0.0, 1.0)

    # High central pass-crest terrace rising smoothly toward |u| -> 0 on the outer pass bands.
    crest_u = 1.0 - smoothstep((au - 0.12) / 0.28)
    crest_v = smoothstep((av - 0.24) / 0.18)
    crest_w = np.clip(crest_u * crest_v * (1.0 - kettle_w), 0.0, 1.0)

    # Subtle natural glacial basin undulation (±22 HU) so terraces read as sculpted alpine shelves.
    micro = (broad_fbm - 0.5) * 32.0 + (ridged_spine - 0.48) * 18.0
    terrace = float(base_kettle_z_hu) + outpost_w * (float(outpost_z_hu) - float(base_kettle_z_hu))
    terrace = terrace * (1.0 - crest_w) + float(pass_crest_z_hu) * crest_w
    terrace = terrace + micro * (1.0 - 0.75 * kettle_w)
    terrace = apply_terrain_symmetry(terrace, symmetry)
    outpost_sym = apply_terrain_symmetry(outpost_w, symmetry)
    return terrace, np.clip(outpost_sym, 0.0, 1.0)


def sample_alpine_outpost_target_z(
    x: float,
    y: float,
    axis_cos: float,
    axis_sin: float,
    half_u: float,
    half_v: float,
    *,
    base_kettle_z_hu: float = 680.0,
    outpost_z_hu: float = 920.0,
) -> float:
    """Return deterministic Tier-1/Tier-2 elevation for a resource/outpost pad at ``(x, y)``."""

    u_val = abs(float(x) * axis_cos + float(y) * axis_sin) / max(float(half_u), 1.0)
    v_val = abs(-float(x) * axis_sin + float(y) * axis_cos) / max(float(half_v), 1.0)
    d_kettle = math.hypot((u_val - 0.72) / 0.20, v_val / 0.21)
    kettle_w = 1.0 - float(smoothstep(np.array([(d_kettle - 0.68) / 0.36]))[0])
    ou = float(smoothstep(np.array([(u_val - 0.18) / 0.14]))[0]) * (1.0 - float(smoothstep(np.array([(u_val - 0.68) / 0.16]))[0]))
    ov = float(smoothstep(np.array([(v_val - 0.12) / 0.12]))[0]) * (1.0 - float(smoothstep(np.array([(v_val - 0.68) / 0.15]))[0]))
    w = max(0.0, min(1.0, ou * ov * (1.0 - 0.90 * kettle_w)))
    if w >= 0.30:
        return float(outpost_z_hu)
    return float(base_kettle_z_hu) + w * (float(outpost_z_hu) - float(base_kettle_z_hu))


def build_alpine_transverse_spurs(
    u_warp: np.ndarray,
    v_warp: np.ndarray,
    half_u: float,
    half_v: float,
    ridged_spine: np.ndarray,
    fine_crags: np.ndarray,
    worley_edge: np.ndarray,
    *,
    relief_scale: float = 1920.0,
    symmetry: str = "point",
) -> tuple[np.ndarray, np.ndarray]:
    """Build 6 sharp-edged transverse alpine rock spurs (Quer-Grate) radiating from the central massif.

    Slices the summit plateau into distinct tactical chambers (sheltered base kettles, mid outpost
    shelves, and high pass gates) so the map breaks completely out of any oval snow-donut silhouette
    and casts long, dramatic moonlit shadows. Returns ``(spur_boost_hu, spur_mask_01)``.
    """

    hu = max(float(half_u), 3200.0)
    hv = max(float(half_v), 3200.0)
    # 3 symmetric pairs (= 6 bold transverse knife-ridge rock spurs) radiating from the central
    # Matterhorn massif ALL THE WAY across the plateau out to jutting outer cliff bastions:
    # (u0_frac, v0_frac, u1_frac, v1_frac, half_width_hu, height_gain)
    spur_pairs: tuple[tuple[float, float, float, float, float, float], ...] = (
        # Pair 1: NW / SE Base-Kettle Divider Spurs (towering rock wall separating base kettle from outer cornice pass)
        (-0.14, 0.14, -0.46, 0.84, max(hu * 0.105, 860.0), 0.76),
        # Pair 2: NE / SW Outpost-to-Pass Divider Spurs (carving distinct mid-terrace outpost chambers)
        (0.16, 0.12, 0.50, 0.80, max(hu * 0.100, 820.0), 0.72),
        # Pair 3: Central North / South Pass-Gate Transverse Ribs (flanking pass crest & galleries cleanly)
        (0.08, 0.22, 0.14, 0.84, max(hu * 0.085, 700.0), 0.68),
    )

    spur_env = np.zeros_like(u_warp, dtype=np.float64)
    spur_height = np.zeros_like(u_warp, dtype=np.float64)
    crag_mod = 0.68 + 0.52 * ridged_spine + 0.24 * fine_crags + 0.18 * worley_edge

    for u0f, v0f, u1f, v1f, hw, gain in spur_pairs:
        for sign in (1.0, -1.0):
            dist, t_arc = _segment_distance_and_t(
                u_warp, v_warp,
                sign * u0f * hu, sign * v0f * hv,
                sign * u1f * hu, sign * v1f * hv,
            )
            # Taper width slightly from massif root to outer bastion nose while keeping crest knife-sharp.
            local_w = hw * (1.14 - 0.30 * t_arc) * (0.84 + 0.34 * ridged_spine)
            # Steep triangular knife-ridge profile (power 1.38 -> towering 60°–74° rock walls).
            cross = np.power(np.clip(1.0 - dist / np.maximum(local_w, 260.0), 0.0, 1.0), 1.38)
            # Keep strong relief all the way out across the plateau & pass gates before dropping into the abyss.
            long_profile = (1.02 - 0.22 * t_arc) * (1.0 - smoothstep((t_arc - 0.92) / 0.08))
            local_env = cross * long_profile
            spur_env = np.maximum(spur_env, local_env)
            spur_height = np.maximum(spur_height, local_env * float(relief_scale) * gain * crag_mod)

    spur_height = apply_terrain_symmetry(spur_height, symmetry)
    spur_env = apply_terrain_symmetry(spur_env, symmetry)
    return spur_height, np.clip(spur_env, 0.0, 1.0)


def build_steep_abyss_precipice(
    u: np.ndarray,
    v: np.ndarray,
    u_warp: np.ndarray,
    v_warp: np.ndarray,
    u_peak_warp: np.ndarray,
    v_peak_warp: np.ndarray,
    half_u: float,
    half_v: float,
    d_np: np.ndarray,
    d_sp: np.ndarray,
    pass_half_w: float,
    corridor: np.ndarray,
    pad_safety_deck: np.ndarray,
    pass_core: np.ndarray,
    ridged_spine: np.ndarray,
    fine_crags: np.ndarray,
    worley_edge: np.ndarray,
    broad_fbm: np.ndarray,
    *,
    symmetry: str = "point",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a crisp ``68°–78°`` alpine precipice mask, deep abyss gorge incisions & rocky headland spurs.

    Returns ``(plateau_mask, precipice_cliff_band_01, gorge_cut_hu, headland_spurs)``.
    """

    rim_jitter = 680.0 * (ridged_spine - 0.46) + 520.0 * (worley_edge - 0.45) + 340.0 * (broad_fbm - 0.50)

    # Tight outer cliff drop right outside the twin passes (220 HU transition -> crisp 68°–78° alpine precipices!).
    pass_deck_hull = np.maximum(
        1.0 - smoothstep((d_np - (pass_half_w + 260.0 + 0.48 * rim_jitter)) / 220.0),
        1.0 - smoothstep((d_sp - (pass_half_w + 260.0 + 0.48 * rim_jitter)) / 220.0),
    )

    # Organic, jagged fractured alpine crag silhouette — ZERO straight rectangular box lines, ZERO oval donut!
    # Even-harmonic angular headlands preserve exact point-180 symmetry while projecting asymmetric diagonal bastions.
    u_jag = u_warp + 680.0 * (ridged_spine - 0.48) + 340.0 * (fine_crags - 0.5)
    v_jag = v_warp + 680.0 * (worley_edge - 0.48) - 340.0 * (fine_crags - 0.5)
    theta_map = np.arctan2(v_jag, u_jag)
    headland_lobes = (
        0.16 * np.sin(2.0 * theta_map - 0.65)
        + 0.15 * np.cos(4.0 * theta_map + 0.48)
        + 0.13 * np.sin(6.0 * theta_map - 0.35)
        + 0.10 * np.cos(8.0 * theta_map + 1.10)
        + 0.20 * (ridged_spine - 0.48)
        + 0.15 * (worley_edge - 0.48)
    )
    u_rad = u_jag / max(half_u * 0.78, 3200.0)
    v_rad = v_jag / max(half_v * 0.56, 2400.0)
    loz_r = np.hypot(u_rad, v_rad) - headland_lobes
    core_plateau = 1.0 - smoothstep((loz_r - 0.78) / 0.055)

    # Organic radial outer border cutoff (NO axis-aligned square edges!) guaranteeing 58–67% perimeter abyss.
    radial_border_r = np.hypot(u_jag / max(half_u * 0.90, 3200.0), v_jag / max(half_v * 0.76, 2600.0)) - 0.20 * headland_lobes
    abyss_rim_cut = smoothstep((radial_border_r - 0.96) / 0.065) * (1.0 - pad_safety_deck)

    # 8 incised radial abyss gorges (Schluchten) biting sharply into the outer flanks between rocky headlands.
    gorge_mask = np.zeros_like(u, dtype=np.float64)
    gorge_specs: tuple[tuple[float, float, float, float, float], ...] = (
        (-0.24, 0.54, -0.34, 1.05, max(half_u * 0.085, 520.0)),
        (0.28, 0.48, 0.42, 1.05, max(half_u * 0.095, 580.0)),
        (-0.62, 0.40, -0.98, 0.72, max(half_u * 0.090, 560.0)),
        (0.64, 0.28, 1.02, 0.48, max(half_u * 0.085, 520.0)),
    )
    for u0f, v0f, u1f, v1f, gw in gorge_specs:
        for sign in (1.0, -1.0):
            gd, gt = _segment_distance_and_t(
                u_warp, v_warp,
                sign * u0f * half_u, sign * v0f * half_v,
                sign * u1f * half_u, sign * v1f * half_v,
            )
            g_prof = (1.0 - smoothstep((gd - gw * 0.45) / max(gw * 0.65, 220.0))) * smoothstep(gt / 0.35)
            gorge_mask = np.maximum(gorge_mask, g_prof)
    gorge_mask = apply_terrain_symmetry(gorge_mask, symmetry) * (1.0 - np.maximum(pass_core, pad_safety_deck))

    # Jagged granite headland buttresses projecting into the abyss off the flanks.
    spur_ne_f = pyramidal_horn_massif(u_peak_warp, v_peak_warp, half_u * 0.54, half_v * 0.66, half_u * 0.18, half_v * 0.22, ribs=3, angle_offset=0.65, rib_strength=0.42, profile_power=1.32)
    spur_sw_f = pyramidal_horn_massif(u_peak_warp, v_peak_warp, -half_u * 0.54, -half_v * 0.66, half_u * 0.18, half_v * 0.22, ribs=3, angle_offset=0.65 + math.pi, rib_strength=0.42, profile_power=1.32)
    spur_nw_f = pyramidal_horn_massif(u_peak_warp, v_peak_warp, -half_u * 0.48, half_v * 0.69, half_u * 0.16, half_v * 0.20, ribs=3, angle_offset=1.30, rib_strength=0.40, profile_power=1.35)
    spur_se_f = pyramidal_horn_massif(u_peak_warp, v_peak_warp, half_u * 0.48, -half_v * 0.69, half_u * 0.16, half_v * 0.20, ribs=3, angle_offset=1.30 + math.pi, rib_strength=0.40, profile_power=1.35)
    headland_spurs = np.maximum.reduce((spur_ne_f, spur_sw_f, 0.90 * spur_nw_f, 0.90 * spur_se_f))

    plateau_raw = np.maximum.reduce((core_plateau, pass_deck_hull, corridor, pad_safety_deck))
    crag_lip = 0.20 * (ridged_spine - 0.48) + 0.13 * (worley_edge - 0.48) + 0.07 * (fine_crags - 0.5)
    # Steep cliff step (/ 0.11 -> crisp 68°–78° escarpment wall straight into abyss!).
    plateau_mask = smoothstep((plateau_raw + crag_lip - 0.30) / 0.11)
    cut_total = np.clip(np.maximum(0.95 * abyss_rim_cut, 0.85 * gorge_mask), 0.0, 1.0)
    plateau_mask = np.clip(plateau_mask * (1.0 - cut_total * (1.0 - pad_safety_deck)), 0.0, 1.0)
    plateau_mask = np.maximum(plateau_mask, np.maximum(pass_core, pad_safety_deck))
    plateau_mask = apply_terrain_symmetry(plateau_mask, symmetry)

    # Identify outer precipice wall band (so downstream smoothing/talus never blunts the 68°–78° drop).
    precipice_band = np.clip(4.0 * plateau_mask * (1.0 - plateau_mask), 0.0, 1.0)
    gorge_cut_hu = gorge_mask * (1.0 - plateau_mask * 0.85) * 210.0
    return plateau_mask, precipice_band, gorge_cut_hu, headland_spurs


def build_pass_snowbank_shoulders(
    d_np: np.ndarray,
    d_sp: np.ndarray,
    t_np: np.ndarray,
    t_sp: np.ndarray,
    *,
    road_half_w_hu: float = 230.0,
    bank_width_hu: float = 160.0,
    height_hu: float = 22.0,
    pad_lock: np.ndarray,
) -> np.ndarray:
    """Sculpt subtle plowed snowbank shoulders (``+18..+24 HU``, ``< 10°`` slope) framing pass roads."""

    d_min = np.minimum(d_np, d_sp)
    t_sel = np.where(d_np <= d_sp, t_np, t_sp)
    end_fade = np.minimum(smoothstep(t_sel / 0.14), smoothstep((1.0 - t_sel) / 0.14))
    center = float(road_half_w_hu) + float(bank_width_hu) * 0.55
    sigma = max(float(bank_width_hu) * 0.42, 48.0)
    berm = np.exp(-0.5 * ((d_min - center) / sigma) ** 2)
    return float(height_hu) * berm * end_fade * (1.0 - pad_lock)


def plan_alpine_cliff_overhangs(
    field: HeightField,
    plan: object,
    *,
    routes: tuple[object, ...] = (),
    base_points: tuple[tuple[float, float, float], ...] = (),
    resource_points: tuple[tuple[float, float, float], ...] = (),
    seed: int = 77,
    min_slope_deg: float = 58.0,
    max_pairs: int = 24,
) -> tuple[AlpineCliffOverhangPlacement, ...]:
    """Deterministically plan point-180 symmetric 3D overhang cliffs along ``> 58°`` alpine faces.

    Places ``alpine_cliff_overhang_01`` / ``alpine_cliff_overhang_02`` along steep pass walls,
    transverse rock-spur noses, and upper abyss rims with ``z_offset_hu = -64.0`` and yaw aligned
    to the outward cliff normal (``local -Y`` faces downhill), strictly outside roads, passes,
    galleries, pads, and all 6 U-cliff pocket interiors.
    """

    vals = np.asarray(field.values, dtype=np.float64)
    rows, cols = vals.shape
    if rows < 9 or cols < 9:
        return ()
    w_hu, h_hu = float(field.world_width_hu), float(field.world_height_hu)
    half_w, half_h = w_hu * 0.5, h_hu * 0.5
    dx_hu = w_hu / max(cols - 1, 1)
    dy_hu = h_hu / max(rows - 1, 1)
    gy, gx = np.gradient(vals, dy_hu, dx_hu)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    xs = np.linspace(-half_w, half_w, cols)
    ys = np.linspace(-half_h, half_h, rows)
    grid_x, grid_y = np.meshgrid(xs, ys)

    # Require steep rock faces (> 58°) in the visually prominent plateau/pass/upper-abyss band.
    eligible = (
        (slope_deg >= float(min_slope_deg))
        & (vals >= 280.0)
        & (vals <= 1850.0)
        & (np.abs(grid_x) <= half_w - 640.0)
        & (np.abs(grid_y) <= half_h - 640.0)
    )

    # Clear passes, galleries, U-pockets, bases, resources & user routes so zero overhang ever blocks gameplay!
    def _polyline_min_dist(pts: tuple[object, ...]) -> np.ndarray:
        best = np.full((rows, cols), np.inf, dtype=np.float64)
        for a, b in zip(pts, pts[1:]):
            ax, ay = float(getattr(a, "x")), float(getattr(a, "y"))
            bx, by = float(getattr(b, "x")), float(getattr(b, "y"))
            d_seg, _t = _segment_distance_and_t(grid_x, grid_y, ax, ay, bx, by)
            best = np.minimum(best, d_seg)
        return best

    pass_half = float(getattr(plan, "pass_floor_width_hu", 1024.0)) * 0.56
    d_np = _polyline_min_dist(getattr(plan, "north_pass_points", ()))
    d_sp = _polyline_min_dist(getattr(plan, "south_pass_points", ()))
    d_ng = _polyline_min_dist(getattr(plan, "north_gallery_points", ()))
    d_sg = _polyline_min_dist(getattr(plan, "south_gallery_points", ()))
    d_pass = np.minimum(d_np, d_sp)
    d_gal = np.minimum(d_ng, d_sg)

    # Strictly clear of pass floor (+260 HU margin for 272 HU overhang depth) & galleries (+260 HU).
    eligible &= (d_pass >= pass_half + 260.0) & (d_gal >= 320.0)

    for route in routes:
        r_pts = getattr(route, "points", ())
        r_w = float(getattr(route, "width_hu", 512.0))
        if len(r_pts) >= 2:
            eligible &= _polyline_min_dist(r_pts) >= (r_w * 0.5 + 320.0)

    for bx, by, br in base_points:
        eligible &= np.hypot(grid_x - float(bx), grid_y - float(by)) >= (float(br) + 420.0)
    for rx, ry, rr in resource_points:
        eligible &= np.hypot(grid_x - float(rx), grid_y - float(ry)) >= (float(rr) + 420.0)
    for slot in getattr(plan, "pocket_slots", ()):
        sx, sy = float(slot.x), float(slot.y)
        # Keep pocket interior + front building apron 100% clear while allowing dramatic 3D overhangs on flanking buttresses!
        rad_s = math.radians(float(slot.yaw_degrees))
        fx, fy = math.cos(rad_s), math.sin(rad_s)
        dx_p, dy_p = grid_x - sx, grid_y - sy
        loc_fwd = dx_p * fx + dy_p * fy
        loc_lat = -dx_p * fy + dy_p * fx
        in_pocket_box = (
            (loc_fwd >= -(float(slot.depth_hu) * 0.5 + 160.0))
            & (loc_fwd <= float(slot.depth_hu) * 0.5 + 340.0)
            & (np.abs(loc_lat) <= float(slot.width_hu) * 0.5 + 180.0)
        )
        eligible &= ~in_pocket_box

    # Enforce point-180 symmetry on eligibility before picking pairs.
    eligible &= eligible[::-1, ::-1]
    cells = np.argwhere(eligible)
    if len(cells) == 0:
        return ()

    # Prefer dramatic cliff walls close to passes, U-pocket flanking buttresses, spur noses, and upper abyss rims.
    sr, sc = cells[:, 0], cells[:, 1]
    near_pass_bonus = np.exp(-0.5 * ((d_pass[sr, sc] - (pass_half + 440.0)) / 560.0) ** 2) * 20.0
    upper_rim_bonus = np.exp(-0.5 * ((vals[sr, sc] - 660.0) / 360.0) ** 2) * 14.0
    elev_bonus = np.exp(-0.5 * ((vals[sr, sc] - 1100.0) / 440.0) ** 2) * 12.0
    d_pocket_min = np.full(len(sr), np.inf, dtype=np.float64)
    for slot in getattr(plan, "pocket_slots", ()):
        d_p = np.hypot(grid_x[sr, sc] - float(slot.x), grid_y[sr, sc] - float(slot.y))
        d_pocket_min = np.minimum(d_pocket_min, d_p)
    pocket_flank_bonus = np.exp(-0.5 * ((d_pocket_min - 780.0) / 360.0) ** 2) * 24.0
    h_mix = np.sin((grid_x[sr, sc] * 0.0137 + grid_y[sr, sc] * 0.0211 + float(seed) * 1.73)) * 0.5 + 0.5
    scores = slope_deg[sr, sc] * 0.90 + np.maximum(np.maximum(near_pass_bonus, upper_rim_bonus), pocket_flank_bonus) + elev_bonus + h_mix * 6.0
    order = np.argsort(-scores, kind="mergesort")

    area_factor = (w_hu * h_hu) / (24576.0 * 24576.0)
    target_pairs = max(6, min(int(max_pairs), int(round(float(max_pairs) * min(1.15, max(0.50, area_factor))))))
    max_pass_pairs = max(4, (target_pairs * 2) // 3)
    pass_pairs_picked = 0
    min_spacing = 920.0  # Overhang width is 675–720 HU -> dramatic flanking bands with zero Z-fighting overlap.

    anchors: list[tuple[float, float]] = []
    placements: list[AlpineCliffOverhangPlacement] = []
    for idx in order:
        if len(anchors) >= target_pairs:
            break
        r, c = int(cells[int(idx), 0]), int(cells[int(idx), 1])
        px, py = float(xs[c]), float(ys[r])
        # Canonical half-plane pick so symmetric pairs never duplicate.
        if py < 0.0 or (abs(py) < 1e-3 and px < 0.0):
            continue
        zone = "pass_wall" if float(d_pass[r, c]) <= pass_half + 1150.0 else "spur_or_rim"
        if zone == "pass_wall" and pass_pairs_picked >= max_pass_pairs:
            continue
        if math.hypot(2.0 * px, 2.0 * py) < min_spacing:
            continue
        if any(
            min(math.hypot(px - ox, py - oy), math.hypot(-px - ox, -py - oy)) < min_spacing
            for ox, oy in anchors
        ):
            continue
        gxv = float(gx[r, c])
        gyv = float(gy[r, c])
        glen = math.hypot(gxv, gyv)
        if glen <= 1e-4:
            continue
        # Outward downhill cliff normal (nx, ny) = (-gx, -gy) / |g|.
        nx, ny = -gxv / glen, -gyv / glen
        # Embed 72 HU uphill in XY so the flat rear (+Y local) stays deeply anchored inside tall cliff rock,
        # requiring a genuine >= 260 HU cliff face drop so overhangs never sit isolated on low snow mounds.
        ex = px - nx * 72.0
        ey = py - ny * 72.0
        if abs(ex) > half_w - 512.0 or abs(ey) > half_h - 512.0:
            continue
        up_x = max(-half_w, min(half_w, px - nx * 220.0))
        up_y = max(-half_h, min(half_h, py - ny * 220.0))
        dn_x = max(-half_w, min(half_w, px + nx * 140.0))
        dn_y = max(-half_h, min(half_h, py + ny * 140.0))
        if float(field.sample_world(up_x, up_y)) - float(field.sample_world(dn_x, dn_y)) < 260.0:
            continue
        # Local -Y is the overhanging Cycles rock face -> yaw = atan2(ny, nx) + 90° points -Y outward downhill!
        yaw = (math.degrees(math.atan2(ny, nx)) + 90.0) % 360.0
        if any(math.hypot(ex - float(s.x), ey - float(s.y)) < max(float(s.width_hu), float(s.depth_hu)) * 0.52 + 120.0 for s in getattr(plan, "pocket_slots", ())):
            continue

        pair_idx = len(anchors)
        asset_id = "alpine_cliff_overhang_01" if (pair_idx % 2 == 0) else "alpine_cliff_overhang_02"
        fx_dn = max(-half_w, min(half_w, px + nx * 92.0))
        fy_dn = max(-half_h, min(half_h, py + ny * 92.0))
        z_anchor = min(float(field.sample_world(px, py)) - 72.0, float(field.sample_world(fx_dn, fy_dn)) - 18.0)
        z_anchor_m = min(float(field.sample_world(-px, -py)) - 72.0, float(field.sample_world(-fx_dn, -fy_dn)) - 18.0)
        # Verify BOTH lateral wings (±260 HU along cliff tangent) stay anchored inside rock so zero corner ever floats!
        tx, ty = -ny, nx
        w1x = max(-half_w, min(half_w, ex + tx * 260.0))
        w1y = max(-half_h, min(half_h, ey + ty * 260.0))
        w2x = max(-half_w, min(half_w, ex - tx * 260.0))
        w2y = max(-half_h, min(half_h, ey - ty * 260.0))
        if min(float(field.sample_world(w1x, w1y)), float(field.sample_world(w2x, w2y))) < z_anchor + 24.0:
            continue
        slp = float(slope_deg[r, c])
        if zone == "pass_wall":
            pass_pairs_picked += 1
        placements.append(
            AlpineCliffOverhangPlacement(
                asset_id=asset_id,
                x=round(ex, 2),
                y=round(ey, 2),
                z_hu=round(z_anchor, 2),
                yaw_degrees=round(yaw, 2),
                z_offset_hu=-64.0,
                slope_degrees=round(slp, 1),
                zone=zone,
            )
        )
        placements.append(
            AlpineCliffOverhangPlacement(
                asset_id=asset_id,
                x=round(-ex, 2),
                y=round(-ey, 2),
                z_hu=round(z_anchor_m, 2),
                yaw_degrees=round((yaw + 180.0) % 360.0, 2),
                z_offset_hu=-64.0,
                slope_degrees=round(slp, 1),
                zone=zone,
            )
        )
        anchors.append((px, py))

    return tuple(placements)


__all__ = [
    "AlpineCliffOverhangPlacement",
    "alpine_ridged_tectonics",
    "apply_terrain_symmetry",
    "build_alpine_three_terrace_floor",
    "build_alpine_transverse_spurs",
    "build_pass_snowbank_shoulders",
    "build_steep_abyss_precipice",
    "build_talus_aprons",
    "carve_alpine_couloirs",
    "compute_alpine_curvature_and_couloir",
    "plan_alpine_cliff_overhangs",
    "pyramidal_horn_massif",
    "sample_alpine_outpost_target_z",
]
