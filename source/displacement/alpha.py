"""Deterministic displacement-alpha sampling from a 0..1 world mask.

An alpha mask is an ordinary :class:`HeightField` whose values are blend
weights in ``[0, 1]`` on the same world rectangle as the exported terrain
(for example the combined Graph-to-Road shaping mask).  Sampling reuses the
tested bilinear ``HeightField.sample_world`` at the exact export sample
coordinates, so alpha edges follow the same world positions as the terrain
heights and adjacent tiles agree on shared vertices by construction.
"""

from __future__ import annotations

import math

import numpy as np

from core.terrain.heightfield import GridSampling, HeightField
from core.terrain.canyon import distance_to_routes
from core.layout import EndpointKind, Point2D, Route
from core.terrain.noise import smooth_value_noise
from core.texture_paint import TexturePaintStroke, apply_texture_paint_strokes

from ..errors import SourceExportError


PATH_JITTER_WAVELENGTH_HU = 700.0


def _isclose(first: float, second: float) -> bool:
    return abs(float(first) - float(second)) <= 1e-9


def validate_alpha_mask(mask: HeightField, heightfield: HeightField) -> HeightField:
    """Reject masks that do not cover exactly the exported terrain."""

    if not isinstance(mask, HeightField):
        raise SourceExportError("invalid_alpha_mask", "expected a HeightField blend mask", "alpha_mask")
    if not _isclose(mask.world_width_hu, heightfield.world_width_hu) or not _isclose(
        mask.world_height_hu, heightfield.world_height_hu
    ):
        raise SourceExportError(
            "alpha_mask_dimension_mismatch",
            "alpha mask world dimensions must equal the exported HeightField dimensions",
            "alpha_mask",
        )
    values = np.asarray(mask.values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise SourceExportError("invalid_alpha_mask", "alpha mask must contain only finite values", "alpha_mask")
    if values.min() < 0.0 or values.max() > 1.0:
        raise SourceExportError("invalid_alpha_mask", "alpha mask values must lie in [0, 1]", "alpha_mask")
    return mask


def sample_alpha_tile(
    mask: HeightField,
    sample_xs: np.ndarray,
    sample_ys: np.ndarray,
) -> np.ndarray:
    """Sample the mask at explicit world coordinates, quantized to 0..255 ints."""

    values = mask.sample_world_grid(sample_xs, sample_ys)
    quantized = np.rint(np.clip(values, 0.0, 1.0) * 255.0).astype(np.int64)
    quantized.setflags(write=False)
    return quantized


__all__ = [
    "alpine_curvature_snow_alpha_mask",
    "altitude_alpha_mask",
    "apply_texture_paint_to_fields",
    "base_apron_alpha_mask",
    "beach_sand_alpha_mask",
    "building_foundation_apron_alpha_mask",
    "combine_alpha_masks",
    "mountain_fortress_pass_road_mask",
    "patch_alpha_mask",
    "route_alpha_mask",
    "sample_alpha_tile",
    "shoreline_alpha_mask",
    "slope_alpha_mask",
    "validate_alpha_mask",
]


def _smoothstep_01(x: np.ndarray) -> np.ndarray:
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _resample_mask_values(mask: HeightField, rows: int, cols: int) -> np.ndarray:
    arr = np.asarray(mask.values, dtype=np.float64)
    if mask.grid_height == rows and mask.grid_width == cols:
        return arr
    gx = np.linspace(0.0, float(mask.grid_width - 1), cols, dtype=np.float64)
    gy = np.linspace(0.0, float(mask.grid_height - 1), rows, dtype=np.float64)
    x0 = np.minimum(np.floor(gx).astype(np.intp), max(0, mask.grid_width - 2))
    y0 = np.minimum(np.floor(gy).astype(np.intp), max(0, mask.grid_height - 2))
    tx = gx - x0
    ty = gy - y0
    horiz = arr[:, x0] * (1.0 - tx) + arr[:, x0 + 1] * tx
    return horiz[y0, :] * (1.0 - ty[:, None]) + horiz[y0 + 1, :] * ty[:, None]


def mountain_fortress_pass_road_mask(
    heightfield: HeightField,
    *,
    base_points: tuple[Point2D, ...] = (),
    routes: tuple[Route, ...] = (),
    endpoint_points: dict[tuple[EndpointKind, str], Point2D] | None = None,
    relief_scale_hu: float = 1920.0,
    core_width_hu: float = 480.0,
    fade_width_hu: float = 144.0,
    jitter_hu: float = 18.0,
    seed: int = 0,
    geology_profile: str = "default",
) -> HeightField:
    """Build a smooth, bead-free dark mountain-pass road mask for ``Mountain Fortress``.

    Traces all pass corridors (5-chamber complex or 4-tier organic alpine network), hangar entry
    aprons, and any user-defined routes while suppressing dark road tint inside viaduct abyss gorges.
    """

    from core.terrain.mountain_fortress_v3_layout import (
        four_tier_road_gorge_distance,
        is_four_tier_alpine_profile,
        plan_four_tier_alpine_layout,
    )

    is_four_tier = is_four_tier_alpine_profile(geology_profile)
    if is_four_tier:
        ft_plan = plan_four_tier_alpine_layout(
            heightfield.world_width_hu,
            heightfield.world_height_hu,
            base_points=base_points,
            relief_scale_hu=max(float(relief_scale_hu), 1536.0),
        )
        polylines: list[tuple[tuple[float, float], ...]] = [
            tuple((float(p.x), float(p.y)) for p in pass_pts)
            for pass_pts in ft_plan.all_road_polylines
            if len(pass_pts) >= 2
        ]
        plan = None
    else:
        from core.terrain.mountain_fortress import plan_mountain_fortress_layout

        ft_plan = None
        plan = plan_mountain_fortress_layout(
            heightfield.world_width_hu,
            heightfield.world_height_hu,
            base_points=base_points,
            relief_scale_hu=max(float(relief_scale_hu), 1536.0),
        )
        polylines = []
        for pass_pts in plan.all_road_polylines:
            if len(pass_pts) < 2:
                continue
            pts: list[tuple[float, float]] = [(float(p.x), float(p.y)) for p in pass_pts]
            polylines.append(tuple(pts))

        # Add short dark paved entry aprons from each Bunker Hangar portal (+X) onto the plaza/road.
        for hslot in plan.hangar_slots:
            rad = math.radians(float(hslot.yaw_degrees) % 360.0)
            ca, sa = math.cos(rad), math.sin(rad)
            polylines.append(
                (
                    (float(hslot.x) - 120.0 * ca, float(hslot.y) - 120.0 * sa),
                    (float(hslot.x) + 640.0 * ca, float(hslot.y) + 640.0 * sa),
                )
            )

    pass_mask = route_alpha_mask(
        heightfield,
        (),
        core_width_hu=core_width_hu,
        fade_width_hu=fade_width_hu,
        jitter_hu=jitter_hu,
        seed=seed,
        strength=1.0,
        double_track_wear=0.0,
        explicit_polylines=tuple(polylines),
    )
    vals = np.asarray(pass_mask.values, dtype=np.float64)
    if routes:
        user_mask = route_alpha_mask(
            heightfield,
            routes,
            core_width_hu=max(core_width_hu * 0.92, 420.0),
            fade_width_hu=fade_width_hu,
            endpoint_points=endpoint_points,
            jitter_hu=jitter_hu,
            seed=seed,
            strength=1.0,
            double_track_wear=0.0,
        )
        vals = np.maximum(vals, np.asarray(user_mask.values, dtype=np.float64))

    # Architectural road locks:
    # - Keep dark asphalt crisp & 100% solid inside Avalanche Galleries, Viaduct bridgeheads, and Hangar floors.
    # - Suppress road mask completely inside the open Viaduct Abyss Gorge (|lx| < 465) so chasm cliffs stay bare rock!
    xs = np.linspace(-heightfield.world_width_hu * 0.5, heightfield.world_width_hu * 0.5, heightfield.grid_width)
    ys = np.linspace(-heightfield.world_height_hu * 0.5, heightfield.world_height_hu * 0.5, heightfield.grid_height)
    gx_w, gy_w = np.meshgrid(xs, ys)
    arch_road_lock = np.zeros_like(vals, dtype=np.float64)
    gorge_suppress = np.ones_like(vals, dtype=np.float64)
    if is_four_tier and ft_plan is not None:
        d_gorge = four_tier_road_gorge_distance(gx_w, gy_w, ft_plan.viaduct_gorges)
        g_half = float(ft_plan.viaduct_gorges[0].half_width_hu) if ft_plan.viaduct_gorges else 420.0
        gorge_suppress = _smoothstep_01((d_gorge - g_half * 0.92) / 140.0)
    elif plan is not None:
        for slot in plan.structure_slots:
            rad = math.radians(float(slot.yaw_degrees) % 360.0)
            ca, sa = math.cos(rad), math.sin(rad)
            dx = gx_w - float(slot.x)
            dy = gy_w - float(slot.y)
            lx = dx * ca + dy * sa
            ly = -dx * sa + dy * ca
            if slot.role == "gallery":
                w_g = (1.0 - _smoothstep_01((np.abs(lx) - 440.0) / 80.0)) * (1.0 - _smoothstep_01((np.abs(ly) - 216.0) / 36.0))
                arch_road_lock = np.maximum(arch_road_lock, w_g)
            elif slot.role == "viaduct":
                w_abut = _smoothstep_01((np.abs(lx) - 468.0) / 24.0) * (1.0 - _smoothstep_01((np.abs(lx) - 860.0) / 140.0)) * (
                    1.0 - _smoothstep_01((np.abs(ly) - 224.0) / 48.0)
                )
                arch_road_lock = np.maximum(arch_road_lock, w_abut)
                in_chasm = (1.0 - _smoothstep_01((np.abs(lx) - 456.0) / 18.0)) * (1.0 - _smoothstep_01((np.abs(ly) - 680.0) / 160.0))
                gorge_suppress = np.minimum(gorge_suppress, 1.0 - in_chasm)
            elif slot.role == "hangar":
                w_h = _smoothstep_01((lx + 158.0) / 18.0) * (1.0 - _smoothstep_01((lx - 460.0) / 180.0)) * (
                    1.0 - _smoothstep_01((np.abs(ly) - 210.0) / 56.0)
                )
                arch_road_lock = np.maximum(arch_road_lock, w_h)

    vals = np.maximum(vals, arch_road_lock) * gorge_suppress

    # Gate strictly to drivable pass floors (<= 26°) and above abyss so cliff faces stay pure alpine slate.
    z = np.asarray(heightfield.values, dtype=np.float64)
    gy, gx = np.gradient(
        z,
        heightfield.world_height_hu / max(heightfield.grid_height - 1, 1),
        heightfield.world_width_hu / max(heightfield.grid_width - 1, 1),
    )
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    z_floor_gate = 160.0 if is_four_tier else 420.0
    drivable_gate = _smoothstep_01((27.0 - slope_deg) / 7.0) * _smoothstep_01((z - z_floor_gate) / 140.0)
    # Lock carriageway core & architectural interiors to exact 1.0 so $blendmodulatetexture never bleeds snow onto tarmac!
    road = np.clip(np.maximum(vals * drivable_gate, arch_road_lock * gorge_suppress), 0.0, 1.0)
    road = np.where((road >= 0.62) | (arch_road_lock * gorge_suppress >= 0.45), 1.0, road)
    return HeightField(road, heightfield.world_width_hu, heightfield.world_height_hu)


def alpine_curvature_snow_alpha_mask(
    heightfield: HeightField,
    *,
    strength: float,
    wind_lee_strength: float = 0.35,
    slope_threshold_degrees: float = 24.0,
    steep_rock_degrees: float = 38.0,
    wind_azimuth_deg: float = 315.0,
    seed: int = 0,
    road_clear_mask: HeightField | None = None,
) -> HeightField:
    """Compute physically-grounded alpine granite (1) vs. snow (0) blend weights.

    Shared 1:1 by VMF/BSP displacement export, 2D top-down appearance, and 3D OpenGL preview:
    - Convex arête ridges, horn crests, and steep rock faces (``> 38°``) stay bare dark alpine granite (``-> 1.0``).
    - Concave couloirs, avalanche gullies, talus hollows, and summit saddles accumulate bright snow (``-> 0.0``).
    - Wind-lee slopes hold deeper snow drifts while exposed windward faces scour cleanly to rock.
    - Flat/gentle summit plateau decks remain crisp snow without blotchy "cow-spot" noise.
    - Deep outer abyss slopes/floors (when present below the summit plateau) read as dark alpine bedrock
      streaked with incised couloir snow veins.
    """

    from core.terrain.alpine_geology import compute_alpine_curvature_and_couloir

    weight = float(np.clip(strength, 0.0, 1.0))
    values = np.asarray(heightfield.values, dtype=np.float64)
    if weight <= 0.0:
        return HeightField(np.zeros_like(values), heightfield.world_width_hu, heightfield.world_height_hu)

    spacing_x = heightfield.world_width_hu / max(heightfield.grid_width - 1, 1)
    spacing_y = heightfield.world_height_hu / max(heightfield.grid_height - 1, 1)
    gy, gx = np.gradient(values, spacing_y, spacing_x)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    concavity_01, couloir_01, wind_lee_01, convexity_hu = compute_alpine_curvature_and_couloir(
        values,
        heightfield.world_width_hu,
        heightfield.world_height_hu,
        wind_azimuth_deg=wind_azimuth_deg,
    )

    convex_01 = np.clip((0.50 - concavity_01) * 2.0, 0.0, 1.0)
    concave_01 = np.clip((concavity_01 - 0.50) * 2.0, 0.0, 1.0)
    lee_w = float(np.clip(wind_lee_strength, 0.0, 1.0))

    # Subtle crisp rock-edge micro-fracture ONLY on sloped transition flanks (> 20 deg) — NEVER on flat snow!
    s = int(seed or 0)
    fine = smooth_value_noise(
        s, 313, heightfield.world_width_hu, heightfield.world_height_hu,
        heightfield.grid_width, heightfield.grid_height, 520.0,
    )
    fine_sym = 0.5 * (fine + fine[::-1, ::-1])
    flank_micro_gate = _smoothstep_01((slope_deg - 20.0) / 10.0) * _smoothstep_01((52.0 - slope_deg) / 14.0)
    micro_deg = (2.0 * fine_sym - 1.0) * 3.0 * flank_micro_gate

    # Effective alpine snow-stability angle:
    # - Convex arêtes & crests scour snow early (+24°), exposing razor-sharp dark alpine spines.
    # - Incised couloirs & concave hollows retain deep snow veins (-26° couloir, -14° concavity).
    # - Wind-lee faces retain deeper snow drifts (+7°), windward faces scour earlier (-7°).
    lee_shift_deg = (wind_lee_01 - 0.5) * 14.0 * lee_w * _smoothstep_01((slope_deg - 10.0) / 10.0)
    eff_slope = (
        slope_deg
        - lee_shift_deg
        + (24.0 * np.power(convex_01, 0.85) - 14.0 * concave_01 - 26.0 * couloir_01) * weight
        + micro_deg
    )

    start = float(np.clip(slope_threshold_degrees, 10.0, 42.0))
    steep = max(start + 6.0, float(steep_rock_degrees))
    rock = _smoothstep_01((eff_slope - start) / max(steep - start, 4.0))

    # Hard steep-wall alpine granite rule (> 38°): sheer faces stay bare dark granite except inside deep couloirs.
    steep_rock_floor = _smoothstep_01((slope_deg - (steep - 2.0)) / 7.0)
    couloir_cut = 0.86 * couloir_01 * weight * (1.0 - _smoothstep_01((slope_deg - 50.0) / 10.0))
    rock = np.maximum(rock, steep_rock_floor * (1.0 - couloir_cut))
    # Sheer vertical precipices (> 54°) remain >= 0.92 rock so snow never hangs vertically.
    sheer_wall = _smoothstep_01((slope_deg - 52.0) / 8.0)
    rock = np.maximum(rock, 0.94 * sheer_wall)

    # High-altitude alpine summit firn & glacier-couloir snow retention above Z > 1750 HU:
    # keeps sharp convex arête spines dark bare slate while clinging gleaming snow tongues
    # into high summit chutes & leeward shoulders (matching the Cycles Matterhorn silhouette!).
    if float(values.max()) > 2200.0:
        summit_band = _smoothstep_01((values - 1720.0) / 720.0)
        non_spine = 1.0 - _smoothstep_01((convexity_hu - 6.0) / 18.0)
        firn_slope = 1.0 - _smoothstep_01((slope_deg - 46.0) / 11.0)
        firn_snow = summit_band * non_spine * firn_slope * np.clip(0.35 + 0.65 * np.maximum(couloir_01, wind_lee_01), 0.0, 1.0)
        rock = rock * (1.0 - 0.72 * weight * firn_snow)

    # Sharp convex ridge crests & rock parapets (> +12 HU local convexity) emerge cleanly as dark granite outcrops
    # while flat/gentle snow plateaus (< 15° & non-convex) remain spotless snow (zero cow-spots!).
    crest_rock = _smoothstep_01((convexity_hu - 12.0) / 22.0) * _smoothstep_01((slope_deg - 8.0) / 9.0)
    rock = np.maximum(rock, 0.96 * weight * crest_rock)

    # Deep outer abyss escarpments & floor: dark fractured granite with bright snow couloir veins & leeward ledges.
    if float(values.min()) < -400.0 and float(values.max()) > 600.0:
        abyss_depth = _smoothstep_01((420.0 - values) / 560.0)
        abyss_snow_vein = (0.76 * couloir_01 + 0.24 * concave_01 * wind_lee_01) * weight * (1.0 - sheer_wall)
        abyss_rock = abyss_depth * np.clip(0.97 - abyss_snow_vein, 0.14, 0.98)
        rock = np.maximum(rock, abyss_rock)

    # Guarantee spotless snow inside flat concave saddles & summit plateau floors (< 14° & non-convex & above abyss).
    flat_plateau = (
        (1.0 - _smoothstep_01((slope_deg - 12.0) / 6.0))
        * (1.0 - _smoothstep_01((convexity_hu - 10.0) / 14.0))
        * (_smoothstep_01((values - 320.0) / 200.0) if float(values.min()) < -400.0 else 1.0)
    )
    rock = rock * (1.0 - 0.96 * weight * flat_plateau)
    if road_clear_mask is not None:
        # Road snow/rock clearance (fixes Rinnen-Schnee-Bug): cleared pass roads keep alpha_main == 0
        # so neither concavity snow nor rock-protection ever buries or blocks the dark cleared roadway.
        rc = np.clip(_resample_mask_values(road_clear_mask, values.shape[0], values.shape[1]), 0.0, 1.0)
        road_suppress = _smoothstep_01((rc - 0.04) / 0.28) * _smoothstep_01((28.0 - slope_deg) / 6.0)
        rock = rock * (1.0 - road_suppress)
    return HeightField(np.clip(rock, 0.0, 1.0), heightfield.world_width_hu, heightfield.world_height_hu)


def altitude_alpha_mask(
    heightfield: HeightField,
    *,
    strength: float,
    start_fraction: float = 0.55,
    road_clear_mask: HeightField | None = None,
) -> HeightField:
    """Return a 0..1 blend mask that smoothly emphasizes high ridges/peaks (altitude layering)."""

    weight = float(np.clip(strength, 0.0, 1.0))
    values = np.asarray(heightfield.values, dtype=np.float64)
    if weight <= 0.0:
        return HeightField(np.zeros_like(values), heightfield.world_width_hu, heightfield.world_height_hu)
    low = float(values.min())
    high = float(values.max())
    span = high - low
    if span < 1.0:
        return HeightField(np.zeros_like(values), heightfield.world_width_hu, heightfield.world_height_hu)
    norm = (values - low) / span
    t = np.clip((norm - float(start_fraction)) / max(1.0 - float(start_fraction), 1e-6), 0.0, 1.0)
    mask = weight * t * t * (3.0 - 2.0 * t)
    if road_clear_mask is not None:
        rc = np.clip(_resample_mask_values(road_clear_mask, values.shape[0], values.shape[1]), 0.0, 1.0)
        mask = mask * (1.0 - _smoothstep_01((rc - 0.04) / 0.28))
    return HeightField(mask, heightfield.world_width_hu, heightfield.world_height_hu)


def slope_alpha_mask(
    heightfield: HeightField,
    *,
    start_degrees: float,
    full_degrees: float,
    seed: int | None = None,
    fractal_noise_strength: float = 0.0,
) -> HeightField:
    """Return a 0..1 blend mask that rises with terrain slope, optionally modulated by multi-scale fBm.

    Slope is measured on the core raster with central differences
    (``numpy.gradient``) in World HU, so it describes the same heights that
    are exported.  When ``fractal_noise_strength > 0`` (e.g. ``1.0``), 3-octave
    point-symmetric fractal noise breaks up straight horizontal cliff-contour lines
    and adds natural rocky/mossy variation while keeping steep rock (``>= 32 deg``)
    above ``0.52`` so detail grass sprites never spawn sideways on cliffs.
    """

    start = float(start_degrees)
    full = float(full_degrees)
    if not (np.isfinite(start) and np.isfinite(full) and 0.0 <= start < full <= 90.0):
        raise SourceExportError(
            "invalid_slope_blend", "thresholds must satisfy 0 <= start < full <= 90", "slope_blend_degrees"
        )
    values = np.asarray(heightfield.values, dtype=np.float64)
    spacing_x = heightfield.world_width_hu / max(heightfield.grid_width - 1, 1)
    spacing_y = heightfield.world_height_hu / max(heightfield.grid_height - 1, 1)
    gradient_y, gradient_x = np.gradient(values, spacing_y, spacing_x)
    slope_degrees = np.degrees(np.arctan(np.hypot(gradient_x, gradient_y)))
    strength = float(np.clip(fractal_noise_strength, 0.0, 1.5))
    if strength > 0.0:
        # Bridge single-vertex horizontal walkability stair notches on steep diagonal cliffs
        # so isolated 1-cell ledges surrounded by >= 4 steep cliff neighbors stay rocky instead
        # of sprouting sawtooth green triangles mid-cliff. Wide plateaus & floors stay untouched.
        if slope_degrees.shape[0] >= 3 and slope_degrees.shape[1] >= 3:
            p_s = np.pad(slope_degrees, 1, mode="edge")
            nb_stack = np.stack(
                (
                    p_s[:-2, :-2],
                    p_s[:-2, 1:-1],
                    p_s[:-2, 2:],
                    p_s[1:-1, :-2],
                    p_s[1:-1, 2:],
                    p_s[2:, :-2],
                    p_s[2:, 1:-1],
                    p_s[2:, 2:],
                ),
                axis=0,
            )
            steep_nb_count = np.sum(nb_stack >= 30.0, axis=0)
            top4_mean = np.mean(np.partition(nb_stack, 4, axis=0)[4:], axis=0)
            notch_mask = (steep_nb_count >= 4) & (top4_mean >= 32.0)
            slope_degrees = np.where(notch_mask, np.maximum(slope_degrees, 0.78 * top4_mean), slope_degrees)
        s = int(seed or 0)
        cols, rows = heightfield.grid_width, heightfield.grid_height
        fbm = np.zeros((rows, cols), dtype=np.float64)
        for octave, (wavelength, share) in enumerate(((1900.0, 0.46), (780.0, 0.30), (320.0, 0.24))):
            n = smooth_value_noise(
                s, 211 + octave * 7, heightfield.world_width_hu, heightfield.world_height_hu, cols, rows, wavelength
            )
            fbm += share * (0.5 * (n + n[::-1, ::-1]))
        # Oblique rotated geological strata & scree streaks break orthogonal grid banding on long walls.
        xs = np.linspace(-heightfield.world_width_hu / 2.0, heightfield.world_width_hu / 2.0, cols)
        ys = np.linspace(-heightfield.world_height_hu / 2.0, heightfield.world_height_hu / 2.0, rows)
        gx_w, gy_w = np.meshgrid(xs, ys)
        u_ob = gx_w * 0.8746 + gy_w * 0.4848   # +29 deg
        v_ob = -gx_w * 0.4067 + gy_w * 0.9135  # -24 deg
        chutes = 0.55 * np.cos(u_ob * 0.0024 + np.cos(v_ob * 0.00095) * 1.6) + 0.45 * np.cos(v_ob * 0.0031 - np.cos(u_ob * 0.0011) * 1.4)
        signed_fbm = np.clip((2.0 * fbm - 1.0) * 0.82 + chutes * 0.28, -1.0, 1.0)
        # Shift the grass->rock transition organically across ledges/gullies (±7.2 deg),
        # fading cleanly on gentle valley floors/vista passes so pure grass stays grass.
        slope_gate = np.clip((slope_degrees - max(start - 6.0, 8.0)) / 8.0, 0.0, 1.0)
        slope_gate = slope_gate * slope_gate * (3.0 - 2.0 * slope_gate)
        eff_slope = slope_degrees + signed_fbm * (7.2 * strength) * slope_gate
        t = np.clip((eff_slope - start) / (full - start), 0.0, 1.0)
        weights = t * t * (3.0 - 2.0 * t)
        # Multi-scale mid-cliff earthy/mossy & scree breakup on 22..62 deg flanks without dropping below 0.52 on cliffs.
        mid_cliff = np.clip((slope_degrees - 22.0) / 14.0, 0.0, 1.0) * np.clip((64.0 - slope_degrees) / 22.0, 0.0, 1.0)
        weights = weights + signed_fbm * (0.19 * strength) * mid_cliff
        weights = np.where(slope_degrees >= 32.0, np.maximum(weights, np.minimum(t, 0.52)), weights)
        weights = np.clip(weights, 0.0, 1.0)
    else:
        weights = np.clip((slope_degrees - start) / (full - start), 0.0, 1.0)
    return HeightField(weights, heightfield.world_width_hu, heightfield.world_height_hu)


def combine_alpha_masks(first: HeightField, second: HeightField) -> HeightField:
    """Per-node maximum of two masks on ``first``'s raster.

    ``second`` is sampled bilinearly at ``first``'s node coordinates, so the
    masks may use different raster sizes but must cover the same rectangle.
    """

    validate_alpha_mask(second, first)
    first_values = np.asarray(first.values, dtype=np.float64)
    second_values = np.asarray(second.values, dtype=np.float64)
    if first.grid_width == second.grid_width and first.grid_height == second.grid_height:
        resampled = second_values
    else:
        gx = np.linspace(0.0, float(second.grid_width - 1), first.grid_width, dtype=np.float64)
        gy = np.linspace(0.0, float(second.grid_height - 1), first.grid_height, dtype=np.float64)
        x0 = np.minimum(np.floor(gx).astype(np.intp), second.grid_width - 2)
        y0 = np.minimum(np.floor(gy).astype(np.intp), second.grid_height - 2)
        tx = gx - x0
        ty = gy - y0
        horiz = second_values[:, x0] * (1.0 - tx) + second_values[:, x0 + 1] * tx
        resampled = horiz[y0, :] * (1.0 - ty[:, None]) + horiz[y0 + 1, :] * ty[:, None]
    combined = np.maximum(first_values, resampled)
    return HeightField(np.clip(combined, 0.0, 1.0), first.world_width_hu, first.world_height_hu)


GROUND_PATCH_WAVELENGTHS_HU = ((2100.0, 0.52), (820.0, 0.30), (340.0, 0.18))


def patch_alpha_mask(heightfield: HeightField, *, strength: float, seed: int) -> HeightField:
    """Seeded multi-scale fractal ground patches with blend weights up to ``strength`` (D-125)."""

    total = np.zeros((heightfield.grid_height, heightfield.grid_width), dtype=np.float64)
    for octave, (wavelength, share) in enumerate(GROUND_PATCH_WAVELENGTHS_HU):
        n = smooth_value_noise(
            seed, 101 + octave, heightfield.world_width_hu, heightfield.world_height_hu,
            heightfield.grid_width, heightfield.grid_height, wavelength,
        )
        total += share * (0.5 * (n + n[::-1, ::-1]))
    t = np.clip((total - 0.52) / 0.24, 0.0, 1.0)
    values = float(np.clip(strength, 0.0, 1.0)) * t * t * (3.0 - 2.0 * t)
    return HeightField(values, heightfield.world_width_hu, heightfield.world_height_hu)


def route_alpha_mask(
    heightfield: HeightField, routes: tuple[Route, ...], *,
    core_width_hu: float, fade_width_hu: float,
    endpoint_points: dict[tuple[EndpointKind, str], Point2D] | None = None,
    jitter_hu: float = 0.0, seed: int = 0, strength: float = 1.0,
    double_track_wear: float = 0.0,
    meander_hu: float = 0.0,
    explicit_polylines: tuple[tuple[tuple[float, float], ...], ...] | None = None,
) -> HeightField:
    """Make an organic earth/gravel mask along explicit routes and endpoint connectors.

    Widths describe the visual stripe and one-sided fade, not walkability or
    vehicle clearance. Intersections use the union; heights are untouched.
    ``jitter_hu`` frays the road edges with multi-scale fractal noise (D-124),
    ``meander_hu`` gently bends long straight segments inside their drivable corridor
    (pinned to 0 at endpoints and strictly clamped for narrow 256 HU paths), and
    ``double_track_wear`` (> 0) modulates a realistic two-rut vehicle wear profile
    with organic longitudinal width breathing and soft feathered shoulders.
    When ``explicit_polylines`` is supplied (e.g. ``track_polylines(...)``), distances
    follow those exact polylines (meandered identically with ``meander_hu``) so a
    displacement dirt bed stays 1:1 locked to ``info_overlay`` tracks.
    """
    core_width = float(core_width_hu)
    fade_width = float(fade_width_hu)
    if not np.isfinite(core_width) or not np.isfinite(fade_width) or core_width <= 0 or fade_width <= 0:
        raise SourceExportError("invalid_route_blend", "route core and fade widths must be finite and positive", "route_blend")
    sampling = GridSampling(grid_width=heightfield.grid_width, grid_height=heightfield.grid_height)
    effective_routes = routes
    use_endpoint_connectors = endpoint_points
    if explicit_polylines is not None:
        from core.layout import Route as _Route, RouteType as _RouteType
        from core.track_geometry import meander_polyline

        synthetic: list[Route] = []
        amp = max(0.0, float(meander_hu))
        for idx, raw_line in enumerate(explicit_polylines):
            if len(raw_line) < 2:
                continue
            pts_xy = meander_polyline(raw_line, amplitude_hu=amp, seed=int(seed)) if amp > 0.0 else raw_line
            if len(pts_xy) < 2:
                continue
            synthetic.append(
                _Route(
                    route_id=f"_track_{idx}",
                    route_type=_RouteType.MAIN,
                    points=tuple(Point2D(float(x), float(y)) for x, y in pts_xy),
                    width_hu=max(256.0, core_width),
                )
            )
        effective_routes = tuple(synthetic)
        use_endpoint_connectors = None
    elif float(meander_hu) > 0.0 and routes:
        from dataclasses import replace as _dc_replace
        from core.track_geometry import meander_polyline

        curved: list[Route] = []
        for route in routes:
            pts = list(route.points)
            if endpoint_points is not None:
                if route.start_endpoint is not None:
                    ep = endpoint_points.get((route.start_endpoint.kind, route.start_endpoint.node_id))
                    if ep is not None and math.hypot(ep.x - pts[0].x, ep.y - pts[0].y) > 1e-3:
                        pts.insert(0, ep)
                if route.end_endpoint is not None:
                    ep = endpoint_points.get((route.end_endpoint.kind, route.end_endpoint.node_id))
                    if ep is not None and math.hypot(ep.x - pts[-1].x, ep.y - pts[-1].y) > 1e-3:
                        pts.append(ep)
            # Clamp meander strictly inside each route's carved drivable corridor (safe for 256 HU paths).
            route_amp = min(float(meander_hu), max(0.0, float(route.width_hu) * 0.20))
            bent = meander_polyline(
                tuple((float(p.x), float(p.y)) for p in pts),
                amplitude_hu=route_amp,
                seed=int(seed),
            )
            curved.append(_dc_replace(route, points=tuple(Point2D(x, y) for x, y in bent)))
        effective_routes = tuple(curved)
        use_endpoint_connectors = None
    raw_distance = distance_to_routes(
        effective_routes, heightfield.world_width_hu, heightfield.world_height_hu, sampling,
        use_endpoint_connectors,
    )
    distance = raw_distance
    cols, rows = sampling.grid_width, sampling.grid_height
    fray_noise = None
    long_wear = None
    if jitter_hu > 0.0:
        n_broad = smooth_value_noise(seed, 97, heightfield.world_width_hu, heightfield.world_height_hu, cols, rows, 960.0)
        n_mid = smooth_value_noise(seed, 103, heightfield.world_width_hu, heightfield.world_height_hu, cols, rows, 420.0)
        n_fine = smooth_value_noise(seed, 109, heightfield.world_width_hu, heightfield.world_height_hu, cols, rows, 200.0)
        fray_noise = (
            0.50 * (0.5 * (n_broad + n_broad[::-1, ::-1]))
            + 0.30 * (0.5 * (n_mid + n_mid[::-1, ::-1]))
            + 0.20 * (0.5 * (n_fine + n_fine[::-1, ::-1]))
        )
        distance = raw_distance + (2.0 * fray_noise - 1.0) * float(jitter_hu)

    wear = float(np.clip(double_track_wear, 0.0, 1.0))
    if wear > 0.0:
        n_long = smooth_value_noise(seed, 113, heightfield.world_width_hu, heightfield.world_height_hu, cols, rows, 1450.0)
        long_wear = 0.5 * (n_long + n_long[::-1, ::-1])
        # Natural longitudinal width breathing (±22%) breaks ruler-constant highway width.
        eff_core = core_width * (1.0 + wear * (2.0 * long_wear - 1.0) * 0.24)
        eff_fade = fade_width * (0.85 + 0.35 * long_wear)
    else:
        eff_core = core_width
        eff_fade = fade_width

    t = np.clip((distance - eff_core / 2.0) / eff_fade, 0.0, 1.0)
    envelope = 1.0 - t * t * (3.0 - 2.0 * t)
    peak = float(np.clip(strength, 0.0, 1.0))

    if wear > 0.0:
        if fray_noise is None:
            n_mid = smooth_value_noise(seed, 103, heightfield.world_width_hu, heightfield.world_height_hu, cols, rows, 520.0)
            fray_noise = 0.5 * (n_mid + n_mid[::-1, ::-1])
        assert long_wear is not None
        # Double-track wheel ruts centered at ±0.35 * core_width with a noticeably grassier center crown.
        rut_center = max(core_width * 0.35, 36.0)
        rut_sigma = max(core_width * 0.24, 28.0)
        rut_profile = np.exp(-0.5 * ((raw_distance - rut_center) / rut_sigma) ** 2)
        center_median = np.exp(-0.5 * (raw_distance / max(core_width * 0.22, 24.0)) ** 2)
        # Longitudinal wear breaks uniformity so quiet stretches soften naturally into meadow grass.
        median_grass_dip = wear * center_median * (0.40 + 0.60 * long_wear) * 0.48
        rut_boost = wear * rut_profile * (0.65 + 0.35 * fray_noise) * 0.30
        long_fade = 1.0 - wear * (1.0 - long_wear) * 0.26
        edge_fray = 1.0 - wear * (1.0 - envelope) * (0.52 * (1.0 - fray_noise))
        values = np.clip(envelope * (peak * (1.0 - median_grass_dip + rut_boost)) * long_fade * edge_fray, 0.0, 1.0)
    else:
        values = peak * envelope
    return HeightField(values, heightfield.world_width_hu, heightfield.world_height_hu)


def building_foundation_apron_alpha_mask(
    heightfield: HeightField,
    building_centers: tuple[tuple[float, float, float], ...],
    *,
    peak_strength: float = 0.90,
    fade_extra_hu: float = 320.0,
    seed: int = 0,
) -> HeightField:
    """Soft organic dirt/gravel grounding apron around starter buildings (x, y, half_extent_hu).

    Keeps earth/gravel alpha high directly beneath and around building concrete foundations so
    slab edges blend organically into the base yard with zero grass clipping through corners.
    """

    rows, cols = heightfield.grid_height, heightfield.grid_width
    if not building_centers or peak_strength <= 0.0:
        return HeightField(np.zeros((rows, cols), dtype=np.float64), heightfield.world_width_hu, heightfield.world_height_hu)
    xs = np.linspace(-heightfield.world_width_hu / 2.0, heightfield.world_width_hu / 2.0, cols)
    ys = np.linspace(-heightfield.world_height_hu / 2.0, heightfield.world_height_hu / 2.0, rows)
    grid_x, grid_y = np.meshgrid(xs, ys)
    n_broad = smooth_value_noise(seed, 223, heightfield.world_width_hu, heightfield.world_height_hu, cols, rows, 520.0)
    n_fine = smooth_value_noise(seed, 227, heightfield.world_width_hu, heightfield.world_height_hu, cols, rows, 210.0)
    noise = 0.60 * (0.5 * (n_broad + n_broad[::-1, ::-1])) + 0.40 * (0.5 * (n_fine + n_fine[::-1, ::-1]))

    apron = np.zeros((rows, cols), dtype=np.float64)
    fade = max(float(fade_extra_hu), 96.0)
    for bx, by, half_ext in building_centers:
        r_core = max(float(half_ext), 128.0) + 48.0
        d = np.hypot(grid_x - float(bx), grid_y - float(by))
        local_fade = fade * (0.65 + 0.70 * noise)
        t = np.clip((d - r_core) / local_fade, 0.0, 1.0)
        w = 1.0 - t * t * (3.0 - 2.0 * t)
        apron = np.maximum(apron, w)

    gy, gx = np.gradient(
        np.asarray(heightfield.values, dtype=np.float64),
        heightfield.world_height_hu / max(rows - 1, 1),
        heightfield.world_width_hu / max(cols - 1, 1),
    )
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    flat_gate = np.clip((18.0 - slope_deg) / 6.0, 0.0, 1.0)
    values = np.clip(apron * float(np.clip(peak_strength, 0.0, 1.0)) * (0.86 + 0.14 * noise) * flat_gate, 0.0, 1.0)
    return HeightField(values, heightfield.world_width_hu, heightfield.world_height_hu)


def base_apron_alpha_mask(
    heightfield: HeightField,
    centers: tuple[tuple[float, float], ...],
    *,
    core_radius_hu: float = 950.0,
    outer_radius_hu: float = 1650.0,
    peak_strength: float = 0.82,
    max_slope_degrees: float = 20.0,
    seed: int = 0,
) -> HeightField:
    """Organic worn dirt/gravel apron around base buildings, suppressed on steep walls.

    Produces values >= 0.55 across the core yard so ``%detailtype`` grass sprites stay
    off the heavily trafficked base floor while tapering softly into surrounding grass.
    """
    rows, cols = heightfield.grid_height, heightfield.grid_width
    if not centers or peak_strength <= 0.0:
        return HeightField(np.zeros((rows, cols), dtype=np.float64), heightfield.world_width_hu, heightfield.world_height_hu)
    xs = np.linspace(-heightfield.world_width_hu / 2.0, heightfield.world_width_hu / 2.0, cols)
    ys = np.linspace(-heightfield.world_height_hu / 2.0, heightfield.world_height_hu / 2.0, rows)
    grid_x, grid_y = np.meshgrid(xs, ys)
    from core.terrain.geology import asymmetric_pad_angle_factor, organic_coordinate_warp
    from core.terrain.noise import _rng

    sampling = GridSampling(grid_width=cols, grid_height=rows)
    warp_dx, warp_dy = organic_coordinate_warp(
        seed, heightfield.world_width_hu, heightfield.world_height_hu, sampling,
        symmetry="point", amplitude_hu=min(float(outer_radius_hu) * 0.38, 560.0), stream=163,
    )
    rng_apron = _rng(int(seed), 167)
    phi_a = float(rng_apron.uniform(0.0, math.pi))
    phi_b = float(rng_apron.uniform(0.0, math.pi))

    z_arr = np.asarray(heightfield.values, dtype=np.float64)
    dist = np.full((rows, cols), np.inf, dtype=np.float64)
    elev_diff = np.full((rows, cols), np.inf, dtype=np.float64)
    for cx, cy in centers:
        dx = grid_x - float(cx)
        dy = grid_y - float(cy)
        raw_d = np.hypot(dx, dy)
        # Domain-warped asymmetric organic dirt yard contour strictly inside outer_radius_hu (never circular!).
        ramp = np.clip(raw_d / max(float(core_radius_hu), 256.0), 0.0, 1.0)
        w_d = np.hypot(dx + 0.76 * warp_dx * ramp, dy + 0.76 * warp_dy * ramp)
        pt_phase = math.sin(abs(float(cx)) * 0.00037 + abs(float(cy)) * 0.00053) * 0.85
        ang_01 = asymmetric_pad_angle_factor(
            dx, dy, Point2D(float(cx), float(cy)), symmetry="point",
            phi_a=phi_a, phi_b=phi_b, pt_phase=pt_phase, is_small_pad=False,
        )
        ang_mod = 0.82 + 0.38 * ang_01
        d = np.where(raw_d <= float(core_radius_hu) * 0.50, raw_d, np.maximum(w_d / ang_mod, raw_d * 0.72))
        ix = int(np.clip(round((float(cx) + heightfield.world_width_hu / 2.0) / max(heightfield.world_width_hu, 1.0) * (cols - 1)), 0, cols - 1))
        iy = int(np.clip(round((float(cy) + heightfield.world_height_hu / 2.0) / max(heightfield.world_height_hu, 1.0) * (rows - 1)), 0, rows - 1))
        base_z = float(z_arr[iy, ix])
        closer = d < dist
        dist = np.where(closer, d, dist)
        elev_diff = np.where(closer, np.abs(z_arr - base_z), elev_diff)
    macro = smooth_value_noise(
        seed, 147, heightfield.world_width_hu, heightfield.world_height_hu, cols, rows, 1650.0
    )
    broad = smooth_value_noise(
        seed, 149, heightfield.world_width_hu, heightfield.world_height_hu, cols, rows, 680.0
    )
    fine = smooth_value_noise(
        seed, 151, heightfield.world_width_hu, heightfield.world_height_hu, cols, rows, 280.0
    )
    raw_noise = 0.45 * macro + 0.35 * broad + 0.20 * fine
    sym_raw = 0.5 * (raw_noise + raw_noise[::-1, ::-1])
    n_std = max(float(np.std(sym_raw)), 0.08)
    sym_signed = np.tanh(((sym_raw - float(np.mean(sym_raw))) / n_std) * 1.05)
    sym_noise = 0.5 + 0.5 * sym_signed
    # Irregular feathered dirt boundary strictly inside outer_radius_hu (no round dark spots, no wall bleed).
    span = max(float(outer_radius_hu) - float(core_radius_hu), 1.0)
    local_core = float(core_radius_hu) * (0.62 + 0.38 * sym_noise)
    local_outer = float(core_radius_hu) + span * (0.35 + 0.65 * sym_noise)
    t = np.clip((dist - local_core) / np.maximum(local_outer - local_core, 128.0), 0.0, 1.0)
    apron = 1.0 - t * t * (3.0 - 2.0 * t)
    # Subtle worn variation inside the yard (never flat uniform paint, stays >= 0.58 in core).
    strength = float(np.clip(peak_strength, 0.0, 1.0)) * (0.76 + 0.24 * sym_noise)
    values = np.clip(apron * strength, 0.0, 1.0)
    # Keep off steep walls so cliffs never turn to dirt.
    gy, gx = np.gradient(
        np.asarray(heightfield.values, dtype=np.float64),
        heightfield.world_height_hu / max(rows - 1, 1),
        heightfield.world_width_hu / max(cols - 1, 1),
    )
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    flat_gate = np.clip((float(max_slope_degrees) - slope_deg) / 6.0, 0.0, 1.0)
    elev_gate = np.clip((90.0 - elev_diff) / 45.0, 0.0, 1.0)
    return HeightField(values * flat_gate * elev_gate, heightfield.world_width_hu, heightfield.world_height_hu)


def shoreline_alpha_mask(
    heightfield: HeightField,
    water_level_hu: float,
    *,
    beach_band_hu: float = 95.0,
    grass_fade_hu: float = 110.0,
    max_slope_degrees: float = 24.0,
    seed: int = 0,
) -> HeightField:
    """Return a 0..1 blend weight transitioning from sand (0) near water to lush grass (1) inland.

    Designed for ``WorldVertexTransition`` materials whose ``$basetexture`` is sand/pebbles
    (e.g. ``johnshandy/world/blendsandpebblesgrass``) and ``$basetexture2`` is grass:
    values stay 0 across beaches and submerged shoals, then rise organically into grass
    above ``water_level_hu + beach_band_hu`` on gentle slopes.
    """

    rows, cols = heightfield.grid_height, heightfield.grid_width
    values = np.asarray(heightfield.values, dtype=np.float64)
    wl = float(water_level_hu)
    noise = smooth_value_noise(
        seed, 173, heightfield.world_width_hu, heightfield.world_height_hu, cols, rows, 900.0
    )
    elev = values - wl + (noise - 0.5) * 42.0
    t = np.clip((elev - float(beach_band_hu)) / max(float(grass_fade_hu), 1.0), 0.0, 1.0)
    grass = t * t * (3.0 - 2.0 * t)
    gy, gx = np.gradient(
        values,
        heightfield.world_height_hu / max(rows - 1, 1),
        heightfield.world_width_hu / max(cols - 1, 1),
    )
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    slope_gate = np.clip((float(max_slope_degrees) - slope_deg) / 8.0, 0.0, 1.0)
    return HeightField(np.clip(grass * slope_gate, 0.0, 1.0), heightfield.world_width_hu, heightfield.world_height_hu)


def beach_sand_alpha_mask(
    heightfield: HeightField,
    water_level_hu: float,
    *,
    sand_band_hu: float = 82.0,
    fade_band_hu: float = 95.0,
    max_slope_degrees: float = 22.0,
    seed: int = 0,
) -> HeightField:
    """Return a 0..1 blend weight that is 1 (sand) underwater & on beaches and fades to 0 (grass) inland.

    Paired with ``terrain_generator/blend_coast_sand_grass_seamless`` (alpha 0 = lush grass,
    alpha 1 = golden sand).  Because the mask drops cleanly to 0 before steep inland cliffs,
    every tile transition into ``blend_coast_rock_grass_seamless`` (alpha 0 = identical grass)
    is 100% seamless with zero hard tile edges.
    """

    rows, cols = heightfield.grid_height, heightfield.grid_width
    values = np.asarray(heightfield.values, dtype=np.float64)
    wl = float(water_level_hu)
    noise = smooth_value_noise(
        seed, 179, heightfield.world_width_hu, heightfield.world_height_hu, cols, rows, 850.0
    )
    elev = values - wl + (noise - 0.5) * 38.0
    t = np.clip((elev - float(sand_band_hu)) / max(float(fade_band_hu), 1.0), 0.0, 1.0)
    sand = 1.0 - t * t * (3.0 - 2.0 * t)
    gy, gx = np.gradient(
        values,
        heightfield.world_height_hu / max(rows - 1, 1),
        heightfield.world_width_hu / max(cols - 1, 1),
    )
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    # Keep steep coastal cliffs rocky (0 -> grass/rock) while submerged seabed & gentle beaches stay pure sand.
    submerged = values <= wl + 12.0
    slope_gate = np.where(submerged, 1.0, np.clip((float(max_slope_degrees) - slope_deg) / 7.0, 0.0, 1.0))
    return HeightField(np.clip(sand * slope_gate, 0.0, 1.0), heightfield.world_width_hu, heightfield.world_height_hu)


def apply_texture_paint_to_fields(
    heightfield: HeightField,
    alpha_mask: HeightField | None,
    path_mask: HeightField | None,
    path_alpha_mask: HeightField | None,
    strokes: tuple[TexturePaintStroke, ...],
) -> tuple[HeightField, HeightField | None, HeightField | None]:
    """Apply non-destructive ``TexturePaintStroke`` edits on ``heightfield``'s exact raster."""

    rows, cols = heightfield.grid_height, heightfield.grid_width
    w_hu, h_hu = heightfield.world_width_hu, heightfield.world_height_hu
    if not strokes:
        base_hf = (
            alpha_mask
            if alpha_mask is not None
            else HeightField(np.zeros((rows, cols), dtype=np.float64), w_hu, h_hu)
        )
        return base_hf, path_mask, path_alpha_mask

    def _to_grid(mask: HeightField | None) -> np.ndarray | None:
        if mask is None:
            return None
        arr = np.asarray(mask.values, dtype=np.float64)
        if mask.grid_width == cols and mask.grid_height == rows:
            return arr
        gx = np.linspace(0.0, float(mask.grid_width - 1), cols, dtype=np.float64)
        gy = np.linspace(0.0, float(mask.grid_height - 1), rows, dtype=np.float64)
        x0 = np.minimum(np.floor(gx).astype(np.intp), max(0, mask.grid_width - 2))
        y0 = np.minimum(np.floor(gy).astype(np.intp), max(0, mask.grid_height - 2))
        tx = gx - x0
        ty = gy - y0
        horiz = arr[:, x0] * (1.0 - tx) + arr[:, x0 + 1] * tx
        return horiz[y0, :] * (1.0 - ty[:, None]) + horiz[y0 + 1, :] * ty[:, None]

    base_alpha = _to_grid(alpha_mask)
    if base_alpha is None:
        base_alpha = np.zeros((rows, cols), dtype=np.float64)
    base_path = _to_grid(path_mask)
    base_path_alpha = _to_grid(path_alpha_mask) if path_alpha_mask is not None else base_path

    out_alpha, out_path, out_path_alpha, _has_path = apply_texture_paint_strokes(
        base_alpha,
        base_path,
        base_path_alpha,
        w_hu,
        h_hu,
        strokes,
    )
    return (
        HeightField(out_alpha, w_hu, h_hu),
        HeightField(out_path, w_hu, h_hu) if out_path is not None else None,
        HeightField(out_path_alpha, w_hu, h_hu) if out_path_alpha is not None else None,
    )
