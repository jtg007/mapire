"""6th V2 procedural landscape archetype: ``Mountain Fortress`` (5-chamber summit complex).

``AP-HighEnd 4`` transforms ``Mountain Fortress`` into a 180-degree symmetric **5-Chamber Summit
Complex (3 Lanes + 2 Cross-Cuts)** on a native ``257×257`` (``power=3``, ``96 HU``/vertex on 24k)
heightfield, precision-fitted to the 4-piece Cycles-baked alpine fortress architecture kit:
- **Central Summit Citadel (``Z = +960 HU``)**: open-sky blasted fortress courtyard between the
  staggered **North Arête** and **South Arête** (massive concave pyramidal alpine peaks providing
  deep ``4×4`` buried ``tools/toolsnodraw`` VVIS separation between lanes), hosting 2 contested
  Resource Nodes, ``+192 HU`` infantry cliff ledges, 2 Citadel Bunker Hangars, and 2 diagonal
  rock-notch **Cross-Connectors (Fels-Scharten)**.
- **Abyss Viaduct & Avalanche Gallery Cornice Lane (``Z = +920 HU``)**: sheer calibrated
  **Viaduct Abyss Gorges** (``Z <= -800 HU`` under the central arch, solid granite pier ledges
  catching the ``1024 HU`` bridge piers, ``<= 1 HU`` flush bridgeheads), flush ``768×480 HU``
  **Avalanche Gallery** cliff corridors (``-Y`` in cliff wall, ``+Y`` open pillars over the cloud
  abyss), and ``512 HU`` tiled **Road Parapet** rims.
- **Glacier Forest Valleys (``Z = +720 HU``)**: wind-sheltered NE & SW high valleys framing
  200–300 naturally clustered dark conifers + glacial boulders, Outpost Resource Nodes, and
  2 Forest Bunker Hangars.
- **55–70 % perimeter cloud abyss** (``Z ≈ -1,180 HU``) framed by 4 serrated corner peak horns.

Pure Core + NumPy (zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..layout import EndpointKind, Point2D, Route, SymmetryMode
from ..terrain_settings import TerrainSettings
from .alpine_fortress_layout import (
    FORTRESS_ABYSS_Z_HU,
    FORTRESS_CITADEL_Z_HU,
    FORTRESS_CORNICE_Z_HU,
    FORTRESS_FOREST_Z_HU,
    FORTRESS_GALLERY_ELEVATION_HU,
    FORTRESS_GALLERY_WIDTH_HU,
    FORTRESS_PASS_MAX_SLOPE_DEG,
    FORTRESS_PASS_MIN_FLOOR_WIDTH_HU,
    FORTRESS_VALLEY_Z_HU,
    AlpineFortressComplexPlan,
    AlpineFortressStructureSlot,
    apply_fortress_architecture_fitting,
    build_five_chamber_floor_and_aretes,
    plan_alpine_fortress_complex,
    sample_five_chamber_target_z,
)
from .alpine_geology import (
    alpine_ridged_tectonics,
    apply_terrain_symmetry,
    build_pass_snowbank_shoulders,
    build_steep_abyss_precipice,
    build_talus_aprons,
    carve_alpine_couloirs,
    pyramidal_horn_massif,
)
from .geology import harmonic_embed_pads, resolve_adaptive_base_heights
from .heightfield import GridSampling
from .mountain_fortress_v3 import generate_four_tier_mountain_fortress
from .mountain_fortress_v3_layout import is_four_tier_alpine_profile
from .prefab_pocket import PrefabPocketSpec, carve_u_cliff_pocket_on_grid
from .primitives import (
    _fill_cliff_foot_ditches,
    _smooth_wall_creases,
    domain_warped_fbm,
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
    smoothstep,
    terraced,
    world_grid,
    worley_cellular_field,
)

# Public elevation & lane constants (backwards-compatible exports)
MOUNTAIN_FORTRESS_VALLEY_Z_HU: float = FORTRESS_VALLEY_Z_HU
MOUNTAIN_FORTRESS_OUTPOST_Z_HU: float = FORTRESS_CORNICE_Z_HU
MOUNTAIN_FORTRESS_ABYSS_Z_HU: float = FORTRESS_ABYSS_Z_HU
MOUNTAIN_FORTRESS_PASS_MIN_FLOOR_WIDTH_HU: float = FORTRESS_PASS_MIN_FLOOR_WIDTH_HU
MOUNTAIN_FORTRESS_PASS_MAX_SLOPE_DEG: float = FORTRESS_PASS_MAX_SLOPE_DEG
MOUNTAIN_FORTRESS_GALLERY_ELEVATION_HU: float = FORTRESS_GALLERY_ELEVATION_HU
MOUNTAIN_FORTRESS_GALLERY_WIDTH_HU: float = FORTRESS_GALLERY_WIDTH_HU


@dataclass(frozen=True)
class MountainFortressPocketSlot:
    """One pre-carved flat U-shaped cliff pocket / hangar / casemate slot in ``Mountain Fortress``."""

    slot_id: str
    x: float
    y: float
    yaw_degrees: float
    width_hu: float
    depth_hu: float
    floor_z_hu: float


@dataclass(frozen=True)
class MountainFortressLayoutPlan:
    """Deterministic coordinate descriptors for the 5-chamber complex, passes, ledges, pockets & structures."""

    axis_cos: float
    axis_sin: float
    span_u_hu: float
    span_v_hu: float
    pass_floor_width_hu: float
    pass_saddle_z_hu: float
    gallery_offset_hu: float
    north_pass_points: tuple[Point2D, ...]
    south_pass_points: tuple[Point2D, ...]
    north_gallery_points: tuple[Point2D, ...]
    south_gallery_points: tuple[Point2D, ...]
    pocket_slots: tuple[MountainFortressPocketSlot, ...]
    center_pass_points: tuple[Point2D, ...] = ()
    cross_north_points: tuple[Point2D, ...] = ()
    cross_south_points: tuple[Point2D, ...] = ()
    structure_slots: tuple[AlpineFortressStructureSlot, ...] = ()
    forest_valleys_uv: tuple[tuple[float, float, float, float], ...] = ()
    citadel_z_hu: float = FORTRESS_CITADEL_Z_HU
    forest_z_hu: float = FORTRESS_FOREST_Z_HU
    complex_plan: AlpineFortressComplexPlan | None = None

    @property
    def all_road_polylines(self) -> tuple[tuple[Point2D, ...], ...]:
        out = [self.north_pass_points, self.south_pass_points]
        for extra in (self.center_pass_points, self.cross_north_points, self.cross_south_points):
            if len(extra) >= 2:
                out.append(extra)
        return tuple(out)

    @property
    def viaduct_slots(self) -> tuple[AlpineFortressStructureSlot, ...]:
        return tuple(s for s in self.structure_slots if s.role == "viaduct")

    @property
    def gallery_slots(self) -> tuple[AlpineFortressStructureSlot, ...]:
        return tuple(s for s in self.structure_slots if s.role == "gallery")

    @property
    def hangar_slots(self) -> tuple[AlpineFortressStructureSlot, ...]:
        return tuple(s for s in self.structure_slots if s.role == "hangar")

    @property
    def parapet_slots(self) -> tuple[AlpineFortressStructureSlot, ...]:
        return tuple(s for s in self.structure_slots if s.role == "parapet")


def _polyline_distance_and_u(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    points: tuple[Point2D, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(distance_hu, normalized_arc_t)`` from every grid cell to a polyline."""

    best_sq = np.full(grid_x.shape, np.inf, dtype=np.float64)
    best_t = np.zeros(grid_x.shape, dtype=np.float64)
    seg_lens = [
        math.hypot(float(b.x) - float(a.x), float(b.y) - float(a.y))
        for a, b in zip(points, points[1:])
    ]
    total_len = max(sum(seg_lens), 1.0)
    acc = 0.0
    for (a, b), slen in zip(zip(points, points[1:]), seg_lens):
        ax, ay = float(a.x), float(a.y)
        bx, by = float(b.x), float(b.y)
        dx, dy = bx - ax, by - ay
        len_sq = dx * dx + dy * dy
        if len_sq <= 1e-12:
            t_local = np.zeros_like(grid_x, dtype=np.float64)
            d_sq = (grid_x - ax) ** 2 + (grid_y - ay) ** 2
        else:
            t_local = np.clip(((grid_x - ax) * dx + (grid_y - ay) * dy) / len_sq, 0.0, 1.0)
            px = ax + t_local * dx
            py = ay + t_local * dy
            d_sq = (grid_x - px) ** 2 + (grid_y - py) ** 2
        closer = d_sq < best_sq
        best_sq = np.where(closer, d_sq, best_sq)
        arc_t = (acc + t_local * slen) / total_len
        best_t = np.where(closer, arc_t, best_t)
        acc += slen
    return np.sqrt(best_sq), best_t


def _symmetry_key(symmetry_mode: SymmetryMode) -> str:
    if symmetry_mode is SymmetryMode.MIRROR_X:
        return "mirror_x"
    if symmetry_mode is SymmetryMode.MIRROR_Y:
        return "mirror_y"
    if symmetry_mode is SymmetryMode.QUAD_XY:
        return "quad_xy"
    return "point"


def plan_mountain_fortress_layout(
    world_width_hu: float,
    world_height_hu: float,
    *,
    base_points: tuple[Point2D, ...] = (),
    relief_scale_hu: float = 1920.0,
) -> MountainFortressLayoutPlan:
    """Deterministically plan the 5-chamber summit complex, 3 lanes, 2 cross-cuts, ledges, pockets & structures."""

    cplan = plan_alpine_fortress_complex(
        world_width_hu,
        world_height_hu,
        base_points=base_points,
        relief_scale_hu=relief_scale_hu,
    )
    pockets = tuple(
        MountainFortressPocketSlot(
            slot_id=s.slot_id,
            x=s.x,
            y=s.y,
            yaw_degrees=s.yaw_degrees,
            width_hu=s.width_hu,
            depth_hu=s.depth_hu,
            floor_z_hu=s.floor_z_hu,
        )
        for s in cplan.pocket_slots
    )
    return MountainFortressLayoutPlan(
        axis_cos=cplan.axis_cos,
        axis_sin=cplan.axis_sin,
        span_u_hu=cplan.span_u_hu,
        span_v_hu=cplan.span_v_hu,
        pass_floor_width_hu=cplan.pass_floor_width_hu,
        pass_saddle_z_hu=cplan.pass_saddle_z_hu,
        gallery_offset_hu=cplan.gallery_offset_hu,
        north_pass_points=cplan.north_pass_points,
        south_pass_points=cplan.south_pass_points,
        north_gallery_points=cplan.north_gallery_points,
        south_gallery_points=cplan.south_gallery_points,
        pocket_slots=pockets,
        center_pass_points=cplan.center_pass_points,
        cross_north_points=cplan.cross_north_points,
        cross_south_points=cplan.cross_south_points,
        structure_slots=cplan.structure_slots,
        forest_valleys_uv=cplan.forest_valleys_uv,
        citadel_z_hu=cplan.citadel_z_hu,
        forest_z_hu=cplan.forest_z_hu,
        complex_plan=cplan,
    )


def _pad_distance_mask(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    stamps: list[tuple[Point2D, float, float]],
    *,
    collar_hu: float = 280.0,
    fade_hu: float = 420.0,
) -> np.ndarray:
    mask = np.zeros_like(grid_x, dtype=np.float64)
    for pt, r_val, _z in stamps:
        d = np.hypot(grid_x - float(pt.x), grid_y - float(pt.y))
        mask = np.maximum(mask, 1.0 - smoothstep((d - (r_val + collar_hu)) / max(fade_hu, 64.0)))
    return mask


def _outer_pass_elevation_profile(t_arc: np.ndarray, *, valley_z: float, cornice_z: float, forest_z: float) -> np.ndarray:
    """Elevation profile along North/South outer lane: base (680) -> cornice (920) -> forest (720) -> base (680)."""

    t = np.clip(t_arc, 0.0, 1.0)
    # Rise cleanly onto flat cornice across t in [0.16..0.56], then descend gently into Glacier Forest Valley [0.64..0.88]
    climb = smoothstep((t - 0.05) / 0.14)
    cornice_hold = 1.0 - smoothstep((t - 0.56) / 0.14)
    forest_end = 1.0 - smoothstep((t - 0.86) / 0.11)
    z = valley_z + (forest_z - valley_z) * smoothstep((t - 0.04) / 0.12) * forest_end
    cornice_w = climb * cornice_hold
    return z * (1.0 - cornice_w) + cornice_z * cornice_w


def _viaduct_gorge_mask(grid_x: np.ndarray, grid_y: np.ndarray, plan: MountainFortressLayoutPlan) -> np.ndarray:
    """Boolean mask covering the open chasm span under every viaduct bridge so grade-clamps stay out."""

    mask = np.zeros(grid_x.shape, dtype=bool)
    for slot in plan.viaduct_slots:
        rad = math.radians(float(slot.yaw_degrees) % 360.0)
        c, s = math.cos(rad), math.sin(rad)
        dx = grid_x - float(slot.x)
        dy = grid_y - float(slot.y)
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        mask |= (np.abs(lx) < 470.0) & (ly > -900.0) & (ly < 2400.0)
    return mask


def generate_mountain_fortress(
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
    """Generate ``(heights, intent_mask, None, ())`` for the 5-chamber ``Mountain Fortress`` complex."""

    if is_four_tier_alpine_profile(getattr(settings, "geology_profile", "default")):
        return generate_four_tier_mountain_fortress(
            settings,
            routes,
            seed,
            world_width_hu,
            world_height_hu,
            sampling,
            endpoint_points,
            base_points=base_points,
            base_pad_radius_hu=base_pad_radius_hu,
            base_pad_radii_hu=base_pad_radii_hu,
            symmetry_mode=symmetry_mode,
        )

    del endpoint_heights
    grid_x, grid_y = world_grid(world_width_hu, world_height_hu, sampling)
    sym_key = _symmetry_key(symmetry_mode)
    base_sym = "point" if sym_key == "quad_xy" else sym_key
    relief_scale = max(float(settings.terrain_height_hu), 1536.0)
    plan = plan_mountain_fortress_layout(
        world_width_hu,
        world_height_hu,
        base_points=base_points,
        relief_scale_hu=relief_scale,
    )
    cplan = plan.complex_plan
    assert cplan is not None

    cos_a, sin_a = plan.axis_cos, plan.axis_sin
    half_u, half_v = plan.span_u_hu * 0.5, plan.span_v_hu * 0.5
    u = grid_x * cos_a + grid_y * sin_a
    v = -grid_x * sin_a + grid_y * cos_a
    valley_z = FORTRESS_VALLEY_Z_HU
    cornice_z = plan.pass_saddle_z_hu
    citadel_z = plan.citadel_z_hu
    forest_z = plan.forest_z_hu
    abyss_z = FORTRESS_ABYSS_Z_HU
    abyss_floor_min = abyss_z - 220.0

    # 1. Vectorized Alpine Tectonics: domain-warped ridged multifractal + cellular granite.
    broad_fbm = domain_warped_fbm(
        seed, 801, world_width_hu, world_height_hu, sampling,
        wavelengths_hu=((6200.0, 0.54), (2900.0, 0.30), (1350.0, 0.16)),
        warp_wavelength_hu=4600.0,
        warp_amplitude_hu=760.0,
        symmetry=base_sym,
    )
    ridged_spine, fine_crags = alpine_ridged_tectonics(
        seed, world_width_hu, world_height_hu, sampling,
        symmetry=sym_key, stream=911, sharpness=2.25, warp_amplitude_hu=880.0,
    )
    pad_fields = organic_pad_fields(seed, world_width_hu, world_height_hu, sampling, symmetry=base_sym)
    warp_fields = organic_coordinate_warp(seed, world_width_hu, world_height_hu, sampling, symmetry=base_sym)
    warp_dx, warp_dy = warp_fields
    worley_f1, worley_edge = worley_cellular_field(
        seed, 841, world_width_hu, world_height_hu, sampling,
        cell_size_hu=3400.0, symmetry=base_sym, warp_fields=warp_fields, warp_gain=0.52,
    )
    tectonic_crag = np.clip(0.56 * ridged_spine + 0.22 * (1.0 - worley_f1) + 0.12 * worley_edge + 0.10 * fine_crags, 0.0, 1.0)

    u_warp = u + 0.38 * (warp_dx * cos_a + warp_dy * sin_a)
    v_warp = v + 0.38 * (-warp_dx * sin_a + warp_dy * cos_a)
    # Keep summit coordinate warp smooth & low-frequency so high-frequency fine_crags never folds
    # space onto a pyramidal peak center and produces a 1-vertex lightning-rod spike!
    u_peak_warp = u + 0.24 * (warp_dx * cos_a + warp_dy * sin_a) + 210.0 * (broad_fbm - 0.5)
    v_peak_warp = v + 0.24 * (-warp_dx * sin_a + warp_dy * cos_a) + 190.0 * (broad_fbm - 0.5)

    # 2. Five-Chamber Corridor Network (3 Main Tank Lanes + 2 Diagonal Fels-Scharten Cross-Connectors) + Infantry Ledges.
    d_np, t_np = _polyline_distance_and_u(grid_x, grid_y, plan.north_pass_points)
    d_sp, t_sp = _polyline_distance_and_u(grid_x, grid_y, plan.south_pass_points)
    d_cp, t_cp = _polyline_distance_and_u(grid_x, grid_y, plan.center_pass_points)
    d_xn, t_xn = _polyline_distance_and_u(grid_x, grid_y, plan.cross_north_points)
    d_xs, t_xs = _polyline_distance_and_u(grid_x, grid_y, plan.cross_south_points)

    pass_half_w = plan.pass_floor_width_hu * 0.52
    pass_bank = max(plan.pass_floor_width_hu * 0.26, 280.0)
    cross_half_w = 380.0
    cross_bank = 240.0

    # North outer lane: BE -> NW Cornice (920) -> NE Forest (720) -> NF; South outer lane: exact 180° mirror (reversed t!)
    np_target = _outer_pass_elevation_profile(t_np, valley_z=valley_z, cornice_z=cornice_z, forest_z=forest_z)
    sp_target = _outer_pass_elevation_profile(1.0 - t_sp, valley_z=valley_z, cornice_z=cornice_z, forest_z=forest_z)
    cp_target = valley_z + (citadel_z - valley_z) * (np.sin(np.pi * np.clip(t_cp, 0.0, 1.0)) ** 1.45)
    xn_target = citadel_z * (1.0 - smoothstep(t_xn)) + (0.65 * cornice_z + 0.35 * forest_z) * smoothstep(t_xn)
    xs_target = citadel_z * (1.0 - smoothstep(t_xs)) + (0.65 * cornice_z + 0.35 * forest_z) * smoothstep(t_xs)

    np_w = 1.0 - smoothstep((d_np - pass_half_w) / pass_bank)
    sp_w = 1.0 - smoothstep((d_sp - pass_half_w) / pass_bank)
    cp_w = 1.0 - smoothstep((d_cp - pass_half_w * 0.94) / pass_bank)
    xn_w = 1.0 - smoothstep((d_xn - cross_half_w) / cross_bank)
    xs_w = 1.0 - smoothstep((d_xs - cross_half_w) / cross_bank)

    lane_weights = (np_w, sp_w, cp_w, xn_w, xs_w)
    lane_targets = (np_target, sp_target, cp_target, xn_target, xs_target)
    pass_weight = np.maximum.reduce(lane_weights)
    # Weighted elevation selection favoring the closest corridor cleanly at junctions
    w_sum = sum(lane_weights) + 1e-9
    pass_target = sum(w * tz for w, tz in zip(lane_weights, lane_targets)) / w_sum

    pass_core = np.maximum.reduce((
        1.0 - smoothstep((d_np - pass_half_w * 0.92) / 64.0),
        1.0 - smoothstep((d_sp - pass_half_w * 0.92) / 64.0),
        1.0 - smoothstep((d_cp - pass_half_w * 0.88) / 64.0),
        1.0 - smoothstep((d_xn - cross_half_w * 0.88) / 64.0),
        1.0 - smoothstep((d_xs - cross_half_w * 0.88) / 64.0),
    ))
    d_outer_min = np.minimum(d_np, d_sp)
    d_all_pass_min = np.minimum.reduce((d_np, d_sp, d_cp, d_xn, d_xs))

    # Elevated +192 HU infantry cliff ledges overlooking the Central Summit Citadel & Arête flanks
    d_ng, t_ng = _polyline_distance_and_u(grid_x, grid_y, plan.north_gallery_points)
    d_sg, t_sg = _polyline_distance_and_u(grid_x, grid_y, plan.south_gallery_points)
    gal_half_w = FORTRESS_GALLERY_WIDTH_HU * 0.5
    gal_bank = 180.0
    ng_target = citadel_z + plan.gallery_offset_hu * np.minimum(smoothstep(t_ng / 0.18), smoothstep((1.0 - t_ng) / 0.18))
    sg_target = citadel_z + plan.gallery_offset_hu * np.minimum(smoothstep(t_sg / 0.18), smoothstep((1.0 - t_sg) / 0.18))
    ng_w = 1.0 - smoothstep((d_ng - gal_half_w) / gal_bank)
    sg_w = 1.0 - smoothstep((d_sg - gal_half_w) / gal_bank)
    gallery_weight = np.maximum(ng_w, sg_w)
    gallery_target = np.where(ng_w >= sg_w, ng_target, sg_target)
    gallery_core = np.maximum(
        1.0 - smoothstep((d_ng - gal_half_w * 0.88) / 48.0),
        1.0 - smoothstep((d_sg - gal_half_w * 0.88) / 48.0),
    )

    # 3. Resolve bases, resources, plots, junctions & user routes BEFORE sculpting plateau vs abyss.
    resolved_base_auto = tuple(bool(base_auto_flags[i]) if i < len(base_auto_flags) else True for i in range(len(base_points)))
    resolved_base_connected = tuple(bool(base_connected_flags[i]) if i < len(base_connected_flags) else True for i in range(len(base_points)))
    base_is_isolated_auto = tuple(a and not c for a, c in zip(resolved_base_auto, resolved_base_connected))
    has_isolated_auto_bases = any(base_is_isolated_auto)
    resolved_plot_base_indices = tuple(plot_base_indices[i] if i < len(plot_base_indices) else None for i in range(len(plot_pads)))
    plot_is_isolated_auto = tuple(
        (b_idx is not None and 0 <= b_idx < len(base_is_isolated_auto) and base_is_isolated_auto[b_idx])
        for b_idx in resolved_plot_base_indices
    )

    route_dist, organic_route_dist, route_widths = organic_route_distance(
        routes, world_width_hu, world_height_hu, sampling, endpoint_points,
        warp_fields=warp_fields, warp_scale=0.35, fillet_k_hu=680.0,
    )
    has_routes = bool(routes) and np.isfinite(route_dist).any()
    if has_routes:
        route_radius = np.maximum(route_widths * 0.58, 360.0)
        route_rim = np.maximum(route_radius * 1.10, 420.0)
        corridor = 1.0 - smoothstep((organic_route_dist - route_radius) / route_rim)
        corridor_core = 1.0 - smoothstep((route_dist - route_radius * 0.80) / np.maximum(route_radius * 0.42, 200.0))
    else:
        corridor = np.zeros_like(grid_x, dtype=np.float64)
        corridor_core = np.zeros_like(grid_x, dtype=np.float64)

    resolved_base_r = tuple(
        float(base_pad_radii_hu[i]) if (i < len(base_pad_radii_hu) and base_pad_radii_hu[i] is not None)
        else (float(base_pad_radius_hu) if base_pad_radius_hu is not None else 2048.0)
        for i in range(len(base_points))
    )
    resolved_res_r = tuple(
        float(resource_pad_radii_hu[i]) if (i < len(resource_pad_radii_hu) and resource_pad_radii_hu[i] is not None)
        else (float(resource_pad_radius_hu) if resource_pad_radius_hu is not None else 512.0)
        for i in range(len(resource_points))
    )
    resolved_junc_r = tuple(
        float(junction_radii_hu[i]) if (i < len(junction_radii_hu) and junction_radii_hu[i] is not None)
        else (min(float(settings.junction_basin_radius_hu), 1500.0) if settings.junction_basin_radius_hu > 0.0 else 0.0)
        for i in range(len(junction_points))
    )

    pad_union = np.zeros_like(grid_x, dtype=np.float64)
    pad_safety_deck = np.zeros_like(grid_x, dtype=np.float64)
    relief_stamps_list: list[tuple[Point2D, float]] = []
    for idx, (pt, r_val) in enumerate(zip(base_points, resolved_base_r)):
        if r_val <= 0.0:
            continue
        if not base_is_isolated_auto[idx]:
            pad_union = np.maximum(
                pad_union,
                organic_pad_factor(
                    (pt,), r_val * 1.10, world_width_hu, world_height_hu, sampling,
                    seed=seed, symmetry=base_sym, pad_fields=pad_fields, warp_fields=warp_fields,
                ),
            )
        d_b = np.hypot(grid_x - float(pt.x), grid_y - float(pt.y))
        pad_safety_deck = np.maximum(pad_safety_deck, 1.0 - smoothstep((d_b - (r_val + 260.0)) / 520.0))
        relief_stamps_list.append((pt, r_val))
    for pt, r_val in zip(resource_points, resolved_res_r):
        if r_val <= 0.0:
            continue
        pad_union = np.maximum(
            pad_union,
            organic_pad_factor(
                (pt,), r_val * 1.18, world_width_hu, world_height_hu, sampling,
                seed=seed, symmetry=base_sym, pad_fields=pad_fields, warp_fields=warp_fields,
            ),
        )
        d_r = np.hypot(grid_x - float(pt.x), grid_y - float(pt.y))
        pad_safety_deck = np.maximum(pad_safety_deck, 1.0 - smoothstep((d_r - (r_val + 340.0)) / 560.0))
        relief_stamps_list.append((pt, r_val))
    for plot_idx, (pt, radius) in enumerate(plot_pads):
        if not plot_is_isolated_auto[plot_idx]:
            pad_union = np.maximum(
                pad_union,
                organic_pad_factor(
                    (pt,), float(radius) * 1.10, world_width_hu, world_height_hu, sampling,
                    seed=seed, symmetry=base_sym, pad_fields=pad_fields, warp_fields=warp_fields,
                ),
            )
        d_p = np.hypot(grid_x - float(pt.x), grid_y - float(pt.y))
        pad_safety_deck = np.maximum(pad_safety_deck, 1.0 - smoothstep((d_p - (float(radius) + 256.0)) / 480.0))
        relief_stamps_list.append((pt, float(radius)))
    for pt, jr in zip(junction_points, resolved_junc_r):
        if jr > 0.0:
            pad_union = np.maximum(
                pad_union,
                organic_pad_factor(
                    (pt,), jr, world_width_hu, world_height_hu, sampling,
                    seed=seed, symmetry=base_sym, pad_fields=pad_fields, warp_fields=warp_fields,
                ),
            )
            d_j = np.hypot(grid_x - float(pt.x), grid_y - float(pt.y))
            pad_safety_deck = np.maximum(pad_safety_deck, 1.0 - smoothstep((d_j - (jr + 256.0)) / 480.0))
            relief_stamps_list.append((pt, jr))

    # 4. 5-Chamber Summit Floor, Staggered Twin Alpine Main Arêtes & Steep Abyss Precipices.
    chamber_floor_z, arete_boost, arete_env, forest_mask = build_five_chamber_floor_and_aretes(
        u, v, u_peak_warp, v_peak_warp, cplan,
        broad_fbm=broad_fbm,
        ridged_spine=ridged_spine,
        fine_crags=fine_crags,
        tectonic_crag=tectonic_crag,
        relief_scale=relief_scale,
        symmetry=sym_key,
    )
    play_deck_guard = np.maximum.reduce((pad_safety_deck, forest_mask * 0.95))
    plateau_mask, precipice_band, gorge_cut_hu, headland_spurs = build_steep_abyss_precipice(
        u, v, u_warp, v_warp, u_peak_warp, v_peak_warp, half_u, half_v,
        d_np, d_sp, pass_half_w, np.maximum(corridor, pass_weight * 0.85), play_deck_guard, pass_core,
        ridged_spine, fine_crags, worley_edge, broad_fbm, symmetry=sym_key,
    )
    abyss_surface = np.maximum(
        abyss_z + (broad_fbm - 0.5) * 190.0 + (ridged_spine - 0.45) * 160.0 - gorge_cut_hu,
        abyss_floor_min,
    )
    heights = abyss_surface + plateau_mask * (chamber_floor_z - abyss_surface)
    headland_z = abyss_surface + smoothstep((headland_spurs - 0.06) / 0.40) * (cornice_z + 60.0 - abyss_surface) * (0.74 + 0.40 * ridged_spine)
    heights = np.maximum(heights, headland_z * (1.0 - np.maximum.reduce((pass_core, pad_safety_deck, corridor))))

    # 5. Four Serrated 3-Peak Alpine Corner Horns framing the 55–70% perimeter cloud abyss.
    horn_ru, horn_rv = max(half_u * 0.43, 2400.0), max(half_v * 0.41, 2300.0)
    horn_ne = np.maximum.reduce((
        pyramidal_horn_massif(u_peak_warp, v_peak_warp, half_u * 0.96, half_v * 0.95, horn_ru, horn_rv, ribs=5, angle_offset=0.45, rib_strength=0.42, profile_power=1.56),
        0.76 * pyramidal_horn_massif(u_peak_warp, v_peak_warp, half_u * 0.78, half_v * 0.96, horn_ru * 0.50, horn_rv * 0.46, ribs=4, angle_offset=1.35, rib_strength=0.40, profile_power=1.62),
        0.72 * pyramidal_horn_massif(u_peak_warp, v_peak_warp, half_u * 0.96, half_v * 0.76, horn_ru * 0.46, horn_rv * 0.50, ribs=4, angle_offset=2.10, rib_strength=0.40, profile_power=1.62),
    ))
    horn_sw = np.maximum.reduce((
        pyramidal_horn_massif(u_peak_warp, v_peak_warp, -half_u * 0.96, -half_v * 0.95, horn_ru, horn_rv, ribs=5, angle_offset=0.45 + math.pi, rib_strength=0.42, profile_power=1.56),
        0.76 * pyramidal_horn_massif(u_peak_warp, v_peak_warp, -half_u * 0.78, -half_v * 0.96, horn_ru * 0.50, horn_rv * 0.46, ribs=4, angle_offset=1.35 + math.pi, rib_strength=0.40, profile_power=1.62),
        0.72 * pyramidal_horn_massif(u_peak_warp, v_peak_warp, -half_u * 0.96, -half_v * 0.76, horn_ru * 0.46, horn_rv * 0.50, ribs=4, angle_offset=2.10 + math.pi, rib_strength=0.40, profile_power=1.62),
    ))
    horn_nw = np.maximum.reduce((
        pyramidal_horn_massif(u_peak_warp, v_peak_warp, -half_u * 0.96, half_v * 0.95, horn_ru * 0.90, horn_rv * 0.90, ribs=4, angle_offset=1.05, rib_strength=0.40, profile_power=1.58),
        0.72 * pyramidal_horn_massif(u_peak_warp, v_peak_warp, -half_u * 0.95, half_v * 0.76, horn_ru * 0.46, horn_rv * 0.48, ribs=3, angle_offset=0.30, rib_strength=0.38, profile_power=1.65),
        0.68 * pyramidal_horn_massif(u_peak_warp, v_peak_warp, -half_u * 0.78, half_v * 0.95, horn_ru * 0.46, horn_rv * 0.44, ribs=3, angle_offset=1.85, rib_strength=0.38, profile_power=1.65),
    ))
    horn_se = np.maximum.reduce((
        pyramidal_horn_massif(u_peak_warp, v_peak_warp, half_u * 0.96, -half_v * 0.95, horn_ru * 0.90, horn_rv * 0.90, ribs=4, angle_offset=1.05 + math.pi, rib_strength=0.40, profile_power=1.58),
        0.72 * pyramidal_horn_massif(u_peak_warp, v_peak_warp, half_u * 0.95, -half_v * 0.76, horn_ru * 0.46, horn_rv * 0.48, ribs=3, angle_offset=0.30 + math.pi, rib_strength=0.38, profile_power=1.65),
        0.68 * pyramidal_horn_massif(u_peak_warp, v_peak_warp, half_u * 0.78, -half_v * 0.95, horn_ru * 0.46, horn_rv * 0.44, ribs=3, angle_offset=1.85 + math.pi, rib_strength=0.38, profile_power=1.65),
    ))
    horn_env = np.maximum(np.maximum(horn_ne, horn_sw), 0.88 * np.maximum(horn_nw, horn_se))
    horn_peak_mod = 0.54 + 0.60 * tectonic_crag + 0.34 * ridged_spine + 0.16 * fine_crags
    horn_target_z = valley_z + horn_peak_mod * (relief_scale * 1.16)
    horn_z = abyss_surface + smoothstep((horn_env - 0.025) / 0.32) * (horn_target_z - abyss_surface) * np.power(np.clip(horn_env * 1.14, 0.0, 1.0), 1.12)

    # Apply roughness / terrace / edge-ridge settings strictly to alpine rock peaks.
    peak_add = arete_boost
    if float(settings.wall_roughness_hu) > 0.0:
        peak_add = peak_add + float(settings.wall_roughness_hu) * 0.30 * (ridged_spine - 0.35) * np.clip(arete_env * 1.4, 0.0, 1.0)
    if float(settings.wall_terrace_hu) > 0.0:
        step = max(140.0, float(settings.wall_terrace_hu))
        peak_add = 0.80 * peak_add + 0.20 * terraced(peak_add, step, broad_fbm * (step * 0.35))
    if float(settings.edge_ridge_hu) > 0.0:
        horn_z = horn_z + float(settings.edge_ridge_hu) * 0.40 * np.power(horn_env, 1.25) * (0.55 + 0.45 * ridged_spine)

    corridor_cut = np.maximum.reduce((pass_weight, pad_union, corridor * 0.85))
    heights = heights + peak_add * (1.0 - corridor_cut)
    heights = np.maximum(heights, horn_z * (1.0 - np.maximum.reduce((pass_core, pad_safety_deck, corridor))))

    # 6. Carve the 5 corridors, +192 HU infantry cliff ledges & playable basins cleanly.
    heights = heights * (1.0 - gallery_weight) + gallery_target * gallery_weight
    heights = heights * (1.0 - pass_weight) + pass_target * pass_weight
    heights = heights * (1.0 - pass_core) + pass_target * pass_core
    basin_open = np.maximum(corridor, pad_union)
    heights = heights * (1.0 - basin_open) + chamber_floor_z * basin_open

    # 7. Vectorized D8 Flow-Accumulation Couloirs + 31° Concave Talus Aprons (fast on 257x257).
    play_open = np.maximum.reduce((pass_weight, gallery_weight, basin_open, pad_safety_deck, forest_mask * 0.90))
    erode_mask = np.clip((1.0 - play_open) * (1.0 - 0.20 * (heights < abyss_z + 180.0)), 0.0, 1.0)
    erosion_depth = max(175.0, float(settings.wall_erosion_hu) * 0.95) if float(settings.wall_erosion_hu) > 0.0 else 195.0
    erode_steps = 12 if max(sampling.grid_width, sampling.grid_height) > 140 else 16
    talus_iters = 9 if max(sampling.grid_width, sampling.grid_height) > 140 else 13
    heights, _couloirs = carve_alpine_couloirs(
        heights, world_width_hu, world_height_hu, erode_mask,
        depth_hu=erosion_depth, steps=erode_steps, min_slope_deg=21.0,
        symmetry=sym_key, min_height_hu=abyss_floor_min,
    )
    above_floor = heights - chamber_floor_z
    talus_band = (
        smoothstep((above_floor + 64.0) / 140.0)
        * (1.0 - smoothstep((above_floor - relief_scale * 0.44) / max(relief_scale * 0.22, 240.0)))
        * (1.0 - np.maximum.reduce((pass_core, gallery_core, corridor_core, pad_safety_deck, precipice_band)))
    )
    heights = build_talus_aprons(
        heights, world_width_hu, world_height_hu, talus_band,
        target_angle_deg=31.0, iterations=talus_iters, rate=0.32, symmetry=sym_key,
    )

    # 8. Subtle playable plateau relief (strictly off pads, passes, galleries, viaduct/hangar zones & abyss).
    pad_weight = relief_pad_weight(
        tuple(relief_stamps_list), world_width_hu, world_height_hu, sampling,
        seed=seed, pad_fields=pad_fields, warp_fields=warp_fields,
    )
    floor_allow = (
        np.maximum(play_open, corridor)
        * pad_weight
        * (1.0 - np.maximum(pass_core, gallery_core))
        * smoothstep((heights - (valley_z - 120.0)) / 180.0)
        * (1.0 - precipice_band)
    )
    if float(settings.floor_relief_hu) > 0.0:
        swells = playable_floor_swells(seed, world_width_hu, world_height_hu, sampling, float(settings.floor_relief_wavelength_hu), symmetry=base_sym)
        heights = heights + 0.26 * float(settings.floor_relief_hu) * (swells - 0.5) * floor_allow
    if float(settings.floor_hills_hu) > 0.0:
        mounds = playable_floor_mounds(seed, world_width_hu, world_height_hu, sampling, symmetry=base_sym)
        heights = heights + 0.34 * float(settings.floor_hills_hu) * mounds * floor_allow
    if float(settings.smoothing_sigma_hu) > 0.0:
        smoothed = gaussian_smooth(heights, min(float(settings.smoothing_sigma_hu), 96.0), world_width_hu, world_height_hu)
        soft_w = np.clip((0.76 * play_open + 0.16 * talus_band) * (1.0 - precipice_band), 0.0, 0.78)
        heights = heights * (1.0 - soft_w) + smoothed * soft_w
    if float(settings.floor_detail_hu) > 0.0:
        detail = playable_floor_detail(seed, world_width_hu, world_height_hu, sampling, symmetry=base_sym)
        heights = heights + float(settings.floor_detail_hu) * (detail - 0.5) * floor_allow

    # 9. Adaptive base heights & flat multi-tier pad embedding (Bases=680, Forest=720, Citadel=960).
    resolved_base_h = tuple(float(base_heights[i]) if i < len(base_heights) else 0.0 for i in range(len(base_points)))
    resolved_res_h = tuple(float(resource_heights[i]) if i < len(resource_heights) else 0.0 for i in range(len(resource_points)))
    resolved_plot_h = tuple(float(plot_heights[i]) if i < len(plot_heights) else 0.0 for i in range(len(plot_pads)))
    resolved_junc_h = tuple(float(junction_heights[i]) if i < len(junction_heights) else 0.0 for i in range(len(junction_points)))

    adaptive_base_targets = (
        resolve_adaptive_base_heights(
            heights, world_width_hu, world_height_hu, base_points,
            resolved_base_h, resolved_base_auto, resolved_base_connected,
            default_floor_z_hu=valley_z, symmetry_mode=symmetry_mode,
        )
        if has_isolated_auto_bases
        else tuple(valley_z + bh for bh in resolved_base_h)
    )
    pad_stamps: list[tuple[Point2D, float, float]] = []
    pad_reach_scales: list[float] = []
    iso_pad_specs: list[tuple[Point2D, float]] = []
    for idx, (pt, tz, r_val) in enumerate(zip(base_points, adaptive_base_targets, resolved_base_r)):
        if r_val <= 0.0:
            continue
        pad_stamps.append((pt, r_val, tz))
        pad_reach_scales.append(2.4 if base_is_isolated_auto[idx] else 1.45)
        if base_is_isolated_auto[idx]:
            iso_pad_specs.append((pt, r_val))
    for pt, rh, r_val in zip(resource_points, resolved_res_h, resolved_res_r):
        if r_val <= 0.0:
            continue
        res_tz = sample_five_chamber_target_z(pt.x, pt.y, cplan) + rh
        pad_stamps.append((pt, r_val, res_tz))
        pad_reach_scales.append(1.45)
    for plot_idx, ((pt, radius), ph) in enumerate(zip(plot_pads, resolved_plot_h)):
        b_idx = resolved_plot_base_indices[plot_idx]
        if plot_is_isolated_auto[plot_idx]:
            assert b_idx is not None
            pad_stamps.append((pt, float(radius), adaptive_base_targets[b_idx]))
            pad_reach_scales.append(2.4)
            iso_pad_specs.append((pt, float(radius)))
        else:
            pad_stamps.append((pt, float(radius), sample_five_chamber_target_z(pt.x, pt.y, cplan) + ph))
            pad_reach_scales.append(1.45)
    for pt, jh, jr in zip(junction_points, resolved_junc_h, resolved_junc_r):
        if jr > 0.0 or abs(jh) > 1e-6:
            pad_stamps.append((pt, jr if jr > 0.0 else 384.0, sample_five_chamber_target_z(pt.x, pt.y, cplan) + jh))
            pad_reach_scales.append(1.45)

    abyss_anchor = heights < (valley_z - 320.0)
    if pad_stamps:
        if has_isolated_auto_bases:
            heights = harmonic_embed_pads(
                heights, tuple(pad_stamps), world_width_hu, world_height_hu, sampling,
                seed=seed, symmetry=base_sym, pad_fields=pad_fields, warp_fields=warp_fields,
                anchor_mask=abyss_anchor, reach_scale=1.45, reach_scales=tuple(pad_reach_scales),
            )
        else:
            heights = flatten_pads_to_targets(
                heights, tuple(pad_stamps), world_width_hu, world_height_hu, sampling,
                sharp=False, seed=seed, symmetry=base_sym, pad_fields=pad_fields, warp_fields=warp_fields,
                anchor_mask=abyss_anchor, reach_scale=1.45,
            )

    # 10. Re-enforce infantry ledges, all 5 tank passes (<= 15°) & subtle plowed snowbanks (outside viaduct gorges).
    _fortress_route_ids = frozenset({
        "route_north_pass", "route_south_pass", "route_center_citadel",
        "route_cross_north", "route_cross_south",
    })
    has_custom_user_routes = has_routes and any(r.route_id not in _fortress_route_ids for r in routes)
    skip_slot_ids: set[str] = set()
    if has_custom_user_routes:
        xs_c = np.linspace(-world_width_hu * 0.5, world_width_hu * 0.5, sampling.grid_width)
        ys_c = np.linspace(-world_height_hu * 0.5, world_height_hu * 0.5, sampling.grid_height)
        for slot in plan.structure_slots:
            ci = int(np.clip(round((slot.x + world_width_hu * 0.5) / max(world_width_hu / max(sampling.grid_width - 1, 1), 1.0)), 0, sampling.grid_width - 1))
            ri = int(np.clip(round((slot.y + world_height_hu * 0.5) / max(world_height_hu / max(sampling.grid_height - 1, 1), 1.0)), 0, sampling.grid_height - 1))
            if float(route_dist[ri, ci]) < 1100.0:
                skip_slot_ids.add(slot.slot_id)
        del xs_c, ys_c

    gorge_protect = _viaduct_gorge_mask(grid_x, grid_y, plan) if not has_custom_user_routes else np.zeros(grid_x.shape, dtype=bool)
    pad_lock = _pad_distance_mask(grid_x, grid_y, pad_stamps, collar_hu=0.0, fade_hu=240.0)
    eff_gal = np.maximum(gallery_weight, gallery_core) * (1.0 - pad_lock) * (1.0 - pass_core)
    heights = heights * (1.0 - eff_gal) + gallery_target * eff_gal
    eff_pass = pass_core * (1.0 - pad_lock) * (~gorge_protect)
    heights = heights * (1.0 - eff_pass) + pass_target * eff_pass

    clamp_iters = 18 if max(sampling.grid_width, sampling.grid_height) > 140 else 28
    pass_clamp_mask = np.clip(
        (1.0 - smoothstep((d_all_pass_min - (pass_half_w + 96.0)) / 200.0)) * (1.0 - pad_lock) * (~gorge_protect),
        0.0, 1.0,
    )
    if float(pass_clamp_mask.max()) > 0.0:
        heights = grade_clamp_along_mask(
            heights, world_width_hu, world_height_hu, pass_clamp_mask,
            max_slope_degrees=FORTRESS_PASS_MAX_SLOPE_DEG, iterations=clamp_iters,
        )
    arch_quiet = np.zeros(grid_x.shape, dtype=bool)
    for slot in plan.structure_slots:
        if slot.slot_id not in skip_slot_ids:
            arch_quiet |= np.hypot(grid_x - slot.x, grid_y - slot.y) <= 680.0
    if has_routes:
        heights = grade_clamp_along_mask(
            heights, world_width_hu, world_height_hu,
            np.clip(corridor * (1.0 - pad_lock) * (~gorge_protect), 0.0, 1.0),
            max_slope_degrees=15.0, iterations=clamp_iters,
        )
        if float(settings.floor_detail_hu) > 0.0:
            route_det = playable_floor_detail(seed, world_width_hu, world_height_hu, sampling, symmetry=base_sym)
            heights = heights + float(settings.floor_detail_hu) * 0.65 * (route_det - 0.5) * corridor * pad_weight * (1.0 - pad_lock) * (~arch_quiet) * (~gorge_protect)

    snowbank_hu = build_pass_snowbank_shoulders(
        d_np, d_sp, t_np, t_sp,
        road_half_w_hu=264.0, bank_width_hu=140.0, height_hu=18.0, pad_lock=pad_lock,
    )
    heights = heights + snowbank_hu * pass_core * (1.0 - gallery_core) * (~arch_quiet)

    floor_protect = (pass_core >= 0.45) | (gallery_core >= 0.45) | (corridor_core >= 0.45) | (pad_union >= 0.45) | (precipice_band >= 0.15) | gorge_protect
    ditch_protect = (pass_core >= 0.45) | (pad_union >= 0.45) | (precipice_band >= 0.15) | gorge_protect
    for pt, rad in iso_pad_specs:
        iso_mask = np.hypot(grid_x - float(pt.x), grid_y - float(pt.y)) <= float(rad)
        floor_protect |= iso_mask
        ditch_protect |= iso_mask
    heights = _fill_cliff_foot_ditches(heights, ditch_protect)
    heights = _smooth_wall_creases(heights, floor_protect, min_height_hu=abyss_floor_min)

    # 11. Carve flat casemate pockets (the 4 hangar pockets receive millimeter-exact fitting in Step 12 below!).
    if not has_custom_user_routes:
        for slot in plan.pocket_slots:
            if not slot.slot_id.startswith("casemate_"):
                continue
            if any(math.hypot(slot.x - pt.x, slot.y - pt.y) < r_val + 256.0 for pt, r_val, _z in pad_stamps):
                continue
            spec = PrefabPocketSpec(
                center_x=slot.x,
                center_y=slot.y,
                yaw_degrees=slot.yaw_degrees,
                half_length_hu=slot.depth_hu * 0.5 + 64.0,
                half_width_hu=slot.width_hu * 0.5 + 32.0,
                floor_z_hu=slot.floor_z_hu,
                skirt_hu=288.0,
                front_apron_hu=340.0,
                back_wall_run_hu=240.0,
                strength=1.0,
            )
            heights = carve_u_cliff_pocket_on_grid(heights, grid_x, grid_y, spec)

    # Final exact flat-pad disk lock so bases & resources sit 100% level before architectural fitting.
    if pad_stamps:
        cell_pad_hu = max(
            world_width_hu / max(sampling.grid_width - 1, 1),
            world_height_hu / max(sampling.grid_height - 1, 1),
        )
        pad_inner_lock = np.zeros_like(heights, dtype=np.float64)
        for pt, r_val, tz in pad_stamps:
            d_p = np.hypot(grid_x - float(pt.x), grid_y - float(pt.y))
            w_p = 1.0 - smoothstep((d_p - (float(r_val) + cell_pad_hu * 0.65)) / max(180.0, cell_pad_hu))
            heights = heights * (1.0 - w_p) + float(tz) * w_p
            pad_inner_lock = np.maximum(pad_inner_lock, 1.0 - smoothstep((d_p - (float(r_val) + cell_pad_hu * 0.5)) / 96.0))
        if float(pass_clamp_mask.max()) > 0.0:
            heights = grade_clamp_along_mask(
                heights, world_width_hu, world_height_hu,
                np.clip(pass_clamp_mask * (1.0 - pad_inner_lock), 0.0, 1.0),
                max_slope_degrees=FORTRESS_PASS_MAX_SLOPE_DEG, iterations=clamp_iters,
            )

    # 12. Millimeter-exact architectural terrain fitting for ALL 4 fortress kits + final exact symmetry lock!
    if not has_custom_user_routes:
        heights = apply_fortress_architecture_fitting(
            heights, grid_x, grid_y, cplan,
            ridged_spine=ridged_spine,
            abyss_floor_min=abyss_floor_min,
            skip_slot_ids=frozenset(skip_slot_ids),
        )
    else:
        heights = grade_clamp_along_mask(
            heights, world_width_hu, world_height_hu,
            np.clip(corridor * 1.15 * (1.0 - pad_lock), 0.0, 1.0),
            max_slope_degrees=16.0, iterations=40,
        )
    # Smooth any residual 1-cell lightning-rod summit needles created by couloir erosion (high peaks >2000 HU only).
    for _ in range(6):
        nb_mean = 0.25 * (
            heights[:-2, 1:-1] + heights[2:, 1:-1] + heights[1:-1, :-2] + heights[1:-1, 2:]
        )
        center = heights[1:-1, 1:-1]
        spike = (center > 2000.0) & ((center - nb_mean) > 200.0)
        if not bool(spike.any()):
            break
        heights[1:-1, 1:-1] = np.where(spike, nb_mean + 200.0, center)
    heights = apply_terrain_symmetry(heights, sym_key)
    heights = np.maximum(heights, abyss_floor_min)

    # Playable intent mask: summit plateau, 5 corridors, infantry ledges, pockets, pads (strictly excludes abyss & viaduct chasm).
    spacing_x = world_width_hu / max(sampling.grid_width - 1, 1)
    spacing_y = world_height_hu / max(sampling.grid_height - 1, 1)
    gy, gx = np.gradient(heights, spacing_y, spacing_x)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    on_summit = (heights >= valley_z - 160.0) & (heights <= citadel_z + plan.gallery_offset_hu + 112.0)
    intent = (
        ((pass_weight >= 0.35) & (~gorge_protect))
        | (gallery_weight >= 0.45)
        | (basin_open >= 0.40)
        | (pad_lock >= 0.40)
        | ((slope_deg <= 24.0) & on_summit & (horn_env < 0.25))
    )
    for slot in plan.pocket_slots:
        intent = intent | (np.hypot(grid_x - slot.x, grid_y - slot.y) <= max(slot.width_hu, slot.depth_hu) * 0.6)
    if sym_key == "point":
        intent = intent | intent[::-1, ::-1]
    elif sym_key == "mirror_x":
        intent = intent | intent[:, ::-1]
    elif sym_key == "mirror_y":
        intent = intent | intent[::-1, :]
    return heights, np.asarray(intent, dtype=bool), None, ()


__all__ = [
    "MOUNTAIN_FORTRESS_ABYSS_Z_HU",
    "MOUNTAIN_FORTRESS_GALLERY_ELEVATION_HU",
    "MOUNTAIN_FORTRESS_GALLERY_WIDTH_HU",
    "MOUNTAIN_FORTRESS_OUTPOST_Z_HU",
    "MOUNTAIN_FORTRESS_PASS_MAX_SLOPE_DEG",
    "MOUNTAIN_FORTRESS_PASS_MIN_FLOOR_WIDTH_HU",
    "MOUNTAIN_FORTRESS_VALLEY_Z_HU",
    "MountainFortressLayoutPlan",
    "MountainFortressPocketSlot",
    "generate_mountain_fortress",
    "plan_mountain_fortress_layout",
]
