"""Organic 4-tier alpine erosion layout planner for ``Mountain Fortress`` (v3).

Defines the deterministic, 180-degree point-symmetric spatial blueprint for the
4-tier high-alpine mountain range (core ``Z_HF = Z_VMF - 1024.0 HU``):
- Tier 0 (``376`` / ``1400``): incised SW & NE glacier canyons (``~1800x1800 HU`` ice floor).
- Tier 1 (``680`` / ``1704``): enclosed BE & NF glacial cirques (``~3000x2800 HU`` floor).
- Tier 2 (``1016`` / ``2040`` + ``1144`` / ``2168``): stepped mid-terraces & rock pulpits.
- Tier 3A (``1296`` / ``2320``): exposed NW & SE high-pass bands + wildwater viaduct gorges.
- Tier 3B (``1456`` / ``2480``): multi-peaked central summit massif framing ``~1900x1900 HU``.
- 8 natural eroded transverse mountain-ridge saddles (``540..620 HU`` thick) at zone boundaries.

Pure Core + NumPy: zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..layout import Base, EndpointKind, Faction, Point2D, Route, RouteEndpoint, RouteType, SymmetryMode
from ..project_state import DEFAULT_EXPORT_Z_OFFSET_HU, ProjectState
from ..seamless_live_workflow import CLEAN_CANVAS_GEOLOGY_PROFILE, is_clean_canvas_profile
from ..terrain_settings import TerrainSettings, TerrainStyle, WallShape
from .alpine_fortress_layout import resolve_fortress_axis, uv_to_world

MOUNTAIN_FORTRESS_PROFILE_DEFAULT: str = "default"
MOUNTAIN_FORTRESS_PROFILE_FOUR_TIER: str = "four_tier_alpine"
_FOUR_TIER_ALIASES: frozenset[str] = frozenset({
    "four_tier", "four_tier_alpine", "4_tier", "4tier", "v3", "v3_four_tier", "alpine_four_tier",
})

FOUR_TIER_ABYSS_Z_HU: float = -1180.0
FOUR_TIER_ABYSS_KILL_VMF_Z_HU: float = 1050.0
FOUR_TIER_GLACIER_Z_HU: float = 376.0
FOUR_TIER_BASE_Z_HU: float = 680.0
FOUR_TIER_MID_PASS_Z_HU: float = 1016.0
FOUR_TIER_MID_SHOULDER_Z_HU: float = 1144.0
FOUR_TIER_HIGH_PASS_Z_HU: float = 1296.0
FOUR_TIER_SUMMIT_Z_HU: float = 1456.0
FOUR_TIER_MAX_ROAD_SLOPE_DEG: float = 13.5


def normalize_mountain_fortress_profile(raw: str | None) -> str:
    """Normalize a ``geology_profile`` string to ``'default'`` or ``'four_tier_alpine'``."""

    if raw is None:
        return MOUNTAIN_FORTRESS_PROFILE_DEFAULT
    key = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    if not key or key in ("default", "five_chamber", "5_chamber", "v2", "legacy"):
        return MOUNTAIN_FORTRESS_PROFILE_DEFAULT
    if key in _FOUR_TIER_ALIASES:
        return MOUNTAIN_FORTRESS_PROFILE_FOUR_TIER
    if is_clean_canvas_profile(key):
        return CLEAN_CANVAS_GEOLOGY_PROFILE
    raise ValueError(
        f"Unsupported mountain_fortress geology_profile {raw!r}; "
        "expected 'default', 'four_tier_alpine', or 'clean_canvas'"
    )


def is_four_tier_alpine_profile(raw: str | None) -> bool:
    """Return True when ``raw`` selects the 4-tier organic alpine erosion geology."""

    if raw is None:
        return False
    return str(raw).strip().lower().replace("-", "_").replace(" ", "_") in _FOUR_TIER_ALIASES


@dataclass(frozen=True)
class FourTierRoadSpec:
    road_id: str
    points_xy: tuple[Point2D, ...]
    points_z_hu: tuple[float, ...]
    half_width_hu: float
    bank_width_hu: float
    is_main: bool = True


@dataclass(frozen=True)
class FourTierRidgeSaddleSpec:
    saddle_id: str
    center_xy: Point2D
    ridge_p0_xy: Point2D
    ridge_p1_xy: Point2D
    thickness_hu: float
    road_z_hu: float
    crest_boost_hu: float
    pass_notch_half_w_hu: float = 310.0


@dataclass(frozen=True)
class FourTierGorgeSpec:
    gorge_id: str
    crossing_xy: Point2D
    gorge_points_xy: tuple[Point2D, ...]
    half_width_hu: float
    floor_z_hu: float
    cornice_z_hu: float


@dataclass(frozen=True)
class FourTierAlpinePlan:
    axis_cos: float
    axis_sin: float
    span_u_hu: float
    span_v_hu: float
    scale: float
    be_center_xy: Point2D
    nf_center_xy: Point2D
    glacier_centers_xy: tuple[Point2D, Point2D]
    mid_terrace_centers_xy: tuple[Point2D, Point2D]
    mid_shoulder_centers_xy: tuple[Point2D, ...]
    high_pass_anchors_xy: tuple[Point2D, Point2D]
    summit_center_xy: Point2D
    roads: tuple[FourTierRoadSpec, ...]
    ridge_saddles: tuple[FourTierRidgeSaddleSpec, ...]
    viaduct_gorges: tuple[FourTierGorgeSpec, ...]

    @property
    def all_road_polylines(self) -> tuple[tuple[Point2D, ...], ...]:
        return tuple(r.points_xy for r in self.roads)


def _catmull_rom_resample(
    uvz: Sequence[tuple[float, float, float]], *, samples_per_seg: int = 4,
) -> tuple[tuple[float, float, float], ...]:
    pts = list(uvz)
    n = len(pts)
    if n < 3 or samples_per_seg <= 1:
        return tuple(pts)
    out: list[tuple[float, float, float]] = []
    for i in range(n - 1):
        p0, p1, p2, p3 = pts[max(0, i - 1)], pts[i], pts[i + 1], pts[min(n - 1, i + 2)]
        steps = samples_per_seg if i < n - 2 else samples_per_seg + 1
        z_lo, z_hi = min(p1[2], p2[2]), max(p1[2], p2[2])
        for k in range(steps):
            t = k / float(samples_per_seg)
            t2, t3 = t * t, t * t * t
            vals = [
                0.5 * (
                    2.0 * p1[c] + (-p0[c] + p2[c]) * t
                    + (2.0 * p0[c] - 5.0 * p1[c] + 4.0 * p2[c] - p3[c]) * t2
                    + (-p0[c] + 3.0 * p1[c] - 3.0 * p2[c] + p3[c]) * t3
                )
                for c in range(3)
            ]
            out.append((float(vals[0]), float(vals[1]), max(z_lo, min(z_hi, float(vals[2])))))
    return tuple(out)


def _mirror_uvz(uvz: Sequence[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    return [(-u, -v, z) for u, v, z in reversed(uvz)]


def plan_four_tier_alpine_layout(
    world_width_hu: float,
    world_height_hu: float,
    *,
    base_points: tuple[Point2D, ...] = (),
    relief_scale_hu: float = 1920.0,
) -> FourTierAlpinePlan:
    """Deterministically plan the 180-degree symmetric 4-tier organic alpine layout & 8 saddles."""

    del relief_scale_hu
    cos_a, sin_a, span_u, span_v = resolve_fortress_axis(world_width_hu, world_height_hu, base_points)
    half_u, half_v = span_u * 0.5, span_v * 0.5
    sc = min(half_u, half_v) / 12288.0

    def _pt(u: float, v: float) -> Point2D:
        p = uv_to_world(u, v, cos_a, sin_a)
        return Point2D(round(p.x, 2), round(p.y, 2))

    be_u, nf_u = -8192.0 * sc, 8192.0 * sc
    if len(base_points) >= 2:
        r_be = max(-0.74 * half_u, min(-0.56 * half_u, base_points[0].x * cos_a + base_points[0].y * sin_a))
        r_nf = min(0.74 * half_u, max(0.56 * half_u, base_points[1].x * cos_a + base_points[1].y * sin_a))
        sym_u = 0.5 * (abs(r_be) + abs(r_nf))
        be_u, nf_u = -sym_u, sym_u

    z0, z1, z2 = FOUR_TIER_GLACIER_Z_HU, FOUR_TIER_BASE_Z_HU, FOUR_TIER_MID_PASS_Z_HU
    z3a, z3b = FOUR_TIER_HIGH_PASS_Z_HU, FOUR_TIER_SUMMIT_Z_HU

    north_ctrl: list[tuple[float, float, float]] = [
        (be_u, 0.0, z1), (-7350.0 * sc, 1550.0 * sc, 720.0), (-6450.0 * sc, 3350.0 * sc, 940.0),
        (-5650.0 * sc, 5250.0 * sc, 1170.0), (-4150.0 * sc, 6550.0 * sc, z3a),
        (-2850.0 * sc, 6920.0 * sc, z3a), (-1250.0 * sc, 6800.0 * sc, z3a), (150.0 * sc, 6550.0 * sc, z3a),
        (1850.0 * sc, 6850.0 * sc, 1140.0), (3650.0 * sc, 7050.0 * sc, 920.0),
        (5350.0 * sc, 6550.0 * sc, 680.0), (5750.0 * sc, 5350.0 * sc, 480.0),
        (4600.0 * sc, 4850.0 * sc, z0), (6250.0 * sc, 3750.0 * sc, 470.0),
        (7350.0 * sc, 2100.0 * sc, 610.0), (nf_u, 0.0, z1),
    ]
    center_half: list[tuple[float, float, float]] = [
        (be_u, 0.0, z1), (-6850.0 * sc, 380.0 * sc, z1 + 12.0), (-5850.0 * sc, 520.0 * sc, 855.0),
        (-4650.0 * sc, 720.0 * sc, z2), (-3550.0 * sc, 180.0 * sc, z2 + 14.0),
        (-2250.0 * sc, -380.0 * sc, 1235.0), (-1050.0 * sc, -240.0 * sc, 1430.0), (0.0, 0.0, z3b),
    ]
    sw_conn_ctrl: list[tuple[float, float, float]] = [
        (-4600.0 * sc, -4850.0 * sc, z0), (-3550.0 * sc, -4250.0 * sc, 450.0),
        (-2650.0 * sc, -2950.0 * sc, 690.0), (-3050.0 * sc, -1450.0 * sc, 885.0),
        (-3550.0 * sc, 180.0 * sc, z2 + 14.0),
    ]
    nw_spur_ctrl: list[tuple[float, float, float]] = [
        (0.0, 0.0, z3b), (250.0 * sc, 1550.0 * sc, 1435.0), (650.0 * sc, 3350.0 * sc, 1365.0),
        (550.0 * sc, 5100.0 * sc, 1320.0), (150.0 * sc, 6550.0 * sc, z3a),
    ]

    def _road(rid: str, ctrl: Sequence[tuple[float, float, float]], hw: float, bw: float, *, main: bool) -> FourTierRoadSpec:
        dense = _catmull_rom_resample(ctrl, samples_per_seg=4)
        return FourTierRoadSpec(
            rid, tuple(_pt(u, v) for u, v, _ in dense), tuple(round(z, 2) for _, _, z in dense),
            hw * sc, bw * sc, main,
        )

    roads = (
        _road("route_north_high_pass", north_ctrl, 350.0, 240.0, main=True),
        _road("route_south_high_pass", _mirror_uvz(north_ctrl), 350.0, 240.0, main=True),
        _road("route_center_summit_pass", center_half + _mirror_uvz(center_half[:-1]), 360.0, 250.0, main=True),
        _road("route_sw_glacier_connector", sw_conn_ctrl, 310.0, 220.0, main=False),
        _road("route_ne_glacier_connector", [(-u, -v, z) for u, v, z in sw_conn_ctrl], 310.0, 220.0, main=False),
        _road("route_nw_summit_spur", nw_spur_ctrl, 290.0, 200.0, main=False),
        _road("route_se_summit_spur", [(-u, -v, z) for u, v, z in nw_spur_ctrl], 290.0, 200.0, main=False),
    )

    saddle_pairs = (
        ("saddle_be_mid_pass", "saddle_nf_mid_pass", (-5850.0, 520.0), (-5450.0, 2550.0), (-6250.0, -1750.0), 580.0, 880.0, 620.0),
        ("saddle_be_high_climb", "saddle_nf_high_climb", (-6450.0, 3350.0), (-8650.0, 4150.0), (-4550.0, 2550.0), 560.0, 960.0, 580.0),
        ("saddle_west_summit", "saddle_east_summit", (-2250.0, -380.0), (-1550.0, 1650.0), (-2950.0, -1950.0), 600.0, 1235.0, 640.0),
        ("saddle_sw_glacier_throat", "saddle_ne_glacier_throat", (-2650.0, -2950.0), (-4350.0, -2250.0), (-1050.0, -3750.0), 580.0, 745.0, 610.0),
    )
    saddles: list[FourTierRidgeSaddleSpec] = []
    for id_a, id_b, c_uv, p0_uv, p1_uv, thick, rz, boost in saddle_pairs:
        for sid, sgn in ((id_a, 1.0), (id_b, -1.0)):
            saddles.append(
                FourTierRidgeSaddleSpec(
                    sid, _pt(sgn * c_uv[0] * sc, sgn * c_uv[1] * sc),
                    _pt(sgn * p0_uv[0] * sc, sgn * p0_uv[1] * sc),
                    _pt(sgn * p1_uv[0] * sc, sgn * p1_uv[1] * sc),
                    thick * sc, rz, boost, 310.0 * sc,
                )
            )

    nw_gorge_uv = (
        (-1650.0 * sc, 4900.0 * sc), (-1920.0 * sc, 5950.0 * sc), (-2050.0 * sc, 6900.0 * sc),
        (-2220.0 * sc, 8450.0 * sc), (-2450.0 * sc, 10800.0 * sc),
    )
    viaduct_gorges = (
        FourTierGorgeSpec("gorge_nw_viaduct", _pt(-2050.0 * sc, 6900.0 * sc), tuple(_pt(u, v) for u, v in nw_gorge_uv), 360.0 * sc, -780.0, z3a),
        FourTierGorgeSpec("gorge_se_viaduct", _pt(2050.0 * sc, -6900.0 * sc), tuple(_pt(-u, -v) for u, v in nw_gorge_uv), 360.0 * sc, -780.0, z3a),
    )
    return FourTierAlpinePlan(
        axis_cos=cos_a, axis_sin=sin_a, span_u_hu=span_u, span_v_hu=span_v, scale=sc,
        be_center_xy=_pt(be_u, 0.0), nf_center_xy=_pt(nf_u, 0.0),
        glacier_centers_xy=(_pt(-4600.0 * sc, -4850.0 * sc), _pt(4600.0 * sc, 4850.0 * sc)),
        mid_terrace_centers_xy=(_pt(-4350.0 * sc, 550.0 * sc), _pt(4350.0 * sc, -550.0 * sc)),
        mid_shoulder_centers_xy=(
            _pt(-4150.0 * sc, 2150.0 * sc), _pt(4150.0 * sc, -2150.0 * sc),
            _pt(-3750.0 * sc, -1750.0 * sc), _pt(3750.0 * sc, 1750.0 * sc),
        ),
        high_pass_anchors_xy=(_pt(-3550.0 * sc, 6750.0 * sc), _pt(3550.0 * sc, -6750.0 * sc)),
        summit_center_xy=_pt(0.0, 0.0),
        roads=roads, ridge_saddles=tuple(saddles), viaduct_gorges=viaduct_gorges,
    )


def build_four_tier_mountain_fortress_state(
    *,
    seed: int = 77,
    width_hu: float = 24576.0,
    height_hu: float = 24576.0,
    symmetry_mode: SymmetryMode = SymmetryMode.POINT_180,
    map_name: str | None = None,
    populate_structures: bool = True,
) -> ProjectState:
    """Build a canonical 4-tier organic alpine ``Mountain Fortress`` :class:`ProjectState`."""

    w, h = float(width_hu), float(height_hu)
    sc = min(w, h) / 24576.0
    base_r = min(1350.0, min(w, h) * 0.065)
    be = Base(Faction.BE, -8192.0 * sc, 0.0, radius_hu=base_r)
    nf = Base(Faction.NF, 8192.0 * sc, 0.0, radius_hu=base_r)
    plan = plan_four_tier_alpine_layout(w, h, base_points=(Point2D(be.x, be.y), Point2D(nf.x, nf.y)))
    be_ep, nf_ep = RouteEndpoint(EndpointKind.BASE, Faction.BE.value), RouteEndpoint(EndpointKind.BASE, Faction.NF.value)
    b2b = frozenset({"route_north_high_pass", "route_south_high_pass", "route_center_summit_pass"})
    routes = tuple(
        Route(
            route_id=r.road_id,
            route_type=RouteType.MAIN if r.is_main else RouteType.SIDE,
            points=r.points_xy[::2] if r.points_xy[::2][-1] == r.points_xy[-1] else (*r.points_xy[::2], r.points_xy[-1]),
            width_hu=round(r.half_width_hu * 2.0, 1),
            start_endpoint=be_ep if r.road_id in b2b else None,
            end_endpoint=nf_ep if r.road_id in b2b else None,
        )
        for r in plan.roads
    )
    ts = TerrainSettings(
        style=TerrainStyle.MOUNTAIN_FORTRESS,
        geology_profile=MOUNTAIN_FORTRESS_PROFILE_FOUR_TIER,
        wall_shape=WallShape.CLIFF,
        terrain_height_hu=1920.0,
        wall_roughness_hu=420.0,
        wall_erosion_hu=280.0,
        wall_terrace_hu=180.0,
        edge_ridge_hu=640.0,
        floor_hills_hu=72.0,
        floor_relief_hu=140.0,
        floor_relief_wavelength_hu=3840.0,
        smoothing_sigma_hu=72.0,
        base_pad_radius_hu=base_r,
        resource_pad_radius_hu=512.0,
        ground_patch_strength=0.0,
        cover_density=0.78 if populate_structures else 0.0,
        tree_amount=1.4 if populate_structures else 0.0,
        rock_amount=1.1 if populate_structures else 0.0,
        bush_amount=0.8 if populate_structures else 0.0,
        field_tree_amount=0.35 if populate_structures else 0.0,
    )
    return ProjectState(
        map_name=map_name or f"emp_mountain_fortress_v3_s{int(seed)}",
        seed=int(seed), map_width_hu=w, map_height_hu=h, be_base=be, nf_base=nf,
        resources=(), routes=routes, symmetry_mode=symmetry_mode,
        terrain_settings=ts, export_disp_power=3, export_z_offset_hu=DEFAULT_EXPORT_Z_OFFSET_HU,
    )


def four_tier_road_gorge_distance(
    grid_x: np.ndarray, grid_y: np.ndarray, gorges: Sequence[FourTierGorgeSpec],
) -> np.ndarray:
    """Return minimum world XY distance (HU) from every cell to any viaduct gorge centerline."""

    best_sq = np.full(grid_x.shape, np.inf, dtype=np.float64)
    for gorge in gorges:
        pts = gorge.gorge_points_xy
        for a, b in zip(pts, pts[1:]):
            ax, ay, bx, by = float(a.x), float(a.y), float(b.x), float(b.y)
            dx, dy = bx - ax, by - ay
            len_sq = dx * dx + dy * dy
            if len_sq <= 1e-12:
                d_sq = (grid_x - ax) ** 2 + (grid_y - ay) ** 2
            else:
                t = np.clip(((grid_x - ax) * dx + (grid_y - ay) * dy) / len_sq, 0.0, 1.0)
                d_sq = (grid_x - (ax + t * dx)) ** 2 + (grid_y - (ay + t * dy)) ** 2
            best_sq = np.minimum(best_sq, d_sq)
    return np.sqrt(best_sq)


__all__ = [
    "FOUR_TIER_ABYSS_KILL_VMF_Z_HU", "FOUR_TIER_ABYSS_Z_HU", "FOUR_TIER_BASE_Z_HU",
    "FOUR_TIER_GLACIER_Z_HU", "FOUR_TIER_HIGH_PASS_Z_HU", "FOUR_TIER_MAX_ROAD_SLOPE_DEG",
    "FOUR_TIER_MID_PASS_Z_HU", "FOUR_TIER_MID_SHOULDER_Z_HU", "FOUR_TIER_SUMMIT_Z_HU",
    "MOUNTAIN_FORTRESS_PROFILE_DEFAULT", "MOUNTAIN_FORTRESS_PROFILE_FOUR_TIER",
    "FourTierAlpinePlan", "FourTierGorgeSpec", "FourTierRidgeSaddleSpec", "FourTierRoadSpec",
    "build_four_tier_mountain_fortress_state", "four_tier_road_gorge_distance",
    "is_four_tier_alpine_profile", "normalize_mountain_fortress_profile", "plan_four_tier_alpine_layout",
]
