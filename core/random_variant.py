"""Deterministic landscape-aware random layout & verified seed selection (D-159).

Provides two pure-core building blocks used by the GUI ``Random`` button and CLI/tests:

1. :func:`generate_random_layout` creates a symmetric, well-connected Empires layout
   tailored to the active :class:`TerrainStyle` (Islands archipelago, Coast bays +
   inland passes, Canyon corridors, Highlands tactical plateaus, Mesa armor flanks)
   for an empty map (or untouched auto-generated map).  User-drawn layouts are never
   mutated unless the caller explicitly asks for a generated layout.
2. :func:`evaluate_seed` and :func:`pick_random_variant` test candidate seeds at
   exact export resolution (Preview = Export, AGENTS §5.6) using hard measurable
   playability checks (no arbitrary quality score, AGENTS §5.7): terrain connectivity,
   resource reachability, route slope threshold, and—for water styles—dry pads/routes
   plus healthy ocean coverage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .analysis.layout_analyzer import analyze_layout
from .analysis.terrain_analyzer import analyze_terrain
from .layout import (
    Base,
    BuildPlot,
    Faction,
    Junction,
    Point2D,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
)
from .project_state import ProjectState
from .terrain.archetypes import has_water_style
from .terrain.generator import generate_terrain
from .terrain.heightfield import GridSampling
from .terrain.noise import _rng
from .terrain_settings import TerrainStyle
from .validation import ensure_valid

DEFAULT_MAX_CANDIDATES = 6
SEED_MIN = 100_000
SEED_MAX = 999_999

# Hard measurable water coverage bounds for water-bearing landscapes.
_WATER_FRACTION_BOUNDS: dict[TerrainStyle, tuple[float, float]] = {
    TerrainStyle.ISLANDS: (0.24, 0.84),
    TerrainStyle.COAST: (0.10, 0.62),
}


def has_layout(state: ProjectState) -> bool:
    """Return True when ``state`` contains any placed gameplay layout element."""

    return bool(
        state.be_base is not None
        or state.nf_base is not None
        or state.resources
        or state.junctions
        or state.routes
        or state.build_plots
    )


def layout_signature(
    state: ProjectState,
) -> tuple[
    Base | None,
    Base | None,
    tuple[Resource, ...],
    tuple[Junction, ...],
    tuple[Route, ...],
    tuple[BuildPlot, ...],
]:
    """Return an exact immutable value tuple identifying the current gameplay layout."""

    return (
        state.be_base,
        state.nf_base,
        state.resources,
        state.junctions,
        state.routes,
        state.build_plots,
    )


@dataclass(frozen=True)
class SeedVerification:
    """Measurable hard playability checks for one candidate seed (no combined score)."""

    seed: int
    terrain_connected: bool | None
    unreachable_resource_count: int
    max_route_slope_deg: float
    slope_limit_deg: float
    pads_dry: bool
    water_fraction: float | None
    water_in_range: bool
    passed: bool

    def failure_key(self) -> tuple[int, int, int, int, float]:
        """Lexicographic fallback ordering when no candidate passes every hard check."""

        return (
            0 if self.terrain_connected is not False else 1,
            int(self.unreachable_resource_count),
            0 if self.pads_dry else 1,
            0 if self.water_in_range else 1,
            float(self.max_route_slope_deg),
        )


@dataclass(frozen=True)
class RandomVariantResult:
    """Result of selecting a verified random variant (seed and optional generated layout)."""

    state: ProjectState
    seed: int
    layout_generated: bool
    verification: SeedVerification
    candidates_tested: int


def _clamp_point(x: float, y: float, half_w: float, half_h: float, margin_x: float, margin_y: float) -> Point2D:
    max_x = max(64.0, half_w - margin_x)
    max_y = max(64.0, half_h - margin_y)
    return Point2D(
        round(max(-max_x, min(max_x, float(x))), 1),
        round(max(-max_y, min(max_y, float(y))), 1),
    )


def _curved_route(
    route_id: str,
    route_type: RouteType,
    start: Point2D,
    end: Point2D,
    start_endpoint: RouteEndpoint,
    end_endpoint: RouteEndpoint,
    width_hu: float,
    bend_offset_hu: float,
    half_w: float,
    half_h: float,
    margin_x: float,
    margin_y: float,
    *,
    samples: int = 7,
) -> Route:
    """Build a smooth quadratic-Bezier route with matching sparse 3-point control handles."""

    dx = end.x - start.x
    dy = end.y - start.y
    length = math.hypot(dx, dy)
    if length < 1.0 or abs(bend_offset_hu) < 32.0:
        pts = (start, end)
        return Route(
            route_id=route_id,
            route_type=route_type,
            points=pts,
            width_hu=width_hu,
            start_endpoint=start_endpoint,
            end_endpoint=end_endpoint,
            control_points=pts,
        )

    nx = -dy / length
    ny = dx / length
    mid = _clamp_point(
        0.5 * (start.x + end.x) + nx * bend_offset_hu,
        0.5 * (start.y + end.y) + ny * bend_offset_hu,
        half_w,
        half_h,
        margin_x,
        margin_y,
    )
    # Quadratic Bezier control point so the midpoint at t=0.5 passes through `mid`.
    ctrl_x = 2.0 * mid.x - 0.5 * (start.x + end.x)
    ctrl_y = 2.0 * mid.y - 0.5 * (start.y + end.y)

    points: list[Point2D] = [start]
    for idx in range(1, samples - 1):
        t = idx / (samples - 1)
        omt = 1.0 - t
        px = omt * omt * start.x + 2.0 * omt * t * ctrl_x + t * t * end.x
        py = omt * omt * start.y + 2.0 * omt * t * ctrl_y + t * t * end.y
        pt = _clamp_point(px, py, half_w, half_h, margin_x * 0.7, margin_y * 0.7)
        if pt != points[-1]:
            points.append(pt)
    if end != points[-1]:
        points.append(end)
    if len(points) < 2:
        points = [start, end]
    controls = (start, mid, end) if mid != start and mid != end else (start, end)
    return Route(
        route_id=route_id,
        route_type=route_type,
        points=tuple(points),
        width_hu=round(width_hu, 1),
        start_endpoint=start_endpoint,
        end_endpoint=end_endpoint,
        control_points=controls,
    )


def _mirror_point_x(pt: Point2D) -> Point2D:
    return Point2D(round(-pt.x, 1), round(pt.y, 1))


def _invert_point(pt: Point2D) -> Point2D:
    return Point2D(round(-pt.x, 1), round(-pt.y, 1))


def _route_widths_for_map(width_hu: float, height_hu: float, style: TerrainStyle) -> tuple[float, float]:
    scale = min(width_hu, height_hu) / 16384.0
    scale = max(0.55, min(1.25, scale))
    if style is TerrainStyle.ISLANDS:
        # Distinct sandy causeways / tidal spits linking archipelago islands.
        main_w = max(448.0, min(768.0, round(640.0 * scale / 32.0) * 32.0))
        flank_w = max(384.0, min(608.0, round(512.0 * scale / 32.0) * 32.0))
    elif style is TerrainStyle.MESA:
        # Wide open desert armor corridors.
        main_w = max(576.0, min(1024.0, round(864.0 * scale / 32.0) * 32.0))
        flank_w = max(480.0, min(832.0, round(704.0 * scale / 32.0) * 32.0))
    else:
        main_w = max(512.0, min(960.0, round(768.0 * scale / 32.0) * 32.0))
        flank_w = max(416.0, min(768.0, round(608.0 * scale / 32.0) * 32.0))
    return float(main_w), float(flank_w)


def _build_islands_layout(
    width_hu: float,
    height_hu: float,
    rng: np.random.Generator,
) -> tuple[Base, Base, tuple[Resource, ...], tuple[Junction, ...], tuple[Route, ...]]:
    """Point-symmetric tropical archipelago: harbor islands, central/flank atolls & curved causeways."""

    half_w = width_hu / 2.0
    half_h = height_hu / 2.0
    # Leave generous 360-degree ocean around outer islands.
    margin_x = max(1450.0, width_hu * 0.145)
    margin_y = max(1150.0, height_hu * 0.165)
    tiny = min(width_hu, height_hu) < 8192.0
    main_w, flank_w = _route_widths_for_map(width_hu, height_hu, TerrainStyle.ISLANDS)

    # Seed-varied diagonal harbor orientation with generous outer sea margin for natural capes/bays.
    bx = -half_w * float(rng.uniform(0.56, 0.64))
    by = half_h * float(rng.uniform(-0.34, 0.34))
    be_pt = _clamp_point(bx, by, half_w, half_h, margin_x, margin_y)
    nf_pt = _invert_point(be_pt)
    be_base = Base(Faction.BE, be_pt.x, be_pt.y)
    nf_base = Base(Faction.NF, nf_pt.x, nf_pt.y)

    be_ep = RouteEndpoint.base(Faction.BE)
    nf_ep = RouteEndpoint.base(Faction.NF)

    topology = int(rng.integers(0, 3)) if not tiny else int(rng.integers(0, 2))
    junctions: list[Junction] = []
    resources: list[Resource] = []
    routes: list[Route] = []
    rid = 0

    def add_route(
        rtype: RouteType,
        p1: Point2D,
        p2: Point2D,
        ep1: RouteEndpoint,
        ep2: RouteEndpoint,
        w: float,
        bend: float,
    ) -> None:
        nonlocal rid
        rid += 1
        routes.append(
            _curved_route(
                f"route-{rid:02d}",
                rtype,
                p1,
                p2,
                ep1,
                ep2,
                w,
                bend,
                half_w,
                half_h,
                margin_x * 0.8,
                margin_y * 0.8,
            )
        )

    bend_scale = min(width_hu, height_hu) * 0.055

    if topology == 0:
        # 1. Central volcanic hub island + twin symmetric flank atolls (clean spacious straits!).
        c_pt = Point2D(0.0, 0.0)
        f_sign = 1.0 if float(rng.random()) < 0.5 else -1.0
        f_pt = _clamp_point(
            -half_w * float(rng.uniform(0.08, 0.24)),
            f_sign * half_h * float(rng.uniform(0.50, 0.64)),
            half_w,
            half_h,
            margin_x,
            margin_y,
        )
        f_opp = _invert_point(f_pt)

        j_center = Junction("junction-center", c_pt.x, c_pt.y)
        j_west = Junction("junction-atoll-west", f_pt.x, f_pt.y)
        j_east = Junction("junction-atoll-east", f_opp.x, f_opp.y)
        junctions.extend((j_center, j_west, j_east))

        b1 = float(rng.uniform(-1.0, 1.0)) * bend_scale
        b2 = float(rng.uniform(0.55, 1.25)) * bend_scale * f_sign
        # 3 clean island-hopping lanes (center causeway + north atoll loop + south atoll loop) -> wide open sea!
        add_route(RouteType.MAIN, be_pt, c_pt, be_ep, RouteEndpoint.junction(j_center.junction_id), main_w, b1)
        add_route(RouteType.MAIN, c_pt, nf_pt, RouteEndpoint.junction(j_center.junction_id), nf_ep, main_w, b1)
        add_route(RouteType.SIDE, be_pt, f_pt, be_ep, RouteEndpoint.junction(j_west.junction_id), flank_w, b2)
        add_route(RouteType.SIDE, f_pt, nf_pt, RouteEndpoint.junction(j_west.junction_id), nf_ep, flank_w, b2 * 0.85)
        add_route(RouteType.SIDE, nf_pt, f_opp, nf_ep, RouteEndpoint.junction(j_east.junction_id), flank_w, b2)
        add_route(RouteType.SIDE, f_opp, be_pt, RouteEndpoint.junction(j_east.junction_id), be_ep, flank_w, b2 * 0.85)

        # Well-spaced resource outposts tucked on harbor capes & flank atoll shoulders (keeps channels open!).
        home_r = _clamp_point(
            be_pt.x * 0.82,
            be_pt.y - f_sign * half_h * float(rng.uniform(0.30, 0.42)),
            half_w,
            half_h,
            margin_x,
            margin_y,
        )
        res_pairs = [(home_r, _invert_point(home_r))]
        if not tiny:
            flank_r = _clamp_point(
                f_pt.x + half_w * float(rng.uniform(0.08, 0.16)),
                f_pt.y * 0.90,
                half_w,
                half_h,
                margin_x,
                margin_y,
            )
            res_pairs.append((flank_r, _invert_point(flank_r)))

        for pair_idx, (rp_be, rp_nf) in enumerate(res_pairs, start=1):
            r_be = Resource(f"resource-{pair_idx * 2 - 1:02d}", rp_be.x, rp_be.y)
            r_nf = Resource(f"resource-{pair_idx * 2:02d}", rp_nf.x, rp_nf.y)
            resources.extend((r_be, r_nf))
            if pair_idx == 1:
                add_route(RouteType.SIDE, be_pt, rp_be, be_ep, RouteEndpoint.resource(r_be.resource_id), flank_w, -b1 * 0.4)
                add_route(RouteType.SIDE, nf_pt, rp_nf, nf_ep, RouteEndpoint.resource(r_nf.resource_id), flank_w, -b1 * 0.4)
            else:
                add_route(RouteType.SIDE, f_pt, rp_be, RouteEndpoint.junction(j_west.junction_id), RouteEndpoint.resource(r_be.resource_id), flank_w, 0.0)
                add_route(RouteType.SIDE, f_opp, rp_nf, RouteEndpoint.junction(j_east.junction_id), RouteEndpoint.resource(r_nf.resource_id), flank_w, 0.0)

    elif topology == 1:
        # 2. Twin-strait archipelago: wide open turquoise lagoon between two mid-strait islands!
        strait_x = half_w * float(rng.uniform(0.10, 0.22))
        strait_y = half_h * float(rng.uniform(0.38, 0.54))
        sign = 1.0 if float(rng.random()) < 0.5 else -1.0
        n_pt = _clamp_point(-strait_x * 0.65, sign * strait_y, half_w, half_h, margin_x, margin_y)
        s_pt = _invert_point(n_pt)

        j_north = Junction("junction-strait-1", n_pt.x, n_pt.y)
        j_south = Junction("junction-strait-2", s_pt.x, s_pt.y)
        junctions.extend((j_north, j_south))

        b_outer = float(rng.uniform(0.55, 1.25)) * bend_scale * sign
        b_cross = float(rng.uniform(-0.8, 0.8)) * bend_scale
        add_route(RouteType.MAIN, be_pt, n_pt, be_ep, RouteEndpoint.junction(j_north.junction_id), main_w, b_outer)
        add_route(RouteType.MAIN, n_pt, nf_pt, RouteEndpoint.junction(j_north.junction_id), nf_ep, main_w, b_outer * 0.85)
        add_route(RouteType.MAIN, nf_pt, s_pt, nf_ep, RouteEndpoint.junction(j_south.junction_id), main_w, b_outer)
        add_route(RouteType.MAIN, s_pt, be_pt, RouteEndpoint.junction(j_south.junction_id), be_ep, main_w, b_outer * 0.85)
        add_route(RouteType.SIDE, n_pt, s_pt, RouteEndpoint.junction(j_north.junction_id), RouteEndpoint.junction(j_south.junction_id), flank_w, b_cross)

        # Resource islets attached cleanly to home harbor & mid-strait island shoulders.
        r1_be = _clamp_point(be_pt.x * 0.72, -sign * half_h * float(rng.uniform(0.34, 0.46)), half_w, half_h, margin_x, margin_y)
        r2_be = _clamp_point(n_pt.x + half_w * 0.14, n_pt.y + sign * half_h * 0.10, half_w, half_h, margin_x, margin_y)
        pairs = [(r1_be, _invert_point(r1_be))]
        if not tiny:
            pairs.append((r2_be, _invert_point(r2_be)))
        for idx, (rp_be, rp_nf) in enumerate(pairs, start=1):
            rb = Resource(f"resource-{idx * 2 - 1:02d}", rp_be.x, rp_be.y)
            rn = Resource(f"resource-{idx * 2:02d}", rp_nf.x, rp_nf.y)
            resources.extend((rb, rn))
            if idx == 1:
                add_route(RouteType.SIDE, be_pt, rp_be, be_ep, RouteEndpoint.resource(rb.resource_id), flank_w, -b_outer * 0.4)
                add_route(RouteType.SIDE, nf_pt, rp_nf, nf_ep, RouteEndpoint.resource(rn.resource_id), flank_w, -b_outer * 0.4)
            else:
                add_route(RouteType.SIDE, n_pt, rp_be, RouteEndpoint.junction(j_north.junction_id), RouteEndpoint.resource(rb.resource_id), flank_w, 0.0)
                add_route(RouteType.SIDE, s_pt, rp_nf, RouteEndpoint.junction(j_south.junction_id), RouteEndpoint.resource(rn.resource_id), flank_w, 0.0)

    else:
        # 3. Ring-atoll archipelago: 4 outer islands framing a wide open turquoise lagoon!
        ax = half_w * float(rng.uniform(0.24, 0.34))
        ay = half_h * float(rng.uniform(0.50, 0.62))
        nw = _clamp_point(-ax, ay, half_w, half_h, margin_x, margin_y)
        ne = _clamp_point(ax * 0.76, ay * 0.88, half_w, half_h, margin_x, margin_y)
        se = _invert_point(nw)
        sw = _invert_point(ne)

        j_nw = Junction("junction-ring-nw", nw.x, nw.y)
        j_ne = Junction("junction-ring-ne", ne.x, ne.y)
        j_se = Junction("junction-ring-se", se.x, se.y)
        j_sw = Junction("junction-ring-sw", sw.x, sw.y)
        junctions.extend((j_nw, j_ne, j_se, j_sw))

        b = float(rng.uniform(0.5, 1.05)) * bend_scale
        add_route(RouteType.MAIN, be_pt, nw, be_ep, RouteEndpoint.junction(j_nw.junction_id), main_w, b)
        add_route(RouteType.MAIN, nw, ne, RouteEndpoint.junction(j_nw.junction_id), RouteEndpoint.junction(j_ne.junction_id), main_w, b * 0.75)
        add_route(RouteType.MAIN, ne, nf_pt, RouteEndpoint.junction(j_ne.junction_id), nf_ep, main_w, b)
        add_route(RouteType.MAIN, nf_pt, se, nf_ep, RouteEndpoint.junction(j_se.junction_id), main_w, b)
        add_route(RouteType.MAIN, se, sw, RouteEndpoint.junction(j_se.junction_id), RouteEndpoint.junction(j_sw.junction_id), main_w, b * 0.75)
        add_route(RouteType.MAIN, sw, be_pt, RouteEndpoint.junction(j_sw.junction_id), be_ep, main_w, b)

        res_targets = (
            (nw, j_nw.junction_id, _clamp_point(nw.x * 1.12, nw.y * 0.78, half_w, half_h, margin_x, margin_y)),
            (sw, j_sw.junction_id, _clamp_point(sw.x * 1.08, sw.y * 0.80, half_w, half_h, margin_x, margin_y)),
        )
        for idx, (hub_pt, hub_id, rp_be) in enumerate(res_targets, start=1):
            rp_nf = _invert_point(rp_be)
            opp_hub = {"junction-ring-nw": (se, j_se.junction_id), "junction-ring-sw": (ne, j_ne.junction_id)}[hub_id]
            rb = Resource(f"resource-{idx * 2 - 1:02d}", rp_be.x, rp_be.y)
            rn = Resource(f"resource-{idx * 2:02d}", rp_nf.x, rp_nf.y)
            resources.extend((rb, rn))
            add_route(RouteType.SIDE, hub_pt, rp_be, RouteEndpoint.junction(hub_id), RouteEndpoint.resource(rb.resource_id), flank_w, 0.0)
            add_route(RouteType.SIDE, opp_hub[0], rp_nf, RouteEndpoint.junction(opp_hub[1]), RouteEndpoint.resource(rn.resource_id), flank_w, 0.0)

    return be_base, nf_base, tuple(resources), tuple(junctions), tuple(routes)


def _build_coast_layout(
    width_hu: float,
    height_hu: float,
    rng: np.random.Generator,
) -> tuple[Base, Base, tuple[Resource, ...], tuple[Junction, ...], tuple[Route, ...]]:
    """Mirror-symmetric (X=0) coastal layout: south ocean bay, coastal highway & inland mountain pass."""

    half_w = width_hu / 2.0
    half_h = height_hu / 2.0
    margin_x = max(1450.0, width_hu * 0.13)
    margin_y = max(1100.0, height_hu * 0.14)
    tiny = min(width_hu, height_hu) < 8192.0
    main_w, flank_w = _route_widths_for_map(width_hu, height_hu, TerrainStyle.COAST)

    # Keep bases comfortably dry above the southern shoreline (shore_u ~ 0.31 => y ~ -0.19 * H).
    be_pt = _clamp_point(
        -half_w * float(rng.uniform(0.66, 0.74)),
        half_h * float(rng.uniform(0.02, 0.18)),
        half_w,
        half_h,
        margin_x,
        margin_y,
    )
    nf_pt = _mirror_point_x(be_pt)
    be_base = Base(Faction.BE, be_pt.x, be_pt.y)
    nf_base = Base(Faction.NF, nf_pt.x, nf_pt.y)
    be_ep = RouteEndpoint.base(Faction.BE)
    nf_ep = RouteEndpoint.base(Faction.NF)

    # Coastal bay junction (south), central terrace hub, and northern inland pass junction.
    bay_y = half_h * float(rng.uniform(-0.24, -0.14))
    inland_y = half_h * float(rng.uniform(0.46, 0.62))
    mid_x = half_w * float(rng.uniform(0.24, 0.36))
    mid_y = half_h * float(rng.uniform(0.10, 0.24))

    j_bay = Junction("junction-bay", 0.0, round(bay_y, 1))
    j_inland = Junction("junction-inland", 0.0, round(inland_y, 1))
    j_west = Junction("junction-west", round(-mid_x, 1), round(mid_y, 1))
    j_east = Junction("junction-east", round(mid_x, 1), round(mid_y, 1))
    junctions = [j_bay, j_inland, j_west, j_east]

    bay_pt = Point2D(j_bay.x, j_bay.y)
    inland_pt = Point2D(j_inland.x, j_inland.y)
    w_pt = Point2D(j_west.x, j_west.y)
    e_pt = Point2D(j_east.x, j_east.y)

    routes: list[Route] = []
    rid = 0

    def add_route(rtype: RouteType, p1: Point2D, p2: Point2D, ep1: RouteEndpoint, ep2: RouteEndpoint, w: float, bend: float) -> None:
        nonlocal rid
        rid += 1
        routes.append(_curved_route(f"route-{rid:02d}", rtype, p1, p2, ep1, ep2, w, bend, half_w, half_h, margin_x * 0.75, margin_y * 0.75))

    bend_scale = min(width_hu, height_hu) * 0.045
    b_coast = float(rng.uniform(0.4, 0.95)) * bend_scale
    b_inland = float(rng.uniform(0.4, 1.0)) * bend_scale

    # Main central terrace corridor + coastal crescent highway + inland mountain flank pass.
    add_route(RouteType.MAIN, be_pt, w_pt, be_ep, RouteEndpoint.junction(j_west.junction_id), main_w, b_coast * 0.5)
    add_route(RouteType.MAIN, w_pt, e_pt, RouteEndpoint.junction(j_west.junction_id), RouteEndpoint.junction(j_east.junction_id), main_w, -b_coast * 0.4)
    add_route(RouteType.MAIN, e_pt, nf_pt, RouteEndpoint.junction(j_east.junction_id), nf_ep, main_w, -b_coast * 0.5)

    # Southern coastal road along the bay.
    add_route(RouteType.SIDE, be_pt, bay_pt, be_ep, RouteEndpoint.junction(j_bay.junction_id), flank_w, -b_coast)
    add_route(RouteType.SIDE, bay_pt, nf_pt, RouteEndpoint.junction(j_bay.junction_id), nf_ep, flank_w, -b_coast)
    add_route(RouteType.SIDE, w_pt, bay_pt, RouteEndpoint.junction(j_west.junction_id), RouteEndpoint.junction(j_bay.junction_id), flank_w, 0.0)
    add_route(RouteType.SIDE, e_pt, bay_pt, RouteEndpoint.junction(j_east.junction_id), RouteEndpoint.junction(j_bay.junction_id), flank_w, 0.0)

    # Northern inland ridge pass.
    add_route(RouteType.SIDE, be_pt, inland_pt, be_ep, RouteEndpoint.junction(j_inland.junction_id), flank_w, b_inland)
    add_route(RouteType.SIDE, inland_pt, nf_pt, RouteEndpoint.junction(j_inland.junction_id), nf_ep, flank_w, b_inland)

    # Mirror-symmetric resources (coastal cove + inland overlook + mid bluff).
    r_coast_be = _clamp_point(-half_w * float(rng.uniform(0.36, 0.48)), half_h * float(rng.uniform(-0.24, -0.14)), half_w, half_h, margin_x, margin_y)
    r_inland_be = _clamp_point(-half_w * float(rng.uniform(0.38, 0.52)), half_h * float(rng.uniform(0.42, 0.58)), half_w, half_h, margin_x, margin_y)
    pairs = [(r_coast_be, _mirror_point_x(r_coast_be), j_bay, j_bay)]
    if not tiny:
        r_mid_be = _clamp_point(-half_w * float(rng.uniform(0.14, 0.24)), half_h * float(rng.uniform(0.34, 0.46)), half_w, half_h, margin_x, margin_y)
        pairs.append((r_inland_be, _mirror_point_x(r_inland_be), j_west, j_east))
        pairs.append((r_mid_be, _mirror_point_x(r_mid_be), j_inland, j_inland))

    resources: list[Resource] = []
    for idx, (rp_be, rp_nf, hub_be, hub_nf) in enumerate(pairs, start=1):
        rb = Resource(f"resource-{idx * 2 - 1:02d}", rp_be.x, rp_be.y)
        rn = Resource(f"resource-{idx * 2:02d}", rp_nf.x, rp_nf.y)
        resources.extend((rb, rn))
        add_route(RouteType.SIDE, Point2D(hub_be.x, hub_be.y), rp_be, RouteEndpoint.junction(hub_be.junction_id), RouteEndpoint.resource(rb.resource_id), flank_w, 0.0)
        add_route(RouteType.SIDE, Point2D(hub_nf.x, hub_nf.y), rp_nf, RouteEndpoint.junction(hub_nf.junction_id), RouteEndpoint.resource(rn.resource_id), flank_w, 0.0)

    return be_base, nf_base, tuple(resources), tuple(junctions), tuple(routes)


def _build_land_layout(
    width_hu: float,
    height_hu: float,
    style: TerrainStyle,
    rng: np.random.Generator,
) -> tuple[Base, Base, tuple[Resource, ...], tuple[Junction, ...], tuple[Route, ...]]:
    """Point-symmetric multi-lane layout tailored to Canyon, Highlands, Mesa, or generic land."""

    half_w = width_hu / 2.0
    half_h = height_hu / 2.0
    margin_x = max(1450.0, width_hu * 0.13)
    margin_y = max(1100.0, height_hu * 0.14)
    tiny = min(width_hu, height_hu) < 8192.0
    main_w, flank_w = _route_widths_for_map(width_hu, height_hu, style)

    # Seed-varied base positions along opposite sectors.
    base_x_frac = float(rng.uniform(0.68, 0.76))
    base_y_range = 0.28 if style is TerrainStyle.MESA else 0.22
    be_pt = _clamp_point(
        -half_w * base_x_frac,
        half_h * float(rng.uniform(-base_y_range, base_y_range)),
        half_w,
        half_h,
        margin_x,
        margin_y,
    )
    nf_pt = _invert_point(be_pt)
    be_base = Base(Faction.BE, be_pt.x, be_pt.y)
    nf_base = Base(Faction.NF, nf_pt.x, nf_pt.y)
    be_ep = RouteEndpoint.base(Faction.BE)
    nf_ep = RouteEndpoint.base(Faction.NF)

    # Landscape-specific flank spread & topology style.
    if style is TerrainStyle.MESA:
        flank_y_lo, flank_y_hi = 0.48, 0.64
        variant = int(rng.integers(0, 2))  # 0: central crossroads + wide flanks, 1: twin mesa-bypass split
    elif style is TerrainStyle.HIGHLANDS:
        flank_y_lo, flank_y_hi = 0.42, 0.58
        variant = int(rng.integers(0, 2))  # 0: central plateau hub, 1: dual elevated flank overlooks
    else:
        flank_y_lo, flank_y_hi = 0.38, 0.54
        variant = int(rng.integers(0, 2))

    sign = 1.0 if float(rng.random()) < 0.5 else -1.0
    bend_scale = min(width_hu, height_hu) * (0.065 if style is TerrainStyle.MESA else 0.052)

    junctions: list[Junction] = []
    resources: list[Resource] = []
    routes: list[Route] = []
    rid = 0

    def add_route(rtype: RouteType, p1: Point2D, p2: Point2D, ep1: RouteEndpoint, ep2: RouteEndpoint, w: float, bend: float) -> None:
        nonlocal rid
        rid += 1
        routes.append(_curved_route(f"route-{rid:02d}", rtype, p1, p2, ep1, ep2, w, bend, half_w, half_h, margin_x * 0.75, margin_y * 0.75))

    if variant == 0:
        # Central contested basin/plateau + two symmetric flank junctions.
        c_pt = Point2D(0.0, 0.0)
        f_pt = _clamp_point(
            -half_w * float(rng.uniform(0.28, 0.42)),
            sign * half_h * float(rng.uniform(flank_y_lo, flank_y_hi)),
            half_w,
            half_h,
            margin_x,
            margin_y,
        )
        f_opp = _invert_point(f_pt)

        j_c = Junction("junction-center", c_pt.x, c_pt.y)
        j_w = Junction("junction-west", f_pt.x, f_pt.y)
        j_e = Junction("junction-east", f_opp.x, f_opp.y)
        junctions.extend((j_c, j_w, j_e))

        b_main = float(rng.uniform(-0.9, 0.9)) * bend_scale
        b_flank = float(rng.uniform(0.45, 1.1)) * bend_scale * sign
        add_route(RouteType.MAIN, be_pt, c_pt, be_ep, RouteEndpoint.junction(j_c.junction_id), main_w, b_main)
        add_route(RouteType.MAIN, c_pt, nf_pt, RouteEndpoint.junction(j_c.junction_id), nf_ep, main_w, b_main)
        add_route(RouteType.MAIN, be_pt, f_pt, be_ep, RouteEndpoint.junction(j_w.junction_id), flank_w, b_flank)
        add_route(RouteType.SIDE, f_pt, c_pt, RouteEndpoint.junction(j_w.junction_id), RouteEndpoint.junction(j_c.junction_id), flank_w, -b_flank * 0.5)
        add_route(RouteType.SIDE, f_pt, nf_pt, RouteEndpoint.junction(j_w.junction_id), nf_ep, flank_w, b_flank * 0.75)
        add_route(RouteType.MAIN, nf_pt, f_opp, nf_ep, RouteEndpoint.junction(j_e.junction_id), flank_w, b_flank)
        add_route(RouteType.SIDE, f_opp, c_pt, RouteEndpoint.junction(j_e.junction_id), RouteEndpoint.junction(j_c.junction_id), flank_w, -b_flank * 0.5)
        add_route(RouteType.SIDE, f_opp, be_pt, RouteEndpoint.junction(j_e.junction_id), be_ep, flank_w, b_flank * 0.75)

        r1 = _clamp_point(be_pt.x * 0.70, be_pt.y - sign * half_h * float(rng.uniform(0.28, 0.40)), half_w, half_h, margin_x, margin_y)
        pairs = [(r1, _invert_point(r1), be_pt, be_ep, nf_pt, nf_ep)]
        if not tiny:
            r2 = _clamp_point(f_pt.x * 0.52, f_pt.y * 0.88, half_w, half_h, margin_x, margin_y)
            r3 = _clamp_point(-half_w * float(rng.uniform(0.16, 0.28)), -sign * half_h * float(rng.uniform(0.20, 0.34)), half_w, half_h, margin_x, margin_y)
            pairs.append((r2, _invert_point(r2), f_pt, RouteEndpoint.junction(j_w.junction_id), f_opp, RouteEndpoint.junction(j_e.junction_id)))
            pairs.append((r3, _invert_point(r3), c_pt, RouteEndpoint.junction(j_c.junction_id), c_pt, RouteEndpoint.junction(j_c.junction_id)))
        for idx, (rp_be, rp_nf, hub_be, ep_be, hub_nf, ep_nf) in enumerate(pairs, start=1):
            rb = Resource(f"resource-{idx * 2 - 1:02d}", rp_be.x, rp_be.y)
            rn = Resource(f"resource-{idx * 2:02d}", rp_nf.x, rp_nf.y)
            resources.extend((rb, rn))
            add_route(RouteType.SIDE, hub_be, rp_be, ep_be, RouteEndpoint.resource(rb.resource_id), flank_w, 0.0)
            add_route(RouteType.SIDE, hub_nf, rp_nf, ep_nf, RouteEndpoint.resource(rn.resource_id), flank_w, 0.0)
    else:
        # Twin mid-map junctions flanking a central rock massif/butte/mountain spine!
        jx = half_w * float(rng.uniform(0.12, 0.26))
        jy = half_h * float(rng.uniform(flank_y_lo * 0.85, flank_y_hi * 0.95))
        n_pt = _clamp_point(-jx, sign * jy, half_w, half_h, margin_x, margin_y)
        s_pt = _invert_point(n_pt)

        j_n = Junction("junction-north", n_pt.x, n_pt.y)
        j_s = Junction("junction-south", s_pt.x, s_pt.y)
        junctions.extend((j_n, j_s))

        b_arc = float(rng.uniform(0.55, 1.15)) * bend_scale * sign
        add_route(RouteType.MAIN, be_pt, n_pt, be_ep, RouteEndpoint.junction(j_n.junction_id), main_w, b_arc)
        add_route(RouteType.MAIN, n_pt, nf_pt, RouteEndpoint.junction(j_n.junction_id), nf_ep, main_w, b_arc * 0.8)
        add_route(RouteType.MAIN, nf_pt, s_pt, nf_ep, RouteEndpoint.junction(j_s.junction_id), main_w, b_arc)
        add_route(RouteType.MAIN, s_pt, be_pt, RouteEndpoint.junction(j_s.junction_id), be_ep, main_w, b_arc * 0.8)
        add_route(RouteType.SIDE, n_pt, s_pt, RouteEndpoint.junction(j_n.junction_id), RouteEndpoint.junction(j_s.junction_id), flank_w, float(rng.uniform(-0.6, 0.6)) * bend_scale)

        r1 = _clamp_point(be_pt.x * 0.64, -sign * half_h * float(rng.uniform(0.32, 0.44)), half_w, half_h, margin_x, margin_y)
        pairs = [(r1, _invert_point(r1), be_pt, be_ep, nf_pt, nf_ep)]
        if not tiny:
            r2 = _clamp_point(n_pt.x - half_w * 0.14, n_pt.y + sign * half_h * 0.12, half_w, half_h, margin_x, margin_y)
            r3 = _clamp_point(half_w * 0.18, sign * half_h * float(rng.uniform(0.28, 0.42)), half_w, half_h, margin_x, margin_y)
            pairs.append((r2, _invert_point(r2), n_pt, RouteEndpoint.junction(j_n.junction_id), s_pt, RouteEndpoint.junction(j_s.junction_id)))
            pairs.append((r3, _invert_point(r3), n_pt, RouteEndpoint.junction(j_n.junction_id), s_pt, RouteEndpoint.junction(j_s.junction_id)))
        for idx, (rp_be, rp_nf, hub_be, ep_be, hub_nf, ep_nf) in enumerate(pairs, start=1):
            rb = Resource(f"resource-{idx * 2 - 1:02d}", rp_be.x, rp_be.y)
            rn = Resource(f"resource-{idx * 2:02d}", rp_nf.x, rp_nf.y)
            resources.extend((rb, rn))
            add_route(RouteType.SIDE, hub_be, rp_be, ep_be, RouteEndpoint.resource(rb.resource_id), flank_w, 0.0)
            add_route(RouteType.SIDE, hub_nf, rp_nf, ep_nf, RouteEndpoint.resource(rn.resource_id), flank_w, 0.0)

    return be_base, nf_base, tuple(resources), tuple(junctions), tuple(routes)


def generate_random_layout(state: ProjectState, seed: int) -> ProjectState:
    """Deterministically build a symmetric, connected, landscape-tailored layout for ``seed``."""

    ensure_valid(state)
    style = state.terrain_settings.style
    rng = _rng(int(seed), 911)
    if style is TerrainStyle.ISLANDS:
        be_base, nf_base, resources, junctions, routes = _build_islands_layout(
            state.map_width_hu, state.map_height_hu, rng
        )
    elif style is TerrainStyle.COAST:
        be_base, nf_base, resources, junctions, routes = _build_coast_layout(
            state.map_width_hu, state.map_height_hu, rng
        )
    else:
        be_base, nf_base, resources, junctions, routes = _build_land_layout(
            state.map_width_hu, state.map_height_hu, style, rng
        )
    candidate = replace(
        state,
        seed=int(seed),
        be_base=be_base,
        nf_base=nf_base,
        resources=resources,
        junctions=junctions,
        routes=routes,
        build_plots=(),
        terrain_result=None,
    )
    return ensure_valid(candidate)


def evaluate_seed(
    state: ProjectState,
    *,
    sampling: GridSampling | None = None,
) -> SeedVerification:
    """Measure hard playability criteria for ``state`` at exact export resolution."""

    ensure_valid(state)
    layout = analyze_layout(state)
    terrain = generate_terrain(state, sampling=sampling)
    analysis = analyze_terrain(state, terrain, state.terrain_analysis_settings)

    slope_limit = float(state.terrain_analysis_settings.max_slope_degrees or 45.0)
    max_route_slope = max((r.max_centerline_slope_degrees for r in analysis.routes), default=0.0)

    connectivity = analysis.terrain_connectivity
    terrain_connected: bool | None = None
    unreachable_count = 0
    if connectivity is not None:
        terrain_connected = connectivity.connected_under_slope_threshold
        layout_reachable = {
            r.resource_id for r in layout.resources if r.be_reachable and r.nf_reachable
        }
        terrain_unreachable = set(connectivity.unreachable_from_be) | set(connectivity.unreachable_from_nf)
        unreachable_count = len(terrain_unreachable & layout_reachable)

    pads_dry = True
    water_fraction: float | None = None
    water_in_range = True
    style = state.terrain_settings.style
    if has_water_style(style) and terrain.water_level_hu is not None:
        wl = float(terrain.water_level_hu)
        field = terrain.heightfield
        water_fraction = float(np.mean(field.values < wl))
        bounds = _WATER_FRACTION_BOUNDS.get(style)
        if bounds is not None and min(state.map_width_hu, state.map_height_hu) >= 10000.0:
            water_in_range = bounds[0] <= water_fraction <= bounds[1]
        for base in state.bases:
            if field.sample_world(base.x, base.y) < wl + 40.0:
                pads_dry = False
                break
        if pads_dry:
            for res in state.resources:
                if field.sample_world(res.x, res.y) < wl + 28.0:
                    pads_dry = False
                    break
        if pads_dry:
            for route in state.routes:
                for pt in route.points:
                    if field.sample_world(pt.x, pt.y) < wl + 16.0:
                        pads_dry = False
                        break
                if not pads_dry:
                    break

    bases_should_connect = bool(layout.connectivity.base_connectivity)
    connected_ok = (terrain_connected is True) if bases_should_connect else True
    route_slope_limit = min(slope_limit, 30.0)
    slope_ok = (max_route_slope <= route_slope_limit) if analysis.routes else True
    passed = bool(connected_ok and unreachable_count == 0 and pads_dry and water_in_range and slope_ok)

    return SeedVerification(
        seed=int(state.seed),
        terrain_connected=terrain_connected,
        unreachable_resource_count=unreachable_count,
        max_route_slope_deg=float(max_route_slope),
        slope_limit_deg=slope_limit,
        pads_dry=pads_dry,
        water_fraction=water_fraction,
        water_in_range=water_in_range,
        passed=passed,
    )


def _candidate_seeds(start_seed: int, current_seed: int, count: int) -> tuple[int, ...]:
    """Deterministically produce ``count`` unique readable seeds distinct from ``current_seed``."""

    rng = _rng(int(start_seed), 977)
    seeds: list[int] = []
    seen: set[int] = {int(current_seed)}
    first = int(start_seed)
    if SEED_MIN <= first <= SEED_MAX and first not in seen:
        seeds.append(first)
        seen.add(first)
    while len(seeds) < count:
        candidate = int(rng.integers(SEED_MIN, SEED_MAX + 1))
        if candidate not in seen:
            seeds.append(candidate)
            seen.add(candidate)
    return tuple(seeds)


def pick_random_variant(
    state: ProjectState,
    *,
    start_seed: int,
    generate_layout: bool | None = None,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    sampling: GridSampling | None = None,
) -> RandomVariantResult:
    """Pick a verified random seed (and layout when ``generate_layout`` applies).

    When ``generate_layout`` is ``None`` (the default), a landscape-tailored symmetric
    layout is generated iff ``not has_layout(state)``; existing layouts are kept intact.
    """

    ensure_valid(state)
    count = max(1, int(max_candidates))
    do_layout = (not has_layout(state)) if generate_layout is None else bool(generate_layout)
    candidates = _candidate_seeds(start_seed, state.seed, count)

    best_state: ProjectState | None = None
    best_ver: SeedVerification | None = None
    tested = 0
    for cand_seed in candidates:
        tested += 1
        cand_state = (
            generate_random_layout(state, cand_seed)
            if do_layout
            else ensure_valid(replace(state, seed=cand_seed, terrain_result=None))
        )
        ver = evaluate_seed(cand_state, sampling=sampling)
        if ver.passed:
            return RandomVariantResult(
                state=cand_state,
                seed=cand_seed,
                layout_generated=do_layout,
                verification=ver,
                candidates_tested=tested,
            )
        if best_ver is None or ver.failure_key() < best_ver.failure_key():
            best_state = cand_state
            best_ver = ver

    assert best_state is not None and best_ver is not None
    return RandomVariantResult(
        state=best_state,
        seed=best_ver.seed,
        layout_generated=do_layout,
        verification=best_ver,
        candidates_tested=tested,
    )


__all__ = [
    "DEFAULT_MAX_CANDIDATES",
    "RandomVariantResult",
    "SEED_MAX",
    "SEED_MIN",
    "SeedVerification",
    "evaluate_seed",
    "generate_random_layout",
    "has_layout",
    "layout_signature",
    "pick_random_variant",
]
