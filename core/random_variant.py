"""Deterministic landscape-aware Empires layout & verified seed selection (D-159).

Provides two pure-core building blocks used by the GUI layout/terrain generator and CLI/tests:

1. :func:`generate_random_layout` creates a symmetric, well-connected Empires layout
   tailored to the active :class:`TerrainStyle` (Islands archipelago, Coast bays +
   inland passes, Canyon corridors, Highlands tactical plateaus, Mesa armor flanks),
   with opposite-corner diagonal spawns by default, configurable main/flank lane and
   resource counts, and per-node Barracks build spots (with an optional +50% high-value
   risk/reward alternative that omits the Barracks pad).
2. :func:`evaluate_seed` and :func:`pick_random_variant` test candidate seeds at
   exact export resolution (Preview = Export) using hard measurable playability checks:
   terrain connectivity, resource reachability, route slope threshold, and—for water
   styles—dry pads/routes plus healthy ocean coverage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np

from .analysis.layout_analyzer import analyze_layout
from .analysis.terrain_analyzer import analyze_terrain
from .build_plots import resource_barracks_pads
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
HIGH_VALUE_RESOURCE_MULTIPLIER = 1.5

# Hard measurable water coverage bounds for water-bearing landscapes.
_WATER_FRACTION_BOUNDS: dict[TerrainStyle, tuple[float, float]] = {
    TerrainStyle.ISLANDS: (0.24, 0.84),
    TerrainStyle.COAST: (0.10, 0.62),
}


class SpawnOrientation(Enum):
    """Preferred team base placement for generated Empires layouts."""

    DIAGONAL = "DIAGONAL"
    DIAGONAL_SW_NE = "DIAGONAL_SW_NE"
    DIAGONAL_NW_SE = "DIAGONAL_NW_SE"
    WEST_EAST = "WEST_EAST"


@dataclass(frozen=True)
class LayoutGenerationOptions:
    """Configurable Empires-style layout generation parameters.

    - ``spawn_orientation``: opposite-corner diagonal spawns by default (``DIAGONAL``
      picks SW ↔ NE or NW ↔ SE from the seed on point-symmetric styles, while keeping
      Coast mirror-X above the southern shoreline unless a specific diagonal is requested).
    - ``main_lanes``: desired number of main armored corridors (``None`` = auto 1–2, else 1..3).
    - ``flank_lanes``: desired number of flanking corridors/cross-routes (``None`` = auto 1–2, else 0..4).
    - ``resource_nodes``: desired total resource nodes (``None`` = style/size default, else 1..16).
    - ``resource_barracks_spots``: when True (default), plan an adjacent flat Barracks build
      pad beside every normal resource node.
    - ``high_value_no_barracks_chance``: probability in ``[0.0, 1.0]`` per symmetric resource
      pair (or neutral center node) to omit its Barracks spot and instead grant +50% income
      (``value_multiplier = 1.5``).
    - ``elevation_staging_hu``: optional gentle upward elevation staging (in HU, ``>= 0.0``)
      for procedural junctions and resources. Strictly non-negative so coastal and island
      archetypes always remain safely above water, and always symmetric between both teams.
    """

    spawn_orientation: SpawnOrientation = SpawnOrientation.DIAGONAL
    main_lanes: int | None = None
    flank_lanes: int | None = None
    resource_nodes: int | None = None
    resource_barracks_spots: bool = True
    high_value_no_barracks_chance: float = 0.0
    elevation_staging_hu: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.spawn_orientation, SpawnOrientation):
            raise ValueError(f"unsupported spawn_orientation {self.spawn_orientation!r}")
        if self.main_lanes is not None and (isinstance(self.main_lanes, bool) or not (1 <= int(self.main_lanes) <= 3)):
            raise ValueError("main_lanes must be None or an integer in 1..3")
        if self.flank_lanes is not None and (isinstance(self.flank_lanes, bool) or not (0 <= int(self.flank_lanes) <= 4)):
            raise ValueError("flank_lanes must be None or an integer in 0..4")
        if self.resource_nodes is not None and (
            isinstance(self.resource_nodes, bool) or not (1 <= int(self.resource_nodes) <= 16)
        ):
            raise ValueError("resource_nodes must be None or an integer in 1..16")
        if not isinstance(self.resource_barracks_spots, bool):
            raise ValueError("resource_barracks_spots must be a boolean")
        chance = float(self.high_value_no_barracks_chance)
        if not math.isfinite(chance) or not (0.0 <= chance <= 1.0):
            raise ValueError("high_value_no_barracks_chance must be a finite number in [0.0, 1.0]")
        staging = float(self.elevation_staging_hu)
        if not math.isfinite(staging) or staging < 0.0:
            raise ValueError("elevation_staging_hu must be a finite number >= 0.0")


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


def _dist(a: Point2D, b: Point2D) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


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


def _roll_resource_traits(
    rng: np.random.Generator,
    options: LayoutGenerationOptions,
) -> tuple[float, bool]:
    """Roll symmetric (value_multiplier, barracks_spot) pair for one resource pair or center node."""

    chance = float(options.high_value_no_barracks_chance)
    if chance > 0.0 and float(rng.random()) < chance:
        return HIGH_VALUE_RESOURCE_MULTIPLIER, False
    return 1.0, bool(options.resource_barracks_spots)


def _default_resource_count(style: TerrainStyle, tiny: bool) -> int:
    if tiny:
        return 2 if style in (TerrainStyle.ISLANDS, TerrainStyle.COAST) else 4
    if style is TerrainStyle.ISLANDS:
        return 4
    return 6


def _find_clear_point(
    preferred: Point2D,
    occupied: list[Point2D],
    min_sep: float,
    half_w: float,
    half_h: float,
    margin_x: float,
    margin_y: float,
    *,
    min_y_hu: float | None = None,
    avoid_mirror_overlap: str | None = None,
) -> Point2D:
    """Return ``preferred`` (or a nearby deterministic ring candidate) clear of ``occupied``."""

    def _valid(pt: Point2D) -> bool:
        if min_y_hu is not None and pt.y < min_y_hu:
            return False
        if avoid_mirror_overlap == "point" and _dist(pt, _invert_point(pt)) < min_sep:
            return False
        if avoid_mirror_overlap == "mirror_x" and _dist(pt, _mirror_point_x(pt)) < min_sep:
            return False
        return all(_dist(pt, other) >= min_sep for other in occupied)

    base_pt = _clamp_point(preferred.x, preferred.y, half_w, half_h, margin_x, margin_y)
    if min_y_hu is not None and base_pt.y < min_y_hu:
        base_pt = _clamp_point(base_pt.x, min_y_hu, half_w, half_h, margin_x, margin_y)
    if _valid(base_pt):
        return base_pt

    # Deterministic outward spiral search with progressively relaxed separation if the map is dense.
    for sep_scale in (1.0, 0.72, 0.45):
        req_sep = max(280.0, min_sep * sep_scale)
        for ring in range(1, 7):
            radius = req_sep * (0.65 * ring)
            for step in range(12):
                angle = step * (math.tau / 12.0) + ring * 0.25
                cand = _clamp_point(
                    base_pt.x + math.cos(angle) * radius,
                    base_pt.y + math.sin(angle) * radius,
                    half_w,
                    half_h,
                    margin_x,
                    margin_y,
                )
                if min_y_hu is not None and cand.y < min_y_hu:
                    continue
                if avoid_mirror_overlap == "point" and _dist(cand, _invert_point(cand)) < req_sep:
                    continue
                if avoid_mirror_overlap == "mirror_x" and _dist(cand, _mirror_point_x(cand)) < req_sep:
                    continue
                if all(_dist(cand, other) >= req_sep for other in occupied):
                    return cand
    return base_pt


def _build_point_symmetric_layout(
    width_hu: float,
    height_hu: float,
    style: TerrainStyle,
    rng: np.random.Generator,
    options: LayoutGenerationOptions,
) -> tuple[Base, Base, tuple[Resource, ...], tuple[Junction, ...], tuple[Route, ...]]:
    """Build a 180-degree point-symmetric Empires layout with configurable corners, lanes & resources."""

    half_w = width_hu / 2.0
    half_h = height_hu / 2.0
    is_islands = style is TerrainStyle.ISLANDS
    margin_x = max(1450.0, width_hu * (0.145 if is_islands else 0.13))
    margin_y = max(1150.0 if is_islands else 1100.0, height_hu * (0.165 if is_islands else 0.14))
    usable_w = max(64.0, half_w - margin_x)
    usable_h = max(64.0, half_h - margin_y)
    tiny = min(width_hu, height_hu) < 8192.0
    main_w, flank_w = _route_widths_for_map(width_hu, height_hu, style)

    # 1. Spawn placement: opposite diagonal corners by default (SW <-> NE or NW <-> SE).
    orientation = options.spawn_orientation
    if orientation is SpawnOrientation.WEST_EAST:
        x_frac = float(rng.uniform(0.56, 0.64) if is_islands else rng.uniform(0.68, 0.76))
        y_frac = float(rng.uniform(-0.14, 0.14))
        be_pt = _clamp_point(-half_w * x_frac, half_h * y_frac, half_w, half_h, margin_x, margin_y)
    else:
        if orientation is SpawnOrientation.DIAGONAL_SW_NE:
            diag_sign = -1.0
        elif orientation is SpawnOrientation.DIAGONAL_NW_SE:
            diag_sign = 1.0
        else:
            diag_sign = -1.0 if float(rng.random()) < 0.5 else 1.0
        if is_islands:
            x_frac = float(rng.uniform(0.54, 0.62))
            y_frac = diag_sign * float(rng.uniform(0.42, 0.54))
        else:
            x_frac = float(rng.uniform(0.64, 0.74))
            y_frac = diag_sign * float(rng.uniform(0.54, 0.68))
        be_pt = _clamp_point(-half_w * x_frac, half_h * y_frac, half_w, half_h, margin_x, margin_y)

    nf_pt = _invert_point(be_pt)
    be_base = Base(Faction.BE, be_pt.x, be_pt.y)
    nf_base = Base(Faction.NF, nf_pt.x, nf_pt.y)
    be_ep = RouteEndpoint.base(Faction.BE)
    nf_ep = RouteEndpoint.base(Faction.NF)

    # Normalized rotated box frame: along in [-1, 1] (BE -> NF), perp in [-1, 1] (off-diagonal corners).
    bnx = be_pt.x / usable_w
    bny = be_pt.y / usable_h
    bnorm = math.hypot(bnx, bny) or 1.0
    ux, uy = -bnx / bnorm, -bny / bnorm
    vx, vy = -uy, ux

    def box_pt(along: float, perp: float) -> Point2D:
        nx = along * ux + perp * vx
        ny = along * uy + perp * vy
        return _clamp_point(nx * usable_w, ny * usable_h, half_w, half_h, margin_x, margin_y)

    # 2. Resolve main & flank lane counts.
    if options.main_lanes is not None:
        main_lanes = int(options.main_lanes)
    else:
        main_lanes = 1 if (tiny or float(rng.random()) < 0.58) else 2

    if options.flank_lanes is not None:
        flank_lanes = int(options.flank_lanes)
    else:
        if main_lanes == 1:
            flank_lanes = 2
        else:
            flank_lanes = 1 if (is_islands or tiny) else 2

    bend_scale = min(width_hu, height_hu) * (
        0.062 if style is TerrainStyle.MESA else (0.052 if is_islands else 0.048)
    )
    sign = 1.0 if float(rng.random()) < 0.5 else -1.0

    junctions: list[Junction] = []
    resources: list[Resource] = []
    routes: list[Route] = []
    edge_keys: set[tuple[tuple[str, str], tuple[str, str]]] = set()
    occupied: list[Point2D] = [be_pt, nf_pt]
    rid = 0
    jid = 0

    def add_junction(name: str, pt: Point2D) -> Junction:
        nonlocal jid
        jid += 1
        j = Junction(name, pt.x, pt.y)
        junctions.append(j)
        occupied.append(pt)
        return j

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
        if p1 == p2 or _dist(p1, p2) < 8.0:
            return
        k1 = (ep1.kind.value, ep1.node_id)
        k2 = (ep2.kind.value, ep2.node_id)
        edge = (k1, k2) if k1 <= k2 else (k2, k1)
        if edge in edge_keys:
            return
        edge_keys.add(edge)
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
                margin_x * 0.78,
                margin_y * 0.78,
            )
        )

    # Track paired hubs on BE side -> matching NF hub for symmetric resource placement.
    # Each entry: (be_hub_pt, be_hub_ep, nf_hub_pt, nf_hub_ep)
    hub_pairs: list[tuple[Point2D, RouteEndpoint, Point2D, RouteEndpoint]] = [(be_pt, be_ep, nf_pt, nf_ep)]
    j_center: Junction | None = None
    j_main_1: Junction | None = None
    j_main_2: Junction | None = None
    j_flank_1: Junction | None = None
    j_flank_2: Junction | None = None

    # 3. Main lanes (1..3).
    b_main = float(rng.uniform(-0.85, 0.85)) * bend_scale
    if main_lanes in (1, 3):
        c_pt = Point2D(0.0, 0.0)
        j_center = add_junction("junction-center", c_pt)
        c_ep = RouteEndpoint.junction(j_center.junction_id)
        add_route(RouteType.MAIN, be_pt, c_pt, be_ep, c_ep, main_w, b_main)
        add_route(RouteType.MAIN, c_pt, nf_pt, c_ep, nf_ep, main_w, b_main)
        hub_pairs.append((c_pt, c_ep, c_pt, c_ep))

    if main_lanes in (2, 3):
        m_perp = float(rng.uniform(0.36, 0.46) if main_lanes == 3 else rng.uniform(0.32, 0.44))
        m_along = float(rng.uniform(-0.14, 0.14))
        p_m1 = box_pt(m_along, sign * m_perp)
        p_m2 = _invert_point(p_m1)
        j_main_1 = add_junction("junction-main-1", p_m1)
        j_main_2 = add_junction("junction-main-2", p_m2)
        ep_m1 = RouteEndpoint.junction(j_main_1.junction_id)
        ep_m2 = RouteEndpoint.junction(j_main_2.junction_id)
        b_arc = float(rng.uniform(0.45, 0.95)) * bend_scale * sign
        add_route(RouteType.MAIN, be_pt, p_m1, be_ep, ep_m1, main_w, b_arc)
        add_route(RouteType.MAIN, p_m1, nf_pt, ep_m1, nf_ep, main_w, b_arc * 0.85)
        add_route(RouteType.MAIN, nf_pt, p_m2, nf_ep, ep_m2, main_w, b_arc)
        add_route(RouteType.MAIN, p_m2, be_pt, ep_m2, be_ep, main_w, b_arc * 0.85)
        hub_pairs.append((p_m1, ep_m1, p_m2, ep_m2))

    # 4. Flank lanes (0..4) — always 180-degree point-symmetric.
    flank_perp_lo = 0.72 if style is TerrainStyle.MESA else (0.64 if is_islands else 0.66)
    flank_perp_hi = 0.88 if style is TerrainStyle.MESA else (0.78 if is_islands else 0.82)
    b_flank = float(rng.uniform(0.45, 1.05)) * bend_scale * sign

    if flank_lanes == 1:
        if j_main_1 is not None and j_main_2 is not None:
            # 1 self-symmetric central cross-flank route linking twin main corridors.
            add_route(
                RouteType.SIDE,
                Point2D(j_main_1.x, j_main_1.y),
                Point2D(j_main_2.x, j_main_2.y),
                RouteEndpoint.junction(j_main_1.junction_id),
                RouteEndpoint.junction(j_main_2.junction_id),
                flank_w,
                float(rng.uniform(-0.65, 0.65)) * bend_scale,
            )
        else:
            # 1 symmetric S-flank corridor bypassing center (edge-disjoint from central main lane!).
            p_f1 = box_pt(-float(rng.uniform(0.22, 0.34)), sign * float(rng.uniform(flank_perp_lo, flank_perp_hi)))
            p_f2 = _invert_point(p_f1)
            j_flank_1 = add_junction("junction-flank-1", p_f1)
            j_flank_2 = add_junction("junction-flank-2", p_f2)
            ep_f1 = RouteEndpoint.junction(j_flank_1.junction_id)
            ep_f2 = RouteEndpoint.junction(j_flank_2.junction_id)
            add_route(RouteType.SIDE, be_pt, p_f1, be_ep, ep_f1, flank_w, b_flank)
            add_route(RouteType.SIDE, p_f1, p_f2, ep_f1, ep_f2, flank_w, float(rng.uniform(-0.5, 0.5)) * bend_scale)
            add_route(RouteType.SIDE, p_f2, nf_pt, ep_f2, nf_ep, flank_w, -b_flank)
            hub_pairs.append((p_f1, ep_f1, p_f2, ep_f2))

    elif flank_lanes >= 2:
        # Two primary off-diagonal corner flank corridors (e.g. NW flank & SE flank).
        f_perp = float(rng.uniform(flank_perp_lo, flank_perp_hi))
        f_along = float(rng.uniform(-0.22, 0.14))
        p_f1 = box_pt(f_along, sign * f_perp)
        p_f2 = _invert_point(p_f1)
        j_flank_1 = add_junction("junction-flank-1", p_f1)
        j_flank_2 = add_junction("junction-flank-2", p_f2)
        ep_f1 = RouteEndpoint.junction(j_flank_1.junction_id)
        ep_f2 = RouteEndpoint.junction(j_flank_2.junction_id)
        add_route(RouteType.SIDE, be_pt, p_f1, be_ep, ep_f1, flank_w, b_flank)
        add_route(RouteType.SIDE, p_f1, nf_pt, ep_f1, nf_ep, flank_w, b_flank * 0.85)
        add_route(RouteType.SIDE, nf_pt, p_f2, nf_ep, ep_f2, flank_w, b_flank)
        add_route(RouteType.SIDE, p_f2, be_pt, ep_f2, be_ep, flank_w, b_flank * 0.85)
        hub_pairs.append((p_f1, ep_f1, p_f2, ep_f2))

        if flank_lanes == 3:
            # 3rd flank: cross-map artery linking both off-diagonal flanks across mid.
            if j_center is not None:
                c_pt = Point2D(j_center.x, j_center.y)
                c_ep = RouteEndpoint.junction(j_center.junction_id)
                add_route(RouteType.SIDE, p_f1, c_pt, ep_f1, c_ep, flank_w, -b_flank * 0.45)
                add_route(RouteType.SIDE, p_f2, c_pt, ep_f2, c_ep, flank_w, -b_flank * 0.45)
            elif j_main_1 is not None and j_main_2 is not None:
                add_route(
                    RouteType.SIDE,
                    Point2D(j_main_1.x, j_main_1.y),
                    Point2D(j_main_2.x, j_main_2.y),
                    RouteEndpoint.junction(j_main_1.junction_id),
                    RouteEndpoint.junction(j_main_2.junction_id),
                    flank_w,
                    0.0,
                )
            else:
                add_route(RouteType.SIDE, p_f1, p_f2, ep_f1, ep_f2, flank_w, 0.0)

        elif flank_lanes >= 4:
            # 3rd & 4th flanks: secondary mid-flank bypass pair + cross links.
            inner_perp = float(rng.uniform(0.36, 0.48)) if main_lanes == 1 else float(rng.uniform(0.56, 0.68))
            inner_along = -float(rng.uniform(0.34, 0.46)) if main_lanes >= 2 else float(rng.uniform(-0.14, 0.14))
            p_i1 = box_pt(inner_along, -sign * inner_perp)
            p_i2 = _invert_point(p_i1)
            j_i1 = add_junction("junction-flank-3", p_i1)
            j_i2 = add_junction("junction-flank-4", p_i2)
            ep_i1 = RouteEndpoint.junction(j_i1.junction_id)
            ep_i2 = RouteEndpoint.junction(j_i2.junction_id)
            b_inner = -b_flank * 0.65
            add_route(RouteType.SIDE, be_pt, p_i1, be_ep, ep_i1, flank_w, b_inner)
            add_route(RouteType.SIDE, p_i1, nf_pt, ep_i1, nf_ep, flank_w, b_inner * 0.85)
            add_route(RouteType.SIDE, nf_pt, p_i2, nf_ep, ep_i2, flank_w, b_inner)
            add_route(RouteType.SIDE, p_i2, be_pt, ep_i2, be_ep, flank_w, b_inner * 0.85)
            if j_center is not None:
                c_pt = Point2D(j_center.x, j_center.y)
                c_ep = RouteEndpoint.junction(j_center.junction_id)
                add_route(RouteType.SIDE, p_f1, c_pt, ep_f1, c_ep, flank_w, 0.0)
                add_route(RouteType.SIDE, p_f2, c_pt, ep_f2, c_ep, flank_w, 0.0)
            hub_pairs.append((p_i1, ep_i1, p_i2, ep_i2))

    # 5. Resource nodes: exact requested count (default 4-6; odd adds contested center node).
    target_resources = (
        int(options.resource_nodes)
        if options.resource_nodes is not None
        else _default_resource_count(style, tiny)
    )
    min_sep = min(1350.0, max(520.0, min(width_hu, height_hu) * (0.14 if is_islands else 0.13)))

    def _nearest_hub_pair(pt: Point2D) -> tuple[Point2D, RouteEndpoint, Point2D, RouteEndpoint]:
        return min(hub_pairs, key=lambda pair: _dist(pt, pair[0]))

    pair_count = target_resources // 2
    has_center_resource = (target_resources % 2) == 1

    # Empires tactical expansion slots in normalized (along, perp) space on BE's half:
    # 1. Home natural, 2. Primary flank, 3. Contested mid-flank, 4. Opposite home pocket,
    # 5. Far flank corner, 6. Mid-corridor pocket, 7. Outer back shoulder, 8. Secondary ridge.
    slot_specs: list[tuple[float, float]] = [
        (-float(rng.uniform(0.64, 0.76)), -sign * float(rng.uniform(0.32, 0.44))),
        (-float(rng.uniform(0.14, 0.28)), sign * float(rng.uniform(0.66, 0.82))),
        (-float(rng.uniform(0.18, 0.30)), -sign * float(rng.uniform(0.28, 0.44))),
        (-float(rng.uniform(0.56, 0.70)), sign * float(rng.uniform(0.36, 0.48))),
        (float(rng.uniform(0.12, 0.26)), sign * float(rng.uniform(0.64, 0.80))),
        (-float(rng.uniform(0.36, 0.48)), sign * float(rng.uniform(0.14, 0.26))),
        (-float(rng.uniform(0.42, 0.56)), -sign * float(rng.uniform(0.62, 0.78))),
        (float(rng.uniform(0.08, 0.22)), -sign * float(rng.uniform(0.52, 0.68))),
    ]

    res_idx = 0
    for slot_i in range(pair_count):
        along, perp = slot_specs[slot_i % len(slot_specs)]
        pref = box_pt(along, perp)
        rp_be = _find_clear_point(
            pref,
            occupied,
            min_sep,
            half_w,
            half_h,
            margin_x,
            margin_y,
            avoid_mirror_overlap="point",
        )
        rp_nf = _invert_point(rp_be)
        occupied.extend((rp_be, rp_nf))

        val_mult, b_spot = _roll_resource_traits(rng, options)
        res_idx += 1
        rb = Resource(f"resource-{res_idx:02d}", rp_be.x, rp_be.y, value_multiplier=val_mult, barracks_spot=b_spot)
        res_idx += 1
        rn = Resource(f"resource-{res_idx:02d}", rp_nf.x, rp_nf.y, value_multiplier=val_mult, barracks_spot=b_spot)
        resources.extend((rb, rn))

        hub_be, ep_be, hub_nf, ep_nf = _nearest_hub_pair(rp_be)
        add_route(RouteType.SIDE, hub_be, rp_be, ep_be, RouteEndpoint.resource(rb.resource_id), flank_w, 0.0)
        add_route(RouteType.SIDE, hub_nf, rp_nf, ep_nf, RouteEndpoint.resource(rn.resource_id), flank_w, 0.0)

    if has_center_resource:
        # Neutral contested node equidistant from BE and NF.
        center_pref = Point2D(0.0, 0.0) if j_center is None else box_pt(0.0, sign * 0.20)
        rp_mid = _find_clear_point(center_pref, occupied, min_sep * 0.7, half_w, half_h, margin_x, margin_y)
        # Keep exact equidistant position on the perpendicular bisector if slightly nudged.
        if j_center is None and _dist(Point2D(0.0, 0.0), be_pt) >= min_sep:
            rp_mid = Point2D(0.0, 0.0)
        occupied.append(rp_mid)
        val_mult, b_spot = _roll_resource_traits(rng, options)
        res_idx += 1
        r_mid = Resource(f"resource-{res_idx:02d}", rp_mid.x, rp_mid.y, value_multiplier=val_mult, barracks_spot=b_spot)
        resources.append(r_mid)
        r_mid_ep = RouteEndpoint.resource(r_mid.resource_id)
        if j_center is not None:
            add_route(
                RouteType.SIDE,
                Point2D(j_center.x, j_center.y),
                rp_mid,
                RouteEndpoint.junction(j_center.junction_id),
                r_mid_ep,
                flank_w,
                0.0,
            )
        elif j_main_1 is not None and j_main_2 is not None:
            add_route(
                RouteType.SIDE,
                Point2D(j_main_1.x, j_main_1.y),
                rp_mid,
                RouteEndpoint.junction(j_main_1.junction_id),
                r_mid_ep,
                flank_w,
                0.0,
            )
            add_route(
                RouteType.SIDE,
                Point2D(j_main_2.x, j_main_2.y),
                rp_mid,
                RouteEndpoint.junction(j_main_2.junction_id),
                r_mid_ep,
                flank_w,
                0.0,
            )
        else:
            add_route(RouteType.SIDE, be_pt, rp_mid, be_ep, r_mid_ep, flank_w, 0.0)
            add_route(RouteType.SIDE, nf_pt, rp_mid, nf_ep, r_mid_ep, flank_w, 0.0)

    return be_base, nf_base, tuple(resources), tuple(junctions), tuple(routes)


def _build_coast_layout(
    width_hu: float,
    height_hu: float,
    rng: np.random.Generator,
    options: LayoutGenerationOptions,
) -> tuple[Base, Base, tuple[Resource, ...], tuple[Junction, ...], tuple[Route, ...]]:
    """Coastal layout keeping all pads dry above the southern bay, with configurable lanes & resources.

    Uses Mirror-X symmetry under ``DIAGONAL`` (auto) and ``WEST_EAST`` so both teams share the
    southern coastline symmetrically. When the user explicitly picks ``DIAGONAL_SW_NE`` or
    ``DIAGONAL_NW_SE``, offsets bases diagonally between the dry coastal lowland and inland ridge.
    """

    half_w = width_hu / 2.0
    half_h = height_hu / 2.0
    margin_x = max(1450.0, width_hu * 0.13)
    margin_y = max(1100.0, height_hu * 0.14)
    tiny = min(width_hu, height_hu) < 8192.0
    main_w, flank_w = _route_widths_for_map(width_hu, height_hu, TerrainStyle.COAST)
    min_dry_y = -half_h * 0.24

    orientation = options.spawn_orientation
    if orientation is SpawnOrientation.DIAGONAL_SW_NE:
        be_pt = _clamp_point(-half_w * float(rng.uniform(0.64, 0.72)), half_h * float(rng.uniform(-0.02, 0.06)), half_w, half_h, margin_x, margin_y)
        nf_pt = _clamp_point(half_w * float(rng.uniform(0.64, 0.72)), half_h * float(rng.uniform(0.46, 0.58)), half_w, half_h, margin_x, margin_y)
    elif orientation is SpawnOrientation.DIAGONAL_NW_SE:
        be_pt = _clamp_point(-half_w * float(rng.uniform(0.64, 0.72)), half_h * float(rng.uniform(0.46, 0.58)), half_w, half_h, margin_x, margin_y)
        nf_pt = _clamp_point(half_w * float(rng.uniform(0.64, 0.72)), half_h * float(rng.uniform(-0.02, 0.06)), half_w, half_h, margin_x, margin_y)
    else:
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

    main_lanes = int(options.main_lanes) if options.main_lanes is not None else 1
    flank_lanes = int(options.flank_lanes) if options.flank_lanes is not None else 2

    bay_y = half_h * float(rng.uniform(-0.22, -0.14))
    inland_y = half_h * float(rng.uniform(0.44, 0.58))
    ridge_y = half_h * float(rng.uniform(0.66, 0.76))
    mid_x = half_w * float(rng.uniform(0.24, 0.36))
    mid_y = half_h * float(rng.uniform(0.10, 0.24))

    j_west = Junction("junction-west", round(-mid_x, 1), round(mid_y, 1))
    j_east = Junction("junction-east", round(mid_x, 1), round(mid_y, 1))
    w_pt = Point2D(j_west.x, j_west.y)
    e_pt = Point2D(j_east.x, j_east.y)
    junctions: list[Junction] = [j_west, j_east]
    occupied: list[Point2D] = [be_pt, nf_pt, w_pt, e_pt]

    j_bay: Junction | None = None
    j_inland: Junction | None = None
    j_ridge: Junction | None = None

    def ensure_bay() -> Junction:
        nonlocal j_bay
        if j_bay is None:
            j_bay = Junction("junction-bay", 0.0, round(bay_y, 1))
            junctions.append(j_bay)
            occupied.append(Point2D(j_bay.x, j_bay.y))
        return j_bay

    def ensure_inland() -> Junction:
        nonlocal j_inland
        if j_inland is None:
            j_inland = Junction("junction-inland", 0.0, round(inland_y, 1))
            junctions.append(j_inland)
            occupied.append(Point2D(j_inland.x, j_inland.y))
        return j_inland

    def ensure_ridge() -> Junction:
        nonlocal j_ridge
        if j_ridge is None:
            p = _clamp_point(0.0, ridge_y, half_w, half_h, margin_x, margin_y)
            j_ridge = Junction("junction-ridge", p.x, p.y)
            junctions.append(j_ridge)
            occupied.append(p)
        return j_ridge

    routes: list[Route] = []
    edge_keys: set[tuple[tuple[str, str], tuple[str, str]]] = set()
    rid = 0

    def add_route(rtype: RouteType, p1: Point2D, p2: Point2D, ep1: RouteEndpoint, ep2: RouteEndpoint, w: float, bend: float) -> None:
        nonlocal rid
        if p1 == p2 or _dist(p1, p2) < 8.0:
            return
        k1 = (ep1.kind.value, ep1.node_id)
        k2 = (ep2.kind.value, ep2.node_id)
        edge = (k1, k2) if k1 <= k2 else (k2, k1)
        if edge in edge_keys:
            return
        edge_keys.add(edge)
        rid += 1
        routes.append(_curved_route(f"route-{rid:02d}", rtype, p1, p2, ep1, ep2, w, bend, half_w, half_h, margin_x * 0.75, margin_y * 0.75))

    bend_scale = min(width_hu, height_hu) * 0.045
    b_coast = float(rng.uniform(0.4, 0.95)) * bend_scale
    b_inland = float(rng.uniform(0.4, 1.0)) * bend_scale

    # Main lane 1: central coastal terrace highway.
    w_ep = RouteEndpoint.junction(j_west.junction_id)
    e_ep = RouteEndpoint.junction(j_east.junction_id)
    add_route(RouteType.MAIN, be_pt, w_pt, be_ep, w_ep, main_w, b_coast * 0.5)
    add_route(RouteType.MAIN, w_pt, e_pt, w_ep, e_ep, main_w, -b_coast * 0.4)
    add_route(RouteType.MAIN, e_pt, nf_pt, e_ep, nf_ep, main_w, -b_coast * 0.5)

    bay_built = False
    inland_built = False
    if main_lanes >= 2:
        jb = ensure_bay()
        bp = Point2D(jb.x, jb.y)
        b_ep = RouteEndpoint.junction(jb.junction_id)
        add_route(RouteType.MAIN, be_pt, bp, be_ep, b_ep, main_w, -b_coast)
        add_route(RouteType.MAIN, bp, nf_pt, b_ep, nf_ep, main_w, -b_coast)
        bay_built = True
    if main_lanes >= 3:
        ji = ensure_inland()
        ip = Point2D(ji.x, ji.y)
        i_ep = RouteEndpoint.junction(ji.junction_id)
        add_route(RouteType.MAIN, be_pt, ip, be_ep, i_ep, main_w, b_inland)
        add_route(RouteType.MAIN, ip, nf_pt, i_ep, nf_ep, main_w, b_inland)
        inland_built = True

    # Flank lanes (0..4): add remaining coastal/inland corridors, cross-connectors & upper ridge pass.
    flanks_left = flank_lanes
    if flanks_left > 0 and not bay_built:
        jb = ensure_bay()
        bp = Point2D(jb.x, jb.y)
        b_ep = RouteEndpoint.junction(jb.junction_id)
        add_route(RouteType.SIDE, be_pt, bp, be_ep, b_ep, flank_w, -b_coast)
        add_route(RouteType.SIDE, bp, nf_pt, b_ep, nf_ep, flank_w, -b_coast)
        add_route(RouteType.SIDE, w_pt, bp, w_ep, b_ep, flank_w, 0.0)
        add_route(RouteType.SIDE, e_pt, bp, e_ep, b_ep, flank_w, 0.0)
        bay_built = True
        flanks_left -= 1
    if flanks_left > 0 and not inland_built:
        ji = ensure_inland()
        ip = Point2D(ji.x, ji.y)
        i_ep = RouteEndpoint.junction(ji.junction_id)
        add_route(RouteType.SIDE, be_pt, ip, be_ep, i_ep, flank_w, b_inland)
        add_route(RouteType.SIDE, ip, nf_pt, i_ep, nf_ep, flank_w, b_inland)
        inland_built = True
        flanks_left -= 1
    if flanks_left > 0:
        ji = ensure_inland()
        ip = Point2D(ji.x, ji.y)
        i_ep = RouteEndpoint.junction(ji.junction_id)
        add_route(RouteType.SIDE, w_pt, ip, w_ep, i_ep, flank_w, 0.0)
        add_route(RouteType.SIDE, e_pt, ip, e_ep, i_ep, flank_w, 0.0)
        flanks_left -= 1
    if flanks_left > 0:
        jr = ensure_ridge()
        rp = Point2D(jr.x, jr.y)
        r_ep = RouteEndpoint.junction(jr.junction_id)
        add_route(RouteType.SIDE, be_pt, rp, be_ep, r_ep, flank_w, b_inland * 1.15)
        add_route(RouteType.SIDE, rp, nf_pt, r_ep, nf_ep, flank_w, b_inland * 1.15)
        flanks_left -= 1
    if flanks_left > 0:
        jb = ensure_bay()
        bp = Point2D(jb.x, jb.y)
        b_ep = RouteEndpoint.junction(jb.junction_id)
        add_route(RouteType.SIDE, w_pt, bp, w_ep, b_ep, flank_w, 0.0)
        add_route(RouteType.SIDE, e_pt, bp, e_ep, b_ep, flank_w, 0.0)

    # Mirror-X symmetric resources safely above the southern shoreline.
    target_resources = (
        int(options.resource_nodes)
        if options.resource_nodes is not None
        else _default_resource_count(TerrainStyle.COAST, tiny)
    )
    pair_count = target_resources // 2
    has_center_resource = (target_resources % 2) == 1
    min_sep = min(1300.0, max(520.0, min(width_hu, height_hu) * 0.13))

    hub_pairs: list[tuple[Point2D, RouteEndpoint, Point2D, RouteEndpoint]] = [
        (be_pt, be_ep, nf_pt, nf_ep),
        (w_pt, w_ep, e_pt, e_ep),
    ]
    if j_bay is not None:
        bp = Point2D(j_bay.x, j_bay.y)
        b_ep = RouteEndpoint.junction(j_bay.junction_id)
        hub_pairs.append((bp, b_ep, bp, b_ep))
    if j_inland is not None:
        ip = Point2D(j_inland.x, j_inland.y)
        i_ep = RouteEndpoint.junction(j_inland.junction_id)
        hub_pairs.append((ip, i_ep, ip, i_ep))

    coast_slots: list[tuple[float, float]] = [
        (-half_w * float(rng.uniform(0.36, 0.48)), half_h * float(rng.uniform(-0.22, -0.14))),
        (-half_w * float(rng.uniform(0.38, 0.52)), half_h * float(rng.uniform(0.42, 0.56))),
        (-half_w * float(rng.uniform(0.14, 0.24)), half_h * float(rng.uniform(0.34, 0.46))),
        (-half_w * float(rng.uniform(0.56, 0.68)), half_h * float(rng.uniform(0.36, 0.52))),
        (-half_w * float(rng.uniform(0.22, 0.34)), half_h * float(rng.uniform(-0.14, -0.04))),
        (-half_w * float(rng.uniform(0.32, 0.44)), half_h * float(rng.uniform(0.60, 0.72))),
        (-half_w * float(rng.uniform(0.54, 0.66)), half_h * float(rng.uniform(-0.20, -0.12))),
        (-half_w * float(rng.uniform(0.14, 0.26)), half_h * float(rng.uniform(0.56, 0.68))),
    ]

    resources: list[Resource] = []
    res_idx = 0
    for slot_i in range(pair_count):
        sx, sy = coast_slots[slot_i % len(coast_slots)]
        rp_be = _find_clear_point(
            Point2D(sx, sy),
            occupied,
            min_sep,
            half_w,
            half_h,
            margin_x,
            margin_y,
            min_y_hu=min_dry_y,
            avoid_mirror_overlap="mirror_x",
        )
        rp_nf = _mirror_point_x(rp_be)
        occupied.extend((rp_be, rp_nf))

        val_mult, b_spot = _roll_resource_traits(rng, options)
        res_idx += 1
        rb = Resource(f"resource-{res_idx:02d}", rp_be.x, rp_be.y, value_multiplier=val_mult, barracks_spot=b_spot)
        res_idx += 1
        rn = Resource(f"resource-{res_idx:02d}", rp_nf.x, rp_nf.y, value_multiplier=val_mult, barracks_spot=b_spot)
        resources.extend((rb, rn))

        hub_be, ep_be, hub_nf, ep_nf = min(hub_pairs, key=lambda pair: _dist(rp_be, pair[0]))
        add_route(RouteType.SIDE, hub_be, rp_be, ep_be, RouteEndpoint.resource(rb.resource_id), flank_w, 0.0)
        add_route(RouteType.SIDE, hub_nf, rp_nf, ep_nf, RouteEndpoint.resource(rn.resource_id), flank_w, 0.0)

    if has_center_resource:
        center_pref = _clamp_point(0.0, half_h * 0.24, half_w, half_h, margin_x, margin_y)
        rp_mid = _find_clear_point(
            center_pref,
            occupied,
            min_sep * 0.7,
            half_w,
            half_h,
            margin_x,
            margin_y,
            min_y_hu=min_dry_y,
        )
        occupied.append(rp_mid)
        val_mult, b_spot = _roll_resource_traits(rng, options)
        res_idx += 1
        r_mid = Resource(f"resource-{res_idx:02d}", rp_mid.x, rp_mid.y, value_multiplier=val_mult, barracks_spot=b_spot)
        resources.append(r_mid)
        r_mid_ep = RouteEndpoint.resource(r_mid.resource_id)
        add_route(RouteType.SIDE, w_pt, rp_mid, w_ep, r_mid_ep, flank_w, 0.0)
        add_route(RouteType.SIDE, e_pt, rp_mid, e_ep, r_mid_ep, flank_w, 0.0)

    return be_base, nf_base, tuple(resources), tuple(junctions), tuple(routes)


def _apply_symmetric_elevation_staging(
    be_base: Base,
    nf_base: Base,
    resources: tuple[Resource, ...],
    junctions: tuple[Junction, ...],
    routes: tuple[Route, ...],
    *,
    max_staging_hu: float,
    style: TerrainStyle,
    rng: np.random.Generator,
) -> tuple[tuple[Resource, ...], tuple[Junction, ...]]:
    """Assign gentle, strictly non-negative (>= 0.0), symmetric ``base_height`` steps.

    Only steps upward from base elevation (never negative) so coastal and island
    archetypes always remain dry above water. Clamps each node's elevation to keep
    every connected route well within gentle drivable grades (<= ~11 degrees).
    """

    cap_hu = max(0.0, float(max_staging_hu))
    if cap_hu <= 0.0:
        return resources, junctions
    # Keep water-bearing styles gentler so dry causeways stay smooth.
    if has_water_style(style):
        cap_hu = min(cap_hu, 192.0)

    max_grade_tan = math.tan(math.radians(11.0))
    base_pts = (Point2D(be_base.x, be_base.y), Point2D(nf_base.x, nf_base.y))
    base_span = max(_dist(base_pts[0], base_pts[1]) * 0.5, 1024.0)

    # Measure shortest attached route length per node to guarantee gentle ramps.
    min_route_len: dict[tuple[str, str], float] = {}
    for route in routes:
        length = sum(_dist(a, b) for a, b in zip(route.points, route.points[1:]))
        for ep in (route.start_endpoint, route.end_endpoint):
            if ep is None:
                continue
            key = (ep.kind.value, ep.node_id)
            prev = min_route_len.get(key)
            if prev is None or length < prev:
                min_route_len[key] = length

    def _safe_tier(pt: Point2D, key: tuple[str, str], jitter: float) -> float:
        d_base = min(_dist(pt, bp) for bp in base_pts)
        # Rise smoothly with distance from team bases (home naturals stay low, mid/flank nodes rise).
        dist_frac = max(0.0, min(1.0, (d_base - base_span * 0.28) / max(base_span * 0.72, 512.0)))
        raw_h = cap_hu * (0.35 + 0.65 * dist_frac) * jitter
        route_cap = min_route_len.get(key, base_span) * max_grade_tan
        h = max(0.0, min(cap_hu, raw_h, route_cap))
        return float(round(h / 32.0) * 32.0)

    def _sym_key(pt: Point2D) -> tuple[float, float]:
        if style is TerrainStyle.COAST:
            return (round(abs(pt.x), 0), round(pt.y, 0))
        return (round(abs(pt.x), 0), round(abs(pt.y), 0))

    jitter_by_group: dict[tuple[str, tuple[float, float]], float] = {}

    def _group_jitter(kind: str, pt: Point2D) -> float:
        gkey = (kind, _sym_key(pt))
        if gkey not in jitter_by_group:
            jitter_by_group[gkey] = float(rng.uniform(0.65, 1.0))
        return jitter_by_group[gkey]

    # Compute symmetric heights per group (using min safe cap across symmetric partners).
    j_raw: dict[str, float] = {
        j.junction_id: _safe_tier(Point2D(j.x, j.y), ("JUNCTION", j.junction_id), _group_jitter("J", Point2D(j.x, j.y)))
        for j in junctions
    }
    j_groups: dict[tuple[float, float], list[str]] = {}
    for j in junctions:
        j_groups.setdefault(_sym_key(Point2D(j.x, j.y)), []).append(j.junction_id)
    for group_ids in j_groups.values():
        unified = min(j_raw[jid] for jid in group_ids)
        for jid in group_ids:
            j_raw[jid] = max(0.0, unified)

    r_raw: dict[str, float] = {
        r.resource_id: _safe_tier(Point2D(r.x, r.y), ("RESOURCE", r.resource_id), _group_jitter("R", Point2D(r.x, r.y)))
        for r in resources
    }
    r_groups: dict[tuple[float, float], list[str]] = {}
    for r in resources:
        r_groups.setdefault(_sym_key(Point2D(r.x, r.y)), []).append(r.resource_id)
    for group_ids in r_groups.values():
        unified = min(r_raw[rid] for rid in group_ids)
        for rid in group_ids:
            r_raw[rid] = max(0.0, unified)

    staged_junctions = tuple(replace(j, base_height=j_raw[j.junction_id]) for j in junctions)
    staged_resources = tuple(replace(r, base_height=r_raw[r.resource_id]) for r in resources)
    return staged_resources, staged_junctions


def generate_random_layout(
    state: ProjectState,
    seed: int,
    options: LayoutGenerationOptions | None = None,
) -> ProjectState:
    """Deterministically build a symmetric, connected, landscape-tailored Empires layout for ``seed``."""

    ensure_valid(state)
    resolved_options = LayoutGenerationOptions() if options is None else options
    style = state.terrain_settings.style
    rng = _rng(int(seed), 911)
    if style is TerrainStyle.COAST:
        be_base, nf_base, resources, junctions, routes = _build_coast_layout(
            state.map_width_hu, state.map_height_hu, rng, resolved_options
        )
    else:
        be_base, nf_base, resources, junctions, routes = _build_point_symmetric_layout(
            state.map_width_hu, state.map_height_hu, style, rng, resolved_options
        )
    if float(resolved_options.elevation_staging_hu) > 0.0:
        resources, junctions = _apply_symmetric_elevation_staging(
            be_base,
            nf_base,
            resources,
            junctions,
            routes,
            max_staging_hu=float(resolved_options.elevation_staging_hu),
            style=style,
            rng=rng,
        )
    default_var = float(state.default_height_variation_hu)
    if default_var > 0.0:
        junctions = tuple(replace(j, height_variation=default_var) for j in junctions)
        routes = tuple(replace(r, height_variation=default_var) for r in routes)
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
            for _res, pad_center, _radius in resource_barracks_pads(state):
                if field.sample_world(pad_center.x, pad_center.y) < wl + 16.0:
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
    layout_options: LayoutGenerationOptions | None = None,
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
            generate_random_layout(state, cand_seed, options=layout_options)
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
    "HIGH_VALUE_RESOURCE_MULTIPLIER",
    "LayoutGenerationOptions",
    "RandomVariantResult",
    "SEED_MAX",
    "SEED_MIN",
    "SeedVerification",
    "SpawnOrientation",
    "evaluate_seed",
    "generate_random_layout",
    "has_layout",
    "layout_signature",
    "pick_random_variant",
]
