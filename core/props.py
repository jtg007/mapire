"""Deterministic decoration placement (D-117): where trees, rocks and bushes stand, never which model.

The core knows abstract *kinds* (footprint, collision, allowed zones); the Source layer maps a kind and a
variant number to a model name.  Placement is derived only from the project state and the analysed height
field, so Preview = Export holds.  Everything solid keeps clear of routes, resources, bases and build plots;
non-solid bushes may stand on corridor floors but never on the flat pads.  Placements come in point-symmetric
pairs (the editor's layouts are point-symmetric, ``core/build_plots.py``), so both teams get the same cover.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import math

import numpy as np

from .errors import CoreError
from .layout import ManualProp, encode_prop_model_ref, Point2D
from .prop_distribution import (
    FIELD_SPOT_RADIUS_HU,
    drivable_ground,
    drop_scattered_trees,
    field_tree_spots,
    large_map_forest_scale,
    spatial_site_rng,
    spatial_site_seed,
    spatial_world_hash_u01,
    spatial_world_order,
    thin_placements,
    tree_ground_mask,
    wood_noise,
)
from .prop_tuning import (
    LocalPropMultiplierField,
    boost_local_route_props,
    extra_rock_dressing,
    has_local_prop_multipliers,
    thin_placements_with_local_multipliers,
)
from .project_state import ProjectState
from .terrain.archetypes import landscape_profile
from .terrain.canyon import canyon_vista_openings, distance_to_routes
from .terrain.heightfield import GridSampling, HeightField
from .terrain.noise import _rng, smooth_value_noise
from .terrain_settings import TerrainStyle

# Zones (all derived from the height field and the layout):
#   plateau  top of the high terrain within PLATEAU_BAND_HU of the corridors (skyline seen from the floor)
#   crest    upper outer perimeter ridge just inside the map edge (breaks the outer rock skyline)
#   cliff    very steep stretched rock faces near corridors (dressed with cliff_rock props)
#   verge    gentle ground on the walls between floor and plateau
#   floor    corridor floors and open ground (non-solid kinds only), away from pads
#   rim      outer ring of each base pad (ground level, where the players spend their time), clear of routes
ZONES = ("plateau", "crest", "cliff", "verge", "floor", "rim")
# Zone "field": single trees and pairs loosely spread over the open field, scaled by ``field_tree_amount``.
# D-133: zone "bowl" (sparse cover inside the flat base bowl), placed after everything else; see ``_bowl_cover``.
# D-124: groups beside the routes (zone "cover"), only with ``cover_density`` > 0.
COVER_GROUPS_PER_1E8 = 165.0      # group centres per 1e8 HU² of eligible ground at cover density 1
COVER_GROUP_SIZE = (3, 7)         # members tried per group (inclusive, exclusive)
COVER_GROUP_RADIUS_HU = 480.0
COVER_LANE_HALF_HU = 200.0        # kept free on both sides of every route centre line
COVER_MAX_ROUTE_DISTANCE_HU = 2800.0
COVER_MAX_SLOPE_DEGREES = 20.0
COVER_KINDS = ("tree", "tree_small", "bush")
# D-126: boulders strictly where the floor meets a steep cliff wall (zone "foot"), scaled by ``cover_density``.
FOOT_ROCKS_PER_1E8 = 48.0
FOOT_REACH_HU = 300.0             # tight distance to steep cliff face that counts as wall foot
FOOT_STEEP_DEGREES = 34.0
FOOT_KINDS = ("rock_large", "rock_medium", "bush")
# D-127: non-solid vegetation patches on open ground, also on base pads (zone "meadow").
MEADOW_GROUPS_PER_1E8 = 8.0
MEADOW_GROUP_SIZE = (3, 6)
MEADOW_GROUP_RADIUS_HU = 210.0
MEADOW_MAX_SLOPE_DEGREES = 12.0
# D-133: a few groups of cover in the outer ring of each flat base bowl (zone "bowl"), sparse on purpose: the
# factory/barracks footprints with their exit lane plus a manoeuvring margin stay free, and a group is dropped
# again if any footprint stops fitting.  Counts and distances are profile hypotheses.
BOWL_GROUPS_PER_BASE = 2
BOWL_GROUP_SIZE = 3
BOWL_GROUP_RADIUS_HU = 250.0
BOWL_RING_RADII_HU = (1950.0, 2200.0, 2400.0)  # inside the flat bowl (flat out to 1.25 pad radii, D-132)
BOWL_KEEP_CLEAR_HU = 512.0  # around factory/barracks rectangles and the factory exit lane
BOWL_MIN_GROUP_GAP_HU = 1500.0
BOWL_KINDS = ("bush", "bush", "bush")  # no solid trees where vehicles leave the factory
BOWL_MAX_SLOPE_DEGREES = 8.0
BASE_RIM_INNER_HU = 1700.0      # nothing inside this radius of a base: starter buildings and the build lane
BASE_RIM_OUTER_EXTRA_HU = 900.0  # ... out to this far beyond the flat pad radius (where the ground starts to rise)

PLATEAU_HEIGHT_FRACTION = 0.8   # of (max - min) height: counts as plateau
CREST_HEIGHT_FRACTION = 0.56    # upper outer ridge crest eligible for skyline woodland & cliff-edge cover
CREST_MIN_EDGE_HU = 440.0       # keep tree canopies & rocks strictly inside the skybox hull wall
CREST_MAX_EDGE_HU = 1760.0      # broad upper outer rim band transitioning into 3D-skybox forests
CLIFF_MIN_SLOPE_DEGREES = 16.0  # rocky wall-foot aprons & stepped benches dressed with cliff_rock props
CLIFF_MAX_SLOPE_DEGREES = 42.0  # never paste isolated balcony rocks onto steep mid-wall faces
CLIFF_ROCK_FOOTPRINT_HU = 460.0  # conservative horizontal hull radius of rockcliff_cluster01b (446x888)
CLIFF_ROCK_WALL_DEPTH_HU = 240.0 # half-depth perpendicular to the contour line (measured 200-249 HU across cliff models)
CLIFF_FOOT_MAX_HEIGHT_FRACTION = 0.32  # lower third of the wall counts as wall-foot apron
CLIFF_SUPPORT_RING_RADIUS_HU = 256.0   # 8-point ground-contact probe ring around the rock base
CLIFF_FOOT_MAX_DROP_HU = 170.0         # max downhill drop across base ring at wall foot
CLIFF_BENCH_MAX_DROP_HU = 120.0        # stricter downhill drop on mid-wall steps/benches
CLIFF_BENCH_MIN_BACKING_HU = 40.0      # bench rocks must back into a rising upslope rock face
CLIFF_BENCH_MAX_HEIGHT_FRACTION = 0.58 # keep cliff rocks off sheer upper rims & green mesa lips
WALL_FOOT_CLUSTER_GROUPS_PER_1E8 = 115.0 # grounded canyonrocks outcrops strictly along steep cliff wall feet
WALL_FOOT_CLUSTER_MIN_GAP_HU = 720.0     # distinct organic outcrops along cliff bases
WALL_FOOT_CLUSTER_SIZE = (3, 5)          # 3-4 interlocking boulders per wall-foot rock cluster
WALL_FOOT_CLUSTER_SPREAD_HU = 320.0      # satellite spread around cluster anchor along wall foot
WALL_FOOT_BASE_REACH_HU = 3200.0         # reach beyond base_pad_radius so outer walls behind bases get clusters
ROADSIDE_GUIDE_MIN_GAP_HU = 680.0        # spaced woodland/bush guide accents along route curves
# Procedural Cliff & Talus Rock Dressing + Multi-Tiered Forest Cluster constants:
CLIFF_NOSE_MIN_GAP_HU = 740.0
TALUS_CLUSTER_MIN_GAP_HU = 680.0
FOREST_GROVE_MIN_GAP_HU = 920.0          # distinct woodland islands with clear open meadows between groves
FOREST_GROVE_RADIUS_RANGE_HU = (540.0, 920.0)
FOREST_MAIN_ROUTE_EXTRA_CLEARANCE_HU = 64.0
TREE_KINDS: frozenset[str] = frozenset({"tree", "tree_small"})
ROCK_KINDS: frozenset[str] = frozenset({"cliff_rock", "rock_large", "rock_medium"})
TREE_ROCK_EXTRA_CLEARANCE_HU = 80.0    # clearance beyond full rock hull + half tree crown so trunks never clip rocks
FLOOR_HEIGHT_FRACTION = 0.15    # below this fraction: floor level
PLATEAU_BAND_HU = 3600.0        # reach from corridors so interior and outer hill plateaus stay forested
SOLID_ROUTE_CLEARANCE_HU = 320.0
PAD_CLEARANCE_HU = 384.0
FLOOR_BUSH_LANE_FRACTION = 0.35  # non-solid floor bushes keep the centre third of a route clear
VISTA_BLOCKADE_INSET_HU = 560.0  # rockslide barrier just inside the tools/toolsclip line (384 HU)
PROPOSAL_COVER = 2.0             # the passes always propose this much; the chosen amounts thin the result
MAX_PROPS = 3200                 # hard safety cap keeping gameplay + skybox + base dressing safely under Source's 4096 static-prop limit
CANDIDATE_POOL_CAP = MAX_PROPS - 200  # pre-thinning candidate ceiling (reserves room for field trees & base-bowl cover)


class PropError(CoreError, ValueError):
    """Invalid prop settings."""


@dataclass(frozen=True)
class PropKind:
    """One abstract decoration kind.

    ``rates`` are placements per 1e8 HU² of eligible area, per zone, at density 1.0.  ``footprint_radius_hu`` is the
    largest horizontal hull radius of the models the Source layer maps to this kind (measured with
    ``tools/research/measure_model_bounds.py``); ``max_slope_degrees`` limits the ground under the kind.
    """

    kind_id: str
    footprint_radius_hu: float
    collides: bool
    max_slope_degrees: float
    rates: tuple[tuple[str, float], ...]


PROP_KINDS: tuple[PropKind, ...] = (
    PropKind("cliff_rock", CLIFF_ROCK_FOOTPRINT_HU, True, CLIFF_MAX_SLOPE_DEGREES, (("cliff", 42.0),)),
    # Multi-tiered forest groves carry the main woodland density; background tree/bush rates
    # gently feather upper rims and plateaus while NEVER scattering isolated rocks on flat meadows.
    PropKind("tree", 294.0, True, 25.0, (("plateau", 12.0), ("crest", 22.0), ("verge", 26.0), ("rim", 42.0))),
    PropKind("tree_small", 160.0, True, 25.0, (("plateau", 12.0), ("crest", 20.0), ("verge", 30.0), ("rim", 52.0))),
    # Geological rule: rocks never scatter across flat green meadows/rims/verges — only cliff faces,
    # cliff noses, and immediate steep wall-foot talus (via wall_foot and _cliff_and_talus_rock_dressing).
    PropKind("rock_large", 305.0, True, 34.0, ()),
    PropKind("rock_medium", 162.0, True, 30.0, ()),
    PropKind("bush", 60.0, False, 30.0, (("plateau", 24.0), ("verge", 48.0), ("floor", 36.0), ("rim", 120.0))),
)
_KIND_BY_ID: dict[str, PropKind] = {kind.kind_id: kind for kind in PROP_KINDS}


def _edge_margin_for_kind(kind: PropKind) -> float:
    """Minimum distance (HU) from the map boundary so prop crowns/hulls never clip the skybox wall."""

    return max(320.0, float(kind.footprint_radius_hu) + 128.0)
_CLIFF_RING_OFFSETS: tuple[tuple[float, float], ...] = tuple(
    (
        CLIFF_SUPPORT_RING_RADIUS_HU * math.cos(i * math.pi / 4.0),
        CLIFF_SUPPORT_RING_RADIUS_HU * math.sin(i * math.pi / 4.0),
    )
    for i in range(8)
)


def tree_rock_min_distance_hu(kind_a: str, kind_b: str) -> float:
    """Minimum horizontal centre distance between a tree and a rock prop (0 for non tree-rock pairs)."""

    if kind_a in TREE_KINDS and kind_b in ROCK_KINDS:
        tree_id, rock_id = kind_a, kind_b
    elif kind_b in TREE_KINDS and kind_a in ROCK_KINDS:
        tree_id, rock_id = kind_b, kind_a
    else:
        return 0.0
    return (
        _KIND_BY_ID[rock_id].footprint_radius_hu
        + 0.5 * _KIND_BY_ID[tree_id].footprint_radius_hu
        + TREE_ROCK_EXTRA_CLEARANCE_HU
    )


_TREE_ROCK_GAP: dict[str, dict[str, float]] = {
    a.kind_id: {b.kind_id: tree_rock_min_distance_hu(a.kind_id, b.kind_id) for b in PROP_KINDS}
    for a in PROP_KINDS
}


def _make_fast_sampler(field: HeightField):
    """Bit-exact inline bilinear sampler matching ``HeightField.sample_world`` for in-bounds coordinates."""

    vals = field.values.tolist()
    world_w = field.world_width_hu
    world_h = field.world_height_hu
    half_w = world_w / 2.0
    half_h = world_h / 2.0
    max_gx = field.grid_width - 1
    max_gy = field.grid_height - 1
    max_x0 = field.grid_width - 2
    max_y0 = field.grid_height - 2
    floor = math.floor

    def sample(x: float, y: float) -> float:
        grid_x = (x + half_w) / world_w * max_gx
        grid_y = (y + half_h) / world_h * max_gy
        x0 = floor(grid_x)
        if x0 > max_x0:
            x0 = max_x0
        y0 = floor(grid_y)
        if y0 > max_y0:
            y0 = max_y0
        tx = grid_x - x0
        ty = grid_y - y0
        r0 = vals[y0]
        r1 = vals[y0 + 1]
        omt = 1.0 - tx
        top = r0[x0] * omt + r0[x0 + 1] * tx
        bottom = r1[x0] * omt + r1[x0 + 1] * tx
        return top * (1.0 - ty) + bottom * ty

    return sample


def _cliff_rock_has_ground_contact(
    field: HeightField,
    x: float,
    y: float,
    low: float,
    span: float,
    *,
    _sample=None,
) -> bool:
    """True only when a cliff_rock sits solidly at the wall foot or on a backed bench (never mid-sheer-wall)."""

    if span <= 0.0:
        return False
    sample = field.sample_world if _sample is None else _sample
    half_w, half_h = field.world_width_hu / 2.0, field.world_height_hu / 2.0
    zc = sample(x, y)
    rel_height = (zc - low) / span
    if rel_height > CLIFF_BENCH_MAX_HEIGHT_FRACTION:
        return False
    s_step = 112.0
    gx = (sample(min(x + s_step, half_w), y) - sample(max(x - s_step, -half_w), y)) / (2.0 * s_step)
    gy = (sample(x, min(y + s_step, half_h)) - sample(x, max(y - s_step, -half_h))) / (2.0 * s_step)
    local_slope = math.degrees(math.atan(math.hypot(gx, gy)))
    if local_slope > CLIFF_MAX_SLOPE_DEGREES + 4.0:
        return False
    is_foot = rel_height <= CLIFF_FOOT_MAX_HEIGHT_FRACTION
    if not is_foot and local_slope > 34.0:
        return False
    ring_min = math.inf
    ring_max = -math.inf
    for dx, dy in _CLIFF_RING_OFFSETS:
        rx = x + dx
        if rx < -half_w:
            rx = -half_w
        elif rx > half_w:
            rx = half_w
        ry = y + dy
        if ry < -half_h:
            ry = -half_h
        elif ry > half_h:
            ry = half_h
        rz = sample(rx, ry)
        if rz < ring_min:
            ring_min = rz
        if rz > ring_max:
            ring_max = rz
    downhill_drop = zc - ring_min
    upslope_rise = ring_max - zc
    if is_foot:
        return downhill_drop <= CLIFF_FOOT_MAX_DROP_HU and upslope_rise >= CLIFF_BENCH_MIN_BACKING_HU
    return downhill_drop <= CLIFF_BENCH_MAX_DROP_HU and upslope_rise >= CLIFF_BENCH_MIN_BACKING_HU


@dataclass(frozen=True)
class PropSettings:
    """``density`` scales every rate (0 = no props); ``seed_offset`` re-rolls the layout without touching terrain."""

    density: float = 1.0
    seed_offset: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.density)) or float(self.density) < 0.0:
            raise PropError("props.density must be a finite number >= 0")


@dataclass(frozen=True)
class PropPlacement:
    kind_id: str
    variant: int
    x: float
    y: float
    yaw_degrees: float
    zone: str
    z_offset_hu: float = 0.0
    placement_id: str | None = None
    model_path: str | None = None
    scale: float = 1.0


def _placement_id(kind_id: str, variant: int, x: float, y: float, yaw: float, zone: str) -> str:
    payload = f"{kind_id}|{variant}|{x:.6f}|{y:.6f}|{yaw % 360.0:.6f}|{zone}".encode("ascii")
    return "generated:" + hashlib.sha256(payload).hexdigest()[:24]


def manual_prop_placements(state: ProjectState) -> tuple[PropPlacement, ...]:
    """Convert user-placed ``ProjectState.manual_props`` to ``PropPlacement`` records."""

    return tuple(_manual_placement(prop) for prop in state.manual_props)


def _manual_placement(prop: ManualProp) -> PropPlacement:
    return PropPlacement(
        kind_id=prop.kind_id,
        variant=int(prop.variant),
        x=float(prop.x),
        y=float(prop.y),
        yaw_degrees=float(prop.yaw_degrees) % 360.0,
        zone="manual",
        z_offset_hu=float(prop.z_offset_hu),
        placement_id=prop.prop_id,
        model_path=encode_prop_model_ref(prop.model_path, prop.model_id),
        scale=float(prop.scale),
    )


def filter_procedural_props_by_allowed_models(
    state: ProjectState,
    placements: tuple[PropPlacement, ...],
) -> tuple[PropPlacement, ...]:
    """Drop procedural placements whose ``kind_id`` has 0 allowed spawn models; never touch manual props."""

    disabled = state.allowed_spawn_models.disabled_kinds()
    if not disabled or not placements:
        return placements
    return tuple(
        placement
        for placement in placements
        if placement.zone == "manual" or placement.kind_id not in disabled
    )


def all_prop_placements(
    state: ProjectState,
    field: HeightField | None,
    settings: PropSettings | None = None,
) -> tuple[PropPlacement, ...]:
    """Resolve procedural props, V2 prop zones/erases, saved edits and manual props for preview and export."""

    from .prop_zones import apply_prop_zones_and_erases

    resolved = settings if settings is not None else PropSettings()
    auto = propose_props(state, field, resolved) if field is not None and resolved.density > 0.0 else ()
    # Keep procedural props off freshly graded tank ramps (SculptKind.RAMP) without altering zero-ramp maps.
    ramp_strokes = tuple(
        s for s in state.terrain_settings.sculpt_strokes if s.kind.value == "ramp" and len(s.points) >= 2
    )
    if ramp_strokes and auto:
        from .terrain.grade_ramp import RAMP_DECK_WIDTH_FRACTION

        def _on_ramp_deck(px: float, py: float) -> bool:
            for stroke in ramp_strokes:
                deck_r = max(48.0, float(stroke.radius_hu) * RAMP_DECK_WIDTH_FRACTION + 32.0)
                r_sq = deck_r * deck_r
                for a, b in zip(stroke.points, stroke.points[1:]):
                    dx, dy = b.x - a.x, b.y - a.y
                    lsq = dx * dx + dy * dy
                    if lsq <= 1e-9:
                        d_sq = (px - a.x) ** 2 + (py - a.y) ** 2
                    else:
                        t = max(0.0, min(1.0, ((px - a.x) * dx + (py - a.y) * dy) / lsq))
                        qx, qy = a.x + t * dx, a.y + t * dy
                        d_sq = (px - qx) ** 2 + (py - qy) ** 2
                    if d_sq <= r_sq:
                        return True
            return False

        auto = tuple(p for p in auto if not _on_ramp_deck(float(p.x), float(p.y)))
    auto = apply_prop_zones_and_erases(state, field, auto, max_total_props=MAX_PROPS)
    if state.structures and auto:
        from .structures import STRUCTURE_KEEP_CLEAR_MARGIN_HU, point_inside_structure_footprint

        auto = tuple(
            placement
            for placement in auto
            if not any(
                point_inside_structure_footprint(
                    structure, placement.x, placement.y, margin_hu=STRUCTURE_KEEP_CLEAR_MARGIN_HU
                )
                for structure in state.structures
            )
        )
    auto = filter_procedural_props_by_allowed_models(state, auto)
    overrides = {item.source_id: item.replacement for item in state.generated_prop_overrides}
    promoted = tuple(_manual_placement(prop) for prop in overrides.values() if prop is not None)
    return (
        tuple(placement for placement in auto if placement.placement_id not in overrides)
        + promoted
        + manual_prop_placements(state)
    )


def prop_amounts(state: ProjectState) -> dict[str, float]:
    """Amount per kind (1 = normal): the overall amount times the kind's own slider.

    ``cover_density`` 2 is the normal overall amount.  At 0 the editor places no props at all
    (``source.skybox_assets.gui_starter_profile``); callers asking for props explicitly then get the normal amount.
    """

    settings = state.terrain_settings
    overall = float(settings.cover_density) / 2.0 if settings.cover_density > 0.0 else 1.0
    trees, bushes, rocks = (
        overall * float(value) for value in (settings.tree_amount, settings.bush_amount, settings.rock_amount)
    )
    return {
        "tree": trees, "tree_small": trees, "bush": bushes,
        "cliff_rock": rocks, "rock_large": rocks, "rock_medium": rocks,
    }


def _water_level_hu(state: ProjectState) -> float | None:
    style = state.terrain_settings.style
    if state.terrain_result is not None and state.terrain_result.style is style:
        return state.terrain_result.water_level_hu
    return 280.0 if landscape_profile(style).uses_water else None


def _field_trees(state: ProjectState, spots, placed: list[PropPlacement], unoccupied, claim, *, mirror_y: float, undergrowth: bool) -> None:
    """One to three trees and a little undergrowth per spot; every spot has its own random stream."""

    recipes = (
        ("tree", "bush"),
        ("tree_small", "bush"),
        ("tree", "tree_small", "bush"),
        ("tree_small", "tree_small", "bush"),
        ("tree", "tree_small", "tree_small", "bush", "bush"),
    )
    for cx, cy in spots:
        if len(placed) + 2 > MAX_PROPS:
            break
        rng = spatial_site_rng(int(state.seed), 4400, int(round(cx * 4.0)), int(round(cy * 4.0)))
        recipe = recipes[int(rng.integers(0, len(recipes)))]
        for kind_id in recipe:
            if len(placed) + 2 > MAX_PROPS:
                break
            if kind_id == "bush" and not undergrowth:
                continue
            kind = _KIND_BY_ID[kind_id]
            radius = 0.6 * kind.footprint_radius_hu if kind.collides else 30.0
            for _ in range(12):
                angle = float(rng.random()) * 2.0 * math.pi
                reach = math.sqrt(float(rng.random())) * FIELD_SPOT_RADIUS_HU
                x, y = cx + reach * math.cos(angle), cy + reach * math.sin(angle)
                yaw, variant = float(rng.random() * 360.0), int(rng.integers(0, 1 << 16))
                mx, my = -x, mirror_y * y
                if not (
                    unoccupied(x, y, radius, kind.collides, kind_id)
                    and unoccupied(mx, my, radius, kind.collides, kind_id)
                ):
                    continue
                mirror_yaw = (yaw + 180.0 if mirror_y < 0.0 else 180.0 - yaw) % 360.0
                placed.append(PropPlacement(kind_id, variant, x, y, yaw, "field"))
                placed.append(PropPlacement(kind_id, variant, mx, my, mirror_yaw, "field"))
                claim(x, y, radius, kind_id)
                claim(mx, my, radius, kind_id)
                break


def _protected_distance(
    state: ProjectState, shape: tuple[int, int], field: HeightField
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(pad_clearance, other_pad_clearance, base_distance, route_ratio, route_edge_clearance)`` per cell:
    distance (HU) beyond the nearest pad edge (all pads / resource and plot pads only), distance to the nearest
    base centre, distance to the nearest route divided by that route's half width (1 = at the corridor edge),
    and signed distance in HU beyond the nearest route corridor edge (0 = at the corridor edge)."""

    sampling = GridSampling(grid_width=field.grid_width, grid_height=field.grid_height)
    xs = np.linspace(-field.world_width_hu / 2.0, field.world_width_hu / 2.0, field.grid_width)
    ys = np.linspace(-field.world_height_hu / 2.0, field.world_height_hu / 2.0, field.grid_height)
    grid_x, grid_y = np.meshgrid(xs, ys)
    settings = state.terrain_settings
    from .build_plots import resource_barracks_pads
    from .layout import Point2D
    from .terrain.geology import asymmetric_pad_angle_factor, organic_coordinate_warp
    from .terrain.noise import _rng as _terrain_rng

    # Outward-only point-symmetric organic feathering (coordinate domain warp + asymmetric
    # odd/even angular lobes + multi-scale noise) breaks circular tree/rock-line rings around
    # bases, build plots, barracks spots, and resource points while strictly preserving >= 100%
    # of every pad's gameplay clearance radius!
    edge_broad = smooth_value_noise(
        int(state.seed), 47, field.world_width_hu, field.world_height_hu,
        field.grid_width, field.grid_height, 1450.0,
    )
    edge_fine = smooth_value_noise(
        int(state.seed), 53, field.world_width_hu, field.world_height_hu,
        field.grid_width, field.grid_height, 560.0,
    )
    edge_broad_sym = 0.5 * (edge_broad + edge_broad[::-1, ::-1])
    edge_fine_sym = 0.5 * (edge_fine + edge_fine[::-1, ::-1])
    edge_sym = 0.62 * edge_broad_sym + 0.38 * edge_fine_sym
    warp_dx, warp_dy = organic_coordinate_warp(
        int(state.seed),
        field.world_width_hu,
        field.world_height_hu,
        sampling,
        symmetry="point",
        amplitude_hu=min(min(field.world_width_hu, field.world_height_hu) * 0.055, 680.0),
        stream=853,
    )
    rng_pad = _terrain_rng(int(state.seed), 839)
    phi_a = float(rng_pad.uniform(0.0, math.pi))
    phi_b = float(rng_pad.uniform(0.0, math.pi))

    def _organic_pad_clearance(cx: float, cy: float, radius: float) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(signed_clearance_hu, effective_distance_hu)`` strictly ``<= raw_r - radius``."""

        dx = grid_x - cx
        dy = grid_y - cy
        raw_r = np.hypot(dx, dy)
        pt_phase = math.sin(abs(cx) * 0.00037 + abs(cy) * 0.00053) * 0.85
        ramp = np.clip(raw_r / max(radius * 1.10, 420.0), 0.0, 1.0)
        ramp = ramp * ramp * (3.0 - 2.0 * ramp)
        warped_r = np.hypot(dx + 0.34 * warp_dx * ramp, dy + 0.34 * warp_dy * ramp)
        eff_r = np.maximum(np.minimum(warped_r, raw_r), raw_r * 0.90)
        ang_01 = asymmetric_pad_angle_factor(
            dx, dy, Point2D(cx, cy), symmetry="point",
            phi_a=phi_a, phi_b=phi_b, pt_phase=pt_phase, is_small_pad=(radius <= 800.0),
        )
        alcove = np.power(np.clip(0.42 * edge_sym + 0.58 * ang_01, 0.0, 1.0), 1.75)
        extra_span = min(max(radius * 0.28, 220.0), 420.0)
        extra = extra_span * alcove + 80.0 * edge_fine_sym * (0.25 + 0.75 * alcove)
        return eff_r - (radius + extra), eff_r - extra * 0.35

    other: list[tuple[float, float, float]] = []
    for r in state.resources:
        rr = float(r.radius_hu) if r.radius_hu is not None else (
            float(settings.resource_pad_radius_hu) if settings.resource_pad_radius_hu is not None else 0.0
        )
        if rr > 0.0:
            other.append((r.x, r.y, rr))
    other += [(p.x, p.y, float(p.radius_hu)) for p in state.build_plots]
    other += [(center.x, center.y, float(radius)) for _res, center, radius in resource_barracks_pads(state)]
    other_pad = np.full(shape, np.inf)
    for x, y, radius in other:
        clr, _ = _organic_pad_clearance(float(x), float(y), float(radius))
        other_pad = np.minimum(other_pad, clr)

    default_base_r = float(settings.base_pad_radius_hu) if settings.base_pad_radius_hu is not None else 2048.0
    base_distance = np.full(shape, np.inf)
    base_pad_clr = np.full(shape, np.inf)
    has_any_base_pad = settings.base_pad_radius_hu is not None
    for base in (state.be_base, state.nf_base):
        if base is not None:
            b_r = float(base.radius_hu) if base.radius_hu is not None else default_base_r
            if base.radius_hu is not None:
                has_any_base_pad = True
            clr, eff_dist = _organic_pad_clearance(float(base.x), float(base.y), b_r)
            base_pad_clr = np.minimum(base_pad_clr, clr)
            base_distance = np.minimum(base_distance, eff_dist)

    pad = other_pad
    if has_any_base_pad:
        pad = np.minimum(pad, base_pad_clr)
    ratio = np.full(shape, np.inf)
    edge_clearance = np.full(shape, np.inf)
    for route in sorted(state.routes, key=lambda item: item.route_id):
        distance = distance_to_routes((route,), field.world_width_hu, field.world_height_hu, sampling)
        half_w = float(route.width_hu) / 2.0
        ratio = np.minimum(ratio, distance / half_w)
        edge_clearance = np.minimum(edge_clearance, distance - half_w)
    return pad, other_pad, base_distance, ratio, edge_clearance


def _slope_degrees(field: HeightField) -> np.ndarray:
    gy, gx = np.gradient(
        field.values,
        field.world_height_hu / (field.grid_height - 1),
        field.world_width_hu / (field.grid_width - 1),
    )
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def _zone_masks_from_fields(
    state: ProjectState,
    field: HeightField,
    protected: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    slope: np.ndarray,
) -> dict[str, dict[str, np.ndarray]]:
    values = field.values
    low, high = float(values.min()), float(values.max())
    if state.terrain_settings.edge_ridge_hu > 0.0:
        # The skyline ridge must not shift what counts as corridor floor or plateau.
        high = min(high, low + float(state.terrain_settings.terrain_height_hu))
    span = high - low
    pad, other_pad, base_distance, ratio, route_edge_clearance = protected
    # Smoothed slope: single steep cells inside a gentle area do not veto a whole prop footprint.
    plateau = values >= low + PLATEAU_HEIGHT_FRACTION * span
    floor = values <= low + FLOOR_HEIGHT_FRACTION * span
    verge = ~plateau & ~floor
    xs = np.linspace(-field.world_width_hu / 2.0, field.world_width_hu / 2.0, field.grid_width)
    ys = np.linspace(-field.world_height_hu / 2.0, field.world_height_hu / 2.0, field.grid_height)
    grid_x, grid_y = np.meshgrid(xs, ys)
    to_edge = np.minimum(field.world_width_hu / 2.0 - np.abs(grid_x), field.world_height_hu / 2.0 - np.abs(grid_y))
    crest = (
        (span > 0.0)
        & (to_edge >= CREST_MIN_EDGE_HU)
        & (to_edge <= CREST_MAX_EDGE_HU)
        & (values >= low + CREST_HEIGHT_FRACTION * span)
    )
    half_widths = np.array([float(r.width_hu) / 2.0 for r in state.routes]) if state.routes else np.array([1024.0])
    near_corridor = ratio * float(half_widths.min()) <= PLATEAU_BAND_HU
    base_wall_reach = float(state.terrain_settings.base_pad_radius_hu or 2048.0) + WALL_FOOT_BASE_REACH_HU
    near_base_wall = base_distance <= base_wall_reach
    cliff = (
        (span > 0.0)
        & (slope >= max(CLIFF_MIN_SLOPE_DEGREES, 26.0))
        & (slope <= CLIFF_MAX_SLOPE_DEGREES)
        & (near_corridor | near_base_wall)
        & (values >= low + 0.015 * span)
        & (values <= low + CLIFF_BENCH_MAX_HEIGHT_FRACTION * span)
    )
    # ratio is relative to each route's own half width; "beyond the corridor edge by the clearance" is
    # ratio >= 1 + clearance / half_width of the narrowest route (conservative for wider routes).
    clear_of_routes = ratio >= 1.0 + SOLID_ROUTE_CLEARANCE_HU / float(half_widths.min())
    off_pads = pad >= PAD_CLEARANCE_HU
    result: dict[str, dict[str, np.ndarray]] = {}
    for kind in PROP_KINDS:
        by_zone: dict[str, np.ndarray] = {}
        for zone, _ in kind.rates:
            pad_ok = off_pads
            max_slope = kind.max_slope_degrees
            if zone == "plateau":
                base = plateau & near_corridor
            elif zone == "crest":
                base = crest
            elif zone == "cliff":
                base = cliff
                # Contour-aligned cliff rocks project ~CLIFF_ROCK_WALL_DEPTH_HU perpendicular to the wall.
                pad_ok = pad >= PAD_CLEARANCE_HU + CLIFF_ROCK_WALL_DEPTH_HU
            elif zone == "verge":
                base = verge
            elif zone == "rim":
                outer = float(state.terrain_settings.base_pad_radius_hu or 0.0) + BASE_RIM_OUTER_EXTRA_HU
                base = (base_distance >= BASE_RIM_INNER_HU) & (base_distance <= outer)
                pad_ok = other_pad >= PAD_CLEARANCE_HU
            else:
                base = floor
            mask = base & (slope <= max_slope) & pad_ok
            if kind.collides:
                if zone == "cliff":
                    mask &= route_edge_clearance >= SOLID_ROUTE_CLEARANCE_HU + CLIFF_ROCK_WALL_DEPTH_HU
                else:
                    mask &= clear_of_routes
            elif zone in ("floor", "rim"):
                mask &= ratio >= FLOOR_BUSH_LANE_FRACTION
            by_zone[zone] = mask
        result[kind.kind_id] = by_zone
    return result


def filter_props_after_sculpt(
    state: ProjectState,
    base_field: HeightField,
    sculpted_field: HeightField,
    placements: tuple[PropPlacement, ...],
) -> tuple[PropPlacement, ...]:
    """Keep props outside sculpted strokes untouched; remove only locally invalidated ones."""

    if not placements:
        return ()
    delta = np.abs(sculpted_field.values - base_field.values)
    if float(delta.max()) <= 1e-6:
        return placements
    changed_rows, changed_cols = np.nonzero(delta > 1e-6)
    if changed_rows.size == 0:
        return placements
    half_w = sculpted_field.world_width_hu / 2.0
    half_h = sculpted_field.world_height_hu / 2.0
    cell_x = sculpted_field.world_width_hu / (sculpted_field.grid_width - 1)
    cell_y = sculpted_field.world_height_hu / (sculpted_field.grid_height - 1)
    s_step = 112.0
    pad = s_step + max(cell_x, cell_y) + 1.0
    min_x = -half_w + float(changed_cols.min()) * cell_x - pad
    max_x = -half_w + float(changed_cols.max()) * cell_x + pad
    min_y = -half_h + float(changed_rows.min()) * cell_y - pad
    max_y = -half_h + float(changed_rows.max()) * cell_y + pad
    sample_base = None
    sample_sculpt = None
    field_low = 0.0
    field_span = 0.0
    kept: list[PropPlacement] = []
    for prop in placements:
        if prop.zone == "manual":
            kept.append(prop)
            continue
        px = max(-half_w, min(half_w, float(prop.x)))
        py = max(-half_h, min(half_h, float(prop.y)))
        if px < min_x or px > max_x or py < min_y or py > max_y:
            kept.append(prop)
            continue
        if sample_base is None:
            sample_base = _make_fast_sampler(base_field)
            sample_sculpt = _make_fast_sampler(sculpted_field)
            field_low = float(sculpted_field.values.min())
            field_high = float(sculpted_field.values.max())
            if state.terrain_settings.edge_ridge_hu > 0.0:
                field_high = min(field_high, field_low + float(state.terrain_settings.terrain_height_hu))
            field_span = field_high - field_low
        assert sample_sculpt is not None
        # Only re-validate props whose local neighborhood was modified by sculpt strokes.
        changed = abs(sample_sculpt(px, py) - sample_base(px, py)) > 1e-3
        if not changed:
            for dx, dy in ((s_step, 0.0), (-s_step, 0.0), (0.0, s_step), (0.0, -s_step)):
                nx = max(-half_w, min(half_w, px + dx))
                ny = max(-half_h, min(half_h, py + dy))
                if abs(sample_sculpt(nx, ny) - sample_base(nx, ny)) > 1e-3:
                    changed = True
                    break
        if not changed:
            kept.append(prop)
            continue
        kind = _KIND_BY_ID.get(prop.kind_id)
        if kind is None:
            kept.append(prop)
            continue
        if prop.zone == "cliff_mask":
            if abs(sample_sculpt(px, py) - sample_base(px, py)) <= 48.0:
                kept.append(prop)
            continue
        gx = (sample_sculpt(min(px + s_step, half_w), py) - sample_sculpt(max(px - s_step, -half_w), py)) / (2.0 * s_step)
        gy = (sample_sculpt(px, min(py + s_step, half_h)) - sample_sculpt(px, max(py - s_step, -half_h))) / (2.0 * s_step)
        local_slope = math.degrees(math.atan(math.hypot(gx, gy)))
        if local_slope > kind.max_slope_degrees + 6.0:
            continue
        if prop.kind_id == "cliff_rock" and not _cliff_rock_has_ground_contact(
            sculpted_field, px, py, field_low, field_span, _sample=sample_sculpt
        ):
            continue
        kept.append(prop)
    return tuple(kept)


_filter_props_after_sculpt = filter_props_after_sculpt


def propose_props(
    state: ProjectState,
    field: HeightField,
    settings: PropSettings = PropSettings(),
) -> tuple[PropPlacement, ...]:
    """Deterministic, point-symmetric decoration for one committed height field."""

    if settings.density <= 0.0:
        return ()
    if field.unsculpted_values is not None:
        base_field = field.unsculpted_field
        base_props = propose_props(state, base_field, settings)
        return filter_props_after_sculpt(state, base_field, field, base_props)
    protected = _protected_distance(state, field.values.shape, field)
    pad_all, other_pad_all, base_dist_all, _ratio_all, route_edge_all = protected
    slope_grid = _slope_degrees(field)
    drivable = drivable_ground(field, slope_grid, route_edge_all, base_dist_all, _water_level_hu(state))
    is_coast = state.terrain_settings.style is TerrainStyle.COAST  # teams mirrored left/right, sea to the south
    woods = wood_noise(int(state.seed), field, mirror_x=is_coast)
    sampling = GridSampling(grid_width=field.grid_width, grid_height=field.grid_height)
    centre_distance: np.ndarray | None = (
        distance_to_routes(state.routes, field.world_width_hu, field.world_height_hu, sampling)
        if state.routes
        else None
    )
    tree_ground = tree_ground_mask(
        field,
        woods,
        drivable,
        pad_all,
        route_edge_clearance=route_edge_all,
        route_centre_distance=centre_distance,
    )
    masks = _zone_masks_from_fields(state, field, protected, slope_grid)
    fast_sample = _make_fast_sampler(field)
    cell_w = field.world_width_hu / (field.grid_width - 1)
    cell_h = field.world_height_hu / (field.grid_height - 1)
    cell_area = cell_w * cell_h
    base_seed = int(state.seed) + int(settings.seed_offset) * 7919
    rng = _rng(base_seed, 41)
    placed: list[PropPlacement] = []
    occupied: dict[int, list[tuple[float, float, float, str]]] = {}
    bucket = 960.0  # >= 2 * max footprint_radius_hu (920 HU) so 3x3 neighbour lookup never misses a pair
    field_low, field_high = float(field.values.min()), float(field.values.max())
    if state.terrain_settings.edge_ridge_hu > 0.0:
        field_high = min(field_high, field_low + float(state.terrain_settings.terrain_height_hu))
    field_span = field_high - field_low
    occupied_get = occupied.get
    floor = math.floor
    hypot = math.hypot

    def free(x: float, y: float, radius: float, collides: bool, kind_id: str) -> bool:
        # Every pass asks here first, so no pass can put a solid tree into the vehicle space.
        if kind_id in TREE_KINDS and not tree_ground[
            min(max(int(round((y + field.world_height_hu / 2.0) / cell_h)), 0), field.grid_height - 1),
            min(max(int(round((x + field.world_width_hu / 2.0) / cell_w)), 0), field.grid_width - 1),
        ]:
            return False
        return unoccupied(x, y, radius, collides, kind_id)

    def unoccupied(x: float, y: float, radius: float, collides: bool, kind_id: str) -> bool:
        gx = floor(x / bucket)
        gy = floor(y / bucket) + 32768
        gap_map = _TREE_ROCK_GAP[kind_id]
        for ix in (gx - 1, gx, gx + 1):
            base_k = ix * 65536
            for iy in (gy - 1, gy, gy + 1):
                items = occupied_get(base_k + iy)
                if items is None:
                    continue
                for ox, oy, orad, okind in items:
                    gap = radius + orad if collides else 0.5 * (radius + orad)
                    tree_rock_gap = gap_map[okind]
                    if tree_rock_gap > gap:
                        gap = tree_rock_gap
                    dx = x - ox
                    if -gap < dx < gap:
                        dy = y - oy
                        if -gap < dy < gap and hypot(dx, dy) < gap:
                            return False
        return True

    def claim(x: float, y: float, radius: float, kind_id: str) -> None:
        occupied.setdefault(floor(x / bucket) * 65536 + (floor(y / bucket) + 32768), []).append(
            (x, y, radius, kind_id)
        )

    cover = PROPOSAL_COVER if state.terrain_settings.cover_density > 0.0 else 0.0
    kinds = _KIND_BY_ID
    near_wall: np.ndarray | None = None
    if state.routes:
        steep_wf = slope_grid >= FOOT_STEEP_DEGREES
        near_wall = np.zeros(steep_wf.shape, dtype=bool)
        rx_wf, ry_wf = max(1, int(FOOT_REACH_HU / cell_w)), max(1, int(FOOT_REACH_HU / cell_h))
        for dy in range(-ry_wf, ry_wf + 1):
            for dx in range(-rx_wf, rx_wf + 1):
                near_wall |= np.roll(steep_wf, (dy, dx), axis=(0, 1))
    if cover > 0.0 and state.routes:
        # Place wall-foot canyonrocks/rockcliff_cluster* formations FIRST (before rim trees/bushes)
        # so the long outer cliff walls behind both bases get grounded multi-boulder outcrops while
        # subsequent trees naturally keep full tree<->rock clearance around them.
        assert centre_distance is not None and near_wall is not None
        base_pad_r = float(state.terrain_settings.base_pad_radius_hu or 2048.0)
        base_reach = base_pad_r + WALL_FOOT_BASE_REACH_HU
        wf_pad_ok = (other_pad_all >= PAD_CLEARANCE_HU) & (base_dist_all >= max(BASE_RIM_INNER_HU, base_pad_r - 64.0))
        wf_mask = (
            (field_span > 0.0)
            & (field.values <= field_low + 0.24 * field_span)
            & (slope_grid <= 40.0)
            & near_wall
            & wf_pad_ok
            & (route_edge_all >= SOLID_ROUTE_CLEARANCE_HU + CLIFF_ROCK_WALL_DEPTH_HU)
            & ((centre_distance <= PLATEAU_BAND_HU) | (base_dist_all <= base_reach))
        )
        wf_mask &= wf_mask[::-1, ::-1]
        wf_cells = np.argwhere(wf_mask)
        wf_target = min(24, int(round(WALL_FOOT_CLUSTER_GROUPS_PER_1E8 * cover * len(wf_cells) * cell_area / 1e8 / 2.0)))
        wf_anchors: list[tuple[float, float]] = []
        half_w, half_h = field.world_width_hu / 2.0, field.world_height_hu / 2.0
        wf_keys = spatial_world_hash_u01(base_seed, 101, field, wf_cells) if len(wf_cells) else np.empty(0)
        near_base_idx = sorted(
            (i for i, (r, c) in enumerate(wf_cells) if base_dist_all[r, c] <= base_pad_r + 1200.0),
            key=lambda i: (float(wf_keys[i]), int(wf_cells[i, 0]), int(wf_cells[i, 1])),
        )
        other_idx = sorted(
            (i for i, (r, c) in enumerate(wf_cells) if base_dist_all[r, c] > base_pad_r + 1200.0),
            key=lambda i: (float(wf_keys[i]), int(wf_cells[i, 0]), int(wf_cells[i, 1])),
        )
        wf_order = near_base_idx + other_idx

        def _wf_ground_ok(px: float, py: float, kind_id: str) -> bool:
            edge_m = _edge_margin_for_kind(kinds[kind_id])
            if abs(px) > half_w - edge_m or abs(py) > half_h - edge_m:
                return False
            c = int(round((px + half_w) / cell_w))
            r = int(round((py + half_h) / cell_h))
            if not (0 <= r < field.grid_height and 0 <= c < field.grid_width):
                return False
            if not wf_pad_ok[r, c] or not near_wall[r, c]:
                return False
            if route_edge_all[r, c] < SOLID_ROUTE_CLEARANCE_HU + CLIFF_ROCK_WALL_DEPTH_HU:
                return False
            if kind_id == "cliff_rock":
                s_step = 112.0
                gx_c = (fast_sample(min(px + s_step, half_w), py) - fast_sample(max(px - s_step, -half_w), py)) / (2.0 * s_step)
                gy_c = (fast_sample(px, min(py + s_step, half_h)) - fast_sample(px, max(py - s_step, -half_h))) / (2.0 * s_step)
                if math.degrees(math.atan(math.hypot(gx_c, gy_c))) < 14.0:
                    return False
                return _cliff_rock_has_ground_contact(field, px, py, field_low, field_span, _sample=fast_sample)
            zc = fast_sample(px, py)
            if zc > field_low + 0.28 * field_span:
                return False
            s_step = 112.0
            gx = (fast_sample(min(px + s_step, half_w), py) - fast_sample(max(px - s_step, -half_w), py)) / (2.0 * s_step)
            gy = (fast_sample(px, min(py + s_step, half_h)) - fast_sample(px, max(py - s_step, -half_h))) / (2.0 * s_step)
            local_deg = math.degrees(math.atan(math.hypot(gx, gy)))
            if local_deg < 7.0 or local_deg > 36.0:
                return False
            ring_min = math.inf
            ring_max = -math.inf
            for rdx, rdy in _CLIFF_RING_OFFSETS:
                rz = fast_sample(
                    max(-half_w, min(half_w, px + rdx)),
                    max(-half_h, min(half_h, py + rdy)),
                )
                if rz < ring_min:
                    ring_min = rz
                if rz > ring_max:
                    ring_max = rz
            return (zc - ring_min) <= CLIFF_FOOT_MAX_DROP_HU and (ring_max - zc) >= 28.0

        wf_budget_cap = int(CANDIDATE_POOL_CAP * 0.12)
        wf_flank_frames: list[tuple[int, int, float, float, float, float, float, float]] = []
        for index in wf_order:
            if len(wf_anchors) >= wf_target or len(placed) + 2 > wf_budget_cap:
                break
            row, col = wf_cells[index]
            ax = -half_w + col * cell_w
            ay = -half_h + row * cell_h
            if any(
                min(math.hypot(ax - ox, ay - oy), math.hypot(-ax - ox, -ay - oy)) < WALL_FOOT_CLUSTER_MIN_GAP_HU
                for ox, oy in wf_anchors
            ):
                continue
            anchor_kind = (
                kinds["cliff_rock"]
                if _wf_ground_ok(ax, ay, "cliff_rock") and _wf_ground_ok(-ax, -ay, "cliff_rock")
                else kinds["rock_large"]
            )
            if anchor_kind.kind_id == "rock_large" and not (_wf_ground_ok(ax, ay, "rock_large") and _wf_ground_ok(-ax, -ay, "rock_large")):
                continue
            anchor_r = 0.50 * anchor_kind.footprint_radius_hu
            if math.hypot(2.0 * ax, 2.0 * ay) < 2.0 * anchor_kind.footprint_radius_hu:
                continue
            if not (
                free(ax, ay, anchor_r, True, anchor_kind.kind_id)
                and free(-ax, -ay, anchor_r, True, anchor_kind.kind_id)
            ):
                continue
            site_rng = spatial_site_rng(base_seed, 102, int(round(ax)), int(round(ay)))
            gx_w = (fast_sample(min(ax + 112.0, half_w), ay) - fast_sample(max(ax - 112.0, -half_w), ay)) / 224.0
            gy_w = (fast_sample(ax, min(ay + 112.0, half_h)) - fast_sample(ax, max(ay - 112.0, -half_h))) / 224.0
            if anchor_kind.kind_id == "cliff_rock" and math.hypot(gx_w, gy_w) > 1e-4:
                yaw = (math.degrees(math.atan2(-gy_w, -gx_w)) + float(site_rng.uniform(-24.0, 24.0))) % 360.0
            else:
                yaw = float(site_rng.random() * 360.0)
            variant = int(site_rng.integers(0, 1 << 16))
            z_off = -4.0 if anchor_kind.kind_id == "cliff_rock" else -8.0
            placed.append(PropPlacement(anchor_kind.kind_id, variant, ax, ay, yaw, "foot", z_offset_hu=z_off))
            placed.append(PropPlacement(anchor_kind.kind_id, variant, -ax, -ay, (yaw + 180.0) % 360.0, "foot", z_offset_hu=z_off))
            claim(ax, ay, anchor_r, anchor_kind.kind_id)
            claim(-ax, -ay, anchor_r, anchor_kind.kind_id)
            wf_anchors.append((ax, ay))
            gx = (fast_sample(min(ax + 112.0, half_w), ay) - fast_sample(max(ax - 112.0, -half_w), ay)) / 224.0
            gy = (fast_sample(ax, min(ay + 112.0, half_h)) - fast_sample(ax, max(ay - 112.0, -half_h))) / 224.0
            g_len = math.hypot(gx, gy) or 1.0
            tx, ty = -gy / g_len, gx / g_len
            nx, ny = -gx / g_len, -gy / g_len
            wf_flank_frames.append((int(round(ax)), int(round(ay)), ax, ay, tx, ty, nx, ny))
            sat_count = int(site_rng.integers(*WALL_FOOT_CLUSTER_SIZE)) - 1
            for s_idx in range(sat_count):
                if len(placed) + 2 > CANDIDATE_POOL_CAP:
                    break
                sat_kind = kinds["rock_large" if s_idx == 0 else "rock_medium"]
                sat_r = 0.45 * sat_kind.footprint_radius_hu
                sign = 1.0 if (s_idx % 2 == 0) else -1.0
                along = sign * (anchor_r + sat_r + 16.0 + float(site_rng.random()) * 90.0)
                out = (float(site_rng.random()) * 2.0 - 0.5) * 90.0
                sx = ax + along * tx + out * nx
                sy = ay + along * ty + out * ny
                if math.hypot(2.0 * sx, 2.0 * sy) < 2.0 * sat_kind.footprint_radius_hu:
                    continue
                if not (_wf_ground_ok(sx, sy, sat_kind.kind_id) and _wf_ground_ok(-sx, -sy, sat_kind.kind_id)):
                    continue
                if not (
                    free(sx, sy, sat_r, True, sat_kind.kind_id)
                    and free(-sx, -sy, sat_r, True, sat_kind.kind_id)
                ):
                    continue
                syaw = float(site_rng.random() * 360.0)
                svariant = int(site_rng.integers(0, 1 << 16))
                sz_off = -8.0 if sat_kind.kind_id == "rock_large" else -4.0
                placed.append(PropPlacement(sat_kind.kind_id, svariant, sx, sy, syaw, "foot", z_offset_hu=sz_off))
                placed.append(PropPlacement(sat_kind.kind_id, svariant, -sx, -sy, (syaw + 180.0) % 360.0, "foot", z_offset_hu=sz_off))
                claim(sx, sy, sat_r, sat_kind.kind_id)
                claim(-sx, -sy, sat_r, sat_kind.kind_id)
        # Flank each wall-foot rock outcrop with 1-2 tall conifers + 1-2 bushes slightly downhill/alongside
        # after all rock anchors are placed, so flanking trees never block adjacent base-wall rock outcrops.
        flank_specs = (
            ("tree", 1.0, 260.0, 520.0),
            ("tree_small", -1.0, 220.0, 440.0),
            ("bush", 0.6, 160.0, 240.0),
            ("bush", -0.6, 180.0, 220.0),
        )
        for f_row, f_col, ax, ay, tx, ty, nx, ny in wf_flank_frames:
            flank_rng = spatial_site_rng(base_seed, 103, f_row, f_col)
            for f_kind_id, f_sign, f_out_base, f_along_base in flank_specs:
                if len(placed) + 2 > CANDIDATE_POOL_CAP:
                    break
                f_kind = kinds[f_kind_id]
                f_along = f_sign * (f_along_base + float(flank_rng.random()) * 160.0)
                f_out = f_out_base + float(flank_rng.random()) * 180.0
                fx = ax + f_along * tx + f_out * nx
                fy = ay + f_along * ty + f_out * ny
                f_edge = _edge_margin_for_kind(f_kind)
                if abs(fx) > half_w - f_edge or abs(fy) > half_h - f_edge:
                    continue
                if math.hypot(2.0 * fx, 2.0 * fy) < 2.0 * f_kind.footprint_radius_hu:
                    continue
                fc = int(round((fx + half_w) / cell_w))
                fr = int(round((fy + half_h) / cell_h))
                if not (0 <= fr < field.grid_height and 0 <= fc < field.grid_width):
                    continue
                if not (wf_pad_ok[fr, fc] and wf_pad_ok[field.grid_height - 1 - fr, field.grid_width - 1 - fc]):
                    continue
                if f_kind.collides and min(
                    route_edge_all[fr, fc],
                    route_edge_all[field.grid_height - 1 - fr, field.grid_width - 1 - fc],
                ) < SOLID_ROUTE_CLEARANCE_HU + 160.0:
                    continue
                if max(
                    slope_grid[fr, fc],
                    slope_grid[field.grid_height - 1 - fr, field.grid_width - 1 - fc],
                ) > f_kind.max_slope_degrees:
                    continue
                f_rad = 0.55 * f_kind.footprint_radius_hu if f_kind.collides else 28.0
                if not (
                    free(fx, fy, f_rad, f_kind.collides, f_kind.kind_id)
                    and free(-fx, -fy, f_rad, f_kind.collides, f_kind.kind_id)
                ):
                    continue
                fyaw = float(flank_rng.random() * 360.0)
                fvar = int(flank_rng.integers(0, 1 << 16))
                placed.append(PropPlacement(f_kind.kind_id, fvar, fx, fy, fyaw, "foot"))
                placed.append(PropPlacement(f_kind.kind_id, fvar, -fx, -fy, (fyaw + 180.0) % 360.0, "foot"))
                claim(fx, fy, f_rad, f_kind.kind_id)
                claim(-fx, -fy, f_rad, f_kind.kind_id)

    # Procedural Cliff & Talus Rock Dressing pass: embed large cliff rocks directly into protruding
    # steep cliff noses/walls and scatter grounded talus boulders strictly along steep cliff feet
    # (never on open green meadows).
    _cliff_and_talus_rock_dressing(
        state,
        field,
        placed,
        free,
        claim,
        rng,
        pad_all=pad_all,
        base_dist_all=base_dist_all,
        route_edge_all=route_edge_all,
        slope_grid=slope_grid,
        near_wall=near_wall,
        sample_z=fast_sample,
        field_low=field_low,
        field_span=field_span,
        density=float(settings.density),
        max_budget=min(CANDIDATE_POOL_CAP, len(placed) + int(round(190 * min(float(settings.density), 1.5)))),
        base_seed=base_seed,
    )
    if state.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS:
        _alpine_steep_cliff_masking(
            state,
            field,
            placed,
            free,
            claim,
            pad_all=pad_all,
            base_dist_all=base_dist_all,
            route_edge_all=route_edge_all,
            slope_grid=slope_grid,
            sample_z=fast_sample,
            density=float(settings.density),
            max_budget=min(CANDIDATE_POOL_CAP, len(placed) + int(round(96 * min(float(settings.density), 1.5)))),
            base_seed=base_seed,
        )

    # Procedural Multi-Tiered Forest Cluster pass: dense layered woodland groves (tall canopy core ->
    # mid-tier trees -> lush shrub/fern understory) in valley alcoves, cliff-foot aprons, benches,
    # non-drivable interior hill plateaus, and upper rim plateaus transitioning into 3D-skybox forests.
    area_scale = large_map_forest_scale(field)
    forest_budget_add = int(round(1350 * min(float(settings.density), 1.5) * area_scale))
    # Always reserve >= 800 candidate slots on large maps for playable roadside valley copses (zone="cover")
    # so outer-rim crest groves never starve combat-valley forests.
    forest_budget_cap = (
        min(CANDIDATE_POOL_CAP - 800, int(round((CANDIDATE_POOL_CAP - 1250) * area_scale)))
        if area_scale > 1.0
        else (CANDIDATE_POOL_CAP - 1250)
    )
    _forest_cluster_props(
        state,
        field,
        placed,
        free,
        claim,
        rng,
        pad_all=pad_all,
        base_dist_all=base_dist_all,
        route_edge_all=route_edge_all,
        slope_grid=slope_grid,
        near_wall=near_wall,
        drivable=drivable,
        tree_ground=tree_ground,
        woods=woods,
        sample_z=fast_sample,
        field_low=field_low,
        field_span=field_span,
        density=float(settings.density),
        max_budget=min(forest_budget_cap, len(placed) + forest_budget_add),
        interlock_canopy=(cover > 0.0),
        base_seed=base_seed,
    )

    for kind_idx, kind in enumerate(PROP_KINDS):  # fixed order: big things first, so small ones fill around them
        for zone_idx, (zone, rate) in enumerate(kind.rates):
            mask = masks[kind.kind_id][zone]
            mask = mask & mask[::-1, ::-1]  # both a point and its reflection must be eligible
            cells = np.argwhere(mask)
            if len(cells) == 0:
                continue
            effective_rate = rate
            if cover > 0.0 and state.routes:
                # When cover clumping is active, suppress evenly scattered single bushes/trees on
                # open floor/verge/rim so vegetation reads as cohesive natural clusters instead of dots.
                if kind.kind_id == "bush" and zone in ("floor", "verge", "rim"):
                    effective_rate *= 0.25
                elif kind.kind_id in ("tree", "tree_small") and zone in ("verge", "plateau", "rim"):
                    effective_rate *= 0.20
            target = int(round(effective_rate * settings.density * float(mask.sum()) * cell_area / 1e8))
            if target < 2:
                continue
            zone_tag = 400 + kind_idx * 16 + zone_idx
            order = spatial_world_order(base_seed, zone_tag, field, cells).tolist()
            jx_arr = spatial_world_hash_u01(base_seed, zone_tag + 1000, field, cells).tolist()
            jy_arr = spatial_world_hash_u01(base_seed, zone_tag + 2000, field, cells).tolist()
            jyaw_arr = spatial_world_hash_u01(base_seed, zone_tag + 3000, field, cells).tolist()
            jvar_arr = spatial_world_hash_u01(base_seed, zone_tag + 4000, field, cells).tolist()
            cells_list = cells.tolist()
            made = 0
            half_w_p, half_h_p = field.world_width_hu / 2.0, field.world_height_hu / 2.0
            edge_margin = _edge_margin_for_kind(kind)
            lim_w_p, lim_h_p = half_w_p - edge_margin, half_h_p - edge_margin
            for index in order:
                if made >= target or len(placed) + 2 > CANDIDATE_POOL_CAP:
                    break
                row, col = cells_list[index]
                x = -half_w_p + (col + jx_arr[index] - 0.5) * cell_w
                y = -half_h_p + (row + jy_arr[index] - 0.5) * cell_h
                if abs(x) > lim_w_p or abs(y) > lim_h_p:
                    continue
                if not (
                    free(x, y, kind.footprint_radius_hu, kind.collides, kind.kind_id)
                    and free(-x, -y, kind.footprint_radius_hu, kind.collides, kind.kind_id)
                ):
                    continue
                if math.hypot(2.0 * x, 2.0 * y) < 2.0 * kind.footprint_radius_hu:
                    continue  # the pair would overlap at the centre
                if zone == "cliff":
                    if not (
                        _cliff_rock_has_ground_contact(field, x, y, field_low, field_span, _sample=fast_sample)
                        and _cliff_rock_has_ground_contact(field, -x, -y, field_low, field_span, _sample=fast_sample)
                    ):
                        continue
                    s_step = 112.0
                    gx_cl = (fast_sample(min(x + s_step, half_w_p), y) - fast_sample(max(x - s_step, -half_w_p), y)) / (2.0 * s_step)
                    gy_cl = (fast_sample(x, min(y + s_step, half_h_p)) - fast_sample(x, max(y - s_step, -half_h_p))) / (2.0 * s_step)
                    if math.degrees(math.atan(math.hypot(gx_cl, gy_cl))) < 24.0:
                        continue
                    yaw = (math.degrees(math.atan2(-gy_cl, -gx_cl)) + (jyaw_arr[index] * 48.0 - 24.0)) % 360.0
                else:
                    # Prevent sub-cell jitter from nudging a tree/rock onto an adjacent steep cliff drop.
                    half_w, half_h = field.world_width_hu / 2.0, field.world_height_hu / 2.0
                    s_step = 112.0
                    local_ok = True
                    for px, py in ((x, y), (-x, -y)):
                        gx = (fast_sample(min(px + s_step, half_w), py) - fast_sample(max(px - s_step, -half_w), py)) / (2.0 * s_step)
                        gy = (fast_sample(px, min(py + s_step, half_h)) - fast_sample(px, max(py - s_step, -half_h))) / (2.0 * s_step)
                        if math.degrees(math.atan(math.hypot(gx, gy))) > kind.max_slope_degrees + 6.0:
                            local_ok = False
                            break
                    if not local_ok:
                        continue
                    yaw = float(jyaw_arr[index] * 360.0)
                variant = int(jvar_arr[index] * 65536.0) % 65536
                px_out, py_out = np.float64(x), np.float64(y)
                placed.append(PropPlacement(kind.kind_id, variant, px_out, py_out, yaw, zone))
                placed.append(PropPlacement(kind.kind_id, variant, -px_out, -py_out, (yaw + 180.0) % 360.0, zone))
                claim(x, y, kind.footprint_radius_hu, kind.kind_id)
                claim(-x, -y, kind.footprint_radius_hu, kind.kind_id)
                made += 2
    cover = PROPOSAL_COVER if state.terrain_settings.cover_density > 0.0 else 0.0
    if cover > 0.0 and state.routes:
        assert centre_distance is not None and near_wall is not None
        pad = pad_all
        ground = (slope_grid <= COVER_MAX_SLOPE_DEGREES) & (pad >= PAD_CLEARANCE_HU)
        ground &= centre_distance <= COVER_MAX_ROUTE_DISTANCE_HU
        ground &= ground[::-1, ::-1]
        grid_h_m1 = field.grid_height - 1
        grid_w_m1 = field.grid_width - 1
        half_w_el = field.world_width_hu / 2.0
        half_h_el = field.world_height_hu / 2.0
        lim_w_el = half_w_el - 256.0
        lim_h_el = half_h_el - 256.0

        track_half_clear = max(float(state.terrain_settings.route_track_width_hu), 384.0) * 0.5

        def eligible(x: float, y: float, kind: PropKind) -> bool:
            edge_m = _edge_margin_for_kind(kind)
            if abs(x) > half_w_el - edge_m or abs(y) > half_h_el - edge_m:
                return False
            col = int(round((x + half_w_el) / cell_w))
            row = int(round((y + half_h_el) / cell_h))
            if not (0 <= row <= grid_h_m1 and 0 <= col <= grid_w_m1):
                return False
            if not ground[row, col]:
                return False
            margin = (
                COVER_LANE_HALF_HU + 0.5 * kind.footprint_radius_hu
                if kind.collides
                else max(COVER_LANE_HALF_HU, track_half_clear + 144.0)
            )
            if min(centre_distance[row, col], centre_distance[grid_h_m1 - row, grid_w_m1 - col]) < margin:
                return False
            if kind.collides:
                s_step = 112.0
                gx_s = (
                    fast_sample(min(x + s_step, half_w_el), y)
                    - fast_sample(max(x - s_step, -half_w_el), y)
                ) / (2.0 * s_step)
                gy_s = (
                    fast_sample(x, min(y + s_step, half_h_el))
                    - fast_sample(x, max(y - s_step, -half_h_el))
                ) / (2.0 * s_step)
                if math.degrees(math.atan(math.hypot(gx_s, gy_s))) > kind.max_slope_degrees:
                    return False
            return True

        foot = np.argwhere(ground & near_wall & (slope_grid >= 10.0) & (centre_distance >= COVER_LANE_HALF_HU + 300.0))
        wanted = int(round(FOOT_ROCKS_PER_1E8 * cover * len(foot) * cell_area / 1e8 / 2.0))
        made = 0
        for index in spatial_world_order(base_seed, 501, field, foot):
            if made >= wanted or len(placed) + 2 > CANDIDATE_POOL_CAP:
                break
            row, col = foot[index]
            x = -field.world_width_hu / 2.0 + col * cell_w
            y = -field.world_height_hu / 2.0 + row * cell_h
            site_rng = spatial_site_rng(base_seed, 502, int(round(x)), int(round(y)))
            kind = kinds[FOOT_KINDS[int(site_rng.integers(0, len(FOOT_KINDS)))]]
            yaw = float(site_rng.random() * 360.0)
            variant = int(site_rng.integers(0, 1 << 16))
            radius = 0.5 * kind.footprint_radius_hu
            if math.hypot(2.0 * x, 2.0 * y) < 2.0 * kind.footprint_radius_hu:
                continue
            if not (eligible(x, y, kind) and eligible(-x, -y, kind)):
                continue
            if not (free(x, y, radius, kind.collides, kind.kind_id) and free(-x, -y, radius, kind.collides, kind.kind_id)):
                continue
            placed.append(PropPlacement(kind.kind_id, variant, x, y, yaw, "foot"))
            placed.append(PropPlacement(kind.kind_id, variant, -x, -y, (yaw + 180.0) % 360.0, "foot"))
            claim(x, y, radius, kind.kind_id)
            claim(-x, -y, radius, kind.kind_id)
            made += 1
        low, high = float(field.values.min()), float(field.values.max())
        high = min(high, low + float(state.terrain_settings.terrain_height_hu) or high)
        meadow = (slope_grid <= MEADOW_MAX_SLOPE_DEGREES) & (field.values <= low + 0.4 * (high - low))
        meadow &= (other_pad_all >= PAD_CLEARANCE_HU) & (base_dist_all >= BASE_RIM_INNER_HU)
        meadow &= centre_distance >= COVER_LANE_HALF_HU
        meadow &= meadow[::-1, ::-1]
        spots = np.argwhere(meadow)
        bush = kinds["bush"]
        groups = int(round(MEADOW_GROUPS_PER_1E8 * cover * len(spots) * cell_area / 1e8 / 2.0))
        meadow_cap = min(CANDIDATE_POOL_CAP - 650, len(placed) + 180) if area_scale > 1.0 else CANDIDATE_POOL_CAP
        for index in spatial_world_order(base_seed, 503, field, spots)[:groups]:
            if len(placed) + 2 > meadow_cap:
                break
            row, col = spots[index]
            sx_m = -field.world_width_hu / 2.0 + col * cell_w
            sy_m = -field.world_height_hu / 2.0 + row * cell_h
            site_rng = spatial_site_rng(base_seed, 504, int(round(sx_m)), int(round(sy_m)))
            for _ in range(int(site_rng.integers(*MEADOW_GROUP_SIZE))):
                x = -field.world_width_hu / 2.0 + col * cell_w + (site_rng.random() * 2.0 - 1.0) * MEADOW_GROUP_RADIUS_HU
                y = -field.world_height_hu / 2.0 + row * cell_h + (site_rng.random() * 2.0 - 1.0) * MEADOW_GROUP_RADIUS_HU
                yaw = float(site_rng.random() * 360.0)
                variant = int(site_rng.integers(0, 1 << 16))
                if len(placed) + 2 > meadow_cap or abs(x) > field.world_width_hu / 2.0 - 256.0 or abs(y) > field.world_height_hu / 2.0 - 256.0:
                    continue
                cell = (int(round((y + field.world_height_hu / 2.0) / cell_h)), int(round((x + field.world_width_hu / 2.0) / cell_w)))
                if not meadow[cell] or math.hypot(2.0 * x, 2.0 * y) < 2.0 * bush.footprint_radius_hu:
                    continue
                if not (free(x, y, 30.0, False, "bush") and free(-x, -y, 30.0, False, "bush")):
                    continue
                placed.append(PropPlacement("bush", variant, x, y, yaw, "meadow"))
                placed.append(PropPlacement("bush", variant, -x, -y, (yaw + 180.0) % 360.0, "meadow"))
                claim(x, y, 30.0, "bush")
                claim(-x, -y, 30.0, "bush")
        # Structured natural vegetation clusters (large tree + small tree + rocks + bushes tightly grouped),
        # prioritizing wall feet/ledges and route curves instead of uniform scattered points.
        bend_points: list[tuple[float, float]] = []
        for route in sorted(state.routes, key=lambda item: item.route_id):
            pts = route.points
            for prev_p, cur_p, next_p in zip(pts, pts[1:], pts[2:]):
                v1x, v1y = cur_p.x - prev_p.x, cur_p.y - prev_p.y
                v2x, v2y = next_p.x - cur_p.x, next_p.y - cur_p.y
                l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
                if l1 > 1.0 and l2 > 1.0:
                    cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
                    if math.degrees(math.acos(cos_a)) >= 14.0:
                        bend_points.append((float(cur_p.x), float(cur_p.y)))

        centres = np.argwhere(ground & tree_ground & (centre_distance >= COVER_LANE_HALF_HU + 120.0) & drivable)
        centre_keys = spatial_world_hash_u01(base_seed, 505, field, centres) if len(centres) else np.empty(0)
        near_bend_or_wall_idx: list[int] = []
        other_centre_idx: list[int] = []
        for idx_c, (r_c, c_c) in enumerate(centres):
            if near_wall[r_c, c_c]:
                near_bend_or_wall_idx.append(idx_c)
                continue
            cx_c = -half_w_el + c_c * cell_w
            cy_c = -half_h_el + r_c * cell_h
            near_bend = any(
                abs(cx_c - bx) <= 1100.0 and abs(cy_c - by) <= 1100.0 and hypot(cx_c - bx, cy_c - by) <= 1100.0
                for bx, by in bend_points
            )
            if near_bend:
                near_bend_or_wall_idx.append(idx_c)
            else:
                other_centre_idx.append(idx_c)
        near_bend_or_wall_idx.sort(key=lambda i: (float(centre_keys[i]), int(centres[i, 0]), int(centres[i, 1])))
        other_centre_idx.sort(key=lambda i: (float(centre_keys[i]), int(centres[i, 0]), int(centres[i, 1])))
        centre_order = near_bend_or_wall_idx + other_centre_idx
        target = int(round(COVER_GROUPS_PER_1E8 * cover * len(centres) * cell_area / 1e8 / 2.0))
        cluster_anchors: list[tuple[float, float]] = []
        anchor_buckets: dict[tuple[int, int], list[tuple[float, float]]] = {}
        anchor_cell = 720.0
        for index in centre_order:
            if len(cluster_anchors) >= target or len(placed) + 2 > CANDIDATE_POOL_CAP:
                break
            row, col = centres[index]
            cx = -field.world_width_hu / 2.0 + col * cell_w
            cy = -field.world_height_hu / 2.0 + row * cell_h
            too_close = False
            for qx, qy in ((cx, cy), (-cx, -cy)):
                bx = int(math.floor(qx / anchor_cell))
                by = int(math.floor(qy / anchor_cell))
                for dx_b in (-1, 0, 1):
                    for dy_b in (-1, 0, 1):
                        anchor_list = anchor_buckets.get((bx + dx_b, by + dy_b))
                        if not anchor_list:
                            continue
                        for ox, oy in anchor_list:
                            if hypot(qx - ox, qy - oy) < 720.0:
                                too_close = True
                                break
                        if too_close:
                            break
                    if too_close:
                        break
                if too_close:
                    break
            if too_close:
                continue
            copse_rng = spatial_site_rng(base_seed, 506, int(round(cx)), int(round(cy)))
            # Cohesive roadside woodland copse recipe: 3 tall trees + 3-4 mid trees + 3-4 bushes (zero rocks on open meadow).
            recipe: list[tuple[str, float, float]] = [
                ("tree", 0.0, 110.0),
                ("tree", 140.0, 260.0),
                ("tree", 190.0, 340.0),
                ("tree_small", 120.0, 260.0),
                ("tree_small", 170.0, 320.0),
                ("tree_small", 210.0, 370.0),
                ("bush", 60.0, 170.0),
                ("bush", 100.0, 240.0),
                ("bush", 140.0, 300.0),
            ]
            if float(copse_rng.random()) < 0.70:
                recipe.append(("tree_small", 220.0, 380.0))
            if float(copse_rng.random()) < 0.65:
                recipe.append(("bush", 160.0, 320.0))
            added_any = False
            for kind_id, r_min, r_max in recipe:
                if len(placed) + 2 > CANDIDATE_POOL_CAP:
                    break
                kind = kinds[kind_id]
                ang = float(copse_rng.random() * 2.0 * math.pi)
                dist_m = r_min + float(copse_rng.random()) * max(0.0, r_max - r_min)
                x = cx + dist_m * math.cos(ang)
                y = cy + dist_m * math.sin(ang)
                yaw = float(copse_rng.random() * 360.0)
                variant = int(copse_rng.integers(0, 1 << 16))
                # Members of one natural cluster stand close (bushes hug trunks/rocks), while ``free``
                # still enforces full tree<->rock separation so trunks never clip boulders.
                radius = 0.5 * kind.footprint_radius_hu if kind.collides else 26.0
                if math.hypot(2.0 * x, 2.0 * y) < 2.0 * kind.footprint_radius_hu:
                    continue
                if not (eligible(x, y, kind) and eligible(-x, -y, kind)):
                    continue
                if not (free(x, y, radius, kind.collides, kind.kind_id) and free(-x, -y, radius, kind.collides, kind.kind_id)):
                    continue
                placed.append(PropPlacement(kind.kind_id, variant, x, y, yaw, "cover"))
                placed.append(PropPlacement(kind.kind_id, variant, -x, -y, (yaw + 180.0) % 360.0, "cover"))
                claim(x, y, radius, kind.kind_id)
                claim(-x, -y, radius, kind.kind_id)
                added_any = True
            if added_any:
                cluster_anchors.append((cx, cy))
                anchor_buckets.setdefault(
                    (int(math.floor(cx / anchor_cell)), int(math.floor(cy / anchor_cell))),
                    [],
                ).append((cx, cy))

        # Punctual roadside woodland + bush guide clumps along route curves (strictly inside woodland zones).
        guide_anchors: list[tuple[float, float]] = []
        track_half = max(float(state.terrain_settings.route_track_width_hu), 384.0) / 2.0
        for bx, by in bend_points:
            if len(placed) + 2 > CANDIDATE_POOL_CAP:
                break
            if any(
                min(math.hypot(bx - ox, by - oy), math.hypot(-bx - ox, -by - oy)) < ROADSIDE_GUIDE_MIN_GAP_HU
                for ox, oy in guide_anchors
            ):
                continue
            guide_rng = spatial_site_rng(base_seed, 507, int(round(bx)), int(round(by)))
            for side_ang in guide_rng.permutation(8):
                ang = float(side_ang) * (math.pi / 4.0) + float(guide_rng.random()) * 0.4
                offset_d = track_half + SOLID_ROUTE_CLEARANCE_HU + 160.0
                gx, gy = bx + offset_d * math.cos(ang), by + offset_d * math.sin(ang)
                g_col = int(round((gx + half_w_el) / cell_w))
                g_row = int(round((gy + half_h_el) / cell_h))
                if not (0 <= g_row <= grid_h_m1 and 0 <= g_col <= grid_w_m1):
                    continue
                if not (tree_ground[g_row, g_col] and tree_ground[grid_h_m1 - g_row, grid_w_m1 - g_col]):
                    continue
                guide_k = kinds["tree"]
                if math.hypot(2.0 * gx, 2.0 * gy) < 2.0 * guide_k.footprint_radius_hu:
                    continue
                if not (eligible(gx, gy, guide_k) and eligible(-gx, -gy, guide_k)):
                    continue
                g_rad = 0.56 * guide_k.footprint_radius_hu
                if not (free(gx, gy, g_rad, True, "tree") and free(-gx, -gy, g_rad, True, "tree")):
                    continue
                ryaw = float(guide_rng.random() * 360.0)
                rvar = int(guide_rng.integers(0, 1 << 16))
                placed.append(PropPlacement("tree", rvar, gx, gy, ryaw, "cover"))
                placed.append(PropPlacement("tree", rvar, -gx, -gy, (ryaw + 180.0) % 360.0, "cover"))
                claim(gx, gy, g_rad, "tree")
                claim(-gx, -gy, g_rad, "tree")
                sub_k = kinds["tree_small"]
                sub_rad = 0.56 * sub_k.footprint_radius_hu
                for s_i in range(2):
                    if len(placed) + 2 > CANDIDATE_POOL_CAP:
                        break
                    sang = ang + (0.65 if s_i == 0 else -0.65) + float(guide_rng.random() - 0.5) * 0.3
                    sdist = 185.0 + float(guide_rng.random()) * 90.0
                    sx_g, sy_g = gx + sdist * math.cos(sang), gy + sdist * math.sin(sang)
                    if not (eligible(sx_g, sy_g, sub_k) and eligible(-sx_g, -sy_g, sub_k)):
                        continue
                    if not (free(sx_g, sy_g, sub_rad, True, "tree_small") and free(-sx_g, -sy_g, sub_rad, True, "tree_small")):
                        continue
                    syaw = float(guide_rng.random() * 360.0)
                    svar = int(guide_rng.integers(0, 1 << 16))
                    placed.append(PropPlacement("tree_small", svar, sx_g, sy_g, syaw, "cover"))
                    placed.append(PropPlacement("tree_small", svar, -sx_g, -sy_g, (syaw + 180.0) % 360.0, "cover"))
                    claim(sx_g, sy_g, sub_rad, "tree_small")
                    claim(-sx_g, -sy_g, sub_rad, "tree_small")
                for b_i in range(3):
                    if len(placed) + 2 > CANDIDATE_POOL_CAP:
                        break
                    bang = ang + (b_i - 1) * 0.75
                    bdist = 100.0 + float(guide_rng.random()) * 85.0
                    px, py = gx + bdist * math.cos(bang), gy + bdist * math.sin(bang)
                    if not (eligible(px, py, bush) and eligible(-px, -py, bush)):
                        continue
                    if not (free(px, py, 24.0, False, "bush") and free(-px, -py, 24.0, False, "bush")):
                        continue
                    byaw = float(guide_rng.random() * 360.0)
                    bvar = int(guide_rng.integers(0, 1 << 16))
                    placed.append(PropPlacement("bush", bvar, px, py, byaw, "cover"))
                    placed.append(PropPlacement("bush", bvar, -px, -py, (byaw + 180.0) % 360.0, "cover"))
                    claim(px, py, 24.0, "bush")
                    claim(-px, -py, 24.0, "bush")
                guide_anchors.append((bx, by))
                break
    if float(settings.density) > 0.0:
        _coastal_fringe_props(
            state, field, placed, free, claim, rng,
            pad_all=pad_all, route_edge_all=route_edge_all,
            slope_grid=slope_grid, sample_z=fast_sample, density=float(settings.density),
            base_seed=base_seed,
        )
    amounts = prop_amounts(state)
    # On large maps (> 600M HU²), gently boost retained tree/bush share so 26k–32k valleys get
    # rich cohesive forests rather than thinning 57% away into bare expanses.
    if area_scale > 1.0:
        veg_boost = min(1.55, 1.0 + 0.65 * (area_scale - 1.0))
        amounts = {
            k: (v * veg_boost if k in ("tree", "tree_small", "bush") else v)
            for k, v in amounts.items()
        }
    local_tuning = has_local_prop_multipliers(state)
    mult_field = LocalPropMultiplierField(state) if local_tuning else None
    pre_thin_occupied = occupied if float(amounts["rock_large"]) > 1.0 else None
    if mult_field is not None:
        placed = thin_placements_with_local_multipliers(field, woods, placed, amounts, mult_field)
    else:
        placed = thin_placements(field, woods, placed, amounts)
    if landscape_profile(state.terrain_settings.style).ecology != "arid_mesa":  # lone dead trees belong to a desert
        placed = drop_scattered_trees(placed, TREE_KINDS)
    if state.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS and float(settings.density) > 0.0:
        # Rebuild occupied grid with rocks first so alpine grove boulders NEVER depend on tree_amount!
        occupied.clear()
        for existing_p in placed:
            if existing_p.kind_id in ROCK_KINDS:
                claim(existing_p.x, existing_p.y, kinds[existing_p.kind_id].footprint_radius_hu, existing_p.kind_id)
        _alpine_conifer_grove_props(
            state,
            field,
            placed,
            unoccupied,
            claim,
            pad_all=pad_all,
            base_dist_all=base_dist_all,
            route_edge_all=route_edge_all,
            slope_grid=slope_grid,
            sample_z=fast_sample,
            density=float(settings.density),
            tree_amount=float(amounts["tree"]),
            rock_amount=float(amounts["rock_large"]),
            bush_amount=float(amounts["bush"]),
            max_budget=MAX_PROPS,
            base_seed=base_seed,
        )
    if pre_thin_occupied is not None and len(placed) + 2 <= MAX_PROPS:
        extra_rocks = extra_rock_dressing(
            state,
            field,
            effective_rock_amount=float(amounts["rock_large"]),
            seed_offset=int(settings.seed_offset),
            occupied_snapshot=pre_thin_occupied,
            bucket=bucket,
            tree_rock_gap=_TREE_ROCK_GAP,
            kinds=kinds,
            pad_all=pad_all,
            base_dist_all=base_dist_all,
            route_edge_all=route_edge_all,
            slope_grid=slope_grid,
            near_wall=near_wall,
            woods=woods,
            sample_z=fast_sample,
            cliff_contact_fn=lambda fld, px, py, lo, sp: _cliff_rock_has_ground_contact(
                fld, px, py, lo, sp, _sample=fast_sample
            ),
            edge_margin_fn=_edge_margin_for_kind,
            placement_cls=PropPlacement,
            field_low=field_low,
            field_span=field_span,
            max_add=MAX_PROPS - len(placed),
            mult_field=mult_field,
            water_level_hu=_water_level_hu(state),
        )
        if extra_rocks:
            placed.extend(extra_rocks)
    # Loose field trees only keep clear of rocks and each other, so the amounts of other kinds never move them.
    occupied.clear()
    for prop in placed:
        if prop.kind_id in ROCK_KINDS:
            claim(prop.x, prop.y, kinds[prop.kind_id].footprint_radius_hu, prop.kind_id)
    mirror_y = 1.0 if is_coast else -1.0
    spots = field_tree_spots(
        int(state.seed), field, drivable, slope_grid, pad_all,
        np.full(slope_grid.shape, np.inf) if centre_distance is None else centre_distance,
        amounts["tree"] * float(state.terrain_settings.field_tree_amount),
        mirror_y=mirror_y, water_level_hu=_water_level_hu(state),
    )
    before_field_count = len(placed)
    _field_trees(state, spots, placed, unoccupied, claim, mirror_y=mirror_y, undergrowth=amounts["bush"] > 0.0)
    if mult_field is not None and len(placed) > before_field_count:
        head = placed[:before_field_count]
        tail = [
            p for p in placed[before_field_count:]
            if mult_field.multiplier_at(float(p.x), float(p.y), p.kind_id) > 1e-6
        ]
        placed = head + tail
    for prop in placed:
        if prop.kind_id not in ROCK_KINDS and prop.zone != "field":
            claim(prop.x, prop.y, kinds[prop.kind_id].footprint_radius_hu, prop.kind_id)
    if mult_field is not None and len(placed) < MAX_PROPS:
        boost_local_route_props(
            state,
            field,
            placed,
            mult_field,
            amounts=amounts,
            seed_offset=int(settings.seed_offset),
            free=free,
            unoccupied=unoccupied,
            claim=claim,
            kinds=kinds,
            pad_all=pad_all,
            other_pad_all=other_pad_all,
            base_dist_all=base_dist_all,
            route_edge_all=route_edge_all,
            centre_distance=centre_distance,
            slope_grid=slope_grid,
            tree_ground=tree_ground,
            woods=woods,
            sample_z=fast_sample,
            edge_margin_fn=_edge_margin_for_kind,
            placement_cls=PropPlacement,
            field_low=field_low,
            field_span=field_span,
            max_props=MAX_PROPS,
            water_level_hu=_water_level_hu(state),
        )
    if state.be_base is not None and state.nf_base is not None and state.routes:
        from .analysis.footprints import FootprintContext

        fp_ctx = FootprintContext(state, field)
        placed = _clear_footprints(state, field, placed, fp_ctx=fp_ctx, preserve_unpaired=local_tuning)
        if cover > 0.0 and amounts["bush"] > 0.0:
            before_bowl_count = len(placed)
            _bowl_cover(state, field, placed, free, claim, rng, fp_ctx=fp_ctx, slope=slope_grid, base_seed=base_seed)
            if mult_field is not None and len(placed) > before_bowl_count:
                placed = placed[:before_bowl_count] + [
                    p for p in placed[before_bowl_count:]
                    if mult_field.multiplier_at(float(p.x), float(p.y), p.kind_id) > 1e-6
                ]
    placed = _apply_ecology_filters(state, field, placed, sample_z=fast_sample)
    return tuple(
        replace(p, placement_id=_placement_id(p.kind_id, p.variant, p.x, p.y, p.yaw_degrees, p.zone))
        for p in placed
    )


def _cliff_and_talus_rock_dressing(
    state: ProjectState,
    field: HeightField,
    placed: list[PropPlacement],
    free,
    claim,
    rng: np.random.Generator,
    *,
    pad_all: np.ndarray,
    base_dist_all: np.ndarray,
    route_edge_all: np.ndarray,
    slope_grid: np.ndarray,
    near_wall: np.ndarray | None,
    sample_z,
    field_low: float,
    field_span: float,
    density: float,
    max_budget: int,
    interlock_canopy: bool = False,
    base_seed: int | None = None,
) -> None:
    """Embed 3D cliff rocks into protruding cliff noses/walls & dress talus feet and central ridges.

    Strictly respects route clearance, pad/plot clearance, full solid footprint separation,
    ground contact (zero floating downhill edges), and exact point symmetry.
    """

    if density <= 0.0 or field_span <= 1.0 or len(placed) + 2 > max_budget:
        return
    eff_seed = int(state.seed) if base_seed is None else int(base_seed)

    rows, cols = field.grid_height, field.grid_width
    cell_w = field.world_width_hu / max(cols - 1, 1)
    cell_h = field.world_height_hu / max(rows - 1, 1)
    cell_area = cell_w * cell_h
    half_w = field.world_width_hu / 2.0
    half_h = field.world_height_hu / 2.0
    kinds = _KIND_BY_ID
    vals = np.asarray(field.values, dtype=np.float64)
    is_coast = state.terrain_settings.style is TerrainStyle.COAST
    mirror_y = 1.0 if is_coast else -1.0
    water_level_hu = _water_level_hu(state)
    dry_low = max(field_low, float(water_level_hu)) if water_level_hu is not None else field_low
    dry_span = max(1.0, (field_low + field_span) - dry_low) if water_level_hu is not None else field_span
    dry_mask = (vals >= float(water_level_hu) + 24.0) if water_level_hu is not None else None

    xs = np.linspace(-half_w, half_w, cols)
    ys = np.linspace(-half_h, half_h, rows)
    grid_x, grid_y = np.meshgrid(xs, ys)
    to_edge = np.minimum(half_w - np.abs(grid_x), half_h - np.abs(grid_y))

    # Convexity detector: positive where a rocky nose/promontory or narrow central ridge protrudes.
    padded_z = np.pad(vals, 1, mode="edge")
    nbr_avg = 0.25 * (padded_z[:-2, 1:-1] + padded_z[2:, 1:-1] + padded_z[1:-1, :-2] + padded_z[1:-1, 2:])
    convexity = vals - nbr_avg

    pad_ok = (pad_all >= PAD_CLEARANCE_HU) & (base_dist_all >= BASE_RIM_INNER_HU)
    route_ok_cliff = route_edge_all >= SOLID_ROUTE_CLEARANCE_HU + CLIFF_ROCK_WALL_DEPTH_HU
    route_ok_rock = route_edge_all >= SOLID_ROUTE_CLEARANCE_HU + 64.0

    def _local_slope(px: float, py: float) -> float:
        s_step = 112.0
        gx = (sample_z(min(px + s_step, half_w), py) - sample_z(max(px - s_step, -half_w), py)) / (2.0 * s_step)
        gy = (sample_z(px, min(py + s_step, half_h)) - sample_z(px, max(py - s_step, -half_h))) / (2.0 * s_step)
        return math.degrees(math.atan(math.hypot(gx, gy)))

    # 1. Steep cliff noses & backed rock benches dressed with large embedded cliff_rock props.
    cliff_nose_mask = (
        (slope_grid >= max(CLIFF_MIN_SLOPE_DEGREES + 2.0, 26.0))
        & (slope_grid <= CLIFF_MAX_SLOPE_DEGREES)
        & (vals >= dry_low + 0.03 * dry_span)
        & (vals <= dry_low + CLIFF_BENCH_MAX_HEIGHT_FRACTION * dry_span)
        & (pad_all >= PAD_CLEARANCE_HU + CLIFF_ROCK_WALL_DEPTH_HU)
        & (base_dist_all >= BASE_RIM_INNER_HU)
        & route_ok_cliff
    )
    if dry_mask is not None:
        cliff_nose_mask &= dry_mask
    cliff_nose_mask &= cliff_nose_mask[:, ::-1] if is_coast else cliff_nose_mask[::-1, ::-1]
    nose_cells = np.argwhere(cliff_nose_mask)
    if len(nose_cells) > 0:
        # Prioritize outward-protruding cliff noses (higher convexity + rocky mid-flank slope).
        nr, nc = nose_cells[:, 0], nose_cells[:, 1]
        nose_scores = (
            convexity[nr, nc] * 1.4
            + slope_grid[nr, nc] * 0.4
            + spatial_world_hash_u01(eff_seed, 201, field, nose_cells) * 6.0
        )
        nose_order = np.argsort(-nose_scores, kind="mergesort")
        cliff_kind = kinds["cliff_rock"]
        cliff_edge_m = _edge_margin_for_kind(cliff_kind)
        nose_target = min(30, max(4, int(round(26.0 * density * len(nose_cells) * cell_area / 1e8 / 2.0))))
        nose_anchors: list[tuple[float, float]] = []
        cliff_cap = min(max_budget, len(placed) + nose_target * 2)
        for idx in nose_order:
            if len(nose_anchors) >= nose_target or len(placed) + 2 > cliff_cap:
                break
            r, c = nose_cells[int(idx)]
            px = -half_w + c * cell_w
            py = -half_h + r * cell_h
            mx, my = -px, mirror_y * py
            if abs(px) > half_w - cliff_edge_m or abs(py) > half_h - cliff_edge_m:
                continue
            if math.hypot(px - mx, py - my) < 2.0 * cliff_kind.footprint_radius_hu:
                continue
            if water_level_hu is not None and min(sample_z(px, py), sample_z(mx, my)) < float(water_level_hu) + 24.0:
                continue
            if any(
                min(math.hypot(px - ox, py - oy), math.hypot(mx - ox, my - oy)) < CLIFF_NOSE_MIN_GAP_HU
                for ox, oy in nose_anchors
            ):
                continue
            if not (
                _cliff_rock_has_ground_contact(field, px, py, dry_low, dry_span, _sample=sample_z)
                and _cliff_rock_has_ground_contact(field, mx, my, dry_low, dry_span, _sample=sample_z)
            ):
                continue
            if not (
                free(px, py, cliff_kind.footprint_radius_hu, True, "cliff_rock")
                and free(mx, my, cliff_kind.footprint_radius_hu, True, "cliff_rock")
            ):
                continue
            site_rng = spatial_site_rng(eff_seed, 202, int(round(px)), int(round(py)))
            gx_n = (sample_z(min(px + 112.0, half_w), py) - sample_z(max(px - 112.0, -half_w), py)) / 224.0
            gy_n = (sample_z(px, min(py + 112.0, half_h)) - sample_z(px, max(py - 112.0, -half_h))) / 224.0
            if math.hypot(gx_n, gy_n) > 1e-4:
                yaw = (math.degrees(math.atan2(-gy_n, -gx_n)) + float(site_rng.uniform(-24.0, 24.0))) % 360.0
            else:
                yaw = float(site_rng.random() * 360.0)
            myaw = (180.0 - yaw) % 360.0 if is_coast else (yaw + 180.0) % 360.0
            variant = int(site_rng.integers(0, 1 << 16))
            z_sink = -float(site_rng.uniform(8.0, 20.0))
            placed.append(PropPlacement("cliff_rock", variant, px, py, yaw, "cliff", z_offset_hu=z_sink))
            placed.append(PropPlacement("cliff_rock", variant, mx, my, myaw, "cliff", z_offset_hu=z_sink))
            claim(px, py, cliff_kind.footprint_radius_hu, "cliff_rock")
            claim(mx, my, cliff_kind.footprint_radius_hu, "cliff_rock")
            nose_anchors.append((px, py))

    # 2. Grounded talus & scree boulder clusters STRICTLY along immediate steep cliff wall feet
    # (never scattered across flat green valley meadows or gentle interior mounds).
    if near_wall is None:
        steep_wf = slope_grid >= FOOT_STEEP_DEGREES
        wall_proximity = np.zeros(steep_wf.shape, dtype=bool)
        rx_wf, ry_wf = max(1, int(FOOT_REACH_HU / max(cell_w, 1.0))), max(1, int(FOOT_REACH_HU / max(cell_h, 1.0)))
        for dy in range(-ry_wf, ry_wf + 1):
            for dx in range(-rx_wf, rx_wf + 1):
                wall_proximity |= np.roll(steep_wf, (dy, dx), axis=(0, 1))
    else:
        wall_proximity = near_wall

    talus_foot = (
        wall_proximity
        & (vals >= dry_low + 0.015 * dry_span)
        & (vals <= dry_low + 0.28 * dry_span)
        & (slope_grid >= 10.0)
        & (slope_grid <= 30.0)
    )
    if dry_mask is not None:
        talus_foot &= dry_mask
    talus_mask = talus_foot & pad_ok & route_ok_rock
    talus_mask &= talus_mask[:, ::-1] if is_coast else talus_mask[::-1, ::-1]
    talus_cells = np.argwhere(talus_mask)
    if len(talus_cells) == 0 or len(placed) + 2 > max_budget:
        return

    # Prioritize protruding cliff-foot noses and steep wall-foot aprons.
    tr, tc = talus_cells[:, 0], talus_cells[:, 1]
    talus_scores = (
        np.maximum(0.0, convexity[tr, tc]) * 0.9
        + slope_grid[tr, tc] * 0.55
        + spatial_world_hash_u01(eff_seed, 203, field, talus_cells) * 10.0
    )
    talus_order = np.argsort(-talus_scores, kind="mergesort")
    talus_target = min(18, max(4, int(round(20.0 * density * len(talus_cells) * cell_area / 1e8 / 2.0))))
    talus_anchors: list[tuple[float, float]] = []

    def _talus_site_ok(px: float, py: float, kind: PropKind) -> bool:
        edge_m = _edge_margin_for_kind(kind)
        if abs(px) > half_w - edge_m or abs(py) > half_h - edge_m:
            return False
        cc = int(round((px + half_w) / cell_w))
        rr = int(round((py + half_h) / cell_h))
        if not (0 <= rr < rows and 0 <= cc < cols):
            return False
        sym_r = rr if is_coast else rows - 1 - rr
        sym_c = cols - 1 - cc
        mx, my = -px, mirror_y * py
        if water_level_hu is not None and min(sample_z(px, py), sample_z(mx, my)) < float(water_level_hu) + 24.0:
            return False
        if not (pad_ok[rr, cc] and pad_ok[sym_r, sym_c]):
            return False
        if kind.kind_id in ROCK_KINDS:
            if not (wall_proximity[rr, cc] and wall_proximity[sym_r, sym_c]):
                return False
            if min(_local_slope(px, py), _local_slope(mx, my)) < 8.5:
                return False
        if kind.collides and min(route_edge_all[rr, cc], route_edge_all[sym_r, sym_c]) < SOLID_ROUTE_CLEARANCE_HU + 48.0:
            return False
        return max(_local_slope(px, py), _local_slope(mx, my)) <= kind.max_slope_degrees

    for idx in talus_order:
        if len(talus_anchors) >= talus_target or len(placed) + 2 > max_budget:
            break
        r, c = talus_cells[int(idx)]
        ax = -half_w + c * cell_w
        ay = -half_h + r * cell_h
        max_x, max_y = -ax, mirror_y * ay
        if any(
            min(math.hypot(ax - ox, ay - oy), math.hypot(max_x - ox, max_y - oy)) < TALUS_CLUSTER_MIN_GAP_HU
            for ox, oy in talus_anchors
        ):
            continue
        anchor_k = kinds["rock_large"]
        if math.hypot(ax - max_x, ay - max_y) < 2.0 * anchor_k.footprint_radius_hu:
            continue
        if not _talus_site_ok(ax, ay, anchor_k):
            continue
        if not (
            free(ax, ay, anchor_k.footprint_radius_hu, True, "rock_large")
            and free(max_x, max_y, anchor_k.footprint_radius_hu, True, "rock_large")
        ):
            continue
        site_rng = spatial_site_rng(eff_seed, 204, int(round(ax)), int(round(ay)))
        yaw = float(site_rng.random() * 360.0)
        myaw = (180.0 - yaw) % 360.0 if is_coast else (yaw + 180.0) % 360.0
        variant = int(site_rng.integers(0, 1 << 16))
        z_off = -float(site_rng.uniform(22.0, 42.0))
        placed.append(PropPlacement("rock_large", variant, ax, ay, yaw, "talus", z_offset_hu=z_off))
        placed.append(PropPlacement("rock_large", variant, max_x, max_y, myaw, "talus", z_offset_hu=z_off))
        claim(ax, ay, anchor_k.footprint_radius_hu, "rock_large")
        claim(max_x, max_y, anchor_k.footprint_radius_hu, "rock_large")
        talus_anchors.append((ax, ay))

        # Satellite scree boulders & hardy scrub around the talus anchor (full solid footprint clearance).
        sat_recipe = (
            ("rock_medium", 475.0, 560.0),
            ("rock_medium", 480.0, 610.0),
            ("bush", 210.0, 340.0),
            ("bush", 250.0, 410.0),
        )
        base_ang = float(site_rng.random() * 2.0 * math.pi)
        for s_i, (s_kind_id, r_lo, r_hi) in enumerate(sat_recipe):
            if len(placed) + 2 > max_budget:
                break
            sk = kinds[s_kind_id]
            ang = base_ang + s_i * 1.55 + float(site_rng.uniform(-0.35, 0.35))
            dist = float(site_rng.uniform(r_lo, r_hi))
            sx = ax + dist * math.cos(ang)
            sy = ay + dist * math.sin(ang)
            msx, msy = -sx, mirror_y * sy
            if math.hypot(sx - msx, sy - msy) < 2.0 * sk.footprint_radius_hu:
                continue
            if not _talus_site_ok(sx, sy, sk):
                continue
            rad = sk.footprint_radius_hu if sk.collides else 30.0
            if not (free(sx, sy, rad, sk.collides, s_kind_id) and free(msx, msy, rad, sk.collides, s_kind_id)):
                continue
            syaw = float(site_rng.random() * 360.0)
            msyaw = (180.0 - syaw) % 360.0 if is_coast else (syaw + 180.0) % 360.0
            svar = int(site_rng.integers(0, 1 << 16))
            sz_off = -float(site_rng.uniform(10.0, 24.0)) if s_kind_id == "rock_medium" else 0.0
            placed.append(PropPlacement(s_kind_id, svar, sx, sy, syaw, "talus", z_offset_hu=sz_off))
            placed.append(PropPlacement(s_kind_id, svar, msx, msy, msyaw, "talus", z_offset_hu=sz_off))
            claim(sx, sy, rad, s_kind_id)
            claim(msx, msy, rad, s_kind_id)


def _forest_cluster_props(
    state: ProjectState,
    field: HeightField,
    placed: list[PropPlacement],
    free,
    claim,
    rng: np.random.Generator,
    *,
    pad_all: np.ndarray,
    base_dist_all: np.ndarray,
    route_edge_all: np.ndarray,
    slope_grid: np.ndarray,
    near_wall: np.ndarray | None,
    drivable: np.ndarray,
    tree_ground: np.ndarray,
    woods: np.ndarray,
    sample_z,
    field_low: float,
    field_span: float,
    density: float,
    max_budget: int,
    interlock_canopy: bool = False,
    base_seed: int | None = None,
) -> None:
    """Populate dense, multi-tiered forest islands (noise mask + Poisson sampling).

    Places interlocking conifer/woodland groves in valley alcoves, at wall feet, on broad
    mesa plateaus, and along upper rims:
      - Core: tall canopy trees (``tree``) at dense natural spacing (~600-780 HU).
      - Mid ring: smaller understory trees (``tree_small``).
      - Woodland fringe: shrubs/bushes (``bush``) and glacial boulders (``rock_medium``),
        strictly clear of routes, primary combat sightlines, bases, resources, and build plots.
    """

    if density <= 0.0 or len(placed) + 2 > max_budget:
        return
    eff_seed = int(state.seed) if base_seed is None else int(base_seed)
    style = state.terrain_settings.style
    if landscape_profile(style).ecology == "arid_mesa":
        return

    rows, cols = field.grid_height, field.grid_width
    cell_w = field.world_width_hu / max(cols - 1, 1)
    cell_h = field.world_height_hu / max(rows - 1, 1)
    cell_area = cell_w * cell_h
    half_w = field.world_width_hu / 2.0
    half_h = field.world_height_hu / 2.0
    kinds = _KIND_BY_ID
    vals = np.asarray(field.values, dtype=np.float64)
    water_level = _water_level_hu(state)
    is_coast = style is TerrainStyle.COAST
    if water_level is not None:
        dry_here = vals >= water_level + 32.0
        # Coast has open ocean along the southern edge (mirror-X symmetry), so allow symmetric pairs
        # whose dry northern side sits on land while Islands require both point-symmetric halves dry.
        dry_land = (dry_here | dry_here[::-1, ::-1]) if is_coast else dry_here
    elif style is TerrainStyle.MOUNTAIN_FORTRESS:
        from .terrain.alpine_geology import compute_alpine_curvature_and_couloir
        from .terrain.mountain_fortress import plan_mountain_fortress_layout

        mf_concav, _mf_c, _mf_l, mf_convex = compute_alpine_curvature_and_couloir(
            vals, field.world_width_hu, field.world_height_hu
        )
        mf_concav = 0.5 * (mf_concav + mf_concav[::-1, ::-1])
        mf_convex = 0.5 * (mf_convex + mf_convex[::-1, ::-1])
        mf_plan = plan_mountain_fortress_layout(
            field.world_width_hu,
            field.world_height_hu,
            base_points=tuple(Point2D(b.x, b.y) for b in state.bases),
            relief_scale_hu=max(float(state.terrain_settings.terrain_height_hu), 1536.0),
        )
        xs_mf = np.linspace(-half_w, half_w, cols)
        ys_mf = np.linspace(-half_h, half_h, rows)
        gx_mf, gy_mf = np.meshgrid(xs_mf, ys_mf)

        def _poly_d(pts: tuple[Point2D, ...]) -> np.ndarray:
            best = np.full((rows, cols), np.inf, dtype=np.float64)
            for a, b in zip(pts, pts[1:]):
                dx_s, dy_s = float(b.x) - float(a.x), float(b.y) - float(a.y)
                lsq = max(dx_s * dx_s + dy_s * dy_s, 1.0)
                t_s = np.clip(((gx_mf - float(a.x)) * dx_s + (gy_mf - float(a.y)) * dy_s) / lsq, 0.0, 1.0)
                best = np.minimum(best, np.hypot(gx_mf - (float(a.x) + t_s * dx_s), gy_mf - (float(a.y) + t_s * dy_s)))
            return best

        pass_clear_r = mf_plan.pass_floor_width_hu * 0.52 + 120.0
        mf_clear = (
            (_poly_d(mf_plan.north_gallery_points) >= 240.0)
            & (_poly_d(mf_plan.south_gallery_points) >= 240.0)
        )
        for pl in mf_plan.all_road_polylines:
            r_clr = pass_clear_r if pl in (mf_plan.north_pass_points, mf_plan.south_pass_points, mf_plan.center_pass_points) else 440.0
            mf_clear &= _poly_d(pl) >= r_clr
        for s in mf_plan.pocket_slots:
            mf_clear &= np.hypot(gx_mf - s.x, gy_mf - s.y) >= (max(s.width_hu, s.depth_hu) * 0.65 + 180.0)
        for st in mf_plan.structure_slots:
            st_r = 520.0 if st.role in ("viaduct", "hangar") else (420.0 if st.role == "gallery" else 260.0)
            mf_clear &= np.hypot(gx_mf - st.x, gy_mf - st.y) >= st_r
        # Sheltered Glacier Forest Valleys & kettles (+520..+1,060 HU); zero trees on high ridges, passes, structures or abyss.
        dry_land = (
            (vals >= 520.0)
            & (vals <= 1060.0)
            & (mf_convex <= 16.0)
            & (mf_concav >= 0.30)
            & mf_clear
        )
        dry_land &= dry_land[::-1, ::-1]
    else:
        dry_land = np.ones((rows, cols), dtype=bool)

    xs = np.linspace(-half_w, half_w, cols)
    ys = np.linspace(-half_h, half_h, rows)
    grid_x, grid_y = np.meshgrid(xs, ys)
    to_edge = np.minimum(half_w - np.abs(grid_x), half_h - np.abs(grid_y))

    # Use the unified symmetric woodland field so grove cores align 1:1 with tree_ground and thin_placements.
    forest_noise = woods

    # Keep main combat sightlines open by applying extra route clearance along MAIN routes.
    from .layout import RouteType

    main_routes = tuple(r for r in state.routes if r.route_type is RouteType.MAIN)
    if main_routes:
        sampling = GridSampling(grid_width=cols, grid_height=rows)
        main_clear = np.full((rows, cols), np.inf, dtype=np.float64)
        for route in sorted(main_routes, key=lambda item: item.route_id):
            d_r = distance_to_routes((route,), field.world_width_hu, field.world_height_hu, sampling)
            main_clear = np.minimum(main_clear, d_r - float(route.width_hu) * 0.5)
        sightline_ok = main_clear >= SOLID_ROUTE_CLEARANCE_HU + FOREST_MAIN_ROUTE_EXTRA_CLEARANCE_HU
    else:
        sightline_ok = np.ones((rows, cols), dtype=bool)

    # Habitat zones: valley niches / wall feet, non-drivable interior hill plateaus & flanks,
    # broad mesa tops, outer plateaus, and upper rims.
    is_crest = (
        (field_span > 0.0)
        & (to_edge >= CREST_MIN_EDGE_HU)
        & (to_edge <= CREST_MAX_EDGE_HU)
        & (vals >= field_low + CREST_HEIGHT_FRACTION * field_span)
    )
    is_plateau = (field_span > 0.0) & (vals >= field_low + PLATEAU_HEIGHT_FRACTION * field_span) & (~is_crest)
    is_mesa_top = (
        (field_span > 0.0)
        & (vals >= field_low + 0.24 * field_span)
        & (vals < field_low + PLATEAU_HEIGHT_FRACTION * field_span)
        & (slope_grid <= 16.0)
        & (~is_crest)
    )
    area_scale = large_map_forest_scale(field)
    is_roadside = (
        drivable
        & (route_edge_all >= SOLID_ROUTE_CLEARANCE_HU)
        & (route_edge_all <= 2200.0 * math.sqrt(area_scale))
        & (slope_grid <= 18.0)
    )
    is_hill_wood = (~drivable) & (slope_grid <= 24.0) & (~is_crest)
    is_wall_foot = (near_wall if near_wall is not None else np.zeros((rows, cols), dtype=bool)) & (slope_grid <= 22.0)
    is_valley_niche = (vals <= field_low + 0.55 * max(field_span, 1.0)) & (slope_grid <= 22.0)

    habitat = is_roadside | is_wall_foot | is_valley_niche | is_crest | is_plateau | is_mesa_top | is_hill_wood
    eff_tree_ground = (tree_ground | (dry_land & (slope_grid <= 21.0))) if style is TerrainStyle.MOUNTAIN_FORTRESS else tree_ground
    eligible_grid = (
        habitat
        & dry_land
        & eff_tree_ground
        & (slope_grid <= (21.0 if style is TerrainStyle.MOUNTAIN_FORTRESS else 24.0))
        & (pad_all >= PAD_CLEARANCE_HU)
        & (base_dist_all >= BASE_RIM_INNER_HU)
        & (route_edge_all >= SOLID_ROUTE_CLEARANCE_HU)
        & sightline_ok
    )
    eligible_grid &= eligible_grid[::-1, ::-1]
    seed_mask = eligible_grid & (forest_noise >= 0.48)
    seed_cells = np.argwhere(seed_mask)
    if len(seed_cells) < 4:
        seed_cells = np.argwhere(eligible_grid)
    if len(seed_cells) == 0:
        return

    # Score candidate grove centers: prioritize strong woodland-noise peaks in playable roadside
    # alcoves and wall-foot aprons while keeping unreachable hilltops lightly/moderately framed.
    sr = seed_cells[:, 0]
    sc = seed_cells[:, 1]
    scores = (
        forest_noise[sr, sc] * 2.4
        + np.where(is_roadside[sr, sc], 1.85 if area_scale > 1.0 else 1.50, 0.0)
        + np.where(is_wall_foot[sr, sc], 1.25 if area_scale > 1.0 else 1.00, 0.0)
        + np.where(is_valley_niche[sr, sc] & drivable[sr, sc], 1.05 if area_scale > 1.0 else 0.70, 0.0)
        + np.where(is_crest[sr, sc], -0.25 if area_scale > 1.0 else 0.30, 0.0)
        - np.where(is_hill_wood[sr, sc], 0.55 if area_scale > 1.0 else 0.45, 0.0)
        + spatial_world_hash_u01(eff_seed, 301, field, seed_cells) * 0.25
    )
    order = np.argsort(-scores, kind="mergesort")
    max_groves = min(300, int(round(180 * area_scale)))
    target_groves = min(max_groves, max(24, int(round(95.0 * density * len(seed_cells) * cell_area / 1e8 / 2.0))))

    def _local_slope(px: float, py: float) -> float:
        s_step = 112.0
        gx = (sample_z(min(px + s_step, half_w), py) - sample_z(max(px - s_step, -half_w), py)) / (2.0 * s_step)
        gy = (sample_z(px, min(py + s_step, half_h)) - sample_z(px, max(py - s_step, -half_h))) / (2.0 * s_step)
        return math.degrees(math.atan(math.hypot(gx, gy)))

    def _member_grid_ok(px: float, py: float, kind: PropKind) -> bool:
        edge_m = _edge_margin_for_kind(kind)
        if abs(px) > half_w - edge_m or abs(py) > half_h - edge_m:
            return False
        cc = int(round((px + half_w) / cell_w))
        rr = int(round((py + half_h) / cell_h))
        if not (0 <= rr < rows and 0 <= cc < cols):
            return False
        sym_r, sym_c = rows - 1 - rr, cols - 1 - cc
        if not (pad_all[rr, cc] >= PAD_CLEARANCE_HU and pad_all[sym_r, sym_c] >= PAD_CLEARANCE_HU):
            return False
        if style is TerrainStyle.MOUNTAIN_FORTRESS and not (dry_land[rr, cc] and dry_land[sym_r, sym_c]):
            return False
        if water_level is not None:
            z_a = float(sample_z(px, py))
            z_b = float(sample_z(-px, -py))
            if (max(z_a, z_b) if is_coast else min(z_a, z_b)) < water_level + 32.0:
                return False
        if min(base_dist_all[rr, cc], base_dist_all[sym_r, sym_c]) < BASE_RIM_INNER_HU:
            return False
        if kind.collides:
            if min(route_edge_all[rr, cc], route_edge_all[sym_r, sym_c]) < SOLID_ROUTE_CLEARANCE_HU:
                return False
            if not (sightline_ok[rr, cc] and sightline_ok[sym_r, sym_c]):
                return False
        return True

    def _member_slope_ok(px: float, py: float, kind: PropKind) -> bool:
        return max(_local_slope(px, py), _local_slope(-px, -py)) <= kind.max_slope_degrees

    # Poisson-disc selection of cohesive woodland island centers (spatial bucket for O(1) neighbor check).
    grove_centers: list[tuple[int, int, float, float, float, bool]] = []
    grove_buckets: dict[int, list[tuple[float, float]]] = {}
    gap_hu = FOREST_GROVE_MIN_GAP_HU
    gap_sq = gap_hu * gap_hu
    for idx in order:
        if len(grove_centers) >= target_groves:
            break
        r, c = seed_cells[int(idx)]
        gx = -half_w + c * cell_w
        gy = -half_h + r * cell_h
        if abs(gx) > half_w - CREST_MIN_EDGE_HU or abs(gy) > half_h - CREST_MIN_EDGE_HU:
            continue
        too_close = False
        for px_c, py_c in ((gx, gy), (-gx, -gy)):
            bx = int(math.floor(px_c / gap_hu))
            by = int(math.floor(py_c / gap_hu)) + 32768
            for ix in (bx - 1, bx, bx + 1):
                bk = ix * 65536
                for iy in (by - 1, by, by + 1):
                    pts = grove_buckets.get(bk + iy)
                    if pts is None:
                        continue
                    for ox, oy in pts:
                        dx = px_c - ox
                        dy = py_c - oy
                        if dx * dx + dy * dy < gap_sq:
                            too_close = True
                            break
                    if too_close:
                        break
                if too_close:
                    break
            if too_close:
                break
        if too_close:
            continue
        gx_key, gy_key = int(round(gx)), int(round(gy))
        spec_rng = spatial_site_rng(eff_seed, 302, gx_key, gy_key)
        g_radius = float(spec_rng.uniform(*FOREST_GROVE_RADIUS_RANGE_HU))
        grove_centers.append((gx_key, gy_key, gx, gy, g_radius, bool(is_crest[r, c])))
        grove_buckets.setdefault(int(math.floor(gx / gap_hu)) * 65536 + (int(math.floor(gy / gap_hu)) + 32768), []).append((gx, gy))

    grove_specs: list[tuple[int, int, float, float, float, bool, float, float, float, str]] = []
    for gx_key, gy_key, gx, gy, g_radius, on_crest in grove_centers:
        spec_rng = spatial_site_rng(eff_seed, 302, gx_key, gy_key)
        _ = float(spec_rng.uniform(*FOREST_GROVE_RADIUS_RANGE_HU))
        orient = float(spec_rng.uniform(0.0, math.pi))
        ca, sa = math.cos(orient), math.sin(orient)
        elong = float(spec_rng.uniform(1.12, 1.52))
        zone_name = "crest" if on_crest else "forest"
        grove_specs.append((gx_key, gy_key, gx, gy, g_radius, on_crest, ca, sa, elong, zone_name))

    def _try_place_tier(
        gx: float,
        gy: float,
        g_radius: float,
        ca: float,
        sa: float,
        elong: float,
        zone_name: str,
        kind_id: str,
        count_target: int,
        r_min_frac: float,
        r_max_frac: float,
        attempts: int,
        budget_limit: int,
        tier_rng: np.random.Generator,
    ) -> None:
        kind = kinds[kind_id]
        if kind.collides:
            rad = 0.56 * kind.footprint_radius_hu if (interlock_canopy and kind_id in TREE_KINDS) else kind.footprint_radius_hu
        else:
            rad = 30.0
        made = 0
        for _ in range(attempts):
            if made >= count_target or len(placed) + 2 > budget_limit:
                break
            frac = r_min_frac + math.sqrt(float(tier_rng.random())) * max(0.0, r_max_frac - r_min_frac)
            theta = float(tier_rng.uniform(0.0, 2.0 * math.pi))
            lx = frac * g_radius * elong * math.cos(theta)
            ly = frac * g_radius * math.sin(theta)
            px = gx + lx * ca - ly * sa
            py = gy + lx * sa + ly * ca
            if math.hypot(2.0 * px, 2.0 * py) < 2.0 * kind.footprint_radius_hu:
                continue
            if not _member_grid_ok(px, py, kind):
                continue
            if not (free(px, py, rad, kind.collides, kind_id) and free(-px, -py, rad, kind.collides, kind_id)):
                continue
            if not _member_slope_ok(px, py, kind):
                continue
            yaw = float(tier_rng.random() * 360.0)
            variant = int(tier_rng.integers(0, 1 << 16))
            placed.append(PropPlacement(kind_id, variant, px, py, yaw, zone_name))
            placed.append(PropPlacement(kind_id, variant, -px, -py, (yaw + 180.0) % 360.0, zone_name))
            claim(px, py, rad, kind_id)
            claim(-px, -py, rad, kind_id)
            made += 1

    # Pass 1: Place canopy & sub-canopy trees across all groves first so understory bushes never starve tree density.
    tree_budget = min(max_budget, len(placed) + int(round((max_budget - len(placed)) * 0.68)))
    t1_lo, t1_hi = (8, 14) if area_scale > 1.0 else (6, 11)
    t2_lo, t2_hi = (10, 17) if area_scale > 1.0 else (8, 14)
    b_lo, b_hi = (7, 13) if area_scale > 1.0 else (6, 11)
    for r_g, c_g, gx, gy, g_radius, _on_crest, ca, sa, elong, zone_name in grove_specs:
        if len(placed) + 2 > tree_budget:
            break
        t1_rng = spatial_site_rng(eff_seed, 303, r_g, c_g)
        t2_rng = spatial_site_rng(eff_seed, 304, r_g, c_g)
        # Tier 1: Tall landmark canopy trees anchored tightly in the woodland core.
        _try_place_tier(gx, gy, g_radius, ca, sa, elong, zone_name, "tree", int(t1_rng.integers(t1_lo, t1_hi)), 0.0, 0.68, 56, tree_budget, t1_rng)
        # Tier 2: Mid-tier sub-canopy trees stepping down around and between the tall trunks.
        _try_place_tier(gx, gy, g_radius, ca, sa, elong, zone_name, "tree_small", int(t2_rng.integers(t2_lo, t2_hi)), 0.14, 0.92, 64, tree_budget, t2_rng)

    # Pass 2: Lush shrub & fern understory carpeting valley/slope/hill woodland interiors and edges
    # (crest zone stays clean skyline conifers; zero isolated rocks on flat green woodland floors).
    for r_g, c_g, gx, gy, g_radius, on_crest, ca, sa, elong, zone_name in grove_specs:
        if len(placed) + 2 > max_budget:
            break
        if not on_crest:
            b_rng = spatial_site_rng(eff_seed, 305, r_g, c_g)
            _try_place_tier(gx, gy, g_radius, ca, sa, elong, zone_name, "bush", int(b_rng.integers(b_lo, b_hi)), 0.16, 1.08, 40, max_budget, b_rng)


def _coastal_fringe_props(
    state: ProjectState,
    field: HeightField,
    placed: list[PropPlacement],
    free,
    claim,
    rng: np.random.Generator,
    *,
    pad_all: np.ndarray,
    route_edge_all: np.ndarray,
    slope_grid: np.ndarray,
    sample_z,
    density: float,
    base_seed: int | None = None,
) -> None:
    """Populate lush shoreline palm/fern/rock clusters on tropical archipelago beaches.

    Strictly respects water level, pad clearance, route clearance, slope limits,
    and point symmetry (and runs before ``_clear_footprints`` so no building or
    vehicle lane can ever be obstructed).
    """

    style = state.terrain_settings.style
    profile = landscape_profile(style)
    if profile.ecology != "tropical_archipelago":
        return
    water_level = _water_level_hu(state)
    if water_level is None:
        return
    eff_seed = int(state.seed) if base_seed is None else int(base_seed)
    vals = np.asarray(field.values, dtype=np.float64)
    cell_w = field.world_width_hu / max(field.grid_width - 1, 1)
    cell_h = field.world_height_hu / max(field.grid_height - 1, 1)
    cell_area = cell_w * cell_h
    half_w = field.world_width_hu / 2.0
    half_h = field.world_height_hu / 2.0
    kinds = {k.kind_id: k for k in PROP_KINDS}

    # Dry coastal band right behind the surf (+36..+215 HU above water) on gentle slopes.
    shore_mask = (
        (vals >= water_level + 36.0)
        & (vals <= water_level + 215.0)
        & (slope_grid <= 19.0)
        & (pad_all >= PAD_CLEARANCE_HU)
        & (route_edge_all >= SOLID_ROUTE_CLEARANCE_HU + 160.0)
    )
    shore_mask &= shore_mask[::-1, ::-1]
    cells = np.argwhere(shore_mask)
    if len(cells) == 0:
        return

    # Aim for lush tropical palm groves: ~24 cluster pairs per 1e8 HU² of shoreline band.
    target_clusters = min(44, max(8, int(round(24.0 * density * len(cells) * cell_area / 1e8 / 2.0))))
    anchors: list[tuple[float, float]] = []
    for idx in spatial_world_order(eff_seed, 601, field, cells):
        if len(anchors) >= target_clusters or len(placed) + 2 > CANDIDATE_POOL_CAP:
            break
        row, col = cells[idx]
        cx = -half_w + col * cell_w
        cy = -half_h + row * cell_h
        if abs(cx) > half_w - 320.0 or abs(cy) > half_h - 320.0:
            continue
        if any(min(math.hypot(cx - ox, cy - oy), math.hypot(-cx - ox, -cy - oy)) < 440.0 for ox, oy in anchors):
            continue
        site_rng = spatial_site_rng(eff_seed, 602, int(round(cx)), int(round(cy)))
        recipe: list[tuple[str, float, float]] = [
            ("tree", 0.0, 90.0),
            ("tree_small", 110.0, 230.0),
            ("bush", 60.0, 170.0),
            ("bush", 90.0, 220.0),
        ]
        if float(site_rng.random()) < 0.65:
            recipe.append(("tree", 140.0, 270.0))
        if float(site_rng.random()) < 0.55:
            recipe.append(("bush", 120.0, 260.0))
        added_any = False
        for kind_id, r_min, r_max in recipe:
            if len(placed) + 2 > CANDIDATE_POOL_CAP:
                break
            kind = kinds[kind_id]
            ang = float(site_rng.random() * 2.0 * math.pi)
            dist_m = r_min + float(site_rng.random()) * max(0.0, r_max - r_min)
            x = cx + dist_m * math.cos(ang)
            y = cy + dist_m * math.sin(ang)
            edge_m = _edge_margin_for_kind(kind)
            if abs(x) > half_w - edge_m or abs(y) > half_h - edge_m:
                continue
            if math.hypot(2.0 * x, 2.0 * y) < 2.0 * kind.footprint_radius_hu:
                continue
            rc = int(round((x + half_w) / cell_w))
            rr = int(round((y + half_h) / cell_h))
            if not (0 <= rr < field.grid_height and 0 <= rc < field.grid_width):
                continue
            if not shore_mask[rr, rc]:
                continue
            z_here = float(sample_z(x, y))
            z_sym = float(sample_z(-x, -y))
            if min(z_here, z_sym) < water_level + 32.0:
                continue
            radius = 0.55 * kind.footprint_radius_hu if kind.collides else 26.0
            if not (free(x, y, radius, kind.collides, kind.kind_id) and free(-x, -y, radius, kind.collides, kind.kind_id)):
                continue
            yaw = float(site_rng.random() * 360.0)
            variant = int(site_rng.integers(0, 1 << 16))
            placed.append(PropPlacement(kind_id, variant, x, y, yaw, "cover"))
            placed.append(PropPlacement(kind_id, variant, -x, -y, (yaw + 180.0) % 360.0, "cover"))
            claim(x, y, radius, kind_id)
            claim(-x, -y, radius, kind_id)
            added_any = True
        if added_any:
            anchors.append((cx, cy))


def _alpine_steep_cliff_masking(
    state: ProjectState,
    field: HeightField,
    placed: list[PropPlacement],
    free,
    claim,
    *,
    pad_all: np.ndarray,
    base_dist_all: np.ndarray,
    route_edge_all: np.ndarray,
    slope_grid: np.ndarray,
    sample_z,
    density: float,
    max_budget: int,
    base_seed: int,
) -> None:
    """Embed 3D ``rockcliff_cluster*`` (skin != 0) slabs into ``> 55°`` alpine escarpments.

    Breaks up 2.5D displacement UV stretching on sheer ``Mountain Fortress`` granite faces
    while keeping bases, passes, galleries, U-cliff pockets, and deep abyss floors clear.
    """

    if density <= 0.0 or len(placed) + 2 > max_budget:
        return
    from .terrain.mountain_fortress import MOUNTAIN_FORTRESS_VALLEY_Z_HU, plan_mountain_fortress_layout

    rows, cols = field.grid_height, field.grid_width
    cell_w = field.world_width_hu / max(cols - 1, 1)
    cell_h = field.world_height_hu / max(rows - 1, 1)
    half_w, half_h = field.world_width_hu * 0.5, field.world_height_hu * 0.5
    vals = np.asarray(field.values, dtype=np.float64)
    cliff_kind = _KIND_BY_ID["cliff_rock"]
    edge_m = _edge_margin_for_kind(cliff_kind)

    xs = np.linspace(-half_w, half_w, cols)
    ys = np.linspace(-half_h, half_h, rows)
    grid_x, grid_y = np.meshgrid(xs, ys)

    plan = plan_mountain_fortress_layout(
        field.world_width_hu,
        field.world_height_hu,
        base_points=tuple(Point2D(b.x, b.y) for b in state.bases),
        relief_scale_hu=max(float(state.terrain_settings.terrain_height_hu), 1536.0),
    )
    pocket_clear = np.ones((rows, cols), dtype=bool)
    for slot in plan.pocket_slots:
        pocket_clear &= np.hypot(grid_x - slot.x, grid_y - slot.y) >= max(slot.width_hu, slot.depth_hu) * 0.85 + 224.0
    for st in plan.structure_slots:
        st_r = 760.0 if st.role in ("viaduct", "hangar") else (560.0 if st.role == "gallery" else 380.0)
        pocket_clear &= np.hypot(grid_x - st.x, grid_y - st.y) >= st_r

    # Strictly target > 55° sheer alpine escarpment bases visible from the summit plateau & passes
    # (never near narrow upper spire tips where wide cliff slabs would stick out into open air!).
    steep_mask = (
        (slope_grid > 55.0)
        & (vals >= MOUNTAIN_FORTRESS_VALLEY_Z_HU - 60.0)
        & (vals <= 1320.0)
        & (pad_all >= PAD_CLEARANCE_HU + CLIFF_ROCK_WALL_DEPTH_HU)
        & (base_dist_all >= BASE_RIM_INNER_HU)
        & (route_edge_all >= SOLID_ROUTE_CLEARANCE_HU + CLIFF_ROCK_WALL_DEPTH_HU)
        & pocket_clear
    )
    steep_mask &= steep_mask[::-1, ::-1]
    cells = np.argwhere(steep_mask)
    if len(cells) == 0:
        return

    sr, sc = cells[:, 0], cells[:, 1]
    scores = slope_grid[sr, sc] * 0.85 + spatial_world_hash_u01(base_seed, 251, field, cells) * 14.0
    order = np.argsort(-scores, kind="mergesort")
    target_pairs = min(36, max(6, int(round(32.0 * min(density, 1.5)))))
    anchors: list[tuple[float, float]] = []
    min_gap = 640.0
    for idx in order:
        if len(anchors) >= target_pairs or len(placed) + 2 > max_budget:
            break
        r, c = cells[int(idx)]
        px = -half_w + c * cell_w
        py = -half_h + r * cell_h
        if abs(px) > half_w - edge_m or abs(py) > half_h - edge_m:
            continue
        if math.hypot(2.0 * px, 2.0 * py) < 2.0 * cliff_kind.footprint_radius_hu:
            continue
        if any(min(math.hypot(px - ox, py - oy), math.hypot(-px - ox, -py - oy)) < min_gap for ox, oy in anchors):
            continue
        rad = 0.65 * cliff_kind.footprint_radius_hu
        if not (free(px, py, rad, True, "cliff_rock") and free(-px, -py, rad, True, "cliff_rock")):
            continue
        site_rng = spatial_site_rng(base_seed, 252, int(round(px)), int(round(py)))
        s_step = 112.0
        gx_n = (sample_z(min(px + s_step, half_w), py) - sample_z(max(px - s_step, -half_w), py)) / (2.0 * s_step)
        gy_n = (sample_z(px, min(py + s_step, half_h)) - sample_z(px, max(py - s_step, -half_h))) / (2.0 * s_step)
        grad_mag = math.hypot(gx_n, gy_n)
        if grad_mag <= 1e-4:
            continue
        # Embed slab 80 HU inward into the cliff face & require broad rock shoulders (±380 HU) plus
        # rising mountain rock behind the FINAL embedded origin so wide slabs never protrude off spires!
        ux, uy = gx_n / grad_mag, gy_n / grad_mag
        tx, ty = -uy, ux
        ex = max(-half_w + edge_m, min(half_w - edge_m, px + ux * 80.0))
        ey = max(-half_h + edge_m, min(half_h - edge_m, py + uy * 80.0))
        zc = sample_z(ex, ey)
        if zc > 1160.0:
            continue
        z_back = sample_z(max(-half_w, min(half_w, ex + ux * 300.0)), max(-half_h, min(half_h, ey + uy * 300.0)))
        z_left = sample_z(max(-half_w, min(half_w, ex - tx * 380.0)), max(-half_h, min(half_h, ey - ty * 380.0)))
        z_right = sample_z(max(-half_w, min(half_w, ex + tx * 380.0)), max(-half_h, min(half_h, ey + ty * 380.0)))
        if z_back < zc + 180.0 or min(z_left, z_right) < zc - 200.0:
            continue
        yaw = (math.degrees(math.atan2(-gy_n, -gx_n)) + float(site_rng.uniform(-16.0, 16.0))) % 360.0
        variant = int(site_rng.integers(0, 1 << 16))
        z_sink = -float(site_rng.uniform(76.0, 104.0))
        placed.append(PropPlacement("cliff_rock", variant, ex, ey, yaw, "cliff_mask", z_offset_hu=z_sink))
        placed.append(PropPlacement("cliff_rock", variant, -ex, -ey, (yaw + 180.0) % 360.0, "cliff_mask", z_offset_hu=z_sink))
        claim(ex, ey, rad, "cliff_rock")
        claim(-ex, -ey, rad, "cliff_rock")
        anchors.append((ex, ey))


def _alpine_conifer_grove_props(
    state: ProjectState,
    field: HeightField,
    placed: list[PropPlacement],
    free,
    claim,
    *,
    pad_all: np.ndarray,
    base_dist_all: np.ndarray,
    route_edge_all: np.ndarray,
    slope_grid: np.ndarray,
    sample_z,
    density: float,
    tree_amount: float,
    rock_amount: float,
    bush_amount: float,
    max_budget: int,
    base_seed: int,
) -> None:
    """Seed cohesive dark alpine spruce/pine groves + glacial boulders in sheltered kettles & mid-saddles.

    Strictly stays inside ``Z ∈ [+520 .. +1,060 HU]``, ``slope <= 21°``, sheltered basins/saddles,
    and completely clear of twin mountain pass roads, galleries, user routes, build pads, all 6
    U-cliff pockets, high alpine ridges (``> +1,060 HU``), and the abyss (``< +400 HU``).
    """

    if density <= 0.0 or len(placed) + 6 > max_budget:
        return
    from .terrain.alpine_geology import compute_alpine_curvature_and_couloir
    from .terrain.mountain_fortress import plan_mountain_fortress_layout

    rows, cols = field.grid_height, field.grid_width
    cell_w = field.world_width_hu / max(cols - 1, 1)
    cell_h = field.world_height_hu / max(rows - 1, 1)
    half_w = field.world_width_hu * 0.5
    half_h = field.world_height_hu * 0.5
    vals = np.asarray(field.values, dtype=np.float64)
    xs = np.linspace(-half_w, half_w, cols)
    ys = np.linspace(-half_h, half_h, rows)
    grid_x, grid_y = np.meshgrid(xs, ys)

    concav, _coul, _lee, convex = compute_alpine_curvature_and_couloir(
        vals, field.world_width_hu, field.world_height_hu
    )
    concav = 0.5 * (concav + concav[::-1, ::-1])
    convex = 0.5 * (convex + convex[::-1, ::-1])

    plan = plan_mountain_fortress_layout(
        field.world_width_hu,
        field.world_height_hu,
        base_points=tuple(Point2D(b.x, b.y) for b in state.bases),
        relief_scale_hu=max(float(state.terrain_settings.terrain_height_hu), 1536.0),
    )

    def _poly_d(pts: tuple[Point2D, ...]) -> np.ndarray:
        best = np.full((rows, cols), np.inf, dtype=np.float64)
        for a, b in zip(pts, pts[1:]):
            dx_s, dy_s = float(b.x) - float(a.x), float(b.y) - float(a.y)
            lsq = max(dx_s * dx_s + dy_s * dy_s, 1.0)
            t_s = np.clip(((grid_x - float(a.x)) * dx_s + (grid_y - float(a.y)) * dy_s) / lsq, 0.0, 1.0)
            best = np.minimum(best, np.hypot(grid_x - (float(a.x) + t_s * dx_s), grid_y - (float(a.y) + t_s * dy_s)))
        return best

    pass_clear_r = plan.pass_floor_width_hu * 0.54 + 140.0
    d_pass = np.full((rows, cols), np.inf, dtype=np.float64)
    clear_mask = np.ones((rows, cols), dtype=bool)
    for pl in plan.all_road_polylines:
        d_pl = _poly_d(pl)
        d_pass = np.minimum(d_pass, d_pl)
        r_clr = pass_clear_r if pl in (plan.north_pass_points, plan.south_pass_points, plan.center_pass_points) else 480.0
        clear_mask &= d_pl >= r_clr
    d_gal = np.minimum(_poly_d(plan.north_gallery_points), _poly_d(plan.south_gallery_points))
    clear_mask &= d_gal >= 260.0
    for slot in plan.pocket_slots:
        clear_mask &= np.hypot(grid_x - slot.x, grid_y - slot.y) >= (max(slot.width_hu, slot.depth_hu) * 0.72 + 240.0)
    for st in plan.structure_slots:
        st_r = 740.0 if st.role in ("viaduct", "hangar") else (560.0 if st.role == "gallery" else 380.0)
        clear_mask &= np.hypot(grid_x - st.x, grid_y - st.y) >= st_r

    # Identify NE & SW Glacier Forest Valleys (200-300 dark conifers + glacial boulders!).
    u_g = grid_x * plan.axis_cos + grid_y * plan.axis_sin
    v_g = -grid_x * plan.axis_sin + grid_y * plan.axis_cos
    in_forest_valley = np.zeros((rows, cols), dtype=np.float64)
    for cu, cv, ru, rv in plan.forest_valleys_uv:
        df = np.hypot((u_g - cu) / max(ru, 800.0), (v_g - cv) / max(rv, 800.0))
        in_forest_valley = np.maximum(in_forest_valley, np.clip(1.25 - df, 0.0, 1.0))

    shelter_mask = (
        (vals >= 520.0)
        & (vals <= 1055.0)
        & (slope_grid <= 21.0)
        & (convex <= np.where(in_forest_valley > 0.15, 16.0, 13.0))
        & (concav >= np.where(in_forest_valley > 0.15, 0.30, 0.36))
        & clear_mask
        & (pad_all >= PAD_CLEARANCE_HU)
        & (base_dist_all >= BASE_RIM_INNER_HU)
        & (route_edge_all >= SOLID_ROUTE_CLEARANCE_HU)
    )
    shelter_mask &= shelter_mask[::-1, ::-1]
    cells = np.argwhere(shelter_mask)
    if len(cells) == 0:
        return

    sr, sc = cells[:, 0], cells[:, 1]
    # Strongly favor the NE & SW Glacier Forest Valleys + sheltered base kettle fringes!
    valley_bonus = in_forest_valley[sr, sc] * 4.2
    mid_bonus = np.exp(-0.5 * ((vals[sr, sc] - 740.0) / 160.0) ** 2) * 1.8
    pass_frame = np.exp(-0.5 * ((d_pass[sr, sc] - (pass_clear_r + 360.0)) / 560.0) ** 2) * 1.2
    scores = (
        valley_bonus
        + concav[sr, sc] * 1.4
        + mid_bonus
        + pass_frame
        + spatial_world_hash_u01(base_seed, 381, field, cells) * 0.85
    )
    order = np.argsort(-scores, kind="mergesort")

    area_scale = (field.world_width_hu * field.world_height_hu) / (24576.0 * 24576.0)
    # Fixed grove layout independent of tree_amount so rocks never shift and trees nest monotonically.
    # Calibrated so cover_density=0.78 (tree_amount=1.4) yields 200-300 clustered dark conifers in forest valleys!
    target_groves = max(18, min(42, int(round(38.0 * min(max(density, 0.75), 1.5) * min(1.2, max(0.55, area_scale))))))
    min_grove_gap = 560.0
    kinds = _KIND_BY_ID
    grove_anchors: list[tuple[float, float, float]] = []

    def _pt_ok(px: float, py: float) -> bool:
        if abs(px) > half_w - 512.0 or abs(py) > half_h - 512.0:
            return False
        cc = int(round((px + half_w) / cell_w))
        rr = int(round((py + half_h) / cell_h))
        if not (0 <= rr < rows and 0 <= cc < cols):
            return False
        sr_i, sc_i = rows - 1 - rr, cols - 1 - cc
        if not (shelter_mask[rr, cc] and shelter_mask[sr_i, sc_i]):
            return False
        za, zb = float(sample_z(px, py)), float(sample_z(-px, -py))
        return 520.0 <= min(za, zb) and max(za, zb) <= 1058.0

    for idx in order:
        if len(grove_anchors) >= target_groves:
            break
        r, c = int(cells[int(idx), 0]), int(cells[int(idx), 1])
        gx_c = -half_w + c * cell_w
        gy_c = -half_h + r * cell_h
        if gy_c < 0.0 or (abs(gy_c) < 1e-3 and gx_c < 0.0):
            continue
        if math.hypot(2.0 * gx_c, 2.0 * gy_c) < min_grove_gap:
            continue
        if any(min(math.hypot(gx_c - ox, gy_c - oy), math.hypot(-gx_c - ox, -gy_c - oy)) < min_grove_gap for ox, oy, _ in grove_anchors):
            continue
        g_rng = spatial_site_rng(base_seed, 383, int(round(gx_c)), int(round(gy_c)))
        g_rad = float(g_rng.uniform(500.0, 720.0))
        grove_anchors.append((gx_c, gy_c, g_rad))

    # Pass A: Glacial boulders framing the OUTER perimeter of groves (strictly independent of tree_amount,
    # staying >= 480 HU clear of every grove center so _TREE_ROCK_GAP never chokes neighboring conifer cores!).
    rock_pairs: list[tuple[PropPlacement, PropPlacement]] = []
    if rock_amount > 0.0:
        r_kind = kinds["rock_medium"]
        r_rad = 0.78 * r_kind.footprint_radius_hu
        for idx_g, (gx_c, gy_c, g_rad) in enumerate(grove_anchors):
            if idx_g % 2 != 0:
                continue
            r_rng = spatial_site_rng(base_seed, 385, int(round(gx_c)), int(round(gy_c)))
            n_target = int(r_rng.integers(1, 3))
            made = 0
            for _ in range(n_target * 10):
                if made >= n_target:
                    break
                frac = 1.12 + math.sqrt(float(r_rng.random())) * 0.34
                ang = float(r_rng.uniform(0.0, 2.0 * math.pi))
                px = gx_c + frac * g_rad * math.cos(ang)
                py = gy_c + frac * g_rad * math.sin(ang)
                if any(min(math.hypot(px - ox, py - oy), math.hypot(-px - ox, -py - oy)) < 460.0 for ox, oy, _ in grove_anchors):
                    continue
                if math.hypot(2.0 * px, 2.0 * py) < 2.0 * r_rad or not _pt_ok(px, py):
                    continue
                if not (free(px, py, r_rad, True, "rock_medium") and free(-px, -py, r_rad, True, "rock_medium")):
                    continue
                yaw = float(r_rng.random() * 360.0)
                var = int(r_rng.integers(0, 1 << 16))
                p1 = PropPlacement("rock_medium", var, px, py, yaw, "alpine_grove")
                p2 = PropPlacement("rock_medium", var, -px, -py, (yaw + 180.0) % 360.0, "alpine_grove")
                rock_pairs.append((p1, p2))
                claim(px, py, r_rad, "rock_medium")
                claim(-px, -py, r_rad, "rock_medium")
                made += 1
        keep_r = min(len(rock_pairs), int(round(len(rock_pairs) * min(rock_amount, 2.0))))
        for p1, p2 in rock_pairs[:keep_r]:
            if len(placed) + 2 > max_budget:
                break
            placed.append(p1)
            placed.append(p2)

    # Pass B: Dense cohesive dark alpine spruce/pine groves (nested monotonically by tree_amount!).
    if tree_amount > 0.0:
        tree_pool: list[tuple[PropPlacement, PropPlacement]] = []
        for gx_c, gy_c, g_rad in grove_anchors:
            t_rng = spatial_site_rng(base_seed, 387, int(round(gx_c)), int(round(gy_c)))
            for kind_id, n_lo, n_hi, f_lo, f_hi, rad_scale in (
                ("tree", 12, 18, 0.0, 0.86, 0.30),
                ("tree_small", 12, 18, 0.08, 0.98, 0.36),
            ):
                k_obj = kinds[kind_id]
                rad = rad_scale * k_obj.footprint_radius_hu
                n_target = int(t_rng.integers(n_lo, n_hi))
                made = 0
                for _ in range(n_target * 10):
                    if made >= n_target:
                        break
                    frac = f_lo + math.sqrt(float(t_rng.random())) * max(0.05, f_hi - f_lo)
                    ang = float(t_rng.uniform(0.0, 2.0 * math.pi))
                    px = gx_c + frac * g_rad * math.cos(ang)
                    py = gy_c + frac * g_rad * math.sin(ang)
                    if math.hypot(2.0 * px, 2.0 * py) < 2.0 * rad or not _pt_ok(px, py):
                        continue
                    if not (free(px, py, rad, True, kind_id) and free(-px, -py, rad, True, kind_id)):
                        continue
                    yaw = float(t_rng.random() * 360.0)
                    var = int(t_rng.integers(0, 1 << 16))
                    p1 = PropPlacement(kind_id, var, px, py, yaw, "alpine_grove")
                    p2 = PropPlacement(kind_id, var, -px, -py, (yaw + 180.0) % 360.0, "alpine_grove")
                    tree_pool.append((p1, p2))
                    claim(px, py, rad, kind_id)
                    claim(-px, -py, rad, kind_id)
                    made += 1
        # Keep deterministic prefix scaled by tree_amount so 0.25 <= 0.5 <= 1.0 <= 1.5 <= 2.0 strictly nests!
        keep_frac = min(1.0, float(tree_amount) / 1.42)
        keep_t = min(len(tree_pool), int(round(len(tree_pool) * keep_frac)))
        for p1, p2 in tree_pool[:keep_t]:
            if len(placed) + 2 > max_budget:
                break
            placed.append(p1)
            placed.append(p2)

    # Pass C: Alpine undergrowth bushes inside grove edges.
    if bush_amount > 0.0:
        bush_pool: list[tuple[PropPlacement, PropPlacement]] = []
        for gx_c, gy_c, g_rad in grove_anchors:
            b_rng = spatial_site_rng(base_seed, 389, int(round(gx_c)), int(round(gy_c)))
            n_target = int(b_rng.integers(2, 4))
            made = 0
            for _ in range(n_target * 6):
                if made >= n_target:
                    break
                frac = 0.20 + math.sqrt(float(b_rng.random())) * 0.82
                ang = float(b_rng.uniform(0.0, 2.0 * math.pi))
                px = gx_c + frac * g_rad * math.cos(ang)
                py = gy_c + frac * g_rad * math.sin(ang)
                if math.hypot(2.0 * px, 2.0 * py) < 56.0 or not _pt_ok(px, py):
                    continue
                if not (free(px, py, 28.0, False, "bush") and free(-px, -py, 28.0, False, "bush")):
                    continue
                yaw = float(b_rng.random() * 360.0)
                var = int(b_rng.integers(0, 1 << 16))
                p1 = PropPlacement("bush", var, px, py, yaw, "alpine_grove")
                p2 = PropPlacement("bush", var, -px, -py, (yaw + 180.0) % 360.0, "alpine_grove")
                bush_pool.append((p1, p2))
                claim(px, py, 28.0, "bush")
                claim(-px, -py, 28.0, "bush")
                made += 1
        keep_b = min(len(bush_pool), int(round(len(bush_pool) * min(1.0, float(bush_amount) / 1.5))))
        for p1, p2 in bush_pool[:keep_b]:
            if len(placed) + 2 > max_budget:
                break
            placed.append(p1)
            placed.append(p2)


def _apply_ecology_filters(
    state: ProjectState,
    field: HeightField,
    placed: list[PropPlacement],
    *,
    sample_z=None,
) -> list[PropPlacement]:
    """Enforce water-level exclusion, alpine treeline/wind-shelter, and arid-desert foliage sparsity."""

    style = state.terrain_settings.style
    if style is TerrainStyle.CANYON:
        return placed
    profile = landscape_profile(style)
    water_level = _water_level_hu(state)
    treeline_z: float | None = None
    abyss_min_z: float | None = None
    mf_concav_hf: HeightField | None = None
    mf_convex_hf: HeightField | None = None
    mf_slope_hf: HeightField | None = None
    mf_pockets: tuple[tuple[float, float, float], ...] = ()
    mf_pass_polylines: tuple[tuple[Point2D, ...], ...] = ()
    mf_gallery_polylines: tuple[tuple[Point2D, ...], ...] = ()
    mf_pass_clear_r: float = 0.0
    if style is TerrainStyle.MOUNTAIN_FORTRESS:
        from .terrain.alpine_geology import compute_alpine_curvature_and_couloir
        from .terrain.mountain_fortress import plan_mountain_fortress_layout

        # Raised alpine conifer treeline: sheltered kettles & mid-saddles (+520..+1,060 HU), 0 in abyss (<+400) or high ridges.
        abyss_min_z = 520.0
        treeline_z = 1060.0
        mf_concav, _mf_coul, _mf_lee, mf_convex = compute_alpine_curvature_and_couloir(
            field.values, field.world_width_hu, field.world_height_hu
        )
        mf_slope = _slope_degrees(field)
        # Symmetrize alpine shelter rasters so point-180 pairs always receive identical filter decisions.
        mf_concav_hf = HeightField(0.5 * (mf_concav + mf_concav[::-1, ::-1]), field.world_width_hu, field.world_height_hu)
        mf_convex_hf = HeightField(0.5 * (mf_convex + mf_convex[::-1, ::-1]), field.world_width_hu, field.world_height_hu)
        mf_slope_hf = HeightField(0.5 * (mf_slope + mf_slope[::-1, ::-1]), field.world_width_hu, field.world_height_hu)
        mf_plan = plan_mountain_fortress_layout(
            field.world_width_hu,
            field.world_height_hu,
            base_points=tuple(Point2D(b.x, b.y) for b in state.bases),
            relief_scale_hu=max(float(state.terrain_settings.terrain_height_hu), 1536.0),
        )
        mf_pockets = tuple((s.x, s.y, max(s.width_hu, s.depth_hu) * 0.72 + 240.0) for s in mf_plan.pocket_slots) + tuple(
            (st.x, st.y, 720.0 if st.role in ("viaduct", "hangar") else (560.0 if st.role == "gallery" else 360.0))
            for st in mf_plan.structure_slots
        )
        mf_pass_polylines = mf_plan.all_road_polylines
        mf_gallery_polylines = (mf_plan.north_gallery_points, mf_plan.south_gallery_points)
        mf_pass_clear_r = mf_plan.pass_floor_width_hu * 0.52 + 120.0
    elif profile.treeline_fraction is not None:
        lo = float(field.values.min())
        hi = float(field.values.max())
        treeline_z = lo + float(profile.treeline_fraction) * max(hi - lo, 0.0)

    sampler = field.sample_world if sample_z is None else sample_z

    def _pt_poly_dist(px: float, py: float, pts: tuple[Point2D, ...]) -> float:
        best = float("inf")
        for a, b in zip(pts, pts[1:]):
            dx_s, dy_s = float(b.x) - float(a.x), float(b.y) - float(a.y)
            lsq = max(dx_s * dx_s + dy_s * dy_s, 1.0)
            t_s = max(0.0, min(1.0, ((px - float(a.x)) * dx_s + (py - float(a.y)) * dy_s) / lsq))
            d = math.hypot(px - (float(a.x) + t_s * dx_s), py - (float(a.y) + t_s * dy_s))
            if d < best:
                best = d
        return best

    def _mf_point_sheltered(px: float, py: float, kind_id: str) -> bool:
        pz = float(sampler(px, py))
        if pz < abyss_min_z:
            return False
        if treeline_z is not None and pz > treeline_z:
            return False
        if kind_id in TREE_KINDS or kind_id == "bush":
            if any(math.hypot(px - sx, py - sy) < sr for sx, sy, sr in mf_pockets):
                return False
            if any(_pt_poly_dist(px, py, pl) < mf_pass_clear_r for pl in mf_pass_polylines):
                return False
            if any(_pt_poly_dist(px, py, gl) < 240.0 for gl in mf_gallery_polylines):
                return False
            if mf_concav_hf is not None and mf_convex_hf is not None and mf_slope_hf is not None:
                if float(mf_slope_hf.sample_world(px, py)) > 21.5 or float(mf_convex_hf.sample_world(px, py)) > 16.0:
                    return False
                if float(mf_concav_hf.sample_world(px, py)) < 0.30:
                    return False
        return True

    def keep(prop: PropPlacement) -> bool:
        z = float(sampler(prop.x, prop.y))
        if water_level is not None:
            if prop.kind_id in ROCK_KINDS:
                # Allow coastal reef boulders & sea-stack rocks right down into shallow surf.
                if z < water_level - 28.0:
                    return False
            else:
                # Land trees, palms, and bushes stay strictly above the waterline.
                if z < water_level + 28.0:
                    return False
        if abyss_min_z is not None:
            if prop.kind_id in TREE_KINDS or prop.kind_id == "bush":
                # Evaluate both point-180 counterparts identically to guarantee exact symmetry.
                if not (_mf_point_sheltered(prop.x, prop.y, prop.kind_id) and _mf_point_sheltered(-prop.x, -prop.y, prop.kind_id)):
                    return False
        elif treeline_z is not None and prop.kind_id in TREE_KINDS and z > treeline_z:
            return False
        if profile.ecology == "arid_mesa":
            # Desert mesas stay open & rocky: keep only sparse deadwood and scrub.
            if prop.kind_id in TREE_KINDS and (prop.variant % 5) != 0:
                return False
            if prop.kind_id == "bush" and (prop.variant % 3) != 0:
                return False
        return True

    kept = [prop for prop in placed if keep(prop)]
    if style is TerrainStyle.MOUNTAIN_FORTRESS:
        # Remove isolated wood-tree orphans separated by shelter filtering so alpine conifers stand in cohesive groves.
        wood_trees = [p for p in kept if p.kind_id in TREE_KINDS and p.zone != "field"]
        if len(wood_trees) >= 2:
            coords = np.array([(p.x, p.y) for p in wood_trees], dtype=np.float64)
            dist = np.hypot(coords[:, None, 0] - coords[None, :, 0], coords[:, None, 1] - coords[None, :, 1])
            np.fill_diagonal(dist, np.inf)
            orphan_ids = {id(wood_trees[i]) for i in range(len(wood_trees)) if float(dist[i].min()) > 680.0}
            if orphan_ids:
                kept = [p for p in kept if id(p) not in orphan_ids]
    return kept


def vista_blockade_placements(state: ProjectState, field: HeightField) -> tuple[PropPlacement, ...]:
    """Natural staggered rockslide blocking the open vista pass just in front of the clip barrier."""

    if state.terrain_settings.style not in (TerrainStyle.CANYON, TerrainStyle.HIGHLANDS, TerrainStyle.MESA):
        return ()
    base_pts = tuple(Point2D(b.x, b.y) for b in (state.be_base, state.nf_base) if b is not None)
    openings = canyon_vista_openings(
        field.world_width_hu, field.world_height_hu, state.seed, base_points=base_pts
    )
    if not openings:
        return ()
    half_x = field.world_width_hu / 2.0
    half_y = field.world_height_hu / 2.0
    rng = _rng(int(state.seed), 163)
    rocks: list[PropPlacement] = []
    for opening in openings:
        span = opening.half_width_hu + opening.transition_hu * 0.65
        count = max(4, int(round((2.0 * span) / 420.0)))
        offsets = np.linspace(-span, span, count)
        for i, offset in enumerate(offsets):
            stagger = float((i % 2) * 140.0 + (rng.random() - 0.5) * 80.0)
            inset = VISTA_BLOCKADE_INSET_HU + stagger
            if opening.edge == "north":
                px, py = opening.center_hu + float(offset), half_y - inset
            elif opening.edge == "south":
                px, py = opening.center_hu + float(offset), -half_y + inset
            elif opening.edge == "east":
                px, py = half_x - inset, opening.center_hu + float(offset)
            else:
                px, py = -half_x + inset, opening.center_hu + float(offset)
            if abs(px) > half_x - 256.0 or abs(py) > half_y - 256.0:
                continue
            kind = "rock_large" if (i % 3 != 1) else "rock_medium"
            rocks.append(
                PropPlacement(
                    kind_id=kind,
                    variant=int(rng.integers(0, 1 << 16)),
                    x=px,
                    y=py,
                    yaw_degrees=float(rng.random() * 360.0),
                    zone="vista_blockade",
                    z_offset_hu=-30.0,
                )
            )
    return tuple(rocks)


def _clear_footprints(
    state, field, placed: list[PropPlacement], *, fp_ctx=None, preserve_unpaired: bool = False
) -> list[PropPlacement]:
    """Drop solid prop pairs standing on a measured factory/barracks rectangle of a base or plot (D-133).

    Placements normally come in (point, mirror) pairs, so both members go together and symmetry holds.
    When ``preserve_unpaired`` is True (asymmetric per-route tuning), symmetric pairs still drop
    together while unpaired placements are checked individually.
    """

    from .analysis.footprints import CLEARANCE_HU, FootprintContext

    ctx = fp_ctx if fp_ctx is not None else FootprintContext(state, field)
    kinds = _KIND_BY_ID
    rectangles = [
        (item.centre_x_hu, item.centre_y_hu, math.radians(item.angle_degrees), item.length_hu, item.width_hu)
        for item in ctx.measure().fits if item.fits
    ]

    def on_footprint(prop: PropPlacement) -> bool:
        kind = kinds[prop.kind_id]
        if not kind.collides:
            return False
        reach = kind.footprint_radius_hu + CLEARANCE_HU
        for cx, cy, a, length, width in rectangles:
            along = (prop.x - cx) * math.cos(a) + (prop.y - cy) * math.sin(a)
            across = -(prop.x - cx) * math.sin(a) + (prop.y - cy) * math.cos(a)
            if abs(along) <= length / 2.0 + reach and abs(across) <= width / 2.0 + reach:
                return True
        return False

    kept: list[PropPlacement] = []
    if not preserve_unpaired:
        for index in range(0, len(placed) - 1, 2):
            pair = placed[index:index + 2]
            if not any(on_footprint(prop) for prop in pair):
                kept.extend(pair)
        return kept

    index = 0
    total = len(placed)
    while index < total:
        a = placed[index]
        if index + 1 < total:
            b = placed[index + 1]
            if (
                a.kind_id == b.kind_id
                and abs(float(a.x) + float(b.x)) < 1e-2
                and abs(float(a.y) + float(b.y)) < 1e-2
            ):
                if not (on_footprint(a) or on_footprint(b)):
                    kept.append(a)
                    kept.append(b)
                index += 2
                continue
        if not on_footprint(a):
            kept.append(a)
        index += 1
    return kept


def _bowl_cover(state, field, placed, free, claim, rng, *, fp_ctx=None, slope=None, base_seed: int | None = None) -> None:
    """Up to ``BOWL_GROUPS_PER_BASE`` point-symmetric cover groups per base bowl (D-133); see the constants."""

    from .analysis.footprints import FootprintContext

    eff_seed = int(state.seed) if base_seed is None else int(base_seed)
    ctx = fp_ctx if fp_ctx is not None else FootprintContext(state, field)
    kinds = _KIND_BY_ID

    initial_obstacles = tuple(
        (p.x, p.y, kinds[p.kind_id].footprint_radius_hu)
        for p in placed
        if kinds[p.kind_id].collides
    )
    bowl_session = ctx.with_obstacles(initial_obstacles, bases_only=True)
    report = bowl_session.measure()
    if not report.all_fit:
        return  # nothing to protect reliably; never add cover then
    segments = [(a, b) for line in ctx._lines for a, b in zip(line, line[1:])]
    track_half = max(float(state.terrain_settings.route_track_width_hu), 384.0) / 2.0
    keep: list[tuple[float, float, float, float, float]] = []  # rotated rectangles (cx, cy, angle, length, width)
    for item in report.fits:
        if not item.fits or not item.anchor.startswith("base-"):
            continue
        keep.append((item.centre_x_hu, item.centre_y_hu, item.angle_degrees,
                     item.length_hu + 2.0 * BOWL_KEEP_CLEAR_HU, item.width_hu + 2.0 * BOWL_KEEP_CLEAR_HU))
        if item.building == "vehicle_factory" and segments:
            best = None
            for (ax, ay), (bx, by) in segments:
                dx, dy = bx - ax, by - ay
                length_sq = dx * dx + dy * dy or 1.0
                t = max(0.0, min(1.0, ((item.centre_x_hu - ax) * dx + (item.centre_y_hu - ay) * dy) / length_sq))
                px, py = ax + t * dx, ay + t * dy
                d = math.hypot(px - item.centre_x_hu, py - item.centre_y_hu)
                if best is None or d < best[0]:
                    best = (d, px, py)
            d, px, py = best
            keep.append(((item.centre_x_hu + px) / 2.0, (item.centre_y_hu + py) / 2.0,
                         math.degrees(math.atan2(py - item.centre_y_hu, px - item.centre_x_hu)),
                         d + 2.0 * BOWL_KEEP_CLEAR_HU, 384.0 + 2.0 * BOWL_KEEP_CLEAR_HU))
    if slope is None:
        slope = _slope_degrees(field)

    def clear(x: float, y: float) -> bool:
        if abs(x) > field.world_width_hu / 2.0 - 256.0 or abs(y) > field.world_height_hu / 2.0 - 256.0:
            return False
        col = int(round((x + field.world_width_hu / 2.0) / field.world_width_hu * (field.grid_width - 1)))
        row = int(round((y + field.world_height_hu / 2.0) / field.world_height_hu * (field.grid_height - 1)))
        if slope[row, col] > BOWL_MAX_SLOPE_DEGREES:
            return False
        reach = BOWL_GROUP_RADIUS_HU
        for plot in state.build_plots:
            if math.hypot(x - plot.x, y - plot.y) < float(plot.radius_hu) + reach:
                return False
        for res in state.resources:
            res_r = float(res.radius_hu) if res.radius_hu is not None else float(
                state.terrain_settings.resource_pad_radius_hu or 0.0
            )
            if res_r > 0.0 and math.hypot(x - res.x, y - res.y) < res_r + reach:
                return False
        for cx, cy, angle, length, width in keep:
            a = math.radians(angle)
            along = (x - cx) * math.cos(a) + (y - cy) * math.sin(a)
            across = -(x - cx) * math.sin(a) + (y - cy) * math.cos(a)
            if abs(along) <= length / 2.0 + reach and abs(across) <= width / 2.0 + reach:
                return False
        for (ax, ay), (bx, by) in segments:
            dx, dy = bx - ax, by - ay
            length_sq = dx * dx + dy * dy or 1.0
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / length_sq))
            if math.hypot(x - ax - t * dx, y - ay - t * dy) < track_half + 256.0 + reach:
                return False
        return True

    base = state.be_base
    if base is None:
        return
    candidates = []
    for radius in BOWL_RING_RADII_HU:
        for step in range(24):
            angle = math.radians(step * 15.0)
            x, y = base.x + radius * math.cos(angle), base.y + radius * math.sin(angle)
            if clear(x, y) and clear(-x, -y):
                candidates.append((x, y))
    chosen: list[tuple[float, float]] = []
    cand_order = sorted(
        range(len(candidates)),
        key=lambda i: (
            spatial_site_seed(eff_seed, 701, int(round(candidates[i][0])), int(round(candidates[i][1]))),
            i,
        ),
    )
    for index in cand_order:
        if len(chosen) >= BOWL_GROUPS_PER_BASE or len(placed) + 2 * BOWL_GROUP_SIZE > MAX_PROPS:
            break
        x, y = candidates[index]
        if any(math.hypot(x - ox, y - oy) < BOWL_MIN_GROUP_GAP_HU for ox, oy in chosen):
            continue
        cand_rng = spatial_site_rng(eff_seed, 702, int(round(x)), int(round(y)))
        group: list[PropPlacement] = []
        for member in range(BOWL_GROUP_SIZE):
            kind = kinds[BOWL_KINDS[member % len(BOWL_KINDS)]]
            mx = x + (cand_rng.random() * 2.0 - 1.0) * BOWL_GROUP_RADIUS_HU
            my = y + (cand_rng.random() * 2.0 - 1.0) * BOWL_GROUP_RADIUS_HU
            radius = 0.5 * kind.footprint_radius_hu
            if not (free(mx, my, radius, kind.collides, kind.kind_id) and free(-mx, -my, radius, kind.collides, kind.kind_id)):
                continue
            yaw = float(cand_rng.random() * 360.0)
            variant = int(cand_rng.integers(0, 1 << 16))
            group.append(PropPlacement(kind.kind_id, variant, mx, my, yaw, "bowl"))
            group.append(PropPlacement(kind.kind_id, variant, -mx, -my, (yaw + 180.0) % 360.0, "bowl"))
        if not group:
            continue
        group_obstacles = tuple(
            (item.x, item.y, kinds[item.kind_id].footprint_radius_hu)
            for item in group
            if kinds[item.kind_id].collides
        )
        trial_session = bowl_session.with_added_obstacles(group_obstacles)
        if not trial_session.all_fit():
            continue
        placed.extend(group)
        bowl_session = trial_session
        for item in group:
            claim(item.x, item.y, 0.5 * kinds[item.kind_id].footprint_radius_hu, item.kind_id)
        chosen.append((x, y))

