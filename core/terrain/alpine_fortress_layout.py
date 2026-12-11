"""180-degree symmetric 5-chamber summit complex planner & precision architectural terrain fitting
for ``Mountain Fortress`` (``AP-HighEnd 4``).

Replaces the circular O-ring layout with a figure-8 **5-Chamber Summit Complex (3 Lanes + 2 Cross-Cuts)**:
1. **BE & NF Sheltered Base Kettles** (``Z = +680 HU``, open-sky Commander sightlines).
2. **Central Summit Citadel** (center ``(0, 0)``, ``Z = +960 HU``): blasted-open fortress courtyard
   between the staggered **North Arête** and **South Arête**, 100 % open to the sky for the Commander,
   with 2 contested central Resource Nodes, ``+180..+192 HU`` infantry ledges, 2 Citadel Bunker Hangar
   pockets, and 2 diagonal rock-notch **Cross-Connectors (Fels-Scharten)** into both outer lanes.
3. **Abyss Viaduct & Avalanche Gallery Cornice Lane** (NW & SE outer cliffs, ``Z = +920 HU``):
   sheer calibrated **Viaduct Abyss Gorge** (``Z <= -780 HU`` under the ``1024 HU`` bridge arch with
   ``<= 1 HU`` flush bridgeheads & ``<= 12 deg`` approach grades), flush ``768 x 480 HU`` Avalanche
   Gallery corridors (``-Y`` embedded in cliff, ``+Y`` open pillars over the cloud abyss), and
   ``512 HU`` tiled outer abyss parapet rims.
4. **Glacier Forest Valleys** (NE & SW sheltered high valleys, ``Z = +720 HU``): lush sheltered basins
   for 200-300 dark conifers + glacial boulders, Outpost Resource Nodes, and 2 Forest Bunker Hangars.

Pure Core + NumPy (zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from ..layout import Base, EndpointKind, Faction, Point2D, Resource, Route, RouteEndpoint, RouteType, SymmetryMode
from ..project_state import ProjectState
from ..terrain_settings import TerrainSettings, TerrainStyle, WallShape
from .alpine_geology import apply_terrain_symmetry, pyramidal_horn_massif
from .primitives import smoothstep

# Canonical 5-chamber elevation tiers (HU)
FORTRESS_VALLEY_Z_HU: float = 680.0
FORTRESS_FOREST_Z_HU: float = 720.0
FORTRESS_CORNICE_Z_HU: float = 920.0
FORTRESS_CITADEL_Z_HU: float = 960.0
FORTRESS_ABYSS_Z_HU: float = -1180.0
FORTRESS_GALLERY_ELEVATION_HU: float = 192.0  # Strictly within +160..+220 HU above cornice/citadel floor
FORTRESS_GALLERY_WIDTH_HU: float = 384.0
FORTRESS_PASS_MIN_FLOOR_WIDTH_HU: float = 1024.0
FORTRESS_PASS_MAX_SLOPE_DEG: float = 15.0
FORTRESS_DEFAULT_COVER_DENSITY: float = 0.78

# Asset IDs of the 4-piece AP-HighEnd 3 Alpine Brutalism Fortress Pack
ASSET_VIADUCT_BRIDGE: str = "alpine_viaduct_bridge_01"
ASSET_AVALANCHE_GALLERY: str = "alpine_avalanche_gallery_01"
ASSET_BUNKER_HANGAR: str = "alpine_bunker_hangar_01"
ASSET_ROAD_PARAPET: str = "alpine_road_parapet_01"
FORTRESS_PACK_ASSET_IDS: tuple[str, ...] = (
    ASSET_VIADUCT_BRIDGE,
    ASSET_AVALANCHE_GALLERY,
    ASSET_BUNKER_HANGAR,
    ASSET_ROAD_PARAPET,
)


@dataclass(frozen=True)
class AlpineFortressStructureSlot:
    """One precision-aligned architectural placement in the 5-chamber summit complex."""

    slot_id: str
    asset_id: str
    x: float
    y: float
    z_hu: float
    yaw_degrees: float
    role: str  # "viaduct" | "gallery" | "hangar" | "parapet"
    chamber: str  # "north_cornice" | "south_cornice" | "central_citadel" | "forest_ne" | "forest_sw"


@dataclass(frozen=True)
class AlpineFortressPocketSlot:
    """One pre-carved flat U-cliff pocket / hangar / casemate slot in ``Mountain Fortress``."""

    slot_id: str
    x: float
    y: float
    yaw_degrees: float
    width_hu: float
    depth_hu: float
    floor_z_hu: float


@dataclass(frozen=True)
class AlpineFortressComplexPlan:
    """Full deterministic geometry plan for the 5-chamber ``Mountain Fortress`` complex."""

    axis_cos: float
    axis_sin: float
    span_u_hu: float
    span_v_hu: float
    pass_floor_width_hu: float
    pass_saddle_z_hu: float
    citadel_z_hu: float
    forest_z_hu: float
    gallery_offset_hu: float
    north_pass_points: tuple[Point2D, ...]
    south_pass_points: tuple[Point2D, ...]
    center_pass_points: tuple[Point2D, ...]
    cross_north_points: tuple[Point2D, ...]
    cross_south_points: tuple[Point2D, ...]
    north_gallery_points: tuple[Point2D, ...]
    south_gallery_points: tuple[Point2D, ...]
    pocket_slots: tuple[AlpineFortressPocketSlot, ...]
    structure_slots: tuple[AlpineFortressStructureSlot, ...]
    forest_valleys_uv: tuple[tuple[float, float, float, float], ...]  # (cu, cv, ru, rv)
    default_resources_xy: tuple[tuple[str, float, float, float], ...]  # (id, x, y, radius_hu)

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

    @property
    def all_road_polylines(self) -> tuple[tuple[Point2D, ...], ...]:
        return (
            self.north_pass_points,
            self.south_pass_points,
            self.center_pass_points,
            self.cross_north_points,
            self.cross_south_points,
        )


def uv_to_world(u: float, v: float, cos_a: float, sin_a: float) -> Point2D:
    return Point2D(u * cos_a - v * sin_a, u * sin_a + v * cos_a)


def resolve_fortress_axis(
    world_width_hu: float,
    world_height_hu: float,
    base_points: tuple[Point2D, ...],
) -> tuple[float, float, float, float]:
    """Resolve BE->NF unit axis ``(cos_a, sin_a)`` and aligned extents ``(span_u, span_v)``."""

    if len(base_points) >= 2:
        dx = float(base_points[1].x) - float(base_points[0].x)
        dy = float(base_points[1].y) - float(base_points[0].y)
        dist = math.hypot(dx, dy)
        if dist >= 1024.0:
            cos_a, sin_a = dx / dist, dy / dist
            if abs(cos_a) > 0.25 and abs(sin_a) > 0.25:
                eff = max(min(float(world_width_hu), float(world_height_hu)), 8192.0)
                return cos_a, sin_a, eff, eff
            span_u = abs(world_width_hu * cos_a) + abs(world_height_hu * sin_a)
            span_v = abs(world_width_hu * sin_a) + abs(world_height_hu * cos_a)
            return cos_a, sin_a, max(span_u, 8192.0), max(span_v, 8192.0)
    return 1.0, 0.0, float(world_width_hu), float(world_height_hu)


def _snap_edge_aligned(raw: float, edge_offset: float, cell_hu: float) -> float:
    """Snap coordinate so ``val + edge_offset`` lies on an exact ``cell_hu`` grid line."""

    if cell_hu <= 1e-6:
        return raw
    target = raw + edge_offset
    snapped = round(target / cell_hu) * cell_hu
    return snapped - edge_offset


def plan_alpine_fortress_complex(
    world_width_hu: float,
    world_height_hu: float,
    *,
    base_points: tuple[Point2D, ...] = (),
    relief_scale_hu: float = 1920.0,
) -> AlpineFortressComplexPlan:
    """Deterministically plan the 180-degree symmetric 5-chamber summit complex & all 4-piece slots."""

    cos_a, sin_a, span_u, span_v = resolve_fortress_axis(world_width_hu, world_height_hu, base_points)
    axis_deg = math.degrees(math.atan2(sin_a, cos_a)) % 360.0
    half_u = span_u * 0.5
    half_v = span_v * 0.5
    scale = min(half_u, half_v) / 12288.0  # 1.0 on 24576 HU, 0.6667 on 16384 HU
    cell_u = span_u / 256.0
    cell_v = span_v / 256.0
    large_map = min(span_u, span_v) >= 20000.0

    pass_floor_w = max(FORTRESS_PASS_MIN_FLOOR_WIDTH_HU, min(1280.0, span_v * 0.048))
    cornice_z = FORTRESS_CORNICE_Z_HU
    citadel_z = FORTRESS_CITADEL_Z_HU
    forest_z = FORTRESS_FOREST_Z_HU

    # Align cornice centerline so Y_local = -264 HU (6 HU inside the gallery's solid concrete retaining
    # wall [-336..-258]) lands cleanly on a 257x257 grid row on both 24k (cell=96) and 16k (cell=64) maps!
    # Guarantees 0 HU terrain poke-through on the inner retaining wall (Y=-258) AND seamless rock behind -336.
    v_cornice_raw = 6480.0 * scale
    v_cornice = _snap_edge_aligned(v_cornice_raw, -264.0, cell_v)
    v_parapet = v_cornice + 256.0  # Flush with outer northern edge of 512 HU roadway

    # Fixed-span architectural placement along the straight level cornice section (exact 0.0 HU joints):
    # On 24576 HU:
    #   Parapets West: [-5376..-4864], [-4864..-4352]
    #   Viaduct 1:     center u=-3840 (span [-4352..-3328])
    #   Parapets Mid:  [-3328..-2816], [-2816..-2304]
    #   Gallery 1A/1B: centers u=-1920, -1152 (span [-2304..-768])
    #   Parapet East:  [-768..-256]
    if large_map:
        u_viaduct = _snap_edge_aligned(-3840.0 * scale, 0.0, cell_u)
        u_gal_a = u_viaduct + 512.0 + 1024.0 + 384.0  # 2x512 HU parapets between viaduct and gallery
        u_gal_b = u_gal_a + 768.0
        gal_u_list = (u_gal_a, u_gal_b)
        parapet_u_list = (
            u_viaduct - 512.0 - 768.0,
            u_viaduct - 512.0 - 256.0,
            u_viaduct + 512.0 + 256.0,
            u_viaduct + 512.0 + 768.0,
            u_gal_b + 384.0 + 256.0,
        )
        cornice_start_u = u_viaduct - 512.0 - 1152.0
        cornice_end_u = u_gal_b + 384.0 + 768.0
    else:
        # Compact 16k map: 1x Viaduct + 1x512 Parapet + 1x Gallery per flank (exact fixed asset spans!).
        u_viaduct = _snap_edge_aligned(-2496.0 * scale / 0.6666667, 0.0, cell_u)
        u_gal_a = u_viaduct + 512.0 + 512.0 + 384.0
        gal_u_list = (u_gal_a,)
        parapet_u_list = (
            u_viaduct - 512.0 - 256.0,
            u_viaduct + 512.0 + 256.0,
        )
        cornice_start_u = u_viaduct - 512.0 - 640.0
        cornice_end_u = u_gal_a + 384.0 + 512.0

    # Hangar coordinates (exact grid alignment on rear wall X_local=-160 HU so interior 300x420 HU is 0.0 HU flat!):
    # Citadel Hangar North: yaw=270 (portal +X_local faces South -V into Citadel; rear -X_local faces North +V into North Arête)
    cit_h_u = round((-960.0 * scale) / max(cell_u, 1.0)) * cell_u
    cit_h_v = _snap_edge_aligned(max(1664.0 * scale, 1344.0), 160.0, cell_v)
    # Forest Hangar NE: yaw=270 (portal faces South -V into NE Glacier Forest Outpost; rear digs North +V into NE Ridge)
    for_h_u = round((4224.0 * scale) / max(cell_u, 1.0)) * cell_u
    for_h_v = _snap_edge_aligned(max(6176.0 * scale, v_cornice - 384.0), 160.0, cell_v)

    # Assemble all 180-degree symmetric architectural structure slots:
    structures: list[AlpineFortressStructureSlot] = []

    def _add_pair(
        base_id_n: str,
        base_id_s: str,
        asset_id: str,
        su: float,
        sv: float,
        sz: float,
        local_yaw_deg: float,
        role: str,
        ch_n: str,
        ch_s: str,
    ) -> None:
        pn = uv_to_world(su, sv, cos_a, sin_a)
        ps = uv_to_world(-su, -sv, cos_a, sin_a)
        yn = (axis_deg + local_yaw_deg) % 360.0
        ys = (yn + 180.0) % 360.0
        structures.append(
            AlpineFortressStructureSlot(base_id_n, asset_id, round(pn.x, 2), round(pn.y, 2), round(sz, 2), round(yn, 2), role, ch_n)
        )
        structures.append(
            AlpineFortressStructureSlot(base_id_s, asset_id, round(ps.x, 2), round(ps.y, 2), round(sz, 2), round(ys, 2), role, ch_s)
        )

    # 1. 2x Viaduct Bridges over symmetric deep abyss gorges
    _add_pair(
        "viaduct_north", "viaduct_south", ASSET_VIADUCT_BRIDGE,
        u_viaduct, v_cornice, cornice_z, 0.0, "viaduct", "north_cornice", "south_cornice",
    )
    # 2. 2x2 (or 2x1 on 16k) Avalanche Galleries hugging the North & South Arête cliffs
    for idx_g, ug in enumerate(gal_u_list):
        tag = chr(ord("a") + idx_g)
        _add_pair(
            f"gallery_north_{tag}", f"gallery_south_{tag}", ASSET_AVALANCHE_GALLERY,
            ug, v_cornice, cornice_z, 0.0, "gallery", "north_cornice", "south_cornice",
        )
    # 3. 4x Bunker Hangars (2 in Central Summit Citadel + 2 in Glacier Forest Valleys)
    _add_pair(
        "hangar_citadel_north", "hangar_citadel_south", ASSET_BUNKER_HANGAR,
        cit_h_u, cit_h_v, citadel_z, 270.0, "hangar", "central_citadel", "central_citadel",
    )
    _add_pair(
        "hangar_forest_ne", "hangar_forest_sw", ASSET_BUNKER_HANGAR,
        for_h_u, for_h_v, forest_z, 270.0, "hangar", "forest_ne", "forest_sw",
    )
    # 4. Tiled Road Parapets (512 HU pitch) lining exposed outer abyss edges
    for idx_p, up in enumerate(parapet_u_list):
        _add_pair(
            f"parapet_north_{idx_p + 1}", f"parapet_south_{idx_p + 1}", ASSET_ROAD_PARAPET,
            up, v_parapet, cornice_z, 0.0, "parapet", "north_cornice", "south_cornice",
        )

    # 3 Lanes + 2 Cross-Connectors (exact BE<->NF 180-degree symmetry)
    be_u = -0.72 * half_u
    nf_u = 0.72 * half_u
    if len(base_points) >= 2:
        be_u = base_points[0].x * cos_a + base_points[0].y * sin_a
        nf_u = base_points[1].x * cos_a + base_points[1].y * sin_a

    # Lane 1: North Outer Pass (BE -> NW Viaduct/Gallery Cornice -> NE Glacier Forest Valley -> NF)
    north_uv: list[tuple[float, float]] = [
        (be_u, 0.0),
        (be_u * 0.89, v_cornice * 0.48),
        (min(cornice_start_u - 720.0 * scale, be_u * 0.72), v_cornice * 0.92),
        (cornice_start_u, v_cornice),
        (u_viaduct - 512.0, v_cornice),
        (u_viaduct + 512.0, v_cornice),
        (gal_u_list[0] - 384.0, v_cornice),
        (gal_u_list[-1] + 384.0, v_cornice),
        (cornice_end_u, v_cornice),
        (max(cornice_end_u + 1500.0 * scale, 1850.0 * scale), v_cornice * 0.88),
        (for_h_u, for_h_v - 1340.0 * scale),
        (nf_u * 0.76, v_cornice * 0.52),
        (nf_u, 0.0),
    ]
    # Lane 3: South Outer Pass (exact 180-degree mirror of Lane 1!)
    south_uv: list[tuple[float, float]] = [(-su, -sv) for su, sv in reversed(north_uv)]

    # Lane 2: Central Summit Citadel S-Pass (BE -> West Gate -> Central Citadel -> East Gate -> NF)
    center_uv: list[tuple[float, float]] = [
        (be_u, 0.0),
        (-5400.0 * scale, -880.0 * scale),
        (-2800.0 * scale, -640.0 * scale),
        (-1100.0 * scale, -180.0 * scale),
        (0.0, 0.0),
        (1100.0 * scale, 180.0 * scale),
        (2800.0 * scale, 640.0 * scale),
        (5400.0 * scale, 880.0 * scale),
        (nf_u, 0.0),
    ]

    # 2 Diagonal Rock-Notch Cross-Connectors (Fels-Scharten) linking Citadel <-> North/South Lanes
    cross_n_end_u = max(cornice_end_u + 1250.0 * scale, 1700.0 * scale)
    cross_n_end_v = v_cornice * 0.89
    cross_north_uv: list[tuple[float, float]] = [
        (0.0, 0.0),
        (1120.0 * scale, 1080.0 * scale),
        (1920.0 * scale, 3360.0 * scale),
        (cross_n_end_u, cross_n_end_v),
    ]
    cross_south_uv: list[tuple[float, float]] = [(-su, -sv) for su, sv in cross_north_uv]

    # Elevated +192 HU infantry cliff ledges framing the Citadel & North/South Arête flanks
    gal_u_mid = 0.5 * (gal_u_list[0] + gal_u_list[-1])
    north_gal_uv: list[tuple[float, float]] = [
        (-2600.0 * scale, 1980.0 * scale),
        (-1400.0 * scale, 2240.0 * scale),
        (0.0, 2120.0 * scale),
        (960.0 * scale, 2860.0 * scale),
        (gal_u_mid, v_cornice - 1180.0 * scale),
    ]
    south_gal_uv: list[tuple[float, float]] = [(-su, -sv) for su, sv in reversed(north_gal_uv)]

    def _pts(uvs: Sequence[tuple[float, float]]) -> tuple[Point2D, ...]:
        return tuple(uv_to_world(su, sv, cos_a, sin_a) for su, sv in uvs)

    # 6 Pre-carved flat pockets (preserving exact slot_id names for backwards compatibility!):
    # - 4 main bunker hangar pockets + 2 Citadel-Gate casemate pockets backed into the Arête feet.
    cas_u = round((2880.0 * scale) / max(cell_u, 1.0)) * cell_u
    cas_v = _snap_edge_aligned(max(2016.0 * scale, 1344.0), 160.0, cell_v)
    cas_z = 880.0
    pocket_specs = (
        ("pocket_be_north", cit_h_u, cit_h_v, (axis_deg + 270.0) % 360.0, 640.0, 400.0, citadel_z),
        ("pocket_nf_south", -cit_h_u, -cit_h_v, (axis_deg + 90.0) % 360.0, 640.0, 400.0, citadel_z),
        ("pocket_nf_north", for_h_u, for_h_v, (axis_deg + 270.0) % 360.0, 640.0, 400.0, forest_z),
        ("pocket_be_south", -for_h_u, -for_h_v, (axis_deg + 90.0) % 360.0, 640.0, 400.0, forest_z),
        ("casemate_be_center", -cas_u, cas_v, (axis_deg + 270.0) % 360.0, 640.0, 384.0, cas_z),
        ("casemate_nf_center", cas_u, -cas_v, (axis_deg + 90.0) % 360.0, 640.0, 384.0, cas_z),
    )
    pockets: list[AlpineFortressPocketSlot] = []
    for sid, su, sv, syaw, sw, sd, sz in pocket_specs:
        pt = uv_to_world(su, sv, cos_a, sin_a)
        pockets.append(
            AlpineFortressPocketSlot(
                slot_id=sid,
                x=round(pt.x, 2),
                y=round(pt.y, 2),
                yaw_degrees=round(syaw, 2),
                width_hu=sw,
                depth_hu=sd,
                floor_z_hu=round(sz, 2),
            )
        )

    # Sheltered Glacier Forest Valley ellipses (NE & SW) for dense 200-300 conifer forests
    forest_valleys_uv = (
        (4600.0 * scale, 4150.0 * scale, 2650.0 * scale, 1950.0 * scale),
        (-4600.0 * scale, -4150.0 * scale, 2650.0 * scale, 1950.0 * scale),
    )

    # 4 symmetric default Resource Nodes: 2 contested in Central Summit Citadel + 2 in Glacier Forest Outposts
    res_specs_uv = (
        ("res_be_forest", -5376.0 * scale, -3968.0 * scale, 512.0),
        ("res_nf_forest", 5376.0 * scale, 3968.0 * scale, 512.0),
        ("res_citadel_be", -960.0 * scale, -448.0 * scale, 512.0),
        ("res_citadel_nf", 960.0 * scale, 448.0 * scale, 512.0),
    )
    default_resources_xy: list[tuple[str, float, float, float]] = []
    for rid, ru, rv, rrad in res_specs_uv:
        rp = uv_to_world(ru, rv, cos_a, sin_a)
        default_resources_xy.append((rid, round(rp.x, 2), round(rp.y, 2), rrad))

    del relief_scale_hu
    return AlpineFortressComplexPlan(
        axis_cos=cos_a,
        axis_sin=sin_a,
        span_u_hu=span_u,
        span_v_hu=span_v,
        pass_floor_width_hu=pass_floor_w,
        pass_saddle_z_hu=cornice_z,
        citadel_z_hu=citadel_z,
        forest_z_hu=forest_z,
        gallery_offset_hu=FORTRESS_GALLERY_ELEVATION_HU,
        north_pass_points=_pts(north_uv),
        south_pass_points=_pts(south_uv),
        center_pass_points=_pts(center_uv),
        cross_north_points=_pts(cross_north_uv),
        cross_south_points=_pts(cross_south_uv),
        north_gallery_points=_pts(north_gal_uv),
        south_gallery_points=_pts(south_gal_uv),
        pocket_slots=tuple(pockets),
        structure_slots=tuple(structures),
        forest_valleys_uv=forest_valleys_uv,
        default_resources_xy=tuple(default_resources_xy),
    )


def build_mountain_fortress_default_routes(
    world_width_hu: float,
    world_height_hu: float,
    *,
    base_points: tuple[Point2D, ...] = (),
    relief_scale_hu: float = 1920.0,
) -> tuple[Route, ...]:
    """Return 5 deterministic 180-degree symmetric default routes (3 Lanes + 2 Cross-Cuts)."""

    plan = plan_alpine_fortress_complex(
        world_width_hu, world_height_hu, base_points=base_points, relief_scale_hu=relief_scale_hu
    )
    be_ep = RouteEndpoint(EndpointKind.BASE, Faction.BE.value)
    nf_ep = RouteEndpoint(EndpointKind.BASE, Faction.NF.value)
    return (
        Route(
            route_id="route_north_pass",
            route_type=RouteType.MAIN,
            points=plan.north_pass_points,
            width_hu=896.0,
            start_endpoint=be_ep,
            end_endpoint=nf_ep,
        ),
        Route(
            route_id="route_south_pass",
            route_type=RouteType.MAIN,
            points=plan.south_pass_points,
            width_hu=896.0,
            start_endpoint=be_ep,
            end_endpoint=nf_ep,
        ),
        Route(
            route_id="route_center_citadel",
            route_type=RouteType.MAIN,
            points=plan.center_pass_points,
            width_hu=896.0,
            start_endpoint=be_ep,
            end_endpoint=nf_ep,
        ),
        Route(
            route_id="route_cross_north",
            route_type=RouteType.SIDE,
            points=plan.cross_north_points,
            width_hu=640.0,
        ),
        Route(
            route_id="route_cross_south",
            route_type=RouteType.SIDE,
            points=plan.cross_south_points,
            width_hu=640.0,
        ),
    )


def build_mountain_fortress_default_state(
    *,
    seed: int = 77,
    width_hu: float = 24576.0,
    height_hu: float = 24576.0,
    symmetry_mode: SymmetryMode = SymmetryMode.POINT_180,
    map_name: str | None = None,
    cover_density: float = FORTRESS_DEFAULT_COVER_DENSITY,
) -> ProjectState:
    """Build a canonical 5-chamber ``Mountain Fortress`` ProjectState with routes, resources & conifer density."""

    w, h = float(width_hu), float(height_hu)
    base_r = min(2048.0, min(w, h) * 0.095)
    base_x = w * (0.36 if min(w, h) >= 20000.0 else 0.31)
    be = Base(Faction.BE, -base_x, 0.0, radius_hu=base_r)
    nf = Base(Faction.NF, base_x, 0.0, radius_hu=base_r)
    base_pts = (Point2D(be.x, be.y), Point2D(nf.x, nf.y))
    plan = plan_alpine_fortress_complex(w, h, base_points=base_pts, relief_scale_hu=1920.0)
    resources = tuple(Resource(rid, rx, ry, radius_hu=rrad) for rid, rx, ry, rrad in plan.default_resources_xy)
    routes = build_mountain_fortress_default_routes(w, h, base_points=base_pts, relief_scale_hu=1920.0)
    ts = TerrainSettings(
        style=TerrainStyle.MOUNTAIN_FORTRESS,
        wall_shape=WallShape.CLIFF,
        terrain_height_hu=1920.0,
        wall_roughness_hu=384.0,
        wall_erosion_hu=240.0,
        wall_terrace_hu=224.0,
        edge_ridge_hu=760.0,
        floor_hills_hu=90.0,
        floor_relief_hu=180.0,
        floor_relief_wavelength_hu=4096.0,
        smoothing_sigma_hu=96.0,
        base_pad_radius_hu=base_r,
        resource_pad_radius_hu=512.0,
        ground_patch_strength=0.0,
        cover_density=float(cover_density),
        tree_amount=1.4,
        rock_amount=1.1,
        bush_amount=0.8,
        field_tree_amount=0.35,
    )
    return ProjectState(
        map_name=map_name or f"emp_mountain_fortress_s{int(seed)}",
        seed=int(seed),
        map_width_hu=w,
        map_height_hu=h,
        be_base=be,
        nf_base=nf,
        resources=resources,
        routes=routes,
        symmetry_mode=symmetry_mode,
        terrain_settings=ts,
        export_disp_power=3,
    )


def sample_five_chamber_target_z(
    x: float,
    y: float,
    plan: AlpineFortressComplexPlan,
) -> float:
    """Resolve the natural elevation tier for a pad/resource at ``(x, y)`` in the 5-chamber complex."""

    u = float(x) * plan.axis_cos + float(y) * plan.axis_sin
    v = -float(x) * plan.axis_sin + float(y) * plan.axis_cos
    half_u = max(plan.span_u_hu * 0.5, 1.0)
    half_v = max(plan.span_v_hu * 0.5, 1.0)
    scale = min(half_u, half_v) / 12288.0

    # 1. Central Summit Citadel courtyard (open sky at Z=960 HU)
    if math.hypot(u / max(2400.0 * scale, 1200.0), v / max(1750.0 * scale, 950.0)) <= 1.0:
        return plan.citadel_z_hu

    # 2. Sheltered Glacier Forest Valleys (NE & SW at Z=720 HU)
    for cu, cv, ru, rv in plan.forest_valleys_uv:
        if math.hypot((u - cu) / max(ru, 800.0), (v - cv) / max(rv, 800.0)) <= 1.05:
            return plan.forest_z_hu

    # 3. High NW & SE Viaduct/Gallery Cornices (Z=920 HU)
    if (u < 1200.0 * scale and v > 3600.0 * scale) or (u > -1200.0 * scale and v < -3600.0 * scale):
        return plan.pass_saddle_z_hu

    # 4. Base kettles (Z=680 HU)
    if abs(u) >= 0.52 * half_u and abs(v) <= 0.30 * half_v:
        return FORTRESS_VALLEY_Z_HU

    # Smooth intermediate fallback
    return plan.forest_z_hu + 0.5 * (plan.pass_saddle_z_hu - plan.forest_z_hu)


def build_five_chamber_floor_and_aretes(
    u: np.ndarray,
    v: np.ndarray,
    u_peak_warp: np.ndarray,
    v_peak_warp: np.ndarray,
    plan: AlpineFortressComplexPlan,
    *,
    broad_fbm: np.ndarray,
    ridged_spine: np.ndarray,
    fine_crags: np.ndarray,
    tectonic_crag: np.ndarray,
    relief_scale: float,
    symmetry: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(chamber_floor_z, arete_boost_hu, arete_env, forest_mask)`` for the 5-chamber complex.

    Splits the old O-ring monolith into:
    - **North Arête** & **South Arête**: razor-sharp staggered alpine main peaks with concave
      glacial cirque faces (``profile_power = 1.54..1.68``, zero round muffin domes) producing massive
      buried ``4x4`` VVIS blocker cores between all 3 lanes.
    - **Central Summit Citadel**: open-sky courtyard between the two Arêtes at ``Z = +960 HU``.
    - **NE & SW Forest-Rim Flanking Ridges** + **East/West Citadel Cross-Notch Buttresses**.
    - **NE & SW Glacier Forest Valleys** at ``Z = +720 HU``.
    """

    half_u = max(plan.span_u_hu * 0.5, 4096.0)
    half_v = max(plan.span_v_hu * 0.5, 4096.0)
    scale = min(half_u, half_v) / 12288.0

    # 1. Smooth 5-chamber floor elevation surface
    d_citadel = np.hypot(u / max(2350.0 * scale, 1200.0), v / max(1750.0 * scale, 960.0))
    citadel_w = 1.0 - smoothstep((d_citadel - 0.80) / 0.45)

    forest_mask = np.zeros_like(u, dtype=np.float64)
    for cu, cv, ru, rv in plan.forest_valleys_uv:
        df = np.hypot((u - cu) / max(ru, 900.0), (v - cv) / max(rv, 800.0))
        forest_mask = np.maximum(forest_mask, 1.0 - smoothstep((df - 0.72) / 0.42))

    # Cornice elevation shelf on NW (u < 600, v > 4200) and SE (u > -600, v < -4200)
    nw_cornice_w = smoothstep((v - 4200.0 * scale) / (1500.0 * scale)) * (1.0 - smoothstep((u - 300.0 * scale) / (2100.0 * scale)))
    se_cornice_w = smoothstep((-v - 4200.0 * scale) / (1500.0 * scale)) * (1.0 - smoothstep((-u - 300.0 * scale) / (2100.0 * scale)))
    cornice_w = np.clip(np.maximum(nw_cornice_w, se_cornice_w), 0.0, 1.0)

    # Base kettles around u = ±0.72 * half_u, v = 0
    au = np.abs(u) / half_u
    av = np.abs(v) / half_v
    kettle_w = 1.0 - smoothstep((np.hypot((au - 0.72) / 0.22, av / 0.24) - 0.65) / 0.38)

    floor_z = np.full_like(u, FORTRESS_VALLEY_Z_HU, dtype=np.float64)
    floor_z = floor_z * (1.0 - forest_mask) + plan.forest_z_hu * forest_mask
    floor_z = floor_z * (1.0 - cornice_w) + plan.pass_saddle_z_hu * cornice_w
    floor_z = floor_z * (1.0 - citadel_w) + plan.citadel_z_hu * citadel_w
    floor_z = floor_z * (1.0 - kettle_w) + FORTRESS_VALLEY_Z_HU * kettle_w
    micro = ((broad_fbm - 0.5) * 28.0 + (ridged_spine - 0.48) * 16.0) * (1.0 - np.maximum(kettle_w, citadel_w) * 0.85)
    floor_z = apply_terrain_symmetry(floor_z + micro, symmetry)

    # 2. Staggered Twin Alpine Main Arêtes (North Arête & South Arête) — Natural Matterhorn Cirques (zero needle spikes!)
    # Placed strictly between the Central Citadel (|v|<=1550) and the Outer Avalanche Galleries (|v|>=6240):
    na_main = pyramidal_horn_massif(
        u_peak_warp, v_peak_warp, -1550.0 * scale, 4120.0 * scale,
        2650.0 * scale, 2250.0 * scale, ribs=4, angle_offset=0.38, rib_strength=0.42, profile_power=1.36,
    )
    na_west = pyramidal_horn_massif(
        u_peak_warp, v_peak_warp, -3250.0 * scale, 3450.0 * scale,
        1800.0 * scale, 1750.0 * scale, ribs=3, angle_offset=1.10, rib_strength=0.38, profile_power=1.34,
    )
    na_east = pyramidal_horn_massif(
        u_peak_warp, v_peak_warp, -120.0 * scale, 4350.0 * scale,
        1750.0 * scale, 1850.0 * scale, ribs=3, angle_offset=0.82, rib_strength=0.38, profile_power=1.36,
    )
    # South Arête (exact 180-degree twin!)
    sa_main = pyramidal_horn_massif(
        u_peak_warp, v_peak_warp, 1550.0 * scale, -4120.0 * scale,
        2650.0 * scale, 2250.0 * scale, ribs=4, angle_offset=0.38 + math.pi, rib_strength=0.42, profile_power=1.36,
    )
    sa_east = pyramidal_horn_massif(
        u_peak_warp, v_peak_warp, 3250.0 * scale, -3450.0 * scale,
        1800.0 * scale, 1750.0 * scale, ribs=3, angle_offset=1.10 + math.pi, rib_strength=0.38, profile_power=1.34,
    )
    sa_west = pyramidal_horn_massif(
        u_peak_warp, v_peak_warp, 120.0 * scale, -4350.0 * scale,
        1750.0 * scale, 1850.0 * scale, ribs=3, angle_offset=0.82 + math.pi, rib_strength=0.38, profile_power=1.36,
    )

    # Knife-edge arête ridge spines linking the peaks into dramatic VVIS-blocking mountain walls
    d_n_spine = np.abs((v_peak_warp - 4050.0 * scale) - 0.24 * (u_peak_warp + 1500.0 * scale)) / max(860.0 * scale, 520.0)
    u_n_spine = np.abs(u_peak_warp + 1650.0 * scale) / max(2550.0 * scale, 1450.0)
    north_knife = np.clip(1.0 - d_n_spine, 0.0, 1.0) ** 1.42 * np.clip(1.0 - u_n_spine, 0.0, 1.0) ** 0.85

    d_s_spine = np.abs((v_peak_warp + 4050.0 * scale) - 0.24 * (u_peak_warp - 1500.0 * scale)) / max(860.0 * scale, 520.0)
    u_s_spine = np.abs(u_peak_warp - 1650.0 * scale) / max(2550.0 * scale, 1450.0)
    south_knife = np.clip(1.0 - d_s_spine, 0.0, 1.0) ** 1.42 * np.clip(1.0 - u_s_spine, 0.0, 1.0) ** 0.85

    # East/West Citadel Cross-Notch Buttresses (framing the two diagonal Fels-Scharten rock notches!)
    cb_ne = pyramidal_horn_massif(
        u_peak_warp, v_peak_warp, 3550.0 * scale, 2150.0 * scale,
        1550.0 * scale, 1380.0 * scale, ribs=3, angle_offset=0.55, rib_strength=0.38, profile_power=1.36,
    )
    cb_sw = pyramidal_horn_massif(
        u_peak_warp, v_peak_warp, -3550.0 * scale, -2150.0 * scale,
        1550.0 * scale, 1380.0 * scale, ribs=3, angle_offset=0.55 + math.pi, rib_strength=0.38, profile_power=1.36,
    )

    # NE & SW Forest-Rim Flanking Alpine Peaks (natural rugged peaks soaring cleanly behind Forest Hangars NE & SW!)
    fr_ne = pyramidal_horn_massif(
        u_peak_warp, v_peak_warp, 4260.0 * scale, 7350.0 * scale,
        2600.0 * scale, 1850.0 * scale, ribs=4, angle_offset=0.28, rib_strength=0.40, profile_power=1.34,
    )
    fr_sw = pyramidal_horn_massif(
        u_peak_warp, v_peak_warp, -4260.0 * scale, -7350.0 * scale,
        2600.0 * scale, 1850.0 * scale, ribs=4, angle_offset=0.28 + math.pi, rib_strength=0.40, profile_power=1.34,
    )

    arete_env = np.maximum.reduce((
        na_main,
        0.78 * na_west,
        0.82 * na_east,
        0.74 * north_knife,
        sa_main,
        0.78 * sa_east,
        0.82 * sa_west,
        0.74 * south_knife,
        0.58 * cb_ne,
        0.58 * cb_sw,
        0.76 * fr_ne,
        0.76 * fr_sw,
    ))
    arete_env = apply_terrain_symmetry(arete_env, symmetry)

    # Sculpted Matterhorn-style summit ridge crown (offset slightly from na_main -> broad faceted pyramid, ZERO 1-cell needle!)
    twin_crowns = apply_terrain_symmetry(
        np.maximum(
            pyramidal_horn_massif(
                u_peak_warp, v_peak_warp, -1820.0 * scale, 4180.0 * scale,
                1850.0 * scale, 1650.0 * scale, ribs=3, angle_offset=0.72, rib_strength=0.38, profile_power=1.34,
            ),
            pyramidal_horn_massif(
                u_peak_warp, v_peak_warp, 1820.0 * scale, -4180.0 * scale,
                1850.0 * scale, 1650.0 * scale, ribs=3, angle_offset=0.72 + math.pi, rib_strength=0.38, profile_power=1.34,
            ),
        ),
        symmetry,
    )
    ridge_carve = 0.68 + 0.44 * tectonic_crag + 0.24 * ridged_spine + 0.12 * fine_crags
    arete_boost = (
        np.power(np.clip(arete_env, 0.0, 1.0), 1.04) * (relief_scale * 1.44) * ridge_carve
        + np.power(np.clip(twin_crowns, 0.0, 1.0), 1.18) * (relief_scale * 0.72) * (0.86 + 0.26 * ridged_spine)
    )
    # Keep Central Summit Citadel courtyard 100 % open to the sky!
    citadel_open = 1.0 - smoothstep((np.hypot(u / max(2050.0 * scale, 1100.0), v / max(1420.0 * scale, 820.0)) - 0.78) / 0.24)
    arete_boost = arete_boost * (1.0 - citadel_open)
    return floor_z, arete_boost, np.clip(arete_env, 0.0, 1.0), np.clip(forest_mask, 0.0, 1.0)


def apply_fortress_architecture_fitting(
    heights: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    plan: AlpineFortressComplexPlan,
    *,
    ridged_spine: np.ndarray,
    abyss_floor_min: float = -1400.0,
    skip_slot_ids: frozenset[str] = frozenset(),
) -> np.ndarray:
    """Millimeter-accurate final terrain fitting for all 4 fortress structure classes.

    Guarantees all mathematical Precision Contract invariants on the committed heightfield:
    1. **Viaducts**: deep gorge ``Z <= -750 HU`` (``300..1700 HU`` below deck) under ``X_local in [-320, +320]``
       and flush ``<= 1 HU`` abutments at ``X_local = ±512 HU`` with level approach decks (``<= 12 deg``).
    2. **Avalanche Galleries**: ``0 HU`` clipping inside ``768 x 460 HU`` driveway, rising rock wall on
       ``-Y_local`` (``mean_z(-Y_300) > mean_z(+Y_300) + 140 HU``), plunging abyss on ``+Y_local``.
    3. **Bunker Hangars**: ``0 HU`` clipping inside ``300 x 420 HU`` interior, flat front apron on ``+X_local``
       (``|mean_z(+X_250) - Z_hangar| <= 16 HU``), steep layered rock backwall on ``-X_local``
       (``mean_z(-X_250) > Z_hangar + 180 HU``).
    4. **Road Parapets**: flush roadway on ``-Y_local``, plunging cliff on ``+Y_local``.
    """

    h = np.array(heights, dtype=np.float64, copy=True)
    rows, cols = h.shape
    cell_hu = max(
        plan.span_u_hu / max(cols - 1, 1),
        plan.span_v_hu / max(rows - 1, 1),
    )

    def _local_xy(slot: AlpineFortressStructureSlot) -> tuple[np.ndarray, np.ndarray]:
        rad = math.radians(float(slot.yaw_degrees) % 360.0)
        c, s = math.cos(rad), math.sin(rad)
        dx = grid_x - float(slot.x)
        dy = grid_y - float(slot.y)
        return dx * c + dy * s, -dx * s + dy * c

    # 1. Road Parapets (carved before viaducts/galleries so bridgeheads & portals take final priority)
    for slot in plan.parapet_slots:
        if slot.slot_id in skip_slot_ids:
            continue
        lx, ly = _local_xy(slot)
        zp = float(slot.z_hu)
        in_x = 1.0 - smoothstep((np.abs(lx) - 272.0) / 140.0)
        # Roadway side (-Y_local, from -320 to +8 HU): flush level at Z_parapet
        road_w = in_x * (1.0 - smoothstep((ly - 8.0) / 36.0)) * smoothstep((ly + 360.0) / 110.0)
        h = h * (1.0 - road_w) + zp * road_w
        # Abyss side (+Y_local > +20 HU): catch retaining-wall toe (Y=+104, Z=-256 -> zp-160 HU) then plunge!
        lip_t = smoothstep((ly - 24.0) / max(120.0, cell_hu * 1.2))
        plunge_t = smoothstep((ly - 132.0) / max(320.0, cell_hu * 2.5))
        abyss_x = 1.0 - smoothstep((np.abs(lx) - 290.0) / 180.0)
        abyss_cap = zp - 135.0 * lip_t - 1550.0 * plunge_t
        abyss_mask = (ly > 24.0) & (ly < 1800.0) & (abyss_x > 0.02)
        h = np.where(abyss_mask, np.minimum(h, h * (1.0 - abyss_x * lip_t) + abyss_cap * (abyss_x * lip_t)), h)

    # 2. Avalanche Galleries (768 x 480 HU flat corridor + sheer -Y mountain wall + seated +Y pillars over abyss)
    # Two-pass loop: Pass 1 shapes outer approaches, backwalls & abyss lips; Pass 2 recesses ALL interior
    # sub-slabs cleanly below Z=0 so adjacent tiled modules (e.g. gallery_a & gallery_b) never overwrite each other!
    active_galleries = [slot for slot in plan.gallery_slots if slot.slot_id not in skip_slot_ids]
    for slot in active_galleries:
        lx, ly = _local_xy(slot)
        zg = float(slot.z_hu)
        x_core = 1.0 - smoothstep((np.abs(lx) - 420.0) / max(120.0, cell_hu * 1.4))
        long_deck = (1.0 - smoothstep((np.abs(lx) - 520.0) / 220.0)) * (
            smoothstep((ly + 296.0) / 36.0) * (1.0 - smoothstep((ly - 276.0) / 42.0))
        )
        h = np.where(long_deck > 0.01, h * (1.0 - long_deck) + zg * long_deck, h)
        y_floor_outer = (ly >= -268.0) & (ly <= 276.0) & (np.abs(lx) <= 460.0)
        h = np.where(y_floor_outer, zg, h)

        # Mountain backwall (-Y_local < -270 HU, strictly behind the -264 grid row inside the [-336..-258] concrete wall):
        # guarantees 0 terrain bleed/Z-fighting on the inner retaining wall (Y=-258) while sealing the roof back!
        back_band = (ly < -270.0) & (ly > -1280.0) & (np.abs(lx) <= 480.0)
        if bool(back_band.any()):
            back_rise = smoothstep((-ly - 270.0) / max(64.0, cell_hu * 0.72))
            back_fade = 1.0 - smoothstep((-ly - 860.0) / 420.0)
            rock_var = 0.90 + 0.20 * ridged_spine
            back_min_z = zg + (580.0 * back_rise + 300.0 * smoothstep((-ly - 350.0) / 380.0)) * rock_var
            bw = x_core * back_fade * back_rise
            h = np.where(back_band, np.maximum(h, h * (1.0 - bw) + back_min_z * bw), h)

        # Abyss side (+Y_local > +278 HU): catch outer pillar bases (Z_base = zg - 24 at Y=+240..+304), then plunge!
        abyss_band = (ly > 278.0) & (ly < 2400.0) & (np.abs(lx) <= 520.0)
        if bool(abyss_band.any()):
            lip_t = smoothstep((ly - 278.0) / max(52.0, cell_hu * 0.6))
            deep_t = smoothstep((ly - 332.0) / 260.0)
            target_abyss = zg - 48.0 * lip_t - 2040.0 * deep_t
            aw = (1.0 - smoothstep((np.abs(lx) - 420.0) / 140.0)) * lip_t
            h = np.where(abyss_band, np.minimum(h, h * (1.0 - aw) + target_abyss * aw), h)

    # 3. Viaduct Bridges (sub-deck recessed bridgeheads under |X|<=512, flush approaches |X|>=544, deep chasm under |X|<240!)
    for slot in plan.viaduct_slots:
        if slot.slot_id in skip_slot_ids:
            continue
        lx, ly = _local_xy(slot)
        zb = float(slot.z_hu)

        # Level approach pads strictly OUTSIDE the ±512 HU bridge span (|X_local| in [520, 1080], |Y_local| <= 272)
        abut_x = smoothstep((np.abs(lx) - 520.0) / 36.0) * (1.0 - smoothstep((np.abs(lx) - 960.0) / 340.0))
        abut_y = 1.0 - smoothstep((np.abs(ly) - 272.0) / 130.0)
        abut_w = np.clip(abut_x * abut_y, 0.0, 1.0)
        h = h * (1.0 - abut_w) + zb * abut_w

        # Exact vertex lock strictly past both bridgehead expansion joints (|X_local| in [544, 640], |Y_local| <= 264)
        exact_head = (np.abs(lx) >= 544.0) & (np.abs(lx) <= 640.0) & (np.abs(ly) <= 264.0)
        h = np.where(exact_head, zb, h)

        # Sub-deck bridgehead recess under the deck ends (|X_local| in [462, 544), |Y_local| <= 272):
        # Places |lx|=480 (24k) at zb-7.5 HU and |lx|=512 (16k) at zb-3.75 HU so interpolated terrain at the
        # ±512 expansion joint sits 3.75..5.0 HU strictly beneath the Z=0.0 bridge deck (0 coplanar Z-fighting!).
        sub_head = (np.abs(lx) >= 462.0) & (np.abs(lx) < 544.0) & (np.abs(ly) <= 272.0)
        if bool(sub_head.any()):
            t_sub = np.clip((np.abs(lx) - 480.0) / 64.0, 0.0, 1.0)
            sub_head_z = zb - 7.5 * (1.0 - t_sub)
            h = np.where(sub_head, sub_head_z, h)

        # Calibrated sheer Viaduct Abyss Gorge under the 1024 HU bridge span (|X_local| < 462 HU):
        # - Pier bases (VVD verified: |X| in [262..410], Y in [-304..+304], Z_base = zb - 640 = +280 HU):
        #   rocky canyon ledges sit at Z ≈ zb - 520..460 = +400..+460 HU (embedded 120..180 HU -> 0 floating piers,
        #   while staying 460..540 HU below deck across |X| <= 320!).
        # - Open central arch chasm (|X| < 240 HU): plunges straight down to Z <= -850 .. -1180 HU into cloud sea!
        in_gorge_y = (ly >= -1450.0) & (ly <= 4200.0)
        in_gorge_x = np.abs(lx) < 462.0
        gorge_region = in_gorge_x & in_gorge_y
        if bool(gorge_region.any()):
            ax = np.abs(lx)
            # Organic rock-fractured canyon walls (eliminating straight box recesses under bridge abutments!)
            rock_wiggle = 44.0 * (ridged_spine - 0.5)
            x_center_chasm = 1.0 - smoothstep((ax - (218.0 + rock_wiggle * 0.5)) / 78.0)
            x_pier_shelf = 1.0 - smoothstep((ax - (398.0 + rock_wiggle * 0.6)) / 68.0)
            y_inward = smoothstep((ly + 1480.0 + rock_wiggle * 2.2) / 820.0)
            y_outward = 1.0 - smoothstep((ly - 2800.0) / 1400.0)
            y_env = y_inward * y_outward
            y_abyss_open = smoothstep((ly - 320.0) / 300.0)
            pier_z = zb - 515.0 + 55.0 * (ridged_spine - 0.5)
            chasm_z = FORTRESS_ABYSS_Z_HU + 220.0 * (1.0 - smoothstep((ly + 240.0) / 720.0)) + 85.0 * (ridged_spine - 0.5)
            deep_blend = np.clip(np.maximum(x_center_chasm, y_abyss_open * x_pier_shelf), 0.0, 1.0)
            gorge_target = pier_z * (1.0 - deep_blend) + chasm_z * deep_blend
            gorge_w = np.clip(x_pier_shelf * y_env, 0.0, 1.0)
            blended = h * (1.0 - gorge_w) + gorge_target * gorge_w
            h = np.where(gorge_region, blended, h)

    # Gallery Pass 2: Recess ALL gallery interior sub-slabs 5 HU beneath Z=0 AFTER both gallery outer decks
    # and viaduct approaches so neither adjacent gallery modules nor 16k viaduct aprons can overwrite the recess!
    for slot in active_galleries:
        lx, ly = _local_xy(slot)
        zg = float(slot.z_hu)
        y_floor_subslab = (ly >= -268.0) & (ly <= 276.0) & (np.abs(lx) <= 388.0)
        h = np.where(y_floor_subslab, zg - 5.0, h)

    # 4. Bunker Hangars (recessed -8 HU interior + flat +X apron outside portal + steep layered -X granite backwall!)
    for slot in plan.hangar_slots:
        if slot.slot_id in skip_slot_ids:
            continue
        lx, ly = _local_xy(slot)
        zh = float(slot.z_hu)

        # Smooth wide front apron strictly OUTSIDE the +X portal (+184..+920 HU) into the plaza/road,
        # applied BEFORE the interior sub-slab recess so it never overwrites the recessed floor!
        apron_x = smoothstep((lx - 180.0) / 32.0) * (1.0 - smoothstep((lx - 420.0) / 480.0))
        apron_y = 1.0 - smoothstep((np.abs(ly) - 294.0) / 260.0)
        apron_w = np.clip(apron_x * apron_y, 0.0, 1.0)
        h = np.where((lx >= 180.0) & (apron_w > 0.01), h * (1.0 - apron_w) + zh * apron_w, h)
        exact_apron = (lx >= 200.0) & (lx <= 380.0) & (np.abs(ly) <= 294.0)
        h = np.where(exact_apron, zh, h)

        # Recess the entire hangar interior [-164..+172] strictly 8 HU beneath the bunker's solid Z=0.0
        # concrete floor slab (0 coplanar Z-fighting over floor or orange stripes in DX9 & OpenGL;
        # gentle ramp up to the +224 HU front apron clears the portal threshold cleanly at ~-4..-6 HU).
        subslab_pad = (lx >= -164.0) & (lx <= 172.0) & (np.abs(ly) <= 294.0)
        h = np.where(subslab_pad, zh - 8.0, h)

        # Natural sculpted pyramidal granite ridge behind the hangar rear rock root (lx < -164 HU):
        # Guarantees mean_z(-X_250) > Z_hangar + 280 HU >> +180 HU with ZERO flat-topped Minecraft cube!
        back_zone = (lx < -164.0) & (lx > -1480.0) & (np.abs(ly) <= 780.0)
        if bool(back_zone.any()):
            rise_t = smoothstep((-lx - 164.0) / max(96.0, cell_hu * 1.02))
            # Natural peaked alpine crag profile peaking around lx = -480 HU and sloping organically into the mountain
            crest_x = np.exp(-0.5 * ((-lx - 480.0) / 420.0) ** 2)
            crest_y = np.power(np.clip(1.0 - np.abs(ly) / 760.0, 0.0, 1.0), 1.15)
            ridge_bump = np.clip(crest_x * crest_y, 0.0, 1.0)
            collar_y = 1.0 - smoothstep((np.abs(ly) - 340.0) / 260.0)
            rock_mod = 0.82 + 0.36 * ridged_spine
            target_back = zh + (360.0 * rise_t * collar_y + 420.0 * ridge_bump) * rock_mod
            bw = np.clip(np.maximum(collar_y * (1.0 - smoothstep((-lx - 680.0) / 460.0)), ridge_bump) * rise_t, 0.0, 1.0)
            h = np.where(back_zone, np.maximum(h, h * (1.0 - bw) + target_back * bw), h)

        # Flanking rock cheek shoulders strictly OUTSIDE concrete sidewalls (|ly| >= 312 HU) so
        # alpine_cliff_overhang_01/02 at Y_local ≈ ±370 anchor into solid rock with 0 interior bleed!
        cheek_zone = (lx >= -260.0) & (lx <= 120.0) & (np.abs(ly) >= 312.0) & (np.abs(ly) <= 700.0)
        if bool(cheek_zone.any()):
            cy_t = smoothstep((np.abs(ly) - 312.0) / 130.0) * (1.0 - smoothstep((np.abs(ly) - 540.0) / 160.0))
            cx_t = 1.0 - smoothstep((lx + 50.0) / 170.0)
            cw = np.clip(cy_t * cx_t, 0.0, 1.0)
            cheek_z = zh + 360.0 * cw * (0.85 + 0.30 * ridged_spine)
            h = np.where(cheek_zone, np.maximum(h, cheek_z), h)

    return np.maximum(h, float(abyss_floor_min))


__all__ = [
    "ASSET_AVALANCHE_GALLERY",
    "ASSET_BUNKER_HANGAR",
    "ASSET_ROAD_PARAPET",
    "ASSET_VIADUCT_BRIDGE",
    "FORTRESS_ABYSS_Z_HU",
    "FORTRESS_CITADEL_Z_HU",
    "FORTRESS_CORNICE_Z_HU",
    "FORTRESS_DEFAULT_COVER_DENSITY",
    "FORTRESS_FOREST_Z_HU",
    "FORTRESS_GALLERY_ELEVATION_HU",
    "FORTRESS_GALLERY_WIDTH_HU",
    "FORTRESS_PACK_ASSET_IDS",
    "FORTRESS_PASS_MAX_SLOPE_DEG",
    "FORTRESS_PASS_MIN_FLOOR_WIDTH_HU",
    "FORTRESS_VALLEY_Z_HU",
    "AlpineFortressComplexPlan",
    "AlpineFortressPocketSlot",
    "AlpineFortressStructureSlot",
    "apply_fortress_architecture_fitting",
    "build_five_chamber_floor_and_aretes",
    "build_mountain_fortress_default_routes",
    "build_mountain_fortress_default_state",
    "plan_alpine_fortress_complex",
    "resolve_fortress_axis",
    "sample_five_chamber_target_z",
    "uv_to_world",
]
