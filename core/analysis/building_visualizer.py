"""Pure-core Empires building footprint catalog & live placement validator (AP-5a).

Provides exact verified collision hulls and commander placement trace parameters
for all 8 Empires 2.39 buildings across both factions (BE / NF, 16 specs total),
built directly on ``core/analysis/footprints.py`` (`HULLS_HU`, `CLEARANCE_HU`,
`EXIT_WIDTH_HU`, `solid_prop_obstacles`) and empirical VPK measurements from
``scripts/buildings.txt`` + ``models/<faction>/buildings/*.mdl`` /
``models/<faction>/turrets/*.mdl``.

Evaluates any candidate ``(faction, kind, x_hu, y_hu, yaw_degrees)`` against:
- Playable map bounds & clearance envelope
- Terrain slope (`<= max_slope_degrees`, default `3.0°` matching `build_areas`)
- Water submersion (`water_level_hu` when water is enabled)
- Unwalkable / blocked zones (`WalkabilityResult`)
- Drawn routes / roads (exact OBB-vs-segment clearance)
- Solid decoration & manual props (`solid_prop_obstacles`)
- Placed architectural structures (`StructurePrefab`, exact 2D SAT OBB check)
- Commander spawns (`BasePoint`) & resource nodes (`ResourcePoint`, with
  Refinery resource-node alignment)
- User-pinned reference building ghosts (for testing multi-building layouts
  like VF + Barracks side-by-side without mutating ``ProjectState``)

Strictly pure domain logic: zero Qt and zero Source Engine I/O.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import math
from typing import TYPE_CHECKING

import numpy as np

from ..layout import Faction
from ..terrain.heightfield import HeightField
from ..track_geometry import track_polylines
from .build_areas import DEFAULT_BUILD_SLOPE_DEGREES
from .footprints import CLEARANCE_HU, EXIT_WIDTH_HU, HULLS_HU, solid_prop_obstacles
from .terrain_analyzer import _slope_field

if TYPE_CHECKING:
    from ..project_state import ProjectState
    from ..terrain.walkability import WalkabilityResult


COMMANDER_SPAWN_RADIUS_HU: float = 192.0  # commander_half_extent (96) + clearance (96)
RESOURCE_NODE_RADIUS_HU: float = 128.0
REFINERY_RESOURCE_SNAP_RADIUS_HU: float = 280.0
WATER_SUBMERSION_TOLERANCE_HU: float = 0.5
_MAX_FAIL_POINTS: int = 32


class BuildingKind(str, Enum):
    """Supported Empires 2.39 commander & engineer building types."""

    VEHICLE_FACTORY = "vehicle_factory"
    BARRACKS = "barracks"
    REFINERY = "refinery"
    RADAR = "radar"
    ARMORY = "armory"
    REPAIR_PAD = "repair_pad"
    MG_TURRET = "mg_turret"
    ML_TURRET = "ml_turret"


BUILDING_KIND_ORDER: tuple[BuildingKind, ...] = (
    BuildingKind.VEHICLE_FACTORY,
    BuildingKind.BARRACKS,
    BuildingKind.REFINERY,
    BuildingKind.RADAR,
    BuildingKind.ARMORY,
    BuildingKind.REPAIR_PAD,
    BuildingKind.MG_TURRET,
    BuildingKind.ML_TURRET,
)


@dataclass(frozen=True)
class BuildingSpec:
    """Verified Empires 2.39 physical hull & commander placement specification."""

    faction: Faction
    kind: BuildingKind
    label: str
    short_label: str
    length_hu: float  # local +X/-X extent of the VPK collision hull
    width_hu: float   # local +Y/-Y extent of the VPK collision hull
    height_hu: float  # local Z extent of the VPK collision hull
    hull_center_x_hu: float = 0.0  # hull center offset from entity origin in local X
    hull_center_y_hu: float = 0.0  # hull center offset from entity origin in local Y
    collision_radius_hu: float = 200.0  # scripts/buildings.txt CollisionRadius
    collision_height_hu: float = 200.0  # scripts/buildings.txt CollisionHeight
    collision_offset_x_hu: float = 0.0  # scripts/buildings.txt CollisionOffsetX
    collision_offset_y_hu: float = 0.0  # scripts/buildings.txt CollisionOffsetY
    cost: int = 100
    max_health: int = 150
    requires_resource_node: bool = False
    has_exit_front: bool = False
    model_path: str = ""

    @property
    def display_title(self) -> str:
        return f"{self.faction.value} {self.label}"


def _hull_from_footprints(faction_key: str, building_key: str) -> tuple[float, float]:
    for key, length_hu, width_hu in HULLS_HU[faction_key]:
        if key == building_key:
            return (float(length_hu), float(width_hu))
    raise KeyError(f"Missing HULLS_HU entry for ({faction_key}, {building_key})")


_BE_VF_L, _BE_VF_W = _hull_from_footprints("BE", "vehicle_factory")
_NF_VF_L, _NF_VF_W = _hull_from_footprints("NF", "vehicle_factory")
_BE_RAX_L, _BE_RAX_W = _hull_from_footprints("BE", "barracks")
_NF_RAX_L, _NF_RAX_W = _hull_from_footprints("NF", "barracks")


# Verified against Empires 2.39 scripts_dir.vpk/scripts/buildings.txt &
# models_dir.vpk / models_legacy_dir.vpk studio headers and mesh bounds.
_RAW_BUILDING_ROWS: tuple[tuple, ...] = (
    (Faction.BE, BuildingKind.VEHICLE_FACTORY, "Vehicle Factory", "VF", _BE_VF_L, _BE_VF_W, 540.0, 226.0, 62.5, 600.0, 300.0, 0.0, 0.0, 500, 350, False, True, "models/imperial/buildings/vehiclefactory/imp_vehiclefactory.mdl"),
    (Faction.NF, BuildingKind.VEHICLE_FACTORY, "Vehicle Factory", "VF", _NF_VF_L, _NF_VF_W, 686.0, 253.0, 0.0, 600.0, 500.0, 0.0, 0.0, 500, 350, False, True, "models/nf/buildings/vehiclefactory/nf_vehiclefactory.mdl"),
    (Faction.BE, BuildingKind.BARRACKS, "Barracks", "Barracks", _BE_RAX_L, _BE_RAX_W, 321.0, 0.0, 0.0, 375.0, 185.0, 0.0, 0.0, 300, 250, False, True, "models/imperial/buildings/barracks/imp_barracks.mdl"),
    (Faction.NF, BuildingKind.BARRACKS, "Barracks", "Barracks", _NF_RAX_L, _NF_RAX_W, 545.0, 0.0, 0.0, 350.0, 210.0, 0.0, 0.0, 300, 250, False, True, "models/nf/buildings/barracks/nf_barracks.mdl"),
    (Faction.BE, BuildingKind.REFINERY, "Refinery", "Refinery", 490.0, 501.0, 340.0, 0.0, -5.5, 240.0, 220.0, 0.0, 0.0, 100, 150, True, False, "models/imperial/buildings/refinery/imp_refinery.mdl"),
    (Faction.NF, BuildingKind.REFINERY, "Refinery", "Refinery", 369.0, 467.0, 359.0, -22.5, -13.6, 240.0, 220.0, 0.0, 0.0, 100, 150, True, False, "models/nf/buildings/refinery/nf_refinery.mdl"),
    (Faction.BE, BuildingKind.RADAR, "Radar", "Radar", 850.0, 782.0, 558.0, 34.0, 0.0, 380.0, 420.0, 0.0, 0.0, 400, 200, False, False, "models/imperial/buildings/radar/imp_radar.mdl"),
    (Faction.NF, BuildingKind.RADAR, "Radar", "Radar", 672.0, 576.0, 545.0, 48.0, 0.0, 290.0, 390.0, 0.0, 0.0, 400, 200, False, False, "models/nf/buildings/radar/nf_radar.mdl"),
    (Faction.BE, BuildingKind.ARMORY, "Armory", "Armory", 1153.0, 479.0, 355.0, 0.0, -5.3, 200.0, 200.0, 0.0, 0.0, 100, 125, False, True, "models/imperial/buildings/armory/imp_armory.mdl"),
    (Faction.NF, BuildingKind.ARMORY, "Armory", "Armory", 453.0, 400.0, 322.0, 23.7, 0.0, 170.0, 190.0, -10.0, 0.0, 100, 125, False, True, "models/nf/buildings/armory/nf_armory.mdl"),
    (Faction.BE, BuildingKind.REPAIR_PAD, "Repair Pad", "Repair Pad", 1132.0, 1800.0, 437.0, 25.3, 0.0, 450.0, 310.0, 25.0, 0.0, 150, 200, False, True, "models/imperial/buildings/repairpad/imp_repairpad.mdl"),
    (Faction.NF, BuildingKind.REPAIR_PAD, "Repair Pad", "Repair Pad", 990.0, 1700.0, 520.0, 0.0, 0.0, 425.0, 340.0, 0.0, 0.0, 150, 200, False, True, "models/nf/buildings/repairpad/nf_repairpad.mdl"),
    (Faction.BE, BuildingKind.MG_TURRET, "MG Turret", "MG Turret", 131.0, 120.0, 56.0, 5.7, 0.0, 60.0, 60.0, 0.0, 0.0, 75, 100, False, False, "models/imperial/turrets/mg_lvl1/imp_turret_mg_lvl1.mdl"),
    (Faction.NF, BuildingKind.MG_TURRET, "MG Turret", "MG Turret", 125.0, 125.0, 61.0, 0.0, 0.0, 60.0, 60.0, 0.0, 0.0, 75, 100, False, False, "models/nf/turrets/mg_lvl2/nf_turret_mg_lvl2.mdl"),
    (Faction.BE, BuildingKind.ML_TURRET, "ML Turret", "ML Turret", 123.0, 123.0, 56.0, 0.0, 0.0, 60.0, 60.0, 0.0, 0.0, 75, 100, False, False, "models/imperial/turrets/ml_lvl1/imp_turret_ml_lvl1.mdl"),
    (Faction.NF, BuildingKind.ML_TURRET, "ML Turret", "ML Turret", 129.0, 129.0, 61.0, 0.0, 0.0, 60.0, 60.0, 0.0, 0.0, 75, 100, False, False, "models/nf/turrets/ml_lvl1/nf_turret_ml_lvl1.mdl"),
)

BUILDING_SPECS: dict[tuple[Faction, BuildingKind], BuildingSpec] = {
    (row[0], row[1]): BuildingSpec(*row) for row in _RAW_BUILDING_ROWS
}


def get_building_spec(faction: Faction, kind: BuildingKind) -> BuildingSpec:
    """Look up the verified Empires ``BuildingSpec`` for ``(faction, kind)``."""
    return BUILDING_SPECS[(faction, kind)]


def list_building_specs(faction: Faction | None = None) -> tuple[BuildingSpec, ...]:
    """Return specs in canonical UI order, optionally filtered to one faction."""
    factions = (faction,) if faction is not None else (Faction.BE, Faction.NF)
    return tuple(BUILDING_SPECS[(fac, kind)] for fac in factions for kind in BUILDING_KIND_ORDER)


class BuildingIssueKind(str, Enum):
    """Structured diagnostic codes for a building placement evaluation."""

    OUT_OF_BOUNDS = "out_of_bounds"
    SLOPE = "slope"
    WATER = "water"
    ROUTE = "route"
    PROP = "prop"
    STRUCTURE = "structure"
    BASE_COMMANDER = "base_commander"
    RESOURCE = "resource"
    WALKABILITY_BLOCK = "walkability_block"
    PINNED_BUILDING = "pinned_building"
    RESOURCE_MATCH = "resource_match"
    RESOURCE_MISSING = "resource_missing"


@dataclass(frozen=True)
class BuildingPlacementIssue:
    """Single placement check finding (``blocking=True`` turns ghost red)."""

    kind: BuildingIssueKind
    label: str
    detail: str
    blocking: bool = True


@dataclass(frozen=True)
class PinnedBuildingGhost:
    """One user-pinned reference building ghost (UI-only, never serialized into state)."""

    pin_id: int
    faction: Faction
    kind: BuildingKind
    x_hu: float
    y_hu: float
    yaw_degrees: float = 0.0


@dataclass(frozen=True)
class BuildingPlacementEvaluation:
    """Complete deterministic fit result for one building ghost at ``(x, y, yaw)``."""

    spec: BuildingSpec
    x_hu: float
    y_hu: float
    yaw_degrees: float
    ground_z_hu: float
    fits: bool
    max_slope_degrees: float
    mean_slope_degrees: float
    height_span_hu: float
    hull_center_xy: tuple[float, float]
    hull_corners_xy: tuple[tuple[float, float], ...]
    clearance_corners_xy: tuple[tuple[float, float], ...]
    trace_center_xy: tuple[float, float]
    trace_radius_hu: float
    front_direction_xy: tuple[float, float]
    issues: tuple[BuildingPlacementIssue, ...]
    matched_resource_id: str | None = None
    fail_points_xy: tuple[tuple[float, float], ...] = ()
    clearance_hu: float = CLEARANCE_HU
    max_slope_limit_degrees: float = DEFAULT_BUILD_SLOPE_DEGREES

    @property
    def blocking_issues(self) -> tuple[BuildingPlacementIssue, ...]:
        return tuple(issue for issue in self.issues if issue.blocking)

    @property
    def info_issues(self) -> tuple[BuildingPlacementIssue, ...]:
        return tuple(issue for issue in self.issues if not issue.blocking)

    @property
    def summary_text(self) -> str:
        if self.fits:
            base = f"Fits · {self.max_slope_degrees:.1f}°"
            if self.matched_resource_id:
                return f"{base} · On {self.matched_resource_id}"
            return base
        reasons = ", ".join(issue.label for issue in self.blocking_issues[:3])
        if len(self.blocking_issues) > 3:
            reasons += f" (+{len(self.blocking_issues) - 3})"
        return f"Blocked: {reasons}"


# ---------------------------------------------------------------- geometry helpers


def _local_to_world(
    origin_x: float,
    origin_y: float,
    cos_y: float,
    sin_y: float,
    lx: float,
    ly: float,
) -> tuple[float, float]:
    return (origin_x + lx * cos_y - ly * sin_y, origin_y + lx * sin_y + ly * cos_y)


def building_obb_geometry(
    spec: BuildingSpec,
    x_hu: float,
    y_hu: float,
    yaw_degrees: float,
    *,
    clearance_hu: float = CLEARANCE_HU,
) -> tuple[
    tuple[float, float],
    tuple[tuple[float, float], ...],
    tuple[tuple[float, float], ...],
    tuple[float, float],
    tuple[float, float],
]:
    """Compute world-space hull center, hull corners, clearance corners, trace center, and forward unit vector."""

    rad = math.radians(float(yaw_degrees))
    cos_y, sin_y = math.cos(rad), math.sin(rad)
    cx, cy = _local_to_world(x_hu, y_hu, cos_y, sin_y, spec.hull_center_x_hu, spec.hull_center_y_hu)
    tx, ty = _local_to_world(x_hu, y_hu, cos_y, sin_y, spec.collision_offset_x_hu, spec.collision_offset_y_hu)

    hl = spec.length_hu * 0.5
    hw = spec.width_hu * 0.5
    pad = max(0.0, float(clearance_hu))
    cl = hl + pad
    cw = hw + pad

    hull_corners = tuple(
        _local_to_world(cx, cy, cos_y, sin_y, sx, sy)
        for sx, sy in ((-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw))
    )
    clearance_corners = tuple(
        _local_to_world(cx, cy, cos_y, sin_y, sx, sy)
        for sx, sy in ((-cl, -cw), (cl, -cw), (cl, cw), (-cl, cw))
    )
    return (cx, cy), hull_corners, clearance_corners, (tx, ty), (cos_y, sin_y)


def _segment_distance_to_aabb(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    hx: float,
    hy: float,
) -> float:
    """Exact minimum Euclidean distance between 2D segment AB and centered AABB [-hx, hx] x [-hy, hy]."""

    # 1) Liang-Barsky intersection test: if segment touches or enters the AABB, distance is 0.
    dx, dy = bx - ax, by - ay
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, ax + hx),
        (dx, hx - ax),
        (-dy, ay + hy),
        (dy, hy - ay),
    ):
        if abs(p) <= 1e-12:
            if q < 0.0:
                break
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    break
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    break
                if r < t1:
                    t1 = r
    else:
        if t0 <= t1:
            return 0.0

    def _pt_box_dist(px: float, py: float) -> float:
        ex = max(abs(px) - hx, 0.0)
        ey = max(abs(py) - hy, 0.0)
        return math.hypot(ex, ey)

    best = min(_pt_box_dist(ax, ay), _pt_box_dist(bx, by))
    len_sq = dx * dx + dy * dy
    if len_sq > 1e-12:
        for cx, cy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
            t = max(0.0, min(1.0, ((cx - ax) * dx + (cy - ay) * dy) / len_sq))
            qx, qy = ax + t * dx, ay + t * dy
            d = math.hypot(qx - cx, qy - cy)
            if d < best:
                best = d
    return best


def _disc_distance_to_obb(
    px: float,
    py: float,
    cx: float,
    cy: float,
    cos_y: float,
    sin_y: float,
    hx: float,
    hy: float,
) -> float:
    """Exact distance from world point ``(px, py)`` to an oriented rectangle."""
    du, dv = px - cx, py - cy
    local_x = du * cos_y + dv * sin_y
    local_y = -du * sin_y + dv * cos_y
    ex = max(abs(local_x) - hx, 0.0)
    ey = max(abs(local_y) - hy, 0.0)
    return math.hypot(ex, ey)


def _obbs_overlap(
    corners_a: Sequence[tuple[float, float]],
    corners_b: Sequence[tuple[float, float]],
) -> bool:
    """Exact 2D Separating Axis Theorem (SAT) overlap test for two convex quads."""

    for poly in (corners_a, corners_b):
        for i in range(2):  # opposite edges of a rectangle are parallel
            x0, y0 = poly[i]
            x1, y1 = poly[(i + 1) % 4]
            ax, ay = -(y1 - y0), x1 - x0
            if ax * ax + ay * ay <= 1e-12:
                continue
            projs_a = [px * ax + py * ay for px, py in corners_a]
            projs_b = [px * ax + py * ay for px, py in corners_b]
            if max(projs_a) < min(projs_b) or max(projs_b) < min(projs_a):
                return False
    return True


def _obb_corners(
    cx: float,
    cy: float,
    yaw_degrees: float,
    length_hu: float,
    width_hu: float,
) -> tuple[tuple[float, float], ...]:
    rad = math.radians(float(yaw_degrees))
    cos_y, sin_y = math.cos(rad), math.sin(rad)
    hl, hw = length_hu * 0.5, width_hu * 0.5
    return tuple(
        _local_to_world(cx, cy, cos_y, sin_y, sx, sy)
        for sx, sy in ((-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw))
    )


# ---------------------------------------------------------------- cached evaluation context


_RouteSeg = tuple[float, float, float, float, float]  # ax, ay, bx, by, half_width_hu
_StructureBox = tuple[str, tuple[tuple[float, float], ...], float, float, float]  # id, corners, cx, cy, bound_r


class BuildingPlacementContext:
    """Reusable cached workspace for sub-millisecond live building placement checks."""

    def __init__(
        self,
        state: ProjectState,
        field: HeightField | None,
        *,
        water_level_hu: float | None = None,
        walkability: WalkabilityResult | None = None,
        prop_obstacles: Sequence[tuple[float, float, float]] | None = None,
    ) -> None:
        self.field = field
        self.world_width_hu = float(field.world_width_hu if field is not None else state.map_width_hu)
        self.world_height_hu = float(field.world_height_hu if field is not None else state.map_height_hu)
        self.half_w = self.world_width_hu * 0.5
        self.half_h = self.world_height_hu * 0.5
        effective_water = (
            water_level_hu if water_level_hu is not None else state.terrain_settings.water_level_hu
        )
        self.water_level_hu = float(effective_water) if effective_water is not None else None

        if field is not None:
            self.slope_deg_grid: np.ndarray | None = _slope_field(field).angle_degrees
        else:
            self.slope_deg_grid = None

        self.blocked_mask: np.ndarray | None = None
        if walkability is not None and field is not None:
            unwalkable_ids = {z.zone_id for z in walkability.zones if not z.walkable}
            if unwalkable_ids:
                labels = walkability.zone_labels
                mask = np.zeros(labels.shape, dtype=bool)
                for zid in unwalkable_ids:
                    mask |= labels == zid
                self.blocked_mask = mask

        # Routes: use each route's actual width plus drawn track polylines for junction fillets.
        segs: list[_RouteSeg] = []
        default_half_w = max(EXIT_WIDTH_HU * 0.5, float(state.terrain_settings.route_track_width_hu) * 0.5)
        for route in state.routes:
            hw = max(default_half_w, float(route.width_hu) * 0.5)
            pts = route.points
            for a, b in zip(pts, pts[1:]):
                if abs(b.x - a.x) > 1e-6 or abs(b.y - a.y) > 1e-6:
                    segs.append((float(a.x), float(a.y), float(b.x), float(b.y), hw))
        if not segs:
            for line in track_polylines(state):
                for (ax, ay), (bx, by) in zip(line, line[1:]):
                    if abs(bx - ax) > 1e-6 or abs(by - ay) > 1e-6:
                        segs.append((float(ax), float(ay), float(bx), float(by), default_half_w))
        self.route_segments: tuple[_RouteSeg, ...] = tuple(segs)

        # Solid props (cached once per state/field revision).
        if prop_obstacles is not None:
            self.prop_obstacles: tuple[tuple[float, float, float], ...] = tuple(prop_obstacles)
        elif field is not None:
            self.prop_obstacles = solid_prop_obstacles(state, field)
        else:
            self.prop_obstacles = ()

        # Structures (exact oriented rectangles).
        structs: list[_StructureBox] = []
        for st in state.structures:
            corners = _obb_corners(st.x, st.y, st.yaw_degrees, st.length_hu, st.width_hu)
            bound_r = math.hypot(st.length_hu, st.width_hu) * 0.5
            structs.append((st.structure_id, corners, float(st.x), float(st.y), bound_r))
        self.structures: tuple[_StructureBox, ...] = tuple(structs)

        # Bases & resources.
        self.bases: tuple[tuple[str, float, float], ...] = tuple(
            (base.faction.value, float(base.x), float(base.y)) for base in state.bases
        )
        self.resources: tuple[tuple[str, float, float], ...] = tuple(
            (res.resource_id, float(res.x), float(res.y)) for res in state.resources
        )

    def sample_heights_and_slopes(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized terrain height, slope (deg), and blocked-mask lookup at world ``(xs, ys)``."""

        n = xs.size
        if self.field is None or self.slope_deg_grid is None or n == 0:
            zeros = np.zeros(xs.shape, dtype=np.float64)
            return zeros, zeros, np.zeros(xs.shape, dtype=bool)

        field = self.field
        rows, cols = field.values.shape
        gx = np.clip((xs + self.half_w) / self.world_width_hu * (cols - 1), 0.0, cols - 1.0)
        gy = np.clip((ys + self.half_h) / self.world_height_hu * (rows - 1), 0.0, rows - 1.0)
        x0 = np.minimum(np.floor(gx).astype(np.intp), max(0, cols - 2))
        y0 = np.minimum(np.floor(gy).astype(np.intp), max(0, rows - 2))
        x1 = np.minimum(x0 + 1, cols - 1)
        y1 = np.minimum(y0 + 1, rows - 1)
        fx = gx - x0
        fy = gy - y0

        v = field.values
        h_top = v[y0, x0] * (1.0 - fx) + v[y0, x1] * fx
        h_bot = v[y1, x0] * (1.0 - fx) + v[y1, x1] * fx
        heights = h_top * (1.0 - fy) + h_bot * fy

        sg = self.slope_deg_grid
        # Conservative max slope across the 4 corners of each sampled cell (matches _flat_sampler!)
        slopes = np.maximum(
            np.maximum(sg[y0, x0], sg[y0, x1]),
            np.maximum(sg[y1, x0], sg[y1, x1]),
        )

        if self.blocked_mask is not None:
            bm = self.blocked_mask
            blocked = bm[y0, x0] | bm[y0, x1] | bm[y1, x0] | bm[y1, x1]
        else:
            blocked = np.zeros(xs.shape, dtype=bool)
        return heights, slopes, blocked


# ---------------------------------------------------------------- evaluator


def _sample_footprint_grid(
    cx: float,
    cy: float,
    cos_y: float,
    sin_y: float,
    length_hu: float,
    width_hu: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic sample points spanning the rotated building hull including all 4 corners."""
    step = max(32.0, min(64.0, min(length_hu, width_hu) / 4.0))
    nx = max(3, int(math.ceil(length_hu / step)) + 1)
    ny = max(3, int(math.ceil(width_hu / step)) + 1)
    u = np.linspace(-length_hu * 0.5, length_hu * 0.5, nx, dtype=np.float64)
    v = np.linspace(-width_hu * 0.5, width_hu * 0.5, ny, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)
    xs = cx + uu * cos_y - vv * sin_y
    ys = cy + uu * sin_y + vv * cos_y
    return xs.ravel(), ys.ravel()


def evaluate_building_placement(
    context: BuildingPlacementContext,
    faction: Faction,
    kind: BuildingKind,
    x_hu: float,
    y_hu: float,
    yaw_degrees: float = 0.0,
    *,
    max_slope_degrees: float = DEFAULT_BUILD_SLOPE_DEGREES,
    clearance_hu: float = CLEARANCE_HU,
    pinned_ghosts: Sequence[PinnedBuildingGhost] = (),
) -> BuildingPlacementEvaluation:
    """Evaluate whether an Empires building fits at ``(x_hu, y_hu, yaw_degrees)``."""

    spec = get_building_spec(faction, kind)
    x_f = float(x_hu)
    y_f = float(y_hu)
    yaw_f = float(yaw_degrees) % 360.0
    pad = max(0.0, float(clearance_hu))
    slope_limit = max(0.1, float(max_slope_degrees))

    hull_center, hull_corners, clearance_corners, trace_center, front_dir = building_obb_geometry(
        spec,
        x_f,
        y_f,
        yaw_f,
        clearance_hu=pad,
    )
    cx, cy = hull_center
    cos_y, sin_y = front_dir
    hl = spec.length_hu * 0.5
    hw = spec.width_hu * 0.5
    cl = hl + pad
    cw = hw + pad
    bound_r = math.hypot(cl, cw)

    issues: list[BuildingPlacementIssue] = []
    fail_pts: list[tuple[float, float]] = []

    # 1) Playable map bounds (clearance envelope must stay inside map).
    if any(
        abs(px) > context.half_w or abs(py) > context.half_h
        for px, py in clearance_corners
    ):
        issues.append(
            BuildingPlacementIssue(
                kind=BuildingIssueKind.OUT_OF_BOUNDS,
                label="Out of bounds",
                detail="Building clearance extends outside playable map bounds.",
                blocking=True,
            )
        )

    # 2) Terrain slope, water submersion & walkability block zones.
    xs, ys = _sample_footprint_grid(cx, cy, cos_y, sin_y, spec.length_hu, spec.width_hu)
    # Also include 12 points on the scripts/buildings.txt Commander trace ring for slope/water honesty.
    ring_angles = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
    r_xs = trace_center[0] + np.cos(ring_angles) * spec.collision_radius_hu
    r_ys = trace_center[1] + np.sin(ring_angles) * spec.collision_radius_hu
    all_xs = np.concatenate([xs, r_xs])
    all_ys = np.concatenate([ys, r_ys])

    ground_z = (
        float(
            context.field.sample_world(
                min(max(x_f, -context.half_w), context.half_w),
                min(max(y_f, -context.half_h), context.half_h),
            )
        )
        if context.field is not None
        else 0.0
    )

    if context.field is not None:
        heights, slopes, blocked_cells = context.sample_heights_and_slopes(all_xs, all_ys)
        hull_n = xs.size
        hull_heights = heights[:hull_n]
        hull_slopes = slopes[:hull_n]
        max_slope = float(slopes.max()) if slopes.size else 0.0
        mean_slope = float(hull_slopes.mean()) if hull_slopes.size else 0.0
        height_span = float(hull_heights.max() - hull_heights.min()) if hull_heights.size else 0.0

        steep_mask = hull_slopes > slope_limit
        if np.any(steep_mask):
            issues.append(
                BuildingPlacementIssue(
                    kind=BuildingIssueKind.SLOPE,
                    label=f"Slope {max_slope:.1f}°",
                    detail=f"Max terrain slope {max_slope:.1f}° exceeds {slope_limit:.1f}° build limit.",
                    blocking=True,
                )
            )
            steep_idx = np.nonzero(steep_mask)[0]
            stride = max(1, int(math.ceil(steep_idx.size / _MAX_FAIL_POINTS)))
            for idx in steep_idx[::stride][:_MAX_FAIL_POINTS]:
                fail_pts.append((float(xs[idx]), float(ys[idx])))

        if context.water_level_hu is not None:
            submerged = heights < (context.water_level_hu - WATER_SUBMERSION_TOLERANCE_HU)
            if np.any(submerged):
                depth = float(context.water_level_hu - heights[submerged].min())
                issues.append(
                    BuildingPlacementIssue(
                        kind=BuildingIssueKind.WATER,
                        label="Water",
                        detail=f"Footprint submerged up to {depth:.0f} HU below water level.",
                        blocking=True,
                    )
                )
                sub_hull = np.nonzero(submerged[:hull_n])[0]
                if sub_hull.size and len(fail_pts) < _MAX_FAIL_POINTS:
                    rem = _MAX_FAIL_POINTS - len(fail_pts)
                    stride = max(1, int(math.ceil(sub_hull.size / rem)))
                    for idx in sub_hull[::stride][:rem]:
                        fail_pts.append((float(xs[idx]), float(ys[idx])))

        if np.any(blocked_cells[:hull_n]):
            issues.append(
                BuildingPlacementIssue(
                    kind=BuildingIssueKind.WALKABILITY_BLOCK,
                    label="Blocked zone",
                    detail="Footprint overlaps an unwalkable / clip block zone.",
                    blocking=True,
                )
            )
    else:
        max_slope = 0.0
        mean_slope = 0.0
        height_span = 0.0

    # 3) Routes / roads clearance check (exact segment-to-OBB distance).
    for ax, ay, bx, by, seg_hw in context.route_segments:
        reach = bound_r + seg_hw
        if (
            max(ax, bx) < cx - reach
            or min(ax, bx) > cx + reach
            or max(ay, by) < cy - reach
            or min(ay, by) > cy + reach
        ):
            continue
        lax = (ax - cx) * cos_y + (ay - cy) * sin_y
        lay = -(ax - cx) * sin_y + (ay - cy) * cos_y
        lbx = (bx - cx) * cos_y + (by - cy) * sin_y
        lby = -(bx - cx) * sin_y + (by - cy) * cos_y
        if _segment_distance_to_aabb(lax, lay, lbx, lby, cl, cw) < seg_hw:
            issues.append(
                BuildingPlacementIssue(
                    kind=BuildingIssueKind.ROUTE,
                    label="Road/Route",
                    detail="Building clearance overlaps a drawn route.",
                    blocking=True,
                )
            )
            break

    # 4) Solid prop obstacles.
    prop_hits = 0
    for px, py, pr in context.prop_obstacles:
        reach = bound_r + pr
        if abs(px - cx) > reach or abs(py - cy) > reach:
            continue
        if _disc_distance_to_obb(px, py, cx, cy, cos_y, sin_y, cl, cw) < pr:
            prop_hits += 1
    if prop_hits > 0:
        plural = "s" if prop_hits != 1 else ""
        issues.append(
            BuildingPlacementIssue(
                kind=BuildingIssueKind.PROP,
                label=f"{prop_hits} prop{plural}",
                detail=f"Building clearance overlaps {prop_hits} solid prop{plural}.",
                blocking=True,
            )
        )

    # 5) Placed architectural structures (exact 2D SAT).
    for st_id, st_corners, sx, sy, st_r in context.structures:
        if math.hypot(sx - cx, sy - cy) > bound_r + st_r:
            continue
        if _obbs_overlap(clearance_corners, st_corners):
            issues.append(
                BuildingPlacementIssue(
                    kind=BuildingIssueKind.STRUCTURE,
                    label="Structure",
                    detail=f"Building clearance overlaps structure {st_id}.",
                    blocking=True,
                )
            )
            break

    # 6) Commander spawn overlap.
    for fac_label, bx, by in context.bases:
        if _disc_distance_to_obb(bx, by, cx, cy, cos_y, sin_y, cl, cw) < COMMANDER_SPAWN_RADIUS_HU:
            issues.append(
                BuildingPlacementIssue(
                    kind=BuildingIssueKind.BASE_COMMANDER,
                    label=f"{fac_label} CV spawn",
                    detail=f"Overlaps {fac_label} commander vehicle spawn pad.",
                    blocking=True,
                )
            )
            break

    # 7) Resource nodes (special alignment handling for Refineries).
    matched_resource_id: str | None = None
    if spec.requires_resource_node:
        best_dist = math.inf
        for res_id, rx, ry in context.resources:
            d = math.hypot(rx - x_f, ry - y_f)
            if d <= REFINERY_RESOURCE_SNAP_RADIUS_HU and d < best_dist:
                best_dist = d
                matched_resource_id = res_id
        if matched_resource_id is not None:
            issues.append(
                BuildingPlacementIssue(
                    kind=BuildingIssueKind.RESOURCE_MATCH,
                    label=f"On {matched_resource_id}",
                    detail=f"Refinery aligned with resource node {matched_resource_id} ({best_dist:.0f} HU).",
                    blocking=False,
                )
            )
        elif context.resources:
            issues.append(
                BuildingPlacementIssue(
                    kind=BuildingIssueKind.RESOURCE_MISSING,
                    label="No resource node",
                    detail="In Empires, Refineries must be placed directly over a resource node.",
                    blocking=False,
                )
            )

    for res_id, rx, ry in context.resources:
        if res_id == matched_resource_id:
            continue
        if _disc_distance_to_obb(rx, ry, cx, cy, cos_y, sin_y, cl, cw) < RESOURCE_NODE_RADIUS_HU:
            issues.append(
                BuildingPlacementIssue(
                    kind=BuildingIssueKind.RESOURCE,
                    label="Resource node",
                    detail=f"Building clearance overlaps resource node {res_id}.",
                    blocking=True,
                )
            )
            break

    # 8) Pinned reference ghosts (exact 2D SAT against other pinned ghosts).
    for pin in pinned_ghosts:
        pin_spec = get_building_spec(pin.faction, pin.kind)
        (pcx, pcy), pin_hull_corners, _pin_clr, _ptc, _pfd = building_obb_geometry(
            pin_spec,
            pin.x_hu,
            pin.y_hu,
            pin.yaw_degrees,
            clearance_hu=0.0,
        )
        pin_r = math.hypot(pin_spec.length_hu, pin_spec.width_hu) * 0.5
        if math.hypot(pcx - cx, pcy - cy) > bound_r + pin_r:
            continue
        if _obbs_overlap(clearance_corners, pin_hull_corners):
            issues.append(
                BuildingPlacementIssue(
                    kind=BuildingIssueKind.PINNED_BUILDING,
                    label=f"Pinned {pin_spec.short_label}",
                    detail=f"Overlaps pinned #{pin.pin_id} ({pin_spec.display_title}).",
                    blocking=True,
                )
            )
            break

    fits = not any(issue.blocking for issue in issues)
    return BuildingPlacementEvaluation(
        spec=spec,
        x_hu=x_f,
        y_hu=y_f,
        yaw_degrees=yaw_f,
        ground_z_hu=ground_z,
        fits=fits,
        max_slope_degrees=max_slope,
        mean_slope_degrees=mean_slope,
        height_span_hu=height_span,
        hull_center_xy=hull_center,
        hull_corners_xy=hull_corners,
        clearance_corners_xy=clearance_corners,
        trace_center_xy=trace_center,
        trace_radius_hu=spec.collision_radius_hu,
        front_direction_xy=front_dir,
        issues=tuple(issues),
        matched_resource_id=matched_resource_id,
        fail_points_xy=tuple(fail_pts),
        clearance_hu=pad,
        max_slope_limit_degrees=slope_limit,
    )


def check_building_placement(
    state: ProjectState,
    field: HeightField | None,
    faction: Faction,
    kind: BuildingKind,
    x_hu: float,
    y_hu: float,
    yaw_degrees: float = 0.0,
    *,
    water_level_hu: float | None = None,
    walkability: WalkabilityResult | None = None,
    max_slope_degrees: float = DEFAULT_BUILD_SLOPE_DEGREES,
    clearance_hu: float = CLEARANCE_HU,
    pinned_ghosts: Sequence[PinnedBuildingGhost] = (),
) -> BuildingPlacementEvaluation:
    """Stateless convenience wrapper around :class:`BuildingPlacementContext`."""
    ctx = BuildingPlacementContext(
        state,
        field,
        water_level_hu=water_level_hu,
        walkability=walkability,
    )
    return evaluate_building_placement(
        ctx,
        faction,
        kind,
        x_hu,
        y_hu,
        yaw_degrees,
        max_slope_degrees=max_slope_degrees,
        clearance_hu=clearance_hu,
        pinned_ghosts=pinned_ghosts,
    )


__all__ = [
    "BUILDING_KIND_ORDER",
    "BUILDING_SPECS",
    "BuildingIssueKind",
    "BuildingKind",
    "BuildingPlacementContext",
    "BuildingPlacementEvaluation",
    "BuildingPlacementIssue",
    "BuildingSpec",
    "COMMANDER_SPAWN_RADIUS_HU",
    "PinnedBuildingGhost",
    "REFINERY_RESOURCE_SNAP_RADIUS_HU",
    "RESOURCE_NODE_RADIUS_HU",
    "building_obb_geometry",
    "check_building_placement",
    "evaluate_building_placement",
    "get_building_spec",
    "list_building_specs",
]
