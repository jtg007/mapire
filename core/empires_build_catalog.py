"""Verified Empires 2.39 building catalog, trace-mask constants, and placement data models (AP 12).

Pure Python stdlib only (zero Qt, OpenGL, ``source``, ``srctools``, ``ui``, or ``tools`` imports).
Consumed and re-exported by :mod:`core.empires_build_rules`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

from .block_zones import CLIP_MATERIAL_PLAYER, normalize_clip_material
from .layout import Faction


# ---------------------------------------------------------------- Source Engine trace mask & constants

CONTENTS_SOLID: int = 0x00000001
CONTENTS_WINDOW: int = 0x00000002
CONTENTS_GRATE: int = 0x00000008
CONTENTS_WATER: int = 0x00000020
CONTENTS_MOVEABLE: int = 0x00004000
CONTENTS_PLAYERCLIP: int = 0x00010000
CONTENTS_MONSTERCLIP: int = 0x00020000
CONTENTS_MONSTER: int = 0x02000000
CONTENTS_DEBRIS: int = 0x04000000
CONTENTS_HITBOX: int = 0x40000000

# Empires EmpBuildingPlacementRules::GetAllObstructions mask:
# MASK_SHOT (0x46004003) | CONTENTS_GRATE (0x8) | CONTENTS_WATER (0x20) = 0x4600402B.
# Excludes CONTENTS_PLAYERCLIP (0x10000) so tools/toolsplayerclip never blocks placement.
EMPIRES_BUILD_TRACE_MASK: int = 0x4600402B
BLOCKING_INSPECTION_CATEGORIES: frozenset[str] = frozenset({"clip", "comm_restrict", "blockbullets"})

DEFAULT_STRICT_BUILD_SLOPE_DEGREES: float = 3.0
DEFAULT_STRICT_CLEARANCE_HU: float = 64.0
DEFAULT_EXIT_LANE_WIDTH_HU: float = 384.0
BUILDING_GROUND_LIFT_HU: float = 10.0
TURRET_GROUND_LIFT_HU: float = 14.0
REFINERY_MAX_DOWNWARD_DROP_HU: float = 50.0
REFINERY_RESOURCE_SNAP_RADIUS_HU: float = 280.0
REFINERY_OCCUPIED_RADIUS_HU: float = 240.0
RESOURCE_NODE_RADIUS_HU: float = 128.0
COMMANDER_COLLISION_RADIUS_HU: float = 128.0
COMMANDER_STRICT_RADIUS_HU: float = 192.0
WATER_SUBMERSION_TOLERANCE_HU: float = 0.5

RING_8_UNIT_OFFSETS: tuple[tuple[float, float], ...] = tuple(
    (math.cos(i * math.pi / 4.0), math.sin(i * math.pi / 4.0)) for i in range(8)
)


def is_clip_material_blocking(material: str | None) -> bool:
    """Return True iff the clip material blocks Empires building trace mask ``0x4600402B``."""
    return normalize_clip_material(material) != CLIP_MATERIAL_PLAYER


def is_inspection_category_blocking(category: str) -> bool:
    """Return True iff a VMF inspection volume category blocks Empires building placement."""
    return str(category).strip().lower() in BLOCKING_INSPECTION_CATEGORIES


# ---------------------------------------------------------------- Profiles & Empires 2.39 Catalog


class BuildRuleProfile(str, Enum):
    """Rule profile governing building placement and build-area evaluation."""

    EMPIRES_INGAME = "empires_ingame"
    STRICT_MAP_DESIGN = "strict_map_design"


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
    length_hu: float
    width_hu: float
    height_hu: float
    hull_center_x_hu: float = 0.0
    hull_center_y_hu: float = 0.0
    collision_radius_hu: float = 200.0
    collision_height_hu: float = 200.0
    collision_offset_x_hu: float = 0.0
    collision_offset_y_hu: float = 0.0
    cost: int = 100
    max_health: int = 150
    requires_resource_node: bool = False
    has_exit_front: bool = False
    model_path: str = ""
    ground_lift_hu: float = BUILDING_GROUND_LIFT_HU
    min_normal_z: float = 0.92
    max_ring_drop_hu: float = 50.0
    max_ring_rise_hu: float = 30.0

    @property
    def display_title(self) -> str:
        return f"{self.faction.value} {self.label}"

    @property
    def max_slope_degrees(self) -> float:
        return math.degrees(math.acos(max(0.0, min(1.0, self.min_normal_z))))


# Verified against Empires 2.39 scripts_dir.vpk/scripts/buildings.txt,
# core/analysis/footprints.py::HULLS_HU, and EmpBuildingPlacementRules.
_RAW_BUILDING_ROWS: tuple[tuple, ...] = (
    (Faction.BE, BuildingKind.VEHICLE_FACTORY, "Vehicle Factory", "VF", 1948.0, 1229.0, 540.0, 226.0, 62.5, 600.0, 300.0, 0.0, 0.0, 500, 350, False, True, "models/imperial/buildings/vehiclefactory/imp_vehiclefactory.mdl", BUILDING_GROUND_LIFT_HU, 0.94, 50.0, 32.0),
    (Faction.NF, BuildingKind.VEHICLE_FACTORY, "Vehicle Factory", "VF", 1334.0, 1656.0, 686.0, 253.0, 0.0, 600.0, 500.0, 0.0, 0.0, 500, 350, False, True, "models/nf/buildings/vehiclefactory/nf_vehiclefactory.mdl", BUILDING_GROUND_LIFT_HU, 0.94, 50.0, 32.0),
    (Faction.BE, BuildingKind.BARRACKS, "Barracks", "Barracks", 1120.0, 756.0, 321.0, 0.0, 0.0, 375.0, 185.0, 0.0, 0.0, 300, 250, False, True, "models/imperial/buildings/barracks/imp_barracks.mdl", BUILDING_GROUND_LIFT_HU, 0.92, 50.0, 30.0),
    (Faction.NF, BuildingKind.BARRACKS, "Barracks", "Barracks", 992.0, 714.0, 545.0, 0.0, 0.0, 350.0, 210.0, 0.0, 0.0, 300, 250, False, True, "models/nf/buildings/barracks/nf_barracks.mdl", BUILDING_GROUND_LIFT_HU, 0.92, 50.0, 30.0),
    (Faction.BE, BuildingKind.REFINERY, "Refinery", "Refinery", 490.0, 501.0, 340.0, 0.0, -5.5, 240.0, 220.0, 0.0, 0.0, 100, 150, True, False, "models/imperial/buildings/refinery/imp_refinery.mdl", BUILDING_GROUND_LIFT_HU, 0.90, 50.0, 28.0),
    (Faction.NF, BuildingKind.REFINERY, "Refinery", "Refinery", 369.0, 467.0, 359.0, -22.5, -13.6, 240.0, 220.0, 0.0, 0.0, 100, 150, True, False, "models/nf/buildings/refinery/nf_refinery.mdl", BUILDING_GROUND_LIFT_HU, 0.90, 50.0, 28.0),
    (Faction.BE, BuildingKind.RADAR, "Radar", "Radar", 850.0, 782.0, 558.0, 34.0, 0.0, 380.0, 420.0, 0.0, 0.0, 400, 200, False, False, "models/imperial/buildings/radar/imp_radar.mdl", BUILDING_GROUND_LIFT_HU, 0.92, 50.0, 30.0),
    (Faction.NF, BuildingKind.RADAR, "Radar", "Radar", 672.0, 576.0, 545.0, 48.0, 0.0, 290.0, 390.0, 0.0, 0.0, 400, 200, False, False, "models/nf/buildings/radar/nf_radar.mdl", BUILDING_GROUND_LIFT_HU, 0.92, 50.0, 30.0),
    (Faction.BE, BuildingKind.ARMORY, "Armory", "Armory", 1153.0, 479.0, 355.0, 0.0, -5.3, 200.0, 200.0, 0.0, 0.0, 100, 125, False, True, "models/imperial/buildings/armory/imp_armory.mdl", BUILDING_GROUND_LIFT_HU, 0.90, 48.0, 28.0),
    (Faction.NF, BuildingKind.ARMORY, "Armory", "Armory", 453.0, 400.0, 322.0, 23.7, 0.0, 170.0, 190.0, -10.0, 0.0, 100, 125, False, True, "models/nf/buildings/armory/nf_armory.mdl", BUILDING_GROUND_LIFT_HU, 0.90, 48.0, 28.0),
    (Faction.BE, BuildingKind.REPAIR_PAD, "Repair Pad", "Repair Pad", 1132.0, 1800.0, 437.0, 25.3, 0.0, 450.0, 310.0, 25.0, 0.0, 150, 200, False, True, "models/imperial/buildings/repairpad/imp_repairpad.mdl", BUILDING_GROUND_LIFT_HU, 0.93, 50.0, 30.0),
    (Faction.NF, BuildingKind.REPAIR_PAD, "Repair Pad", "Repair Pad", 990.0, 1700.0, 520.0, 0.0, 0.0, 425.0, 340.0, 0.0, 0.0, 150, 200, False, True, "models/nf/buildings/repairpad/nf_repairpad.mdl", BUILDING_GROUND_LIFT_HU, 0.93, 50.0, 30.0),
    (Faction.BE, BuildingKind.MG_TURRET, "MG Turret", "MG Turret", 131.0, 120.0, 56.0, 5.7, 0.0, 60.0, 60.0, 0.0, 0.0, 75, 100, False, False, "models/imperial/turrets/mg_lvl1/imp_turret_mg_lvl1.mdl", TURRET_GROUND_LIFT_HU, 0.86, 46.0, 24.0),
    (Faction.NF, BuildingKind.MG_TURRET, "MG Turret", "MG Turret", 125.0, 125.0, 61.0, 0.0, 0.0, 60.0, 60.0, 0.0, 0.0, 75, 100, False, False, "models/nf/turrets/mg_lvl2/nf_turret_mg_lvl2.mdl", TURRET_GROUND_LIFT_HU, 0.86, 46.0, 24.0),
    (Faction.BE, BuildingKind.ML_TURRET, "ML Turret", "ML Turret", 123.0, 123.0, 56.0, 0.0, 0.0, 60.0, 60.0, 0.0, 0.0, 75, 100, False, False, "models/imperial/turrets/ml_lvl1/imp_turret_ml_lvl1.mdl", TURRET_GROUND_LIFT_HU, 0.86, 46.0, 24.0),
    (Faction.NF, BuildingKind.ML_TURRET, "ML Turret", "ML Turret", 129.0, 129.0, 61.0, 0.0, 0.0, 60.0, 60.0, 0.0, 0.0, 75, 100, False, False, "models/nf/turrets/ml_lvl1/nf_turret_ml_lvl1.mdl", TURRET_GROUND_LIFT_HU, 0.86, 46.0, 24.0),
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


# ---------------------------------------------------------------- Diagnostic & Obstacle Models


class BuildingIssueKind(str, Enum):
    OUT_OF_BOUNDS = "out_of_bounds"
    SLOPE = "slope"
    RING_DROP = "ring_drop"
    RING_RISE = "ring_rise"
    TERRAIN_OBSTRUCTION = "terrain_obstruction"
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
    RESOURCE_OCCUPIED = "resource_occupied"


@dataclass(frozen=True)
class BuildingPlacementIssue:
    kind: BuildingIssueKind
    label: str
    detail: str
    blocking: bool = True


@dataclass(frozen=True)
class PinnedBuildingGhost:
    pin_id: int
    faction: Faction
    kind: BuildingKind
    x_hu: float
    y_hu: float
    yaw_degrees: float = 0.0


@dataclass(frozen=True)
class ResourceNodeObstacle:
    resource_id: str
    x: float
    y: float
    occupied: bool = False


@dataclass(frozen=True)
class StarterObstacle:
    label: str
    x: float
    y: float
    radius_hu: float
    z_min: float
    z_max: float
    is_commander: bool = False
    is_refinery: bool = False


@dataclass(frozen=True)
class ClipBoxObstacle:
    min_x: float
    min_y: float
    min_z: float
    max_x: float
    max_y: float
    max_z: float
    label: str = "Clip block"


@dataclass(frozen=True)
class PropObstacle:
    x: float
    y: float
    radius_hu: float
    z_min: float = -1e9
    z_max: float = 1e9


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
    clearance_hu: float = 0.0
    max_slope_limit_degrees: float = 20.0
    profile: BuildRuleProfile = BuildRuleProfile.EMPIRES_INGAME
    collision_aabb_corners_xy: tuple[tuple[float, float], ...] = ()
    min_normal_z: float = 1.0
    max_ring_drop_hu: float = 0.0
    max_ring_rise_hu: float = 0.0
    ring_points_xy: tuple[tuple[float, float], ...] = ()

    @property
    def blocking_issues(self) -> tuple[BuildingPlacementIssue, ...]:
        return tuple(i for i in self.issues if i.blocking)

    @property
    def info_issues(self) -> tuple[BuildingPlacementIssue, ...]:
        return tuple(i for i in self.issues if not i.blocking)

    @property
    def summary_text(self) -> str:
        if self.fits:
            base = f"Fits · {self.max_slope_degrees:.1f}°"
            if self.matched_resource_id:
                return f"{base} · On {self.matched_resource_id}"
            for info in self.info_issues:
                if info.kind is BuildingIssueKind.ROUTE:
                    return f"{base} · {info.label}"
            return base
        reasons = ", ".join(i.label for i in self.blocking_issues[:3])
        if len(self.blocking_issues) > 3:
            reasons += f" (+{len(self.blocking_issues) - 3})"
        return f"Blocked: {reasons}"


def _local_to_world(ox: float, oy: float, cos_y: float, sin_y: float, lx: float, ly: float) -> tuple[float, float]:
    return (ox + lx * cos_y - ly * sin_y, oy + lx * sin_y + ly * cos_y)


def building_obb_geometry(
    spec: BuildingSpec,
    x_hu: float,
    y_hu: float,
    yaw_degrees: float,
    *,
    clearance_hu: float = DEFAULT_STRICT_CLEARANCE_HU,
) -> tuple[
    tuple[float, float],
    tuple[tuple[float, float], ...],
    tuple[tuple[float, float], ...],
    tuple[float, float],
    tuple[float, float],
]:
    """Compute world-space hull center, hull corners, clearance corners, trace center, and forward unit vector."""
    rad = math.radians(float(yaw_degrees))
    c, s = math.cos(rad), math.sin(rad)
    cx, cy = _local_to_world(x_hu, y_hu, c, s, spec.hull_center_x_hu, spec.hull_center_y_hu)
    tx, ty = _local_to_world(x_hu, y_hu, c, s, spec.collision_offset_x_hu, spec.collision_offset_y_hu)
    hl, hw = spec.length_hu * 0.5, spec.width_hu * 0.5
    pad = max(0.0, float(clearance_hu))
    cl, cw = hl + pad, hw + pad
    hull = tuple(_local_to_world(cx, cy, c, s, sx, sy) for sx, sy in ((-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)))
    clr = tuple(_local_to_world(cx, cy, c, s, sx, sy) for sx, sy in ((-cl, -cw), (cl, -cw), (cl, cw), (-cl, cw)))
    return (cx, cy), hull, clr, (tx, ty), (c, s)


def aabb_corners_xy(tx: float, ty: float, r: float) -> tuple[tuple[float, float], ...]:
    return ((tx - r, ty - r), (tx + r, ty - r), (tx + r, ty + r), (tx - r, ty + r))


def segment_distance_to_aabb(ax: float, ay: float, bx: float, by: float, hx: float, hy: float) -> float:
    dx, dy = bx - ax, by - ay
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, ax + hx), (dx, hx - ax), (-dy, ay + hy), (dy, hy - ay)):
        if abs(p) <= 1e-12:
            if q < 0.0:
                break
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    break
                t0 = max(t0, r)
            else:
                if r < t0:
                    break
                t1 = min(t1, r)
    else:
        if t0 <= t1:
            return 0.0
    best = min(
        math.hypot(max(abs(ax) - hx, 0.0), max(abs(ay) - hy, 0.0)),
        math.hypot(max(abs(bx) - hx, 0.0), max(abs(by) - hy, 0.0)),
    )
    lsq = dx * dx + dy * dy
    if lsq > 1e-12:
        for ex, ey in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
            t = max(0.0, min(1.0, ((ex - ax) * dx + (ey - ay) * dy) / lsq))
            best = min(best, math.hypot(ax + t * dx - ex, ay + t * dy - ey))
    return best


def disc_distance_to_obb(px: float, py: float, cx: float, cy: float, c: float, s: float, hx: float, hy: float) -> float:
    du, dv = px - cx, py - cy
    return math.hypot(max(abs(du * c + dv * s) - hx, 0.0), max(abs(-du * s + dv * c) - hy, 0.0))


def sat_box_vs_obb_scalar(
    cx: float, cy: float, c_a: float, s_a: float, hx: float, hy: float,
    sx: float, sy: float, c_b: float, s_b: float, hl: float, hw: float,
) -> bool:
    dx0, dy0 = sx - cx, sy - cy
    lsx, lsy = dx0 * c_a + dy0 * s_a, -dx0 * s_a + dy0 * c_a
    rc, rs = c_b * c_a + s_b * s_a, s_b * c_a - c_b * s_a
    ac, as_ = abs(rc), abs(rs)
    return not (
        abs(lsx) > hx + hl * ac + hw * as_
        or abs(lsy) > hy + hl * as_ + hw * ac
        or abs(lsx * rc + lsy * rs) > hl + hx * ac + hy * as_
        or abs(-lsx * rs + lsy * rc) > hw + hx * as_ + hy * ac
    )
