"""Pure domain model, shared 3D prism geometry, symmetry, and commands for structure prefabs.

Supports three Empires architectural prefabs—``bridge``, ``bunker``, and
``retaining_wall``—with full symmetry (``180°``, ``MIRROR_X``, ``MIRROR_Y``,
``QUAD_XY``), deterministic serialization outside ``generation_inputs``, and a
single shared world-space convex-prism representation consumed identically by
both the 2D/3D editor preview and the VMF ``func_detail`` exporter
(``Preview = Export``).

Strictly pure domain logic: zero Qt and zero Source Engine I/O.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum
import math
from typing import TYPE_CHECKING

from .errors import StateValidationError, ValidationIssue
from .layout import Faction, Point2D

if TYPE_CHECKING:
    from .project_state import ProjectState
    from .symmetry.types import SymmetryMode
    from .terrain.heightfield import HeightField

MIN_STRUCTURE_DIM_HU: float = 48.0
MAX_STRUCTURE_DIM_HU: float = 4096.0
STRUCTURE_KEEP_CLEAR_MARGIN_HU: float = 96.0


class StructureKind(str, Enum):
    """Supported architectural prefab categories."""

    BRIDGE = "bridge"
    BUNKER = "bunker"
    RETAINING_WALL = "retaining_wall"


@dataclass(frozen=True)
class StructureKindSpec:
    """Default dimensions and human-readable labels for one structure prefab kind."""

    kind: StructureKind
    label: str
    short_label: str
    default_length_hu: float
    default_width_hu: float
    default_height_hu: float
    description: str


STRUCTURE_KIND_SPECS: dict[StructureKind, StructureKindSpec] = {
    StructureKind.BRIDGE: StructureKindSpec(
        kind=StructureKind.BRIDGE,
        label="Tank Bridge",
        short_label="Bridge",
        default_length_hu=768.0,
        default_width_hu=448.0,
        default_height_hu=160.0,
        description="Heavy-tank-wide concrete/asphalt bridge with approach ramps, guardrails, and grounded piers.",
    ),
    StructureKind.BUNKER: StructureKindSpec(
        kind=StructureKind.BUNKER,
        label="Fortified Bunker",
        short_label="Bunker",
        default_length_hu=384.0,
        default_width_hu=320.0,
        default_height_hu=176.0,
        description="Armored concrete pillbox with foundation skirt, firing embrasures, rear infantry doorway, and roof slab.",
    ),
    StructureKind.RETAINING_WALL: StructureKindSpec(
        kind=StructureKind.RETAINING_WALL,
        label="Retaining Wall",
        short_label="Retaining Wall",
        default_length_hu=640.0,
        default_width_hu=96.0,
        default_height_hu=224.0,
        description="Buttressed concrete retaining wall with buried footing and top parapet cap.",
    ),
}

STRUCTURE_KIND_ORDER: tuple[StructureKind, ...] = (
    StructureKind.BRIDGE,
    StructureKind.BUNKER,
    StructureKind.RETAINING_WALL,
)


def parse_structure_kind(value: str | StructureKind | None) -> StructureKind | None:
    if isinstance(value, StructureKind):
        return value
    if isinstance(value, str):
        cleaned = value.strip().lower()
        for member in StructureKind:
            if member.value == cleaned:
                return member
    return None


def default_structure_dimensions(kind: StructureKind) -> tuple[float, float, float]:
    spec = STRUCTURE_KIND_SPECS[kind]
    return (spec.default_length_hu, spec.default_width_hu, spec.default_height_hu)


@dataclass(frozen=True)
class StructurePrefab:
    """One placed, serializable architectural prefab in World-Space HU."""

    structure_id: str
    kind: StructureKind
    x: float
    y: float
    yaw_degrees: float = 0.0
    length_hu: float = 0.0
    width_hu: float = 0.0
    height_hu: float = 0.0
    z_offset_hu: float = 0.0
    faction: Faction | None = None

    def __post_init__(self) -> None:
        if isinstance(self.kind, str) and not isinstance(self.kind, StructureKind):
            parsed = parse_structure_kind(self.kind)
            if parsed is not None:
                object.__setattr__(self, "kind", parsed)
        if isinstance(self.kind, StructureKind):
            d_len, d_wid, d_hei = default_structure_dimensions(self.kind)
            if float(self.length_hu) == 0.0:
                object.__setattr__(self, "length_hu", d_len)
            if float(self.width_hu) == 0.0:
                object.__setattr__(self, "width_hu", d_wid)
            if float(self.height_hu) == 0.0:
                object.__setattr__(self, "height_hu", d_hei)


def create_structure(
    structure_id: str,
    kind: StructureKind,
    x: float,
    y: float,
    *,
    yaw_degrees: float = 0.0,
    length_hu: float | None = None,
    width_hu: float | None = None,
    height_hu: float | None = None,
    z_offset_hu: float = 0.0,
    faction: Faction | None = None,
) -> StructurePrefab:
    """Factory that fills sensible default dimensions for ``kind``."""

    d_len, d_wid, d_hei = default_structure_dimensions(kind)
    return StructurePrefab(
        structure_id=structure_id,
        kind=kind,
        x=float(x),
        y=float(y),
        yaw_degrees=float(yaw_degrees) % 360.0,
        length_hu=d_len if length_hu is None else float(length_hu),
        width_hu=d_wid if width_hu is None else float(width_hu),
        height_hu=d_hei if height_hu is None else float(height_hu),
        z_offset_hu=float(z_offset_hu),
        faction=faction,
    )


@dataclass(frozen=True)
class StructurePrism:
    """One convex 8-corner hexahedron in World-Space HU (shared by Preview and VMF Export).

    Corner ordering:
    - ``0..3``: bottom face ``(-x,-y), (+x,-y), (+x,+y), (-x,+y)`` in local space (CCW from +Z)
    - ``4..7``: top face directly above ``0..3``
    """

    name: str
    material_role: str  # "road_deck" | "concrete_wall" | "concrete_roof" | "metal_rail" | "concrete_trim"
    corners: tuple[tuple[float, float, float], ...]
    yaw_degrees: float


@dataclass(frozen=True)
class StructurePropAnchor:
    """One verified military prop accent positioned relative to a structure."""

    prop_role: str  # "concrete_barrier" | "hedgehog" | "supply_crate"
    x: float
    y: float
    z: float
    yaw_degrees: float
    faction: Faction | None = None


@dataclass(frozen=True)
class StructureGeometry:
    """Exact evaluated 3D geometry of a ``StructurePrefab`` anchored to a ``HeightField``."""

    structure: StructurePrefab
    anchor_z_hu: float
    prisms: tuple[StructurePrism, ...]
    prop_anchors: tuple[StructurePropAnchor, ...]
    footprint_xy: tuple[tuple[float, float], ...]
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]


def _local_to_world(
    cx: float,
    cy: float,
    cos_y: float,
    sin_y: float,
    lx: float,
    ly: float,
) -> tuple[float, float]:
    return (cx + lx * cos_y - ly * sin_y, cy + lx * sin_y + ly * cos_y)


def _sample_z(field: "HeightField | None", x: float, y: float) -> float:
    if field is None:
        return 0.0
    half_w = field.world_width_hu / 2.0
    half_h = field.world_height_hu / 2.0
    cx = max(-half_w, min(half_w, float(x)))
    cy = max(-half_h, min(half_h, float(y)))
    return float(field.sample_world(cx, cy))


def _make_prism(
    name: str,
    material_role: str,
    cx: float,
    cy: float,
    cos_y: float,
    sin_y: float,
    yaw_deg: float,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z_bot: float,
    z_top_x0: float,
    z_top_x1: float | None = None,
) -> StructurePrism:
    """Build a convex 8-corner box or X-sloped ramp prism in world space."""

    top_east = z_top_x0 if z_top_x1 is None else z_top_x1
    # Guarantee strictly positive height at every vertical edge (>= 4 HU) for valid Source brushes.
    safe_bot = min(z_bot, z_top_x0 - 4.0, top_east - 4.0)
    p00 = _local_to_world(cx, cy, cos_y, sin_y, x0, y0)
    p10 = _local_to_world(cx, cy, cos_y, sin_y, x1, y0)
    p11 = _local_to_world(cx, cy, cos_y, sin_y, x1, y1)
    p01 = _local_to_world(cx, cy, cos_y, sin_y, x0, y1)
    corners = (
        (p00[0], p00[1], safe_bot),
        (p10[0], p10[1], safe_bot),
        (p11[0], p11[1], safe_bot),
        (p01[0], p01[1], safe_bot),
        (p00[0], p00[1], z_top_x0),
        (p10[0], p10[1], top_east),
        (p11[0], p11[1], top_east),
        (p01[0], p01[1], z_top_x0),
    )
    return StructurePrism(
        name=name,
        material_role=material_role,
        corners=corners,
        yaw_degrees=yaw_deg,
    )


def structure_footprint_xy(structure: StructurePrefab) -> tuple[tuple[float, float], ...]:
    """Return the 4 oriented world-space XY corners of ``structure`` in CCW order."""

    hl = float(structure.length_hu) * 0.5
    hw = float(structure.width_hu) * 0.5
    rad = math.radians(float(structure.yaw_degrees))
    cos_y, sin_y = math.cos(rad), math.sin(rad)
    cx, cy = float(structure.x), float(structure.y)
    return (
        _local_to_world(cx, cy, cos_y, sin_y, -hl, -hw),
        _local_to_world(cx, cy, cos_y, sin_y, hl, -hw),
        _local_to_world(cx, cy, cos_y, sin_y, hl, hw),
        _local_to_world(cx, cy, cos_y, sin_y, -hl, hw),
    )


def point_inside_structure_footprint(
    structure: StructurePrefab,
    x: float,
    y: float,
    *,
    margin_hu: float = 0.0,
) -> bool:
    """Return True when ``(x, y)`` lies within the oriented footprint + ``margin_hu``."""

    dx = float(x) - float(structure.x)
    dy = float(y) - float(structure.y)
    rad = math.radians(-float(structure.yaw_degrees))
    cos_y, sin_y = math.cos(rad), math.sin(rad)
    lx = dx * cos_y - dy * sin_y
    ly = dx * sin_y + dy * cos_y
    return (
        abs(lx) <= float(structure.length_hu) * 0.5 + float(margin_hu)
        and abs(ly) <= float(structure.width_hu) * 0.5 + float(margin_hu)
    )


def build_structure_geometry(
    structure: StructurePrefab,
    field: "HeightField | None",
    *,
    water_level_hu: float | None = None,
) -> StructureGeometry:
    """Evaluate exact 3D convex prisms and prop anchors for ``structure`` (Preview = Export)."""

    cx = float(structure.x)
    cy = float(structure.y)
    yaw_deg = float(structure.yaw_degrees) % 360.0
    rad = math.radians(yaw_deg)
    cos_y, sin_y = math.cos(rad), math.sin(rad)
    length = float(structure.length_hu)
    width = float(structure.width_hu)
    height = float(structure.height_hu)
    hl = length * 0.5
    hw = width * 0.5
    z_off = float(structure.z_offset_hu)

    prisms: list[StructurePrism] = []
    props: list[StructurePropAnchor] = []

    if structure.kind is StructureKind.BRIDGE:
        # Sample 5 points across the FULL ramp width [-hw, +hw] at both ends so zero corners stick out
        # above sloped terrain (preventing >12 HU wheel/infantry step snags in Source VPhysics).
        end_samples_w = [
            _sample_z(field, *_local_to_world(cx, cy, cos_y, sin_y, -hl, ly))
            for ly in (-hw, -hw * 0.5, 0.0, hw * 0.5, hw)
        ]
        end_samples_e = [
            _sample_z(field, *_local_to_world(cx, cy, cos_y, sin_y, hl, ly))
            for ly in (-hw, -hw * 0.5, 0.0, hw * 0.5, hw)
        ]
        span_samples = [
            _sample_z(field, *_local_to_world(cx, cy, cos_y, sin_y, lx, ly))
            for lx in (-hl * 0.6, -hl * 0.25, 0.0, hl * 0.25, hl * 0.6)
            for ly in (-hw * 0.5, 0.0, hw * 0.5)
        ]
        z_west_avg = sum(end_samples_w) / len(end_samples_w)
        z_east_avg = sum(end_samples_e) / len(end_samples_e)
        z_west_lip = min(end_samples_w) - 8.0
        z_east_lip = min(end_samples_e) - 8.0
        min_under = min(span_samples + end_samples_w + end_samples_e)
        max_span = max(span_samples)
        max_end = max(z_west_avg, z_east_avg)
        # Keep bridge deck gently elevated on flat ground (tank-drivable <= 15 deg ramps) or clear of water/humps.
        ramp_len = max(96.0, min(length * 0.24, 240.0))
        max_ramp_rise = ramp_len * math.tan(math.radians(15.0))
        flat_lift = min(height * 0.35, max_ramp_rise)
        deck_base = max_end if (max_end - min_under) >= 48.0 else (max_end + flat_lift)
        if max_span > deck_base:
            deck_base = max(deck_base, max_span + 8.0)
        if water_level_hu is not None:
            deck_base = max(deck_base, float(water_level_hu) + 48.0)
        deck_z = max(deck_base + z_off, max(z_west_lip, z_east_lip) + 6.0)
        # Dynamically lengthen approach ramps if uneven bank heights would exceed 20 deg tank climb grade.
        max_lip_rise = max(deck_z - z_west_lip, deck_z - z_east_lip, 0.0)
        needed_ramp = max_lip_rise / math.tan(math.radians(20.0)) if max_lip_rise > 0.0 else ramp_len
        if needed_ramp > ramp_len:
            ramp_len = min(max(ramp_len, needed_ramp), min(length * 0.36, 320.0))
        deck_thick = 32.0
        pier_bottom = min_under - 192.0
        span_half = max(32.0, hl - ramp_len)

        # Center driveable deck
        prisms.append(
            _make_prism(
                "bridge_deck", "road_deck", cx, cy, cos_y, sin_y, yaw_deg,
                -span_half, span_half, -hw, hw, deck_z - deck_thick, deck_z,
            )
        )
        # West & East smooth approach ramps (lip buried >= 8 HU below lowest corner for 0 HU step entry)
        ramp_bot = min(z_west_lip, z_east_lip, min_under) - 96.0
        prisms.append(
            _make_prism(
                "bridge_ramp_west", "road_deck", cx, cy, cos_y, sin_y, yaw_deg,
                -hl, -span_half, -hw, hw, ramp_bot, z_west_lip, deck_z,
            )
        )
        prisms.append(
            _make_prism(
                "bridge_ramp_east", "road_deck", cx, cy, cos_y, sin_y, yaw_deg,
                span_half, hl, -hw, hw, ramp_bot, deck_z, z_east_lip,
            )
        )
        # Side guardrails / curbs along center deck
        rail_w = max(16.0, min(28.0, width * 0.065))
        rail_h = max(32.0, min(48.0, height * 0.28))
        for side_name, ry0, ry1 in (
            ("bridge_rail_south", -hw, -hw + rail_w),
            ("bridge_rail_north", hw - rail_w, hw),
        ):
            prisms.append(
                _make_prism(
                    side_name, "metal_rail", cx, cy, cos_y, sin_y, yaw_deg,
                    -span_half, span_half, ry0, ry1, deck_z, deck_z + rail_h,
                )
            )
        # Grounded concrete piers underneath deck
        pier_x_offset = span_half * 0.62
        pier_half_x = max(24.0, min(40.0, length * 0.045))
        pier_half_y = hw * 0.86
        for pier_name, px in (("bridge_pier_west", -pier_x_offset), ("bridge_pier_east", pier_x_offset)):
            prisms.append(
                _make_prism(
                    pier_name, "concrete_wall", cx, cy, cos_y, sin_y, yaw_deg,
                    px - pier_half_x, px + pier_half_x, -pier_half_y, pier_half_y,
                    pier_bottom, deck_z - deck_thick,
                )
            )
        # Flank barrier props cleanly outside the tank driving lane
        for sx, sy, pyaw in ((-hl - 24.0, -hw - 42.0, yaw_deg), (hl + 24.0, hw + 42.0, (yaw_deg + 180.0) % 360.0)):
            wx, wy = _local_to_world(cx, cy, cos_y, sin_y, sx, sy)
            props.append(
                StructurePropAnchor(
                    "concrete_barrier", wx, wy, _sample_z(field, wx, wy), pyaw, structure.faction
                )
            )
        anchor_z = deck_z

    elif structure.kind is StructureKind.BUNKER:
        corner_zs = [
            _sample_z(field, *_local_to_world(cx, cy, cos_y, sin_y, lx, ly))
            for lx in (-hl, 0.0, hl)
            for ly in (-hw, 0.0, hw)
        ]
        center_z = _sample_z(field, cx, cy)
        min_ground = min(corner_zs)
        floor_z = max(center_z, min_ground + 8.0) + z_off
        skirt_bot = min_ground - 128.0
        wall_t = max(18.0, min(28.0, min(length, width) * 0.08))
        roof_t = 28.0
        inner_h = max(104.0, height - roof_t)
        roof_bot = floor_z + inner_h
        roof_top = roof_bot + roof_t
        slit_bot = floor_z + 44.0
        slit_top = min(roof_bot - 24.0, floor_z + 86.0)
        door_half_w = max(44.0, min(56.0, width * 0.18))
        door_top = min(roof_bot - 16.0, floor_z + 96.0)

        # Concrete foundation slab with buried skirt
        prisms.append(
            _make_prism(
                "bunker_foundation", "concrete_trim", cx, cy, cos_y, sin_y, yaw_deg,
                -hl, hl, -hw, hw, skirt_bot, floor_z,
            )
        )
        # Front (+X) breastwork + lintel + corner piers (creates wide firing slit)
        prisms.append(
            _make_prism(
                "bunker_front_low", "concrete_wall", cx, cy, cos_y, sin_y, yaw_deg,
                hl - wall_t, hl, -hw, hw, floor_z, slit_bot,
            )
        )
        prisms.append(
            _make_prism(
                "bunker_front_high", "concrete_wall", cx, cy, cos_y, sin_y, yaw_deg,
                hl - wall_t, hl, -hw, hw, slit_top, roof_bot,
            )
        )
        corner_y = max(wall_t * 1.8, width * 0.16)
        for cname, y0, y1 in (
            ("bunker_front_pillar_r", -hw, -hw + corner_y),
            ("bunker_front_pillar_l", hw - corner_y, hw),
        ):
            prisms.append(
                _make_prism(
                    cname, "concrete_wall", cx, cy, cos_y, sin_y, yaw_deg,
                    hl - wall_t, hl, y0, y1, slit_bot, slit_top,
                )
            )
        # Left (+Y) and Right (-Y) walls with side slits
        side_x0, side_x1 = -hl + wall_t, hl - wall_t
        corner_x = max(wall_t * 1.8, length * 0.18)
        for sname, sy0, sy1 in (
            ("bunker_right", -hw, -hw + wall_t),
            ("bunker_left", hw - wall_t, hw),
        ):
            prisms.append(
                _make_prism(
                    f"{sname}_low", "concrete_wall", cx, cy, cos_y, sin_y, yaw_deg,
                    side_x0, side_x1, sy0, sy1, floor_z, slit_bot,
                )
            )
            prisms.append(
                _make_prism(
                    f"{sname}_high", "concrete_wall", cx, cy, cos_y, sin_y, yaw_deg,
                    side_x0, side_x1, sy0, sy1, slit_top, roof_bot,
                )
            )
            prisms.append(
                _make_prism(
                    f"{sname}_post_rear", "concrete_wall", cx, cy, cos_y, sin_y, yaw_deg,
                    side_x0, min(side_x1, side_x0 + corner_x), sy0, sy1, slit_bot, slit_top,
                )
            )
            prisms.append(
                _make_prism(
                    f"{sname}_post_front", "concrete_wall", cx, cy, cos_y, sin_y, yaw_deg,
                    max(side_x0, side_x1 - corner_x), side_x1, sy0, sy1, slit_bot, slit_top,
                )
            )
        # Rear (-X) wall with open infantry doorway
        prisms.append(
            _make_prism(
                "bunker_rear_right", "concrete_wall", cx, cy, cos_y, sin_y, yaw_deg,
                -hl, -hl + wall_t, -hw, -door_half_w, floor_z, roof_bot,
            )
        )
        prisms.append(
            _make_prism(
                "bunker_rear_left", "concrete_wall", cx, cy, cos_y, sin_y, yaw_deg,
                -hl, -hl + wall_t, door_half_w, hw, floor_z, roof_bot,
            )
        )
        prisms.append(
            _make_prism(
                "bunker_rear_lintel", "concrete_wall", cx, cy, cos_y, sin_y, yaw_deg,
                -hl, -hl + wall_t, -door_half_w, door_half_w, door_top, roof_bot,
            )
        )
        # Overhanging armored concrete roof slab
        overhang = 16.0
        prisms.append(
            _make_prism(
                "bunker_roof", "concrete_roof", cx, cy, cos_y, sin_y, yaw_deg,
                -hl - overhang, hl + overhang, -hw - overhang, hw + overhang,
                roof_bot, roof_top,
            )
        )
        # Front cover barriers + rear supply crate
        for role, lx, ly, lyaw in (
            ("concrete_barrier", hl + 68.0, -hw * 0.55, (yaw_deg + 90.0) % 360.0),
            ("concrete_barrier", hl + 68.0, hw * 0.55, (yaw_deg + 90.0) % 360.0),
            ("supply_crate", -hl - 48.0, -hw * 0.65, yaw_deg),
        ):
            wx, wy = _local_to_world(cx, cy, cos_y, sin_y, lx, ly)
            props.append(
                StructurePropAnchor(role, wx, wy, _sample_z(field, wx, wy), lyaw, structure.faction)
            )
        anchor_z = floor_z

    else:
        # StructureKind.RETAINING_WALL
        span_zs = [
            _sample_z(field, *_local_to_world(cx, cy, cos_y, sin_y, lx, 0.0))
            for lx in (-hl, -hl * 0.5, 0.0, hl * 0.5, hl)
        ]
        min_ground = min(span_zs)
        base_z = sum(span_zs) / len(span_zs)
        wall_top = base_z + height + z_off
        footing_bot = min_ground - 128.0
        cap_h = 20.0
        cap_bot = wall_top - cap_h

        # Main wall body
        prisms.append(
            _make_prism(
                "retaining_wall_core", "concrete_wall", cx, cy, cos_y, sin_y, yaw_deg,
                -hl, hl, -hw, hw, footing_bot, cap_bot,
            )
        )
        # Top parapet cap
        prisms.append(
            _make_prism(
                "retaining_wall_cap", "concrete_trim", cx, cy, cos_y, sin_y, yaw_deg,
                -hl - 8.0, hl + 8.0, -hw - 12.0, hw + 12.0, cap_bot, wall_top,
            )
        )
        # 3 front buttress pilasters for structural depth & cover
        pilaster_half_x = max(18.0, min(32.0, length * 0.045))
        pilaster_depth = max(28.0, min(64.0, width * 0.65))
        for idx, frac in enumerate((-0.34, 0.0, 0.34)):
            px = hl * 2.0 * frac
            prisms.append(
                _make_prism(
                    f"retaining_buttress_{idx + 1}", "concrete_wall", cx, cy, cos_y, sin_y, yaw_deg,
                    px - pilaster_half_x, px + pilaster_half_x, hw, hw + pilaster_depth,
                    footing_bot, cap_bot - 16.0,
                )
            )
        # Anti-tank hedgehog accents at front flanks
        for lx in (-hl * 0.25, hl * 0.25):
            wx, wy = _local_to_world(cx, cy, cos_y, sin_y, lx, hw + pilaster_depth + 48.0)
            props.append(
                StructurePropAnchor("hedgehog", wx, wy, _sample_z(field, wx, wy), yaw_deg, structure.faction)
            )
        anchor_z = base_z + z_off

    all_pts = [pt for prism in prisms for pt in prism.corners]
    bounds_min = (
        min(p[0] for p in all_pts),
        min(p[1] for p in all_pts),
        min(p[2] for p in all_pts),
    )
    bounds_max = (
        max(p[0] for p in all_pts),
        max(p[1] for p in all_pts),
        max(p[2] for p in all_pts),
    )
    return StructureGeometry(
        structure=structure,
        anchor_z_hu=anchor_z,
        prisms=tuple(prisms),
        prop_anchors=tuple(props),
        footprint_xy=structure_footprint_xy(structure),
        bounds_min=bounds_min,
        bounds_max=bounds_max,
    )


# ------------------------------------------------------------------ symmetry helpers


def _next_structure_id(used_ids: set[str]) -> str:
    idx = 1
    while f"struct-{idx}" in used_ids:
        idx += 1
    created = f"struct-{idx}"
    used_ids.add(created)
    return created


def _swap_faction(faction: Faction | None) -> Faction | None:
    if faction is Faction.BE:
        return Faction.NF
    if faction is Faction.NF:
        return Faction.BE
    return None


def structure_symmetric_yaw(
    kind: StructureKind,
    yaw_degrees: float,
    submode: "SymmetryMode",
) -> float:
    """Return the chirality-correct mirrored yaw for ``kind`` under a single symmetry ``submode``.

    ``BRIDGE`` and ``BUNKER`` orient their forward face along local ``+X``, while
    ``RETAINING_WALL`` places its front buttresses and anti-tank hedgehogs along local ``+Y``.
    Under improper reflections (``MIRROR_X`` / ``MIRROR_Y``, ``det = -1``), reflecting ``+X``
    flips ``+Y`` by 180°, so ``RETAINING_WALL`` adds 180° to keep its front face mirrored accurately.
    """

    from .symmetry.geometry import symmetric_yaw
    from .symmetry.types import SymmetryMode

    base_yaw = symmetric_yaw(yaw_degrees, submode)
    if kind is StructureKind.RETAINING_WALL and submode in (SymmetryMode.MIRROR_X, SymmetryMode.MIRROR_Y):
        return (base_yaw + 180.0) % 360.0
    return base_yaw


def structure_symmetric_transforms(
    kind: StructureKind,
    point: Point2D,
    yaw_degrees: float,
    mode: "SymmetryMode",
    *,
    min_separation_hu: float = 1e-3,
) -> tuple[tuple[Point2D, float, "SymmetryMode"], ...]:
    """Return distinct ``(mirrored_point, mirrored_yaw, submode)`` partners for ``kind``."""

    from .symmetry.geometry import symmetric_point
    from .symmetry.types import SymmetryMode

    if mode is SymmetryMode.OFF:
        return ()
    submodes = (
        (SymmetryMode.MIRROR_X, SymmetryMode.MIRROR_Y, SymmetryMode.POINT_180)
        if mode is SymmetryMode.QUAD_XY
        else (mode,)
    )
    sep = max(1e-3, float(min_separation_hu))
    result: list[tuple[Point2D, float, SymmetryMode]] = []
    for sub in submodes:
        cand = symmetric_point(point, sub)
        if cand is None:
            continue
        if math.hypot(cand.x - point.x, cand.y - point.y) < sep:
            continue
        if any(math.hypot(cand.x - prev[0].x, cand.y - prev[0].y) < sep for prev in result):
            continue
        result.append((cand, structure_symmetric_yaw(kind, yaw_degrees, sub), sub))
    return tuple(result)


def mirror_structures(
    primary: StructurePrefab,
    mode: "SymmetryMode",
    *,
    existing_ids: Sequence[str] = (),
    be_base=None,
    nf_base=None,
) -> tuple[StructurePrefab, ...]:
    """Return ``(primary, *mirrored_partners)`` for active ``mode`` (supports 4-way ``QUAD_XY``)."""

    from .symmetry.geometry import _mirror_faction_for_mode
    from .symmetry.types import SymmetryMode

    if mode is SymmetryMode.OFF:
        return (primary,)
    used = set(existing_ids)
    used.add(primary.structure_id)
    overlap_guard = max(64.0, min(float(primary.length_hu), float(primary.width_hu)) * 0.45)
    partners = structure_symmetric_transforms(
        primary.kind,
        Point2D(primary.x, primary.y),
        primary.yaw_degrees,
        mode,
        min_separation_hu=overlap_guard,
    )
    out: list[StructurePrefab] = [primary]
    for pt, yaw, sub in partners:
        if primary.faction is None:
            mirrored_faction = None
        elif be_base is not None and nf_base is not None:
            mirrored_faction = _mirror_faction_for_mode(primary.faction, sub, be_base, nf_base)
        elif mode is SymmetryMode.QUAD_XY:
            # 2 BE + 2 NF across quadrants (swap across X and 180°, keep across Y flank)
            mirrored_faction = (
                primary.faction
                if sub is SymmetryMode.MIRROR_Y
                else _swap_faction(primary.faction)
            )
        else:
            mirrored_faction = _swap_faction(primary.faction)
        out.append(
            replace(
                primary,
                structure_id=_next_structure_id(used),
                x=float(pt.x),
                y=float(pt.y),
                yaw_degrees=float(yaw) % 360.0,
                faction=mirrored_faction,
            )
        )
    return tuple(out)


def find_symmetric_structures(
    structures: Sequence[StructurePrefab],
    structure_id: str,
    mode: "SymmetryMode",
    *,
    tolerance_hu: float = 96.0,
) -> tuple[StructurePrefab, ...]:
    """Find mirrored partner structures matching ``structure_id`` under ``mode``."""

    from .symmetry.types import SymmetryMode

    if mode is SymmetryMode.OFF:
        return ()
    target = next((s for s in structures if s.structure_id == structure_id), None)
    if target is None:
        return ()
    expected = structure_symmetric_transforms(
        target.kind, Point2D(target.x, target.y), target.yaw_degrees, mode
    )
    matched: list[StructurePrefab] = []
    used_ids = {target.structure_id}
    for exp_pt, _exp_yaw, _sub in expected:
        best: tuple[float, StructurePrefab] | None = None
        for cand in structures:
            if cand.structure_id in used_ids or cand.kind is not target.kind:
                continue
            dist = math.hypot(cand.x - exp_pt.x, cand.y - exp_pt.y)
            if dist <= tolerance_hu and (best is None or dist < best[0]):
                best = (dist, cand)
        if best is not None:
            used_ids.add(best[1].structure_id)
            matched.append(best[1])
    return tuple(matched)


# ------------------------------------------------------------------ pure core commands


def _invalid(path: str, code: str, message: str) -> StateValidationError:
    return StateValidationError((ValidationIssue(code, path, message),))


def _missing(entity: str, entity_id: str) -> StateValidationError:
    return StateValidationError((ValidationIssue("not_found", entity_id, f"{entity} does not exist"),))


@dataclass(frozen=True)
class AddStructures:
    """Atomically append one or more ``StructurePrefab`` objects outside ``generation_inputs``."""

    structures: tuple[StructurePrefab, ...]

    def apply(self, state: "ProjectState") -> "ProjectState":
        from .validation import ensure_valid

        ensure_valid(state)
        if not self.structures:
            return state
        for idx, item in enumerate(self.structures):
            if not isinstance(item, StructurePrefab):
                raise _invalid(f"structures[{idx}]", "invalid_type", "expected StructurePrefab")
        return ensure_valid(replace(state, structures=state.structures + tuple(self.structures)))


@dataclass(frozen=True)
class MoveStructure:
    """Move or rotate one placed ``StructurePrefab`` by ``structure_id``."""

    structure_id: str
    x: float
    y: float
    yaw_degrees: float | None = None
    z_offset_hu: float | None = None

    def apply(self, state: "ProjectState") -> "ProjectState":
        from .validation import ensure_valid

        ensure_valid(state)
        if not any(s.structure_id == self.structure_id for s in state.structures):
            raise _missing("structure", f"structures[{self.structure_id}]")
        updated = tuple(
            replace(
                s,
                x=float(self.x),
                y=float(self.y),
                yaw_degrees=s.yaw_degrees if self.yaw_degrees is None else float(self.yaw_degrees) % 360.0,
                z_offset_hu=s.z_offset_hu if self.z_offset_hu is None else float(self.z_offset_hu),
            )
            if s.structure_id == self.structure_id
            else s
            for s in state.structures
        )
        return ensure_valid(replace(state, structures=updated))


@dataclass(frozen=True)
class UpdateStructure:
    """Replace one existing ``StructurePrefab`` by ``structure_id``."""

    structure: StructurePrefab

    def apply(self, state: "ProjectState") -> "ProjectState":
        from .validation import ensure_valid

        ensure_valid(state)
        if not isinstance(self.structure, StructurePrefab):
            raise _invalid("structure", "invalid_type", "expected StructurePrefab")
        if not any(s.structure_id == self.structure.structure_id for s in state.structures):
            raise _missing("structure", f"structures[{self.structure.structure_id}]")
        updated = tuple(
            self.structure if s.structure_id == self.structure.structure_id else s
            for s in state.structures
        )
        return ensure_valid(replace(state, structures=updated))


@dataclass(frozen=True)
class RemoveStructure:
    """Remove one placed ``StructurePrefab`` by ``structure_id``."""

    structure_id: str

    def apply(self, state: "ProjectState") -> "ProjectState":
        from .validation import ensure_valid

        ensure_valid(state)
        if not any(s.structure_id == self.structure_id for s in state.structures):
            raise _missing("structure", f"structures[{self.structure_id}]")
        kept = tuple(s for s in state.structures if s.structure_id != self.structure_id)
        return ensure_valid(replace(state, structures=kept))


@dataclass(frozen=True)
class ClearStructures:
    """Remove all placed ``StructurePrefab`` objects."""

    def apply(self, state: "ProjectState") -> "ProjectState":
        from .validation import ensure_valid

        ensure_valid(state)
        if not state.structures:
            return state
        return ensure_valid(replace(state, structures=()))


__all__ = [
    "AddStructures",
    "ClearStructures",
    "MAX_STRUCTURE_DIM_HU",
    "MIN_STRUCTURE_DIM_HU",
    "MoveStructure",
    "RemoveStructure",
    "STRUCTURE_KEEP_CLEAR_MARGIN_HU",
    "STRUCTURE_KIND_ORDER",
    "STRUCTURE_KIND_SPECS",
    "StructureGeometry",
    "StructureKind",
    "StructureKindSpec",
    "StructurePrefab",
    "StructurePrism",
    "StructurePropAnchor",
    "UpdateStructure",
    "build_structure_geometry",
    "create_structure",
    "default_structure_dimensions",
    "find_symmetric_structures",
    "mirror_structures",
    "parse_structure_kind",
    "point_inside_structure_footprint",
    "structure_footprint_xy",
    "structure_symmetric_transforms",
    "structure_symmetric_yaw",
]
