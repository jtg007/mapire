"""Pure-core Empires 2.39 & Bot Map Zones catalog, convex polygon decomposition, and symmetry.

Zero Qt and zero Source VMF/VPK I/O imports.  Shared by:
- Procedural maps (``ProjectState.map_zones`` — outside ``generation_inputs`` so placing,
  editing, or deleting zones never rebuilds the heightfield),
- Non-destructive loaded VMF overlays (``VmfBlockVolume`` carrying ``zone_kind`` /
  ``team`` / ``points_xy`` in ``VmfOverlayDocument.helper_volumes``),
- Empires Build Check (``core/empires_build_rules.py``) and Play-in-Editor collision
  (``core/playtest_sim.py``), and
- Deterministic VMF export (``source/block_zones.py``, ``source/vmf_scene/exporter.py``).

Every entity classname, keyvalue, team code, spawnflag, and tool material in this module
is verified directly against Empires 2.39's ``empires.fgd``, ``base.fgd``, VPK tool
materials, and official ``emp_*.bsp`` maps.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import TYPE_CHECKING, Sequence

from .layout import Point2D

if TYPE_CHECKING:
    from .symmetry.types import SymmetryMode

TOOL_MATERIAL_CLIP = "tools/toolsclip"
TOOL_MATERIAL_PLAYERCLIP = "tools/toolsplayerclip"
TOOL_MATERIAL_BLOCKBULLETS = "tools/toolsblockbullets"
TOOL_MATERIAL_TRIGGER = "tools/toolstrigger"
TOOL_MATERIAL_NODRAW = "tools/toolsnodraw"

VALID_ZONE_TEAMS: frozenset[str] = frozenset({"ALL", "BE", "NF"})
DEFAULT_HURT_DAMAGE: int = 200
MAX_HURT_DAMAGE: int = 10000
DEFAULT_ENTITY_HEADROOM_HU: float = 384.0
DEFAULT_CLIP_HEADROOM_HU: float = 1024.0


class MapZoneKind(str, Enum):
    """All 13 verified Empires 2.39 World-Clip, Gameplay, and Bot Navigation zone types."""

    # Worldspawn clip brushes (0 entity overhead)
    CLIP_ALL = "clip_all"
    PLAYER_CLIP = "player_clip"
    BLOCK_BULLETS = "block_bullets"

    # Empires 2.39 gameplay brush entities (tools/toolstrigger)
    COMM_RESTRICT = "comm_restrict"
    ENG_RESTRICT = "eng_restrict"
    MINE_RESTRICT = "mine_restrict"
    INFANTRY_RESTRICT = "infantry_restrict"
    TRIGGER_HURT = "trigger_hurt"
    VEHICLE_REPAIR = "vehicle_repair"
    VEHICLE_SPAWN = "vehicle_spawn"

    # Bot navigation brush entities (empires.fgd SolidClass, tools/toolstrigger)
    NAV_AVOID = "nav_avoid"
    NAV_PREFER = "nav_prefer"
    NAV_BLOCKER = "nav_blocker"


@dataclass(frozen=True)
class MapZoneSpec:
    """Declarative metadata for one verified Empires/Bot zone type."""

    kind: MapZoneKind
    label: str
    short_label: str
    category: str  # "clip" | "empires" | "bot"
    classname: str | None  # None -> worldspawn brush; str -> brush entity classname
    brush_material: str
    color_hex: str
    color_rgb: tuple[float, float, float]
    editor_rgb_255: tuple[int, int, int]
    supports_team: bool
    blocks_buildings: bool
    blocks_infantry: bool
    blocks_vehicles: bool
    default_headroom_hu: float
    inspection_category: str
    description: str

    @property
    def is_world_clip(self) -> bool:
        return self.classname is None


def _hex_to_rgb01(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return (
        int(h[0:2], 16) / 255.0,
        int(h[2:4], 16) / 255.0,
        int(h[4:6], 16) / 255.0,
    )


def _hex_to_rgb255(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


MAP_ZONE_SPECS: dict[MapZoneKind, MapZoneSpec] = {
    MapZoneKind.CLIP_ALL: MapZoneSpec(
        kind=MapZoneKind.CLIP_ALL,
        label="Block All (Clip)",
        short_label="BLOCK ALL",
        category="clip",
        classname=None,
        brush_material=TOOL_MATERIAL_CLIP,
        color_hex="#ef4444",
        color_rgb=_hex_to_rgb01("#ef4444"),
        editor_rgb_255=_hex_to_rgb255("#ef4444"),
        supports_team=False,
        blocks_buildings=True,
        blocks_infantry=True,
        blocks_vehicles=True,
        default_headroom_hu=DEFAULT_CLIP_HEADROOM_HU,
        inspection_category="clip",
        description="Invisible tools/toolsclip brush: blocks infantry, vehicles, and Commander buildings.",
    ),
    MapZoneKind.PLAYER_CLIP: MapZoneSpec(
        kind=MapZoneKind.PLAYER_CLIP,
        label="Player Clip (Infantry)",
        short_label="PLAYER CLIP",
        category="clip",
        classname=None,
        brush_material=TOOL_MATERIAL_PLAYERCLIP,
        color_hex="#f97316",
        color_rgb=_hex_to_rgb01("#f97316"),
        editor_rgb_255=_hex_to_rgb255("#f97316"),
        supports_team=False,
        blocks_buildings=False,
        blocks_infantry=True,
        blocks_vehicles=False,
        default_headroom_hu=DEFAULT_CLIP_HEADROOM_HU,
        inspection_category="playerclip",
        description="Invisible tools/toolsplayerclip brush: blocks infantry only (vehicles, projectiles & buildings pass).",
    ),
    MapZoneKind.BLOCK_BULLETS: MapZoneSpec(
        kind=MapZoneKind.BLOCK_BULLETS,
        label="Block Bullets (Solid)",
        short_label="BLOCK BULLETS",
        category="clip",
        classname=None,
        brush_material=TOOL_MATERIAL_BLOCKBULLETS,
        color_hex="#dc2626",
        color_rgb=_hex_to_rgb01("#dc2626"),
        editor_rgb_255=_hex_to_rgb255("#dc2626"),
        supports_team=False,
        blocks_buildings=True,
        blocks_infantry=True,
        blocks_vehicles=True,
        default_headroom_hu=DEFAULT_CLIP_HEADROOM_HU,
        inspection_category="blockbullets",
        description="Invisible tools/toolsblockbullets wall: blocks bullets, shells, infantry, vehicles, and buildings.",
    ),
    MapZoneKind.COMM_RESTRICT: MapZoneSpec(
        kind=MapZoneKind.COMM_RESTRICT,
        label="Comm No-Build",
        short_label="COMM NO-BUILD",
        category="empires",
        classname="emp_comm_restrict",
        brush_material=TOOL_MATERIAL_NODRAW,
        color_hex="#a855f7",
        color_rgb=_hex_to_rgb01("#a855f7"),
        editor_rgb_255=_hex_to_rgb255("#a855f7"),
        supports_team=False,
        blocks_buildings=True,
        blocks_infantry=False,
        blocks_vehicles=False,
        default_headroom_hu=DEFAULT_CLIP_HEADROOM_HU,
        inspection_category="comm_restrict",
        description="emp_comm_restrict: prevents Commanders from placing buildings touching this volume (live in Build Check).",
    ),
    MapZoneKind.ENG_RESTRICT: MapZoneSpec(
        kind=MapZoneKind.ENG_RESTRICT,
        label="Eng No-Build",
        short_label="ENG NO-BUILD",
        category="empires",
        classname="emp_eng_restrict",
        brush_material=TOOL_MATERIAL_TRIGGER,
        color_hex="#eab308",
        color_rgb=_hex_to_rgb01("#eab308"),
        editor_rgb_255=_hex_to_rgb255("#eab308"),
        supports_team=True,
        blocks_buildings=False,
        blocks_infantry=False,
        blocks_vehicles=False,
        default_headroom_hu=DEFAULT_ENTITY_HEADROOM_HU,
        inspection_category="eng_restrict",
        description="emp_eng_restrict: blocks Engineers from placing walls, turrets, cameras, radars, and ammo crates.",
    ),
    MapZoneKind.MINE_RESTRICT: MapZoneSpec(
        kind=MapZoneKind.MINE_RESTRICT,
        label="No Mines",
        short_label="NO MINES",
        category="empires",
        classname="emp_mine_restrict",
        brush_material=TOOL_MATERIAL_TRIGGER,
        color_hex="#84cc16",
        color_rgb=_hex_to_rgb01("#84cc16"),
        editor_rgb_255=_hex_to_rgb255("#84cc16"),
        supports_team=False,
        blocks_buildings=False,
        blocks_infantry=False,
        blocks_vehicles=False,
        default_headroom_hu=DEFAULT_ENTITY_HEADROOM_HU,
        inspection_category="mine_restrict",
        description="emp_mine_restrict: prevents Grenadiers from dropping mines (ideal for bridges, ramps & spawns).",
    ),
    MapZoneKind.INFANTRY_RESTRICT: MapZoneSpec(
        kind=MapZoneKind.INFANTRY_RESTRICT,
        label="Infantry Restrict",
        short_label="INF RESTRICT",
        category="empires",
        classname="emp_infantry_restrict",
        brush_material=TOOL_MATERIAL_TRIGGER,
        color_hex="#3b82f6",
        color_rgb=_hex_to_rgb01("#3b82f6"),
        editor_rgb_255=_hex_to_rgb255("#3b82f6"),
        supports_team=True,
        blocks_buildings=False,
        blocks_infantry=False,
        blocks_vehicles=False,
        default_headroom_hu=DEFAULT_ENTITY_HEADROOM_HU,
        inspection_category="infantry_restrict",
        description="emp_infantry_restrict: restricts infantry entry by team (BE Only, NF Only, or block all infantry).",
    ),
    MapZoneKind.TRIGGER_HURT: MapZoneSpec(
        kind=MapZoneKind.TRIGGER_HURT,
        label="Kill / Hazard",
        short_label="KILL / HURT",
        category="empires",
        classname="trigger_hurt",
        brush_material=TOOL_MATERIAL_TRIGGER,
        color_hex="#ec4899",
        color_rgb=_hex_to_rgb01("#ec4899"),
        editor_rgb_255=_hex_to_rgb255("#ec4899"),
        supports_team=True,
        blocks_buildings=False,
        blocks_infantry=False,
        blocks_vehicles=False,
        default_headroom_hu=DEFAULT_ENTITY_HEADROOM_HU,
        inspection_category="trigger_hurt",
        description="trigger_hurt: damages/kills units touching this volume (out-of-bounds, deep chasm, or spawn barrier).",
    ),
    MapZoneKind.VEHICLE_REPAIR: MapZoneSpec(
        kind=MapZoneKind.VEHICLE_REPAIR,
        label="Vehicle Repair",
        short_label="VEH REPAIR",
        category="empires",
        classname="emp_vehicle_repair_brush",
        brush_material=TOOL_MATERIAL_TRIGGER,
        color_hex="#10b981",
        color_rgb=_hex_to_rgb01("#10b981"),
        editor_rgb_255=_hex_to_rgb255("#10b981"),
        supports_team=True,
        blocks_buildings=False,
        blocks_infantry=False,
        blocks_vehicles=False,
        default_headroom_hu=DEFAULT_ENTITY_HEADROOM_HU,
        inspection_category="vehicle_repair",
        description="emp_vehicle_repair_brush: repairs and rearms vehicles inside the volume.",
    ),
    MapZoneKind.VEHICLE_SPAWN: MapZoneSpec(
        kind=MapZoneKind.VEHICLE_SPAWN,
        label="Vehicle Spawn",
        short_label="VEH SPAWN",
        category="empires",
        classname="emp_vehicle_spawn_brush",
        brush_material=TOOL_MATERIAL_TRIGGER,
        color_hex="#06b6d4",
        color_rgb=_hex_to_rgb01("#06b6d4"),
        editor_rgb_255=_hex_to_rgb255("#06b6d4"),
        supports_team=True,
        blocks_buildings=False,
        blocks_infantry=False,
        blocks_vehicles=False,
        default_headroom_hu=DEFAULT_ENTITY_HEADROOM_HU,
        inspection_category="vehicle_spawn",
        description="emp_vehicle_spawn_brush: lets players customize/spawn vehicles with V without a Vehicle Factory.",
    ),
    MapZoneKind.NAV_AVOID: MapZoneSpec(
        kind=MapZoneKind.NAV_AVOID,
        label="Bot Avoid",
        short_label="BOT AVOID",
        category="bot",
        classname="func_nav_avoid",
        brush_material=TOOL_MATERIAL_TRIGGER,
        color_hex="#fb923c",
        color_rgb=_hex_to_rgb01("#fb923c"),
        editor_rgb_255=_hex_to_rgb255("#fb923c"),
        supports_team=True,
        blocks_buildings=False,
        blocks_infantry=False,
        blocks_vehicles=False,
        default_headroom_hu=DEFAULT_ENTITY_HEADROOM_HU,
        inspection_category="nav_avoid",
        description="func_nav_avoid: increases bot pathfinding cost so bots steer around traps, chokepoints, or killzones.",
    ),
    MapZoneKind.NAV_PREFER: MapZoneSpec(
        kind=MapZoneKind.NAV_PREFER,
        label="Bot Prefer",
        short_label="BOT PREFER",
        category="bot",
        classname="func_nav_prefer",
        brush_material=TOOL_MATERIAL_TRIGGER,
        color_hex="#22c55e",
        color_rgb=_hex_to_rgb01("#22c55e"),
        editor_rgb_255=_hex_to_rgb255("#22c55e"),
        supports_team=True,
        blocks_buildings=False,
        blocks_infantry=False,
        blocks_vehicles=False,
        default_headroom_hu=DEFAULT_ENTITY_HEADROOM_HU,
        inspection_category="nav_prefer",
        description="func_nav_prefer: lowers bot pathfinding cost to guide bots along flanks, cover lanes, or approaches.",
    ),
    MapZoneKind.NAV_BLOCKER: MapZoneSpec(
        kind=MapZoneKind.NAV_BLOCKER,
        label="Bot Block",
        short_label="BOT BLOCK",
        category="bot",
        classname="func_nav_blocker",
        brush_material=TOOL_MATERIAL_TRIGGER,
        color_hex="#f43f5e",
        color_rgb=_hex_to_rgb01("#f43f5e"),
        editor_rgb_255=_hex_to_rgb255("#f43f5e"),
        supports_team=True,
        blocks_buildings=False,
        blocks_infantry=False,
        blocks_vehicles=False,
        default_headroom_hu=DEFAULT_ENTITY_HEADROOM_HU,
        inspection_category="nav_blocker",
        description="func_nav_blocker: blocks navmesh areas touching this volume for bots (prevents stuck corners & bad routes).",
    ),
}

MAP_ZONE_KIND_ORDER: tuple[MapZoneKind, ...] = (
    MapZoneKind.CLIP_ALL,
    MapZoneKind.PLAYER_CLIP,
    MapZoneKind.BLOCK_BULLETS,
    MapZoneKind.COMM_RESTRICT,
    MapZoneKind.ENG_RESTRICT,
    MapZoneKind.MINE_RESTRICT,
    MapZoneKind.INFANTRY_RESTRICT,
    MapZoneKind.TRIGGER_HURT,
    MapZoneKind.VEHICLE_REPAIR,
    MapZoneKind.VEHICLE_SPAWN,
    MapZoneKind.NAV_AVOID,
    MapZoneKind.NAV_PREFER,
    MapZoneKind.NAV_BLOCKER,
)

_KIND_BY_MATERIAL: dict[str, MapZoneKind] = {
    TOOL_MATERIAL_CLIP: MapZoneKind.CLIP_ALL,
    TOOL_MATERIAL_PLAYERCLIP: MapZoneKind.PLAYER_CLIP,
    TOOL_MATERIAL_BLOCKBULLETS: MapZoneKind.BLOCK_BULLETS,
}

_KIND_BY_INSPECTION_CATEGORY: dict[str, MapZoneKind] = {
    spec.inspection_category: kind for kind, spec in MAP_ZONE_SPECS.items()
}


def map_zone_spec(kind: MapZoneKind | str) -> MapZoneSpec:
    """Resolve ``MapZoneKind`` or its string value into its canonical :class:`MapZoneSpec`."""

    resolved = parse_map_zone_kind(kind)
    return MAP_ZONE_SPECS[resolved]


def parse_map_zone_kind(value: MapZoneKind | str | None, *, fallback_material: str | None = None) -> MapZoneKind:
    """Parse a string/enum into a :class:`MapZoneKind`, falling back to clip material when omitted."""

    if isinstance(value, MapZoneKind):
        return value
    if isinstance(value, str):
        tok = value.strip().lower()
        if tok:
            try:
                return MapZoneKind(tok)
            except ValueError:
                pass
            if tok in _KIND_BY_INSPECTION_CATEGORY:
                return _KIND_BY_INSPECTION_CATEGORY[tok]
    if fallback_material:
        clean = str(fallback_material).strip().replace("\\", "/").lower()
        if clean in _KIND_BY_MATERIAL:
            return _KIND_BY_MATERIAL[clean]
        if "playerclip" in clean:
            return MapZoneKind.PLAYER_CLIP
        if "blockbullets" in clean:
            return MapZoneKind.BLOCK_BULLETS
    return MapZoneKind.CLIP_ALL


def normalize_zone_team(team: str | None) -> str:
    """Normalize a zone team selector to ``'ALL'``, ``'BE'``, or ``'NF'``."""

    if not team:
        return "ALL"
    clean = str(team).strip().upper()
    if clean in ("BE", "IMP", "IMPERIAL", "BRENODI"):
        return "BE"
    if clean in ("NF", "NORTHERN"):
        return "NF"
    return "ALL"


def swap_zone_team(team: str) -> str:
    """Swap ``BE <-> NF`` for mirrored symmetry partners; keep ``ALL`` unchanged."""

    t = normalize_zone_team(team)
    if t == "BE":
        return "NF"
    if t == "NF":
        return "BE"
    return "ALL"


def zone_display_tag(kind: MapZoneKind | str, team: str = "ALL", damage: int = DEFAULT_HURT_DAMAGE) -> str:
    """Concise human-readable badge rendered inside 2D/3D zone overlays."""

    spec = map_zone_spec(kind)
    norm_team = normalize_zone_team(team)
    parts = [spec.short_label]
    if spec.kind is MapZoneKind.TRIGGER_HURT and int(damage) != DEFAULT_HURT_DAMAGE:
        parts.append(f"{int(damage)} DMG")
    if spec.supports_team and norm_team != "ALL":
        if spec.kind is MapZoneKind.INFANTRY_RESTRICT:
            parts.append(f"{norm_team} ONLY")
        else:
            parts.append(norm_team)
    return " · ".join(parts)


def build_zone_entity_keyvalues(
    kind: MapZoneKind | str,
    *,
    team: str = "ALL",
    damage: int = DEFAULT_HURT_DAMAGE,
    nav_tags: str = "",
) -> dict[str, str]:
    """Return exact Empires 2.39 ``empires.fgd`` / ``base.fgd`` keyvalues for a brush-entity zone.

    Worldspawn clip kinds (``CLIP_ALL``, ``PLAYER_CLIP``, ``BLOCK_BULLETS``) return ``{}``.
    """

    k = parse_map_zone_kind(kind)
    t = normalize_zone_team(team)
    dmg = max(1, min(MAX_HURT_DAMAGE, int(damage)))
    tags = str(nav_tags or "").strip()

    if k is MapZoneKind.COMM_RESTRICT:
        return {}
    if k is MapZoneKind.ENG_RESTRICT:
        return {
            "restrictImp": "2" if t in ("ALL", "BE") else "0",
            "restrictNF": "2" if t in ("ALL", "NF") else "0",
            "turretRestrict": "3",
        }
    if k is MapZoneKind.MINE_RESTRICT:
        return {}
    if k is MapZoneKind.INFANTRY_RESTRICT:
        return {
            "allowBE": "1" if t == "BE" else "0",
            "allowNF": "1" if t == "NF" else "0",
            "allowScout": "1",
            "allowRifleman": "1",
            "allowGrenadier": "1",
            "allowEngineer": "1",
        }
    if k is MapZoneKind.TRIGGER_HURT:
        # Verified base.fgd TriggerOnce spawnflags:
        # 1=Clients, 2=NPCs, 64=Everything (emp_coast.bsp uses 67), 8192=Only NF, 16384=Only BE.
        if t == "BE":
            sflags = str(1 | 16384)
        elif t == "NF":
            sflags = str(1 | 8192)
        else:
            sflags = str(1 | 2 | 64)
        return {
            "StartDisabled": "0",
            "spawnflags": sflags,
            "damage": str(dmg),
            "damagecap": str(max(dmg * 2, 200)),
            "damagetype": "0",
            "damagemodel": "0",
            "nodmgforce": "0",
        }
    if k is MapZoneKind.VEHICLE_REPAIR:
        return {
            "Enabled": "1",
            "BEEnabled": "1" if t in ("ALL", "BE") else "0",
            "NFEnabled": "1" if t in ("ALL", "NF") else "0",
            "AmountToRepair": "1",
            "AmmoToGive": "1",
            "ThinkTime": "0",
        }
    if k is MapZoneKind.VEHICLE_SPAWN:
        return {
            "Enabled": "1",
            "BEEnabled": "1" if t in ("ALL", "BE") else "0",
            "NFEnabled": "1" if t in ("ALL", "NF") else "0",
        }
    if k in (MapZoneKind.NAV_AVOID, MapZoneKind.NAV_PREFER):
        # Verified empires.fgd: -2=Everyone, 2=NF, 3=IMP (BE)
        team_code = "3" if t == "BE" else ("2" if t == "NF" else "-2")
        return {
            "team": team_code,
            "tags": tags,
            "start_disabled": "0",
        }
    if k is MapZoneKind.NAV_BLOCKER:
        # Verified empires.fgd: -1=Everyone, 2=NF, 3=IMP (BE)
        team_code = "3" if t == "BE" else ("2" if t == "NF" else "-1")
        return {
            "teamToBlock": team_code,
            "affectsFlow": "1",
        }
    return {}


@dataclass(frozen=True)
class MapZone:
    """One closed world-space polygon/box Gameplay, Clip, or Bot Navigation zone."""

    zone_id: str
    kind: MapZoneKind
    points: tuple[Point2D, ...]
    team: str = "ALL"
    z_min_hu: float | None = None
    z_max_hu: float | None = None
    damage: int = DEFAULT_HURT_DAMAGE
    nav_tags: str = ""
    label: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.points, (list, tuple)):
            object.__setattr__(self, "points", tuple(self.points))
        if not isinstance(self.kind, MapZoneKind):
            object.__setattr__(self, "kind", parse_map_zone_kind(self.kind))
        object.__setattr__(self, "team", normalize_zone_team(self.team))
        object.__setattr__(self, "damage", max(1, min(MAX_HURT_DAMAGE, int(self.damage))))
        object.__setattr__(self, "nav_tags", str(self.nav_tags or "").strip())
        object.__setattr__(self, "label", str(self.label or "").strip())

    @property
    def id(self) -> str:
        return self.zone_id

    @property
    def spec(self) -> MapZoneSpec:
        return MAP_ZONE_SPECS[self.kind]

    @property
    def display_label(self) -> str:
        if self.label:
            return self.label
        return zone_display_tag(self.kind, self.team, self.damage)


def rect_polygon(x0: float, y0: float, x1: float, y1: float) -> tuple[Point2D, Point2D, Point2D, Point2D]:
    """Return a CCW 4-corner rectangle polygon for ``[min_x, max_x] x [min_y, max_y]``."""

    lo_x, hi_x = (float(x0), float(x1)) if x0 <= x1 else (float(x1), float(x0))
    lo_y, hi_y = (float(y0), float(y1)) if y0 <= y1 else (float(y1), float(y0))
    return (
        Point2D(lo_x, lo_y),
        Point2D(hi_x, lo_y),
        Point2D(hi_x, hi_y),
        Point2D(lo_x, hi_y),
    )


def polygon_bounds_2d(points: Sequence[Point2D]) -> tuple[float, float, float, float]:
    """Return ``(min_x, min_y, max_x, max_y)`` of a 2D polygon."""

    xs = [float(p.x) for p in points]
    ys = [float(p.y) for p in points]
    return (min(xs), min(ys), max(xs), max(ys))


def polygon_centroid_2d(points: Sequence[Point2D]) -> Point2D:
    """Return the area-weighted centroid (falling back to vertex average) of a polygon."""

    n = len(points)
    if n == 0:
        return Point2D(0.0, 0.0)
    if n < 3:
        return Point2D(sum(p.x for p in points) / n, sum(p.y for p in points) / n)
    area2 = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(n):
        a = points[i]
        b = points[(i + 1) % n]
        cross = a.x * b.y - b.x * a.y
        area2 += cross
        cx += (a.x + b.x) * cross
        cy += (a.y + b.y) * cross
    if abs(area2) <= 1e-6:
        return Point2D(sum(p.x for p in points) / n, sum(p.y for p in points) / n)
    inv = 1.0 / (3.0 * area2)
    return Point2D(cx * inv, cy * inv)


def signed_area_2d(points: Sequence[tuple[float, float]]) -> float:
    """Signed 2D polygon area (> 0 for CCW, < 0 for CW)."""

    n = len(points)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x0, y0 = points[i]
        x1, y1 = points[(i + 1) % n]
        acc += x0 * y1 - x1 * y0
    return 0.5 * acc


def point_in_polygon_2d(x: float, y: float, points: Sequence[Point2D]) -> bool:
    """Ray-casting + boundary point-in-polygon check."""

    n = len(points)
    if n < 3:
        return False
    px, py = float(x), float(y)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(points[i].x), float(points[i].y)
        xj, yj = float(points[j].x), float(points[j].y)
        # Segment boundary check
        dx, dy = xj - xi, yj - yi
        lsq = dx * dx + dy * dy
        if lsq > 1e-9:
            t = max(0.0, min(1.0, ((px - xi) * dx + (py - yi) * dy) / lsq))
            cx, cy = xi + t * dx, yi + t * dy
            if (px - cx) * (px - cx) + (py - cy) * (py - cy) <= 1e-6:
                return True
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _cross2(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _clean_ccw_ring(points: Sequence[tuple[float, float]], *, eps: float = 0.5) -> list[tuple[float, float]]:
    """Deduplicate near-coincident & collinear vertices and enforce CCW winding."""

    raw: list[tuple[float, float]] = []
    for x, y in points:
        fx, fy = float(x), float(y)
        if not (math.isfinite(fx) and math.isfinite(fy)):
            continue
        if not raw or math.hypot(fx - raw[-1][0], fy - raw[-1][1]) >= eps:
            raw.append((fx, fy))
    while len(raw) >= 2 and math.hypot(raw[0][0] - raw[-1][0], raw[0][1] - raw[-1][1]) < eps:
        raw.pop()
    if len(raw) < 3:
        return []
    if signed_area_2d(raw) < 0.0:
        raw.reverse()
    # Remove strictly collinear vertices.
    cleaned: list[tuple[float, float]] = []
    n = len(raw)
    for i in range(n):
        prev_p = raw[(i - 1) % n]
        cur_p = raw[i]
        next_p = raw[(i + 1) % n]
        if abs(_cross2(prev_p, cur_p, next_p)) > 1e-3:
            cleaned.append(cur_p)
    if len(cleaned) < 3 or abs(signed_area_2d(cleaned)) < 1.0:
        return []
    if signed_area_2d(cleaned) < 0.0:
        cleaned.reverse()
    return cleaned


def _is_convex_ccw(ring: Sequence[tuple[float, float]]) -> bool:
    n = len(ring)
    if n < 3:
        return False
    for i in range(n):
        if _cross2(ring[i], ring[(i + 1) % n], ring[(i + 2) % n]) < -1e-4:
            return False
    return True


def _point_in_triangle_ccw(
    p: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> bool:
    return _cross2(a, b, p) >= -1e-6 and _cross2(b, c, p) >= -1e-6 and _cross2(c, a, p) >= -1e-6


def decompose_polygon_to_convex_2d(
    points: Sequence[Point2D | tuple[float, float]],
) -> tuple[tuple[tuple[float, float], ...], ...]:
    """Deterministically decompose any simple 2D polygon into minimal CCW convex polygons for VBSP.

    - Already-convex polygons (including all rectangles/boxes) return as a single 1-element tuple.
    - Concave polygons are ear-clipped into CCW triangles and greedily merged along shared edges
      whenever the union stays strictly convex (Hertel-Mehlhorn), yielding exact convex Source brushes.
    """

    raw_xy = [(float(p.x), float(p.y)) if isinstance(p, Point2D) else (float(p[0]), float(p[1])) for p in points]
    ring = _clean_ccw_ring(raw_xy)
    if len(ring) < 3:
        return ()
    if _is_convex_ccw(ring):
        return (tuple(ring),)

    # Deterministic ear-clipping triangulation
    verts = list(ring)
    polys: list[list[tuple[float, float]]] = []
    guard = len(verts) * len(verts) + 16
    while len(verts) > 3 and guard > 0:
        guard -= 1
        ear_found = False
        m = len(verts)
        for i in range(m):
            a = verts[(i - 1) % m]
            b = verts[i]
            c = verts[(i + 1) % m]
            if _cross2(a, b, c) <= 1e-5:
                continue
            blocked = False
            for k in range(m):
                if k in ((i - 1) % m, i, (i + 1) % m):
                    continue
                if _point_in_triangle_ccw(verts[k], a, b, c):
                    blocked = True
                    break
            if not blocked:
                polys.append([a, b, c])
                verts.pop(i)
                ear_found = True
                break
        if not ear_found:
            # Degenerate/self-intersecting fallback: fall back to convex bounding rectangle.
            xs = [v[0] for v in ring]
            ys = [v[1] for v in ring]
            lo_x, hi_x, lo_y, hi_y = min(xs), max(xs), min(ys), max(ys)
            if (hi_x - lo_x) >= 1.0 and (hi_y - lo_y) >= 1.0:
                return (((lo_x, lo_y), (hi_x, lo_y), (hi_x, hi_y), (lo_x, hi_y)),)
            return ()
    if len(verts) == 3 and signed_area_2d(verts) > 1e-2:
        polys.append(verts)

    # Greedy convex merging along shared reversed edges (Hertel-Mehlhorn)
    merged = True
    while merged and len(polys) > 1:
        merged = False
        for i in range(len(polys)):
            pi = polys[i]
            ni = len(pi)
            for j in range(i + 1, len(polys)):
                pj = polys[j]
                nj = len(pj)
                found_edge: tuple[int, int] | None = None
                for ei in range(ni):
                    u, v = pi[ei], pi[(ei + 1) % ni]
                    for ej in range(nj):
                        if pj[ej] == v and pj[(ej + 1) % nj] == u:
                            found_edge = (ei, ej)
                            break
                    if found_edge is not None:
                        break
                if found_edge is None:
                    continue
                ei, ej = found_edge
                # Splice pi and pj across shared edge (u -> v in pi, v -> u in pj)
                cand = (
                    pi[: ei + 1]
                    + [pj[(ej + 1 + k) % nj] for k in range(1, nj - 1)]
                    + pi[ei + 1 :]
                )
                cand_clean = _clean_ccw_ring(cand, eps=1e-3)
                if len(cand_clean) >= 3 and _is_convex_ccw(cand_clean):
                    polys[i] = cand_clean
                    polys.pop(j)
                    merged = True
                    break
            if merged:
                break

    return tuple(tuple(p) for p in polys if len(p) >= 3 and signed_area_2d(p) > 1.0)


def mirror_map_zone(
    zone: MapZone,
    symmetry_mode: SymmetryMode,
    used_ids: set[str],
) -> tuple[MapZone, ...]:
    """Return ``(zone, *mirrored_partners)`` with unique IDs and BE↔NF team swap on 2-way symmetry."""

    from .symmetry.geometry import symmetric_polylines
    from .symmetry.types import SymmetryMode as SymMode

    partners = symmetric_polylines(zone.points, symmetry_mode)
    if not partners:
        return (zone,)
    ids = set(used_ids)
    ids.add(zone.zone_id)
    out: list[MapZone] = [zone]
    swap_for_two_way = symmetry_mode in (SymMode.POINT_180, SymMode.MIRROR_X, SymMode.MIRROR_Y)
    idx = 1
    for pts in partners:
        while f"mzone-{idx}" in ids:
            idx += 1
        new_id = f"mzone-{idx}"
        ids.add(new_id)
        partner_team = swap_zone_team(zone.team) if (swap_for_two_way and zone.spec.supports_team) else zone.team
        out.append(
            MapZone(
                zone_id=new_id,
                kind=zone.kind,
                points=pts,
                team=partner_team,
                z_min_hu=zone.z_min_hu,
                z_max_hu=zone.z_max_hu,
                damage=zone.damage,
                nav_tags=zone.nav_tags,
                label=zone.label,
            )
        )
    return tuple(out)


def build_map_zones_symmetric(
    kind: MapZoneKind,
    points: Sequence[Point2D],
    *,
    existing_ids: Sequence[str],
    symmetry_mode: SymmetryMode,
    team: str = "ALL",
    z_min_hu: float | None = None,
    z_max_hu: float | None = None,
    damage: int = DEFAULT_HURT_DAMAGE,
    nav_tags: str = "",
    label: str = "",
) -> tuple[MapZone, ...]:
    """Create a primary :class:`MapZone` plus any symmetric partners with unique IDs."""

    used = set(existing_ids)
    idx = 1
    while f"mzone-{idx}" in used:
        idx += 1
    primary = MapZone(
        zone_id=f"mzone-{idx}",
        kind=kind,
        points=tuple(points),
        team=team,
        z_min_hu=z_min_hu,
        z_max_hu=z_max_hu,
        damage=damage,
        nav_tags=nav_tags,
        label=label,
    )
    return mirror_map_zone(primary, symmetry_mode, used)


def map_zone_world_boxes(
    zones: Sequence[MapZone],
    *,
    default_min_z_hu: float = -64.0,
    default_max_z_hu: float = 1024.0,
    kinds: frozenset[MapZoneKind] | None = None,
) -> tuple[tuple[float, float, float, float, float, float, MapZone], ...]:
    """Return ``(min_x, min_y, min_z, max_x, max_y, max_z, zone)`` AABBs for selected ``MapZone``s."""

    out: list[tuple[float, float, float, float, float, float, MapZone]] = []
    for zone in zones:
        if kinds is not None and zone.kind not in kinds:
            continue
        if len(zone.points) < 3:
            continue
        x0, y0, x1, y1 = polygon_bounds_2d(zone.points)
        if (x1 - x0) < 1.0 or (y1 - y0) < 1.0:
            continue
        z0 = float(zone.z_min_hu) if zone.z_min_hu is not None else float(default_min_z_hu)
        z1 = float(zone.z_max_hu) if zone.z_max_hu is not None else float(default_max_z_hu)
        if z1 <= z0 + 1.0:
            z1 = z0 + 32.0
        out.append((x0, y0, z0, x1, y1, z1, zone))
    return tuple(out)


__all__ = [
    "DEFAULT_CLIP_HEADROOM_HU",
    "DEFAULT_ENTITY_HEADROOM_HU",
    "DEFAULT_HURT_DAMAGE",
    "MAP_ZONE_KIND_ORDER",
    "MAP_ZONE_SPECS",
    "MAX_HURT_DAMAGE",
    "MapZone",
    "MapZoneKind",
    "MapZoneSpec",
    "TOOL_MATERIAL_BLOCKBULLETS",
    "TOOL_MATERIAL_CLIP",
    "TOOL_MATERIAL_NODRAW",
    "TOOL_MATERIAL_PLAYERCLIP",
    "TOOL_MATERIAL_TRIGGER",
    "VALID_ZONE_TEAMS",
    "build_map_zones_symmetric",
    "build_zone_entity_keyvalues",
    "decompose_polygon_to_convex_2d",
    "map_zone_spec",
    "map_zone_world_boxes",
    "mirror_map_zone",
    "normalize_zone_team",
    "parse_map_zone_kind",
    "point_in_polygon_2d",
    "polygon_bounds_2d",
    "polygon_centroid_2d",
    "rect_polygon",
    "signed_area_2d",
    "swap_zone_team",
    "zone_display_tag",
]
