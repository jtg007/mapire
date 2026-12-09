"""Pure-core Empires map setup (`emp_info_params` & `emp_info_map_overview`) editor helpers (VMF 4a).

Pure Python only — zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING, Mapping

from .interfaces import SceneBounds, SceneObject

if TYPE_CHECKING:
    from .overlay import AddedEntity, VmfOverlayDocument
    from .vmf_backend import VmfOverlaySceneBackend

EMPIRES_ALLOWED_TEAMS_CHOICES: tuple[tuple[int, str], ...] = (
    (0, "Both Teams (NF vs BE)"),
    (2, "Northern Faction Only"),
    (3, "Brenodi Empire Only"),
)

EMPIRES_MAP_THEME_CHOICES: tuple[tuple[int, str], ...] = (
    (0, "Default"),
    (1, "Woodland"),
    (2, "Snow"),
    (3, "Desert"),
    (4, "Urban"),
    (5, "Custom"),
    (6, "Custom 2"),
)

EMPIRES_ENG_RESTRICT_CHOICES: tuple[tuple[int, str], ...] = (
    (0, "No Restriction"),
    (1, "Walls Only"),
    (2, "Everything"),
)

EMPIRES_TURRET_RESTRICT_CHOICES: tuple[tuple[int, str], ...] = (
    (0, "Allow Level 1–3 Turrets"),
    (1, "Allow Level 1–2 Turrets"),
    (2, "Allow Level 1 Only"),
    (3, "Restrict All Turrets"),
)

MINIMAP_SIZE_PX = 1024


def _kv_ci(obj: SceneObject | None) -> dict[str, str]:
    if obj is None:
        return {}
    return {str(k).lower(): str(v) for k, v in obj.kv}


def _int_kv(kvs: Mapping[str, str], key: str, default: int) -> int:
    raw = kvs.get(key.lower())
    if raw is None or not str(raw).strip():
        return int(default)
    try:
        return int(round(float(str(raw).strip())))
    except ValueError:
        return int(default)


def _float_kv(kvs: Mapping[str, str], key: str, default: float) -> float:
    raw = kvs.get(key.lower())
    if raw is None or not str(raw).strip():
        return float(default)
    try:
        val = float(str(raw).strip())
        return val if math.isfinite(val) else float(default)
    except ValueError:
        return float(default)


def _fmt_num(val: float) -> str:
    r = round(float(val), 4)
    if abs(r) < 1e-6:
        return "0"
    if abs(r - round(r)) < 1e-6:
        return str(int(round(r)))
    return f"{r:.4f}".rstrip("0").rstrip(".")


def _safe_interior_origin(backend: "VmfOverlaySceneBackend", *, z_above_ground: float = 128.0) -> tuple[float, float, float]:
    """Choose a safe interior point inside the playable hull for newly created logical entities."""
    for obj in backend.objects.active_objects():
        if obj.kind in ("commander", "spawn", "resource", "overview"):
            return (float(obj.origin[0]), float(obj.origin[1]), float(obj.origin[2]) + z_above_ground)
    b = backend.surface.bounds
    hit = backend.surface.sample_ground(b.center_x, b.center_y)
    gz = float(hit.z) if hit is not None else float(b.center_z)
    return (float(b.center_x), float(b.center_y), gz + z_above_ground)


@dataclass(frozen=True)
class VmfEmpiresParams:
    """Resolved Empires global match settings from ``emp_info_params``."""

    object_id: str | None = None
    has_entity: bool = False
    be_tickets: int = 200
    nf_tickets: int = 200
    be_resources: int = 400
    nf_resources: int = 400
    allowed_teams: int = 0
    map_theme: int = 0
    auto_research: bool = False
    commander_enabled: bool = True
    time_limit_minutes: int = 0
    eng_restrict_be: int = 0
    eng_restrict_nf: int = 0
    turret_restrict: int = 0
    be_commander_count: int = 0
    nf_commander_count: int = 0

    def to_entity_keyvalues(self) -> dict[str, str]:
        """Return canonical Empires ``emp_info_params`` keyvalues for VMF overlay patching."""
        kvs: dict[str, str] = {
            "AllowedTeams": str(int(self.allowed_teams)),
            "Skin": str(int(self.map_theme)),
            "AutoResearch": "1" if self.auto_research else "0",
            "ImpReinf": str(max(0, int(self.be_tickets))),
            "NFReinf": str(max(0, int(self.nf_tickets))),
            "ImpRes": str(max(0, int(self.be_resources))),
            "NFRes": str(max(0, int(self.nf_resources))),
            "commander": "1" if self.commander_enabled else "0",
            "timelimit": str(max(0, int(self.time_limit_minutes))),
            "eng_restrict_Imp": str(int(self.eng_restrict_be)),
            "eng_restrict_NF": str(int(self.eng_restrict_nf)),
            "turretRestrict": str(int(self.turret_restrict)),
        }
        return kvs


@dataclass(frozen=True)
class VmfEmpiresOverviewSpec:
    """Resolved ``emp_info_map_overview`` camera & Empires minimap world-bounds mapping."""

    object_id: str | None = None
    has_entity: bool = False
    camera_origin: tuple[float, float, float] = (0.0, 0.0, 1024.0)
    camera_angles: tuple[float, float, float] = (90.0, 0.0, 0.0)
    # Empires resource/maps/<map>.txt conventions:
    # top-left of minimap = (min_bounds_x, min_bounds_y) = (west, north)
    # bottom-right of minimap = (max_bounds_x, max_bounds_y) = (east, south)
    min_bounds_x: float = -4096.0
    max_bounds_x: float = 4096.0
    min_bounds_y: float = 4096.0   # north (+Y)
    max_bounds_y: float = -4096.0  # south (-Y)
    scale: float = 8.0

    @property
    def span_x_hu(self) -> float:
        return max(64.0, abs(self.max_bounds_x - self.min_bounds_x))

    @property
    def span_y_hu(self) -> float:
        return max(64.0, abs(self.min_bounds_y - self.max_bounds_y))

    @property
    def pos_x(self) -> float:
        """Valve overview ``pos_x`` (west / left edge in world HU)."""
        return float(self.min_bounds_x)

    @property
    def pos_y(self) -> float:
        """Valve overview ``pos_y`` (north / top edge in world HU)."""
        return float(self.min_bounds_y)

    def to_entity_keyvalues(self) -> dict[str, str]:
        return {
            "pos_x": _fmt_num(self.min_bounds_x),
            "pos_y": _fmt_num(self.min_bounds_y),
            "scale": _fmt_num(self.scale),
            "min_bounds_x": _fmt_num(self.min_bounds_x),
            "max_bounds_x": _fmt_num(self.max_bounds_x),
            "min_bounds_y": _fmt_num(self.min_bounds_y),
            "max_bounds_y": _fmt_num(self.max_bounds_y),
        }


@dataclass(frozen=True)
class VmfEmpiresMapSetup:
    """Combined Empires setup snapshot for a loaded VMF scene."""

    map_name: str
    params: VmfEmpiresParams
    overview: VmfEmpiresOverviewSpec


def compute_auto_overview_bounds(bounds: SceneBounds) -> VmfEmpiresOverviewSpec:
    """Compute square north-up Empires overview bounds enclosing *bounds* without stretching."""
    side = max(float(bounds.width_hu), float(bounds.height_hu), 1024.0)
    half = 0.5 * side
    cx = float(bounds.center_x)
    cy = float(bounds.center_y)
    min_x = round(cx - half, 2)
    max_x = round(cx + half, 2)
    north_y = round(cy + half, 2)
    south_y = round(cy - half, 2)
    scale = round(side / float(MINIMAP_SIZE_PX), 4)
    cam_z = round(max(float(bounds.max_z) + 1024.0, 256.0), 2)
    return VmfEmpiresOverviewSpec(
        object_id=None,
        has_entity=False,
        camera_origin=(round(cx, 2), round(cy, 2), cam_z),
        camera_angles=(90.0, 0.0, 0.0),
        min_bounds_x=min_x,
        max_bounds_x=max_x,
        min_bounds_y=north_y,
        max_bounds_y=south_y,
        scale=scale,
    )


def _find_first_by_classname(backend: "VmfOverlaySceneBackend", classname_lower: str) -> SceneObject | None:
    for obj in backend.objects.active_objects():
        if obj.classname.strip().lower() == classname_lower:
            return obj
    return None


def read_vmf_empires_params(backend: "VmfOverlaySceneBackend") -> VmfEmpiresParams:
    """Read current ``emp_info_params`` values (plus commander presence) from *backend*."""
    active = backend.objects.active_objects()
    be_cmds = sum(1 for o in active if o.classname.strip().lower() == "emp_imp_commander")
    nf_cmds = sum(1 for o in active if o.classname.strip().lower() == "emp_nf_commander")

    ent = _find_first_by_classname(backend, "emp_info_params")
    if ent is None:
        return VmfEmpiresParams(
            object_id=None,
            has_entity=False,
            commander_enabled=(be_cmds > 0 or nf_cmds > 0),
            be_commander_count=be_cmds,
            nf_commander_count=nf_cmds,
        )

    kvs = _kv_ci(ent)
    raw_allowed = _int_kv(kvs, "allowedteams", 0)
    if raw_allowed == 1:
        raw_allowed = 2  # map legacy choice 1 -> NF Only (2) cleanly
    elif raw_allowed not in (0, 2, 3):
        raw_allowed = 0

    if "commander" in kvs:
        cmd_flag = _int_kv(kvs, "commander", 1) != 0
    else:
        cmd_flag = (be_cmds > 0 or nf_cmds > 0)

    return VmfEmpiresParams(
        object_id=ent.object_id,
        has_entity=True,
        be_tickets=max(0, _int_kv(kvs, "impreinf", 200)),
        nf_tickets=max(0, _int_kv(kvs, "nfreinf", 200)),
        be_resources=max(0, _int_kv(kvs, "impres", 400)),
        nf_resources=max(0, _int_kv(kvs, "nfres", 400)),
        allowed_teams=raw_allowed,
        map_theme=max(0, min(6, _int_kv(kvs, "skin", 0))),
        auto_research=_int_kv(kvs, "autoresearch", 0) != 0,
        commander_enabled=cmd_flag,
        time_limit_minutes=max(0, _int_kv(kvs, "timelimit", 0)),
        eng_restrict_be=max(0, min(2, _int_kv(kvs, "eng_restrict_imp", 0))),
        eng_restrict_nf=max(0, min(2, _int_kv(kvs, "eng_restrict_nf", 0))),
        turret_restrict=max(0, min(3, _int_kv(kvs, "turretrestrict", 0))),
        be_commander_count=be_cmds,
        nf_commander_count=nf_cmds,
    )


def read_vmf_empires_overview(backend: "VmfOverlaySceneBackend") -> VmfEmpiresOverviewSpec:
    """Read current ``emp_info_map_overview`` bounds/scale or derive square bounds from scene geometry."""
    auto = compute_auto_overview_bounds(backend.surface.bounds)
    ent = _find_first_by_classname(backend, "emp_info_map_overview")
    if ent is None:
        return auto

    kvs = _kv_ci(ent)
    has_explicit_bounds = all(k in kvs for k in ("min_bounds_x", "max_bounds_x", "min_bounds_y", "max_bounds_y"))
    has_pos_scale = ("pos_x" in kvs and "pos_y" in kvs and "scale" in kvs)

    if has_explicit_bounds:
        min_x = _float_kv(kvs, "min_bounds_x", auto.min_bounds_x)
        max_x = _float_kv(kvs, "max_bounds_x", auto.max_bounds_x)
        north_y = _float_kv(kvs, "min_bounds_y", auto.min_bounds_y)
        south_y = _float_kv(kvs, "max_bounds_y", auto.max_bounds_y)
        side = max(abs(max_x - min_x), abs(north_y - south_y), 64.0)
        scale = _float_kv(kvs, "scale", side / float(MINIMAP_SIZE_PX))
    elif has_pos_scale:
        min_x = _float_kv(kvs, "pos_x", auto.min_bounds_x)
        north_y = _float_kv(kvs, "pos_y", auto.min_bounds_y)
        scale = max(0.0625, _float_kv(kvs, "scale", auto.scale))
        side = scale * float(MINIMAP_SIZE_PX)
        max_x = round(min_x + side, 2)
        south_y = round(north_y - side, 2)
    else:
        min_x = auto.min_bounds_x
        max_x = auto.max_bounds_x
        north_y = auto.min_bounds_y
        south_y = auto.max_bounds_y
        scale = _float_kv(kvs, "scale", auto.scale)

    return VmfEmpiresOverviewSpec(
        object_id=ent.object_id,
        has_entity=True,
        camera_origin=ent.origin,
        camera_angles=ent.angles,
        min_bounds_x=min_x,
        max_bounds_x=max_x,
        min_bounds_y=north_y,
        max_bounds_y=south_y,
        scale=max(0.0625, scale),
    )


def read_vmf_empires_map_setup(backend: "VmfOverlaySceneBackend") -> VmfEmpiresMapSetup:
    """Return the combined ``emp_info_params`` + ``emp_info_map_overview`` snapshot for *backend*."""
    return VmfEmpiresMapSetup(
        map_name=backend.scene_name,
        params=read_vmf_empires_params(backend),
        overview=read_vmf_empires_overview(backend),
    )


def apply_empires_params_to_overlay(
    backend: "VmfOverlaySceneBackend",
    params: VmfEmpiresParams,
) -> "VmfOverlayDocument":
    """Return a new overlay patching existing ``emp_info_params`` or adding one non-destructively."""
    from .overlay import AddedEntity

    doc = backend.overlay
    kvs = params.to_entity_keyvalues()
    existing = _find_first_by_classname(backend, "emp_info_params")
    if existing is not None:
        if existing.hammer_id is not None:
            return doc.with_entity_set_kv(existing.hammer_id, kvs)
        added = next((e for e in doc.added_entities if e.entity_id == existing.object_id), None)
        if added is not None:
            merged = added.keyvalues_dict()
            merged.update(kvs)
            return doc.with_added_entity(replace(added, keyvalues=tuple(sorted(merged.items()))))

    origin = _safe_interior_origin(backend, z_above_ground=128.0)
    eid = doc.next_added_entity_id()
    ent = AddedEntity(
        entity_id=eid,
        classname="emp_info_params",
        origin=origin,
        angles=(0.0, 0.0, 0.0),
        model="",
        keyvalues=tuple(sorted(kvs.items())),
        kind="overview",
    )
    return doc.with_added_entity(ent)


def apply_empires_overview_to_overlay(
    backend: "VmfOverlaySceneBackend",
    overview: VmfEmpiresOverviewSpec,
) -> "VmfOverlayDocument":
    """Return a new overlay patching existing ``emp_info_map_overview`` or adding one non-destructively."""
    from .overlay import AddedEntity

    doc = backend.overlay
    kvs = overview.to_entity_keyvalues()
    existing = _find_first_by_classname(backend, "emp_info_map_overview")
    if existing is not None:
        if existing.hammer_id is not None:
            nxt = doc.with_entity_set_kv(existing.hammer_id, kvs)
            if existing.origin != overview.camera_origin or existing.angles != overview.camera_angles:
                nxt = nxt.with_entity_move(
                    existing.hammer_id,
                    origin=overview.camera_origin,
                    angles=overview.camera_angles,
                )
            return nxt
        added = next((e for e in doc.added_entities if e.entity_id == existing.object_id), None)
        if added is not None:
            merged = added.keyvalues_dict()
            merged.update(kvs)
            return doc.with_added_entity(
                replace(
                    added,
                    origin=overview.camera_origin,
                    angles=overview.camera_angles,
                    keyvalues=tuple(sorted(merged.items())),
                )
            )

    eid = doc.next_added_entity_id()
    ent = AddedEntity(
        entity_id=eid,
        classname="emp_info_map_overview",
        origin=overview.camera_origin,
        angles=overview.camera_angles,
        model="",
        keyvalues=tuple(sorted(kvs.items())),
        kind="overview",
    )
    return doc.with_added_entity(ent)


def build_vmf_map_config_text(
    map_name: str,
    params: VmfEmpiresParams,
    *,
    extra_lines: str = "",
) -> str:
    """Generate a clean Empires ``cfg/maps/<map>.cfg`` reflecting *params* (plus optional custom lines)."""
    clean = str(map_name or "mapire_map").strip() or "mapire_map"
    lines: list[str] = [
        f"// Empires map configuration for {clean} (exported by Mapire VMF Editor)",
        f"// Auto-executed by the server from cfg/maps/{clean}.cfg",
        "",
        f"// Match mode: {'Commander' if params.commander_enabled else 'Infantry / No Commander'}",
        f"// Tickets: BE={params.be_tickets}, NF={params.nf_tickets} | Resources: BE={params.be_resources}, NF={params.nf_resources}",
        "ef_baseswap 0",
        "emp_sv_refinery_multiplier 1.0",
        "emp_sv_reinforcement_multiplier_be 1.0",
        "emp_sv_reinforcement_multiplier_nf 1.0",
        "emp_sv_resource_multiplier_be 1.0",
        "emp_sv_resource_multiplier_nf 1.0",
        f"emp_sv_vote_commander_time {90 if params.commander_enabled else 0}",
    ]
    if params.time_limit_minutes > 0:
        lines.append(f"mp_timelimit {int(params.time_limit_minutes)}")
    extra = str(extra_lines or "").strip()
    if extra:
        lines.append("")
        lines.append("// Custom map settings")
        lines.append(extra)
    return "\n".join(lines) + "\n"


__all__ = [
    "EMPIRES_ALLOWED_TEAMS_CHOICES",
    "EMPIRES_ENG_RESTRICT_CHOICES",
    "EMPIRES_MAP_THEME_CHOICES",
    "EMPIRES_TURRET_RESTRICT_CHOICES",
    "MINIMAP_SIZE_PX",
    "VmfEmpiresMapSetup",
    "VmfEmpiresOverviewSpec",
    "VmfEmpiresParams",
    "apply_empires_overview_to_overlay",
    "apply_empires_params_to_overlay",
    "build_vmf_map_config_text",
    "compute_auto_overview_bounds",
    "read_vmf_empires_map_setup",
    "read_vmf_empires_overview",
    "read_vmf_empires_params",
]
