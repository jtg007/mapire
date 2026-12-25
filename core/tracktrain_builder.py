"""Pure-core ``func_tracktrain`` + ``path_track`` route builder & Parenting Guardian (Etappe 4c.1).

Builds Source-2013-compliant train, gondola, and cable-car setpieces strictly on top of
existing canonical types (``BrushEntityRecord``, ``ConvexBrush``, ``AddedEntity``):
- **Enforces the Source ``+X`` Law by construction:** when ``motion_kind == "turning_train"``
  (``Fixed Orientation`` flag ``2`` NOT set), the ``func_tracktrain`` carrier ``ConvexBrush``,
  any parented ``prop_dynamic_override``, front ``trigger_hurt``, and ``point_spotlight``
  are ALWAYS built centered on ``origin_hu = waypoints_hu[0]`` strictly along ``+X``
  (``Yaw = 0°``), regardless of the track heading ``waypoints_hu[0] -> waypoints_hu[1]``.
- When ``motion_kind == "fixed_orientation_gondola"``, ``spawnflags |= 2`` is set cleanly.
- Never parents a ``prop_static`` (always emits ``prop_dynamic_override``).
- Guardian checks: ``PROP_STATIC_CANNOT_HAVE_PARENT``, ``TRACKTRAIN_BROKEN_PATH_LINK``,
  ``TRACKTRAIN_MISSING_ORIGIN``, and ``EDICT_BUDGET_WARNING``.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import re
import time
from typing import Any, Iterable, Literal, Mapping, Sequence

from .brush_entities import BrushEntityRecord, next_brush_entity_id, sanitize_brush_entity_connections
from .convex_brush import ConvexBrush, next_convex_brush_id
from .convex_brush_builders import make_box_brush, make_oriented_box_brush
from .convex_brush_commands import ReplaceConvexBrushes
from .convex_brush_uv import TOOL_NODRAW, TOOL_TRIGGER, normalize_brush_material
from .project_state import ProjectState
from .scene.overlay import AddedEntity, VmfOverlayDocument

TracktrainMode = Literal["loop", "ping_pong", "one_way"]
TracktrainMotionKind = Literal["turning_train", "fixed_orientation_gondola"]
TracktrainGuardianCode = Literal[
    "PROP_STATIC_CANNOT_HAVE_PARENT",
    "TRACKTRAIN_BROKEN_PATH_LINK",
    "TRACKTRAIN_MISSING_ORIGIN",
    "EDICT_BUDGET_WARNING",
]

EDICT_HARD_ENGINE_CAP: int = 2048
SAFE_MAP_EDICT_BUDGET: int = 1024
EDICT_WARNING_THRESHOLD: int = 768
SETPIECE_EDICT_WARNING_THRESHOLD: int = 96
MIN_PATH_TRACK_STEP_HU: float = 1.0

_NON_EDICT_CLASSES: frozenset[str] = frozenset(
    (
        "worldspawn", "func_detail", "func_viscluster", "func_occluder",
        "prop_static", "info_overlay", "info_overlay_accessor", "infodecal",
        "light", "light_spot", "light_environment", "env_cubemap",
        "info_lighting", "info_no_dynamic_shadow", "info_null", "sky_camera",
    )
)
_SETPIECE_EDICT_CLASSES: frozenset[str] = frozenset(
    (
        "func_tracktrain", "path_track", "move_rope", "keyframe_rope",
        "prop_dynamic", "prop_dynamic_override", "point_spotlight",
        "func_rotating", "func_movelinear", "func_door", "func_door_rotating",
        "func_precipitation", "trigger_hurt",
    )
)
_PREFIX_CLEAN_RE = re.compile(r"[^a-zA-Z0-9_]+")


class TracktrainError(ValueError):
    """Structured domain validation error for tracktrain construction."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)


def _fmt_num(val: float, decimals: int = 3) -> str:
    v = float(val)
    if abs(v) < 1e-6:
        return "0"
    r = round(v)
    if abs(v - r) <= 1e-5:
        return str(int(r))
    text = f"{v:.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _kv_ci(pairs: Iterable[tuple[str, str]] | Mapping[str, str]) -> dict[str, str]:
    items = pairs.items() if isinstance(pairs, Mapping) else pairs
    return {str(k).strip().lower(): str(v) for k, v in items}


def _sanitize_prefix(raw: str) -> str:
    cleaned = _PREFIX_CLEAN_RE.sub("_", str(raw or "").strip()).strip("_").lower()
    if not cleaned:
        return "train"
    return (f"t_{cleaned}" if cleaned[0].isdigit() else cleaned)[:32]


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _next_entity_id(existing: Sequence[AddedEntity], prefix: str = "ent") -> str:
    used = {e.entity_id for e in existing}
    idx = len(existing) + 1
    while f"{prefix}_{idx:04d}" in used:
        idx += 1
    return f"{prefix}_{idx:04d}"


def _make_aligned_box(
    brush_id: str,
    origin: tuple[float, float, float],
    local_x0: float,
    local_x1: float,
    half_y: float,
    half_z: float,
    *,
    is_turning: bool,
    fixed_yaw_deg: float,
    material: str,
    label: str,
) -> ConvexBrush:
    ox, oy, oz = origin
    if is_turning:
        return make_box_brush(
            brush_id, (ox + local_x0, oy - half_y, oz - half_z), (ox + local_x1, oy + half_y, oz + half_z),
            material=material, target_class="func_detail", auto_nodraw_hidden=False, label=label,
        )
    rad = math.radians(fixed_yaw_deg)
    u_ax = (math.cos(rad), math.sin(rad), 0.0)
    v_ax = (-math.sin(rad), math.cos(rad), 0.0)
    corner = (ox + u_ax[0] * local_x0 - v_ax[0] * half_y, oy + u_ax[1] * local_x0 - v_ax[1] * half_y, oz - half_z)
    return make_oriented_box_brush(
        brush_id, corner, u_ax, v_ax, (0.0, 0.0, 1.0), local_x1 - local_x0, 2.0 * half_y, 2.0 * half_z,
        material=material, target_class="func_detail", auto_nodraw_hidden=False, label=label,
    )


@dataclass(frozen=True)
class TracktrainRouteSpec:
    """Declarative specification for a ``func_tracktrain`` + ``path_track`` route."""

    waypoints_hu: tuple[tuple[float, float, float], ...]
    mode: TracktrainMode = "loop"
    motion_kind: TracktrainMotionKind = "turning_train"
    speed_hu_s: float = 180.0
    start_speed_hu_s: float | None = None
    wheels_hu: float = 64.0
    height_hu: float = 0.0
    bank_deg: float = 0.0
    pause_at_indices: tuple[int, ...] = ()
    pause_delay_s: float = 3.0
    model_path: str = ""
    model_offset_hu: tuple[float, float, float] = (0.0, 0.0, 0.0)
    chassis_size_hu: tuple[float, float, float] = (192.0, 96.0, 64.0)
    chassis_material: str = TOOL_NODRAW
    crush_damage: float = 0.0
    passable: bool = False
    fixed_yaw_deg: float = 0.0
    spotlight_enabled: bool = False
    prefix: str = "train"
    start_sound: str = ""
    move_sound: str = ""
    stop_sound: str = ""

    def normalized(self) -> "TracktrainRouteSpec":
        if len(self.waypoints_hu) < 2:
            raise TracktrainError("TOO_FEW_WAYPOINTS", "Tracktrain route requires at least 2 waypoints_hu.")
        pts: list[tuple[float, float, float]] = []
        for idx, raw_pt in enumerate(self.waypoints_hu):
            if not isinstance(raw_pt, (list, tuple)) or len(raw_pt) != 3:
                raise TracktrainError("INVALID_WAYPOINT", f"Waypoint[{idx}] must be [x, y, z].")
            pt = (float(raw_pt[0]), float(raw_pt[1]), float(raw_pt[2]))
            if not all(math.isfinite(c) for c in pt):
                raise TracktrainError("INVALID_WAYPOINT", f"Waypoint[{idx}] has non-finite coordinates.")
            if pts and _dist3(pts[-1], pt) < MIN_PATH_TRACK_STEP_HU:
                raise TracktrainError("ZERO_DISTANCE_WAYPOINT", f"Waypoint[{idx}] is < {MIN_PATH_TRACK_STEP_HU} HU from prior node.")
            pts.append((round(pt[0], 3), round(pt[1], 3), round(pt[2], 3)))

        mode = str(self.mode or "loop").strip().lower()
        if mode not in ("loop", "ping_pong", "one_way"):
            raise TracktrainError("INVALID_MODE", f"Unsupported tracktrain mode {self.mode!r}.")
        if mode == "loop" and _dist3(pts[-1], pts[0]) < MIN_PATH_TRACK_STEP_HU:
            raise TracktrainError("ZERO_DISTANCE_LOOP_CLOSURE", "Loop waypoints[-1] must be >= 1 HU from waypoints[0].")

        motion = str(self.motion_kind or "turning_train").strip().lower()
        if motion not in ("turning_train", "fixed_orientation_gondola"):
            raise TracktrainError("INVALID_MOTION_KIND", f"Unsupported motion_kind {self.motion_kind!r}.")

        speed = float(self.speed_hu_s)
        start_speed = speed if self.start_speed_hu_s is None else float(self.start_speed_hu_s)
        wheels = float(self.wheels_hu)
        height, bank, pause_s, crush, fyaw = (
            float(self.height_hu), float(self.bank_deg), float(self.pause_delay_s),
            float(self.crush_damage), float(self.fixed_yaw_deg),
        )
        if not all(math.isfinite(v) for v in (speed, start_speed, wheels, height, bank, pause_s, crush, fyaw)):
            raise TracktrainError("INVALID_PARAMS", "Numeric tracktrain parameters must be finite.")
        if speed <= 0.0 or start_speed < 0.0:
            raise TracktrainError("INVALID_SPEED", "speed_hu_s must be > 0 and start_speed_hu_s >= 0.")
        if wheels <= 0.0:
            raise TracktrainError("INVALID_WHEELS", "wheels_hu must be > 0.")
        if pause_s < 0.0 or crush < 0.0:
            raise TracktrainError("INVALID_PARAMS", "pause_delay_s and crush_damage must be >= 0.")
        if len(self.chassis_size_hu) != 3:
            raise TracktrainError("INVALID_CHASSIS_SIZE", "chassis_size_hu must be [length_x, width_y, height_z].")
        csz = tuple(float(v) for v in self.chassis_size_hu)
        if not all(math.isfinite(v) and v >= 4.0 for v in csz):
            raise TracktrainError("INVALID_CHASSIS_SIZE", "All chassis_size_hu dimensions must be >= 4.0 HU.")
        moff = (float(self.model_offset_hu[0]), float(self.model_offset_hu[1]), float(self.model_offset_hu[2]))
        if not all(math.isfinite(v) for v in moff):
            raise TracktrainError("INVALID_MODEL_OFFSET", "model_offset_hu must be finite.")

        pauses: list[int] = []
        for pi in self.pause_at_indices:
            ii = int(pi)
            if ii < 0 or ii >= len(pts):
                raise TracktrainError("INVALID_PAUSE_INDEX", f"pause_at_indices entry {ii} out of range 0..{len(pts) - 1}.")
            if ii not in pauses:
                pauses.append(ii)

        mdl = str(self.model_path or "").strip().replace("\\", "/").lstrip("/")
        return TracktrainRouteSpec(
            waypoints_hu=tuple(pts), mode=mode, motion_kind=motion,  # type: ignore[arg-type]
            speed_hu_s=round(speed, 3), start_speed_hu_s=round(start_speed, 3),
            wheels_hu=round(wheels, 3), height_hu=round(height, 3), bank_deg=round(bank, 3),
            pause_at_indices=tuple(sorted(pauses)), pause_delay_s=round(pause_s, 3),
            model_path=mdl, model_offset_hu=(round(moff[0], 3), round(moff[1], 3), round(moff[2], 3)),
            chassis_size_hu=(round(csz[0], 3), round(csz[1], 3), round(csz[2], 3)),
            chassis_material=normalize_brush_material(self.chassis_material or TOOL_NODRAW),
            crush_damage=0.0 if self.passable else round(crush, 3),
            passable=bool(self.passable), fixed_yaw_deg=round(fyaw, 3),
            spotlight_enabled=bool(self.spotlight_enabled), prefix=_sanitize_prefix(self.prefix),
            start_sound=str(self.start_sound or "").strip(),
            move_sound=str(self.move_sound or "").strip(),
            stop_sound=str(self.stop_sound or "").strip(),
        )


@dataclass(frozen=True)
class TracktrainBuildResult:
    """Structured result of creating a ``func_tracktrain`` + ``path_track`` route."""

    prefix: str
    train_targetname: str
    train_brush_entity_id: str
    chassis_brush_id: str
    path_track_entity_ids: tuple[str, ...]
    path_track_targetnames: tuple[str, ...]
    model_entity_id: str | None = None
    crush_brush_entity_id: str | None = None
    crush_brush_id: str | None = None
    spotlight_entity_id: str | None = None
    mode: TracktrainMode = "loop"
    motion_kind: TracktrainMotionKind = "turning_train"
    origin_hu: tuple[float, float, float] = (0.0, 0.0, 0.0)
    enforced_plus_x_law: bool = True
    added_dynamic_edicts: int = 0
    edict_breakdown: tuple[tuple[str, int], ...] = ()
    next_brushes: tuple[ConvexBrush, ...] = ()
    next_brush_entities: tuple[BrushEntityRecord, ...] = ()
    next_added_entities: tuple[AddedEntity, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "prefix": self.prefix,
            "train_targetname": self.train_targetname,
            "train_brush_entity_id": self.train_brush_entity_id,
            "chassis_brush_id": self.chassis_brush_id,
            "path_track_entity_ids": list(self.path_track_entity_ids),
            "path_track_targetnames": list(self.path_track_targetnames),
            "model_entity_id": self.model_entity_id,
            "crush_brush_entity_id": self.crush_brush_entity_id,
            "crush_brush_id": self.crush_brush_id,
            "spotlight_entity_id": self.spotlight_entity_id,
            "mode": self.mode,
            "motion_kind": self.motion_kind,
            "origin_hu": [round(v, 3) for v in self.origin_hu],
            "enforced_plus_x_law": bool(self.enforced_plus_x_law),
            "added_dynamic_edicts": int(self.added_dynamic_edicts),
            "edict_breakdown": dict(self.edict_breakdown),
        }


def _allocate_unique_prefix(
    base_prefix: str,
    brush_entities: Sequence[BrushEntityRecord],
    added_entities: Sequence[AddedEntity],
    extra_targetnames: Iterable[str],
    n_nodes: int,
) -> str:
    used: set[str] = {str(n).strip().lower() for n in extra_targetnames if str(n).strip()}
    used.update(be.targetname.lower() for be in brush_entities if be.targetname)
    for ae in added_entities:
        tn = _kv_ci(ae.keyvalues).get("targetname", "").strip().lower()
        if tn:
            used.add(tn)
    cand, suffix = base_prefix, 1
    while True:
        probe = {f"{cand}_train", f"{cand}_model", f"{cand}_crush", f"{cand}_spot"}
        probe.update(f"{cand}_track_{i:02d}" for i in range(n_nodes))
        if not (probe & used):
            return cand
        suffix += 1
        cand = f"{base_prefix}_{suffix}"


def build_tracktrain_route_collections(
    brushes: Sequence[ConvexBrush],
    brush_entities: Sequence[BrushEntityRecord],
    added_entities: Sequence[AddedEntity],
    spec: TracktrainRouteSpec,
    *,
    existing_targetnames: Iterable[str] = (),
) -> TracktrainBuildResult:
    """Build all canonical brushes, brush entities, and point entities for a tracktrain route."""
    cfg = spec.normalized()
    n_pts = len(cfg.waypoints_hu)
    prefix = _allocate_unique_prefix(cfg.prefix, brush_entities, added_entities, existing_targetnames, n_pts)
    train_name = f"{prefix}_train"
    track_names = tuple(f"{prefix}_track_{i:02d}" for i in range(n_pts))
    origin = cfg.waypoints_hu[0]
    ox, oy, oz = origin

    cur_brushes, cur_bents, cur_added = list(brushes), list(brush_entities), list(added_entities)
    hl, hw, hh = 0.5 * cfg.chassis_size_hu[0], 0.5 * cfg.chassis_size_hu[1], 0.5 * cfg.chassis_size_hu[2]
    is_turning = cfg.motion_kind == "turning_train"
    spawnflags = (0 if is_turning else 2) | (8 if cfg.passable else 0)
    orient_type = "1" if is_turning else "0"
    yaw_att = 0.0 if is_turning else cfg.fixed_yaw_deg

    # 1) Carrier chassis ConvexBrush + BrushEntityRecord(func_tracktrain) obeying Source +X Law
    train_be_id = next_brush_entity_id(cur_bents)
    chassis_bid = next_convex_brush_id(cur_brushes)
    chassis_brush = replace(
        _make_aligned_box(
            chassis_bid, origin, -hl, hl, hw, hh,
            is_turning=is_turning, fixed_yaw_deg=cfg.fixed_yaw_deg,
            material=cfg.chassis_material, label=f"{train_name}_chassis",
        ),
        brush_entity_id=train_be_id,
    )
    cur_brushes.append(chassis_brush)

    train_props: list[tuple[str, str]] = [
        ("targetname", train_name),
        ("target", track_names[0]),
        ("speed", _fmt_num(cfg.speed_hu_s)),
        ("startspeed", _fmt_num(cfg.start_speed_hu_s if cfg.start_speed_hu_s is not None else cfg.speed_hu_s)),
        ("wheels", _fmt_num(cfg.wheels_hu)),
        ("height", _fmt_num(cfg.height_hu)),
        ("bank", _fmt_num(cfg.bank_deg)),
        ("orientationtype", orient_type),
        ("spawnflags", str(int(spawnflags))),
        ("dmg", _fmt_num(cfg.crush_damage)),
    ]
    for sk, sv in (("StartSound", cfg.start_sound), ("MoveSound", cfg.move_sound), ("StopSound", cfg.stop_sound)):
        if sv:
            train_props.append((sk, sv))
    cur_bents.append(
        BrushEntityRecord(brush_entity_id=train_be_id, classname="func_tracktrain", properties=tuple(train_props), origin_hu=origin)
    )
    edict_counts: list[tuple[str, int]] = [("func_tracktrain", 1)]

    # 2) Optional front crush trigger_hurt (drivable tracks when crush_damage > 0 and not passable)
    crush_be_id: str | None = None
    crush_bid: str | None = None
    if cfg.crush_damage > 0.0 and not cfg.passable:
        crush_be_id = next_brush_entity_id(cur_bents)
        crush_bid = next_convex_brush_id(cur_brushes)
        cur_brushes.append(
            replace(
                _make_aligned_box(
                    crush_bid, origin, hl, hl + 24.0, hw, hh,
                    is_turning=is_turning, fixed_yaw_deg=cfg.fixed_yaw_deg,
                    material=TOOL_TRIGGER, label=f"{prefix}_crush",
                ),
                brush_entity_id=crush_be_id,
            )
        )
        cur_bents.append(
            BrushEntityRecord(
                brush_entity_id=crush_be_id, classname="trigger_hurt", origin_hu=origin,
                properties=(
                    ("targetname", f"{prefix}_crush"), ("parentname", train_name),
                    ("damage", _fmt_num(cfg.crush_damage)),
                    ("damagecap", _fmt_num(max(cfg.crush_damage * 2.0, 200.0))),
                    ("damagetype", "1"), ("spawnflags", "1"),
                ),
            )
        )
        edict_counts.append(("trigger_hurt", 1))

    # 3) path_track chain (deterministic targetnames + mode/pause Entity I/O)
    path_ids: list[str] = []
    pause_set = set(cfg.pause_at_indices)
    for idx, pt in enumerate(cfg.waypoints_hu):
        eid = _next_entity_id(cur_added, prefix="pt")
        nxt_target = track_names[(idx + 1) % n_pts] if cfg.mode == "loop" else (track_names[idx + 1] if idx + 1 < n_pts else "")
        kvs: list[tuple[str, str]] = [("targetname", track_names[idx]), ("orientationtype", orient_type)]
        if nxt_target:
            kvs.append(("target", nxt_target))
        raw_conns: list[tuple[str, str]] = []
        if cfg.mode == "ping_pong" and idx == n_pts - 1:
            if cfg.pause_delay_s > 0.0:
                raw_conns.append(("OnPass", f"{train_name},Stop,,0,-1"))
            raw_conns.append(("OnPass", f"{train_name},StartBackward,,{_fmt_num(cfg.pause_delay_s)},-1"))
        elif cfg.mode == "ping_pong" and idx == 0:
            if cfg.pause_delay_s > 0.0:
                raw_conns.append(("OnPass", f"{train_name},Stop,,0,-1"))
            raw_conns.append(("OnPass", f"{train_name},StartForward,,{_fmt_num(cfg.pause_delay_s)},-1"))
        elif idx in pause_set and cfg.pause_delay_s > 0.0:
            raw_conns.append(("OnPass", f"{train_name},Stop,,0,-1"))
            raw_conns.append(("OnPass", f"{train_name},Resume,,{_fmt_num(cfg.pause_delay_s)},-1"))
        cur_added.append(
            AddedEntity(
                entity_id=eid, classname="path_track", origin=pt, angles=(0.0, 0.0, 0.0),
                keyvalues=tuple(kvs), kind="entity", connections=sanitize_brush_entity_connections(raw_conns),
            )
        )
        path_ids.append(eid)
    edict_counts.append(("path_track", len(path_ids)))

    # 4) Optional visual model -> ALWAYS prop_dynamic_override with parentname (NEVER prop_static!)
    model_eid: str | None = None
    if cfg.model_path:
        model_eid = _next_entity_id(cur_added, prefix="trmdl")
        mx_off, my_off, mz_off = cfg.model_offset_hu
        if is_turning:
            mdl_orig = (round(ox + mx_off, 3), round(oy + my_off, 3), round(oz + mz_off, 3))
        else:
            rad = math.radians(yaw_att)
            mdl_orig = (
                round(ox + mx_off * math.cos(rad) - my_off * math.sin(rad), 3),
                round(oy + mx_off * math.sin(rad) + my_off * math.cos(rad), 3),
                round(oz + mz_off, 3),
            )
        cur_added.append(
            AddedEntity(
                entity_id=model_eid, classname="prop_dynamic_override", origin=mdl_orig,
                angles=(0.0, yaw_att, 0.0), model=cfg.model_path, kind="prop",
                keyvalues=(
                    ("targetname", f"{prefix}_model"), ("parentname", train_name),
                    ("solid", "0" if cfg.passable else "6"),
                    ("DisableBoneFollowers", "1"), ("disableshadows", "0"),
                ),
            )
        )
        edict_counts.append(("prop_dynamic_override", 1))

    # 5) Optional front point_spotlight aligned along +X (or gondola yaw)
    spot_eid: str | None = None
    if cfg.spotlight_enabled:
        spot_eid = _next_entity_id(cur_added, prefix="trspot")
        rad = math.radians(yaw_att)
        spot_orig = (
            round(ox + (hl + 4.0 if is_turning else math.cos(rad) * (hl + 4.0)), 3),
            round(oy + (0.0 if is_turning else math.sin(rad) * (hl + 4.0)), 3),
            round(oz, 3),
        )
        cur_added.append(
            AddedEntity(
                entity_id=spot_eid, classname="point_spotlight", origin=spot_orig,
                angles=(0.0, yaw_att, 0.0), kind="entity",
                keyvalues=(
                    ("targetname", f"{prefix}_spot"), ("parentname", train_name),
                    ("spotlightlength", "512"), ("spotlightwidth", "64"),
                    ("rendercolor", "255 244 214"), ("spawnflags", "1"),
                ),
            )
        )
        edict_counts.append(("point_spotlight", 1))

    return TracktrainBuildResult(
        prefix=prefix, train_targetname=train_name, train_brush_entity_id=train_be_id,
        chassis_brush_id=chassis_bid, path_track_entity_ids=tuple(path_ids),
        path_track_targetnames=track_names, model_entity_id=model_eid,
        crush_brush_entity_id=crush_be_id, crush_brush_id=crush_bid,
        spotlight_entity_id=spot_eid, mode=cfg.mode, motion_kind=cfg.motion_kind,
        origin_hu=origin, enforced_plus_x_law=is_turning,
        added_dynamic_edicts=sum(cnt for _c, cnt in edict_counts),
        edict_breakdown=tuple(edict_counts),
        next_brushes=tuple(cur_brushes), next_brush_entities=tuple(cur_bents),
        next_added_entities=tuple(cur_added),
    )


def build_tracktrain_route_for_vmf(
    doc: VmfOverlayDocument,
    spec: TracktrainRouteSpec,
    *,
    base_objects: Sequence[Any] = (),
) -> tuple[VmfOverlayDocument, TracktrainBuildResult]:
    """Create a complete tracktrain route on a :class:`VmfOverlayDocument` (1 atomic Undo)."""
    base_names = [_kv_ci(getattr(o, "kv", ())).get("targetname", "") for o in base_objects]
    res = build_tracktrain_route_collections(
        doc.convex_brushes, doc.brush_entities, doc.added_entities, spec, existing_targetnames=base_names,
    )
    nxt = replace(
        doc.with_brushes_and_entities(res.next_brushes, res.next_brush_entities),
        added_entities=res.next_added_entities,
    )
    return nxt, res


def build_tracktrain_route_for_procedural(
    state: ProjectState,
    spec: TracktrainRouteSpec,
) -> tuple[ReplaceConvexBrushes, ProjectState, TracktrainBuildResult]:
    """Create a complete tracktrain route on a procedural :class:`ProjectState` (1 atomic Undo)."""
    res = build_tracktrain_route_collections(state.convex_brushes, state.brush_entities, state.added_entities, spec)
    cmd = ReplaceConvexBrushes(
        brushes=res.next_brushes, brush_entities=res.next_brush_entities, added_entities=res.next_added_entities,
    )
    return cmd, cmd.apply(state), res


# ---------------------------------------------------------------------------
# Tracktrain- & Parenting-Guardian (Etappe 4c.1.2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TracktrainGuardianFinding:
    """Single Source tracktrain/parenting/edict diagnostic finding."""

    code: TracktrainGuardianCode
    severity: Literal["error", "warning"]
    entity_id: str
    classname: str
    message: str
    origin_hu: tuple[float, float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code, "severity": self.severity, "entity_id": self.entity_id,
            "classname": self.classname, "message": self.message,
            "origin_hu": [round(v, 2) for v in self.origin_hu] if self.origin_hu is not None else None,
        }


@dataclass(frozen=True)
class TracktrainGuardianReport:
    """Aggregated report for Tracktrain, Parenting, and Dynamic Edict Budget checks."""

    findings: tuple[TracktrainGuardianFinding, ...] = ()
    tracktrain_count: int = 0
    path_track_count: int = 0
    total_dynamic_edicts: int = 0
    setpiece_dynamic_edicts: int = 0
    safe_edict_budget: int = SAFE_MAP_EDICT_BUDGET
    elapsed_ms: float = 0.0

    @property
    def issue_count(self) -> int:
        return len(self.findings)

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "error")

    def to_dict(self) -> dict[str, Any]:
        return {
            "issue_count": self.issue_count, "error_count": self.error_count,
            "tracktrain_count": int(self.tracktrain_count), "path_track_count": int(self.path_track_count),
            "total_dynamic_edicts": int(self.total_dynamic_edicts),
            "setpiece_dynamic_edicts": int(self.setpiece_dynamic_edicts),
            "safe_edict_budget": int(self.safe_edict_budget),
            "elapsed_ms": round(float(self.elapsed_ms), 3),
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True)
class _EntityAuditNode:
    entity_id: str
    classname: str
    origin_hu: tuple[float, float, float] | None
    kvs: Mapping[str, str]


def scan_tracktrain_and_parenting(
    *,
    point_entities: Sequence[_EntityAuditNode],
    brush_entities: Sequence[_EntityAuditNode],
    edict_warning_threshold: int = EDICT_WARNING_THRESHOLD,
    setpiece_edict_warning_threshold: int = SETPIECE_EDICT_WARNING_THRESHOLD,
) -> TracktrainGuardianReport:
    """Audit all point and brush entities for Source tracktrain, parenting & edict hazards."""
    t0 = time.perf_counter()
    findings: list[TracktrainGuardianFinding] = []
    path_tracks_by_name: dict[str, list[_EntityAuditNode]] = {}
    path_track_nodes: list[_EntityAuditNode] = []
    tracktrains: list[_EntityAuditNode] = []
    total_edicts = 0
    setpiece_edicts = 0

    for node in (*point_entities, *brush_entities):
        cl = node.classname.strip().lower()
        if not cl:
            continue
        if cl not in _NON_EDICT_CLASSES:
            total_edicts += 1
        if cl in _SETPIECE_EDICT_CLASSES:
            setpiece_edicts += 1
        if cl == "prop_static":
            parent = str(node.kvs.get("parentname", "") or "").strip()
            if parent:
                findings.append(
                    TracktrainGuardianFinding(
                        code="PROP_STATIC_CANNOT_HAVE_PARENT", severity="error",
                        entity_id=node.entity_id, classname="prop_static", origin_hu=node.origin_hu,
                        message=f"prop_static '{node.entity_id}' has parentname='{parent}' — convert to prop_dynamic_override.",
                    )
                )
        elif cl == "path_track":
            path_track_nodes.append(node)
            tname = str(node.kvs.get("targetname", "") or "").strip().lower()
            if tname:
                path_tracks_by_name.setdefault(tname, []).append(node)
        elif cl == "func_tracktrain":
            tracktrains.append(node)

    for tr in tracktrains:
        if tr.origin_hu is None:
            findings.append(
                TracktrainGuardianFinding(
                    code="TRACKTRAIN_MISSING_ORIGIN", severity="error",
                    entity_id=tr.entity_id, classname="func_tracktrain", origin_hu=None,
                    message=f"func_tracktrain '{tr.entity_id}' is missing explicit origin_hu.",
                )
            )
        target = str(tr.kvs.get("target", "") or "").strip()
        if not target or target.lower() not in path_tracks_by_name:
            findings.append(
                TracktrainGuardianFinding(
                    code="TRACKTRAIN_BROKEN_PATH_LINK", severity="error",
                    entity_id=tr.entity_id, classname="func_tracktrain", origin_hu=tr.origin_hu,
                    message=f"func_tracktrain '{tr.entity_id}' target='{target}' does not resolve to any path_track.",
                )
            )

    for pt in path_track_nodes:
        for link_key in ("target", "altpath"):
            dest_name = str(pt.kvs.get(link_key, "") or "").strip()
            if not dest_name:
                continue
            dest_nodes = path_tracks_by_name.get(dest_name.lower())
            if not dest_nodes:
                findings.append(
                    TracktrainGuardianFinding(
                        code="TRACKTRAIN_BROKEN_PATH_LINK", severity="error",
                        entity_id=pt.entity_id, classname="path_track", origin_hu=pt.origin_hu,
                        message=f"path_track '{pt.entity_id}' {link_key}='{dest_name}' points to missing path_track.",
                    )
                )
                continue
            if pt.origin_hu is not None:
                for dn in dest_nodes:
                    if dn.origin_hu is not None and _dist3(pt.origin_hu, dn.origin_hu) < MIN_PATH_TRACK_STEP_HU:
                        findings.append(
                            TracktrainGuardianFinding(
                                code="TRACKTRAIN_BROKEN_PATH_LINK", severity="error",
                                entity_id=pt.entity_id, classname="path_track", origin_hu=pt.origin_hu,
                                message=f"path_track '{pt.entity_id}' {link_key}='{dest_name}' is < {MIN_PATH_TRACK_STEP_HU:g} HU away (zero-distance duplicate).",
                            )
                        )
                        break

    if total_edicts > int(edict_warning_threshold) or setpiece_edicts > int(setpiece_edict_warning_threshold):
        sev: Literal["error", "warning"] = "error" if total_edicts > SAFE_MAP_EDICT_BUDGET else "warning"
        findings.append(
            TracktrainGuardianFinding(
                code="EDICT_BUDGET_WARNING", severity=sev,
                entity_id="world:edict_budget", classname="worldspawn", origin_hu=None,
                message=f"Dynamic server edicts: {total_edicts}/{SAFE_MAP_EDICT_BUDGET} Empires 40p safe budget (setpieces: {setpiece_edicts}).",
            )
        )

    return TracktrainGuardianReport(
        findings=tuple(findings), tracktrain_count=len(tracktrains), path_track_count=len(path_track_nodes),
        total_dynamic_edicts=total_edicts, setpiece_dynamic_edicts=setpiece_edicts,
        safe_edict_budget=SAFE_MAP_EDICT_BUDGET, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def scan_tracktrain_and_parenting_for_vmf(
    backend: Any,
    *,
    doc_override: VmfOverlayDocument | None = None,
    edict_warning_threshold: int = EDICT_WARNING_THRESHOLD,
    setpiece_edict_warning_threshold: int = SETPIECE_EDICT_WARNING_THRESHOLD,
) -> TracktrainGuardianReport:
    """Run Tracktrain & Parenting Guardian on a :class:`VmfOverlaySceneBackend`."""
    doc = doc_override if doc_override is not None else backend.overlay
    point_nodes: list[_EntityAuditNode] = []
    brush_nodes: list[_EntityAuditNode] = []

    if doc_override is None:
        src_objs = backend.objects.active_objects()
    else:
        del_hids = {ov.hammer_id for ov in doc.entity_overrides if ov.op == "delete"}
        src_objs = tuple(o for o in backend.base_data.objects if o.hammer_id is None or o.hammer_id not in del_hids)
        for added in doc.added_entities:
            point_nodes.append(
                _EntityAuditNode(
                    added.entity_id, added.classname.strip().lower(),
                    (float(added.origin[0]), float(added.origin[1]), float(added.origin[2])),
                    _kv_ci(added.keyvalues),
                )
            )

    for obj in src_objs:
        cl = str(obj.classname or "").strip().lower()
        kvs = _kv_ci(getattr(obj, "kv", ()))
        orig = (float(obj.origin[0]), float(obj.origin[1]), float(obj.origin[2]))
        if cl == "func_tracktrain":
            has_explicit_orig = ("origin" in kvs) or (obj.hammer_id is None)
            brush_nodes.append(_EntityAuditNode(str(obj.object_id), cl, orig if has_explicit_orig else None, kvs))
        else:
            point_nodes.append(_EntityAuditNode(str(obj.object_id), cl, orig, kvs))

    seen_bents = {n.entity_id for n in brush_nodes}
    for bent in doc.brush_entities:
        if bent.brush_entity_id not in seen_bents:
            brush_nodes.append(_EntityAuditNode(bent.brush_entity_id, bent.classname.strip().lower(), bent.origin_hu, _kv_ci(bent.properties)))

    return scan_tracktrain_and_parenting(
        point_entities=point_nodes, brush_entities=brush_nodes,
        edict_warning_threshold=edict_warning_threshold,
        setpiece_edict_warning_threshold=setpiece_edict_warning_threshold,
    )


def scan_tracktrain_and_parenting_for_procedural(
    state: ProjectState,
    *,
    edict_warning_threshold: int = EDICT_WARNING_THRESHOLD,
    setpiece_edict_warning_threshold: int = SETPIECE_EDICT_WARNING_THRESHOLD,
) -> TracktrainGuardianReport:
    """Run Tracktrain & Parenting Guardian on a procedural :class:`ProjectState`."""
    point_nodes = [
        _EntityAuditNode(
            ent.entity_id, ent.classname.strip().lower(),
            (float(ent.origin[0]), float(ent.origin[1]), float(ent.origin[2])),
            _kv_ci(ent.keyvalues),
        )
        for ent in getattr(state, "added_entities", ())
    ]
    brush_nodes = [
        _EntityAuditNode(bent.brush_entity_id, bent.classname.strip().lower(), bent.origin_hu, _kv_ci(bent.properties))
        for bent in getattr(state, "brush_entities", ())
    ]
    return scan_tracktrain_and_parenting(
        point_entities=point_nodes, brush_entities=brush_nodes,
        edict_warning_threshold=edict_warning_threshold,
        setpiece_edict_warning_threshold=setpiece_edict_warning_threshold,
    )


# ---------------------------------------------------------------------------
# Pure-Core 3D Overlay Render Data Extractor (path_track lines & +X bow arrow)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrackSegmentRenderSpec:
    """One directed ``path_track -> target`` edge for 3D viewport rendering."""

    start_hu: tuple[float, float, float]
    end_hu: tuple[float, float, float]
    is_altpath: bool = False


@dataclass(frozen=True)
class TracktrainBowRenderSpec:
    """``func_tracktrain`` origin + forward bow vector (``+X`` for turning trains)."""

    entity_id: str
    origin_hu: tuple[float, float, float]
    forward_dir: tuple[float, float, float]
    length_hu: float
    is_fixed_orientation: bool


def extract_tracktrain_render_data(
    *,
    point_entities: Sequence[tuple[str, str, tuple[float, float, float], Mapping[str, str]]],
    brush_entities: Sequence[BrushEntityRecord],
    brushes: Sequence[ConvexBrush] = (),
) -> tuple[tuple[TrackSegmentRenderSpec, ...], tuple[tuple[float, float, float], ...], tuple[TracktrainBowRenderSpec, ...]]:
    """Extract directed ``path_track`` links, node origins, and ``func_tracktrain`` ``+X`` bow poses."""
    by_name: dict[str, tuple[float, float, float]] = {}
    tracks: list[tuple[tuple[float, float, float], Mapping[str, str]]] = []
    nodes_xyz: list[tuple[float, float, float]] = []

    for _eid, cname, orig, kvs in point_entities:
        if cname.strip().lower() != "path_track":
            continue
        p = (float(orig[0]), float(orig[1]), float(orig[2]))
        nodes_xyz.append(p)
        tracks.append((p, kvs))
        tn = str(kvs.get("targetname", "") or "").strip().lower()
        if tn and tn not in by_name:
            by_name[tn] = p

    segments: list[TrackSegmentRenderSpec] = []
    for p, kvs in tracks:
        for key, is_alt in (("target", False), ("altpath", True)):
            dest = str(kvs.get(key, "") or "").strip().lower()
            if dest and dest in by_name and _dist3(p, by_name[dest]) >= 0.5:
                segments.append(TrackSegmentRenderSpec(start_hu=p, end_hu=by_name[dest], is_altpath=is_alt))

    brushes_by_ent: dict[str, list[ConvexBrush]] = {}
    for br in brushes:
        if br.brush_entity_id:
            brushes_by_ent.setdefault(br.brush_entity_id, []).append(br)

    bows: list[TracktrainBowRenderSpec] = []
    for be in brush_entities:
        if be.classname.strip().lower() != "func_tracktrain":
            continue
        members = brushes_by_ent.get(be.brush_entity_id, ())
        orig = be.origin_hu or (members[0].origin if members else None)
        if orig is None:
            continue
        try:
            sf = int(round(float(be.get_property("spawnflags", "0") or "0")))
        except ValueError:
            sf = 0
        fixed = bool(sf & 2) or (be.get_property("orientationtype", "").strip() == "0")
        half_len = (
            max(48.0, 0.5 * max(max(float(b.bounds_max[0] - b.bounds_min[0]), float(b.bounds_max[1] - b.bounds_min[1])) for b in members))
            if members else 96.0
        )
        bows.append(
            TracktrainBowRenderSpec(
                entity_id=be.brush_entity_id,
                origin_hu=(float(orig[0]), float(orig[1]), float(orig[2])),
                forward_dir=(1.0, 0.0, 0.0),
                length_hu=half_len + 40.0,
                is_fixed_orientation=fixed,
            )
        )
    return tuple(segments), tuple(nodes_xyz), tuple(bows)


__all__ = [
    "EDICT_HARD_ENGINE_CAP", "EDICT_WARNING_THRESHOLD", "MIN_PATH_TRACK_STEP_HU",
    "SAFE_MAP_EDICT_BUDGET", "SETPIECE_EDICT_WARNING_THRESHOLD",
    "TrackSegmentRenderSpec", "TracktrainBowRenderSpec", "TracktrainBuildResult",
    "TracktrainError", "TracktrainGuardianCode", "TracktrainGuardianFinding",
    "TracktrainGuardianReport", "TracktrainMode", "TracktrainMotionKind",
    "TracktrainRouteSpec", "build_tracktrain_route_collections",
    "build_tracktrain_route_for_procedural", "build_tracktrain_route_for_vmf",
    "extract_tracktrain_render_data", "scan_tracktrain_and_parenting",
    "scan_tracktrain_and_parenting_for_procedural", "scan_tracktrain_and_parenting_for_vmf",
]
