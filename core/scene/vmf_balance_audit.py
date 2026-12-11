"""Pure-core VMF Spawn Stuck (3D BVH), 32v32 Balance Audit & Mirror-Symmetry Placement (VMF 4d).

Pure Python + NumPy only — zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING, Any, Literal, Sequence

from .interfaces import SceneObject
from .vmf_math import aabb_overlaps as _aabb_overlaps, kv_ci as _kv_ci

if TYPE_CHECKING:
    from .overlay import AddedEntity, VmfOverlayDocument
    from .vmf_backend import VmfOverlaySceneBackend

SPAWN_TARGET_PER_TEAM_32V32 = 32
PLAYER_HULL_HALF_XY_HU = 16.0
PLAYER_HULL_HEIGHT_HU = 72.0
SPAWN_FLOOR_TOLERANCE_HU = 2.5
SPAWN_MAX_FLOAT_HU = 64.0
CONTESTED_DELTA_TOLERANCE_HU = 256.0

SpawnAuditStatus = Literal[
    "ok",
    "stuck_in_geometry",
    "stuck_in_prop",
    "overlapping_spawn",
    "floating",
    "void",
]
MirrorMode = Literal["mirror_x", "mirror_y", "point_180", "custom_line"]

_BE_SPAWN_CLASSES = frozenset({"emp_info_player_imp", "info_player_imp"})
_NF_SPAWN_CLASSES = frozenset({"emp_info_player_nf", "info_player_nf"})


def _spawn_faction(obj: SceneObject) -> str | None:
    cl = obj.classname.strip().lower()
    if cl in _BE_SPAWN_CLASSES:
        return "BE"
    if cl in _NF_SPAWN_CLASSES:
        return "NF"
    if obj.kind == "spawn" and obj.faction in ("BE", "NF"):
        return obj.faction
    return None


def _is_spawn_enabled(obj: SceneObject) -> bool:
    kvs = _kv_ci(obj)
    raw = kvs.get("spawnenabled")
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in ("0", "false", "no")


def _prop_world_aabb(obj: SceneObject) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    if obj.kind not in ("prop", "building", "crate", "resource_prop"):
        return None
    kvs = _kv_ci(obj)
    if kvs.get("solid", "").strip() == "0":
        return None
    if obj.bounds_min is None or obj.bounds_max is None:
        return None
    ox, oy, oz = obj.origin
    # Conservative rotated XY half-extent so yawed props are still detected cleanly.
    bmin = obj.bounds_min
    bmax = obj.bounds_max
    rx = max(abs(bmin[0]), abs(bmax[0]))
    ry = max(abs(bmin[1]), abs(bmax[1]))
    rad = math.hypot(rx, ry) * 0.72
    return (
        (ox - rad, oy - rad, oz + bmin[2]),
        (ox + rad, oy + rad, oz + bmax[2]),
    )


@dataclass(frozen=True)
class SpawnAuditItem:
    """3D-BVH stuck/clearance audit result for one team spawn entity."""

    object_id: str
    classname: str
    faction: str
    origin: tuple[float, float, float]
    enabled: bool
    status: SpawnAuditStatus
    ground_z: float | None = None
    clearance_z_hu: float | None = None
    detail: str = ""

    @property
    def is_issue(self) -> bool:
        return self.status != "ok"


@dataclass(frozen=True)
class BalanceDistanceRow:
    """BE-vs.-NF distance comparison for one resource node or capture point."""

    object_id: str
    kind: Literal["resource", "cap_point"]
    label: str
    origin: tuple[float, float, float]
    be_distance_hu: float | None
    nf_distance_hu: float | None
    delta_hu: float | None  # be_distance - nf_distance (negative = BE closer, positive = NF closer)
    closer_team: Literal["BE", "NF", "Contested", "Unknown"] = "Unknown"


@dataclass(frozen=True)
class VmfBalanceAuditReport:
    """Complete spawn-stuck, 32v32 readiness, and BE-vs.-NF objective balance audit for a VMF."""

    be_spawn_count: int
    nf_spawn_count: int
    be_enabled_spawns: int
    nf_enabled_spawns: int
    spawn_items: tuple[SpawnAuditItem, ...]
    be_anchor_origin: tuple[float, float, float] | None
    nf_anchor_origin: tuple[float, float, float] | None
    be_anchor_source: str
    nf_anchor_source: str
    resource_rows: tuple[BalanceDistanceRow, ...]
    cap_point_rows: tuple[BalanceDistanceRow, ...]
    be_closer_resources: int = 0
    nf_closer_resources: int = 0
    contested_resources: int = 0
    be_closer_caps: int = 0
    nf_closer_caps: int = 0
    contested_caps: int = 0
    mean_be_resource_hu: float | None = None
    mean_nf_resource_hu: float | None = None
    mean_be_cap_hu: float | None = None
    mean_nf_cap_hu: float | None = None
    resource_asymmetry_pct: float | None = None
    cap_asymmetry_pct: float | None = None
    warnings: tuple[str, ...] = ()

    @property
    def stuck_spawns(self) -> tuple[SpawnAuditItem, ...]:
        return tuple(s for s in self.spawn_items if s.is_issue)

    @property
    def ready_32v32(self) -> bool:
        return (
            self.be_spawn_count >= SPAWN_TARGET_PER_TEAM_32V32
            and self.nf_spawn_count >= SPAWN_TARGET_PER_TEAM_32V32
            and not any(s.status in ("stuck_in_geometry", "stuck_in_prop", "void") for s in self.spawn_items)
        )

    def format_summary(self) -> str:
        stuck = len(self.stuck_spawns)
        status = "32v32 READY" if self.ready_32v32 else "NEEDS ATTENTION"
        res_txt = (
            f"Res {self.be_closer_resources}BE/{self.contested_resources}=/{self.nf_closer_resources}NF"
            if self.resource_rows
            else "Res 0"
        )
        cap_txt = (
            f"Flags {self.be_closer_caps}BE/{self.contested_caps}=/{self.nf_closer_caps}NF"
            if self.cap_point_rows
            else "Flags 0"
        )
        return (
            f"[{status}] Spawns BE {self.be_spawn_count}/{SPAWN_TARGET_PER_TEAM_32V32} · "
            f"NF {self.nf_spawn_count}/{SPAWN_TARGET_PER_TEAM_32V32} · "
            f"Issues: {stuck} · {res_txt} · {cap_txt}"
        )


def _resolve_team_anchor(
    active_objs: Sequence[SceneObject],
    faction: str,
) -> tuple[tuple[float, float, float] | None, str]:
    cmd_cls = "emp_imp_commander" if faction == "BE" else "emp_nf_commander"
    for obj in active_objs:
        if obj.classname.strip().lower() == cmd_cls:
            return obj.origin, f"{faction} Commander"

    rax_cls = "emp_building_imp_barracks" if faction == "BE" else "emp_building_nf_barracks"
    raxes = [o for o in active_objs if o.classname.strip().lower() == rax_cls]
    if raxes:
        mx = sum(o.origin[0] for o in raxes) / len(raxes)
        my = sum(o.origin[1] for o in raxes) / len(raxes)
        mz = sum(o.origin[2] for o in raxes) / len(raxes)
        return (mx, my, mz), f"{faction} Barracks ({len(raxes)})"

    spawns = [o for o in active_objs if _spawn_faction(o) == faction]
    if spawns:
        mx = sum(o.origin[0] for o in spawns) / len(spawns)
        my = sum(o.origin[1] for o in spawns) / len(spawns)
        mz = sum(o.origin[2] for o in spawns) / len(spawns)
        return (mx, my, mz), f"{faction} Spawns ({len(spawns)})"

    return None, "None"


def _dist_2d(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def audit_vmf_spawns_and_balance_from_snapshot(
    active_objs: Sequence[SceneObject],
    bvh: Any,
) -> VmfBalanceAuditReport:
    """Run 3D-BVH stuck-spawn checks, 32v32 team-spawn counts, and BE-vs.-NF distances from immutable inputs."""
    # Gather solid props for prop-overlap spawn checks
    prop_aabbs: list[tuple[str, str, tuple[float, float, float], tuple[float, float, float]]] = []
    for obj in active_objs:
        aabb = _prop_world_aabb(obj)
        if aabb is not None:
            prop_aabbs.append((obj.object_id, obj.label or obj.classname, aabb[0], aabb[1]))

    spawns: list[tuple[SceneObject, str]] = []
    for obj in active_objs:
        fac = _spawn_faction(obj)
        if fac is not None:
            spawns.append((obj, fac))

    spawn_items: list[SpawnAuditItem] = []
    be_total = 0
    nf_total = 0
    be_enabled = 0
    nf_enabled = 0

    for idx, (sp, fac) in enumerate(spawns):
        en = _is_spawn_enabled(sp)
        if fac == "BE":
            be_total += 1
            if en:
                be_enabled += 1
        else:
            nf_total += 1
            if en:
                nf_enabled += 1

        ox, oy, oz = float(sp.origin[0]), float(sp.origin[1]), float(sp.origin[2])
        hit = bvh.sample_ground(ox, oy, ref_z=oz + 36.0)
        gz = float(hit.z) if hit is not None else None
        clearance = (oz - gz) if gz is not None else None

        status: SpawnAuditStatus = "ok"
        detail = f"Clear (Z+{clearance:.0f} HU above floor)" if clearance is not None else "Clear"

        # 1) Check void / missing floor
        if gz is None:
            status = "void"
            detail = "No solid floor found underneath spawn (void drop)."
        # 2) Check embedded below floor
        elif clearance is not None and clearance < -SPAWN_FLOOR_TOLERANCE_HU:
            status = "stuck_in_geometry"
            detail = f"Embedded {-clearance:.1f} HU below ground surface (Z={oz:.0f} < floor {gz:.0f})."
        else:
            # 3) Check 3D BVH hull obstruction from [z + 4, z + 72] plus enclosed-solid check
            solid_blocked, water_blocked = bvh.query_aabb_obstructions(
                ox - PLAYER_HULL_HALF_XY_HU,
                oy - PLAYER_HULL_HALF_XY_HU,
                oz + 4.0,
                ox + PLAYER_HULL_HALF_XY_HU,
                oy + PLAYER_HULL_HALF_XY_HU,
                oz + PLAYER_HULL_HEIGHT_HU,
                ground_z=gz,
                origin_x=ox,
                origin_y=oy,
                ground_lift_hu=4.0,
            )
            enclosed_hit = (
                None
                if (solid_blocked or water_blocked)
                else bvh.raycast((ox, oy, oz + 36.0), (0.0, 0.0, 1.0), 4096.0)
            )
            inside_solid = enclosed_hit is not None and float(enclosed_hit.normal[2]) > 0.25
            if solid_blocked or inside_solid:
                status = "stuck_in_geometry"
                detail = (
                    f"Spawn enclosed inside solid {enclosed_hit.surface_kind} brush (top at Z={enclosed_hit.z:.0f})."
                    if inside_solid and enclosed_hit is not None
                    else f"32×32×72 player hull intersects solid geometry around Z={oz:.0f}..{oz + PLAYER_HULL_HEIGHT_HU:.0f}."
                )
            elif water_blocked:
                status = "stuck_in_geometry"
                detail = f"Spawn player hull is submerged in water at Z={oz:.0f}."
            else:
                # 4) Check solid prop intersection
                prop_min = (ox - PLAYER_HULL_HALF_XY_HU, oy - PLAYER_HULL_HALF_XY_HU, oz + 2.0)
                prop_max = (ox + PLAYER_HULL_HALF_XY_HU, oy + PLAYER_HULL_HALF_XY_HU, oz + PLAYER_HULL_HEIGHT_HU)
                hit_prop = next(
                    (
                        lbl
                        for _pid, lbl, pmin, pmax in prop_aabbs
                        if _aabb_overlaps(prop_min, prop_max, pmin, pmax)
                    ),
                    None,
                )
                if hit_prop is not None:
                    status = "stuck_in_prop"
                    detail = f"Player hull overlaps solid prop/building '{hit_prop}'."
                else:
                    # 5) Check overlapping sibling spawns
                    overlap_id = None
                    for jdx, (other, _ofac) in enumerate(spawns):
                        if jdx == idx:
                            continue
                        if (
                            abs(ox - other.origin[0]) < 2.0 * PLAYER_HULL_HALF_XY_HU
                            and abs(oy - other.origin[1]) < 2.0 * PLAYER_HULL_HALF_XY_HU
                            and abs(oz - other.origin[2]) < PLAYER_HULL_HEIGHT_HU
                        ):
                            overlap_id = other.object_id
                            break
                    if overlap_id is not None:
                        status = "overlapping_spawn"
                        detail = f"Player hull overlaps spawn '{overlap_id}'."
                    elif clearance is not None and clearance > SPAWN_MAX_FLOAT_HU:
                        status = "floating"
                        detail = f"Floating {clearance:.0f} HU above floor (> {SPAWN_MAX_FLOAT_HU:.0f} HU)."

        spawn_items.append(
            SpawnAuditItem(
                object_id=sp.object_id,
                classname=sp.classname,
                faction=fac,
                origin=sp.origin,
                enabled=en,
                status=status,
                ground_z=gz,
                clearance_z_hu=clearance,
                detail=detail,
            )
        )

    spawn_items.sort(key=lambda s: (0 if s.is_issue else 1, s.faction, s.object_id))

    # Team anchors & BE-vs.-NF objective distances
    be_anchor, be_src = _resolve_team_anchor(active_objs, "BE")
    nf_anchor, nf_src = _resolve_team_anchor(active_objs, "NF")

    def _build_rows(kind_filter: Literal["resource", "cap_point"]) -> tuple[BalanceDistanceRow, ...]:
        out: list[BalanceDistanceRow] = []
        for obj in active_objs:
            cl = obj.classname.strip().lower()
            if kind_filter == "resource" and cl != "emp_resource_point":
                continue
            if kind_filter == "cap_point" and cl != "emp_cap_point":
                continue
            kvs = _kv_ci(obj)
            lbl = kvs.get("locationname") or kvs.get("targetname") or obj.label or obj.object_id
            be_d = _dist_2d(be_anchor, obj.origin) if be_anchor is not None else None
            nf_d = _dist_2d(nf_anchor, obj.origin) if nf_anchor is not None else None
            delta = (be_d - nf_d) if (be_d is not None and nf_d is not None) else None
            if delta is None:
                closer: Literal["BE", "NF", "Contested", "Unknown"] = "Unknown"
            elif abs(delta) <= CONTESTED_DELTA_TOLERANCE_HU:
                closer = "Contested"
            elif delta < 0.0:
                closer = "BE"
            else:
                closer = "NF"
            out.append(
                BalanceDistanceRow(
                    object_id=obj.object_id,
                    kind=kind_filter,
                    label=lbl,
                    origin=obj.origin,
                    be_distance_hu=round(be_d, 1) if be_d is not None else None,
                    nf_distance_hu=round(nf_d, 1) if nf_d is not None else None,
                    delta_hu=round(delta, 1) if delta is not None else None,
                    closer_team=closer,
                )
            )
        out.sort(key=lambda r: (r.be_distance_hu if r.be_distance_hu is not None else 1e9, r.object_id))
        return tuple(out)

    res_rows = _build_rows("resource")
    cap_rows = _build_rows("cap_point")

    def _agg(rows: Sequence[BalanceDistanceRow]) -> tuple[int, int, int, float | None, float | None, float | None]:
        be_c = sum(1 for r in rows if r.closer_team == "BE")
        nf_c = sum(1 for r in rows if r.closer_team == "NF")
        ct_c = sum(1 for r in rows if r.closer_team == "Contested")
        be_ds = [r.be_distance_hu for r in rows if r.be_distance_hu is not None]
        nf_ds = [r.nf_distance_hu for r in rows if r.nf_distance_hu is not None]
        m_be = (sum(be_ds) / len(be_ds)) if be_ds else None
        m_nf = (sum(nf_ds) / len(nf_ds)) if nf_ds else None
        asym: float | None = None
        if m_be is not None and m_nf is not None and max(m_be, m_nf) > 1.0:
            asym = round(abs(m_be - m_nf) / max(m_be, m_nf) * 100.0, 1)
        return be_c, nf_c, ct_c, (round(m_be, 1) if m_be is not None else None), (round(m_nf, 1) if m_nf is not None else None), asym

    be_r, nf_r, ct_r, m_be_r, m_nf_r, asym_r = _agg(res_rows)
    be_f, nf_f, ct_f, m_be_f, m_nf_f, asym_f = _agg(cap_rows)

    warnings: list[str] = []
    if be_total < SPAWN_TARGET_PER_TEAM_32V32:
        warnings.append(f"BE has {be_total}/{SPAWN_TARGET_PER_TEAM_32V32} spawns (below 32v32 64-player target).")
    if nf_total < SPAWN_TARGET_PER_TEAM_32V32:
        warnings.append(f"NF has {nf_total}/{SPAWN_TARGET_PER_TEAM_32V32} spawns (below 32v32 64-player target).")
    if abs(be_total - nf_total) >= 4:
        warnings.append(f"Unequal team spawn counts: BE={be_total} vs NF={nf_total}.")
    stuck_cnt = sum(1 for s in spawn_items if s.is_issue)
    if stuck_cnt > 0:
        warnings.append(f"{stuck_cnt} spawn(s) have geometry/prop/overlap/floating clearance issues.")
    if be_anchor is None or nf_anchor is None:
        warnings.append("Missing BE or NF base/commander/spawn anchor — distance comparison incomplete.")
    if asym_r is not None and asym_r > 12.0:
        warnings.append(f"Resource distance asymmetry {asym_r:.1f}% (BE avg {m_be_r:.0f} HU vs NF avg {m_nf_r:.0f} HU).")
    if asym_f is not None and asym_f > 12.0:
        warnings.append(f"Capture-point distance asymmetry {asym_f:.1f}% (BE avg {m_be_f:.0f} HU vs NF avg {m_nf_f:.0f} HU).")

    return VmfBalanceAuditReport(
        be_spawn_count=be_total,
        nf_spawn_count=nf_total,
        be_enabled_spawns=be_enabled,
        nf_enabled_spawns=nf_enabled,
        spawn_items=tuple(spawn_items),
        be_anchor_origin=be_anchor,
        nf_anchor_origin=nf_anchor,
        be_anchor_source=be_src,
        nf_anchor_source=nf_src,
        resource_rows=res_rows,
        cap_point_rows=cap_rows,
        be_closer_resources=be_r,
        nf_closer_resources=nf_r,
        contested_resources=ct_r,
        be_closer_caps=be_f,
        nf_closer_caps=nf_f,
        contested_caps=ct_f,
        mean_be_resource_hu=m_be_r,
        mean_nf_resource_hu=m_nf_r,
        mean_be_cap_hu=m_be_f,
        mean_nf_cap_hu=m_nf_f,
        resource_asymmetry_pct=asym_r,
        cap_asymmetry_pct=asym_f,
        warnings=tuple(warnings),
    )


def audit_vmf_spawns_and_balance(backend: "VmfOverlaySceneBackend") -> VmfBalanceAuditReport:
    """Run 3D-BVH stuck-spawn checks, 32v32 team-spawn counts, and BE-vs.-NF objective distances."""
    return audit_vmf_spawns_and_balance_from_snapshot(
        backend.objects.active_objects(),
        backend.surface.bvh,
    )


def build_unstick_spawns_overlay(
    backend: "VmfOverlaySceneBackend",
    report: VmfBalanceAuditReport | None = None,
    *,
    lift_hu: float = 8.0,
    base_overlay: "VmfOverlayDocument | None" = None,
) -> tuple["VmfOverlayDocument", int]:
    """Return ``(new_overlay, fixed_count)`` snapping sunken/floating spawns to ``ground_z + lift_hu``."""
    rep = report if report is not None else audit_vmf_spawns_and_balance(backend)
    doc = base_overlay if base_overlay is not None else backend.overlay
    fixed = 0
    for item in rep.spawn_items:
        if item.status not in ("stuck_in_geometry", "floating") or item.ground_z is None:
            continue
        obj = backend.objects.get(item.object_id)
        if obj is None or obj.locked or obj.origin_layer == "procedural_zone":
            continue
        new_z = round(float(item.ground_z) + float(lift_hu), 2)
        new_origin = (float(obj.origin[0]), float(obj.origin[1]), new_z)
        if obj.hammer_id is not None:
            doc = doc.with_entity_move(obj.hammer_id, origin=new_origin)
            fixed += 1
        else:
            existing = next((e for e in doc.added_entities if e.entity_id == obj.object_id), None)
            if existing is not None:
                doc = doc.with_added_entity(replace(existing, origin=new_origin))
                fixed += 1
    return doc, fixed


# ---------------------------------------------------------------------------
# Custom Symmetry Axis & Mirror Placement Helpers (VMF 4d)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VmfMirrorAxis:
    """User-configurable symmetry axis/center for mirrored VMF entity placement."""

    enabled: bool = False
    mode: MirrorMode = "mirror_x"
    center_x: float = 0.0
    center_y: float = 0.0
    angle_deg: float = 90.0  # line direction angle in XY (0°=horizontal X-axis, 90°=vertical Y-axis)
    swap_faction: bool = True

    @property
    def is_default(self) -> bool:
        return (
            not self.enabled
            and self.mode == "mirror_x"
            and self.center_x == 0.0
            and self.center_y == 0.0
            and self.angle_deg == 90.0
            and self.swap_faction
        )

    def axis_direction_xy(self) -> tuple[float, float]:
        if self.mode == "mirror_x":
            return (0.0, 1.0)
        if self.mode == "mirror_y":
            return (1.0, 0.0)
        rad = math.radians(float(self.angle_deg))
        return (math.cos(rad), math.sin(rad))

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "mode": str(self.mode),
            "center_x": float(self.center_x),
            "center_y": float(self.center_y),
            "angle_deg": float(self.angle_deg),
            "swap_faction": bool(self.swap_faction),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "VmfMirrorAxis | None":
        if not isinstance(data, dict):
            return None
        raw_mode = str(data.get("mode", "mirror_x")).strip().lower()
        mode: MirrorMode = (
            raw_mode  # type: ignore[assignment]
            if raw_mode in ("mirror_x", "mirror_y", "point_180", "custom_line")
            else "mirror_x"
        )

        def _f(key: str, default: float) -> float:
            try:
                val = float(data.get(key, default))
                return val if math.isfinite(val) else float(default)
            except (TypeError, ValueError):
                return float(default)

        return cls(
            enabled=bool(data.get("enabled", False)),
            mode=mode,
            center_x=_f("center_x", 0.0),
            center_y=_f("center_y", 0.0),
            angle_deg=_f("angle_deg", 90.0),
            swap_faction=bool(data.get("swap_faction", True)),
        )


def auto_detect_mirror_axis(backend: "VmfOverlaySceneBackend") -> VmfMirrorAxis:
    """Estimate symmetry center & axis from BE/NF base anchors (or map bounds center)."""
    active = backend.objects.active_objects()
    be_a, _ = _resolve_team_anchor(active, "BE")
    nf_a, _ = _resolve_team_anchor(active, "NF")
    if be_a is not None and nf_a is not None:
        cx = round(0.5 * (be_a[0] + nf_a[0]), 1)
        cy = round(0.5 * (be_a[1] + nf_a[1]), 1)
        vx = nf_a[0] - be_a[0]
        vy = nf_a[1] - be_a[1]
        if math.hypot(vx, vy) > 64.0:
            perp_angle = math.degrees(math.atan2(vy, vx)) + 90.0
            norm_a = perp_angle % 180.0
            if abs(norm_a - 90.0) <= 10.0:
                return VmfMirrorAxis(enabled=True, mode="mirror_x", center_x=cx, center_y=cy, angle_deg=90.0)
            if norm_a <= 10.0 or norm_a >= 170.0:
                return VmfMirrorAxis(enabled=True, mode="mirror_y", center_x=cx, center_y=cy, angle_deg=0.0)
            return VmfMirrorAxis(
                enabled=True,
                mode="custom_line",
                center_x=cx,
                center_y=cy,
                angle_deg=round(norm_a, 1),
            )
    b = backend.surface.bounds
    return VmfMirrorAxis(
        enabled=True,
        mode="mirror_x",
        center_x=round(b.center_x, 1),
        center_y=round(b.center_y, 1),
        angle_deg=90.0,
    )


from .vmf_symmetry import (  # noqa: E402
    mirror_added_entities_in_overlay,
    mirror_angles_3d,
    mirror_point_and_yaw,
    mirror_selection_in_overlay,
    swap_empires_faction_classname,
    swap_empires_faction_keyvalues,
    swap_empires_faction_model,
)


__all__ = [
    "BalanceDistanceRow",
    "CONTESTED_DELTA_TOLERANCE_HU",
    "MirrorMode",
    "PLAYER_HULL_HALF_XY_HU",
    "PLAYER_HULL_HEIGHT_HU",
    "SPAWN_TARGET_PER_TEAM_32V32",
    "SpawnAuditItem",
    "SpawnAuditStatus",
    "VmfBalanceAuditReport",
    "VmfMirrorAxis",
    "audit_vmf_spawns_and_balance",
    "audit_vmf_spawns_and_balance_from_snapshot",
    "auto_detect_mirror_axis",
    "build_unstick_spawns_overlay",
    "mirror_added_entities_in_overlay",
    "mirror_angles_3d",
    "mirror_point_and_yaw",
    "mirror_selection_in_overlay",
    "swap_empires_faction_classname",
    "swap_empires_faction_keyvalues",
    "swap_empires_faction_model",
]
