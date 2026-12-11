"""Pure-core geometry & world-space transforms for ``.mprefab`` VIS blockers, zones & OBBs.

Qt-/Source-free helper module extracted from :mod:`core.mprefab` to keep all core modules
well below the 1,000-line ratchet:
- Exact inward-grid-snapped :func:`inscribed_world_vis_aabb` for rotated ``VIS_Blocker`` boxes.
- World-space 2D convex hull & Z-clamping projection for manifest ``zones``.
- Rotated OBB & build-rule obstacle builders for :mod:`core.empires_build_rules`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Sequence

from .map_zones import MapZoneKind, map_zone_spec

MPREFAB_SAFE_COORD_LIMIT_HU: float = 16288.0

if TYPE_CHECKING:
    from .mprefab import (
        MprefabDefinition,
        MprefabInstance,
        MprefabVisBlocker,
        MprefabZone,
        VmfMprefabInstance,
    )

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class MprefabAABB:
    """Axis-aligned bounding box in Hammer Units (HU)."""

    min_hu: Vec3
    max_hu: Vec3

    @property
    def size_hu(self) -> Vec3:
        return (
            float(self.max_hu[0]) - float(self.min_hu[0]),
            float(self.max_hu[1]) - float(self.min_hu[1]),
            float(self.max_hu[2]) - float(self.min_hu[2]),
        )

    @property
    def center_hu(self) -> Vec3:
        return (
            0.5 * (float(self.min_hu[0]) + float(self.max_hu[0])),
            0.5 * (float(self.min_hu[1]) + float(self.max_hu[1])),
            0.5 * (float(self.min_hu[2]) + float(self.max_hu[2])),
        )

    def contains_point(self, point: Vec3, eps: float = 1e-4) -> bool:
        return (
            self.min_hu[0] - eps <= point[0] <= self.max_hu[0] + eps
            and self.min_hu[1] - eps <= point[1] <= self.max_hu[1] + eps
            and self.min_hu[2] - eps <= point[2] <= self.max_hu[2] + eps
        )

    def corners(self) -> tuple[Vec3, ...]:
        x0, y0, z0 = self.min_hu
        x1, y1, z1 = self.max_hu
        return (
            (x0, y0, z0),
            (x1, y0, z0),
            (x0, y1, z0),
            (x1, y1, z0),
            (x0, y0, z1),
            (x1, y0, z1),
            (x0, y1, z1),
            (x1, y1, z1),
        )

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "min": [round(float(v), 4) for v in self.min_hu],
            "max": [round(float(v), 4) for v in self.max_hu],
            "size": [round(float(v), 4) for v in self.size_hu],
        }


# ------------------------------------------------------------------ Exact Inscribed World VIS AABB


def _inward_snap_interval(lo: float, hi: float, grid_hu: float, eps: float) -> tuple[float, float] | None:
    snapped_lo = math.ceil((lo - eps) / grid_hu) * grid_hu
    snapped_hi = math.floor((hi + eps) / grid_hu) * grid_hu
    if abs(snapped_lo) < eps:
        snapped_lo = 0.0
    if abs(snapped_hi) < eps:
        snapped_hi = 0.0
    if snapped_hi - snapped_lo < grid_hu - eps:
        return None
    return (snapped_lo, snapped_hi)


def _feasible_x_at_y(
    y: float,
    cx: float,
    cy: float,
    hx: float,
    hy: float,
    cos_t: float,
    sin_t: float,
    tol: float,
) -> tuple[float, float] | None:
    dy = y - cy
    lo = -math.inf
    hi = math.inf
    if abs(cos_t) < 1e-12:
        if abs(dy * sin_t) > hx + tol:
            return None
    else:
        a1 = (-hx - dy * sin_t) / cos_t
        b1 = (hx - dy * sin_t) / cos_t
        if a1 > b1:
            a1, b1 = b1, a1
        lo = max(lo, a1)
        hi = min(hi, b1)
    if abs(sin_t) < 1e-12:
        if abs(dy * cos_t) > hy + tol:
            return None
    else:
        a2 = (-hy - dy * cos_t) / (-sin_t)
        b2 = (hy - dy * cos_t) / (-sin_t)
        if a2 > b2:
            a2, b2 = b2, a2
        lo = max(lo, a2)
        hi = min(hi, b2)
    if lo > hi + tol:
        return None
    return (cx + lo, cx + hi)


def _point_inside_rotated_xy(
    x: float,
    y: float,
    cx: float,
    cy: float,
    hx: float,
    hy: float,
    cos_t: float,
    sin_t: float,
    tol: float,
) -> bool:
    dx = x - cx
    dy = y - cy
    u = dx * cos_t + dy * sin_t
    v = -dx * sin_t + dy * cos_t
    return abs(u) <= hx + tol and abs(v) <= hy + tol


def _analytical_centered_inscribed_half_extents(
    hx: float,
    hy: float,
    c: float,
    s: float,
) -> tuple[float, float]:
    candidates: list[tuple[float, float]] = []
    tol = 1e-9
    if c > tol and s > tol:
        a1 = hx / (2.0 * c)
        b1 = hx / (2.0 * s)
        if s * a1 + c * b1 <= hy + tol:
            candidates.append((a1, b1))
        a2 = hy / (2.0 * s)
        b2 = hy / (2.0 * c)
        if c * a2 + s * b2 <= hx + tol:
            candidates.append((a2, b2))
        denom = c * c - s * s
        if abs(denom) > tol:
            a3 = (c * hx - s * hy) / denom
            b3 = (c * hy - s * hx) / denom
            if a3 > 0.0 and b3 > 0.0:
                candidates.append((a3, b3))
    if not candidates:
        return (0.0, 0.0)
    return max(candidates, key=lambda ab: ab[0] * ab[1])


def inscribed_world_vis_aabb(
    local_min: Sequence[float],
    local_max: Sequence[float],
    origin_xyz: Sequence[float],
    yaw_deg: float,
    grid_hu: float = 16.0,
) -> MprefabAABB | None:
    """Compute the maximal strictly-inscribed, axis-aligned, inward-grid-snapped world VIS AABB.

    All 6 returned coordinates are exact multiples of ``grid_hu`` (default ``16 HU``), and
    all 8 corners lie strictly inside the rotated local ``VIS_Blocker`` box so VBSP never
    receives protruding ``tools/toolsnodraw`` faces or oblique BSP splits. Returns ``None``
    if any axis collapses below ``grid_hu`` after inward snapping.
    """

    g = float(grid_hu)
    if g <= 0.0 or not math.isfinite(g):
        raise ValueError(f"grid_hu must be finite and positive, got {grid_hu}")
    if len(local_min) != 3 or len(local_max) != 3 or len(origin_xyz) != 3:
        raise ValueError("local_min, local_max, and origin_xyz must each be 3-element sequences")

    lx0, ly0, lz0 = float(local_min[0]), float(local_min[1]), float(local_min[2])
    lx1, ly1, lz1 = float(local_max[0]), float(local_max[1]), float(local_max[2])
    ox, oy, oz = float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])
    if lx1 <= lx0 or ly1 <= ly0 or lz1 <= lz0:
        return None

    eps = 1e-6 * g
    z_interval = _inward_snap_interval(oz + lz0, oz + lz1, g, eps)
    if z_interval is None:
        return None
    z0, z1 = z_interval

    lcx = (lx0 + lx1) * 0.5
    lcy = (ly0 + ly1) * 0.5
    hx = (lx1 - lx0) * 0.5
    hy = (ly1 - ly0) * 0.5

    rad = math.radians(float(yaw_deg) % 360.0)
    cos_t = math.cos(rad)
    sin_t = math.sin(rad)
    if abs(cos_t) < 1e-12:
        cos_t = 0.0
    if abs(sin_t) < 1e-12:
        sin_t = 0.0

    cx = ox + lcx * cos_t - lcy * sin_t
    cy = oy + lcx * sin_t + lcy * cos_t

    if sin_t == 0.0 or cos_t == 0.0:
        whx, why = (hx, hy) if sin_t == 0.0 else (hy, hx)
        x_int = _inward_snap_interval(cx - whx, cx + whx, g, eps)
        y_int = _inward_snap_interval(cy - why, cy + why, g, eps)
        if x_int is None or y_int is None:
            return None
        return MprefabAABB((x_int[0], y_int[0], z0), (x_int[1], y_int[1], z1))

    c_abs = abs(cos_t)
    s_abs = abs(sin_t)
    outer_hy = s_abs * hx + c_abs * hy
    y_outer_int = _inward_snap_interval(cy - outer_hy, cy + outer_hy, g, eps)
    if y_outer_int is None:
        return None

    gy_min, gy_max = y_outer_int
    n_lines = int(round((gy_max - gy_min) / g)) + 1

    best_box: tuple[float, float, float, float] | None = None
    best_score: tuple[float, float] = (-1.0, -math.inf)

    def _consider_candidate(x0: float, y0: float, x1: float, y1: float) -> None:
        nonlocal best_box, best_score
        if x1 - x0 < g - eps or y1 - y0 < g - eps:
            return
        corner_tol = 1e-4
        for px, py in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
            if not _point_inside_rotated_xy(px, py, cx, cy, hx, hy, cos_t, sin_t, corner_tol):
                return
        area = (x1 - x0) * (y1 - y0)
        mx = (x0 + x1) * 0.5
        my = (y0 + y1) * 0.5
        dist_sq = (mx - cx) ** 2 + (my - cy) ** 2
        score = (round(area, 6), -dist_sq)
        if score > best_score:
            best_score = score
            best_box = (x0, y0, x1, y1)

    if n_lines <= 256:
        y_vals = [gy_min + i * g for i in range(n_lines)]
        x_intervals = [
            _feasible_x_at_y(y, cx, cy, hx, hy, cos_t, sin_t, eps) for y in y_vals
        ]
        for i in range(n_lines):
            int_i = x_intervals[i]
            if int_i is None:
                continue
            for j in range(i + 1, n_lines):
                int_j = x_intervals[j]
                if int_j is None:
                    continue
                x_snapped = _inward_snap_interval(
                    max(int_i[0], int_j[0]), min(int_i[1], int_j[1]), g, eps
                )
                if x_snapped is not None:
                    _consider_candidate(x_snapped[0], y_vals[i], x_snapped[1], y_vals[j])
    else:
        a_opt, b_opt = _analytical_centered_inscribed_half_extents(hx, hy, c_abs, s_abs)
        y_base = _inward_snap_interval(cy - b_opt, cy + b_opt, g, eps)
        if y_base is not None:
            for d0 in range(-3, 4):
                y0 = y_base[0] + d0 * g
                int_0 = _feasible_x_at_y(y0, cx, cy, hx, hy, cos_t, sin_t, eps)
                if int_0 is None:
                    continue
                for d1 in range(-3, 4):
                    y1 = y_base[1] + d1 * g
                    if y1 - y0 < g - eps:
                        continue
                    int_1 = _feasible_x_at_y(y1, cx, cy, hx, hy, cos_t, sin_t, eps)
                    if int_1 is None:
                        continue
                    x_snapped = _inward_snap_interval(
                        max(int_0[0], int_1[0]), min(int_0[1], int_1[1]), g, eps
                    )
                    if x_snapped is not None:
                        _consider_candidate(x_snapped[0], y0, x_snapped[1], y1)

    if best_box is None:
        return None
    return MprefabAABB((best_box[0], best_box[1], z0), (best_box[2], best_box[3], z1))


# ------------------------------------------------------------------ World-Space Zone & OBB Transforms


@dataclass(frozen=True)
class WorldMprefabZone:
    """Manifest ``MprefabZone`` transformed into world space ready for VMF/build-rule consumption."""

    name: str
    zone_type: str
    zone_kind: MapZoneKind
    ring_ccw_xy: tuple[Vec2, ...]
    min_z_hu: float
    max_z_hu: float

    @property
    def bounds_aabb(self) -> MprefabAABB:
        xs = [p[0] for p in self.ring_ccw_xy]
        ys = [p[1] for p in self.ring_ccw_xy]
        return MprefabAABB(
            (min(xs), min(ys), self.min_z_hu),
            (max(xs), max(ys), self.max_z_hu),
        )


def _rotate_xy(lx: float, ly: float, ox: float, oy: float, cos_t: float, sin_t: float) -> Vec2:
    return (ox + lx * cos_t - ly * sin_t, oy + lx * sin_t + ly * cos_t)


def _convex_hull_2d_ccw(points: Sequence[Vec2]) -> tuple[Vec2, ...]:
    unique = sorted({(round(float(x), 4), round(float(y), 4)) for x, y in points})
    if len(unique) < 3:
        return tuple(unique)

    def _cross(o: Vec2, a: Vec2, b: Vec2) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[Vec2] = []
    for p in unique:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 1e-6:
            lower.pop()
        lower.append(p)
    upper: list[Vec2] = []
    for p in reversed(unique):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 1e-6:
            upper.pop()
        upper.append(p)
    return tuple(lower[:-1] + upper[:-1])


def transform_mprefab_zone_to_world(
    zone: "MprefabZone",
    origin_xyz: Vec3,
    yaw_deg: float,
    *,
    coord_limit_hu: float = MPREFAB_SAFE_COORD_LIMIT_HU,
) -> WorldMprefabZone | None:
    """Transform a local ``MprefabZone`` into a clamped world CCW XY polygon + Z interval."""

    kind = zone.mapped_zone_kind
    if kind is None:
        return None
    ox, oy, oz = float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])
    rad = math.radians(float(yaw_deg) % 360.0)
    cos_t = math.cos(rad)
    sin_t = math.sin(rad)

    if zone.vertices_hu:
        pts_xy = [_rotate_xy(v[0], v[1], ox, oy, cos_t, sin_t) for v in zone.vertices_hu]
        zs = [oz + v[2] for v in zone.vertices_hu]
        z0, z1 = min(zs), max(zs)
    else:
        lx0, ly0, lz0 = zone.min_hu
        lx1, ly1, lz1 = zone.max_hu
        pts_xy = [
            _rotate_xy(lx0, ly0, ox, oy, cos_t, sin_t),
            _rotate_xy(lx1, ly0, ox, oy, cos_t, sin_t),
            _rotate_xy(lx1, ly1, ox, oy, cos_t, sin_t),
            _rotate_xy(lx0, ly1, ox, oy, cos_t, sin_t),
        ]
        z0, z1 = oz + lz0, oz + lz1

    limit = float(coord_limit_hu)
    clamped_xy = [
        (max(-limit, min(limit, x)), max(-limit, min(limit, y)))
        for x, y in pts_xy
    ]
    hull = _convex_hull_2d_ccw(clamped_xy)
    if len(hull) < 3:
        return None
    z0_c = max(-limit, min(limit, z0))
    z1_c = max(-limit, min(limit, z1))
    if z1_c - z0_c < 1.0:
        return None
    return WorldMprefabZone(
        name=zone.name,
        zone_type=zone.zone_type,
        zone_kind=kind,
        ring_ccw_xy=hull,
        min_z_hu=z0_c,
        max_z_hu=z1_c,
    )


def resolve_mprefab_world_vis_blockers(
    vis_blockers: Sequence["MprefabVisBlocker"],
    origin_xyz: Vec3,
    yaw_deg: float,
    *,
    grid_hu: float = 16.0,
) -> tuple[tuple[str, MprefabAABB], ...]:
    """Return all valid strictly-inscribed ``grid_hu``-snapped world VIS AABBs for one instance."""

    out: list[tuple[str, MprefabAABB]] = []
    for vb in vis_blockers:
        box = inscribed_world_vis_aabb(
            vb.min_hu,
            vb.max_hu,
            origin_xyz,
            yaw_deg,
            grid_hu=grid_hu,
        )
        if box is not None:
            out.append((vb.name, box))
    return tuple(out)


def mprefab_world_obb_tuple(
    label: str,
    bounds_min_hu: Vec3,
    bounds_max_hu: Vec3,
    origin_xyz: Vec3,
    yaw_deg: float,
) -> tuple[str, float, float, float, float, float, float, float, float, float]:
    """Return a rotated OBB obstacle tuple matching ``EmpiresBuildContext.structures`` layout."""

    ox, oy, oz = float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])
    lcx = 0.5 * (float(bounds_min_hu[0]) + float(bounds_max_hu[0]))
    lcy = 0.5 * (float(bounds_min_hu[1]) + float(bounds_max_hu[1]))
    hx = max(8.0, 0.5 * (float(bounds_max_hu[0]) - float(bounds_min_hu[0])))
    hy = max(8.0, 0.5 * (float(bounds_max_hu[1]) - float(bounds_min_hu[1])))
    rad = math.radians(float(yaw_deg) % 360.0)
    cos_t = math.cos(rad)
    sin_t = math.sin(rad)
    cx = ox + lcx * cos_t - lcy * sin_t
    cy = oy + lcx * sin_t + lcy * cos_t
    z0 = oz + float(bounds_min_hu[2])
    z1 = oz + float(bounds_max_hu[2])
    return (label, cx, cy, cos_t, sin_t, hx, hy, math.hypot(hx, hy), z0, z1)


def collect_mprefab_build_obstacles(
    definitions: Sequence["MprefabDefinition"],
    instances: Sequence["MprefabInstance"],
    sample_ground_z: Any,
) -> tuple[
    tuple[tuple[str, float, float, float, float, float, float, float, float, float], ...],
    tuple[tuple[float, float, float, float, float, float, str], ...],
]:
    """Build rotated OBB structure obstacles & blocking zone AABBs for ``EmpiresBuildContext``."""

    def_map = {d.asset_id: d for d in definitions}
    obbs: list[tuple[str, float, float, float, float, float, float, float, float, float]] = []
    clips: list[tuple[float, float, float, float, float, float, str]] = []
    for inst in instances:
        defn = def_map.get(inst.asset_id)
        if defn is None:
            continue
        gz = float(sample_ground_z(inst.x, inst.y)) + float(inst.z_offset_hu)
        origin = (float(inst.x), float(inst.y), gz)
        if inst.solid and defn.is_solid:
            obbs.append(
                mprefab_world_obb_tuple(
                    inst.label or inst.asset_id,
                    defn.bounds_min_hu,
                    defn.bounds_max_hu,
                    origin,
                    inst.yaw_degrees,
                )
            )
        if inst.emit_zones:
            for z in defn.zones:
                wz = transform_mprefab_zone_to_world(z, origin, inst.yaw_degrees)
                if wz is None or not map_zone_spec(wz.zone_kind).blocks_buildings:
                    continue
                bb = wz.bounds_aabb
                clips.append(
                    (
                        bb.min_hu[0],
                        bb.min_hu[1],
                        bb.min_hu[2],
                        bb.max_hu[0],
                        bb.max_hu[1],
                        bb.max_hu[2],
                        f"{inst.asset_id}:{wz.zone_type}",
                    )
                )
    return tuple(obbs), tuple(clips)


def collect_vmf_mprefab_build_obstacles(
    instances: Sequence["VmfMprefabInstance"],
) -> tuple[
    tuple[tuple[str, float, float, float, float, float, float, float, float, float], ...],
    tuple[tuple[float, float, float, float, float, float, str], ...],
]:
    """Build rotated OBB structure obstacles & blocking zone AABBs for VMF-overlay ``.mprefab``s."""

    obbs: list[tuple[str, float, float, float, float, float, float, float, float, float]] = []
    clips: list[tuple[float, float, float, float, float, float, str]] = []
    for inst in instances:
        yaw = float(inst.angles[1])
        if inst.solid:
            obbs.append(
                mprefab_world_obb_tuple(
                    inst.label or inst.asset_id,
                    inst.bounds_min_hu,
                    inst.bounds_max_hu,
                    inst.origin,
                    yaw,
                )
            )
        if inst.emit_zones:
            for z in inst.zones:
                wz = transform_mprefab_zone_to_world(z, inst.origin, yaw)
                if wz is None or not map_zone_spec(wz.zone_kind).blocks_buildings:
                    continue
                bb = wz.bounds_aabb
                clips.append(
                    (
                        bb.min_hu[0],
                        bb.min_hu[1],
                        bb.min_hu[2],
                        bb.max_hu[0],
                        bb.max_hu[1],
                        bb.max_hu[2],
                        f"{inst.asset_id}:{wz.zone_type}",
                    )
                )
    return tuple(obbs), tuple(clips)


__all__ = [
    "MprefabAABB",
    "WorldMprefabZone",
    "collect_mprefab_build_obstacles",
    "collect_vmf_mprefab_build_obstacles",
    "inscribed_world_vis_aabb",
    "mprefab_world_obb_tuple",
    "resolve_mprefab_world_vis_blockers",
    "transform_mprefab_zone_to_world",
]
