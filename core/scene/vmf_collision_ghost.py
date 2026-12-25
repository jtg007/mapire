"""Pure-core O(log N) physical BVH collision ghost evaluator for VMF placement & Playtest Spawn-Here.

Strictly separates target aiming from physical collision checks:
- Callers supply the cursor hit point from a view-aware raycast (which respects Z-Cutaway and
  Quick-Hide so mappers can aim inside cut-away interiors).
- This module ALWAYS evaluates the physical entity/player/vehicle hull against the **full
  unfiltered** :class:`TriangleBVH` and physical clip/water volumes — completely ignoring
  Quick-Hide and Z-Cutaway so nobody can place a spawn or enter playtest inside a hidden wall.

Pure Core + stdlib + numpy only — zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from ..empires_build_catalog import (
    COMMANDER_COLLISION_RADIUS_HU,
    BuildingKind,
    BuildRuleProfile,
    get_building_spec,
)
from ..empires_build_rules import EmpiresBuildContext, evaluate_placement_point
from ..layout import Faction
from ..map_zones import map_zone_spec
from ..mprefab_geometry import (
    PlaytestSolidObb,
    mprefab_world_obb_tuple,
    transform_mprefab_zone_to_world,
)
from ..playtest_vehicles import DEFAULT_VEHICLE_ID, get_vehicle_spec
from .vmf_balance_audit import (
    PLAYER_HULL_HALF_XY_HU,
    PLAYER_HULL_HEIGHT_HU,
    SPAWN_FLOOR_TOLERANCE_HU,
)
from .vmf_math import aabb_overlaps as _aabb_overlaps

GREEN_GHOST_RGB: tuple[float, float, float] = (0.20, 0.94, 0.42)
RED_GHOST_RGB: tuple[float, float, float] = (0.98, 0.28, 0.24)

GROUND_CONTACT_EPSILON_HU: float = 4.0
COMMANDER_HULL_HEIGHT_HU: float = 96.0


@dataclass(frozen=True)
class CollisionGhostEvaluation:
    """Result of one live physical hull check for entity placement, drag, or Playtest Spawn-Here."""

    ok: bool
    reason: str
    color_rgb: tuple[float, float, float]
    origin_xyz: tuple[float, float, float]
    half_extents_xy: tuple[float, float]
    height_hu: float
    yaw_degrees: float = 0.0
    subject_kind: str = "generic"
    label: str = ""


_BUILDING_TOKEN_MAP: tuple[tuple[tuple[str, ...], BuildingKind], ...] = (
    (("vehiclefactory", "vehicle_factory", "_vf", "vf_"), BuildingKind.VEHICLE_FACTORY),
    (("barracks",), BuildingKind.BARRACKS),
    (("refinery",), BuildingKind.REFINERY),
    (("radar",), BuildingKind.RADAR),
    (("armory", "armoury"), BuildingKind.ARMORY),
    (("repair",), BuildingKind.REPAIR_PAD),
    (("ml_turret", "mlturret", "missile"), BuildingKind.ML_TURRET),
    (("mg_turret", "mgturret", "turret"), BuildingKind.MG_TURRET),
)


def resolve_empires_building_for_classname(classname: str) -> tuple[Faction, BuildingKind] | None:
    """Map an ``emp_building_*`` VMF classname to ``(Faction, BuildingKind)``, or ``None``."""
    low = str(classname or "").strip().lower()
    if not low.startswith("emp_building"):
        return None
    faction = Faction.NF if ("_nf_" in low or low.endswith("_nf") or "northern" in low) else Faction.BE
    for tokens, kind in _BUILDING_TOKEN_MAP:
        if any(tok in low for tok in tokens):
            return (faction, kind)
    return (faction, BuildingKind.BARRACKS)


def is_player_spawn_classname(classname: str) -> bool:
    low = str(classname or "").strip().lower()
    return low.startswith("emp_info_player_") or low.startswith("info_player_")


def is_commander_classname(classname: str) -> bool:
    low = str(classname or "").strip().lower()
    return (
        (low.startswith("emp_") and "commander" in low)
        or low in ("emp_imp_commander", "emp_nf_commander", "emp_info_vehicle_spawn")
    )


def playtest_yaw_to_source_yaw(playtest_yaw_deg: float) -> float:
    """Convert Playtest / OrbitFlyCamera compass yaw (0°=+Y, 90°=+X CW) to Source/ghost yaw (0°=+X, 90°=+Y CCW)."""
    return (90.0 - float(playtest_yaw_deg)) % 360.0


def _rotated_xy_aabb_half_extents(hx: float, hy: float, yaw_degrees: float) -> tuple[float, float]:
    rad = math.radians(float(yaw_degrees))
    c = abs(math.cos(rad))
    s = abs(math.sin(rad))
    return (hx * c + hy * s, hx * s + hy * c)


def _oriented_footprint_corners_xy(
    ox: float, oy: float, hx: float, hy: float, yaw_degrees: float
) -> tuple[tuple[float, float], ...]:
    """Return the 4 XY world corners of a Source-yaw-oriented rectangle ``(±hx, ±hy)``."""
    rad = math.radians(float(yaw_degrees))
    fx, fy = math.cos(rad), math.sin(rad)
    rx, ry = -fy, fx
    return (
        (ox + fx * hx + rx * hy, oy + fy * hx + ry * hy),
        (ox + fx * hx - rx * hy, oy + fy * hx - ry * hy),
        (ox - fx * hx + rx * hy, oy - fy * hx + ry * hy),
        (ox - fx * hx - rx * hy, oy - fy * hx - ry * hy),
    )


def _oriented_slope_half_dz(
    hx: float, hy: float, yaw_degrees: float, ground_gx: float, ground_gy: float
) -> float:
    """Maximum vertical rise/drop of tangent plane ``(ground_gx, ground_gy)`` across rotated hull ``(hx, hy)``."""
    rad = math.radians(float(yaw_degrees))
    fx, fy = math.cos(rad), math.sin(rad)
    rx, ry = -fy, fx
    return abs(ground_gx * fx + ground_gy * fy) * hx + abs(ground_gx * rx + ground_gy * ry) * hy


def _obb_overlaps_aabb_xy(
    ox: float,
    oy: float,
    hx: float,
    hy: float,
    yaw_degrees: float,
    bmin_xy: tuple[float, float],
    bmax_xy: tuple[float, float],
) -> bool:
    """Exact 2D SAT overlap test between a rotated OBB and an axis-aligned box in XY."""
    ax, ay = _rotated_xy_aabb_half_extents(hx, hy, yaw_degrees)
    if ox + ax <= bmin_xy[0] or ox - ax >= bmax_xy[0] or oy + ay <= bmin_xy[1] or oy - ay >= bmax_xy[1]:
        return False
    rad = math.radians(float(yaw_degrees))
    c, s = math.cos(rad), math.sin(rad)
    bx0, by0 = bmin_xy[0] - ox, bmin_xy[1] - oy
    bx1, by1 = bmax_xy[0] - ox, bmax_xy[1] - oy
    corners = ((bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1))
    lxs = [px * c + py * s for px, py in corners]
    lys = [-px * s + py * c for px, py in corners]
    return max(lxs) > -hx and min(lxs) < hx and max(lys) > -hy and min(lys) < hy


def _obb_overlaps_obb_xy(
    ax: float,
    ay: float,
    ahx: float,
    ahy: float,
    a_yaw_deg: float,
    bx: float,
    by: float,
    b_cos: float,
    b_sin: float,
    bhx: float,
    bhy: float,
) -> bool:
    """Exact 4-axis 2D SAT overlap test between two rotated OBBs in XY."""
    arad = math.radians(float(a_yaw_deg))
    ac, as_ = math.cos(arad), math.sin(arad)
    u0x, u0y = ac, as_
    u1x, u1y = -as_, ac
    v0x, v0y = float(b_cos), float(b_sin)
    v1x, v1y = -v0y, v0x
    tx, ty = float(bx) - float(ax), float(by) - float(ay)
    for ex, ey in ((u0x, u0y), (u1x, u1y), (v0x, v0y), (v1x, v1y)):
        dist = abs(tx * ex + ty * ey)
        pa = ahx * abs(u0x * ex + u0y * ey) + ahy * abs(u1x * ex + u1y * ey)
        pb = bhx * abs(v0x * ex + v0y * ey) + bhy * abs(v1x * ex + v1y * ey)
        if dist >= pa + pb:
            return False
    return True


def _query_slanted_obb_solid_and_water(
    bvh: Any,
    *,
    ox: float,
    oy: float,
    oz: float,
    hx: float,
    hy: float,
    height_hu: float,
    yaw_degrees: float,
    ground_z: float,
    ground_gx: float,
    ground_gy: float,
    ground_epsilon_hu: float,
    ground_lift_hu: float,
    min_floor_normal_z: float,
    water_max_ford_depth_hu: float | None = None,
) -> tuple[bool, bool]:
    """Exact rotated & slope-aligned OBB obstruction query on ``TriangleBVH`` (O(log N) traversal).

    Transforms candidate leaf triangles into the vehicle/entity's local rotated XY frame
    ``[-hx..hx, -hy..hy]`` and tests Z strictly against the slanted hull volume
    ``[p(x, y) + ground_epsilon_hu, p(x, y) + height_hu]`` above the local tangent plane
    ``p(x, y) = ground_z + ground_gx*(x - ox) + ground_gy*(y - oy)``.
    This prevents false blocks from:
    - AABB diagonal bloat when an elongated vehicle is rotated at 30°–60° yaw next to walls,
    - walkable sloped floor triangles rising above ``oz`` on hills/ramps, and
    - undersides of thin sloped floor brushes beneath ``p(x, y)``.
    """
    sub_bvhs = bvh.iter_triangle_bvhs() if hasattr(bvh, "iter_triangle_bvhs") else (bvh,)
    sub_bvhs = tuple(
        sb for sb in sub_bvhs if getattr(sb, "_nodes", None) or getattr(sb, "_native", None) is not None
    )
    if not sub_bvhs:
        return False, False
    from .bvh import TriangleMeshData

    if all(getattr(sb, "_native", None) is not None for sb in sub_bvhs):
        wf = float(water_max_ford_depth_hu) if water_max_ford_depth_hu is not None else None
        solid_b = False
        water_b = False
        for sb in sub_bvhs:
            s_hit, w_hit = sb._native.query_slanted_obb_obstructions_single(
                float(ox), float(oy), float(oz), float(hx), float(hy), float(height_hu),
                float(yaw_degrees), float(ground_z), float(ground_gx), float(ground_gy),
                float(ground_epsilon_hu), float(ground_lift_hu), float(min_floor_normal_z), wf,
            )
            solid_b = solid_b or bool(s_hit)
            water_b = water_b or bool(w_hit)
            if solid_b and water_b:
                return True, True
        return solid_b, water_b

    ax, ay = _rotated_xy_aabb_half_extents(hx, hy, yaw_degrees)
    slope_dz = _oriented_slope_half_dz(hx, hy, yaw_degrees, ground_gx, ground_gy)
    q_min_x, q_max_x = ox - ax, ox + ax
    q_min_y, q_max_y = oy - ay, oy + ay
    q_min_z = oz - slope_dz + ground_epsilon_hu
    q_max_z = oz + slope_dz + height_hu
    water_min_z = ground_z - slope_dz - 50.0
    z_search_min = min(q_min_z, water_min_z)

    rad = math.radians(float(yaw_degrees))
    cos_y, sin_y = math.cos(rad), math.sin(rad)
    eps = 1e-3

    solid_blocked = False
    water_blocked = False

    for sub_bvh in sub_bvhs:
        nodes = sub_bvh._nodes
        stack: list[int] = [0]

        while stack:
            node = nodes[stack.pop()]
            if (
                node.bmax_x < q_min_x
                or node.bmin_x > q_max_x
                or node.bmax_y < q_min_y
                or node.bmin_y > q_max_y
                or node.bmax_z < z_search_min
                or node.bmin_z > q_max_z
            ):
                continue
            if node.count > 0:
                s = node.start
                e = s + node.count
                v0 = sub_bvh._v0[s:e]
                v1 = v0 + sub_bvh._e1[s:e]
                v2 = v0 + sub_bvh._e2[s:e]
                # Fast world-space XY AABB filter (prevents long walls outside world bounds from passing rotated local AABB)
                tmin_x = np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])
                tmax_x = np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])
                tmin_y = np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])
                tmax_y = np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])
                world_xy = (
                    (tmax_x >= q_min_x + eps)
                    & (tmin_x <= q_max_x - eps)
                    & (tmax_y >= q_min_y + eps)
                    & (tmin_y <= q_max_y - eps)
                )
                if not np.any(world_xy):
                    continue
                # Transform triangle XY vertices into rotated OBB local space
                dx0, dy0 = v0[:, 0] - ox, v0[:, 1] - oy
                dx1, dy1 = v1[:, 0] - ox, v1[:, 1] - oy
                dx2, dy2 = v2[:, 0] - ox, v2[:, 1] - oy
                lx0, ly0 = dx0 * cos_y + dy0 * sin_y, -dx0 * sin_y + dy0 * cos_y
                lx1, ly1 = dx1 * cos_y + dy1 * sin_y, -dx1 * sin_y + dy1 * cos_y
                lx2, ly2 = dx2 * cos_y + dy2 * sin_y, -dx2 * sin_y + dy2 * cos_y

                lmin_x = np.minimum(np.minimum(lx0, lx1), lx2)
                lmax_x = np.maximum(np.maximum(lx0, lx1), lx2)
                lmin_y = np.minimum(np.minimum(ly0, ly1), ly2)
                lmax_y = np.maximum(np.maximum(ly0, ly1), ly2)
                obb_xy = (
                    world_xy
                    & (lmax_x >= -hx + eps)
                    & (lmin_x <= hx - eps)
                    & (lmax_y >= -hy + eps)
                    & (lmin_y <= hy - eps)
                )
                if not np.any(obb_xy):
                    continue

                kinds = sub_bvh._kinds[s:e]
                tmin_z = np.minimum(np.minimum(v0[:, 2], v1[:, 2]), v2[:, 2])
                tmax_z = np.maximum(np.maximum(v0[:, 2], v1[:, 2]), v2[:, 2])

                if not water_blocked:
                    w_thresh = (
                        (ground_z + float(water_max_ford_depth_hu))
                        if water_max_ford_depth_hu is not None
                        else water_min_z
                    )
                    w_mask = (
                        obb_xy
                        & (kinds == TriangleMeshData.KIND_WATER)
                        & (tmax_z >= w_thresh)
                        & (tmin_z <= q_max_z)
                    )
                    if np.any(w_mask):
                        water_blocked = True

                if not solid_blocked:
                    s_mask = obb_xy & (kinds != TriangleMeshData.KIND_WATER)
                    if np.any(s_mask):
                        sub_idx = np.nonzero(s_mask)[0]
                        sv0, sv1, sv2 = v0[sub_idx], v1[sub_idx], v2[sub_idx]
                        snz = sub_bvh._normals[s + sub_idx, 2]
                        skinds = kinds[sub_idx]
                        p0 = ground_z + ground_gx * (sv0[:, 0] - ox) + ground_gy * (sv0[:, 1] - oy)
                        p1 = ground_z + ground_gx * (sv1[:, 0] - ox) + ground_gy * (sv1[:, 1] - oy)
                        p2 = ground_z + ground_gx * (sv2[:, 0] - ox) + ground_gy * (sv2[:, 1] - oy)
                        # Triangle relative height above the local supporting ground tangent plane:
                        rel0, rel1, rel2 = sv0[:, 2] - p0, sv1[:, 2] - p1, sv2[:, 2] - p2
                        rel_max = np.maximum(np.maximum(rel0, rel1), rel2)
                        rel_min = np.minimum(np.minimum(rel0, rel1), rel2)
                        # Ignore triangles completely below the slanted floor plane or above hull ceiling
                        in_hull_z = (rel_max > ground_epsilon_hu + eps) & (rel_min < height_hu - eps)
                        if np.any(in_hull_z):
                            # Upward-facing supporting floor triangles within ground_lift_hu are NOT obstructions
                            below_lift = rel_max <= (ground_lift_hu + eps)
                            is_disp = skinds == TriangleMeshData.KIND_DISPLACEMENT
                            is_floor = below_lift & (
                                (snz >= min_floor_normal_z) | (is_disp & (np.abs(snz) >= min_floor_normal_z))
                            )
                            if np.any(in_hull_z & ~is_floor):
                                solid_blocked = True

                if solid_blocked and water_blocked:
                    return True, True
            else:
                if node.right >= 0:
                    stack.append(node.right)
                if node.left >= 0:
                    stack.append(node.left)

    return solid_blocked, water_blocked


def _normalize_surface_hit_normal(
    normal: tuple[float, float, float],
    surface_kind: str,
) -> tuple[float, float, float]:
    """Normalize BVH hit normal identically for ground-slope and 5-ray interior checks.

    Source Engine terrain displacements are single-sheet surfaces whose triangle winding
    can produce inverted downward normals; flipping ``nz < 0`` upward keeps ground-slope
    and interior back-face checks consistent.
    """
    nx, ny, nz = float(normal[0]), float(normal[1]), float(normal[2])
    if surface_kind == "displacement" and nz < 0.0:
        return (-nx, -ny, -nz)
    return (nx, ny, nz)


def _check_physical_bvh_and_volumes(
    backend: Any,
    origin_xyz: tuple[float, float, float],
    *,
    hx: float,
    hy: float,
    height_hu: float,
    yaw_degrees: float,
    blocking_volume_categories: frozenset[str],
    ground_epsilon_hu: float = GROUND_CONTACT_EPSILON_HU,
    ground_lift_hu: float = 10.0,
    max_slope_deg: float | None = None,
    min_floor_normal_z: float = 0.70,
    water_max_ford_depth_hu: float | None = None,
    ignore_object_id: str | None = None,
    check_entity_overlaps: bool = False,
) -> tuple[bool, str]:
    """O(log N) physical collision query against the FULL unfiltered BVH & inspection volumes."""
    ox, oy, oz = float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])
    bounds = backend.surface.bounds
    ax, ay = _rotated_xy_aabb_half_extents(hx, hy, yaw_degrees)
    if (
        ox - ax < float(bounds.min_x)
        or ox + ax > float(bounds.max_x)
        or oy - ay < float(bounds.min_y)
        or oy + ay > float(bounds.max_y)
    ):
        return (False, "Outside playable map bounds")

    ground_gx = 0.0
    ground_gy = 0.0
    gz = oz

    # 1) Full physical BVH slanted-OBB obstruction & enclosed-solid check (NEVER filtered by Quick-Hide/Z-Cutaway).
    bvh = getattr(backend.surface, "bvh", None)
    if bvh is not None:
        # Verify physical floor under origin so spawn isn't embedded deep beneath an existing floor.
        floor_hit = bvh.raycast((ox, oy, oz + min(48.0, height_hu * 0.6)), (0.0, 0.0, -1.0), 512.0)
        gz = float(floor_hit.z) if floor_hit is not None else oz
        if floor_hit is not None and (oz - gz) < -SPAWN_FLOOR_TOLERANCE_HU:
            return (False, f"Embedded {gz - oz:.0f} HU below solid floor")

        if floor_hit is not None:
            nx, ny, nz = _normalize_surface_hit_normal(floor_hit.normal, floor_hit.surface_kind)
            slope_deg = math.degrees(math.acos(max(-1.0, min(1.0, nz))))
            if max_slope_deg is not None and slope_deg > float(max_slope_deg):
                return (False, f"Terrain slope too steep ({slope_deg:.0f}° > {max_slope_deg:.0f}°)")
            if nz >= 0.35:
                ground_gx = -nx / nz
                ground_gy = -ny / nz

        solid_blocked, water_blocked = _query_slanted_obb_solid_and_water(
            bvh,
            ox=ox,
            oy=oy,
            oz=oz,
            hx=hx,
            hy=hy,
            height_hu=height_hu,
            yaw_degrees=yaw_degrees,
            ground_z=gz,
            ground_gx=ground_gx,
            ground_gy=ground_gy,
            ground_epsilon_hu=ground_epsilon_hu,
            ground_lift_hu=ground_lift_hu,
            min_floor_normal_z=min_floor_normal_z,
            water_max_ford_depth_hu=water_max_ford_depth_hu,
        )
        if solid_blocked:
            return (
                False,
                f"Solid geometry / wall intersects {hx * 2.0:.0f}×{hy * 2.0:.0f}×{height_hu:.0f} hull",
            )
        if water_blocked:
            return (False, "Hull submerged in water")

        # Enclosed-solid check: cast 5 double-sided BVH rays (+X, -X, +Y, -Y, +Z) from hull interior.
        # Hitting a back-facing solid face (dot(ray_dir, hit.normal) > 0.25) proves the point is inside
        # a closed solid brush even when flush against ceilings/floors or hidden via Quick-Hide / Z-Cutaway.
        # Displacements use the exact same normal normalization as the ground check, and open overhead /
        # cliff overhangs above a valid floor never trigger false "Inside solid displacement brush" alarms.
        probe_z = oz + min(36.0, height_hu * 0.5)
        for rdx, rdy, rdz in (
            (1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.0),
        ):
            enclosed = bvh.raycast((ox, oy, probe_z), (rdx, rdy, rdz), 4096.0)
            if enclosed is None:
                continue
            if enclosed.surface_kind == "displacement":
                if (
                    rdz > 0.5
                    and floor_hit is not None
                    and float(enclosed.z) >= oz + height_hu - ground_epsilon_hu
                ):
                    continue
                raw_n = enclosed.normal
                raw_dot = rdx * float(raw_n[0]) + rdy * float(raw_n[1]) + rdz * float(raw_n[2])
                if rdz == 0.0 and floor_hit is not None and raw_dot < -0.25:
                    continue
            enx, eny, enz = _normalize_surface_hit_normal(enclosed.normal, enclosed.surface_kind)
            if (rdx * enx + rdy * eny + rdz * enz) > 0.25:
                return (False, f"Inside solid {enclosed.surface_kind} brush")

    # 2) Full physical inspection volumes (clip / playerclip / comm_restrict / water) with exact OBB XY overlap.
    slope_dz = _oriented_slope_half_dz(hx, hy, yaw_degrees, ground_gx, ground_gy)
    hull_z_min = oz - slope_dz + ground_epsilon_hu
    hull_z_max = oz + slope_dz + height_hu
    hull_min = (ox - ax, oy - ay, hull_z_min)
    hull_max = (ox + ax, oy + ay, hull_z_max)
    for vol in backend.inspection_volumes():
        cat = str(getattr(vol, "category", "") or "").strip().lower()
        if cat not in blocking_volume_categories:
            continue
        vmin = (float(vol.bounds_min[0]), float(vol.bounds_min[1]), float(vol.bounds_min[2]))
        vmax = (float(vol.bounds_max[0]), float(vol.bounds_max[1]), float(vol.bounds_max[2]))
        if (
            hull_z_min < vmax[2]
            and hull_z_max > vmin[2]
            and _obb_overlaps_aabb_xy(ox, oy, hx, hy, yaw_degrees, (vmin[0], vmin[1]), (vmax[0], vmax[1]))
        ):
            lbl = getattr(vol, "label", "") or cat
            return (False, f"Inside {lbl} volume")

    # 2b) Solid overlay .mprefab scaled rotated OBBs & blocking embedded zones.
    overlay_doc = getattr(backend, "overlay", None)
    if overlay_doc is not None and hasattr(overlay_doc, "mprefab_instances"):
        blocks_clip = "clip" in blocking_volume_categories
        blocks_pclip = "playerclip" in blocking_volume_categories
        for mp in overlay_doc.mprefab_instances():
            if ignore_object_id is not None and mp.instance_id == ignore_object_id:
                continue
            sc = float(getattr(mp, "scale", 1.0))
            yaw_mp = float(mp.angles[1])
            if mp.solid and blocks_clip:
                _lbl, cx, cy, cos_b, sin_b, bhx, bhy, _rad, z0, z1 = mprefab_world_obb_tuple(
                    mp.asset_id, mp.bounds_min_hu, mp.bounds_max_hu, mp.origin, yaw_mp, scale=sc
                )
                if hull_z_min < z1 and hull_z_max > z0 and _obb_overlaps_obb_xy(
                    ox, oy, hx, hy, yaw_degrees, cx, cy, cos_b, sin_b, bhx, bhy
                ):
                    return (False, f"Overlaps solid .mprefab '{mp.label or mp.asset_id}'")
            if mp.emit_zones and (blocks_clip or blocks_pclip):
                for z in mp.zones:
                    wz = transform_mprefab_zone_to_world(z, mp.origin, yaw_mp, scale=sc)
                    if wz is None:
                        continue
                    zspec = map_zone_spec(wz.zone_kind)
                    if not (
                        (blocks_clip and zspec.blocks_vehicles)
                        or (blocks_pclip and zspec.blocks_infantry)
                    ):
                        continue
                    bb = wz.bounds_aabb
                    if (
                        hull_z_min < bb.max_hu[2]
                        and hull_z_max > bb.min_hu[2]
                        and _obb_overlaps_aabb_xy(
                            ox, oy, hx, hy, yaw_degrees, (bb.min_hu[0], bb.min_hu[1]), (bb.max_hu[0], bb.max_hu[1])
                        )
                    ):
                        return (False, f"Inside .mprefab {wz.zone_type} zone")

    # 3) Optional overlap against existing solid VMF props & sibling spawns via spatial radius query.
    if check_entity_overlaps:
        from ..stock_prop_scaling import scene_object_is_solid_prop

        search_r = max(ax, ay) + 512.0
        for obj in backend.objects.query_radius(ox, oy, search_r):
            if ignore_object_id is not None and obj.object_id == ignore_object_id:
                continue
            oc = str(obj.classname or "").strip().lower()
            if is_player_spawn_classname(oc):
                if (
                    abs(ox - float(obj.origin[0])) < ax + PLAYER_HULL_HALF_XY_HU
                    and abs(oy - float(obj.origin[1])) < ay + PLAYER_HULL_HALF_XY_HU
                    and abs(oz - float(obj.origin[2])) < max(height_hu, PLAYER_HULL_HEIGHT_HU)
                ):
                    return (False, f"Overlaps spawn '{obj.label or obj.object_id}'")
            elif scene_object_is_solid_prop(obj) and obj.bounds_min and obj.bounds_max:
                pmin = (
                    float(obj.origin[0]) + float(obj.bounds_min[0]),
                    float(obj.origin[1]) + float(obj.bounds_min[1]),
                    float(obj.origin[2]) + float(obj.bounds_min[2]),
                )
                pmax = (
                    float(obj.origin[0]) + float(obj.bounds_max[0]),
                    float(obj.origin[1]) + float(obj.bounds_max[1]),
                    float(obj.origin[2]) + float(obj.bounds_max[2]),
                )
                if _aabb_overlaps(hull_min, hull_max, pmin, pmax):
                    return (False, f"Overlaps solid prop '{obj.label or obj.classname}'")

    return (True, "Clear")


def evaluate_vmf_entity_placement_hull(
    backend: Any,
    classname: str,
    origin_xyz: tuple[float, float, float],
    *,
    yaw_degrees: float = 0.0,
    half_extents_xyz: tuple[float, float, float] | None = None,
    ignore_object_id: str | None = None,
    build_context: EmpiresBuildContext | None = None,
    label: str = "",
) -> CollisionGhostEvaluation:
    """Evaluate physical placement clearance for a VMF entity at *origin_xyz* (O(log N) BVH)."""
    ox, oy, oz = float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])
    cname = str(classname or "").strip()
    disp = label or cname or "Entity"

    # 1) Team player spawn: exact 32x32x72 HU Source player hull.
    if is_player_spawn_classname(cname):
        ok, why = _check_physical_bvh_and_volumes(
            backend,
            (ox, oy, oz),
            hx=PLAYER_HULL_HALF_XY_HU,
            hy=PLAYER_HULL_HALF_XY_HU,
            height_hu=PLAYER_HULL_HEIGHT_HU,
            yaw_degrees=0.0,
            blocking_volume_categories=frozenset(("clip", "playerclip", "water")),
            ground_epsilon_hu=GROUND_CONTACT_EPSILON_HU,
            ground_lift_hu=4.0,
            ignore_object_id=ignore_object_id,
            check_entity_overlaps=True,
        )
        reason = "Clear (32×32×72 player hull)" if ok else f"Blocked: {why}"
        return CollisionGhostEvaluation(
            ok=ok,
            reason=reason,
            color_rgb=GREEN_GHOST_RGB if ok else RED_GHOST_RGB,
            origin_xyz=(ox, oy, oz),
            half_extents_xy=(PLAYER_HULL_HALF_XY_HU, PLAYER_HULL_HALF_XY_HU),
            height_hu=PLAYER_HULL_HEIGHT_HU,
            yaw_degrees=float(yaw_degrees),
            subject_kind="player_spawn",
            label=disp,
        )

    # 2) Empires buildings: delegate to canonical core/empires_build_rules.py (uses full physical BVH!).
    bldg = resolve_empires_building_for_classname(cname)
    if bldg is not None:
        faction, kind = bldg
        spec = get_building_spec(faction, kind)
        ctx = build_context if build_context is not None else EmpiresBuildContext(None, None, scene_backend=backend)
        ev = evaluate_placement_point(
            ctx,
            faction,
            kind,
            ox,
            oy,
            float(yaw_degrees),
            profile=BuildRuleProfile.EMPIRES_INGAME,
        )
        hx = max(16.0, float(spec.length_hu) * 0.5)
        hy = max(16.0, float(spec.width_hu) * 0.5)
        hh = max(32.0, float(spec.height_hu))
        if ev.fits:
            # Also verify physical BVH right at cursor Z (for multi-story interiors where primary_heightfield differs).
            ok_z, why_z = _check_physical_bvh_and_volumes(
                backend,
                (ox, oy, oz),
                hx=hx,
                hy=hy,
                height_hu=hh,
                yaw_degrees=float(yaw_degrees),
                blocking_volume_categories=frozenset(("clip", "comm_restrict", "water")),
                ground_epsilon_hu=10.0,
                ground_lift_hu=10.0,
                ignore_object_id=ignore_object_id,
            )
            ok = ok_z
            reason = f"Clear ({spec.label})" if ok else f"Blocked: {why_z}"
        else:
            blocking = next((iss for iss in ev.issues if iss.blocking), None)
            msg = (
                getattr(blocking, "title", None)
                or getattr(blocking, "summary", None)
                or "Placement rule violation"
            )
            ok = False
            reason = f"Blocked: {msg}"
        return CollisionGhostEvaluation(
            ok=ok,
            reason=reason,
            color_rgb=GREEN_GHOST_RGB if ok else RED_GHOST_RGB,
            origin_xyz=(ox, oy, oz),
            half_extents_xy=(hx, hy),
            height_hu=hh,
            yaw_degrees=float(yaw_degrees),
            subject_kind="building",
            label=spec.label,
        )

    # 3) Commander / Command Vehicle spawn hull.
    if is_commander_classname(cname):
        hx = float(COMMANDER_COLLISION_RADIUS_HU)
        hy = float(COMMANDER_COLLISION_RADIUS_HU) * 0.72
        hh = COMMANDER_HULL_HEIGHT_HU
        ok, why = _check_physical_bvh_and_volumes(
            backend,
            (ox, oy, oz),
            hx=hx,
            hy=hy,
            height_hu=hh,
            yaw_degrees=float(yaw_degrees),
            blocking_volume_categories=frozenset(("clip", "comm_restrict", "water")),
            ground_epsilon_hu=8.0,
            ground_lift_hu=12.0,
            ignore_object_id=ignore_object_id,
        )
        reason = "Clear (Commander hull)" if ok else f"Blocked: {why}"
        return CollisionGhostEvaluation(
            ok=ok,
            reason=reason,
            color_rgb=GREEN_GHOST_RGB if ok else RED_GHOST_RGB,
            origin_xyz=(ox, oy, oz),
            half_extents_xy=(hx, hy),
            height_hu=hh,
            yaw_degrees=float(yaw_degrees),
            subject_kind="commander",
            label=disp,
        )

    # 4) Generic prop / entity bounds hull.
    if half_extents_xyz is not None:
        hx = max(12.0, float(half_extents_xyz[0]))
        hy = max(12.0, float(half_extents_xyz[1]))
        hh = max(24.0, float(half_extents_xyz[2]) * 2.0)
    else:
        hx, hy, hh = 24.0, 24.0, 64.0
    ok, why = _check_physical_bvh_and_volumes(
        backend,
        (ox, oy, oz),
        hx=hx,
        hy=hy,
        height_hu=hh,
        yaw_degrees=float(yaw_degrees),
        blocking_volume_categories=frozenset(("clip",)),
        ground_epsilon_hu=GROUND_CONTACT_EPSILON_HU,
        ground_lift_hu=10.0,
        ignore_object_id=ignore_object_id,
    )
    return CollisionGhostEvaluation(
        ok=ok,
        reason=f"Clear ({disp})" if ok else f"Blocked: {why}",
        color_rgb=GREEN_GHOST_RGB if ok else RED_GHOST_RGB,
        origin_xyz=(ox, oy, oz),
        half_extents_xy=(hx, hy),
        height_hu=hh,
        yaw_degrees=float(yaw_degrees),
        subject_kind="prop",
        label=disp,
    )


def evaluate_playtest_spawn_hull(
    scene_or_field: Any,
    origin_xyz: tuple[float, float, float],
    *,
    mode: str = "walk",
    vehicle_id: str = DEFAULT_VEHICLE_ID,
    yaw_degrees: float = 0.0,
    clip_boxes: Sequence[tuple[float, float, float, float, float, float]] = (),
    solid_obbs: Sequence[PlaytestSolidObb] = (),
    water_level_hu: float | None = None,
) -> CollisionGhostEvaluation:
    """Validate an infantry (32×32×72) or Empires vehicle (all 14 specs) Spawn-Here point."""
    ox, oy, oz = float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])
    is_tank = str(mode).strip().lower() == "tank"
    if is_tank:
        spec = get_vehicle_spec(vehicle_id)
        hx = max(32.0, float(spec.half_length_hu))
        hy = max(32.0, float(spec.half_width_hu))
        hh = max(64.0, float(spec.gunner_eye_z_hu) + 24.0)
        label = spec.label
        vols = frozenset(("clip", "water"))
        lift = max(14.0, float(spec.ground_clearance_hu))
        max_slope = float(spec.hard_wall_slope_deg)
        min_floor_nz = math.cos(math.radians(max_slope))
        max_ford = float(spec.max_ford_depth_hu)
    else:
        hx = PLAYER_HULL_HALF_XY_HU
        hy = PLAYER_HULL_HALF_XY_HU
        hh = PLAYER_HULL_HEIGHT_HU
        label = "Infantry (32×32×72)"
        vols = frozenset(("clip", "playerclip", "water"))
        lift = 4.0
        max_slope = 45.0
        min_floor_nz = math.cos(math.radians(45.0))
        max_ford = 40.0

    # VMF SceneBackend path: full unfiltered BVH check (ignores Quick-Hide and Z-Cutaway!).
    if hasattr(scene_or_field, "surface") and hasattr(scene_or_field, "inspection_volumes"):
        ok, why = _check_physical_bvh_and_volumes(
            scene_or_field,
            (ox, oy, oz),
            hx=hx,
            hy=hy,
            height_hu=hh,
            yaw_degrees=float(yaw_degrees),
            blocking_volume_categories=vols,
            ground_epsilon_hu=GROUND_CONTACT_EPSILON_HU,
            ground_lift_hu=lift,
            max_slope_deg=max_slope,
            min_floor_normal_z=min_floor_nz,
            water_max_ford_depth_hu=None,
        )
        if ok:
            from ..stock_prop_scaling import collect_vmf_solid_prop_playtest_obbs

            hull_z0, hull_z1 = oz + GROUND_CONTACT_EPSILON_HU, oz + hh
            for cx, cy, cos_b, sin_b, bhx, bhy, z0, z1 in (*solid_obbs, *collect_vmf_solid_prop_playtest_obbs(scene_or_field)):
                if hull_z0 < float(z1) and hull_z1 > float(z0) and _obb_overlaps_obb_xy(
                    ox, oy, hx, hy, float(yaw_degrees), cx, cy, cos_b, sin_b, bhx, bhy
                ):
                    ok, why = False, "Overlaps solid prop / obstacle"
                    break
        return CollisionGhostEvaluation(
            ok=ok,
            reason=f"Clear ({label})" if ok else f"Blocked: {why}",
            color_rgb=GREEN_GHOST_RGB if ok else RED_GHOST_RGB,
            origin_xyz=(ox, oy, oz),
            half_extents_xy=(hx, hy),
            height_hu=hh,
            yaw_degrees=float(yaw_degrees),
            subject_kind="playtest_vehicle" if is_tank else "playtest_infantry",
            label=label,
        )

    # Procedural HeightField path: rotated footprint bounds, slope/clearance, water depth, and OBB clip boxes.
    kind_tag = "playtest_vehicle" if is_tank else "playtest_infantry"
    min_corner_z = oz
    max_corner_z = oz
    if scene_or_field is not None and hasattr(scene_or_field, "min_x_hu"):
        ax, ay = _rotated_xy_aabb_half_extents(hx, hy, yaw_degrees)
        if (
            ox - ax < float(scene_or_field.min_x_hu)
            or ox + ax > float(scene_or_field.max_x_hu)
            or oy - ay < float(scene_or_field.min_y_hu)
            or oy + ay > float(scene_or_field.max_y_hu)
        ):
            return CollisionGhostEvaluation(
                False, "Blocked: Outside playable map bounds", RED_GHOST_RGB,
                (ox, oy, oz), (hx, hy), hh, float(yaw_degrees), kind_tag, label,
            )
        if hasattr(scene_or_field, "sample_world"):
            cz = float(scene_or_field.sample_world(ox, oy))
            corners = _oriented_footprint_corners_xy(ox, oy, hx, hy, yaw_degrees)
            corner_zs = [float(scene_or_field.sample_world(cx, cy)) for cx, cy in corners]
            min_corner_z = min(cz, *corner_zs)
            max_corner_z = max(cz, *corner_zs)
            # Local gradient across rotated forward & lateral axes
            step = max(24.0, min(64.0, min(hx, hy)))
            zx_lo = float(scene_or_field.sample_world(max(float(scene_or_field.min_x_hu), ox - step), oy))
            zx_hi = float(scene_or_field.sample_world(min(float(scene_or_field.max_x_hu), ox + step), oy))
            zy_lo = float(scene_or_field.sample_world(ox, max(float(scene_or_field.min_y_hu), oy - step)))
            zy_hi = float(scene_or_field.sample_world(ox, min(float(scene_or_field.max_y_hu), oy + step)))
            gx = (zx_hi - zx_lo) / max(2.0 * step, 1e-3)
            gy = (zy_hi - zy_lo) / max(2.0 * step, 1e-3)
            slope_deg = math.degrees(math.atan(math.hypot(gx, gy)))
            if slope_deg > max_slope:
                return CollisionGhostEvaluation(
                    False, f"Blocked: Terrain slope too steep ({slope_deg:.0f}° > {max_slope:.0f}°)", RED_GHOST_RGB,
                    (ox, oy, oz), (hx, hy), hh, float(yaw_degrees), kind_tag, label,
                )
            if is_tank:
                # Check belly/high-centering & steep roll across rotated vehicle corners
                avg_corners = 0.25 * sum(corner_zs)
                if cz - avg_corners > float(lift) + 18.0:
                    return CollisionGhostEvaluation(
                        False, "Blocked: Crest high-centers vehicle hull", RED_GHOST_RGB,
                        (ox, oy, oz), (hx, hy), hh, float(yaw_degrees), kind_tag, label,
                    )
                for (cx, cy), corner_z in zip(corners, corner_zs):
                    dist_c = math.hypot(cx - ox, cy - oy)
                    if dist_c > 1e-3:
                        chord_deg = math.degrees(math.atan(abs(corner_z - cz) / dist_c))
                        if chord_deg > max_slope + 4.0:
                            return CollisionGhostEvaluation(
                                False, f"Blocked: Steep drop/cliff under hull ({chord_deg:.0f}°)", RED_GHOST_RGB,
                                (ox, oy, oz), (hx, hy), hh, float(yaw_degrees), kind_tag, label,
                            )
    if water_level_hu is not None:
        if float(water_level_hu) - min_corner_z > max_ford:
            return CollisionGhostEvaluation(
                False, f"Blocked: Too deep underwater ({float(water_level_hu) - min_corner_z:.0f} HU)", RED_GHOST_RGB,
                (ox, oy, oz), (hx, hy), hh, float(yaw_degrees), kind_tag, label,
            )
    hull_z_min = min_corner_z + GROUND_CONTACT_EPSILON_HU
    hull_z_max = max_corner_z + hh
    for box in clip_boxes:
        if (
            hull_z_min < float(box[5])
            and hull_z_max > float(box[2])
            and _obb_overlaps_aabb_xy(ox, oy, hx, hy, yaw_degrees, (float(box[0]), float(box[1])), (float(box[3]), float(box[4])))
        ):
            return CollisionGhostEvaluation(
                False, "Blocked: Inside clip / block zone", RED_GHOST_RGB,
                (ox, oy, oz), (hx, hy), hh, float(yaw_degrees), kind_tag, label,
            )
    for cx, cy, cos_b, sin_b, bhx, bhy, z0, z1 in solid_obbs:
        if (
            hull_z_min < float(z1)
            and hull_z_max > float(z0)
            and _obb_overlaps_obb_xy(ox, oy, hx, hy, yaw_degrees, cx, cy, cos_b, sin_b, bhx, bhy)
        ):
            return CollisionGhostEvaluation(
                False, "Blocked: Inside solid .mprefab / obstacle", RED_GHOST_RGB,
                (ox, oy, oz), (hx, hy), hh, float(yaw_degrees), kind_tag, label,
            )
    return CollisionGhostEvaluation(
        True, f"Clear ({label})", GREEN_GHOST_RGB,
        (ox, oy, oz), (hx, hy), hh, float(yaw_degrees), kind_tag, label,
    )


def collect_vmf_solid_prop_playtest_obbs(
    backend: Any,
) -> tuple[tuple[float, float, float, float, float, float, float, float], ...]:
    """Return rotated world OBBs ``(cx, cy, cos_yaw, sin_yaw, hx, hy, z0, z1)`` for solid VMF props."""

    from ..stock_prop_scaling import scene_object_is_solid_prop

    out: list[tuple[float, float, float, float, float, float, float, float]] = []
    if backend is None or not hasattr(backend, "objects"):
        return ()
    for obj in backend.objects.active_objects():
        if not scene_object_is_solid_prop(obj):
            continue
        ox, oy, oz = float(obj.origin[0]), float(obj.origin[1]), float(obj.origin[2])
        yaw = float(obj.angles[1]) if len(obj.angles) >= 2 else 0.0
        rad = math.radians(yaw)
        cy, sy = math.cos(rad), math.sin(rad)
        if obj.bounds_min is not None and obj.bounds_max is not None:
            lx = 0.5 * (float(obj.bounds_min[0]) + float(obj.bounds_max[0]))
            ly = 0.5 * (float(obj.bounds_min[1]) + float(obj.bounds_max[1]))
            hx = max(8.0, 0.5 * (float(obj.bounds_max[0]) - float(obj.bounds_min[0])))
            hy = max(8.0, 0.5 * (float(obj.bounds_max[1]) - float(obj.bounds_min[1])))
            z0 = oz + float(obj.bounds_min[2])
            z1 = oz + float(obj.bounds_max[2])
            cx = ox + lx * cy - ly * sy
            cy_w = oy + lx * sy + ly * cy
        else:
            r = max(16.0, float(getattr(obj, "footprint_radius_hu", 32.0)))
            hx = hy = r
            cx, cy_w = ox, oy
            z0, z1 = oz, oz + max(64.0, r * 2.0)
        out.append((cx, cy_w, cy, sy, hx, hy, z0, z1))
    return tuple(out)


__all__ = [
    "COMMANDER_HULL_HEIGHT_HU",
    "GREEN_GHOST_RGB",
    "GROUND_CONTACT_EPSILON_HU",
    "RED_GHOST_RGB",
    "CollisionGhostEvaluation",
    "collect_vmf_solid_prop_playtest_obbs",
    "evaluate_playtest_spawn_hull",
    "evaluate_vmf_entity_placement_hull",
    "is_commander_classname",
    "is_player_spawn_classname",
    "playtest_yaw_to_source_yaw",
    "resolve_empires_building_for_classname",
]
