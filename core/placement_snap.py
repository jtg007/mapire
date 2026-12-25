"""Pure-core Rust-BVH physics placement snapping: ``drop_to_ground`` & ``verify_hull_free`` (Stage 5C).

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Mapping, Sequence

from .agent_context import raycast_heightfield
from .catalog_schemas import UnifiedCatalogIndex
from .empires_build_catalog import COMMANDER_COLLISION_RADIUS_HU, get_building_spec
from .mprefab import extract_vmf_mprefabs
from .mprefab_geometry import mprefab_world_obb_tuple
from .project_state import ProjectState
from .scene.vmf_balance_audit import PLAYER_HULL_HALF_XY_HU, PLAYER_HULL_HEIGHT_HU
from .scene.vmf_collision_ghost import (
    COMMANDER_HULL_HEIGHT_HU,
    GROUND_CONTACT_EPSILON_HU,
    _check_physical_bvh_and_volumes,
    _normalize_surface_hit_normal,
    _obb_overlaps_obb_xy,
    _rotated_xy_aabb_half_extents,
    is_commander_classname,
    is_player_spawn_classname,
    resolve_empires_building_for_classname,
)
from .scene.vmf_math import aabb_overlaps as _aabb_overlaps

VerifyHullMode = Literal[False, "strict", "nudge"]
DEFAULT_MAX_NUDGE_HU: float = 128.0
_SPIRAL_RADII_HU = (16.0, 32.0, 48.0, 64.0, 80.0, 96.0, 112.0, 128.0, 160.0, 192.0, 224.0, 256.0)
Vec3 = tuple[float, float, float]


class PlacementSnapError(ValueError):
    """Structured error raised when ``drop_to_ground`` or ``verify_hull_free`` fails."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code, self.message = str(code), str(message)


@dataclass(frozen=True)
class PlacementSnapOptions:
    """Parsed Stage 5C physics-snapping options for a single batch operation."""

    drop_to_ground: bool = False
    ground_clearance_hu: float = 0.0
    align_to_ground_normal: float = 0.0
    verify_hull_free: VerifyHullMode = False
    max_nudge_hu: float = DEFAULT_MAX_NUDGE_HU
    explicit_bbox_min_hu: Vec3 | None = None
    explicit_bbox_max_hu: Vec3 | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.drop_to_ground or self.verify_hull_free)


@dataclass(frozen=True)
class PlacementSnapOutcome:
    """Snapped origin, angles, and compact receipt metadata for one placed/moved object."""

    origin: Vec3
    angles: Vec3
    dropped_to_ground: bool = False
    ground_z_hu: float | None = None
    ground_normal: Vec3 | None = None
    hull_status: str = "unchecked"
    nudge_offset_hu: Vec3 = (0.0, 0.0, 0.0)
    initial_block_reason: str | None = None

    def to_receipt_dict(self) -> dict[str, Any]:
        dx, dy, dz = self.nudge_offset_hu
        out: dict[str, Any] = {
            "dropped_to_ground": self.dropped_to_ground,
            "hull_status": self.hull_status,
            "origin_hu": [round(float(v), 2) for v in self.origin],
        }
        if self.ground_z_hu is not None:
            out["ground_z_hu"] = round(float(self.ground_z_hu), 2)
        if self.ground_normal is not None:
            out["ground_normal"] = [round(float(v), 4) for v in self.ground_normal]
        if self.hull_status == "nudged":
            out["nudge_offset_hu"] = [round(dx, 2), round(dy, 2), round(dz, 2)]
            out["nudge_distance_hu"] = round(math.sqrt(dx * dx + dy * dy + dz * dz), 2)
            if self.initial_block_reason:
                out["initial_block_reason"] = self.initial_block_reason
        return out


def parse_placement_snap_options(raw_op: Mapping[str, Any]) -> PlacementSnapOptions:
    """Parse Stage 5C placement-snap fields from a batch operation dict."""
    drop = bool(raw_op.get("drop_to_ground", False))
    clearance = float(raw_op.get("ground_clearance_hu", 0.0) or 0.0)
    align = max(0.0, min(1.0, float(raw_op.get("align_to_ground_normal", 0.0) or 0.0)))
    raw_vh = raw_op.get("verify_hull_free", False)
    if raw_vh is True:
        vh: VerifyHullMode = "strict"
    elif isinstance(raw_vh, str):
        tok = raw_vh.strip().lower()
        if tok in ("strict", "nudge"):
            vh = tok  # type: ignore[assignment]
        elif tok in ("", "false", "off", "none", "0"):
            vh = False
        else:
            raise PlacementSnapError("INVALID_VERIFY_HULL_FREE", f"Invalid verify_hull_free={raw_vh!r}; expected False, 'strict', or 'nudge'.")
    else:
        vh = False
    max_nudge = max(16.0, min(512.0, float(raw_op.get("max_nudge_hu", DEFAULT_MAX_NUDGE_HU) or DEFAULT_MAX_NUDGE_HU)))
    bmin_r, bmax_r = raw_op.get("bbox_min_hu"), raw_op.get("bbox_max_hu")
    bmin = (float(bmin_r[0]), float(bmin_r[1]), float(bmin_r[2])) if isinstance(bmin_r, (list, tuple)) and len(bmin_r) >= 3 else None
    bmax = (float(bmax_r[0]), float(bmax_r[1]), float(bmax_r[2])) if isinstance(bmax_r, (list, tuple)) and len(bmax_r) >= 3 else None
    if bmin is None and bmax is None and isinstance(raw_op.get("hull_size_hu"), (list, tuple)) and len(raw_op["hull_size_hu"]) >= 3:
        sx, sy, sz = (float(raw_op["hull_size_hu"][i]) for i in range(3))
        bmin, bmax = (-0.5 * sx, -0.5 * sy, 0.0), (0.5 * sx, 0.5 * sy, sz)
    return PlacementSnapOptions(drop, clearance, align, vh, max_nudge, bmin, bmax)


def resolve_local_hull_bounds(
    classname: str, *, model_path: str | None = None, scale: float = 1.0,
    explicit_min: Vec3 | None = None, explicit_max: Vec3 | None = None,
    mprefab_bounds: tuple[Vec3, Vec3] | None = None, catalog_index: UnifiedCatalogIndex | None = None,
) -> tuple[Vec3, Vec3]:
    """Resolve scaled local ``(bbox_min_hu, bbox_max_hu)`` from explicit/mprefab/MDL/FGD bounds."""
    sc = max(0.05, float(scale))
    if explicit_min is not None and explicit_max is not None:
        raw_min, raw_max = explicit_min, explicit_max
    elif mprefab_bounds is not None:
        raw_min, raw_max = mprefab_bounds
    elif catalog_index is not None and (cat_bb := catalog_index.resolve_bounds(classname, model_path)) is not None:
        raw_min, raw_max = cat_bb
    elif is_player_spawn_classname(classname):
        raw_min, raw_max = (-PLAYER_HULL_HALF_XY_HU, -PLAYER_HULL_HALF_XY_HU, 0.0), (PLAYER_HULL_HALF_XY_HU, PLAYER_HULL_HALF_XY_HU, PLAYER_HULL_HEIGHT_HU)
    elif (bldg := resolve_empires_building_for_classname(classname)) is not None:
        spec = get_building_spec(bldg[0], bldg[1])
        raw_min, raw_max = (-0.5 * float(spec.length_hu), -0.5 * float(spec.width_hu), 0.0), (0.5 * float(spec.length_hu), 0.5 * float(spec.width_hu), float(spec.height_hu))
    elif is_commander_classname(classname):
        r = float(COMMANDER_COLLISION_RADIUS_HU)
        raw_min, raw_max = (-r, -r * 0.72, 0.0), (r, r * 0.72, COMMANDER_HULL_HEIGHT_HU)
    else:
        raw_min, raw_max = (-16.0, -16.0, 0.0), (16.0, 16.0, 48.0)
    return (
        (min(raw_min[0], raw_max[0]) * sc, min(raw_min[1], raw_max[1]) * sc, min(raw_min[2], raw_max[2]) * sc),
        (max(raw_min[0], raw_max[0]) * sc, max(raw_min[1], raw_max[1]) * sc, max(raw_min[2], raw_max[2]) * sc),
    )


def align_angles_to_normal(base_angles: Vec3, normal: Vec3, weight: float) -> Vec3:
    """Blend Source ``(pitch, yaw, roll)`` proportionally to ground normal ``(nx, ny, nz)``."""
    w = max(0.0, min(1.0, float(weight)))
    p0, yaw, r0 = float(base_angles[0]), float(base_angles[1]) % 360.0, float(base_angles[2])
    nx, ny, nz = float(normal[0]), float(normal[1]), float(normal[2])
    nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
    if w <= 1e-6 or nlen <= 1e-6:
        return (p0, yaw, r0)
    nx, ny, nz = nx / nlen, ny / nlen, nz / nlen
    if nz < 0.0:
        nx, ny, nz = -nx, -ny, -nz
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    lx, ly = nx * cy + ny * sy, -nx * sy + ny * cy
    slope_pitch = math.degrees(math.atan2(lx, max(1e-6, nz)))
    slope_roll = math.degrees(math.asin(max(-1.0, min(1.0, -ly))))
    return (round(p0 + w * slope_pitch, 3), round(yaw, 3), round(r0 + w * slope_roll, 3))


def _raycast_ground_vmf(surface: Any, x: float, y: float, ref_z: float, *, doc: Any = None, committed_brush_ids: frozenset[str] = frozenset()) -> tuple[float, Vec3] | None:
    best: tuple[float, Vec3] | None = None
    bvh = getattr(surface, "bvh", None)
    if bvh is not None:
        probe_z = float(ref_z) + 64.0
        for _ in range(8):
            hit = bvh.raycast((float(x), float(y), probe_z), (0.0, 0.0, -1.0), 16384.0, ignore_water=True)
            if hit is None:
                break
            sk = str(getattr(hit, "surface_kind", "") or "").lower()
            nrm = _normalize_surface_hit_normal(hit.normal, hit.surface_kind)
            if sk != "skybox" and nrm[2] >= 0.25:
                best = (float(hit.z), nrm)
                break
            probe_z = float(hit.z) - 2.0
    if best is None:
        non_sky = [
            h for h in surface.sample_layers_at(float(x), float(y))
            if str(getattr(h, "surface_kind", "") or "").lower() != "skybox"
        ]
        if non_sky:
            below = [h for h in non_sky if float(h.z) <= float(ref_z) + 64.0]
            hit2 = below[0] if below else min(non_sky, key=lambda h: abs(float(h.z) - float(ref_z)))
            best = (float(hit2.z), _normalize_surface_hit_normal(hit2.normal, getattr(hit2, "surface_kind", "brush")))
        else:
            hit2 = surface.sample_ground(float(x), float(y), ref_z=float(ref_z))
            if hit2 is not None and str(getattr(hit2, "surface_kind", "") or "").lower() != "skybox":
                best = (float(hit2.z), _normalize_surface_hit_normal(hit2.normal, getattr(hit2, "surface_kind", "brush")))
    if doc is not None:
        for br in getattr(doc, "convex_brushes", ()):
            if br.brush_id in committed_brush_ids or getattr(br, "physics_class", "solid") == "nonsolid":
                continue
            if br.bounds_min[0] <= x <= br.bounds_max[0] and br.bounds_min[1] <= y <= br.bounds_max[1] and float(br.bounds_max[2]) <= ref_z + 64.0:
                if best is None or float(br.bounds_max[2]) > best[0]:
                    best = (float(br.bounds_max[2]), (0.0, 0.0, 1.0))
    return best


def _raycast_ground_procedural(heightfield: Any | None, convex_brushes: Sequence[Any], x: float, y: float, ref_z: float) -> tuple[float, Vec3] | None:
    best: tuple[float, Vec3] | None = None
    if heightfield is not None:
        hit = raycast_heightfield(heightfield, (float(x), float(y), float(ref_z) + 4096.0), (0.0, 0.0, -1.0))
        if hit is not None:
            best = (float(hit[0][2]), (float(hit[1][0]), float(hit[1][1]), float(hit[1][2])))
    for br in convex_brushes:
        if getattr(br, "physics_class", "solid") == "nonsolid":
            continue
        if br.bounds_min[0] <= x <= br.bounds_max[0] and br.bounds_min[1] <= y <= br.bounds_max[1] and float(br.bounds_max[2]) <= ref_z + 64.0:
            if best is None or float(br.bounds_max[2]) > best[0]:
                best = (float(br.bounds_max[2]), (0.0, 0.0, 1.0))
    return best


def _check_vmf_candidate_overlaps(
    backend: Any, doc: Any, *, ox: float, oy: float, foot_z: float, hx: float, hy: float, height_hu: float, yaw: float, ignore_object_id: str | None
) -> tuple[bool, str]:
    ax, ay = _rotated_xy_aabb_half_extents(hx, hy, yaw)
    hmin, hmax = (ox - ax, oy - ay, foot_z + GROUND_CONTACT_EPSILON_HU), (ox + ax, oy + ay, foot_z + height_hu)
    committed_brushes = {b.brush_id for b in getattr(backend.overlay, "convex_brushes", ())}
    for br in getattr(doc, "convex_brushes", ()):
        if br.brush_id not in committed_brushes and getattr(br, "physics_class", "solid") != "nonsolid" and _aabb_overlaps(hmin, hmax, br.bounds_min, br.bounds_max):
            return False, f"Overlaps candidate brush '{br.brush_id}'"
    committed_ents = {e.entity_id for e in getattr(backend.overlay, "added_entities", ())}
    for ent in getattr(doc, "added_entities", ()):
        if ent.entity_id != ignore_object_id and ent.entity_id not in committed_ents and is_player_spawn_classname(ent.classname):
            ex, ey, ez = (float(ent.origin[i]) for i in range(3))
            if abs(ox - ex) < ax + PLAYER_HULL_HALF_XY_HU and abs(oy - ey) < ay + PLAYER_HULL_HALF_XY_HU and abs(foot_z - ez) < max(height_hu, PLAYER_HULL_HEIGHT_HU):
                return False, f"Overlaps candidate spawn '{ent.entity_id}'"
    committed_mps = {m.instance_id for m in extract_vmf_mprefabs(backend.overlay)}
    for mp in extract_vmf_mprefabs(doc):
        if mp.instance_id == ignore_object_id or mp.instance_id in committed_mps or not mp.solid:
            continue
        _l, cx, cy, cb, sb, bhx, bhy, _r, z0, z1 = mprefab_world_obb_tuple(mp.asset_id, mp.bounds_min_hu, mp.bounds_max_hu, mp.origin, float(mp.angles[1]), scale=float(mp.scale))
        if hmin[2] < z1 and hmax[2] > z0 and _obb_overlaps_obb_xy(ox, oy, hx, hy, yaw, cx, cy, cb, sb, bhx, bhy):
            return False, f"Overlaps candidate .mprefab '{mp.instance_id}'"
    return True, "Clear"


def _spiral_offsets(max_nudge_hu: float) -> list[tuple[float, float, float]]:
    radii = [r for r in _SPIRAL_RADII_HU if r <= max_nudge_hu + 1e-6]
    if not radii or abs(radii[-1] - max_nudge_hu) > 4.0:
        radii.append(float(max_nudge_hu))
    return [
        (r * math.cos(2.0 * math.pi * k / (8 if r <= 32.0 else 16)), r * math.sin(2.0 * math.pi * k / (8 if r <= 32.0 else 16)), r)
        for r in radii
        for k in range(8 if r <= 32.0 else 16)
    ]


def snap_vmf_placement(
    backend: Any, doc: Any, *, classname: str, origin: Vec3, angles: Vec3,
    options: PlacementSnapOptions, model_path: str | None = None, scale: float = 1.0,
    mprefab_bounds: tuple[Vec3, Vec3] | None = None, catalog_index: UnifiedCatalogIndex | None = None,
    ignore_object_id: str | None = None,
) -> PlacementSnapOutcome:
    """Apply Stage 5C ``drop_to_ground`` and/or ``verify_hull_free`` against a VMF ``CompositeBVH``."""
    if not options.enabled:
        return PlacementSnapOutcome(origin=origin, angles=angles)
    bmin, bmax = resolve_local_hull_bounds(
        classname, model_path=model_path, scale=scale, explicit_min=options.explicit_bbox_min_hu,
        explicit_max=options.explicit_bbox_max_hu, mprefab_bounds=mprefab_bounds, catalog_index=catalog_index,
    )
    foot_off_z, hx, hy, hull_h = float(bmin[2]), max(8.0, 0.5 * (bmax[0] - bmin[0])), max(8.0, 0.5 * (bmax[1] - bmin[1])), max(16.0, bmax[2] - bmin[2])
    is_spawn = is_player_spawn_classname(classname)
    hull_yaw = 0.0 if is_spawn else float(angles[1])
    block_vols = frozenset(("clip", "playerclip", "water")) if is_spawn else frozenset(("clip", "water"))

    ox, oy, oz = (float(origin[0]), float(origin[1]), float(origin[2]))
    committed_bids = frozenset(b.brush_id for b in getattr(backend.overlay, "convex_brushes", ()))
    g_hit = _raycast_ground_vmf(backend.surface, ox, oy, oz, doc=doc, committed_brush_ids=committed_bids)
    base_gz, g_nrm = (g_hit[0], g_hit[1]) if g_hit is not None else (None, None)
    if options.drop_to_ground:
        if g_hit is None:
            raise PlacementSnapError("GROUND_NOT_FOUND", f"drop_to_ground found no solid surface under ({ox:.1f}, {oy:.1f}, {oz:.1f}).")
        oz = g_hit[0] + options.ground_clearance_hu - foot_off_z
        out_angles = align_angles_to_normal(angles, g_hit[1], options.align_to_ground_normal)
    else:
        out_angles = angles
    if not options.verify_hull_free:
        return PlacementSnapOutcome((round(ox, 2), round(oy, 2), round(oz, 2)), out_angles, options.drop_to_ground, base_gz, g_nrm)

    def _is_clear(cx: float, cy: float, cz: float) -> tuple[bool, str]:
        fz = cz + foot_off_z
        ok1, why1 = _check_physical_bvh_and_volumes(
            backend, (cx, cy, fz), hx=hx, hy=hy, height_hu=hull_h, yaw_degrees=hull_yaw,
            blocking_volume_categories=block_vols, ground_epsilon_hu=GROUND_CONTACT_EPSILON_HU,
            ground_lift_hu=4.0 if is_spawn else 10.0, ignore_object_id=ignore_object_id, check_entity_overlaps=True,
        )
        return (False, why1) if not ok1 else _check_vmf_candidate_overlaps(
            backend, doc, ox=cx, oy=cy, foot_z=fz, hx=hx, hy=hy, height_hu=hull_h, yaw=hull_yaw, ignore_object_id=ignore_object_id
        )

    ok0, why0 = _is_clear(ox, oy, oz)
    if ok0:
        return PlacementSnapOutcome((round(ox, 2), round(oy, 2), round(oz, 2)), out_angles, options.drop_to_ground, base_gz, g_nrm, "clear")
    if options.verify_hull_free == "strict":
        raise PlacementSnapError("HULL_COLLISION", f"verify_hull_free='strict' blocked {classname} ({hx*2:.0f}x{hy*2:.0f}x{hull_h:.0f} HU) at ({ox:.1f}, {oy:.1f}, {oz:.1f}): {why0}")

    orig_foot_z = oz + foot_off_z
    ref_floor = base_gz if (options.drop_to_ground and base_gz is not None) else (base_gz if (base_gz is not None and abs(base_gz - orig_foot_z) <= 64.0) else orig_foot_z)
    z_lift = options.ground_clearance_hu if options.drop_to_ground else max(0.0, orig_foot_z - ref_floor)
    for dx, dy, rad in _spiral_offsets(options.max_nudge_hu):
        cx, cy = ox + dx, oy + dy
        cg = _raycast_ground_vmf(backend.surface, cx, cy, ref_floor, doc=doc, committed_brush_ids=committed_bids)
        if cg is None or abs(cg[0] - ref_floor) > max(64.0, rad * 0.75):
            continue
        cz = cg[0] + z_lift - foot_off_z
        if _is_clear(cx, cy, cz)[0]:
            n_ang = align_angles_to_normal(angles, cg[1], options.align_to_ground_normal) if options.drop_to_ground else out_angles
            return PlacementSnapOutcome((round(cx, 2), round(cy, 2), round(cz, 2)), n_ang, options.drop_to_ground, cg[0], cg[1], "nudged", (cx - ox, cy - oy, cz - oz), why0)
    raise PlacementSnapError("HULL_COLLISION_NO_FREE_SPOT", f"verify_hull_free='nudge' found no free space within {options.max_nudge_hu:.0f} HU for {classname} (initial block: {why0}).")


def snap_procedural_placement(
    state: ProjectState, terrain_result: Any | None, *, classname: str, x: float, y: float,
    z_offset_hu: float, angles: Vec3, options: PlacementSnapOptions, model_path: str | None = None,
    scale: float = 1.0, mprefab_bounds: tuple[Vec3, Vec3] | None = None,
    catalog_index: UnifiedCatalogIndex | None = None, ignore_object_id: str | None = None,
) -> PlacementSnapOutcome:
    """Apply Stage 5C ``drop_to_ground`` and/or ``verify_hull_free`` in procedural mode."""
    hf = terrain_result.heightfield if terrain_result is not None else None
    g_hit = _raycast_ground_procedural(hf, state.convex_brushes, x, y, 4096.0)
    gz0 = g_hit[0] if g_hit is not None else 0.0
    if not options.enabled:
        return PlacementSnapOutcome((float(x), float(y), gz0 + float(z_offset_hu)), angles)
    bmin, bmax = resolve_local_hull_bounds(
        classname, model_path=model_path, scale=scale, explicit_min=options.explicit_bbox_min_hu,
        explicit_max=options.explicit_bbox_max_hu, mprefab_bounds=mprefab_bounds, catalog_index=catalog_index,
    )
    foot_off_z, hx, hy, hull_h = float(bmin[2]), max(8.0, 0.5 * (bmax[0] - bmin[0])), max(8.0, 0.5 * (bmax[1] - bmin[1])), max(16.0, bmax[2] - bmin[2])
    dmap, yaw = {d.asset_id: d for d in state.mprefab_definitions}, float(angles[1])

    def _is_clear_proc(cx: float, cy: float, cz: float) -> tuple[bool, str]:
        fz = cz + foot_off_z
        ax, ay = _rotated_xy_aabb_half_extents(hx, hy, yaw)
        hmin, hmax = (cx - ax, cy - ay, fz + GROUND_CONTACT_EPSILON_HU), (cx + ax, cy + ay, fz + hull_h)
        for br in state.convex_brushes:
            if getattr(br, "physics_class", "solid") != "nonsolid" and _aabb_overlaps(hmin, hmax, br.bounds_min, br.bounds_max):
                return False, f"Solid brush '{br.brush_id}' intersects hull"
        for mp in state.mprefab_instances:
            if mp.instance_id == ignore_object_id or not mp.solid or (defn := dmap.get(mp.asset_id)) is None:
                continue
            mg = _raycast_ground_procedural(hf, (), mp.x, mp.y, 4096.0)
            mz = (mg[0] if mg else 0.0) + float(mp.z_offset_hu)
            _l, mcx, mcy, cb, sb, bhx, bhy, _r, z0, z1 = mprefab_world_obb_tuple(mp.asset_id, defn.bounds_min_hu, defn.bounds_max_hu, (mp.x, mp.y, mz), mp.yaw_degrees, scale=float(mp.scale))
            if hmin[2] < z1 and hmax[2] > z0 and _obb_overlaps_obb_xy(cx, cy, hx, hy, yaw, mcx, mcy, cb, sb, bhx, bhy):
                return False, f"Solid .mprefab '{mp.instance_id}' intersects hull"
        return True, "Clear"

    cz0 = (gz0 + options.ground_clearance_hu - foot_off_z) if options.drop_to_ground else (gz0 + float(z_offset_hu))
    ang0 = align_angles_to_normal(angles, g_hit[1], options.align_to_ground_normal) if (options.drop_to_ground and g_hit) else angles
    if not options.verify_hull_free:
        return PlacementSnapOutcome((round(x, 2), round(y, 2), round(cz0, 2)), ang0, options.drop_to_ground, gz0, g_hit[1] if g_hit else None)
    ok0, why0 = _is_clear_proc(x, y, cz0)
    if ok0:
        return PlacementSnapOutcome((round(x, 2), round(y, 2), round(cz0, 2)), ang0, options.drop_to_ground, gz0, g_hit[1] if g_hit else None, "clear")
    if options.verify_hull_free == "strict":
        raise PlacementSnapError("HULL_COLLISION", f"verify_hull_free='strict' blocked {classname}: {why0}")
    for dx, dy, rad in _spiral_offsets(options.max_nudge_hu):
        cx, cy = x + dx, y + dy
        cg = _raycast_ground_procedural(hf, state.convex_brushes, cx, cy, gz0)
        if cg is None or abs(cg[0] - gz0) > max(64.0, rad * 0.75):
            continue
        cz = (cg[0] + options.ground_clearance_hu - foot_off_z) if options.drop_to_ground else (cg[0] + float(z_offset_hu))
        if _is_clear_proc(cx, cy, cz)[0]:
            n_ang = align_angles_to_normal(angles, cg[1], options.align_to_ground_normal) if options.drop_to_ground else ang0
            return PlacementSnapOutcome((round(cx, 2), round(cy, 2), round(cz, 2)), n_ang, options.drop_to_ground, cg[0], cg[1], "nudged", (cx - x, cy - y, cz - cz0), why0)
    raise PlacementSnapError("HULL_COLLISION_NO_FREE_SPOT", f"verify_hull_free='nudge' found no free space within {options.max_nudge_hu:.0f} HU (initial block: {why0}).")


__all__ = [
    "DEFAULT_MAX_NUDGE_HU", "PlacementSnapError", "PlacementSnapOptions", "PlacementSnapOutcome",
    "VerifyHullMode", "align_angles_to_normal", "parse_placement_snap_options",
    "resolve_local_hull_bounds", "snap_procedural_placement", "snap_vmf_placement",
]
