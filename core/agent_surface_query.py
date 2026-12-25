"""Pure-core exact surface, elevation, normal, material, and 3D raycast queries.

Backs ``mapire_sample_surface`` in both Live Studio GUI and Headless Warm RAM
with zero disk I/O and sub-millisecond BVH/HeightField evaluation.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .agent_context import raycast_heightfield, world_xy_to_minimap_sector
from .convex_brush import ConvexBrush, build_convex_brushes_collision_mesh
from .project_state import ProjectState
from .scene.bvh import TriangleBVH
from .scene.interfaces import SurfaceHit
from .scene.vmf_world_brush_thaw import resolve_base_solid_for_side_id
from .terrain.heightfield import HeightField

MAX_SURFACE_POINTS: int = 128
MAX_SURFACE_RAYS: int = 64
DEFAULT_RAY_MAX_DIST_HU: float = 65536.0
MAX_RAY_DIST_HU: float = 262144.0
DEFAULT_LOS_ENDPOINT_MARGIN_HU: float = 2.0


def _r2(value: float) -> float:
    return round(float(value), 2)


def _r3(vec: Sequence[float]) -> list[float]:
    return [round(float(vec[0]), 2), round(float(vec[1]), 2), round(float(vec[2]), 2)]


def _r4(vec: Sequence[float]) -> list[float]:
    return [round(float(vec[0]), 4), round(float(vec[1]), 4), round(float(vec[2]), 4)]


def _parse_point_spec(
    raw: Any,
    index: int,
    *,
    default_ref_z: float | None,
) -> tuple[float, float, float | None]:
    if isinstance(raw, Mapping):
        if "x" not in raw or "y" not in raw:
            raise ValueError(f"points_xy[{index}] object must include numeric 'x' and 'y'.")
        x = float(raw["x"])
        y = float(raw["y"])
        rz = raw.get("ref_z")
        ref_z = float(rz) if rz is not None else default_ref_z
    elif isinstance(raw, (list, tuple)) and len(raw) >= 2:
        x = float(raw[0])
        y = float(raw[1])
        ref_z = float(raw[2]) if len(raw) >= 3 and raw[2] is not None else default_ref_z
    else:
        raise ValueError(f"points_xy[{index}] must be [x, y], [x, y, ref_z], or {{x, y, ref_z}}.")
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"points_xy[{index}] coordinates must be finite.")
    if ref_z is not None and not math.isfinite(ref_z):
        raise ValueError(f"points_xy[{index}] ref_z must be finite.")
    return x, y, ref_z


def _parse_vec3(raw: Any, field_name: str) -> tuple[float, float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError(f"{field_name} must be a 3-element [x, y, z] list.")
    x, y, z = float(raw[0]), float(raw[1]), float(raw[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise ValueError(f"{field_name} values must be finite.")
    return (x, y, z)


def _match_convex_brush_face(
    brushes: Sequence[ConvexBrush],
    point_xyz: tuple[float, float, float],
    normal_xyz: tuple[float, float, float],
    *,
    tol_hu: float = 2.5,
) -> tuple[str | None, str | None]:
    """Identify the ConvexBrush and face material matching a BVH hit point & normal."""
    if not brushes:
        return None, None
    px, py, pz = point_xyz
    nx, ny, nz = normal_xyz
    best_score = -1e9
    best_id: str | None = None
    best_mat: str | None = None
    for br in brushes:
        bmin = br.bounds_min
        bmax = br.bounds_max
        if (
            px < bmin[0] - tol_hu
            or px > bmax[0] + tol_hu
            or py < bmin[1] - tol_hu
            or py > bmax[1] + tol_hu
            or pz < bmin[2] - tol_hu
            or pz > bmax[2] + tol_hu
        ):
            continue
        for face in br.faces:
            fn = face.normal
            plane_err = abs(fn[0] * px + fn[1] * py + fn[2] * pz - face.dist)
            if plane_err > tol_hu:
                continue
            ndot = abs(fn[0] * nx + fn[1] * ny + fn[2] * nz)
            score = ndot * 4.0 - plane_err
            if score > best_score:
                best_score = score
                best_id = br.brush_id
                best_mat = face.material
    return best_id, best_mat


class _VmfMaterialResolver:
    """Fast O(unique_hit_sides) material & base_solid_id resolver for VMF BVH hits."""

    def __init__(self, vmf_backend: Any) -> None:
        self._be = vmf_backend
        overlay = getattr(vmf_backend, "overlay", None)
        self._brushes: tuple[ConvexBrush, ...] = tuple(getattr(overlay, "convex_brushes", ()) or ())
        self._overrides: dict[int, str] = {}
        for ov in getattr(overlay, "face_material_overrides", ()) or ():
            sid = getattr(ov, "side_id", None)
            mat = getattr(ov, "material", None)
            if sid is not None and mat:
                self._overrides[int(sid)] = str(mat)
        mesh = getattr(getattr(vmf_backend, "surface", None), "triangle_mesh", None)
        self._mesh_sids: np.ndarray | None = getattr(mesh, "source_ids", None) if mesh is not None else None
        self._mesh_mids: np.ndarray | None = getattr(mesh, "material_ids", None) if mesh is not None else None
        self._mesh_mats: tuple[str, ...] = tuple(getattr(mesh, "material_names", ()) or ()) if mesh is not None else ()
        self._side_mat_cache: dict[int, str | None] = {}
        self._side_solid_cache: dict[int, tuple[int | None, str | None]] = {}

    def _material_for_side(self, side_id: int) -> str | None:
        if side_id in self._overrides:
            return self._overrides[side_id]
        if side_id in self._side_mat_cache:
            return self._side_mat_cache[side_id]
        mat: str | None = None
        if self._mesh_sids is not None and self._mesh_mids is not None and self._mesh_mats:
            idxs = np.flatnonzero(self._mesh_sids == side_id)
            if idxs.size > 0:
                mid = int(self._mesh_mids[int(idxs[0])])
                if 0 <= mid < len(self._mesh_mats):
                    mat = self._mesh_mats[mid]
        self._side_mat_cache[side_id] = mat
        return mat

    def _base_solid_for_side(self, side_id: int) -> tuple[int | None, str | None]:
        if side_id in self._side_solid_cache:
            return self._side_solid_cache[side_id]
        snap = resolve_base_solid_for_side_id(self._be, side_id)
        if snap is None:
            res = (None, None)
        else:
            res = (int(snap.solid_id), str(snap.primary_material) if snap.primary_material else None)
        self._side_solid_cache[side_id] = res
        return res

    def resolve(
        self,
        hit: SurfaceHit,
    ) -> tuple[str | None, int | None, int | None, str | None]:
        """Return ``(material, source_side_id, base_solid_id, brush_id)`` for *hit*."""
        side_id = SurfaceHit.resolve_valid_side_id(hit)
        if side_id is not None:
            mat = self._material_for_side(side_id)
            base_solid_id, fallback_mat = self._base_solid_for_side(side_id)
            if not mat and fallback_mat:
                mat = fallback_mat
            return mat, side_id, base_solid_id, None
        brush_id, brush_mat = _match_convex_brush_face(
            self._brushes, (hit.x, hit.y, hit.z), hit.normal
        )
        return brush_mat, None, None, brush_id


def _heightfield_normal_and_slope(
    field: HeightField,
    x: float,
    y: float,
) -> tuple[tuple[float, float, float], float]:
    min_x, max_x = float(field.min_x_hu), float(field.max_x_hu)
    min_y, max_y = float(field.min_y_hu), float(field.max_y_hu)
    cell_x = float(field.world_width_hu) / max(1, int(field.grid_width or 2) - 1)
    cell_y = float(field.world_height_hu) / max(1, int(field.grid_height or 2) - 1)
    eps = max(8.0, min(64.0, 0.5 * min(cell_x, cell_y)))
    x0, x1 = max(min_x, x - eps), min(max_x, x + eps)
    y0, y1 = max(min_y, y - eps), min(max_y, y + eps)
    dzdx = (float(field.sample_world(x1, y)) - float(field.sample_world(x0, y))) / max(x1 - x0, 1e-3)
    dzdy = (float(field.sample_world(x, y1)) - float(field.sample_world(x, y0))) / max(y1 - y0, 1e-3)
    nx, ny, nz = -dzdx, -dzdy, 1.0
    nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
    if nlen <= 1e-9:
        return (0.0, 0.0, 1.0), 0.0
    nx, ny, nz = nx / nlen, ny / nlen, nz / nlen
    slope_deg = math.degrees(math.acos(max(-1.0, min(1.0, nz))))
    return (nx, ny, nz), slope_deg


def _procedural_terrain_material(project_state: ProjectState | None, slope_deg: float) -> str | None:
    tex = getattr(project_state, "textures", None) if project_state is not None else None
    if tex is None:
        return None
    cliff_mat = getattr(tex, "cliff_material", None) or getattr(tex, "rock_material", None)
    ground_mat = getattr(tex, "ground_material", None) or getattr(tex, "base_material", None)
    if slope_deg >= 32.0 and cliff_mat:
        return str(cliff_mat)
    if ground_mat:
        return str(ground_mat)
    return str(cliff_mat) if cliff_mat else None


def _select_layer(layers: Sequence[SurfaceHit], ref_z: float | None) -> SurfaceHit | None:
    if not layers:
        return None
    if ref_z is None or len(layers) == 1:
        return layers[0]
    below = [h for h in layers if h.z <= ref_z + 64.0]
    if below:
        return below[0]
    return min(layers, key=lambda h: abs(h.z - ref_z))


def _resolve_bounds_xy(
    vmf_backend: Any | None,
    project_state: ProjectState | None,
    heightfield: HeightField | None,
    bounds_xy: tuple[float, float, float, float] | None,
) -> tuple[float, float, float, float]:
    if bounds_xy is not None:
        return (float(bounds_xy[0]), float(bounds_xy[1]), float(bounds_xy[2]), float(bounds_xy[3]))
    if vmf_backend is not None:
        b = vmf_backend.surface.bounds
        return (float(b.min_x), float(b.max_x), float(b.min_y), float(b.max_y))
    if heightfield is not None:
        return (
            float(heightfield.min_x_hu),
            float(heightfield.max_x_hu),
            float(heightfield.min_y_hu),
            float(heightfield.max_y_hu),
        )
    if project_state is not None:
        hw = 0.5 * float(project_state.map_width_hu)
        hh = 0.5 * float(project_state.map_height_hu)
        return (-hw, hw, -hh, hh)
    return (-8192.0, 8192.0, -8192.0, 8192.0)


def _format_vmf_point_hit(
    x: float,
    y: float,
    hit: SurfaceHit,
    resolver: _VmfMaterialResolver,
    bounds_xy: tuple[float, float, float, float],
    *,
    extra_layers: Sequence[SurfaceHit] = (),
) -> dict[str, Any]:
    mat, side_id, base_solid_id, brush_id = resolver.resolve(hit)
    row: dict[str, Any] = {
        "x": _r2(x),
        "y": _r2(y),
        "z": _r2(hit.z),
        "normal": _r4(hit.normal),
        "slope_deg": _r2(hit.slope_degrees),
        "material": mat,
        "surface_kind": str(hit.surface_kind),
        "sector": world_xy_to_minimap_sector(x, y, bounds_xy),
        "hit": True,
    }
    if side_id is not None:
        row["source_id"] = side_id
    if base_solid_id is not None:
        row["base_solid_id"] = base_solid_id
    if brush_id is not None:
        row["brush_id"] = brush_id
    if extra_layers:
        layer_rows: list[dict[str, Any]] = []
        for lyr in extra_layers:
            lmat, lsid, lbsid, lbid = resolver.resolve(lyr)
            lrow: dict[str, Any] = {
                "z": _r2(lyr.z),
                "normal": _r4(lyr.normal),
                "slope_deg": _r2(lyr.slope_degrees),
                "material": lmat,
                "surface_kind": str(lyr.surface_kind),
            }
            if lbsid is not None:
                lrow["base_solid_id"] = lbsid
            elif lbid is not None:
                lrow["brush_id"] = lbid
            elif lsid is not None:
                lrow["source_id"] = lsid
            layer_rows.append(lrow)
        row["layers"] = layer_rows
    return row


def _sample_procedural_point(
    x: float,
    y: float,
    ref_z: float | None,
    *,
    heightfield: HeightField | None,
    project_state: ProjectState | None,
    proc_brush_bvh: TriangleBVH | None,
    proc_brushes: Sequence[ConvexBrush],
    bounds_xy: tuple[float, float, float, float],
    include_water: bool,
    include_layers: bool,
) -> dict[str, Any]:
    candidates: list[tuple[float, dict[str, Any]]] = []
    if heightfield is not None:
        if (
            float(heightfield.min_x_hu) <= x <= float(heightfield.max_x_hu)
            and float(heightfield.min_y_hu) <= y <= float(heightfield.max_y_hu)
        ):
            tz = float(heightfield.sample_world(x, y))
            nrm, slope = _heightfield_normal_and_slope(heightfield, x, y)
            mat = _procedural_terrain_material(project_state, slope)
            candidates.append(
                (
                    tz,
                    {
                        "x": _r2(x),
                        "y": _r2(y),
                        "z": _r2(tz),
                        "normal": _r4(nrm),
                        "slope_deg": _r2(slope),
                        "material": mat,
                        "surface_kind": "heightfield",
                        "sector": world_xy_to_minimap_sector(x, y, bounds_xy),
                        "hit": True,
                    },
                )
            )
            water = getattr(project_state, "water", None) if project_state is not None else None
            if include_water and water is not None and getattr(water, "enabled", False):
                wz = float(getattr(water, "level_hu", 0.0))
                if wz > tz:
                    candidates.append(
                        (
                            wz,
                            {
                                "x": _r2(x),
                                "y": _r2(y),
                                "z": _r2(wz),
                                "normal": [0.0, 0.0, 1.0],
                                "slope_deg": 0.0,
                                "material": str(getattr(water, "material", "") or "water"),
                                "surface_kind": "water",
                                "sector": world_xy_to_minimap_sector(x, y, bounds_xy),
                                "hit": True,
                            },
                        )
                    )
    if proc_brush_bvh is not None:
        for bhit in proc_brush_bvh.sample_layers_at(x, y, include_water=include_water):
            bid, bmat = _match_convex_brush_face(proc_brushes, (bhit.x, bhit.y, bhit.z), bhit.normal)
            brow: dict[str, Any] = {
                "x": _r2(x),
                "y": _r2(y),
                "z": _r2(bhit.z),
                "normal": _r4(bhit.normal),
                "slope_deg": _r2(bhit.slope_degrees),
                "material": bmat,
                "surface_kind": str(bhit.surface_kind),
                "sector": world_xy_to_minimap_sector(x, y, bounds_xy),
                "hit": True,
            }
            if bid is not None:
                brow["brush_id"] = bid
            candidates.append((float(bhit.z), brow))

    if not candidates:
        return {
            "x": _r2(x),
            "y": _r2(y),
            "z": None,
            "normal": None,
            "slope_deg": None,
            "material": None,
            "surface_kind": None,
            "sector": world_xy_to_minimap_sector(x, y, bounds_xy),
            "hit": False,
        }

    candidates.sort(key=lambda item: -item[0])
    if ref_z is None or len(candidates) == 1:
        chosen = dict(candidates[0][1])
    else:
        below = [item for item in candidates if item[0] <= ref_z + 64.0]
        chosen = dict(below[0][1] if below else min(candidates, key=lambda item: abs(item[0] - ref_z))[1])
    if include_layers:
        chosen["layers"] = [
            {
                "z": row["z"],
                "normal": row["normal"],
                "slope_deg": row["slope_deg"],
                "material": row["material"],
                "surface_kind": row["surface_kind"],
                **({"brush_id": row["brush_id"]} if "brush_id" in row else {}),
            }
            for _, row in candidates
        ]
    return chosen


def _cast_single_ray(
    raw_ray: Any,
    index: int,
    *,
    vmf_backend: Any | None,
    vmf_resolver: _VmfMaterialResolver | None,
    skip_sides: frozenset[int] | None,
    allow_sides: frozenset[int] | None,
    heightfield: HeightField | None,
    project_state: ProjectState | None,
    proc_brush_bvh: TriangleBVH | None,
    proc_brushes: Sequence[ConvexBrush],
    bounds_xy: tuple[float, float, float, float],
) -> dict[str, Any]:
    if not isinstance(raw_ray, Mapping):
        raise ValueError(f"rays[{index}] must be a JSON object.")
    origin = _parse_vec3(raw_ray.get("origin_hu"), f"rays[{index}].origin_hu")
    has_target = raw_ray.get("target_hu") is not None
    has_dir = raw_ray.get("direction") is not None
    if not has_target and not has_dir:
        raise ValueError(f"rays[{index}] requires either 'target_hu' or 'direction'.")

    ignore_water = bool(raw_ray.get("ignore_water", True))
    max_z = float(raw_ray["max_z_hu"]) if raw_ray.get("max_z_hu") is not None else None
    margin = max(0.0, float(raw_ray.get("endpoint_margin_hu", DEFAULT_LOS_ENDPOINT_MARGIN_HU)))

    target_xyz: tuple[float, float, float] | None = None
    target_dist: float | None = None
    if has_target:
        target_xyz = _parse_vec3(raw_ray["target_hu"], f"rays[{index}].target_hu")
        dx = target_xyz[0] - origin[0]
        dy = target_xyz[1] - origin[1]
        dz = target_xyz[2] - origin[2]
        target_dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if target_dist <= max(1e-6, 2.0 * margin):
            return {
                "origin_hu": _r3(origin),
                "target_hu": _r3(target_xyz),
                "target_distance_hu": _r2(target_dist),
                "has_line_of_sight": True,
                "hit": False,
                "hit_hu": None,
                "normal": None,
                "slope_deg": None,
                "distance_hu": None,
                "material": None,
                "surface_kind": None,
                "sector": world_xy_to_minimap_sector(target_xyz[0], target_xyz[1], bounds_xy),
                "base_solid_id": None,
            }
        direction = (dx / target_dist, dy / target_dist, dz / target_dist)
        min_dist = margin
        max_dist = target_dist - margin
    else:
        raw_dir = _parse_vec3(raw_ray["direction"], f"rays[{index}].direction")
        dlen = math.sqrt(raw_dir[0] ** 2 + raw_dir[1] ** 2 + raw_dir[2] ** 2)
        if dlen <= 1e-9:
            raise ValueError(f"rays[{index}].direction must be non-zero.")
        direction = (raw_dir[0] / dlen, raw_dir[1] / dlen, raw_dir[2] / dlen)
        min_dist = max(1e-3, float(raw_ray.get("min_dist_hu", 1e-3)))
        max_dist = max(min_dist + 1.0, min(MAX_RAY_DIST_HU, float(raw_ray.get("max_dist_hu", DEFAULT_RAY_MAX_DIST_HU))))

    hit_xyz: tuple[float, float, float] | None = None
    hit_normal: tuple[float, float, float] | None = None
    hit_slope: float | None = None
    hit_dist: float | None = None
    hit_mat: str | None = None
    hit_kind: str | None = None
    hit_source_id: int | None = None
    hit_base_solid_id: int | None = None
    hit_brush_id: str | None = None

    if vmf_backend is not None and vmf_resolver is not None:
        vhit: SurfaceHit | None = vmf_backend.surface.bvh.raycast(
            origin,
            direction,
            max_dist,
            min_dist=min_dist,
            ignore_water=ignore_water,
            max_z=max_z,
            skip_source_ids=skip_sides,
            allow_source_ids=allow_sides,
        )
        if vhit is not None:
            hit_xyz = (float(vhit.x), float(vhit.y), float(vhit.z))
            hit_normal = vhit.normal
            hit_slope = float(vhit.slope_degrees)
            hit_dist = float(vhit.distance_hu)
            hit_kind = str(vhit.surface_kind)
            hit_mat, hit_source_id, hit_base_solid_id, hit_brush_id = vmf_resolver.resolve(vhit)
    else:
        if heightfield is not None:
            start_pt = (
                origin[0] + direction[0] * min_dist,
                origin[1] + direction[1] * min_dist,
                origin[2] + direction[2] * min_dist,
            )
            hres = raycast_heightfield(heightfield, start_pt, direction, max_dist=max(0.0, max_dist - min_dist))
            if hres is not None:
                hxyz, hnrm, hdist = hres
                total_d = min_dist + hdist
                if max_z is None or hxyz[2] <= max_z:
                    hit_xyz = hxyz
                    hit_normal = hnrm
                    hit_slope = math.degrees(math.acos(max(-1.0, min(1.0, hnrm[2]))))
                    hit_dist = total_d
                    hit_kind = "heightfield"
                    hit_mat = _procedural_terrain_material(project_state, hit_slope)
        if proc_brush_bvh is not None:
            bhit = proc_brush_bvh.raycast(
                origin,
                direction,
                hit_dist if hit_dist is not None else max_dist,
                min_dist=min_dist,
                ignore_water=ignore_water,
                max_z=max_z,
            )
            if bhit is not None and (hit_dist is None or bhit.distance_hu < hit_dist):
                hit_xyz = (float(bhit.x), float(bhit.y), float(bhit.z))
                hit_normal = bhit.normal
                hit_slope = float(bhit.slope_degrees)
                hit_dist = float(bhit.distance_hu)
                hit_kind = str(bhit.surface_kind)
                hit_brush_id, hit_mat = _match_convex_brush_face(proc_brushes, hit_xyz, hit_normal)

    out: dict[str, Any] = {"origin_hu": _r3(origin)}
    if target_xyz is not None:
        out["target_hu"] = _r3(target_xyz)
        out["target_distance_hu"] = _r2(target_dist or 0.0)
    else:
        out["direction"] = _r4(direction)
        out["max_dist_hu"] = _r2(max_dist)

    if hit_xyz is None:
        out.update(
            {
                "has_line_of_sight": True,
                "hit": False,
                "hit_hu": None,
                "normal": None,
                "slope_deg": None,
                "distance_hu": None,
                "material": None,
                "surface_kind": None,
                "sector": None,
                "base_solid_id": None,
            }
        )
        return out

    out.update(
        {
            "has_line_of_sight": False,
            "hit": True,
            "hit_hu": _r3(hit_xyz),
            "normal": _r4(hit_normal or (0.0, 0.0, 1.0)),
            "slope_deg": _r2(hit_slope or 0.0),
            "distance_hu": _r2(hit_dist or 0.0),
            "material": hit_mat,
            "surface_kind": hit_kind,
            "sector": world_xy_to_minimap_sector(hit_xyz[0], hit_xyz[1], bounds_xy),
            "base_solid_id": hit_base_solid_id,
        }
    )
    if hit_source_id is not None:
        out["source_id"] = hit_source_id
    if hit_brush_id is not None:
        out["brush_id"] = hit_brush_id
    return out


def sample_scene_surface(
    *,
    points_xy: Sequence[Any] = (),
    rays: Sequence[Any] = (),
    vmf_backend: Any | None = None,
    project_state: ProjectState | None = None,
    heightfield: HeightField | None = None,
    bounds_xy: tuple[float, float, float, float] | None = None,
    ref_z: float | None = None,
    include_layers: bool = False,
    include_water: bool = False,
    respect_visibility_filters: bool = True,
) -> dict[str, Any]:
    """Evaluate exact 2D ground samples and 3D raycasts against VMF ``CompositeBVH`` or procedural ``HeightField``."""
    raw_points = list(points_xy or ())
    raw_rays = list(rays or ())
    if not raw_points and not raw_rays:
        raise ValueError("Provide at least one entry in 'points_xy' or 'rays'.")
    if len(raw_points) > MAX_SURFACE_POINTS:
        raise ValueError(f"points_xy accepts at most {MAX_SURFACE_POINTS} points per call (got {len(raw_points)}).")
    if len(raw_rays) > MAX_SURFACE_RAYS:
        raise ValueError(f"rays accepts at most {MAX_SURFACE_RAYS} rays per call (got {len(raw_rays)}).")

    eff_bounds = _resolve_bounds_xy(vmf_backend, project_state, heightfield, bounds_xy)
    workflow = "vmf_overlay" if vmf_backend is not None else "procedural"

    vmf_resolver: _VmfMaterialResolver | None = None
    skip_sides: frozenset[int] | None = None
    allow_sides: frozenset[int] | None = None
    proc_brushes: tuple[ConvexBrush, ...] = ()
    proc_brush_bvh: TriangleBVH | None = None

    if vmf_backend is not None:
        vmf_resolver = _VmfMaterialResolver(vmf_backend)
        if respect_visibility_filters:
            hidden = vmf_backend.effective_hidden_side_ids() if hasattr(vmf_backend, "effective_hidden_side_ids") else frozenset()
            skip_sides = hidden or None
            allow_sides = vmf_backend.effective_isolated_side_ids() if hasattr(vmf_backend, "effective_isolated_side_ids") else None
        else:
            replaced = vmf_backend.replaced_side_ids() if hasattr(vmf_backend, "replaced_side_ids") else frozenset()
            skip_sides = replaced or None
    elif project_state is not None and project_state.convex_brushes:
        proc_brushes = tuple(project_state.convex_brushes)
        bmesh = build_convex_brushes_collision_mesh(proc_brushes)
        if bmesh.triangle_count > 0:
            proc_brush_bvh = TriangleBVH(bmesh)

    point_results: list[dict[str, Any]] = []
    for idx, raw_pt in enumerate(raw_points):
        px, py, pt_ref_z = _parse_point_spec(raw_pt, idx, default_ref_z=ref_z)
        if vmf_backend is not None and vmf_resolver is not None:
            raw_layers = vmf_backend.surface.bvh.sample_layers_at(px, py, include_water=include_water)
            if skip_sides or allow_sides is not None:
                filtered_layers: list[SurfaceHit] = []
                for lyr in raw_layers:
                    sid = SurfaceHit.resolve_valid_side_id(lyr)
                    if sid is not None:
                        if skip_sides and sid in skip_sides:
                            continue
                        if allow_sides is not None and sid not in allow_sides:
                            continue
                    filtered_layers.append(lyr)
                layers: Sequence[SurfaceHit] = filtered_layers
            else:
                layers = raw_layers
            chosen = _select_layer(layers, pt_ref_z)
            if chosen is None:
                point_results.append(
                    {
                        "x": _r2(px),
                        "y": _r2(py),
                        "z": None,
                        "normal": None,
                        "slope_deg": None,
                        "material": None,
                        "surface_kind": None,
                        "sector": world_xy_to_minimap_sector(px, py, eff_bounds),
                        "hit": False,
                    }
                )
            else:
                point_results.append(
                    _format_vmf_point_hit(
                        px,
                        py,
                        chosen,
                        vmf_resolver,
                        eff_bounds,
                        extra_layers=layers if include_layers else (),
                    )
                )
        else:
            point_results.append(
                _sample_procedural_point(
                    px,
                    py,
                    pt_ref_z,
                    heightfield=heightfield,
                    project_state=project_state,
                    proc_brush_bvh=proc_brush_bvh,
                    proc_brushes=proc_brushes,
                    bounds_xy=eff_bounds,
                    include_water=include_water,
                    include_layers=include_layers,
                )
            )

    ray_results: list[dict[str, Any]] = [
        _cast_single_ray(
            raw_ray,
            idx,
            vmf_backend=vmf_backend,
            vmf_resolver=vmf_resolver,
            skip_sides=skip_sides,
            allow_sides=allow_sides,
            heightfield=heightfield,
            project_state=project_state,
            proc_brush_bvh=proc_brush_bvh,
            proc_brushes=proc_brushes,
            bounds_xy=eff_bounds,
        )
        for idx, raw_ray in enumerate(raw_rays)
    ]

    return {
        "ok": True,
        "workflow": workflow,
        "point_count": len(point_results),
        "points": point_results,
        "ray_count": len(ray_results),
        "rays": ray_results,
    }


__all__ = [
    "DEFAULT_LOS_ENDPOINT_MARGIN_HU",
    "DEFAULT_RAY_MAX_DIST_HU",
    "MAX_RAY_DIST_HU",
    "MAX_SURFACE_POINTS",
    "MAX_SURFACE_RAYS",
    "sample_scene_surface",
]
