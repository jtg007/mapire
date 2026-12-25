"""Native Rust `mapire_native.spatial` bridge & batch BVH query facade.

Isolates all `mapire_native.spatial` dispatch behind `core.native_backend` while keeping
`core/scene/bvh.py` and `core/scene/bvh_composite.py` within strict line-count ratchets.
Provides both low-latency single-query adapters and GIL-free batch buffer queries
(with transparent pure-Python fallbacks under ``MAPIRE_BACKEND=python``).

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np

from ..native_backend import get_native_submodule
from .interfaces import SURFACE_KIND_NAMES, SceneBounds, SurfaceHit, SurfaceKind, TriangleMeshData


def build_native_triangle_bvh(
    mesh: TriangleMeshData,
    *,
    leaf_size: int = 16,
) -> tuple[Any, SceneBounds] | None:
    """Build a ``NativeTriangleBVH`` when native ``spatial`` is active, else return ``None``."""
    spatial = get_native_submodule("spatial")
    if spatial is None:
        return None
    verts = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    idx = np.ascontiguousarray(mesh.indices, dtype=np.int32)
    kinds = np.ascontiguousarray(mesh.surface_kinds, dtype=np.uint8)
    sids = np.ascontiguousarray(mesh.source_ids, dtype=np.int32)
    nbvh = spatial.NativeTriangleBVH(verts, idx, kinds, sids, int(leaf_size))
    b = nbvh.bounds_tuple
    bounds = SceneBounds(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5]))
    return nbvh, bounds


def hit_tuple_to_surface_hit(raw: tuple[Any, ...] | None) -> SurfaceHit | None:
    """Convert a native 10-tuple hit into a frozen :class:`SurfaceHit`."""
    if raw is None:
        return None
    x, y, z, nx, ny, nz, slope_deg, kind_code, sid, dist = raw
    kc = int(kind_code)
    kind: SurfaceKind = SURFACE_KIND_NAMES[kc] if 0 <= kc < len(SURFACE_KIND_NAMES) else "world_brush"
    sid_i = int(sid)
    return SurfaceHit(
        x=float(x),
        y=float(y),
        z=float(z),
        normal=(float(nx), float(ny), float(nz)),
        slope_degrees=float(slope_deg),
        surface_kind=kind,
        source_id=SurfaceHit.normalize_side_id(sid_i),
        distance_hu=float(dist),
    )


def _ids_arg(ids: frozenset[int] | Iterable[int] | None) -> list[int] | None:
    if ids is None:
        return None
    if isinstance(ids, list):
        return ids
    return [int(v) for v in ids]


def native_raycast_single(
    nbvh: Any,
    origin: tuple[float, float, float],
    direction: tuple[float, float, float],
    max_dist: float,
    *,
    min_dist: float = 1e-3,
    ignore_water: bool = True,
    max_z: float | None = None,
    skip_source_ids: frozenset[int] | None = None,
    allow_source_ids: frozenset[int] | None = None,
) -> SurfaceHit | None:
    if allow_source_ids is not None and not allow_source_ids:
        return None
    raw = nbvh.raycast_single(
        float(origin[0]),
        float(origin[1]),
        float(origin[2]),
        float(direction[0]),
        float(direction[1]),
        float(direction[2]),
        float(max_dist),
        float(min_dist),
        bool(ignore_water),
        float(max_z) if max_z is not None else None,
        _ids_arg(skip_source_ids) if skip_source_ids else None,
        _ids_arg(allow_source_ids),
    )
    return hit_tuple_to_surface_hit(raw)


def native_any_hit_single(
    nbvh: Any,
    origin: tuple[float, float, float],
    direction: tuple[float, float, float],
    max_dist: float,
    *,
    min_dist: float = 1e-3,
    ignore_water: bool = True,
    max_z: float | None = None,
    skip_source_ids: frozenset[int] | None = None,
    allow_source_ids: frozenset[int] | None = None,
) -> bool:
    if allow_source_ids is not None and not allow_source_ids:
        return False
    return bool(
        nbvh.any_hit_single(
            float(origin[0]),
            float(origin[1]),
            float(origin[2]),
            float(direction[0]),
            float(direction[1]),
            float(direction[2]),
            float(max_dist),
            float(min_dist),
            bool(ignore_water),
            float(max_z) if max_z is not None else None,
            _ids_arg(skip_source_ids) if skip_source_ids else None,
            _ids_arg(allow_source_ids),
        )
    )


def refit_native_triangle_bvh(
    prev_bvh: Any,
    new_mesh: TriangleMeshData,
) -> tuple[Any, tuple[float, float, float, float] | None]:
    """Immutable Z-only refit for a native-backed :class:`TriangleBVH`."""
    from .bvh import TriangleBVH

    nbvh = prev_bvh._native
    n_valid = int(nbvh.triangle_count)
    if (
        n_valid == 0
        or new_mesh.triangle_count != prev_bvh.mesh.triangle_count
        or int(nbvh.raw_triangle_count) != n_valid
        or new_mesh.vertices.shape[0] != prev_bvh.mesh.vertices.shape[0]
    ):
        rebuilt = TriangleBVH(new_mesh, leaf_size=prev_bvh._leaf_size)
        b = rebuilt.bounds
        aabb = (b.min_x, b.min_y, b.max_x, b.max_y) if rebuilt.triangle_count > 0 else None
        return rebuilt, aabb

    new_z = np.ascontiguousarray(new_mesh.vertices[:, 2], dtype=np.float32)
    next_nbvh, changed_aabb, unchanged = nbvh.refit_vertex_z(new_z)
    if unchanged:
        cloned = TriangleBVH.__new__(TriangleBVH)
        cloned.__dict__.update(prev_bvh.__dict__)
        cloned._mesh = new_mesh
        return cloned, None
    if next_nbvh is None:
        return TriangleBVH(new_mesh, leaf_size=prev_bvh._leaf_size), changed_aabb

    b = next_nbvh.bounds_tuple
    out = TriangleBVH.__new__(TriangleBVH)
    out._init_empty()
    out._mesh = new_mesh
    out._leaf_size = prev_bvh._leaf_size
    out._n_raw_tris = prev_bvh._n_raw_tris
    out._native = next_nbvh
    out._bounds = SceneBounds(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5]))
    return out, changed_aabb


def rasterize_triangle_bvh_to_z_grid(
    bvh: Any,
    bounds: SceneBounds,
    *,
    grid_width: int,
    grid_height: int,
    z_grid: np.ndarray | None = None,
    allow_vertical_fallback: bool = True,
    cell_clip: tuple[int, int, int, int] | None = None,
    xy_filter: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Rasterize upward-facing triangles of *bvh* into a max-Z ``float64`` grid (native or Python)."""
    gw = max(2, int(grid_width))
    gh = max(2, int(grid_height))
    out = np.full((gh, gw), -np.inf, dtype=np.float64) if z_grid is None else z_grid
    if bvh.triangle_count == 0:
        return out

    nbvh = getattr(bvh, "_native", None)
    if nbvh is not None:
        nbvh.rasterize_heightfield_into(
            out,
            float(bounds.min_x),
            float(bounds.max_x),
            float(bounds.min_y),
            float(bounds.max_y),
            bool(allow_vertical_fallback),
            cell_clip,
            xy_filter,
        )
        return out

    from .bvh_composite import rasterize_bvh_triangles_to_z_grid

    tri_mask: np.ndarray | None = None
    if xy_filter is not None:
        fx0, fy0, fx1, fy1 = xy_filter
        tmin = bvh._tri_min_xy
        tmax = bvh._tri_max_xy
        tri_mask = (
            (tmax[:, 0] >= fx0 - 1e-3)
            & (tmin[:, 0] <= fx1 + 1e-3)
            & (tmax[:, 1] >= fy0 - 1e-3)
            & (tmin[:, 1] <= fy1 + 1e-3)
        )
        if not np.any(tri_mask):
            return out

    return rasterize_bvh_triangles_to_z_grid(
        bvh._v0,
        bvh._e1,
        bvh._e2,
        bvh._normals,
        bvh._kinds,
        bvh._tri_min_xy,
        bvh._tri_max_xy,
        bounds,
        grid_width=gw,
        grid_height=gh,
        z_grid=out,
        allow_vertical_fallback=allow_vertical_fallback,
        tri_mask=tri_mask,
        cell_clip=cell_clip,
    )


def raycast_bvh_batch(
    bvh: Any,
    origins: np.ndarray,
    directions: np.ndarray,
    max_dist: float,
    *,
    min_dist: float = 1e-3,
    ignore_water: bool = True,
    max_z: float | None = None,
    skip_source_ids: frozenset[int] | None = None,
    allow_source_ids: frozenset[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batch 3D raycast across a ``TriangleBVH`` or ``CompositeBVH``.

    Returns ``(hit_t[N], hit_pos[N,3], hit_normals[N,3], hit_slopes[N], hit_kinds[N], hit_source_ids[N])``.
    Misses carry ``hit_t[i] == inf`` and ``hit_source_ids[i] == -1``.
    """
    ro = np.ascontiguousarray(origins, dtype=np.float32)
    rd = np.ascontiguousarray(directions, dtype=np.float32)
    n = int(ro.shape[0])
    if ro.ndim != 2 or ro.shape[1] != 3 or rd.shape != ro.shape:
        raise ValueError(f"origins {ro.shape} and directions {rd.shape} must both be (N, 3)")

    best_t = np.full((n,), np.inf, dtype=np.float32)
    best_pos = np.zeros((n, 3), dtype=np.float32)
    best_norm = np.zeros((n, 3), dtype=np.float32)
    best_slope = np.zeros((n,), dtype=np.float32)
    best_kind = np.zeros((n,), dtype=np.uint8)
    best_sid = np.full((n,), -1, dtype=np.int32)
    if n == 0 or max_dist <= min_dist or (allow_source_ids is not None and not allow_source_ids):
        return best_t, best_pos, best_norm, best_slope, best_kind, best_sid

    sub_bvhs = bvh.iter_triangle_bvhs() if hasattr(bvh, "iter_triangle_bvhs") else (bvh,)
    if not sub_bvhs:
        return best_t, best_pos, best_norm, best_slope, best_kind, best_sid

    if all(getattr(sb, "_native", None) is not None for sb in sub_bvhs):
        skip_list = _ids_arg(skip_source_ids) if skip_source_ids else None
        allow_list = _ids_arg(allow_source_ids)
        cut_z = float(max_z) if max_z is not None else None
        for sb in sub_bvhs:
            t_arr, pos_arr, n_arr, sl_arr, k_arr, sid_arr, tri_arr = sb._native.raycast_batch(
                ro, rd, float(max_dist), float(min_dist), bool(ignore_water), cut_z, skip_list, allow_list
            )
            better = (tri_arr >= 0) & (t_arr < best_t)
            if np.any(better):
                best_t[better] = t_arr[better]
                best_pos[better] = pos_arr[better]
                best_norm[better] = n_arr[better]
                best_slope[better] = sl_arr[better]
                best_kind[better] = k_arr[better]
                best_sid[better] = sid_arr[better]
        return best_t, best_pos, best_norm, best_slope, best_kind, best_sid

    kind_to_code = {name: i for i, name in enumerate(SURFACE_KIND_NAMES)}
    for i in range(n):
        hit = bvh.raycast(
            (float(ro[i, 0]), float(ro[i, 1]), float(ro[i, 2])),
            (float(rd[i, 0]), float(rd[i, 1]), float(rd[i, 2])),
            float(max_dist),
            min_dist=float(min_dist),
            ignore_water=bool(ignore_water),
            max_z=max_z,
            skip_source_ids=skip_source_ids,
            allow_source_ids=allow_source_ids,
        )
        if hit is not None:
            best_t[i] = np.float32(hit.distance_hu)
            best_pos[i] = (hit.x, hit.y, hit.z)
            best_norm[i] = hit.normal
            best_slope[i] = np.float32(hit.slope_degrees)
            best_kind[i] = np.uint8(kind_to_code.get(hit.surface_kind, 0))
            sid = SurfaceHit.resolve_valid_side_id(hit)
            best_sid[i] = np.int32(sid if sid is not None else -1)
    return best_t, best_pos, best_norm, best_slope, best_kind, best_sid


def any_hit_bvh_batch(
    bvh: Any,
    origins: np.ndarray,
    directions: np.ndarray,
    max_dists: np.ndarray,
    *,
    min_dist: float = 1e-3,
    ignore_water: bool = True,
    max_z: float | None = None,
    skip_source_ids: frozenset[int] | None = None,
    allow_source_ids: frozenset[int] | None = None,
) -> np.ndarray:
    """Batch early-exit occlusion test returning ``bool[N]``."""
    ro = np.ascontiguousarray(origins, dtype=np.float32)
    rd = np.ascontiguousarray(directions, dtype=np.float32)
    md = np.ascontiguousarray(max_dists, dtype=np.float32)
    n = int(ro.shape[0])
    out = np.zeros((n,), dtype=bool)
    if n == 0 or (allow_source_ids is not None and not allow_source_ids):
        return out

    sub_bvhs = bvh.iter_triangle_bvhs() if hasattr(bvh, "iter_triangle_bvhs") else (bvh,)
    if all(getattr(sb, "_native", None) is not None for sb in sub_bvhs):
        skip_list = _ids_arg(skip_source_ids) if skip_source_ids else None
        allow_list = _ids_arg(allow_source_ids)
        cut_z = float(max_z) if max_z is not None else None
        for sb in sub_bvhs:
            mask_u8 = sb._native.any_hit_batch(
                ro, rd, md, float(min_dist), bool(ignore_water), cut_z, skip_list, allow_list
            )
            out |= mask_u8.astype(bool)
        return out

    for i in range(n):
        hit = bvh.raycast(
            (float(ro[i, 0]), float(ro[i, 1]), float(ro[i, 2])),
            (float(rd[i, 0]), float(rd[i, 1]), float(rd[i, 2])),
            float(md[i]),
            min_dist=float(min_dist),
            ignore_water=bool(ignore_water),
            max_z=max_z,
            skip_source_ids=skip_source_ids,
            allow_source_ids=allow_source_ids,
        )
        out[i] = hit is not None
    return out


def query_aabb_obstructions_batch(
    bvh: Any,
    boxes: np.ndarray,
    ground_planes: np.ndarray,
    *,
    ground_lift_hu: float = 10.0,
    min_floor_normal_z: float = 0.70,
    water_z_floor_margin_hu: float = 50.0,
) -> np.ndarray:
    """Batch AABB obstruction query returning ``uint8[N]`` (bit 0 = solid, bit 1 = water)."""
    b_arr = np.ascontiguousarray(boxes, dtype=np.float32)
    g_arr = np.ascontiguousarray(ground_planes, dtype=np.float32)
    n = int(b_arr.shape[0])
    out = np.zeros((n,), dtype=np.uint8)
    if n == 0:
        return out

    sub_bvhs = bvh.iter_triangle_bvhs() if hasattr(bvh, "iter_triangle_bvhs") else (bvh,)
    if all(getattr(sb, "_native", None) is not None for sb in sub_bvhs):
        for sb in sub_bvhs:
            out |= sb._native.query_aabb_obstructions_batch(
                b_arr, g_arr, float(ground_lift_hu), float(min_floor_normal_z), float(water_z_floor_margin_hu)
            )
        return out

    for i in range(n):
        s_hit, w_hit = bvh.query_aabb_obstructions(
            float(b_arr[i, 0]), float(b_arr[i, 1]), float(b_arr[i, 2]),
            float(b_arr[i, 3]), float(b_arr[i, 4]), float(b_arr[i, 5]),
            ground_z=float(g_arr[i, 0]),
            ground_gx=float(g_arr[i, 1]),
            ground_gy=float(g_arr[i, 2]),
            origin_x=float(g_arr[i, 3]),
            origin_y=float(g_arr[i, 4]),
            ground_lift_hu=float(ground_lift_hu),
            min_floor_normal_z=float(min_floor_normal_z),
            water_z_floor_margin_hu=float(water_z_floor_margin_hu),
        )
        out[i] = (1 if s_hit else 0) | (2 if w_hit else 0)
    return out


def query_slanted_obb_obstructions_batch(
    bvh: Any,
    obbs: np.ndarray,
    *,
    ground_epsilon_hu: float = 2.0,
    ground_lift_hu: float = 10.0,
    min_floor_normal_z: float = 0.70,
    water_max_ford_depth_hu: float | None = None,
) -> np.ndarray:
    """Batch slanted OBB obstruction query over ``obbs: f32[N, 10]`` returning ``uint8[N]``."""
    o_arr = np.ascontiguousarray(obbs, dtype=np.float32)
    n = int(o_arr.shape[0])
    out = np.zeros((n,), dtype=np.uint8)
    if n == 0:
        return out

    sub_bvhs = bvh.iter_triangle_bvhs() if hasattr(bvh, "iter_triangle_bvhs") else (bvh,)
    if all(getattr(sb, "_native", None) is not None for sb in sub_bvhs):
        wf = float(water_max_ford_depth_hu) if water_max_ford_depth_hu is not None else None
        for sb in sub_bvhs:
            out |= sb._native.query_slanted_obb_obstructions_batch(
                o_arr, float(ground_epsilon_hu), float(ground_lift_hu), float(min_floor_normal_z), wf
            )
        return out

    from .vmf_collision_ghost import _query_slanted_obb_solid_and_water

    for i in range(n):
        s_hit, w_hit = _query_slanted_obb_solid_and_water(
            bvh,
            ox=float(o_arr[i, 0]), oy=float(o_arr[i, 1]), oz=float(o_arr[i, 2]),
            hx=float(o_arr[i, 3]), hy=float(o_arr[i, 4]), height_hu=float(o_arr[i, 5]),
            yaw_degrees=float(o_arr[i, 6]),
            ground_z=float(o_arr[i, 7]), ground_gx=float(o_arr[i, 8]), ground_gy=float(o_arr[i, 9]),
            ground_epsilon_hu=float(ground_epsilon_hu),
            ground_lift_hu=float(ground_lift_hu),
            min_floor_normal_z=float(min_floor_normal_z),
            water_max_ford_depth_hu=water_max_ford_depth_hu,
        )
        out[i] = (1 if s_hit else 0) | (2 if w_hit else 0)
    return out


def sample_ground_batch(
    bvh: Any,
    xy: np.ndarray,
    *,
    ref_z: np.ndarray | None = None,
    include_water: bool = False,
    min_upward_nz: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batch multi-level ground / Z-drop sampling across a ``TriangleBVH`` or ``CompositeBVH``.

    Returns ``(hit_mask[N], hit_z[N], hit_normals[N,3], hit_slopes[N], hit_kinds[N], hit_source_ids[N])``.
    """
    xy_arr = np.ascontiguousarray(xy, dtype=np.float32)
    n = int(xy_arr.shape[0])
    rz_arr = np.ascontiguousarray(ref_z, dtype=np.float32) if ref_z is not None else None

    sub_bvhs = bvh.iter_triangle_bvhs() if hasattr(bvh, "iter_triangle_bvhs") else (bvh,)
    if len(sub_bvhs) == 1 and getattr(sub_bvhs[0], "_native", None) is not None:
        m, z, nrm, sl, k, sid = sub_bvhs[0]._native.sample_ground_batch(
            xy_arr, rz_arr, bool(include_water), float(min_upward_nz)
        )
        return m.astype(bool), z, nrm, sl, k, sid

    if len(sub_bvhs) > 1 and all(getattr(sb, "_native", None) is not None for sb in sub_bvhs) and rz_arr is None:
        # Without ref_z, CompositeBVH.sample_ground returns the highest-Z hit across sub-BVHs.
        best_m = np.zeros((n,), dtype=bool)
        best_z = np.full((n,), np.nan, dtype=np.float32)
        best_n = np.zeros((n, 3), dtype=np.float32)
        best_sl = np.zeros((n,), dtype=np.float32)
        best_k = np.zeros((n,), dtype=np.uint8)
        best_sid = np.full((n,), -1, dtype=np.int32)
        for sb in sub_bvhs:
            m_u8, z, nrm, sl, k, sid = sb._native.sample_ground_batch(
                xy_arr, None, bool(include_water), float(min_upward_nz)
            )
            m = m_u8.astype(bool)
            take = m & (~best_m | (z > best_z))
            if np.any(take):
                best_m[take] = True
                best_z[take] = z[take]
                best_n[take] = nrm[take]
                best_sl[take] = sl[take]
                best_k[take] = k[take]
                best_sid[take] = sid[take]
        return best_m, best_z, best_n, best_sl, best_k, best_sid

    mask = np.zeros((n,), dtype=bool)
    hz = np.full((n,), np.nan, dtype=np.float32)
    norms = np.zeros((n, 3), dtype=np.float32)
    slopes = np.zeros((n,), dtype=np.float32)
    kinds = np.zeros((n,), dtype=np.uint8)
    sids = np.full((n,), -1, dtype=np.int32)
    kind_to_code = {name: i for i, name in enumerate(SURFACE_KIND_NAMES)}
    for i in range(n):
        rz_val: float | None = None
        if rz_arr is not None:
            v = float(rz_arr[i])
            if np.isfinite(v):
                rz_val = v
        hit = (
            bvh.sample_ground(float(xy_arr[i, 0]), float(xy_arr[i, 1]), ref_z=rz_val)
            if not include_water and min_upward_nz == 0.05
            else _sample_ground_filtered(bvh, float(xy_arr[i, 0]), float(xy_arr[i, 1]), rz_val, include_water, min_upward_nz)
        )
        if hit is not None:
            mask[i] = True
            hz[i] = np.float32(hit.z)
            norms[i] = hit.normal
            slopes[i] = np.float32(hit.slope_degrees)
            kinds[i] = np.uint8(kind_to_code.get(hit.surface_kind, 0))
            sid = SurfaceHit.resolve_valid_side_id(hit)
            sids[i] = np.int32(sid if sid is not None else -1)
    return mask, hz, norms, slopes, kinds, sids


def _sample_ground_filtered(
    bvh: Any,
    x: float,
    y: float,
    ref_z: float | None,
    include_water: bool,
    min_upward_nz: float,
) -> SurfaceHit | None:
    layers = bvh.sample_layers_at(x, y, include_water=include_water, min_upward_nz=min_upward_nz)
    if not layers:
        return None
    if ref_z is None or len(layers) == 1:
        return layers[0]
    below = [hit for hit in layers if hit.z <= ref_z + 64.0]
    if below:
        return below[0]
    return min(layers, key=lambda hit: abs(hit.z - ref_z))


def build_python_xy_grid(
    tri_min_xy: np.ndarray,
    tri_max_xy: np.ndarray,
    bounds: SceneBounds,
) -> tuple[int, int, float, float, dict[int, np.ndarray]]:
    """Build lightweight 2D XY uniform grid buckets for the pure-Python BVH fallback."""
    w = max(1.0, bounds.width_hu)
    h = max(1.0, bounds.height_hu)
    longest = max(w, h)
    cell = max(128.0, longest / 64.0)
    nx = max(1, min(96, int(math.ceil(w / cell))))
    ny = max(1, min(96, int(math.ceil(h / cell))))
    cell_w = w / nx
    cell_h = h / ny

    c0 = np.clip(np.floor((tri_min_xy[:, 0] - bounds.min_x) / cell_w).astype(np.int32), 0, nx - 1)
    c1 = np.clip(np.floor((tri_max_xy[:, 0] - bounds.min_x) / cell_w).astype(np.int32), 0, nx - 1)
    r0 = np.clip(np.floor((tri_min_xy[:, 1] - bounds.min_y) / cell_h).astype(np.int32), 0, ny - 1)
    r1 = np.clip(np.floor((tri_max_xy[:, 1] - bounds.min_y) / cell_h).astype(np.int32), 0, ny - 1)

    counts_x = (c1 - c0 + 1).astype(np.int64)
    counts_y = (r1 - r0 + 1).astype(np.int64)
    areas = counts_x * counts_y

    buckets: dict[int, list[np.ndarray]] = {}
    small_mask = areas <= 32
    if np.any(small_mask):
        s_idx = np.nonzero(small_mask)[0].astype(np.int32)
        s_c0, s_r0 = c0[small_mask], r0[small_mask]
        s_cx = counts_x[small_mask]
        s_areas = areas[small_mask]
        total = int(s_areas.sum())
        if total > 0:
            tri_rep = np.repeat(s_idx, s_areas)
            starts = np.cumsum(s_areas) - s_areas
            local = np.arange(total, dtype=np.int64) - np.repeat(starts, s_areas)
            cx_rep = np.repeat(s_cx, s_areas)
            dr = local // cx_rep
            dc = local - dr * cx_rep
            cell_r = np.repeat(s_r0, s_areas) + dr
            cell_c = np.repeat(s_c0, s_areas) + dc
            cell_key = (cell_r * nx + cell_c).astype(np.int32)
            sort_ord = np.argsort(cell_key, kind="mergesort")
            sorted_keys = cell_key[sort_ord]
            sorted_tris = tri_rep[sort_ord]
            uniq_keys, split_idx = np.unique(sorted_keys, return_index=True)
            chunks = np.split(sorted_tris, split_idx[1:])
            for k, chunk in zip(uniq_keys.tolist(), chunks):
                buckets[k] = [chunk]

    for tid in np.nonzero(~small_mask)[0].tolist():
        tid_arr = np.array([tid], dtype=np.int32)
        for rr in range(int(r0[tid]), int(r1[tid]) + 1):
            base = rr * nx
            for cc in range(int(c0[tid]), int(c1[tid]) + 1):
                buckets.setdefault(base + cc, []).append(tid_arr)

    xy_buckets = {
        k: (parts[0] if len(parts) == 1 else np.concatenate(parts))
        for k, parts in buckets.items()
    }
    return nx, ny, cell_w, cell_h, xy_buckets


__all__ = [
    "any_hit_bvh_batch",
    "build_native_triangle_bvh",
    "build_python_xy_grid",
    "hit_tuple_to_surface_hit",
    "native_any_hit_single",
    "native_raycast_single",
    "query_aabb_obstructions_batch",
    "query_slanted_obb_obstructions_batch",
    "rasterize_triangle_bvh_to_z_grid",
    "raycast_bvh_batch",
    "refit_native_triangle_bvh",
    "sample_ground_batch",
]
