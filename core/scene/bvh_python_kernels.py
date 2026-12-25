"""Pure-Python/NumPy TriangleBVH construction and spatial query kernels.

Behavior-neutral structural extraction from ``core/scene/bvh.py`` keeping both
modules comfortably below their line-count ratchets. Pure Python + NumPy only.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .bvh_native import build_python_xy_grid
from .interfaces import SceneBounds, SurfaceHit, TriangleMeshData

_EPS = 1e-7


@dataclass(frozen=True)
class _BVHNode:
    bmin_x: float
    bmin_y: float
    bmin_z: float
    bmax_x: float
    bmax_y: float
    bmax_z: float
    left: int  # child node index, or -1 for leaf
    right: int  # child node index, or -1 for leaf
    start: int  # slice start in ordered triangle arrays (leaf only)
    count: int  # triangle count in leaf (0 for internal)


def build_python_bvh_state(
    mesh: TriangleMeshData,
    leaf_size: int,
) -> dict[str, Any] | None:
    """Build ordered pure-Python BVH arrays, tree nodes, bounds, and 2D XY grid."""
    verts = mesh.vertices
    idx = mesh.indices
    v0 = verts[idx[:, 0]]
    v1 = verts[idx[:, 1]]
    v2 = verts[idx[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    cross = np.cross(e1, e2)
    lens = np.linalg.norm(cross, axis=1)
    valid = np.isfinite(lens) & (lens > 1e-4)
    if not np.all(valid):
        v0 = v0[valid]
        v1 = v1[valid]
        v2 = v2[valid]
        e1 = e1[valid]
        e2 = e2[valid]
        cross = cross[valid]
        lens = lens[valid]
        kinds = mesh.surface_kinds[valid]
        sids = mesh.source_ids[valid]
        valid_idx = idx[valid]
    else:
        kinds = mesh.surface_kinds
        sids = mesh.source_ids
        valid_idx = idx

    n_valid = int(v0.shape[0])
    if n_valid == 0:
        return None

    normals = (cross / lens[:, None]).astype(np.float32)
    # Slope relative to horizontal plane (0 deg = flat, 90 deg = vertical wall).
    slopes_deg = np.degrees(np.arccos(np.clip(np.abs(normals[:, 2]), 0.0, 1.0))).astype(np.float32)

    tri_min = np.minimum(np.minimum(v0, v1), v2)
    tri_max = np.maximum(np.maximum(v0, v1), v2)
    centroids = (v0 + v1 + v2) * (1.0 / 3.0)

    gmin = tri_min.min(axis=0)
    gmax = tri_max.max(axis=0)
    bounds = SceneBounds(
        float(gmin[0]),
        float(gmax[0]),
        float(gmin[1]),
        float(gmax[1]),
        float(gmin[2]),
        float(gmax[2]),
    )

    # Build BVH ordering with iterative top-down median partition along longest centroid axis.
    order = np.arange(n_valid, dtype=np.int32)
    nodes: list[_BVHNode] = []

    def build(start: int, end: int) -> int:
        sub = order[start:end]
        bmin = tri_min[sub].min(axis=0)
        bmax = tri_max[sub].max(axis=0)
        count = end - start
        node_idx = len(nodes)
        if count <= leaf_size:
            nodes.append(
                _BVHNode(
                    float(bmin[0]), float(bmin[1]), float(bmin[2]),
                    float(bmax[0]), float(bmax[1]), float(bmax[2]),
                    -1, -1, start, count,
                )
            )
            return node_idx

        csub = centroids[sub]
        cmin = csub.min(axis=0)
        cmax = csub.max(axis=0)
        extent = cmax - cmin
        axis = int(np.argmax(extent))
        if float(extent[axis]) <= 1e-4:
            nodes.append(
                _BVHNode(
                    float(bmin[0]), float(bmin[1]), float(bmin[2]),
                    float(bmax[0]), float(bmax[1]), float(bmax[2]),
                    -1, -1, start, count,
                )
            )
            return node_idx

        mid_local = count // 2
        part = np.argpartition(csub[:, axis], mid_local)
        order[start:end] = sub[part]
        mid = start + mid_local

        # Reserve slot before recursing.
        nodes.append(
            _BVHNode(
                float(bmin[0]), float(bmin[1]), float(bmin[2]),
                float(bmax[0]), float(bmax[1]), float(bmax[2]),
                -1, -1, 0, 0,
            )
        )
        left_idx = build(start, mid)
        right_idx = build(mid, end)
        nodes[node_idx] = _BVHNode(
            float(bmin[0]), float(bmin[1]), float(bmin[2]),
            float(bmax[0]), float(bmax[1]), float(bmax[2]),
            left_idx, right_idx, 0, 0,
        )
        return node_idx

    build(0, n_valid)

    tri_min_xy = np.ascontiguousarray(tri_min[order, :2], dtype=np.float32)
    tri_max_xy = np.ascontiguousarray(tri_max[order, :2], dtype=np.float32)
    xy_nx, xy_ny, xy_cw, xy_ch, xy_buckets = build_python_xy_grid(tri_min_xy, tri_max_xy, bounds)

    return {
        "bounds": bounds,
        "v0": np.ascontiguousarray(v0[order], dtype=np.float32),
        "e1": np.ascontiguousarray(e1[order], dtype=np.float32),
        "e2": np.ascontiguousarray(e2[order], dtype=np.float32),
        "normals": np.ascontiguousarray(normals[order], dtype=np.float32),
        "slopes_deg": np.ascontiguousarray(slopes_deg[order], dtype=np.float32),
        "kinds": np.ascontiguousarray(kinds[order], dtype=np.uint8),
        "source_ids": np.ascontiguousarray(sids[order], dtype=np.int32),
        "tri_idx_ordered": np.ascontiguousarray(valid_idx[order], dtype=np.int32),
        "nodes": tuple(nodes),
        "tri_min_xy": tri_min_xy,
        "tri_max_xy": tri_max_xy,
        "xy_grid_nx": xy_nx,
        "xy_grid_ny": xy_ny,
        "xy_cell_w": xy_cw,
        "xy_cell_h": xy_ch,
        "xy_buckets": xy_buckets,
    }


def python_bvh_sample_layers_at(
    bvh: Any,
    x: float,
    y: float,
    *,
    include_water: bool = False,
    min_upward_nz: float = 0.05,
) -> tuple[SurfaceHit, ...]:
    """Pure-Python vertical multi-level surface query over ``bvh``."""
    if bvh._v0.shape[0] == 0:
        return ()
    if not bvh._bounds.contains_xy(x, y, eps=1.0):
        return ()
    col = min(bvh._xy_grid_nx - 1, max(0, int(math.floor((x - bvh._bounds.min_x) / bvh._xy_cell_w))))
    row = min(bvh._xy_grid_ny - 1, max(0, int(math.floor((y - bvh._bounds.min_y) / bvh._xy_cell_h))))
    bucket = bvh._xy_buckets.get(row * bvh._xy_grid_nx + col)
    if bucket is None or bucket.size == 0:
        return ()

    bmin = bvh._tri_min_xy[bucket]
    bmax = bvh._tri_max_xy[bucket]
    in_box = (x >= bmin[:, 0] - 1e-4) & (x <= bmax[:, 0] + 1e-4) & (y >= bmin[:, 1] - 1e-4) & (y <= bmax[:, 1] + 1e-4)
    cand = bucket[in_box]
    if cand.size == 0:
        return ()

    if not include_water:
        cand = cand[bvh._kinds[cand] != TriangleMeshData.KIND_WATER]
        if cand.size == 0:
            return ()

    nz = bvh._normals[cand, 2]
    is_disp = bvh._kinds[cand] == TriangleMeshData.KIND_DISPLACEMENT
    up_ok = (nz >= min_upward_nz) | (is_disp & (np.abs(nz) >= min_upward_nz))
    cand = cand[up_ok]
    if cand.size == 0:
        return ()

    v0 = bvh._v0[cand].astype(np.float64)
    e1 = bvh._e1[cand].astype(np.float64)
    e2 = bvh._e2[cand].astype(np.float64)
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    valid_det = np.abs(det) > 1e-6
    if not np.any(valid_det):
        return ()
    cand = cand[valid_det]
    v0 = v0[valid_det]
    e1 = e1[valid_det]
    e2 = e2[valid_det]
    det = det[valid_det]

    inv_det = 1.0 / det
    dx = x - v0[:, 0]
    dy = y - v0[:, 1]
    u = (dx * e2[:, 1] - dy * e2[:, 0]) * inv_det
    v = (e1[:, 0] * dy - e1[:, 1] * dx) * inv_det
    hit_mask = (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1.0 + 1e-4)
    if not np.any(hit_mask):
        return ()

    hit_ids = cand[hit_mask]
    zs = v0[hit_mask, 2] + u[hit_mask] * e1[hit_mask, 2] + v[hit_mask] * e2[hit_mask, 2]

    order = np.argsort(-zs)
    hits: list[SurfaceHit] = []
    last_z: float | None = None
    for idx_pos in order.tolist():
        z_val = float(zs[idx_pos])
        if last_z is not None and abs(last_z - z_val) < 1.0:
            continue
        tid = int(hit_ids[idx_pos])
        hits.append(bvh._hit_from_triangle(tid, x, y, z_val, 0.0))
        last_z = z_val
    return tuple(hits)


def python_bvh_raycast(
    bvh: Any,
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
    """Pure-Python double-sided 3D raycast against ``bvh``."""
    if not bvh._nodes or max_dist <= min_dist:
        return None
    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
    dx, dy, dz = float(direction[0]), float(direction[1]), float(direction[2])
    cut_z = float(max_z) if max_z is not None else None
    if allow_source_ids is not None and not allow_source_ids:
        return None
    allow_arr = (
        np.fromiter(allow_source_ids, dtype=np.int32, count=len(allow_source_ids))
        if allow_source_ids is not None
        else None
    )
    skip_arr = (
        np.fromiter(skip_source_ids, dtype=np.int32, count=len(skip_source_ids))
        if skip_source_ids
        else None
    )
    dlen = math.sqrt(dx * dx + dy * dy + dz * dz)
    if dlen <= _EPS:
        return None
    dx /= dlen
    dy /= dlen
    dz /= dlen
    inv_x = 1.0 / dx if abs(dx) > 1e-12 else math.copysign(1e12, dx or 1.0)
    inv_y = 1.0 / dy if abs(dy) > 1e-12 else math.copysign(1e12, dy or 1.0)
    inv_z = 1.0 / dz if abs(dz) > 1e-12 else math.copysign(1e12, dz or 1.0)

    best_t = float(max_dist)
    best_tid = -1
    nodes = bvh._nodes
    stack: list[int] = [0]

    while stack:
        node = nodes[stack.pop()]
        if cut_z is not None and node.bmin_z > cut_z + 1e-3:
            continue
        tx1 = (node.bmin_x - ox) * inv_x
        tx2 = (node.bmax_x - ox) * inv_x
        tmin = tx1 if tx1 < tx2 else tx2
        tmax = tx2 if tx1 < tx2 else tx1

        ty1 = (node.bmin_y - oy) * inv_y
        ty2 = (node.bmax_y - oy) * inv_y
        tymin = ty1 if ty1 < ty2 else ty2
        tymax = ty2 if ty1 < ty2 else ty1
        if tymin > tmin:
            tmin = tymin
        if tymax < tmax:
            tmax = tymax
        if tmax < tmin:
            continue

        tz1 = (node.bmin_z - oz) * inv_z
        tz2 = (node.bmax_z - oz) * inv_z
        tzmin = tz1 if tz1 < tz2 else tz2
        tzmax = tz2 if tz1 < tz2 else tz1
        if tzmin > tmin:
            tmin = tzmin
        if tzmax < tmax:
            tmax = tzmax
        if tmax < min_dist or tmin > best_t or tmax < tmin:
            continue

        if node.count > 0:
            s, e = node.start, node.start + node.count
            e1 = bvh._e1[s:e].astype(np.float64)
            e2 = bvh._e2[s:e].astype(np.float64)
            e1x, e1y, e1z = e1[:, 0], e1[:, 1], e1[:, 2]
            e2x, e2y, e2z = e2[:, 0], e2[:, 1], e2[:, 2]
            px, py, pz = dy * e2z - dz * e2y, dz * e2x - dx * e2z, dx * e2y - dy * e2x
            det = e1x * px + e1y * py + e1z * pz
            mask = np.abs(det) > 1e-7
            if ignore_water:
                mask &= bvh._kinds[s:e] != TriangleMeshData.KIND_WATER
            if allow_arr is not None:
                mask &= np.isin(bvh._source_ids[s:e], allow_arr)
            if skip_arr is not None:
                mask &= ~np.isin(bvh._source_ids[s:e], skip_arr)
            if not np.any(mask):
                continue
            local_idx = np.nonzero(mask)[0]
            inv_det = 1.0 / det[local_idx]
            v0_l = bvh._v0[s + local_idx].astype(np.float64)
            tx, ty, tz = ox - v0_l[:, 0], oy - v0_l[:, 1], oz - v0_l[:, 2]
            u = (tx * px[local_idx] + ty * py[local_idx] + tz * pz[local_idx]) * inv_det
            u_ok = (u >= -1e-5) & (u <= 1.0 + 1e-5)
            if not np.any(u_ok):
                continue
            local_idx, inv_det, u = local_idx[u_ok], inv_det[u_ok], u[u_ok]
            tx, ty, tz = tx[u_ok], ty[u_ok], tz[u_ok]
            e1l_x, e1l_y, e1l_z = e1x[local_idx], e1y[local_idx], e1z[local_idx]
            qx, qy, qz = ty * e1l_z - tz * e1l_y, tz * e1l_x - tx * e1l_z, tx * e1l_y - ty * e1l_x
            v = (qx * dx + qy * dy + qz * dz) * inv_det
            v_ok = (v >= -1e-5) & (u + v <= 1.0 + 1e-5)
            if not np.any(v_ok):
                continue
            local_idx, inv_det = local_idx[v_ok], inv_det[v_ok]
            t = (e2x[local_idx] * qx[v_ok] + e2y[local_idx] * qy[v_ok] + e2z[local_idx] * qz[v_ok]) * inv_det
            t_ok = (t >= min_dist) & (t <= best_t)
            if cut_z is not None:
                t_ok &= (oz + dz * t) <= (cut_z + 1e-3)
            if not np.any(t_ok):
                continue
            t_hits, idx_hits = t[t_ok], local_idx[t_ok]
            argmin = int(np.argmin(t_hits))
            t_best_local = float(t_hits[argmin])
            if t_best_local < best_t:
                best_t, best_tid = t_best_local, s + int(idx_hits[argmin])
        else:
            if node.right >= 0:
                stack.append(node.right)
            if node.left >= 0:
                stack.append(node.left)

    if best_tid < 0:
        return None
    hx = ox + dx * best_t
    hy = oy + dy * best_t
    hz = oz + dz * best_t
    return bvh._hit_from_triangle(best_tid, hx, hy, hz, best_t)


def python_bvh_query_aabb_obstructions(
    bvh: Any,
    min_x: float,
    min_y: float,
    min_z: float,
    max_x: float,
    max_y: float,
    max_z: float,
    *,
    ground_z: float = 0.0,
    ground_gx: float = 0.0,
    ground_gy: float = 0.0,
    origin_x: float = 0.0,
    origin_y: float = 0.0,
    ground_lift_hu: float = 10.0,
    min_floor_normal_z: float = 0.70,
    water_z_floor_margin_hu: float = 50.0,
) -> tuple[bool, bool]:
    """Pure-Python 3D BVH AABB obstruction query returning ``(solid_blocked, water_blocked)``."""
    if not bvh._nodes:
        return False, False

    q_min_x, q_max_x = float(min_x), float(max_x)
    q_min_y, q_max_y = float(min_y), float(max_y)
    q_min_z, q_max_z = float(min_z), float(max_z)
    water_min_z = float(ground_z) - float(water_z_floor_margin_hu)
    z_search_min = min(q_min_z, water_min_z)

    solid_blocked = False
    water_blocked = False
    nodes = bvh._nodes
    stack: list[int] = [0]
    eps = 1e-3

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
            v0 = bvh._v0[s:e]
            v1 = v0 + bvh._e1[s:e]
            v2 = v0 + bvh._e2[s:e]
            tmin_x = np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])
            tmax_x = np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])
            tmin_y = np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])
            tmax_y = np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])
            tmin_z = np.minimum(np.minimum(v0[:, 2], v1[:, 2]), v2[:, 2])
            tmax_z = np.maximum(np.maximum(v0[:, 2], v1[:, 2]), v2[:, 2])

            xy_ov = (
                (tmax_x >= q_min_x + eps)
                & (tmin_x <= q_max_x - eps)
                & (tmax_y >= q_min_y + eps)
                & (tmin_y <= q_max_y - eps)
            )
            if not np.any(xy_ov):
                continue

            kinds = bvh._kinds[s:e]
            if not water_blocked:
                w_mask = (
                    xy_ov
                    & (kinds == TriangleMeshData.KIND_WATER)
                    & (tmax_z >= water_min_z)
                    & (tmin_z <= q_max_z)
                )
                if np.any(w_mask):
                    water_blocked = True

            if not solid_blocked:
                s_mask = (
                    xy_ov
                    & (kinds != TriangleMeshData.KIND_WATER)
                    & (tmax_z > q_min_z + eps)
                    & (tmin_z < q_max_z - eps)
                )
                if np.any(s_mask):
                    sub_idx = np.nonzero(s_mask)[0]
                    sv0 = v0[sub_idx]
                    sv1 = v1[sub_idx]
                    sv2 = v2[sub_idx]
                    snz = bvh._normals[s + sub_idx, 2]
                    skinds = kinds[sub_idx]
                    p0 = ground_z + ground_gx * (sv0[:, 0] - origin_x) + ground_gy * (sv0[:, 1] - origin_y)
                    p1 = ground_z + ground_gx * (sv1[:, 0] - origin_x) + ground_gy * (sv1[:, 1] - origin_y)
                    p2 = ground_z + ground_gx * (sv2[:, 0] - origin_x) + ground_gy * (sv2[:, 1] - origin_y)
                    below_plane = (
                        (sv0[:, 2] <= p0 + ground_lift_hu + eps)
                        & (sv1[:, 2] <= p1 + ground_lift_hu + eps)
                        & (sv2[:, 2] <= p2 + ground_lift_hu + eps)
                    )
                    is_disp = skinds == TriangleMeshData.KIND_DISPLACEMENT
                    is_floor = below_plane & (
                        (snz >= min_floor_normal_z) | (is_disp & (np.abs(snz) >= min_floor_normal_z))
                    )
                    if not np.all(is_floor):
                        solid_blocked = True

            if solid_blocked and water_blocked:
                return True, True
        else:
            if node.right >= 0:
                stack.append(node.right)
            if node.left >= 0:
                stack.append(node.left)

    return solid_blocked, water_blocked


__all__ = [
    "_BVHNode",
    "build_python_bvh_state",
    "python_bvh_query_aabb_obstructions",
    "python_bvh_raycast",
    "python_bvh_sample_layers_at",
]
