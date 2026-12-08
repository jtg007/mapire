"""Vectorized NumPy 3D triangle BVH, multi-level ground queries, and 2D heightfield projection (D-160).

Pure Python + NumPy only (no Qt, no ``srctools``, no Source paths).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np

from ..terrain.heightfield import HeightField
from .interfaces import SURFACE_KIND_NAMES, SceneBounds, SurfaceHit, SurfaceKind, TriangleMeshData

_EPS = 1e-7
_LEAF_SIZE = 64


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


class TriangleBVH:
    """Flat-array BVH + 2D vertical-query grid over a ``TriangleMeshData``."""

    def __init__(self, mesh: TriangleMeshData, *, leaf_size: int = _LEAF_SIZE) -> None:
        self._mesh = mesh
        self._leaf_size = max(8, int(leaf_size))
        n_tri = mesh.triangle_count

        if n_tri == 0:
            self._v0 = np.zeros((0, 3), dtype=np.float32)
            self._e1 = np.zeros((0, 3), dtype=np.float32)
            self._e2 = np.zeros((0, 3), dtype=np.float32)
            self._normals = np.zeros((0, 3), dtype=np.float32)
            self._slopes_deg = np.zeros((0,), dtype=np.float32)
            self._kinds = np.zeros((0,), dtype=np.uint8)
            self._source_ids = np.zeros((0,), dtype=np.int32)
            self._nodes: tuple[_BVHNode, ...] = ()
            self._bounds = SceneBounds(-512.0, 512.0, -512.0, 512.0, 0.0, 0.0)
            self._xy_grid_nx = 1
            self._xy_grid_ny = 1
            self._xy_cell_w = 1024.0
            self._xy_cell_h = 1024.0
            self._xy_buckets: dict[int, np.ndarray] = {}
            return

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
        else:
            kinds = mesh.surface_kinds
            sids = mesh.source_ids

        n_valid = int(v0.shape[0])
        if n_valid == 0:
            self._v0 = np.zeros((0, 3), dtype=np.float32)
            self._e1 = np.zeros((0, 3), dtype=np.float32)
            self._e2 = np.zeros((0, 3), dtype=np.float32)
            self._normals = np.zeros((0, 3), dtype=np.float32)
            self._slopes_deg = np.zeros((0,), dtype=np.float32)
            self._kinds = np.zeros((0,), dtype=np.uint8)
            self._source_ids = np.zeros((0,), dtype=np.int32)
            self._nodes = ()
            self._bounds = SceneBounds(-512.0, 512.0, -512.0, 512.0, 0.0, 0.0)
            self._xy_grid_nx = 1
            self._xy_grid_ny = 1
            self._xy_cell_w = 1024.0
            self._xy_cell_h = 1024.0
            self._xy_buckets = {}
            return

        normals = (cross / lens[:, None]).astype(np.float32)
        # Slope relative to horizontal plane (0 deg = flat, 90 deg = vertical wall).
        slopes_deg = np.degrees(np.arccos(np.clip(np.abs(normals[:, 2]), 0.0, 1.0))).astype(np.float32)

        tri_min = np.minimum(np.minimum(v0, v1), v2)
        tri_max = np.maximum(np.maximum(v0, v1), v2)
        centroids = (v0 + v1 + v2) * (1.0 / 3.0)

        gmin = tri_min.min(axis=0)
        gmax = tri_max.max(axis=0)
        self._bounds = SceneBounds(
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
            if count <= self._leaf_size:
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

        # Permute triangle arrays into BVH leaf order for cache-friendly contiguous slicing.
        self._v0 = np.ascontiguousarray(v0[order], dtype=np.float32)
        self._e1 = np.ascontiguousarray(e1[order], dtype=np.float32)
        self._e2 = np.ascontiguousarray(e2[order], dtype=np.float32)
        self._normals = np.ascontiguousarray(normals[order], dtype=np.float32)
        self._slopes_deg = np.ascontiguousarray(slopes_deg[order], dtype=np.float32)
        self._kinds = np.ascontiguousarray(kinds[order], dtype=np.uint8)
        self._source_ids = np.ascontiguousarray(sids[order], dtype=np.int32)
        self._nodes = tuple(nodes)

        # Build lightweight 2D XY uniform grid for O(1) vertical multi-level queries.
        self._tri_min_xy = np.ascontiguousarray(tri_min[order, :2], dtype=np.float32)
        self._tri_max_xy = np.ascontiguousarray(tri_max[order, :2], dtype=np.float32)
        self._build_xy_grid()

    def _build_xy_grid(self) -> None:
        w = max(1.0, self._bounds.width_hu)
        h = max(1.0, self._bounds.height_hu)
        # Target ~64 cells on the longest axis (fast build, small buckets).
        longest = max(w, h)
        cell = max(128.0, longest / 64.0)
        nx = max(1, min(96, int(math.ceil(w / cell))))
        ny = max(1, min(96, int(math.ceil(h / cell))))
        self._xy_grid_nx = nx
        self._xy_grid_ny = ny
        self._xy_cell_w = w / nx
        self._xy_cell_h = h / ny

        c0 = np.clip(np.floor((self._tri_min_xy[:, 0] - self._bounds.min_x) / self._xy_cell_w).astype(np.int32), 0, nx - 1)
        c1 = np.clip(np.floor((self._tri_max_xy[:, 0] - self._bounds.min_x) / self._xy_cell_w).astype(np.int32), 0, nx - 1)
        r0 = np.clip(np.floor((self._tri_min_xy[:, 1] - self._bounds.min_y) / self._xy_cell_h).astype(np.int32), 0, ny - 1)
        r1 = np.clip(np.floor((self._tri_max_xy[:, 1] - self._bounds.min_y) / self._xy_cell_h).astype(np.int32), 0, ny - 1)

        counts_x = (c1 - c0 + 1).astype(np.int64)
        counts_y = (r1 - r0 + 1).astype(np.int64)
        areas = counts_x * counts_y

        # Vectorized expansion for normal triangles; giant triangles handled safely.
        buckets: dict[int, list[np.ndarray]] = {}
        small_mask = areas <= 32
        if np.any(small_mask):
            s_idx = np.nonzero(small_mask)[0].astype(np.int32)
            s_c0, s_c1 = c0[small_mask], c1[small_mask]
            s_r0, s_r1 = r0[small_mask], r1[small_mask]
            s_cx = counts_x[small_mask]
            s_cy = counts_y[small_mask]
            s_areas = areas[small_mask]
            total = int(s_areas.sum())
            if total > 0:
                tri_rep = np.repeat(s_idx, s_areas)
                # Compute per-element local index within each triangle's cell rectangle.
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

        large_indices = np.nonzero(~small_mask)[0]
        for tid in large_indices.tolist():
            tid_arr = np.array([tid], dtype=np.int32)
            for rr in range(int(r0[tid]), int(r1[tid]) + 1):
                base = rr * nx
                for cc in range(int(c0[tid]), int(c1[tid]) + 1):
                    buckets.setdefault(base + cc, []).append(tid_arr)

        self._xy_buckets = {
            k: (parts[0] if len(parts) == 1 else np.concatenate(parts))
            for k, parts in buckets.items()
        }

    @property
    def bounds(self) -> SceneBounds:
        return self._bounds

    @property
    def triangle_count(self) -> int:
        return int(self._v0.shape[0])

    @property
    def mesh(self) -> TriangleMeshData:
        return self._mesh

    def _hit_from_triangle(self, tid: int, x: float, y: float, z: float, dist: float) -> SurfaceHit:
        nx, ny, nz = float(self._normals[tid, 0]), float(self._normals[tid, 1]), float(self._normals[tid, 2])
        kind_code = int(self._kinds[tid])
        kind: SurfaceKind = SURFACE_KIND_NAMES[kind_code] if 0 <= kind_code < len(SURFACE_KIND_NAMES) else "world_brush"
        sid = int(self._source_ids[tid])
        return SurfaceHit(
            x=float(x),
            y=float(y),
            z=float(z),
            normal=(nx, ny, nz),
            slope_degrees=float(self._slopes_deg[tid]),
            surface_kind=kind,
            source_id=sid if sid >= 0 else None,
            distance_hu=float(dist),
        )

    def sample_layers_at(
        self,
        x: float,
        y: float,
        *,
        include_water: bool = False,
        min_upward_nz: float = 0.05,
    ) -> tuple[SurfaceHit, ...]:
        """Return all upward-facing surface hits at ``(x, y)`` sorted from highest Z to lowest Z."""
        if self._v0.shape[0] == 0:
            return ()
        if not self._bounds.contains_xy(x, y, eps=1.0):
            return ()
        col = min(self._xy_grid_nx - 1, max(0, int(math.floor((x - self._bounds.min_x) / self._xy_cell_w))))
        row = min(self._xy_grid_ny - 1, max(0, int(math.floor((y - self._bounds.min_y) / self._xy_cell_h))))
        bucket = self._xy_buckets.get(row * self._xy_grid_nx + col)
        if bucket is None or bucket.size == 0:
            return ()

        # Fast 2D AABB reject within bucket
        bmin = self._tri_min_xy[bucket]
        bmax = self._tri_max_xy[bucket]
        in_box = (x >= bmin[:, 0] - 1e-4) & (x <= bmax[:, 0] + 1e-4) & (y >= bmin[:, 1] - 1e-4) & (y <= bmax[:, 1] + 1e-4)
        cand = bucket[in_box]
        if cand.size == 0:
            return ()

        if not include_water:
            cand = cand[self._kinds[cand] != TriangleMeshData.KIND_WATER]
            if cand.size == 0:
                return ()

        # Keep upward-facing surfaces (for displacements accept |nz| >= min_upward_nz in case of flipped winding).
        nz = self._normals[cand, 2]
        is_disp = self._kinds[cand] == TriangleMeshData.KIND_DISPLACEMENT
        up_ok = (nz >= min_upward_nz) | (is_disp & (np.abs(nz) >= min_upward_nz))
        cand = cand[up_ok]
        if cand.size == 0:
            return ()

        # Vectorized 2D barycentric intersection
        v0 = self._v0[cand]
        e1 = self._e1[cand]
        e2 = self._e2[cand]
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

        # Sort highest Z first and deduplicate identical coplanar layers within 1.0 HU.
        order = np.argsort(-zs)
        hits: list[SurfaceHit] = []
        last_z: float | None = None
        for idx_pos in order.tolist():
            z_val = float(zs[idx_pos])
            if last_z is not None and abs(last_z - z_val) < 1.0:
                continue
            tid = int(hit_ids[idx_pos])
            hits.append(self._hit_from_triangle(tid, x, y, z_val, 0.0))
            last_z = z_val
        return tuple(hits)

    def sample_ground(self, x: float, y: float, *, ref_z: float | None = None) -> SurfaceHit | None:
        """Return the active ground hit at ``(x, y)`` (supports multi-level via ``ref_z``)."""
        layers = self.sample_layers_at(x, y)
        if not layers:
            return None
        if ref_z is None or len(layers) == 1:
            return layers[0]
        # Prefer the highest floor at or below ref_z + 64 HU (e.g. under a bridge); otherwise closest layer.
        below = [hit for hit in layers if hit.z <= ref_z + 64.0]
        if below:
            return below[0]
        return min(layers, key=lambda hit: abs(hit.z - ref_z))

    def raycast(
        self,
        origin: tuple[float, float, float],
        direction: tuple[float, float, float],
        max_dist: float,
        *,
        min_dist: float = 1e-3,
        ignore_water: bool = True,
    ) -> SurfaceHit | None:
        """Double-sided 3D raycast against the BVH; returns closest hit in ``[min_dist, max_dist]``."""
        if not self._nodes or max_dist <= min_dist:
            return None
        ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
        dx, dy, dz = float(direction[0]), float(direction[1]), float(direction[2])
        dlen = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dlen <= _EPS:
            return None
        dx /= dlen
        dy /= dlen
        dz /= dlen
        inv_x = 1.0 / dx if abs(dx) > 1e-12 else math.copysign(1e12, dx or 1.0)
        inv_y = 1.0 / dy if abs(dy) > 1e-12 else math.copysign(1e12, dy or 1.0)
        inv_z = 1.0 / dz if abs(dz) > 1e-12 else math.copysign(1e12, dz or 1.0)
        dir_vec = np.array([dx, dy, dz], dtype=np.float32)
        orig_vec = np.array([ox, oy, oz], dtype=np.float32)

        best_t = float(max_dist)
        best_tid = -1
        nodes = self._nodes
        stack: list[int] = [0]

        while stack:
            node = nodes[stack.pop()]
            # Slab AABB test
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
                s = node.start
                e = s + node.count
                e1 = self._e1[s:e]
                e2 = self._e2[s:e]
                pvec = np.cross(dir_vec, e2)
                det = np.einsum("ij,ij->i", e1, pvec)
                mask = np.abs(det) > 1e-7
                if ignore_water:
                    mask &= self._kinds[s:e] != TriangleMeshData.KIND_WATER
                if not np.any(mask):
                    continue
                local_idx = np.nonzero(mask)[0]
                inv_det = 1.0 / det[local_idx]
                tvec = orig_vec - self._v0[s + local_idx]
                u = np.einsum("ij,ij->i", tvec, pvec[local_idx]) * inv_det
                u_ok = (u >= -1e-5) & (u <= 1.0 + 1e-5)
                if not np.any(u_ok):
                    continue
                local_idx = local_idx[u_ok]
                inv_det = inv_det[u_ok]
                tvec = tvec[u_ok]
                u = u[u_ok]
                qvec = np.cross(tvec, e1[local_idx])
                v = (qvec @ dir_vec) * inv_det
                v_ok = (v >= -1e-5) & (u + v <= 1.0 + 1e-5)
                if not np.any(v_ok):
                    continue
                local_idx = local_idx[v_ok]
                inv_det = inv_det[v_ok]
                qvec = qvec[v_ok]
                t = np.einsum("ij,ij->i", e2[local_idx], qvec) * inv_det
                t_ok = (t >= min_dist) & (t <= best_t)
                if not np.any(t_ok):
                    continue
                t_hits = t[t_ok]
                idx_hits = local_idx[t_ok]
                argmin = int(np.argmin(t_hits))
                t_best_local = float(t_hits[argmin])
                if t_best_local < best_t:
                    best_t = t_best_local
                    best_tid = s + int(idx_hits[argmin])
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
        return self._hit_from_triangle(best_tid, hx, hy, hz, best_t)

    def line_of_sight(
        self,
        a: tuple[float, float, float],
        b: tuple[float, float, float],
        *,
        endpoint_margin_hu: float = 2.0,
    ) -> SurfaceHit | None:
        """Return first occluding hit strictly between 3D points ``a`` and ``b``, or ``None`` if clear."""
        dx = float(b[0]) - float(a[0])
        dy = float(b[1]) - float(a[1])
        dz = float(b[2]) - float(a[2])
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist <= 2.0 * endpoint_margin_hu:
            return None
        return self.raycast(
            a,
            (dx, dy, dz),
            dist - endpoint_margin_hu,
            min_dist=endpoint_margin_hu,
            ignore_water=True,
        )

    def query_aabb_obstructions(
        self,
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
        """Fast 3D BVH AABB obstruction query returning ``(solid_blocked, water_blocked)``.

        Traverses BVH nodes overlapping ``[min_x..max_x, min_y..max_y, z_lo..max_z]``.
        Upward-facing floor triangles lying entirely below the local ground tangent plane
        plus ``ground_lift_hu`` are treated as the supporting surface rather than solid
        obstructions; walls, ceilings, roofs, pillars, overhangs, and raised brush steps
        entering ``[min_z, max_z]`` report ``solid_blocked=True``.
        """
        if not self._nodes:
            return False, False

        q_min_x, q_max_x = float(min_x), float(max_x)
        q_min_y, q_max_y = float(min_y), float(max_y)
        q_min_z, q_max_z = float(min_z), float(max_z)
        water_min_z = float(ground_z) - float(water_z_floor_margin_hu)
        z_search_min = min(q_min_z, water_min_z)

        solid_blocked = False
        water_blocked = False
        nodes = self._nodes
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
                v0 = self._v0[s:e]
                v1 = v0 + self._e1[s:e]
                v2 = v0 + self._e2[s:e]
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

                kinds = self._kinds[s:e]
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
                        snz = self._normals[s + sub_idx, 2]
                        skinds = kinds[sub_idx]
                        # Upward-facing supporting floor triangles lying below the local
                        # tangent plane + ground_lift_hu are NOT solid obstructions.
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

    def derive_primary_heightfield(
        self,
        bounds: SceneBounds | None = None,
        *,
        grid_width: int = 257,
        grid_height: int = 257,
    ) -> HeightField:
        """Project upward-facing solid/displacement triangles onto a 2D ``HeightField``.

        Prefer displacements and highest walkable floors; fills any unhit border
        cells smoothly so downstream 2D analyzers always receive finite heights.
        """
        b = self._bounds if bounds is None else bounds
        gw = max(2, int(grid_width))
        gh = max(2, int(grid_height))
        if self._v0.shape[0] == 0:
            return HeightField(
                np.full((gh, gw), b.min_z, dtype=np.float64),
                world_width_hu=b.width_hu,
                world_height_hu=b.height_hu,
                origin_x_hu=b.center_x,
                origin_y_hu=b.center_y,
            )

        # Select upward-facing non-water triangles.
        not_water = self._kinds != TriangleMeshData.KIND_WATER
        is_disp = self._kinds == TriangleMeshData.KIND_DISPLACEMENT
        nz = self._normals[:, 2]
        mask = not_water & ((nz >= 0.1) | (is_disp & (np.abs(nz) >= 0.1)))
        if not np.any(mask):
            mask = not_water
        if not np.any(mask):
            return HeightField(
                np.full((gh, gw), b.min_z, dtype=np.float64),
                world_width_hu=b.width_hu,
                world_height_hu=b.height_hu,
                origin_x_hu=b.center_x,
                origin_y_hu=b.center_y,
            )

        v0 = self._v0[mask]
        e1 = self._e1[mask]
        e2 = self._e2[mask]
        tmin = self._tri_min_xy[mask]
        tmax = self._tri_max_xy[mask]
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        good_det = np.abs(det) > 1e-6
        v0, e1, e2, tmin, tmax, det = v0[good_det], e1[good_det], e2[good_det], tmin[good_det], tmax[good_det], det[good_det]
        inv_det = 1.0 / det

        step_x = b.width_hu / (gw - 1)
        step_y = b.height_hu / (gh - 1)
        inv_sx = 1.0 / step_x
        inv_sy = 1.0 / step_y

        c0 = np.clip(np.ceil((tmin[:, 0] - b.min_x) * inv_sx - 1e-5).astype(np.int32), 0, gw - 1)
        c1 = np.clip(np.floor((tmax[:, 0] - b.min_x) * inv_sx + 1e-5).astype(np.int32), 0, gw - 1)
        r0 = np.clip(np.ceil((tmin[:, 1] - b.min_y) * inv_sy - 1e-5).astype(np.int32), 0, gh - 1)
        r1 = np.clip(np.floor((tmax[:, 1] - b.min_y) * inv_sy + 1e-5).astype(np.int32), 0, gh - 1)

        has_cells = (c1 >= c0) & (r1 >= r0)
        z_grid = np.full((gh, gw), -np.inf, dtype=np.float64)

        if np.any(has_cells):
            v0 = v0[has_cells]
            e1 = e1[has_cells]
            e2 = e2[has_cells]
            inv_det = inv_det[has_cells]
            c0, c1, r0, r1 = c0[has_cells], c1[has_cells], r0[has_cells], r1[has_cells]
            cx = (c1 - c0 + 1).astype(np.int64)
            cy = (r1 - r0 + 1).astype(np.int64)
            areas = cx * cy

            # Fast vectorized path for normal triangles covering <= 64 samples.
            small = areas <= 64
            if np.any(small):
                s_idx = np.nonzero(small)[0]
                s_areas = areas[small]
                # Process in memory-bounded chunks (~500k samples per chunk).
                chunk_start = 0
                n_small = int(s_idx.size)
                while chunk_start < n_small:
                    cum = np.cumsum(s_areas[chunk_start:])
                    cut = int(np.searchsorted(cum, 500_000, side="right"))
                    chunk_end = max(chunk_start + 1, chunk_start + cut)
                    sub = s_idx[chunk_start:chunk_end]
                    sub_areas = s_areas[chunk_start:chunk_end]
                    total = int(sub_areas.sum())
                    tri_rep = np.repeat(sub, sub_areas)
                    starts = np.cumsum(sub_areas) - sub_areas
                    local = np.arange(total, dtype=np.int64) - np.repeat(starts, sub_areas)
                    cx_rep = np.repeat(cx[sub], sub_areas)
                    dr = local // cx_rep
                    dc = local - dr * cx_rep
                    gr = (np.repeat(r0[sub], sub_areas) + dr).astype(np.int32)
                    gc = (np.repeat(c0[sub], sub_areas) + dc).astype(np.int32)
                    px = b.min_x + gc * step_x
                    py = b.min_y + gr * step_y

                    sv0 = v0[tri_rep]
                    se1 = e1[tri_rep]
                    se2 = e2[tri_rep]
                    sidet = inv_det[tri_rep]
                    dx = px - sv0[:, 0]
                    dy = py - sv0[:, 1]
                    u = (dx * se2[:, 1] - dy * se2[:, 0]) * sidet
                    v = (se1[:, 0] * dy - se1[:, 1] * dx) * sidet
                    inside = (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1.0 + 1e-4)
                    if np.any(inside):
                        pz = sv0[inside, 2] + u[inside] * se1[inside, 2] + v[inside] * se2[inside, 2]
                        np.maximum.at(z_grid, (gr[inside], gc[inside]), pz)
                    chunk_start = chunk_end

            # Secondary vectorized-per-triangle loop for large brush faces (> 64 samples).
            large = np.nonzero(~small)[0]
            if large.size > 0:
                xs_all = b.min_x + np.arange(gw, dtype=np.float64) * step_x
                ys_all = b.min_y + np.arange(gh, dtype=np.float64) * step_y
                for tid in large.tolist():
                    gc = np.arange(int(c0[tid]), int(c1[tid]) + 1)
                    gr = np.arange(int(r0[tid]), int(r1[tid]) + 1)
                    gx, gy = np.meshgrid(xs_all[gc], ys_all[gr])
                    dx = gx - float(v0[tid, 0])
                    dy = gy - float(v0[tid, 1])
                    sidet = float(inv_det[tid])
                    u = (dx * float(e2[tid, 1]) - dy * float(e2[tid, 0])) * sidet
                    v = (float(e1[tid, 0]) * dy - float(e1[tid, 1]) * dx) * sidet
                    inside = (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1.0 + 1e-4)
                    if np.any(inside):
                        pz = float(v0[tid, 2]) + u[inside] * float(e1[tid, 2]) + v[inside] * float(e2[tid, 2])
                        sub_grid = z_grid[int(r0[tid]):int(r1[tid]) + 1, int(c0[tid]):int(c1[tid]) + 1]
                        sub_grid[inside] = np.maximum(sub_grid[inside], pz)

        # Fill any unhit cells (void margins) via fast 4-direction propagation so HeightField is finite.
        valid_mask = np.isfinite(z_grid)
        if not np.any(valid_mask):
            z_grid.fill(b.min_z)
        elif not np.all(valid_mask):
            fallback = float(np.median(z_grid[valid_mask]))
            filled = z_grid.copy()
            # Multi-pass nearest-neighbor dilation (capped to avoid long loops on sparse maps).
            for _ in range(max(gw, gh)):
                missing = ~np.isfinite(filled)
                if not np.any(missing):
                    break
                nbr_sum = np.zeros_like(filled)
                nbr_cnt = np.zeros((gh, gw), dtype=np.int32)
                for sr, dr in ((slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None))):
                    ok = np.isfinite(filled[sr, :])
                    nbr_sum[dr, :] += np.where(ok, filled[sr, :], 0.0)
                    nbr_cnt[dr, :] += ok
                for sc, dc in ((slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None))):
                    ok = np.isfinite(filled[:, sc])
                    nbr_sum[:, dc] += np.where(ok, filled[:, sc], 0.0)
                    nbr_cnt[:, dc] += ok
                can_fill = missing & (nbr_cnt > 0)
                if not np.any(can_fill):
                    break
                filled[can_fill] = nbr_sum[can_fill] / nbr_cnt[can_fill]
            still_missing = ~np.isfinite(filled)
            if np.any(still_missing):
                filled[still_missing] = fallback
            z_grid = filled

        return HeightField(
            z_grid,
            world_width_hu=b.width_hu,
            world_height_hu=b.height_hu,
            origin_x_hu=b.center_x,
            origin_y_hu=b.center_y,
        )


__all__ = ["TriangleBVH"]
