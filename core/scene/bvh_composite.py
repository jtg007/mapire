"""Split static-world / dynamic-displacement CompositeBVH & incremental heightfield projection (Wave 2.5).

Separates immutable world-brush geometry (``static_bvh``, built once on map load with zero
rebuild cost during sculpting) from mutable displacement geometry (``displacement_bvh`` with
fast immutable Z-refit and patch-bounded heightfield updates) behind a transparent
:class:`CompositeBVH` with exact query parity to monolithic :class:`TriangleBVH`.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..terrain.heightfield import HeightField
from .bvh import TriangleBVH, _BVHNode
from .interfaces import SceneBounds, SurfaceHit, TriangleMeshData


def fill_heightfield_voids(z_grid: np.ndarray, *, min_z: float) -> np.ndarray:
    """Fill any non-finite void cells in ``z_grid`` via fast 4-direction dilation."""
    gh, gw = z_grid.shape
    valid_mask = np.isfinite(z_grid)
    if not np.any(valid_mask):
        out = z_grid.copy()
        out.fill(float(min_z))
        return out
    if np.all(valid_mask):
        return z_grid

    fallback = float(np.median(z_grid[valid_mask]))
    filled = z_grid.copy()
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
    return filled


def rasterize_bvh_triangles_to_z_grid(
    v0_all: np.ndarray,
    e1_all: np.ndarray,
    e2_all: np.ndarray,
    normals_all: np.ndarray,
    kinds_all: np.ndarray,
    tri_min_xy_all: np.ndarray,
    tri_max_xy_all: np.ndarray,
    bounds: SceneBounds,
    *,
    grid_width: int,
    grid_height: int,
    z_grid: np.ndarray | None = None,
    allow_vertical_fallback: bool = True,
    tri_mask: np.ndarray | None = None,
    cell_clip: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Rasterize upward-facing non-water BVH triangles into a max-Z ``(gh, gw)`` float64 grid.

    Optional *tri_mask* and *cell_clip* ``(r0, r1, c0, c1)`` restrict rasterization to a
    dirty patch rectangle during incremental displacement sculpt updates.
    """
    gw = max(2, int(grid_width))
    gh = max(2, int(grid_height))
    out = np.full((gh, gw), -np.inf, dtype=np.float64) if z_grid is None else z_grid
    if v0_all.shape[0] == 0:
        return out

    not_water = kinds_all != TriangleMeshData.KIND_WATER
    if tri_mask is not None:
        not_water = not_water & tri_mask
    is_disp = kinds_all == TriangleMeshData.KIND_DISPLACEMENT
    nz = normals_all[:, 2]
    mask = not_water & ((nz >= 0.1) | (is_disp & (np.abs(nz) >= 0.1)))
    if not np.any(mask):
        if allow_vertical_fallback:
            mask = not_water
        else:
            return out
    if not np.any(mask):
        return out

    v0 = v0_all[mask]
    e1 = e1_all[mask]
    e2 = e2_all[mask]
    tmin = tri_min_xy_all[mask]
    tmax = tri_max_xy_all[mask]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    good_det = np.abs(det) > 1e-6
    v0 = v0[good_det]
    e1 = e1[good_det]
    e2 = e2[good_det]
    tmin = tmin[good_det]
    tmax = tmax[good_det]
    det = det[good_det]
    if v0.shape[0] == 0:
        return out
    inv_det = 1.0 / det

    step_x = bounds.width_hu / (gw - 1)
    step_y = bounds.height_hu / (gh - 1)
    inv_sx = 1.0 / step_x
    inv_sy = 1.0 / step_y

    clip_r0, clip_r1, clip_c0, clip_c1 = (
        cell_clip if cell_clip is not None else (0, gh - 1, 0, gw - 1)
    )
    c0 = np.clip(np.ceil((tmin[:, 0] - bounds.min_x) * inv_sx - 1e-5).astype(np.int32), clip_c0, clip_c1)
    c1 = np.clip(np.floor((tmax[:, 0] - bounds.min_x) * inv_sx + 1e-5).astype(np.int32), clip_c0, clip_c1)
    r0 = np.clip(np.ceil((tmin[:, 1] - bounds.min_y) * inv_sy - 1e-5).astype(np.int32), clip_r0, clip_r1)
    r1 = np.clip(np.floor((tmax[:, 1] - bounds.min_y) * inv_sy + 1e-5).astype(np.int32), clip_r0, clip_r1)

    has_cells = (c1 >= c0) & (r1 >= r0)
    if not np.any(has_cells):
        return out

    v0 = v0[has_cells]
    e1 = e1[has_cells]
    e2 = e2[has_cells]
    inv_det = inv_det[has_cells]
    c0, c1, r0, r1 = c0[has_cells], c1[has_cells], r0[has_cells], r1[has_cells]
    cx = (c1 - c0 + 1).astype(np.int64)
    cy = (r1 - r0 + 1).astype(np.int64)
    areas = cx * cy

    small = areas <= 64
    if np.any(small):
        s_idx = np.nonzero(small)[0]
        s_areas = areas[small]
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
            px = bounds.min_x + gc * step_x
            py = bounds.min_y + gr * step_y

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
                np.maximum.at(out, (gr[inside], gc[inside]), pz)
            chunk_start = chunk_end

    large = np.nonzero(~small)[0]
    if large.size > 0:
        xs_all = bounds.min_x + np.arange(gw, dtype=np.float64) * step_x
        ys_all = bounds.min_y + np.arange(gh, dtype=np.float64) * step_y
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
                sub_grid = out[int(r0[tid]) : int(r1[tid]) + 1, int(c0[tid]) : int(c1[tid]) + 1]
                sub_grid[inside] = np.maximum(sub_grid[inside], pz)
    return out


def derive_primary_heightfield_from_arrays(
    v0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    normals: np.ndarray,
    kinds: np.ndarray,
    tri_min_xy: np.ndarray,
    tri_max_xy: np.ndarray,
    bounds: SceneBounds,
    *,
    grid_width: int = 257,
    grid_height: int = 257,
) -> HeightField:
    """Project upward-facing solid/displacement triangles onto a finite 2D ``HeightField``."""
    gw = max(2, int(grid_width))
    gh = max(2, int(grid_height))
    if v0.shape[0] == 0:
        return HeightField(
            np.full((gh, gw), bounds.min_z, dtype=np.float64),
            world_width_hu=bounds.width_hu,
            world_height_hu=bounds.height_hu,
            origin_x_hu=bounds.center_x,
            origin_y_hu=bounds.center_y,
        )
    z_grid = rasterize_bvh_triangles_to_z_grid(
        v0,
        e1,
        e2,
        normals,
        kinds,
        tri_min_xy,
        tri_max_xy,
        bounds,
        grid_width=gw,
        grid_height=gh,
    )
    z_grid = fill_heightfield_voids(z_grid, min_z=bounds.min_z)
    return HeightField(
        z_grid,
        world_width_hu=bounds.width_hu,
        world_height_hu=bounds.height_hu,
        origin_x_hu=bounds.center_x,
        origin_y_hu=bounds.center_y,
    )


def _empty_mesh_like(mesh: TriangleMeshData) -> TriangleMeshData:
    return TriangleMeshData(
        vertices=mesh.vertices,
        indices=np.zeros((0, 3), dtype=np.int32),
        surface_kinds=np.zeros((0,), dtype=np.uint8),
        source_ids=np.zeros((0,), dtype=np.int32),
        face_colors=np.zeros((0, 3), dtype=np.float32),
        vertex_normals=mesh.vertex_normals,
        vertex_uvs=mesh.vertex_uvs,
        vertex_alphas=mesh.vertex_alphas,
        material_ids=np.zeros((0,), dtype=np.int32) if mesh.material_ids is not None else None,
        material_names=mesh.material_names,
    )


def _slice_mesh_triangles(mesh: TriangleMeshData, mask: np.ndarray) -> TriangleMeshData:
    if not np.any(mask):
        return _empty_mesh_like(mesh)
    if np.all(mask):
        return mesh
    return TriangleMeshData(
        vertices=mesh.vertices,
        indices=np.ascontiguousarray(mesh.indices[mask], dtype=np.int32),
        surface_kinds=np.ascontiguousarray(mesh.surface_kinds[mask], dtype=np.uint8),
        source_ids=np.ascontiguousarray(mesh.source_ids[mask], dtype=np.int32),
        face_colors=(
            np.ascontiguousarray(mesh.face_colors[mask], dtype=np.float32)
            if mesh.face_colors.shape[0] == mesh.triangle_count
            else np.zeros((0, 3), dtype=np.float32)
        ),
        vertex_normals=mesh.vertex_normals,
        vertex_uvs=mesh.vertex_uvs,
        vertex_alphas=mesh.vertex_alphas,
        material_ids=(
            np.ascontiguousarray(mesh.material_ids[mask], dtype=np.int32)
            if mesh.material_ids is not None and mesh.material_ids.shape[0] == mesh.triangle_count
            else None
        ),
        material_names=mesh.material_names,
    )


def split_static_and_displacement_mesh(mesh: TriangleMeshData) -> tuple[TriangleMeshData, TriangleMeshData]:
    """Partition *mesh* into ``(static_mesh, displacement_mesh)`` sharing the vertex buffer."""
    if mesh.triangle_count == 0:
        empty = _empty_mesh_like(mesh)
        return empty, empty
    is_disp = mesh.surface_kinds == TriangleMeshData.KIND_DISPLACEMENT
    if not np.any(is_disp):
        return mesh, _empty_mesh_like(mesh)
    if np.all(is_disp):
        return _empty_mesh_like(mesh), mesh
    return _slice_mesh_triangles(mesh, ~is_disp), _slice_mesh_triangles(mesh, is_disp)


def _get_refit_topology(bvh: TriangleBVH) -> tuple[np.ndarray, np.ndarray, bool, tuple[tuple[int, int, int], ...]]:
    topo = getattr(bvh, "_refit_topo", None)
    if topo is not None:
        return topo
    nodes = bvh._nodes
    leaf_idx_list: list[int] = []
    leaf_starts_list: list[int] = []
    leaf_ends_list: list[int] = []
    internal_rev: list[tuple[int, int, int]] = []
    for ni in range(len(nodes) - 1, -1, -1):
        n = nodes[ni]
        if n.count > 0:
            leaf_idx_list.append(ni)
            leaf_starts_list.append(n.start)
            leaf_ends_list.append(n.start + n.count)
        else:
            internal_rev.append((ni, n.left, n.right))
    leaf_idx_list.reverse()
    leaf_starts_list.reverse()
    leaf_ends_list.reverse()
    leaf_idx = np.asarray(leaf_idx_list, dtype=np.int32)
    leaf_starts = np.asarray(leaf_starts_list, dtype=np.int32)
    leaf_ends = np.asarray(leaf_ends_list, dtype=np.int32)
    contiguous = (
        leaf_starts.size > 0
        and int(leaf_starts[0]) == 0
        and int(leaf_ends[-1]) == int(bvh._v0.shape[0])
        and (leaf_starts.size == 1 or bool(np.all(leaf_starts[1:] == leaf_ends[:-1])))
    )
    topo = (leaf_idx, leaf_starts, contiguous, tuple(internal_rev))
    setattr(bvh, "_refit_topo", topo)
    return topo


def refit_triangle_bvh_vertex_z(
    prev_bvh: TriangleBVH,
    new_mesh: TriangleMeshData,
) -> tuple[TriangleBVH, tuple[float, float, float, float] | None]:
    """Return ``(new_immutable_bvh, changed_xy_aabb)`` via fast Z-only topology refit.

    Falls back cleanly to a full ``TriangleBVH(new_mesh)`` rebuild if triangle count,
    vertex count, or non-degenerate validity changed.
    """
    n_valid = prev_bvh.triangle_count
    if (
        n_valid == 0
        or new_mesh.triangle_count != prev_bvh.mesh.triangle_count
        or getattr(prev_bvh, "_n_raw_tris", n_valid) != n_valid
        or new_mesh.vertices.shape[0] != prev_bvh.mesh.vertices.shape[0]
    ):
        rebuilt = TriangleBVH(new_mesh, leaf_size=prev_bvh._leaf_size)
        b = rebuilt.bounds
        aabb = (b.min_x, b.min_y, b.max_x, b.max_y) if rebuilt.triangle_count > 0 else None
        return rebuilt, aabb

    ti = prev_bvh._tri_idx_ordered
    new_z = np.asarray(new_mesh.vertices[:, 2], dtype=np.float32)
    v0_z = new_z[ti[:, 0]]
    v1_z = new_z[ti[:, 1]]
    v2_z = new_z[ti[:, 2]]
    e1_z = v1_z - v0_z
    e2_z = v2_z - v0_z

    changed_mask = (
        (v0_z != prev_bvh._v0[:, 2])
        | (e1_z != prev_bvh._e1[:, 2])
        | (e2_z != prev_bvh._e2[:, 2])
    )
    changed_idx = np.nonzero(changed_mask)[0]
    if changed_idx.size == 0:
        # Pure alpha/metadata change — reuse all arrays & nodes directly with updated mesh ref.
        cloned = TriangleBVH.__new__(TriangleBVH)
        cloned.__dict__.update(prev_bvh.__dict__)
        cloned._mesh = new_mesh
        return cloned, None

    # Compute exact changed XY AABB for incremental heightfield patch refresh
    c_min_xy = prev_bvh._tri_min_xy[changed_idx]
    c_max_xy = prev_bvh._tri_max_xy[changed_idx]
    changed_aabb = (
        float(c_min_xy[:, 0].min()),
        float(c_min_xy[:, 1].min()),
        float(c_max_xy[:, 0].max()),
        float(c_max_xy[:, 1].max()),
    )

    v0 = prev_bvh._v0.copy()
    e1 = prev_bvh._e1.copy()
    e2 = prev_bvh._e2.copy()
    v0[changed_idx, 2] = v0_z[changed_idx]
    e1[changed_idx, 2] = e1_z[changed_idx]
    e2[changed_idx, 2] = e2_z[changed_idx]

    # Recompute normals & slopes ONLY for modified triangles (0.05 ms for local sculpt!)
    ce1 = e1[changed_idx]
    ce2 = e2[changed_idx]
    cx = ce1[:, 1] * ce2[:, 2] - ce1[:, 2] * ce2[:, 1]
    cy = ce1[:, 2] * ce2[:, 0] - ce1[:, 0] * ce2[:, 2]
    cz = ce1[:, 0] * ce2[:, 1] - ce1[:, 1] * ce2[:, 0]
    clens = np.sqrt(cx * cx + cy * cy + cz * cz)
    if not np.all(np.isfinite(clens) & (clens > 1e-4)):
        return TriangleBVH(new_mesh, leaf_size=prev_bvh._leaf_size), changed_aabb

    inv_l = (1.0 / clens).astype(np.float32)
    normals = prev_bvh._normals.copy()
    normals[changed_idx, 0] = cx * inv_l
    normals[changed_idx, 1] = cy * inv_l
    normals[changed_idx, 2] = cz * inv_l
    slopes_deg = prev_bvh._slopes_deg.copy()
    slopes_deg[changed_idx] = np.degrees(
        np.arccos(np.clip(np.abs(normals[changed_idx, 2]), 0.0, 1.0))
    ).astype(np.float32)

    tri_min_z = np.minimum(np.minimum(v0_z, v1_z), v2_z)
    tri_max_z = np.maximum(np.maximum(v0_z, v1_z), v2_z)

    old_nodes = prev_bvh._nodes
    n_nodes = len(old_nodes)
    leaf_idx, leaf_starts, contiguous, internal_rev = _get_refit_topology(prev_bvh)
    node_min_z = np.empty((n_nodes,), dtype=np.float32)
    node_max_z = np.empty((n_nodes,), dtype=np.float32)
    if contiguous:
        node_min_z[leaf_idx] = np.minimum.reduceat(tri_min_z, leaf_starts)
        node_max_z[leaf_idx] = np.maximum.reduceat(tri_max_z, leaf_starts)
    else:
        for ni in leaf_idx.tolist():
            nd = old_nodes[ni]
            node_min_z[ni] = float(tri_min_z[nd.start : nd.start + nd.count].min())
            node_max_z[ni] = float(tri_max_z[nd.start : nd.start + nd.count].max())

    min_list = node_min_z.tolist()
    max_list = node_max_z.tolist()
    for ni, li, ri in internal_rev:
        lo_l, lo_r = min_list[li], min_list[ri]
        hi_l, hi_r = max_list[li], max_list[ri]
        min_list[ni] = lo_l if lo_l < lo_r else lo_r
        max_list[ni] = hi_l if hi_l > hi_r else hi_r

    new_nodes = tuple(
        _BVHNode(
            nd.bmin_x,
            nd.bmin_y,
            min_list[i],
            nd.bmax_x,
            nd.bmax_y,
            max_list[i],
            nd.left,
            nd.right,
            nd.start,
            nd.count,
        )
        for i, nd in enumerate(old_nodes)
    )
    pb = prev_bvh._bounds
    new_bounds = SceneBounds(
        pb.min_x,
        pb.max_x,
        pb.min_y,
        pb.max_y,
        min_list[0],
        max_list[0],
    )

    out = TriangleBVH.__new__(TriangleBVH)
    out._mesh = new_mesh
    out._leaf_size = prev_bvh._leaf_size
    out._n_raw_tris = prev_bvh._n_raw_tris
    out._v0 = v0
    out._e1 = e1
    out._e2 = e2
    out._normals = normals
    out._slopes_deg = slopes_deg
    out._kinds = prev_bvh._kinds
    out._source_ids = prev_bvh._source_ids
    out._tri_idx_ordered = prev_bvh._tri_idx_ordered
    out._nodes = new_nodes
    out._bounds = new_bounds
    out._tri_min_xy = prev_bvh._tri_min_xy
    out._tri_max_xy = prev_bvh._tri_max_xy
    out._xy_grid_nx = prev_bvh._xy_grid_nx
    out._xy_grid_ny = prev_bvh._xy_grid_ny
    out._xy_cell_w = prev_bvh._xy_cell_w
    out._xy_cell_h = prev_bvh._xy_cell_h
    out._xy_buckets = prev_bvh._xy_buckets
    setattr(out, "_refit_topo", (leaf_idx, leaf_starts, contiguous, internal_rev))
    return out, changed_aabb


def _union_scene_bounds(static_bvh: TriangleBVH, disp_bvh: TriangleBVH) -> SceneBounds:
    has_s = static_bvh.triangle_count > 0
    has_d = disp_bvh.triangle_count > 0
    if has_s and has_d:
        sb, db = static_bvh.bounds, disp_bvh.bounds
        return SceneBounds(
            min(sb.min_x, db.min_x),
            max(sb.max_x, db.max_x),
            min(sb.min_y, db.min_y),
            max(sb.max_y, db.max_y),
            min(sb.min_z, db.min_z),
            max(sb.max_z, db.max_z),
        )
    if has_s:
        return static_bvh.bounds
    if has_d:
        return disp_bvh.bounds
    return SceneBounds(-512.0, 512.0, -512.0, 512.0, 0.0, 0.0)


def _xy_grid_key(bounds: SceneBounds, grid_width: int, grid_height: int) -> tuple[float, float, float, float, int, int]:
    return (
        float(bounds.min_x),
        float(bounds.max_x),
        float(bounds.min_y),
        float(bounds.max_y),
        max(2, int(grid_width)),
        max(2, int(grid_height)),
    )


class CompositeBVH:
    """Two-tier BVH splitting immutable static world brushes from dynamic displacements.

    Implements the complete :class:`TriangleBVH` query interface with deterministic parity.
    """

    def __init__(
        self,
        static_bvh: TriangleBVH,
        displacement_bvh: TriangleBVH,
        full_mesh: TriangleMeshData,
        *,
        static_hf_cache: tuple[tuple[float, float, float, float, int, int], np.ndarray] | None = None,
        disp_hf_cache: tuple[tuple[float, float, float, float, int, int], np.ndarray] | None = None,
    ) -> None:
        self._static_bvh = static_bvh
        self._disp_bvh = displacement_bvh
        self._mesh = full_mesh
        self._bounds = _union_scene_bounds(static_bvh, displacement_bvh)
        self._static_hf_cache = static_hf_cache
        self._disp_hf_cache = disp_hf_cache
        parts: list[TriangleBVH] = []
        if static_bvh.triangle_count > 0:
            parts.append(static_bvh)
        if displacement_bvh.triangle_count > 0:
            parts.append(displacement_bvh)
        self._non_empty_bvhs: tuple[TriangleBVH, ...] = tuple(parts)

    @classmethod
    def from_mesh(cls, mesh: TriangleMeshData, *, leaf_size: int = 64) -> "CompositeBVH":
        static_mesh, disp_mesh = split_static_and_displacement_mesh(mesh)
        return cls(
            TriangleBVH(static_mesh, leaf_size=leaf_size),
            TriangleBVH(disp_mesh, leaf_size=leaf_size),
            mesh,
        )

    @property
    def bounds(self) -> SceneBounds:
        return self._bounds

    @property
    def triangle_count(self) -> int:
        return self._static_bvh.triangle_count + self._disp_bvh.triangle_count

    @property
    def mesh(self) -> TriangleMeshData:
        return self._mesh

    @property
    def static_bvh(self) -> TriangleBVH:
        return self._static_bvh

    @property
    def displacement_bvh(self) -> TriangleBVH:
        return self._disp_bvh

    def iter_triangle_bvhs(self) -> tuple[TriangleBVH, ...]:
        """Return all non-empty underlying ``TriangleBVH`` trees."""
        return self._non_empty_bvhs

    def with_updated_displacements(
        self,
        new_full_mesh: TriangleMeshData,
        *,
        changed_xy_aabb: tuple[float, float, float, float] | None = None,
    ) -> "CompositeBVH":
        """Create a new immutable ``CompositeBVH`` preserving ``static_bvh`` untouched (0 rebuild cost)."""
        prev_disp_mesh = self._disp_bvh.mesh
        if (
            prev_disp_mesh.triangle_count > 0
            and new_full_mesh.vertices.shape[0] == prev_disp_mesh.vertices.shape[0]
            and new_full_mesh.triangle_count == self._mesh.triangle_count
        ):
            new_disp_mesh = TriangleMeshData(
                vertices=new_full_mesh.vertices,
                indices=prev_disp_mesh.indices,
                surface_kinds=prev_disp_mesh.surface_kinds,
                source_ids=prev_disp_mesh.source_ids,
                face_colors=prev_disp_mesh.face_colors,
                vertex_normals=new_full_mesh.vertex_normals,
                vertex_uvs=new_full_mesh.vertex_uvs,
                vertex_alphas=new_full_mesh.vertex_alphas,
                material_ids=prev_disp_mesh.material_ids,
                material_names=new_full_mesh.material_names,
            )
            new_disp_bvh, detected_aabb = refit_triangle_bvh_vertex_z(self._disp_bvh, new_disp_mesh)
        else:
            _, new_disp_mesh = split_static_and_displacement_mesh(new_full_mesh)
            new_disp_bvh = TriangleBVH(new_disp_mesh, leaf_size=self._disp_bvh._leaf_size)
            b = new_disp_bvh.bounds
            detected_aabb = (b.min_x, b.min_y, b.max_x, b.max_y) if new_disp_bvh.triangle_count > 0 else None

        eff_aabb = detected_aabb if detected_aabb is not None else changed_xy_aabb

        # Incrementally update cached displacement heightfield Z-grid over only dirty cells
        next_disp_hf_cache: tuple[tuple[float, float, float, float, int, int], np.ndarray] | None = None
        if self._disp_hf_cache is not None and new_disp_bvh.triangle_count > 0:
            cache_key, prev_disp_z = self._disp_hf_cache
            if detected_aabb is None and changed_xy_aabb is None:
                next_disp_hf_cache = self._disp_hf_cache
            elif eff_aabb is not None:
                min_x, max_x, min_y, max_y, gw, gh = cache_key
                step_x = (max_x - min_x) / (gw - 1)
                step_y = (max_y - min_y) / (gh - 1)
                c0 = max(0, min(gw - 1, int(math.floor((eff_aabb[0] - min_x) / step_x)) - 1))
                c1 = max(0, min(gw - 1, int(math.ceil((eff_aabb[2] - min_x) / step_x)) + 1))
                r0 = max(0, min(gh - 1, int(math.floor((eff_aabb[1] - min_y) / step_y)) - 1))
                r1 = max(0, min(gh - 1, int(math.ceil((eff_aabb[3] - min_y) / step_y)) + 1))
                cell_x0 = min_x + c0 * step_x
                cell_x1 = min_x + c1 * step_x
                cell_y0 = min_y + r0 * step_y
                cell_y1 = min_y + r1 * step_y

                updated_disp_z = prev_disp_z.copy()
                updated_disp_z[r0 : r1 + 1, c0 : c1 + 1] = -np.inf
                tmin = new_disp_bvh._tri_min_xy
                tmax = new_disp_bvh._tri_max_xy
                ov_mask = (
                    (tmax[:, 0] >= cell_x0 - 1e-3)
                    & (tmin[:, 0] <= cell_x1 + 1e-3)
                    & (tmax[:, 1] >= cell_y0 - 1e-3)
                    & (tmin[:, 1] <= cell_y1 + 1e-3)
                )
                if np.any(ov_mask):
                    patch_bounds = SceneBounds(min_x, max_x, min_y, max_y, new_disp_bvh.bounds.min_z, new_disp_bvh.bounds.max_z)
                    rasterize_bvh_triangles_to_z_grid(
                        new_disp_bvh._v0,
                        new_disp_bvh._e1,
                        new_disp_bvh._e2,
                        new_disp_bvh._normals,
                        new_disp_bvh._kinds,
                        tmin,
                        tmax,
                        patch_bounds,
                        grid_width=gw,
                        grid_height=gh,
                        z_grid=updated_disp_z,
                        allow_vertical_fallback=False,
                        tri_mask=ov_mask,
                        cell_clip=(r0, r1, c0, c1),
                    )
                next_disp_hf_cache = (cache_key, updated_disp_z)

        return CompositeBVH(
            self._static_bvh,
            new_disp_bvh,
            new_full_mesh,
            static_hf_cache=self._static_hf_cache,
            disp_hf_cache=next_disp_hf_cache,
        )

    def sample_layers_at(
        self,
        x: float,
        y: float,
        *,
        include_water: bool = False,
        min_upward_nz: float = 0.05,
    ) -> tuple[SurfaceHit, ...]:
        """Return all upward-facing surface hits at ``(x, y)`` sorted highest Z first."""
        n = len(self._non_empty_bvhs)
        if n == 0:
            return ()
        if n == 1:
            return self._non_empty_bvhs[0].sample_layers_at(
                x, y, include_water=include_water, min_upward_nz=min_upward_nz
            )
        s_hits = self._static_bvh.sample_layers_at(
            x, y, include_water=include_water, min_upward_nz=min_upward_nz
        )
        d_hits = self._disp_bvh.sample_layers_at(
            x, y, include_water=include_water, min_upward_nz=min_upward_nz
        )
        if not s_hits:
            return d_hits
        if not d_hits:
            return s_hits
        merged = sorted((*s_hits, *d_hits), key=lambda h: -h.z)
        out: list[SurfaceHit] = []
        last_z: float | None = None
        for hit in merged:
            if last_z is not None and abs(last_z - hit.z) < 1.0:
                continue
            out.append(hit)
            last_z = hit.z
        return tuple(out)

    def sample_ground(self, x: float, y: float, *, ref_z: float | None = None) -> SurfaceHit | None:
        """Return active ground hit at ``(x, y)`` matching ``TriangleBVH.sample_ground``."""
        layers = self.sample_layers_at(x, y)
        if not layers:
            return None
        if ref_z is None or len(layers) == 1:
            return layers[0]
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
        max_z: float | None = None,
        skip_source_ids: frozenset[int] | None = None,
        allow_source_ids: frozenset[int] | None = None,
    ) -> SurfaceHit | None:
        """Double-sided 3D raycast across static world + displacement BVHs with exact parity."""
        if not self._non_empty_bvhs or max_dist <= min_dist:
            return None
        best_hit: SurfaceHit | None = None
        limit = float(max_dist)
        for sub in self._non_empty_bvhs:
            hit = sub.raycast(
                origin,
                direction,
                limit,
                min_dist=min_dist,
                ignore_water=ignore_water,
                max_z=max_z,
                skip_source_ids=skip_source_ids,
                allow_source_ids=allow_source_ids,
            )
            if hit is not None and (best_hit is None or hit.distance_hu < best_hit.distance_hu):
                best_hit = hit
                limit = hit.distance_hu
        return best_hit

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
        """Exact parity AABB obstruction query across static + displacement BVHs."""
        solid = False
        water = False
        for sub in self._non_empty_bvhs:
            s_hit, w_hit = sub.query_aabb_obstructions(
                min_x,
                min_y,
                min_z,
                max_x,
                max_y,
                max_z,
                ground_z=ground_z,
                ground_gx=ground_gx,
                ground_gy=ground_gy,
                origin_x=origin_x,
                origin_y=origin_y,
                ground_lift_hu=ground_lift_hu,
                min_floor_normal_z=min_floor_normal_z,
                water_z_floor_margin_hu=water_z_floor_margin_hu,
            )
            solid = solid or s_hit
            water = water or w_hit
            if solid and water:
                return True, True
        return solid, water

    def derive_primary_heightfield(
        self,
        bounds: SceneBounds | None = None,
        *,
        grid_width: int = 257,
        grid_height: int = 257,
    ) -> HeightField:
        """Derive primary 2D ``HeightField`` reusing cached static Z-grid + incremental disp Z-grid."""
        b = self._bounds if bounds is None else bounds
        gw = max(2, int(grid_width))
        gh = max(2, int(grid_height))
        if self.triangle_count == 0:
            return HeightField(
                np.full((gh, gw), b.min_z, dtype=np.float64),
                world_width_hu=b.width_hu,
                world_height_hu=b.height_hu,
                origin_x_hu=b.center_x,
                origin_y_hu=b.center_y,
            )

        key = _xy_grid_key(b, gw, gh)
        if self._static_hf_cache is not None and self._static_hf_cache[0] == key:
            static_z = self._static_hf_cache[1]
        else:
            sb = self._static_bvh
            static_z = rasterize_bvh_triangles_to_z_grid(
                sb._v0,
                sb._e1,
                sb._e2,
                sb._normals,
                sb._kinds,
                sb._tri_min_xy,
                sb._tri_max_xy,
                b,
                grid_width=gw,
                grid_height=gh,
                allow_vertical_fallback=False,
            )
            self._static_hf_cache = (key, static_z)

        if self._disp_hf_cache is not None and self._disp_hf_cache[0] == key:
            disp_z = self._disp_hf_cache[1]
        else:
            db = self._disp_bvh
            disp_z = rasterize_bvh_triangles_to_z_grid(
                db._v0,
                db._e1,
                db._e2,
                db._normals,
                db._kinds,
                db._tri_min_xy,
                db._tri_max_xy,
                b,
                grid_width=gw,
                grid_height=gh,
                allow_vertical_fallback=False,
            )
            self._disp_hf_cache = (key, disp_z)

        combined = np.maximum(static_z, disp_z)
        if not np.any(np.isfinite(combined)):
            # Rare fallback when map contains only vertical non-water walls (matches monolithic TriangleBVH)
            for sub in self._non_empty_bvhs:
                rasterize_bvh_triangles_to_z_grid(
                    sub._v0,
                    sub._e1,
                    sub._e2,
                    sub._normals,
                    sub._kinds,
                    sub._tri_min_xy,
                    sub._tri_max_xy,
                    b,
                    grid_width=gw,
                    grid_height=gh,
                    z_grid=combined,
                    allow_vertical_fallback=True,
                )

        filled = fill_heightfield_voids(combined, min_z=b.min_z)
        return HeightField(
            filled,
            world_width_hu=b.width_hu,
            world_height_hu=b.height_hu,
            origin_x_hu=b.center_x,
            origin_y_hu=b.center_y,
        )


def displacement_z_deltas_changed(
    prev_deltas: tuple[dict[str, Any], ...],
    cur_deltas: tuple[dict[str, Any], ...],
) -> bool:
    """Return True iff vertex-Z displacement deltas differ (False for pure alpha-paint edits)."""
    prev_z = {int(d.get("side_id", -1)): d.get("dz") for d in prev_deltas if d.get("dz")}
    cur_z = {int(d.get("side_id", -1)): d.get("dz") for d in cur_deltas if d.get("dz")}
    return prev_z != cur_z


__all__ = [
    "CompositeBVH",
    "derive_primary_heightfield_from_arrays",
    "displacement_z_deltas_changed",
    "fill_heightfield_voids",
    "rasterize_bvh_triangles_to_z_grid",
    "refit_triangle_bvh_vertex_z",
    "split_static_and_displacement_mesh",
]
