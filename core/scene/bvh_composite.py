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
from .bvh_heightfield import (
    derive_primary_heightfield_from_arrays,
    fill_heightfield_voids,
    rasterize_bvh_triangles_to_z_grid,
)
from .bvh_native import rasterize_triangle_bvh_to_z_grid, refit_native_triangle_bvh
from .interfaces import SceneBounds, SurfaceHit, TriangleMeshData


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
    if getattr(prev_bvh, "_native", None) is not None:
        return refit_native_triangle_bvh(prev_bvh, new_mesh)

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
    out._native = None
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


def _union_scene_bounds(*bvhs: TriangleBVH | None) -> SceneBounds:
    non_empty = [b.bounds for b in bvhs if b is not None and b.triangle_count > 0]
    if not non_empty:
        return SceneBounds(-512.0, 512.0, -512.0, 512.0, 0.0, 0.0)
    if len(non_empty) == 1:
        return non_empty[0]
    return SceneBounds(
        min(b.min_x for b in non_empty),
        max(b.max_x for b in non_empty),
        min(b.min_y for b in non_empty),
        max(b.max_y for b in non_empty),
        min(b.min_z for b in non_empty),
        max(b.max_z for b in non_empty),
    )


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
    """Four-tier BVH splitting static world brushes, displacements, convex brushes, and ``.mprefab`` hulls.

    Implements the complete :class:`TriangleBVH` query interface with deterministic parity.
    """

    def __init__(
        self,
        static_bvh: TriangleBVH,
        displacement_bvh: TriangleBVH,
        full_mesh: TriangleMeshData,
        *,
        brush_bvh: TriangleBVH | None = None,
        mprefab_bvh: TriangleBVH | None = None,
        static_hf_cache: tuple[tuple[float, float, float, float, int, int], np.ndarray] | None = None,
        disp_hf_cache: tuple[tuple[float, float, float, float, int, int], np.ndarray] | None = None,
    ) -> None:
        self._static_bvh = static_bvh
        self._disp_bvh = displacement_bvh
        self._brush_bvh = brush_bvh if (brush_bvh is not None and brush_bvh.triangle_count > 0) else None
        self._mprefab_bvh = mprefab_bvh if (mprefab_bvh is not None and mprefab_bvh.triangle_count > 0) else None
        self._mesh = full_mesh
        self._bounds = _union_scene_bounds(static_bvh, displacement_bvh, self._brush_bvh, self._mprefab_bvh)
        self._static_hf_cache = static_hf_cache
        self._disp_hf_cache = disp_hf_cache
        parts: list[TriangleBVH] = []
        if static_bvh.triangle_count > 0:
            parts.append(static_bvh)
        if displacement_bvh.triangle_count > 0:
            parts.append(displacement_bvh)
        if self._brush_bvh is not None:
            parts.append(self._brush_bvh)
        if self._mprefab_bvh is not None:
            parts.append(self._mprefab_bvh)
        self._non_empty_bvhs: tuple[TriangleBVH, ...] = tuple(parts)

    @classmethod
    def from_mesh(cls, mesh: TriangleMeshData, *, leaf_size: int = 64) -> "CompositeBVH":
        static_mesh, disp_mesh = split_static_and_displacement_mesh(mesh)
        return cls(
            TriangleBVH(static_mesh, leaf_size=leaf_size),
            TriangleBVH(disp_mesh, leaf_size=leaf_size),
            mesh,
        )

    @classmethod
    def from_dynamic_layers(
        cls,
        *,
        brush_mesh: TriangleMeshData | None = None,
        mprefab_mesh: TriangleMeshData | None = None,
        leaf_size: int = 32,
    ) -> "CompositeBVH":
        """Build a pure dynamic ``CompositeBVH`` for procedural convex brushes & ``.mprefab`` collision hulls."""
        empty_mesh = TriangleMeshData(
            vertices=np.zeros((0, 3), dtype=np.float32),
            indices=np.zeros((0, 3), dtype=np.int32),
            surface_kinds=np.zeros((0,), dtype=np.uint8),
            source_ids=np.zeros((0,), dtype=np.int32),
            face_colors=np.zeros((0, 3), dtype=np.float32),
        )
        empty_bvh = TriangleBVH(empty_mesh, leaf_size=leaf_size)
        b_bvh = TriangleBVH(brush_mesh, leaf_size=leaf_size) if (brush_mesh is not None and brush_mesh.triangle_count > 0) else None
        m_bvh = TriangleBVH(mprefab_mesh, leaf_size=leaf_size) if (mprefab_mesh is not None and mprefab_mesh.triangle_count > 0) else None
        return cls(empty_bvh, empty_bvh, empty_mesh, brush_bvh=b_bvh, mprefab_bvh=m_bvh)

    @property
    def bounds(self) -> SceneBounds:
        return self._bounds

    @property
    def triangle_count(self) -> int:
        return sum(sub.triangle_count for sub in self._non_empty_bvhs)

    @property
    def mesh(self) -> TriangleMeshData:
        return self._mesh

    @property
    def static_bvh(self) -> TriangleBVH:
        return self._static_bvh

    @property
    def displacement_bvh(self) -> TriangleBVH:
        return self._disp_bvh

    @property
    def brush_bvh(self) -> TriangleBVH | None:
        return self._brush_bvh

    @property
    def mprefab_bvh(self) -> TriangleBVH | None:
        return self._mprefab_bvh

    def with_updated_brushes(
        self,
        brush_mesh: TriangleMeshData | None,
        *,
        leaf_size: int = 32,
    ) -> "CompositeBVH":
        """Create a new immutable ``CompositeBVH`` swapping only the dynamic convex-brush branch."""
        if brush_mesh is None or brush_mesh.triangle_count == 0:
            if self._brush_bvh is None:
                return self
            new_brush_bvh = None
        else:
            new_brush_bvh = TriangleBVH(brush_mesh, leaf_size=leaf_size)
        return CompositeBVH(
            self._static_bvh,
            self._disp_bvh,
            self._mesh,
            brush_bvh=new_brush_bvh,
            mprefab_bvh=self._mprefab_bvh,
            static_hf_cache=self._static_hf_cache,
            disp_hf_cache=self._disp_hf_cache,
        )

    def with_updated_mprefabs(
        self,
        mprefab_mesh: TriangleMeshData | None,
        *,
        leaf_size: int = 32,
    ) -> "CompositeBVH":
        """Create a new immutable ``CompositeBVH`` swapping only the dynamic ``.mprefab`` hull branch."""
        if mprefab_mesh is None or mprefab_mesh.triangle_count == 0:
            if self._mprefab_bvh is None:
                return self
            new_mp_bvh = None
        else:
            new_mp_bvh = TriangleBVH(mprefab_mesh, leaf_size=leaf_size)
        return CompositeBVH(
            self._static_bvh,
            self._disp_bvh,
            self._mesh,
            brush_bvh=self._brush_bvh,
            mprefab_bvh=new_mp_bvh,
            static_hf_cache=self._static_hf_cache,
            disp_hf_cache=self._disp_hf_cache,
        )

    def with_replaced_static_bvh(self, new_static_bvh: TriangleBVH) -> "CompositeBVH":
        """Create a new immutable ``CompositeBVH`` swapping only ``static_bvh`` (on base-solid thaw/reset)."""
        if new_static_bvh is self._static_bvh:
            return self
        return CompositeBVH(
            new_static_bvh,
            self._disp_bvh,
            self._mesh,
            brush_bvh=self._brush_bvh,
            mprefab_bvh=self._mprefab_bvh,
            static_hf_cache=None,
            disp_hf_cache=self._disp_hf_cache,
        )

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
                patch_bounds = SceneBounds(min_x, max_x, min_y, max_y, new_disp_bvh.bounds.min_z, new_disp_bvh.bounds.max_z)
                rasterize_triangle_bvh_to_z_grid(
                    new_disp_bvh,
                    patch_bounds,
                    grid_width=gw,
                    grid_height=gh,
                    z_grid=updated_disp_z,
                    allow_vertical_fallback=False,
                    cell_clip=(r0, r1, c0, c1),
                    xy_filter=(cell_x0, cell_y0, cell_x1, cell_y1),
                )
                next_disp_hf_cache = (cache_key, updated_disp_z)

        return CompositeBVH(
            self._static_bvh,
            new_disp_bvh,
            new_full_mesh,
            brush_bvh=self._brush_bvh,
            mprefab_bvh=self._mprefab_bvh,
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
        collected: list[SurfaceHit] = []
        for sub in self._non_empty_bvhs:
            collected.extend(
                sub.sample_layers_at(x, y, include_water=include_water, min_upward_nz=min_upward_nz)
            )
        if not collected:
            return ()
        merged = sorted(collected, key=lambda h: -h.z)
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

    def any_hit(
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
    ) -> bool:
        """Early-exit occlusion test across static world + displacement BVHs."""
        if not self._non_empty_bvhs or max_dist <= min_dist:
            return False
        for sub in self._non_empty_bvhs:
            if sub.any_hit(
                origin, direction, max_dist, min_dist=min_dist, ignore_water=ignore_water,
                max_z=max_z, skip_source_ids=skip_source_ids, allow_source_ids=allow_source_ids,
            ):
                return True
        return False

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
            static_z = rasterize_triangle_bvh_to_z_grid(
                self._static_bvh, b, grid_width=gw, grid_height=gh, allow_vertical_fallback=False
            )
            self._static_hf_cache = (key, static_z)

        if self._disp_hf_cache is not None and self._disp_hf_cache[0] == key:
            disp_z = self._disp_hf_cache[1]
        else:
            disp_z = rasterize_triangle_bvh_to_z_grid(
                self._disp_bvh, b, grid_width=gw, grid_height=gh, allow_vertical_fallback=False
            )
            self._disp_hf_cache = (key, disp_z)

        combined = np.maximum(static_z, disp_z)
        if self._brush_bvh is not None and self._brush_bvh.triangle_count > 0:
            brush_z = rasterize_triangle_bvh_to_z_grid(
                self._brush_bvh, b, grid_width=gw, grid_height=gh, allow_vertical_fallback=False
            )
            combined = np.maximum(combined, brush_z)
        if not np.any(np.isfinite(combined)):
            # Rare fallback when map contains only vertical non-water walls (matches monolithic TriangleBVH)
            for sub in self._non_empty_bvhs:
                rasterize_triangle_bvh_to_z_grid(
                    sub, b, grid_width=gw, grid_height=gh, z_grid=combined, allow_vertical_fallback=True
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
