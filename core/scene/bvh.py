"""Vectorized NumPy 3D triangle BVH, multi-level ground queries, and 2D heightfield projection (D-160).

Pure Python + NumPy only (no Qt, no ``srctools``, no Source paths).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from ..terrain.heightfield import HeightField
from .bvh_native import (
    build_native_triangle_bvh,
    build_python_xy_grid,
    hit_tuple_to_surface_hit,
    native_any_hit_single,
    native_raycast_single,
    rasterize_triangle_bvh_to_z_grid,
)
from .bvh_python_kernels import (
    _BVHNode,
    build_python_bvh_state,
    python_bvh_query_aabb_obstructions,
    python_bvh_raycast,
    python_bvh_sample_layers_at,
)
from .interfaces import SURFACE_KIND_NAMES, SceneBounds, SurfaceHit, SurfaceKind, TriangleMeshData

_EPS = 1e-7
_LEAF_SIZE = 64


class TriangleBVH:
    """Flat-array BVH + 2D vertical-query grid over a ``TriangleMeshData``."""

    def _init_empty(self) -> None:
        self._native: Any | None = None
        self._v0 = np.zeros((0, 3), dtype=np.float32)
        self._e1 = np.zeros((0, 3), dtype=np.float32)
        self._e2 = np.zeros((0, 3), dtype=np.float32)
        self._normals = np.zeros((0, 3), dtype=np.float32)
        self._slopes_deg = np.zeros((0,), dtype=np.float32)
        self._kinds = np.zeros((0,), dtype=np.uint8)
        self._source_ids = np.zeros((0,), dtype=np.int32)
        self._tri_idx_ordered = np.zeros((0, 3), dtype=np.int32)
        self._tri_min_xy = np.zeros((0, 2), dtype=np.float32)
        self._tri_max_xy = np.zeros((0, 2), dtype=np.float32)
        self._nodes: tuple[_BVHNode, ...] = ()
        self._bounds = SceneBounds(-512.0, 512.0, -512.0, 512.0, 0.0, 0.0)
        self._xy_grid_nx = 1
        self._xy_grid_ny = 1
        self._xy_cell_w = 1024.0
        self._xy_cell_h = 1024.0
        self._xy_buckets: dict[int, np.ndarray] = {}

    def __init__(self, mesh: TriangleMeshData, *, leaf_size: int = _LEAF_SIZE) -> None:
        self._mesh = mesh
        self._leaf_size = max(8, int(leaf_size))
        n_tri = mesh.triangle_count
        self._n_raw_tris = n_tri
        self._native = None

        if n_tri == 0:
            self._init_empty()
            return

        native_built = build_native_triangle_bvh(mesh, leaf_size=self._leaf_size)
        if native_built is not None:
            nbvh, bounds = native_built
            self._init_empty()
            self._native = nbvh
            self._bounds = bounds
            return

        py_state = build_python_bvh_state(mesh, self._leaf_size)
        if py_state is None:
            self._init_empty()
            return
        self._bounds = py_state["bounds"]
        self._v0 = py_state["v0"]
        self._e1 = py_state["e1"]
        self._e2 = py_state["e2"]
        self._normals = py_state["normals"]
        self._slopes_deg = py_state["slopes_deg"]
        self._kinds = py_state["kinds"]
        self._source_ids = py_state["source_ids"]
        self._tri_idx_ordered = py_state["tri_idx_ordered"]
        self._nodes = py_state["nodes"]
        self._tri_min_xy = py_state["tri_min_xy"]
        self._tri_max_xy = py_state["tri_max_xy"]
        self._xy_grid_nx = py_state["xy_grid_nx"]
        self._xy_grid_ny = py_state["xy_grid_ny"]
        self._xy_cell_w = py_state["xy_cell_w"]
        self._xy_cell_h = py_state["xy_cell_h"]
        self._xy_buckets = py_state["xy_buckets"]

    def _build_xy_grid(self) -> None:
        (
            self._xy_grid_nx,
            self._xy_grid_ny,
            self._xy_cell_w,
            self._xy_cell_h,
            self._xy_buckets,
        ) = build_python_xy_grid(self._tri_min_xy, self._tri_max_xy, self._bounds)

    @property
    def bounds(self) -> SceneBounds:
        return self._bounds

    @property
    def triangle_count(self) -> int:
        return int(self._native.triangle_count) if self._native is not None else int(self._v0.shape[0])

    @property
    def mesh(self) -> TriangleMeshData:
        return self._mesh

    def iter_triangle_bvhs(self) -> tuple["TriangleBVH", ...]:
        """Yield non-empty underlying ``TriangleBVH`` leaves (API parity with ``CompositeBVH``)."""
        return (self,) if self.triangle_count > 0 else ()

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
            source_id=SurfaceHit.normalize_side_id(sid),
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
        if self._native is not None:
            raw = self._native.sample_layers_at_single(float(x), float(y), bool(include_water), float(min_upward_nz))
            return tuple(h for h in (hit_tuple_to_surface_hit(r) for r in raw) if h is not None)
        return python_bvh_sample_layers_at(
            self, x, y, include_water=include_water, min_upward_nz=min_upward_nz
        )

    def sample_ground(self, x: float, y: float, *, ref_z: float | None = None) -> SurfaceHit | None:
        """Return the active ground hit at ``(x, y)`` (supports multi-level via ``ref_z``)."""
        if self._native is not None:
            raw = self._native.sample_ground_single(
                float(x), float(y), float(ref_z) if ref_z is not None else None, False, 0.05
            )
            return hit_tuple_to_surface_hit(raw)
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
        """Early-exit occlusion test against the BVH."""
        if self._native is not None:
            return native_any_hit_single(
                self._native, origin, direction, max_dist,
                min_dist=min_dist, ignore_water=ignore_water, max_z=max_z,
                skip_source_ids=skip_source_ids, allow_source_ids=allow_source_ids,
            )
        return self.raycast(
            origin, direction, max_dist, min_dist=min_dist, ignore_water=ignore_water,
            max_z=max_z, skip_source_ids=skip_source_ids, allow_source_ids=allow_source_ids,
        ) is not None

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
        """Double-sided 3D raycast against the BVH; returns closest hit in ``[min_dist, max_dist]``."""
        if self._native is not None:
            return native_raycast_single(
                self._native, origin, direction, max_dist,
                min_dist=min_dist, ignore_water=ignore_water, max_z=max_z,
                skip_source_ids=skip_source_ids, allow_source_ids=allow_source_ids,
            )
        return python_bvh_raycast(
            self, origin, direction, max_dist,
            min_dist=min_dist, ignore_water=ignore_water, max_z=max_z,
            skip_source_ids=skip_source_ids, allow_source_ids=allow_source_ids,
        )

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
        if self._native is not None:
            return tuple(
                self._native.query_aabb_obstructions_single(
                    float(min_x), float(min_y), float(min_z), float(max_x), float(max_y), float(max_z),
                    float(ground_z), float(ground_gx), float(ground_gy), float(origin_x), float(origin_y),
                    float(ground_lift_hu), float(min_floor_normal_z), float(water_z_floor_margin_hu),
                )
            )
        return python_bvh_query_aabb_obstructions(
            self,
            min_x, min_y, min_z, max_x, max_y, max_z,
            ground_z=ground_z, ground_gx=ground_gx, ground_gy=ground_gy,
            origin_x=origin_x, origin_y=origin_y, ground_lift_hu=ground_lift_hu,
            min_floor_normal_z=min_floor_normal_z, water_z_floor_margin_hu=water_z_floor_margin_hu,
        )

    def derive_primary_heightfield(
        self,
        bounds: SceneBounds | None = None,
        *,
        grid_width: int = 257,
        grid_height: int = 257,
    ) -> HeightField:
        """Project upward-facing solid/displacement triangles onto a 2D ``HeightField``."""
        from .bvh_composite import fill_heightfield_voids

        b = self._bounds if bounds is None else bounds
        gw, gh = max(2, int(grid_width)), max(2, int(grid_height))
        if self.triangle_count == 0:
            z_grid = np.full((gh, gw), b.min_z, dtype=np.float64)
        else:
            z_grid = fill_heightfield_voids(
                rasterize_triangle_bvh_to_z_grid(self, b, grid_width=gw, grid_height=gh),
                min_z=b.min_z,
            )
        return HeightField(
            z_grid, world_width_hu=b.width_hu, world_height_hu=b.height_hu,
            origin_x_hu=b.center_x, origin_y_hu=b.center_y,
        )


__all__ = ["TriangleBVH"]
