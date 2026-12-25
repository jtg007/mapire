"""Heightfield Z-grid rasterization and void-filling helpers for BVH triangle arrays.

Behavior-neutral structural extraction from ``core/scene/bvh_composite.py`` keeping
all scene BVH modules well below their 1,000-line ratchets. Pure Python + NumPy only.
"""

from __future__ import annotations

import numpy as np

from ..terrain.heightfield import HeightField
from .interfaces import SceneBounds, TriangleMeshData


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
    """Rasterize upward-facing non-water BVH triangles into a max-Z ``(gh, gw)`` float64 grid."""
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


__all__ = [
    "derive_primary_heightfield_from_arrays",
    "fill_heightfield_voids",
    "rasterize_bvh_triangles_to_z_grid",
]
