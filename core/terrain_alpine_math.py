"""Pure-core NumPy math kernels for VMF-displacement alpine tectonics, erosion & curvature (Etappe 7B).

Shared by :mod:`core.terrain_alpine_ops` and :mod:`core.spline_overlay_ribbon` (Stage 7C).
Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np

from .block_zones import SOURCE_SAFE_COORD_LIMIT_HU
from .build_recipes_geom import _polygon_outside_distance_vec
from .scene.overlay import VmfOverlayDocument
from .scene.vmf_displacements import VmfDisplacementEngine
from .symmetry_transform import SymmetryTransformMode, transform_polygon_xy
from .terrain.alpine_geology import build_talus_aprons, carve_alpine_couloirs
from .terrain.grade_ramp import _quintic_fade
from .terrain.noise import smooth_value_noise_at
from .terrain_corridor_ops import _polyline_coords_vec, _validate_xy


def signed_polyline_coords(
    px: np.ndarray, py: np.ndarray, poly_xy: np.ndarray, poly_s: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(s_along, signed_lateral_hu, dist_beyond_ends_hu)`` along polyline *poly_xy*."""
    n_pts, total_len = int(poly_xy.shape[0]), float(poly_s[-1])
    best_d2 = np.full(px.shape, np.inf, dtype=np.float64)
    best_s = np.zeros(px.shape, dtype=np.float64)
    best_lat = np.full(px.shape, np.inf, dtype=np.float64)
    for i in range(n_pts - 1):
        ax, ay = float(poly_xy[i, 0]), float(poly_xy[i, 1])
        bx, by = float(poly_xy[i + 1, 0]), float(poly_xy[i + 1, 1])
        seg_len = float(poly_s[i + 1] - poly_s[i])
        if seg_len <= 1e-6:
            continue
        ux, uy = (bx - ax) / seg_len, (by - ay) / seg_len
        rx, ry = px - ax, py - ay
        proj = rx * ux + ry * uy
        clamped = np.clip(proj, 0.0, seg_len)
        d2 = (px - (ax + clamped * ux)) ** 2 + (py - (ay + clamped * uy)) ** 2
        closer = d2 < best_d2
        if np.any(closer):
            best_d2 = np.where(closer, d2, best_d2)
            slat = -rx * uy + ry * ux
            s_cand = float(poly_s[i]) + clamped
            if i == 0:
                s_cand = np.where(proj < 0.0, proj, clamped)
            elif i == n_pts - 2:
                s_cand = np.where(proj > seg_len, float(poly_s[i]) + proj, float(poly_s[i]) + clamped)
            best_s = np.where(closer, s_cand, best_s)
            best_lat = np.where(closer, slat, best_lat)
    d_beyond = np.where(best_s < 0.0, -best_s, np.where(best_s > total_len, best_s - total_len, 0.0))
    return best_s, best_lat, d_beyond


def parse_polygon_list(
    raw: Any, idx: int, op: str, fail_fn: Callable[[int, str, str, str], Exception]
) -> list[list[tuple[float, float]]]:
    """Parse an optional list of 2D ``[x, y]`` polygons with Source bounds validation."""
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[list[tuple[float, float]]] = []
    for poly_raw in raw:
        if isinstance(poly_raw, (list, tuple)) and len(poly_raw) >= 3:
            out.append([_validate_xy(p[0], p[1], idx, op, fail_fn) for p in poly_raw])
    return out


def build_protection_mask(
    px: np.ndarray,
    py: np.ndarray,
    doc: VmfOverlayDocument,
    *,
    exclude_polygons: Sequence[Sequence[tuple[float, float]]] = (),
    protect_structures_radius_hu: float = 0.0,
    protect_falloff_hu: float = 192.0,
    sym_mode: SymmetryTransformMode = "none",
    protect_routes: bool = True,
) -> np.ndarray:
    """Return ``allow`` mask in ``[0, 1]`` (``0`` inside protected polygons, structures & roads)."""
    allow = np.ones(px.shape, dtype=np.float64)
    fall = max(32.0, float(protect_falloff_hu))
    all_excl = list(exclude_polygons)
    if sym_mode != "none":
        all_excl.extend(transform_polygon_xy(p, sym_mode) for p in exclude_polygons)
    for poly in all_excl:
        d = _polygon_outside_distance_vec(px, py, poly)
        allow = np.minimum(allow, np.where(d <= 0.0, 0.0, _quintic_fade(np.clip(d / fall, 0.0, 1.0))))

    rad = max(0.0, float(protect_structures_radius_hu))
    if rad > 1.0:
        for br in doc.convex_brushes:
            if str(getattr(br, "group_id", "") or "").strip().lower() == "skybox_3d":
                continue
            b0, b1 = br.bounds_min, br.bounds_max
            d = np.hypot(np.maximum(np.maximum(b0[0] - px, px - b1[0]), 0.0), np.maximum(np.maximum(b0[1] - py, py - b1[1]), 0.0))
            allow = np.minimum(allow, np.where(d <= rad, 0.0, _quintic_fade(np.clip((d - rad) / fall, 0.0, 1.0))))
        for mp in doc.mprefab_instances():
            ox, oy = float(mp.origin[0]), float(mp.origin[1])
            sc = max(0.25, float(mp.scale))
            hx = 0.5 * (float(mp.bounds_max_hu[0]) - float(mp.bounds_min_hu[0])) * sc + rad
            hy = 0.5 * (float(mp.bounds_max_hu[1]) - float(mp.bounds_min_hu[1])) * sc + rad
            d = np.hypot(np.maximum(np.abs(px - ox) - hx, 0.0), np.maximum(np.abs(py - oy) - hy, 0.0))
            allow = np.minimum(allow, np.where(d <= 0.0, 0.0, _quintic_fade(np.clip(d / fall, 0.0, 1.0))))

    if protect_routes and doc.routes:
        for rt in doc.routes:
            if len(rt.points) < 2:
                continue
            rxy = np.asarray(rt.points, dtype=np.float64)
            seg = np.hypot(np.diff(rxy[:, 0]), np.diff(rxy[:, 1]))
            rs = np.concatenate(([0.0], np.cumsum(seg)))
            _, d_l, d_b = _polyline_coords_vec(px, py, rxy, rs)
            d_rt = np.hypot(np.maximum(d_l - 0.5 * float(rt.width_hu), 0.0), d_b)
            allow = np.minimum(allow, np.where(d_rt <= 0.0, 0.0, _quintic_fade(np.clip(d_rt / fall, 0.0, 1.0))))
    return np.clip(allow, 0.0, 1.0)


def eval_ridged_multifractal_world(
    wx: np.ndarray, wy: np.ndarray, *, seed: int, sharpness: float, warp_amp_hu: float
) -> np.ndarray:
    """Evaluate continuous 4-octave domain-warped ridged multifractal in ``[0, 1]`` at world XY."""
    span = float(SOURCE_SAFE_COORD_LIMIT_HU) * 2.0
    o0 = -float(SOURCE_SAFE_COORD_LIMIT_HU)
    wx1 = smooth_value_noise_at(wx, wy, seed=seed, stream=811, wavelength_hu=3200.0, origin_x=o0, origin_y=o0, span_x=span, span_y=span) - 0.5
    wy1 = smooth_value_noise_at(wx, wy, seed=seed, stream=813, wavelength_hu=3200.0, origin_x=o0, origin_y=o0, span_x=span, span_y=span) - 0.5
    wx2 = smooth_value_noise_at(wx, wy, seed=seed, stream=815, wavelength_hu=1150.0, origin_x=o0, origin_y=o0, span_x=span, span_y=span) - 0.5
    wy2 = smooth_value_noise_at(wx, wy, seed=seed, stream=817, wavelength_hu=1150.0, origin_x=o0, origin_y=o0, span_x=span, span_y=span) - 0.5
    qx = wx + (0.68 * wx1 + 0.32 * wx2) * float(warp_amp_hu)
    qy = wy + (0.68 * wy1 + 0.32 * wy2) * float(warp_amp_hu)

    octaves = ((2200.0, 0.44), (1050.0, 0.28), (520.0, 0.18), (260.0, 0.10))
    total = np.zeros(wx.shape, dtype=np.float64)
    cascade = np.ones(wx.shape, dtype=np.float64)
    sh = max(1.0, min(5.0, float(sharpness)))
    for k, (wl, amp) in enumerate(octaves):
        raw = smooth_value_noise_at(qx, qy, seed=seed, stream=829 + k * 17, wavelength_hu=wl, origin_x=o0, origin_y=o0, span_x=span, span_y=span)
        ridge = np.power(np.clip(1.0 - np.abs(2.0 * raw - 1.0), 0.0, 1.0), sh)
        sig = ridge * cascade
        total += amp * sig
        cascade = np.clip(0.32 + 1.50 * sig, 0.32, 1.15)
    return np.clip(total, 0.0, 1.0)


def apply_local_grid_erosion(
    px: np.ndarray,
    py: np.ndarray,
    z_disp: np.ndarray,
    mask_disp: np.ndarray,
    *,
    couloir_depth_hu: float,
    couloir_steps: int,
    talus_angle_deg: float,
    talus_iterations: int,
    talus_rate: float = 0.28,
    min_slope_deg: float = 18.0,
) -> np.ndarray:
    """Rasterize active displacement region onto a local grid, run D8 couloirs + talus, transfer delta back."""
    active = mask_disp > 1e-3
    if not np.any(active) or (couloir_depth_hu <= 0.0 and talus_iterations <= 0):
        return z_disp
    ax, ay = px[active], py[active]
    pad = 256.0
    x0, x1 = float(ax.min()) - pad, float(ax.max()) + pad
    y0, y1 = float(ay.min()) - pad, float(ay.max()) + pad
    w_hu, h_hu = max(128.0, x1 - x0), max(128.0, y1 - y0)
    cell_hu = max(64.0, min(192.0, max(w_hu, h_hu) / 96.0))
    cols = max(9, min(145, int(math.ceil(w_hu / cell_hu)) + 1))
    rows = max(9, min(145, int(math.ceil(h_hu / cell_hu)) + 1))
    in_box = (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)
    bx, by, bz, bm = px[in_box], py[in_box], z_disp[in_box], mask_disp[in_box]
    if bx.size < 4:
        return z_disp

    gx = np.clip((bx - x0) / w_hu * (cols - 1), 0.0, float(cols - 1))
    gy = np.clip((by - y0) / h_hu * (rows - 1), 0.0, float(rows - 1))
    ci, ri = np.rint(gx).astype(np.intp), np.rint(gy).astype(np.intp)
    grid_sum = np.zeros((rows, cols), dtype=np.float64)
    grid_cnt = np.zeros((rows, cols), dtype=np.float64)
    mask_sum = np.zeros((rows, cols), dtype=np.float64)
    np.add.at(grid_sum, (ri, ci), bz)
    np.add.at(grid_cnt, (ri, ci), 1.0)
    np.add.at(mask_sum, (ri, ci), bm)
    valid = grid_cnt > 0.0
    if not np.any(valid):
        return z_disp
    base_g = np.where(valid, grid_sum / np.maximum(grid_cnt, 1.0), float(np.mean(bz)))
    if not np.all(valid):
        occ = valid.astype(np.float64)
        for _ in range(6):
            p_g, p_o = np.pad(base_g, 1, mode="edge"), np.pad(occ, 1, mode="edge")
            num = p_g[:-2, 1:-1] * p_o[:-2, 1:-1] + p_g[2:, 1:-1] * p_o[2:, 1:-1] + p_g[1:-1, :-2] * p_o[1:-1, :-2] + p_g[1:-1, 2:] * p_o[1:-1, 2:]
            den = p_o[:-2, 1:-1] + p_o[2:, 1:-1] + p_o[1:-1, :-2] + p_o[1:-1, 2:]
            fill = (~valid) & (den > 1e-6)
            base_g = np.where(fill, num / np.maximum(den, 1e-6), base_g)
            occ = np.where(fill, 1.0, occ)
    m_g = np.where(valid, mask_sum / np.maximum(grid_cnt, 1.0), 0.0)
    cur_g = base_g.copy()
    if couloir_depth_hu > 0.0 and couloir_steps > 0:
        cur_g, _ = carve_alpine_couloirs(
            cur_g, w_hu, h_hu, m_g, depth_hu=couloir_depth_hu, steps=couloir_steps,
            min_slope_deg=min_slope_deg, symmetry="none",
        )
    if talus_iterations > 0:
        cur_g = build_talus_aprons(
            cur_g, w_hu, h_hu, m_g, target_angle_deg=talus_angle_deg,
            iterations=talus_iterations, rate=talus_rate, symmetry="none",
        )
    dz_grid = cur_g - base_g
    x0i = np.minimum(np.floor(gx).astype(np.intp), cols - 2)
    y0i = np.minimum(np.floor(gy).astype(np.intp), rows - 2)
    tx, ty = gx - x0i, gy - y0i
    s0 = dz_grid[y0i, x0i] * (1.0 - tx) + dz_grid[y0i, x0i + 1] * tx
    s1 = dz_grid[y0i + 1, x0i] * (1.0 - tx) + dz_grid[y0i + 1, x0i + 1] * tx
    out = z_disp.copy()
    out[in_box] += bm * (s0 * (1.0 - ty) + s1 * ty)
    return out


def compute_patch_laplacian_curvature(scratch: VmfDisplacementEngine) -> np.ndarray:
    """Compute signed multi-ring discrete Laplacian convexity (``>0`` ridge crest, ``<0`` couloir) per vertex."""
    curv = np.zeros(scratch._verts.shape[0], dtype=np.float64)
    for p in scratch._patches:
        sz, v0 = int(p.size), int(p.vertex_start)
        v1 = v0 + sz * sz
        if sz < 3 or v1 > curv.size:
            continue
        gz = scratch._verts[v0:v1, 2].astype(np.float64).reshape(sz, sz)
        p1 = np.pad(gz, 1, mode="edge")
        m1 = (p1[:-2, 1:-1] + p1[2:, 1:-1] + p1[1:-1, :-2] + p1[1:-1, 2:] + 0.5 * (p1[:-2, :-2] + p1[:-2, 2:] + p1[2:, :-2] + p1[2:, 2:])) / 6.0
        lap1 = gz - m1
        if sz >= 5:
            p2 = np.pad(gz, 2, mode="edge")
            m2 = (p2[:-4, 2:-2] + p2[4:, 2:-2] + p2[2:-2, :-4] + p2[2:-2, 4:] + p2[:-4, :-4] + p2[:-4, 4:] + p2[4:, :-4] + p2[4:, 4:]) / 8.0
            lap = 0.65 * lap1 + 0.35 * (gz - m2)
        else:
            lap = lap1
        curv[v0:v1] = lap.ravel()
    if scratch._seam_groups:
        for members, _same_mat in scratch._seam_groups:
            curv[members] = float(np.mean(curv[members]))
    return curv


def compute_welded_disp_normals(scratch: VmfDisplacementEngine) -> np.ndarray:
    """Compute seam-welded unit surface normals across all displacement patches."""
    scratch._recompute_patch_normals(set(range(len(scratch._patches))))
    nrm = scratch._normals.astype(np.float64).copy()
    if scratch._seam_groups:
        for members, _same_mat in scratch._seam_groups:
            avg = np.mean(nrm[members], axis=0)
            ln = float(np.linalg.norm(avg))
            if ln > 1e-8:
                nrm[members] = avg / ln
    return nrm


def measure_max_seam_error(scratch: VmfDisplacementEngine) -> float:
    """Return worst cross-patch Z discrepancy across all displacement seam equivalence groups."""
    if not scratch._seam_groups:
        return 0.0
    max_err = 0.0
    for members, _ in scratch._seam_groups:
        zs = scratch._verts[members, 2]
        err = float(np.max(zs) - np.min(zs))
        if err > max_err:
            max_err = err
    return max_err


__all__ = [
    "apply_local_grid_erosion",
    "build_protection_mask",
    "compute_patch_laplacian_curvature",
    "compute_welded_disp_normals",
    "eval_ridged_multifractal_world",
    "measure_max_seam_error",
    "parse_polygon_list",
    "signed_polyline_coords",
]
