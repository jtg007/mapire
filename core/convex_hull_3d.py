"""Exact deterministic ``f64`` 3D convex hull with mandatory coplanar facet merging & 3D brush collision (Etappe 3B.1).

Provides:
- :class:`BrushEditError`: structured validation error for convex brush editing & safe CSG.
- :func:`compute_convex_hull_planes_f64`: centroid-shifted polygonal Quickhull in ``f64`` that
  strictly merges coplanar triangles into single flat outward half-space planes (optional native
  fast-path via ``mapire_native.geometry.convex_hull_planes_f64``).
- :func:`resolve_convex_brushes_obstacles_xy`: exact horizontal-slab 3D collision against solid
  non-ramp :class:`ConvexBrush` obstacles for :class:`PlaytestWorld`.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .native_backend import get_native_submodule

if TYPE_CHECKING:
    from .convex_brush import ConvexBrush


class BrushEditError(ValueError):
    """Structured pure-core validation error for convex brush editing & safe CSG operations."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        clamped_value: float | None = None,
    ) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.clamped_value = clamped_value


def _dedupe_points_f64(points: np.ndarray, *, eps: float = 1e-4) -> np.ndarray:
    """Deduplicate 3D points deterministically (lexicographic sort before clustering)."""
    if points.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    order = np.lexsort((np.round(points[:, 2], 5), np.round(points[:, 1], 5), np.round(points[:, 0], 5)))
    sorted_pts = points[order]
    kept: list[np.ndarray] = []
    eps_sq = float(eps) * float(eps)
    for pt in sorted_pts:
        is_dup = False
        for prev in kept:
            d = pt - prev
            if float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) <= eps_sq:
                is_dup = True
                break
        if not is_dup:
            kept.append(pt)
    return np.ascontiguousarray(np.vstack(kept), dtype=np.float64) if kept else np.zeros((0, 3), dtype=np.float64)


def _hull_tri_plane(pts: np.ndarray, a: int, b: int, c: int, interior_pt: np.ndarray) -> tuple[np.ndarray, float] | None:
    cr = np.cross(pts[b] - pts[a], pts[c] - pts[a])
    nrm = float(np.linalg.norm(cr))
    if nrm < 1e-10:
        return None
    n = cr / nrm
    d = float(np.dot(n, pts[a]))
    if float(np.dot(n, interior_pt)) > d:
        n = -n
        d = -d
    return n, d


def _convex_hull_2d_ccw_indices(
    pts_3d: np.ndarray,
    indices: Sequence[int],
    normal_out: np.ndarray,
) -> list[int]:
    """Compute exact 2D monotone-chain CCW convex hull of coplanar 3D points (indices into *pts_3d*)."""
    uniq = sorted(set(int(i) for i in indices))
    if len(uniq) <= 3:
        if len(uniq) == 3:
            a, b, c = uniq
            if float(np.dot(np.cross(pts_3d[b] - pts_3d[a], pts_3d[c] - pts_3d[a]), normal_out)) < 0.0:
                return [a, c, b]
        return uniq

    ref = np.array([0.0, 1.0, 0.0], dtype=np.float64) if abs(normal_out[2]) > 0.9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u = np.cross(ref, normal_out)
    u /= float(np.linalg.norm(u))
    v = np.cross(normal_out, u)
    v /= float(np.linalg.norm(v))

    coords = [(float(np.dot(pts_3d[i], u)), float(np.dot(pts_3d[i], v)), i) for i in uniq]
    coords.sort(key=lambda item: (round(item[0], 6), round(item[1], 6), item[2]))

    def _cross2(o: tuple[float, float, int], a: tuple[float, float, int], b: tuple[float, float, int]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    span = max(1.0, max(xs) - min(xs), max(ys) - min(ys))
    eps_col = 1e-7 * span * span

    lower: list[tuple[float, float, int]] = []
    for p in coords:
        while len(lower) >= 2 and _cross2(lower[-2], lower[-1], p) <= eps_col:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float, int]] = []
    for p in reversed(coords):
        while len(upper) >= 2 and _cross2(upper[-2], upper[-1], p) <= eps_col:
            upper.pop()
        upper.append(p)

    hull = lower[:-1] + upper[:-1]
    return [item[2] for item in hull]


def _refit_plane_from_indices(
    pts_3d: np.ndarray,
    indices: Sequence[int],
    approx_normal: np.ndarray,
) -> tuple[np.ndarray, float] | None:
    """Refit exact ``f64`` outward plane from the maximum-area triangle among supporting indices."""
    k = len(indices)
    if k < 3:
        return None
    best_sq = -1.0
    best_cr: np.ndarray | None = None
    best_anchor = indices[0]
    for i in range(k - 2):
        vi = pts_3d[indices[i]]
        for j in range(i + 1, k - 1):
            e1 = pts_3d[indices[j]] - vi
            for m in range(j + 1, k):
                e2 = pts_3d[indices[m]] - vi
                cr = np.cross(e1, e2)
                sq = float(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2])
                if sq > best_sq:
                    best_sq = sq
                    best_cr = cr
                    best_anchor = indices[i]
    if best_cr is None or best_sq < 1e-18:
        return None
    n = best_cr / math.sqrt(best_sq)
    if float(np.dot(n, approx_normal)) < 0.0:
        n = -n
    d = float(np.dot(n, pts_3d[best_anchor]))
    return n, d


def _merge_coplanar_facets_f64(
    pts_3d: np.ndarray,
    facets: list[tuple[np.ndarray, float, list[int]]],
    interior_pt: np.ndarray,
    *,
    normal_dot_tol: float = 1.0 - 1e-6,
    dist_eps: float = 1e-4,
) -> list[tuple[np.ndarray, float, list[int]]]:
    """Merge all coplanar polygonal hull facets into single flat CCW polygons."""
    merged: list[tuple[np.ndarray, float, list[int]]] = []
    for fn, fd, fverts in facets:
        if len(fverts) < 3:
            continue
        matched_idx = -1
        for gi, (gn, gd, _gv) in enumerate(merged):
            if float(np.dot(fn, gn)) >= normal_dot_tol and abs(fd - gd) <= dist_eps:
                matched_idx = gi
                break
        if matched_idx < 0:
            merged.append((fn, fd, list(fverts)))
        else:
            gn, gd, gverts = merged[matched_idx]
            combined = list(set(gverts) | set(fverts))
            hull_loop = _convex_hull_2d_ccw_indices(pts_3d, combined, gn)
            if len(hull_loop) >= 3:
                refit = _refit_plane_from_indices(pts_3d, hull_loop, gn)
                if refit is not None:
                    rn, rd = refit
                    if float(np.dot(rn, interior_pt)) > rd:
                        rn, rd = -rn, -rd
                    merged[matched_idx] = (rn, rd, hull_loop)
                else:
                    merged[matched_idx] = (gn, gd, hull_loop)
    return merged


def compute_convex_hull_planes_f64(
    points_xyz: Sequence[Sequence[float]],
    *,
    coplanar_eps: float = 1e-5,
) -> list[tuple[np.ndarray, float]]:
    """Compute exact, minimal, coplanar-merged outward half-space planes of the 3D convex hull in ``f64``.

    Uses optional ``mapire_native.geometry.convex_hull_planes_f64`` when available and an
    algorithmically identical centroid-shifted polygonal Quickhull in pure ``f64`` Python/NumPy.
    Every returned ``(normal, dist)`` plane is strictly distinct (zero coplanar triangle splits).
    """
    raw_pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    if raw_pts.shape[0] < 4 or not np.all(np.isfinite(raw_pts)):
        raise BrushEditError("INSUFFICIENT_POINTS", "3D convex hull requires at least 4 finite 3D points.")

    pts_world = _dedupe_points_f64(raw_pts, eps=1e-4)
    if pts_world.shape[0] < 4:
        raise BrushEditError("DEGENERATE_HULL", "Fewer than 4 distinct 3D points remain after deduplication.")

    geom_native = get_native_submodule("geometry")
    if geom_native is not None and hasattr(geom_native, "convex_hull_planes_f64"):
        raw_planes = np.asarray(
            geom_native.convex_hull_planes_f64(pts_world, float(coplanar_eps)), dtype=np.float64
        ).reshape(-1, 4)
        return [(row[:3].copy(), float(row[3])) for row in raw_planes]

    centroid = pts_world.mean(axis=0)
    pts = pts_world - centroid
    scale = max(1.0, float(np.max(np.abs(pts))))

    i0 = 0
    d0 = np.sum((pts - pts[i0]) ** 2, axis=1)
    i1 = int(np.argmax(d0))
    if float(d0[i1]) < 1e-8:
        raise BrushEditError("DEGENERATE_HULL", "Points are coincident; cannot build 3D convex hull.")
    edge01 = pts[i1] - pts[i0]
    edge01_unit = edge01 / float(np.linalg.norm(edge01))
    d_line = np.linalg.norm(np.cross(pts - pts[i0], edge01_unit), axis=1)
    i2 = int(np.argmax(d_line))
    if float(d_line[i2]) < 1e-4:
        raise BrushEditError("DEGENERATE_HULL", "Points are collinear; cannot build 3D convex hull.")

    base_cr = np.cross(pts[i1] - pts[i0], pts[i2] - pts[i0])
    base_n = base_cr / float(np.linalg.norm(base_cr))
    base_d = float(np.dot(base_n, pts[i0]))
    signed_base = (pts @ base_n) - base_d
    i3 = int(np.argmax(np.abs(signed_base)))
    if abs(float(signed_base[i3])) < 1e-4:
        raise BrushEditError("DEGENERATE_HULL", "Points are coplanar; cannot build 3D convex hull.")

    interior = 0.25 * (pts[i0] + pts[i1] + pts[i2] + pts[i3])
    facets: list[tuple[np.ndarray, float, list[int]]] = []
    for tri in ([i0, i1, i2], [i0, i1, i3], [i1, i2, i3], [i2, i0, i3]):
        pl = _hull_tri_plane(pts, tri[0], tri[1], tri[2], interior)
        assert pl is not None
        fn, fd = pl
        loop = _convex_hull_2d_ccw_indices(pts, tri, fn)
        facets.append((fn, fd, loop))

    eps_hull = max(float(coplanar_eps), 1e-7 * scale)
    eps_vis = max(1e-7 * scale, 1e-8)
    normal_dot_tol = 1.0 - max(float(coplanar_eps), 1e-6)
    dist_merge_eps = max(float(coplanar_eps) * 10.0, 1e-4)

    n_pts = int(pts.shape[0])
    in_hull = {i0, i1, i2, i3}

    for _step in range(n_pts * 2):
        best_pt = -1
        best_dist = eps_hull
        for pi in range(n_pts):
            if pi in in_hull:
                continue
            p = pts[pi]
            max_s = -1e30
            for fn, fd, _fv in facets:
                s = float(np.dot(fn, p)) - fd
                if s > max_s:
                    max_s = s
            if max_s > best_dist:
                best_dist = max_s
                best_pt = pi
        if best_pt < 0:
            break

        p = pts[best_pt]
        visible_idx = [fi for fi, (fn, fd, _fv) in enumerate(facets) if float(np.dot(fn, p)) - fd > eps_vis]
        if not visible_idx:
            in_hull.add(best_pt)
            continue
        vis_set = set(visible_idx)

        vis_edges: set[tuple[int, int]] = set()
        for fi in visible_idx:
            loop = facets[fi][2]
            m = len(loop)
            for k in range(m):
                vis_edges.add((loop[k], loop[(k + 1) % m]))
        horizon = [(ea, eb) for (ea, eb) in sorted(vis_edges) if (eb, ea) not in vis_edges]

        next_facets = [f for fi, f in enumerate(facets) if fi not in vis_set]
        for ea, eb in horizon:
            pl = _hull_tri_plane(pts, ea, eb, best_pt, interior)
            if pl is None:
                continue
            fn, fd = pl
            loop = _convex_hull_2d_ccw_indices(pts, [ea, eb, best_pt], fn)
            if len(loop) >= 3:
                next_facets.append((fn, fd, loop))

        facets = _merge_coplanar_facets_f64(
            pts, next_facets, interior, normal_dot_tol=normal_dot_tol, dist_eps=dist_merge_eps
        )
        in_hull.add(best_pt)

    facets = _merge_coplanar_facets_f64(
        pts, facets, interior, normal_dot_tol=normal_dot_tol, dist_eps=dist_merge_eps
    )
    planes_world: list[tuple[np.ndarray, float]] = []
    support_tol = max(float(coplanar_eps) * 10.0, 1e-4)
    for fn, fd, _fverts in facets:
        on_plane = [i for i in range(n_pts) if abs(float(np.dot(fn, pts[i])) - fd) <= support_tol]
        if len(on_plane) >= 3:
            refit = _refit_plane_from_indices(pts_world, on_plane, fn)
            if refit is not None:
                rn, rd = refit
                max_over = float(np.max((pts_world @ rn) - rd))
                if 0.0 < max_over < 1e-3:
                    rd += max_over
                fn_w, fd_w = rn, rd
            else:
                fn_w = fn
                fd_w = fd + float(np.dot(fn, centroid))
        else:
            fn_w = fn
            fd_w = fd + float(np.dot(fn, centroid))

        if not any(
            float(np.dot(fn_w, pn)) >= normal_dot_tol and abs(fd_w - pd) <= dist_merge_eps
            for pn, pd in planes_world
        ):
            planes_world.append((fn_w, fd_w))

    planes_world.sort(
        key=lambda item: (
            round(float(item[0][2]), 5),
            round(float(item[0][0]), 5),
            round(float(item[0][1]), 5),
            round(float(item[1]), 4),
        ),
        reverse=True,
    )
    if len(planes_world) < 4:
        raise BrushEditError("DEGENERATE_HULL", f"3D convex hull produced fewer than 4 distinct planes ({len(planes_world)}).")
    return planes_world


# ======================================================================
# Exact 3D Horizontal-Slab ConvexBrush Obstacle Collision for Playtest
# ======================================================================


def _is_drivable_ramp_brush(brush: ConvexBrush) -> bool:
    """True when *brush* has a gentle sloped upward deck (<= 36 deg) meant to be driven onto."""
    cos_min = math.cos(math.radians(36.5))
    return any(cos_min <= f.normal[2] < 0.998 for f in brush.faces)


def _push_circle_out_of_convex_2d_halfspaces(
    px: float,
    py: float,
    radius: float,
    halfspaces_2d: Sequence[tuple[float, float, float]],
) -> tuple[float, float, bool]:
    max_signed = -1e30
    best_nx = 1.0
    best_ny = 0.0
    for nx, ny, d in halfspaces_2d:
        signed = (nx * px + ny * py) - (d + radius)
        if signed >= 0.0:
            return px, py, False
        if signed > max_signed:
            max_signed = signed
            best_nx = nx
            best_ny = ny
    push = -max_signed + 0.25
    return px + best_nx * push, py + best_ny * push, True


def resolve_convex_brushes_obstacles_xy(
    brushes: Sequence[ConvexBrush],
    x: float,
    y: float,
    agent_radius_hu: float,
    *,
    z: float,
    agent_height_hu: float = 128.0,
    step_height_hu: float = 36.0,
) -> tuple[float, float]:
    """Resolve horizontal collision against solid non-ramp :class:`ConvexBrush` walls within ``[z+step, z+height]``."""
    if not brushes:
        return float(x), float(y)
    px, py = float(x), float(y)
    ar = max(0.0, float(agent_radius_hu))
    z_lo = float(z) + max(4.0, float(step_height_hu))
    z_hi = float(z) + max(float(step_height_hu) + 8.0, float(agent_height_hu))

    for _pass in range(2):
        moved = False
        for br in brushes:
            if br.physics_class != "solid":
                continue
            bmin, bmax = br.bounds_min, br.bounds_max
            if bmax[2] <= z_lo + 1e-3 or bmin[2] >= z_hi - 1e-3:
                continue
            if px + ar <= bmin[0] or px - ar >= bmax[0] or py + ar <= bmin[1] or py - ar >= bmax[1]:
                continue
            if _is_drivable_ramp_brush(br):
                continue

            hs_2d: list[tuple[float, float, float]] = []
            for f in br.faces:
                nx, ny, nz = f.normal
                horiz = math.hypot(nx, ny)
                if horiz < 0.5:
                    continue
                z_eval = z_hi if nz < 0.0 else z_lo
                z_clamped = max(bmin[2], min(bmax[2], z_eval))
                d_2d = (float(f.dist) - nz * z_clamped) / horiz
                hs_2d.append((nx / horiz, ny / horiz, d_2d))
            if len(hs_2d) < 3:
                hs_2d = [
                    (1.0, 0.0, float(bmax[0])),
                    (-1.0, 0.0, -float(bmin[0])),
                    (0.0, 1.0, float(bmax[1])),
                    (0.0, -1.0, -float(bmin[1])),
                ]
            nx_p, ny_p, hit = _push_circle_out_of_convex_2d_halfspaces(px, py, ar, hs_2d)
            if hit:
                px, py = nx_p, ny_p
                moved = True
        if not moved:
            break
    return px, py


__all__ = [
    "BrushEditError",
    "compute_convex_hull_planes_f64",
    "resolve_convex_brushes_obstacles_xy",
]
