"""High-precision Source BSP brush, UV-axis, face-index & spatial-grouping geometry helpers.

Pure ``source``-layer geometry primitives used by :mod:`source.vmf_scene.bsp_lumps` and
:mod:`source.vmf_scene.bsp_decompiler`:
- Exact 64-bit half-space plane clipping to reconstruct brush face polygons from
  ``LUMP_BRUSHES`` / ``LUMP_BRUSHSIDES`` / ``LUMP_PLANES`` (skipping VBSP collision bevels
  and zero-area tangent planes).
- Maximum-area clockwise 3-point plane selection with plane-error-guarded integer snapping.
- Exact ``TexInfo`` → Hammer ``UVAxis`` + ``lightmapscale`` inversion (with brush-entity
  ``origin`` shift compensation).
- Plane-bucketed ``BrushSide`` ↔ ``LUMP_FACES`` spatial index for ``info_overlay``
  side-ID resolution and ``smoothing_groups`` recovery.
- Extruded convex polygon brush fallback for zero-brush bmodels / portals / occluders.
- Grid-hashed touching-AABB union-find grouping for clean ``func_detail`` entities.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from srctools import Vec
from srctools.bsp import Brush, BrushSide, Face, TexInfo, VisLeaf, VisTree
from srctools.vmf import Side, Solid, UVAxis, VMF

_PLANE_CLIP_RADIUS = 65536.0
_PLANE_EPS = 1e-3
_SNAP_TOLERANCE_HU = 0.005
_SNAP_MAX_NORMAL_ERR = 1e-6
_SNAP_MAX_DIST_ERR = 0.01
_DEFAULT_EXTRUDE_DEPTH_HU = 4.0


@dataclass(frozen=True)
class ReconstructedBrushFace:
    """One non-bevel ``BrushSide`` with its reconstructed world-space polygon & plane triplet."""

    brush_side: BrushSide
    normal_out: np.ndarray  # float64 (3,) unit outward normal
    dist_world: float  # dot(normal_out, p) = dist_world in world coordinates
    poly_cw: np.ndarray | None  # float64 (K, 3) clockwise when viewed from +normal_out
    plane_triplet_cw: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    bmin: tuple[float, float, float] | None
    bmax: tuple[float, float, float] | None
    centroid: tuple[float, float, float] | None


@dataclass(frozen=True)
class ReconstructedBrush:
    """Complete reconstructed convex brush geometry in world space."""

    brush: Brush
    faces: tuple[ReconstructedBrushFace, ...]
    bmin: tuple[float, float, float]
    bmax: tuple[float, float, float]


@dataclass(frozen=True)
class _IndexedBspFace:
    """Lightweight cached spatial summary of one ``LUMP_FACES`` entry for fast BrushSide matching."""

    face_index: int
    face: Face
    normal_out: np.ndarray
    dist: float
    centroid: np.ndarray
    bmin: np.ndarray
    bmax: np.ndarray


def clean_float(val: float) -> float:
    if not math.isfinite(val) or abs(val) < 1e-6:
        return 0.0
    return float(val)


def newell_normal(pts: np.ndarray) -> np.ndarray:
    """Compute Newell polygon normal vector (magnitude = 2 * area)."""
    n_vec = np.zeros(3, dtype=np.float64)
    count = int(pts.shape[0])
    for i in range(count):
        n_vec += np.cross(pts[i], pts[(i + 1) % count])
    return n_vec


def _orthonormal_basis_for_normal(normal_out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(u, v)`` unit tangent basis such that ``u x v == +normal_out``."""
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(normal_out[2])) > 0.9:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u = np.cross(ref, normal_out)
    u_len = float(np.linalg.norm(u))
    if u_len < 1e-12:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        u = np.cross(ref, normal_out)
        u_len = float(np.linalg.norm(u))
    u /= max(u_len, 1e-12)
    v = np.cross(normal_out, u)
    v /= max(float(np.linalg.norm(v)), 1e-12)
    return u, v


def _fallback_plane_triplet_cw(
    normal_out: np.ndarray,
    dist: float,
    *,
    span: float = 64.0,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Construct a well-conditioned CW 3-point plane triplet from ``(normal_out, dist)``."""
    u, v = _orthonormal_basis_for_normal(normal_out)
    p0 = normal_out * dist
    p1 = p0 + v * span
    p2 = p0 + u * span
    return (
        (clean_float(p0[0]), clean_float(p0[1]), clean_float(p0[2])),
        (clean_float(p1[0]), clean_float(p1[1]), clean_float(p1[2])),
        (clean_float(p2[0]), clean_float(p2[1]), clean_float(p2[2])),
    )


def _maybe_snap_triplet(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    normal_out: np.ndarray,
    dist_world: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Snap near-integer plane points ONLY when doing so preserves exact plane normal & distance."""
    pts = [p0.copy(), p1.copy(), p2.copy()]
    snapped = []
    any_changed = False
    for pt in pts:
        cand = pt.copy()
        for axis in range(3):
            nearest = round(float(cand[axis]))
            if abs(float(cand[axis]) - nearest) <= _SNAP_TOLERANCE_HU:
                cand[axis] = float(nearest)
                any_changed = True
        snapped.append(cand)
    if any_changed:
        s0, s1, s2 = snapped
        cross_in = np.cross(s1 - s0, s2 - s0)
        clen = float(np.linalg.norm(cross_in))
        if clen > 1e-6:
            s_norm_out = -cross_in / clen
            s_dist = float(np.dot(s_norm_out, s0))
            if (
                float(np.dot(s_norm_out, normal_out)) >= 1.0 - _SNAP_MAX_NORMAL_ERR
                and abs(s_dist - dist_world) <= _SNAP_MAX_DIST_ERR
            ):
                pts = snapped
    return (
        (clean_float(pts[0][0]), clean_float(pts[0][1]), clean_float(pts[0][2])),
        (clean_float(pts[1][0]), clean_float(pts[1][1]), clean_float(pts[1][2])),
        (clean_float(pts[2][0]), clean_float(pts[2][1]), clean_float(pts[2][2])),
    )


def best_plane_triplet_cw(
    poly_cw: np.ndarray,
    normal_out: np.ndarray,
    dist_world: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Select the maximum-area clockwise 3-point triplet from a reconstructed convex polygon."""
    n_pts = int(poly_cw.shape[0])
    if n_pts < 3:
        return _fallback_plane_triplet_cw(normal_out, dist_world)

    best_area_sq = -1.0
    best_idx = (0, 1, 2)
    indices = list(range(n_pts)) if n_pts <= 16 else list(range(0, n_pts, max(1, n_pts // 12)))[:12]
    m = len(indices)
    for a_i in range(m - 2):
        ia = indices[a_i]
        pa = poly_cw[ia]
        for b_i in range(a_i + 1, m - 1):
            ib = indices[b_i]
            e1 = poly_cw[ib] - pa
            for c_i in range(b_i + 1, m):
                ic = indices[c_i]
                cross = np.cross(e1, poly_cw[ic] - pa)
                area_sq = float(np.dot(cross, cross))
                if area_sq > best_area_sq:
                    best_area_sq = area_sq
                    best_idx = (ia, ib, ic)

    if best_area_sq < 1e-6:
        return _fallback_plane_triplet_cw(normal_out, dist_world)

    p0, p1, p2 = poly_cw[best_idx[0]], poly_cw[best_idx[1]], poly_cw[best_idx[2]]
    if float(np.dot(np.cross(p1 - p0, p2 - p0), normal_out)) > 0.0:
        p1, p2 = p2, p1
    return _maybe_snap_triplet(p0, p1, p2, normal_out, dist_world)


def _clip_polygon_halfspace(
    poly: list[np.ndarray],
    normal_out: np.ndarray,
    dist: float,
    eps: float = _PLANE_EPS,
) -> list[np.ndarray]:
    """Sutherland–Hodgman clip ``poly`` to keep ``dot(normal_out, x) <= dist``."""
    n = len(poly)
    if n < 3:
        return []
    out: list[np.ndarray] = []
    dists = [float(np.dot(normal_out, p)) - dist for p in poly]
    for i in range(n):
        cur_p, nxt_p = poly[i], poly[(i + 1) % n]
        cur_d, nxt_d = dists[i], dists[(i + 1) % n]
        cur_in, nxt_in = cur_d <= eps, nxt_d <= eps
        if cur_in:
            out.append(cur_p)
            if not nxt_in and abs(cur_d - nxt_d) > 1e-12:
                out.append(cur_p + (cur_d / (cur_d - nxt_d)) * (nxt_p - cur_p))
        elif nxt_in and abs(cur_d - nxt_d) > 1e-12:
            out.append(cur_p + (cur_d / (cur_d - nxt_d)) * (nxt_p - cur_p))
    if len(out) < 3:
        return []
    cleaned: list[np.ndarray] = [out[0]]
    for pt in out[1:]:
        if float(np.linalg.norm(pt - cleaned[-1])) > 1e-4:
            cleaned.append(pt)
    if len(cleaned) >= 2 and float(np.linalg.norm(cleaned[0] - cleaned[-1])) <= 1e-4:
        cleaned.pop()
    return cleaned if len(cleaned) >= 3 else []


def collect_bmodel_brushes(root: VisTree | VisLeaf | None) -> list[Brush]:
    """Collect unique ``Brush`` objects referenced by all ``VisLeaf`` descendants of *root*."""
    if root is None:
        return []
    seen: dict[int, Brush] = {}
    stack: list[VisTree | VisLeaf] = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, VisLeaf):
            for br in node.brushes:
                bid = id(br)
                if bid not in seen:
                    seen[bid] = br
        elif isinstance(node, VisTree):
            if node.child_pos is not None:
                stack.append(node.child_pos)
            if node.child_neg is not None:
                stack.append(node.child_neg)
    return list(seen.values())


def reconstruct_brush(
    brush: Brush,
    *,
    origin_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> ReconstructedBrush | None:
    """Reconstruct non-bevel face polygons and high-precision plane triplets for one BSP brush."""
    offset = np.asarray(origin_offset, dtype=np.float64)
    planes: list[tuple[BrushSide, np.ndarray, float]] = []
    for side in brush.sides:
        if side.is_bevel_plane:
            continue
        pn = side.plane.normal
        n_out = np.array([float(pn.x), float(pn.y), float(pn.z)], dtype=np.float64)
        n_len = float(np.linalg.norm(n_out))
        if not math.isfinite(n_len) or n_len < 1e-7:
            continue
        n_out /= n_len
        d_raw = float(side.plane.dist)
        if not math.isfinite(d_raw):
            continue
        d_world = d_raw + float(np.dot(n_out, offset))
        if any(float(np.dot(pn_prev, n_out)) > 0.999995 and abs(pd_prev - d_world) < 0.01 for _, pn_prev, pd_prev in planes):
            continue
        planes.append((side, n_out, d_world))

    if len(planes) < 4:
        return None

    reconstructed_faces: list[ReconstructedBrushFace] = []
    all_pts: list[np.ndarray] = []

    for i, (side, n_out, d_world) in enumerate(planes):
        u, v = _orthonormal_basis_for_normal(n_out)
        p0 = n_out * d_world
        poly: list[np.ndarray] = [
            p0 - u * _PLANE_CLIP_RADIUS - v * _PLANE_CLIP_RADIUS,
            p0 - u * _PLANE_CLIP_RADIUS + v * _PLANE_CLIP_RADIUS,
            p0 + u * _PLANE_CLIP_RADIUS + v * _PLANE_CLIP_RADIUS,
            p0 + u * _PLANE_CLIP_RADIUS - v * _PLANE_CLIP_RADIUS,
        ]
        for j, (_other_side, on_out, od_world) in enumerate(planes):
            if i == j:
                continue
            poly = _clip_polygon_halfspace(poly, on_out, od_world)
            if not poly:
                break

        if len(poly) >= 3:
            arr = np.asarray(poly, dtype=np.float64)
            n_poly = newell_normal(arr)
            if float(np.linalg.norm(n_poly)) < 1e-3:
                continue
            if float(np.dot(n_poly, n_out)) > 0.0:
                arr = arr[::-1].copy()
            triplet = best_plane_triplet_cw(arr, n_out, d_world)
            bmin_v, bmax_v, ctr_v = arr.min(axis=0), arr.max(axis=0), arr.mean(axis=0)
            all_pts.append(arr)
            reconstructed_faces.append(
                ReconstructedBrushFace(
                    brush_side=side,
                    normal_out=n_out,
                    dist_world=d_world,
                    poly_cw=arr,
                    plane_triplet_cw=triplet,
                    bmin=(float(bmin_v[0]), float(bmin_v[1]), float(bmin_v[2])),
                    bmax=(float(bmax_v[0]), float(bmax_v[1]), float(bmax_v[2])),
                    centroid=(float(ctr_v[0]), float(ctr_v[1]), float(ctr_v[2])),
                )
            )

    if len(reconstructed_faces) < 4:
        if not all_pts:
            return None
        fallback_faces = [
            ReconstructedBrushFace(
                brush_side=side,
                normal_out=n_out,
                dist_world=d_world,
                poly_cw=None,
                plane_triplet_cw=_fallback_plane_triplet_cw(n_out, d_world),
                bmin=None,
                bmax=None,
                centroid=None,
            )
            for side, n_out, d_world in planes
        ]
        stacked = np.vstack(all_pts)
        bmin_all, bmax_all = stacked.min(axis=0), stacked.max(axis=0)
        return ReconstructedBrush(
            brush=brush,
            faces=tuple(fallback_faces),
            bmin=(float(bmin_all[0]), float(bmin_all[1]), float(bmin_all[2])),
            bmax=(float(bmax_all[0]), float(bmax_all[1]), float(bmax_all[2])),
        )

    stacked = np.vstack(all_pts)
    bmin_all, bmax_all = stacked.min(axis=0), stacked.max(axis=0)
    return ReconstructedBrush(
        brush=brush,
        faces=tuple(reconstructed_faces),
        bmin=(float(bmin_all[0]), float(bmin_all[1]), float(bmin_all[2])),
        bmax=(float(bmax_all[0]), float(bmax_all[1]), float(bmax_all[2])),
    )


def default_uv_axes_for_normal(normal_out: np.ndarray) -> tuple[UVAxis, UVAxis]:
    """Return Hammer-style world-aligned fallback ``(uaxis, vaxis)`` for a face normal."""
    ax, ay, az = abs(float(normal_out[0])), abs(float(normal_out[1])), abs(float(normal_out[2]))
    if az >= ax and az >= ay:
        return UVAxis(1.0, 0.0, 0.0, 0.0, 0.25), UVAxis(0.0, -1.0, 0.0, 0.0, 0.25)
    if ax >= ay:
        return UVAxis(0.0, 1.0, 0.0, 0.0, 0.25), UVAxis(0.0, 0.0, -1.0, 0.0, 0.25)
    return UVAxis(1.0, 0.0, 0.0, 0.0, 0.25), UVAxis(0.0, 0.0, -1.0, 0.0, 0.25)


def texinfo_to_vmf_axes(
    texinfo: TexInfo | None,
    normal_out: np.ndarray,
    *,
    origin_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[UVAxis, UVAxis, int]:
    """Convert BSP ``TexInfo`` to Hammer ``(uaxis, vaxis, lightmap_scale)``."""
    u_def, v_def = default_uv_axes_for_normal(normal_out)
    if texinfo is None:
        return u_def, v_def, 16

    offset = np.asarray(origin_offset, dtype=np.float64)

    def _axis(vec: Vec, shift: float, fallback: UVAxis) -> UVAxis:
        arr = np.array([float(vec.x), float(vec.y), float(vec.z)], dtype=np.float64)
        length = float(np.linalg.norm(arr))
        if not math.isfinite(length) or length <= 1e-8:
            return fallback
        u_dir = arr / length
        u_shift = float(shift) - float(np.dot(offset, arr))
        if not math.isfinite(u_shift):
            u_shift = 0.0
        return UVAxis(
            clean_float(u_dir[0]),
            clean_float(u_dir[1]),
            clean_float(u_dir[2]),
            clean_float(u_shift),
            clean_float(1.0 / length),
        )

    uaxis = _axis(texinfo.s_off, float(texinfo.s_shift), u_def)
    vaxis = _axis(texinfo.t_off, float(texinfo.t_shift), v_def)

    ls_len = math.sqrt(
        float(texinfo.lightmap_s_off.x) ** 2
        + float(texinfo.lightmap_s_off.y) ** 2
        + float(texinfo.lightmap_s_off.z) ** 2
    )
    lt_len = math.sqrt(
        float(texinfo.lightmap_t_off.x) ** 2
        + float(texinfo.lightmap_t_off.y) ** 2
        + float(texinfo.lightmap_t_off.z) ** 2
    )
    avg_lm = 0.5 * (ls_len + lt_len) if (ls_len > 1e-6 and lt_len > 1e-6) else max(ls_len, lt_len)
    lm_scale = max(1, min(1024, int(round(1.0 / avg_lm)))) if (math.isfinite(avg_lm) and avg_lm > 1e-6) else 16
    return uaxis, vaxis, lm_scale


class BspFaceSpatialIndex:
    """Plane-bucketed index over ``LUMP_FACES`` for O(1)-amortized ``BrushSide`` matching."""

    def __init__(self, faces: Sequence[Face]) -> None:
        self._buckets: dict[tuple[int, int, int, int], list[_IndexedBspFace]] = defaultdict(list)
        for idx, face in enumerate(faces):
            if getattr(face, "_dispinfo_ind", -1) >= 0 or len(face.edges) < 3:
                continue
            pn = face.plane.normal
            n_out = np.array([float(pn.x), float(pn.y), float(pn.z)], dtype=np.float64)
            n_len = float(np.linalg.norm(n_out))
            if not math.isfinite(n_len) or n_len < 1e-7:
                continue
            n_out /= n_len
            pts = np.array([[float(e.a.x), float(e.a.y), float(e.a.z)] for e in face.edges], dtype=np.float64)
            if not np.all(np.isfinite(pts)):
                continue
            dist = float(np.dot(n_out, pts[0]))
            self._buckets[self._bucket_key(n_out, dist)].append(
                _IndexedBspFace(idx, face, n_out, dist, pts.mean(axis=0), pts.min(axis=0), pts.max(axis=0))
            )

    @staticmethod
    def _bucket_key(n_out: np.ndarray, dist: float) -> tuple[int, int, int, int]:
        return (
            int(round(float(n_out[0]) * 50.0)),
            int(round(float(n_out[1]) * 50.0)),
            int(round(float(n_out[2]) * 50.0)),
            int(round(dist / 2.0)),
        )

    def match_brush_face(
        self,
        face_rec: ReconstructedBrushFace,
        *,
        origin_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> list[tuple[int, Face]]:
        if face_rec.bmin is None or face_rec.bmax is None:
            return []
        offset = np.asarray(origin_offset, dtype=np.float64)
        n_out = face_rec.normal_out
        local_dist = face_rec.dist_world - float(np.dot(n_out, offset))
        local_bmin = np.asarray(face_rec.bmin, dtype=np.float64) - offset
        local_bmax = np.asarray(face_rec.bmax, dtype=np.float64) - offset

        kx, ky, kz, kd = self._bucket_key(n_out, local_dist)
        pad = 2.0
        matches: list[tuple[int, Face]] = []
        for dd in (-1, 0, 1):
            for cand in self._buckets.get((kx, ky, kz, kd + dd), ()):
                if float(np.dot(cand.normal_out, n_out)) < 0.999 or abs(cand.dist - local_dist) > 0.75:
                    continue
                c = cand.centroid
                if (
                    local_bmin[0] - pad <= c[0] <= local_bmax[0] + pad
                    and local_bmin[1] - pad <= c[1] <= local_bmax[1] + pad
                    and local_bmin[2] - pad <= c[2] <= local_bmax[2] + pad
                ):
                    matches.append((cand.face_index, cand.face))
        return matches


def build_extruded_polygon_solid(
    vmf: VMF,
    poly_cw: np.ndarray,
    normal_out: np.ndarray,
    *,
    front_material: str,
    back_material: str = "TOOLS/TOOLSNODRAW",
    uaxis: UVAxis | None = None,
    vaxis: UVAxis | None = None,
    lightmap: int = 16,
    smoothing: int = 0,
    depth_hu: float = _DEFAULT_EXTRUDE_DEPTH_HU,
) -> tuple[Solid, Side] | None:
    """Extrude a convex CW polygon inward along ``-normal_out`` into a valid closed brush solid."""
    n_pts = int(poly_cw.shape[0])
    if n_pts < 3:
        return None
    n_len = float(np.linalg.norm(normal_out))
    if not math.isfinite(n_len) or n_len < 1e-7:
        return None
    n_out = normal_out / n_len
    pts = poly_cw.copy()
    if float(np.dot(newell_normal(pts), n_out)) > 0.0:
        pts = pts[::-1].copy()

    if uaxis is None or vaxis is None:
        uaxis, vaxis = default_uv_axes_for_normal(n_out)

    front_triplet = best_plane_triplet_cw(pts, n_out, float(np.dot(n_out, pts[0])))
    front_side = Side(
        vmf,
        [Vec(p[0], p[1], p[2]) for p in front_triplet],
        lightmap=lightmap,
        smoothing=smoothing,
        mat=front_material,
        uaxis=uaxis,
        vaxis=vaxis,
    )
    sides: list[Side] = [front_side]
    back_pts = pts - (n_out * float(depth_hu))[None, :]
    for i in range(n_pts):
        va, vb, vc = pts[i], pts[(i + 1) % n_pts], back_pts[i]
        wall_n = np.cross(n_out, vb - va)
        wlen = float(np.linalg.norm(wall_n))
        if wlen < 1e-6:
            continue
        wall_n /= wlen
        u_w, v_w = default_uv_axes_for_normal(wall_n)
        sides.append(
            Side(
                vmf,
                [
                    Vec(clean_float(va[0]), clean_float(va[1]), clean_float(va[2])),
                    Vec(clean_float(vc[0]), clean_float(vc[1]), clean_float(vc[2])),
                    Vec(clean_float(vb[0]), clean_float(vb[1]), clean_float(vb[2])),
                ],
                mat=back_material,
                uaxis=u_w,
                vaxis=v_w,
            )
        )
    if len(sides) < 4:
        return None

    bot_triplet = best_plane_triplet_cw(back_pts[::-1], -n_out, float(np.dot(-n_out, back_pts[0])))
    u_b, v_b = default_uv_axes_for_normal(-n_out)
    sides.append(Side(vmf, [Vec(p[0], p[1], p[2]) for p in bot_triplet], mat=back_material, uaxis=u_b, vaxis=v_b))
    return Solid(vmf, sides=sides), front_side


def aabbs_overlap(
    a_min: tuple[float, float, float],
    a_max: tuple[float, float, float],
    b_min: tuple[float, float, float],
    b_max: tuple[float, float, float],
    pad: float = 2.0,
) -> bool:
    """Return True when two 3D AABBs intersect within *pad* HU."""
    return (
        a_min[0] - pad <= b_max[0]
        and a_max[0] + pad >= b_min[0]
        and a_min[1] - pad <= b_max[1]
        and a_max[1] + pad >= b_min[1]
        and a_min[2] - pad <= b_max[2]
        and a_max[2] + pad >= b_min[2]
    )


def group_touching_brushes(
    brushes: Sequence[ReconstructedBrush],
    *,
    tolerance_hu: float = 1.0,
    max_group_size: int = 64,
) -> list[list[ReconstructedBrush]]:
    """Group spatially touching/overlapping detail brushes using grid-hashed union-find."""
    n = len(brushes)
    if n <= 1:
        return [[b] for b in brushes]

    cell_size = 256.0
    grid: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for idx, br in enumerate(brushes):
        x0 = int(math.floor((br.bmin[0] - tolerance_hu) / cell_size))
        x1 = int(math.floor((br.bmax[0] + tolerance_hu) / cell_size))
        y0 = int(math.floor((br.bmin[1] - tolerance_hu) / cell_size))
        y1 = int(math.floor((br.bmax[1] + tolerance_hu) / cell_size))
        z0 = int(math.floor((br.bmin[2] - tolerance_hu) / cell_size))
        z1 = int(math.floor((br.bmax[2] + tolerance_hu) / cell_size))
        if (x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) > 128:
            continue
        for cx in range(x0, x1 + 1):
            for cy in range(y0, y1 + 1):
                for cz in range(z0, z1 + 1):
                    grid[(cx, cy, cz)].append(idx)

    parent = list(range(n))
    comp_size = [1] * n

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for cell_members in grid.values():
        limit = min(len(cell_members), 48)
        for i_pos in range(limit):
            ia = cell_members[i_pos]
            ba = brushes[ia]
            for j_pos in range(i_pos + 1, limit):
                ib = cell_members[j_pos]
                ra, rb = _find(ia), _find(ib)
                if ra == rb or comp_size[ra] + comp_size[rb] > max_group_size:
                    continue
                if aabbs_overlap(ba.bmin, ba.bmax, brushes[ib].bmin, brushes[ib].bmax, pad=tolerance_hu):
                    if ra < rb:
                        parent[rb] = ra
                        comp_size[ra] += comp_size[rb]
                    else:
                        parent[ra] = rb
                        comp_size[rb] += comp_size[ra]

    groups_by_root: dict[int, list[ReconstructedBrush]] = defaultdict(list)
    for idx, br in enumerate(brushes):
        groups_by_root[_find(idx)].append(br)
    return [groups_by_root[root] for root in sorted(groups_by_root.keys())]


__all__ = [
    "BspFaceSpatialIndex",
    "ReconstructedBrush",
    "ReconstructedBrushFace",
    "aabbs_overlap",
    "best_plane_triplet_cw",
    "build_extruded_polygon_solid",
    "clean_float",
    "collect_bmodel_brushes",
    "default_uv_axes_for_normal",
    "group_touching_brushes",
    "newell_normal",
    "reconstruct_brush",
    "texinfo_to_vmf_axes",
]
