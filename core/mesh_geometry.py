"""Pure-core 3D mesh scaling, Inverse-Transpose normal math, and f64 convexity hull audit.

Serves as the shared mathematical core for Direct ``.glb`` import and true baked
non-uniform scaling (``docs/glb_import_and_true_scaling_spec.md``, Schutz 1, 3, 4).
Dispatches transparently to ``mapire_native.geometry`` via :mod:`core.native_backend`
while preserving an exact pure-Python/NumPy ``float64`` reference implementation
(``MAPIRE_BACKEND=auto|native|python``).

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from .native_backend import get_native_submodule

DEFAULT_MAX_CONVEX_HULLS: int = 32
DEFAULT_COPLANAR_TOL_HU: float = 1e-3
DEFAULT_MIN_TRI_AREA: float = 1e-6
DEFAULT_MIN_HULL_VOLUME: float = 1e-3
_DEGEN_NORM_EPS: float = 1e-12


@dataclass(frozen=True)
class ScaledMeshResult:
    """Deterministic result of non-uniform mesh scaling + Inverse-Transpose normal recomputation."""

    vertices: np.ndarray  # (V, 3) float32
    normals: np.ndarray | None  # (V, 3) float32 or None
    indices: np.ndarray | None  # (T, 3) int32 or None
    winding_flipped: bool
    degenerate_normals_repaired: int


@dataclass(frozen=True)
class ConvexHullAudit:
    """Per-submesh exact f64 convexity & VPhysics collision audit metrics."""

    hull_index: int
    vertex_count: int
    triangle_count: int
    valid_triangle_count: int
    degenerate_triangle_count: int
    signed_volume: float
    abs_volume: float
    is_zero_volume: bool
    winding_inverted: bool
    has_mixed_winding: bool
    open_boundary_edges: int
    is_closed: bool
    max_concavity_hu: float
    is_convex: bool
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]


@dataclass(frozen=True)
class CollisionHullAuditReport:
    """Aggregated VPhysics collision-hull audit across all ``COL_*`` / ``UCX_*`` submeshes."""

    hulls: tuple[ConvexHullAudit, ...]
    hull_count: int
    max_hulls: int
    exceeds_hull_limit: bool
    all_convex: bool
    valid_for_vphysics: bool
    non_convex_indices: tuple[int, ...]
    zero_volume_indices: tuple[int, ...]
    inverted_winding_indices: tuple[int, ...]
    repaired_indices: np.ndarray  # (T, 3) int32 with globally inverted hulls flipped outward


def _validate_scale_args(scale_xyz: tuple[float, float, float], gltf_to_source_hu: float) -> tuple[float, float, float, float]:
    if len(scale_xyz) != 3:
        raise ValueError(f"scale_xyz must be a 3-tuple, got {scale_xyz!r}")
    sx, sy, sz = float(scale_xyz[0]), float(scale_xyz[1]), float(scale_xyz[2])
    for label, val in (("sx", sx), ("sy", sy), ("sz", sz)):
        if not math.isfinite(val) or abs(val) < 1e-9:
            raise ValueError(f"scale_xyz.{label} must be finite and non-zero (|s| >= 1e-9), got {val!r}")
    hu = float(gltf_to_source_hu)
    if not math.isfinite(hu) or hu < 0.0:
        raise ValueError(f"gltf_to_source_hu must be finite and >= 0.0, got {hu!r}")
    return sx, sy, sz, hu


def _transform_mesh_scale_normals_python(
    verts_f32: np.ndarray,
    norms_f32: np.ndarray | None,
    idx_i32: np.ndarray | None,
    sx: float,
    sy: float,
    sz: float,
    gltf_to_source_hu: float,
) -> ScaledMeshResult:
    n_verts = int(verts_f32.shape[0])
    winding_flipped = (sx * sy * sz) < 0.0

    v64 = verts_f32.astype(np.float64, copy=False)
    out_v64 = np.empty((n_verts, 3), dtype=np.float64)
    if gltf_to_source_hu > 0.0:
        out_v64[:, 0] = v64[:, 0] * gltf_to_source_hu * sx
        out_v64[:, 1] = -v64[:, 2] * gltf_to_source_hu * sy
        out_v64[:, 2] = v64[:, 1] * gltf_to_source_hu * sz
    else:
        out_v64[:, 0] = v64[:, 0] * sx
        out_v64[:, 1] = v64[:, 1] * sy
        out_v64[:, 2] = v64[:, 2] * sz
    out_v32 = np.ascontiguousarray(out_v64, dtype=np.float32)

    out_idx: np.ndarray | None = None
    if idx_i32 is not None:
        if winding_flipped:
            out_idx = np.ascontiguousarray(idx_i32[:, [0, 2, 1]], dtype=np.int32)
        else:
            out_idx = np.ascontiguousarray(idx_i32.copy(), dtype=np.int32)

    repaired = 0
    out_n32: np.ndarray | None = None
    if norms_f32 is not None:
        n64 = norms_f32.astype(np.float64, copy=False)
        inv_sx, inv_sy, inv_sz = 1.0 / sx, 1.0 / sy, 1.0 / sz
        tn = np.empty((n_verts, 3), dtype=np.float64)
        if gltf_to_source_hu > 0.0:
            tn[:, 0] = n64[:, 0] * inv_sx
            tn[:, 1] = -n64[:, 2] * inv_sy
            tn[:, 2] = n64[:, 1] * inv_sz
        else:
            tn[:, 0] = n64[:, 0] * inv_sx
            tn[:, 1] = n64[:, 1] * inv_sy
            tn[:, 2] = n64[:, 2] * inv_sz

        finite_in = np.all(np.isfinite(n64), axis=1)
        len_sq = np.sum(tn * tn, axis=1)
        good = finite_in & np.isfinite(len_sq) & (len_sq > _DEGEN_NORM_EPS * _DEGEN_NORM_EPS)

        res_n = np.zeros((n_verts, 3), dtype=np.float32)
        if np.any(good):
            inv_l = 1.0 / np.sqrt(len_sq[good])
            res_n[good] = (tn[good] * inv_l[:, None]).astype(np.float32)

        bad_indices = np.nonzero(~good)[0]
        if bad_indices.size > 0:
            repaired = int(bad_indices.size)
            face_accum: np.ndarray | None = None
            if out_idx is not None and out_idx.shape[0] > 0:
                face_accum = np.zeros((n_verts, 3), dtype=np.float64)
                for t in range(out_idx.shape[0]):
                    i0, i1, i2 = int(out_idx[t, 0]), int(out_idx[t, 1]), int(out_idx[t, 2])
                    if not (0 <= i0 < n_verts and 0 <= i1 < n_verts and 0 <= i2 < n_verts):
                        continue
                    v0 = out_v64[i0]
                    e1 = out_v64[i1] - v0
                    e2 = out_v64[i2] - v0
                    cx = e1[1] * e2[2] - e1[2] * e2[1]
                    cy = e1[2] * e2[0] - e1[0] * e2[2]
                    cz = e1[0] * e2[1] - e1[1] * e2[0]
                    if math.isfinite(cx) and math.isfinite(cy) and math.isfinite(cz):
                        face_accum[i0, 0] += cx
                        face_accum[i0, 1] += cy
                        face_accum[i0, 2] += cz
                        face_accum[i1, 0] += cx
                        face_accum[i1, 1] += cy
                        face_accum[i1, 2] += cz
                        face_accum[i2, 0] += cx
                        face_accum[i2, 1] += cy
                        face_accum[i2, 2] += cz

            for vi in bad_indices.tolist():
                fb = (0.0, 0.0, 1.0)
                if face_accum is not None:
                    ax, ay, az = float(face_accum[vi, 0]), float(face_accum[vi, 1]), float(face_accum[vi, 2])
                    lsq = ax * ax + ay * ay + az * az
                    if math.isfinite(lsq) and lsq > _DEGEN_NORM_EPS * _DEGEN_NORM_EPS:
                        inv_l = 1.0 / math.sqrt(lsq)
                        fb = (ax * inv_l, ay * inv_l, az * inv_l)
                res_n[vi, 0] = np.float32(fb[0])
                res_n[vi, 1] = np.float32(fb[1])
                res_n[vi, 2] = np.float32(fb[2])
        out_n32 = np.ascontiguousarray(res_n, dtype=np.float32)

    return ScaledMeshResult(
        vertices=out_v32,
        normals=out_n32,
        indices=out_idx,
        winding_flipped=winding_flipped,
        degenerate_normals_repaired=repaired,
    )


def transform_mesh_scale_normals(
    vertices: np.ndarray,
    scale_xyz: tuple[float, float, float],
    *,
    normals: np.ndarray | None = None,
    indices: np.ndarray | None = None,
    gltf_to_source_hu: float = 0.0,
) -> ScaledMeshResult:
    """Scale mesh vertices by *scale_xyz*, recompute Inverse-Transpose normals, and fix winding.

    When ``scale_xyz`` has a negative determinant (mirroring along 1 or 3 axes), optional
    triangle ``indices`` have their winding flipped ``(i0, i1, i2) -> (i0, i2, i1)`` to stay
    aligned with outward Inverse-Transpose normals. Degenerate or non-finite normals are
    deterministically repaired from incident triangle faces (or canonical ``(0, 0, 1)``).
    """

    sx, sy, sz, hu = _validate_scale_args(scale_xyz, gltf_to_source_hu)
    verts_f32 = np.ascontiguousarray(vertices, dtype=np.float32)
    if verts_f32.ndim != 2 or verts_f32.shape[1] != 3:
        raise ValueError(f"vertices must have shape (V, 3), got {verts_f32.shape}")

    norms_f32: np.ndarray | None = None
    if normals is not None:
        norms_f32 = np.ascontiguousarray(normals, dtype=np.float32)
        if norms_f32.shape != verts_f32.shape:
            raise ValueError(f"normals shape {norms_f32.shape} must match vertices shape {verts_f32.shape}")

    idx_i32: np.ndarray | None = None
    if indices is not None:
        idx_i32 = np.ascontiguousarray(indices, dtype=np.int32)
        if idx_i32.ndim != 2 or idx_i32.shape[1] != 3:
            raise ValueError(f"indices must have shape (T, 3), got {idx_i32.shape}")

    native = get_native_submodule("geometry")
    if native is not None:
        out_v, out_n, out_i, flipped, repaired = native.transform_mesh_scale_normals(
            verts_f32,
            (sx, sy, sz),
            norms_f32,
            idx_i32,
            hu,
        )
        return ScaledMeshResult(
            vertices=out_v,
            normals=out_n,
            indices=out_i,
            winding_flipped=bool(flipped),
            degenerate_normals_repaired=int(repaired),
        )

    return _transform_mesh_scale_normals_python(verts_f32, norms_f32, idx_i32, sx, sy, sz, hu)


def _audit_convex_collision_hulls_python(
    verts_f64: np.ndarray,
    idx_i32: np.ndarray,
    offsets_u32: np.ndarray,
    *,
    max_hulls: int,
    coplanar_tol: float,
    min_tri_area: float,
    min_volume: float,
) -> CollisionHullAuditReport:
    n_verts_total = int(verts_f64.shape[0])
    n_hulls = int(offsets_u32.shape[0]) - 1
    repaired = idx_i32.copy()
    hulls: list[ConvexHullAudit] = []

    for h in range(n_hulls):
        t0 = int(offsets_u32[h])
        t1 = int(offsets_u32[h + 1])
        tri_count = max(0, t1 - t0)

        unique_vert_set: set[int] = set()
        valid_tris: list[tuple[int, int, int]] = []
        valid_normals: list[tuple[float, float, float]] = []
        degen = 0

        for t in range(t0, t1):
            i0, i1, i2 = int(idx_i32[t, 0]), int(idx_i32[t, 1]), int(idx_i32[t, 2])
            if i0 < 0 or i1 < 0 or i2 < 0 or i0 == i1 or i1 == i2 or i2 == i0:
                degen += 1
                continue
            if i0 >= n_verts_total or i1 >= n_verts_total or i2 >= n_verts_total:
                degen += 1
                continue
            v0 = verts_f64[i0]
            v1 = verts_f64[i1]
            v2 = verts_f64[i2]
            if not (np.all(np.isfinite(v0)) and np.all(np.isfinite(v1)) and np.all(np.isfinite(v2))):
                degen += 1
                continue
            e1x, e1y, e1z = float(v1[0] - v0[0]), float(v1[1] - v0[1]), float(v1[2] - v0[2])
            e2x, e2y, e2z = float(v2[0] - v0[0]), float(v2[1] - v0[1]), float(v2[2] - v0[2])
            cx = e1y * e2z - e1z * e2y
            cy = e1z * e2x - e1x * e2z
            cz = e1x * e2y - e1y * e2x
            cross_len = math.sqrt(cx * cx + cy * cy + cz * cz)
            area = 0.5 * cross_len
            if not math.isfinite(area) or area <= min_tri_area:
                degen += 1
                continue
            inv_l = 1.0 / cross_len
            unique_vert_set.add(i0)
            unique_vert_set.add(i1)
            unique_vert_set.add(i2)
            valid_tris.append((i0, i1, i2))
            valid_normals.append((cx * inv_l, cy * inv_l, cz * inv_l))

        unique_verts = sorted(unique_vert_set)
        v_count = len(unique_verts)
        if not unique_verts or not valid_tris:
            hulls.append(
                ConvexHullAudit(
                    hull_index=h,
                    vertex_count=v_count,
                    triangle_count=tri_count,
                    valid_triangle_count=len(valid_tris),
                    degenerate_triangle_count=degen,
                    signed_volume=0.0,
                    abs_volume=0.0,
                    is_zero_volume=True,
                    winding_inverted=False,
                    has_mixed_winding=False,
                    open_boundary_edges=0,
                    is_closed=False,
                    max_concavity_hu=0.0,
                    is_convex=False,
                    bounds_min=(0.0, 0.0, 0.0),
                    bounds_max=(0.0, 0.0, 0.0),
                )
            )
            continue

        hull_pts = verts_f64[unique_verts]
        bmin_v = hull_pts.min(axis=0)
        bmax_v = hull_pts.max(axis=0)
        centroid = hull_pts.mean(axis=0)
        cx0, cy0, cz0 = float(centroid[0]), float(centroid[1]), float(centroid[2])

        signed_vol_6 = 0.0
        edge_counts: dict[tuple[int, int], int] = {}
        for u0, u1, u2 in valid_tris:
            p0x, p0y, p0z = float(verts_f64[u0, 0]) - cx0, float(verts_f64[u0, 1]) - cy0, float(verts_f64[u0, 2]) - cz0
            p1x, p1y, p1z = float(verts_f64[u1, 0]) - cx0, float(verts_f64[u1, 1]) - cy0, float(verts_f64[u1, 2]) - cz0
            p2x, p2y, p2z = float(verts_f64[u2, 0]) - cx0, float(verts_f64[u2, 1]) - cy0, float(verts_f64[u2, 2]) - cz0
            signed_vol_6 += (
                p0x * (p1y * p2z - p1z * p2y)
                + p0y * (p1z * p2x - p1x * p2z)
                + p0z * (p1x * p2y - p1y * p2x)
            )
            for a, b in ((u0, u1), (u1, u2), (u2, u0)):
                key = (a, b) if a < b else (b, a)
                edge_counts[key] = edge_counts.get(key, 0) + 1

        signed_vol = signed_vol_6 / 6.0
        abs_vol = abs(signed_vol)
        is_zero_vol = len(valid_tris) < 4 or v_count < 4 or not math.isfinite(abs_vol) or abs_vol <= min_volume
        open_edges = sum(1 for c in edge_counts.values() if c < 2)
        is_closed = open_edges == 0 and len(valid_tris) >= 4
        winding_inv = (not is_zero_vol) and signed_vol < 0.0
        norm_sign = -1.0 if winding_inv else 1.0

        if winding_inv and tri_count > 0:
            repaired[t0:t1, [1, 2]] = repaired[t0:t1, [2, 1]]

        max_concavity = 0.0
        has_mixed = False
        if not is_zero_vol:
            for (u0, _u1, _u2), (rnx, rny, rnz) in zip(valid_tris, valid_normals):
                nx, ny, nz = rnx * norm_sign, rny * norm_sign, rnz * norm_sign
                p_ref = verts_f64[u0]
                dists = (
                    (hull_pts[:, 0] - p_ref[0]) * nx
                    + (hull_pts[:, 1] - p_ref[1]) * ny
                    + (hull_pts[:, 2] - p_ref[2]) * nz
                )
                max_d = float(dists.max())
                min_d = float(dists.min())
                if max_d > coplanar_tol:
                    if min_d >= -coplanar_tol:
                        has_mixed = True
                    elif max_d > max_concavity:
                        max_concavity = max_d

        is_convex = (not is_zero_vol) and is_closed and (not has_mixed) and (max_concavity <= coplanar_tol)
        hulls.append(
            ConvexHullAudit(
                hull_index=h,
                vertex_count=v_count,
                triangle_count=tri_count,
                valid_triangle_count=len(valid_tris),
                degenerate_triangle_count=degen,
                signed_volume=signed_vol,
                abs_volume=abs_vol,
                is_zero_volume=is_zero_vol,
                winding_inverted=winding_inv,
                has_mixed_winding=has_mixed,
                open_boundary_edges=open_edges,
                is_closed=is_closed,
                max_concavity_hu=max_concavity,
                is_convex=is_convex,
                bounds_min=(float(bmin_v[0]), float(bmin_v[1]), float(bmin_v[2])),
                bounds_max=(float(bmax_v[0]), float(bmax_v[1]), float(bmax_v[2])),
            )
        )

    hulls_t = tuple(hulls)
    exceeds = n_hulls > max_hulls
    all_convex = n_hulls > 0 and all(item.is_convex for item in hulls_t)
    return CollisionHullAuditReport(
        hulls=hulls_t,
        hull_count=n_hulls,
        max_hulls=max_hulls,
        exceeds_hull_limit=exceeds,
        all_convex=all_convex,
        valid_for_vphysics=all_convex and not exceeds,
        non_convex_indices=tuple(item.hull_index for item in hulls_t if not item.is_convex),
        zero_volume_indices=tuple(item.hull_index for item in hulls_t if item.is_zero_volume),
        inverted_winding_indices=tuple(item.hull_index for item in hulls_t if item.winding_inverted),
        repaired_indices=np.ascontiguousarray(repaired, dtype=np.int32),
    )


def audit_convex_collision_hulls(
    vertices: np.ndarray,
    indices: np.ndarray,
    hull_tri_offsets: Sequence[int] | np.ndarray | None = None,
    *,
    max_hulls: int = DEFAULT_MAX_CONVEX_HULLS,
    coplanar_tol: float = DEFAULT_COPLANAR_TOL_HU,
    min_tri_area: float = DEFAULT_MIN_TRI_AREA,
    min_volume: float = DEFAULT_MIN_HULL_VOLUME,
) -> CollisionHullAuditReport:
    """Audit one or more 3D collision submeshes for strict ``f64`` convexity and VPhysics limits.

    When *hull_tri_offsets* is ``None``, all triangles in *indices* are audited as a single hull
    ``[0, len(indices)]``.
    """

    tol = float(coplanar_tol)
    area_eps = float(min_tri_area)
    vol_eps = float(min_volume)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"coplanar_tol must be finite and >= 0, got {tol!r}")
    if not math.isfinite(area_eps) or area_eps < 0.0:
        raise ValueError(f"min_tri_area must be finite and >= 0, got {area_eps!r}")
    if not math.isfinite(vol_eps) or vol_eps < 0.0:
        raise ValueError(f"min_volume must be finite and >= 0, got {vol_eps!r}")

    verts_arr = np.asarray(vertices)
    if verts_arr.ndim != 2 or verts_arr.shape[1] != 3:
        raise ValueError(f"vertices must have shape (V, 3), got {verts_arr.shape}")
    verts_f64 = np.ascontiguousarray(verts_arr, dtype=np.float64)

    idx_i32 = np.ascontiguousarray(indices, dtype=np.int32)
    if idx_i32.ndim != 2 or idx_i32.shape[1] != 3:
        raise ValueError(f"indices must have shape (T, 3), got {idx_i32.shape}")
    n_tris = int(idx_i32.shape[0])

    if hull_tri_offsets is None:
        offsets_u32 = np.array([0, n_tris], dtype=np.uint32)
    else:
        offsets_raw = np.asarray(hull_tri_offsets, dtype=np.int64)
        if offsets_raw.ndim != 1 or offsets_raw.shape[0] == 0:
            raise ValueError("hull_tri_offsets must be a non-empty 1D sequence")
        if int(offsets_raw[0]) != 0 or int(offsets_raw[-1]) != n_tris or np.any(np.diff(offsets_raw) < 0):
            raise ValueError(
                f"hull_tri_offsets must be non-decreasing from 0 to {n_tris}, got {offsets_raw.tolist()}"
            )
        offsets_u32 = np.ascontiguousarray(offsets_raw, dtype=np.uint32)

    native = get_native_submodule("geometry")
    if native is not None:
        raw = native.audit_convex_collision_hulls(
            verts_f64,
            idx_i32,
            offsets_u32,
            int(max_hulls),
            tol,
            area_eps,
            vol_eps,
        )
        hulls_t = tuple(
            ConvexHullAudit(
                hull_index=int(item["hull_index"]),
                vertex_count=int(item["vertex_count"]),
                triangle_count=int(item["triangle_count"]),
                valid_triangle_count=int(item["valid_triangle_count"]),
                degenerate_triangle_count=int(item["degenerate_triangle_count"]),
                signed_volume=float(item["signed_volume"]),
                abs_volume=float(item["abs_volume"]),
                is_zero_volume=bool(item["is_zero_volume"]),
                winding_inverted=bool(item["winding_inverted"]),
                has_mixed_winding=bool(item["has_mixed_winding"]),
                open_boundary_edges=int(item["open_boundary_edges"]),
                is_closed=bool(item["is_closed"]),
                max_concavity_hu=float(item["max_concavity_hu"]),
                is_convex=bool(item["is_convex"]),
                bounds_min=tuple(float(v) for v in item["bounds_min"]),
                bounds_max=tuple(float(v) for v in item["bounds_max"]),
            )
            for item in raw["hulls"]
        )
        return CollisionHullAuditReport(
            hulls=hulls_t,
            hull_count=int(raw["hull_count"]),
            max_hulls=int(raw["max_hulls"]),
            exceeds_hull_limit=bool(raw["exceeds_hull_limit"]),
            all_convex=bool(raw["all_convex"]),
            valid_for_vphysics=bool(raw["valid_for_vphysics"]),
            non_convex_indices=tuple(int(i) for i in raw["non_convex_indices"]),
            zero_volume_indices=tuple(int(i) for i in raw["zero_volume_indices"]),
            inverted_winding_indices=tuple(int(i) for i in raw["inverted_winding_indices"]),
            repaired_indices=raw["repaired_indices"],
        )

    return _audit_convex_collision_hulls_python(
        verts_f64,
        idx_i32,
        offsets_u32,
        max_hulls=int(max_hulls),
        coplanar_tol=tol,
        min_tri_area=area_eps,
        min_volume=vol_eps,
    )


__all__ = [
    "CollisionHullAuditReport",
    "ConvexHullAudit",
    "DEFAULT_COPLANAR_TOL_HU",
    "DEFAULT_MAX_CONVEX_HULLS",
    "DEFAULT_MIN_HULL_VOLUME",
    "DEFAULT_MIN_TRI_AREA",
    "ScaledMeshResult",
    "audit_convex_collision_hulls",
    "transform_mesh_scale_normals",
]
