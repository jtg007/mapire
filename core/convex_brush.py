"""Pure-core mathematically watertight 3D convex brush domain model (Etappe 3A.1).

Represents each convex 3D Source brush as a closed intersection of ``f64`` half-spaces
(:class:`BrushFaceSpec`) with Valve-220 UV axes, VBSP 126-luxel lightmap protection,
``target_class`` (``"func_detail"`` default / ``"worldspawn"`` sealer), and material-based
physics classification (``"solid"`` / ``"player_only"`` / ``"nonsolid"``).

Reconstructs exact polygon vertices, triangles, normals, UVs, and AABB via
``mapire_native.geometry.reconstruct_solids_batch`` with an algorithmically identical
deterministic ``f64`` Python reference implementation for ``MAPIRE_BACKEND=python``.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
import math
from typing import Any, Iterable, Literal, Mapping, Sequence

import numpy as np

from .convex_brush_uv import (
    DEFAULT_BRUSH_MATERIAL,
    DEFAULT_LIGHTMAP_SCALE,
    DEFAULT_UV_SCALE,
    TOOL_NODRAW,
    BrushFaceSpec,
    BrushPhysicsClass,
    UvAlignMode,
    classify_brush_physics,
    compute_safe_face_lightmap_scale,
    default_valve220_axes,
    is_tool_material,
    normalize_brush_material,
    plane_to_cw_3pt,
    polygon_ccw_to_cw_3pt,
    tool_material_rgba,
    transform_face_spec,
)
from .native_backend import get_native_submodule

BrushTargetClass = Literal["func_detail", "worldspawn"]
VALID_BRUSH_TARGET_CLASSES: frozenset[str] = frozenset(("func_detail", "worldspawn"))

CONVEX_BRUSH_SAFE_COORD_LIMIT_HU: float = 16288.0
CONVEX_BRUSH_MIN_FACES: int = 4
CONVEX_BRUSH_MIN_THICKNESS_HU: float = 1.0
CONVEX_BRUSH_MIN_FACE_AREA_HU2: float = 0.25
CONVEX_BRUSH_MIN_VOLUME_HU3: float = 1.0

_CLIP_QUAD_HALF_EXTENT_HU: float = 65536.0
_CLIP_EPS_HU: float = 1e-4
_DEDUPE_VERT_EPS_HU: float = 1e-3
_GEOM_CACHE_MAX: int = 2048
_GEOM_CACHE: OrderedDict[tuple[Any, ...], "ReconstructedBrushGeometry"] = OrderedDict()


@dataclass(frozen=True)
class ReconstructedBrushFace:
    """One deterministically reconstructed CCW-from-outside polygon face of a :class:`ConvexBrush`."""

    face_index: int
    vertices: np.ndarray  # (K, 3) float64 CCW viewed from outside
    uvs: np.ndarray  # (K, 2) float32 raw Source texels
    normal: tuple[float, float, float]
    area_hu2: float
    material: str
    lightmap_scale: int
    plane_3pt_cw: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]


@dataclass(frozen=True)
class ReconstructedBrushGeometry:
    """Complete triangulated & face-indexed 3D geometry of a validated :class:`ConvexBrush`."""

    faces: tuple[ReconstructedBrushFace, ...]
    vertices: np.ndarray  # (V, 3) float32
    indices: np.ndarray  # (T, 3) int32
    normals: np.ndarray  # (V, 3) float32
    uvs: np.ndarray  # (V, 2) float32
    face_indices: np.ndarray  # (T,) int32 -> index into ConvexBrush.faces
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    volume_hu3: float
    min_thickness_hu: float


def _normalize3_arr(v: np.ndarray, label: str) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite component.")
    n = float(np.linalg.norm(arr))
    if n < 1e-6:
        raise ValueError(f"{label} has near-zero length.")
    return arr / n


def _dedupe_ring_vertices(pts: list[np.ndarray]) -> np.ndarray:
    """Remove consecutive near-duplicate vertices from a clipped polygon ring."""
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    cleaned: list[np.ndarray] = []
    eps_sq = _DEDUPE_VERT_EPS_HU * _DEDUPE_VERT_EPS_HU
    for pt in pts:
        if not cleaned:
            cleaned.append(pt)
            continue
        d = pt - cleaned[-1]
        if float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) > eps_sq:
            cleaned.append(pt)
    if len(cleaned) >= 2:
        d = cleaned[-1] - cleaned[0]
        if float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) <= eps_sq:
            cleaned.pop()
    if len(cleaned) < 3:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(cleaned, dtype=np.float64)


def _clip_polygon_halfspace_f64(
    poly: list[np.ndarray],
    n_out: np.ndarray,
    d_out: float,
) -> list[np.ndarray]:
    """Sutherland-Hodgman clip keeping ``dot(n_out, x) <= d_out`` in ``f64``."""
    count = len(poly)
    if count < 3:
        return []
    dists = [float(np.dot(n_out, pt)) - d_out for pt in poly]
    all_in = True
    all_out = True
    for s in dists:
        if s > _CLIP_EPS_HU:
            all_in = False
        if s <= _CLIP_EPS_HU:
            all_out = False
    if all_in:
        return poly
    if all_out:
        return []

    out: list[np.ndarray] = []
    for i in range(count):
        j = (i + 1) % count
        pi, pj = poly[i], poly[j]
        di, dj = dists[i], dists[j]
        in_i = di <= _CLIP_EPS_HU
        in_j = dj <= _CLIP_EPS_HU
        if in_i:
            out.append(pi)
        if in_i != in_j:
            denom = di - dj
            t = 0.5 if abs(denom) < 1e-12 else max(0.0, min(1.0, di / denom))
            out.append(pi + (pj - pi) * t)
    return out


def _reconstruct_faces_python_f64(
    faces: Sequence[BrushFaceSpec],
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], bool]:
    """Deterministic ``f64`` reference half-space solid reconstructor (``MAPIRE_BACKEND=python``)."""
    n_faces = len(faces)
    normals = [np.array(f.normal, dtype=np.float64) for f in faces]
    dists = [float(f.dist) for f in faces]

    face_polys: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    degen = False
    r = _CLIP_QUAD_HALF_EXTENT_HU

    for i in range(n_faces):
        ni = normals[i]
        di = dists[i]
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64) if abs(ni[2]) > 0.9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        t1 = np.cross(ref, ni)
        t1 /= float(np.linalg.norm(t1))
        t2 = np.cross(ni, t1)
        t2 /= float(np.linalg.norm(t2))
        # t1 x t2 == +ni -> CCW viewed from outside (+ni)
        center = ni * di
        poly: list[np.ndarray] = [
            center - t1 * r - t2 * r,
            center + t1 * r - t2 * r,
            center + t1 * r + t2 * r,
            center - t1 * r + t2 * r,
        ]
        for j in range(n_faces):
            if i == j:
                continue
            poly = _clip_polygon_halfspace_f64(poly, normals[j], dists[j])
            if len(poly) < 3:
                break
        verts = _dedupe_ring_vertices(poly)
        if verts.shape[0] < 3:
            degen = True
            continue
        # Ensure strict CCW order viewed from outside (+ni)
        v0 = verts[0]
        signed_area2 = 0.0
        for k in range(1, verts.shape[0] - 1):
            signed_area2 += float(np.dot(np.cross(verts[k] - v0, verts[k + 1] - v0), ni))
        if signed_area2 < 0.0:
            verts = verts[::-1].copy()
        face = faces[i]
        uvs = np.empty((verts.shape[0], 2), dtype=np.float32)
        for k in range(verts.shape[0]):
            u, v = face.project_uv(verts[k])
            uvs[k, 0] = u
            uvs[k, 1] = v
        face_polys[i] = (verts, uvs)

    return face_polys, degen


def _reconstruct_faces_native_f64(
    faces: Sequence[BrushFaceSpec],
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], bool] | None:
    """Fast native Rust ``f64`` solid reconstruction via ``mapire_native.geometry.reconstruct_solids_batch``."""
    geom_native = get_native_submodule("geometry")
    if geom_native is None or not hasattr(geom_native, "reconstruct_solids_batch"):
        return None

    n_faces = len(faces)
    planes = np.empty((n_faces, 9), dtype=np.float64)
    uv_axes = np.empty((n_faces, 10), dtype=np.float64)
    for i, face in enumerate(faces):
        p0, p1, p2 = plane_to_cw_3pt(face.normal, face.dist)
        planes[i, 0:3] = p0
        planes[i, 3:6] = p1
        planes[i, 6:9] = p2
        uv_axes[i, :] = face.uv_row_f64()
    offsets = np.array([0, n_faces], dtype=np.uint32)

    (
        poly_verts,
        poly_uvs,
        poly_vert_offsets,
        poly_side_indices,
        solid_poly_offsets,
        _bmin,
        _bmax,
        solid_degen,
        _solid_flags,
        _normals_out,
    ) = geom_native.reconstruct_solids_batch(planes, offsets, uv_axes)

    degen = bool(int(solid_degen[0]) != 0)
    p_start = int(solid_poly_offsets[0])
    p_end = int(solid_poly_offsets[1])
    face_polys: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for poly_idx in range(p_start, p_end):
        side_idx = int(poly_side_indices[poly_idx])
        v0 = int(poly_vert_offsets[poly_idx])
        v1 = int(poly_vert_offsets[poly_idx + 1])
        if v1 - v0 < 3:
            continue
        verts = np.ascontiguousarray(poly_verts[v0:v1], dtype=np.float64)
        if poly_uvs is not None:
            uvs = np.ascontiguousarray(poly_uvs[v0:v1], dtype=np.float32)
        else:
            face = faces[side_idx]
            uvs = np.empty((verts.shape[0], 2), dtype=np.float32)
            for k in range(verts.shape[0]):
                uvs[k, 0], uvs[k, 1] = face.project_uv(verts[k])
        face_polys[side_idx] = (verts, uvs)

    return face_polys, degen


def _polygon_area_3d(verts: np.ndarray, normal_out: tuple[float, float, float]) -> float:
    n = np.array(normal_out, dtype=np.float64)
    v0 = verts[0]
    acc = 0.0
    for k in range(1, verts.shape[0] - 1):
        acc += float(np.dot(np.cross(verts[k] - v0, verts[k + 1] - v0), n))
    return 0.5 * acc


def _verify_watertight_manifold(faces_verts: Sequence[np.ndarray]) -> None:
    """Verify every directed half-edge has an opposite twin (closed, zero-leak convex manifold).

    Uses Euclidean vertex welding (``tol = 0.02 HU``) rather than grid rounding so vertices
    landing on exact half-grid values (e.g. ``*.125 HU``) never split across adjacent buckets.
    """
    tol2 = 0.02 * 0.02
    welded: list[tuple[float, float, float]] = []

    def _weld_id(x: float, y: float, z: float) -> int:
        for idx, (wx, wy, wz) in enumerate(welded):
            dx, dy, dz = x - wx, y - wy, z - wz
            if dx * dx + dy * dy + dz * dz <= tol2:
                return idx
        vid = len(welded)
        welded.append((x, y, z))
        return vid

    directed: dict[tuple[int, int], int] = {}
    for verts in faces_verts:
        k = int(verts.shape[0])
        ids = [_weld_id(float(verts[i, 0]), float(verts[i, 1]), float(verts[i, 2])) for i in range(k)]
        for i in range(k):
            a = ids[i]
            b = ids[(i + 1) % k]
            if a == b:
                continue
            edge = (a, b)
            directed[edge] = directed.get(edge, 0) + 1
    if not directed:
        raise ValueError("ConvexBrush reconstructed with zero manifold edges.")
    for (a, b), count in directed.items():
        if count != 1 or directed.get((b, a), 0) != 1:
            raise ValueError("ConvexBrush half-space set is not closed/watertight (unmatched boundary edge).")


def reconstruct_convex_brush(faces: Sequence[BrushFaceSpec]) -> ReconstructedBrushGeometry:
    """Reconstruct and strictly validate a convex 3D brush from its half-space faces."""
    if len(faces) < CONVEX_BRUSH_MIN_FACES:
        raise ValueError(
            f"ConvexBrush requires at least {CONVEX_BRUSH_MIN_FACES} faces, got {len(faces)}."
        )

    cache_key = tuple(
        (f.normal, f.dist, f.material, f.uaxis, f.vaxis, f.u_scale, f.v_scale, f.lightmap_scale)
        for f in faces
    )
    cached = _GEOM_CACHE.get(cache_key)
    if cached is not None:
        _GEOM_CACHE.move_to_end(cache_key)
        return cached

    native_res = _reconstruct_faces_native_f64(faces)
    if native_res is not None:
        face_polys, degen = native_res
    else:
        face_polys, degen = _reconstruct_faces_python_f64(faces)

    if degen or len(face_polys) != len(faces):
        missing = len(faces) - len(face_polys)
        raise ValueError(
            f"ConvexBrush half-space set is degenerate, open, or contains {missing} redundant face(s)."
        )

    reconstructed_faces: list[ReconstructedBrushFace] = []
    all_verts_list: list[np.ndarray] = []
    tri_verts_list: list[np.ndarray] = []
    tri_norms_list: list[np.ndarray] = []
    tri_uvs_list: list[np.ndarray] = []
    tri_indices_list: list[np.ndarray] = []
    tri_face_idx_list: list[int] = []
    vert_cursor = 0
    signed_vol6 = 0.0

    for i, face in enumerate(faces):
        verts_f64, uvs_f32 = face_polys[i]
        if verts_f64.shape[0] < 3:
            raise ValueError(f"ConvexBrush face {i} collapsed to fewer than 3 vertices.")
        if not np.all(np.isfinite(verts_f64)):
            raise ValueError(f"ConvexBrush face {i} produced non-finite vertices.")
        max_abs = float(np.max(np.abs(verts_f64)))
        if max_abs > CONVEX_BRUSH_SAFE_COORD_LIMIT_HU + 1e-3:
            raise ValueError(
                f"ConvexBrush vertex coordinate {max_abs:.2f} HU exceeds safe VBSP limit "
                f"±{CONVEX_BRUSH_SAFE_COORD_LIMIT_HU:g} HU (or half-spaces are unbounded)."
            )
        area = _polygon_area_3d(verts_f64, face.normal)
        if not math.isfinite(area) or area < CONVEX_BRUSH_MIN_FACE_AREA_HU2:
            raise ValueError(
                f"ConvexBrush face {i} is a micro/degenerate face (area={area:.4f} HU^2 < "
                f"{CONVEX_BRUSH_MIN_FACE_AREA_HU2:g} HU^2)."
            )

        safe_lm = compute_safe_face_lightmap_scale(verts_f64, face)
        plane_cw = polygon_ccw_to_cw_3pt(verts_f64, face.normal)
        reconstructed_faces.append(
            ReconstructedBrushFace(
                face_index=i,
                vertices=verts_f64,
                uvs=uvs_f32,
                normal=face.normal,
                area_hu2=area,
                material=face.material,
                lightmap_scale=safe_lm,
                plane_3pt_cw=plane_cw,
            )
        )
        all_verts_list.append(verts_f64)

        k = int(verts_f64.shape[0])
        v0 = verts_f64[0]
        for j in range(1, k - 1):
            signed_vol6 += float(np.dot(v0, np.cross(verts_f64[j], verts_f64[j + 1])))
            tri_indices_list.append(
                np.array([[vert_cursor, vert_cursor + j, vert_cursor + j + 1]], dtype=np.int32)
            )
            tri_face_idx_list.append(i)

        tri_verts_list.append(verts_f64.astype(np.float32))
        tri_norms_list.append(np.broadcast_to(np.asarray(face.normal, dtype=np.float32), (k, 3)).copy())
        tri_uvs_list.append(uvs_f32)
        vert_cursor += k

    _verify_watertight_manifold(all_verts_list)

    volume = signed_vol6 / 6.0
    if not math.isfinite(volume) or volume < CONVEX_BRUSH_MIN_VOLUME_HU3:
        raise ValueError(
            f"ConvexBrush volume ({volume:.4f} HU^3) must be >= {CONVEX_BRUSH_MIN_VOLUME_HU3:g} HU^3."
        )

    stacked_all = np.vstack(all_verts_list)
    min_thickness = float("inf")
    for face in faces:
        n_arr = np.array(face.normal, dtype=np.float64)
        proj = stacked_all @ n_arr
        thickness = float(face.dist - np.min(proj))
        if thickness < min_thickness:
            min_thickness = thickness
    if not math.isfinite(min_thickness) or min_thickness < CONVEX_BRUSH_MIN_THICKNESS_HU - 1e-4:
        raise ValueError(
            f"ConvexBrush minimum thickness ({min_thickness:.4f} HU) must be >= "
            f"{CONVEX_BRUSH_MIN_THICKNESS_HU:g} HU."
        )

    bmin_arr = stacked_all.min(axis=0)
    bmax_arr = stacked_all.max(axis=0)
    geom = ReconstructedBrushGeometry(
        faces=tuple(reconstructed_faces),
        vertices=np.ascontiguousarray(np.vstack(tri_verts_list), dtype=np.float32),
        indices=np.ascontiguousarray(np.vstack(tri_indices_list), dtype=np.int32),
        normals=np.ascontiguousarray(np.vstack(tri_norms_list), dtype=np.float32),
        uvs=np.ascontiguousarray(np.vstack(tri_uvs_list), dtype=np.float32),
        face_indices=np.asarray(tri_face_idx_list, dtype=np.int32),
        bounds_min=(float(bmin_arr[0]), float(bmin_arr[1]), float(bmin_arr[2])),
        bounds_max=(float(bmax_arr[0]), float(bmax_arr[1]), float(bmax_arr[2])),
        volume_hu3=float(volume),
        min_thickness_hu=float(min_thickness),
    )

    _GEOM_CACHE[cache_key] = geom
    if len(_GEOM_CACHE) > _GEOM_CACHE_MAX:
        _GEOM_CACHE.popitem(last=False)
    return geom


@dataclass(frozen=True)
class ConvexBrush:
    """Immutable, mathematically validated 3D convex brush (8th Mapire scene object type)."""

    brush_id: str
    faces: tuple[BrushFaceSpec, ...]
    target_class: BrushTargetClass = "func_detail"
    label: str = ""
    group_id: str = ""
    auto_nodraw_hidden: bool = False
    brush_entity_id: str = ""
    source_base_solid_id: int | None = None

    def __post_init__(self) -> None:
        bid = str(self.brush_id or "").strip()
        if not bid:
            raise ValueError("ConvexBrush requires a non-empty brush_id.")
        tc = str(self.target_class or "func_detail").strip().lower()
        if tc not in VALID_BRUSH_TARGET_CLASSES:
            raise ValueError(
                f"ConvexBrush target_class must be one of {sorted(VALID_BRUSH_TARGET_CLASSES)}, got {self.target_class!r}."
            )
        norm_faces = tuple(self.faces)
        object.__setattr__(self, "brush_id", bid)
        object.__setattr__(self, "faces", norm_faces)
        object.__setattr__(self, "target_class", tc)
        object.__setattr__(self, "label", str(self.label or "").strip())
        object.__setattr__(self, "group_id", str(self.group_id or "").strip())
        object.__setattr__(self, "auto_nodraw_hidden", bool(self.auto_nodraw_hidden))
        object.__setattr__(self, "brush_entity_id", str(self.brush_entity_id or "").strip())
        object.__setattr__(
            self,
            "source_base_solid_id",
            int(self.source_base_solid_id) if self.source_base_solid_id is not None else None,
        )
        # Validate closed convex geometry & invariants eagerly so zero broken VBSP brushes can exist.
        geom = reconstruct_convex_brush(norm_faces)
        # Enforce 126-luxel VBSP lightmap ceiling automatically on every face (0 "Bad surface extents" possible).
        safe_faces: list[BrushFaceSpec] = list(norm_faces)
        lm_bumped = False
        for frec in geom.faces:
            f_orig = safe_faces[frec.face_index]
            safe_lm = compute_safe_face_lightmap_scale(frec.vertices, f_orig)
            if safe_lm != f_orig.lightmap_scale:
                safe_faces[frec.face_index] = replace(f_orig, lightmap_scale=safe_lm)
                lm_bumped = True
        if lm_bumped:
            object.__setattr__(self, "faces", tuple(safe_faces))

    @property
    def structural_role(self) -> BrushTargetClass:
        return self.target_class

    def geometry(self) -> ReconstructedBrushGeometry:
        return reconstruct_convex_brush(self.faces)

    @property
    def bounds_min(self) -> tuple[float, float, float]:
        return self.geometry().bounds_min

    @property
    def bounds_max(self) -> tuple[float, float, float]:
        return self.geometry().bounds_max

    @property
    def origin(self) -> tuple[float, float, float]:
        bmin, bmax = self.bounds_min, self.bounds_max
        return (
            0.5 * (bmin[0] + bmax[0]),
            0.5 * (bmin[1] + bmax[1]),
            0.5 * (bmin[2] + bmax[2]),
        )

    @property
    def center_xyz(self) -> tuple[float, float, float]:
        """AABB center in world Hammer Units (alias of :attr:`origin`)."""
        return self.origin

    @property
    def size_hu(self) -> tuple[float, float, float]:
        bmin, bmax = self.bounds_min, self.bounds_max
        return (bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2])

    @property
    def volume_hu3(self) -> float:
        return self.geometry().volume_hu3

    @property
    def min_thickness_hu(self) -> float:
        return self.geometry().min_thickness_hu

    @property
    def face_count(self) -> int:
        return len(self.faces)

    @property
    def materials(self) -> tuple[str, ...]:
        return tuple(sorted({f.material for f in self.faces}))

    @property
    def primary_material(self) -> str:
        """Primary visible material (prefers non-nodraw faces when present)."""
        for f in self.faces:
            if f.material != TOOL_NODRAW:
                return f.material
        return self.faces[0].material if self.faces else DEFAULT_BRUSH_MATERIAL

    @property
    def physics_class(self) -> BrushPhysicsClass:
        return classify_brush_physics([f.material for f in self.faces])

    def contains_point(self, x: float, y: float, z: float, *, tol: float = 1e-4) -> bool:
        px, py, pz = float(x), float(y), float(z)
        for f in self.faces:
            nx, ny, nz = f.normal
            if px * nx + py * ny + pz * nz > f.dist + tol:
                return False
        return True

    def raycast_face(
        self,
        ro: Sequence[float],
        rd: Sequence[float],
        *,
        max_t: float = 240000.0,
        min_t: float = 1e-4,
    ) -> tuple[float, int, tuple[float, float, float]] | None:
        """Exact ``f64`` convex half-space ray intersection returning ``(t, face_idx, normal_out)``."""
        rox, roy, roz = float(ro[0]), float(ro[1]), float(ro[2])
        rdx, rdy, rdz = float(rd[0]), float(rd[1]), float(rd[2])
        t_enter = float(min_t)
        t_exit = float(max_t)
        hit_face = -1
        hit_normal: tuple[float, float, float] = (0.0, 0.0, 1.0)

        for idx, f in enumerate(self.faces):
            nx, ny, nz = f.normal
            num = f.dist - (rox * nx + roy * ny + roz * nz)
            denom = rdx * nx + rdy * ny + rdz * nz
            if abs(denom) < 1e-12:
                if num < -1e-6:
                    return None
                continue
            t = num / denom
            if denom < 0.0:
                if t > t_enter:
                    t_enter = t
                    hit_face = idx
                    hit_normal = f.normal
            else:
                if t < t_exit:
                    t_exit = t
            if t_enter > t_exit + 1e-6:
                return None

        if hit_face < 0 or t_enter > max_t:
            return None
        return (t_enter, hit_face, hit_normal)

    def transformed(
        self,
        rot_3x3: np.ndarray,
        translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
        pivot: tuple[float, float, float] | None = None,
        *,
        texture_lock: bool = True,
        new_brush_id: str | None = None,
    ) -> "ConvexBrush":
        piv = self.origin if pivot is None else (float(pivot[0]), float(pivot[1]), float(pivot[2]))
        new_faces = tuple(
            transform_face_spec(f, rot_3x3, translation, piv, texture_lock=texture_lock)
            for f in self.faces
        )
        is_clone = new_brush_id is not None and str(new_brush_id) != self.brush_id
        return replace(
            self,
            brush_id=self.brush_id if new_brush_id is None else str(new_brush_id),
            faces=new_faces,
            brush_entity_id="" if is_clone else self.brush_entity_id,
            source_base_solid_id=None if is_clone else self.source_base_solid_id,
        )

    def translated(
        self,
        dx: float,
        dy: float,
        dz: float,
        *,
        texture_lock: bool = True,
        new_brush_id: str | None = None,
    ) -> "ConvexBrush":
        return self.transformed(
            np.eye(3, dtype=np.float64),
            (float(dx), float(dy), float(dz)),
            (0.0, 0.0, 0.0),
            texture_lock=texture_lock,
            new_brush_id=new_brush_id,
        )

    def rotated(
        self,
        angles_pyr: Sequence[float],
        pivot: tuple[float, float, float] | None = None,
        *,
        texture_lock: bool = True,
        new_brush_id: str | None = None,
    ) -> "ConvexBrush":
        """Rotate around *pivot* (default AABB center) using Source ``QAngle(pitch, yaw, roll)``."""
        from .scene.vmf_math import source_angles_to_matrix

        rot = source_angles_to_matrix(angles_pyr)
        return self.transformed(rot, (0.0, 0.0, 0.0), pivot, texture_lock=texture_lock, new_brush_id=new_brush_id)

    def with_face_material(self, face_index: int, material: str) -> "ConvexBrush":
        idx = int(face_index)
        if idx < 0 or idx >= len(self.faces):
            raise IndexError(f"Face index {idx} out of range for brush with {len(self.faces)} faces.")
        norm = normalize_brush_material(material)
        updated = list(self.faces)
        updated[idx] = replace(updated[idx], material=norm)
        return replace(self, faces=tuple(updated))

    def with_all_materials(self, material: str, *, preserve_nodraw: bool = False) -> "ConvexBrush":
        norm = normalize_brush_material(material)
        updated = tuple(
            f
            if (preserve_nodraw and f.material == TOOL_NODRAW and not is_tool_material(norm))
            else replace(f, material=norm)
            for f in self.faces
        )
        return replace(self, faces=updated)

    def with_target_class(self, target_class: BrushTargetClass) -> "ConvexBrush":
        return replace(self, target_class=target_class)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.brush_id,
            "target_class": self.target_class,
            "faces": [f.to_dict() for f in self.faces],
        }
        if self.label:
            out["label"] = self.label
        if self.group_id:
            out["group_id"] = self.group_id
        if self.auto_nodraw_hidden:
            out["auto_nodraw_hidden"] = True
        if self.brush_entity_id:
            out["brush_entity_id"] = self.brush_entity_id
        if self.source_base_solid_id is not None:
            out["source_base_solid_id"] = int(self.source_base_solid_id)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ConvexBrush":
        if not isinstance(data, Mapping):
            raise ValueError("ConvexBrush JSON entry must be an object.")
        bid = str(data.get("id") or data.get("brush_id") or "").strip()
        raw_faces = data.get("faces")
        if not isinstance(raw_faces, (list, tuple)):
            raise ValueError("ConvexBrush requires a 'faces' list.")
        faces = tuple(BrushFaceSpec.from_dict(item) for item in raw_faces)
        tc = str(data.get("target_class") or data.get("structural_role") or "func_detail")
        return cls(
            brush_id=bid,
            faces=faces,
            target_class=tc,  # type: ignore[arg-type]
            label=str(data.get("label") or ""),
            group_id=str(data.get("group_id") or ""),
            auto_nodraw_hidden=bool(data.get("auto_nodraw_hidden", False)),
            brush_entity_id=str(data.get("brush_entity_id") or ""),
            source_base_solid_id=(
                int(data["source_base_solid_id"]) if data.get("source_base_solid_id") is not None else None
            ),
        )


from .convex_brush_builders import (
    build_convex_brushes_collision_mesh,
    make_box_brush,
    make_convex_brush_from_planes,
    make_convex_brush_from_points,
    make_oriented_box_brush,
    make_wedge_brush,
    next_convex_brush_id,
    remove_convex_brushes,
    upsert_convex_brush,
)

__all__ = [
    "BrushFaceSpec",
    "BrushPhysicsClass",
    "BrushTargetClass",
    "CONVEX_BRUSH_MIN_FACES",
    "CONVEX_BRUSH_MIN_FACE_AREA_HU2",
    "CONVEX_BRUSH_MIN_THICKNESS_HU",
    "CONVEX_BRUSH_MIN_VOLUME_HU3",
    "CONVEX_BRUSH_SAFE_COORD_LIMIT_HU",
    "ConvexBrush",
    "ReconstructedBrushFace",
    "ReconstructedBrushGeometry",
    "VALID_BRUSH_TARGET_CLASSES",
    "build_convex_brushes_collision_mesh",
    "make_box_brush",
    "make_convex_brush_from_planes",
    "make_convex_brush_from_points",
    "make_oriented_box_brush",
    "make_wedge_brush",
    "next_convex_brush_id",
    "reconstruct_convex_brush",
    "remove_convex_brushes",
    "upsert_convex_brush",
]
