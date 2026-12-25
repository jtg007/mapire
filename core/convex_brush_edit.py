"""Pure-core 3D ConvexBrush sub-object modeling: Face Push/Pull, Tilt, UV Edge-Wrap,
Vertex/Edge Convex-Hull Deformation with Coplanar Facet Merging, and Edge Bevel (Etappe 3B.1).

Mathematical & architectural guarantees:
- 100 % Qt-free, deterministic ``f64`` geometry with exact ``MAPIRE_BACKEND=native`` ==
  ``MAPIRE_BACKEND=python`` parity (delegates solid reconstruction to ``reconstruct_convex_brush``).
- Never produces an open, inverted, degenerate, or out-of-bounds (``±16288 HU``) brush.
- Coplanar convex-hull triangles are strictly merged into single flat ``BrushFaceSpec`` planes
  so deformed boxes never fracture into redundant triangulated sides.
- Automatic VBSP 126-luxel lightmap protection via ``ConvexBrush.__post_init__``.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from .convex_brush import (
    CONVEX_BRUSH_MIN_FACE_AREA_HU2,
    CONVEX_BRUSH_MIN_THICKNESS_HU,
    CONVEX_BRUSH_SAFE_COORD_LIMIT_HU,
    ConvexBrush,
    _normalize3_arr,
    reconstruct_convex_brush,
)
from .convex_brush_uv import (
    TOOL_NODRAW,
    BrushFaceSpec,
    default_valve220_axes,
    is_tool_material,
    normalize_brush_material,
    validate_valve220_axes,
)
from .convex_hull_3d import BrushEditError, compute_convex_hull_planes_f64

UvWrapMode = Literal["edge_wrap", "planar"]

_CARDINAL_DIRECTIONS: dict[str, tuple[float, float, float]] = {
    "+x": (1.0, 0.0, 0.0),
    "x": (1.0, 0.0, 0.0),
    "east": (1.0, 0.0, 0.0),
    "right": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "west": (-1.0, 0.0, 0.0),
    "left": (-1.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "north": (0.0, 1.0, 0.0),
    "front": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "south": (0.0, -1.0, 0.0),
    "back": (0.0, -1.0, 0.0),
    "+z": (0.0, 0.0, 1.0),
    "z": (0.0, 0.0, 1.0),
    "top": (0.0, 0.0, 1.0),
    "up": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
    "bottom": (0.0, 0.0, -1.0),
    "down": (0.0, 0.0, -1.0),
}


@dataclass(frozen=True)
class BrushEdgeInfo:
    """One undirected topological edge shared by two adjacent faces on a :class:`ConvexBrush`."""

    edge_index: int
    v0_index: int
    v1_index: int
    p0: tuple[float, float, float]
    p1: tuple[float, float, float]
    face_a: int
    face_b: int
    midpoint: tuple[float, float, float]
    length_hu: float


@dataclass(frozen=True)
class BrushTopology:
    """Deduplicated vertices, undirected edges, and face-vertex loops of a :class:`ConvexBrush`."""

    vertices: np.ndarray  # (V, 3) float64
    edges: tuple[BrushEdgeInfo, ...]
    face_vertex_indices: tuple[tuple[int, ...], ...]
    face_centroids: tuple[tuple[float, float, float], ...]


def resolve_brush_face_index(brush: ConvexBrush, selector: int | str) -> int:
    """Resolve an integer face index or directional selector (``'+x'``..``'-z'``) to a face index."""
    n_faces = len(brush.faces)
    if isinstance(selector, bool):
        raise BrushEditError("INVALID_FACE_SELECTOR", f"Face selector cannot be bool: {selector!r}")
    if isinstance(selector, (int, np.integer)):
        idx = int(selector)
        if idx < 0:
            idx += n_faces
        if idx < 0 or idx >= n_faces:
            raise BrushEditError(
                "FACE_OUT_OF_RANGE",
                f"Face index {selector} out of range for brush {brush.brush_id!r} ({n_faces} faces).",
            )
        return idx
    tok = str(selector or "").strip().lower()
    if tok.lstrip("-").isdigit():
        return resolve_brush_face_index(brush, int(tok))
    vec = _CARDINAL_DIRECTIONS.get(tok)
    if vec is None:
        raise BrushEditError(
            "INVALID_FACE_SELECTOR",
            f"Unsupported face selector {selector!r}; expected face index or one of +x/-x/+y/-y/+z/-z.",
        )
    vx, vy, vz = vec
    best_idx = 0
    best_dot = -2.0
    for i, face in enumerate(brush.faces):
        nx, ny, nz = face.normal
        d = nx * vx + ny * vy + nz * vz
        if d > best_dot + 1e-9:
            best_dot = d
            best_idx = i
    if best_dot < 0.25:
        raise BrushEditError(
            "NO_MATCHING_FACE",
            f"Brush {brush.brush_id!r} has no face aligned with direction {selector!r} (best dot={best_dot:.3f}).",
        )
    return best_idx


def extract_brush_topology(brush: ConvexBrush, *, weld_eps_hu: float = 1e-2) -> BrushTopology:
    """Extract deterministic deduplicated vertices, edges, and face loops from *brush*."""
    geom = brush.geometry()
    unique_verts: list[np.ndarray] = []
    face_loops: list[tuple[int, ...]] = []
    face_centroids: list[tuple[float, float, float]] = []
    eps_sq = float(weld_eps_hu) * float(weld_eps_hu)

    def _intern(pt: np.ndarray) -> int:
        for idx, existing in enumerate(unique_verts):
            d = pt - existing
            if float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) <= eps_sq:
                return idx
        unique_verts.append(pt.copy())
        return len(unique_verts) - 1

    edge_faces: dict[tuple[int, int], list[int]] = {}
    for rec in geom.faces:
        verts = rec.vertices
        c = verts.mean(axis=0)
        face_centroids.append((float(c[0]), float(c[1]), float(c[2])))
        loop: list[int] = []
        for k in range(int(verts.shape[0])):
            vi = _intern(verts[k])
            if not loop or loop[-1] != vi:
                loop.append(vi)
        if len(loop) >= 2 and loop[-1] == loop[0]:
            loop.pop()
        face_loops.append(tuple(loop))
        m = len(loop)
        for k in range(m):
            a, b = loop[k], loop[(k + 1) % m]
            if a == b:
                continue
            ekey = (a, b) if a < b else (b, a)
            flist = edge_faces.setdefault(ekey, [])
            if rec.face_index not in flist:
                flist.append(rec.face_index)

    verts_arr = (
        np.ascontiguousarray(np.vstack(unique_verts), dtype=np.float64)
        if unique_verts
        else np.zeros((0, 3), dtype=np.float64)
    )
    edges_out: list[BrushEdgeInfo] = []
    for ei, ((a, b), flist) in enumerate(sorted(edge_faces.items())):
        if len(flist) < 2:
            continue
        fa, fb = sorted(flist)[:2]
        pa = verts_arr[a]
        pb = verts_arr[b]
        mid = 0.5 * (pa + pb)
        length = float(np.linalg.norm(pb - pa))
        edges_out.append(
            BrushEdgeInfo(
                edge_index=len(edges_out),
                v0_index=a,
                v1_index=b,
                p0=(float(pa[0]), float(pa[1]), float(pa[2])),
                p1=(float(pb[0]), float(pb[1]), float(pb[2])),
                face_a=fa,
                face_b=fb,
                midpoint=(float(mid[0]), float(mid[1]), float(mid[2])),
                length_hu=length,
            )
        )
    return BrushTopology(
        vertices=verts_arr,
        edges=tuple(edges_out),
        face_vertex_indices=tuple(face_loops),
        face_centroids=tuple(face_centroids),
    )


def rodrigues_rotation_between(
    n_from: Sequence[float],
    n_to: Sequence[float],
) -> np.ndarray:
    """Exact ``f64`` shortest-arc 3x3 Rodrigues rotation matrix mapping unit *n_from* to *n_to*."""
    a = _normalize3_arr(np.asarray(n_from, dtype=np.float64), "n_from")
    b = _normalize3_arr(np.asarray(n_to, dtype=np.float64), "n_to")
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-12:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-12:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(a, ref)
        axis /= float(np.linalg.norm(axis))
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    k = v / s
    kx = np.array(
        [
            [0.0, -k[2], k[1]],
            [k[2], 0.0, -k[0]],
            [-k[1], k[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + s * kx + (1.0 - c) * (kx @ kx)


def _safe_uv_axes_for_normal(
    normal_out: tuple[float, float, float],
    u_vec: Sequence[float],
    v_vec: Sequence[float],
    u_off: float,
    v_off: float,
    u_scale: float,
    v_scale: float,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Validate candidate Valve-220 axes against *normal_out*, falling back to face-tangent axes if collinear."""
    try:
        uu = _normalize3_arr(np.asarray(u_vec, dtype=np.float64), "u_vec")
        vv = _normalize3_arr(np.asarray(v_vec, dtype=np.float64), "v_vec")
        ua = (float(uu[0]), float(uu[1]), float(uu[2]), float(u_off))
        va = (float(vv[0]), float(vv[1]), float(vv[2]), float(v_off))
        validate_valve220_axes(normal_out, ua, va, float(u_scale), float(v_scale))
        return ua, va
    except ValueError:
        return default_valve220_axes(normal_out, mode="face", u_offset=float(u_off), v_offset=float(v_off))


def rotate_face_uv_to_normal(
    source_face: BrushFaceSpec,
    new_normal: Sequence[float],
    *,
    anchor_point: Sequence[float] | None = None,
    texture_lock: bool = True,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Carry *source_face* Valve-220 ``uaxis``/``vaxis`` onto *new_normal* via Rodrigues rotation."""
    assert source_face.uaxis is not None and source_face.vaxis is not None
    n_new_arr = _normalize3_arr(np.asarray(new_normal, dtype=np.float64), "new_normal")
    n_new = (float(n_new_arr[0]), float(n_new_arr[1]), float(n_new_arr[2]))
    if not texture_lock:
        return default_valve220_axes(n_new, mode="world")

    rot = rodrigues_rotation_between(source_face.normal, n_new)
    u_new = rot @ np.array(source_face.uaxis[:3], dtype=np.float64)
    v_new = rot @ np.array(source_face.vaxis[:3], dtype=np.float64)
    u_new /= float(np.linalg.norm(u_new))
    v_new /= float(np.linalg.norm(v_new))

    if anchor_point is not None:
        pt = np.asarray(anchor_point, dtype=np.float64).reshape(3)
        u_ref, v_ref = source_face.project_uv(pt)
        u_off = float(u_ref) - float(np.dot(u_new, pt)) / float(source_face.u_scale)
        v_off = float(v_ref) - float(np.dot(v_new, pt)) / float(source_face.v_scale)
    else:
        u_off = float(source_face.uaxis[3])
        v_off = float(source_face.vaxis[3])

    return _safe_uv_axes_for_normal(
        n_new, u_new, v_new, u_off, v_off, float(source_face.u_scale), float(source_face.v_scale)
    )


def wrap_brush_face_uv(
    source_face: BrushFaceSpec,
    target_face: BrushFaceSpec,
    mode: UvWrapMode = "edge_wrap",
    *,
    shared_edge_points: Sequence[Sequence[float]] | None = None,
    anchor_point: Sequence[float] | None = None,
) -> BrushFaceSpec:
    """Project or seamlessly edge-wrap *source_face* material & Valve-220 UVs onto *target_face*.

    - ``mode='edge_wrap'`` (``Alt+RMB``): rotates ``uaxis``/``vaxis`` by the exact dihedral
      Rodrigues rotation around the plane intersection line ``n_src x n_dst`` and locks the
      phase offset ``(u_off, v_off)`` along that shared edge so UVs on all shared edge points
      match to ``< 1e-10`` across 90° corners and sloped ramps alike.
    - ``mode='planar'`` (``Shift+Alt+RMB``): copies exact world-space UV projection when
      non-collinear with ``target_face.normal``, falling back cleanly to ``edge_wrap`` if
      ``target_face`` is perpendicular to the source UV axes.
    """
    assert source_face.uaxis is not None and source_face.vaxis is not None
    if mode not in ("edge_wrap", "planar"):
        raise BrushEditError("INVALID_UV_WRAP_MODE", f"Unsupported wrap mode {mode!r}; expected 'edge_wrap' or 'planar'.")

    n_src = np.array(source_face.normal, dtype=np.float64)
    n_dst = np.array(target_face.normal, dtype=np.float64)

    if mode == "planar":
        try:
            validate_valve220_axes(
                target_face.normal,
                source_face.uaxis,
                source_face.vaxis,
                float(source_face.u_scale),
                float(source_face.v_scale),
            )
            return replace(
                target_face,
                material=source_face.material,
                uaxis=source_face.uaxis,
                vaxis=source_face.vaxis,
                u_scale=source_face.u_scale,
                v_scale=source_face.v_scale,
                rotation=source_face.rotation,
            )
        except ValueError:
            # Target face is perpendicular to source projection -> seamlessly edge-wrap instead of failing.
            pass

    dot_n = float(np.clip(np.dot(n_src, n_dst), -1.0, 1.0))
    cross_n = np.cross(n_src, n_dst)
    cross_len = float(np.linalg.norm(cross_n))

    if cross_len < 1e-7:
        if dot_n > 0.0:
            # Parallel same-facing planes: keep exact world UV alignment
            ua, va = _safe_uv_axes_for_normal(
                target_face.normal,
                source_face.uaxis[:3],
                source_face.vaxis[:3],
                float(source_face.uaxis[3]),
                float(source_face.vaxis[3]),
                float(source_face.u_scale),
                float(source_face.v_scale),
            )
        else:
            # Opposite facing planes: rotate 180 deg around anchor
            p0 = (
                np.asarray(anchor_point, dtype=np.float64).reshape(3)
                if anchor_point is not None
                else 0.5 * (n_src * float(source_face.dist) + n_dst * float(target_face.dist))
            )
            ua, va = rotate_face_uv_to_normal(source_face, target_face.normal, anchor_point=p0, texture_lock=True)
        return replace(
            target_face,
            material=source_face.material,
            uaxis=ua,
            vaxis=va,
            u_scale=source_face.u_scale,
            v_scale=source_face.v_scale,
            rotation=source_face.rotation,
        )

    # Exact point on the intersection line of (n_src, d_src) and (n_dst, d_dst).
    if shared_edge_points is not None and len(shared_edge_points) >= 1:
        pts_e = np.asarray(shared_edge_points, dtype=np.float64).reshape(-1, 3)
        p0 = pts_e.mean(axis=0)
    elif anchor_point is not None:
        p0 = np.asarray(anchor_point, dtype=np.float64).reshape(3)
    else:
        denom = max(1e-12, 1.0 - dot_n * dot_n)
        alpha = (float(source_face.dist) - dot_n * float(target_face.dist)) / denom
        beta = (float(target_face.dist) - dot_n * float(source_face.dist)) / denom
        p0 = alpha * n_src + beta * n_dst

    ua, va = rotate_face_uv_to_normal(source_face, target_face.normal, anchor_point=p0, texture_lock=True)
    return replace(
        target_face,
        material=source_face.material,
        uaxis=ua,
        vaxis=va,
        u_scale=source_face.u_scale,
        v_scale=source_face.v_scale,
        rotation=source_face.rotation,
    )


def wrap_brush_face_uv_on_brush(
    source_brush: ConvexBrush,
    source_face: int | str,
    target_brush: ConvexBrush,
    target_face: int | str,
    *,
    mode: UvWrapMode = "edge_wrap",
) -> ConvexBrush:
    """Wrap *source_brush*'s selected face material & UV onto *target_brush*'s target face."""
    src_idx = resolve_brush_face_index(source_brush, source_face)
    dst_idx = resolve_brush_face_index(target_brush, target_face)
    src_spec = source_brush.faces[src_idx]
    dst_spec = target_brush.faces[dst_idx]

    # Locate shared edge vertices if both faces belong to the same brush (or touch along an edge).
    src_verts = source_brush.geometry().faces[src_idx].vertices
    dst_verts = target_brush.geometry().faces[dst_idx].vertices
    shared: list[np.ndarray] = []
    for sv in src_verts:
        d2 = np.sum((dst_verts - sv) ** 2, axis=1)
        if float(np.min(d2)) <= 1e-2:
            shared.append(sv)

    wrapped = wrap_brush_face_uv(
        src_spec,
        dst_spec,
        mode=mode,
        shared_edge_points=shared if shared else None,
    )
    updated_faces = list(target_brush.faces)
    updated_faces[dst_idx] = wrapped
    return replace(target_brush, faces=tuple(updated_faces))


def _make_pushed_face(face: BrushFaceSpec, delta_hu: float, *, texture_lock: bool) -> BrushFaceSpec:
    assert face.uaxis is not None and face.vaxis is not None
    new_dist = float(face.dist) + float(delta_hu)
    if texture_lock:
        nx, ny, nz = face.normal
        # Compensate shift along normal so world-projected UVs on sloped faces never slide during Push/Pull.
        du = (face.uaxis[0] * nx + face.uaxis[1] * ny + face.uaxis[2] * nz) * float(delta_hu) / float(face.u_scale)
        dv = (face.vaxis[0] * nx + face.vaxis[1] * ny + face.vaxis[2] * nz) * float(delta_hu) / float(face.v_scale)
        uaxis_new = (face.uaxis[0], face.uaxis[1], face.uaxis[2], float(face.uaxis[3]) - du)
        vaxis_new = (face.vaxis[0], face.vaxis[1], face.vaxis[2], float(face.vaxis[3]) - dv)
        return replace(face, dist=new_dist, uaxis=uaxis_new, vaxis=vaxis_new)
    return replace(face, dist=new_dist)


def _try_push_pull(
    brush: ConvexBrush,
    fidx: int,
    delta_hu: float,
    *,
    texture_lock: bool,
) -> ConvexBrush:
    faces = list(brush.faces)
    faces[fidx] = _make_pushed_face(faces[fidx], delta_hu, texture_lock=texture_lock)
    return replace(brush, faces=tuple(faces))


def push_pull_brush_face(
    brush: ConvexBrush,
    face_index: int | str,
    delta_hu: float,
    *,
    texture_lock: bool = True,
    clamp: bool = False,
) -> ConvexBrush:
    """Offset a single half-space face along its outward normal by *delta_hu* with collapse/bounds protection.

    - ``texture_lock=True`` keeps standing/stretched neighbor faces world-locked and compensates
      sloped moving faces so textures never drift.
    - If *delta_hu* would collapse thickness ``< 1.0 HU``, degenerate any required neighbor face,
      or violate ``±16288 HU``:
      - ``clamp=True`` binary-searches the exact last valid offset and returns the clamped brush.
      - ``clamp=False`` raises :class:`BrushEditError` carrying ``clamped_value``.
    """
    fidx = resolve_brush_face_index(brush, face_index)
    delta = float(delta_hu)
    if not math.isfinite(delta):
        raise BrushEditError("NON_FINITE_DELTA", f"push_pull delta_hu must be finite, got {delta_hu!r}")
    if abs(delta) <= 1e-9:
        return brush

    try:
        return _try_push_pull(brush, fidx, delta, texture_lock=texture_lock)
    except ValueError as exc:
        # Deterministic 28-iteration f64 binary search for the exact last valid limit.
        lo = 0.0
        hi = delta
        best_brush = brush
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            try:
                cand = _try_push_pull(brush, fidx, mid, texture_lock=texture_lock)
                lo = mid
                best_brush = cand
            except ValueError:
                hi = mid
        if clamp:
            return best_brush
        msg = str(exc)
        if "exceeds safe VBSP limit" in msg:
            code = "BOUNDS_EXCEEDED"
        elif "minimum thickness" in msg or "volume" in msg:
            code = "COLLAPSE_GUARD"
        else:
            code = "FACE_DEGENERATE"
        raise BrushEditError(
            code,
            f"push_pull_brush_face(face={fidx}, delta={delta:g}) rejected: {msg} (max valid delta ≈ {lo:.3f} HU).",
            clamped_value=lo,
        ) from exc


def tilt_brush_face(
    brush: ConvexBrush,
    face_index: int | str,
    new_normal: Sequence[float],
    *,
    pivot_point: Sequence[float] | None = None,
    texture_lock: bool = True,
) -> ConvexBrush:
    """Tilt face *face_index* to *new_normal* around *pivot_point* with Rodrigues UV lock."""
    fidx = resolve_brush_face_index(brush, face_index)
    geom = brush.geometry()
    old_face = brush.faces[fidx]
    piv = (
        np.asarray(pivot_point, dtype=np.float64).reshape(3)
        if pivot_point is not None
        else geom.faces[fidx].vertices.mean(axis=0)
    )
    n_arr = _normalize3_arr(np.asarray(new_normal, dtype=np.float64), "new_normal")
    n_tup = (float(n_arr[0]), float(n_arr[1]), float(n_arr[2]))
    new_dist = float(np.dot(n_arr, piv))
    ua, va = rotate_face_uv_to_normal(old_face, n_tup, anchor_point=piv, texture_lock=texture_lock)
    updated = list(brush.faces)
    updated[fidx] = replace(old_face, normal=n_tup, dist=new_dist, uaxis=ua, vaxis=va)
    try:
        return replace(brush, faces=tuple(updated))
    except ValueError as exc:
        raise BrushEditError("INVALID_FACE_TILT", f"tilt_brush_face(face={fidx}) rejected: {exc}") from exc


# ======================================================================
# Vertex/Edge Convex-Hull Deformation & Bevel (uses core.convex_hull_3d)
# ======================================================================


def _inherit_face_spec_from_parent(
    normal_arr: np.ndarray,
    dist: float,
    parent_faces: Sequence[BrushFaceSpec],
    parent_centroids: Sequence[tuple[float, float, float]],
    plane_centroid: np.ndarray,
    *,
    texture_lock: bool = True,
) -> BrushFaceSpec:
    """Deterministically inherit material, UV axes, and lightmap scale from best-matching parent face."""
    n_tup = (float(normal_arr[0]), float(normal_arr[1]), float(normal_arr[2]))
    best_idx = 0
    best_key = (-2.0, -1e30, 0)
    for j, pf in enumerate(parent_faces):
        dot_val = float(pf.normal[0] * n_tup[0] + pf.normal[1] * n_tup[1] + pf.normal[2] * n_tup[2])
        pc = parent_centroids[j]
        dist_sq = (
            (float(plane_centroid[0]) - pc[0]) ** 2
            + (float(plane_centroid[1]) - pc[1]) ** 2
            + (float(plane_centroid[2]) - pc[2]) ** 2
        )
        key = (round(dot_val, 6), -round(math.sqrt(dist_sq), 4), -j)
        if key > best_key:
            best_key = key
            best_idx = j

    src = parent_faces[best_idx]
    dot_best = float(src.normal[0] * n_tup[0] + src.normal[1] * n_tup[1] + src.normal[2] * n_tup[2])
    if dot_best > 1.0 - 1e-6:
        assert src.uaxis is not None and src.vaxis is not None
        ua, va = src.uaxis, src.vaxis
    else:
        ua, va = rotate_face_uv_to_normal(src, n_tup, anchor_point=plane_centroid, texture_lock=texture_lock)
    return BrushFaceSpec(
        normal=n_tup,
        dist=float(dist),
        material=src.material,
        uaxis=ua,
        vaxis=va,
        u_scale=src.u_scale,
        v_scale=src.v_scale,
        rotation=src.rotation,
        lightmap_scale=src.lightmap_scale,
    )


def deform_brush_vertices_convex(
    brush: ConvexBrush,
    moved_vertices: Mapping[int, Sequence[float]] | Sequence[tuple[Sequence[float], Sequence[float]]] | Sequence[Sequence[float]],
    *,
    texture_lock: bool = True,
    coplanar_eps: float = 1e-5,
) -> ConvexBrush:
    """Deform vertices or an edge of *brush* and rebuild its exact coplanar-merged 3D convex hull.

    *moved_vertices* may be:
    - ``Mapping[int, (x, y, z)]`` mapping vertex indices from :func:`extract_brush_topology` to new positions,
    - ``Sequence[(old_xyz, new_xyz)]`` matching existing brush vertices within ``0.05 HU``, or
    - ``Sequence[(x, y, z)]`` providing the complete deformed 3D vertex cloud.
    """
    topo = extract_brush_topology(brush)
    pts = topo.vertices.copy()
    n_v = int(pts.shape[0])

    if isinstance(moved_vertices, Mapping):
        for k, val in moved_vertices.items():
            vi = int(k)
            if vi < 0 or vi >= n_v:
                raise BrushEditError("VERTEX_OUT_OF_RANGE", f"Vertex index {vi} out of range (0..{n_v - 1}).")
            arr = np.asarray(val, dtype=np.float64).reshape(3)
            if not np.all(np.isfinite(arr)):
                raise BrushEditError("NON_FINITE_COORD", f"Moved vertex {vi} has non-finite coordinates.")
            pts[vi] = arr
    else:
        seq = list(moved_vertices)
        if not seq:
            return brush
        first = seq[0]
        if (
            isinstance(first, (list, tuple))
            and len(first) == 2
            and isinstance(first[0], (list, tuple, np.ndarray))
            and isinstance(first[1], (list, tuple, np.ndarray))
            and len(first[0]) == 3
            and len(first[1]) == 3
        ):
            for old_pt, new_pt in seq:  # type: ignore[misc]
                old_arr = np.asarray(old_pt, dtype=np.float64).reshape(3)
                new_arr = np.asarray(new_pt, dtype=np.float64).reshape(3)
                if not np.all(np.isfinite(new_arr)):
                    raise BrushEditError("NON_FINITE_COORD", "Moved vertex contains non-finite coordinates.")
                dists = np.linalg.norm(topo.vertices - old_arr, axis=1)
                best_i = int(np.argmin(dists))
                if float(dists[best_i]) > 0.5:
                    raise BrushEditError(
                        "VERTEX_NOT_FOUND",
                        f"No vertex on brush {brush.brush_id!r} matches {tuple(old_arr.tolist())} (nearest={float(dists[best_i]):.2f} HU).",
                    )
                pts[best_i] = new_arr
        else:
            pts = np.asarray(seq, dtype=np.float64).reshape(-1, 3)

    if float(np.max(np.abs(pts))) > CONVEX_BRUSH_SAFE_COORD_LIMIT_HU + 1e-3:
        raise BrushEditError(
            "BOUNDS_EXCEEDED",
            f"Deformed brush vertices exceed safe VBSP limit ±{CONVEX_BRUSH_SAFE_COORD_LIMIT_HU:g} HU.",
        )

    planes = compute_convex_hull_planes_f64(pts, coplanar_eps=coplanar_eps)

    new_faces: list[BrushFaceSpec] = []
    for n_arr, d_val in planes:
        on_pl = pts[np.abs((pts @ n_arr) - d_val) <= max(1e-2, float(coplanar_eps) * 100.0)]
        c_pl = on_pl.mean(axis=0) if on_pl.shape[0] > 0 else n_arr * d_val
        new_faces.append(
            _inherit_face_spec_from_parent(
                n_arr,
                d_val,
                brush.faces,
                topo.face_centroids,
                c_pl,
                texture_lock=texture_lock,
            )
        )

    try:
        return replace(brush, faces=tuple(new_faces))
    except ValueError as exc:
        raise BrushEditError("DEFORM_INVALID_SOLID", f"Deformed convex brush failed validation: {exc}") from exc


def _resolve_brush_edge(
    brush: ConvexBrush,
    topo: BrushTopology,
    edge_spec: int | tuple[Any, Any] | Sequence[Any],
) -> BrushEdgeInfo:
    if isinstance(edge_spec, (int, np.integer)) and not isinstance(edge_spec, bool):
        ei = int(edge_spec)
        if ei < 0 or ei >= len(topo.edges):
            raise BrushEditError("EDGE_OUT_OF_RANGE", f"Edge index {ei} out of range (0..{len(topo.edges) - 1}).")
        return topo.edges[ei]

    if isinstance(edge_spec, (list, tuple)) and len(edge_spec) == 2:
        a, b = edge_spec
        # Case 1: Pair of 3D endpoint coordinates ((x0,y0,z0), (x1,y1,z1))
        if (
            isinstance(a, (list, tuple, np.ndarray))
            and isinstance(b, (list, tuple, np.ndarray))
            and len(a) == 3
            and len(b) == 3
        ):
            pa = np.asarray(a, dtype=np.float64).reshape(3)
            pb = np.asarray(b, dtype=np.float64).reshape(3)
            best_edge: BrushEdgeInfo | None = None
            best_err = float("inf")
            for edge in topo.edges:
                ep0 = np.array(edge.p0, dtype=np.float64)
                ep1 = np.array(edge.p1, dtype=np.float64)
                err = min(
                    float(np.linalg.norm(ep0 - pa) + np.linalg.norm(ep1 - pb)),
                    float(np.linalg.norm(ep0 - pb) + np.linalg.norm(ep1 - pa)),
                )
                if err < best_err:
                    best_err = err
                    best_edge = edge
            if best_edge is not None and best_err <= 1.0:
                return best_edge
            raise BrushEditError("EDGE_NOT_FOUND", f"No brush edge matches endpoints {edge_spec!r} (min err={best_err:.3f} HU).")

        # Case 2: Pair of vertex indices (v0_idx, v1_idx) vs pair of face selectors (face_a, face_b)
        if isinstance(a, str) or isinstance(b, str):
            fa = resolve_brush_face_index(brush, a)
            fb = resolve_brush_face_index(brush, b)
            for edge in topo.edges:
                if {edge.face_a, edge.face_b} == {fa, fb}:
                    return edge
            raise BrushEditError("EDGE_NOT_FOUND", f"Faces {a!r} and {b!r} do not share an edge on {brush.brush_id!r}.")

        # Integer pair: interpret as vertex index pair first if matched, else face index pair
        ia, ib = int(a), int(b)
        for edge in topo.edges:
            if {edge.v0_index, edge.v1_index} == {ia, ib}:
                return edge
        for edge in topo.edges:
            if {edge.face_a, edge.face_b} == {ia, ib}:
                return edge
        raise BrushEditError("EDGE_NOT_FOUND", f"No edge matches index pair ({ia}, {ib}) on {brush.brush_id!r}.")

    raise BrushEditError("INVALID_EDGE_SPEC", f"Unsupported edge specifier: {edge_spec!r}")


def _build_beveled_brush(
    brush: ConvexBrush,
    edge: BrushEdgeInfo,
    inset_hu: float,
    *,
    material: str | None,
    texture_lock: bool,
) -> ConvexBrush:
    fa = brush.faces[edge.face_a]
    fb = brush.faces[edge.face_b]
    na = np.array(fa.normal, dtype=np.float64)
    nb = np.array(fb.normal, dtype=np.float64)
    cos_phi = float(np.clip(np.dot(na, nb), -1.0, 1.0))
    if cos_phi > 1.0 - 1e-6 or cos_phi < -1.0 + 1e-6:
        raise BrushEditError("DEGENERATE_DIHEDRAL", "Cannot bevel parallel/anti-parallel faces.")

    bis = na + nb
    n_bevel_arr = bis / float(np.linalg.norm(bis))
    n_bevel = (float(n_bevel_arr[0]), float(n_bevel_arr[1]), float(n_bevel_arr[2]))
    sin_half = math.sqrt(max(1e-12, 0.5 * (1.0 - cos_phi)))
    p_mid = np.array(edge.midpoint, dtype=np.float64)
    d_bevel = float(np.dot(n_bevel_arr, p_mid)) - float(inset_hu) * sin_half

    # Choose visible reference face for material & seamless edge-wrapped UVs
    ref_face = fa if (fa.material != TOOL_NODRAW or fb.material == TOOL_NODRAW) else fb
    bev_mat = normalize_brush_material(material) if material is not None else ref_face.material
    if bev_mat == TOOL_NODRAW and not is_tool_material(brush.primary_material):
        bev_mat = brush.primary_material

    temp_bevel = BrushFaceSpec(normal=n_bevel, dist=d_bevel, material=bev_mat)
    if texture_lock:
        bevel_face = wrap_brush_face_uv(
            ref_face,
            temp_bevel,
            mode="edge_wrap",
        )
        bevel_face = replace(bevel_face, material=bev_mat)
    else:
        bevel_face = temp_bevel

    cand = replace(brush, faces=(*brush.faces, bevel_face))
    # Verify the new bevel plane produced a valid non-trivial facet (at least min area).
    geom = cand.geometry()
    bev_rec = geom.faces[-1]
    if bev_rec.area_hu2 < CONVEX_BRUSH_MIN_FACE_AREA_HU2:
        raise ValueError("Bevel face area is below minimum threshold.")
    return cand


def bevel_brush_edge(
    brush: ConvexBrush,
    edge_vertex_pair: int | tuple[Any, Any] | Sequence[Any],
    inset_hu: float,
    *,
    material: str | None = None,
    texture_lock: bool = True,
    clamp: bool = False,
) -> ConvexBrush:
    """Create a symmetric bisector bevel/chamfer along one brush edge (exact 45° on 90° edges).

    *edge_vertex_pair* accepts:
    - ``(p0_xyz, p1_xyz)`` 3D endpoint coordinates,
    - ``(v0_index, v1_index)`` vertex indices from :func:`extract_brush_topology`,
    - ``(face_a, face_b)`` face indices or directional selectors (e.g. ``("+z", "+x")``), or
    - ``edge_index`` (int).
    """
    inset = float(inset_hu)
    if not math.isfinite(inset) or inset < CONVEX_BRUSH_MIN_THICKNESS_HU:
        raise BrushEditError(
            "INVALID_BEVEL_INSET",
            f"bevel_brush_edge inset_hu must be >= {CONVEX_BRUSH_MIN_THICKNESS_HU:g} HU, got {inset_hu!r}.",
        )
    topo = extract_brush_topology(brush)
    edge = _resolve_brush_edge(brush, topo, edge_vertex_pair)

    try:
        return _build_beveled_brush(brush, edge, inset, material=material, texture_lock=texture_lock)
    except ValueError as exc:
        lo = 0.0
        hi = inset
        best_brush: ConvexBrush | None = None
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            if mid < CONVEX_BRUSH_MIN_THICKNESS_HU:
                lo = mid
                continue
            try:
                cand = _build_beveled_brush(brush, edge, mid, material=material, texture_lock=texture_lock)
                lo = mid
                best_brush = cand
            except ValueError:
                hi = mid
        if clamp and best_brush is not None:
            return best_brush
        raise BrushEditError(
            "BEVEL_TOO_LARGE",
            f"bevel_brush_edge(inset={inset:g} HU) rejected: {exc} (max valid inset ≈ {lo:.2f} HU).",
            clamped_value=lo,
        ) from exc


def deform_brush_edge_delta(
    brush: ConvexBrush,
    edge_spec: int | tuple[Any, Any] | Sequence[Any],
    delta_xyz: Sequence[float],
    *,
    texture_lock: bool = True,
    coplanar_eps: float = 1e-5,
) -> ConvexBrush:
    """Translate both endpoints of *edge_spec* by *delta_xyz* and rebuild the coplanar-merged convex hull."""
    topo = extract_brush_topology(brush)
    edge = _resolve_brush_edge(brush, topo, edge_spec)
    d = np.asarray(delta_xyz, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(d)):
        raise BrushEditError("NON_FINITE_DELTA", "Edge deformation delta contains non-finite values.")
    moved = {
        edge.v0_index: (topo.vertices[edge.v0_index] + d).tolist(),
        edge.v1_index: (topo.vertices[edge.v1_index] + d).tolist(),
    }
    return deform_brush_vertices_convex(brush, moved, texture_lock=texture_lock, coplanar_eps=coplanar_eps)


__all__ = [
    "BrushEdgeInfo",
    "BrushEditError",
    "BrushTopology",
    "UvWrapMode",
    "bevel_brush_edge",
    "compute_convex_hull_planes_f64",
    "deform_brush_edge_delta",
    "deform_brush_vertices_convex",
    "extract_brush_topology",
    "push_pull_brush_face",
    "resolve_brush_face_index",
    "rodrigues_rotation_between",
    "rotate_face_uv_to_normal",
    "tilt_brush_face",
    "wrap_brush_face_uv",
    "wrap_brush_face_uv_on_brush",
]
