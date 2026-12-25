"""Pure-core constructors, convex-hull builder, and dynamic BVH collision mesh for :class:`ConvexBrush`.

Extracted cleanly from ``core/convex_brush.py`` so every pure-core module stays well under
1,000 lines. Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Iterable, Literal, Sequence

import numpy as np

from .convex_brush import BrushTargetClass, ConvexBrush, _normalize3_arr
from .convex_brush_uv import (
    DEFAULT_BRUSH_MATERIAL,
    DEFAULT_LIGHTMAP_SCALE,
    DEFAULT_UV_SCALE,
    TOOL_NODRAW,
    BrushFaceSpec,
    BrushPhysicsClass,
    UvAlignMode,
    default_valve220_axes,
    is_tool_material,
    normalize_brush_material,
    tool_material_rgba,
)

if TYPE_CHECKING:
    from .scene.interfaces import TriangleMeshData


def _orthonormal_frame(
    u_axis: Sequence[float],
    v_axis: Sequence[float],
    w_axis: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormalize a right-handed workplane basis ``(u, v, w)`` where ``u x v == +w``."""
    w = _normalize3_arr(np.asarray(w_axis, dtype=np.float64), "w_axis")
    u_raw = np.asarray(u_axis, dtype=np.float64).reshape(3)
    u_proj = u_raw - float(np.dot(u_raw, w)) * w
    if float(np.linalg.norm(u_proj)) < 1e-6:
        ref = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(w[0]) < 0.9
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )
        u_proj = ref - float(np.dot(ref, w)) * w
    u = _normalize3_arr(u_proj, "u_axis")
    v = _normalize3_arr(np.cross(w, u), "v_axis")
    v_in = np.asarray(v_axis, dtype=np.float64).reshape(3)
    if float(np.dot(v, v_in)) < 0.0:
        v = -v
        u = -u
    return u, v, w


def _make_face(
    normal_arr: np.ndarray,
    point_on_plane: np.ndarray,
    material: str,
    *,
    uv_mode: UvAlignMode = "world",
    u_scale: float = DEFAULT_UV_SCALE,
    v_scale: float = DEFAULT_UV_SCALE,
    lightmap_scale: int = DEFAULT_LIGHTMAP_SCALE,
) -> BrushFaceSpec:
    n = _normalize3_arr(normal_arr, "face_normal")
    dist = float(np.dot(n, point_on_plane))
    n_tup = (float(n[0]), float(n[1]), float(n[2]))
    ua, va = default_valve220_axes(n_tup, mode=uv_mode)
    return BrushFaceSpec(
        normal=n_tup,
        dist=dist,
        material=material,
        uaxis=ua,
        vaxis=va,
        u_scale=u_scale,
        v_scale=v_scale,
        lightmap_scale=lightmap_scale,
    )


def make_box_brush(
    brush_id: str,
    bounds_min: Sequence[float],
    bounds_max: Sequence[float],
    *,
    material: str = DEFAULT_BRUSH_MATERIAL,
    target_class: BrushTargetClass = "func_detail",
    auto_nodraw_hidden: bool = True,
    uv_mode: UvAlignMode = "world",
    u_scale: float = DEFAULT_UV_SCALE,
    v_scale: float = DEFAULT_UV_SCALE,
    lightmap_scale: int = DEFAULT_LIGHTMAP_SCALE,
    label: str = "",
    group_id: str = "",
) -> ConvexBrush:
    """Create an axis-aligned 6-face :class:`ConvexBrush` from ``(bounds_min, bounds_max)``."""
    x0, y0, z0 = float(bounds_min[0]), float(bounds_min[1]), float(bounds_min[2])
    x1, y1, z1 = float(bounds_max[0]), float(bounds_max[1]), float(bounds_max[2])
    if x0 > x1:
        x0, x1 = x1, x0
    if y0 > y1:
        y0, y1 = y1, y0
    if z0 > z1:
        z0, z1 = z1, z0
    mat = normalize_brush_material(material)
    bottom_mat = TOOL_NODRAW if (auto_nodraw_hidden and not is_tool_material(mat)) else mat
    pmin = np.array([x0, y0, z0], dtype=np.float64)
    pmax = np.array([x1, y1, z1], dtype=np.float64)
    kw = dict(uv_mode=uv_mode, u_scale=u_scale, v_scale=v_scale, lightmap_scale=lightmap_scale)
    faces = (
        _make_face(np.array([0.0, 0.0, 1.0]), pmax, mat, **kw),
        _make_face(np.array([0.0, 0.0, -1.0]), pmin, bottom_mat, **kw),
        _make_face(np.array([1.0, 0.0, 0.0]), pmax, mat, **kw),
        _make_face(np.array([-1.0, 0.0, 0.0]), pmin, mat, **kw),
        _make_face(np.array([0.0, 1.0, 0.0]), pmax, mat, **kw),
        _make_face(np.array([0.0, -1.0, 0.0]), pmin, mat, **kw),
    )
    return ConvexBrush(
        brush_id=brush_id,
        faces=faces,
        target_class=target_class,
        label=label,
        group_id=group_id,
        auto_nodraw_hidden=auto_nodraw_hidden,
    )


def make_oriented_box_brush(
    brush_id: str,
    origin: Sequence[float],
    u_axis: Sequence[float],
    v_axis: Sequence[float],
    w_axis: Sequence[float],
    length_u: float,
    width_v: float,
    height_w: float,
    *,
    material: str = DEFAULT_BRUSH_MATERIAL,
    target_class: BrushTargetClass = "func_detail",
    auto_nodraw_hidden: bool = True,
    uv_mode: UvAlignMode = "face",
    u_scale: float = DEFAULT_UV_SCALE,
    v_scale: float = DEFAULT_UV_SCALE,
    lightmap_scale: int = DEFAULT_LIGHTMAP_SCALE,
    label: str = "",
    group_id: str = "",
) -> ConvexBrush:
    """Create an oriented 6-face box on an arbitrary 3D workplane ``(origin, u, v, w)``."""
    u, v, w = _orthonormal_frame(u_axis, v_axis, w_axis)
    orig = np.asarray(origin, dtype=np.float64).reshape(3)
    lu, wv, hw = float(length_u), float(width_v), float(height_w)
    u0, u1 = (0.0, lu) if lu >= 0.0 else (lu, 0.0)
    v0, v1 = (0.0, wv) if wv >= 0.0 else (wv, 0.0)
    w0, w1 = (0.0, hw) if hw >= 0.0 else (hw, 0.0)
    mat = normalize_brush_material(material)
    base_mat = TOOL_NODRAW if (auto_nodraw_hidden and not is_tool_material(mat)) else mat
    kw = dict(uv_mode=uv_mode, u_scale=u_scale, v_scale=v_scale, lightmap_scale=lightmap_scale)
    faces = (
        _make_face(w, orig + w * w1, mat, **kw),
        _make_face(-w, orig + w * w0, base_mat, **kw),
        _make_face(u, orig + u * u1, mat, **kw),
        _make_face(-u, orig + u * u0, mat, **kw),
        _make_face(v, orig + v * v1, mat, **kw),
        _make_face(-v, orig + v * v0, mat, **kw),
    )
    return ConvexBrush(
        brush_id=brush_id,
        faces=faces,
        target_class=target_class,
        label=label,
        group_id=group_id,
        auto_nodraw_hidden=auto_nodraw_hidden,
    )


def make_wedge_brush(
    brush_id: str,
    origin: Sequence[float],
    u_axis: Sequence[float],
    v_axis: Sequence[float],
    w_axis: Sequence[float],
    length_u: float,
    width_v: float,
    height_w: float,
    *,
    ramp_dir: Literal["+u", "-u", "+v", "-v"] = "+u",
    material: str = DEFAULT_BRUSH_MATERIAL,
    target_class: BrushTargetClass = "func_detail",
    auto_nodraw_hidden: bool = True,
    uv_mode: UvAlignMode = "face",
    u_scale: float = DEFAULT_UV_SCALE,
    v_scale: float = DEFAULT_UV_SCALE,
    lightmap_scale: int = DEFAULT_LIGHTMAP_SCALE,
    label: str = "",
    group_id: str = "",
) -> ConvexBrush:
    """Create a 5-face convex ramp/wedge on workplane ``(origin, u, v, w)``."""
    u, v, w = _orthonormal_frame(u_axis, v_axis, w_axis)
    orig = np.asarray(origin, dtype=np.float64).reshape(3)
    lu, wv, hw = float(length_u), float(width_v), float(height_w)
    if lu < 0.0:
        orig = orig + u * lu
        lu = -lu
    if wv < 0.0:
        orig = orig + v * wv
        wv = -wv
    if hw < 0.0:
        orig = orig + w * hw
        hw = -hw

    mat = normalize_brush_material(material)
    base_mat = TOOL_NODRAW if (auto_nodraw_hidden and not is_tool_material(mat)) else mat
    kw = dict(uv_mode=uv_mode, u_scale=u_scale, v_scale=v_scale, lightmap_scale=lightmap_scale)

    if ramp_dir == "+u":
        slope_n, slope_pt = (-u * hw + w * lu), orig
        back_face = _make_face(u, orig + u * lu, mat, **kw)
        side_a = _make_face(v, orig + v * wv, mat, **kw)
        side_b = _make_face(-v, orig, mat, **kw)
    elif ramp_dir == "-u":
        slope_n, slope_pt = (u * hw + w * lu), orig + u * lu
        back_face = _make_face(-u, orig, mat, **kw)
        side_a = _make_face(v, orig + v * wv, mat, **kw)
        side_b = _make_face(-v, orig, mat, **kw)
    elif ramp_dir == "+v":
        slope_n, slope_pt = (-v * hw + w * wv), orig
        back_face = _make_face(v, orig + v * wv, mat, **kw)
        side_a = _make_face(u, orig + u * lu, mat, **kw)
        side_b = _make_face(-u, orig, mat, **kw)
    elif ramp_dir == "-v":
        slope_n, slope_pt = (v * hw + w * wv), orig + v * wv
        back_face = _make_face(-v, orig, mat, **kw)
        side_a = _make_face(u, orig + u * lu, mat, **kw)
        side_b = _make_face(-u, orig, mat, **kw)
    else:
        raise ValueError(f"Unsupported ramp_dir {ramp_dir!r}; expected '+u', '-u', '+v', or '-v'.")

    faces = (
        _make_face(slope_n, slope_pt, mat, **kw),
        _make_face(-w, orig, base_mat, **kw),
        back_face,
        side_a,
        side_b,
    )
    return ConvexBrush(
        brush_id=brush_id,
        faces=faces,
        target_class=target_class,
        label=label,
        group_id=group_id,
        auto_nodraw_hidden=auto_nodraw_hidden,
    )


def make_convex_brush_from_planes(
    brush_id: str,
    faces: Sequence[BrushFaceSpec | tuple[Sequence[float], float]],
    *,
    material: str = DEFAULT_BRUSH_MATERIAL,
    target_class: BrushTargetClass = "func_detail",
    auto_nodraw_hidden: bool = False,
    label: str = "",
    group_id: str = "",
) -> ConvexBrush:
    """Create a validated :class:`ConvexBrush` directly from an explicit list of half-space faces or ``(normal, dist)`` pairs."""
    mat = normalize_brush_material(material)
    coerced: list[BrushFaceSpec] = []
    for item in faces:
        if isinstance(item, BrushFaceSpec):
            coerced.append(item)
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            coerced.append(BrushFaceSpec(normal=tuple(float(v) for v in item[0]), dist=float(item[1]), material=mat))
        else:
            raise ValueError(f"Expected BrushFaceSpec or (normal, dist) pair, got {type(item).__name__}.")
    if auto_nodraw_hidden:
        updated = tuple(
            replace(f, material=TOOL_NODRAW)
            if (f.normal[2] < -0.95 and not is_tool_material(f.material))
            else f
            for f in coerced
        )
    else:
        updated = tuple(coerced)
    return ConvexBrush(
        brush_id=brush_id,
        faces=updated,
        target_class=target_class,
        label=label,
        group_id=group_id,
        auto_nodraw_hidden=auto_nodraw_hidden,
    )


def _hull_face_plane(pts: np.ndarray, a: int, b: int, c: int) -> tuple[np.ndarray, float] | None:
    cr = np.cross(pts[b] - pts[a], pts[c] - pts[a])
    nrm = float(np.linalg.norm(cr))
    if nrm < 1e-9:
        return None
    n = cr / nrm
    return n, float(np.dot(n, pts[a]))


def make_convex_brush_from_points(
    brush_id: str,
    points_xyz: Sequence[Sequence[float]],
    *,
    material: str = DEFAULT_BRUSH_MATERIAL,
    target_class: BrushTargetClass = "func_detail",
    auto_nodraw_hidden: bool = True,
    uv_mode: UvAlignMode = "face",
    u_scale: float = DEFAULT_UV_SCALE,
    v_scale: float = DEFAULT_UV_SCALE,
    lightmap_scale: int = DEFAULT_LIGHTMAP_SCALE,
    label: str = "",
    group_id: str = "",
) -> ConvexBrush:
    """Construct a minimal-plane :class:`ConvexBrush` from the 3D convex hull of *points_xyz*."""
    from .convex_brush_edit import compute_convex_hull_planes_f64

    planes = compute_convex_hull_planes_f64(points_xyz)

    mat = normalize_brush_material(material)
    faces: list[BrushFaceSpec] = []
    for n, d in planes:
        f_mat = TOOL_NODRAW if (auto_nodraw_hidden and not is_tool_material(mat) and float(n[2]) < -0.95) else mat
        n_tup = (float(n[0]), float(n[1]), float(n[2]))
        ua, va = default_valve220_axes(n_tup, mode=uv_mode)
        faces.append(
            BrushFaceSpec(
                normal=n_tup,
                dist=d,
                material=f_mat,
                uaxis=ua,
                vaxis=va,
                u_scale=u_scale,
                v_scale=v_scale,
                lightmap_scale=lightmap_scale,
            )
        )
    return ConvexBrush(
        brush_id=brush_id,
        faces=tuple(faces),
        target_class=target_class,
        label=label,
        group_id=group_id,
        auto_nodraw_hidden=auto_nodraw_hidden,
    )


def next_convex_brush_id(existing: Iterable[ConvexBrush], *, prefix: str = "brush") -> str:
    """Return the next deterministic unused brush ID (``brush_001``, ``brush_002``, ...)."""
    used = {b.brush_id for b in existing}
    idx = 1
    while f"{prefix}_{idx:03d}" in used:
        idx += 1
    return f"{prefix}_{idx:03d}"


def upsert_convex_brush(
    existing: Sequence[ConvexBrush],
    brush: ConvexBrush,
) -> tuple[ConvexBrush, ...]:
    """Replace or insert *brush* by ``brush_id``, keeping deterministic ID order."""
    kept = [b for b in existing if b.brush_id != brush.brush_id]
    kept.append(brush)
    kept.sort(key=lambda b: b.brush_id)
    return tuple(kept)


def remove_convex_brushes(
    existing: Sequence[ConvexBrush],
    brush_ids: Iterable[str],
) -> tuple[ConvexBrush, ...]:
    drop = frozenset(str(bid) for bid in brush_ids)
    if not drop:
        return tuple(existing)
    return tuple(b for b in existing if b.brush_id not in drop)


def build_convex_brushes_collision_mesh(
    brushes: Sequence[ConvexBrush],
    *,
    physics_classes: Sequence[BrushPhysicsClass] = ("solid",),
    source_id_base: int = -100000,
    brush_entities: Sequence[Any] | Mapping[str, Any] | None = None,
) -> "TriangleMeshData":
    """Build a compact :class:`TriangleMeshData` for dynamic ``CompositeBVH`` / playtest queries."""
    from .brush_entities import brush_entities_map, effective_brush_physics_class
    from .scene.interfaces import TriangleMeshData

    allowed = frozenset(physics_classes)
    ent_map = brush_entities_map(brush_entities)
    selected = [b for b in brushes if effective_brush_physics_class(b, ent_map) in allowed]
    if not selected:
        return TriangleMeshData(
            vertices=np.zeros((0, 3), dtype=np.float32),
            indices=np.zeros((0, 3), dtype=np.int32),
            surface_kinds=np.zeros((0,), dtype=np.uint8),
            source_ids=np.zeros((0,), dtype=np.int32),
            face_colors=np.zeros((0, 3), dtype=np.float32),
            vertex_normals=np.zeros((0, 3), dtype=np.float32),
            vertex_uvs=np.zeros((0, 2), dtype=np.float32),
            material_ids=np.zeros((0,), dtype=np.int32),
            material_names=(),
        )

    verts_list: list[np.ndarray] = []
    norms_list: list[np.ndarray] = []
    uvs_list: list[np.ndarray] = []
    idx_list: list[np.ndarray] = []
    kinds_list: list[np.ndarray] = []
    sids_list: list[np.ndarray] = []
    colors_list: list[np.ndarray] = []
    mat_ids_list: list[np.ndarray] = []
    mat_to_id: dict[str, int] = {}
    mat_names: list[str] = []

    v_offset = 0
    for bi, brush in enumerate(selected):
        geom = brush.geometry()
        n_v = int(geom.vertices.shape[0])
        n_t = int(geom.indices.shape[0])
        if n_v == 0 or n_t == 0:
            continue
        verts_list.append(geom.vertices)
        norms_list.append(geom.normals)
        uvs_list.append(geom.uvs)
        idx_list.append(geom.indices + v_offset)
        kinds_list.append(np.full((n_t,), TriangleMeshData.KIND_WORLD_BRUSH, dtype=np.uint8))
        sids_list.append(np.full((n_t,), int(source_id_base) - bi, dtype=np.int32))

        tri_colors = np.empty((n_t, 3), dtype=np.float32)
        tri_mids = np.empty((n_t,), dtype=np.int32)
        for ti in range(n_t):
            fi = int(geom.face_indices[ti])
            mat = brush.faces[fi].material
            mid = mat_to_id.get(mat)
            if mid is None:
                mid = len(mat_names)
                mat_to_id[mat] = mid
                mat_names.append(mat)
            tri_mids[ti] = mid
            rgba = tool_material_rgba(mat)
            if rgba is not None:
                tri_colors[ti, 0], tri_colors[ti, 1], tri_colors[ti, 2] = rgba[0], rgba[1], rgba[2]
            else:
                tri_colors[ti, 0], tri_colors[ti, 1], tri_colors[ti, 2] = 0.62, 0.64, 0.66
        colors_list.append(tri_colors)
        mat_ids_list.append(tri_mids)
        v_offset += n_v

    if not verts_list:
        return build_convex_brushes_collision_mesh(())

    return TriangleMeshData(
        vertices=np.ascontiguousarray(np.vstack(verts_list), dtype=np.float32),
        indices=np.ascontiguousarray(np.vstack(idx_list), dtype=np.int32),
        surface_kinds=np.ascontiguousarray(np.concatenate(kinds_list), dtype=np.uint8),
        source_ids=np.ascontiguousarray(np.concatenate(sids_list), dtype=np.int32),
        face_colors=np.ascontiguousarray(np.vstack(colors_list), dtype=np.float32),
        vertex_normals=np.ascontiguousarray(np.vstack(norms_list), dtype=np.float32),
        vertex_uvs=np.ascontiguousarray(np.vstack(uvs_list), dtype=np.float32),
        material_ids=np.ascontiguousarray(np.concatenate(mat_ids_list), dtype=np.int32),
        material_names=tuple(mat_names),
    )


__all__ = [
    "build_convex_brushes_collision_mesh",
    "make_box_brush",
    "make_convex_brush_from_planes",
    "make_convex_brush_from_points",
    "make_oriented_box_brush",
    "make_wedge_brush",
    "next_convex_brush_id",
    "remove_convex_brushes",
    "upsert_convex_brush",
]
