"""Pure-core engine-neutral ``.mprefab`` multi-hull collision geometry & world mesh builder.

Stores convex collision hulls extracted from Source ``.phy`` files (by ``source/phy_read.py``)
in an immutable, hashable, JSON-serializable pure-core representation and builds world-space
:class:`TriangleMeshData` directly for :class:`CompositeBVH` / :class:`TriangleBVH`.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np

from .mprefab_scaling import scale_bounds_hu

if TYPE_CHECKING:
    from .mprefab import MprefabDefinition, MprefabInstance, VmfMprefabInstance
    from .scene.interfaces import TriangleMeshData

Vec3 = tuple[float, float, float]
TriIdx = tuple[int, int, int]


def _as_vec3(raw: Any, field: str) -> Vec3:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError(f"Expected 3-element vector for {field!r}")
    vals = (float(raw[0]), float(raw[1]), float(raw[2]))
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"Non-finite coordinates in {field!r}")
    return vals


def _canonicalize_outward_triangles(
    vertices: Sequence[Vec3],
    triangles: Sequence[TriIdx],
) -> tuple[TriIdx, ...]:
    """Ensure every triangle of a convex hull has outward-facing winding (positive volume)."""

    n_verts = len(vertices)
    if n_verts < 4 or not triangles:
        return tuple(triangles)
    cx = sum(v[0] for v in vertices) / n_verts
    cy = sum(v[1] for v in vertices) / n_verts
    cz = sum(v[2] for v in vertices) / n_verts

    out: list[TriIdx] = []
    for a, b, c in triangles:
        ia, ib, ic = int(a), int(b), int(c)
        if ia == ib or ib == ic or ia == ic:
            continue
        if not (0 <= ia < n_verts and 0 <= ib < n_verts and 0 <= ic < n_verts):
            continue
        v0 = vertices[ia]
        v1 = vertices[ib]
        v2 = vertices[ic]
        e1x, e1y, e1z = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
        e2x, e2y, e2z = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
        nx = e1y * e2z - e1z * e2y
        ny = e1z * e2x - e1x * e2z
        nz = e1x * e2y - e1y * e2x
        if (nx * nx + ny * ny + nz * nz) <= 1e-10:
            continue
        tx = (v0[0] + v1[0] + v2[0]) / 3.0 - cx
        ty = (v0[1] + v1[1] + v2[1]) / 3.0 - cy
        tz = (v0[2] + v1[2] + v2[2]) / 3.0 - cz
        if (nx * tx + ny * ty + nz * tz) < 0.0:
            out.append((ia, ic, ib))
        else:
            out.append((ia, ib, ic))
    return tuple(out)


@dataclass(frozen=True)
class MprefabCollisionHull:
    """One convex collision sub-hull in local Source Z-up Hammer Units (HU)."""

    vertices_hu: tuple[Vec3, ...]
    triangles: tuple[TriIdx, ...]
    bounds_min_hu: Vec3
    bounds_max_hu: Vec3

    def __post_init__(self) -> None:
        verts = tuple(_as_vec3(v, "vertices_hu") for v in self.vertices_hu)
        tris = tuple((int(t[0]), int(t[1]), int(t[2])) for t in self.triangles)
        bmin = _as_vec3(self.bounds_min_hu, "bounds_min_hu")
        bmax = _as_vec3(self.bounds_max_hu, "bounds_max_hu")
        norm_min = (min(bmin[0], bmax[0]), min(bmin[1], bmax[1]), min(bmin[2], bmax[2]))
        norm_max = (max(bmin[0], bmax[0]), max(bmin[1], bmax[1]), max(bmin[2], bmax[2]))
        object.__setattr__(self, "vertices_hu", verts)
        object.__setattr__(self, "triangles", tris)
        object.__setattr__(self, "bounds_min_hu", norm_min)
        object.__setattr__(self, "bounds_max_hu", norm_max)

    @classmethod
    def from_vertices_and_triangles(
        cls,
        vertices: Sequence[Sequence[float]],
        triangles: Sequence[Sequence[int]],
    ) -> "MprefabCollisionHull | None":
        """Build a normalized, outward-wound convex collision hull, or ``None`` if degenerate."""

        verts = tuple(
            (round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4))
            for v in vertices
        )
        if len(verts) < 4:
            return None
        raw_tris = tuple((int(t[0]), int(t[1]), int(t[2])) for t in triangles)
        tris = _canonicalize_outward_triangles(verts, raw_tris)
        if not tris:
            return None
        xs = [v[0] for v in verts]
        ys = [v[1] for v in verts]
        zs = [v[2] for v in verts]
        return cls(
            vertices_hu=verts,
            triangles=tris,
            bounds_min_hu=(min(xs), min(ys), min(zs)),
            bounds_max_hu=(max(xs), max(ys), max(zs)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "vertices_hu": [[round(c, 4) for c in v] for v in self.vertices_hu],
            "triangles": [[int(t[0]), int(t[1]), int(t[2])] for t in self.triangles],
            "bounds_min_hu": [round(c, 4) for c in self.bounds_min_hu],
            "bounds_max_hu": [round(c, 4) for c in self.bounds_max_hu],
        }

    @classmethod
    def from_dict(cls, data: Any) -> "MprefabCollisionHull | None":
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            return None
        raw_v = data.get("vertices_hu")
        raw_t = data.get("triangles")
        if not isinstance(raw_v, (list, tuple)) or not isinstance(raw_t, (list, tuple)):
            return None
        try:
            verts = tuple(_as_vec3(v, "vertices_hu") for v in raw_v)
            tris = tuple((int(t[0]), int(t[1]), int(t[2])) for t in raw_t if isinstance(t, (list, tuple)) and len(t) == 3)
        except (TypeError, ValueError, IndexError):
            return None
        if len(verts) < 4 or not tris:
            return None
        if data.get("bounds_min_hu") is not None and data.get("bounds_max_hu") is not None:
            try:
                bmin = _as_vec3(data["bounds_min_hu"], "bounds_min_hu")
                bmax = _as_vec3(data["bounds_max_hu"], "bounds_max_hu")
                return cls(vertices_hu=verts, triangles=tris, bounds_min_hu=bmin, bounds_max_hu=bmax)
            except ValueError:
                pass
        return cls.from_vertices_and_triangles(verts, tris)


def parse_collision_hulls(raw: Any) -> tuple[MprefabCollisionHull, ...]:
    """Parse a JSON/tuple sequence of :class:`MprefabCollisionHull` payloads safely."""

    if not raw:
        return ()
    out: list[MprefabCollisionHull] = []
    for item in raw:
        hull = MprefabCollisionHull.from_dict(item)
        if hull is not None:
            out.append(hull)
    return tuple(out)


def hull_bounds_from_collision_hulls(
    hulls: Sequence[MprefabCollisionHull],
) -> tuple[tuple[Vec3, Vec3], ...]:
    """Derive per-hull local ``(min_hu, max_hu)`` bounds tuples from exact collision hulls."""

    return tuple((h.bounds_min_hu, h.bounds_max_hu) for h in hulls)


def _empty_collision_mesh() -> "TriangleMeshData":
    from .scene.interfaces import TriangleMeshData

    return TriangleMeshData(
        vertices=np.zeros((0, 3), dtype=np.float32),
        indices=np.zeros((0, 3), dtype=np.int32),
        surface_kinds=np.zeros((0,), dtype=np.uint8),
        source_ids=np.zeros((0,), dtype=np.int32),
        face_colors=np.zeros((0, 3), dtype=np.float32),
    )


def _append_transformed_hulls(
    verts_out: list[np.ndarray],
    tris_out: list[np.ndarray],
    v_offset: int,
    hulls: Sequence[MprefabCollisionHull],
    *,
    origin_xyz: Vec3,
    yaw_deg: float,
    scale: float,
) -> int:
    sc = max(0.01, float(scale))
    ox, oy, oz = float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])
    rad = math.radians(float(yaw_deg) % 360.0)
    cos_t = math.cos(rad)
    sin_t = math.sin(rad)

    for hull in hulls:
        if not hull.vertices_hu or not hull.triangles:
            continue
        lv = np.asarray(hull.vertices_hu, dtype=np.float64) * sc
        wx = ox + lv[:, 0] * cos_t - lv[:, 1] * sin_t
        wy = oy + lv[:, 0] * sin_t + lv[:, 1] * cos_t
        wz = oz + lv[:, 2]
        wv = np.column_stack((wx, wy, wz)).astype(np.float32, copy=False)
        wt = np.asarray(hull.triangles, dtype=np.int32) + int(v_offset)
        verts_out.append(wv)
        tris_out.append(wt)
        v_offset += int(wv.shape[0])
    return v_offset


def _finalize_collision_mesh(
    verts_out: list[np.ndarray],
    tris_out: list[np.ndarray],
) -> "TriangleMeshData":
    if not verts_out or not tris_out:
        return _empty_collision_mesh()
    from .scene.interfaces import TriangleMeshData

    all_v = np.ascontiguousarray(np.vstack(verts_out), dtype=np.float32)
    all_t = np.ascontiguousarray(np.vstack(tris_out), dtype=np.int32)
    n_tris = int(all_t.shape[0])
    return TriangleMeshData(
        vertices=all_v,
        indices=all_t,
        surface_kinds=np.full((n_tris,), TriangleMeshData.KIND_WORLD_BRUSH, dtype=np.uint8),
        source_ids=np.full((n_tris,), -1, dtype=np.int32),
        face_colors=np.full((n_tris, 3), (0.62, 0.66, 0.72), dtype=np.float32),
    )


def build_mprefab_collision_mesh(
    definitions: Sequence["MprefabDefinition"],
    instances: Sequence["MprefabInstance"],
    sample_ground_z: Callable[[float, float], float],
) -> tuple[TriangleMeshData, frozenset[str]]:
    """Build world-space ``TriangleMeshData`` from exact ``.phy`` multi-hulls for procedural ``.mprefab``s.

    Returns ``(mesh, covered_instance_ids)`` where ``covered_instance_ids`` contains every
    solid instance represented by exact collision triangles inside ``mesh`` (so callers can
    avoid double-colliding them as coarse AABB boxes).
    """

    def_map = {d.asset_id: d for d in definitions}
    verts_out: list[np.ndarray] = []
    tris_out: list[np.ndarray] = []
    covered: set[str] = set()
    v_offset = 0

    for inst in instances:
        defn = def_map.get(inst.asset_id)
        if defn is None or not inst.solid or not defn.is_solid:
            continue
        hulls = getattr(defn, "collision_hulls", ())
        if not hulls:
            continue
        gz = float(sample_ground_z(float(inst.x), float(inst.y))) + float(inst.z_offset_hu)
        sc = float(getattr(inst, "scale", 1.0))
        prev = v_offset
        v_offset = _append_transformed_hulls(
            verts_out,
            tris_out,
            v_offset,
            hulls,
            origin_xyz=(float(inst.x), float(inst.y), gz),
            yaw_deg=float(inst.yaw_degrees),
            scale=sc,
        )
        if v_offset > prev:
            covered.add(inst.instance_id)

    return _finalize_collision_mesh(verts_out, tris_out), frozenset(covered)


def build_vmf_mprefab_collision_mesh(
    instances: Sequence["VmfMprefabInstance"],
) -> tuple[TriangleMeshData, frozenset[str]]:
    """Build world-space ``TriangleMeshData`` from exact ``.phy`` multi-hulls for VMF ``.mprefab``s."""

    verts_out: list[np.ndarray] = []
    tris_out: list[np.ndarray] = []
    covered: set[str] = set()
    v_offset = 0

    for inst in instances:
        if not inst.solid or inst.collision_mode == "nonsolid":
            continue
        hulls = getattr(inst, "collision_hulls", ())
        if not hulls:
            continue
        sc = float(getattr(inst, "scale", 1.0))
        yaw = float(inst.angles[1])
        prev = v_offset
        v_offset = _append_transformed_hulls(
            verts_out,
            tris_out,
            v_offset,
            hulls,
            origin_xyz=inst.origin,
            yaw_deg=yaw,
            scale=sc,
        )
        if v_offset > prev:
            covered.add(inst.instance_id)

    return _finalize_collision_mesh(verts_out, tris_out), frozenset(covered)


def mprefab_instance_world_aabb(
    bounds_min_hu: Vec3,
    bounds_max_hu: Vec3,
    origin_xyz: Vec3,
    yaw_deg: float,
    *,
    scale: float = 1.0,
) -> tuple[float, float, float, float, float, float]:
    """Return exact world-space 3D AABB ``(min_x, min_y, min_z, max_x, max_y, max_z)`` for a placed mprefab."""

    s_min, s_max = scale_bounds_hu(bounds_min_hu, bounds_max_hu, float(scale))
    ox, oy, oz = float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])
    rad = math.radians(float(yaw_deg) % 360.0)
    c, s = math.cos(rad), math.sin(rad)
    xs: list[float] = []
    ys: list[float] = []
    for lx in (s_min[0], s_max[0]):
        for ly in (s_min[1], s_max[1]):
            xs.append(ox + lx * c - ly * s)
            ys.append(oy + lx * s + ly * c)
    return (min(xs), min(ys), oz + s_min[2], max(xs), max(ys), oz + s_max[2])


__all__ = [
    "MprefabCollisionHull",
    "build_mprefab_collision_mesh",
    "build_vmf_mprefab_collision_mesh",
    "hull_bounds_from_collision_hulls",
    "mprefab_instance_world_aabb",
    "parse_collision_hulls",
]
