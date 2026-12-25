"""Qt-free 3D mesh builders from exact Core/Export truth (D-146).

All vertex coordinates are in Source/Empires Z-up Hammer Units so 3D preview
geometry matches exported displacements, props, bases, routes and skybox ring.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np

from core import (
    BorderStyle,
    Faction,
    HeightField,
    ManualProp,
    Point2D,
    ProjectState,
    RouteType,
    TerrainStyle,
    harmonic_pad_smoothing_radius_hu,
    pad_ring_radii_for_state,
    style_pad_reach_params,
)
from core.props import PROP_KINDS, PropPlacement, PropSettings, all_prop_placements
from core.terrain.canyon import VistaOpening, canyon_vista_openings
from core.terrain.skybox_ring import build_skybox_ring_preview_patches, generate_skybox_ring
from source.empires_starter import EmpiresStarterProfile
from source.prop_catalog import variant_slot_count
from .pad_gizmo_3d import append_junction_beacon, append_pad_double_rings

_PROP_RADIUS = {kind.kind_id: kind.footprint_radius_hu for kind in PROP_KINDS}


@dataclass(frozen=True)
class TerrainMesh:
    """Interleaved float32 vertices ``(x, y, z, nx, ny, nz, u, v)`` + uint32 triangle indices."""

    vertices: np.ndarray  # (N, 8) float32
    indices: np.ndarray   # (M,) uint32
    vertex_count: int
    index_count: int
    grid_shape: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class TerrainRowPatch:
    """Contiguous row-slice patch for partial in-place terrain VBO streaming (zero IBO realloc)."""

    vertices: np.ndarray  # ((row_end - row_start) * nc, 8) float32
    row_start: int
    row_end: int
    grid_shape: tuple[int, int]
    byte_offset: int


@dataclass(frozen=True)
class ColoredMesh:
    """Interleaved float32 vertices ``(x, y, z, nx, ny, nz, r, g, b)`` (non-indexed triangles)."""

    vertices: np.ndarray  # (N, 9) float32
    vertex_count: int


@dataclass(frozen=True)
class HorizonTerrainMesh:
    """Textured 3D-skybox horizon ring vertices ``(x, y, z, nx, ny, nz, blend_alpha)`` (non-indexed triangles)."""

    vertices: np.ndarray  # (N, 7) float32
    vertex_count: int


@dataclass(frozen=True)
class WaterMesh:
    """Subdivided 3D ocean surface vertices ``(x, y, z, depth_hu)`` (non-indexed triangles)."""

    vertices: np.ndarray  # (N, 4) float32
    vertex_count: int
    water_level_hu: float
    tropical: bool


@dataclass(frozen=True)
class PropMesh:
    """Batched prop geometry with one vertex range and bounds per placement."""

    mesh: ColoredMesh
    bounds: np.ndarray
    vertex_offsets: tuple[int, ...]

    def pick(self, origin: np.ndarray, direction: np.ndarray, max_distance: float) -> int | None:
        """Return the nearest prop triangle hit before terrain, using the render geometry."""

        if self.mesh.vertex_count == 0:
            return None
        low, high = self.bounds[:, 0], self.bounds[:, 1]
        parallel = np.abs(direction) < 1e-10
        outside = np.any(parallel & ((origin < low) | (origin > high)), axis=1)
        divisor = np.where(parallel, 1.0, direction)
        a = (low - origin) / divisor
        b = (high - origin) / divisor
        enter = np.max(np.where(parallel, -np.inf, np.minimum(a, b)), axis=1)
        leave = np.min(np.where(parallel, np.inf, np.maximum(a, b)), axis=1)
        candidates = np.flatnonzero(~outside & (leave >= np.maximum(enter, 0.0)) & (enter <= max_distance))

        best_index = None
        for index in candidates:
            start, end = self.vertex_offsets[index:index + 2]
            triangles = self.mesh.vertices[start:end, :3].reshape(-1, 3, 3)
            a, b, c = np.moveaxis(triangles, 1, 0)
            ab, ac = b - a, c - a
            p = np.cross(direction, ac)
            det = np.einsum("ij,ij->i", ab, p)
            valid = np.abs(det) > 1e-9
            inv = np.divide(1.0, det, out=np.zeros_like(det), where=valid)
            offset = origin - a
            u = np.einsum("ij,ij->i", offset, p) * inv
            q = np.cross(offset, ab)
            v = (q @ direction) * inv
            distance = np.einsum("ij,ij->i", ac, q) * inv
            hits = valid & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (distance >= 0.0)
            nearest = float(np.min(distance, where=hits, initial=np.inf))
            if nearest < max_distance:
                max_distance = nearest
                best_index = int(index)
        return best_index


def _sample_z_array(field: HeightField, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    rows, cols = field.values.shape
    gx = np.clip((xs + field.world_width_hu / 2.0) / field.world_width_hu * (cols - 1), 0.0, cols - 1.0)
    gy = np.clip((ys + field.world_height_hu / 2.0) / field.world_height_hu * (rows - 1), 0.0, rows - 1.0)
    x0 = np.minimum(np.floor(gx).astype(np.int32), max(0, cols - 2))
    y0 = np.minimum(np.floor(gy).astype(np.int32), max(0, rows - 2))
    x1 = np.minimum(x0 + 1, cols - 1)
    y1 = np.minimum(y0 + 1, rows - 1)
    fx = gx - x0
    fy = gy - y0
    v = field.values
    top = v[y0, x0] * (1.0 - fx) + v[y0, x1] * fx
    bot = v[y1, x0] * (1.0 - fx) + v[y1, x1] * fx
    return top * (1.0 - fy) + bot * fy


def _sample_z_scalar(field: HeightField, x: float, y: float) -> float:
    return float(_sample_z_array(field, np.array([x], dtype=np.float64), np.array([y], dtype=np.float64))[0])


def build_terrain_mesh(field: HeightField, *, max_dim: int = 513) -> TerrainMesh:
    """Build an indexed Z-up triangle mesh directly from ``field`` (Preview = Export)."""

    heights = np.asarray(field.values, dtype=np.float64)
    rows, cols = heights.shape
    step_r = max(1, (rows - 1 + max_dim - 2) // (max_dim - 1)) if rows > max_dim else 1
    step_c = max(1, (cols - 1 + max_dim - 2) // (max_dim - 1)) if cols > max_dim else 1
    r_idx = np.unique(np.append(np.arange(0, rows, step_r), rows - 1))
    c_idx = np.unique(np.append(np.arange(0, cols, step_c), cols - 1))
    z = heights[np.ix_(r_idx, c_idx)]
    nr, nc = z.shape

    xs = -field.world_width_hu / 2.0 + (c_idx / max(1, cols - 1)) * field.world_width_hu
    ys = -field.world_height_hu / 2.0 + (r_idx / max(1, rows - 1)) * field.world_height_hu
    xx, yy = np.meshgrid(xs, ys)

    # Smooth vertex normals in world HU
    sx = field.world_width_hu / max(1, nc - 1)
    sy = field.world_height_hu / max(1, nr - 1)
    dzdy, dzdx = np.gradient(z, sy, sx)
    nx = -dzdx
    ny = -dzdy
    nz = np.ones_like(z)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    # UV: u 0..1 west->east, v 0..1 north->south (matches north-up AppearanceImage & overlays)
    uu = (xx + field.world_width_hu / 2.0) / field.world_width_hu
    vv = 1.0 - (yy + field.world_height_hu / 2.0) / field.world_height_hu

    verts = np.stack([xx, yy, z, nx, ny, nz, uu, vv], axis=-1).reshape(-1, 8).astype(np.float32)

    rr = np.arange(nr - 1, dtype=np.uint32)
    cc = np.arange(nc - 1, dtype=np.uint32)
    g_r, g_c = np.meshgrid(rr, cc, indexing="ij")
    i00 = (g_r * nc + g_c).ravel()
    i10 = i00 + 1
    i01 = i00 + nc
    i11 = i01 + 1
    # Two CCW triangles per quad (when viewed from +Z)
    tris = np.empty(i00.size * 6, dtype=np.uint32)
    tris[0::6] = i00
    tris[1::6] = i10
    tris[2::6] = i11
    tris[3::6] = i00
    tris[4::6] = i11
    tris[5::6] = i01
    return TerrainMesh(
        vertices=np.ascontiguousarray(verts),
        indices=np.ascontiguousarray(tris),
        vertex_count=int(verts.shape[0]),
        index_count=int(tris.shape[0]),
        grid_shape=(int(nr), int(nc)),
    )


def build_terrain_mesh_row_patch(
    field: HeightField,
    affected_aabb: tuple[float, float, float, float] | None,
    *,
    max_dim: int = 513,
) -> TerrainRowPatch | None:
    """Build a bit-exact partial row-slice vertex buffer for in-place terrain VBO updates.

    Computes normals with 1-row padding so every updated vertex matches ``build_terrain_mesh``
    identically without rebuilding unchanged rows or regenerating triangle indices.
    """

    heights = np.asarray(field.values, dtype=np.float64)
    rows, cols = heights.shape
    if rows < 2 or cols < 2:
        return None
    step_r = max(1, (rows - 1 + max_dim - 2) // (max_dim - 1)) if rows > max_dim else 1
    step_c = max(1, (cols - 1 + max_dim - 2) // (max_dim - 1)) if cols > max_dim else 1
    r_idx = np.unique(np.append(np.arange(0, rows, step_r), rows - 1))
    c_idx = np.unique(np.append(np.arange(0, cols, step_c), cols - 1))
    nr, nc = int(r_idx.size), int(c_idx.size)
    ys_full = -field.world_height_hu / 2.0 + (r_idx / max(1, rows - 1)) * field.world_height_hu

    if affected_aabb is None:
        out_r0, out_r1 = 0, nr
    else:
        _min_x, min_y, _max_x, max_y = affected_aabb
        # Expand by 2 mesh rows so central-difference normals stay bit-identical to full mesh.
        idx_lo = int(np.searchsorted(ys_full, float(min_y), side="left"))
        idx_hi = int(np.searchsorted(ys_full, float(max_y), side="right"))
        out_r0 = max(0, idx_lo - 2)
        out_r1 = min(nr, idx_hi + 2)
        if out_r0 >= out_r1:
            return None

    pad_r0 = max(0, out_r0 - 1)
    pad_r1 = min(nr, out_r1 + 1)
    z_pad = heights[np.ix_(r_idx[pad_r0:pad_r1], c_idx)]
    sx = field.world_width_hu / max(1, nc - 1)
    sy = field.world_height_hu / max(1, nr - 1)
    if z_pad.shape[0] < 2:
        return None
    dzdy_pad, dzdx_pad = np.gradient(z_pad, sy, sx)
    sl = slice(out_r0 - pad_r0, out_r1 - pad_r0)
    z = z_pad[sl]
    nx = -dzdx_pad[sl]
    ny = -dzdy_pad[sl]
    nz = np.ones_like(z)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    xs = -field.world_width_hu / 2.0 + (c_idx / max(1, cols - 1)) * field.world_width_hu
    ys = ys_full[out_r0:out_r1]
    xx, yy = np.meshgrid(xs, ys)
    uu = (xx + field.world_width_hu / 2.0) / field.world_width_hu
    vv = 1.0 - (yy + field.world_height_hu / 2.0) / field.world_height_hu
    verts = np.ascontiguousarray(
        np.stack([xx, yy, z, nx, ny, nz, uu, vv], axis=-1).reshape(-1, 8).astype(np.float32)
    )
    byte_offset = int(out_r0) * nc * 8 * 4
    return TerrainRowPatch(
        vertices=verts,
        row_start=out_r0,
        row_end=out_r1,
        grid_shape=(nr, nc),
        byte_offset=byte_offset,
    )


def _append_box(
    out: list[np.ndarray],
    cx: float,
    cy: float,
    z0: float,
    wx: float,
    wy: float,
    hz: float,
    rgb: tuple[float, float, float],
) -> None:
    hx, hy = wx * 0.5, wy * 0.5
    x0, x1 = cx - hx, cx + hx
    y0, y1 = cy - hy, cy + hy
    z1 = z0 + hz
    r, g, b = rgb
    faces = (
        ((0, 0, 1), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)),
        ((0, -1, 0), (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)),
        ((0, 1, 0), (x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)),
        ((1, 0, 0), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)),
        ((-1, 0, 0), (x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)),
    )
    rows = []
    for n, p0, p1, p2, p3 in faces:
        for tri in ((p0, p1, p2), (p0, p2, p3)):
            for p in tri:
                rows.append((p[0], p[1], p[2], n[0], n[1], n[2], r, g, b))
    out.append(np.array(rows, dtype=np.float32))


def _append_cone(
    out: list[np.ndarray],
    cx: float,
    cy: float,
    z0: float,
    radius: float,
    height: float,
    sides: int,
    rgb: tuple[float, float, float],
    *,
    yaw_degrees: float = 0.0,
    aspect_y: float = 1.0,
) -> None:
    yaw = math.radians(yaw_degrees)
    cyaw, syaw = math.cos(yaw), math.sin(yaw)
    angles = np.linspace(0.0, 2.0 * math.pi, sides + 1)
    r, g, b = rgb
    apex = (cx, cy, z0 + height)
    nz = radius / math.hypot(radius, height)
    nr = height / math.hypot(radius, height)
    rows = []
    for i in range(sides):
        a0, a1 = float(angles[i]), float(angles[i + 1])
        am = 0.5 * (a0 + a1)
        lx0, ly0 = radius * math.cos(a0), radius * aspect_y * math.sin(a0)
        lx1, ly1 = radius * math.cos(a1), radius * aspect_y * math.sin(a1)
        p0 = (cx + lx0 * cyaw - ly0 * syaw, cy + lx0 * syaw + ly0 * cyaw, z0)
        p1 = (cx + lx1 * cyaw - ly1 * syaw, cy + lx1 * syaw + ly1 * cyaw, z0)
        lnx, lny = math.cos(am) * nr, math.sin(am) * nr
        nx, ny = lnx * cyaw - lny * syaw, lnx * syaw + lny * cyaw
        rows.append((p0[0], p0[1], p0[2], nx, ny, nz, r, g, b))
        rows.append((p1[0], p1[1], p1[2], nx, ny, nz, r, g, b))
        rows.append((apex[0], apex[1], apex[2], nx, ny, nz, r, g, b))
    out.append(np.array(rows, dtype=np.float32))


def _append_disc_ring(
    out: list[np.ndarray],
    field: HeightField,
    cx: float,
    cy: float,
    radius: float,
    thickness: float,
    z_offset: float,
    rgb: tuple[float, float, float],
    sides: int = 36,
    *,
    min_z_hu: float | None = None,
) -> None:
    angles = np.linspace(0.0, 2.0 * math.pi, sides + 1)
    r_in = max(8.0, radius - thickness)
    r_out = radius
    xs_in = cx + r_in * np.cos(angles)
    ys_in = cy + r_in * np.sin(angles)
    xs_out = cx + r_out * np.cos(angles)
    ys_out = cy + r_out * np.sin(angles)
    base_in = _sample_z_array(field, xs_in, ys_in)
    base_out = _sample_z_array(field, xs_out, ys_out)
    if min_z_hu is not None:
        base_in = np.maximum(base_in, float(min_z_hu))
        base_out = np.maximum(base_out, float(min_z_hu))
    zs_in = base_in + z_offset
    zs_out = base_out + z_offset
    r, g, b = rgb
    rows = []
    for i in range(sides):
        p00 = (xs_in[i], ys_in[i], zs_in[i])
        p10 = (xs_out[i], ys_out[i], zs_out[i])
        p11 = (xs_out[i + 1], ys_out[i + 1], zs_out[i + 1])
        p01 = (xs_in[i + 1], ys_in[i + 1], zs_in[i + 1])
        for tri in ((p00, p10, p11), (p00, p11, p01)):
            for p in tri:
                rows.append((p[0], p[1], p[2], 0.0, 0.0, 1.0, r, g, b))
    out.append(np.array(rows, dtype=np.float32))


def _concat_colored(chunks: list[np.ndarray]) -> ColoredMesh:
    if not chunks:
        empty = np.zeros((0, 9), dtype=np.float32)
        return ColoredMesh(empty, 0)
    verts = np.ascontiguousarray(np.vstack(chunks).astype(np.float32))
    return ColoredMesh(verts, int(verts.shape[0]))


def build_props_mesh(
    state: ProjectState,
    field: HeightField,
    profile: EmpiresStarterProfile,
) -> ColoredMesh:
    """Build batched 3D trees, rocks, and bushes at exact auto + manual prop positions."""

    placements = all_prop_placements(
        state,
        field,
        PropSettings(density=float(profile.prop_density), seed_offset=int(profile.prop_seed_offset)),
    )
    return build_prop_mesh(field, placements).mesh


def _build_single_prop_vertices(prop: ManualProp | PropPlacement, z_ground: float) -> np.ndarray:
    chunks: list[np.ndarray] = []
    z = float(z_ground) + float(prop.z_offset_hu)
    rad = float(_PROP_RADIUS.get(prop.kind_id, 100.0))
    style_count = variant_slot_count(prop.kind_id)
    style = prop.variant % style_count
    jitter = 0.88 + 0.24 * style / max(1, style_count - 1)
    yaw = float(prop.yaw_degrees)
    if prop.kind_id in ("tree", "tree_small"):
        scale = 1.0 if prop.kind_id == "tree" else 0.72
        trunk_h = 150.0 * scale * jitter
        trunk_w = max(18.0, rad * 0.22)
        _append_box(chunks, prop.x, prop.y, z - 8.0, trunk_w, trunk_w, trunk_h, (0.34, 0.24, 0.16))
        c_rad = rad * 1.15 * scale * jitter
        _append_cone(chunks, prop.x, prop.y, z + trunk_h * 0.55, c_rad, 240.0 * scale * jitter, 6, (0.16, 0.30, 0.12), yaw_degrees=yaw)
        _append_cone(chunks, prop.x, prop.y, z + trunk_h * 1.15, c_rad * 0.74, 210.0 * scale * jitter, 6, (0.21, 0.38, 0.15), yaw_degrees=yaw + 30.0)
    elif prop.kind_id in ("rock_large", "rock_medium", "cliff_rock"):
        scale = 1.18 if prop.kind_id == "cliff_rock" else (1.0 if prop.kind_id == "rock_large" else 0.72)
        tone = 0.38 * jitter
        # Slight oblong aspect so yaw rotation is visibly legible on 3D rocks
        _append_cone(chunks, prop.x, prop.y, z - 12.0, rad * 1.05 * scale, rad * 0.85 * scale, 5, (tone, tone * 0.98, tone * 0.94), yaw_degrees=yaw, aspect_y=0.72)
    else:  # bush
        _append_cone(chunks, prop.x, prop.y, z - 4.0, rad * 0.85, rad * 0.65, 5, (0.24, 0.36, 0.14), yaw_degrees=yaw, aspect_y=0.85)
    return np.concatenate(chunks).astype(np.float32, copy=False)


def build_prop_mesh(field: HeightField, placements: tuple[ManualProp | PropPlacement, ...]) -> PropMesh:
    xs = np.array([p.x for p in placements], dtype=np.float64)
    ys = np.array([p.y for p in placements], dtype=np.float64)
    zs = _sample_z_array(field, xs, ys)

    meshes: list[np.ndarray] = []
    bounds = []
    offsets = [0]
    for prop, z_ground in zip(placements, zs):
        vertices = _build_single_prop_vertices(prop, float(z_ground))
        meshes.append(vertices)
        bounds.append((vertices[:, :3].min(axis=0), vertices[:, :3].max(axis=0)))
        offsets.append(offsets[-1] + len(vertices))
    return PropMesh(_concat_colored(meshes), np.asarray(bounds), tuple(offsets))


def reground_prop_mesh_in_aabb(
    prop_mesh: PropMesh | None,
    field: HeightField,
    placements: tuple[ManualProp | PropPlacement, ...],
    affected_aabb: tuple[float, float, float, float] | None = None,
) -> PropMesh | None:
    """Fast local Z re-grounding for fallback/picking ``PropMesh`` inside ``affected_aabb``."""

    if (
        prop_mesh is None
        or affected_aabb is None
        or len(placements) != len(prop_mesh.bounds)
        or len(prop_mesh.vertex_offsets) != len(placements) + 1
    ):
        return build_prop_mesh(field, placements)
    if not placements:
        return prop_mesh
    pad = 128.0
    x0 = min(float(affected_aabb[0]), float(affected_aabb[2])) - pad
    y0 = min(float(affected_aabb[1]), float(affected_aabb[3])) - pad
    x1 = max(float(affected_aabb[0]), float(affected_aabb[2])) + pad
    y1 = max(float(affected_aabb[1]), float(affected_aabb[3])) + pad
    affected = [
        i for i, p in enumerate(placements)
        if x0 <= float(p.x) <= x1 and y0 <= float(p.y) <= y1
    ]
    if not affected:
        return prop_mesh
    xs = np.array([placements[i].x for i in affected], dtype=np.float64)
    ys = np.array([placements[i].y for i in affected], dtype=np.float64)
    zs = _sample_z_array(field, xs, ys)
    verts = prop_mesh.mesh.vertices.copy()
    bounds = prop_mesh.bounds.copy()
    for i, z_ground in zip(affected, zs):
        start, end = prop_mesh.vertex_offsets[i], prop_mesh.vertex_offsets[i + 1]
        pv = _build_single_prop_vertices(placements[i], float(z_ground))
        if len(pv) != (end - start):
            return build_prop_mesh(field, placements)
        verts[start:end] = pv
        bounds[i, 0] = pv[:, :3].min(axis=0)
        bounds[i, 1] = pv[:, :3].max(axis=0)
    return PropMesh(
        ColoredMesh(np.ascontiguousarray(verts, dtype=np.float32), int(verts.shape[0])),
        bounds,
        prop_mesh.vertex_offsets,
    )


def build_gameplay_markers_mesh(
    state: ProjectState,
    field: HeightField,
    *,
    include_scale_boxes: bool = True,
    starter_scale_boxes: ColoredMesh | None = None,
) -> ColoredMesh:
    """Build 3D gameplay helpers and concentric double pad rings for bases, plots, resources, and junctions.

    Inner solid ring = 100% flat build pad; outer dashed ring = real harmonic smoothing run-out
    (``reach_scale``) from ``core/terrain/geology.py``.
    """

    chunks: list[np.ndarray] = []
    # Bases + optional fallback scale boxes + beacon spire + concentric double pad rings
    for faction_key, base, rgb, accent in (
        ("BE", state.be_base, (0.30, 0.58, 0.90), (0.46, 0.72, 0.96)),
        ("NF", state.nf_base, (0.86, 0.34, 0.34), (0.94, 0.52, 0.48)),
    ):
        if base is None:
            continue
        z = _sample_z_scalar(field, base.x, base.y)
        sign = 1.0 if faction_key == "BE" else -1.0
        if include_scale_boxes and starter_scale_boxes is None:
            # Command Vehicle + Barracks + Vehicle Factory scale volumes (standalone fallback)
            _append_box(chunks, base.x, base.y, z, 240.0, 160.0, 140.0, rgb)
            _append_box(chunks, base.x + sign * 420.0, base.y + 420.0, _sample_z_scalar(field, base.x + sign * 420.0, base.y + 420.0), 460.0, 280.0, 210.0, accent)
            _append_box(chunks, base.x + sign * 420.0, base.y - 460.0, _sample_z_scalar(field, base.x + sign * 420.0, base.y - 460.0), 540.0, 360.0, 240.0, accent)
        # Tall beacon spire above CV roof so base positions read clearly from overview altitude
        spire_base_z = z + (240.0 if not include_scale_boxes else 140.0)
        _append_cone(chunks, base.x, base.y, spire_base_z, 40.0, 520.0, 4, rgb)
        radii = pad_ring_radii_for_state(state, "BASE", faction_key)
        if radii is not None:
            append_pad_double_rings(
                chunks, field, base.x, base.y, radii.flat_radius_hu, radii.smoothing_radius_hu,
                rgb, solid_thickness=16.0, dashed_thickness=10.0, z_offset=12.0,
            )

    if include_scale_boxes and starter_scale_boxes is not None and starter_scale_boxes.vertex_count > 0:
        chunks.append(starter_scale_boxes.vertices)

    # Resources (optional fallback crystal + concentric double pad rings; gold tint for +50% nodes)
    for resource in state.resources:
        z = _sample_z_scalar(field, resource.x, resource.y)
        high_val = float(resource.value_multiplier) > 1.01
        box_rgb = (0.82, 0.64, 0.22) if high_val else (0.30, 0.72, 0.50)
        spire_rgb = (0.94, 0.78, 0.30) if high_val else (0.40, 0.82, 0.58)
        ring_rgb = (0.88, 0.72, 0.28) if high_val else (0.34, 0.76, 0.54)
        if include_scale_boxes:
            _append_box(chunks, resource.x, resource.y, z, 220.0, 220.0, 140.0, box_rgb)
            _append_cone(chunks, resource.x, resource.y, z + 140.0, 62.0 if high_val else 58.0, 380.0 if high_val else 300.0, 4, spire_rgb)
        else:
            _append_cone(chunks, resource.x, resource.y, z + 160.0, 36.0 if high_val else 32.0, 240.0 if high_val else 190.0, 4, spire_rgb)
        radii = pad_ring_radii_for_state(state, "RESOURCE", resource.resource_id)
        if radii is not None:
            append_pad_double_rings(
                chunks, field, resource.x, resource.y, radii.flat_radius_hu, radii.smoothing_radius_hu,
                ring_rgb, solid_thickness=14.0, dashed_thickness=8.0, z_offset=12.0,
            )

    # Adjacent flat Barracks spots planned beside resource nodes
    from core.build_plots import resource_barracks_pads

    r_scale, out_scale = style_pad_reach_params(state.terrain_settings.style, isolated_auto=False)
    for _resource, pad_center, pad_radius in resource_barracks_pads(state):
        flat_r = float(pad_radius)
        smooth_r = harmonic_pad_smoothing_radius_hu(flat_r, reach_scale=r_scale, outward_scale=out_scale)
        append_pad_double_rings(
            chunks, field, pad_center.x, pad_center.y, flat_r, smooth_r,
            (0.34, 0.66, 0.84), solid_thickness=12.0, dashed_thickness=8.0, z_offset=14.0,
        )

    # Build plots (concentric double rings)
    for plot in state.build_plots:
        rgb = (0.32, 0.60, 0.92) if plot.faction is Faction.BE else (0.88, 0.38, 0.38) if plot.faction is Faction.NF else (0.36, 0.70, 0.88)
        radii = pad_ring_radii_for_state(state, "BUILD_PLOT", plot.plot_id)
        if radii is not None:
            append_pad_double_rings(
                chunks, field, plot.x, plot.y, radii.flat_radius_hu, radii.smoothing_radius_hu,
                rgb, solid_thickness=15.0, dashed_thickness=9.0, z_offset=16.0,
            )

    # Junctions (sleek muted lavender-slate beacon + architectural concentric rings)
    junc_rgb = (0.62, 0.48, 0.80)
    for junction in state.junctions:
        append_junction_beacon(chunks, field, junction.x, junction.y, junc_rgb)
        radii = pad_ring_radii_for_state(state, "JUNCTION", junction.junction_id)
        if radii is not None:
            append_pad_double_rings(
                chunks, field, junction.x, junction.y, radii.flat_radius_hu, radii.smoothing_radius_hu,
                junc_rgb, solid_thickness=14.0, dashed_thickness=8.0, z_offset=15.0,
            )

    return _concat_colored(chunks)


def build_routes_mesh(state: ProjectState, field: HeightField) -> ColoredMesh:
    """Build 3D route ribbons floating slightly above terrain height along every route polyline."""

    chunks: list[np.ndarray] = []
    for route in state.routes:
        if len(route.points) < 2:
            continue
        rgb = (0.88, 0.62, 0.30) if route.route_type is RouteType.MAIN else (0.78, 0.70, 0.40)
        half_w = 26.0 if route.route_type is RouteType.MAIN else 16.0
        # Densify along segments so ribbon hugs terrain smoothly
        dense: list[tuple[float, float]] = []
        for a, b in zip(route.points, route.points[1:]):
            dist = math.hypot(b.x - a.x, b.y - a.y)
            steps = max(1, int(math.ceil(dist / 256.0)))
            for s in range(steps):
                t = s / steps
                dense.append((a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t))
        dense.append((route.points[-1].x, route.points[-1].y))
        if len(dense) < 2:
            continue
        pts = np.array(dense, dtype=np.float64)
        zs = _sample_z_array(field, pts[:, 0], pts[:, 1]) + 22.0
        rows = []
        r, g, b = rgb
        for i in range(len(dense) - 1):
            ax, ay, az = float(pts[i, 0]), float(pts[i, 1]), float(zs[i])
            bx, by, bz = float(pts[i + 1, 0]), float(pts[i + 1, 1]), float(zs[i + 1])
            dx, dy = bx - ax, by - ay
            length = math.hypot(dx, dy)
            if length <= 1e-6:
                continue
            nx, ny = -dy / length * half_w, dx / length * half_w
            p00 = (ax - nx, ay - ny, az)
            p10 = (ax + nx, ay + ny, az)
            p11 = (bx + nx, by + ny, bz)
            p01 = (bx - nx, by - ny, bz)
            for tri in ((p00, p10, p11), (p00, p11, p01)):
                for p in tri:
                    rows.append((p[0], p[1], p[2], 0.0, 0.0, 1.0, r, g, b))
        if rows:
            chunks.append(np.array(rows, dtype=np.float32))
    return _concat_colored(chunks)


def _vista_openings_for_state(state: ProjectState, field: HeightField) -> tuple[VistaOpening, ...]:
    """Return deterministic vista openings matching ``source.empires_starter`` (Preview = Export)."""

    if state.terrain_settings.style not in (TerrainStyle.CANYON, TerrainStyle.HIGHLANDS, TerrainStyle.MESA, TerrainStyle.MOUNTAIN_FORTRESS):
        return ()
    base_pts = tuple(Point2D(b.x, b.y) for b in (state.be_base, state.nf_base) if b is not None)
    return canyon_vista_openings(field.world_width_hu, field.world_height_hu, state.seed, base_points=base_pts)


def build_horizon_mesh(
    state: ProjectState,
    field: HeightField,
    *,
    include_water: bool = True,
    precomputed_ring_patches: tuple | None = None,
) -> ColoredMesh:
    """Build either the deterministic 3D-skybox mountain ring (ROCK_EDGE) or fortified border walls."""

    chunks: list[np.ndarray] = []
    if state.border_style is BorderStyle.FORTIFIED_WALL:
        hw, hh = field.world_width_hu / 2.0, field.world_height_hu / 2.0
        z_min = float(field.values.min()) - 128.0
        wall_h = max(1400.0, float(field.values.max()) - z_min + 512.0)
        thick = 256.0
        rgb = (0.38, 0.42, 0.46)
        _append_box(chunks, 0.0, hh + thick * 0.5, z_min, field.world_width_hu + 2 * thick, thick, wall_h, rgb)
        _append_box(chunks, 0.0, -hh - thick * 0.5, z_min, field.world_width_hu + 2 * thick, thick, wall_h, rgb)
        _append_box(chunks, hw + thick * 0.5, 0.0, z_min, thick, field.world_height_hu, wall_h, rgb)
        _append_box(chunks, -hw - thick * 0.5, 0.0, z_min, thick, field.world_height_hu, wall_h, rgb)
        return _concat_colored(chunks)

    # Exact deterministic 3D skybox mountain/ocean ring (D-139) in full world scale.
    terrain_res = state.terrain_result
    water_level = terrain_res.water_level_hu if terrain_res is not None else None
    open_edges = terrain_res.open_water_edges if terrain_res is not None else ()
    if precomputed_ring_patches is not None:
        ring, preview_patches = precomputed_ring_patches
    else:
        from core.terrain.skybox_ring import SkyboxRingSettings

        openings = _vista_openings_for_state(state, field)
        h_mode = "cloud_abyss" if state.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS else "mountain_ring"
        ring, preview_patches = build_skybox_ring_preview_patches(
            field,
            seed=state.seed,
            settings=SkyboxRingSettings(horizon_mode=h_mode),
            openings=openings,
            water_level_hu=water_level,
            open_water_edges=open_edges,
            include_props=False,
        )
    rows = []
    # Vertical perimeter rock skirt closing closed cliff edges (omitted along open-ocean edges).
    z_floor = min(float(field.values.min()), ring.min_z_hu) - 600.0
    h_vals = field.values
    nrows, ncols = h_vals.shape
    xs_edge = np.linspace(-field.world_width_hu / 2.0, field.world_width_hu / 2.0, ncols)
    ys_edge = np.linspace(-field.world_height_hu / 2.0, field.world_height_hu / 2.0, nrows)
    skirt_rgb = (0.34, 0.35, 0.36)
    open_set = set(open_edges)
    def _add_skirt(x_arr, y_arr, z_arr, nrm):
        for i in range(len(z_arr) - 1):
            p0 = (float(x_arr[i]), float(y_arr[i]), float(z_arr[i]))
            p1 = (float(x_arr[i + 1]), float(y_arr[i + 1]), float(z_arr[i + 1]))
            if water_level is not None and p0[2] <= float(water_level) + 16.0 and p1[2] <= float(water_level) + 16.0:
                continue
            b0 = (p0[0], p0[1], z_floor)
            b1 = (p1[0], p1[1], z_floor)
            for tri in ((p0, b0, b1), (p0, b1, p1)):
                for p in tri:
                    rows.append((p[0], p[1], p[2], nrm[0], nrm[1], nrm[2], *skirt_rgb))
    if "south" not in open_set:
        _add_skirt(xs_edge, np.full(ncols, -field.world_height_hu / 2.0), h_vals[0, :], (0.0, -1.0, 0.0))
    if "north" not in open_set:
        _add_skirt(xs_edge, np.full(ncols, field.world_height_hu / 2.0), h_vals[-1, :], (0.0, 1.0, 0.0))
    if "west" not in open_set:
        _add_skirt(np.full(nrows, -field.world_width_hu / 2.0), ys_edge, h_vals[:, 0], (-1.0, 0.0, 0.0))
    if "east" not in open_set:
        _add_skirt(np.full(nrows, field.world_width_hu / 2.0), ys_edge, h_vals[:, -1], (1.0, 0.0, 0.0))
    # Continuous 3D ocean surface plane at exact water_level_hu across main map + 3D skybox ocean!
    if include_water and water_level is not None:
        tropical = state.terrain_settings.style.value == "ISLANDS"
        wr, wg, wb = (0.10, 0.44, 0.56) if tropical else (0.09, 0.30, 0.44)
        wx0, wx1 = -ring.outer_half_x_hu, ring.outer_half_x_hu
        wy0, wy1 = -ring.outer_half_y_hu, ring.outer_half_y_hu
        # Subdivide water plane so fog & horizon shading stay smooth across 60k HU.
        w_xs = np.linspace(wx0, wx1, 16)
        w_ys = np.linspace(wy0, wy1, 16)
        wz = float(water_level)
        for iy in range(len(w_ys) - 1):
            for ix in range(len(w_xs) - 1):
                p00 = (float(w_xs[ix]), float(w_ys[iy]), wz, 0.0, 0.0, 1.0, wr, wg, wb)
                p10 = (float(w_xs[ix + 1]), float(w_ys[iy]), wz, 0.0, 0.0, 1.0, wr, wg, wb)
                p11 = (float(w_xs[ix + 1]), float(w_ys[iy + 1]), wz, 0.0, 0.0, 1.0, wr, wg, wb)
                p01 = (float(w_xs[ix]), float(w_ys[iy + 1]), wz, 0.0, 0.0, 1.0, wr, wg, wb)
                rows.extend((p00, p10, p11, p00, p11, p01))
    if rows:
        chunks.append(np.array(rows, dtype=np.float32))
    # Vectorized isotropic subdivided horizon ring matching warm canyon rock/meadow blend palette.
    grass_rgb = np.array((0.28, 0.37, 0.19), dtype=np.float32)
    rock_rgb = np.array((0.46, 0.41, 0.36), dtype=np.float32)
    for patch in preview_patches:
        xx, yy = np.meshgrid(patch.xs_hu, patch.ys_hu)
        zz = patch.heights_hu
        nrm = patch.normals
        aa = patch.alpha_0_1[..., None]
        col = grass_rgb * (np.float32(1.0) - aa) + rock_rgb * aa
        ring_lift = np.float32(1.0 if patch.ring_index == 1 else 1.06 if patch.ring_index == 2 else 1.12)
        col = np.clip(col * ring_lift, 0.0, 1.0)
        grid = np.empty((zz.shape[0], zz.shape[1], 9), dtype=np.float32)
        grid[..., 0] = xx
        grid[..., 1] = yy
        grid[..., 2] = zz
        grid[..., 3:6] = nrm
        grid[..., 6:9] = col
        p00 = grid[:-1, :-1]
        p10 = grid[:-1, 1:]
        p11 = grid[1:, 1:]
        p01 = grid[1:, :-1]
        chunks.append(np.stack((p00, p10, p11, p00, p11, p01), axis=2).reshape(-1, 9))
    return _concat_colored(chunks)


def build_textured_horizon_mesh(
    state: ProjectState,
    field: HeightField,
    *,
    border_alpha_field: HeightField | None = None,
    precomputed_ring_patches: tuple | None = None,
) -> HorizonTerrainMesh:
    """Build the isotropic subdivided 3D-skybox mountain ring + cliff skirt with exact blend alpha (D-158)."""

    if state.border_style is BorderStyle.FORTIFIED_WALL or not getattr(state, "skybox_3d_enabled", True):
        return HorizonTerrainMesh(np.zeros((0, 7), dtype=np.float32), 0)

    terrain_res = state.terrain_result
    water_level = terrain_res.water_level_hu if terrain_res is not None else None
    open_edges = terrain_res.open_water_edges if terrain_res is not None else ()
    if precomputed_ring_patches is not None:
        ring, preview_patches = precomputed_ring_patches
    else:
        from core.terrain.skybox_ring import DEFAULT_RIDGE_HEIGHT_HU, SkyboxRingSettings

        openings = _vista_openings_for_state(state, field)
        ring_cfg = SkyboxRingSettings(
            ridge_height_hu=DEFAULT_RIDGE_HEIGHT_HU * float(getattr(state, "skybox_3d_ridge_scale", 1.0)),
            inner_ring_power=int(getattr(state, "skybox_3d_inner_power", 3)),
            horizon_mode=(
                "cloud_abyss"
                if state.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS
                else "mountain_ring"
            ),
        )
        ring, preview_patches = build_skybox_ring_preview_patches(
            field,
            seed=state.seed,
            settings=ring_cfg,
            openings=openings,
            water_level_hu=water_level,
            open_water_edges=open_edges,
            border_alpha_field=border_alpha_field,
            include_props=False,
        )
    chunks: list[np.ndarray] = []
    skirt_rows: list[tuple[float, float, float, float, float, float, float]] = []
    # Vertical perimeter skirt closing closed cliff edges (matches local rock alpha on open-sea/vista borders).
    z_floor = min(float(field.values.min()), ring.min_z_hu) - 600.0
    h_vals = field.values
    nrows, ncols = h_vals.shape
    xs_edge = np.linspace(-field.world_width_hu / 2.0, field.world_width_hu / 2.0, ncols)
    ys_edge = np.linspace(-field.world_height_hu / 2.0, field.world_height_hu / 2.0, nrows)
    open_set = set(open_edges)
    gy_b, gx_b = np.gradient(
        h_vals,
        field.world_height_hu / max(nrows - 1, 1),
        field.world_width_hu / max(ncols - 1, 1),
    )
    nx_b, ny_b, nz_b = -gx_b, -gy_b, np.ones_like(h_vals)
    inv_b = 1.0 / np.sqrt(nx_b * nx_b + ny_b * ny_b + nz_b * nz_b)
    nx_b, ny_b, nz_b = nx_b * inv_b, ny_b * inv_b, nz_b * inv_b
    slope_b = np.degrees(np.arctan(np.hypot(gx_b, gy_b)))
    if open_set:
        skirt_alpha_grid = np.clip((slope_b - 18.0) / 18.0, 0.0, 1.0)
    else:
        floor_z = float(np.percentile(h_vals, 20.0))
        high_edge = np.clip((h_vals - (floor_z + 320.0)) / 360.0, 0.0, 1.0)
        skirt_alpha_grid = np.maximum(high_edge, np.clip((slope_b - 18.0) / 18.0, 0.0, 1.0))
    if border_alpha_field is not None and border_alpha_field.values.shape == h_vals.shape:
        # Preserve exact exported cliff rock alpha along the perimeter skirt (Preview = Export).
        skirt_alpha_grid = np.maximum(
            skirt_alpha_grid,
            np.clip(np.asarray(border_alpha_field.values, dtype=np.float64), 0.0, 1.0),
        )
    if open_set and water_level is not None:
        skirt_alpha_grid = np.where(h_vals <= float(water_level) + 56.0, 0.0, skirt_alpha_grid)

    def _add_skirt(
        x_arr: np.ndarray,
        y_arr: np.ndarray,
        z_arr: np.ndarray,
        a_arr: np.ndarray,
        nx_arr: np.ndarray,
        ny_arr: np.ndarray,
        nz_arr: np.ndarray,
    ) -> None:
        for i in range(len(z_arr) - 1):
            z0, z1 = float(z_arr[i]), float(z_arr[i + 1])
            if water_level is not None and z0 <= float(water_level) + 16.0 and z1 <= float(water_level) + 16.0:
                continue
            p0 = (float(x_arr[i]), float(y_arr[i]), z0 - 2.0)
            p1 = (float(x_arr[i + 1]), float(y_arr[i + 1]), z1 - 2.0)
            b0 = (p0[0], p0[1], z_floor)
            b1 = (p1[0], p1[1], z_floor)
            n0 = (float(nx_arr[i]), float(ny_arr[i]), float(nz_arr[i]))
            n1 = (float(nx_arr[i + 1]), float(ny_arr[i + 1]), float(nz_arr[i + 1]))
            a0, a1 = float(a_arr[i]), float(a_arr[i + 1])
            for tri in (
                ((p0, n0, a0), (b0, n0, a0), (b1, n1, a1)),
                ((p0, n0, a0), (b1, n1, a1), (p1, n1, a1)),
            ):
                for p, nrm, a in tri:
                    skirt_rows.append((p[0], p[1], p[2], nrm[0], nrm[1], nrm[2], a))

    is_cloud_abyss_style = state.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS
    if not is_cloud_abyss_style:
        if "south" not in open_set:
            _add_skirt(xs_edge, np.full(ncols, -field.world_height_hu / 2.0), h_vals[0, :], skirt_alpha_grid[0, :], nx_b[0, :], ny_b[0, :], nz_b[0, :])
        if "north" not in open_set:
            _add_skirt(xs_edge, np.full(ncols, field.world_height_hu / 2.0), h_vals[-1, :], skirt_alpha_grid[-1, :], nx_b[-1, :], ny_b[-1, :], nz_b[-1, :])
        if "west" not in open_set:
            _add_skirt(np.full(nrows, -field.world_width_hu / 2.0), ys_edge, h_vals[:, 0], skirt_alpha_grid[:, 0], nx_b[:, 0], ny_b[:, 0], nz_b[:, 0])
        if "east" not in open_set:
            _add_skirt(np.full(nrows, field.world_width_hu / 2.0), ys_edge, h_vals[:, -1], skirt_alpha_grid[:, -1], nx_b[:, -1], ny_b[:, -1], nz_b[:, -1])
    if skirt_rows:
        chunks.append(np.asarray(skirt_rows, dtype=np.float32))

    # Vectorized isotropic subdivided patches: ~1:1 square quads with crisp rock stratification,
    # continuous shared edge vertices & normals, and zero stretched-quad striping.
    for patch in preview_patches:
        xx, yy = np.meshgrid(patch.xs_hu, patch.ys_hu)
        zz = patch.heights_hu
        grid = np.empty((zz.shape[0], zz.shape[1], 7), dtype=np.float32)
        grid[..., 0] = xx
        grid[..., 1] = yy
        grid[..., 2] = zz
        grid[..., 3:6] = patch.normals
        grid[..., 6] = patch.alpha_0_1
        p00 = grid[:-1, :-1]
        p10 = grid[:-1, 1:]
        p11 = grid[1:, 1:]
        p01 = grid[1:, :-1]
        chunks.append(np.stack((p00, p10, p11, p00, p11, p01), axis=2).reshape(-1, 7))

    if not chunks:
        return HorizonTerrainMesh(np.zeros((0, 7), dtype=np.float32), 0)
    arr = np.ascontiguousarray(np.vstack(chunks), dtype=np.float32)
    return HorizonTerrainMesh(arr, int(arr.shape[0]))


def build_water_mesh(state: ProjectState, field: HeightField) -> WaterMesh | None:
    """Build a continuous ocean mesh across main map (high-res shoreline depth) + 3D skybox horizon."""

    terrain_res = state.terrain_result
    water_level = terrain_res.water_level_hu if terrain_res is not None else None
    if water_level is None:
        return None
    open_edges = terrain_res.open_water_edges if terrain_res is not None else ()
    openings = _vista_openings_for_state(state, field)
    ring = generate_skybox_ring(
        field,
        seed=state.seed,
        openings=openings,
        water_level_hu=water_level,
        open_water_edges=open_edges,
        include_props=False,
    )
    wl = float(water_level)
    tropical = state.terrain_settings.style.value in ("ISLANDS", "COAST")
    hw, hh = field.world_width_hu / 2.0, field.world_height_hu / 2.0
    ow, oh = float(ring.outer_half_x_hu), float(ring.outer_half_y_hu)

    chunks: list[np.ndarray] = []

    def _emit_grid(xs: np.ndarray, ys: np.ndarray, depths: np.ndarray) -> None:
        xx, yy = np.meshgrid(xs, ys)
        zz = np.full_like(xx, wl, dtype=np.float32)
        g = np.stack([xx, yy, zz, depths], axis=-1).astype(np.float32)
        p00 = g[:-1, :-1]
        p10 = g[:-1, 1:]
        p11 = g[1:, 1:]
        p01 = g[1:, :-1]
        tris = np.stack([p00, p10, p11, p00, p11, p01], axis=2).reshape(-1, 4)
        chunks.append(tris)

    def _outward_stops(start: float, end: float) -> np.ndarray:
        """Non-uniform samples dense near the map boundary and coarser toward the horizon."""

        span = end - start
        if abs(span) <= 1.0:
            return np.array([start, end], dtype=np.float64)
        # Dense near-shoreline clustering prevents coarse triangular depth streaks along lateral beaches.
        u = np.linspace(0.0, 1.0, 19, dtype=np.float64)
        return start + span * np.power(u, 2.35)

    def _sample_ocean_depth(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        xx, yy = np.meshgrid(xs, ys)
        on_main = (np.abs(xx) <= hw + 1e-3) & (np.abs(yy) <= hh + 1e-3)
        ring_z = ring.sample_heights(xx, yy, default_z=wl - 260.0)
        if np.any(on_main):
            main_z = _sample_z_array(field, xx[on_main], yy[on_main])
            ring_z[on_main] = main_z
        return np.clip(wl - ring_z, -64.0, 1024.0).astype(np.float32)

    # 1) Main map water grid (128x128 so shoreline depth & surf foam hug every beach smoothly).
    in_nx = min(129, max(33, field.grid_width))
    in_ny = min(129, max(33, field.grid_height))
    in_xs = np.linspace(-hw, hw, in_nx, dtype=np.float64)
    in_ys = np.linspace(-hh, hh, in_ny, dtype=np.float64)
    ixx, iyy = np.meshgrid(in_xs, in_ys)
    ground_z = _sample_z_array(field, ixx.ravel(), iyy.ravel()).reshape(in_ny, in_nx)
    # Keep negative depths intact (clamped to -64) so interpolation across the shoreline stays sharp.
    in_depth = np.clip(wl - ground_z, -64.0, 1024.0).astype(np.float32)
    _emit_grid(in_xs, in_ys, in_depth)

    # 2) Outer 3D-skybox ocean strips sharing exact boundary vertices & continuous depths with the main map.
    west_xs = _outward_stops(-hw, -ow)[::-1]
    east_xs = _outward_stops(hw, ow)
    south_ys = _outward_stops(-hh, -oh)[::-1]
    north_ys = _outward_stops(hh, oh)
    full_xs = np.concatenate((west_xs[:-1], in_xs, east_xs[1:]))

    for sxs, sys_ in (
        (full_xs, south_ys),  # south ocean (shared exact vertices along y = -hh)
        (full_xs, north_ys),  # north ocean (shared exact vertices along y = +hh)
        (west_xs, in_ys),     # west ocean (shared exact vertices along x = -hw)
        (east_xs, in_ys),     # east ocean (shared exact vertices along x = +hw)
    ):
        if len(sxs) >= 2 and len(sys_) >= 2 and float(sxs[-1] - sxs[0]) > 1.0 and float(sys_[-1] - sys_[0]) > 1.0:
            _emit_grid(sxs, sys_, _sample_ocean_depth(sxs, sys_))

    verts = np.ascontiguousarray(np.vstack(chunks).astype(np.float32))
    return WaterMesh(verts, int(verts.shape[0]), wl, tropical)


def build_brush_ring_mesh(
    field: HeightField,
    rings: tuple[tuple, ...],
    *,
    min_z_hu: float | None = None,
    z_scale: float = 1.0,
) -> ColoredMesh:
    """Build 3D terrain-hugging cursor/brush rings ``(cx, cy, radius_hu, rgb[, yaw_deg])``."""

    inv_z = 1.0 / max(1.0, float(z_scale))
    chunks: list[np.ndarray] = []
    for item in rings:
        cx, cy, radius, rgb = item[0], item[1], item[2], item[3]
        yaw_deg = item[4] if len(item) >= 5 else None
        thickness = max(10.0, min(36.0, radius * 0.042))
        _append_disc_ring(chunks, field, cx, cy, max(48.0, radius), thickness, 26.0 * inv_z, rgb, sides=56, min_z_hu=min_z_hu)
        z = _sample_z_scalar(field, cx, cy)
        if min_z_hu is not None:
            z = max(z, float(min_z_hu))
        _append_cone(chunks, cx, cy, z + 10.0 * inv_z, max(10.0, thickness * 0.45), max(32.0, thickness * 1.1) * inv_z, 4, rgb)
        if yaw_deg is not None:
            rad_y = math.radians(float(yaw_deg))
            dx, dy = math.cos(rad_y), math.sin(rad_y)
            tip_dist = max(100.0, radius * 1.20)
            tip_x, tip_y = cx + dx * tip_dist, cy + dy * tip_dist
            tz = _sample_z_scalar(field, tip_x, tip_y)
            arrow_rgb = (0.96, 0.80, 0.34)
            nx, ny = -dy * 6.0, dx * 6.0
            shaft_z_off = 24.0 * inv_z
            a0 = (cx + dx * (radius * 0.55) - nx, cy + dy * (radius * 0.55) - ny, z + shaft_z_off)
            a1 = (cx + dx * (radius * 0.55) + nx, cy + dy * (radius * 0.55) + ny, z + shaft_z_off)
            b1 = (tip_x + nx, tip_y + ny, tz + shaft_z_off)
            b0 = (tip_x - nx, tip_y - ny, tz + shaft_z_off)
            r, g, b = arrow_rgb
            shaft = [
                (*p, 0.0, 0.0, 1.0, r, g, b)
                for tri in ((a0, a1, b1), (a0, b1, b0))
                for p in tri
            ]
            chunks.append(np.array(shaft, dtype=np.float32))
    return _concat_colored(chunks)


def build_polyline_ribbon_mesh(
    field: HeightField,
    points: tuple[tuple[float, float], ...],
    rgb: tuple[float, float, float],
    *,
    half_width_hu: float = 48.0,
    z_offset_hu: float = 30.0,
) -> ColoredMesh:
    """Build a single terrain-hugging 3D ribbon (e.g., live route draft preview)."""

    if len(points) < 2:
        return ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
    dense: list[tuple[float, float]] = []
    for (ax, ay), (bx, by) in zip(points, points[1:]):
        dist = math.hypot(bx - ax, by - ay)
        steps = max(1, int(math.ceil(dist / 256.0)))
        for s in range(steps):
            t = s / steps
            dense.append((ax + (bx - ax) * t, ay + (by - ay) * t))
    dense.append(points[-1])
    pts = np.array(dense, dtype=np.float64)
    zs = _sample_z_array(field, pts[:, 0], pts[:, 1]) + z_offset_hu
    rows = []
    r, g, b = rgb
    for i in range(len(dense) - 1):
        ax, ay, az = float(pts[i, 0]), float(pts[i, 1]), float(zs[i])
        bx, by, bz = float(pts[i + 1, 0]), float(pts[i + 1, 1]), float(zs[i + 1])
        dx, dy = bx - ax, by - ay
        length = math.hypot(dx, dy)
        if length <= 1e-6:
            continue
        nx, ny = -dy / length * half_width_hu, dx / length * half_width_hu
        p00 = (ax - nx, ay - ny, az)
        p10 = (ax + nx, ay + ny, az)
        p11 = (bx + nx, by + ny, bz)
        p01 = (bx - nx, by - ny, bz)
        for tri in ((p00, p10, p11), (p00, p11, p01)):
            for p in tri:
                rows.append((p[0], p[1], p[2], 0.0, 0.0, 1.0, r, g, b))
    if not rows:
        return ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
    return _concat_colored([np.array(rows, dtype=np.float32)])


def build_sightline_beam_mesh(
    field: HeightField,
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    *,
    clear: bool,
    obstruction_xy: tuple[float, float] | None = None,
    eye_height_hu: float = 64.0,
) -> ColoredMesh:
    """Build a 3D straight-line sightline beam + endpoint posts (+ red obstruction pillar if blocked)."""

    chunks: list[np.ndarray] = []
    sx, sy = start_xy
    ex, ey = end_xy
    sz = _sample_z_scalar(field, sx, sy)
    ez = _sample_z_scalar(field, ex, ey)
    rgb = (0.35, 0.94, 0.56) if clear else (0.98, 0.36, 0.36)

    # Endpoint vertical posts
    _append_box(chunks, sx, sy, sz, 48.0, 48.0, eye_height_hu + 180.0, (0.95, 0.97, 1.0))
    _append_box(chunks, ex, ey, ez, 48.0, 48.0, eye_height_hu + 180.0, (0.95, 0.97, 1.0))

    dx, dy = ex - sx, ey - sy
    dist = math.hypot(dx, dy)
    if dist > 1e-3:
        nx, ny = -dy / dist * 26.0, dx / dist * 26.0
        a0 = (sx - nx, sy - ny, sz + eye_height_hu)
        a1 = (sx + nx, sy + ny, sz + eye_height_hu)
        b1 = (ex + nx, ey + ny, ez + eye_height_hu)
        b0 = (ex - nx, ey - ny, ez + eye_height_hu)
        r, g, b = rgb
        beam = []
        # Horizontal ribbon + vertical fin so the beam is clearly visible from any 3D angle
        for tri in ((a0, a1, b1), (a0, b1, b0)):
            for p in tri:
                beam.append((p[0], p[1], p[2], 0.0, 0.0, 1.0, r, g, b))
        v0 = (sx, sy, sz + eye_height_hu - 22.0)
        v1 = (sx, sy, sz + eye_height_hu + 22.0)
        v2 = (ex, ey, ez + eye_height_hu + 22.0)
        v3 = (ex, ey, ez + eye_height_hu - 22.0)
        for tri in ((v0, v1, v2), (v0, v2, v3)):
            for p in tri:
                beam.append((p[0], p[1], p[2], nx / 26.0, ny / 26.0, 0.0, r, g, b))
        chunks.append(np.array(beam, dtype=np.float32))

    if obstruction_xy is not None:
        ox, oy = obstruction_xy
        oz = _sample_z_scalar(field, ox, oy)
        _append_cone(chunks, ox, oy, oz, 110.0, 520.0, 4, (1.0, 0.24, 0.24))

    return _concat_colored(chunks)


@dataclass(frozen=True)
class SkyboxBoundsMesh:
    """Interleaved ``(N, 8)`` float32 vertices ``(x, y, z, nx, ny, nz, u, v)`` for translucent skybox bounds."""

    vertices: np.ndarray
    vertex_count: int


def build_skybox_bounds_mesh(
    boxes: Sequence[tuple[tuple[float, float, float], tuple[float, float, float]]],
    *,
    skip_bottom: bool = False,
) -> SkyboxBoundsMesh:
    """Build clean 6-face (or 5-face) quads with face-local UVs for the 3D skybox bounds shader."""

    chunks: list[np.ndarray] = []
    for bmin, bmax in boxes:
        x0, y0, z0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
        x1, y1, z1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
        if x1 <= x0 or y1 <= y0 or z1 <= z0:
            continue
        faces: list[tuple[tuple[float, float, float], tuple[tuple[float, float, float], ...]]] = [
            # +Z ceiling
            ((0.0, 0.0, 1.0), ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))),
            # -Y south wall
            ((0.0, -1.0, 0.0), ((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1))),
            # +Y north wall
            ((0.0, 1.0, 0.0), ((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1))),
            # -X west wall
            ((-1.0, 0.0, 0.0), ((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1))),
            # +X east wall
            ((1.0, 0.0, 0.0), ((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1))),
        ]
        if not skip_bottom:
            faces.append(((0.0, 0.0, -1.0), ((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0))))

        uvs = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
        rows = []
        for (nx, ny, nz), (p0, p1, p2, p3) in faces:
            quad = ((p0, uvs[0]), (p1, uvs[1]), (p2, uvs[2]), (p0, uvs[0]), (p2, uvs[2]), (p3, uvs[3]))
            for (px, py, pz), (u, v) in quad:
                rows.append((px, py, pz, nx, ny, nz, u, v))
        chunks.append(np.asarray(rows, dtype=np.float32))

    if not chunks:
        return SkyboxBoundsMesh(np.zeros((0, 8), dtype=np.float32), 0)
    verts = np.ascontiguousarray(np.vstack(chunks), dtype=np.float32)
    return SkyboxBoundsMesh(verts, int(verts.shape[0]))


__all__ = [
    "ColoredMesh",
    "HorizonTerrainMesh",
    "PropMesh",
    "SkyboxBoundsMesh",
    "TerrainMesh",
    "WaterMesh",
    "build_brush_ring_mesh",
    "build_gameplay_markers_mesh",
    "build_horizon_mesh",
    "build_polyline_ribbon_mesh",
    "build_prop_mesh",
    "build_props_mesh",
    "build_routes_mesh",
    "build_sightline_beam_mesh",
    "build_skybox_bounds_mesh",
    "build_terrain_mesh",
    "build_textured_horizon_mesh",
    "build_water_mesh",
    "reground_prop_mesh_in_aabb",
]
