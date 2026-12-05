"""Shared 2D/3D preview meshes, 3D ray picking, and 2D painters for ``core.structures`` prefabs.

Consumes ``core.structures.build_structure_geometry`` directly so the 3D viewport
and 2D top-down editor match the exported VMF ``func_detail`` geometry 1:1
(``Preview = Export``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPolygonF

from core.structures import (
    StructureKind,
    StructurePrefab,
    StructurePrism,
    build_structure_geometry,
    structure_footprint_xy,
)
from core.terrain.heightfield import HeightField

from .mesh_3d import ColoredMesh

STRUCTURE_ROLE_RGB: dict[str, tuple[float, float, float]] = {
    "road_deck": (0.37, 0.38, 0.40),
    "concrete_wall": (0.64, 0.62, 0.58),
    "concrete_roof": (0.48, 0.50, 0.52),
    "metal_rail": (0.31, 0.36, 0.42),
    "concrete_trim": (0.72, 0.70, 0.64),
}

_PROP_ROLE_RGB: dict[str, tuple[float, float, float]] = {
    "concrete_barrier": (0.68, 0.67, 0.63),
    "hedgehog": (0.36, 0.34, 0.32),
    "supply_crate": (0.50, 0.42, 0.30),
}

# Outward-wound quad index tuples referencing the 8 corners of StructurePrism:
# 0..3 bottom SW, SE, NE, NW; 4..7 top SW, SE, NE, NW.
_PRISM_QUADS: tuple[tuple[int, int, int, int], ...] = (
    (4, 5, 6, 7),  # top (+Z)
    (0, 3, 2, 1),  # bottom (-Z)
    (0, 1, 5, 4),  # south (-Y)
    (2, 3, 7, 6),  # north (+Y)
    (1, 2, 6, 5),  # east (+X)
    (3, 0, 4, 7),  # west (-X)
)


@dataclass(frozen=True)
class StructureMeshBundle:
    """Batched 3D structure triangles plus per-structure AABB bounds for exact ray picking."""

    mesh: ColoredMesh
    structure_ids: tuple[str, ...]
    bounds: np.ndarray  # (M, 2, 3) float32
    vertex_offsets: tuple[int, ...]

    def pick(self, origin: np.ndarray, direction: np.ndarray, max_distance: float) -> str | None:
        """Return the ``structure_id`` of the nearest ray-triangle hit before ``max_distance``."""

        if self.mesh.vertex_count == 0 or not self.structure_ids:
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

        best_id: str | None = None
        for index in candidates:
            start, end = self.vertex_offsets[index], self.vertex_offsets[index + 1]
            triangles = self.mesh.vertices[start:end, :3].reshape(-1, 3, 3)
            ta, tb, tc = np.moveaxis(triangles, 1, 0)
            ab, ac = tb - ta, tc - ta
            p = np.cross(direction, ac)
            det = np.einsum("ij,ij->i", ab, p)
            valid = np.abs(det) > 1e-9
            inv = np.divide(1.0, det, out=np.zeros_like(det), where=valid)
            offset = origin - ta
            u = np.einsum("ij,ij->i", offset, p) * inv
            q = np.cross(offset, ab)
            v = (q @ direction) * inv
            dist = np.einsum("ij,ij->i", ac, q) * inv
            hits = valid & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (dist >= 0.0)
            nearest = float(np.min(dist, where=hits, initial=np.inf))
            if nearest < max_distance:
                max_distance = nearest
                best_id = self.structure_ids[int(index)]
        return best_id


def _append_prism_triangles(
    out: list[np.ndarray],
    prism: StructurePrism,
    *,
    tint: tuple[float, float, float] | None = None,
    highlight: bool = False,
) -> None:
    base_rgb = tint if tint is not None else STRUCTURE_ROLE_RGB.get(prism.material_role, (0.62, 0.61, 0.57))
    if highlight:
        r = min(1.0, base_rgb[0] * 0.65 + 0.35 * 0.98)
        g = min(1.0, base_rgb[1] * 0.65 + 0.35 * 0.80)
        b = min(1.0, base_rgb[2] * 0.65 + 0.35 * 0.25)
    else:
        r, g, b = base_rgb
    pts = [np.array(pt, dtype=np.float64) for pt in prism.corners]
    rows: list[tuple[float, ...]] = []
    for i0, i1, i2, i3 in _PRISM_QUADS:
        p0, p1, p2, p3 = pts[i0], pts[i1], pts[i2], pts[i3]
        normal = np.cross(p1 - p0, p2 - p0)
        nlen = float(np.linalg.norm(normal))
        if nlen <= 1e-9:
            continue
        nx, ny, nz = (normal / nlen).tolist()
        for tri in ((p0, p1, p2), (p0, p2, p3)):
            for p in tri:
                rows.append((float(p[0]), float(p[1]), float(p[2]), nx, ny, nz, r, g, b))
    if rows:
        out.append(np.array(rows, dtype=np.float32))


def _append_small_prop_box(
    out: list[np.ndarray],
    x: float,
    y: float,
    z: float,
    yaw_deg: float,
    hx: float,
    hy: float,
    hz: float,
    rgb: tuple[float, float, float],
) -> None:
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    corners = []
    for zz in (z, z + hz):
        for lx, ly in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
            corners.append((x + lx * c - ly * s, y + lx * s + ly * c, zz))
    prism = StructurePrism("prop_accent", "concrete_trim", tuple(corners), yaw_deg)
    _append_prism_triangles(out, prism, tint=rgb)


def build_structures_mesh(
    structures: Sequence[StructurePrefab],
    field: HeightField | None,
    *,
    selected_ids: Iterable[str] = (),
    water_level_hu: float | None = None,
) -> StructureMeshBundle:
    """Build batched 3D preview geometry matching VMF export 1:1."""

    empty_mesh = ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
    if not structures or field is None:
        return StructureMeshBundle(empty_mesh, (), np.zeros((0, 2, 3), dtype=np.float32), (0,))

    selected = set(selected_ids)
    chunks: list[np.ndarray] = []
    ids: list[str] = []
    bounds_list: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    offsets: list[int] = [0]
    total_verts = 0

    for item in structures:
        geom = build_structure_geometry(item, field, water_level_hu=water_level_hu)
        is_sel = item.structure_id in selected
        item_chunks: list[np.ndarray] = []
        for prism in geom.prisms:
            _append_prism_triangles(item_chunks, prism, highlight=is_sel)
        for anchor in geom.prop_anchors:
            rgb = _PROP_ROLE_RGB.get(anchor.prop_role, (0.62, 0.60, 0.56))
            if anchor.prop_role == "concrete_barrier":
                _append_small_prop_box(item_chunks, anchor.x, anchor.y, anchor.z, anchor.yaw_degrees, 44.0, 14.0, 38.0, rgb)
            elif anchor.prop_role == "hedgehog":
                _append_small_prop_box(item_chunks, anchor.x, anchor.y, anchor.z, anchor.yaw_degrees, 28.0, 28.0, 46.0, rgb)
            else:
                _append_small_prop_box(item_chunks, anchor.x, anchor.y, anchor.z, anchor.yaw_degrees, 24.0, 24.0, 32.0, rgb)
        if not item_chunks:
            continue
        merged_item = np.concatenate(item_chunks, axis=0)
        chunks.append(merged_item)
        total_verts += int(merged_item.shape[0])
        ids.append(item.structure_id)
        bounds_list.append((geom.bounds_min, geom.bounds_max))
        offsets.append(total_verts)

    if not chunks:
        return StructureMeshBundle(empty_mesh, (), np.zeros((0, 2, 3), dtype=np.float32), (0,))
    merged = np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)
    return StructureMeshBundle(
        mesh=ColoredMesh(merged, int(merged.shape[0])),
        structure_ids=tuple(ids),
        bounds=np.asarray(bounds_list, dtype=np.float32),
        vertex_offsets=tuple(offsets),
    )


@dataclass(frozen=True)
class TexturedStructureBatch:
    """CPU-side material batch ``(x,y,z, nx,ny,nz, u,v, alpha)`` for VPK-textured 3D structure rendering."""

    material_role: str
    material_name: str
    vertices: np.ndarray  # (N, 9) float32 matching VMF_MAT_VERT
    vertex_count: int
    texture_rgba: np.ndarray | None  # (H, W, 4) uint8
    tint_rgb: tuple[float, float, float]
    tex_inv_size: tuple[float, float] = (1.0 / 512.0, 1.0 / 512.0)


def _append_prism_textured_triangles(
    out: list[np.ndarray],
    prism: StructurePrism,
    scale: float,
) -> None:
    pts = [np.array(pt, dtype=np.float64) for pt in prism.corners]
    rows: list[tuple[float, ...]] = []
    top_thresh = 0.55 if prism.material_role == "road_deck" else 0.88
    for i0, i1, i2, i3 in _PRISM_QUADS:
        p0, p1, p2, p3 = pts[i0], pts[i1], pts[i2], pts[i3]
        e1 = p1 - p0
        e2 = p2 - p0
        normal = np.cross(e1, e2)
        nlen = float(np.linalg.norm(normal))
        if nlen <= 1e-9:
            continue
        outward = normal / nlen
        nx, ny, nz = outward.tolist()
        if abs(nz) < top_thresh:
            u_raw = np.cross(np.array([0.0, 0.0, 1.0]), outward)
            u_len = float(np.linalg.norm(u_raw))
            u_vec = u_raw / u_len if u_len > 1e-9 else np.array([1.0, 0.0, 0.0])
            v_vec = np.cross(outward, u_vec)
        else:
            e1_len = float(np.linalg.norm(e1))
            u_vec = e1 / e1_len if e1_len > 1e-9 else np.array([1.0, 0.0, 0.0])
            v_vec = np.cross(u_vec, outward)
        inv_scale = 1.0 / max(float(scale), 1e-3)
        for tri in ((p0, p1, p2), (p0, p2, p3)):
            for p in tri:
                u = float(np.dot(p, u_vec)) * inv_scale
                v = float(np.dot(p, v_vec)) * inv_scale
                rows.append((float(p[0]), float(p[1]), float(p[2]), nx, ny, nz, u, v, 0.0))
    if rows:
        out.append(np.array(rows, dtype=np.float32))


def build_textured_structure_batches(
    structures: Sequence[StructurePrefab],
    field: HeightField | None,
    game_dir: Path | None,
    *,
    selected_ids: Iterable[str] = (),
    water_level_hu: float | None = None,
) -> tuple[tuple[TexturedStructureBatch, ...], dict[str, list]]:
    """Build VPK-textured 3D structure batches + real StudioMDL prop accent instances."""

    if not structures or field is None or game_dir is None:
        return (), {}

    from source.preview_assets import PropInstance, game_texture_source
    from source.structures_vmf import STRUCTURE_MATERIALS, _resolve_prop_model

    selected = set(selected_ids)
    # Partition by (material_role, is_selected) so selected structures get a crisp golden highlight tint.
    buckets: dict[tuple[str, bool], list[np.ndarray]] = {}
    prop_groups: dict[str, list[PropInstance]] = {}

    for item in structures:
        geom = build_structure_geometry(item, field, water_level_hu=water_level_hu)
        is_sel = item.structure_id in selected
        for prism in geom.prisms:
            _mat, scale = STRUCTURE_MATERIALS.get(prism.material_role, STRUCTURE_MATERIALS["concrete_wall"])
            key = (prism.material_role, is_sel)
            _append_prism_textured_triangles(buckets.setdefault(key, []), prism, scale)
        for anchor in geom.prop_anchors:
            model_path = _resolve_prop_model(anchor)
            prop_groups.setdefault(model_path, []).append(
                PropInstance(
                    model_path=model_path,
                    x=float(anchor.x),
                    y=float(anchor.y),
                    z=float(anchor.z),
                    yaw_degrees=float(anchor.yaw_degrees) % 360.0,
                    scale=1.0,
                    kind_id="structure_accent",
                    footprint_radius_hu=48.0,
                    skin=0,
                )
            )

    tex_source = game_texture_source(game_dir)
    tex_cache: dict[str, tuple[np.ndarray | None, tuple[float, float]]] = {}
    batches: list[TexturedStructureBatch] = []
    for (role, is_sel), chunks in buckets.items():
        if not chunks:
            continue
        mat_name, _scale = STRUCTURE_MATERIALS.get(role, STRUCTURE_MATERIALS["concrete_wall"])
        if mat_name not in tex_cache:
            try:
                mat = tex_source.material(mat_name)
                base_name = mat.base if mat is not None else mat_name
                tex = tex_source.texture(base_name, 512)
                if tex is not None:
                    rgba_u8 = np.ascontiguousarray(
                        np.clip(tex.rgba * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)
                    )
                    inv_size = (1.0 / max(1, int(tex.full_width)), 1.0 / max(1, int(tex.full_height)))
                    tex_cache[mat_name] = (rgba_u8, inv_size)
                else:
                    tex_cache[mat_name] = (None, (1.0 / 512.0, 1.0 / 512.0))
            except Exception:
                tex_cache[mat_name] = (None, (1.0 / 512.0, 1.0 / 512.0))
        rgba_u8, inv_size = tex_cache[mat_name]
        merged = np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)
        tint = (1.18, 1.04, 0.68) if is_sel else (1.0, 1.0, 1.0)
        batches.append(
            TexturedStructureBatch(
                material_role=role,
                material_name=mat_name,
                vertices=merged,
                vertex_count=int(merged.shape[0]),
                texture_rgba=rgba_u8,
                tint_rgb=tint,
                tex_inv_size=inv_size,
            )
        )
    return tuple(batches), prop_groups


def build_structure_ghost_mesh(
    structures: Sequence[StructurePrefab],
    field: HeightField | None,
    *,
    water_level_hu: float | None = None,
) -> ColoredMesh:
    """Build translucent-look cyan hover preview geometry for structure placement."""

    if not structures or field is None:
        return ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
    chunks: list[np.ndarray] = []
    for idx, item in enumerate(structures):
        geom = build_structure_geometry(item, field, water_level_hu=water_level_hu)
        tint = (0.34, 0.88, 0.78) if idx == 0 else (0.38, 0.72, 0.96)
        for prism in geom.prisms:
            _append_prism_triangles(chunks, prism, tint=tint)
    if not chunks:
        return ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
    merged = np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)
    return ColoredMesh(merged, int(merged.shape[0]))


def _kind_fill_color(kind: StructureKind) -> QColor:
    if kind is StructureKind.BRIDGE:
        return QColor(118, 128, 140, 190)
    if kind is StructureKind.BUNKER:
        return QColor(168, 158, 138, 200)
    return QColor(148, 136, 122, 195)


def draw_structures_2d(
    painter: QPainter,
    structures: Sequence[StructurePrefab],
    world_to_screen: Callable[[float, float], QPointF],
    *,
    selected_ids: Iterable[str] = (),
    hovered_id: str | None = None,
    ghost_structures: Sequence[StructurePrefab] = (),
) -> None:
    """Render placed structures and placement ghosts on the 2D top-down editor canvas."""

    selected = set(selected_ids)
    painter.save()
    try:
        for item in structures:
            corners = structure_footprint_xy(item)
            poly = QPolygonF([world_to_screen(x, y) for x, y in corners])
            is_sel = item.structure_id in selected
            is_hov = item.structure_id == hovered_id
            border_color = QColor(250, 204, 72) if is_sel else (QColor(112, 224, 204) if is_hov else QColor(235, 228, 212))
            border_w = 2.6 if is_sel else (2.0 if is_hov else 1.4)
            painter.setBrush(QBrush(_kind_fill_color(item.kind)))
            painter.setPen(QPen(border_color, border_w))
            painter.drawPolygon(poly)

            # Orientation & architectural detail cues
            rad = math.radians(float(item.yaw_degrees))
            cos_y, sin_y = math.cos(rad), math.sin(rad)
            cx, cy = float(item.x), float(item.y)
            hl = float(item.length_hu) * 0.5
            hw = float(item.width_hu) * 0.5
            if item.kind is StructureKind.BRIDGE:
                # Center lane stripe along bridge axis
                p0 = world_to_screen(cx - hl * 0.82 * cos_y, cy - hl * 0.82 * sin_y)
                p1 = world_to_screen(cx + hl * 0.82 * cos_y, cy + hl * 0.82 * sin_y)
                pen = QPen(QColor(240, 224, 150, 210), 1.5, Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.drawLine(p0, p1)
            elif item.kind is StructureKind.BUNKER:
                # Forward firing direction notch (+X)
                p0 = world_to_screen(cx, cy)
                p1 = world_to_screen(cx + hl * 0.9 * cos_y, cy + hl * 0.9 * sin_y)
                painter.setPen(QPen(QColor(255, 232, 170), 1.8))
                painter.drawLine(p0, p1)
            else:
                # Buttress ticks along front (+Y) face of retaining wall
                painter.setPen(QPen(QColor(220, 210, 192), 1.6))
                for frac in (-0.34, 0.0, 0.34):
                    lx = hl * 2.0 * frac
                    bx0 = cx + lx * cos_y - hw * sin_y
                    by0 = cy + lx * sin_y + hw * cos_y
                    bx1 = cx + lx * cos_y - (hw + 48.0) * sin_y
                    by1 = cy + lx * sin_y + (hw + 48.0) * cos_y
                    painter.drawLine(world_to_screen(bx0, by0), world_to_screen(bx1, by1))

        for idx, ghost in enumerate(ghost_structures):
            corners = structure_footprint_xy(ghost)
            poly = QPolygonF([world_to_screen(x, y) for x, y in corners])
            col = QColor(94, 232, 206) if idx == 0 else QColor(110, 186, 250)
            fill = QColor(col.red(), col.green(), col.blue(), 70)
            painter.setBrush(QBrush(fill))
            painter.setPen(QPen(col, 1.8, Qt.PenStyle.DashLine))
            painter.drawPolygon(poly)
    finally:
        painter.restore()


__all__ = [
    "STRUCTURE_ROLE_RGB",
    "StructureMeshBundle",
    "TexturedStructureBatch",
    "build_structure_ghost_mesh",
    "build_structures_mesh",
    "build_textured_structure_batches",
    "draw_structures_2d",
]
