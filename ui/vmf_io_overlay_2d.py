"""2D QPainter overlays for VMF Entity I/O link arrows & custom Mirror Symmetry axis (VMF 4c + 4d).

Zero ``source.*`` or ``tools.*`` imports. Keeps ``ui/map_editor.py`` strictly non-growing.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF

from core.convex_brush import ConvexBrush
from core.convex_brush_uv import is_clip_tool_material, tool_material_rgba
from core.layout import Point2D
from core.scene import (
    SceneBounds,
    VmfBrushStructure,
    VmfIoGraph,
    VmfMirrorAxis,
    VmfPrefabInstance,
    VmfVisHelperVolume,
    vmf_instance_footprint_xy,
    vmf_structure_footprint_xy,
)


def _link_qcolor(role: str, is_override: bool) -> QColor:
    if is_override:
        return QColor(78, 227, 138, 235)
    if role == "outgoing":
        return QColor(56, 217, 255, 235)
    if role == "incoming":
        return QColor(255, 184, 77, 230)
    return QColor(115, 194, 235, 175)


def draw_vmf_io_links_2d(
    painter: QPainter,
    transform: Any,
    graph: VmfIoGraph | None,
) -> None:
    """Paint dashed 2D Entity I/O arrows, arrowheads, compact labels & broken-target badges."""
    if graph is None or (not graph.links and not graph.broken_outputs):
        return

    painter.save()
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        label_font = QFont("Sans", 8, QFont.Weight.DemiBold)
        painter.setFont(label_font)

        show_labels = len(graph.links) <= 18
        for link in graph.links:
            p0 = transform.world_to_screen(Point2D(link.source_origin[0], link.source_origin[1]))
            p1 = transform.world_to_screen(Point2D(link.target_origin[0], link.target_origin[1]))
            dx = p1.x - p0.x
            dy = p1.y - p0.y
            dist = math.hypot(dx, dy)
            if dist < 6.0:
                continue
            col = _link_qcolor(link.direction_role, link.is_override)
            pen = QPen(col, 2.0 if link.direction_role != "scene" else 1.4, Qt.PenStyle.DashLine)
            pen.setDashPattern([6.0, 4.0])
            painter.setPen(pen)
            painter.drawLine(QPointF(p0.x, p0.y), QPointF(p1.x, p1.y))

            # Filled arrowhead slightly pulled back from target center
            ux, uy = dx / dist, dy / dist
            px_v, py_v = -uy, ux
            tip_x = p1.x - ux * min(10.0, dist * 0.2)
            tip_y = p1.y - uy * min(10.0, dist * 0.2)
            hl = 9.0
            hw = 4.6
            tri = QPolygonF(
                [
                    QPointF(tip_x, tip_y),
                    QPointF(tip_x - ux * hl + px_v * hw, tip_y - uy * hl + py_v * hw),
                    QPointF(tip_x - ux * hl - px_v * hw, tip_y - uy * hl - py_v * hw),
                ]
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(col))
            painter.drawPolygon(tri)

            if show_labels and dist >= 56.0:
                mx = 0.5 * (p0.x + p1.x)
                my = 0.5 * (p0.y + p1.y) - 6.0
                txt = f"{link.output} → {link.input_name}"
                painter.setPen(QPen(QColor(15, 20, 26, 220), 1))
                painter.drawText(QPointF(mx + 1.0, my + 1.0), txt)
                painter.setPen(QPen(col, 1))
                painter.drawText(QPointF(mx, my), txt)

        # Broken targetname warning rings on source entities
        seen_broken: set[str] = set()
        for brk in graph.broken_outputs:
            if brk.source_object_id in seen_broken:
                continue
            seen_broken.add(brk.source_object_id)
            pt = transform.world_to_screen(Point2D(brk.source_origin[0], brk.source_origin[1]))
            ring_col = QColor(255, 68, 96, 240)
            painter.setPen(QPen(ring_col, 2.2, Qt.PenStyle.SolidLine))
            painter.setBrush(QBrush(QColor(255, 68, 96, 48)))
            painter.drawEllipse(QPointF(pt.x, pt.y), 11.0, 11.0)
            painter.setPen(QPen(QColor("#ffffff"), 1))
            painter.drawText(QPointF(pt.x - 2.5, pt.y + 4.0), "!")
    finally:
        painter.restore()


def draw_vmf_mirror_axis_2d(
    painter: QPainter,
    transform: Any,
    mirror_axis: VmfMirrorAxis | None,
    bounds: SceneBounds | None,
) -> None:
    """Paint the active custom VMF Mirror Symmetry axis & center crosshair on the 2D canvas."""
    if mirror_axis is None or not mirror_axis.enabled:
        return

    painter.save()
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        col = QColor(184, 116, 255, 225)
        cx, cy = float(mirror_axis.center_x), float(mirror_axis.center_y)
        c_pt = transform.world_to_screen(Point2D(cx, cy))

        if mirror_axis.mode != "point_180":
            ux, uy = mirror_axis.axis_direction_xy()
            span = max(float(bounds.width_hu), float(bounds.height_hu), 2048.0) * 0.75 if bounds is not None else 4096.0
            p0 = transform.world_to_screen(Point2D(cx - ux * span, cy - uy * span))
            p1 = transform.world_to_screen(Point2D(cx + ux * span, cy + uy * span))
            pen = QPen(col, 2.0, Qt.PenStyle.DashDotLine)
            painter.setPen(pen)
            painter.drawLine(QPointF(p0.x, p0.y), QPointF(p1.x, p1.y))

        # Center handle
        painter.setPen(QPen(col, 2.0))
        painter.setBrush(QBrush(QColor(184, 116, 255, 64)))
        painter.drawEllipse(QPointF(c_pt.x, c_pt.y), 7.0, 7.0)
        painter.drawLine(QPointF(c_pt.x - 10.0, c_pt.y), QPointF(c_pt.x + 10.0, c_pt.y))
        painter.drawLine(QPointF(c_pt.x, c_pt.y - 10.0), QPointF(c_pt.x, c_pt.y + 10.0))

        label = f"SYM ({mirror_axis.mode})"
        painter.setFont(QFont("Sans", 8, QFont.Weight.Bold))
        painter.setPen(QPen(QColor(18, 16, 26, 215), 1))
        painter.drawText(QPointF(c_pt.x + 11.0, c_pt.y - 7.0), label)
        painter.setPen(QPen(col, 1))
        painter.drawText(QPointF(c_pt.x + 10.0, c_pt.y - 8.0), label)
    finally:
        painter.restore()


def draw_vmf_vis_helpers_2d(
    painter: QPainter,
    transform: Any,
    volumes: Sequence[VmfVisHelperVolume] | None,
    *,
    visible: bool = True,
) -> None:
    """Paint 2D top-down footprints of VMF ``vis_helper_volumes`` (blockers, hint plane, visclusters)."""
    if not visible or not volumes:
        return

    painter.save()
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for vol in volumes:
            p0 = transform.world_to_screen(Point2D(vol.bounds_min[0], vol.bounds_max[1]))
            p1 = transform.world_to_screen(Point2D(vol.bounds_max[0], vol.bounds_min[1]))
            rect = QRectF(min(p0.x, p1.x), min(p0.y, p1.y), abs(p1.x - p0.x), abs(p1.y - p0.y))
            if rect.width() < 2.0 and rect.height() < 2.0:
                continue
            if vol.kind == "vis_blocker":
                painter.setPen(QPen(QColor(255, 170, 56, 200), 1.4))
                painter.setBrush(QBrush(QColor(255, 140, 32, 42)))
            elif vol.kind == "hint_plane":
                pen = QPen(QColor(48, 224, 248, 170), 1.5, Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
            else:
                pen = QPen(QColor(156, 132, 255, 165), 1.3, Qt.PenStyle.DotLine)
                painter.setPen(pen)
                painter.setBrush(QBrush(QColor(142, 120, 250, 22)))
            painter.drawRect(rect)
    finally:
        painter.restore()


def draw_vmf_structures_and_instances_2d(
    painter: QPainter,
    transform: Any,
    structures: Sequence[VmfBrushStructure] | None,
    instances: Sequence[VmfPrefabInstance] | None,
    *,
    selected_structure_id: str | None = None,
    selected_instance_id: str | None = None,
    max_z: float | None = None,
) -> None:
    """Paint 2D footprints for visible VMF ``func_detail`` Structures & ``func_instance`` references (VMF 6b)."""
    if not structures and not instances:
        return
    cut_z = float(max_z) if max_z is not None else None
    painter.save()
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        font = QFont("Sans", 8, QFont.Weight.DemiBold)
        painter.setFont(font)

        for st in structures or ():
            if cut_z is not None and (float(st.origin[2]) + float(st.z_offset_hu)) > cut_z:
                continue
            pts = [transform.world_to_screen(Point2D(x, y)) for x, y in vmf_structure_footprint_xy(st)]
            poly = QPolygonF([QPointF(p.x, p.y) for p in pts])
            is_sel = st.structure_id == selected_structure_id
            fill = {
                "bridge": QColor(120, 134, 152, 195),
                "bunker": QColor(172, 160, 136, 200),
                "retaining_wall": QColor(152, 138, 122, 195),
                "ramp": QColor(138, 150, 132, 195),
            }.get(st.kind, QColor(158, 150, 136, 195))
            border = QColor(250, 204, 72) if is_sel else QColor(236, 224, 196)
            painter.setBrush(QBrush(fill))
            painter.setPen(QPen(border, 2.4 if is_sel else 1.5))
            painter.drawPolygon(poly)

            # Forward (+X) orientation arrow
            rad = math.radians(float(st.yaw_degrees))
            c0 = transform.world_to_screen(Point2D(st.origin[0], st.origin[1]))
            c1 = transform.world_to_screen(
                Point2D(st.origin[0] + math.cos(rad) * st.length_hu * 0.42, st.origin[1] + math.sin(rad) * st.length_hu * 0.42)
            )
            painter.setPen(QPen(QColor(255, 234, 156, 220), 1.6))
            painter.drawLine(QPointF(c0.x, c0.y), QPointF(c1.x, c1.y))

        for inst in instances or ():
            if cut_z is not None and float(inst.origin[2]) > cut_z:
                continue
            pts = [transform.world_to_screen(Point2D(x, y)) for x, y in vmf_instance_footprint_xy(inst)]
            poly = QPolygonF([QPointF(p.x, p.y) for p in pts])
            is_sel = inst.instance_id == selected_instance_id
            border = QColor(250, 204, 72) if is_sel else QColor(102, 184, 255)
            painter.setBrush(QBrush(QColor(82, 162, 245, 76)))
            painter.setPen(QPen(border, 2.2 if is_sel else 1.6, Qt.PenStyle.DashLine))
            painter.drawPolygon(poly)
            c0 = transform.world_to_screen(Point2D(inst.origin[0], inst.origin[1]))
            short = (inst.file.rsplit("/", 1)[-1] if inst.file else inst.instance_id)
            painter.setPen(QPen(QColor(220, 240, 255, 230), 1))
            painter.drawText(QPointF(c0.x + 6.0, c0.y - 4.0), f"INST: {short}")
    finally:
        painter.restore()


def _convex_hull_2d(pts: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    uniq = sorted({(round(x, 2), round(y, 2)) for x, y in pts})
    if len(uniq) <= 2:
        return uniq

    def _cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in uniq:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(uniq):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def draw_convex_brushes_2d(
    painter: QPainter,
    transform: Any,
    brushes: Sequence[ConvexBrush] | None,
    *,
    selected_ids: frozenset[str] = frozenset(),
    hidden_ids: frozenset[str] = frozenset(),
    hide_clip_volumes: bool = False,
    max_z: float | None = None,
) -> None:
    """Paint 2D top-down XY footprints of :class:`ConvexBrush` objects (VMF & Procedural)."""
    if not brushes:
        return
    cut_z = float(max_z) if max_z is not None else None
    painter.save()
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setFont(QFont("Sans", 8, QFont.Weight.DemiBold))
        for br in brushes:
            if br.brush_id in hidden_ids:
                continue
            if hide_clip_volumes and all(is_clip_tool_material(f.material) for f in br.faces):
                continue
            if cut_z is not None and float(br.bounds_min[2]) > cut_z:
                continue
            geom = br.geometry()
            verts = geom.vertices
            if verts.shape[0] < 3:
                continue
            hull = _convex_hull_2d([(float(v[0]), float(v[1])) for v in verts])
            if len(hull) < 3:
                continue
            poly = QPolygonF(
                [QPointF((sc := transform.world_to_screen(Point2D(x, y))).x, sc.y) for x, y in hull]
            )
            is_sel = br.brush_id in selected_ids
            tool_rgba = tool_material_rgba(br.primary_material)
            if tool_rgba is not None:
                r, g, b, _a = tool_rgba
                fill = QColor(int(r * 255), int(g * 255), int(b * 255), 115)
                base_border = QColor(int(r * 255), int(g * 255), int(b * 255), 235)
            elif br.target_class == "worldspawn":
                fill = QColor(88, 178, 214, 155)
                base_border = QColor(140, 224, 250, 235)
            else:
                fill = QColor(148, 160, 174, 165)
                base_border = QColor(218, 226, 236, 220)
            border = QColor(250, 204, 72) if is_sel else base_border
            pen_style = Qt.PenStyle.DashLine if tool_rgba is not None else Qt.PenStyle.SolidLine
            painter.setBrush(QBrush(fill))
            painter.setPen(QPen(border, 2.4 if is_sel else 1.5, pen_style))
            painter.drawPolygon(poly)
            if is_sel or len(brushes) <= 24:
                c0 = transform.world_to_screen(Point2D(br.center_xyz[0], br.center_xyz[1]))
                lbl = br.label or br.brush_id
                painter.setPen(QPen(QColor(15, 20, 26, 210), 1))
                painter.drawText(QPointF(c0.x + 5.0, c0.y - 3.0), lbl)
                painter.setPen(QPen(border, 1))
                painter.drawText(QPointF(c0.x + 4.0, c0.y - 4.0), lbl)
    finally:
        painter.restore()


__all__ = [
    "draw_convex_brushes_2d",
    "draw_vmf_io_links_2d",
    "draw_vmf_mirror_axis_2d",
    "draw_vmf_structures_and_instances_2d",
    "draw_vmf_vis_helpers_2d",
]
