"""2D QPainter overlays for VMF Entity I/O link arrows & custom Mirror Symmetry axis (VMF 4c + 4d).

Zero ``source.*`` or ``tools.*`` imports. Keeps ``ui/map_editor.py`` strictly non-growing.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF

from core.layout import Point2D
from core.scene import SceneBounds, VmfIoGraph, VmfMirrorAxis, VmfVisHelperVolume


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


__all__ = [
    "draw_vmf_io_links_2d",
    "draw_vmf_mirror_axis_2d",
    "draw_vmf_vis_helpers_2d",
]
