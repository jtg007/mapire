"""Mapire brand mark (3A Faceted Silk) and unified monochrome UI vector icons.

All icons are rendered via ``QPainter`` at 2× oversampling so the app stays
dependency-free (no ``QtSvg`` or external icon packs required) and stays crisp
from 16px titlebars up to 256px desktop dock icons.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
)

# Brand accent colours (Brenodi Empire steel-blue & Northern Faction crimson)
BE_BLUE = "#5c9ce6"
NF_RED = "#dc575c"
RESOURCE_GREEN = "#5ec285"
DEFAULT_ICON_INK = "#c8cdd6"


def mapire_pixmap(size: int = 64) -> QPixmap:
    """Render the Mapire 'Faceted Silk' BE/NF sculpted-M emblem at ``size``×``size`` px."""

    px = max(16, int(size))
    dpr = 2
    canvas_px = px * dpr
    pixmap = QPixmap(canvas_px, canvas_px)
    pixmap.fill(Qt.GlobalColor.transparent)
    pixmap.setDevicePixelRatio(float(dpr))

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    scale = px / 128.0
    painter.scale(scale, scale)

    # Outer anodized dark squircle card
    card_rect = QRectF(4.0, 4.0, 120.0, 120.0)
    card_grad = QLinearGradient(16.0, 8.0, 112.0, 120.0)
    card_grad.setColorAt(0.0, QColor("#22252b"))
    card_grad.setColorAt(0.55, QColor("#191b1f"))
    card_grad.setColorAt(1.0, QColor("#121316"))

    rim_grad = QLinearGradient(0.0, 0.0, 128.0, 128.0)
    rim_grad.setColorAt(0.0, QColor("#4a505e"))
    rim_grad.setColorAt(0.5, QColor("#2a2d35"))
    rim_grad.setColorAt(1.0, QColor("#3a3e49"))

    card_path = QPainterPath()
    card_path.addRoundedRect(card_rect, 26.0, 26.0)
    painter.fillPath(card_path, QBrush(card_grad))

    # Subtle ambient BE (left) and NF (right) radial glows inside the badge
    if px >= 24:
        be_glow = QRadialGradient(41.0, 54.0, 62.0)
        be_glow.setColorAt(0.0, QColor(92, 156, 230, 46))
        be_glow.setColorAt(1.0, QColor(92, 156, 230, 0))
        painter.fillPath(card_path, QBrush(be_glow))

        nf_glow = QRadialGradient(87.0, 54.0, 62.0)
        nf_glow.setColorAt(0.0, QColor(217, 83, 83, 46))
        nf_glow.setColorAt(1.0, QColor(217, 83, 83, 0))
        painter.fillPath(card_path, QBrush(nf_glow))

    rim_width = 2.6 if px <= 24 else 1.8
    painter.setPen(QPen(QBrush(rim_grad), rim_width))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(card_path)

    # Subtle isometric horizon contour lines beneath the massif
    if px >= 32:
        p1 = QPainterPath(QPointF(22.0, 83.0))
        p1.lineTo(64.0, 106.0)
        p1.lineTo(106.0, 83.0)
        painter.setPen(QPen(QColor(255, 255, 255, 36), 1.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.drawPath(p1)

        p2 = QPainterPath(QPointF(29.0, 92.0))
        p2.lineTo(64.0, 111.0)
        p2.lineTo(99.0, 92.0)
        painter.setPen(QPen(QColor(255, 255, 255, 18), 1.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.drawPath(p2)

    # Left Brenodi Empire (BE) sunlit & shaded facets
    be_lit = QLinearGradient(22.0, 30.0, 54.0, 96.0)
    be_lit.setColorAt(0.0, QColor("#78b4f5"))
    be_lit.setColorAt(0.55, QColor("#3c78c8"))
    be_lit.setColorAt(1.0, QColor("#1e3f78"))

    be_shade = QLinearGradient(42.0, 32.0, 64.0, 96.0)
    be_shade.setColorAt(0.0, QColor("#254882"))
    be_shade.setColorAt(1.0, QColor("#132342"))

    # Right Northern Faction (NF) sunlit & shaded facets
    nf_lit = QLinearGradient(106.0, 30.0, 74.0, 96.0)
    nf_lit.setColorAt(0.0, QColor("#ea6b6b"))
    nf_lit.setColorAt(0.55, QColor("#c2383d"))
    nf_lit.setColorAt(1.0, QColor("#6e181c"))

    nf_shade = QLinearGradient(86.0, 32.0, 64.0, 96.0)
    nf_shade.setColorAt(0.0, QColor("#872227"))
    nf_shade.setColorAt(1.0, QColor("#420e11"))

    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(be_lit))
    painter.drawPolygon(QPolygonF([QPointF(20.0, 80.0), QPointF(43.0, 29.0), QPointF(50.0, 70.0), QPointF(64.0, 102.0)]))
    painter.setBrush(QBrush(be_shade))
    painter.drawPolygon(QPolygonF([QPointF(43.0, 29.0), QPointF(64.0, 57.0), QPointF(64.0, 102.0), QPointF(50.0, 70.0)]))

    painter.setBrush(QBrush(nf_lit))
    painter.drawPolygon(QPolygonF([QPointF(108.0, 80.0), QPointF(85.0, 29.0), QPointF(78.0, 70.0), QPointF(64.0, 102.0)]))
    painter.setBrush(QBrush(nf_shade))
    painter.drawPolygon(QPolygonF([QPointF(85.0, 29.0), QPointF(64.0, 57.0), QPointF(64.0, 102.0), QPointF(78.0, 70.0)]))

    # Subtle inner ridge geometry & central valley seam
    if px >= 28:
        inner = QPainterPath(QPointF(43.0, 29.0))
        inner.lineTo(50.0, 70.0)
        inner.lineTo(64.0, 102.0)
        inner.lineTo(78.0, 70.0)
        inner.lineTo(85.0, 29.0)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(255, 255, 255, 60), 1.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.drawPath(inner)

        painter.setPen(QPen(QColor(18, 19, 22, 140), 2.1))
        painter.drawLine(QPointF(64.0, 57.0), QPointF(64.0, 102.0))
        painter.setPen(QPen(QColor(255, 255, 255, 72), 0.9))
        painter.drawLine(QPointF(64.0, 57.0), QPointF(64.0, 102.0))

    # Razor-sharp illuminated M ridgeline
    ridge_grad = QLinearGradient(20.0, 30.0, 108.0, 82.0)
    ridge_grad.setColorAt(0.0, QColor("#c8e0fa"))
    ridge_grad.setColorAt(0.5, QColor("#f5f7fa"))
    ridge_grad.setColorAt(1.0, QColor("#f7c8c8"))
    ridge_width = 5.5 if px <= 20 else (3.6 if px <= 32 else 2.8)
    ridge = QPainterPath(QPointF(20.0, 80.0))
    ridge.lineTo(43.0, 29.0)
    ridge.lineTo(64.0, 57.0)
    ridge.lineTo(85.0, 29.0)
    ridge.lineTo(108.0, 80.0)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(QBrush(ridge_grad), ridge_width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    painter.drawPath(ridge)

    painter.end()
    return pixmap


def mapire_icon() -> QIcon:
    """Multi-resolution ``QIcon`` for the window chrome, dock, and dialogs."""

    icon = QIcon()
    for sz in (16, 20, 24, 32, 48, 64, 128, 256):
        icon.addPixmap(mapire_pixmap(sz))
    return icon


def ui_icon(name: str, size: int = 16, color: str = DEFAULT_ICON_INK) -> QIcon:
    """Crisp 1.5px monochrome vector icon for toolbar, viewport header, and inspector actions."""

    px = max(12, int(size))
    dpr = 2
    pixmap = QPixmap(px * dpr, px * dpr)
    pixmap.fill(Qt.GlobalColor.transparent)
    pixmap.setDevicePixelRatio(float(dpr))

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(px / 16.0, px / 16.0)

    ink = QColor(color)
    pen = QPen(ink, 1.45, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    if name == "new":
        path = QPainterPath(QPointF(3.5, 2.0))
        path.lineTo(9.5, 2.0)
        path.lineTo(12.5, 5.0)
        path.lineTo(12.5, 14.0)
        path.lineTo(3.5, 14.0)
        path.closeSubpath()
        painter.drawPath(path)
        painter.drawPolyline(QPolygonF([QPointF(9.5, 2.0), QPointF(9.5, 5.0), QPointF(12.5, 5.0)]))
    elif name == "open":
        path = QPainterPath(QPointF(2.0, 4.5))
        path.lineTo(2.0, 12.5)
        path.lineTo(14.0, 12.5)
        path.lineTo(14.0, 5.5)
        path.lineTo(8.0, 5.5)
        path.lineTo(6.5, 3.5)
        path.lineTo(3.0, 3.5)
        path.closeSubpath()
        painter.drawPath(path)
    elif name == "save":
        painter.drawRoundedRect(QRectF(2.5, 2.5, 11.0, 11.0), 1.2, 1.2)
        painter.drawRect(QRectF(5.0, 2.5, 5.5, 3.5))
        painter.drawRect(QRectF(4.8, 9.0, 6.4, 4.5))
    elif name == "undo":
        path = QPainterPath(QPointF(4.2, 6.0))
        path.lineTo(9.8, 6.0)
        path.cubicTo(QPointF(13.8, 6.0), QPointF(13.8, 12.8), QPointF(9.8, 12.8))
        path.lineTo(7.2, 12.8)
        painter.drawPath(path)
        painter.drawPolyline(QPolygonF([QPointF(6.5, 3.5), QPointF(3.8, 6.0), QPointF(6.5, 8.5)]))
    elif name == "redo":
        path = QPainterPath(QPointF(11.8, 6.0))
        path.lineTo(6.2, 6.0)
        path.cubicTo(QPointF(2.2, 6.0), QPointF(2.2, 12.8), QPointF(6.2, 12.8))
        path.lineTo(8.8, 12.8)
        painter.drawPath(path)
        painter.drawPolyline(QPolygonF([QPointF(9.5, 3.5), QPointF(12.2, 6.0), QPointF(9.5, 8.5)]))
    elif name == "reroll":
        painter.drawArc(QRectF(3.0, 3.0, 10.0, 10.0), 30 * 16, 295 * 16)
        painter.drawPolyline(QPolygonF([QPointF(10.6, 2.8), QPointF(13.0, 5.2), QPointF(10.2, 6.2)]))
    elif name == "shuffle":
        painter.drawPolyline(QPolygonF([QPointF(2.2, 5.0), QPointF(5.2, 5.0), QPointF(10.4, 11.0), QPointF(13.6, 11.0)]))
        painter.drawPolyline(QPolygonF([QPointF(11.8, 9.2), QPointF(13.6, 11.0), QPointF(11.8, 12.8)]))
        painter.drawPolyline(QPolygonF([QPointF(2.2, 11.0), QPointF(5.2, 11.0), QPointF(7.0, 8.9)]))
        painter.drawPolyline(QPolygonF([QPointF(9.2, 6.4), QPointF(10.4, 5.0), QPointF(13.6, 5.0)]))
        painter.drawPolyline(QPolygonF([QPointF(11.8, 3.2), QPointF(13.6, 5.0), QPointF(11.8, 6.8)]))
    elif name == "guide":
        painter.drawEllipse(QPointF(8.0, 8.0), 5.8, 5.8)
        path = QPainterPath(QPointF(6.4, 6.2))
        path.cubicTo(QPointF(6.4, 4.6), QPointF(9.6, 4.6), QPointF(9.6, 6.4))
        path.cubicTo(QPointF(9.6, 7.6), QPointF(8.0, 7.9), QPointF(8.0, 9.2))
        painter.drawPath(path)
        painter.setBrush(ink)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(8.0, 11.5), 0.9, 0.9)
    elif name == "generate":
        poly = QPolygonF([QPointF(2.2, 12.2), QPointF(6.2, 5.2), QPointF(9.2, 9.2), QPointF(11.4, 6.4), QPointF(13.8, 12.2)])
        painter.drawPolygon(poly)
    elif name == "layers":
        painter.drawPolygon(QPolygonF([QPointF(8.0, 2.5), QPointF(14.0, 5.7), QPointF(8.0, 8.9), QPointF(2.0, 5.7)]))
        painter.drawPolyline(QPolygonF([QPointF(2.0, 8.5), QPointF(8.0, 11.7), QPointF(14.0, 8.5)]))
        painter.drawPolyline(QPolygonF([QPointF(2.0, 11.1), QPointF(8.0, 14.3), QPointF(14.0, 11.1)]))
    elif name == "camera":
        painter.drawRoundedRect(QRectF(2.0, 4.2, 8.5, 7.6), 1.4, 1.4)
        painter.drawPolygon(QPolygonF([QPointF(10.5, 7.0), QPointF(14.0, 4.8), QPointF(14.0, 11.2), QPointF(10.5, 9.0)]))
    elif name == "props":
        # Minimalist pine tree + boulder silhouette (matches skybox icon weight)
        canopy = QPolygonF([
            QPointF(6.5, 2.0),
            QPointF(10.5, 7.6),
            QPointF(8.6, 7.6),
            QPointF(11.0, 11.4),
            QPointF(2.0, 11.4),
            QPointF(4.4, 7.6),
            QPointF(2.5, 7.6),
        ])
        fill = QColor(RESOURCE_GREEN)
        fill.setAlpha(42)
        painter.setBrush(fill)
        painter.drawPolygon(canopy)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawLine(QPointF(6.5, 11.4), QPointF(6.5, 14.0))
        boulder = QPolygonF([
            QPointF(10.0, 13.8),
            QPointF(10.7, 11.0),
            QPointF(12.9, 10.6),
            QPointF(14.2, 12.2),
            QPointF(13.8, 13.8),
        ])
        painter.drawPolygon(boulder)
    elif name == "skybox":
        # Clean isometric glass-cube outline with a subtle inner ceiling accent
        outer = QPolygonF([
            QPointF(8.0, 1.9),
            QPointF(13.5, 5.0),
            QPointF(13.5, 11.0),
            QPointF(8.0, 14.1),
            QPointF(2.5, 11.0),
            QPointF(2.5, 5.0),
        ])
        fill = QColor(BE_BLUE)
        fill.setAlpha(34)
        painter.setBrush(fill)
        painter.drawPolygon(outer)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPolyline(QPolygonF([QPointF(2.5, 5.0), QPointF(8.0, 8.1), QPointF(13.5, 5.0)]))
        painter.drawLine(QPointF(8.0, 8.1), QPointF(8.0, 14.1))
        dashed = QPen(ink, 1.0, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(dashed)
        painter.drawLine(QPointF(8.0, 1.9), QPointF(8.0, 5.1))
    elif name == "collapse_left":
        painter.drawPolyline(QPolygonF([QPointF(9.8, 3.8), QPointF(5.5, 8.0), QPointF(9.8, 12.2)]))
    elif name == "collapse_right":
        painter.drawPolyline(QPolygonF([QPointF(6.2, 3.8), QPointF(10.5, 8.0), QPointF(6.2, 12.2)]))
    elif name == "dot_be":
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(BE_BLUE))
        painter.drawEllipse(QPointF(8.0, 8.0), 4.0, 4.0)
    elif name == "dot_nf":
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(NF_RED))
        painter.drawEllipse(QPointF(8.0, 8.0), 4.0, 4.0)

    painter.end()
    return QIcon(pixmap)


__all__ = [
    "BE_BLUE",
    "DEFAULT_ICON_INK",
    "NF_RED",
    "RESOURCE_GREEN",
    "mapire_icon",
    "mapire_pixmap",
    "ui_icon",
]
