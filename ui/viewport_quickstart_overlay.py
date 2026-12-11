"""Non-blocking Empty-Canvas Quick-Start Card & 2D Adaptive Hammer-Unit CAD Grid.

Pure Qt presentation helpers with zero domain caches and zero ``source.*`` / ``tools.*`` imports.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from core import Point2D

from .branding import mapire_pixmap, ui_icon

_CAD_GRID_STEPS_HU: tuple[float, ...] = (128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0)


def draw_layout_cad_grid(
    painter: QPainter,
    map_rect: QRectF,
    transform: object,
    world_width_hu: float,
    world_height_hu: float,
) -> None:
    """Paint a subtle, zoom-adaptive Hammer-Unit CAD grid, origin axes, N indicator & scale bar."""

    scale = float(getattr(transform, "scale_px_per_hu", 0.0) or 0.0)
    if scale <= 1e-6 or map_rect.width() < 24.0 or map_rect.height() < 24.0:
        return

    # Choose major step so major lines stay cleanly spaced (56–160 px on screen)
    major_hu = _CAD_GRID_STEPS_HU[-1]
    for step in _CAD_GRID_STEPS_HU:
        if step * scale >= 56.0:
            major_hu = step
            break
    minor_hu = major_hu * 0.25
    minor_px = minor_hu * scale

    half_w = float(world_width_hu) * 0.5
    half_h = float(world_height_hu) * 0.5
    w2s = getattr(transform, "world_to_screen")

    painter.save()
    painter.setClipRect(map_rect)

    # Minor subdivision grid (fades in smoothly as zoom increases)
    if minor_px >= 14.0:
        minor_alpha = int(min(18.0, max(6.0, (minor_px - 12.0) * 0.55)))
        painter.setPen(QPen(QColor(210, 224, 245, minor_alpha), 1.0))
        start_x = math.ceil(-half_w / minor_hu) * minor_hu
        x = start_x
        while x <= half_w:
            if abs(x % major_hu) > 1e-3:
                sx = w2s(Point2D(x, 0.0)).x
                if map_rect.left() <= sx <= map_rect.right():
                    painter.drawLine(QPointF(sx, map_rect.top()), QPointF(sx, map_rect.bottom()))
            x += minor_hu
        start_y = math.ceil(-half_h / minor_hu) * minor_hu
        y = start_y
        while y <= half_h:
            if abs(y % major_hu) > 1e-3:
                sy = w2s(Point2D(0.0, y)).y
                if map_rect.top() <= sy <= map_rect.bottom():
                    painter.drawLine(QPointF(map_rect.left(), sy), QPointF(map_rect.right(), sy))
            y += minor_hu

    # Major Hammer-Unit grid
    painter.setPen(QPen(QColor(186, 206, 232, 26), 1.0))
    start_x = math.ceil(-half_w / major_hu) * major_hu
    x = start_x
    while x <= half_w:
        if abs(x) > 1e-3:
            sx = w2s(Point2D(x, 0.0)).x
            if map_rect.left() <= sx <= map_rect.right():
                painter.drawLine(QPointF(sx, map_rect.top()), QPointF(sx, map_rect.bottom()))
        x += major_hu
    start_y = math.ceil(-half_h / major_hu) * major_hu
    y = start_y
    while y <= half_h:
        if abs(y) > 1e-3:
            sy = w2s(Point2D(0.0, y)).y
            if map_rect.top() <= sy <= map_rect.bottom():
                painter.drawLine(QPointF(map_rect.left(), sy), QPointF(map_rect.right(), sy))
        y += major_hu

    # Center origin axes (0, 0) with subtle Brenodi steel tint
    center = w2s(Point2D(0.0, 0.0))
    painter.setPen(QPen(QColor(92, 156, 230, 56), 1.0))
    painter.drawLine(QPointF(map_rect.left(), center.y), QPointF(map_rect.right(), center.y))
    painter.drawLine(QPointF(center.x, map_rect.top()), QPointF(center.x, map_rect.bottom()))
    painter.setPen(QPen(QColor(138, 192, 255, 110), 1.2))
    painter.drawLine(QPointF(center.x - 5.0, center.y), QPointF(center.x + 5.0, center.y))
    painter.drawLine(QPointF(center.x, center.y - 5.0), QPointF(center.x, center.y + 5.0))

    # Subtle top-right North orientation glyph & grid pitch label inside map bounds
    if map_rect.width() >= 180.0 and map_rect.height() >= 120.0:
        mono = QFont(painter.font())
        mono.setStyleHint(QFont.StyleHint.Monospace)
        mono.setPointSizeF(7.8)
        painter.setFont(mono)
        grid_lbl = f"GRID {int(major_hu)} HU" if major_hu < 1024.0 else f"GRID {major_hu / 1024.0:g}k HU"
        painter.setPen(QColor(152, 166, 188, 130))
        painter.drawText(
            QRectF(map_rect.left() + 10.0, map_rect.top() + 7.0, 140.0, 18.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            grid_lbl,
        )
        painter.drawText(
            QRectF(map_rect.right() - 36.0, map_rect.top() + 7.0, 26.0, 18.0),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            "N ↑",
        )

    painter.restore()


class ViewportQuickStartOverlay(QFrame):
    """Centered non-blocking welcome card over an empty 2D canvas; vanishes on first action."""

    generate_random_map_requested = Signal()
    draw_manually_requested = Signal()
    open_file_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("viewportQuickStartCard")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedWidth(388)
        self.setStyleSheet(
            "QFrame#viewportQuickStartCard {"
            " background: rgba(21, 23, 29, 240);"
            " border: 1px solid #323846;"
            " border-top: 2px solid #5c9ce6;"
            " border-radius: 9px;"
            "}"
            "QLabel#quickStartTitle { color: #eef2f8; font-size: 11pt; font-weight: 600; background: transparent; }"
            "QLabel#quickStartSub { color: #8c95a6; font-size: 8.6pt; background: transparent; }"
            "QLabel#quickStartTip { color: #697282; font-size: 8.1pt; background: transparent; }"
            "QToolButton#quickStartClose {"
            " background: transparent; border: none; color: #7e8797; border-radius: 4px; font-size: 10pt;"
            "}"
            "QToolButton#quickStartClose:hover { background: #262b35; color: #eef2f8; }"
            "QPushButton#quickStartPrimary {"
            " background: #5c9ce6; color: #0f141c; border: 1px solid #74b0f2;"
            " border-radius: 5px; padding: 8px 14px; font-weight: 600; font-size: 9.2pt;"
            "}"
            "QPushButton#quickStartPrimary:hover { background: #72acef; }"
            "QPushButton#quickStartSecondary {"
            " background: #21252e; color: #dbe1ec; border: 1px solid #343a47;"
            " border-radius: 5px; padding: 6px 10px; font-size: 8.7pt; font-weight: 500;"
            "}"
            "QPushButton#quickStartSecondary:hover { background: #2a2f3b; border-color: #4a5366; color: #ffffff; }"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 15, 16, 15)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(10)

        emblem = QLabel(self)
        emblem.setPixmap(mapire_pixmap(26))
        emblem.setFixedSize(26, 26)
        emblem.setStyleSheet("background: transparent;")
        hdr.addWidget(emblem, 0, Qt.AlignmentFlag.AlignTop)

        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(2)
        title = QLabel("Start a New Empires Map", self)
        title.setObjectName("quickStartTitle")
        subtitle = QLabel("Generate a balanced terrain in one click, sketch lanes, or open an existing map.", self)
        subtitle.setObjectName("quickStartSub")
        subtitle.setWordWrap(True)
        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        hdr.addLayout(title_col, 1)

        self.close_button = QToolButton(self)
        self.close_button.setObjectName("quickStartClose")
        self.close_button.setText("✕")
        self.close_button.setFixedSize(22, 22)
        self.close_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_button.setToolTip("Dismiss quick-start card (use any tool on the left to start)")
        self.close_button.clicked.connect(self._on_dismiss_clicked)
        hdr.addWidget(self.close_button, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(hdr)

        self.generate_button = QPushButton(" Generate Random Empires Map", self)
        self.generate_button.setObjectName("quickStartPrimary")
        self.generate_button.setIcon(ui_icon("shuffle", 15, "#0f141c"))
        self.generate_button.setIconSize(QSize(15, 15))
        self.generate_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.generate_button.setToolTip(
            "Creates a symmetric Empires layout (bases, lanes & resource nodes) and generates verified terrain immediately."
        )
        self.generate_button.clicked.connect(self.generate_random_map_requested.emit)
        root.addWidget(self.generate_button)

        secondary = QHBoxLayout()
        secondary.setContentsMargins(0, 0, 0, 0)
        secondary.setSpacing(8)

        self.draw_button = QPushButton(" Draw Layout Manually", self)
        self.draw_button.setObjectName("quickStartSecondary")
        self.draw_button.setIcon(ui_icon("map_tab", 14, "#c7cfdd"))
        self.draw_button.setIconSize(QSize(14, 14))
        self.draw_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.draw_button.setToolTip("Start on the empty CAD grid with the Base placement tool active.")
        self.draw_button.clicked.connect(self.draw_manually_requested.emit)
        secondary.addWidget(self.draw_button, 1)

        self.open_button = QPushButton(" Open / VMF / BSP…", self)
        self.open_button.setObjectName("quickStartSecondary")
        self.open_button.setIcon(ui_icon("open", 14, "#c7cfdd"))
        self.open_button.setIconSize(QSize(14, 14))
        self.open_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_button.setToolTip("Open a Mapire project (.json), Source VMF (.vmf), or compiled BSP (.bsp).")
        self.open_button.clicked.connect(self.open_file_requested.emit)
        secondary.addWidget(self.open_button, 1)
        root.addLayout(secondary)

        tip = QLabel("Tip: Pick an archetype on the right or press Ctrl+K to jump anywhere.", self)
        tip.setObjectName("quickStartTip")
        tip.setWordWrap(True)
        root.addWidget(tip)

        self._dismissed = False
        self._eligible = False
        self.adjustSize()

    @property
    def is_dismissed(self) -> bool:
        return self._dismissed

    def reset_dismissed(self) -> None:
        self._dismissed = False
        self._sync_visibility()

    def dismiss(self) -> None:
        if not self._dismissed:
            self._dismissed = True
            self._sync_visibility()

    def _on_dismiss_clicked(self) -> None:
        self.dismiss()

    def set_empty_project_eligible(self, eligible: bool) -> None:
        self._eligible = bool(eligible)
        self._sync_visibility()

    def _sync_visibility(self) -> None:
        show = self._eligible and not self._dismissed
        self.setVisible(show)
        if show:
            self.reposition_in_parent()
            self.raise_()

    def reposition_in_parent(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        pw, ph = parent.width(), parent.height()
        if pw <= 40 or ph <= 40:
            return
        self.adjustSize()
        w = min(self.width(), max(260, pw - 32))
        h = self.sizeHint().height()
        x = max(16, (pw - w) // 2)
        y = max(56, (ph - h) // 2)
        self.setGeometry(x, y, w, h)


class ViewportQuickStartHostFilter(QObject):
    """Keeps :class:`ViewportQuickStartOverlay` centered whenever the viewport container resizes."""

    def __init__(self, host: QWidget, card: ViewportQuickStartOverlay) -> None:
        super().__init__(host)
        self._host = host
        self._card = card
        host.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API name
        if watched is self._host and event.type() in (
            QEvent.Type.Resize,
            QEvent.Type.Show,
            QEvent.Type.LayoutRequest,
        ):
            if self._card.isVisible():
                self._card.reposition_in_parent()
        return super().eventFilter(watched, event)


__all__ = [
    "ViewportQuickStartHostFilter",
    "ViewportQuickStartOverlay",
    "draw_layout_cad_grid",
]
