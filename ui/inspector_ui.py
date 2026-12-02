"""Shared studio inspector primitives so every right-hand tab uses one cohesive visual language."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)


class ScrubSlider(QSlider):
    """Blender/Godot-style horizontal value bar: subtle fill, label left, mono value right."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._left_text = ""
        self._right_text = ""
        self._swatch_color: QColor | None = None
        self._bipolar = False
        self._hovered = False
        self.setFixedHeight(26)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setMouseTracking(True)

    def set_display_text(self, left_text: str, right_text: str = "") -> None:
        self._left_text = left_text
        self._right_text = right_text
        self.update()

    def set_bipolar(self, bipolar: bool) -> None:
        """Fill from zero outward when ``minimum < 0 < maximum`` (e.g. exposure EV)."""

        self._bipolar = bool(bipolar)
        self.update()

    def set_swatch_color(self, color: QColor | None) -> None:
        """Draw a compact live colour/brightness swatch dot on the left of the bar."""

        self._swatch_color = color
        self.update()

    def _value_for_x(self, x: float) -> int:
        span = max(1, self.maximum() - self.minimum())
        usable = max(1.0, float(self.width() - 4))
        frac = max(0.0, min(1.0, (x - 2.0) / usable))
        return int(round(self.minimum() + frac * span))

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self.setSliderDown(True)
            self.setValue(self._value_for_x(event.position().x()))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self.isSliderDown() and self.isEnabled():
            self.setValue(self._value_for_x(event.position().x()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.button() == Qt.MouseButton.LeftButton and self.isSliderDown():
            self.setValue(self._value_for_x(event.position().x()))
            self.setSliderDown(False)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0.5, 0.5, max(1.0, self.width() - 1.0), max(1.0, self.height() - 1.0))
        path = QPainterPath()
        path.addRoundedRect(rect, 4.0, 4.0)

        enabled = self.isEnabled()
        painter.fillPath(path, QColor("#151618" if enabled else "#191a1d"))

        span = max(1, self.maximum() - self.minimum())
        frac = max(0.0, min(1.0, (self.value() - self.minimum()) / float(span)))
        painter.save()
        painter.setClipPath(path)
        if self._bipolar and self.minimum() < 0 < self.maximum():
            zero_frac = (0 - self.minimum()) / float(span)
            zero_x = rect.left() + rect.width() * zero_frac
            val_x = rect.left() + rect.width() * frac
            # Subtle center zero reference tick
            painter.fillRect(QRectF(zero_x - 0.5, rect.top() + 3.0, 1.0, rect.height() - 6.0), QColor(255, 255, 255, 36))
            x0, x1 = min(zero_x, val_x), max(zero_x, val_x)
            if x1 - x0 > 0.5:
                painter.fillRect(QRectF(x0, rect.top(), x1 - x0, rect.height()), QColor(92, 156, 230, 44 if enabled else 18))
            if enabled:
                painter.fillRect(QRectF(max(rect.left(), val_x - 1.0), rect.top(), 2.0, rect.height()), QColor("#5c9ce6"))
        else:
            fill_w = rect.width() * frac
            if fill_w > 0.5:
                fill_rect = QRectF(rect.left(), rect.top(), fill_w, rect.height())
                painter.fillRect(fill_rect, QColor(92, 156, 230, 44 if enabled else 18))
                if enabled:
                    painter.fillRect(
                        QRectF(rect.left() + max(0.0, fill_w - 2.0), rect.top(), 2.0, rect.height()),
                        QColor("#5c9ce6"),
                    )
        painter.restore()

        border_hex = "#5c9ce6" if self.isSliderDown() else ("#3d414b" if self._hovered and enabled else "#2c2f36")
        painter.setPen(QPen(QColor(border_hex), 1.0))
        painter.drawPath(path)

        left_pad = 8.0
        if self._swatch_color is not None:
            dot_d = 9.0
            dot_rect = QRectF(rect.left() + 8.0, rect.center().y() - dot_d * 0.5, dot_d, dot_d)
            sw = QColor(self._swatch_color)
            if not enabled:
                sw.setAlpha(100)
            painter.setPen(QPen(QColor(255, 255, 255, 75 if enabled else 30), 1.0))
            painter.setBrush(sw)
            painter.drawEllipse(dot_rect)
            left_pad = 23.0

        text_rect = rect.adjusted(left_pad, 0.0, -8.0, 0.0)
        painter.setPen(QColor("#e5e7eb" if enabled else "#666c78"))
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._left_text)

        if self._right_text:
            mono = QFont(painter.font())
            mono.setStyleHint(QFont.StyleHint.Monospace)
            mono.setPointSizeF(max(8.0, mono.pointSizeF() - 0.7))
            painter.setFont(mono)
            painter.setPen(QColor("#848a96" if enabled else "#525763"))
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self._right_text)
        painter.end()


def inspector_section(
    parent: QWidget,
    title: str,
    right_widget: QWidget | None = None,
    *,
    divider: bool = True,
) -> tuple[QFrame, QVBoxLayout]:
    """Create a flush studio inspector section matching the Terrain tab aesthetic."""

    frame = QFrame(parent)
    frame.setObjectName("inspectorSection" if divider else "inspectorSectionPlain")
    frame.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    outer = QVBoxLayout(frame)
    outer.setContentsMargins(12, 8, 12, 9)
    outer.setSpacing(6)
    hdr = QHBoxLayout()
    hdr.setContentsMargins(0, 0, 0, 0)
    hdr.setSpacing(6)
    lbl = QLabel(title.upper(), frame)
    lbl.setObjectName("inspectorSectionTitle")
    lbl.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    hdr.addWidget(lbl)
    hdr.addStretch(1)
    if right_widget is not None:
        right_widget.setParent(frame)
        hdr.addWidget(right_widget)
    outer.addLayout(hdr, 0)
    return frame, outer


def inspector_field_label(parent: QWidget, text: str, *, min_width: int = 84) -> QLabel:
    """Muted left-column form label matching the Terrain inspector rows."""

    label = QLabel(text, parent)
    label.setObjectName("inspectorFieldLabel")
    if min_width > 0:
        label.setMinimumWidth(min_width)
    return label


def inspector_form(*, h_spacing: int = 10, v_spacing: int = 6) -> QFormLayout:
    """Zero-margin two-column form layout with full-width expanding control fields."""

    form = QFormLayout()
    form.setContentsMargins(0, 0, 0, 0)
    form.setHorizontalSpacing(h_spacing)
    form.setVerticalSpacing(v_spacing)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    return form


def inspector_footer(parent: QWidget) -> tuple[QFrame, QVBoxLayout]:
    """Flush bottom action bar matching the Terrain Generate/Export footer."""

    frame = QFrame(parent)
    frame.setObjectName("inspectorFooter")
    frame.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(12, 8, 12, 8)
    layout.setSpacing(6)
    return frame, layout


__all__ = [
    "ScrubSlider",
    "inspector_field_label",
    "inspector_footer",
    "inspector_form",
    "inspector_section",
]
