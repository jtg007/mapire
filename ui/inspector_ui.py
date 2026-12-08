"""Shared studio inspector primitives so every right-hand tab uses one cohesive visual language."""

from __future__ import annotations

import math
import time

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from core import RouteType


class ScrubSlider(QSlider):
    """Blender/Godot-style horizontal value bar: subtle fill, label left, mono value right."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._left_text = ""
        self._right_text = ""
        self._swatch_color: QColor | None = None
        self._accent_color = QColor("#5c9ce6")
        self._bipolar = False
        self._emphasize_value = False
        self._wheel_scrub = False
        self._default_value: int | None = None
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

    def set_accent_color(self, color: QColor | str | None) -> None:
        """Set the fill and active border accent colour (defaults to Brenodi steel-blue)."""

        self._accent_color = QColor(color) if color is not None else QColor("#5c9ce6")
        self.update()

    def set_emphasize_value(self, emphasize: bool) -> None:
        """Highlight the right-hand numeric readout over a calmer left-hand label (tool bar style)."""

        self._emphasize_value = bool(emphasize)
        self.update()

    def set_wheel_scrub(self, enabled: bool) -> None:
        """Allow mouse-wheel nudging by one step when hovered (off by default for scrollable panels)."""

        self._wheel_scrub = bool(enabled)

    def set_default_value(self, value: int | None) -> None:
        """Set an optional value restored on double-click."""

        self._default_value = value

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

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled() and self._default_value is not None:
            self.setSliderDown(False)
            self.setValue(max(self.minimum(), min(self.maximum(), self._default_value)))
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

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

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self._wheel_scrub and self.isEnabled():
            delta = event.angleDelta().y() or event.angleDelta().x()
            if delta != 0:
                step = self.singleStep() * (1 if delta > 0 else -1)
                self.setValue(max(self.minimum(), min(self.maximum(), self.value() + step)))
                event.accept()
                return
        super().wheelEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0.5, 0.5, max(1.0, self.width() - 1.0), max(1.0, self.height() - 1.0))
        path = QPainterPath()
        path.addRoundedRect(rect, 4.5, 4.5)

        enabled = self.isEnabled()
        painter.fillPath(path, QColor("#141518" if enabled else "#191a1d"))

        accent = QColor(self._accent_color)
        fill_lo = QColor(accent.red(), accent.green(), accent.blue(), 26 if enabled else 14)
        fill_hi = QColor(accent.red(), accent.green(), accent.blue(), 60 if enabled else 22)

        span = max(1, self.maximum() - self.minimum())
        frac = max(0.0, min(1.0, (self.value() - self.minimum()) / float(span)))
        painter.save()
        painter.setClipPath(path)
        if self._bipolar and self.minimum() < 0 < self.maximum():
            zero_frac = (0 - self.minimum()) / float(span)
            zero_x = rect.left() + rect.width() * zero_frac
            val_x = rect.left() + rect.width() * frac
            # Subtle bottom-edge zero reference tick (never cuts through label/value text)
            painter.fillRect(QRectF(zero_x - 0.5, rect.bottom() - 5.0, 1.0, 5.0), QColor(255, 255, 255, 65))
            x0, x1 = min(zero_x, val_x), max(zero_x, val_x)
            if x1 - x0 > 0.5:
                grad = QLinearGradient(zero_x, 0.0, val_x, 0.0)
                grad.setColorAt(0.0, fill_lo)
                grad.setColorAt(1.0, fill_hi)
                painter.fillRect(QRectF(x0, rect.top(), x1 - x0, rect.height()), grad)
                if enabled:
                    painter.fillRect(QRectF(x0, rect.bottom() - 2.0, x1 - x0, 2.0), accent)
        else:
            fill_w = rect.width() * frac
            if fill_w > 0.5:
                fill_rect = QRectF(rect.left(), rect.top(), fill_w, rect.height())
                grad = QLinearGradient(fill_rect.left(), 0.0, fill_rect.right(), 0.0)
                grad.setColorAt(0.0, fill_lo)
                grad.setColorAt(1.0, fill_hi)
                painter.fillRect(fill_rect, grad)
                if enabled:
                    painter.fillRect(QRectF(rect.left(), rect.bottom() - 2.0, fill_w, 2.0), accent)
        painter.restore()

        if self.isSliderDown():
            border_color = accent
        elif self._hovered and enabled:
            border_color = QColor("#434855")
        else:
            border_color = QColor("#2c2f36")
        painter.setPen(QPen(border_color, 1.0))
        painter.drawPath(path)

        left_pad = 7.5
        if self._swatch_color is not None:
            dot_d = 8.5
            dot_rect = QRectF(rect.left() + 7.5, rect.center().y() - dot_d * 0.5, dot_d, dot_d)
            sw = QColor(self._swatch_color)
            if not enabled:
                sw.setAlpha(100)
            painter.setPen(QPen(QColor(255, 255, 255, 75 if enabled else 30), 1.0))
            painter.setBrush(sw)
            painter.drawEllipse(dot_rect)
            left_pad = 21.5

        text_rect = rect.adjusted(left_pad, 0.0, -7.5, 0.0)
        if self._emphasize_value:
            lbl_font = QFont(painter.font())
            lbl_font.setPointSizeF(max(8.0, lbl_font.pointSizeF() - 0.6))
            painter.setFont(lbl_font)
            painter.setPen(QColor("#9299a7" if enabled else "#5c626e"))
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._left_text)

            if self._right_text:
                val_font = QFont(self.font())
                val_font.setStyleHint(QFont.StyleHint.Monospace)
                val_font.setPointSizeF(max(8.0, val_font.pointSizeF() - 0.5))
                val_font.setWeight(QFont.Weight.DemiBold)
                painter.setFont(val_font)
                painter.setPen(QColor("#f0f3f8" if enabled else "#5c626e"))
                painter.drawText(text_rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self._right_text)
        else:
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


class ProgressButton(QPushButton):
    """Studio-styled push button with an integrated animated progress bar and completion pulse."""

    def __init__(self, text: str = "", parent: QWidget | None = None):
        super().__init__(text, parent)
        self._busy = False
        self._done_flash = False
        self._done_until = 0.0
        self._target_progress = 0.0
        self._display_progress = 0.0
        self._creep_cap = 0.55
        self._progress_label = ""
        self._shimmer_phase = 0.0
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(30)
        self._anim_timer.timeout.connect(self._tick_animation)

    @property
    def progress_percent(self) -> int:
        return int(round(self._target_progress * 100.0))

    @property
    def progress_label(self) -> str:
        return self._progress_label

    @property
    def is_progress_active(self) -> bool:
        return self._busy

    def start_progress(self, label: str, percent: int = 5, *, creep_to: int = 55) -> None:
        self._busy = True
        self._done_flash = False
        self._progress_label = label.strip()
        pct = max(0.0, min(1.0, float(percent) / 100.0))
        self._target_progress = pct
        self._display_progress = pct
        self._creep_cap = max(pct, min(0.95, float(creep_to) / 100.0))
        self._shimmer_phase = 0.0
        if not self._anim_timer.isActive():
            self._anim_timer.start()
        self.update()

    def set_progress(self, percent: int, label: str = "", *, creep_to: int | None = None) -> None:
        if not self._busy:
            cap = min(95, max(int(percent), 55)) if creep_to is None else int(creep_to)
            self.start_progress(label or self.text().strip(), percent, creep_to=cap)
            return
        pct = max(0.0, min(1.0, float(percent) / 100.0))
        self._target_progress = max(self._target_progress, pct)
        if label:
            self._progress_label = label.strip()
        if creep_to is not None:
            self._creep_cap = max(self._target_progress, min(0.95, float(creep_to) / 100.0))
        self.update()

    def finish_progress(self, success: bool = True, done_label: str = "") -> None:
        self._busy = False
        if success:
            self._done_flash = True
            self._target_progress = 1.0
            self._display_progress = 1.0
            self._progress_label = (done_label or "Ready").strip()
            self._done_until = time.monotonic() + 0.55
            if not self._anim_timer.isActive():
                self._anim_timer.start()
            self.update()
        else:
            self.reset_progress()

    def reset_progress(self) -> None:
        self._busy = False
        self._done_flash = False
        self._target_progress = 0.0
        self._display_progress = 0.0
        self._progress_label = ""
        self._anim_timer.stop()
        self.update()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self._anim_timer.stop()
        super().hideEvent(event)

    def _tick_animation(self) -> None:
        if self._done_flash:
            if time.monotonic() >= self._done_until:
                self.reset_progress()
            else:
                self.update()
            return
        if not self._busy:
            self._anim_timer.stop()
            return
        if self._target_progress < self._creep_cap:
            self._target_progress = min(self._creep_cap, self._target_progress + 0.0055)
        self._display_progress += (self._target_progress - self._display_progress) * 0.24
        if abs(self._target_progress - self._display_progress) < 0.002:
            self._display_progress = self._target_progress
        self._shimmer_phase = (self._shimmer_phase + 0.035) % 1.4
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if not self._busy and not self._done_flash:
            super().paintEvent(event)
            return
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0.5, 0.5, max(1.0, self.width() - 1.0), max(1.0, self.height() - 1.0))
        clip_path = QPainterPath()
        clip_path.addRoundedRect(rect, 4.0, 4.0)

        painter.fillPath(clip_path, QColor("#161920"))

        frac = max(0.0, min(1.0, self._display_progress))
        fill_w = max(4.0, rect.width() * frac) if frac > 0.0 else 0.0

        painter.save()
        painter.setClipPath(clip_path)
        if fill_w > 0.5:
            fill_rect = QRectF(rect.left(), rect.top(), fill_w, rect.height())
            grad = QLinearGradient(fill_rect.left(), 0.0, max(fill_rect.right(), rect.left() + 40.0), 0.0)
            if self._done_flash:
                grad.setColorAt(0.0, QColor("#368a5c"))
                grad.setColorAt(0.6, QColor("#4eb379"))
                grad.setColorAt(1.0, QColor("#67d195"))
            else:
                grad.setColorAt(0.0, QColor("#336cb5"))
                grad.setColorAt(0.6, QColor("#5c9ce6"))
                grad.setColorAt(1.0, QColor("#7cc0ff"))
            painter.fillRect(fill_rect, grad)

            if self._busy and fill_w > 14.0:
                painter.save()
                fill_clip = QPainterPath()
                fill_clip.addRect(fill_rect)
                painter.setClipPath(fill_clip, Qt.ClipOperation.IntersectClip)
                sweep_x = rect.left() + (self._shimmer_phase - 0.2) * rect.width()
                band_w = max(28.0, rect.width() * 0.24)
                shimmer = QLinearGradient(sweep_x - band_w * 0.5, 0.0, sweep_x + band_w * 0.5, rect.height() * 0.35)
                shimmer.setColorAt(0.0, QColor(255, 255, 255, 0))
                shimmer.setColorAt(0.5, QColor(255, 255, 255, 42))
                shimmer.setColorAt(1.0, QColor(255, 255, 255, 0))
                painter.fillRect(QRectF(sweep_x - band_w * 0.6, rect.top(), band_w * 1.2, rect.height()), shimmer)
                painter.restore()

            if 0.02 < frac < 0.995:
                cap_color = QColor("#b5dcff") if not self._done_flash else QColor("#c3f5d6")
                painter.fillRect(QRectF(rect.left() + max(0.0, fill_w - 2.0), rect.top(), 2.0, rect.height()), cap_color)
        painter.restore()

        border_color = QColor("#5ec285") if self._done_flash else QColor("#4677b3")
        painter.setPen(QPen(border_color, 1.0))
        painter.drawPath(clip_path)

        base_font = QFont(self.font())
        base_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(base_font)
        if self._done_flash:
            display_text = f"{self._progress_label or 'Ready'}  ✓"
        else:
            pct_int = max(0, min(100, int(round(frac * 100.0))))
            label = self._progress_label or self.text().strip() or "Working…"
            display_text = f"{label}  {pct_int}%"

        text_rect = rect.adjusted(10.0, 0.0, -10.0, 0.0)
        flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextSingleLine
        painter.setPen(QColor(10, 14, 20, 190))
        painter.drawText(text_rect.translated(0.0, 1.0), flags, display_text)
        painter.setPen(QColor("#f4f7fb"))
        painter.drawText(text_rect, flags, display_text)
        painter.end()


NODE_HEIGHT_MIN_HU = -512.0
NODE_HEIGHT_STEP_HU = 16.0
BASE_RADIUS_MIN_HU = 512.0
BASE_RADIUS_MAX_HU = 4096.0
BASE_RADIUS_STEP_HU = 64.0
RESOURCE_RADIUS_MIN_HU = 256.0
RESOURCE_RADIUS_MAX_HU = 2048.0
RESOURCE_RADIUS_STEP_HU = 32.0
JUNCTION_RADIUS_MIN_HU = 128.0
JUNCTION_RADIUS_MAX_HU = 4096.0
JUNCTION_RADIUS_STEP_HU = 64.0
HEIGHT_VARIATION_MAX_HU = 256.0
HEIGHT_VARIATION_STEP_HU = 8.0
RESOURCE_VALUE_MIN = 0.25
RESOURCE_VALUE_MAX = 5.0
RESOURCE_VALUE_SLIDER_MIN = 5  # 0.5x
RESOURCE_VALUE_SLIDER_MAX = 40  # 4.0x
RESOURCE_VALUE_SLIDER_STEP = 0.1


def _strip_divider(parent: QWidget) -> QFrame:
    sep = QFrame(parent)
    sep.setObjectName("toolOptionDivider")
    sep.setFixedSize(1, 18)
    return sep


def _configure_strip_slider(
    parent: QWidget, *, minimum: int, maximum: int, value: int, width: int, tooltip: str,
    bipolar: bool = False, default_value: int | None = None, accent: str | None = None,
) -> ScrubSlider:
    slider = ScrubSlider(parent)
    slider.setRange(minimum, maximum)
    slider.setValue(value)
    slider.setFixedSize(width, 26)
    slider.set_emphasize_value(True)
    slider.set_wheel_scrub(True)
    if bipolar:
        slider.set_bipolar(True)
    if default_value is not None:
        slider.set_default_value(default_value)
    if accent is not None:
        slider.set_accent_color(accent)
    slider.setToolTip(tooltip)
    return slider


def _make_strip_spin(
    parent: QWidget, *, minimum: float, maximum: float, step: float, decimals: int,
    suffix: str, max_width: int, tooltip: str,
) -> QDoubleSpinBox:
    spin = QDoubleSpinBox(parent)
    spin.setRange(minimum, maximum)
    spin.setSingleStep(step)
    spin.setDecimals(decimals)
    spin.setSuffix(suffix)
    spin.setFixedHeight(26)
    spin.setMaximumWidth(max_width)
    spin.setToolTip(tooltip)
    return spin


def _set_blocked(widget, setter, value) -> None:
    was = widget.blockSignals(True)
    setter(value)
    widget.blockSignals(was)


class _NodeHeightStrip(QFrame):
    """Shared inline base for Base, Resource, and Junction elevation and pad-radius controls."""

    height_committed = Signal(float)
    radius_previewed = Signal(float)
    radius_committed = Signal(float)
    radius_reset_requested = Signal()

    def __init__(
        self,
        default_title: str,
        height_tip: str,
        slider_tip: str,
        *,
        slider_width: int = 114,
        embedded: bool = True,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("selectionInlineStrip" if embedded else "routeInspectorBar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, not embedded)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self._max_height_hu = 2048.0
        self._radius_min_hu = 256.0
        self._radius_step_hu = 64.0
        self._default_radius_hu = 1024.0
        self.radius_slider: ScrubSlider | None = None
        self.radius_spin: QDoubleSpinBox | None = None
        self.radius_auto_button: QToolButton | None = None

        self.title_label = QLabel(default_title, self)
        self.title_label.setObjectName("inspectorContextBadge")
        if embedded:
            self.title_label.setVisible(False)

        self.height_spin = _make_strip_spin(
            self, minimum=NODE_HEIGHT_MIN_HU, maximum=self._max_height_hu,
            step=NODE_HEIGHT_STEP_HU, decimals=0, suffix=" HU", max_width=78, tooltip=height_tip,
        )
        self.height_spin.editingFinished.connect(lambda: self._commit_height(float(self.height_spin.value())))

        self.height_slider = _configure_strip_slider(
            self, minimum=int(NODE_HEIGHT_MIN_HU // NODE_HEIGHT_STEP_HU),
            maximum=int(self._max_height_hu // NODE_HEIGHT_STEP_HU),
            value=0, width=slider_width, tooltip=slider_tip, bipolar=True, default_value=0,
        )
        self.height_slider.set_display_text("Height", "0")
        self.height_slider.valueChanged.connect(self._on_height_slider_changed)
        self.height_slider.sliderReleased.connect(self._on_height_slider_released)

        self.warning_label = QLabel("", self)
        self.warning_label.setStyleSheet("color: #f2b84b; font-weight: 600;")
        self.warning_label.setVisible(False)

        self._row = QHBoxLayout(self)
        self._row.setContentsMargins(0, 0, 0, 0) if embedded else self._row.setContentsMargins(10, 5, 10, 5)
        self._row.setSpacing(6)
        if not embedded:
            self._row.addWidget(self.title_label)
        self._row.addWidget(self.height_slider)
        self._row.addWidget(self.height_spin)

    def _sync_height_widgets(self, bh: float, max_height_hu: float) -> None:
        self._max_height_hu = max(512.0, float(max_height_hu))
        self.height_spin.blockSignals(True)
        self.height_slider.blockSignals(True)
        self.height_spin.setRange(NODE_HEIGHT_MIN_HU, self._max_height_hu)
        self.height_slider.setRange(
            int(NODE_HEIGHT_MIN_HU // NODE_HEIGHT_STEP_HU),
            int(math.ceil(self._max_height_hu / NODE_HEIGHT_STEP_HU)),
        )
        self.height_spin.setValue(bh)
        self.height_slider.setValue(
            max(self.height_slider.minimum(), min(self.height_slider.maximum(), round(bh / NODE_HEIGHT_STEP_HU)))
        )
        self.height_spin.blockSignals(False)
        self.height_slider.blockSignals(False)
        self.height_slider.set_display_text("Height", f"{bh:+.0f}" if bh else "0")

    def _commit_height(self, val: float) -> None:
        step = max(self.height_slider.minimum(), min(self.height_slider.maximum(), round(val / NODE_HEIGHT_STEP_HU)))
        _set_blocked(self.height_spin, self.height_spin.setValue, val)
        _set_blocked(self.height_slider, self.height_slider.setValue, step)
        self.height_slider.set_display_text("Height", f"{val:+.0f}" if val else "0")
        self.height_committed.emit(val)

    def _on_height_slider_changed(self, step: int) -> None:
        val = float(step) * NODE_HEIGHT_STEP_HU
        _set_blocked(self.height_spin, self.height_spin.setValue, val)
        self.height_slider.set_display_text("Height", f"{val:+.0f}" if val else "0")
        if not self.height_slider.isSliderDown():
            self.height_committed.emit(val)

    def _on_height_slider_released(self) -> None:
        val = float(self.height_slider.value()) * NODE_HEIGHT_STEP_HU
        self.height_slider.set_display_text("Height", f"{val:+.0f}" if val else "0")
        self.height_committed.emit(val)

    def _init_radius_controls(
        self,
        *,
        min_hu: float,
        max_hu: float,
        step_hu: float,
        default_hu: float,
        slider_width: int,
        slider_tip: str,
        auto_tip: str,
        include_spin: bool = False,
        spin_tip: str = "",
    ) -> tuple[QWidget, ...]:
        self._radius_min_hu = float(min_hu)
        self._radius_step_hu = float(step_hu)
        self._default_radius_hu = max(float(min_hu), float(default_hu))
        default_step = int(round(self._default_radius_hu / self._radius_step_hu))
        self.radius_slider = _configure_strip_slider(
            self,
            minimum=int(round(min_hu / step_hu)),
            maximum=int(round(max_hu / step_hu)),
            value=default_step,
            width=slider_width,
            tooltip=slider_tip,
            default_value=default_step,
        )
        self.radius_slider.set_display_text("Radius", f"{self._default_radius_hu:.0f}")
        self.radius_slider.valueChanged.connect(self._on_radius_slider_changed)
        self.radius_slider.sliderReleased.connect(self._on_radius_slider_released)
        widgets: list[QWidget] = [self.radius_slider]
        if include_spin:
            self.radius_spin = _make_strip_spin(
                self,
                minimum=min_hu,
                maximum=max_hu,
                step=step_hu,
                decimals=0,
                suffix=" HU",
                max_width=82,
                tooltip=spin_tip or slider_tip,
            )
            self.radius_spin.editingFinished.connect(self._on_radius_spin_finished)
            widgets.append(self.radius_spin)
        self.radius_auto_button = QToolButton(self)
        self.radius_auto_button.setObjectName("toolOptionChip")
        self.radius_auto_button.setFixedHeight(26)
        self.radius_auto_button.setText("Auto")
        self.radius_auto_button.setToolTip(auto_tip)
        self.radius_auto_button.clicked.connect(self.radius_reset_requested)
        widgets.append(self.radius_auto_button)
        return tuple(widgets)

    def _sync_radius_widgets(self, custom_radius: float | None, default_radius_hu: float) -> None:
        if self.radius_slider is None:
            return
        self._default_radius_hu = max(self._radius_min_hu, float(default_radius_hu or self._radius_min_hu))
        eff_r = float(custom_radius) if custom_radius is not None else self._default_radius_hu
        step = max(
            self.radius_slider.minimum(),
            min(self.radius_slider.maximum(), round(eff_r / self._radius_step_hu)),
        )
        default_step = max(
            self.radius_slider.minimum(),
            min(self.radius_slider.maximum(), round(self._default_radius_hu / self._radius_step_hu)),
        )
        self.radius_slider.set_default_value(default_step)
        if self.radius_spin is not None:
            _set_blocked(self.radius_spin, self.radius_spin.setValue, eff_r)
        _set_blocked(self.radius_slider, self.radius_slider.setValue, step)
        self.radius_slider.set_display_text("Radius", f"{eff_r:.0f}")
        if self.radius_auto_button is not None:
            self.radius_auto_button.setEnabled(custom_radius is not None)

    def set_radius_preview_display(self, radius_hu: float) -> None:
        if self.radius_slider is None:
            return
        step = max(
            self.radius_slider.minimum(),
            min(self.radius_slider.maximum(), round(float(radius_hu) / self._radius_step_hu)),
        )
        if self.radius_spin is not None:
            _set_blocked(self.radius_spin, self.radius_spin.setValue, float(radius_hu))
        _set_blocked(self.radius_slider, self.radius_slider.setValue, step)
        self.radius_slider.set_display_text("Radius", f"{float(radius_hu):.0f}")

    def _on_radius_spin_finished(self) -> None:
        if self.radius_spin is None or self.radius_slider is None:
            return
        val = float(self.radius_spin.value())
        step = max(
            self.radius_slider.minimum(),
            min(self.radius_slider.maximum(), round(val / self._radius_step_hu)),
        )
        _set_blocked(self.radius_slider, self.radius_slider.setValue, step)
        self.radius_slider.set_display_text("Radius", f"{val:.0f}")
        self.radius_committed.emit(val)

    def _on_radius_slider_changed(self, step: int) -> None:
        if self.radius_slider is None:
            return
        val = float(step) * self._radius_step_hu
        if self.radius_spin is not None:
            _set_blocked(self.radius_spin, self.radius_spin.setValue, val)
        self.radius_slider.set_display_text("Radius", f"{val:.0f}")
        (self.radius_previewed if self.radius_slider.isSliderDown() else self.radius_committed).emit(val)

    def _on_radius_slider_released(self) -> None:
        if self.radius_slider is None:
            return
        val = float(self.radius_slider.value()) * self._radius_step_hu
        self.radius_slider.set_display_text("Radius", f"{val:.0f}")
        self.radius_committed.emit(val)

    def set_warning(self, message: str) -> None:
        text = message.strip()
        self.warning_label.setText(text)
        self.warning_label.setVisible(bool(text))


class JunctionInspector(_NodeHeightStrip):
    """Inline docked strip for editing a selected junction's height, radius, and floor variation."""

    height_variation_committed = Signal(float)

    def __init__(self, parent: QWidget | None = None, *, embedded: bool = True):
        super().__init__(
            "Selected junction:",
            "Target base height of this junction in Hammer units (negative values carve depressions/craters).",
            "Drag or scroll to adjust this junction's base height in 16 HU steps (double-click resets to 0).",
            slider_width=108, embedded=embedded, parent=parent,
        )
        radius_widgets = self._init_radius_controls(
            min_hu=JUNCTION_RADIUS_MIN_HU,
            max_hu=JUNCTION_RADIUS_MAX_HU,
            step_hu=JUNCTION_RADIUS_STEP_HU,
            default_hu=1800.0,
            slider_width=108,
            slider_tip="Drag to preview and adjust this junction's flat pad radius on the map.",
            auto_tip="Reset this junction's radius to the global terrain setting.",
            include_spin=True,
            spin_tip="Individual flat basin radius of this junction in Hammer units.",
        )

        self.variation_spin = _make_strip_spin(
            self, minimum=0.0, maximum=HEIGHT_VARIATION_MAX_HU,
            step=HEIGHT_VARIATION_STEP_HU, decimals=0, suffix=" HU", max_width=72,
            tooltip="Local fine height variation inside this junction (short bumps/dips, 0 = flat). For long rolling swells, use Tuning → Local floor undulation.",
        )
        self.variation_spin.editingFinished.connect(
            lambda: self.height_variation_committed.emit(float(self.variation_spin.value()))
        )

        var_lbl = QLabel("Var", self)
        var_lbl.setObjectName("inspectorFieldLabel")
        for w in (
            _strip_divider(self), *radius_widgets,
            _strip_divider(self), var_lbl, self.variation_spin, self.warning_label,
        ):
            self._row.addWidget(w)
        if not embedded:
            self._row.addStretch(1)
        self.setVisible(False)

    def set_junction(
        self, junction, *, default_radius_hu: float = 1800.0, max_height_hu: float = 2048.0, warning_text: str = "",
    ) -> None:
        visible = junction is not None
        self.setVisible(visible)
        if not visible:
            self.set_warning("")
            return
        self.title_label.setText(f"Junction {junction.junction_id}:")
        self._sync_height_widgets(float(junction.base_height), max_height_hu)
        self._sync_radius_widgets(junction.radius, default_radius_hu or 640.0)
        _set_blocked(self.variation_spin, self.variation_spin.setValue, float(junction.height_variation))
        self.set_warning(warning_text)


class ResourceInspector(_NodeHeightStrip):
    """Inline docked strip for editing a selected resource node's elevation, pad radius, and value multiplier."""

    value_multiplier_committed = Signal(float)

    def __init__(self, parent: QWidget | None = None, *, embedded: bool = True):
        super().__init__(
            "Selected resource:",
            "Target base height of this resource node in Hammer units (negative values carve depressions/craters).",
            "Adjust this resource node's base height in 16 HU steps (double-click resets to 0).",
            slider_width=106, embedded=embedded, parent=parent,
        )
        self.reset_button = QToolButton(self)
        self.reset_button.setObjectName("toolOptionChip")
        self.reset_button.setFixedHeight(26)
        self.reset_button.setText("0 HU")
        self.reset_button.setToolTip("Reset this resource node's base height to 0 HU.")
        self.reset_button.clicked.connect(lambda: self._commit_height(0.0))

        radius_widgets = self._init_radius_controls(
            min_hu=RESOURCE_RADIUS_MIN_HU,
            max_hu=RESOURCE_RADIUS_MAX_HU,
            step_hu=RESOURCE_RADIUS_STEP_HU,
            default_hu=512.0,
            slider_width=104,
            slider_tip="Drag to preview and adjust this resource node's flat pad radius (HU; double-click resets).",
            auto_tip="Reset this resource node's pad radius to the global terrain setting.",
        )

        self.value_slider = _configure_strip_slider(
            self, minimum=RESOURCE_VALUE_SLIDER_MIN, maximum=RESOURCE_VALUE_SLIDER_MAX,
            value=10, width=98, tooltip="Resource income multiplier (0.5×–4.0×; double-click resets to 1.0×).",
            default_value=10, accent="#f2c14e",
        )
        self.value_slider.set_display_text("Value", "1.0×")
        self.value_slider.valueChanged.connect(self._on_value_slider_changed)
        self.value_slider.sliderReleased.connect(self._on_value_slider_released)

        self.value_spin = _make_strip_spin(
            self, minimum=RESOURCE_VALUE_MIN, maximum=RESOURCE_VALUE_MAX,
            step=0.25, decimals=2, suffix="×", max_width=68,
            tooltip="Resource point income rate multiplier (1.00× = standard refinery output).",
        )
        self.value_spin.editingFinished.connect(self._on_value_spin_finished)

        for w in (
            self.reset_button, _strip_divider(self), *radius_widgets,
            _strip_divider(self), self.value_slider, self.value_spin, self.warning_label,
        ):
            self._row.addWidget(w)
        if not embedded:
            self._row.addStretch(1)
        self.setVisible(False)

    @staticmethod
    def _format_multiplier(val: float) -> str:
        return f"{val:.1f}×" if abs(val * 10.0 - round(val * 10.0)) < 1e-4 else f"{val:.2f}×"

    def _sync_value_widgets(self, val: float) -> None:
        clamped = max(RESOURCE_VALUE_MIN, min(RESOURCE_VALUE_MAX, float(val)))
        step = max(self.value_slider.minimum(), min(self.value_slider.maximum(), round(clamped / RESOURCE_VALUE_SLIDER_STEP)))
        _set_blocked(self.value_spin, self.value_spin.setValue, clamped)
        _set_blocked(self.value_slider, self.value_slider.setValue, step)
        self.value_slider.set_display_text("Value", self._format_multiplier(clamped))

    def _on_value_spin_finished(self) -> None:
        val = round(float(self.value_spin.value()), 2)
        self._sync_value_widgets(val)
        self.value_multiplier_committed.emit(val)

    def _on_value_slider_changed(self, step: int) -> None:
        val = round(float(step) * RESOURCE_VALUE_SLIDER_STEP, 2)
        _set_blocked(self.value_spin, self.value_spin.setValue, val)
        self.value_slider.set_display_text("Value", self._format_multiplier(val))
        if not self.value_slider.isSliderDown():
            self.value_multiplier_committed.emit(val)

    def _on_value_slider_released(self) -> None:
        val = round(float(self.value_slider.value()) * RESOURCE_VALUE_SLIDER_STEP, 2)
        self.value_slider.set_display_text("Value", self._format_multiplier(val))
        self.value_multiplier_committed.emit(val)

    def set_resource(
        self, resource, *, default_radius_hu: float = 512.0, max_height_hu: float = 2048.0, warning_text: str = "",
    ) -> None:
        visible = resource is not None
        self.setVisible(visible)
        if not visible:
            self.set_warning("")
            return
        self.title_label.setText(f"Resource {resource.resource_id}:")
        self._sync_height_widgets(float(resource.base_height), max_height_hu)
        self._sync_radius_widgets(getattr(resource, "radius_hu", None), default_radius_hu)
        self._sync_value_widgets(float(resource.value_multiplier))
        self.set_warning(warning_text)


class BaseInspector(_NodeHeightStrip):
    """Inline docked strip for editing a selected faction base's elevation, pad radius, and starter layout."""

    starter_buildings_reset_requested = Signal()

    def __init__(self, parent: QWidget | None = None, *, embedded: bool = True):
        super().__init__(
            "Selected base:",
            "Manual elevation offset in Hammer units (0 HU uses dynamic terrain-adaptive auto height on isolated bases; negative values lower the plateau).",
            "Adjust this faction base's height offset in 16 HU steps (0 HU = auto terrain-adaptive base height; double-click resets to 0).",
            slider_width=114, embedded=embedded, parent=parent,
        )
        self.reset_button = QToolButton(self)
        self.reset_button.setObjectName("toolOptionChip")
        self.reset_button.setFixedHeight(26)
        self.reset_button.setText("0 HU")
        self.reset_button.setToolTip(
            "Reset manual height offset to 0 HU (uses dynamic terrain-adaptive auto height on isolated bases)."
        )
        self.reset_button.clicked.connect(lambda: self._commit_height(0.0))
        radius_widgets = self._init_radius_controls(
            min_hu=BASE_RADIUS_MIN_HU,
            max_hu=BASE_RADIUS_MAX_HU,
            step_hu=BASE_RADIUS_STEP_HU,
            default_hu=2048.0,
            slider_width=114,
            slider_tip="Drag to preview and adjust this base's flat pad radius (HU; double-click resets to global).",
            auto_tip="Reset this base's pad radius to the global terrain setting.",
        )
        self.reset_buildings_button = QToolButton(self)
        self.reset_buildings_button.setObjectName("toolOptionChip")
        self.reset_buildings_button.setFixedHeight(26)
        self.reset_buildings_button.setText("Reset Bldgs")
        self.reset_buildings_button.setToolTip(
            "Reset all moved, rotated, or deleted starter buildings (including Command Vehicle) for this base back to Auto-Layout."
        )
        self.reset_buildings_button.setVisible(False)
        self.reset_buildings_button.clicked.connect(self.starter_buildings_reset_requested)
        for w in (self.reset_button, _strip_divider(self), *radius_widgets, self.reset_buildings_button, self.warning_label):
            self._row.addWidget(w)
        if not embedded:
            self._row.addStretch(1)
        self.setVisible(False)

    def set_base(
        self,
        base,
        *,
        default_radius_hu: float = 2048.0,
        max_height_hu: float = 2048.0,
        warning_text: str = "",
        has_starter_overrides: bool = False,
    ) -> None:
        visible = base is not None
        self.setVisible(visible)
        if not visible:
            self.reset_buildings_button.setVisible(False)
            self.set_warning("")
            return
        self.title_label.setText(f"{base.faction.value} Base:")
        self._sync_height_widgets(float(base.base_height), max_height_hu)
        self._sync_radius_widgets(getattr(base, "radius_hu", None), default_radius_hu)
        self.reset_buildings_button.setVisible(bool(has_starter_overrides))
        self.set_warning(warning_text)


class RouteInspector(QFrame):
    """Inline docked strip for editing a selected route's type, corridor width, presets, and variation."""

    route_type_changed = Signal(str)
    width_previewed = Signal(float)
    width_committed = Signal(float)
    height_variation_committed = Signal(float)
    bend_requested = Signal()

    _WIDTH_PRESETS_HU: tuple[int, ...] = (512, 1024, 1536, 2048, 3072)

    def __init__(self, parent: QWidget | None = None, *, embedded: bool = True):
        super().__init__(parent)
        self.setObjectName("selectionInlineStrip" if embedded else "routeInspectorBar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, not embedded)
        self.setFrameShape(QFrame.Shape.NoFrame)

        self.type_combo = QComboBox(self)
        self.type_combo.setObjectName("toolOptionCombo")
        self.type_combo.setFixedHeight(26)
        self.type_combo.addItem("Main route", RouteType.MAIN.value)
        self.type_combo.addItem("Side route", RouteType.SIDE.value)
        self.type_combo.currentIndexChanged.connect(
            lambda _i: self.route_type_changed.emit(str(self.type_combo.currentData() or RouteType.MAIN.value))
        )

        self.width_slider = _configure_strip_slider(
            self, minimum=4, maximum=64, value=32, width=114,
            tooltip="Drag or scroll to adjust this route's corridor width (256–4096 HU).", default_value=32,
        )
        self.width_slider.set_display_text("Width", "2048")
        self.width_slider.valueChanged.connect(self._on_slider_changed)
        self.width_slider.sliderReleased.connect(self._on_slider_released)

        self.width_edit = QLineEdit(self)
        self.width_edit.setFixedHeight(26)
        self.width_edit.setPlaceholderText("HU")
        self.width_edit.setToolTip("Route width in Hammer units (a tank is roughly 200 wide).")
        self.width_edit.setMaximumWidth(64)
        self.width_edit.editingFinished.connect(self._on_width_edit_finished)

        self.preset_buttons: dict[int, QToolButton] = {}
        self.variation_spin = _make_strip_spin(
            self, minimum=0.0, maximum=HEIGHT_VARIATION_MAX_HU,
            step=HEIGHT_VARIATION_STEP_HU, decimals=0, suffix=" HU", max_width=72,
            tooltip="Local fine height variation along this route (short bumps/dips, 0 = flat). For long rolling swells, use Tuning → Local floor undulation.",
        )
        self.variation_spin.editingFinished.connect(
            lambda: self.height_variation_committed.emit(float(self.variation_spin.value()))
        )

        self.bend_button = QPushButton("Bend", self)
        self.bend_button.setObjectName("toolOptionAction")
        self.bend_button.setFixedHeight(26)
        self.bend_button.setToolTip("Switch to the curve tool (C) and pull the route sideways.")
        self.bend_button.clicked.connect(self.bend_requested)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0) if embedded else layout.setContentsMargins(10, 5, 10, 5)
        layout.setSpacing(5)
        if not embedded:
            badge = QLabel("Selected route:", self)
            badge.setObjectName("inspectorContextBadge")
            layout.addWidget(badge)
        layout.addWidget(self.type_combo)
        layout.addWidget(self.width_slider)
        layout.addWidget(self.width_edit)
        for preset in self._WIDTH_PRESETS_HU:
            btn = QToolButton(self)
            btn.setObjectName("toolOptionChip")
            btn.setFixedHeight(26)
            btn.setText(str(preset))
            btn.setCheckable(True)
            btn.setToolTip(f"Set this route's width to {preset} HU.")
            btn.clicked.connect(lambda _c=False, w=float(preset): self._apply_preset(w))
            layout.addWidget(btn)
            self.preset_buttons[preset] = btn
        layout.addWidget(_strip_divider(self))
        var_lbl = QLabel("Var", self)
        var_lbl.setObjectName("inspectorFieldLabel")
        layout.addWidget(var_lbl)
        layout.addWidget(self.variation_spin)
        layout.addWidget(self.bend_button)
        if not embedded:
            layout.addStretch(1)
        self.setVisible(False)

    def _sync_slider_and_presets(self, width_hu: float) -> None:
        step = max(self.width_slider.minimum(), min(self.width_slider.maximum(), round(float(width_hu) / 64.0)))
        _set_blocked(self.width_slider, self.width_slider.setValue, step)
        self.width_slider.set_display_text("Width", f"{float(width_hu):g}")
        for preset, btn in self.preset_buttons.items():
            _set_blocked(btn, btn.setChecked, abs(float(width_hu) - float(preset)) < 0.5)

    def _on_slider_changed(self, value: int) -> None:
        width = float(value * 64)
        _set_blocked(self.width_edit, self.width_edit.setText, f"{width:g}")
        self.width_slider.set_display_text("Width", f"{width:g}")
        for preset, btn in self.preset_buttons.items():
            _set_blocked(btn, btn.setChecked, abs(width - float(preset)) < 0.5)
        (self.width_previewed if self.width_slider.isSliderDown() else self.width_committed).emit(width)

    def _on_slider_released(self) -> None:
        width = float(self.width_slider.value() * 64)
        self.width_slider.set_display_text("Width", f"{width:g}")
        self.width_committed.emit(width)

    def _on_width_edit_finished(self) -> None:
        try:
            width = float(self.width_edit.text().strip())
        except ValueError:
            self.set_width_display(float(self.width_slider.value() * 64))
            return
        if width <= 0.0:
            self.set_width_display(float(self.width_slider.value() * 64))
            return
        self._sync_slider_and_presets(width)
        self.width_committed.emit(width)

    def _apply_preset(self, width_hu: float) -> None:
        self.set_width_display(width_hu)
        self.width_committed.emit(width_hu)

    def set_width_display(self, width_hu: float) -> None:
        _set_blocked(self.width_edit, self.width_edit.setText, f"{float(width_hu):g}")
        self._sync_slider_and_presets(width_hu)

    def set_route(self, route) -> None:
        visible = route is not None
        self.setVisible(visible)
        if not visible:
            return
        _set_blocked(self.type_combo, self.type_combo.setCurrentIndex, self.type_combo.findData(route.route_type.value))
        _set_blocked(self.width_edit, self.width_edit.setText, f"{route.width_hu:g}")
        _set_blocked(self.variation_spin, self.variation_spin.setValue, float(route.height_variation))
        self._sync_slider_and_presets(route.width_hu)


__all__ = [
    "BASE_RADIUS_MAX_HU", "BASE_RADIUS_MIN_HU", "BASE_RADIUS_STEP_HU",
    "BaseInspector", "HEIGHT_VARIATION_MAX_HU", "HEIGHT_VARIATION_STEP_HU",
    "JUNCTION_RADIUS_MAX_HU", "JUNCTION_RADIUS_MIN_HU", "JUNCTION_RADIUS_STEP_HU",
    "JunctionInspector", "NODE_HEIGHT_MIN_HU", "NODE_HEIGHT_STEP_HU", "ProgressButton",
    "RESOURCE_RADIUS_MAX_HU", "RESOURCE_RADIUS_MIN_HU", "RESOURCE_RADIUS_STEP_HU",
    "RESOURCE_VALUE_MAX", "RESOURCE_VALUE_MIN", "ResourceInspector", "RouteInspector",
    "ScrubSlider", "inspector_field_label", "inspector_footer", "inspector_form",
    "inspector_section",
]
