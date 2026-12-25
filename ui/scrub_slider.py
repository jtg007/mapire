"""Precision Dark Studio ScrubSlider 2.0 (Blender 4 / UE5 style).

Features:
- Calm neutral graphite fill at rest so the inspector never looks like a wall of blue bars;
  accent steel-blue illuminates strictly on active drag, keyboard edit focus, or override dot.
- Crisp split typography: bright monospace numeric readout + dimmed unit suffix (``HU``, ``%``, ``°``).
- Click-to-Type inline numeric entry (when numeric mapping is configured), drag-to-scrub,
  ``Shift`` fine-precision scrubbing (4× finer), preset-override dot (``•``), and
  double-click / right-click Reset to Default.
"""

from __future__ import annotations

import re

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QApplication, QLineEdit, QMenu, QSlider, QWidget

_UNIT_SPLIT_RE = re.compile(r"^(.*?)(\s*(?:HU|%|°|px|EV|ms|m|s|×|x))$")


def _split_value_and_unit(text: str) -> tuple[str, str]:
    """Split a readout like ``'1536 HU'`` or ``'100%'`` into ``(number_part, unit_part)``."""
    m = _UNIT_SPLIT_RE.match(text)
    if m and m.group(1).strip():
        return m.group(1), m.group(2)
    return text, ""


class ScrubSlider(QSlider):
    """Blender 4 / UE5 horizontal scrub slider: graphite rest track, click-to-type & preset dot."""

    reset_requested = Signal()
    sliderCancelled = Signal(int)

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
        self._show_modified_dot = True
        self._hovered = False

        # Optional linear numeric mapping for Click-to-Type exact entry: real = offset + tick * step
        self._numeric_step: float | None = None
        self._numeric_offset: float = 0.0
        self._numeric_decimals: int = 0
        self._inline_editor: QLineEdit | None = None

        # Drag / click / Shift fine-scrub tracking
        self._press_x: float = 0.0
        self._press_value: int = 0
        self._last_drag_x: float = 0.0
        self._accum_value: float = 0.0
        self._did_drag: bool = False

        self.setFixedHeight(26)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setMouseTracking(True)

    # ------------------------------------------------------------------ Public Configuration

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
        """Set the active drag / override dot accent colour (defaults to Brenodi steel-blue)."""
        self._accent_color = QColor(color) if color is not None else QColor("#5c9ce6")
        self.update()

    def set_emphasize_value(self, emphasize: bool) -> None:
        """Highlight the right-hand numeric readout over a calmer left-hand label."""
        self._emphasize_value = bool(emphasize)
        self.update()

    def set_wheel_scrub(self, enabled: bool) -> None:
        """Allow mouse-wheel nudging by one step when hovered (off by default for scrollable panels)."""
        self._wheel_scrub = bool(enabled)

    def set_default_value(self, value: int | None) -> None:
        """Set an optional archetype/default tick value restored on double-click or right-click."""
        self._default_value = None if value is None else int(value)
        self.update()

    @property
    def default_value(self) -> int | None:
        return self._default_value

    def set_show_modified_dot(self, show: bool) -> None:
        self._show_modified_dot = bool(show)
        self.update()

    @property
    def is_modified_from_default(self) -> bool:
        return self._default_value is not None and self.value() != self._default_value

    def set_numeric_mapping(
        self,
        step: float,
        *,
        offset: float = 0.0,
        decimals: int = 0,
    ) -> None:
        """Enable Blender-style Click-to-Type exact numeric entry: ``real = offset + tick * step``."""
        self._numeric_step = float(step) if step > 0 else None
        self._numeric_offset = float(offset)
        self._numeric_decimals = max(0, int(decimals))

    def real_value(self) -> float:
        if self._numeric_step is None:
            return float(self.value())
        return self._numeric_offset + self.value() * self._numeric_step

    def reset_to_default(self) -> bool:
        if self._default_value is None or not self.isEnabled():
            return False
        target = max(self.minimum(), min(self.maximum(), self._default_value))
        changed = target != self.value()
        self.setSliderDown(False)
        self.setValue(target)
        self.reset_requested.emit()
        if changed:
            self.sliderReleased.emit()
        return changed

    # ------------------------------------------------------------------ Inline Click-to-Type

    def begin_inline_edit(self) -> None:
        """Open an inline monospace number input directly inside the slider frame."""
        if not self.isEnabled() or self._numeric_step is None:
            return
        if self._inline_editor is not None:
            self._inline_editor.setFocus()
            self._inline_editor.selectAll()
            return
        editor = QLineEdit(self)
        editor.setObjectName("scrubSliderInlineEdit")
        val = self.real_value()
        if self._numeric_decimals == 0:
            editor.setText(str(int(round(val))))
        else:
            editor.setText(f"{val:.{self._numeric_decimals}f}".rstrip("0").rstrip("."))
        editor.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        editor.setGeometry(self.rect().adjusted(1, 1, -1, -1))
        editor.setStyleSheet(
            "QLineEdit#scrubSliderInlineEdit {"
            " background: #101217; color: #f3f6fb; border: 1px solid #5c9ce6;"
            " border-radius: 4px; padding: 0 7px; font-family: monospace; font-size: 8.8pt;"
            "}"
        )
        editor.returnPressed.connect(self._commit_inline_edit)
        editor.installEventFilter(self)
        self._inline_editor = editor
        editor.show()
        editor.setFocus(Qt.FocusReason.MouseFocusReason)
        editor.selectAll()

    def _close_inline_edit(self) -> None:
        editor = self._inline_editor
        self._inline_editor = None
        if editor is not None:
            editor.removeEventFilter(self)
            editor.hide()
            editor.deleteLater()
        self.update()

    def _commit_inline_edit(self) -> None:
        editor = self._inline_editor
        if editor is None or self._numeric_step is None:
            self._close_inline_edit()
            return
        raw = editor.text().strip().replace(",", ".")
        raw = re.sub(r"\s*(?:HU|%|°|px|EV|ms|m|s|×|x)$", "", raw, flags=re.IGNORECASE).strip()
        try:
            parsed = float(raw)
        except ValueError:
            self._close_inline_edit()
            return
        tick = int(round((parsed - self._numeric_offset) / self._numeric_step))
        clamped = max(self.minimum(), min(self.maximum(), tick))
        self._close_inline_edit()
        if clamped != self.value():
            self.setValue(clamped)
            self.sliderReleased.emit()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API name
        if watched is self._inline_editor:
            if event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
                self._close_inline_edit()
                return True
            if event.type() == QEvent.Type.FocusOut:
                self._commit_inline_edit()
                return False
        return super().eventFilter(watched, event)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        super().resizeEvent(event)
        if self._inline_editor is not None:
            self._inline_editor.setGeometry(self.rect().adjusted(1, 1, -1, -1))

    # ------------------------------------------------------------------ Pointer & Wheel Interaction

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
            px = float(event.position().x())
            self._press_x = px
            self._last_drag_x = px
            self._press_value = self.value()
            self._accum_value = float(self.value())
            self._did_drag = False
            self.setSliderDown(True)
            if self._numeric_step is None:
                self.setValue(self._value_for_x(px))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self._close_inline_edit()
            if self._default_value is not None:
                self.reset_to_default()
                event.accept()
                return
            if self._numeric_step is not None:
                self.begin_inline_edit()
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self.isSliderDown() and self.isEnabled():
            px = float(event.position().x())
            if not self._did_drag and abs(px - self._press_x) >= 3.0:
                self._did_drag = True
            if self._did_drag or self._numeric_step is None:
                mods = event.modifiers() if hasattr(event, "modifiers") else QApplication.keyboardModifiers()
                if mods & Qt.KeyboardModifier.ShiftModifier:
                    span = max(1, self.maximum() - self.minimum())
                    usable = max(1.0, float(self.width() - 4))
                    delta_ticks = ((px - self._last_drag_x) / usable) * span * 0.25
                    self._accum_value = max(
                        float(self.minimum()),
                        min(float(self.maximum()), self._accum_value + delta_ticks),
                    )
                    self.setValue(int(round(self._accum_value)))
                else:
                    new_val = self._value_for_x(px)
                    self._accum_value = float(new_val)
                    self.setValue(new_val)
            self._last_drag_x = px
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.button() == Qt.MouseButton.LeftButton and self.isSliderDown():
            px = float(event.position().x())
            moved = self._did_drag or abs(px - self._press_x) >= 3.0
            if self._numeric_step is not None and not moved:
                prev_block = self.blockSignals(True)
                self.setSliderDown(False)
                self.blockSignals(prev_block)
                self.begin_inline_edit()
                event.accept()
                return
            if not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                self.setValue(self._value_for_x(px))
            self.setSliderDown(False)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def cancel_scrub(self) -> bool:
        """Abort an in-progress drag scrub and restore the pre-drag tick value."""
        if not self.isSliderDown():
            return False
        restored = int(self._press_value)
        prev = self.blockSignals(True)
        self.setSliderDown(False)
        self.setValue(restored)
        self.blockSignals(prev)
        self._did_drag = False
        self.update()
        self.sliderCancelled.emit(restored)
        return True

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self.isSliderDown() and event.key() == Qt.Key.Key_Escape:
            self.cancel_scrub()
            event.accept()
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self.isSliderDown():
            self.cancel_scrub()
        super().focusOutEvent(event)

    def contextMenuEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if not self.isEnabled() or (self._default_value is None and self._numeric_step is None):
            super().contextMenuEvent(event)
            return
        menu = QMenu(self)
        if self._numeric_step is not None:
            act_edit = menu.addAction("Type Exact Value…")
            act_edit.triggered.connect(self.begin_inline_edit)
        if self._default_value is not None:
            act_reset = menu.addAction("Reset to Preset Default")
            act_reset.setEnabled(self.is_modified_from_default)
            act_reset.triggered.connect(self.reset_to_default)
        menu.exec(event.globalPos())

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self._wheel_scrub and self.isEnabled():
            delta = event.angleDelta().y() or event.angleDelta().x()
            if delta != 0:
                step = self.singleStep() * (1 if delta > 0 else -1)
                self.setValue(max(self.minimum(), min(self.maximum(), self.value() + step)))
                event.accept()
                return
        super().wheelEvent(event)

    # ------------------------------------------------------------------ Precision Dark Studio Paint

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0.5, 0.5, max(1.0, self.width() - 1.0), max(1.0, self.height() - 1.0))
        path = QPainterPath()
        path.addRoundedRect(rect, 4.0, 4.0)

        enabled = self.isEnabled()
        active_drag = self.isSliderDown()
        accent = QColor(self._accent_color)

        # Deep inset charcoal track
        painter.fillPath(path, QColor("#14161b" if enabled else "#181a1f"))

        # Calm neutral graphite fill at rest; steel-blue illuminates strictly during active drag
        if active_drag and enabled:
            fill_lo = QColor(accent.red(), accent.green(), accent.blue(), 34)
            fill_hi = QColor(accent.red(), accent.green(), accent.blue(), 66)
            edge_color = accent
        elif self._hovered and enabled:
            fill_lo = QColor("#242934")
            fill_hi = QColor("#303746")
            edge_color = QColor("#677389")
        elif enabled:
            fill_lo = QColor("#20242d")
            fill_hi = QColor("#292e3a")
            edge_color = QColor("#454d5e")
        else:
            fill_lo = QColor("#1c1e24")
            fill_hi = QColor("#22252c")
            edge_color = QColor("#313540")

        span = max(1, self.maximum() - self.minimum())
        frac = max(0.0, min(1.0, (self.value() - self.minimum()) / float(span)))
        painter.save()
        painter.setClipPath(path)
        if self._bipolar and self.minimum() < 0 < self.maximum():
            zero_frac = (0 - self.minimum()) / float(span)
            zero_x = rect.left() + rect.width() * zero_frac
            val_x = rect.left() + rect.width() * frac
            painter.fillRect(QRectF(zero_x - 0.5, rect.bottom() - 5.0, 1.0, 5.0), QColor(255, 255, 255, 55))
            x0, x1 = min(zero_x, val_x), max(zero_x, val_x)
            if x1 - x0 > 0.5:
                grad = QLinearGradient(zero_x, 0.0, val_x, 0.0)
                grad.setColorAt(0.0, fill_lo)
                grad.setColorAt(1.0, fill_hi)
                painter.fillRect(QRectF(x0, rect.top(), x1 - x0, rect.height()), grad)
                painter.fillRect(QRectF(val_x - 0.8, rect.top() + 3.0, 1.6, rect.height() - 6.0), edge_color)
        else:
            fill_w = rect.width() * frac
            if fill_w > 0.5:
                fill_rect = QRectF(rect.left(), rect.top(), fill_w, rect.height())
                grad = QLinearGradient(fill_rect.left(), 0.0, fill_rect.right(), 0.0)
                grad.setColorAt(0.0, fill_lo)
                grad.setColorAt(1.0, fill_hi)
                painter.fillRect(fill_rect, grad)
                if active_drag and enabled:
                    painter.fillRect(QRectF(rect.left(), rect.bottom() - 1.8, fill_w, 1.8), accent)
                elif fill_w < rect.width() - 1.5:
                    painter.fillRect(
                        QRectF(rect.left() + fill_w - 1.2, rect.top() + 4.0, 1.4, rect.height() - 8.0),
                        edge_color,
                    )
        painter.restore()

        if active_drag:
            border_color = accent
        elif self._hovered and enabled:
            border_color = QColor("#404654")
        else:
            border_color = QColor("#282c35")
        painter.setPen(QPen(border_color, 1.0))
        painter.drawPath(path)

        left_pad = 8.0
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
        elif self._show_modified_dot and self.is_modified_from_default and enabled:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(accent)
            painter.drawEllipse(QPointF(rect.left() + 7.0, rect.center().y()), 2.2, 2.2)
            left_pad = 14.0

        text_rect = rect.adjusted(left_pad, 0.0, -8.0, 0.0)
        if self._emphasize_value:
            lbl_font = QFont(painter.font())
            lbl_font.setPointSizeF(max(8.0, lbl_font.pointSizeF() - 0.6))
            painter.setFont(lbl_font)
            painter.setPen(QColor("#8e95a4" if enabled else "#5c626e"))
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._left_text)
        else:
            painter.setPen(QColor("#cfd5e0" if enabled else "#626875"))
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._left_text)

        if self._right_text:
            num_part, unit_part = _split_value_and_unit(self._right_text)
            val_font = QFont(self.font())
            val_font.setStyleHint(QFont.StyleHint.Monospace)
            val_font.setPointSizeF(max(8.0, val_font.pointSizeF() - (0.4 if self._emphasize_value else 0.6)))
            if self._emphasize_value:
                val_font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(val_font)
            fm_val = painter.fontMetrics()

            unit_w = 0.0
            if unit_part:
                unit_font = QFont(val_font)
                unit_font.setPointSizeF(max(7.4, val_font.pointSizeF() - 0.7))
                unit_font.setWeight(QFont.Weight.Normal)
                painter.setFont(unit_font)
                unit_w = float(painter.fontMetrics().horizontalAdvance(unit_part))
                painter.setPen(QColor("#697182" if enabled else "#4b505c"))
                painter.drawText(text_rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, unit_part)

            painter.setFont(val_font)
            num_rect = text_rect.adjusted(0.0, 0.0, -unit_w, 0.0)
            num_color = "#f0f3f9" if (self._emphasize_value or active_drag or self._hovered) else "#d8dde7"
            painter.setPen(QColor(num_color if enabled else "#565c68"))
            painter.drawText(num_rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, num_part)
        painter.end()


__all__ = ["ScrubSlider"]
