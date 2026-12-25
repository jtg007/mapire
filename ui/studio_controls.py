"""Shared 'Precision Studio' UI primitives for the Procedural and VMF/BSP right sidebar.

Pure Qt presentation widgets with zero domain state and zero ``source.*`` or ``tools.*``
imports.  Designed for crisp Windows and Linux DPI scaling with decoupled horizontal
``minimumSizeHint`` so sidebar controls never force splitter jumps.
"""

from __future__ import annotations

from collections.abc import Sequence
import re

from PySide6.QtCore import QEvent, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QColorDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

_AXIS_ACCENTS: dict[str, str] = {
    "x": "#ef5350",
    "p": "#ef5350",
    "y": "#4ade80",
    "z": "#60a5fa",
    "r": "#60a5fa",
    "neutral": "#7b859a",
}
_NUMBER_CLEAN_RE = re.compile(r"[^0-9eE.+\-]")


def parse_source_color(text: str, *, default: tuple[int, int, int] = (255, 245, 220)) -> tuple[int, int, int, int | None]:
    """Parse a Source Engine ``'R G B'`` or ``'R G B I'`` color string cleanly."""
    vals: list[int] = []
    for tok in str(text or "").strip().split()[:4]:
        try:
            vals.append(int(round(float(tok))))
        except ValueError:
            break
    if len(vals) >= 3:
        r, g, b = (max(0, min(255, v)) for v in vals[:3])
        return r, g, b, (max(0, vals[3]) if len(vals) >= 4 else None)
    return default[0], default[1], default[2], None


def format_source_color(r: int, g: int, b: int, intensity: int | None = None) -> str:
    """Format RGB (and optional brightness intensity) in Source Engine space-separated format."""
    rr, gg, bb = (max(0, min(255, int(v))) for v in (r, g, b))
    return f"{rr} {gg} {bb} {max(0, int(intensity))}" if intensity is not None else f"{rr} {gg} {bb}"


class AxisScrubField(QWidget):
    """Blender 4 / UE5 color-coded drag-to-scrub & click-to-type numeric field (QDoubleSpinBox-compatible)."""

    valueChanged = Signal(float)
    valuePreviewed = Signal(float)
    valueCommitted = Signal(float)
    valueCancelled = Signal(float)
    editingFinished = Signal()

    def __init__(
        self,
        axis_label: str = "X",
        *,
        axis_key: str = "x",
        minimum: float = -65536.0,
        maximum: float = 65536.0,
        step: float = 1.0,
        decimals: int = 1,
        suffix: str = "",
        default_value: float | None = None,
        pixels_per_step: float = 3.0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._axis_label = str(axis_label)
        self._axis_key = str(axis_key or "neutral").strip().lower()
        self._minimum = float(minimum)
        self._maximum = float(maximum)
        self._step = max(1e-6, float(step))
        self._decimals = max(0, int(decimals))
        self._suffix = str(suffix)
        self._default_value: float | None = None if default_value is None else float(default_value)
        self._pixels_per_step = max(1.0, float(pixels_per_step))
        self._value = self._clamp_round(0.0)
        self._hovered = False
        self._pressed = False
        self._did_drag = False
        self._press_x = 0.0
        self._last_x = 0.0
        self._press_start_value = self._value
        self._accum_value = self._value
        self._inline_editor: QLineEdit | None = None

        self.setFixedHeight(28)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def _clamp_round(self, value: float) -> float:
        rounded = round(max(self._minimum, min(self._maximum, float(value))), self._decimals)
        return 0.0 if abs(rounded) < (10.0 ** (-(self._decimals + 2))) else rounded

    def value(self) -> float:
        return self._value

    def setValue(self, value: float) -> None:  # noqa: N802 - Qt API parity
        new_val = self._clamp_round(float(value))
        changed = abs(new_val - self._value) > (10.0 ** (-(self._decimals + 3)))
        self._value = new_val
        self._accum_value = new_val
        self.update()
        if changed and not self.signalsBlocked():
            self.valueChanged.emit(new_val)

    def minimum(self) -> float:
        return self._minimum

    def maximum(self) -> float:
        return self._maximum

    def setRange(self, minimum: float, maximum: float) -> None:  # noqa: N802 - Qt API parity
        self._minimum = float(minimum)
        self._maximum = max(self._minimum, float(maximum))
        self._value = self._clamp_round(self._value)
        self.update()

    def singleStep(self) -> float:  # noqa: N802 - Qt API parity
        return self._step

    def setSingleStep(self, step: float) -> None:  # noqa: N802 - Qt API parity
        self._step = max(1e-6, float(step))

    def decimals(self) -> int:
        return self._decimals

    def setDecimals(self, decimals: int) -> None:  # noqa: N802 - Qt API parity
        self._decimals = max(0, int(decimals))
        self._value = self._clamp_round(self._value)
        self.update()

    def suffix(self) -> str:
        return self._suffix

    def setSuffix(self, suffix: str) -> None:  # noqa: N802 - Qt API parity
        self._suffix = str(suffix)
        self.update()

    def setPrefix(self, prefix: str) -> None:  # noqa: N802 - Qt API parity
        self._axis_label = str(prefix).strip()
        self.update()

    def setDefaultValue(self, value: float | None) -> None:  # noqa: N802 - Qt API parity
        self._default_value = None if value is None else float(value)

    @property
    def is_scrubbing(self) -> bool:
        return self._pressed and self._did_drag

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, 28)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(78, 28)

    def _format_value(self, value: float) -> str:
        if self._decimals == 0:
            return str(int(round(value)))
        txt = f"{value:.{self._decimals}f}".rstrip("0").rstrip(".")
        return "0" if txt in ("", "-0") else txt

    def begin_inline_edit(self) -> None:
        if not self.isEnabled():
            return
        if self._inline_editor is not None:
            self._inline_editor.setFocus()
            self._inline_editor.selectAll()
            return
        editor = QLineEdit(self)
        editor.setObjectName("axisScrubInlineEdit")
        editor.setText(self._format_value(self._value))
        editor.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        editor.setGeometry(self.rect().adjusted(3, 1, -1, -1))
        editor.setStyleSheet(
            "QLineEdit#axisScrubInlineEdit {"
            " background: #101218; color: #f3f6fb; border: 1px solid #5c9ce6;"
            " border-radius: 3px; padding: 0 6px; font-family: monospace; font-size: 8.7pt;"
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
        if editor is None:
            return
        raw = editor.text().strip().replace(",", ".")
        if self._suffix:
            raw = raw.removesuffix(self._suffix.strip()).strip()
        raw = _NUMBER_CLEAN_RE.sub("", raw)
        self._close_inline_edit()
        try:
            parsed = float(raw)
        except ValueError:
            return
        new_val = self._clamp_round(parsed)
        changed = abs(new_val - self._value) > (10.0 ** (-(self._decimals + 3)))
        self._value = new_val
        self._accum_value = new_val
        self.update()
        if changed:
            self.valueChanged.emit(new_val)
            self.valueCommitted.emit(new_val)
        self.editingFinished.emit()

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
            self._inline_editor.setGeometry(self.rect().adjusted(3, 1, -1, -1))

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
            self._pressed = True
            self._did_drag = False
            self._press_x = px
            self._last_x = px
            self._press_start_value = self._value
            self._accum_value = self._value
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self._pressed and self.isEnabled():
            px = float(event.position().x())
            if not self._did_drag and abs(px - self._press_x) >= 3.0:
                self._did_drag = True
            if self._did_drag:
                dx = px - self._last_x
                mods = event.modifiers() if hasattr(event, "modifiers") else QApplication.keyboardModifiers()
                scale = 0.2 if (mods & Qt.KeyboardModifier.ShiftModifier) else (
                    10.0 if (mods & Qt.KeyboardModifier.ControlModifier) else 1.0
                )
                delta = (dx / self._pixels_per_step) * self._step * scale
                self._accum_value = max(self._minimum, min(self._maximum, self._accum_value + delta))
                new_val = self._clamp_round(self._accum_value)
                if abs(new_val - self._value) > (10.0 ** (-(self._decimals + 3))):
                    self._value = new_val
                    self.update()
                    self.valueChanged.emit(new_val)
                    self.valuePreviewed.emit(new_val)
            self._last_x = px
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.button() == Qt.MouseButton.LeftButton and self._pressed:
            was_drag = self._did_drag
            self._pressed = False
            self._did_drag = False
            self.update()
            if was_drag:
                self.valueCommitted.emit(self._value)
                self.editingFinished.emit()
            else:
                self.begin_inline_edit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self._pressed = False
            self._did_drag = False
            self._close_inline_edit()
            if self._default_value is not None:
                target = self._clamp_round(self._default_value)
                changed = abs(target - self._value) > (10.0 ** (-(self._decimals + 3)))
                self._value = target
                self._accum_value = target
                self.update()
                if changed:
                    self.valueChanged.emit(target)
                self.valueCommitted.emit(target)
                self.editingFinished.emit()
                event.accept()
                return
            self.begin_inline_edit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def cancel_scrub(self) -> bool:
        """Cancel an active drag-scrub and restore the pre-drag value cleanly."""
        if not (self._pressed and self._did_drag):
            return False
        restored = self._press_start_value
        self._pressed = False
        self._did_drag = False
        self._value = restored
        self._accum_value = restored
        self.update()
        self.valueChanged.emit(restored)
        self.valueCancelled.emit(restored)
        return True

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self.isEnabled() and event.key() == Qt.Key.Key_Escape and self._pressed and self._did_drag:
            self.cancel_scrub()
            event.accept()
            return
        if self.isEnabled() and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_F2):
            self.begin_inline_edit()
            event.accept()
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self._pressed and self._did_drag:
            self.cancel_scrub()
        super().focusOutEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0.5, 0.5, max(1.0, self.width() - 1.0), max(1.0, self.height() - 1.0))
        path = QPainterPath()
        path.addRoundedRect(rect, 4.0, 4.0)

        enabled = self.isEnabled()
        active = self._pressed and self._did_drag
        accent = QColor(_AXIS_ACCENTS.get(self._axis_key, _AXIS_ACCENTS["neutral"]))
        bg = QColor("#15171d" if not enabled else ("#141822" if active else ("#161922" if self._hovered else "#111319")))
        painter.fillPath(path, bg)

        painter.save()
        painter.setClipPath(path)
        stripe = QColor(accent)
        if not enabled:
            stripe.setAlpha(90)
        painter.fillRect(QRectF(rect.left(), rect.top(), 3.0, rect.height()), stripe)
        if active and enabled:
            painter.fillRect(rect, QColor(accent.red(), accent.green(), accent.blue(), 22))
        painter.restore()

        border = QColor("#5c9ce6" if (active or self.hasFocus()) else ("#3e4658" if (self._hovered and enabled) else "#292e3b"))
        painter.setPen(QPen(border, 1.0))
        painter.drawPath(path)

        left_x = 8.0
        if self._axis_label:
            lbl_font = QFont(self.font())
            lbl_font.setPointSizeF(max(7.6, lbl_font.pointSizeF() - 0.8))
            lbl_font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(lbl_font)
            painter.setPen(QColor(accent).lighter(115) if enabled else QColor("#5c6372"))
            lbl_w = float(painter.fontMetrics().horizontalAdvance(self._axis_label))
            painter.drawText(QRectF(left_x, rect.top(), lbl_w + 4.0, rect.height()), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._axis_label)
            left_x += lbl_w + 6.0

        val_font = QFont(self.font())
        val_font.setStyleHint(QFont.StyleHint.Monospace)
        val_font.setPointSizeF(max(8.0, val_font.pointSizeF() - 0.5))
        if active:
            val_font.setWeight(QFont.Weight.DemiBold)

        right_margin = 7.0
        suffix_w = 0.0
        if self._suffix:
            suf_font = QFont(val_font)
            suf_font.setPointSizeF(max(7.3, val_font.pointSizeF() - 0.7))
            suf_font.setWeight(QFont.Weight.Normal)
            painter.setFont(suf_font)
            suffix_w = float(painter.fontMetrics().horizontalAdvance(self._suffix))
            painter.setPen(QColor("#6d7588" if enabled else "#4b515e"))
            painter.drawText(QRectF(left_x, rect.top(), max(1.0, rect.right() - right_margin - left_x), rect.height()), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self._suffix)

        painter.setFont(val_font)
        painter.setPen(QColor("#f0f4fa" if (active or self._hovered) and enabled else ("#dce1eb" if enabled else "#5b6270")))
        painter.drawText(
            QRectF(left_x, rect.top(), max(1.0, rect.right() - right_margin - suffix_w - left_x), rect.height()),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            self._format_value(self._value),
        )
        painter.end()


class StudioColorSwatch(QWidget):
    """Source Engine ``'R G B'`` / ``'R G B I'`` color swatch + editable field with live QColorDialog preview."""

    colorPreviewed = Signal(str)
    colorCommitted = Signal(str)

    def __init__(self, *, include_intensity: bool = False, show_text: bool = True, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._include_intensity = bool(include_intensity)
        self._rgb: tuple[int, int, int] = (255, 245, 220)
        self._intensity: int | None = 500 if include_intensity else None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(28)

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)

        self.swatch_button = QPushButton("", self)
        self.swatch_button.setObjectName("studioColorSwatchBtn")
        self.swatch_button.setFixedSize(36 if show_text else 52, 26)
        self.swatch_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.swatch_button.setToolTip("Click to choose color with live 3D preview.")
        self.swatch_button.clicked.connect(self._open_color_dialog)
        row.addWidget(self.swatch_button, 0)

        self.text_edit = QLineEdit(self)
        self.text_edit.setObjectName("studioColorLineEdit")
        self.text_edit.setPlaceholderText("255 245 220 500" if include_intensity else "255 245 220")
        self.text_edit.setFixedHeight(28)
        self.text_edit.setVisible(bool(show_text))
        self.text_edit.editingFinished.connect(self._on_text_committed)
        row.addWidget(self.text_edit, 1)
        self._sync_visuals()

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, 28)

    def text(self) -> str:
        return format_source_color(*self._rgb, self._intensity if self._include_intensity else None)

    def rgb(self) -> tuple[int, int, int]:
        return self._rgb

    def intensity(self) -> int | None:
        return self._intensity

    def set_color_string(self, value: str, *, emit: bool = False) -> None:
        r, g, b, inten = parse_source_color(value, default=self._rgb)
        self._rgb = (r, g, b)
        if self._include_intensity:
            self._intensity = inten if inten is not None else (self._intensity if self._intensity is not None else 500)
        else:
            self._intensity = inten
        self._sync_visuals()
        if emit:
            self.colorCommitted.emit(self.text())

    def set_rgb(self, r: int, g: int, b: int, *, intensity: int | None = None, emit: bool = False) -> None:
        self._rgb = (max(0, min(255, int(r))), max(0, min(255, int(g))), max(0, min(255, int(b))))
        if intensity is not None:
            self._intensity = max(0, int(intensity))
        self._sync_visuals()
        if emit:
            self.colorCommitted.emit(self.text())

    def _sync_visuals(self) -> None:
        r, g, b = self._rgb
        self.swatch_button.setStyleSheet(
            f"QPushButton#studioColorSwatchBtn {{ background: rgb({r},{g},{b}); border: 1px solid #485064; border-radius: 4px; padding: 0; }}"
            "QPushButton#studioColorSwatchBtn:hover { border-color: #72acef; }"
            "QPushButton#studioColorSwatchBtn:disabled { border-color: #2a2e38; }"
        )
        was = self.text_edit.blockSignals(True)
        self.text_edit.setText(self.text())
        self.text_edit.blockSignals(was)

    def _on_text_committed(self) -> None:
        r, g, b, inten = parse_source_color(self.text_edit.text(), default=self._rgb)
        self._rgb = (r, g, b)
        if self._include_intensity and inten is not None:
            self._intensity = inten
        self._sync_visuals()
        self.colorCommitted.emit(self.text())

    def _open_color_dialog(self) -> None:
        if not self.isEnabled():
            return
        orig_rgb, orig_text = self._rgb, self.text()
        dlg = QColorDialog(QColor(*orig_rgb), self)
        dlg.setWindowTitle("Select Color")
        dlg.setOption(QColorDialog.ColorDialogOption.DontUseNativeDialog, True)

        def _on_live(col: QColor) -> None:
            if col.isValid():
                self._rgb = (col.red(), col.green(), col.blue())
                self._sync_visuals()
                self.colorPreviewed.emit(self.text())

        dlg.currentColorChanged.connect(_on_live)
        if dlg.exec() == QColorDialog.DialogCode.Accepted and dlg.selectedColor().isValid():
            col = dlg.selectedColor()
            self._rgb = (col.red(), col.green(), col.blue())
            self._sync_visuals()
            self.colorCommitted.emit(self.text())
        elif self._rgb != orig_rgb:
            self._rgb = orig_rgb
            self._sync_visuals()
            self.colorPreviewed.emit(orig_text)


class StudioToggleSwitch(QAbstractButton):
    """DPI-safe QPainter pill toggle switch with optional inline label."""

    def __init__(self, text: str = "", parent: QWidget | None = None, *, accent_color: str = "#5c9ce6") -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setText(str(text))
        self._accent = QColor(accent_color)
        self._hovered = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(
            QSizePolicy.Policy.Maximum if not text else QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Fixed,
        )

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(36, 22)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        if not self.text():
            return QSize(36, 22)
        return QSize(48 + self.fontMetrics().horizontalAdvance(self.text()), max(24, self.fontMetrics().height() + 6))

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        enabled, checked = self.isEnabled(), self.isChecked()
        track_w, track_h = 34.0, 18.0
        track = QRectF(1.0, (float(self.height()) - track_h) * 0.5, track_w, track_h)
        if checked and enabled:
            fill = QColor(self._accent).lighter(108) if self._hovered else QColor(self._accent)
            border = QColor(self._accent).lighter(122)
        elif checked:
            fill, border = QColor("#2c415c"), QColor("#364d6b")
        elif enabled:
            fill = QColor("#272c3a" if self._hovered else "#1e222d")
            border = QColor("#454d63" if self._hovered else "#33394a")
        else:
            fill, border = QColor("#181b23"), QColor("#272b36")

        painter.setPen(QPen(border, 1.0))
        painter.setBrush(fill)
        painter.drawRoundedRect(track, track_h * 0.5, track_h * 0.5)

        knob_d = track_h - 4.0
        kx = (track.right() - knob_d - 2.0) if checked else (track.left() + 2.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#f8fafc" if checked else "#9aa4b8") if enabled else QColor("#565d6d"))
        painter.drawEllipse(QRectF(kx, track.top() + 2.0, knob_d, knob_d))

        if self.text():
            painter.setFont(self.font())
            painter.setPen(QColor("#e5e7eb" if enabled else "#666c78"))
            painter.drawText(
                QRectF(track_w + 9.0, 0.0, max(1.0, float(self.width()) - track_w - 10.0), float(self.height())),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                self.text(),
            )
        painter.end()


class StudioSegmentedBar(QFrame):
    """Unified Precision Studio segmented view switcher (0px min width, 28px segments)."""

    currentChanged = Signal(int)
    keyChanged = Signal(str)

    def __init__(self, items: Sequence[tuple[str, str]] = (), parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("studioSegmentedBar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(3, 3, 3, 3)
        self._layout.setSpacing(3)
        self._keys: list[str] = []
        self._buttons: dict[str, QToolButton] = {}
        self._current_index = -1
        for key, label in items:
            self.add_segment(key, label)
        if self._keys:
            self.set_current_index(0, emit=False)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(32, super().minimumSizeHint().height()))

    @property
    def buttons(self) -> dict[str, QToolButton]:
        return dict(self._buttons)

    def button(self, key: str) -> QToolButton | None:
        return self._buttons.get(str(key))

    def add_segment(self, key: str, label: str, *, tooltip: str = "") -> QToolButton:
        k = str(key)
        btn = QToolButton(self)
        btn.setObjectName("studioSegmentBtn")
        btn.setText(str(label))
        btn.setCheckable(True)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        btn.setMinimumHeight(26)
        if tooltip:
            btn.setToolTip(tooltip)
        idx = len(self._keys)
        btn.clicked.connect(lambda _checked=False, i=idx: self.set_current_index(i, emit=True))
        self._layout.addWidget(btn, 1)
        self._keys.append(k)
        self._buttons[k] = btn
        if self._current_index < 0:
            self.set_current_index(0, emit=False)
        return btn

    def set_segment_text(self, key: str, label: str) -> None:
        btn = self._buttons.get(str(key))
        if btn is not None:
            btn.setText(str(label))

    def current_index(self) -> int:
        return self._current_index

    def current_key(self) -> str:
        return self._keys[self._current_index] if 0 <= self._current_index < len(self._keys) else ""

    def set_current_index(self, index: int, *, emit: bool = True) -> None:
        if not self._keys:
            return
        clamped = max(0, min(len(self._keys) - 1, int(index)))
        changed = clamped != self._current_index
        self._current_index = clamped
        for idx, key in enumerate(self._keys):
            btn = self._buttons[key]
            was = btn.blockSignals(True)
            btn.setChecked(idx == clamped)
            btn.blockSignals(was)
        if emit and changed:
            self.currentChanged.emit(clamped)
            self.keyChanged.emit(self._keys[clamped])

    def set_current_key(self, key: str, *, emit: bool = True) -> None:
        k = str(key)
        if k in self._keys:
            self.set_current_index(self._keys.index(k), emit=emit)


class SelectionContextBanner(QFrame):
    """Subtle cross-tab selection chip shown at the top of tabs 2-4 without hijacking the active tab."""

    inspect_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("selectionContextBanner")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        row = QHBoxLayout(self)
        row.setContentsMargins(10, 6, 8, 6)
        row.setSpacing(7)

        self.dot_label = QLabel("●", self)
        self.dot_label.setObjectName("selectionBannerDot")
        self.dot_label.setStyleSheet("color: #5c9ce6; font-size: 9px; background: transparent;")
        row.addWidget(self.dot_label, 0)

        self.title_label = QLabel("", self)
        self.title_label.setObjectName("selectionBannerTitle")
        self.title_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        row.addWidget(self.title_label, 1)

        self.inspect_button = QPushButton("Inspect →", self)
        self.inspect_button.setObjectName("selectionBannerInspectBtn")
        self.inspect_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.inspect_button.setFixedHeight(24)
        self.inspect_button.clicked.connect(self.inspect_requested.emit)
        row.addWidget(self.inspect_button, 0)
        self.setVisible(False)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, 0) if self.isHidden() else QSize(0, max(34, super().minimumSizeHint().height()))

    def set_selection(
        self,
        title: str,
        *,
        subtitle: str = "",
        accent_color: str = "#5c9ce6",
        button_text: str = "Inspect →",
    ) -> None:
        cleaned = str(title or "").strip()
        if not cleaned:
            self.setVisible(False)
            return
        display = f"Selected: {cleaned}" if not cleaned.lower().startswith("selected:") else cleaned
        if subtitle:
            display = f"{display}  ·  {subtitle}"
        self.title_label.setText(display)
        self.title_label.setToolTip(display)
        self.dot_label.setStyleSheet(f"color: {accent_color}; font-size: 9px; background: transparent;")
        self.inspect_button.setText(str(button_text or "Inspect →"))
        self.setVisible(True)

    def clear_selection(self) -> None:
        self.set_selection("")


def studio_hero_card(
    parent: QWidget,
    title: str,
    *,
    subtitle: str = "",
    tone: str = "neutral",
    right_widget: QWidget | None = None,
) -> tuple[QFrame, QVBoxLayout, QLabel, QLabel]:
    """Create a prominent Precision Studio hero summary card with optional left tone accent."""
    frame = QFrame(parent)
    frame.setObjectName("studioHeroCard")
    frame.setProperty("tone", tone)
    frame.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    frame.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

    outer = QVBoxLayout(frame)
    outer.setContentsMargins(12, 10, 12, 11)
    outer.setSpacing(6)
    hdr = QHBoxLayout()
    hdr.setContentsMargins(0, 0, 0, 0)
    hdr.setSpacing(8)
    title_lbl = QLabel(str(title), frame)
    title_lbl.setObjectName("studioHeroTitle")
    title_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    hdr.addWidget(title_lbl, 1)
    if right_widget is not None:
        right_widget.setParent(frame)
        hdr.addWidget(right_widget, 0)
    outer.addLayout(hdr, 0)

    sub_lbl = QLabel(str(subtitle), frame)
    sub_lbl.setObjectName("studioHeroSubtitle")
    sub_lbl.setWordWrap(True)
    sub_lbl.setVisible(bool(subtitle))
    outer.addWidget(sub_lbl, 0)
    return frame, outer, title_lbl, sub_lbl


__all__ = [
    "AxisScrubField",
    "SelectionContextBanner",
    "StudioColorSwatch",
    "StudioSegmentedBar",
    "StudioToggleSwitch",
    "format_source_color",
    "parse_source_color",
    "studio_hero_card",
]
