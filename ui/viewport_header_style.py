"""Unified calm studio design tokens and helpers for 2D/3D viewport headers and minimap mode bar (AP 13).

Single source of truth for:
- Exact 28 px control height and 36 px docked header bar metrics shared identically by
  2D (``MapEditor``) and 3D (``TerrainViewport3D``) viewports for zero layout jump.
- Calm dark slate-blue active state (matching the left ``TOOLS`` rail ``Select`` style)
  with crisp legible light text and subtle steel-blue border — zero harsh baby-blue fills,
  zero gradients, zero shadows/glows, and zero animations.
- Shared 2× HiDPI vector downward chevron painter used identically by ``Overlays``,
  ``Fix Sym``, and the 3D vehicle picker.
- 3D ``Elevation Scale`` segmented selector (hosted in the ``Overlays`` popover) and
  compact 28 px amber reset pill (``Height 2× ✕``) shown only when ``scale > 1×``.

Contains zero ``source.*`` or ``tools.*`` imports and performs zero disk I/O.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QSizePolicy,
    QToolButton,
    QWidget,
)

# ---------------------------------------------------------------------------
# Unified viewport header metrics & calm studio color tokens
# ---------------------------------------------------------------------------

HEADER_BAR_HEIGHT = 36
HEADER_CONTROL_HEIGHT = 28
HEADER_SEGMENT_INNER_HEIGHT = 24  # 28 px outer group - 2×1 px border - 2×1 px vertical margin
HEADER_MARGINS = (8, 0, 8, 0)
HEADER_SPACING = 5
HEADER_DIVIDER_HEIGHT = 18
HEADER_RADIUS = 4
HEADER_SEGMENT_RADIUS = 3

ELEVATION_SCALE_OPTIONS: tuple[float, ...] = (1.0, 1.5, 2.0)

# Neutral dark studio surfaces & borders (aligned with ui/theme.py & left tool rail)
HEADER_BAR_BG = "#1c1d20"
HEADER_BAR_BORDER = "#2c2f36"
HEADER_GROUP_BG = "#16181c"
HEADER_GROUP_BORDER = "#2d313a"
HEADER_BUTTON_BG = "#21242a"
HEADER_BUTTON_HOVER_BG = "#2b2f38"
HEADER_BUTTON_BORDER = "#30343e"
HEADER_BUTTON_HOVER_BORDER = "#444a58"
HEADER_DIVIDER_COLOR = "#2f333d"

# Typography tones — inactive controls stay cleanly legible (never dim invisible gray)
HEADER_TEXT_INACTIVE = "#b6bcc8"
HEADER_TEXT_HOVER = "#eef1f6"
HEADER_TEXT_DISABLED = "#5f6571"

# Calm dark slate-blue active state (harmonizes 1:1 with left TOOLS rail checked entries)
HEADER_ACTIVE_BG = "#233346"
HEADER_ACTIVE_HOVER_BG = "#293c52"
HEADER_ACTIVE_BORDER = "#4f86c6"
HEADER_ACTIVE_TEXT = "#f3f6fb"

# Calm studio amber warning pill for Elevation Scale > 1× (no glow, no gradient)
HEADER_WARN_BG = "#332818"
HEADER_WARN_HOVER_BG = "#40321d"
HEADER_WARN_BORDER = "#b9873b"
HEADER_WARN_HOVER_BORDER = "#d29d4c"
HEADER_WARN_TEXT = "#f2cf8c"

# Shared vector chevron ink tones
CHEVRON_INK = "#9ea5b3"
CHEVRON_INK_HOVER = "#eef1f6"
CHEVRON_INK_DISABLED = "#585e6a"


def format_elevation_scale_label(scale: float) -> str:
    """Return compact human-readable scale factor like ``1×``, ``1.5×``, ``2×``."""

    return f"{float(scale):g}×"


def paint_header_chevron(
    painter: QPainter,
    cx: float,
    cy: float,
    *,
    enabled: bool = True,
    hovered: bool = False,
) -> None:
    """Draw a crisp 1.45 px downward chevron matching the left tool rail geometry."""

    color = QColor(CHEVRON_INK_DISABLED if not enabled else (CHEVRON_INK_HOVER if hovered else CHEVRON_INK))
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(color, 1.45, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPolyline(
        QPolygonF(
            [
                QPointF(cx - 3.2, cy - 1.6),
                QPointF(cx, cy + 1.8),
                QPointF(cx + 3.2, cy - 1.6),
            ]
        )
    )
    painter.restore()


def configure_viewport_header_bar(header_bar: QFrame) -> QHBoxLayout:
    """Configure a docked 2D or 3D viewport header bar with identical height, margins & spacing."""

    header_bar.setObjectName("viewportHeader")
    header_bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    header_bar.setFixedHeight(HEADER_BAR_HEIGHT)
    layout = QHBoxLayout(header_bar)
    layout.setContentsMargins(*HEADER_MARGINS)
    layout.setSpacing(HEADER_SPACING)
    return layout


def create_header_divider(parent: QWidget | None = None) -> QFrame:
    """Create a crisp 1 px vertical hairline separator for top-bar control groups."""

    divider = QFrame(parent)
    divider.setObjectName("viewportHeaderDivider")
    divider.setFixedSize(1, HEADER_DIVIDER_HEIGHT)
    divider.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    return divider


def style_segment_group_frame(frame: QFrame, *, height: int | None = HEADER_CONTROL_HEIGHT) -> QHBoxLayout:
    """Configure a recessed studio segment trough (28 px tall in top bars, flexible when ``height=None``)."""

    frame.setObjectName("viewportSegmentGroup")
    frame.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    if height is not None:
        frame.setFixedHeight(int(height))
    layout = QHBoxLayout(frame)
    layout.setContentsMargins(2, 1, 2, 1)
    layout.setSpacing(2)
    return layout


def apply_header_control_height(widget: QWidget, height: int = HEADER_CONTROL_HEIGHT) -> None:
    """Pin a viewport top-bar control to the unified 28 px studio height."""

    widget.setFixedHeight(int(height))


class StudioDropdownButton(QToolButton):
    """28 px viewport header dropdown button with unified vector downward chevron."""

    def __init__(self, parent: QWidget | None = None, *, height: int = HEADER_CONTROL_HEIGHT) -> None:
        super().__init__(parent)
        self.setObjectName("mapLayerButton")
        self.setProperty("dropdown", "true")
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        apply_header_control_height(self, height)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        super().paintEvent(event)
        painter = QPainter(self)
        paint_header_chevron(
            painter,
            cx=float(self.width()) - 9.5,
            cy=float(self.height()) * 0.5,
            enabled=self.isEnabled(),
            hovered=self.underMouse() or self.isDown(),
        )
        painter.end()


class ElevationScaleMenuRow(QWidget):
    """Segmented ``1× | 1.5× | 2×`` elevation-scale selector embedded in the 3D Overlays popover."""

    scale_selected = Signal(float)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        scales: tuple[float, ...] = ELEVATION_SCALE_OPTIONS,
    ) -> None:
        super().__init__(parent)
        self._scales = tuple(float(s) for s in scales)
        self._current_scale = self._scales[0] if self._scales else 1.0

        outer = QHBoxLayout(self)
        outer.setContentsMargins(8, 3, 8, 5)
        outer.setSpacing(0)

        seg_frame = QFrame(self)
        seg_layout = style_segment_group_frame(seg_frame, height=HEADER_CONTROL_HEIGHT)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self.scale_buttons: dict[float, QToolButton] = {}
        for value in self._scales:
            btn = QToolButton(seg_frame)
            btn.setObjectName("mapSegmentButton")
            btn.setCheckable(True)
            btn.setFixedHeight(HEADER_SEGMENT_INNER_HEIGHT)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.setText(format_elevation_scale_label(value))
            if abs(value - 1.0) < 1e-6:
                btn.setToolTip("Exact Source Engine vertical scale (1×).")
            else:
                btn.setToolTip(
                    f"Exaggerate 3D terrain elevation visually by {format_elevation_scale_label(value)} "
                    "(does not alter exported heights)."
                )
            btn.clicked.connect(lambda _checked=False, chosen=value: self.scale_selected.emit(chosen))
            self._group.addButton(btn)
            seg_layout.addWidget(btn, 1)
            self.scale_buttons[value] = btn

        outer.addWidget(seg_frame, 1)
        self.set_scale(1.0)

    @property
    def current_scale(self) -> float:
        return self._current_scale

    def set_scale(self, scale: float) -> None:
        self._current_scale = float(scale)
        matched: float | None = None
        for value in self._scales:
            if abs(value - self._current_scale) < 0.05:
                matched = value
                break
        for value, btn in self.scale_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(matched is not None and value == matched)
            btn.blockSignals(False)


class ElevationScaleWarningPill(QToolButton):
    """Compact 28 px amber warning pill shown beside Overlays only when ``Elevation Scale > 1×``."""

    reset_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("elevationScaleWarnPill")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        apply_header_control_height(self, HEADER_CONTROL_HEIGHT)
        self._scale = 1.0
        self.clicked.connect(self.reset_requested)
        self.set_scale(1.0)

    @property
    def active_scale(self) -> float:
        return self._scale

    def set_scale(self, scale: float) -> None:
        self._scale = float(scale)
        exaggerated = self._scale > 1.0 + 1e-6
        label = format_elevation_scale_label(self._scale)
        self.setText(f"Height {label} ✕")
        self.setToolTip(
            f"3D Elevation Scale is exaggerated ({label}). Click to immediately reset to exact 1× Source scale."
        )
        self.setVisible(exaggerated)


def build_viewport_header_stylesheet() -> str:
    """Return the unified calm studio QSS block for 2D/3D top bars and the minimap mode bar."""

    return f"""
/* Unified docked viewport header bar (2D & 3D) & calm studio tokens (AP 13) */
QFrame#viewportHeader {{
    background: {HEADER_BAR_BG};
    border: none;
    border-bottom: 1px solid {HEADER_BAR_BORDER};
    border-radius: 0px;
}}
QFrame#viewportHeaderDivider {{
    background: {HEADER_DIVIDER_COLOR};
    border: none;
}}
QFrame#viewportSegmentGroup {{
    background: {HEADER_GROUP_BG};
    border: 1px solid {HEADER_GROUP_BORDER};
    border-radius: {HEADER_RADIUS}px;
}}
QFrame#mapOverlay {{
    background: rgba(24, 25, 29, 232);
    border: 1px solid {HEADER_BUTTON_HOVER_BORDER};
    border-radius: {HEADER_RADIUS}px;
}}
QFrame#mapOverlay[docked="true"] {{
    background: transparent;
    border: none;
    border-radius: 0px;
}}
QFrame#mapOverlaySeparator {{
    background: {HEADER_DIVIDER_COLOR};
    border: none;
}}
QToolButton#mapSegmentButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: {HEADER_SEGMENT_RADIUS}px;
    padding: 0px 7px;
    color: {HEADER_TEXT_INACTIVE};
    font-size: 8.8pt;
    font-weight: 500;
}}
QToolButton#mapSegmentButton:hover {{
    color: {HEADER_TEXT_HOVER};
    background: {HEADER_BUTTON_HOVER_BG};
}}
QToolButton#mapSegmentButton:checked {{
    background: {HEADER_ACTIVE_BG};
    border: 1px solid {HEADER_ACTIVE_BORDER};
    color: {HEADER_ACTIVE_TEXT};
    font-weight: 600;
}}
QToolButton#mapSegmentButton:checked:hover {{
    background: {HEADER_ACTIVE_HOVER_BG};
    border-color: {HEADER_ACTIVE_BORDER};
    color: {HEADER_ACTIVE_TEXT};
}}
QToolButton#mapSegmentButton:disabled {{
    color: {HEADER_TEXT_DISABLED};
    background: transparent;
    border-color: transparent;
}}
QToolButton#minimapSegmentButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: {HEADER_SEGMENT_RADIUS}px;
    padding: 1px 4px;
    color: {HEADER_TEXT_INACTIVE};
    font-size: 8.5pt;
    font-weight: 500;
}}
QToolButton#minimapSegmentButton:hover {{
    color: {HEADER_TEXT_HOVER};
    background: {HEADER_BUTTON_HOVER_BG};
}}
QToolButton#minimapSegmentButton:checked {{
    background: {HEADER_ACTIVE_BG};
    border: 1px solid {HEADER_ACTIVE_BORDER};
    color: {HEADER_ACTIVE_TEXT};
    font-weight: 600;
}}
QToolButton#minimapSegmentButton:checked:hover {{
    background: {HEADER_ACTIVE_HOVER_BG};
    border-color: {HEADER_ACTIVE_BORDER};
    color: {HEADER_ACTIVE_TEXT};
}}
QToolButton#minimapSegmentButton:disabled {{
    color: {HEADER_TEXT_DISABLED};
    background: transparent;
    border-color: transparent;
}}
QToolButton#minimapOverlayToggle {{
    background: {HEADER_BUTTON_BG};
    border: 1px solid {HEADER_BUTTON_BORDER};
    border-radius: {HEADER_RADIUS}px;
    padding: 1px 7px;
    color: {HEADER_TEXT_INACTIVE};
    font-size: 8.5pt;
    font-weight: 500;
}}
QToolButton#minimapOverlayToggle:hover {{
    color: {HEADER_TEXT_HOVER};
    background: {HEADER_BUTTON_HOVER_BG};
    border-color: {HEADER_BUTTON_HOVER_BORDER};
}}
QToolButton#minimapOverlayToggle:checked {{
    background: {HEADER_ACTIVE_BG};
    border-color: {HEADER_ACTIVE_BORDER};
    color: {HEADER_ACTIVE_TEXT};
    font-weight: 600;
}}
QToolButton#minimapOverlayToggle:checked:hover {{
    background: {HEADER_ACTIVE_HOVER_BG};
    border-color: {HEADER_ACTIVE_BORDER};
    color: {HEADER_ACTIVE_TEXT};
}}
QToolButton#minimapOverlayToggle:disabled {{
    color: {HEADER_TEXT_DISABLED};
    background: {HEADER_BAR_BG};
    border-color: {HEADER_BAR_BORDER};
}}
QToolButton#minimapHeaderButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: {HEADER_SEGMENT_RADIUS}px;
    padding: 2px;
    color: {HEADER_TEXT_INACTIVE};
}}
QToolButton#minimapHeaderButton:hover {{
    background: {HEADER_BUTTON_HOVER_BG};
    border-color: {HEADER_BUTTON_HOVER_BORDER};
    color: {HEADER_TEXT_HOVER};
}}
QToolButton#minimapHeaderButton:checked {{
    background: {HEADER_ACTIVE_BG};
    border-color: {HEADER_ACTIVE_BORDER};
    color: {HEADER_ACTIVE_TEXT};
}}
QToolButton#minimapHeaderButton:disabled {{
    color: {HEADER_TEXT_DISABLED};
    background: transparent;
    border-color: transparent;
}}
QToolButton#minimapZoomResetPill {{
    background: {HEADER_ACTIVE_BG};
    border: 1px solid {HEADER_ACTIVE_BORDER};
    border-radius: {HEADER_SEGMENT_RADIUS}px;
    padding: 0px 6px;
    color: {HEADER_ACTIVE_TEXT};
    font-size: 8.2pt;
    font-weight: 600;
}}
QToolButton#minimapZoomResetPill:hover {{
    background: {HEADER_ACTIVE_HOVER_BG};
    border-color: {HEADER_ACTIVE_BORDER};
    color: #ffffff;
}}
QToolButton#minimapZoomResetPill:disabled {{
    color: {HEADER_TEXT_DISABLED};
    background: {HEADER_BAR_BG};
    border-color: {HEADER_BAR_BORDER};
}}
QToolButton#mapLayerButton {{
    background: {HEADER_BUTTON_BG};
    border: 1px solid {HEADER_BUTTON_BORDER};
    border-radius: {HEADER_RADIUS}px;
    padding: 0px 7px;
    color: {HEADER_TEXT_INACTIVE};
    font-size: 8.8pt;
    font-weight: 500;
}}
QToolButton#mapLayerButton[dropdown="true"] {{
    padding: 0px 18px 0px 7px;
}}
QToolButton#mapLayerButton:hover {{
    color: {HEADER_TEXT_HOVER};
    background: {HEADER_BUTTON_HOVER_BG};
    border-color: {HEADER_BUTTON_HOVER_BORDER};
}}
QToolButton#mapLayerButton:checked {{
    background: {HEADER_ACTIVE_BG};
    border-color: {HEADER_ACTIVE_BORDER};
    color: {HEADER_ACTIVE_TEXT};
    font-weight: 600;
}}
QToolButton#mapLayerButton:checked:hover {{
    background: {HEADER_ACTIVE_HOVER_BG};
    border-color: {HEADER_ACTIVE_BORDER};
    color: {HEADER_ACTIVE_TEXT};
}}
QToolButton#mapLayerButton:disabled {{
    color: {HEADER_TEXT_DISABLED};
    background: {HEADER_BAR_BG};
    border-color: {HEADER_BAR_BORDER};
}}
QToolButton#mapLayerButton::menu-indicator {{
    image: none;
    width: 0px;
}}
QToolButton#mapLayerSplitButton {{
    background: {HEADER_BUTTON_BG};
    border: 1px solid {HEADER_BUTTON_BORDER};
    border-radius: {HEADER_RADIUS}px;
    padding: 0px 18px 0px 7px;
    color: {HEADER_TEXT_INACTIVE};
    font-size: 8.8pt;
    font-weight: 500;
}}
QToolButton#mapLayerSplitButton:hover {{
    color: {HEADER_TEXT_HOVER};
    background: {HEADER_BUTTON_HOVER_BG};
    border-color: {HEADER_BUTTON_HOVER_BORDER};
}}
QToolButton#mapLayerSplitButton:disabled {{
    color: {HEADER_TEXT_DISABLED};
    background: {HEADER_BAR_BG};
    border-color: {HEADER_BAR_BORDER};
}}
QToolButton#mapLayerSplitButton::menu-button {{
    border: none;
    border-left: 1px solid {HEADER_BUTTON_BORDER};
    border-top-right-radius: {HEADER_RADIUS}px;
    border-bottom-right-radius: {HEADER_RADIUS}px;
    width: 16px;
    background: transparent;
}}
QToolButton#mapLayerSplitButton::menu-button:hover {{
    background: {HEADER_BUTTON_HOVER_BG};
}}
QToolButton#mapLayerSplitButton::menu-arrow {{
    image: none;
    width: 0px;
    height: 0px;
}}
QToolButton#elevationScaleWarnPill {{
    background: {HEADER_WARN_BG};
    border: 1px solid {HEADER_WARN_BORDER};
    border-radius: {HEADER_RADIUS}px;
    padding: 0px 9px;
    color: {HEADER_WARN_TEXT};
    font-size: 8.8pt;
    font-weight: 600;
}}
QToolButton#elevationScaleWarnPill:hover {{
    background: {HEADER_WARN_HOVER_BG};
    border-color: {HEADER_WARN_HOVER_BORDER};
    color: #fff0cc;
}}
QToolButton#elevationScaleWarnPill:disabled {{
    color: {HEADER_TEXT_DISABLED};
    background: {HEADER_BAR_BG};
    border-color: {HEADER_BAR_BORDER};
}}
"""


__all__ = [
    "CHEVRON_INK",
    "CHEVRON_INK_DISABLED",
    "CHEVRON_INK_HOVER",
    "ELEVATION_SCALE_OPTIONS",
    "ElevationScaleMenuRow",
    "ElevationScaleWarningPill",
    "HEADER_ACTIVE_BG",
    "HEADER_ACTIVE_BORDER",
    "HEADER_ACTIVE_HOVER_BG",
    "HEADER_ACTIVE_TEXT",
    "HEADER_BAR_BG",
    "HEADER_BAR_BORDER",
    "HEADER_BAR_HEIGHT",
    "HEADER_BUTTON_BG",
    "HEADER_BUTTON_BORDER",
    "HEADER_BUTTON_HOVER_BG",
    "HEADER_BUTTON_HOVER_BORDER",
    "HEADER_CONTROL_HEIGHT",
    "HEADER_DIVIDER_COLOR",
    "HEADER_DIVIDER_HEIGHT",
    "HEADER_GROUP_BG",
    "HEADER_GROUP_BORDER",
    "HEADER_MARGINS",
    "HEADER_RADIUS",
    "HEADER_SEGMENT_INNER_HEIGHT",
    "HEADER_SEGMENT_RADIUS",
    "HEADER_SPACING",
    "HEADER_TEXT_DISABLED",
    "HEADER_TEXT_HOVER",
    "HEADER_TEXT_INACTIVE",
    "HEADER_WARN_BG",
    "HEADER_WARN_BORDER",
    "HEADER_WARN_HOVER_BG",
    "HEADER_WARN_HOVER_BORDER",
    "HEADER_WARN_TEXT",
    "StudioDropdownButton",
    "apply_header_control_height",
    "build_viewport_header_stylesheet",
    "configure_viewport_header_bar",
    "create_header_divider",
    "format_elevation_scale_label",
    "paint_header_chevron",
    "style_segment_group_frame",
]
