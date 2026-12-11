"""Pinned, resizable, collapsible and floatable right-side Minimap panel (AP-3).

Hosts :class:`MinimapPreviewWidget` outside the scrollable Terrain tab so the
minimap stays pinned while scrolling through Simple or Expert terrain settings,
switching right-sidebar tabs, or resizing the workspace on Windows and Linux
(including HiDPI scaling).
"""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, QSettings, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup, QFrame, QHBoxLayout, QLabel, QSizePolicy, QSplitter, QToolButton, QVBoxLayout, QWidget,
)

from core import MinimapResult, ProjectState, TerrainResult
from core.scene import SceneBackend

from .branding import mapire_icon
from .minimap_preview import (
    MINIMAP_MAX_ZOOM, MINIMAP_VIEWS, MINIMAP_VIEW_LAYOUT, MINIMAP_VIEW_SLOPE,
    MINIMAP_VIEW_TERRAIN, MINIMAP_VIEW_TOPO, MINIMAP_VIEW_WALKABLE,
    MinimapPreviewWidget, format_minimap_hint, format_scene_minimap_hint,
)
from .minimap_viewport import format_minimap_zoom_label
from .viewport_header_style import style_segment_group_frame

MINIMAP_VISIBLE_KEY = "ui/minimap_visible"
MINIMAP_COLLAPSED_KEY = "ui/minimap_collapsed"
MINIMAP_HEIGHT_KEY = "ui/minimap_height"
MINIMAP_RADAR_SIZE_KEY = "ui/minimap_radar_size"
MINIMAP_FLOAT_WIDTH_KEY = "ui/minimap_float_width"
MINIMAP_FLOAT_HEIGHT_KEY = "ui/minimap_float_height"

MINIMAP_DEFAULT_HEIGHT_SIMPLE = 258
MINIMAP_DEFAULT_HEIGHT_EXPERT = 258
MINIMAP_MIN_HEIGHT = 176
MINIMAP_MIN_TABS_HEIGHT = 180
MINIMAP_RADAR_SIZE_S = (288, 268)
MINIMAP_RADAR_SIZE_M = (376, 354)
MINIMAP_FLOAT_DEFAULT_WIDTH = 420
MINIMAP_FLOAT_DEFAULT_HEIGHT = 440
_QWIDGETSIZE_MAX = 16777215

_COMPACT_VIEW_LABELS: dict[str, str] = {
    MINIMAP_VIEW_TERRAIN: "Ter",
    MINIMAP_VIEW_TOPO: "Topo",
    MINIMAP_VIEW_SLOPE: "Slp",
    MINIMAP_VIEW_WALKABLE: "Walk",
    MINIMAP_VIEW_LAYOUT: "Lay",
}


def _dock_glyph_icon(kind: str, size: int = 12, color: str = "#9ba2b0") -> QIcon:
    """Render crisp 2x HiDPI vector glyphs for minimap header buttons (OS-font independent)."""

    scale = 2
    px = QPixmap(size * scale, size * scale)
    px.setDevicePixelRatio(float(scale))
    px.fill(Qt.GlobalColor.transparent)
    painter = QPainter(px)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color), 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    m = float(size)
    if kind == "collapse_down":
        painter.drawPolyline(QPolygonF([QPointF(m * 0.22, m * 0.36), QPointF(m * 0.50, m * 0.66), QPointF(m * 0.78, m * 0.36)]))
    elif kind == "expand_up":
        painter.drawPolyline(QPolygonF([QPointF(m * 0.22, m * 0.64), QPointF(m * 0.50, m * 0.34), QPointF(m * 0.78, m * 0.64)]))
    elif kind == "float_out":
        painter.drawPolyline(QPolygonF([
            QPointF(m * 0.48, m * 0.22), QPointF(m * 0.18, m * 0.22), QPointF(m * 0.18, m * 0.82),
            QPointF(m * 0.78, m * 0.82), QPointF(m * 0.78, m * 0.52),
        ]))
        painter.drawLine(QPointF(m * 0.46, m * 0.54), QPointF(m * 0.82, m * 0.18))
        painter.drawPolyline(QPolygonF([QPointF(m * 0.58, m * 0.18), QPointF(m * 0.82, m * 0.18), QPointF(m * 0.82, m * 0.42)]))
    elif kind == "dock_in":
        painter.drawRect(QRectF(m * 0.18, m * 0.18, m * 0.64, m * 0.64))
        painter.drawLine(QPointF(m * 0.18, m * 0.56), QPointF(m * 0.82, m * 0.56))
        painter.fillRect(QRectF(m * 0.22, m * 0.60, m * 0.56, m * 0.18), QColor(color))
    elif kind == "zoom_in":
        painter.drawLine(QPointF(m * 0.22, m * 0.50), QPointF(m * 0.78, m * 0.50))
        painter.drawLine(QPointF(m * 0.50, m * 0.22), QPointF(m * 0.50, m * 0.78))
    elif kind == "zoom_out":
        painter.drawLine(QPointF(m * 0.22, m * 0.50), QPointF(m * 0.78, m * 0.50))
    painter.end()
    return QIcon(px)


class MinimapPanel(QFrame):
    """Self-contained minimap studio panel with header, view switcher, Markers toggle, and canvas."""

    pan_requested = Signal(float, float)
    view_mode_changed = Signal(str)
    collapsed_changed = Signal(bool)
    float_toggled = Signal(bool)
    size_preset_toggled = Signal(str)
    zoom_changed = Signal(float)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        pinned: bool = False,
        collapsible: bool = False,
        floatable: bool = False,
        radar_overlay: bool = False,
    ):
        super().__init__(parent)
        self._pinned = bool(pinned)
        self._collapsible = bool(collapsible)
        self._floatable = bool(floatable)
        self._radar_overlay = bool(radar_overlay)
        self._radar_size = "S"
        self._collapsed = False
        self._floating = False
        self._last_expanded_height = 0

        self.setObjectName("inspectorMinimapSection")
        self.setProperty("pinned", "true" if self._pinned else "false")
        self.setProperty("radar", "true" if self._radar_overlay else "false")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._root_layout = QVBoxLayout(self)
        margin_x = 8 if self._radar_overlay else 10
        self._root_layout.setContentsMargins(margin_x, 5, margin_x, 6)
        self._root_layout.setSpacing(4 if self._radar_overlay else 5)

        self._header_row = QWidget(self)
        self._header_row.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        mini_hdr = QHBoxLayout(self._header_row)
        mini_hdr.setContentsMargins(0, 0, 0, 0)
        mini_hdr.setSpacing(4 if self._radar_overlay else 6)

        self.title_label = QLabel("RADAR" if self._radar_overlay else "MINIMAP", self._header_row)
        self.title_label.setObjectName("inspectorSectionTitle")
        self.title_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self.minimap_hint_label = QLabel("Scroll to zoom", self._header_row)
        self.minimap_hint_label.setObjectName("hintLabel")
        self.minimap_hint_label.setTextFormat(Qt.TextFormat.RichText)
        self.minimap_hint_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        # Ignored horizontally lets the label shrink gracefully on narrow windows / high DPI
        # without blowing past the 400px minimum sidebar width, while stretch=1 gives it all spare space.
        self.minimap_hint_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

        mini_hdr.addWidget(self.title_label, 0)
        mini_hdr.addWidget(self.minimap_hint_label, 1)

        btn_h = max(22, self.fontMetrics().height() + 4)
        icon_btn_sz = max(18, min(28, self.fontMetrics().height() + 2))

        self.zoom_reset_pill = QToolButton(self._header_row)
        self.zoom_reset_pill.setObjectName("minimapZoomResetPill")
        self.zoom_reset_pill.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.zoom_reset_pill.setCursor(Qt.CursorShape.PointingHandCursor)
        self.zoom_reset_pill.setFixedHeight(icon_btn_sz)
        self.zoom_reset_pill.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.zoom_reset_pill.setToolTip("Reset minimap zoom to 1×")
        self.zoom_reset_pill.setVisible(False)
        self.zoom_reset_pill.clicked.connect(self.reset_zoom)
        mini_hdr.addWidget(self.zoom_reset_pill, 0)

        self.zoom_out_button = QToolButton(self._header_row)
        self.zoom_out_button.setObjectName("minimapHeaderButton")
        self.zoom_out_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.zoom_out_button.setFixedSize(icon_btn_sz, icon_btn_sz)
        self.zoom_out_button.setIconSize(QSize(12, 12))
        self.zoom_out_button.setIcon(_dock_glyph_icon("zoom_out", 12))
        self.zoom_out_button.setToolTip("Zoom out minimap (−)")
        self.zoom_out_button.clicked.connect(self.zoom_out)
        mini_hdr.addWidget(self.zoom_out_button, 0)

        self.zoom_in_button = QToolButton(self._header_row)
        self.zoom_in_button.setObjectName("minimapHeaderButton")
        self.zoom_in_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.zoom_in_button.setFixedSize(icon_btn_sz, icon_btn_sz)
        self.zoom_in_button.setIconSize(QSize(12, 12))
        self.zoom_in_button.setIcon(_dock_glyph_icon("zoom_in", 12))
        self.zoom_in_button.setToolTip("Zoom in minimap (+)")
        self.zoom_in_button.clicked.connect(self.zoom_in)
        mini_hdr.addWidget(self.zoom_in_button, 0)

        self.size_toggle_button = QToolButton(self._header_row)
        self.size_toggle_button.setObjectName("minimapHeaderButton")
        self.size_toggle_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.size_toggle_button.setFixedSize(icon_btn_sz + 4, icon_btn_sz)
        self.size_toggle_button.setText("M")
        self.size_toggle_button.setToolTip("Switch radar overlay size (S ↔ M)")
        self.size_toggle_button.setVisible(self._radar_overlay)
        self.size_toggle_button.clicked.connect(self._on_size_toggle_clicked)
        mini_hdr.addWidget(self.size_toggle_button, 0)

        self.float_button = QToolButton(self._header_row)
        self.float_button.setObjectName("minimapHeaderButton")
        self.float_button.setCheckable(True)
        self.float_button.setFixedSize(icon_btn_sz, icon_btn_sz)
        self.float_button.setIconSize(QSize(12, 12))
        self.float_button.setIcon(_dock_glyph_icon("float_out", 12))
        self.float_button.setToolTip("Detach minimap into a floating resizable window")
        self.float_button.setVisible(self._floatable)
        self.float_button.clicked.connect(self._on_float_clicked)
        mini_hdr.addWidget(self.float_button, 0)

        self.collapse_button = QToolButton(self._header_row)
        self.collapse_button.setObjectName("minimapHeaderButton")
        self.collapse_button.setCheckable(True)
        self.collapse_button.setFixedSize(icon_btn_sz, icon_btn_sz)
        self.collapse_button.setIconSize(QSize(12, 12))
        self.collapse_button.setIcon(_dock_glyph_icon("collapse_down", 12))
        self.collapse_button.setToolTip("Collapse minimap panel")
        self.collapse_button.setVisible(self._collapsible)
        self.collapse_button.clicked.connect(self._on_collapse_clicked)
        mini_hdr.addWidget(self.collapse_button, 0)

        self._controls_row = QWidget(self)
        self._controls_row.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        mini_controls = QHBoxLayout(self._controls_row)
        mini_controls.setContentsMargins(0, 0, 0, 0)
        mini_controls.setSpacing(4 if self._radar_overlay else 6)

        self._seg_frame = QFrame(self._controls_row)
        self._seg_frame.setMinimumWidth(140 if self._radar_overlay else 200)
        self._seg_frame.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        seg_layout = style_segment_group_frame(self._seg_frame, height=None)

        self._minimap_view_group = QButtonGroup(self)
        self._minimap_view_group.setExclusive(True)
        self.minimap_view_buttons: dict[str, QToolButton] = {}
        self._full_view_titles: dict[str, str] = {}
        for mode_key, title, tip in MINIMAP_VIEWS:
            btn = QToolButton(self._seg_frame)
            btn.setObjectName("minimapSegmentButton")
            self._full_view_titles[mode_key] = title
            btn.setText(_COMPACT_VIEW_LABELS.get(mode_key, title) if self._radar_overlay else title)
            btn.setToolTip(f"{title}: {tip}")
            btn.setCheckable(True)
            btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            btn.setMinimumHeight(btn_h)
            btn.clicked.connect(lambda _checked=False, chosen=mode_key: self._on_view_selected(chosen))
            self._minimap_view_group.addButton(btn)
            seg_layout.addWidget(btn, 1)
            self.minimap_view_buttons[mode_key] = btn
        self.minimap_view_buttons[MINIMAP_VIEW_TERRAIN].setChecked(True)

        self.minimap_overlay_button = QToolButton(self._controls_row)
        self.minimap_overlay_button.setObjectName("minimapOverlayToggle")
        self.minimap_overlay_button.setText("Pins" if self._radar_overlay else "Markers")
        self.minimap_overlay_button.setToolTip(
            "Show or hide bases, routes, resources and build plots on the minimap."
        )
        self.minimap_overlay_button.setCheckable(True)
        self.minimap_overlay_button.setChecked(True)
        self.minimap_overlay_button.setMinimumHeight(btn_h)
        self.minimap_overlay_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        mini_controls.addWidget(self._seg_frame, 1)
        mini_controls.addWidget(self.minimap_overlay_button, 0)

        self.minimap_widget = MinimapPreviewWidget(self)
        self.minimap_widget.setToolTip(
            "The overview image Empires shows in the map menu and on the commander screen. "
            "Click or drag to move the camera · Scroll to zoom (1×–8×) · "
            "Right/Middle-drag to pan · Middle double-click to reset."
        )
        self.minimap_overlay_button.toggled.connect(self.minimap_widget.set_show_layout_overlay)
        self.minimap_widget.view_mode_changed.connect(self._sync_view_controls)
        self.minimap_widget.view_mode_changed.connect(self.view_mode_changed)
        self.minimap_widget.pan_requested.connect(self.pan_requested)
        self.minimap_widget.zoom_changed.connect(self._sync_zoom_controls)
        self.minimap_widget.zoom_changed.connect(self.zoom_changed)

        self._root_layout.addWidget(self._header_row, 0)
        self._root_layout.addWidget(self._controls_row, 0)
        self._root_layout.addWidget(self.minimap_widget, 1)

        self._apply_font_metrics_sizing()
        self.update_hint()
        self._sync_zoom_controls()

    def _apply_font_metrics_sizing(self) -> None:
        """Keep control heights proportional to active DPI / font metrics across Windows & Linux."""

        btn_h = max(22, self.fontMetrics().height() + 4)
        icon_btn_sz = max(18, min(28, self.fontMetrics().height() + 2))
        self.zoom_reset_pill.setFixedHeight(icon_btn_sz)
        self.zoom_out_button.setFixedSize(icon_btn_sz, icon_btn_sz)
        self.zoom_in_button.setFixedSize(icon_btn_sz, icon_btn_sz)
        self.size_toggle_button.setFixedSize(icon_btn_sz + 4, icon_btn_sz)
        self.float_button.setFixedSize(icon_btn_sz, icon_btn_sz)
        self.collapse_button.setFixedSize(icon_btn_sz, icon_btn_sz)
        for btn in self.minimap_view_buttons.values():
            btn.setMinimumHeight(btn_h)
        self.minimap_overlay_button.setMinimumHeight(btn_h)
        if self._collapsed:
            collapsed_h = self.collapsed_height_hint()
            self.setMinimumHeight(collapsed_h)
            self.setMaximumHeight(collapsed_h)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API name
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange) and hasattr(self, "minimap_overlay_button"):
            self._apply_font_metrics_sizing()

    @property
    def is_collapsed(self) -> bool:
        return self._collapsed

    @property
    def is_floating(self) -> bool:
        return self._floating

    @property
    def last_expanded_height(self) -> int:
        return self._last_expanded_height

    @property
    def view_mode(self) -> str:
        return self.minimap_widget.view_mode

    def set_view_mode(self, mode: str) -> None:
        self.minimap_widget.set_view_mode(mode)
        self._sync_view_controls(mode)

    @property
    def show_layout_overlay(self) -> bool:
        return self.minimap_widget.show_layout_overlay

    def set_show_layout_overlay(self, visible: bool) -> None:
        flag = bool(visible)
        if self.minimap_overlay_button.isChecked() != flag:
            self.minimap_overlay_button.blockSignals(True)
            self.minimap_overlay_button.setChecked(flag)
            self.minimap_overlay_button.blockSignals(False)
        self.minimap_widget.set_show_layout_overlay(flag)

    @property
    def zoom(self) -> float:
        return self.minimap_widget.zoom

    @property
    def is_zoomed(self) -> bool:
        return self.minimap_widget.is_zoomed

    def zoom_in(self) -> None:
        self.minimap_widget.zoom_in()

    def zoom_out(self) -> None:
        self.minimap_widget.zoom_out()

    def reset_zoom(self) -> None:
        self.minimap_widget.reset_zoom()

    def _sync_zoom_controls(self, zoom: float | None = None) -> None:
        z = self.minimap_widget.zoom if zoom is None else float(zoom)
        zoomed = self.minimap_widget.is_zoomed
        self.zoom_reset_pill.setText(f"{format_minimap_zoom_label(z)} ✕")
        self.zoom_reset_pill.setToolTip("Reset minimap zoom to 1×")
        self.zoom_reset_pill.setVisible(zoomed and not self._collapsed)
        self.zoom_out_button.setVisible(not self._collapsed)
        self.zoom_in_button.setVisible(not self._collapsed)
        self.size_toggle_button.setVisible(self._radar_overlay and not self._floating and not self._collapsed)
        self.minimap_hint_label.setVisible(not (self._radar_overlay and self._collapsed))
        self.zoom_out_button.setEnabled(zoomed)
        self.zoom_in_button.setEnabled(z < MINIMAP_MAX_ZOOM - 1e-4)

    def set_radar_size_preset(self, preset: str) -> None:
        normalized = "M" if str(preset).upper() == "M" else "S"
        self._radar_size = normalized
        compact = self._radar_overlay and not self._floating and normalized == "S"
        self.size_toggle_button.setText("S" if normalized == "M" else "M")
        self.size_toggle_button.setToolTip(
            "Switch radar to compact size (S)" if normalized == "M" else "Expand radar to medium size (M)"
        )
        for mode_key, btn in self.minimap_view_buttons.items():
            full = self._full_view_titles.get(mode_key, mode_key)
            btn.setText(_COMPACT_VIEW_LABELS.get(mode_key, full) if compact else full)
        self.minimap_overlay_button.setText("Pins" if compact else "Markers")

    def collapsed_width_hint(self) -> int:
        return max(118, self.fontMetrics().horizontalAdvance("RADAR") + 74)

    def _on_size_toggle_clicked(self) -> None:
        next_preset = "S" if self._radar_size == "M" else "M"
        self.set_radar_size_preset(next_preset)
        self.size_preset_toggled.emit(next_preset)

    def collapsed_height_hint(self) -> int:
        margins = self._root_layout.contentsMargins()
        hdr_h = max(self._header_row.sizeHint().height(), self.fontMetrics().height() + 8)
        return max(30, hdr_h + margins.top() + margins.bottom())

    def set_collapsed(self, collapsed: bool, *, emit: bool = True) -> None:
        flag = bool(collapsed) if self._collapsible and not self._floating else False
        if self._collapsed == flag:
            return
        if flag and self.height() >= MINIMAP_MIN_HEIGHT:
            self._last_expanded_height = int(self.height())
        self._collapsed = flag
        self.collapse_button.blockSignals(True)
        self.collapse_button.setChecked(flag)
        self.collapse_button.blockSignals(False)
        self._controls_row.setVisible(not flag)
        self.minimap_widget.setVisible(not flag)
        if flag:
            collapsed_h = self.collapsed_height_hint()
            self.setMinimumHeight(collapsed_h)
            self.setMaximumHeight(collapsed_h)
            self.collapse_button.setIcon(_dock_glyph_icon("expand_up", 12))
            self.collapse_button.setToolTip("Expand minimap panel")
        else:
            self.setMinimumHeight(MINIMAP_MIN_HEIGHT if self._pinned else 0)
            self.setMaximumHeight(_QWIDGETSIZE_MAX)
            self.collapse_button.setIcon(_dock_glyph_icon("collapse_down", 12))
            self.collapse_button.setToolTip("Collapse minimap panel")
        if emit:
            self.collapsed_changed.emit(flag)
        self._sync_zoom_controls()

    def set_floating_state(self, floating: bool) -> None:
        """Update header controls to reflect docked vs floating host state."""

        flag = bool(floating)
        self._floating = flag
        self.minimap_widget.cancel_interaction()
        self.float_button.blockSignals(True)
        self.float_button.setChecked(flag)
        self.float_button.blockSignals(False)
        if flag:
            self.float_button.setIcon(_dock_glyph_icon("dock_in", 12))
            self.float_button.setToolTip("Dock minimap back into the viewport radar HUD")
            self.collapse_button.setVisible(False)
            self.setProperty("radar", "false")
            self.setMinimumHeight(MINIMAP_MIN_HEIGHT)
            self.setMaximumHeight(_QWIDGETSIZE_MAX)
        else:
            self.float_button.setIcon(_dock_glyph_icon("float_out", 12))
            self.float_button.setToolTip("Detach minimap into a floating resizable window")
            self.collapse_button.setVisible(self._collapsible)
            self.setProperty("radar", "true" if self._radar_overlay else "false")
            if not self._collapsed:
                self.setMinimumHeight(MINIMAP_MIN_HEIGHT if self._pinned else 0)
                self.setMaximumHeight(_QWIDGETSIZE_MAX)
        self.style().unpolish(self)
        self.style().polish(self)
        self.set_radar_size_preset(self._radar_size)
        self._sync_zoom_controls()

    def _on_collapse_clicked(self, checked: bool) -> None:
        self.set_collapsed(checked, emit=True)

    def _on_float_clicked(self, checked: bool) -> None:
        self.float_toggled.emit(bool(checked))

    def _on_view_selected(self, mode: str) -> None:
        self.minimap_widget.set_view_mode(mode)
        self._sync_view_controls(mode)

    def _sync_view_controls(self, mode: str) -> None:
        btn = self.minimap_view_buttons.get(mode)
        if btn is not None and not btn.isChecked():
            btn.setChecked(True)
        self.minimap_overlay_button.setEnabled(mode != MINIMAP_VIEW_LAYOUT)
        self.update_hint(mode)

    def update_hint(self, mode: str | None = None) -> None:
        active_mode = self.minimap_widget.view_mode if mode is None else mode
        if self.minimap_widget.is_scene_mode and self.minimap_widget.scene_backend is not None:
            self.minimap_hint_label.setText(
                format_scene_minimap_hint(
                    active_mode,
                    self.minimap_widget.scene_backend,
                    self.minimap_widget.scene_preview_package,
                )
            )
            return
        self.minimap_hint_label.setText(format_minimap_hint(active_mode, self.minimap_widget._terrain))

    def set_scene_topdown_provider(self, provider: Callable[[SceneBackend], QImage | None] | None) -> None:
        self.minimap_widget.set_scene_topdown_provider(provider)

    def set_scene_backend(self, backend: SceneBackend | None, *, preview_package: object | None = None) -> None:
        self.minimap_widget.set_scene_backend(backend, preview_package=preview_package)
        self.update_hint(self.minimap_widget.view_mode)

    def refresh(self, state: ProjectState | None, terrain: TerrainResult | None, minimap: MinimapResult | None) -> None:
        self.minimap_widget.set_context(state, terrain)
        self.minimap_widget.set_result(minimap)
        self.update_hint(self.minimap_widget.view_mode)

    def set_viewport_bounds(self, bounds: tuple[float, float, float, float] | None) -> None:
        self.minimap_widget.set_viewport_bounds(bounds)

    def set_appearance_pending(self, pending: bool) -> None:
        self.minimap_widget.set_appearance_pending(pending)

    def set_appearance_image(self, image: QImage | None, terrain: object | None) -> None:
        self.minimap_widget.set_appearance_image(image, terrain)

    def render_export_image(self, width_px: int, height_px: int) -> QImage | None:
        return self.minimap_widget.render_export_image(width_px, height_px)


class _MinimapFloatingWindow(QWidget):
    """Top-level resizable window hosting a detached :class:`MinimapPanel`."""

    redock_requested = Signal()
    size_changed = Signal(int, int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Mapire — Minimap")
        self.setWindowIcon(mapire_icon())
        self.setMinimumSize(280, 260)
        self._shutting_down = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._layout = layout

    def set_panel(self, panel: MinimapPanel) -> None:
        if panel.parentWidget() is not self:
            panel.setParent(self)
        if self._layout.indexOf(panel) < 0:
            self._layout.addWidget(panel, 1)
        panel.show()

    def mark_shutting_down(self) -> None:
        self._shutting_down = True

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        super().resizeEvent(event)
        if self.isVisible():
            self.size_changed.emit(self.width(), self.height())

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self._shutting_down:
            event.accept()
            return
        # Closing the popped-out minimap snaps it cleanly back into the right sidebar
        # instead of stranding the user without a minimap.
        event.ignore()
        self.redock_requested.emit()


class MinimapDockController(QObject):
    """Hosts ``workflow_tabs`` at 100 % right-sidebar height and anchors ``MinimapPanel``
    as a sleek top-right In-Viewport Radar HUD (or independent floating window).

    Coordinates:
    - Top-right viewport radar overlay over 2D & 3D canvases (giving the right Inspector 100 % height)
    - Auto-hide when no map/layout/VMF content is loaded yet
    - ``S`` / ``M`` radar size toggle, collapse-to-pill, and ``Ctrl+M`` show/hide toggle
    - Detach/float into an independent resizable window with full zoom/pan parity and clean re-dock
    - Optional ``QSettings`` persistence (skipped when ``settings=None``)
    """

    visibility_changed = Signal(bool)

    def __init__(
        self,
        workflow_tabs: QWidget,
        parent: QWidget,
        *,
        settings: QSettings | None = None,
        viewport_host: QWidget | None = None,
    ):
        super().__init__(parent)
        self._host_parent = parent
        self._workflow_tabs = workflow_tabs
        self._viewport_host: QWidget | None = viewport_host
        self._settings = settings
        self._expert_mode = False
        self._visible = True
        self._has_map_content = True
        self._floating = False
        self._floating_window: _MinimapFloatingWindow | None = None
        self._initial_layout_applied = False
        self._applying_sizes = False

        stored_h = self._read_int_setting(MINIMAP_HEIGHT_KEY, 0)
        self._user_resized_height = stored_h >= MINIMAP_MIN_HEIGHT
        self._preferred_height = (
            stored_h if self._user_resized_height else MINIMAP_DEFAULT_HEIGHT_SIMPLE
        )
        saved_preset = (
            str(self._settings.value(MINIMAP_RADAR_SIZE_KEY, "S", type=str) or "S").upper()
            if self._settings is not None
            else "S"
        )
        self._radar_size = "M" if saved_preset == "M" else "S"
        self._float_size = QSize(
            max(280, self._read_int_setting(MINIMAP_FLOAT_WIDTH_KEY, MINIMAP_FLOAT_DEFAULT_WIDTH)),
            max(260, self._read_int_setting(MINIMAP_FLOAT_HEIGHT_KEY, MINIMAP_FLOAT_DEFAULT_HEIGHT)),
        )

        self.splitter = QSplitter(Qt.Orientation.Vertical, parent)
        self.splitter.setObjectName("minimapRightSplitter")
        self.splitter.setHandleWidth(0 if viewport_host is not None else 5)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setMinimumWidth(400)
        self._workflow_tabs.setMinimumHeight(MINIMAP_MIN_TABS_HEIGHT)
        self.splitter.addWidget(self._workflow_tabs)
        self.splitter.setStretchFactor(0, 1)

        panel_parent = viewport_host if viewport_host is not None else parent
        self.panel = MinimapPanel(
            panel_parent,
            pinned=True,
            collapsible=True,
            floatable=True,
            radar_overlay=viewport_host is not None,
        )
        self.panel.setMinimumHeight(MINIMAP_MIN_HEIGHT)
        self.panel.set_radar_size_preset(self._radar_size)
        if viewport_host is None:
            self.splitter.addWidget(self.panel)
            self.splitter.setStretchFactor(1, 0)
            self.splitter.splitterMoved.connect(self._on_splitter_moved)
        else:
            viewport_host.installEventFilter(self)
            current_changed = getattr(viewport_host, "currentChanged", None)
            if current_changed is not None:
                current_changed.connect(lambda _idx: self._position_radar_overlay())

        self.splitter.installEventFilter(self)
        self.panel.collapsed_changed.connect(self._on_panel_collapsed_changed)
        self.panel.float_toggled.connect(self.set_floating)
        self.panel.size_preset_toggled.connect(self.set_radar_size)

        if self._settings is not None:
            saved_visible = bool(self._settings.value(MINIMAP_VISIBLE_KEY, True, type=bool))
            saved_collapsed = bool(self._settings.value(MINIMAP_COLLAPSED_KEY, False, type=bool))
            if saved_collapsed:
                self.panel.set_collapsed(True, emit=False)
            if not saved_visible:
                self._visible = False
                self.panel.hide()

        self._apply_docked_sizes()

    @property
    def minimap_widget(self) -> MinimapPreviewWidget:
        return self.panel.minimap_widget

    @property
    def is_panel_visible(self) -> bool:
        return self._visible

    @property
    def is_radar_mode(self) -> bool:
        return self._viewport_host is not None

    @property
    def radar_size(self) -> str:
        return self._radar_size

    @property
    def is_collapsed(self) -> bool:
        return self.panel.is_collapsed

    @property
    def is_floating(self) -> bool:
        return self._floating

    @property
    def preferred_height(self) -> int:
        return self._preferred_height

    def attach_viewport_host(self, viewport_host: QWidget) -> None:
        """Attach (or re-attach) the top-right radar overlay onto *viewport_host* (e.g. ``map_stack``)."""
        if self._viewport_host is viewport_host:
            self._position_radar_overlay()
            return
        if self._viewport_host is not None:
            self._viewport_host.removeEventFilter(self)
        self._viewport_host = viewport_host
        self.splitter.setHandleWidth(0)
        self.panel._radar_overlay = True
        self.panel.title_label.setText("RADAR")
        self.panel.setProperty("radar", "true")
        self.panel.style().unpolish(self.panel)
        self.panel.style().polish(self.panel)
        self.panel.set_radar_size_preset(self._radar_size)
        self.panel._sync_zoom_controls()
        viewport_host.installEventFilter(self)
        current_changed = getattr(viewport_host, "currentChanged", None)
        if current_changed is not None:
            current_changed.connect(lambda _idx: self._position_radar_overlay())
        if not self._floating:
            self.panel.setParent(viewport_host)
            self._sync_radar_visibility()
            self._position_radar_overlay()

    def set_has_map_content(self, has_content: bool) -> None:
        """Auto-hide the viewport radar on empty projects so the quick-start canvas stays clean."""
        flag = bool(has_content)
        if self._has_map_content == flag:
            return
        self._has_map_content = flag
        self._sync_radar_visibility()

    def _effective_docked_visible(self) -> bool:
        if not self._visible:
            return False
        if self._viewport_host is not None and not self._floating:
            return self._has_map_content
        return True

    def _sync_radar_visibility(self) -> None:
        if self._floating and self._floating_window is not None:
            self._floating_window.setVisible(self._visible)
            self.panel.setVisible(self._visible)
            return
        vis = self._effective_docked_visible()
        self.panel.setVisible(vis)
        if vis:
            self._apply_docked_sizes()

    def _read_int_setting(self, key: str, default: int) -> int:
        if self._settings is None:
            return default
        try:
            raw = self._settings.value(key, default)
            return int(raw) if raw is not None else default
        except (TypeError, ValueError):
            return default

    def _viewport_header_bottom(self) -> int:
        host = self._viewport_host
        if host is None:
            return 48
        active = host.currentWidget() if hasattr(host, "currentWidget") else None
        if active is not None:
            for attr in ("header_bar", "_header_bar", "layers_bar"):
                bar = getattr(active, attr, None)
                if isinstance(bar, QWidget) and bar.isVisible() and bar.height() > 0:
                    top_left = bar.mapTo(host, bar.rect().bottomLeft())
                    return max(40, int(top_left.y()) + 10)
        return 50

    def _position_radar_overlay(self) -> None:
        host = self._viewport_host
        if host is None or self._floating:
            return
        host_w = host.width()
        host_h = host.height()
        if host_w <= 60 or host_h <= 60:
            return
        top_y = self._viewport_header_bottom()
        margin_r = 12
        bottom_reserve = 52
        avail_w = max(120, host_w - margin_r * 2)
        avail_h = max(80, host_h - top_y - bottom_reserve)

        if self.panel.is_collapsed:
            w = min(avail_w, self.panel.collapsed_width_hint())
            h = self.panel.collapsed_height_hint()
        else:
            if self._user_resized_height:
                base_h = self._preferred_height
                base_w = max(MINIMAP_RADAR_SIZE_S[0], int(round(base_h * 1.04)))
            else:
                base_w, base_h = (
                    MINIMAP_RADAR_SIZE_M if self._radar_size == "M" else MINIMAP_RADAR_SIZE_S
                )
            h = max(MINIMAP_MIN_HEIGHT, min(base_h, avail_h))
            w = max(MINIMAP_RADAR_SIZE_S[0], min(base_w, avail_w))
            if avail_w < MINIMAP_RADAR_SIZE_S[0]:
                w = avail_w
            if avail_h < MINIMAP_MIN_HEIGHT:
                h = avail_h
            self.panel.setMinimumHeight(min(MINIMAP_MIN_HEIGHT, h))
            self.panel.setMaximumHeight(_QWIDGETSIZE_MAX)

        x = max(margin_r, host_w - w - margin_r)
        self.panel.setGeometry(x, top_y, w, h)
        if self._effective_docked_visible():
            self.panel.show()
            self.panel.raise_()

    def _apply_docked_sizes(self) -> None:
        if self._floating or not self._effective_docked_visible():
            return
        if self._viewport_host is not None:
            self._position_radar_overlay()
            return
        total_h = max(self.splitter.height(), 620)
        handle_h = self.splitter.handleWidth()
        usable = max(120, total_h - handle_h)
        mini_h = (
            self.panel.collapsed_height_hint()
            if self.panel.is_collapsed
            else max(MINIMAP_MIN_HEIGHT, min(self._preferred_height, max(MINIMAP_MIN_HEIGHT, usable - MINIMAP_MIN_TABS_HEIGHT)))
        )
        self._applying_sizes = True
        try:
            self.splitter.setSizes([max(80, usable - mini_h), mini_h])
        finally:
            self._applying_sizes = False

    def set_radar_size(self, preset: str) -> None:
        """Switch the docked top-right radar overlay between compact ``S`` and medium ``M``."""
        normalized = "M" if str(preset).upper() == "M" else "S"
        self._radar_size = normalized
        self._user_resized_height = False
        self._preferred_height = (
            MINIMAP_RADAR_SIZE_M[1] if normalized == "M" else MINIMAP_RADAR_SIZE_S[1]
        )
        self.panel.set_radar_size_preset(normalized)
        if self._settings is not None:
            self._settings.setValue(MINIMAP_RADAR_SIZE_KEY, normalized)
            self._settings.remove(MINIMAP_HEIGHT_KEY)
        self._apply_docked_sizes()

    def set_minimap_height(self, height_px: int, *, user_initiated: bool = True) -> None:
        """Programmatically resize the docked minimap panel height."""
        target = max(MINIMAP_MIN_HEIGHT, int(height_px))
        self._preferred_height = target
        if user_initiated:
            self._user_resized_height = True
            if self._settings is not None:
                self._settings.setValue(MINIMAP_HEIGHT_KEY, target)
        if not self._floating and self._effective_docked_visible() and not self.panel.is_collapsed:
            self._apply_docked_sizes()

    def set_expert_mode(self, expert: bool) -> None:
        self._expert_mode = bool(expert)
        self._apply_docked_sizes()

    def set_panel_visible(self, visible: bool) -> None:
        flag = bool(visible)
        if self._visible == flag:
            return
        self._visible = flag
        if self._floating and self._floating_window is not None:
            self._floating_window.setVisible(flag)
            self.panel.setVisible(flag)
            if flag:
                self._floating_window.raise_()
        else:
            self._sync_radar_visibility()
        if self._settings is not None:
            self._settings.setValue(MINIMAP_VISIBLE_KEY, flag)
        self.visibility_changed.emit(flag)

    def set_collapsed(self, collapsed: bool) -> None:
        if self._floating:
            return
        self.panel.set_collapsed(bool(collapsed), emit=True)

    def set_floating(self, floating: bool) -> None:
        flag = bool(floating)
        if self._floating == flag:
            return
        if flag:
            if self.panel.is_collapsed:
                self.panel.set_collapsed(False, emit=True)
            self._floating = True
            self.panel.set_floating_state(True)
            if self._floating_window is None:
                self._floating_window = _MinimapFloatingWindow(self._host_parent)
                self._floating_window.redock_requested.connect(lambda: self.set_floating(False))
                self._floating_window.size_changed.connect(self._on_floating_resized)
            self._floating_window.set_panel(self.panel)
            self._floating_window.resize(self._float_size)
            if self._visible:
                self._floating_window.show()
                self._floating_window.raise_()
        else:
            self._floating = False
            if self._floating_window is not None:
                if self._floating_window.width() >= 280 and self._floating_window.height() >= 260:
                    self._float_size = self._floating_window.size()
                self._floating_window.hide()
            self.panel.set_floating_state(False)
            if self._viewport_host is not None:
                self.panel.setParent(self._viewport_host)
            else:
                self.splitter.addWidget(self.panel)
                self.splitter.setStretchFactor(0, 1)
                self.splitter.setStretchFactor(1, 0)
            self._sync_radar_visibility()

    def _on_panel_collapsed_changed(self, collapsed: bool) -> None:
        if collapsed and self.panel.last_expanded_height >= MINIMAP_MIN_HEIGHT:
            self._preferred_height = self.panel.last_expanded_height
        if self._settings is not None:
            self._settings.setValue(MINIMAP_COLLAPSED_KEY, bool(collapsed))
        self._apply_docked_sizes()

    def _on_splitter_moved(self, _pos: int, _index: int) -> None:
        if self._applying_sizes or self._floating or not self._visible or self.panel.is_collapsed:
            return
        sizes = self.splitter.sizes()
        if len(sizes) >= 2 and sizes[1] >= MINIMAP_MIN_HEIGHT:
            self._preferred_height = int(sizes[1])
            self._user_resized_height = True
            if self._settings is not None:
                self._settings.setValue(MINIMAP_HEIGHT_KEY, self._preferred_height)

    def _on_floating_resized(self, width: int, height: int) -> None:
        self._float_size = QSize(max(280, int(width)), max(260, int(height)))
        if self._settings is not None:
            self._settings.setValue(MINIMAP_FLOAT_WIDTH_KEY, self._float_size.width())
            self._settings.setValue(MINIMAP_FLOAT_HEIGHT_KEY, self._float_size.height())

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API name
        if watched is self._viewport_host and event.type() in (
            QEvent.Type.Resize,
            QEvent.Type.Show,
            QEvent.Type.LayoutRequest,
        ):
            self._position_radar_overlay()
        elif watched is self.splitter and event.type() == QEvent.Type.Show:
            if not self._initial_layout_applied:
                self._initial_layout_applied = True
                self._apply_docked_sizes()
        return super().eventFilter(watched, event)

    def shutdown(self) -> None:
        """Close any detached floating window cleanly when ``MainWindow`` closes."""
        if self._floating_window is not None:
            self._floating_window.mark_shutting_down()
            self._floating_window.close()


__all__ = [
    "MINIMAP_COLLAPSED_KEY", "MINIMAP_DEFAULT_HEIGHT_EXPERT", "MINIMAP_DEFAULT_HEIGHT_SIMPLE",
    "MINIMAP_FLOAT_DEFAULT_HEIGHT", "MINIMAP_FLOAT_DEFAULT_WIDTH", "MINIMAP_FLOAT_HEIGHT_KEY",
    "MINIMAP_FLOAT_WIDTH_KEY", "MINIMAP_HEIGHT_KEY", "MINIMAP_MIN_HEIGHT", "MINIMAP_MIN_TABS_HEIGHT",
    "MINIMAP_RADAR_SIZE_KEY", "MINIMAP_RADAR_SIZE_M", "MINIMAP_RADAR_SIZE_S", "MINIMAP_VIEWS",
    "MINIMAP_VIEW_LAYOUT", "MINIMAP_VIEW_SLOPE", "MINIMAP_VIEW_TERRAIN", "MINIMAP_VIEW_TOPO",
    "MINIMAP_VIEW_WALKABLE", "MINIMAP_VISIBLE_KEY", "MinimapDockController", "MinimapPanel",
    "MinimapPreviewWidget", "format_minimap_hint",
]
