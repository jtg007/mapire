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
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from core import MinimapResult, ProjectState, TerrainResult
from core.scene import SceneBackend

from .branding import mapire_icon
from .minimap_preview import (
    MINIMAP_MAX_ZOOM,
    MINIMAP_VIEWS,
    MINIMAP_VIEW_LAYOUT,
    MINIMAP_VIEW_SLOPE,
    MINIMAP_VIEW_TERRAIN,
    MINIMAP_VIEW_TOPO,
    MINIMAP_VIEW_WALKABLE,
    MinimapPreviewWidget,
    format_minimap_hint,
    format_scene_minimap_hint,
)
from .minimap_viewport import format_minimap_zoom_label
from .viewport_header_style import style_segment_group_frame

MINIMAP_VISIBLE_KEY = "ui/minimap_visible"
MINIMAP_COLLAPSED_KEY = "ui/minimap_collapsed"
MINIMAP_HEIGHT_KEY = "ui/minimap_height"
MINIMAP_FLOAT_WIDTH_KEY = "ui/minimap_float_width"
MINIMAP_FLOAT_HEIGHT_KEY = "ui/minimap_float_height"

MINIMAP_DEFAULT_HEIGHT_SIMPLE = 280
MINIMAP_DEFAULT_HEIGHT_EXPERT = 240
MINIMAP_MIN_HEIGHT = 176
MINIMAP_MIN_TABS_HEIGHT = 180
MINIMAP_FLOAT_DEFAULT_WIDTH = 420
MINIMAP_FLOAT_DEFAULT_HEIGHT = 440
_QWIDGETSIZE_MAX = 16777215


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
        painter.drawPolyline(QPolygonF([
            QPointF(m * 0.22, m * 0.36),
            QPointF(m * 0.50, m * 0.66),
            QPointF(m * 0.78, m * 0.36),
        ]))
    elif kind == "expand_up":
        painter.drawPolyline(QPolygonF([
            QPointF(m * 0.22, m * 0.64),
            QPointF(m * 0.50, m * 0.34),
            QPointF(m * 0.78, m * 0.64),
        ]))
    elif kind == "float_out":
        painter.drawPolyline(QPolygonF([
            QPointF(m * 0.48, m * 0.22),
            QPointF(m * 0.18, m * 0.22),
            QPointF(m * 0.18, m * 0.82),
            QPointF(m * 0.78, m * 0.82),
            QPointF(m * 0.78, m * 0.52),
        ]))
        painter.drawLine(QPointF(m * 0.46, m * 0.54), QPointF(m * 0.82, m * 0.18))
        painter.drawPolyline(QPolygonF([
            QPointF(m * 0.58, m * 0.18),
            QPointF(m * 0.82, m * 0.18),
            QPointF(m * 0.82, m * 0.42),
        ]))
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
    zoom_changed = Signal(float)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        pinned: bool = False,
        collapsible: bool = False,
        floatable: bool = False,
    ):
        super().__init__(parent)
        self._pinned = bool(pinned)
        self._collapsible = bool(collapsible)
        self._floatable = bool(floatable)
        self._collapsed = False
        self._floating = False
        self._last_expanded_height = 0

        self.setObjectName("inspectorMinimapSection")
        self.setProperty("pinned", "true" if self._pinned else "false")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._root_layout = QVBoxLayout(self)
        self._root_layout.setContentsMargins(12, 8, 12, 8)
        self._root_layout.setSpacing(6)

        self._header_row = QWidget(self)
        self._header_row.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        mini_hdr = QHBoxLayout(self._header_row)
        mini_hdr.setContentsMargins(0, 0, 0, 0)
        mini_hdr.setSpacing(6)

        self.title_label = QLabel("MINIMAP", self._header_row)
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
        mini_controls.setSpacing(6)

        seg_frame = QFrame(self._controls_row)
        seg_frame.setMinimumWidth(200)
        seg_frame.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        seg_layout = style_segment_group_frame(seg_frame, height=None)

        self._minimap_view_group = QButtonGroup(self)
        self._minimap_view_group.setExclusive(True)
        self.minimap_view_buttons: dict[str, QToolButton] = {}
        for mode_key, title, tip in MINIMAP_VIEWS:
            btn = QToolButton(seg_frame)
            btn.setObjectName("minimapSegmentButton")
            btn.setText(title)
            btn.setToolTip(tip)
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
        self.minimap_overlay_button.setText("Markers")
        self.minimap_overlay_button.setToolTip(
            "Show or hide bases, routes, resources and build plots on the minimap."
        )
        self.minimap_overlay_button.setCheckable(True)
        self.minimap_overlay_button.setChecked(True)
        self.minimap_overlay_button.setMinimumHeight(btn_h)
        self.minimap_overlay_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        mini_controls.addWidget(seg_frame, 1)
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
        self.zoom_out_button.setEnabled(zoomed)
        self.zoom_in_button.setEnabled(z < MINIMAP_MAX_ZOOM - 1e-4)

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
            self.float_button.setToolTip("Dock minimap back into the right panel")
            self.collapse_button.setVisible(False)
            self.setMinimumHeight(MINIMAP_MIN_HEIGHT)
            self.setMaximumHeight(_QWIDGETSIZE_MAX)
        else:
            self.float_button.setIcon(_dock_glyph_icon("float_out", 12))
            self.float_button.setToolTip("Detach minimap into a floating resizable window")
            self.collapse_button.setVisible(self._collapsible)
            if not self._collapsed:
                self.setMinimumHeight(MINIMAP_MIN_HEIGHT if self._pinned else 0)
                self.setMaximumHeight(_QWIDGETSIZE_MAX)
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

    def set_scene_topdown_provider(
        self,
        provider: Callable[[SceneBackend], QImage | None] | None,
    ) -> None:
        self.minimap_widget.set_scene_topdown_provider(provider)

    def set_scene_backend(
        self,
        backend: SceneBackend | None,
        *,
        preview_package: object | None = None,
    ) -> None:
        self.minimap_widget.set_scene_backend(backend, preview_package=preview_package)
        self.update_hint(self.minimap_widget.view_mode)

    def refresh(
        self,
        state: ProjectState | None,
        terrain: TerrainResult | None,
        minimap: MinimapResult | None,
    ) -> None:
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
    """Owns the pinned right-side vertical ``QSplitter`` hosting ``workflow_tabs`` and ``MinimapPanel``.

    Coordinates:
    - Pinned layout outside all tab ``QScrollArea``s (stays stationary while scrolling Simple or Expert settings)
    - Smooth vertical & horizontal resizing (splitter handles + Expert-mode width transitions)
    - Collapse/expand to a thin header strip and View-menu show/hide toggle
    - Detach/float into an independent resizable window and clean re-dock
    - Optional ``QSettings`` persistence (skipped when ``settings=None``)
    """

    visibility_changed = Signal(bool)
    collapsed_changed = Signal(bool)

    def __init__(
        self,
        workflow_tabs: QWidget,
        parent: QWidget,
        *,
        settings: QSettings | None = None,
    ):
        super().__init__(parent)
        self._host_parent = parent
        self._workflow_tabs = workflow_tabs
        self._settings = settings
        self._expert_mode = False
        self._visible = True
        self._floating = False
        self._floating_window: _MinimapFloatingWindow | None = None
        self._initial_layout_applied = False
        self._applying_sizes = False

        stored_h = self._read_int_setting(MINIMAP_HEIGHT_KEY, 0)
        self._user_resized_height = stored_h >= MINIMAP_MIN_HEIGHT
        self._preferred_height = (
            stored_h if self._user_resized_height else MINIMAP_DEFAULT_HEIGHT_SIMPLE
        )
        self._float_size = QSize(
            max(280, self._read_int_setting(MINIMAP_FLOAT_WIDTH_KEY, MINIMAP_FLOAT_DEFAULT_WIDTH)),
            max(260, self._read_int_setting(MINIMAP_FLOAT_HEIGHT_KEY, MINIMAP_FLOAT_DEFAULT_HEIGHT)),
        )

        self.panel = MinimapPanel(parent, pinned=True, collapsible=True, floatable=True)
        self.panel.setMinimumHeight(MINIMAP_MIN_HEIGHT)

        self.splitter = QSplitter(Qt.Orientation.Vertical, parent)
        self.splitter.setObjectName("minimapRightSplitter")
        self.splitter.setHandleWidth(5)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setMinimumWidth(400)

        self._workflow_tabs.setMinimumHeight(MINIMAP_MIN_TABS_HEIGHT)
        self.splitter.addWidget(self._workflow_tabs)
        self.splitter.addWidget(self.panel)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)

        self.splitter.splitterMoved.connect(self._on_splitter_moved)
        self.splitter.installEventFilter(self)
        self.panel.collapsed_changed.connect(self._on_panel_collapsed_changed)
        self.panel.float_toggled.connect(self.set_floating)

        # Restore persisted visibility & collapsed state (never auto-float on cold start so
        # disconnected secondary monitors never strand a floating window off-screen).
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
    def is_collapsed(self) -> bool:
        return self.panel.is_collapsed

    @property
    def is_floating(self) -> bool:
        return self._floating

    @property
    def preferred_height(self) -> int:
        return self._preferred_height

    def _read_int_setting(self, key: str, default: int) -> int:
        if self._settings is None:
            return default
        try:
            raw = self._settings.value(key, default)
            return int(raw) if raw is not None else default
        except (TypeError, ValueError):
            return default

    def _default_height_for_mode(self, expert: bool) -> int:
        return MINIMAP_DEFAULT_HEIGHT_EXPERT if expert else MINIMAP_DEFAULT_HEIGHT_SIMPLE

    def _available_height(self) -> int:
        h = self.splitter.height()
        if h >= MINIMAP_MIN_TABS_HEIGHT + 60:
            return h
        parent_h = self._host_parent.height() if self._host_parent is not None else 0
        return max(parent_h - 90, 620)

    def _clamped_minimap_height(self, target_h: int, total_h: int) -> int:
        handle_h = self.splitter.handleWidth()
        usable = max(120, total_h - handle_h)
        min_tabs = min(MINIMAP_MIN_TABS_HEIGHT, max(100, usable // 2))
        max_mini = max(MINIMAP_MIN_HEIGHT, usable - min_tabs)
        if usable < MINIMAP_MIN_HEIGHT + min_tabs:
            return max(80, usable - min_tabs)
        return max(MINIMAP_MIN_HEIGHT, min(int(target_h), max_mini))

    def _apply_docked_sizes(self) -> None:
        if self._floating or not self._visible:
            return
        total_h = self._available_height()
        handle_h = self.splitter.handleWidth()
        usable = max(120, total_h - handle_h)
        if self.panel.is_collapsed:
            mini_h = self.panel.collapsed_height_hint()
            tabs_h = max(80, usable - mini_h)
        else:
            mini_h = self._clamped_minimap_height(self._preferred_height, total_h)
            tabs_h = max(80, usable - mini_h)
        self._applying_sizes = True
        try:
            self.splitter.setSizes([tabs_h, mini_h])
        finally:
            self._applying_sizes = False

    def set_minimap_height(self, height_px: int, *, user_initiated: bool = True) -> None:
        """Programmatically resize the docked minimap panel height."""

        target = max(MINIMAP_MIN_HEIGHT, int(height_px))
        self._preferred_height = target
        if user_initiated:
            self._user_resized_height = True
            if self._settings is not None:
                self._settings.setValue(MINIMAP_HEIGHT_KEY, target)
        if not self._floating and self._visible and not self.panel.is_collapsed:
            self._apply_docked_sizes()

    def set_expert_mode(self, expert: bool) -> None:
        self._expert_mode = bool(expert)
        if not self._user_resized_height:
            self._preferred_height = self._default_height_for_mode(self._expert_mode)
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
            if not flag and not self.panel.is_collapsed:
                sizes = self.splitter.sizes()
                if len(sizes) >= 2 and sizes[1] >= MINIMAP_MIN_HEIGHT:
                    self._preferred_height = sizes[1]
            self.panel.setVisible(flag)
            if flag:
                self._apply_docked_sizes()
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
            if not self.panel.is_collapsed:
                sizes = self.splitter.sizes()
                if len(sizes) >= 2 and sizes[1] >= MINIMAP_MIN_HEIGHT:
                    self._preferred_height = sizes[1]
            else:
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
            self.splitter.addWidget(self.panel)
            self.splitter.setStretchFactor(0, 1)
            self.splitter.setStretchFactor(1, 0)
            self.panel.setVisible(self._visible)
            if self._visible:
                self._apply_docked_sizes()

    def _on_panel_collapsed_changed(self, collapsed: bool) -> None:
        if collapsed:
            if self.panel.last_expanded_height >= MINIMAP_MIN_HEIGHT:
                self._preferred_height = self.panel.last_expanded_height
            else:
                sizes = self.splitter.sizes()
                if len(sizes) >= 2 and sizes[1] >= MINIMAP_MIN_HEIGHT:
                    self._preferred_height = sizes[1]
        if self._settings is not None:
            self._settings.setValue(MINIMAP_COLLAPSED_KEY, bool(collapsed))
        self._apply_docked_sizes()
        self.collapsed_changed.emit(bool(collapsed))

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
        if watched is self.splitter and event.type() == QEvent.Type.Show:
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
    "MINIMAP_COLLAPSED_KEY",
    "MINIMAP_DEFAULT_HEIGHT_EXPERT",
    "MINIMAP_DEFAULT_HEIGHT_SIMPLE",
    "MINIMAP_FLOAT_DEFAULT_HEIGHT",
    "MINIMAP_FLOAT_DEFAULT_WIDTH",
    "MINIMAP_FLOAT_HEIGHT_KEY",
    "MINIMAP_FLOAT_WIDTH_KEY",
    "MINIMAP_HEIGHT_KEY",
    "MINIMAP_MIN_HEIGHT",
    "MINIMAP_MIN_TABS_HEIGHT",
    "MINIMAP_VIEWS",
    "MINIMAP_VIEW_LAYOUT",
    "MINIMAP_VIEW_SLOPE",
    "MINIMAP_VIEW_TERRAIN",
    "MINIMAP_VIEW_TOPO",
    "MINIMAP_VIEW_WALKABLE",
    "MINIMAP_VISIBLE_KEY",
    "MinimapDockController",
    "MinimapPanel",
    "MinimapPreviewWidget",
    "format_minimap_hint",
]
