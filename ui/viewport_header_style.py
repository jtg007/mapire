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

from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLayout,
    QMenu,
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
HEADER_SPACING = 4
HEADER_GROUP_SPACING = 3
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


class ViewportHeaderBar(QFrame):
    """Docked 36 px viewport header whose minimum width never pushes parent splitters."""

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, HEADER_BAR_HEIGHT)


def configure_viewport_header_bar(header_bar: QFrame) -> QHBoxLayout:
    """Configure a docked 2D or 3D viewport header bar with identical height, margins & spacing."""

    header_bar.setObjectName("viewportHeader")
    header_bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    header_bar.setFixedHeight(HEADER_BAR_HEIGHT)
    header_bar.setMinimumWidth(0)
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
            cx=float(self.width()) - 8.0,
            cy=float(self.height()) * 0.5,
            enabled=self.isEnabled(),
            hovered=self.underMouse() or self.isDown(),
        )
        painter.end()


class StudioOverflowButton(QToolButton):
    """Compact 28×28 px header overflow button painted with three crisp vector dots."""

    def __init__(self, parent: QWidget | None = None, *, height: int = HEADER_CONTROL_HEIGHT) -> None:
        super().__init__(parent)
        self.setObjectName("mapLayerButton")
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(int(height), int(height))
        self.setToolTip("More viewport controls")

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        super().paintEvent(event)
        color = QColor(
            CHEVRON_INK_DISABLED
            if not self.isEnabled()
            else (CHEVRON_INK_HOVER if (self.underMouse() or self.isDown()) else CHEVRON_INK)
        )
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        cy = float(self.height()) * 0.5
        cx = float(self.width()) * 0.5
        for dx in (-4.8, 0.0, 4.8):
            painter.drawEllipse(QPointF(cx + dx, cy), 1.35, 1.35)
        painter.end()


@dataclass(frozen=True)
class HeaderOverflowEntry:
    """Collapsible header control managed by :class:`ViewportHeaderOverflowController`."""

    widget: QWidget
    priority: int | Callable[[], int]
    should_show: Callable[[], bool] = lambda: True
    populate_menu: Callable[[QMenu, QToolButton], None] | None = None


def _default_populate_overflow_action(widget: QWidget, menu: QMenu, anchor: QToolButton) -> None:
    if isinstance(widget, QToolButton):
        sub = widget.menu()
        if sub is not None and widget.popupMode() is QToolButton.ToolButtonPopupMode.InstantPopup:
            act = menu.addAction(f"{widget.text()}...")
            act.setEnabled(widget.isEnabled())
            act.triggered.connect(lambda: sub.popup(anchor.mapToGlobal(QPoint(0, anchor.height()))))
            return
        if sub is not None and widget.popupMode() is QToolButton.ToolButtonPopupMode.MenuButtonPopup:
            primary = menu.addAction(widget.text())
            primary.setEnabled(widget.isEnabled())
            primary.triggered.connect(widget.click)
            more = menu.addAction(f"{widget.text()} Options...")
            more.setEnabled(widget.isEnabled())
            more.triggered.connect(lambda: sub.popup(anchor.mapToGlobal(QPoint(0, anchor.height()))))
            return
        act = menu.addAction(widget.text())
        act.setEnabled(widget.isEnabled())
        act.setCheckable(widget.isCheckable())
        if widget.isCheckable():
            act.setChecked(widget.isChecked())
        act.triggered.connect(widget.click)


class ViewportHeaderOverflowController(QObject):
    """Keeps pinned header controls (``view_switch``) at 100% ``sizeHint`` width.

    When a viewport header becomes narrower than the combined width of its controls
    (for example at ``1440×860`` under wide OS/Windows fonts or in Expert mode),
    lower-priority trailing controls are tucked cleanly into a 28 px ``⋯`` overflow
    menu instead of letting Qt's ``QHBoxLayout`` squash ``view_switch`` or clip labels.
    """

    def __init__(
        self,
        header_bar: QFrame,
        entries: tuple[HeaderOverflowEntry, ...],
        *,
        divider_groups: tuple[tuple[QWidget, tuple[QWidget, ...]], ...] = (),
        container_groups: tuple[tuple[QWidget, tuple[QWidget, ...]], ...] = (),
        overflow_parent: QWidget | None = None,
    ) -> None:
        super().__init__(header_bar)
        self._header_bar = header_bar
        self._entries = entries
        self._divider_groups = divider_groups
        self._container_groups = container_groups
        self._container_set = {header_bar, *(c for c, _ in container_groups)}
        self._updating = False
        self._tucked: tuple[HeaderOverflowEntry, ...] = ()

        parent = overflow_parent if overflow_parent is not None else header_bar
        self.overflow_button = StudioOverflowButton(parent)
        self.overflow_menu = QMenu(self.overflow_button)
        self.overflow_menu.aboutToShow.connect(self._rebuild_overflow_menu)
        self.overflow_button.setMenu(self.overflow_menu)
        self.overflow_button.setVisible(False)
        target_layout = parent.layout()
        if isinstance(target_layout, QHBoxLayout):
            target_layout.addWidget(self.overflow_button)
        header_bar.installEventFilter(self)

    @property
    def tucked_entries(self) -> tuple[HeaderOverflowEntry, ...]:
        return self._tucked

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API name
        if watched is self._header_bar and event.type() in (
            QEvent.Type.Resize,
            QEvent.Type.Show,
            QEvent.Type.LayoutRequest,
            QEvent.Type.FontChange,
            QEvent.Type.StyleChange,
        ):
            self.relayout(
                refresh_polish=event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange)
            )
        return super().eventFilter(watched, event)

    @staticmethod
    def _ensure_polished_recursive(widget: QWidget) -> None:
        widget.ensurePolished()
        for child in widget.findChildren(QWidget):
            child.ensurePolished()
        lay = widget.layout()
        if isinstance(lay, QLayout):
            lay.invalidate()

    def _entry_priority(self, entry: HeaderOverflowEntry) -> int:
        return int(entry.priority()) if callable(entry.priority) else int(entry.priority)

    def _sync_companions(self) -> None:
        for divider, members in self._divider_groups:
            divider.setVisible(any(not m.isHidden() for m in members))
        for container, members in self._container_groups:
            container.setVisible(any(not m.isHidden() for m in members))

    def _widget_natural_width(self, widget: QWidget) -> int:
        if widget.isHidden():
            return 0
        if widget in self._container_set:
            lay = widget.layout()
            if isinstance(lay, QHBoxLayout):
                return self._hbox_natural_width(lay)
        return max(widget.sizeHint().width(), widget.minimumSizeHint().width(), 0)

    def _hbox_natural_width(self, layout: QHBoxLayout) -> int:
        margins = layout.contentsMargins()
        total = margins.left() + margins.right()
        visible_count = 0
        spacing = max(0, layout.spacing())
        for idx in range(layout.count()):
            item = layout.itemAt(idx)
            if item is None:
                continue
            child = item.widget()
            if child is None or child.isHidden():
                continue
            total += self._widget_natural_width(child)
            visible_count += 1
        if visible_count > 1:
            total += spacing * (visible_count - 1)
        return total

    def _natural_header_width(self) -> int:
        lay = self._header_bar.layout()
        if not isinstance(lay, QHBoxLayout):
            return 0
        return self._hbox_natural_width(lay)

    def _activate_layouts(self) -> None:
        for container, _ in self._container_groups:
            lay = container.layout()
            if isinstance(lay, QLayout):
                lay.invalidate()
                lay.activate()
        hdr_lay = self._header_bar.layout()
        if isinstance(hdr_lay, QLayout):
            hdr_lay.invalidate()
            hdr_lay.activate()

    def relayout(self, *, refresh_polish: bool = False) -> None:
        if self._updating:
            return
        header = self._header_bar
        if not header.isVisible() or header.width() <= 0:
            return
        self._updating = True
        try:
            if refresh_polish:
                self._ensure_polished_recursive(header)
            desired: list[tuple[int, HeaderOverflowEntry]] = []
            for idx, entry in enumerate(self._entries):
                want = bool(entry.should_show())
                was_hidden = entry.widget.isHidden()
                entry.widget.setVisible(want)
                if want:
                    if was_hidden or refresh_polish:
                        self._ensure_polished_recursive(entry.widget)
                    desired.append((idx, entry))
            self.overflow_button.setVisible(False)
            self._sync_companions()

            avail = header.width()
            if self._natural_header_width() <= avail:
                self._tucked = ()
                self._activate_layouts()
                return

            self.overflow_button.setVisible(True)
            ordered = sorted(
                desired,
                key=lambda pair: (self._entry_priority(pair[1]), pair[0]),
                reverse=True,
            )
            tucked: list[HeaderOverflowEntry] = []
            for _idx, entry in ordered:
                if self._natural_header_width() <= avail:
                    break
                entry.widget.setVisible(False)
                tucked.append(entry)
                self._sync_companions()

            self._tucked = tuple(tucked)
            if not tucked:
                self.overflow_button.setVisible(False)
                self._sync_companions()
            self._activate_layouts()
        finally:
            self._updating = False

    def _rebuild_overflow_menu(self) -> None:
        self.overflow_menu.clear()
        for entry in self._tucked:
            if not entry.should_show():
                continue
            if entry.populate_menu is not None:
                entry.populate_menu(self.overflow_menu, self.overflow_button)
            else:
                _default_populate_overflow_action(entry.widget, self.overflow_menu, self.overflow_button)


def build_viewport_2d_header_overflow(
    header_bar: QFrame,
    layers_bar: QFrame,
    *,
    overlays_button: QWidget,
    sym_divider: QWidget,
    symmetry_button: QWidget,
    fix_symmetry_button: QWidget,
    snap_button: QWidget,
    show_fix_symmetry: Callable[[], bool],
    z_cutaway_button: QWidget | None = None,
) -> ViewportHeaderOverflowController:
    """Wire responsive overflow onto the 2D ``MapEditor`` header bar."""

    entries_list: list[HeaderOverflowEntry] = [
        HeaderOverflowEntry(snap_button, priority=40),
        HeaderOverflowEntry(fix_symmetry_button, priority=35, should_show=show_fix_symmetry),
        HeaderOverflowEntry(symmetry_button, priority=30),
    ]
    container_widgets: list[QWidget] = [overlays_button, symmetry_button, fix_symmetry_button, snap_button]
    if z_cutaway_button is not None:
        entries_list.append(HeaderOverflowEntry(z_cutaway_button, priority=25))
        container_widgets.insert(0, z_cutaway_button)
    return ViewportHeaderOverflowController(
        header_bar,
        tuple(entries_list),
        divider_groups=((sym_divider, (symmetry_button, fix_symmetry_button, snap_button)),),
        container_groups=((layers_bar, tuple(container_widgets)),),
        overflow_parent=layers_bar,
    )


def build_viewport_3d_header_overflow(
    viewport: QWidget,
    *,
    is_drive_mode: Callable[[], bool],
    show_fix_symmetry: Callable[[], bool],
) -> ViewportHeaderOverflowController:
    """Wire responsive overflow onto the 3D ``TerrainViewport3D`` header bar."""

    playtest_bar = viewport.playtest_bar
    playtest_segment = playtest_bar.mode_segment_frame
    playtest_buttons = tuple(playtest_bar._buttons.values())
    vehicle_button = playtest_bar.vehicle_button

    def _populate_playtest_modes(menu: QMenu, _anchor: QToolButton) -> None:
        for btn in playtest_buttons:
            act = menu.addAction(f"Mode: {btn.text()}")
            act.setCheckable(True)
            act.setChecked(btn.isChecked())
            act.triggered.connect(btn.click)

    entries_list: list[HeaderOverflowEntry] = [
        HeaderOverflowEntry(vehicle_button, priority=lambda: 15 if is_drive_mode() else 50),
        HeaderOverflowEntry(viewport.snap_button, priority=40),
        HeaderOverflowEntry(viewport.fix_symmetry_button, priority=35, should_show=show_fix_symmetry),
        HeaderOverflowEntry(viewport.symmetry_button, priority=30),
    ]
    z_cut_btn = getattr(viewport, "z_cutaway_button", None)
    if z_cut_btn is not None:
        entries_list.append(HeaderOverflowEntry(z_cut_btn, priority=25))
    ortho_strip = getattr(viewport, "ortho_grid_strip", None)
    if ortho_strip is not None:
        def _populate_ortho_modes(menu: QMenu, _anchor: QToolButton) -> None:
            for mode_key, btn in ortho_strip.ortho_buttons.items():
                act = menu.addAction(f"Camera: {btn.text()}")
                act.setCheckable(True)
                act.setChecked(btn.isChecked())
                act.triggered.connect(btn.click)

        entries_list.append(HeaderOverflowEntry(ortho_strip, priority=28, populate_menu=_populate_ortho_modes))
    entries_list.extend(
        (
            HeaderOverflowEntry(viewport.in_game_button, priority=20),
            HeaderOverflowEntry(playtest_segment, priority=10, populate_menu=_populate_playtest_modes),
        )
    )
    controls_widgets: list[QWidget] = [
        viewport.in_game_button,
        viewport.z_scale_warn_pill,
    ]
    if ortho_strip is not None:
        controls_widgets.append(ortho_strip)
    if z_cut_btn is not None:
        controls_widgets.append(z_cut_btn)
    controls_widgets.extend(
        (
            viewport.overlays_button,
            viewport.symmetry_button,
            viewport.fix_symmetry_button,
            viewport.snap_button,
        )
    )
    return ViewportHeaderOverflowController(
        viewport.header_bar,
        tuple(entries_list),
        divider_groups=(
            (viewport._playtest_divider, (playtest_segment, vehicle_button)),
            (viewport._in_game_divider, (viewport.in_game_button,)),
            (viewport._sym_divider, (viewport.symmetry_button, viewport.fix_symmetry_button, viewport.snap_button)),
        ),
        container_groups=(
            (playtest_bar, (playtest_segment, vehicle_button)),
            (viewport.controls_bar, tuple(controls_widgets)),
        ),
        overflow_parent=viewport.controls_bar,
    )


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
    padding: 0px 5px;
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
    padding: 0px 5px;
    color: {HEADER_TEXT_INACTIVE};
    font-size: 8.8pt;
    font-weight: 500;
}}
QToolButton#mapLayerButton[dropdown="true"] {{
    padding: 0px 15px 0px 5px;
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
    padding: 0px 15px 0px 5px;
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
    width: 14px;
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
    "HEADER_GROUP_SPACING",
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
    "HeaderOverflowEntry",
    "StudioDropdownButton",
    "StudioOverflowButton",
    "ViewportHeaderBar",
    "ViewportHeaderOverflowController",
    "apply_header_control_height",
    "build_viewport_2d_header_overflow",
    "build_viewport_3d_header_overflow",
    "build_viewport_header_stylesheet",
    "configure_viewport_header_bar",
    "create_header_divider",
    "format_elevation_scale_label",
    "paint_header_chevron",
    "style_segment_group_frame",
]
