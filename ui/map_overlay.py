"""Floating controls drawn on top of the map editor (D-142, D-146).

Tools, view switch (Layout / Terrain / 3D), overlay layer toggles, symmetry switch,
contextual tool options, cursor HUD, and hints live on the map itself instead of a
cluttered sidebar.  The terrain shading is display-only: it reads the exact retained
HeightField and never feeds back into core or export.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QActionGroup, QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from core import SymmetryFixOptions, SymmetryStrategy

from .branding import BE_BLUE, NF_RED, RESOURCE_GREEN, ui_icon
from .map_layers import MapOverlayFlags, SNAP_STEPS_HU, SymmetryMode
from .tool_groups import (
    TOOL_GROUPS,
    TOOL_GROUP_BY_ID,
    ToolGroupId,
    ToolGroupMemory,
    escape_qt_mnemonic,
    is_group_available,
    is_tool_available,
    tool_group_for,
)
from .tool_options_bar import MapToolOptionsBar, texture_paint_labels_for_style
from .tool_submode_bar import ToolRailSubmodeDrawer
from .tools import EditorTool

SIDEBAR_TOOLS: tuple[EditorTool, ...] = tuple(
    tool for tool in EditorTool if tool is not EditorTool.DELETE
)

# (title, shortcut, how-to) per tool.
TOOL_INFO: dict[EditorTool, tuple[str, str, str]] = {
    EditorTool.SELECT: (
        "Select / move",
        "V",
        "Click to select, drag to move. Selected objects show contextual options & Delete (Del / X) in the bottom bar.",
    ),
    EditorTool.BE_BASE: ("BE base", "B", "Click on the map to place or move the Brenodi Empire base."),
    EditorTool.NF_BASE: ("NF base", "N", "Click on the map to place or move the Northern Faction base."),
    EditorTool.RESOURCE: ("Resource", "R", "Click on the map to place a resource point (refinery spot)."),
    EditorTool.BUILD_PLOT: ("Build plot", "P", "Click on the map to place a flat build pad for barracks, VF or outposts."),
    EditorTool.PROP: (
        "Place prop",
        "O",
        "Place single props (with 3D VPK Picker), spray prop clusters, erase foliage or draw polygon forest/rock/exclusion zones.",
    ),
    EditorTool.STRUCTURE: (
        "Structure prefab",
        "U",
        "Place symmetry-aware Tank Bridges, Fortified Bunkers, and Retaining Walls (func_detail + props). Q/E rotates 15°.",
    ),
    EditorTool.MAIN_ROUTE: (
        "Main route",
        "M",
        "Click anywhere (or snap to a base, resource or route) to draw a main lane or ramp. Double-click or press Enter to finish freely.",
    ),
    EditorTool.SIDE_ROUTE: (
        "Side route",
        "S",
        "Click anywhere (or snap to a base, resource or route) to draw a flank lane or plateau ramp. Double-click or press Enter to finish freely.",
    ),
    EditorTool.CURVE_ROUTE: (
        "Curve route",
        "C",
        "Drag any route line in any direction to bend it smoothly. [ / ] changes bend size.",
    ),
    EditorTool.WALKABILITY_ZONE: (
        "Block zones",
        "Z",
        "Paint invisible tools/toolsclip block zones without raising terrain (or drag boxes over buildings & roofs on loaded VMF/city maps).",
    ),
    EditorTool.SCULPT: (
        "Sculpt terrain",
        "T",
        "Raise, lower, flatten, smooth, build plateaus, grade tank-drivable ramps (A→B) or add local roughen relief. [ / ] changes brush size.",
    ),
    EditorTool.TEXTURE_PAINT: (
        "Paint textures",
        "K",
        "Paint Cliff/Rock, restore Grass/Floor, paint Dirt/Gravel or Erase Paint non-destructively (no terrain rebuild). [ / ] changes size.",
    ),
    EditorTool.MEASURE: (
        "Measure / sightline",
        "L",
        "Drag between two points to measure distance, height change, max slope and line of sight.",
    ),
    EditorTool.BUILDING_VISUALIZER: (
        "Building visualizer",
        "H",
        "Preview real Empires 2.39 BE/NF building collision hulls with live Green/Red fit checks (slope, clearance, routes, water, obstacles). Q/E rotates 15°; click pins a ghost.",
    ),
    EditorTool.ARTILLERY_RANGE: (
        "Artillery range",
        "Y",
        "Display all 4 Empires artillery cannon range rings (Small, Med, HE, Ranged; sv_gravity 800, 15°–85°). Click to pin firing positions; toggle Terrain ΔZ for elevation-compensated reach.",
    ),
    EditorTool.DELETE: ("Delete", "X", "Click any base, resource, build plot, prop, junction or route to delete it."),
}

# Compact plain-English rail labels so every tool is readable without hovering.
TOOL_SHORT_LABELS: dict[EditorTool, str] = {
    EditorTool.SELECT: "Select",
    EditorTool.BE_BASE: "BE Base",
    EditorTool.NF_BASE: "NF Base",
    EditorTool.RESOURCE: "Resource",
    EditorTool.BUILD_PLOT: "Build Plot",
    EditorTool.PROP: "Place Prop",
    EditorTool.STRUCTURE: "Structures",
    EditorTool.MAIN_ROUTE: "Main Route",
    EditorTool.SIDE_ROUTE: "Side Route",
    EditorTool.CURVE_ROUTE: "Curve Route",
    EditorTool.WALKABILITY_ZONE: "Block Zones",
    EditorTool.SCULPT: "Sculpt",
    EditorTool.TEXTURE_PAINT: "Paint Tex",
    EditorTool.MEASURE: "Measure",
    EditorTool.BUILDING_VISUALIZER: "Build Check",
    EditorTool.ARTILLERY_RANGE: "Artillery",
    EditorTool.DELETE: "Delete",
}

VIEW_LAYOUT = "layout"
VIEW_TERRAIN = "terrain"
VIEW_TOPO = "topo"
VIEW_3D = "3d"

_BE = QColor(BE_BLUE)
_NF = QColor(NF_RED)
_RESOURCE = QColor(RESOURCE_GREEN)
_INK = QColor("#cfd4dc")
_INK_MUTED = QColor("#8e95a3")


def tool_icon(tool: EditorTool, size: int = 20) -> QIcon:
    """Unified 1.5px monochrome vector tool icon with subtle BE/NF/Resource semantic pips."""

    dpr = 2
    pixmap = QPixmap(size * dpr, size * dpr)
    pixmap.fill(Qt.GlobalColor.transparent)
    pixmap.setDevicePixelRatio(float(dpr))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 16.0, size / 16.0)

    stroke = QPen(_INK, 1.45, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(stroke)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    if tool is EditorTool.SELECT:
        arrow = QPolygonF([
            QPointF(4.2, 2.4),
            QPointF(4.2, 13.0),
            QPointF(7.0, 10.2),
            QPointF(9.1, 13.8),
            QPointF(10.6, 13.0),
            QPointF(8.5, 9.5),
            QPointF(12.2, 9.5),
        ])
        painter.drawPolygon(arrow)
    elif tool in (EditorTool.BE_BASE, EditorTool.NF_BASE):
        colour = _BE if tool is EditorTool.BE_BASE else _NF
        diamond = QPolygonF([QPointF(8.0, 2.3), QPointF(13.5, 8.0), QPointF(8.0, 13.7), QPointF(2.5, 8.0)])
        fill = QColor(colour)
        fill.setAlpha(48)
        painter.setBrush(fill)
        painter.setPen(QPen(colour, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.drawPolygon(diamond)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(colour)
        painter.drawEllipse(QPointF(8.0, 8.0), 2.0, 2.0)
    elif tool is EditorTool.RESOURCE:
        fill = QColor(_RESOURCE)
        fill.setAlpha(38)
        painter.setBrush(fill)
        painter.setPen(QPen(_INK, 1.4))
        painter.drawEllipse(QPointF(8.0, 8.0), 4.8, 4.8)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_RESOURCE)
        painter.drawEllipse(QPointF(8.0, 8.0), 2.1, 2.1)
    elif tool is EditorTool.BUILD_PLOT:
        painter.setPen(QPen(_INK_MUTED, 1.35, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap))
        painter.drawRoundedRect(QRectF(2.5, 2.5, 11.0, 11.0), 1.8, 1.8)
        painter.setPen(stroke)
        painter.drawRect(QRectF(5.8, 5.8, 4.4, 4.4))
    elif tool is EditorTool.PROP:
        painter.drawPolygon(QPolygonF([QPointF(8.0, 2.2), QPointF(12.2, 7.8), QPointF(9.6, 7.8), QPointF(12.8, 11.8), QPointF(3.2, 11.8), QPointF(6.4, 7.8), QPointF(3.8, 7.8)]))
        painter.drawLine(QPointF(8.0, 11.8), QPointF(8.0, 14.0))
    elif tool is EditorTool.STRUCTURE:
        # Clean bridge/arch + deck silhouette
        painter.drawLine(QPointF(2.0, 6.4), QPointF(14.0, 6.4))
        painter.drawLine(QPointF(2.0, 4.4), QPointF(14.0, 4.4))
        painter.drawLine(QPointF(4.2, 6.4), QPointF(4.2, 12.8))
        painter.drawLine(QPointF(11.8, 6.4), QPointF(11.8, 12.8))
        arch = QPainterPath(QPointF(4.2, 11.8))
        arch.quadTo(QPointF(8.0, 6.8), QPointF(11.8, 11.8))
        painter.drawPath(arch)
    elif tool is EditorTool.MAIN_ROUTE:
        path = QPainterPath(QPointF(2.4, 12.6))
        path.cubicTo(QPointF(5.6, 3.2), QPointF(10.4, 13.0), QPointF(13.6, 3.4))
        painter.setPen(QPen(_INK, 2.1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawPath(path)
    elif tool is EditorTool.SIDE_ROUTE:
        path = QPainterPath(QPointF(2.4, 12.6))
        path.cubicTo(QPointF(5.6, 3.2), QPointF(10.4, 13.0), QPointF(13.6, 3.4))
        painter.setPen(QPen(_INK_MUTED, 1.5, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap))
        painter.drawPath(path)
    elif tool is EditorTool.CURVE_ROUTE:
        path = QPainterPath(QPointF(2.6, 12.0))
        path.cubicTo(QPointF(5.2, 2.8), QPointF(10.6, 13.2), QPointF(13.4, 4.0))
        painter.drawPath(path)
        painter.setBrush(QColor("#1c1d20"))
        painter.setPen(QPen(QColor(BE_BLUE), 1.5))
        painter.drawEllipse(QPointF(8.0, 8.0), 2.0, 2.0)
    elif tool is EditorTool.WALKABILITY_ZONE:
        painter.drawPolygon(QPolygonF([QPointF(2.4, 11.8), QPointF(4.8, 4.2), QPointF(11.4, 4.2), QPointF(13.6, 11.8)]))
        painter.drawPolyline(QPolygonF([QPointF(5.8, 8.2), QPointF(7.4, 9.8), QPointF(10.6, 6.4)]))
    elif tool is EditorTool.SCULPT:
        ridge = QPainterPath(QPointF(2.0, 12.6))
        ridge.cubicTo(QPointF(4.8, 12.6), QPointF(5.6, 6.8), QPointF(8.0, 6.8))
        ridge.cubicTo(QPointF(10.4, 6.8), QPointF(11.2, 12.6), QPointF(14.0, 12.6))
        painter.drawPath(ridge)
        painter.drawLine(QPointF(8.0, 2.2), QPointF(8.0, 5.4))
        painter.drawPolyline(QPolygonF([QPointF(6.2, 3.9), QPointF(8.0, 2.2), QPointF(9.8, 3.9)]))
    elif tool is EditorTool.TEXTURE_PAINT:
        painter.drawLine(QPointF(3.2, 12.8), QPointF(9.4, 6.6))
        tip = QPainterPath(QPointF(9.0, 6.2))
        tip.cubicTo(QPointF(10.8, 3.2), QPointF(13.2, 2.6), QPointF(13.4, 3.4))
        tip.cubicTo(QPointF(13.8, 5.2), QPointF(11.8, 7.2), QPointF(9.6, 7.0))
        painter.setBrush(QColor("#e0ad5c"))
        painter.drawPath(tip)
    elif tool is EditorTool.MEASURE:
        painter.drawLine(QPointF(3.0, 13.0), QPointF(13.0, 3.0))
        painter.setBrush(_INK)
        painter.drawEllipse(QPointF(3.3, 12.7), 1.5, 1.5)
        painter.drawEllipse(QPointF(12.7, 3.3), 1.5, 1.5)
    elif tool is EditorTool.BUILDING_VISUALIZER:
        # Rotated blueprint building hull with subtle green fit corner pip
        painter.setPen(QPen(_INK_MUTED, 1.15, Qt.PenStyle.DashLine))
        painter.drawRoundedRect(QRectF(2.0, 3.2, 12.0, 9.6), 1.4, 1.4)
        painter.setPen(stroke)
        painter.drawRect(QRectF(4.0, 5.2, 8.0, 5.6))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#35d07f"))
        painter.drawEllipse(QPointF(12.4, 4.0), 1.9, 1.9)
    elif tool is EditorTool.ARTILLERY_RANGE:
        # Concentric ballistic range rings + center crosshair pip
        painter.setPen(QPen(QColor("#f25c66"), 1.25))
        painter.drawEllipse(QPointF(8.0, 8.0), 6.1, 6.1)
        painter.setPen(QPen(QColor("#56a8f5"), 1.25))
        painter.drawEllipse(QPointF(8.0, 8.0), 3.7, 3.7)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#f59f45"))
        painter.drawEllipse(QPointF(8.0, 8.0), 1.5, 1.5)
    elif tool is EditorTool.DELETE:
        painter.setPen(QPen(_NF, 1.75, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(4.2, 4.2), QPointF(11.8, 11.8))
        painter.drawLine(QPointF(11.8, 4.2), QPointF(4.2, 11.8))
    painter.end()
    return QIcon(pixmap)


def terrain_shade_rgb(values: np.ndarray) -> np.ndarray:
    """Colour-ramped hillshade of a height grid; row 0 = south, returned image row 0 = north."""

    heights = np.asarray(values, dtype=np.float64)
    low, high = float(heights.min()), float(heights.max())
    span = high - low
    normalized = np.zeros_like(heights) if span <= 0 else (heights - low) / span
    # Light from the north-west, slope exaggerated relative to the grid so relief reads at map scale.
    gy, gx = np.gradient(heights)
    scale = 1.6 / max(span, 1.0) * max(heights.shape)
    nx, ny = -gx * scale, -gy * scale
    light = np.array([-0.55, 0.55, 0.63])
    light /= np.linalg.norm(light)
    shade = (nx * light[0] + ny * light[1] + light[2]) / np.sqrt(nx * nx + ny * ny + 1.0)
    shade = np.clip(0.55 + 0.5 * shade, 0.0, 1.1)
    # Ramp: canyon floor (warm earth) → slopes (olive) → high rock (light grey).
    stops = np.array([0.0, 0.35, 0.7, 1.0])
    colours = np.array([[150, 122, 86], [128, 126, 88], [140, 136, 126], [205, 204, 198]], dtype=np.float64)
    rgb = np.stack([np.interp(normalized, stops, colours[:, channel]) for channel in range(3)], axis=-1)
    rgb *= shade[..., None]
    return np.ascontiguousarray(np.flipud(np.clip(rgb, 0, 255).astype(np.uint8)))


class _FloatingFrame(QFrame):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("mapOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)


class MapToolPalette(_FloatingFrame):
    """Vertical 8-group core tool palette: floating icon strip or docked labeled rail."""

    tool_selected = Signal(object)
    collapsed_changed = Signal(bool)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        labeled: bool = False,
        collapsible: bool = False,
    ):
        super().__init__(parent)
        self._labeled = bool(labeled)
        self._collapsible = bool(collapsible)
        self._collapsed = not self._labeled
        self._memory = ToolGroupMemory()
        self._active_group: ToolGroupId | None = ToolGroupId.SELECT
        self._allowed_tools: frozenset[EditorTool] | None = None
        self._visible_tools: frozenset[EditorTool] | None = None
        self._category_labels: list[QLabel] = []
        self._key_labels: dict[ToolGroupId, QLabel] = {}
        self._header_title: QLabel | None = None
        self.collapse_button: QToolButton | None = None
        self.submode_drawers: dict[ToolGroupId, ToolRailSubmodeDrawer] = {}
        self.submode_buttons: dict[str, QToolButton] = {}
        self.team_buttons: dict[str, QToolButton] = {}

        if self._labeled:
            self.setObjectName("toolRail")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6 if self._labeled else 4, 6 if self._labeled else 4, 6 if self._labeled else 4, 6 if self._labeled else 4)
        layout.setSpacing(2)

        if self._labeled:
            header = QHBoxLayout()
            header.setContentsMargins(4, 2, 2, 6)
            header.setSpacing(4)
            self._header_title = QLabel("TOOLS", self)
            self._header_title.setObjectName("toolRailHeader")
            header.addWidget(self._header_title, 1)
            if self._collapsible:
                btn = QToolButton(self)
                btn.setObjectName("toolRailToggle")
                btn.setIcon(ui_icon("collapse_left", 14))
                btn.setIconSize(QSize(14, 14))
                btn.setFixedSize(24, 24)
                btn.setToolTip("Collapse tool rail to icons only")
                btn.clicked.connect(lambda: self.set_collapsed(not self._collapsed))
                header.addWidget(btn)
                self.collapse_button = btn
            layout.addLayout(header)
            header_sep = QFrame(self)
            header_sep.setObjectName("mapOverlaySeparator")
            header_sep.setFixedHeight(1)
            layout.addWidget(header_sep)

        self.group_buttons: dict[ToolGroupId, QToolButton] = {}
        self.buttons: dict[ToolGroupId, QToolButton] = self.group_buttons
        group = QButtonGroup(self)
        group.setExclusive(True)
        for spec in TOOL_GROUPS:
            if self._labeled and spec.category is not None:
                sep = QFrame(self)
                sep.setObjectName("mapOverlaySeparator")
                sep.setFixedHeight(1)
                layout.addWidget(sep)
                cat = QLabel(spec.category, self)
                cat.setObjectName("toolCategoryLabel")
                layout.addWidget(cat)
                self._category_labels.append(cat)
            elif not self._labeled and spec.category is not None:
                separator = QFrame(self)
                separator.setObjectName("mapOverlaySeparator")
                separator.setFixedHeight(1)
                layout.addWidget(separator)

            button = QToolButton(self)
            button.setObjectName("mapToolRailButton" if self._labeled else "mapToolButton")
            button.setAccessibleName(spec.label)
            button.setIcon(tool_icon(spec.default_tool))
            button.setIconSize(QSize(18 if self._labeled else 20, 18 if self._labeled else 20))
            button.setCheckable(True)
            button.setToolTip(
                f"<b>{spec.label.replace('&', '&amp;')}</b> &nbsp;<span style='color:#93a3ad'>({spec.shortcut})</span><br>{spec.description}"
            )
            button.clicked.connect(lambda _checked=False, gid=spec.group_id: self._on_group_clicked(gid))
            if self._labeled:
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
                button.setText(f" {escape_qt_mnemonic(spec.label)}")
                button.setMinimumHeight(30)
                button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                btn_layout = QHBoxLayout(button)
                btn_layout.setContentsMargins(0, 0, 7, 0)
                btn_layout.addStretch(1)
                key_lbl = QLabel(spec.shortcut, button)
                key_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
                key_lbl.setStyleSheet("color: #666c78; font-family: monospace; font-size: 8.5pt; background: transparent;")
                btn_layout.addWidget(key_lbl)
                self._key_labels[spec.group_id] = key_lbl
            else:
                button.setFixedSize(34, 34)
            group.addButton(button)
            layout.addWidget(button)
            self.group_buttons[spec.group_id] = button

            if spec.is_multi_tool:
                drawer = ToolRailSubmodeDrawer(spec, self)
                drawer.tool_selected.connect(self.tool_selected)
                if self._labeled:
                    layout.addWidget(drawer)
                self.submode_drawers[spec.group_id] = drawer
                self.submode_buttons.update(drawer.submode_buttons)
                if drawer.team_buttons:
                    self.team_buttons.update(drawer.team_buttons)

        if self._labeled:
            layout.addStretch(1)
            self.set_collapsed(False)
        else:
            self.adjustSize()
        self.set_current(EditorTool.SELECT)

    def _on_group_clicked(self, group_id: ToolGroupId) -> None:
        target = self._memory.resolve_tool_for_group(group_id, self._allowed_tools, self._visible_tools)
        if target is not None:
            self.tool_selected.emit(target)

    @property
    def collapsed(self) -> bool:
        return self._collapsed

    def set_collapsed(self, collapsed: bool) -> None:
        if not self._labeled:
            return
        self._collapsed = bool(collapsed)
        if self._header_title is not None:
            self._header_title.setVisible(not self._collapsed)
        if self.collapse_button is not None:
            self.collapse_button.setIcon(ui_icon("collapse_right" if self._collapsed else "collapse_left", 14))
            self.collapse_button.setToolTip(
                "Expand tool rail with tool names" if self._collapsed else "Collapse tool rail to icons only"
            )
        for cat in self._category_labels:
            cat.setVisible(not self._collapsed)
        for gid, button in self.group_buttons.items():
            key_lbl = self._key_labels.get(gid)
            if self._collapsed:
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
                button.setText("")
                button.setFixedSize(34, 30)
                if key_lbl is not None:
                    key_lbl.setVisible(False)
            else:
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
                button.setText(f" {escape_qt_mnemonic(TOOL_GROUP_BY_ID[gid].label)}")
                button.setMinimumSize(148, 29)
                button.setMaximumSize(16777215, 30)
                if key_lbl is not None:
                    key_lbl.setVisible(True)
        self._sync_drawer_visibility()
        self.setFixedWidth(48 if self._collapsed else 168)
        self.collapsed_changed.emit(self._collapsed)

    def _sync_drawer_visibility(self) -> None:
        for gid, drawer in self.submode_drawers.items():
            show = (
                self._labeled
                and not self._collapsed
                and gid is self._active_group
                and drawer.has_available_submodes()
            )
            drawer.setVisible(show)

    def is_submode_enabled(self, tool: EditorTool) -> bool:
        gid = tool_group_for(tool)
        if gid is not None and gid in self.submode_drawers:
            return self.submode_drawers[gid].is_tool_enabled(tool)
        return is_tool_available(tool, self._allowed_tools, self._visible_tools)

    def active_submode_drawer(self) -> ToolRailSubmodeDrawer | None:
        if self._active_group is None:
            return None
        drawer = self.submode_drawers.get(self._active_group)
        return drawer if (drawer is not None and drawer.isVisible()) else None

    def button_for_group(self, group_id: ToolGroupId) -> QToolButton:
        return self.group_buttons[group_id]

    def button_for_tool(self, tool: EditorTool) -> QToolButton | None:
        gid = tool_group_for(tool)
        return self.group_buttons.get(gid) if gid is not None else None

    def active_group(self) -> ToolGroupId | None:
        for gid, btn in self.group_buttons.items():
            if btn.isChecked():
                return gid
        return None

    def remembered_tool(self, group_id: ToolGroupId) -> EditorTool:
        return self._memory.remembered_tool(group_id)

    def resolve_fallback_tool(self, current_tool: EditorTool) -> EditorTool:
        return self._memory.resolve_active_tool_after_gating_change(
            current_tool,
            self._allowed_tools,
            self._visible_tools,
        )

    def set_current(self, tool: EditorTool) -> None:
        gid = self._memory.record_tool(tool)
        self._active_group = gid
        btn = self.group_buttons.get(gid) if gid is not None else None
        if btn is not None:
            was = btn.blockSignals(True)
            btn.setChecked(True)
            btn.blockSignals(was)
        drawer = self.submode_drawers.get(gid) if gid is not None else None
        if drawer is not None:
            drawer.sync_for_tool(tool)
        self._sync_drawer_visibility()

    def set_enabled_tools(
        self,
        allowed: frozenset[EditorTool] | None,
        *,
        visible: frozenset[EditorTool] | None = None,
    ) -> None:
        """Enable/show each of the 8 core tool groups iff at least one sub-mode is available."""
        self._allowed_tools = allowed
        self._visible_tools = visible
        for gid, button in self.group_buttons.items():
            enabled = is_group_available(gid, allowed, visible)
            shown = is_group_available(gid, None, visible)
            button.setEnabled(enabled)
            button.setVisible(shown)
        for drawer in self.submode_drawers.values():
            drawer.set_allowed_tools(allowed, visible=visible)
        self._sync_drawer_visibility()


class PopoverToggleRow(QToolButton):
    """Studio-style popover row: left-aligned title + subtitle and a crisp right-side toggle switch."""

    def __init__(
        self,
        title: str,
        subtitle: str = "",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._title = title
        self._subtitle = subtitle
        self._hovered = False
        self.setCheckable(True)
        self.setText(title.replace("&", "&&"))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(286)
        self.setFixedHeight(44 if subtitle else 30)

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

        rect = QRectF(2.0, 1.0, max(1.0, self.width() - 4.0), max(1.0, self.height() - 2.0))
        enabled = self.isEnabled()
        checked = self.isChecked()

        # Subtle neutral hover highlight (no bulky blue outline box)
        if enabled and self._hovered:
            bg_path = QPainterPath()
            bg_path.addRoundedRect(rect, 4.0, 4.0)
            painter.fillPath(bg_path, QColor("#262930"))

        # Right-aligned pill toggle switch (30 x 16 px)
        sw_w, sw_h = 30.0, 16.0
        sw_x = rect.right() - sw_w - 8.0
        sw_y = rect.center().y() - sw_h / 2.0
        sw_rect = QRectF(sw_x, sw_y, sw_w, sw_h)
        track_path = QPainterPath()
        track_path.addRoundedRect(sw_rect, sw_h / 2.0, sw_h / 2.0)

        if not enabled:
            painter.fillPath(track_path, QColor("#1f2126"))
            painter.setPen(QPen(QColor("#2c2f36"), 1.0))
            painter.drawPath(track_path)
            knob_color = QColor("#4d525e")
        elif checked:
            painter.fillPath(track_path, QColor("#5c9ce6"))
            knob_color = QColor("#ffffff")
        else:
            painter.fillPath(track_path, QColor("#272a31"))
            painter.setPen(QPen(QColor("#3d414b"), 1.0))
            painter.drawPath(track_path)
            knob_color = QColor("#8e95a3")

        knob_d = 12.0
        knob_x = (sw_rect.right() - knob_d - 2.0) if (checked and enabled) else (sw_rect.left() + 2.0)
        knob_y = sw_rect.center().y() - knob_d / 2.0
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(knob_color)
        painter.drawEllipse(QRectF(knob_x, knob_y, knob_d, knob_d))

        # Left-aligned title + subtitle (plain Qt.TextSingleLine, never interprets '&' as mnemonic)
        text_left = rect.left() + 10.0
        text_right = sw_x - 12.0
        text_w = max(10.0, text_right - text_left)

        title_font = QFont(self.font())
        title_font.setPointSizeF(9.2)
        title_font.setWeight(QFont.Weight.DemiBold if (checked and enabled) else QFont.Weight.Medium)
        painter.setFont(title_font)
        painter.setPen(QColor("#f3f4f6" if (checked and enabled) else ("#d2d6de" if enabled else "#5b606b")))

        flags = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextSingleLine
        if self._subtitle:
            title_rect = QRectF(text_left, rect.top() + 5.0, text_w, 17.0)
            painter.drawText(title_rect, flags, self._title)

            sub_font = QFont(self.font())
            sub_font.setPointSizeF(8.0)
            painter.setFont(sub_font)
            painter.setPen(QColor("#848a96" if enabled else "#4b4f59"))
            sub_rect = QRectF(text_left, rect.top() + 22.0, text_w, 16.0)
            painter.drawText(sub_rect, flags, self._subtitle)
        else:
            painter.drawText(QRectF(text_left, rect.top(), text_w, rect.height()), flags, self._title)

        painter.end()


def add_popover_section(menu: QMenu, title: str, first: bool = False) -> None:
    """Insert a subtle uppercase section heading into a viewport popover menu."""

    if not first:
        menu.addSeparator()
    label = QLabel(title, menu)
    label.setObjectName("popoverSectionTitle")
    act = QWidgetAction(menu)
    act.setDefaultWidget(label)
    menu.addAction(act)


def add_popover_toggle_row(
    menu: QMenu,
    *,
    title: str,
    subtitle: str = "",
    tooltip: str = "",
    checked: bool = False,
) -> QToolButton:
    """Add a studio-style toggle-switch row with left-aligned title & subtitle to a popover menu."""

    btn = PopoverToggleRow(title=title, subtitle=subtitle, parent=menu)
    btn.setChecked(checked)
    btn.setToolTip(tooltip or subtitle)
    act = QWidgetAction(menu)
    act.setDefaultWidget(btn)
    menu.addAction(act)
    return btn


class MapViewSwitch(_FloatingFrame):
    """Segmented Layout / Terrain / 3D switch plus Fit (docked in header or floating)."""

    view_selected = Signal(str)
    fit_requested = Signal()

    def __init__(self, parent: QWidget | None = None, *, docked: bool = False):
        super().__init__(parent)
        self.setProperty("docked", docked)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0 if docked else 4, 0 if docked else 4, 0 if docked else 4, 0 if docked else 4)
        outer.setSpacing(6)

        seg_frame = QFrame(self)
        seg_frame.setObjectName("viewportSegmentGroup")
        seg_layout = QHBoxLayout(seg_frame)
        seg_layout.setContentsMargins(2, 2, 2, 2)
        seg_layout.setSpacing(2)

        group = QButtonGroup(self)
        group.setExclusive(True)
        self.buttons: dict[str, QToolButton] = {}
        for key, title, tip in (
            (VIEW_LAYOUT, "Layout", "Only bases, routes, resources and build plots (1)."),
            (VIEW_TERRAIN, "Terrain", "Generated terrain under the layout – exact exported heights (2)."),
            (VIEW_TOPO, "Topo", "Cartographic topographic map: hypsometric relief, adaptive contours, water bathymetry, peaks & sector grid (3)."),
            (VIEW_3D, "3D", "Interactive 3D OpenGL view of the exported terrain, sky and props (4)."),
        ):
            button = QToolButton(seg_frame)
            button.setObjectName("mapSegmentButton")
            button.setText(title)
            button.setToolTip(tip)
            button.setCheckable(True)
            button.clicked.connect(lambda _checked=False, chosen=key: self.view_selected.emit(chosen))
            group.addButton(button)
            seg_layout.addWidget(button)
            self.buttons[key] = button
        outer.addWidget(seg_frame)

        self.fit_button = QToolButton(self)
        self.fit_button.setObjectName("mapLayerButton")
        self.fit_button.setText("Fit")
        self.fit_button.setToolTip("Show the whole map (F). Mouse wheel zooms, middle/right drag pans.")
        self.fit_button.clicked.connect(self.fit_requested)
        outer.addWidget(self.fit_button)

        self.buttons[VIEW_LAYOUT].setChecked(True)
        self.adjustSize()

    def set_view(self, view: str, terrain_available: bool) -> None:
        self.buttons[VIEW_TERRAIN].setEnabled(terrain_available)
        self.buttons[VIEW_TOPO].setEnabled(terrain_available)
        self.buttons[VIEW_3D].setEnabled(terrain_available)
        if view in self.buttons:
            self.buttons[view].setChecked(True)


class FixSymmetryMenuButton(QToolButton):
    """1-click structure-preserving 'Fix Sym' button with strategy/axis/scope dropdown (D-165)."""

    fix_requested = Signal(object)  # SymmetryFixOptions

    _BUTTON_LABELS: dict[SymmetryMode, str] = {
        SymmetryMode.OFF: "Fix Sym",
        SymmetryMode.POINT_180: "Fix: 180°",
        SymmetryMode.MIRROR_X: "Fix: ↔ X",
        SymmetryMode.MIRROR_Y: "Fix: ↕ Y",
        SymmetryMode.QUAD_XY: "Fix: 4-Way",
    }

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("mapLayerSplitButton")
        self.setText("Fix Sym")
        self.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.setToolTip(
            "Fix map symmetry without destroying layout structure (1-click balances both sides; "
            "click arrow for 4-Way Straighten, Mirror BE→NF / NF→BE, axis & scope options)."
        )
        self._status_provider: Callable[[SymmetryMode], str] | None = None
        self._axis_mode = SymmetryMode.OFF

        self._menu = QMenu(self)
        add_popover_section(self._menu, "SYMMETRY CHECK", first=True)
        self._status_action = self._menu.addAction("Checking symmetry…")
        self._status_action.setEnabled(False)

        add_popover_section(self._menu, "FIX ACTION")
        self._act_balance = self._menu.addAction("Balance Both Sides (Preserve Structure)")
        self._act_balance.triggered.connect(lambda: self._emit_fix(SymmetryStrategy.BALANCE_BOTH))
        self._act_straighten_4way = self._menu.addAction("Straighten 4-Way (↔ X + ↕ Y)")
        self._act_straighten_4way.triggered.connect(
            lambda: self.fix_requested.emit(
                SymmetryFixOptions(
                    mode=SymmetryMode.QUAD_XY,
                    strategy=SymmetryStrategy.BALANCE_BOTH,
                    include_manual_props=self._act_inc_props.isChecked(),
                    include_sculpt_strokes=self._act_inc_sculpts.isChecked(),
                    include_walkability_overrides=self._act_inc_overrides.isChecked(),
                )
            )
        )
        self._act_mirror_be = self._menu.addAction("Mirror BE → NF (Keep BE Half)")
        self._act_mirror_be.triggered.connect(lambda: self._emit_fix(SymmetryStrategy.MIRROR_BE_TO_NF))
        self._act_mirror_nf = self._menu.addAction("Mirror NF → BE (Keep NF Half)")
        self._act_mirror_nf.triggered.connect(lambda: self._emit_fix(SymmetryStrategy.MIRROR_NF_TO_BE))

        add_popover_section(self._menu, "SYMMETRY AXIS")
        self._axis_group = QActionGroup(self)
        self._axis_group.setExclusive(True)
        self._axis_actions: dict[SymmetryMode, object] = {}
        for mode, label in (
            (SymmetryMode.OFF, "Auto (Active / Match Landscape)"),
            (SymmetryMode.POINT_180, "180° Point"),
            (SymmetryMode.MIRROR_X, "Mirror ↔ X"),
            (SymmetryMode.MIRROR_Y, "Mirror ↕ Y"),
            (SymmetryMode.QUAD_XY, "4-Way (↔ X + ↕ Y)"),
        ):
            act = self._menu.addAction(label)
            act.setCheckable(True)
            act.setChecked(mode is SymmetryMode.OFF)
            act.triggered.connect(lambda _checked=False, m=mode: self._set_axis_mode(m))
            self._axis_group.addAction(act)
            self._axis_actions[mode] = act

        add_popover_section(self._menu, "INCLUDE")
        self._act_inc_props = self._menu.addAction("Manual Props")
        self._act_inc_props.setCheckable(True)
        self._act_inc_props.setChecked(True)
        self._act_inc_sculpts = self._menu.addAction("Sculpt Strokes")
        self._act_inc_sculpts.setCheckable(True)
        self._act_inc_sculpts.setChecked(True)
        self._act_inc_overrides = self._menu.addAction("Walkability Overrides")
        self._act_inc_overrides.setCheckable(True)
        self._act_inc_overrides.setChecked(True)

        self._menu.aboutToShow.connect(self._refresh_status_label)
        self.setMenu(self._menu)
        self.clicked.connect(lambda: self._emit_fix(SymmetryStrategy.BALANCE_BOTH))

    def set_status_provider(self, provider: Callable[[SymmetryMode], str] | None) -> None:
        self._status_provider = provider

    def _set_axis_mode(self, mode: SymmetryMode) -> None:
        self._axis_mode = mode
        self.setText(self._BUTTON_LABELS.get(mode, "Fix Sym"))
        self.adjustSize()
        parent = self.parentWidget()
        if parent is not None:
            parent.adjustSize()

    def build_options(self, strategy: SymmetryStrategy = SymmetryStrategy.BALANCE_BOTH) -> SymmetryFixOptions:
        return SymmetryFixOptions(
            mode=self._axis_mode,
            strategy=strategy,
            include_manual_props=self._act_inc_props.isChecked(),
            include_sculpt_strokes=self._act_inc_sculpts.isChecked(),
            include_walkability_overrides=self._act_inc_overrides.isChecked(),
        )

    def _refresh_status_label(self) -> None:
        if self._status_provider is None:
            self._status_action.setText("Structure-preserving symmetry repair")
            return
        try:
            self._status_action.setText(self._status_provider(self._axis_mode))
        except Exception:
            self._status_action.setText("Symmetry check unavailable")

    def _emit_fix(self, strategy: SymmetryStrategy) -> None:
        self.fix_requested.emit(self.build_options(strategy))


class MapLayersBar(_FloatingFrame):
    """Overlays popover (Routes, Pads, Slope, Zones, Contours), plus Symmetry, Fix Sym and Snap."""

    overlays_changed = Signal(object)
    symmetry_changed = Signal(object)
    fix_symmetry_requested = Signal(object)
    snap_changed = Signal(float)

    _SYMMETRY_ORDER = (
        (SymmetryMode.OFF, "Sym: Off", "No automatic symmetry."),
        (SymmetryMode.POINT_180, "Sym: 180°", "Point symmetry (180° rotation) – standard for balanced Empires maps."),
        (SymmetryMode.MIRROR_X, "Sym: ↔ X", "Left-right mirror symmetry across the X = 0 axis."),
        (SymmetryMode.MIRROR_Y, "Sym: ↕ Y", "North-south mirror symmetry across the Y = 0 axis."),
        (SymmetryMode.QUAD_XY, "Sym: 4-Way", "4-way dihedral symmetry (Mirror X + Mirror Y + 180°)."),
    )

    def __init__(self, parent: QWidget | None = None, *, docked: bool = False):
        super().__init__(parent)
        self.setProperty("docked", docked)
        self._flags = MapOverlayFlags()
        self._symmetry = SymmetryMode.OFF
        self._snap_hu = 0.0
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0 if docked else 4, 0 if docked else 3, 0 if docked else 4, 0 if docked else 3)
        layout.setSpacing(5)

        self.overlays_menu = QMenu(self)
        self.layer_buttons: dict[str, QToolButton] = {}
        add_popover_section(self.overlays_menu, "SCENE VISIBILITY", first=True)
        for key, label, sub, tip, default in (
            ("props", "Props (Trees & Rocks)", "Vegetation and cover models", "Show or hide trees, rocks, bushes and placed props.", True),
            ("routes", "Routes & Waypoints", "Main and side lanes over terrain", "Show route lines and markers over the terrain.", True),
            ("footprints", "Base & Build Pads", "Building footprints, refineries & plots", "Base pads, building scale footprints, refineries and build plots.", True),
            ("skybox", "Skybox Bounds", "Playable skybox walls & ceiling", "Show where the map's skybox walls and ceiling enclose playable space.", False),
            ("wireframe", "Wireframe / Tile Grid", "Displacement brush boundaries", "Overlay exact Source displacement tile boundaries on the map.", False),
        ):
            btn = add_popover_toggle_row(self.overlays_menu, title=label, subtitle=sub, tooltip=tip, checked=default)
            btn.toggled.connect(self._emit_flags)
            self.layer_buttons[key] = btn

        add_popover_section(self.overlays_menu, "TERRAIN ANALYSIS")
        for key, label, sub, tip, default in (
            ("slope", "Slope Heatmap", "Tank & infantry steepness angles", "Geometric slope angle heatmap (green ≤12°, yellow 12–25°, orange 25–40°, red >40°).", False),
            ("walkability", "Walkability Zones", "Playable vs blocked plateaus", "Walkability zones (green playable, red/amber blocked plateaus).", False),
            ("contours", "Contour Lines", "Adaptive elevation isolines (HU)", "Smooth anti-aliased topographic contour lines (adaptive power-of-two HU intervals).", False),
        ):
            btn = add_popover_toggle_row(self.overlays_menu, title=label, subtitle=sub, tooltip=tip, checked=default)
            btn.toggled.connect(self._emit_flags)
            self.layer_buttons[key] = btn

        self.overlays_button = QToolButton(self)
        self.overlays_button.setObjectName("mapLayerButton")
        self.overlays_button.setIcon(ui_icon("layers", 14))
        self.overlays_button.setIconSize(QSize(14, 14))
        self.overlays_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.overlays_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.overlays_button.setMenu(self.overlays_menu)
        self.overlays_button.setToolTip("Show or hide map overlays and terrain analysis heatmaps.")
        layout.addWidget(self.overlays_button)

        self.symmetry_button = QToolButton(self)
        self.symmetry_button.setObjectName("mapLayerButton")
        self.symmetry_button.setCheckable(True)
        self.symmetry_button.setChecked(False)
        self.symmetry_button.setText("Sym: Off")
        self.symmetry_button.setToolTip("Click to cycle symmetry mode (Off → 180° Point → Mirror X → Mirror Y).")
        self.symmetry_button.clicked.connect(self._cycle_symmetry)
        layout.addWidget(self.symmetry_button)

        self.fix_symmetry_button = FixSymmetryMenuButton(self)
        self.fix_symmetry_button.fix_requested.connect(self.fix_symmetry_requested.emit)
        layout.addWidget(self.fix_symmetry_button)

        self.snap_button = QToolButton(self)
        self.snap_button.setObjectName("mapLayerButton")
        self.snap_button.setCheckable(True)
        self.snap_button.setChecked(False)
        self.snap_button.setText("Snap: Off")
        self.snap_button.setToolTip("Grid snap when placing or moving props, resources, bases & plots (Off / 64 / 128 / 256 / 512 HU).")
        self.snap_button.clicked.connect(self._cycle_snap)
        layout.addWidget(self.snap_button)
        self._update_overlays_button_label()
        self.adjustSize()

    def _update_overlays_button_label(self) -> None:
        active = sum(1 for btn in self.layer_buttons.values() if btn.isEnabled() and btn.isChecked())
        self.overlays_button.setText(f" Overlays ({active}) ▾")

    @property
    def flags(self) -> MapOverlayFlags:
        return self._flags

    @property
    def symmetry(self) -> SymmetryMode:
        return self._symmetry

    @property
    def snap_grid_hu(self) -> float:
        return self._snap_hu

    def set_terrain_available(self, available: bool, has_walkability: bool) -> None:
        self.layer_buttons["contours"].setEnabled(available)
        self.layer_buttons["slope"].setEnabled(available)
        self.layer_buttons["walkability"].setEnabled(available and has_walkability)
        self._update_overlays_button_label()

    def set_vmf_mode(self, is_vmf: bool) -> None:
        """Hide procedural Fix Symmetry button while viewing an external VMF scene."""

        self.fix_symmetry_button.setVisible(not is_vmf)
        self.adjustSize()

    def set_symmetry_status_provider(self, provider: Callable[[SymmetryMode], str] | None) -> None:
        self.fix_symmetry_button.set_status_provider(provider)

    def set_flags(self, flags: MapOverlayFlags) -> None:
        self._flags = flags
        for key in ("contours", "slope", "walkability", "footprints", "routes", "props", "skybox", "wireframe"):
            btn = self.layer_buttons[key]
            btn.blockSignals(True)
            btn.setChecked(bool(getattr(flags, key)))
            btn.blockSignals(False)
        self._update_overlays_button_label()

    def set_symmetry(self, mode: SymmetryMode) -> None:
        self._symmetry = mode
        for item_mode, label, tip in self._SYMMETRY_ORDER:
            if item_mode is mode:
                self.symmetry_button.blockSignals(True)
                self.symmetry_button.setText(label)
                self.symmetry_button.setToolTip(tip + " Click to cycle.")
                self.symmetry_button.setChecked(mode is not SymmetryMode.OFF)
                self.symmetry_button.blockSignals(False)
                break
        self.adjustSize()

    def set_snap_grid(self, grid_hu: float) -> None:
        self._snap_hu = float(grid_hu)
        self.snap_button.blockSignals(True)
        self.snap_button.setText("Snap: Off" if self._snap_hu <= 0.0 else f"Snap: {self._snap_hu:.0f}")
        self.snap_button.setChecked(self._snap_hu > 0.0)
        self.snap_button.blockSignals(False)
        self.adjustSize()

    def _emit_flags(self) -> None:
        self._flags = MapOverlayFlags(
            contours=self.layer_buttons["contours"].isChecked(),
            slope=self.layer_buttons["slope"].isChecked(),
            walkability=self.layer_buttons["walkability"].isChecked(),
            footprints=self.layer_buttons["footprints"].isChecked(),
            routes=self.layer_buttons["routes"].isChecked(),
            props=self.layer_buttons["props"].isChecked(),
            skybox=self.layer_buttons["skybox"].isChecked(),
            wireframe=self.layer_buttons["wireframe"].isChecked(),
        )
        self._update_overlays_button_label()
        self.overlays_changed.emit(self._flags)

    def _cycle_symmetry(self) -> None:
        modes = [entry[0] for entry in self._SYMMETRY_ORDER]
        next_mode = modes[(modes.index(self._symmetry) + 1) % len(modes)]
        self.set_symmetry(next_mode)
        self.symmetry_changed.emit(next_mode)

    def _cycle_snap(self) -> None:
        idx = next((i for i, v in enumerate(SNAP_STEPS_HU) if abs(v - self._snap_hu) < 0.5), 0)
        nxt = SNAP_STEPS_HU[(idx + 1) % len(SNAP_STEPS_HU)]
        self.set_snap_grid(nxt)
        self.snap_changed.emit(nxt)


class ActiveToolBanner(QFrame):
    """Quiet bottom-of-viewport context bar showing the active tool and live control hints."""

    exit_tool_requested = Signal()
    guide_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("activeToolBanner")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedHeight(30)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 3, 10, 3)
        layout.setSpacing(8)

        self.icon_label = QLabel(self)
        self.icon_label.setFixedSize(16, 16)
        layout.addWidget(self.icon_label)

        self.tool_badge = QLabel("Select (V)", self)
        self.tool_badge.setObjectName("activeToolBadge")
        self.tool_badge.setProperty("selectMode", True)
        layout.addWidget(self.tool_badge)

        self.action_label = QLabel("", self)
        self.action_label.setObjectName("activeToolAction")
        self.action_label.setTextFormat(Qt.TextFormat.RichText)
        self.action_label.setMinimumWidth(0)
        self.action_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.action_label, 1)

        self.feedback_label = QLabel("", self)
        self.feedback_label.setObjectName("activeToolFeedback")
        self.feedback_label.setVisible(False)
        layout.addWidget(self.feedback_label)

        self.done_button = QPushButton("Done (Esc)", self)
        self.done_button.setObjectName("exitToolButton")
        self.done_button.setToolTip("Finish or cancel the current tool and return to Select (Esc).")
        self.done_button.setVisible(False)
        self.done_button.clicked.connect(self.exit_tool_requested)
        layout.addWidget(self.done_button)

        self.guide_button = QPushButton(" Guide", self)
        self.guide_button.setIcon(ui_icon("guide", 13))
        self.guide_button.setIconSize(QSize(13, 13))
        self.guide_button.setObjectName("helpGuideButton")
        self.guide_button.setToolTip("Open quick guide for tools, mouse & 3D camera controls (F1).")
        self.guide_button.clicked.connect(self.guide_requested)
        layout.addWidget(self.guide_button)

        self._feedback_timer = QTimer(self)
        self._feedback_timer.setSingleShot(True)
        self._feedback_timer.setInterval(4500)
        self._feedback_timer.timeout.connect(self.clear_feedback)

    def set_context(
        self,
        tool: EditorTool,
        action_html: str,
        *,
        is_3d: bool = False,
        gesture_active: bool = False,
    ) -> None:
        """Update the active tool pill and live instructions."""

        title, key, _how = TOOL_INFO[tool]
        prefix = "3D " if is_3d else ""
        self.icon_label.setPixmap(tool_icon(tool, 16).pixmap(16, 16))
        self.tool_badge.setText(f"{prefix}{title} ({key})")
        is_select = tool is EditorTool.SELECT and not gesture_active
        self.tool_badge.setProperty("selectMode", is_select)
        self.tool_badge.style().unpolish(self.tool_badge)
        self.tool_badge.style().polish(self.tool_badge)
        self.action_label.setText(action_html)
        self.done_button.setVisible(not is_select)
        self.done_button.setText("Cancel (Esc)" if gesture_active else "Back to Select (Esc)")

    def show_feedback(self, message: str) -> None:
        """Show a transient confirmation badge without overwriting the active tool instructions."""

        clean = message.strip()
        if not clean:
            self.clear_feedback()
            return
        self.feedback_label.setText(clean)
        self.feedback_label.setVisible(True)
        self._feedback_timer.start()

    def clear_feedback(self) -> None:
        self._feedback_timer.stop()
        self.feedback_label.clear()
        self.feedback_label.setVisible(False)


class ControlsGuideDialog(QDialog):
    """Scannable quick-reference guide for workflow, mouse controls, and all map tools."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Controls & Tools Guide")
        self.resize(680, 600)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 14, 14, 12)
        outer.setSpacing(10)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget(scroll)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(4, 4, 8, 4)
        layout.setSpacing(12)

        def _section(title: str) -> QLabel:
            lbl = QLabel(title, body)
            lbl.setObjectName("sectionTitle")
            return lbl

        layout.addWidget(_section("1. Basic Workflow"))
        workflow = QLabel(
            "1. <b>Layout:</b> Place <b>BE Base</b>, <b>NF Base</b>, <b>Resources</b> and draw <b>Routes</b> between them.<br>"
            "2. <b>Generate Terrain:</b> Pick a landscape on the right and click <b>Generate Terrain</b>.<br>"
            "3. <b>Refine in 2D or 3D:</b> Switch between <b>Layout</b> (1), <b>Terrain</b> (2), <b>Topo</b> (3) and <b>3D</b> (4). "
            "Use <b>Sculpt</b> (including <b>Plateau</b> for land or water), <b>Block Zones</b>, <b>Build Plot</b>, <b>Place Prop</b> and <b>Measure</b>.<br>"
            "4. <b>Check &amp; Build:</b> Open <b>Map check</b>, then click <b>Export map for Empires…</b> or <b>Compile &amp; light map…</b>",
            body,
        )
        workflow.setWordWrap(True)
        layout.addWidget(workflow)

        layout.addWidget(_section("2. Mouse & Camera Controls"))
        cam_grid = QGridLayout()
        cam_grid.setHorizontalSpacing(14)
        cam_grid.setVerticalSpacing(5)
        for row, (where, action) in enumerate((
            ("2D Map", "<b>Right-drag</b> or <b>Middle-drag</b> pan &nbsp;·&nbsp; <b>Wheel</b> zoom &nbsp;·&nbsp; <b>F</b> fit whole map"),
            ("3D Camera (Select)", "<b>Left-drag ground</b> orbit &nbsp;·&nbsp; <b>Right-drag</b> look + <b>WASD / Q / E</b> fly (<b>Shift</b> fast) &nbsp;·&nbsp; <b>Wheel</b> zoom"),
            ("3D Camera (Any Tool)", "<b>Alt + Left-drag</b> orbit &nbsp;·&nbsp; <b>Middle-drag</b> pan &nbsp;·&nbsp; <b>Right-drag + WASD</b> fly"),
            ("3D Views & Keys", "<b>G</b> ground/tank eye height &nbsp;·&nbsp; <b>F</b> overview &nbsp;·&nbsp; <b>1 / 2 / 3 / 4</b> Layout / Terrain / Topo / 3D"),
            ("Editing Shortcuts", "<b>Esc</b> cancel action / back to Select &nbsp;·&nbsp; <b>Del / Backspace / X</b> delete selected object &nbsp;·&nbsp; <b>[ / ]</b> brush/bend size or rotate prop ±15° &nbsp;·&nbsp; <b>Ctrl+Z / Ctrl+Y</b> Undo / Redo"),
        )):
            k_lbl = QLabel(f"<b>{where}</b>", body)
            v_lbl = QLabel(action, body)
            v_lbl.setWordWrap(True)
            cam_grid.addWidget(k_lbl, row, 0, Qt.AlignmentFlag.AlignTop)
            cam_grid.addWidget(v_lbl, row, 1)
        cam_grid.setColumnStretch(1, 1)
        layout.addLayout(cam_grid)

        layout.addWidget(_section("3. Map Tools"))
        tools_grid = QGridLayout()
        tools_grid.setHorizontalSpacing(10)
        tools_grid.setVerticalSpacing(6)
        for row, tool in enumerate(SIDEBAR_TOOLS):
            title, key, how = TOOL_INFO[tool]
            ico = QLabel(body)
            ico.setPixmap(tool_icon(tool, 18).pixmap(18, 18))
            ico.setFixedSize(20, 20)
            name_lbl = QLabel(f"<b>{title}</b> <span style='color:#93a3ad'>({key})</span>", body)
            how_lbl = QLabel(how, body)
            how_lbl.setWordWrap(True)
            tools_grid.addWidget(ico, row, 0, Qt.AlignmentFlag.AlignTop)
            tools_grid.addWidget(name_lbl, row, 1, Qt.AlignmentFlag.AlignTop)
            tools_grid.addWidget(how_lbl, row, 2)
        tools_grid.setColumnStretch(2, 1)
        layout.addLayout(tools_grid)
        layout.addStretch(1)

        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.rejected.connect(self.accept)
        buttons.accepted.connect(self.accept)
        outer.addWidget(buttons)


class MapHint(QLabel):
    """Pill at the bottom centre of the map with the current tool's how-to or the last message."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("mapHint")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._bottom_offset = 12

    def show_text(self, text: str, *, bottom_offset: int | None = None) -> None:
        if bottom_offset is not None:
            self._bottom_offset = max(8, int(bottom_offset))
        self.setText(text)
        self.adjustSize()
        self.setVisible(bool(text))
        parent = self.parentWidget()
        if parent is not None:
            self.move(
                max(8, (parent.width() - self.width()) // 2),
                max(8, parent.height() - self.height() - self._bottom_offset),
            )


class MapCursorHud(QLabel):
    """Compact live coordinate / height / slope / zone readout at the bottom-right of the map."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("mapCursorHud")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setVisible(False)
        self._bottom_offset = 12

    def show_text(self, text: str, *, bottom_offset: int | None = None) -> None:
        if bottom_offset is not None:
            self._bottom_offset = max(8, int(bottom_offset))
        self.setText(text)
        self.adjustSize()
        self.setVisible(bool(text))
        parent = self.parentWidget()
        if parent is not None:
            self.move(
                max(8, parent.width() - self.width() - 12),
                max(8, parent.height() - self.height() - self._bottom_offset),
            )


def draw_map_badge(painter: QPainter, rect: QRectF, text: str) -> None:
    """Small dimension label in the map's lower-left corner."""

    painter.save()
    metrics = painter.fontMetrics()
    box = QRectF(rect.left() + 8, rect.bottom() - 28, metrics.horizontalAdvance(text) + 14, 20)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(21, 22, 24, 210))
    painter.drawRoundedRect(box, 3, 3)
    painter.setPen(QColor("#cfd4dc"))
    painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
    painter.restore()


__all__ = [
    "ActiveToolBanner",
    "ControlsGuideDialog",
    "MapCursorHud",
    "MapHint",
    "MapLayersBar",
    "MapToolOptionsBar",
    "MapToolPalette",
    "MapViewSwitch",
    "SIDEBAR_TOOLS",
    "TOOL_INFO",
    "TOOL_SHORT_LABELS",
    "VIEW_3D",
    "VIEW_LAYOUT",
    "VIEW_TERRAIN",
    "VIEW_TOPO",
    "add_popover_section",
    "add_popover_toggle_row",
    "draw_map_badge",
    "terrain_shade_rgb",
    "texture_paint_labels_for_style",
    "tool_icon",
]
