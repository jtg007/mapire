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

from .branding import ui_icon
from .map_layers import MapOverlayFlags, SNAP_STEPS_HU, SymmetryMode
from .tool_groups import TOOL_GROUPS
from .tool_options_bar import MapToolOptionsBar, texture_paint_labels_for_style
from .tool_rail import MapToolPalette
from .tool_submode_bar import tool_icon
from .tools import EditorTool
from .viewport_header_style import (
    HEADER_GROUP_SPACING,
    HEADER_SEGMENT_INNER_HEIGHT,
    HEADER_SPACING,
    StudioDropdownButton,
    apply_header_control_height,
    create_header_divider,
    paint_header_chevron,
    style_segment_group_frame,
)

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
        "Zones",
        "Z",
        "Paint or draw World Clips, Empires No-Build / Hazard / Vehicle zones, and Bot Navigation zones (procedural & VMF).",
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
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0 if docked else 4, 0 if docked else 4, 0 if docked else 4, 0 if docked else 4)
        outer.setSpacing(HEADER_SPACING)

        seg_frame = QFrame(self)
        seg_frame.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        seg_layout = style_segment_group_frame(seg_frame)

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
            button.setFixedHeight(HEADER_SEGMENT_INNER_HEIGHT)
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            button.clicked.connect(lambda _checked=False, chosen=key: self.view_selected.emit(chosen))
            group.addButton(button)
            seg_layout.addWidget(button)
            self.buttons[key] = button
        outer.addWidget(seg_frame)

        self.fit_button = QToolButton(self)
        self.fit_button.setObjectName("mapLayerButton")
        self.fit_button.setText("Fit")
        self.fit_button.setToolTip("Show the whole map (F). Mouse wheel zooms, middle/right drag pans.")
        apply_header_control_height(self.fit_button)
        self.fit_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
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
        apply_header_control_height(self)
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

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        super().paintEvent(event)
        painter = QPainter(self)
        paint_header_chevron(
            painter,
            cx=float(self.width()) - 7.5,
            cy=float(self.height()) * 0.5,
            enabled=self.isEnabled(),
            hovered=self.underMouse() or self.isDown(),
        )
        painter.end()


class MapLayersBar(_FloatingFrame):
    """Overlays popover (Routes, Pads, Slope, Zones, Contours), plus Symmetry, Fix Sym and Snap."""

    overlays_changed = Signal(object)
    symmetry_changed = Signal(object)
    fix_symmetry_requested = Signal(object)
    snap_changed = Signal(float)

    _SYMMETRY_ORDER = (
        (SymmetryMode.OFF, "Sym", "No automatic symmetry."),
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
        self._vmf_mode = False
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0 if docked else 4, 0 if docked else 3, 0 if docked else 4, 0 if docked else 3)
        layout.setSpacing(HEADER_GROUP_SPACING)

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
            ("walkability", "Walkability Zones", "Blocked & reopened zones", "Blocked zones (red hatched) and manually reopened zones (blue).", False),
            ("contours", "Contour Lines", "Adaptive elevation isolines (HU)", "Smooth anti-aliased topographic contour lines (adaptive power-of-two HU intervals).", False),
        ):
            btn = add_popover_toggle_row(self.overlays_menu, title=label, subtitle=sub, tooltip=tip, checked=default)
            btn.toggled.connect(self._emit_flags)
            self.layer_buttons[key] = btn

        self.overlays_button = StudioDropdownButton(self)
        self.overlays_button.setIcon(ui_icon("layers", 12))
        self.overlays_button.setIconSize(QSize(12, 12))
        self.overlays_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.overlays_button.setMenu(self.overlays_menu)
        self.overlays_button.setToolTip("Show or hide map overlays and terrain analysis heatmaps.")
        layout.addWidget(self.overlays_button)
        self._sym_divider = create_header_divider(self)
        layout.addWidget(self._sym_divider)

        self.symmetry_button = QToolButton(self)
        self.symmetry_button.setObjectName("mapLayerButton")
        self.symmetry_button.setCheckable(True)
        self.symmetry_button.setChecked(False)
        self.symmetry_button.setText("Sym")
        self.symmetry_button.setToolTip("Click to cycle symmetry mode (Off → 180° Point → Mirror X → Mirror Y).")
        apply_header_control_height(self.symmetry_button)
        self.symmetry_button.clicked.connect(self._cycle_symmetry)
        layout.addWidget(self.symmetry_button)

        self.fix_symmetry_button = FixSymmetryMenuButton(self)
        self.fix_symmetry_button.fix_requested.connect(self.fix_symmetry_requested.emit)
        layout.addWidget(self.fix_symmetry_button)

        self.snap_button = QToolButton(self)
        self.snap_button.setObjectName("mapLayerButton")
        self.snap_button.setCheckable(True)
        self.snap_button.setChecked(False)
        self.snap_button.setText("Snap")
        self.snap_button.setToolTip("Grid snap when placing or moving props, resources, bases & plots (Off / 64 / 128 / 256 / 512 HU).")
        apply_header_control_height(self.snap_button)
        self.snap_button.clicked.connect(self._cycle_snap)
        layout.addWidget(self.snap_button)
        self._update_overlays_button_label()
        self.adjustSize()

    def _update_overlays_button_label(self) -> None:
        active = sum(1 for btn in self.layer_buttons.values() if btn.isEnabled() and btn.isChecked())
        self.overlays_button.setText(f"Overlays ({active})")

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

        self._vmf_mode = bool(is_vmf)
        self.fix_symmetry_button.setVisible(not self._vmf_mode)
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
        self.snap_button.setText("Snap" if self._snap_hu <= 0.0 else f"Snap: {self._snap_hu:.0f}")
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

        layout.addWidget(_section("1. Basic Workflow & 8-Group Tool Rail"))
        group_names = " · ".join(
            f"<b>{g.label.replace('&', '&amp;')}</b> ({g.shortcut})" for g in TOOL_GROUPS
        )
        workflow = QLabel(
            "1. <b>Layout:</b> Place <b>BE/NF Bases</b> (<b>B/N</b> — click a base to switch <b>Full / CV only / Empty</b> "
            "or drag/rotate/delete Command Vehicle, Barracks &amp; Refinery individually), <b>Resources</b> (<b>R</b>), "
            "<b>Build Plots</b> (<b>P</b>) and <b>Routes</b> (<b>M/S/C</b>).<br>"
            "2. <b>Generate Terrain:</b> Pick a landscape on the right and click <b>Generate Terrain</b>.<br>"
            "3. <b>Refine in 2D or 3D:</b> Switch between <b>Layout</b> (1), <b>Terrain</b> (2), <b>Topo</b> (3) and <b>3D</b> (4). "
            "Use the <b>8-group left rail</b> (expandable inline sub-modes / icon-rail flyout): "
            f"{group_names}.<br>"
            "4. <b>Test &amp; Build:</b> Playtest live in 3D (<b>F5</b> Walk / <b>Shift+F5</b> Drive), check <b>Build Check</b> (<b>H</b>), "
            "then export or compile for Empires.",
            body,
        )
        workflow.setWordWrap(True)
        layout.addWidget(workflow)

        layout.addWidget(_section("2. Mouse, Camera, Playtest & Minimap Controls"))
        cam_grid = QGridLayout()
        cam_grid.setHorizontalSpacing(14)
        cam_grid.setVerticalSpacing(5)
        for row, (where, action) in enumerate((
            ("2D Map", "<b>Wheel</b> zoom (1×–16×) &nbsp;·&nbsp; <b>Right-drag</b> or <b>Middle-drag</b> pan &nbsp;·&nbsp; <b>Middle double-click</b> reset zoom &nbsp;·&nbsp; <b>F</b> fit/focus map"),
            ("Minimap (Ctrl+M)", "Toggle pinned/detachable Minimap Panel &nbsp;·&nbsp; <b>Wheel / + / −</b> zoom (1×–8×) &nbsp;·&nbsp; <b>Drag</b> pan &nbsp;·&nbsp; <b>Click</b> jump &nbsp;·&nbsp; <b>Middle double-click</b> reset"),
            ("3D Camera (Select)", "<b>Left-drag ground</b> orbit &nbsp;·&nbsp; <b>Right-drag</b> look + <b>WASD / Q / E</b> fly (<b>Shift</b> fast) &nbsp;·&nbsp; <b>Wheel</b> zoom"),
            ("3D Camera (Any Tool)", "<b>Alt + Left-drag</b> orbit &nbsp;·&nbsp; <b>Middle-drag</b> pan &nbsp;·&nbsp; <b>Right-drag + WASD</b> fly &nbsp;·&nbsp; <b>G</b> ground/tank eye &nbsp;·&nbsp; <b>F</b> overview &nbsp;·&nbsp; <b>1–4</b> views"),
            ("3D Playtest", "<b>F5</b> Walk Infantry (64 HU eye, <b>WASD / Space / Ctrl</b>) &nbsp;·&nbsp; <b>Shift+F5</b> Drive Empires Vehicle (<b>Wheel / C</b> 1st/3rd person, <b>[ / ]</b> cycle vehicles) &nbsp;·&nbsp; <b>Esc</b> Editor"),
            ("Starter Buildings / CV", "Select any BE/NF Base or starter building (<b>V</b> or <b>B/N</b>) to toggle <b>Full / CV only / Empty</b>, move/rotate/delete CV, Barracks &amp; Refinery, or click <b>Reset Buildings</b>"),
            ("Editing Shortcuts", "<b>Esc</b> cancel / Select &nbsp;·&nbsp; <b>Del / Backspace / X</b> delete selected &nbsp;·&nbsp; <b>[ / ]</b> brush/bend size or rotate ±15° &nbsp;·&nbsp; <b>Ctrl+Z / Ctrl+Y</b> Undo / Redo &nbsp;·&nbsp; <b>Ctrl+Shift+M</b> Fix Symmetry"),
        )):
            k_lbl = QLabel(f"<b>{where}</b>", body)
            v_lbl = QLabel(action, body)
            v_lbl.setWordWrap(True)
            cam_grid.addWidget(k_lbl, row, 0, Qt.AlignmentFlag.AlignTop)
            cam_grid.addWidget(v_lbl, row, 1)
        cam_grid.setColumnStretch(1, 1)
        layout.addLayout(cam_grid)

        layout.addWidget(_section("3. Map Tools & 13 Empires / Bot Zones (Z)"))
        zones_note = QLabel(
            "<b>Zones (Z) — Box, Concave Polygon &amp; Brush:</b> Supports all <b>13 Empires 2.39 &amp; Bot zone types</b> — "
            "<b>World Clips</b> (<code>toolsclip</code>, <code>toolsplayerclip</code>, <code>toolsblockbullets</code>), "
            "<b>Empires Brush Entities</b> (<code>emp_comm_restrict</code>, <code>emp_eng_restrict</code>, <code>emp_mine_restrict</code>, "
            "<code>emp_infantry_restrict</code>, <code>trigger_hurt</code>, <code>emp_vehicle_repair_brush</code>, <code>emp_vehicle_spawn_brush</code>) "
            "and <b>Bot Navigation</b> (<code>func_nav_avoid</code>, <code>func_nav_prefer</code>, <code>func_nav_blocker</code>). "
            "In <b>Poly</b> mode: click vertices, <b>Enter / Double-click</b> finish, <b>Right-click</b> undo vertex. "
            "In VMF Overlay mode: toggle <b>Roof → Sky</b> vs <b>Full Height</b>.",
            body,
        )
        zones_note.setWordWrap(True)
        layout.addWidget(zones_note)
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
