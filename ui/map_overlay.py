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
    QComboBox,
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
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from core import (
    Faction,
    PropZoneKind,
    SculptKind,
    STRUCTURE_KIND_ORDER,
    STRUCTURE_KIND_SPECS,
    StructureKind,
    StructurePrefab,
    SymmetryFixOptions,
    SymmetryStrategy,
    TerrainStyle,
    TexturePaintMode,
    TextureSettings,
    default_structure_dimensions,
)
from source.prop_catalog import PROP_MODELS

from .branding import BE_BLUE, NF_RED, RESOURCE_GREEN, ui_icon
from .map_layers import MapOverlayFlags, SNAP_STEPS_HU, SymmetryMode
from .prop_brush_tool import PropToolMode
from .tools import EditorTool

_PAINT_LABELS_BY_PRESET: dict[str, dict[TexturePaintMode, tuple[str, str]]] = {
    "canyon_grass": {
        TexturePaintMode.CLIFF_ROCK: ("Canyon Rock", "Paint layered canyon cliff rock onto terrain."),
        TexturePaintMode.GRASS_FLOOR: ("Meadow Grass", "Restore lush canyon grass floor over rock or dirt."),
        TexturePaintMode.DIRT_GRAVEL: ("Worn Dirt", "Paint worn dirt/earth tracks and base aprons."),
        TexturePaintMode.ERASE_PAINT: ("Erase Paint", "Restore underlying procedural surface blend where painted."),
    },
    "colorado_cliff": {
        TexturePaintMode.CLIFF_ROCK: ("Mesa Rock", "Paint red sandstone mesa/cliff rock onto terrain."),
        TexturePaintMode.GRASS_FLOOR: ("Desert Sand", "Restore warm desert sand/floor over mesa rock or dirt."),
        TexturePaintMode.DIRT_GRAVEL: ("Worn Dirt", "Paint packed desert dirt/gravel tracks and aprons."),
        TexturePaintMode.ERASE_PAINT: ("Erase Paint", "Restore underlying procedural surface blend where painted."),
    },
    "arid_sand_rock": {
        TexturePaintMode.CLIFF_ROCK: ("Desert Rock", "Paint arid desert rock/cliff onto terrain."),
        TexturePaintMode.GRASS_FLOOR: ("Desert Sand", "Restore dry desert sand over rock or dirt."),
        TexturePaintMode.DIRT_GRAVEL: ("Worn Dirt", "Paint packed desert dirt/gravel tracks and aprons."),
        TexturePaintMode.ERASE_PAINT: ("Erase Paint", "Restore underlying procedural surface blend where painted."),
    },
    "alpine_snow": {
        TexturePaintMode.CLIFF_ROCK: ("Alpine Slate", "Paint dark alpine slate/rock onto slopes or ridges."),
        TexturePaintMode.GRASS_FLOOR: ("Alpine Snow", "Restore alpine snowfield ground over rock or gravel."),
        TexturePaintMode.DIRT_GRAVEL: ("Packed Gravel", "Paint packed alpine gravel paths and aprons."),
        TexturePaintMode.ERASE_PAINT: ("Erase Paint", "Restore underlying procedural surface blend where painted."),
    },
    "coastal_sand_grass": {
        TexturePaintMode.CLIFF_ROCK: ("Coastal Rock", "Paint coastal basalt/cliff rock onto terrain."),
        TexturePaintMode.GRASS_FLOOR: ("Lush Grass", "Restore lush coastal grass over rock or beach sand."),
        TexturePaintMode.DIRT_GRAVEL: ("Beach Sand", "Paint beach sand / coastal gravel aprons and paths."),
        TexturePaintMode.ERASE_PAINT: ("Erase Paint", "Restore underlying procedural surface blend where painted."),
    },
    "tropical_archipelago": {
        TexturePaintMode.CLIFF_ROCK: ("Coastal Rock", "Paint coastal basalt/cliff rock onto terrain."),
        TexturePaintMode.GRASS_FLOOR: ("Lush Grass", "Restore lush tropical grass over rock or beach sand."),
        TexturePaintMode.DIRT_GRAVEL: ("Beach Sand", "Paint golden beach sand aprons and shorelines."),
        TexturePaintMode.ERASE_PAINT: ("Erase Paint", "Restore underlying procedural surface blend where painted."),
    },
}


def texture_paint_labels_for_style(
    style: TerrainStyle,
    textures: TextureSettings | None = None,
) -> dict[TexturePaintMode, tuple[str, str]]:
    """Return biome- and material-accurate button labels and tooltips for the 4 TexturePaintMode modes."""

    if textures is not None and textures.has_surface_overrides():
        if textures.preset_key in _PAINT_LABELS_BY_PRESET:
            return dict(_PAINT_LABELS_BY_PRESET[textures.preset_key])
        main_mat = (textures.slots.main_material or "").lower()
        path_mat = (textures.slots.path_material or "").lower()
        if main_mat:
            if "blend_mesa" in main_mat:
                return dict(_PAINT_LABELS_BY_PRESET["colorado_cliff"])
            if "snow" in main_mat or "ice" in main_mat:
                return dict(_PAINT_LABELS_BY_PRESET["alpine_snow"])
            if ("sand" in main_mat or "desert" in main_mat) and (
                "grass" not in main_mat or main_mat.find("sand") < main_mat.find("grass")
            ):
                cliff_lbl = (
                    ("Grass", "Paint grass blend texture onto terrain.")
                    if "grass" in main_mat
                    else ("Desert Rock", "Paint arid desert rock/cliff onto terrain.")
                )
                dirt_lbl = (
                    ("Beach Sand", "Paint beach sand aprons and paths.")
                    if ("sand" in path_mat and "grass" in path_mat)
                    else ("Worn Dirt", "Paint packed desert dirt/gravel tracks and aprons.")
                )
                return {
                    TexturePaintMode.CLIFF_ROCK: cliff_lbl,
                    TexturePaintMode.GRASS_FLOOR: ("Desert Sand", "Restore desert sand/floor over rock or dirt."),
                    TexturePaintMode.DIRT_GRAVEL: dirt_lbl,
                    TexturePaintMode.ERASE_PAINT: ("Erase Paint", "Restore underlying procedural surface blend where painted."),
                }
            if "coast" in main_mat or ("sand" in path_mat and "grass" in path_mat):
                return dict(_PAINT_LABELS_BY_PRESET["coastal_sand_grass"])
            if "grass" in main_mat or "meadow" in main_mat:
                dirt_lbl = (
                    ("Beach Sand", "Paint beach sand aprons and paths.")
                    if "sand" in path_mat
                    else ("Worn Dirt", "Paint worn dirt/earth tracks and base aprons.")
                )
                return {
                    TexturePaintMode.CLIFF_ROCK: ("Canyon Rock", "Paint layered canyon cliff rock onto terrain."),
                    TexturePaintMode.GRASS_FLOOR: ("Meadow Grass", "Restore lush grass floor over rock or dirt."),
                    TexturePaintMode.DIRT_GRAVEL: dirt_lbl,
                    TexturePaintMode.ERASE_PAINT: ("Erase Paint", "Restore underlying procedural surface blend where painted."),
                }

    if style is TerrainStyle.HIGHLANDS:
        return dict(_PAINT_LABELS_BY_PRESET["alpine_snow"])
    if style is TerrainStyle.MESA:
        return dict(_PAINT_LABELS_BY_PRESET["colorado_cliff"])
    if style is TerrainStyle.CANYON:
        return dict(_PAINT_LABELS_BY_PRESET["canyon_grass"])
    if style in (TerrainStyle.COAST, TerrainStyle.ISLANDS):
        return dict(_PAINT_LABELS_BY_PRESET["coastal_sand_grass"])
    return {
        TexturePaintMode.CLIFF_ROCK: ("Cliff / Rock", "Paint cliff/rock blend texture onto terrain (no height rebuild)."),
        TexturePaintMode.GRASS_FLOOR: ("Grass / Floor", "Restore grass/floor layer over cliff rock or dirt."),
        TexturePaintMode.DIRT_GRAVEL: ("Dirt / Gravel", "Paint worn dirt/gravel/sand paths and aprons."),
        TexturePaintMode.ERASE_PAINT: ("Erase Paint", "Restore underlying procedural surface blend where painted."),
    }


# (title, shortcut, how-to) per tool.
TOOL_INFO: dict[EditorTool, tuple[str, str, str]] = {
    EditorTool.SELECT: (
        "Select / move",
        "V",
        "Click to select, drag to move. For a selected prop, choose a model to replace it or press Del to delete it.",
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
    EditorTool.DELETE: ("Delete", "X", "Click any resource, build plot, prop, junction or route to delete it."),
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
    EditorTool.DELETE: "Delete",
}

_TOOL_CATEGORY_HEADERS: dict[EditorTool, str] = {
    EditorTool.BE_BASE: "PLACE",
    EditorTool.MAIN_ROUTE: "ROUTES",
    EditorTool.WALKABILITY_ZONE: "TERRAIN",
    EditorTool.MEASURE: "UTILITY",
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
    """Vertical tool palette: either compact floating icons or a docked labeled rail."""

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
        self._category_labels: list[QLabel] = []
        self._key_labels: dict[EditorTool, QLabel] = {}
        self._header_title: QLabel | None = None
        self.collapse_button: QToolButton | None = None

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

        self.buttons: dict[EditorTool, QToolButton] = {}
        group = QButtonGroup(self)
        group.setExclusive(True)
        separators_before = {
            EditorTool.BE_BASE,
            EditorTool.MAIN_ROUTE,
            EditorTool.WALKABILITY_ZONE,
            EditorTool.MEASURE,
            EditorTool.DELETE,
        }
        for tool in EditorTool:
            if self._labeled and tool in _TOOL_CATEGORY_HEADERS:
                sep = QFrame(self)
                sep.setObjectName("mapOverlaySeparator")
                sep.setFixedHeight(1)
                layout.addWidget(sep)
                cat = QLabel(_TOOL_CATEGORY_HEADERS[tool], self)
                cat.setObjectName("toolCategoryLabel")
                layout.addWidget(cat)
                self._category_labels.append(cat)
            elif not self._labeled and tool in separators_before and tool is not EditorTool.MEASURE:
                separator = QFrame(self)
                separator.setObjectName("mapOverlaySeparator")
                separator.setFixedHeight(1)
                layout.addWidget(separator)

            title, key, how = TOOL_INFO[tool]
            short_label = TOOL_SHORT_LABELS[tool]
            button = QToolButton(self)
            button.setObjectName("mapToolRailButton" if self._labeled else "mapToolButton")
            button.setAccessibleName(title)
            button.setIcon(tool_icon(tool))
            button.setIconSize(QSize(18 if self._labeled else 20, 18 if self._labeled else 20))
            button.setCheckable(True)
            button.setToolTip(f"<b>{title}</b> &nbsp;<span style='color:#93a3ad'>({key})</span><br>{how}")
            button.clicked.connect(lambda _checked=False, chosen=tool: self.tool_selected.emit(chosen))
            if self._labeled:
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
                button.setText(f" {short_label}")
                button.setMinimumHeight(30)
                button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                btn_layout = QHBoxLayout(button)
                btn_layout.setContentsMargins(0, 0, 7, 0)
                btn_layout.addStretch(1)
                key_lbl = QLabel(key, button)
                key_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
                key_lbl.setStyleSheet("color: #666c78; font-family: monospace; font-size: 8.5pt; background: transparent;")
                btn_layout.addWidget(key_lbl)
                self._key_labels[tool] = key_lbl
            else:
                button.setFixedSize(34, 34)
            group.addButton(button)
            layout.addWidget(button)
            self.buttons[tool] = button

        if self._labeled:
            layout.addStretch(1)
            self.set_collapsed(False)
        else:
            self.adjustSize()
        self.set_current(EditorTool.SELECT)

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
        for tool, button in self.buttons.items():
            key_lbl = self._key_labels.get(tool)
            if self._collapsed:
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
                button.setText("")
                button.setFixedSize(34, 30)
                if key_lbl is not None:
                    key_lbl.setVisible(False)
            else:
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
                button.setText(f" {TOOL_SHORT_LABELS[tool]}")
                button.setMinimumSize(140, 29)
                button.setMaximumSize(16777215, 30)
                if key_lbl is not None:
                    key_lbl.setVisible(True)
        self.setFixedWidth(48 if self._collapsed else 158)
        self.collapsed_changed.emit(self._collapsed)

    def set_current(self, tool: EditorTool) -> None:
        self.buttons[tool].setChecked(True)

    def set_enabled_tools(self, allowed: frozenset[EditorTool] | None) -> None:
        """Enable all tools (``None``) or restrict the rail to ``allowed`` tools."""
        for tool, button in self.buttons.items():
            button.setEnabled(True if allowed is None else (tool in allowed))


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


class MapToolOptionsBar(_FloatingFrame):
    """Contextual floating bar shown above the hint pill for Sculpt, Build Plot, Prop, or Route tools."""

    sculpt_changed = Signal()
    clear_sculpts_requested = Signal()
    texture_paint_changed = Signal()
    clear_paint_requested = Signal()
    walkability_options_changed = Signal()
    walkability_auto_toggled = Signal(bool)
    clear_walkability_requested = Signal()
    propose_plots_requested = Signal()
    prop_options_changed = Signal()
    prop_display_changed = Signal()
    prop_picker_requested = Signal()
    prop_tool_mode_changed = Signal()
    structure_settings_changed = Signal()
    finish_prop_zone_requested = Signal()
    clear_prop_zones_requested = Signal()
    clear_foliage_erases_requested = Signal()
    simplify_route_requested = Signal()
    finish_route_requested = Signal()
    bend_radius_changed = Signal(float)
    route_width_previewed = Signal(float)
    route_width_committed = Signal(float)

    _PROP_CHOICES: tuple[tuple[str, str], ...] = (
        ("tree", "Tree (large)"),
        ("tree_small", "Tree (small)"),
        ("rock_large", "Rock (large)"),
        ("rock_medium", "Rock (medium)"),
        ("cliff_rock", "Cliff rock"),
        ("bush", "Bush"),
    )

    _PROP_ZONE_CHOICES: tuple[tuple[PropZoneKind, str], ...] = (
        (PropZoneKind.FOREST, "Forest zone"),
        (PropZoneKind.BUSH, "Bush zone"),
        (PropZoneKind.ROCK, "Rock zone"),
        (PropZoneKind.EXCLUSION, "Exclusion (clearing)"),
    )

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._outer = QHBoxLayout(self)
        self._outer.setContentsMargins(8, 4, 8, 4)
        self._outer.setSpacing(6)

        # ---- Sculpt controls ----
        self.sculpt_container = QWidget(self)
        s_layout = QHBoxLayout(self.sculpt_container)
        s_layout.setContentsMargins(0, 0, 0, 0)
        s_layout.setSpacing(4)
        self._sculpt_kind = SculptKind.RAISE
        self._vmf_mode = False
        self._vmf_alpha_mode: str | None = None  # "alpha_raise" | "alpha_lower" | None
        self.sculpt_buttons: dict[SculptKind, QToolButton] = {}
        group = QButtonGroup(self)
        group.setExclusive(True)
        for kind, title, tip in (
            (SculptKind.RAISE, "Raise +", "Raise terrain smoothly under the brush."),
            (SculptKind.LOWER, "Lower -", "Lower terrain smoothly under the brush."),
            (SculptKind.FLATTEN, "Flatten =", "Level terrain smoothly toward the starting click height."),
            (SculptKind.SMOOTH, "Smooth ~", "Soften sharp ridges and bumps under the brush."),
            (
                SculptKind.PLATEAU,
                "Plateau",
                "Build a flat-topped plateau with a smooth outer ramp (works on land and lifts cleanly above water).",
            ),
            (
                SculptKind.RAMP,
                "Ramp /",
                "Click A and drag to B to grade a laterally level, tank-drivable ramp with C2 side embankments (green <= 20°, yellow 20-28°, red > 28°).",
            ),
            (
                SculptKind.ROUGHEN,
                "Roughen ≈",
                "Add deterministic symmetric fBm micro-relief bumps & hollows under the brush.",
            ),
            (
                SculptKind.CLIFF,
                "Cliff ▙",
                "Draw a directed line to carve a sharp emp_flat-style cliff escarpment (left side elevated, right side floor).",
            ),
        ):
            btn = QToolButton(self.sculpt_container)
            btn.setObjectName("mapSegmentButton")
            btn.setText(title)
            btn.setToolTip(tip)
            btn.setCheckable(True)
            btn.clicked.connect(lambda _c=False, k=kind: self._set_sculpt_kind(k))
            group.addButton(btn)
            s_layout.addWidget(btn)
            self.sculpt_buttons[kind] = btn
        self.sculpt_buttons[SculptKind.RAISE].setChecked(True)

        # VMF-only displacement blend-alpha paint buttons (hidden in procedural mode)
        self.alpha_raise_button = QToolButton(self.sculpt_container)
        self.alpha_raise_button.setObjectName("mapSegmentButton")
        self.alpha_raise_button.setText("Blend +")
        self.alpha_raise_button.setToolTip("Paint VMF displacement blend alpha toward layer 2 (e.g. sand/dirt/rock).")
        self.alpha_raise_button.setCheckable(True)
        self.alpha_raise_button.clicked.connect(lambda _c=False: self._set_vmf_alpha_mode("alpha_raise"))
        group.addButton(self.alpha_raise_button)
        s_layout.addWidget(self.alpha_raise_button)

        self.alpha_lower_button = QToolButton(self.sculpt_container)
        self.alpha_lower_button.setObjectName("mapSegmentButton")
        self.alpha_lower_button.setText("Blend -")
        self.alpha_lower_button.setToolTip("Paint VMF displacement blend alpha back toward layer 1.")
        self.alpha_lower_button.setCheckable(True)
        self.alpha_lower_button.clicked.connect(lambda _c=False: self._set_vmf_alpha_mode("alpha_lower"))
        group.addButton(self.alpha_lower_button)
        s_layout.addWidget(self.alpha_lower_button)
        self.alpha_raise_button.setVisible(False)
        self.alpha_lower_button.setVisible(False)

        self.radius_label = QLabel("Size: 1024", self.sculpt_container)
        self.radius_slider = QSlider(Qt.Orientation.Horizontal, self.sculpt_container)
        self.radius_slider.setRange(2, 24)
        self.radius_slider.setValue(8)
        self.radius_slider.setFixedWidth(74)
        self.radius_slider.setToolTip("Brush radius in Hammer units (shortcuts: [ and ]). ")
        self.radius_slider.valueChanged.connect(self._update_labels)

        self.strength_label = QLabel("Height: +256", self.sculpt_container)
        self.strength_slider = QSlider(Qt.Orientation.Horizontal, self.sculpt_container)
        self.strength_slider.setRange(1, 20)
        self.strength_slider.setValue(8)
        self.strength_slider.setFixedWidth(68)
        self.strength_slider.setToolTip("How strongly each brush stroke raises, lowers, flattens or smooths terrain.")
        self.strength_slider.valueChanged.connect(self._update_labels)

        self.clear_sculpts_button = QPushButton("Reset", self.sculpt_container)
        self.clear_sculpts_button.setToolTip("Remove all manual sculpt strokes.")
        self.clear_sculpts_button.clicked.connect(self.clear_sculpts_requested)

        s_layout.addWidget(self.radius_label)
        s_layout.addWidget(self.radius_slider)
        s_layout.addWidget(self.strength_label)
        s_layout.addWidget(self.strength_slider)
        s_layout.addWidget(self.clear_sculpts_button)

        # ---- Non-destructive Texture-Alpha-Painting controls ----
        self.texture_paint_container = QWidget(self)
        tp_layout = QHBoxLayout(self.texture_paint_container)
        tp_layout.setContentsMargins(0, 0, 0, 0)
        tp_layout.setSpacing(4)
        self._texture_paint_mode = TexturePaintMode.CLIFF_ROCK
        self.texture_paint_buttons: dict[TexturePaintMode, QToolButton] = {}
        tp_group = QButtonGroup(self)
        tp_group.setExclusive(True)
        for pmode, title, tip in (
            (TexturePaintMode.CLIFF_ROCK, "Cliff / Rock", "Paint cliff/rock blend texture onto terrain (no height rebuild)."),
            (TexturePaintMode.GRASS_FLOOR, "Grass / Floor", "Restore grass/floor layer over cliff rock or dirt."),
            (TexturePaintMode.DIRT_GRAVEL, "Dirt / Gravel", "Paint worn dirt/gravel/sand paths and aprons."),
            (TexturePaintMode.ERASE_PAINT, "Erase Paint", "Restore underlying procedural surface blend where painted."),
        ):
            pbtn = QToolButton(self.texture_paint_container)
            pbtn.setObjectName("mapSegmentButton")
            pbtn.setText(title)
            pbtn.setToolTip(tip)
            pbtn.setCheckable(True)
            pbtn.clicked.connect(lambda _c=False, m=pmode: self._set_texture_paint_mode(m))
            tp_group.addButton(pbtn)
            tp_layout.addWidget(pbtn)
            self.texture_paint_buttons[pmode] = pbtn
        self.texture_paint_buttons[TexturePaintMode.CLIFF_ROCK].setChecked(True)

        self.paint_radius_label = QLabel("Size: 768", self.texture_paint_container)
        self.paint_radius_slider = QSlider(Qt.Orientation.Horizontal, self.texture_paint_container)
        self.paint_radius_slider.setRange(2, 24)  # * 128 HU -> 256..3072 HU
        self.paint_radius_slider.setValue(6)
        self.paint_radius_slider.setFixedWidth(74)
        self.paint_radius_slider.setToolTip("Texture paint brush radius in Hammer units (shortcuts: [ and ]).")
        self.paint_radius_slider.valueChanged.connect(self._on_texture_paint_option_changed)

        self.paint_strength_label = QLabel("Strength: 85%", self.texture_paint_container)
        self.paint_strength_slider = QSlider(Qt.Orientation.Horizontal, self.texture_paint_container)
        self.paint_strength_slider.setRange(2, 20)  # * 5% -> 10%..100%
        self.paint_strength_slider.setValue(17)
        self.paint_strength_slider.setFixedWidth(68)
        self.paint_strength_slider.setToolTip("Opacity / blend strength of each paint stroke.")
        self.paint_strength_slider.valueChanged.connect(self._on_texture_paint_option_changed)

        self.clear_paint_button = QPushButton("Reset", self.texture_paint_container)
        self.clear_paint_button.setToolTip("Remove all manual texture paint strokes.")
        self.clear_paint_button.clicked.connect(self.clear_paint_requested)

        tp_layout.addWidget(self.paint_radius_label)
        tp_layout.addWidget(self.paint_radius_slider)
        tp_layout.addWidget(self.paint_strength_label)
        tp_layout.addWidget(self.paint_strength_slider)
        tp_layout.addWidget(self.clear_paint_button)

        # ---- Build plot controls ----
        self.plot_container = QWidget(self)
        p_layout = QHBoxLayout(self.plot_container)
        p_layout.setContentsMargins(0, 0, 0, 0)
        p_layout.setSpacing(6)
        self.plot_faction_combo = QComboBox(self.plot_container)
        self.plot_faction_combo.setToolTip("Choose which team owns the placed build plot (Auto picks nearest base).")
        self.plot_faction_combo.addItem("Auto team", None)
        self.plot_faction_combo.addItem("BE plot", Faction.BE)
        self.plot_faction_combo.addItem("NF plot", Faction.NF)
        self.plot_radius_label = QLabel("Size: 1536", self.plot_container)
        self.plot_radius_slider = QSlider(Qt.Orientation.Horizontal, self.plot_container)
        self.plot_radius_slider.setRange(4, 24)
        self.plot_radius_slider.setValue(12)
        self.plot_radius_slider.setFixedWidth(95)
        self.plot_radius_slider.setToolTip("Radius of the flat build area (in Hammer units).")
        self.plot_radius_slider.valueChanged.connect(self._update_labels)
        self.propose_plots_button = QPushButton("Auto-place fair plots", self.plot_container)
        self.propose_plots_button.setToolTip("Place symmetric build plots along BE and NF main routes.")
        self.propose_plots_button.clicked.connect(self.propose_plots_requested)
        p_layout.addWidget(self.plot_faction_combo)
        p_layout.addWidget(self.plot_radius_label)
        p_layout.addWidget(self.plot_radius_slider)
        p_layout.addWidget(self.propose_plots_button)

        # ---- Prop placement, spray, erase & polygon-zone controls ----
        self.prop_container = QWidget(self)
        pr_layout = QHBoxLayout(self.prop_container)
        pr_layout.setContentsMargins(0, 0, 0, 0)
        pr_layout.setSpacing(5)
        self._prop_tool_mode = PropToolMode.PLACE
        self._prop_variant = 0
        self._prop_yaw = 0.0
        self._prop_z_offset = 0.0
        self._prop_model_path: str | None = None
        self._prop_mix: tuple = ()

        self.prop_mode_buttons: dict[PropToolMode, QToolButton] = {}
        pm_group = QButtonGroup(self)
        pm_group.setExclusive(True)
        for pmode, title, tip in (
            (PropToolMode.PLACE, "Place", "Click to place one prop at exact yaw & Z offset."),
            (PropToolMode.SPRAY, "Spray", "Drag to spray organically spaced prop clusters."),
            (PropToolMode.ERASE, "Erase", "Drag to erase procedural & manual foliage/rocks in brush radius."),
            (PropToolMode.ZONE, "Zone", "Click vertices to draw a polygon Forest, Bush, Rock or Exclusion zone."),
        ):
            mbtn = QToolButton(self.prop_container)
            mbtn.setObjectName("mapSegmentButton")
            mbtn.setText(title)
            mbtn.setToolTip(tip)
            mbtn.setCheckable(True)
            mbtn.clicked.connect(lambda _c=False, m=pmode: self._set_prop_tool_mode(m))
            pm_group.addButton(mbtn)
            pr_layout.addWidget(mbtn)
            self.prop_mode_buttons[pmode] = mbtn
        self.prop_mode_buttons[PropToolMode.PLACE].setChecked(True)

        self.prop_kind_combo = QComboBox(self.prop_container)
        self.prop_kind_combo.setToolTip("Choose which Empires 3D prop family to place or spray.")
        for kind_id, title in self._PROP_CHOICES:
            self.prop_kind_combo.addItem(title, kind_id)
        self.prop_kind_combo.currentIndexChanged.connect(self._on_prop_kind_changed)

        self.prop_picker_button = QPushButton("Pick 3D…", self.prop_container)
        self.prop_picker_button.setToolTip("Open searchable 3D VPK Prop Picker over all audited catalog models.")
        self.prop_picker_button.clicked.connect(self.prop_picker_requested)

        self.prop_mix_button = QPushButton("Mix…", self.prop_container)
        self.prop_mix_button.setToolTip("Configure weighted multi-model ratios for Spray clusters and Prop Zones.")
        self.prop_mix_button.clicked.connect(self._open_prop_mix_dialog)
        pr_layout.addWidget(self.prop_mix_button)

        self.prop_variant_button = QPushButton("Style #1", self.prop_container)
        self.prop_variant_button.setToolTip("Cycle verified Empires model variant for this prop kind.")
        self.prop_variant_button.clicked.connect(self._cycle_prop_variant)

        self.prop_brush_radius_label = QLabel("Brush: 768", self.prop_container)
        self.prop_brush_radius_slider = QSlider(Qt.Orientation.Horizontal, self.prop_container)
        self.prop_brush_radius_slider.setRange(2, 24)  # * 128 HU -> 256..3072 HU
        self.prop_brush_radius_slider.setValue(6)
        self.prop_brush_radius_slider.setFixedWidth(70)
        self.prop_brush_radius_slider.setToolTip("Prop Spray / Foliage Erase brush radius in HU (shortcuts: [ and ]).")
        self.prop_brush_radius_slider.valueChanged.connect(self._on_prop_brush_changed)

        self.prop_zone_kind_combo = QComboBox(self.prop_container)
        self.prop_zone_kind_combo.setToolTip("Select polygon zone type: Forest, Bush, Rock, or Exclusion clearing.")
        for zkind, zlabel in self._PROP_ZONE_CHOICES:
            self.prop_zone_kind_combo.addItem(zlabel, zkind)
        self.prop_zone_kind_combo.currentIndexChanged.connect(self._on_prop_brush_changed)

        self.prop_density_label = QLabel("Density: 1.0x", self.prop_container)
        self.prop_density_slider = QSlider(Qt.Orientation.Horizontal, self.prop_container)
        self.prop_density_slider.setRange(2, 30)  # * 0.1 -> 0.2x..3.0x
        self.prop_density_slider.setValue(10)
        self.prop_density_slider.setFixedWidth(64)
        self.prop_density_slider.setToolTip("Prop density multiplier for Spray brush and additive Polygon Zones.")
        self.prop_density_slider.valueChanged.connect(self._on_prop_brush_changed)

        self.finish_prop_zone_button = QPushButton("Finish Zone (Enter)", self.prop_container)
        self.finish_prop_zone_button.setObjectName("primaryButton")
        self.finish_prop_zone_button.setToolTip("Close the current polygon prop zone (requires >= 3 points).")
        self.finish_prop_zone_button.clicked.connect(self.finish_prop_zone_requested)

        self.clear_prop_zones_button = QPushButton("Reset", self.prop_container)
        self.clear_prop_zones_button.setToolTip("Clear polygon prop zones or foliage erase strokes.")
        self.clear_prop_zones_button.clicked.connect(self._on_clear_prop_zones_or_erases)

        self.rot_m45 = QToolButton(self.prop_container)
        self.rot_m45.setObjectName("mapLayerButton")
        self.rot_m45.setText("-45°")
        self.rot_m45.setToolTip("Rotate prop 45° counter-clockwise.")
        self.rot_m45.clicked.connect(lambda: self.rotate_prop_yaw(-45.0))
        self.rot_m15 = QToolButton(self.prop_container)
        self.rot_m15.setObjectName("mapLayerButton")
        self.rot_m15.setText("-15°")
        self.rot_m15.setToolTip("Rotate prop 15° counter-clockwise (shortcut: [).")
        self.rot_m15.clicked.connect(lambda: self.rotate_prop_yaw(-15.0))

        self.prop_yaw_label = QLabel("0°", self.prop_container)
        self.prop_yaw_slider = QSlider(Qt.Orientation.Horizontal, self.prop_container)
        self.prop_yaw_slider.setRange(0, 23)  # * 15° -> 0..345°
        self.prop_yaw_slider.setValue(0)
        self.prop_yaw_slider.setFixedWidth(64)
        self.prop_yaw_slider.setToolTip("Prop facing angle in degrees (shortcuts: [ and ]). ")
        self.prop_yaw_slider.valueChanged.connect(self._on_prop_yaw_changed)

        self.rot_p15 = QToolButton(self.prop_container)
        self.rot_p15.setObjectName("mapLayerButton")
        self.rot_p15.setText("+15°")
        self.rot_p15.setToolTip("Rotate prop 15° clockwise (shortcut: ]). ")
        self.rot_p15.clicked.connect(lambda: self.rotate_prop_yaw(15.0))
        self.rot_p45 = QToolButton(self.prop_container)
        self.rot_p45.setObjectName("mapLayerButton")
        self.rot_p45.setText("+45°")
        self.rot_p45.setToolTip("Rotate prop 45° clockwise.")
        self.rot_p45.clicked.connect(lambda: self.rotate_prop_yaw(45.0))

        self.prop_z_label = QLabel("Z +0", self.prop_container)
        self.prop_z_slider = QSlider(Qt.Orientation.Horizontal, self.prop_container)
        self.prop_z_slider.setRange(-8, 16)  # * 8 HU -> -64..+128 HU
        self.prop_z_slider.setValue(0)
        self.prop_z_slider.setFixedWidth(52)
        self.prop_z_slider.setToolTip("Height offset relative to ground snap (0 = flush with terrain).")
        self.prop_z_slider.valueChanged.connect(self._on_prop_z_changed)

        self.prop_ground_button = QToolButton(self.prop_container)
        self.prop_ground_button.setObjectName("mapLayerButton")
        self.prop_ground_button.setText("Ground")
        self.prop_ground_button.setToolTip("Reset height offset to 0 (flush on terrain).")
        self.prop_ground_button.clicked.connect(lambda: self._on_prop_z_changed(0))

        for w in (
            self.prop_kind_combo,
            self.prop_picker_button,
            self.prop_variant_button,
            self.prop_zone_kind_combo,
            self.prop_brush_radius_label,
            self.prop_brush_radius_slider,
            self.prop_density_label,
            self.prop_density_slider,
            self.finish_prop_zone_button,
            self.clear_prop_zones_button,
            self.rot_m45,
            self.rot_m15,
            self.prop_yaw_label,
            self.prop_yaw_slider,
            self.rot_p15,
            self.rot_p45,
            self.prop_z_label,
            self.prop_z_slider,
            self.prop_ground_button,
        ):
            pr_layout.addWidget(w)

        # ---- Route curve & cleanup controls ----
        self.route_container = QWidget(self)
        rt_layout = QHBoxLayout(self.route_container)
        rt_layout.setContentsMargins(0, 0, 0, 0)
        rt_layout.setSpacing(6)
        self._route_width_hu = 2048.0
        self.route_width_label = QLabel("Width: 2048", self.route_container)
        self.route_width_slider = QSlider(Qt.Orientation.Horizontal, self.route_container)
        self.route_width_slider.setRange(4, 64)  # * 64 HU -> 256..4096 HU
        self.route_width_slider.setValue(32)
        self.route_width_slider.setFixedWidth(96)
        self.route_width_slider.setToolTip("Corridor width of the selected route in Hammer units.")
        self.route_width_slider.valueChanged.connect(self._on_route_width_slider_changed)
        self.route_width_slider.sliderReleased.connect(self._on_route_width_slider_released)
        self.bend_radius_label = QLabel("Bend: 1536", self.route_container)
        self.bend_radius_slider = QSlider(Qt.Orientation.Horizontal, self.route_container)
        self.bend_radius_slider.setRange(2, 16)  # * 256 HU -> 512..4096 HU
        self.bend_radius_slider.setValue(6)
        self.bend_radius_slider.setFixedWidth(90)
        self.bend_radius_slider.setToolTip("Bend influence radius in Hammer units (shortcuts: [ and ]). ")
        self.bend_radius_slider.valueChanged.connect(self._on_bend_radius_changed)
        self.simplify_route_button = QPushButton("Smooth & simplify", self.route_container)
        self.simplify_route_button.setToolTip(
            "Reduce dense or jagged route points into a few clean smooth curve handles."
        )
        self.simplify_route_button.clicked.connect(self.simplify_route_requested)
        self.finish_route_button = QPushButton("Finish lane (Enter)", self.route_container)
        self.finish_route_button.setObjectName("primaryButton")
        self.finish_route_button.setToolTip(
            "Finish the current free lane at its last point (automatic terrain ramps carve between elevation levels)."
        )
        self.finish_route_button.clicked.connect(self.finish_route_requested)
        rt_layout.addWidget(self.finish_route_button)
        rt_layout.addWidget(self.route_width_label)
        rt_layout.addWidget(self.route_width_slider)
        rt_layout.addWidget(self.bend_radius_label)
        rt_layout.addWidget(self.bend_radius_slider)
        rt_layout.addWidget(self.simplify_route_button)

        # ---- Free Block Zones editing controls ----
        self.walkability_container = QWidget(self)
        w_layout = QHBoxLayout(self.walkability_container)
        w_layout.setContentsMargins(0, 0, 0, 0)
        w_layout.setSpacing(4)
        self._walkability_mode = "block"  # "block" | "unblock" | "toggle"
        self.walkability_buttons: dict[str, QToolButton] = {}
        w_group = QButtonGroup(self)
        w_group.setExclusive(True)
        for mode_key, title, tip in (
            (
                "block",
                "Block +",
                "Paint invisible tools/toolsclip blocked zones (blocks infantry & vehicles without raising terrain; in VMF mode drag a box or click on a building/roof).",
            ),
            (
                "unblock",
                "Unblock -",
                "Erase painted block zones (or carve openings out of Auto rim on procedural maps).",
            ),
            ("toggle", "Toggle", "Click any coloured zone to flip it between Blocked (red) and Walkable (blue)."),
        ):
            w_btn = QToolButton(self.walkability_container)
            w_btn.setObjectName("mapSegmentButton")
            w_btn.setText(title)
            w_btn.setToolTip(tip)
            w_btn.setCheckable(True)
            w_btn.clicked.connect(lambda _c=False, m=mode_key: self._set_walkability_brush_mode(m))
            w_group.addButton(w_btn)
            w_layout.addWidget(w_btn)
            self.walkability_buttons[mode_key] = w_btn
        self.walkability_buttons["block"].setChecked(True)

        self.walkability_radius_label = QLabel("Size: 768", self.walkability_container)
        self.walkability_radius_slider = QSlider(Qt.Orientation.Horizontal, self.walkability_container)
        self.walkability_radius_slider.setRange(2, 24)  # * 128 HU -> 256..3072 HU
        self.walkability_radius_slider.setValue(6)
        self.walkability_radius_slider.setFixedWidth(74)
        self.walkability_radius_slider.setToolTip("Block Zone brush radius in Hammer units (shortcuts: [ and ]). ")
        self.walkability_radius_slider.valueChanged.connect(self._on_walkability_radius_changed)

        self.walkability_auto_button = QToolButton(self.walkability_container)
        self.walkability_auto_button.setObjectName("mapLayerButton")
        self.walkability_auto_button.setText("Auto rim")
        self.walkability_auto_button.setCheckable(True)
        self.walkability_auto_button.setChecked(True)
        self.walkability_auto_button.setToolTip(
            "Automatically block raised perimeter rims and plateaus. Turn off for 100% manual blocked zones."
        )
        self.walkability_auto_button.clicked.connect(self.walkability_auto_toggled)

        self.walkability_full_height_button = QToolButton(self.walkability_container)
        self.walkability_full_height_button.setObjectName("mapLayerButton")
        self.walkability_full_height_button.setText("Roof → Sky")
        self.walkability_full_height_button.setCheckable(True)
        self.walkability_full_height_button.setChecked(False)
        self.walkability_full_height_button.setToolTip(
            "VMF clip vertical range: 'Roof → Sky' blocks from the clicked roof/surface upward (rooms below stay walkable); "
            "'Full Height' seals from map floor to sky ceiling."
        )
        self.walkability_full_height_button.toggled.connect(self._on_walkability_full_height_toggled)
        self.walkability_full_height_button.setVisible(False)

        self.clear_walkability_button = QPushButton("Reset", self.walkability_container)
        self.clear_walkability_button.setToolTip("Remove all manual blocked-zone paints and overrides.")
        self.clear_walkability_button.clicked.connect(self.clear_walkability_requested)

        w_layout.addWidget(self.walkability_radius_label)
        w_layout.addWidget(self.walkability_radius_slider)
        w_layout.addWidget(self.walkability_auto_button)
        w_layout.addWidget(self.walkability_full_height_button)
        w_layout.addWidget(self.clear_walkability_button)

        # ---- Structure prefab controls (Bridge / Bunker / Retaining Wall) ----
        self.structure_container = QWidget(self)
        st_layout = QHBoxLayout(self.structure_container)
        st_layout.setContentsMargins(0, 0, 0, 0)
        st_layout.setSpacing(3)
        self._structure_kind: StructureKind = StructureKind.BRIDGE
        self.structure_kind_buttons: dict[StructureKind, QToolButton] = {}
        st_group = QButtonGroup(self)
        st_group.setExclusive(True)
        for skind in STRUCTURE_KIND_ORDER:
            spec = STRUCTURE_KIND_SPECS[skind]
            sbtn = QToolButton(self.structure_container)
            sbtn.setObjectName("mapSegmentButton")
            sbtn.setText("Wall" if skind is StructureKind.RETAINING_WALL else spec.short_label)
            sbtn.setToolTip(spec.description)
            sbtn.setCheckable(True)
            sbtn.clicked.connect(lambda _c=False, k=skind: self._set_structure_kind(k))
            st_group.addButton(sbtn)
            st_layout.addWidget(sbtn)
            self.structure_kind_buttons[skind] = sbtn
        self.structure_kind_buttons[StructureKind.BRIDGE].setChecked(True)

        self.structure_rot_m15 = QToolButton(self.structure_container)
        self.structure_rot_m15.setObjectName("mapLayerButton")
        self.structure_rot_m15.setText("-15°")
        self.structure_rot_m15.setToolTip("Rotate structure 15° counter-clockwise (Q).")
        self.structure_rot_m15.clicked.connect(lambda: self.rotate_structure_yaw(-15.0))
        self.structure_yaw_label = QLabel("0°", self.structure_container)
        self.structure_yaw_slider = QSlider(Qt.Orientation.Horizontal, self.structure_container)
        self.structure_yaw_slider.setRange(0, 23)  # * 15 deg -> 0..345
        self.structure_yaw_slider.setValue(0)
        self.structure_yaw_slider.setFixedWidth(44)
        self.structure_yaw_slider.valueChanged.connect(self._on_structure_control_changed)
        self.structure_rot_p15 = QToolButton(self.structure_container)
        self.structure_rot_p15.setObjectName("mapLayerButton")
        self.structure_rot_p15.setText("+15°")
        self.structure_rot_p15.setToolTip("Rotate structure 15° clockwise (E).")
        self.structure_rot_p15.clicked.connect(lambda: self.rotate_structure_yaw(15.0))

        self.structure_length_label = QLabel("L768", self.structure_container)
        self.structure_length_slider = QSlider(Qt.Orientation.Horizontal, self.structure_container)
        self.structure_length_slider.setRange(2, 32)  # * 64 HU -> 128..2048
        self.structure_length_slider.setValue(12)
        self.structure_length_slider.setFixedWidth(44)
        self.structure_length_slider.valueChanged.connect(self._on_structure_control_changed)

        self.structure_width_label = QLabel("W448", self.structure_container)
        self.structure_width_slider = QSlider(Qt.Orientation.Horizontal, self.structure_container)
        self.structure_width_slider.setRange(2, 32)  # * 32 HU -> 64..1024
        self.structure_width_slider.setValue(14)
        self.structure_width_slider.setFixedWidth(42)
        self.structure_width_slider.valueChanged.connect(self._on_structure_control_changed)

        self.structure_height_label = QLabel("H160", self.structure_container)
        self.structure_height_slider = QSlider(Qt.Orientation.Horizontal, self.structure_container)
        self.structure_height_slider.setRange(4, 32)  # * 16 HU -> 64..512
        self.structure_height_slider.setValue(10)
        self.structure_height_slider.setFixedWidth(38)
        self.structure_height_slider.valueChanged.connect(self._on_structure_control_changed)

        for w in (
            self.structure_rot_m15,
            self.structure_yaw_label,
            self.structure_yaw_slider,
            self.structure_rot_p15,
            self.structure_length_label,
            self.structure_length_slider,
            self.structure_width_label,
            self.structure_width_slider,
            self.structure_height_label,
            self.structure_height_slider,
        ):
            st_layout.addWidget(w)

        self._outer.addWidget(self.sculpt_container)
        self._outer.addWidget(self.texture_paint_container)
        self._outer.addWidget(self.walkability_container)
        self._outer.addWidget(self.plot_container)
        self._outer.addWidget(self.prop_container)
        self._outer.addWidget(self.structure_container)
        self._outer.addWidget(self.route_container)
        self.setVisible(False)
        self._update_prop_mode_visibility()
        self._update_labels()

    @property
    def structure_kind(self) -> StructureKind:
        return self._structure_kind

    @property
    def structure_yaw_degrees(self) -> float:
        return float(self.structure_yaw_slider.value() * 15) % 360.0

    @property
    def structure_length_hu(self) -> float:
        return float(self.structure_length_slider.value() * 64)

    @property
    def structure_width_hu(self) -> float:
        return float(self.structure_width_slider.value() * 32)

    @property
    def structure_height_hu(self) -> float:
        return float(self.structure_height_slider.value() * 16)

    def _set_structure_kind(self, kind: StructureKind) -> None:
        self._structure_kind = kind
        if kind in self.structure_kind_buttons:
            self.structure_kind_buttons[kind].setChecked(True)
        d_len, d_wid, d_hei = default_structure_dimensions(kind)
        for slider, val in (
            (self.structure_length_slider, int(round(d_len / 64.0))),
            (self.structure_width_slider, int(round(d_wid / 32.0))),
            (self.structure_height_slider, int(round(d_hei / 16.0))),
        ):
            blocked = slider.blockSignals(True)
            slider.setValue(max(slider.minimum(), min(slider.maximum(), val)))
            slider.blockSignals(blocked)
        self._update_labels()
        self.structure_settings_changed.emit()

    def rotate_structure_yaw(self, delta_deg: float) -> None:
        new_yaw = (self.structure_yaw_degrees + float(delta_deg)) % 360.0
        step = int(round(new_yaw / 15.0)) % 24
        self.structure_yaw_slider.setValue(step)

    def sync_from_structure(self, structure: StructurePrefab) -> None:
        self._structure_kind = structure.kind
        if structure.kind in self.structure_kind_buttons:
            self.structure_kind_buttons[structure.kind].setChecked(True)
        for slider, val in (
            (self.structure_yaw_slider, int(round((structure.yaw_degrees % 360.0) / 15.0)) % 24),
            (self.structure_length_slider, int(round(structure.length_hu / 64.0))),
            (self.structure_width_slider, int(round(structure.width_hu / 32.0))),
            (self.structure_height_slider, int(round(structure.height_hu / 16.0))),
        ):
            blocked = slider.blockSignals(True)
            slider.setValue(max(slider.minimum(), min(slider.maximum(), val)))
            slider.blockSignals(blocked)
        self._update_labels()

    def _on_structure_control_changed(self, _value: int = 0) -> None:
        self._update_labels()
        self.structure_settings_changed.emit()

    @property
    def sculpt_kind(self) -> SculptKind:
        return self._sculpt_kind

    @property
    def vmf_sculpt_mode(self) -> str:
        if self._vmf_alpha_mode is not None:
            return self._vmf_alpha_mode
        return {
            SculptKind.RAISE: "raise",
            SculptKind.LOWER: "lower",
            SculptKind.FLATTEN: "flatten",
            SculptKind.SMOOTH: "smooth",
            SculptKind.PLATEAU: "plateau",
        }.get(self._sculpt_kind, "raise")

    @property
    def vmf_sculpt_strength(self) -> float:
        mode = self.vmf_sculpt_mode
        if mode in ("flatten", "smooth", "alpha_raise", "alpha_lower"):
            return float(self.strength_slider.value() * 5.0)
        return float(self.strength_slider.value() * 12.0)

    def set_vmf_mode(self, enabled: bool) -> None:
        self._vmf_mode = bool(enabled)
        self.alpha_raise_button.setVisible(self._vmf_mode)
        self.alpha_lower_button.setVisible(self._vmf_mode)
        self.plot_faction_combo.setVisible(not self._vmf_mode)
        self.propose_plots_button.setVisible(not self._vmf_mode)
        for proc_only in (SculptKind.RAMP, SculptKind.ROUGHEN, SculptKind.CLIFF):
            btn = self.sculpt_buttons.get(proc_only)
            if btn is not None:
                btn.setVisible(not self._vmf_mode)
        if self._vmf_mode and self._sculpt_kind in (SculptKind.RAMP, SculptKind.ROUGHEN, SculptKind.CLIFF):
            self._sculpt_kind = SculptKind.RAISE
            if self._vmf_alpha_mode is None:
                self.sculpt_buttons[SculptKind.RAISE].setChecked(True)
        if not self._vmf_mode and self._vmf_alpha_mode is not None:
            self._vmf_alpha_mode = None
            self.sculpt_buttons[self._sculpt_kind].setChecked(True)
        self.walkability_buttons["toggle"].setVisible(not self._vmf_mode)
        self.walkability_auto_button.setVisible(not self._vmf_mode)
        self.walkability_full_height_button.setVisible(self._vmf_mode)
        if self._vmf_mode and self._walkability_mode == "toggle":
            self._walkability_mode = "block"
            self.walkability_buttons["block"].setChecked(True)
            self.walkability_radius_label.setVisible(True)
            self.walkability_radius_slider.setVisible(True)
        self._update_labels()

    @property
    def sculpt_radius_hu(self) -> float:
        return float(self.radius_slider.value() * 128)

    @property
    def sculpt_strength(self) -> float:
        if self._sculpt_kind in (SculptKind.FLATTEN, SculptKind.SMOOTH, SculptKind.RAMP):
            return min(1.0, self.strength_slider.value() * 0.05)
        if self._sculpt_kind is SculptKind.ROUGHEN:
            return float(self.strength_slider.value() * 16)
        return float(self.strength_slider.value() * 32)

    @property
    def texture_paint_mode(self) -> TexturePaintMode:
        return self._texture_paint_mode

    @property
    def texture_paint_radius_hu(self) -> float:
        return float(self.paint_radius_slider.value() * 128)

    @property
    def texture_paint_strength(self) -> float:
        return min(1.0, max(0.05, self.paint_strength_slider.value() * 0.05))

    def adjust_texture_paint_radius(self, delta_steps: int) -> None:
        self.paint_radius_slider.setValue(
            max(
                self.paint_radius_slider.minimum(),
                min(self.paint_radius_slider.maximum(), self.paint_radius_slider.value() + delta_steps),
            )
        )

    def set_terrain_style(
        self,
        style: TerrainStyle,
        textures: TextureSettings | None = None,
    ) -> None:
        """Update texture-paint button labels & tooltips to match the active biome & material preset."""

        has_ov = bool(textures is not None and textures.has_surface_overrides())
        key = (
            style,
            textures.preset_key if has_ov else None,
            textures.slots.main_material if has_ov else None,
            textures.slots.path_material if has_ov else None,
        )
        if getattr(self, "_active_paint_label_key", None) == key:
            return
        self._active_paint_label_key = key
        self._active_terrain_style = style
        labels = texture_paint_labels_for_style(style, textures)
        for pmode, (title, tip) in labels.items():
            btn = self.texture_paint_buttons.get(pmode)
            if btn is not None:
                btn.setText(title)
                btn.setToolTip(tip)
        if self.isVisible():
            self.adjustSize()

    def _set_texture_paint_mode(self, mode: TexturePaintMode) -> None:
        self._texture_paint_mode = mode
        if mode in self.texture_paint_buttons:
            self.texture_paint_buttons[mode].setChecked(True)
        self._update_labels()
        self.texture_paint_changed.emit()

    def _on_texture_paint_option_changed(self, _val: int = 0) -> None:
        self._update_labels()
        self.texture_paint_changed.emit()

    @property
    def prop_mix(self) -> tuple:
        return self._prop_mix

    def _open_prop_mix_dialog(self) -> None:
        from .prop_mix_dialog import PropMixDialog

        dlg = PropMixDialog(self._prop_mix, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._prop_mix = dlg.mix_entries()
            self.prop_mix_button.setText(f"Mix ({len(self._prop_mix)})…" if self._prop_mix else "Mix…")
            self.prop_options_changed.emit()

    @property
    def prop_tool_mode(self) -> PropToolMode:
        return self._prop_tool_mode

    @property
    def prop_model_path(self) -> str | None:
        return self._prop_model_path

    @property
    def prop_brush_radius_hu(self) -> float:
        return float(self.prop_brush_radius_slider.value() * 128)

    @property
    def prop_density(self) -> float:
        return round(self.prop_density_slider.value() * 0.1, 2)

    @property
    def prop_zone_kind(self) -> PropZoneKind:
        data = self.prop_zone_kind_combo.currentData()
        if isinstance(data, PropZoneKind):
            return data
        if isinstance(data, str):
            try:
                return PropZoneKind(data)
            except ValueError:
                pass
        return PropZoneKind.FOREST

    def adjust_prop_brush_radius(self, delta_steps: int) -> None:
        self.prop_brush_radius_slider.setValue(
            max(
                self.prop_brush_radius_slider.minimum(),
                min(self.prop_brush_radius_slider.maximum(), self.prop_brush_radius_slider.value() + delta_steps),
            )
        )

    def set_prop_model_path(self, model_path: str | None, *, kind_id: str | None = None, emit: bool = True) -> None:
        self._prop_model_path = model_path.strip().replace("\\", "/").lstrip("/").lower() if model_path else None
        if kind_id is not None:
            idx = self.prop_kind_combo.findData(kind_id)
            if idx >= 0:
                was = self.prop_kind_combo.blockSignals(True)
                self.prop_kind_combo.setCurrentIndex(idx)
                self.prop_kind_combo.blockSignals(was)
        self._update_labels()
        if emit:
            self.prop_options_changed.emit()

    def _set_prop_tool_mode(self, mode: PropToolMode) -> None:
        self._prop_tool_mode = mode
        if mode in self.prop_mode_buttons:
            self.prop_mode_buttons[mode].setChecked(True)
        self._update_prop_mode_visibility()
        self._update_labels()
        self.prop_tool_mode_changed.emit()

    def _on_prop_brush_changed(self, _val: int = 0) -> None:
        self._update_prop_mode_visibility()
        self._update_labels()
        self.prop_tool_mode_changed.emit()

    def _on_clear_prop_zones_or_erases(self) -> None:
        if self._prop_tool_mode is PropToolMode.ERASE:
            self.clear_foliage_erases_requested.emit()
        else:
            self.clear_prop_zones_requested.emit()

    def _update_prop_mode_visibility(self, *, select_mode: bool = False, zone_drawing: bool = False) -> None:
        mode = PropToolMode.PLACE if select_mode else self._prop_tool_mode
        for btn in self.prop_mode_buttons.values():
            btn.setVisible(not select_mode)
        is_place = mode is PropToolMode.PLACE
        is_spray = mode is PropToolMode.SPRAY
        is_erase = mode is PropToolMode.ERASE
        is_zone = mode is PropToolMode.ZONE
        self.prop_kind_combo.setVisible(is_place or is_spray)
        self.prop_picker_button.setVisible(is_place or is_spray)
        self.prop_variant_button.setVisible(is_place)
        self.prop_zone_kind_combo.setVisible(is_zone)
        self.prop_brush_radius_label.setVisible(is_spray or is_erase)
        self.prop_brush_radius_slider.setVisible(is_spray or is_erase)
        show_density = is_spray or (is_zone and self.prop_zone_kind is not PropZoneKind.EXCLUSION)
        self.prop_mix_button.setVisible(show_density)
        self.prop_density_label.setVisible(show_density)
        self.prop_density_slider.setVisible(show_density)
        self.finish_prop_zone_button.setVisible(is_zone and zone_drawing)
        self.clear_prop_zones_button.setVisible(is_zone or is_erase)
        self.clear_prop_zones_button.setText("Reset Erases" if is_erase else "Reset Zones")
        for w in (
            self.rot_m45,
            self.rot_m15,
            self.prop_yaw_label,
            self.prop_yaw_slider,
            self.rot_p15,
            self.rot_p45,
            self.prop_z_label,
            self.prop_z_slider,
            self.prop_ground_button,
        ):
            w.setVisible(is_place)

    @property
    def plot_radius_hu(self) -> float:
        return float(self.plot_radius_slider.value() * 128)

    @property
    def plot_faction(self) -> Faction | None:
        return self.plot_faction_combo.currentData()

    @property
    def prop_kind_id(self) -> str:
        return str(self.prop_kind_combo.currentData() or "tree")

    @property
    def prop_variant(self) -> int:
        return self._prop_variant

    @property
    def prop_yaw_degrees(self) -> float:
        return self._prop_yaw

    @property
    def prop_z_offset_hu(self) -> float:
        return self._prop_z_offset

    @property
    def bend_radius_hu(self) -> float:
        return float(self.bend_radius_slider.value() * 256)

    @property
    def route_width_hu(self) -> float:
        return self._route_width_hu

    def set_route_width(self, width_hu: float) -> None:
        """Load the selected route's corridor width without emitting edit signals."""

        self._route_width_hu = max(1.0, float(width_hu))
        step = max(
            self.route_width_slider.minimum(),
            min(self.route_width_slider.maximum(), round(self._route_width_hu / 64.0)),
        )
        was_blocked = self.route_width_slider.blockSignals(True)
        self.route_width_slider.setValue(step)
        self.route_width_slider.blockSignals(was_blocked)
        self.route_width_label.setText(f"Width: {self._route_width_hu:g}")
        self.adjustSize()

    def _on_route_width_slider_changed(self, value: int) -> None:
        self._route_width_hu = float(value * 64)
        self.route_width_label.setText(f"Width: {self._route_width_hu:.0f}")
        self.adjustSize()
        if self.route_width_slider.isSliderDown():
            self.route_width_previewed.emit(self._route_width_hu)
        else:
            self.route_width_committed.emit(self._route_width_hu)

    def _on_route_width_slider_released(self) -> None:
        self._route_width_hu = float(self.route_width_slider.value() * 64)
        self.route_width_label.setText(f"Width: {self._route_width_hu:.0f}")
        self.route_width_committed.emit(self._route_width_hu)

    @property
    def walkability_brush_mode(self) -> str:
        return self._walkability_mode

    @property
    def walkability_radius_hu(self) -> float:
        return float(self.walkability_radius_slider.value() * 128)

    def adjust_walkability_radius(self, delta_steps: int) -> None:
        self.walkability_radius_slider.setValue(
            max(
                self.walkability_radius_slider.minimum(),
                min(self.walkability_radius_slider.maximum(), self.walkability_radius_slider.value() + delta_steps),
            )
        )

    def set_walkability_auto_checked(self, enabled: bool) -> None:
        was = self.walkability_auto_button.blockSignals(True)
        self.walkability_auto_button.setChecked(bool(enabled))
        self.walkability_auto_button.blockSignals(was)

    def _set_walkability_brush_mode(self, mode: str) -> None:
        self._walkability_mode = mode
        if mode in self.walkability_buttons:
            self.walkability_buttons[mode].setChecked(True)
        is_brush = mode in ("block", "unblock")
        self.walkability_radius_label.setVisible(is_brush)
        self.walkability_radius_slider.setVisible(is_brush)
        self._update_labels()
        self.walkability_options_changed.emit()

    @property
    def walkability_vmf_full_height(self) -> bool:
        return bool(self.walkability_full_height_button.isChecked())

    def _on_walkability_full_height_toggled(self, checked: bool) -> None:
        self.walkability_full_height_button.setText("Full Height" if checked else "Roof → Sky")
        self._update_labels()
        self.walkability_options_changed.emit()

    def _on_walkability_radius_changed(self, _value: int) -> None:
        self._update_labels()
        self.walkability_options_changed.emit()

    def adjust_sculpt_radius(self, delta_steps: int) -> None:
        self.radius_slider.setValue(max(self.radius_slider.minimum(), min(self.radius_slider.maximum(), self.radius_slider.value() + delta_steps)))

    def adjust_bend_radius(self, delta_steps: int) -> None:
        self.bend_radius_slider.setValue(
            max(self.bend_radius_slider.minimum(), min(self.bend_radius_slider.maximum(), self.bend_radius_slider.value() + delta_steps))
        )

    def rotate_prop_yaw(self, delta_degrees: float) -> None:
        self._prop_yaw = (self._prop_yaw + delta_degrees) % 360.0
        self._sync_prop_sliders()
        self.prop_options_changed.emit()

    def set_prop_values(
        self,
        kind_id: str,
        variant: int,
        yaw_degrees: float,
        z_offset_hu: float,
        *,
        model_path: str | None = None,
    ) -> None:
        """Load an existing selected prop's values without firing edit signals."""

        idx = self.prop_kind_combo.findData(kind_id)
        if idx >= 0:
            was_blocked = self.prop_kind_combo.blockSignals(True)
            self.prop_kind_combo.setCurrentIndex(idx)
            self.prop_kind_combo.blockSignals(was_blocked)
        self._prop_variant = int(variant)
        self._prop_yaw = float(yaw_degrees) % 360.0
        self._prop_z_offset = float(z_offset_hu)
        self._prop_model_path = model_path
        self._sync_prop_sliders()
        self.prop_display_changed.emit()

    def _cycle_prop_variant(self) -> None:
        self._prop_model_path = None
        self._prop_variant = (self._prop_variant + 1) % len(PROP_MODELS[self.prop_kind_id])
        self._update_labels()
        self.prop_options_changed.emit()

    def _sync_prop_sliders(self) -> None:
        for slider, value in (
            (self.prop_yaw_slider, round(self._prop_yaw / 15.0) % 24),
            (self.prop_z_slider, round(self._prop_z_offset / 8.0)),
        ):
            was_blocked = slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(was_blocked)
        self._update_labels()

    def _on_prop_yaw_changed(self, value: int) -> None:
        self._prop_yaw = float(value * 15)
        self._update_labels()
        self.prop_options_changed.emit()

    def _on_prop_z_changed(self, value: int) -> None:
        self._prop_z_offset = float(value * 8)
        self._sync_prop_sliders()
        self.prop_options_changed.emit()

    def _on_prop_kind_changed(self) -> None:
        self._prop_model_path = None
        self._update_labels()
        self.prop_options_changed.emit()

    def _on_bend_radius_changed(self, _value: int) -> None:
        self._update_labels()
        self.bend_radius_changed.emit(self.bend_radius_hu)

    def _set_sculpt_kind(self, kind: SculptKind) -> None:
        self._vmf_alpha_mode = None
        self._sculpt_kind = kind
        self.sculpt_buttons[kind].setChecked(True)
        if kind is SculptKind.RAMP:
            # Default Ramp strength to 100% (1.0) so graded ramp slope matches the live slope badge.
            self.strength_slider.blockSignals(True)
            self.strength_slider.setValue(self.strength_slider.maximum())
            self.strength_slider.blockSignals(False)
        self._update_labels()
        self.sculpt_changed.emit()

    def _set_vmf_alpha_mode(self, mode: str) -> None:
        self._vmf_alpha_mode = mode
        self._update_labels()
        self.sculpt_changed.emit()

    def sync_sculpt_options_from(self, other: "MapToolOptionsBar") -> None:
        """Mirror sculpt, texture-paint, walkability, and prop tool options from another view without signals."""
        self._sculpt_kind = other._sculpt_kind
        self._vmf_alpha_mode = other._vmf_alpha_mode
        if self._vmf_alpha_mode == "alpha_raise":
            self.alpha_raise_button.setChecked(True)
        elif self._vmf_alpha_mode == "alpha_lower":
            self.alpha_lower_button.setChecked(True)
        else:
            self.sculpt_buttons[self._sculpt_kind].setChecked(True)
        for dst, src in (
            (self.radius_slider, other.radius_slider),
            (self.strength_slider, other.strength_slider),
            (self.paint_radius_slider, other.paint_radius_slider),
            (self.paint_strength_slider, other.paint_strength_slider),
            (self.prop_brush_radius_slider, other.prop_brush_radius_slider),
            (self.prop_density_slider, other.prop_density_slider),
            (self.structure_yaw_slider, other.structure_yaw_slider),
            (self.structure_length_slider, other.structure_length_slider),
            (self.structure_width_slider, other.structure_width_slider),
            (self.structure_height_slider, other.structure_height_slider),
        ):
            blocked = dst.blockSignals(True)
            dst.setValue(src.value())
            dst.blockSignals(blocked)
        self._structure_kind = other._structure_kind
        if self._structure_kind in self.structure_kind_buttons:
            self.structure_kind_buttons[self._structure_kind].setChecked(True)
        self._texture_paint_mode = other._texture_paint_mode
        if self._texture_paint_mode in self.texture_paint_buttons:
            self.texture_paint_buttons[self._texture_paint_mode].setChecked(True)
        self._prop_tool_mode = other._prop_tool_mode
        if self._prop_tool_mode in self.prop_mode_buttons:
            self.prop_mode_buttons[self._prop_tool_mode].setChecked(True)
        self._prop_model_path = other._prop_model_path
        z_blocked = self.prop_zone_kind_combo.blockSignals(True)
        self.prop_zone_kind_combo.setCurrentIndex(other.prop_zone_kind_combo.currentIndex())
        self.prop_zone_kind_combo.blockSignals(z_blocked)
        self.sync_walkability_options_from(other)
        self._update_prop_mode_visibility()
        self._update_labels()

    def sync_walkability_options_from(self, other: "MapToolOptionsBar") -> None:
        """Mirror Block Zones brush mode, size, and Auto toggle from another view without emitting signals."""
        self._walkability_mode = other._walkability_mode
        if self._walkability_mode in self.walkability_buttons:
            self.walkability_buttons[self._walkability_mode].setChecked(True)
        is_brush = self._walkability_mode in ("block", "unblock")
        self.walkability_radius_label.setVisible(is_brush)
        self.walkability_radius_slider.setVisible(is_brush)
        fh_blocked = self.walkability_full_height_button.blockSignals(True)
        fh_checked = other.walkability_full_height_button.isChecked()
        self.walkability_full_height_button.setChecked(fh_checked)
        self.walkability_full_height_button.setText("Full Height" if fh_checked else "Roof → Sky")
        self.walkability_full_height_button.blockSignals(fh_blocked)
        blocked = self.walkability_radius_slider.blockSignals(True)
        self.walkability_radius_slider.setValue(other.walkability_radius_slider.value())
        self.walkability_radius_slider.blockSignals(blocked)
        self.set_walkability_auto_checked(other.walkability_auto_button.isChecked())
        self.clear_walkability_button.setEnabled(other.clear_walkability_button.isEnabled())

    def _update_labels(self) -> None:
        self.radius_label.setText(f"Size: {self.sculpt_radius_hu:.0f}")
        self.walkability_radius_label.setText(f"Size: {self.walkability_radius_hu:.0f}")
        if self._vmf_alpha_mode == "alpha_raise":
            self.strength_label.setText(f"Alpha: +{self.strength_slider.value() * 5}%")
        elif self._vmf_alpha_mode == "alpha_lower":
            self.strength_label.setText(f"Alpha: -{self.strength_slider.value() * 5}%")
        elif self._sculpt_kind in (SculptKind.FLATTEN, SculptKind.SMOOTH, SculptKind.RAMP):
            self.strength_label.setText(f"Blend: {self.sculpt_strength:.0%}")
        elif self._sculpt_kind is SculptKind.ROUGHEN:
            self.strength_label.setText(f"Relief: ±{self.sculpt_strength:.0f}")
        elif self._sculpt_kind is SculptKind.LOWER:
            self.strength_label.setText(f"Depth: -{self.sculpt_strength:.0f}")
        else:
            self.strength_label.setText(f"Height: +{self.sculpt_strength:.0f}")
        self.paint_radius_label.setText(f"Size: {self.texture_paint_radius_hu:.0f}")
        self.paint_strength_label.setText(f"Strength: {self.texture_paint_strength:.0%}")
        self.prop_brush_radius_label.setText(f"Brush: {self.prop_brush_radius_hu:.0f}")
        self.prop_density_label.setText(f"Density: {self.prop_density:.1f}x")
        if self._prop_model_path:
            stem = self._prop_model_path.rsplit("/", 1)[-1]
            if stem.endswith(".mdl"):
                stem = stem[:-4]
            self.prop_picker_button.setText(f"3D: {stem[:14]}…" if len(stem) > 15 else f"3D: {stem}")
            self.prop_picker_button.setToolTip(f"Pinned audited model: {self._prop_model_path}\nClick to pick another or reset to Auto.")
        else:
            self.prop_picker_button.setText("Pick 3D…")
            self.prop_picker_button.setToolTip("Open searchable 3D VPK Prop Picker over all audited catalog models.")
        self.plot_radius_label.setText(f"Size: {self.plot_radius_hu:.0f}")
        self.prop_yaw_label.setText(f"{self.prop_yaw_degrees:.0f}°")
        self.prop_z_label.setText(f"Z {self.prop_z_offset_hu:+.0f}")
        self.structure_yaw_label.setText(f"{self.structure_yaw_degrees:.0f}°")
        self.structure_length_label.setText(f"L{self.structure_length_hu:.0f}")
        self.structure_width_label.setText(f"W{self.structure_width_hu:.0f}")
        self.structure_height_label.setText(f"H{self.structure_height_hu:.0f}")
        self.bend_radius_label.setText(f"Bend: {self.bend_radius_hu:.0f}")
        variant = self._prop_variant % len(PROP_MODELS[self.prop_kind_id])
        self.prop_variant_button.setText(f"Style #{variant + 1}")
        self.adjustSize()

    def show_for_tool(
        self,
        tool: EditorTool,
        *,
        prop_selected: bool = False,
        structure_selected: bool = False,
        route_selected: bool = False,
        route_drawing: bool = False,
        can_finish_route: bool = True,
        prop_zone_drawing: bool = False,
        can_finish_prop_zone: bool = False,
    ) -> None:
        show_sculpt = tool is EditorTool.SCULPT
        show_paint = (not self._vmf_mode) and (tool is EditorTool.TEXTURE_PAINT)
        show_walkability = tool is EditorTool.WALKABILITY_ZONE
        show_plot = tool is EditorTool.BUILD_PLOT
        show_prop = (not self._vmf_mode) and (tool is EditorTool.PROP or (tool is EditorTool.SELECT and prop_selected))
        show_structure = (not self._vmf_mode) and (
            tool is EditorTool.STRUCTURE or (tool is EditorTool.SELECT and structure_selected)
        )
        show_curve_controls = (not self._vmf_mode) and (
            tool is EditorTool.CURVE_ROUTE or (tool is EditorTool.SELECT and route_selected)
        )
        show_finish = route_drawing and tool in (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE)
        show_route = show_curve_controls or show_finish
        self.prop_kind_combo.setToolTip(
            "Replace the selected prop(s) with this model type." if tool is EditorTool.SELECT
            else "Choose the prop model type to place or spray."
        )
        if show_prop:
            self._update_prop_mode_visibility(
                select_mode=(tool is EditorTool.SELECT),
                zone_drawing=prop_zone_drawing,
            )
            self.finish_prop_zone_button.setEnabled(bool(can_finish_prop_zone))
        self.finish_route_button.setVisible(show_finish)
        self.finish_route_button.setEnabled(show_finish and bool(can_finish_route))
        self.route_width_label.setVisible(show_curve_controls and route_selected)
        self.route_width_slider.setVisible(show_curve_controls and route_selected)
        self.bend_radius_label.setVisible(show_curve_controls)
        self.bend_radius_slider.setVisible(show_curve_controls)
        self.simplify_route_button.setVisible(show_curve_controls)
        self.simplify_route_button.setEnabled(route_selected)
        self.sculpt_container.setVisible(show_sculpt)
        self.texture_paint_container.setVisible(show_paint)
        self.walkability_container.setVisible(show_walkability)
        self.plot_container.setVisible(show_plot)
        self.prop_container.setVisible(show_prop)
        self.structure_container.setVisible(show_structure)
        self.route_container.setVisible(show_route)
        visible = (
            show_sculpt or show_paint or show_walkability or show_plot or show_prop or show_structure or show_route
        )
        self.setVisible(visible)
        if visible:
            self.adjustSize()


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
        self.action_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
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
            ("Editing Shortcuts", "<b>Esc</b> cancel action / back to Select &nbsp;·&nbsp; <b>[ / ]</b> brush/bend size or rotate prop ±15° &nbsp;·&nbsp; <b>Ctrl+Z / Ctrl+Y</b> Undo / Redo"),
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
        for row, tool in enumerate(EditorTool):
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

    def show_text(self, text: str) -> None:
        self.setText(text)
        self.adjustSize()
        self.setVisible(bool(text))
        parent = self.parentWidget()
        if parent is not None:
            self.move(max(8, (parent.width() - self.width()) // 2), parent.height() - self.height() - 12)


class MapCursorHud(QLabel):
    """Compact live coordinate / height / slope / zone readout at the bottom-right of the map."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("mapCursorHud")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setVisible(False)

    def show_text(self, text: str) -> None:
        self.setText(text)
        self.adjustSize()
        self.setVisible(bool(text))
        parent = self.parentWidget()
        if parent is not None:
            self.move(max(8, parent.width() - self.width() - 12), parent.height() - self.height() - 12)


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
    "tool_icon",
]
