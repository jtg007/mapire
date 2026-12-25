"""2× oversampled dual-state vector icons, biome swatches, and studio bar primitives.

Shared by ``ui/tool_options_bar.py`` so every contextual tool bar in 2D and 3D
uses crisp monochrome glyphs that automatically invert ink on active accent pills.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QFrame, QHBoxLayout, QScrollArea, QSizePolicy, QWidget

from core import Faction, PropZoneKind, STRUCTURE_KIND_SPECS, TerrainStyle, TexturePaintMode, TextureSettings

from .branding import BE_BLUE, NF_RED, RESOURCE_GREEN
from .inspector_ui import ScrubSlider
from .tools import Selection, SelectionKind

INK_NORMAL = "#b6becb"
INK_ACTIVE = "#0e131b"
INK_DISABLED = "#555a66"
INK_DANGER = "#f2858a"
INK_DANGER_ACTIVE = "#ffffff"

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

PAINT_SWATCHES_BY_LABEL: dict[str, str] = {
    "Canyon Rock": "#7b8089",
    "Cliff / Rock": "#7b8089",
    "Mesa Rock": "#b86145",
    "Desert Rock": "#a5835f",
    "Alpine Slate": "#646d7b",
    "Coastal Rock": "#6a727d",
    "Meadow Grass": "#62a352",
    "Grass / Floor": "#62a352",
    "Lush Grass": "#56a65a",
    "Grass": "#62a352",
    "Desert Sand": "#d7b97e",
    "Alpine Snow": "#e3ebf4",
    "Worn Dirt": "#967856",
    "Dirt / Gravel": "#967856",
    "Packed Gravel": "#8e949f",
    "Beach Sand": "#dfc68b",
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

    if style in (TerrainStyle.HIGHLANDS, TerrainStyle.MOUNTAIN_FORTRESS):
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


def _draw_option_glyph(painter: QPainter, name: str, ink: QColor) -> None:
    """Draw a 16×16 logical vector glyph matching Mapire's 1.45 px stroke language."""

    pen = QPen(ink, 1.45, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    if name == "sculpt_raise":
        hill = QPainterPath(QPointF(1.8, 13.0))
        hill.cubicTo(QPointF(4.6, 13.0), QPointF(5.5, 7.6), QPointF(8.0, 7.6))
        hill.cubicTo(QPointF(10.5, 7.6), QPointF(11.4, 13.0), QPointF(14.2, 13.0))
        painter.drawPath(hill)
        painter.drawLine(QPointF(8.0, 2.3), QPointF(8.0, 6.0))
        painter.drawPolyline(QPolygonF([QPointF(5.8, 4.3), QPointF(8.0, 2.2), QPointF(10.2, 4.3)]))
    elif name == "sculpt_lower":
        valley = QPainterPath(QPointF(1.8, 7.8))
        valley.cubicTo(QPointF(4.6, 7.8), QPointF(5.5, 13.2), QPointF(8.0, 13.2))
        valley.cubicTo(QPointF(10.5, 13.2), QPointF(11.4, 7.8), QPointF(14.2, 7.8))
        painter.drawPath(valley)
        painter.drawLine(QPointF(8.0, 2.4), QPointF(8.0, 6.2))
        painter.drawPolyline(QPolygonF([QPointF(5.8, 4.3), QPointF(8.0, 6.4), QPointF(10.2, 4.3)]))
    elif name == "sculpt_flatten":
        painter.drawLine(QPointF(2.0, 9.2), QPointF(14.0, 9.2))
        painter.drawLine(QPointF(8.0, 2.4), QPointF(8.0, 6.4))
        painter.drawPolyline(QPolygonF([QPointF(5.9, 4.6), QPointF(8.0, 6.6), QPointF(10.1, 4.6)]))
        painter.setPen(QPen(ink, 1.15, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(3.2, 12.6), QPointF(12.8, 12.6))
    elif name == "sculpt_smooth":
        wave = QPainterPath(QPointF(1.8, 11.4))
        wave.cubicTo(QPointF(4.8, 11.4), QPointF(5.0, 4.6), QPointF(8.0, 4.6))
        wave.cubicTo(QPointF(11.0, 4.6), QPointF(11.2, 11.4), QPointF(14.2, 11.4))
        painter.drawPath(wave)
    elif name == "sculpt_plateau":
        painter.drawPolyline(QPolygonF([QPointF(1.8, 12.8), QPointF(4.6, 5.4), QPointF(11.4, 5.4), QPointF(14.2, 12.8)]))
        painter.drawLine(QPointF(1.8, 12.8), QPointF(14.2, 12.8))
    elif name == "sculpt_ramp":
        painter.drawPolyline(QPolygonF([QPointF(1.8, 12.4), QPointF(4.4, 12.4), QPointF(11.6, 4.4), QPointF(14.2, 4.4)]))
        painter.setPen(QPen(ink, 1.15, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(4.4, 12.4), QPointF(14.2, 12.4))
    elif name == "sculpt_roughen":
        painter.drawPolyline(
            QPolygonF([
                QPointF(1.8, 11.4),
                QPointF(4.0, 6.4),
                QPointF(6.0, 10.6),
                QPointF(8.3, 4.2),
                QPointF(10.6, 10.4),
                QPointF(12.4, 6.8),
                QPointF(14.2, 11.4),
            ])
        )
    elif name == "sculpt_cliff":
        painter.drawPolyline(QPolygonF([QPointF(1.8, 4.2), QPointF(7.2, 4.2), QPointF(8.4, 12.6), QPointF(14.2, 12.6)]))
        painter.drawLine(QPointF(4.4, 7.6), QPointF(7.6, 7.6))
        painter.drawLine(QPointF(5.4, 10.2), QPointF(8.0, 10.2))
    elif name in ("blend_plus", "blend_minus"):
        painter.drawPolygon(QPolygonF([QPointF(6.2, 2.6), QPointF(10.6, 5.6), QPointF(6.2, 8.6), QPointF(1.8, 5.6)]))
        painter.drawPolyline(QPolygonF([QPointF(1.8, 9.0), QPointF(6.2, 12.0), QPointF(9.0, 10.1)]))
        painter.drawLine(QPointF(10.0, 11.8), QPointF(14.2, 11.8))
        if name == "blend_plus":
            painter.drawLine(QPointF(12.1, 9.7), QPointF(12.1, 13.9))
    elif name == "erase":
        painter.drawPolygon(
            QPolygonF([QPointF(2.8, 10.4), QPointF(8.6, 3.6), QPointF(13.4, 7.8), QPointF(8.4, 13.0), QPointF(4.4, 13.0)])
        )
        painter.drawLine(QPointF(6.1, 6.6), QPointF(10.6, 10.5))
        painter.drawLine(QPointF(2.4, 13.0), QPointF(13.8, 13.0))
    elif name == "prop_place":
        painter.drawPolygon(
            QPolygonF([
                QPointF(8.0, 2.2),
                QPointF(12.0, 7.4),
                QPointF(9.6, 7.4),
                QPointF(12.6, 11.4),
                QPointF(3.4, 11.4),
                QPointF(6.4, 7.4),
                QPointF(4.0, 7.4),
            ])
        )
        painter.drawLine(QPointF(8.0, 11.4), QPointF(8.0, 13.8))
    elif name == "prop_spray":
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(ink)
        for cx, cy, r in (
            (5.2, 5.2, 1.5),
            (10.4, 4.2, 1.3),
            (8.2, 8.0, 1.7),
            (4.4, 10.8, 1.3),
            (11.6, 10.2, 1.5),
            (8.0, 12.6, 1.15),
        ):
            painter.drawEllipse(QPointF(cx, cy), r, r)
    elif name == "prop_zone":
        poly = QPolygonF([QPointF(3.2, 4.4), QPointF(12.4, 3.2), QPointF(13.4, 11.2), QPointF(5.2, 13.0), QPointF(2.4, 8.6)])
        painter.drawPolygon(poly)
        painter.setBrush(ink)
        for pt in poly:
            painter.drawEllipse(pt, 1.25, 1.25)
    elif name == "cube_3d":
        painter.drawPolygon(
            QPolygonF([QPointF(8.0, 2.0), QPointF(13.4, 5.0), QPointF(13.4, 11.0), QPointF(8.0, 14.0), QPointF(2.6, 11.0), QPointF(2.6, 5.0)])
        )
        painter.drawPolyline(QPolygonF([QPointF(2.6, 5.0), QPointF(8.0, 8.0), QPointF(13.4, 5.0)]))
        painter.drawLine(QPointF(8.0, 8.0), QPointF(8.0, 14.0))
    elif name == "mix":
        for y, knob_x in ((4.2, 5.6), (8.0, 10.8), (11.8, 7.2)):
            painter.drawLine(QPointF(2.2, y), QPointF(13.8, y))
            painter.setBrush(ink)
            painter.drawEllipse(QPointF(knob_x, y), 1.5, 1.5)
            painter.setBrush(Qt.BrushStyle.NoBrush)
    elif name == "ground":
        painter.drawLine(QPointF(8.0, 2.2), QPointF(8.0, 10.2))
        painter.drawPolyline(QPolygonF([QPointF(5.2, 7.6), QPointF(8.0, 10.4), QPointF(10.8, 7.6)]))
        painter.drawLine(QPointF(2.4, 13.2), QPointF(13.6, 13.2))
    elif name == "struct_bridge":
        painter.drawLine(QPointF(1.8, 6.2), QPointF(14.2, 6.2))
        painter.drawLine(QPointF(1.8, 4.2), QPointF(14.2, 4.2))
        painter.drawLine(QPointF(4.0, 6.2), QPointF(4.0, 12.8))
        painter.drawLine(QPointF(12.0, 6.2), QPointF(12.0, 12.8))
        arch = QPainterPath(QPointF(4.0, 11.8))
        arch.quadTo(QPointF(8.0, 6.8), QPointF(12.0, 11.8))
        painter.drawPath(arch)
    elif name == "struct_bunker":
        painter.drawPolygon(QPolygonF([QPointF(2.0, 12.6), QPointF(3.8, 5.6), QPointF(12.2, 5.6), QPointF(14.0, 12.6)]))
        painter.drawLine(QPointF(5.6, 8.8), QPointF(10.4, 8.8))
    elif name == "struct_wall":
        painter.drawPolyline(QPolygonF([QPointF(2.2, 12.8), QPointF(2.2, 3.6), QPointF(7.0, 3.6), QPointF(9.6, 12.8), QPointF(13.8, 12.8)]))
        painter.drawLine(QPointF(2.2, 7.8), QPointF(8.2, 7.8))
    elif name == "block_add":
        painter.drawEllipse(QPointF(8.0, 8.0), 5.6, 5.6)
        painter.drawLine(QPointF(4.3, 4.3), QPointF(11.7, 11.7))
    elif name == "block_toggle":
        painter.drawPolyline(QPolygonF([QPointF(3.0, 6.0), QPointF(13.0, 6.0), QPointF(10.5, 3.5)]))
        painter.drawPolyline(QPolygonF([QPointF(13.0, 10.0), QPointF(3.0, 10.0), QPointF(5.5, 12.5)]))
    elif name == "auto_rim":
        painter.drawRoundedRect(QRectF(2.4, 2.4, 11.2, 11.2), 2.0, 2.0)
        painter.setPen(QPen(ink, 1.15, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap))
        painter.drawRect(QRectF(5.6, 5.6, 4.8, 4.8))
    elif name == "simplify":
        curve = QPainterPath(QPointF(2.4, 12.0))
        curve.cubicTo(QPointF(5.0, 3.2), QPointF(11.0, 12.8), QPointF(13.6, 4.0))
        painter.drawPath(curve)
        painter.setBrush(ink)
        painter.drawEllipse(QPointF(2.4, 12.0), 1.4, 1.4)
        painter.drawEllipse(QPointF(13.6, 4.0), 1.4, 1.4)
    elif name == "check":
        painter.drawPolyline(QPolygonF([QPointF(3.0, 8.4), QPointF(6.5, 12.0), QPointF(13.2, 4.4)]))
    elif name == "sparkle":
        star = QPainterPath(QPointF(8.0, 2.0))
        star.quadTo(QPointF(8.0, 8.0), QPointF(14.0, 8.0))
        star.quadTo(QPointF(8.0, 8.0), QPointF(8.0, 14.0))
        star.quadTo(QPointF(8.0, 8.0), QPointF(2.0, 8.0))
        star.quadTo(QPointF(8.0, 8.0), QPointF(8.0, 2.0))
        painter.drawPath(star)
    elif name == "reset":
        painter.drawArc(QRectF(3.0, 3.0, 10.0, 10.0), 45 * 16, 275 * 16)
        painter.drawPolyline(QPolygonF([QPointF(5.6, 2.4), QPointF(3.2, 5.0), QPointF(6.4, 5.6)]))
    elif name == "trash":
        painter.drawLine(QPointF(2.8, 4.4), QPointF(13.2, 4.4))
        painter.drawPolyline(QPolygonF([QPointF(6.0, 4.4), QPointF(6.5, 2.4), QPointF(9.5, 2.4), QPointF(10.0, 4.4)]))
        painter.drawPolyline(QPolygonF([QPointF(4.2, 4.4), QPointF(4.9, 13.4), QPointF(11.1, 13.4), QPointF(11.8, 4.4)]))
        painter.drawLine(QPointF(6.8, 7.0), QPointF(6.8, 11.2))
        painter.drawLine(QPointF(9.2, 7.0), QPointF(9.2, 11.2))


def _render_glyph_pixmap(name: str, size: int, color: str) -> QPixmap:
    dpr = 2
    pix = QPixmap(size * dpr, size * dpr)
    pix.fill(Qt.GlobalColor.transparent)
    pix.setDevicePixelRatio(float(dpr))
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 16.0, size / 16.0)
    _draw_option_glyph(painter, name, QColor(color))
    painter.end()
    return pix


def option_bar_icon(
    name: str,
    size: int = 14,
    *,
    normal_color: str = INK_NORMAL,
    active_color: str = INK_ACTIVE,
    disabled_color: str = INK_DISABLED,
) -> QIcon:
    """Dual-state 2× oversampled vector icon that automatically switches ink when checked."""

    icon = QIcon()
    icon.addPixmap(_render_glyph_pixmap(name, size, normal_color), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(_render_glyph_pixmap(name, size, active_color), QIcon.Mode.Normal, QIcon.State.On)
    icon.addPixmap(_render_glyph_pixmap(name, size, active_color), QIcon.Mode.Active, QIcon.State.On)
    icon.addPixmap(_render_glyph_pixmap(name, size, disabled_color), QIcon.Mode.Disabled, QIcon.State.Off)
    icon.addPixmap(_render_glyph_pixmap(name, size, disabled_color), QIcon.Mode.Disabled, QIcon.State.On)
    return icon


def paint_swatch_icon(swatch_hex: str, size: int = 13) -> QIcon:
    """Circular material colour swatch icon with crisp border for both idle & checked states."""

    def _make(rim_color: QColor, alpha: int = 255) -> QPixmap:
        dpr = 2
        pix = QPixmap(size * dpr, size * dpr)
        pix.fill(Qt.GlobalColor.transparent)
        pix.setDevicePixelRatio(float(dpr))
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        fill = QColor(swatch_hex)
        fill.setAlpha(alpha)
        margin = 1.8
        rect = QRectF(margin, margin, size - 2.0 * margin, size - 2.0 * margin)
        painter.setBrush(fill)
        painter.setPen(QPen(rim_color, 1.15))
        painter.drawEllipse(rect)
        painter.end()
        return pix

    icon = QIcon()
    icon.addPixmap(_make(QColor(255, 255, 255, 95)), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(_make(QColor(14, 19, 27, 180)), QIcon.Mode.Normal, QIcon.State.On)
    icon.addPixmap(_make(QColor(255, 255, 255, 45), alpha=115), QIcon.Mode.Disabled, QIcon.State.Off)
    return icon


def bar_divider(parent: QWidget) -> QFrame:
    """Crisp 1×18 px vertical hairline separating control clusters."""

    sep = QFrame(parent)
    sep.setObjectName("toolOptionDivider")
    sep.setFixedSize(1, 18)
    return sep


def segment_group_frame(parent: QWidget) -> tuple[QFrame, QHBoxLayout]:
    """Recessed capsule container matching the viewport header's segmented control."""

    frame = QFrame(parent)
    frame.setObjectName("toolOptionSegGroup")
    frame.setFixedHeight(28)
    layout = QHBoxLayout(frame)
    layout.setContentsMargins(2, 2, 2, 2)
    layout.setSpacing(2)
    return frame, layout


def make_scrub_slider(
    parent: QWidget,
    *,
    minimum: int,
    maximum: int,
    value: int,
    width: int,
    tooltip: str,
    bipolar: bool = False,
    default_value: int | None = None,
    accent: str | None = None,
) -> ScrubSlider:
    slider = ScrubSlider(parent)
    slider.setRange(minimum, maximum)
    slider.setValue(value)
    slider.setFixedWidth(width)
    slider.setFixedHeight(26)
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


class SelectionDot(QWidget):
    """Crisp 8 px glowing semantic indicator dot inside the selection identity chip."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._color = QColor(BE_BLUE)
        self.setFixedSize(10, 10)

    def set_color(self, color: str) -> None:
        self._color = QColor(color) if color else QColor(BE_BLUE)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        halo = QColor(self._color)
        halo.setAlpha(60)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(halo)
        painter.drawEllipse(QRectF(0.5, 0.5, 9.0, 9.0))
        painter.setBrush(self._color)
        painter.drawEllipse(QRectF(2.0, 2.0, 6.0, 6.0))
        painter.end()


class BarScrollArea(QScrollArea):
    """Frameless horizontal scroll strip so narrow viewports never squish or clip bar controls."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("toolOptionScroll")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWidgetResizable(True)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(38)

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt API name
        bar = self.horizontalScrollBar()
        if bar is not None and bar.maximum() > 0:
            delta = event.angleDelta().y() or event.angleDelta().x()
            if delta != 0:
                bar.setValue(bar.value() - int(delta * 0.45))
                event.accept()
                return
        super().wheelEvent(event)


_PROP_SHORT_NAMES: dict[str, str] = {
    "tree": "Tree",
    "tree_small": "Small Tree",
    "rock_large": "Large Rock",
    "rock_medium": "Medium Rock",
    "cliff_rock": "Cliff Rock",
    "bush": "Bush",
}

_ZONE_SHORT_NAMES: dict[PropZoneKind, str] = {
    PropZoneKind.FOREST: "Forest Zone",
    PropZoneKind.BUSH: "Bush Zone",
    PropZoneKind.ROCK: "Rock Zone",
    PropZoneKind.EXCLUSION: "Exclusion Zone",
}


def describe_selection_context(
    controller,
    selections: tuple[Selection, ...],
    *,
    vmf_backend=None,
    vmf_selected_object_id: str | None = None,
) -> tuple[str, str, int, bool]:
    """Return ``(chip_label, accent_hex, deletable_count, can_delete)`` for the context bar."""

    if vmf_backend is not None and not vmf_backend.capabilities.supports_procedural_generation:
        if not vmf_selected_object_id:
            return ("", "", 0, False)
        obj = vmf_backend.objects.get(vmf_selected_object_id) if hasattr(vmf_backend, "objects") else None
        can_del = bool(vmf_backend.capabilities.supports_entity_kv_edit)
        if obj is not None:
            cls = str(getattr(obj, "classname", "") or "Entity")
            model = str(getattr(obj, "model", "") or "")
            if model:
                stem = model.replace("\\", "/").rsplit("/", 1)[-1]
                if stem.endswith(".mdl"):
                    stem = stem[:-4]
                label = f"{cls} · {stem[:18]}…" if len(stem) > 19 else f"{cls} · {stem}"
            else:
                label = cls
        else:
            label = str(vmf_selected_object_id)
        return (label, BE_BLUE, 1, can_del)

    deletable = list(selections)
    if not deletable:
        return ("", "", 0, False)
    if len(deletable) > 1:
        if all(s.kind is SelectionKind.PROP for s in deletable):
            return (f"{len(deletable)} Props", RESOURCE_GREEN, len(deletable), True)
        if all(s.kind is SelectionKind.BASE for s in deletable):
            return (f"{len(deletable)} Bases", BE_BLUE, len(deletable), True)
        return (f"{len(deletable)} Objects", BE_BLUE, len(deletable), True)

    sel = deletable[0]
    if sel.kind is SelectionKind.BASE:
        accent = BE_BLUE if sel.object_id == Faction.BE.value else NF_RED
        return (f"{sel.object_id} Base", accent, 1, True)
    if sel.kind is SelectionKind.RESOURCE:
        return (f"Resource · {sel.object_id}", RESOURCE_GREEN, 1, True)
    if sel.kind is SelectionKind.BUILD_PLOT:
        accent = "#8e95a3"
        try:
            plot = controller.build_plot(sel.object_id)
            if plot.faction is Faction.BE:
                accent = BE_BLUE
            elif plot.faction is Faction.NF:
                accent = NF_RED
        except StopIteration:
            pass
        return (f"Build Plot · {sel.object_id}", accent, 1, True)
    if sel.kind is SelectionKind.PROP:
        label = "Prop"
        try:
            prop = controller.prop(sel.object_id)
            if prop.model_path:
                stem = prop.model_path.rsplit("/", 1)[-1]
                if stem.endswith(".mdl"):
                    stem = stem[:-4]
                label = f"Prop · {stem[:16]}…" if len(stem) > 17 else f"Prop · {stem}"
            else:
                label = f"Prop · {_PROP_SHORT_NAMES.get(prop.kind_id, prop.kind_id)}"
        except StopIteration:
            pass
        return (label, RESOURCE_GREEN, 1, True)
    if sel.kind is SelectionKind.MPREFAB:
        label = f"Prefab · {sel.object_id}"
        accent = "#e0b86b"
        inst = next((m for m in controller.draft_state.mprefab_instances if m.instance_id == sel.object_id), None)
        if inst is not None:
            short = inst.asset_id if len(inst.asset_id) <= 18 else f"{inst.asset_id[:17]}…"
            label = f"Prefab · {short}"
            if inst.asset_id.startswith("be_"):
                accent = BE_BLUE
            elif inst.asset_id.startswith("nf_"):
                accent = NF_RED
        return (label, accent, 1, True)
    if sel.kind is SelectionKind.PROP_ZONE:
        label = f"Zone · {sel.object_id}"
        accent = RESOURCE_GREEN
        try:
            zone = next(z for z in controller.draft_state.prop_zones if z.zone_id == sel.object_id)
            label = _ZONE_SHORT_NAMES.get(zone.kind, "Prop Zone")
            if zone.kind is PropZoneKind.EXCLUSION:
                accent = "#e09145"
        except StopIteration:
            pass
        return (label, accent, 1, True)
    if sel.kind is SelectionKind.MAP_ZONE:
        from core import map_zone_spec

        label = f"Zone · {sel.object_id}"
        accent = "#ef4444"
        try:
            mzone = next(z for z in controller.draft_state.map_zones if z.zone_id == sel.object_id)
            label = mzone.display_label
            accent = map_zone_spec(mzone.kind).color_hex
        except StopIteration:
            pass
        return (label, accent, 1, True)
    if sel.kind is SelectionKind.STARTER_BUILDING:
        from core import parse_starter_building_id, starter_building_label

        try:
            fac, kind = parse_starter_building_id(sel.object_id)
            return (
                starter_building_label(fac, kind),
                BE_BLUE if fac is Faction.BE else NF_RED,
                1,
                True,
            )
        except ValueError:
            return (sel.object_id, BE_BLUE, 1, True)
    if sel.kind is SelectionKind.STRUCTURE:
        label = f"Structure · {sel.object_id}"
        try:
            struct = controller.structure(sel.object_id)
            spec = STRUCTURE_KIND_SPECS.get(struct.kind)
            if spec is not None:
                label = f"Structure · {spec.short_label}"
        except StopIteration:
            pass
        return (label, "#7eb2eb", 1, True)
    if sel.kind is SelectionKind.JUNCTION:
        return (f"Junction · {sel.object_id}", "#e2b25c", 1, True)
    if sel.kind is SelectionKind.ROUTE:
        return (f"Route · {sel.object_id}", "#f0c85a", 1, True)
    return (sel.object_id, BE_BLUE, 1, True)


def selection_display_label(selection: Selection) -> str:
    """Return a concise human-readable label for a selection in prompts, status lines, and badges."""

    if selection.kind is SelectionKind.BASE:
        return f"{selection.object_id} Base"
    if selection.kind is SelectionKind.STARTER_BUILDING:
        from core import parse_starter_building_id, starter_building_label

        try:
            fac, kind = parse_starter_building_id(selection.object_id)
            return starter_building_label(fac, kind)
        except ValueError:
            return selection.object_id
    if selection.kind is SelectionKind.PROP:
        return "prop"
    return selection.object_id


def format_delete_attached_routes_prompt(
    selection: Selection,
    attached_count: int,
    *,
    include_symmetric: bool = False,
) -> tuple[str, str]:
    """Return ``(title, body)`` for the attached-route deletion confirmation dialog."""

    if selection.kind is SelectionKind.BASE:
        kind_label = "base"
    elif selection.kind is SelectionKind.RESOURCE:
        kind_label = "resource"
    else:
        kind_label = "junction"
    count = int(attached_count)
    plural = "s" if count != 1 else ""
    sym_note = " (including symmetric counterpart)" if include_symmetric else ""
    label = selection_display_label(selection)
    title = f"Delete {kind_label} with attached routes?"
    body = (
        f"{label}{sym_note} has {count} attached route{plural}.\n"
        f"Delete the {kind_label} together with its attached route{plural}?\n\n"
        "(You can undo this with Ctrl+Z.)"
    )
    return (title, body)


__all__ = [
    "BarScrollArea",
    "INK_ACTIVE",
    "INK_DANGER",
    "INK_DANGER_ACTIVE",
    "INK_DISABLED",
    "INK_NORMAL",
    "PAINT_SWATCHES_BY_LABEL",
    "SelectionDot",
    "bar_divider",
    "describe_selection_context",
    "format_delete_attached_routes_prompt",
    "make_scrub_slider",
    "option_bar_icon",
    "paint_swatch_icon",
    "segment_group_frame",
    "selection_display_label",
    "texture_paint_labels_for_style",
]
