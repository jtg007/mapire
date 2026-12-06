"""Qt widgets for the retained V2 terrain workflow."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QFileDialog,
)

from core import (
    ACTIVE_LANDSCAPE_STYLES,
    BorderStyle,
    EXPORT_Z_OFFSET_RANGE_HU,
    Faction,
    LAYOUT_SHAPED_STYLES,
    LEGACY_TERRAIN_STYLES,
    MinimapResult,
    ProjectState,
    RouteType,
    SetBorderStyle,
    TerrainAnalysisResult,
    TerrainAnalysisSettings,
    TerrainResult,
    TerrainSettings,
    TerrainStyle,
    TerrainVariation,
    WalkabilityMode,
    WallShape,
    ensure_valid,
)
from core.analysis.sightlines import SightlineResult
from source.compiler import (
    COMPILE_PROFILE_ORDER,
    COMPILE_PROFILE_SPECS,
    CompileProfile,
    DEFAULT_COMPILE_PROFILE,
    VBSPLaunchResolution,
    parse_compile_profile,
)

from .branding import ui_icon
from .inspector_ui import ProgressButton, inspector_field_label, inspector_section
from .map_layers import slope_overlay_rgba
from .map_overlay import terrain_shade_rgb
from .project_controller import ProjectController
from .topo_map import TopoRenderResult, choose_topo_intervals, render_topo_map
from .topo_painter import draw_topo_peaks, draw_topo_sector_grid
from .walkability_view import (
    fit_rect,
    grid_point_at,
    heightfield_walkability_rgba,
    walkability_overlay_rgba,
    walkability_summary_line,
)

MINIMAP_VIEW_TERRAIN = "terrain"
MINIMAP_VIEW_TOPO = "topo"
MINIMAP_VIEW_SLOPE = "slope"
MINIMAP_VIEW_WALKABLE = "walkable"
MINIMAP_VIEW_LAYOUT = "layout"

MINIMAP_VIEWS: tuple[tuple[str, str, str], ...] = (
    (MINIMAP_VIEW_TERRAIN, "Terrain", "Textured terrain preview with layout markers."),
    (MINIMAP_VIEW_TOPO, "Topo", "Cartographic topographic map matching the main Topo view: hypsometric relief, adaptive contours, water depth & peaks."),
    (MINIMAP_VIEW_SLOPE, "Slope", "Geometric slope heatmap: ≤12° flat, 12–25° moderate, 25–40° steep, >40° cliff."),
    (MINIMAP_VIEW_WALKABLE, "Walkable", "Playable ground, walkable plateaus and blocked zones."),
    (MINIMAP_VIEW_LAYOUT, "Layout", "Clean tactical blueprint: grid, bases, resources, build plots and routes."),
)
_VALID_MINIMAP_VIEWS: frozenset[str] = frozenset(key for key, _, _ in MINIMAP_VIEWS)


def _alpha_blend_rgb(base_rgb: np.ndarray, overlay_rgba: np.ndarray) -> np.ndarray:
    """Alpha-composite an ``(H, W, 4)`` uint8 overlay onto an ``(H, W, 3)`` uint8 base."""

    base = base_rgb.astype(np.float32)
    alpha = overlay_rgba[..., 3:4].astype(np.float32) * (1.0 / 255.0)
    blended = base * (1.0 - alpha) + overlay_rgba[..., :3].astype(np.float32) * alpha
    return np.ascontiguousarray(np.clip(blended, 0.0, 255.0).astype(np.uint8))


def _apply_water_tint(
    rgb: np.ndarray,
    terrain: TerrainResult,
    *,
    strength: float = 0.85,
    shoreline: bool = False,
) -> np.ndarray:
    """Tint submerged cells below ``terrain.water_level_hu`` with shallow→deep ocean blue."""

    water_level = terrain.water_level_hu
    if water_level is None:
        return rgb
    heights_north = np.asarray(terrain.heightfield.values, dtype=np.float64)[::-1]
    submerged = heights_north < float(water_level)
    if not submerged.any():
        return rgb
    out = rgb.astype(np.float32, copy=True)
    depth = np.clip((float(water_level) - heights_north) / 256.0, 0.0, 1.0).astype(np.float32)
    shallow = np.array([66.0, 140.0, 174.0], dtype=np.float32)
    deep = np.array([26.0, 62.0, 104.0], dtype=np.float32)
    water = shallow * (1.0 - depth[..., None]) + deep * depth[..., None]
    s = float(strength)
    out[submerged] = out[submerged] * (1.0 - s) + water[submerged] * s
    if shoreline:
        edge = np.zeros_like(submerged)
        edge[:, :-1] |= submerged[:, :-1] != submerged[:, 1:]
        edge[:-1, :] |= submerged[:-1, :] != submerged[1:, :]
        out[edge] = out[edge] * 0.35 + np.array([170.0, 222.0, 236.0], dtype=np.float32) * 0.65
    return np.ascontiguousarray(np.clip(out, 0.0, 255.0).astype(np.uint8))


def _desaturated_relief(rgb: np.ndarray, brightness: float = 0.72) -> np.ndarray:
    """Muted grayscale hillshade backdrop so analytical overlays stay readable."""

    lum = (
        rgb[..., 0].astype(np.float32) * 0.299
        + rgb[..., 1].astype(np.float32) * 0.587
        + rgb[..., 2].astype(np.float32) * 0.114
    ) * float(brightness)
    gray = np.clip(lum, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(np.repeat(gray[..., None], 3, axis=-1))


def _rgb_to_qimage(rgb: np.ndarray) -> QImage:
    buf = np.ascontiguousarray(rgb, dtype=np.uint8)
    return QImage(buf.data, buf.shape[1], buf.shape[0], buf.strides[0], QImage.Format.Format_RGB888).copy()


def _number_box(*, minimum: float, maximum: float, decimals: int = 1) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(minimum, maximum)
    box.setDecimals(decimals)
    box.setSingleStep(1.0)
    return box


class TerrainPreviewWidget(QFrame):
    """North-up grayscale view of the exact retained HeightField.

    The walkability overlay (D-103) is drawn on the same grid.  Its visibility
    is display-only state of this widget; the zone assignment itself lives in
    the Core project state.  A click on a visible overlay emits the grid vertex.
    """

    zone_clicked = Signal(int, int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._terrain: TerrainResult | None = None
        self._project_state: ProjectState | None = None
        self._overlay_visible = False
        self._click_enabled = False
        self._overlay_source: object | None = None
        self._overlay_image: QImage | None = None
        self.setMinimumSize(260, 190)
        self.setFrameShape(QFrame.Shape.StyledPanel)

    @property
    def terrain_result(self) -> TerrainResult | None:
        return self._terrain

    @property
    def state_text(self) -> str:
        return "Terrain generated" if self._terrain is not None else "No terrain generated"

    def set_terrain(self, terrain: TerrainResult | None) -> None:
        self._terrain = terrain
        self.update()

    def set_project_state(self, state: ProjectState) -> None:
        """Set the saved map dimensions and border appearance for the preview."""
        self._project_state = state
        self.update()

    @property
    def overlay_visible(self) -> bool:
        return self._overlay_visible

    def set_overlay_visible(self, visible: bool) -> None:
        self._overlay_visible = bool(visible)
        self.update()

    def set_click_enabled(self, enabled: bool) -> None:
        """Clicks are accepted only for a committed, non-stale walkability result."""

        self._click_enabled = bool(enabled)

    def _walkability_overlay(self, terrain: TerrainResult) -> QImage | None:
        if terrain.walkability is None:
            return None
        if self._overlay_source is not terrain:
            rgba = np.ascontiguousarray(walkability_overlay_rgba(terrain.walkability)[::-1])
            rows, columns = rgba.shape[0], rgba.shape[1]
            self._overlay_image = QImage(rgba.data, columns, rows, rgba.strides[0], QImage.Format.Format_RGBA8888).copy()
            self._overlay_source = terrain
        return self._overlay_image

    def _grid_rect(self, terrain: TerrainResult) -> QRect:
        rows, columns = terrain.heightfield.values.shape
        x, y, width, height = fit_rect(self.width(), self.height(), columns, rows)
        return QRect(x, y, width, height)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API name
        terrain = self._terrain
        if (
            terrain is None
            or terrain.walkability is None
            or not self._overlay_visible
            or not self._click_enabled
            or event.button() != Qt.MouseButton.LeftButton
        ):
            super().mousePressEvent(event)
            return
        rows, columns = terrain.heightfield.values.shape
        position = event.position()
        point = grid_point_at(self.width(), self.height(), columns, rows, position.x(), position.y())
        if point is not None:
            self.zone_clicked.emit(point[0], rows - 1 - point[1])

    def _height_image(self, terrain: TerrainResult) -> QImage:
        values = terrain.heightfield.values
        minimum = float(np.min(values))
        maximum = float(np.max(values))
        if maximum == minimum:
            intensity = np.full(values.shape, 128, dtype=np.uint8)
        else:
            intensity = np.rint(np.clip((values - minimum) / (maximum - minimum), 0.0, 1.0) * 255.0).astype(np.uint8)
        # The byte image is a transient display buffer.  The widget retains
        # only the immutable TerrainResult, never a second numeric terrain grid.
        intensity = np.ascontiguousarray(intensity[::-1])
        return QImage(intensity.data, intensity.shape[1], intensity.shape[0], intensity.strides[0], QImage.Format.Format_Grayscale8).copy()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(24, 27, 31))
        if self._terrain is None:
            painter.setPen(QColor(205, 210, 216))
            state = self._project_state
            if state is None:
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No terrain generated")
                return
            width = max(2, round(state.map_width_hu))
            height = max(2, round(state.map_height_hu))
            x, y, fitted_width, fitted_height = fit_rect(self.width(), self.height(), width, height)
            target = QRect(x, y, fitted_width, fitted_height)
            painter.drawText(target, Qt.AlignmentFlag.AlignCenter, "No terrain generated")
        else:
            image = self._height_image(self._terrain)
            target = self._grid_rect(self._terrain)
            painter.drawImage(target, image)
            if self._overlay_visible:
                overlay = self._walkability_overlay(self._terrain)
                if overlay is not None:
                    painter.drawImage(target, overlay)
        painter.setPen(QPen(QColor(232, 236, 240), 1))
        painter.drawRect(target.adjusted(0, 0, -1, -1))
        state = self._project_state
        if state is not None:
            border = target.adjusted(2, 2, -3, -3)
            width = max(3, min(9, round(min(target.width(), target.height()) * 0.025)))
            if state.border_style is BorderStyle.FORTIFIED_WALL:
                painter.setPen(QPen(QColor(55, 63, 69), width, Qt.PenStyle.SolidLine))
                painter.drawRect(border)
                inset = max(2, width // 2)
                painter.setPen(QPen(QColor(185, 194, 197), 2, Qt.PenStyle.SolidLine))
                painter.drawRect(border.adjusted(inset, inset, -inset, -inset))
            else:
                painter.setPen(QPen(QColor(116, 89, 65), width, Qt.PenStyle.SolidLine))
                painter.drawRect(border)
                inset = max(2, width // 2)
                painter.setPen(QPen(QColor(228, 177, 109), 1, Qt.PenStyle.DotLine))
                painter.drawRect(border.adjusted(inset, inset, -inset, -inset))


class MinimapPreviewWidget(QFrame):
    """Interactive minimap preview with switchable analytical views, viewport box and click/drag pan (D-146)."""

    pan_requested = Signal(float, float)
    view_mode_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._result: MinimapResult | None = None
        self._terrain: TerrainResult | None = None
        self._project_state: ProjectState | None = None
        self._view_mode: str = MINIMAP_VIEW_TERRAIN
        self._show_layout_overlay: bool = True
        self._relief_source: object | None = None
        self._relief_rgb: np.ndarray | None = None
        self._topo_source: object | None = None
        self._topo_result: TopoRenderResult | None = None
        self._view_cache_source: object | None = None
        self._view_cache: dict[str, QImage] = {}
        self._appearance_source: object | None = None
        self._appearance_image: QImage | None = None
        self._appearance_pending = False
        self._viewport_world: tuple[float, float, float, float] | None = None  # (min_x, min_y, max_x, max_y)
        self._dragging = False
        self.setMinimumSize(220, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Click or drag to pan the map view.")

    @property
    def minimap_result(self) -> MinimapResult | None:
        return self._result

    @property
    def view_mode(self) -> str:
        return self._view_mode

    def set_view_mode(self, mode: str) -> None:
        if mode not in _VALID_MINIMAP_VIEWS:
            raise ValueError(f"unknown minimap view mode: {mode!r}")
        if self._view_mode == mode:
            return
        self._view_mode = mode
        self.view_mode_changed.emit(mode)
        self.update()

    @property
    def show_layout_overlay(self) -> bool:
        return self._show_layout_overlay

    def set_show_layout_overlay(self, visible: bool) -> None:
        flag = bool(visible)
        if self._show_layout_overlay == flag:
            return
        self._show_layout_overlay = flag
        self.update()

    @property
    def state_text(self) -> str:
        return "Minimap ready" if self._result is not None else "No terrain generated"

    def set_result(self, result: MinimapResult | None) -> None:
        self._result = result
        self.update()

    def set_context(self, state: ProjectState | None, terrain: TerrainResult | None) -> None:
        self._project_state = state
        if terrain is not self._terrain:
            self._terrain = terrain
            self._view_cache.clear()
            self._view_cache_source = None
            self._relief_source = None
            self._relief_rgb = None
            self._topo_source = None
            self._topo_result = None
        if terrain is None:
            self._appearance_source = None
            self._appearance_image = None
        self.update()

    def set_appearance_pending(self, pending: bool) -> None:
        """Hold the previous textured appearance image while an updated look is rendering."""

        self._appearance_pending = bool(pending)

    def set_appearance_image(self, image: QImage | None, terrain: object | None) -> None:
        if image is None and self._appearance_pending and self._appearance_image is not None:
            return
        self._appearance_image = image
        self._appearance_source = terrain
        self.update()

    def set_viewport_bounds(self, bounds: tuple[float, float, float, float] | None) -> None:
        self._viewport_world = bounds
        self.update()

    def _fit_aligned_rect(self, grid_w: int, grid_h: int) -> QRectF:
        inset = 2
        avail_w = max(1, self.width() - inset * 2)
        avail_h = max(1, self.height() - inset * 2)
        x, _y, w, h = fit_rect(avail_w, avail_h, grid_w, grid_h)
        # Keep the map horizontally centered and anchored snugly below the view switcher so
        # tall sidebars never leave dead space between header controls and the map.
        return QRectF(x + inset, float(inset), w, h)

    def _map_rect(self) -> QRectF:
        state = self._project_state
        if state is not None and state.map_width_hu > 0 and state.map_height_hu > 0:
            return self._fit_aligned_rect(max(2, round(state.map_width_hu)), max(2, round(state.map_height_hu)))
        if self._result is not None:
            return self._fit_aligned_rect(self._result.output_width_px, self._result.output_height_px)
        return QRectF(self.rect()).adjusted(2, 2, -2, -2)

    def _world_to_mini(self, rect: QRectF, x_hu: float, y_hu: float) -> QPointF:
        state = self._project_state
        if state is None or state.map_width_hu <= 0 or state.map_height_hu <= 0:
            return rect.center()
        u = (x_hu + state.map_width_hu / 2.0) / state.map_width_hu
        v = (state.map_height_hu / 2.0 - y_hu) / state.map_height_hu
        return QPointF(rect.left() + u * rect.width(), rect.top() + v * rect.height())

    def _emit_pan_at(self, pos: QPointF) -> None:
        state = self._project_state
        if state is None or state.map_width_hu <= 0 or state.map_height_hu <= 0:
            return
        rect = self._map_rect()
        if rect.width() <= 1 or rect.height() <= 1:
            return
        u = max(0.0, min(1.0, (pos.x() - rect.left()) / rect.width()))
        v = max(0.0, min(1.0, (pos.y() - rect.top()) / rect.height()))
        world_x = (u - 0.5) * state.map_width_hu
        world_y = (0.5 - v) * state.map_height_hu
        self.pan_requested.emit(world_x, world_y)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.button() == Qt.MouseButton.LeftButton and self._project_state is not None:
            self._dragging = True
            self._emit_pan_at(event.position())
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self._dragging:
            self._emit_pan_at(event.position())
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            return
        super().mouseReleaseEvent(event)

    def _base_relief_rgb(self, terrain: TerrainResult) -> np.ndarray:
        if self._relief_source is not terrain or self._relief_rgb is None:
            self._relief_rgb = terrain_shade_rgb(terrain.heightfield.values)
            self._relief_source = terrain
        return self._relief_rgb

    def _ensure_topo_result(self, terrain: TerrainResult) -> TopoRenderResult:
        if self._topo_source is not terrain or self._topo_result is None:
            self._topo_result = render_topo_map(
                terrain.heightfield,
                water_level_hu=getattr(terrain, "water_level_hu", None),
                max_size_px=640,
                include_annotations=True,
            )
            self._topo_source = terrain
        return self._topo_result

    @property
    def topo_result(self) -> TopoRenderResult | None:
        if self._terrain is None:
            return None
        return self._ensure_topo_result(self._terrain)

    def _cached_view_image(self, mode: str, terrain: TerrainResult) -> QImage:
        if self._view_cache_source is not terrain:
            self._view_cache.clear()
            self._view_cache_source = terrain
        cached = self._view_cache.get(mode)
        if cached is not None:
            return cached

        if mode == MINIMAP_VIEW_TOPO:
            rgb = self._ensure_topo_result(terrain).rgb
        else:
            relief = self._base_relief_rgb(terrain)
            if mode == MINIMAP_VIEW_SLOPE:
                base = _desaturated_relief(relief, brightness=0.70)
                slopes = slope_overlay_rgba(terrain.heightfield)
                rgb = _alpha_blend_rgb(base, slopes)
                rgb = _apply_water_tint(rgb, terrain, strength=0.72, shoreline=True)
            elif mode == MINIMAP_VIEW_WALKABLE:
                base = _desaturated_relief(relief, brightness=0.76)
                base = _apply_water_tint(base, terrain, strength=0.60, shoreline=False)
                raw_walk = (
                    walkability_overlay_rgba(terrain.walkability)
                    if terrain.walkability is not None
                    else heightfield_walkability_rgba(terrain.heightfield)
                )
                rgb = _alpha_blend_rgb(base, np.ascontiguousarray(raw_walk[::-1]))
            else:
                rgb = _apply_water_tint(relief, terrain, strength=0.84, shoreline=False)

        image = _rgb_to_qimage(rgb)
        self._view_cache[mode] = image
        return image

    def _background_image(self) -> QImage | None:
        if self._view_mode == MINIMAP_VIEW_LAYOUT:
            return None
        terrain = self._terrain
        if terrain is not None:
            if self._view_mode == MINIMAP_VIEW_TERRAIN:
                if self._appearance_image is not None and (
                    self._appearance_source is terrain or self._appearance_pending
                ):
                    return self._appearance_image
                return self._cached_view_image(MINIMAP_VIEW_TERRAIN, terrain)
            return self._cached_view_image(self._view_mode, terrain)
        if self._view_mode == MINIMAP_VIEW_TERRAIN and self._result is not None:
            return QImage(
                self._result.image.data,
                self._result.output_width_px,
                self._result.output_height_px,
                self._result.image.strides[0],
                QImage.Format.Format_RGB888,
            ).copy()
        return None

    def _draw_tactical_grid(self, painter: QPainter, rect: QRectF, state: ProjectState | None) -> None:
        painter.fillRect(rect, QColor("#15181e"))
        minor_pen = QPen(QColor(255, 255, 255, 16), 1.0)
        axis_pen = QPen(QColor(92, 156, 230, 48), 1.0, Qt.PenStyle.DashLine)
        for i in range(1, 4):
            fx = rect.left() + rect.width() * (i / 4.0)
            fy = rect.top() + rect.height() * (i / 4.0)
            painter.setPen(axis_pen if i == 2 else minor_pen)
            painter.drawLine(QPointF(fx, rect.top()), QPointF(fx, rect.bottom()))
            painter.drawLine(QPointF(rect.left(), fy), QPointF(rect.right(), fy))
        if state is not None:
            inset = rect.adjusted(3.0, 3.0, -3.0, -3.0)
            if state.border_style is BorderStyle.FORTIFIED_WALL:
                painter.setPen(QPen(QColor(156, 168, 178, 110), 2.0))
            else:
                painter.setPen(QPen(QColor(196, 152, 98, 95), 1.5, Qt.PenStyle.DotLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(inset)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        del event
        painter = QPainter(self)
        self._paint_into(painter, self._map_rect(), include_viewport_box=True, draw_border=True)

    def render_export_image(self, width_px: int, height_px: int) -> QImage | None:
        """Render the currently selected analytical minimap view at ``(width_px, height_px)`` without viewport box."""

        if self._project_state is None and self._terrain is None:
            return None
        w = max(2, int(width_px))
        h = max(2, int(height_px))
        img = QImage(w, h, QImage.Format.Format_RGB888)
        img.fill(QColor(14, 16, 18))
        painter = QPainter(img)
        try:
            state = self._project_state
            if state is not None and state.map_width_hu > 0 and state.map_height_hu > 0:
                fx, fy, fw, fh = fit_rect(w, h, max(2, round(state.map_width_hu)), max(2, round(state.map_height_hu)))
                rect = QRectF(fx, fy, fw, fh)
            else:
                rect = QRectF(0.0, 0.0, float(w), float(h))
            self._paint_into(painter, rect, include_viewport_box=False, draw_border=False)
        finally:
            painter.end()
        return img

    def _paint_into(
        self,
        painter: QPainter,
        rect: QRectF,
        *,
        include_viewport_box: bool,
        draw_border: bool,
    ) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bg = self._background_image()
        state = self._project_state
        if bg is None and state is None:
            painter.setPen(QColor(168, 176, 188))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "No terrain generated")
            return
        if self._view_mode == MINIMAP_VIEW_LAYOUT:
            self._draw_tactical_grid(painter, rect, state)
        elif bg is not None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(rect, bg)
        else:
            painter.fillRect(rect, QColor("#181a1e"))

        draw_markers = self._show_layout_overlay or self._view_mode == MINIMAP_VIEW_LAYOUT
        if self._view_mode == MINIMAP_VIEW_TOPO and self._terrain is not None:
            topo = self._ensure_topo_result(self._terrain)
            hf = self._terrain.heightfield
            draw_topo_sector_grid(
                painter,
                rect,
                world_min_x=hf.min_x_hu,
                world_max_y=hf.min_y_hu + hf.world_height_hu,
                world_width_hu=hf.world_width_hu,
                world_height_hu=hf.world_height_hu,
                show_labels=False,
            )
            avoid_pts: list[tuple[float, float]] = []
            if state is not None and draw_markers:
                for node in (*(b for b in (state.be_base, state.nf_base) if b is not None), *state.resources):
                    p = self._world_to_mini(rect, node.x, node.y)
                    avoid_pts.append((p.x(), p.y()))
            draw_topo_peaks(
                painter,
                topo,
                lambda wx, wy: (
                    (p := self._world_to_mini(rect, wx, wy)).x(),
                    p.y(),
                ),
                rect,
                compact=True,
                avoid_screen_points=avoid_pts,
            )

        if state is not None and draw_markers:
            for plot in state.build_plots:
                center = self._world_to_mini(rect, plot.x, plot.y)
                rx = plot.radius_hu / max(state.map_width_hu, 1.0) * rect.width()
                ry = plot.radius_hu / max(state.map_height_hu, 1.0) * rect.height()
                plot_col = (
                    QColor("#4ea3ff")
                    if plot.faction is Faction.BE
                    else QColor("#ff6767")
                    if plot.faction is Faction.NF
                    else QColor("#5ec7f5")
                )
                stroke_col = QColor(plot_col)
                stroke_col.setAlpha(145)
                fill_col = QColor(plot_col)
                fill_col.setAlpha(26)
                painter.setPen(QPen(stroke_col, 1.0, Qt.PenStyle.DashLine))
                painter.setBrush(QBrush(fill_col))
                painter.drawEllipse(center, max(2.5, rx), max(2.5, ry))
            for route in state.routes:
                if len(route.points) < 2:
                    continue
                color = QColor("#f0a04b") if route.route_type is RouteType.MAIN else QColor("#d5c15f")
                width = 2.0 if route.route_type is RouteType.MAIN else 1.25
                painter.setPen(QPen(QColor(15, 17, 20, 185), width + 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                poly = QPolygonF([self._world_to_mini(rect, pt.x, pt.y) for pt in route.points])
                painter.drawPolyline(poly)
                painter.setPen(QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                painter.drawPolyline(poly)
            if self._view_mode == MINIMAP_VIEW_LAYOUT:
                for junction in state.junctions:
                    pt = self._world_to_mini(rect, junction.x, junction.y)
                    painter.setPen(QPen(QColor("#151618"), 1.0))
                    painter.setBrush(QBrush(QColor("#e8c85a")))
                    painter.drawEllipse(pt, 2.5, 2.5)
            for resource in state.resources:
                pt = self._world_to_mini(rect, resource.x, resource.y)
                painter.setPen(QPen(QColor("#151618"), 1.0))
                painter.setBrush(QBrush(QColor("#63d69a")))
                painter.drawEllipse(pt, 3.0, 3.0)
            for base, color in ((state.be_base, QColor("#4ea3ff")), (state.nf_base, QColor("#ff6767"))):
                if base is None:
                    continue
                pt = self._world_to_mini(rect, base.x, base.y)
                r = 5.0
                painter.setPen(QPen(QColor("#151618"), 1.2))
                painter.setBrush(QBrush(color))
                painter.drawPolygon(QPolygonF([
                    QPointF(pt.x(), pt.y() - r),
                    QPointF(pt.x() + r, pt.y()),
                    QPointF(pt.x(), pt.y() + r),
                    QPointF(pt.x() - r, pt.y()),
                ]))

        if include_viewport_box and state is not None and self._viewport_world is not None:
            min_x, min_y, max_x, max_y = self._viewport_world
            top_left = self._world_to_mini(rect, min_x, max_y)
            bottom_right = self._world_to_mini(rect, max_x, min_y)
            vp_rect = QRectF(top_left, bottom_right).intersected(rect)
            if vp_rect.width() > 3 and vp_rect.height() > 3:
                painter.setPen(QPen(QColor("#5c9ce6"), 1.5))
                painter.setBrush(QBrush(QColor(92, 156, 230, 26)))
                painter.drawRect(vp_rect)

        if self._terrain is None and self._view_mode in (MINIMAP_VIEW_TOPO, MINIMAP_VIEW_SLOPE, MINIMAP_VIEW_WALKABLE):
            badge_h = 22.0
            badge = QRectF(rect.left() + 8.0, rect.bottom() - badge_h - 8.0, max(40.0, rect.width() - 16.0), badge_h)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(18, 20, 24, 195))
            painter.drawRoundedRect(badge, 4.0, 4.0)
            painter.setPen(QColor("#a0a7b5"))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, "Generate terrain to preview this view")

        if draw_border:
            painter.setPen(QPen(QColor("#3d414b"), 1.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect)


# (TerrainSettings field, label, maximum, decimals, tooltip).  Every field changes the generated
# heights, props or exported materials (tests/test_canyon_shaping.py); 0 switches it off (except spacing >= 256).
LANDSCAPE_FIELDS: tuple[tuple[str, str, float, int, str], ...] = (
    ("cover_density", "All props", 4.0, 1, "Overall amount of trees, bushes and rocks (0 = no props at all, 2 = normal, 4 = dense)."),
    ("tree_amount", "Trees", 2.0, 2, "Trees relative to the overall amount (1 = normal). Woods stand on plateaus, rims and along walls."),
    ("bush_amount", "Bushes", 2.0, 2, "Bushes relative to the overall amount (1 = normal). Vehicles drive through them."),
    ("rock_amount", "Rocks", 2.0, 2, "Rocks at cliff faces and wall feet relative to the overall amount (1 = normal)."),
    ("field_tree_amount", "Trees in open field", 1.0, 2, "Single trees and pairs spread over the driving area (0.5 = normal, 0 = none). Routes and pads stay free."),
    ("floor_detail_hu", "Small terrain bumps (HU)", 300.0, 0, "Fine rolling height differences across routes and playable ground (pads stay flat; survives smoothing)."),
    ("floor_relief_hu", "Floor undulation (HU)", 1000.0, 0, "Smooth elevation swells across routes and playable ground (pads stay flat)."),
    ("floor_relief_wavelength_hu", "Undulation spacing (HU)", 8192.0, 0, "Horizontal size of floor undulations (smaller = tighter rolling hills, larger = long gradual rises)."),
    ("wall_roughness_hu", "Rocky walls (HU)", 2000.0, 0, "Ridges and gullies on wall faces and plateaus."),
    ("wall_erosion_hu", "Erosion gullies (HU)", 1000.0, 0, "Depth of drainage channels in walls."),
    ("wall_terrace_hu", "Rock ledge spacing (HU)", 2000.0, 0, "Height between horizontal ledges."),
    ("slope_irregularity_hu", "Irregular wall lines (HU)", 2000.0, 0, "Bends the wall lines; floors never narrow."),
    ("smoothing_sigma_hu", "Smoothing (HU)", 1000.0, 0, "Gaussian smoothing of all heights."),
    ("junction_basin_radius_hu", "Junction basin radius (HU)", 4000.0, 0, "Open flat disc at every junction."),
    ("floor_hills_hu", "Floor mounds (HU)", 600.0, 0, "Mounds on open ground, away from route lines."),
    ("edge_ridge_hu", "Skyline ridge (HU)", 4000.0, 0, "Raises the terrain towards the map edge."),
    ("route_track_width_hu", "Wheel track width (HU)", 1024.0, 0, "Track decals along the routes."),
    ("route_path_width_hu", "Dirt blend path width (HU)", 1024.0, 0, "Earth stripe in the terrain blend instead of decals."),
    ("route_path_jitter_hu", "Ragged path edge (HU)", 400.0, 0, "Irregular edge of the dirt blend path."),
    ("ground_patch_strength", "Ground patches (0-1)", 1.0, 2, "Second texture showing through on flat ground."),
)
_LANDSCAPE_FIELD_MINIMA: dict[str, float] = {"floor_relief_wavelength_hu": 256.0}
# Expert sections: (title, LANDSCAPE_FIELDS names).  "ROUTES" also holds the route width controls.
VEGETATION_FIELDS = ("cover_density", "tree_amount", "bush_amount", "rock_amount", "field_tree_amount")
_ROUTE_FIELDS = ("route_track_width_hu", "route_path_width_hu", "route_path_jitter_hu", "junction_basin_radius_hu")
_GROUND_FIELDS = (
    "floor_detail_hu", "floor_relief_hu", "floor_relief_wavelength_hu", "floor_hills_hu", "smoothing_sigma_hu",
    "ground_patch_strength",
)
_WALL_FIELDS = ("wall_roughness_hu", "wall_erosion_hu", "wall_terrace_hu", "slope_irregularity_hu", "edge_ridge_hu")
# Fields the generator of a landscape never reads: their rows are hidden there (tests/test_landscape_ui.py).
FIELDS_WITHOUT_EFFECT: dict[TerrainStyle, frozenset[str]] = {
    TerrainStyle.COAST: frozenset({"wall_roughness_hu", "slope_irregularity_hu", "edge_ridge_hu"}),
    TerrainStyle.ISLANDS: frozenset({"wall_roughness_hu", "slope_irregularity_hu", "edge_ridge_hu"}),
    TerrainStyle.HIGHLANDS: frozenset({"wall_roughness_hu", "slope_irregularity_hu", "wall_terrace_hu"}),
    TerrainStyle.MESA: frozenset({"wall_roughness_hu", "slope_irregularity_hu"}),
}
# Fields that only refine another one: hidden while that one is 0.
_DEPENDENT_FIELDS = {
    "floor_relief_wavelength_hu": "floor_relief_hu",
    "route_path_jitter_hu": "route_path_width_hu",
    "tree_amount": "cover_density",
    "bush_amount": "cover_density",
    "rock_amount": "cover_density",
    "field_tree_amount": "cover_density",
}


class TerrainSettingsPanel(QFrame):
    """Controls mapped one-to-one to existing Core project properties."""

    binding_error = Signal(str)
    vegetation_changed = Signal()

    def __init__(self, controller: ProjectController, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.controller = controller
        self.style_combo = QComboBox(self)
        for style in (*ACTIVE_LANDSCAPE_STYLES, TerrainStyle.CUSTOM_HEIGHTMAP):
            self.style_combo.addItem(style.value, style)
        self.border_style_combo = QComboBox(self)
        self.border_style_combo.addItem("Rock edge", BorderStyle.ROCK_EDGE)
        self.border_style_combo.addItem("Fortified wall", BorderStyle.FORTIFIED_WALL)
        self.seed_spin = QSpinBox(self)
        self.seed_spin.setRange(-2147483648, 2147483647)
        self.map_width_spin = _number_box(minimum=0.01, maximum=1_000_000_000.0, decimals=2)
        self.map_height_spin = _number_box(minimum=0.01, maximum=1_000_000_000.0, decimals=2)
        self.terrain_height_spin = _number_box(minimum=0.0, maximum=1_000_000_000.0, decimals=2)
        self.route_width_spin = _number_box(minimum=0.01, maximum=1_000_000_000.0, decimals=2)
        self.route_width_spin.setToolTip("Default corridor width for newly placed Main Routes.")
        self.side_route_width_spin = _number_box(minimum=64.0, maximum=1_000_000_000.0, decimals=2)
        self.side_route_width_spin.setToolTip("Default corridor width for newly placed Side Routes (defaults to half of Main route width).")
        self.wall_combo = QComboBox(self)
        for value in WallShape:
            self.wall_combo.addItem(value.value, value)
        self.variation_combo = QComboBox(self)
        for value in TerrainVariation:
            self.variation_combo.addItem(value.value, value)
        self.analysis_slope_spin = _number_box(minimum=0.0, maximum=180.0, decimals=2)
        self.resource_barracks_pad_spin = _number_box(minimum=0.0, maximum=4096.0, decimals=0)
        self.resource_barracks_pad_spin.setSingleStep(64.0)
        self.resource_barracks_pad_spin.setSpecialValueText("Off")
        self.resource_barracks_pad_spin.setToolTip(
            "Radius (HU) of the flat Barracks build site planned beside each standard resource node (0 = off)."
        )
        self.ramp_slope_spin = _number_box(minimum=0.0, maximum=45.0, decimals=1)
        self.ramp_slope_spin.setSingleStep(1.0)
        self.ramp_slope_spin.setSpecialValueText("Free only")
        self.ramp_slope_spin.setToolTip(
            "Maximum longitudinal grade (°) enforced by automatic terrain ramps along routes (0 = free lanes only)."
        )
        self.minimap_width_spin = QSpinBox(self)
        self.minimap_width_spin.setRange(2, 16384)
        self.minimap_height_spin = QSpinBox(self)
        self.minimap_height_spin.setRange(2, 16384)
        self.export_power_combo = QComboBox(self)
        self.export_power_combo.addItem("Auto (Power 2 / 3)", None)
        self.export_power_combo.addItem("Power 2 (5×5)", 2)
        self.export_power_combo.addItem("Power 3 (9×9)", 3)
        self.export_power_combo.setToolTip(
            "Displacement power for exported playable terrain brushes (Power 4 is unsafe on Empires servers)."
        )
        self.export_tile_width_spin = _number_box(minimum=256.0, maximum=2000.0, decimals=0)
        self.export_tile_width_spin.setSingleStep(128.0)
        self.export_tile_width_spin.setToolTip("Maximum displacement brush width in HU (lightmap-safe up to 2000 HU).")
        self.export_brush_depth_spin = _number_box(minimum=1.0, maximum=4096.0, decimals=0)
        self.export_brush_depth_spin.setSingleStep(1.0)
        self.export_brush_depth_spin.setToolTip("Thickness of exported displacement base brushes in HU (e.g. 1 or 16 HU).")
        z_lo, z_hi = EXPORT_Z_OFFSET_RANGE_HU
        self.export_z_offset_spin = _number_box(minimum=z_lo, maximum=z_hi, decimals=0)
        self.export_z_offset_spin.setSingleStep(128.0)
        self.export_z_offset_spin.setToolTip(
            "Vertical Z shift (HU) applied on VMF export (default +1024 HU) so playable roads never intersect "
            "world origin (0, 0, 0) where Empires spawns stray ammo boxes."
        )
        self.enable_terrain_vis_blockers_check = QCheckBox("Bury toolsnodraw VIS blockers in Terrain VMF", self)
        self.enable_terrain_vis_blockers_check.setToolTip(
            "Also bury tools/toolsnodraw VIS blockers inside hills and canyon walls for raw Terrain VMF export "
            "(Starter VMF export already enables VIS blockers automatically)."
        )
        self.vis_blocker_status_label = QLabel("VIS blockers: generate terrain to inspect coverage.", self)
        self.vis_blocker_status_label.setObjectName("hintLabel")
        self.vis_blocker_status_label.setWordWrap(True)
        self.auto_cubemaps_check = QCheckBox("Auto-place env_cubemaps && HDR fallback", self)
        self.auto_cubemaps_check.setToolTip(
            "Automatically place landmark env_cubemap entities (bases, water, corridors) and pack offline "
            "HDR/LDR fallback cubemaps so compiled maps never show glare or checkerboard reflections."
        )

        self.heightmap_path_edit = QLineEdit(self)
        self.heightmap_path_edit.setReadOnly(True)
        self.heightmap_range_checkbox = QCheckBox("Use explicit HU range", self)
        self.heightmap_min_spin = _number_box(minimum=-1_000_000_000.0, maximum=1_000_000_000.0, decimals=2)
        self.heightmap_max_spin = _number_box(minimum=-1_000_000_000.0, maximum=1_000_000_000.0, decimals=2)
        self.heightmap_blend_spin = _number_box(minimum=0.0, maximum=1.0, decimals=2)
        self.heightmap_blend_spin.setSingleStep(0.1)
        self.heightmap_blend_spin.setValue(1.0)
        self.heightmap_blend_spin.setToolTip(
            "Blend between procedural archetype terrain (0.0) and the imported heightmap (1.0 = full override)."
        )
        self.water_level_checkbox = QCheckBox("Custom water level (HU)", self)
        self.water_level_checkbox.setToolTip("Enable or override the water plane elevation (including in Custom Heightmap mode).")
        self.water_level_spin = _number_box(minimum=-4096.0, maximum=4096.0, decimals=1)
        self.water_level_spin.setSingleStep(16.0)
        self.heightmap_browse_button = QPushButton("Browse…", self)
        self.heightmap_browse_button.clicked.connect(self._choose_heightmap)
        self.heightmap_clear_button = QPushButton("Clear", self)
        self.heightmap_clear_button.clicked.connect(self._clear_heightmap)
        # D-103 walkability switch.  Property: TerrainSettings.walkability_mode
        # (WalkabilityMode.AUTO closes raised zones, OFF keeps the raw heights),
        # changed through SetWalkabilityModeCommand, which clears the terrain
        # result like other generation inputs.  Effect is proven by
        # tests/test_walkability.py (test_mode_off_keeps_previous_terrain and the
        # rim/plateau tests); UI binding by tests/test_walkability_ui.py.
        self.walkability_checkbox = QCheckBox("Close raised zones automatically (plateaus, map edge)", self)
        heightmap_wrap = QWidget(self)
        heightmap_row = QHBoxLayout(heightmap_wrap)
        heightmap_row.setContentsMargins(0, 0, 0, 0)
        heightmap_row.setSpacing(6)
        heightmap_row.addWidget(self.heightmap_path_edit, 1)
        heightmap_row.addWidget(self.heightmap_browse_button)
        heightmap_row.addWidget(self.heightmap_clear_button)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.landscape_spins: dict[str, QDoubleSpinBox] = {}
        for name, _label, maximum, decimals, tip in LANDSCAPE_FIELDS:
            spin = _number_box(minimum=_LANDSCAPE_FIELD_MINIMA.get(name, 0.0), maximum=maximum, decimals=decimals)
            spin.setSingleStep(128.0 if name == "floor_relief_wavelength_hu" else (10.0 if decimals == 0 else 0.1))
            spin.setToolTip(tip)
            self.landscape_spins[name] = spin
        field_labels = {name: label for name, label, *_rest in LANDSCAPE_FIELDS}
        self._landscape_rows: list[tuple[str, QFormLayout, QWidget]] = []

        def section(title: str, *, divider: bool = True) -> tuple[QFrame, QFormLayout, QVBoxLayout]:
            frame, outer = inspector_section(self, title, divider=divider)
            form = QFormLayout()
            form.setContentsMargins(0, 0, 0, 0)
            form.setHorizontalSpacing(10)
            form.setVerticalSpacing(6)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            outer.addLayout(form)
            root.addWidget(frame)
            return frame, form, outer

        def row(form: QFormLayout, text: str, widget: QWidget) -> QLabel:
            label = inspector_field_label(self, text, min_width=150)
            label.setToolTip(widget.toolTip())
            form.addRow(label, widget)
            return label

        def landscape_rows(form: QFormLayout, names: tuple[str, ...]) -> None:
            for name in names:
                row(form, field_labels[name], self.landscape_spins[name])
                self._landscape_rows.append((name, form, self.landscape_spins[name]))

        _frame, vegetation, _outer = section("VEGETATION & PROPS")
        landscape_rows(vegetation, VEGETATION_FIELDS)

        _frame, form, _outer = section("MAP & HEIGHT")
        self._map_form = form
        row(form, "Style", self.style_combo)
        row(form, "Seed", self.seed_spin)
        row(form, "Map width (HU)", self.map_width_spin)
        row(form, "Map height (HU)", self.map_height_spin)
        row(form, "Terrain height (HU)", self.terrain_height_spin)
        row(form, "Map border", self.border_style_combo)
        self.wall_label = row(form, "Wall shape", self.wall_combo)
        self.variation_label = row(form, "Terrain variation", self.variation_combo)
        row(form, "Custom heightmap", heightmap_wrap)
        self.heightmap_blend_label = row(form, "Heightmap blend", self.heightmap_blend_spin)
        form.addRow(self.heightmap_range_checkbox)
        self.heightmap_min_label = row(form, "Lowest elevation (HU)", self.heightmap_min_spin)
        self.heightmap_max_label = row(form, "Highest elevation (HU)", self.heightmap_max_spin)
        form.addRow(self.water_level_checkbox)
        self.water_level_label = row(form, "Water elevation (HU)", self.water_level_spin)
        self._heightmap_wrap = heightmap_wrap

        _frame, form, _outer = section("ROUTES & PADS")
        row(form, "Main route width (HU)", self.route_width_spin)
        row(form, "Side route width (HU)", self.side_route_width_spin)
        row(form, "Max. ramp slope (°)", self.ramp_slope_spin)
        row(form, "Barracks pad (HU)", self.resource_barracks_pad_spin)
        landscape_rows(form, _ROUTE_FIELDS)

        self.ground_group, form, _outer = section("GROUND")
        landscape_rows(form, _GROUND_FIELDS)
        self.wall_group, form, _outer = section("WALLS & MAP EDGE")
        landscape_rows(form, _WALL_FIELDS)

        _frame, form, _outer = section("CHECKS & MINIMAP EXPORT")
        form.addRow(self.walkability_checkbox)
        row(form, "Slope threshold (°)", self.analysis_slope_spin)
        row(form, "Minimap width (px)", self.minimap_width_spin)
        row(form, "Minimap height (px)", self.minimap_height_spin)

        _frame, form, _outer = section("EXPORT GEOMETRY")
        row(form, "Displacement power", self.export_power_combo)
        row(form, "Max tile size (HU)", self.export_tile_width_spin)
        row(form, "Brush thickness (HU)", self.export_brush_depth_spin)
        row(form, "Export Z offset (HU)", self.export_z_offset_spin)
        form.addRow(self.enable_terrain_vis_blockers_check)
        form.addRow(self.vis_blocker_status_label)
        form.addRow(self.auto_cubemaps_check)

        self._connect_controls()

    def _connect_controls(self) -> None:
        self.style_combo.currentIndexChanged.connect(self._commit_terrain_settings)
        self.border_style_combo.currentIndexChanged.connect(self._commit_border_style)
        self.wall_combo.currentIndexChanged.connect(self._commit_terrain_settings)
        self.variation_combo.currentIndexChanged.connect(self._commit_terrain_settings)
        self.seed_spin.editingFinished.connect(self._commit_seed)
        self.map_width_spin.editingFinished.connect(self._commit_dimensions)
        self.map_height_spin.editingFinished.connect(self._commit_dimensions)
        self.terrain_height_spin.editingFinished.connect(self._commit_terrain_settings)
        self.route_width_spin.editingFinished.connect(self._commit_terrain_settings)
        self.side_route_width_spin.editingFinished.connect(self._commit_terrain_settings)
        self.heightmap_range_checkbox.toggled.connect(self._commit_terrain_settings)
        self.heightmap_min_spin.editingFinished.connect(self._commit_terrain_settings)
        self.heightmap_max_spin.editingFinished.connect(self._commit_terrain_settings)
        self.heightmap_blend_spin.editingFinished.connect(self._commit_terrain_settings)
        self.water_level_checkbox.toggled.connect(self._commit_terrain_settings)
        self.water_level_spin.editingFinished.connect(self._commit_terrain_settings)
        self.analysis_slope_spin.editingFinished.connect(self._commit_analysis_settings)
        self.resource_barracks_pad_spin.editingFinished.connect(self._commit_terrain_settings)
        self.ramp_slope_spin.editingFinished.connect(self._commit_terrain_settings)
        self.minimap_width_spin.editingFinished.connect(self._commit_minimap_settings)
        self.minimap_height_spin.editingFinished.connect(self._commit_minimap_settings)
        self.export_power_combo.currentIndexChanged.connect(self._commit_export_geometry)
        self.export_tile_width_spin.editingFinished.connect(self._commit_export_geometry)
        self.export_brush_depth_spin.editingFinished.connect(self._commit_export_geometry)
        self.export_z_offset_spin.editingFinished.connect(self._commit_export_geometry)
        self.enable_terrain_vis_blockers_check.toggled.connect(self._commit_export_geometry)
        self.auto_cubemaps_check.toggled.connect(self._commit_auto_cubemaps)
        self.walkability_checkbox.toggled.connect(self._commit_walkability_mode)
        for spin in self.landscape_spins.values():
            spin.editingFinished.connect(self._commit_terrain_settings)

    @staticmethod
    def _enum_from_combo(combo: QComboBox, enum_type: type, label: str):
        """Read one exact Core Enum from Qt item data.

        Core Enum values intentionally do not inherit from ``str``.  PySide6
        otherwise converts string-like Enum members to display strings while
        storing QVariant data, which is precisely the UI/Core boundary this
        adapter protects.
        """

        value = combo.currentData()
        if type(value) is not enum_type:
            raise ValueError(f"Terrain settings could not be applied: invalid {label} selection.")
        return value

    @staticmethod
    def _state_combo_index(combo: QComboBox, value: object, enum_type: type, label: str) -> int:
        if type(value) is not enum_type:
            raise ValueError(f"Terrain settings could not be displayed: invalid {label} state.")
        index = combo.findData(value)
        if index < 0:
            raise ValueError(f"Terrain settings could not be displayed: unsupported {label} state.")
        return index

    def _report_binding_error(self, message: str) -> None:
        self.binding_error.emit(message)

    def _clear_combo_selections(self) -> None:
        for combo in (self.style_combo, self.wall_combo, self.variation_combo, self.border_style_combo):
            combo.blockSignals(True)
            combo.setCurrentIndex(-1)
            combo.blockSignals(False)

    def set_state(self, state: ProjectState, *, report_error: bool = True) -> bool:
        try:
            settings = state.terrain_settings
            if (
                type(settings.style) is TerrainStyle
                and settings.style in LEGACY_TERRAIN_STYLES
                and self.style_combo.findData(settings.style) < 0
            ):
                self.style_combo.blockSignals(True)
                self.style_combo.addItem(f"{settings.style.value} (legacy)", settings.style)
                self.style_combo.blockSignals(False)
            combo_indices = (
                (
                    self.style_combo,
                    self._state_combo_index(self.style_combo, settings.style, TerrainStyle, "terrain style"),
                ),
                (
                    self.wall_combo,
                    self._state_combo_index(self.wall_combo, settings.wall_shape, WallShape, "wall shape"),
                ),
                (
                    self.variation_combo,
                    self._state_combo_index(self.variation_combo, settings.variation, TerrainVariation, "terrain variation"),
                ),
                (
                    self.border_style_combo,
                    self._state_combo_index(self.border_style_combo, state.border_style, BorderStyle, "map border"),
                ),
            )
        except (AttributeError, TypeError, ValueError) as error:
            self._clear_combo_selections()
            if report_error:
                self._report_binding_error(str(error))
            return False
        for combo, index in combo_indices:
            combo.blockSignals(True)
            combo.setCurrentIndex(index)
            combo.blockSignals(False)
        for widget, value in (
            (self.seed_spin, state.seed),
            (self.map_width_spin, state.map_width_hu),
            (self.map_height_spin, state.map_height_hu),
            (self.terrain_height_spin, settings.terrain_height_hu),
            (self.route_width_spin, settings.default_route_width_hu),
            (self.side_route_width_spin, settings.effective_side_route_width_hu),
            (self.resource_barracks_pad_spin, float(settings.resource_barracks_pad_radius_hu or 0.0)),
            (self.ramp_slope_spin, float(settings.route_ramp_max_slope_deg or 0.0)),
            (self.analysis_slope_spin, state.terrain_analysis_settings.max_slope_degrees or 0.0),
            (self.minimap_width_spin, state.minimap_width_px),
            (self.minimap_height_spin, state.minimap_height_px),
        ):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)
        self.heightmap_path_edit.setText(settings.heightmap_path or "")
        self.heightmap_range_checkbox.blockSignals(True)
        self.heightmap_range_checkbox.setChecked(
            settings.heightmap_min_hu is not None
            and settings.heightmap_max_hu is not None
        )
        self.heightmap_range_checkbox.blockSignals(False)
        self.water_level_checkbox.blockSignals(True)
        self.water_level_checkbox.setChecked(settings.water_level_hu is not None)
        self.water_level_checkbox.blockSignals(False)
        for widget, value in (
            (self.heightmap_min_spin, settings.heightmap_min_hu if settings.heightmap_min_hu is not None else 0.0),
            (self.heightmap_max_spin, settings.heightmap_max_hu if settings.heightmap_max_hu is not None else 1024.0),
            (self.heightmap_blend_spin, float(settings.heightmap_blend)),
            (self.water_level_spin, float(settings.water_level_hu) if settings.water_level_hu is not None else 0.0),
        ):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)
        for name, spin in self.landscape_spins.items():
            spin.blockSignals(True)
            spin.setValue(getattr(settings, name))
            spin.blockSignals(False)
        self.walkability_checkbox.blockSignals(True)
        self.walkability_checkbox.setChecked(settings.walkability_mode is WalkabilityMode.AUTO)
        self.walkability_checkbox.blockSignals(False)
        self.export_power_combo.blockSignals(True)
        p_idx = self.export_power_combo.findData(state.export_disp_power)
        self.export_power_combo.setCurrentIndex(p_idx if p_idx >= 0 else 0)
        self.export_power_combo.blockSignals(False)
        for widget, value in (
            (self.export_tile_width_spin, float(state.export_tile_width_hu)),
            (self.export_brush_depth_spin, float(state.export_brush_depth_hu)),
            (self.export_z_offset_spin, float(state.export_z_offset_hu)),
        ):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)
        self.enable_terrain_vis_blockers_check.blockSignals(True)
        self.enable_terrain_vis_blockers_check.setChecked(bool(state.enable_terrain_vis_blockers))
        self.enable_terrain_vis_blockers_check.blockSignals(False)
        self.auto_cubemaps_check.blockSignals(True)
        self.auto_cubemaps_check.setChecked(bool(state.auto_cubemaps_enabled))
        self.auto_cubemaps_check.blockSignals(False)
        self._update_heightmap_controls(settings.style)
        return True

    def set_vis_blocker_status(self, text: str) -> None:
        self.vis_blocker_status_label.setText(text)

    def set_busy(self, busy: bool) -> None:
        self.setEnabled(not busy)

    def _settings_from_controls(self) -> TerrainSettings:
        current = self.controller.draft_state.terrain_settings
        style = self._enum_from_combo(self.style_combo, TerrainStyle, "terrain style")
        hm_path = self.heightmap_path_edit.text() or None
        hm_active = style is TerrainStyle.CUSTOM_HEIGHTMAP or hm_path is not None
        use_explicit_range = hm_active and self.heightmap_range_checkbox.isChecked()
        if use_explicit_range:
            hm_min: float | None = self.heightmap_min_spin.value()
            hm_max: float | None = self.heightmap_max_spin.value()
        elif style is TerrainStyle.CUSTOM_HEIGHTMAP and hm_path is not None:
            hm_min = 0.0
            hm_max = self.terrain_height_spin.value()
        else:
            hm_min = None
            hm_max = None
        water_level = self.water_level_spin.value() if self.water_level_checkbox.isChecked() else None
        side_spin_val = self.side_route_width_spin.value()
        if abs(side_spin_val - current.effective_side_route_width_hu) < 1e-3:
            side_route_width_hu = current.side_route_width_hu
        else:
            side_route_width_hu = side_spin_val
        bks_spin_val = self.resource_barracks_pad_spin.value()
        if bks_spin_val <= 0.0:
            resource_barracks_pad_radius_hu = None
        elif current.resource_barracks_pad_radius_hu is not None and abs(bks_spin_val - current.resource_barracks_pad_radius_hu) < 1.0:
            resource_barracks_pad_radius_hu = current.resource_barracks_pad_radius_hu
        else:
            resource_barracks_pad_radius_hu = bks_spin_val
        ramp_spin_val = self.ramp_slope_spin.value()
        if ramp_spin_val <= 0.0:
            route_ramp_max_slope_deg = None
        elif current.route_ramp_max_slope_deg is not None and abs(ramp_spin_val - current.route_ramp_max_slope_deg) < 0.05:
            route_ramp_max_slope_deg = current.route_ramp_max_slope_deg
        else:
            route_ramp_max_slope_deg = ramp_spin_val
        return replace(
            current,
            style=style,
            terrain_height_hu=self.terrain_height_spin.value(),
            wall_shape=self._enum_from_combo(self.wall_combo, WallShape, "wall shape"),
            variation=self._enum_from_combo(self.variation_combo, TerrainVariation, "terrain variation"),
            default_route_width_hu=self.route_width_spin.value(),
            side_route_width_hu=side_route_width_hu,
            resource_barracks_pad_radius_hu=resource_barracks_pad_radius_hu,
            route_ramp_max_slope_deg=route_ramp_max_slope_deg,
            heightmap_path=hm_path,
            heightmap_min_hu=hm_min,
            heightmap_max_hu=hm_max,
            heightmap_blend=self.heightmap_blend_spin.value(),
            water_level_hu=water_level,
            # A spin box rounds to its decimals; keep the stored value unless the user changed it.
            **{
                name: getattr(current, name)
                if abs(spin.value() - getattr(current, name)) < 10.0 ** -spin.decimals() else spin.value()
                for name, spin in self.landscape_spins.items()
            },
        )

    def _restore_controls_after_error(self, state: ProjectState) -> None:
        """Restore the exact prior state after rejecting a malformed payload."""

        settings = state.terrain_settings
        for combo, value, enum_type in (
            (self.style_combo, settings.style, TerrainStyle),
            (self.wall_combo, settings.wall_shape, WallShape),
            (self.variation_combo, settings.variation, TerrainVariation),
        ):
            if type(value) is not enum_type or combo.findData(value) >= 0:
                continue
            # This is recovery after an explicit error, not a default choice:
            # restore the item slot that was populated from this Enum type.
            ordered = (*ACTIVE_LANDSCAPE_STYLES, TerrainStyle.CUSTOM_HEIGHTMAP) if enum_type is TerrainStyle else tuple(enum_type)
            if value in ordered:
                combo.setItemData(ordered.index(value), value)
            else:
                combo.addItem(f"{value.value} (legacy)", value)
        self.set_state(state, report_error=False)

    def terrain_state_from_controls(
        self,
        *,
        extra_terrain_settings: dict[str, object] | None = None,
    ) -> ProjectState:
        """Build one fully typed, validated snapshot from every visible control."""

        current = self.controller.draft_state
        settings = self._settings_from_controls()
        if extra_terrain_settings:
            settings = replace(settings, **extra_terrain_settings)
        candidate = replace(
            current,
            seed=self.seed_spin.value(),
            map_width_hu=self.map_width_spin.value(),
            map_height_hu=self.map_height_spin.value(),
            terrain_settings=settings,
            terrain_analysis_settings=replace(
                current.terrain_analysis_settings,
                max_slope_degrees=self.analysis_slope_spin.value(),
            ),
            minimap_width_px=self.minimap_width_spin.value(),
            minimap_height_px=self.minimap_height_spin.value(),
            export_disp_power=self.export_power_combo.currentData(),
            export_tile_width_hu=self.export_tile_width_spin.value(),
            export_brush_depth_hu=self.export_brush_depth_spin.value(),
            export_z_offset_hu=self.export_z_offset_spin.value(),
            enable_terrain_vis_blockers=self.enable_terrain_vis_blockers_check.isChecked(),
            auto_cubemaps_enabled=self.auto_cubemaps_check.isChecked(),
            terrain_result=None,
        )
        return ensure_valid(candidate)

    def apply_controls_to_draft(
        self,
        *,
        extra_terrain_settings: dict[str, object] | None = None,
    ) -> bool:
        """Apply one complete control snapshot through the existing controller."""

        try:
            target = self.terrain_state_from_controls(extra_terrain_settings=extra_terrain_settings)
            current = self.controller.draft_state
            if target.seed != current.seed:
                self.controller.set_seed(target.seed)
            current = self.controller.draft_state
            if (target.map_width_hu, target.map_height_hu) != (current.map_width_hu, current.map_height_hu):
                self.controller.set_map_dimensions(target.map_width_hu, target.map_height_hu)
            current = self.controller.draft_state
            if target.terrain_settings != current.terrain_settings:
                changed = {
                    name for name in VEGETATION_FIELDS
                    if getattr(target.terrain_settings, name) != getattr(current.terrain_settings, name)
                }
                only_vegetation = target.terrain_settings == replace(
                    current.terrain_settings, **{name: getattr(target.terrain_settings, name) for name in changed}
                )
                self.controller.set_terrain_settings(target.terrain_settings)
                if only_vegetation:
                    self.vegetation_changed.emit()
            current = self.controller.draft_state
            if target.terrain_analysis_settings != current.terrain_analysis_settings:
                self.controller.set_terrain_analysis_settings(target.terrain_analysis_settings)
            current = self.controller.draft_state
            if (target.minimap_width_px, target.minimap_height_px) != (
                current.minimap_width_px,
                current.minimap_height_px,
            ):
                self.controller.set_minimap_settings(target.minimap_width_px, target.minimap_height_px)
            current = self.controller.draft_state
            if (
                target.export_disp_power,
                target.export_tile_width_hu,
                target.export_brush_depth_hu,
                target.export_z_offset_hu,
                target.enable_terrain_vis_blockers,
            ) != (
                current.export_disp_power,
                current.export_tile_width_hu,
                current.export_brush_depth_hu,
                current.export_z_offset_hu,
                current.enable_terrain_vis_blockers,
            ):
                self.controller.set_export_geometry_settings(
                    target.export_disp_power,
                    target.export_tile_width_hu,
                    target.export_brush_depth_hu,
                    export_z_offset_hu=target.export_z_offset_hu,
                    enable_terrain_vis_blockers=target.enable_terrain_vis_blockers,
                )
            current = self.controller.draft_state
            if target.auto_cubemaps_enabled != current.auto_cubemaps_enabled:
                self.controller.set_auto_cubemaps(target.auto_cubemaps_enabled)
            self._update_heightmap_controls(target.terrain_settings.style)
            return True
        except (AttributeError, TypeError, ValueError) as error:
            self._restore_controls_after_error(self.controller.draft_state)
            self._report_binding_error(str(error))
            return False

    def _update_heightmap_controls(self, style: TerrainStyle | None = None) -> None:
        style = self.style_combo.currentData() if style is None else style
        custom = type(style) is TerrainStyle and style is TerrainStyle.CUSTOM_HEIGHTMAP
        archetype_hm = type(style) is TerrainStyle and style in ACTIVE_LANDSCAPE_STYLES
        has_path = bool(self.heightmap_path_edit.text().strip())
        show_hm_row = custom or archetype_hm
        show_range_cb = custom or (archetype_hm and has_path)
        enabled = show_range_cb and self.heightmap_range_checkbox.isChecked()
        show_blend = archetype_hm and has_path
        water_enabled = self.water_level_checkbox.isChecked()
        self.heightmap_browse_button.setEnabled(show_hm_row)
        self.heightmap_clear_button.setEnabled(show_hm_row and has_path)
        self.heightmap_range_checkbox.setEnabled(show_range_cb)
        self.heightmap_blend_spin.setEnabled(show_blend)
        self.water_level_spin.setEnabled(water_enabled)
        for widget, visible in (
            (self._heightmap_wrap, show_hm_row),
            (self.heightmap_blend_spin, show_blend),
            (self.heightmap_range_checkbox, show_range_cb),
            (self.heightmap_min_spin, enabled),
            (self.heightmap_max_spin, enabled),
            (self.water_level_spin, water_enabled),
        ):
            self._map_form.setRowVisible(widget, visible)
        self.heightmap_min_spin.setEnabled(enabled)
        self.heightmap_max_spin.setEnabled(enabled)
        # Controls only enabled where they change the result (V2_SPEC 4.2: wall shape is
        # Canyon-only, variation is Hills/Canyon-only; AGENTS 5.2 "no control without effect").
        known = type(style) is TerrainStyle
        wall_active = known and style is TerrainStyle.CANYON
        variation_active = known and style in (TerrainStyle.CANYON, TerrainStyle.HILLS)
        shaped = known and style in LAYOUT_SHAPED_STYLES
        unused = FIELDS_WITHOUT_EFFECT.get(style, frozenset()) if known else frozenset()
        for name, form, spin in self._landscape_rows:
            parent = _DEPENDENT_FIELDS.get(name)
            spin.setEnabled(shaped)
            form.setRowVisible(
                spin, shaped and name not in unused and (parent is None or self.landscape_spins[parent].value() > 0.0)
            )
        self.ground_group.setVisible(shaped)
        self.wall_group.setVisible(shaped)
        self._map_form.setRowVisible(self.wall_combo, wall_active)
        self._map_form.setRowVisible(self.variation_combo, variation_active)
        for widget in (self.wall_label, self.wall_combo):
            widget.setEnabled(wall_active)
        for widget in (self.variation_label, self.variation_combo):
            widget.setEnabled(variation_active)

    def _commit_terrain_settings(self) -> None:
        self.apply_controls_to_draft()

    def _commit_border_style(self) -> None:
        try:
            style = self._enum_from_combo(self.border_style_combo, BorderStyle, "map border")
            self.controller.execute(SetBorderStyle(style))
        except (AttributeError, TypeError, ValueError) as error:
            self._restore_controls_after_error(self.controller.draft_state)
            self._report_binding_error(str(error))

    def _commit_seed(self) -> None:
        self.apply_controls_to_draft()

    def _commit_dimensions(self) -> None:
        self.apply_controls_to_draft()

    def _commit_analysis_settings(self) -> None:
        self.apply_controls_to_draft()

    def _commit_minimap_settings(self) -> None:
        self.apply_controls_to_draft()

    def _commit_export_geometry(self) -> None:
        self.apply_controls_to_draft()

    def _commit_auto_cubemaps(self, _checked: bool = False) -> None:
        self.apply_controls_to_draft()

    def _commit_walkability_mode(self, checked: bool) -> None:
        mode = WalkabilityMode.AUTO if checked else WalkabilityMode.OFF
        try:
            self.controller.set_walkability_mode(mode)
        except (AttributeError, TypeError, ValueError) as error:
            self._restore_controls_after_error(self.controller.draft_state)
            self._report_binding_error(str(error))

    def _choose_heightmap(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose heightmap", "", "Images (*.png *.jpg *.jpeg *.bmp);;All files (*)")
        if not path:
            return
        try:
            self.heightmap_path_edit.setText(path)
            self.apply_controls_to_draft()
        except (ValueError, TypeError) as error:
            self._report_binding_error(str(error))

    def _clear_heightmap(self) -> None:
        if not self.heightmap_path_edit.text():
            return
        try:
            self.heightmap_path_edit.clear()
            self.apply_controls_to_draft()
        except (ValueError, TypeError) as error:
            self._report_binding_error(str(error))


def sightline_summary_lines(result: SightlineResult | None, error: str | None = None) -> list[str]:
    """Read-only lines for the sightline measurements (D-128); terrain is the only occluder."""

    if error:
        return [f"Sightline analysis failed: {error}"]
    if result is None:
        return []
    settings = result.settings
    lines = [
        f"Sightlines (terrain only, eye {settings.eye_height_hu:.0f} HU / target {settings.target_height_hu:.0f} HU, hypothesis):"
    ]
    if result.bases_see_each_other is not None:
        lines.append(f"  Bases see each other: {'yes' if result.bases_see_each_other else 'no'}")
    lines.append(f"  Longest clear sightline: {result.max_clear_distance_hu:.0f} HU")
    if result.route_mean_visible_area_fraction is not None:
        lines.append(f"  Map seen from routes (mean): {result.route_mean_visible_area_fraction * 100.0:.1f}%")
    for line in result.longest_sightlines[:3]:
        lines.append(
            f"  {line.clear_distance_hu:.0f} HU from {line.observer_id} at {line.direction_degrees:.0f}°"
        )
    return lines


class TerrainAnalysisPanel(QFrame):
    """Separate read-only presentation of actual TerrainAnalysisResult fields."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        sec, sec_layout = inspector_section(self, "TERRAIN ANALYSIS", divider=False)
        self._text = QLabel(sec)
        self._text.setWordWrap(True)
        self._text.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        sec_layout.addWidget(self._text, 0)
        sec_layout.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(sec, 1)

    @property
    def text(self) -> str:
        return self._text.text()

    def set_result(
        self,
        terrain: TerrainResult | None,
        result: TerrainAnalysisResult | None,
        error: str | None = None,
        *,
        sightlines: SightlineResult | None = None,
        sightlines_error: str | None = None,
    ) -> None:
        if terrain is None:
            self._text.setText("No terrain generated. Generate terrain to inspect measurements.")
            return
        if error:
            self._text.setText(f"Terrain analysis failed:\n{error}")
            return
        if result is None:
            self._text.setText("Analysis has not completed.")
            return
        relief = result.relief
        slope = result.slope_statistics
        lines = [
            "Analysis succeeded (measurements of the retained HeightField).",
            f"Elevation: {relief.min_height_hu:.2f}–{relief.max_height_hu:.2f} HU; relief {relief.elevation_range_hu:.2f} HU; mean {relief.mean_height_hu:.2f} HU",
            f"Slope: mean {slope.mean_slope_degrees:.2f}°; maximum {slope.max_slope_degrees:.2f}°",
        ]
        if result.traversability is not None:
            traversal = result.traversability
            lines.append(
                f"Geometric slope profile ≤ {traversal.max_slope_degrees:.2f}°: {traversal.passable_area_fraction * 100.0:.2f}% passable area; {traversal.component_count} component(s)"
            )
        if result.flat_candidate_area is not None:
            lines.append(f"Flat candidate area: {result.flat_candidate_area.area_hu2:.2f} HU² in {result.flat_candidate_area.component_count} component(s)")
        if result.terrain_connectivity is not None:
            connected = result.terrain_connectivity.connected_under_slope_threshold
            lines.append(f"BE/NF terrain connectivity under profile: {'connected' if connected else 'not connected' if connected is False else 'unavailable'}")
            unreachable = sorted(
                set(result.terrain_connectivity.unreachable_from_be) | set(result.terrain_connectivity.unreachable_from_nf)
            )
            if unreachable:
                lines.append(f"WARNING resources not reachable over terrain under profile: {', '.join(unreachable)}")
        if terrain.walkability is not None:
            lines.append(walkability_summary_line(terrain.walkability))
        if result.routes:
            lines.append("Route measurements:")
            lines.extend(
                f"  {route.route_id}: {route.route_length_hu:.1f} HU, max centerline slope {route.max_centerline_slope_degrees:.2f}°"
                for route in result.routes
            )
        lines.extend(sightline_summary_lines(sightlines, sightlines_error))
        self._text.setText("\n".join(lines))


class TerrainWorkflowPanel(QFrame):
    """Single visible Terrain tab containing settings, previews, and actions."""

    generate_requested = Signal()
    export_minimap_requested = Signal()
    export_vmf_requested = Signal()
    export_starter_vmf_requested = Signal()
    compile_requested = Signal()
    compile_starter_requested = Signal()
    cancel_compile_requested = Signal()
    launch_empires_requested = Signal()
    launch_options_requested = Signal()
    build_cubemaps_requested = Signal()
    compile_profile_changed = Signal(str)
    # Grid vertex (x, y) clicked on the visible walkability overlay (D-103).
    walkability_zone_clicked = Signal(int, int)

    def __init__(self, controller: ProjectController, parent: QWidget | None = None):
        super().__init__(parent)
        self.controller = controller
        self.settings_panel = TerrainSettingsPanel(controller, self)
        self.preview_widget = TerrainPreviewWidget(self)
        # Display-only toggle: which overlay the preview draws and accepts clicks on.
        self.walkability_overlay_checkbox = QCheckBox("Show walkability zones", self)
        self.walkability_overlay_checkbox.toggled.connect(self.preview_widget.set_overlay_visible)
        self.preview_widget.zone_clicked.connect(self.walkability_zone_clicked)
        self.minimap_widget = MinimapPreviewWidget(self)
        self.minimap_widget.setToolTip("The overview image Empires shows in the map menu and on the commander screen.")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.generate_button = ProgressButton(" Generate Terrain", self)
        self.generate_button.setIcon(ui_icon("generate", 14, "#0f141c"))
        self.generate_button.setIconSize(QSize(14, 14))
        self.generate_button.setObjectName("primaryButton")
        self.export_minimap_button = QPushButton("Export Minimap…", self)
        self.export_vmf_button = QPushButton("Export Terrain VMF…", self)
        self.export_starter_vmf_button = QPushButton("Export Empires Starter VMF…", self)
        self.compile_button = ProgressButton("Compile Terrain VMF…", self)
        self.compile_starter_button = ProgressButton("Compile Starter Candidate", self)
        self.cancel_compile_button = QPushButton("Cancel Compile", self)
        self.cancel_compile_button.setObjectName("dangerButton")
        self.cancel_compile_button.setToolTip("Stop the running VBSP / VVIS / VRAD compile process.")
        self.cancel_compile_button.setVisible(False)
        self.compile_profile_label = QLabel("Compile profile", self)
        self.compile_profile_label.setObjectName("hintLabel")
        self.compile_profile_combo = QComboBox(self)
        for prof in COMPILE_PROFILE_ORDER:
            spec = COMPILE_PROFILE_SPECS[prof]
            self.compile_profile_combo.addItem(spec.short_label, prof.value)
            idx = self.compile_profile_combo.count() - 1
            self.compile_profile_combo.setItemData(idx, spec.description, Qt.ItemDataRole.ToolTipRole)
        self.compile_profile_combo.setToolTip(
            "Fast Draft uses VVIS -fast & VRAD -fast for rapid testing; "
            "Final HDR Release compiles full VVIS and full HDR+LDR lighting."
        )
        self.set_compile_profile(DEFAULT_COMPILE_PROFILE)
        self.launch_empires_button = QPushButton("Launch Map in Empires", self)
        self.launch_empires_button.setToolTip(
            "Launch Empires directly into the compiled & deployed map (+map <name>)."
        )
        self.launch_empires_button.setEnabled(False)
        self.launch_options_button = QPushButton("Options…", self)
        self.launch_options_button.setToolTip(
            "Configure Empires launch options (Steam vs direct, Windowed/Borderless/Fullscreen, resolution, extra flags)."
        )
        self.build_cubemaps_button = QPushButton("Build Cubemaps (DX9)…", self)
        self.build_cubemaps_button.setToolTip(
            "Run Empires DX9 client post-compile to bake real HDR+LDR env_cubemap reflections into the deployed BSP."
        )
        self.build_cubemaps_button.setEnabled(False)
        self.status_label = QLabel("No terrain generated", self)
        self.status_label.setObjectName("hintLabel")
        self.compiler_execution_label = QLabel(
            "Compiler execution: Auto — select a VBSP executable to resolve the launch method.", self
        )
        self.compiler_execution_label.setObjectName("compilerExecutionLabel")
        self.compiler_execution_label.setWordWrap(True)
        self.limitations_label = QLabel(
            "Exports terrain/world geometry for further editing in Hammer. "
            "The Empires starter candidate is structurally ready for runtime smoke, "
            "but has not been verified in a running Empires match.",
            self,
        )
        self.limitations_label.setWordWrap(True)
        self.limitations_label.setObjectName("hintLabel")
        self.generate_button.clicked.connect(self.generate_requested)
        self.export_minimap_button.clicked.connect(self.export_minimap_requested)
        self.export_vmf_button.clicked.connect(self.export_vmf_requested)
        self.export_starter_vmf_button.clicked.connect(self.export_starter_vmf_requested)
        self.compile_button.clicked.connect(self.compile_requested)
        self.compile_starter_button.clicked.connect(self.compile_starter_requested)
        self.cancel_compile_button.clicked.connect(self.cancel_compile_requested)
        self.launch_empires_button.clicked.connect(self.launch_empires_requested)
        self.launch_options_button.clicked.connect(self.launch_options_requested)
        self.build_cubemaps_button.clicked.connect(self.build_cubemaps_requested)
        self.compile_profile_combo.currentIndexChanged.connect(self._on_compile_profile_combo_changed)

        preview_group, preview_layout = inspector_section(self, "EXACT TERRAIN PREVIEW", divider=True)
        self.preview_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        preview_layout.addWidget(self.walkability_overlay_checkbox, 0)
        preview_layout.addWidget(self.preview_widget, 1)

        minimap_group = QFrame(self)
        minimap_group.setObjectName("inspectorMinimapSection")
        minimap_group.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        minimap_layout = QVBoxLayout(minimap_group)
        minimap_layout.setContentsMargins(12, 8, 12, 8)
        minimap_layout.setSpacing(6)

        mini_hdr = QHBoxLayout()
        mini_hdr.setContentsMargins(0, 0, 0, 0)
        mini_hdr.setSpacing(6)
        mini_title = QLabel("MINIMAP", minimap_group)
        mini_title.setObjectName("inspectorSectionTitle")
        mini_title.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.minimap_hint_label = QLabel("Click to pan", minimap_group)
        self.minimap_hint_label.setObjectName("hintLabel")
        self.minimap_hint_label.setTextFormat(Qt.TextFormat.RichText)
        self.minimap_hint_label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        mini_hdr.addWidget(mini_title)
        mini_hdr.addStretch(1)
        mini_hdr.addWidget(self.minimap_hint_label)

        mini_controls = QHBoxLayout()
        mini_controls.setContentsMargins(0, 0, 0, 0)
        mini_controls.setSpacing(6)
        seg_frame = QFrame(minimap_group)
        seg_frame.setObjectName("viewportSegmentGroup")
        seg_frame.setMinimumWidth(220)
        seg_frame.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        seg_layout = QHBoxLayout(seg_frame)
        seg_layout.setContentsMargins(2, 2, 2, 2)
        seg_layout.setSpacing(2)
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
            btn.setMinimumHeight(22)
            btn.clicked.connect(lambda _checked=False, chosen=mode_key: self._on_minimap_view_selected(chosen))
            self._minimap_view_group.addButton(btn)
            seg_layout.addWidget(btn, 1)
            self.minimap_view_buttons[mode_key] = btn
        self.minimap_view_buttons[MINIMAP_VIEW_TERRAIN].setChecked(True)

        self.minimap_overlay_button = QToolButton(minimap_group)
        self.minimap_overlay_button.setObjectName("minimapOverlayToggle")
        self.minimap_overlay_button.setText("Markers")
        self.minimap_overlay_button.setToolTip("Show or hide bases, routes, resources and build plots on the minimap.")
        self.minimap_overlay_button.setCheckable(True)
        self.minimap_overlay_button.setChecked(True)
        self.minimap_overlay_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.minimap_overlay_button.toggled.connect(self.minimap_widget.set_show_layout_overlay)
        self.minimap_widget.view_mode_changed.connect(self._sync_minimap_view_controls)

        mini_controls.addWidget(seg_frame, 1)
        mini_controls.addWidget(self.minimap_overlay_button, 0)

        minimap_layout.addLayout(mini_hdr, 0)
        minimap_layout.addLayout(mini_controls, 0)
        minimap_layout.addWidget(self.minimap_widget, 1)

        self.preview_group = preview_group
        self.minimap_group = minimap_group
        self.preview_widget.setMinimumHeight(190)
        self.minimap_widget.setMinimumHeight(220)
        previews = QVBoxLayout()
        previews.setContentsMargins(0, 0, 0, 0)
        previews.setSpacing(0)
        previews.addWidget(preview_group, 1)
        previews.addWidget(minimap_group, 1)

        # Clean build & export footer bar with unmistakable primary CTA
        footer = QFrame(self)
        footer.setObjectName("inspectorFooter")
        footer.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        footer_box = QVBoxLayout(footer)
        footer_box.setContentsMargins(12, 8, 12, 8)
        footer_box.setSpacing(5)
        profile_row = QHBoxLayout()
        profile_row.setContentsMargins(0, 0, 0, 0)
        profile_row.setSpacing(6)
        profile_row.addWidget(self.compile_profile_label, 0)
        profile_row.addWidget(self.compile_profile_combo, 1)
        actions = QGridLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setHorizontalSpacing(6)
        actions.setVerticalSpacing(6)
        self.generate_button.setMinimumHeight(34)
        actions.addWidget(self.generate_button, 0, 0, 1, 2)
        actions.addWidget(self.export_starter_vmf_button, 1, 0)
        actions.addWidget(self.compile_starter_button, 1, 1)
        launch_row = QHBoxLayout()
        launch_row.setContentsMargins(0, 0, 0, 0)
        launch_row.setSpacing(6)
        launch_row.addWidget(self.launch_empires_button, 1)
        launch_row.addWidget(self.launch_options_button, 0)
        actions.addLayout(launch_row, 2, 0, 1, 2)
        actions.addWidget(self.export_vmf_button, 3, 0)
        actions.addWidget(self.compile_button, 3, 1)
        actions.addWidget(self.export_minimap_button, 4, 0)
        actions.addWidget(self.cancel_compile_button, 4, 1)
        actions.addWidget(self.build_cubemaps_button, 5, 0, 1, 2)
        footer_box.addLayout(profile_row)
        footer_box.addLayout(actions)
        footer_box.addWidget(self.status_label)
        footer_box.addWidget(self.compiler_execution_label)
        footer_box.addWidget(self.limitations_label)

        # D-142: simple mode shows plain choices that drive the (hidden) expert controls.
        from .simple_mode import SimpleTerrainPanel

        self.simple_panel = SimpleTerrainPanel(self.settings_panel, self)
        self.compare_variants_requested = self.simple_panel.compare_variants_requested
        self.random_variant_applied = self.simple_panel.variant_applied
        self._expert_mode = True

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.simple_panel, 0)
        layout.addWidget(self.settings_panel, 0)
        self.vegetation_changed = self.settings_panel.vegetation_changed
        layout.addLayout(previews, 1)
        layout.addWidget(footer, 0)
        self._update_minimap_hint(self.minimap_widget.view_mode)
        self.set_expert_mode(False)

    def _on_minimap_view_selected(self, mode: str) -> None:
        self.minimap_widget.set_view_mode(mode)
        self._sync_minimap_view_controls(mode)

    def _sync_minimap_view_controls(self, mode: str) -> None:
        btn = self.minimap_view_buttons.get(mode)
        if btn is not None and not btn.isChecked():
            btn.setChecked(True)
        self.minimap_overlay_button.setEnabled(mode != MINIMAP_VIEW_LAYOUT)
        self._update_minimap_hint(mode)

    def _update_minimap_hint(self, mode: str) -> None:
        if mode == MINIMAP_VIEW_TOPO:
            terrain = self.minimap_widget._terrain
            if terrain is not None:
                vals = terrain.heightfield.values
                low = float(np.min(vals))
                high = float(np.max(vals))
                wl = getattr(terrain, "water_level_hu", None)
                land_min = float(wl) if (wl is not None and float(wl) > low) else low
                span = max(high - land_min, 0.0) if (wl is not None and float(wl) > low and high > float(wl)) else (high - low)
                minor_hu, major_hu = choose_topo_intervals(span)
                text = f"Contours {minor_hu:.0f}/{major_hu:.0f} · {low:.0f}–{high:.0f} HU"
            else:
                text = "Contours · Adaptive HU"
        elif mode == MINIMAP_VIEW_SLOPE:
            text = (
                "<span style='color:#40c476;'>●</span> ≤12°&nbsp;&nbsp;"
                "<span style='color:#f2ce44;'>●</span> 25°&nbsp;&nbsp;"
                "<span style='color:#f28030;'>●</span> 40°&nbsp;&nbsp;"
                "<span style='color:#e03a40;'>●</span> Cliff"
            )
        elif mode == MINIMAP_VIEW_WALKABLE:
            terrain = self.minimap_widget._terrain
            if terrain is not None and terrain.walkability is not None:
                text = (
                    "<span style='color:#3c82f6;'>●</span> Plateau&nbsp;&nbsp;"
                    "<span style='color:#e63946;'>●</span> Blocked"
                )
            else:
                text = (
                    "<span style='color:#44c678;'>●</span> Playable&nbsp;&nbsp;"
                    "<span style='color:#e03a40;'>●</span> Blocked"
                )
        elif mode == MINIMAP_VIEW_LAYOUT:
            text = "Tactical grid · Click to pan"
        else:
            text = "Click to pan"
        self.minimap_hint_label.setText(text)

    @property
    def expert_mode(self) -> bool:
        return self._expert_mode

    def set_expert_mode(self, expert: bool) -> None:
        """Simple mode: plain choices, one export path (Empires map).

        Expert mode keeps the landscape preset and the layout generator and replaces the shape and vegetation
        sliders with every raw setting.
        """

        self._expert_mode = bool(expert)
        self.simple_panel.set_expert_mode(expert)
        self.settings_panel.setVisible(expert)
        self.minimap_widget.setMinimumHeight(160 if expert else 220)
        for widget in (
            self.preview_group,
            self.walkability_overlay_checkbox,
            self.export_minimap_button,
            self.export_vmf_button,
            self.compile_button,
            self.build_cubemaps_button,
            self.compiler_execution_label,
            self.limitations_label,
        ):
            widget.setVisible(expert)
        if not expert and self.walkability_overlay_checkbox.isChecked():
            self.walkability_overlay_checkbox.setChecked(False)
        self.export_starter_vmf_button.setText("Export Empires Starter VMF…" if expert else "Export map for Empires…")
        self.compile_starter_button.setText("Compile Starter Candidate" if expert else "Compile && light map…")
        self.export_starter_vmf_button.setToolTip(
            "" if expert else "Writes a complete Empires map (.vmf) with bases, resources, light and sky."
        )
        self.compile_starter_button.setToolTip(
            "" if expert else "Runs VBSP, VVIS and VRAD on the exported map and creates the playable .bsp."
        )

    def set_compile_resolution(self, resolution: VBSPLaunchResolution | None) -> None:
        if resolution is None:
            text = "Compiler execution: Auto — select a VBSP executable to resolve the launch method."
        elif resolution.available:
            text = f"Compiler execution: {resolution.display_text}"
        else:
            text = f"Compiler execution unavailable — {resolution.diagnostic_message}"
        self.compiler_execution_label.setText(text)

    @property
    def compile_profile(self) -> CompileProfile:
        return parse_compile_profile(self.compile_profile_combo.currentData())

    def set_compile_profile(self, profile: CompileProfile | str) -> None:
        normalized = parse_compile_profile(profile)
        idx = self.compile_profile_combo.findData(normalized.value)
        if idx >= 0 and idx != self.compile_profile_combo.currentIndex():
            self.compile_profile_combo.blockSignals(True)
            self.compile_profile_combo.setCurrentIndex(idx)
            self.compile_profile_combo.blockSignals(False)

    def _on_compile_profile_combo_changed(self, _index: int) -> None:
        self.compile_profile_changed.emit(self.compile_profile.value)

    def refresh(
        self,
        state: ProjectState,
        terrain: TerrainResult | None,
        minimap: MinimapResult | None,
        busy: bool,
        compile_available: bool = False,
        *,
        draft_state: ProjectState | None = None,
        terrain_stale: bool = False,
        starter_compile_available: bool = False,
        launch_empires_available: bool = False,
        launch_empires_tooltip: str | None = None,
        build_cubemaps_available: bool = False,
        build_cubemaps_tooltip: str | None = None,
        vis_status_text: str | None = None,
    ) -> None:
        self.settings_panel.set_state(draft_state or state)
        if vis_status_text is not None:
            self.settings_panel.set_vis_blocker_status(vis_status_text)
        self.simple_panel.set_state(draft_state or state)
        self.simple_panel.setEnabled(not busy)
        self.preview_widget.set_terrain(terrain)
        self.preview_widget.set_project_state(draft_state or state)
        # Zones of a stale or busy result must not be edited: the click would
        # refer to terrain the user no longer sees.
        self.preview_widget.set_click_enabled(not busy and not terrain_stale)
        self.walkability_overlay_checkbox.setEnabled(terrain is not None and terrain.walkability is not None)
        self.minimap_widget.set_context(draft_state or state, terrain)
        self.minimap_widget.set_result(minimap)
        self._update_minimap_hint(self.minimap_widget.view_mode)
        if busy:
            status = "Generating…"
        elif terrain_stale:
            status = "Terrain settings changed — generate again to apply them."
        else:
            status = "Terrain generated" if terrain is not None else "No terrain generated"
        self.status_label.setText(status)
        self.settings_panel.set_busy(busy)
        if busy:
            if not self.generate_button.is_progress_active:
                self.generate_button.start_progress("Shaping terrain…", 8, creep_to=55)
        elif self.generate_button.is_progress_active:
            self.generate_button.reset_progress()
        self.generate_button.setEnabled(not busy)
        self.export_minimap_button.setEnabled(not busy and not terrain_stale and terrain is not None)
        self.export_vmf_button.setEnabled(not busy and not terrain_stale and terrain is not None)
        self.export_starter_vmf_button.setEnabled(not busy and not terrain_stale and terrain is not None)
        self.compile_button.setEnabled(not busy and not terrain_stale and compile_available)
        self.compile_starter_button.setEnabled(not busy and not terrain_stale and starter_compile_available)
        self.compile_profile_combo.setEnabled(not busy)
        self.launch_empires_button.setEnabled(not busy and launch_empires_available)
        if launch_empires_tooltip:
            self.launch_empires_button.setToolTip(launch_empires_tooltip)
        self.build_cubemaps_button.setEnabled(not busy and build_cubemaps_available)
        if build_cubemaps_tooltip:
            self.build_cubemaps_button.setToolTip(build_cubemaps_tooltip)

    def set_generation_progress(self, percent: int, label: str) -> None:
        """Update the Generate button's integrated progress bar."""

        creep_to = 55 if percent < 50 else min(96, percent + 8)
        self.generate_button.set_progress(percent, label, creep_to=creep_to)

    def finish_generation_progress(self, *, success: bool = True) -> None:
        """Show completion pulse (or reset on failure/cancel) in the Generate button."""

        self.generate_button.finish_progress(success=success, done_label="Terrain ready")

    def set_compile_progress(
        self,
        *,
        starter: bool,
        active: bool,
        percent: int = 0,
        label: str = "",
        success: bool = True,
        cancelled: bool = False,
    ) -> None:
        """Update or finish the Compile button's integrated progress bar."""

        btn = self.compile_starter_button if starter else self.compile_button
        if active:
            creep_to = min(94, max(percent + 20, 45))
            btn.set_progress(percent, label, creep_to=creep_to)
            self.cancel_compile_button.setVisible(True)
            self.cancel_compile_button.setEnabled(True)
        else:
            self.cancel_compile_button.setVisible(False)
            if cancelled:
                btn.reset_progress()
            else:
                btn.finish_progress(success=success, done_label="Compiled")


__all__ = [
    "MINIMAP_VIEWS",
    "MINIMAP_VIEW_LAYOUT",
    "MINIMAP_VIEW_SLOPE",
    "MINIMAP_VIEW_TERRAIN",
    "MINIMAP_VIEW_TOPO",
    "MINIMAP_VIEW_WALKABLE",
    "MinimapPreviewWidget",
    "TerrainAnalysisPanel",
    "TerrainPreviewWidget",
    "TerrainSettingsPanel",
    "TerrainWorkflowPanel",
]
