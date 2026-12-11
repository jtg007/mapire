"""Interactive minimap preview canvas and analytical view rasterizers."""

from __future__ import annotations

from typing import Callable

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QFrame, QSizePolicy, QWidget

from core import (
    BorderStyle,
    Faction,
    MinimapResult,
    ProjectState,
    RouteType,
    TerrainResult,
)
from core.scene import SceneBackend

from .map_layers import slope_overlay_rgba
from .map_overlay import terrain_shade_rgb
from .minimap_scene_renderer import (
    MINIMAP_VIEW_LAYOUT,
    MINIMAP_VIEW_SLOPE,
    MINIMAP_VIEW_TERRAIN,
    MINIMAP_VIEW_TOPO,
    MINIMAP_VIEW_WALKABLE,
    MinimapSceneCache,
    draw_scene_minimap_overlays,
    format_scene_minimap_hint,
)
from .minimap_viewport import (
    MINIMAP_MAX_ZOOM,
    MINIMAP_MIN_ZOOM,
    MINIMAP_STEP_ZOOM_FACTOR,
    MinimapViewport,
)
from .mprefab_viewport_bridge import draw_mprefabs_minimap
from .topo_map import TopoRenderResult, choose_topo_intervals, render_topo_map
from .topo_painter import draw_topo_peaks, draw_topo_sector_grid
from .walkability_view import (
    fit_rect,
    heightfield_walkability_rgba,
    walkability_overlay_rgba,
)

MINIMAP_VIEWS: tuple[tuple[str, str, str], ...] = (
    (MINIMAP_VIEW_TERRAIN, "Terrain", "Textured terrain preview with layout markers."),
    (
        MINIMAP_VIEW_TOPO,
        "Topo",
        "Cartographic topographic map matching the main Topo view: hypsometric relief, adaptive contours, water depth & peaks.",
    ),
    (
        MINIMAP_VIEW_SLOPE,
        "Slope",
        "Geometric slope heatmap: ≤12° flat, 12–25° moderate, 25–40° steep, >40° cliff.",
    ),
    (MINIMAP_VIEW_WALKABLE, "Walkable", "Playable ground, walkable plateaus and blocked zones."),
    (
        MINIMAP_VIEW_LAYOUT,
        "Layout",
        "Clean tactical blueprint: grid, bases, resources, build plots and routes.",
    ),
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


def format_minimap_hint(mode: str, terrain: TerrainResult | None) -> str:
    """Return the compact rich-text legend/hint string for a minimap view mode."""

    if mode == MINIMAP_VIEW_TOPO:
        if terrain is not None:
            vals = terrain.heightfield.values
            low = float(np.min(vals))
            high = float(np.max(vals))
            wl = getattr(terrain, "water_level_hu", None)
            land_min = float(wl) if (wl is not None and float(wl) > low) else low
            span = (
                max(high - land_min, 0.0)
                if (wl is not None and float(wl) > low and high > float(wl))
                else (high - low)
            )
            minor_hu, major_hu = choose_topo_intervals(span)
            return f"Contours {minor_hu:.0f}/{major_hu:.0f} · {low:.0f}–{high:.0f} HU"
        return "Contours · Adaptive HU"
    if mode == MINIMAP_VIEW_SLOPE:
        return (
            "<span style='color:#40c476;'>●</span> ≤12°&nbsp;&nbsp;"
            "<span style='color:#f2ce44;'>●</span> 25°&nbsp;&nbsp;"
            "<span style='color:#f28030;'>●</span> 40°&nbsp;&nbsp;"
            "<span style='color:#e03a40;'>●</span> Cliff"
        )
    if mode == MINIMAP_VIEW_WALKABLE:
        if terrain is not None and terrain.walkability is not None:
            return (
                "<span style='color:#3c82f6;'>●</span> Plateau&nbsp;&nbsp;"
                "<span style='color:#e63946;'>●</span> Blocked"
            )
        return (
            "<span style='color:#44c678;'>●</span> Playable&nbsp;&nbsp;"
            "<span style='color:#e03a40;'>●</span> Blocked"
        )
    if mode == MINIMAP_VIEW_LAYOUT:
        return "Tactical grid · Scroll to zoom"
    return "Scroll to zoom"


class MinimapPreviewWidget(QFrame):
    """Interactive minimap preview with switchable analytical views, 1×–8× zoom/pan and camera navigation."""

    pan_requested = Signal(float, float)
    view_mode_changed = Signal(str)
    zoom_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._result: MinimapResult | None = None
        self._terrain: TerrainResult | None = None
        self._project_state: ProjectState | None = None
        self._scene_backend: SceneBackend | None = None
        self._scene_preview_package: object | None = None
        self._scene_cache = MinimapSceneCache()
        self._scene_topdown_provider: Callable[[SceneBackend], QImage | None] | None = None
        self._preview_idle_flush_ready: bool = False
        self._preview_idle_timer = QTimer(self)
        self._preview_idle_timer.setSingleShot(True)
        self._preview_idle_timer.setInterval(150)
        self._preview_idle_timer.timeout.connect(self._on_preview_idle_timeout)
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
        self._viewport: MinimapViewport = MinimapViewport()
        self._dragging = False
        self._panning_minimap = False
        self._pan_button: Qt.MouseButton | None = None
        self._pan_last_pos: QPointF | None = None
        self.setMinimumSize(180, 110)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(
            "Click or drag to move the main camera · Scroll to zoom (1×–8×) · "
            "Right/Middle-drag to pan · Middle double-click to reset."
        )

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
        return "Minimap ready" if (self.is_scene_mode or self._result is not None) else "No terrain generated"

    @property
    def scene_backend(self) -> SceneBackend | None:
        return self._scene_backend

    @property
    def scene_preview_package(self) -> object | None:
        return self._scene_preview_package

    @property
    def is_scene_mode(self) -> bool:
        return (
            self._scene_backend is not None
            and not self._scene_backend.capabilities.supports_procedural_generation
        )

    def set_scene_topdown_provider(
        self,
        provider: Callable[[SceneBackend], QImage | None] | None,
    ) -> None:
        self._scene_topdown_provider = provider
        self.update()

    def _on_preview_idle_timeout(self) -> None:
        self._preview_idle_flush_ready = True
        self.update()

    def set_scene_backend(
        self,
        backend: SceneBackend | None,
        *,
        preview_package: object | None = None,
    ) -> None:
        was_scene = self.is_scene_mode
        prev_base = getattr(self._scene_backend, "base_data", None)
        self._scene_backend = backend
        self._scene_preview_package = preview_package
        now_scene = self.is_scene_mode
        new_base = getattr(backend, "base_data", None)
        if backend is None:
            self._preview_idle_timer.stop()
            self._preview_idle_flush_ready = False
            self._scene_cache.clear()
        if was_scene != now_scene or (now_scene and prev_base is not new_base):
            self.cancel_interaction()
            self.reset_zoom()
        in_preview = bool(getattr(getattr(backend, "history", None), "has_active_preview", False))
        if in_preview and now_scene and prev_base is new_base:
            self._preview_idle_flush_ready = False
            self._preview_idle_timer.start()
            return
        self._preview_idle_timer.stop()
        self._preview_idle_flush_ready = False
        self.update()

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

    @property
    def viewport(self) -> MinimapViewport:
        return self._viewport

    @property
    def zoom(self) -> float:
        return self._viewport.zoom

    @property
    def is_zoomed(self) -> bool:
        return self._viewport.is_zoomed

    def _apply_viewport(self, new_viewport: MinimapViewport) -> None:
        prev = self._viewport
        if new_viewport == prev:
            return
        self._viewport = new_viewport
        if not self._viewport.is_zoomed and self._panning_minimap:
            self._panning_minimap = False
            self._pan_button = None
            self._pan_last_pos = None
        self._update_cursor()
        if abs(self._viewport.zoom - prev.zoom) > 1e-6:
            self.zoom_changed.emit(self._viewport.zoom)
        self.update()

    def _update_cursor(self) -> None:
        if self._panning_minimap:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        else:
            self.setCursor(Qt.CursorShape.PointingHandCursor)

    def cancel_interaction(self) -> None:
        """Reset any in-flight mouse drag state (e.g. during detach/re-dock or hide)."""

        self._dragging = False
        self._panning_minimap = False
        self._pan_button = None
        self._pan_last_pos = None
        self._update_cursor()

    def set_zoom(self, zoom: float, *, anchor_pos: QPointF | None = None) -> None:
        """Set minimap zoom in ``[1.0, 8.0]``, optionally anchored at widget pixel ``anchor_pos``."""

        if anchor_pos is None:
            new_vp = self._viewport.with_zoom_at_fraction(zoom, 0.5, 0.5)
        else:
            new_vp = self._viewport.zoom_at_pixel(zoom, anchor_pos.x(), anchor_pos.y(), self._map_rect_tuple())
        self._apply_viewport(new_vp)

    def zoom_in(self, factor: float = MINIMAP_STEP_ZOOM_FACTOR) -> None:
        self._apply_viewport(self._viewport.zoom_in(factor))

    def zoom_out(self, factor: float = MINIMAP_STEP_ZOOM_FACTOR) -> None:
        self._apply_viewport(self._viewport.zoom_out(factor))

    def pan_by_pixels(self, dx_px: float, dy_px: float) -> None:
        self._apply_viewport(self._viewport.pan_by_pixels(dx_px, dy_px, self._map_rect_tuple()))

    def reset_zoom(self) -> None:
        self._apply_viewport(self._viewport.reset())

    def _fit_aligned_rect(self, grid_w: int, grid_h: int) -> QRectF:
        inset = 2
        avail_w = max(1, self.width() - inset * 2)
        avail_h = max(1, self.height() - inset * 2)
        x, _y, w, h = fit_rect(avail_w, avail_h, grid_w, grid_h)
        # Keep the map horizontally centered and anchored snugly below the view switcher so
        # tall sidebars never leave dead space between header controls and the map.
        return QRectF(x + inset, float(inset), w, h)

    def _world_dimensions(self) -> tuple[float, float, float, float] | None:
        """Return ``(width_hu, height_hu, center_x_hu, center_y_hu)`` for the active scene or project."""

        if self.is_scene_mode and self._scene_backend is not None:
            b = self._scene_backend.surface.bounds
            return (b.width_hu, b.height_hu, b.center_x, b.center_y)
        state = self._project_state
        if state is not None and state.map_width_hu > 0 and state.map_height_hu > 0:
            return (state.map_width_hu, state.map_height_hu, 0.0, 0.0)
        return None

    def _map_rect(self) -> QRectF:
        dims = self._world_dimensions()
        if dims is not None:
            return self._fit_aligned_rect(max(2, round(dims[0])), max(2, round(dims[1])))
        if self._result is not None:
            return self._fit_aligned_rect(self._result.output_width_px, self._result.output_height_px)
        return QRectF(self.rect()).adjusted(2, 2, -2, -2)

    @staticmethod
    def _rect_tuple(rect: QRectF) -> tuple[float, float, float, float]:
        return (rect.left(), rect.top(), rect.width(), rect.height())

    def _map_rect_tuple(self) -> tuple[float, float, float, float]:
        return self._rect_tuple(self._map_rect())

    def _world_to_mini(
        self,
        rect: QRectF,
        x_hu: float,
        y_hu: float,
        *,
        viewport: MinimapViewport | None = None,
    ) -> QPointF:
        dims = self._world_dimensions()
        if dims is None:
            return rect.center()
        vp = self._viewport if viewport is None else viewport
        px, py = vp.world_to_pixel(
            x_hu,
            y_hu,
            dims[0],
            dims[1],
            self._rect_tuple(rect),
            center_x_hu=dims[2],
            center_y_hu=dims[3],
        )
        return QPointF(px, py)

    def world_to_pixel(self, x_hu: float, y_hu: float) -> QPointF:
        """Project world coordinates ``(x_hu, y_hu)`` to widget pixels using the active minimap viewport."""

        return self._world_to_mini(self._map_rect(), x_hu, y_hu)

    def pixel_to_world(self, pos: QPointF) -> tuple[float, float] | None:
        """Unproject widget pixel ``pos`` to world coordinates ``(x_hu, y_hu)`` through active zoom/pan."""

        dims = self._world_dimensions()
        if dims is None:
            return None
        rect = self._map_rect()
        if rect.width() <= 1.0 or rect.height() <= 1.0:
            return None
        return self._viewport.pixel_to_world(
            pos.x(),
            pos.y(),
            dims[0],
            dims[1],
            self._rect_tuple(rect),
            clamp_to_rect=True,
            center_x_hu=dims[2],
            center_y_hu=dims[3],
        )

    def _emit_pan_at(self, pos: QPointF) -> None:
        world = self.pixel_to_world(pos)
        if world is None:
            return
        self.pan_requested.emit(world[0], world[1])

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt API name
        delta_y = float(event.angleDelta().y())
        if delta_y == 0.0:
            delta_y = float(event.pixelDelta().y())
        if delta_y != 0.0:
            pos = event.position()
            new_vp = self._viewport.zoom_by_wheel(delta_y, pos.x(), pos.y(), self._map_rect_tuple())
            self._apply_viewport(new_vp)
        event.accept()

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API name
        btn = event.button()
        if btn == Qt.MouseButton.LeftButton and self._world_dimensions() is not None:
            self._dragging = True
            self._emit_pan_at(event.position())
            event.accept()
            return
        if btn in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            if self._viewport.is_zoomed:
                self._panning_minimap = True
                self._pan_button = btn
                self._pan_last_pos = event.position()
                self._update_cursor()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self._panning_minimap and self._pan_last_pos is not None:
            pos = event.position()
            delta = pos - self._pan_last_pos
            self._pan_last_pos = pos
            self.pan_by_pixels(delta.x(), delta.y())
            event.accept()
            return
        if self._dragging:
            self._emit_pan_at(event.position())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self._panning_minimap and event.button() == self._pan_button:
            self._panning_minimap = False
            self._pan_button = None
            self._pan_last_pos = None
            self._update_cursor()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.button() == Qt.MouseButton.MiddleButton:
            self.cancel_interaction()
            self.reset_zoom()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._world_dimensions() is not None:
            self._emit_pan_at(event.position())
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self.cancel_interaction()
        super().hideEvent(event)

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
        if self.is_scene_mode and self._scene_backend is not None:
            return self._scene_cache.ensure_topo_result(self._scene_backend, self._scene_preview_package)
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
                    walkability_overlay_rgba(terrain.walkability, include_auto_walkable=False)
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
        if self.is_scene_mode and self._scene_backend is not None:
            defer = not self._preview_idle_flush_ready
            self._preview_idle_flush_ready = False
            return self._scene_cache.background_image(
                self._view_mode,
                self._scene_backend,
                self._scene_preview_package,
                topdown_provider=self._scene_topdown_provider,
                defer_live_preview=defer,
            )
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

    def _draw_tactical_grid(
        self,
        painter: QPainter,
        rect: QRectF,
        state: ProjectState | None,
        viewport: MinimapViewport,
    ) -> None:
        painter.fillRect(rect, QColor("#15181e"))
        rect_tuple = self._rect_tuple(rect)
        sub_pen = QPen(QColor(255, 255, 255, 10), 1.0)
        minor_pen = QPen(QColor(255, 255, 255, 18), 1.0)
        axis_pen = QPen(QColor(92, 156, 230, 52), 1.0, Qt.PenStyle.DashLine)
        divisions = 16 if viewport.zoom >= 4.0 else (8 if viewport.zoom >= 2.0 else 4)
        for i in range(1, divisions):
            frac = i / float(divisions)
            is_axis = abs(frac - 0.5) < 1e-6
            is_quarter = (i * 4) % divisions == 0
            painter.setPen(axis_pen if is_axis else (minor_pen if is_quarter else sub_pen))
            fx, _ = viewport.uv_to_pixel(frac, 0.0, rect_tuple)
            if rect.left() <= fx <= rect.right():
                painter.drawLine(QPointF(fx, rect.top()), QPointF(fx, rect.bottom()))
            _, fy = viewport.uv_to_pixel(0.0, frac, rect_tuple)
            if rect.top() <= fy <= rect.bottom():
                painter.drawLine(QPointF(rect.left(), fy), QPointF(rect.right(), fy))
        if state is not None:
            full_rect = QRectF(*viewport.full_map_screen_rect(rect_tuple))
            inset = full_rect.adjusted(3.0, 3.0, -3.0, -3.0)
            if state.border_style is BorderStyle.FORTIFIED_WALL:
                painter.setPen(QPen(QColor(156, 168, 178, 110), 2.0))
            else:
                painter.setPen(QPen(QColor(196, 152, 98, 95), 1.5, Qt.PenStyle.DotLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(inset)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        del event
        painter = QPainter(self)
        try:
            self._paint_into(
                painter,
                self._map_rect(),
                include_viewport_box=True,
                draw_border=True,
                viewport=self._viewport,
            )
        finally:
            if painter.isActive():
                painter.end()

    def render_export_image(self, width_px: int, height_px: int) -> QImage | None:
        """Render the full unzoomed analytical minimap view at ``(width_px, height_px)`` without viewport box."""

        if not self.is_scene_mode and self._project_state is None and self._terrain is None:
            return None
        w = max(2, int(width_px))
        h = max(2, int(height_px))
        img = QImage(w, h, QImage.Format.Format_RGB888)
        img.fill(QColor(14, 16, 18))
        painter = QPainter(img)
        try:
            dims = self._world_dimensions()
            if dims is not None:
                fx, fy, fw, fh = fit_rect(w, h, max(2, round(dims[0])), max(2, round(dims[1])))
                rect = QRectF(fx, fy, fw, fh)
            else:
                rect = QRectF(0.0, 0.0, float(w), float(h))
            self._paint_into(
                painter,
                rect,
                include_viewport_box=False,
                draw_border=False,
                viewport=MinimapViewport(),
            )
        finally:
            painter.end()
        return img

    def render_clean_overview_rgb(self, size_px: int = 1024) -> np.ndarray | None:
        """Render a clean north-up terrain overview RGB array (no editor pins or camera box) for Empires."""

        if not self.is_scene_mode and self._project_state is None and self._terrain is None:
            return None
        prev_mode, prev_overlay = self._view_mode, self._show_layout_overlay
        self._view_mode = MINIMAP_VIEW_TERRAIN
        self._show_layout_overlay = False
        try:
            rendered = self.render_export_image(size_px, size_px)
        finally:
            self._view_mode = prev_mode
            self._show_layout_overlay = prev_overlay
        if rendered is None:
            return None
        rgb_img = rendered.convertToFormat(rendered.Format.Format_RGB888)
        w, h, bpl = rgb_img.width(), rgb_img.height(), rgb_img.bytesPerLine()
        raw = np.frombuffer(bytes(rgb_img.constBits()[: h * bpl]), dtype=np.uint8).reshape(h, bpl)
        return np.ascontiguousarray(raw[:, : w * 3].reshape(h, w, 3))

    def _paint_into(
        self,
        painter: QPainter,
        rect: QRectF,
        *,
        include_viewport_box: bool,
        draw_border: bool,
        viewport: MinimapViewport | None = None,
    ) -> None:
        vp = self._viewport if viewport is None else viewport
        rect_tuple = self._rect_tuple(rect)
        full_map_rect = QRectF(*vp.full_map_screen_rect(rect_tuple))

        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        is_scene = self.is_scene_mode and self._scene_backend is not None
        bg = self._background_image()
        state = None if is_scene else self._project_state
        if bg is None and state is None and not is_scene:
            painter.setPen(QColor(168, 176, 188))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "No terrain generated")
            return

        painter.save()
        painter.setClipRect(rect)

        if self._view_mode == MINIMAP_VIEW_LAYOUT:
            self._draw_tactical_grid(painter, rect, state, vp)
        elif bg is not None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            sx, sy, sw, sh = vp.source_image_rect(bg.width(), bg.height())
            painter.drawImage(rect, bg, QRectF(sx, sy, sw, sh))
        else:
            painter.fillRect(rect, QColor("#181a1e"))

        draw_markers = self._show_layout_overlay or self._view_mode == MINIMAP_VIEW_LAYOUT
        if is_scene and self._scene_backend is not None:
            draw_scene_minimap_overlays(
                painter,
                rect,
                full_map_rect,
                self._scene_backend,
                view_mode=self._view_mode,
                draw_markers=draw_markers,
                viewport=vp,
                scene_cache=self._scene_cache,
                preview_package=self._scene_preview_package,
                world_to_mini=lambda wx, wy: self._world_to_mini(rect, wx, wy, viewport=vp),
            )
        elif self._view_mode == MINIMAP_VIEW_TOPO and self._terrain is not None:
            topo = self._ensure_topo_result(self._terrain)
            hf = self._terrain.heightfield
            draw_topo_sector_grid(
                painter,
                full_map_rect,
                world_min_x=hf.min_x_hu,
                world_max_y=hf.min_y_hu + hf.world_height_hu,
                world_width_hu=hf.world_width_hu,
                world_height_hu=hf.world_height_hu,
                show_labels=False,
                visible_rect=rect,
            )
            avoid_pts: list[tuple[float, float]] = []
            if state is not None and draw_markers:
                for node in (*(b for b in (state.be_base, state.nf_base) if b is not None), *state.resources):
                    p = self._world_to_mini(rect, node.x, node.y, viewport=vp)
                    avoid_pts.append((p.x(), p.y()))
            draw_topo_peaks(
                painter,
                topo,
                lambda wx, wy: (
                    (p := self._world_to_mini(rect, wx, wy, viewport=vp)).x(),
                    p.y(),
                ),
                rect,
                compact=True,
                avoid_screen_points=avoid_pts,
            )

        if state is not None and draw_markers:
            for plot in state.build_plots:
                center = self._world_to_mini(rect, plot.x, plot.y, viewport=vp)
                rx = plot.radius_hu / max(state.map_width_hu, 1.0) * rect.width() * vp.zoom
                ry = plot.radius_hu / max(state.map_height_hu, 1.0) * rect.height() * vp.zoom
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
                painter.setPen(
                    QPen(
                        QColor(15, 17, 20, 185),
                        width + 1.5,
                        Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap,
                        Qt.PenJoinStyle.RoundJoin,
                    )
                )
                poly = QPolygonF([self._world_to_mini(rect, pt.x, pt.y, viewport=vp) for pt in route.points])
                painter.drawPolyline(poly)
                painter.setPen(
                    QPen(
                        color,
                        width,
                        Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap,
                        Qt.PenJoinStyle.RoundJoin,
                    )
                )
                painter.drawPolyline(poly)
            if self._view_mode == MINIMAP_VIEW_LAYOUT:
                for junction in state.junctions:
                    pt = self._world_to_mini(rect, junction.x, junction.y, viewport=vp)
                    painter.setPen(QPen(QColor("#151618"), 1.0))
                    painter.setBrush(QBrush(QColor("#e8c85a")))
                    painter.drawEllipse(pt, 2.5, 2.5)
            for resource in state.resources:
                pt = self._world_to_mini(rect, resource.x, resource.y, viewport=vp)
                painter.setPen(QPen(QColor("#151618"), 1.0))
                painter.setBrush(QBrush(QColor("#63d69a")))
                painter.drawEllipse(pt, 3.0, 3.0)
            if state.mprefab_instances:
                draw_mprefabs_minimap(
                    painter,
                    state,
                    lambda wx, wy: self._world_to_mini(rect, wx, wy, viewport=vp),
                )
            for base, color in ((state.be_base, QColor("#4ea3ff")), (state.nf_base, QColor("#ff6767"))):
                if base is None:
                    continue
                pt = self._world_to_mini(rect, base.x, base.y, viewport=vp)
                r = 5.0
                painter.setPen(QPen(QColor("#151618"), 1.2))
                painter.setBrush(QBrush(color))
                painter.drawPolygon(
                    QPolygonF(
                        [
                            QPointF(pt.x(), pt.y() - r),
                            QPointF(pt.x() + r, pt.y()),
                            QPointF(pt.x(), pt.y() + r),
                            QPointF(pt.x() - r, pt.y()),
                        ]
                    )
                )

        if include_viewport_box and (state is not None or is_scene) and self._viewport_world is not None:
            min_x, min_y, max_x, max_y = self._viewport_world
            top_left = self._world_to_mini(rect, min_x, max_y, viewport=vp)
            bottom_right = self._world_to_mini(rect, max_x, min_y, viewport=vp)
            vp_rect = QRectF(top_left, bottom_right).normalized().intersected(full_map_rect)
            if vp_rect.intersects(rect) and vp_rect.width() > 3.0 and vp_rect.height() > 3.0:
                painter.setPen(QPen(QColor("#5c9ce6"), 1.5))
                painter.setBrush(QBrush(QColor(92, 156, 230, 26)))
                painter.drawRect(vp_rect)

        painter.restore()

        if not is_scene and self._terrain is None and self._view_mode in (
            MINIMAP_VIEW_TOPO,
            MINIMAP_VIEW_SLOPE,
            MINIMAP_VIEW_WALKABLE,
        ):
            badge_h = max(22.0, float(painter.fontMetrics().height() + 8))
            badge = QRectF(
                rect.left() + 8.0,
                rect.bottom() - badge_h - 8.0,
                max(40.0, rect.width() - 16.0),
                badge_h,
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(18, 20, 24, 195))
            painter.drawRoundedRect(badge, 4.0, 4.0)
            painter.setPen(QColor("#a0a7b5"))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, "Generate terrain to preview this view")

        if draw_border:
            painter.setPen(QPen(QColor("#3d414b"), 1.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect)


__all__ = [
    "MINIMAP_MAX_ZOOM",
    "MINIMAP_MIN_ZOOM",
    "MINIMAP_VIEWS",
    "MINIMAP_VIEW_LAYOUT",
    "MINIMAP_VIEW_SLOPE",
    "MINIMAP_VIEW_TERRAIN",
    "MINIMAP_VIEW_TOPO",
    "MINIMAP_VIEW_WALKABLE",
    "MinimapPreviewWidget",
    "MinimapViewport",
    "format_minimap_hint",
    "format_scene_minimap_hint",
]
