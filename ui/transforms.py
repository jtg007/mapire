"""World/Screen coordinate conversion for the Phase-3 map view.

The transform is deliberately independent of Qt.  It uses a centered visual
map rectangle and a screen Y axis that grows downward.  This is a view
convention only; it does not impose an engine world-bound rule on the core.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from core import Point2D

MAP_MIN_ZOOM: float = 1.0
MAP_MAX_ZOOM: float = 16.0
MAP_ZOOM_EPSILON: float = 1e-4


@dataclass(frozen=True)
class ScreenPoint:
    x: float
    y: float


@dataclass
class WorldScreenTransform:
    """Bidirectional transform with clamped pan/zoom stored only as view state.

    At ``1.0×`` (fit), the map stays anchored and centered in the viewport so
    dragging cannot shove the full map off-center. Above ``1.0×`` (up to
    ``16.0×``), soft bounds allow pulling any map edge smoothly up to the
    viewport center for comfortable edge editing while keeping the map on-screen.
    """

    map_width_hu: float
    map_height_hu: float
    viewport_width_px: float = 1.0
    viewport_height_px: float = 1.0
    zoom_factor: float = 1.0
    pan_x_px: float = 0.0
    pan_y_px: float = 0.0
    # Free space kept around the fitted map (view only, e.g. for floating controls).
    fit_margin_x_px: float = 0.0
    fit_margin_y_px: float = 0.0
    center_x_hu: float = 0.0
    center_y_hu: float = 0.0

    def __post_init__(self) -> None:
        self._validate_dimensions()
        if self.viewport_width_px <= 0 or self.viewport_height_px <= 0:
            raise ValueError("viewport dimensions must be positive")
        if self.zoom_factor <= 0:
            raise ValueError("zoom_factor must be positive")
        self.clamp_view()

    def _validate_dimensions(self) -> None:
        if self.map_width_hu <= 0 or self.map_height_hu <= 0:
            raise ValueError("map dimensions must be positive")

    @property
    def is_zoomed(self) -> bool:
        return self.zoom_factor > MAP_MIN_ZOOM + MAP_ZOOM_EPSILON

    @property
    def scale_px_per_hu(self) -> float:
        width = max(1.0, self.viewport_width_px - 2.0 * self.fit_margin_x_px)
        height = max(1.0, self.viewport_height_px - 2.0 * self.fit_margin_y_px)
        return min(width / self.map_width_hu, height / self.map_height_hu) * self.zoom_factor

    def clamp_view(self) -> None:
        """Clamp zoom to ``[1.0, 16.0]`` and pan within smooth, map-preserving bounds."""

        z = float(self.zoom_factor)
        if not math.isfinite(z) or z <= MAP_MIN_ZOOM + MAP_ZOOM_EPSILON:
            self.zoom_factor = MAP_MIN_ZOOM
            self.pan_x_px = 0.0
            self.pan_y_px = 0.0
            return
        if z > MAP_MAX_ZOOM:
            self.zoom_factor = MAP_MAX_ZOOM
        else:
            self.zoom_factor = z

        scale = self.scale_px_per_hu
        half_map_w = (self.map_width_hu * scale) * 0.5
        half_map_h = (self.map_height_hu * scale) * 0.5
        # Smooth ramp from 0 at 1.0× to full half-map extent at >= 2.0× so
        # zooming back to 1.0× glides smoothly into center with zero jump,
        # while >= 2.0× lets any corner be centered away from bottom/top bars.
        soft_ratio = min(1.0, self.zoom_factor - MAP_MIN_ZOOM)
        max_pan_x = half_map_w * soft_ratio
        max_pan_y = half_map_h * soft_ratio
        px = float(self.pan_x_px) if math.isfinite(self.pan_x_px) else 0.0
        py = float(self.pan_y_px) if math.isfinite(self.pan_y_px) else 0.0
        self.pan_x_px = max(-max_pan_x, min(max_pan_x, px))
        self.pan_y_px = max(-max_pan_y, min(max_pan_y, py))

    def set_map_dimensions(
        self,
        width_hu: float,
        height_hu: float,
        *,
        center_x_hu: float = 0.0,
        center_y_hu: float = 0.0,
    ) -> None:
        if width_hu <= 0 or height_hu <= 0:
            raise ValueError("map dimensions must be positive")
        self.map_width_hu = width_hu
        self.map_height_hu = height_hu
        self.center_x_hu = float(center_x_hu)
        self.center_y_hu = float(center_y_hu)
        self.clamp_view()

    def set_viewport_size(self, width_px: float, height_px: float) -> None:
        if width_px <= 0 or height_px <= 0:
            return
        self.viewport_width_px = width_px
        self.viewport_height_px = height_px
        self.clamp_view()

    def fit_map(self) -> None:
        self.zoom_factor = MAP_MIN_ZOOM
        self.pan_x_px = 0.0
        self.pan_y_px = 0.0

    def pan(self, delta_x_px: float, delta_y_px: float) -> None:
        if not self.is_zoomed:
            self.pan_x_px = 0.0
            self.pan_y_px = 0.0
            return
        self.pan_x_px += delta_x_px
        self.pan_y_px += delta_y_px
        self.clamp_view()

    def zoom_at(self, factor: float, screen_x: float, screen_y: float) -> None:
        if factor <= 0:
            raise ValueError("zoom factor must be positive")
        before = self.screen_to_world(ScreenPoint(screen_x, screen_y))
        target_zoom = self.zoom_factor * factor
        if target_zoom <= MAP_MIN_ZOOM + MAP_ZOOM_EPSILON:
            self.fit_map()
            return
        self.zoom_factor = min(MAP_MAX_ZOOM, target_zoom)
        after_without_pan = self.world_to_screen(before)
        self.pan_x_px += screen_x - after_without_pan.x
        self.pan_y_px += screen_y - after_without_pan.y
        self.clamp_view()

    def world_to_screen(self, point: Point2D) -> ScreenPoint:
        scale = self.scale_px_per_hu
        return ScreenPoint(
            self.viewport_width_px / 2.0 + self.pan_x_px + (point.x - self.center_x_hu) * scale,
            self.viewport_height_px / 2.0 + self.pan_y_px - (point.y - self.center_y_hu) * scale,
        )

    def screen_to_world(self, point: ScreenPoint) -> Point2D:
        scale = self.scale_px_per_hu
        return Point2D(
            self.center_x_hu + (point.x - self.viewport_width_px / 2.0 - self.pan_x_px) / scale,
            self.center_y_hu - (point.y - self.viewport_height_px / 2.0 - self.pan_y_px) / scale,
        )

    def map_rect_screen(self) -> tuple[float, float, float, float]:
        top_left = self.world_to_screen(
            Point2D(self.center_x_hu - self.map_width_hu / 2.0, self.center_y_hu + self.map_height_hu / 2.0)
        )
        bottom_right = self.world_to_screen(
            Point2D(self.center_x_hu + self.map_width_hu / 2.0, self.center_y_hu - self.map_height_hu / 2.0)
        )
        return top_left.x, top_left.y, bottom_right.x, bottom_right.y
