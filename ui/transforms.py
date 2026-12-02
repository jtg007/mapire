"""World/Screen coordinate conversion for the Phase-3 map view.

The transform is deliberately independent of Qt.  It uses a centered visual
map rectangle and a screen Y axis that grows downward.  This is a view
convention only; it does not impose an engine world-bound rule on the core.
"""

from __future__ import annotations

from dataclasses import dataclass

from core import Point2D


@dataclass(frozen=True)
class ScreenPoint:
    x: float
    y: float


@dataclass
class WorldScreenTransform:
    """Bidirectional transform with pan/zoom stored only as view state."""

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
    center_x_hu: float = 0.0
    center_y_hu: float = 0.0
    center_x_hu: float = 0.0
    center_y_hu: float = 0.0

    def __post_init__(self) -> None:
        self._validate_dimensions()
        if self.viewport_width_px <= 0 or self.viewport_height_px <= 0:
            raise ValueError("viewport dimensions must be positive")
        if self.zoom_factor <= 0:
            raise ValueError("zoom_factor must be positive")

    def _validate_dimensions(self) -> None:
        if self.map_width_hu <= 0 or self.map_height_hu <= 0:
            raise ValueError("map dimensions must be positive")

    @property
    def scale_px_per_hu(self) -> float:
        width = max(1.0, self.viewport_width_px - 2.0 * self.fit_margin_x_px)
        height = max(1.0, self.viewport_height_px - 2.0 * self.fit_margin_y_px)
        return min(width / self.map_width_hu, height / self.map_height_hu) * self.zoom_factor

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

    def set_viewport_size(self, width_px: float, height_px: float) -> None:
        if width_px <= 0 or height_px <= 0:
            return
        self.viewport_width_px = width_px
        self.viewport_height_px = height_px

    def fit_map(self) -> None:
        self.zoom_factor = 1.0
        self.pan_x_px = 0.0
        self.pan_y_px = 0.0

    def pan(self, delta_x_px: float, delta_y_px: float) -> None:
        self.pan_x_px += delta_x_px
        self.pan_y_px += delta_y_px

    def zoom_at(self, factor: float, screen_x: float, screen_y: float) -> None:
        if factor <= 0:
            raise ValueError("zoom factor must be positive")
        before = self.screen_to_world(ScreenPoint(screen_x, screen_y))
        self.zoom_factor *= factor
        after_without_pan = self.world_to_screen(before)
        self.pan_x_px += screen_x - after_without_pan.x
        self.pan_y_px += screen_y - after_without_pan.y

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
