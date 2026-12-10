"""Pure headless zoom, pan and UV/world coordinate math for the interactive Minimap (AP 14).

Contains zero Qt, OpenGL, ``source.*`` or ``tools.*`` imports so viewport math can be
tested deterministically in isolation and shared cleanly by ``ui/minimap_preview.py``
and ``ui/minimap_dock.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

MINIMAP_MIN_ZOOM: float = 1.0
MINIMAP_MAX_ZOOM: float = 8.0
MINIMAP_ZOOM_EPSILON: float = 1e-4
MINIMAP_WHEEL_BASE_FACTOR: float = 1.18
MINIMAP_STEP_ZOOM_FACTOR: float = 1.5

RectTuple = tuple[float, float, float, float]  # (left, top, width, height)


def _clamp(value: float, low: float, high: float) -> float:
    if not math.isfinite(value):
        return low
    if value < low:
        return low
    if value > high:
        return high
    return value


def clamp_minimap_zoom(zoom: float) -> float:
    """Clamp zoom to ``[1.0, 8.0]``, snapping tiny values near ``1.0`` cleanly to ``1.0``."""

    if not math.isfinite(zoom):
        return MINIMAP_MIN_ZOOM
    z = float(zoom)
    if z <= MINIMAP_MIN_ZOOM + MINIMAP_ZOOM_EPSILON:
        return MINIMAP_MIN_ZOOM
    if z >= MINIMAP_MAX_ZOOM:
        return MINIMAP_MAX_ZOOM
    return z


def format_minimap_zoom_label(zoom: float) -> str:
    """Return a compact studio zoom readout such as ``1×``, ``1.5×``, ``2.5×``, ``8×``."""

    z = clamp_minimap_zoom(zoom)
    rounded = round(z, 1)
    if z > MINIMAP_MIN_ZOOM + MINIMAP_ZOOM_EPSILON and rounded <= MINIMAP_MIN_ZOOM:
        return f"{z:.2f}×"
    if abs(rounded - round(rounded)) < 1e-6:
        return f"{int(round(rounded))}×"
    return f"{rounded:.1f}×"


def world_to_uv(
    x_hu: float,
    y_hu: float,
    map_width_hu: float,
    map_height_hu: float,
    *,
    center_x_hu: float = 0.0,
    center_y_hu: float = 0.0,
) -> tuple[float, float]:
    """Convert Source world coordinates ``(x_hu, y_hu)`` to north-up normalized UV ``[0..1]``."""

    if map_width_hu <= 0.0 or map_height_hu <= 0.0:
        return (0.5, 0.5)
    u = ((float(x_hu) - float(center_x_hu)) + float(map_width_hu) * 0.5) / float(map_width_hu)
    v = (float(map_height_hu) * 0.5 - (float(y_hu) - float(center_y_hu))) / float(map_height_hu)
    return (u, v)


def uv_to_world(
    u: float,
    v: float,
    map_width_hu: float,
    map_height_hu: float,
    *,
    center_x_hu: float = 0.0,
    center_y_hu: float = 0.0,
) -> tuple[float, float]:
    """Convert north-up normalized UV ``[0..1]`` to Source world coordinates ``(x_hu, y_hu)``."""

    if map_width_hu <= 0.0 or map_height_hu <= 0.0:
        return (float(center_x_hu), float(center_y_hu))
    x_hu = float(center_x_hu) + (float(u) - 0.5) * float(map_width_hu)
    y_hu = float(center_y_hu) + (0.5 - float(v)) * float(map_height_hu)
    return (x_hu, y_hu)


@dataclass(frozen=True)
class MinimapViewport:
    """Immutable, edge-clamped 1×–8× UV viewport over the normalized ``[0, 1] × [0, 1]`` map."""

    zoom: float = MINIMAP_MIN_ZOOM
    center_u: float = 0.5
    center_v: float = 0.5

    def __post_init__(self) -> None:
        z = clamp_minimap_zoom(self.zoom)
        half = 0.5 / z
        cu = _clamp(float(self.center_u), half, 1.0 - half)
        cv = _clamp(float(self.center_v), half, 1.0 - half)
        object.__setattr__(self, "zoom", z)
        object.__setattr__(self, "center_u", cu)
        object.__setattr__(self, "center_v", cv)

    @property
    def is_zoomed(self) -> bool:
        return self.zoom > MINIMAP_MIN_ZOOM + MINIMAP_ZOOM_EPSILON

    @property
    def uv_span(self) -> float:
        return 1.0 / self.zoom

    @property
    def u_min(self) -> float:
        return _clamp(self.center_u - 0.5 * self.uv_span, 0.0, 1.0)

    @property
    def u_max(self) -> float:
        return _clamp(self.center_u + 0.5 * self.uv_span, 0.0, 1.0)

    @property
    def v_min(self) -> float:
        return _clamp(self.center_v - 0.5 * self.uv_span, 0.0, 1.0)

    @property
    def v_max(self) -> float:
        return _clamp(self.center_v + 0.5 * self.uv_span, 0.0, 1.0)

    @property
    def uv_bounds(self) -> tuple[float, float, float, float]:
        """Visible UV rectangle ``(u_min, v_min, u_max, v_max)`` strictly within ``[0, 1]``."""

        return (self.u_min, self.v_min, self.u_max, self.v_max)

    def reset(self) -> MinimapViewport:
        """Return a fresh centered ``1.0×`` viewport."""

        return MinimapViewport(MINIMAP_MIN_ZOOM, 0.5, 0.5)

    def with_zoom_at_fraction(self, target_zoom: float, rx: float, ry: float) -> MinimapViewport:
        """Zoom to ``target_zoom`` while keeping the map UV at rect fraction ``(rx, ry)`` anchored."""

        fx = _clamp(float(rx), 0.0, 1.0)
        fy = _clamp(float(ry), 0.0, 1.0)
        span_old = self.uv_span
        anchor_u = self.u_min + fx * span_old
        anchor_v = self.v_min + fy * span_old

        new_zoom = clamp_minimap_zoom(target_zoom)
        span_new = 1.0 / new_zoom
        new_center_u = anchor_u + (0.5 - fx) * span_new
        new_center_v = anchor_v + (0.5 - fy) * span_new
        return MinimapViewport(new_zoom, new_center_u, new_center_v)

    def zoom_at_pixel(
        self,
        target_zoom: float,
        px: float,
        py: float,
        rect: RectTuple,
    ) -> MinimapViewport:
        """Zoom to ``target_zoom`` while keeping the map point under widget pixel ``(px, py)`` fixed."""

        left, top, width, height = rect
        if width <= 1e-6 or height <= 1e-6:
            return self.with_zoom_at_fraction(target_zoom, 0.5, 0.5)
        rx = (float(px) - float(left)) / float(width)
        ry = (float(py) - float(top)) / float(height)
        return self.with_zoom_at_fraction(target_zoom, rx, ry)

    def zoom_by_wheel(
        self,
        angle_delta_y: float,
        px: float,
        py: float,
        rect: RectTuple,
        *,
        base_factor: float = MINIMAP_WHEEL_BASE_FACTOR,
    ) -> MinimapViewport:
        """Apply a mouse-wheel notch delta (``120`` units = 1 step) anchored at ``(px, py)``."""

        if not math.isfinite(angle_delta_y) or angle_delta_y == 0.0:
            return self
        steps = float(angle_delta_y) / 120.0
        target_zoom = self.zoom * (float(base_factor) ** steps)
        return self.zoom_at_pixel(target_zoom, px, py, rect)

    def zoom_in(self, factor: float = MINIMAP_STEP_ZOOM_FACTOR) -> MinimapViewport:
        """Zoom in around the current visible viewport center."""

        return self.with_zoom_at_fraction(self.zoom * float(factor), 0.5, 0.5)

    def zoom_out(self, factor: float = MINIMAP_STEP_ZOOM_FACTOR) -> MinimapViewport:
        """Zoom out around the current visible viewport center."""

        return self.with_zoom_at_fraction(self.zoom / float(factor), 0.5, 0.5)

    def pan_by_pixels(
        self,
        dx_px: float,
        dy_px: float,
        rect: RectTuple,
    ) -> MinimapViewport:
        """Pan the zoomed minimap window by a screen drag delta ``(dx_px, dy_px)``."""

        left, top, width, height = rect
        del left, top
        if not self.is_zoomed or width <= 1e-6 or height <= 1e-6:
            return self
        du = -(float(dx_px) / float(width)) * self.uv_span
        dv = -(float(dy_px) / float(height)) * self.uv_span
        return MinimapViewport(self.zoom, self.center_u + du, self.center_v + dv)

    def uv_to_pixel(self, u: float, v: float, rect: RectTuple) -> tuple[float, float]:
        """Project normalized map UV ``(u, v)`` into widget pixel coordinates over ``rect``."""

        left, top, width, height = rect
        span = self.uv_span
        px = float(left) + ((float(u) - self.u_min) / span) * float(width)
        py = float(top) + ((float(v) - self.v_min) / span) * float(height)
        return (px, py)

    def pixel_to_uv(
        self,
        px: float,
        py: float,
        rect: RectTuple,
        *,
        clamp_to_rect: bool = False,
    ) -> tuple[float, float]:
        """Project widget pixel ``(px, py)`` into normalized map UV ``(u, v)``."""

        left, top, width, height = rect
        if width <= 1e-6 or height <= 1e-6:
            return (self.center_u, self.center_v)
        rx = (float(px) - float(left)) / float(width)
        ry = (float(py) - float(top)) / float(height)
        if clamp_to_rect:
            rx = _clamp(rx, 0.0, 1.0)
            ry = _clamp(ry, 0.0, 1.0)
        u = self.u_min + rx * self.uv_span
        v = self.v_min + ry * self.uv_span
        if clamp_to_rect:
            u = _clamp(u, 0.0, 1.0)
            v = _clamp(v, 0.0, 1.0)
        return (u, v)

    def world_to_pixel(
        self,
        x_hu: float,
        y_hu: float,
        map_width_hu: float,
        map_height_hu: float,
        rect: RectTuple,
        *,
        center_x_hu: float = 0.0,
        center_y_hu: float = 0.0,
    ) -> tuple[float, float]:
        """Project world coordinates ``(x_hu, y_hu)`` directly to widget pixels."""

        u, v = world_to_uv(
            x_hu,
            y_hu,
            map_width_hu,
            map_height_hu,
            center_x_hu=center_x_hu,
            center_y_hu=center_y_hu,
        )
        return self.uv_to_pixel(u, v, rect)

    def pixel_to_world(
        self,
        px: float,
        py: float,
        map_width_hu: float,
        map_height_hu: float,
        rect: RectTuple,
        *,
        clamp_to_rect: bool = True,
        center_x_hu: float = 0.0,
        center_y_hu: float = 0.0,
    ) -> tuple[float, float]:
        """Unproject widget pixel ``(px, py)`` directly to world coordinates ``(x_hu, y_hu)``."""

        u, v = self.pixel_to_uv(px, py, rect, clamp_to_rect=clamp_to_rect)
        return uv_to_world(
            u,
            v,
            map_width_hu,
            map_height_hu,
            center_x_hu=center_x_hu,
            center_y_hu=center_y_hu,
        )

    def source_image_rect(self, image_width: float, image_height: float) -> RectTuple:
        """Return the fractional ``(x, y, w, h)`` sub-rectangle of the cached map image to draw."""

        w = max(0.0, float(image_width))
        h = max(0.0, float(image_height))
        return (
            self.u_min * w,
            self.v_min * h,
            self.uv_span * w,
            self.uv_span * h,
        )

    def full_map_screen_rect(self, rect: RectTuple) -> RectTuple:
        """Return the projected ``(left, top, width, height)`` of the entire ``[0..1]`` map in screen space."""

        x0, y0 = self.uv_to_pixel(0.0, 0.0, rect)
        x1, y1 = self.uv_to_pixel(1.0, 1.0, rect)
        return (x0, y0, x1 - x0, y1 - y0)


__all__ = [
    "MINIMAP_MAX_ZOOM",
    "MINIMAP_MIN_ZOOM",
    "MINIMAP_STEP_ZOOM_FACTOR",
    "MINIMAP_WHEEL_BASE_FACTOR",
    "MINIMAP_ZOOM_EPSILON",
    "MinimapViewport",
    "RectTuple",
    "clamp_minimap_zoom",
    "format_minimap_zoom_label",
    "uv_to_world",
    "world_to_uv",
]
