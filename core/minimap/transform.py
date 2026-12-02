"""Explicit centered World-HU to minimap-pixel coordinate conversion.

World space uses the existing V2 centered map convention: ``(0, 0)`` is the
map center, X increases east/right, and Y increases north/up.  Raster pixels
have their origin at the top-left of the image, X increases right, and Y
increases down.  Therefore only the Y axis is inverted.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

from ..errors import MinimapRenderError
from ..layout import Point2D
from .settings import MinimapSettings


@dataclass(frozen=True)
class PixelPoint:
    """A continuous pixel-center coordinate in a minimap raster."""

    x: float
    y: float


@dataclass(frozen=True)
class MinimapViewport:
    """The inclusive pixel-center rectangle occupied by the world map."""

    left_px: float
    top_px: float
    right_px: float
    bottom_px: float

    @property
    def span_width_px(self) -> float:
        """Continuous horizontal distance between the two map-bound pixels."""

        return self.right_px - self.left_px

    @property
    def span_height_px(self) -> float:
        """Continuous vertical distance between the two map-bound pixels."""

        return self.bottom_px - self.top_px

    def contains_pixel(self, x_px: float, y_px: float, *, tolerance_px: float = 1.0e-9) -> bool:
        """Return whether a continuous pixel point lies inside map bounds."""

        return (
            self.left_px - tolerance_px <= x_px <= self.right_px + tolerance_px
            and self.top_px - tolerance_px <= y_px <= self.bottom_px + tolerance_px
        )


@dataclass(frozen=True)
class MinimapTransform:
    """The single deterministic transform shared by minimap render consumers.

    Pixel coordinates address raster sample centers from ``0`` through
    ``output_dimension_px - 1``.  Map-bound coordinates can be fractional on
    the letterboxed axis; this is intentional and avoids aspect distortion.
    """

    map_width_hu: float
    map_height_hu: float
    output_width_px: int
    output_height_px: int
    pixels_per_hu: float
    viewport: MinimapViewport

    @classmethod
    def for_map(
        cls,
        map_width_hu: float,
        map_height_hu: float,
        settings: MinimapSettings,
    ) -> "MinimapTransform":
        """Create an aspect-preserving centered transform for one map/output."""

        if not isinstance(settings, MinimapSettings):
            raise MinimapRenderError("invalid_settings", "expected MinimapSettings", "settings")
        for name, value in (("map_width_hu", map_width_hu), ("map_height_hu", map_height_hu)):
            if not _is_finite_number(value) or float(value) <= 0:
                raise MinimapRenderError(
                    "invalid_map_dimension",
                    f"{name} must be a finite number > 0",
                    name,
                )

        # Pixel coordinates identify sample centers, so each usable extent is
        # dimension - 1.  This maps both world bounds exactly and keeps the
        # World-HU scale identical on X and Y.
        output_span_x = settings.output_width_px - 1
        output_span_y = settings.output_height_px - 1
        pixels_per_hu = min(
            output_span_x / float(map_width_hu),
            output_span_y / float(map_height_hu),
        )
        viewport_span_x = float(map_width_hu) * pixels_per_hu
        viewport_span_y = float(map_height_hu) * pixels_per_hu
        left_px = (output_span_x - viewport_span_x) / 2.0
        top_px = (output_span_y - viewport_span_y) / 2.0
        viewport = MinimapViewport(
            left_px=left_px,
            top_px=top_px,
            right_px=left_px + viewport_span_x,
            bottom_px=top_px + viewport_span_y,
        )
        return cls(
            map_width_hu=float(map_width_hu),
            map_height_hu=float(map_height_hu),
            output_width_px=settings.output_width_px,
            output_height_px=settings.output_height_px,
            pixels_per_hu=pixels_per_hu,
            viewport=viewport,
        )

    @property
    def padding_left_px(self) -> float:
        return self.viewport.left_px

    @property
    def padding_top_px(self) -> float:
        return self.viewport.top_px

    @property
    def padding_right_px(self) -> float:
        return (self.output_width_px - 1) - self.viewport.right_px

    @property
    def padding_bottom_px(self) -> float:
        return (self.output_height_px - 1) - self.viewport.bottom_px

    def world_to_pixel(self, x_hu: float, y_hu: float) -> PixelPoint:
        """Map centered World-HU coordinates to continuous raster coordinates."""

        self._validate_finite_pair(x_hu, y_hu, "world")
        return PixelPoint(
            x=self.viewport.left_px + (float(x_hu) + self.map_width_hu / 2.0) * self.pixels_per_hu,
            y=self.viewport.top_px + (self.map_height_hu / 2.0 - float(y_hu)) * self.pixels_per_hu,
        )

    def pixel_to_world(self, x_px: float, y_px: float) -> Point2D:
        """Map continuous raster coordinates back to centered World-HU.

        Pixels in the automatically generated padding map to coordinates just
        outside map bounds.  ``viewport.contains_pixel`` identifies whether a
        pixel belongs to the actual map image.
        """

        self._validate_finite_pair(x_px, y_px, "pixel")
        return Point2D(
            x=(float(x_px) - self.viewport.left_px) / self.pixels_per_hu - self.map_width_hu / 2.0,
            y=self.map_height_hu / 2.0 - (float(y_px) - self.viewport.top_px) / self.pixels_per_hu,
        )

    @staticmethod
    def _validate_finite_pair(x: float, y: float, path: str) -> None:
        if not _is_finite_number(x) or not _is_finite_number(y):
            raise MinimapRenderError("non_finite_coordinate", "coordinates must be finite", path)


def _is_finite_number(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value))
