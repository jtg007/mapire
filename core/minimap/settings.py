"""Minimal public settings for the deterministic Phase-6 minimap renderer."""

from __future__ import annotations

from dataclasses import dataclass

from ..errors import MinimapRenderError


@dataclass(frozen=True)
class MinimapSettings:
    """The requested raster output size in pixels.

    Letterboxing is derived from the ProjectState map aspect ratio rather than
    being a user-controlled styling setting.  Each dimension needs at least
    two pixels because the transform represents both map bounds explicitly.
    """

    output_width_px: int = 512
    output_height_px: int = 512

    def __post_init__(self) -> None:
        for name, value in (
            ("output_width_px", self.output_width_px),
            ("output_height_px", self.output_height_px),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 2:
                raise MinimapRenderError(
                    "invalid_output_dimension",
                    f"{name} must be an integer >= 2",
                    f"settings.{name}",
                )
