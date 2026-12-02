"""Structured, GUI-independent terrain generation results."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from ..terrain_settings import TerrainStyle
from .heightfield import HeightField
from .walkability import WalkabilityResult


_VALID_EDGES: frozenset[str] = frozenset({"north", "south", "east", "west"})


@dataclass(frozen=True)
class TerrainMetadata:
    """Measured generation facts, deliberately without gameplay claims."""

    min_height_hu: float
    max_height_hu: float
    route_ids: tuple[str, ...] = ()
    # Constant water surface elevation in HU (``None`` for dry landscapes).
    water_level_hu: float | None = None
    # Map edges that open seamlessly onto water in the 3D skybox (subset of north/south/east/west).
    open_water_edges: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.min_height_hu)) or not math.isfinite(float(self.max_height_hu)):
            raise ValueError("terrain metadata heights must be finite")
        if self.max_height_hu < self.min_height_hu:
            raise ValueError("terrain metadata max_height_hu must be >= min_height_hu")
        if not isinstance(self.route_ids, tuple) or not all(isinstance(route_id, str) for route_id in self.route_ids):
            raise ValueError("terrain metadata route_ids must be a tuple of strings")
        if self.water_level_hu is not None:
            if isinstance(self.water_level_hu, bool) or not math.isfinite(float(self.water_level_hu)):
                raise ValueError("terrain metadata water_level_hu must be None or a finite number")
            object.__setattr__(self, "water_level_hu", float(self.water_level_hu))
        if isinstance(self.open_water_edges, list):
            object.__setattr__(self, "open_water_edges", tuple(self.open_water_edges))
        if not isinstance(self.open_water_edges, tuple) or any(
            not isinstance(edge, str) or edge not in _VALID_EDGES for edge in self.open_water_edges
        ):
            raise ValueError("terrain metadata open_water_edges must contain only north/south/east/west")


@dataclass(frozen=True)
class TerrainResult:
    """The one absolute-height result produced by the Phase-4 core."""

    heightfield: HeightField
    style: TerrainStyle
    metadata: TerrainMetadata
    # D-103 zone report; ``None`` when walkability enforcement is off.
    walkability: WalkabilityResult | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.heightfield, HeightField):
            raise ValueError("terrain result heightfield must be a HeightField")
        if not isinstance(self.style, TerrainStyle):
            raise ValueError("terrain result style must be a TerrainStyle")
        if not isinstance(self.metadata, TerrainMetadata):
            raise ValueError("terrain result metadata must be TerrainMetadata")

    @property
    def height_field(self) -> HeightField:
        """Spelled-out alias for callers using the specification's wording."""

        return self.heightfield

    @property
    def min_height_hu(self) -> float:
        return self.metadata.min_height_hu

    @property
    def max_height_hu(self) -> float:
        return self.metadata.max_height_hu

    @property
    def water_level_hu(self) -> float | None:
        return self.metadata.water_level_hu

    @property
    def open_water_edges(self) -> tuple[str, ...]:
        return self.metadata.open_water_edges

    @property
    def has_water(self) -> bool:
        return self.metadata.water_level_hu is not None
