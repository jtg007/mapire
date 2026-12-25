"""Small UI-only value objects for tools and selection."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class EditorTool(str, Enum):
    """Tools available on the layout map."""

    SELECT = "SELECT"
    BE_BASE = "BE BASE"
    NF_BASE = "NF BASE"
    RESOURCE = "RESOURCE"
    BUILD_PLOT = "BUILD PLOT"
    PROP = "PROP"
    STRUCTURE = "STRUCTURE"
    BRUSH_BLOCKOUT = "BRUSH BLOCKOUT"
    MAIN_ROUTE = "MAIN ROUTE"
    SIDE_ROUTE = "SIDE ROUTE"
    CURVE_ROUTE = "CURVE ROUTE"
    WALKABILITY_ZONE = "WALKABILITY ZONE"
    SCULPT = "SCULPT"
    TEXTURE_PAINT = "TEXTURE PAINT"
    MEASURE = "MEASURE"
    BUILDING_VISUALIZER = "BUILDING VISUALIZER"
    ARTILLERY_RANGE = "ARTILLERY RANGE"
    DELETE = "DELETE"


class SelectionKind(str, Enum):
    BASE = "BASE"
    RESOURCE = "RESOURCE"
    BUILD_PLOT = "BUILD_PLOT"
    PROP = "PROP"
    PROP_ZONE = "PROP_ZONE"
    MAP_ZONE = "MAP_ZONE"
    STARTER_BUILDING = "STARTER_BUILDING"
    STRUCTURE = "STRUCTURE"
    MPREFAB = "MPREFAB"
    CONVEX_BRUSH = "CONVEX_BRUSH"
    JUNCTION = "JUNCTION"
    ROUTE = "ROUTE"


@dataclass(frozen=True)
class Selection:
    """A UI selection; it is intentionally not part of ``ProjectState``."""

    kind: SelectionKind
    object_id: str

    @classmethod
    def base(cls, faction: str) -> "Selection":
        return cls(SelectionKind.BASE, faction)

    @classmethod
    def resource(cls, resource_id: str) -> "Selection":
        return cls(SelectionKind.RESOURCE, resource_id)

    @classmethod
    def build_plot(cls, plot_id: str) -> "Selection":
        return cls(SelectionKind.BUILD_PLOT, plot_id)

    @classmethod
    def prop(cls, prop_id: str) -> "Selection":
        return cls(SelectionKind.PROP, prop_id)

    @classmethod
    def prop_zone(cls, zone_id: str) -> "Selection":
        return cls(SelectionKind.PROP_ZONE, zone_id)

    @classmethod
    def map_zone(cls, zone_id: str) -> "Selection":
        return cls(SelectionKind.MAP_ZONE, zone_id)

    @classmethod
    def starter_building(cls, building_id: str) -> "Selection":
        return cls(SelectionKind.STARTER_BUILDING, building_id)

    @classmethod
    def structure(cls, structure_id: str) -> "Selection":
        return cls(SelectionKind.STRUCTURE, structure_id)

    @classmethod
    def mprefab(cls, instance_id: str) -> "Selection":
        return cls(SelectionKind.MPREFAB, instance_id)

    @classmethod
    def convex_brush(cls, brush_id: str) -> "Selection":
        return cls(SelectionKind.CONVEX_BRUSH, brush_id)

    @classmethod
    def junction(cls, junction_id: str) -> "Selection":
        return cls(SelectionKind.JUNCTION, junction_id)

    @classmethod
    def route(cls, route_id: str) -> "Selection":
        return cls(SelectionKind.ROUTE, route_id)
