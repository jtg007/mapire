"""Fixtures shared by the Phase-1 tests."""

from core import (
    Base,
    Faction,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteType,
    TerrainSettings,
    TerrainStyle,
    TerrainVariation,
    WallShape,
)


def phase1_project() -> ProjectState:
    return ProjectState(
        map_name="phase1_fixture",
        map_width_hu=8192,
        map_height_hu=4096,
        seed=1337,
        be_base=Base(Faction.BE, -3000, 0),
        nf_base=Base(Faction.NF, 3000, 0),
        resources=(
            Resource("resource-1", -1500, -600),
            Resource("resource-2", -500, 700),
            Resource("resource-3", 500, -700),
            Resource("resource-4", 1500, 600),
        ),
        routes=(
            Route(
                "route-main",
                RouteType.MAIN,
                (Point2D(-3000, 0), Point2D(-1000, 100), Point2D(0, 0), Point2D(3000, 0)),
                512,
            ),
            Route("route-side-north", RouteType.SIDE, (Point2D(-3000, 0), Point2D(0, 1200), Point2D(3000, 0)), 256),
            Route("route-side-south", RouteType.SIDE, (Point2D(-3000, 0), Point2D(0, -1200), Point2D(3000, 0)), 256),
        ),
        terrain_settings=TerrainSettings(
            style=TerrainStyle.HILLS,
            terrain_height_hu=1024,
            wall_shape=WallShape.CLIFF,
            variation=TerrainVariation.ROUGH,
            default_route_width_hu=384,
        ),
    )
