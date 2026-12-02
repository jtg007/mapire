from __future__ import annotations

from core import (
    Base,
    EndpointKind,
    Faction,
    Junction,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    TerrainSettings,
    TerrainStyle,
    TerrainVariation,
    WallShape,
    validate_project_state,
)
from core.analysis.graph import GraphNodeKind, build_layout_graph


def _state(*, routes=(), junctions=(), resources=(), be=True, nf=True) -> ProjectState:
    return ProjectState(
        map_name="graph_fixture",
        map_width_hu=1000,
        map_height_hu=1000,
        be_base=Base(Faction.BE, 0, 0) if be else None,
        nf_base=Base(Faction.NF, 100, 0) if nf else None,
        resources=tuple(resources),
        junctions=tuple(junctions),
        routes=tuple(routes),
        terrain_settings=TerrainSettings(
            style=TerrainStyle.FLAT,
            terrain_height_hu=0,
            wall_shape=WallShape.GENTLE,
            variation=TerrainVariation.SMOOTH,
            default_route_width_hu=100,
        ),
    )


def _route(route_id: str, first: RouteEndpoint | None, last: RouteEndpoint | None) -> Route:
    return Route(
        route_id,
        RouteType.MAIN,
        (Point2D(0, 0), Point2D(100, 0)),
        100,
        first,
        last,
    )


def test_explicit_endpoints_are_the_only_connections() -> None:
    state = _state(
        routes=(
            Route(
                "route-a",
                RouteType.MAIN,
                (Point2D(0, 0), Point2D(100, 0)),
                100,
            ),
            _route("route-b", RouteEndpoint.base(Faction.BE), RouteEndpoint.base(Faction.NF)),
        )
    )

    assert validate_project_state(state) == ()
    graph = build_layout_graph(state)

    assert len(graph.edges) == 2
    assert {edge.route_id for edge in graph.edges} == {"route-a", "route-b"}
    assert any(node.kind is GraphNodeKind.ROUTE_POINT for node in graph.nodes)
    assert not any(
        node.kind is GraphNodeKind.ROUTE_POINT and node.node_id == "route-b:0"
        for node in graph.nodes
    )


def test_junction_endpoints_join_routes_without_coordinate_snapping() -> None:
    state = _state(
        junctions=(Junction("middle", 50, 0),),
        routes=(
            Route(
                "left",
                RouteType.MAIN,
                (Point2D(0, 0), Point2D(49, 0)),
                100,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.junction("middle"),
            ),
            Route(
                "right",
                RouteType.MAIN,
                (Point2D(51, 0), Point2D(100, 0)),
                100,
                RouteEndpoint.junction("middle"),
                RouteEndpoint.base(Faction.NF),
            ),
        ),
    )

    graph = build_layout_graph(state)
    be = next(node for node in graph.nodes if node.kind is GraphNodeKind.BASE and node.node_id == "BE")
    nf = next(node for node in graph.nodes if node.kind is GraphNodeKind.BASE and node.node_id == "NF")

    assert graph.edge_disjoint_path_count(be, nf) == 1
    assert len(graph.connected_components()) == 1
    assert EndpointKind.JUNCTION is RouteEndpoint.junction("middle").kind
