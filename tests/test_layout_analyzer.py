from __future__ import annotations

from dataclasses import replace
from math import isclose

from core import (
    Base,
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
    WarningCode,
    analyze_layout,
    serialize_project,
)


def _state(*, routes=(), junctions=(), resources=(), be=True, nf=True) -> ProjectState:
    return ProjectState(
        map_name="analysis_fixture",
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


def _route(
    route_id: str,
    points: tuple[Point2D, ...],
    start: RouteEndpoint | None,
    end: RouteEndpoint | None,
) -> Route:
    return Route(route_id, RouteType.MAIN, points, 100, start, end)


def _direct(
    route_id: str,
    start: RouteEndpoint,
    end: RouteEndpoint,
    distance: float = 100,
) -> Route:
    return _route(
        route_id,
        (Point2D(0, 0), Point2D(distance, 0)),
        start,
        end,
    )


def _warning_codes(result) -> set[WarningCode]:
    return {warning.code for warning in result.warnings}


def test_layout_001_base_connectivity() -> None:
    state = _state(
        routes=(_direct("main", RouteEndpoint.base(Faction.BE), RouteEndpoint.base(Faction.NF)),)
    )

    result = analyze_layout(state)

    assert result.connectivity.base_connectivity is True
    assert result.route_redundancy.route_redundancy == 1
    assert WarningCode.BASES_DISCONNECTED not in _warning_codes(result)


def test_layout_002_disconnected_bases() -> None:
    result = analyze_layout(_state())

    assert result.connectivity.base_connectivity is False
    assert result.route_redundancy.route_redundancy == 0
    assert WarningCode.BASES_DISCONNECTED in _warning_codes(result)


def test_layout_003_unreachable_resource() -> None:
    result = analyze_layout(_state(resources=(Resource("r1", 50, 50),)))

    resource = result.resources[0]
    assert resource.be_distance_hu is None
    assert resource.nf_distance_hu is None
    assert result.connectivity.unreachable_resources == ("r1",)
    assert WarningCode.RESOURCE_UNREACHABLE in _warning_codes(result)


def test_layout_004_two_independent_paths_have_redundancy_two() -> None:
    routes = (
        _direct("be-j1", RouteEndpoint.base(Faction.BE), RouteEndpoint.junction("j1")),
        _direct("j1-nf", RouteEndpoint.junction("j1"), RouteEndpoint.base(Faction.NF)),
        _direct("be-j2", RouteEndpoint.base(Faction.BE), RouteEndpoint.junction("j2")),
        _direct("j2-nf", RouteEndpoint.junction("j2"), RouteEndpoint.base(Faction.NF)),
    )
    result = analyze_layout(_state(junctions=(Junction("j1", 25, 25), Junction("j2", 25, -25)), routes=routes))

    assert result.route_redundancy.edge_disjoint_paths_be_nf == 2
    assert WarningCode.SINGLE_ROUTE_DEPENDENCY not in _warning_codes(result)


def test_single_choke_has_redundancy_one() -> None:
    routes = (
        _direct("be-choke", RouteEndpoint.base(Faction.BE), RouteEndpoint.junction("choke")),
        _direct("choke-nf", RouteEndpoint.junction("choke"), RouteEndpoint.base(Faction.NF)),
    )
    result = analyze_layout(_state(junctions=(Junction("choke", 50, 0),), routes=routes))

    assert result.route_redundancy.route_redundancy == 1
    assert WarningCode.SINGLE_ROUTE_DEPENDENCY in _warning_codes(result)


def test_no_connection_has_redundancy_zero() -> None:
    result = analyze_layout(_state(routes=()))

    assert result.route_redundancy.route_redundancy == 0


def test_polyline_length_sums_segments() -> None:
    route = _route(
        "polyline",
        (Point2D(0, 0), Point2D(3, 4), Point2D(6, 4)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.base(Faction.NF),
    )

    result = analyze_layout(_state(routes=(route,)))

    assert result.route_distances[0].distance_hu == 8


def test_shortest_path_uses_route_network_not_air_distance() -> None:
    resource = Resource("r1", 100, 0)
    route = _route(
        "detour",
        (Point2D(0, 0), Point2D(0, 100), Point2D(100, 100), Point2D(100, 0)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.resource("r1"),
    )

    result = analyze_layout(_state(resources=(resource,), routes=(route,), nf=False))

    assert result.resources[0].be_distance_hu == 300
    assert result.resources[0].be_distance_hu != 100


def test_symmetric_resource_has_zero_fairness_delta() -> None:
    resource = Resource("r1", 50, 0)
    routes = (
        _direct("be-r", RouteEndpoint.base(Faction.BE), RouteEndpoint.resource("r1"), 10),
        _direct("nf-r", RouteEndpoint.base(Faction.NF), RouteEndpoint.resource("r1"), 10),
    )

    result = analyze_layout(_state(resources=(resource,), routes=routes))

    assert result.resources[0].absolute_delta_hu == 0
    assert result.resources[0].relative_delta == 0


def test_asymmetric_resource_reports_absolute_and_relative_delta() -> None:
    resource = Resource("r1", 50, 0)
    routes = (
        _direct("be-r", RouteEndpoint.base(Faction.BE), RouteEndpoint.resource("r1"), 10),
        _direct("nf-r", RouteEndpoint.base(Faction.NF), RouteEndpoint.resource("r1"), 15),
    )

    result = analyze_layout(_state(resources=(resource,), routes=routes))

    assert result.resources[0].absolute_delta_hu == 5
    assert isclose(result.resources[0].relative_delta, 5 / 15)


def test_resource_reachable_from_only_one_base_is_structurally_warned() -> None:
    resource = Resource("r1", 50, 0)
    route = _direct("be-r", RouteEndpoint.base(Faction.BE), RouteEndpoint.resource("r1"))

    result = analyze_layout(_state(resources=(resource,), routes=(route,)))

    assert result.resources[0].be_reachable is True
    assert result.resources[0].nf_reachable is False
    assert WarningCode.RESOURCE_ONE_SIDED in _warning_codes(result)
    assert WarningCode.RESOURCE_UNREACHABLE not in _warning_codes(result)


def test_isolated_route_is_reported_without_coordinate_snapping() -> None:
    route = Route(
        "isolated",
        RouteType.SIDE,
        (Point2D(0, 0), Point2D(100, 0)),
        100,
    )

    result = analyze_layout(_state(routes=(route,)))

    assert result.connectivity.isolated_route_ids == ("isolated",)
    assert result.connectivity.isolated_segment_ids == ("isolated:0",)
    assert WarningCode.ISOLATED_ROUTE_COMPONENT in _warning_codes(result)


def test_analyzer_does_not_mutate_project_state() -> None:
    state = _state(
        resources=(Resource("r1", 50, 0),),
        routes=(_direct("main", RouteEndpoint.base(Faction.BE), RouteEndpoint.resource("r1")),),
    )
    before = serialize_project(state)

    analyze_layout(state)

    assert state == replace(state)
    assert serialize_project(state) == before


def test_analysis_is_deterministic_for_identical_state() -> None:
    state = _state(
        junctions=(Junction("j", 50, 0),),
        routes=(
            _direct("be-j", RouteEndpoint.base(Faction.BE), RouteEndpoint.junction("j")),
            _direct("j-nf", RouteEndpoint.junction("j"), RouteEndpoint.base(Faction.NF)),
        ),
    )

    assert analyze_layout(state) == analyze_layout(state)


def test_empty_valid_state_is_handled_cleanly() -> None:
    state = _state(be=False, nf=False)

    result = analyze_layout(state)

    assert result.connectivity.base_connectivity is False
    assert result.connectivity.components == ()
    assert result.route_redundancy.route_redundancy == 0
    assert result.resources == ()
    assert result.warnings == ()
