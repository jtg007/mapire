from __future__ import annotations

import math
from dataclasses import replace

import pytest

from core import (
    Faction,
    Junction,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteAttachment,
    RouteEndpoint,
    RouteType,
    StateValidationError,
    AddRouteWithConnections,
    analyze_layout,
    deserialize_project,
    serialize_project,
)
from tests.fixtures.project import phase1_project
from ui import ProjectController


def _branch_state() -> ProjectState:
    return replace(
        phase1_project(),
        resources=(Resource("resource-branch", 0, 100),),
        routes=(
            Route(
                "route-main",
                RouteType.MAIN,
                (Point2D(-3000, 0), Point2D(3000, 0)),
                512,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.base(Faction.NF),
            ),
        ),
        junctions=(),
    )


def _branch_command() -> AddRouteWithConnections:
    return AddRouteWithConnections(
        "route-side",
        RouteType.SIDE,
        (Point2D(0, 0), Point2D(0, 100)),
        256,
        RouteAttachment("route-main", Point2D(0, 0)),
        RouteEndpoint.resource("resource-branch"),
    )


def _route_length(route: Route) -> float:
    return sum(
        math.hypot(second.x - first.x, second.y - first.y)
        for first, second in zip(route.points, route.points[1:])
    )


def test_ux_junction_001_route_attachment_creates_junction() -> None:
    controller = ProjectController(_branch_state())

    controller.execute(_branch_command())

    assert len(controller.state.junctions) == 1
    junction = controller.state.junctions[0]
    assert junction == Junction("junction-1", 0, 0)


def test_ux_junction_002_existing_route_is_split_into_two_segments() -> None:
    state = _branch_command().apply(_branch_state())

    split_routes = [route for route in state.routes if route.route_id.startswith("route-main")]

    assert [route.route_id for route in split_routes] == ["route-main", "route-main-split-1"]
    assert split_routes[0].points[-1] == Point2D(0, 0)
    assert split_routes[1].points[0] == Point2D(0, 0)


def test_ux_junction_003_all_three_routes_reference_same_junction() -> None:
    state = _branch_command().apply(_branch_state())
    reference = RouteEndpoint.junction("junction-1")

    assert sum(
        endpoint == reference
        for route in state.routes
        for endpoint in (route.start_endpoint, route.end_endpoint)
    ) == 3


def test_ux_junction_004_split_route_length_is_preserved() -> None:
    before = _branch_state().routes[0]
    after = _branch_command().apply(_branch_state())
    split_length = sum(_route_length(route) for route in after.routes if route.route_id.startswith("route-main"))

    assert math.isclose(split_length, _route_length(before), rel_tol=0.0, abs_tol=1e-9)


def test_ux_junction_005_split_preserves_type_and_width() -> None:
    before = _branch_state().routes[0]
    after = _branch_command().apply(_branch_state())
    split_routes = [route for route in after.routes if route.route_id.startswith("route-main")]

    assert all(route.route_type is before.route_type and route.width_hu == before.width_hu for route in split_routes)


def test_ux_junction_006_geometric_crossing_without_attachment_creates_no_junction() -> None:
    controller = ProjectController(_branch_state())
    controller.add_route(
        RouteType.SIDE,
        (Point2D(-3000, 1000), Point2D(3000, -1000)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.base(Faction.NF),
        route_id="route-crossing",
    )

    assert controller.state.junctions == ()


def test_ux_junction_007_invalid_split_leaves_state_unchanged() -> None:
    controller = ProjectController(_branch_state())
    before = controller.state

    with pytest.raises(StateValidationError):
        controller.execute(
            replace(
                _branch_command(),
                start_connection=RouteAttachment("route-main", Point2D(0, 1)),
            )
        )

    assert controller.state == before
    assert not controller.can_undo


def test_ux_junction_008_undo_restores_exact_original_state() -> None:
    controller = ProjectController(_branch_state())
    before = controller.state
    controller.execute(_branch_command())

    assert controller.undo() == before


def test_ux_junction_009_redo_restores_exact_same_new_state() -> None:
    controller = ProjectController(_branch_state())
    controller.execute(_branch_command())
    changed = controller.state
    controller.undo()

    assert controller.redo() == changed


def test_ux_junction_010_save_open_preserves_generated_topology(tmp_path) -> None:
    controller = ProjectController(_branch_state())
    controller.execute(_branch_command())
    path = tmp_path / "branched.json"

    controller.save(path)
    reopened = deserialize_project(path.read_text(encoding="utf-8"))

    assert reopened == controller.state
    assert serialize_project(reopened) == serialize_project(controller.state)


def test_ux_junction_011_orphan_junction_survives_load_without_cleanup(tmp_path) -> None:
    state = replace(_branch_state(), junctions=(Junction("orphan", 123, 456),))
    path = tmp_path / "orphan.json"
    path.write_text(serialize_project(state), encoding="utf-8")

    loaded = deserialize_project(path.read_text(encoding="utf-8"))

    assert loaded.junctions == (Junction("orphan", 123, 456),)


def test_ux_junction_012_move_junction_moves_all_attached_route_endpoints() -> None:
    controller = ProjectController(_branch_state())
    controller.execute(_branch_command())

    controller.move_junction("junction-1", 25, 50)

    reference = RouteEndpoint.junction("junction-1")
    attached_points = [
        route.points[0] if route.start_endpoint == reference else route.points[-1]
        for route in controller.state.routes
        if route.start_endpoint == reference or route.end_endpoint == reference
    ]
    assert attached_points == [Point2D(25, 50), Point2D(25, 50), Point2D(25, 50)]
    assert controller.state.junctions == (Junction("junction-1", 25, 50),)


def test_ux_junction_014_analyzer_uses_explicit_generated_topology() -> None:
    state = _branch_command().apply(_branch_state())

    result = analyze_layout(state)

    assert result.connectivity.base_connectivity
    assert result.connectivity.reachable_from_be == ("resource-branch",)
    assert result.connectivity.reachable_from_nf == ("resource-branch",)
