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


def test_ux_junction_015_update_junction_height_radius_variation_and_undo_redo() -> None:
    from core import UpdateJunction

    controller = ProjectController(_branch_state())
    controller.execute(_branch_command())
    before = controller.state

    controller.update_junction("junction-1", base_height=-192.0, radius=960.0, height_variation=32.0)
    j = controller.junction("junction-1")
    assert j.base_height == pytest.approx(-192.0)
    assert j.radius == pytest.approx(960.0)
    assert j.height_variation == pytest.approx(32.0)

    controller.update_junction("junction-1", clear_radius=True)
    assert controller.junction("junction-1").radius is None
    assert controller.junction("junction-1").base_height == pytest.approx(-192.0)

    controller.undo()
    assert controller.junction("junction-1").radius == pytest.approx(960.0)
    controller.undo()
    assert controller.state == before
    controller.redo()
    assert controller.junction("junction-1").base_height == pytest.approx(-192.0)

    with pytest.raises(StateValidationError):
        UpdateJunction("junction-1", radius=0.0).apply(controller.state)
    with pytest.raises(StateValidationError):
        UpdateJunction("junction-1", height_variation=-4.0).apply(controller.state)


def test_ux_junction_016_split_route_preserves_height_variation() -> None:
    state = _branch_state()
    main = replace(state.routes[0], height_variation=42.0)
    state = replace(state, routes=(main,))

    after = _branch_command().apply(state)
    split_routes = [route for route in after.routes if route.route_id.startswith("route-main")]
    assert len(split_routes) == 2
    assert all(route.height_variation == pytest.approx(42.0) for route in split_routes)


def test_ux_junction_017_ramp_feasibility_warning_for_extreme_node_heights() -> None:
    from core import ensure_valid, validate_project_warnings, validate_ramp_feasibility

    # Short 500 HU route climbing 600 HU -> ~50.2 deg > 30 deg limit -> non-blocking warning
    steep_state = replace(
        _branch_state(),
        junctions=(Junction("j-high", -2500.0, 0.0, base_height=600.0),),
        routes=(
            Route(
                "r-steep",
                RouteType.SIDE,
                (Point2D(-3000.0, 0.0), Point2D(-2500.0, 0.0)),
                384.0,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.junction("j-high"),
            ),
        ),
    )
    ensure_valid(steep_state)
    warnings = validate_project_warnings(steep_state)
    assert len(warnings) == 1
    assert warnings[0].code == "infeasible_ramp_grade"
    assert warnings[0].severity == "warning"
    assert "r-steep" in warnings[0].message

    # Gentle 3000 HU route climbing 256 HU -> ~4.9 deg -> no warning
    gentle_state = replace(
        _branch_state(),
        junctions=(Junction("j-gentle", 0.0, 0.0, base_height=256.0),),
        routes=(
            Route(
                "r-gentle",
                RouteType.MAIN,
                (Point2D(-3000.0, 0.0), Point2D(0.0, 0.0)),
                1024.0,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.junction("j-gentle"),
            ),
        ),
    )
    assert validate_ramp_feasibility(gentle_state) == ()
