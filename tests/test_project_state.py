from __future__ import annotations

import math

from core import (
    Base,
    Faction,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteType,
    StateValidationError,
    TerrainSettings,
    TerrainStyle,
    TerrainVariation,
    WallShape,
    validate_project_state,
)
from tests.fixtures.project import phase1_project


def test_phase1_fixture_is_a_valid_explicit_state() -> None:
    state = phase1_project()

    assert validate_project_state(state) == ()
    assert state.be_base == Base(Faction.BE, -3000, 0)
    assert state.nf_base == Base(Faction.NF, 3000, 0)
    assert [resource.resource_id for resource in state.resources] == [
        "resource-1",
        "resource-2",
        "resource-3",
        "resource-4",
    ]
    assert [route.route_type for route in state.routes] == [RouteType.MAIN, RouteType.SIDE, RouteType.SIDE]


def test_world_space_points_are_ordered_and_free_form() -> None:
    route = phase1_project().routes[0]

    assert route.points == (
        Point2D(-3000, 0),
        Point2D(-1000, 100),
        Point2D(0, 0),
        Point2D(3000, 0),
    )


def test_invalid_coordinate_is_structured_and_not_repaired() -> None:
    state = ProjectState(
        map_name="invalid",
        map_width_hu=1000,
        map_height_hu=1000,
        be_base=Base(Faction.BE, math.nan, 0),
        terrain_settings=TerrainSettings(
            style=TerrainStyle.FLAT,
            terrain_height_hu=0,
            wall_shape=WallShape.GENTLE,
            variation=TerrainVariation.SMOOTH,
            default_route_width_hu=1,
        ),
    )

    issues = validate_project_state(state)

    assert any(issue.code == "non_finite_coordinate" for issue in issues)
    assert math.isnan(state.be_base.x)


def test_invalid_state_can_be_reported_without_mutation() -> None:
    invalid_route = Route("bad", RouteType.MAIN, (Point2D(0, 0),), 100)
    state = ProjectState(
        map_name="invalid-route",
        map_width_hu=1000,
        map_height_hu=1000,
        routes=(invalid_route,),
    )

    try:
        from core import ensure_valid

        ensure_valid(state)
    except StateValidationError as error:
        assert any(issue.code == "too_few_points" for issue in error.issues)
    else:
        raise AssertionError("invalid state was accepted")

    assert state.routes == (invalid_route,)
