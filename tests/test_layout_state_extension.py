from __future__ import annotations

import json
from dataclasses import replace

from core import (
    Base,
    CURRENT_SCHEMA_VERSION,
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
    deserialize_project,
    project_to_dict,
    serialize_project,
    validate_project_state,
)


def topology_state() -> ProjectState:
    return ProjectState(
        map_name="topology_fixture",
        map_width_hu=1000,
        map_height_hu=1000,
        be_base=Base(Faction.BE, 0, 0),
        nf_base=Base(Faction.NF, 100, 0),
        resources=(Resource("r1", 50, 0),),
        junctions=(Junction("j1", 50, 0),),
        routes=(
            Route(
                "route-1",
                RouteType.MAIN,
                (Point2D(0, 0), Point2D(50, 0)),
                100,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.junction("j1"),
            ),
            Route(
                "route-2",
                RouteType.MAIN,
                (Point2D(50, 0), Point2D(100, 0)),
                100,
                RouteEndpoint.junction("j1"),
                RouteEndpoint.base(Faction.NF),
            ),
        ),
        terrain_settings=TerrainSettings(
            style=TerrainStyle.FLAT,
            terrain_height_hu=0,
            wall_shape=WallShape.GENTLE,
            variation=TerrainVariation.SMOOTH,
            default_route_width_hu=100,
        ),
    )


def test_explicit_topology_roundtrips_in_schema_three() -> None:
    state = topology_state()

    assert CURRENT_SCHEMA_VERSION == 3
    assert deserialize_project(serialize_project(state)) == state
    payload = project_to_dict(state)
    assert payload["schema_version"] == 3
    assert payload["junctions"] == [{"id": "j1", "x": 50, "y": 0}]
    assert payload["routes"][0]["start_endpoint"] == {"kind": "BASE", "id": "BE"}


def test_schema_one_migrates_without_inventing_connections() -> None:
    payload = project_to_dict(topology_state())
    payload["schema_version"] = 1
    payload.pop("junctions")
    for route in payload["routes"]:
        route.pop("start_endpoint")
        route.pop("end_endpoint")

    migrated = deserialize_project(json.dumps(payload))

    assert migrated.schema_version == CURRENT_SCHEMA_VERSION
    assert migrated.junctions == ()
    assert all(route.start_endpoint is None and route.end_endpoint is None for route in migrated.routes)
    assert validate_project_state(migrated) == ()


def test_schema_two_migrates_heightmap_extension_without_inventing_data() -> None:
    payload = project_to_dict(topology_state())
    payload["schema_version"] = 2
    payload["terrain_settings"].pop("heightmap_path")
    payload["terrain_settings"].pop("heightmap_min_hu")
    payload["terrain_settings"].pop("heightmap_max_hu")

    migrated = deserialize_project(json.dumps(payload))

    assert migrated.schema_version == CURRENT_SCHEMA_VERSION
    assert migrated.terrain_settings.heightmap_path is None
    assert migrated.terrain_settings.heightmap_min_hu is None
    assert migrated.terrain_settings.heightmap_max_hu is None
    assert migrated.junctions == topology_state().junctions


def test_partial_and_free_endpoint_references_are_valid_and_roundtrip() -> None:
    state = topology_state()
    route = state.routes[0]
    half_free = replace(state, routes=(replace(route, end_endpoint=None), state.routes[1]))
    fully_free = replace(state, routes=(replace(route, start_endpoint=None, end_endpoint=None), state.routes[1]))

    assert validate_project_state(half_free) == ()
    assert validate_project_state(fully_free) == ()
    assert deserialize_project(serialize_project(half_free)) == half_free
    assert deserialize_project(serialize_project(fully_free)) == fully_free
