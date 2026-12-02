from __future__ import annotations

from dataclasses import replace

import pytest

from core import (
    AddResource,
    AddRoute,
    Base,
    Faction,
    History,
    MoveResource,
    Point2D,
    Resource,
    Route,
    RouteType,
    SetBase,
    StateValidationError,
    UpdateRoute,
)
from tests.fixtures.project import phase1_project


def test_state_001_add_resource_undo_redo() -> None:
    initial = phase1_project()
    history = History(initial)
    resource = Resource("resource-5", 2000, 300)

    after_add = history.execute(AddResource(resource))
    assert after_add.resources == initial.resources + (resource,)

    assert history.undo() == initial
    assert history.redo() == after_add


def test_invalid_route_command_is_atomic() -> None:
    initial = phase1_project()
    history = History(initial)
    invalid = Route("route-invalid", RouteType.MAIN, (Point2D(0, 0), Point2D(0, 0)), 200)

    with pytest.raises(StateValidationError) as error:
        history.execute(AddRoute(invalid))

    assert any(issue.code == "degenerate_segment" for issue in error.value.issues)
    assert history.state == initial
    assert not history.can_undo
    assert not history.can_redo


def test_undo_then_new_command_discards_redo_branch() -> None:
    initial = phase1_project()
    history = History(initial)
    first = Resource("resource-5", 2000, 300)
    second = Resource("resource-6", 2200, 300)

    after_first = history.execute(AddResource(first))
    history.undo()
    after_second = history.execute(AddResource(second))

    assert history.state == after_second
    assert not history.can_redo
    assert history.redo() == after_second
    assert history.undo() == initial
    assert after_first != after_second


def test_commands_cover_base_resource_and_route_updates() -> None:
    initial = phase1_project()
    history = History(initial)

    moved_resource = history.execute(MoveResource("resource-1", -1200, -500))
    assert moved_resource.resources[0] == Resource("resource-1", -1200, -500)

    moved_base = history.execute(SetBase(Base(Faction.BE, -3100, -100)))
    assert moved_base.be_base == Base(Faction.BE, -3100, -100)

    updated_route = replace(moved_base.routes[0], width_hu=640)
    updated = history.execute(UpdateRoute(updated_route))
    assert updated.routes[0] == updated_route
