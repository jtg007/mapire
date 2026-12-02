from __future__ import annotations

from dataclasses import replace

import pytest

from core import (
    Faction,
    Point2D,
    RouteEndpoint,
    RouteType,
    StateValidationError,
)
from tests.fixtures.project import phase1_project
from ui import ProjectController, Selection, SelectionKind


def test_ui_001_add_resource_changes_project_state() -> None:
    controller = ProjectController(phase1_project())

    resource = controller.add_resource(2000, 300, "resource-ui")

    assert resource in controller.state.resources
    assert controller.state.resources[-1].id == "resource-ui"


def test_ui_002_move_resource_preserves_stable_id() -> None:
    controller = ProjectController(phase1_project())

    controller.move_resource("resource-1", -1200, -500)

    assert controller.state.resources[0].id == "resource-1"
    assert (controller.state.resources[0].x, controller.state.resources[0].y) == (-1200, -500)


def test_ui_003_delete_resource_removes_exact_target() -> None:
    controller = ProjectController(phase1_project())

    controller.delete_selection(Selection.resource("resource-2"))

    assert [resource.id for resource in controller.state.resources] == [
        "resource-1",
        "resource-3",
        "resource-4",
    ]


def test_ui_004_set_be_replaces_without_duplicate() -> None:
    controller = ProjectController(phase1_project())

    controller.set_base(Faction.BE, -3100, -100)

    assert controller.state.be_base is not None
    assert len([base for base in controller.state.bases if base.faction is Faction.BE]) == 1


def test_ui_005_set_nf_replaces_without_duplicate() -> None:
    controller = ProjectController(phase1_project())

    controller.set_base(Faction.NF, 3100, 100)

    assert controller.state.nf_base is not None
    assert len([base for base in controller.state.bases if base.faction is Faction.NF]) == 1


def test_ui_006_route_creation_uses_explicit_endpoint_references() -> None:
    controller = ProjectController(phase1_project())

    route = controller.add_route(
        RouteType.MAIN,
        (Point2D(-3000, 0), Point2D(0, 500), Point2D(3000, 0)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.base(Faction.NF),
        route_id="route-explicit",
    )

    assert route.start_endpoint == RouteEndpoint.base(Faction.BE)
    assert route.end_endpoint == RouteEndpoint.base(Faction.NF)


def test_ui_007_visual_crossing_does_not_create_junction() -> None:
    controller = ProjectController(replace(phase1_project(), routes=(), junctions=()))

    controller.add_route(
        RouteType.MAIN,
        (Point2D(-3000, -1000), Point2D(3000, 1000)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.base(Faction.NF),
        route_id="route-a",
    )
    controller.add_route(
        RouteType.SIDE,
        (Point2D(-3000, 1000), Point2D(3000, -1000)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.base(Faction.NF),
        route_id="route-b",
    )

    assert controller.state.junctions == ()


def test_ui_008_move_junction_is_atomic_and_preserves_id() -> None:
    controller = ProjectController(phase1_project())
    junction = controller.add_junction(0, 0, "junction-ui")
    before = controller.state

    controller.move_junction(junction.id, 250, 400)

    assert controller.state != before
    moved = next(item for item in controller.state.junctions if item.id == "junction-ui")
    assert moved == replace(junction, x=250, y=400)
    assert controller.can_undo


def test_ui_009_junction_delete_policy_rejects_in_use_junction() -> None:
    controller = ProjectController(phase1_project())
    controller.add_junction(0, 0, "junction-ui")
    controller.add_route(
        RouteType.MAIN,
        (Point2D(-3000, 0), Point2D(0, 0)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.junction("junction-ui"),
        route_id="route-uses-junction",
    )
    before = controller.state

    with pytest.raises(StateValidationError) as error:
        controller.remove_junction("junction-ui")

    assert any(issue.code == "junction_in_use" for issue in error.value.issues)
    assert controller.state == before


def test_unreferenced_junction_can_be_deleted() -> None:
    controller = ProjectController(phase1_project())
    controller.add_junction(0, 0, "junction-ui")

    controller.remove_junction("junction-ui")

    assert all(junction.id != "junction-ui" for junction in controller.state.junctions)


def test_ui_010_undo_redo_uses_core_history() -> None:
    controller = ProjectController(phase1_project())
    initial = controller.state
    controller.add_resource(2000, 300, "resource-ui")
    changed = controller.state

    assert controller.undo() == initial
    assert controller.redo() == changed


def test_ui_011_save_open_roundtrip_uses_core_serialization(tmp_path) -> None:
    controller = ProjectController(phase1_project())
    controller.add_resource(2000, 300, "resource-ui")
    path = tmp_path / "layout.json"

    controller.save(path)
    reopened = ProjectController(phase1_project())
    reopened.open(path)

    assert reopened.state == controller.state


def test_ui_012_open_sets_dirty_false(tmp_path) -> None:
    controller = ProjectController(phase1_project())
    path = tmp_path / "layout.json"
    controller.save(path)
    controller.add_resource(2000, 300, "resource-ui")
    assert controller.dirty

    controller.open(path)

    assert not controller.dirty


def test_ui_013_state_change_sets_dirty_true() -> None:
    controller = ProjectController(phase1_project())

    controller.add_resource(2000, 300, "resource-ui")

    assert controller.dirty


def test_ui_014_analysis_refreshes_after_state_change() -> None:
    controller = ProjectController(phase1_project())
    assert not controller.analysis.connectivity.base_connectivity

    controller.add_route(
        RouteType.MAIN,
        (Point2D(-3000, 0), Point2D(3000, 0)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.base(Faction.NF),
        route_id="route-connects-bases",
    )

    assert controller.analysis.connectivity.base_connectivity
