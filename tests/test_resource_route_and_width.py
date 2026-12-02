"""Tests for attached route movement on node moves and per-route width editing."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from core import (
    Base,
    Faction,
    History,
    MoveResource,
    Point2D,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    SetBase,
)
from ui.lane_geometry import evaluate_catmull_rom
from ui.main_window import MainWindow
from ui.map_editor import MapEditor
from ui.project_controller import ProjectController, new_project_state
from ui.tools import EditorTool, Selection


def _at(editor: MapEditor, x: float, y: float) -> QPoint:
    screen = editor.transform.world_to_screen(Point2D(x, y))
    return QPoint(round(screen.x), round(screen.y))


def test_move_resource_and_base_move_attached_straight_and_curved_routes_with_undo_redo() -> None:
    base_state = new_project_state(map_width_hu=16384, map_height_hu=12288)
    ctrl = ProjectController(base_state)
    ctrl.set_base(Faction.BE, -4000.0, 0.0)
    ctrl.set_base(Faction.NF, 4000.0, 0.0)
    ctrl.add_resource(0.0, 2000.0, "res-1")
    ctrl.add_resource(0.0, -2000.0, "res-2")

    # Straight route BE -> res-1
    ctrl.add_route(
        RouteType.MAIN,
        (Point2D(-4000.0, 0.0), Point2D(0.0, 2000.0)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.resource("res-1"),
        width_hu=1024.0,
        route_id="r-straight",
    )
    # Curved route with control_points res-1 -> NF
    controls = (Point2D(0.0, 2000.0), Point2D(2000.0, 2800.0), Point2D(4000.0, 0.0))
    ctrl.add_route(
        RouteType.SIDE,
        evaluate_catmull_rom(controls, step_hu=224.0),
        RouteEndpoint.resource("res-1"),
        RouteEndpoint.base(Faction.NF),
        width_hu=640.0,
        route_id="r-curved",
    )
    ctrl.update_route(
        Route(
            "r-curved",
            RouteType.SIDE,
            evaluate_catmull_rom(controls, step_hu=224.0),
            640.0,
            RouteEndpoint.resource("res-1"),
            RouteEndpoint.base(Faction.NF),
            controls,
        )
    )
    # Unattached route to res-2 must stay untouched when res-1 moves
    ctrl.add_route(
        RouteType.SIDE,
        (Point2D(-4000.0, 0.0), Point2D(0.0, -2000.0)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.resource("res-2"),
        width_hu=768.0,
        route_id="r-other",
    )

    before_move = ctrl.state
    after_res_move = ctrl.move_resource("res-1", 600.0, 2600.0)
    r_straight = ctrl.route("r-straight")
    r_curved = ctrl.route("r-curved")
    r_other = ctrl.route("r-other")
    assert r_straight.points[0] == Point2D(-4000.0, 0.0)
    assert r_straight.points[-1] == Point2D(600.0, 2600.0)
    assert r_curved.points[0] == Point2D(600.0, 2600.0)
    assert r_curved.control_points[0] == Point2D(600.0, 2600.0)
    assert r_curved.control_points[1] == Point2D(2000.0, 2800.0)
    assert r_curved.points[-1] == Point2D(4000.0, 0.0)
    assert len(r_curved.points) >= 5  # re-evaluated smooth curve
    assert r_other.points == (Point2D(-4000.0, 0.0), Point2D(0.0, -2000.0))

    assert ctrl.undo() == before_move
    assert ctrl.redo() == after_res_move

    # Moving BE base moves both r-straight start and r-other start atomically
    before_base_move = ctrl.state
    ctrl.set_base(Faction.BE, -4500.0, -500.0)
    assert ctrl.route("r-straight").points[0] == Point2D(-4500.0, -500.0)
    assert ctrl.route("r-other").points[0] == Point2D(-4500.0, -500.0)
    assert ctrl.route("r-straight").points[-1] == Point2D(600.0, 2600.0)
    assert ctrl.undo() == before_base_move


def test_map_editor_drag_resource_and_base_previews_attached_routes_live() -> None:
    app = QApplication.instance() or QApplication([])
    ctrl = ProjectController(new_project_state(map_width_hu=8192, map_height_hu=6144))
    ctrl.set_base(Faction.BE, -2500.0, 0.0)
    ctrl.set_base(Faction.NF, 2500.0, 0.0)
    ctrl.add_resource(0.0, 1500.0, "res-1")
    ctrl.add_route(
        RouteType.MAIN,
        (Point2D(-2500.0, 0.0), Point2D(0.0, 1500.0)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.resource("res-1"),
        width_hu=1024.0,
        route_id="be-to-res",
    )
    editor = MapEditor(ctrl)
    editor.resize(900, 650)
    editor.show()
    app.processEvents()
    try:
        editor.set_tool(EditorTool.SELECT)
        QTest.mousePress(editor, Qt.MouseButton.LeftButton, pos=_at(editor, 0.0, 1500.0))
        QTest.mouseMove(editor, _at(editor, 500.0, 2000.0))
        preview_pts = editor._effective_route_points("be-to-res", ctrl.route("be-to-res").points)
        assert preview_pts[0] == Point2D(-2500.0, 0.0)
        assert preview_pts[-1].x == pytest.approx(500.0, abs=40.0)
        assert preview_pts[-1].y == pytest.approx(2000.0, abs=40.0)
        QTest.mouseRelease(editor, Qt.MouseButton.LeftButton, pos=_at(editor, 500.0, 2000.0))
        committed = ctrl.route("be-to-res")
        assert committed.points[-1].x == pytest.approx(ctrl.draft_state.resources[0].x)
        assert committed.points[-1].y == pytest.approx(ctrl.draft_state.resources[0].y)

        # Now drag BE base
        QTest.mousePress(editor, Qt.MouseButton.LeftButton, pos=_at(editor, -2500.0, 0.0))
        QTest.mouseMove(editor, _at(editor, -2000.0, -400.0))
        base_preview = editor._effective_route_points("be-to-res", ctrl.route("be-to-res").points)
        assert base_preview[0].x == pytest.approx(-2000.0, abs=40.0)
        assert base_preview[0].y == pytest.approx(-400.0, abs=40.0)
        QTest.mouseRelease(editor, Qt.MouseButton.LeftButton, pos=_at(editor, -2000.0, -400.0))
        assert ctrl.route("be-to-res").points[0].x == pytest.approx(ctrl.draft_state.be_base.x)
        assert ctrl.route("be-to-res").points[0].y == pytest.approx(ctrl.draft_state.be_base.y)
    finally:
        editor.close()
        app.processEvents()


def test_per_route_width_editing_via_inspector_presets_slider_and_floating_bar() -> None:
    app = QApplication.instance() or QApplication([])
    ctrl = ProjectController(new_project_state(map_width_hu=12288, map_height_hu=8192))
    ctrl.set_base(Faction.BE, -4000.0, 0.0)
    ctrl.set_base(Faction.NF, 4000.0, 0.0)
    ctrl.add_resource(0.0, 1800.0, "res-1")
    ctrl.add_route(
        RouteType.MAIN,
        (Point2D(-4000.0, 0.0), Point2D(4000.0, 0.0)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.base(Faction.NF),
        width_hu=2048.0,
        route_id="main-1",
    )
    ctrl.add_route(
        RouteType.SIDE,
        (Point2D(-4000.0, 0.0), Point2D(0.0, 1800.0)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.resource("res-1"),
        width_hu=1024.0,
        route_id="side-1",
    )

    win = MainWindow(ctrl)
    win.resize(1200, 800)
    win.show()
    app.processEvents()
    try:
        # Select side-1 and set width via RouteInspector preset 512
        win.map_editor._set_selection(Selection.route("side-1"))
        app.processEvents()
        assert win.route_inspector.isVisible()
        assert win.map_editor.tool_options_bar.route_width_slider.isVisible()
        win.route_inspector.preset_buttons[512].click()
        assert ctrl.route("side-1").width_hu == pytest.approx(512.0)
        assert ctrl.route("main-1").width_hu == pytest.approx(2048.0)

        # Change main-1 via floating MapToolOptionsBar slider (step 48 -> 48 * 64 = 3072)
        win.map_editor._set_selection(Selection.route("main-1"))
        app.processEvents()
        win.map_editor.tool_options_bar.route_width_slider.setValue(48)
        assert ctrl.route("main-1").width_hu == pytest.approx(3072.0)
        assert ctrl.route("side-1").width_hu == pytest.approx(512.0)
        assert win.route_inspector.width_edit.text() == "3072"

        # Preview & paint smoke in both Layout and Terrain modes
        win.map_editor.set_route_width_preview("main-1", 2560.0)
        pix = win.map_editor.grab()
        assert not pix.isNull()
        win.map_editor.set_route_width_preview(None, None)

        ctrl.undo()
        assert ctrl.route("main-1").width_hu == pytest.approx(2048.0)
        ctrl.undo()
        assert ctrl.route("side-1").width_hu == pytest.approx(1024.0)
    finally:
        win._notifier.shutdown()
        win.hide()
        win.deleteLater()
        app.processEvents()
