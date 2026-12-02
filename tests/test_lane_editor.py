"""Mouse workflows for sketching and reshaping the map's actual route geometry."""

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from core import Faction, GridSampling, Point2D, RouteEndpoint, RouteType, generate_terrain, load_project
from ui.map_editor import MapEditor
from ui.project_controller import ProjectController, new_project_state
from ui.tools import EditorTool, Selection


@pytest.fixture
def layout():
    app = QApplication.instance() or QApplication([])
    controller = ProjectController(new_project_state(map_width_hu=8192, map_height_hu=6144))
    controller.set_base(Faction.BE, -3000, 0)
    controller.set_base(Faction.NF, 3000, 0)
    editor = MapEditor(controller)
    editor.resize(960, 680)
    editor.show()
    app.processEvents()
    yield controller, editor
    editor.close()
    app.processEvents()


def _at(editor, x, y):
    screen = editor.transform.world_to_screen(Point2D(x, y))
    return QPoint(round(screen.x), round(screen.y))


def _drag(editor, coordinates):
    start, *rest = coordinates
    QTest.mousePress(editor, Qt.MouseButton.LeftButton, pos=_at(editor, *start))
    for x, y in rest:
        QTest.mouseMove(editor, _at(editor, x, y))


def _release(editor, x, y):
    QTest.mouseRelease(editor, Qt.MouseButton.LeftButton, pos=_at(editor, x, y))


def _add_trunk(controller):
    return controller.add_route(
        RouteType.MAIN, (Point2D(-3000, 0), Point2D(3000, 0)),
        RouteEndpoint.base(Faction.BE), RouteEndpoint.base(Faction.NF),
        width_hu=640, route_id="trunk",
    )


def test_freehand_snaps_preview_to_branch_and_undoes_junction_in_one_step(layout):
    controller, editor = layout
    controller.add_resource(0, 2100, "resource")
    _add_trunk(controller)
    before = controller.state
    editor.set_tool(EditorTool.SIDE_ROUTE)
    _drag(editor, [(0, 2100), (-600, 1700), (-750, 1100), (-500, 600), (0, 40)])
    preview = editor._stroke.preview
    assert len(preview) > 3
    assert preview[0] == Point2D(0, 2100)
    assert preview[-1].y == pytest.approx(0)
    assert controller.state is before
    _release(editor, 0, 40)

    after = controller.state
    (junction,) = after.junctions
    added = controller.route("route-1")
    assert added.route_type is RouteType.SIDE
    assert added.start_endpoint == RouteEndpoint.resource("resource")
    assert added.end_endpoint == RouteEndpoint.junction(junction.junction_id)
    assert added.points[:-1] == preview[:-1]
    assert added.points[-1] == Point2D(junction.x, junction.y)
    assert len(after.routes) == 3
    assert controller.undo() is before
    assert controller.redo() is after


def test_sketch_can_continue_after_release_and_backspace_removes_a_whole_stroke(layout):
    controller, editor = layout
    editor.set_tool(EditorTool.MAIN_ROUTE)
    _drag(editor, [(-3000, 0), (-2400, 900), (-1200, 1200), (0, 1000)])
    _release(editor, 0, 1000)
    assert len(editor._route_points) > 2 and not controller.state.routes
    QTest.keyClick(editor, Qt.Key.Key_Backspace)
    assert editor._route_points == [Point2D(-3000, 0)]

    _drag(editor, [(-3000, 0), (-2000, -1000), (-500, -1200), (800, -1100)])
    _release(editor, 800, -1100)
    QTest.mouseClick(editor, Qt.MouseButton.LeftButton, pos=_at(editor, 3000, 0))
    (route,) = controller.state.routes
    assert route.start_endpoint == RouteEndpoint.base(Faction.BE)
    assert route.end_endpoint == RouteEndpoint.base(Faction.NF)
    assert min(point.y for point in route.points) < -1000


def test_curve_preview_pins_route_and_redo_preserves_draft_after_generation(layout, tmp_path):
    controller, editor = layout
    before = _add_trunk(controller)
    controller.add_resource(0, 100, "near-lane")
    terrain = generate_terrain(controller.generation_state, sampling=GridSampling(17, 15))
    controller.commit_terrain_workflow(controller.generation_state, terrain)
    editor.refresh()
    editor.set_tool(EditorTool.CURVE_ROUTE)
    _drag(editor, [(0, 0), (250, 1300)])
    preview = editor._bend.points
    assert editor.selection is None  # The route inspector must not resize the canvas mid-drag.
    assert controller.route("trunk") == before
    assert max(point.y for point in preview) == pytest.approx(1300, abs=20)
    _release(editor, 250, 1300)

    after = controller.route("trunk")
    assert editor.selection == Selection.route("trunk")
    assert after.points == preview
    assert (after.points[0], after.points[-1]) == before.points
    assert (after.start_endpoint, after.end_endpoint, after.width_hu) == (before.start_endpoint, before.end_endpoint, 640)
    assert controller.terrain_generation_pending
    controller.undo()
    assert controller.route("trunk") == before and not controller.terrain_generation_pending
    assert controller.can_redo
    controller.redo()
    assert controller.route("trunk") == after and controller.terrain_generation_pending
    path = tmp_path / "curved.project.json"
    controller.save(path)
    reopened = load_project(path)
    assert reopened.routes == (after,) and reopened.terrain_result is None


def test_escape_cancels_bend_and_freehand_without_committing(layout):
    controller, editor = layout
    _add_trunk(controller)
    state = controller.state
    editor.set_tool(EditorTool.CURVE_ROUTE)
    _drag(editor, [(0, 0), (0, 1100)])
    QTest.keyClick(editor, Qt.Key.Key_Escape)
    _release(editor, 0, 1100)
    assert controller.state is state

    editor.set_tool(EditorTool.SIDE_ROUTE)
    _drag(editor, [(-3000, 0), (-1600, 1500), (1300, 1500)])
    QTest.keyClick(editor, Qt.Key.Key_Escape)
    _release(editor, 3000, 0)
    assert controller.state is state


def test_dense_route_shows_sparse_handles_and_simplify_cleans_it(layout):
    import math

    controller, editor = layout
    dense = tuple(
        Point2D(-3000.0 + i * (6000.0 / 59.0), math.sin(i / 59.0 * 2.0 * math.pi) * 900.0)
        for i in range(60)
    )
    controller.add_route(
        RouteType.MAIN,
        dense,
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.base(Faction.NF),
        width_hu=640.0,
        route_id="dense-lane",
    )
    editor._set_selection(Selection.route("dense-lane"))
    handles = editor._route_control_points(controller.route("dense-lane"))
    assert len(handles) <= 10  # never 60 raw dots
    assert editor.tool_options_bar.route_container.isVisible()
    assert editor.tool_options_bar.simplify_route_button.isEnabled()

    editor.tool_options_bar.simplify_route_button.click()
    cleaned = controller.route("dense-lane")
    assert cleaned.control_points is not None
    assert len(cleaned.control_points) <= 10
    assert cleaned.points[0] == dense[0] and cleaned.points[-1] == dense[-1]
    controller.undo()
    assert controller.route("dense-lane").points == dense


def test_midpoint_plus_handle_inserts_and_curves_in_one_drag(layout, tmp_path):
    controller, editor = layout
    _add_trunk(controller)
    editor._set_selection(Selection.route("trunk"))

    # Drag the '+' midpoint handle at (0, 0) north to (0, 1200) in one gesture.
    _drag(editor, [(0, 0), (0, 1200)])
    _release(editor, 0, 1200)

    curved = controller.route("trunk")
    assert curved.control_points is not None
    assert len(curved.control_points) == 3
    assert curved.control_points[1].y == pytest.approx(1200, abs=30)
    assert len(curved.points) > 3
    assert max(p.y for p in curved.points) == pytest.approx(1200, abs=30)
    assert curved.points[0] == Point2D(-3000, 0) and curved.points[-1] == Point2D(3000, 0)

    # Control points persist cleanly through save/load and undo.
    path = tmp_path / "spline_handles.project.json"
    controller.save(path)
    reopened = load_project(path)
    assert reopened.routes[0].control_points == curved.control_points
    controller.undo()
    assert controller.route("trunk").control_points is None
    assert controller.route("trunk").points == (Point2D(-3000, 0), Point2D(3000, 0))


def test_select_mode_line_bend_and_bracket_radius_and_repeated_bends_stay_compact(layout):
    controller, editor = layout
    _add_trunk(controller)
    editor._set_selection(Selection.route("trunk"))
    before_radius = editor.tool_options_bar.bend_radius_hu
    editor._nudge_brush(1)
    assert editor.tool_options_bar.bend_radius_hu > before_radius

    # Grab off-center on the already-selected connected route (away from the midpoint '+' handle)
    # and drag diagonally in Select mode to bend smoothly without switching tools.
    _drag(editor, [(-1200, 0), (-1000, 900)])
    _release(editor, -1000, 900)
    after = controller.route("trunk")
    assert max(p.y for p in after.points) == pytest.approx(900, abs=30)
    assert after.points[0] == Point2D(-3000, 0) and after.points[-1] == Point2D(3000, 0)

    # Repeated bends with CURVE_ROUTE never explode vertex count.
    editor.set_tool(EditorTool.CURVE_ROUTE)
    for dy in (400, -300, 500, -200):
        _drag(editor, [(0, 0), (120, dy)])
        _release(editor, 120, dy)
    final_route = controller.route("trunk")
    assert len(final_route.points) <= 45
    assert len(editor._route_control_points(final_route)) <= 10


def test_clicking_lane_or_handle_with_jitter_does_not_move_or_bend_it(layout):
    controller, editor = layout
    _add_trunk(controller)
    original_points = controller.route("trunk").points
    assert editor.selection is None

    # 1) Clicking an unselected lane with a noticeable mouse slip only selects it; never moves it.
    start_screen = editor.transform.world_to_screen(Point2D(-1200, 0))
    slipped_world = editor.transform.screen_to_world(type(start_screen)(start_screen.x + 20.0, start_screen.y + 20.0))
    _drag(editor, [(-1200, 0), (slipped_world.x, slipped_world.y)])
    _release(editor, slipped_world.x, slipped_world.y)
    assert editor.selection == Selection.route("trunk")
    assert controller.route("trunk").points == original_points

    # 2) Clicking an already-selected lane with < 14 px jitter does not bend it.
    jitter_world = editor.transform.screen_to_world(type(start_screen)(start_screen.x + 8.0, start_screen.y + 8.0))
    _drag(editor, [(-1200, 0), (jitter_world.x, jitter_world.y)])
    _release(editor, jitter_world.x, jitter_world.y)
    assert controller.route("trunk").points == original_points
