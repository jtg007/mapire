"""Tests for interactive 2D overlays, map tools, symmetry, 3D camera/meshes, and 3D viewport (D-146)."""

from __future__ import annotations

from dataclasses import replace
import os

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from core import (
    Base,
    BorderStyle,
    BuildPlot,
    Faction,
    GridSampling,
    HeightField,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    SculptKind,
    TerrainSettings,
    TerrainStyle,
    WallShape,
    deserialize_project,
    ensure_valid,
    generate_terrain,
    load_project,
    serialize_project,
)
from source import build_empires_starter_document, resolve_gui_export_settings
from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE
from source.skybox_assets import gui_starter_profile
from tests.test_canyon_shaping import EXAMPLE
from ui.camera_3d import OrbitFlyCamera, intersect_heightfield
from ui.main_window import MainWindow
from ui.map_editor import MapEditor
from ui.map_layers import (
    MapOverlayFlags,
    SymmetryMode,
    contour_overlay_rgba,
    measure_line_of_sight,
    probe_terrain_at,
    slope_overlay_rgba,
    snap_point,
    symmetric_point,
    symmetric_yaw,
)
from ui.map_overlay import ControlsGuideDialog, VIEW_3D, VIEW_TERRAIN
from ui.mesh_3d import (
    build_brush_ring_mesh,
    build_gameplay_markers_mesh,
    build_horizon_mesh,
    build_polyline_ribbon_mesh,
    build_props_mesh,
    build_routes_mesh,
    build_sightline_beam_mesh,
    build_terrain_mesh,
)
from ui.project_controller import ProjectController
from ui.tools import EditorTool, Selection


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _canyon_state_and_terrain():
    state = load_project(EXAMPLE)
    terrain = generate_terrain(state, sampling=GridSampling(65, 49))
    return replace(state, terrain_result=terrain), terrain


# ------------------------------------------------------------------ 2D overlays, probes, ruler, symmetry


def test_overlays_and_probe_on_canyon():
    _state, terrain = _canyon_state_and_terrain()
    hf = terrain.heightfield
    contours = contour_overlay_rgba(hf)
    slopes = slope_overlay_rgba(hf)
    assert contours.shape == (hf.grid_height, hf.grid_width, 4)
    assert slopes.shape == (hf.grid_height, hf.grid_width, 4)
    assert contours[..., 3].max() > 0
    assert slopes[..., 3].max() > 0

    probe = probe_terrain_at(terrain, 0.0, 0.0)
    assert probe is not None
    assert probe.slope_degrees >= 0.0
    assert probe_terrain_at(terrain, hf.world_width_hu, 0.0) is None


def test_sightline_ruler_detects_clear_and_blocked():
    # Flat field with a tall ridge in the middle (x = 0)
    vals = np.zeros((33, 33), dtype=np.float64)
    vals[:, 15:18] = 600.0
    hf = HeightField(values=vals, world_width_hu=8192.0, world_height_hu=8192.0)

    blocked = measure_line_of_sight(hf, Point2D(-2500.0, 0.0), Point2D(2500.0, 0.0))
    assert blocked.distance_hu == pytest.approx(5000.0)
    assert blocked.clear_sightline is False
    assert blocked.obstruction is not None
    assert abs(blocked.obstruction.x) < 1000.0
    assert blocked.max_slope_degrees > 20.0

    clear = measure_line_of_sight(hf, Point2D(-3000.0, -2000.0), Point2D(-3000.0, 2000.0))
    assert clear.clear_sightline is True
    assert clear.obstruction is None
    assert clear.max_slope_degrees == pytest.approx(0.0)


def test_symmetry_modes():
    p = Point2D(1200.0, -400.0)
    assert symmetric_point(p, SymmetryMode.OFF) is None
    assert symmetric_point(p, SymmetryMode.POINT_180) == Point2D(-1200.0, 400.0)
    assert symmetric_point(p, SymmetryMode.MIRROR_X) == Point2D(-1200.0, -400.0)
    assert symmetric_point(p, SymmetryMode.MIRROR_Y) == Point2D(1200.0, 400.0)


# ------------------------------------------------------------------ 3D camera & mesh builders


def test_camera_orbit_pan_zoom_fly_and_ray_pick():
    vals = np.full((33, 33), 200.0, dtype=np.float64)
    hf = HeightField(values=vals, world_width_hu=8192.0, world_height_hu=8192.0)
    cam = OrbitFlyCamera()
    cam.preset_overview(hf.world_width_hu, hf.world_height_hu, 200.0)
    mvp = cam.mvp_matrix(16.0 / 9.0)
    assert mvp.shape == (4, 4) and np.isfinite(mvp).all()

    # Center screen ray should hit near the camera target (0, 0, 200)
    origin, direction = cam.ray_from_screen(400.0, 300.0, 800.0, 600.0)
    hit = intersect_heightfield(hf, origin, direction)
    assert hit is not None
    pt, z = hit
    assert abs(pt.x) < 20.0 and abs(pt.y) < 20.0 and abs(z - 200.0) < 1.0

    # Orbit, zoom, pan, fly, ground eye all keep finite camera state
    old_dist = cam.distance_hu
    cam.zoom(2.0)
    assert cam.distance_hu < old_dist
    cam.orbit(30.0, -10.0)
    cam.pan(25.0, 15.0, 600.0)
    cam.fly(100.0, 50.0, 20.0)
    cam.preset_ground_eye(0.0, 0.0, 200.0, eye_height_hu=96.0)
    assert cam.eye()[2] == pytest.approx(296.0, abs=1.0)


def test_3d_mesh_builders_match_heightfield_and_layers():
    state, terrain = _canyon_state_and_terrain()
    hf = terrain.heightfield
    mesh = build_terrain_mesh(hf)
    assert mesh.vertex_count == hf.grid_width * hf.grid_height
    assert mesh.index_count == (hf.grid_width - 1) * (hf.grid_height - 1) * 6
    assert (mesh.vertices[:, 5] > 0.0).all()  # normals face +Z
    assert np.isfinite(mesh.vertices).all()

    profile = gui_starter_profile(state)
    props = build_props_mesh(state, hf, profile)
    markers = build_gameplay_markers_mesh(state, hf)
    routes = build_routes_mesh(state, hf)
    horizon_rock = build_horizon_mesh(state, hf)
    horizon_wall = build_horizon_mesh(replace(state, border_style=BorderStyle.FORTIFIED_WALL), hf)
    assert props.vertex_count > 0
    assert markers.vertex_count > 0
    assert routes.vertex_count > 0
    assert horizon_rock.vertex_count > 0
    assert horizon_wall.vertex_count > 0


# ------------------------------------------------------------------ Interactive UI workflows


def _screen_qpoint(editor: MapEditor, x_hu: float, y_hu: float) -> QPoint:
    sc = editor.transform.world_to_screen(Point2D(x_hu, y_hu))
    return QPoint(int(round(sc.x)), int(round(sc.y)))


def test_interactive_build_plots_and_symmetry_undo(app):
    state = ensure_valid(
        ProjectState(
            map_name="sym_test",
            map_width_hu=16384.0,
            map_height_hu=12288.0,
            seed=1,
            be_base=Base(Faction.BE, -6000.0, 0.0),
            nf_base=Base(Faction.NF, 6000.0, 0.0),
            terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
        )
    )
    controller = ProjectController(state)
    editor = MapEditor(controller)
    editor.resize(900, 680)
    editor.show()
    app.processEvents()

    editor.set_symmetry_mode(SymmetryMode.POINT_180)
    editor.set_tool(EditorTool.RESOURCE)
    QTest.mouseClick(editor, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, _screen_qpoint(editor, -2500.0, 2000.0))
    assert len(controller.draft_state.resources) == 2
    controller.undo()
    assert len(controller.draft_state.resources) == 0

    editor.set_tool(EditorTool.BUILD_PLOT)
    QTest.mouseClick(editor, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, _screen_qpoint(editor, -3000.0, -1500.0))
    assert len(controller.draft_state.build_plots) == 2
    factions = {p.faction for p in controller.draft_state.build_plots}
    assert factions == {Faction.BE, Faction.NF}
    controller.undo()
    assert len(controller.draft_state.build_plots) == 0
    editor.close()


def test_interactive_sculpt_updates_live_and_matches_export(app):
    state = ensure_valid(
        ProjectState(
            map_name="live_sculpt",
            map_width_hu=8192.0,
            map_height_hu=8192.0,
            seed=7,
            terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
        )
    )
    terrain = generate_terrain(state, sampling=GridSampling(65, 65))
    controller = ProjectController(replace(state, terrain_result=terrain))
    editor = MapEditor(controller)
    editor.resize(800, 640)
    editor.show()
    app.processEvents()

    editor.set_tool(EditorTool.SCULPT)
    editor.tool_options_bar._set_sculpt_kind(SculptKind.RAISE)
    p0 = _screen_qpoint(editor, -500.0, 0.0)
    p1 = _screen_qpoint(editor, 500.0, 0.0)
    QTest.mousePress(editor, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p0)
    QTest.mouseMove(editor, p1)
    assert editor._sculpt_preview_image is not None
    QTest.mouseRelease(editor, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p1)

    assert len(controller.state.terrain_settings.sculpt_strokes) == 1
    assert not controller.terrain_generation_pending
    assert controller.terrain_result is not None
    assert controller.terrain_result.heightfield.values.max() > 150.0

    # Bit-identical to fresh regeneration
    regen = generate_terrain(controller.state, sampling=GridSampling(65, 65))
    np.testing.assert_array_equal(controller.terrain_result.heightfield.values, regen.heightfield.values)

    controller.undo()
    assert len(controller.state.terrain_settings.sculpt_strokes) == 0
    assert controller.terrain_result.heightfield.values.max() == pytest.approx(0.0)
    editor.close()


def test_interactive_route_waypoint_insert_and_drag(app):
    state = ensure_valid(
        ProjectState(
            map_name="wp_test",
            map_width_hu=16384.0,
            map_height_hu=12288.0,
            seed=1,
            be_base=Base(Faction.BE, -5000.0, 0.0),
            nf_base=Base(Faction.NF, 5000.0, 0.0),
            routes=(
                Route(
                    "route-1",
                    RouteType.MAIN,
                    (Point2D(-5000.0, 0.0), Point2D(5000.0, 0.0)),
                    1024.0,
                    RouteEndpoint.base(Faction.BE),
                    RouteEndpoint.base(Faction.NF),
                ),
            ),
            terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
        )
    )
    controller = ProjectController(state)
    editor = MapEditor(controller)
    editor.resize(900, 680)
    editor.show()
    app.processEvents()

    editor._set_selection(Selection.route("route-1"))
    # Shift+click middle of route to insert waypoint
    mid = _screen_qpoint(editor, 0.0, 0.0)
    QTest.mousePress(editor, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier, mid)
    QTest.mouseRelease(editor, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier, mid)
    assert len(controller.route("route-1").points) == 3

    # Drag newly inserted interior curve handle north
    wp_pt = controller.route("route-1").points[1]
    start_px = _screen_qpoint(editor, wp_pt.x, wp_pt.y)
    end_px = _screen_qpoint(editor, wp_pt.x, wp_pt.y + 1500.0)
    QTest.mousePress(editor, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start_px)
    QTest.mouseMove(editor, end_px)
    QTest.mouseRelease(editor, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, end_px)
    updated = controller.route("route-1")
    assert updated.control_points is not None
    assert updated.control_points[1].y > 1000.0
    assert max(pt.y for pt in updated.points) > 1000.0
    assert len(updated.points) > 3
    assert updated.points[0] == Point2D(-5000.0, 0.0) and updated.points[-1] == Point2D(5000.0, 0.0)
    editor.close()


def test_mainwindow_3d_view_and_minimap_pan(app):
    state, _terrain = _canyon_state_and_terrain()
    controller = ProjectController(state)
    window = MainWindow(controller, settings=None)
    window.resize(1200, 760)
    window.show()
    app.processEvents()

    # Interactive minimap pan updates 2D editor
    window.map_editor.transform.zoom_at(2.0, 400.0, 300.0)
    old_origin = window.map_editor.transform.world_to_screen(Point2D(0.0, 0.0))
    window.terrain_workflow_panel.minimap_widget.pan_requested.emit(4000.0, 2000.0)
    new_origin = window.map_editor.transform.world_to_screen(Point2D(0.0, 0.0))
    assert (new_origin.x, new_origin.y) != (old_origin.x, old_origin.y)

    # Switch to 3D view lazily creates TerrainViewport3D and syncs overlays
    window.map_editor.set_view_mode(VIEW_3D, user=True)
    app.processEvents()
    assert window.viewport_3d is not None
    assert window.map_stack.currentWidget() is window.viewport_3d
    window.viewport_3d.focus_base("BE")
    window.viewport_3d.canvas.snap_to_ground()
    window.viewport_3d.reset_overview()
    window.viewport_3d.set_overlay_flags(MapOverlayFlags(contours=True, slope=True))

    # Switch back to 2D Terrain view
    window.viewport_3d.view_selected.emit(VIEW_TERRAIN)
    app.processEvents()
    assert window.map_stack.currentWidget() is window.map_editor
    controller._saved_state = controller.document_state
    window.close()


def test_snap_and_symmetric_yaw():
    assert snap_point(Point2D(135.0, -250.0), 128.0) == Point2D(128.0, -256.0)
    assert snap_point(Point2D(135.0, -250.0), 0.0) == Point2D(135.0, -250.0)
    assert symmetric_yaw(30.0, SymmetryMode.POINT_180) == pytest.approx(210.0)
    assert symmetric_yaw(30.0, SymmetryMode.MIRROR_X) == pytest.approx(150.0)
    assert symmetric_yaw(30.0, SymmetryMode.MIRROR_Y) == pytest.approx(330.0)


def test_manual_props_serialize_and_export_to_vmf():
    state = ensure_valid(
        ProjectState(
            map_name="prop_export_test",
            map_width_hu=8192.0,
            map_height_hu=8192.0,
            seed=3,
            be_base=Base(Faction.BE, -2500.0, 0.0),
            nf_base=Base(Faction.NF, 2500.0, 0.0),
            resources=(Resource("res-1", -1200.0, 800.0), Resource("res-2", 1200.0, -800.0)),
            terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0, cover_density=0.0),
        )
    )
    terrain = generate_terrain(state, sampling=GridSampling(33, 33))
    controller = ProjectController(replace(state, terrain_result=terrain))

    # Add symmetric manual props (with auto prop density 0)
    prop = controller.add_manual_prop(
        "rock_large",
        -512.0,
        256.0,
        yaw_degrees=45.0,
        variant=1,
        z_offset_hu=16.0,
        mirror=Point2D(512.0, -256.0),
        mirror_yaw=225.0,
    )
    assert len(controller.state.manual_props) == 2
    assert not controller.terrain_generation_pending  # manual props never invalidate terrain!

    # Rotate and round-trip serialize
    controller.rotate_manual_prop(prop.prop_id, 135.0)
    assert controller.manual_prop(prop.prop_id).yaw_degrees == pytest.approx(135.0)
    decoded = deserialize_project(serialize_project(controller.state))
    assert decoded.manual_props == controller.state.manual_props

    # Export to Empires Starter VMF -> emits exact prop_static entities with rotated yaw!
    profile = replace(DEFAULT_EMPIRES_STARTER_PROFILE, prop_density=0.0)
    result = build_empires_starter_document(controller.state, controller.terrain_result, profile=profile)
    assert result.success and result.document is not None
    static_props = [e for e in result.document.entities if e.classname == "prop_static"]
    assert len(static_props) == 2
    angles = {dict(e.properties)["angles"] for e in static_props}
    assert "0 135 0" in angles and "0 225 0" in angles


def test_direct_3d_editing_sculpt_props_snap_rotate_and_ruler(app):
    state = ensure_valid(
        ProjectState(
            map_name="edit3d_test",
            map_width_hu=8192.0,
            map_height_hu=8192.0,
            seed=9,
            be_base=Base(Faction.BE, -2500.0, 0.0),
            nf_base=Base(Faction.NF, 2500.0, 0.0),
            terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
        )
    )
    terrain = generate_terrain(state, sampling=GridSampling(65, 65))
    controller = ProjectController(replace(state, terrain_result=terrain))
    window = MainWindow(controller, settings=None)
    window.resize(1200, 760)
    window.show()
    app.processEvents()

    window.map_editor.set_view_mode(VIEW_3D, user=True)
    app.processEvents()
    vp = window.viewport_3d
    assert vp is not None

    # 1) Direct 3D live Sculpting
    vp.set_tool(EditorTool.SCULPT)
    vp.tool_options_bar._set_sculpt_kind(SculptKind.RAISE)
    vp._on_terrain_pressed(Point2D(0.0, 0.0), Qt.KeyboardModifier.NoModifier)
    vp._on_terrain_dragged(Point2D(400.0, 0.0))
    vp._on_terrain_released(Point2D(400.0, 0.0))
    assert len(controller.state.terrain_settings.sculpt_strokes) == 1
    assert controller.terrain_result.heightfield.values.max() > 150.0
    assert not controller.terrain_generation_pending

    # 2) Direct 3D Manual Prop placement with Snap (128 HU) + Symmetry (180°) + Rotation
    vp.set_snap_grid_hu(128.0, emit=True)
    assert window.map_editor.snap_grid_hu == pytest.approx(128.0)
    vp.set_symmetry_mode(SymmetryMode.POINT_180, emit=True)
    assert window.map_editor.symmetry_mode is SymmetryMode.POINT_180
    vp.set_tool(EditorTool.PROP)
    vp.tool_options_bar.set_prop_values("rock_large", 2, 30.0, 0.0)
    vp._on_terrain_pressed(Point2D(-1000.0, 500.0), Qt.KeyboardModifier.NoModifier)
    assert len(controller.state.manual_props) == 2
    p0 = controller.state.manual_props[0]
    assert p0.x % 128.0 == 0.0 and p0.y % 128.0 == 0.0
    assert p0.yaw_degrees == pytest.approx(30.0)
    assert controller.state.manual_props[1].yaw_degrees == pytest.approx(210.0)

    # Select & rotate prop live in 3D, then drag-move it with snap
    vp.set_tool(EditorTool.SELECT)
    vp._on_terrain_pressed(Point2D(p0.x, p0.y), Qt.KeyboardModifier.NoModifier, Selection.prop(p0.prop_id))
    assert vp.selection == Selection.prop(p0.prop_id)
    vp._on_terrain_released(Point2D(p0.x, p0.y))
    vp.tool_options_bar.rotate_prop_yaw(45.0)
    assert controller.manual_prop(p0.prop_id).yaw_degrees == pytest.approx(75.0)

    # Drag-move the selected prop in 3D
    vp._on_terrain_pressed(Point2D(p0.x, p0.y), Qt.KeyboardModifier.NoModifier, Selection.prop(p0.prop_id))
    vp._on_terrain_dragged(Point2D(p0.x + 260.0, p0.y + 130.0))
    vp._on_terrain_released(Point2D(p0.x + 260.0, p0.y + 130.0))
    moved = controller.manual_prop(p0.prop_id)
    assert moved.x == pytest.approx(p0.x + 256.0)
    assert moved.y == pytest.approx(p0.y + 128.0)

    # 3) Direct 3D Measure / Sightline Ruler + 3D mesh builders
    vp.set_tool(EditorTool.MEASURE)
    vp._on_terrain_pressed(Point2D(-2000.0, 0.0), Qt.KeyboardModifier.NoModifier)
    vp._on_terrain_dragged(Point2D(2000.0, 0.0))
    vp._on_terrain_released(Point2D(2000.0, 0.0))
    assert vp._measure_result is not None
    assert vp._measure_result.distance_hu == pytest.approx(4000.0)

    # Direct check of new 3D editing overlay mesh builders
    hf = controller.terrain_result.heightfield
    assert build_brush_ring_mesh(hf, ((0.0, 0.0, 512.0, (1.0, 0.5, 0.2), 45.0),)).vertex_count > 0
    assert build_polyline_ribbon_mesh(hf, ((-1000.0, 0.0), (1000.0, 0.0)), (1.0, 0.6, 0.2)).vertex_count > 0
    assert build_sightline_beam_mesh(hf, (-1000.0, 0.0), (1000.0, 0.0), clear=False, obstruction_xy=(0.0, 0.0)).vertex_count > 0

    controller._saved_state = controller.document_state
    window.close()


def test_select_generated_prop_by_visible_crown_and_edit_it_in_both_views(app):
    state = ProjectState(
        map_name="select_generated_props",
        map_width_hu=8192.0,
        map_height_hu=8192.0,
        seed=9,
        be_base=Base(Faction.BE, -2000.0, 0.0),
        nf_base=Base(Faction.NF, 2000.0, 0.0),
        terrain_settings=TerrainSettings(
            style=TerrainStyle.FLAT, terrain_height_hu=0.0, cover_density=1.0, field_tree_amount=1.0
        ),
    )
    terrain = generate_terrain(state, sampling=GridSampling(65, 65))
    controller = ProjectController(replace(state, terrain_result=terrain))
    original = next(prop for prop in controller.props_for_edit() if prop.kind_id == "tree" and prop.y < 0.0)  # map behind it
    window = MainWindow(controller, settings=None)
    window.resize(1200, 760)
    window.show()
    window.map_editor.set_view_mode(VIEW_3D, user=True)
    app.processEvents()
    vp = window.viewport_3d
    canvas = vp.canvas
    canvas.z_scale = 1.5
    canvas.camera.preset_focus(
        original.x, original.y, 240.0 * canvas.z_scale, yaw_deg=0, pitch_deg=15, distance_hu=1850
    )
    center = QPoint(canvas.width() // 2, canvas.height() // 2)
    ground = canvas.pick_terrain(QPointF(center))
    assert ground is not None and abs(ground[0].y - original.y) > 400

    vp.set_snap_grid_hu(128.0)
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=center)
    assert vp.selection == Selection.prop(original.prop_id)
    assert controller.prop(original.prop_id) == original
    assert not controller.state.generated_prop_overrides  # A click alone never snaps/moves the prop.
    assert vp.tool_options_bar.prop_container.isVisible()

    vp.toggle_buttons["props"].click()
    assert vp.selection is None
    assert not vp.tool_options_bar.prop_container.isVisible()
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=center)
    assert vp.selection is None or vp.selection != Selection.prop(original.prop_id)
    vp.toggle_buttons["props"].click()
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=center)
    assert vp.selection == Selection.prop(original.prop_id)

    drag_end = center + QPoint(100, 25)
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=center)
    QTest.mouseMove(canvas, drag_end)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=drag_end)
    moved_in_3d = controller.prop(original.prop_id)
    assert (moved_in_3d.x, moved_in_3d.y) != (original.x, original.y)
    assert (moved_in_3d.x % 128.0, moved_in_3d.y % 128.0) == pytest.approx((0.0, 0.0), abs=1e-8)
    controller.undo()
    assert controller.prop(original.prop_id) == original

    combo = vp.tool_options_bar.prop_kind_combo
    combo.setCurrentIndex(combo.findData("rock_medium"))
    replaced = controller.prop(original.prop_id)
    assert replaced == replace(original, kind_id="rock_medium")
    controller.undo()
    assert controller.prop(original.prop_id) == original
    assert vp.tool_options_bar.prop_kind_id == original.kind_id
    controller.redo()
    combo.setFocus()
    QTest.keyClick(combo, Qt.Key.Key_Delete)
    assert all(prop.prop_id != original.prop_id for prop in controller.props_for_edit())
    controller.undo()
    assert controller.prop(original.prop_id) == replaced

    editor = window.map_editor
    editor.set_view_mode(VIEW_TERRAIN, user=True)
    editor.fit_map()
    editor.set_snap_grid_hu(128.0)
    start = _screen_qpoint(editor, replaced.x, replaced.y)
    end = _screen_qpoint(editor, replaced.x + 450.0, replaced.y + 320.0)
    QTest.mousePress(editor, Qt.MouseButton.LeftButton, pos=start)
    assert editor.selection == Selection.prop(original.prop_id)
    QTest.mouseMove(editor, end)
    QTest.mouseRelease(editor, Qt.MouseButton.LeftButton, pos=end)
    moved = controller.prop(original.prop_id)
    assert moved.x != replaced.x and moved.y != replaced.y
    assert (moved.x % 128.0, moved.y % 128.0) == pytest.approx((0.0, 0.0), abs=1e-8)
    controller.undo()
    assert controller.prop(original.prop_id) == replaced
    editor.tool_options_bar.prop_kind_combo.setFocus()
    QTest.keyClick(editor.tool_options_bar.prop_kind_combo, Qt.Key.Key_Delete)
    assert all(prop.prop_id != original.prop_id for prop in controller.props_for_edit())

    controller._saved_state = controller.document_state
    window.close()


def test_tool_rail_active_banner_hover_tags_smart_escape_and_guide(app):
    state, _terrain = _canyon_state_and_terrain()
    controller = ProjectController(state)
    window = MainWindow(controller, settings=None)
    window.resize(1280, 780)
    window.show()
    app.processEvents()

    # Docked labeled tool rail is visible & collapsible; embedded icon strip hidden
    assert window.tool_rail.isVisible()
    assert not window.tool_rail.collapsed
    assert not window.map_editor.tool_palette.isVisible()
    window.tool_rail.set_collapsed(True)
    assert window.tool_rail.collapsed and window.tool_rail.width() <= 56
    window.tool_rail.set_collapsed(False)
    assert not window.tool_rail.collapsed and window.tool_rail.width() >= 140

    # Selecting Sculpt updates ActiveToolBanner & shows Back to Select (Esc)
    window.tool_rail.button_for_tool(EditorTool.SCULPT).click()
    app.processEvents()
    assert window.map_editor.current_tool is EditorTool.SCULPT
    assert "Sculpt terrain" in window.active_tool_banner.tool_badge.text()
    assert "raise" in window.active_tool_banner.action_label.text()
    assert window.active_tool_banner.done_button.isVisible()

    # Switching sculpt mode updates the live banner text immediately
    window.map_editor.tool_options_bar._set_sculpt_kind(SculptKind.LOWER)
    assert "lower" in window.active_tool_banner.action_label.text()

    # Feedback chip displays confirmation without erasing the active tool banner
    window.active_tool_banner.show_feedback("Terrain sculpted")
    assert window.active_tool_banner.feedback_label.isVisible()
    assert "Sculpt terrain" in window.active_tool_banner.tool_badge.text()

    # Hover action tag reports clear contextual action before clicking
    window.map_editor._hover_world = Point2D(0.0, 0.0)
    hover_info = window.map_editor._hover_action_text()
    assert hover_info is not None and "Lower" in hover_info[0]

    # Delete tool is no longer in the left tool rail; selecting an object shows contextual Delete in the bar
    assert EditorTool.DELETE not in window.tool_rail.buttons
    assert window.tool_rail.button_for_tool(EditorTool.DELETE) is None
    res0 = controller.draft_state.resources[0]
    window.tool_rail.button_for_tool(EditorTool.SELECT).click()
    app.processEvents()
    window.map_editor._set_selection(Selection.resource(res0.resource_id))
    app.processEvents()
    assert window.map_editor.tool_options_bar.isVisible()
    assert window.map_editor.tool_options_bar.delete_selection_button.isVisible()
    assert res0.resource_id in window.map_editor.tool_options_bar.selection_label.text()

    # Smart Escape (and Done button): returns cleanly to Select
    window.tool_rail.button_for_tool(EditorTool.SCULPT).click()
    app.processEvents()
    window.active_tool_banner.done_button.click()
    app.processEvents()
    assert window.map_editor.current_tool is EditorTool.SELECT
    assert not window.active_tool_banner.done_button.isVisible()

    # Syncs with 3D viewport and 3D smart Escape returns both to Select
    window.map_editor.set_view_mode(VIEW_3D, user=True)
    app.processEvents()
    vp = window.viewport_3d
    assert vp is not None and not vp.tool_palette.isVisible()
    window.tool_rail.button_for_tool(EditorTool.PROP).click()
    app.processEvents()
    assert vp.current_tool is EditorTool.PROP
    assert "3D Place prop" in window.active_tool_banner.tool_badge.text()
    vp.handle_escape()
    app.processEvents()
    assert vp.current_tool is EditorTool.SELECT
    assert window.map_editor.current_tool is EditorTool.SELECT

    # Controls & Tools Guide dialog constructs cleanly
    guide = ControlsGuideDialog(window)
    assert guide.windowTitle() == "Controls & Tools Guide"
    guide.close()

    controller._saved_state = controller.document_state
    window.close()


def _wait_for_auto_regen(app, window: MainWindow, timeout_s: float = 30.0) -> None:
    import time

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if (
            not window._auto_regen_timer.isActive()
            and not window._generation_running
            and not window.controller.terrain_generation_pending
        ):
            return
        time.sleep(0.02)
    raise AssertionError("auto terrain regeneration did not complete in time")


def test_moving_resource_base_and_plot_auto_updates_cleared_terrain(app):
    """Dragging a resource, base or build plot in 2D/3D auto-updates the cleared terrain around it (D-149)."""

    state = ensure_valid(
        ProjectState(
            map_name="auto_clear_test",
            map_width_hu=12288.0,
            map_height_hu=8192.0,
            seed=42,
            be_base=Base(Faction.BE, -4000.0, 0.0),
            nf_base=Base(Faction.NF, 4000.0, 0.0),
            resources=(Resource("res-1", 0.0, -2200.0),),
            build_plots=(BuildPlot("plot-1", -1500.0, -1800.0, 1024.0, Faction.BE),),
            routes=(
                Route(
                    "route-1",
                    RouteType.MAIN,
                    (Point2D(-4000.0, 0.0), Point2D(4000.0, 0.0)),
                    1024.0,
                    RouteEndpoint.base(Faction.BE),
                    RouteEndpoint.base(Faction.NF),
                ),
            ),
            terrain_settings=TerrainSettings(
                style=TerrainStyle.CANYON,
                terrain_height_hu=1024.0,
                base_pad_radius_hu=1200.0,
                resource_pad_radius_hu=640.0,
            ),
        )
    )
    initial_terrain = generate_terrain(state)
    controller = ProjectController(replace(state, terrain_result=initial_terrain))
    window = MainWindow(controller, settings=None)
    window.resize(1200, 760)
    window.show()
    app.processEvents()

    # 1) Drag res-1 north onto high canyon rock (+2400 Y) in 2D
    target_res = Point2D(0.0, 2400.0)
    before_res_z = probe_terrain_at(controller.terrain_result, target_res.x, target_res.y).z_hu
    assert before_res_z > 400.0, f"expected high canyon wall before drag, got {before_res_z}"

    start_px = _screen_qpoint(window.map_editor, 0.0, -2200.0)
    end_px = _screen_qpoint(window.map_editor, target_res.x, target_res.y)
    QTest.mousePress(window.map_editor, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start_px)
    QTest.mouseMove(window.map_editor, end_px)
    QTest.mouseRelease(window.map_editor, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, end_px)
    _wait_for_auto_regen(app, window)

    assert not controller.terrain_generation_pending
    moved_res = controller.state.resources[0]
    assert moved_res.y > 1800.0
    after_res_z = probe_terrain_at(controller.terrain_result, moved_res.x, moved_res.y).z_hu
    assert after_res_z < before_res_z - 300.0, f"cleared pad did not follow resource: {before_res_z} -> {after_res_z}"
    old_res_z = probe_terrain_at(controller.terrain_result, 0.0, -2200.0).z_hu
    assert old_res_z > 400.0, f"old resource pocket should close back into canyon wall, got {old_res_z}"

    # 2) Move BE base north onto canyon wall in 2D -> base pad clears automatically
    be_target = Point2D(-3800.0, 2200.0)
    before_be_z = probe_terrain_at(controller.terrain_result, be_target.x, be_target.y).z_hu
    assert before_be_z > 400.0
    window.map_editor.set_tool(EditorTool.BE_BASE)
    QTest.mouseClick(
        window.map_editor,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        _screen_qpoint(window.map_editor, be_target.x, be_target.y),
    )
    _wait_for_auto_regen(app, window)

    assert not controller.terrain_generation_pending
    after_be_z = probe_terrain_at(controller.terrain_result, controller.state.be_base.x, controller.state.be_base.y).z_hu
    assert after_be_z < before_be_z - 300.0, f"cleared base pad did not follow BE base: {before_be_z} -> {after_be_z}"

    # 3) Move BuildPlot onto canyon rock in 3D -> plot pad clears automatically
    window.map_editor.set_view_mode(VIEW_3D, user=True)
    app.processEvents()
    vp = window.viewport_3d
    assert vp is not None
    vp.set_tool(EditorTool.SELECT, emit=True)
    plot_target = Point2D(1800.0, -2400.0)
    before_plot_z = probe_terrain_at(controller.terrain_result, plot_target.x, plot_target.y).z_hu
    assert before_plot_z > 400.0
    p0 = controller.state.build_plots[0]
    vp._on_terrain_pressed(Point2D(p0.x, p0.y), Qt.KeyboardModifier.NoModifier)
    vp._on_terrain_dragged(plot_target)
    vp._on_terrain_released(plot_target)
    _wait_for_auto_regen(app, window)

    assert not controller.terrain_generation_pending
    moved_plot = controller.state.build_plots[0]
    after_plot_z = probe_terrain_at(controller.terrain_result, moved_plot.x, moved_plot.y).z_hu
    assert after_plot_z < before_plot_z - 300.0, f"cleared pad did not follow build plot in 3D: {before_plot_z} -> {after_plot_z}"

    # 4) Single Undo restores BOTH previous plot position AND previous terrain
    controller.undo()
    assert controller.state.build_plots[0].x == pytest.approx(p0.x)
    assert probe_terrain_at(controller.terrain_result, plot_target.x, plot_target.y).z_hu > 400.0

    controller._saved_state = controller.document_state
    window.close()
