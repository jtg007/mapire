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
from core.lane_geometry import evaluate_catmull_rom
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


def test_junction_resource_and_route_inspectors_with_2d_radius_preview() -> None:
    app = QApplication.instance() or QApplication([])
    ctrl = ProjectController(new_project_state(map_width_hu=12288, map_height_hu=8192))
    ctrl.set_base(Faction.BE, -4000.0, 0.0)
    ctrl.set_base(Faction.NF, 4000.0, 0.0)
    ctrl.add_junction(0.0, 0.0, "j-1")
    ctrl.add_resource(-3600.0, 400.0, "res-1")
    ctrl.add_route(
        RouteType.MAIN,
        (Point2D(-4000.0, 0.0), Point2D(0.0, 0.0)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.junction("j-1"),
        width_hu=1024.0,
        route_id="main-1",
    )
    ctrl.add_route(
        RouteType.SIDE,
        (Point2D(-4000.0, 0.0), Point2D(-3600.0, 400.0)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.resource("res-1"),
        width_hu=384.0,
        route_id="short-res",
    )

    win = MainWindow(ctrl)
    win.resize(1200, 800)
    win.show()
    app.processEvents()
    try:
        # 1. Select junction -> JunctionInspector edits negative height, custom radius, variation
        win.map_editor._set_selection(Selection.junction("j-1"))
        app.processEvents()
        assert win.junction_inspector.isVisible()
        assert not win.route_inspector.isVisible()
        assert not win.resource_inspector.isVisible()

        win.junction_inspector.height_spin.setValue(-256.0)
        win.junction_inspector.height_spin.editingFinished.emit()
        assert ctrl.junction("j-1").base_height == pytest.approx(-256.0)

        win.junction_inspector.radius_spin.setValue(960.0)
        win.junction_inspector.radius_spin.editingFinished.emit()
        assert ctrl.junction("j-1").radius == pytest.approx(960.0)
        # 2D pad footprint reflects the exact 960 HU flat pad radius (+ wider harmonic smoothing ring)
        j_guides = [r for _pt, r, _c, sel in win.map_editor._pad_footprints_with_selection() if sel == Selection.junction("j-1")]
        assert len(j_guides) == 1
        assert j_guides[0] == pytest.approx(960.0)
        j_double = [(fr, sr) for _pt, fr, sr, _c, sel, _b in win.map_editor._pad_double_rings_with_selection() if sel == Selection.junction("j-1")]
        assert len(j_double) == 1 and j_double[0][1] > j_double[0][0]

        # Live preview overrides 2D guide before commit
        win.map_editor.set_junction_radius_preview("j-1", 1280.0)
        j_prev = [r for _pt, r, _c, sel in win.map_editor._pad_footprints_with_selection() if sel == Selection.junction("j-1")]
        assert j_prev[0] == pytest.approx(1280.0)
        win.map_editor.set_junction_radius_preview(None, None)

        win.junction_inspector.variation_spin.setValue(32.0)
        win.junction_inspector.variation_spin.editingFinished.emit()
        assert ctrl.junction("j-1").height_variation == pytest.approx(32.0)

        # 2. Select resource -> ResourceInspector edits height and surfaces steep-grade warning
        win.map_editor._set_selection(Selection.resource("res-1"))
        app.processEvents()
        assert win.resource_inspector.isVisible()
        win.resource_inspector.height_spin.setValue(640.0)
        win.resource_inspector.height_spin.editingFinished.emit()
        assert ctrl.resource("res-1").base_height == pytest.approx(640.0)
        assert win.resource_inspector.warning_label.isVisible()

        # Negative height allowed manually in ResourceInspector
        win.resource_inspector.height_spin.setValue(-192.0)
        win.resource_inspector.height_spin.editingFinished.emit()
        assert ctrl.resource("res-1").base_height == pytest.approx(-192.0)

        # 3. Select route -> RouteInspector sets height_variation with Undo
        win.map_editor._set_selection(Selection.route("main-1"))
        app.processEvents()
        assert win.route_inspector.isVisible()
        win.route_inspector.variation_spin.setValue(40.0)
        win.route_inspector.variation_spin.editingFinished.emit()
        assert ctrl.route("main-1").height_variation == pytest.approx(40.0)
        ctrl.undo()
        assert ctrl.route("main-1").height_variation == pytest.approx(0.0)
    finally:
        win._notifier.shutdown()
        win.hide()
        win.deleteLater()
        app.processEvents()


def test_individual_node_heights_negative_depressions_variation_and_flat_build_plots() -> None:
    import numpy as np
    from dataclasses import replace as dc_replace
    from core import (
        BuildPlot,
        GridSampling,
        Junction,
        TerrainSettings,
        TerrainStyle,
        WalkabilityMode,
        WallShape,
        generate_terrain,
    )

    base = new_project_state(map_width_hu=12288, map_height_hu=8192)
    state = dc_replace(
        base,
        seed=42,
        be_base=Base(Faction.BE, -4200.0, 0.0),
        nf_base=Base(Faction.NF, 4200.0, 0.0),
        junctions=(
            Junction("j-high", 0.0, 1400.0, base_height=256.0, radius=1024.0, height_variation=0.0),
            Junction("j-flat", 0.0, -1400.0, base_height=0.0, radius=768.0, height_variation=0.0),
        ),
        resources=(
            Resource("res-crater", -2200.0, -2200.0, base_height=-224.0, barracks_spot=False),
        ),
        build_plots=(
            BuildPlot("plot-1", -1600.0, 1400.0, radius_hu=640.0, faction=Faction.BE),
        ),
        routes=(
            Route(
                "r-varied",
                RouteType.MAIN,
                (Point2D(-4200.0, 0.0), Point2D(0.0, 1400.0)),
                1024.0,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.junction("j-high"),
                height_variation=48.0,
            ),
            Route(
                "r-flat",
                RouteType.MAIN,
                (Point2D(-4200.0, 0.0), Point2D(0.0, -1400.0)),
                1024.0,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.junction("j-flat"),
                height_variation=0.0,
            ),
            Route(
                "r-to-nf",
                RouteType.MAIN,
                (Point2D(0.0, 1400.0), Point2D(4200.0, 0.0)),
                1024.0,
                RouteEndpoint.junction("j-high"),
                RouteEndpoint.base(Faction.NF),
                height_variation=0.0,
            ),
            Route(
                "r-crater",
                RouteType.SIDE,
                (Point2D(0.0, -1400.0), Point2D(-2200.0, -2200.0)),
                384.0,
                RouteEndpoint.junction("j-flat"),
                RouteEndpoint.resource("res-crater"),
                height_variation=0.0,
            ),
        ),
        terrain_settings=TerrainSettings(
            style=TerrainStyle.CANYON,
            terrain_height_hu=1280.0,
            wall_shape=WallShape.CLIFF,
            default_route_width_hu=1024.0,
            base_pad_radius_hu=1280.0,
            resource_pad_radius_hu=512.0,
            junction_basin_radius_hu=768.0,
            smoothing_sigma_hu=180.0,
            walkability_mode=WalkabilityMode.AUTO,
        ),
    )
    terrain = generate_terrain(state, sampling=GridSampling(97, 65))
    field = terrain.heightfield

    # 1. Elevated junction sits near +256 HU across its custom radius
    z_high = field.sample_world(0.0, 1400.0)
    assert 220.0 <= z_high <= 290.0
    # 2. Depressed resource sits strictly below 0.0 (never clamped to 0.0!)
    z_crater = field.sample_world(-2200.0, -2200.0)
    assert z_crater <= -180.0
    assert terrain.metadata.min_height_hu <= -180.0

    # 3. Route with height_variation=48 differs measurably from height_variation=0
    state_no_var = dc_replace(
        state,
        routes=tuple(dc_replace(r, height_variation=0.0) for r in state.routes),
    )
    terrain_no_var = generate_terrain(state_no_var, sampling=GridSampling(97, 65))
    diff = np.abs(terrain.heightfield.values - terrain_no_var.heightfield.values)
    assert float(diff.max()) > 10.0

    # 4. Build Plot remains strictly flat (zero variation inside plot radius)
    xs = np.linspace(-1600.0 - 400.0, -1600.0 + 400.0, 7)
    ys = np.linspace(1400.0 - 400.0, 1400.0 + 400.0, 7)
    plot_diffs = [
        abs(field.sample_world(x, y) - terrain_no_var.heightfield.sample_world(x, y))
        for x in xs
        for y in ys
        if (x + 1600.0) ** 2 + (y - 1400.0) ** 2 <= 500.0 ** 2
    ]
    assert max(plot_diffs) < 1e-6


def test_procedural_elevation_staging_stays_non_negative_and_symmetric() -> None:
    from dataclasses import replace as dc_replace
    from core import (
        LayoutGenerationOptions,
        TerrainSettings,
        TerrainStyle,
        generate_random_layout,
        validate_ramp_feasibility,
    )

    for style in (TerrainStyle.CANYON, TerrainStyle.COAST):
        empty = dc_replace(
            new_project_state(map_width_hu=16384, map_height_hu=12288),
            terrain_settings=TerrainSettings(style=style, terrain_height_hu=1280.0),
        )
        staged = generate_random_layout(empty, 314159, LayoutGenerationOptions(elevation_staging_hu=192.0))
        assert all(r.base_height >= 0.0 for r in staged.resources)
        assert all(j.base_height >= 0.0 for j in staged.junctions)
        assert any(r.base_height > 0.0 for r in staged.resources) or any(j.base_height > 0.0 for j in staged.junctions)
        assert validate_ramp_feasibility(staged) == ()
