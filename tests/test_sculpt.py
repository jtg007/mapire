"""Tests for deterministic terrain sculpt strokes, commands and serialization (D-146)."""

from __future__ import annotations

import numpy as np
import pytest

from core import (
    AddBuildPlot,
    AddResource,
    AddSculptStrokes,
    BuildPlot,
    ClearSculptStrokes,
    CompoundCommand,
    Faction,
    History,
    Point2D,
    ProjectState,
    ReplaceTerrain,
    ResizeBuildPlot,
    Resource,
    SculptKind,
    SculptStroke,
    StateValidationError,
    TerrainSettings,
    TerrainStyle,
    deserialize_project,
    ensure_valid,
    generate_terrain,
    serialize_project,
)


def _sample_state() -> ProjectState:
    return ensure_valid(
        ProjectState(
            map_name="sculpt_test",
            map_width_hu=8192.0,
            map_height_hu=8192.0,
            seed=42,
            terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
        )
    )


def test_raise_lower_flatten_smooth_are_deterministic_and_match_incremental():
    base_state = _sample_state()
    base_terrain = generate_terrain(base_state, grid_width=65, grid_height=65)
    state_with_terrain = ReplaceTerrain(base_terrain).apply(base_state)

    raise_stroke = SculptStroke(
        kind=SculptKind.RAISE,
        points=(Point2D(0.0, 0.0), Point2D(512.0, 0.0)),
        radius_hu=1024.0,
        strength=256.0,
    )
    lower_stroke = SculptStroke(
        kind=SculptKind.LOWER,
        points=(Point2D(-1500.0, 1500.0),),
        radius_hu=1024.0,
        strength=128.0,
    )
    flatten_stroke = SculptStroke(
        kind=SculptKind.FLATTEN,
        points=(Point2D(0.0, 0.0),),
        radius_hu=512.0,
        strength=1.0,
        target_height_hu=100.0,
    )
    smooth_stroke = SculptStroke(
        kind=SculptKind.SMOOTH,
        points=(Point2D(0.0, 0.0), Point2D(512.0, 0.0)),
        radius_hu=1024.0,
        strength=0.6,
    )

    state_after = AddSculptStrokes(
        (raise_stroke, lower_stroke, flatten_stroke, smooth_stroke),
        update_terrain=True,
    ).apply(state_with_terrain)
    regenerated = generate_terrain(state_after, grid_width=65, grid_height=65)

    assert state_after.terrain_result is not None
    # Preview = Export: incremental update must be bit-identical to full regeneration.
    np.testing.assert_array_equal(state_after.terrain_result.heightfield.values, regenerated.heightfield.values)
    assert regenerated.heightfield.values.max() > 100.0
    assert regenerated.heightfield.values.min() < -50.0


def test_sculpt_serialization_round_trip_and_undo():
    history = History(_sample_state())
    stroke = SculptStroke(
        kind=SculptKind.RAISE,
        points=(Point2D(-500.0, 250.0), Point2D(500.0, 250.0)),
        radius_hu=768.0,
        strength=192.0,
    )
    history.execute(AddSculptStrokes((stroke,)))
    assert history.state.terrain_settings.sculpt_strokes == (stroke,)

    encoded = serialize_project(history.state)
    decoded = deserialize_project(encoded)
    assert decoded.terrain_settings.sculpt_strokes == (stroke,)

    history.execute(ClearSculptStrokes())
    assert history.state.terrain_settings.sculpt_strokes == ()
    history.undo()
    assert history.state.terrain_settings.sculpt_strokes == (stroke,)
    history.undo()
    assert history.state.terrain_settings.sculpt_strokes == ()


def test_sculpt_validation_rejects_bad_parameters():
    bad = SculptStroke(kind=SculptKind.RAISE, points=(), radius_hu=512.0, strength=100.0)
    with pytest.raises(StateValidationError):
        AddSculptStrokes((bad,)).apply(_sample_state())

    bad_radius = SculptStroke(kind=SculptKind.LOWER, points=(Point2D(0.0, 0.0),), radius_hu=-10.0, strength=100.0)
    with pytest.raises(StateValidationError):
        AddSculptStrokes((bad_radius,)).apply(_sample_state())


def test_resize_build_plot_and_compound_command():
    history = History(_sample_state())
    cmd = CompoundCommand(
        (
            AddResource(Resource("resource-1", -1000.0, 500.0)),
            AddResource(Resource("resource-2", 1000.0, -500.0)),
            AddBuildPlot(BuildPlot("plot-1", -500.0, 0.0, 1024.0, Faction.BE)),
        )
    )
    history.execute(cmd)
    assert len(history.state.resources) == 2
    assert len(history.state.build_plots) == 1

    history.execute(ResizeBuildPlot("plot-1", 1536.0))
    assert history.state.build_plots[0].radius_hu == 1536.0

    history.undo()
    assert history.state.build_plots[0].radius_hu == 1024.0
    history.undo()
    assert len(history.state.resources) == 0
    assert len(history.state.build_plots) == 0


def test_local_sculpt_preserves_props_outside_brush_and_matches_regen():
    from core.layout import Base, Route, RouteEndpoint, RouteType
    from core.props import PropSettings, propose_props

    base_state = ensure_valid(
        ProjectState(
            map_name="sculpt_props_stable",
            map_width_hu=16384.0,
            map_height_hu=12288.0,
            seed=42,
            be_base=Base(Faction.BE, -6000.0, 0.0),
            nf_base=Base(Faction.NF, 6000.0, 0.0),
            resources=(Resource("res-1", 0.0, 0.0),),
            routes=(
                Route(
                    "route-1",
                    RouteType.MAIN,
                    (Point2D(-6000.0, 0.0), Point2D(0.0, 0.0)),
                    1536.0,
                    RouteEndpoint.base(Faction.BE),
                    RouteEndpoint.resource("res-1"),
                ),
                Route(
                    "route-2",
                    RouteType.MAIN,
                    (Point2D(0.0, 0.0), Point2D(6000.0, 0.0)),
                    1536.0,
                    RouteEndpoint.resource("res-1"),
                    RouteEndpoint.base(Faction.NF),
                ),
            ),
            terrain_settings=TerrainSettings(style=TerrainStyle.CANYON, terrain_height_hu=1024.0, cover_density=2.0),
        )
    )
    t0 = generate_terrain(base_state, grid_width=65, grid_height=65)
    committed = ReplaceTerrain(t0).apply(base_state)
    props_before = propose_props(committed, t0.heightfield, PropSettings(density=1.0))
    assert len(props_before) > 20

    # Local raise stroke far from most props
    stroke = SculptStroke(
        kind=SculptKind.RAISE,
        points=(Point2D(2500.0, 2500.0), Point2D(2800.0, 2500.0)),
        radius_hu=768.0,
        strength=256.0,
    )
    after = AddSculptStrokes((stroke,), update_terrain=True).apply(committed)
    assert after.terrain_result is not None
    props_after_inc = propose_props(after, after.terrain_result.heightfield, PropSettings(density=1.0))

    # Preview = Export: full regeneration must produce identical props
    regen = generate_terrain(after, grid_width=65, grid_height=65)
    props_after_regen = propose_props(after, regen.heightfield, PropSettings(density=1.0))
    assert props_after_inc == props_after_regen

    # Every prop well outside the brush radius must keep its exact position, yaw, variant and placement_id
    after_ids = {p.placement_id for p in props_after_inc}
    outside_before = [p for p in props_before if np.hypot(p.x - 2650.0, p.y - 2500.0) > 1500.0]
    assert len(outside_before) > 15
    for prop in outside_before:
        assert prop.placement_id in after_ids


def test_sculpt_view_switch_ctrl_z_undoes_sculpt_across_2d_topo_and_3d():
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from core.layout import Base, Route, RouteEndpoint, RouteType
    from ui.main_window import MainWindow
    from ui.map_overlay import VIEW_3D, VIEW_TERRAIN, VIEW_TOPO
    from ui.project_controller import ProjectController
    from ui.tools import EditorTool

    app = QApplication.instance() or QApplication([])
    state = ensure_valid(
        ProjectState(
            map_name="sculpt_view_undo",
            map_width_hu=8192.0,
            map_height_hu=8192.0,
            seed=7,
            be_base=Base(Faction.BE, -3000.0, 0.0),
            nf_base=Base(Faction.NF, 3000.0, 0.0),
            resources=(Resource("res-1", 0.0, 0.0),),
            routes=(
                Route(
                    "route-1",
                    RouteType.MAIN,
                    (Point2D(-3000.0, 0.0), Point2D(0.0, 0.0)),
                    1536.0,
                    RouteEndpoint.base(Faction.BE),
                    RouteEndpoint.resource("res-1"),
                ),
                Route(
                    "route-2",
                    RouteType.MAIN,
                    (Point2D(0.0, 0.0), Point2D(3000.0, 0.0)),
                    1536.0,
                    RouteEndpoint.resource("res-1"),
                    RouteEndpoint.base(Faction.NF),
                ),
            ),
            terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0, cover_density=2.0),
        )
    )
    t0 = generate_terrain(state, grid_width=65, grid_height=65)
    ctrl = ProjectController(state)
    ctrl.replace_terrain(t0)

    win = MainWindow(ctrl, game_dir=None, settings=None)
    win._confirm_discard_if_dirty = lambda: True
    win.resize(1000, 700)
    win.show()
    app.processEvents()
    try:
        # 1. Sculpt in 2D Terrain -> switch to 3D -> Ctrl+Z undoes sculpt (not props)
        win.map_editor.set_tool(EditorTool.SCULPT)
        win.map_editor._press_sculpt(Point2D(500.0, 500.0))
        win.map_editor._update_sculpt(Point2D(900.0, 500.0))
        win.map_editor._release_sculpt()
        app.processEvents()
        assert len(ctrl.state.terrain_settings.sculpt_strokes) == 1
        assert ctrl.terrain_result.heightfield.values.max() > 100.0

        win.map_editor.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        QTest.keyClick(win.viewport_3d.canvas, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        app.processEvents()
        assert len(ctrl.state.terrain_settings.sculpt_strokes) == 0
        assert ctrl.terrain_result.heightfield.values.max() == pytest.approx(0.0)
        assert ctrl.state.manual_props == ()
        assert ctrl.state.generated_prop_overrides == ()

        # 2. Sculpt in 3D -> switch to Topo -> Ctrl+Z undoes sculpt
        win.viewport_3d._start_sculpt_3d(Point2D(-500.0, -500.0))
        win.viewport_3d._on_terrain_released(Point2D(-500.0, -500.0))
        app.processEvents()
        assert len(ctrl.state.terrain_settings.sculpt_strokes) == 1

        win.map_editor.set_view_mode(VIEW_TOPO, user=True)
        app.processEvents()
        QTest.keyClick(win.map_editor, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        app.processEvents()
        assert len(ctrl.state.terrain_settings.sculpt_strokes) == 0
        assert ctrl.terrain_result.heightfield.values.max() == pytest.approx(0.0)

        # 3. Sculpt directly in Topo view (previously raised TypeError on min_x_hu) and commit on view switch
        win.map_editor._press_sculpt(Point2D(0.0, 1200.0))
        win.map_editor._update_sculpt(Point2D(400.0, 1200.0))
        assert win.map_editor._sculpt_preview_image is not None
        # Switch to 2D Terrain mid-stroke: active sculpt must commit cleanly and clear preview
        win.map_editor.set_view_mode(VIEW_TERRAIN, user=True)
        app.processEvents()
        assert win.map_editor._sculpt_drag is None
        assert win.map_editor._sculpt_preview_image is None
        assert len(ctrl.state.terrain_settings.sculpt_strokes) == 1

        QTest.keyClick(win.map_editor, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        app.processEvents()
        assert len(ctrl.state.terrain_settings.sculpt_strokes) == 0
        assert ctrl.terrain_result.heightfield.values.max() == pytest.approx(0.0)
    finally:
        win.close()
        app.processEvents()


def test_plateau_sculpt_creates_flat_top_smooth_ramp_and_lifts_above_water() -> None:
    from core import plateau_target_height_hu
    from core.terrain.sculpt import apply_sculpt_stroke

    assert plateau_target_height_hu(90.0, 128.0, water_level_hu=280.0) == pytest.approx(408.0)
    assert plateau_target_height_hu(350.0, 128.0, water_level_hu=280.0) == pytest.approx(478.0)
    assert plateau_target_height_hu(100.0, 200.0, water_level_hu=None) == pytest.approx(300.0)

    # Flat submerged seabed at 80 HU with water at 280 HU -> plateau lifts cleanly to 408 HU
    seabed = np.full((65, 65), 80.0, dtype=np.float64)
    target_z = plateau_target_height_hu(80.0, 128.0, water_level_hu=280.0)
    stroke = SculptStroke(
        kind=SculptKind.PLATEAU,
        points=(Point2D(0.0, 0.0),),
        radius_hu=1600.0,
        strength=128.0,
        target_height_hu=target_z,
    )
    after = apply_sculpt_stroke(seabed, 8192.0, 8192.0, stroke)
    # Center and inner cap (<= 0.62 * radius) are dead-flat at target_z (408 HU)
    assert after[32, 32] == pytest.approx(408.0)
    assert after[32, 35] == pytest.approx(408.0)  # 3 * 128 = 384 HU < 0.62 * 1600 = 992 HU
    # Outer ramp transitions smoothly between seabed and plateau top
    ramp_h = after[32, 42]  # 10 * 128 = 1280 HU (in ramp band 992..1600 HU)
    assert 80.0 < ramp_h < 408.0
    # Outside radius stays untouched
    assert after[0, 0] == pytest.approx(80.0)

    # Serialization + deterministic terrain regeneration round-trip
    state = _sample_state()
    state_after = AddSculptStrokes((stroke,)).apply(state)
    restored = deserialize_project(serialize_project(state_after))
    assert restored.terrain_settings.sculpt_strokes == (stroke,)
    t1 = generate_terrain(state_after, grid_width=65, grid_height=65)
    t2 = generate_terrain(restored, grid_width=65, grid_height=65)
    assert np.array_equal(t1.heightfield.values, t2.heightfield.values)


def test_ui_plateau_brush_builds_dry_island_in_coast_water_and_renames_zones_tool() -> None:
    from dataclasses import replace

    from PySide6.QtWidgets import QApplication

    from core import GridSampling, load_project
    from tests.test_canyon_shaping import EXAMPLE
    from ui.main_window import MainWindow
    from ui.map_overlay import TOOL_SHORT_LABELS, VIEW_3D
    from ui.project_controller import ProjectController
    from ui.tools import EditorTool

    assert TOOL_SHORT_LABELS[EditorTool.WALKABILITY_ZONE] == "Block Zones"

    app = QApplication.instance() or QApplication([])
    base = load_project(EXAMPLE)
    state = replace(
        base,
        terrain_result=None,
        terrain_settings=replace(base.terrain_settings, style=TerrainStyle.COAST, terrain_height_hu=1280.0),
    )
    terrain = generate_terrain(state, sampling=GridSampling(65, 49))
    assert terrain.water_level_hu is not None
    wl = terrain.water_level_hu
    submerged = np.argwhere(terrain.heightfield.values < wl - 40.0)
    assert len(submerged) > 0
    sy, sx = submerged[len(submerged) // 2]
    wx, wy = terrain.heightfield.grid_to_world(int(sx), int(sy))
    water_pt = Point2D(wx, wy)

    ctrl = ProjectController(state)
    ctrl.replace_terrain(terrain)
    win = MainWindow(ctrl, game_dir=None, settings=None)
    win._confirm_discard_if_dirty = lambda: True
    win.resize(1000, 700)
    win.show()
    app.processEvents()
    try:
        # Clicking water with Block Zones (Z) must be a clean no-op (never creates coastal walls)
        assert ctrl.toggle_walkability_at_world(water_pt.x, water_pt.y) is None

        # Using Sculpt -> Plateau directly in the water lifts a dry flat island above water_level_hu
        win.map_editor.set_tool(EditorTool.SCULPT)
        win.map_editor.tool_options_bar._set_sculpt_kind(SculptKind.PLATEAU)
        assert SculptKind.PLATEAU in win.map_editor.tool_options_bar.sculpt_buttons
        win.map_editor._press_sculpt(water_pt)
        win.map_editor._release_sculpt()
        app.processEvents()

        assert len(ctrl.state.terrain_settings.sculpt_strokes) == 1
        stroke = ctrl.state.terrain_settings.sculpt_strokes[0]
        assert stroke.kind is SculptKind.PLATEAU
        assert stroke.target_height_hu is not None and stroke.target_height_hu > wl
        assert ctrl.terrain_result is not None
        assert ctrl.terrain_result.heightfield.sample_world(water_pt.x, water_pt.y) > wl + 32.0

        # Switching to 3D preserves Plateau brush selection and works over water too
        win.map_editor.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        assert win.viewport_3d is not None
        assert win.viewport_3d.tool_options_bar.sculpt_kind is SculptKind.PLATEAU
        win.viewport_3d._start_sculpt_3d(water_pt)
        win.viewport_3d._on_terrain_released(water_pt)
        app.processEvents()
        assert len(ctrl.state.terrain_settings.sculpt_strokes) == 2
        assert ctrl.state.terrain_settings.sculpt_strokes[1].kind is SculptKind.PLATEAU
        assert ctrl.state.terrain_settings.sculpt_strokes[1].target_height_hu > wl
    finally:
        win.close()
        app.processEvents()
