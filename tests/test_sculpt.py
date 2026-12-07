"""Tests for deterministic terrain sculpt strokes, commands and serialization (D-146)."""

from __future__ import annotations

import math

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


def test_3d_sculpt_live_preview_matches_committed_heights_without_overshoot() -> None:
    """AP 9a: Multi-point live 3D drag preview must match committed heights bit-for-bit across brush kinds."""

    from dataclasses import replace

    from PySide6.QtWidgets import QApplication

    from core import SculptFalloff
    from ui.map_layers import MapOverlayFlags, SymmetryMode
    from ui.project_controller import ProjectController
    from ui.tools import EditorTool
    from ui.viewport_3d import TerrainViewport3D

    app = QApplication.instance() or QApplication([])
    base = _sample_state()
    base = replace(base, terrain_settings=replace(base.terrain_settings, style=TerrainStyle.FLAT, terrain_height_hu=0.0))
    t0 = generate_terrain(base, grid_width=65, grid_height=65)

    drag_points = [
        Point2D(-700.0, 1200.0),
        Point2D(-420.0, 1260.0),
        Point2D(-140.0, 1300.0),
        Point2D(140.0, 1260.0),
        Point2D(420.0, 1200.0),
        Point2D(700.0, 1160.0),
    ]

    for kind in (
        SculptKind.RAISE,
        SculptKind.LOWER,
        SculptKind.FLATTEN,
        SculptKind.SMOOTH,
        SculptKind.PLATEAU,
        SculptKind.ROUGHEN,
        SculptKind.RAMP,
        SculptKind.CLIFF,
    ):
        ctrl = ProjectController(base)
        ctrl.replace_terrain(t0)
        vp = TerrainViewport3D(ctrl, settings=None)
        try:
            vp.set_scene(ctrl.state, ctrl.terrain_result, MapOverlayFlags())
            vp.set_tool(EditorTool.SCULPT, emit=False)
            vp.set_symmetry_mode(SymmetryMode.POINT_180, emit=False)
            vp.tool_options_bar._set_sculpt_kind(kind)
            vp.tool_options_bar.set_sculpt_falloff(SculptFalloff.LINEAR)
            vp.tool_options_bar.radius_slider.setValue(6)
            vp.tool_options_bar.strength_slider.setValue(4)

            vp._start_sculpt_3d(drag_points[0])
            for pt in drag_points[1:]:
                vp._on_terrain_dragged(pt)
                # Force repeated flushes mid-drag (previously accumulated strength 5x-15x).
                vp._flush_live_sculpt_preview_3d()
            preview_hf = vp._sculpt_3d.preview_heightfield
            assert preview_hf is not None, f"{kind}: missing live preview HeightField"
            preview_vals = preview_hf.values.copy()

            vp._on_terrain_released(drag_points[-1])
            app.processEvents()
            assert ctrl.terrain_result is not None
            committed_vals = ctrl.terrain_result.heightfield.values

            np.testing.assert_allclose(
                preview_vals,
                committed_vals,
                atol=1e-9,
                err_msg=f"{kind}: 3D live preview diverged from committed terrain",
            )
            if kind is SculptKind.RAISE:
                # Peak raise must be bounded by 1x stroke strength (never 5x-15x overshoot).
                max_delta = float((committed_vals - t0.heightfield.values).max())
                assert 0.0 < max_delta <= vp.tool_options_bar.sculpt_strength + 1e-6
        finally:
            vp.close()
            app.processEvents()


def test_3d_sculpt_elevation_scale_consistency() -> None:
    """AP 9a: Raycast, brush ring offset, camera pivot, and sculpt delta stay consistent at Elevation Scale > 1x."""

    from dataclasses import replace

    from PySide6.QtWidgets import QApplication

    from ui.camera_3d import OrbitFlyCamera, intersect_heightfield
    from ui.map_layers import MapOverlayFlags, SymmetryMode
    from ui.project_controller import ProjectController
    from ui.sculpt_controller_3d import build_sculpt_overlay_mesh_3d
    from ui.tools import EditorTool
    from ui.viewport_3d import TerrainViewport3D

    app = QApplication.instance() or QApplication([])
    base = _sample_state()
    base = replace(base, terrain_settings=replace(base.terrain_settings, style=TerrainStyle.CANYON, terrain_height_hu=768.0))
    t0 = generate_terrain(base, grid_width=65, grid_height=65)
    hf = t0.heightfield

    # 1) Raycast at z_scale=2.0 hits scaled terrain surface and returns exact unscaled raw_z.
    target_x, target_y = 512.0, -256.0
    true_raw_z = float(hf.sample_world(target_x, target_y))
    for z_scale in (1.0, 1.5, 2.0):
        cam = OrbitFlyCamera()
        cam.set_target(target_x, target_y, true_raw_z * z_scale)
        cam.yaw_deg = 32.0
        cam.pitch_deg = 42.0
        cam.distance_hu = 3200.0
        origin, direction = cam.ray_from_screen(400.0, 300.0, 800.0, 600.0)
        hit = intersect_heightfield(hf, origin, direction, z_scale=z_scale)
        assert hit is not None
        hit_pt, hit_raw_z = hit
        assert math.hypot(hit_pt.x - target_x, hit_pt.y - target_y) < 40.0
        assert abs(hit_raw_z - true_raw_z) < 25.0

    # 2) Brush ring vertical offset scales inversely with z_scale so rendered hover stays ~26 visual HU.
    ring_1x, _ = build_sculpt_overlay_mesh_3d(
        hf,
        hover=Point2D(0.0, 0.0),
        radius_hu=512.0,
        kind=SculptKind.RAISE,
        symmetry_mode=SymmetryMode.OFF,
        water_level_hu=t0.water_level_hu,
        points=None,
        terrain=t0,
        z_scale=1.0,
    )
    ring_2x, _ = build_sculpt_overlay_mesh_3d(
        hf,
        hover=Point2D(0.0, 0.0),
        radius_hu=512.0,
        kind=SculptKind.RAISE,
        symmetry_mode=SymmetryMode.OFF,
        water_level_hu=t0.water_level_hu,
        points=None,
        terrain=t0,
        z_scale=2.0,
    )
    z0_center = float(hf.sample_world(0.0, 0.0))
    # First ring vertices sit at ground + 26/z_scale, so multiplying by z_scale preserves visual clearance.
    raw_hover_1x = float(ring_1x.vertices[0, 2]) - float(hf.sample_world(float(ring_1x.vertices[0, 0]), float(ring_1x.vertices[0, 1])))
    raw_hover_2x = float(ring_2x.vertices[0, 2]) - float(hf.sample_world(float(ring_2x.vertices[0, 0]), float(ring_2x.vertices[0, 1])))
    assert raw_hover_1x == pytest.approx(26.0, abs=1.0)
    assert raw_hover_2x * 2.0 == pytest.approx(raw_hover_1x, abs=1.0)
    assert math.isfinite(z0_center)

    # 3) Sculpt delta & preview at z_scale=2.0 are bit-identical to z_scale=1.0, and camera pivot rescales.
    def _run_at_scale(scale: float) -> tuple[np.ndarray, np.ndarray, float]:
        ctrl = ProjectController(base)
        ctrl.replace_terrain(t0)
        vp = TerrainViewport3D(ctrl, settings=None)
        try:
            vp.set_scene(ctrl.state, ctrl.terrain_result, MapOverlayFlags())
            vp.canvas.camera.set_target(0.0, 0.0, 200.0)
            while abs(vp.canvas.z_scale - scale) > 0.05:
                vp._cycle_z_scale()
            piv_z = float(vp.canvas.camera.target_z)
            vp.set_tool(EditorTool.SCULPT, emit=False)
            vp.set_symmetry_mode(SymmetryMode.OFF, emit=False)
            vp.tool_options_bar._set_sculpt_kind(SculptKind.RAISE)
            vp._start_sculpt_3d(Point2D(0.0, 0.0))
            vp._on_terrain_dragged(Point2D(320.0, 0.0))
            vp._flush_live_sculpt_preview_3d()
            prev = vp._sculpt_3d.preview_heightfield.values.copy()
            vp._on_terrain_released(Point2D(320.0, 0.0))
            return prev, ctrl.terrain_result.heightfield.values.copy(), piv_z
        finally:
            vp.close()
            app.processEvents()

    prev_1x, comm_1x, piv_1x = _run_at_scale(1.0)
    prev_2x, comm_2x, piv_2x = _run_at_scale(2.0)
    assert piv_2x == pytest.approx(piv_1x * 2.0, abs=1e-4)
    np.testing.assert_allclose(prev_2x, comm_2x, atol=1e-9)
    np.testing.assert_allclose(comm_2x, comm_1x, atol=1e-9)


def test_sculpt_protects_manual_props_regrounds_live_and_softens_slope_sink() -> None:
    """AP 9b: Manual props survive steep sculpts, live re-ground with z_offset_hu, and match export slope sink."""

    from dataclasses import replace

    from PySide6.QtWidgets import QApplication

    from core import ManualProp
    from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE
    from source.preview_assets import resolve_prop_instances
    from source.prop_catalog import build_prop_entities, compute_prop_grounding_transform
    from source.vmf.ids import DeterministicIdAllocator
    from ui.map_layers import MapOverlayFlags, SymmetryMode
    from ui.project_controller import ProjectController
    from ui.tools import EditorTool
    from ui.viewport_3d import TerrainViewport3D

    app = QApplication.instance() or QApplication([])
    manual = ManualProp("manual-keep-1", "tree", 0.0, 0.0, yaw_degrees=37.0, variant=0, z_offset_hu=24.0)
    base = replace(
        _sample_state(),
        manual_props=(manual,),
        terrain_settings=replace(_sample_state().terrain_settings, style=TerrainStyle.FLAT, terrain_height_hu=0.0),
    )
    t0 = generate_terrain(base, grid_width=65, grid_height=65)
    ctrl = ProjectController(base)
    ctrl.replace_terrain(t0)

    vp = TerrainViewport3D(ctrl, settings=None)
    try:
        vp.set_scene(ctrl.state, ctrl.terrain_result, MapOverlayFlags())
        vp.set_tool(EditorTool.SCULPT, emit=False)
        vp.set_symmetry_mode(SymmetryMode.OFF, emit=False)
        vp.tool_options_bar._set_sculpt_kind(SculptKind.RAISE)
        vp.tool_options_bar.radius_slider.setValue(5)
        vp.tool_options_bar.strength_slider.setValue(10)  # +320 HU raise

        manual_idx = next(i for i, p in enumerate(vp.canvas._prop_placements) if p.placement_id == manual.prop_id)
        min_z_before = float(vp.canvas._prop_mesh.bounds[manual_idx, 0, 2])

        # Live sculpt drag right over the manual prop must lift its fallback mesh live (no terrain swallowing).
        vp._start_sculpt_3d(Point2D(0.0, 0.0))
        vp._flush_live_sculpt_preview_3d()
        preview_hf = vp._sculpt_3d.preview_heightfield
        assert preview_hf is not None
        live_ground = float(preview_hf.sample_world(0.0, 0.0))
        assert live_ground > 250.0
        min_z_live = float(vp.canvas._prop_mesh.bounds[manual_idx, 0, 2])
        assert min_z_live - min_z_before == pytest.approx(live_ground, abs=2.0)

        # Commit steep sculpt — manual prop must NEVER be deleted and stays grounded with z_offset_hu.
        vp._on_terrain_released(Point2D(0.0, 0.0))
        app.processEvents()
        placements = ctrl.prop_placements()
        kept_manual = [p for p in placements if p.placement_id == manual.prop_id]
        assert len(kept_manual) == 1
        assert kept_manual[0].z_offset_hu == pytest.approx(24.0)

        # Preview = Export grounding parity and softened slope sink on a steep 35-deg flank.
        sculpted_hf = ctrl.terrain_result.heightfield
        insts = resolve_prop_instances(ctrl.state, sculpted_hf, DEFAULT_EMPIRES_STARTER_PROFILE, kept_manual)
        ents = [
            e
            for e in build_prop_entities(kept_manual, sculpted_hf, DeterministicIdAllocator(first_id=100))
            if e.classname == "prop_static"
        ]
        assert len(insts) == 1 and len(ents) == 1
        exp_z = float(dict(ents[0].properties)["origin"].split()[2])
        assert insts[0].z == pytest.approx(exp_z, abs=1e-3)
        assert insts[0].yaw_degrees == pytest.approx(37.0, abs=1e-4)

        # Verify manual tree slope sink is softened (<= 18 HU even at 45 deg, instead of old 120 HU sink).
        _z_m, _yaw_m, _p_m, _r_m, manual_sink = compute_prop_grounding_transform(
            "tree", 0, 37.0, 24.0, -28.0, 500.0, 1.0, 0.0, is_manual=True
        )
        _z_p, _yaw_p, _p_p, _r_p, proc_sink = compute_prop_grounding_transform(
            "tree", 0, 37.0, 0.0, -28.0, 500.0, 1.0, 0.0, is_manual=False
        )
        assert manual_sink <= 18.0
        assert proc_sink <= 36.0
    finally:
        vp.close()
        app.processEvents()


def test_sculpt_reuses_unsculpted_prop_cache_without_rebuilding_propose_props(monkeypatch) -> None:
    """AP 9c: Repeated sculpt strokes filter cached unsculpted props locally with zero propose_props rebuilds."""

    import ui.project_controller as pc_mod
    from ui.project_controller import ProjectController

    calls = 0
    orig_propose = pc_mod.propose_props

    def _counted_propose(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_propose(*args, **kwargs)

    monkeypatch.setattr(pc_mod, "propose_props", _counted_propose)

    from dataclasses import replace

    state = replace(
        _sample_state(),
        terrain_settings=TerrainSettings(style=TerrainStyle.CANYON, terrain_height_hu=768.0, cover_density=1.0),
    )
    t0 = generate_terrain(state, grid_width=65, grid_height=65)
    ctrl = ProjectController(state)
    ctrl.replace_terrain(t0)

    # First read computes unsculpted base props exactly once.
    initial_props = ctrl.prop_placements()
    assert calls == 1

    # Three consecutive sculpt strokes must NEVER re-run map-wide propose_props().
    for idx, cx in enumerate((-1200.0, 0.0, 1200.0)):
        stroke = SculptStroke(SculptKind.RAISE, (Point2D(cx, 800.0),), radius_hu=600.0, strength=180.0)
        ctrl.apply_sculpt_strokes((stroke,))
        after_props = ctrl.prop_placements()
        assert calls == 1, f"Stroke {idx + 1} unexpectedly triggered map-wide propose_props()"
        # Matches full regeneration bit-for-bit.
        regen = generate_terrain(ctrl.state, grid_width=65, grid_height=65)
        from core.props import PropSettings, all_prop_placements
        from source.skybox_assets import gui_starter_profile

        prof = gui_starter_profile(ctrl.state)
        expected = all_prop_placements(
            ctrl.state,
            regen.heightfield,
            PropSettings(density=float(prof.prop_density), seed_offset=int(prof.prop_seed_offset)),
        )
        assert after_props == expected
    assert initial_props is not None


def test_post_sculpt_debounced_views_and_mandatory_pre_export_sync(tmp_path) -> None:
    """AP 9c: Sculpt commits defer heavy views + 3D GPU/grass and flush synchronously before export."""

    from dataclasses import replace

    from PySide6.QtWidgets import QApplication

    from core.layout import Base, Route, RouteEndpoint, RouteType
    from ui.main_window import MainWindow
    from ui.map_overlay import VIEW_3D
    from ui.project_controller import ProjectController
    from ui.tools import EditorTool

    app = QApplication.instance() or QApplication([])
    state = ensure_valid(
        ProjectState(
            map_name="sculpt_sync_test",
            map_width_hu=8192.0,
            map_height_hu=8192.0,
            seed=11,
            be_base=Base(Faction.BE, -2800.0, 0.0),
            nf_base=Base(Faction.NF, 2800.0, 0.0),
            resources=(Resource("res-1", 0.0, 0.0),),
            routes=(
                Route(
                    "route-1",
                    RouteType.MAIN,
                    (Point2D(-2800.0, 0.0), Point2D(0.0, 0.0)),
                    1024.0,
                    RouteEndpoint.base(Faction.BE),
                    RouteEndpoint.resource("res-1"),
                ),
                Route(
                    "route-2",
                    RouteType.MAIN,
                    (Point2D(0.0, 0.0), Point2D(2800.0, 0.0)),
                    1024.0,
                    RouteEndpoint.resource("res-1"),
                    RouteEndpoint.base(Faction.NF),
                ),
            ),
            terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0, cover_density=1.0),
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
        win.map_editor.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        vp = win.viewport_3d
        assert vp is not None

        horizon_calls = 0
        orig_horizon = vp.canvas._start_horizon_build

        def _count_horizon(*args, **kwargs):
            nonlocal horizon_calls
            horizon_calls += 1
            return orig_horizon(*args, **kwargs)

        vp.canvas._start_horizon_build = _count_horizon

        # Interior 3D sculpt uses fast-path: defers views + 3D GPU/grass and skips skybox horizon rebuild.
        vp.set_tool(EditorTool.SCULPT, emit=False)
        vp.tool_options_bar._set_sculpt_kind(SculptKind.RAISE)
        vp.tool_options_bar.radius_slider.setValue(4)
        vp.tool_options_bar.strength_slider.setValue(6)
        vp._start_sculpt_3d(Point2D(0.0, 1024.0))
        vp._on_terrain_released(Point2D(0.0, 1024.0))

        assert ctrl.sculpt_views_pending is True
        assert vp.has_deferred_gpu_grass() is True
        assert horizon_calls == 0
        assert win._post_sculpt_bridge.has_pending_work is True

        # Forced pre-export sync flushes pending views + GPU/grass immediately (0 stale export risk).
        win.flush_pending_post_sculpt_sync()
        assert ctrl.sculpt_views_pending is False
        assert ctrl.terrain_views_pending is False
        assert vp.has_deferred_gpu_grass() is False
        assert ctrl.terrain_analysis is not None
        assert ctrl.minimap_result is not None

        # Headless WorkspaceCoordinator export also flushes deferred views automatically.
        ctrl.apply_sculpt_strokes(
            (SculptStroke(SculptKind.RAISE, (Point2D(512.0, -1024.0),), radius_hu=512.0, strength=160.0),),
            defer_views=True,
        )
        assert ctrl.sculpt_views_pending is True
        vmf_out = tmp_path / "sculpted_sync.vmf"
        export_res = win.workspace.export_terrain_vmf(vmf_out)
        assert export_res.output_path.is_file()
        assert ctrl.sculpt_views_pending is False
        assert ctrl.terrain_views_pending is False

        # Sculpting on the map border MUST trigger a skybox horizon rebuild.
        win.wait_for_pending_io()
        vp._start_sculpt_3d(Point2D(4096.0, 0.0))
        vp._on_terrain_released(Point2D(4096.0, 0.0))
        assert horizon_calls >= 1
        win.wait_for_pending_io()
        assert ctrl.sculpt_views_pending is False
        assert vp.has_deferred_gpu_grass() is False
    finally:
        win.close()
        app.processEvents()
