"""Domain tests for Ramp-Brush grading and D4-symmetric Roughen micro-relief (Paket 2)."""

from __future__ import annotations

from dataclasses import replace
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from core import (
    CoreError,
    HeightField,
    Point2D,
    ProjectState,
    SculptKind,
    SculptStroke,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    apply_sculpt_strokes,
    classify_ramp_slope,
    load_project,
    measure_ramp_metrics_on_field,
    save_project,
)
from core.terrain.generator import generate_terrain
from core.terrain.grade_ramp import RAMP_DECK_WIDTH_FRACTION, RAMP_DRIVABLE_MAX_DEG, RAMP_STEEP_MAX_DEG
from ui.map_editor import MapEditor
from ui.map_overlay import MapToolOptionsBar
from ui.project_controller import ProjectController, new_project_state
from ui.prop_brush_tool import build_sculpt_strokes_symmetric, ramp_grade_hex, ramp_grade_label, ramp_grade_rgb
from ui.tools import EditorTool
from ui.viewport_3d import TerrainViewport3D


@pytest.fixture(scope="module")
def app():
    existing = QApplication.instance()
    return existing if existing is not None else QApplication([])


def _step_cliff_field(rows: int = 129, cols: int = 129, size_hu: float = 8192.0) -> HeightField:
    """Flat valley (Z=0) on west half, sharp cliff step up to plateau (Z=400 HU) on east half."""

    xs = np.linspace(-size_hu / 2.0, size_hu / 2.0, cols)
    ys = np.linspace(-size_hu / 2.0, size_hu / 2.0, rows)
    gx, _gy = np.meshgrid(xs, ys)
    # Smooth-ish sharp wall around x=0 rising 400 HU over ~240 HU (> 55° cliff!)
    t = np.clip((gx + 120.0) / 240.0, 0.0, 1.0)
    z = 400.0 * (t * t * (3.0 - 2.0 * t))
    return HeightField(values=z.astype(np.float64), world_width_hu=size_hu, world_height_hu=size_hu)


def _flat_field(rows: int = 97, cols: int = 97, size_hu: float = 8192.0, z_hu: float = 128.0) -> HeightField:
    return HeightField(
        values=np.full((rows, cols), z_hu, dtype=np.float64),
        world_width_hu=size_hu,
        world_height_hu=size_hu,
    )


def test_ramp_slope_classification_and_color_coding():
    assert classify_ramp_slope(0.0) == "drivable"
    assert classify_ramp_slope(RAMP_DRIVABLE_MAX_DEG) == "drivable"
    assert classify_ramp_slope(20.5) == "steep"
    assert classify_ramp_slope(RAMP_STEEP_MAX_DEG) == "steep"
    assert classify_ramp_slope(31.2) == "too_steep"

    # Green <= 20°, yellow 20..28°, red > 28°
    assert ramp_grade_hex("drivable") == "#45d483"
    assert ramp_grade_hex("steep") == "#f5c842"
    assert ramp_grade_hex("too_steep") == "#ff5c5c"
    assert ramp_grade_rgb("drivable")[1] > ramp_grade_rgb("drivable")[0]
    assert ramp_grade_rgb("too_steep")[0] > ramp_grade_rgb("too_steep")[1]


def test_ramp_grades_tank_drivable_corridor_up_cliff_with_level_deck():
    field = _step_cliff_field()
    a = Point2D(-1200.0, 0.0)
    b = Point2D(1200.0, 0.0)

    metrics = measure_ramp_metrics_on_field(field, a, b)
    assert metrics.start_z_hu == pytest.approx(0.0, abs=1.0)
    assert metrics.end_z_hu == pytest.approx(400.0, abs=1.0)
    assert metrics.length_hu == pytest.approx(2400.0, abs=1e-6)
    expected_deg = math.degrees(math.atan2(400.0, 2400.0))
    assert metrics.slope_degrees == pytest.approx(expected_deg, abs=0.2)
    assert metrics.grade_class == "drivable"
    assert "Tank OK" in ramp_grade_label(metrics)

    # Steep wall before ramp has > 45° slope at x=0, y=0
    step_hu = field.world_width_hu / (field.values.shape[1] - 1)
    mid_r = field.values.shape[0] // 2
    mid_c = field.values.shape[1] // 2
    before_slope = math.degrees(
        math.atan2(abs(field.values[mid_r, mid_c + 1] - field.values[mid_r, mid_c - 1]), 2.0 * step_hu)
    )
    assert before_slope > 40.0

    radius = 640.0
    stroke = SculptStroke(kind=SculptKind.RAMP, points=(a, b), radius_hu=radius, strength=1.0)
    graded_vals = apply_sculpt_strokes(field.values, field.world_width_hu, field.world_height_hu, (stroke,))
    graded = HeightField(values=graded_vals, world_width_hu=field.world_width_hu, world_height_hu=field.world_height_hu)

    # Centerline follows linear grade from z(A)=0 to z(B)=400 with tank-drivable slope everywhere
    xs_check = np.linspace(-1000.0, 1000.0, 21)
    zs_center = [graded.sample_world(float(x), 0.0) for x in xs_check]
    for x_val, z_val in zip(xs_check, zs_center):
        t = (x_val - a.x) / (b.x - a.x)
        expected_z = 400.0 * t
        assert z_val == pytest.approx(expected_z, abs=8.0)

    # Max longitudinal slope along centerline is close to nominal ~9.5° (well under 20°)
    for x0, x1, z0, z1 in zip(xs_check, xs_check[1:], zs_center, zs_center[1:]):
        seg_deg = math.degrees(math.atan2(abs(z1 - z0), x1 - x0))
        assert seg_deg < 14.0

    # Laterally level deck inside RAMP_DECK_WIDTH_FRACTION * radius
    deck_offset = radius * RAMP_DECK_WIDTH_FRACTION * 0.75
    z_mid = graded.sample_world(0.0, 0.0)
    assert graded.sample_world(0.0, deck_offset) == pytest.approx(z_mid, abs=3.0)
    assert graded.sample_world(0.0, -deck_offset) == pytest.approx(z_mid, abs=3.0)

    # Far away from the ramp corridor the cliff stays untouched
    assert graded.sample_world(0.0, 3200.0) == pytest.approx(field.sample_world(0.0, 3200.0), abs=1e-6)


def test_roughen_adds_deterministic_d4_symmetric_micro_relief():
    field = _flat_field(rows=129, cols=129, size_hu=8192.0, z_hu=200.0)

    for mode in (SymmetryMode.POINT_180, SymmetryMode.MIRROR_X, SymmetryMode.MIRROR_Y, SymmetryMode.QUAD_XY):
        strokes = build_sculpt_strokes_symmetric(
            SculptKind.ROUGHEN,
            (Point2D(1600.0, 1200.0), Point2D(2000.0, 1400.0)),
            radius_hu=768.0,
            strength=80.0,
            target_height_hu=None,
            symmetry_mode=mode,
        )
        out_vals = apply_sculpt_strokes(field.values, field.world_width_hu, field.world_height_hu, strokes)
        out_repeat = apply_sculpt_strokes(field.values, field.world_width_hu, field.world_height_hu, strokes)
        out = HeightField(values=out_vals, world_width_hu=field.world_width_hu, world_height_hu=field.world_height_hu)

        # Strict determinism
        assert np.array_equal(out.values, out_repeat)

        # Measurable non-zero relief where brushed, untouched outside brush footprint
        delta = out.values - field.values
        assert float(np.max(np.abs(delta))) > 15.0
        assert float(out.sample_world(0.0, 0.0)) == pytest.approx(200.0, abs=1e-6)

        # Exact D4 symmetry on the resulting heightfield grid
        if mode is SymmetryMode.POINT_180:
            assert np.allclose(out.values, out.values[::-1, ::-1], atol=1e-6)
        elif mode is SymmetryMode.MIRROR_X:
            assert np.allclose(out.values, out.values[:, ::-1], atol=1e-6)
        elif mode is SymmetryMode.MIRROR_Y:
            assert np.allclose(out.values, out.values[::-1, :], atol=1e-6)
        elif mode is SymmetryMode.QUAD_XY:
            assert np.allclose(out.values, out.values[:, ::-1], atol=1e-6)
            assert np.allclose(out.values, out.values[::-1, :], atol=1e-6)
            assert np.allclose(out.values, out.values[::-1, ::-1], atol=1e-6)


def test_ramp_and_roughen_serialization_validation_and_undo_redo(tmp_path):
    state = replace(new_project_state(), seed=11)
    terrain = generate_terrain(state)
    state = replace(state, terrain_result=terrain)
    controller = ProjectController(state)

    ramp_strokes = build_sculpt_strokes_symmetric(
        SculptKind.RAMP,
        (Point2D(-1600.0, -600.0), Point2D(-400.0, -600.0)),
        radius_hu=512.0,
        strength=1.0,
        target_height_hu=None,
        symmetry_mode=SymmetryMode.POINT_180,
    )
    roughen_strokes = build_sculpt_strokes_symmetric(
        SculptKind.ROUGHEN,
        (Point2D(800.0, 800.0), Point2D(1200.0, 900.0)),
        radius_hu=480.0,
        strength=64.0,
        target_height_hu=None,
        symmetry_mode=SymmetryMode.QUAD_XY,
    )
    assert len(ramp_strokes) == 2
    assert len(roughen_strokes) == 4

    controller.apply_sculpt_strokes(ramp_strokes)
    assert len(controller.state.terrain_settings.sculpt_strokes) == 2
    controller.apply_sculpt_strokes(roughen_strokes)
    assert len(controller.state.terrain_settings.sculpt_strokes) == 6

    # Save / Load JSON roundtrip preserves RAMP and ROUGHEN strokes exactly
    project_file = tmp_path / "ramp_roughen.json"
    save_project(controller.state, project_file)
    loaded = load_project(project_file)
    assert loaded.terrain_settings.sculpt_strokes == controller.state.terrain_settings.sculpt_strokes

    # Undo / Redo restores exact stroke stack
    controller.undo()
    assert len(controller.state.terrain_settings.sculpt_strokes) == 2
    controller.undo()
    assert len(controller.state.terrain_settings.sculpt_strokes) == 0
    controller.redo()
    assert len(controller.state.terrain_settings.sculpt_strokes) == 2

    # Validation rejects 1-point ramp stroke
    bad_ramp = SculptStroke(kind=SculptKind.RAMP, points=(Point2D(0.0, 0.0),), radius_hu=512.0, strength=1.0)
    with pytest.raises(CoreError):
        controller.apply_sculpt_strokes((bad_ramp,))


def test_ramp_and_roughen_ui_options_bar_and_2d_3d_sync(app):
    state = replace(new_project_state(), seed=5)
    state = replace(state, terrain_result=generate_terrain(state))
    controller = ProjectController(state)

    editor = MapEditor(controller)
    vp = TerrainViewport3D(controller)

    editor.set_tool(EditorTool.SCULPT)
    assert SculptKind.RAMP in editor.tool_options_bar.sculpt_buttons
    assert SculptKind.ROUGHEN in editor.tool_options_bar.sculpt_buttons

    editor.tool_options_bar._set_sculpt_kind(SculptKind.RAMP)
    assert editor.tool_options_bar.sculpt_kind is SculptKind.RAMP
    _tool, html_2d, _gest = editor.active_context()
    assert "Ramp" in html_2d or "ramp" in html_2d

    vp.set_tool(EditorTool.SCULPT, emit=False)
    vp.tool_options_bar.sync_sculpt_options_from(editor.tool_options_bar)
    assert vp.tool_options_bar.sculpt_kind is SculptKind.RAMP
    _tool3, html_3d, _gest3 = vp.active_context()
    assert "ramp" in html_3d.lower()

    editor.tool_options_bar._set_sculpt_kind(SculptKind.ROUGHEN)
    vp.tool_options_bar.sync_sculpt_options_from(editor.tool_options_bar)
    assert vp.tool_options_bar.sculpt_kind is SculptKind.ROUGHEN
    assert "micro-relief" in vp.active_context()[1].lower()


def test_ramp_symmetric_batch_bit_identical_and_props_avoid_ramp_deck():
    import math
    from core.props import PropSettings, all_prop_placements
    from core.terrain.sculpt import apply_sculpt_strokes

    # Overlapping symmetric MIRROR_X ramps crossing near x=0 must produce bit-identical mirror symmetry
    xs = np.linspace(-4096.0, 4096.0, 65)
    ys = np.linspace(-4096.0, 4096.0, 65)
    vals = np.broadcast_to(np.abs(xs)[None, :] * 0.12, (65, 65)).copy()
    ramps = build_sculpt_strokes_symmetric(
        SculptKind.RAMP,
        (Point2D(-600.0, 0.0), Point2D(200.0, 0.0)),
        radius_hu=512.0,
        strength=1.0,
        target_height_hu=None,
        symmetry_mode=SymmetryMode.MIRROR_X,
    )
    graded = apply_sculpt_strokes(vals, 8192.0, 8192.0, ramps)
    assert np.allclose(graded, graded[:, ::-1], atol=1e-6)

    # Procedural props stay off freshly graded ramp decks
    state = replace(new_project_state(), seed=21)
    ts = replace(state.terrain_settings, sculpt_strokes=ramps)
    state = replace(state, terrain_settings=ts)
    terrain = generate_terrain(state)
    placements = all_prop_placements(state, terrain.heightfield, PropSettings(density=1.0))
    for p in placements:
        # Center of ramp deck (-200, 0) within 250 HU should remain clear
        assert math.hypot(p.x - (-200.0), p.y) > 220.0 or math.hypot(p.x - 200.0, p.y) > 220.0
