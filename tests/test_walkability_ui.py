"""D-103 preview/UI tests: overlay pixels, click-to-override rule, binding.

The pure helpers in ``ui.walkability_view`` are tested on a synthetic raster
without Qt.  The Qt binding tests run offscreen against a real generated
terrain.
"""

from __future__ import annotations

import os
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from core import HeightField, Point2D, TerrainStyle, WalkabilityMode, WalkabilityOverride, WalkabilityResult, generate_terrain
from core.terrain.walkability import enforce_walkability
from tests.fixtures.project import phase1_project
from ui.walkability_view import (
    fit_rect,
    grid_point_at,
    heightfield_walkability_rgba,
    walkability_overlay_options,
    walkability_overlay_rgba,
    walkability_summary_line,
    zone_override_after_click,
)

WORLD = 1024.0
N = 17  # 64 HU spacing
PLAY_ANCHOR = Point2D(-448.0, -448.0)  # grid vertex (1, 1): on the flat base


def _raw_values() -> np.ndarray:
    """Flat base with a raised 6x6 plateau (zone) and a lower 4x4 basin (walkable zone)."""

    values = np.zeros((N, N))
    # 40 HU over one 64 HU cell: grade 0.625 is above the 30 degree intent slope
    # (separate zone) but below the nav limit, so closing the zone raises its rim.
    values[4:10, 4:10] = 40.0
    values[11:15, 11:15] = -40.0
    return values


def _synthetic():
    heights, walkability = enforce_walkability(_raw_values(), WORLD, WORLD, anchor_points=(PLAY_ANCHOR,))
    return HeightField(heights, WORLD, WORLD), walkability


def _zone_grid_point(walkability, *, unwalkable: bool) -> tuple[int, int]:
    labels = walkability.zone_labels
    for zone in walkability.zones:
        if zone.walkable == (not unwalkable):
            ys, xs = np.nonzero(labels == zone.zone_id)
            return int(xs[0]), int(ys[0])
    raise AssertionError("expected zone not found")


def test_overlay_colors_follow_zone_walkability_and_play_area_stays_clear() -> None:
    _, walkability = _synthetic()
    rgba = walkability_overlay_rgba(walkability)
    assert rgba.shape == (N, N, 4) and rgba.dtype == np.uint8
    labels = walkability.zone_labels
    play = labels < 0
    assert np.all(rgba[play, 3] == 0), "play area must stay untouched"

    unwalkable_zone = np.isin(labels, [z.zone_id for z in walkability.zones if not z.walkable])
    walkable_zone = np.isin(labels, [z.zone_id for z in walkability.zones if z.walkable])
    assert unwalkable_zone.any() and walkable_zone.any()
    # Unwalkable: red tint; walkable non-play: blue tint.
    assert np.all(rgba[unwalkable_zone, 0] > rgba[unwalkable_zone, 2])
    assert np.all(rgba[walkable_zone, 2] > rgba[walkable_zone, 0])
    # Hatching: some unwalkable vertices are stronger than the base tint.
    alphas = set(np.unique(rgba[unwalkable_zone, 3]).tolist())
    assert len(alphas) == 2, "unwalkable zones must be hatched"


def test_overlay_is_empty_without_zones() -> None:
    labels = np.full((N, N), -1, dtype=np.int32)
    empty = WalkabilityResult(zones=(), zone_labels=labels, play_vertex_count=N * N)
    assert not walkability_overlay_rgba(empty).any()


def test_click_on_unwalkable_plateau_adds_reopening_override() -> None:
    field, walkability = _synthetic()
    gx, gy = _zone_grid_point(walkability, unwalkable=True)
    result = zone_override_after_click((), walkability, field, gx, gy)
    assert result is not None and len(result) == 1
    x, y, walkable = result[0]
    assert walkable is True
    assert (x, y) == field.grid_to_world(gx, gy)


def test_click_on_walkable_basin_adds_blocking_override() -> None:
    field, walkability = _synthetic()
    gx, gy = _zone_grid_point(walkability, unwalkable=False)
    result = zone_override_after_click((), walkability, field, gx, gy)
    assert result is not None and result[-1][2] is False


def test_click_on_play_area_is_rejected() -> None:
    field, walkability = _synthetic()
    assert walkability.zone_at(1, 1) is None
    assert zone_override_after_click((), walkability, field, 1, 1) is None
    assert zone_override_after_click((), walkability, field, N, 0) is None


def test_existing_override_in_same_zone_is_replaced_others_kept() -> None:
    field, walkability = _synthetic()
    gx, gy = _zone_grid_point(walkability, unwalkable=True)
    plateau_zone = walkability.zone_at(gx, gy).zone_id
    # Another override point inside the same plateau (different vertex) and one in the basin.
    inside = field.grid_to_world(gx + 1, gy)
    basin_gx, basin_gy = _zone_grid_point(walkability, unwalkable=False)
    basin_point = field.grid_to_world(basin_gx, basin_gy)
    existing = (
        (inside[0], inside[1], False),
        (basin_point[0], basin_point[1], False),
    )
    result = zone_override_after_click(existing, walkability, field, gx, gy)
    assert result is not None
    assert (basin_point[0], basin_point[1], False) in result
    assert inside not in [(x, y) for x, y, _ in result]
    assert result[-1][2] is True
    assert walkability.zone_at(gx, gy).zone_id == plateau_zone


def test_reopened_plateau_changes_enforced_heights_after_regeneration() -> None:
    """The click result, fed back to the generator, reopens the zone and changes the heights."""

    field, walkability = _synthetic()
    gx, gy = _zone_grid_point(walkability, unwalkable=True)
    overrides = zone_override_after_click((), walkability, field, gx, gy)
    closed_heights = field.values
    reopened_heights, reopened = enforce_walkability(
        _raw_values(),
        WORLD,
        WORLD,
        anchor_points=(PLAY_ANCHOR,),
        overrides=tuple(WalkabilityOverride(x, y, w) for x, y, w in overrides),
    )
    assert any(zone.source == "override" and zone.walkable for zone in reopened.zones)
    assert not np.array_equal(reopened_heights, closed_heights)


def test_fit_and_hit_test_match_aspect_fit() -> None:
    assert fit_rect(200, 100, 17, 17) == (50, 0, 100, 100)
    assert grid_point_at(200, 100, 17, 17, 50, 0) == (0, 0)
    assert grid_point_at(200, 100, 17, 17, 149, 99) == (16, 16)
    assert grid_point_at(200, 100, 17, 17, 10, 50) is None
    assert grid_point_at(200, 100, 17, 17, 150, 100) is None


def test_summary_line_reports_counts_raise_and_source_split() -> None:
    _, walkability = _synthetic()
    unwalkable = [z for z in walkability.zones if not z.walkable]
    raised = sum(z.raised_vertices for z in walkability.zones)
    max_raise = max(z.max_raise_hu for z in walkability.zones)
    line = walkability_summary_line(walkability)
    auto = sum(1 for z in unwalkable if z.source == "auto")
    override = sum(1 for z in unwalkable if z.source == "override")
    assert f"({auto} auto / {override} override)" in line
    assert line.startswith(f"Walkability: {len(walkability.zones)} zones, {len(unwalkable)} unwalkable (")
    assert f"raised vertices {raised}, max raise {max_raise:.2f} HU" in line


def _generated_terrain_controller():
    from ui import ProjectController

    base = phase1_project()
    # CANYON produces a plateau and an unwalkable rim; HILLS has no zones.
    state = replace(
        base,
        terrain_settings=replace(base.terrain_settings, style=TerrainStyle.CANYON, walkability_mode=WalkabilityMode.AUTO),
    )
    controller = ProjectController(state)
    controller.replace_terrain(generate_terrain(controller.generation_state))
    return controller


def test_settings_checkbox_sets_walkability_mode_through_controller() -> None:
    from PySide6.QtWidgets import QApplication

    from ui.terrain_panel import TerrainSettingsPanel

    app = QApplication.instance() or QApplication([])
    controller = _generated_terrain_controller()
    panel = TerrainSettingsPanel(controller)
    panel.set_state(controller.draft_state)
    assert panel.walkability_checkbox.isChecked()
    panel.walkability_checkbox.setChecked(False)
    app.processEvents()
    # The change is a generation input: it lands in the draft and marks the
    # retained terrain stale until the user regenerates (committed state unchanged).
    assert controller.draft_state.terrain_settings.walkability_mode is WalkabilityMode.OFF
    assert controller.terrain_generation_pending
    panel.walkability_checkbox.setChecked(True)
    app.processEvents()
    assert controller.draft_state.terrain_settings.walkability_mode is WalkabilityMode.AUTO


def test_click_on_committed_zone_toggles_override_through_controller() -> None:
    controller = _generated_terrain_controller()
    terrain = controller.state.terrain_result
    assert terrain is not None and terrain.walkability is not None
    gx, gy = _zone_grid_point(terrain.walkability, unwalkable=True)
    play_ys, play_xs = np.nonzero(terrain.walkability.zone_labels < 0)
    assert controller.toggle_walkability_zone(int(play_xs[0]), int(play_ys[0])) is None  # play area
    assert controller.toggle_walkability_zone(gx, gy) is not None
    overrides = controller.draft_state.terrain_settings.walkability_overrides
    assert len(overrides) == 1 and overrides[0][2] is True
    assert controller.terrain_generation_pending  # stale until regenerated


def test_preview_click_emits_vertex_only_when_overlay_visible_and_enabled() -> None:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from ui.terrain_panel import TerrainPreviewWidget

    app = QApplication.instance() or QApplication([])
    controller = _generated_terrain_controller()
    terrain = controller.state.terrain_result
    gx, gy = _zone_grid_point(terrain.walkability, unwalkable=True)
    rows, columns = terrain.heightfield.values.shape
    widget = TerrainPreviewWidget()
    widget.resize(1200, 1200)  # several pixels per grid vertex, so the centre click is unambiguous
    widget.set_terrain(terrain)
    values = terrain.heightfield.values
    grayscale = np.rint((values - values.min()) / (values.max() - values.min()) * 255).astype(np.uint8)
    height_image = widget._height_image(terrain)
    for row in (0, rows // 2, rows - 1):
        assert height_image.pixelColor(gx, row).red() == grayscale[rows - 1 - row, gx]
    received: list[tuple[int, int]] = []
    widget.zone_clicked.connect(lambda x, y: received.append((x, y)))

    x0, y0, width, height = fit_rect(widget.width(), widget.height(), columns, rows)
    display_row = rows - 1 - gy
    point = QPoint(int(x0 + (gx + 0.5) * width / columns), int(y0 + (display_row + 0.5) * height / rows))
    overlay = widget._walkability_overlay(terrain)
    assert overlay.pixelColor(gx, display_row).alpha() > 0

    QTest.mouseClick(widget, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
    assert received == [], "overlay hidden: no click reaches the controller"
    widget.set_overlay_visible(True)
    QTest.mouseClick(widget, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
    assert received == [], "click disabled while terrain is stale or busy"
    widget.set_click_enabled(True)
    QTest.mouseClick(widget, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
    assert received == [(gx, gy)]
    app.processEvents()


def test_block_zones_tool_options_bar_paint_unblock_auto_reset_2d_and_3d() -> None:
    from PySide6.QtWidgets import QApplication

    from core import WalkabilityBrushStroke
    from ui.map_editor import MapEditor
    from ui.tools import EditorTool
    from ui.viewport_3d import TerrainViewport3D

    app = QApplication.instance() or QApplication([])
    controller = _generated_terrain_controller()
    editor = MapEditor(controller)
    editor.refresh()
    editor.set_tool(EditorTool.WALKABILITY_ZONE)

    bar = editor.tool_options_bar
    assert not bar.isHidden()
    assert not bar.walkability_container.isHidden()
    assert bar.walkability_brush_mode == "block"
    assert bar.walkability_auto_button.isChecked() is True
    assert bar.clear_walkability_button.isEnabled() is False

    # Paint a free blocked brush stroke through controller, commit regeneration, and verify Reset + Undo.
    stroke = WalkabilityBrushStroke(blocked=True, points=(Point2D(0.0, 0.0), Point2D(512.0, 0.0)), radius_hu=768.0)
    controller.add_walkability_brush_strokes((stroke,))
    controller.replace_terrain(generate_terrain(controller.generation_state))
    editor.refresh()
    assert len(controller.state.terrain_settings.walkability_brush_strokes) == 1
    assert bar.clear_walkability_button.isEnabled() is True

    # Syncing to 3D viewport mirrors Block Zones mode, brush size, and Auto toggle.
    bar.walkability_buttons["unblock"].click()
    bar.adjust_walkability_radius(2)
    vp = TerrainViewport3D(controller)
    vp.tool_options_bar.sync_sculpt_options_from(bar)
    assert vp.tool_options_bar.walkability_brush_mode == "unblock"
    assert vp.tool_options_bar.walkability_radius_hu == bar.walkability_radius_hu

    # Clear button removes all manual edits cleanly and Undo restores the committed stroke.
    bar.clear_walkability_button.click()
    assert controller.draft_state.terrain_settings.walkability_brush_strokes == ()
    controller.replace_terrain(generate_terrain(controller.generation_state))
    assert controller.state.terrain_settings.walkability_brush_strokes == ()
    controller.undo()
    assert len(controller.state.terrain_settings.walkability_brush_strokes) == 1

    # Toggling Auto rim switches WalkabilityMode to OFF cleanly.
    bar.walkability_auto_button.click()
    assert controller.draft_state.terrain_settings.walkability_mode is WalkabilityMode.OFF
    vp.close()
    editor.close()
    app.processEvents()


def test_walkability_overlay_hides_auto_walkable_basins_unless_toggling() -> None:
    """Auto-detected walkable basins stay clear in Block/Unblock mode; reopened overrides stay blue."""

    field, walkability = _synthetic()
    labels = walkability.zone_labels
    unwalkable_zone = np.isin(labels, [z.zone_id for z in walkability.zones if not z.walkable])
    auto_walkable_zone = np.isin(labels, [z.zone_id for z in walkability.zones if z.walkable and z.source == "auto"])
    assert unwalkable_zone.any() and auto_walkable_zone.any()

    # Viewport default (include_auto_walkable=False): red blocked zones visible, auto basins transparent!
    rgba_default = walkability_overlay_rgba(walkability, include_auto_walkable=False)
    assert np.all(rgba_default[unwalkable_zone, 3] > 0)
    assert np.all(rgba_default[auto_walkable_zone, 3] == 0)

    # Explicitly reopened plateau (source == "override", walkable == True) stays visible in blue.
    gx, gy = _zone_grid_point(walkability, unwalkable=True)
    overrides = zone_override_after_click((), walkability, field, gx, gy)
    _, reopened = enforce_walkability(
        _raw_values(),
        WORLD,
        WORLD,
        anchor_points=(PLAY_ANCHOR,),
        overrides=tuple(WalkabilityOverride(x, y, w) for x, y, w in overrides),
    )
    override_mask = np.isin(
        reopened.zone_labels, [z.zone_id for z in reopened.zones if z.walkable and z.source == "override"]
    )
    auto_basin_mask = np.isin(
        reopened.zone_labels, [z.zone_id for z in reopened.zones if z.walkable and z.source == "auto"]
    )
    rgba_reopened = walkability_overlay_rgba(reopened, include_auto_walkable=False)
    assert override_mask.any() and auto_basin_mask.any()
    assert np.all(rgba_reopened[override_mask, 2] > rgba_reopened[override_mask, 0])
    assert np.all(rgba_reopened[override_mask, 3] > 0)
    assert np.all(rgba_reopened[auto_basin_mask, 3] == 0)

    # Slope fallback leaves flat playable terrain transparent by default.
    flat = HeightField(np.zeros((N, N), dtype=np.float64), WORLD, WORLD)
    assert np.all(heightfield_walkability_rgba(flat)[..., 3] == 0)


def test_zones_tool_auto_overlay_clears_when_switching_tools_2d_and_3d() -> None:
    """Clicking Zones shows the overlay temporarily without sticking ON after switching tools."""

    from PySide6.QtWidgets import QApplication

    from ui.map_editor import MapEditor
    from ui.map_layers import MapOverlayFlags
    from ui.tools import EditorTool
    from ui.viewport_3d import TerrainViewport3D

    app = QApplication.instance() or QApplication([])
    controller = _generated_terrain_controller()
    editor = MapEditor(controller)
    editor.refresh()
    vp = TerrainViewport3D(controller)
    vp.set_scene(controller.state, controller.terrain_result, editor.overlay_flags)

    # Initially walkability overlay is OFF in both 2D and 3D.
    assert editor.overlay_flags.walkability is False
    assert vp._overlay_flags.walkability is False
    assert vp.canvas._pending_overlay_rgba is None

    # Selecting WALKABILITY_ZONE shows 3D overlay WITHOUT mutating overlay_flags.walkability.
    editor.set_tool(EditorTool.WALKABILITY_ZONE)
    vp.set_tool(EditorTool.WALKABILITY_ZONE, emit=False)
    assert editor.overlay_flags.walkability is False
    assert vp._overlay_flags.walkability is False
    assert vp.canvas._pending_overlay_rgba is not None
    assert walkability_overlay_options(False, EditorTool.WALKABILITY_ZONE, "block") == (True, False)
    assert walkability_overlay_options(False, EditorTool.WALKABILITY_ZONE, "toggle") == (True, True)

    # Switching away to SELECT immediately removes the temporary overlay!
    editor.set_tool(EditorTool.SELECT)
    vp.set_tool(EditorTool.SELECT, emit=False)
    assert editor.overlay_flags.walkability is False
    assert vp._overlay_flags.walkability is False
    assert vp.canvas._pending_overlay_rgba is None

    # Explicit user Overlays -> Walkability Zones toggle stays ON across tool switches.
    explicit = replace(MapOverlayFlags(), walkability=True)
    vp.set_overlay_flags(explicit)
    assert vp.canvas._pending_overlay_rgba is not None
    vp.set_tool(EditorTool.WALKABILITY_ZONE, emit=False)
    vp.set_tool(EditorTool.SCULPT, emit=False)
    assert vp._overlay_flags.walkability is True
    assert vp.canvas._pending_overlay_rgba is not None

    # In-game preview mode hides walkability overlay even while WALKABILITY_ZONE is active.
    vp.set_overlay_flags(MapOverlayFlags())
    vp.set_tool(EditorTool.WALKABILITY_ZONE, emit=False)
    assert vp.canvas._pending_overlay_rgba is not None
    vp.set_in_game_mode(True)
    assert vp.canvas._pending_overlay_rgba is None
    vp.set_in_game_mode(False)
    assert vp.canvas._pending_overlay_rgba is not None

    vp.close()
    editor.close()
    app.processEvents()
