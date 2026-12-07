"""PHA-C8F regression tests for the typed terrain UI boundary."""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np

from core import GridSampling, TerrainStyle, TerrainVariation, WallShape, generate_terrain
from tests.fixtures.project import phase1_project
from ui import ProjectController, new_project_state
from ui.main_window import MainWindow


def _window(state=None):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    window = MainWindow(ProjectController(state or new_project_state()), expert_mode=True)
    window.show()
    app.processEvents()
    return app, window


def _close_window(app, window) -> None:
    window.hide()
    window.deleteLater()
    app.processEvents()


def _wait_for_generation(app, window) -> None:
    deadline = time.monotonic() + 10.0
    while window._generation_running and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert not window._generation_running


def _select(combo, value) -> None:
    index = combo.findData(value)
    assert index >= 0
    combo.setCurrentIndex(index)


def test_every_terrain_enum_combo_stores_exact_core_members() -> None:
    from core import ACTIVE_LANDSCAPE_STYLES

    app, window = _window()
    panel = window.terrain_workflow_panel.settings_panel
    try:
        for combo, expected in (
            (panel.style_combo, (*ACTIVE_LANDSCAPE_STYLES, TerrainStyle.CUSTOM_HEIGHTMAP)),
            (panel.wall_combo, tuple(WallShape)),
            (panel.variation_combo, tuple(TerrainVariation)),
        ):
            assert combo.count() == len(expected)
            assert [combo.itemData(index) for index in range(combo.count())] == list(expected)
            assert all(combo.itemData(index) is value for index, value in enumerate(expected))
    finally:
        _close_window(app, window)


def test_terrain_settings_are_compact_and_keep_optional_height_controls_hidden() -> None:
    app, window = _window()
    panel = window.terrain_workflow_panel.settings_panel
    try:
        assert panel.analysis_slope_spin.isVisible()
        assert panel.minimap_width_spin.isVisible()
        assert panel.minimap_height_spin.isVisible()
        assert not panel.heightmap_min_label.isVisible()
        assert not panel.heightmap_max_label.isVisible()
        assert not panel.heightmap_min_spin.isVisible()
        assert not panel.heightmap_max_spin.isVisible()
    finally:
        _close_window(app, window)


def test_renaming_a_display_label_does_not_change_submitted_enum() -> None:
    app, window = _window()
    controller = window.controller
    panel = window.terrain_workflow_panel.settings_panel
    try:
        index = panel.style_combo.findData(TerrainStyle.COAST)
        panel.style_combo.setItemText(index, "Coastal cliffs (renamed)")
        panel.style_combo.setCurrentIndex(index)
        assert panel.style_combo.currentText() == "Coastal cliffs (renamed)"
        assert panel.style_combo.currentData() is TerrainStyle.COAST
        assert controller.draft_state.terrain_settings.style is TerrainStyle.COAST
    finally:
        _close_window(app, window)


def test_selecting_each_enum_updates_the_matching_draft_property() -> None:
    from core import ACTIVE_LANDSCAPE_STYLES

    app, window = _window()
    controller = window.controller
    panel = window.terrain_workflow_panel.settings_panel
    try:
        for combo, values, property_name in (
            (panel.style_combo, (*ACTIVE_LANDSCAPE_STYLES, TerrainStyle.CUSTOM_HEIGHTMAP), "style"),
            (panel.wall_combo, tuple(WallShape), "wall_shape"),
            (panel.variation_combo, tuple(TerrainVariation), "variation"),
        ):
            for value in values:
                _select(combo, value)
                assert getattr(controller.draft_state.terrain_settings, property_name) is value
        # Legacy styles are hidden from a fresh UI dropdown.
        assert panel.style_combo.findData(TerrainStyle.FLAT) < 0
        assert panel.style_combo.findData(TerrainStyle.HILLS) < 0
    finally:
        _close_window(app, window)


def test_all_visible_terrain_controls_build_one_exact_typed_snapshot() -> None:
    app, window = _window()
    controller = window.controller
    panel = window.terrain_workflow_panel.settings_panel
    try:
        _select(panel.style_combo, TerrainStyle.COAST)
        _select(panel.wall_combo, WallShape.CLIFF)
        _select(panel.variation_combo, TerrainVariation.ROUGH)
        panel.seed_spin.setValue(17)
        panel.map_width_spin.setValue(8192.0)
        panel.map_height_spin.setValue(4096.0)
        panel.terrain_height_spin.setValue(256.0)
        panel.route_width_spin.setValue(384.0)
        panel.analysis_slope_spin.setValue(35.0)
        panel.minimap_width_spin.setValue(96)
        panel.minimap_height_spin.setValue(64)

        snapshot = panel.terrain_state_from_controls()
        assert type(snapshot.seed) is int and snapshot.seed == 17
        assert type(snapshot.map_width_hu) is float and snapshot.map_width_hu == 8192.0
        assert type(snapshot.map_height_hu) is float and snapshot.map_height_hu == 4096.0
        assert snapshot.terrain_settings.style is TerrainStyle.COAST
        assert snapshot.terrain_settings.terrain_height_hu == 256.0
        assert snapshot.terrain_settings.wall_shape is WallShape.CLIFF
        assert snapshot.terrain_settings.variation is TerrainVariation.ROUGH
        assert snapshot.terrain_settings.default_route_width_hu == 384.0
        assert snapshot.terrain_analysis_settings.max_slope_degrees == 35.0
        assert type(snapshot.minimap_width_px) is int and snapshot.minimap_width_px == 96
        assert type(snapshot.minimap_height_px) is int and snapshot.minimap_height_px == 64

        assert panel.apply_controls_to_draft()
        draft = controller.draft_state
        assert draft == snapshot
    finally:
        _close_window(app, window)


def test_generate_uses_exact_control_snapshot_and_commits_it(monkeypatch) -> None:
    app, window = _window(phase1_project())
    controller = window.controller
    panel = window.terrain_workflow_panel.settings_panel
    requests = []
    real_generate = generate_terrain

    def capture_request(state, **kwargs):
        requests.append(state)
        return real_generate(state, **kwargs)

    monkeypatch.setattr("ui.terrain_worker.generate_terrain", capture_request)
    try:
        _select(panel.style_combo, TerrainStyle.HILLS)
        _select(panel.wall_combo, WallShape.CLIFF)
        _select(panel.variation_combo, TerrainVariation.ROUGH)
        panel.seed_spin.setValue(17)
        panel.map_width_spin.setValue(8192.0)
        panel.map_height_spin.setValue(4096.0)
        panel.terrain_height_spin.setValue(256.0)
        panel.route_width_spin.setValue(384.0)
        panel.analysis_slope_spin.setValue(35.0)
        panel.minimap_width_spin.setValue(96)
        panel.minimap_height_spin.setValue(64)
        assert panel.apply_controls_to_draft()
        expected = panel.terrain_state_from_controls()

        window._generate_terrain()
        _wait_for_generation(app, window)

        assert len(requests) == 1
        assert requests[0] == expected
        assert controller.state.seed == 17
        assert controller.state.map_width_hu == 8192.0
        assert controller.state.map_height_hu == 4096.0
        assert controller.state.terrain_settings == expected.terrain_settings
        assert controller.state.terrain_analysis_settings == expected.terrain_analysis_settings
        assert (controller.state.minimap_width_px, controller.state.minimap_height_px) == (96, 64)
        assert controller.terrain_result is not None
        assert controller.terrain_result.style is TerrainStyle.HILLS
        values = controller.terrain_result.heightfield.values
        assert float(values.max()) - float(values.min()) > 0.0
    finally:
        _close_window(app, window)


def test_gui_generation_undo_redo_restores_settings_controls_and_terrain(monkeypatch) -> None:
    app, window = _window(phase1_project())
    controller = window.controller
    panel = window.terrain_workflow_panel.settings_panel
    requests = []
    real_generate = generate_terrain

    def capture_request(state, **kwargs):
        requests.append(state)
        return real_generate(state, **kwargs)

    monkeypatch.setattr("ui.terrain_worker.generate_terrain", capture_request)
    try:
        _select(panel.style_combo, TerrainStyle.HILLS)
        _select(panel.wall_combo, WallShape.CLIFF)
        _select(panel.variation_combo, TerrainVariation.ROUGH)
        panel.seed_spin.setValue(17)
        panel.terrain_height_spin.setValue(256.0)
        panel.route_width_spin.setValue(384.0)
        panel.analysis_slope_spin.setValue(35.0)
        panel.minimap_width_spin.setValue(96)
        panel.minimap_height_spin.setValue(64)
        assert panel.apply_controls_to_draft()
        window._generate_terrain()
        _wait_for_generation(app, window)
        state_a = controller.state
        terrain_a = state_a.terrain_result
        depth_at_a = controller.history.undo_depth

        _select(panel.style_combo, TerrainStyle.CANYON)
        _select(panel.wall_combo, WallShape.GENTLE)
        _select(panel.variation_combo, TerrainVariation.SMOOTH)
        panel.seed_spin.setValue(99)
        panel.map_width_spin.setValue(9000.0)
        panel.map_height_spin.setValue(4500.0)
        panel.terrain_height_spin.setValue(768.0)
        panel.route_width_spin.setValue(384.0)
        assert panel.apply_controls_to_draft()
        assert controller.terrain_generation_pending
        assert controller.terrain_result is terrain_a
        depth_before_gen_b = controller.history.undo_depth
        steps_a_to_b = depth_before_gen_b - depth_at_a
        assert steps_a_to_b > 0
        window._generate_terrain()
        _wait_for_generation(app, window)
        state_b = controller.state
        terrain_b = state_b.terrain_result
        assert controller.history.undo_depth == depth_before_gen_b

        assert len(requests) == 2
        assert state_a.terrain_settings.style is TerrainStyle.HILLS
        assert state_b.terrain_settings.style is TerrainStyle.CANYON
        assert terrain_a is not terrain_b
        assert not np.array_equal(terrain_a.heightfield.values, terrain_b.heightfield.values)

        undone = controller.state
        for _ in range(steps_a_to_b):
            undone = controller.undo()
        assert undone == state_a
        app.processEvents()
        assert panel.style_combo.currentData() is TerrainStyle.HILLS
        assert panel.wall_combo.currentData() is WallShape.CLIFF
        assert panel.variation_combo.currentData() is TerrainVariation.ROUGH
        assert panel.seed_spin.value() == 17
        assert panel.map_width_spin.value() == 8192.0
        assert panel.map_height_spin.value() == 4096.0
        assert controller.terrain_result is state_a.terrain_result

        redone = controller.state
        for _ in range(steps_a_to_b):
            redone = controller.redo()
        assert redone == state_b
        app.processEvents()
        assert panel.style_combo.currentData() is TerrainStyle.CANYON
        assert panel.wall_combo.currentData() is WallShape.GENTLE
        assert panel.variation_combo.currentData() is TerrainVariation.SMOOTH
        assert panel.seed_spin.value() == 99
        assert panel.map_width_spin.value() == 9000.0
        assert panel.map_height_spin.value() == 4500.0
        assert controller.terrain_result is state_b.terrain_result

        _select(panel.style_combo, TerrainStyle.HILLS)
        assert controller.terrain_generation_pending
        assert controller.undo() == state_b
        app.processEvents()
        assert panel.style_combo.currentData() is TerrainStyle.CANYON
        assert not controller.terrain_generation_pending
    finally:
        _close_window(app, window)


def test_invalid_enum_payload_blocks_generation_and_preserves_committed_terrain(monkeypatch) -> None:
    app, window = _window(phase1_project())
    controller = window.controller
    panel = window.terrain_workflow_panel.settings_panel
    committed_terrain = generate_terrain(controller.state, sampling=GridSampling(9, 5))
    controller.replace_terrain(committed_terrain)
    before = controller.state
    started = []
    monkeypatch.setattr("ui.main_window.TerrainWorkflowWorker", lambda *args, **kwargs: started.append(args))
    try:
        index = panel.style_combo.currentIndex()
        panel.style_combo.setItemData(index, "HILLS")
        window._generate_terrain()
        app.processEvents()

        assert started == []
        assert controller.state == before
        assert controller.terrain_result is committed_terrain
        assert not controller.terrain_generation_pending
        assert "invalid terrain style selection" in window.statusBar().currentMessage()
        assert panel.style_combo.currentData() is before.terrain_settings.style
    finally:
        _close_window(app, window)


def test_unknown_state_enum_is_not_replaced_by_combo_default() -> None:
    app, window = _window()
    panel = window.terrain_workflow_panel.settings_panel
    try:
        invalid_state = replace(
            window.controller.state,
            terrain_settings=replace(window.controller.state.terrain_settings, style=object()),
        )
        assert not panel.set_state(invalid_state)
        assert panel.style_combo.currentIndex() == -1
        assert "invalid terrain style state" in window.statusBar().currentMessage()
    finally:
        _close_window(app, window)


def test_custom_heightmap_controls_reach_typed_draft_unchanged() -> None:
    app, window = _window()
    controller = window.controller
    panel = window.terrain_workflow_panel.settings_panel
    try:
        _select(panel.style_combo, TerrainStyle.CUSTOM_HEIGHTMAP)
        path = "/maps/reference heightmap.png"
        panel.heightmap_path_edit.setText(path)
        panel.heightmap_range_checkbox.setChecked(True)
        panel.heightmap_min_spin.setValue(-128.0)
        panel.heightmap_max_spin.setValue(768.0)
        assert panel.apply_controls_to_draft()

        settings = controller.draft_state.terrain_settings
        assert settings.style is TerrainStyle.CUSTOM_HEIGHTMAP
        assert settings.heightmap_path == path
        assert settings.heightmap_min_hu == -128.0
        assert settings.heightmap_max_hu == 768.0
    finally:
        _close_window(app, window)


def test_project_open_restores_enum_controls_without_spurious_edits(tmp_path) -> None:
    app, window = _window(phase1_project())
    controller = window.controller
    panel = window.terrain_workflow_panel.settings_panel
    try:
        state = replace(
            controller.state,
            seed=17,
            map_width_hu=8192.0,
            map_height_hu=4096.0,
            terrain_settings=replace(
                controller.state.terrain_settings,
                style=TerrainStyle.HILLS,
                terrain_height_hu=256.0,
                wall_shape=WallShape.CLIFF,
                variation=TerrainVariation.ROUGH,
                default_route_width_hu=384.0,
            ),
        )
        controller.new_project(state)
        terrain = generate_terrain(controller.state, sampling=GridSampling(9, 5))
        controller.replace_terrain(terrain)
        path = tmp_path / "enum-controls.tgv2.json"
        controller.save(path)

        controller.set_seed(99)
        assert controller.terrain_generation_pending
        controller.open(path)
        app.processEvents()

        assert not controller.dirty
        assert not controller.terrain_generation_pending
        assert panel.style_combo.currentData() is TerrainStyle.HILLS
        assert panel.wall_combo.currentData() is WallShape.CLIFF
        assert panel.variation_combo.currentData() is TerrainVariation.ROUGH
        assert panel.seed_spin.value() == 17
        assert panel.terrain_height_spin.value() == 256.0
        assert panel.route_width_spin.value() == 384.0
    finally:
        _close_window(app, window)


def test_wall_shape_and_variation_are_enabled_only_where_they_change_the_result() -> None:
    app, window = _window()
    panel = window.terrain_workflow_panel.settings_panel
    try:
        expected = {
            TerrainStyle.CUSTOM_HEIGHTMAP: (False, False),
            TerrainStyle.CANYON: (True, True),
            TerrainStyle.COAST: (False, False),
            TerrainStyle.ISLANDS: (False, False),
            TerrainStyle.HIGHLANDS: (False, False),
            TerrainStyle.MESA: (False, False),
        }
        for style, (wall, variation) in expected.items():
            _select(panel.style_combo, style)
            assert panel.wall_combo.isEnabled() is wall and panel.wall_label.isEnabled() is wall, style
            assert panel.variation_combo.isEnabled() is variation and panel.variation_label.isEnabled() is variation, style
    finally:
        _close_window(app, window)
