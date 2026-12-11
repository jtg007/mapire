"""Headless Qt tests for Phase 1 Textures tab, VPK material picker, and modal Batch dialog."""

from __future__ import annotations

import os

import pytest
from PySide6.QtWidgets import QApplication, QDockWidget

from core import (
    Base,
    Faction,
    ProjectState,
    Resource,
    TerrainSettings,
    TerrainStyle,
    TextureBatchZone,
    TextureSettings,
    TextureSlots,
    ensure_valid,
    generate_terrain,
    load_project,
    save_project,
)
from source.material_catalog import MaterialCatalogEntry
from ui.batch_textures_dialog import BatchTexturesDialog
from ui.main_window import MainWindow
from ui.material_picker_dialog import MaterialPickerDialog
from ui.project_controller import ProjectController
from ui.route_track_options import RouteTrackOptionsWidget
from ui.textures_panel import TexturesPanel

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_state(*, with_terrain: bool = True) -> ProjectState:
    state = ProjectState(
        map_name="qt_textures_test",
        map_width_hu=8192.0,
        map_height_hu=4096.0,
        seed=99,
        be_base=Base(Faction.BE, -2000.0, 0.0),
        nf_base=Base(Faction.NF, 2000.0, 0.0),
        resources=(Resource("r1", -1000.0, 0.0), Resource("r2", 1000.0, 0.0)),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT),
    )
    if with_terrain:
        terrain = generate_terrain(state)
        state = ProjectState(**{**state.__dict__, "terrain_result": terrain})
    return ensure_valid(state)


def test_main_window_has_fourth_textures_tab_no_new_docks_and_expert_toggle(qapp) -> None:
    controller = ProjectController(_make_state())
    win = MainWindow(controller, expert_mode=False)
    try:
        # No separate dock windows added.
        assert win.findChildren(QDockWidget) == []

        visible_tabs = [
            win.workflow_tabs.tabText(i).replace("&&", "&")
            for i in range(win.workflow_tabs.count())
            if win.workflow_tabs.isTabVisible(i)
        ]
        assert visible_tabs == ["Map", "World & Style", "Check", "Build"]
        assert "batch_textures" in win._actions
        assert not win.textures_panel.expert_box.isVisible()

        win.set_expert_mode(True)
        assert win.textures_panel.advanced_drawer.is_expanded
        assert win.textures_panel.expert_box.isVisibleTo(win.textures_panel)
    finally:
        win.close()


def test_textures_panel_presets_auto_blend_sliders_and_sky_decoupling(qapp, tmp_path) -> None:
    controller = ProjectController(_make_state())
    presets_store = tmp_path / "presets.json"
    panel = TexturesPanel(controller, presets_path=presets_store)
    route_tracks = RouteTrackOptionsWidget(controller=controller)
    try:
        # Applying a texture preset updates slots & auto-blend rules without touching Sky & light
        assert not hasattr(panel, "apply_sky_light_check")
        assert panel.apply_preset_by_key("alpine_snow") is True
        assert controller.state.textures is not None
        assert controller.state.textures.slots.main_material == "terrain_generator/blend_alpine_snow_rock_seamless"
        assert controller.state.textures.atmosphere is None
        assert controller.state.skybox is None
        assert controller.state.textures.preset_key == "alpine_snow"
        assert not controller.terrain_generation_pending

        assert panel.apply_preset_by_key("arid_sand_rock") is True
        assert controller.state.textures.slots.main_material == "common/terrain/blend_sand02a_rock01a"
        assert controller.state.textures.atmosphere is None

        # Undo restores alpine_snow in one step; second Undo restores None
        controller.undo()
        assert controller.state.textures.preset_key == "alpine_snow"
        controller.undo()
        assert controller.state.textures is None
        controller.redo()
        assert controller.state.textures is not None

        # All 4 Auto-Blend sliders update state without invalidating terrain
        panel.slope_threshold_slider.setValue(30)
        panel.altitude_blend_slider.setValue(60)
        panel.ground_noise_slider.setValue(45)
        panel.route_wear_slider.setValue(150)
        # Road tracks & Road overlay width live in RouteTrackOptionsWidget (Routes context bar)
        route_tracks.track_mode_combo.setCurrentIndex(route_tracks.track_mode_combo.findData("main"))
        route_tracks.track_width_slider.setValue(55)
        look = controller.state.textures.look
        assert look.slope_threshold_degrees == 30.0
        assert look.altitude_blend_strength == pytest.approx(0.60)
        assert look.ground_noise_strength == pytest.approx(0.45)
        assert look.route_base_wear == pytest.approx(1.50)
        assert look.track_overlay_mode == "main"
        assert look.track_width_scale == pytest.approx(0.55)
        assert route_tracks.track_width_slider.isEnabled() is True
        route_tracks.track_mode_combo.setCurrentIndex(route_tracks.track_mode_combo.findData("none"))
        assert controller.state.textures.look.track_overlay_mode == "none"
        assert route_tracks.track_width_slider.isEnabled() is False
        assert not controller.terrain_generation_pending

        # Expert seamless repeat control updates state cleanly
        panel.set_expert_mode(True)
        panel.seamless_repeat_spin.setValue(768.0)
        assert controller.state.textures.slots.seamless_repeat_hu == 768.0
    finally:
        route_tracks.close()
        panel.close()


def test_material_picker_filters_by_shader_and_search(qapp) -> None:
    entries = (
        MaterialCatalogEntry("common/terrain/blend_sand02a_rock01a", "WorldVertexTransition", "sand", "rock"),
        MaterialCatalogEntry("common/terrain/blend_snow_rock", "WorldVertexTransition", "snow", "rock"),
        MaterialCatalogEntry("common/terrain/terrain_rock_02", "LightmappedGeneric", "rock", None),
    )
    dlg = MaterialPickerDialog(entries=entries, prefer_blends=True)
    try:
        assert dlg.list_widget.count() == 2
        dlg.search_edit.setText("snow")
        assert dlg.list_widget.count() == 1
        assert dlg.list_widget.item(0).data(256) == "common/terrain/blend_snow_rock"  # Qt.UserRole == 256

        dlg.shader_combo.setCurrentIndex(1)  # Single (LightmappedGeneric)
        dlg.search_edit.setText("")
        assert dlg.list_widget.count() == 1
        assert dlg.list_widget.item(0).data(256) == "common/terrain/terrain_rock_02"
    finally:
        dlg.close()


def test_batch_textures_dialog_requires_dry_run_for_current_and_multi_projects(qapp, tmp_path) -> None:
    controller = ProjectController(_make_state())
    dlg = BatchTexturesDialog(controller)
    try:
        # Apply is disabled until Dry-Run Preview has been run.
        assert not dlg.apply_button.isEnabled()

        # Current project mode
        dlg.zone_combo.setCurrentIndex(dlg.zone_combo.findData(TextureBatchZone.MAIN_TERRAIN.value))
        dlg.find_edit.setText("*")
        dlg.replace_edit.setText("common/terrain/blend_sand02a_rock01a")
        previews = dlg.run_dry_run()
        assert len(previews) == 1 and previews[0].modified
        assert dlg.apply_button.isEnabled()

        # Editing the rule invalidates Dry-Run and disables Apply again
        dlg.replace_edit.setText("common/terrain/blend_grass01a_rock01a")
        assert not dlg.apply_button.isEnabled()

        dlg.run_dry_run()
        assert dlg.apply_button.isEnabled()
        dlg.apply_changes()
        assert controller.state.textures is not None
        assert controller.state.textures.slots.main_material == "common/terrain/blend_grass01a_rock01a"

        # Undoable in current project
        controller.undo()
        assert controller.state.textures is None

        # Multi-project mode with Dry-Run + Apply
        p1 = tmp_path / "m1.project.json"
        save_project(
            ProjectState(
                **{
                    **_make_state(with_terrain=False).__dict__,
                    "textures": TextureSettings(
                        slots=TextureSlots(main_material="common/terrain/blend_grass01a_rock01a")
                    ),
                }
            ),
            p1,
        )
        raw_before = p1.read_bytes()
        dlg.multi_radio.setChecked(True)
        dlg.add_project_paths([p1])
        dlg.find_edit.setText("common/terrain/blend_grass01a_rock01a")
        dlg.replace_edit.setText("common/terrain/blend_sand02a_rock01a")
        dlg.run_dry_run()
        assert p1.read_bytes() == raw_before  # Dry-Run did not touch disk
        assert dlg.apply_button.isEnabled()

        dlg.apply_changes()
        assert load_project(p1).textures.slots.main_material == "common/terrain/blend_sand02a_rock01a"
    finally:
        dlg.close()
