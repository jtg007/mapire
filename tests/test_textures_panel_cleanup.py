"""Regression tests for AP 15a: Textures tab cleanup & road track options in the Routes context bar."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QLabel, QPushButton

from core import (
    Base,
    BiomeAtmosphere,
    Faction,
    Point2D,
    ProjectState,
    Resource,
    SkyboxSettings,
    TerrainSettings,
    TerrainStyle,
    TextureBlendLook,
    TexturePaintMode,
    TexturePaintStroke,
    TextureSettings,
    TextureSlots,
    all_texture_presets,
    ensure_valid,
    generate_terrain,
    load_project,
    save_project,
)
from source.skybox_assets import gui_starter_profile
from ui.inspector_ui import ScrubSlider
from ui.main_window import MainWindow
from ui.map_editor import MapEditor
from ui.project_controller import ProjectController
from ui.textures_panel import TexturesPanel
from ui.tools import EditorTool
from ui.viewport_3d import TerrainViewport3D

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_state(
    *,
    style: TerrainStyle = TerrainStyle.FLAT,
    with_terrain: bool = True,
    route_track_width_hu: float = 384.0,
) -> ProjectState:
    state = ProjectState(
        map_name="ap15a_textures_cleanup",
        map_width_hu=8192.0,
        map_height_hu=4096.0,
        seed=42,
        be_base=Base(Faction.BE, -2000.0, 0.0),
        nf_base=Base(Faction.NF, 2000.0, 0.0),
        resources=(Resource("r1", -1000.0, 0.0), Resource("r2", 1000.0, 0.0)),
        terrain_settings=TerrainSettings(style=style, route_track_width_hu=route_track_width_hu),
    )
    if with_terrain:
        terrain = generate_terrain(state)
        state = replace(state, terrain_result=terrain)
    return ensure_valid(state)


def test_textures_panel_excludes_paint_sky_and_road_controls(qapp) -> None:
    panel = TexturesPanel(ProjectController(_make_state(with_terrain=False)))
    try:
        # Removed attributes and signals
        for forbidden_attr in (
            "open_paint_brush_button",
            "clear_paint_button",
            "paint_tool_requested",
            "apply_sky_light_check",
            "track_mode_combo",
            "track_width_slider",
            "track_width_value",
        ):
            assert not hasattr(panel, forbidden_attr), f"TexturesPanel must not expose {forbidden_attr}"

        # No Paint Brush / Clear paint buttons anywhere in panel
        btn_texts = [b.text().replace("&&", "&") for b in panel.findChildren(QPushButton)]
        assert not any("paint brush" in t.lower() or "clear paint" in t.lower() for t in btn_texts)

        # No 'Apply matching sky & light' checkbox anywhere in panel
        check_texts = [c.text().replace("&&", "&") for c in panel.findChildren(QCheckBox)]
        assert not any("matching sky" in t.lower() for t in check_texts)

        # No Road tracks / Road overlay width / TEXTURE PAINT LAYER labels in panel
        label_texts = [lbl.text().replace("&&", "&").lower() for lbl in panel.findChildren(QLabel)]
        assert not any("texture paint layer" in t for t in label_texts)
        assert not any("road tracks" in t for t in label_texts)
        assert not any("road overlay width" in t for t in label_texts)

        # Auto-Blend Rules holds strictly the 4 surface sliders and 0 road combos
        look_sliders = panel.look_box.findChildren(ScrubSlider)
        assert len(look_sliders) == 4
        assert set(look_sliders) == {
            panel.slope_threshold_slider,
            panel.altitude_blend_slider,
            panel.ground_noise_slider,
            panel.route_wear_slider,
        }
        assert panel.look_box.findChildren(QComboBox) == []
    finally:
        panel.close()


def test_textures_panel_vertical_section_order(qapp) -> None:
    panel = TexturesPanel(ProjectController(_make_state(with_terrain=False)))
    panel.resize(360, 820)
    panel.show()
    qapp.processEvents()
    try:
        outer = panel.layout()
        assert outer is not None
        idx_slots = outer.indexOf(panel.slots_box)
        idx_look = outer.indexOf(panel.look_box)
        idx_presets = outer.indexOf(panel.presets_box)
        assert 0 <= idx_slots < idx_look < idx_presets

        # Batch / Replace and Reset all sit inside Material Slots directly below the 3 standard slot rows
        assert panel.batch_button.parentWidget() is panel.slots_box
        assert panel.reset_all_button.parentWidget() is panel.slots_box

        # Verified vertical Y order on screen: Material Slots -> Batch/Reset -> Auto-Blend Rules -> Texture Presets
        slots_y = panel.slots_box.y()
        main_row_y = panel.slot_rows["main_material"].mapTo(panel, panel.slot_rows["main_material"].rect().topLeft()).y()
        sky3d_row_y = panel.slot_rows["skybox_3d_material"].mapTo(panel, panel.slot_rows["skybox_3d_material"].rect().topLeft()).y()
        batch_y = panel.batch_button.mapTo(panel, panel.batch_button.rect().topLeft()).y()
        reset_y = panel.reset_all_button.mapTo(panel, panel.reset_all_button.rect().topLeft()).y()
        look_y = panel.look_box.y()
        presets_y = panel.presets_box.y()

        assert slots_y <= main_row_y < sky3d_row_y < batch_y < look_y < presets_y
        assert abs(batch_y - reset_y) <= 4

        # Section headers match the cleaned-up naming
        def _section_headers(box) -> list[str]:
            return [lbl.text().strip() for lbl in box.findChildren(QLabel)]

        assert "MATERIAL SLOTS" in _section_headers(panel.slots_box)
        assert "AUTO-BLEND RULES" in _section_headers(panel.look_box)
        assert "TEXTURE PRESETS" in _section_headers(panel.presets_box)
    finally:
        panel.close()


def test_applying_texture_preset_never_modifies_sky_light_or_road_tracks_and_loads_legacy_files(
    qapp, tmp_path: Path
) -> None:
    # 1) Custom skybox + 3D skybox settings + explicit atmosphere + custom road track settings
    custom_sky = SkyboxSettings(
        panorama_path=str(tmp_path / "pano.png"),
        panorama_sha256="a" * 64,
        skyname="custom_ap15a_sky",
        exposure_ev=0.5,
        rotation_degrees=45.0,
        match_atmosphere=True,
        sun_pitch_degrees=-32.0,
        sun_yaw_degrees=120.0,
        sun_brightness=520,
        ambient_brightness=240,
    )
    custom_atmos = BiomeAtmosphere(skyname="empsky_day1", sun_pitch_degrees=-40.0, sun_yaw_degrees=90.0)
    base_state = replace(
        _make_state(style=TerrainStyle.MESA, with_terrain=False),
        skybox=custom_sky,
        skybox_3d_enabled=False,
        skybox_3d_ridge_scale=1.65,
        skybox_3d_inner_power=2,
        textures=TextureSettings(
            look=TextureBlendLook(track_overlay_mode="none", track_width_scale=0.45),
            atmosphere=custom_atmos,
        ),
    )

    # Legacy preset JSON containing sky/atmosphere fields must load without error
    legacy_presets_path = tmp_path / "legacy_presets.json"
    legacy_presets_path.write_text(
        json.dumps(
            {
                "version": 1,
                "presets": [
                    {
                        "key": "legacy_dusk_rock",
                        "title": "Legacy Dusk Rock",
                        "description": "Older preset carrying atmosphere fields.",
                        "slots": {"main_material": "common/terrain/blend_sand02a_rock01a"},
                        "look": {"slope_threshold_degrees": 31.0, "altitude_blend_strength": 0.4},
                        "atmosphere": {"skyname": "empsky_sunset1", "sun_pitch_degrees": -15.0},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded_presets = all_texture_presets(legacy_presets_path)
    assert any(p.key == "legacy_dusk_rock" for p in loaded_presets)

    # Legacy .tgv2.json project with skybox & atmosphere loads cleanly
    project_path = tmp_path / "legacy_project.tgv2.json"
    save_project(base_state, project_path)
    loaded_state = load_project(project_path)
    assert loaded_state.skybox == custom_sky
    assert loaded_state.textures is not None and loaded_state.textures.atmosphere == custom_atmos

    controller = ProjectController(loaded_state)
    panel = TexturesPanel(controller, presets_path=legacy_presets_path)
    try:
        # Apply both a built-in preset (which carries BiomeAtmosphere) and the legacy preset
        for preset_key, expected_main in (
            ("alpine_snow", "terrain_generator/blend_alpine_snow_rock_seamless"),
            ("legacy_dusk_rock", "common/terrain/blend_sand02a_rock01a"),
        ):
            assert panel.apply_preset_by_key(preset_key) is True
            st = controller.state
            assert st.textures is not None
            assert st.textures.slots.main_material == expected_main
            # Sky & light parameters are strictly untouched
            assert st.skybox == custom_sky
            assert st.skybox_3d_enabled is False
            assert st.skybox_3d_ridge_scale == pytest.approx(1.65)
            assert st.skybox_3d_inner_power == 2
            assert st.textures.atmosphere == custom_atmos
            # Road tracks from Routes bar are also preserved
            assert st.textures.look.track_overlay_mode == "none"
            assert st.textures.look.track_width_scale == pytest.approx(0.45)

        # Also verify implicit biome atmosphere on a fresh MESA project is not replaced by alpine_snow's sky
        mesa_ctrl = ProjectController(_make_state(style=TerrainStyle.MESA, with_terrain=False))
        before_sky = gui_starter_profile(mesa_ctrl.state).skyname
        mesa_panel = TexturesPanel(mesa_ctrl, presets_path=legacy_presets_path)
        try:
            assert mesa_panel.apply_preset_by_key("alpine_snow") is True
            assert gui_starter_profile(mesa_ctrl.state).skyname == before_sky
        finally:
            mesa_panel.close()
    finally:
        panel.close()


def test_road_track_controls_live_in_routes_context_bar_2d_3d_undo_redo_and_vmf_gate(qapp) -> None:
    controller = ProjectController(_make_state(style=TerrainStyle.FLAT, with_terrain=True, route_track_width_hu=384.0))
    win = MainWindow(controller, settings=None)
    win.resize(1500, 880)
    win.show()
    qapp.processEvents()
    try:
        ed = win.map_editor
        bar2d = ed.tool_options_bar
        vp = win._ensure_viewport_3d()
        bar3d = vp.tool_options_bar

        # Visible for all 3 route tools in procedural mode (2D & 3D), hidden on non-route tools
        ed.set_tool(EditorTool.SELECT)
        qapp.processEvents()
        assert not bar2d.route_track_options.isVisibleTo(bar2d)

        for route_tool in (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE, EditorTool.CURVE_ROUTE):
            ed.set_tool(route_tool)
            vp.set_tool(route_tool, emit=False)
            qapp.processEvents()
            assert bar2d.isVisibleTo(ed)
            assert bar2d.route_container.isVisibleTo(bar2d)
            assert bar2d.route_track_options.isVisibleTo(bar2d)
            assert bar3d.route_container.isVisibleTo(bar3d)
            assert bar3d.route_track_options.isVisibleTo(bar3d)

        # Editing in 2D updates controller state, effective HU label, and syncs 3D bar
        ed.set_tool(EditorTool.MAIN_ROUTE)
        bar2d.track_mode_combo.setCurrentIndex(bar2d.track_mode_combo.findData("main"))
        bar2d.track_width_slider.setValue(50)
        qapp.processEvents()

        assert controller.state.textures is not None
        assert controller.state.textures.look.track_overlay_mode == "main"
        assert controller.state.textures.look.track_width_scale == pytest.approx(0.50)
        assert "192 HU" in bar2d.track_width_value.text()
        assert "50%" in bar2d.track_width_value.text()
        assert bar3d.track_mode_combo.currentData() == "main"
        assert bar3d.track_width_slider.value() == 50

        # Full Undo / Redo parity via ProjectController
        controller.undo()
        qapp.processEvents()
        assert controller.state.textures.look.track_width_scale == pytest.approx(1.0)
        assert bar2d.track_width_slider.value() == 100
        assert bar3d.track_width_slider.value() == 100

        controller.undo()
        qapp.processEvents()
        assert controller.state.textures is None
        assert bar2d.track_mode_combo.currentData() == "all"

        controller.redo()
        controller.redo()
        qapp.processEvents()
        assert controller.state.textures.look.track_overlay_mode == "main"
        assert controller.state.textures.look.track_width_scale == pytest.approx(0.50)

        # Selecting "None" disables width slider in both 2D and 3D
        bar3d.track_mode_combo.setCurrentIndex(bar3d.track_mode_combo.findData("none"))
        qapp.processEvents()
        assert controller.state.textures.look.track_overlay_mode == "none"
        assert bar2d.track_width_slider.isEnabled() is False
        assert bar3d.track_width_slider.isEnabled() is False

        # VMF Overlay mode hides procedural road track controls cleanly
        bar2d.set_vmf_mode(True)
        bar2d.show_for_tool(EditorTool.MAIN_ROUTE, controller=controller)
        assert not bar2d.route_track_options.isVisibleTo(bar2d)
        bar2d.set_vmf_mode(False)
        bar2d.show_for_tool(EditorTool.MAIN_ROUTE, controller=controller)
        assert bar2d.route_track_options.isVisibleTo(bar2d)
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()


def test_paint_tex_context_bar_clears_all_paint_strokes_with_undo_in_2d_and_3d(qapp) -> None:
    stroke_a = TexturePaintStroke(TexturePaintMode.CLIFF_ROCK, (Point2D(-256.0, 0.0),), radius_hu=384.0, strength=0.9)
    stroke_b = TexturePaintStroke(TexturePaintMode.DIRT_GRAVEL, (Point2D(256.0, 0.0),), radius_hu=512.0, strength=0.7)
    state = replace(
        _make_state(style=TerrainStyle.CANYON, with_terrain=True),
        textures=TextureSettings(paint_strokes=(stroke_a, stroke_b)),
    )
    controller = ProjectController(state)
    ed = MapEditor(controller)
    vp = TerrainViewport3D(controller)
    try:
        # 2D Paint Tex context bar clears paint layer and Undo restores both strokes
        ed.set_tool(EditorTool.TEXTURE_PAINT)
        assert ed.tool_options_bar.texture_paint_container.isVisibleTo(ed.tool_options_bar)
        assert ed.tool_options_bar.clear_paint_button.isEnabled() is True
        ed.tool_options_bar.clear_paint_button.click()
        assert controller.state.textures is None or controller.state.textures.paint_strokes == ()
        controller.undo()
        assert controller.state.textures is not None
        assert controller.state.textures.paint_strokes == (stroke_a, stroke_b)

        # 3D Paint Tex context bar also clears paint layer and Undo restores both strokes
        vp.set_scene(controller.state, controller.terrain_result, ed.overlay_flags)
        vp.set_tool(EditorTool.TEXTURE_PAINT, emit=False)
        assert vp.tool_options_bar.texture_paint_container.isVisibleTo(vp.tool_options_bar)
        assert vp.tool_options_bar.clear_paint_button.isEnabled() is True
        vp.tool_options_bar.clear_paint_button.click()
        assert controller.state.textures is None or controller.state.textures.paint_strokes == ()
        controller.undo()
        assert controller.state.textures is not None
        assert controller.state.textures.paint_strokes == (stroke_a, stroke_b)
    finally:
        vp.close()
        ed.close()
