"""D-142: simple editor mode – every plain control maps to exact TerrainSettings fields; expert toggle."""

from threading import Event

import time
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from core import BorderStyle, SetSkybox, SkyboxSettings, TerrainStyle, analyze_layout, load_project
from source.terrain_appearance import AppearanceError, AppearanceImage
from tests.test_canyon_shaping import EXAMPLE
from ui.main_window import EXPERT_MODE_KEY, MainWindow
from ui.project_controller import ProjectController, new_project_state
from ui.simple_mode import (
    CUSTOM_LOOK,
    LOOKS,
    MAP_SIZES,
    amount_words,
    decoration_words,
    height_words,
    look_for_settings,
    map_check_items,
)
from ui.terrain_panel import TerrainWorkflowPanel


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _panel(app, state=None):
    controller = ProjectController(state or load_project(EXAMPLE))
    panel = TerrainWorkflowPanel(controller)
    panel.refresh(controller.state, None, None, False, draft_state=controller.draft_state)
    return controller, panel


def test_example_map_is_the_canyon_look():
    assert look_for_settings(load_project(EXAMPLE).terrain_settings) == "canyon"
    keys = {look.key for look in LOOKS}
    assert "canyon" in keys
    assert not (keys & {"rugged_canyon", "gentle_canyon", "rolling_hills", "rough_hills", "flat"})


@pytest.mark.parametrize("look", LOOKS, ids=lambda look: look.key)
def test_each_look_writes_its_exact_settings_and_is_recognised(app, look):
    controller, panel = _panel(app)
    assert panel.simple_panel.apply_look(look.key)
    settings = controller.draft_state.terrain_settings
    assert (settings.style, settings.wall_shape, settings.variation) == (look.style, look.wall_shape, look.variation)
    assert settings.terrain_height_hu == look.default_height_hu
    for name, value in look.shaping:
        assert getattr(settings, name) == value
    assert look_for_settings(settings) == look.key
    panel.refresh(controller.state, None, None, False, draft_state=controller.draft_state)
    assert panel.simple_panel.look_combo.currentData() == look.key


def test_hand_tuned_values_show_as_custom(app):
    controller, panel = _panel(app)
    panel.settings_panel.landscape_spins["wall_roughness_hu"].setValue(123.0)
    panel.settings_panel.apply_controls_to_draft()
    assert look_for_settings(controller.draft_state.terrain_settings) == CUSTOM_LOOK


def test_look_change_is_one_undo_step_per_field_group(app):
    controller, panel = _panel(app)
    panel.settings_panel.landscape_spins["wall_roughness_hu"].setValue(123.0)
    panel.settings_panel.apply_controls_to_draft()
    before = controller.draft_state.terrain_settings
    assert look_for_settings(before) == CUSTOM_LOOK
    assert panel.simple_panel.apply_look("canyon")
    assert controller.draft_state.terrain_settings.wall_roughness_hu == 600.0
    controller.undo()
    assert controller.draft_state.terrain_settings == before


def test_height_and_decoration_sliders_set_the_fields(app):
    controller, panel = _panel(app)
    panel.simple_panel.height_slider.setValue(16)  # 16 * 128
    assert controller.draft_state.terrain_settings.terrain_height_hu == 2048.0
    panel.simple_panel.bumps_slider.setValue(5)  # 5 * 16
    assert controller.draft_state.terrain_settings.floor_detail_hu == 80.0
    panel.simple_panel.bumps_slider.setValue(0)
    assert controller.draft_state.terrain_settings.floor_detail_hu == 0.0
    panel.simple_panel.decoration_slider.setValue(1)  # 1 * 0.5
    assert controller.draft_state.terrain_settings.cover_density == 0.5
    panel.simple_panel.decoration_slider.setValue(0)
    assert controller.draft_state.terrain_settings.cover_density == 0.0


def test_amount_sliders_set_the_fields_and_need_props(app):
    controller, panel = _panel(app)
    simple = panel.simple_panel
    for name, slider in simple.amount_sliders.items():
        slider.setValue(1)
        assert getattr(controller.draft_state.terrain_settings, name) == 0.25
    simple.decoration_slider.setValue(0)
    panel.refresh(controller.state, None, None, False, draft_state=controller.draft_state)
    assert not any(slider.isEnabled() for slider in simple.amount_sliders.values())


def test_match_start_is_saved_undoable_and_keeps_the_terrain(app):
    from core import generate_terrain
    from core.serialization import project_from_dict, project_to_dict
    from source import build_empires_starter_document

    state = load_project(EXAMPLE)
    assert (state.starting_tickets, state.starting_resources) == (400, 1000)  # projects saved before the option
    terrain = generate_terrain(state)
    controller, panel = _panel(app, replace(state, terrain_result=terrain))
    # Match settings alone are outside generation_inputs and preserve committed terrain for export.
    panel.simple_panel.tickets_spin.setValue(250)
    panel.simple_panel.start_resources_spin.setValue(0)
    assert controller.state.terrain_result is terrain
    assert not controller.terrain_generation_pending
    document = build_empires_starter_document(controller.state, terrain).require_document()
    params = dict(next(e for e in document.entities if e.classname == "emp_info_params").properties)
    assert [params[key] for key in ("ImpReinf", "NFReinf", "ImpRes", "NFRes")] == ["250", "250", "0", "0"]
    # Interleaving a pending terrain edit and match settings preserves both on the single state timeline.
    panel.settings_panel.landscape_spins["floor_hills_hu"].setValue(100.0)
    panel.settings_panel.apply_controls_to_draft()
    panel.simple_panel.tickets_spin.setValue(300)
    for current in (controller.state, controller.draft_state, controller.generation_state):
        assert (current.starting_tickets, current.starting_resources) == (300, 0)
        assert current.terrain_settings.floor_hills_hu == 100.0
    assert controller.state.terrain_result is None
    assert controller.terrain_result is terrain
    assert controller.terrain_generation_pending
    saved = project_from_dict(project_to_dict(controller.state))
    assert (saved.starting_tickets, saved.starting_resources) == (300, 0)
    controller, panel = _panel(app, state)
    panel.simple_panel.tickets_spin.setValue(250)
    controller.undo()
    assert controller.state.starting_tickets == 400


def test_refresh_does_not_round_stored_values(app):
    state = load_project(EXAMPLE)
    controller, panel = _panel(app, state)
    stored = controller.draft_state.terrain_settings
    panel.refresh(controller.state, None, None, False, draft_state=controller.draft_state)
    assert controller.draft_state.terrain_settings == stored
    assert not controller.dirty


def test_size_border_and_variant(app):
    controller, panel = _panel(app)
    simple = panel.simple_panel
    small = next(index for index, item in enumerate(MAP_SIZES) if item[0] == "Large")
    simple.size_combo.setCurrentIndex(small)
    simple._size_chosen(small)
    assert (controller.draft_state.map_width_hu, controller.draft_state.map_height_hu) == MAP_SIZES[small][1:]
    wall = simple.border_combo.findData(BorderStyle.FORTIFIED_WALL)
    simple._border_chosen(wall)
    assert controller.draft_state.border_style is BorderStyle.FORTIFIED_WALL
    old_seed = controller.draft_state.seed
    new_seed = simple.new_variant()
    assert new_seed != old_seed and controller.draft_state.seed == new_seed


def test_words():
    assert [amount_words(value) for value in (0, 0.25, 1.0, 2.0)] == ["None", "Few", "Normal", "Many"]
    assert height_words(0) == "None" and height_words(1536) == "Medium" and height_words(3072) == "Very high"
    assert decoration_words(0) == "None" and decoration_words(2.0) == "Normal" and decoration_words(4.0) == "Very dense"


def test_map_check_warns_when_bases_are_not_connected():
    state = new_project_state()
    items = map_check_items(analyze_layout(state))
    assert any(level == "warn" and "not connected" in text for _section, level, text in items)
    assert any("Generate the terrain" in text for _section, _level, text in items)


def test_map_check_reports_redundant_example_layout():
    items = map_check_items(analyze_layout(load_project(EXAMPLE)))
    texts = [text for _section, _level, text in items]
    assert "BE and NF are connected by routes" in texts
    assert any("separate ways" in text for text in texts)


def test_expert_toggle_hides_raw_settings_and_is_remembered(app, tmp_path):
    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    window = MainWindow(ProjectController(load_project(EXAMPLE)), settings=settings)
    window.show()
    app.processEvents()
    try:
        workflow = window.terrain_workflow_panel
        assert not window.expert_mode
        assert workflow.simple_panel.isVisible() and not workflow.settings_panel.isVisible()
        assert not workflow.export_vmf_button.isVisible()
        assert not workflow.simple_panel.high_value_chance_slider.isVisible()
        assert not workflow.simple_panel.resource_barracks_checkbox.isVisible()
        visible_tabs = [window.workflow_tabs.tabText(i) for i in range(window.workflow_tabs.count())
                        if window.workflow_tabs.isTabVisible(i)]
        assert visible_tabs == ["Map", "World && Style", "Check", "Build"]
        expert_menu = next(a for a in window.menuBar().actions() if a.text() == "Expert")
        assert not expert_menu.isVisible()

        width_before = window.width()
        sidebar_w_before = window.right_splitter.width()
        window._actions["expert_mode"].trigger()
        app.processEvents()
        assert window.expert_mode and settings.value(EXPERT_MODE_KEY, type=bool)
        assert window.width() == width_before
        assert window.right_splitter.width() == sidebar_w_before
        simple = workflow.simple_panel
        assert workflow.settings_panel.isVisible()
        # Progressive disclosure keeps the primary sliders visible while expanding Advanced drawers.
        assert simple.look_combo.isVisible() and simple.random_map_button.isVisible()
        assert simple.height_slider.isVisible() and simple.decoration_slider.isVisible()
        assert simple.high_value_chance_slider.isVisible() and simple.resource_barracks_checkbox.isVisible()
        assert workflow.advanced_export_drawer.is_expanded and expert_menu.isVisible()
        assert workflow.export_vmf_button.isVisibleTo(workflow.build_controls_widget)
        assert all(window.workflow_tabs.isTabVisible(i) for i in range(window.workflow_tabs.count()))
        # Raw actions stay enabled in both modes (they are only hidden from the menu bar).
        assert window._actions["analyze"].isEnabled()
        assert "analyze_vmf_geometry" not in window._actions
    finally:
        window.close()
    reopened = MainWindow(ProjectController(new_project_state()), settings=settings)
    try:
        assert reopened.expert_mode
    finally:
        reopened.close()


# ---------------------------------------------------------------- tools and terrain on the map (D-142)

import numpy as np
from dataclasses import replace

from ui.map_editor import MapEditor
from ui.map_overlay import VIEW_3D, VIEW_LAYOUT, VIEW_TERRAIN, terrain_shade_rgb
from ui.tools import EditorTool


def test_terrain_shade_puts_north_at_the_top():
    # Row index grows north (HeightField.world_to_grid); high ground is drawn lighter.
    values = np.tile(np.linspace(0.0, 1000.0, 16)[:, None], (1, 24))
    rgb = terrain_shade_rgb(values)
    assert rgb.shape == (16, 24, 3) and rgb.dtype == np.uint8
    assert rgb[0].mean() > rgb[-1].mean()


def test_palette_and_editor_tool_stay_in_sync(app):
    from ui.tool_groups import ToolGroupId

    editor = MapEditor(ProjectController(load_project(EXAMPLE)))
    editor.tool_palette.group_buttons[ToolGroupId.ROUTES].click()
    assert editor.current_tool is EditorTool.MAIN_ROUTE
    assert "Main route" in editor.hint.text()
    editor.set_tool(EditorTool.RESOURCE)
    assert editor.tool_palette.group_buttons[ToolGroupId.BASES_BUILDINGS].isChecked()
    assert editor.tool_palette.submode_buttons["resource"].isChecked()


def test_terrain_view_needs_terrain_and_respects_user_choice(app):
    controller = ProjectController(load_project(EXAMPLE))
    editor = MapEditor(controller)
    editor.refresh()
    assert editor.view_mode == VIEW_LAYOUT
    editor.set_view_mode(VIEW_TERRAIN, user=True)
    assert editor.view_mode == VIEW_LAYOUT  # no terrain yet
    assert not editor.view_switch.buttons[VIEW_TERRAIN].isEnabled()


# ---------------------------------------------------------------- editing after terrain generation (D-142 fix)

from PySide6.QtCore import QPoint
from PySide6.QtCore import Qt as _Qt
from PySide6.QtTest import QTest

from core import GridSampling, Point2D, generate_terrain
from ui.tools import Selection


def _generated_controller():
    controller = ProjectController(load_project(EXAMPLE))
    terrain = generate_terrain(controller.generation_state, sampling=GridSampling(17, 13))
    controller.commit_terrain_workflow(controller.generation_state, terrain)
    assert controller.terrain_result is terrain and not controller.terrain_generation_pending
    return controller


def test_layout_edits_after_generation_are_visible_to_the_editor(app):
    controller = _generated_controller()
    editor = MapEditor(controller)
    editor.resize(900, 700)
    editor.show()
    app.processEvents()
    be = controller.state.be_base
    start = editor.transform.world_to_screen(Point2D(be.x, be.y))
    QTest.mousePress(editor, _Qt.MouseButton.LeftButton, _Qt.KeyboardModifier.NoModifier, QPoint(int(start.x), int(start.y)))
    QTest.mouseMove(editor, QPoint(int(start.x) + 30, int(start.y)))
    QTest.mouseRelease(editor, _Qt.MouseButton.LeftButton, _Qt.KeyboardModifier.NoModifier, QPoint(int(start.x) + 30, int(start.y)))
    app.processEvents()
    moved = controller.state.be_base
    assert moved.x > be.x and controller.terrain_generation_pending
    # Single-stack state updates immediately; the last generated terrain remains retained for display.
    assert controller.state.terrain_result is None and controller.terrain_result is not None
    assert editor._node_selection_at(editor.transform.world_to_screen(Point2D(moved.x, moved.y))) == Selection.base("BE")
    editor.close()


def test_draft_edits_get_unique_ids_and_live_analysis():
    controller = _generated_controller()
    first = controller.add_resource(0.0, -9000.0)
    second = controller.add_resource(3000.0, -9000.0)
    assert first.resource_id != second.resource_id
    assert {first.resource_id, second.resource_id} <= {r.resource_id for r in controller.draft_state.resources}
    analysed = {r.resource_id for r in controller.analysis.resources}
    assert {first.resource_id, second.resource_id} <= analysed
    route = controller.draft_state.routes[0]
    controller.update_route(replace(route, width_hu=route.width_hu + 128.0))
    assert controller.route(route.route_id).width_hu == route.width_hu + 128.0


def test_save_keeps_pending_layout_edits_and_marks_them_dirty(tmp_path):
    controller = _generated_controller()
    path = tmp_path / "map.tgv2.json"
    controller.save(path)
    assert not controller.dirty
    be = controller.state.be_base
    controller.set_base(be.faction, be.x + 512.0, be.y)
    assert controller.terrain_generation_pending and controller.dirty
    controller.save()
    assert not controller.dirty
    reopened = load_project(path)
    assert reopened.be_base.x == be.x + 512.0
    assert reopened.terrain_result is None  # outdated terrain is not written beside the new layout
    # The generated terrain stays visible in this session until the next generation.
    assert controller.terrain_result is not None


def test_undo_steps_back_one_edit_inside_a_pending_draft():
    controller = _generated_controller()
    first = controller.add_resource(0.0, -9000.0)
    second = controller.add_resource(3000.0, -9000.0)
    controller.undo()
    ids = {r.resource_id for r in controller.draft_state.resources}
    assert first.resource_id in ids and second.resource_id not in ids
    assert controller.terrain_generation_pending
    controller.undo()
    assert not controller.terrain_generation_pending
    assert first.resource_id not in {r.resource_id for r in controller.draft_state.resources}
    assert controller.terrain_result is not None


def test_game_look_is_used_only_for_its_own_terrain(app):
    controller = _generated_controller()
    editor = MapEditor(controller)
    editor.refresh()
    assert not editor.showing_game_look
    rgb = np.zeros((8, 16, 3), dtype=np.uint8)
    editor.set_terrain_appearance(rgb, controller.terrain_result)
    assert editor.showing_game_look and editor._terrain_qimage().width() == 16
    editor.set_terrain_appearance(rgb, object())  # a render of an older terrain is ignored
    assert not editor.showing_game_look


def test_main_window_renders_the_game_look_after_generation(app):
    from source.game_paths import find_empires_game_dir

    game = find_empires_game_dir()
    if game is None:
        pytest.skip("Empires client not installed")
    controller = ProjectController(load_project(EXAMPLE))
    window = MainWindow(controller, game_dir=game)
    try:
        terrain = generate_terrain(controller.generation_state, sampling=GridSampling(17, 13))
        controller.commit_terrain_workflow(controller.generation_state, terrain)
        window.wait_for_appearance()
        app.processEvents()
        assert window.map_editor.showing_game_look
    finally:
        window._confirm_discard_if_dirty = lambda: True  # no modal "unsaved changes" dialog in tests
        window.close()


def test_game_look_uses_latest_skybox_and_folder_and_discards_stale_results(app, monkeypatch, tmp_path):
    controller = _generated_controller()
    original = tmp_path / "original"
    missing = tmp_path / "missing_textures"
    for folder in (original, missing):
        folder.mkdir()
        (folder / "gameinfo.txt").touch()
    sky = SkyboxSettings("sky.hdr", "a" * 64, "test_sky")
    active = Event()
    release = Event()
    inputs = []

    def render(state, terrain, game_dir, profile, **kwargs):
        inputs.append((state.skybox, game_dir))
        if game_dir == str(original) and state.skybox is None:
            active.set()
            if not release.wait(5):
                raise AppearanceError("timed out waiting for the test")
        if game_dir == str(missing):
            raise AppearanceError("texture missing")
        return AppearanceImage(np.zeros((8, 16, 3), dtype=np.uint8), 16, 8)

    monkeypatch.setattr("ui.appearance_worker.game_texture_source", lambda path: path)
    monkeypatch.setattr("ui.appearance_worker.render_terrain_appearance", render)
    window = MainWindow(controller, game_dir=original)
    window._confirm_discard_if_dirty = lambda: True
    accepted = []
    set_appearance = window.map_editor.set_terrain_appearance

    def record_appearance(rgb, terrain):
        if rgb is not None:
            accepted.append(terrain)
        set_appearance(rgb, terrain)

    monkeypatch.setattr(window.map_editor, "set_terrain_appearance", record_appearance)

    def choose(folder):
        monkeypatch.setattr("ui.main_window.QFileDialog.getExistingDirectory", lambda *args: str(folder))
        window._choose_game_dir()

    try:
        assert active.wait(5), "a pre-generated project starts rendering on open"
        controller.execute(SetSkybox(sky))
        choose(missing)
        release.set()
        window.wait_for_appearance()
        assert inputs == [(None, str(original)), (sky, str(missing))]
        assert accepted == []
        assert not window.map_editor.showing_game_look
        assert window.map_editor._terrain_qimage() is not None
        assert "texture missing" in window.map_editor.hint.text()

        choose(original)
        window.wait_for_appearance()
        terrain = controller.terrain_result
        assert accepted == [terrain]
        assert window.map_editor.showing_game_look

        controller.new_project(new_project_state())
        assert not window.map_editor.showing_game_look
        assert window.map_editor._terrain_qimage() is None
        assert window._appearance_request is None
    finally:
        release.set()
        window.close()


def test_new_project_starts_medium_canyon():
    state = new_project_state()
    assert (state.map_width_hu, state.map_height_hu) == (22528.0, 16384.0)
    assert look_for_settings(state.terrain_settings) == "canyon"
    assert state.terrain_settings.floor_relief_hu == 512.0
    assert state.terrain_settings.floor_relief_wavelength_hu == 4096.0
    assert state.terrain_settings.cover_density == 2.0
    assert state.terrain_settings.route_track_width_hu == 384.0
    assert state.terrain_settings.ground_patch_strength == 0.2


def test_canyon_look_from_flat_sets_relief_tracks_and_default_decoration(app):
    from core import TerrainSettings

    controller, panel = _panel(app, new_project_state(terrain_settings=TerrainSettings()))
    assert controller.draft_state.terrain_settings.cover_density == 0.0
    assert panel.simple_panel.apply_look("canyon")
    settings = controller.draft_state.terrain_settings
    assert look_for_settings(settings) == "canyon"
    assert settings.floor_relief_hu == 512.0
    assert settings.floor_relief_wavelength_hu == 4096.0
    assert settings.route_track_width_hu == 384.0
    assert settings.ground_patch_strength == 0.2
    assert settings.cover_density == 2.0
    controller.undo()
    assert controller.draft_state.terrain_settings.style is TerrainStyle.FLAT
    # Legacy alias still resolves cleanly to Canyon.
    assert panel.simple_panel.apply_look("rugged_canyon")
    assert look_for_settings(controller.draft_state.terrain_settings) == "canyon"


def test_simple_map_size_scales_layout_proportionally_and_undoes(app):
    controller, panel = _panel(app)
    before = controller.draft_state
    simple = panel.simple_panel
    medium = next(index for index, item in enumerate(MAP_SIZES) if item[0] == "Medium")
    simple.size_combo.setCurrentIndex(medium)
    simple._size_chosen(medium)
    after = controller.draft_state
    sx = MAP_SIZES[medium][1] / before.map_width_hu
    sy = MAP_SIZES[medium][2] / before.map_height_hu
    assert (after.map_width_hu, after.map_height_hu) == MAP_SIZES[medium][1:]
    assert after.be_base.x == pytest.approx(before.be_base.x * sx)
    assert after.nf_base.x == pytest.approx(before.nf_base.x * sx)
    assert after.resources[0].x == pytest.approx(before.resources[0].x * sx)
    assert after.resources[0].y == pytest.approx(before.resources[0].y * sy)
    assert after.junctions[0].x == pytest.approx(before.junctions[0].x * sx)
    assert after.routes[0].points[0].x == pytest.approx(before.routes[0].points[0].x * sx)
    controller.undo()
    assert controller.draft_state == before


def test_map_editor_canyon_pad_footprints_match_settings(app):
    from core import TerrainSettings

    controller = ProjectController(load_project(EXAMPLE))
    editor = MapEditor(controller)
    guides = editor._pad_footprints()
    radii = [radius for _point, radius, _color in guides]
    assert len(guides) == 2 + len(controller.state.junctions) + len(controller.state.resources)
    assert pytest.approx(2048.0) in radii
    assert pytest.approx(1800.0) in radii
    assert pytest.approx(512.0) in radii
    double_rings = editor._pad_double_rings_with_selection()
    assert len(double_rings) == len(guides)
    for _pt, flat_r, smooth_r, _color, _sel, _is_b in double_rings:
        assert smooth_r > flat_r
    editor.resize(640, 480)
    editor.grab()  # exercises _draw_pad_guides without errors

    flat_editor = MapEditor(ProjectController(new_project_state(terrain_settings=TerrainSettings())))
    assert flat_editor._pad_footprints() == ()


def test_export_for_empires_opens_detected_empires_directory(app, monkeypatch, tmp_path):
    empires_dir = tmp_path / "SteamLibrary" / "steamapps" / "common" / "Empires" / "empires"
    empires_dir.mkdir(parents=True)
    (empires_dir / "gameinfo.txt").write_text("GameInfo {}\n", encoding="utf-8")

    controller = _generated_controller()
    window = MainWindow(controller, game_dir=empires_dir)
    window._confirm_discard_if_dirty = lambda: True
    opened_dirs: list[str] = []

    def fake_save_dialog(_parent, _caption, directory, _filter):
        opened_dirs.append(directory)
        return "", ""

    monkeypatch.setattr("ui.main_window.QFileDialog.getSaveFileName", fake_save_dialog)
    try:
        window.wait_for_appearance()
        window._export_starter_vmf()
        expected_name = f"{controller.state.map_name}.vmf"
        assert opened_dirs == [str(empires_dir / expected_name)]
    finally:
        window.wait_for_appearance()
        window.close()

    # Without an Empires folder, falls back cleanly to just the map filename.
    fallback_window = MainWindow(_generated_controller(), game_dir=None)
    fallback_window._confirm_discard_if_dirty = lambda: True
    opened_dirs.clear()
    try:
        fallback_window._export_starter_vmf()
        assert opened_dirs == [f"{fallback_window.controller.state.map_name}.vmf"]
    finally:
        fallback_window.close()


def test_save_as_appends_json_and_open_remembers_project_dir(app, monkeypatch, tmp_path):
    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    save_dir = tmp_path / "maps"
    save_dir.mkdir()
    window = MainWindow(ProjectController(new_project_state()), settings=settings)
    window._confirm_discard_if_dirty = lambda: True

    monkeypatch.setattr(
        "ui.main_window.QFileDialog.getSaveFileName",
        lambda *_args: (str(save_dir / "my_map"), "V2 Project (*.json)"),
    )
    opened_start_dirs: list[str] = []

    def fake_open(_parent, _caption, directory, _filter):
        opened_start_dirs.append(directory)
        return str(save_dir / "my_map.json"), "V2 Project (*.json)"

    monkeypatch.setattr("ui.main_window.QFileDialog.getOpenFileName", fake_open)
    try:
        assert window._save_project_as()
        saved_file = save_dir / "my_map.json"
        assert saved_file.is_file()
        assert not (save_dir / "my_map").exists()
        assert window.controller.project_path == saved_file
    finally:
        window.close()

    reopened = MainWindow(ProjectController(new_project_state()), settings=settings)
    reopened._confirm_discard_if_dirty = lambda: True
    try:
        reopened._open_project()
        assert opened_start_dirs == [str(save_dir)]
        assert reopened.controller.project_path == save_dir / "my_map.json"
    finally:
        reopened.close()


def test_3d_view_keeps_water_and_updates_trees_after_a_prop_slider(app, monkeypatch):
    """A pending edit has no terrain result: the 3D view used to drop the sea and never got it back."""

    import ui.viewport_3d as viewport_module
    from core import generate_random_layout, generate_terrain

    look = next(item for item in LOOKS if item.key == "coast")
    state = new_project_state(seed=3)
    state = replace(
        state,
        terrain_settings=replace(
            state.terrain_settings, style=look.style, terrain_height_hu=look.default_height_hu,
            **dict((*look.shaping, *look.extra_settings)),
        ),
    )
    state = generate_random_layout(state, 424242)
    controller = ProjectController(replace(state, terrain_result=generate_terrain(state)))
    window = MainWindow(controller, settings=None)
    window.show()
    scenes = []
    original = viewport_module.build_water_mesh

    def record(scene_state, field):
        mesh = original(scene_state, field)
        scenes.append((scene_state.terrain_settings.tree_amount, mesh))
        return mesh

    monkeypatch.setattr(viewport_module, "build_water_mesh", record)
    try:
        window.map_editor.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        trees = len([p for p in window.viewport_3d.canvas._props if p.kind_id in ("tree", "tree_small")])
        window.terrain_workflow_panel.simple_panel.amount_sliders["tree_amount"].setValue(8)
        assert controller.terrain_generation_pending
        deadline = time.monotonic() + 40.0
        while (
            controller.terrain_generation_pending or controller.terrain_views_pending or window._generation_running
        ) and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert not controller.terrain_generation_pending
        app.processEvents()
        assert scenes and all(mesh is not None and mesh.vertex_count > 0 for _amount, mesh in scenes)
        assert len([p for p in window.viewport_3d.canvas._props if p.kind_id in ("tree", "tree_small")]) > trees
    finally:
        controller._saved_state = controller.document_state  # no save question on close
        window.close()


def test_mountain_fortress_is_hidden_behind_disabled_work_in_progress_ui_items(app):
    controller, panel = _panel(app)
    simple = panel.simple_panel
    expert = panel.settings_panel

    # Simple Mode dropdown: Mountain Fortress is hidden behind disabled "Work in Progress".
    mf_simple_idx = simple.look_combo.findData("mountain_fortress")
    assert mf_simple_idx >= 0
    assert simple.look_combo.itemText(mf_simple_idx) == "Work in Progress"
    assert "Mountain Fortress" not in simple.look_combo.itemText(mf_simple_idx)
    simple_item = simple.look_combo.model().item(mf_simple_idx)
    assert simple_item is not None and not simple_item.isEnabled()

    # Selecting it via user handler must not change the active style.
    before_style = controller.draft_state.terrain_settings.style
    simple._look_chosen(mf_simple_idx)
    assert controller.draft_state.terrain_settings.style is before_style

    # Expert Mode dropdown: MOUNTAIN_FORTRESS is hidden behind disabled "Work in Progress".
    mf_expert_idx = expert.style_combo.findData(TerrainStyle.MOUNTAIN_FORTRESS)
    assert mf_expert_idx >= 0
    assert expert.style_combo.itemText(mf_expert_idx) == "Work in Progress"
    assert "MOUNTAIN_FORTRESS" not in expert.style_combo.itemText(mf_expert_idx)
    expert_item = expert.style_combo.model().item(mf_expert_idx)
    assert expert_item is not None and not expert_item.isEnabled()

    # The 5 public archetypes remain enabled and selectable.
    for key in ("canyon", "coast", "islands", "highlands", "mesa"):
        idx = simple.look_combo.findData(key)
        assert idx >= 0
        item = simple.look_combo.model().item(idx)
        assert item is not None and item.isEnabled()
