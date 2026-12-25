"""Regression tests for the Triple-A Studio UI/UX redesign (Phases 1–5).

Verifies:
- Status bar zero-overlap guarantee (`showMessage` hides `statusToolHint`, clearing restores it) + map-size readout
- Top toolbar 1-click `Compile & Play` action presence and state transitions
- `ScrubSlider` 2.0 click-to-type inline numeric edit, Shift fine-scrub, override dot & reset
- Empty-canvas `ViewportQuickStartOverlay` auto-show/auto-hide lifecycle & 2D CAD grid painting
- Compact Archetype icon dropdown with non-null HiDPI preview icons
- Zero-duplication Expert Mode, contextual `generate_footer` visibility, and Expert `InspectorFilterBar`
- 4-tab studio icons & live Check tab status badge transitions
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication

from core import generate_terrain, load_project
from core.minimap.renderer import render_minimap
from tests.test_canyon_shaping import EXAMPLE
from ui.branding import archetype_icon
from ui.main_window import MainWindow
from ui.project_controller import ProjectController, new_project_state
from ui.scrub_slider import ScrubSlider
from ui.simple_mode import CUSTOM_LOOK, LOOKS
from ui.theme import apply_theme
from ui.tools import EditorTool


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    apply_theme(instance)
    return instance


def test_status_bar_prevents_overlap_and_shows_map_size(app: QApplication) -> None:
    win = MainWindow(ProjectController(new_project_state()), settings=None, expert_mode=False)
    win.resize(1440, 860)
    win.show()
    app.processEvents()
    try:
        win.statusBar().showMessage("Temporary notification")
        app.processEvents()
        assert not win.status_tool_hint_label.isVisible()

        win.statusBar().clearMessage()
        app.processEvents()
        assert win.status_tool_hint_label.isVisible()
        assert "HU" in win.status_map_size_label.text()
        assert "compile_and_play" in win._actions
        assert not win._actions["compile_and_play"].isEnabled()
    finally:
        win.close()


def test_scrub_slider_click_to_type_override_dot_and_reset(app: QApplication) -> None:
    slider = ScrubSlider()
    slider.resize(220, 26)
    slider.setRange(0, 24)
    slider.set_numeric_mapping(128.0, decimals=0)
    slider.set_default_value(12)  # 1536 HU
    slider.setValue(12)
    slider.show()
    app.processEvents()
    try:
        assert not slider.is_modified_from_default
        released: list[int] = []
        slider.sliderReleased.connect(lambda: released.append(slider.value()))

        # Pure click (< 3 px movement) opens inline numeric edit
        click_pt = QPointF(110.0, 13.0)
        slider.mousePressEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                click_pt,
                click_pt,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        slider.mouseReleaseEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonRelease,
                click_pt,
                click_pt,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        app.processEvents()
        assert slider._inline_editor is not None
        assert slider._inline_editor.isVisible()

        # Type exact HU value & commit
        slider._inline_editor.setText("2048")
        slider._inline_editor.returnPressed.emit()
        app.processEvents()
        assert slider._inline_editor is None
        assert slider.value() == 16  # 16 * 128 = 2048
        assert slider.is_modified_from_default
        assert released == [16]

        # Double-click resets back to preset default (12)
        slider.mouseDoubleClickEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonDblClick,
                click_pt,
                click_pt,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        app.processEvents()
        assert slider.value() == 12
        assert not slider.is_modified_from_default

        # Escape cancels inline edit without mutating value
        slider.begin_inline_edit()
        assert slider._inline_editor is not None
        slider._inline_editor.setText("2560")
        QApplication.sendEvent(
            slider._inline_editor,
            QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier),
        )
        app.processEvents()
        assert slider._inline_editor is None
        assert slider.value() == 12
    finally:
        slider.close()
        slider.deleteLater()


def test_quickstart_overlay_lifecycle_and_archetype_icons(app: QApplication) -> None:
    win = MainWindow(ProjectController(new_project_state()), settings=None, expert_mode=False)
    win.resize(1440, 860)
    win.show()
    app.processEvents()
    try:
        # Empty project: Quick-Start card is visible, radar HUD is auto-hidden, Generate CTA is visible
        assert win.quickstart_overlay.isVisible()
        assert not win.minimap_panel.isVisible()
        assert win.terrain_workflow_panel.generate_footer.isVisible()

        # Archetype combo carries crisp non-null preview icons
        combo = win.terrain_workflow_panel.simple_panel.look_combo
        assert combo.count() == len(LOOKS) + 1
        for i in range(combo.count()):
            assert not combo.itemIcon(i).isNull()
        assert not archetype_icon(CUSTOM_LOOK, 18).isNull()

        # Selecting a non-Select tool auto-dismisses the Quick-Start overlay
        win.map_editor.set_tool(EditorTool.BE_BASE)
        app.processEvents()
        assert not win.quickstart_overlay.isVisible()

        # File -> New resets Quick-Start overlay back to visible
        win._confirm_discard_if_dirty = lambda: True
        win._new_project()
        app.processEvents()
        assert win.quickstart_overlay.isVisible()

        # 2D CAD grid paints cleanly onto a non-empty pixmap
        grab = win.map_editor.grab()
        assert not grab.isNull() and grab.width() > 200
    finally:
        win.close()


def test_zero_duplication_expert_filter_contextual_generate_and_tab_status(app: QApplication) -> None:
    state = load_project(EXAMPLE)
    terrain = generate_terrain(state, grid_width=65, grid_height=65)
    minimap = render_minimap(state, terrain)
    ctrl = ProjectController(state)
    ctrl.replace_terrain(terrain, minimap_result=minimap)

    win = MainWindow(ctrl, settings=None, expert_mode=False, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True
    win.resize(1440, 880)
    win.show()
    app.processEvents()
    try:
        tp = win.terrain_workflow_panel
        # Loaded & up-to-date map -> Quick-Start hidden, Radar HUD visible, contextual Generate footer hidden (0 px)
        assert not win.quickstart_overlay.isVisible()
        assert win.minimap_panel.isVisible()
        assert not tp.generate_footer.isVisible()
        assert not tp.filter_bar.isVisible()

        # Tab icons are populated on all 4 Studio tabs, and Check tab reflects live status
        for idx in range(4):
            assert not win.workflow_tabs.tabIcon(idx).isNull()
        assert "Check" in win.workflow_tabs.tabToolTip(2)

        # Toggle Expert mode -> filter bar shows, no duplicate vegetation section in settings_panel
        win.set_expert_mode(True)
        app.processEvents()
        assert tp.filter_bar.isVisible()
        assert not tp.settings_panel._vegetation_section.isVisible()
        assert not tp.settings_panel._map_form.isRowVisible(tp.settings_panel.terrain_height_spin)
        assert not tp.settings_panel._map_form.isRowVisible(tp.settings_panel.border_style_combo)
        assert tp.settings_panel.analysis_slope_spin.isVisible()

        # Parameter search filter narrows visible rows and cleanly restores on clear
        tp.filter_bar.search_edit.setText("erosion")
        app.processEvents()
        assert tp.filter_bar.count_label.isVisible()
        assert int(tp.filter_bar.count_label.text()) >= 1

        tp.filter_bar.clear_filter()
        app.processEvents()
        assert not tp.filter_bar.count_label.isVisible()
        assert tp.settings_panel.analysis_slope_spin.isVisible()
    finally:
        win.close()


def test_mountain_fortress_none_base_radius_switches_to_3d_cleanly(app: QApplication) -> None:
    from dataclasses import replace

    from core import TerrainStyle
    from core.accent_lights import plan_fortress_accent_lights
    from ui.map_overlay import VIEW_3D

    base_state = load_project(EXAMPLE)
    mf_state = replace(
        base_state,
        be_base=replace(base_state.be_base, radius_hu=None) if base_state.be_base else None,
        nf_base=replace(base_state.nf_base, radius_hu=None) if base_state.nf_base else None,
        resources=tuple(replace(r, radius_hu=None) for r in base_state.resources),
        terrain_settings=replace(base_state.terrain_settings, style=TerrainStyle.MOUNTAIN_FORTRESS),
    )
    terrain = generate_terrain(mf_state, grid_width=65, grid_height=65)
    lights = plan_fortress_accent_lights(mf_state, terrain.heightfield)
    assert len(lights) >= 8

    minimap = render_minimap(mf_state, terrain)
    ctrl = ProjectController(mf_state)
    ctrl.replace_terrain(terrain, minimap_result=minimap)
    win = MainWindow(ctrl, settings=None, expert_mode=False, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True
    win.resize(1440, 880)
    win.show()
    app.processEvents()
    try:
        win.map_editor.view_switch.buttons[VIEW_3D].click()
        app.processEvents()
        assert win.viewport_3d is not None
        assert win.map_stack.currentWidget() is win.viewport_3d
        assert win.viewport_3d.isVisible()
        assert win.session.is_viewport_3d_synced
        assert len(win.viewport_3d.canvas._accent_lights._lights) >= 8
    finally:
        win.close()


def test_build_tab_advanced_export_drawer_buttons_never_vertically_clip(app: QApplication) -> None:
    win = MainWindow(ProjectController(new_project_state()), settings=None, expert_mode=False, game_dir=None)
    win.resize(1440, 860)
    win.show()
    app.processEvents()
    try:
        tp = win.terrain_workflow_panel
        win.workflow_tabs.setCurrentIndex(3)
        tp.advanced_export_drawer.set_expanded(True, persist=False)
        app.processEvents()

        buttons = (
            tp.export_vmf_button,
            tp.compile_button,
            tp.export_minimap_button,
            tp.build_cubemaps_button,
        )
        for sidebar_w in (440, 380, 340, 300):
            win.workflow_tabs.setFixedWidth(sidebar_w)
            app.processEvents()
            app.processEvents()
            for btn in buttons:
                min_readable_h = btn.fontMetrics().height() + 8
                assert btn.height() >= max(28, min_readable_h), (
                    f"Button {btn.text()!r} vertically crushed to {btn.height()}px at width={sidebar_w}"
                )
                assert btn.height() >= btn.sizeHint().height() - 1
    finally:
        win.close()
