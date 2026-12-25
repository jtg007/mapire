"""AP 13 regression tests: unified 28 px top-bar studio design, Overview removal & Elevation Scale pill."""

from __future__ import annotations

import math
import re

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QLabel, QWidgetAction

from core import generate_terrain
from core.playtest_sim import PlaytestMode
from ui.main_window import MainWindow
from ui.map_layers import MapOverlayFlags
from ui.map_overlay import VIEW_3D, VIEW_LAYOUT, VIEW_TERRAIN, VIEW_TOPO, MapViewSwitch
from ui.minimap_dock import MinimapPanel
from ui.project_controller import ProjectController, new_project_state
from ui.theme import ACCENT, ACCENT_TEXT, STYLE_SHEET, apply_theme
from ui.viewport_3d import TerrainViewport3D
from ui.viewport_header_style import (
    ELEVATION_SCALE_OPTIONS,
    HEADER_ACTIVE_BG,
    HEADER_ACTIVE_BORDER,
    HEADER_ACTIVE_TEXT,
    HEADER_BAR_HEIGHT,
    HEADER_CONTROL_HEIGHT,
    HEADER_SEGMENT_INNER_HEIGHT,
    HEADER_WARN_BG,
    HEADER_WARN_BORDER,
    HEADER_WARN_TEXT,
    StudioDropdownButton,
    build_viewport_header_stylesheet,
)


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance()
    if instance is None:
        instance = QApplication([])
    apply_theme(instance)
    return instance


def _css_block(qss: str, selector: str) -> str:
    pattern = re.compile(rf"{re.escape(selector)}\s*\{{([^}}]*)\}}", re.MULTILINE)
    match = pattern.search(qss)
    assert match is not None, f"Missing QSS block for selector: {selector}"
    return match.group(1)


def test_top_bar_and_minimap_stylesheet_uses_calm_studio_tokens_without_bright_blue_pills() -> None:
    qss = build_viewport_header_stylesheet()
    assert qss.strip() in STYLE_SHEET
    assert "qlineargradient" not in qss.lower()
    assert "qradialgradient" not in qss.lower()
    assert "box-shadow" not in qss.lower()

    # Every active segment/toggle across 2D/3D top bar and minimap uses the calm dark slate-blue token set
    for selector in (
        "QToolButton#mapSegmentButton:checked",
        "QToolButton#minimapSegmentButton:checked",
        "QToolButton#minimapOverlayToggle:checked",
        "QToolButton#mapLayerButton:checked",
    ):
        block = _css_block(qss, selector)
        assert HEADER_ACTIVE_BG in block
        assert HEADER_ACTIVE_BORDER in block
        assert HEADER_ACTIVE_TEXT in block
        assert ACCENT not in block, f"{selector} must not use harsh baby-blue ACCENT fill ({ACCENT})"
        assert ACCENT_TEXT not in block, f"{selector} must not use dark ACCENT_TEXT ({ACCENT_TEXT})"

    # Calm amber warning pill styling (no gradients/shadows)
    warn_block = _css_block(qss, "QToolButton#elevationScaleWarnPill")
    assert HEADER_WARN_BG in warn_block
    assert HEADER_WARN_BORDER in warn_block
    assert HEADER_WARN_TEXT in warn_block

    # Fix Sym hides Fusion default arrow so custom vector chevron matches Overlays & Vehicle Picker
    split_arrow = _css_block(qss, "QToolButton#mapLayerSplitButton::menu-arrow")
    assert "image: none" in split_arrow


def test_3d_overview_menu_removed_and_camera_shortcuts_remain_active(app: QApplication) -> None:
    state = new_project_state()
    terrain = generate_terrain(state, grid_width=65, grid_height=65)
    ctrl = ProjectController(state)
    vp = TerrainViewport3D(ctrl)
    vp.resize(1200, 720)
    vp.set_scene(state, terrain, MapOverlayFlags())
    vp.show()
    app.processEvents()
    try:
        # Redundant Overview dropdown menu & camera_bar are gone
        assert not hasattr(vp, "camera_bar")
        assert not hasattr(vp, "camera_menu")
        assert not hasattr(vp, "camera_menu_button")
        header_texts = [
            btn.text() for btn in vp.header_bar.findChildren(type(vp.in_game_button))
        ]
        assert all("Overview" not in txt for txt in header_texts)

        # Direct keyboard shortcuts G (ground level) and F (overview/focus) stay active
        assert vp._focus_shortcut.isEnabled()
        assert vp._ground_shortcut.isEnabled()

        vp.reset_overview()
        overview_dist = float(vp.camera.distance_hu)
        assert overview_dist > 2000.0

        ev_g = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_G, Qt.KeyboardModifier.NoModifier)
        vp.canvas.keyPressEvent(ev_g)
        ground_dist = float(vp.camera.distance_hu)
        assert ground_dist < overview_dist

        ev_f = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_F, Qt.KeyboardModifier.NoModifier)
        vp.canvas.keyPressEvent(ev_f)
        assert float(vp.camera.distance_hu) == pytest.approx(overview_dist, rel=1e-3)

        # Also verify QShortcut slot paths work when focus is outside _GLCanvas3D
        vp._on_ground_level_shortcut_3d()
        assert float(vp.camera.distance_hu) < overview_dist
        vp._on_focus_or_overview_shortcut_3d()
        assert float(vp.camera.distance_hu) == pytest.approx(overview_dist, rel=1e-3)
    finally:
        vp.close()
        app.processEvents()


def test_elevation_scale_lives_in_overlays_menu_and_warning_pill_resets_to_1x(app: QApplication) -> None:
    state = new_project_state()
    terrain = generate_terrain(state, grid_width=65, grid_height=65)
    ctrl = ProjectController(state)
    vp = TerrainViewport3D(ctrl)
    vp.resize(1200, 720)
    vp.set_scene(state, terrain, MapOverlayFlags())
    vp.show()
    app.processEvents()
    try:
        # Elevation Scale section & segmented selector live inside Overlays menu
        menu_widgets = [
            act.defaultWidget()
            for act in vp.overlays_menu.actions()
            if isinstance(act, QWidgetAction) and act.defaultWidget() is not None
        ]
        section_titles = [w.text() for w in menu_widgets if isinstance(w, QLabel)]
        assert "ELEVATION SCALE" in section_titles
        assert vp.elevation_scale_row in menu_widgets
        assert tuple(vp.elevation_scale_row.scale_buttons.keys()) == ELEVATION_SCALE_OPTIONS

        # At 1× default: warning pill is hidden and 1× is checked
        assert math.isclose(vp.canvas.z_scale, 1.0, abs_tol=1e-6)
        assert vp.elevation_scale_row.scale_buttons[1.0].isChecked()
        assert not vp.z_scale_warn_pill.isVisibleTo(vp.controls_bar)
        assert vp.z_scale_warn_pill.height() == HEADER_CONTROL_HEIGHT

        # Select 2× via Overlays menu row -> pill appears next to Overlays with calm amber style
        vp.elevation_scale_row.scale_buttons[2.0].click()
        app.processEvents()
        assert math.isclose(vp.canvas.z_scale, 2.0, abs_tol=1e-6)
        assert vp.elevation_scale_row.scale_buttons[2.0].isChecked()
        assert vp.z_scale_warn_pill.isVisibleTo(vp.controls_bar)
        assert "2×" in vp.z_scale_warn_pill.text()
        assert vp.z_scale_warn_pill.height() == HEADER_CONTROL_HEIGHT

        # Select 1.5× -> pill stays visible and updates text
        vp.elevation_scale_row.scale_buttons[1.5].click()
        app.processEvents()
        assert math.isclose(vp.canvas.z_scale, 1.5, abs_tol=1e-6)
        assert vp.z_scale_warn_pill.isVisibleTo(vp.controls_bar)
        assert "1.5×" in vp.z_scale_warn_pill.text()

        # In-Game mode temporarily hides pill & locks 1×, exiting restores 1.5× & pill
        vp.set_in_game_mode(True)
        app.processEvents()
        assert math.isclose(vp.canvas.z_scale, 1.0, abs_tol=1e-6)
        assert not vp.z_scale_warn_pill.isVisibleTo(vp.controls_bar)
        assert not vp.elevation_scale_row.isEnabled()

        vp.set_in_game_mode(False)
        app.processEvents()
        assert math.isclose(vp.canvas.z_scale, 1.5, abs_tol=1e-6)
        assert vp.z_scale_warn_pill.isVisibleTo(vp.controls_bar)
        assert vp.elevation_scale_row.isEnabled()

        # Playtest mode temporarily hides pill & disables G/F shortcuts, exiting restores both
        vp.set_playtest_mode(PlaytestMode.WALK, spawn_xy=(0.0, 0.0))
        app.processEvents()
        assert not vp.z_scale_warn_pill.isVisibleTo(vp.controls_bar)
        assert not vp._ground_shortcut.isEnabled()
        vp.set_playtest_mode(PlaytestMode.EDITOR)
        app.processEvents()
        assert math.isclose(vp.canvas.z_scale, 1.5, abs_tol=1e-6)
        assert vp.z_scale_warn_pill.isVisibleTo(vp.controls_bar)
        assert vp._ground_shortcut.isEnabled()

        # Single click on the warning pill immediately resets Elevation Scale to 1× and hides the pill
        vp.z_scale_warn_pill.click()
        app.processEvents()
        assert math.isclose(vp.canvas.z_scale, 1.0, abs_tol=1e-6)
        assert vp.elevation_scale_row.scale_buttons[1.0].isChecked()
        assert not vp.z_scale_warn_pill.isVisibleTo(vp.controls_bar)
    finally:
        vp.close()
        app.processEvents()


def test_uniform_28px_header_controls_zero_jump_between_2d_and_3d_and_vector_chevrons(app: QApplication) -> None:
    state = new_project_state()
    terrain = generate_terrain(state, grid_width=33, grid_height=33)
    ctrl = ProjectController(state)
    ctrl.replace_terrain(terrain)
    win = MainWindow(ctrl, settings=None)
    win.resize(1440, 860)
    win.show()
    app.processEvents()
    try:
        win.map_editor.set_view_mode(VIEW_TERRAIN, user=False)
        app.processEvents()

        # 2D header bar and controls all strictly match 36 px bar / 28 px control heights
        me = win.map_editor
        assert me.header_bar.height() == HEADER_BAR_HEIGHT
        seg_2d = me.view_switch.buttons[VIEW_LAYOUT].parentWidget()
        assert seg_2d is not None and seg_2d.height() == HEADER_CONTROL_HEIGHT
        for btn in me.view_switch.buttons.values():
            assert btn.height() == HEADER_SEGMENT_INNER_HEIGHT
            assert btn.objectName() == "mapSegmentButton"
        for ctrl_btn in (
            me.view_switch.fit_button,
            me.layers_bar.overlays_button,
            me.layers_bar.symmetry_button,
            me.layers_bar.fix_symmetry_button,
            me.layers_bar.snap_button,
        ):
            assert ctrl_btn.height() == HEADER_CONTROL_HEIGHT

        # Record exact 2D view_switch & Fit geometry inside header_bar
        geo_2d_switch = me.view_switch.geometry()
        geo_2d_fit = me.view_switch.fit_button.geometry()
        geo_2d_3d_btn = me.view_switch.buttons[VIEW_3D].geometry()

        # Switch to 3D via view switch and verify exact 0-pixel jump
        me.view_switch.buttons[VIEW_3D].click()
        app.processEvents()
        vp = win.viewport_3d
        assert vp.isVisible()
        assert vp.header_bar.height() == HEADER_BAR_HEIGHT

        geo_3d_switch = vp.view_switch.geometry()
        geo_3d_fit = vp.view_switch.fit_button.geometry()
        geo_3d_3d_btn = vp.view_switch.buttons[VIEW_3D].geometry()
        assert geo_3d_switch == geo_2d_switch
        assert geo_3d_fit == geo_2d_fit
        assert geo_3d_3d_btn == geo_2d_3d_btn

        # PlaytestModeBar uses the identical segmented pill style (28 px trough + mapSegmentButton)
        playtest_seg = vp.playtest_bar._buttons[PlaytestMode.EDITOR].parentWidget()
        assert playtest_seg is not None
        assert playtest_seg.objectName() == "viewportSegmentGroup"
        assert playtest_seg.height() == HEADER_CONTROL_HEIGHT
        for btn in vp.playtest_bar._buttons.values():
            assert btn.objectName() == "mapSegmentButton"
            assert btn.height() == HEADER_SEGMENT_INNER_HEIGHT

        # Every standalone 3D top-bar control is strictly 28 px tall
        vp.set_elevation_scale(2.0)
        app.processEvents()
        for ctrl_btn in (
            vp.view_switch.fit_button,
            vp.playtest_bar.vehicle_button,
            vp.in_game_button,
            vp.z_scale_warn_pill,
            vp.overlays_button,
            vp.symmetry_button,
            vp.fix_symmetry_button,
            vp.snap_button,
        ):
            assert ctrl_btn.height() == HEADER_CONTROL_HEIGHT

        # Unified vector dropdown chevrons (no raw Unicode '▾' mixed into dropdown labels)
        for dropdown in (me.layers_bar.overlays_button, vp.overlays_button, vp.playtest_bar.vehicle_button):
            assert isinstance(dropdown, StudioDropdownButton)
            assert "▾" not in dropdown.text()
        assert "▾" not in me.layers_bar.fix_symmetry_button.text()
        assert "▾" not in vp.fix_symmetry_button.text()

        # 3D -> 2D view switches remain untouched and functional
        vp.view_switch.buttons[VIEW_TOPO].click()
        app.processEvents()
        assert me.isVisible()
        assert me.view_mode == VIEW_TOPO

        me.view_switch.buttons[VIEW_LAYOUT].click()
        app.processEvents()
        assert me.view_mode == VIEW_LAYOUT

        # Minimap mode buttons & Markers toggle share the unified studio segment group & object names
        panel = win.minimap_panel
        assert isinstance(panel, MinimapPanel)
        for btn in panel.minimap_view_buttons.values():
            assert btn.objectName() == "minimapSegmentButton"
        assert panel.minimap_overlay_button.objectName() == "minimapOverlayToggle"
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()
        win.deleteLater()
        app.processEvents()


def test_apply_theme_is_truly_idempotent_and_respects_force(
    app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    apply_theme(app)
    calls: list[str] = []
    orig_set_style = app.setStyle
    orig_set_palette = app.setPalette
    orig_set_qss = app.setStyleSheet

    def _track_style(arg):
        calls.append("style")
        return orig_set_style(arg)

    def _track_palette(arg):
        calls.append("palette")
        return orig_set_palette(arg)

    def _track_qss(arg):
        calls.append("qss")
        return orig_set_qss(arg)

    monkeypatch.setattr(app, "setStyle", _track_style)
    monkeypatch.setattr(app, "setPalette", _track_palette)
    monkeypatch.setattr(app, "setStyleSheet", _track_qss)

    # Repeated idempotent call skips redundant Fusion/palette/QSS repolish
    apply_theme(app)
    assert calls == []

    # force=True bypasses the guard and reapplies all three
    apply_theme(app, force=True)
    assert calls == ["style", "palette", "qss"]

    # External stylesheet drift is detected automatically even with force=False
    calls.clear()
    orig_set_qss("")
    apply_theme(app)
    assert calls == ["style", "palette", "qss"]
    assert app.styleSheet() == STYLE_SHEET


def test_wide_font_header_preserves_zero_jump_and_unclipped_overflow_at_1440x860(
    app: QApplication,
) -> None:
    """Wide font metrics (view_switch >= 390 px at 1440x860) never squeeze view_switch."""

    win: MainWindow | None = None
    try:
        probe = MapViewSwitch(docked=True)
        try:
            probe.ensurePolished()
            for pt in (10.0, 11.5, 13.0, 14.5, 16.0, 16.5, 17.5):
                if probe.sizeHint().width() >= 390:
                    break
                app.setStyleSheet(
                    STYLE_SHEET
                    + "\nQToolButton#mapSegmentButton, QToolButton#mapLayerButton, QToolButton#mapLayerSplitButton "
                    f"{{ font-size: {pt}pt; }}\n"
                )
                probe.ensurePolished()
                app.processEvents()
            assert 390 <= probe.sizeHint().width() <= 520
        finally:
            probe.deleteLater()

        state = new_project_state()
        terrain = generate_terrain(state, grid_width=33, grid_height=33)
        ctrl = ProjectController(state)
        ctrl.replace_terrain(terrain)
        win = MainWindow(ctrl, settings=None)
        win.resize(1440, 860)
        win.show()
        app.processEvents()

        me = win.map_editor
        me.set_view_mode(VIEW_TERRAIN, user=False)
        app.processEvents()

        geo_2d_switch = me.view_switch.geometry()
        geo_2d_fit = me.view_switch.fit_button.geometry()
        geo_2d_3d_btn = me.view_switch.buttons[VIEW_3D].geometry()
        assert geo_2d_switch.width() >= 390
        assert geo_2d_switch.width() >= me.view_switch.sizeHint().width()

        me.view_switch.buttons[VIEW_3D].click()
        app.processEvents()
        vp = win.viewport_3d
        assert vp is not None and vp.isVisible()

        geo_3d_switch = vp.view_switch.geometry()
        geo_3d_fit = vp.view_switch.fit_button.geometry()
        geo_3d_3d_btn = vp.view_switch.buttons[VIEW_3D].geometry()

        # Zero-pixel jump between 2D and 3D even under wide Windows-equivalent font metrics
        assert geo_3d_switch == geo_2d_switch
        assert geo_3d_fit == geo_2d_fit
        assert geo_3d_3d_btn == geo_2d_3d_btn
        assert geo_3d_switch.width() >= vp.view_switch.sizeHint().width()

        # No visible 3D header control is crushed below its sizeHint, and overflow button is live
        for ctrl_btn in (
            vp.view_switch,
            vp.in_game_button,
            vp.overlays_button,
            vp.symmetry_button,
            vp.fix_symmetry_button,
            vp.snap_button,
            vp.playtest_bar.vehicle_button,
        ):
            if ctrl_btn.isVisibleTo(vp.header_bar):
                assert ctrl_btn.width() >= ctrl_btn.sizeHint().width()
        overflow_btn = vp._header_overflow.overflow_button
        assert overflow_btn.isVisibleTo(vp.header_bar)
        assert overflow_btn.height() == HEADER_CONTROL_HEIGHT
        vp._header_overflow._rebuild_overflow_menu()
        assert len(vp._header_overflow.overflow_menu.actions()) >= 1

        # In a wide desktop viewport at standard theme, all 3D controls expand back inline cleanly.
        # Use 3000 px so even headless Windows offscreen fallback fonts (~1.65x wider than Segoe UI)
        # clear the full header including the ortho/grid strip and Z-cutaway button.
        apply_theme(app, force=True)
        win.ensurePolished()
        vp.header_bar.ensurePolished()
        app.processEvents()
        win.resize(3000, 860)
        app.processEvents()
        vp._header_overflow.relayout(refresh_polish=True)
        app.processEvents()
        assert not vp._header_overflow.overflow_button.isVisibleTo(vp.header_bar), (
            f"Unexpected overflow at 3000x860: win_w={win.width()} hdr_w={vp.header_bar.width()} "
            f"nat_w={vp._header_overflow._natural_header_width()} "
            f"tucked={[type(e.widget).__name__ for e in vp._header_overflow.tucked_entries]}"
        )
        assert vp.playtest_bar.vehicle_button.isVisibleTo(vp.header_bar)
        assert vp.snap_button.isVisibleTo(vp.header_bar)
    finally:
        if win is not None:
            win._confirm_discard_if_dirty = lambda: True
            win.close()
            win.deleteLater()
        apply_theme(app, force=True)
        app.processEvents()
