"""Regression tests for the pinned, resizable, collapsible & floatable right-side Minimap dock (AP-3)."""

from __future__ import annotations

from dataclasses import replace

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, QSettings, Qt
from PySide6.QtGui import QFont, QMouseEvent
from PySide6.QtWidgets import QApplication, QScrollArea

from core import Point2D, TerrainStyle, load_project
from core.minimap.renderer import render_minimap
from core.terrain.generator import generate_terrain
from tests.test_canyon_shaping import EXAMPLE
from ui.main_window import MainWindow
from ui.minimap_dock import (
    MINIMAP_COLLAPSED_KEY,
    MINIMAP_HEIGHT_KEY,
    MINIMAP_MIN_HEIGHT,
    MINIMAP_VIEWS,
    MINIMAP_VIEW_LAYOUT,
    MINIMAP_VIEW_SLOPE,
    MINIMAP_VIEW_TERRAIN,
    MINIMAP_VIEW_TOPO,
    MINIMAP_VIEW_WALKABLE,
    MINIMAP_VISIBLE_KEY,
    MinimapPanel,
    MinimapPreviewWidget,
)
from ui.project_controller import ProjectController
from ui.theme import apply_theme


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance() or QApplication([])
    apply_theme(instance)
    return instance


@pytest.fixture(scope="module")
def minimap_bundle():
    base = load_project(EXAMPLE)
    state = replace(base, terrain_settings=replace(base.terrain_settings, style=TerrainStyle.ISLANDS))
    terrain = generate_terrain(state)
    minimap = render_minimap(state, terrain)
    return state, terrain, minimap


def _make_window(
    app,
    minimap_bundle,
    *,
    settings: QSettings | None = None,
    expert_mode: bool = False,
    size: tuple[int, int] = (1440, 900),
) -> MainWindow:
    state, terrain, minimap = minimap_bundle
    ctrl = ProjectController(state)
    ctrl.replace_terrain(terrain, minimap_result=minimap)
    win = MainWindow(ctrl, settings=settings, expert_mode=expert_mode, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True
    win.resize(*size)
    win.show()
    app.processEvents()
    return win


def test_minimap_detached_from_terrain_scroll_and_pinned_across_scroll_and_tabs(app, minimap_bundle):
    win = _make_window(app, minimap_bundle, expert_mode=False)
    try:
        # MinimapPreviewWidget is no longer embedded inside TerrainWorkflowPanel or its QScrollArea
        assert win.terrain_workflow_panel.findChildren(MinimapPreviewWidget) == []
        terrain_scroll = win.workflow_tabs.widget(0)
        assert isinstance(terrain_scroll, QScrollArea)
        assert terrain_scroll.findChildren(MinimapPreviewWidget) == []

        # Backward-compatible references still resolve to the single live radar minimap widget
        assert win.terrain_workflow_panel.minimap_widget is win.minimap_widget
        assert win.terrain_workflow_panel.minimap_group is win.minimap_panel
        assert win.right_splitter.indexOf(win.workflow_tabs) == 0
        assert win.right_splitter.indexOf(win.minimap_panel) == -1
        assert win.minimap_panel.parentWidget() is win.map_stack
        assert win.workflow_tabs.height() >= win.right_splitter.height() - 4
        assert win.minimap_panel.isVisible()

        # Anchored top-right inside viewport below header bar
        assert win.minimap_panel.x() + win.minimap_panel.width() >= win.map_stack.width() - 20
        assert win.minimap_panel.y() >= 38

        # Switching across every visible tab in Simple mode keeps the radar HUD pinned identically
        pinned_pos = win.minimap_panel.mapTo(win, QPoint(0, 0))
        pinned_size = win.minimap_panel.size()
        for idx in range(win.workflow_tabs.count()):
            if not win.workflow_tabs.isTabVisible(idx):
                continue
            win.workflow_tabs.setCurrentIndex(idx)
            app.processEvents()
            assert win.minimap_panel.isVisible()
            assert win.minimap_panel.mapTo(win, QPoint(0, 0)) == pinned_pos
            assert win.minimap_panel.size() == pinned_size

        # Switch to Expert mode, scroll all the way down -> radar stays pinned without width jump
        win.workflow_tabs.setCurrentIndex(0)
        win.set_expert_mode(True)
        app.processEvents()
        expert_pos = win.minimap_panel.mapTo(win, QPoint(0, 0))
        expert_size = win.minimap_panel.size()
        assert win.minimap_panel.isVisible()
        assert expert_size.width() == pinned_size.width()

        vbar = terrain_scroll.verticalScrollBar()
        vbar.setValue(vbar.maximum())
        app.processEvents()
        assert win.minimap_panel.mapTo(win, QPoint(0, 0)) == expert_pos
        assert win.minimap_panel.size() == expert_size

        # All tabs keep radar pinned
        for idx in range(win.workflow_tabs.count()):
            win.workflow_tabs.setCurrentIndex(idx)
            app.processEvents()
            assert win.minimap_panel.isVisible()
            assert win.minimap_panel.mapTo(win, QPoint(0, 0)) == expert_pos
    finally:
        win.close()


def test_minimap_radar_auto_hides_on_empty_project_and_supports_sm_presets(app, minimap_bundle):
    from ui.project_controller import new_project_state

    empty_ctrl = ProjectController(new_project_state())
    empty_win = MainWindow(empty_ctrl, settings=None, expert_mode=False, game_dir=None)
    empty_win._confirm_discard_if_dirty = lambda: True
    empty_win.resize(1440, 900)
    empty_win.show()
    app.processEvents()
    try:
        assert empty_win.minimap_dock.is_panel_visible is True
        assert not empty_win.minimap_panel.isVisible()
    finally:
        empty_win.close()

    win = _make_window(app, minimap_bundle, expert_mode=False, size=(1500, 920))
    try:
        assert win.minimap_dock.radar_size == "S"
        s_w, s_h = win.minimap_panel.width(), win.minimap_panel.height()
        win.minimap_panel.size_toggle_button.click()
        app.processEvents()
        assert win.minimap_dock.radar_size == "M"
        assert win.minimap_panel.width() > s_w + 60
        assert win.minimap_panel.height() > s_h + 60

        # Programmatic resize & preservation across Expert toggle
        win.minimap_dock.set_minimap_height(220)
        app.processEvents()
        small_rect = win.minimap_widget._map_rect()
        small_h = win.minimap_panel.height()

        win.minimap_dock.set_minimap_height(420)
        app.processEvents()
        tall_rect = win.minimap_widget._map_rect()
        tall_h = win.minimap_panel.height()

        assert tall_h > small_h + 150
        assert tall_rect.height() > small_rect.height() + 80
        assert tall_rect.width() > small_rect.width() + 80

        win.set_expert_mode(True)
        app.processEvents()
        assert abs(win.minimap_panel.height() - tall_h) <= 10
        win.set_expert_mode(False)
        app.processEvents()
        assert abs(win.minimap_panel.height() - tall_h) <= 10
    finally:
        win.close()


def test_minimap_collapse_expand_and_view_menu_toggle(app, minimap_bundle):
    win = _make_window(app, minimap_bundle, expert_mode=False)
    try:
        view_menu = next(a.menu() for a in win.menuBar().actions() if a.text() == "View")
        action_texts = [a.text() for a in view_menu.actions() if not a.isSeparator()]
        assert "Minimap Panel" in action_texts
        assert win._actions["minimap_panel"].isChecked() is True

        # Resize to a custom height, then collapse -> shrinks to top-right radar pill (inspector stays 100% tall)
        win.minimap_dock.set_minimap_height(340)
        app.processEvents()
        expanded_h = win.minimap_panel.height()
        tabs_h = win.workflow_tabs.height()

        win.minimap_panel.collapse_button.click()
        app.processEvents()
        assert win.minimap_dock.is_collapsed is True
        assert not win.minimap_widget.isVisible()
        assert win.minimap_panel.height() <= win.minimap_panel.collapsed_height_hint() + 4
        assert win.minimap_panel.width() <= 160
        assert win.workflow_tabs.height() == tabs_h

        # Expand -> restores exact custom height
        win.minimap_panel.collapse_button.click()
        app.processEvents()
        assert win.minimap_dock.is_collapsed is False
        assert win.minimap_widget.isVisible()
        assert abs(win.minimap_panel.height() - expanded_h) <= 6

        # Hide via View menu action -> radar HUD hides
        win._actions["minimap_panel"].trigger()
        app.processEvents()
        assert win._actions["minimap_panel"].isChecked() is False
        assert win.minimap_dock.is_panel_visible is False
        assert not win.minimap_panel.isVisible()

        # Show again -> panel returns at saved expanded height
        win._actions["minimap_panel"].trigger()
        app.processEvents()
        assert win._actions["minimap_panel"].isChecked() is True
        assert win.minimap_dock.is_panel_visible is True
        assert win.minimap_panel.isVisible()
        assert abs(win.minimap_panel.height() - expanded_h) <= 6
    finally:
        win.close()


def test_minimap_float_and_redock_roundtrip_and_pan(app, minimap_bundle):
    win = _make_window(app, minimap_bundle, expert_mode=False)
    try:
        win.minimap_dock.set_minimap_height(330)
        app.processEvents()
        docked_h = win.minimap_panel.height()

        # Detach into floating window via header button
        win.minimap_panel.float_button.click()
        app.processEvents()
        assert win.minimap_dock.is_floating is True
        assert win.minimap_panel.is_floating is True
        assert win.right_splitter.indexOf(win.minimap_panel) == -1
        floating_win = win.minimap_dock._floating_window
        assert floating_win is not None and floating_win.isVisible()
        assert win.minimap_panel.parentWidget() is floating_win
        assert not win.minimap_panel.collapse_button.isVisible()

        # Resizing floating window scales the minimap canvas & click-to-pan still drives 2D editor
        floating_win.resize(560, 560)
        app.processEvents()
        assert win.minimap_widget.width() >= 500
        win.map_editor.transform.zoom_at(2.0, 400.0, 300.0)
        before_screen = win.map_editor.transform.world_to_screen(Point2D(0.0, 0.0))
        rect = win.minimap_widget._map_rect()
        click_pt = QPointF(rect.left() + rect.width() * 0.8, rect.top() + rect.height() * 0.25)
        press = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            click_pt,
            click_pt,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win.minimap_widget.mousePressEvent(press)
        after_screen = win.map_editor.transform.world_to_screen(Point2D(0.0, 0.0))
        assert (after_screen.x, after_screen.y) != (before_screen.x, before_screen.y)

        # Closing the floating window snaps the minimap cleanly back into the viewport radar HUD
        floating_win.close()
        app.processEvents()
        assert win.minimap_dock.is_floating is False
        assert not floating_win.isVisible()
        assert win.minimap_panel.parentWidget() is win.map_stack
        assert win.minimap_panel.isVisible()
        assert win.minimap_panel.collapse_button.isVisible()
        assert abs(win.minimap_panel.height() - docked_h) <= 6
    finally:
        win.close()


def test_minimap_dock_persists_height_collapsed_and_visibility_in_qsettings(app, minimap_bundle, tmp_path):
    settings = QSettings(str(tmp_path / "minimap_dock.ini"), QSettings.Format.IniFormat)
    win = _make_window(app, minimap_bundle, settings=settings, expert_mode=False)
    try:
        win.minimap_dock.set_minimap_height(355)
        app.processEvents()
        assert int(settings.value(MINIMAP_HEIGHT_KEY)) == 355

        win.minimap_dock.set_collapsed(True)
        app.processEvents()
        assert settings.value(MINIMAP_COLLAPSED_KEY, type=bool) is True
    finally:
        win.close()

    # Reopen -> restores collapsed state and saved expanded height when expanded
    win2 = _make_window(app, minimap_bundle, settings=settings, expert_mode=False)
    try:
        assert win2.minimap_dock.is_collapsed is True
        assert win2.minimap_dock.preferred_height == 355
        win2.minimap_dock.set_collapsed(False)
        app.processEvents()
        assert abs(win2.minimap_panel.height() - 355) <= 6

        # Hide panel and verify visibility persists on reopen
        win2.minimap_dock.set_panel_visible(False)
        app.processEvents()
        assert settings.value(MINIMAP_VISIBLE_KEY, type=bool) is False
    finally:
        win2.close()

    win3 = _make_window(app, minimap_bundle, settings=settings, expert_mode=False)
    try:
        assert win3.minimap_dock.is_panel_visible is False
        assert win3._actions["minimap_panel"].isChecked() is False
        assert not win3.minimap_panel.isVisible()
    finally:
        win3.close()


def test_minimap_dock_handles_compact_windows_and_large_dpi_fonts(app, minimap_bundle):
    # Simulate larger Windows 150% DPI / Linux font metrics on a compact 900x650 & 1280x720 window
    win = _make_window(app, minimap_bundle, expert_mode=True, size=(1280, 720))
    try:
        panel = MinimapPanel(pinned=True, collapsible=True, floatable=True)
        large_font = QFont(panel.font())
        large_font.setPointSizeF(13.5)
        panel.setFont(large_font)
        panel.refresh(*minimap_bundle)
        panel.resize(400, 260)
        panel.show()
        app.processEvents()
        try:
            # Must stay inside the 400px minimum sidebar width and avoid vertical button clipping
            assert panel.minimumSizeHint().width() <= 390
            for mode_key, _title, _tip in MINIMAP_VIEWS:
                btn = panel.minimap_view_buttons[mode_key]
                assert btn.height() >= panel.fontMetrics().height()
            assert panel.minimap_overlay_button.height() >= panel.fontMetrics().height()
            assert panel.collapsed_height_hint() >= panel.fontMetrics().height() + 8
            # Every view renders cleanly
            for mode_key, _title, _tip in MINIMAP_VIEWS:
                panel.minimap_view_buttons[mode_key].click()
                app.processEvents()
                assert not panel.minimap_widget.grab().isNull()
        finally:
            panel.close()

        # Compact minimum window size 900x650 in Expert mode keeps viewport, tabs & minimap usable
        win.resize(900, 650)
        app.processEvents()
        assert win.main_splitter.sizes()[0] >= 350
        assert win.workflow_tabs.height() >= 180
        assert win.minimap_panel.height() >= MINIMAP_MIN_HEIGHT
        assert win.minimap_widget._map_rect().width() > 100
        assert win.minimap_widget._map_rect().height() > 100
    finally:
        win.close()
