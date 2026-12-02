"""Tests for minimap layout space utilization and switchable analytical views."""

from __future__ import annotations

from dataclasses import replace

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from core import TerrainStyle, load_project
from core.minimap.renderer import render_minimap
from core.terrain.generator import generate_terrain
from tests.test_canyon_shaping import EXAMPLE
from ui.project_controller import ProjectController
from ui.terrain_panel import (
    MINIMAP_VIEWS,
    MINIMAP_VIEW_LAYOUT,
    MINIMAP_VIEW_SLOPE,
    MINIMAP_VIEW_TERRAIN,
    MINIMAP_VIEW_TOPO,
    MINIMAP_VIEW_WALKABLE,
    TerrainWorkflowPanel,
)
from ui.theme import apply_theme


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance() or QApplication([])
    apply_theme(instance)
    return instance


@pytest.fixture(scope="module")
def islands_bundle():
    base = load_project(EXAMPLE)
    state = replace(base, terrain_settings=replace(base.terrain_settings, style=TerrainStyle.ISLANDS))
    terrain = generate_terrain(state)
    minimap = render_minimap(state, terrain)
    return state, terrain, minimap


def _make_panel(app, state, terrain=None, minimap=None):
    controller = ProjectController(state)
    panel = TerrainWorkflowPanel(controller)
    panel.set_expert_mode(False)
    panel.refresh(state, terrain, minimap, busy=False)
    panel.resize(470, 900)
    panel.show()
    app.processEvents()
    return panel


def test_minimap_layout_uses_available_space_without_header_dead_gap(app, islands_bundle):
    state, terrain, minimap = islands_bundle
    panel = _make_panel(app, state, terrain, minimap)
    try:
        group_rect = panel.minimap_group.geometry()
        widget_rect = panel.minimap_widget.geometry()
        hint_rect = panel.minimap_hint_label.geometry()
        map_rect = panel.minimap_widget._map_rect()

        # Header + switcher bar stay compact at the top; minimap claims the bulk of the section.
        assert hint_rect.height() <= 30
        assert widget_rect.top() <= 90
        assert widget_rect.height() >= int(group_rect.height() * 0.75)
        # Aspect-fitted map fills at least one full axis (no double-box letterboxing on Linux or Windows).
        assert map_rect.width() >= widget_rect.width() - 10 or map_rect.height() >= widget_rect.height() - 10
        assert map_rect.top() <= 4.0
        # Fits comfortably inside the 400px minimum sidebar width on Windows and Linux.
        assert panel.minimap_group.minimumSizeHint().width() <= 390
    finally:
        panel.close()


def test_minimap_switchable_views_render_distinct_cached_images(app, islands_bundle):
    state, terrain, minimap = islands_bundle
    panel = _make_panel(app, state, terrain, minimap)
    try:
        seen_modes: list[str] = []
        panel.minimap_widget.view_mode_changed.connect(seen_modes.append)

        images = {}
        for mode_key, _title, _tip in MINIMAP_VIEWS:
            panel.minimap_view_buttons[mode_key].click()
            app.processEvents()
            assert panel.minimap_widget.view_mode == mode_key
            assert panel.minimap_view_buttons[mode_key].isChecked()
            # Ensure paintEvent succeeds cleanly in every mode.
            pix = panel.minimap_widget.grab()
            assert not pix.isNull()
            bg = panel.minimap_widget._background_image()
            if mode_key == MINIMAP_VIEW_LAYOUT:
                assert bg is None
                assert not panel.minimap_overlay_button.isEnabled()
            else:
                assert bg is not None and not bg.isNull()
                assert panel.minimap_overlay_button.isEnabled()
                images[mode_key] = bytes(bg.constBits())

        # Analytical views must actually differ visually from one another.
        assert images[MINIMAP_VIEW_TOPO] != images[MINIMAP_VIEW_SLOPE]
        assert images[MINIMAP_VIEW_TOPO] != images[MINIMAP_VIEW_WALKABLE]
        assert images[MINIMAP_VIEW_SLOPE] != images[MINIMAP_VIEW_WALKABLE]
        assert MINIMAP_VIEW_TOPO in seen_modes
        assert MINIMAP_VIEW_LAYOUT in seen_modes

        # Legend hint updates per view.
        panel.minimap_view_buttons[MINIMAP_VIEW_SLOPE].click()
        assert "12°" in panel.minimap_hint_label.text()
        panel.minimap_view_buttons[MINIMAP_VIEW_WALKABLE].click()
        assert "Blocked" in panel.minimap_hint_label.text()
        panel.minimap_view_buttons[MINIMAP_VIEW_TOPO].click()
        assert "Contours" in panel.minimap_hint_label.text()
    finally:
        panel.close()


def test_minimap_markers_toggle_and_pan_and_no_terrain_fallback(app, islands_bundle):
    state, _terrain, _minimap = islands_bundle
    panel = _make_panel(app, state, terrain=None, minimap=None)
    try:
        # Without terrain, every view still paints safely without crashing.
        for mode_key, _title, _tip in MINIMAP_VIEWS:
            panel.minimap_view_buttons[mode_key].click()
            app.processEvents()
            assert not panel.minimap_widget.grab().isNull()

        # Markers toggle updates widget state.
        panel.minimap_view_buttons[MINIMAP_VIEW_TERRAIN].click()
        assert panel.minimap_widget.show_layout_overlay is True
        panel.minimap_overlay_button.setChecked(False)
        assert panel.minimap_widget.show_layout_overlay is False

        # Click at center of _map_rect emits world (0, 0).
        panned: list[tuple[float, float]] = []
        panel.minimap_widget.pan_requested.connect(lambda x, y: panned.append((x, y)))
        center = panel.minimap_widget._map_rect().center()
        press = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            QPointF(center),
            QPointF(center),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        panel.minimap_widget.mousePressEvent(press)
        assert len(panned) == 1
        assert abs(panned[0][0]) < 150.0
        assert abs(panned[0][1]) < 150.0

        with pytest.raises(ValueError):
            panel.minimap_widget.set_view_mode("nonexistent")
    finally:
        panel.close()
