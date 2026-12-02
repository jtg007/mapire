"""Focused tests for Mapire branding, logo 3A, Terrain Forge theme, scrub sliders & docked viewport chrome (D-164)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from tools.release_info import load_release_info
from ui.branding import mapire_icon, mapire_pixmap, ui_icon
from ui.main_window import MainWindow
from ui.project_controller import ProjectController, new_project_state
from ui.simple_mode import ScrubSlider
from ui.theme import ACCENT, BACKGROUND, SURFACE, apply_theme

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance() or QApplication([])
    apply_theme(instance)
    return instance


def test_mapire_release_identity_and_logo_assets(app) -> None:
    info = load_release_info(REPO_ROOT)
    assert info.product_name == "Mapire"
    svg_path = REPO_ROOT / "ui" / "assets" / "mapire_logo.svg"
    assert svg_path.is_file()
    assert "<svg" in svg_path.read_text(encoding="utf-8")

    for size in (16, 32, 64, 128):
        pix = mapire_pixmap(size)
        assert not pix.isNull()
        assert pix.deviceIndependentSize().width() == pytest.approx(float(size))
    icon = mapire_icon()
    assert not icon.isNull()
    for name in ("new", "open", "save", "undo", "redo", "reroll", "shuffle", "guide", "generate", "layers", "camera"):
        assert not ui_icon(name).isNull()


def test_terrain_forge_palette_and_window_branding(app) -> None:
    assert BACKGROUND == "#151618"
    assert SURFACE == "#1c1d20"
    assert ACCENT == "#5c9ce6"

    window = MainWindow(ProjectController(new_project_state()))
    try:
        assert window.windowTitle().startswith("Mapire ")
        assert not window.windowIcon().isNull()
        # Docked 2D header bar hosts view switch & layers popover cleanly
        assert window.map_editor.header_bar.objectName() == "viewportHeader"
        assert window.map_editor.view_switch.parentWidget() is window.map_editor.header_bar
        assert window.map_editor.layers_bar.parentWidget() is window.map_editor.header_bar
        assert "Overlays" in window.map_editor.layers_bar.overlays_button.text()

        # Simple mode uses ScrubSliders & clean non-emoji random buttons
        simple = window.terrain_workflow_panel.simple_panel
        assert isinstance(simple.height_slider, ScrubSlider)
        assert isinstance(simple.decoration_slider, ScrubSlider)
        assert "🎲" not in simple.new_variant_button.text()
        assert "🎲" not in simple.random_map_button.text()
        assert "Terrain" in simple.new_variant_button.text()
        assert "Layout" in simple.random_map_button.text()
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_scrub_slider_mouse_drag_updates_and_emits_release(app) -> None:
    slider = ScrubSlider()
    slider.resize(200, 26)
    slider.setRange(0, 24)
    slider.setValue(0)
    released = []
    slider.sliderReleased.connect(lambda: released.append(slider.value()))

    press = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPointF(100.0, 13.0),
        QPointF(100.0, 13.0),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    release = QMouseEvent(
        QMouseEvent.Type.MouseButtonRelease,
        QPointF(150.0, 13.0),
        QPointF(150.0, 13.0),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    slider.mousePressEvent(press)
    assert slider.isSliderDown()
    assert 10 <= slider.value() <= 14
    slider.mouseReleaseEvent(release)
    assert not slider.isSliderDown()
    assert 16 <= slider.value() <= 20
    assert len(released) == 1
    slider.deleteLater()


def test_overlays_popover_rows_and_walkability_fallback_on_saved_terrain(app) -> None:
    from core import load_project
    from ui.map_overlay import PopoverToggleRow

    state = load_project(REPO_ROOT / "examples" / "v2" / "tester_hills_reference.tgv2.json")
    assert state.terrain_result is not None
    assert state.terrain_result.walkability is None

    window = MainWindow(ProjectController(state), game_dir=None)
    try:
        layers = window.map_editor.layers_bar
        routes_btn = layers.layer_buttons["routes"]
        walk_btn = layers.layer_buttons["walkability"]
        assert isinstance(routes_btn, PopoverToggleRow)
        assert isinstance(walk_btn, PopoverToggleRow)
        assert routes_btn._title == "Routes & Waypoints"
        assert "✓" not in routes_btn.text()
        assert walk_btn.isEnabled()

        walk_btn.click()
        assert walk_btn.isChecked()
        assert window.map_editor.overlay_flags.walkability is True
        img = window.map_editor._overlay_qimage("walkability")
        assert img is not None and not img.isNull()
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()
