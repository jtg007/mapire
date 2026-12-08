"""Regression tests guarding Qt widget cleanup across repeated MainWindow lifecycles."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from core import generate_terrain
from tests.conftest import cleanup_qt_top_level_widgets
from ui.main_window import MainWindow
from ui.map_overlay import VIEW_3D
from ui.project_controller import ProjectController, new_project_state
from ui.theme import apply_theme


def test_repeated_main_window_lifecycles_do_not_accumulate_qt_widgets() -> None:
    """QApplication.allWidgets() stays bounded across multiple 2D + 3D window lifecycles."""

    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    cleanup_qt_top_level_widgets()
    baseline_widgets = len(app.allWidgets())
    peak_widgets = 0
    post_cycle_counts: list[int] = []

    for cycle in range(5):
        state = new_project_state()
        terrain = generate_terrain(state, grid_width=17, grid_height=17)
        ctrl = ProjectController(state)
        ctrl.replace_terrain(terrain)
        win = MainWindow(ctrl, settings=None)
        win._confirm_discard_if_dirty = lambda: True
        win.resize(1280, 760)
        win.show()
        app.processEvents()
        if cycle % 2 == 0:
            win.map_editor.view_switch.buttons[VIEW_3D].click()
            app.processEvents()
        peak_widgets = max(peak_widgets, len(app.allWidgets()))
        win.close()
        del win
        cleanup_qt_top_level_widgets()
        post_cycle_counts.append(len(app.allWidgets()))

    assert peak_widgets > baseline_widgets + 500
    assert max(post_cycle_counts) <= baseline_widgets + 50
    assert post_cycle_counts[-1] <= post_cycle_counts[0] + 10
