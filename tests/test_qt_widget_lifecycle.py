"""Regression tests guarding Qt widget cleanup across repeated MainWindow lifecycles."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from pathlib import Path
import tempfile

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from core import generate_terrain
from core.app_paths import user_cache_dir, user_config_dir
from tests.conftest import cleanup_qt_top_level_widgets, worker_isolation_root
from ui.main_window import MainWindow
from ui.map_overlay import VIEW_3D
from ui.project_controller import ProjectController, new_project_state
from ui.theme import apply_theme


def test_worker_environment_isolates_qsettings_caches_and_tempdir() -> None:
    """Each pytest/xdist worker isolates QSettings (INI), AppData/XDG caches, and tempfile root."""

    root = worker_isolation_root()
    assert root is not None and root.is_dir()
    root_resolved = root.resolve()

    assert QSettings.defaultFormat() == QSettings.Format.IniFormat
    for settings in (
        QSettings(),
        QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope, "TerrainGeneratorV2", "editor"),
    ):
        settings.setValue("isolation_probe/value", "ok")
        settings.sync()
        file_path = Path(settings.fileName()).resolve()
        assert file_path.is_relative_to(root_resolved), f"QSettings leaked outside worker root: {file_path}"

    assert user_config_dir().resolve().is_relative_to(root_resolved)
    assert user_cache_dir().resolve().is_relative_to(root_resolved)
    assert Path(tempfile.gettempdir()).resolve().is_relative_to(root_resolved)


def test_main_window_close_shuts_down_3d_prefetcher_timers_and_model_preview() -> None:
    """Closing MainWindow deterministically stops 3D viewport prefetchers, timers, and inspector 3D preview."""

    app = QApplication.instance() or QApplication([])
    state = new_project_state()
    terrain = generate_terrain(state, grid_width=17, grid_height=17)
    ctrl = ProjectController(state)
    ctrl.replace_terrain(terrain)
    win = MainWindow(ctrl, settings=None)
    win._confirm_discard_if_dirty = lambda: True
    win.resize(1280, 760)
    win.show()
    app.processEvents()
    win.map_editor.view_switch.buttons[VIEW_3D].click()
    app.processEvents()

    vp3d = win._viewport_3d
    assert vp3d is not None
    preview_3d = win.vmf_inspector_panel.model_preview_3d

    win.close()
    assert vp3d._ghost_prefetcher._closing is True
    assert not vp3d._playtest_timer.isActive()
    assert not vp3d._sculpt_3d.preview_timer.isActive()
    assert not vp3d.canvas._frame_timer.isActive()
    assert not vp3d.canvas._fly_timer.isActive()
    assert preview_3d._closing is True
    assert preview_3d._about_to_quit_cb is None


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
