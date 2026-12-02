"""Tests for the 2D/3D Skybox Bounds overlay and toolbar toggle."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QToolBar

from core import ProjectState
from core.scene.interfaces import InspectionVolume, SceneBounds
from ui.branding import ui_icon
from ui.main_window import MainWindow
from ui.map_layers import MapOverlayFlags
from ui.mesh_3d import build_skybox_bounds_mesh
from ui.project_controller import ProjectController


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_build_skybox_bounds_mesh_geometry() -> None:
    mesh = build_skybox_bounds_mesh([((-4096.0, -4096.0, -2048.0), (4096.0, 4096.0, 8192.0))])
    assert mesh.vertex_count == 36
    assert mesh.vertices.shape == (36, 8)
    assert mesh.vertices.dtype == np.float32
    # Normals must be unit-length
    norms = np.linalg.norm(mesh.vertices[:, 3:6], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    # Face-local UVs strictly in [0, 1]
    assert float(mesh.vertices[:, 6:8].min()) >= 0.0
    assert float(mesh.vertices[:, 6:8].max()) <= 1.0

    # Skip bottom emits 5 faces (30 vertices)
    mesh5 = build_skybox_bounds_mesh([((0.0, 0.0, 0.0), (1024.0, 1024.0, 1024.0))], skip_bottom=True)
    assert mesh5.vertex_count == 30

    # Degenerate / empty boxes safely yield empty mesh
    empty = build_skybox_bounds_mesh([((10.0, 10.0, 10.0), (10.0, 20.0, 20.0))])
    assert empty.vertex_count == 0
    assert empty.vertices.shape == (0, 8)


def test_skybox_icon_renders(qapp: QApplication) -> None:
    del qapp
    icon = ui_icon("skybox", 16)
    pix = icon.pixmap(16, 16)
    assert not pix.isNull()
    assert pix.width() > 0


def test_skybox_toolbar_2d_3d_sync_and_ingame_restore(qapp: QApplication) -> None:
    del qapp
    window = MainWindow(
        ProjectController(ProjectState(map_name="skybox_test", map_width_hu=16384.0, map_height_hu=16384.0)),
        settings=None,
    )
    try:
        assert window.map_editor.overlay_flags == MapOverlayFlags()
        assert window.map_editor.overlay_flags.skybox is False

        # Skybox action is checkable in the View menu & Overlays popovers, NOT on the top toolbar
        sky_action = window._actions["skybox"]
        assert sky_action.isCheckable()
        assert not sky_action.isChecked()
        toolbars = window.findChildren(QToolBar)
        assert all(sky_action not in tb.actions() for tb in toolbars)

        # Toggle ON via toolbar -> updates 2D overlay flags & 2D popover
        sky_action.setChecked(True)
        assert window.map_editor.overlay_flags.skybox is True
        assert window.map_editor.layers_bar.layer_buttons["skybox"].isChecked()

        # Paint 2D with skybox enabled (layout mode, no terrain yet)
        window.map_editor.resize(640, 480)
        pix_2d = window.map_editor.grab()
        assert not pix_2d.isNull()

        # Open 3D viewport -> inherits skybox=True from 2D
        vp = window._ensure_viewport_3d()
        vp.set_overlay_flags(window.map_editor.overlay_flags)
        assert vp.toggle_buttons["skybox"].isChecked()
        assert vp.canvas.show_skybox is True

        # Toggle OFF from 3D Overlays popover -> syncs back to toolbar & 2D
        vp.toggle_buttons["skybox"].setChecked(False)
        assert not sky_action.isChecked()
        assert window.map_editor.overlay_flags.skybox is False
        assert vp.canvas.show_skybox is False

        # Toggle ON from 2D Overlays popover -> syncs to toolbar & 3D
        window.map_editor.layers_bar.layer_buttons["skybox"].setChecked(True)
        assert sky_action.isChecked()
        assert vp.toggle_buttons["skybox"].isChecked()
        assert vp.canvas.show_skybox is True

        # Entering In-Game mode in 3D hides skybox; leaving restores it
        vp.set_in_game_mode(True)
        assert vp.canvas.show_skybox is False
        assert not vp.toggle_buttons["skybox"].isChecked()
        vp.set_in_game_mode(False)
        assert vp.canvas.show_skybox is True
        assert vp.toggle_buttons["skybox"].isChecked()
    finally:
        window.close()


def test_skybox_2d_renders_vmf_skybox_volumes(qapp: QApplication) -> None:
    """2D skybox overlay handles VMF scenes with explicit skybox brush volumes cleanly."""

    del qapp
    from PySide6.QtGui import QImage, QPainter

    class _StubSurface:
        bounds = SceneBounds(-4096.0, 4096.0, -4096.0, 4096.0, -512.0, 2048.0)

    class _StubBackend:
        surface = _StubSurface()

        def inspection_volumes(self) -> tuple[InspectionVolume, ...]:
            return (
                # Overhead ceiling cap
                InspectionVolume(
                    volume_id="skybox:1",
                    category="skybox",
                    classname="worldspawn",
                    bounds_min=(-4096.0, -4096.0, 2048.0),
                    bounds_max=(4096.0, 4096.0, 2112.0),
                    label="skybox (solid 1)",
                ),
                # West perimeter wall
                InspectionVolume(
                    volume_id="skybox:2",
                    category="skybox",
                    classname="worldspawn",
                    bounds_min=(-4160.0, -4096.0, -512.0),
                    bounds_max=(-4096.0, 4096.0, 2048.0),
                    label="skybox (solid 2)",
                ),
            )

    window = MainWindow(
        ProjectController(ProjectState(map_name="skybox_test", map_width_hu=16384.0, map_height_hu=16384.0)),
        settings=None,
    )
    try:
        editor = window.map_editor
        editor.resize(640, 480)
        img = QImage(640, 480, QImage.Format.Format_ARGB32)
        img.fill(0)
        painter = QPainter(img)
        editor._draw_skybox_overlay_2d(painter, backend=_StubBackend())  # type: ignore[arg-type]
        painter.end()
        # Verify non-empty pixels were drawn
        raw = img.constBits()
        arr = np.frombuffer(raw, dtype=np.uint8)
        assert int(arr.max()) > 0
    finally:
        window.close()
