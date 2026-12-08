from __future__ import annotations

import pytest

from core import Point2D
from tests.fixtures.project import phase1_project
from ui import ProjectController, ScreenPoint, WorldScreenTransform
from ui.transforms import MAP_MAX_ZOOM, MAP_MIN_ZOOM


def test_ui_015_pan_and_zoom_do_not_change_project_state() -> None:
    controller = ProjectController(phase1_project())
    before = controller.state
    transform = WorldScreenTransform(8192, 4096, 800, 500)

    transform.pan(40, -20)
    transform.zoom_at(1.5, 400, 250)
    transform.fit_map()

    assert controller.state == before


def test_ui_016_world_screen_roundtrip_is_within_tolerance() -> None:
    transform = WorldScreenTransform(8192, 4096, 800, 500)
    source = Point2D(1234.5, -678.25)

    screen = transform.world_to_screen(source)
    restored = transform.screen_to_world(screen)

    assert abs(restored.x - source.x) < 1e-9
    assert abs(restored.y - source.y) < 1e-9


def test_ui_017_rectangular_map_preserves_x_y_scaling_and_resize() -> None:
    transform = WorldScreenTransform(1200, 600, 900, 300)
    left, top, right, bottom = transform.map_rect_screen()

    assert right - left == 600
    assert bottom - top == 300
    assert transform.screen_to_world(ScreenPoint(left, top)) == Point2D(-600, 300)

    transform.set_viewport_size(600, 600)
    left, top, right, bottom = transform.map_rect_screen()
    assert right - left == 600
    assert bottom - top == 300


def test_2d_transform_stays_fixed_at_1x_and_clamps_zoom_and_soft_bounds() -> None:
    t = WorldScreenTransform(8192.0, 4096.0, 1000.0, 600.0)

    # At 1.0× (fit), map stays anchored and centered: pan and zoom-out are no-ops
    assert not t.is_zoomed
    t.pan(250.0, -180.0)
    assert (t.pan_x_px, t.pan_y_px) == (0.0, 0.0)
    t.zoom_at(0.5, 300.0, 200.0)
    assert t.zoom_factor == MAP_MIN_ZOOM
    assert (t.pan_x_px, t.pan_y_px) == (0.0, 0.0)

    # Cursor-anchored zoom-in near a map corner preserves the exact world point under cursor
    left, top, right, bottom = t.map_rect_screen()
    corner_screen = ScreenPoint(left + (right - left) * 0.92, top + (bottom - top) * 0.12)
    world_before = t.screen_to_world(corner_screen)
    for _ in range(4):
        t.zoom_at(1.25, corner_screen.x, corner_screen.y)
        world_after = t.screen_to_world(corner_screen)
        assert world_after.x == pytest.approx(world_before.x, abs=1e-6)
        assert world_after.y == pytest.approx(world_before.y, abs=1e-6)

    # At >= 2× zoom, soft bounds allow pulling any corner up to viewport center, never off-screen
    t.zoom_at(2.0, 500.0, 300.0)
    assert t.zoom_factor >= 2.0
    t.pan(50_000.0, 50_000.0)
    center_world_nw = t.screen_to_world(ScreenPoint(500.0, 300.0))
    assert center_world_nw.x == pytest.approx(-4096.0, abs=1e-6)
    assert center_world_nw.y == pytest.approx(2048.0, abs=1e-6)

    t.pan(-100_000.0, -100_000.0)
    center_world_se = t.screen_to_world(ScreenPoint(500.0, 300.0))
    assert center_world_se.x == pytest.approx(4096.0, abs=1e-6)
    assert center_world_se.y == pytest.approx(-2048.0, abs=1e-6)

    # Upper zoom clamp at 16× prevents runaway zoom without drifting pan
    for _ in range(30):
        t.zoom_at(1.5, 500.0, 300.0)
    assert t.zoom_factor == pytest.approx(MAP_MAX_ZOOM)
    pan_at_max = (t.pan_x_px, t.pan_y_px)
    t.zoom_at(1.5, 250.0, 150.0)
    assert t.zoom_factor == pytest.approx(MAP_MAX_ZOOM)
    assert (t.pan_x_px, t.pan_y_px) == pytest.approx(pan_at_max, abs=1e-6)

    # Zooming back down smoothly snaps back to exact 1.0× centered
    for _ in range(40):
        t.zoom_at(1.0 / 1.25, 500.0, 300.0)
    assert t.zoom_factor == MAP_MIN_ZOOM
    assert (t.pan_x_px, t.pan_y_px) == (0.0, 0.0)


def test_map_editor_fixed_at_1x_soft_pan_when_zoomed_and_middle_double_click_fit() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent, QWheelEvent
    from PySide6.QtWidgets import QApplication

    from ui.map_editor import MapEditor

    app = QApplication.instance() or QApplication([])
    ctrl = ProjectController(phase1_project())
    ed = MapEditor(ctrl)
    ed.resize(1000, 640)
    ed.show()
    app.processEvents()
    try:
        # At 1.0×: right-drag does not move the fixed centered map or engage hand pan
        p0 = QPointF(500.0, 320.0)
        p1 = QPointF(680.0, 440.0)
        ed.mousePressEvent(QMouseEvent(QMouseEvent.Type.MouseButtonPress, p0, p0, Qt.MouseButton.RightButton, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier))
        assert not ed._panning
        ed.mouseMoveEvent(QMouseEvent(QMouseEvent.Type.MouseMove, p1, p1, Qt.MouseButton.NoButton, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier))
        ed.mouseReleaseEvent(QMouseEvent(QMouseEvent.Type.MouseButtonRelease, p1, p1, Qt.MouseButton.RightButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
        assert (ed.transform.pan_x_px, ed.transform.pan_y_px) == (0.0, 0.0)

        # Scroll IN accepts event and enables panning with ClosedHandCursor
        for _ in range(5):
            ev = QWheelEvent(p0, p0, QPoint(0, 0), QPoint(0, 120), Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
            ed.wheelEvent(ev)
            assert ev.isAccepted()
        assert ed.transform.zoom_factor > 1.8

        ed.mousePressEvent(QMouseEvent(QMouseEvent.Type.MouseButtonPress, p0, p0, Qt.MouseButton.RightButton, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier))
        assert ed._panning
        assert ed.cursor().shape() == Qt.CursorShape.ClosedHandCursor
        ed.mouseMoveEvent(QMouseEvent(QMouseEvent.Type.MouseMove, p1, p1, Qt.MouseButton.NoButton, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier))
        ed.mouseReleaseEvent(QMouseEvent(QMouseEvent.Type.MouseButtonRelease, p1, p1, Qt.MouseButton.RightButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
        assert not ed._panning
        assert ed.cursor().shape() != Qt.CursorShape.ClosedHandCursor
        assert ed.transform.pan_x_px > 0.0 and ed.transform.pan_y_px > 0.0

        # Middle double-click resets cleanly to Fit (1.0× centered)
        dbl = QMouseEvent(QMouseEvent.Type.MouseButtonDblClick, p0, p0, Qt.MouseButton.MiddleButton, Qt.MouseButton.MiddleButton, Qt.KeyboardModifier.NoModifier)
        ed.mouseDoubleClickEvent(dbl)
        assert dbl.isAccepted()
        assert ed.transform.zoom_factor == MAP_MIN_ZOOM
        assert (ed.transform.pan_x_px, ed.transform.pan_y_px) == (0.0, 0.0)
    finally:
        ed.close()
        app.processEvents()
