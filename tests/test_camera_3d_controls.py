"""Unit tests for layout-independent (QWERTY/QWERTZ/AZERTY) 3D camera controls."""

from __future__ import annotations

import sys

import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from ui.camera_3d import (
    FLY_BASE_SPEED_HU_PER_SEC,
    FLY_BOOST_MAX_SPEED_HU_PER_SEC,
    FLY_MAX_SPEED_HU_PER_SEC,
    LINUX_FLY_SCANCODES,
    OrbitFlyCamera,
    PAN_DAMPEN_START_DISTANCE_HU,
    PAN_MAX_EFFECTIVE_DISTANCE_HU,
    WINDOWS_FLY_SCANCODES,
    compute_fly_speed_hu_per_sec,
    compute_pan_effective_distance_hu,
    resolve_fly_action_from_scancode,
)
from ui.viewport_3d import _GLCanvas3D, resolve_fly_action_for_key_event


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _key_event(
    event_type: QEvent.Type,
    key: Qt.Key,
    *,
    modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
    scancode: int = 0,
) -> QKeyEvent:
    if scancode > 0:
        return QKeyEvent(event_type, int(key), modifiers, scancode, 0, 0)
    return QKeyEvent(event_type, int(key), modifiers)


def test_scancode_tables_cover_windows_and_linux_movement_blocks() -> None:
    expected_win = {
        0x11: "forward",
        0x1E: "left",
        0x1F: "back",
        0x20: "right",
        0x10: "down",
        0x12: "up",
    }
    expected_linux = {
        25: "forward",
        38: "left",
        39: "back",
        40: "right",
        24: "down",
        26: "up",
    }
    assert WINDOWS_FLY_SCANCODES == expected_win
    assert LINUX_FLY_SCANCODES == expected_linux
    for code, action in expected_win.items():
        assert resolve_fly_action_from_scancode(code, platform="win32") == action
    for code, action in expected_linux.items():
        assert resolve_fly_action_from_scancode(code, platform="linux") == action
    assert resolve_fly_action_from_scancode(0, platform="linux") is None
    assert resolve_fly_action_from_scancode(25, platform="darwin") is None


def test_azerty_physical_scancodes_resolve_identically_on_linux_and_windows() -> None:
    # On AZERTY: Z sits at physical W, Q at physical A, A at physical Q.
    azerty_linux = [
        (Qt.Key.Key_Z, 25, "forward"),
        (Qt.Key.Key_Q, 38, "left"),
        (Qt.Key.Key_S, 39, "back"),
        (Qt.Key.Key_D, 40, "right"),
        (Qt.Key.Key_A, 24, "down"),
        (Qt.Key.Key_E, 26, "up"),
    ]
    for logical_key, scancode, expected in azerty_linux:
        ev = _key_event(QEvent.Type.KeyPress, logical_key, scancode=scancode)
        assert resolve_fly_action_for_key_event(ev, platform="linux") == expected

    azerty_windows = [
        (Qt.Key.Key_Z, 0x11, "forward"),
        (Qt.Key.Key_Q, 0x1E, "left"),
        (Qt.Key.Key_S, 0x1F, "back"),
        (Qt.Key.Key_D, 0x20, "right"),
        (Qt.Key.Key_A, 0x10, "down"),
        (Qt.Key.Key_E, 0x12, "up"),
    ]
    for logical_key, scancode, expected in azerty_windows:
        ev = _key_event(QEvent.Type.KeyPress, logical_key, scancode=scancode)
        assert resolve_fly_action_for_key_event(ev, platform="win32") == expected

    # Bottom-left AZERTY 'W' (Linux scancode 52 / Windows 0x2C) must NOT trigger forward.
    azerty_bottom_w_linux = _key_event(QEvent.Type.KeyPress, Qt.Key.Key_W, scancode=52)
    azerty_bottom_w_win = _key_event(QEvent.Type.KeyPress, Qt.Key.Key_W, scancode=0x2C)
    assert resolve_fly_action_for_key_event(azerty_bottom_w_linux, platform="linux") is None
    assert resolve_fly_action_for_key_event(azerty_bottom_w_win, platform="win32") is None


def test_synthetic_zero_scancode_fallback_and_arrow_keys() -> None:
    logical_cases = [
        (Qt.Key.Key_W, "forward"),
        (Qt.Key.Key_S, "back"),
        (Qt.Key.Key_A, "left"),
        (Qt.Key.Key_D, "right"),
        (Qt.Key.Key_Q, "down"),
        (Qt.Key.Key_E, "up"),
        (Qt.Key.Key_Up, "forward"),
        (Qt.Key.Key_Down, "back"),
        (Qt.Key.Key_Left, "left"),
        (Qt.Key.Key_Right, "right"),
        (Qt.Key.Key_Shift, "boost"),
    ]
    for key, expected in logical_cases:
        ev = _key_event(QEvent.Type.KeyPress, key, scancode=0)
        assert ev.nativeScanCode() == 0
        assert resolve_fly_action_for_key_event(ev, platform="linux") == expected
        assert resolve_fly_action_for_key_event(ev, platform="win32") == expected

    # Arrow keys also work when hardware scancodes are present (e.g. Linux Up=111).
    arrow_hw = _key_event(QEvent.Type.KeyPress, Qt.Key.Key_Up, scancode=111)
    assert resolve_fly_action_for_key_event(arrow_hw, platform="linux") == "forward"


def test_command_modifiers_are_never_swallowed_by_3d_camera(qapp) -> None:
    canvas = _GLCanvas3D()
    try:
        forward_scancode = 0x11 if sys.platform.startswith("win") else 25
        back_scancode = 0x1F if sys.platform.startswith("win") else 39
        shortcut_events = [
            # AZERTY Ctrl+Z (Undo) shares physical scancode with forward!
            _key_event(
                QEvent.Type.KeyPress,
                Qt.Key.Key_Z,
                modifiers=Qt.KeyboardModifier.ControlModifier,
                scancode=forward_scancode,
            ),
            # Ctrl+S (Save) shares physical scancode with back!
            _key_event(
                QEvent.Type.KeyPress,
                Qt.Key.Key_S,
                modifiers=Qt.KeyboardModifier.ControlModifier,
                scancode=back_scancode,
            ),
            # Synthetic Ctrl+W, Alt+W, Meta+W
            _key_event(QEvent.Type.KeyPress, Qt.Key.Key_W, modifiers=Qt.KeyboardModifier.ControlModifier),
            _key_event(QEvent.Type.KeyPress, Qt.Key.Key_W, modifiers=Qt.KeyboardModifier.AltModifier),
            _key_event(QEvent.Type.KeyPress, Qt.Key.Key_W, modifiers=Qt.KeyboardModifier.MetaModifier),
        ]
        for ev in shortcut_events:
            ev.ignore()
            canvas.keyPressEvent(ev)
            assert not ev.isAccepted()
            assert canvas._keys_down == set()
            assert not canvas._fly_timer.isActive()
    finally:
        canvas.deleteLater()


def test_canvas_azerty_scancode_flies_camera_and_stops_on_release(qapp) -> None:
    canvas = _GLCanvas3D()
    try:
        forward_scancode = 0x11 if sys.platform.startswith("win") else 25
        start_target = canvas.camera.target.copy()
        forward_vec = canvas.camera.forward().copy()

        press = _key_event(QEvent.Type.KeyPress, Qt.Key.Key_Z, scancode=forward_scancode)
        canvas.keyPressEvent(press)
        assert "forward" in canvas._keys_down
        assert canvas._fly_timer.isActive()

        canvas._fly_step()
        delta = canvas.camera.target - start_target
        assert float(np.dot(delta, forward_vec)) > 0.0

        release = _key_event(QEvent.Type.KeyRelease, Qt.Key.Key_Z, scancode=forward_scancode)
        canvas.keyReleaseEvent(release)
        assert "forward" not in canvas._keys_down
        assert not canvas._fly_timer.isActive()
    finally:
        canvas.deleteLater()


def test_3d_camera_fly_speed_curve_close_range_vs_26k_max_zoom() -> None:
    """Close-range precision stays unchanged while far-zoom speed is sublinearly damped & capped."""

    # 1. Close range (ground eye, detail sculpt, focus) preserves exact baseline precision
    for close_dist in (160.0, 600.0, 2000.0, 4200.0, 4500.0):
        assert compute_fly_speed_hu_per_sec(close_dist) == pytest.approx(FLY_BASE_SPEED_HU_PER_SEC)

    # 2. Strictly monotonic and sublinear across mid -> 26k overview -> max zoom
    cam = OrbitFlyCamera()
    cam.preset_overview(26000.0, 26000.0, 400.0)
    overview_dist = cam.distance_hu  # ~23,920 HU on a 26k x 26k map
    mid_speed = compute_fly_speed_hu_per_sec(10000.0)
    overview_speed = cam.fly_speed_hu_per_sec()
    max_zoom_speed = compute_fly_speed_hu_per_sec(OrbitFlyCamera.MAX_DISTANCE_HU)
    extreme_speed = compute_fly_speed_hu_per_sec(500000.0)

    assert FLY_BASE_SPEED_HU_PER_SEC < mid_speed < overview_speed < max_zoom_speed < FLY_MAX_SPEED_HU_PER_SEC
    assert extreme_speed <= FLY_MAX_SPEED_HU_PER_SEC

    # Sublinear scaling check: doubling distance from 10k -> 20k increases speed by far less than 2x
    ratio_10k_to_20k = compute_fly_speed_hu_per_sec(20000.0) / mid_speed
    assert 1.0 < ratio_10k_to_20k < 1.5

    # 3. Practical 26k map navigation check:
    # A short 0.25s WASD tap at 26k overview or max zoom moves < 10% of the 26k map (never ~1/4 map!)
    short_tap_sec = 0.25
    assert overview_speed * short_tap_sec < 26000.0 * 0.10
    assert max_zoom_speed * short_tap_sec < 26000.0 * 0.10
    # Boost remains meaningfully faster yet strictly capped
    boost_max = compute_fly_speed_hu_per_sec(OrbitFlyCamera.MAX_DISTANCE_HU, boost=True)
    assert max_zoom_speed < boost_max <= FLY_BOOST_MAX_SPEED_HU_PER_SEC

    # 4. Far-zoom pan damping keeps 1:1 cursor-lock up to 24k HU and smoothly caps extreme zoom pan
    assert compute_pan_effective_distance_hu(4200.0) == pytest.approx(4200.0)
    assert compute_pan_effective_distance_hu(overview_dist) == pytest.approx(overview_dist)
    max_pan_eff = compute_pan_effective_distance_hu(OrbitFlyCamera.MAX_DISTANCE_HU)
    assert PAN_DAMPEN_START_DISTANCE_HU < max_pan_eff < PAN_MAX_EFFECTIVE_DISTANCE_HU
    assert max_pan_eff < OrbitFlyCamera.MAX_DISTANCE_HU * 0.5


def test_canvas_fly_step_uses_damped_speed_at_max_zoom(qapp) -> None:
    canvas = _GLCanvas3D()
    try:
        canvas.camera.distance_hu = OrbitFlyCamera.MAX_DISTANCE_HU
        canvas.camera.yaw_deg = 0.0
        canvas.camera.pitch_deg = 0.0
        start_y = canvas.camera.target_y
        canvas._keys_down = {"forward"}
        canvas._last_fly_time = 0.0  # triggers default dt = 1/60 s
        canvas._fly_step()
        moved_hu = canvas.camera.target_y - start_y
        expected_hu = canvas.camera.fly_speed_hu_per_sec() * (1.0 / 60.0)
        assert moved_hu == pytest.approx(expected_hu, rel=1e-4)
        # Old uncapped linear speed (95000 * 0.90 / 60 = 1425 HU/frame) would be ~9x higher!
        assert moved_hu < 200.0
    finally:
        canvas.deleteLater()


def test_mainwindow_3d_right_click_look_allows_wasd_qe_and_suppresses_context_menu(qapp) -> None:
    """Right-click look in 3D must allow WASD/QE/Arrow/Shift flight while still blocking edit shortcuts."""
    from PySide6.QtWidgets import QApplication
    from PySide6.QtTest import QTest

    from core.project_state import ProjectState
    from ui.main_window import MainWindow
    from ui.project_controller import ProjectController
    from ui.tools import EditorTool

    win = MainWindow(ProjectController(ProjectState(map_name="rmb_wasd_test", map_width_hu=8192.0, map_height_hu=8192.0)))
    try:
        win.show()
        qapp.processEvents()
        vp = win._ensure_viewport_3d()
        win.map_stack.setCurrentWidget(vp)
        qapp.processEvents()
        vp.canvas.setFocus()
        qapp.processEvents()

        rc_menus: list[tuple[object, object]] = []
        win._studio_tabs.context_menu_controller.show_viewport_menu = (  # type: ignore[method-assign]
            lambda gpos, wxyz, **_kw: rc_menus.append((gpos, wxyz))
        )
        center = vp.canvas.rect().center()

        # 1) Hold right-click look and test W/A/S/D/Q/E + Arrow + Shift+W
        QTest.mousePress(vp.canvas, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, center)
        qapp.processEvents()
        assert vp.canvas._drag_mode == "look"
        assert win.has_active_drag_gesture() is True
        assert win._studio_tabs.has_active_edit_drag_gesture() is False

        for key, expected in (
            (Qt.Key.Key_W, "forward"),
            (Qt.Key.Key_A, "left"),
            (Qt.Key.Key_S, "back"),
            (Qt.Key.Key_D, "right"),
            (Qt.Key.Key_Q, "down"),
            (Qt.Key.Key_E, "up"),
            (Qt.Key.Key_Up, "forward"),
            (Qt.Key.Key_Down, "back"),
        ):
            start_target = vp.canvas.camera.target.copy()
            QTest.keyPress(vp.canvas, key)
            qapp.processEvents()
            assert expected in vp.canvas._keys_down
            assert vp.canvas._fly_timer.isActive()
            assert win.map_editor.current_tool is EditorTool.SELECT
            vp.canvas._last_fly_time = 0.0
            vp.canvas._fly_step()
            assert float(np.linalg.norm(vp.canvas.camera.target - start_target)) > 0.0
            QTest.keyRelease(vp.canvas, key)
            qapp.processEvents()
            assert expected not in vp.canvas._keys_down

        # Boosted flight: Shift + W while right-click looking
        QTest.keyPress(vp.canvas, Qt.Key.Key_Shift)
        QTest.keyPress(vp.canvas, Qt.Key.Key_W, Qt.KeyboardModifier.ShiftModifier)
        qapp.processEvents()
        assert {"boost", "forward"}.issubset(vp.canvas._keys_down)
        QTest.keyRelease(vp.canvas, Qt.Key.Key_W, Qt.KeyboardModifier.ShiftModifier)
        QTest.keyRelease(vp.canvas, Qt.Key.Key_Shift)
        qapp.processEvents()

        # AZERTY hardware scancode (physical W -> Key_Z) also flies forward during right-click look
        forward_scancode = 0x11 if sys.platform.startswith("win") else 25
        azerty_press = _key_event(QEvent.Type.KeyPress, Qt.Key.Key_Z, scancode=forward_scancode)
        QApplication.sendEvent(vp.canvas, azerty_press)
        assert "forward" in vp.canvas._keys_down
        azerty_release = _key_event(QEvent.Type.KeyRelease, Qt.Key.Key_Z, scancode=forward_scancode)
        QApplication.sendEvent(vp.canvas, azerty_release)
        assert "forward" not in vp.canvas._keys_down

        # Competing non-fly shortcuts stay blocked while right-click looking
        tool_before = win.map_editor.current_tool
        QTest.keyClick(vp.canvas, Qt.Key.Key_B)
        QTest.keyClick(vp.canvas, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        QTest.keyClick(vp.canvas, Qt.Key.Key_1, Qt.KeyboardModifier.AltModifier)
        qapp.processEvents()
        assert win.map_editor.current_tool is tool_before

        # Releasing right-click at press origin MUST NOT open context menu because WASD was used
        QTest.mouseRelease(vp.canvas, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, center)
        qapp.processEvents()
        assert vp.canvas._drag_mode is None
        assert rc_menus == []

        # 2) Releasing right-click BEFORE releasing W keeps flying cleanly
        QTest.mousePress(vp.canvas, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, center)
        QTest.keyPress(vp.canvas, Qt.Key.Key_W)
        qapp.processEvents()
        assert "forward" in vp.canvas._keys_down
        QTest.mouseRelease(vp.canvas, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, center)
        qapp.processEvents()
        assert vp.canvas._drag_mode is None
        assert "forward" in vp.canvas._keys_down
        assert rc_menus == []
        QTest.keyRelease(vp.canvas, Qt.Key.Key_W)
        qapp.processEvents()
        assert not vp.canvas._keys_down

        # 3) Starting right-click while ALREADY holding W suppresses context menu on release
        QTest.keyPress(vp.canvas, Qt.Key.Key_W)
        QTest.mousePress(vp.canvas, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, center)
        QTest.mouseRelease(vp.canvas, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, center)
        qapp.processEvents()
        assert "forward" in vp.canvas._keys_down
        assert rc_menus == []
        QTest.keyRelease(vp.canvas, Qt.Key.Key_W)
        qapp.processEvents()

        # 4) Clean short right-click (< 4 px) WITHOUT WASD still emits context_menu_requested
        QTest.mousePress(vp.canvas, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, center)
        QTest.mouseRelease(vp.canvas, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, center)
        qapp.processEvents()
        assert len(rc_menus) == 1

        # 5) Active edit drag (e.g. sculpt) STILL blocks W
        vp.canvas._drag_mode = "look"
        vp._sculpt_points = [object()]  # simulates active edit stroke
        assert win._studio_tabs.has_active_edit_drag_gesture() is True
        QTest.keyPress(vp.canvas, Qt.Key.Key_W)
        qapp.processEvents()
        assert "forward" not in vp.canvas._keys_down
        vp._sculpt_points = None
        vp.canvas._drag_mode = None

        # 6) Playtest look-drag passes W and Space through to playtest actions
        vp.canvas._playtest_active = True
        vp.canvas._drag_mode = "playtest_look"
        vp._playtest.clear_keys()
        QTest.keyPress(vp.canvas, Qt.Key.Key_W)
        QTest.keyPress(vp.canvas, Qt.Key.Key_Space)
        qapp.processEvents()
        assert "forward" in vp._playtest._keys_down
        assert "jump" in vp._playtest._keys_down
        QTest.keyRelease(vp.canvas, Qt.Key.Key_W)
        QTest.keyRelease(vp.canvas, Qt.Key.Key_Space)
        vp.canvas._playtest_active = False
        vp.canvas._drag_mode = None
    finally:
        win.close()
        qapp.processEvents()
