"""Unit tests for layout-independent (QWERTY/QWERTZ/AZERTY) 3D camera controls."""

from __future__ import annotations

import sys

import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from ui.camera_3d import (
    LINUX_FLY_SCANCODES,
    WINDOWS_FLY_SCANCODES,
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
