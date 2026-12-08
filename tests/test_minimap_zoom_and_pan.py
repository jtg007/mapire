"""AP 14 regression tests: Minimap 1×–8× cursor-anchored zoom, pan, crisp rendering & detached parity."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication

from core import Point2D, TerrainStyle, load_project
from core.minimap.renderer import render_minimap
from core.terrain.generator import generate_terrain
from tests.test_canyon_shaping import EXAMPLE
from ui.main_window import MainWindow
from ui.map_overlay import VIEW_3D
from ui.minimap_dock import (
    MINIMAP_VIEWS,
    MINIMAP_VIEW_LAYOUT,
    MINIMAP_VIEW_TERRAIN,
    MinimapPanel,
)
from ui.minimap_viewport import (
    MINIMAP_MAX_ZOOM,
    MINIMAP_MIN_ZOOM,
    MinimapViewport,
    format_minimap_zoom_label,
    uv_to_world,
    world_to_uv,
)
from ui.project_controller import ProjectController
from ui.theme import ACCENT, apply_theme
from ui.viewport_header_style import (
    HEADER_ACTIVE_BG,
    HEADER_ACTIVE_BORDER,
    HEADER_ACTIVE_TEXT,
    build_viewport_header_stylesheet,
)


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    apply_theme(instance)
    return instance


@pytest.fixture(scope="module")
def minimap_bundle():
    base = load_project(EXAMPLE)
    state = replace(base, terrain_settings=replace(base.terrain_settings, style=TerrainStyle.ISLANDS))
    terrain = generate_terrain(state, grid_width=65, grid_height=65)
    minimap = render_minimap(state, terrain)
    return state, terrain, minimap


def _make_wheel_event(pos: QPointF, delta_y: int) -> QWheelEvent:
    return QWheelEvent(
        pos,
        pos,
        QPoint(0, 0),
        QPoint(0, delta_y),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )


def _make_mouse_event(
    kind: QMouseEvent.Type,
    pos: QPointF,
    button: Qt.MouseButton,
    buttons: Qt.MouseButton | None = None,
) -> QMouseEvent:
    active_buttons = button if buttons is None else buttons
    return QMouseEvent(kind, pos, pos, button, active_buttons, Qt.KeyboardModifier.NoModifier)


# ---------------------------------------------------------------------------
# 1. Pure headless viewport math (ui/minimap_viewport.py)
# ---------------------------------------------------------------------------


def test_minimap_viewport_clamps_zoom_and_keeps_uv_bounds_inside_unit_square() -> None:
    vp_low = MinimapViewport(0.25, 0.1, 0.9)
    assert vp_low.zoom == MINIMAP_MIN_ZOOM
    assert not vp_low.is_zoomed
    assert (vp_low.center_u, vp_low.center_v) == (0.5, 0.5)
    assert vp_low.uv_bounds == (0.0, 0.0, 1.0, 1.0)

    vp_high = MinimapViewport(42.0, -5.0, 9.0)
    assert vp_high.zoom == MINIMAP_MAX_ZOOM
    assert vp_high.is_zoomed
    u0, v0, u1, v1 = vp_high.uv_bounds
    assert u0 == pytest.approx(0.0)
    assert v1 == pytest.approx(1.0)
    assert u1 - u0 == pytest.approx(1.0 / MINIMAP_MAX_ZOOM)
    assert v1 - v0 == pytest.approx(1.0 / MINIMAP_MAX_ZOOM)

    # NaN / Inf safely fall back to 1× centered
    vp_nan = MinimapViewport(float("nan"), float("inf"), float("-inf"))
    assert vp_nan == MinimapViewport(1.0, 0.5, 0.5)

    # Zoom label formatting never prints "1×" for a zoomed viewport
    assert format_minimap_zoom_label(1.0) == "1×"
    assert format_minimap_zoom_label(1.03) == "1.03×"
    assert format_minimap_zoom_label(1.5) == "1.5×"
    assert format_minimap_zoom_label(2.0) == "2×"
    assert format_minimap_zoom_label(2.5) == "2.5×"
    assert format_minimap_zoom_label(8.0) == "8×"


def test_cursor_anchored_wheel_zoom_preserves_map_point_under_cursor_and_roundtrips() -> None:
    rect = (14.0, 6.0, 320.0, 224.0)  # non-square letterboxed rect
    map_w, map_h = 28672.0, 20480.0
    cursor_px = (14.0 + 320.0 * 0.72, 6.0 + 224.0 * 0.31)

    vp = MinimapViewport()
    uv_initial = vp.pixel_to_uv(cursor_px[0], cursor_px[1], rect)
    world_initial = vp.pixel_to_world(cursor_px[0], cursor_px[1], map_w, map_h, rect)

    # Zoom in step-by-step all the way up to 8×
    for _ in range(18):
        uv_before = vp.pixel_to_uv(cursor_px[0], cursor_px[1], rect)
        vp = vp.zoom_by_wheel(120, cursor_px[0], cursor_px[1], rect)
        uv_after = vp.pixel_to_uv(cursor_px[0], cursor_px[1], rect)
        assert uv_after[0] == pytest.approx(uv_before[0], abs=1e-9)
        assert uv_after[1] == pytest.approx(uv_before[1], abs=1e-9)
        u0, v0, u1, v1 = vp.uv_bounds
        assert 0.0 - 1e-12 <= u0 < u1 <= 1.0 + 1e-12
        assert 0.0 - 1e-12 <= v0 < v1 <= 1.0 + 1e-12
    assert vp.zoom == pytest.approx(MINIMAP_MAX_ZOOM)

    # Pixel <-> world roundtrip stays exact at 8×
    world_at_8x = vp.pixel_to_world(cursor_px[0], cursor_px[1], map_w, map_h, rect)
    assert world_at_8x[0] == pytest.approx(world_initial[0], abs=1e-5)
    assert world_at_8x[1] == pytest.approx(world_initial[1], abs=1e-5)
    reproj_px = vp.world_to_pixel(world_initial[0], world_initial[1], map_w, map_h, rect)
    assert reproj_px[0] == pytest.approx(cursor_px[0], abs=1e-6)
    assert reproj_px[1] == pytest.approx(cursor_px[1], abs=1e-6)

    # Zooming back out smoothly returns to 1.0× centered without leaving [0, 1]
    for _ in range(25):
        vp = vp.zoom_by_wheel(-120, cursor_px[0], cursor_px[1], rect)
        u0, v0, u1, v1 = vp.uv_bounds
        assert 0.0 - 1e-12 <= u0 < u1 <= 1.0 + 1e-12
        assert 0.0 - 1e-12 <= v0 < v1 <= 1.0 + 1e-12
    assert vp.zoom == MINIMAP_MIN_ZOOM
    assert (vp.center_u, vp.center_v) == (0.5, 0.5)
    assert vp.pixel_to_uv(cursor_px[0], cursor_px[1], rect) == pytest.approx(uv_initial, abs=1e-9)

    # World <-> UV identity check
    for wx, wy in ((-14336.0, 10240.0), (0.0, 0.0), (6500.0, -4200.0)):
        u, v = world_to_uv(wx, wy, map_w, map_h)
        rx, ry = uv_to_world(u, v, map_w, map_h)
        assert rx == pytest.approx(wx, abs=1e-6)
        assert ry == pytest.approx(wy, abs=1e-6)


def test_pan_by_pixels_clamps_to_map_edges_and_is_noop_at_1x() -> None:
    rect = (0.0, 0.0, 400.0, 300.0)
    vp_1x = MinimapViewport()
    assert vp_1x.pan_by_pixels(80.0, -50.0, rect) == vp_1x

    vp = MinimapViewport(4.0, 0.5, 0.5)
    # Dragging right moves visible window left (smaller u)
    panned = vp.pan_by_pixels(100.0, -60.0, rect)
    assert panned.center_u == pytest.approx(0.5 - (100.0 / 400.0) * 0.25)
    assert panned.center_v == pytest.approx(0.5 + (60.0 / 300.0) * 0.25)

    # Extreme pan clamps cleanly inside [0, 1]
    clamped = panned.pan_by_pixels(10_000.0, 10_000.0, rect)
    assert clamped.u_min == pytest.approx(0.0)
    assert clamped.v_min == pytest.approx(0.0)
    assert clamped.u_max == pytest.approx(0.25)
    assert clamped.v_max == pytest.approx(0.25)

    clamped_se = clamped.pan_by_pixels(-10_000.0, -10_000.0, rect)
    assert clamped_se.u_max == pytest.approx(1.0)
    assert clamped_se.v_max == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 2. Widget interaction, sharp rendering & header controls
# ---------------------------------------------------------------------------


def test_minimap_widget_wheel_pan_left_click_world_coords_and_middle_double_click_reset(
    app: QApplication,
    minimap_bundle,
) -> None:
    state, terrain, minimap = minimap_bundle
    panel = MinimapPanel(pinned=True, collapsible=True, floatable=True)
    panel.refresh(state, terrain, minimap)
    panel.resize(420, 340)
    panel.show()
    app.processEvents()
    try:
        mini = panel.minimap_widget
        rect = mini._map_rect()
        anchor = QPointF(rect.left() + rect.width() * 0.70, rect.top() + rect.height() * 0.30)

        # Before zooming: header pill is hidden, zoom-out disabled, zoom-in enabled
        assert mini.zoom == 1.0
        assert not panel.zoom_reset_pill.isVisible()
        assert not panel.zoom_out_button.isEnabled()
        assert panel.zoom_in_button.isEnabled()

        world_under_anchor_before = mini.pixel_to_world(anchor)
        assert world_under_anchor_before is not None

        # Wheel zoom IN accepts the event (prevents parent scroll) and anchors cursor point
        for _ in range(5):
            ev = _make_wheel_event(anchor, 120)
            mini.wheelEvent(ev)
            assert ev.isAccepted()
        app.processEvents()

        assert mini.zoom > 2.0
        assert panel.zoom_reset_pill.isVisible()
        assert "× ✕" in panel.zoom_reset_pill.text()
        assert panel.zoom_reset_pill.toolTip() == "Reset minimap zoom to 1×"
        assert panel.zoom_out_button.isEnabled()

        world_under_anchor_after = mini.pixel_to_world(anchor)
        assert world_under_anchor_after is not None
        assert world_under_anchor_after[0] == pytest.approx(world_under_anchor_before[0], abs=1.0)
        assert world_under_anchor_after[1] == pytest.approx(world_under_anchor_before[1], abs=1.0)

        # Right-click drag pans zoomed minimap and uses ClosedHandCursor while dragging
        center_before = (mini.viewport.center_u, mini.viewport.center_v)
        p0 = rect.center()
        p1 = QPointF(p0.x() - 45.0, p0.y() + 30.0)
        mini.mousePressEvent(_make_mouse_event(QMouseEvent.Type.MouseButtonPress, p0, Qt.MouseButton.RightButton))
        assert mini.cursor().shape() == Qt.CursorShape.ClosedHandCursor
        mini.mouseMoveEvent(_make_mouse_event(QMouseEvent.Type.MouseMove, p1, Qt.MouseButton.NoButton, Qt.MouseButton.RightButton))
        mini.mouseReleaseEvent(_make_mouse_event(QMouseEvent.Type.MouseButtonRelease, p1, Qt.MouseButton.RightButton, Qt.MouseButton.NoButton))
        assert mini.cursor().shape() == Qt.CursorShape.PointingHandCursor
        assert mini.viewport.center_u > center_before[0]
        assert mini.viewport.center_v < center_before[1]

        # Middle-click drag also pans smoothly
        center_mid_before = (mini.viewport.center_u, mini.viewport.center_v)
        p2 = QPointF(p0.x() + 25.0, p0.y() - 18.0)
        mini.mousePressEvent(_make_mouse_event(QMouseEvent.Type.MouseButtonPress, p0, Qt.MouseButton.MiddleButton))
        assert mini.cursor().shape() == Qt.CursorShape.ClosedHandCursor
        mini.mouseMoveEvent(_make_mouse_event(QMouseEvent.Type.MouseMove, p2, Qt.MouseButton.NoButton, Qt.MouseButton.MiddleButton))
        mini.mouseReleaseEvent(_make_mouse_event(QMouseEvent.Type.MouseButtonRelease, p2, Qt.MouseButton.MiddleButton, Qt.MouseButton.NoButton))
        assert mini.cursor().shape() == Qt.CursorShape.PointingHandCursor
        assert mini.viewport.center_u < center_mid_before[0]
        assert mini.viewport.center_v > center_mid_before[1]

        # Left-click on a known map feature (BE base or zoomed interior point) emits exact zoomed world coords
        panned_events: list[tuple[float, float]] = []
        panel.pan_requested.connect(lambda x, y: panned_events.append((x, y)))

        # Pick an arbitrary pixel inside the zoomed/panned rect and verify exact world coordinate emission
        probe_px = QPointF(rect.left() + rect.width() * 0.37, rect.top() + rect.height() * 0.63)
        expected_world = mini.pixel_to_world(probe_px)
        assert expected_world is not None
        # Also verify that projecting expected_world back lands on probe_px
        reproj = mini.world_to_pixel(expected_world[0], expected_world[1])
        assert reproj.x() == pytest.approx(probe_px.x(), abs=1e-4)
        assert reproj.y() == pytest.approx(probe_px.y(), abs=1e-4)
        # Ensure zoomed coordinate differs significantly from naive unzoomed coordinate (proves no offset bug!)
        unzoomed_world = MinimapViewport().pixel_to_world(
            probe_px.x(), probe_px.y(), state.map_width_hu, state.map_height_hu, (rect.left(), rect.top(), rect.width(), rect.height())
        )
        assert math.hypot(expected_world[0] - unzoomed_world[0], expected_world[1] - unzoomed_world[1]) > 500.0

        mini.mousePressEvent(_make_mouse_event(QMouseEvent.Type.MouseButtonPress, probe_px, Qt.MouseButton.LeftButton))
        mini.mouseReleaseEvent(_make_mouse_event(QMouseEvent.Type.MouseButtonRelease, probe_px, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton))
        assert len(panned_events) == 1
        assert panned_events[0][0] == pytest.approx(expected_world[0], abs=1e-4)
        assert panned_events[0][1] == pytest.approx(expected_world[1], abs=1e-4)

        # Middle double-click resets zoom & pan immediately to 1.0×
        dbl = _make_mouse_event(QMouseEvent.Type.MouseButtonDblClick, rect.center(), Qt.MouseButton.MiddleButton)
        mini.mouseDoubleClickEvent(dbl)
        app.processEvents()
        assert mini.zoom == 1.0
        assert (mini.viewport.center_u, mini.viewport.center_v) == (0.5, 0.5)
        assert not panel.zoom_reset_pill.isVisible()

        # Header + / - buttons and single-click reset pill work cleanly
        panel.zoom_in_button.click()
        app.processEvents()
        assert mini.zoom == pytest.approx(1.5)
        assert panel.zoom_reset_pill.isVisible()
        assert panel.zoom_reset_pill.text() == "1.5× ✕"

        panel.zoom_reset_pill.click()
        app.processEvents()
        assert mini.zoom == 1.0
        assert not panel.zoom_reset_pill.isVisible()
        assert not panel.zoom_out_button.isEnabled()

        # Zooming to max 8× disables + button and displays 8× ✕
        mini.set_zoom(8.0)
        app.processEvents()
        assert mini.zoom == 8.0
        assert not panel.zoom_in_button.isEnabled()
        assert panel.zoom_reset_pill.text() == "8× ✕"
    finally:
        panel.close()


def test_minimap_sharp_screen_space_rendering_and_unzoomed_export_invariant(
    app: QApplication,
    minimap_bundle,
) -> None:
    state, terrain, minimap = minimap_bundle
    panel = MinimapPanel(pinned=True, collapsible=False, floatable=False)
    panel.refresh(state, terrain, minimap)
    panel.resize(440, 380)
    panel.show()
    app.processEvents()
    try:
        mini = panel.minimap_widget
        mini.set_viewport_bounds((-3000.0, -2000.0, 3000.0, 2000.0))

        # Capture unzoomed export image baseline
        export_1x = mini.render_export_image(256, 256)
        assert export_1x is not None and not export_1x.isNull()
        bytes_1x = bytes(export_1x.constBits())

        # Focus directly onto BE base at 8× zoom in Layout mode: base diamond stays crisp screen-space (radius 5 px)
        be = state.be_base
        assert be is not None
        panel.set_view_mode(MINIMAP_VIEW_LAYOUT)
        be_u, be_v = world_to_uv(be.x, be.y, state.map_width_hu, state.map_height_hu)
        mini._apply_viewport(MinimapViewport(8.0, be_u, be_v))
        app.processEvents()

        grabbed = mini.grab().toImage().convertToFormat(QImage.Format.Format_RGB888)
        arr = np.frombuffer(grabbed.constBits(), dtype=np.uint8).reshape(grabbed.height(), grabbed.bytesPerLine())
        rgb = arr[:, : grabbed.width() * 3].reshape(grabbed.height(), grabbed.width(), 3)
        # BE base diamond color is #4ea3ff (78, 163, 255): count strong BE-blue pixels around the projected base
        pt = mini.world_to_pixel(be.x, be.y)
        cx, cy = int(round(pt.x())), int(round(pt.y()))
        patch = rgb[max(0, cy - 20) : cy + 21, max(0, cx - 20) : cx + 21]
        blue_mask = (patch[..., 2] > 210) & (patch[..., 1] > 120) & (patch[..., 0] < 120)
        blue_count = int(blue_mask.sum())
        # A crisp r=5 diamond has area ~50 px (on 1× DPR) and stays far below an 8×-upscaled blob (~3200 px)
        assert 15 <= blue_count <= 260

        # Every analytical view renders cleanly at 8× zoom without crashing
        for mode_key, _title, _tip in MINIMAP_VIEWS:
            panel.set_view_mode(mode_key)
            app.processEvents()
            pix = mini.grab()
            assert not pix.isNull()

        # Export image MUST remain identical to the full unzoomed 1× map even while widget is at 8× zoom
        panel.set_view_mode(MINIMAP_VIEW_TERRAIN)
        export_8x = mini.render_export_image(256, 256)
        assert export_8x is not None
        assert bytes(export_8x.constBits()) == bytes_1x
    finally:
        panel.close()


def test_minimap_zoom_reset_pill_uses_calm_studio_tokens() -> None:
    qss = build_viewport_header_stylesheet()
    assert "QToolButton#minimapZoomResetPill" in qss
    assert HEADER_ACTIVE_BG in qss
    assert HEADER_ACTIVE_BORDER in qss
    assert HEADER_ACTIVE_TEXT in qss
    pill_section = qss.split("QToolButton#minimapZoomResetPill", 1)[1].split("}", 1)[0]
    assert ACCENT not in pill_section
    assert "gradient" not in pill_section.lower()


# ---------------------------------------------------------------------------
# 3. Full Pinned <-> Detached parity & 2D/3D camera navigation in MainWindow
# ---------------------------------------------------------------------------


def test_minimap_zoom_pan_preserves_state_across_detach_redock_and_drives_2d_and_3d_cameras(
    app: QApplication,
    minimap_bundle,
) -> None:
    state, terrain, minimap = minimap_bundle
    ctrl = ProjectController(state)
    ctrl.replace_terrain(terrain, minimap_result=minimap)
    win = MainWindow(ctrl, settings=None, expert_mode=False, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True
    win.resize(1440, 900)
    win.show()
    app.processEvents()
    try:
        mini = win.minimap_widget
        panel = win.minimap_panel

        # 1. Zoom & pan while pinned in right sidebar
        rect_pinned = mini._map_rect()
        anchor_pinned = QPointF(
            rect_pinned.left() + rect_pinned.width() * 0.28,
            rect_pinned.top() + rect_pinned.height() * 0.68,
        )
        for _ in range(4):
            mini.wheelEvent(_make_wheel_event(anchor_pinned, 120))
        mini.pan_by_pixels(-22.0, 14.0)
        app.processEvents()

        saved_viewport = mini.viewport
        assert saved_viewport.zoom > 1.8
        assert panel.zoom_reset_pill.isVisible()

        # 2. Detach into floating window -> zoom, pan & reset pill persist identically
        panel.float_button.click()
        app.processEvents()
        floating_win = win.minimap_dock._floating_window
        assert win.minimap_dock.is_floating is True
        assert floating_win is not None and floating_win.isVisible()
        assert mini.viewport == saved_viewport
        assert panel.zoom_reset_pill.isVisible()

        # 3. Resize floating window much larger, zoom further, pan & click to navigate 2D camera accurately
        floating_win.resize(620, 620)
        app.processEvents()
        assert mini.width() >= 540
        rect_float = mini._map_rect()

        # Zoom in more while detached
        float_anchor = QPointF(
            rect_float.left() + rect_float.width() * 0.62,
            rect_float.top() + rect_float.height() * 0.35,
        )
        mini.wheelEvent(_make_wheel_event(float_anchor, 120))
        # Right-drag pan while detached
        p0 = rect_float.center()
        p1 = QPointF(p0.x() + 35.0, p0.y() - 25.0)
        mini.mousePressEvent(_make_mouse_event(QMouseEvent.Type.MouseButtonPress, p0, Qt.MouseButton.RightButton))
        mini.mouseMoveEvent(_make_mouse_event(QMouseEvent.Type.MouseMove, p1, Qt.MouseButton.NoButton, Qt.MouseButton.RightButton))
        mini.mouseReleaseEvent(_make_mouse_event(QMouseEvent.Type.MouseButtonRelease, p1, Qt.MouseButton.RightButton, Qt.MouseButton.NoButton))
        app.processEvents()

        detached_viewport = mini.viewport
        assert detached_viewport.zoom > saved_viewport.zoom

        # Left-click while detached & zoomed centers 2D MapEditor on exact zoomed world coordinates
        win.map_editor.transform.zoom_at(3.0, 400.0, 300.0)
        click_pt = QPointF(rect_float.left() + rect_float.width() * 0.41, rect_float.top() + rect_float.height() * 0.58)
        expected_2d = mini.pixel_to_world(click_pt)
        assert expected_2d is not None
        mini.mousePressEvent(_make_mouse_event(QMouseEvent.Type.MouseButtonPress, click_pt, Qt.MouseButton.LeftButton))
        mini.mouseReleaseEvent(_make_mouse_event(QMouseEvent.Type.MouseButtonRelease, click_pt, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton))
        app.processEvents()

        center_screen = win.map_editor.transform.world_to_screen(Point2D(expected_2d[0], expected_2d[1]))
        assert center_screen.x == pytest.approx(win.map_editor.width() * 0.5, abs=2.0)
        assert center_screen.y == pytest.approx(win.map_editor.height() * 0.5, abs=2.0)

        # 4. Switch main viewport to 3D and verify zoomed detached left-click focuses exact 3D camera target
        win.map_editor.view_switch.buttons[VIEW_3D].click()
        app.processEvents()
        vp3d = win.viewport_3d
        assert vp3d is not None and win.map_stack.currentWidget() is vp3d

        click_3d = QPointF(rect_float.left() + rect_float.width() * 0.75, rect_float.top() + rect_float.height() * 0.25)
        expected_3d = mini.pixel_to_world(click_3d)
        assert expected_3d is not None
        mini.mousePressEvent(_make_mouse_event(QMouseEvent.Type.MouseButtonPress, click_3d, Qt.MouseButton.LeftButton))
        mini.mouseReleaseEvent(_make_mouse_event(QMouseEvent.Type.MouseButtonRelease, click_3d, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton))
        app.processEvents()

        assert vp3d.camera.target_x == pytest.approx(expected_3d[0], abs=2.0)
        assert vp3d.camera.target_y == pytest.approx(expected_3d[1], abs=2.0)

        # 5. Re-dock back into sidebar -> detached zoom & pan state stays 100% preserved
        floating_win.close()
        app.processEvents()
        assert win.minimap_dock.is_floating is False
        assert mini.viewport == detached_viewport
        assert panel.zoom_reset_pill.isVisible()

        # 6. Click header reset pill while re-docked -> back to 1.0×
        panel.zoom_reset_pill.click()
        app.processEvents()
        assert mini.zoom == 1.0
        assert not panel.zoom_reset_pill.isVisible()
    finally:
        win.close()
        app.processEvents()
