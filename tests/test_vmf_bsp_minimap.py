"""Tests for interactive Minimap support when a VMF or BSP scene is loaded (Windows & Linux)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

import core.atomic_io as atomic_io
from core import ProjectState
from core.minimap.renderer import render_minimap
from core.terrain.generator import generate_terrain
from tests.test_bsp_import import _build_synthetic_bsp
from tests.test_vmf_scene_loader import _box_solid_vmf
from ui.main_window import MainWindow
from ui.map_overlay import VIEW_3D, VIEW_TERRAIN
from ui.minimap_dock import (
    MINIMAP_VIEWS,
    MINIMAP_VIEW_LAYOUT,
    MINIMAP_VIEW_SLOPE,
    MINIMAP_VIEW_TERRAIN,
    MINIMAP_VIEW_TOPO,
    MINIMAP_VIEW_WALKABLE,
)
from ui.minimap_viewport import MinimapViewport, uv_to_world, world_to_uv
from ui.project_controller import ProjectController
from ui.theme import apply_theme


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance() or QApplication([])
    apply_theme(instance)
    return instance


def _write_offcenter_empires_vmf(path: Path) -> Path:
    """Write an off-center VMF (X in [1000..5000], Y in [-1000..2000]) with relief, water & Empires entities."""

    world_solids = "\n".join(
        [
            # Playable valley floor: X [1000..5000], Y [-1000..2000], Z [-64..0]
            _box_solid_vmf(10, 100, 1000, -1000, -64, 5000, 2000, 0, "nature/grassfloor002a"),
            # Elevated rocky ridge in NE: X [3200..4800], Y [600..1800], Z [0..320]
            _box_solid_vmf(11, 110, 3200, 600, 0, 4800, 1800, 320, "nature/rockwall011a"),
            # Submerged basin + localized water brush in SW: X [1100..2400], Y [-900..100], Z [-96..-16] & water top Z=+24
            _box_solid_vmf(12, 120, 1100, -900, -160, 2400, 100, -96, "nature/sandfloor009a"),
            _box_solid_vmf(13, 130, 1100, -900, -96, 2400, 100, 24, "liquids/water_tropic"),
        ]
    )
    vmf_text = f"""versioninfo
{{
\t"editorversion" "400"
\t"editorbuild" "6412"
\t"mapversion" "1"
\t"formatversion" "100"
\t"prefab" "0"
}}
world
{{
\t"id" "1"
\t"mapversion" "1"
\t"classname" "worldspawn"
\t"skyname" "empsky_day3"
{world_solids}
}}
entity
{{
\t"id" "501"
\t"classname" "emp_imp_commander"
\t"origin" "1500 1400 32"
\t"angles" "0 0 0"
}}
entity
{{
\t"id" "502"
\t"classname" "emp_nf_commander"
\t"origin" "4400 -500 32"
\t"angles" "0 180 0"
}}
entity
{{
\t"id" "503"
\t"classname" "emp_resource_point"
\t"targetname" "res_mid"
\t"origin" "3000 500 16"
}}
entity
{{
\t"id" "504"
\t"classname" "emp_cap_point"
\t"locationName" "Central Ridge"
\t"origin" "3600 900 336"
}}
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(vmf_text, encoding="utf-8")
    return path


def test_minimap_viewport_offcenter_world_uv_and_pixel_roundtrip() -> None:
    """Off-center VMF/BSP SceneBounds round-trip through UV and zoomed pixel projection without drift."""

    # SceneBounds X in [1000, 5000] -> width=4000, center_x=3000; Y in [-1000, 2000] -> height=3000, center_y=500
    w, h, cx, cy = 4000.0, 3000.0, 3000.0, 500.0

    assert world_to_uv(1000.0, 2000.0, w, h, center_x_hu=cx, center_y_hu=cy) == pytest.approx((0.0, 0.0))
    assert world_to_uv(5000.0, -1000.0, w, h, center_x_hu=cx, center_y_hu=cy) == pytest.approx((1.0, 1.0))
    assert world_to_uv(3000.0, 500.0, w, h, center_x_hu=cx, center_y_hu=cy) == pytest.approx((0.5, 0.5))

    vp = MinimapViewport(zoom=3.0, center_u=0.65, center_v=0.35)
    rect = (12.0, 8.0, 320.0, 240.0)
    for x_hu, y_hu in ((3000.0, 500.0), (4200.0, 1100.0), (2750.0, 800.0)):
        px, py = vp.world_to_pixel(x_hu, y_hu, w, h, rect, center_x_hu=cx, center_y_hu=cy)
        rx, ry = vp.pixel_to_world(
            px, py, w, h, rect, clamp_to_rect=False, center_x_hu=cx, center_y_hu=cy
        )
        assert (rx, ry) == pytest.approx((x_hu, y_hu), abs=1e-4)
        u, v = world_to_uv(x_hu, y_hu, w, h, center_x_hu=cx, center_y_hu=cy)
        assert uv_to_world(u, v, w, h, center_x_hu=cx, center_y_hu=cy) == pytest.approx((x_hu, y_hu), abs=1e-4)


def test_vmf_loaded_minimap_views_navigation_3d_sync_export_and_restore(
    app,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loaded VMF activates all 5 minimap views, off-center 2D/3D click-pan, live edits, export & clean close."""

    vmf_dir = tmp_path / "My Maps (Win & Linux)"
    vmf_path = _write_offcenter_empires_vmf(vmf_dir / "emp_offcenter_minimap.vmf")

    proc_state = ProjectState(map_name="proc_before_vmf", map_width_hu=4096.0, map_height_hu=4096.0)
    proc_terrain = generate_terrain(proc_state)
    proc_minimap = render_minimap(proc_state, proc_terrain)
    ctrl = ProjectController(proc_state)
    ctrl.replace_terrain(proc_terrain, minimap_result=proc_minimap)

    win = MainWindow(ctrl, settings=None, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True
    win.resize(1280, 840)
    win.show()
    app.processEvents()
    try:
        assert win.minimap_panel.isEnabled() is True
        assert win.minimap_widget.is_scene_mode is False

        assert win.open_vmf_scene(vmf_path, use_disk_cache=False) is True
        win.wait_for_pending_io()
        app.processEvents()

        assert win.session.is_vmf_overlay_mode is True
        assert win.minimap_panel.isEnabled() is True
        assert win.minimap_widget.is_scene_mode is True
        assert win.minimap_widget.state_text == "Minimap ready"

        be = win.scene_controller.vmf_backend
        assert be is not None
        bounds = be.surface.bounds
        assert bounds.center_x == pytest.approx(3000.0, abs=1.0)
        assert bounds.center_y == pytest.approx(500.0, abs=1.0)

        # All 5 minimap views render distinct images without "No terrain generated" fallback
        rendered_modes: dict[str, bytes] = {}
        for mode_key, _title, _tip in MINIMAP_VIEWS:
            win.minimap_panel.minimap_view_buttons[mode_key].click()
            app.processEvents()
            assert win.minimap_widget.view_mode == mode_key
            grabbed = win.minimap_widget.grab()
            assert not grabbed.isNull()
            exp_img = win.minimap_widget.render_export_image(256, 256)
            assert exp_img is not None and not exp_img.isNull()
            bg = win.minimap_widget._background_image()
            if mode_key == MINIMAP_VIEW_LAYOUT:
                assert bg is None
            else:
                assert bg is not None and not bg.isNull()
                rendered_modes[mode_key] = bytes(bg.constBits()[: bg.height() * bg.bytesPerLine()])

        assert rendered_modes[MINIMAP_VIEW_TOPO] != rendered_modes[MINIMAP_VIEW_SLOPE]
        assert rendered_modes[MINIMAP_VIEW_SLOPE] != rendered_modes[MINIMAP_VIEW_WALKABLE]
        assert rendered_modes[MINIMAP_VIEW_TERRAIN] != rendered_modes[MINIMAP_VIEW_TOPO]

        # Topo hint displays real VMF contour intervals & elevation span
        win.minimap_panel.minimap_view_buttons[MINIMAP_VIEW_TOPO].click()
        app.processEvents()
        assert "HU" in win.minimap_panel.minimap_hint_label.text()
        assert win.minimap_widget.topo_result is not None

        # Left-click at minimap center pans 2D MapEditor to off-center VMF center (3000, 500)
        win.minimap_panel.minimap_view_buttons[MINIMAP_VIEW_TERRAIN].click()
        map_center_px = win.minimap_widget._map_rect().center()
        press = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            QPointF(map_center_px),
            QPointF(map_center_px),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        release = QMouseEvent(
            QMouseEvent.Type.MouseButtonRelease,
            QPointF(map_center_px),
            QPointF(map_center_px),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win.minimap_widget.mousePressEvent(press)
        win.minimap_widget.mouseReleaseEvent(release)
        app.processEvents()

        vp_box_2d = win.minimap_widget._viewport_world
        assert vp_box_2d is not None
        assert 0.5 * (vp_box_2d[0] + vp_box_2d[2]) == pytest.approx(bounds.center_x, abs=40.0)
        assert 0.5 * (vp_box_2d[1] + vp_box_2d[3]) == pytest.approx(bounds.center_y, abs=40.0)

        # Switch to 3D viewport: clicking NF base position on minimap moves 3D camera & updates minimap box
        win.map_editor.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        assert win.viewport_3d is not None
        nf_px = win.minimap_widget.world_to_pixel(4400.0, -500.0)
        press_nf = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            nf_px,
            nf_px,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        rel_nf = QMouseEvent(
            QMouseEvent.Type.MouseButtonRelease,
            nf_px,
            nf_px,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win.minimap_widget.mousePressEvent(press_nf)
        win.minimap_widget.mouseReleaseEvent(rel_nf)
        app.processEvents()
        assert win.viewport_3d.canvas.camera.target_x == pytest.approx(4400.0, abs=35.0)
        assert win.viewport_3d.canvas.camera.target_y == pytest.approx(-500.0, abs=35.0)
        vp_box_3d = win.minimap_widget._viewport_world
        assert vp_box_3d is not None
        assert 0.5 * (vp_box_3d[0] + vp_box_3d[2]) == pytest.approx(4400.0, abs=35.0)
        win.map_editor.set_view_mode(VIEW_TERRAIN, user=True)
        app.processEvents()

        # Live VMF edit (overlay route + block zone) refreshes minimap overlays & walkable view
        before_walk = win.minimap_widget._scene_cache.background_image(MINIMAP_VIEW_WALKABLE, be)
        assert before_walk is not None
        before_walk_bytes = bytes(before_walk.constBits()[: before_walk.height() * before_walk.bytesPerLine()])
        win._vmf_presenter.on_route_finished(((1500.0, 1400.0), (3000.0, 500.0), (4400.0, -500.0)))
        win._vmf_presenter.on_block_zone_box(2600.0, 100.0, 3400.0, 900.0, 0.0, True)
        app.processEvents()
        updated_be = win.scene_controller.vmf_backend
        assert updated_be is not None
        after_walk = win.minimap_widget._scene_cache.background_image(MINIMAP_VIEW_WALKABLE, updated_be)
        assert after_walk is not None
        after_walk_bytes = bytes(after_walk.constBits()[: after_walk.height() * after_walk.bytesPerLine()])
        assert after_walk_bytes != before_walk_bytes

        # File -> Export Minimap works in VMF mode & survives transient Windows WinError 32 sharing locks
        assert win._actions["export_minimap"].isEnabled() is True
        out_png = vmf_dir / "vmf_minimap_export.png"
        real_replace = os.replace
        lock_State = {"hits": 0}

        def flaky_win_replace(src, dst):
            lock_State["hits"] += 1
            if lock_State["hits"] == 1:
                err = PermissionError(13, "Sharing violation")
                err.winerror = 32  # type: ignore[attr-defined]
                raise err
            return real_replace(src, dst)

        monkeypatch.setattr(atomic_io.sys, "platform", "win32")
        monkeypatch.setattr(atomic_io.os, "replace", flaky_win_replace)
        monkeypatch.setattr(atomic_io.time, "sleep", lambda _s: None)
        monkeypatch.setattr(
            "ui.export_compile_presenter.QFileDialog.getSaveFileName",
            staticmethod(lambda *_a, **_k: (str(out_png), "PNG image (*.png)")),
        )
        win._export_minimap()
        win.wait_for_pending_io()
        assert out_png.is_file()
        assert lock_State["hits"] >= 2
        with Image.open(out_png) as exported:
            assert exported.size == (1024, 1024)

        # Closing VMF restores procedural minimap state & resets zoom cleanly
        win.minimap_panel.zoom_in()
        assert win.minimap_panel.is_zoomed is True
        win.close_vmf_scene(check_dirty=False)
        app.processEvents()

        assert win.session.is_vmf_overlay_mode is False
        assert win.minimap_widget.is_scene_mode is False
        assert win.minimap_panel.is_zoomed is False
        assert win.minimap_panel.isEnabled() is True
        assert win.minimap_widget.minimap_result is proc_minimap
    finally:
        win.close()
        app.processEvents()


def test_bsp_imported_scene_activates_minimap_without_procedural_terrain(
    app,
    tmp_path: Path,
) -> None:
    """Importing a compiled .bsp on a blank project (no procedural terrain) enables full minimap views & pan."""

    bsp_path = _build_synthetic_bsp(tmp_path / "emp_bsp_minimap.bsp")
    out_vmf = tmp_path / "emp_bsp_minimap_decompiled.vmf"

    # Fresh blank project with NO procedural terrain generated
    win = MainWindow(
        ProjectController(ProjectState(map_name="blank_unbuilt", map_width_hu=8192.0, map_height_hu=8192.0)),
        settings=None,
        game_dir=None,
    )
    win.resize(1200, 800)
    win.show()
    app.processEvents()
    try:
        assert win.project_controller.terrain_result is None
        assert win.minimap_widget.state_text == "No terrain generated"

        assert win.import_bsp_scene(bsp_path, output_vmf_path=out_vmf, use_disk_cache=False) is True
        win.wait_for_pending_io()
        app.processEvents()

        assert win.session.is_vmf_overlay_mode is True
        assert win.minimap_panel.isEnabled() is True
        assert win.minimap_widget.is_scene_mode is True
        assert win.minimap_widget.state_text == "Minimap ready"
        assert win._actions["export_minimap"].isEnabled() is True

        for mode_key, _title, _tip in MINIMAP_VIEWS:
            win.minimap_panel.set_view_mode(mode_key)
            app.processEvents()
            img = win.minimap_widget.render_export_image(192, 192)
            assert img is not None and not img.isNull()

        # Asymmetric BSP bounds (Y in [-512..1024] -> center_y = +256): click center pans to BSP center
        be = win.scene_controller.vmf_backend
        assert be is not None
        panned: list[tuple[float, float]] = []
        win.minimap_widget.pan_requested.connect(lambda x, y: panned.append((x, y)))
        c_pt = win.minimap_widget._map_rect().center()
        ev = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            QPointF(c_pt),
            QPointF(c_pt),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win.minimap_widget.mousePressEvent(ev)
        assert len(panned) == 1
        assert panned[0][0] == pytest.approx(be.surface.bounds.center_x, abs=20.0)
        assert panned[0][1] == pytest.approx(be.surface.bounds.center_y, abs=20.0)
    finally:
        win.close()
        app.processEvents()
