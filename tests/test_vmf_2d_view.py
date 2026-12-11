"""Tests for true-to-game VMF 2D top-down view and normal-editor parity (D-163)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication

from core.scene import SceneBounds
from source.vmf_scene import load_vmf_scene
from ui.main_window import MainWindow, new_project_state
from ui.map_overlay import VIEW_LAYOUT, VIEW_TERRAIN
from ui.project_controller import ProjectController
from ui.tools import EditorTool
from ui.vmf_topdown_renderer import (
    VmfTopDownRenderer,
    build_ortho_topdown_mvp,
    compute_topdown_dimensions,
    render_vmf_topdown_cpu,
)

pytest.importorskip("srctools")


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _write_minimal_vmf_with_water_and_anchors(path: Path) -> Path:
    """Create a small self-contained VMF with ground brush, water brush, prop, BE/NF bases & resource."""
    vmf_text = """versioninfo
{
\t"editorversion" "400"
\t"editorbuild" "8869"
\t"mapversion" "1"
\t"formatversion" "100"
\t"prefab" "0"
}
world
{
\t"id" "1"
\t"classname" "worldspawn"
\t"skyname" "sky_day01_01"
\tsolid
\t{
\t\t"id" "10"
\t\tside
\t\t{
\t\t\t"id" "11"
\t\t\t"plane" "(-2048 2048 128) (2048 2048 128) (2048 -2048 128)"
\t\t\t"material" "NATURE/GRASSFLOOR002A"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "12"
\t\t\t"plane" "(-2048 -2048 -128) (2048 -2048 -128) (2048 2048 -128)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "13"
\t\t\t"plane" "(-2048 2048 128) (-2048 -2048 128) (-2048 -2048 -128)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "14"
\t\t\t"plane" "(2048 -2048 128) (2048 2048 128) (2048 2048 -128)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "15"
\t\t\t"plane" "(2048 2048 128) (-2048 2048 128) (-2048 2048 -128)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "16"
\t\t\t"plane" "(-2048 -2048 128) (2048 -2048 128) (2048 -2048 -128)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t}
\tsolid
\t{
\t\t"id" "20"
\t\tside
\t\t{
\t\t\t"id" "21"
\t\t\t"plane" "(-4096 4096 0) (4096 4096 0) (4096 -4096 0)"
\t\t\t"material" "NATURE/WATER_COAST01"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "22"
\t\t\t"plane" "(-4096 -4096 -256) (4096 -4096 -256) (4096 4096 -256)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "23"
\t\t\t"plane" "(-4096 4096 0) (-4096 -4096 0) (-4096 -4096 -256)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "24"
\t\t\t"plane" "(4096 -4096 0) (4096 4096 0) (4096 4096 -256)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "25"
\t\t\t"plane" "(4096 4096 0) (-4096 4096 0) (-4096 4096 -256)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "26"
\t\t\t"plane" "(-4096 -4096 0) (4096 -4096 0) (4096 -4096 -256)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t}
}
entity
{
\t"id" "100"
\t"classname" "emp_imp_commander"
\t"origin" "-1024 -1024 128"
\t"angles" "0 45 0"
}
entity
{
\t"id" "101"
\t"classname" "emp_nf_commander"
\t"origin" "1024 1024 128"
\t"angles" "0 225 0"
}
entity
{
\t"id" "102"
\t"classname" "emp_resource_point"
\t"origin" "0 0 128"
\t"angles" "0 0 0"
}
entity
{
\t"id" "103"
\t"classname" "prop_static"
\t"model" "models/props_foliage/tree_pine04.mdl"
\t"origin" "256 -256 128"
\t"angles" "0 90 0"
}
"""
    path.write_text(vmf_text, encoding="utf-8")
    return path


def test_ortho_topdown_mvp_maps_bounds_and_depth_cleanly() -> None:
    bounds = SceneBounds(
        min_x=-4096.0, max_x=4096.0, min_y=-2048.0, max_y=6144.0, min_z=-512.0, max_z=1536.0
    )
    mvp = build_ortho_topdown_mvp(bounds)
    from PySide6.QtGui import QVector4D

    # Corners in X/Y map to [-1, +1]
    tl = mvp.map(QVector4D(bounds.min_x, bounds.max_y, bounds.max_z, 1.0))
    br = mvp.map(QVector4D(bounds.max_x, bounds.min_y, bounds.min_z, 1.0))
    assert tl.x() == pytest.approx(-1.0, abs=1e-5)
    assert tl.y() == pytest.approx(1.0, abs=1e-5)
    assert br.x() == pytest.approx(1.0, abs=1e-5)
    assert br.y() == pytest.approx(-1.0, abs=1e-5)
    # Higher Z is closer to top camera (smaller NDC Z) than lower Z
    assert tl.z() < br.z()

    pw, ph = compute_topdown_dimensions(bounds, max_size_px=1024)
    assert pw == 1024 and ph == 1024
    pw2, ph2 = compute_topdown_dimensions(
        SceneBounds(min_x=0.0, max_x=4000.0, min_y=0.0, max_y=2000.0, min_z=0.0, max_z=100.0),
        max_size_px=1000,
    )
    assert pw2 == 1000 and ph2 == 500


def test_cpu_fallback_renders_water_aware_image(tmp_path: Path) -> None:
    _app()
    vmf_path = _write_minimal_vmf_with_water_and_anchors(tmp_path / "water_test.vmf")
    backend = load_vmf_scene(vmf_path, use_disk_cache=False)

    img = render_vmf_topdown_cpu(backend)
    assert not img.isNull()
    assert img.width() == backend.surface.primary_heightfield.values.shape[1]
    assert img.height() == backend.surface.primary_heightfield.values.shape[0]

    renderer = VmfTopDownRenderer(max_size_px=512, allow_offscreen_gl=False)
    img2 = renderer.render(backend, None)
    assert not img2.isNull()
    assert renderer.last_used_gpu is False
    renderer.cleanup()


def test_vmf_2d_view_layout_vs_terrain_walkability_and_hover_delete(tmp_path: Path) -> None:
    app = _app()
    vmf_path = _write_minimal_vmf_with_water_and_anchors(tmp_path / "gui_2d.vmf")
    ctrl = ProjectController(new_project_state())
    win = MainWindow(ctrl)
    win.resize(960, 640)
    win.show()
    app.processEvents()
    try:
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        app.processEvents()

        editor = win.map_editor
        assert editor.view_mode == VIEW_TERRAIN
        # Walkability Zones toggle must be enabled in VMF mode just like normal editor
        assert editor.layers_bar.layer_buttons["walkability"].isEnabled()
        assert editor.layers_bar.layer_buttons["contours"].isEnabled()
        assert editor.layers_bar.layer_buttons["slope"].isEnabled()

        # Walkability overlay builds a valid north-up RGBA image
        backend = win.scene_controller.vmf_backend
        assert backend is not None
        walk_img = editor._scene_overlay_qimage(backend, "walkability")
        assert walk_img is not None and not walk_img.isNull()

        # Terrain and Layout views must visually differ (Layout is schematic blueprint)
        pix_terrain = editor.grab().toImage()
        editor.set_view_mode(VIEW_LAYOUT, user=True)
        app.processEvents()
        assert editor.view_mode == VIEW_LAYOUT
        pix_layout = editor.grab().toImage()
        assert pix_terrain != pix_layout

        # Switching to SCULPT from Layout auto-switches back to Terrain & shows VMF sculpt hover tag
        editor.set_tool(EditorTool.SCULPT)
        app.processEvents()
        assert editor.view_mode == VIEW_TERRAIN
        editor._hover_world = editor.transform.screen_to_world(
            editor.transform.world_to_screen(editor._limit_world(editor.transform.screen_to_world(
                editor._screen_point(
                    QMouseEvent(
                        QEvent.Type.MouseMove,
                        QPointF(editor.width() * 0.5, editor.height() * 0.5),
                        QPointF(editor.width() * 0.5, editor.height() * 0.5),
                        Qt.MouseButton.NoButton,
                        Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.NoModifier,
                    )
                )
            )))
        )
        tag = editor._hover_action_text()
        assert tag is not None
        assert "Generate terrain first" not in tag[0]
        assert "displacement" in tag[0].lower()

        # Selecting a VMF prop and pressing Delete removes it cleanly via overlay (no ghost crash)
        props = [o for o in backend.objects.active_objects() if o.kind == "prop"]
        assert len(props) == 1
        prop_id = props[0].object_id
        win._vmf_presenter.on_object_selected(prop_id)
        assert editor._vmf_selected_object_id == prop_id
        del_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier)
        editor.keyPressEvent(del_ev)
        app.processEvents()
        remaining_props = [o for o in backend.objects.active_objects() if o.kind == "prop"]
        assert len(remaining_props) == 0
        assert not editor.grab().isNull()
    finally:
        win.close()
