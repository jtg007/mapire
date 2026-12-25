"""Targeted regression tests for VMF crosshair None source_id and 3D Trigger & Clip Volume overlays."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from core import make_box_brush
from core.agent_brush_entity_batch import enrich_vmf_crosshair_hit_with_base_solid
from core.agent_context import build_live_context_payload, compute_crosshair_hit
from core.convex_brush_uv import TOOL_CLIP, TOOL_NODRAW, TOOL_TRIGGER
from core.native_backend import active_native_backend
from core.scene.vmf_object_adapters import resolve_vmf_refs_in_world_box_2d
from core.scene.vmf_selection import hit_test_vmf_non_entity_2d, hit_test_vmf_non_entity_3d
from source.vmf_scene import load_vmf_scene
from ui.brush_renderer_3d import build_convex_brush_cpu_batches
from ui.main_window import MainWindow
from ui.project_controller import ProjectController, new_project_state
from ui.studio_live_bridge_ops import capture_live_studio_views
from ui.viewport_3d import TerrainViewport3D
from ui.viewport_3d_brush_ops import set_hide_clip_volumes_3d
from ui.vmf_io_overlay_2d import draw_convex_brushes_2d


STOCK_CONCRETE = "COMMON/CONCRETE/CONCRETEWALL03"
STOCK_SKY = "TOOLS/TOOLSSKYBOX"


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["mapire-overlay-regression-test"])
    assert isinstance(app, QApplication)
    return app


def _write_minimal_vmf(path: Path) -> Path:
    text = """versioninfo
{
\t"editorversion" "400"
\t"editorbuild" "8419"
\t"mapversion" "1"
\t"formatversion" "100"
\t"prefab" "0"
}
world
{
\t"id" "1"
\t"mapversion" "1"
\t"classname" "worldspawn"
\t"skyname" "empsky_day1"
\tsolid
\t{
\t\t"id" "10"
\t\tside
\t\t{
\t\t\t"id" "100"
\t\t\t"plane" "(-512 512 0) (512 512 0) (512 -512 0)"
\t\t\t"material" "COMMON/CONCRETE/CONCRETEWALL03"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "101"
\t\t\t"plane" "(-512 -512 -32) (512 -512 -32) (512 512 -32)"
\t\t\t"material" "COMMON/CONCRETE/CONCRETEWALL03"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "102"
\t\t\t"plane" "(-512 512 0) (-512 -512 0) (-512 -512 -32)"
\t\t\t"material" "COMMON/CONCRETE/CONCRETEWALL03"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "103"
\t\t\t"plane" "(512 512 -32) (512 -512 -32) (512 -512 0)"
\t\t\t"material" "COMMON/CONCRETE/CONCRETEWALL03"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "104"
\t\t\t"plane" "(512 512 0) (-512 512 0) (-512 512 -32)"
\t\t\t"material" "COMMON/CONCRETE/CONCRETEWALL03"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "105"
\t\t\t"plane" "(512 -512 -32) (-512 -512 -32) (-512 -512 0)"
\t\t\t"material" "COMMON/CONCRETE/CONCRETEWALL03"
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
\t"id" "200"
\t"classname" "emp_info_player_imp"
\t"origin" "0 0 32"
}
"""
    path.write_text(text, encoding="utf-8")
    return path


def test_crosshair_hit_none_source_id_on_convex_brush_in_live_context(tmp_path: Path) -> None:
    """ConvexBrush BVH hits have source_id=None and must never crash get_live_context."""
    vmf_path = _write_minimal_vmf(tmp_path / "crosshair_none.vmf")
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)

    # Place a solid ConvexBrush directly under (0, 0) at Z=[0..128]; its CompositeBVH triangles have source_id=-1 -> None
    brush = make_box_brush("br_center", (-128, -128, 0), (128, 128, 128), material=STOCK_CONCRETE)
    backend.apply_overlay(replace(backend.overlay, convex_brushes=(brush,)))

    # 1) Direct unit check on enrich_vmf_crosshair_hit_with_base_solid with source_id=None
    base_payload = {"hit": True, "source_id": None}
    enriched = enrich_vmf_crosshair_hit_with_base_solid(backend, None, dict(base_payload))
    assert enriched == base_payload
    assert "base_solid_id" not in enriched

    # 2) Full compute_crosshair_hit aiming straight down at the ConvexBrush top face (Z=128)
    hit = compute_crosshair_hit(
        eye_hu=(0.0, 0.0, 400.0),
        forward=(0.0, 0.0, -1.0),
        bounds_xy=(-512.0, -512.0, 512.0, 512.0),
        vmf_backend=backend,
    )
    assert hit["hit"] is True
    assert hit["source_id"] is None
    assert abs(hit["hit_hu"][2] - 128.0) <= 1.0

    # 3) Full build_live_context_payload succeeds cleanly with ok=True
    ctx = build_live_context_payload(
        mode="vmf_overlay",
        document_path=str(vmf_path),
        map_name="crosshair_none",
        is_dirty=False,
        revision_id="vmf_overlay:1:1:1",
        scene_revision=1,
        last_saved_revision=1,
        overlay_path=None,
        camera={"eye_hu": [0.0, 0.0, 400.0], "forward": [0.0, 0.0, -1.0], "yaw": 0.0, "pitch": 89.0, "fov": 55.0},
        bounds_xy=(-512.0, -512.0, 512.0, 512.0),
        vmf_backend=backend,
    )
    assert ctx["ok"] is True
    assert ctx["crosshair_hit"]["hit"] is True
    assert ctx["crosshair_hit"]["source_id"] is None


def test_trigger_clip_volumes_cpu_batches_editor_vs_in_game() -> None:
    """Verify brush renderer CPU batching strips toolstrigger/clip on hide_clip_volumes and all tool faces in In-Game."""
    brushes = (
        make_box_brush("br_world", (0, 0, 0), (128, 128, 128), material=STOCK_CONCRETE, auto_nodraw_hidden=False),
        make_box_brush("br_trigger", (256, 0, 0), (512, 256, 256), material=TOOL_TRIGGER, auto_nodraw_hidden=False),
        make_box_brush("br_clip", (-256, 0, 0), (-128, 128, 128), material=TOOL_CLIP, auto_nodraw_hidden=False),
        make_box_brush("br_nodraw", (0, 256, 0), (128, 384, 128), material=TOOL_NODRAW, auto_nodraw_hidden=False),
    )

    # Editor default: concrete + all 3 tool brushes visible
    w_all, t_all, e_all, _ = build_convex_brush_cpu_batches(brushes, hide_clip_volumes=False, hide_all_tool_volumes=False)
    assert len(w_all) == 1
    assert t_all.shape[0] == 3 * 12 * 3  # 3 tool boxes * 12 tris * 3 verts
    assert e_all.shape[0] > 0

    # Hide Clips / Overlays -> Trigger & Clip Volumes OFF: trigger & clip stripped, nodraw & concrete stay
    w_nc, t_nc, e_nc, _ = build_convex_brush_cpu_batches(brushes, hide_clip_volumes=True, hide_all_tool_volumes=False)
    assert len(w_nc) == 1
    assert t_nc.shape[0] == 1 * 12 * 3  # only br_nodraw remains
    assert e_nc.shape[0] < e_all.shape[0]

    # In-Game clean preview: ALL tool faces (incl. nodraw/skybox) and unselected wireframes stripped; world faces intact
    w_ig, t_ig, e_ig, _ = build_convex_brush_cpu_batches(
        brushes,
        hide_clip_volumes=True,
        hide_all_tool_volumes=True,
        hide_unselected_edges=True,
    )
    assert len(w_ig) == 1
    assert t_ig.shape[0] == 0
    assert e_ig.shape[0] == 0


def test_overlays_trigger_volumes_sync_in_game_and_live_capture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overlays -> Trigger & Clip Volumes syncs bi-directionally with Hide Clips, In-Game & capture_live_views."""
    import os

    monkeypatch.setenv("MAPIRE_DISABLE_LIVE_BRIDGE", "1")
    if os.environ.get("MAPIRE_REQUIRE_NATIVE") == "1":
        assert active_native_backend() == "native"

    app = _ensure_qapp()
    ctrl = ProjectController(new_project_state())
    vp = TerrainViewport3D(ctrl)
    try:
        vp.show()
        app.processEvents()
        blockout = vp.canvas._brush_blockout
        trig_btn = vp.toggle_buttons["trigger_volumes"]
        hide_btn = vp.tool_options_bar.brush_options_strip.hide_clips_btn

        # Initial default: Trigger & Clip Volumes ON -> hide_clip_volumes=False -> Hide Clips unchecked
        assert trig_btn.isChecked() is True
        assert blockout.hide_clip_volumes is False
        assert hide_btn.isChecked() is False
        active_on = sum(1 for b in vp.toggle_buttons.values() if b.isChecked())
        assert vp.overlays_button.text() == f"Overlays ({active_on})"

        # 1) Toggle OFF from Overlays menu -> hides clips, syncs Brush -> Hide Clips ON, decrements Overlays badge
        trig_btn.setChecked(False)
        app.processEvents()
        assert blockout.hide_clip_volumes is True
        assert hide_btn.isChecked() is True
        assert vp.overlays_button.text() == f"Overlays ({active_on - 1})"

        # 2) Toggle OFF Hide Clips in Brush toolbar -> restores Overlays -> Trigger & Clip Volumes ON
        hide_btn.setChecked(False)
        app.processEvents()
        assert blockout.hide_clip_volumes is False
        assert trig_btn.isChecked() is True
        assert vp.overlays_button.text() == f"Overlays ({active_on})"

        # 3) Entering In-Game auto-hides triggers; exiting restores user's ON preference
        vp.set_in_game_mode(True)
        app.processEvents()
        assert vp.canvas.in_game_mode is True
        assert trig_btn.isChecked() is False
        assert blockout.hide_clip_volumes is True
        assert hide_btn.isChecked() is True

        vp.set_in_game_mode(False)
        app.processEvents()
        assert vp.canvas.in_game_mode is False
        assert trig_btn.isChecked() is True
        assert blockout.hide_clip_volumes is False
        assert hide_btn.isChecked() is False

        # 4) If user explicitly hid triggers BEFORE In-Game, exiting In-Game keeps them hidden!
        set_hide_clip_volumes_3d(vp, True)
        app.processEvents()
        assert blockout.hide_clip_volumes is True and trig_btn.isChecked() is False
        vp.set_in_game_mode(True)
        app.processEvents()
        vp.set_in_game_mode(False)
        app.processEvents()
        assert blockout.hide_clip_volumes is True
        assert trig_btn.isChecked() is False
        assert hide_btn.isChecked() is True
    finally:
        vp.close()
        app.processEvents()

    # 5) capture_live_studio_views(in_game=True) temporarily activates In-Game (hiding triggers) and restores editor state
    win = MainWindow(ProjectController(new_project_state()))
    try:
        win.show()
        app.processEvents()
        vp2 = win._ensure_viewport_3d()
        assert vp2 is not None
        set_hide_clip_volumes_3d(vp2, False)
        assert vp2.canvas.in_game_mode is False
        assert vp2.canvas._brush_blockout.hide_clip_volumes is False

        seen_states: list[tuple[bool, bool]] = []
        orig_read = __import__("ui.studio_live_bridge_ops", fromlist=["read_live_camera_dict"]).read_live_camera_dict

        def _spy_read(w):
            seen_states.append((bool(vp2.canvas.in_game_mode), bool(vp2.canvas._brush_blockout.hide_clip_volumes)))
            return orig_read(w)

        with patch("ui.studio_live_bridge_ops.read_live_camera_dict", side_effect=_spy_read):
            res = capture_live_studio_views(
                win,
                include_current_view=True,
                output_dir=str(tmp_path / "cap_ig"),
                in_game=True,
            )
        assert res["ok"] is True
        assert seen_states == [(True, True)]
        # Restored cleanly to editor mode with trigger volumes visible again!
        assert vp2.canvas.in_game_mode is False
        assert vp2.canvas._brush_blockout.hide_clip_volumes is False
        assert vp2.toggle_buttons["trigger_volumes"].isChecked() is True
    finally:
        win.close()
        app.processEvents()


def test_2d_and_3d_trigger_volumes_sync_rendering_and_picking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2D Overlays -> Trigger & Clip Volumes shares hide_clip_volumes with 3D and filters 2D draw & 2D/3D picks."""
    import os

    monkeypatch.setenv("MAPIRE_DISABLE_LIVE_BRIDGE", "1")
    if os.environ.get("MAPIRE_REQUIRE_NATIVE") == "1":
        assert active_native_backend() == "native"

    app = _ensure_qapp()

    # 1) 2D <-> 3D bi-directional sync (including lazy 3D init inheriting 2D choice!)
    win = MainWindow(ProjectController(new_project_state()))
    try:
        win.show()
        app.processEvents()
        ed = win.map_editor
        btn_2d = ed.layers_bar.layer_buttons["trigger_volumes"]
        assert btn_2d.isChecked() is True
        assert ed.overlay_flags.hide_clip_volumes is False
        badge_on = sum(1 for b in ed.layers_bar.layer_buttons.values() if b.isEnabled() and b.isChecked())
        assert ed.layers_bar.overlays_button.text() == f"Overlays ({badge_on})"

        # Hide Trigger & Clip Volumes in 2D BEFORE 3D viewport is even instantiated
        btn_2d.setChecked(False)
        app.processEvents()
        assert ed.overlay_flags.hide_clip_volumes is True
        assert ed.layers_bar.overlays_button.text() == f"Overlays ({badge_on - 1})"

        # Open 3D viewport -> must inherit hide_clip_volumes=True immediately!
        vp = win._ensure_viewport_3d()
        assert vp is not None
        app.processEvents()
        assert vp.canvas._brush_blockout.hide_clip_volumes is True
        assert vp.toggle_buttons["trigger_volumes"].isChecked() is False
        assert vp.tool_options_bar.brush_options_strip.hide_clips_btn.isChecked() is True

        # Uncheck Brush -> Hide Clips in 3D -> syncs back to 2D Overlays immediately!
        vp.tool_options_bar.brush_options_strip.hide_clips_btn.setChecked(False)
        app.processEvents()
        assert ed.overlay_flags.hide_clip_volumes is False
        assert btn_2d.isChecked() is True
        assert ed.layers_bar.overlays_button.text() == f"Overlays ({badge_on})"

        # Toggle OFF from 3D Overlays menu -> syncs back to 2D Overlays immediately!
        vp.toggle_buttons["trigger_volumes"].setChecked(False)
        app.processEvents()
        assert ed.overlay_flags.hide_clip_volumes is True
        assert btn_2d.isChecked() is False
    finally:
        win.close()
        app.processEvents()

    # 2) 2D QPainter drawing skips orange toolstrigger brush when hide_clip_volumes=True while keeping world brush
    concrete_br = make_box_brush("br_concrete", (-64, -64, 0), (64, 64, 96), material=STOCK_CONCRETE, auto_nodraw_hidden=False)
    trigger_br = make_box_brush("br_giant_trigger", (-400, -400, 128), (400, 400, 384), material=TOOL_TRIGGER, auto_nodraw_hidden=False)

    class _Simple2DTransform:
        def world_to_screen(self, pt):
            from types import SimpleNamespace
            return SimpleNamespace(x=(float(pt.x) + 512.0) * 0.25, y=(512.0 - float(pt.y)) * 0.25)

    tf = _Simple2DTransform()

    def _render_2d(hide_clips: bool) -> QImage:
        img = QImage(256, 256, QImage.Format.Format_RGBA8888)
        img.fill(0)
        p = QPainter(img)
        draw_convex_brushes_2d(p, tf, (concrete_br, trigger_br), hide_clip_volumes=hide_clips)
        p.end()
        return img

    img_shown = _render_2d(hide_clips=False)
    img_hidden = _render_2d(hide_clips=True)
    # Sample a pixel inside the outer trigger wing (outside the concrete box): opaque orange when shown, blank when hidden!
    px_shown = img_shown.pixelColor(48, 48)
    px_hidden = img_hidden.pixelColor(48, 48)
    assert px_shown.alpha() > 0 and px_shown.red() > 180
    assert px_hidden.alpha() == 0
    # Center pixel over concrete brush stays visible when triggers are hidden!
    assert img_hidden.pixelColor(128, 128).alpha() > 0

    # 3) 2D click pick, 3D ray pick, and 2D marquee box-select all skip hidden trigger brushes cleanly
    vmf_path = _write_minimal_vmf(tmp_path / "pick_2d_triggers.vmf")
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)
    backend.apply_overlay(replace(backend.overlay, convex_brushes=(concrete_br, trigger_br)))

    # Visible: trigger sits above concrete -> 2D/3D clicks hit trigger, 2D marquee returns both
    hit_2d_vis = hit_test_vmf_non_entity_2d(backend.overlay, 0.0, 0.0, hide_clip_volumes=False)
    assert hit_2d_vis is not None and hit_2d_vis.item_id == "br_giant_trigger"
    hit_3d_vis = hit_test_vmf_non_entity_3d(backend.overlay, (0.0, 0.0, 600.0), (0.0, 0.0, -1.0), hide_clip_volumes=False)
    assert hit_3d_vis is not None and hit_3d_vis.item_id == "br_giant_trigger"
    box_vis = resolve_vmf_refs_in_world_box_2d(backend, -450.0, -450.0, 450.0, 450.0, hide_clip_volumes=False)
    assert {r.item_id for r in box_vis if r.kind == "convex_brush"} == {"br_concrete", "br_giant_trigger"}

    # Hidden: 2D/3D clicks pass straight through invisible trigger to concrete brush; marquee excludes trigger!
    hit_2d_hid = hit_test_vmf_non_entity_2d(backend.overlay, 0.0, 0.0, hide_clip_volumes=True)
    assert hit_2d_hid is not None and hit_2d_hid.item_id == "br_concrete"
    hit_3d_hid = hit_test_vmf_non_entity_3d(backend.overlay, (0.0, 0.0, 600.0), (0.0, 0.0, -1.0), hide_clip_volumes=True)
    assert hit_3d_hid is not None and hit_3d_hid.item_id == "br_concrete"
    box_hid = resolve_vmf_refs_in_world_box_2d(backend, -450.0, -450.0, 450.0, 450.0, hide_clip_volumes=True)
    assert {r.item_id for r in box_hid if r.kind == "convex_brush"} == {"br_concrete"}
