"""Offscreen Qt GUI, 3D ghost/preview, VIS blocker, and 0-disk-I/O tests for ``.mprefab`` UI."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import shutil
import time
import zipfile

import numpy as np
import pytest

from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QKeyEvent, QMouseEvent, QPainter
from PySide6.QtWidgets import QApplication

from core import (
    Base,
    Faction,
    MprefabDefinition,
    Point2D,
    ProjectState,
    SymmetryMode,
    generate_terrain,
)
from source.mprefab_bundle import find_asset_forge_dist_dir, load_mprefab_bundle
from ui.blender_prefabs_dialog import (
    PREVIEW_DETAIL_PX,
    BlenderPrefabsDialog,
    render_transparent_preview_pixmap,
)
from ui.map_editor import MapEditor
from ui.map_overlay import MapOverlayFlags
from ui.minimap_preview import MinimapPreviewWidget
from ui.mprefab_inline_editor import MprefabInlineEditor
from ui.mprefab_service import MPREFAB_GL_SCOPE, MprefabLibraryService
from ui.mprefab_viewport_bridge import (
    MprefabViewportBridge3D,
    hit_test_mprefab_2d,
    pick_mprefab_3d,
)
from ui.mprefab_worker import MprefabModelPrefetcher
from ui.project_controller import ProjectController
from ui.tools import EditorTool, Selection, SelectionKind
from ui.viewport_3d import TerrainViewport3D
from ui.vis_blocker_overlay_3d import VisBlockerOverlayRenderer


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _wait_until(predicate, *, timeout_s: float = 15.0) -> bool:
    app = _app()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.015)
    app.processEvents()
    return bool(predicate())


def _real_dist_dir() -> Path | None:
    d = find_asset_forge_dist_dir()
    if d is not None and d.is_dir():
        return d
    return None


def _make_controller_with_terrain() -> ProjectController:
    state = ProjectState(
        map_name="mprefab_ui_test",
        seed=42,
        map_width_hu=16384.0,
        map_height_hu=16384.0,
        be_base=Base(Faction.BE, -4096.0, 0.0),
        nf_base=Base(Faction.NF, 4096.0, 0.0),
    )
    terrain = generate_terrain(state)
    ctrl = ProjectController(replace(state, terrain_result=terrain))
    return ctrl


# ------------------------------------------------------------------ 1) BlenderPrefabsDialog & Async Workers


def test_blender_prefabs_dialog_scans_real_bundles_previews_and_places() -> None:
    dist_dir = _real_dist_dir()
    if dist_dir is None:
        pytest.skip("Sibling ../mapire-asset-forge/dist not present")

    _app()
    ctrl = _make_controller_with_terrain()
    service = MprefabLibraryService()
    dlg = BlenderPrefabsDialog(
        ctrl,
        service=service,
        extra_scan_dirs=(dist_dir,),
        auto_scan=True,
    )
    try:
        assert _wait_until(lambda: len(dlg.catalog_items()) >= 3), "Async scan did not load reference .mprefab bundles"
        by_id = {it.asset_id: it for it in dlg.catalog_items()}
        assert "nf_crate_large_01" in by_id
        assert "nf_wall_large_01" in by_id
        assert "arch_bunker_demo" in by_id

        # Verify transparent 256x256 preview.png preserves alpha and renders crisp 256x256 detail pixmap.
        wall = by_id["nf_wall_large_01"]
        assert wall.preview_png_bytes is not None
        raw_img = QImage.fromData(wall.preview_png_bytes)
        assert not raw_img.isNull()
        assert raw_img.width() == 256 and raw_img.height() == 256
        assert raw_img.hasAlphaChannel()
        pix = render_transparent_preview_pixmap(wall.preview_png_bytes, size_px=PREVIEW_DETAIL_PX)
        assert pix.width() == PREVIEW_DETAIL_PX and pix.height() == PREVIEW_DETAIL_PX

        # Select arch_bunker_demo and verify HU / Soldier / Tank & Solids/VIS/Zones labels.
        for row in range(dlg.tile_list.count()):
            lwi = dlg.tile_list.item(row)
            if lwi.data(Qt.ItemDataRole.UserRole) == "arch_bunker_demo":
                dlg.tile_list.setCurrentRow(row)
                break
        _app().processEvents()
        assert "HU" in dlg.detail_dims_label.text()
        assert "Soldier H" in dlg.detail_dims_label.text()
        assert "Tank W" in dlg.detail_dims_label.text()
        assert "Solids:" in dlg.detail_stats_label.text()
        assert "VIS:" in dlg.detail_stats_label.text()
        assert "Zones:" in dlg.detail_stats_label.text()

        # Select nf_crate_large_01 and trigger Place in Map -> auto-imports both NF and BE counterpart!
        placed_ids: list[str] = []
        dlg.place_requested.connect(placed_ids.append)
        for row in range(dlg.tile_list.count()):
            lwi = dlg.tile_list.item(row)
            if lwi.data(Qt.ItemDataRole.UserRole) == "nf_crate_large_01":
                dlg.tile_list.setCurrentRow(row)
                break
        _app().processEvents()
        dlg._place_selected()
        assert placed_ids == ["nf_crate_large_01"]
        imported_ids = {d.asset_id for d in ctrl.draft_state.mprefab_definitions}
        assert "nf_crate_large_01" in imported_ids
        if "be_crate_large_01" in by_id:
            assert "be_crate_large_01" in imported_ids
    finally:
        dlg.shutdown()
        dlg.close()


def test_blender_prefabs_dialog_async_blend_hot_reload_mock_runner(tmp_path: Path) -> None:
    dist_dir = _real_dist_dir()
    if dist_dir is None or not (dist_dir / "nf_crate_large_01.mprefab").is_file():
        pytest.skip("Reference nf_crate_large_01.mprefab not present")

    _app()
    ctrl = _make_controller_with_terrain()
    src_bundle = dist_dir / "nf_crate_large_01.mprefab"
    fake_blend = tmp_path / "nf_crate_large_01.blend"
    fake_blend.write_bytes(b"BLENDER-mock")
    out_bundle = tmp_path / "nf_crate_large_01.mprefab"

    def _mock_runner(cmd, **kwargs):
        shutil.copy2(src_bundle, out_bundle)
        return SimpleNamespace(returncode=0, stdout="mock forge build ok\n", stderr="")

    service = MprefabLibraryService()
    if not service.forge_status().available:
        pytest.skip("Sibling mapire-asset-forge not present")

    dlg = BlenderPrefabsDialog(
        ctrl,
        service=service,
        subprocess_runner=_mock_runner,
        auto_scan=False,
    )
    reloaded: list[str] = []
    dlg.definition_reloaded.connect(reloaded.append)
    try:
        started = dlg.compile_blend_async(fake_blend, output_path=out_bundle, asset_id="nf_crate_large_01")
        assert started is True
        assert _wait_until(lambda: "nf_crate_large_01" in reloaded), "Mock forge build did not emit definition_reloaded"
        assert any(d.asset_id == "nf_crate_large_01" for d in ctrl.draft_state.mprefab_definitions)
    finally:
        dlg.shutdown()
        dlg.close()


# ------------------------------------------------------------------ 2) Async Prefetcher + 0 Disk I/O in mouseMoveEvent


def test_mprefab_3d_ghost_preview_and_zero_disk_io_in_mouse_move(monkeypatch) -> None:
    dist_dir = _real_dist_dir()
    if dist_dir is None:
        pytest.skip("Sibling ../mapire-asset-forge/dist not present")
    nf_bundle = dist_dir / "nf_crate_large_01.mprefab"
    be_bundle = dist_dir / "be_crate_large_01.mprefab"
    if not nf_bundle.is_file() or not be_bundle.is_file():
        pytest.skip("Reference NF/BE crate bundles not present")

    _app()
    ctrl = _make_controller_with_terrain()
    nf_loaded = load_mprefab_bundle(nf_bundle)
    be_loaded = load_mprefab_bundle(be_bundle)
    ctrl.register_mprefab_definition(nf_loaded.definition)
    ctrl.register_mprefab_definition(be_loaded.definition)

    vp = TerrainViewport3D(ctrl)
    prefetcher = MprefabModelPrefetcher(MprefabLibraryService(), vp)
    ready_models: list[str] = []
    prefetcher.model_ready.connect(
        lambda mp, sk, parsed, force: (
            prefetcher.apply_ready_to_canvas(vp.canvas, mp, sk, parsed, force),
            vp.canvas.refresh_mprefab_render(),
            vp._refresh_tool_overlay(),
            ready_models.append(mp),
        )
    )
    try:
        # Ensure game_dir is None — custom .mprefab 3D preview MUST work even without Empires game_dir!
        vp.canvas.set_game_dir(None)
        vp.set_scene(ctrl.state, ctrl.terrain_result, MapOverlayFlags())
        vp.set_symmetry_mode(SymmetryMode.POINT_180, emit=False)
        vp.start_mprefab_placement("nf_crate_large_01")

        # Stage 1: Prefetch asynchronously off the main thread.
        assert prefetcher.prefetch_state_definitions(ctrl.draft_state, canvas=vp.canvas) == 2
        assert _wait_until(lambda: len(ready_models) >= 2), "Background .mprefab model prefetch did not finish"
        assert vp.canvas.has_cached_prop_model(nf_loaded.definition.model_path, 0, scope=MPREFAB_GL_SCOPE)
        assert vp.canvas.has_cached_prop_model(be_loaded.definition.model_path, 0, scope=MPREFAB_GL_SCOPE)

        # Stage 2: HARD 0-I/O GUARD — forbid ZipFile and load_mprefab_parsed_model during mouseMoveEvent!
        def _forbid_io(*args, **kwargs):
            raise AssertionError("Synchronous disk I/O is strictly forbidden during mouseMoveEvent / hover!")

        monkeypatch.setattr(zipfile, "ZipFile", _forbid_io)
        import source.mprefab_bundle as bundle_mod

        monkeypatch.setattr(bundle_mod, "load_mprefab_parsed_model", _forbid_io)

        # Simulate hover movement in 3D placement mode -> must produce 2 textured StudioMDL ghosts (NF + BE mirror)!
        vp._on_terrain_hovered(Point2D(1200.0, -800.0), None)
        vp._on_terrain_hovered(Point2D(1400.0, -950.0), None)
        ghosts = vp._mprefab_3d.active_ghosts
        assert len(ghosts) == 2
        ghost_models = {g.model_path for g in ghosts}
        assert nf_loaded.definition.model_path in ghost_models
        assert be_loaded.definition.model_path in ghost_models

        # Rotate via [ / ] step helper (0 disk I/O) and place in 3D!
        assert vp._mprefab_3d.handle_step_3d(vp, 1) is True
        assert vp._mprefab_3d.placement.yaw_degrees == pytest.approx(15.0)
        vp._press_prop_tool_3d(Point2D(1400.0, -950.0))
        assert len(ctrl.draft_state.mprefab_instances) == 2
        placed_assets = {m.asset_id for m in ctrl.draft_state.mprefab_instances}
        assert placed_assets == {"nf_crate_large_01", "be_crate_large_01"}

        # Sync 3D scene and verify placed groups + 3D OBB ray picking + live sculpt re-grounding (still 0 disk I/O)!
        vp.set_scene(ctrl.state, ctrl.terrain_result, MapOverlayFlags())
        assert nf_loaded.definition.model_path in vp.canvas._mprefab_3d.placed_mdl_groups
        assert be_loaded.definition.model_path in vp.canvas._mprefab_3d.placed_mdl_groups

        first_box = vp.canvas._mprefab_3d.pick_boxes[0]
        origin = np.array([first_box.x, first_box.y, first_box.z + 600.0], dtype=np.float64)
        direction = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        picked = pick_mprefab_3d(vp.canvas._mprefab_3d.pick_boxes, origin, direction, z_scale=1.0)
        assert picked == Selection.mprefab(first_box.instance_id)

        # Live sculpt re-grounding: raise terrain by +120 HU and verify placed Z shifts by +120 HU!
        hf = ctrl.terrain_result.heightfield
        raised = replace(hf, values=hf.values + 120.0)
        old_z = vp.canvas._mprefab_3d.placed_mdl_groups[nf_loaded.definition.model_path][0].z
        vp.canvas.set_preview_heightfield(
            raised,
            affected_aabb=(first_box.x - 512.0, first_box.y - 512.0, first_box.x + 512.0, first_box.y + 512.0),
        )
        new_z = vp.canvas._mprefab_3d.placed_mdl_groups[nf_loaded.definition.model_path][0].z
        assert new_z == pytest.approx(old_z + 120.0, abs=1.5)
    finally:
        prefetcher.shutdown()
        vp.close()


# ------------------------------------------------------------------ 3) Inline Editor, 2D Editor, Minimap & VIS Blockers


def test_mprefab_2d_editor_inline_controls_minimap_and_vis_blockers() -> None:
    dist_dir = _real_dist_dir()
    if dist_dir is None or not (dist_dir / "arch_bunker_demo.mprefab").is_file():
        pytest.skip("Reference arch_bunker_demo.mprefab not present")

    _app()
    ctrl = _make_controller_with_terrain()
    bunker = load_mprefab_bundle(dist_dir / "arch_bunker_demo.mprefab")
    ctrl.register_mprefab_definition(bunker.definition)

    editor = MapEditor(ctrl)
    minimap = MinimapPreviewWidget()
    vis_overlay = VisBlockerOverlayRenderer()
    try:
        editor.resize(640, 480)
        editor.start_mprefab_placement("arch_bunker_demo")
        assert editor.current_tool is EditorTool.PROP
        assert editor.tool_options_bar.mprefab_placement_chip.active_asset_id == "arch_bunker_demo"

        # Rotate via ] key in 2D before placing
        key_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_BracketRight, Qt.KeyboardModifier.NoModifier)
        editor.keyPressEvent(key_ev)
        assert editor._mprefab_placement.yaw_degrees == pytest.approx(15.0)

        # Place in 2D
        editor._press_prop_tool(Point2D(800.0, 400.0))
        assert len(ctrl.draft_state.mprefab_instances) == 1
        inst = ctrl.draft_state.mprefab_instances[0]
        assert inst.yaw_degrees == pytest.approx(15.0)

        # Exit placement via Esc -> Select tool
        editor.handle_escape()
        assert editor._mprefab_placement.active_asset_id is None
        editor.set_tool(EditorTool.SELECT)

        # Exact 2D hit test and inline editor binding
        hit = hit_test_mprefab_2d(ctrl.draft_state, Point2D(inst.x, inst.y))
        assert hit == Selection.mprefab(inst.instance_id)
        editor._set_selection(hit)
        _app().processEvents()

        inline: MprefabInlineEditor = editor.tool_options_bar.selection_bar.mprefab_editor
        assert not inline.isHidden()
        assert "HU" in inline.dims_label.text()

        # Rotate +15° & adjust Z-offset via inline editor -> updates ProjectState with 1 Undo!
        inline.rot_p15_btn.click()
        inline.z_slider.setValue(2)  # +32 HU
        _app().processEvents()
        updated = ctrl.draft_state.mprefab_instances[0]
        assert updated.yaw_degrees == pytest.approx(30.0)
        assert updated.z_offset_hu == pytest.approx(32.0)

        # Paint 2D editor and Minimap footprint without crashing
        img_2d = QImage(320, 240, QImage.Format.Format_ARGB32)
        img_2d.fill(Qt.GlobalColor.black)
        p2 = QPainter(img_2d)
        editor._draw_structures(p2)
        p2.end()

        minimap.set_context(ctrl.state, ctrl.terrain_result)
        mini_img = minimap.render_export_image(256, 256)
        assert mini_img is not None and mini_img.width() == 256

        # Overlays -> VIS Blockers includes .mprefab VIS blocker & refreshes live when toggled!
        vis_overlay.sync_scene(ctrl.state, ctrl.terrain_result, visible=True)
        mesh_with = vis_overlay.mesh
        assert mesh_with is not None and mesh_with.blocker_count > 0
        count_with = mesh_with.blocker_count

        inline.vis_btn.setChecked(False)
        _app().processEvents()
        vis_overlay.sync_scene(ctrl.state, ctrl.terrain_result, visible=True)
        mesh_without = vis_overlay.mesh
        assert mesh_without is not None
        assert mesh_without.blocker_count < count_with

        # Mirror action creates symmetric partner and Del deletes cleanly!
        editor.set_symmetry_mode(SymmetryMode.POINT_180)
        editor._mirror_selection()
        assert len(ctrl.draft_state.mprefab_instances) == 2

        editor._delete_selection()
        assert len(ctrl.draft_state.mprefab_instances) == 0
        ctrl.undo()
        assert len(ctrl.draft_state.mprefab_instances) == 2
    finally:
        editor.close()
        minimap.close()


def test_main_window_3d_mprefab_placement_syncs_scene_and_handles_2d_handoff() -> None:
    """End-to-end MainWindow regression: placing/editing/undoing .mprefab in 3D syncs live."""

    _app()
    from ui.main_window import MainWindow
    from ui.map_editor import VIEW_3D, VIEW_LAYOUT

    dist_dir = _real_dist_dir()
    if dist_dir is None:
        pytest.skip("Sibling ../mapire-asset-forge/dist not present")
    ctrl = _make_controller_with_terrain()
    win = MainWindow(ctrl, settings=None, game_dir=None)
    try:
        item = win._mprefab_service.load_bundle_item(dist_dir / "nf_crate_large_01.mprefab")
        defn = item.definition

        # 1) Start in 3D view, register definition, begin placement -> click places & appears live in 3D
        win._on_map_view_mode_changed(VIEW_3D)
        vp = win._viewport_3d
        assert vp is not None
        vp.resize(800, 600)
        vp.canvas.resize(800, 600)

        key_before_def = win.session.last_synced_viewport_3d_key
        ctrl.register_mprefab_definition(defn)
        _app().processEvents()
        assert win.session.last_synced_viewport_3d_key != key_before_def

        win._on_mprefab_definition_reloaded(defn.asset_id)
        win._start_mprefab_placement(defn.asset_id)
        win._mprefab_prefetcher.wait_for_idle(5000)
        _app().processEvents()

        assert vp.current_tool is EditorTool.PROP
        assert vp.canvas._edit_tool is EditorTool.PROP
        assert vp._mprefab_3d.is_placing
        assert defn.asset_id in win.status_tool_hint_label.text()
        assert vp.canvas.has_cached_prop_model(defn.model_path, 0, scope=MPREFAB_GL_SCOPE)

        starter_key_before = win.session.current_starter_export_key()
        minimap_key_before = win.session.current_minimap_export_key()

        center = QPointF(400.0, 300.0)
        vp.canvas.mouseMoveEvent(
            QMouseEvent(QEvent.Type.MouseMove, center, center, Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
        )
        _app().processEvents()
        assert len(vp._mprefab_3d.active_ghosts) == 1

        vp.canvas.mousePressEvent(
            QMouseEvent(QEvent.Type.MouseButtonPress, center, center, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        )
        _app().processEvents()

        assert len(ctrl.state.mprefab_instances) == 1
        assert vp._state is not None and len(vp._state.mprefab_instances) == 1
        assert len(vp._mprefab_3d.placed_mdl_groups.get(defn.model_path, ())) == 1
        assert len(vp._mprefab_3d.pick_boxes) == 1
        assert vp._mprefab_3d.fallback_mesh is None
        assert win.session.current_starter_export_key() != starter_key_before
        assert win.session.current_minimap_export_key() != minimap_key_before

        # 2) Rotate via ] and place a 2nd crate -> 3D updates immediately to 2 crates
        vp._nudge_brush(1)
        p2 = QPointF(460.0, 300.0)
        vp.canvas.mousePressEvent(
            QMouseEvent(QEvent.Type.MouseButtonPress, p2, p2, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        )
        _app().processEvents()
        assert len(ctrl.state.mprefab_instances) == 2
        assert len(vp._mprefab_3d.placed_mdl_groups.get(defn.model_path, ())) == 2
        assert len(vp._mprefab_3d.pick_boxes) == 2

        # 3) Select 2nd crate, then Undo -> 3D immediately drops to 1 crate & prunes stale selection
        second_id = ctrl.state.mprefab_instances[1].instance_id
        vp._set_selection_3d(Selection.mprefab(second_id))
        assert vp.selection == Selection.mprefab(second_id)
        ctrl.undo()
        _app().processEvents()
        assert len(ctrl.state.mprefab_instances) == 1
        assert len(vp._mprefab_3d.placed_mdl_groups.get(defn.model_path, ())) == 1
        assert vp.selection is None

        # 4) Cancelling placement in 3D also clears 2D placement when switching back to 2D
        vp.cancel_mprefab_placement()
        win._on_map_view_mode_changed(VIEW_LAYOUT)
        assert win.map_editor._mprefab_placement.active_asset_id is None
    finally:
        win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
        win.close()


def test_main_window_2d_ram_cache_handoff_to_3d_avoids_fallback_double_box() -> None:
    """When .mprefab finishes decoding in 2D before 3D opens, switching to 3D renders real MDL with no fallback box."""

    _app()
    from ui.main_window import MainWindow
    from ui.map_editor import VIEW_3D

    dist_dir = _real_dist_dir()
    if dist_dir is None:
        pytest.skip("Sibling ../mapire-asset-forge/dist not present")
    ctrl = _make_controller_with_terrain()
    win = MainWindow(ctrl, settings=None, game_dir=None)
    try:
        item = win._mprefab_service.load_bundle_item(dist_dir / "nf_crate_large_01.mprefab")
        defn = item.definition
        ctrl.register_mprefab_definition(defn)
        win._start_mprefab_placement(defn.asset_id)
        win._mprefab_prefetcher.wait_for_idle(5000)
        _app().processEvents()
        assert win._viewport_3d is None

        # Rotate yaw in 2D and place 1 crate while still in 2D
        win.map_editor._mprefab_placement.yaw_degrees = 30.0
        win.map_editor._press_prop_tool(Point2D(256.0, 128.0))
        assert len(ctrl.state.mprefab_instances) == 1

        # Switch to 3D: model stages from RAM cache BEFORE set_scene -> 0 fallback box, yaw 30° preserved!
        win._on_map_view_mode_changed(VIEW_3D)
        vp = win._viewport_3d
        assert vp is not None
        assert vp.canvas.has_cached_prop_model(defn.model_path, 0, scope=MPREFAB_GL_SCOPE)
        assert len(vp._mprefab_3d.placed_mdl_groups.get(defn.model_path, ())) == 1
        assert vp._mprefab_3d.fallback_mesh is None
        assert vp._mprefab_3d.is_placing
        assert vp._mprefab_3d.placement.yaw_degrees == pytest.approx(30.0)
    finally:
        win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
        win.close()
