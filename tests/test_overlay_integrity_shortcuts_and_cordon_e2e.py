"""Real End-to-End regression tests for overlay integrity, shortcuts, input drags, I/O, Cordon & mprefab lifecycle.

Exercises genuine Qt key clicks (``QTest.keyClick`` on ``MainWindow``), real UI spinner signals,
real modal discard guards, real Source VMF parsing/export, and real background worker shutdowns.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QFocusEvent, QMouseEvent, QShortcut
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox
from srctools import Keyvalues, Output, VMF, Vec

from core import (
    MprefabDefinition,
    MprefabVisBlocker,
    MprefabZone,
    ProjectState,
)
from core.mprefab import extract_vmf_mprefabs
from core.scene import (
    AddedEntity,
    EntityIoOverride,
    EntityOutputEntry,
    EntityOverride,
    OverlayHistory,
    VmfCordonBox,
    VmfOverlayDocument,
    build_vmf_io_graph,
    load_overlay_sidecar,
    parse_connection_spec,
    resolve_io_picked_target,
)
from core.scene import begin_gizmo_drag
from core.scene.vmf_mprefab import place_vmf_mprefab_in_overlay
from source.compiler.profiles import CompileProfile
from source.export_and_compile_service import ExportAndCompileService, VmfSceneCompilePrepRequest
from source.vmf_scene import export_vmf_with_overlay, load_vmf_scene
from source.vmf_scene._locale import c_numeric_locale
from ui.blender_prefabs_dialog import BlenderPrefabsDialog
from ui.main_window import MainWindow
from ui.map_overlay import VIEW_3D, VIEW_LAYOUT
from ui.mprefab_service import MprefabLibraryService
from ui.project_controller import ProjectController
from ui.studio_workspace_tabs import find_ambiguous_window_shortcuts
from ui.tools import EditorTool
from ui.vmf_io_editor import VmfIoEditorWidget


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def _wait_until(predicate, timeout_s: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout_s
    app = _app()
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.015)
    app.processEvents()
    return bool(predicate())


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_vmf(path: Path) -> VMF:
    text = path.read_text(encoding="utf-8", errors="replace")
    with c_numeric_locale():
        return VMF.parse(Keyvalues.parse(text, str(path)))


def _write_test_vmf(tmp_path: Path, name: str = "emp_e2e_scene") -> Path:
    """Write a compact valid Empires VMF with floor brush, prop_static, and mixed-case Targetname entity."""
    vmf = VMF()
    vmf.spawn["skyname"] = "sky_day01_01"
    floor = vmf.make_prism(Vec(-2048, -2048, -64), Vec(2048, 2048, 0), mat="NATURE/DIRTFLOOR006A")
    vmf.add_brush(floor.solid)

    prop = vmf.create_ent(
        classname="prop_static",
        origin="128 64 0",
        angles="0 0 0",
        model="models/props_c17/oildrum001.mdl",
        solid="6",
    )
    prop["targetname"] = "crate_a"

    unnamed_mixed = vmf.create_ent(
        classname="logic_relay",
        origin="256 128 32",
        angles="0 0 0",
    )
    unnamed_mixed["Targetname"] = ""

    out = tmp_path / f"{name}.vmf"
    with c_numeric_locale():
        out.write_text(vmf.export(), encoding="utf-8", newline="\n")
    return out


def _default_state() -> ProjectState:
    return ProjectState(map_name="emp_e2e_test", map_width_hu=8192.0, map_height_hu=8192.0, seed=42)


def _open_vmf_window(vmf_path: Path) -> MainWindow:
    _app()
    ctrl = ProjectController(_default_state())
    win = MainWindow(ctrl, settings=None, game_dir=None)
    win.resize(1280, 800)
    win.show()
    _app().processEvents()
    assert win.open_vmf_scene(vmf_path, use_disk_cache=False) is True
    win.wait_for_pending_io()
    _app().processEvents()
    assert win.session.is_vmf_overlay_mode and not win.io_busy
    return win


def _start_real_gizmo_drag(
    vp,
    oid: str,
    orig_origin: tuple[float, float, float],
    orig_angles: tuple[float, float, float],
    preview_origin: tuple[float, float, float],
) -> None:
    """Initiate a genuine GizmoDragSession on the 3D viewport and emit live preview update."""
    gizmo = vp.canvas._transform_gizmo_3d
    ray_o = (orig_origin[0], orig_origin[1] - 400.0, orig_origin[2] + 200.0)
    ray_d = (0.0, 0.8944, -0.4472)
    gizmo._drag_session = begin_gizmo_drag("move_x", ray_o, ray_d, orig_origin, orig_angles, 64.0)
    gizmo._drag_object_id = oid
    gizmo._drag_current_origin = preview_origin
    gizmo._drag_current_angles = orig_angles
    vp.canvas.vmf_entity_transform_preview.emit(oid, preview_origin, orig_angles, False)
    _app().processEvents()


def _make_mprefab_def(
    tmp_path: Path,
    asset_id: str,
    *,
    vis_max_x: float,
    zone_kind: str,
    bounds_max_x: float,
) -> MprefabDefinition:
    bundle = tmp_path / f"{asset_id}.mprefab"
    if not bundle.exists():
        bundle.write_bytes(b"MPREFAB-TEST")
    return MprefabDefinition(
        asset_id=asset_id,
        bundle_path=str(bundle),
        model_path=f"models/mapire_custom/{asset_id}/{asset_id}.mdl",
        bounds_min_hu=(-64.0, -64.0, 0.0),
        bounds_max_hu=(bounds_max_x, 64.0, 128.0),
        vis_blockers=(
            MprefabVisBlocker(
                name="vis_main",
                min_hu=(-32.0, -32.0, 0.0),
                max_hu=(vis_max_x, 32.0, 128.0),
                material="TOOLS/TOOLSNODRAW",
            ),
        ),
        zones=(
            MprefabZone(
                name="zone_main",
                zone_type=zone_kind,
                min_hu=(-48.0, -48.0, 0.0),
                max_hu=(vis_max_x, 48.0, 128.0),
            ),
        ),
    )


# ------------------------------------------------------------------ 1) OverlayHistory saved_rev & canonical ordering


def test_overlay_history_saved_rev_branch_truncation_and_canonical_ordering() -> None:
    """Save -> 2x Undo -> 2x new Edit must stay dirty (is_dirty == True); canonical ordering avoids diff noise."""
    base = VmfOverlayDocument(source_vmf="test.vmf", source_vmf_sha256="abc")
    hist = OverlayHistory(base)

    # Push 3 edits and save at depth 3
    d1 = base.with_entity_move(10, (10.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    d2 = d1.with_entity_move(10, (20.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    d3 = d2.with_entity_move(10, (30.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    hist.push(d1)
    hist.push(d2)
    hist.push(d3)
    hist.mark_saved()
    saved_rev = hist.saved_rev
    assert hist.is_dirty is False

    # 2x Undo -> depth 1 (dirty)
    assert hist.undo() == d2
    assert hist.undo() == d1
    assert hist.is_dirty is True

    # 2x new Edit back to depth 3 on a diverging branch -> MUST remain dirty!
    e2 = d1.with_entity_move(10, (25.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    e3 = e2.with_entity_move(10, (35.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    hist.push(e2)
    hist.push(e3)
    assert hist.undo_depth == 3
    assert hist.current_rev != saved_rev
    assert hist.is_dirty is True

    # Canonical ordering: different insertion orders produce identical immutable documents
    order_a = base.with_entity_move(20, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0)).with_entity_move(
        5, (4.0, 5.0, 6.0), (0.0, 0.0, 0.0)
    )
    order_b = base.with_entity_move(5, (4.0, 5.0, 6.0), (0.0, 0.0, 0.0)).with_entity_move(
        20, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0)
    )
    assert order_a == order_b
    assert order_a.entity_overrides == order_b.entity_overrides

    # Real cancel_preview restores exact baseline without pushing undo
    hist.mark_saved()
    prev_depth = hist.undo_depth
    hist.preview(
        e3.with_entity_move(10, (999.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        transaction_key="gizmo:10",
    )
    assert hist.has_active_preview is True
    assert hist.is_dirty is True
    restored = hist.cancel_preview()
    assert restored == e3
    assert hist.has_active_preview is False
    assert hist.undo_depth == prev_depth
    assert hist.is_dirty is False


# ------------------------------------------------------------------ 2) Real QTest.keyClick('H') & zero shortcut collisions


def test_e2e_h_shortcut_zero_ambiguity_and_real_keyclick_procedural_and_vmf(tmp_path: Path) -> None:
    """Real QTest.keyClick(win, Key_H) works unambiguously in both Procedural and VMF modes (0 activatedAmbiguously)."""
    vmf_path = _write_test_vmf(tmp_path)
    _app()
    ctrl = ProjectController(_default_state())
    win = MainWindow(ctrl, settings=None, game_dir=None)
    ambiguous: list[str] = []
    try:
        win.resize(1280, 800)
        win.show()
        _app().processEvents()

        # Spy on activatedAmbiguously for every QShortcut in the window
        for sc in win.findChildren(QShortcut):
            sc.activatedAmbiguously.connect(lambda s=sc: ambiguous.append(s.key().toString()))

        # Procedural mode: zero conflicts, H switches to Building Visualizer
        assert find_ambiguous_window_shortcuts(win) == []
        win.map_editor.set_tool(EditorTool.SELECT)
        win.map_editor.setFocus()
        _app().processEvents()
        QTest.keyClick(win, Qt.Key.Key_H)
        _app().processEvents()
        assert win.map_editor.current_tool is EditorTool.BUILDING_VISUALIZER
        assert ambiguous == []

        # VMF mode (+ instantiated 3D viewport): zero conflicts, H triggers Quick-Hide instead of Building Visualizer
        assert win.open_vmf_scene(vmf_path, use_disk_cache=False) is True
        win.wait_for_pending_io()
        _app().processEvents()
        assert win.session.is_vmf_overlay_mode and not win.io_busy
        win._ensure_viewport_3d()
        for sc in win.findChildren(QShortcut):
            sc.activatedAmbiguously.connect(lambda s=sc: ambiguous.append(s.key().toString()))
        _app().processEvents()
        assert find_ambiguous_window_shortcuts(win) == []

        be = win.scene_controller.vmf_backend
        assert be is not None
        prop_obj = next(o for o in be.objects.active_objects() if o.classname == "prop_static")
        win.map_editor.set_tool(EditorTool.SELECT)
        win._vmf_presenter.on_object_selected(prop_obj.object_id)
        win.map_editor.setFocus()
        _app().processEvents()

        QTest.keyClick(win, Qt.Key.Key_H)
        _app().processEvents()
        assert prop_obj.object_id in be.quick_hide_state.hidden_object_ids
        assert win.map_editor.current_tool is EditorTool.SELECT
        assert ambiguous == []

        # Alt+H unhides cleanly
        QTest.keyClick(win, Qt.Key.Key_H, Qt.KeyboardModifier.AltModifier)
        _app().processEvents()
        assert prop_obj.object_id not in be.quick_hide_state.hidden_object_ids
        assert ambiguous == []

        # Back to Procedural mode: H belongs to Building Visualizer again with zero conflicts
        assert win.close_vmf_scene(check_dirty=False) is True
        _app().processEvents()
        assert find_ambiguous_window_shortcuts(win) == []
        win.map_editor.set_tool(EditorTool.SELECT)
        win.map_editor.setFocus()
        _app().processEvents()
        QTest.keyClick(win, Qt.Key.Key_H)
        _app().processEvents()
        assert win.map_editor.current_tool is EditorTool.BUILDING_VISUALIZER
        assert ambiguous == []
    finally:
        win.close()
        _app().processEvents()


# ------------------------------------------------------------------ 3) Real Esc / focusOut / missing mouse button cancels drags


def test_e2e_escape_and_focus_out_cancel_3d_gizmo_and_2d_vmf_drag_zero_phantom_undo(tmp_path: Path) -> None:
    """Real QTest.keyClick(Esc), focusOutEvent, and NoButton mouseMove cancel 3D gizmo & 2D VMF drags cleanly."""
    vmf_path = _write_test_vmf(tmp_path)
    win = _open_vmf_window(vmf_path)
    try:
        be = win.scene_controller.vmf_backend
        assert be is not None
        prop_obj = next(o for o in be.objects.active_objects() if o.classname == "prop_static")
        oid = prop_obj.object_id
        orig_origin = prop_obj.origin

        # Part A: 3D Transform Gizmo drag + real QTest.keyClick(win, Key_Escape)
        win._on_map_view_mode_changed(VIEW_3D)
        _app().processEvents()
        vp = win._viewport_3d
        assert vp is not None
        win._vmf_presenter.on_object_selected(oid)
        _app().processEvents()

        gizmo = vp.canvas._transform_gizmo_3d
        preview_origin = (orig_origin[0] + 256.0, orig_origin[1], orig_origin[2])
        _start_real_gizmo_drag(vp, oid, orig_origin, prop_obj.angles, preview_origin)
        assert gizmo.is_dragging is True
        assert be.history.has_active_preview is True
        assert be.objects.get(oid).origin == preview_origin
        assert win.has_active_drag_gesture() is True

        # Real Escape key press on MainWindow must invoke cancel_preview() with ZERO phantom undo!
        QTest.keyClick(win, Qt.Key.Key_Escape)
        _app().processEvents()
        assert gizmo.is_dragging is False
        assert be.history.has_active_preview is False
        assert be.history.undo_depth == 0
        assert be.is_dirty is False
        assert be.objects.get(oid).origin == orig_origin

        # Part B: 2D VMF Entity Drag + Esc, focusOutEvent, and mouseMoveEvent(NoButton)
        win._on_map_view_mode_changed(VIEW_LAYOUT)
        _app().processEvents()
        ed = win.map_editor

        def _begin_2d_vmf_drag() -> None:
            ed._vmf_drag_object_id = oid
            ed.vmf_object_moved.emit(oid, orig_origin[0] + 192.0, orig_origin[1] + 64.0, False)
            _app().processEvents()
            assert ed.has_active_gesture() is True
            assert win.has_active_drag_gesture() is True
            assert be.history.has_active_preview is True

        # B1: Real Esc on MainWindow
        _begin_2d_vmf_drag()
        QTest.keyClick(win, Qt.Key.Key_Escape)
        _app().processEvents()
        assert ed._vmf_drag_object_id is None
        assert be.history.has_active_preview is False
        assert be.history.undo_depth == 0
        assert be.objects.get(oid).origin == orig_origin

        # B2: FocusOut cancels active 2D drag & restores baseline
        _begin_2d_vmf_drag()
        ed.focusOutEvent(QFocusEvent(QEvent.Type.FocusOut))
        _app().processEvents()
        assert ed._vmf_drag_object_id is None
        assert be.history.has_active_preview is False
        assert be.history.undo_depth == 0
        assert be.objects.get(oid).origin == orig_origin

        # B3: mouseMoveEvent without LeftButton held (e.g. after modal dialog) releases stuck drag
        _begin_2d_vmf_drag()
        ev = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(120.0, 120.0),
            QPointF(120.0, 120.0),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        ed.mouseMoveEvent(ev)
        _app().processEvents()
        assert ed._vmf_drag_object_id is None
        assert be.history.has_active_preview is False
        assert be.history.undo_depth == 0
        assert be.objects.get(oid).origin == orig_origin
    finally:
        win.close()
        _app().processEvents()


# ------------------------------------------------------------------ 4) Alt+1 / shortcuts blocked during drag + bookmarks outside Undo


def test_e2e_alt1_blocked_during_active_drag_and_camera_bookmarks_outside_undo(tmp_path: Path) -> None:
    """Real QTest.keyClick(Alt+1, Ctrl+Z, H) is blocked during active drags; Ctrl+1..9 bookmarks stay outside Undo."""
    vmf_path = _write_test_vmf(tmp_path)
    win = _open_vmf_window(vmf_path)
    try:
        be = win.scene_controller.vmf_backend
        assert be is not None
        prop_obj = next(o for o in be.objects.active_objects() if o.classname == "prop_static")
        oid = prop_obj.object_id
        orig_origin = prop_obj.origin

        win._on_map_view_mode_changed(VIEW_3D)
        _app().processEvents()
        vp = win._viewport_3d
        assert vp is not None

        # Make 1 real committed VMF edit -> undo_depth == 1
        moved_origin = (orig_origin[0] + 64.0, orig_origin[1], orig_origin[2])
        be.move_object(oid, origin=moved_origin, record_history=True)
        win._vmf_presenter.sync_views(refresh_panel=True)
        assert be.history.undo_depth == 1

        # Save Camera Bookmark #1 via real Ctrl+1 shortcut -> MUST NOT push Undo, MUST mark sidecar dirty!
        vp.camera.set_target(100.0, 200.0, 30.0)
        vp.camera.yaw_deg = 45.0
        vp.canvas.setFocus()
        _app().processEvents()
        QTest.keyClick(win, Qt.Key.Key_1, Qt.KeyboardModifier.ControlModifier)
        _app().processEvents()
        assert any(b.slot == 1 for b in be.camera_bookmarks)
        assert any(b.slot == 1 for b in be.overlay.camera_bookmarks)
        assert be.history.undo_depth == 1

        # Save sidecar -> clean; add bookmark #2 -> dirty again, undo_depth still 1
        sidecar_path = win.scene_controller.save_sidecar()
        assert be.is_dirty is False
        assert any(b.slot == 1 for b in load_overlay_sidecar(sidecar_path).camera_bookmarks)

        vp.camera.set_target(700.0, -300.0, 80.0)
        vp.camera.yaw_deg = 120.0
        QTest.keyClick(win, Qt.Key.Key_2, Qt.KeyboardModifier.ControlModifier)
        _app().processEvents()
        assert be.is_dirty is True
        assert be.history.undo_depth == 1

        # Ctrl+Z undoes the entity move, NEVER the camera bookmarks!
        win._undo()
        _app().processEvents()
        assert be.history.undo_depth == 0
        assert be.objects.get(oid).origin == orig_origin
        assert {b.slot for b in be.camera_bookmarks} == {1, 2}

        # Start active 3D gizmo drag at a distinct camera position
        win._vmf_presenter.on_object_selected(oid)
        vp.camera.set_target(900.0, 900.0, 150.0)
        vp.camera.yaw_deg = 210.0
        cam_before = (vp.camera.target_x, vp.camera.target_y, vp.camera.yaw_deg)

        gizmo = vp.canvas._transform_gizmo_3d
        preview_origin = (orig_origin[0] + 128.0, orig_origin[1], orig_origin[2])
        _start_real_gizmo_drag(vp, oid, orig_origin, prop_obj.angles, preview_origin)
        assert win.has_active_drag_gesture() is True

        # Real Alt+1, Ctrl+Z, H pressed on MainWindow during active drag MUST ALL BE BLOCKED!
        QTest.keyClick(win, Qt.Key.Key_1, Qt.KeyboardModifier.AltModifier)
        QTest.keyClick(win, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        QTest.keyClick(win, Qt.Key.Key_H)
        _app().processEvents()
        assert (vp.camera.target_x, vp.camera.target_y, vp.camera.yaw_deg) == cam_before
        assert gizmo.is_dragging is True
        assert be.history.has_active_preview is True
        assert oid not in be.quick_hide_state.hidden_object_ids

        # Escape still cancels the drag cleanly
        QTest.keyClick(win, Qt.Key.Key_Escape)
        _app().processEvents()
        assert gizmo.is_dragging is False
        assert be.history.has_active_preview is False
        assert be.objects.get(oid).origin == orig_origin
    finally:
        win.close()
        _app().processEvents()


# ------------------------------------------------------------------ 5) Real UI spinner signals for Face-UV live preview


def test_e2e_face_uv_spinner_live_preview_and_atomic_commit(tmp_path: Path) -> None:
    """Real QDoubleSpinBox valueChanged + editingFinished drive live Face-UV preview and 1-step atomic commit."""
    vmf_path = _write_test_vmf(tmp_path)
    win = _open_vmf_window(vmf_path)
    try:
        be = win.scene_controller.vmf_backend
        assert be is not None
        mesh = be.surface.triangle_mesh
        valid_sids = [int(s) for s in mesh.source_ids if int(s) > 0]
        assert valid_sids
        side_id = valid_sids[0]

        win._vmf_presenter._opt_presenter.on_face_picked_3d(side_id, 0.0, 0.0, 0.0, "brush")
        _app().processEvents()
        tab = win.vmf_inspector_panel.world_style_tab
        assert tab.uv_shift_u_spin.isEnabled() is True
        assert be.history.undo_depth == 0

        # Real spinner valueChanged signals -> live preview without AttributeError
        tab.uv_shift_u_spin.setValue(16.0)
        tab.uv_shift_u_spin.setValue(32.0)
        _app().processEvents()
        assert be.history.has_active_preview is True
        assert be.history.active_preview_key == f"face_uv:{side_id}"
        ov_live = next(o for o in be.overlay.face_material_overrides if o.side_id == side_id)
        assert ov_live.u_shift == pytest.approx(32.0)

        # Real spinner editingFinished -> commits preview atomically into 1 undo step
        tab.uv_shift_u_spin.editingFinished.emit()
        _app().processEvents()
        assert be.history.has_active_preview is False
        assert be.history.undo_depth == 1
        ov_committed = next(o for o in be.overlay.face_material_overrides if o.side_id == side_id)
        assert ov_committed.u_shift == pytest.approx(32.0)

        # Single Ctrl+Z reverts the entire UV edit
        win._undo()
        _app().processEvents()
        assert be.history.undo_depth == 0
        assert not any(o.side_id == side_id for o in be.overlay.face_material_overrides)
    finally:
        win.close()
        _app().processEvents()


# ------------------------------------------------------------------ 6) Unified dirty guard for [✕ Back to Project] & VMF Close


def test_e2e_vmf_close_dirty_guard_banner_menu_and_palette(tmp_path: Path, monkeypatch) -> None:
    """[✕ Back to Project], File menu, and Ctrl+K palette all guard unsaved VMF overlay changes."""
    vmf_path = _write_test_vmf(tmp_path)
    win = _open_vmf_window(vmf_path)
    try:
        be = win.scene_controller.vmf_backend
        assert be is not None
        prop_obj = next(o for o in be.objects.active_objects() if o.classname == "prop_static")
        be.move_object(prop_obj.object_id, origin=(256.0, 256.0, 0.0), record_history=True)
        win._vmf_presenter.sync_views(refresh_panel=True)
        assert win.session.is_vmf_overlay_dirty is True

        prompts: list[str] = []
        choice = [QMessageBox.StandardButton.Cancel]

        def _fake_warning(_parent, title, text, *_args, **_kwargs):
            prompts.append(f"{title}: {text}")
            return choice[0]

        monkeypatch.setattr(QMessageBox, "warning", _fake_warning)

        # 1) Banner [✕ Back to Project] -> Cancel keeps VMF open
        win.vmf_mode_banner.close_button.click()
        _app().processEvents()
        assert len(prompts) == 1
        assert win.session.is_vmf_overlay_mode is True

        # 2) Ctrl+K palette action:close_vmf_scene -> Cancel keeps VMF open
        matches = win.command_palette_controller.search("Close VMF Scene")
        close_match = next(m for m in matches if m.command.command_id == "action:close_vmf_scene")
        win.command_palette_controller.execute_match(close_match)
        _app().processEvents()
        assert len(prompts) == 2
        assert win.session.is_vmf_overlay_mode is True

        # 3) Banner [✕ Back to Project] -> Save writes sidecar and closes VMF cleanly
        choice[0] = QMessageBox.StandardButton.Save
        win.vmf_mode_banner.close_button.click()
        _app().processEvents()
        assert len(prompts) == 3
        assert win.session.is_vmf_overlay_mode is False
        sidecar = vmf_path.with_name(f"{vmf_path.stem}.mapire.json")
        assert sidecar.is_file()
    finally:
        win.close()
        _app().processEvents()


# ------------------------------------------------------------------ 7) Entity I/O comma/ESC rejection, params whitespace & targetname merge


def test_e2e_entity_io_comma_esc_rejection_params_whitespace_and_case_insensitive_targetname(
    tmp_path: Path,
) -> None:
    """Reject ',' and '\\x1b' in core + VmfIoEditorWidget, preserve params whitespace, merge targetname case-insensitively."""
    # Core validation rejects ',' and '\x1b' in target, input, params, and output
    for bad_kwargs in (
        {"output": "OnTrigger", "target": "door,1", "input_name": "Open"},
        {"output": "OnTrigger", "target": "door", "input_name": "Open,Now"},
        {"output": "OnTrigger", "target": "door", "input_name": "Display", "params": "hello, world"},
        {"output": "OnTrigger", "target": "door", "input_name": "Display", "params": "a\x1bb"},
        {"output": "On,Bad", "target": "door", "input_name": "Open"},
    ):
        with pytest.raises(ValueError):
            EntityOutputEntry(**bad_kwargs)
        with pytest.raises(ValueError):
            EntityIoOverride(hammer_id=1, op="add", **bad_kwargs)

    # Intentional leading/trailing whitespace in params preserved end-to-end
    spaced = EntityOutputEntry(
        output="OnStartTouch",
        target="hud_msg",
        input_name="SetText",
        params="  Sector Alpha Captured  ",
        delay=0.5,
        times=1,
    )
    assert spaced.params == "  Sector Alpha Captured  "
    parsed_back = parse_connection_spec(spaced.output, spaced.format_spec())
    assert parsed_back == spaced

    # Real VmfIoEditorWidget inline validation + whitespace preservation
    vmf_path = _write_test_vmf(tmp_path)
    be = load_vmf_scene(vmf_path, use_disk_cache=False)
    prop_obj = next(o for o in be.objects.active_objects() if o.classname == "prop_static")

    _app()
    editor = VmfIoEditorWidget()
    emitted: list[tuple[str, EntityOutputEntry]] = []
    editor.output_added.connect(lambda oid, ent: emitted.append((oid, ent)))
    try:
        graph = build_vmf_io_graph(be)
        editor.set_io_state(prop_obj, (), (), graph)
        editor.output_combo.setCurrentText("OnTrigger")
        editor.target_combo.setCurrentText("hud_msg")
        editor.input_combo.setCurrentText("SetText")

        # Comma in params -> inline validation visible, Add disabled, zero emission
        editor.params_edit.setText("bad,param")
        _app().processEvents()
        assert not editor.validation_label.isHidden()
        assert "," in editor.validation_label.text()
        assert editor.add_btn.isEnabled() is False
        editor._emit_add()
        assert emitted == []

        # ESC (\x1b) in target -> rejected too
        editor.params_edit.setText("ok")
        editor.target_combo.setCurrentText("bad\x1btarget")
        _app().processEvents()
        assert not editor.validation_label.isHidden()
        assert editor.add_btn.isEnabled() is False

        # Valid entry with intentional leading/trailing spaces -> preserved verbatim!
        editor.target_combo.setCurrentText("hud_msg")
        editor.params_edit.setText("  Hello Empires  ")
        _app().processEvents()
        assert editor.validation_label.isHidden()
        assert editor.add_btn.isEnabled() is True
        editor.add_btn.click()
        _app().processEvents()
        assert len(emitted) == 1
        assert emitted[0][1].params == "  Hello Empires  "
    finally:
        editor.close()

    # Auto-targetname merges case-insensitively on BOTH base entity ("Targetname": "") AND AddedEntity ("Targetname": "")
    relay_obj = next(o for o in be.objects.active_objects() if o.classname == "logic_relay")
    res_base, doc_base = resolve_io_picked_target(be, relay_obj.object_id, auto_assign_targetname=True)
    assert res_base is not None and res_base.auto_named is True and doc_base is not None
    be.apply_overlay(doc_base, record_history=True)
    updated_relay = be.objects.get(relay_obj.object_id)
    assert updated_relay is not None
    tn_keys_base = [(k, v) for k, v in updated_relay.kv if k.lower() == "targetname"]
    assert len(tn_keys_base) == 1
    assert tn_keys_base[0][1] == res_base.targetname

    added_ent = AddedEntity(
        entity_id="added_mixed_tn_01",
        classname="game_text",
        origin=(0.0, 0.0, 64.0),
        keyvalues=(("Targetname", ""), ("message", "  hi  ")),
        connections=(("OnUser1", spaced.format_spec()),),
    )
    be.apply_overlay(be.overlay.with_added_entity(added_ent), record_history=True)
    res_added, doc_added = resolve_io_picked_target(be, added_ent.entity_id, auto_assign_targetname=True)
    assert res_added is not None and res_added.auto_named is True and doc_added is not None
    be.apply_overlay(doc_added, record_history=True)
    updated_added_doc = next(a for a in be.overlay.added_entities if a.entity_id == added_ent.entity_id)
    tn_keys_added = [(k, v) for k, v in updated_added_doc.keyvalues if k.lower() == "targetname"]
    assert len(tn_keys_added) == 1
    assert tn_keys_added[0][1] == res_added.targetname

    # Export VMF and confirm spaced params survived onto the srctools Output verbatim
    out_vmf = tmp_path / "emp_io_export.vmf"
    export_vmf_with_overlay(vmf_path, be.overlay, output_vmf_path=out_vmf)
    exported = _parse_vmf(out_vmf)
    gt = next(e for e in exported.entities if str(e.get("classname", "")).lower() == "game_text")
    assert len(gt.outputs) == 1
    assert gt.outputs[0].params == "  Sector Alpha Captured  "


# ------------------------------------------------------------------ 8) Cordon leak sealing (exterior brush origin + edge func_instance + reject_leaks)


def test_e2e_cordon_seals_exterior_brush_origin_edge_func_instance_and_sets_reject_leaks(
    tmp_path: Path,
) -> None:
    """Cordon re-anchors exterior brush origins, excludes protruding func_instances, and enables reject_leaks=True."""
    inst_dir = tmp_path / "instances"
    inst_dir.mkdir(parents=True, exist_ok=True)

    # Sub-VMF 1: Wide bunker (X[-256..256], Y[-128..128], Z[0..192])
    wide_vmf = VMF()
    wide_vmf.add_brush(wide_vmf.make_prism(Vec(-256, -128, 0), Vec(256, 128, 192), mat="CONCRETE/CONCRETEWALL001A").solid)
    wide_path = inst_dir / "wide_bunker.vmf"
    with c_numeric_locale():
        wide_path.write_text(wide_vmf.export(), encoding="utf-8", newline="\n")

    # Sub-VMF 2: Small interior crate (X[-32..32], Y[-32..32], Z[0..64])
    small_vmf = VMF()
    small_vmf.add_brush(small_vmf.make_prism(Vec(-32, -32, 0), Vec(32, 32, 64), mat="CONCRETE/CONCRETEWALL001A").solid)
    small_path = inst_dir / "small_crate.vmf"
    with c_numeric_locale():
        small_path.write_text(small_vmf.export(), encoding="utf-8", newline="\n")

    # Main VMF containing both leak traps + one valid interior instance
    main_vmf = VMF()
    main_vmf.spawn["skyname"] = "sky_day01_01"
    main_vmf.add_brush(main_vmf.make_prism(Vec(-2048, -2048, -64), Vec(2048, 2048, 0), mat="NATURE/DIRTFLOOR006A").solid)

    # Trap 1: Brush entity intersecting cordon [-1024..1024] with EXPLICIT exterior origin (1150, 0, 64)!
    door = main_vmf.create_ent(classname="func_door", origin="1150 0 64", targetname="edge_door")
    door.solids.append(main_vmf.make_prism(Vec(400, -64, 0), Vec(1200, 64, 128), mat="CONCRETE/CONCRETEWALL001A").solid)

    # Trap 2a: Edge func_instance whose origin (900,0,64) is inside, but geometry reaches X=1156 (outside!)
    inst_edge_x = main_vmf.create_ent(classname="func_instance", origin="900 0 64", angles="0 0 0")
    inst_edge_x["file"] = "instances/wide_bunker.vmf"
    inst_edge_x["targetname"] = "protruding_x"

    # Trap 2b: Rotated edge func_instance (90 deg yaw -> local +X 256 extends along +Y to 1156 outside!)
    inst_edge_rot = main_vmf.create_ent(classname="func_instance", origin="0 900 64", angles="0 90 0")
    inst_edge_rot["file"] = "instances\\wide_bunker.vmf"
    inst_edge_rot["targetname"] = "protruding_rot_y"

    # Valid interior instance completely contained inside cordon -> MUST be kept!
    inst_inside = main_vmf.create_ent(classname="func_instance", origin="0 0 64", angles="0 0 0")
    inst_inside["file"] = "instances/small_crate.vmf"
    inst_inside["targetname"] = "inside_crate"

    vmf_path = tmp_path / "emp_cordon_leak_guards.vmf"
    with c_numeric_locale():
        vmf_path.write_text(main_vmf.export(), encoding="utf-8", newline="\n")

    cordon = VmfCordonBox(enabled=True, min_xyz=(-1024.0, -1024.0, -128.0), max_xyz=(1024.0, 1024.0, 768.0))
    ov = VmfOverlayDocument(source_vmf=vmf_path.name, source_vmf_sha256=_sha256(vmf_path), cordon=cordon)
    out_cordon = tmp_path / "emp_cordon_leak_guards_cordon.vmf"
    rep = export_vmf_with_overlay(vmf_path, ov, output_vmf_path=out_cordon, apply_cordon=True)
    assert rep.cordon_applied is True and rep.cordon_summary is not None
    assert rep.cordon_summary.excluded_instances == 2
    assert rep.cordon_summary.reanchored_brush_origins == 1

    parsed = _parse_vmf(out_cordon)
    doors = [e for e in parsed.entities if str(e.get("targetname", "")) == "edge_door"]
    assert len(doors) == 1
    door_orig = tuple(float(v) for v in str(doors[0]["origin"]).split())
    assert cordon.contains_point(door_orig, pad_hu=-4.0), f"Brush entity origin still leaks: {door_orig}"

    kept_instances = [str(e.get("targetname", "")) for e in parsed.entities if str(e.get("classname", "")).lower() == "func_instance"]
    assert kept_instances == ["inside_crate"]

    # FAST_REGION_CORDON compile preparation MUST set reject_leaks=True
    game_dir = tmp_path / "Empires" / "empires"
    (game_dir / "maps").mkdir(parents=True, exist_ok=True)
    (game_dir / "gameinfo.txt").write_text('"GameInfo" {}', encoding="utf-8")
    bin_dir = tmp_path / "Empires" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for exe in ("vbsp.exe", "vvis.exe", "vrad.exe"):
        (bin_dir / exe).write_bytes(b"MZ")

    svc = ExportAndCompileService()
    prep = svc.prepare_vmf_scene_compile(
        VmfSceneCompilePrepRequest(
            scene_name="emp_cordon_leak_guards",
            source_vmf_path=vmf_path,
            overlay=ov,
            compiler_executable=bin_dir / "vbsp.exe",
            game_dir=game_dir,
            compile_profile=CompileProfile.FAST_REGION_CORDON,
            staging_base_dir=tmp_path / "stage_cordon",
            host_platform="Windows",
        )
    )
    assert prep.success is True and prep.job is not None
    assert prep.job.vbsp_request.reject_leaks is True


# ------------------------------------------------------------------ 9) BlenderPrefabsDialog.done() cleanup & mprefab hot-reload outside Undo


def test_e2e_blender_prefabs_dialog_done_cleanup_and_mprefab_hot_reload_outside_undo(tmp_path: Path) -> None:
    """BlenderPrefabsDialog.done() cancels background builds cleanly; .mprefab hot-reload never reverts via Ctrl+Z."""
    _app()
    ctrl = ProjectController(_default_state())
    fake_blend = tmp_path / "nf_wall_test.blend"
    fake_blend.write_bytes(b"BLENDER")
    started_evt = threading.Event()
    release_evt = threading.Event()

    def _slow_runner(cmd, **kwargs):
        started_evt.set()
        release_evt.wait(timeout=2.0)
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    class _StubService(MprefabLibraryService):
        def compile_blend_to_mprefab(self, blend_path, *, output_path=None, asset_id=None, imported_defs=(), runner=None):
            if runner is not None:
                runner(["forge", "build"])
            from ui.mprefab_service import MprefabBuildOutcome, MprefabCatalogItem

            d = _make_mprefab_def(tmp_path, "nf_wall_test", vis_max_x=64.0, zone_kind="clip_all", bounds_max_x=96.0)
            return MprefabBuildOutcome(ok=True, item=MprefabCatalogItem(definition=d, bundle_path=Path(d.bundle_path)))

    dlg = BlenderPrefabsDialog(
        ctrl,
        service=_StubService(),
        subprocess_runner=_slow_runner,
        auto_scan=False,
    )
    reloaded: list[str] = []
    dlg.definition_reloaded.connect(reloaded.append)
    try:
        assert dlg.compile_blend_async(fake_blend, asset_id="nf_wall_test") is True
        assert started_evt.wait(timeout=2.0)
        # accept() triggers done() WITHOUT calling closeEvent() -> must cancel & shut down worker cleanly!
        release_evt.set()
        dlg.accept()
        _app().processEvents()
        assert dlg._closed is True
        assert dlg._build_runner.is_running is False
        assert reloaded == []
        assert ctrl.state.mprefab_definitions == ()
    finally:
        release_evt.set()
        dlg.shutdown()
        dlg.close()

    # VMF mode: hot-reloading a placed .mprefab must NOT push Undo, and Ctrl+Z must NEVER revert VIS/zones to stale v1!
    vmf_path = _write_test_vmf(tmp_path, "emp_mprefab_hotreload")
    win = _open_vmf_window(vmf_path)
    try:
        be = win.scene_controller.vmf_backend
        assert be is not None
        def_v1 = _make_mprefab_def(tmp_path, "nf_bunker_hr", vis_max_x=64.0, zone_kind="clip_all", bounds_max_x=128.0)
        def_v2 = _make_mprefab_def(tmp_path, "nf_bunker_hr", vis_max_x=256.0, zone_kind="no_build", bounds_max_x=320.0)

        # Step 1: Place v1 in VMF overlay (Undo depth = 1)
        doc_placed, placed = place_vmf_mprefab_in_overlay(be, def_v1, (0.0, 0.0, 0.0), ground_snap=False)
        assert len(placed) == 1
        be.apply_overlay(doc_placed, record_history=True)
        assert be.history.undo_depth == 1

        # Step 2: Move a prop_static (Undo depth = 2)
        prop_obj = next(o for o in be.objects.active_objects() if o.classname == "prop_static")
        orig_prop_origin = prop_obj.origin
        be.move_object(prop_obj.object_id, origin=(320.0, 128.0, 0.0), record_history=True)
        win._vmf_presenter.sync_views(refresh_panel=True)
        assert be.history.undo_depth == 2

        # Step 3: External hot-reload to v2 -> MUST NOT push Undo step, MUST update placed VIS/zones & mark dirty
        be.mark_sidecar_saved()
        assert be.is_dirty is False
        win._vmf_presenter.selection_presenter.on_mprefab_definition_reloaded(def_v2)
        _app().processEvents()
        assert be.history.undo_depth == 2
        assert be.is_dirty is True
        cur_mp = extract_vmf_mprefabs(be.overlay)[0]
        assert cur_mp.vis_blockers[0].max_hu[0] == pytest.approx(256.0)
        assert cur_mp.zones[0].zone_type == "no_build"

        # Step 4: Ctrl+Z undoes the prop move (Undo depth = 1), while .mprefab STILL keeps v2 VIS blockers & zones!
        win._undo()
        _app().processEvents()
        assert be.history.undo_depth == 1
        assert be.objects.get(prop_obj.object_id).origin == orig_prop_origin
        after_undo_mp = extract_vmf_mprefabs(be.overlay)[0]
        assert after_undo_mp.vis_blockers[0].max_hu[0] == pytest.approx(256.0)
        assert after_undo_mp.zones[0].zone_type == "no_build"
        assert after_undo_mp.bounds_max_hu[0] == pytest.approx(320.0)
    finally:
        win.close()
        _app().processEvents()
