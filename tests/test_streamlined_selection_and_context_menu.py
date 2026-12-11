"""Etappe 2 regression tests: jump-free bottom bar, context menu, Alt-erase, unified selection, marquee, clipboard, Shift+Drag clone, VMF toolbars, Sym coupling, 2D/Topo/3D switch, and 3D fly-wheel speed."""

from __future__ import annotations

from pathlib import Path
import textwrap

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication
import pytest

from core import Point2D, StructureKind, SymmetryMode
from core.mprefab import VmfMprefabInstance, extract_vmf_mprefabs, upsert_vmf_mprefab
from core.scene import (
    DEFAULT_OVERLAY_ROUTE_MATERIALS,
    VmfMirrorAxis,
    VmfSelectionRef,
    extract_vmf_instances,
    extract_vmf_structures,
    hit_test_vmf_non_entity_2d,
    hit_test_vmf_non_entity_3d,
    mirror_selection_in_overlay,
    move_vmf_selection_ref,
    project_vmf_objects_in_screen_rect_3d,
)
from ui.camera_3d import FLY_SPEED_MULT_MAX, FLY_SPEED_MULT_MIN, OrbitFlyCamera
from ui.main_window import MainWindow
from ui.map_overlay import VIEW_3D, VIEW_LAYOUT, VIEW_TERRAIN, VIEW_TOPO
from ui.project_controller import ProjectController, new_project_state
from ui.studio_clipboard import (
    clone_procedural_selection_to,
    clone_procedural_selections_to,
    copy_procedural_selection,
    paste_procedural_clipboard_at,
)
from ui.tools import EditorTool, Selection
from ui.viewport_context_menu import (
    RIGHT_CLICK_MAX_DRAG_PX,
    RightClickGestureTracker,
    ViewportContextMenuCallbacks,
    ViewportContextMenuTarget,
    build_viewport_context_menu,
    reset_viewport_input_states,
)
from ui.vmf_viewport_3d_controller import (
    VmfSelection3DBridge,
    handle_canvas_wheel_3d,
    handle_vmf_canvas_release_3d,
    reset_canvas_input_state_3d,
)


def _qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def _write_etappe2_vmf(path: Path) -> Path:
    """Compact valid VMF with a 2048x2048 floor brush at Z=64 and two editable props."""
    text = textwrap.dedent(
        """\
        versioninfo
        {
        \t"editorversion" "400"
        \t"editorbuild" "8000"
        \t"mapversion" "1"
        \t"formatversion" "100"
        \t"prefab" "0"
        }
        world
        {
        \t"id" "1"
        \t"mapversion" "1"
        \t"classname" "worldspawn"
        \t"skyname" "sky_day01_01"
        \tsolid
        \t{
        \t\t"id" "2"
        \t\tside
        \t\t{
        \t\t\t"id" "1"
        \t\t\t"plane" "(-1024 1024 64) (1024 1024 64) (1024 -1024 64)"
        \t\t\t"material" "NATURE/GRASSFLOOR002A"
        \t\t\t"uaxis" "[1 0 0 0] 0.25"
        \t\t\t"vaxis" "[0 -1 0 0] 0.25"
        \t\t\t"rotation" "0"
        \t\t\t"lightmapscale" "16"
        \t\t\t"smoothing_groups" "0"
        \t\t}
        \t\tside
        \t\t{
        \t\t\t"id" "2"
        \t\t\t"plane" "(-1024 -1024 -64) (1024 -1024 -64) (1024 1024 -64)"
        \t\t\t"material" "TOOLS/TOOLSNODRAW"
        \t\t\t"uaxis" "[1 0 0 0] 0.25"
        \t\t\t"vaxis" "[0 -1 0 0] 0.25"
        \t\t\t"rotation" "0"
        \t\t\t"lightmapscale" "16"
        \t\t\t"smoothing_groups" "0"
        \t\t}
        \t\tside
        \t\t{
        \t\t\t"id" "3"
        \t\t\t"plane" "(-1024 1024 64) (-1024 -1024 64) (-1024 -1024 -64)"
        \t\t\t"material" "TOOLS/TOOLSNODRAW"
        \t\t\t"uaxis" "[0 1 0 0] 0.25"
        \t\t\t"vaxis" "[0 0 -1 0] 0.25"
        \t\t\t"rotation" "0"
        \t\t\t"lightmapscale" "16"
        \t\t\t"smoothing_groups" "0"
        \t\t}
        \t\tside
        \t\t{
        \t\t\t"id" "4"
        \t\t\t"plane" "(1024 1024 -64) (1024 -1024 -64) (1024 -1024 64)"
        \t\t\t"material" "TOOLS/TOOLSNODRAW"
        \t\t\t"uaxis" "[0 1 0 0] 0.25"
        \t\t\t"vaxis" "[0 0 -1 0] 0.25"
        \t\t\t"rotation" "0"
        \t\t\t"lightmapscale" "16"
        \t\t\t"smoothing_groups" "0"
        \t\t}
        \t\tside
        \t\t{
        \t\t\t"id" "5"
        \t\t\t"plane" "(1024 1024 64) (-1024 1024 64) (-1024 1024 -64)"
        \t\t\t"material" "TOOLS/TOOLSNODRAW"
        \t\t\t"uaxis" "[1 0 0 0] 0.25"
        \t\t\t"vaxis" "[0 0 -1 0] 0.25"
        \t\t\t"rotation" "0"
        \t\t\t"lightmapscale" "16"
        \t\t\t"smoothing_groups" "0"
        \t\t}
        \t\tside
        \t\t{
        \t\t\t"id" "6"
        \t\t\t"plane" "(1024 -1024 -64) (-1024 -1024 -64) (-1024 -1024 64)"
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
        \t"id" "10"
        \t"classname" "prop_static"
        \t"model" "models/props_foliage/tree_pine04.mdl"
        \t"origin" "-256 128 64"
        \t"angles" "0 45 0"
        }
        entity
        {
        \t"id" "11"
        \t"classname" "prop_static"
        \t"model" "models/props_foliage/tree_pine04.mdl"
        \t"origin" "256 -128 64"
        \t"angles" "0 180 0"
        }
        entity
        {
        \t"id" "12"
        \t"classname" "emp_info_params"
        \t"origin" "0 0 128"
        \t"be_tickets" "400"
        \t"nf_tickets" "400"
        }
        """
    )
    vmf_path = path / "etappe2_test.vmf"
    vmf_path.write_text(text, encoding="utf-8")
    return vmf_path


def _open_vmf_window(tmp_path: Path) -> MainWindow:
    app = _qapp()
    vmf_path = _write_etappe2_vmf(tmp_path)
    win = MainWindow(ProjectController(new_project_state()), game_dir=None)
    win.resize(1360, 860)
    win.show()
    app.processEvents()
    assert win._vmf_presenter.open_vmf_scene(vmf_path, use_disk_cache=False) is True
    win._vmf_presenter.wait_for_io()
    app.processEvents()
    return win


# ------------------------------------------------------------------ 1. Right-Click Gesture & Context Menu


def test_right_click_gesture_threshold_and_context_menu_actions() -> None:
    """Short right-click (< 4 px) triggers menu; drag (>= 4 px) does not; Reset VMF only on overridden base."""
    _qapp()
    tracker = RightClickGestureTracker()
    tracker.begin(100.0, 200.0)
    tracker.move(102.0, 201.5)  # 2.5 px < 4 px
    assert tracker.finish(102.0, 201.5) is True

    tracker.begin(100.0, 200.0)
    tracker.move(100.0 + RIGHT_CLICK_MAX_DRAG_PX + 2.0, 200.0)
    assert tracker.finish(100.0, 200.0) is False  # dragged beyond threshold even if returned

    # Overridden base entity shows BOTH 'Reset to Original VMF' and 'Delete (Del)' separately
    menu_ov = build_viewport_context_menu(
        None,
        ViewportContextMenuTarget(
            is_vmf_mode=True,
            has_selection=True,
            selection_count=1,
            selection_label="prop_static",
            can_duplicate=True,
            can_copy=True,
            can_mirror=True,
            can_select_same_model=True,
            can_select_same_class=True,
            can_snap_to_ground=True,
            can_hide=True,
            can_reset_to_original_vmf=True,
            can_delete=True,
        ),
        ViewportContextMenuCallbacks(
            on_duplicate=lambda: None,
            on_copy=lambda: None,
            on_mirror=lambda: None,
            on_select_same_model=lambda: None,
            on_select_same_class=lambda: None,
            on_snap_to_ground=lambda: None,
            on_hide=lambda: None,
            on_reset_to_original_vmf=lambda: None,
            on_delete=lambda: None,
        ),
    )
    labels_ov = [a.text() for a in menu_ov.actions() if not a.isSeparator()]
    assert any("Reset to Original VMF" in t for t in labels_ov)
    assert any("Delete" in t for t in labels_ov)

    # Non-overridden / added entity must NOT show 'Reset to Original VMF'
    menu_added = build_viewport_context_menu(
        None,
        ViewportContextMenuTarget(
            is_vmf_mode=True,
            has_selection=True,
            selection_count=1,
            selection_label="added_prop",
            can_duplicate=True,
            can_copy=True,
            can_reset_to_original_vmf=False,
            can_delete=True,
        ),
        ViewportContextMenuCallbacks(on_duplicate=lambda: None, on_copy=lambda: None, on_delete=lambda: None),
    )
    labels_added = [a.text() for a in menu_added.actions() if not a.isSeparator()]
    assert not any("Reset to Original VMF" in t for t in labels_added)
    assert any("Delete" in t for t in labels_added)

    # Empty ground menu offers Paste Here, Spawn & Test Here (F5), and Bookmark Camera
    menu_empty = build_viewport_context_menu(
        None,
        ViewportContextMenuTarget(
            is_vmf_mode=True,
            has_selection=False,
            can_paste=True,
            can_spawn_test_here=True,
            can_bookmark_camera=True,
            world_pos=(100.0, 200.0, 64.0),
        ),
        ViewportContextMenuCallbacks(
            on_paste_here=lambda: None,
            on_spawn_test_here=lambda: None,
            on_bookmark_camera=lambda: None,
        ),
    )
    labels_empty = [a.text() for a in menu_empty.actions() if not a.isSeparator()]
    assert any("Paste Here" in t for t in labels_empty)
    assert any("Spawn & Test Here" in t for t in labels_empty)
    assert any("Bookmark Camera" in t for t in labels_empty)


# ------------------------------------------------------------------ 2. Jump-Free Docked Bottom Bar


def test_bottom_tool_options_bar_zero_px_jump_and_no_delete_button(tmp_path: Path) -> None:
    """MapToolOptionsBar stays permanently docked at constant height (0 px jump) with no Delete button."""
    app = _qapp()
    win = _open_vmf_window(tmp_path)
    try:
        bar = win.map_editor.tool_options_bar
        assert not hasattr(bar, "delete_selection_button")
        assert not hasattr(bar.selection_bar, "delete_selection_button")

        heights: list[int] = []
        for tool in (EditorTool.SELECT, EditorTool.PROP, EditorTool.STRUCTURE, EditorTool.MAIN_ROUTE, EditorTool.SCULPT, EditorTool.SELECT):
            win.map_editor.set_tool(tool)
            app.processEvents()
            assert bar.isVisible()
            heights.append(bar.height())
        # Selecting and deselecting a VMF entity must not change bar height either
        be = win.scene_controller.vmf_backend
        assert be is not None
        first_prop = next(o for o in be.objects.active_objects() if o.classname == "prop_static")
        win._vmf_presenter.on_object_selected(first_prop.object_id)
        app.processEvents()
        heights.append(bar.height())
        win._vmf_presenter.on_object_selected(None)
        app.processEvents()
        heights.append(bar.height())

        assert len(set(heights)) == 1, f"Bottom bar height jumped across transitions: {heights}"
    finally:
        win.close()


# ------------------------------------------------------------------ 3. Unified VMF Selection, Move & Del/Backspace


def test_unified_vmf_selection_pick_move_and_delete_all_types(tmp_path: Path) -> None:
    """All 7 VMF object types (entity, block_volume, overlay_route, procedural_zone, structure, instance, mprefab) are pickable, movable & Del-deletable in 1 Undo."""
    app = _qapp()
    win = _open_vmf_window(tmp_path)
    try:
        be = win.scene_controller.vmf_backend
        assert be is not None
        vmf = win._workspace.vmf_editing
        sel_svc = vmf.selection

        # Seed one of every non-entity VMF overlay object type
        vol = vmf.add_block_volume_box(-600.0, -600.0, -400.0, -400.0, full_height=True)
        assert vol is not None
        rt = vmf.add_overlay_route(((400.0, 400.0), (700.0, 400.0)), width_hu=256.0)
        assert rt is not None
        pz_res = vmf.create_procedural_zone(
            ((-700.0, 400.0), (-500.0, 400.0), (-500.0, 600.0), (-700.0, 600.0)),
            preset_id="forest",
            seed=42,
        )
        assert pz_res is not None
        pz = pz_res[0]
        st = vmf.workflow.place_structure("bunker", 0.0, 400.0, yaw_degrees=0.0)
        assert st is not None
        inst = vmf.workflow.place_instance("instances/test_box.vmf", 0.0, -400.0)
        assert inst is not None
        mp = VmfMprefabInstance(
            instance_id="mprefab_001",
            asset_id="test_wall_01",
            bundle_path="dist/test_wall_01.mprefab",
            model_path="models/props_mapire/test_wall_01.mdl",
            origin=(500.0, -400.0, 64.0),
        )
        be.apply_overlay(upsert_vmf_mprefab(be.overlay, mp), record_history=True)
        win._vmf_presenter.sync_views(refresh_panel=True)

        # 2D & 3D unified picking hits every non-entity type
        assert hit_test_vmf_non_entity_2d(be.overlay, 0.0, 400.0) == VmfSelectionRef("structure", st.structure_id)
        assert hit_test_vmf_non_entity_2d(be.overlay, 0.0, -400.0) == VmfSelectionRef("instance", inst.instance_id)
        assert hit_test_vmf_non_entity_2d(be.overlay, 500.0, -400.0) == VmfSelectionRef("mprefab", mp.instance_id)
        assert hit_test_vmf_non_entity_2d(be.overlay, 550.0, 400.0) == VmfSelectionRef("overlay_route", rt.route_id)
        assert hit_test_vmf_non_entity_2d(be.overlay, -500.0, -500.0) == VmfSelectionRef("block_volume", vol.volume_id)
        assert hit_test_vmf_non_entity_2d(be.overlay, -600.0, 500.0) == VmfSelectionRef("procedural_zone", pz.zone_id)

        assert hit_test_vmf_non_entity_3d(be.overlay, (0.0, 400.0, 500.0), (0.0, 0.0, -1.0)) == VmfSelectionRef("structure", st.structure_id)
        assert hit_test_vmf_non_entity_3d(be.overlay, (500.0, -400.0, 500.0), (0.0, 0.0, -1.0)) == VmfSelectionRef("mprefab", mp.instance_id)

        # Move structure and undo cleanly
        assert move_vmf_selection_ref(be, VmfSelectionRef("structure", st.structure_id), (128.0, 512.0, 64.0))
        moved_st = next(s for s in extract_vmf_structures(be.overlay) if s.structure_id == st.structure_id)
        assert abs(moved_st.origin[0] - 128.0) < 1.0
        assert be.undo() is True
        reverted_st = next(s for s in extract_vmf_structures(be.overlay) if s.structure_id == st.structure_id)
        assert abs(reverted_st.origin[0] - 0.0) < 1.0

        # Delete every non-entity type via unified active selection + Del key (each in 1 Undo)
        for ref, check_absent in (
            (VmfSelectionRef("structure", st.structure_id), lambda: not extract_vmf_structures(be.overlay)),
            (VmfSelectionRef("instance", inst.instance_id), lambda: not extract_vmf_instances(be.overlay)),
            (VmfSelectionRef("mprefab", mp.instance_id), lambda: not extract_vmf_mprefabs(be.overlay)),
            (VmfSelectionRef("block_volume", vol.volume_id), lambda: not be.overlay.block_volumes()),
            (VmfSelectionRef("overlay_route", rt.route_id), lambda: not be.overlay.routes),
            (VmfSelectionRef("procedural_zone", pz.zone_id), lambda: not be.overlay.procedural_zones),
        ):
            win._vmf_presenter.selection_presenter.on_vmf_ref_selected(ref.kind, ref.item_id)
            assert sel_svc.active_selection_ref == ref
            ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier)
            win.map_editor.keyPressEvent(ev)
            app.processEvents()
            assert check_absent(), f"Del failed to delete unified ref {ref}"
            assert win._workspace.undo() is True
            assert not check_absent(), f"Undo failed to restore {ref}"
    finally:
        win.close()


# ------------------------------------------------------------------ 4. 3D Marquee Box-Select (Ctrl + Drag)


def test_3d_marquee_projection_selects_objects_inside_screen_rect(tmp_path: Path) -> None:
    """project_vmf_objects_in_screen_rect_3d selects only projected VMF entities inside screen rectangle."""
    win = _open_vmf_window(tmp_path)
    try:
        be = win.scene_controller.vmf_backend
        assert be is not None
        cam = OrbitFlyCamera(target_x=0.0, target_y=0.0, target_z=64.0, yaw_deg=0.0, pitch_deg=60.0, distance_hu=2400.0)
        w, h = 800.0, 600.0
        mvp = cam.mvp_matrix(w / h).astype(np.float64)

        # Full viewport rect must capture both prop_static entities (-256, 128) and (256, -128)
        all_hits = project_vmf_objects_in_screen_rect_3d(be, mvp, 1.0, w, h, (0.0, 0.0, w, h))
        assert len(all_hits) >= 2

        # Left half of screen (0..390) captures the -X prop (-256, 128) and excludes the +X prop (256, -128)
        left_hits = project_vmf_objects_in_screen_rect_3d(be, mvp, 1.0, w, h, (0.0, 0.0, 390.0, h))
        objs_left = [be.objects.get(oid) for oid in left_hits]
        assert any(o is not None and o.origin[0] < 0.0 for o in objs_left)
        assert not any(o is not None and o.origin[0] > 100.0 for o in objs_left)
    finally:
        win.close()


# ------------------------------------------------------------------ 5. Ctrl+C / Ctrl+V at Cursor & Shift+Drag Clone


def test_procedural_clipboard_cursor_paste_and_shift_drag_clone_one_undo() -> None:
    """Procedural Ctrl+C/V pastes at exact cursor coordinates and Shift+Drag clones, both in 1 Undo step."""
    ctrl = ProjectController(new_project_state())
    p = ctrl.add_manual_prop("tree", -400.0, -400.0, yaw_degrees=35.0)
    st = ctrl.add_structure(StructureKind.BUNKER, -200.0, -400.0, yaw_degrees=90.0)

    snap = copy_procedural_selection(ctrl, (Selection.prop(p.prop_id), Selection.structure(st.structure_id)))
    assert snap is not None and snap.total_count == 2

    pasted = paste_procedural_clipboard_at(ctrl, snap, Point2D(1200.0, 800.0))
    assert len(pasted) == 2
    assert len(ctrl.state.manual_props) == 2
    assert len(ctrl.state.structures) == 2

    new_p = ctrl.prop(pasted[0].object_id)
    new_s = next(s for s in ctrl.state.structures if s.structure_id == pasted[1].object_id)
    # Relative spacing (-100, +100 around centroid) preserved centered at (1200, 800)
    assert abs(0.5 * (new_p.x + new_s.x) - 1200.0) < 1.0
    assert abs(0.5 * (new_p.y + new_s.y) - 800.0) < 1.0

    # Single atomic Undo reverts BOTH pasted items together
    ctrl.undo()
    assert len(ctrl.state.manual_props) == 1
    assert len(ctrl.state.structures) == 1

    # Shift+Drag clone helper clones 1 item to drop point in 1 Undo
    cloned = clone_procedural_selection_to(ctrl, Selection.prop(p.prop_id), Point2D(600.0, -600.0))
    assert cloned is not None
    cp = ctrl.prop(cloned.object_id)
    assert abs(cp.x - 600.0) < 1.0 and abs(cp.y - (-600.0)) < 1.0
    ctrl.undo()
    assert len(ctrl.state.manual_props) == 1


def test_vmf_clipboard_cursor_paste_and_shift_drag_clone_one_undo(tmp_path: Path) -> None:
    """VMF Ctrl+C / Ctrl+V pastes at exact cursor coordinates and Shift+Drag clones in 1 Undo step."""
    app = _qapp()
    win = _open_vmf_window(tmp_path)
    try:
        be = win.scene_controller.vmf_backend
        assert be is not None
        first_prop = next(o for o in be.objects.active_objects() if o.classname == "prop_static")
        win._vmf_presenter.on_object_selected(first_prop.object_id)
        app.processEvents()

        assert win.copy_selection(from_shortcut=False) is True
        assert win.has_clipboard_items() is True
        before_added = len(be.overlay.added_entities)
        before_undo = be.history.undo_depth

        assert win.paste_clipboard_at((512.0, 256.0, 64.0)) is True
        app.processEvents()
        assert len(be.overlay.added_entities) == before_added + 1
        assert be.history.undo_depth == before_undo + 1
        pasted_ent = be.overlay.added_entities[-1]
        assert abs(pasted_ent.origin[0] - 512.0) < 1.0
        assert abs(pasted_ent.origin[1] - 256.0) < 1.0
        assert abs(pasted_ent.origin[2] - 64.0) < 1.0

        # Single Undo reverts paste cleanly
        assert win._workspace.undo() is True
        assert len(be.overlay.added_entities) == before_added

        # Shift+Drag clone in 2D/3D presenter clones entity to exact point in 1 Undo
        before_undo2 = be.history.undo_depth
        win._vmf_presenter.selection_presenter.on_vmf_ref_cloned_2d("entity", first_prop.object_id, -128.0, 384.0)
        app.processEvents()
        assert len(be.overlay.added_entities) == before_added + 1
        assert be.history.undo_depth == before_undo2 + 1
        cloned_ent = be.overlay.added_entities[-1]
        assert abs(cloned_ent.origin[0] - (-128.0)) < 1.0
        assert abs(cloned_ent.origin[1] - 384.0) < 1.0
    finally:
        win.close()


# ------------------------------------------------------------------ 6. Unlocked VMF Tool Options Parity


def test_vmf_tool_options_parity_props_spray_structures_routes_and_select_scrub(tmp_path: Path) -> None:
    """Unlocked VMF bottom strip supports Prop Spray (1 Undo), Structure/func_instance without dialog, Route options, and live Select Yaw/Z scrub."""
    app = _qapp()
    win = _open_vmf_window(tmp_path)
    try:
        be = win.scene_controller.vmf_backend
        assert be is not None
        bar = win.map_editor.tool_options_bar
        strip = bar.vmf_options_strip

        # 1) Props (O): Spray cluster places 5 props in 1 atomic Undo step
        win.map_editor.set_tool(EditorTool.PROP)
        app.processEvents()
        assert not strip.isHidden()
        assert not strip.props_container.isHidden()
        assert strip.prop_entry_combo.count() > 0
        strip.set_prop_mode("spray")
        strip.spray_count_slider.setValue(5)
        before_ents = len(be.overlay.added_entities)
        before_undo = be.history.undo_depth
        win._vmf_presenter.on_place_2d(0.0, 0.0)
        app.processEvents()
        assert len(be.overlay.added_entities) == before_ents + 5
        assert be.history.undo_depth == before_undo + 1
        assert win._workspace.undo() is True
        assert len(be.overlay.added_entities) == before_ents

        # 2) Structures (U): Direct func_detail & func_instance placement from bottom strip (no dialog!)
        win.map_editor.set_tool(EditorTool.STRUCTURE)
        app.processEvents()
        assert not strip.structure_container.isHidden()
        strip.set_structure_mode("structure")
        strip.structure_length_slider.setValue(8)  # 512 HU
        win.map_editor.vmf_structure_requested.emit("bunker", 128.0, 128.0, 45.0)
        app.processEvents()
        structs = extract_vmf_structures(be.overlay)
        assert len(structs) == 1
        assert structs[0].length_hu == pytest.approx(512.0)

        strip.set_structure_mode("instance")
        strip.instance_file_edit.setText("instances/bunker_tower.vmf")
        win.map_editor.vmf_structure_requested.emit("bunker", -128.0, 128.0, 90.0)
        app.processEvents()
        insts = extract_vmf_instances(be.overlay)
        assert len(insts) == 1
        assert insts[0].file == "instances/bunker_tower.vmf"

        # 3) Routes (M/S): Material, width, Decal, Blend Alpha flow straight into created VmfOverlayRoute
        win.map_editor.set_tool(EditorTool.MAIN_ROUTE)
        app.processEvents()
        assert not strip.route_container.isHidden()
        strip.route_material_combo.setCurrentIndex(2)
        strip.route_width_slider.setValue(12)  # 384 HU
        strip.route_decal_button.setChecked(True)
        strip.route_alpha_button.setChecked(False)
        win.map_editor.vmf_route_finished.emit(((-300.0, 0.0), (300.0, 0.0)))
        app.processEvents()
        assert len(be.overlay.routes) == 1
        rt = be.overlay.routes[0]
        assert rt.width_hu == pytest.approx(384.0)
        assert rt.overlay_material == DEFAULT_OVERLAY_ROUTE_MATERIALS[2]
        assert rt.add_decal is True
        assert rt.paint_blend_alpha is False

        # 4) Select (V): Inline Yaw/Z ScrubSliders live-preview while scrubbing & commit 1 Undo on release
        win.map_editor.set_tool(EditorTool.SELECT)
        first_prop = next(o for o in be.objects.active_objects() if o.classname == "prop_static")
        win._vmf_presenter.on_object_selected(first_prop.object_id)
        app.processEvents()
        assert not strip.select_transform_container.isHidden()
        undo_before_scrub = be.history.undo_depth
        strip.sel_yaw_slider.setSliderDown(True)
        strip.sel_yaw_slider.setValue(135)
        strip.sel_yaw_slider.setValue(210)
        app.processEvents()
        assert be.history.has_active_preview is True
        assert be.history.undo_depth == undo_before_scrub + 1  # coalesced into 1 preview step!
        strip.sel_yaw_slider.setSliderDown(False)
        strip.sel_yaw_slider.sliderReleased.emit()
        app.processEvents()
        assert be.history.has_active_preview is False
        assert be.history.undo_depth == undo_before_scrub + 1  # committed as 1 atomic Undo step!
        updated = be.objects.get(first_prop.object_id)
        assert updated is not None and updated.angles[1] == pytest.approx(210.0)
        assert win._workspace.undo() is True
        reverted = be.objects.get(first_prop.object_id)
        assert reverted is not None and reverted.angles[1] == pytest.approx(45.0)
    finally:
        win.close()


# ------------------------------------------------------------------ 7. VMF Sym Header Coupling & 2D | Topo | 3D Switch


def test_vmf_header_sym_coupling_and_2d_topo_3d_view_switch(tmp_path: Path) -> None:
    """Top Sym button couples directly to VmfMirrorAxis & mirror_selection; MapViewSwitch shows '2D | Topo | 3D' in VMF mode."""
    app = _qapp()
    win = _open_vmf_window(tmp_path)
    try:
        # Top MapViewSwitch in VMF mode shows strictly '2D | Topo | 3D'
        vs = win.map_editor.view_switch
        assert vs.buttons[VIEW_LAYOUT].isHidden()
        assert not vs.buttons[VIEW_TERRAIN].isHidden()
        assert vs.buttons[VIEW_TERRAIN].text() == "2D"
        assert vs.buttons[VIEW_TOPO].text() == "Topo"
        assert vs.buttons[VIEW_3D].text() == "3D"

        # Header Sym button updates VmfMirrorAxis directly
        win._on_2d_symmetry_changed(SymmetryMode.MIRROR_X)
        app.processEvents()
        axis = win._workspace.vmf_editing.empires.mirror_axis
        assert axis.enabled is True
        assert axis.mode == "mirror_x"

        # Bottom-bar Mirror button invokes mirror_selection_in_overlay in 1 Undo
        be = win.scene_controller.vmf_backend
        assert be is not None
        first_prop = next(o for o in be.objects.active_objects() if o.classname == "prop_static")
        win._vmf_presenter.on_object_selected(first_prop.object_id)
        app.processEvents()
        assert not win.map_editor.tool_options_bar.selection_bar.mirror_button.isHidden()
        before_added = len(be.overlay.added_entities)
        win.map_editor._mirror_selection()
        app.processEvents()
        assert len(be.overlay.added_entities) == before_added + 1

        # Turning Sym OFF disables VmfMirrorAxis
        win._on_2d_symmetry_changed(SymmetryMode.OFF)
        assert win._workspace.vmf_editing.empires.mirror_axis.enabled is False

        # Exiting VMF mode restores 'Layout | Terrain | Topo | 3D'
        win._vmf_presenter.close_vmf_scene()
        app.processEvents()
        assert not vs.buttons[VIEW_LAYOUT].isHidden()
        assert vs.buttons[VIEW_TERRAIN].text() == "Terrain"
    finally:
        win.close()


# ------------------------------------------------------------------ 8. Alt + Left-Click Quick-Erase


def test_alt_left_click_quick_erase_procedural_and_vmf(tmp_path: Path) -> None:
    """Alt+Left-Click erases hit structures/props in 2D without switching to Select/Delete."""
    app = _qapp()
    win = _open_vmf_window(tmp_path)
    try:
        be = win.scene_controller.vmf_backend
        assert be is not None
        st = win._workspace.vmf_editing.workflow.place_structure("bunker", 0.0, 0.0, yaw_degrees=0.0)
        assert st is not None
        win._vmf_presenter.sync_views(refresh_panel=True)

        win.map_editor.set_tool(EditorTool.STRUCTURE)
        sc = win.map_editor.transform.world_to_screen(Point2D(0.0, 0.0))
        erased = win.map_editor._try_alt_quick_erase_vmf_2d(sc, Point2D(0.0, 0.0))
        app.processEvents()
        assert erased is True
        assert not extract_vmf_structures(be.overlay)
        assert win._workspace.undo() is True
        assert len(extract_vmf_structures(be.overlay)) == 1
    finally:
        win.close()


# ------------------------------------------------------------------ 9. 3D Free-Fly Right-Button + Wheel Speed Scaling


def test_3d_free_fly_right_button_wheel_scales_speed_without_moving_eye() -> None:
    """Right-Button + Mouse Wheel adjusts fly_speed_multiplier (0.1x–4.0x) with 0 HU camera eye() displacement."""
    _qapp()
    cam = OrbitFlyCamera(target_x=500.0, target_y=-300.0, target_z=200.0, distance_hu=4000.0)
    eye_before = cam.eye().copy()
    dist_before = cam.distance_hu
    base_speed = cam.fly_speed_hu_per_sec()

    # Scaling up and down stays clamped inside [0.1, 4.0] without touching eye() or distance_hu
    m_up = cam.adjust_fly_speed_multiplier(2.0)
    assert m_up > 1.0
    assert cam.fly_speed_hu_per_sec() == pytest.approx(base_speed * m_up)
    assert np.allclose(cam.eye(), eye_before)
    assert cam.distance_hu == dist_before

    for _ in range(30):
        cam.adjust_fly_speed_multiplier(1.0)
    assert cam.fly_speed_multiplier == pytest.approx(FLY_SPEED_MULT_MAX)
    for _ in range(60):
        cam.adjust_fly_speed_multiplier(-1.0)
    assert cam.fly_speed_multiplier == pytest.approx(FLY_SPEED_MULT_MIN)
    assert np.allclose(cam.eye(), eye_before)

    # End-to-end canvas wheel handler with Right-Button held vs plain scroll
    class _DummyViewport:
        def __init__(self) -> None:
            self.hints: list[str] = []

        def _show_hint_text(self, text: str) -> None:
            self.hints.append(text)

    class _DummyCanvas:
        def __init__(self) -> None:
            self.camera = OrbitFlyCamera(target_x=0.0, target_y=0.0, target_z=100.0, distance_hu=3000.0)
            self._playtest_active = False
            self._drag_mode = "look"
            self.updated = False
            self._vp = _DummyViewport()

            class _Sig:
                def emit(self) -> None:
                    pass

            self.camera_changed = _Sig()

        def parentWidget(self):
            return self._vp

        def update(self) -> None:
            self.updated = True

    dummy = _DummyCanvas()
    eye0 = dummy.camera.eye().copy()
    dist0 = dummy.camera.distance_hu

    ev_right = QWheelEvent(
        QPointF(100.0, 100.0),
        QPointF(100.0, 100.0),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.RightButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    handle_canvas_wheel_3d(dummy, ev_right, _DummyViewport)
    assert dummy.camera.fly_speed_multiplier > 1.0
    assert any("Fly speed:" in h for h in dummy._vp.hints)
    assert np.allclose(dummy.camera.eye(), eye0)
    assert dummy.camera.distance_hu == dist0

    # Plain wheel without Right-Button still zooms normally
    dummy._drag_mode = None
    ev_plain = QWheelEvent(
        QPointF(100.0, 100.0),
        QPointF(100.0, 100.0),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    handle_canvas_wheel_3d(dummy, ev_plain, _DummyViewport)
    assert dummy.camera.distance_hu < dist0


# ------------------------------------------------------------------ 10. Step-0 Edge-Case Hardening (0a, 0b, 0c)


def test_right_hold_wheel_without_movement_never_opens_context_menu() -> None:
    """Holding Right-Button + scrolling mouse wheel (< 4 px motion) must suppress the context menu on release (0a)."""
    _qapp()
    tracker = RightClickGestureTracker()
    tracker.begin(120.0, 140.0)
    tracker.suppress()
    assert tracker.active is True
    assert tracker.finish(120.0, 140.0) is False
    assert tracker.active is False

    # End-to-end 3D wheel + release without moving cursor
    menu_requests: list[object] = []

    class _DummyViewport:
        def _show_hint_text(self, _text: str) -> None:
            pass

    class _DummySig:
        def emit(self, *args) -> None:
            menu_requests.append(args)

    class _DummyCanvas:
        def __init__(self) -> None:
            self.camera = OrbitFlyCamera(target_x=0.0, target_y=0.0, target_z=100.0, distance_hu=3000.0)
            self._playtest_active = False
            self._drag_mode = "look"
            self._last_pos = QPointF(120.0, 140.0)
            self._right_click_tracker = RightClickGestureTracker()
            self._alt_erase_tracker = RightClickGestureTracker()
            self._selection_3d = VmfSelection3DBridge()
            self._vmf_block_box_start_xyz = None
            self._vmf_drag_object_id = None
            self._scene_backend = None
            self._vp = _DummyViewport()
            self.context_menu_requested = _DummySig()
            self.camera_changed = _DummySig()

        def parentWidget(self):
            return self._vp

        def update(self) -> None:
            pass

    dummy = _DummyCanvas()
    dummy._right_click_tracker.begin(120.0, 140.0)
    ev_wheel = QWheelEvent(
        QPointF(120.0, 140.0), QPointF(120.0, 140.0), QPoint(0, 0), QPoint(0, 120),
        Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
    )
    handle_canvas_wheel_3d(dummy, ev_wheel, _DummyViewport)
    assert dummy.camera.fly_speed_multiplier > 1.0

    ev_rel = QMouseEvent(
        QEvent.Type.MouseButtonRelease, QPointF(120.0, 140.0), QPointF(120.0, 140.0),
        Qt.MouseButton.RightButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
    )
    assert handle_vmf_canvas_release_3d(dummy, ev_rel, _DummyViewport) is True
    assert menu_requests == []
    assert dummy._drag_mode is None
    assert dummy._last_pos is None


def test_context_menu_opening_deterministically_resets_2d_and_3d_input_states(tmp_path: Path) -> None:
    """Opening the context menu resets 3D fly/drag/marquee/clone states and 2D panning/marquee/clone states (0b)."""
    app = _qapp()
    win = _open_vmf_window(tmp_path)
    try:
        vp = win._ensure_viewport_3d()
        canvas = vp.canvas
        canvas._keys_down.update({"forward", "boost"})
        canvas._fly_timer.start()
        canvas._drag_mode = "look"
        canvas._last_pos = QPointF(10.0, 20.0)
        canvas._claiming_left_drag = True
        canvas._empty_select_click = True
        canvas._right_click_tracker.begin(10.0, 20.0)
        canvas._alt_erase_tracker.begin(10.0, 20.0)
        canvas._selection_3d.marquee_start = QPointF(1.0, 2.0)
        canvas._selection_3d.marquee_curr = QPointF(50.0, 60.0)
        canvas._selection_3d.marquee_additive = True
        canvas._selection_3d.shift_clone_engaged = True
        canvas._selection_3d.shift_clone_vmf_ref = VmfSelectionRef("entity", "base:10")
        canvas._vmf_drag_object_id = "base:10"

        ed = win.map_editor
        ed._panning = True
        ed._right_click_tracker.begin(5.0, 5.0)
        ed._vmf_marquee_additive = True
        ed._vmf_drag_object_id = "base:10"
        ed._shift_clone_engaged = True

        reset_viewport_input_states(win)
        app.processEvents()

        assert not canvas._keys_down
        assert not canvas._fly_timer.isActive()
        assert canvas._drag_mode is None
        assert canvas._last_pos is None
        assert canvas._claiming_left_drag is False
        assert canvas._empty_select_click is False
        assert canvas._right_click_tracker.active is False
        assert canvas._alt_erase_tracker.active is False
        assert canvas._selection_3d.marquee_start is None
        assert canvas._selection_3d.marquee_additive is False
        assert canvas._selection_3d.shift_clone_engaged is False
        assert canvas._selection_3d.shift_clone_vmf_ref is None
        assert canvas._vmf_drag_object_id is None

        assert ed._panning is False
        assert ed._right_click_tracker.active is False
        assert ed._vmf_marquee_additive is False
        assert ed._vmf_drag_object_id is None
        assert ed._shift_clone_engaged is False
        reset_canvas_input_state_3d(canvas, type(vp))
    finally:
        win.close()


def test_symmetry_multi_select_paste_clone_and_alt_erase_no_duplicates_one_undo(tmp_path: Path) -> None:
    """Active Sym / VmfMirrorAxis + multi-select paste/clone/Alt-erase stays 1 Undo with zero stacked duplicates (0c)."""
    # 1) Procedural: selection containing BOTH original and mirrored counterpart pasted with Sym ON -> 0 duplicates, 1 Undo
    ctrl = ProjectController(new_project_state())
    p_a = ctrl.add_manual_prop("tree", 400.0, 200.0, yaw_degrees=30.0, symmetry_mode=SymmetryMode.OFF)
    p_b = ctrl.add_manual_prop("tree", -400.0, 200.0, yaw_degrees=150.0, symmetry_mode=SymmetryMode.OFF)
    snap = copy_procedural_selection(ctrl, (Selection.prop(p_a.prop_id), Selection.prop(p_b.prop_id)))
    assert snap is not None and snap.total_count == 2

    undo_before = ctrl.history.undo_depth
    pasted = paste_procedural_clipboard_at(ctrl, snap, Point2D(0.0, 700.0), symmetry_mode=SymmetryMode.MIRROR_X)
    assert len(pasted) == 2
    assert ctrl.history.undo_depth == undo_before + 1
    # Exactly 2 new props (4 total), NOT 4 stacked duplicates (6 total)
    assert len(ctrl.state.manual_props) == 4
    coords = sorted((round(p.x), round(p.y)) for p in ctrl.state.manual_props)
    assert coords == [(-400, 200), (-400, 700), (400, 200), (400, 700)]
    ctrl.undo()
    assert len(ctrl.state.manual_props) == 2

    # Multi-select Shift+Drag clone of an already-mirrored pair stays 1 Undo and produces 0 duplicates
    undo_before2 = ctrl.history.undo_depth
    cloned = clone_procedural_selections_to(
        ctrl,
        (Selection.prop(p_a.prop_id), Selection.prop(p_b.prop_id)),
        Selection.prop(p_a.prop_id),
        Point2D(400.0, -500.0),
        symmetry_mode=SymmetryMode.MIRROR_X,
    )
    assert len(cloned) == 2
    assert ctrl.history.undo_depth == undo_before2 + 1
    assert len(ctrl.state.manual_props) == 4
    ctrl.undo()
    assert len(ctrl.state.manual_props) == 2

    # 2) VMF: active VmfMirrorAxis + multi-select paste, mirror, Shift+Drag clone & Alt-erase -> 0 duplicates, 1 Undo
    app = _qapp()
    win = _open_vmf_window(tmp_path)
    try:
        be = win.scene_controller.vmf_backend
        assert be is not None
        emp = win._workspace.vmf_editing.empires
        sel_svc = win._workspace.vmf_editing.selection
        axis = VmfMirrorAxis(enabled=True, mode="point_180", center_x=0.0, center_y=0.0, swap_faction=False)
        emp.set_mirror_axis(axis)

        # Base VMF has TWO prop_static entities already mirrored 180 deg across (0, 0): (-256, 128) and (256, -128)
        props = [o for o in be.objects.active_objects() if o.classname == "prop_static"]
        assert len(props) == 2
        pair_ids = tuple(o.object_id for o in props)

        # Mirroring a selection that already contains original + counterpart produces 0 overlapping duplicates
        _mdoc, m_created = mirror_selection_in_overlay(be, pair_ids, axis)
        assert m_created == ()

        # Copying both and pasting centered at (0, 0) (or symmetric offset) with Sym active creates 2 props, NOT 4, in 1 Undo
        sel_svc.select_objects(pair_ids)
        assert sel_svc.copy_active_selection() is not None
        before_added = len(be.overlay.added_entities)
        before_undo = be.history.undo_depth
        created = sel_svc.paste_clipboard_at((0.0, 0.0, 64.0), ground_snap=True)
        assert len(created) == 2
        assert len(be.overlay.added_entities) == before_added + 2
        assert be.history.undo_depth == before_undo + 1
        assert win._workspace.undo() is True
        assert len(be.overlay.added_entities) == before_added

        # Multi-select Shift+Drag clone on a symmetric pair stays 1 Undo with zero duplicates
        sel_svc.select_objects(pair_ids)
        before_undo_cl = be.history.undo_depth
        first_origin = props[0].origin
        # Shift pair symmetrically by (0, 0) -> clone lands on (-256, 128) & (256, -128) without duplicating to 4
        assert sel_svc.clone_ref_to(VmfSelectionRef("entity", props[0].object_id), first_origin, ground_snap=True) is not None
        assert len(be.overlay.added_entities) == before_added + 2
        assert be.history.undo_depth == before_undo_cl + 1
        assert win._workspace.undo() is True
        assert len(be.overlay.added_entities) == before_added

        # Alt-Erase / delete_object on one side with Sym active removes BOTH original + mirrored counterpart in 1 Undo
        before_undo_del = be.history.undo_depth
        assert sel_svc.delete_object(props[0].object_id) is True
        assert be.history.undo_depth == before_undo_del + 1
        remaining_props = [o for o in be.objects.active_objects() if o.classname == "prop_static"]
        assert len(remaining_props) == 0
        assert win._workspace.undo() is True
        restored_props = [o for o in be.objects.active_objects() if o.classname == "prop_static"]
        assert len(restored_props) == 2
    finally:
        win.close()


def test_vmf_options_strip_options_changed_live_updates_2d_and_3d_previews(tmp_path: Path) -> None:
    """Changing Yaw, Z-offset, Spray params, Structure dims, or Route width live-updates 2D/3D ghosts & overlays."""
    from ui.vmf_collision_ghost_3d import update_vmf_collision_ghost_3d

    app = _qapp()
    win = _open_vmf_window(tmp_path)
    try:
        be = win.scene_controller.vmf_backend
        assert be is not None
        win.map_editor.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        vp = win._viewport_3d
        assert vp is not None
        strip_3d = vp.tool_options_bar.vmf_options_strip
        strip_2d = win.map_editor.tool_options_bar.vmf_options_strip

        # 1) PROP single mode: Yaw & Z-offset changes immediately re-evaluate 3D ghost (0 VBO rebuilds) & sync 2D strip
        vp.set_tool(EditorTool.PROP, emit=True)
        app.processEvents()
        hit_anchor = type("_Hit", (), {"x": 0.0, "y": 0.0, "z": 0.0})()
        ev0 = update_vmf_collision_ghost_3d(vp.canvas, QPointF(240.0, 180.0), surface_hit=hit_anchor)
        assert ev0 is not None
        assert ev0.yaw_degrees == pytest.approx(0.0)
        assert ev0.origin_xyz[2] == pytest.approx(0.0)

        strip_3d.prop_yaw_slider.setValue(6)  # 90 deg
        strip_3d.prop_z_slider.setValue(8)  # +32 HU
        app.processEvents()
        ev1 = vp.canvas._collision_ghost_3d.evaluation
        assert ev1 is not None
        assert ev1.yaw_degrees == pytest.approx(90.0)
        assert ev1.origin_xyz[2] == pytest.approx(32.0)
        assert vp.canvas._collision_ghost_3d.vbo_upload_count == 0
        assert strip_2d.prop_yaw_degrees == pytest.approx(90.0)
        assert strip_2d.prop_z_offset_hu == pytest.approx(32.0)

        win.map_editor._hover_world = Point2D(0.0, 0.0)
        hover_single = win.map_editor._hover_action_text()
        assert hover_single is not None and "90°" in hover_single[0] and "+32" in hover_single[0]

        # 2) PROP spray mode: Spray radius & count immediately update 3D spray ring extent & 2D hover hint
        vp.canvas._vmf_hover_xyz = (0.0, 0.0, 0.0)
        strip_3d.set_prop_mode("spray")
        strip_3d.spray_radius_slider.setValue(4)  # 256 HU
        app.processEvents()
        assert vp.canvas._collision_ghost_3d.evaluation is None
        mesh_small = vp.canvas._pending_colored.get("tool_overlay")
        assert mesh_small is not None and mesh_small.vertex_count > 0
        span_small = float(mesh_small.vertices[:, 0].max() - mesh_small.vertices[:, 0].min())

        strip_3d.spray_radius_slider.setValue(10)  # 640 HU
        strip_3d.spray_count_slider.setValue(9)
        app.processEvents()
        mesh_large = vp.canvas._pending_colored.get("tool_overlay")
        assert mesh_large is not None and mesh_large.vertex_count > 0
        span_large = float(mesh_large.vertices[:, 0].max() - mesh_large.vertices[:, 0].min())
        assert span_large > span_small + 400.0
        assert strip_2d.spray_radius_hu == pytest.approx(640.0)
        hover_spray = win.map_editor._hover_action_text()
        assert hover_spray is not None and "9×" in hover_spray[0] and "640" in hover_spray[0]

        # 3) STRUCTURE mode: length/yaw changes live-update 3D rotated footprint overlay
        vp.set_tool(EditorTool.STRUCTURE, emit=True)
        vp.canvas._vmf_hover_xyz = (0.0, 0.0, 0.0)
        strip_3d.set_structure_mode("structure")
        strip_3d.structure_length_slider.setValue(4)  # 256 HU
        strip_3d.structure_yaw_slider.setValue(0)
        app.processEvents()
        st_small = vp.canvas._pending_colored.get("tool_overlay")
        assert st_small is not None and st_small.vertex_count > 0
        st_span_small = float(st_small.vertices[:, 0].max() - st_small.vertices[:, 0].min())
        strip_3d.structure_length_slider.setValue(12)  # 768 HU
        app.processEvents()
        st_large = vp.canvas._pending_colored.get("tool_overlay")
        assert st_large is not None and st_large.vertex_count > 0
        st_span_large = float(st_large.vertices[:, 0].max() - st_large.vertices[:, 0].min())
        assert st_span_large > st_span_small + 300.0

        # 4) MAIN_ROUTE draft: route width slider immediately widens 3D route draft ribbon & 2D paint succeeds
        vp.set_tool(EditorTool.MAIN_ROUTE, emit=True)
        vp._route_points = [Point2D(-300.0, 0.0), Point2D(300.0, 0.0)]
        vp._hover_world = None
        strip_3d.route_width_slider.setValue(4)  # 128 HU
        app.processEvents()
        rt_narrow = vp.canvas._pending_colored.get("tool_overlay")
        assert rt_narrow is not None and rt_narrow.vertex_count > 0
        y_narrow = float(rt_narrow.vertices[:, 1].max() - rt_narrow.vertices[:, 1].min())
        strip_3d.route_width_slider.setValue(20)  # 640 HU
        app.processEvents()
        rt_wide = vp.canvas._pending_colored.get("tool_overlay")
        assert rt_wide is not None and rt_wide.vertex_count > 0
        y_wide = float(rt_wide.vertices[:, 1].max() - rt_wide.vertices[:, 1].min())
        assert y_wide > y_narrow + 350.0
        assert strip_2d.route_width_hu == pytest.approx(640.0)

        # 2D paint with active VMF route draft & tool previews succeeds cleanly
        win.map_editor._route_points = [Point2D(-300.0, 0.0), Point2D(300.0, 0.0)]
        win.map_editor.set_tool(EditorTool.MAIN_ROUTE)
        assert not win.map_editor.grab().isNull()
        win.map_editor.set_tool(EditorTool.PROP)
        assert not win.map_editor.grab().isNull()
        win.map_editor.set_tool(EditorTool.STRUCTURE)
        assert not win.map_editor.grab().isNull()
    finally:
        win.close()
