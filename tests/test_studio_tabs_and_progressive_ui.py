"""Etappe 1 regression tests: 4-Tab Studio, jump-free drawers, unified open/drop & zero-Apply 1-Undo inspector."""

from __future__ import annotations

from pathlib import Path
import textwrap

from PySide6.QtCore import QMimeData, QPointF, QSettings, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import QApplication, QPushButton, QScrollArea
import pytest

from core import SetSeed
from core.scene import (
    OverlayConflict,
    OverlayHistory,
    OverlayReconciliation,
    VmfOverlayDocument,
    resolve_vmf_atmosphere,
)
from ui.collapsible_drawer import ActivePageStack, CollapsibleAdvancedSection
from ui.editor_session import ActiveCompileState
from ui.main_window import MainWindow
from ui.project_controller import ProjectController, new_project_state
from ui.workspace_coordinator import WorkspaceCoordinator
from ui.workspace_io_types import (
    classify_workspace_file,
    select_first_supported_workspace_file,
)


def _qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def _write_studio_test_vmf(path: Path) -> Path:
    """Create a compact valid Source VMF with props, atmosphere, Empires params & overview entities."""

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
        \t\t\t"plane" "(-1024 1024 64) (-1024 1024 -64) (1024 1024 -64)"
        \t\t\t"material" "TOOLS/TOOLSNODRAW"
        \t\t\t"uaxis" "[1 0 0 0] 0.25"
        \t\t\t"vaxis" "[0 0 -1 0] 0.25"
        \t\t\t"rotation" "0"
        \t\t\t"lightmapscale" "16"
        \t\t\t"smoothing_groups" "0"
        \t\t}
        \t\tside
        \t\t{
        \t\t\t"id" "3"
        \t\t\t"plane" "(1024 -1024 64) (1024 -1024 -64) (-1024 -1024 -64)"
        \t\t\t"material" "TOOLS/TOOLSNODRAW"
        \t\t\t"uaxis" "[1 0 0 0] 0.25"
        \t\t\t"vaxis" "[0 0 -1 0] 0.25"
        \t\t\t"rotation" "0"
        \t\t\t"lightmapscale" "16"
        \t\t\t"smoothing_groups" "0"
        \t\t}
        \t\tside
        \t\t{
        \t\t\t"id" "4"
        \t\t\t"plane" "(-1024 -1024 64) (-1024 -1024 -64) (-1024 1024 -64)"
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
        \t\t\t"plane" "(1024 1024 64) (1024 1024 -64) (1024 -1024 -64)"
        \t\t\t"material" "TOOLS/TOOLSNODRAW"
        \t\t\t"uaxis" "[0 1 0 0] 0.25"
        \t\t\t"vaxis" "[0 0 -1 0] 0.25"
        \t\t\t"rotation" "0"
        \t\t\t"lightmapscale" "16"
        \t\t\t"smoothing_groups" "0"
        \t\t}
        \t\tside
        \t\t{
        \t\t\t"id" "6"
        \t\t\t"plane" "(-1024 -1024 -64) (1024 -1024 -64) (1024 1024 -64)"
        \t\t\t"material" "TOOLS/TOOLSNODRAW"
        \t\t\t"uaxis" "[1 0 0 0] 0.25"
        \t\t\t"vaxis" "[0 -1 0 0] 0.25"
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
        \t"origin" "-256 128 64"
        \t"angles" "0 45 0"
        \t"model" "models/props_foliage/tree_deciduous_01a.mdl"
        \t"solid" "6"
        }
        entity
        {
        \t"id" "11"
        \t"classname" "prop_static"
        \t"origin" "256 -128 64"
        \t"angles" "0 180 0"
        \t"model" "models/props_foliage/tree_deciduous_01a.mdl"
        \t"solid" "6"
        }
        entity
        {
        \t"id" "20"
        \t"classname" "light_environment"
        \t"origin" "0 0 512"
        \t"angles" "0 120 0"
        \t"pitch" "-45"
        \t"_light" "255 245 220 750"
        \t"_ambient" "120 140 165 250"
        }
        entity
        {
        \t"id" "21"
        \t"classname" "env_fog_controller"
        \t"origin" "64 0 512"
        \t"fogenable" "1"
        \t"spawnflags" "1"
        \t"fogstart" "2048"
        \t"fogend" "16384"
        \t"farz" "65536"
        \t"fogcolor" "180 195 210"
        }
        entity
        {
        \t"id" "30"
        \t"classname" "emp_info_params"
        \t"origin" "0 0 256"
        \t"be_tickets" "200"
        \t"nf_tickets" "200"
        \t"be_resources" "400"
        \t"nf_resources" "400"
        }
        entity
        {
        \t"id" "31"
        \t"classname" "emp_info_map_overview"
        \t"origin" "0 0 256"
        \t"min_bounds_x" "-1024"
        \t"max_bounds_x" "1024"
        \t"min_bounds_y" "-1024"
        \t"max_bounds_y" "1024"
        \t"scale" "4"
        }
        """
    )
    path.write_text(text, encoding="utf-8")
    return path


def _tab_titles(win: MainWindow) -> list[str]:
    return [win.workflow_tabs.tabText(i).replace("&&", "&") for i in range(win.workflow_tabs.count())]


# ---------------------------------------------------------------------- 1. Headless Unified Open & Drag-and-Drop


def test_headless_unified_open_classification_and_dirty_matrix(tmp_path: Path) -> None:
    proj_path = tmp_path / "emp_demo.json"
    vmf_path = tmp_path / "emp_demo.vmf"
    bsp_path = tmp_path / "emp_demo.bsp"
    sidecar_path = tmp_path / "emp_demo.mapire.json"
    txt_path = tmp_path / "notes.txt"
    missing_vmf = tmp_path / "missing.vmf"
    for f in (proj_path, vmf_path, bsp_path, sidecar_path, txt_path):
        f.write_text("{}", encoding="utf-8")

    assert classify_workspace_file(proj_path) == "project_json"
    assert classify_workspace_file(vmf_path) == "vmf_scene"
    assert classify_workspace_file(bsp_path) == "bsp_scene"
    assert classify_workspace_file(sidecar_path) == "sidecar_json"
    assert classify_workspace_file(txt_path) == "unsupported"

    picked = select_first_supported_workspace_file([txt_path, bsp_path, vmf_path])
    assert picked == bsp_path
    assert select_first_supported_workspace_file([txt_path]) is None

    ctrl = ProjectController(new_project_state(map_name="emp_headless_open"))
    coord = WorkspaceCoordinator(ctrl)
    try:
        # Missing file is rejected cleanly without touching UI
        plan_missing = coord.plan_open_file(missing_vmf)
        assert plan_missing.supported is False
        assert "exist" in plan_missing.error_message.lower()

        # Clean procedural workspace -> opening .vmf requires mode switch, no dirty confirm
        plan_vmf = coord.plan_open_file(vmf_path)
        assert plan_vmf.supported is True
        assert plan_vmf.kind == "vmf_scene"
        assert plan_vmf.requires_mode_switch is True
        assert plan_vmf.requires_dirty_confirmation is False

        # Opening .mapire.json sidecar while in procedural mode is cleanly rejected with explanation
        plan_sc = coord.plan_open_file(sidecar_path)
        assert plan_sc.supported is False
        assert "VMF" in plan_sc.error_message

        # Dirty procedural project -> opening a .bsp/.vmf keeps procedural intact (no discard prompt),
        # whereas opening a new .json project requires dirty confirmation for procedural mode.
        ctrl.execute(SetSeed(seed=777))
        assert ctrl.dirty is True
        plan_bsp = coord.plan_open_file(bsp_path)
        assert plan_bsp.supported is True
        assert plan_bsp.kind == "bsp_scene"
        assert plan_bsp.requires_dirty_confirmation is False
        assert plan_bsp.requires_mode_switch is True

        plan_proj_dirty = coord.plan_open_file(proj_path)
        assert plan_proj_dirty.supported is True
        assert plan_proj_dirty.kind == "project_json"
        assert plan_proj_dirty.requires_dirty_confirmation is True
        assert plan_proj_dirty.dirty_mode_value == "procedural"
        assert plan_proj_dirty.requires_mode_switch is False

        # Compile busy blocks all open attempts cleanly
        coord.session.set_compile_state(ActiveCompileState(running=True))
        plan_busy = coord.plan_open_file(proj_path)
        assert plan_busy.supported is False
        assert "compile" in plan_busy.error_message.lower()
    finally:
        coord.dispose()


def test_main_window_drag_and_drop_routes_via_workspace_coordinator(tmp_path: Path, monkeypatch) -> None:
    app = _qapp()
    proj_file = tmp_path / "sample.json"
    vmf_file = tmp_path / "sample.vmf"
    bsp_file = tmp_path / "sample.bsp"
    txt_file = tmp_path / "readme.txt"
    for f in (proj_file, vmf_file, bsp_file, txt_file):
        f.write_text("{}", encoding="utf-8")

    win = MainWindow(ProjectController(new_project_state(map_name="emp_drop_test")), game_dir=None)
    try:
        assert win.acceptDrops() is True

        def _make_drag_enter(path: Path) -> tuple[QMimeData, QDragEnterEvent]:
            mime = QMimeData()
            mime.setUrls([QUrl.fromLocalFile(str(path))])
            ev = QDragEnterEvent(
                QPointF(16.0, 16.0).toPoint(),
                Qt.DropAction.CopyAction,
                mime,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            return mime, ev

        def _make_drop(path: Path) -> tuple[QMimeData, QDropEvent]:
            mime = QMimeData()
            mime.setUrls([QUrl.fromLocalFile(str(path))])
            ev = QDropEvent(
                QPointF(16.0, 16.0),
                Qt.DropAction.CopyAction,
                mime,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            return mime, ev

        for ok_path in (proj_file, vmf_file, bsp_file):
            _mime, ev = _make_drag_enter(ok_path)
            win.dragEnterEvent(ev)
            assert ev.isAccepted() is True

        _bad_mime, bad_ev = _make_drag_enter(txt_file)
        win.dragEnterEvent(bad_ev)
        assert bad_ev.isAccepted() is False

        routed: list[tuple[str, Path]] = []
        monkeypatch.setattr(win, "open_project_file", lambda p: (routed.append(("json", Path(p))) or True))
        monkeypatch.setattr(
            win._vmf_presenter, "open_vmf_scene", lambda p, **_kw: (routed.append(("vmf", Path(p))) or True)
        )
        monkeypatch.setattr(
            win._vmf_presenter,
            "import_bsp_scene_dialog",
            lambda p=None: routed.append(("bsp", Path(p))) if p is not None else None,
        )

        for expected_tag, path in (("json", proj_file), ("vmf", vmf_file), ("bsp", bsp_file)):
            _drop_mime, drop = _make_drop(path)
            win.dropEvent(drop)
            assert drop.isAccepted() is True
            assert routed[-1] == (expected_tag, path)
        app.processEvents()
    finally:
        win.close()


# ---------------------------------------------------------------------- 2. Progressive-Disclosure Drawers & Anti-Jump


def test_collapsible_drawer_qsettings_persistence_and_decoupled_width(tmp_path: Path) -> None:
    _qapp()
    ini_path = tmp_path / "drawer_prefs.ini"
    settings = QSettings(str(ini_path), QSettings.Format.IniFormat)

    drawer = CollapsibleAdvancedSection(
        "Fine-Tune Erosion",
        settings=settings,
        settings_key="studio/test_erosion_drawer",
        default_expanded=False,
        show_reset=True,
    )
    wide_btn = QPushButton("Very Long Diagnostic Action Label That Would Previously Widen The Splitter To 700px")
    wide_btn.setMinimumWidth(680)
    drawer.add_widget(wide_btn)

    assert drawer.is_expanded is False
    assert drawer.minimumSizeHint().width() == 0
    assert drawer.body_widget.minimumSizeHint().width() == 0

    drawer.set_expanded(True)
    assert drawer.is_expanded is True
    assert drawer.minimumSizeHint().width() == 0
    assert drawer.body_widget.minimumSizeHint().width() == 0

    # Modified indicator + reset button
    resets: list[bool] = []
    drawer.reset_requested.connect(lambda: resets.append(True))
    drawer.set_modified(True)
    assert drawer.is_modified is True
    assert drawer.modified_dot.isHidden() is False
    assert drawer.reset_button.isHidden() is False
    drawer.reset_button.click()
    assert resets == [True]
    settings.sync()

    # Fresh instance restores persisted open state
    settings2 = QSettings(str(ini_path), QSettings.Format.IniFormat)
    drawer2 = CollapsibleAdvancedSection(
        "Fine-Tune Erosion",
        settings=settings2,
        settings_key="studio/test_erosion_drawer",
        default_expanded=False,
    )
    assert drawer2.is_expanded is True


def test_studio_drawers_and_expert_mode_never_jump_window_or_viewport_geometry(tmp_path: Path) -> None:
    """Deterministic geometry regression test: expanding/collapsing drawers or Ctrl+E must cause 0px jump."""

    app = _qapp()
    win = MainWindow(ProjectController(new_project_state(map_name="emp_geom_guard")), game_dir=None)
    try:
        win.resize(1280, 800)
        win.show()
        app.processEvents()

        # Verify 4-tab procedural structure with fixed QScrollArea(ActivePageStack) slots
        assert _tab_titles(win) == ["Map", "World & Style", "Check", "Build"]
        for i in range(4):
            sc = win.workflow_tabs.widget(i)
            assert isinstance(sc, QScrollArea)
            assert isinstance(sc.widget(), ActivePageStack)

        base_win_w = win.width()
        base_vp_w = win.map_stack.width()
        base_side_w = win.right_splitter.width()
        base_splitter_sizes = list(win.main_splitter.sizes())

        drawers = win.findChildren(CollapsibleAdvancedSection)
        assert len(drawers) >= 8, f"Expected drawers across Procedural & VMF tabs, found {len(drawers)}"

        # 1) Toggle every individual drawer open and closed across all 4 tabs
        for tab_idx in range(4):
            win.workflow_tabs.setCurrentIndex(tab_idx)
            app.processEvents()
            assert win.width() == base_win_w
            assert win.map_stack.width() == base_vp_w
            assert win.right_splitter.width() == base_side_w

        for drawer in drawers:
            drawer.set_expanded(True, persist=False)
            assert drawer.minimumSizeHint().width() == 0
        app.processEvents()
        assert win.width() == base_win_w
        assert win.map_stack.width() == base_vp_w
        assert win.right_splitter.width() == base_side_w
        assert win.main_splitter.sizes() == base_splitter_sizes

        for drawer in drawers:
            drawer.set_expanded(False, persist=False)
        app.processEvents()
        assert win.width() == base_win_w
        assert win.map_stack.width() == base_vp_w
        assert win.right_splitter.width() == base_side_w
        assert win.main_splitter.sizes() == base_splitter_sizes

        # 2) Toggle Expert Mode (Ctrl+E) on & off — zero horizontal layout jump
        win.set_expert_mode(True)
        app.processEvents()
        assert win.width() == base_win_w
        assert win.map_stack.width() == base_vp_w
        assert win.right_splitter.width() == base_side_w

        win.set_expert_mode(False)
        app.processEvents()
        assert win.width() == base_win_w
        assert win.map_stack.width() == base_vp_w
        assert win.right_splitter.width() == base_side_w
    finally:
        win.close()


# ---------------------------------------------------------------------- 3. 4-Tab VMF Parity, Context Stack & Zero-Apply 1-Undo


def test_vmf_4tab_parity_context_stack_and_zero_apply_coalesced_undo(tmp_path: Path) -> None:
    app = _qapp()
    vmf_path = _write_studio_test_vmf(tmp_path / "emp_etappe1_studio.vmf")
    win = MainWindow(ProjectController(new_project_state(map_name="emp_studio_proc")), game_dir=None)
    try:
        # Procedural baseline
        assert _tab_titles(win) == ["Map", "World & Style", "Check", "Build"]
        assert win.vmf_mode_banner.isHidden() is True

        # Load VMF -> 4-Tab VMF parity + mode banner
        pres = win._vmf_presenter
        assert pres.open_vmf_scene(vmf_path, use_disk_cache=False) is True
        pres.wait_for_io()
        app.processEvents()

        assert _tab_titles(win) == ["Scene", "World & Style", "Check", "Build"]
        assert win.vmf_mode_banner.isHidden() is False
        assert "emp_etappe1_studio" in win.vmf_mode_banner.scene_label.text()

        panel = win.vmf_inspector_panel
        sc = win.scene_controller
        be = sc.vmf_backend
        assert be is not None

        # Zero obsolete Apply buttons & zero dead Etappe-0 passthrough aliases
        for forbidden_attr in (
            "apply_tf_btn",
            "kv_apply_btn",
            "zone_apply_btn",
            "spin_x",
            "summary_label",
            "warnings_list",
            "leak_bar",
            "auto_reground_cb",
        ):
            assert not hasattr(panel, forbidden_attr), f"Dead alias '{forbidden_attr}' must be removed"
        assert not hasattr(panel.kv_editor, "apply_tf_btn")
        assert not hasattr(panel.kv_editor, "kv_apply_btn")
        assert not hasattr(panel.atmosphere_panel, "apply_btn")
        assert not hasattr(panel.empires_panel, "apply_params_btn")
        assert not hasattr(panel.empires_panel, "apply_ov_btn")
        assert not hasattr(panel.zone_route_inspector, "apply_zone_btn")
        assert not hasattr(panel.zone_route_inspector, "apply_route_btn")
        assert not hasattr(panel.scene_tab, "zone_apply_btn")

        for subwidget in (
            panel.kv_editor,
            panel.atmosphere_panel,
            panel.empires_panel,
            panel.zone_route_inspector,
        ):
            apply_texts = [
                b.text()
                for b in subwidget.findChildren(QPushButton)
                if b.text().strip().lower().startswith("apply")
            ]
            assert not apply_texts, f"Unexpected Apply button(s) on {type(subwidget).__name__}: {apply_texts}"

        # Dynamic Context Inspector: 0 selected -> "empty" (Empires Match Setup mounted here)
        assert panel.scene_tab.active_context_mode == "empty"
        assert panel.scene_tab._context_empty_page.isAncestorOf(panel.empires_panel.params_widget)
        assert panel.build_tab.isAncestorOf(panel.empires_panel.overview_export_widget)

        # A) Empires Match Setup: multi-step spinbox edits -> live update + exactly 1 Undo entry
        d0 = be.history.undo_depth
        panel.empires_panel.be_tickets_spin.setValue(220)
        panel.empires_panel.be_tickets_spin.setValue(240)
        panel.empires_panel.be_tickets_spin.setValue(275)
        assert win.workspace.vmf_editing.empires.read_map_setup().params.be_tickets == 275
        panel.empires_panel.be_tickets_spin.editingFinished.emit()
        app.processEvents()
        assert be.history.undo_depth == d0 + 1
        assert win._undo() is None
        assert win.workspace.vmf_editing.empires.read_map_setup().params.be_tickets == 200
        assert be.history.undo_depth == d0

        # B) Empires Overview Bounds: multi-step scale edits -> live update + 1 Undo entry
        d0 = be.history.undo_depth
        panel.empires_panel.ov_scale_spin.setValue(5.0)
        panel.empires_panel.ov_scale_spin.setValue(6.5)
        panel.empires_panel.ov_scale_spin.setValue(8.0)
        assert win.workspace.vmf_editing.empires.read_map_setup().overview.scale == pytest.approx(8.0)
        panel.empires_panel.ov_scale_spin.editingFinished.emit()
        app.processEvents()
        assert be.history.undo_depth == d0 + 1
        win._undo()
        assert win.workspace.vmf_editing.empires.read_map_setup().overview.scale == pytest.approx(4.0)

        # C) Single Selection -> "single" context + Transform live preview & 1-Undo coalescing + drag-back no-op
        pres.on_object_selected("vmf:10")
        app.processEvents()
        assert panel.scene_tab.active_context_mode == "single"

        orig_yaw = be.objects.get("vmf:10").angles[1]
        d0 = be.history.undo_depth
        for val in (60.0, 75.0, 90.0, 110.0, 135.0):
            panel.kv_editor.spin_yaw.setValue(val)
        assert be.objects.get("vmf:10").angles[1] == pytest.approx(135.0)
        panel.kv_editor.spin_yaw.editingFinished.emit()
        app.processEvents()
        assert be.history.undo_depth == d0 + 1
        win._undo()
        assert be.objects.get("vmf:10").angles[1] == pytest.approx(orig_yaw)
        assert be.history.undo_depth == d0

        # Drag away and drag back to exact original before editingFinished -> 0 Undo steps added
        panel.kv_editor.spin_yaw.setValue(180.0)
        panel.kv_editor.spin_yaw.setValue(orig_yaw)
        panel.kv_editor.spin_yaw.editingFinished.emit()
        app.processEvents()
        assert be.history.undo_depth == d0

        # D) Multi-Selection -> "multi" context (Batch Edit)
        pres.on_objects_selected(("vmf:10", "vmf:11"))
        app.processEvents()
        assert panel.scene_tab.active_context_mode == "multi"

        # E) Atmosphere live preview + 1-Undo coalescing
        d0 = be.history.undo_depth
        orig_pitch = resolve_vmf_atmosphere(be).sun_pitch
        for p_val in (-40.0, -35.0, -28.0, -20.0):
            panel.atmosphere_panel.sun_pitch_spin.setValue(p_val)
        assert resolve_vmf_atmosphere(be).sun_pitch == pytest.approx(-20.0)
        panel.atmosphere_panel.sun_pitch_spin.editingFinished.emit()
        app.processEvents()
        assert be.history.undo_depth == d0 + 1
        win._undo()
        assert resolve_vmf_atmosphere(be).sun_pitch == pytest.approx(orig_pitch)

        # F) Zone & Route context switch + live preview & 1-Undo coalescing (stays in zone_route mode while editing)
        pres.on_object_selected(None)
        pres.on_block_zone_box(-256.0, -256.0, 256.0, 256.0, 64.0, False)
        pres.on_route_finished(((-512.0, 0.0), (512.0, 0.0)))
        app.processEvents()

        zri = panel.zone_route_inspector
        zri.zones_list.setCurrentRow(0)
        app.processEvents()
        assert panel.scene_tab.active_context_mode == "zone_route"

        d0 = be.history.undo_depth
        orig_z_max = be.overlay.block_volumes()[0].bounds_max[2]
        for z_val in (320.0, 448.0, 576.0):
            zri.zone_z_max_spin.setValue(z_val)
        assert be.overlay.block_volumes()[0].bounds_max[2] == pytest.approx(576.0)
        zri.zone_z_max_spin.editingFinished.emit()
        app.processEvents()
        assert be.history.undo_depth == d0 + 1
        assert panel.scene_tab.active_context_mode == "zone_route"
        win._undo()
        assert be.overlay.block_volumes()[0].bounds_max[2] == pytest.approx(orig_z_max)

        zri.routes_list.setCurrentRow(0)
        app.processEvents()
        d0 = be.history.undo_depth
        orig_width = be.overlay.routes[0].width_hu
        for w_val in (480.0, 640.0, 768.0):
            zri.route_width_spin.setValue(w_val)
        assert be.overlay.routes[0].width_hu == pytest.approx(768.0)
        zri.route_width_spin.editingFinished.emit()
        app.processEvents()
        assert be.history.undo_depth == d0 + 1
        win._undo()
        assert be.overlay.routes[0].width_hu == pytest.approx(orig_width)

        # Back button returns from zone_route context to empty overview
        panel.scene_tab.zone_route_back_btn.click()
        assert panel.scene_tab.active_context_mode == "empty"

        # G) Procedural Foliage Zone live preview + 1-Undo coalescing
        pres.on_create_center_zone()
        app.processEvents()
        assert panel.scene_tab.zones_list.count() == 1
        d0 = be.history.undo_depth
        orig_density = be.overlay.procedural_zones[0].density
        for dens in (1.4, 1.8, 2.2):
            panel.scene_tab.zone_density_spin.setValue(dens)
        assert be.overlay.procedural_zones[0].density == pytest.approx(2.2)
        panel.scene_tab.zone_density_spin.editingFinished.emit()
        app.processEvents()
        assert be.history.undo_depth == d0 + 1
        win._undo()
        assert be.overlay.procedural_zones[0].density == pytest.approx(orig_density)

        # H) Rebase Warning Banner in Check Tab
        assert panel.check_tab.rebase_banner.isHidden() is True
        be._reconciliation = OverlayReconciliation(
            sha256_matches=False,
            expected_sha256="deadbeef",
            actual_sha256=be.base_data.source_vmf_sha256,
            conflicts=(OverlayConflict(hammer_id=999, op="move", reason="missing"),),
            warnings=(),
            applied_override_count=0,
        )
        panel.check_tab.set_scene(be, sc.analysis_report)
        assert panel.check_tab.rebase_banner.isHidden() is False
        assert "1 Hammer ID conflict" in panel.check_tab.rebase_banner_label.text()

        # I) VMF-mode drawer & tab-switch anti-jump geometry check (0px horizontal shift)
        win.resize(1280, 800)
        win.show()
        app.processEvents()
        vmf_win_w = win.width()
        vmf_vp_w = win.map_stack.width()
        vmf_side_w = win.right_splitter.width()
        for tab_idx in range(4):
            win.workflow_tabs.setCurrentIndex(tab_idx)
            app.processEvents()
            assert win.width() == vmf_win_w
            assert win.map_stack.width() == vmf_vp_w
            assert win.right_splitter.width() == vmf_side_w
        for drawer in (
            panel.scene_tab.procedural_zones_drawer,
            panel.world_style_tab.slope_alpha_drawer,
            panel.world_style_tab.inspection_layers_drawer,
            panel.check_tab.analysis_drawer,
        ):
            drawer.set_expanded(True, persist=False)
            assert drawer.minimumSizeHint().width() == 0
        app.processEvents()
        assert win.width() == vmf_win_w
        assert win.map_stack.width() == vmf_vp_w
        assert win.right_splitter.width() == vmf_side_w
        for drawer in (
            panel.scene_tab.procedural_zones_drawer,
            panel.world_style_tab.slope_alpha_drawer,
            panel.world_style_tab.inspection_layers_drawer,
            panel.check_tab.analysis_drawer,
        ):
            drawer.set_expanded(False, persist=False)
        app.processEvents()
        assert win.width() == vmf_win_w
        assert win.map_stack.width() == vmf_vp_w
        assert win.right_splitter.width() == vmf_side_w

        # J) Mode banner [✕ Back to Project] guards unsaved VMF overlay edits, then returns cleanly on Discard
        assert win.session.is_vmf_overlay_dirty is True
        win._confirm_discard_for_mode = lambda _m: False  # type: ignore[method-assign]
        win.vmf_mode_banner.close_button.click()
        app.processEvents()
        assert win.session.is_vmf_overlay_mode is True

        win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
        win.vmf_mode_banner.close_button.click()
        app.processEvents()
        assert win.session.is_vmf_overlay_mode is False
        assert win.vmf_mode_banner.isHidden() is True
        assert _tab_titles(win) == ["Map", "World & Style", "Check", "Build"]
    finally:
        win.close()


# ---------------------------------------------------------------------- 4. OverlayHistory Preview Interruption Guard


def test_overlay_history_preview_interruption_preserves_distinct_undo_baselines() -> None:
    """Direct OverlayHistory checks: mismatched transaction keys, push(), undo(), and mark_saved()."""

    base = VmfOverlayDocument(source_vmf="demo.vmf", source_vmf_sha256="abc")
    doc_a = base.with_entity_move(10, origin=(10.0, 0.0, 0.0), angles=(0.0, 90.0, 0.0))
    doc_b = doc_a.with_entity_move(11, origin=(20.0, 0.0, 0.0), angles=(0.0, 180.0, 0.0))
    doc_c = doc_b.with_entity_delete(12)

    # 1) Preview A interrupted by preview B with a different transaction_key commits A first
    hist = OverlayHistory(base)
    hist.preview(doc_a, transaction_key="move:vmf:10")
    assert hist.has_active_preview is True
    assert hist.active_preview_key == "move:vmf:10"
    assert hist.undo_depth == 1

    hist.preview(doc_b, transaction_key="move:vmf:11")
    assert hist.has_active_preview is True
    assert hist.active_preview_key == "move:vmf:11"
    assert hist.undo_depth == 2

    # 2) Unrelated discrete commit(doc_c) commits preview B first, then pushes C separately
    hist.commit(doc_c)
    assert hist.has_active_preview is False
    assert hist.undo_depth == 3
    assert hist.undo() == doc_b
    assert hist.undo() == doc_a
    assert hist.undo() == base

    # 3) Direct push() while preview is open commits preview instead of dropping its checkpoint
    hist2 = OverlayHistory(base)
    hist2.preview(doc_a, transaction_key="move:vmf:10")
    hist2.push(doc_b)
    assert hist2.has_active_preview is False
    assert hist2.undo_depth == 2
    assert hist2.undo() == doc_a
    assert hist2.undo() == base

    # 4) Drag-back no-op preview interrupted by push() adds zero phantom steps
    hist3 = OverlayHistory(base)
    hist3.preview(doc_a, transaction_key="move:vmf:10")
    hist3.preview(base, transaction_key="move:vmf:10")
    assert hist3.undo_depth == 0
    hist3.push(doc_b)
    assert hist3.undo_depth == 1
    assert hist3.undo() == base

    # 5) mark_saved() mid-preview seals the preview cleanly with undoable baseline
    hist4 = OverlayHistory(base)
    hist4.preview(doc_a, transaction_key="move:vmf:10")
    assert hist4.is_dirty is True
    hist4.mark_saved()
    assert hist4.has_active_preview is False
    assert hist4.is_dirty is False
    assert hist4.undo_depth == 1
    assert hist4.undo() == base
    assert hist4.is_dirty is True


def test_vmf_open_preview_interrupted_by_selection_tab_mode_undo_and_save(tmp_path: Path) -> None:
    """End-to-end UI regression for interrupting uncommitted live previews via selection, tab/mode, Ctrl+Z & Ctrl+S."""

    from ui.tools import EditorTool

    app = _qapp()
    vmf_path = _write_studio_test_vmf(tmp_path / "emp_preview_interrupt.vmf")
    win = MainWindow(ProjectController(new_project_state(map_name="emp_proc")), game_dir=None)
    try:
        pres = win._vmf_presenter
        assert pres.open_vmf_scene(vmf_path, use_disk_cache=False) is True
        pres.wait_for_io()
        app.processEvents()

        panel = win.vmf_inspector_panel
        be = win.scene_controller.vmf_backend
        assert be is not None

        # --- 1) Ctrl+Z mid-preview starting from undo_depth == 0 ---
        pres.on_object_selected("vmf:10")
        app.processEvents()
        assert be.history.undo_depth == 0
        assert win._actions["undo"].isEnabled() is False

        orig_yaw_10 = be.objects.get("vmf:10").angles[1]
        panel.kv_editor.spin_yaw.setValue(135.0)  # live preview only, NO editingFinished
        assert be.history.has_active_preview is True
        assert be.objects.get("vmf:10").angles[1] == pytest.approx(135.0)
        assert win._actions["undo"].isEnabled() is True
        assert win._actions["redo"].isEnabled() is False

        # Trigger real Ctrl+Z QAction mid-preview
        win._actions["undo"].trigger()
        app.processEvents()
        assert be.history.has_active_preview is False
        assert be.objects.get("vmf:10").angles[1] == pytest.approx(orig_yaw_10)
        assert panel.kv_editor.spin_yaw.value() == pytest.approx(orig_yaw_10)
        assert win._actions["redo"].isEnabled() is True

        # Redo restores the previewed angle cleanly, then undo back to clean baseline
        win._actions["redo"].trigger()
        app.processEvents()
        assert be.objects.get("vmf:10").angles[1] == pytest.approx(135.0)
        win._actions["undo"].trigger()
        app.processEvents()
        assert be.history.undo_depth == 0

        # --- 2) Selection change mid-preview seals vmf:10 before vmf:11 begins ---
        orig_yaw_11 = be.objects.get("vmf:11").angles[1]
        panel.kv_editor.spin_yaw.setValue(95.0)  # live preview on vmf:10, NO editingFinished
        assert be.history.has_active_preview is True

        pres.on_object_selected("vmf:11")
        app.processEvents()
        assert be.history.has_active_preview is False
        assert be.history.undo_depth == 1
        assert be.objects.get("vmf:10").angles[1] == pytest.approx(95.0)

        panel.kv_editor.spin_yaw.setValue(250.0)  # live preview on vmf:11
        panel.kv_editor.spin_yaw.editingFinished.emit()
        app.processEvents()
        assert be.history.undo_depth == 2

        # Undo once reverts ONLY vmf:11; vmf:10 stays at 95°
        win._actions["undo"].trigger()
        app.processEvents()
        assert be.objects.get("vmf:11").angles[1] == pytest.approx(orig_yaw_11)
        assert be.objects.get("vmf:10").angles[1] == pytest.approx(95.0)
        # Undo twice reverts vmf:10 cleanly to original baseline
        win._actions["undo"].trigger()
        app.processEvents()
        assert be.objects.get("vmf:10").angles[1] == pytest.approx(orig_yaw_10)
        assert be.history.undo_depth == 0

        # --- 3) Tab switch & Tool switch mid-preview seal distinct undo steps ---
        orig_pitch = resolve_vmf_atmosphere(be).sun_pitch
        win.workflow_tabs.setCurrentIndex(1)  # World & Style
        app.processEvents()
        panel.atmosphere_panel.sun_pitch_spin.setValue(-18.0)  # live preview, NO editingFinished
        assert be.history.has_active_preview is True

        win.workflow_tabs.setCurrentIndex(0)  # Switch back to Scene tab mid-preview
        app.processEvents()
        assert be.history.has_active_preview is False
        assert be.history.undo_depth == 1
        assert resolve_vmf_atmosphere(be).sun_pitch == pytest.approx(-18.0)

        # Immediately start another live preview (Empires tickets) and interrupt with tool switch
        pres.on_object_selected(None)
        app.processEvents()
        panel.empires_panel.be_tickets_spin.setValue(333)  # live preview, NO editingFinished
        assert be.history.has_active_preview is True
        win.map_editor.set_tool(EditorTool.PROP)
        app.processEvents()
        assert be.history.has_active_preview is False
        assert be.history.undo_depth == 2
        assert win.workspace.vmf_editing.empires.read_map_setup().params.be_tickets == 333

        # Undo restores Empires tickets ONLY, leaving Atmosphere pitch intact
        win._actions["undo"].trigger()
        app.processEvents()
        assert win.workspace.vmf_editing.empires.read_map_setup().params.be_tickets == 200
        assert resolve_vmf_atmosphere(be).sun_pitch == pytest.approx(-18.0)
        win._actions["undo"].trigger()
        app.processEvents()
        assert resolve_vmf_atmosphere(be).sun_pitch == pytest.approx(orig_pitch)

        # --- 4) Ctrl+S (Save) mid-preview commits cleanly, writes previewed state, and keeps Undo intact ---
        pres.on_object_selected("vmf:10")
        app.processEvents()
        d_before_save = be.history.undo_depth
        panel.kv_editor.spin_yaw.setValue(215.0)  # live preview, NO editingFinished
        assert be.history.has_active_preview is True
        assert win.scene_controller.is_overlay_dirty is True

        win._actions["save"].trigger()
        app.processEvents()
        assert be.history.has_active_preview is False
        assert win.scene_controller.is_overlay_dirty is False
        assert be.history.undo_depth == d_before_save + 1
        assert be.objects.get("vmf:10").angles[1] == pytest.approx(215.0)
        sidecar_path = win.scene_controller.sidecar_path
        assert sidecar_path is not None and sidecar_path.is_file()

        # Late editingFinished after Save must be a clean no-op
        panel.kv_editor.spin_yaw.editingFinished.emit()
        app.processEvents()
        assert be.history.undo_depth == d_before_save + 1

        # Ctrl+Z after Save reverts cleanly to original angle and marks dirty again
        win._actions["undo"].trigger()
        app.processEvents()
        assert be.objects.get("vmf:10").angles[1] == pytest.approx(orig_yaw_10)
        assert win.scene_controller.is_overlay_dirty is True

        # --- 5) Zone row switch mid-preview commits zone 0 before zone 1 ---
        pres.on_object_selected(None)
        pres.on_block_zone_box(-256.0, -256.0, 0.0, 0.0, 64.0, False)
        pres.on_block_zone_box(64.0, 64.0, 256.0, 256.0, 64.0, False)
        app.processEvents()
        zri = panel.zone_route_inspector
        zri.zones_list.setCurrentRow(0)
        app.processEvents()
        vol0_id = zri.selected_zone_id
        assert vol0_id is not None
        d_zone = be.history.undo_depth
        zri.zone_z_max_spin.setValue(512.0)  # live preview on zone 0
        assert be.history.has_active_preview is True
        zri.zones_list.setCurrentRow(1)  # switch to zone 1 mid-preview
        app.processEvents()
        assert be.history.has_active_preview is False
        assert be.history.undo_depth == d_zone + 1
        vol0_after = next(v for v in be.overlay.block_volumes() if v.volume_id == vol0_id)
        assert vol0_after.bounds_max[2] == pytest.approx(512.0)
    finally:
        win.close()


def test_modern_studio_sidebar_layout_outliner_void_guard_and_inspector_ergonomics(tmp_path: Path) -> None:
    """Guard modern sidebar layout: zero black void in Expert mode, segmented Scene switcher, R/G/B 2-row transform, KV priority & zero clipping."""
    app = _qapp()
    vmf_path = _write_studio_test_vmf(tmp_path / "emp_modern_sidebar.vmf")
    extra_ent = (
        '\nentity\n{\n'
        '\t"id" "1801"\n'
        '\t"classname" "prop_dynamic_override"\n'
        '\t"origin" "-6136 -11186 136"\n'
        '\t"angles" "-1.9 75 0.5"\n'
        '\t"model" "models/lostcoast/props_wasteland/boat_wooden03a.mdl"\n'
        '\t"solid" "6"\n'
        '\t"skin" "0"\n'
        '\t"fademindist" "-1"\n'
        '\t"mindxlevel" "0"\n'
        '\t"maxdxlevel" "0"\n'
        '\t"spawnflags" "0"\n'
        '}\n'
    )
    vmf_path.write_text(vmf_path.read_text(encoding="utf-8") + extra_ent, encoding="utf-8")

    win = MainWindow(ProjectController(new_project_state(map_name="emp_sidebar_ui")), game_dir=None, settings=None)
    win.resize(1600, 960)
    win.show()
    app.processEvents()
    try:
        # Full-width expanding Studio tabs & escaped Command Palette search pill
        assert win.workflow_tabs.tabBar().expanding() is True
        assert "&&" in win._actions["command_palette"].iconText()

        pres = win._vmf_presenter
        assert pres.open_vmf_scene(vmf_path, use_disk_cache=False) is True
        pres.wait_for_io()
        win.set_expert_mode(True)
        app.processEvents()

        st = win.vmf_inspector_panel.scene_tab
        ol = st.outliner_panel
        kv = st.kv_editor

        # Zero nested tab bar inside VmfSceneTabWidget
        assert ol.tabs.tabBar().isHidden() is True

        # Switch to Outliner in Expert mode -> count label stays compact (no black void!), list stays tall & visible
        st.set_scene_view_mode("outliner")
        app.processEvents()
        assert st.active_scene_view_mode == "outliner"
        assert ol.outliner_count_label.height() <= 36
        assert ol.entity_list.height() >= 200
        assert ol.entity_list.count() > 0

        # Quick role filter chips stay synced with role_combo
        ol.role_chips["prop"].click()
        app.processEvents()
        assert ol.role_combo.currentData() == "prop"
        assert ol.visible_outliner_items() and all(it.kind == "prop" for it in ol.visible_outliner_items())
        ol.role_chips["all"].click()
        app.processEvents()
        assert ol.role_combo.currentData() == "all"

        # Viewport selection auto-switches Scene tab back to Inspector
        pres.on_object_selected("vmf:1801")
        app.processEvents()
        assert st.active_scene_view_mode == "inspector"
        assert st.active_context_mode == "single"
        assert kv.entity_title_label.text() == "boat_wooden03a"

        # Clean 2-row 3-axis Transform grid (Position X/Y/Z on row 0, Rotation P/Y/R on row 1)
        assert kv.spin_x.y() == kv.spin_y.y() == kv.spin_z.y()
        assert kv.spin_pitch.y() == kv.spin_yaw.y() == kv.spin_roll.y()
        assert kv.spin_pitch.y() > kv.spin_x.y()

        # Zero clipping on inline KV reset button
        assert kv.kv_reset_btn.geometry().right() <= kv.width()

        # Smart KeyValue prioritization: mapper-essential keys before mindxlevel/maxdxlevel
        ordered_keys = [r.key.lower() for r in kv.current_kv_rows()]
        assert ordered_keys.index("model") < ordered_keys.index("maxdxlevel")
        assert ordered_keys.index("solid") < ordered_keys.index("mindxlevel")
        assert ordered_keys.index("fademindist") < ordered_keys.index("maxdxlevel")

        # Entity with 0 outputs keeps Entity I/O drawer cleanly collapsed
        assert st.io_drawer.is_expanded is False
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()
        app.processEvents()
