"""Tests for AP 15b: 8-group left tool rail, inline accordion sub-modes, QStatusBar hint & gating."""

from __future__ import annotations

from pathlib import Path
import re

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractButton, QApplication

from core import GridSampling, ProjectState, generate_terrain
from core.scene import VMF_WAVE1_CAPABILITIES, VMF_WAVE2_CAPABILITIES, VmfOverlaySceneBackend
from tests.test_vmf_sculpt_wave3 import _write_two_tile_disp_vmf
from ui.main_window import MainWindow
from ui.main_window_chrome import sync_workspace_tool_availability
from ui.map_overlay import SIDEBAR_TOOLS, TOOL_INFO, TOOL_SHORT_LABELS, VIEW_3D
from ui.project_controller import ProjectController, new_project_state
from ui.tool_groups import (
    TOOL_GROUPS,
    TOOL_GROUP_ORDER,
    TOOL_TO_GROUP,
    ToolGroupId,
    ToolGroupMemory,
    escape_qt_mnemonic,
    is_group_available,
    tool_group_for,
)
from ui.tools import EditorTool

_UNESCAPED_AMP_RE = re.compile(r"(?<!&)&(?!&)")


@pytest.fixture(scope="module")
def app() -> QApplication:
    existing = QApplication.instance()
    return existing if existing is not None else QApplication([])


def test_tool_groups_model_covers_all_16_sidebar_tools_and_memory_fallback() -> None:
    assert len(TOOL_GROUPS) == 8
    assert [spec.label for spec in TOOL_GROUPS] == [
        "Select",
        "Bases & Buildings",
        "Routes",
        "Props",
        "Sculpt",
        "Paint Tex",
        "Zones",
        "Inspect",
    ]
    assert escape_qt_mnemonic("Bases & Buildings") == "Bases && Buildings"
    assert TOOL_SHORT_LABELS[EditorTool.BUILDING_VISUALIZER] == "Build Check"
    assert set(TOOL_TO_GROUP.keys()) == set(SIDEBAR_TOOLS)
    assert EditorTool.DELETE not in TOOL_TO_GROUP
    assert tool_group_for(EditorTool.DELETE) is None

    # Build Check renamed from confusing old "Buildings" label
    inspect_spec = next(spec for spec in TOOL_GROUPS if spec.group_id is ToolGroupId.INSPECT)
    assert [sub.label for sub in inspect_spec.submodes] == ["Measure", "Build Check", "Artillery"]

    # Session memory + deterministic fallback when remembered sub-mode becomes disallowed
    mem = ToolGroupMemory()
    assert mem.resolve_tool_for_group(ToolGroupId.ROUTES) is EditorTool.MAIN_ROUTE
    mem.record_tool(EditorTool.CURVE_ROUTE)
    assert mem.resolve_tool_for_group(ToolGroupId.ROUTES) is EditorTool.CURVE_ROUTE

    vmf_allowed = frozenset({
        EditorTool.SELECT,
        EditorTool.BE_BASE,
        EditorTool.NF_BASE,
        EditorTool.RESOURCE,
        EditorTool.MAIN_ROUTE,
        EditorTool.SIDE_ROUTE,
        EditorTool.PROP,
        EditorTool.WALKABILITY_ZONE,
        EditorTool.MEASURE,
        EditorTool.BUILDING_VISUALIZER,
        EditorTool.ARTILLERY_RANGE,
    })
    assert mem.resolve_tool_for_group(ToolGroupId.ROUTES, vmf_allowed) is EditorTool.MAIN_ROUTE
    assert is_group_available(ToolGroupId.PAINT_TEX, vmf_allowed) is False
    assert is_group_available(ToolGroupId.SCULPT, vmf_allowed) is False
    assert is_group_available(ToolGroupId.ROUTES, vmf_allowed) is True

    mem.record_tool(EditorTool.STRUCTURE)
    assert mem.resolve_tool_for_group(ToolGroupId.BASES_BUILDINGS, vmf_allowed) is EditorTool.BE_BASE
    assert mem.resolve_active_tool_after_gating_change(EditorTool.TEXTURE_PAINT, vmf_allowed) is EditorTool.SELECT
    assert mem.resolve_active_tool_after_gating_change(EditorTool.CURVE_ROUTE, vmf_allowed) is EditorTool.MAIN_ROUTE


def test_left_rail_ampersand_escaping_inline_accordion_and_bottom_bar_auto_hide(app: QApplication) -> None:
    ctrl = ProjectController(new_project_state())
    ctrl.replace_terrain(generate_terrain(ctrl.state, sampling=GridSampling(17, 17)))
    win = MainWindow(ctrl, settings=None)
    win.resize(1360, 820)
    win.show()
    app.processEvents()
    try:
        rail = win.tool_rail
        ed = win.map_editor
        bar2d = ed.tool_options_bar

        # 1) Exact 8 core groups in canonical order & zero unescaped '&' mnemonics anywhere in left rail
        assert tuple(rail.group_buttons.keys()) == TOOL_GROUP_ORDER
        assert [rail.group_buttons[gid].text().strip() for gid in TOOL_GROUP_ORDER] == [
            "Select",
            "Bases && Buildings",
            "Routes",
            "Props",
            "Sculpt",
            "Paint Tex",
            "Zones",
            "Inspect",
        ]
        for btn in rail.findChildren(QAbstractButton):
            assert _UNESCAPED_AMP_RE.search(btn.text()) is None, (
                f"Unescaped Qt mnemonic '&' in tool rail button text: {btn.text()!r}"
            )

        # No redundant bottom ActiveToolBanner; Guide sits cleanly in QStatusBar
        assert not hasattr(win, "active_tool_banner")
        assert win.status_guide_button.isVisible()
        assert win.status_guide_button.parent() is win.statusBar()

        # At SELECT (unselected): all inline drawers collapsed & bottom tool_options_bar completely hidden
        assert ed.current_tool is EditorTool.SELECT
        assert bar2d.isVisible() is False
        assert all(not drawer.isVisible() for drawer in rail.submode_drawers.values())

        # 2) Bases & Buildings inline accordion + [BE | NF] team toggle; empty parameter bar stays hidden!
        rail.group_buttons[ToolGroupId.BASES_BUILDINGS].click()
        app.processEvents()
        bases_drawer = rail.submode_drawers[ToolGroupId.BASES_BUILDINGS]
        routes_drawer = rail.submode_drawers[ToolGroupId.ROUTES]
        inspect_drawer = rail.submode_drawers[ToolGroupId.INSPECT]

        assert ed.current_tool is EditorTool.BE_BASE
        assert bases_drawer.isVisible() is True
        assert routes_drawer.isVisible() is False
        assert inspect_drawer.isVisible() is False
        assert bases_drawer.submode_buttons["base"].isChecked()
        assert bases_drawer.team_frame is not None and bases_drawer.team_frame.isVisible()
        assert bases_drawer.team_buttons["BE"].isChecked()
        assert bar2d.isVisible() is False
        assert "BE base" in win.statusBar().currentMessage()
        assert "BE base" in win.status_tool_hint_label.text()

        bases_drawer.team_buttons["NF"].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.NF_BASE
        assert rail.active_group() is ToolGroupId.BASES_BUILDINGS
        assert bases_drawer.team_buttons["NF"].isChecked()
        assert bar2d.isVisible() is False
        assert "NF base" in win.statusBar().currentMessage()

        bases_drawer.submode_buttons["structures"].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.STRUCTURE
        assert bar2d.isVisible() is True
        assert bar2d.structure_container.isVisible()
        assert bases_drawer.team_frame.isVisible()
        bases_drawer.team_buttons["BE"].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.STRUCTURE
        assert bases_drawer.active_team == "BE"

        bases_drawer.submode_buttons["base"].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.BE_BASE
        assert bar2d.isVisible() is False

        bases_drawer.submode_buttons["resource"].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.RESOURCE
        assert bar2d.isVisible() is False

        bases_drawer.submode_buttons["build_plot"].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.BUILD_PLOT
        assert bar2d.isVisible() is True
        assert bar2d.plot_container.isVisible()

        # 3) Routes inline accordion: Bases drawer collapses, Routes drawer opens + RouteTrackOptionsWidget visible
        rail.group_buttons[ToolGroupId.ROUTES].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.MAIN_ROUTE
        assert bases_drawer.isVisible() is False
        assert routes_drawer.isVisible() is True
        assert inspect_drawer.isVisible() is False
        assert routes_drawer.submode_buttons["main_route"].isChecked()
        assert bar2d.isVisible() is True
        assert bar2d.route_track_options.isVisible()

        routes_drawer.submode_buttons["side_route"].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.SIDE_ROUTE
        assert bar2d.route_track_options.isVisible()

        routes_drawer.submode_buttons["curve_route"].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.CURVE_ROUTE
        assert bar2d.bend_radius_slider.isVisible()
        assert bar2d.route_track_options.isVisible()

        # 4) Sculpt & Paint Tex show exactly 1 parameter bar and collapse all inline drawers
        rail.group_buttons[ToolGroupId.SCULPT].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.SCULPT
        assert bar2d.isVisible() is True
        assert bar2d.sculpt_container.isVisible()
        assert all(not drawer.isVisible() for drawer in rail.submode_drawers.values())

        rail.group_buttons[ToolGroupId.PAINT_TEX].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.TEXTURE_PAINT
        assert bar2d.isVisible() is True
        assert bar2d.texture_paint_container.isVisible()

        # Esc returns cleanly to SELECT and hides tool_options_bar
        QTest.keyClick(ed, Qt.Key.Key_Escape)
        app.processEvents()
        assert ed.current_tool is EditorTool.SELECT
        assert bar2d.isVisible() is False
        assert "Select / move" in win.statusBar().currentMessage()

        # 5) Inspect inline accordion: Measure hides bottom bar; Build Check & Artillery show their 1 parameter bar
        rail.group_buttons[ToolGroupId.INSPECT].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.MEASURE
        assert inspect_drawer.isVisible() is True
        assert routes_drawer.isVisible() is False
        assert inspect_drawer.submode_buttons["build_check"].text() == "Build Check"
        assert bar2d.isVisible() is False

        inspect_drawer.submode_buttons["build_check"].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.BUILDING_VISUALIZER
        assert bar2d.isVisible() is True
        assert bar2d.building_visualizer_widget.isVisible()

        inspect_drawer.submode_buttons["artillery"].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.ARTILLERY_RANGE
        assert bar2d.isVisible() is True
        assert bar2d.artillery_range_widget.isVisible()

        # Collapsing rail collapses active inline drawer; expanding restores it with escaped ampersand
        rail.set_collapsed(True)
        app.processEvents()
        assert inspect_drawer.isVisible() is False
        rail.set_collapsed(False)
        app.processEvents()
        assert inspect_drawer.isVisible() is True
        assert rail.group_buttons[ToolGroupId.BASES_BUILDINGS].text().strip() == "Bases && Buildings"

        # 6) 3D viewport parity: left inline accordion syncs 3D & 2D and auto-hides empty 3D bar
        ed.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        vp = win.viewport_3d
        assert vp is not None
        assert vp.current_tool is EditorTool.ARTILLERY_RANGE
        assert vp.tool_options_bar.isVisible() is True

        inspect_drawer.submode_buttons["measure"].click()
        app.processEvents()
        assert vp.current_tool is EditorTool.MEASURE
        assert ed.current_tool is EditorTool.MEASURE
        assert vp.tool_options_bar.isVisible() is False

        rail.group_buttons[ToolGroupId.ROUTES].click()
        app.processEvents()
        # Remembered Curve Route from earlier!
        assert vp.current_tool is EditorTool.CURVE_ROUTE
        assert ed.current_tool is EditorTool.CURVE_ROUTE
        assert routes_drawer.isVisible() is True
        assert vp.tool_options_bar.isVisible() is True
        assert vp.tool_options_bar.route_track_options.isVisible()

        routes_drawer.submode_buttons["side_route"].click()
        app.processEvents()
        assert vp.current_tool is EditorTool.SIDE_ROUTE
        assert ed.current_tool is EditorTool.SIDE_ROUTE

        rail.group_buttons[ToolGroupId.BASES_BUILDINGS].click()
        app.processEvents()
        assert vp.current_tool is EditorTool.BUILD_PLOT
        bases_drawer.submode_buttons["base"].click()
        app.processEvents()
        assert vp.current_tool is EditorTool.BE_BASE
        assert vp.tool_options_bar.isVisible() is False
        bases_drawer.team_buttons["NF"].click()
        app.processEvents()
        assert vp.current_tool is EditorTool.NF_BASE
        assert ed.current_tool is EditorTool.NF_BASE
        assert vp.tool_options_bar.isVisible() is False
    finally:
        win.project_controller._saved_state = win.project_controller.document_state
        win._confirm_discard_if_dirty = lambda: True
        win.close()


def test_direct_shortcuts_and_qactions_preserve_submode_routing_and_memory(app: QApplication) -> None:
    win = MainWindow(ProjectController(new_project_state()), settings=None)
    win.resize(1280, 780)
    win.show()
    app.processEvents()
    try:
        ed = win.map_editor
        rail = win.tool_rail
        bases_drawer = rail.submode_drawers[ToolGroupId.BASES_BUILDINGS]

        # Every single one of the 16 fine tools keeps its registered QAction + exact shortcut
        assert set(ed.tool_actions.keys()) == set(SIDEBAR_TOOLS)
        for tool in SIDEBAR_TOOLS:
            expected_key = TOOL_INFO[tool][1]
            assert ed.tool_actions[tool].shortcut() == QKeySequence(expected_key)
            assert ed.tool_actions[tool].isEnabled() is True

        # Triggering direct QActions activates exact sub-tool, highlights owning group & expands its drawer
        for tool, expected_group in (
            (EditorTool.NF_BASE, ToolGroupId.BASES_BUILDINGS),
            (EditorTool.BE_BASE, ToolGroupId.BASES_BUILDINGS),
            (EditorTool.RESOURCE, ToolGroupId.BASES_BUILDINGS),
            (EditorTool.STRUCTURE, ToolGroupId.BASES_BUILDINGS),
            (EditorTool.BUILD_PLOT, ToolGroupId.BASES_BUILDINGS),
            (EditorTool.MAIN_ROUTE, ToolGroupId.ROUTES),
            (EditorTool.SIDE_ROUTE, ToolGroupId.ROUTES),
            (EditorTool.CURVE_ROUTE, ToolGroupId.ROUTES),
            (EditorTool.TEXTURE_PAINT, ToolGroupId.PAINT_TEX),
            (EditorTool.BUILDING_VISUALIZER, ToolGroupId.INSPECT),
            (EditorTool.ARTILLERY_RANGE, ToolGroupId.INSPECT),
            (EditorTool.SELECT, ToolGroupId.SELECT),
        ):
            ed.tool_actions[tool].trigger()
            app.processEvents()
            assert ed.current_tool is tool
            assert rail.active_group() is expected_group
            for gid, drawer in rail.submode_drawers.items():
                assert drawer.isVisible() is (gid is expected_group)

        # Memory check: trigger NF Base (N) -> switch to Paint Tex (K) -> click Bases & Buildings -> returns to NF Base
        ed.tool_actions[EditorTool.NF_BASE].trigger()
        app.processEvents()
        assert bases_drawer.isVisible() is True
        assert bases_drawer.team_buttons["NF"].isChecked()
        ed.tool_actions[EditorTool.TEXTURE_PAINT].trigger()
        app.processEvents()
        assert rail.active_group() is ToolGroupId.PAINT_TEX
        assert bases_drawer.isVisible() is False

        rail.group_buttons[ToolGroupId.BASES_BUILDINGS].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.NF_BASE
        assert bases_drawer.isVisible() is True
        assert bases_drawer.submode_buttons["base"].isChecked()
        assert bases_drawer.team_buttons["NF"].isChecked()
    finally:
        win.project_controller._saved_state = win.project_controller.document_state
        win._confirm_discard_if_dirty = lambda: True
        win.close()


def test_vmf_overlay_and_simple_mode_gating_block_invalid_submodes(app: QApplication, tmp_path: Path) -> None:
    disp_vmf = _write_two_tile_disp_vmf(tmp_path / "disp_gate.vmf")

    win = MainWindow(
        ProjectController(ProjectState(map_name="gate_test", map_width_hu=8192.0, map_height_hu=8192.0)),
        settings=None,
    )
    win.resize(1280, 780)
    win.show()
    app.processEvents()
    try:
        # 1) Simple Mode vs Expert Mode in procedural workspace
        assert win.expert_mode is False
        assert win.workspace.action_state().allowed_tools is None
        for gid in TOOL_GROUP_ORDER:
            assert win.tool_rail.group_buttons[gid].isEnabled() is True
            assert win.tool_rail.group_buttons[gid].isVisible() is True

        # Remember disallowed-in-VMF sub-modes before entering VMF Overlay
        win.map_editor.tool_actions[EditorTool.CURVE_ROUTE].trigger()
        win.map_editor.tool_actions[EditorTool.STRUCTURE].trigger()
        app.processEvents()
        assert win.tool_rail.remembered_tool(ToolGroupId.ROUTES) is EditorTool.CURVE_ROUTE
        assert win.tool_rail.remembered_tool(ToolGroupId.BASES_BUILDINGS) is EditorTool.STRUCTURE

        # 2) Enter Displacement VMF Overlay mode
        win.open_vmf_scene(disp_vmf, use_disk_cache=False)
        win.wait_for_pending_io()
        app.processEvents()

        act = win.workspace.action_state()
        assert act.vmf_overlay_active is True
        assert act.allowed_tools is not None
        assert EditorTool.CURVE_ROUTE not in act.allowed_tools
        assert EditorTool.STRUCTURE not in act.allowed_tools
        assert EditorTool.TEXTURE_PAINT not in act.allowed_tools

        rail = win.tool_rail
        bases_drawer = rail.submode_drawers[ToolGroupId.BASES_BUILDINGS]
        routes_drawer = rail.submode_drawers[ToolGroupId.ROUTES]
        assert rail.group_buttons[ToolGroupId.PAINT_TEX].isEnabled() is False
        assert rail.group_buttons[ToolGroupId.SCULPT].isEnabled() is True
        assert rail.group_buttons[ToolGroupId.ROUTES].isEnabled() is True
        assert rail.group_buttons[ToolGroupId.BASES_BUILDINGS].isEnabled() is True

        # Clicking Routes falls back deterministically from remembered CURVE_ROUTE -> MAIN_ROUTE
        rail.group_buttons[ToolGroupId.ROUTES].click()
        app.processEvents()
        assert win.map_editor.current_tool is EditorTool.MAIN_ROUTE
        assert routes_drawer.isVisible() is True
        assert routes_drawer.submode_buttons["main_route"].isVisible()
        assert routes_drawer.submode_buttons["side_route"].isVisible()
        assert not routes_drawer.submode_buttons["curve_route"].isVisible()
        assert not routes_drawer.submode_buttons["curve_route"].isEnabled()
        # In VMF overlay with no active route drawing, empty bottom tool_options_bar stays hidden!
        assert win.map_editor.tool_options_bar.isVisible() is False

        # Clicking Bases & Buildings falls back deterministically from remembered STRUCTURE -> BE_BASE
        rail.group_buttons[ToolGroupId.BASES_BUILDINGS].click()
        app.processEvents()
        assert win.map_editor.current_tool is EditorTool.BE_BASE
        assert bases_drawer.isVisible() is True
        assert not bases_drawer.submode_buttons["structures"].isVisible()
        assert not bases_drawer.submode_buttons["structures"].isEnabled()
        assert bases_drawer.submode_buttons["build_plot"].isVisible()
        assert win.map_editor.tool_options_bar.isVisible() is False

        # Disabled QActions must NOT jump into disallowed tools
        win.map_editor.tool_actions[EditorTool.CURVE_ROUTE].trigger()
        win.map_editor.tool_actions[EditorTool.STRUCTURE].trigger()
        win.map_editor.tool_actions[EditorTool.TEXTURE_PAINT].trigger()
        app.processEvents()
        assert win.map_editor.current_tool is EditorTool.BE_BASE

        # Toggling Expert Mode in VMF Overlay preserves VMF gating
        win.set_expert_mode(True)
        app.processEvents()
        assert rail.group_buttons[ToolGroupId.PAINT_TEX].isEnabled() is False
        assert not bases_drawer.submode_buttons["structures"].isEnabled()
        win.set_expert_mode(False)
        app.processEvents()

        # 3) Entity-only VMF (VMF_WAVE2_CAPABILITIES): Sculpt & Build Plot also gated off
        be = win.scene_controller.vmf_backend
        assert be is not None
        win.scene_controller._vmf_backend = VmfOverlaySceneBackend(
            be.base_data, capabilities=VMF_WAVE2_CAPABILITIES
        )
        win._refresh()
        app.processEvents()
        assert rail.group_buttons[ToolGroupId.SCULPT].isEnabled() is False
        assert rail.group_buttons[ToolGroupId.PAINT_TEX].isEnabled() is False
        assert not bases_drawer.submode_buttons["build_plot"].isEnabled()
        assert not bases_drawer.submode_buttons["build_plot"].isVisible()
        assert bases_drawer.submode_buttons["base"].isEnabled() is True
        assert bases_drawer.submode_buttons["resource"].isEnabled() is True

        # Read-only VMF (VMF_WAVE1_CAPABILITIES): only Select & Inspect groups enabled
        win.scene_controller._vmf_backend = VmfOverlaySceneBackend(
            be.base_data, capabilities=VMF_WAVE1_CAPABILITIES
        )
        win._refresh()
        app.processEvents()
        assert rail.group_buttons[ToolGroupId.SELECT].isEnabled() is True
        assert rail.group_buttons[ToolGroupId.INSPECT].isEnabled() is True
        assert rail.group_buttons[ToolGroupId.BASES_BUILDINGS].isEnabled() is False
        assert rail.group_buttons[ToolGroupId.ROUTES].isEnabled() is False
        assert rail.group_buttons[ToolGroupId.PROPS].isEnabled() is False
        assert rail.group_buttons[ToolGroupId.ZONES].isEnabled() is False
        assert win.map_editor.current_tool is EditorTool.SELECT

        # 4) Explicit visible_tools gating hides entire groups & falls back cleanly
        win._close_vmf_scene()
        app.processEvents()
        win.map_editor.set_tool(EditorTool.ARTILLERY_RANGE)
        narrow_visible = frozenset({EditorTool.SELECT, EditorTool.MEASURE, EditorTool.MAIN_ROUTE})
        sync_workspace_tool_availability(
            win.tool_rail,
            win.map_editor,
            win.viewport_3d,
            None,
            visible_tools=narrow_visible,
        )
        app.processEvents()
        inspect_drawer = rail.submode_drawers[ToolGroupId.INSPECT]
        assert win.map_editor.current_tool is EditorTool.MEASURE
        assert not rail.group_buttons[ToolGroupId.SCULPT].isVisible()
        assert not rail.group_buttons[ToolGroupId.SCULPT].isEnabled()
        assert rail.group_buttons[ToolGroupId.INSPECT].isVisible()
        assert inspect_drawer.isVisible() is True
        assert not inspect_drawer.submode_buttons["artillery"].isVisible()
        assert not inspect_drawer.submode_buttons["build_check"].isVisible()
    finally:
        win.project_controller._saved_state = win.project_controller.document_state
        win._confirm_discard_if_dirty = lambda: True
        win.close()
