"""Tests for AP 15b: 8-group left rail, multi-open expandable sub-modes, icons, chevrons & gating."""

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

    inspect_spec = next(spec for spec in TOOL_GROUPS if spec.group_id is ToolGroupId.INSPECT)
    assert [sub.label for sub in inspect_spec.submodes] == ["Measure", "Build Check", "Artillery"]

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


def test_left_rail_chevrons_sub_icons_toggle_mirror_multi_open_and_flyout(app: QApplication) -> None:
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

        # 1) Exact 8 core groups, escaped '&', chevrons on 3 groups, shortcut letters on 5 single tools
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
        assert set(rail.chevron_buttons.keys()) == {
            ToolGroupId.BASES_BUILDINGS,
            ToolGroupId.ROUTES,
            ToolGroupId.INSPECT,
        }
        assert set(rail.key_labels.keys()) == {
            ToolGroupId.SELECT,
            ToolGroupId.PROPS,
            ToolGroupId.SCULPT,
            ToolGroupId.PAINT_TEX,
            ToolGroupId.ZONES,
        }
        assert {gid: lbl.text() for gid, lbl in rail.key_labels.items()} == {
            ToolGroupId.SELECT: "V",
            ToolGroupId.PROPS: "O",
            ToolGroupId.SCULPT: "T",
            ToolGroupId.PAINT_TEX: "K",
            ToolGroupId.ZONES: "Z",
        }
        for btn in rail.findChildren(QAbstractButton):
            assert _UNESCAPED_AMP_RE.search(btn.text()) is None, (
                f"Unescaped Qt mnemonic '&' in tool rail button text: {btn.text()!r}"
            )

        # Every sub-mode button uses a 14px vector icon + left-aligned ToolButtonTextBesideIcon
        for drawer in rail.submode_drawers.values():
            for sub_btn in drawer.submode_buttons.values():
                assert sub_btn.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextBesideIcon
                assert not sub_btn.icon().isNull()
                assert sub_btn.iconSize().width() == 14

        # No redundant bottom ActiveToolBanner; Guide sits cleanly in QStatusBar
        assert not hasattr(win, "active_tool_banner")
        assert win.status_guide_button.isVisible()
        assert win.status_guide_button.parent() is win.statusBar()
        assert bar2d.isVisible() is True
        assert bar2d.idle_hint_label.isVisible() is True
        assert all(not drawer.isVisible() for drawer in rail.submode_drawers.values())
        assert all(chev.property("chevron") == "›" for chev in rail.chevron_buttons.values())

        bases_drawer = rail.submode_drawers[ToolGroupId.BASES_BUILDINGS]
        routes_drawer = rail.submode_drawers[ToolGroupId.ROUTES]
        inspect_drawer = rail.submode_drawers[ToolGroupId.INSPECT]

        # 2) Open Bases & Buildings: parent header uses calm expandedParent style; Base + [BE | NF] active
        rail.group_buttons[ToolGroupId.BASES_BUILDINGS].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.BE_BASE
        assert bases_drawer.isVisible() is True
        assert rail.chevron_buttons[ToolGroupId.BASES_BUILDINGS].property("chevron") == "⌄"
        assert rail.group_buttons[ToolGroupId.BASES_BUILDINGS].property("expandedParent") is True
        assert bases_drawer.submode_buttons["base"].isChecked()
        assert bases_drawer.team_frame is not None and bases_drawer.team_frame.isVisible()
        assert bases_drawer.team_buttons["BE"].isChecked()
        assert bar2d.isVisible() is True
        assert bar2d.base_starter_options.isVisible() is True
        assert "BE base" in win.statusBar().currentMessage()

        bases_drawer.team_buttons["NF"].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.NF_BASE
        assert bases_drawer.team_buttons["NF"].isChecked()
        assert bar2d.isVisible() is True
        assert bar2d.base_starter_options.isVisible() is True

        bases_drawer.submode_buttons["structures"].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.STRUCTURE
        assert bar2d.isVisible() is True
        assert bar2d.structure_container.isVisible()
        assert bases_drawer.team_frame.isVisible()

        bases_drawer.submode_buttons["build_plot"].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.BUILD_PLOT
        assert bases_drawer.team_frame.isVisible() is False
        assert bar2d.isVisible() is True
        assert bar2d.plot_container.isVisible()

        # 3) Second click on active group header collapses drawer WITHOUT losing Build Plot & mirrors sub-icon!
        rail.group_buttons[ToolGroupId.BASES_BUILDINGS].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.BUILD_PLOT
        assert bases_drawer.isVisible() is False
        assert rail.chevron_buttons[ToolGroupId.BASES_BUILDINGS].property("chevron") == "›"
        assert rail.group_buttons[ToolGroupId.BASES_BUILDINGS].property("expandedParent") is False
        assert rail.header_icon_tool(ToolGroupId.BASES_BUILDINGS) is EditorTool.BUILD_PLOT
        assert "Build Plot" in rail.group_buttons[ToolGroupId.BASES_BUILDINGS].toolTip()

        # Clicking active group header again re-expands it
        rail.group_buttons[ToolGroupId.BASES_BUILDINGS].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.BUILD_PLOT
        assert bases_drawer.isVisible() is True
        assert rail.group_buttons[ToolGroupId.BASES_BUILDINGS].property("expandedParent") is True

        # 4) Independent multi-open: opening Routes & Inspect keeps Bases & Buildings OPEN (no auto-close!)
        rail.group_buttons[ToolGroupId.ROUTES].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.MAIN_ROUTE
        assert bases_drawer.isVisible() is True
        assert routes_drawer.isVisible() is True
        assert bar2d.isVisible() is True
        assert bar2d.route_track_options.isVisible()
        # Inactive open Bases drawer has no lingering checked highlight
        assert not any(btn.isChecked() for btn in bases_drawer.submode_buttons.values())

        rail.group_buttons[ToolGroupId.INSPECT].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.MEASURE
        assert bases_drawer.isVisible() is True
        assert routes_drawer.isVisible() is True
        assert inspect_drawer.isVisible() is True
        assert inspect_drawer.submode_buttons["build_check"].text().strip() == "Build Check"
        assert bar2d.isVisible() is True
        assert bar2d.idle_hint_label.isVisible() is True

        # Clicking a single tool (Sculpt) leaves all user-opened groups open too!
        rail.group_buttons[ToolGroupId.SCULPT].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.SCULPT
        assert bar2d.isVisible() is True
        assert bases_drawer.isVisible() is True
        assert routes_drawer.isVisible() is True
        assert inspect_drawer.isVisible() is True

        # Clicking a chevron independently collapses ONLY that group without changing current tool
        rail.chevron_buttons[ToolGroupId.ROUTES].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.SCULPT
        assert routes_drawer.isVisible() is False
        assert bases_drawer.isVisible() is True
        assert inspect_drawer.isVisible() is True

        # Esc returns cleanly to SELECT and shows calm idle hint (0px viewport jump)
        QTest.keyClick(ed, Qt.Key.Key_Escape)
        app.processEvents()
        assert ed.current_tool is EditorTool.SELECT
        assert bar2d.isVisible() is True
        assert bar2d.idle_hint_label.isVisible() is True
        assert "Select / move" in win.statusBar().currentMessage()

        # 5) 48px collapsed icon-rail mode: clicking a multi-tool tile opens flyout right beside it
        rail.set_collapsed(True)
        app.processEvents()
        assert all(not drawer.isVisible() for drawer in rail.submode_drawers.values())
        rail.group_buttons[ToolGroupId.INSPECT].click()
        app.processEvents()
        flyout = rail.active_flyout
        assert flyout is not None and flyout.isVisible()
        flyout.drawer.submode_buttons["build_check"].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.BUILDING_VISUALIZER
        assert rail.header_icon_tool(ToolGroupId.INSPECT) is EditorTool.BUILDING_VISUALIZER
        assert not flyout.isVisible()
        assert bar2d.isVisible() is True
        assert bar2d.building_visualizer_widget.isVisible()

        rail.set_collapsed(False)
        app.processEvents()
        assert rail.group_buttons[ToolGroupId.BASES_BUILDINGS].text().strip() == "Bases && Buildings"

        # 6) 3D viewport parity: left rail sub-modes sync 3D & 2D and auto-hide empty 3D bar
        ed.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        vp = win.viewport_3d
        assert vp is not None
        assert vp.current_tool is EditorTool.BUILDING_VISUALIZER
        assert vp.tool_options_bar.isVisible() is True

        inspect_drawer.submode_buttons["measure"].click()
        app.processEvents()
        assert vp.current_tool is EditorTool.MEASURE
        assert ed.current_tool is EditorTool.MEASURE
        assert vp.tool_options_bar.isVisible() is True
        assert vp.tool_options_bar.idle_hint_label.isVisible() is True

        bases_drawer.submode_buttons["base"].click()
        app.processEvents()
        assert vp.current_tool is EditorTool.NF_BASE
        assert ed.current_tool is EditorTool.NF_BASE
        assert vp.tool_options_bar.isVisible() is True
        assert vp.tool_options_bar.base_starter_options.isVisible() is True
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

        assert set(ed.tool_actions.keys()) == set(SIDEBAR_TOOLS)
        for tool in SIDEBAR_TOOLS:
            expected_key = TOOL_INFO[tool][1]
            assert ed.tool_actions[tool].shortcut() == QKeySequence(expected_key)
            assert ed.tool_actions[tool].isEnabled() is True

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

        # Memory check: NF Base (N) -> Paint Tex (K) -> click Bases & Buildings -> returns to NF Base
        ed.tool_actions[EditorTool.NF_BASE].trigger()
        app.processEvents()
        assert bases_drawer.isVisible() is True
        assert bases_drawer.team_buttons["NF"].isChecked()
        ed.tool_actions[EditorTool.TEXTURE_PAINT].trigger()
        app.processEvents()
        assert rail.active_group() is ToolGroupId.PAINT_TEX
        # Bases & Buildings stays open because groups never auto-close!
        assert bases_drawer.isVisible() is True

        rail.group_buttons[ToolGroupId.BASES_BUILDINGS].click()
        app.processEvents()
        assert ed.current_tool is EditorTool.NF_BASE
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
        assert win.expert_mode is False
        assert win.workspace.action_state().allowed_tools is None
        for gid in TOOL_GROUP_ORDER:
            assert win.tool_rail.group_buttons[gid].isEnabled() is True
            assert win.tool_rail.group_buttons[gid].isVisible() is True

        win.map_editor.tool_actions[EditorTool.CURVE_ROUTE].trigger()
        win.map_editor.tool_actions[EditorTool.STRUCTURE].trigger()
        app.processEvents()
        assert win.tool_rail.remembered_tool(ToolGroupId.ROUTES) is EditorTool.CURVE_ROUTE
        assert win.tool_rail.remembered_tool(ToolGroupId.BASES_BUILDINGS) is EditorTool.STRUCTURE

        win.open_vmf_scene(disp_vmf, use_disk_cache=False)
        win.wait_for_pending_io()
        app.processEvents()

        act = win.workspace.action_state()
        assert act.vmf_overlay_active is True
        assert act.allowed_tools is not None
        assert EditorTool.CURVE_ROUTE not in act.allowed_tools
        assert EditorTool.STRUCTURE in act.allowed_tools  # VMF 6b unlocks Structures (U) in VMF mode
        assert EditorTool.TEXTURE_PAINT in act.allowed_tools  # VMF 3b unlocks Paint Tex on displacement VMFs

        rail = win.tool_rail
        bases_drawer = rail.submode_drawers[ToolGroupId.BASES_BUILDINGS]
        routes_drawer = rail.submode_drawers[ToolGroupId.ROUTES]
        assert rail.group_buttons[ToolGroupId.PAINT_TEX].isEnabled() is True
        assert rail.group_buttons[ToolGroupId.SCULPT].isEnabled() is True
        assert rail.group_buttons[ToolGroupId.ROUTES].isEnabled() is True
        assert rail.group_buttons[ToolGroupId.BASES_BUILDINGS].isEnabled() is True

        rail.group_buttons[ToolGroupId.ROUTES].click()
        app.processEvents()
        assert win.map_editor.current_tool is EditorTool.MAIN_ROUTE
        assert routes_drawer.isVisible() is True
        assert routes_drawer.submode_buttons["main_route"].isVisible()
        assert routes_drawer.submode_buttons["side_route"].isVisible()
        assert not routes_drawer.submode_buttons["curve_route"].isVisible()
        assert not routes_drawer.submode_buttons["curve_route"].isEnabled()
        assert win.map_editor.tool_options_bar.isVisible() is True

        rail.group_buttons[ToolGroupId.BASES_BUILDINGS].click()
        app.processEvents()
        assert win.map_editor.current_tool is EditorTool.STRUCTURE
        assert bases_drawer.isVisible() is True
        assert bases_drawer.submode_buttons["structures"].isVisible()
        assert bases_drawer.submode_buttons["structures"].isEnabled()
        assert bases_drawer.submode_buttons["build_plot"].isVisible()

        win.map_editor.tool_actions[EditorTool.CURVE_ROUTE].trigger()
        app.processEvents()
        assert win.map_editor.current_tool is EditorTool.STRUCTURE

        win.set_expert_mode(True)
        app.processEvents()
        assert rail.group_buttons[ToolGroupId.PAINT_TEX].isEnabled() is True
        assert bases_drawer.submode_buttons["structures"].isEnabled() is True
        assert not routes_drawer.submode_buttons["curve_route"].isEnabled()
        win.set_expert_mode(False)
        app.processEvents()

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


def test_vmf_overlay_tool_hints_and_f1_controls_guide(app) -> None:
    """Verify dynamic VMF zone hints, Place Prop (O) fix, and updated F1 guide content."""
    from types import SimpleNamespace
    from PySide6.QtWidgets import QLabel

    from core import MapZoneKind
    from ui.main_window_chrome import format_vmf_overlay_tool_banner_html
    from ui.map_overlay import ControlsGuideDialog

    dummy_bv = SimpleNamespace(current_spec=SimpleNamespace(display_title="Barracks", length_hu=256.0, width_hu=256.0))

    # 1) Place Prop hint uses (O), never legacy (G)
    prop_html = format_vmf_overlay_tool_banner_html(
        EditorTool.PROP,
        is_3d=False,
        tool_options_bar=SimpleNamespace(),
        building_visualizer_state=dummy_bv,
    )
    assert "(O)" in prop_html
    assert "(G)" not in prop_html

    # 2) Dynamic VMF Zones banner reflects zone type, material/entity, Box/Poly, height, team, and damage
    bar_clip_box = SimpleNamespace(
        walkability_vmf_full_height=False,
        walkability_brush_mode="block",
        walkability_zone_kind=MapZoneKind.PLAYER_CLIP,
        walkability_draw_shape="box",
        walkability_zone_team="ALL",
        walkability_zone_damage=200,
        walkability_radius_hu=512.0,
    )
    html_clip = format_vmf_overlay_tool_banner_html(
        EditorTool.WALKABILITY_ZONE,
        is_3d=False,
        tool_options_bar=bar_clip_box,
        building_visualizer_state=dummy_bv,
    )
    assert "Player Clip (Infantry)" in html_clip
    assert "tools/toolsplayerclip" in html_clip
    assert "Box" in html_clip
    assert "Roof → Sky" in html_clip

    bar_bot_poly = SimpleNamespace(
        walkability_vmf_full_height=True,
        walkability_brush_mode="block",
        walkability_zone_kind=MapZoneKind.NAV_AVOID,
        walkability_draw_shape="polygon",
        walkability_zone_team="BE",
        walkability_zone_damage=200,
        walkability_radius_hu=512.0,
    )
    html_bot = format_vmf_overlay_tool_banner_html(
        EditorTool.WALKABILITY_ZONE,
        is_3d=True,
        tool_options_bar=bar_bot_poly,
        building_visualizer_state=dummy_bv,
    )
    assert "Bot Avoid" in html_bot
    assert "func_nav_avoid" in html_bot
    assert "Poly" in html_bot
    assert "Full Height" in html_bot
    assert "Team BE" in html_bot
    assert "polygon vertices" in html_bot

    bar_hurt = SimpleNamespace(
        walkability_vmf_full_height=False,
        walkability_brush_mode="block",
        walkability_zone_kind=MapZoneKind.TRIGGER_HURT,
        walkability_draw_shape="box",
        walkability_zone_team="NF",
        walkability_zone_damage=500,
        walkability_radius_hu=512.0,
    )
    html_hurt = format_vmf_overlay_tool_banner_html(
        EditorTool.WALKABILITY_ZONE,
        is_3d=False,
        tool_options_bar=bar_hurt,
        building_visualizer_state=dummy_bv,
    )
    assert "trigger_hurt" in html_hurt
    assert "500 DMG" in html_hurt
    assert "Team NF" in html_hurt

    # 3) F1 Controls & Tools Guide documents current 2.1.0 workflow and controls
    guide = ControlsGuideDialog()
    try:
        full_text = "\n".join(lbl.text() for lbl in guide.findChildren(QLabel))
        for expected_snippet in (
            "8-group",
            "13 Empires",
            "emp_comm_restrict",
            "func_nav_avoid",
            "func_nav_blocker",
            "Poly",
            "F5",
            "Shift+F5",
            "Ctrl+M",
            "1×–8×",
            "1×–16×",
            "Middle double-click",
            "CV only",
            "Reset Buildings",
        ):
            assert expected_snippet in full_text, f"Missing expected F1 guide snippet: {expected_snippet!r}"
    finally:
        guide.close()

