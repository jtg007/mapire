"""Regression tests for the docked studio tool-options bar, contextual Delete, and View menu cleanup."""

from __future__ import annotations

from dataclasses import replace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from core import (
    Base,
    BuildPlot,
    Faction,
    ManualProp,
    Point2D,
    PropZone,
    PropZoneKind,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    SculptKind,
    StructureKind,
    StructurePrefab,
)
from ui.main_window import MainWindow
from ui.project_controller import ProjectController, new_project_state
from ui.theme import apply_theme
from ui.tools import EditorTool, Selection


@pytest.fixture(scope="module")
def app() -> QApplication:
    qapp = QApplication.instance() or QApplication([])
    apply_theme(qapp)
    return qapp


def _populated_controller() -> ProjectController:
    state = new_project_state()
    state = replace(
        state,
        resources=(
            Resource(resource_id="res-1", x=-1200.0, y=-1200.0),
            Resource(resource_id="res-2", x=1200.0, y=1200.0),
        ),
        build_plots=(
            BuildPlot(plot_id="plot-1", x=-600.0, y=600.0, radius_hu=1024.0, faction=Faction.BE),
        ),
        routes=(
            Route(
                route_id="route-1",
                route_type=RouteType.MAIN,
                width_hu=1536.0,
                points=(Point2D(-4000.0, -4000.0), Point2D(0.0, 0.0), Point2D(4000.0, 4000.0)),
            ),
        ),
        manual_props=(
            ManualProp(prop_id="prop-1", kind_id="tree", x=400.0, y=-400.0, variant=0, yaw_degrees=15.0),
            ManualProp(prop_id="prop-2", kind_id="rock_large", x=800.0, y=-400.0, variant=0, yaw_degrees=0.0),
        ),
        prop_zones=(
            PropZone(
                zone_id="zone-1",
                kind=PropZoneKind.FOREST,
                points=(Point2D(-2000.0, 2000.0), Point2D(-1000.0, 2000.0), Point2D(-1500.0, 3000.0)),
            ),
        ),
        structures=(
            StructurePrefab(
                structure_id="struct-1",
                kind=StructureKind.BRIDGE,
                x=0.0,
                y=1500.0,
                yaw_degrees=0.0,
                length_hu=768.0,
                width_hu=448.0,
                height_hu=160.0,
            ),
        ),
    )
    return ProjectController(state)


def test_view_menu_omits_duplicate_fit_props_skybox_while_shortcuts_work(app: QApplication) -> None:
    win = MainWindow(ProjectController(new_project_state()), settings=None)
    try:
        view_actions = [a for a in win.menuBar().actions() if a.text() == "View"]
        assert len(view_actions) == 1
        menu_texts = [a.text() for a in view_actions[0].menu().actions() if not a.isSeparator()]
        assert "Fit Map" not in menu_texts
        assert "Props" not in menu_texts
        assert "Skybox" not in menu_texts
        assert "Empires Game Folder…" in menu_texts
        assert "Expert mode" in menu_texts

        # Window-level shortcut actions remain attached & synced
        assert win._actions["props"] in win.actions()
        assert win._actions["skybox"] in win.actions()
        win._actions["props"].setChecked(False)
        assert win.map_editor.overlay_flags.props is False
        win._actions["skybox"].setChecked(True)
        assert win.map_editor.overlay_flags.skybox is True
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()


def test_delete_removed_from_sidebar_and_shown_contextually_on_selection(app: QApplication) -> None:
    ctrl = _populated_controller()
    win = MainWindow(ctrl, settings=None)
    win.resize(1500, 880)
    win.show()
    app.processEvents()
    try:
        assert EditorTool.DELETE not in win.tool_rail.buttons
        assert EditorTool.DELETE not in win.map_editor.tool_palette.buttons

        bar = win.map_editor.tool_options_bar
        assert not bar.isVisible()

        # Selecting a Base exposes Delete (base deletion is undoable)
        win.map_editor._set_selection(Selection.base("BE"))
        app.processEvents()
        assert bar.delete_selection_button.isVisibleTo(bar)

        # Selecting a Resource shows Selection Identity Chip + Delete button and deletes on click
        win.map_editor._set_selection(Selection.resource("res-1"))
        app.processEvents()
        assert bar.isVisible()
        assert bar.selection_chip.isVisible()
        assert "res-1" in bar.selection_label.text()
        assert bar.delete_selection_button.isVisible()
        assert bar.delete_selection_button.text() == "Delete"

        bar.delete_selection_button.click()
        app.processEvents()
        assert all(r.resource_id != "res-1" for r in ctrl.draft_state.resources)
        assert not bar.isVisible()

        # Selecting a Build Plot, Prop Zone, Structure, Prop, and Route each show Delete
        for sel, expected_substr in (
            (Selection.build_plot("plot-1"), "plot-1"),
            (Selection.prop_zone("zone-1"), "Forest Zone"),
            (Selection.structure("struct-1"), "Bridge"),
            (Selection.prop("prop-1"), "Tree"),
            (Selection.route("route-1"), "route-1"),
        ):
            win.map_editor._set_selection(sel)
            app.processEvents()
            assert bar.isVisible()
            assert bar.delete_selection_button.isVisible()
            assert expected_substr in bar.selection_label.text()

        # Multi-selection shows count on Delete button and deletes all selected items
        win.map_editor._multi_selection = [Selection.prop("prop-1"), Selection.prop("prop-2")]
        win.map_editor._set_selection(Selection.prop("prop-1"), preserve_multi=True)
        app.processEvents()
        assert bar.delete_selection_button.text() == "Delete (2)"
        assert "2 Props" in bar.selection_label.text()
        bar.delete_selection_button.click()
        app.processEvents()
        assert len(ctrl.draft_state.manual_props) == 0

        # Pressing X in Select mode deletes selected plot without switching away from Select
        win.map_editor._set_selection(Selection.build_plot("plot-1"))
        win.map_editor.setFocus()
        app.processEvents()
        QTest.keyClick(win.map_editor, Qt.Key.Key_X)
        app.processEvents()
        assert win.map_editor.current_tool is EditorTool.SELECT
        assert len(ctrl.draft_state.build_plots) == 0
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()


def test_docked_options_bar_never_overlaps_cursor_hud_and_adapts_to_width(app: QApplication) -> None:
    ctrl = _populated_controller()
    win = MainWindow(ctrl, settings=None)
    win.resize(1600, 900)
    win.show()
    app.processEvents()
    try:
        ed = win.map_editor
        bar = ed.tool_options_bar
        ed.set_tool(EditorTool.SCULPT)
        bar._set_sculpt_kind(SculptKind.LOWER)
        ed.cursor_hud.show_text("X +100  Y -200  Z 64 HU")
        ed._position_floating_controls()
        app.processEvents()

        # Flush docked at bottom of MapEditor spanning full width
        assert bar.x() == 0
        assert bar.width() == ed.width()
        assert bar.y() + bar.height() == ed.height()
        # Cursor HUD stays strictly above the docked bar
        assert ed.cursor_hud.geometry().bottom() < bar.geometry().top()
        # Wide viewport shows labeled sculpt segments
        assert bar.sculpt_buttons[SculptKind.LOWER].toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextBesideIcon

        # Narrow viewport automatically switches dense sculpt buttons to icon-only pills
        win.resize(1180, 740)
        app.processEvents()
        assert bar.sculpt_buttons[SculptKind.LOWER].toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
        assert bar._scroll.horizontalScrollBar().maximum() == 0
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()


def test_3d_viewport_docks_options_bar_and_deletes_selection(app: QApplication) -> None:
    ctrl = _populated_controller()
    win = MainWindow(ctrl, settings=None)
    win.resize(1400, 840)
    win.show()
    app.processEvents()
    try:
        vp = win._ensure_viewport_3d()
        bar3d = vp.tool_options_bar
        assert EditorTool.DELETE not in vp.tool_palette.buttons

        vp._set_selection_3d(Selection.resource("res-2"))
        app.processEvents()
        assert bar3d.isVisibleTo(vp)
        assert bar3d.delete_selection_button.isVisibleTo(bar3d)
        assert "res-2" in bar3d.selection_label.text()

        bar3d.delete_selection_button.click()
        app.processEvents()
        assert all(r.resource_id != "res-2" for r in ctrl.draft_state.resources)
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()


def test_base_deletion_2d_and_3d_buttons_shortcuts_multi_select_and_confirm_dialog(
    app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QMessageBox
    from ui.map_overlay import TOOL_INFO

    state = new_project_state(map_width_hu=16384.0, map_height_hu=12288.0)
    state = replace(
        state,
        be_base=Base(Faction.BE, -4096.0, 0.0),
        nf_base=Base(Faction.NF, 4096.0, 0.0),
        resources=(Resource(resource_id="res-1", x=0.0, y=0.0),),
        routes=(
            Route(
                route_id="route-be",
                route_type=RouteType.MAIN,
                width_hu=1024.0,
                points=(Point2D(-4096.0, 0.0), Point2D(0.0, 0.0)),
                start_endpoint=RouteEndpoint.base(Faction.BE),
                end_endpoint=RouteEndpoint.resource("res-1"),
            ),
        ),
    )
    ctrl = ProjectController(state)
    win = MainWindow(ctrl, settings=None)
    win.resize(1500, 880)
    win.show()
    app.processEvents()
    try:
        assert "base" in TOOL_INFO[EditorTool.DELETE][2].lower()
        ed = win.map_editor
        bar = ed.tool_options_bar

        # 2D: Delete button deletes unattached NF base; Undo restores it
        ed._set_selection(Selection.base("NF"))
        app.processEvents()
        assert bar.delete_selection_button.isVisible()
        assert not bar.duplicate_selection_button.isVisible()
        bar.delete_selection_button.click()
        app.processEvents()
        assert ctrl.state.nf_base is None
        ctrl.undo()
        app.processEvents()
        assert ctrl.state.nf_base is not None

        # 2D: Del, Backspace, and X shortcuts each delete NF base
        for key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace, Qt.Key.Key_X):
            ed.set_tool(EditorTool.SELECT)
            ed._set_selection(Selection.base("NF"))
            ed.setFocus()
            app.processEvents()
            QTest.keyClick(ed, key)
            app.processEvents()
            assert ctrl.state.nf_base is None
            ctrl.undo()
            app.processEvents()
            assert ctrl.state.nf_base is not None

        # 2D: Multi-select both bases -> Delete (2), no Duplicate -> deletes both atomically
        ed._multi_selection = [Selection.base("BE"), Selection.base("NF")]
        ed._set_selection(Selection.base("BE"), preserve_multi=True)
        app.processEvents()
        assert bar.selection_label.text() == "2 Bases"
        assert bar.delete_selection_button.text() == "Delete (2)"
        assert not bar.duplicate_selection_button.isVisible()
        bar.delete_selection_button.click()
        app.processEvents()
        assert ctrl.state.be_base is None and ctrl.state.nf_base is None
        assert len(ctrl.state.routes) == 0
        ctrl.undo()
        app.processEvents()
        assert ctrl.state.be_base is not None and ctrl.state.nf_base is not None
        assert len(ctrl.state.routes) == 1

        # 2D: Attached-route confirmation dialog on BE base (Cancel keeps, Yes deletes atomically)
        prompts: list[tuple[str, str]] = []

        def _fake_cancel(_parent, title, body, *_args):
            prompts.append((title, body))
            return QMessageBox.StandardButton.Cancel

        monkeypatch.setattr(QMessageBox, "question", _fake_cancel)
        ed._set_selection(Selection.base("BE"))
        app.processEvents()
        bar.delete_selection_button.click()
        app.processEvents()
        assert len(prompts) == 1
        assert prompts[0][0] == "Delete base with attached routes?"
        assert "BE Base has 1 attached route." in prompts[0][1]
        assert ctrl.state.be_base is not None and len(ctrl.state.routes) == 1

        def _fake_yes(_parent, title, body, *_args):
            prompts.append((title, body))
            return QMessageBox.StandardButton.Yes

        monkeypatch.setattr(QMessageBox, "question", _fake_yes)
        ed.set_tool(EditorTool.DELETE)
        ed._hover_world = Point2D(-4096.0, 0.0)
        ed._hover_selection = Selection.base("BE")
        badge = ed._hover_action_text()
        assert badge is not None and badge[0] == "Click: Delete BE Base"
        ed._delete_at(ed.transform.world_to_screen(Point2D(-4096.0, 0.0)))
        app.processEvents()
        assert ctrl.state.be_base is None and len(ctrl.state.routes) == 0
        ctrl.undo()
        app.processEvents()
        assert ctrl.state.be_base is not None and len(ctrl.state.routes) == 1

        # 3D: Delete button, Backspace shortcut, multi-select, hover HUD, and attached-route confirmation
        vp = win._ensure_viewport_3d()
        vp.set_tool(EditorTool.SELECT)
        bar3d = vp.tool_options_bar
        vp._set_selection_3d(Selection.base("NF"))
        app.processEvents()
        assert bar3d.delete_selection_button.isVisibleTo(bar3d)
        assert not bar3d.duplicate_selection_button.isVisibleTo(bar3d)
        bar3d.delete_selection_button.click()
        app.processEvents()
        assert ctrl.state.nf_base is None
        ctrl.undo()
        app.processEvents()
        assert ctrl.state.nf_base is not None

        # 3D Backspace shortcut when not drawing route deletes selected base
        vp._set_selection_3d(Selection.base("NF"))
        app.processEvents()
        QTest.keyClick(vp.canvas, Qt.Key.Key_Backspace)
        app.processEvents()
        assert ctrl.state.nf_base is None
        ctrl.undo()
        app.processEvents()
        assert ctrl.state.nf_base is not None

        # 3D multi-select deletes both bases
        vp._multi_selection = [Selection.base("BE"), Selection.base("NF")]
        vp._set_selection_3d(Selection.base("BE"), preserve_multi=True)
        app.processEvents()
        vp._delete_selected_3d()
        app.processEvents()
        assert ctrl.state.be_base is None and ctrl.state.nf_base is None
        ctrl.undo()
        app.processEvents()
        assert ctrl.state.be_base is not None and ctrl.state.nf_base is not None

        # 3D EditorTool.DELETE hover HUD formats BE Base and attached-route confirmation deletes BE
        from types import SimpleNamespace

        vp.set_tool(EditorTool.DELETE)
        vp._hover_selection = Selection.base("BE")
        vp._on_hover_probe(SimpleNamespace(x_hu=-4096.0, y_hu=0.0, z_hu=0.0, slope_degrees=0.0, walkable=True))
        assert "Click to delete: BE Base" in vp.cursor_hud.text()

        prompts.clear()
        vp.set_tool(EditorTool.SELECT)
        vp._set_selection_3d(Selection.base("BE"))
        app.processEvents()
        vp._delete_selected_3d()
        app.processEvents()
        assert len(prompts) == 1
        assert prompts[0][0] == "Delete base with attached routes?"
        assert ctrl.state.be_base is None and len(ctrl.state.routes) == 0
        ctrl.undo()
        assert ctrl.state.be_base is not None and len(ctrl.state.routes) == 1
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()
