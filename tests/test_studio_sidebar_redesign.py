"""Domain tests for the Precision Studio right-sidebar redesign (Stages A–D).

Covers:
- Clip-free ``ActivePageStack`` wrap-label & ``LayoutRequest`` geometry (zero clipping,
  zero overlap, compact page height collapse)
- Smart Context-Aware VMF Essential Cards (``prop_static``, ``light_spot``,
  ``emp_resource_point``, ``logic_relay``) with 1-Undo edits & auto-hidden 3D preview toggle
- Direct inline FGD property list (search filter, inline edits, per-row ``↺`` reset, add)
- ``AxisScrubField`` live drag preview + atomic 1-Undo commit + single-click typing + double-click reset
- Selection-First auto-switch in VMF Scene + non-hijacking Cross-Tab ``SelectionContextBanner``
- Contextual ``ProceduralSelectionCard`` in the Procedural ``Map`` tab + Cross-Tab banners
- Segmented ``World & Style`` tabs (Procedural & VMF) + Health/Build Hero Cards
- Removal of ``Expert mode`` button from top toolbar while preserving ``View → Expert mode`` (``Ctrl+E``)
"""

from __future__ import annotations

from pathlib import Path
import textwrap

from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QScrollArea, QToolBar, QVBoxLayout, QWidget

from core import Faction, Point2D, RouteType
from ui.collapsible_drawer import ActivePageStack
from ui.main_window import MainWindow
from ui.project_controller import ProjectController, new_project_state
from ui.studio_controls import AxisScrubField
from ui.theme import apply_theme
from ui.tools import Selection, SelectionKind
from ui.vmf_entity_essential_card import entity_supports_3d_preview


def _qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    return app


def _write_redesign_test_vmf(path: Path) -> Path:
    """Create a compact valid Source VMF with prop, spotlight, resource node, logic relay & brush trigger."""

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
        \t"classname" "light_spot"
        \t"origin" "128 128 256"
        \t"angles" "-45 90 0"
        \t"pitch" "-45"
        \t"_light" "255 210 160 600"
        \t"_inner_cone" "25"
        \t"_cone" "50"
        }
        entity
        {
        \t"id" "12"
        \t"classname" "emp_resource_point"
        \t"origin" "256 -128 64"
        \t"angles" "0 0 0"
        \t"targetname" "res_north"
        \t"resamount" "2"
        }
        entity
        {
        \t"id" "13"
        \t"classname" "logic_relay"
        \t"origin" "0 0 128"
        \t"targetname" "relay_start"
        }
        entity
        {
        \t"id" "14"
        \t"classname" "trigger_multiple"
        \t"origin" "0 -256 96"
        \t"targetname" "trig_bridge"
        \tsolid
        \t{
        \t\t"id" "15"
        \t\tside
        \t\t{
        \t\t\t"id" "20"
        \t\t\t"plane" "(-64 -192 128) (64 -192 128) (64 -320 128)"
        \t\t\t"material" "TOOLS/TOOLSTRIGGER"
        \t\t\t"uaxis" "[1 0 0 0] 0.25"
        \t\t\t"vaxis" "[0 -1 0 0] 0.25"
        \t\t\t"rotation" "0"
        \t\t\t"lightmapscale" "16"
        \t\t\t"smoothing_groups" "0"
        \t\t}
        \t\tside
        \t\t{
        \t\t\t"id" "21"
        \t\t\t"plane" "(-64 -320 64) (64 -320 64) (64 -192 64)"
        \t\t\t"material" "TOOLS/TOOLSTRIGGER"
        \t\t\t"uaxis" "[1 0 0 0] 0.25"
        \t\t\t"vaxis" "[0 -1 0 0] 0.25"
        \t\t\t"rotation" "0"
        \t\t\t"lightmapscale" "16"
        \t\t\t"smoothing_groups" "0"
        \t\t}
        \t\tside
        \t\t{
        \t\t\t"id" "22"
        \t\t\t"plane" "(-64 -192 128) (-64 -192 64) (64 -192 64)"
        \t\t\t"material" "TOOLS/TOOLSTRIGGER"
        \t\t\t"uaxis" "[1 0 0 0] 0.25"
        \t\t\t"vaxis" "[0 0 -1 0] 0.25"
        \t\t\t"rotation" "0"
        \t\t\t"lightmapscale" "16"
        \t\t\t"smoothing_groups" "0"
        \t\t}
        \t\tside
        \t\t{
        \t\t\t"id" "23"
        \t\t\t"plane" "(64 -320 128) (64 -320 64) (-64 -320 64)"
        \t\t\t"material" "TOOLS/TOOLSTRIGGER"
        \t\t\t"uaxis" "[1 0 0 0] 0.25"
        \t\t\t"vaxis" "[0 0 -1 0] 0.25"
        \t\t\t"rotation" "0"
        \t\t\t"lightmapscale" "16"
        \t\t\t"smoothing_groups" "0"
        \t\t}
        \t\tside
        \t\t{
        \t\t\t"id" "24"
        \t\t\t"plane" "(-64 -320 128) (-64 -320 64) (-64 -192 64)"
        \t\t\t"material" "TOOLS/TOOLSTRIGGER"
        \t\t\t"uaxis" "[0 1 0 0] 0.25"
        \t\t\t"vaxis" "[0 0 -1 0] 0.25"
        \t\t\t"rotation" "0"
        \t\t\t"lightmapscale" "16"
        \t\t\t"smoothing_groups" "0"
        \t\t}
        \t\tside
        \t\t{
        \t\t\t"id" "25"
        \t\t\t"plane" "(64 -192 128) (64 -192 64) (64 -320 64)"
        \t\t\t"material" "TOOLS/TOOLSTRIGGER"
        \t\t\t"uaxis" "[0 1 0 0] 0.25"
        \t\t\t"vaxis" "[0 0 -1 0] 0.25"
        \t\t\t"rotation" "0"
        \t\t\t"lightmapscale" "16"
        \t\t\t"smoothing_groups" "0"
        \t\t}
        \t}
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
        \t"fogcolor" "180 195 210"
        \t"fogstart" "2048"
        \t"fogend" "16384"
        \t"farz" "65536"
        }
        """
    )
    path.write_text(text, encoding="utf-8")
    return path


def _new_window() -> MainWindow:
    win = MainWindow(ProjectController(new_project_state()), game_dir=None)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
    return win


def _close_window(win: MainWindow) -> None:
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
    win.close()


def _open_window_with_vmf(tmp_path: Path) -> tuple[MainWindow, dict[str, str]]:
    app = _qapp()
    vmf_path = _write_redesign_test_vmf(tmp_path / "studio_redesign_test.vmf")
    win = _new_window()
    win.resize(1440, 900)
    win.show()
    app.processEvents()
    assert win._vmf_presenter.open_vmf_scene(vmf_path, use_disk_cache=False) is True
    win._vmf_presenter.wait_for_io()
    app.processEvents()
    backend = win.scene_controller.vmf_backend
    assert backend is not None
    by_class = {obj.classname.lower(): obj.object_id for obj in backend.objects.active_objects()}
    return win, by_class


def _pump(app: QApplication, steps: int = 4) -> None:
    for _ in range(steps):
        app.processEvents()


def test_active_page_stack_wraps_long_fgd_description_without_clipping_and_collapses_compact_pages(tmp_path: Path):
    """Multi-line wrapped FGD descriptions never clip or overlap; compact pages collapse cleanly."""
    app = _qapp()
    win, by_class = _open_window_with_vmf(tmp_path)
    try:
        res_id = by_class["emp_resource_point"]
        win._vmf_presenter.on_object_selected(res_id)
        _pump(app, 6)

        kv = win.vmf_inspector_panel.kv_editor
        long_desc = (
            "emp_resource_point — Places an Empires oil/resource node that Refineries extract "
            "resources from over the entire match. Keep a clear flat radius around the node so "
            "Commanders can build Refineries reliably from every angle."
        )
        kv.sel_info_label.setText(long_desc)
        _pump(app, 6)

        lbl_w = kv.sel_info_label.width()
        assert lbl_w > 120
        req_h = kv.sel_info_label.heightForWidth(lbl_w)
        assert kv.sel_info_label.height() >= req_h - 1, (
            f"Wrapped FGD description clipped: actual={kv.sel_info_label.height()} < needed={req_h}"
        )
        assert kv.sel_info_label.geometry().bottom() <= kv.identity_card.rect().bottom()
        # Zero vertical overlap between stacked Precision Studio inspector cards
        assert kv.transform_card.geometry().top() >= kv.identity_card.geometry().bottom()
        assert kv.essential_card.geometry().top() >= kv.transform_card.geometry().bottom()

        # Verify ActivePageStack still collapses compact pages without hidden-page inflation
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        stack = ActivePageStack()
        tall = QWidget()
        tall_lay = QVBoxLayout(tall)
        for i in range(12):
            tall_lay.addWidget(QPushButton(f"Tall Row {i}", tall))
        compact = QWidget()
        compact_lay = QVBoxLayout(compact)
        compact_lay.addWidget(QLabel("Single compact line", compact))
        stack.addWidget(tall)
        stack.addWidget(compact)
        stack.setCurrentIndex(1)
        scroll.setWidget(stack)
        scroll.resize(360, 420)
        scroll.show()
        _pump(app, 4)
        assert stack.sizeHint().height() < 100
        scroll.close()
    finally:
        _close_window(win)


def test_vmf_smart_essential_controls_and_auto_hidden_3d_preview_toggle(tmp_path: Path):
    """Smart Essential Card adapts per entity type, commits 1-Undo edits, and hides 3D toggle on non-visual entities."""
    app = _qapp()
    win, by_class = _open_window_with_vmf(tmp_path)
    try:
        panel = win.vmf_inspector_panel
        scene_tab = panel.scene_tab
        ess = panel.kv_editor.essential_card

        # 1. prop_static -> Prop essentials + 3D preview toggle visible + Foliage Light 1-Undo
        prop_id = by_class["prop_static"]
        win._vmf_presenter.on_object_selected(prop_id)
        _pump(app)
        assert ess.active_mode == "prop"
        assert not scene_tab.preview_3d_toggle_btn.isHidden()

        assert not ess.prop_foliage_switch.isChecked()
        ess.prop_foliage_switch.click()
        _pump(app)
        prop_obj = win.scene_controller.vmf_backend.objects.get(prop_id)
        assert prop_obj is not None
        assert dict(prop_obj.kv).get("disableselfshadowing") == "1"
        assert dict(prop_obj.kv).get("ignorenormals") == "1"

        # Single Ctrl+Z reverts both VRAD foliage keys cleanly
        win._undo()
        _pump(app)
        prop_obj_undone = win.scene_controller.vmf_backend.objects.get(prop_id)
        assert prop_obj_undone is not None
        assert dict(prop_obj_undone.kv).get("disableselfshadowing") != "1"

        # 2. light_spot -> Light essentials + color swatch commit + 1-Undo
        light_id = by_class["light_spot"]
        win._vmf_presenter.on_object_selected(light_id)
        _pump(app)
        assert ess.active_mode == "light"
        assert not ess.light_spot_group.isHidden()
        ess.light_color_swatch.set_rgb(180, 220, 255)
        ess.light_color_swatch.colorCommitted.emit("180 220 255")
        _pump(app)
        light_obj = win.scene_controller.vmf_backend.objects.get(light_id)
        assert light_obj is not None
        assert dict(light_obj.kv).get("_light", "").startswith("180 220 255 ")

        # 3. emp_resource_point -> Gameplay essentials + auto-hidden 3D preview toggle
        res_id = by_class["emp_resource_point"]
        win._vmf_presenter.on_object_selected(res_id)
        _pump(app)
        assert ess.active_mode == "gameplay"
        assert scene_tab.preview_3d_toggle_btn.isHidden()
        assert scene_tab._preview_wrap.isHidden()
        ess.gameplay_name_edit.setText("res_center_oil")
        ess.gameplay_name_edit.editingFinished.emit()
        _pump(app)
        res_obj = win.scene_controller.vmf_backend.objects.get(res_id)
        assert res_obj is not None and dict(res_obj.kv).get("targetname") == "res_center_oil"

        # 4. logic_relay -> no 3D preview; light_environment (directional sun orb) & *brush -> supports 3D preview
        relay_obj = win.scene_controller.vmf_backend.objects.get(by_class["logic_relay"])
        sun_obj = win.scene_controller.vmf_backend.objects.get(by_class["light_environment"])
        assert relay_obj is not None and not entity_supports_3d_preview(relay_obj)
        assert sun_obj is not None and entity_supports_3d_preview(sun_obj)

        win._vmf_presenter.on_object_selected(by_class["logic_relay"])
        _pump(app)
        assert scene_tab.preview_3d_toggle_btn.isHidden()

        win._vmf_presenter.on_object_selected(by_class["light_environment"])
        _pump(app)
        assert not scene_tab.preview_3d_toggle_btn.isHidden()
    finally:
        _close_window(win)


def test_vmf_fgd_property_list_inline_edit_search_reset_and_add(tmp_path: Path):
    """Inline FGD property list supports live search, direct inline editing, per-row ↺ reset & add."""
    app = _qapp()
    win, by_class = _open_window_with_vmf(tmp_path)
    try:
        prop_id = by_class["prop_static"]
        win._vmf_presenter.on_object_selected(prop_id)
        _pump(app)

        kv = win.vmf_inspector_panel.kv_editor
        kv.all_properties_drawer.set_expanded(True, persist=False)
        _pump(app)

        plist = kv.property_list
        all_widgets = plist.row_widgets
        assert len(all_widgets) > 0
        # Live search filters visible rows cleanly
        plist.search_edit.setText("solid")
        _pump(app)
        visible_keys = [k for k, row in plist.row_widgets.items() if not row.isHidden()]
        assert "solid" in visible_keys
        assert len(visible_keys) < len(all_widgets)
        plist.search_edit.setText("")
        _pump(app)

        # Direct inline edit + per-row ↺ reset button
        plist.kv_key_combo.setCurrentText("targetname")
        plist.kv_val_edit.setText("hero_pine_01")
        plist.kv_val_edit.editingFinished.emit()
        _pump(app)
        obj = win.scene_controller.vmf_backend.objects.get(prop_id)
        assert obj is not None and dict(obj.kv).get("targetname") == "hero_pine_01"

        trow = plist.row_widgets.get("targetname")
        assert trow is not None
        assert not trow.reset_button.isHidden()
        trow.reset_button.click()
        _pump(app)
        obj_after_reset = win.scene_controller.vmf_backend.objects.get(prop_id)
        assert obj_after_reset is not None
        assert "targetname" not in dict(obj_after_reset.kv)
    finally:
        _close_window(win)


def test_axis_scrub_field_drag_live_preview_atomic_commit_click_type_and_double_click_reset(tmp_path: Path):
    """AxisScrubField drags live, commits atomically on release, clicks to type, and double-clicks to reset."""
    app = _qapp()
    field = AxisScrubField(
        "X", axis_key="x", minimum=-1000.0, maximum=1000.0, step=16.0, decimals=0, default_value=32.0
    )
    field.setValue(100.0)
    field.resize(140, 28)
    field.show()
    _pump(app)

    previews: list[float] = []
    commits: list[float] = []
    field.valuePreviewed.connect(previews.append)
    field.valueCommitted.connect(commits.append)

    # 1. Mouse drag right by +30 px -> live preview during drag, single commit on release
    p0 = QPointF(40.0, 14.0)
    p1 = QPointF(70.0, 14.0)
    QApplication.sendEvent(
        field,
        QMouseEvent(
            QEvent.Type.MouseButtonPress,
            p0,
            field.mapToGlobal(p0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        ),
    )
    QApplication.sendEvent(
        field,
        QMouseEvent(
            QEvent.Type.MouseMove,
            p1,
            field.mapToGlobal(p1),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        ),
    )
    assert len(previews) >= 1 and field.value() > 100.0
    assert len(commits) == 0
    QApplication.sendEvent(
        field,
        QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            p1,
            field.mapToGlobal(p1),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        ),
    )
    assert len(commits) == 1
    assert commits[0] == field.value()

    # 2. Single-click opens inline text editor & Enter commits typed number
    commits.clear()
    QTest.mouseClick(field, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p0.toPoint())
    _pump(app)
    assert field._inline_editor is not None and not field._inline_editor.isHidden()
    field._inline_editor.setText("256")
    QTest.keyClick(field._inline_editor, Qt.Key.Key_Return)
    _pump(app)
    assert field.value() == 256.0
    assert commits == [256.0]

    # 3. Double-click resets cleanly to default_value (32.0)
    commits.clear()
    QTest.mouseDClick(field, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p0.toPoint())
    _pump(app)
    assert field.value() == 32.0
    assert commits == [32.0]
    field.close()

    # 4. Integrated 1-Undo drag commit on VMF kv_editor.spin_x
    win, by_class = _open_window_with_vmf(tmp_path)
    try:
        prop_id = by_class["prop_static"]
        win._vmf_presenter.on_object_selected(prop_id)
        _pump(app)
        orig_x = win.scene_controller.vmf_backend.objects.get(prop_id).origin[0]
        sx = win.vmf_inspector_panel.kv_editor.spin_x
        sx.setValue(orig_x + 32.0)
        sx.valuePreviewed.emit(orig_x + 32.0)
        sx.setValue(orig_x + 64.0)
        sx.valuePreviewed.emit(orig_x + 64.0)
        sx.valueCommitted.emit(orig_x + 64.0)
        _pump(app)
        moved = win.scene_controller.vmf_backend.objects.get(prop_id)
        assert abs(moved.origin[0] - (orig_x + 64.0)) < 1e-3
        # Single Undo restores the exact pre-drag coordinate
        win._undo()
        _pump(app)
        reverted = win.scene_controller.vmf_backend.objects.get(prop_id)
        assert abs(reverted.origin[0] - orig_x) < 1e-3
    finally:
        _close_window(win)


def test_selection_first_auto_switch_and_cross_tab_selection_banner_vmf(tmp_path: Path):
    """Scene switches Outliner -> Inspector on selection; Tabs 1-3 show non-hijacking SelectionContextBanner."""
    app = _qapp()
    win, by_class = _open_window_with_vmf(tmp_path)
    try:
        panel = win.vmf_inspector_panel
        scene_tab = panel.scene_tab
        prop_id = by_class["prop_static"]
        res_id = by_class["emp_resource_point"]

        # On Tab 0 in Outliner mode, selecting an entity auto-switches to Inspector
        win.workflow_tabs.setCurrentIndex(0)
        scene_tab.set_scene_view_mode("outliner")
        assert scene_tab.active_scene_view_mode == "outliner"
        win._vmf_presenter.on_object_selected(prop_id)
        _pump(app)
        assert scene_tab.active_scene_view_mode == "inspector"

        # On Tabs 1..3, changing selection does NOT hijack the tab, and SelectionContextBanner updates
        for tab_idx, tab_widget in (
            (1, panel.world_style_tab),
            (2, panel.check_tab),
            (3, panel.build_tab),
        ):
            win.workflow_tabs.setCurrentIndex(tab_idx)
            win._vmf_presenter.on_object_selected(res_id)
            _pump(app)
            assert win.workflow_tabs.currentIndex() == tab_idx
            assert not tab_widget.selection_banner.isHidden()
            assert "emp_resource_point" in tab_widget.selection_banner.title_label.text() or "res_north" in tab_widget.selection_banner.title_label.text()

        # Clicking Inspect -> jumps cleanly back to Tab 0 (Scene -> Inspector)
        win.workflow_tabs.setCurrentIndex(2)
        scene_tab.set_scene_view_mode("outliner")
        panel.check_tab.selection_banner.inspect_button.click()
        _pump(app)
        assert win.workflow_tabs.currentIndex() == 0
        assert scene_tab.active_scene_view_mode == "inspector"

        # VMF World & Style segmented switcher + Hero cards on Check & Build
        panel.world_style_tab.set_active_section("materials")
        assert panel.world_style_tab.active_section == "materials"
        panel.world_style_tab.set_active_section("visibility")
        assert panel.world_style_tab.active_section == "visibility"
        panel.world_style_tab.set_active_section("atmosphere")
        assert panel.world_style_tab.active_section == "atmosphere"
        assert panel.check_tab.health_hero_card is not None
        assert panel.build_tab.build_hero_card is not None
    finally:
        _close_window(win)


def test_procedural_selection_card_cross_tab_banner_and_segmented_world_style():
    """Procedural Map tab shows contextual SelectionCard (1-Undo edits) and Tabs 1-3 show SelectionContextBanner."""
    app = _qapp()
    win = _new_window()
    win.resize(1440, 900)
    win.show()
    _pump(app)
    try:
        card = win.terrain_workflow_panel.selection_card
        assert card.isHidden()
        assert win.procedural_world_style_tab.selection_banner.isHidden()
        assert win.procedural_check_tab.selection_banner.isHidden()
        assert win.procedural_build_tab.selection_banner.isHidden()

        # Place BE base, NF base, resource & route
        ctrl = win.project_controller
        ctrl.set_base(Faction.BE, -4096.0, -2048.0)
        ctrl.set_base(Faction.NF, 4096.0, 2048.0)
        ctrl.add_resource(0.0, 0.0)
        ctrl.add_route(RouteType.MAIN, (Point2D(-4096.0, -2048.0), Point2D(4096.0, 2048.0)))
        _pump(app)

        # Select BE base in 2D editor -> SelectionCard appears + Cross-Tab banners show "BE Base"
        be_sel = Selection(SelectionKind.BASE, "BE")
        win.map_editor._set_selection(be_sel)
        _pump(app)
        assert not card.isHidden()
        assert "BE Base" in card.title_label.text()
        assert not win.procedural_world_style_tab.selection_banner.isHidden()
        assert "BE Base" in win.procedural_world_style_tab.selection_banner.title_label.text()

        # Edit base pad radius via Precision Studio card -> 1 Undo step
        old_radius = ctrl.base(Faction.BE).radius_hu
        card.primary_param_field.setValue(2048.0)
        card.primary_param_field.valueCommitted.emit(2048.0)
        _pump(app)
        assert ctrl.base(Faction.BE).radius_hu == 2048.0
        win._undo()
        _pump(app)
        assert ctrl.base(Faction.BE).radius_hu == old_radius

        # World & Style segmented bar switches Textures <-> Sky & Light cleanly
        win.workflow_tabs.setCurrentIndex(1)
        assert win.procedural_world_style_tab.active_section == "textures"
        win.procedural_world_style_tab.set_active_section("sky")
        assert win.procedural_world_style_tab.active_section == "sky"
        # Clicking Inspect -> on banner jumps back to Map tab
        win.procedural_world_style_tab.selection_banner.inspect_button.click()
        _pump(app)
        assert win.workflow_tabs.currentIndex() == 0

        # Check tab Health Hero Card updates cleanly
        assert win.procedural_check_tab.health_hero_card is not None
        assert win.procedural_check_tab.health_badge.text()

        # Clear selection -> card and banners hide cleanly
        win.map_editor._set_selection(None)
        _pump(app)
        assert card.isHidden()
        assert win.procedural_world_style_tab.selection_banner.isHidden()
    finally:
        _close_window(win)


def test_toolbar_has_no_expert_toggle_while_view_menu_and_shortcut_remain_active():
    """Top toolbar omits the redundant Expert mode button while View -> Expert mode (Ctrl+E) works."""
    app = _qapp()
    win = _new_window()
    win.show()
    _pump(app)
    try:
        toolbars = win.findChildren(QToolBar)
        assert toolbars
        top_bar = toolbars[0]
        assert top_bar.widgetForAction(win._actions["expert_mode"]) is None
        assert win.findChild(QWidget, "expertToggle") is None

        # View menu action & Ctrl+E shortcut remain fully functional
        expert_action = win._actions["expert_mode"]
        assert expert_action.shortcut().toString() == "Ctrl+E"
        view_menus = [m for m in win.menuBar().findChildren(QWidget) if getattr(m, "title", lambda: "")() == "View"]
        assert any(expert_action in m.actions() for m in view_menus)

        expert_action.trigger()
        _pump(app)
        assert win.terrain_workflow_panel.expert_mode is True
        assert win.terrain_workflow_panel.advanced_shaping_drawer.is_expanded is True
        expert_action.trigger()
        _pump(app)
        assert win.terrain_workflow_panel.expert_mode is False
        assert win.terrain_workflow_panel.advanced_shaping_drawer.is_expanded is False
    finally:
        _close_window(win)
