"""Regression tests for AP 2: unified SelectionContextBar, inline edits, quick actions, sculpt falloff, and symmetry persistence."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from core import (
    Base,
    BuildPlot,
    Faction,
    HeightField,
    Junction,
    ManualProp,
    Point2D,
    PropMixEntry,
    PropZone,
    PropZoneKind,
    RemoveBase,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    SculptFalloff,
    SculptKind,
    StateValidationError,
    StructureKind,
    StructurePrefab,
    SymmetryMode,
    TerrainMetadata,
    TerrainResult,
    TerrainStyle,
    UpdateBase,
)
from ui.main_window import MainWindow
from ui.map_overlay import VIEW_3D, VIEW_TERRAIN
from ui.project_controller import ProjectController, new_project_state
from ui.theme import apply_theme
from ui.tools import EditorTool, Selection


@pytest.fixture(scope="module")
def app() -> QApplication:
    qapp = QApplication.instance() or QApplication([])
    apply_theme(qapp)
    return qapp


def _make_dummy_terrain(width_hu: float = 16384.0, height_hu: float = 12288.0) -> TerrainResult:
    values = np.full((33, 33), 64.0, dtype=np.float32)
    hf = HeightField(values=values, world_width_hu=width_hu, world_height_hu=height_hu)
    return TerrainResult(
        heightfield=hf,
        style=TerrainStyle.CANYON,
        metadata=TerrainMetadata(min_height_hu=64.0, max_height_hu=64.0),
    )


def _rich_controller(*, with_terrain: bool = False) -> ProjectController:
    state = new_project_state(map_width_hu=16384.0, map_height_hu=12288.0)
    state = replace(
        state,
        be_base=Base(Faction.BE, -5000.0, 0.0, base_height=0.0),
        nf_base=Base(Faction.NF, 5000.0, 0.0, base_height=0.0),
        resources=(
            Resource(resource_id="res-1", x=-2400.0, y=-1600.0, value_multiplier=1.0),
            Resource(resource_id="res-2", x=2400.0, y=1600.0, value_multiplier=1.0),
            Resource(resource_id="res-solo", x=-1200.0, y=2400.0, value_multiplier=1.0),
        ),
        junctions=(
            Junction(junction_id="j-1", x=-1000.0, y=-800.0, base_height=0.0),
        ),
        build_plots=(
            BuildPlot(plot_id="plot-1", x=-2800.0, y=1200.0, radius_hu=1024.0, faction=Faction.BE),
            BuildPlot(plot_id="plot-2", x=2800.0, y=-1200.0, radius_hu=1024.0, faction=Faction.NF),
            BuildPlot(plot_id="plot-solo", x=-600.0, y=-2400.0, radius_hu=1280.0, faction=Faction.BE),
        ),
        routes=(
            Route(
                route_id="route-1",
                route_type=RouteType.MAIN,
                width_hu=1536.0,
                points=(Point2D(-4000.0, -500.0), Point2D(0.0, -500.0), Point2D(4000.0, -500.0)),
            ),
        ),
        manual_props=(
            ManualProp(prop_id="prop-1", kind_id="tree", x=-800.0, y=600.0, variant=0, yaw_degrees=30.0),
            ManualProp(prop_id="prop-2", kind_id="rock_large", x=-500.0, y=600.0, variant=0, yaw_degrees=90.0),
        ),
        prop_zones=(
            PropZone(
                zone_id="zone-1",
                kind=PropZoneKind.FOREST,
                points=(Point2D(-3000.0, -2400.0), Point2D(-2000.0, -2400.0), Point2D(-2500.0, -1600.0)),
                density=1.0,
            ),
            PropZone(
                zone_id="zone-2",
                kind=PropZoneKind.FOREST,
                points=(Point2D(3000.0, 2400.0), Point2D(2000.0, 2400.0), Point2D(2500.0, 1600.0)),
                density=1.0,
            ),
        ),
        structures=(
            StructurePrefab(
                structure_id="struct-1",
                kind=StructureKind.BRIDGE,
                x=-1600.0,
                y=1000.0,
                yaw_degrees=15.0,
                length_hu=768.0,
                width_hu=448.0,
                height_hu=160.0,
            ),
        ),
        terrain_result=_make_dummy_terrain() if with_terrain else None,
    )
    return ProjectController(state)


def test_unified_bottom_bar_eliminates_top_jumping_for_all_inspectors(app: QApplication) -> None:
    ctrl = _rich_controller()
    win = MainWindow(ctrl, settings=None)
    win.resize(1500, 860)
    win.show()
    app.processEvents()
    try:
        bar = win.map_editor.tool_options_bar
        base_y = win.map_stack.y()
        base_h = win.map_stack.height()
        assert base_y == 0

        # All 6 inline inspectors/editors live inside the bottom docked tool_options_bar
        for widget in (
            win.route_inspector,
            win.junction_inspector,
            win.resource_inspector,
            win.base_inspector,
            win.build_plot_editor,
            win.prop_zone_editor,
        ):
            assert bar.isAncestorOf(widget)

        # Selecting every entity type never shifts map_stack at top (zero viewport jumping)
        for sel in (
            Selection.base("BE"),
            Selection.resource("res-1"),
            Selection.junction("j-1"),
            Selection.route("route-1"),
            Selection.build_plot("plot-1"),
            Selection.prop_zone("zone-1"),
            Selection.prop("prop-1"),
            Selection.structure("struct-1"),
            None,
        ):
            win.map_editor._set_selection(sel)
            app.processEvents()
            assert win.map_stack.y() == base_y
            assert win.map_stack.height() == base_h

        # Route selection shows single unified RouteInspector width slider (no duplicate curve slider)
        win.map_editor._set_selection(Selection.route("route-1"))
        app.processEvents()
        assert win.route_inspector.isVisible()
        assert win.route_inspector.width_slider.isVisible()
        assert not bar._curve_route_width_slider.isVisible()
        assert bar.route_width_slider is win.route_inspector.width_slider

        # Base selection shows BaseInspector + Focus/Mirror without Duplicate or clunky red Delete button
        win.map_editor._set_selection(Selection.base("BE"))
        app.processEvents()
        assert bar.isVisible()
        assert win.base_inspector.isVisible()
        assert bar.selection_label.text() == "BE Base"
        assert bar.focus_selection_button.isVisible()
        assert bar.mirror_selection_button.isVisible()
        assert not hasattr(bar, "delete_selection_button")
        assert not bar.duplicate_selection_button.isVisible()
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()


def test_resource_value_multiplier_editing_2d_and_3d_with_symmetry_and_undo(app: QApplication) -> None:
    ctrl = _rich_controller(with_terrain=True)
    win = MainWindow(ctrl, settings=None)
    win.resize(1500, 860)
    win.show()
    app.processEvents()
    try:
        # 2D edit with 180° symmetry updates both res-1 and res-2 atomically
        win.map_editor.layers_bar.symmetry_changed.emit(SymmetryMode.POINT_180)
        win.map_editor._set_selection(Selection.resource("res-1"))
        app.processEvents()

        rinsp = win.resource_inspector
        assert rinsp.isVisible()
        assert rinsp.value_spin.value() == pytest.approx(1.0)
        rinsp.value_spin.setValue(1.75)
        rinsp.value_spin.editingFinished.emit()
        app.processEvents()
        assert ctrl.resource("res-1").value_multiplier == pytest.approx(1.75)
        assert ctrl.resource("res-2").value_multiplier == pytest.approx(1.75)

        # Scrub slider step 25 -> 2.5x
        rinsp.value_slider.setValue(25)
        app.processEvents()
        assert ctrl.resource("res-1").value_multiplier == pytest.approx(2.5)
        assert ctrl.resource("res-2").value_multiplier == pytest.approx(2.5)

        # Single Undo reverts both partners back to 1.75x
        ctrl.undo()
        app.processEvents()
        assert ctrl.resource("res-1").value_multiplier == pytest.approx(1.75)
        assert ctrl.resource("res-2").value_multiplier == pytest.approx(1.75)

        # 3D edit parity
        vp = win._ensure_viewport_3d()
        vp.set_symmetry_mode(SymmetryMode.POINT_180, emit=False)
        vp._set_selection_3d(Selection.resource("res-1"))
        app.processEvents()
        rinsp3d = vp.tool_options_bar.selection_bar.resource_inspector
        assert not rinsp3d.isHidden()
        assert rinsp3d.value_spin.value() == pytest.approx(1.75)
        rinsp3d.value_spin.setValue(3.0)
        rinsp3d.value_spin.editingFinished.emit()
        app.processEvents()
        assert ctrl.resource("res-1").value_multiplier == pytest.approx(3.0)
        assert ctrl.resource("res-2").value_multiplier == pytest.approx(3.0)

        ctrl.undo()
        assert ctrl.resource("res-1").value_multiplier == pytest.approx(1.75)
        assert ctrl.resource("res-2").value_multiplier == pytest.approx(1.75)
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()


def test_build_plot_inline_radius_and_faction_editing_2d_and_3d(app: QApplication) -> None:
    ctrl = _rich_controller(with_terrain=True)
    win = MainWindow(ctrl, settings=None)
    win.resize(1500, 860)
    win.show()
    app.processEvents()
    try:
        win.map_editor.layers_bar.symmetry_changed.emit(SymmetryMode.POINT_180)
        win.map_editor._set_selection(Selection.build_plot("plot-1"))
        app.processEvents()

        ped = win.build_plot_editor
        assert ped.isVisible()
        assert ped.faction_buttons[Faction.BE].isChecked()

        # Radius slider step 16 -> 16 * 128 = 2048 HU (mirrored to plot-2)
        ped.radius_slider.setValue(16)
        app.processEvents()
        assert ctrl.build_plot("plot-1").radius_hu == pytest.approx(2048.0)
        assert ctrl.build_plot("plot-2").radius_hu == pytest.approx(2048.0)

        # Switch faction to NF -> plot-1 becomes NF, symmetric plot-2 flips to BE
        ped.faction_buttons[Faction.NF].click()
        app.processEvents()
        assert ctrl.build_plot("plot-1").faction is Faction.NF
        assert ctrl.build_plot("plot-2").faction is Faction.BE

        # Switch to Auto -> clears faction on both
        ped.faction_buttons[None].click()
        app.processEvents()
        assert ctrl.build_plot("plot-1").faction is None
        assert ctrl.build_plot("plot-2").faction is None

        ctrl.undo()
        assert ctrl.build_plot("plot-1").faction is Faction.NF
        assert ctrl.build_plot("plot-2").faction is Faction.BE

        # 3D parity
        vp = win._ensure_viewport_3d()
        vp.set_symmetry_mode(SymmetryMode.POINT_180, emit=False)
        vp._set_selection_3d(Selection.build_plot("plot-1"))
        app.processEvents()
        ped3d = vp.tool_options_bar.selection_bar.build_plot_editor
        assert not ped3d.isHidden()
        ped3d.radius_slider.setValue(14)
        app.processEvents()
        assert ctrl.build_plot("plot-1").radius_hu == pytest.approx(1792.0)
        assert ctrl.build_plot("plot-2").radius_hu == pytest.approx(1792.0)
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()


def test_prop_zone_inline_kind_density_and_mix_editing_2d_and_3d(app: QApplication) -> None:
    ctrl = _rich_controller(with_terrain=True)
    win = MainWindow(ctrl, settings=None)
    win.resize(1500, 860)
    win.show()
    app.processEvents()
    try:
        initial_terrain = ctrl.terrain_result
        win.map_editor.layers_bar.symmetry_changed.emit(SymmetryMode.POINT_180)
        win.map_editor._set_selection(Selection.prop_zone("zone-1"))
        app.processEvents()

        zed = win.prop_zone_editor
        assert zed.isVisible()
        assert zed.kind_buttons[PropZoneKind.FOREST].isChecked()
        assert zed.mix_button.isVisible()
        assert zed.density_slider.isVisible()

        # Density step 22 -> 2.2x mirrored to zone-2 without invalidating terrain
        zed.density_slider.setValue(22)
        app.processEvents()
        assert ctrl.prop_zone("zone-1").density == pytest.approx(2.2)
        assert ctrl.prop_zone("zone-2").density == pytest.approx(2.2)
        assert ctrl.terrain_result is initial_terrain

        # Custom mix update mirrored to zone-2
        mix = (PropMixEntry(kind_id="tree", weight=0.7), PropMixEntry(kind_id="bush", weight=0.3))
        zed.mix_committed.emit(mix)
        app.processEvents()
        assert ctrl.prop_zone("zone-1").mix == mix
        assert ctrl.prop_zone("zone-2").mix == mix
        assert "Mix (2)" in zed.mix_button.text()

        # Switching to Exclusion hides Mix & Density and updates selection chip
        zed.kind_buttons[PropZoneKind.EXCLUSION].click()
        app.processEvents()
        assert ctrl.prop_zone("zone-1").kind is PropZoneKind.EXCLUSION
        assert ctrl.prop_zone("zone-2").kind is PropZoneKind.EXCLUSION
        assert not zed.mix_button.isVisible()
        assert not zed.density_slider.isVisible()
        assert win.map_editor.tool_options_bar.selection_label.text() == "Exclusion Zone"

        # 3D inline switch to Rock restores Mix & Density
        vp = win._ensure_viewport_3d()
        vp.set_symmetry_mode(SymmetryMode.POINT_180, emit=False)
        vp._set_selection_3d(Selection.prop_zone("zone-1"))
        app.processEvents()
        zed3d = vp.tool_options_bar.selection_bar.prop_zone_editor
        assert not zed3d.isHidden()
        zed3d.kind_buttons[PropZoneKind.ROCK].click()
        app.processEvents()
        assert ctrl.prop_zone("zone-1").kind is PropZoneKind.ROCK
        assert ctrl.prop_zone("zone-2").kind is PropZoneKind.ROCK
        assert not zed3d.mix_button.isHidden()
        assert not zed3d.density_slider.isHidden()

        # Undo restores Exclusion cleanly
        ctrl.undo()
        assert ctrl.prop_zone("zone-1").kind is PropZoneKind.EXCLUSION
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()


def test_context_quick_actions_duplicate_mirror_and_focus_2d_and_3d(app: QApplication) -> None:
    ctrl = _rich_controller(with_terrain=True)
    win = MainWindow(ctrl, settings=None)
    win.resize(1500, 860)
    win.show()
    app.processEvents()
    try:
        ed = win.map_editor
        bar = ed.tool_options_bar

        # 1. Duplicate solo resource -> creates clone, selects it, undo removes in 1 step
        before_res = len(ctrl.draft_state.resources)
        ed._set_selection(Selection.resource("res-solo"))
        app.processEvents()
        assert bar.duplicate_selection_button.isVisible()
        bar.duplicate_selection_button.click()
        app.processEvents()
        assert len(ctrl.draft_state.resources) == before_res + 1
        assert ed.selection is not None and ed.selection.object_id != "res-solo"
        ctrl.undo()
        assert len(ctrl.draft_state.resources) == before_res

        # 2. Duplicate multi-selected props -> clones both in 1 undo step
        before_props = len(ctrl.draft_state.manual_props)
        ed._multi_selection = [Selection.prop("prop-1"), Selection.prop("prop-2")]
        ed._set_selection(Selection.prop("prop-1"), preserve_multi=True)
        app.processEvents()
        bar.duplicate_selection_button.click()
        app.processEvents()
        assert len(ctrl.draft_state.manual_props) == before_props + 2
        ctrl.undo()
        assert len(ctrl.draft_state.manual_props) == before_props

        # 3. Mirror solo BE build plot -> creates NF partner at 180° opposite, then syncs on 2nd click
        before_plots = len(ctrl.draft_state.build_plots)
        ed._set_selection(Selection.build_plot("plot-solo"))
        app.processEvents()
        bar.mirror_selection_button.click()
        app.processEvents()
        assert len(ctrl.draft_state.build_plots) == before_plots + 1
        mirrored_plot = next(
            p for p in ctrl.draft_state.build_plots
            if p.plot_id not in ("plot-1", "plot-2", "plot-solo")
        )
        assert mirrored_plot.x == pytest.approx(600.0)
        assert mirrored_plot.y == pytest.approx(2400.0)
        assert mirrored_plot.faction is Faction.NF

        # Resize solo plot with symmetry off, then Mirror syncs existing partner without creating a 5th plot
        ctrl.update_build_plot("plot-solo", radius_hu=2048.0, symmetry_mode=SymmetryMode.OFF)
        ed._set_selection(Selection.build_plot("plot-solo"))
        app.processEvents()
        bar.mirror_selection_button.click()
        app.processEvents()
        assert len(ctrl.draft_state.build_plots) == before_plots + 1
        assert ctrl.build_plot(mirrored_plot.plot_id).radius_hu == pytest.approx(2048.0)

        # 4. Focus Camera (F) in 2D centers viewport on selected resource
        ed.pan_to_world(4000.0, 3000.0)
        ed._set_selection(Selection.resource("res-1"))
        app.processEvents()
        bar.focus_selection_button.click()
        app.processEvents()
        center_world = ed.transform.screen_to_world(
            type(ed.transform.world_to_screen(Point2D(0.0, 0.0)))(ed.width() / 2.0, ed.height() / 2.0)
        )
        assert center_world.x == pytest.approx(-2400.0, abs=16.0)
        assert center_world.y == pytest.approx(-1600.0, abs=16.0)

        # 5. Focus Camera (F) in 3D flies camera target to selected resource
        vp = win._ensure_viewport_3d()
        win._sync_viewport_3d_scene()
        vp.focus_world(4000.0, 3000.0)
        vp._set_selection_3d(Selection.resource("res-1"))
        app.processEvents()
        vp.tool_options_bar.focus_selection_button.click()
        app.processEvents()
        assert vp.camera.target_x == pytest.approx(-2400.0, abs=1.0)
        assert vp.camera.target_y == pytest.approx(-1600.0, abs=1.0)
        assert 1400.0 <= vp.camera.distance_hu <= 6400.0
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()


def test_sculpt_falloff_presets_ui_sync_and_stroke_propagation_2d_and_3d(app: QApplication) -> None:
    ctrl = _rich_controller(with_terrain=True)
    win = MainWindow(ctrl, settings=None)
    win.resize(1500, 860)
    win.show()
    app.processEvents()
    try:
        ed = win.map_editor
        bar2d = ed.tool_options_bar
        ed.set_tool(EditorTool.SCULPT)
        app.processEvents()

        assert bar2d.sculpt_falloff is SculptFalloff.SOFT
        assert bar2d.sculpt_falloff_buttons[SculptFalloff.SOFT].isChecked()
        assert bar2d.sculpt_falloff_buttons[SculptFalloff.SHARP].isVisible()

        bar2d.sculpt_falloff_buttons[SculptFalloff.SHARP].click()
        app.processEvents()
        assert bar2d.sculpt_falloff is SculptFalloff.SHARP
        strokes_2d = ed._build_sculpt_strokes([Point2D(0.0, 0.0)], None)
        assert len(strokes_2d) == 1
        assert strokes_2d[0].falloff is SculptFalloff.SHARP

        # Switching to 3D syncs SculptFalloff and propagates into 3D sculpt strokes
        win._on_map_view_mode_changed(VIEW_3D)
        app.processEvents()
        vp = win._viewport_3d
        assert vp is not None
        assert vp.tool_options_bar.sculpt_falloff is SculptFalloff.SHARP
        assert vp.tool_options_bar.sculpt_falloff_buttons[SculptFalloff.SHARP].isChecked()
        strokes_3d = vp._build_sculpt_strokes([Point2D(100.0, 200.0)], None)
        assert strokes_3d[0].falloff is SculptFalloff.SHARP

        # Changing to LINEAR in 3D syncs back to 2D on view switch
        vp.tool_options_bar.sculpt_falloff_buttons[SculptFalloff.LINEAR].click()
        app.processEvents()
        assert vp.tool_options_bar.sculpt_falloff is SculptFalloff.LINEAR
        win._on_map_view_mode_changed(VIEW_TERRAIN)
        app.processEvents()
        assert bar2d.sculpt_falloff is SculptFalloff.LINEAR
        assert bar2d.sculpt_falloff_buttons[SculptFalloff.LINEAR].isChecked()

        # VMF 3b: VMF mode keeps SculptFalloff presets visible and exposes the auto-reground toggle
        bar2d.set_vmf_mode(True)
        assert not bar2d._falloff_seg.isHidden()
        assert not bar2d.reground_props_button.isHidden()
        bar2d.set_vmf_mode(False)
        assert not bar2d._falloff_seg.isHidden()
        assert bar2d.reground_props_button.isHidden()
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()


def test_symmetry_mode_persists_on_change_and_restores_on_project_load_2d_and_3d(
    app: QApplication, tmp_path: Path
) -> None:
    ctrl = _rich_controller(with_terrain=True)
    win = MainWindow(ctrl, settings=None)
    win.resize(1400, 820)
    win.show()
    app.processEvents()
    save_path = tmp_path / "persisted_symmetry.json"
    try:
        initial_terrain = ctrl.terrain_result
        assert ctrl.state.symmetry_mode is SymmetryMode.OFF
        assert win.map_editor.symmetry_mode is SymmetryMode.OFF

        # 2D change persists into ProjectState without invalidating terrain and syncs 3D
        vp = win._ensure_viewport_3d()
        win.map_editor.layers_bar.symmetry_changed.emit(SymmetryMode.MIRROR_X)
        app.processEvents()
        assert ctrl.state.symmetry_mode is SymmetryMode.MIRROR_X
        assert win.map_editor.symmetry_mode is SymmetryMode.MIRROR_X
        assert vp.symmetry_mode is SymmetryMode.MIRROR_X
        assert ctrl.terrain_result is initial_terrain

        # 3D change persists into ProjectState and syncs 2D
        vp.set_symmetry_mode(SymmetryMode.QUAD_XY, emit=True)
        app.processEvents()
        assert ctrl.state.symmetry_mode is SymmetryMode.QUAD_XY
        assert win.map_editor.symmetry_mode is SymmetryMode.QUAD_XY
        assert "4-Way" in win.map_editor.layers_bar.symmetry_button.text()
        assert "4-Way" in vp.symmetry_button.text()

        # Undo restores MIRROR_X across state, 2D, and 3D
        ctrl.undo()
        app.processEvents()
        assert ctrl.state.symmetry_mode is SymmetryMode.MIRROR_X
        assert win.map_editor.symmetry_mode is SymmetryMode.MIRROR_X
        assert vp.symmetry_mode is SymmetryMode.MIRROR_X

        # Redo returns QUAD_XY and save to disk
        ctrl.redo()
        app.processEvents()
        assert ctrl.state.symmetry_mode is SymmetryMode.QUAD_XY
        ctrl.save(save_path)
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()

    # Open in a brand-new MainWindow -> automatically restores QUAD_XY in both 2D & 3D
    win2 = MainWindow(ProjectController(new_project_state()), settings=None)
    win2.resize(1400, 820)
    win2.show()
    app.processEvents()
    try:
        assert win2.map_editor.symmetry_mode is SymmetryMode.OFF
        assert win2.open_project_file(save_path)
        app.processEvents()
        assert win2.controller.state.symmetry_mode is SymmetryMode.QUAD_XY
        assert win2.map_editor.symmetry_mode is SymmetryMode.QUAD_XY
        assert win2.map_editor.layers_bar.symmetry_button.isChecked()
        assert "4-Way" in win2.map_editor.layers_bar.symmetry_button.text()

        vp2 = win2._ensure_viewport_3d()
        assert vp2.symmetry_mode is SymmetryMode.QUAD_XY
        assert vp2.symmetry_button.isChecked()
        assert "4-Way" in vp2.symmetry_button.text()

        # New Project resets symmetry back to OFF in both 2D & 3D
        win2._confirm_discard_if_dirty = lambda: True
        win2._new_project()
        app.processEvents()
        assert win2.controller.state.symmetry_mode is SymmetryMode.OFF
        assert win2.map_editor.symmetry_mode is SymmetryMode.OFF
        assert vp2.symmetry_mode is SymmetryMode.OFF
    finally:
        win2._confirm_discard_if_dirty = lambda: True
        win2.close()


def test_remove_base_command_validation_cascade_undo_and_single_base_safety() -> None:
    from core.navigation import build_graph
    from core.props import _bowl_cover, propose_props

    ctrl = _rich_controller(with_terrain=True)
    be_route = Route(
        route_id="route-be",
        route_type=RouteType.MAIN,
        width_hu=1024.0,
        points=(Point2D(-5000.0, 0.0), Point2D(-1000.0, -800.0)),
        start_endpoint=RouteEndpoint.base(Faction.BE),
        end_endpoint=RouteEndpoint.junction("j-1"),
    )
    nf_route = Route(
        route_id="route-nf",
        route_type=RouteType.MAIN,
        width_hu=1024.0,
        points=(Point2D(-1000.0, -800.0), Point2D(5000.0, 0.0)),
        start_endpoint=RouteEndpoint.junction("j-1"),
        end_endpoint=RouteEndpoint.base(Faction.NF),
    )
    state_with_routes = replace(ctrl.state, routes=(*ctrl.state.routes, be_route, nf_route))

    # In-use base rejects removal unless cascade_routes=True
    with pytest.raises(StateValidationError) as exc_info:
        RemoveBase(Faction.BE).apply(state_with_routes)
    assert exc_info.value.issues[0].code == "base_in_use"
    assert exc_info.value.issues[0].path == "be_base"
    assert "route-be" in exc_info.value.issues[0].message

    # Invalid faction raises invalid_enum
    with pytest.raises(StateValidationError) as enum_exc:
        RemoveBase("BAD").apply(state_with_routes)  # type: ignore[arg-type]
    assert enum_exc.value.issues[0].code == "invalid_enum"
    assert enum_exc.value.issues[0].path == "faction"

    # Cascade removes BE and route-be, invalidates terrain_result, keeps NF & route-nf
    ctrl_r = ProjectController(state_with_routes)
    after_be = ctrl_r.remove_base(Faction.BE, cascade_routes=True)
    assert after_be.be_base is None
    assert after_be.nf_base is not None
    assert after_be.terrain_result is None
    assert {r.route_id for r in after_be.routes} == {"route-1", "route-nf"}

    # Missing base raises not_found
    with pytest.raises(StateValidationError) as missing_exc:
        RemoveBase(Faction.BE).apply(after_be)
    assert missing_exc.value.issues[0].code == "not_found"
    assert missing_exc.value.issues[0].path == "be_base"

    # Undo/Redo restores base + cascaded route atomically
    undone = ctrl_r.undo()
    assert undone.be_base is not None
    assert {r.route_id for r in undone.routes} == {"route-1", "route-be", "route-nf"}
    redone = ctrl_r.redo()
    assert redone.be_base is None
    assert {r.route_id for r in redone.routes} == {"route-1", "route-nf"}

    # UpdateBase accepts optional auto_height safely and controller preserves it on move/set/mirror
    updated_nf = UpdateBase(Faction.NF, base_height=192.0, auto_height=False).apply(redone)
    assert updated_nf.nf_base is not None
    assert updated_nf.nf_base.base_height == pytest.approx(192.0)
    assert updated_nf.nf_base.auto_height is False

    ctrl_ah = ProjectController(updated_nf)
    ctrl_ah.move_selection(Selection.base("NF"), -64.0, 32.0)
    assert ctrl_ah.state.nf_base is not None and ctrl_ah.state.nf_base.auto_height is False
    ctrl_ah.set_base(Faction.NF, 4800.0, 0.0)
    assert ctrl_ah.state.nf_base is not None and ctrl_ah.state.nf_base.auto_height is False
    ctrl_ah.mirror_selections((Selection.base("NF"),), symmetry_mode=SymmetryMode.POINT_180)
    assert ctrl_ah.state.be_base is not None and ctrl_ah.state.be_base.auto_height is False

    # 1-base and 0-base navigation.build_graph and props._bowl_cover / propose_props do not crash
    flat_hf = _make_dummy_terrain().heightfield
    one_base_state = replace(
        new_project_state(map_width_hu=16384.0, map_height_hu=12288.0),
        nf_base=Base(Faction.NF, 3200.0, 0.0),
        routes=(
            Route(
                route_id="route-mid",
                route_type=RouteType.MAIN,
                width_hu=1024.0,
                points=(Point2D(0.0, 0.0), Point2D(3200.0, 0.0)),
                end_endpoint=RouteEndpoint.base(Faction.NF),
            ),
        ),
    )
    graph_one = build_graph(one_base_state, flat_hf, map_name="one_base_test")
    assert any(n["kind"] == "nf_base" for n in graph_one["nodes"])

    zero_base_state = replace(
        one_base_state,
        nf_base=None,
        routes=(
            Route(
                route_id="route-mid",
                route_type=RouteType.MAIN,
                width_hu=1024.0,
                points=(Point2D(-1600.0, 0.0), Point2D(1600.0, 0.0)),
            ),
        ),
    )
    graph_zero = build_graph(zero_base_state, flat_hf, map_name="zero_base_test")
    assert graph_zero["nodes"]

    # _bowl_cover returns cleanly when be_base is None
    _bowl_cover(one_base_state, flat_hf, [], lambda *a: True, lambda *a: None, np.random.default_rng(0))
    _ = propose_props(one_base_state, flat_hf)
    _ = propose_props(zero_base_state, flat_hf)


def test_controller_base_deletion_symmetry_route_ordering_and_helpers() -> None:
    from ui.selection_context_bar import describe_unified_selection_context
    from ui.tool_option_icons import (
        describe_selection_context,
        format_delete_attached_routes_prompt,
        selection_display_label,
    )

    ctrl = _rich_controller()
    r_be = Route(
        route_id="route-be",
        route_type=RouteType.MAIN,
        width_hu=1024.0,
        points=(Point2D(-5000.0, 0.0), Point2D(-1000.0, -800.0)),
        start_endpoint=RouteEndpoint.base(Faction.BE),
        end_endpoint=RouteEndpoint.junction("j-1"),
    )
    r_nf = Route(
        route_id="route-nf",
        route_type=RouteType.MAIN,
        width_hu=1024.0,
        points=(Point2D(5000.0, 0.0), Point2D(-1000.0, -800.0)),
        start_endpoint=RouteEndpoint.base(Faction.NF),
        end_endpoint=RouteEndpoint.junction("j-1"),
    )
    ctrl = ProjectController(replace(ctrl.state, routes=(*ctrl.state.routes, r_be, r_nf)))

    # Helper labels & attached-route prompt wording
    assert selection_display_label(Selection.base("BE")) == "BE Base"
    assert selection_display_label(Selection.prop("prop-1")) == "prop"
    assert selection_display_label(Selection.resource("res-1")) == "res-1"
    title, body = format_delete_attached_routes_prompt(Selection.base("BE"), 2, include_symmetric=True)
    assert title == "Delete base with attached routes?"
    assert "BE Base (including symmetric counterpart) has 2 attached routes." in body
    assert "Delete the base together with its attached routes?" in body

    # Context descriptors include bases as deletable (single & multi) while keeping Duplicate off for base-only
    assert describe_selection_context(ctrl, (Selection.base("BE"),))[0] == "BE Base"
    assert describe_selection_context(ctrl, (Selection.base("BE"),))[2:] == (1, True)
    assert describe_selection_context(ctrl, (Selection.base("BE"), Selection.base("NF")))[0] == "2 Bases"
    assert describe_selection_context(ctrl, (Selection.base("BE"), Selection.base("NF")))[2:] == (2, True)
    info_two_bases = describe_unified_selection_context(ctrl, (Selection.base("BE"), Selection.base("NF")))
    assert info_two_bases.can_delete is True
    assert info_two_bases.deletable_count == 2
    assert info_two_bases.can_duplicate is False
    info_mixed = describe_unified_selection_context(ctrl, (Selection.base("BE"), Selection.resource("res-1")))
    assert info_mixed.can_delete is True
    assert info_mixed.can_duplicate is True

    # Attached routes respect symmetry mode
    assert {r.route_id for r in ctrl.attached_routes_for_selection(Selection.base("BE"), symmetry_mode=SymmetryMode.OFF)} == {"route-be"}
    assert {r.route_id for r in ctrl.attached_routes_for_selection(Selection.base("BE"), symmetry_mode=SymmetryMode.POINT_180)} == {"route-be", "route-nf"}

    # MIRROR_Y does NOT swap horizontally-placed bases (-5000,0) vs (+5000,0), MIRROR_X DOES
    assert ctrl._symmetric_partner_ids(Selection.base("BE"), SymmetryMode.MIRROR_Y) == ()
    assert ctrl._symmetric_partner_ids(Selection.base("BE"), SymmetryMode.MIRROR_X) == ("NF",)
    assert ctrl._symmetric_partner_ids(Selection.base("BE"), SymmetryMode.QUAD_XY) == ("NF",)

    # POINT_180 deletes both bases + attached routes in 1 atomic Undo step
    ctrl.delete_selection(Selection.base("BE"), cascade_routes=True, symmetry_mode=SymmetryMode.POINT_180)
    assert ctrl.state.be_base is None and ctrl.state.nf_base is None
    assert {r.route_id for r in ctrl.state.routes} == {"route-1"}
    ctrl.undo()
    assert ctrl.state.be_base is not None and ctrl.state.nf_base is not None
    assert {r.route_id for r in ctrl.state.routes} == {"route-1", "route-be", "route-nf"}

    # Multi-select deleting a base AND its attached route together runs RemoveRoute first (no not_found!)
    ctrl.delete_selections(
        (Selection.base("BE"), Selection.route("route-be")),
        cascade_routes=True,
        symmetry_mode=SymmetryMode.OFF,
    )
    assert ctrl.state.be_base is None
    assert ctrl.state.nf_base is not None
    assert {r.route_id for r in ctrl.state.routes} == {"route-1", "route-nf"}
    ctrl.undo()
    assert ctrl.state.be_base is not None
    assert {r.route_id for r in ctrl.state.routes} == {"route-1", "route-be", "route-nf"}
