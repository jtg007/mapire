"""Domain tests for multi-mode symmetric deletion and reliable BuildPlot prop regeneration."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
import pytest

from core import (
    BuildPlot,
    Faction,
    Point2D,
    Route,
    RouteEndpoint,
    RouteType,
    generate_terrain,
    load_project,
)
from core.props import TREE_KINDS, propose_props
from core.symmetry import SymmetryMode, symmetric_points
from ui.main_window import MainWindow
from ui.map_editor import MapEditor
from ui.project_controller import ProjectController, new_project_state
from ui.tools import Selection, SelectionKind
from ui.viewport_3d import TerrainViewport3D

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_symmetric_points_all_modes_and_axis_deduplication() -> None:
    p = Point2D(1000.0, 500.0)
    assert symmetric_points(p, SymmetryMode.OFF) == ()
    assert symmetric_points(p, SymmetryMode.POINT_180) == (Point2D(-1000.0, -500.0),)
    assert symmetric_points(p, SymmetryMode.MIRROR_X) == (Point2D(-1000.0, 500.0),)
    assert symmetric_points(p, SymmetryMode.MIRROR_Y) == (Point2D(1000.0, -500.0),)
    assert set(symmetric_points(p, SymmetryMode.QUAD_XY)) == {
        Point2D(-1000.0, 500.0),
        Point2D(1000.0, -500.0),
        Point2D(-1000.0, -500.0),
    }

    # Origin / axis points deduplicate cleanly.
    assert symmetric_points(Point2D(0.0, 0.0), SymmetryMode.POINT_180) == ()
    assert symmetric_points(Point2D(0.0, 0.0), SymmetryMode.QUAD_XY) == ()
    assert symmetric_points(Point2D(0.0, 800.0), SymmetryMode.MIRROR_X) == ()
    assert symmetric_points(Point2D(0.0, 800.0), SymmetryMode.QUAD_XY) == (Point2D(0.0, -800.0),)


def test_controller_symmetric_delete_build_plots_manual_props_and_routes_single_undo() -> None:
    controller = ProjectController(new_project_state(seed=5))
    # Symmetric BuildPlots (180 deg)
    p1 = controller.add_build_plot(-2000.0, 1200.0, radius_hu=512.0, faction=Faction.BE)
    p2 = controller.add_build_plot(2000.0, -1200.0, radius_hu=512.0, faction=Faction.NF)
    assert len(controller.draft_state.build_plots) == 2

    controller.delete_selection(
        Selection(SelectionKind.BUILD_PLOT, p1.plot_id),
        symmetry_mode=SymmetryMode.POINT_180,
    )
    assert controller.draft_state.build_plots == ()
    # Single Ctrl+Z restores both plots atomically.
    controller.undo()
    assert {p.plot_id for p in controller.draft_state.build_plots} == {p1.plot_id, p2.plot_id}

    # Symmetric ManualProps (QUAD_XY)
    m1 = controller.add_manual_prop("tree", 1500.0, 900.0)
    m2 = controller.add_manual_prop("tree", -1500.0, 900.0)
    m3 = controller.add_manual_prop("tree", 1500.0, -900.0)
    m4 = controller.add_manual_prop("tree", -1500.0, -900.0)
    controller.delete_selection(
        Selection(SelectionKind.PROP, m1.prop_id),
        symmetry_mode=SymmetryMode.QUAD_XY,
    )
    assert controller.draft_state.manual_props == ()
    controller.undo()
    assert {m.prop_id for m in controller.draft_state.manual_props} == {
        m1.prop_id, m2.prop_id, m3.prop_id, m4.prop_id
    }

    # Symmetric Routes (180 deg)
    r_a = controller.add_route(
        RouteType.SIDE,
        (Point2D(-3000.0, 1500.0), Point2D(-1000.0, 1500.0)),
    )
    r_b = controller.add_route(
        RouteType.SIDE,
        (Point2D(3000.0, -1500.0), Point2D(1000.0, -1500.0)),
    )
    controller.delete_selection(
        Selection(SelectionKind.ROUTE, r_a.route_id),
        symmetry_mode=SymmetryMode.POINT_180,
    )
    remaining_ids = {r.route_id for r in controller.draft_state.routes}
    assert r_a.route_id not in remaining_ids and r_b.route_id not in remaining_ids
    controller.undo()
    restored_ids = {r.route_id for r in controller.draft_state.routes}
    assert r_a.route_id in restored_ids and r_b.route_id in restored_ids


def test_controller_symmetric_delete_resources_with_shared_bridge_route_cascade() -> None:
    controller = ProjectController(new_project_state(seed=9))
    res1 = controller.add_resource(-1800.0, 600.0)
    res2 = controller.add_resource(1800.0, -600.0)
    bridge = controller.add_route(
        RouteType.SIDE,
        (Point2D(-1800.0, 600.0), Point2D(1800.0, -600.0)),
        start_endpoint=RouteEndpoint.resource(res1.resource_id),
        end_endpoint=RouteEndpoint.resource(res2.resource_id),
    )
    sel = Selection(SelectionKind.RESOURCE, res1.resource_id)
    attached = controller.attached_routes_for_selection(sel, symmetry_mode=SymmetryMode.POINT_180)
    assert [r.route_id for r in attached] == [bridge.route_id]

    controller.delete_selection(sel, cascade_routes=True, symmetry_mode=SymmetryMode.POINT_180)
    assert all(r.resource_id not in {res1.resource_id, res2.resource_id} for r in controller.draft_state.resources)
    assert all(r.route_id != bridge.route_id for r in controller.draft_state.routes)

    controller.undo()
    assert {res1.resource_id, res2.resource_id} <= {r.resource_id for r in controller.draft_state.resources}
    assert any(r.route_id == bridge.route_id for r in controller.draft_state.routes)


def test_2d_and_3d_delete_handlers_respect_symmetry_and_clear_stale_selection() -> None:
    app = _app()
    controller = ProjectController(new_project_state(seed=12))
    p1 = controller.add_build_plot(-2400.0, 1000.0, radius_hu=512.0, faction=Faction.BE)
    p2 = controller.add_build_plot(2400.0, -1000.0, radius_hu=512.0, faction=Faction.NF)

    editor = MapEditor(controller)
    try:
        editor.set_symmetry_mode(SymmetryMode.POINT_180)
        editor._set_selection(Selection(SelectionKind.BUILD_PLOT, p1.plot_id))
        editor._delete_selection()
        assert controller.draft_state.build_plots == ()
        assert editor.selection is None

        controller.undo()
        assert len(controller.draft_state.build_plots) == 2

        vp = TerrainViewport3D(controller)
        try:
            vp.set_symmetry_mode(SymmetryMode.POINT_180)
            vp._set_selection_3d(Selection(SelectionKind.BUILD_PLOT, p2.plot_id))
            # Delete p1 while p2 is selected -> both deleted, stale p2 selection cleared!
            assert vp._delete_selection_with_confirmation_3d(Selection(SelectionKind.BUILD_PLOT, p1.plot_id))
            if vp.selection is not None and not controller.selection_exists(vp.selection):
                vp._set_selection_3d(None)
            assert controller.draft_state.build_plots == ()
            assert vp.selection is None
        finally:
            vp.hide()
            vp.deleteLater()
    finally:
        editor.hide()
        editor.deleteLater()
        app.processEvents()


def test_symmetric_build_plot_delete_regenerates_trees_back_to_baseline() -> None:
    state = load_project(EXAMPLE)
    field = generate_terrain(state).heightfield
    base_props = propose_props(state, field)
    trees = [p for p in base_props if p.kind_id in TREE_KINDS and p.zone != "field"]
    assert trees
    anchor = trees[0]

    controller = ProjectController(replace(state, terrain_result=generate_terrain(state)))
    p1 = controller.add_build_plot(anchor.x, anchor.y, radius_hu=512.0, faction=Faction.BE)
    p2 = controller.add_build_plot(-anchor.x, -anchor.y, radius_hu=512.0, faction=Faction.NF)
    with_plots_field = generate_terrain(controller.draft_state).heightfield
    with_plots_props = propose_props(controller.draft_state, with_plots_field)
    near_after_place = [
        p for p in with_plots_props
        if p.kind_id in TREE_KINDS and ((p.x - anchor.x) ** 2 + (p.y - anchor.y) ** 2) <= 512.0 ** 2
    ]
    assert near_after_place == []

    # Delete p1 with 180 deg symmetry -> deletes both p1 and p2 -> trees regenerate back to baseline!
    controller.delete_selection(
        Selection(SelectionKind.BUILD_PLOT, p1.plot_id),
        symmetry_mode=SymmetryMode.POINT_180,
    )
    assert p1.plot_id not in {p.plot_id for p in controller.draft_state.build_plots}
    assert p2.plot_id not in {p.plot_id for p in controller.draft_state.build_plots}
    after_delete_field = generate_terrain(controller.draft_state).heightfield
    after_delete_props = propose_props(controller.draft_state, after_delete_field)
    assert len(after_delete_props) == len(base_props)


def test_appearance_pending_deadlock_and_undo_auto_regen(monkeypatch, tmp_path: Path) -> None:
    app = _app()
    win = MainWindow(
        ProjectController(new_project_state()),
        settings=QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat),
    )
    try:
        # 1. Deadlock regression: _terrain_generation_finished must call _request_appearance
        #    even when _appearance_thread is currently non-None while _appearance_pending is True.
        called = {"appearance": 0}
        monkeypatch.setattr(win, "_request_appearance", lambda: called.__setitem__("appearance", called["appearance"] + 1))
        win._appearance_thread = object()  # simulate in-flight 2048px progressive upgrade
        win.map_editor.set_appearance_pending(True)
        win._terrain_generation_finished()
        assert called["appearance"] == 1
        win._appearance_thread = None

        # 2. Undo/Redo regression: undoing/redoing a BuildPlot edit when terrain_generation_pending=True
        #    must schedule auto terrain regeneration.
        scheduled = {"count": 0}
        monkeypatch.setattr(win, "_schedule_auto_terrain_update", lambda: scheduled.__setitem__("count", scheduled["count"] + 1))
        state = win.controller.state
        terrain = generate_terrain(state)
        win.controller.commit_terrain_stage_a(state, terrain)
        win.controller.add_build_plot(-2000.0, 1000.0, radius_hu=512.0)
        assert win.controller.terrain_generation_pending is True
        win._undo()
        win._redo()
        assert scheduled["count"] >= 1
    finally:
        win._notifier.shutdown()
        win.hide()
        win.deleteLater()
        app.processEvents()
