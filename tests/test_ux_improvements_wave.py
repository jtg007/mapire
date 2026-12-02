"""Tests for Topo main view, Side Route width, Prop Density label, cascade delete, route symmetry, and mixed-width junctions."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QMessageBox

from core import (
    Faction,
    GridSampling,
    Point2D,
    RemoveJunction,
    RemoveResource,
    Route,
    RouteAttachment,
    RouteEndpoint,
    RouteType,
    StateValidationError,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    WallShape,
    deserialize_project,
    generate_terrain,
    serialize_project,
)
from core.terrain.primitives import route_distance_and_widths
from ui.map_editor import MapEditor
from ui.map_layers import topo_rgb_from_heightfield
from ui.map_overlay import VIEW_LAYOUT, VIEW_TERRAIN, VIEW_TOPO
from ui.project_controller import ProjectController, new_project_state
from ui.terrain_panel import LANDSCAPE_FIELDS, TerrainSettingsPanel
from ui.tools import Selection


def test_side_route_defaults_to_half_main_width_and_round_trips_explicit_override() -> None:
    state = new_project_state(map_width_hu=12288.0, map_height_hu=8192.0)
    state = replace(
        state,
        terrain_settings=replace(state.terrain_settings, default_route_width_hu=2048.0, side_route_width_hu=None),
    )
    ctrl = ProjectController(state)
    ctrl.set_base(Faction.BE, -4000.0, 0.0)
    ctrl.set_base(Faction.NF, 4000.0, 0.0)
    ctrl.add_resource(0.0, 2000.0, "res-1")

    main_r = ctrl.add_route(
        RouteType.MAIN,
        (Point2D(-4000.0, 0.0), Point2D(4000.0, 0.0)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.base(Faction.NF),
        route_id="r-main",
    )
    side_r = ctrl.add_route(
        RouteType.SIDE,
        (Point2D(-4000.0, 0.0), Point2D(0.0, 2000.0)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.resource("res-1"),
        route_id="r-side",
    )
    assert main_r.width_hu == pytest.approx(2048.0)
    assert side_r.width_hu == pytest.approx(1024.0)

    # Explicit side_route_width_hu override + serialization round-trip
    ctrl.set_terrain_settings(replace(ctrl.draft_state.terrain_settings, side_route_width_hu=768.0))
    side_r2 = ctrl.add_route(
        RouteType.SIDE,
        (Point2D(4000.0, 0.0), Point2D(0.0, 2000.0)),
        RouteEndpoint.base(Faction.NF),
        RouteEndpoint.resource("res-1"),
        route_id="r-side-2",
    )
    assert side_r2.width_hu == pytest.approx(768.0)

    loaded = deserialize_project(serialize_project(ctrl.draft_state))
    assert loaded.terrain_settings.side_route_width_hu == pytest.approx(768.0)
    assert loaded.terrain_settings.effective_side_route_width_hu == pytest.approx(768.0)


def test_expert_panel_exposes_side_route_width_and_prop_density_label() -> None:
    app = QApplication.instance() or QApplication([])
    ctrl = ProjectController(new_project_state(map_width_hu=8192.0, map_height_hu=6144.0))
    panel = TerrainSettingsPanel(ctrl)
    panel.set_state(ctrl.draft_state)
    try:
        assert LANDSCAPE_FIELDS[0][0] == "cover_density"
        assert LANDSCAPE_FIELDS[0][1] == "Prop density"
        assert "cover_density" in panel.landscape_spins
        assert panel.side_route_width_spin.value() == pytest.approx(
            ctrl.draft_state.terrain_settings.effective_side_route_width_hu
        )
        panel.side_route_width_spin.setValue(640.0)
        panel._commit_terrain_settings()
        assert ctrl.draft_state.terrain_settings.side_route_width_hu == pytest.approx(640.0)
    finally:
        panel.hide()
        panel.deleteLater()
        app.processEvents()


def test_main_screen_topographical_view_renders_and_toggles() -> None:
    app = QApplication.instance() or QApplication([])
    ctrl = ProjectController(new_project_state(map_width_hu=8192.0, map_height_hu=6144.0))
    ctrl.set_base(Faction.BE, -2500.0, 0.0)
    ctrl.set_base(Faction.NF, 2500.0, 0.0)
    ctrl.add_route(
        RouteType.MAIN,
        (Point2D(-2500.0, 0.0), Point2D(2500.0, 0.0)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.base(Faction.NF),
        width_hu=1024.0,
        route_id="main-1",
    )
    editor = MapEditor(ctrl)
    editor.resize(900, 650)
    editor.show()
    app.processEvents()
    try:
        editor.refresh()
        # Before terrain exists, Topo is disabled
        assert not editor.view_switch.buttons[VIEW_TOPO].isEnabled()
        editor.set_view_mode(VIEW_TOPO, user=True)
        assert editor.view_mode == VIEW_LAYOUT

        # Generate terrain -> Topo becomes available and renders cleanly
        terrain = generate_terrain(ctrl.draft_state, sampling=GridSampling(65, 49))
        ctrl.replace_terrain(terrain)
        editor.refresh()
        assert editor.view_switch.buttons[VIEW_TOPO].isEnabled()

        topo_rgb = topo_rgb_from_heightfield(terrain.heightfield, water_level_hu=terrain.water_level_hu)
        assert topo_rgb.ndim == 3 and topo_rgb.shape[2] == 3
        assert int(topo_rgb.max()) > int(topo_rgb.min())

        editor.set_view_mode(VIEW_TOPO, user=True)
        assert editor.view_mode == VIEW_TOPO
        pix = editor.grab()
        assert not pix.isNull()

        editor.set_view_mode(VIEW_TERRAIN, user=True)
        assert editor.view_mode == VIEW_TERRAIN
    finally:
        editor.hide()
        editor.deleteLater()
        app.processEvents()


def test_cascade_delete_resource_and_junction_with_ui_confirmation(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    ctrl = ProjectController(new_project_state(map_width_hu=8192.0, map_height_hu=6144.0))
    ctrl.set_base(Faction.BE, -2500.0, 0.0)
    ctrl.set_base(Faction.NF, 2500.0, 0.0)
    ctrl.add_resource(0.0, 1500.0, "res-1")
    ctrl.add_route(
        RouteType.SIDE,
        (Point2D(-2500.0, 0.0), Point2D(0.0, 1500.0)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.resource("res-1"),
        width_hu=512.0,
        route_id="r-1",
    )

    # Default cascade_routes=False still rejects removing an in-use resource
    with pytest.raises(StateValidationError):
        ctrl.execute(RemoveResource("res-1"))

    editor = MapEditor(ctrl)
    editor.resize(800, 600)
    editor.show()
    app.processEvents()
    try:
        editor._set_selection(Selection.resource("res-1"))

        # Cancel keeps resource and route intact
        monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Cancel)
        editor._delete_selection()
        assert len(ctrl.draft_state.resources) == 1
        assert len(ctrl.draft_state.routes) == 1

        # Confirm deletes both atomically; single Ctrl+Z restores both
        before = ctrl.state
        monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
        editor._delete_selection()
        assert ctrl.draft_state.resources == ()
        assert ctrl.draft_state.routes == ()
        assert ctrl.undo() == before
        assert len(ctrl.draft_state.resources) == 1
        assert len(ctrl.draft_state.routes) == 1
    finally:
        editor.hide()
        editor.deleteLater()
        app.processEvents()

    # Junction cascade delete
    ctrl.add_junction(0.0, 0.0, "j-1")
    ctrl.add_route(
        RouteType.MAIN,
        (Point2D(-2500.0, 0.0), Point2D(0.0, 0.0)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.junction("j-1"),
        width_hu=1024.0,
        route_id="r-j",
    )
    with pytest.raises(StateValidationError):
        ctrl.execute(RemoveJunction("j-1"))
    before_j = ctrl.state
    ctrl.remove_junction("j-1", cascade_routes=True)
    assert all(j.junction_id != "j-1" for j in ctrl.draft_state.junctions)
    assert all(r.route_id != "r-j" for r in ctrl.draft_state.routes)
    assert ctrl.undo() == before_j


def test_live_symmetry_route_drawing_and_width_mirroring() -> None:
    ctrl = ProjectController(new_project_state(map_width_hu=12288.0, map_height_hu=8192.0))
    ctrl.set_base(Faction.BE, -4000.0, 0.0)
    ctrl.set_base(Faction.NF, 4000.0, 0.0)
    ctrl.add_resource(-1500.0, 2000.0, "res-n")
    ctrl.add_resource(1500.0, -2000.0, "res-s")

    # 1. Self-symmetric center route BE -> NF must NOT duplicate itself
    ctrl.add_route_with_connections(
        RouteType.MAIN,
        (Point2D(-4000.0, 0.0), Point2D(4000.0, 0.0)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.base(Faction.NF),
        width_hu=2048.0,
        route_id="center-main",
        symmetry_mode=SymmetryMode.POINT_180,
    )
    assert len(ctrl.draft_state.routes) == 1

    # 2. Branching off center-main to res-n with POINT_180 splits center-main twice and adds mirrored branch to res-s
    before_branch = ctrl.state
    primary = ctrl.add_route_with_connections(
        RouteType.SIDE,
        (Point2D(-1500.0, 0.0), Point2D(-1500.0, 2000.0)),
        RouteAttachment("center-main", Point2D(-1500.0, 0.0)),
        RouteEndpoint.resource("res-n"),
        width_hu=1024.0,
        symmetry_mode=SymmetryMode.POINT_180,
    )
    side_routes = [r for r in ctrl.draft_state.routes if r.route_type is RouteType.SIDE]
    assert len(side_routes) == 2
    assert len(ctrl.draft_state.junctions) == 2

    # 3. Changing width of primary with Symmetry ON mirrors to partner in one undo step
    before_width = ctrl.state
    updated = ctrl.set_route_width(primary.route_id, 640.0, symmetry_mode=SymmetryMode.POINT_180)
    assert len(updated) == 2
    for r in ctrl.draft_state.routes:
        if r.route_type is RouteType.SIDE:
            assert r.width_hu == pytest.approx(640.0)
    assert ctrl.undo() == before_width

    # 4. Single undo of the symmetric branch removes BOTH branches and both split junctions
    assert ctrl.undo() == before_branch
    assert len(ctrl.draft_state.routes) == 1
    assert ctrl.draft_state.junctions == ()


def test_mixed_width_junction_does_not_pinch_wider_corridor() -> None:
    state = new_project_state(map_width_hu=12288.0, map_height_hu=8192.0)
    state = replace(
        state,
        terrain_settings=TerrainSettings(
            style=TerrainStyle.CANYON,
            terrain_height_hu=1024.0,
            wall_shape=WallShape.CLIFF,
            default_route_width_hu=2048.0,
            base_pad_radius_hu=1024.0,
            resource_pad_radius_hu=512.0,
            slope_irregularity_hu=0.0,
            smoothing_sigma_hu=0.0,
            junction_basin_radius_hu=0.0,
            floor_hills_hu=0.0,
            edge_ridge_hu=0.0,
            wall_roughness_hu=0.0,
            wall_terrace_hu=0.0,
            wall_erosion_hu=0.0,
        ),
    )
    ctrl = ProjectController(state)
    ctrl.set_base(Faction.BE, -4000.0, 0.0)
    ctrl.set_base(Faction.NF, 4000.0, 0.0)
    ctrl.add_junction(0.0, 0.0, "j-mid")
    ctrl.add_resource(0.0, 3000.0, "res-n")
    # Wide main route (2048 HU -> half-width 1024 HU) meeting narrow side branch (512 HU -> half-width 256 HU)
    ctrl.add_route(
        RouteType.MAIN,
        (Point2D(-4000.0, 0.0), Point2D(0.0, 0.0)),
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.junction("j-mid"),
        width_hu=2048.0,
        route_id="main-w",
    )
    ctrl.add_route(
        RouteType.MAIN,
        (Point2D(0.0, 0.0), Point2D(4000.0, 0.0)),
        RouteEndpoint.junction("j-mid"),
        RouteEndpoint.base(Faction.NF),
        width_hu=2048.0,
        route_id="main-e",
    )
    ctrl.add_route(
        RouteType.SIDE,
        (Point2D(0.0, 0.0), Point2D(0.0, 3000.0)),
        RouteEndpoint.junction("j-mid"),
        RouteEndpoint.resource("res-n"),
        width_hu=512.0,
        route_id="side-n",
    )

    sampling = GridSampling(129, 85)
    terrain = generate_terrain(ctrl.draft_state, sampling=sampling)
    hf = terrain.heightfield
    # Point at (400, 600): distance to narrow side-n is 400 (> 256!), distance to wide main-e is 600 (< 1024!).
    # Must stay strictly at corridor floor (0 HU), never pinched by side-n's narrower width!
    z = hf.sample_world(400.0, 600.0)
    assert z == pytest.approx(0.0, abs=1.0)

    # Also verify primitives.route_distance_and_widths selects the wide route inside its corridor
    dist, widths = route_distance_and_widths(
        ctrl.draft_state.routes,
        ctrl.draft_state.map_width_hu,
        ctrl.draft_state.map_height_hu,
        sampling,
    )
    gx = int(round((400.0 + ctrl.draft_state.map_width_hu / 2.0) / ctrl.draft_state.map_width_hu * (sampling.grid_width - 1)))
    gy = int(round((600.0 + ctrl.draft_state.map_height_hu / 2.0) / ctrl.draft_state.map_height_hu * (sampling.grid_height - 1)))
    assert widths[gy, gx] == pytest.approx(2048.0)
    assert dist[gy, gx] <= 1024.0
