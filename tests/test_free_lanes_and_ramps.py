"""Tests for free lanes (no anchor requirement) and automatic terrain ramps (Auffahrten)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from core import (
    AddRouteWithConnections,
    AddSymmetricRouteWithConnections,
    Base,
    Faction,
    GridSampling,
    Point2D,
    ProjectState,
    Route,
    RouteAttachment,
    RouteEndpoint,
    RouteType,
    SymmetryFixOptions,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    WalkabilityMode,
    WallShape,
    analyze_layout,
    analyze_terrain,
    deserialize_project,
    fix_symmetry,
    generate_terrain,
    serialize_project,
)
from ui.project_controller import ProjectController, new_project_state


def _canyon_plateau_state(*, extra_routes: tuple[Route, ...] = ()) -> ProjectState:
    """Canyon map with a wide E-W valley floor at Z=0 and tall N & S plateaus at Z=1536 HU."""

    return ProjectState(
        map_name="ramp_plateau_test",
        map_width_hu=16384.0,
        map_height_hu=16384.0,
        seed=101,
        be_base=Base(Faction.BE, -5500.0, 0.0),
        nf_base=Base(Faction.NF, 5500.0, 0.0),
        routes=(
            Route(
                "main-valley",
                RouteType.MAIN,
                (Point2D(-5500.0, 0.0), Point2D(5500.0, 0.0)),
                1024.0,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.base(Faction.NF),
            ),
            *extra_routes,
        ),
        terrain_settings=TerrainSettings(
            style=TerrainStyle.CANYON,
            terrain_height_hu=1536.0,
            wall_shape=WallShape.CLIFF,
            base_pad_radius_hu=1536.0,
            resource_pad_radius_hu=512.0,
            walkability_mode=WalkabilityMode.AUTO,
            route_ramp_max_slope_deg=18.0,
        ),
    )


def test_free_and_half_free_lanes_validate_roundtrip_branch_and_mirror() -> None:
    base = _canyon_plateau_state()
    ctrl = ProjectController(base)

    # 1) Completely free lane (start=None, end=None) with 180-deg symmetry mirroring.
    free_lane = ctrl.add_route_with_connections(
        RouteType.SIDE,
        (Point2D(-1000.0, 600.0), Point2D(-1000.0, 5600.0)),
        None,
        None,
        symmetry_mode=SymmetryMode.POINT_180,
    )
    assert free_lane.start_endpoint is None and free_lane.end_endpoint is None
    assert len(ctrl.draft_state.routes) == 3  # main-valley + free_lane + mirrored partner
    partner = ctrl.draft_state.routes[-1]
    assert partner.start_endpoint is None and partner.end_endpoint is None
    assert partner.points[0] == Point2D(1000.0, -600.0)
    assert partner.points[-1] == Point2D(1000.0, -5600.0)

    # 2) Half-free ramp branching off the existing Main valley road onto a plateau.
    branch = ctrl.add_route_with_connections(
        RouteType.SIDE,
        (Point2D(0.0, 0.0), Point2D(0.0, 5200.0)),
        RouteAttachment("main-valley", Point2D(0.0, 0.0)),
        None,
    )
    assert branch.start_endpoint is not None and branch.end_endpoint is None

    # 3) Branching off an existing free lane works cleanly too!
    sub_branch = ctrl.add_route_with_connections(
        RouteType.SIDE,
        (Point2D(-1000.0, 3100.0), Point2D(-3000.0, 3100.0)),
        RouteAttachment(free_lane.route_id, Point2D(-1000.0, 3100.0)),
        None,
    )
    assert sub_branch.start_endpoint is not None and sub_branch.end_endpoint is None

    # 4) Roundtrip JSON + layout analyzer + symmetry fixer all succeed cleanly.
    restored = deserialize_project(serialize_project(ctrl.draft_state))
    assert restored == ctrl.draft_state
    analysis = analyze_layout(restored)
    assert analysis.connectivity.base_connectivity is True
    sym = fix_symmetry(restored, SymmetryFixOptions(mode=SymmetryMode.POINT_180))
    assert sym.state is not None

    # 5) Undo removes sub_branch cleanly.
    ctrl.undo()
    assert all(r.route_id != sub_branch.route_id for r in ctrl.draft_state.routes)


def test_automatic_ramp_carves_smooth_monotonic_climb_onto_canyon_plateau_and_opens_walkability() -> None:
    baseline_state = _canyon_plateau_state()
    sampling = GridSampling(129, 129)
    baseline_terrain = generate_terrain(baseline_state, sampling=sampling)
    base_hf = baseline_terrain.heightfield

    # Confirm valley is at Z=0 and north plateau at (0, 5200) is elevated (~1536 HU).
    assert base_hf.sample_world(0.0, 0.0) < 30.0
    assert base_hf.sample_world(0.0, 5200.0) > 1300.0
    assert base_hf.sample_world(0.0, -5200.0) > 1300.0

    # Place a free ramp climbing from the valley floor (0, 200) up onto the north plateau (0, 5400).
    ramp = Route(
        "ramp-north",
        RouteType.MAIN,
        (Point2D(0.0, 200.0), Point2D(0.0, 5400.0)),
        896.0,
        start_endpoint=None,
        end_endpoint=None,
    )
    ramp_state = _canyon_plateau_state(extra_routes=(ramp,))
    terrain_a = generate_terrain(ramp_state, sampling=sampling)
    terrain_b = generate_terrain(ramp_state, sampling=sampling)
    assert np.array_equal(terrain_a.heightfield.values, terrain_b.heightfield.values)

    hf = terrain_a.heightfield
    # 1) Start stays in valley (~0 HU), top stays on plateau (~1400..1536 HU — NOT bulldozed to 0!).
    z_start = hf.sample_world(0.0, 200.0)
    z_end = hf.sample_world(0.0, 5400.0)
    assert z_start < 40.0
    assert z_end > 1300.0

    # 2) Sample 40 stations along the ramp centerline: monotonically climbing, steady drivable slope!
    ys = np.linspace(200.0, 5400.0, 41)
    zs = np.array([hf.sample_world(0.0, float(y)) for y in ys])
    diffs = np.diff(zs)
    assert float(diffs.min()) >= -12.0, f"Ramp dipped unexpectedly: min step={diffs.min():.1f} HU"
    step_y = float(ys[1] - ys[0])
    max_deg = float(np.degrees(np.arctan(np.max(np.abs(diffs)) / step_y)))
    assert max_deg <= 22.0, f"Ramp too steep: {max_deg:.1f} deg"

    # 3) Flat cross-slope across the drivable roadway width at mid-ramp.
    mid_y = 2800.0
    z_left = hf.sample_world(-320.0, mid_y)
    z_center = hf.sample_world(0.0, mid_y)
    z_right = hf.sample_world(320.0, mid_y)
    assert abs(z_left - z_center) <= 24.0
    assert abs(z_right - z_center) <= 24.0

    # 4) Walkability AUTO opens the north plateau reached by the ramp (never walled off at the crest!).
    assert terrain_a.walkability is not None
    gx_n, gy_n = hf.world_to_grid(0.0, 6200.0)
    north_zone = terrain_a.walkability.zone_at(round(gx_n), round(gy_n))
    assert north_zone is None or north_zone.walkable is True

    # 5) Terrain analyzer confirms the ramp route centerline slope is drivable.
    an = analyze_terrain(ramp_state, terrain_a, ramp_state.terrain_analysis_settings)
    ramp_an = next(r for r in an.routes if r.route_id == "ramp-north")
    assert ramp_an.max_centerline_slope_degrees <= 24.0


def test_symmetric_free_ramps_produce_symmetric_terrain() -> None:
    from core.terrain.ramps import carve_route_ramps

    sampling = GridSampling(97, 97)
    xs = np.linspace(-8192.0, 8192.0, sampling.grid_width)
    ys = np.linspace(-8192.0, 8192.0, sampling.grid_height)
    _gx, gy = np.meshgrid(xs, ys)
    t = np.clip((np.abs(gy) - 1600.0) / 600.0, 0.0, 1.0)
    base_heights = (t * t * (3.0 - 2.0 * t)) * 1280.0
    assert np.allclose(base_heights, base_heights[::-1, ::-1], atol=1e-12)

    ramp_n = Route("ramp-n", RouteType.SIDE, (Point2D(-1200.0, 200.0), Point2D(-1200.0, 5200.0)), 768.0)
    ramp_s = Route("ramp-s", RouteType.SIDE, (Point2D(1200.0, -200.0), Point2D(1200.0, -5200.0)), 768.0)
    out, intent, landings = carve_route_ramps(
        base_heights,
        (ramp_n, ramp_s),
        16384.0,
        16384.0,
        sampling,
        max_grade_degrees=18.0,
        force_ramp_route_ids=frozenset({"ramp-n", "ramp-s"}),
    )
    assert np.allclose(out, out[::-1, ::-1], atol=1e-9)
    assert np.array_equal(intent, intent[::-1, ::-1])
    assert len(landings) == 2


def test_free_ramp_grades_hills_and_raises_dry_causeway_on_islands() -> None:
    # 1) HILLS: free lane between low valley and hilltop gets smoothly graded.
    hills_state = ProjectState(
        map_name="hills_ramp",
        map_width_hu=12288.0,
        map_height_hu=12288.0,
        seed=7,
        routes=(
            Route("hill-road", RouteType.MAIN, (Point2D(-4000.0, -2000.0), Point2D(4000.0, 2000.0)), 768.0),
        ),
        terrain_settings=TerrainSettings(
            style=TerrainStyle.HILLS,
            terrain_height_hu=1600.0,
            walkability_mode=WalkabilityMode.OFF,
        ),
    )
    hills_tr = generate_terrain(hills_state, sampling=GridSampling(97, 97))
    hills_an = analyze_terrain(hills_state, hills_tr, hills_state.terrain_analysis_settings)
    assert hills_an.routes[0].max_centerline_slope_degrees <= 22.0

    # 2) ISLANDS: free lane connecting two islands across water raises a dry causeway above water level.
    islands_state = ProjectState(
        map_name="islands_free_causeway",
        map_width_hu=16384.0,
        map_height_hu=16384.0,
        seed=42,
        be_base=Base(Faction.BE, -4500.0, 0.0),
        nf_base=Base(Faction.NF, 4500.0, 0.0),
        routes=(
            Route("causeway", RouteType.MAIN, (Point2D(-3200.0, 0.0), Point2D(3200.0, 0.0)), 768.0),
        ),
        terrain_settings=TerrainSettings(
            style=TerrainStyle.ISLANDS,
            terrain_height_hu=1152.0,
            base_pad_radius_hu=1536.0,
        ),
    )
    isl_tr = generate_terrain(islands_state, sampling=GridSampling(97, 97))
    assert isl_tr.water_level_hu is not None
    wl = float(isl_tr.water_level_hu)
    for x in np.linspace(-3200.0, 3200.0, 17):
        assert isl_tr.heightfield.sample_world(float(x), 0.0) > wl + 16.0


def test_map_editor_2d_and_3d_support_free_lanes_without_anchors_and_live_ramp_hint() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from ui.map_editor import MapEditor
    from ui.tools import EditorTool, Selection
    from ui.viewport_3d import TerrainViewport3D

    app = QApplication.instance() or QApplication([])
    state = _canyon_plateau_state()
    terrain = generate_terrain(state, sampling=GridSampling(65, 65))
    ctrl = ProjectController(state)
    ctrl.commit_terrain_workflow(ctrl.generation_state, terrain)

    editor = MapEditor(ctrl)
    editor.resize(960, 680)
    editor.show()
    app.processEvents()

    def _screen(x: float, y: float) -> QPoint:
        sc = editor.transform.world_to_screen(Point2D(x, y))
        return QPoint(round(sc.x), round(sc.y))

    try:
        # 1) Start a SIDE_ROUTE in open terrain (no base/resource/junction/route nearby!) & finish with Enter.
        editor.set_tool(EditorTool.SIDE_ROUTE)
        QTest.mouseClick(editor, Qt.MouseButton.LeftButton, pos=_screen(-4000.0, 1400.0))
        assert editor._route_drawing is True
        assert editor._route_start_connection is None
        QTest.mouseClick(editor, Qt.MouseButton.LeftButton, pos=_screen(-4000.0, 5800.0))
        app.processEvents()
        assert len(editor._route_points) == 2
        assert editor.tool_options_bar.finish_route_button.isVisible()
        assert editor.tool_options_bar.finish_route_button.isEnabled()

        # Live ramp elevation & slope hint detects the climb from valley to plateau!
        ramp_hint = editor._active_route_ramp_hint()
        assert ramp_hint is not None and "Auto ramp" in ramp_hint[0]

        QTest.keyClick(editor, Qt.Key.Key_Return)
        app.processEvents()
        assert editor._route_drawing is False
        free_routes = [r for r in ctrl.draft_state.routes if r.start_endpoint is None and r.end_endpoint is None]
        assert len(free_routes) == 1

        # 2) Double-click finishes a second free lane cleanly too.
        QTest.mouseClick(editor, Qt.MouseButton.LeftButton, pos=_screen(3600.0, 1400.0))
        QTest.mouseClick(editor, Qt.MouseButton.LeftButton, pos=_screen(3600.0, 5600.0))
        QTest.mouseDClick(editor, Qt.MouseButton.LeftButton, pos=_screen(3600.0, 5600.0))
        app.processEvents()
        free_routes = [r for r in ctrl.draft_state.routes if r.start_endpoint is None and r.end_endpoint is None]
        assert len(free_routes) == 2

        # 3) Half-free ramp: snaps onto existing main-valley road at start, finishes freely on plateau!
        QTest.mouseClick(editor, Qt.MouseButton.LeftButton, pos=_screen(0.0, 0.0))
        assert editor._route_drawing is True
        assert editor._route_start_connection is not None
        QTest.mouseClick(editor, Qt.MouseButton.LeftButton, pos=_screen(0.0, 5400.0))
        QTest.keyClick(editor, Qt.Key.Key_Return)
        app.processEvents()
        half_free = [r for r in ctrl.draft_state.routes if r.start_endpoint is not None and r.end_endpoint is None]
        assert len(half_free) == 1

        # 3) Selecting a free lane exposes both free endpoints as draggable handles in Select mode.
        editor.set_tool(EditorTool.SELECT)
        target = free_routes[0]
        editor._set_selection(Selection.route(target.route_id))
        controls = editor._route_control_points(target)
        editable = editor._editable_control_indices(target, controls)
        assert 0 in editable and (len(controls) - 1) in editable

        # 4) 3D viewport also draws & commits free lanes without anchor requirements.
        vp = TerrainViewport3D(ctrl)
        vp.set_scene(ctrl.draft_state, terrain, editor.overlay_flags)
        vp.set_tool(EditorTool.MAIN_ROUTE)
        vp._click_route_3d(Point2D(2600.0, -1400.0))
        assert vp._route_drawing is True and vp._route_start is None
        vp._click_route_3d(Point2D(2600.0, -5200.0))
        vp.finish_active_route_3d()
        assert vp._route_drawing is False
        free_routes = [r for r in ctrl.draft_state.routes if r.start_endpoint is None and r.end_endpoint is None]
        assert len(free_routes) == 3
        vp.close()
    finally:
        editor.close()
        app.processEvents()
