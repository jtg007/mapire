"""Pure-core & 2D/3D UI regression tests for the Empires Building Visualizer (AP-5a)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from PySide6.QtCore import QPointF
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from core.analysis.build_areas import DEFAULT_BUILD_SLOPE_DEGREES
from core.analysis.building_visualizer import (
    BUILDING_KIND_ORDER,
    BUILDING_SPECS,
    BuildRuleProfile,
    BuildingIssueKind,
    BuildingKind,
    BuildingPlacementContext,
    PinnedBuildingGhost,
    building_obb_geometry,
    check_building_placement,
    evaluate_building_placement,
    get_building_spec,
    list_building_specs,
)
from core.analysis.footprints import CLEARANCE_HU, HULLS_HU
from core.layout import (
    Base,
    Faction,
    Point2D,
    Resource,
    Route,
    RouteType,
)
from core.project_state import ProjectState
from core.structures import StructureKind, create_structure
from core.terrain.heightfield import HeightField
from core.terrain.walkability import WalkabilityResult, WalkabilityZone
from core.terrain_settings import TerrainSettings
from ui.building_visualizer_tool import (
    BuildingVisualizerOptionsWidget,
    BuildingVisualizerState,
    build_building_visualizer_mesh_3d,
    draw_building_visualizer_2d,
    draw_building_visualizer_hud_3d,
)
from ui.camera_3d import OrbitFlyCamera
from ui.main_window import MainWindow
from ui.project_controller import ProjectController, new_project_state
from ui.tools import EditorTool


def _flat_field(width_hu: float = 8192.0, height_hu: float = 8192.0, z: float = 256.0, grid: int = 65) -> HeightField:
    return HeightField(
        values=np.full((grid, grid), z, dtype=np.float64),
        world_width_hu=width_hu,
        world_height_hu=height_hu,
    )


def _empty_state(
    *,
    width_hu: float = 8192.0,
    height_hu: float = 8192.0,
    be_base: Base | None = None,
    nf_base: Base | None = None,
    resources: tuple[Resource, ...] = (),
    routes: tuple[Route, ...] = (),
    structures: tuple = (),
    water_level_hu: float | None = None,
) -> ProjectState:
    return ProjectState(
        map_name="bv_test",
        map_width_hu=width_hu,
        map_height_hu=height_hu,
        be_base=be_base,
        nf_base=nf_base,
        resources=resources,
        routes=routes,
        structures=structures,
        terrain_settings=TerrainSettings(
            water_level_hu=water_level_hu,
            tree_amount=0.0,
            rock_amount=0.0,
            bush_amount=0.0,
        ),
    )


# ---------------------------------------------------------------- core catalog & geometry


def test_building_catalog_covers_all_16_be_nf_specs_and_matches_footprints_hulls() -> None:
    assert len(BUILDING_SPECS) == 16
    assert len(list_building_specs()) == 16
    assert len(list_building_specs(Faction.BE)) == len(BUILDING_KIND_ORDER) == 8
    assert len(list_building_specs(Faction.NF)) == len(BUILDING_KIND_ORDER) == 8

    # VF & Barracks dimensions MUST stay 1:1 with core/analysis/footprints.py::HULLS_HU
    for fac_key, fac in (("BE", Faction.BE), ("NF", Faction.NF)):
        hull_map = {k: (l, w) for k, l, w in HULLS_HU[fac_key]}
        vf = get_building_spec(fac, BuildingKind.VEHICLE_FACTORY)
        rax = get_building_spec(fac, BuildingKind.BARRACKS)
        assert (vf.length_hu, vf.width_hu) == hull_map["vehicle_factory"]
        assert (rax.length_hu, rax.width_hu) == hull_map["barracks"]
        assert vf.collision_radius_hu == 600.0
        assert vf.cost == 500
        assert rax.cost == 300
        assert get_building_spec(fac, BuildingKind.REFINERY).requires_resource_node is True
        assert get_building_spec(fac, BuildingKind.MG_TURRET).collision_radius_hu == 60.0
        assert get_building_spec(fac, BuildingKind.ML_TURRET).collision_radius_hu == 60.0


@pytest.mark.parametrize("yaw_deg", [0.0, 30.0, 90.0, 135.0, 270.0])
def test_building_obb_geometry_preserves_dimensions_under_rotation(yaw_deg: float) -> None:
    spec = get_building_spec(Faction.BE, BuildingKind.VEHICLE_FACTORY)
    center, hull, clr, trace_c, front = building_obb_geometry(spec, 500.0, -300.0, yaw_deg, clearance_hu=CLEARANCE_HU)
    assert math.hypot(front[0], front[1]) == pytest.approx(1.0, abs=1e-9)
    assert len(hull) == 4
    assert len(clr) == 4
    # Edge 0->1 is length_hu, edge 1->2 is width_hu
    assert math.hypot(hull[1][0] - hull[0][0], hull[1][1] - hull[0][1]) == pytest.approx(spec.length_hu, abs=1e-6)
    assert math.hypot(hull[2][0] - hull[1][0], hull[2][1] - hull[1][1]) == pytest.approx(spec.width_hu, abs=1e-6)
    assert math.hypot(clr[1][0] - clr[0][0], clr[1][1] - clr[0][1]) == pytest.approx(
        spec.length_hu + 2.0 * CLEARANCE_HU, abs=1e-6
    )
    assert math.hypot(clr[2][0] - clr[1][0], clr[2][1] - clr[1][1]) == pytest.approx(
        spec.width_hu + 2.0 * CLEARANCE_HU, abs=1e-6
    )
    # Center offset magnitude matches local hull center offset
    assert math.hypot(center[0] - 500.0, center[1] - (-300.0)) == pytest.approx(
        math.hypot(spec.hull_center_x_hu, spec.hull_center_y_hu), abs=1e-6
    )
    assert trace_c == pytest.approx((500.0, -300.0), abs=1e-6)


# ---------------------------------------------------------------- placement validation checks


def test_flat_clear_terrain_passes_all_checks_deterministically() -> None:
    state = _empty_state()
    field = _flat_field()
    ev1 = check_building_placement(state, field, Faction.BE, BuildingKind.BARRACKS, 0.0, 0.0, 45.0)
    ev2 = check_building_placement(state, field, Faction.BE, BuildingKind.BARRACKS, 0.0, 0.0, 45.0)
    assert ev1 == ev2
    assert ev1.fits is True
    assert ev1.blocking_issues == ()
    assert ev1.max_slope_degrees == pytest.approx(0.0, abs=1e-6)
    assert ev1.ground_z_hu == pytest.approx(256.0, abs=1e-6)


def test_steep_slope_blocks_building_and_reports_fail_points() -> None:
    state = _empty_state()
    grid = 65
    # Ramp sloping ~18 degrees along +X across the center
    xs = np.linspace(-4096.0, 4096.0, grid)
    ramp = np.tile(xs * math.tan(math.radians(18.0)), (grid, 1))
    field = HeightField(values=ramp, world_width_hu=8192.0, world_height_hu=8192.0)

    ev = check_building_placement(state, field, Faction.NF, BuildingKind.RADAR, 0.0, 0.0, 0.0)
    assert ev.fits is False
    kinds = {issue.kind for issue in ev.blocking_issues}
    assert BuildingIssueKind.RING_DROP in kinds
    assert ev.max_slope_degrees > DEFAULT_BUILD_SLOPE_DEGREES
    assert len(ev.fail_points_xy) > 0

    # Strict Map-Design profile also reports SLOPE on the 18° ramp
    ev_strict = check_building_placement(
        state, field, Faction.NF, BuildingKind.RADAR, 0.0, 0.0, 0.0, profile=BuildRuleProfile.STRICT_MAP_DESIGN
    )
    assert ev_strict.fits is False
    assert any(i.kind is BuildingIssueKind.SLOPE for i in ev_strict.blocking_issues)


def test_water_blocks_only_when_water_level_present() -> None:
    field = _flat_field(z=120.0)
    wet_state = _empty_state(water_level_hu=200.0)
    dry_state = _empty_state(water_level_hu=None)

    ev_wet = check_building_placement(
        wet_state, field, Faction.BE, BuildingKind.ARMORY, 0.0, 0.0, 0.0, water_level_hu=200.0
    )
    assert ev_wet.fits is False
    assert any(i.kind is BuildingIssueKind.WATER for i in ev_wet.blocking_issues)

    ev_dry = check_building_placement(
        dry_state, field, Faction.BE, BuildingKind.ARMORY, 0.0, 0.0, 0.0, water_level_hu=None
    )
    assert ev_dry.fits is True


def test_out_of_bounds_route_prop_structure_base_and_resource_obstacles() -> None:
    field = _flat_field()
    route = Route(
        route_id="route-1",
        route_type=RouteType.MAIN,
        points=(Point2D(-3000.0, 0.0), Point2D(3000.0, 0.0)),
        width_hu=448.0,
    )
    struct = create_structure("struct-1", StructureKind.BUNKER, 0.0, 1500.0, yaw_degrees=0.0)
    base = Base(faction=Faction.BE, x=-2000.0, y=-2000.0)
    res = Resource(resource_id="res-1", x=2000.0, y=-2000.0)
    state = _empty_state(be_base=base, resources=(res,), routes=(route,), structures=(struct,))

    ctx = BuildingPlacementContext(state, field, prop_obstacles=((0.0, -1500.0, 96.0),))

    # Out of bounds near east edge
    ev_oob = evaluate_building_placement(ctx, Faction.BE, BuildingKind.VEHICLE_FACTORY, 3800.0, 0.0, 0.0)
    assert not ev_oob.fits
    assert any(i.kind is BuildingIssueKind.OUT_OF_BOUNDS for i in ev_oob.blocking_issues)

    # Overlapping route at y=0: allowed (info-only) in EMPIRES_INGAME, blocked in STRICT_MAP_DESIGN
    ev_route = evaluate_building_placement(ctx, Faction.BE, BuildingKind.BARRACKS, 0.0, 100.0, 0.0)
    assert ev_route.fits is True
    assert any(i.kind is BuildingIssueKind.ROUTE and not i.blocking for i in ev_route.issues)
    ev_route_strict = evaluate_building_placement(
        ctx, Faction.BE, BuildingKind.BARRACKS, 0.0, 100.0, 0.0, profile=BuildRuleProfile.STRICT_MAP_DESIGN
    )
    assert not ev_route_strict.fits
    assert any(i.kind is BuildingIssueKind.ROUTE for i in ev_route_strict.blocking_issues)

    # Overlapping solid prop at (0, -1500)
    ev_prop = evaluate_building_placement(ctx, Faction.BE, BuildingKind.MG_TURRET, 0.0, -1500.0, 0.0)
    assert not ev_prop.fits
    assert any(i.kind is BuildingIssueKind.PROP for i in ev_prop.blocking_issues)

    # Overlapping placed structure at (0, 1500)
    ev_struct = evaluate_building_placement(ctx, Faction.NF, BuildingKind.ARMORY, 0.0, 1500.0, 0.0)
    assert not ev_struct.fits
    assert any(i.kind is BuildingIssueKind.STRUCTURE for i in ev_struct.blocking_issues)

    # Overlapping BE Commander spawn at (-2000, -2000)
    ev_base = evaluate_building_placement(ctx, Faction.BE, BuildingKind.BARRACKS, -2000.0, -2000.0, 0.0)
    assert not ev_base.fits
    assert any(i.kind is BuildingIssueKind.BASE_COMMANDER for i in ev_base.blocking_issues)

    # Non-refinery overlapping resource node -> blocked
    ev_res_block = evaluate_building_placement(ctx, Faction.BE, BuildingKind.BARRACKS, 2000.0, -2000.0, 0.0)
    assert not ev_res_block.fits
    assert any(i.kind is BuildingIssueKind.RESOURCE for i in ev_res_block.blocking_issues)

    # Refinery directly on resource node -> allowed & aligned!
    ev_ref = evaluate_building_placement(ctx, Faction.BE, BuildingKind.REFINERY, 2000.0, -2000.0, 0.0)
    assert ev_ref.fits is True
    assert ev_ref.matched_resource_id == "res-1"


def test_walkability_blocked_zone_and_pinned_ghost_collisions() -> None:
    state = _empty_state()
    field = _flat_field(grid=33)
    labels = np.full((33, 33), -1, dtype=np.int32)
    labels[14:19, 14:19] = 0
    walk = WalkabilityResult(
        zones=(WalkabilityZone(0, 25, 100000.0, 0.0, 0.0, True, False, "override"),),
        zone_labels=labels,
        play_vertex_count=33 * 33 - 25,
    )
    ctx = BuildingPlacementContext(state, field, walkability=walk)
    ev_blocked = evaluate_building_placement(ctx, Faction.BE, BuildingKind.MG_TURRET, 0.0, 0.0, 0.0)
    assert not ev_blocked.fits
    assert any(i.kind is BuildingIssueKind.WALKABILITY_BLOCK for i in ev_blocked.blocking_issues)

    # Pinned VF at (-1800, 1800) blocks overlapping Barracks, allows spaced Barracks
    pin = PinnedBuildingGhost(1, Faction.BE, BuildingKind.VEHICLE_FACTORY, -1800.0, 1800.0, 0.0)
    ev_overlap = evaluate_building_placement(
        ctx, Faction.BE, BuildingKind.BARRACKS, -1500.0, 1800.0, 0.0, pinned_ghosts=(pin,)
    )
    assert not ev_overlap.fits
    assert any(i.kind is BuildingIssueKind.PINNED_BUILDING for i in ev_overlap.blocking_issues)

    ev_clear = evaluate_building_placement(
        ctx, Faction.BE, BuildingKind.BARRACKS, 1800.0, 1800.0, 0.0, pinned_ghosts=(pin,)
    )
    assert ev_clear.fits is True


# ---------------------------------------------------------------- UI widget, 2D/3D render & MainWindow sync


def test_building_visualizer_ui_widget_2d_paint_and_3d_mesh_hud() -> None:
    _app = QApplication.instance() or QApplication([])
    state = _empty_state()
    field = _flat_field()
    bstate = BuildingVisualizerState()
    widget = BuildingVisualizerOptionsWidget(None, state=bstate)

    assert bstate.faction is Faction.BE
    assert bstate.rule_profile is BuildRuleProfile.EMPIRES_INGAME
    assert widget.profile_buttons[BuildRuleProfile.EMPIRES_INGAME].isChecked()
    widget.profile_buttons[BuildRuleProfile.STRICT_MAP_DESIGN].click()
    assert bstate.rule_profile is BuildRuleProfile.STRICT_MAP_DESIGN
    widget.profile_buttons[BuildRuleProfile.EMPIRES_INGAME].click()
    assert bstate.rule_profile is BuildRuleProfile.EMPIRES_INGAME
    widget.faction_buttons[Faction.NF].click()
    assert bstate.faction is Faction.NF
    assert "1334×1656" in widget.building_combo.itemText(0)

    widget.rotate_yaw(45.0)
    assert bstate.yaw_degrees == pytest.approx(45.0)

    bstate.pin_at(-1200.0, 800.0)
    widget.sync_from_state()
    assert widget.clear_pins_btn.isEnabled()
    assert "1" in widget.clear_pins_btn.text()

    ctx = BuildingPlacementContext(state, field)
    live_ev = evaluate_building_placement(ctx, bstate.faction, bstate.kind, 800.0, -600.0, bstate.yaw_degrees)
    pin_ev = evaluate_building_placement(ctx, bstate.faction, bstate.kind, -1200.0, 800.0, 45.0)
    widget.update_live_status(live_ev)
    assert "Fits" in widget.status_badge.text()

    # 2D QPainter smoke test
    img = QImage(320, 240, QImage.Format.Format_ARGB32)
    img.fill(0)
    painter = QPainter(img)
    draw_building_visualizer_2d(
        painter,
        lambda x, y: QPointF(160.0 + x * 0.03, 120.0 - y * 0.03),
        0.03,
        live_ev,
        ((bstate.pinned_ghosts[0], pin_ev),),
    )
    painter.end()

    # 3D mesh + screen-projected HUD smoke test
    mesh = build_building_visualizer_mesh_3d(
        field, live_ev, ((bstate.pinned_ghosts[0], pin_ev),), show_trace_ring=True, show_clearance=True
    )
    assert mesh.vertex_count > 0
    assert mesh.vertices.shape == (mesh.vertex_count, 9)
    assert np.all(np.isfinite(mesh.vertices))

    cam = OrbitFlyCamera()
    cam.preset_overview(8192.0, 8192.0, 256.0)
    mvp = cam.mvp_matrix(320.0 / 240.0)
    painter2 = QPainter(img)
    draw_building_visualizer_hud_3d(painter2, 320.0, 240.0, mvp, live_ev, ((bstate.pinned_ghosts[0], pin_ev),))
    painter2.end()


def test_main_window_building_visualizer_2d_3d_shared_state() -> None:
    _app = QApplication.instance() or QApplication([])
    win = MainWindow(ProjectController(new_project_state()), game_dir=None, settings=None)
    try:
        win.map_editor.set_tool(EditorTool.BUILDING_VISUALIZER)
        assert win.map_editor.tool_options_bar.building_visualizer_widget.isVisibleTo(win.map_editor.tool_options_bar)
        win.map_editor.tool_options_bar.building_visualizer_widget.rotate_yaw(30.0)
        win.map_editor._press_building_visualizer(Point2D(256.0, -512.0))
        assert len(win._building_visualizer_state.pinned_ghosts) == 1

        vp = win._ensure_viewport_3d()
        assert vp.building_visualizer_state is win.map_editor.building_visualizer_state
        assert vp.building_visualizer_state.yaw_degrees == pytest.approx(30.0)
        assert len(vp.building_visualizer_state.pinned_ghosts) == 1

        # Rotating in 3D reflects immediately in 2D
        vp.tool_options_bar.building_visualizer_widget.rotate_yaw(15.0)
        assert win.map_editor.building_visualizer_state.yaw_degrees == pytest.approx(45.0)

        # Render full 2D MapEditor frame with active hover + pinned ghost
        win.map_editor._hover_world = Point2D(0.0, 0.0)
        win.map_editor.resize(640, 480)
        frame = QImage(640, 480, QImage.Format.Format_ARGB32)
        win.map_editor.render(frame)
    finally:
        win.close()
