"""Tests for structure-preserving symmetry measurement, repair & Undo/Redo (D-165)."""

from __future__ import annotations

import math

import pytest

from core import (
    Base,
    BuildPlot,
    Faction,
    FixSymmetry,
    Junction,
    ManualProp,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    SculptKind,
    SculptStroke,
    SymmetryFixOptions,
    SymmetryMode,
    SymmetryStrategy,
    TerrainSettings,
    TerrainStyle,
    analyze_layout,
    average_symmetric_yaw,
    ensure_valid,
    evaluate_catmull_rom,
    fix_symmetry,
    format_symmetry_report,
    generate_terrain,
    measure_symmetry,
    resolve_symmetry_mode,
    symmetric_point,
    symmetric_yaw,
    transform_point,
)
from ui.project_controller import ProjectController


def _base_state(
    *,
    width: float = 24576.0,
    height: float = 20480.0,
    style: TerrainStyle = TerrainStyle.CANYON,
    be_base: Base | None = Base(Faction.BE, -9000.0, -4000.0),
    nf_base: Base | None = Base(Faction.NF, 9400.0, 3600.0),
    resources: tuple[Resource, ...] = (),
    junctions: tuple[Junction, ...] = (),
    routes: tuple[Route, ...] = (),
    build_plots: tuple[BuildPlot, ...] = (),
    manual_props: tuple[ManualProp, ...] = (),
    map_zones: tuple = (),
    sculpt_strokes: tuple[SculptStroke, ...] = (),
    walkability_overrides: tuple[tuple[float, float, bool], ...] = (),
) -> ProjectState:
    return ProjectState(
        map_name="sym_test",
        map_width_hu=width,
        map_height_hu=height,
        seed=42,
        be_base=be_base,
        nf_base=nf_base,
        resources=resources,
        junctions=junctions,
        routes=routes,
        build_plots=build_plots,
        manual_props=manual_props,
        map_zones=map_zones,
        terrain_settings=TerrainSettings(
            style=style,
            terrain_height_hu=768.0,
            sculpt_strokes=sculpt_strokes,
            walkability_overrides=walkability_overrides,
        ),
    )


def test_basic_point_and_yaw_symmetry_math() -> None:
    p = Point2D(1200.0, -800.0)
    assert symmetric_point(p, SymmetryMode.OFF) is None
    assert symmetric_point(p, SymmetryMode.POINT_180) == Point2D(-1200.0, 800.0)
    assert symmetric_point(p, SymmetryMode.MIRROR_X) == Point2D(-1200.0, -800.0)
    assert symmetric_point(p, SymmetryMode.MIRROR_Y) == Point2D(1200.0, 800.0)

    assert symmetric_yaw(30.0, SymmetryMode.POINT_180) == pytest.approx(210.0)
    assert symmetric_yaw(30.0, SymmetryMode.MIRROR_X) == pytest.approx(150.0)
    assert symmetric_yaw(30.0, SymmetryMode.MIRROR_Y) == pytest.approx(330.0)

    # Circular wrap-around average: 355° and (5° mirrored by 180° -> 185°; b_in_a = 5°) => 0° and 180°
    ya, yb = average_symmetric_yaw(355.0, 185.0, SymmetryMode.POINT_180)
    assert min(ya, 360.0 - ya) < 1e-6
    assert abs(yb - 180.0) < 1e-6


def test_auto_mode_detection_matches_landscape_archetypes() -> None:
    canyon = _base_state(style=TerrainStyle.CANYON)
    assert resolve_symmetry_mode(canyon, SymmetryMode.OFF) is SymmetryMode.POINT_180

    islands = _base_state(style=TerrainStyle.ISLANDS)
    assert resolve_symmetry_mode(islands, SymmetryMode.OFF) is SymmetryMode.POINT_180

    coast_we = _base_state(
        style=TerrainStyle.COAST,
        be_base=Base(Faction.BE, -8000.0, 1000.0),
        nf_base=Base(Faction.NF, 8200.0, 1100.0),
    )
    assert resolve_symmetry_mode(coast_we, SymmetryMode.OFF) is SymmetryMode.MIRROR_X

    coast_ns = _base_state(
        style=TerrainStyle.COAST,
        be_base=Base(Faction.BE, -1000.0, -7500.0),
        nf_base=Base(Faction.NF, -1200.0, 7400.0),
    )
    assert resolve_symmetry_mode(coast_ns, SymmetryMode.OFF) is SymmetryMode.MIRROR_Y

    flat_mx = _base_state(
        style=TerrainStyle.FLAT,
        be_base=Base(Faction.BE, -7000.0, 3000.0),
        nf_base=Base(Faction.NF, 7100.0, 3050.0),
    )
    assert resolve_symmetry_mode(flat_mx, SymmetryMode.OFF) is SymmetryMode.MIRROR_X


def test_bases_balanced_missing_mirrored_and_collapse_protected() -> None:
    # 1. Both bases slightly uneven -> averaged symmetrically
    state = _base_state(
        be_base=Base(Faction.BE, -9000.0, -4000.0),
        nf_base=Base(Faction.NF, 9400.0, 3600.0),
    )
    res = fix_symmetry(state, SymmetryFixOptions(mode=SymmetryMode.POINT_180))
    assert res.changed
    assert res.state.be_base == Base(Faction.BE, -9200.0, -3800.0)
    assert res.state.nf_base == Base(Faction.NF, 9200.0, 3800.0)
    assert res.after.is_symmetric

    # 2. Only BE base placed -> NF base mirrored automatically
    only_be = _base_state(be_base=Base(Faction.BE, -8000.0, -2000.0), nf_base=None)
    res2 = fix_symmetry(only_be, SymmetryFixOptions(mode=SymmetryMode.POINT_180))
    assert res2.state.nf_base == Base(Faction.NF, 8000.0, 2000.0)
    assert res2.report.bases_added == 1

    # 3. Collapse guard: BE & NF along Y axis (x ~ 0), user forces MIRROR_X -> must NOT collapse!
    ns_bases = _base_state(
        be_base=Base(Faction.BE, -100.0, -7000.0),
        nf_base=Base(Faction.NF, 100.0, 7000.0),
    )
    res3 = fix_symmetry(ns_bases, SymmetryFixOptions(mode=SymmetryMode.MIRROR_X))
    assert res3.report.warnings
    assert res3.state.be_base == ns_bases.be_base
    assert res3.state.nf_base == ns_bases.nf_base


def test_structure_preserving_nodes_pair_center_snap_and_unmatched_mirror() -> None:
    # 2 BE-side + 2 slightly shifted NF-side resources, 1 slightly off-center contested resource,
    # and 1 extra BE-only flank resource far from the others.
    resources = (
        Resource("res-be-1", -5000.0, -2000.0),
        Resource("res-nf-1", 5300.0, 1800.0),
        Resource("res-be-2", -4500.0, 3200.0),
        Resource("res-nf-2", 4200.0, -3000.0),
        Resource("res-mid", 80.0, -40.0),          # contested center -> must snap to (0, 0), NOT double!
        Resource("res-be-flank", -7500.0, 5200.0), # one-sided -> kept + mirrored counterpart!
    )
    state = _base_state(resources=resources)
    res = fix_symmetry(state, SymmetryFixOptions(mode=SymmetryMode.POINT_180))
    assert res.changed
    assert res.after.is_symmetric
    assert res.after.max_position_error_hu <= 1e-6

    # Count: 4 paired + 1 snapped center + 1 original flank + 1 mirrored flank = 7 (NOT 8!)
    assert len(res.state.resources) == 7
    by_id = {r.resource_id: r for r in res.state.resources}
    assert by_id["res-mid"].x == pytest.approx(0.0)
    assert by_id["res-mid"].y == pytest.approx(0.0)
    assert by_id["res-be-1"].x == pytest.approx(-5150.0)
    assert by_id["res-be-1"].y == pytest.approx(-1900.0)
    assert by_id["res-nf-1"].x == pytest.approx(5150.0)
    assert by_id["res-nf-1"].y == pytest.approx(1900.0)
    # Original one-sided flank kept at exact spot, mirrored counterpart added
    assert by_id["res-be-flank"].x == pytest.approx(-7500.0)
    assert by_id["res-be-flank"].y == pytest.approx(5200.0)
    mirrored_flanks = [r for r in res.state.resources if r.resource_id.startswith("resource-sym-")]
    assert len(mirrored_flanks) == 1
    assert mirrored_flanks[0].x == pytest.approx(7500.0)
    assert mirrored_flanks[0].y == pytest.approx(-5200.0)


def test_routes_splines_connectivity_and_idempotence() -> None:
    be = Base(Faction.BE, -9000.0, -3000.0)
    nf = Base(Faction.NF, 9400.0, 2600.0)
    j_be = Junction("j-be", -4000.0, 2500.0)
    j_nf = Junction("j-nf", 4400.0, -2100.0)
    r_mid = Resource("r-mid", 110.0, -70.0)
    r_flank = Resource("r-flank", -6000.0, 5000.0)

    # 1) Direct BE <-> NF spline route (self-symmetric bridge) with slightly skewed handles
    bridge_cp = (
        Point2D(be.x, be.y),
        Point2D(-3000.0, -1200.0),
        Point2D(100.0, 50.0),
        Point2D(3200.0, 900.0),
        Point2D(nf.x, nf.y),
    )
    bridge = Route(
        route_id="main-bridge",
        route_type=RouteType.MAIN,
        points=evaluate_catmull_rom(bridge_cp),
        width_hu=1024.0,
        start_endpoint=RouteEndpoint.base(Faction.BE),
        end_endpoint=RouteEndpoint.base(Faction.NF),
        control_points=bridge_cp,
    )

    # 2) Paired flank routes (one MAIN 1024, one SIDE 800 -> unified to MAIN 912)
    flank_be = Route(
        route_id="flank-be",
        route_type=RouteType.MAIN,
        points=(Point2D(be.x, be.y), Point2D(-7000.0, 400.0), Point2D(j_be.x, j_be.y)),
        width_hu=1024.0,
        start_endpoint=RouteEndpoint.base(Faction.BE),
        end_endpoint=RouteEndpoint.junction("j-be"),
    )
    flank_nf = Route(
        route_id="flank-nf",
        route_type=RouteType.SIDE,
        points=(Point2D(nf.x, nf.y), Point2D(6600.0, -200.0), Point2D(j_nf.x, j_nf.y)),
        width_hu=800.0,
        start_endpoint=RouteEndpoint.base(Faction.NF),
        end_endpoint=RouteEndpoint.junction("j-nf"),
    )

    # 3) One-sided branch from j-be to r-flank -> must be preserved + mirrored to j-nf <-> mirrored resource!
    branch_be = Route(
        route_id="branch-be",
        route_type=RouteType.SIDE,
        points=(Point2D(j_be.x, j_be.y), Point2D(-5200.0, 3900.0), Point2D(r_flank.x, r_flank.y)),
        width_hu=768.0,
        start_endpoint=RouteEndpoint.junction("j-be"),
        end_endpoint=RouteEndpoint.resource("r-flank"),
    )

    # 4) Spur from j-be to center resource -> paired mirror spur from j-nf to r-mid!
    spur_be = Route(
        route_id="spur-be",
        route_type=RouteType.SIDE,
        points=(Point2D(j_be.x, j_be.y), Point2D(r_mid.x, r_mid.y)),
        width_hu=768.0,
        start_endpoint=RouteEndpoint.junction("j-be"),
        end_endpoint=RouteEndpoint.resource("r-mid"),
    )

    state = _base_state(
        be_base=be,
        nf_base=nf,
        resources=(r_mid, r_flank),
        junctions=(j_be, j_nf),
        routes=(bridge, flank_be, flank_nf, branch_be, spur_be),
    )

    before_analysis = analyze_layout(state)
    assert before_analysis.connectivity.base_connectivity

    res = fix_symmetry(state, SymmetryFixOptions(mode=SymmetryMode.POINT_180))
    assert res.changed
    assert res.terrain_invalidated
    ensure_valid(res.state)
    assert res.after.is_symmetric

    after_analysis = analyze_layout(res.state)
    assert after_analysis.connectivity.base_connectivity
    assert after_analysis.connectivity.unreachable_resources == ()
    # Redundancy improved from 1 to >= 2 because spur-be was mirrored across center resource!
    assert after_analysis.route_redundancy.edge_disjoint_paths_be_nf >= before_analysis.route_redundancy.edge_disjoint_paths_be_nf

    # Check spline bridge preserved control_points & exact symmetry
    routes_by_id = {r.route_id: r for r in res.state.routes}
    fixed_bridge = routes_by_id["main-bridge"]
    assert fixed_bridge.control_points is not None
    assert len(fixed_bridge.control_points) == 5
    mid_cp = fixed_bridge.control_points[2]
    assert mid_cp.x == pytest.approx(0.0, abs=1e-6)
    assert mid_cp.y == pytest.approx(0.0, abs=1e-6)
    assert fixed_bridge.points[0] == Point2D(res.state.be_base.x, res.state.be_base.y)
    assert fixed_bridge.points[-1] == Point2D(res.state.nf_base.x, res.state.nf_base.y)

    # Check paired routes unified type & width
    assert routes_by_id["flank-be"].route_type is RouteType.MAIN
    assert routes_by_id["flank-nf"].route_type is RouteType.MAIN
    assert routes_by_id["flank-be"].width_hu == pytest.approx(912.0)
    assert routes_by_id["flank-nf"].width_hu == pytest.approx(912.0)

    # Idempotence: second fix must be an exact no-op
    res_again = fix_symmetry(res.state, SymmetryFixOptions(mode=SymmetryMode.POINT_180))
    assert not res_again.changed
    assert res_again.state == res.state
    assert "Fixed 180° symmetry" in format_symmetry_report(res.report)


def test_axis_road_vs_bow_route_under_mirror_x() -> None:
    j_north = Junction("j-n", 40.0, 5000.0)
    j_south = Junction("j-s", -30.0, -5000.0)
    # 1) Road hugging X=0 axis -> stays 1 road snapped to X=0
    axis_road = Route(
        "axis-road",
        RouteType.MAIN,
        (Point2D(40.0, 5000.0), Point2D(60.0, 0.0), Point2D(-30.0, -5000.0)),
        1024.0,
        RouteEndpoint.junction("j-n"),
        RouteEndpoint.junction("j-s"),
    )
    # 2) Bow route curving far west (-3500, 0) -> gets mirrored east bow (+3500, 0)!
    west_bow = Route(
        "west-bow",
        RouteType.SIDE,
        (Point2D(40.0, 5000.0), Point2D(-3500.0, 0.0), Point2D(-30.0, -5000.0)),
        768.0,
        RouteEndpoint.junction("j-n"),
        RouteEndpoint.junction("j-s"),
    )
    state = _base_state(
        style=TerrainStyle.COAST,
        be_base=Base(Faction.BE, -8000.0, 0.0),
        nf_base=Base(Faction.NF, 8000.0, 0.0),
        junctions=(j_north, j_south),
        routes=(axis_road, west_bow),
    )
    res = fix_symmetry(state, SymmetryFixOptions(mode=SymmetryMode.MIRROR_X))
    assert res.after.is_symmetric
    assert len(res.state.routes) == 3  # 1 axis road + west bow + mirrored east bow
    r_axis = next(r for r in res.state.routes if r.route_id == "axis-road")
    assert all(abs(p.x) < 1e-6 for p in r_axis.points)
    mir_bows = [r for r in res.state.routes if r.route_id.startswith("route-sym-")]
    assert len(mir_bows) == 1
    assert any(p.x > 3000.0 for p in mir_bows[0].points)


def test_plots_props_sculpts_and_walkability_overrides() -> None:
    plots = (
        BuildPlot("p-be-1", -6000.0, -2000.0, 1400.0, Faction.BE),
        BuildPlot("p-nf-1", 6200.0, 1900.0, 1600.0, Faction.NF),
        BuildPlot("p-be-extra", -4000.0, 4000.0, 1536.0, Faction.BE),
        BuildPlot("p-mid", 50.0, -40.0, 1536.0, None),
    )
    props = (
        ManualProp("tree-a", "tree", -3000.0, 1000.0, yaw_degrees=355.0, variant=2, z_offset_hu=4.0),
        ManualProp("tree-b", "tree", 3100.0, -1050.0, yaw_degrees=185.0, variant=0, z_offset_hu=8.0),
        ManualProp("rock-one", "rock_large", -5000.0, 2500.0, yaw_degrees=45.0, variant=1, z_offset_hu=0.0),
    )
    # One already-symmetric sculpt pair (must NOT double!) + one one-sided sculpt stroke (must mirror!)
    sculpts = (
        SculptStroke(SculptKind.RAISE, (Point2D(-4000.0, -1000.0), Point2D(-3500.0, -1200.0)), 600.0, 120.0),
        SculptStroke(SculptKind.RAISE, (Point2D(4000.0, 1000.0), Point2D(3500.0, 1200.0)), 600.0, 120.0),
        SculptStroke(SculptKind.LOWER, (Point2D(-2000.0, 4000.0),), 500.0, 90.0),
    )
    overrides = ((-3000.0, 2000.0, True),)

    state = _base_state(
        be_base=Base(Faction.BE, -8000.0, -2000.0),
        nf_base=Base(Faction.NF, 8000.0, 2000.0),
        build_plots=plots,
        manual_props=props,
        sculpt_strokes=sculpts,
        walkability_overrides=overrides,
    )
    res = fix_symmetry(state, SymmetryFixOptions(mode=SymmetryMode.POINT_180))
    assert res.changed
    assert res.after.is_symmetric

    # Plots: 2 paired + 1 mirrored BE-extra (now NF) + 1 center shared = 5
    assert len(res.state.build_plots) == 5
    by_pid = {p.plot_id: p for p in res.state.build_plots}
    assert by_pid["p-be-1"].radius_hu == pytest.approx(1500.0)
    assert by_pid["p-nf-1"].radius_hu == pytest.approx(1500.0)
    assert by_pid["p-mid"].x == pytest.approx(0.0) and by_pid["p-mid"].faction is None
    mir_plot = next(p for p in res.state.build_plots if p.plot_id.startswith("plot-sym-"))
    assert mir_plot.faction is Faction.NF
    assert mir_plot.x == pytest.approx(4000.0) and mir_plot.y == pytest.approx(-4000.0)

    # Props: 2 balanced trees + 1 original rock + 1 mirrored rock = 4
    assert len(res.state.manual_props) == 4
    p_by_id = {p.prop_id: p for p in res.state.manual_props}
    assert p_by_id["tree-a"].variant == p_by_id["tree-b"].variant
    assert p_by_id["tree-a"].z_offset_hu == pytest.approx(6.0)
    assert p_by_id["tree-b"].z_offset_hu == pytest.approx(6.0)
    mir_rock = next(p for p in res.state.manual_props if p.prop_id.startswith("prop-sym-"))
    assert mir_rock.kind_id == "rock_large"
    assert mir_rock.yaw_degrees == pytest.approx(225.0)

    # Sculpts: 2 (already-symmetric pair NOT doubled!) + 2 (mirrored one-sided) = 4
    assert len(res.state.terrain_settings.sculpt_strokes) == 4

    # Walkability overrides: 1 original + 1 mirrored = 2
    assert len(res.state.terrain_settings.walkability_overrides) == 2

    # Idempotent
    assert not fix_symmetry(res.state, SymmetryFixOptions(mode=SymmetryMode.POINT_180)).changed


def test_mirror_be_to_nf_preserves_center_and_crossing_route() -> None:
    be = Base(Faction.BE, -8000.0, -2000.0)
    nf = Base(Faction.NF, 9500.0, 1000.0)
    res_be = Resource("res-be", -5000.0, 2000.0)
    res_nf_old = Resource("res-nf-junk", 2000.0, 5000.0)
    res_center = Resource("res-center", 60.0, -50.0)
    main_route = Route(
        "r-main",
        RouteType.MAIN,
        (Point2D(be.x, be.y), Point2D(-4000.0, -1500.0), Point2D(500.0, 300.0), Point2D(nf.x, nf.y)),
        1024.0,
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.base(Faction.NF),
    )
    be_branch = Route(
        "r-be-branch",
        RouteType.SIDE,
        (Point2D(be.x, be.y), Point2D(res_be.x, res_be.y)),
        768.0,
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.resource("res-be"),
    )
    state = _base_state(
        be_base=be,
        nf_base=nf,
        resources=(res_be, res_nf_old, res_center),
        routes=(main_route, be_branch),
    )
    res = fix_symmetry(
        state,
        SymmetryFixOptions(mode=SymmetryMode.POINT_180, strategy=SymmetryStrategy.MIRROR_BE_TO_NF),
    )
    assert res.changed
    ensure_valid(res.state)
    assert res.state.be_base == be
    assert res.state.nf_base == Base(Faction.NF, 8000.0, 2000.0)
    assert res.after.is_symmetric
    # Center resource preserved at (0, 0), BE resource mirrored to (5000, -2000), NF junk replaced
    by_id = {r.resource_id: r for r in res.state.resources}
    assert "res-center" in by_id and by_id["res-center"].x == pytest.approx(0.0)
    assert any(abs(r.x - 5000.0) < 1e-3 and abs(r.y + 2000.0) < 1e-3 for r in res.state.resources)
    # Main crossing route still connects BE <-> NF!
    analysis = analyze_layout(res.state)
    assert analysis.connectivity.base_connectivity


def test_controller_undo_redo_and_props_only_preserves_terrain() -> None:
    # Already-symmetric layout + generated terrain + 1 asymmetric manual prop
    sym_state = _base_state(
        style=TerrainStyle.FLAT,
        be_base=Base(Faction.BE, -6000.0, 0.0),
        nf_base=Base(Faction.NF, 6000.0, 0.0),
        manual_props=(ManualProp("p1", "tree", -2000.0, 1500.0, yaw_degrees=30.0),),
    )
    terrain = generate_terrain(sym_state, grid_width=17, grid_height=17)
    with_terrain = ProjectState(
        map_name=sym_state.map_name,
        map_width_hu=sym_state.map_width_hu,
        map_height_hu=sym_state.map_height_hu,
        seed=sym_state.seed,
        be_base=sym_state.be_base,
        nf_base=sym_state.nf_base,
        manual_props=sym_state.manual_props,
        terrain_settings=sym_state.terrain_settings,
        terrain_result=terrain,
    )
    controller = ProjectController(with_terrain)
    result = controller.fix_symmetry(SymmetryFixOptions(mode=SymmetryMode.POINT_180))
    assert result.changed
    assert not result.terrain_invalidated
    assert controller.state.terrain_result is terrain  # Terrain NOT unnecessarily invalidated!
    assert len(controller.state.manual_props) == 2

    # Second call is a no-op and does NOT add an undo entry
    second = controller.fix_symmetry(SymmetryFixOptions(mode=SymmetryMode.POINT_180))
    assert not second.changed

    # Single Ctrl+Z restores exact original state
    controller.undo()
    assert len(controller.state.manual_props) == 1
    assert controller.state.terrain_result is terrain

    # Redo restores symmetric state
    controller.redo()
    assert len(controller.state.manual_props) == 2


def test_controller_combined_layout_and_props_with_committed_terrain() -> None:
    mixed = _base_state(
        style=TerrainStyle.FLAT,
        be_base=Base(Faction.BE, -6000.0, 0.0),
        nf_base=Base(Faction.NF, 6400.0, 200.0),
        manual_props=(ManualProp("p1", "tree", -2000.0, 1500.0, yaw_degrees=30.0),),
    )
    terrain = generate_terrain(mixed, grid_width=17, grid_height=17)
    with_terrain = ProjectState(
        map_name=mixed.map_name,
        map_width_hu=mixed.map_width_hu,
        map_height_hu=mixed.map_height_hu,
        seed=mixed.seed,
        be_base=mixed.be_base,
        nf_base=mixed.nf_base,
        manual_props=mixed.manual_props,
        terrain_settings=mixed.terrain_settings,
        terrain_result=terrain,
    )
    controller = ProjectController(with_terrain)
    result = controller.fix_symmetry(SymmetryFixOptions(mode=SymmetryMode.POINT_180))
    assert result.changed
    assert result.terrain_invalidated
    assert len(controller.state.manual_props) == 2
    assert controller.state.be_base == Base(Faction.BE, -6200.0, -100.0)
    assert controller.state.nf_base == Base(Faction.NF, 6200.0, 100.0)

    # Single undo restores BOTH old bases, old props, and old committed terrain!
    controller.undo()
    assert len(controller.state.manual_props) == 1
    assert controller.state.be_base == mixed.be_base
    assert controller.state.terrain_result is terrain


def test_ui_fix_symmetry_button_menu_and_vmf_visibility() -> None:
    from PySide6.QtWidgets import QApplication
    from ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    assert app is not None

    state = _base_state(
        style=TerrainStyle.CANYON,
        be_base=Base(Faction.BE, -8000.0, -3000.0),
        nf_base=Base(Faction.NF, 8400.0, 2600.0),
        resources=(
            Resource("r-mid", 75.0, -50.0),
            Resource("r-be", -5000.0, 2000.0),
        ),
    )
    win = MainWindow(ProjectController(state), settings=None, game_dir=None)
    try:
        bar = win.map_editor.layers_bar
        btn = bar.fix_symmetry_button
        assert btn.isVisibleTo(bar)

        # Live status check updates before menu shows
        btn._refresh_status_label()
        assert "max Δ" in btn._status_action.text()

        # 1-click button click fixes symmetry
        btn.click()
        assert win.controller.measure_symmetry(SymmetryMode.POINT_180).is_symmetric
        assert len(win.controller.draft_state.resources) == 3  # center snapped + r-be + mirrored partner

        # Live status now reports already symmetric
        btn._refresh_status_label()
        assert "Already symmetric" in btn._status_action.text()

        # VMF mode hides the Fix Sym button
        bar.set_vmf_mode(True)
        assert not btn.isVisibleTo(bar)
        bar.set_vmf_mode(False)
        assert btn.isVisibleTo(bar)

        # Edit menu action exists & works after Undo
        win._undo()
        assert not win.controller.measure_symmetry(SymmetryMode.POINT_180).is_symmetric
        win._actions["fix_symmetry"].trigger()
        assert win.controller.measure_symmetry(SymmetryMode.POINT_180).is_symmetric
        # Fix Sym must not enable or flash symmetry guide lines on its own
        assert win.map_editor.symmetry_mode is SymmetryMode.OFF

        # Split button uses dedicated non-clipped stylesheet objectName
        assert btn.objectName() == "mapLayerSplitButton"

        # Dropdown 4-Way Straighten action straightens slanted bases onto Y=0
        btn._act_straighten_4way.trigger()
        assert win.controller.measure_symmetry(SymmetryMode.QUAD_XY).is_symmetric
        assert win.controller.draft_state.be_base.y == pytest.approx(0.0, abs=1e-6)
        assert win.controller.draft_state.nf_base.y == pytest.approx(0.0, abs=1e-6)
        assert win.map_editor.symmetry_mode is SymmetryMode.OFF
    finally:
        win.controller._saved_state = win.controller.document_state
        win.close()
        win.deleteLater()
        app.processEvents()


def test_quad_xy_straightens_slanted_parallelogram_without_doubling_nodes() -> None:
    """Exact user scenario: 180°-symmetric slanted parallelogram straightened into a clean diamond."""

    nf = Base(Faction.NF, -7800.0, 3200.0)
    be = Base(Faction.BE, 7800.0, -3200.0)
    r1 = Resource("resource-1", 2300.0, 5600.0)
    r2 = Resource("resource-2", -2300.0, -5600.0)
    routes = (
        Route("r-main", RouteType.MAIN, (Point2D(nf.x, nf.y), Point2D(be.x, be.y)), 1024.0, RouteEndpoint.base(Faction.NF), RouteEndpoint.base(Faction.BE)),
        Route("r-nf-1", RouteType.SIDE, (Point2D(nf.x, nf.y), Point2D(r1.x, r1.y)), 1024.0, RouteEndpoint.base(Faction.NF), RouteEndpoint.resource("resource-1")),
        Route("r-be-2", RouteType.SIDE, (Point2D(be.x, be.y), Point2D(r2.x, r2.y)), 1024.0, RouteEndpoint.base(Faction.BE), RouteEndpoint.resource("resource-2")),
        Route("r-nf-2", RouteType.SIDE, (Point2D(nf.x, nf.y), Point2D(r2.x, r2.y)), 1024.0, RouteEndpoint.base(Faction.NF), RouteEndpoint.resource("resource-2")),
        Route("r-be-1", RouteType.SIDE, (Point2D(be.x, be.y), Point2D(r1.x, r1.y)), 1024.0, RouteEndpoint.base(Faction.BE), RouteEndpoint.resource("resource-1")),
        Route("r-mid", RouteType.SIDE, (Point2D(r1.x, r1.y), Point2D(r2.x, r2.y)), 1024.0, RouteEndpoint.resource("resource-1"), RouteEndpoint.resource("resource-2")),
    )
    state = _base_state(
        width=22528.0,
        height=16384.0,
        be_base=be,
        nf_base=nf,
        resources=(r1, r2),
        routes=routes,
    )
    # Already 180° symmetric, NOT 4-way symmetric
    assert measure_symmetry(state, SymmetryMode.POINT_180).is_symmetric
    assert not measure_symmetry(state, SymmetryMode.QUAD_XY).is_symmetric

    res = fix_symmetry(state, SymmetryFixOptions(mode=SymmetryMode.QUAD_XY))
    assert res.changed
    ensure_valid(res.state)

    # Exact structure preserved: still 2 resources and 6 routes (ZERO duplication!)
    assert len(res.state.resources) == 2
    assert len(res.state.routes) == 6
    assert res.state.nf_base == Base(Faction.NF, -7800.0, 0.0)
    assert res.state.be_base == Base(Faction.BE, 7800.0, 0.0)
    by_id = {r.resource_id: r for r in res.state.resources}
    assert by_id["resource-1"].x == pytest.approx(0.0, abs=1e-6)
    assert by_id["resource-1"].y == pytest.approx(5600.0, abs=1e-6)
    assert by_id["resource-2"].x == pytest.approx(0.0, abs=1e-6)
    assert by_id["resource-2"].y == pytest.approx(-5600.0, abs=1e-6)

    # Symmetric under ALL THREE groups simultaneously (Mirror X, Mirror Y, 180° Point, and 4-Way!)
    assert res.after.is_symmetric
    assert measure_symmetry(res.state, SymmetryMode.MIRROR_X).is_symmetric
    assert measure_symmetry(res.state, SymmetryMode.MIRROR_Y).is_symmetric
    assert measure_symmetry(res.state, SymmetryMode.POINT_180).is_symmetric

    # Every resource now equidistant from BE and NF (delta = 0 HU!)
    analysis = analyze_layout(res.state)
    assert analysis.connectivity.base_connectivity
    assert analysis.route_redundancy.edge_disjoint_paths_be_nf == 3
    for ra in analysis.resources:
        assert ra.absolute_delta_hu == pytest.approx(0.0, abs=1e-3)

    # 100% idempotent
    assert not fix_symmetry(res.state, SymmetryFixOptions(mode=SymmetryMode.QUAD_XY)).changed


def test_quad_xy_completes_three_of_four_corners_and_preserves_plot_factions() -> None:
    state = _base_state(
        be_base=Base(Faction.BE, -8000.0, 200.0),
        nf_base=Base(Faction.NF, 8200.0, -200.0),
        resources=(
            Resource("c1", -5100.0, 4000.0),
            Resource("c2", 4900.0, 4100.0),
            Resource("c3", -5000.0, -3900.0),
            # 4th corner (+5000, -4000) missing -> should complete to 4 exact corners!
        ),
        build_plots=(
            BuildPlot("be-top", -6000.0, 3000.0, 1536.0, Faction.BE),
        ),
    )
    res = fix_symmetry(state, SymmetryFixOptions(mode=SymmetryMode.QUAD_XY))
    assert res.changed
    assert res.after.is_symmetric
    assert len(res.state.resources) == 4
    # 1 BE plot on top-left -> 4 plots: 2 BE plots on left (top+bottom) and 2 NF plots on right (top+bottom)!
    assert len(res.state.build_plots) == 4
    be_plots = [p for p in res.state.build_plots if p.faction is Faction.BE]
    nf_plots = [p for p in res.state.build_plots if p.faction is Faction.NF]
    assert len(be_plots) == 2 and all(p.x < 0.0 for p in be_plots)
    assert len(nf_plots) == 2 and all(p.x > 0.0 for p in nf_plots)
    assert not fix_symmetry(res.state, SymmetryFixOptions(mode=SymmetryMode.QUAD_XY)).changed


def test_fix_symmetry_balances_and_mirrors_node_heights_radius_and_variation() -> None:
    from ui import ProjectController

    state = _base_state(
        resources=(
            Resource("res-a", -2000.0, 1200.0, base_height=128.0),
            Resource("res-b", 2000.0, -1200.0, base_height=256.0),
            Resource("res-one", -1200.0, -2400.0, base_height=-160.0),
        ),
        junctions=(
            Junction("j-a", -1000.0, 800.0, base_height=64.0, radius=768.0, height_variation=16.0),
            Junction("j-b", 1000.0, -800.0, base_height=192.0, radius=1024.0, height_variation=48.0),
            Junction("j-one", -2600.0, 1600.0, base_height=-128.0, radius=640.0, height_variation=24.0),
        ),
        routes=(
            Route(
                "r-a",
                RouteType.SIDE,
                (Point2D(-4000.0, 0.0), Point2D(-1000.0, 800.0)),
                512.0,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.junction("j-a"),
                height_variation=16.0,
            ),
            Route(
                "r-b",
                RouteType.SIDE,
                (Point2D(4000.0, 0.0), Point2D(1000.0, -800.0)),
                512.0,
                RouteEndpoint.base(Faction.NF),
                RouteEndpoint.junction("j-b"),
                height_variation=48.0,
            ),
            Route(
                "r-one",
                RouteType.SIDE,
                (Point2D(-4000.0, 0.0), Point2D(-2600.0, 1600.0)),
                384.0,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.junction("j-one"),
                height_variation=24.0,
            ),
        ),
    )

    res = fix_symmetry(state, SymmetryFixOptions(mode=SymmetryMode.POINT_180))
    assert res.changed
    res_map = {r.resource_id: r for r in res.state.resources}
    assert res_map["res-a"].base_height == pytest.approx(192.0)
    assert res_map["res-b"].base_height == pytest.approx(192.0)
    # Unmatched negative-height resource is mirrored with exact same base_height
    mirrored_res = [r for r in res.state.resources if r.resource_id not in {"res-a", "res-b", "res-one"}]
    assert len(mirrored_res) == 1
    assert mirrored_res[0].base_height == pytest.approx(-160.0)

    j_map = {j.junction_id: j for j in res.state.junctions}
    assert j_map["j-a"].base_height == pytest.approx(128.0)
    assert j_map["j-b"].base_height == pytest.approx(128.0)
    assert j_map["j-a"].radius == pytest.approx(896.0)
    assert j_map["j-b"].radius == pytest.approx(896.0)
    assert j_map["j-a"].height_variation == pytest.approx(32.0)
    assert j_map["j-b"].height_variation == pytest.approx(32.0)
    mirrored_j = [j for j in res.state.junctions if j.junction_id not in {"j-a", "j-b", "j-one"}]
    assert len(mirrored_j) == 1
    assert mirrored_j[0].base_height == pytest.approx(-128.0)
    assert mirrored_j[0].radius == pytest.approx(640.0)
    assert mirrored_j[0].height_variation == pytest.approx(24.0)

    r_map = {r.route_id: r for r in res.state.routes}
    assert r_map["r-a"].height_variation == pytest.approx(32.0)
    assert r_map["r-b"].height_variation == pytest.approx(32.0)
    mirrored_r = [r for r in res.state.routes if r.route_id not in {"r-a", "r-b", "r-one"}]
    assert len(mirrored_r) == 1
    assert mirrored_r[0].height_variation == pytest.approx(24.0)

    # Live controller symmetry mirrors edits atomically in one undo step
    ctrl = ProjectController(res.state)
    ctrl.update_junction("j-a", base_height=320.0, radius=1152.0, height_variation=40.0, symmetry_mode=SymmetryMode.POINT_180)
    assert ctrl.junction("j-a").base_height == pytest.approx(320.0)
    assert ctrl.junction("j-b").base_height == pytest.approx(320.0)
    assert ctrl.junction("j-b").radius == pytest.approx(1152.0)
    assert ctrl.junction("j-b").height_variation == pytest.approx(40.0)
    ctrl.undo()
    assert ctrl.junction("j-a").base_height == pytest.approx(128.0)
    assert ctrl.junction("j-b").base_height == pytest.approx(128.0)

    ctrl.update_resource("res-a", base_height=-96.0, keep_barracks_spot=True, symmetry_mode=SymmetryMode.POINT_180)
    assert ctrl.resource("res-a").base_height == pytest.approx(-96.0)
    assert ctrl.resource("res-b").base_height == pytest.approx(-96.0)

    ctrl.set_route_height_variation("r-a", 56.0, symmetry_mode=SymmetryMode.POINT_180)
    assert ctrl.route("r-a").height_variation == pytest.approx(56.0)
    assert ctrl.route("r-b").height_variation == pytest.approx(56.0)


def test_fix_symmetry_mirrors_and_measures_structures_across_modes() -> None:
    from dataclasses import replace

    from core.structures import StructureKind, StructurePrefab

    base_state = ProjectState(
        map_name="struct_sym_test",
        map_width_hu=8192.0,
        map_height_hu=8192.0,
        be_base=Base(Faction.BE, -2500.0, 0.0),
        nf_base=Base(Faction.NF, 2500.0, 0.0),
    )
    bunker = StructurePrefab(
        structure_id="bunker-1",
        kind=StructureKind.BUNKER,
        x=-1400.0,
        y=900.0,
        yaw_degrees=30.0,
        faction=Faction.BE,
    )
    asym = replace(base_state, structures=(bunker,))

    for mode, expected_count in (
        (SymmetryMode.POINT_180, 2),
        (SymmetryMode.MIRROR_X, 2),
        (SymmetryMode.QUAD_XY, 4),
    ):
        before = measure_symmetry(asym, mode)
        assert before.unmatched_structures == 1
        assert not before.is_symmetric

        res = fix_symmetry(asym, SymmetryFixOptions(mode=mode))
        assert res.changed is True
        assert len(res.state.structures) == expected_count
        assert res.after.is_symmetric is True
        assert res.after.unmatched_structures == 0
        factions = [s.faction for s in res.state.structures]
        assert Faction.BE in factions and Faction.NF in factions


def test_fix_symmetry_stays_fast_with_hundreds_of_props_and_sculpt_strokes() -> None:
    import time

    import numpy as np

    rng = np.random.default_rng(2026)
    manual_props: list[ManualProp] = []
    # 150 noisy symmetric pairs (300 props) + 60 unmatched props = 360 manual trees
    idx = 0
    for _ in range(150):
        x = float(rng.uniform(-9500.0, 9500.0))
        y = float(rng.uniform(-8000.0, 8000.0))
        if math.hypot(x, y) < 600.0:
            x += 1200.0
        yaw = float(rng.uniform(0.0, 360.0))
        idx += 1
        manual_props.append(ManualProp(f"p-{idx}", "tree", x, y, yaw, idx % 6))
        idx += 1
        manual_props.append(
            ManualProp(
                f"p-{idx}",
                "tree",
                -x + float(rng.uniform(-40.0, 40.0)),
                -y + float(rng.uniform(-40.0, 40.0)),
                (yaw + 180.0 + float(rng.uniform(-5.0, 5.0))) % 360.0,
                (idx - 1) % 6,
            )
        )
    for _ in range(60):
        x = float(rng.uniform(-9500.0, -500.0))
        y = float(rng.uniform(-8000.0, 8000.0))
        idx += 1
        manual_props.append(ManualProp(f"p-{idx}", "tree", x, y, 45.0, idx % 6))

    strokes: list[SculptStroke] = []
    for k in range(50):
        x0 = -8000.0 + (k % 10) * 1400.0
        y0 = -6000.0 + (k // 10) * 2400.0
        pts = (Point2D(x0, y0), Point2D(x0 + 300.0, y0 + 180.0), Point2D(x0 + 600.0, y0 + 120.0))
        strokes.append(SculptStroke(SculptKind.RAISE, pts, radius_hu=420.0, strength=96.0))
        m_pts = tuple(Point2D(-p.x + 25.0, -p.y - 20.0) for p in pts)
        strokes.append(SculptStroke(SculptKind.RAISE, m_pts, radius_hu=420.0, strength=96.0))
    for k in range(20):
        x0 = -9000.0 + k * 350.0
        y0 = 4200.0 + (k % 3) * 600.0
        strokes.append(
            SculptStroke(
                SculptKind.LOWER,
                (Point2D(x0, y0), Point2D(x0 + 250.0, y0 + 140.0)),
                radius_hu=360.0,
                strength=64.0,
            )
        )

    state = _base_state(manual_props=tuple(manual_props), sculpt_strokes=tuple(strokes))
    ctrl = ProjectController(state)

    t0 = time.perf_counter()
    res = ctrl.fix_symmetry(SymmetryFixOptions(mode=SymmetryMode.POINT_180))
    elapsed = time.perf_counter() - t0

    assert res.changed is True
    assert res.after.is_symmetric is True
    assert elapsed < 1.5, f"fix_symmetry took {elapsed:.3f}s on 360 props + 120 sculpt strokes"

    # Undo/Redo preserves exact before & after snapshots cleanly
    before_count = len(state.manual_props)
    after_count = len(ctrl.state.manual_props)
    assert after_count > before_count
    ctrl.undo()
    assert len(ctrl.state.manual_props) == before_count
    ctrl.redo()
    assert len(ctrl.state.manual_props) == after_count


def test_project_controller_fix_symmetry_computes_core_once(monkeypatch) -> None:
    import core.commands as cmd_mod
    import ui.project_controller as pc_mod

    state = _base_state(
        manual_props=(ManualProp("p-1", "tree", -3000.0, -1500.0, 20.0, 1),),
    )
    ctrl = ProjectController(state)

    core_calls = 0
    orig_pc_fix = pc_mod._fix_symmetry_core
    orig_cmd_fix = cmd_mod.fix_symmetry

    def _counted_pc(st, opts=None):
        nonlocal core_calls
        core_calls += 1
        return orig_pc_fix(st, opts)

    def _counted_cmd(st, opts=None):
        nonlocal core_calls
        core_calls += 1
        return orig_cmd_fix(st, opts)

    monkeypatch.setattr(pc_mod, "_fix_symmetry_core", _counted_pc)
    monkeypatch.setattr(cmd_mod, "fix_symmetry", _counted_cmd)

    res = ctrl.fix_symmetry(SymmetryFixOptions(mode=SymmetryMode.POINT_180))
    assert res.changed is True
    assert core_calls == 1
    assert len(ctrl.state.manual_props) == 2

    # Direct FixSymmetry.apply() without precomputed pair still computes cleanly.
    direct = FixSymmetry(SymmetryFixOptions(mode=SymmetryMode.POINT_180)).apply(state)
    assert core_calls == 2
    assert direct == ctrl.state


def test_fix_symmetry_map_zones_point_180_mirror_x_mirror_y_and_team_swap() -> None:
    from core import MapZone, MapZoneKind, rect_polygon

    # 1) Unmatched team-bound BE zone + slightly off paired NAV_AVOID + accidental BE/BE pair + axis COMM_RESTRICT
    z_solo = MapZone(
        "mz-solo",
        MapZoneKind.ENG_RESTRICT,
        rect_polygon(-3200.0, 200.0, -2600.0, 600.0),
        team="BE",
    )
    z_nav_a = MapZone(
        "mz-nav-a",
        MapZoneKind.NAV_AVOID,
        rect_polygon(-1800.0, -400.0, -1400.0, -100.0),
        team="BE",
        nav_tags="tank flank",
    )
    z_nav_b = MapZone(
        "mz-nav-b",
        MapZoneKind.NAV_AVOID,
        rect_polygon(1360.0, 80.0, 1760.0, 380.0),
        team="NF",
        nav_tags="tank flank",
    )
    # Accidental same-team pair on opposite sides (user forgot to swap NF side to NF)
    z_wrong_a = MapZone(
        "mz-wrong-a",
        MapZoneKind.INFANTRY_RESTRICT,
        rect_polygon(-2400.0, -1200.0, -2000.0, -900.0),
        team="BE",
    )
    z_wrong_b = MapZone(
        "mz-wrong-b",
        MapZoneKind.INFANTRY_RESTRICT,
        rect_polygon(2000.0, 900.0, 2400.0, 1200.0),
        team="BE",
    )
    # Axis-centered ALL zone slightly offset from origin
    z_center = MapZone(
        "mz-center",
        MapZoneKind.COMM_RESTRICT,
        rect_polygon(-180.0, -100.0, 220.0, 100.0),
        team="ALL",
    )

    state = _base_state(
        be_base=Base(Faction.BE, -4000.0, 0.0),
        nf_base=Base(Faction.NF, 4000.0, 0.0),
        map_zones=(z_solo, z_nav_a, z_nav_b, z_wrong_a, z_wrong_b, z_center),
    )

    meas = measure_symmetry(state, SymmetryMode.POINT_180)
    assert not meas.is_symmetric
    assert meas.unmatched_map_zones == 1
    assert meas.map_zone_attribute_mismatches == 1
    assert meas.max_map_zone_error_hu > 1.0

    res = fix_symmetry(state, SymmetryFixOptions(mode=SymmetryMode.POINT_180))
    assert res.changed is True
    assert res.terrain_invalidated is False  # map_zones live outside generation_inputs
    assert res.after.is_symmetric is True
    assert res.after.unmatched_map_zones == 0
    assert res.after.map_zone_attribute_mismatches == 0
    assert res.report.map_zones_mirrored == 1
    assert res.report.map_zones_balanced >= 4
    assert res.report.map_zones_snapped_axis == 1
    assert "map zones" in format_symmetry_report(res.report)

    # Exact count: 6 -> 7 (only z_solo got mirrored; z_center was snapped, NOT duplicated!)
    assert len(res.state.map_zones) == 7
    by_id = {z.zone_id: z for z in res.state.map_zones}
    # Solo BE mirrored to NF
    eng_zones = [z for z in res.state.map_zones if z.kind is MapZoneKind.ENG_RESTRICT]
    assert sorted(z.team for z in eng_zones) == ["BE", "NF"]
    # Accidental BE/BE pair repaired to BE on West & NF on East
    assert by_id["mz-wrong-a"].team == "BE"
    assert by_id["mz-wrong-b"].team == "NF"
    # Center zone centered cleanly around (0, 0)
    center_xs = [p.x for p in by_id["mz-center"].points]
    assert sum(center_xs) / len(center_xs) == pytest.approx(0.0, abs=1e-4)

    # Idempotent: running Fix Sym a second time is a no-op
    res2 = fix_symmetry(res.state, SymmetryFixOptions(mode=SymmetryMode.POINT_180))
    assert res2.changed is False
    assert res2.after.is_symmetric is True

    # Under MIRROR_Y with West/East bases, halves do NOT swap factions -> BE stays BE!
    st_y = _base_state(
        be_base=Base(Faction.BE, -4000.0, 0.0),
        nf_base=Base(Faction.NF, 4000.0, 0.0),
        map_zones=(
            MapZone("mz-be-north", MapZoneKind.ENG_RESTRICT, rect_polygon(-3200.0, 800.0, -2600.0, 1200.0), team="BE"),
        ),
    )
    res_y = fix_symmetry(st_y, SymmetryFixOptions(mode=SymmetryMode.MIRROR_Y))
    assert res_y.changed is True
    assert res_y.after.is_symmetric is True
    assert len(res_y.state.map_zones) == 2
    assert all(z.team == "BE" for z in res_y.state.map_zones)

    # Explicit one-sided strategy MIRROR_BE_TO_NF discards NF-only zone and mirrors BE -> NF
    st_one = _base_state(
        be_base=Base(Faction.BE, -4000.0, 0.0),
        nf_base=Base(Faction.NF, 4000.0, 0.0),
        map_zones=(
            MapZone("mz-be", MapZoneKind.TRIGGER_HURT, rect_polygon(-3000.0, 100.0, -2600.0, 500.0), team="BE", damage=200),
            MapZone("mz-nf-junk", MapZoneKind.CLIP_ALL, rect_polygon(1200.0, -1800.0, 1600.0, -1400.0)),
            MapZone("mz-axis-all", MapZoneKind.MINE_RESTRICT, rect_polygon(-100.0, -100.0, 120.0, 100.0), team="ALL"),
        ),
    )
    res_one = fix_symmetry(
        st_one,
        SymmetryFixOptions(mode=SymmetryMode.MIRROR_X, strategy=SymmetryStrategy.MIRROR_BE_TO_NF),
    )
    assert res_one.changed is True
    assert res_one.after.is_symmetric is True
    assert not any(z.kind is MapZoneKind.CLIP_ALL for z in res_one.state.map_zones)
    hurts = [z for z in res_one.state.map_zones if z.kind is MapZoneKind.TRIGGER_HURT]
    assert sorted(z.team for z in hurts) == ["BE", "NF"]
    assert all(z.damage == 200 for z in hurts)
    assert len([z for z in res_one.state.map_zones if z.kind is MapZoneKind.MINE_RESTRICT]) == 1


def test_fix_symmetry_map_zones_quad_xy_and_odd_center_polygon() -> None:
    from core import MapZone, MapZoneKind, rect_polygon

    # 4-way QUAD_XY: single NW BE zone -> 4 symmetric zones (2 BE West, 2 NF East), center ALL stays 1
    state = _base_state(
        be_base=Base(Faction.BE, -4000.0, 0.0),
        nf_base=Base(Faction.NF, 4000.0, 0.0),
        map_zones=(
            MapZone("mz-nw-be", MapZoneKind.VEHICLE_REPAIR, rect_polygon(-2800.0, 900.0, -2400.0, 1300.0), team="BE"),
            MapZone("mz-origin", MapZoneKind.COMM_RESTRICT, rect_polygon(-190.0, -110.0, 210.0, 90.0), team="ALL"),
        ),
    )
    res = fix_symmetry(state, SymmetryFixOptions(mode=SymmetryMode.QUAD_XY))
    assert res.changed is True
    assert res.terrain_invalidated is False
    assert res.after.is_symmetric is True
    repairs = [z for z in res.state.map_zones if z.kind is MapZoneKind.VEHICLE_REPAIR]
    assert len(repairs) == 4
    west = [z for z in repairs if sum(p.x for p in z.points) < 0.0]
    east = [z for z in repairs if sum(p.x for p in z.points) > 0.0]
    assert len(west) == 2 and all(z.team == "BE" for z in west)
    assert len(east) == 2 and all(z.team == "NF" for z in east)
    assert len([z for z in res.state.map_zones if z.kind is MapZoneKind.COMM_RESTRICT]) == 1
    # Idempotent under QUAD_XY
    res2 = fix_symmetry(res.state, SymmetryFixOptions(mode=SymmetryMode.QUAD_XY))
    assert res2.changed is False

    # QUAD_XY with one-sided strategy MIRROR_BE_TO_NF also updates map_zones cleanly
    res_one = fix_symmetry(
        state,
        SymmetryFixOptions(mode=SymmetryMode.QUAD_XY, strategy=SymmetryStrategy.MIRROR_BE_TO_NF),
    )
    assert res_one.changed is True
    assert res_one.after.is_symmetric is True
    assert res_one.report.map_zones_mirrored >= 2

    # Odd 3-vertex polygon centered on origin under POINT_180 mirrors cleanly & stays symmetric
    tri = MapZone(
        "mz-tri",
        MapZoneKind.CLIP_ALL,
        (Point2D(-120.0, -80.0), Point2D(120.0, -80.0), Point2D(0.0, 160.0)),
    )
    st_tri = _base_state(
        be_base=Base(Faction.BE, -4000.0, 0.0),
        nf_base=Base(Faction.NF, 4000.0, 0.0),
        map_zones=(tri,),
    )
    res_tri = fix_symmetry(st_tri, SymmetryFixOptions(mode=SymmetryMode.POINT_180))
    assert res_tri.changed is True
    assert res_tri.after.is_symmetric is True
    assert len(res_tri.state.map_zones) == 2
    assert fix_symmetry(res_tri.state, SymmetryFixOptions(mode=SymmetryMode.POINT_180)).changed is False


