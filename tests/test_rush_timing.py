"""Domain tests for deterministic BE vs. NF Rush-Timing & Balance Analysis."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QApplication

from core import (
    Base,
    Faction,
    HeightField,
    Point2D,
    ProjectState,
    ReplaceTerrain,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    TerrainMetadata,
    TerrainResult,
    TerrainSettings,
    TerrainStyle,
    analyze_rush_timing,
    generate_terrain,
    load_project,
)
from core.analysis.rush_timing import RushUnitClass
from ui.analysis_panel import AnalysisPanel


def _simple_state(
    *,
    resources: tuple[Resource, ...],
    routes: tuple[Route, ...],
    width: float = 12000.0,
    height: float = 12000.0,
    terrain_values: np.ndarray | None = None,
    water_level_hu: float | None = None,
) -> tuple[ProjectState, TerrainResult | None]:
    state = ProjectState(
        map_name="rush_fixture",
        map_width_hu=width,
        map_height_hu=height,
        seed=7,
        be_base=Base(Faction.BE, -4000.0, 0.0),
        nf_base=Base(Faction.NF, 4000.0, 0.0),
        resources=resources,
        routes=routes,
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT),
    )
    if terrain_values is None:
        return state, None
    field = HeightField(terrain_values, width, height)
    terrain = TerrainResult(
        field,
        TerrainStyle.FLAT,
        TerrainMetadata(
            float(terrain_values.min()),
            float(terrain_values.max()),
            water_level_hu=water_level_hu,
        ),
    )
    return ReplaceTerrain(terrain).apply(state), terrain


def test_rush_001_symmetric_canyon_is_deterministic_and_balanced() -> None:
    project = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"
    state = load_project(project)
    terrain = generate_terrain(state)
    state = ReplaceTerrain(terrain).apply(state)

    first = analyze_rush_timing(state, terrain=terrain)
    second = analyze_rush_timing(state, terrain=terrain)
    assert first == second
    assert first.terrain_aware is True
    assert first.balance_grade == "Balanced"
    assert first.max_contested_delta_s < 0.5
    assert first.warnings == ()

    # Jeep strictly faster than Heavy Tank, Heavy Tank faster than Infantry
    for target in first.targets:
        jeep = target.timing_for(RushUnitClass.JEEP)
        heavy = target.timing_for(RushUnitClass.HEAVY_TANK)
        inf = target.timing_for(RushUnitClass.INFANTRY)
        assert jeep.be_time_s is not None and heavy.be_time_s is not None and inf.be_time_s is not None
        assert jeep.be_time_s < heavy.be_time_s < inf.be_time_s


def test_rush_002_contested_asymmetry_and_mirror_natural_asymmetry_detected() -> None:
    # Realistic 24k map: BE base at -10000, NF base at +10000.
    # Center resource shifted 1300 HU toward BE (8700 vs 11300 -> rel 0.23 <= 0.25, Heavy delta ~6.4s!).
    # Plus natural expansion pair where BE natural is 2400 HU away and NF natural is 5600 HU away (~7.9s Heavy delta!).
    resources = (
        Resource("res-mid", -1300.0, 0.0),
        Resource("res-be-nat", -7600.0, 0.0),
        Resource("res-nf-nat", 4400.0, 0.0),
    )
    routes = (
        Route(
            "r-main-be", RouteType.MAIN, (Point2D(-10000.0, 0.0), Point2D(-1300.0, 0.0)), 1024.0,
            start_endpoint=RouteEndpoint.base(Faction.BE), end_endpoint=RouteEndpoint.resource("res-mid"),
        ),
        Route(
            "r-main-nf", RouteType.MAIN, (Point2D(-1300.0, 0.0), Point2D(10000.0, 0.0)), 1024.0,
            start_endpoint=RouteEndpoint.resource("res-mid"), end_endpoint=RouteEndpoint.base(Faction.NF),
        ),
        Route(
            "r-be-nat", RouteType.SIDE, (Point2D(-10000.0, 0.0), Point2D(-7600.0, 0.0)), 768.0,
            start_endpoint=RouteEndpoint.base(Faction.BE), end_endpoint=RouteEndpoint.resource("res-be-nat"),
        ),
        Route(
            "r-nf-nat", RouteType.SIDE, (Point2D(10000.0, 0.0), Point2D(4400.0, 0.0)), 768.0,
            start_endpoint=RouteEndpoint.base(Faction.NF), end_endpoint=RouteEndpoint.resource("res-nf-nat"),
        ),
    )
    state = ProjectState(
        map_name="rush_asym",
        map_width_hu=24000.0,
        map_height_hu=24000.0,
        seed=7,
        be_base=Base(Faction.BE, -10000.0, 0.0),
        nf_base=Base(Faction.NF, 10000.0, 0.0),
        resources=resources,
        routes=routes,
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT),
    )
    result = analyze_rush_timing(state, terrain=None)

    assert result.terrain_aware is False
    mid = result.target_by_id("res-mid")
    assert mid is not None and mid.role == "contested"
    heavy_mid = mid.timing_for(RushUnitClass.HEAVY_TANK)
    assert heavy_mid.advantage == "BE"
    assert heavy_mid.delta_s is not None and heavy_mid.delta_s < -5.0

    codes = {w.code for w in result.warnings}
    assert "contested_asymmetry" in codes
    assert "mirror_pair_asymmetry" in codes
    assert result.balance_grade in ("Minor Bias", "Imbalanced")


def test_rush_003_directed_uphill_vs_downhill_and_deep_water_blocking() -> None:
    # 1) Uniform slope descending from BE (-4000, z=1800) to NF (+4000, z=0): ~12.7 deg avg,
    # steepened to ~24 deg in the middle so Heavy Tank slows uphill (NF->BE) vs downhill (BE->NF).
    xs = np.linspace(-6000.0, 6000.0, 65)
    # Piecewise ramp: steep 24-degree climb between x=-1000 and x=+1000 (delta_z = 2000 * tan(24 deg) ≈ 890 HU)
    profile = np.where(xs <= -1000.0, 890.0, np.where(xs >= 1000.0, 0.0, 890.0 * (1000.0 - xs) / 2000.0))
    heights = np.tile(profile, (65, 1))
    routes = (
        Route(
            "r-direct", RouteType.MAIN, (Point2D(-4000.0, 0.0), Point2D(4000.0, 0.0)), 1024.0,
            start_endpoint=RouteEndpoint.base(Faction.BE), end_endpoint=RouteEndpoint.base(Faction.NF),
        ),
    )
    state, terrain = _simple_state(resources=(), routes=routes, terrain_values=heights)
    sloped = analyze_rush_timing(state, terrain=terrain)
    heavy_b2b = next(t for t in sloped.base_to_base if t.unit is RushUnitClass.HEAVY_TANK)
    assert heavy_b2b.be_time_s is not None and heavy_b2b.nf_time_s is not None
    # BE attacks downhill -> strictly faster than NF climbing uphill!
    assert heavy_b2b.be_time_s < heavy_b2b.nf_time_s

    # 2) Deep river channel (depth = 120 HU > Heavy Tank max ford 68 HU) blocks vehicles, infantry swims!
    river_profile = np.where(np.abs(xs) <= 800.0, -120.0, 64.0)
    river_heights = np.tile(river_profile, (65, 1))
    river_res = (Resource("res-center", 0.0, 0.0),)
    river_routes = (
        Route(
            "r-be", RouteType.MAIN, (Point2D(-4000.0, 0.0), Point2D(0.0, 0.0)), 1024.0,
            start_endpoint=RouteEndpoint.base(Faction.BE), end_endpoint=RouteEndpoint.resource("res-center"),
        ),
        Route(
            "r-nf", RouteType.MAIN, (Point2D(0.0, 0.0), Point2D(4000.0, 0.0)), 1024.0,
            start_endpoint=RouteEndpoint.resource("res-center"), end_endpoint=RouteEndpoint.base(Faction.NF),
        ),
    )
    r_state, r_terrain = _simple_state(
        resources=river_res, routes=river_routes, terrain_values=river_heights, water_level_hu=0.0
    )
    water_res = analyze_rush_timing(r_state, terrain=r_terrain)
    center = water_res.target_by_id("res-center")
    assert center is not None
    assert center.timing_for(RushUnitClass.JEEP).be_time_s is None
    assert center.timing_for(RushUnitClass.HEAVY_TANK).be_time_s is None
    assert center.timing_for(RushUnitClass.INFANTRY).be_time_s is not None
    assert any(w.code == "unit_blocked" for w in water_res.warnings)
    assert water_res.balance_grade == "Imbalanced"


def test_rush_004_analysis_panel_renders_rush_timing_table() -> None:
    _app = QApplication.instance() or QApplication([])
    project = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"
    state = load_project(project)
    terrain = generate_terrain(state)
    state = ReplaceTerrain(terrain).apply(state)
    rush = analyze_rush_timing(state, terrain=terrain)

    panel = AnalysisPanel()
    try:
        panel.set_rush_timing(rush)
        assert panel.rush_timing_result == rush
        assert panel.rush_table.rowCount() == len(rush.targets) + 1  # targets + BE<->NF base row
        assert "balanced" in panel.rush_warnings_text.lower()
    finally:
        panel.close()


def test_rush_005_bridge_crosses_river_and_retaining_wall_or_block_stroke_blocks_route() -> None:
    from core import StructureKind, StructurePrefab, WalkabilityBrushStroke

    xs = np.linspace(-6000.0, 6000.0, 65)
    river_profile = np.where(np.abs(xs) <= 450.0, -140.0, 64.0)
    river_heights = np.tile(river_profile, (65, 1))
    routes = (
        Route(
            "r-be", RouteType.MAIN, (Point2D(-4000.0, 0.0), Point2D(4000.0, 0.0)), 1024.0,
            start_endpoint=RouteEndpoint.base(Faction.BE), end_endpoint=RouteEndpoint.base(Faction.NF),
        ),
    )
    r_state, r_terrain = _simple_state(resources=(), routes=routes, terrain_values=river_heights, water_level_hu=0.0)
    blocked_res = analyze_rush_timing(r_state, terrain=r_terrain)
    heavy_blocked = next(t for t in blocked_res.base_to_base if t.unit is RushUnitClass.HEAVY_TANK)
    assert heavy_blocked.be_time_s is None

    # Adding a bridge across the river makes the route passable for Heavy Tank
    bridge = StructurePrefab(
        "br-river", StructureKind.BRIDGE, 0.0, 0.0, yaw_degrees=0.0, length_hu=1400.0, width_hu=448.0, height_hu=256.0
    )
    bridged_state = replace(r_state, structures=(bridge,))
    bridged_res = analyze_rush_timing(bridged_state, terrain=r_terrain)
    heavy_bridged = next(t for t in bridged_res.base_to_base if t.unit is RushUnitClass.HEAVY_TANK)
    assert heavy_bridged.be_time_s is not None and heavy_bridged.nf_time_s is not None

    # Adding a retaining wall directly across a flat road blocks it
    flat_state, flat_terrain = _simple_state(
        resources=(), routes=routes, terrain_values=np.full((65, 65), 64.0, dtype=np.float64)
    )
    wall = StructurePrefab(
        "wall-block", StructureKind.RETAINING_WALL, 0.0, 0.0, yaw_degrees=90.0, length_hu=1024.0, width_hu=192.0, height_hu=320.0
    )
    walled_res = analyze_rush_timing(replace(flat_state, structures=(wall,)), terrain=flat_terrain)
    heavy_walled = next(t for t in walled_res.base_to_base if t.unit is RushUnitClass.HEAVY_TANK)
    assert heavy_walled.be_time_s is None

    # Walkability BLOCK brush stroke across road also blocks vehicles
    stroke = WalkabilityBrushStroke(blocked=True, points=(Point2D(0.0, -512.0), Point2D(0.0, 512.0)), radius_hu=384.0)
    ts_blocked = replace(flat_state.terrain_settings, walkability_brush_strokes=(stroke,))
    st_blocked = replace(flat_state, terrain_settings=ts_blocked)
    bs_res = analyze_rush_timing(st_blocked, terrain=flat_terrain)
    heavy_bs = next(t for t in bs_res.base_to_base if t.unit is RushUnitClass.HEAVY_TANK)
    assert heavy_bs.be_time_s is None


def test_rush_006_mirrored_off_center_flank_pairs_are_balanced_and_detect_broken_symmetry() -> None:
    from core import generate_random_layout

    # 1) 180-degree symmetric generated layouts with flank expansion pairs inside the 25% band
    #    must evaluate as Balanced with zero false contested_asymmetry alerts.
    base = ProjectState(map_name="sym_flanks", map_width_hu=22000.0, map_height_hu=16000.0)
    for seed in (1, 3, 21, 42, 77):
        st = generate_random_layout(base, seed=seed)
        res = analyze_rush_timing(st, terrain=None)
        assert res.balance_grade == "Balanced", f"seed={seed}: {res.warnings}"
        assert res.warnings == ()
        assert res.max_contested_delta_s <= 0.1

    # 2) Explicit flank pair inside the 25% band (11k vs 14k -> 21.4%): symmetric -> Balanced,
    #    shifting one node of the pair breaks pair parity -> mirror_pair_asymmetry warning.
    sym_resources = (
        Resource("res-flank-be", -1500.0, 4000.0),
        Resource("res-flank-nf", 1500.0, -4000.0),
    )
    sym_routes = (
        Route(
            "r-be-flank", RouteType.MAIN, (Point2D(-10000.0, 0.0), Point2D(-1500.0, 4000.0)), 1024.0,
            start_endpoint=RouteEndpoint.base(Faction.BE), end_endpoint=RouteEndpoint.resource("res-flank-be"),
        ),
        Route(
            "r-nf-flank-be", RouteType.MAIN, (Point2D(-1500.0, 4000.0), Point2D(10000.0, 0.0)), 1024.0,
            start_endpoint=RouteEndpoint.resource("res-flank-be"), end_endpoint=RouteEndpoint.base(Faction.NF),
        ),
        Route(
            "r-nf-flank", RouteType.MAIN, (Point2D(10000.0, 0.0), Point2D(1500.0, -4000.0)), 1024.0,
            start_endpoint=RouteEndpoint.base(Faction.NF), end_endpoint=RouteEndpoint.resource("res-flank-nf"),
        ),
        Route(
            "r-be-flank-nf", RouteType.MAIN, (Point2D(1500.0, -4000.0), Point2D(-10000.0, 0.0)), 1024.0,
            start_endpoint=RouteEndpoint.resource("res-flank-nf"), end_endpoint=RouteEndpoint.base(Faction.BE),
        ),
    )
    sym_state = ProjectState(
        map_name="flank_pair_sym",
        map_width_hu=24000.0,
        map_height_hu=24000.0,
        seed=7,
        be_base=Base(Faction.BE, -10000.0, 0.0),
        nf_base=Base(Faction.NF, 10000.0, 0.0),
        resources=sym_resources,
        routes=sym_routes,
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT),
    )
    sym_res = analyze_rush_timing(sym_state, terrain=None)
    assert sym_res.balance_grade == "Balanced"
    assert sym_res.warnings == ()
    assert sym_res.target_by_id("res-flank-be").role == "be_natural"
    assert sym_res.target_by_id("res-flank-nf").role == "nf_natural"

    # Shift NF's flank node 2500 HU further from NF (and closer to BE via a longer detour):
    asym_resources = (
        Resource("res-flank-be", -1500.0, 4000.0),
        Resource("res-flank-nf", 0.0, -6800.0),
    )
    asym_routes = (
        sym_routes[0],
        sym_routes[1],
        Route(
            "r-nf-flank", RouteType.MAIN, (Point2D(10000.0, 0.0), Point2D(0.0, -6800.0)), 1024.0,
            start_endpoint=RouteEndpoint.base(Faction.NF), end_endpoint=RouteEndpoint.resource("res-flank-nf"),
        ),
        Route(
            "r-be-flank-nf", RouteType.MAIN, (Point2D(0.0, -6800.0), Point2D(-10000.0, 0.0)), 1024.0,
            start_endpoint=RouteEndpoint.resource("res-flank-nf"), end_endpoint=RouteEndpoint.base(Faction.BE),
        ),
    )
    asym_res = analyze_rush_timing(replace(sym_state, resources=asym_resources, routes=asym_routes), terrain=None)
    assert asym_res.balance_grade != "Balanced"
    assert any(w.code in ("mirror_pair_asymmetry", "contested_asymmetry") for w in asym_res.warnings)
