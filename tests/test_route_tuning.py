"""Domain tests for AP-4 Track 4a: resource pad radius, default variation, per-route/junction
tuning (prop multipliers & local floor undulation), rock scaling up to 4.0x, and UI bindings.
"""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import pytest

from core import (
    AddRouteWithConnections,
    Base,
    Faction,
    Junction,
    Point2D,
    PropZone,
    PropZoneKind,
    ReplaceTerrain,
    Resource,
    Route,
    RouteAttachment,
    RouteEndpoint,
    RouteType,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    WallShape,
    generate_random_layout,
    generate_terrain,
    load_project,
)
from core.analysis.footprints import measure_footprints, solid_prop_obstacles
from core.prop_zones import apply_prop_zones_and_erases
from core.props import (
    MAX_PROPS,
    ROCK_KINDS,
    TREE_KINDS,
    PropSettings,
    propose_props,
)
from core.terrain.road import apply_element_floor_undulation
from source import EmpiresStarterProfile, build_empires_starter_document
from source.empires_starter import MAX_EXPORT_STATIC_PROPS
from ui.project_controller import ProjectController, new_project_state

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"


def _example_terrain():
    state = load_project(EXAMPLE)
    terrain = generate_terrain(state)
    return state, terrain


# ---------------------------------------------------------------------------
# 1. Resource pad radius consistency (340..512 HU) in core/prop_zones.py
# ---------------------------------------------------------------------------

def test_resource_pad_radius_consistent_in_prop_zones() -> None:
    base = new_project_state(seed=77)
    res = Resource("res-center", 0.0, 0.0)
    state = replace(
        base,
        map_width_hu=8192.0,
        map_height_hu=8192.0,
        resources=(res,),
        routes=(),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0, resource_pad_radius_hu=512.0),
    )
    field = generate_terrain(state, grid_width=65, grid_height=65).heightfield

    # Additive bush zone covering a 1600x1600 HU square centered on the resource node.
    half = 800.0
    poly = (
        Point2D(res.x - half, res.y - half),
        Point2D(res.x + half, res.y - half),
        Point2D(res.x + half, res.y + half),
        Point2D(res.x - half, res.y + half),
    )
    zone = PropZone("z-res-ring", PropZoneKind.BUSH, poly, density=3.0)

    small_pad_state = replace(
        state,
        terrain_settings=replace(state.terrain_settings, resource_pad_radius_hu=340.0),
        prop_zones=(zone,),
    )
    large_pad_state = replace(
        state,
        terrain_settings=replace(state.terrain_settings, resource_pad_radius_hu=512.0),
        prop_zones=(zone,),
    )

    props_small = apply_prop_zones_and_erases(small_pad_state, field, ())
    props_large = apply_prop_zones_and_erases(large_pad_state, field, ())

    assert props_small and props_large
    for p in props_large:
        assert math.hypot(p.x - res.x, p.y - res.y) >= 512.0 - 1e-6
    for p in props_small:
        assert math.hypot(p.x - res.x, p.y - res.y) >= 340.0 - 1e-6
    assert any(340.0 <= math.hypot(p.x - res.x, p.y - res.y) < 512.0 for p in props_small)


# ---------------------------------------------------------------------------
# 2. Default height variation inheritance & apply-to-all
# ---------------------------------------------------------------------------

def test_default_height_variation_applies_to_new_routes_junctions_and_random_layout() -> None:
    state = load_project(EXAMPLE)
    terrain = generate_terrain(state, grid_width=65, grid_height=65)
    ctrl = ProjectController(replace(state, terrain_result=terrain))

    # Setting project default must NOT invalidate retained terrain.
    ctrl.set_default_height_variation(36.0)
    assert ctrl.state.default_height_variation_hu == 36.0
    assert ctrl.state.terrain_result is terrain

    # New junction inherits default.
    j = ctrl.add_junction(1200.0, -900.0)
    assert j.height_variation == 36.0

    # New free route & symmetric route inherit default.
    r1 = ctrl.add_route(RouteType.SIDE, (Point2D(-2000.0, 1000.0), Point2D(0.0, 1000.0)))
    assert r1.height_variation == 36.0

    # Attaching a branch onto an existing route creates a split junction that also inherits default.
    existing = ctrl.draft_state.routes[0]
    mid = Point2D(
        0.5 * (existing.points[0].x + existing.points[1].x),
        0.5 * (existing.points[0].y + existing.points[1].y),
    )
    before_j_ids = {item.junction_id for item in ctrl.draft_state.junctions}
    r2 = ctrl.add_route_with_connections(
        RouteType.SIDE,
        (mid, Point2D(mid.x + 600.0, mid.y + 600.0)),
        RouteAttachment(existing.route_id, mid),
        None,
        symmetry_mode=SymmetryMode.POINT_180,
    )
    assert r2.height_variation == 36.0
    new_junctions = [item for item in ctrl.draft_state.junctions if item.junction_id not in before_j_ids]
    assert new_junctions and all(item.height_variation == 36.0 for item in new_junctions)

    # Apply to all updates every existing route & junction + project default cleanly.
    ctrl.apply_height_variation_to_all(48.0)
    assert ctrl.state.default_height_variation_hu == 48.0
    assert ctrl.draft_state.default_height_variation_hu == 48.0
    assert all(r.height_variation == 48.0 for r in ctrl.draft_state.routes)
    assert all(jj.height_variation == 48.0 for jj in ctrl.draft_state.junctions)

    # Without retained terrain, ApplyHeightVariationToAll is a single atomic Undo step.
    plain_ctrl = ProjectController(state)
    plain_ctrl.apply_height_variation_to_all(48.0)
    assert plain_ctrl.state.default_height_variation_hu == 48.0
    assert all(r.height_variation == 48.0 for r in plain_ctrl.state.routes)
    plain_ctrl.undo()
    assert plain_ctrl.state.default_height_variation_hu == 0.0
    assert all(r.height_variation == 0.0 for r in plain_ctrl.state.routes)

    # Random layout generator also inherits default_height_variation_hu when > 0.
    rand_state = generate_random_layout(replace(new_project_state(), default_height_variation_hu=24.0), seed=42)
    assert rand_state.routes and all(r.height_variation == 24.0 for r in rand_state.routes)
    assert rand_state.junctions and all(jj.height_variation == 24.0 for jj in rand_state.junctions)


# ---------------------------------------------------------------------------
# 3. Per-route & per-junction prop multipliers
# ---------------------------------------------------------------------------

def test_per_route_and_junction_prop_multipliers_suppress_boost_and_keep_symmetry() -> None:
    state, terrain = _example_terrain()
    field = terrain.heightfield
    base_props = propose_props(state, field)

    # Clear trees & bushes along the point-symmetric main + alternative routes.
    sym_ids = {"main-west", "main-center-west", "main-center-east", "main-east", "alternative-north", "alternative-south"}
    cleared_routes = tuple(
        replace(r, prop_tree_multiplier=0.0, prop_bush_multiplier=0.0) if r.route_id in sym_ids else r
        for r in state.routes
    )
    cleared_state = replace(state, routes=cleared_routes)
    cleared_props = propose_props(cleared_state, field)

    base_trees = [p for p in base_props if p.kind_id in TREE_KINDS]
    cleared_trees = [p for p in cleared_props if p.kind_id in TREE_KINDS]
    base_bushes = [p for p in base_props if p.kind_id == "bush"]
    cleared_bushes = [p for p in cleared_props if p.kind_id == "bush"]
    assert len(cleared_trees) < len(base_trees)
    assert len(cleared_bushes) < len(base_bushes)

    # Rocks must remain untouched when only tree & bush multipliers changed.
    base_rocks = {p.placement_id for p in base_props if p.kind_id in ROCK_KINDS}
    cleared_rocks = {p.placement_id for p in cleared_props if p.kind_id in ROCK_KINDS}
    assert cleared_rocks == base_rocks

    # Symmetric multipliers produce exact point-symmetric placements.
    coords = {(round(p.x, 1), round(p.y, 1), p.kind_id) for p in cleared_props}
    assert all((round(-x, 1), round(-y, 1), k) in coords for x, y, k in coords)

    # Boosting trees, rocks, and bushes along routes increases counts over 1.0x and respects MAX_PROPS.
    boosted_routes = tuple(
        replace(r, prop_tree_multiplier=2.5, prop_rock_multiplier=2.5, prop_bush_multiplier=2.5)
        for r in state.routes
    )
    boosted_state = replace(state, routes=boosted_routes)
    boosted_props = propose_props(boosted_state, field)
    assert len(boosted_props) <= MAX_PROPS
    assert sum(1 for p in boosted_props if p.kind_id in TREE_KINDS) > len(base_trees)
    assert sum(1 for p in boosted_props if p.kind_id == "bush") > len(base_bushes)
    assert sum(1 for p in boosted_props if p.kind_id in ROCK_KINDS) > len(base_rocks)

    # Asymmetric single-route clearing (symmetry OFF): only one route cleared, survives _clear_footprints cleanly.
    asym_routes = (replace(state.routes[0], prop_tree_multiplier=0.0),) + state.routes[1:]
    asym_props = propose_props(replace(state, routes=asym_routes), field)
    assert len(cleared_trees) <= sum(1 for p in asym_props if p.kind_id in TREE_KINDS) < len(base_trees)

    # Junction multiplier around a custom junction suppresses/boosts props near that junction.
    target_tree = base_trees[0]
    j_clear = Junction("j-tune", target_tree.x, target_tree.y, radius=640.0, prop_tree_multiplier=0.0)
    j_props = propose_props(replace(state, junctions=state.junctions + (j_clear,)), field)
    near_after = [
        p for p in j_props
        if p.kind_id in TREE_KINDS and math.hypot(p.x - j_clear.x, p.y - j_clear.y) <= 900.0
    ]
    assert near_after == []


# ---------------------------------------------------------------------------
# 4. Per-route & per-junction local floor undulation
# ---------------------------------------------------------------------------

def test_local_floor_undulation_overrides_global_and_protects_pads() -> None:
    state = load_project(EXAMPLE)
    # 1. With all floor_undulation_hu == None, generate_terrain is bit-identical to baseline.
    base_field = generate_terrain(state, grid_width=65, grid_height=65).heightfield

    # 2. Setting floor_undulation_hu == 0.0 on routes reduces floor swell variance on Canyon (global=512 HU).
    calm_state = replace(
        state,
        routes=tuple(replace(r, floor_undulation_hu=0.0) for r in state.routes),
    )
    calm_field = generate_terrain(calm_state, grid_width=65, grid_height=65).heightfield
    assert not np.array_equal(calm_field.values, base_field.values)

    # Measure height std along interior polyline samples of every route.
    samples_base, samples_calm = [], []
    for route in state.routes:
        if len(route.points) >= 2:
            for a, b in zip(route.points, route.points[1:]):
                for t in (0.25, 0.50, 0.75):
                    px = a.x * (1.0 - t) + b.x * t
                    py = a.y * (1.0 - t) + b.y * t
                    samples_base.append(base_field.sample_world(px, py))
                    samples_calm.append(calm_field.sample_world(px, py))
    assert float(np.std(samples_calm)) < float(np.std(samples_base))
    # Calming must never create negative trenches below the baseline floor.
    assert min(samples_calm) >= min(samples_base) - 5.0

    # 3. On a zero-global-relief map, setting local floor_undulation_hu > 0 on a route/junction adds swells
    # while keeping base & resource pads flat.
    flat_relief_state = replace(
        state,
        terrain_settings=replace(state.terrain_settings, floor_relief_hu=0.0),
    )
    zero_field = generate_terrain(flat_relief_state, grid_width=65, grid_height=65).heightfield
    local_swell_state = replace(
        flat_relief_state,
        routes=tuple(replace(r, floor_undulation_hu=480.0) for r in flat_relief_state.routes),
    )
    swell_field = generate_terrain(local_swell_state, grid_width=65, grid_height=65).heightfield
    diff = np.abs(swell_field.values - zero_field.values)
    assert float(diff.max()) > 40.0

    # Protected base pads must stay completely untouched by local floor undulation.
    for base in state.bases:
        assert abs(swell_field.sample_world(base.x, base.y) - zero_field.sample_world(base.x, base.y)) < 1.0


# ---------------------------------------------------------------------------
# 5. High-slider rock scaling (up to 4.0x, monotonic, nested, under 4096 cap)
# ---------------------------------------------------------------------------

def test_rock_amount_scales_monotonically_up_to_4x_under_static_prop_limit() -> None:
    state, terrain = _example_terrain()
    field = terrain.heightfield
    prev_rocks: set[str] = set()
    counts: list[int] = []
    for rock_amt in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        s = replace(state, terrain_settings=replace(state.terrain_settings, rock_amount=rock_amt))
        props = propose_props(s, field)
        assert len(props) <= MAX_PROPS
        rocks = {p.placement_id for p in props if p.kind_id in ROCK_KINDS}
        assert prev_rocks <= rocks, f"non-monotonic rock scaling at rock_amount={rock_amt}"
        prev_rocks = rocks
        counts.append(len(rocks))

    assert counts[0] == 0
    assert counts[1] < counts[2] < counts[3] < counts[4] < counts[5] < counts[6]
    # 4.0x rock_amount must meaningfully scale rock density well above normal 1.0x.
    assert counts[6] >= int(counts[2] * 2.0)

    # Even with ALL sliders maxed (cover_density=4, tree=2, bush=2, rock=4, field=1),
    # exported static props stay safely under Source's 4096 static prop limit and footprints fit.
    max_state = replace(
        state,
        terrain_settings=replace(
            state.terrain_settings,
            cover_density=4.0,
            tree_amount=2.0,
            bush_amount=2.0,
            rock_amount=4.0,
            field_tree_amount=1.0,
        ),
    )
    max_terrain = generate_terrain(max_state)
    committed = ReplaceTerrain(max_terrain).apply(max_state)
    max_props = propose_props(committed, max_terrain.heightfield)
    assert len(max_props) <= MAX_PROPS
    obs = solid_prop_obstacles(committed, max_terrain.heightfield)
    assert measure_footprints(committed, max_terrain.heightfield, obstacles=obs).all_fit
    doc = build_empires_starter_document(
        committed,
        max_terrain,
        EmpiresStarterProfile(prop_density=1.0, enable_3d_skybox=True),
    ).require_document()
    total_static = sum(1 for e in doc.entities if e.classname == "prop_static")
    assert total_static <= MAX_EXPORT_STATIC_PROPS < 4096


# ---------------------------------------------------------------------------
# 6. UI tests: TerrainSettingsPanel, SimpleTerrainPanel & SelectionContextBar
# ---------------------------------------------------------------------------

def test_ui_resource_pad_default_variation_rock_4x_and_selection_tuning() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from ui.map_editor import MapEditor
    from ui.terrain_panel import TerrainWorkflowPanel
    from ui.tools import EditorTool, Selection

    _app = QApplication.instance() or QApplication([])
    state = load_project(EXAMPLE)
    ctrl = ProjectController(state)
    panel = TerrainWorkflowPanel(ctrl)
    panel.refresh(ctrl.state, None, None, False, draft_state=ctrl.draft_state)

    # Rock slider max is 4.0 in both Expert and Simple modes.
    assert panel.settings_panel.landscape_spins["rock_amount"].maximum() == 4.0
    panel.simple_panel.amount_sliders["rock_amount"].setValue(16)  # 16 * 0.25 = 4.0
    assert ctrl.draft_state.terrain_settings.rock_amount == 4.0

    # Resource pad slider (340..512 HU) round-trips in Simple & Expert modes.
    panel.simple_panel.resource_pad_slider.setValue(96)  # 96 * 4 = 384 HU
    assert ctrl.draft_state.terrain_settings.resource_pad_radius_hu == 384.0
    panel.settings_panel.resource_pad_spin.setValue(340.0)
    panel.settings_panel.apply_controls_to_draft()
    assert ctrl.draft_state.terrain_settings.resource_pad_radius_hu == 340.0

    # Default variation + Apply to all in Simple mode.
    panel.simple_panel.default_variation_slider.setValue(4)  # 4 * 8 = 32 HU
    assert ctrl.state.default_height_variation_hu == 32.0
    panel.simple_panel.apply_variation_all_button.click()
    assert all(r.height_variation == 32.0 for r in ctrl.draft_state.routes)

    # SelectionContextBar ElementTuningButton for Route (with symmetry ON).
    editor = MapEditor(ctrl)
    editor.set_symmetry_mode(SymmetryMode.POINT_180)
    editor.set_tool(EditorTool.SELECT)
    rid = ctrl.draft_state.routes[0].route_id
    editor._set_selection(Selection.route(rid))
    bar = editor.tool_options_bar.selection_bar
    tuning = bar.element_tuning_button
    assert not tuning.isHidden()

    tuning.tree_slider.setValue(20)  # 2.0x
    tuning.floor_override_check.setChecked(True)
    tuning.floor_spin.setValue(128.0)
    tuning.floor_spin.editingFinished.emit()
    updated = ctrl.route(rid)
    assert updated.prop_tree_multiplier == 2.0
    assert updated.floor_undulation_hu == 128.0

    # Reset button restores defaults (Auto floor undulation & 1.0x multipliers).
    tuning.reset_button.click()
    restored = ctrl.route(rid)
    assert restored.prop_tree_multiplier == 1.0
    assert restored.floor_undulation_hu is None

    # Junction tuning via SelectionContextBar.
    j = ctrl.add_junction(800.0, 600.0)
    editor._set_selection(Selection.junction(j.junction_id))
    assert not tuning.isHidden()
    tuning.rock_slider.setValue(0)  # 0.0x
    tuning.bush_slider.setValue(25)  # 2.5x
    j_updated = ctrl.junction(j.junction_id)
    assert j_updated.prop_rock_multiplier == 0.0
    assert j_updated.prop_bush_multiplier == 2.5

    # Verify 3D Viewport selection context bar tuning wiring mirrors cleanly too.
    from ui.viewport_3d import TerrainViewport3D

    vp = TerrainViewport3D(ctrl)
    vp.set_symmetry_mode(SymmetryMode.POINT_180)
    vp.set_tool(EditorTool.SELECT)
    vp._set_selection_3d(Selection.route(rid))
    t3d = vp.tool_options_bar.selection_bar.element_tuning_button
    assert not t3d.isHidden()
    t3d.rock_slider.setValue(0)
    assert ctrl.route(rid).prop_rock_multiplier == 0.0
    vp._set_selection_3d(Selection.junction(j.junction_id))
    t3d.floor_override_check.setChecked(True)
    t3d.floor_spin.setValue(240.0)
    t3d.floor_spin.editingFinished.emit()
    assert ctrl.junction(j.junction_id).floor_undulation_hu == 240.0
    vp.close()


def test_coast_rock_scaling_uses_x_mirror_and_boosted_bushes_stay_off_roadways() -> None:
    """AP 7 DX9-HDR QA regressions: Coast rock_amount scales X-symmetrically above water,
    and per-route bush boosts never spill onto drivable roadways or underwater."""

    from core import ProjectState, TerrainVariation, UpdateRoute
    from core.props import _water_level_hu

    base_coast = ProjectState(
        map_name="coast_qa_reg",
        seed=20260702,
        map_width_hu=22528.0,
        map_height_hu=16384.0,
        terrain_settings=TerrainSettings(
            style=TerrainStyle.COAST,
            terrain_height_hu=2100.0,
            wall_shape=WallShape.CLIFF,
            variation=TerrainVariation.ROUGH,
            default_route_width_hu=920.0,
            cover_density=2.4,
            rock_amount=1.0,
            floor_relief_hu=256.0,
            floor_relief_wavelength_hu=4096.0,
            smoothing_sigma_hu=140.0,
            wall_erosion_hu=190.0,
            wall_terrace_hu=260.0,
        ),
    )
    coast_r1 = generate_random_layout(base_coast, seed=20260702)
    terrain = generate_terrain(coast_r1)
    field = terrain.heightfield
    wl = _water_level_hu(coast_r1)
    assert wl is not None

    props_r1 = propose_props(coast_r1, field, PropSettings(density=1.0))
    coast_r4 = replace(coast_r1, terrain_settings=replace(coast_r1.terrain_settings, rock_amount=4.0))
    props_r4 = propose_props(coast_r4, field, PropSettings(density=1.0))

    rocks_r1 = [p for p in props_r1 if p.kind_id in ROCK_KINDS]
    rocks_r4 = [p for p in props_r4 if p.kind_id in ROCK_KINDS]
    # Coast inland cliffs must now populate meaningfully at 1.0x and scale strongly at 4.0x.
    assert len(rocks_r1) >= 16
    assert len(rocks_r4) > len(rocks_r1) + 40
    # Every Coast rock must sit dry above water.
    for rock in rocks_r4:
        assert field.sample_world(rock.x, rock.y) >= wl + 16.0

    # Boost bushes + rocks on the first Coast route: added bushes must stay off the roadway & dry.
    boosted_route = coast_r4.routes[0]
    coast_boosted = UpdateRoute(
        replace(boosted_route, prop_bush_multiplier=2.5, prop_rock_multiplier=2.5)
    ).apply(coast_r4)
    props_boosted = propose_props(coast_boosted, field, PropSettings(density=1.0))

    base_keys = {(p.kind_id, round(p.x, 1), round(p.y, 1)) for p in props_r4}
    added_bushes = [
        p for p in props_boosted
        if p.kind_id == "bush" and (p.kind_id, round(p.x, 1), round(p.y, 1)) not in base_keys
    ]
    assert added_bushes

    def _dist_route(px: float, py: float, route: Route) -> float:
        best = float("inf")
        for a, b in zip(route.points, route.points[1:]):
            dx, dy = b.x - a.x, b.y - a.y
            seg2 = dx * dx + dy * dy
            t = 0.0 if seg2 <= 1e-9 else max(0.0, min(1.0, ((px - a.x) * dx + (py - a.y) * dy) / seg2))
            best = min(best, math.hypot(px - (a.x + t * dx), py - (a.y + t * dy)))
        return best

    # Every boosted bush must stay strictly dry and clear of the central tank lane,
    # and the total count of cover bushes overlapping any route shoulder must stay tiny
    # (before the AP 7 fix, boost_local_route_props dumped ~39 bushes directly onto Coast roads).
    cover_on_shoulder = 0
    for bush in added_bushes:
        assert field.sample_world(bush.x, bush.y) >= wl + 16.0
        if bush.zone == "cover":
            min_edge = min(_dist_route(bush.x, bush.y, r) - r.width_hu * 0.5 for r in coast_boosted.routes)
            min_centre = min(_dist_route(bush.x, bush.y, r) for r in coast_boosted.routes)
            assert min_centre >= 256.0
            if min_edge < 0.0:
                cover_on_shoulder += 1
    assert cover_on_shoulder <= 2
