"""Vegetation on a vehicle map: free driving area, woods instead of single trees, sliders that only add or remove."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from core import Base, Faction, Point2D, Route, RouteType, TerrainSettings, TerrainStyle, generate_terrain, load_project
from core.prop_distribution import (
    FIELD_LANE_HALF_HU,
    ROADSIDE_WOOD_MAX_DISTANCE_HU,
    TREE_FRINGE_HU,
    WOOD_LINK_HU,
    drivable_ground,
    field_tree_spots,
)
from core.props import MAX_PROPS, ROCK_KINDS, SOLID_ROUTE_CLEARANCE_HU, TREE_KINDS, _protected_distance, _slope_degrees, propose_props
from core.random_variant import generate_random_layout
from core.serialization import project_from_dict, project_to_dict
from ui.project_controller import new_project_state
from ui.simple_mode import LOOKS

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"
MAX_NORMAL_PROPS = 873  # the most static props on any official Empires map (tools/research/measure_official_props.py)


def _with(state, **changes):
    return replace(state, terrain_settings=replace(state.terrain_settings, **changes))


def _landscape(key: str):
    if key == "example":
        return load_project(EXAMPLE)
    look = next(item for item in LOOKS if item.key == key)
    state = _with(
        new_project_state(seed=3), style=look.style, terrain_height_hu=look.default_height_hu,
        **dict((*look.shaping, *look.extra_settings)),
    )
    return generate_random_layout(state, 424242)


@pytest.fixture(scope="module", params=("example", *(look.key for look in LOOKS)))
def world(request):
    state = _landscape(request.param)
    field = generate_terrain(state).heightfield
    slope = _slope_degrees(field)
    pad, _other, base, _ratio, route_edge = _protected_distance(state, field.values.shape, field)
    water = 280.0 if state.terrain_settings.style in (TerrainStyle.COAST, TerrainStyle.ISLANDS) else None
    return state, field, drivable_ground(field, slope, route_edge, base, water)


def _distance_to_undrivable(field, drivable, x: float, y: float) -> float:
    blocked = np.argwhere(~drivable)
    bx = blocked[:, 1] * field.world_width_hu / (field.grid_width - 1) - field.world_width_hu / 2.0
    by = blocked[:, 0] * field.world_height_hu / (field.grid_height - 1) - field.world_height_hu / 2.0
    edge = min(field.world_width_hu / 2.0 - abs(x), field.world_height_hu / 2.0 - abs(y))
    return min(edge, float(np.hypot(bx - x, by - y).min()))


def test_woods_stay_in_roadside_fringe_or_hills_and_off_lanes(world) -> None:
    state, field, drivable = world
    cell = math.hypot(field.world_width_hu / (field.grid_width - 1), field.world_height_hu / (field.grid_height - 1))
    _pad, _other, _base, _ratio, route_edge = _protected_distance(state, field.values.shape, field)
    cw = field.world_width_hu / (field.grid_width - 1)
    ch = field.world_height_hu / (field.grid_height - 1)
    props = propose_props(state, field)
    assert 0 < len(props) <= MAX_NORMAL_PROPS
    for tree in (prop for prop in props if prop.kind_id in TREE_KINDS and prop.zone != "field"):
        col = max(0, min(field.grid_width - 1, int(round((tree.x + field.world_width_hu / 2.0) / cw))))
        row = max(0, min(field.grid_height - 1, int(round((tree.y + field.world_height_hu / 2.0) / ch))))
        near_wall = _distance_to_undrivable(field, drivable, tree.x, tree.y) <= TREE_FRINGE_HU + cell
        near_route = route_edge[row, col] <= ROADSIDE_WOOD_MAX_DISTANCE_HU + cell
        assert near_wall or near_route


def test_trees_stand_in_woods_not_alone(world) -> None:
    state, field, _drivable = world
    if state.terrain_settings.style is TerrainStyle.MESA:
        pytest.skip("single dead trees are the desert look")
    trees = np.array([(p.x, p.y) for p in propose_props(state, field) if p.kind_id in TREE_KINDS and p.zone != "field"])
    assert len(trees) >= 30
    distance = np.hypot(*(trees[:, None] - trees[None]).transpose(2, 0, 1))
    np.fill_diagonal(distance, np.inf)
    # The water filter runs afterwards and may take a neighbour off a shore wood.
    assert float(np.mean(distance.min(axis=1) <= WOOD_LINK_HU)) >= 0.95


def test_non_field_trees_form_compact_groves(world) -> None:
    state, field, _drivable = world
    if state.terrain_settings.style is TerrainStyle.MESA:
        pytest.skip("single dead trees are the desert look")
    trees = np.array([(p.x, p.y) for p in propose_props(state, field) if p.kind_id in TREE_KINDS and p.zone != "field"])
    assert len(trees) >= 30
    distance = np.hypot(*(trees[:, None] - trees[None]).transpose(2, 0, 1))
    np.fill_diagonal(distance, np.inf)
    sorted_d = np.sort(distance, axis=1)
    assert float(np.median(sorted_d[:, 2])) <= 600.0
    assert float(np.mean((distance <= 500.0).sum(axis=1))) >= 2.0


def test_amounts_are_nested_per_kind_and_leave_rocks_alone(world) -> None:
    state, field, _drivable = world
    previous: set[str] = set()
    rocks = {p.placement_id for p in propose_props(state, field) if p.kind_id in ROCK_KINDS}
    for amount in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0):
        props = propose_props(_with(state, tree_amount=amount), field)
        trees = {p.placement_id for p in props if p.kind_id in TREE_KINDS}
        assert previous <= trees
        assert trees or amount == 0.0 or state.terrain_settings.style is TerrainStyle.MESA
        assert {p.placement_id for p in props if p.kind_id in ROCK_KINDS} == rocks
        if amount == 0.0:
            assert not trees
        previous = trees


def test_zero_bushes_and_rocks_remove_them_completely() -> None:
    state = load_project(EXAMPLE)
    field = generate_terrain(state).heightfield
    kinds = Counter(p.kind_id for p in propose_props(_with(state, bush_amount=0.0, rock_amount=0.0), field))
    assert kinds and set(kinds) <= TREE_KINDS


def test_field_trees_are_few_loose_fair_and_keep_lanes_free(world) -> None:
    state, field, drivable = world
    none, normal, many = (
        [p for p in propose_props(_with(state, field_tree_amount=amount), field)
         if p.zone == "field" and p.kind_id in TREE_KINDS]
        for amount in (0.0, 0.5, 1.0)
    )
    assert not none
    assert {p.placement_id for p in normal} <= {p.placement_id for p in many}
    if state.terrain_settings.style is not TerrainStyle.MESA:  # desert thinning takes single trees
        assert 8 <= len(normal) <= 140
        mirror_y = 1.0 if state.terrain_settings.style is TerrainStyle.COAST else -1.0
        places = {(round(p.x, 2), round(p.y, 2)) for p in many}
        assert all((round(-x, 2), round(mirror_y * y, 2)) in places for x, y in places)
    for tree in many:
        assert _distance_to_undrivable(field, drivable, tree.x, tree.y) >= 240.0
        assert sum(math.hypot(tree.x - o.x, tree.y - o.y) <= 620.0 for o in many) <= 6  # itself included
        for route in state.routes:
            for a, b in zip(route.points, route.points[1:]):
                dx, dy = b.x - a.x, b.y - a.y
                s = max(0.0, min(1.0, ((tree.x - a.x) * dx + (tree.y - a.y) * dy) / ((dx * dx + dy * dy) or 1.0)))
                assert math.hypot(tree.x - a.x - s * dx, tree.y - a.y - s * dy) >= FIELD_LANE_HALF_HU - 130.0


def test_completely_flat_map_without_any_wall_works() -> None:
    field = generate_terrain(replace(new_project_state(), terrain_settings=TerrainSettings())).heightfield
    shape = field.values.shape
    drivable = drivable_ground(field, np.zeros(shape), np.zeros(shape), np.zeros(shape), None)
    assert drivable.all()
    far = np.full(shape, 1e6)
    assert len(field_tree_spots(1, field, drivable, np.zeros(shape), far, far, 1.0)) >= 5


def test_amounts_round_trip_and_old_projects_get_the_normal_amount() -> None:
    state = _with(load_project(EXAMPLE), tree_amount=0.5, bush_amount=1.5, rock_amount=0.25, field_tree_amount=0.75)
    data = project_to_dict(state)
    assert project_from_dict(data).terrain_settings == state.terrain_settings
    for name in ("tree_amount", "bush_amount", "rock_amount", "field_tree_amount"):
        del data["terrain_settings"][name]
    old = project_from_dict(data).terrain_settings
    assert (old.tree_amount, old.bush_amount, old.rock_amount, old.field_tree_amount) == (1.0, 1.0, 1.0, 0.5)


def test_high_sliders_scale_monotonically_without_rerolling_and_reach_dense_forests() -> None:
    state = load_project(EXAMPLE)
    field = generate_terrain(state).heightfield
    steps = (
        (2.0, 0.5, 0.5),
        (2.0, 1.0, 1.0),
        (2.0, 2.0, 2.0),
        (4.0, 1.5, 1.5),
        (4.0, 2.0, 2.0),
    )
    prev_wood_trees: set[str] = set()
    counts: list[int] = []
    veg_counts: list[int] = []
    for cover_density, tree_amount, bush_amount in steps:
        props = propose_props(
            _with(state, cover_density=cover_density, tree_amount=tree_amount, bush_amount=bush_amount),
            field,
        )
        assert len(props) <= MAX_PROPS
        wood_trees = {p.placement_id for p in props if p.kind_id in TREE_KINDS and p.zone != "field"}
        assert prev_wood_trees <= wood_trees
        prev_wood_trees = wood_trees
        counts.append(len(wood_trees))
        veg_counts.append(sum(1 for p in props if p.kind_id in TREE_KINDS or p.kind_id == "bush"))
    # Strict growth across every upward step all the way to max sliders.
    assert counts[0] < counts[1] < counts[2] < counts[3] < counts[4]
    assert counts[4] >= int(counts[1] * 1.9)
    assert veg_counts[-1] >= 1000


def test_roadside_woods_outnumber_unreachable_hill_trees_and_keep_routes_clear() -> None:
    look = next(item for item in LOOKS if item.key == "canyon")
    base_state = new_project_state(seed=529121)
    d = 12800.0
    state = replace(
        base_state,
        map_width_hu=32000.0,
        map_height_hu=32000.0,
        be_base=Base(Faction.BE, -d, -d),
        nf_base=Base(Faction.NF, d, d),
        routes=(
            Route(route_id="diag1", route_type=RouteType.MAIN, width_hu=1024.0, points=(Point2D(-d, -d), Point2D(0.0, 0.0), Point2D(d, d))),
            Route(route_id="diag2", route_type=RouteType.MAIN, width_hu=1024.0, points=(Point2D(-d, d), Point2D(0.0, 0.0), Point2D(d, -d))),
            Route(route_id="north", route_type=RouteType.SIDE, width_hu=1024.0, points=(Point2D(-d, d), Point2D(d, d))),
            Route(route_id="south", route_type=RouteType.SIDE, width_hu=1024.0, points=(Point2D(-d, -d), Point2D(d, -d))),
            Route(route_id="west", route_type=RouteType.SIDE, width_hu=1024.0, points=(Point2D(-d, -d), Point2D(-d, d))),
            Route(route_id="east", route_type=RouteType.SIDE, width_hu=1024.0, points=(Point2D(d, -d), Point2D(d, d))),
            Route(route_id="d_nw", route_type=RouteType.SIDE, width_hu=1024.0, points=(Point2D(-d, 0.0), Point2D(0.0, d))),
            Route(route_id="d_ne", route_type=RouteType.SIDE, width_hu=1024.0, points=(Point2D(0.0, d), Point2D(d, 0.0))),
            Route(route_id="d_se", route_type=RouteType.SIDE, width_hu=1024.0, points=(Point2D(d, 0.0), Point2D(0.0, -d))),
            Route(route_id="d_sw", route_type=RouteType.SIDE, width_hu=1024.0, points=(Point2D(0.0, -d), Point2D(-d, 0.0))),
        ),
        terrain_settings=replace(
            base_state.terrain_settings,
            style=look.style,
            terrain_height_hu=1024.0,
            cover_density=2.0,
            **dict((*look.shaping, *look.extra_settings)),
        ),
    )
    field = generate_terrain(state).heightfield
    slope = _slope_degrees(field)
    _pad, _other, base_dist, _ratio, route_edge = _protected_distance(state, field.values.shape, field)
    drivable = drivable_ground(field, slope, route_edge, base_dist, None)
    cell_w = field.world_width_hu / (field.grid_width - 1)
    cell_h = field.world_height_hu / (field.grid_height - 1)
    half_w, half_h = field.world_width_hu / 2.0, field.world_height_hu / 2.0

    def _split_trees(props):
        playable, hills = [], []
        for p in props:
            if p.kind_id in TREE_KINDS:
                col = max(0, min(field.grid_width - 1, int(round((p.x + half_w) / cell_w))))
                row = max(0, min(field.grid_height - 1, int(round((p.y + half_h) / cell_h))))
                (playable if drivable[row, col] else hills).append(p)
        return playable, hills

    default_props = propose_props(state, field)
    max_props = propose_props(_with(state, cover_density=4.0, tree_amount=2.0, bush_amount=2.0, field_tree_amount=1.0), field)
    default_playable, _default_hills = _split_trees(default_props)
    max_playable, max_hills = _split_trees(max_props)

    assert len(max_props) <= MAX_PROPS
    assert sum(1 for p in max_props if p.kind_id in TREE_KINDS or p.kind_id == "bush") >= 1800
    assert len(default_playable) >= 150
    assert len(max_playable) > len(max_hills) * 1.5
    assert len(max_playable) > len(default_playable) * 2.0

    # Steep cliff faces, routes, and bases stay 100% clear of trees even at maximum sliders.
    step = 112.0
    for tree in (p for p in max_props if p.kind_id in TREE_KINDS and p.zone != "field"):
        gx = (
            field.sample_world(min(tree.x + step, half_w), tree.y)
            - field.sample_world(max(tree.x - step, -half_w), tree.y)
        ) / (2.0 * step)
        gy = (
            field.sample_world(tree.x, min(tree.y + step, half_h))
            - field.sample_world(tree.x, max(tree.y - step, -half_h))
        ) / (2.0 * step)
        assert math.degrees(math.atan(math.hypot(gx, gy))) <= 31.0
        col = max(0, min(field.grid_width - 1, int(round((tree.x + half_w) / cell_w))))
        row = max(0, min(field.grid_height - 1, int(round((tree.y + half_h) / cell_h))))
        if tree.zone == "cover":
            # Roadside copses stand on grassy shoulders strictly clear of the driving wheel tracks.
            assert route_edge[row, col] >= -260.0
        else:
            assert route_edge[row, col] >= SOLID_ROUTE_CLEARANCE_HU - 140.0
        assert base_dist[row, col] >= 1550.0


def test_large_32k_canyon_keeps_playable_interior_forests_and_grounded_boulders() -> None:
    from source.prop_catalog import ECOLOGY_PROP_MODELS

    canyon_models = ECOLOGY_PROP_MODELS["temperate_canyon"]
    for rock_kind in ("rock_large", "rock_medium"):
        paths = [entry.model for entry in canyon_models[rock_kind]]
        assert all("rockcliff_cluster" not in path for path in paths)
        assert all("misc/rock_large_000.mdl" not in path for path in paths)

    base_state = new_project_state(seed=20261205)
    state = replace(
        base_state,
        map_width_hu=32000.0,
        map_height_hu=32000.0,
        be_base=Base(Faction.BE, -10800.0, -7600.0),
        nf_base=Base(Faction.NF, 10800.0, 7600.0),
        routes=(
            Route("r1", RouteType.MAIN, (Point2D(-10800.0, -7600.0), Point2D(0.0, 0.0), Point2D(10800.0, 7600.0)), 1536.0),
            Route("r2", RouteType.SIDE, (Point2D(-6800.0, -4800.0), Point2D(-7600.0, 6200.0), Point2D(6800.0, 4800.0)), 1280.0),
            Route("r3", RouteType.SIDE, (Point2D(6800.0, 4800.0), Point2D(7600.0, -6200.0), Point2D(-6800.0, -4800.0)), 1280.0),
            Route("r4", RouteType.SIDE, (Point2D(-2600.0, 7400.0), Point2D(0.0, 0.0), Point2D(2600.0, -7400.0)), 1152.0),
        ),
    )
    field = generate_terrain(state).heightfield
    props = propose_props(state, field)
    interior_trees = [
        p for p in props
        if p.kind_id in TREE_KINDS and abs(p.x) <= 9000.0 and abs(p.y) <= 9000.0
    ]
    roadside_cover_trees = [p for p in props if p.kind_id in TREE_KINDS and p.zone == "cover"]
    assert len(interior_trees) >= 180
    assert len(roadside_cover_trees) >= 50
