"""Vegetation on a vehicle map: free driving area, woods instead of single trees, sliders that only add or remove."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from core import TerrainSettings, TerrainStyle, generate_terrain, load_project
from core.prop_distribution import FIELD_LANE_HALF_HU, TREE_FRINGE_HU, WOOD_LINK_HU, drivable_ground, field_tree_spots
from core.props import ROCK_KINDS, TREE_KINDS, _protected_distance, _slope_degrees, propose_props
from core.random_variant import generate_random_layout
from core.serialization import project_from_dict, project_to_dict
from ui.project_controller import new_project_state
from ui.simple_mode import LOOKS

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"
MAX_NORMAL_PROPS = 873  # the most static props on any official Empires map (tools/measure_official_props.py)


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


def test_woods_stay_out_of_the_driving_area(world) -> None:
    state, field, drivable = world
    cell = math.hypot(field.world_width_hu / (field.grid_width - 1), field.world_height_hu / (field.grid_height - 1))
    props = propose_props(state, field)
    assert 0 < len(props) <= MAX_NORMAL_PROPS
    for tree in (prop for prop in props if prop.kind_id in TREE_KINDS and prop.zone != "field"):
        assert _distance_to_undrivable(field, drivable, tree.x, tree.y) <= TREE_FRINGE_HU + cell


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
        assert 8 <= len(normal) <= 60
        mirror_y = 1.0 if state.terrain_settings.style is TerrainStyle.COAST else -1.0
        places = {(round(p.x, 2), round(p.y, 2)) for p in many}
        assert all((round(-x, 2), round(mirror_y * y, 2)) in places for x, y in places)
    for tree in many:
        assert _distance_to_undrivable(field, drivable, tree.x, tree.y) >= 300.0
        assert sum(math.hypot(tree.x - o.x, tree.y - o.y) <= 620.0 for o in many) <= 3  # itself included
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
