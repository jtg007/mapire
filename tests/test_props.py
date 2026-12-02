"""D-117: deterministic, symmetric, route-safe decoration and its prop_static export."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from core import generate_terrain
from core.props import (
    BASE_RIM_INNER_HU,
    MAX_PROPS,
    PROP_KINDS,
    SOLID_ROUTE_CLEARANCE_HU,
    PropSettings,
    propose_props,
    all_prop_placements,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from generate_medium_classic_candidate import build_candidate_state  # noqa: E402

KINDS = {kind.kind_id: kind for kind in PROP_KINDS}


@pytest.fixture(scope="module")
def world():
    state = build_candidate_state()
    return state, generate_terrain(state).heightfield


def _route_distance(state, x: float, y: float) -> float:
    best = math.inf
    for route in state.routes:
        for first, second in zip(route.points, route.points[1:]):
            dx, dy = second.x - first.x, second.y - first.y
            length2 = dx * dx + dy * dy
            t = 0.0 if length2 == 0.0 else max(0.0, min(1.0, ((x - first.x) * dx + (y - first.y) * dy) / length2))
            best = min(best, math.hypot(x - (first.x + t * dx), y - (first.y + t * dy)) - route.width_hu / 2.0)
    return best


def test_zero_density_places_nothing_and_negative_is_rejected(world) -> None:
    state, field = world
    assert propose_props(state, field, PropSettings(density=0.0)) == ()
    with pytest.raises(ValueError):
        PropSettings(density=-1.0)


def test_placement_is_deterministic_and_seed_offset_rerolls(world) -> None:
    state, field = world
    assert propose_props(state, field) == propose_props(state, field)
    assert propose_props(state, field) != propose_props(state, field, PropSettings(seed_offset=1))
    assert all(p.placement_id and p.placement_id.startswith("generated:") for p in propose_props(state, field))


def test_generated_prop_edits_are_persistent_and_preview_export_placements_match(world) -> None:
    from dataclasses import replace
    from core import History, ManualProp, SetGeneratedPropOverride

    state, field = world
    original = propose_props(state, field)[0]
    moved = ManualProp(original.placement_id, "rock_medium", original.x + 64, original.y,
                       original.yaw_degrees, original.variant, 12.0)
    history = History(state)
    edited = history.execute(SetGeneratedPropOverride(original.placement_id, moved))
    assert history.undo() == state
    assert history.redo() == edited
    from core.serialization import project_from_dict, project_to_dict
    assert project_from_dict(project_to_dict(edited)).generated_prop_overrides == edited.generated_prop_overrides
    placements = all_prop_placements(edited, field)
    selected = [p for p in placements if p.placement_id == original.placement_id]
    assert len(selected) == 1
    assert (selected[0].kind_id, selected[0].x, selected[0].z_offset_hu) == ("rock_medium", moved.x, 12.0)
    suppressed = SetGeneratedPropOverride(original.placement_id, None).apply(state)
    assert all(p.placement_id != original.placement_id for p in all_prop_placements(suppressed, field))
    assert replace(edited, generated_prop_overrides=()) == state


def test_placements_are_point_symmetric_pairs_inside_the_map(world) -> None:
    state, field = world
    props = propose_props(state, field)
    assert 0 < len(props) <= MAX_PROPS and len(props) % 2 == 0
    keys = {(round(p.x, 3), round(p.y, 3), p.kind_id, p.variant) for p in props}
    for p in props:
        assert (round(-p.x, 3), round(-p.y, 3), p.kind_id, p.variant) in keys
        assert abs(p.x) < field.world_width_hu / 2 and abs(p.y) < field.world_height_hu / 2


def test_solid_props_keep_routes_pads_and_each_other_clear(world) -> None:
    state, field = world
    props = propose_props(state, field)
    solid = [p for p in props if KINDS[p.kind_id].collides]
    assert solid
    for p in solid:
        assert _route_distance(state, p.x, p.y) >= SOLID_ROUTE_CLEARANCE_HU - 130.0  # grid-cell tolerance
        for base in (state.be_base, state.nf_base):
            assert math.hypot(p.x - base.x, p.y - base.y) >= BASE_RIM_INNER_HU - 130.0 or p.zone in ("plateau", "verge")
        for resource in state.resources:
            assert math.hypot(p.x - resource.x, p.y - resource.y) > state.terrain_settings.resource_pad_radius_hu - 130.0  # grid-cell jitter
        for plot in state.build_plots:
            assert math.hypot(p.x - plot.x, p.y - plot.y) > plot.radius_hu - 130.0
    for i, a in enumerate(solid):
        for b in solid[i + 1 :]:
            gap = KINDS[a.kind_id].footprint_radius_hu + KINDS[b.kind_id].footprint_radius_hu
            assert math.hypot(a.x - b.x, a.y - b.y) >= gap - 1e-6


def test_solid_props_stand_on_gentle_ground(world) -> None:
    state, field = world
    for p in propose_props(state, field):
        step = 112.0
        gx = (field.sample_world(min(p.x + step, field.world_width_hu / 2), p.y) - field.sample_world(max(p.x - step, -field.world_width_hu / 2), p.y)) / (2 * step)
        gy = (field.sample_world(p.x, min(p.y + step, field.world_height_hu / 2)) - field.sample_world(p.x, max(p.y - step, -field.world_height_hu / 2))) / (2 * step)
        assert math.degrees(math.atan(math.hypot(gx, gy))) <= KINDS[p.kind_id].max_slope_degrees + 12.0  # finite-difference tolerance


def test_prop_static_export_uses_catalog_models_solidity_and_ground_height(world) -> None:
    from source.prop_catalog import PROP_MODELS, SOLID_NONE, SOLID_VPHYSICS, build_prop_entities
    from source.vmf.ids import DeterministicIdAllocator

    state, field = world
    props = propose_props(state, field)
    entities = build_prop_entities(props, field, DeterministicIdAllocator(first_id=100))
    assert len(entities) == len(props) and all(e.classname == "prop_static" for e in entities)
    assert set(PROP_MODELS) == set(KINDS)
    allowed = {m.model for models in PROP_MODELS.values() for m in models}
    for placement, entity in zip(props, entities):
        values = dict(entity.properties)
        assert values["model"] in allowed
        assert values["solid"] == (SOLID_VPHYSICS if KINDS[placement.kind_id].collides else SOLID_NONE)
        z = float(values["origin"].split()[2])
        assert abs(z - field.sample_world(placement.x, placement.y)) < 200.0  # offsets and slope sink are small
    assert len({e.entity_id for e in entities}) == len(entities)


def test_props_never_fade_before_their_baked_shadow_would_show(world) -> None:
    # D-133: early fading (3000-4500 HU) left VRAD shadows as dark blots; official emp_ maps fade bushes at
    # 11000-12000 HU and do not fade grass clumps.  Every fading model fades no earlier than 10000 HU.
    from source.prop_catalog import PROP_MODELS, build_prop_entities
    from source.vmf.ids import DeterministicIdAllocator

    for models in PROP_MODELS.values():
        for model in models:
            assert model.fade_max_hu <= 0.0 or model.fade_min_hu >= 10000.0
    state, field = world
    entities = build_prop_entities(propose_props(state, field), field, DeterministicIdAllocator(first_id=100))
    # Unlit grassclump01.mdl (UnlitGeneric without $vertexcolor) must never be emitted.
    assert not any("grassclump" in dict(e.properties)["model"].lower() for e in entities)
    assert not any("grassclump" in m.model.lower() for models in PROP_MODELS.values() for m in models)


def test_starter_profile_places_props_only_when_enabled_and_keeps_entity_budget() -> None:
    from dataclasses import replace

    from core import ReplaceTerrain
    from source import EmpiresStarterProfile, build_empires_starter_document

    state = build_candidate_state()
    terrain = generate_terrain(state)
    committed = ReplaceTerrain(terrain).apply(state)
    off = build_empires_starter_document(committed, terrain, EmpiresStarterProfile()).require_document()
    on = build_empires_starter_document(committed, terrain, EmpiresStarterProfile(prop_density=1.0)).require_document()
    assert not any(e.classname == "prop_static" for e in off.entities)
    decoration_classes = {"prop_static", "light_spot", "env_sprite", "infodecal"}
    extra = [e for e in on.entities if e.classname in decoration_classes]
    extra_props = [e for e in on.entities if e.classname == "prop_static"]
    assert extra_props and len(on.entities) == len(off.entities) + len(extra)

    from core import ManualProp, SetGeneratedPropOverride
    from core.props import propose_props
    first = propose_props(committed, terrain.heightfield)[0]
    replacement = ManualProp(first.placement_id, "rock_medium", first.x + 96.0, first.y + 32.0,
                             first.yaw_degrees, first.variant, 0.0)
    edited = SetGeneratedPropOverride(first.placement_id, replacement).apply(committed)
    edited_off = build_empires_starter_document(edited, terrain, EmpiresStarterProfile()).require_document()
    edited_props = [e for e in edited_off.entities if e.classname == "prop_static"]
    assert len(edited_props) == 1
    values = [dict(e.properties) for e in edited_props]
    assert any("rock" in v["model"].lower() and
               np.allclose([float(x) for x in v["origin"].split()[:2]], [replacement.x, replacement.y])
               for v in values)
    assert not any(np.allclose([float(x) for x in v["origin"].split()[:2]], [first.x, first.y]) for v in values)
    deleted = SetGeneratedPropOverride(first.placement_id, None).apply(committed)
    deleted_off = build_empires_starter_document(deleted, terrain, EmpiresStarterProfile()).require_document()
    assert not [e for e in deleted_off.entities if e.classname == "prop_static"]

    edited_on = build_empires_starter_document(edited, terrain, EmpiresStarterProfile(prop_density=1.0)).require_document()
    assert len([e for e in edited_on.entities if e.classname == "prop_static"]) == len(extra_props)
    with pytest.raises(ValueError):
        EmpiresStarterProfile(prop_density=-0.5)


def test_canyon_props_enforce_tree_rock_clearance_and_grounded_cliff_rocks() -> None:
    from core import load_project
    from core.props import (
        CLIFF_BENCH_MIN_BACKING_HU,
        CLIFF_FOOT_MAX_DROP_HU,
        CLIFF_MAX_SLOPE_DEGREES,
        CLIFF_SUPPORT_RING_RADIUS_HU,
        ROCK_KINDS,
        TREE_KINDS,
        tree_rock_min_distance_hu,
    )
    from source.prop_catalog import build_prop_entities
    from source.vmf.ids import DeterministicIdAllocator

    example = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"
    state = load_project(example)
    field = generate_terrain(state).heightfield
    props = propose_props(state, field)

    # No tree may grow inside or directly out of any rock prop across all zones (including cover/foot/bowl).
    trees = [p for p in props if p.kind_id in TREE_KINDS]
    rocks = [p for p in props if p.kind_id in ROCK_KINDS]
    assert trees and rocks
    for tree in trees:
        for rock in rocks:
            min_gap = tree_rock_min_distance_hu(tree.kind_id, rock.kind_id)
            assert math.hypot(tree.x - rock.x, tree.y - rock.y) >= min_gap - 1e-6

    # No isolated mid-wall balcony cliff_rocks: every cliff_rock must sit solidly at the wall foot/bench.
    cliff_rocks = [p for p in props if p.kind_id == "cliff_rock"]
    assert cliff_rocks
    half_w, half_h = field.world_width_hu / 2.0, field.world_height_hu / 2.0
    for rock in cliff_rocks:
        zc = field.sample_world(rock.x, rock.y)
        ring = [
            field.sample_world(
                max(-half_w, min(half_w, rock.x + CLIFF_SUPPORT_RING_RADIUS_HU * math.cos(i * math.pi / 4.0))),
                max(-half_h, min(half_h, rock.y + CLIFF_SUPPORT_RING_RADIUS_HU * math.sin(i * math.pi / 4.0))),
            )
            for i in range(8)
        ]
        assert zc - min(ring) <= CLIFF_FOOT_MAX_DROP_HU + 1e-6
        assert max(ring) - zc >= CLIFF_BENCH_MIN_BACKING_HU - 1e-6
        step = 112.0
        gx = (field.sample_world(min(rock.x + step, half_w), rock.y) - field.sample_world(max(rock.x - step, -half_w), rock.y)) / (2.0 * step)
        gy = (field.sample_world(rock.x, min(rock.y + step, half_h)) - field.sample_world(rock.x, max(rock.y - step, -half_h))) / (2.0 * step)
        assert math.degrees(math.atan(math.hypot(gx, gy))) <= CLIFF_MAX_SLOPE_DEGREES + 5.0

    # Exported cliff_rocks are embedded below ground height on sloped ground (never floating above it).
    cliff_entities = build_prop_entities(cliff_rocks, field, DeterministicIdAllocator(first_id=500))
    for rock, entity in zip(cliff_rocks, cliff_entities, strict=True):
        z = float(dict(entity.properties)["origin"].split()[2])
        ground = field.sample_world(rock.x, rock.y)
        assert z < ground
        assert abs(z - ground) < 200.0

    # Wall-foot rock clusters break up the bare outer wall foot behind both bases.
    behind_be_foot = [r for r in rocks if r.x < -11800.0 and abs(r.y) < 4500.0 and field.sample_world(r.x, r.y) < 350.0]
    behind_nf_foot = [r for r in rocks if r.x > 11800.0 and abs(r.y) < 4500.0 and field.sample_world(r.x, r.y) < 350.0]
    assert len(behind_be_foot) >= 8 and len(behind_nf_foot) >= 8
