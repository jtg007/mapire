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
        if p.zone == "field":  # loose trees keep the lane free, not the whole corridor (tests/test_prop_distribution.py)
            continue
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
    from source.prop_catalog import (
        PROP_MODELS,
        SOLID_BBOX,
        SOLID_NONE,
        SOLID_VPHYSICS,
        UNREACHABLE_VISTA_PROP_ZONES,
        build_prop_entities,
        prop_model_names,
        solid_for_prop_placement,
    )
    from source.vmf.ids import DeterministicIdAllocator

    state, field = world
    props = propose_props(state, field)
    entities = build_prop_entities(props, field, DeterministicIdAllocator(first_id=100))
    prop_entities = [e for e in entities if e.classname == "prop_static"]
    light_anchors = {dict(e.properties)["targetname"]: e for e in entities if e.classname == "info_lighting"}
    assert len(prop_entities) == len(props)
    assert set(PROP_MODELS) == set(KINDS)
    allowed = set(prop_model_names("temperate_canyon"))
    for placement, entity in zip(props, prop_entities, strict=True):
        values = dict(entity.properties)
        assert values["model"] in allowed
        expected_solid = solid_for_prop_placement(
            values["model"],
            KINDS[placement.kind_id].collides,
            kind_id=placement.kind_id,
            zone=placement.zone,
        )
        assert values["solid"] == expected_solid
        if placement.zone in UNREACHABLE_VISTA_PROP_ZONES or not KINDS[placement.kind_id].collides:
            assert values["solid"] == SOLID_NONE
        elif values["model"].lower().endswith("rockmedium_varc.mdl"):
            assert values["solid"] == SOLID_BBOX
        else:
            assert values["solid"] == SOLID_VPHYSICS
        z = float(values["origin"].split()[2])
        ground = field.sample_world(placement.x, placement.y)
        assert abs(z - ground) < 200.0  # offsets and slope sink are small
        if placement.kind_id in ("cliff_rock", "rock_large", "rock_medium") or z < ground + 8.0:
            anchor_name = values.get("lightingorigin")
            assert anchor_name in light_anchors
            lx, ly, lz = (float(v) for v in dict(light_anchors[anchor_name].properties)["origin"].split())
            assert lz >= field.sample_world(lx, ly) + 40.0
    assert len({e.entity_id for e in entities}) == len(entities)


def test_props_never_fade_before_their_baked_shadow_would_show(world) -> None:
    # Empires-safe 4-tier fade invariant:
    # - Tier 1 bushes fade early (2500-3500 HU) ONLY because they disable baked VRAD shadows (`no_shadow=True`).
    # - Shadow-casting solid cover props stay visible through Empires tank/commander ranges (>= 7500 HU).
    # - Tier 4 cliff silhouettes (`cliff_rock`) never fade by default (`fade_max_hu <= 0.0`).
    from source.prop_catalog import PROP_MODELS, build_prop_entities
    from source.vmf.ids import DeterministicIdAllocator

    for kind_id, models in PROP_MODELS.items():
        for model in models:
            if kind_id == "bush":
                assert model.no_shadow is True
                assert 2500.0 <= model.fade_min_hu < model.fade_max_hu <= 3500.0
            elif kind_id == "cliff_rock":
                assert model.fade_max_hu <= 0.0
            else:
                assert model.fade_max_hu <= 0.0 or model.fade_min_hu >= 7500.0
    state, field = world
    entities = [
        e for e in build_prop_entities(propose_props(state, field), field, DeterministicIdAllocator(first_id=100))
        if e.classname == "prop_static"
    ]
    # Unlit grassclump01.mdl, white-speckled lake/spruce_* cards, and pale dead-twig bigbush1a must never be emitted.
    for forbidden in ("grassclump", "lake/spruce_", "bigbush1a"):
        assert not any(forbidden in dict(e.properties)["model"].lower() for e in entities)
        assert not any(forbidden in m.model.lower() for models in PROP_MODELS.values() for m in models)
    # Canyon rock clusters must never use broken skin 0 ($ssbump on VertexLitGeneric).
    for models in PROP_MODELS.values():
        for model in models:
            if "rockcliff_cluster" in model.model.lower():
                assert model.skin != 0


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
    decoration_classes = {
        "prop_static",
        "info_lighting",
        "light_spot",
        "env_sprite",
        "infodecal",
        "info_overlay",
        "env_soundscape",
    }
    extra_on = [e for e in on.entities if e.classname in decoration_classes]
    extra_off = [e for e in off.entities if e.classname in decoration_classes]
    extra_props = [e for e in on.entities if e.classname == "prop_static"]
    assert extra_props and len(on.entities) == len(off.entities) + (len(extra_on) - len(extra_off))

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

    # Exported cliff_rocks are embedded below ground height on sloped ground (never floating above it),
    # and carry sunlit info_lighting anchors so VRAD never samples pitch-black displacement interiors.
    raw_cliff_entities = build_prop_entities(cliff_rocks, field, DeterministicIdAllocator(first_id=500))
    cliff_entities = [e for e in raw_cliff_entities if e.classname == "prop_static"]
    cliff_lights = {dict(e.properties)["targetname"]: e for e in raw_cliff_entities if e.classname == "info_lighting"}
    for rock, entity in zip(cliff_rocks, cliff_entities, strict=True):
        props_map = dict(entity.properties)
        z = float(props_map["origin"].split()[2])
        ground = field.sample_world(rock.x, rock.y)
        assert z < ground
        assert abs(z - ground) < 200.0
        anchor_name = props_map["lightingorigin"]
        assert anchor_name in cliff_lights
        lx, ly, lz = (float(v) for v in dict(cliff_lights[anchor_name].properties)["origin"].split())
        assert lz >= field.sample_world(lx, ly) + 64.0

    # Wall-foot rock clusters break up the bare outer wall foot behind both bases.
    behind_be_foot = [r for r in rocks if r.x < -11800.0 and abs(r.y) < 4500.0 and field.sample_world(r.x, r.y) < 350.0]
    behind_nf_foot = [r for r in rocks if r.x > 11800.0 and abs(r.y) < 4500.0 and field.sample_world(r.x, r.y) < 350.0]
    assert len(behind_be_foot) >= 8 and len(behind_nf_foot) >= 8

    # Dense multi-tiered forest clusters (not lonely 4096 HU single trees): median tree nearest-neighbor < 900 HU.
    forest_props = [p for p in props if p.zone == "forest"]
    assert forest_props
    assert any(p.kind_id == "tree" for p in forest_props)
    assert any(p.kind_id == "tree_small" for p in forest_props)
    assert any(p.kind_id == "bush" for p in forest_props)
    nn_dists = [
        min(math.hypot(a.x - b.x, a.y - b.y) for j, b in enumerate(trees) if i != j)
        for i, a in enumerate(trees)
    ]
    assert float(np.median(nn_dists)) < 900.0
    # Talus & cliff dressing populates grounded boulder clusters.
    assert any(p.zone == "talus" for p in props)

    # Geological rock rule: zero rock props on open flat green meadows far from steep cliff faces.
    from core.props import _slope_degrees

    slope_grid = _slope_degrees(field)
    steep_mask = slope_grid >= 30.0
    cw = field.world_width_hu / (field.grid_width - 1)
    ch = field.world_height_hu / (field.grid_height - 1)
    near_steep = np.zeros_like(steep_mask)
    rx, ry = max(1, int(450.0 / cw)), max(1, int(450.0 / ch))
    for dy in range(-ry, ry + 1):
        for dx in range(-rx, rx + 1):
            near_steep |= np.roll(steep_mask, (dy, dx), axis=(0, 1))
    for rock in rocks:
        c = int(round((rock.x + half_w) / cw))
        r = int(round((rock.y + half_h) / ch))
        assert near_steep[r, c] or slope_grid[r, c] >= 10.0, (
            f"Rock {rock.kind_id} ({rock.zone}) placed on open flat meadow at ({rock.x:.0f}, {rock.y:.0f})"
        )

    # Strict skybox hull clearance: no tree canopy or rock hull ever clips into the map border wall.
    for prop in props:
        edge_dist = min(half_w - abs(prop.x), half_h - abs(prop.y))
        assert edge_dist >= KINDS[prop.kind_id].footprint_radius_hu + 100.0

    # Rich multi-tiered forests (hundreds of layered trees + understory shrubs, not sparse twigs).
    bushes = [p for p in props if p.kind_id == "bush"]
    assert len(trees) >= 150 and len(bushes) >= 200


def test_foliage_disables_vrad_self_shadowing_so_crowns_do_not_bake_black() -> None:
    """VRAD's -StaticPropPolys lets leaf cards shadow their own crown; rocks must keep full shading."""

    from core import HeightField
    from core.props import PropPlacement
    from source.prop_catalog import FOLIAGE_KINDS, build_prop_entities
    from source.vmf.ids import DeterministicIdAllocator

    field = HeightField(np.zeros((9, 9)), 4096.0, 4096.0)
    for kind in (*sorted(FOLIAGE_KINDS), "rock_large"):
        placement = PropPlacement(kind_id=kind, variant=0, x=0.0, y=0.0, yaw_degrees=0.0, zone="open")
        (prop,) = (
            dict(entity.properties)
            for entity in build_prop_entities([placement], field, DeterministicIdAllocator())
            if entity.classname == "prop_static"
        )
        expected = "1" if kind in FOLIAGE_KINDS else None
        assert prop.get("disableselfshadowing") == expected
        assert prop.get("ignorenormals") == expected


def test_prop_catalog_blocks_broken_vrad_and_ssbump_models_across_all_ecologies() -> None:
    """Banned models (lighttree04a/b/c, non-$staticprop palms/palm0*, rockcliff_cluster skin 0) must stay excluded."""

    from source.prop_catalog import ECOLOGY_PROP_MODELS, PROP_MODELS

    all_catalogs = [("default", PROP_MODELS), *ECOLOGY_PROP_MODELS.items()]
    banned_substrings = ("lighttree04", "palms/palm0", "grassclump", "lake/spruce_", "bigbush1a")
    for catalog_name, catalog in all_catalogs:
        for kind, models in catalog.items():
            for entry in models:
                lower = entry.model.lower()
                for banned in banned_substrings:
                    assert banned not in lower, f"{catalog_name}.{kind} contains banned model {entry.model}"
                if "rockcliff_cluster" in lower:
                    assert entry.skin != 0, f"{catalog_name}.{kind} uses broken $ssbump skin 0 on {entry.model}"


def test_max_sliders_export_stays_safely_below_source_4096_static_prop_limit() -> None:
    """Even at maximum vegetation sliders, total exported prop_static (gameplay + dressing + 3D skybox) stays < 4096."""

    from dataclasses import replace

    from core import ReplaceTerrain, load_project
    from core.analysis.footprints import measure_footprints, solid_prop_obstacles
    from source import EmpiresStarterProfile, build_empires_starter_document
    from source.empires_starter import MAX_EXPORT_STATIC_PROPS

    example = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"
    base_state = load_project(example)
    max_state = replace(
        base_state,
        terrain_settings=replace(
            base_state.terrain_settings,
            cover_density=4.0,
            tree_amount=2.0,
            bush_amount=2.0,
            rock_amount=2.0,
            field_tree_amount=1.0,
        ),
    )
    terrain = generate_terrain(max_state)
    committed = ReplaceTerrain(terrain).apply(max_state)
    props = propose_props(committed, terrain.heightfield)
    assert len(props) <= MAX_PROPS

    # Base and build-plot footprints must still fit cleanly with dense max-slider forests.
    obs = solid_prop_obstacles(committed, terrain.heightfield)
    assert measure_footprints(committed, terrain.heightfield, obstacles=obs).all_fit

    doc = build_empires_starter_document(
        committed,
        terrain,
        EmpiresStarterProfile(prop_density=1.0, enable_3d_skybox=True),
    ).require_document()
    total_static_props = sum(1 for e in doc.entities if e.classname == "prop_static")
    assert len(props) < total_static_props <= MAX_EXPORT_STATIC_PROPS < 4096


def test_editing_infantry_pathway_keeps_distant_trees_spatially_stable() -> None:
    """Modifying a local SIDE infantry route must not re-roll distant tree placements across the map."""

    from dataclasses import replace

    from core import Point2D, Route, RouteType, load_project
    from core.props import TREE_KINDS

    example = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"
    base = load_project(example)
    inf_a1 = Route("inf_a", RouteType.SIDE, (Point2D(-6000.0, 4000.0), Point2D(-3000.0, 5000.0)), 384.0)
    inf_b1 = Route("inf_b", RouteType.SIDE, (Point2D(6000.0, -4000.0), Point2D(3000.0, -5000.0)), 384.0)
    state_v1 = replace(base, routes=base.routes + (inf_a1, inf_b1))
    field_v1 = generate_terrain(state_v1).heightfield

    # Modify the infantry pathways in their local corridor and regenerate terrain.
    inf_a2 = Route(
        "inf_a",
        RouteType.SIDE,
        (Point2D(-6000.0, 4000.0), Point2D(-4200.0, 5600.0), Point2D(-2800.0, 5200.0)),
        384.0,
    )
    inf_b2 = Route(
        "inf_b",
        RouteType.SIDE,
        (Point2D(6000.0, -4000.0), Point2D(4200.0, -5600.0), Point2D(2800.0, -5200.0)),
        384.0,
    )
    state_v2 = replace(base, routes=base.routes + (inf_a2, inf_b2))
    field_v2 = generate_terrain(state_v2).heightfield

    def _far_tree_signatures(props: tuple[PropPlacement, ...]) -> set[tuple[str, str, float, float, int]]:
        return {
            (p.placement_id, p.kind_id, round(float(p.x), 2), round(float(p.y), 2), int(p.variant))
            for p in props
            if p.kind_id in TREE_KINDS
            and not (-8000.0 <= float(p.x) <= -1000.0 and 2000.0 <= float(p.y) <= 7500.0)
            and not (1000.0 <= float(p.x) <= 8000.0 and -7500.0 <= float(p.y) <= -2000.0)
        }

    far_v1 = _far_tree_signatures(propose_props(state_v1, field_v1))
    far_v2 = _far_tree_signatures(propose_props(state_v2, field_v2))
    assert len(far_v1) >= 80
    unchanged = far_v1 & far_v2
    ratio = len(unchanged) / len(far_v1)
    assert ratio >= 0.80, f"Expected >= 80% distant trees unchanged after local route edit, got {ratio:.1%}"

