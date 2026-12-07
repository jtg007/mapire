"""Domain tests for AP-1 schema contract, tuning commands, and sculpt falloff presets."""

from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest

from core import (
    AddRouteWithConnections,
    AddSymmetricRouteWithConnections,
    ApplyHeightVariationToAll,
    Base,
    BuildPlot,
    Faction,
    History,
    Junction,
    PROP_CATEGORY_KEYS,
    Point2D,
    ProjectState,
    PropCategoryModels,
    PropMixEntry,
    PropZone,
    PropZoneKind,
    Resource,
    Route,
    RouteAttachment,
    RouteEndpoint,
    RouteType,
    SculptFalloff,
    SculptKind,
    SculptStroke,
    SerializationError,
    SetDefaultHeightVariation,
    SetPropCategoryModels,
    SetSymmetryMode,
    StateValidationError,
    SymmetryFixOptions,
    SymmetryMode,
    SymmetryStrategy,
    TerrainSettings,
    TerrainStyle,
    UpdateBuildPlot,
    UpdateJunction,
    UpdatePropZone,
    UpdateRoute,
    apply_sculpt_stroke,
    deserialize_project,
    fix_symmetry,
    generate_terrain,
    project_from_dict,
    project_to_dict,
    sculpt_falloff_weights,
    serialize_project,
)
from ui.prop_brush_tool import build_sculpt_strokes_symmetric


def _base_state(*, with_terrain: bool = False) -> ProjectState:
    state = ProjectState(
        map_name="ap1_schema_test",
        map_width_hu=8192.0,
        map_height_hu=8192.0,
        seed=42,
        be_base=Base(Faction.BE, -2560.0, 0.0),
        nf_base=Base(Faction.NF, 2560.0, 0.0),
        resources=(
            Resource("res-1", -1024.0, 1024.0, value_multiplier=1.5),
            Resource("res-2", 1024.0, -1024.0, value_multiplier=1.5),
        ),
        junctions=(
            Junction("junc-1", -512.0, -512.0),
            Junction("junc-2", 512.0, 512.0),
        ),
        routes=(
            Route(
                "route-1",
                RouteType.MAIN,
                (Point2D(-2560.0, 0.0), Point2D(0.0, 0.0), Point2D(2560.0, 0.0)),
                1024.0,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.base(Faction.NF),
            ),
        ),
        build_plots=(
            BuildPlot("plot-1", -1536.0, -1536.0, radius_hu=1280.0, faction=Faction.BE),
        ),
        prop_zones=(
            PropZone(
                "zone-1",
                PropZoneKind.FOREST,
                (Point2D(500.0, 500.0), Point2D(1500.0, 500.0), Point2D(1000.0, 1500.0)),
                density=1.0,
            ),
        ),
        terrain_settings=TerrainSettings(
            style=TerrainStyle.FLAT,
            terrain_height_hu=512.0,
            resource_pad_radius_hu=384.0,
        ),
    )
    if with_terrain:
        terrain = generate_terrain(state, grid_width=33, grid_height=33)
        state = replace(state, terrain_result=terrain)
    return state


def test_default_serialization_omits_new_optional_keys_and_loads_legacy() -> None:
    state = _base_state()
    payload = project_to_dict(state)

    assert "symmetry_mode" not in payload
    assert "default_height_variation_hu" not in payload
    assert "prop_category_models" not in payload
    assert "prop_tree_multiplier" not in payload["routes"][0]
    assert "floor_undulation_hu" not in payload["routes"][0]
    assert "prop_rock_multiplier" not in payload["junctions"][0]
    assert "floor_undulation_hu" not in payload["junctions"][0]

    reloaded = deserialize_project(serialize_project(state))
    assert reloaded == state
    assert reloaded.symmetry_mode is SymmetryMode.OFF
    assert reloaded.default_height_variation_hu == 0.0
    assert reloaded.prop_category_models.is_empty()
    assert reloaded.resources[0].value_multiplier == 1.5
    assert reloaded.terrain_settings.resource_pad_radius_hu == 384.0


def test_full_ap1_schema_roundtrip_and_path_normalization() -> None:
    models = PropCategoryModels(
        tree_small=("\\Models\\Common\\Props_Foliage\\Poplar01a.mdl",),
        tree=("models/common/props_foliage/tree_orex_static.mdl",),
        rock_medium=("models/common/props_foliage/lake/rockmedium_var1.mdl",),
        rock_large=("models/common/props_foliage/lake/rocklarge_a.mdl",),
        bush=("models/common/props_foliage/lake/busha.mdl",),
    )
    assert models.tree_small == ("models/common/props_foliage/poplar01a.mdl",)
    assert models.models_for_kind("cliff_rock") == models.rock_large
    assert models.models_for_kind("unknown_kind") == ()

    stroke_sharp = SculptStroke(
        SculptKind.RAISE,
        (Point2D(0.0, 0.0),),
        radius_hu=512.0,
        strength=64.0,
        falloff=SculptFalloff.SHARP,
    )
    stroke_soft = SculptStroke(
        SculptKind.LOWER,
        (Point2D(512.0, 0.0),),
        radius_hu=256.0,
        strength=32.0,
    )

    state = replace(
        _base_state(),
        symmetry_mode=SymmetryMode.QUAD_XY,
        default_height_variation_hu=32.0,
        prop_category_models=models,
        junctions=(
            Junction(
                "junc-1",
                -512.0,
                -512.0,
                height_variation=24.0,
                prop_tree_multiplier=0.0,
                prop_rock_multiplier=2.5,
                prop_bush_multiplier=0.5,
                floor_undulation_hu=0.0,
            ),
        ),
        routes=(
            Route(
                "route-1",
                RouteType.MAIN,
                (Point2D(-2560.0, 0.0), Point2D(2560.0, 0.0)),
                1024.0,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.base(Faction.NF),
                height_variation=32.0,
                prop_tree_multiplier=1.75,
                prop_rock_multiplier=0.25,
                prop_bush_multiplier=2.0,
                floor_undulation_hu=96.0,
            ),
        ),
        terrain_settings=replace(
            _base_state().terrain_settings,
            sculpt_strokes=(stroke_sharp, stroke_soft),
        ),
    )

    payload = project_to_dict(state)
    assert payload["symmetry_mode"] == "QUAD_XY"
    assert payload["default_height_variation_hu"] == 32.0
    assert set(payload["prop_category_models"].keys()) == set(PROP_CATEGORY_KEYS)
    assert payload["terrain_settings"]["sculpt_strokes"][0]["falloff"] == "SHARP"
    assert "falloff" not in payload["terrain_settings"]["sculpt_strokes"][1]

    reloaded = deserialize_project(serialize_project(state))
    assert reloaded == state
    assert reloaded.junctions[0].floor_undulation_hu == 0.0
    assert reloaded.routes[0].floor_undulation_hu == 96.0
    assert reloaded.terrain_settings.sculpt_strokes[0].falloff is SculptFalloff.SHARP
    assert reloaded.terrain_settings.sculpt_strokes[1].falloff is SculptFalloff.SOFT


def test_validation_rejects_banned_category_models_and_invalid_ap1_fields() -> None:
    state = _base_state()

    for bad_path in (
        "models/common/props_foliage/lighttree04a.mdl",
        "models/common/props_foliage/palms/palm02.mdl",
        "models/common/props_foliage/lake/spruce_01.mdl",
        "models/common/props_foliage/shrubs/bigbush1a.mdl",
        "models/imperial/props/imp_crateammo.mdl",
        "models/../escape.mdl",
        "models/not_a_model.vtf",
    ):
        with pytest.raises(StateValidationError):
            SetPropCategoryModels(PropCategoryModels(tree=(bad_path,))).apply(state)

    with pytest.raises(StateValidationError):
        SetDefaultHeightVariation(-4.0).apply(state)

    with pytest.raises(StateValidationError):
        UpdateJunction("junc-1", prop_rock_multiplier=-0.5).apply(state)

    with pytest.raises(StateValidationError):
        UpdateJunction("junc-1", floor_undulation_hu=-10.0).apply(state)

    with pytest.raises(StateValidationError):
        UpdateRoute(replace(state.routes[0], prop_tree_multiplier=float("nan"))).apply(state)

    with pytest.raises(StateValidationError):
        UpdateRoute(replace(state.routes[0], floor_undulation_hu=-1.0)).apply(state)

    raw = project_to_dict(state)
    raw["prop_category_models"] = {"invalid_bucket": ["models/ok.mdl"]}
    with pytest.raises(SerializationError):
        project_from_dict(raw)


def test_non_terrain_commands_preserve_committed_terrain_and_undo() -> None:
    state = _base_state(with_terrain=True)
    history = History(state)

    after_sym = history.execute(SetSymmetryMode(SymmetryMode.POINT_180))
    assert after_sym.symmetry_mode is SymmetryMode.POINT_180
    assert after_sym.terrain_result is state.terrain_result

    after_def = history.execute(SetDefaultHeightVariation(32.0))
    assert after_def.default_height_variation_hu == 32.0
    assert after_def.terrain_result is state.terrain_result

    custom_models = PropCategoryModels(
        bush=("models/common/props_foliage/lake/busha.mdl",),
    )
    after_models = history.execute(SetPropCategoryModels(custom_models))
    assert after_models.prop_category_models == custom_models
    assert after_models.terrain_result is state.terrain_result

    mix = (PropMixEntry("rock_large", "models/common/props_foliage/lake/rocklarge_a.mdl", 2.0),)
    after_zone = history.execute(
        UpdatePropZone("zone-1", kind=PropZoneKind.ROCK, density=2.2, mix=mix, seed_offset=7)
    )
    assert after_zone.terrain_result is state.terrain_result
    assert after_zone.prop_zones[0].kind is PropZoneKind.ROCK
    assert after_zone.prop_zones[0].density == pytest.approx(2.2)
    assert after_zone.prop_zones[0].mix == mix
    assert after_zone.prop_zones[0].seed_offset == 7

    after_clear_mix = history.execute(UpdatePropZone("zone-1", clear_mix=True))
    assert after_clear_mix.prop_zones[0].mix == ()
    assert after_clear_mix.terrain_result is state.terrain_result

    # Undo back through every edit cleanly.
    assert history.undo().prop_zones[0].mix == mix
    assert history.undo().prop_zones[0].kind is PropZoneKind.FOREST
    assert history.undo().prop_category_models.is_empty()
    assert history.undo().default_height_variation_hu == 0.0
    assert history.undo().symmetry_mode is SymmetryMode.OFF


def test_apply_height_variation_to_all_update_build_plot_and_update_junction() -> None:
    state = _base_state(with_terrain=True)
    history = History(state)

    applied = history.execute(ApplyHeightVariationToAll(32.0))
    assert applied.default_height_variation_hu == 32.0
    assert all(r.height_variation == 32.0 for r in applied.routes)
    assert all(j.height_variation == 32.0 for j in applied.junctions)
    assert applied.terrain_result is None

    # Undo restores original terrain and variations.
    restored = history.undo()
    assert restored.terrain_result is state.terrain_result
    assert restored.routes[0].height_variation == 0.0
    assert restored.default_height_variation_hu == 0.0

    # UpdateBuildPlot edits radius and faction atomically, including clearing faction to Auto (None).
    updated_plot = history.execute(UpdateBuildPlot("plot-1", radius_hu=1600.0, faction=Faction.NF))
    assert updated_plot.build_plots[0].radius_hu == 1600.0
    assert updated_plot.build_plots[0].faction is Faction.NF
    assert updated_plot.terrain_result is None

    shared_plot = history.execute(UpdateBuildPlot("plot-1", clear_faction=True))
    assert shared_plot.build_plots[0].faction is None
    assert shared_plot.build_plots[0].radius_hu == 1600.0

    with pytest.raises(StateValidationError):
        UpdateBuildPlot("missing-plot", radius_hu=1024.0).apply(state)

    # UpdateJunction updates prop multipliers & local floor_undulation_hu and supports clear.
    j_state = UpdateJunction(
        "junc-1",
        prop_tree_multiplier=0.25,
        prop_rock_multiplier=1.8,
        prop_bush_multiplier=0.0,
        floor_undulation_hu=64.0,
    ).apply(state)
    j0 = j_state.junctions[0]
    assert j0.prop_tree_multiplier == pytest.approx(0.25)
    assert j0.prop_rock_multiplier == pytest.approx(1.8)
    assert j0.prop_bush_multiplier == pytest.approx(0.0)
    assert j0.floor_undulation_hu == pytest.approx(64.0)
    assert j_state.terrain_result is None

    j_cleared = UpdateJunction("junc-1", clear_floor_undulation=True).apply(j_state)
    assert j_cleared.junctions[0].floor_undulation_hu is None


def test_route_split_and_symmetric_add_preserve_tuning_fields() -> None:
    base = _base_state()
    tuned_route = replace(
        base.routes[0],
        height_variation=20.0,
        prop_tree_multiplier=0.5,
        prop_rock_multiplier=2.0,
        prop_bush_multiplier=1.5,
        floor_undulation_hu=48.0,
    )
    state = replace(base, routes=(tuned_route,))

    after_split = AddRouteWithConnections(
        route_id="branch-1",
        route_type=RouteType.SIDE,
        points=(Point2D(0.0, 0.0), Point2D(0.0, 1024.0)),
        width_hu=512.0,
        start_connection=RouteAttachment("route-1", Point2D(0.0, 0.0)),
        end_connection=None,
        height_variation=16.0,
        prop_tree_multiplier=0.2,
        prop_rock_multiplier=1.8,
        prop_bush_multiplier=0.8,
        floor_undulation_hu=32.0,
    ).apply(state)

    split_segments = [r for r in after_split.routes if r.route_id.startswith("route-1")]
    assert len(split_segments) == 2
    for seg in split_segments:
        assert seg.prop_tree_multiplier == pytest.approx(0.5)
        assert seg.prop_rock_multiplier == pytest.approx(2.0)
        assert seg.prop_bush_multiplier == pytest.approx(1.5)
        assert seg.floor_undulation_hu == pytest.approx(48.0)

    branch = next(r for r in after_split.routes if r.route_id == "branch-1")
    assert branch.prop_tree_multiplier == pytest.approx(0.2)
    assert branch.floor_undulation_hu == pytest.approx(32.0)

    after_sym = AddSymmetricRouteWithConnections(
        route_id="sym-a",
        mirror_route_id="sym-b",
        route_type=RouteType.SIDE,
        points=(Point2D(-1024.0, 1024.0), Point2D(-512.0, 1536.0)),
        width_hu=512.0,
        start_connection=RouteEndpoint.resource("res-1"),
        end_connection=None,
        symmetry_mode=SymmetryMode.POINT_180,
        height_variation=24.0,
        prop_tree_multiplier=0.4,
        prop_rock_multiplier=2.2,
        prop_bush_multiplier=0.6,
        floor_undulation_hu=72.0,
    ).apply(base)
    for rid in ("sym-a", "sym-b"):
        r = next(item for item in after_sym.routes if item.route_id == rid)
        assert r.prop_tree_multiplier == pytest.approx(0.4)
        assert r.prop_rock_multiplier == pytest.approx(2.2)
        assert r.prop_bush_multiplier == pytest.approx(0.6)
        assert r.floor_undulation_hu == pytest.approx(72.0)


def test_sculpt_falloff_profiles_and_symmetry_propagation() -> None:
    norm = np.array([0.0, 0.5, 0.7, 0.85, 1.0], dtype=np.float64)
    w_soft = sculpt_falloff_weights(norm, SculptFalloff.SOFT)
    w_linear = sculpt_falloff_weights(norm, SculptFalloff.LINEAR)
    w_sharp = sculpt_falloff_weights(norm, SculptFalloff.SHARP)

    np.testing.assert_allclose(w_soft, (1.0 - norm * norm) ** 2)
    np.testing.assert_allclose(w_linear, 1.0 - norm)
    assert w_sharp[0] == pytest.approx(1.0)
    assert w_sharp[2] == pytest.approx(1.0)  # flat core up to 0.70*R
    assert w_sharp[3] == pytest.approx(0.5)
    assert w_sharp[4] == pytest.approx(0.0)
    assert w_sharp[2] > w_linear[2] > w_soft[2]

    flat = np.zeros((65, 65), dtype=np.float64)
    grids = {
        falloff: apply_sculpt_stroke(
            flat,
            4096.0,
            4096.0,
            SculptStroke(SculptKind.RAISE, (Point2D(0.0, 0.0),), radius_hu=1024.0, strength=100.0, falloff=falloff),
        )
        for falloff in (SculptFalloff.SOFT, SculptFalloff.LINEAR, SculptFalloff.SHARP)
    }
    assert grids[SculptFalloff.SHARP].sum() > grids[SculptFalloff.LINEAR].sum()
    assert not np.array_equal(grids[SculptFalloff.SOFT], grids[SculptFalloff.LINEAR])
    assert not np.array_equal(grids[SculptFalloff.LINEAR], grids[SculptFalloff.SHARP])

    # Roughen also respects falloff deterministically.
    rough_soft = apply_sculpt_stroke(
        flat,
        4096.0,
        4096.0,
        SculptStroke(SculptKind.ROUGHEN, (Point2D(0.0, 0.0),), radius_hu=1024.0, strength=80.0, falloff=SculptFalloff.SOFT),
    )
    rough_sharp = apply_sculpt_stroke(
        flat,
        4096.0,
        4096.0,
        SculptStroke(SculptKind.ROUGHEN, (Point2D(0.0, 0.0),), radius_hu=1024.0, strength=80.0, falloff=SculptFalloff.SHARP),
    )
    assert np.abs(rough_sharp).sum() > np.abs(rough_soft).sum()

    sym_strokes = build_sculpt_strokes_symmetric(
        SculptKind.RAISE,
        (Point2D(-1000.0, 500.0),),
        radius_hu=512.0,
        strength=80.0,
        target_height_hu=None,
        symmetry_mode=SymmetryMode.POINT_180,
        falloff=SculptFalloff.SHARP,
    )
    assert len(sym_strokes) == 2
    assert all(s.falloff is SculptFalloff.SHARP for s in sym_strokes)


def test_fix_symmetry_preserves_and_balances_ap1_route_junction_and_sculpt_fields() -> None:
    state = replace(
        _base_state(),
        junctions=(
            Junction(
                "junc-1",
                -512.0,
                -512.0,
                prop_tree_multiplier=0.5,
                prop_rock_multiplier=1.0,
                prop_bush_multiplier=2.0,
                floor_undulation_hu=40.0,
            ),
            Junction(
                "junc-2",
                512.0,
                512.0,
                prop_tree_multiplier=1.5,
                prop_rock_multiplier=2.0,
                prop_bush_multiplier=1.0,
                floor_undulation_hu=80.0,
            ),
        ),
        routes=(
            Route(
                "route-a",
                RouteType.SIDE,
                (Point2D(-2560.0, 0.0), Point2D(-512.0, -512.0)),
                512.0,
                RouteEndpoint.base(Faction.BE),
                RouteEndpoint.junction("junc-1"),
                prop_tree_multiplier=0.4,
                prop_rock_multiplier=1.2,
                prop_bush_multiplier=0.8,
                floor_undulation_hu=30.0,
            ),
            Route(
                "route-b",
                RouteType.SIDE,
                (Point2D(2560.0, 0.0), Point2D(512.0, 512.0)),
                512.0,
                RouteEndpoint.base(Faction.NF),
                RouteEndpoint.junction("junc-2"),
                prop_tree_multiplier=1.6,
                prop_rock_multiplier=2.8,
                prop_bush_multiplier=1.2,
                floor_undulation_hu=90.0,
            ),
        ),
        terrain_settings=replace(
            _base_state().terrain_settings,
            sculpt_strokes=(
                SculptStroke(
                    SculptKind.RAISE,
                    (Point2D(-1000.0, -200.0),),
                    radius_hu=400.0,
                    strength=60.0,
                    falloff=SculptFalloff.SHARP,
                ),
                SculptStroke(
                    SculptKind.RAISE,
                    (Point2D(1000.0, 200.0),),
                    radius_hu=400.0,
                    strength=60.0,
                    falloff=SculptFalloff.SHARP,
                ),
            ),
        ),
    )

    result = fix_symmetry(
        state,
        SymmetryFixOptions(mode=SymmetryMode.POINT_180, strategy=SymmetryStrategy.BALANCE_BOTH),
    )
    fixed = result.state
    for j in fixed.junctions:
        assert j.prop_tree_multiplier == pytest.approx(1.0)
        assert j.prop_rock_multiplier == pytest.approx(1.5)
        assert j.prop_bush_multiplier == pytest.approx(1.5)
        assert j.floor_undulation_hu == pytest.approx(60.0)
    for r in fixed.routes:
        assert r.prop_tree_multiplier == pytest.approx(1.0)
        assert r.prop_rock_multiplier == pytest.approx(2.0)
        assert r.prop_bush_multiplier == pytest.approx(1.0)
        assert r.floor_undulation_hu == pytest.approx(60.0)
    assert all(s.falloff is SculptFalloff.SHARP for s in fixed.terrain_settings.sculpt_strokes)

    # Also ensure canonical JSON round-trips after symmetry repair.
    parsed = json.loads(serialize_project(fixed))
    assert parsed["routes"][0]["floor_undulation_hu"] == pytest.approx(60.0)
