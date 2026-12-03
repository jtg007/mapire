"""Tests for Empires-style layout generation, resource Barracks spots, and +50% risk/reward nodes."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from core import (
    Base,
    DEFAULT_RESOURCE_BARRACKS_RADIUS_HU,
    Faction,
    GridSampling,
    HIGH_VALUE_RESOURCE_MULTIPLIER,
    LayoutGenerationOptions,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteEndpoint,
    RouteType,
    SpawnOrientation,
    SymmetryFixOptions,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    UpdateResource,
    analyze_layout,
    deserialize_project,
    fix_symmetry,
    generate_random_layout,
    generate_terrain,
    pick_random_variant,
    project_from_dict,
    project_to_dict,
    resource_barracks_pads,
    resource_has_barracks_spot,
    serialize_project,
    validate_project_state,
)
from core.props import PropSettings, propose_props
from source import EmpiresStarterProfile, build_empires_starter_document
from tests.test_random_variant import _empty_state_for_look
from ui.project_controller import ProjectController, new_project_state


@pytest.mark.parametrize("look_key", ("canyon", "highlands", "mesa", "islands"))
def test_default_spawns_are_diagonal_opposite_corners(look_key: str) -> None:
    empty = _empty_state_for_look(look_key)
    half_w = empty.map_width_hu / 2.0
    half_h = empty.map_height_hu / 2.0

    generated = generate_random_layout(empty, 424242)
    assert generated.be_base is not None and generated.nf_base is not None
    # Opposite corners: substantial X and Y offset and exact 180-degree inversion.
    assert abs(generated.be_base.x) >= 0.45 * half_w
    assert abs(generated.be_base.y) >= 0.35 * half_h
    assert generated.nf_base.x == pytest.approx(-generated.be_base.x, abs=0.2)
    assert generated.nf_base.y == pytest.approx(-generated.be_base.y, abs=0.2)


def test_explicit_spawn_orientations_place_bases_in_requested_corners() -> None:
    empty = _empty_state_for_look("canyon")
    half_h = empty.map_height_hu / 2.0

    sw_ne = generate_random_layout(
        empty, 314159, LayoutGenerationOptions(spawn_orientation=SpawnOrientation.DIAGONAL_SW_NE)
    )
    assert sw_ne.be_base.x < 0 and sw_ne.be_base.y < -0.35 * half_h
    assert sw_ne.nf_base.x > 0 and sw_ne.nf_base.y > 0.35 * half_h

    nw_se = generate_random_layout(
        empty, 314159, LayoutGenerationOptions(spawn_orientation=SpawnOrientation.DIAGONAL_NW_SE)
    )
    assert nw_se.be_base.x < 0 and nw_se.be_base.y > 0.35 * half_h
    assert nw_se.nf_base.x > 0 and nw_se.nf_base.y < -0.35 * half_h

    we = generate_random_layout(
        empty, 314159, LayoutGenerationOptions(spawn_orientation=SpawnOrientation.WEST_EAST)
    )
    assert we.be_base.x < 0 and abs(we.be_base.y) <= 0.16 * half_h
    assert we.nf_base.x == pytest.approx(-we.be_base.x, abs=0.2)

    # Explicit diagonal on Coast stays dry above the southern shoreline.
    coast_empty = _empty_state_for_look("coast")
    coast_diag = generate_random_layout(
        coast_empty, 314159, LayoutGenerationOptions(spawn_orientation=SpawnOrientation.DIAGONAL_SW_NE)
    )
    assert coast_diag.be_base.y < coast_diag.nf_base.y - 0.25 * (coast_empty.map_height_hu / 2.0)


@pytest.mark.parametrize(
    "look_key,main_lanes,flank_lanes,resource_nodes",
    [
        ("canyon", 1, 0, 2),
        ("canyon", 1, 2, 6),
        ("canyon", 2, 2, 8),
        ("canyon", 3, 4, 10),
        ("highlands", 1, 2, 5),  # odd -> contested center node at (0, 0)
        ("mesa", 2, 1, 7),       # odd -> contested center node at (0, 0)
        ("islands", 1, 2, 4),
        ("coast", 2, 2, 7),
    ],
)
def test_configurable_lanes_and_resource_node_counts(
    look_key: str,
    main_lanes: int,
    flank_lanes: int,
    resource_nodes: int,
) -> None:
    empty = _empty_state_for_look(look_key)
    opts = LayoutGenerationOptions(
        main_lanes=main_lanes,
        flank_lanes=flank_lanes,
        resource_nodes=resource_nodes,
    )
    first = generate_random_layout(empty, 515001, opts)
    second = generate_random_layout(empty, 515001, opts)
    assert first == second
    assert len(first.resources) == resource_nodes

    analysis = analyze_layout(first)
    assert analysis.connectivity.base_connectivity is True
    assert all(r.be_reachable and r.nf_reachable for r in analysis.resources)
    if main_lanes + flank_lanes >= 2:
        assert analysis.route_redundancy.edge_disjoint_paths_be_nf >= 2

    if resource_nodes % 2 == 1 and look_key != "coast":
        # Odd count adds a contested neutral center node with equal BE/NF route distance!
        assert any(
            ra.be_distance_hu is not None
            and ra.nf_distance_hu is not None
            and abs(ra.be_distance_hu - ra.nf_distance_hu) <= 1.0
            for ra in analysis.resources
        )


def test_resource_barracks_spot_creates_flat_buildable_pad_and_clears_props() -> None:
    empty = _empty_state_for_look("canyon")
    state = generate_random_layout(
        empty,
        616161,
        LayoutGenerationOptions(
            main_lanes=1,
            flank_lanes=2,
            resource_nodes=4,
            resource_barracks_spots=True,
            high_value_no_barracks_chance=0.0,
        ),
    )
    assert all(r.barracks_spot is True and r.value_multiplier == 1.0 for r in state.resources)
    pads = resource_barracks_pads(state)
    assert len(pads) == len(state.resources)

    # Pads must be 180-degree point-symmetric in pairs.
    centers = [(round(c.x, 1), round(c.y, 1)) for _r, c, _rad in pads]
    for cx, cy in centers:
        assert any(abs(ox + cx) <= 0.5 and abs(oy + cy) <= 0.5 for ox, oy in centers)

    terrain = generate_terrain(state)
    hf = terrain.heightfield
    # Verify flat ground across a BE Barracks hull (~560 x 380 HU half-extents) at every Barracks spot.
    for _res, center, radius in pads:
        assert radius == pytest.approx(DEFAULT_RESOURCE_BARRACKS_RADIUS_HU)
        samples = [
            hf.sample_world(center.x + dx, center.y + dy)
            for dx in (-480.0, 0.0, 480.0)
            for dy in (-320.0, 0.0, 320.0)
        ]
        assert max(samples) - min(samples) <= 12.0

    # Solid props must stay outside the Barracks pad clearance.
    props = propose_props(state, hf, PropSettings(density=2.0))
    solid = [p for p in props if p.kind_id != "bush"]
    for _res, center, radius in pads:
        for prop in solid:
            assert math.hypot(prop.x - center.x, prop.y - center.y) >= radius - 140.0


def test_high_value_no_barracks_chance_omits_pad_and_exports_plus_50_percent_vmf() -> None:
    empty = _empty_state_for_look("canyon")

    # 100% chance -> all resources omit Barracks spot and get 1.5x value.
    all_hv = generate_random_layout(
        empty,
        717171,
        LayoutGenerationOptions(
            resource_nodes=6,
            resource_barracks_spots=True,
            high_value_no_barracks_chance=1.0,
        ),
    )
    assert all(r.barracks_spot is False for r in all_hv.resources)
    assert all(r.value_multiplier == pytest.approx(HIGH_VALUE_RESOURCE_MULTIPLIER) for r in all_hv.resources)
    assert resource_barracks_pads(all_hv) == ()

    # 50% chance -> deterministic symmetric pairs (BE-side and NF-side match).
    mixed = generate_random_layout(
        empty,
        717172,
        LayoutGenerationOptions(
            resource_nodes=8,
            resource_barracks_spots=True,
            high_value_no_barracks_chance=0.5,
        ),
    )
    hv_nodes = [r for r in mixed.resources if r.value_multiplier > 1.01]
    std_nodes = [r for r in mixed.resources if r.value_multiplier <= 1.01]
    assert len(hv_nodes) >= 2 and len(std_nodes) >= 2
    assert len(hv_nodes) % 2 == 0
    assert all(r.barracks_spot is False for r in hv_nodes)
    assert all(r.barracks_spot is True for r in std_nodes)
    assert len(resource_barracks_pads(mixed)) == len(std_nodes)

    # Verify Empires Starter VMF export writes 1.5x ResourcesSecond for high-value nodes!
    terrain = generate_terrain(mixed, sampling=GridSampling(65, 49))
    profile = EmpiresStarterProfile(resource_rate_per_second=2.0, max_resource_points_per_faction=None)
    result = build_empires_starter_document(replace(mixed, terrain_result=terrain), terrain, profile=profile)
    assert result.success and result.document is not None

    rates_by_target: dict[str, float] = {}
    for entity in result.document.entities:
        if entity.classname == "emp_resource_point":
            props = dict(entity.properties)
            rates_by_target[props["targetname"]] = float(props["ResourcesSecond"])

    extra_by_id = {extra.resource_id: extra for extra in result.extra_resources}
    for res in mixed.resources:
        extra = extra_by_id[res.resource_id]
        expected_rate = 2.0 * res.value_multiplier
        assert rates_by_target[extra.resource_targetname] == pytest.approx(expected_rate, abs=1e-4)


def test_resource_metadata_roundtrips_serialization_and_symmetry() -> None:
    base = new_project_state()
    state = replace(
        base,
        be_base=Base(Faction.BE, -6000.0, -4000.0),
        nf_base=Base(Faction.NF, 6000.0, 4000.0),
        resources=(
            Resource("r1", -2500.0, 1800.0, value_multiplier=1.5, barracks_spot=False),
            Resource("r2", -3500.0, -1200.0, value_multiplier=1.0, barracks_spot=True),
        ),
    )
    assert validate_project_state(state) == ()
    reopened = deserialize_project(serialize_project(state))
    assert reopened == state

    # Legacy JSON without new resource/terrain fields loads cleanly with backward-compatible defaults.
    payload = project_to_dict(state)
    payload["terrain_settings"].pop("resource_barracks_pad_radius_hu", None)
    payload["terrain_settings"].pop("route_ramp_max_slope_deg", None)
    for item in payload["resources"]:
        item.pop("value_multiplier", None)
        item.pop("barracks_spot", None)
    legacy = project_from_dict(payload)
    assert legacy.terrain_settings.resource_barracks_pad_radius_hu is None
    assert legacy.terrain_settings.route_ramp_max_slope_deg is None
    assert all(r.value_multiplier == 1.0 and r.barracks_spot is None for r in legacy.resources)
    assert not resource_has_barracks_spot(legacy.resources[0], legacy.terrain_settings)

    # Symmetry fix preserves value_multiplier and barracks_spot on mirrored copies!
    fixed = fix_symmetry(state, SymmetryFixOptions(mode=SymmetryMode.POINT_180)).state
    assert len(fixed.resources) == 4
    hv_fixed = [r for r in fixed.resources if r.value_multiplier == pytest.approx(1.5)]
    bks_fixed = [r for r in fixed.resources if r.barracks_spot is True]
    assert len(hv_fixed) == 2 and all(r.barracks_spot is False for r in hv_fixed)
    assert len(bks_fixed) == 2


def test_update_resource_command_and_ui_layout_generator_controls() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from ui.terrain_panel import TerrainWorkflowPanel

    app = QApplication.instance() or QApplication([])
    controller = ProjectController(new_project_state())
    panel = TerrainWorkflowPanel(controller)
    panel.refresh(controller.state, None, None, False, draft_state=controller.draft_state)
    simple = panel.simple_panel

    # Configure diagonal SW <-> NE, 2 main lanes, 2 flank lanes, 6 resources, 100% +50% risk/reward.
    simple.spawn_orientation_combo.setCurrentIndex(
        simple.spawn_orientation_combo.findData(SpawnOrientation.DIAGONAL_SW_NE)
    )
    simple.main_lanes_spin.setValue(2)
    simple.flank_lanes_spin.setValue(2)
    simple.resource_nodes_spin.setValue(6)
    simple.high_value_chance_slider.setValue(20)  # 100%

    opts = simple.layout_generation_options()
    assert opts.spawn_orientation is SpawnOrientation.DIAGONAL_SW_NE
    assert opts.main_lanes == 2 and opts.flank_lanes == 2 and opts.resource_nodes == 6
    assert opts.high_value_no_barracks_chance == pytest.approx(1.0)

    seed = simple.new_random_map(confirm_replace=True)
    assert seed is not None
    draft = controller.draft_state
    assert draft.be_base.x < 0 and draft.be_base.y < 0
    assert draft.nf_base.x > 0 and draft.nf_base.y > 0
    assert len(draft.resources) == 6
    assert all(r.value_multiplier == pytest.approx(1.5) and r.barracks_spot is False for r in draft.resources)

    # UpdateResource command toggles one node back to standard + Barracks spot and undoes cleanly.
    target_id = draft.resources[0].resource_id
    controller.execute(UpdateResource(target_id, value_multiplier=1.0, barracks_spot=True))
    updated = next(r for r in controller.draft_state.resources if r.resource_id == target_id)
    assert updated.value_multiplier == 1.0 and updated.barracks_spot is True
    controller.undo()
    reverted = next(r for r in controller.draft_state.resources if r.resource_id == target_id)
    assert reverted.value_multiplier == pytest.approx(1.5) and reverted.barracks_spot is False
    app.processEvents()
