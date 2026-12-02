"""The first data-driven Empires QA-map scenario uses existing V2 services."""

from __future__ import annotations

from copy import deepcopy

import pytest

from source.qa_scenarios import (
    build_qa_map,
    list_qa_scenarios,
    load_qa_scenario,
    scenario_manifest,
    validate_manifest_matches_map,
)


def test_dynamic_obstruction_scenario_is_loaded_from_data_configuration() -> None:
    available = list_qa_scenarios()
    assert available == (("DYNAMIC_BUILDING_OBSTRUCTION", "Dynamic Building Obstruction"),)

    definition = load_qa_scenario("DYNAMIC_BUILDING_OBSTRUCTION")
    state = definition.project_state
    assert state.map_name == definition.config["map_name"]
    assert state.be_base is not None and state.nf_base is not None
    assert len(state.routes) == 1
    assert state.routes[0].route_id == definition.config["route"]["id"]
    assert len(state.resources) == 4


def test_generated_map_has_flat_route_commander_classic_spawns_and_resources() -> None:
    definition = load_qa_scenario("DYNAMIC_BUILDING_OBSTRUCTION")
    build = build_qa_map(definition, grid_width=33, grid_height=17)

    assert build.terrain_result.heightfield.values.max() == build.terrain_result.heightfield.values.min()
    assert build.project_state.terrain_result is build.terrain_result
    assert len(build.intended_navigation["nodes"]) > 2
    assert build.intended_navigation["edges"]
    inventory = dict(build.starter.entity_inventory)
    assert inventory["emp_building_imp_barracks"] == 1
    assert inventory["emp_building_nf_barracks"] == 1
    assert inventory["emp_imp_commander"] == 1
    assert inventory["emp_nf_commander"] == 1
    assert inventory["emp_resource_point"] == 6  # 2 main-base starter nodes + 4 field resources
    assert inventory.get("emp_info_player_imp", 0) == 0
    assert inventory.get("emp_info_player_nf", 0) == 0
    assert inventory.get("emp_building_nf_radar", 0) == 0
    assert build.starter.document is not None
    alphas = [
        value
        for solid in build.starter.document.world.solids
        for side in solid.sides
        if side.displacement is not None and side.displacement.alphas is not None
        for row in side.displacement.alphas
        for value in row
    ]
    assert min(alphas) == 0
    assert max(alphas) == 255


def test_dynamic_route_uses_barracks_origins_and_preserves_open_bypass_lanes() -> None:
    definition = load_qa_scenario("DYNAMIC_BUILDING_OBSTRUCTION")
    build = build_qa_map(definition, grid_width=33, grid_height=17)
    manifest = build.manifest
    route = build.project_state.routes[0]

    assert (route.points[0].x, route.points[0].y) == (3200.0, -512.0)
    assert (route.points[-1].x, route.points[-1].y) == (-3200.0, 512.0)
    assert manifest["scenario_design"]["starting_faction"] == "NF"
    assert manifest["scenario_design"]["starting_barracks"]["targetname"] == "tg_nf_barracks"
    assert manifest["scenario_design"]["destination_region"]["targetname"] == "tg_be_barracks"
    assert manifest["scenario_design"]["primary_travel_corridor"]["status"].startswith("planned static")
    assert len(manifest["scenario_design"]["exterior_bypass_regions"]) == 2
    assert all(row["minimum_clear_width_hu"] >= route.width_hu for row in manifest["scenario_design"]["exterior_bypass_regions"])
    assert manifest["candidate_building_region"]["native_legality"].startswith("not_checked")
    assert all(row["evidence_status"] == "NOT_RUN" for row in manifest["expected_dynamic_obstruction_transitions"])


def test_manifest_is_derived_from_export_and_marks_native_authorities() -> None:
    definition = load_qa_scenario("DYNAMIC_BUILDING_OBSTRUCTION")
    build = build_qa_map(definition, grid_width=33, grid_height=17)
    manifest = scenario_manifest(definition, build.starter, build.intended_navigation)
    validate_manifest_matches_map(manifest, definition, build.starter, build.intended_navigation)

    assert manifest["map_name"] == build.project_state.map_name
    assert manifest["scenario_type"] == "DYNAMIC_BUILDING_OBSTRUCTION"
    assert [row["faction"] for row in manifest["spawn_regions"]] == ["BE", "NF"]
    assert manifest["required_faction"] == "NF"
    assert manifest["required_building_type"] == "emp_building_nf_radar"
    assert manifest["static_validation"]["initial_required_building_count"] == 0
    assert manifest["static_validation"]["native_route_traversal"] == "not_run"
    assert manifest["candidate_building_region"]["native_legality"].startswith("not_checked")
    assert manifest["static_validation"]["intended_route_connectivity"]["status"] == "PASS"
    assert manifest["static_validation"]["exterior_bypass_geometry"]["status"] == "PASS"
    assert manifest["static_validation"]["exterior_bypass_geometry"]["native_traversal"] == "not_verified"
    assert manifest["static_validation"]["vmf_material_corridor"]["collision_geometry_changed"] is False
    assert manifest["static_validation"]["native_building_placement"] == "not_run"
    assert manifest["required_building_type"] == "emp_building_nf_radar"
    assert len(manifest["required_map_resources"]) >= 3


def test_manifest_tampering_is_rejected() -> None:
    definition = load_qa_scenario("DYNAMIC_BUILDING_OBSTRUCTION")
    build = build_qa_map(definition, grid_width=33, grid_height=17)
    manifest = scenario_manifest(definition, build.starter, build.intended_navigation)
    corrupted = deepcopy(manifest)
    corrupted["candidate_building_region"]["coordinates_hu"][0][0] -= 1
    with pytest.raises(ValueError, match="does not match"):
        validate_manifest_matches_map(corrupted, definition, build.starter, build.intended_navigation)


def test_unknown_qa_scenario_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown QA scenario"):
        load_qa_scenario("DYNAMIC_URBAN_GENERATOR")
