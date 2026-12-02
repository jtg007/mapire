"""Regression tests for the Graph-to-Road vehicle-test candidate (POC 3).

The candidate generator must route every road shape through
``core/terrain/road.py::apply_road``, commit it via ``ReplaceTerrain``
(D-077), export it through the unchanged starter with one explicitly
named test profile, and append the two FGD-verified vehicle factories
without touching the starter defaults.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.generate_graph_road_test_candidate import (
    FACTORY_MIN_ROUTE_DISTANCE_HU,
    MAP_NAME,
    ROAD_TEST_EXPORT_PROFILE,
    append_factories,
    base_heightmap_values,
    build_candidate_state,
    generate,
    place_factories,
    shape_road,
)

from core import GridSampling, HeightField, generate_terrain
from core.commands import ReplaceTerrain
from core.terrain.road import _route_points  # noqa: SLF001 - geometric test probe only
from source import (
    DEFAULT_EMPIRES_STARTER_PROFILE,
    build_empires_starter_document,
)

import math


def _shaped_run(tmp_path: Path) -> dict:
    report = generate(tmp_path / "candidate", compile_vbsp=False, deploy=False)
    assert report["map_name"] == MAP_NAME
    return report


def test_road_shape_comes_from_apply_road(tmp_path: Path) -> None:
    report = _shaped_run(tmp_path)
    road = report["road"]
    assert road["route_id"] == "road-main"
    assert road["core_width_hu"] == 256.0
    assert road["shoulder_width_hu"] == 128.0
    assert road["mask_core_points"] > 500
    assert road["mask_shoulder_points"] > 300
    # A decorative flat map would show no shaping effect at all.
    assert road["max_shaping_delta_hu"] > 5.0


def test_expected_dimensions_and_resolution(tmp_path: Path) -> None:
    report = _shaped_run(tmp_path)
    assert report["project_state"]["map_width_hu"] == 4096.0
    assert report["project_state"]["map_height_hu"] == 4096.0
    assert report["project_state"]["core_grid"] == 129
    # Power 4 is no longer a default candidate (D-101: server crash on load).
    assert report["budget"] == {"tiles_x": 16, "tiles_y": 16, "tile_width_hu": 256.0, "power": 3}
    assert report["computed_geometry"]["terrain_solids"] == 256
    assert report["computed_geometry"]["terrain_displacement_sides"] == 256


def test_grade_is_reported_not_enforced(tmp_path: Path) -> None:
    report = _shaped_run(tmp_path)
    road = report["road"]
    assert road["grade_violations_over_30_deg"] == 0
    assert 0.0 < road["max_smoothed_grade_degrees"] < 30.0


def test_factories_present_with_evidence_backed_keys(tmp_path: Path) -> None:
    report = _shaped_run(tmp_path)
    inventory = report["computed_geometry"]["entity_inventory"]
    assert inventory["emp_building_imp_vehiclefactory"] == 1
    assert inventory["emp_building_nf_vehiclefactory"] == 1
    assert report["computed_geometry"]["entity_count"] == 25  # + 2 dedicated main-base resource pairs, fog, shadow_control, soundscape, env_sun, tonemap, logic_auto
    text = (tmp_path / "candidate" / f"{MAP_NAME}.vmf").read_text(encoding="utf-8")
    for faction, classname in (("be", "emp_building_imp_vehiclefactory"), ("nf", "emp_building_nf_vehiclefactory")):
        assert classname in text
        assert f"tg_{faction}_factory" in text
    assert text.count('"startBuilt" "1"') >= 6  # barracks, refineries, factories


def test_starter_defaults_unchanged() -> None:
    state = build_candidate_state()
    source_field = HeightField(
        values=base_heightmap_values(129),
        world_width_hu=4096.0,
        world_height_hu=4096.0,
        grid_width=129,
        grid_height=129,
    )
    base_terrain = generate_terrain(state, heightmap=source_field, sampling=GridSampling(129, 129))
    shaped_result, _ = shape_road(state, base_terrain)
    committed = ReplaceTerrain(shaped_result).apply(state)
    classic = build_empires_starter_document(committed, shaped_result, DEFAULT_EMPIRES_STARTER_PROFILE)
    assert classic.success
    inventory = dict(classic.entity_inventory)
    assert sum(inventory.values()) == 24  # + 2 dedicated main-base resource pairs, fog, shadow_control, soundscape, sky_camera, env_sun, tonemap, logic_auto
    assert "emp_building_imp_vehiclefactory" not in inventory
    assert "emp_building_nf_vehiclefactory" not in inventory
    assert DEFAULT_EMPIRES_STARTER_PROFILE.terrain_tiles_x == 4
    assert ROAD_TEST_EXPORT_PROFILE.terrain_tiles_x == 8


def test_stale_terrain_snapshot_is_rejected() -> None:
    state = build_candidate_state()
    source_field = HeightField(
        values=base_heightmap_values(129),
        world_width_hu=4096.0,
        world_height_hu=4096.0,
        grid_width=129,
        grid_height=129,
    )
    base_terrain = generate_terrain(state, heightmap=source_field, sampling=GridSampling(129, 129))
    shaped_result, _ = shape_road(state, base_terrain)
    committed = ReplaceTerrain(shaped_result).apply(state)
    # A copied-but-not-committed snapshot must never export as valid (D-077).
    from core.terrain import TerrainMetadata, TerrainResult

    stale_copy = TerrainResult(
        heightfield=shaped_result.heightfield,
        style=shaped_result.style,
        metadata=TerrainMetadata(
            min_height_hu=shaped_result.min_height_hu,
            max_height_hu=shaped_result.max_height_hu,
            route_ids=shaped_result.metadata.route_ids,
        ),
    )
    rejected = build_empires_starter_document(committed, stale_copy, ROAD_TEST_EXPORT_PROFILE)
    assert not rejected.success
    assert rejected.diagnostics[0].code == "stale_terrain_result"


def test_factory_placement_is_deterministic_and_clear(tmp_path: Path) -> None:
    _shaped_run(tmp_path)
    state = build_candidate_state()
    source_field = HeightField(
        values=base_heightmap_values(129),
        world_width_hu=4096.0,
        world_height_hu=4096.0,
        grid_width=129,
        grid_height=129,
    )
    base_terrain = generate_terrain(state, heightmap=source_field, sampling=GridSampling(129, 129))
    shaped_result, _ = shape_road(state, base_terrain)
    committed = ReplaceTerrain(shaped_result).apply(state)
    starter = build_empires_starter_document(committed, shaped_result, ROAD_TEST_EXPORT_PROFILE)
    first = place_factories(shaped_result.heightfield, starter.placements, ROAD_TEST_EXPORT_PROFILE)
    second = place_factories(shaped_result.heightfield, starter.placements, ROAD_TEST_EXPORT_PROFILE)
    assert first == second
    assert set(first) == {"be", "nf"}
    route = next(item for item in committed.routes if item.route_id == "road-main")
    xs, ys = _route_points(route)
    for key, (x, y, z) in first.items():
        assert -2048.0 + 256.0 <= x <= 2048.0 - 256.0
        assert -2048.0 + 256.0 <= y <= 2048.0 - 256.0
        distance = min(
            math.hypot(x - float(px), y - float(py)) for px, py in zip(xs.tolist(), ys.tolist())
        )
        assert distance >= FACTORY_MIN_ROUTE_DISTANCE_HU
        assert abs(shaped_result.heightfield.sample_world(x, y) - z) < 1e-9


def test_regional_fidelity_holds_for_candidate(tmp_path: Path) -> None:
    report = _shaped_run(tmp_path)
    fidelity = report["fidelity"]
    assert set(fidelity) == {"core", "shoulder", "outside"}
    assert fidelity["core"]["points"] > 500
    assert fidelity["core"]["mean_abs_dev_hu"] < 2.0
    assert fidelity["core"]["max_abs_dev_hu"] < 20.0
    assert fidelity["shoulder"]["mean_abs_dev_hu"] < 8.0
    # The road must not hide behind a quiet environment average.
    assert fidelity["outside"]["mean_abs_dev_hu"] <= fidelity["core"]["mean_abs_dev_hu"] + 1.0


def test_candidate_generation_is_deterministic(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    generate(first, compile_vbsp=False, deploy=False)
    generate(second, compile_vbsp=False, deploy=False)
    for name in (f"{MAP_NAME}.vmf", f"{MAP_NAME}_compile_wrapper.vmf"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    first_report = json.loads((first / "candidate_report.json").read_text(encoding="utf-8"))
    second_report = json.loads((second / "candidate_report.json").read_text(encoding="utf-8"))
    assert first_report["road"] == second_report["road"]
    assert first_report["fidelity"] == second_report["fidelity"]
    assert first_report["placements"] == second_report["placements"]


def test_factory_entities_continue_deterministic_ids() -> None:
    state = build_candidate_state()
    source_field = HeightField(
        values=base_heightmap_values(129),
        world_width_hu=4096.0,
        world_height_hu=4096.0,
        grid_width=129,
        grid_height=129,
    )
    base_terrain = generate_terrain(state, heightmap=source_field, sampling=GridSampling(129, 129))
    shaped_result, _ = shape_road(state, base_terrain)
    committed = ReplaceTerrain(shaped_result).apply(state)
    starter = build_empires_starter_document(committed, shaped_result, ROAD_TEST_EXPORT_PROFILE)
    document = starter.require_document()
    factories = place_factories(shaped_result.heightfield, starter.placements, ROAD_TEST_EXPORT_PROFILE)
    yaw = {"be": 0.0, "nf": 180.0}
    extended = append_factories(document, shaped_result.heightfield, factories, yaw)
    assert len(extended.entities) == len(document.entities) + 2
    assert [entity.entity_id for entity in document.entities] == [
        entity.entity_id for entity in extended.entities[: len(document.entities)]
    ]
    assert extended.entities[-2].entity_id + 1 == extended.entities[-1].entity_id
