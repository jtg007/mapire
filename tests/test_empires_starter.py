"""PHA-D2: deterministic Empires starter-candidate export contract."""

from __future__ import annotations

from dataclasses import replace
import math
from collections import Counter

import numpy as np
import pytest

from core import Base, Faction, HeightField, ProjectState, Resource, TerrainMetadata, TerrainResult, TerrainSettings, TerrainStyle
from core.terrain.skybox_ring import DEFAULT_RING_WIDTHS_HU
from source import (
    DEFAULT_EMPIRES_STARTER_PROFILE,
    EmpiresStarterProfile,
    build_empires_starter_document,
    export_empires_starter_text,
)
from source.empires_starter import VEHICLE_FACTORY_CLASSNAMES
from source.smoke import add_smoke_enclosure
from source.vmf_import import parse_vmf_text
from source.vmf import VMFDocument, VMFEntity, VersionInfo, VMFWriter, World


def _fixture_state(*, values: np.ndarray | None = None) -> tuple[ProjectState, TerrainResult]:
    state = ProjectState(
        map_name="starter_fixture",
        map_width_hu=4096,
        map_height_hu=4096,
        seed=2026,
        be_base=Base(Faction.BE, -1200, 0),
        nf_base=Base(Faction.NF, 1200, 0),
        resources=(
            Resource("resource-west", -600, -600),
            Resource("resource-east", 600, 600),
        ),
        terrain_settings=TerrainSettings(style=TerrainStyle.HILLS),
    )
    heights = np.zeros((9, 9), dtype=np.float64) if values is None else values
    field = HeightField(heights, 4096, 4096)
    terrain = TerrainResult(
        field,
        TerrainStyle.HILLS,
        TerrainMetadata(float(heights.min()), float(heights.max())),
    )
    return replace(state, terrain_result=terrain), terrain


def _entities(result):
    assert result.success
    return result.document.entities


def test_starter_001_is_deterministic_and_retains_terrain_geometry() -> None:
    state, terrain = _fixture_state()
    first = build_empires_starter_document(state, terrain)
    second = build_empires_starter_document(state, terrain)

    assert first.success and second.success
    assert export_empires_starter_text(state, terrain) == export_empires_starter_text(state, terrain)
    terrain_solids = [
        solid for solid in first.document.world.solids
        if solid.visgroup_id == 1 and solid.sides[0].displacement is not None
    ]
    assert len(terrain_solids) == 16
    assert first.document.world.solids[0].sides[0].displacement.distances[0][0] == 0.0
    assert [entity.entity_id for entity in first.document.entities] == list(
        range(terrain_solids[-1].sides[-1].vmf_id + 1, terrain_solids[-1].sides[-1].vmf_id + 1 + len(first.document.entities))
    )


def test_starter_002_inventory_has_verified_foundation_and_no_generic_team_key() -> None:
    state, terrain = _fixture_state()
    state = replace(state, resources=(*state.resources, Resource("resource-extra", 0, 1000)))
    result = build_empires_starter_document(state, terrain)
    counts = Counter(entity.classname for entity in _entities(result))

    assert counts["emp_info_params"] == 1
    assert counts["emp_imp_commander"] == counts["emp_nf_commander"] == 1
    assert counts["emp_building_imp_barracks"] == counts["emp_building_nf_barracks"] == 1
    assert counts["emp_building_imp_refinery"] == counts["emp_building_nf_refinery"] == 1
    # 2 dedicated main-base starter nodes under the pre-built refineries + 3 buildable layout resources.
    assert counts["emp_resource_point"] == counts["emp_resource_point_prop"] == 5
    assert counts["emp_info_map_overview"] == counts["light_environment"] == 1
    assert counts["emp_info_player_imp"] == counts["emp_info_player_nf"] == 0
    assert DEFAULT_EMPIRES_STARTER_PROFILE.spawn_count_per_faction == 0
    assert all(dict(entity.properties).get("team") is None for entity in _entities(result))
    assert dict(result.document.world.properties)["skyname"] == DEFAULT_EMPIRES_STARTER_PROFILE.skyname
    assert not any("additional layout resource" in warning for warning in result.warnings)


def test_starter_003_spawns_are_explicitly_enabled_and_refinery_targets_resolve_once() -> None:
    state, terrain = _fixture_state()
    result = build_empires_starter_document(state, terrain, EmpiresStarterProfile(spawn_count_per_faction=4))
    entities = _entities(result)
    by_name = {dict(entity.properties).get("targetname"): entity for entity in entities if dict(entity.properties).get("targetname")}

    for entity in entities:
        if entity.classname in {"emp_info_player_imp", "emp_info_player_nf"}:
            assert dict(entity.properties)["spawnEnabled"] == "1"
    for entity in entities:
        if entity.classname.endswith("_refinery"):
            props = dict(entity.properties)
            assert props["startBuilt"] == "1"
            assert props["target"] in by_name
            node = by_name[props["target"]]
            assert node.classname == "emp_resource_point"
            # Pre-built starter refinery sits directly on its own main-base resource node.
            assert dict(node.properties)["origin"] == props["origin"]
            # Base resource prop starts hidden under the pre-built refinery and reappears via OnEnable if destroyed.
            prop = by_name[f"{props['target']}_prop"]
            assert prop.classname == "emp_resource_point_prop"
            assert dict(prop.properties)["Enabled"] == "0"
        if entity.classname == "emp_resource_point":
            tname = dict(entity.properties)["targetname"]
            prop_name = f"{tname}_prop"
            assert prop_name in by_name
            assert ("OnDisable", f"{prop_name},InputDisable,,0,-1") in entity.connections
            assert ("OnEnable", f"{prop_name},InputEnable,,0,-1") in entity.connections


def test_starter_004_requires_committed_current_terrain_and_bases() -> None:
    state, terrain = _fixture_state()
    assert build_empires_starter_document(replace(state, terrain_result=None), terrain).diagnostics[0].code == "missing_committed_terrain"
    assert build_empires_starter_document(replace(state, be_base=None), terrain).diagnostics[0].code == "missing_faction_base"
    # Even with 0 extra layout resources, each faction still gets its main-base refinery + resource node.
    zero_layout = build_empires_starter_document(replace(state, resources=()), terrain)
    assert zero_layout.success
    assert dict(zero_layout.entity_inventory)["emp_resource_point"] == 2
    other_state, other_terrain = _fixture_state()
    assert build_empires_starter_document(state, other_terrain).diagnostics[0].code == "stale_terrain_result"


def test_starter_005_exports_equidistant_layout_resources_as_neutral_without_ambiguity() -> None:
    state, terrain = _fixture_state()
    state = replace(
        state,
        resources=(Resource("resource-north", 0, 500), Resource("resource-south", 0, -500)),
    )
    result = build_empires_starter_document(state, terrain)
    assert result.success
    assert [extra.resource_targetname for extra in result.extra_resources] == [
        "tg_mid_resource_01",
        "tg_mid_resource_02",
    ]
    # Buildable field resource props start Enabled=1 and hide via OnDisable when a refinery is placed.
    by_name = {dict(e.properties).get("targetname"): e for e in _entities(result)}
    assert dict(by_name["tg_mid_resource_01_prop"].properties)["Enabled"] == "1"


def test_starter_006_rejects_steep_build_patch_and_base_overlap() -> None:
    steep = np.tile(np.linspace(0.0, 2000.0, 9), (9, 1))
    state, terrain = _fixture_state(values=steep)
    result = build_empires_starter_document(state, terrain)
    assert not result.success
    assert result.diagnostics[0].code == "no_valid_build_patch"

    overlapping = replace(state, be_base=Base(Faction.BE, -400, 0), nf_base=Base(Faction.NF, 400, 0))
    flat_state, flat_terrain = _fixture_state()
    overlapping = replace(overlapping, terrain_result=flat_terrain)
    assert build_empires_starter_document(overlapping, flat_terrain).diagnostics[0].code == "base_overlap"


def test_starter_007_smoke_enclosure_preserves_entities_and_sky() -> None:
    state, terrain = _fixture_state()
    result = build_empires_starter_document(state, terrain, include_world_hull=False)
    wrapped = add_smoke_enclosure(result.document, terrain.heightfield)

    assert wrapped.entities == result.document.entities
    assert wrapped.world.properties == result.document.world.properties


def test_starter_008_serialized_candidate_is_parseable_as_top_level_entity_blocks() -> None:
    state, terrain = _fixture_state()
    parsed = parse_vmf_text(export_empires_starter_text(state, terrain))
    assert sum(block.name == "world" for block in parsed.blocks) == 1
    # 24 base foundation/environment entities + 6 auto-placed env_cubemap probes.
    assert sum(block.name == "entity" for block in parsed.blocks) == 30
    no_cubes = parse_vmf_text(export_empires_starter_text(replace(state, auto_cubemaps_enabled=False), terrain))
    assert sum(block.name == "entity" for block in no_cubes.blocks) == 24


def test_starter_009_profile_can_change_spawn_count_without_generic_team_numbers() -> None:
    state, terrain = _fixture_state()
    profile = EmpiresStarterProfile(spawn_count_per_faction=2)
    result = build_empires_starter_document(state, terrain, profile)
    assert result.success
    assert Counter(entity.classname for entity in _entities(result))["emp_info_player_imp"] == 2


def test_starter_010_zero_spawn_profile_keeps_barracks_and_emits_no_explicit_spawns() -> None:
    state, terrain = _fixture_state()
    profile = EmpiresStarterProfile(spawn_count_per_faction=0)
    result = build_empires_starter_document(state, terrain, profile)
    counts = Counter(entity.classname for entity in _entities(result))

    assert result.success
    assert counts["emp_building_imp_barracks"] == counts["emp_building_nf_barracks"] == 1
    assert counts["emp_info_player_imp"] == counts["emp_info_player_nf"] == 0


def test_starter_011_profile_rejects_spawn_counts_without_local_evidence() -> None:
    with pytest.raises(ValueError, match="four-spawn"):
        EmpiresStarterProfile(spawn_count_per_faction=5)


def test_starter_012_entity_values_are_escaped_without_raw_vmf_injection() -> None:
    document = VMFDocument(
        VersionInfo(),
        World(vmf_id=1, solids=()),
        (VMFEntity(2, "test_point", (("targetname", 'safe\\"value'),)),),
    )
    text = VMFWriter().to_text(document)
    assert '\\"' in text


# --- D-100: building layout, forward lane, and pre-built vehicle factory -----

CORRIDOR_HALF_WIDTH_HU = 768.0


def _corridor_state() -> tuple[ProjectState, TerrainResult]:
    """8192 HU map: flat 1536 HU corridor (|y| <= 768), steep walls beyond.

    Bases sit inside the corridor on the x axis, so the forward lane runs
    along the corridor.  Behind each base there is room for a factory.
    """

    size = 8192.0
    nodes = 33  # 256 HU node spacing
    heights = np.zeros((nodes, nodes), dtype=np.float64)
    for row in range(nodes):
        world_y = -size / 2.0 + row * (size / (nodes - 1))
        if abs(world_y) > CORRIDOR_HALF_WIDTH_HU:
            heights[row, :] = 1000.0
    state = ProjectState(
        map_name="corridor_fixture",
        map_width_hu=8192,
        map_height_hu=8192,
        seed=2026,
        be_base=Base(Faction.BE, -2000, 0),
        nf_base=Base(Faction.NF, 2000, 0),
        resources=(Resource("res-be", -1000, 1400), Resource("res-nf", 1000, -1400)),
        terrain_settings=TerrainSettings(style=TerrainStyle.HILLS),
    )
    field = HeightField(heights, 8192, 8192)
    terrain = TerrainResult(field, TerrainStyle.HILLS, TerrainMetadata(0.0, 1000.0))
    return replace(state, terrain_result=terrain), terrain


def _axis_hits_envelope(
    first_origin: tuple[float, float, float],
    second_origin: tuple[float, float, float],
    center: tuple[float, float, float],
    half_extent: float,
    lane_half_width: float,
) -> bool:
    """Independent check on the axis-aligned fixture: does the square envelope
    intersect the strip of half width ``lane_half_width`` between two bases
    (both on y = const, so the strip is horizontal)?"""

    low_x, high_x = sorted((first_origin[0], second_origin[0]))
    if center[0] + half_extent <= low_x or center[0] - half_extent >= high_x:
        return False
    lateral_gap = max(0.0, abs(center[1] - first_origin[1]) - half_extent)
    return lateral_gap < lane_half_width


def _largest_free_gap_at_column(
    placement,
    envelope: float,
    commander_envelope: float,
    corridor_half: float,
) -> float:
    """Widest free lateral gap inside the corridor at the commander's x column.

    Blockers are every envelope whose x span covers that column (the commander
    itself included).  A value below the lane width means the buildings wall
    off the corridor at the base.
    """

    column_x = placement.commander_origin[0]
    blockers = [(placement.commander_origin[1], commander_envelope)]
    for origin in (placement.barracks_origin, placement.refinery_origin):
        if abs(origin[0] - column_x) < envelope + commander_envelope:
            blockers.append((origin[1], envelope))
    intervals = sorted(
        (max(-corridor_half, y - half), min(corridor_half, y + half)) for y, half in blockers
    )
    gap = 0.0
    cursor = -corridor_half
    for low, high in intervals:
        if low > cursor:
            gap = max(gap, low - cursor)
        cursor = max(cursor, high)
    return max(gap, corridor_half - cursor)


def test_starter_013_behind_layout_keeps_forward_lane_clear_in_narrow_corridor() -> None:
    state, terrain = _corridor_state()
    profile = EmpiresStarterProfile()
    result = build_empires_starter_document(state, terrain, profile)
    assert result.success, [item.message for item in result.diagnostics]
    assert profile.building_layout == "behind"

    envelope = profile.building_half_extent_hu + profile.placement_clearance_hu
    be, nf = result.placements
    for own, enemy in ((be, nf), (nf, be)):
        for building in (own.barracks_origin, own.refinery_origin):
            assert not _axis_hits_envelope(
                own.commander_origin,
                enemy.commander_origin,
                building,
                envelope,
                profile.forward_lane_half_width_hu,
            )
    # Passing the base column inside the corridor must stay possible.
    for placement in (be, nf):
        gap = _largest_free_gap_at_column(
            placement,
            envelope,
            profile.commander_half_extent_hu + profile.placement_clearance_hu,
            CORRIDOR_HALF_WIDTH_HU,
        )
        assert gap >= 2.0 * profile.forward_lane_half_width_hu
    # Lane full width is at least twice the building envelope half width.
    assert 2.0 * profile.forward_lane_half_width_hu >= 2.0 * envelope
    # Behind layout: buildings lie on the far side of the commander, away from the enemy.
    assert be.barracks_origin[0] < be.commander_origin[0] and be.refinery_origin[0] < be.commander_origin[0]
    assert nf.barracks_origin[0] > nf.commander_origin[0] and nf.refinery_origin[0] > nf.commander_origin[0]


def test_starter_014_across_layout_reproduces_legacy_coordinates() -> None:
    state, terrain = _fixture_state()
    profile = replace(EmpiresStarterProfile(), building_layout="across")
    result = build_empires_starter_document(state, terrain, profile)
    assert result.success
    be, nf = result.placements
    # Legacy formula: barracks at +building_spacing along right, refinery at -spacing.
    assert be.commander_origin[:2] == pytest.approx((-1200.0, 0.0))
    assert be.barracks_origin[:2] == pytest.approx((-1200.0, 512.0))
    assert be.refinery_origin[:2] == pytest.approx((-1200.0, -512.0))
    assert nf.commander_origin[:2] == pytest.approx((1200.0, 0.0))
    assert nf.barracks_origin[:2] == pytest.approx((1200.0, -512.0))
    assert nf.refinery_origin[:2] == pytest.approx((1200.0, 512.0))


def test_starter_014b_default_behind_layout_coordinates_on_flat_fixture() -> None:
    state, terrain = _fixture_state()
    result = build_empires_starter_document(state, terrain)
    assert result.success
    be, nf = result.placements
    assert be.barracks_origin[:2] == pytest.approx((-1712.0, 512.0))
    assert be.refinery_origin[:2] == pytest.approx((-1712.0, -512.0))
    assert nf.barracks_origin[:2] == pytest.approx((1712.0, -512.0))
    assert nf.refinery_origin[:2] == pytest.approx((1712.0, 512.0))


def test_starter_015_vehicle_factory_per_faction_uses_evidenced_classname_and_distance() -> None:
    state, terrain = _corridor_state()
    profile = EmpiresStarterProfile(export_vehicle_factory=True)
    result = build_empires_starter_document(state, terrain, profile)
    assert result.success, [item.message for item in result.diagnostics]
    assert VEHICLE_FACTORY_CLASSNAMES == {
        Faction.BE: "emp_building_imp_vehiclefactory",
        Faction.NF: "emp_building_nf_vehiclefactory",
    }
    counts = Counter(entity.classname for entity in _entities(result))
    assert counts["emp_building_imp_vehiclefactory"] == counts["emp_building_nf_vehiclefactory"] == 1
    assert not any("vehicle_factory_skipped" in warning for warning in result.warnings)

    factory_envelope = profile.factory_half_extent_hu + profile.placement_clearance_hu
    other_envelopes = []
    for placement in result.placements:
        for origin in (placement.commander_origin, placement.barracks_origin, placement.refinery_origin):
            half = profile.commander_half_extent_hu if origin is placement.commander_origin else profile.building_half_extent_hu
            other_envelopes.append((origin, half + profile.placement_clearance_hu))

    for placement in result.placements:
        factory = placement.vehicle_factory_origin
        assert factory is not None
        assert math.dist(factory[:2], placement.commander_origin[:2]) >= profile.factory_min_commander_distance_hu
        # Behind the base: on the far side from the enemy.
        enemy = next(item for item in result.placements if item is not placement)
        assert (factory[0] - placement.commander_origin[0]) * (enemy.commander_origin[0] - placement.commander_origin[0]) < 0
        # Not overlapping any other building envelope.
        for origin, half in other_envelopes:
            assert not (
                abs(factory[0] - origin[0]) < factory_envelope + half
                and abs(factory[1] - origin[1]) < factory_envelope + half
            )
        # Not on either forward lane.
        for own, other in ((placement, enemy), (enemy, placement)):
            assert not _axis_hits_envelope(
                own.commander_origin,
                other.commander_origin,
                factory,
                factory_envelope,
                profile.forward_lane_half_width_hu,
            )


def test_starter_016_vehicle_factory_skipped_with_warning_when_no_patch() -> None:
    state, terrain = _corridor_state()
    profile = replace(EmpiresStarterProfile(export_vehicle_factory=True), factory_half_extent_hu=5000.0)
    result = build_empires_starter_document(state, terrain, profile)
    assert result.success
    counts = Counter(entity.classname for entity in _entities(result))
    assert counts["emp_building_imp_vehiclefactory"] == counts["emp_building_nf_vehiclefactory"] == 0
    assert sum("vehicle_factory_skipped" in warning for warning in result.warnings) == 2
    assert all(placement.vehicle_factory_origin is None for placement in result.placements)


def test_starter_016b_vehicle_factory_can_be_disabled_without_warning() -> None:
    state, terrain = _corridor_state()
    result = build_empires_starter_document(state, terrain, replace(EmpiresStarterProfile(), export_vehicle_factory=False))
    assert result.success
    counts = Counter(entity.classname for entity in _entities(result))
    assert counts["emp_building_imp_vehiclefactory"] == counts["emp_building_nf_vehiclefactory"] == 0
    assert not any("vehicle_factory" in warning for warning in result.warnings)


def test_starter_017_layout_profile_rejects_invalid_or_lane_blocking_values() -> None:
    with pytest.raises(ValueError, match="building_layout"):
        EmpiresStarterProfile(building_layout="wall")
    with pytest.raises(ValueError, match="behind_lateral_offset_hu"):
        EmpiresStarterProfile(building_layout="behind", behind_lateral_offset_hu=300.0)
    with pytest.raises(ValueError, match="export_vehicle_factory"):
        EmpiresStarterProfile(export_vehicle_factory=1)  # type: ignore[arg-type]


def test_starter_013b_legacy_across_layout_walls_off_the_corridor_at_the_base() -> None:
    state, terrain = _corridor_state()
    profile = replace(EmpiresStarterProfile(), building_layout="across")
    result = build_empires_starter_document(state, terrain, profile)
    assert result.success
    envelope = profile.building_half_extent_hu + profile.placement_clearance_hu
    commander_envelope = profile.commander_half_extent_hu + profile.placement_clearance_hu
    for placement in result.placements:
        gap = _largest_free_gap_at_column(placement, envelope, commander_envelope, CORRIDOR_HALF_WIDTH_HU)
        assert gap < 2.0 * profile.forward_lane_half_width_hu


def test_starter_018_light_environment_uses_vrad_keys() -> None:
    """Regression: unknown HDR-only keys left the LDR compile without sun (black terrain)."""

    state, terrain = _fixture_state()
    light = next(entity for entity in _entities(build_empires_starter_document(state, terrain)) if entity.classname == "light_environment")
    keys = dict(light.properties)
    assert keys["_light"].split()[3] != "0" and keys["_ambient"]
    assert "brightnessHDR" not in keys and "ambientHDR" not in keys


def test_atmosphere_entities_follow_the_official_map_pattern() -> None:
    """D-114: fog, shadow_control and soundscape exist; fog can be switched off; the sky is a shipped one."""

    state, terrain = _fixture_state()
    entities = {entity.classname: entity for entity in _entities(build_empires_starter_document(state, terrain))}
    fog = dict(entities["env_fog_controller"].properties)
    assert fog["fogenable"] == "1" and fog["spawnflags"] == "1" and fog["fogstart"] == "1200"
    assert int(fog["farz"]) >= 49152
    # Dynamic fog distances stay in playable Empires range (16k-28k HU) while fogmaxdensity caps skybox haze.
    assert 16000.0 <= float(fog["fogend"]) <= 28000.0
    assert {"env_tonemap_controller", "logic_auto", "env_sun"} <= set(entities)
    tonemap_inputs = {str(target).split(",")[1] for _output, target in entities["logic_auto"].connections}
    assert {"SetAutoExposureMin", "SetAutoExposureMax", "SetBloomScale"} <= tonemap_inputs
    no_3d = {
        entity.classname: entity
        for entity in _entities(build_empires_starter_document(state, terrain, EmpiresStarterProfile(enable_3d_skybox=False)))
    }
    no_3d_fog = dict(no_3d["env_fog_controller"].properties)
    assert no_3d_fog["spawnflags"] == "1" and int(no_3d_fog["farz"]) >= 49152 and no_3d_fog["fogend"] == "20000"
    assert float(fog["fogstart"]) < float(fog["fogend"])
    assert {"shadow_control", "env_soundscape"} <= set(entities)
    assert EmpiresStarterProfile().skyname == "sky20"
    off = build_empires_starter_document(state, terrain, EmpiresStarterProfile(fog_enabled=False, soundscape=None))
    assert not {"env_fog_controller", "env_soundscape"} & {entity.classname for entity in _entities(off)}
    with pytest.raises(ValueError):
        EmpiresStarterProfile(fog_start_hu=20000.0)
