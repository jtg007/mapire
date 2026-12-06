"""Extra layout resources: full export, strict caps, unchanged defaults."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from core import Base, Faction, HeightField, ProjectState, Resource, TerrainMetadata, TerrainResult, TerrainSettings, TerrainStyle
from source import (
    DEFAULT_EMPIRES_STARTER_PROFILE,
    EmpiresStarterProfile,
    build_empires_starter_document,
)


def _six_resource_state() -> tuple[ProjectState, TerrainResult]:
    state = ProjectState(
        map_name="resource_fixture",
        map_width_hu=8192,
        map_height_hu=8192,
        seed=2026,
        be_base=Base(Faction.BE, -3000, 0),
        nf_base=Base(Faction.NF, 3000, 0),
        resources=(
            Resource("res-w1", -2200, 800),
            Resource("res-w2", -2100, -750),
            Resource("res-e1", 2200, 800),
            Resource("res-e2", 2100, -750),
            Resource("res-c1", -200, 1200),
            Resource("res-c2", 200, -1200),
        ),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
    )
    heights = np.zeros((9, 9), dtype=np.float64)
    field = HeightField(heights, 8192, 8192)
    terrain = TerrainResult(field, TerrainStyle.FLAT, TerrainMetadata(0.0, 0.0))
    return replace(state, terrain_result=terrain), terrain


def test_default_profile_exports_every_layout_resource() -> None:
    state, terrain = _six_resource_state()
    result = build_empires_starter_document(state, terrain, DEFAULT_EMPIRES_STARTER_PROFILE)
    assert result.success
    # 2 dedicated main-base starter nodes + 6 buildable layout resources = 8 total.
    assert dict(result.entity_inventory)["emp_resource_point"] == 8
    assert len(result.extra_resources) == 6
    assert not any("omitted" in warning for warning in result.warnings)


def test_default_profile_exports_equidistant_resource_as_neutral() -> None:
    state, terrain = _six_resource_state()
    tied = replace(state, resources=(*state.resources, Resource("res-tie", 0, 2000)))
    result = build_empires_starter_document(tied, terrain, DEFAULT_EMPIRES_STARTER_PROFILE)
    assert result.success
    assert dict(result.entity_inventory)["emp_resource_point"] == 9
    neutral = [extra for extra in result.extra_resources if extra.faction is None]
    assert [(extra.resource_id, extra.resource_targetname) for extra in neutral] == [
        ("res-tie", "tg_mid_resource_01")
    ]


def test_legacy_single_resource_profile_keeps_two_resources_and_warns() -> None:
    state, terrain = _six_resource_state()
    result = build_empires_starter_document(state, terrain, EmpiresStarterProfile(max_resource_points_per_faction=1))
    assert result.success
    inventory = dict(result.entity_inventory)
    assert inventory["emp_resource_point"] == 2
    assert result.extra_resources == ()
    assert any("6 additional layout resource(s) were omitted" in warning for warning in result.warnings)


def test_full_profile_exports_all_six_resources() -> None:
    state, terrain = _six_resource_state()
    profile = EmpiresStarterProfile(max_resource_points_per_faction=4)
    result = build_empires_starter_document(state, terrain, profile)
    assert result.success
    inventory = dict(result.entity_inventory)
    assert inventory["emp_resource_point"] == 8
    assert inventory["emp_resource_point_prop"] == 8
    assert len(result.resource_links) == 2
    assert len(result.extra_resources) == 6
    assert not any("omitted" in warning for warning in result.warnings)
    targetnames = [entity for entity in result.document.entities if entity.classname == "emp_resource_point"]
    names = sorted(
        next(value for key, value in entity.properties if key == "targetname") for entity in targetnames
    )
    assert names == [
        "tg_be_resource_01",
        "tg_be_resource_02",
        "tg_be_resource_03",
        "tg_be_resource_04",
        "tg_nf_resource_01",
        "tg_nf_resource_02",
        "tg_nf_resource_03",
        "tg_nf_resource_04",
    ]
    # Extra points sit on the committed terrain shifted by export_z_offset_hu.
    for extra in result.extra_resources:
        assert extra.resource_origin[2] == pytest.approx(float(state.export_z_offset_hu))


def test_extra_resource_entities_follow_deterministic_ids() -> None:
    state, terrain = _six_resource_state()
    profile = EmpiresStarterProfile(max_resource_points_per_faction=4)
    first = build_empires_starter_document(state, terrain, profile)
    second = build_empires_starter_document(state, terrain, profile)
    assert first.success and second.success
    assert [entity.entity_id for entity in first.document.entities] == [
        entity.entity_id for entity in second.document.entities
    ]
    assert [entity.classname for entity in first.document.entities] == [
        entity.classname for entity in second.document.entities
    ]


def test_over_cap_layout_fails_loudly() -> None:
    state, terrain = _six_resource_state()
    profile = EmpiresStarterProfile(max_resource_points_per_faction=3)
    result = build_empires_starter_document(state, terrain, profile)
    assert not result.success
    assert result.diagnostics[0].code == "too_many_resources"


def test_equidistant_extra_resource_fails_loudly() -> None:
    state, terrain = _six_resource_state()
    tied = replace(
        state,
        resources=(*state.resources, Resource("res-tie", 0, 2000)),
    )
    profile = EmpiresStarterProfile(max_resource_points_per_faction=5)
    result = build_empires_starter_document(tied, terrain, profile)
    assert not result.success
    assert result.diagnostics[0].code == "ambiguous_extra_resource_assignment"


def test_profile_rejects_non_positive_resource_limit() -> None:
    with pytest.raises(ValueError):
        EmpiresStarterProfile(max_resource_points_per_faction=0)
