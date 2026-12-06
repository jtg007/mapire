"""Tests for the Wave-1 Phase 1.0 schema contract (export Z-offset, VIS blockers, map config, cubemaps)."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from core import (
    DEFAULT_EXPORT_Z_OFFSET_HU,
    EXPORT_Z_OFFSET_RANGE_HU,
    MAX_MAP_CONFIG_CHARS,
    ProjectState,
    SerializationError,
    SetAutoCubemaps,
    SetExportGeometrySettings,
    SetExportZOffset,
    SetMapConfig,
    SetTerrainVisBlockers,
    StateValidationError,
    deserialize_project,
    generate_terrain,
    generation_inputs,
    project_from_dict,
    project_to_dict,
    serialize_project,
)
from tests.fixtures.project import phase1_project


def test_phase10_defaults_and_backward_compatible_omission() -> None:
    state = phase1_project()
    assert state.export_z_offset_hu == DEFAULT_EXPORT_Z_OFFSET_HU == 1024.0
    assert state.enable_terrain_vis_blockers is False
    assert state.map_config_text == ""
    assert state.auto_cubemaps_enabled is True

    payload = project_to_dict(state)
    assert "export_z_offset_hu" not in payload
    assert "enable_terrain_vis_blockers" not in payload
    assert "map_config_text" not in payload
    assert "auto_cubemaps_enabled" not in payload

    # Loading a legacy payload missing all four fields restores defaults cleanly.
    restored = project_from_dict(payload)
    assert restored == state


def test_phase10_roundtrip_with_non_default_values() -> None:
    state = phase1_project()
    updated = replace(
        state,
        export_z_offset_hu=0.0,
        enable_terrain_vis_blockers=True,
        map_config_text="ef_baseswap 0\nemp_sv_refinery_multiplier 1.5\n",
        auto_cubemaps_enabled=False,
    )
    payload = project_to_dict(updated)
    assert payload["export_z_offset_hu"] == 0.0
    assert payload["enable_terrain_vis_blockers"] is True
    assert payload["map_config_text"] == "ef_baseswap 0\nemp_sv_refinery_multiplier 1.5\n"
    assert payload["auto_cubemaps_enabled"] is False

    restored = deserialize_project(serialize_project(updated))
    assert restored == updated


def test_phase10_commands_do_not_invalidate_terrain_result() -> None:
    base = phase1_project()
    terrain = generate_terrain(base, grid_width=17, grid_height=17)
    committed = replace(base, terrain_result=terrain)
    inputs_before = generation_inputs(committed)

    s1 = SetExportZOffset(2048.0).apply(committed)
    assert s1.export_z_offset_hu == 2048.0
    assert s1.terrain_result == terrain
    assert generation_inputs(s1) == inputs_before

    s2 = SetTerrainVisBlockers(True).apply(s1)
    assert s2.enable_terrain_vis_blockers is True
    assert s2.terrain_result == terrain

    s3 = SetMapConfig("ef_baseswap 1\r\nemp_sv_vote_commander_time 60\r\n").apply(s2)
    assert s3.map_config_text == "ef_baseswap 1\nemp_sv_vote_commander_time 60\n"
    assert s3.terrain_result == terrain

    s4 = SetAutoCubemaps(False).apply(s3)
    assert s4.auto_cubemaps_enabled is False
    assert s4.terrain_result == terrain

    # Extended SetExportGeometrySettings preserves backward compatibility and supports new optional fields.
    s5 = SetExportGeometrySettings(2, 1024.0, 16.0).apply(s4)
    assert s5.export_z_offset_hu == 2048.0
    assert s5.enable_terrain_vis_blockers is True
    s6 = SetExportGeometrySettings(3, 1536.0, 32.0, export_z_offset_hu=-512.0, enable_terrain_vis_blockers=False).apply(s5)
    assert s6.export_z_offset_hu == -512.0
    assert s6.enable_terrain_vis_blockers is False
    assert s6.terrain_result == terrain


@pytest.mark.parametrize(
    "bad_offset",
    [EXPORT_Z_OFFSET_RANGE_HU[0] - 1.0, EXPORT_Z_OFFSET_RANGE_HU[1] + 1.0, float("nan"), float("inf"), True],
)
def test_phase10_rejects_invalid_export_z_offset(bad_offset: object) -> None:
    state = phase1_project()
    with pytest.raises(StateValidationError):
        SetExportZOffset(bad_offset).apply(state)  # type: ignore[arg-type]


def test_phase10_rejects_invalid_types_and_bounds() -> None:
    state = phase1_project()
    with pytest.raises(StateValidationError):
        SetTerrainVisBlockers("yes").apply(state)  # type: ignore[arg-type]
    with pytest.raises(StateValidationError):
        SetAutoCubemaps(1).apply(state)  # type: ignore[arg-type]
    with pytest.raises(StateValidationError):
        SetMapConfig(123).apply(state)  # type: ignore[arg-type]
    with pytest.raises(StateValidationError):
        SetMapConfig("bad\0nul").apply(state)
    with pytest.raises(StateValidationError):
        SetMapConfig("x" * (MAX_MAP_CONFIG_CHARS + 1)).apply(state)

    payload = project_to_dict(state)
    payload["export_z_offset_hu"] = 99999.0
    with pytest.raises(SerializationError) as err:
        deserialize_project(json.dumps(payload))
    assert err.value.code == "invalid_project_state"
