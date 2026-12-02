"""Source adapter integration: absolute fidelity, purity, and no entities."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from core import TerrainMetadata, TerrainResult, serialize_project
from source import SourceExportError, build_vmf_document, export_vmf_text
from source.displacement import sample_heightfield

from .fixtures.source import field_from_function, phase7_settings, phase7_state


def test_export_reconstructs_absolute_heightfield_values_from_vertical_displacement() -> None:
    state = phase7_state()
    field = field_from_function()
    settings = phase7_settings(power=3, tiles_x=2, tiles_y=2)
    document = build_vmf_document(state, field, settings)
    sampled_tiles = sample_heightfield(field, tiles_x=2, tiles_y=2, power=3)

    for solid, sampled_tile in zip(document.world.solids, sampled_tiles, strict=True):
        top_side = solid.sides[0]
        displacement = top_side.displacement
        assert displacement is not None
        assert (displacement.start_position.x, displacement.start_position.y, displacement.start_position.z) == (
            sampled_tile.min_x_hu,
            sampled_tile.min_y_hu,
            0.0,
        )
        reconstructed = np.array(
            [
                [
                    top_side.plane[0].z + normal.z * distance
                    for normal, distance in zip(normal_row, distance_row, strict=True)
                ]
                for normal_row, distance_row in zip(displacement.normals, displacement.distances, strict=True)
            ]
        )
        assert np.array_equal(reconstructed, sampled_tile.absolute_z_hu)


def test_export_accepts_terrain_result_and_is_deterministic_for_all_writer_powers() -> None:
    state = phase7_state()
    field = field_from_function()
    terrain = TerrainResult(
        heightfield=field,
        style=state.terrain_settings.style,
        metadata=TerrainMetadata(min_height_hu=float(field.values.min()), max_height_hu=float(field.values.max())),
    )
    # The normal export requires the committed snapshot.
    state = replace(state, terrain_result=terrain)

    for power in (2, 3, 4):
        settings = phase7_settings(power=power, tiles_x=2, tiles_y=2)
        assert export_vmf_text(state, terrain, settings) == export_vmf_text(state, terrain, settings)


def test_export_does_not_mutate_project_state_or_heightfield() -> None:
    state = phase7_state()
    field = field_from_function()
    state_before = serialize_project(state)
    field_before = field.values.copy()

    export_vmf_text(state, field, phase7_settings(tiles_x=2, tiles_y=2))

    assert serialize_project(state) == state_before
    assert np.array_equal(field.values, field_before)
    assert not field.values.flags.writeable


def test_export_rejects_heightfield_from_a_different_world_extent() -> None:
    with pytest.raises(SourceExportError, match="world_width_mismatch"):
        build_vmf_document(phase7_state(), field_from_function(width=1000.0), phase7_settings())


def test_phase7_world_export_contains_no_entities_or_skybox_system() -> None:
    text = export_vmf_text(phase7_state(), field_from_function(), phase7_settings())

    assert "entity\n" not in text
    assert "skyname" not in text
    assert "worldspawn" in text
