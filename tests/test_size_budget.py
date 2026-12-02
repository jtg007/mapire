"""Focused deterministic geometry-budget tests for the V2 Source adapter."""

from __future__ import annotations

from dataclasses import replace

import pytest
import numpy as np

from core import Base, Faction, HeightField, ProjectState, Resource, TerrainMetadata, TerrainResult, TerrainSettings, TerrainStyle
from source import (
    MEDIUM_CLASSIC_PROFILE,
    EmpiresStarterProfile,
    MapSizeBudgetProfile,
    SourceExportError,
    build_empires_starter_document,
    calculate_map_size_budget,
)

from .fixtures.project import phase1_project


def test_medium_classic_budget_matches_v1_geometry_arithmetic() -> None:
    state = replace(phase1_project(), map_width_hu=28672, map_height_hu=20480)

    budget = calculate_map_size_budget(state, MEDIUM_CLASSIC_PROFILE)

    assert (budget.tiles_x, budget.tiles_y) == (28, 20)
    assert (budget.tile_width_hu, budget.tile_height_hu) == (1024.0, 1024.0)
    assert budget.sample_dimension == 5
    assert (budget.vertex_columns, budget.vertex_rows) == (113, 81)
    assert budget.shared_vertex_count == 9153
    assert budget.vertices_per_displacement == 25
    assert budget.displacement_count == 560
    assert budget.displacement_value_count == 14000
    assert budget.expected_solids == 560
    assert budget.terrain_side_count == 3360


def test_budget_is_deterministic_and_does_not_mutate_state() -> None:
    state = replace(phase1_project(), map_width_hu=28672, map_height_hu=20480)
    before = state

    first = calculate_map_size_budget(state, MEDIUM_CLASSIC_PROFILE)
    second = calculate_map_size_budget(state, MEDIUM_CLASSIC_PROFILE)

    assert first == second
    assert state == before


def test_budget_supports_all_existing_writer_powers() -> None:
    state = phase1_project()
    expected_samples = {2: 5, 3: 9, 4: 17}

    for power, sample_dimension in expected_samples.items():
        budget = calculate_map_size_budget(
            state,
            MapSizeBudgetProfile(name=f"power-{power}", power=power),
        )
        assert budget.sample_dimension == sample_dimension
        assert budget.vertices_per_displacement == sample_dimension**2


@pytest.mark.parametrize(
    ("width", "height"),
    ((0, 4096), (-1, 4096), (float("nan"), 4096), (8192, float("inf"))),
)
def test_budget_rejects_invalid_map_dimensions(width: float, height: float) -> None:
    state = replace(phase1_project(), map_width_hu=width, map_height_hu=height)

    with pytest.raises(ValueError):
        calculate_map_size_budget(state)


def test_budget_rejects_unsupported_power_and_invalid_target() -> None:
    state = phase1_project()

    with pytest.raises(SourceExportError, match="unsupported_displacement_power"):
        calculate_map_size_budget(state, MapSizeBudgetProfile(power=5))
    with pytest.raises(SourceExportError, match="invalid_tile_target"):
        calculate_map_size_budget(state, MapSizeBudgetProfile(tile_target_width_hu=0))


def test_starter_export_uses_the_same_budget_tile_counts() -> None:
    width, height = 28672.0, 20480.0
    state = ProjectState(
        map_name="medium_budget_fixture",
        map_width_hu=width,
        map_height_hu=height,
        seed=42,
        be_base=Base(Faction.BE, -10000, 0),
        nf_base=Base(Faction.NF, 10000, 0),
        resources=(
            Resource("be-resource", -7000, 0),
            Resource("nf-resource", 7000, 0),
        ),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
    )
    field = HeightField(np.zeros((5, 5)), width, height)
    terrain = TerrainResult(
        field,
        TerrainStyle.FLAT,
        TerrainMetadata(0.0, 0.0),
    )
    committed = replace(state, terrain_result=terrain)

    result = build_empires_starter_document(committed, terrain, EmpiresStarterProfile())

    assert result.success
    assert result.map_size_budget is not None
    # 5x5 core raster, 2000 HU maximum tile (D-098): 15 x 11 Power-2 tiles
    # already contain every core node, so no rounding is needed.
    assert result.map_size_budget.expected_solids == 165
    terrain_solids = [
        solid for solid in result.document.world.solids
        if solid.visgroup_id == 1 and any(side.displacement for side in solid.sides)
    ]
    assert len(terrain_solids) == result.map_size_budget.expected_solids
