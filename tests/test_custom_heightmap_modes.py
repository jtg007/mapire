"""Domain tests for Stufe 2: custom heightmap orientation, 16-bit precision, high-res sampling, water level, and archetype blending."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from core import (
    Base,
    EndpointKind,
    Faction,
    Point2D,
    ProjectState,
    Route,
    RouteEndpoint,
    RouteType,
    TerrainSettings,
    TerrainStyle,
    WalkabilityMode,
    deserialize_project,
    generate_terrain,
    serialize_project,
)
from core.terrain.generator import route_resolving_sampling


def _base_state(settings: TerrainSettings, *, routes: tuple[Route, ...] = ()) -> ProjectState:
    return ProjectState(
        map_name="heightmap_test",
        map_width_hu=16384.0,
        map_height_hu=16384.0,
        seed=7,
        be_base=Base(Faction.BE, -4096.0, 0.0),
        nf_base=Base(Faction.NF, 4096.0, 0.0),
        routes=routes,
        terrain_settings=settings,
    )


def test_png_heightmap_preserves_north_up_orientation(tmp_path: Path) -> None:
    # Top row (North, +Y) is bright (255); bottom row (South, -Y) is dark (0).
    arr = np.zeros((128, 128), dtype=np.uint8)
    arr[:64, :] = 255
    hm_path = tmp_path / "north_bright.png"
    Image.fromarray(arr, mode="L").save(hm_path)

    state = _base_state(
        TerrainSettings(
            style=TerrainStyle.CUSTOM_HEIGHTMAP,
            heightmap_path=str(hm_path),
            heightmap_min_hu=0.0,
            heightmap_max_hu=1000.0,
            walkability_mode=WalkabilityMode.AUTO,
        )
    )
    terrain = generate_terrain(state)
    hf = terrain.heightfield
    # North (+Y) must be high, South (-Y) must be low (no Y-axis mirroring!).
    assert hf.sample_world(0.0, 6000.0) > 900.0
    assert hf.sample_world(0.0, -6000.0) < 100.0


def test_16bit_png_preserves_sub_8bit_precision_and_high_resolution(tmp_path: Path) -> None:
    # 512x512 16-bit heightmap with fine smooth ramp (more than 256 unique levels).
    x = np.linspace(0, 65535, 512, dtype=np.uint16)
    arr = np.tile(x[None, :], (512, 1))
    hm_path = tmp_path / "ramp16.png"
    Image.fromarray(arr).save(hm_path)

    state = _base_state(
        TerrainSettings(
            style=TerrainStyle.CUSTOM_HEIGHTMAP,
            heightmap_path=str(hm_path),
            heightmap_min_hu=0.0,
            heightmap_max_hu=1000.0,
            walkability_mode=WalkabilityMode.AUTO,
        )
    )
    sampling = route_resolving_sampling(state)
    # Must NOT downsample to 65x65!
    assert sampling.grid_width == 257 and sampling.grid_height == 257

    terrain = generate_terrain(state)
    # Verify > 250 distinct intermediate values survived (no 8-bit quantization or walkability flattening).
    unique_cols = np.unique(np.round(terrain.heightfield.values[128, :], 2))
    assert len(unique_cols) >= 250


def test_custom_heightmap_supports_explicit_water_level_and_serialization(tmp_path: Path) -> None:
    arr = np.linspace(0, 255, 64, dtype=np.uint8)
    grid = np.tile(arr[:, None], (1, 64))
    hm_path = tmp_path / "water_hm.png"
    Image.fromarray(grid, mode="L").save(hm_path)

    state = _base_state(
        TerrainSettings(
            style=TerrainStyle.CUSTOM_HEIGHTMAP,
            heightmap_path=str(hm_path),
            heightmap_min_hu=-200.0,
            heightmap_max_hu=800.0,
            water_level_hu=50.0,
        )
    )
    assert deserialize_project(serialize_project(state)) == state
    terrain = generate_terrain(state)
    assert terrain.water_level_hu == 50.0


def test_archetype_can_blend_custom_heightmap_with_biome_features(tmp_path: Path) -> None:
    arr = np.full((128, 128), 200, dtype=np.uint8)
    hm_path = tmp_path / "plateau.png"
    Image.fromarray(arr, mode="L").save(hm_path)

    route = Route(
        route_id="r-main",
        route_type=RouteType.MAIN,
        points=(Point2D(-4096.0, 0.0), Point2D(4096.0, 0.0)),
        width_hu=1024.0,
        start_endpoint=RouteEndpoint(EndpointKind.BASE, Faction.BE.value),
        end_endpoint=RouteEndpoint(EndpointKind.BASE, Faction.NF.value),
    )
    state = _base_state(
        TerrainSettings(
            style=TerrainStyle.COAST,
            terrain_height_hu=800.0,
            heightmap_path=str(hm_path),
            heightmap_min_hu=100.0,
            heightmap_max_hu=900.0,
            heightmap_blend=0.5,
            water_level_hu=40.0,
        ),
        routes=(route,),
    )
    assert deserialize_project(serialize_project(state)) == state
    terrain = generate_terrain(state)
    assert terrain.style is TerrainStyle.COAST
    assert terrain.water_level_hu == 40.0
    assert terrain.heightfield.grid_width >= 129
