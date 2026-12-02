"""Small, explicit Phase-7 core/source fixtures."""

from __future__ import annotations

import numpy as np

from core import Base, Faction, HeightField, ProjectState, TerrainSettings, TerrainStyle
from source import SourceExportSettings


TEST_MATERIAL = "DEV/DEV_MEASUREWALL01A"


def phase7_state(*, width: float = 1200.0, height: float = 800.0) -> ProjectState:
    return ProjectState(
        map_name="phase7_fixture",
        map_width_hu=width,
        map_height_hu=height,
        seed=7,
        be_base=Base(Faction.BE, -width / 4.0, -height / 4.0),
        nf_base=Base(Faction.NF, width / 4.0, height / 4.0),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
    )


def phase7_settings(*, power: int = 2, tiles_x: int = 1, tiles_y: int = 1) -> SourceExportSettings:
    return SourceExportSettings(
        power=power,
        tiles_x=tiles_x,
        tiles_y=tiles_y,
        base_brush_depth_hu=64.0,
        material=TEST_MATERIAL,
    )


def field_from_function(
    *,
    width: float = 1200.0,
    height: float = 800.0,
    grid_width: int = 7,
    grid_height: int = 5,
    function=None,
) -> HeightField:
    function = function or (lambda x, y: 100.0 + 0.2 * x + 0.5 * y)
    xs = np.linspace(-width / 2.0, width / 2.0, grid_width)
    ys = np.linspace(-height / 2.0, height / 2.0, grid_height)
    values = np.array([[function(float(x), float(y)) for x in xs] for y in ys], dtype=np.float64)
    return HeightField(values, width, height)
