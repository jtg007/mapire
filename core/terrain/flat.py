"""Flat terrain style."""

from __future__ import annotations

import numpy as np

from ..terrain_settings import TerrainSettings
from .heightfield import GridSampling


def generate_flat(settings: TerrainSettings, sampling: GridSampling) -> np.ndarray:
    """Return a constant absolute Z plane at ``terrain_height_hu``."""

    return np.full(
        (sampling.grid_height, sampling.grid_width),
        float(settings.terrain_height_hu),
        dtype=np.float64,
    )
