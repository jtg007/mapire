"""Deterministic natural hills style."""

from __future__ import annotations

import numpy as np

from ..terrain_settings import TerrainSettings
from .heightfield import GridSampling
from .noise import normalized_terrain_noise


def generate_hills(settings: TerrainSettings, seed: int, sampling: GridSampling) -> np.ndarray:
    """Generate continuous seeded relief with an absolute HU amplitude."""

    normalized = normalized_terrain_noise(
        seed,
        sampling.grid_width,
        sampling.grid_height,
        settings.variation,
    )
    return normalized * float(settings.terrain_height_hu)
