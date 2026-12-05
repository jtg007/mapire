"""Explicitly mapped and orientation-preserving custom heightmaps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..errors import TerrainGenerationError
from ..terrain_settings import TerrainSettings
from .heightfield import GridSampling, HeightField
from .noise import resize_bilinear


def probe_heightmap_dimensions(source: Any) -> tuple[int, int] | None:
    """Return ``(width, height)`` in pixels for an existing image file, or ``None`` if unavailable."""

    if not isinstance(source, (str, Path)):
        return None
    try:
        from PIL import Image

        with Image.open(source) as image:
            width, height = image.size
            if width >= 2 and height >= 2:
                return int(width), int(height)
    except (ImportError, OSError, ValueError, TypeError):
        return None
    return None


def _load_source(source: Any) -> tuple[np.ndarray, bool]:
    if isinstance(source, HeightField):
        return np.asarray(source.values, dtype=np.float64), True
    if isinstance(source, (str, Path)):
        try:
            from PIL import Image

            with Image.open(source) as image:
                if image.mode in ("I", "I;16", "I;16L", "I;16B", "F", "L"):
                    arr = np.asarray(image, dtype=np.float64)
                else:
                    arr = np.asarray(image.convert("F"), dtype=np.float64)
                # Image row 0 is the top edge (North / +Y), whereas HeightField row 0
                # is min_y_hu (South / -Y). Flip vertically so imported images match map orientation.
                return np.flipud(arr).copy(), False
        except ImportError as error:
            raise TerrainGenerationError(
                "heightmap_dependency_missing",
                "Pillow is required to load an image heightmap",
                "custom_heightmap",
            ) from error
        except (OSError, ValueError, TypeError) as error:
            raise TerrainGenerationError("heightmap_load_failed", str(error), "custom_heightmap") from error
    try:
        values = np.asarray(source, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise TerrainGenerationError("heightmap_invalid", "expected a 2-D raster or image path", "custom_heightmap") from error
    return values, False


def generate_custom_heightmap(
    settings: TerrainSettings,
    sampling: GridSampling,
    *,
    source: Any = None,
    min_height_hu: float | None = None,
    max_height_hu: float | None = None,
) -> np.ndarray:
    """Resample a source without flips and map it through an explicit HU range."""

    source = settings.heightmap_path if source is None else source
    if source is None:
        raise TerrainGenerationError("heightmap_missing", "no custom heightmap source was provided", "custom_heightmap")
    values, source_is_absolute = _load_source(source)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 2:
        raise TerrainGenerationError("heightmap_invalid", "heightmap must contain at least 2x2 samples", "custom_heightmap")
    if not np.isfinite(values).all():
        raise TerrainGenerationError("heightmap_invalid", "heightmap must contain only finite samples", "custom_heightmap")

    if source_is_absolute:
        # A HeightField is already the canonical absolute-HU representation;
        # never renormalize it through a second range.
        return resize_bilinear(values, sampling.grid_width, sampling.grid_height)

    minimum = settings.heightmap_min_hu if min_height_hu is None else min_height_hu
    maximum = settings.heightmap_max_hu if max_height_hu is None else max_height_hu
    if minimum is None or maximum is None:
        raise TerrainGenerationError(
            "missing_heightmap_range",
            "custom raster heights require explicit min/max HU settings",
            "custom_heightmap",
        )
    try:
        minimum_float = float(minimum)
        maximum_float = float(maximum)
    except (TypeError, ValueError) as error:
        raise TerrainGenerationError(
            "invalid_heightmap_range",
            "heightmap HU range must be numeric",
            "custom_heightmap",
        ) from error
    if not np.isfinite(minimum_float) or not np.isfinite(maximum_float) or maximum_float < minimum_float:
        raise TerrainGenerationError(
            "invalid_heightmap_range",
            "heightmap HU range must be finite with max >= min",
            "custom_heightmap",
        )
    source_min = float(values.min())
    source_max = float(values.max())
    if source_max == source_min:
        mapped = np.full_like(values, minimum_float)
    else:
        normalized = (values - source_min) / (source_max - source_min)
        mapped = minimum_float + normalized * (maximum_float - minimum_float)

    return resize_bilinear(mapped, sampling.grid_width, sampling.grid_height)
