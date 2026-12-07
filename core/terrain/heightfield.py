"""The absolute World-HU height representation shared by future consumers."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np


@dataclass(frozen=True)
class GridSampling:
    """Independent terrain sampling resolution, unrelated to Source power."""

    grid_width: int = 65
    grid_height: int = 65

    def __post_init__(self) -> None:
        for name, value in (("grid_width", self.grid_width), ("grid_height", self.grid_height)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 2:
                raise ValueError(f"{name} must be an integer >= 2")


@dataclass(frozen=True, eq=False)
class HeightField:
    """A rectangular grid of absolute world-space Z heights in HU.

    ``values[y, x]`` is the height at grid column ``x`` and row ``y``.  The
    grid covers centered map bounds: ``x`` ranges from ``-world_width_hu / 2``
    to ``+world_width_hu / 2`` and ``y`` ranges from ``-world_height_hu / 2``
    to ``+world_height_hu / 2``.  Row/column transforms are continuous and
    use the outer grid samples as the exact world bounds; no normalization to
    0..1 or 0..255 occurs.
    """

    values: np.ndarray
    world_width_hu: float
    world_height_hu: float
    grid_width: int | None = None
    grid_height: int | None = None
    origin_x_hu: float = 0.0
    origin_y_hu: float = 0.0
    unsculpted_values: np.ndarray | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 2:
            raise ValueError("values must be a two-dimensional grid with at least 2x2 samples")
        if not np.isfinite(values).all():
            raise ValueError("values must contain only finite heights")
        if not math.isfinite(float(self.world_width_hu)) or self.world_width_hu <= 0:
            raise ValueError("world_width_hu must be finite and > 0")
        if not math.isfinite(float(self.world_height_hu)) or self.world_height_hu <= 0:
            raise ValueError("world_height_hu must be finite and > 0")
        if not math.isfinite(float(self.origin_x_hu)) or not math.isfinite(float(self.origin_y_hu)):
            raise ValueError("origin coordinates must be finite")
        actual_height, actual_width = values.shape
        if self.grid_width is not None and self.grid_width != actual_width:
            raise ValueError("grid_width does not match values.shape[1]")
        if self.grid_height is not None and self.grid_height != actual_height:
            raise ValueError("grid_height does not match values.shape[0]")
        values = np.array(values, dtype=np.float64, copy=True)
        values.setflags(write=False)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "grid_width", actual_width)
        object.__setattr__(self, "grid_height", actual_height)
        object.__setattr__(self, "origin_x_hu", float(self.origin_x_hu))
        object.__setattr__(self, "origin_y_hu", float(self.origin_y_hu))
        if self.unsculpted_values is not None:
            uv = np.asarray(self.unsculpted_values, dtype=np.float64)
            if uv.shape != (actual_height, actual_width):
                raise ValueError("unsculpted_values shape must match values")
            if not np.isfinite(uv).all():
                raise ValueError("unsculpted_values must contain only finite heights")
            if uv.flags.writeable:
                uv = np.array(uv, dtype=np.float64, copy=True)
                uv.setflags(write=False)
            object.__setattr__(self, "unsculpted_values", uv)

    @property
    def unsculpted_field(self) -> "HeightField":
        """Pre-sculpt heightfield when manual sculpt strokes were applied, else ``self``."""

        if self.unsculpted_values is None:
            return self
        return HeightField(
            values=self.unsculpted_values,
            world_width_hu=self.world_width_hu,
            world_height_hu=self.world_height_hu,
            grid_width=self.grid_width,
            grid_height=self.grid_height,
            origin_x_hu=self.origin_x_hu,
            origin_y_hu=self.origin_y_hu,
        )

    @property
    def min_x_hu(self) -> float:
        return self.origin_x_hu - self.world_width_hu / 2.0

    @property
    def max_x_hu(self) -> float:
        return self.origin_x_hu + self.world_width_hu / 2.0

    @property
    def min_y_hu(self) -> float:
        return self.origin_y_hu - self.world_height_hu / 2.0

    @property
    def max_y_hu(self) -> float:
        return self.origin_y_hu + self.world_height_hu / 2.0

    @property
    def heights(self) -> np.ndarray:
        """Alias emphasizing that values are absolute Z heights in HU."""

        return self.values

    @property
    def height_values(self) -> np.ndarray:
        """Explicit alias used by export/analysis callers."""

        return self.values

    def world_to_grid(self, x: float, y: float) -> tuple[float, float]:
        """Map World-Space HU to continuous ``(grid_x, grid_y)``."""

        if not math.isfinite(float(x)) or not math.isfinite(float(y)):
            raise ValueError("world coordinates must be finite")
        grid_x = (float(x) - self.min_x_hu) / self.world_width_hu * (self.grid_width - 1)
        grid_y = (float(y) - self.min_y_hu) / self.world_height_hu * (self.grid_height - 1)
        return grid_x, grid_y

    def grid_to_world(self, grid_x: float, grid_y: float) -> tuple[float, float]:
        """Map continuous grid coordinates back to World-Space HU."""

        if not math.isfinite(float(grid_x)) or not math.isfinite(float(grid_y)):
            raise ValueError("grid coordinates must be finite")
        x = float(grid_x) / (self.grid_width - 1) * self.world_width_hu + self.min_x_hu
        y = float(grid_y) / (self.grid_height - 1) * self.world_height_hu + self.min_y_hu
        return x, y

    def sample_world(self, x: float, y: float) -> float:
        """Bilinearly sample an absolute HU height inside the map bounds."""

        grid_x, grid_y = self.world_to_grid(x, y)
        if not (0.0 <= grid_x <= self.grid_width - 1 and 0.0 <= grid_y <= self.grid_height - 1):
            raise ValueError("world coordinate lies outside the HeightField bounds")
        x0 = min(int(math.floor(grid_x)), self.grid_width - 2)
        y0 = min(int(math.floor(grid_y)), self.grid_height - 2)
        tx = grid_x - x0
        ty = grid_y - y0
        top = self.values[y0, x0] * (1.0 - tx) + self.values[y0, x0 + 1] * tx
        bottom = self.values[y0 + 1, x0] * (1.0 - tx) + self.values[y0 + 1, x0 + 1] * tx
        return float(top * (1.0 - ty) + bottom * ty)

    def sample_world_grid(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Vectorized bilinear sampling on an orthogonal ``(len(ys), len(xs))`` world grid.

        Matches :meth:`sample_world` floating-point algebra identically while avoiding
        per-sample Python loop overhead during displacement/alpha resampling.
        """

        x_arr = np.asarray(xs, dtype=np.float64)
        y_arr = np.asarray(ys, dtype=np.float64)
        if not (np.isfinite(x_arr).all() and np.isfinite(y_arr).all()):
            raise ValueError("world coordinates must be finite")
        max_gx = self.grid_width - 1
        max_gy = self.grid_height - 1
        gx = (x_arr - self.min_x_hu) / self.world_width_hu * max_gx
        gy = (y_arr - self.min_y_hu) / self.world_height_hu * max_gy
        if (gx.size and (gx.min() < 0.0 or gx.max() > max_gx)) or (
            gy.size and (gy.min() < 0.0 or gy.max() > max_gy)
        ):
            raise ValueError("world coordinate lies outside the HeightField bounds")
        x0 = np.minimum(np.floor(gx).astype(np.intp), self.grid_width - 2)
        y0 = np.minimum(np.floor(gy).astype(np.intp), self.grid_height - 2)
        tx = gx - x0
        ty = gy - y0
        vals = self.values
        rows_y0 = vals[y0]
        rows_y1 = vals[y0 + 1]
        one_minus_tx = 1.0 - tx
        top = rows_y0[:, x0] * one_minus_tx + rows_y0[:, x0 + 1] * tx
        bottom = rows_y1[:, x0] * one_minus_tx + rows_y1[:, x0 + 1] * tx
        return top * (1.0 - ty[:, None]) + bottom * ty[:, None]

    def __eq__(self, other: object) -> bool:
        """Compare immutable height data by value, including its world grid."""

        if not isinstance(other, HeightField):
            return NotImplemented
        return (
            self.world_width_hu == other.world_width_hu
            and self.world_height_hu == other.world_height_hu
            and self.origin_x_hu == other.origin_x_hu
            and self.origin_y_hu == other.origin_y_hu
            and self.grid_width == other.grid_width
            and self.grid_height == other.grid_height
            and np.array_equal(self.values, other.values)
        )


GridSpec = GridSampling
SamplingPolicy = GridSampling
