"""Build-area measurement around bases and resources (spec A4, D-111).

Reports, per base and per resource, the side of the largest flat square (a measured number, not a
building-fit claim) inside a search disc.  Official Empires maps let players build the Vehicle
Factory, Radar and Armory themselves (measured: only 4 of 20 maps pre-place a factory), so what a
map owes both teams is free flat ground at fair distances.  The slope limit is an explicit
hypothesis parameter; the Vehicle Factory reference side is the measured bot-registry hull of
~1950 x 1660 HU (D-100).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..project_state import ProjectState
from ..terrain.heightfield import HeightField
from .terrain_analyzer import _slope_field

# Hypotheses (AGENTS 5.3): slope limit for "flat enough to build", search radii, factory hull side.
DEFAULT_BUILD_SLOPE_DEGREES = 3.0  # official pre-built barracks/refineries: mean slope p90 <= 2.5 deg (D-112)
BASE_SEARCH_RADIUS_HU = 3500.0
RESOURCE_SEARCH_RADIUS_HU = 600.0  # refinery hull measured ~500 x 500 HU (D-100)
VEHICLE_FACTORY_HULL_SIDE_HU = 1950.0
REFINERY_HULL_SIDE_HU = 500.0


@dataclass(frozen=True)
class BuildArea:
    """Largest flat square found around one anchor."""

    label: str
    anchor_x_hu: float
    anchor_y_hu: float
    search_radius_hu: float
    side_hu: float  # 0.0 when no flat cell exists
    center_distance_hu: float  # anchor -> square centre


@dataclass(frozen=True)
class BuildAreaReport:
    max_slope_degrees: float
    bases: tuple[BuildArea, ...]
    resources: tuple[BuildArea, ...]
    plots: tuple[BuildArea, ...] = ()
    plot_factions: tuple[str, ...] = ()  # owner label per plot ("BE"/"NF"/""), same order as ``plots``

    @property
    def base_fairness(self) -> float | None:
        """Smaller / larger base square side (1.0 = equal); ``None`` without two bases."""

        sides = [area.side_hu for area in self.bases]
        if len(sides) != 2 or max(sides) <= 0.0:
            return None
        return min(sides) / max(sides)

    @property
    def plot_fairness(self) -> float | None:
        """Smaller / larger total flat-square side of the two teams' plots; ``None`` if either has none."""

        totals = {
            label: sum(area.side_hu for area, owner in zip(self.plots, self.plot_factions) if owner == label)
            for label in ("BE", "NF")
        }
        if min(totals.values()) <= 0.0:
            return None
        return min(totals.values()) / max(totals.values())


def _largest_square(mask: np.ndarray, centre_row: float, centre_col: float, radius_cells: float):
    """Maximal all-True square whose centre lies in the disc; returns (side_cells, row, col)."""

    rows, columns = mask.shape
    best = (0, 0.0, 0.0)
    size = np.zeros((rows, columns), dtype=np.int32)
    for row in range(rows):
        for column in range(columns):
            if not mask[row, column]:
                continue
            if row == 0 or column == 0:
                size[row, column] = 1
            else:
                size[row, column] = 1 + min(size[row - 1, column], size[row, column - 1], size[row - 1, column - 1])
            side = int(size[row, column])
            if side > best[0]:
                square_row, square_col = row - (side - 1) / 2.0, column - (side - 1) / 2.0
                if math.hypot(square_row - centre_row, square_col - centre_col) <= radius_cells:
                    best = (side, square_row, square_col)
    return best


def _measure(field: HeightField, cell_mask: np.ndarray, label: str, x: float, y: float, radius: float) -> BuildArea:
    # Isotropic window: sample the (possibly anisotropic) cell mask on a square pitch in world units.
    pitch = min(field.world_width_hu / (field.grid_width - 1), field.world_height_hu / (field.grid_height - 1))
    half = int(math.ceil(radius / pitch))
    offsets = np.arange(-half, half + 1) * pitch
    grid_x = (x + offsets - field.min_x_hu) / field.world_width_hu * (field.grid_width - 1)
    grid_y = (y + offsets - field.min_y_hu) / field.world_height_hu * (field.grid_height - 1)
    column = np.floor(grid_x).astype(int)
    row = np.floor(grid_y).astype(int)
    inside_x = (column >= 0) & (column < cell_mask.shape[1])
    inside_y = (row >= 0) & (row < cell_mask.shape[0])
    window = np.zeros((offsets.size, offsets.size), dtype=bool)
    window[np.ix_(inside_y, inside_x)] = cell_mask[np.ix_(row[inside_y], column[inside_x])]
    side, square_row, square_col = _largest_square(window, float(half), float(half), radius / pitch)
    if side == 0:
        return BuildArea(label, x, y, radius, 0.0, 0.0)
    return BuildArea(
        label, x, y, radius, side * pitch, math.hypot(square_row - half, square_col - half) * pitch
    )


def measure_build_areas(
    state: ProjectState,
    field: HeightField,
    *,
    max_slope_degrees: float = DEFAULT_BUILD_SLOPE_DEGREES,
    base_radius_hu: float = BASE_SEARCH_RADIUS_HU,
    resource_radius_hu: float = RESOURCE_SEARCH_RADIUS_HU,
) -> BuildAreaReport:
    """Measure the largest flat square around each base and resource (deterministic, read-only)."""

    if not (0.0 < max_slope_degrees < 90.0):
        raise ValueError("max_slope_degrees must be in (0, 90)")
    slope = _slope_field(field)
    sample = slope.angle_degrees <= max_slope_degrees
    cells = sample[:-1, :-1] & sample[1:, :-1] & sample[:-1, 1:] & sample[1:, 1:]  # all four corners pass
    bases = tuple(
        _measure(field, cells, f"base-{base.faction.value}", base.x, base.y, base_radius_hu) for base in state.bases
    )
    resources = tuple(
        _measure(field, cells, resource.resource_id, resource.x, resource.y, resource_radius_hu)
        for resource in state.resources
    )
    plots = tuple(
        _measure(field, cells, plot.plot_id, plot.x, plot.y, plot.radius_hu) for plot in state.build_plots
    )
    owners = tuple(plot.faction.value if plot.faction is not None else "" for plot in state.build_plots)
    return BuildAreaReport(max_slope_degrees, bases, resources, plots, owners)
