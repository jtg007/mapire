"""Share of reachable ground in the ambiguous slope band (D-132).

Reachable: height samples connected to a base through samples no steeper than the navmesh limit
(``nav_slope_limit`` 0.7, ~45.6 deg, SDK 2013, ``core/terrain/walkability.py``).  On that ground the band
[``lower_degrees``, nav limit) is neither clearly drivable nor clearly closed: players and bots can walk it,
vehicles probably not.  ``lower_degrees`` (22) is a profile hypothesis, not a measured vehicle limit (D-119).
Reference (``tools/research/measure_official_terrain.py`` on the 17 official emp_ navmeshes, walkable area steeper than
20 / 30 deg): 0-34 % / 0-20 %, median ~7 % / ~2 %.  Measurement only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..project_state import ProjectState
from ..terrain.canyon import distance_to_routes
from ..terrain.generator import endpoint_points
from ..terrain.heightfield import GridSampling, HeightField
from ..terrain.walkability import WalkabilityProfile
from .terrain_analyzer import _connected_components, _slope_field

DEFAULT_BAND_LOWER_DEGREES = 22.0  # hypothesis (Phase 2 brief), not a measured vehicle limit


@dataclass(frozen=True)
class SlopeBandResult:
    lower_degrees: float
    upper_degrees: float  # the navmesh limit
    reachable_area_hu2: float
    band_fraction: float  # of the reachable ground
    band_fraction_off_route: float  # of the reachable ground outside every route corridor
    steeper_than_30_fraction: float  # of the reachable ground, comparable with the official-map table


def measure_slope_band(
    state: ProjectState, field: HeightField, *, lower_degrees: float = DEFAULT_BAND_LOWER_DEGREES
) -> SlopeBandResult | None:
    """``None`` without both bases."""

    if state.be_base is None or state.nf_base is None:
        return None
    upper = WalkabilityProfile().nav_slope_limit_degrees
    slope = _slope_field(field)
    angle = slope.angle_degrees
    _, labels = _connected_components(angle <= upper, 1.0)
    seeds = []
    for base in (state.be_base, state.nf_base):
        grid_x, grid_y = field.world_to_grid(base.x, base.y)
        label = int(labels[int(round(grid_y)), int(round(grid_x))])
        if label >= 0:
            seeds.append(label)
    reachable = np.isin(labels, seeds) if seeds else np.zeros(angle.shape, dtype=bool)
    count = int(reachable.sum())
    if count == 0:
        return SlopeBandResult(lower_degrees, upper, 0.0, 0.0, 0.0, 0.0)
    sampling = GridSampling(grid_width=field.grid_width, grid_height=field.grid_height)
    outside = np.ones(angle.shape, dtype=bool)
    ends = endpoint_points(state)
    for route in state.routes:
        distance = distance_to_routes((route,), field.world_width_hu, field.world_height_hu, sampling, ends)
        outside &= distance > float(route.width_hu) / 2.0
    in_band = (angle >= lower_degrees) & (angle < upper)
    values = angle[reachable]
    off = reachable & outside
    return SlopeBandResult(
        lower_degrees=float(lower_degrees),
        upper_degrees=float(upper),
        reachable_area_hu2=float(count * slope.spacing_x_hu * slope.spacing_y_hu),
        band_fraction=float(in_band[reachable].mean()),
        band_fraction_off_route=float(in_band[off].mean()) if off.any() else 0.0,
        steeper_than_30_fraction=float((values > 30.0).mean()),
    )
