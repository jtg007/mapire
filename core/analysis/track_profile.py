"""Cross slope and grade along the drawn track lines (D-132).

Cross slope: height difference between the two track edges (half ``route_track_width_hu`` left and right of the
line) over the track width.  Grade: height difference over 128 HU along the line.  Both are sampled every
``STATION_SPACING_HU`` on the exported height field.  Measurements only; whether a vehicle copes with a value is
not claimed (vehicle limits are profile hypotheses, D-119).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..project_state import ProjectState
from ..terrain.heightfield import HeightField
from ..track_geometry import track_polylines

STATION_SPACING_HU = 128.0
GRADE_BASE_HU = 128.0
DEFAULT_MEASURE_WIDTH_HU = 384.0  # used when the project draws no tracks


@dataclass(frozen=True)
class TrackProfile:
    station_count: int
    track_width_hu: float
    cross_slope_p50_degrees: float
    cross_slope_p95_degrees: float
    cross_slope_max_degrees: float
    grade_p95_degrees: float
    grade_max_degrees: float


def _clamped(field: HeightField, x: float, y: float) -> float:
    half_w, half_h = field.world_width_hu / 2.0, field.world_height_hu / 2.0
    return field.sample_world(min(max(x, -half_w), half_w), min(max(y, -half_h), half_h))


def measure_track_profile(state: ProjectState, field: HeightField) -> TrackProfile | None:
    """Statistics over every station of every track line; ``None`` without routes."""

    width = float(state.terrain_settings.route_track_width_hu) or DEFAULT_MEASURE_WIDTH_HU
    half = width / 2.0
    cross: list[float] = []
    grade: list[float] = []
    for line in track_polylines(state):
        for (ax, ay), (bx, by) in zip(line, line[1:]):
            length = math.hypot(bx - ax, by - ay)
            if length <= 0.0:
                continue
            ux, uy = (bx - ax) / length, (by - ay) / length
            nx, ny = -uy, ux
            for station in np.arange(0.0, length, STATION_SPACING_HU):
                px, py = ax + ux * station, ay + uy * station
                left = _clamped(field, px + nx * half, py + ny * half)
                right = _clamped(field, px - nx * half, py - ny * half)
                cross.append(math.degrees(math.atan(abs(left - right) / width)))
                ahead = _clamped(field, px + ux * GRADE_BASE_HU / 2.0, py + uy * GRADE_BASE_HU / 2.0)
                behind = _clamped(field, px - ux * GRADE_BASE_HU / 2.0, py - uy * GRADE_BASE_HU / 2.0)
                grade.append(math.degrees(math.atan(abs(ahead - behind) / GRADE_BASE_HU)))
    if not cross:
        return None
    cross_array, grade_array = np.array(cross), np.array(grade)
    return TrackProfile(
        station_count=len(cross),
        track_width_hu=width,
        cross_slope_p50_degrees=float(np.percentile(cross_array, 50)),
        cross_slope_p95_degrees=float(np.percentile(cross_array, 95)),
        cross_slope_max_degrees=float(cross_array.max()),
        grade_p95_degrees=float(np.percentile(grade_array, 95)),
        grade_max_degrees=float(grade_array.max()),
    )
