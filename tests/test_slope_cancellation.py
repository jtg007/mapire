"""Problem C regression: alternating heights must not cancel into flat slopes.

A central difference averages opposing neighbors, so an alternating up/down
pattern reports zero slope in its interior and is cleared as passable.  The
analyzer instead reports the steepest adjacent segment per sample; these
tests pin the audit counterexample and its downstream effects on
traversability, flat area, corridors, and connectivity.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from core import (
    AnalysisSettings,
    Base,
    Faction,
    HeightField,
    Point2D,
    ProjectState,
    Route,
    RouteEndpoint,
    RouteType,
    TerrainMetadata,
    TerrainResult,
    TerrainSettings,
    TerrainStyle,
    analyze_terrain,
)

AUDIT_WIDTH = 2048.0
AUDIT_ROWS = [0.0, 1000.0, 0.0, 1000.0, 0.0, 1000.0, 0.0, 1000.0, 0.0]
AUDIT_ANGLE = math.degrees(math.atan(1000.0 / 256.0))  # ~75.64


def _state(width: float = AUDIT_WIDTH, height: float = AUDIT_WIDTH) -> ProjectState:
    return ProjectState(
        map_name="slope_cancellation_fixture",
        map_width_hu=width,
        map_height_hu=height,
        seed=7,
        be_base=Base(Faction.BE, -width / 4.0, 0.0),
        nf_base=Base(Faction.NF, width / 4.0, 0.0),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
    )


def _result(values: np.ndarray, width: float = AUDIT_WIDTH, height: float = AUDIT_WIDTH) -> TerrainResult:
    field = HeightField(np.asarray(values, dtype=np.float64), width, height)
    return TerrainResult(
        heightfield=field,
        style=TerrainStyle.FLAT,
        metadata=TerrainMetadata(float(field.values.min()), float(field.values.max())),
    )


def _audit_field() -> TerrainResult:
    return _result(np.array([AUDIT_ROWS] * 9))


def test_audit_pattern_reports_steep_everywhere() -> None:
    result = analyze_terrain(_state(), _audit_field(), settings=AnalysisSettings(max_slope_degrees=45.0))

    assert result.slope_statistics.min_slope_degrees == pytest.approx(AUDIT_ANGLE)
    assert result.slope_statistics.max_slope_degrees == pytest.approx(AUDIT_ANGLE)
    assert result.traversability is not None
    assert result.traversability.passable_area_fraction == 0.0
    assert result.flat_candidate_area is not None
    assert result.flat_candidate_area.area_fraction == 0.0
    assert result.traversability.components == ()


def test_alternation_along_y_is_caught_as_well() -> None:
    values = np.array([[value] * 9 for value in AUDIT_ROWS])
    result = analyze_terrain(_state(), _result(values), settings=AnalysisSettings(max_slope_degrees=45.0))

    assert result.slope_statistics.min_slope_degrees == pytest.approx(AUDIT_ANGLE)
    assert result.traversability is not None
    assert result.traversability.passable_area_fraction == 0.0


def test_flat_field_stays_fully_passable() -> None:
    result = analyze_terrain(
        _state(), _result(np.full((9, 9), 50.0)), settings=AnalysisSettings(max_slope_degrees=45.0)
    )

    assert result.slope_statistics.max_slope_degrees == 0.0
    assert result.traversability is not None
    assert result.traversability.passable_area_fraction == 1.0
    assert result.flat_candidate_area is not None
    assert result.flat_candidate_area.area_fraction == 1.0


@pytest.mark.parametrize(
    ("angle", "passes"),
    ((44.0, True), (46.0, False)),
)
def test_uniform_ramp_around_threshold(angle: float, passes: bool) -> None:
    grade = math.tan(math.radians(angle))
    xs = np.linspace(-AUDIT_WIDTH / 2.0, AUDIT_WIDTH / 2.0, 9)
    values = np.array([[100.0 + grade * x for x in xs]] * 9)
    result = analyze_terrain(_state(), _result(values), settings=AnalysisSettings(max_slope_degrees=45.0))

    assert result.slope_statistics.mean_slope_degrees == pytest.approx(angle, abs=1e-6)
    assert result.slope_statistics.max_slope_degrees == pytest.approx(angle, abs=1e-6)
    assert result.traversability is not None
    assert result.traversability.passable_area_fraction == (1.0 if passes else 0.0)


def test_single_step_in_flat_field_blocks_only_adjacent_cells() -> None:
    values = np.zeros((9, 9))
    values[:, 5:] = 1000.0
    result = analyze_terrain(_state(), _result(values), settings=AnalysisSettings(max_slope_degrees=45.0))

    assert result.slope_statistics.max_slope_degrees == pytest.approx(AUDIT_ANGLE)
    assert result.traversability is not None
    # Both sample columns touching the step are steep, so the all-four-
    # corners cell rule blocks three of eight cell columns.
    assert result.traversability.passable_area_fraction == pytest.approx(5.0 / 8.0)
    assert result.flat_candidate_area is not None
    assert result.flat_candidate_area.area_fraction == pytest.approx(5.0 / 8.0)


def test_rectangular_spacing_uses_physical_axis_distances() -> None:
    # 9 x 5 grid on 2048 x 512 HU: dx = 256 HU, dy = 128 HU.  Alternation
    # along X sees 256 HU segments; a Y ramp of 64 HU per 128 HU is 26.57°.
    width, height = 2048.0, 512.0
    state = _state(width=width, height=height)
    values = np.array([AUDIT_ROWS] * 5)
    result = analyze_terrain(state, _result(values, width, height), settings=AnalysisSettings(max_slope_degrees=45.0))

    assert result.slope_field.spacing_x_hu == pytest.approx(256.0)
    assert result.slope_field.spacing_y_hu == pytest.approx(128.0)
    assert result.slope_statistics.min_slope_degrees == pytest.approx(AUDIT_ANGLE)
    assert result.traversability is not None
    assert result.traversability.passable_area_fraction == 0.0


def test_minimal_2x2_grid_detects_step_and_keeps_flat() -> None:
    # On a 2x2 grid over 2048 HU the spacing is 2048 HU, so the step must be
    # well above 2048 HU to exceed 45°.  The single cell is blocked because
    # not all four corners pass.
    steep = analyze_terrain(
        _state(), _result(np.array([[0.0, 3000.0], [0.0, 0.0]])), settings=AnalysisSettings(max_slope_degrees=45.0)
    )
    assert steep.slope_statistics.max_slope_degrees > 45.0
    assert steep.traversability is not None
    assert steep.traversability.passable_area_fraction == 0.0

    flat = analyze_terrain(
        _state(), _result(np.full((2, 2), 7.0)), settings=AnalysisSettings(max_slope_degrees=45.0)
    )
    assert flat.slope_statistics.max_slope_degrees == 0.0
    assert flat.traversability is not None
    assert flat.traversability.passable_area_fraction == 1.0


def test_steep_pattern_disconnects_bases_and_closes_corridor() -> None:
    route = Route(
        "crossing",
        RouteType.MAIN,
        (Point2D(-AUDIT_WIDTH / 2.0, 0.0), Point2D(AUDIT_WIDTH / 2.0, 0.0)),
        512.0,
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.base(Faction.NF),
    )
    state = ProjectState(
        map_name="slope_corridor_fixture",
        map_width_hu=AUDIT_WIDTH,
        map_height_hu=AUDIT_WIDTH,
        seed=7,
        be_base=Base(Faction.BE, -AUDIT_WIDTH / 4.0, 0.0),
        nf_base=Base(Faction.NF, AUDIT_WIDTH / 4.0, 0.0),
        routes=(route,),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
    )
    result = analyze_terrain(state, _audit_field(), settings=AnalysisSettings(max_slope_degrees=45.0))

    assert result.terrain_connectivity is not None
    assert result.terrain_connectivity.connected_under_slope_threshold is False
    assert len(result.corridor_widths) == 1
    assert result.corridor_widths[0].minimum_effective_width_hu == 0.0
    assert result.routes[0].fraction_under_slope_threshold == pytest.approx(0.0)
