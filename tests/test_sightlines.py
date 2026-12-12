"""Sightline analysis on the HeightField (D-128)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from core import (
    Base,
    Faction,
    HeightField,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteType,
    TerrainAnalysisError,
    TerrainMetadata,
    TerrainResult,
    TerrainSettings,
    TerrainStyle,
    load_project,
    generate_terrain,
)
from core.analysis.sightlines import SDK2013_VIEW_HEIGHT_HU, SightlineSettings, analyze_sightlines

WIDTH = 8000.0
HEIGHT = 4000.0
GRID_W = 81  # 100 HU spacing
GRID_H = 41


def _state(*, routes: tuple[Route, ...] = (), resources: tuple[Resource, ...] = ()) -> ProjectState:
    return ProjectState(
        map_name="sightline_fixture",
        map_width_hu=WIDTH,
        map_height_hu=HEIGHT,
        seed=3,
        be_base=Base(Faction.BE, -3000.0, 0.0),
        nf_base=Base(Faction.NF, 3000.0, 0.0),
        resources=resources,
        routes=routes,
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT),
    )


def _xs() -> np.ndarray:
    return np.linspace(-WIDTH / 2.0, WIDTH / 2.0, GRID_W)


def _terrain(values: np.ndarray) -> TerrainResult:
    return TerrainResult(
        heightfield=HeightField(values, WIDTH, HEIGHT),
        style=TerrainStyle.FLAT,
        metadata=TerrainMetadata(float(values.min()), float(values.max())),
    )


def _flat() -> TerrainResult:
    return _terrain(np.zeros((GRID_H, GRID_W)))


def _wall(height_hu: float, *, x_hu: float = 0.0) -> TerrainResult:
    """A north-south wall one sample wide at ``x_hu`` across the whole map."""

    values = np.zeros((GRID_H, GRID_W))
    column = int(np.argmin(np.abs(_xs() - x_hu)))
    values[:, column] = height_hu
    return _terrain(values)


def test_flat_map_bases_see_each_other_and_the_whole_map():
    result = analyze_sightlines(_state(), _flat())
    assert result.bases_see_each_other is True
    be = result.observer("base:BE")
    # From (-3000, 0) the farthest map point is the far corner (4000, ±2000): 7280 HU; rays are discrete.
    assert 7000.0 <= be.longest.clear_distance_hu <= math.hypot(7000.0, 2000.0)
    assert be.longest.end_x_hu > 3800.0
    # Area weights reproduce the visible area within sampling error.
    assert be.visible_area_fraction == pytest.approx(1.0, abs=0.06)
    assert result.max_clear_distance_hu == be.longest.clear_distance_hu


def test_wall_taller_than_eye_hides_the_bases_and_cuts_sightlines():
    result = analyze_sightlines(_state(), _wall(400.0))
    assert result.bases_see_each_other is False
    be = result.observer("base:BE")
    # The wall face is visible, the ground behind it is not: no clear ray from either base crosses the wall.
    assert be.longest.end_x_hu <= 100.0
    assert result.observer("base:NF").longest.end_x_hu >= -100.0
    assert be.longest.clear_distance_hu <= math.hypot(3000.0, 2000.0) + 100.0
    assert be.visible_area_fraction < 0.6
    # Nothing east of the wall (beyond its shadow) is seen from the BE base on the ground.
    exposure_from_be_only = analyze_sightlines(
        ProjectState(
            map_name="one",
            map_width_hu=WIDTH,
            map_height_hu=HEIGHT,
            seed=3,
            be_base=Base(Faction.BE, -3000.0, 0.0),
            terrain_settings=TerrainSettings(style=TerrainStyle.FLAT),
        ),
        _wall(400.0),
    ).exposure
    east_of_shadow = _xs() > 2500.0
    assert exposure_from_be_only[:, east_of_shadow].sum() == 0


def test_low_wall_below_the_line_of_sight_does_not_hide():
    # Eye and target both 64 HU above flat ground: a 50 HU wall stays below the sight line.
    assert analyze_sightlines(_state(), _wall(50.0)).bases_see_each_other is True
    assert analyze_sightlines(_state(), _wall(80.0)).bases_see_each_other is False


def test_eye_height_is_a_setting():
    raised = SightlineSettings(eye_height_hu=600.0, target_height_hu=600.0)
    assert analyze_sightlines(_state(), _wall(400.0), raised).bases_see_each_other is True
    assert SightlineSettings().eye_height_hu == SDK2013_VIEW_HEIGHT_HU


def test_route_and_resource_observers():
    route = Route("main", RouteType.MAIN, (Point2D(-3000.0, 0.0), Point2D(3000.0, 0.0)), 400.0)
    resources = (Resource("r1", 0.0, 1500.0),)
    result = analyze_sightlines(_state(routes=(route,), resources=resources), _flat(), SightlineSettings(observer_spacing_hu=1000.0))
    ids = [observer.observer_id for observer in result.observers]
    assert ids[:3] == ["base:BE", "base:NF", "resource:r1"]
    assert ids[3:] == [f"route:main@{d}" for d in range(0, 6001, 1000)]
    assert result.route_mean_visible_area_fraction == pytest.approx(1.0, abs=0.08)
    # One longest line per observer, sorted by distance.
    distances = [line.clear_distance_hu for line in result.longest_sightlines]
    assert distances == sorted(distances, reverse=True)
    assert len({line.observer_id for line in result.longest_sightlines}) == len(result.longest_sightlines)


def test_deterministic_and_read_only():
    state = _state()
    terrain = _wall(400.0)
    before = terrain.heightfield.values.copy()
    first = analyze_sightlines(state, terrain)
    second = analyze_sightlines(state, terrain)
    assert first.observers == second.observers
    assert first.longest_sightlines == second.longest_sightlines
    assert np.array_equal(first.exposure, second.exposure)
    assert not first.exposure.flags.writeable
    assert np.array_equal(terrain.heightfield.values, before)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"eye_height_hu": -1.0},
        {"target_height_hu": math.nan},
        {"ray_count": 4},
        {"ray_count": 12.5},
        {"observer_spacing_hu": 0.0},
        {"max_distance_hu": -5.0},
        {"longest_count": -1},
    ],
)
def test_invalid_settings_are_structured_errors(kwargs):
    with pytest.raises(TerrainAnalysisError) as error:
        SightlineSettings(**kwargs)
    assert error.value.code == "invalid_sightline_settings"


def test_mismatched_terrain_is_rejected():
    wrong = TerrainResult(
        heightfield=HeightField(np.zeros((5, 5)), 1000.0, 1000.0),
        style=TerrainStyle.FLAT,
        metadata=TerrainMetadata(0.0, 0.0),
    )
    with pytest.raises(TerrainAnalysisError):
        analyze_sightlines(_state(), wrong)


def test_example_project_runs_on_the_exported_heightfield():
    state = load_project("examples/canyon_paths.project.json")
    terrain = generate_terrain(state)
    result = analyze_sightlines(state, terrain)
    assert result.exposure.shape == terrain.heightfield.values.shape
    assert 0.0 < result.route_mean_visible_area_fraction < 1.0
    assert result.max_clear_distance_hu <= math.hypot(state.map_width_hu, state.map_height_hu)


@pytest.mark.parametrize("eye", [64.0, 150.0])
def test_example_bases_cannot_see_each_other_after_the_kinked_middle_route(eye):
    # D-131: the straight y = 0 middle route was a 25,312 HU base-to-base axis (D-130).
    state = load_project("examples/canyon_paths.project.json")
    result = analyze_sightlines(state, generate_terrain(state), SightlineSettings(eye_height_hu=eye, target_height_hu=eye))
    assert result.bases_see_each_other is False


def test_panel_lines_name_the_hypothesis_and_results():
    from ui.terrain_panel import sightline_summary_lines

    lines = sightline_summary_lines(analyze_sightlines(_state(), _wall(400.0)))
    assert "hypothesis" in lines[0] and "terrain only" in lines[0]
    assert "  Bases see each other: no" in lines
    assert sightline_summary_lines(None) == []
    assert sightline_summary_lines(None, "boom") == ["Sightline analysis failed: boom"]


def test_controller_caches_sightlines_until_terrain_or_observers_change():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from core import TerrainAnalysisSettings
    from ui.project_controller import ProjectController

    state = load_project("examples/canyon_paths.project.json")
    controller = ProjectController(state)
    controller.replace_terrain(generate_terrain(controller.generation_state))
    first = controller.sightlines
    assert first is not None and controller.sightlines_error is None
    # An edit that moves no observer and keeps the terrain reuses the measurement.
    controller.set_terrain_analysis_settings(TerrainAnalysisSettings(max_slope_degrees=30.0))
    assert controller.sightlines is first
    # A new terrain is measured again.
    controller.replace_terrain(generate_terrain(controller.generation_state))
    assert controller.sightlines is not first


def test_cli_writes_json_and_png(tmp_path):
    import json

    pytest.importorskip("PIL")
    from tools import sightlines as tool

    out_json, out_png = tmp_path / "s.json", tmp_path / "s.png"
    assert tool.main(["examples/canyon_paths.project.json", "--seed", "2", "--json", str(out_json), "--png", str(out_png)]) == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["seed"] == 2 and payload["observers"] and out_png.stat().st_size > 0
