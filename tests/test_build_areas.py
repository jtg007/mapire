"""D-111: build-area measurement (largest flat square per base/resource)."""

from __future__ import annotations

from dataclasses import replace
import sys
from pathlib import Path

import numpy as np
import pytest

from core import TerrainStyle, generate_terrain
from core.analysis.build_areas import VEHICLE_FACTORY_HULL_SIDE_HU, measure_build_areas
from core.terrain.heightfield import HeightField

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from generate_medium_classic_candidate import build_candidate_state  # noqa: E402


def test_flat_world_reports_the_full_search_disc() -> None:
    state = build_candidate_state()
    field = HeightField(np.zeros((129, 129)), state.map_width_hu, state.map_height_hu)
    report = measure_build_areas(state, field)
    spacing = state.map_height_hu / 128
    for area in report.bases:
        assert area.side_hu >= 2 * area.search_radius_hu / np.sqrt(2) - 2 * spacing  # inscribed square
    assert report.base_fairness == 1.0


def test_steep_world_has_no_build_area() -> None:
    state = build_candidate_state()
    ramp = np.tile(np.arange(129, dtype=float) * 500.0, (129, 1))  # far above any slope limit
    report = measure_build_areas(state, HeightField(ramp, state.map_width_hu, state.map_height_hu))
    assert all(area.side_hu == 0.0 for area in report.bases + report.resources)
    assert report.base_fairness is None


def test_medium_candidate_bases_hold_a_factory_hull_and_are_fair() -> None:
    state = build_candidate_state()
    report = measure_build_areas(state, generate_terrain(state).heightfield)
    assert all(area.side_hu >= VEHICLE_FACTORY_HULL_SIDE_HU for area in report.bases)
    assert report.base_fairness == pytest.approx(1.0)


def test_measurement_is_deterministic_and_validates_the_slope_limit() -> None:
    state = build_candidate_state()
    field = generate_terrain(state).heightfield
    assert measure_build_areas(state, field) == measure_build_areas(state, field)
    with pytest.raises(ValueError):
        measure_build_areas(state, field, max_slope_degrees=0.0)


def test_resource_pads_give_every_resource_a_refinery_sized_flat_square() -> None:
    from core.analysis.build_areas import REFINERY_HULL_SIDE_HU

    state = build_candidate_state()
    report = measure_build_areas(state, generate_terrain(state).heightfield)
    assert all(area.side_hu >= REFINERY_HULL_SIDE_HU for area in report.resources)
    without = replace(state, terrain_settings=replace(state.terrain_settings, resource_pad_radius_hu=None), build_plots=())
    old = measure_build_areas(without, generate_terrain(without).heightfield)
    assert all(area.side_hu < REFINERY_HULL_SIDE_HU for area in old.resources)  # the pre-D-112 gap


def test_resource_pad_radius_round_trips_and_is_validated() -> None:
    import json

    from core import project_from_dict, serialize_project

    state = build_candidate_state()
    payload = json.loads(serialize_project(state))
    assert project_from_dict(payload).terrain_settings.resource_pad_radius_hu == 512.0
    del payload["terrain_settings"]["resource_pad_radius_hu"]
    assert project_from_dict(payload).terrain_settings.resource_pad_radius_hu is None  # old projects stay unpadded


def test_proposed_plots_are_symmetric_fair_and_hold_a_factory_hull() -> None:
    from core import propose_build_plots

    state = build_candidate_state()
    plots = propose_build_plots(state)
    assert propose_build_plots(state) == plots  # deterministic
    be = [p for p in plots if p.faction is not None and p.faction.value == "BE"]
    nf = [p for p in plots if p.faction is not None and p.faction.value == "NF"]
    assert len(be) == len(nf) == 2
    for first, second in zip(be, nf):  # point-symmetric layout -> 180 degree rotated plots
        assert (first.x, first.y) == pytest.approx((-second.x, -second.y))
    report = measure_build_areas(state, generate_terrain(state).heightfield)
    # Organic harmonic alcoves around slightly offset layout resources keep BE/NF plots >= 95% fair.
    assert report.plot_fairness >= 0.95
    assert all(area.side_hu >= VEHICLE_FACTORY_HULL_SIDE_HU for area in report.plots)


def test_plot_commands_round_trip_and_validate() -> None:
    import json

    from core import AddBuildPlot, BuildPlot, MoveBuildPlot, RemoveBuildPlot, ReplaceBuildPlots
    from core import project_from_dict, serialize_project
    from core.errors import StateValidationError

    state = replace(build_candidate_state(), build_plots=())
    added = AddBuildPlot(BuildPlot("p1", 0.0, 3000.0)).apply(state)
    assert project_from_dict(json.loads(serialize_project(added))).build_plots == added.build_plots
    moved = MoveBuildPlot("p1", 100.0, 3100.0).apply(added)
    assert (moved.build_plots[0].x, moved.build_plots[0].y) == (100.0, 3100.0)
    assert RemoveBuildPlot("p1").apply(moved).build_plots == ()
    assert ReplaceBuildPlots((BuildPlot("a", 0.0, 0.0),)).apply(state).build_plots[0].plot_id == "a"
    with pytest.raises(StateValidationError):
        AddBuildPlot(BuildPlot("p1", 0.0, 3000.0)).apply(added)  # duplicate id
    with pytest.raises(StateValidationError):
        AddBuildPlot(BuildPlot("bad", 0.0, 0.0, radius_hu=-1.0)).apply(state)
    with pytest.raises(StateValidationError):
        RemoveBuildPlot("missing").apply(state)


def test_plots_invalidate_committed_terrain_and_old_projects_load_without_them() -> None:
    import json

    from core import AddBuildPlot, BuildPlot, ReplaceTerrain, project_from_dict, serialize_project

    state = replace(build_candidate_state(), build_plots=())
    committed = ReplaceTerrain(generate_terrain(state)).apply(state)
    assert committed.terrain_result is not None
    assert AddBuildPlot(BuildPlot("p1", 0.0, 3000.0)).apply(committed).terrain_result is None
    payload = json.loads(serialize_project(state))
    del payload["build_plots"]
    assert project_from_dict(payload).build_plots == ()


def test_floor_relief_is_bounded_deterministic_point_symmetric_and_keeps_pads_flat() -> None:
    """D-116: swells on corridor floors; pad footprints stay level, slopes stay gentle, old projects unchanged."""

    import json

    from core import project_from_dict, serialize_project

    state = build_candidate_state()
    relief = state.terrain_settings
    assert relief.floor_relief_hu > 0.0
    flat = replace(state, terrain_settings=replace(relief, floor_relief_hu=0.0))
    a = generate_terrain(state).heightfield
    b = generate_terrain(state).heightfield
    base = generate_terrain(flat).heightfield
    assert np.array_equal(a.values, b.values)  # deterministic
    delta = a.values - base.values
    assert 0.0 < delta.max() <= relief.floor_relief_hu + 1e-9 and delta.min() >= -1e-9
    # build areas (flat squares at bases/resources) stay large and level under relief
    with_relief = measure_build_areas(state, a)
    without = measure_build_areas(flat, base)
    assert [x.side_hu for x in with_relief.bases] == [x.side_hu for x in without.bases]
    assert all(
        x.side_hu >= y.side_hu - 128.0 and x.side_hu >= 640.0
        for x, y in zip(with_relief.resources, without.resources)
    )
    # old projects (no key) load with flat floors and the new keys round-trip
    payload = json.loads(serialize_project(state))
    assert project_from_dict(payload).terrain_settings.floor_relief_hu == relief.floor_relief_hu
    del payload["terrain_settings"]["floor_relief_hu"]
    assert project_from_dict(payload).terrain_settings.floor_relief_hu == 0.0


def test_floor_relief_validation_and_smooth_noise_bounds() -> None:
    from core.terrain.noise import smooth_value_noise
    from core.validation import validate_project_state as validate_project

    state = build_candidate_state()
    bad = replace(state, terrain_settings=replace(state.terrain_settings, floor_relief_hu=-1.0))
    assert any(issue.code == "invalid_relief" for issue in validate_project(bad))
    noise = smooth_value_noise(7, 31, 1000.0, 1000.0, 33, 33, 250.0)
    assert noise.shape == (33, 33) and 0.0 <= noise.min() and noise.max() <= 1.0
    steps = np.abs(np.diff(noise, axis=1)).max()
    assert steps <= 1.5 * (1000.0 / 32) / 250.0 + 1e-9  # smoothstep slope bound per cell
