"""Rotated factory/barracks footprints with a straight exit (D-132)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from core import Base, Faction, ProjectState, TerrainSettings, load_project
from core.analysis import measure_footprints
from core.terrain.heightfield import HeightField
from core.terrain_settings import TerrainStyle

EXAMPLE = "examples/canyon_paths.project.json"


def _diagonal_strip_state_and_field():
    # A flat diagonal strip 1700 HU wide on otherwise steep ground: the BE factory (2076 x 1357 incl. clearance)
    # fits only rotated by 45 degrees, never axis-parallel.
    size, n = 16384.0, 257
    xs = np.linspace(-size / 2.0, size / 2.0, n)
    gx, gy = np.meshgrid(xs, xs)
    across = np.abs(gx - gy) / np.sqrt(2.0)
    heights = np.where(across <= 850.0, 0.0, (across - 850.0) * 2.0)
    field = HeightField(heights, size, size)
    state = ProjectState(
        map_name="footprint_fixture", map_width_hu=size, map_height_hu=size, seed=1,
        be_base=Base(Faction.BE, 0.0, 0.0), nf_base=Base(Faction.NF, 6000.0, -6000.0),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT),
    )
    return state, field


def test_rotated_placement_finds_room_an_axis_parallel_check_misses(monkeypatch):
    import core.analysis.footprints as module

    state, field = _diagonal_strip_state_and_field()
    rotated = {item.building: item for item in measure_footprints(state, field).anchor_fits("base-BE")}
    assert rotated["vehicle_factory"].fits and rotated["vehicle_factory"].angle_degrees == 45.0
    monkeypatch.setattr(module, "ANGLE_STEP_DEGREES", 90.0)
    axis = {item.building: item for item in measure_footprints(state, field).anchor_fits("base-BE")}
    assert not axis["vehicle_factory"].fits


def test_example_bases_and_plots_fit_both_buildings_with_a_flat_exit():
    state = load_project(EXAMPLE)
    from core import generate_terrain

    report = measure_footprints(state, generate_terrain(state).heightfield)
    assert report.all_fit and len(report.fits) == 12
    for item in report.fits:
        if item.building == "vehicle_factory":
            assert item.exit_length_hu is not None and item.exit_length_hu < 1024.0
            assert item.exit_max_grade_degrees < 5.0 and item.exit_max_cross_slope_degrees < 5.0
    assert report.fits == measure_footprints(state, generate_terrain(state).heightfield).fits


def test_no_hulls_without_faction_plots():
    state, field = _diagonal_strip_state_and_field()
    assert {item.anchor for item in measure_footprints(replace(state, nf_base=None), field).fits} == {"base-BE"}


def test_example_footprints_still_fit_with_every_solid_prop_and_the_bowl_cover_is_sparse():
    # D-133: solid props block buildings; the bowl cover is at most 2 groups of 3 per base and keeps clear of
    # the base footprints, their exit lanes and the tracks (all 12 placements still fit).
    from core import generate_terrain
    from core.analysis.footprints import solid_prop_obstacles
    from core.props import BOWL_GROUP_SIZE, BOWL_GROUPS_PER_BASE, propose_props

    state = load_project(EXAMPLE)
    field = generate_terrain(state).heightfield
    report = measure_footprints(state, field, obstacles=solid_prop_obstacles(state, field))
    assert report.all_fit and len(report.fits) == 12
    bowl = [p for p in propose_props(state, field) if p.zone == "bowl"]
    assert 0 < len(bowl) <= 2 * BOWL_GROUPS_PER_BASE * BOWL_GROUP_SIZE
    for prop in bowl:
        assert any(np.hypot(prop.x - b.x, prop.y - b.y) < 2900.0 for b in state.bases)


def test_a_prop_obstacle_on_the_only_flat_spot_blocks_the_factory():
    state, field = _diagonal_strip_state_and_field()
    report = measure_footprints(state, field, obstacles=((0.0, 0.0, 600.0),))
    factory = {item.building: item for item in report.anchor_fits("base-BE")}["vehicle_factory"]
    assert factory.fits and factory.centre_distance_hu > 600.0  # pushed along the strip, not on the obstacle
