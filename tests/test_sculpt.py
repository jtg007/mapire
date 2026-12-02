"""Tests for deterministic terrain sculpt strokes, commands and serialization (D-146)."""

from __future__ import annotations

import numpy as np
import pytest

from core import (
    AddBuildPlot,
    AddResource,
    AddSculptStrokes,
    BuildPlot,
    ClearSculptStrokes,
    CompoundCommand,
    Faction,
    History,
    Point2D,
    ProjectState,
    ReplaceTerrain,
    ResizeBuildPlot,
    Resource,
    SculptKind,
    SculptStroke,
    StateValidationError,
    TerrainSettings,
    TerrainStyle,
    deserialize_project,
    ensure_valid,
    generate_terrain,
    serialize_project,
)


def _sample_state() -> ProjectState:
    return ensure_valid(
        ProjectState(
            map_name="sculpt_test",
            map_width_hu=8192.0,
            map_height_hu=8192.0,
            seed=42,
            terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
        )
    )


def test_raise_lower_flatten_smooth_are_deterministic_and_match_incremental():
    base_state = _sample_state()
    base_terrain = generate_terrain(base_state, grid_width=65, grid_height=65)
    state_with_terrain = ReplaceTerrain(base_terrain).apply(base_state)

    raise_stroke = SculptStroke(
        kind=SculptKind.RAISE,
        points=(Point2D(0.0, 0.0), Point2D(512.0, 0.0)),
        radius_hu=1024.0,
        strength=256.0,
    )
    lower_stroke = SculptStroke(
        kind=SculptKind.LOWER,
        points=(Point2D(-1500.0, 1500.0),),
        radius_hu=1024.0,
        strength=128.0,
    )
    flatten_stroke = SculptStroke(
        kind=SculptKind.FLATTEN,
        points=(Point2D(0.0, 0.0),),
        radius_hu=512.0,
        strength=1.0,
        target_height_hu=100.0,
    )
    smooth_stroke = SculptStroke(
        kind=SculptKind.SMOOTH,
        points=(Point2D(0.0, 0.0), Point2D(512.0, 0.0)),
        radius_hu=1024.0,
        strength=0.6,
    )

    state_after = AddSculptStrokes(
        (raise_stroke, lower_stroke, flatten_stroke, smooth_stroke),
        update_terrain=True,
    ).apply(state_with_terrain)
    regenerated = generate_terrain(state_after, grid_width=65, grid_height=65)

    assert state_after.terrain_result is not None
    # Preview = Export: incremental update must be bit-identical to full regeneration.
    np.testing.assert_array_equal(state_after.terrain_result.heightfield.values, regenerated.heightfield.values)
    assert regenerated.heightfield.values.max() > 100.0
    assert regenerated.heightfield.values.min() < -50.0


def test_sculpt_serialization_round_trip_and_undo():
    history = History(_sample_state())
    stroke = SculptStroke(
        kind=SculptKind.RAISE,
        points=(Point2D(-500.0, 250.0), Point2D(500.0, 250.0)),
        radius_hu=768.0,
        strength=192.0,
    )
    history.execute(AddSculptStrokes((stroke,)))
    assert history.state.terrain_settings.sculpt_strokes == (stroke,)

    encoded = serialize_project(history.state)
    decoded = deserialize_project(encoded)
    assert decoded.terrain_settings.sculpt_strokes == (stroke,)

    history.execute(ClearSculptStrokes())
    assert history.state.terrain_settings.sculpt_strokes == ()
    history.undo()
    assert history.state.terrain_settings.sculpt_strokes == (stroke,)
    history.undo()
    assert history.state.terrain_settings.sculpt_strokes == ()


def test_sculpt_validation_rejects_bad_parameters():
    bad = SculptStroke(kind=SculptKind.RAISE, points=(), radius_hu=512.0, strength=100.0)
    with pytest.raises(StateValidationError):
        AddSculptStrokes((bad,)).apply(_sample_state())

    bad_radius = SculptStroke(kind=SculptKind.LOWER, points=(Point2D(0.0, 0.0),), radius_hu=-10.0, strength=100.0)
    with pytest.raises(StateValidationError):
        AddSculptStrokes((bad_radius,)).apply(_sample_state())


def test_resize_build_plot_and_compound_command():
    history = History(_sample_state())
    cmd = CompoundCommand(
        (
            AddResource(Resource("resource-1", -1000.0, 500.0)),
            AddResource(Resource("resource-2", 1000.0, -500.0)),
            AddBuildPlot(BuildPlot("plot-1", -500.0, 0.0, 1024.0, Faction.BE)),
        )
    )
    history.execute(cmd)
    assert len(history.state.resources) == 2
    assert len(history.state.build_plots) == 1

    history.execute(ResizeBuildPlot("plot-1", 1536.0))
    assert history.state.build_plots[0].radius_hu == 1536.0

    history.undo()
    assert history.state.build_plots[0].radius_hu == 1024.0
    history.undo()
    assert len(history.state.resources) == 0
    assert len(history.state.build_plots) == 0
