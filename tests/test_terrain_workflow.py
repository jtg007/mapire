"""Acceptance tests for the shared V2 terrain workflow snapshot."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from core import (
    GridSampling,
    MinimapSettings,
    SerializationError,
    TerrainAnalysisSettings,
    TerrainStyle,
    TerrainVariation,
    analyze_terrain,
    generate_terrain,
    load_project,
    save_project,
)
from tests.fixtures.project import phase1_project
from ui import ProjectController
from ui.terrain_worker import TerrainWorkflowRequest, TerrainWorkflowWorker


def _workflow_state():
    return replace(
        phase1_project(),
        terrain_settings=replace(
            phase1_project().terrain_settings,
            style=TerrainStyle.HILLS,
            terrain_height_hu=64.0,
        ),
        minimap_width_px=48,
        minimap_height_px=24,
        terrain_analysis_settings=TerrainAnalysisSettings(max_slope_degrees=35.0),
    )


def test_workflow_worker_produces_one_shared_terrain_snapshot() -> None:
    request = TerrainWorkflowRequest(_workflow_state(), GridSampling(9, 5))
    results = []
    failures = []
    worker = TerrainWorkflowWorker(request)
    worker.succeeded.connect(results.append)
    worker.failed.connect(failures.append)

    worker.run()

    assert failures == []
    assert len(results) == 1
    result = results[0]
    expected = generate_terrain(request.state, sampling=request.sampling)
    assert result.terrain == expected
    assert result.analysis == analyze_terrain(
        request.state,
        result.terrain,
        settings=request.state.terrain_analysis_settings,
    )
    assert result.minimap.image.shape == (24, 48, 3)


def test_controller_reuses_snapshot_for_analysis_and_minimap_settings() -> None:
    controller = ProjectController(_workflow_state())
    terrain = generate_terrain(controller.state, sampling=GridSampling(9, 5))
    controller.replace_terrain(terrain)
    retained = controller.terrain_result

    controller.set_terrain_analysis_settings(TerrainAnalysisSettings(max_slope_degrees=20.0))
    assert controller.terrain_result is retained
    assert controller.terrain_analysis is not None
    assert controller.terrain_analysis.traversability.max_slope_degrees == 20.0

    controller.set_minimap_settings(32, 16)
    assert controller.terrain_result is retained
    assert controller.minimap_result is not None
    assert controller.minimap_result.image.shape == (16, 32, 3)


def test_generation_input_edit_keeps_last_committed_snapshot_visible_as_stale() -> None:
    controller = ProjectController(_workflow_state())
    terrain = generate_terrain(controller.state, sampling=GridSampling(9, 5))
    controller.replace_terrain(terrain)
    before = controller.state
    before_dirty = controller.dirty

    controller.set_seed(controller.state.seed + 1)
    edited = controller.state
    assert edited.seed == before.seed + 1
    assert edited.terrain_result is None
    assert controller.terrain_result == terrain
    assert controller.terrain_generation_pending
    assert controller.dirty is before_dirty
    assert controller.undo() == before
    assert controller.terrain_result == terrain
    assert not controller.terrain_generation_pending
    assert controller.redo() == edited
    assert controller.terrain_result == terrain
    assert controller.terrain_generation_pending


def test_terrain_regeneration_commits_inputs_and_result_as_one_undoable_operation() -> None:
    controller = ProjectController(_workflow_state())
    terrain_a = generate_terrain(controller.generation_state, sampling=GridSampling(9, 5))
    controller.replace_terrain(terrain_a)
    state_a = controller.state
    analysis_a = controller.terrain_analysis
    minimap_a = controller.minimap_result

    controller.set_seed(state_a.seed + 1)
    controller.set_terrain_settings(
        replace(
            state_a.terrain_settings,
            style=TerrainStyle.CANYON,
            terrain_height_hu=96.0,
            variation=TerrainVariation.SMOOTH,
        )
    )
    controller.set_map_dimensions(9000.0, 4500.0)
    generation_state_b = controller.generation_state
    depth_before_commit = controller.history.undo_depth
    terrain_b = generate_terrain(generation_state_b, sampling=GridSampling(9, 5))
    controller.commit_terrain_workflow(generation_state_b, terrain_b)
    state_b = controller.state
    analysis_b = controller.terrain_analysis
    minimap_b = controller.minimap_result

    assert controller.history.undo_depth == depth_before_commit == 3
    assert state_b.seed == state_a.seed + 1
    assert state_b.terrain_result == terrain_b
    controller.undo()
    controller.undo()
    assert controller.undo() == state_a
    assert controller.terrain_result == terrain_a
    assert controller.terrain_analysis == analysis_a
    assert np.array_equal(controller.minimap_result.image, minimap_a.image)
    controller.redo()
    controller.redo()
    assert controller.redo() == state_b
    assert controller.terrain_result == terrain_b
    assert controller.terrain_analysis == analysis_b
    assert np.array_equal(controller.minimap_result.image, minimap_b.image)


def test_generation_failure_preserves_committed_terrain_and_draft(monkeypatch) -> None:
    controller = ProjectController(_workflow_state())
    terrain_a = generate_terrain(controller.state, sampling=GridSampling(9, 5))
    controller.replace_terrain(terrain_a)
    committed = controller.state
    controller.set_seed(committed.seed + 1)
    edited = controller.state
    request = TerrainWorkflowRequest(controller.generation_state, GridSampling(9, 5))
    failures = []
    worker = TerrainWorkflowWorker(request)
    worker.failed.connect(failures.append)

    def fail_generation(*args, **kwargs):
        raise RuntimeError("synthetic generation failure")

    monkeypatch.setattr("ui.terrain_worker.generate_terrain", fail_generation)
    worker.run()

    assert len(failures) == 1
    assert controller.state == edited
    assert controller.state.seed == committed.seed + 1
    assert controller.state.terrain_result is None
    assert controller.terrain_result == terrain_a
    assert controller.terrain_generation_pending


@pytest.mark.parametrize("failing_stage", ("analysis", "minimap"))
def test_later_workflow_failure_preserves_committed_terrain(monkeypatch, failing_stage: str) -> None:
    controller = ProjectController(_workflow_state())
    terrain_a = generate_terrain(controller.state, sampling=GridSampling(9, 5))
    controller.replace_terrain(terrain_a)
    controller.set_seed(controller.state.seed + 1)
    request = TerrainWorkflowRequest(controller.generation_state, GridSampling(9, 5))
    failures = []
    worker = TerrainWorkflowWorker(request)
    worker.failed.connect(failures.append)

    def fail_analysis(*args, **kwargs):
        raise RuntimeError("analysis failure")

    def fail_minimap(*args, **kwargs):
        raise RuntimeError("minimap failure")

    if failing_stage == "analysis":
        monkeypatch.setattr("ui.terrain_worker.analyze_terrain", fail_analysis)
    else:
        monkeypatch.setattr("ui.terrain_worker.render_minimap", fail_minimap)

    worker.run()

    assert len(failures) == 1
    assert controller.terrain_result == terrain_a
    assert controller.terrain_generation_pending


def test_generated_snapshot_persists_with_project_state(tmp_path) -> None:
    controller = ProjectController(_workflow_state())
    terrain = generate_terrain(controller.state, sampling=GridSampling(9, 5))
    controller.replace_terrain(terrain)
    path = tmp_path / "generated.tgv2.json"

    save_project(controller.state, path)
    loaded = load_project(path)

    assert loaded.terrain_result == terrain
    assert np.array_equal(loaded.terrain_result.heightfield.values, terrain.heightfield.values)
    assert loaded.terrain_analysis_settings == controller.state.terrain_analysis_settings
    assert loaded.minimap_width_px == 48
    assert loaded.minimap_height_px == 24


def test_unsaved_generation_draft_is_not_persisted_and_reopens_clean(tmp_path) -> None:
    controller = ProjectController(_workflow_state())
    terrain = generate_terrain(controller.state, sampling=GridSampling(9, 5))
    controller.replace_terrain(terrain)
    path = tmp_path / "committed.tgv2.json"
    controller.save(path)

    controller.set_seed(controller.state.seed + 1)
    assert controller.terrain_generation_pending
    controller.open(path)

    assert controller.state.seed == 1337
    assert controller.terrain_result == terrain
    assert not controller.terrain_generation_pending
    assert not controller.dirty


def test_malformed_saved_terrain_metadata_is_rejected() -> None:
    from core import project_to_dict

    state = _workflow_state()
    terrain = generate_terrain(state, sampling=GridSampling(9, 5))
    payload = project_to_dict(replace(state, terrain_result=terrain))
    payload["terrain_result"]["metadata"]["min_height_hu"] += 1.0

    try:
        from core import project_from_dict

        project_from_dict(payload)
    except SerializationError as error:
        assert error.code in {"invalid_terrain_result", "invalid_project_state"}
    else:
        raise AssertionError("malformed terrain metadata was accepted")
