"""Unit tests for single-stack ProjectHistory, generation_inputs revisions, and DerivedViewCache."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from core import (
    AddManualProp,
    DEFAULT_MAX_HISTORY_DEPTH,
    GridSampling,
    ManualProp,
    MoveResource,
    ProjectHistory,
    SetMinimapSettings,
    SetSeed,
    SetTerrainAnalysisSettings,
    StructureKind,
    TerrainAnalysisSettings,
    TerrainStyle,
    generate_terrain,
)
from tests.fixtures.project import phase1_project
from ui import DerivedViewCache, ProjectController


def _base_state():
    base = phase1_project()
    return replace(
        base,
        terrain_settings=replace(
            base.terrain_settings,
            style=TerrainStyle.CANYON,
            terrain_height_hu=256.0,
            cover_density=2.0,
        ),
        minimap_width_px=48,
        minimap_height_px=24,
        terrain_analysis_settings=TerrainAnalysisSettings(max_slope_degrees=40.0),
    )


def test_project_controller_has_no_shadow_draft_stack_or_loose_view_caches() -> None:
    controller = ProjectController(_base_state())
    assert set(vars(controller)) == {
        "_history",
        "_view_cache",
        "_saved_state",
        "_project_path",
        "_document_revision",
        "_listeners",
    }
    assert isinstance(controller.history, ProjectHistory)
    assert isinstance(controller.view_cache, DerivedViewCache)


def test_interleaved_generating_and_non_generating_edits_share_one_timeline() -> None:
    """Case 1: Generating edit -> non-generating edit -> Undo -> Redo never split-brains."""

    controller = ProjectController(_base_state())
    terrain_0 = generate_terrain(controller.generation_state, sampling=GridSampling(9, 7))
    assert controller.attach_terrain_result(
        terrain_0,
        generation_revision=controller.generation_revision,
        generation_state=controller.generation_state,
    )
    s0 = controller.state
    gen_rev_0 = controller.generation_revision
    assert s0.terrain_result is terrain_0
    assert controller.history.undo_depth == 0

    # Step 1: Generating edit (seed + resource move) advances generation_revision and clears state.terrain_result
    controller.set_seed(s0.seed + 5)
    s1 = controller.state
    gen_rev_1 = controller.generation_revision
    assert gen_rev_1 != gen_rev_0
    assert s1.seed == s0.seed + 5
    assert s1.terrain_result is None
    # Display snapshot remains retained until regeneration finishes
    assert controller.terrain_result is terrain_0
    assert controller.terrain_generation_pending
    assert controller.history.undo_depth == 1

    # Step 2: Non-generating edit (Structure + ManualProp) operates on s1 directly, NOT under a draft
    placed_struct = controller.add_structure(StructureKind.BUNKER, 256.0, -256.0)
    placed_prop = controller.add_manual_prop("rock_large", -512.0, 512.0)
    s2 = controller.state
    assert controller.generation_revision == gen_rev_1  # generation_inputs revision unchanged!
    assert s2.seed == s0.seed + 5
    assert any(st.structure_id == placed_struct.structure_id for st in s2.structures)
    assert any(mp.prop_id == placed_prop.prop_id for mp in s2.manual_props)
    assert s2.terrain_result is None
    assert controller.history.undo_depth == 3

    # Undo 1: Reverts ManualProp first (strictly LIFO on the single stack)
    u1 = controller.undo()
    assert u1.seed == s0.seed + 5
    assert any(st.structure_id == placed_struct.structure_id for st in u1.structures)
    assert u1.manual_props == ()
    assert controller.terrain_generation_pending

    # Undo 2: Reverts Structure second
    u2 = controller.undo()
    assert u2 == s1
    assert u2.structures == ()
    assert controller.terrain_generation_pending

    # Undo 3: Reverts generating SetSeed back to s0 with fresh terrain_0
    u3 = controller.undo()
    assert u3 == s0
    assert u3.terrain_result is terrain_0
    assert not controller.terrain_generation_pending
    assert controller.generation_revision == gen_rev_0

    # Redo 1 -> 2 -> 3 replays exact timeline states in order
    assert controller.redo() == s1
    r2 = controller.redo()
    assert any(st.structure_id == placed_struct.structure_id for st in r2.structures)
    assert r2.manual_props == ()
    assert controller.redo() == s2
    assert controller.generation_revision == gen_rev_1
    assert controller.terrain_generation_pending


def test_async_terrain_commit_attaches_without_extra_undo_step_and_preserves_non_generating_edits() -> None:
    """Case 2: Matching generation_revision binds TerrainResult without adding an undo entry."""

    controller = ProjectController(_base_state())
    terrain_0 = generate_terrain(controller.generation_state, sampling=GridSampling(9, 7))
    controller.replace_terrain(terrain_0)
    s0 = controller.state

    # User edits a generation input -> worker captures snapshot & generation_revision
    controller.move_resource("resource-1", -1800.0, -900.0)
    worker_state = controller.generation_state
    worker_gen_rev = controller.generation_revision
    assert controller.history.undo_depth == 1
    assert controller.terrain_generation_pending

    # While worker runs asynchronously, user performs two non-generating edits
    prop = controller.add_manual_prop("rock_large", 320.0, 160.0)
    controller.set_minimap_settings(64, 32)
    assert controller.generation_revision == worker_gen_rev
    depth_before_commit = controller.history.undo_depth
    assert depth_before_commit == 3

    # Worker completes for worker_gen_rev
    terrain_1 = generate_terrain(worker_state, sampling=GridSampling(9, 7))
    committed = controller.attach_terrain_result(
        terrain_1,
        generation_revision=worker_gen_rev,
        generation_state=worker_state,
    )
    assert committed is True
    # No artificial undo step added!
    assert controller.history.undo_depth == depth_before_commit
    assert not controller.terrain_generation_pending
    assert controller.state.terrain_result is terrain_1
    # Compatible non-generating edits made while worker ran are 100% preserved
    assert any(p.prop_id == prop.prop_id for p in controller.state.manual_props)
    assert (controller.state.minimap_width_px, controller.state.minimap_height_px) == (64, 32)
    assert controller.minimap_result is not None
    assert controller.minimap_result.image.shape == (32, 64, 3)

    # Undoing the two non-generating edits keeps terrain_1 attached onto the matching generation revision
    after_undo_minimap = controller.undo()
    assert after_undo_minimap.terrain_result is terrain_1
    assert (after_undo_minimap.minimap_width_px, after_undo_minimap.minimap_height_px) == (48, 24)
    assert not controller.terrain_generation_pending

    after_undo_prop = controller.undo()
    assert after_undo_prop.terrain_result is terrain_1
    assert after_undo_prop.manual_props == ()
    assert not controller.terrain_generation_pending

    # Final Undo reverts MoveResource back to s0 with terrain_0
    assert controller.undo() == s0
    assert controller.state.terrain_result is terrain_0


def test_stale_terrain_result_is_discarded_after_newer_edit_or_undo() -> None:
    """Case 3: Outdated generation_revision results are silently discarded."""

    controller = ProjectController(_base_state())
    terrain_0 = generate_terrain(controller.generation_state, sampling=GridSampling(9, 7))
    controller.replace_terrain(terrain_0)
    s0 = controller.state

    # Worker A starts for seed + 1
    controller.set_seed(s0.seed + 1)
    req_state_a = controller.generation_state
    rev_a = controller.generation_revision
    terrain_a = generate_terrain(req_state_a, sampling=GridSampling(9, 7))

    # Scenario 3a: User makes a newer generating edit (seed + 2) before Worker A finishes
    controller.set_seed(s0.seed + 2)
    s2 = controller.state
    rev_b = controller.generation_revision
    assert rev_b != rev_a

    listeners_called = []
    controller.subscribe(lambda st, an: listeners_called.append(st))
    assert (
        controller.attach_terrain_result(
            terrain_a,
            generation_revision=rev_a,
            generation_state=req_state_a,
        )
        is False
    )
    assert controller.state is s2
    assert controller.state.seed == s0.seed + 2
    assert controller.state.terrain_result is None
    assert listeners_called == []

    # Scenario 3b: User undoes all the way back to s0, and stale Worker B (for seed + 2) arrives
    req_state_b = controller.generation_state
    terrain_b = generate_terrain(req_state_b, sampling=GridSampling(9, 7))
    controller.undo()
    controller.undo()
    assert controller.state == s0
    listeners_called.clear()

    assert (
        controller.attach_terrain_result(
            terrain_b,
            generation_revision=rev_b,
            generation_state=req_state_b,
        )
        is False
    )
    assert controller.state == s0
    assert controller.state.terrain_result is terrain_0
    assert listeners_called == []


def test_derived_view_cache_hits_on_same_revision_and_invalidates_on_state_transitions(monkeypatch) -> None:
    """Case 4: DerivedViewCache hits on matching revision and switches cleanly across Undo/Redo/Reset."""

    import ui.project_controller as pc_mod

    counts = {"analyze": 0, "minimap": 0, "sightlines": 0, "propose": 0}
    orig_analyze = pc_mod.analyze_terrain
    orig_minimap = pc_mod.render_minimap
    orig_sightlines = pc_mod.analyze_sightlines
    orig_propose = pc_mod.propose_props

    def counted_analyze(*args, **kwargs):
        counts["analyze"] += 1
        return orig_analyze(*args, **kwargs)

    def counted_minimap(*args, **kwargs):
        counts["minimap"] += 1
        return orig_minimap(*args, **kwargs)

    def counted_sightlines(*args, **kwargs):
        counts["sightlines"] += 1
        return orig_sightlines(*args, **kwargs)

    def counted_propose(*args, **kwargs):
        counts["propose"] += 1
        return orig_propose(*args, **kwargs)

    monkeypatch.setattr(pc_mod, "analyze_terrain", counted_analyze)
    monkeypatch.setattr(pc_mod, "render_minimap", counted_minimap)
    monkeypatch.setattr(pc_mod, "analyze_sightlines", counted_sightlines)
    monkeypatch.setattr(pc_mod, "propose_props", counted_propose)

    controller = ProjectController(_base_state())
    terrain_a = generate_terrain(controller.generation_state, sampling=GridSampling(9, 7))
    controller.replace_terrain(terrain_a)
    props_a = controller.prop_placements()
    analysis_a = controller.terrain_analysis
    minimap_a = controller.minimap_result
    assert counts == {"analyze": 1, "minimap": 1, "sightlines": 1, "propose": 1}

    # Repeated reads at the same revision are 100% cache hits
    assert controller.prop_placements() is props_a
    assert len(controller.props_for_edit()) == len(props_a)
    assert counts == {"analyze": 1, "minimap": 1, "sightlines": 1, "propose": 1}

    # Analysis-only edit recomputes only terrain_analysis; Undo hits cached analysis_a without recomputing!
    controller.set_terrain_analysis_settings(TerrainAnalysisSettings(max_slope_degrees=18.0))
    analysis_strict = controller.terrain_analysis
    assert analysis_strict != analysis_a
    assert counts == {"analyze": 2, "minimap": 1, "sightlines": 1, "propose": 1}

    controller.undo()
    assert controller.terrain_analysis is analysis_a
    assert counts == {"analyze": 2, "minimap": 1, "sightlines": 1, "propose": 1}

    controller.redo()
    assert controller.terrain_analysis is analysis_strict
    assert counts == {"analyze": 2, "minimap": 1, "sightlines": 1, "propose": 1}
    controller.undo()  # back to base_state with terrain_a

    # Manual prop edit updates prop_placements/props_for_edit without recomputing base_props/analysis/minimap
    added = controller.add_manual_prop("rock_large", 128.0, -128.0)
    props_with_manual = controller.prop_placements()
    assert any(p.placement_id == added.prop_id for p in props_with_manual)
    assert counts == {"analyze": 2, "minimap": 1, "sightlines": 1, "propose": 1}

    # Undo/Redo of manual prop never returns stale prop placements
    controller.undo()
    assert controller.prop_placements() == props_a
    assert all(p.placement_id != added.prop_id for p in controller.prop_placements())
    controller.redo()
    assert controller.prop_placements() == props_with_manual

    # New generation revision + Undo/Redo switches minimap/analysis/props atomically
    controller.set_seed(controller.state.seed + 9)
    terrain_b = generate_terrain(controller.generation_state, sampling=GridSampling(9, 7))
    controller.replace_terrain(terrain_b)
    minimap_b = controller.minimap_result
    assert minimap_b is not minimap_a

    controller.undo()
    assert controller.terrain_result is terrain_a
    assert np.array_equal(controller.minimap_result.image, minimap_a.image)
    controller.redo()
    assert controller.terrain_result is terrain_b
    assert np.array_equal(controller.minimap_result.image, minimap_b.image)

    # new_project() resets all retained terrain and derived views cleanly
    controller.new_project(_base_state())
    assert controller.terrain_result is None
    assert controller.terrain_analysis is None
    assert controller.minimap_result is None
    assert controller.sightlines is None
    assert not controller.has_cached_base_props()
    assert not controller.terrain_generation_pending


def test_project_history_enforces_max_depth_200_and_custom_bounds() -> None:
    """Case 5: Default max_depth=200 caps undo growth cleanly."""

    history = ProjectHistory(_base_state())
    assert history.max_depth == DEFAULT_MAX_HISTORY_DEPTH == 200

    for step in range(1, 235):
        history.execute(SetSeed(step))

    assert history.state.seed == 234
    assert history.undo_depth == 200

    steps_undone = 0
    while history.can_undo:
        history.undo()
        steps_undone += 1

    assert steps_undone == 200
    # 234 - 200 = seed 34 is the oldest retained before-state
    assert history.state.seed == 34
    assert not history.can_undo
    assert history.redo_depth == 200

    # Also verify non-generating commands and invalid max_depth guard
    small = ProjectHistory(_base_state(), max_depth=3)
    for idx in range(5):
        small.execute(AddManualProp(ManualProp(f"p-{idx}", "rock_large", float(idx * 64), 0.0)))
    assert small.undo_depth == 3

    with pytest.raises(ValueError, match="max_depth"):
        ProjectHistory(_base_state(), max_depth=0)
    with pytest.raises(ValueError, match="max_depth"):
        ProjectHistory(_base_state(), max_depth=True)
