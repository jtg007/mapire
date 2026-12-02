"""Wave 1 regression tests: caching, dirty-flags, incremental appearance, and determinism."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from core import (
    ManualProp,
    SetGeneratedPropOverride,
    TerrainAnalysisSettings,
    generate_terrain,
    load_project,
)
from core.props import PROP_KINDS, PropSettings, all_prop_placements
from source import build_empires_starter_document, build_vmf_document, resolve_gui_export_settings
from source.skybox_assets import gui_starter_profile
from source.terrain_appearance import AppearanceImage, composite_props_on_appearance, render_terrain_appearance
from tests.test_canyon_shaping import EXAMPLE
from tests.test_terrain_appearance import _FakeTextures
from ui.appearance_worker import AppearanceRequest, AppearanceWorker
from ui.main_window import MainWindow
from ui.project_controller import ProjectController
from ui.terrain_worker import TerrainWorkflowRequest, TerrainWorkflowWorker


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _run_canyon_worker():
    state = load_project(EXAMPLE)
    request = TerrainWorkflowRequest(state)
    results = []
    worker = TerrainWorkflowWorker(request)
    worker.succeeded.connect(results.append)
    worker.run()
    assert len(results) == 1
    return state, results[0]


def test_canyon_worker_prop_placements_terrain_and_exports_match_headless_exactly():
    state, wf_result = _run_canyon_worker()
    headless_terrain = generate_terrain(state)
    assert np.array_equal(wf_result.terrain.heightfield.values, headless_terrain.heightfield.values)

    controller = ProjectController(state)
    controller.commit_terrain_workflow(
        state,
        wf_result.terrain,
        terrain_analysis=wf_result.analysis,
        minimap_result=wf_result.minimap,
        sightlines=wf_result.sightlines,
        base_props=wf_result.base_props,
    )

    profile = gui_starter_profile(controller.state)
    prop_settings = PropSettings(density=float(profile.prop_density), seed_offset=int(profile.prop_seed_offset))
    assert controller.prop_placements() == all_prop_placements(
        controller.state, controller.terrain_result.heightfield, prop_settings
    )

    # Manual prop add + move
    added = controller.add_manual_prop("rock_large", 120.0, -240.0, yaw_degrees=45.0)
    assert controller.prop_placements() == all_prop_placements(
        controller.state, controller.terrain_result.heightfield, prop_settings
    )
    controller.move_manual_prop(added.prop_id, 256.0, 128.0)
    assert controller.prop_placements() == all_prop_placements(
        controller.state, controller.terrain_result.heightfield, prop_settings
    )

    # Generated prop override: move and delete
    gen_prop = next(
        p for p in controller.props_for_edit() if p.prop_id.startswith("generated:") and p.kind_id == "tree"
    )
    moved_gen = replace(gen_prop, x=gen_prop.x + 64.0, y=gen_prop.y - 64.0)
    controller.execute(SetGeneratedPropOverride(gen_prop.prop_id, moved_gen))
    assert controller.prop_placements() == all_prop_placements(
        controller.state, controller.terrain_result.heightfield, prop_settings
    )
    controller.execute(SetGeneratedPropOverride(gen_prop.prop_id, None))
    assert controller.prop_placements() == all_prop_placements(
        controller.state, controller.terrain_result.heightfield, prop_settings
    )

    # Undo restores exact placements too
    controller.undo()
    assert controller.prop_placements() == all_prop_placements(
        controller.state, controller.terrain_result.heightfield, prop_settings
    )

    # D-096 / export determinism check on base state
    state_headless = replace(state, terrain_result=headless_terrain)
    state_worker = replace(state, terrain_result=wf_result.terrain)
    base_doc_a = build_vmf_document(
        state_headless, headless_terrain, resolve_gui_export_settings(state_headless, headless_terrain)
    )
    base_doc_b = build_vmf_document(
        state_worker, wf_result.terrain, resolve_gui_export_settings(state_worker, wf_result.terrain)
    )
    assert base_doc_a == base_doc_b
    starter_a = build_empires_starter_document(state_headless, headless_terrain, gui_starter_profile(state_headless))
    starter_b = build_empires_starter_document(state_worker, wf_result.terrain, gui_starter_profile(state_worker))
    assert starter_a.require_document() == starter_b.require_document()


def test_controller_caches_base_props_and_uses_dirty_flags(monkeypatch):
    state, wf_result = _run_canyon_worker()
    controller = ProjectController(state)
    controller.commit_terrain_workflow(
        state,
        wf_result.terrain,
        terrain_analysis=wf_result.analysis,
        minimap_result=wf_result.minimap,
        sightlines=wf_result.sightlines,
        base_props=wf_result.base_props,
    )
    assert controller.has_cached_base_props()

    calls = {"propose": 0, "analyze_terrain": 0, "render_minimap": 0}
    import ui.project_controller as pc_mod

    orig_propose = pc_mod.propose_props
    orig_analyze = pc_mod.analyze_terrain
    orig_minimap = pc_mod.render_minimap

    def counted_propose(*args, **kwargs):
        calls["propose"] += 1
        return orig_propose(*args, **kwargs)

    def counted_analyze(*args, **kwargs):
        calls["analyze_terrain"] += 1
        return orig_analyze(*args, **kwargs)

    def counted_minimap(*args, **kwargs):
        calls["render_minimap"] += 1
        return orig_minimap(*args, **kwargs)

    monkeypatch.setattr(pc_mod, "propose_props", counted_propose)
    monkeypatch.setattr(pc_mod, "analyze_terrain", counted_analyze)
    monkeypatch.setattr(pc_mod, "render_minimap", counted_minimap)

    # 1. props_for_edit hits pre-seeded cache
    _ = controller.props_for_edit()
    assert calls == {"propose": 0, "analyze_terrain": 0, "render_minimap": 0}

    # 2. Manual prop add & move skip propose_props, analyze_terrain, and render_minimap
    added = controller.add_manual_prop("rock_large", 64.0, 64.0)
    controller.move_manual_prop(added.prop_id, 128.0, 96.0)
    _ = controller.props_for_edit()
    assert calls == {"propose": 0, "analyze_terrain": 0, "render_minimap": 0}

    # 3. Slope threshold edit recomputes analyze_terrain only
    controller.set_terrain_analysis_settings(TerrainAnalysisSettings(max_slope_degrees=32.0))
    assert calls == {"propose": 0, "analyze_terrain": 1, "render_minimap": 0}

    # 4. Minimap size edit recomputes render_minimap only
    controller.set_minimap_settings(128, 128)
    assert calls == {"propose": 0, "analyze_terrain": 1, "render_minimap": 1}

    # 5. Explicit recompute forces refresh
    controller.recompute_terrain_analysis()
    assert calls == {"propose": 0, "analyze_terrain": 2, "render_minimap": 2}


def test_incremental_prop_composite_and_debounce_in_main_window(app, monkeypatch, tmp_path):
    state, wf_result = _run_canyon_worker()
    profile = gui_starter_profile(state)
    clean_image = render_terrain_appearance(
        replace(state, terrain_settings=replace(state.terrain_settings, cover_density=0.0)),
        wf_result.terrain,
        _FakeTextures(),
        replace(profile, prop_density=0.0),
        longest_side_px=256,
        include_clean_rgb=True,
    )
    assert clean_image.rgb_without_props is not None

    # Direct composite_props_on_appearance check: paints props without altering clean base
    base_copy = clean_image.rgb_without_props.copy()
    composited = composite_props_on_appearance(
        state,
        wf_result.terrain,
        profile,
        base_copy,
        placements=wf_result.base_props,
    )
    assert composited.rgb_without_props is not None
    assert np.array_equal(composited.rgb_without_props, clean_image.rgb_without_props)
    assert not np.array_equal(composited.rgb, clean_image.rgb_without_props)

    # MainWindow integration: same_base prop move uses composite_props_on_appearance, not render_terrain_appearance
    game_dir = tmp_path / "empires"
    game_dir.mkdir()
    (game_dir / "gameinfo.txt").touch()

    calls = {"full_render": 0, "composite": 0, "last_has_base_rgb": False, "last_has_placements": False}
    import ui.appearance_worker as aw_mod

    def fake_full_render(st, terrain, tex, prof, *, longest_side_px=2048, include_clean_rgb=False, placements=None):
        calls["full_render"] += 1
        return AppearanceImage(
            composited.rgb.copy(),
            terrain.heightfield.world_width_hu,
            terrain.heightfield.world_height_hu,
            (),
            clean_image.rgb_without_props.copy(),
        )

    def fake_composite(st, terrain, prof, base_rgb, *, placements=None):
        calls["composite"] += 1
        calls["last_has_base_rgb"] = base_rgb is not None
        calls["last_has_placements"] = placements is not None
        return composite_props_on_appearance(st, terrain, prof, base_rgb, placements=placements)

    monkeypatch.setattr(aw_mod, "game_texture_source", lambda path: path)
    monkeypatch.setattr(aw_mod, "render_terrain_appearance", fake_full_render)
    monkeypatch.setattr(aw_mod, "composite_props_on_appearance", fake_composite)

    controller = ProjectController(state)
    controller.commit_terrain_workflow(
        state,
        wf_result.terrain,
        terrain_analysis=wf_result.analysis,
        minimap_result=wf_result.minimap,
        sightlines=wf_result.sightlines,
        base_props=wf_result.base_props,
    )
    window = MainWindow(controller, game_dir=game_dir)
    window._confirm_discard_if_dirty = lambda: True
    try:
        assert 100 <= window._auto_regen_timer.interval() <= 120
        window.wait_for_appearance()
        assert calls["full_render"] == 1
        assert calls["composite"] == 0

        mp = controller.add_manual_prop("rock_large", 0.0, 0.0)
        window.wait_for_appearance()
        controller.move_manual_prop(mp.prop_id, 200.0, 150.0)
        window.wait_for_appearance()
        assert calls["full_render"] == 1
        assert calls["composite"] == 2
        assert calls["last_has_base_rgb"]
        assert calls["last_has_placements"]
    finally:
        window.close()
