"""Wave 2 regression tests: staged Stage A/B pipeline, generation_id cancellation, appearance tile cache, progressive 1024->2048, and renderer protocol."""

from __future__ import annotations

from dataclasses import replace
from threading import Event
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from core import (
    GridSampling,
    SetSkybox,
    SkyboxSettings,
    TextureSettings,
    generate_terrain,
    load_project,
)
from core.texture_settings import TextureSlots
from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE
from source.terrain_appearance import (
    AppearanceImage,
    AppearanceRenderer,
    BlendMaterial,
    SoftwareAppearanceRenderer,
    Texture,
    appearance_tile_cache_stats,
    clear_appearance_tile_cache,
    render_terrain_appearance,
)
from tests.test_canyon_shaping import EXAMPLE
from tests.test_terrain_appearance import _FakeTextures
from ui.appearance_worker import AppearanceRequest, AppearanceWorker
from ui.main_window import APPEARANCE_FULL_PX, APPEARANCE_PREVIEW_PX, MainWindow
from ui.project_controller import ProjectController
from ui.terrain_worker import (
    TerrainStageAResult,
    TerrainWorkflowRequest,
    TerrainWorkflowWorker,
)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _wait_until(app, predicate, timeout_s: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


def test_auto_regen_timer_interval_is_in_100_to_120_ms_range(app):
    window = MainWindow(ProjectController(load_project(EXAMPLE)))
    window._confirm_discard_if_dirty = lambda: True
    try:
        interval = window._auto_regen_timer.interval()
        assert 100 <= interval <= 120
    finally:
        window.close()


def test_stage_a_commits_before_stage_b_without_main_thread_analysis_or_duplicate_undo(app, monkeypatch):
    state = load_project(EXAMPLE)
    controller = ProjectController(state)
    initial_terrain = generate_terrain(state, sampling=GridSampling(17, 13))
    controller.commit_terrain_workflow(state, initial_terrain)
    state_before = controller.state

    # Make a draft edit so regeneration has a clear undo target.
    controller.set_seed(state.seed + 1)
    assert controller.terrain_generation_pending

    stage_b_started = Event()
    release_stage_b = Event()
    ui_sync_calls = {"analyze_terrain": 0, "analyze_sightlines": 0, "render_minimap": 0, "propose_props": 0}

    import ui.project_controller as pc_mod
    import ui.terrain_worker as tw_mod

    orig_pc_analyze = pc_mod.analyze_terrain
    orig_pc_sightlines = pc_mod.analyze_sightlines
    orig_pc_minimap = pc_mod.render_minimap
    orig_pc_props = pc_mod.propose_props
    orig_tw_analyze = tw_mod.analyze_terrain

    def counted_pc_analyze(*args, **kwargs):
        ui_sync_calls["analyze_terrain"] += 1
        return orig_pc_analyze(*args, **kwargs)

    def counted_pc_sightlines(*args, **kwargs):
        ui_sync_calls["analyze_sightlines"] += 1
        return orig_pc_sightlines(*args, **kwargs)

    def counted_pc_minimap(*args, **kwargs):
        ui_sync_calls["render_minimap"] += 1
        return orig_pc_minimap(*args, **kwargs)

    def counted_pc_props(*args, **kwargs):
        ui_sync_calls["propose_props"] += 1
        return orig_pc_props(*args, **kwargs)

    def gated_tw_analyze(*args, **kwargs):
        stage_b_started.set()
        assert release_stage_b.wait(5.0), "test timed out waiting to release Stage B"
        return orig_tw_analyze(*args, **kwargs)

    monkeypatch.setattr(pc_mod, "analyze_terrain", counted_pc_analyze)
    monkeypatch.setattr(pc_mod, "analyze_sightlines", counted_pc_sightlines)
    monkeypatch.setattr(pc_mod, "render_minimap", counted_pc_minimap)
    monkeypatch.setattr(pc_mod, "propose_props", counted_pc_props)
    monkeypatch.setattr(tw_mod, "analyze_terrain", gated_tw_analyze)

    window = MainWindow(controller)
    window._confirm_discard_if_dirty = lambda: True
    window.resize(900, 640)
    window.show()
    app.processEvents()
    # Reset counts after the initial pre-Stage-A paint of initial_terrain.
    for key in ui_sync_calls:
        ui_sync_calls[key] = 0
    try:
        window._generate_terrain()
        assert stage_b_started.wait(5.0)
        # Stage A must commit the new terrain BEFORE Stage B finishes.
        assert _wait_until(
            app,
            lambda: controller.terrain_result is not None and controller.terrain_result is not initial_terrain,
        )
        stage_a_terrain = controller.terrain_result
        assert window._generation_running
        assert controller.terrain_views_pending
        assert controller.terrain_analysis is None
        assert controller.minimap_result is None
        assert controller.sightlines is None
        assert not controller.has_cached_base_props()

        # Paint MapEditor while Stage B is still pending -> MUST NOT run sync analysis/props on UI thread.
        window.map_editor.grab()
        assert ui_sync_calls == {
            "analyze_terrain": 0,
            "analyze_sightlines": 0,
            "render_minimap": 0,
            "propose_props": 0,
        }

        # Release Stage B -> attaches views on the SAME history step.
        release_stage_b.set()
        assert _wait_until(app, lambda: not window._generation_running)
        assert controller.terrain_result is stage_a_terrain
        assert not controller.terrain_views_pending
        assert controller.terrain_analysis is not None
        assert controller.minimap_result is not None
        assert controller.sightlines is not None
        assert controller.has_cached_base_props()
        assert ui_sync_calls == {
            "analyze_terrain": 0,
            "analyze_sightlines": 0,
            "render_minimap": 0,
            "propose_props": 0,
        }

        # Single Undo reverts BOTH Stage A and Stage B back to state_before (no duplicate history step!).
        undone = controller.undo()
        assert undone == state_before
        assert controller.terrain_result is initial_terrain
    finally:
        release_stage_b.set()
        window.close()


def test_stale_generation_id_discards_stage_b_and_cancel_event_aborts_worker(app, monkeypatch):
    state = load_project(EXAMPLE)
    cancel_event = Event()
    steps_called: list[str] = []

    import ui.terrain_worker as tw_mod

    orig_generate = tw_mod.generate_terrain
    orig_analyze = tw_mod.analyze_terrain

    def wrapped_generate(*args, **kwargs):
        steps_called.append("generate")
        return orig_generate(*args, **kwargs)

    def wrapped_analyze(*args, **kwargs):
        steps_called.append("analyze")
        cancel_event.set()  # cancel mid-Stage B!
        return orig_analyze(*args, **kwargs)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("cancelled Stage B should not run subsequent steps")

    monkeypatch.setattr(tw_mod, "generate_terrain", wrapped_generate)
    monkeypatch.setattr(tw_mod, "analyze_terrain", wrapped_analyze)
    monkeypatch.setattr(tw_mod, "analyze_sightlines", fail_if_called)
    monkeypatch.setattr(tw_mod, "render_minimap", fail_if_called)
    monkeypatch.setattr(tw_mod, "propose_props", fail_if_called)

    request = TerrainWorkflowRequest(state, GridSampling(17, 13), generation_id=42, cancel_event=cancel_event)
    stage_a_seen: list[TerrainStageAResult] = []
    succeeded_seen = []
    failed_seen = []
    finished_seen = []

    worker = TerrainWorkflowWorker(request)
    worker.terrain_ready.connect(stage_a_seen.append)
    worker.succeeded.connect(succeeded_seen.append)
    worker.failed.connect(failed_seen.append)
    worker.finished.connect(lambda: finished_seen.append(True))
    worker.run()

    assert steps_called == ["generate", "analyze"]
    assert len(stage_a_seen) == 1
    assert stage_a_seen[0].request.generation_id == 42
    assert succeeded_seen == []
    assert failed_seen == []
    assert finished_seen == [True]

    # Also verify MainWindow discards stale generation_id Stage-A/B payloads cleanly.
    controller = ProjectController(state)
    window = MainWindow(controller)
    window._confirm_discard_if_dirty = lambda: True
    try:
        window._generation_id = 10
        window._generation_thread = object()  # simulate active slot guard
        stale_req = TerrainWorkflowRequest(state, GridSampling(17, 13), generation_id=9)
        window._terrain_bridge.on_stage_a_ready(TerrainStageAResult(stale_req, stage_a_seen[0].terrain))
        assert controller.terrain_result is None
    finally:
        window._generation_thread = None
        window.close()


def test_base_texture_tile_cache_hits_and_misses_accurately():
    clear_appearance_tile_cache()
    state = replace(
        load_project(EXAMPLE),
        terrain_settings=replace(
            load_project(EXAMPLE).terrain_settings,
            cover_density=0.0,
            route_track_width_hu=0.0,
        ),
    )
    terrain = generate_terrain(state, sampling=GridSampling(33, 25))
    profile = replace(DEFAULT_EMPIRES_STARTER_PROFILE, prop_density=0.0)
    textures = _FakeTextures()

    # 1. First render at 256px: misses tile cache and populates base (+ path) layers.
    first = render_terrain_appearance(state, terrain, textures, profile, longest_side_px=256)
    hits_1, misses_1, count_1 = appearance_tile_cache_stats()
    tex_calls_after_first = len(textures.requested)
    assert hits_1 == 0
    assert misses_1 >= 2
    assert count_1 == misses_1

    # 2. Second render with same materials & size: hits cache and makes ZERO texture() calls!
    second = render_terrain_appearance(state, terrain, textures, profile, longest_side_px=256)
    hits_2, misses_2, _ = appearance_tile_cache_stats()
    assert hits_2 == misses_1
    assert misses_2 == misses_1
    assert len(textures.requested) == tex_calls_after_first
    assert np.array_equal(first.rgb, second.rgb)

    # 3. Different output size (128px): misses cache and adds new entries.
    _third = render_terrain_appearance(state, terrain, textures, profile, longest_side_px=128)
    hits_3, misses_3, _ = appearance_tile_cache_stats()
    assert misses_3 > misses_2
    assert hits_3 == hits_2

    # 4. Different material override: misses cache.
    custom_mat_state = replace(
        state,
        textures=TextureSettings(
            slots=TextureSlots(main_material="custom/alt_grass_rock"),
        ),
    )
    _fourth = render_terrain_appearance(custom_mat_state, terrain, textures, profile, longest_side_px=256)
    _hits_4, misses_4, _ = appearance_tile_cache_stats()
    assert misses_4 > misses_3


def test_progressive_1024_to_2048_rendering_and_cancellation_on_new_edit(app, monkeypatch, tmp_path):
    state = load_project(EXAMPLE)
    terrain = generate_terrain(state, sampling=GridSampling(17, 13))
    controller = ProjectController(state)
    controller.commit_terrain_workflow(state, terrain)

    game_dir = tmp_path / "empires"
    game_dir.mkdir()
    (game_dir / "gameinfo.txt").touch()

    requested_sizes: list[int] = []
    block_2048 = Event()
    release_2048 = Event()
    second_2048_started = Event()

    def fake_render(st, terr, tex, prof, *, longest_side_px=2048, include_clean_rgb=False, placements=None):
        requested_sizes.append(longest_side_px)
        w = int(longest_side_px)
        h = max(2, int(round(w * terr.heightfield.world_height_hu / terr.heightfield.world_width_hu)))
        if longest_side_px == APPEARANCE_FULL_PX and len(requested_sizes) == 2:
            block_2048.set()
            release_2048.wait(5.0)
        elif longest_side_px == APPEARANCE_FULL_PX and len(requested_sizes) > 2:
            second_2048_started.set()
        val = 90 if longest_side_px == APPEARANCE_PREVIEW_PX else 180
        rgb = np.full((h, w, 3), val, dtype=np.uint8)
        return AppearanceImage(rgb, terr.heightfield.world_width_hu, terr.heightfield.world_height_hu, (), rgb.copy())

    monkeypatch.setattr("ui.appearance_worker.game_texture_source", lambda path: path)
    monkeypatch.setattr("ui.appearance_worker.render_terrain_appearance", fake_render)

    window = MainWindow(controller, game_dir=game_dir)
    window._confirm_discard_if_dirty = lambda: True
    try:
        # 1. Initial render runs 1024px first, displays it, then automatically starts 2048px upgrade.
        assert _wait_until(app, block_2048.is_set), "2048px progressive upgrade did not start after 1024px preview"
        assert requested_sizes == [APPEARANCE_PREVIEW_PX, APPEARANCE_FULL_PX]
        assert window.map_editor.showing_game_look
        assert window.map_editor.appearance_qimage.width() == APPEARANCE_PREVIEW_PX

        # 2. A newer skybox edit while 2048px is running cancels/discards the stale 2048px and re-runs 1024 -> 2048!
        sky = SkyboxSettings("sky.hdr", "b" * 64, "sky_cancel_test")
        controller.execute(SetSkybox(sky))
        release_2048.set()
        window.wait_for_appearance()
        assert second_2048_started.is_set()
        assert requested_sizes == [
            APPEARANCE_PREVIEW_PX,
            APPEARANCE_FULL_PX,
            APPEARANCE_PREVIEW_PX,
            APPEARANCE_FULL_PX,
        ]
        assert window.map_editor.showing_game_look
        assert window.map_editor.appearance_qimage.width() == APPEARANCE_FULL_PX
    finally:
        release_2048.set()
        window.close()


def test_pluggable_appearance_renderer_protocol_contract(tmp_path):
    state = load_project(EXAMPLE)
    terrain = generate_terrain(state, sampling=GridSampling(17, 13))
    game_dir = tmp_path / "empires"
    game_dir.mkdir()
    (game_dir / "gameinfo.txt").touch()

    # Default SoftwareAppearanceRenderer conforms to AppearanceRenderer.
    sw_renderer: AppearanceRenderer = SoftwareAppearanceRenderer(max_cached_layers=8)
    img = sw_renderer.render(
        state,
        terrain,
        _FakeTextures(),
        replace(DEFAULT_EMPIRES_STARTER_PROFILE, prop_density=0.0),
        longest_side_px=128,
        include_clean_rgb=True,
    )
    assert img.rgb.shape[1] == 128
    assert img.rgb_without_props is not None

    # Custom pluggable renderer injected into AppearanceWorker.
    calls: list[str] = []

    class _CustomRenderer:
        def render(self, st, terr, tex, prof, *, longest_side_px=2048, include_clean_rgb=False, placements=None):
            calls.append(f"render:{longest_side_px}")
            rgb = np.full((16, 32, 3), 77, dtype=np.uint8)
            return AppearanceImage(rgb, terr.heightfield.world_width_hu, terr.heightfield.world_height_hu, (), rgb.copy())

        def composite_props(self, st, terr, prof, base_rgb, *, placements=None):
            calls.append("composite")
            return AppearanceImage(base_rgb.copy(), terr.heightfield.world_width_hu, terr.heightfield.world_height_hu, (), base_rgb.copy())

    custom: AppearanceRenderer = _CustomRenderer()
    results = []
    # Use base_rgb path to avoid touching VPKs while exercising custom renderer in AppearanceWorker.
    base = np.full((16, 32, 3), 55, dtype=np.uint8)
    worker = AppearanceWorker(
        AppearanceRequest(state, terrain, game_dir, longest_side_px=1024, base_rgb=base, generation_id=1),
        renderer=custom,
    )
    worker.succeeded.connect(results.append)
    worker.run()
    assert calls == ["composite"]
    assert len(results) == 1
    assert results[0].qimage is not None
    assert results[0].qimage.width() == 32
    assert results[0].qimage.height() == 16


def test_props_ready_emits_before_sightlines_and_combine_alpha_matches_exact_sampling(monkeypatch):
    from core import HeightField
    from source.displacement.alpha import combine_alpha_masks

    # Vectorized combine_alpha_masks matches exact bilinear sample_world on differing grids
    a = HeightField(np.linspace(0.0, 0.8, 17 * 13).reshape(13, 17), 1000.0, 800.0)
    b = HeightField(np.sin(np.linspace(0.0, 3.0, 9 * 7)).reshape(7, 9) * 0.5 + 0.5, 1000.0, 800.0)
    fast = combine_alpha_masks(a, b)
    xs = np.linspace(-500.0, 500.0, 17)
    ys = np.linspace(-400.0, 400.0, 13)
    ref = np.clip(
        np.maximum(a.values, np.array([[b.sample_world(float(x), float(y)) for x in xs] for y in ys])),
        0.0,
        1.0,
    )
    assert np.allclose(fast.values, ref, atol=1e-14)

    # TerrainWorkflowWorker emits props_ready before analyze_sightlines executes
    import ui.terrain_worker as tw_mod

    order: list[str] = []
    orig_sightlines = tw_mod.analyze_sightlines

    def tracked_sightlines(*args, **kwargs):
        order.append("sightlines")
        return orig_sightlines(*args, **kwargs)

    monkeypatch.setattr(tw_mod, "analyze_sightlines", tracked_sightlines)
    state = load_project(EXAMPLE)
    worker = TerrainWorkflowWorker(TerrainWorkflowRequest(state, GridSampling(17, 13)))
    worker.terrain_ready.connect(lambda _res: order.append("terrain_ready"))
    worker.props_ready.connect(lambda _res: order.append("props_ready"))
    worker.succeeded.connect(lambda _res: order.append("succeeded"))
    worker.run()
    assert order == ["terrain_ready", "props_ready", "sightlines", "succeeded"]


def test_map_editor_holds_last_frame_while_pending_and_crossfades_on_new_appearance(app):
    state = load_project(EXAMPLE)
    terrain_a = generate_terrain(state, sampling=GridSampling(17, 13))
    terrain_b = generate_terrain(replace(state, seed=state.seed + 1), sampling=GridSampling(17, 13))
    controller = ProjectController(replace(state, terrain_result=terrain_a))
    window = MainWindow(controller)
    window._confirm_discard_if_dirty = lambda: True
    window.resize(800, 560)
    window.show()
    app.processEvents()
    try:
        editor = window.map_editor
        rgb_a = np.full((64, 96, 3), 40, dtype=np.uint8)
        rgb_b = np.full((64, 96, 3), 180, dtype=np.uint8)
        editor.set_terrain_appearance(rgb_a, terrain_a)
        assert editor.showing_game_look
        editor.grab()

        # Enter pending state before clearing appearance source -> previous pixmap is held
        editor.set_appearance_pending(True)
        editor.set_terrain_appearance(None, None)
        assert not editor.showing_game_look
        assert editor._held_appearance_pixmap is not None
        editor.grab()

        # Delivering new appearance starts smooth crossfade from held frame
        editor.set_terrain_appearance(rgb_b, terrain_b)
        assert editor._held_appearance_pixmap is None
        assert editor._fade_from_pixmap is not None
        assert editor._fade_timer.isActive()
        # Let crossfade complete cleanly
        assert _wait_until(app, lambda: not editor._fade_timer.isActive() and editor._fade_from_pixmap is None, timeout_s=2.0)
        assert editor._fade_progress == 1.0
    finally:
        window.close()
