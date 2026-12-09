"""Tests for D-159: Random button, landscape-aware random layouts, verified seed selection & Islands variety."""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pytest

from core import (
    ACTIVE_LANDSCAPE_STYLES,
    GridSampling,
    ReplaceLayout,
    TerrainStyle,
    analyze_layout,
    generate_random_layout,
    generate_terrain,
    has_layout,
    layout_signature,
    load_project,
    pick_random_variant,
)
from tests.test_canyon_shaping import EXAMPLE
from ui.project_controller import ProjectController, new_project_state
from ui.simple_mode import LOOKS, MAP_SIZES


def _empty_state_for_look(look_key: str, width_hu: float = 22528.0, height_hu: float = 16384.0):
    look = next(item for item in LOOKS if item.key == look_key)
    base = new_project_state(map_width_hu=width_hu, map_height_hu=height_hu)
    ts = replace(
        base.terrain_settings,
        style=look.style,
        wall_shape=look.wall_shape,
        variation=look.variation,
        terrain_height_hu=look.default_height_hu,
        **dict(look.shaping),
        **dict(look.extra_settings),
    )
    return replace(base, terrain_settings=ts, terrain_result=None)


@pytest.mark.parametrize("look", LOOKS, ids=lambda l: l.key)
@pytest.mark.parametrize("size", MAP_SIZES, ids=lambda s: s[0])
def test_random_layout_is_deterministic_valid_symmetric_and_redundant(look, size) -> None:
    _title, width_hu, height_hu = size
    empty = _empty_state_for_look(look.key, width_hu, height_hu)
    assert not has_layout(empty)

    first = generate_random_layout(empty, 345678)
    second = generate_random_layout(empty, 345678)
    assert first == second
    assert has_layout(first)
    assert first.be_base is not None and first.nf_base is not None
    assert len(first.resources) >= 2
    assert len(first.routes) >= 4

    # Symmetry check: Coast uses mirror-X symmetry, others use point symmetry.
    if look.style is TerrainStyle.COAST:
        assert first.be_base.x == pytest.approx(-first.nf_base.x, abs=0.2)
        assert first.be_base.y == pytest.approx(first.nf_base.y, abs=0.2)
    else:
        assert first.be_base.x == pytest.approx(-first.nf_base.x, abs=0.2)
        assert first.be_base.y == pytest.approx(-first.nf_base.y, abs=0.2)

    analysis = analyze_layout(first)
    assert analysis.connectivity.base_connectivity is True
    assert analysis.route_redundancy.edge_disjoint_paths_be_nf >= 2
    assert all(r.be_reachable and r.nf_reachable for r in analysis.resources)


@pytest.mark.parametrize("look", LOOKS, ids=lambda l: l.key)
def test_pick_random_variant_on_empty_map_creates_playable_verified_variant(look) -> None:
    empty = _empty_state_for_look(look.key)
    result = pick_random_variant(empty, start_seed=246810)
    assert result.layout_generated is True
    assert result.seed != empty.seed
    assert result.verification.passed is True
    assert result.verification.terrain_connected is True
    assert result.verification.unreachable_resource_count == 0
    assert result.verification.pads_dry is True
    if look.style is TerrainStyle.ISLANDS:
        assert result.verification.water_fraction is not None
        assert 0.24 <= result.verification.water_fraction <= 0.84
    elif look.style is TerrainStyle.COAST:
        assert result.verification.water_fraction is not None
        assert 0.10 <= result.verification.water_fraction <= 0.62


@pytest.mark.parametrize("style", ACTIVE_LANDSCAPE_STYLES, ids=lambda s: s.value)
def test_pick_random_variant_preserves_existing_user_layout(style: TerrainStyle) -> None:
    base = load_project(EXAMPLE)
    state = replace(
        base,
        terrain_result=None,
        terrain_settings=replace(base.terrain_settings, style=style),
    )
    before_sig = layout_signature(state)
    result = pick_random_variant(state, start_seed=515151)
    assert result.layout_generated is False
    assert result.seed != state.seed
    assert layout_signature(result.state) == before_sig
    assert result.verification.passed is True
    assert result.verification.terrain_connected is True
    assert result.verification.unreachable_resource_count == 0


def test_islands_produces_meaningful_seed_variation() -> None:
    base = load_project(EXAMPLE)
    islands_state = replace(
        base,
        terrain_result=None,
        terrain_settings=replace(base.terrain_settings, style=TerrainStyle.ISLANDS, terrain_height_hu=1152.0),
    )
    h1 = generate_terrain(replace(islands_state, seed=111111), sampling=GridSampling(65, 49)).heightfield.values
    h2 = generate_terrain(replace(islands_state, seed=666666), sampling=GridSampling(65, 49)).heightfield.values
    assert float(np.abs(h1 - h2).mean()) > 45.0

    empty_islands = _empty_state_for_look("islands")
    e1 = generate_terrain(replace(empty_islands, seed=111111), sampling=GridSampling(65, 49)).heightfield.values
    e2 = generate_terrain(replace(empty_islands, seed=666666), sampling=GridSampling(65, 49)).heightfield.values
    assert float(np.abs(e1 - e2).mean()) > 150.0


def test_islands_coastlines_are_organic_not_circular() -> None:
    """Shoreline distance around a base island must vary across angles (capes & bays, not a uniform circle)."""

    empty = _empty_state_for_look("islands")
    res = pick_random_variant(empty, start_seed=290424)
    st = res.state
    tr = generate_terrain(st)
    assert tr.water_level_hu is not None and st.be_base is not None
    wl = float(tr.water_level_hu)
    field = tr.heightfield

    # Cast 24 rays outward from BE base and measure distance to the shoreline (first wet sample).
    shore_radii: list[float] = []
    for k in range(24):
        ang = k * (2.0 * np.pi / 24.0)
        dx, dy = float(np.cos(ang)), float(np.sin(ang))
        for r in range(1800, 6200, 128):
            x = st.be_base.x + dx * r
            y = st.be_base.y + dy * r
            if abs(x) >= st.map_width_hu * 0.49 or abs(y) >= st.map_height_hu * 0.49:
                break
            if field.sample_world(x, y) < wl:
                shore_radii.append(float(r))
                break
    assert len(shore_radii) >= 12
    assert max(shore_radii) - min(shore_radii) >= 768.0


@pytest.mark.parametrize("symmetry", ("point", "mirror_x"))
def test_organic_pad_factor_is_flat_inside_radius_non_circular_outside_and_symmetric(symmetry: str) -> None:
    from core import Point2D
    from core.terrain.primitives import organic_pad_factor, organic_pad_fields, world_grid

    w, h = 22528.0, 16384.0
    sampling = GridSampling(129, 97)
    pt_a = Point2D(-6000.0, 1200.0)
    pt_b = Point2D(6000.0, 1200.0) if symmetry == "mirror_x" else Point2D(6000.0, -1200.0)
    radius = 1600.0

    fields = organic_pad_fields(290424, w, h, sampling, symmetry=symmetry)
    mask = organic_pad_factor(
        (pt_a, pt_b), radius, w, h, sampling, seed=290424, symmetry=symmetry, pad_fields=fields, sharp=True
    )
    gx, gy = world_grid(w, h, sampling)
    # 1. Strictly 1.0 everywhere inside the guaranteed gameplay radius.
    inside = np.hypot(gx - pt_a.x, gy - pt_a.y) <= radius
    assert float(mask[inside].min()) == pytest.approx(1.0, abs=1e-9)
    # 2. Outer rim at r = 1.30 * radius varies substantially by angle (non-circular!).
    ring = np.abs(np.hypot(gx - pt_a.x, gy - pt_a.y) - radius * 1.32) <= 140.0
    assert float(mask[ring].max() - mask[ring].min()) > 0.45
    # 3. Exact team symmetry preserved.
    reflected = mask[:, ::-1] if symmetry == "mirror_x" else mask[::-1, ::-1]
    assert np.allclose(mask, reflected, atol=1e-6)


def test_replace_layout_command_is_single_undo_step() -> None:
    empty = _empty_state_for_look("islands")
    controller = ProjectController(empty)
    generated = generate_random_layout(empty, 333444)
    controller.execute(
        ReplaceLayout(
            be_base=generated.be_base,
            nf_base=generated.nf_base,
            resources=generated.resources,
            junctions=generated.junctions,
            routes=generated.routes,
            build_plots=generated.build_plots,
            seed=generated.seed,
        )
    )
    assert has_layout(controller.state)
    assert controller.state.seed == 333444
    controller.undo()
    assert not has_layout(controller.state)
    assert controller.state.seed == empty.seed


@pytest.mark.parametrize("look", LOOKS, ids=lambda l: l.key)
def test_pick_random_variant_terrain_only_keeps_empty_map_empty(look) -> None:
    empty = _empty_state_for_look(look.key)
    result = pick_random_variant(empty, start_seed=246810, generate_layout=False)
    assert result.layout_generated is False
    assert result.seed != empty.seed
    assert not has_layout(result.state)
    assert result.verification.passed is True


def test_gui_random_buttons_support_terrain_only_and_layout_plus_terrain(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    import ui.main_window as main_window_mod
    import ui.simple_mode as simple_mode_mod
    from ui.main_window import MainWindow
    from ui.terrain_worker import TerrainWorkflowWorker

    # Keep all 7 real end-to-end MainWindow button/dialog/worker/undo cycles fast and deterministic
    # on busy CI VMs without weakening full-resolution coverage tested above across all 5 looks.
    fast_sampling = GridSampling(41, 33)
    orig_pick = simple_mode_mod.pick_random_variant

    def _fast_pick(state, **kwargs):
        kwargs.setdefault("sampling", fast_sampling)
        return orig_pick(state, **kwargs)

    monkeypatch.setattr(simple_mode_mod, "pick_random_variant", _fast_pick)
    monkeypatch.setattr(
        main_window_mod,
        "TerrainWorkflowWorker",
        lambda req, *args, **kwargs: TerrainWorkflowWorker(replace(req, sampling=fast_sampling), *args, **kwargs),
    )

    app = QApplication.instance() or QApplication([])
    controller = ProjectController(new_project_state())
    window = MainWindow(controller)
    window._confirm_discard_if_dirty = lambda: True
    window.show()
    app.processEvents()

    def _wait_for_generation(timeout_s: float = 30.0) -> None:
        deadline = time.monotonic() + timeout_s
        while window._generation_running and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()
        assert not window._generation_running, "terrain generation timed out"

    try:
        simple = window.terrain_workflow_panel.simple_panel
        assert "Terrain" in simple.new_variant_button.text()
        assert "Layout" in simple.random_map_button.text()
        assert "Another" not in simple.new_variant_button.text()

        # 1. Pick Islands on empty map, click "Generate Terrain", then click "Terrain"
        #    -> map stays empty, rolls a new seed & generates pure terrain immediately!
        assert simple.apply_look("islands")
        app.processEvents()
        assert not has_layout(controller.draft_state)

        initial_seed = controller.draft_state.seed
        window.terrain_workflow_panel.generate_button.click()
        _wait_for_generation()
        assert controller.terrain_result is not None
        assert not has_layout(controller.state)

        simple.new_variant_button.click()
        seed_empty = controller.draft_state.seed
        assert seed_empty != initial_seed
        assert not has_layout(controller.draft_state)
        assert window._generation_running or controller.terrain_result is not None
        _wait_for_generation()

        assert controller.terrain_result is not None
        assert controller.terrain_result.style is TerrainStyle.ISLANDS
        assert controller.terrain_result.water_level_hu == 280.0
        assert not has_layout(controller.state)
        assert controller.state.seed == seed_empty

        # 2. Click "Layout + Terrain" -> generates Islands layout + seed & generates terrain immediately!
        prompts = {"count": 0, "answer": False}

        def _fake_confirm() -> bool:
            prompts["count"] += 1
            return prompts["answer"]

        simple._confirm_replace_layout = _fake_confirm

        simple.random_map_button.click()
        seed1 = controller.draft_state.seed
        assert seed1 != seed_empty
        assert prompts["count"] == 0  # empty map never prompts
        assert has_layout(controller.draft_state)
        _wait_for_generation()
        sig1 = layout_signature(controller.draft_state)

        # 3. Clicking "Terrain" on an untouched auto-layout keeps THAT layout and only rolls a new terrain seed.
        simple.new_variant_button.click()
        seed1_terrain = controller.draft_state.seed
        assert seed1_terrain != seed1
        assert layout_signature(controller.draft_state) == sig1
        _wait_for_generation()
        assert controller.state.seed == seed1_terrain
        assert layout_signature(controller.state) == sig1

        # 4. Clicking "Layout + Terrain" while auto-layout is still untouched rolls a fresh layout without prompting.
        simple.random_map_button.click()
        seed2 = controller.draft_state.seed
        assert seed2 != seed1_terrain
        assert prompts["count"] == 0
        _wait_for_generation()
        sig2 = layout_signature(controller.draft_state)
        assert sig2 != sig1
        assert controller.state.seed == seed2

        # 5. Once the user edits the layout:
        #    - "Terrain" preserves the user's layout and rolls a verified seed (no prompt).
        #    - "Layout + Terrain" prompts before replacing; Cancel keeps user layout, Replace swaps in 1 undo step.
        controller.add_resource(0.0, 0.0)
        app.processEvents()
        user_sig = layout_signature(controller.draft_state)

        simple.new_variant_button.click()
        seed3 = controller.draft_state.seed
        assert seed3 != seed2
        assert layout_signature(controller.draft_state) == user_sig
        _wait_for_generation()
        assert controller.state.seed == seed3
        assert layout_signature(controller.state) == user_sig

        prompts["answer"] = False
        simple.random_map_button.click()
        assert prompts["count"] == 1
        assert controller.draft_state.seed == seed3
        assert layout_signature(controller.draft_state) == user_sig

        prompts["answer"] = True
        simple.random_map_button.click()
        seed4 = controller.draft_state.seed
        assert seed4 != seed3
        assert prompts["count"] == 2
        assert layout_signature(controller.draft_state) != user_sig
        _wait_for_generation()
        assert controller.state.seed == seed4

        # Single atomic undo restores the user's edited layout.
        controller.undo()
        app.processEvents()
        assert layout_signature(controller.draft_state) == user_sig
    finally:
        _wait_for_generation()
        window.wait_for_appearance()
        window.close()
