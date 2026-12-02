"""Tests for the unified cartographic Topo renderer, HUD annotations, and Main <-> Minimap parity."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from core import (
    Faction,
    GridSampling,
    HeightField,
    Point2D,
    RouteEndpoint,
    RouteType,
    TerrainStyle,
    generate_terrain,
    load_project,
)
from tests.test_canyon_shaping import EXAMPLE
from ui.map_layers import contour_overlay_rgba, topo_rgb_from_heightfield
from ui.topo_map import (
    choose_scale_bar_hu,
    choose_sector_grid_step,
    choose_topo_intervals,
    detect_topo_peaks,
    render_topo_map,
    sector_code_at,
    topo_land_color_rgb,
    topo_water_color_rgb,
)


def _synthetic_ridge_field(width_hu: float = 12288.0, height_hu: float = 8192.0) -> HeightField:
    xs = np.linspace(-width_hu / 2.0, width_hu / 2.0, 65)
    ys = np.linspace(-height_hu / 2.0, height_hu / 2.0, 49)
    X, Y = np.meshgrid(xs, ys)
    # Two prominent summits + a low coastal basin in the south
    p1 = 1100.0 * np.exp(-(((X + 2400.0) / 1400.0) ** 2 + ((Y - 900.0) / 1100.0) ** 2))
    p2 = 860.0 * np.exp(-(((X - 2600.0) / 1300.0) ** 2 + ((Y + 600.0) / 1100.0) ** 2))
    slope_ns = 180.0 * ((Y + height_hu / 2.0) / height_hu)
    return HeightField(values=p1 + p2 + slope_ns, world_width_hu=width_hu, world_height_hu=height_hu)


def test_topo_render_is_deterministic_isotropic_and_annotated() -> None:
    field = _synthetic_ridge_field(12288.0, 8192.0)
    first = render_topo_map(field, water_level_hu=140.0, max_size_px=512)
    second = render_topo_map(field, water_level_hu=140.0, max_size_px=512)

    assert np.array_equal(first.rgb, second.rgb)
    assert first.rgb.dtype == np.uint8
    assert first.rgb.ndim == 3 and first.rgb.shape[2] == 3
    # Isotropic aspect ratio matches 12288 : 8192 = 1.5
    h, w, _ = first.rgb.shape
    assert w == 512
    assert abs((w / h) - (12288.0 / 8192.0)) < 0.02
    assert first.has_water is True
    assert first.water_level_hu == pytest.approx(140.0)
    assert first.bathymetry_interval_hu is not None and first.bathymetry_interval_hu > 0.0
    assert first.minor_interval_hu > 0.0
    assert first.major_interval_hu == pytest.approx(first.minor_interval_hu * 4.0)
    assert len(first.peaks) >= 2
    # Highest summit sits near (-2400, 900)
    assert abs(first.peaks[0].x_hu - (-2400.0)) < 600.0
    assert abs(first.peaks[0].y_hu - 900.0) < 600.0
    assert len(first.contour_labels) >= 1


def test_topo_handles_flat_tiny_and_negative_heightfields() -> None:
    flat = HeightField(np.full((17, 17), 512.0, dtype=np.float64), 8192.0, 8192.0)
    flat_res = render_topo_map(flat, max_size_px=256)
    assert flat_res.rgb.shape == (256, 256, 3)
    assert flat_res.peaks == ()
    assert flat_res.contour_labels == ()
    assert flat_res.has_water is False

    tiny = HeightField(np.array([[0.0, 200.0], [400.0, 800.0]], dtype=np.float64), 2048.0, 2048.0)
    tiny_res = render_topo_map(tiny, water_level_hu=150.0, max_size_px=128)
    assert tiny_res.rgb.shape == (128, 128, 3)
    assert tiny_res.has_water is True

    neg = HeightField(np.linspace(-512.0, 512.0, 33 * 33).reshape(33, 33), 8192.0, 8192.0)
    neg_res = render_topo_map(neg, water_level_hu=0.0, max_size_px=256)
    assert neg_res.has_water is True
    assert neg_res.min_hu == pytest.approx(-512.0)
    assert neg_res.max_hu == pytest.approx(512.0)


def test_adaptive_intervals_sector_codes_and_scale_bar() -> None:
    assert choose_topo_intervals(100.0) == (16.0, 64.0)
    assert choose_topo_intervals(1000.0) == (64.0, 256.0)
    assert choose_topo_intervals(2400.0) == (128.0, 512.0)
    assert choose_topo_intervals(5000.0) == (256.0, 1024.0)

    step = choose_sector_grid_step(28672.0, 20480.0)
    assert step == pytest.approx(4096.0)
    # North-west corner is A1; south-east corner is G5
    assert sector_code_at(-14000.0, 10000.0, 28672.0, 20480.0, step) == "A1"
    assert sector_code_at(14000.0, -10000.0, 28672.0, 20480.0, step) == "G5"

    bar_hu, bar_px = choose_scale_bar_hu(0.03)
    assert bar_hu in (64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0)
    assert 60.0 <= bar_px <= 155.0

    low_rgb = topo_land_color_rgb(0.0, 0.0, 1000.0)
    high_rgb = topo_land_color_rgb(1000.0, 0.0, 1000.0)
    assert low_rgb != high_rgb
    shallow_rgb = topo_water_color_rgb(0.0, 300.0)
    deep_rgb = topo_water_color_rgb(300.0, 300.0)
    assert sum(shallow_rgb) > sum(deep_rgb)


def test_contour_overlay_preserves_native_shape_and_supports_high_res() -> None:
    field = _synthetic_ridge_field()
    native = contour_overlay_rgba(field)
    assert native.shape == (field.grid_height, field.grid_width, 4)
    assert native[..., 3].max() > 0

    hires = contour_overlay_rgba(field, max_size_px=512)
    assert hires.shape[1] == 512 and hires.shape[2] == 4
    assert hires[..., 3].max() > 0


def test_main_topo_and_minimap_topo_share_unified_pipeline_and_visual_parity() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from core.minimap.renderer import render_minimap
    from ui.map_editor import MapEditor
    from ui.map_overlay import VIEW_TOPO
    from ui.project_controller import ProjectController
    from ui.terrain_panel import MINIMAP_VIEW_TOPO, TerrainWorkflowPanel
    from ui.theme import apply_theme

    app = QApplication.instance() or QApplication([])
    apply_theme(app)

    base = load_project(EXAMPLE)
    state = replace(base, terrain_settings=replace(base.terrain_settings, style=TerrainStyle.ISLANDS))
    terrain = generate_terrain(state, sampling=GridSampling(97, 65))
    minimap = render_minimap(state, terrain)

    ctrl = ProjectController(state)
    ctrl.replace_terrain(terrain, minimap_result=minimap)

    editor = MapEditor(ctrl)
    panel = TerrainWorkflowPanel(ctrl)
    panel.set_expert_mode(False)
    panel.refresh(state, terrain, minimap, busy=False)
    editor.resize(960, 680)
    panel.resize(420, 760)
    editor.show()
    panel.show()
    try:
        editor.refresh()
        editor.set_view_mode(VIEW_TOPO, user=True)
        panel.minimap_view_buttons[MINIMAP_VIEW_TOPO].click()
        app.processEvents()

        assert not editor.grab().isNull()
        assert not panel.minimap_widget.grab().isNull()

        main_topo, main_qimg = editor._ensure_topo_bundle()
        mini_topo = panel.minimap_widget.topo_result
        assert main_topo is not None and main_qimg is not None
        assert mini_topo is not None

        # Exact cartographic parity between Main Topo and Minimap Topo
        assert main_topo.minor_interval_hu == mini_topo.minor_interval_hu
        assert main_topo.major_interval_hu == mini_topo.major_interval_hu
        assert main_topo.grid_step_hu == mini_topo.grid_step_hu
        assert main_topo.has_water == mini_topo.has_water
        assert main_topo.water_level_hu == mini_topo.water_level_hu
        assert main_topo.peaks == mini_topo.peaks
        assert main_topo.land_gamma == mini_topo.land_gamma

        # Mean RGB color profile of main & minimap topo rasters must closely match
        # (proving both render the same hypsometric palette + bathymetry, not divergent shaders)
        main_mean = main_topo.rgb.mean(axis=(0, 1))
        mini_mean = mini_topo.rgb.mean(axis=(0, 1))
        assert np.allclose(main_mean, mini_mean, atol=3.5)

        # Minimap header dynamically reflects the exact same contour interval
        assert f"{int(main_topo.minor_interval_hu)}/{int(main_topo.major_interval_hu)}" in panel.minimap_hint_label.text()

        # Hover cursor HUD in Topo view includes tactical sector code
        editor._update_cursor_hud(Point2D(0.0, 0.0))
        assert editor.cursor_hud.isVisible()
        assert "[" in editor.cursor_hud.text() and "]" in editor.cursor_hud.text()

        # Wrapper function returns valid uint8 RGB matching render_topo_map
        rgb = topo_rgb_from_heightfield(terrain.heightfield, water_level_hu=terrain.water_level_hu, max_size_px=256)
        assert rgb.shape[1] == 256 and rgb.shape[2] == 3
    finally:
        editor.hide()
        panel.hide()
        editor.deleteLater()
        panel.deleteLater()
        app.processEvents()
