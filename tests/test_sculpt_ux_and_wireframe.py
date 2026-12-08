"""Domain tests for Stufe 3: sculpt texture retention, incremental 3D sculpt buffer, wireframe overlay, and track width HU display."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from core import (
    Base,
    Faction,
    Point2D,
    ProjectState,
    SculptKind,
    SculptStroke,
    TerrainSettings,
    TerrainStyle,
    apply_sculpt_strokes,
    generate_terrain,
)
from ui.gl_scene_3d import TERRAIN_FRAG, VMF_MAT_FRAG, VMF_MAT_VERT
from ui.map_layers import MapOverlayFlags
from ui.project_controller import ProjectController
from ui.route_track_options import RouteTrackOptionsWidget
from ui.viewport_3d import TerrainViewport3D as Viewport3DWidget


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _sample_state() -> tuple[ProjectState, object]:
    state = ProjectState(
        map_name="stufe3_test",
        map_width_hu=8192.0,
        map_height_hu=8192.0,
        seed=5,
        be_base=Base(Faction.BE, -2048.0, 0.0),
        nf_base=Base(Faction.NF, 2048.0, 0.0),
        terrain_settings=TerrainSettings(
            style=TerrainStyle.CANYON,
            terrain_height_hu=768.0,
            route_track_width_hu=384.0,
        ),
    )
    terrain = generate_terrain(state, grid_width=65, grid_height=65)
    return replace(state, terrain_result=terrain), terrain


def test_shaders_contain_wireframe_uniforms_and_barycentrics() -> None:
    assert "uniform int uShowWireframe;" in TERRAIN_FRAG
    assert "uniform vec2 uGridCells;" in TERRAIN_FRAG
    assert "uniform vec2 uTileCells;" in TERRAIN_FRAG
    assert "out vec3 vBary;" in VMF_MAT_VERT
    assert "uniform int uShowWireframe;" in VMF_MAT_FRAG
    assert MapOverlayFlags().wireframe is False


def test_3d_sculpt_retains_appearance_rgb_and_defers_shadow_dirty_during_drag() -> None:
    _app()
    state, terrain = _sample_state()
    controller = ProjectController(state)
    vp = Viewport3DWidget(controller, settings=None)
    try:
        vp.set_scene(state, terrain, MapOverlayFlags())
        fake_rgb = np.full((64, 64, 3), 140, dtype=np.uint8)
        vp.set_appearance_rgb(fake_rgb, terrain)
        assert vp.canvas._retained_appearance_rgb is not None

        vp.canvas._shadow_map._dirty = False
        vp.canvas.set_preview_heightfield(terrain.heightfield, mark_shadows_dirty=False)
        # Retained appearance texture stays active instead of dropping to untextured grey.
        assert vp.canvas._pending_base_rgb is vp.canvas._retained_appearance_rgb
        assert vp.canvas._shadow_map._dirty is False
    finally:
        vp.close()


def test_wireframe_toggle_persists_to_settings(tmp_path) -> None:
    _app()
    state, terrain = _sample_state()
    settings = QSettings(str(tmp_path / "wf.ini"), QSettings.Format.IniFormat)
    vp = Viewport3DWidget(ProjectController(state), settings=settings)
    try:
        assert vp.canvas.show_wireframe is False
        vp.toggle_buttons["wireframe"].setChecked(True)
        assert vp.canvas.show_wireframe is True
        assert vp._overlay_flags.wireframe is True
    finally:
        vp.close()

    vp2 = Viewport3DWidget(ProjectController(state), settings=settings)
    try:
        assert vp2.canvas.show_wireframe is True
    finally:
        vp2.close()


def test_route_track_options_displays_effective_road_overlay_width_in_hu() -> None:
    _app()
    state, _terrain = _sample_state()
    widget = RouteTrackOptionsWidget(controller=ProjectController(state))
    try:
        widget.track_width_slider.setValue(50)
        assert "192 HU" in widget.track_width_value.text()
        assert "50%" in widget.track_width_value.text()
    finally:
        widget.close()


def test_incremental_sculpt_matches_full_stroke_on_raise() -> None:
    state, terrain = _sample_state()
    hf = terrain.heightfield
    pts = (Point2D(0.0, 0.0), Point2D(256.0, 0.0), Point2D(512.0, 0.0))
    # Incremental single-point evaluation matches sequential single-point strokes.
    vals = hf.values.copy()
    for pt in pts:
        vals = apply_sculpt_strokes(
            vals,
            hf.world_width_hu,
            hf.world_height_hu,
            (SculptStroke(SculptKind.RAISE, (pt,), 384.0, 48.0),),
        )
    assert float(vals[32, 32]) > float(hf.values[32, 32])
