"""Domain & UI tests for the Stage 3 3D Viewport `Overlays -> VIS Blockers` overlay."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QApplication

from core import (
    Base,
    Faction,
    GridSampling,
    Point2D,
    ProjectState,
    ReplaceTerrain,
    Route,
    RouteEndpoint,
    RouteType,
    TerrainSettings,
    TerrainStyle,
    generate_terrain,
)
from source.export import plan_preview_vis_optimization
from ui.map_layers import MapOverlayFlags
from ui.project_controller import ProjectController
from ui.viewport_3d import TerrainViewport3D
from ui.vis_blocker_overlay_3d import (
    VisBlockerOverlayRenderer,
    build_vis_blocker_overlay_mesh,
    build_vis_blocker_overlay_mesh_from_plan,
)


def _app() -> QApplication:
    inst = QApplication.instance()
    return inst if isinstance(inst, QApplication) else QApplication([])


def _mountain_state() -> tuple[ProjectState, object]:
    be = Base(Faction.BE, -5500.0, 0.0)
    nf = Base(Faction.NF, 5500.0, 0.0)
    route = Route(
        "main",
        RouteType.MAIN,
        (Point2D(be.x, be.y), Point2D(0.0, 2600.0), Point2D(nf.x, nf.y)),
        1024.0,
        RouteEndpoint.base(Faction.BE),
        RouteEndpoint.base(Faction.NF),
    )
    state = ProjectState(
        map_name="vis_overlay_test",
        map_width_hu=16384.0,
        map_height_hu=12288.0,
        seed=55,
        be_base=be,
        nf_base=nf,
        routes=(route,),
        terrain_settings=TerrainSettings(
            style=TerrainStyle.CANYON,
            terrain_height_hu=2200.0,
            route_path_width_hu=512.0,
        ),
    )
    terrain = generate_terrain(state, sampling=GridSampling(65, 49))
    return ReplaceTerrain(terrain).apply(state), terrain


def test_vis_blocker_overlay_mesh_matches_export_plan_and_stays_buried() -> None:
    state, terrain = _mountain_state()
    plan = plan_preview_vis_optimization(state, terrain, include_hint_plane=True)
    assert len(plan.blockers) >= 4
    assert len(plan.hint_brushes) == 1
    assert plan.hint_plane_z_hu is not None

    mesh = build_vis_blocker_overlay_mesh(state, terrain, include_hint_plane=True)
    assert mesh.has_geometry
    assert mesh.blocker_count == len(plan.blockers)
    assert mesh.hint_plane_z_hu == plan.hint_plane_z_hu
    assert mesh.fill_vertices.shape == (len(plan.blockers) * 36, 7)
    assert mesh.line_vertices.shape == (len(plan.blockers) * 24, 7)
    assert mesh.hint_fill_vertices.shape == (6, 7)
    assert mesh.hint_line_vertices.shape[0] >= 8 and mesh.hint_line_vertices.shape[1] == 7
    assert np.isfinite(mesh.fill_vertices).all()
    assert np.isfinite(mesh.line_vertices).all()
    assert np.isfinite(mesh.hint_fill_vertices).all()

    # Every generated blocker top in the preview mesh is strictly below the local heightfield surface.
    field = terrain.heightfield
    for b in plan.blockers:
        cx = 0.5 * (b.min_x_hu + b.max_x_hu)
        cy = 0.5 * (b.min_y_hu + b.max_y_hu)
        assert b.max_z_hu <= field.sample_world(cx, cy) - 16.0

    # Empty plan produces clean empty buffers.
    empty = build_vis_blocker_overlay_mesh_from_plan(None)
    assert not empty.has_geometry
    assert empty.blocker_count == 0


def test_vis_blocker_renderer_builds_lazily_only_when_visible() -> None:
    state, terrain = _mountain_state()
    renderer = VisBlockerOverlayRenderer()
    renderer.sync_scene(state, terrain, visible=False)
    assert renderer.mesh is None

    renderer.sync_scene(state, terrain, visible=True)
    assert renderer.mesh is not None and renderer.mesh.blocker_count >= 4

    # Repeated sync with identical scene reuses cached mesh instance.
    cached = renderer.mesh
    renderer.sync_scene(state, terrain, visible=True)
    assert renderer.mesh is cached


def test_viewport_3d_overlays_vis_blockers_toggle_and_in_game_restore() -> None:
    _app()
    state, terrain = _mountain_state()
    vp = TerrainViewport3D(ProjectController(state))
    try:
        assert "vis_blockers" in vp.toggle_buttons
        btn = vp.toggle_buttons["vis_blockers"]
        assert btn.isChecked() is False
        assert vp.canvas.show_vis_blockers is False

        vp.set_scene(state, terrain, MapOverlayFlags())
        # Zero mesh built while overlay is disabled.
        assert vp.canvas._vis_overlay.mesh is None

        # Enable Overlays -> VIS Blockers.
        emitted: list[MapOverlayFlags] = []
        vp.overlays_changed.connect(emitted.append)
        btn.setChecked(True)
        assert vp.canvas.show_vis_blockers is True
        assert emitted and emitted[-1].vis_blockers is True
        assert vp.canvas._vis_overlay.mesh is not None
        assert vp.canvas._vis_overlay.mesh.blocker_count >= 4
        assert vp.canvas._vis_overlay.mesh.hint_plane_z_hu is not None

        # In-Game mode hides VIS Blockers and restores it on exit.
        vp.set_in_game_mode(True)
        assert btn.isChecked() is False
        assert vp.canvas.show_vis_blockers is False

        vp.set_in_game_mode(False)
        assert btn.isChecked() is True
        assert vp.canvas.show_vis_blockers is True
    finally:
        vp.close()


def test_prepare_gl_frame_with_vis_blockers_enabled_has_no_undefined_q_mvp(monkeypatch) -> None:
    """Regression: _prepare_gl_frame must never reference undefined q_mvp when show_vis_blockers=True."""
    _app()
    state, terrain = _mountain_state()
    vp = TerrainViewport3D(ProjectController(state))
    try:
        vp.set_scene(state, terrain, MapOverlayFlags(vis_blockers=True))
        assert vp.canvas._scene_backend is None
        assert vp.canvas.show_vis_blockers is True
        assert vp.canvas.in_game_mode is False
        assert vp.canvas._playtest_active is False

        class _StubVao:
            def __init__(self) -> None:
                self.binds = 0
                self.releases = 0

            def bind(self) -> None:
                self.binds += 1

            def release(self) -> None:
                self.releases += 1

        stub_vao = _StubVao()
        paint_calls: list[object] = []
        vp.canvas._gl_funcs = object()  # type: ignore[assignment]
        vp.canvas._vao = stub_vao  # type: ignore[assignment]
        monkeypatch.setattr(vp.canvas, "_flush_uploads", lambda: None)
        monkeypatch.setattr(vp.canvas._shadow_map, "available", False, raising=False)
        monkeypatch.setattr(
            vp.canvas._vis_overlay,
            "paint",
            lambda *args, **kwargs: paint_calls.append((args, kwargs)),
        )

        # Previously raised NameError: name 'q_mvp' is not defined.
        vp.canvas._prepare_gl_frame()
        assert stub_vao.binds == 1
        assert stub_vao.releases == 1
        assert paint_calls == []
    finally:
        vp.canvas._gl_funcs = None
        vp.canvas._vao = None
        vp.close()
