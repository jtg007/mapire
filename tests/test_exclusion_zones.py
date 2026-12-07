"""End-to-end regression tests for PropZoneKind.EXCLUSION across core, 2D, 3D, Appearance, and Export."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from core import (
    EndpointKind,
    Faction,
    FoliageEraseStroke,
    Point2D,
    ProjectState,
    PropZone,
    PropZoneKind,
    RouteEndpoint,
    RouteType,
    SculptKind,
    SymmetryMode,
    generate_terrain,
    point_in_polygon,
)
from core.prop_zones import (
    apply_prop_zones_and_erases,
    collect_excluded_manual_prop_ids,
    collect_excluded_override_source_ids,
    filter_prop_placements_by_exclusions,
    point_in_exclusion_zones,
    points_in_polygon,
)
from core.props import PropPlacement, PropSettings, all_prop_placements
from source.skybox_assets import gui_starter_profile
from source.terrain_appearance import BlendMaterial, Texture
from ui.appearance_worker import AppearanceRequest, appearance_base_inputs, appearance_prop_key
from ui.gl_shadows_3d import build_grass_tuft_mesh
from ui.main_window import MainWindow
from ui.map_layers import MapOverlayFlags
from ui.map_overlay import MapToolOptionsBar, VIEW_3D, VIEW_TERRAIN
from ui.project_controller import ProjectController, new_project_state
from ui.prop_brush_tool import PropToolMode, build_prop_zones_symmetric
from ui.tools import EditorTool


@pytest.fixture(scope="module")
def app() -> QApplication:
    existing = QApplication.instance()
    return existing if existing is not None else QApplication([])


class _SolidTextureSource:
    """Fast deterministic TextureSource so appearance tests run identically without Steam/Empires."""

    game_dir_key = "__solid_test_textures__"

    def material(self, name: str) -> BlendMaterial:
        return BlendMaterial(f"{name}/a", f"{name}/b", 1.0, 1.0)

    def texture(self, name: str, max_size: int) -> Texture:
        size = max(4, min(16, int(max_size)))
        rgba = np.ones((size, size, 4), dtype=np.float32)
        if name.endswith("/b"):
            rgba[..., :3] = (0.48, 0.44, 0.40)
        elif "pathway" in name or "track" in name:
            rgba[..., :3] = (0.55, 0.42, 0.28)
            rgba[..., 3] = 0.0
        else:
            rgba[..., :3] = (0.28, 0.46, 0.22)
        return Texture(rgba=rgba, full_width=64, full_height=64)


def _make_fake_game_dir(tmp_path: Path) -> Path:
    gd = tmp_path / "empires_fake"
    gd.mkdir(parents=True, exist_ok=True)
    (gd / "gameinfo.txt").write_text('"GameInfo" { game "Empires" }\n', encoding="utf-8")
    return gd


def _wait_generation(app: QApplication, win: MainWindow, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while win._generation_running and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert not win._generation_running, "terrain generation worker did not finish in time"


def _canyon_state_with_terrain(seed: int = 29) -> ProjectState:
    ctrl = ProjectController(new_project_state(seed=seed))
    ctrl.set_map_dimensions(12288.0, 8192.0)
    ctrl.set_base(Faction.BE, -4096.0, 0.0)
    ctrl.set_base(Faction.NF, 4096.0, 0.0)
    ctrl.add_route(
        RouteType.MAIN,
        (Point2D(-4096.0, 0.0), Point2D(4096.0, 0.0)),
        start_endpoint=RouteEndpoint(EndpointKind.BASE, Faction.BE.value),
        end_endpoint=RouteEndpoint(EndpointKind.BASE, Faction.NF.value),
        width_hu=1024.0,
    )
    terrain = generate_terrain(ctrl.state)
    return replace(ctrl.state, terrain_result=terrain)


def _prop_settings_for(state: ProjectState) -> PropSettings:
    profile = gui_starter_profile(state)
    return PropSettings(density=float(profile.prop_density), seed_offset=int(profile.prop_seed_offset))


# ---------------------------------------------------------------- Core exclusion math & determinism


def test_point_in_polygon_boundary_and_winding_invariance() -> None:
    ccw_rect = (
        Point2D(-1000.0, -500.0),
        Point2D(1000.0, -500.0),
        Point2D(1000.0, 500.0),
        Point2D(-1000.0, 500.0),
    )
    cw_rect = tuple(reversed(ccw_rect))

    # Concave L-shape polygon
    l_poly = (
        Point2D(0.0, 0.0),
        Point2D(1000.0, 0.0),
        Point2D(1000.0, 400.0),
        Point2D(400.0, 400.0),
        Point2D(400.0, 1000.0),
        Point2D(0.0, 1000.0),
    )
    l_poly_cw = tuple(reversed(l_poly))

    rect_probes = [
        (0.0, 0.0, True),
        (-1000.0, -500.0, True),  # vertex
        (1000.0, 500.0, True),    # top-right vertex
        (1000.0, 0.0, True),      # right edge
        (0.0, 500.0, True),       # top edge
        (-1000.0, 0.0, True),     # left edge
        (0.0, -500.0, True),      # bottom edge
        (1000.1, 0.0, False),
        (0.0, 500.1, False),
        (-1500.0, 0.0, False),
    ]
    xs = np.array([p[0] for p in rect_probes], dtype=np.float64)
    ys = np.array([p[1] for p in rect_probes], dtype=np.float64)
    expected = np.array([p[2] for p in rect_probes], dtype=bool)

    for poly in (ccw_rect, cw_rect):
        scalar = np.array([point_in_polygon(x, y, poly) for x, y, _ in rect_probes], dtype=bool)
        vec = points_in_polygon(xs, ys, poly)
        assert np.array_equal(scalar, expected)
        assert np.array_equal(vec, expected)

    l_probes = [
        (200.0, 200.0, True),
        (200.0, 800.0, True),
        (800.0, 200.0, True),
        (400.0, 400.0, True),     # reflex inner corner vertex
        (700.0, 700.0, False),    # inside concave cutout
        (-10.0, 500.0, False),
    ]
    l_xs = np.array([p[0] for p in l_probes], dtype=np.float64)
    l_ys = np.array([p[1] for p in l_probes], dtype=np.float64)
    l_exp = np.array([p[2] for p in l_probes], dtype=bool)
    for poly in (l_poly, l_poly_cw):
        assert np.array_equal(np.array([point_in_polygon(x, y, poly) for x, y, _ in l_probes]), l_exp)
        assert np.array_equal(points_in_polygon(l_xs, l_ys, poly), l_exp)


def test_exclusion_removes_base_and_overlapping_additive_zones_any_order() -> None:
    state = _canyon_state_with_terrain()
    hf = state.terrain_result.heightfield
    settings = _prop_settings_for(state)
    base_props = all_prop_placements(state, hf, settings)
    assert len(base_props) >= 20

    # Cover a large region containing base props + an overlapping additive Forest & Rock zone.
    outer = (
        Point2D(-3600.0, 900.0),
        Point2D(3600.0, 900.0),
        Point2D(3600.0, 3400.0),
        Point2D(-3600.0, 3400.0),
    )
    inner_excl = (
        Point2D(-2200.0, 1200.0),
        Point2D(2200.0, 1200.0),
        Point2D(2200.0, 3100.0),
        Point2D(-2200.0, 3100.0),
    )
    forest_zone = PropZone("add-forest", PropZoneKind.FOREST, outer, density=2.0)
    rock_zone = PropZone("add-rock", PropZoneKind.ROCK, outer, density=1.8)
    excl_ccw = PropZone("excl-1", PropZoneKind.EXCLUSION, inner_excl)
    excl_cw = PropZone("excl-1", PropZoneKind.EXCLUSION, tuple(reversed(inner_excl)))

    # Order 1: additive zones before exclusion zone
    s1 = replace(state, prop_zones=(forest_zone, rock_zone, excl_ccw))
    p1 = all_prop_placements(s1, hf, settings)

    # Order 2: exclusion zone before additive zones (and CW winding!)
    s2 = replace(state, prop_zones=(excl_cw, forest_zone, rock_zone))
    p2 = all_prop_placements(s2, hf, settings)

    # Determinism across repeated evaluations and ordering/winding invariance
    assert p1 == all_prop_placements(s1, hf, settings)
    assert p1 == p2
    assert not any(point_in_polygon(p.x, p.y, inner_excl) for p in p1)
    # Additive props outside the inner exclusion still populate the outer border
    outer_added = [p for p in p1 if p.zone in ("prop_zone:forest", "prop_zone:rock")]
    assert len(outer_added) >= 4
    assert all(point_in_polygon(p.x, p.y, outer) and not point_in_polygon(p.x, p.y, inner_excl) for p in outer_added)


def test_exclusion_filter_helper_and_manual_override_collectors() -> None:
    state = _canyon_state_with_terrain()
    ctrl = ProjectController(state)
    poly = (
        Point2D(-1000.0, 1400.0),
        Point2D(1000.0, 1400.0),
        Point2D(1000.0, 3000.0),
        Point2D(-1000.0, 3000.0),
    )
    excl = PropZone("excl-helper", PropZoneKind.EXCLUSION, poly)

    # Place manual props inside, on exact boundary, and outside
    mp_in = ctrl.add_manual_prop("tree", 0.0, 2000.0)
    mp_edge = ctrl.add_manual_prop("rock_large", 1000.0, 2200.0)
    mp_out = ctrl.add_manual_prop("tree", 2500.0, 2000.0)

    # Promote a generated prop inside poly via update_prop
    base_in = next(p for p in ctrl.prop_placements() if point_in_polygon(p.x, p.y, poly))
    gprop = ctrl.prop(base_in.placement_id)
    ctrl.update_prop(replace(gprop, yaw_degrees=(gprop.yaw_degrees + 45.0) % 360.0))

    assert point_in_exclusion_zones(0.0, 2000.0, (excl,))
    assert point_in_exclusion_zones(1000.0, 2200.0, (excl,))
    assert not point_in_exclusion_zones(2500.0, 2000.0, (excl,))

    manual_ids = collect_excluded_manual_prop_ids(ctrl.state, (excl,))
    assert set(manual_ids) == {mp_in.prop_id, mp_edge.prop_id}
    assert mp_out.prop_id not in manual_ids

    override_ids = collect_excluded_override_source_ids(ctrl.state, (excl,))
    assert base_in.placement_id in override_ids

    # filter_prop_placements_by_exclusions filters arbitrary placements (e.g., vista blockade rocks)
    st_with_excl = replace(
        ctrl.state,
        prop_zones=(excl,),
        foliage_erase_strokes=(FoliageEraseStroke((Point2D(2500.0, 2000.0),), radius_hu=200.0),),
    )
    sample_placements = (
        PropPlacement("rock_large", 1, 0.0, 2000.0, 0.0, "vista_blockade"),
        PropPlacement("rock_medium", 2, 1000.0, 2200.0, 0.0, "vista_blockade"),
        PropPlacement("tree", 3, 2500.0, 2000.0, 0.0, "vista_blockade"),
        PropPlacement("rock_large", 4, -2500.0, -2500.0, 0.0, "vista_blockade"),
    )
    filtered = filter_prop_placements_by_exclusions(st_with_excl, sample_placements)
    assert len(filtered) == 1
    assert filtered[0].x == pytest.approx(-2500.0)


@pytest.mark.parametrize(
    "sym_mode,expected_count",
    [
        (SymmetryMode.POINT_180, 2),
        (SymmetryMode.MIRROR_X, 2),
        (SymmetryMode.MIRROR_Y, 2),
        (SymmetryMode.QUAD_XY, 4),
    ],
)
def test_exclusion_symmetry_and_undo_redo(sym_mode: SymmetryMode, expected_count: int) -> None:
    state = _canyon_state_with_terrain()
    hf = state.terrain_result.heightfield
    ctrl = ProjectController(state)
    initial_terrain = ctrl.terrain_result
    base_props = ctrl.prop_placements()

    poly = (
        Point2D(800.0, 1100.0),
        Point2D(3200.0, 1100.0),
        Point2D(3200.0, 3200.0),
        Point2D(800.0, 3200.0),
    )
    zones = build_prop_zones_symmetric(PropZoneKind.EXCLUSION, poly, 1.0, sym_mode, ())
    assert len(zones) == expected_count
    assert all(z.kind is PropZoneKind.EXCLUSION for z in zones)

    ctrl.add_prop_zones(zones)
    assert ctrl.terrain_result is initial_terrain
    assert not ctrl.terrain_generation_pending
    after = ctrl.prop_placements()
    for z in zones:
        assert not any(point_in_polygon(p.x, p.y, z.points) for p in after)
    assert after == all_prop_placements(ctrl.state, hf, _prop_settings_for(ctrl.state))

    ctrl.undo()
    assert ctrl.prop_placements() == base_props
    ctrl.redo()
    assert ctrl.prop_placements() == after


# ---------------------------------------------------------------- UI Options Bar enum regression


def test_tool_options_bar_prop_zone_kind_returns_enum_for_all_choices(app: QApplication) -> None:
    bar = MapToolOptionsBar()
    bar.show_for_tool(EditorTool.PROP)
    bar.prop_mode_buttons[PropToolMode.ZONE].click()

    for expected_kind in (
        PropZoneKind.FOREST,
        PropZoneKind.BUSH,
        PropZoneKind.ROCK,
        PropZoneKind.EXCLUSION,
    ):
        idx = bar.prop_zone_kind_combo.findData(expected_kind)
        assert idx >= 0
        bar.prop_zone_kind_combo.setCurrentIndex(idx)
        assert bar.prop_zone_kind is expected_kind
        if expected_kind is PropZoneKind.EXCLUSION:
            assert not bar.prop_density_slider.isVisibleTo(bar)
            assert not bar.prop_mix_button.isVisibleTo(bar)
        else:
            assert bar.prop_density_slider.isVisibleTo(bar)
            assert bar.prop_mix_button.isVisibleTo(bar)
    bar.close()


# ---------------------------------------------------------------- Appearance worker cache keys


def test_appearance_worker_keys_invalidate_on_prop_zones_and_erases(tmp_path: Path) -> None:
    state = _canyon_state_with_terrain()
    gd = _make_fake_game_dir(tmp_path)
    req0 = AppearanceRequest(state, state.terrain_result, gd)

    excl = PropZone(
        "ex-key",
        PropZoneKind.EXCLUSION,
        (Point2D(-500.0, -500.0), Point2D(500.0, -500.0), Point2D(500.0, 500.0)),
    )
    state_excl = replace(state, prop_zones=(excl,))
    req_excl = AppearanceRequest(state_excl, state.terrain_result, gd)
    assert req_excl.base_inputs == req0.base_inputs
    assert req_excl.prop_key != req0.prop_key
    assert appearance_base_inputs(state_excl, gd) == appearance_base_inputs(state, gd)
    assert appearance_prop_key(state_excl) != appearance_prop_key(state)

    state_erase = replace(
        state,
        foliage_erase_strokes=(FoliageEraseStroke((Point2D(0.0, 0.0),), radius_hu=256.0),),
    )
    assert appearance_prop_key(state_erase) != appearance_prop_key(state)


# ---------------------------------------------------------------- 2D / 3D / MainWindow end-to-end


def _qimage_rgb_array(qimg) -> np.ndarray:
    converted = qimg.convertToFormat(qimg.Format.Format_RGB888)
    w, h = converted.width(), converted.height()
    bpl = converted.bytesPerLine()
    buf = np.frombuffer(converted.constBits(), dtype=np.uint8, count=h * bpl).reshape((h, bpl))
    return buf[:, : w * 3].reshape((h, w, 3)).copy()


def test_map_editor_drawing_exclusion_zone_no_paint_crash_and_preserves_terrain_view(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gd = _make_fake_game_dir(tmp_path)
    monkeypatch.setattr("ui.appearance_worker.game_texture_source", lambda _g: _SolidTextureSource())

    ctrl = ProjectController(_canyon_state_with_terrain())
    win = MainWindow(ctrl, game_dir=gd)
    monkeypatch.setattr(win, "_confirm_discard_if_dirty", lambda: True)
    win.resize(960, 640)
    win.show()
    try:
        win.wait_for_appearance()
        app.processEvents()

        assert win.map_editor.view_mode == VIEW_TERRAIN
        assert win.map_editor.showing_game_look is True
        assert win.session.appearance_cache.rgb_2d is not None
        assert win.session.appearance_cache.rgb_3d is not None

        props_initial = ctrl.prop_placements()
        target = next(p for p in props_initial if p.kind_id in ("tree", "tree_small"))
        r = 1400.0
        poly = (
            Point2D(target.x - r, target.y - r),
            Point2D(target.x + r, target.y - r),
            Point2D(target.x + r, target.y + r),
            Point2D(target.x - r, target.y + r),
        )

        # Populate manual prop, edited generated override, and overlapping additive Forest zone inside poly
        ctrl.add_manual_prop("tree", target.x + 40.0, target.y + 40.0)
        in_base = [p for p in props_initial if point_in_polygon(p.x, p.y, poly)]
        gprop = ctrl.prop(in_base[0].placement_id)
        ctrl.update_prop(replace(gprop, yaw_degrees=(gprop.yaw_degrees + 35.0) % 360.0))
        ctrl.add_prop_zones((PropZone("forest-overlap", PropZoneKind.FOREST, poly, density=1.8),))
        win.wait_for_appearance()
        app.processEvents()

        props_before = ctrl.prop_placements()
        in_before = [p for p in props_before if point_in_polygon(p.x, p.y, poly)]
        assert len(in_before) >= 5

        rgb2d_before = win.session.appearance_cache.rgb_2d.copy()
        rgb3d_before = win.session.appearance_cache.rgb_3d.copy()

        # Draw Exclusion Zone through the real 2D UI controls (including a duplicate closing vertex)
        win.map_editor.set_tool(EditorTool.PROP)
        bar = win.map_editor.tool_options_bar
        bar.prop_mode_buttons[PropToolMode.ZONE].click()
        bar.prop_zone_kind_combo.setCurrentIndex(bar.prop_zone_kind_combo.findData(PropZoneKind.EXCLUSION))
        assert bar.prop_zone_kind is PropZoneKind.EXCLUSION

        win.map_editor._prop_zone_points = [*poly, poly[-1]]
        win.map_editor.finish_active_prop_zone()
        win.wait_for_appearance()
        app.processEvents()

        # Zone committed as EXCLUSION (never FOREST) and deduplicated cleanly
        excl_zones = [z for z in ctrl.state.prop_zones if z.kind is PropZoneKind.EXCLUSION]
        assert len(excl_zones) == 1
        assert len(excl_zones[0].points) == 4

        # Zero props inside polygon across 2D controller AND core export all_prop_placements!
        props_after = ctrl.prop_placements()
        assert not any(point_in_polygon(p.x, p.y, poly) for p in props_after)
        export_props = all_prop_placements(
            ctrl.state, ctrl.terrain_result.heightfield, _prop_settings_for(ctrl.state)
        )
        assert props_after == export_props
        assert not any(point_in_polygon(p.x, p.y, poly) for p in export_props)

        # Painting MapEditor in Terrain view MUST NOT crash in either Prop-Zone or Select mode
        img_zone_mode = win.map_editor.grab().toImage()
        assert not img_zone_mode.isNull()
        win.map_editor.set_tool(EditorTool.SELECT)
        app.processEvents()
        img_select_mode = win.map_editor.grab().toImage()
        assert not img_select_mode.isNull()

        # 'Terrain' view mode and clean base terrain RGB stay completely intact
        assert win.map_editor.view_mode == VIEW_TERRAIN
        assert win.map_editor.showing_game_look is True
        assert np.array_equal(win.session.appearance_cache.rgb_3d, rgb3d_before)

        # Appearance image pixels: untouched outside exclusion zone, cleared back to bare terrain inside
        rgb2d_after = win.session.appearance_cache.rgb_2d
        hf = ctrl.terrain_result.heightfield
        rows, cols = rgb2d_after.shape[:2]
        px_hu = max(hf.world_width_hu, hf.world_height_hu) / float(max(rows, cols))
        xs = -hf.world_width_hu / 2.0 + (np.arange(cols) + 0.5) * px_hu
        ys = hf.world_height_hu / 2.0 - (np.arange(rows) + 0.5) * px_hu
        gx, gy = np.meshgrid(xs, ys)
        margin = 700.0
        outside = (
            (gx < target.x - r - margin)
            | (gx > target.x + r + margin)
            | (gy < target.y - r - margin)
            | (gy > target.y + r + margin)
        )
        max_out_diff = int(
            np.abs(rgb2d_before[outside].astype(np.int16) - rgb2d_after[outside].astype(np.int16)).max()
        )
        assert max_out_diff <= 1

        inner_core = (
            (gx > target.x - r + 450.0)
            & (gx < target.x + r - 450.0)
            & (gy > target.y - r + 450.0)
            & (gy < target.y + r - 450.0)
        )
        assert int(np.any(rgb2d_before[inner_core] != rgb2d_after[inner_core], axis=-1).sum()) > 100
        assert np.array_equal(rgb2d_after[inner_core], rgb3d_before[inner_core])

        # Verify unselected Terrain view widget pixels inside the clearing have NO red fill wash!
        center_sc = win.map_editor.transform.world_to_screen(Point2D(target.x, target.y))
        cx, cy = int(round(center_sc.x)), int(round(center_sc.y))
        widget_rgb = _qimage_rgb_array(img_select_mode)
        if 4 <= cy < widget_rgb.shape[0] - 4 and 4 <= cx < widget_rgb.shape[1] - 4:
            # Sample bare-terrain reference by toggling prop_zones temporarily off
            patch_with_zone = widget_rgb[cy - 3 : cy + 4, cx - 3 : cx + 4].astype(np.int16)
            # Green channel should still dominate red on grassy canyon ground (no red tinting!)
            assert float(patch_with_zone[..., 1].mean()) >= float(patch_with_zone[..., 0].mean()) - 15.0

        # Single atomic Undo restores exclusion zone + removed manual + edited generated props!
        ctrl.undo()
        win.wait_for_appearance()
        app.processEvents()
        assert len([p for p in ctrl.prop_placements() if point_in_polygon(p.x, p.y, poly)]) == len(in_before)

        # Redo clears them again
        ctrl.redo()
        win.wait_for_appearance()
        app.processEvents()
        assert not any(point_in_polygon(p.x, p.y, poly) for p in ctrl.prop_placements())
    finally:
        win.close()


def test_exclusion_zone_does_not_force_props_overlay_on_when_hidden(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gd = _make_fake_game_dir(tmp_path)
    monkeypatch.setattr("ui.appearance_worker.game_texture_source", lambda _g: _SolidTextureSource())

    ctrl = ProjectController(_canyon_state_with_terrain())
    win = MainWindow(ctrl, game_dir=gd)
    monkeypatch.setattr(win, "_confirm_discard_if_dirty", lambda: True)
    win.resize(900, 600)
    win.show()
    try:
        win.wait_for_appearance()
        app.processEvents()

        # User explicitly hides Props overlay in Terrain view
        win.map_editor.set_overlay_flags(replace(win.map_editor.overlay_flags, props=False))
        app.processEvents()
        assert win.map_editor.overlay_flags.props is False
        bare_before = _qimage_rgb_array(win.map_editor.appearance_qimage)

        target = next(p for p in ctrl.prop_placements() if p.kind_id in ("tree", "tree_small"))
        r = 1200.0
        poly = (
            Point2D(target.x - r, target.y - r),
            Point2D(target.x + r, target.y - r),
            Point2D(target.x + r, target.y + r),
            Point2D(target.x - r, target.y + r),
        )
        win.map_editor.set_tool(EditorTool.PROP)
        bar = win.map_editor.tool_options_bar
        bar.prop_mode_buttons[PropToolMode.ZONE].click()
        bar.prop_zone_kind_combo.setCurrentIndex(bar.prop_zone_kind_combo.findData(PropZoneKind.EXCLUSION))
        win.map_editor._prop_zone_points = list(poly)
        win.map_editor.finish_active_prop_zone()
        win.wait_for_appearance()
        app.processEvents()

        # Props overlay MUST stay False, and displayed bare terrain image MUST stay identical
        assert win.map_editor.overlay_flags.props is False
        bare_after = _qimage_rgb_array(win.map_editor.appearance_qimage)
        assert np.array_equal(bare_before, bare_after)

        # When user later toggles Props ON, the fresh appearance already excludes props in the clearing
        win.map_editor.set_overlay_flags(replace(win.map_editor.overlay_flags, props=True))
        app.processEvents()
        assert not any(point_in_polygon(p.x, p.y, poly) for p in ctrl.prop_placements())
        assert not win.map_editor.grab().toImage().isNull()
    finally:
        win.close()


def test_3d_viewport_exclusion_zone_sync_symmetry_and_undo(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gd = _make_fake_game_dir(tmp_path)
    monkeypatch.setattr("ui.appearance_worker.game_texture_source", lambda _g: _SolidTextureSource())

    ctrl = ProjectController(_canyon_state_with_terrain())
    win = MainWindow(ctrl, game_dir=gd)
    monkeypatch.setattr(win, "_confirm_discard_if_dirty", lambda: True)
    win.resize(960, 640)
    win.show()
    try:
        win.wait_for_appearance()
        app.processEvents()

        # Switch to 3D viewport and enable 180° symmetry
        win.map_editor.set_view_mode(VIEW_3D, user=True)
        app.processEvents()
        vp = win.viewport_3d
        assert vp is not None
        vp.set_symmetry_mode(SymmetryMode.POINT_180)

        target = next(p for p in ctrl.prop_placements() if abs(p.x) > 800.0 or abs(p.y) > 800.0)
        r = 1200.0
        poly = (
            Point2D(target.x - r, target.y - r),
            Point2D(target.x + r, target.y - r),
            Point2D(target.x + r, target.y + r),
            Point2D(target.x - r, target.y + r),
        )
        ctrl.add_manual_prop("tree", target.x, target.y, symmetry_mode=SymmetryMode.POINT_180)
        app.processEvents()

        vp.set_tool(EditorTool.PROP)
        bar3d = vp.tool_options_bar
        bar3d.prop_mode_buttons[PropToolMode.ZONE].click()
        bar3d.prop_zone_kind_combo.setCurrentIndex(bar3d.prop_zone_kind_combo.findData(PropZoneKind.EXCLUSION))
        assert bar3d.prop_zone_kind is PropZoneKind.EXCLUSION

        vp._prop_zone_points = list(poly)
        vp.finish_active_prop_zone_3d()
        win.wait_for_appearance()
        app.processEvents()

        excl_zones = [z for z in ctrl.state.prop_zones if z.kind is PropZoneKind.EXCLUSION]
        assert len(excl_zones) == 2

        # 3D canvas props, controller props, and export placements all have 0 props in BOTH symmetric zones
        for z in excl_zones:
            assert not any(point_in_polygon(p.x, p.y, z.points) for p in vp.canvas._props)
            assert not any(point_in_polygon(p.x, p.y, z.points) for p in ctrl.prop_placements())

        # 3D grass tuft mesh also excludes both symmetric exclusion polygons
        hf = ctrl.terrain_result.heightfield
        grass = build_grass_tuft_mesh(
            hf,
            style=ctrl.state.terrain_settings.style,
            water_level_hu=ctrl.terrain_result.water_level_hu,
            seed=ctrl.state.seed,
            exclusion_zones=tuple(excl_zones),
            max_tufts=1200,
        )
        if grass.vertex_count > 0:
            tufts = grass.vertices.reshape(-1, 12, 8)
            gx = 0.5 * (tufts[:, 0, 0] + tufts[:, 1, 0])
            gy = 0.5 * (tufts[:, 0, 1] + tufts[:, 1, 1])
            for z in excl_zones:
                assert not np.any(points_in_polygon(gx, gy, z.points))

        # Switching back to 2D 'Terrain' view renders cleanly with updated props & appearance
        win.map_editor.set_view_mode(VIEW_TERRAIN, user=True)
        app.processEvents()
        assert win.map_editor.view_mode == VIEW_TERRAIN
        assert not win.map_editor.grab().toImage().isNull()

        # Single Undo restores both symmetric zones and the manual props in 3D & 2D
        ctrl.undo()
        win.wait_for_appearance()
        app.processEvents()
        assert len(ctrl.state.prop_zones) == 0
        assert len(ctrl.state.manual_props) == 2
    finally:
        win.close()


def test_map_editor_ramp_preview_badge_does_not_crash_paint(
    app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctrl = ProjectController(_canyon_state_with_terrain())
    win = MainWindow(ctrl, game_dir=None)
    monkeypatch.setattr(win, "_confirm_discard_if_dirty", lambda: True)
    win.resize(900, 600)
    win.show()
    try:
        win.map_editor.set_tool(EditorTool.SCULPT)
        win.map_editor.tool_options_bar._set_sculpt_kind(SculptKind.RAMP)
        win.map_editor._hover_world = Point2D(500.0, 0.0)
        win.map_editor._press_sculpt(Point2D(-500.0, 0.0))
        win.map_editor._update_sculpt(Point2D(500.0, 0.0))
        app.processEvents()
        img = win.map_editor.grab().toImage()
        assert not img.isNull()
    finally:
        win.close()
