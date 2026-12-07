"""Pure-core ballistics & 2D/3D UI regression tests for the Artillery Range Finder (AP-5b)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from PySide6.QtCore import QPointF
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from core.analysis.artillery_range import (
    ARTILLERY_MAX_ELEVATION_DEG,
    ARTILLERY_MIN_ELEVATION_DEG,
    ARTILLERY_WEAPONS,
    ArtilleryWeaponId,
    EMPIRES_SV_GRAVITY_HU_S2,
    apex_height_hu,
    ballistic_flight_time_s,
    ballistic_range_for_delta_z_hu,
    compute_artillery_rings,
    effective_gravity_hu_s2,
    flat_range_at_angle_hu,
    get_artillery_weapon,
    max_flat_range_hu,
    max_range_for_delta_z_hu,
    min_flat_range_hu,
    sample_terrain_range_polygon,
)
from core.layout import Point2D
from core.terrain.heightfield import HeightField
from ui.artillery_range_tool import (
    ArtilleryRangeOptionsWidget,
    ArtilleryRangeState,
    build_artillery_range_mesh_3d,
    draw_artillery_range_2d,
    draw_artillery_range_hud_3d,
)
from ui.camera_3d import OrbitFlyCamera
from ui.main_window import MainWindow
from ui.project_controller import ProjectController, new_project_state
from ui.tools import EditorTool


# ---------------------------------------------------------------- verified Empires 2.39 physics


def test_verified_empires_vpk_constants_and_exact_flat_ranges() -> None:
    # Verified directly from empires/bin/server.dll & client.dll + scripts/vehicle_*_arty_tank.txt
    assert EMPIRES_SV_GRAVITY_HU_S2 == pytest.approx(800.0)
    assert ARTILLERY_MIN_ELEVATION_DEG == pytest.approx(15.0)
    assert ARTILLERY_MAX_ELEVATION_DEG == pytest.approx(85.0)
    assert len(ARTILLERY_WEAPONS) == 4

    expected = {
        ArtilleryWeaponId.SMALL: (2200.0, 0.8, 2200.0**2 / (0.8 * 800.0)),
        ArtilleryWeaponId.MEDIUM: (2400.0, 0.7, 2400.0**2 / (0.7 * 800.0)),
        ArtilleryWeaponId.HE: (2600.0, 0.7, 2600.0**2 / (0.7 * 800.0)),
        ArtilleryWeaponId.RANGED: (2800.0, 0.6, 2800.0**2 / (0.6 * 800.0)),
    }
    ranges = []
    for wid, (spd, g_scale, exact_r) in expected.items():
        spec = get_artillery_weapon(wid)
        assert spec.speed_hu_s == pytest.approx(spd)
        assert spec.gravity_scale == pytest.approx(g_scale)
        assert effective_gravity_hu_s2(spec) == pytest.approx(g_scale * 800.0)
        r_max = max_flat_range_hu(spec)
        assert r_max == pytest.approx(exact_r, rel=1e-9)
        # 85° minimum high-angle dead-zone range
        assert min_flat_range_hu(spec) == pytest.approx(exact_r * math.sin(math.radians(170.0)), rel=1e-9)
        assert ballistic_flight_time_s(spec, 45.0, 0.0) == pytest.approx(
            2.0 * spd * math.sin(math.radians(45.0)) / (g_scale * 800.0), rel=1e-9
        )
        assert apex_height_hu(spec, 45.0) == pytest.approx(exact_r * 0.25, rel=1e-9)
        ranges.append(r_max)

    # Strict monotonic ordering: Small < Medium < HE < Ranged
    assert ranges == sorted(ranges)
    assert ranges[0] == pytest.approx(7562.5)
    assert ranges[3] == pytest.approx(16333.333333333334)


def test_elevation_limits_and_delta_z_ballistic_monotonicity() -> None:
    small = get_artillery_weapon(ArtilleryWeaponId.SMALL)
    # When barrel limit excludes 45°, max range clamps to closest legal elevation
    r_high_only = max_flat_range_hu(small, min_elevation_deg=60.0, max_elevation_deg=85.0)
    assert r_high_only == pytest.approx(flat_range_at_angle_hu(small, 60.0), rel=1e-9)
    r_low_only = max_flat_range_hu(small, min_elevation_deg=15.0, max_elevation_deg=30.0)
    assert r_low_only == pytest.approx(flat_range_at_angle_hu(small, 30.0), rel=1e-9)

    r_flat = max_range_for_delta_z_hu(small, 0.0)
    r_downhill = max_range_for_delta_z_hu(small, -512.0)
    r_uphill = max_range_for_delta_z_hu(small, 512.0)
    assert r_downhill > r_flat > r_uphill > 0.0

    # Unreachable altitude above vertical apex v²/(2g)
    g_eff = effective_gravity_hu_s2(small)
    too_high = (small.speed_hu_s**2) / (2.0 * g_eff) + 10.0
    assert max_range_for_delta_z_hu(small, too_high) == 0.0
    assert ballistic_range_for_delta_z_hu(small, 45.0, too_high) is None


def test_terrain_adjusted_range_polygon_flat_and_sloped() -> None:
    small = get_artillery_weapon(ArtilleryWeaponId.SMALL)
    r_nom = max_flat_range_hu(small)

    # 1) Perfectly flat heightfield -> polygon radius matches nominal flat range everywhere
    flat = HeightField(
        values=np.full((65, 65), 300.0, dtype=np.float64),
        world_width_hu=24576.0,
        world_height_hu=24576.0,
    )
    poly_flat, min_r, max_r = sample_terrain_range_polygon(flat, 0.0, 0.0, small, azimuth_steps=36, radial_steps=96)
    assert len(poly_flat) == 36
    assert min_r == pytest.approx(r_nom, rel=0.02)
    assert max_r == pytest.approx(r_nom, rel=0.02)

    # 2) Sloped terrain: high east (+X -> +900 HU), low west (-X -> -900 HU)
    xs = np.linspace(-12288.0, 12288.0, 65)
    vals = np.tile((xs / 12288.0) * 900.0 + 1000.0, (65, 1))
    sloped = HeightField(values=vals, world_width_hu=24576.0, world_height_hu=24576.0)
    rings_a = compute_artillery_rings(0.0, 0.0, field=sloped, terrain_adjusted=True, weapons=(small,), azimuth_steps=36)
    rings_b = compute_artillery_rings(0.0, 0.0, field=sloped, terrain_adjusted=True, weapons=(small,), azimuth_steps=36)
    assert rings_a == rings_b  # deterministic
    ring = rings_a[0]
    assert ring.terrain_polygon_xy is not None
    # Index 0 is azimuth 0° (+X uphill); index 18 is azimuth 180° (-X downhill)
    east_x, east_y = ring.terrain_polygon_xy[0]
    west_x, west_y = ring.terrain_polygon_xy[18]
    east_reach = math.hypot(east_x, east_y)
    west_reach = math.hypot(west_x, west_y)
    assert west_reach > r_nom > east_reach


# ---------------------------------------------------------------- UI widget, 2D/3D render & MainWindow sync


def test_artillery_range_ui_widget_2d_paint_and_3d_mesh_hud() -> None:
    _app = QApplication.instance() or QApplication([])
    field = HeightField(
        values=np.full((33, 33), 200.0, dtype=np.float64),
        world_width_hu=16384.0,
        world_height_hu=16384.0,
    )
    astate = ArtilleryRangeState()
    widget = ArtilleryRangeOptionsWidget(None, state=astate)

    assert len(astate.active_weapons()) == 4
    widget.weapon_buttons[ArtilleryWeaponId.RANGED].click()
    assert len(astate.active_weapons()) == 3
    widget.weapon_buttons[ArtilleryWeaponId.RANGED].click()
    assert len(astate.active_weapons()) == 4

    widget.terrain_dz_btn.click()
    assert astate.terrain_adjusted is True
    widget.min_range_btn.click()
    assert astate.show_min_range is True

    astate.pin_at(-2000.0, -1000.0)
    widget.sync_from_state()
    assert widget.clear_pins_btn.isEnabled()
    assert "1" in widget.clear_pins_btn.text()

    live_rings, pin_sets = astate.compute_all(field, (1200.0, 600.0), include_live=True)
    assert len(live_rings) == 4
    assert len(pin_sets) == 1
    assert all(r.terrain_polygon_xy is not None for r in live_rings)

    # 2D QPainter smoke test
    img = QImage(320, 240, QImage.Format.Format_ARGB32)
    img.fill(0)
    painter = QPainter(img)
    draw_artillery_range_2d(
        painter,
        lambda x, y: QPointF(160.0 + x * 0.01, 120.0 - y * 0.01),
        0.01,
        live_rings,
        pin_sets,
        show_min_range=True,
    )
    painter.end()

    # 3D mesh + screen-projected HUD smoke test (both terrain_adjusted and flat circular)
    mesh_dz = build_artillery_range_mesh_3d(field, live_rings, pin_sets, show_min_range=True)
    assert mesh_dz.vertex_count > 0
    assert mesh_dz.vertices.shape == (mesh_dz.vertex_count, 9)
    assert np.all(np.isfinite(mesh_dz.vertices))

    astate.terrain_adjusted = False
    astate.invalidate_cache()
    live_flat, pin_flat = astate.compute_all(field, (0.0, 0.0), include_live=True)
    mesh_flat = build_artillery_range_mesh_3d(field, live_flat, pin_flat, show_min_range=True)
    assert mesh_flat.vertex_count > 0

    cam = OrbitFlyCamera()
    cam.preset_overview(16384.0, 16384.0, 200.0)
    mvp = cam.mvp_matrix(320.0 / 240.0)
    painter2 = QPainter(img)
    draw_artillery_range_hud_3d(painter2, 320.0, 240.0, mvp, field, live_flat, pin_flat)
    painter2.end()

    # Clear pins works
    widget.clear_pins_btn.click()
    assert astate.pinned_origins == []
    assert not widget.clear_pins_btn.isEnabled()


def test_main_window_artillery_range_2d_3d_shared_state() -> None:
    _app = QApplication.instance() or QApplication([])
    win = MainWindow(ProjectController(new_project_state()), game_dir=None, settings=None)
    try:
        win.map_editor.set_tool(EditorTool.ARTILLERY_RANGE)
        assert win.map_editor.tool_options_bar.artillery_range_widget.isVisibleTo(win.map_editor.tool_options_bar)
        win.map_editor._press_artillery_range(Point2D(-1024.0, 512.0))
        assert len(win._artillery_range_state.pinned_origins) == 1

        vp = win._ensure_viewport_3d()
        assert vp.artillery_range_state is win.map_editor.artillery_range_state
        assert len(vp.artillery_range_state.pinned_origins) == 1

        # Toggle Terrain ΔZ in 3D syncs to 2D
        vp.tool_options_bar.artillery_range_widget.terrain_dz_btn.click()
        assert win.map_editor.tool_options_bar.artillery_range_widget.terrain_dz_btn.isChecked()

        # Render full 2D MapEditor frame with active hover + pinned artillery rings
        win.map_editor._hover_world = Point2D(512.0, -256.0)
        win.map_editor.resize(640, 480)
        frame = QImage(640, 480, QImage.Format.Format_ARGB32)
        win.map_editor.render(frame)

        # Unpinning by clicking near pin removes it
        vp._press_artillery_range_3d(Point2D(-1000.0, 500.0))
        assert win._artillery_range_state.pinned_origins == []
    finally:
        win.close()
