"""Tests for pure-core Walk/Tank playtest simulation and 3D viewport integration."""

from __future__ import annotations

import math

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from core import HeightField, generate_random_layout, generate_terrain
from core.playtest_sim import (
    DEFAULT_VEHICLE_ID,
    EMPIRES_VEHICLES,
    INFANTRY_EYE_CROUCH_HU,
    INFANTRY_EYE_STAND_HU,
    PlaytestInput,
    PlaytestMode,
    PlaytestWorld,
    TANK_GUN_MAX_DEPRESSION_DEG,
    TANK_GUN_MAX_ELEVATION_DEG,
    TractionState,
    adjust_tank_follow_camera,
    create_playtest_state,
    find_playtest_spawn_point,
    get_vehicle_spec,
    playtest_camera_pose,
    step_playtest,
    unstuck_vehicle,
)
from core.playtest_vehicles import EMPIRES_TIRE_TERRAIN_FRICTION, SOURCE_MPH_TO_HU_S
from ui.gl_scene_3d import source_angle_matrix_rows
from ui.map_layers import MapOverlayFlags
from ui.playtest_mode_3d import (
    _hull_rotation_matrix,
    build_tank_preview_mesh,
    build_vehicle_mdl_instances,
    format_playtest_telemetry,
    rotation_matrix_to_source_angles,
)
from ui.project_controller import ProjectController, new_project_state
from ui.viewport_3d import TerrainViewport3D


def _flat_world(
    *,
    width_hu: float = 8192.0,
    height_hu: float = 8192.0,
    z_hu: float = 100.0,
    water_level_hu: float | None = None,
    obstacles: tuple[tuple[float, float, float], ...] = (),
) -> PlaytestWorld:
    grid = np.full((65, 65), z_hu, dtype=np.float64)
    hf = HeightField(grid, width_hu, height_hu)
    return PlaytestWorld.from_heightfield(hf, water_level_hu=water_level_hu, obstacles=obstacles)


def _sloped_world(slope_deg: float, *, width_hu: float = 8192.0, height_hu: float = 8192.0) -> PlaytestWorld:
    """Plane sloping upward toward +Y (north) at exact ``slope_deg``."""

    ys = np.linspace(-height_hu * 0.5, height_hu * 0.5, 65)
    grade = math.tan(math.radians(slope_deg))
    col = (ys + height_hu * 0.5) * grade
    grid = np.broadcast_to(col[:, None], (65, 65)).copy()
    hf = HeightField(grid, width_hu, height_hu)
    return PlaytestWorld.from_heightfield(hf)


def _ridge_world() -> PlaytestWorld:
    """Flat south floor with a sharp ridge crest 300 HU north of the origin."""

    width_hu = 8192.0
    height_hu = 8192.0
    ys = np.linspace(-height_hu * 0.5, height_hu * 0.5, 129)
    z_profile = 100.0 + 360.0 * np.exp(-((ys - 320.0) / 140.0) ** 2)
    grid = np.broadcast_to(z_profile[:, None], (129, 129)).copy()
    hf = HeightField(grid, width_hu, height_hu)
    return PlaytestWorld.from_heightfield(hf)


def test_infantry_walk_eye_height_crouch_sprint_and_jump() -> None:
    world = _flat_world(z_hu=120.0)
    st = create_playtest_state(world, PlaytestMode.WALK, 0.0, 0.0, yaw_deg=0.0)
    pose_stand = playtest_camera_pose(st, world)
    assert math.isclose(pose_stand.eye[2], 120.0 + INFANTRY_EYE_STAND_HU, abs_tol=1e-3)

    # Walk forward
    st_walk = step_playtest(st, world, PlaytestInput(forward=1.0), 0.05)
    # Sprint forward
    st_sprint = step_playtest(st, world, PlaytestInput(forward=1.0, sprint=True), 0.05)
    assert st_sprint.y > st_walk.y > st.y

    # Crouch smoothly lowers eye height to 28 HU
    st_crouch = st
    for _ in range(5):
        st_crouch = step_playtest(st_crouch, world, PlaytestInput(crouch=True), 0.05)
    pose_crouch = playtest_camera_pose(st_crouch, world)
    assert st_crouch.crouching is True
    assert math.isclose(pose_crouch.eye[2], 120.0 + INFANTRY_EYE_CROUCH_HU, abs_tol=1e-3)

    # Jump lifts off ground and eventually lands back on ground
    st_air = step_playtest(st, world, PlaytestInput(jump=True), 0.05)
    assert st_air.grounded is False
    assert st_air.z > 120.0
    assert st_air.traction is TractionState.AIRBORNE
    cur = st_air
    for _ in range(30):
        cur = step_playtest(cur, world, PlaytestInput(), 0.05)
    assert cur.grounded is True
    assert math.isclose(cur.z, 120.0, abs_tol=1e-3)


def test_infantry_blocked_on_cliff_and_swims_in_water() -> None:
    cliff = _sloped_world(56.0)
    st = create_playtest_state(cliff, PlaytestMode.WALK, 0.0, 0.0, yaw_deg=0.0)
    moved = step_playtest(st, cliff, PlaytestInput(forward=1.0), 0.05)
    # Should not climb uphill on a 56-deg cliff
    assert moved.y <= st.y + 1e-3
    assert moved.traction is TractionState.STALL

    ocean = _flat_world(z_hu=-120.0, water_level_hu=0.0)
    swimmer = create_playtest_state(ocean, PlaytestMode.WALK, 0.0, 0.0, yaw_deg=0.0)
    assert swimmer.submerged is True
    assert swimmer.traction is TractionState.SWIMMING
    swimmer2 = step_playtest(swimmer, ocean, PlaytestInput(forward=1.0), 0.05)
    assert swimmer2.submerged is True
    assert swimmer2.y > swimmer.y


def test_playtest_border_clamp_and_obstacle_pushout() -> None:
    world = _flat_world(width_hu=4096.0, height_hu=4096.0, obstacles=((0.0, 120.0, 100.0),))
    st = create_playtest_state(world, PlaytestMode.WALK, 5000.0, 5000.0)
    assert st.hit_border is True
    assert st.x < 2048.0 and st.y < 2048.0

    # Driving/walking into obstacle pushes agent outside obstacle + radius
    near = create_playtest_state(world, PlaytestMode.WALK, 0.0, 110.0)
    assert math.hypot(near.x - 0.0, near.y - 120.0) >= 119.5


def test_tank_climbing_curve_stall_and_hull_attitude() -> None:
    flat = _flat_world()
    gentle = _sloped_world(24.0)
    steep = _sloped_world(35.0)

    def _run_tank(world: PlaytestWorld):
        st = create_playtest_state(world, PlaytestMode.TANK, 0.0, 0.0, yaw_deg=0.0)
        for _ in range(40):
            st = step_playtest(st, world, PlaytestInput(forward=1.0), 0.05)
        return st

    st_flat = _run_tank(flat)
    st_gentle = _run_tank(gentle)
    st_steep = _run_tank(steep)

    assert st_flat.traction is TractionState.OK
    assert st_gentle.traction is TractionState.SLOW
    assert st_steep.traction is TractionState.STALL

    # Speed drops noticeably on 24 deg slope vs flat, and stalls/slides back on 35 deg wall
    assert st_flat.speed_hu_s > st_gentle.speed_hu_s * 1.4
    assert st_steep.speed_hu_s <= 0.0
    # Hull pitch accurately reflects slope angle (~24 deg)
    assert abs(st_gentle.hull_pitch_deg - 24.0) < 1.5


def test_tank_independent_turret_gun_depression_hull_down_and_camera_toggle() -> None:
    ridge = _ridge_world()
    st = create_playtest_state(ridge, PlaytestMode.TANK, 0.0, 0.0, yaw_deg=0.0, third_person=False)

    # Rotate turret 90 deg east without turning hull
    st = step_playtest(st, ridge, PlaytestInput(look_yaw_delta_deg=90.0), 0.02)
    assert math.isclose(st.yaw_deg, 0.0, abs_tol=1e-3)
    assert math.isclose(st.turret_yaw_deg, 90.0, abs_tol=1e-3)

    # Gun depression/elevation stays within Empires Heavy Tank limits in 1st-person gunner mode
    st_down = step_playtest(st, ridge, PlaytestInput(look_pitch_delta_deg=45.0), 0.02)
    assert st_down.gun_elevation_deg >= -TANK_GUN_MAX_DEPRESSION_DEG - 1e-3
    st_up = step_playtest(st, ridge, PlaytestInput(look_pitch_delta_deg=-60.0), 0.02)
    assert st_up.gun_elevation_deg <= TANK_GUN_MAX_ELEVATION_DEG + 1e-3

    # Facing straight into the tall ridge north (+Y) should flag crest blocked
    facing_ridge = create_playtest_state(ridge, PlaytestMode.TANK, 0.0, 0.0, yaw_deg=0.0, third_person=False)
    assert facing_ridge.hull_down_clear is False

    # Scrolling wheel down switches 1st-person -> 3rd-person, mesh becomes non-empty, wheel up returns to 1st
    assert build_tank_preview_mesh(facing_ridge).vertex_count == 0
    third = adjust_tank_follow_camera(facing_ridge, -1.0)
    assert third.third_person is True
    assert build_tank_preview_mesh(third).vertex_count > 0
    pose_third = playtest_camera_pose(third, ridge)
    assert pose_third.distance_hu > 200.0
    back_first = third
    for _ in range(8):
        back_first = adjust_tank_follow_camera(back_first, 1.0)
    assert back_first.third_person is False


def test_playtest_determinism() -> None:
    world = _sloped_world(15.0)
    inputs = [
        PlaytestInput(forward=1.0, right=0.5, look_yaw_delta_deg=3.0),
        PlaytestInput(forward=1.0, right=-0.25, look_pitch_delta_deg=-1.5),
        PlaytestInput(forward=0.0, jump=True),
    ]
    a = create_playtest_state(world, PlaytestMode.TANK, 100.0, -200.0, yaw_deg=30.0)
    b = create_playtest_state(world, PlaytestMode.TANK, 100.0, -200.0, yaw_deg=30.0)
    for inp in inputs:
        a = step_playtest(a, world, inp, 0.04)
        b = step_playtest(b, world, inp, 0.04)
    assert a == b
    text, accent = format_playtest_telemetry(a)
    assert "BE HEAVY TANK" in text and accent.startswith("#")


def test_all_14_empires_vehicles_be_and_nf_specs_mdl_rig_and_switching() -> None:
    be = [v for v in EMPIRES_VEHICLES if v.faction == "BE"]
    nf = [v for v in EMPIRES_VEHICLES if v.faction == "NF"]
    assert len(be) == 7 and len(nf) == 7
    assert get_vehicle_spec(None).vehicle_id == DEFAULT_VEHICLE_ID

    # Exact rotation matrix -> Source AngleMatrix roundtrip
    for yaw in (0.0, 42.0, 180.0, 295.0):
        R = _hull_rotation_matrix(yaw, 14.0, -9.0)
        sp, sy, sr = rotation_matrix_to_source_angles(R)
        R2 = np.array(source_angle_matrix_rows(sp, sy, sr)).reshape(3, 3)
        assert float(np.max(np.abs(R - R2))) < 1e-6

    world = _flat_world()
    for v in EMPIRES_VEHICLES:
        st = create_playtest_state(world, PlaytestMode.TANK, 0.0, 0.0, third_person=True, vehicle_id=v.vehicle_id)
        groups = build_vehicle_mdl_instances(st)
        expected_parts = 1 + (1 if v.turret_model else 0) + (1 if v.cannon_model else 0)
        assert len(groups) == expected_parts
        assert v.hull_model in groups
        text, _accent = format_playtest_telemetry(st)
        assert v.label.upper() in text

    # Jeep (50 mph) pulls well ahead of Heavy Tank (35 mph) on flat ground
    st_jeep = create_playtest_state(world, PlaytestMode.TANK, 0.0, 0.0, vehicle_id="be_jeep")
    st_heavy = create_playtest_state(world, PlaytestMode.TANK, 0.0, 0.0, vehicle_id="be_heavy")
    for _ in range(90):
        st_jeep = step_playtest(st_jeep, world, PlaytestInput(forward=1.0), 0.05)
        st_heavy = step_playtest(st_heavy, world, PlaytestInput(forward=1.0), 0.05)
    assert st_jeep.speed_hu_s > st_heavy.speed_hu_s * 1.25

    # UI hot-swap and cycling across all 14 vehicles
    app = QApplication.instance() or QApplication([])
    state = new_project_state()
    terrain = generate_terrain(state, grid_width=49, grid_height=49)
    vp = TerrainViewport3D(ProjectController(state))
    vp.set_scene(state, terrain, MapOverlayFlags())
    vp.set_playtest_vehicle("nf_heavy")
    assert vp.playtest_mode is PlaytestMode.TANK
    assert vp._playtest.state.vehicle_id == "nf_heavy"
    assert "NF Heavy" in vp.playtest_bar.vehicle_button.text()
    vp.cycle_playtest_vehicle(1)
    assert vp._playtest.state.vehicle_id == "nf_artillery"
    vp.set_playtest_mode(PlaytestMode.EDITOR)
    vp.close()
    app.processEvents()


def test_empires_vphysics_high_centering_nose_dig_side_slip_flood_and_steering() -> None:
    # 1) Sharp narrow ridge high-centers a long Command Vehicle (beached belly, unloaded wheels)
    width_hu = 4096.0
    ys = np.linspace(-width_hu * 0.5, width_hu * 0.5, 129)
    # Sharp ridge peaking +45 HU at y=0, dropping off within 110 HU (< half_length=166 HU)
    ridge_z = 100.0 + 45.0 * np.exp(-(ys / 75.0) ** 2)
    ridge_world = PlaytestWorld.from_heightfield(
        HeightField(np.broadcast_to(ridge_z[:, None], (129, 129)).copy(), width_hu, width_hu)
    )
    beached = create_playtest_state(ridge_world, PlaytestMode.TANK, 0.0, 0.0, yaw_deg=0.0, vehicle_id="be_command")
    assert beached.belly_clearance_hu < -6.0
    assert beached.wheel_contact < 0.6
    assert beached.traction is TractionState.HIGH_CENTERED
    # Pressing R (unstuck) moves vehicle cleanly off the sharp ridge onto level ground
    rescued = unstuck_vehicle(beached, ridge_world)
    assert rescued.traction is TractionState.OK
    assert rescued.belly_clearance_hu >= 4.0

    # 2) Abrupt steep bank directly ahead triggers NOSE_DIG (bumper impact stops forward velocity)
    step_z = np.where(ys >= 164.0, 100.0 + np.minimum(95.0, (ys - 164.0) * 1.45), 100.0)
    bank_world = PlaytestWorld.from_heightfield(
        HeightField(np.broadcast_to(step_z[:, None], (129, 129)).copy(), width_hu, width_hu)
    )
    st_bank = create_playtest_state(bank_world, PlaytestMode.TANK, 0.0, 0.0, yaw_deg=0.0, vehicle_id="be_heavy")
    st_bank = step_playtest(st_bank, bank_world, PlaytestInput(forward=1.0), 0.05)
    assert st_bank.traction is TractionState.NOSE_DIG
    assert st_bank.speed_hu_s <= 0.0

    # 3) Side-slope causes real lateral slide (SIDE_SLIP) and extreme roll triggers TIPPING
    # Slope sloping downward toward +X (east) -> driving north (+Y) puts right track downhill (+roll)
    xs = np.linspace(-width_hu * 0.5, width_hu * 0.5, 65)
    side_30 = -xs * math.tan(math.radians(30.0)) + 2000.0
    side_world = PlaytestWorld.from_heightfield(
        HeightField(np.broadcast_to(side_30[None, :], (65, 65)).copy(), width_hu, width_hu)
    )
    st_side = create_playtest_state(side_world, PlaytestMode.TANK, 0.0, 0.0, yaw_deg=0.0, vehicle_id="be_heavy")
    for _ in range(10):
        st_side = step_playtest(st_side, side_world, PlaytestInput(forward=0.5), 0.05)
    assert st_side.traction is TractionState.SIDE_SLIP
    assert st_side.x > 3.0 and st_side.lateral_speed_hu_s > 10.0  # drifted downhill toward +X

    side_42 = -xs * math.tan(math.radians(42.0)) + 2500.0
    tip_world = PlaytestWorld.from_heightfield(
        HeightField(np.broadcast_to(side_42[None, :], (65, 65)).copy(), width_hu, width_hu)
    )
    st_tip = create_playtest_state(tip_world, PlaytestMode.TANK, 0.0, 0.0, yaw_deg=0.0, vehicle_id="be_heavy")
    assert st_tip.traction is TractionState.TIPPING

    # 4) Deep water floods the engine
    deep_water = _flat_world(z_hu=-120.0, water_level_hu=0.0)
    st_flood = create_playtest_state(deep_water, PlaytestMode.TANK, 0.0, 0.0, vehicle_id="be_jeep")
    assert st_flood.traction is TractionState.FLOODED

    # 5) Wheeled Jeep cannot spin in place when stationary, whereas tracked Heavy Tank can neutral-pivot
    flat = _flat_world()
    jeep_still = create_playtest_state(flat, PlaytestMode.TANK, 0.0, 0.0, yaw_deg=0.0, vehicle_id="be_jeep")
    jeep_turn = step_playtest(jeep_still, flat, PlaytestInput(right=1.0), 0.05)
    tank_still = create_playtest_state(flat, PlaytestMode.TANK, 0.0, 0.0, yaw_deg=0.0, vehicle_id="be_heavy")
    tank_turn = step_playtest(tank_still, flat, PlaytestInput(right=1.0), 0.05)
    assert abs(jeep_turn.yaw_deg - jeep_still.yaw_deg) < 0.1
    assert abs(tank_turn.yaw_deg - tank_still.yaw_deg) > 0.25
    # 1:1 Empires hull-coupled camera: turning tank hull rotates turret/view along with hull
    assert math.isclose(tank_turn.turret_yaw_deg, tank_turn.yaw_deg, abs_tol=1e-4)

    # Free mouse-look without holding any mouse button + auto-repeat KeyRelease guard
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QMouseEvent

    app = QApplication.instance() or QApplication([])
    state = new_project_state()
    terrain = generate_terrain(state, grid_width=49, grid_height=49)
    vp = TerrainViewport3D(ProjectController(state))
    vp.resize(800, 500)
    vp.canvas.resize(800, 464)
    vp.set_scene(state, terrain, MapOverlayFlags())
    vp.set_playtest_mode(PlaytestMode.TANK, spawn_xy=(0.0, 0.0))

    # Auto-repeat KeyRelease must NOT release W throttle while holding W
    vp.canvas.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_W, Qt.KeyboardModifier.NoModifier, "", False))
    assert "forward" in vp._playtest._keys_down
    vp.canvas.keyReleaseEvent(QKeyEvent(QKeyEvent.Type.KeyRelease, Qt.Key.Key_W, Qt.KeyboardModifier.NoModifier, "", True))
    assert "forward" in vp._playtest._keys_down
    vp.canvas.keyReleaseEvent(QKeyEvent(QKeyEvent.Type.KeyRelease, Qt.Key.Key_W, Qt.KeyboardModifier.NoModifier, "", False))
    assert "forward" not in vp._playtest._keys_down

    # Moving mouse without holding any button aims turret directly
    yaw_before = vp._playtest.state.turret_yaw_deg
    ev1 = QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(300.0, 200.0), QPointF(300.0, 200.0), Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    ev2 = QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(380.0, 200.0), QPointF(380.0, 200.0), Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    vp.canvas.mouseMoveEvent(ev1)
    vp.canvas.mouseMoveEvent(ev2)
    assert vp._playtest.state.turret_yaw_deg != yaw_before

    # Alt toggles cursor unlock
    vp.canvas.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Alt, Qt.KeyboardModifier.AltModifier))
    assert vp.canvas._playtest_mouselook_unlocked is True

    vp.set_playtest_mode(PlaytestMode.EDITOR)
    vp.close()
    app.processEvents()


def test_viewport_playtest_mode_and_camera_restore() -> None:
    app = QApplication.instance() or QApplication([])
    state = new_project_state()
    terrain = generate_terrain(state, grid_width=65, grid_height=65)
    controller = ProjectController(state)
    vp = TerrainViewport3D(controller)
    vp.resize(960, 600)
    vp.set_scene(state, terrain, MapOverlayFlags())

    orig_cam = (
        vp.camera.target_x,
        vp.camera.target_y,
        vp.camera.target_z,
        vp.camera.yaw_deg,
        vp.camera.pitch_deg,
        vp.camera.distance_hu,
        vp.camera.fov_deg,
    )
    vp.canvas.z_scale = 1.5

    # Enter Walk mode -> z_scale locks to 1.0, HUD visible
    vp.set_playtest_mode(PlaytestMode.WALK, spawn_xy=(0.0, 0.0))
    assert vp.playtest_mode is PlaytestMode.WALK
    assert vp.canvas._playtest_active is True
    assert vp.canvas.z_scale == 1.0
    assert vp.playtest_hud.isHidden() is False

    # Switch straight to Tank mode (keeps original saved editor camera!)
    vp.set_playtest_mode(PlaytestMode.TANK)
    assert vp.playtest_mode is PlaytestMode.TANK

    # Press W key event (synthetic logical Key_W) and tick once -> Tank moves
    before_xy = (vp._playtest.state.x, vp._playtest.state.y)
    ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_W, Qt.KeyboardModifier.NoModifier)
    vp.canvas.keyPressEvent(ev)
    vp._playtest.tick(vp._playtest_world, vp.canvas.camera, z_scale=1.0, dt_override=0.05)
    vp._playtest.tick(vp._playtest_world, vp.canvas.camera, z_scale=1.0, dt_override=0.05)
    after_xy = (vp._playtest.state.x, vp._playtest.state.y)
    assert math.hypot(after_xy[0] - before_xy[0], after_xy[1] - before_xy[1]) > 0.05

    # Escape exits playtest and restores exact editor camera + z_scale
    vp.handle_escape()
    assert vp.playtest_mode is PlaytestMode.EDITOR
    assert vp.canvas._playtest_active is False
    assert vp.playtest_hud.isHidden() is True
    assert math.isclose(vp.canvas.z_scale, 1.5, abs_tol=1e-6)
    restored = (
        vp.camera.target_x,
        vp.camera.target_y,
        vp.camera.target_z,
        vp.camera.yaw_deg,
        vp.camera.pitch_deg,
        vp.camera.distance_hu,
        vp.camera.fov_deg,
    )
    for a, b in zip(orig_cam, restored):
        assert math.isclose(a, b, abs_tol=1e-4)

    vp.close()
    app.processEvents()


def test_partial_hud_paint_event_never_clears_canvas_dirty_flag() -> None:
    """Regression: a bottom-bar clipped repaint must not swallow a pending full-canvas 3D render."""

    from PySide6.QtCore import QRect
    from PySide6.QtGui import QImage, QPaintEvent

    app = QApplication.instance() or QApplication([])
    state = new_project_state()
    terrain = generate_terrain(state, grid_width=49, grid_height=49)
    controller = ProjectController(state)
    vp = TerrainViewport3D(controller)
    vp.resize(960, 600)
    vp.canvas.resize(960, 564)
    vp.set_scene(state, terrain, MapOverlayFlags())

    # Simulate an existing rendered frame + a newly dirtied frame
    vp.canvas._last_frame = QImage(960, 564, QImage.Format.Format_RGB32)
    vp.canvas._frame_dirty = True
    renders = [0]
    vp.canvas._render_to_image = lambda: renders.__setitem__(0, renders[0] + 1)

    # Deliver a partial bottom-strip paintEvent (as caused by a HUD overlay move/resize)
    bottom_strip = QRect(120, 520, 720, 32)
    vp.canvas.paintEvent(QPaintEvent(bottom_strip))
    assert renders[0] == 0
    assert vp.canvas._frame_dirty is True

    # Full-canvas paintEvent performs the actual render
    vp.canvas.paintEvent(QPaintEvent(vp.canvas.rect()))
    assert renders[0] == 1

    vp.close()
    app.processEvents()


def test_exact_empires_vpk_speeds_and_no_false_stuck_on_rolling_hills() -> None:
    """Exact vehicle_engines.txt top mph, jeeptire friction, and smooth rolling-hill traversal."""

    # All vehicles use Empires jeeptire (1.337) x dirt/grass (0.80) combined friction 1.034
    for v in EMPIRES_VEHICLES:
        assert math.isclose(v.tire_friction, EMPIRES_TIRE_TERRAIN_FRICTION, abs_tol=1e-4)

    flat = _flat_world(width_hu=32768.0, height_hu=32768.0)
    expected_mph = {
        "be_jeep": 75.0,
        "nf_jeep": 70.0,
        "be_apc": 35.0,
        "be_afv": 45.0,
        "be_medium": 35.0,
        "be_heavy": 25.0,
        "be_artillery": 32.0,
        "be_command": 30.0,
    }
    for vid, target_mph in expected_mph.items():
        st = create_playtest_state(flat, PlaytestMode.TANK, 0.0, -10000.0, yaw_deg=0.0, vehicle_id=vid)
        for _ in range(200):
            st = step_playtest(st, flat, PlaytestInput(forward=1.0), 0.05)
        reached_mph = st.speed_hu_s / SOURCE_MPH_TO_HU_S
        assert math.isclose(reached_mph, target_mph, abs_tol=0.6), (vid, reached_mph, target_mph)

    # Smooth 15-deg rolling hills & concave valley bottoms must NEVER false-trigger HIGH_CENTERED or NOSE_DIG
    ys = np.linspace(-8192.0, 8192.0, 257)
    hills = 100.0 + 260.0 * np.sin(2.0 * math.pi * ys / 6000.0)
    hill_world = PlaytestWorld.from_heightfield(
        HeightField(np.broadcast_to(hills[:, None], (257, 257)).copy(), 16384.0, 16384.0)
    )
    for vid in ("be_jeep", "be_heavy", "be_command"):
        st = create_playtest_state(hill_world, PlaytestMode.TANK, 0.0, -6000.0, yaw_deg=0.0, vehicle_id=vid)
        for _ in range(160):
            st = step_playtest(st, hill_world, PlaytestInput(forward=1.0), 0.05)
            assert st.traction not in (TractionState.HIGH_CENTERED, TractionState.NOSE_DIG, TractionState.STALL)
            assert st.wheel_contact >= 0.85
        assert st.y > -3800.0


def test_base_adjacent_spawn_and_mode_bar_focus_policy() -> None:
    """Entering Drive/Walk spawns beside the matching faction Base facing the lane; buttons never steal focus."""

    state = generate_random_layout(new_project_state(), seed=42)
    terrain = generate_terrain(state, grid_width=65, grid_height=65)
    world = PlaytestWorld.from_heightfield(terrain.heightfield, water_level_hu=terrain.water_level_hu)
    assert state.be_base is not None and state.nf_base is not None
    be_xy = (float(state.be_base.x), float(state.be_base.y))
    nf_xy = (float(state.nf_base.x), float(state.nf_base.y))

    # Pure-core spawn checks for BE and NF
    bx, by, byaw = find_playtest_spawn_point(
        world, PlaytestMode.TANK, anchor_xy=be_xy, look_target_xy=nf_xy, vehicle_id="be_heavy"
    )
    assert 250.0 <= math.hypot(bx - be_xy[0], by - be_xy[1]) <= 1400.0
    st_be = create_playtest_state(world, PlaytestMode.TANK, bx, by, yaw_deg=byaw, vehicle_id="be_heavy")
    assert st_be.traction is TractionState.OK
    assert st_be.wheel_contact >= 0.90
    # Facing generally toward NF base
    lane_dx, lane_dy = nf_xy[0] - bx, nf_xy[1] - by
    lane_len = math.hypot(lane_dx, lane_dy)
    fwd_x, fwd_y = math.sin(math.radians(byaw)), math.cos(math.radians(byaw))
    assert (fwd_x * lane_dx + fwd_y * lane_dy) / max(lane_len, 1.0) > 0.7

    nx, ny, nyaw = find_playtest_spawn_point(
        world, PlaytestMode.TANK, anchor_xy=nf_xy, look_target_xy=be_xy, vehicle_id="nf_heavy"
    )
    assert 250.0 <= math.hypot(nx - nf_xy[0], ny - nf_xy[1]) <= 1400.0
    st_nf = create_playtest_state(world, PlaytestMode.TANK, nx, ny, yaw_deg=nyaw, vehicle_id="nf_heavy")
    assert st_nf.traction is TractionState.OK

    # Viewport integration: BE vehicle spawns at BE base, NF vehicle from Editor spawns at NF base,
    # hot-swap keeps current position, and PlaytestModeBar buttons all have NoFocus.
    app = QApplication.instance() or QApplication([])
    vp = TerrainViewport3D(ProjectController(state))
    vp.resize(960, 600)
    vp.set_scene(state, terrain, MapOverlayFlags())

    for btn in list(vp.playtest_bar._buttons.values()) + [vp.playtest_bar.vehicle_button]:
        assert btn.focusPolicy() is Qt.FocusPolicy.NoFocus

    vp.set_playtest_mode(PlaytestMode.TANK)
    assert vp._playtest.state is not None
    assert math.hypot(vp._playtest.state.x - be_xy[0], vp._playtest.state.y - be_xy[1]) < 1500.0
    assert vp.canvas.focusNextPrevChild(True) is False

    # Hot-swapping while already driving keeps position
    prev_xy = (vp._playtest.state.x, vp._playtest.state.y)
    vp.set_playtest_vehicle("nf_heavy")
    assert math.hypot(vp._playtest.state.x - prev_xy[0], vp._playtest.state.y - prev_xy[1]) < 20.0

    # Entering fresh with an NF vehicle spawns beside NF Base
    vp.set_playtest_mode(PlaytestMode.EDITOR)
    vp.set_playtest_vehicle("nf_heavy")
    assert vp._playtest.state is not None
    assert math.hypot(vp._playtest.state.x - nf_xy[0], vp._playtest.state.y - nf_xy[1]) < 1500.0

    vp.set_playtest_mode(PlaytestMode.EDITOR)
    vp.close()
    app.processEvents()


def test_playtest_structures_bridge_drive_bunker_floor_and_casemate_yaw() -> None:
    from core import StructureKind, StructurePrefab
    from core.playtest_sim import playtest_camera_pose

    xs = np.linspace(-2048.0, 2048.0, 65)
    river_profile = np.where(np.abs(xs) <= 320.0, -140.0, 64.0)
    hf = HeightField(np.tile(river_profile, (65, 1)), 4096.0, 4096.0)
    bridge = StructurePrefab(
        "br-1", StructureKind.BRIDGE, 0.0, 0.0, yaw_degrees=0.0, length_hu=1280.0, width_hu=448.0, height_hu=256.0
    )
    bunker = StructurePrefab(
        "bk-1", StructureKind.BUNKER, -1000.0, 800.0, yaw_degrees=0.0, length_hu=512.0, width_hu=512.0, height_hu=256.0
    )
    world = PlaytestWorld.from_heightfield(hf, water_level_hu=0.0, structures=(bridge, bunker))

    # 1) Driving across bridge spans the water cleanly (never flooded)
    st = create_playtest_state(world, PlaytestMode.TANK, -480.0, 0.0, yaw_deg=90.0, vehicle_id="be_heavy")
    for _ in range(30):
        st = step_playtest(st, world, PlaytestInput(forward=1.0), 0.05)
    assert st.traction is not TractionState.FLOODED
    assert st.z > 0.0

    # 2) Walking inside bunker stays on interior floor (doesn't teleport onto roof)
    walk = create_playtest_state(world, PlaytestMode.WALK, bunker.x, bunker.y, yaw_deg=0.0)
    assert walk.z < 64.0 + bunker.height_hu * 0.75

    # 3) Artillery casemate yaw clamps within +-18 degrees
    arty = create_playtest_state(world, PlaytestMode.TANK, -1000.0, -800.0, yaw_deg=0.0, vehicle_id="be_artillery")
    turned = step_playtest(arty, world, PlaytestInput(look_yaw_delta_deg=80.0), 0.05)
    rel_yaw = abs(((turned.turret_yaw_deg - turned.yaw_deg + 180.0) % 360.0) - 180.0)
    assert rel_yaw <= 18.0 + 1e-6

    # 4) 3rd-person camera pose returns finite eye & positive distance_hu
    pose = playtest_camera_pose(st, world, z_scale=1.0)
    assert pose.distance_hu > 0.0 and all(math.isfinite(v) for v in pose.eye)
