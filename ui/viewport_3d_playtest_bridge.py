"""Playtest mode lifecycle, vehicle switching, and idle-tick bridge for ``TerrainViewport3D``.

Behavior-neutral structural extraction from ``ui/viewport_3d.py`` keeping all
viewport modules cleanly under their line-count ratchets. Zero ``source.*`` imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QTimer

from core.playtest_sim import PlaytestMode

from .gl_graphics_profile import evaluate_playtest_idle_step
from .playtest_mode_3d import build_tank_preview_mesh, build_vehicle_mdl_instances

if TYPE_CHECKING:
    from .viewport_3d import TerrainViewport3D


def set_playtest_mode_3d(
    vp: TerrainViewport3D,
    mode: PlaytestMode,
    *,
    spawn_xy: tuple[float, float] | None = None,
) -> None:
    """Switch between 3D Editor, Infantry Walk (64 HU), and Heavy Tank Drive modes."""
    if mode is PlaytestMode.EDITOR:
        vp._focus_shortcut.setEnabled(True)
        vp._ground_shortcut.setEnabled(True)
        vp._playtest_timer.stop()
        was_active = vp._playtest.stop(vp.canvas.camera)
        vp._playtest_world = None
        vp.canvas.set_playtest_mouselook(False)
        vp.canvas.set_playtest_vehicle_mesh(None)
        if was_active:
            vp.canvas.z_scale = vp._playtest_saved_z_scale
            vp.canvas._shadow_map.mark_dirty()
        vp._sync_z_scale_controls()
        vp.playtest_bar.set_mode(PlaytestMode.EDITOR)
        vp.playtest_hud.update_state(None)
        vp.canvas.camera_changed.emit()
        vp._position_floating()
        vp.canvas._mark_dirty_and_update()
        return

    world = vp._build_playtest_world()
    if world is None:
        vp.playtest_bar.set_mode(PlaytestMode.EDITOR)
        return

    entering_fresh = not vp._playtest.active
    if entering_fresh:
        vp._cancel_active_gesture()
        vp._playtest_saved_z_scale = float(vp.canvas.z_scale)
        vp.canvas.z_scale = 1.0
        vp.canvas._shadow_map.mark_dirty()

    spawn_yaw_deg: float | None = None
    if entering_fresh and spawn_xy is None:
        sx, sy, spawn_yaw_deg = vp._default_playtest_spawn(world, mode, vp._playtest.vehicle_id)
        spawn_xy = (sx, sy)

    vp._focus_shortcut.setEnabled(False)
    vp._ground_shortcut.setEnabled(False)
    vp._playtest_world = world
    vp.canvas.set_playtest_mouselook(True, unlocked=False)
    vp.cursor_hud.setVisible(False)
    vp._playtest.start(
        mode,
        world,
        vp.canvas.camera,
        spawn_xy=spawn_xy,
        spawn_yaw_deg=spawn_yaw_deg,
        z_scale=1.0,
    )
    vp._sync_z_scale_controls()
    vp._playtest_timer.setInterval(16)
    if not vp._playtest_timer.isActive():
        vp._playtest_timer.start()
    vp.canvas.setFocus()
    QTimer.singleShot(0, vp.canvas.setFocus)
    vp.canvas.camera_changed.emit()
    vp._position_floating()
    vp.canvas._mark_dirty_and_update()


def set_playtest_vehicle_3d(vp: TerrainViewport3D, vehicle_id: str) -> None:
    """Select an Empires BE/NF vehicle and enter (or hot-swap in) Drive mode."""
    vp._playtest.vehicle_id = vehicle_id
    vp.playtest_bar.set_vehicle_id(vehicle_id)
    if vp._playtest.active and vp._playtest.mode is PlaytestMode.TANK and vp._playtest_world is not None:
        vp._playtest.start(
            PlaytestMode.TANK,
            vp._playtest_world,
            vp.canvas.camera,
            z_scale=1.0,
            vehicle_id=vehicle_id,
        )
        vp.canvas.setFocus()
        QTimer.singleShot(0, vp.canvas.setFocus)
        vp.canvas.camera_changed.emit()
        vp._position_floating()
        vp.canvas._mark_dirty_and_update()
        return
    vp.set_playtest_mode(PlaytestMode.TANK)


def cycle_playtest_vehicle_3d(vp: TerrainViewport3D, delta: int) -> None:
    if vp._playtest_world is None or not vp._playtest.active or vp._playtest.mode is not PlaytestMode.TANK:
        return
    vid = vp._playtest.cycle_vehicle(delta, vp._playtest_world, vp.canvas.camera, z_scale=1.0)
    vp.playtest_bar.set_vehicle_id(vid)
    vp.canvas.camera_changed.emit()
    vp.canvas._mark_dirty_and_update()


def unstuck_playtest_vehicle_3d(vp: TerrainViewport3D) -> None:
    if vp._playtest_world is None:
        return
    if vp._playtest.unstuck(vp._playtest_world, vp.canvas.camera, z_scale=vp.canvas.z_scale):
        vp.canvas.camera_changed.emit()
        vp.canvas._mark_dirty_and_update()


def toggle_playtest_tank_camera_3d(vp: TerrainViewport3D) -> None:
    if vp._playtest_world is None:
        return
    if vp._playtest.toggle_tank_camera(vp._playtest_world, vp.canvas.camera, z_scale=vp.canvas.z_scale):
        vp.canvas.camera_changed.emit()
        vp.canvas._mark_dirty_and_update()


def handle_playtest_look_3d(vp: TerrainViewport3D, dx_px: float, dy_px: float) -> None:
    if vp._playtest_world is None:
        return
    if vp._playtest.apply_mouse_look(dx_px, dy_px, vp._playtest_world, vp.canvas.camera, z_scale=vp.canvas.z_scale) is not None:
        vp.canvas.camera_changed.emit()
        vp.canvas._mark_dirty_and_update()


def handle_playtest_wheel_3d(vp: TerrainViewport3D, steps: float) -> None:
    if vp._playtest_world is None:
        return
    if vp._playtest.apply_wheel(steps, vp._playtest_world, vp.canvas.camera, z_scale=vp.canvas.z_scale):
        vp.canvas.camera_changed.emit()
        vp.canvas._mark_dirty_and_update()


def wake_playtest_timer_3d(vp: TerrainViewport3D) -> None:
    vp._playtest_idle_ticks = 0
    if not vp._playtest.active:
        return
    if not vp._playtest_timer.isActive() or vp._playtest_timer.interval() != 16:
        vp._playtest.reset_tick_clock()
        vp._playtest_timer.setInterval(16)
        if not vp._playtest_timer.isActive():
            vp._playtest_timer.start()


def on_playtest_tick_3d(vp: TerrainViewport3D) -> None:
    if not vp._playtest.active or vp._playtest_world is None:
        vp._playtest_timer.stop()
        return
    prev = vp._playtest.state
    nxt = vp._playtest.tick(vp._playtest_world, vp.canvas.camera, z_scale=vp.canvas.z_scale)
    if nxt is not None and nxt != prev:
        vp._playtest_idle_ticks = 0
        if vp._playtest_timer.interval() != 16:
            vp._playtest_timer.setInterval(16)
        vp.canvas.camera_changed.emit()
        vp.canvas._mark_dirty_and_update()
        return
    vp._playtest_idle_ticks += 1
    has_anim = bool(vp.canvas.show_grass or vp.canvas._water_vert_count > 0)
    should_redraw, next_ms, should_pause = evaluate_playtest_idle_step(
        vp._playtest_idle_ticks,
        has_keys_down=vp._playtest.has_active_input,
        has_animated_env=has_anim,
        is_laptop_profile=vp.canvas.is_laptop_profile,
    )
    if should_redraw:
        vp.canvas.update()
    if should_pause:
        vp._playtest_timer.stop()
    elif vp._playtest_timer.interval() != next_ms:
        vp._playtest_timer.setInterval(next_ms)


def on_playtest_state_updated_3d(vp: TerrainViewport3D, state) -> None:
    vp.playtest_hud.update_state(state)
    if state is not None and state.mode is PlaytestMode.TANK and state.third_person:
        vp.canvas.set_playtest_vehicle_mesh(
            build_tank_preview_mesh(state),
            build_vehicle_mdl_instances(state),
        )
    else:
        vp.canvas.set_playtest_vehicle_mesh(None, None)
    vp._position_floating()


__all__ = [
    "cycle_playtest_vehicle_3d",
    "handle_playtest_look_3d",
    "handle_playtest_wheel_3d",
    "on_playtest_state_updated_3d",
    "on_playtest_tick_3d",
    "set_playtest_mode_3d",
    "set_playtest_vehicle_3d",
    "toggle_playtest_tank_camera_3d",
    "unstuck_playtest_vehicle_3d",
    "wake_playtest_timer_3d",
]
