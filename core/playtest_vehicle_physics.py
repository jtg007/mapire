"""Authentic Source/Empires VPhysics rigid-body & 6-wheel vehicle physics solver.

Models real Empires vehicle driving & failure modes from ``scripts/*/vehicles/ground/*.txt``:
- Effective gravity ``sv_gravity * (1 + addgravity)`` + real mass & horsepower torque curve
- 6-wheel/track raycast contact + suspension droop
- Underbelly keel clearance & high-centering (``HIGH_CENTERED`` / beached on sharp crests)
- Front/rear bumper approach-angle impact (``NOSE_DIG``)
- Lateral tire grip vs side-slope gravity (``SIDE_SLIP`` & ``TIPPING``)
- Deep-water engine flooding (``FLOODED``), ballistic crest launches (``AIRBORNE``),
  tracked neutral-pivot vs wheeled Ackermann steering, and ``R`` unstuck recovery.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

from .playtest_vehicles import VehicleSpec, get_vehicle_spec

if TYPE_CHECKING:
    from .playtest_sim import PlaytestInput, PlaytestState, PlaytestWorld


@dataclass(frozen=True)
class VehicleGroundProbe:
    """Result of 6-wheel, 3-keel belly, and front/rear bumper ground probes."""

    z_support: float
    hull_pitch_deg: float
    hull_roll_deg: float
    effective_slope_deg: float
    wheel_contact: float
    belly_clearance_hu: float
    front_approach_deg: float
    front_step_hu: float
    rear_approach_deg: float
    rear_step_hu: float


def _forward_xy(yaw_deg: float) -> tuple[float, float]:
    rad = math.radians(float(yaw_deg))
    return (math.sin(rad), math.cos(rad))


def _right_xy(yaw_deg: float) -> tuple[float, float]:
    rad = math.radians(float(yaw_deg))
    return (math.cos(rad), -math.sin(rad))


def _normalize_angle(deg: float) -> float:
    return float(deg) % 360.0


def probe_vehicle_ground(
    world: "PlaytestWorld",
    x: float,
    y: float,
    yaw_deg: float,
    spec: VehicleSpec | None = None,
) -> VehicleGroundProbe:
    """6-wheel/track raycast + 3-point underbelly clearance + corner-matched bumper probe."""

    vspec = spec or get_vehicle_spec(None)
    fx, fy = _forward_xy(yaw_deg)
    rx, ry = _right_xy(yaw_deg)
    hl = vspec.half_length_hu
    hw = vspec.half_width_hu

    z_fl = world.sample_z(x + fx * hl - rx * hw, y + fy * hl - ry * hw)
    z_fr = world.sample_z(x + fx * hl + rx * hw, y + fy * hl + ry * hw)
    z_ml = world.sample_z(x - rx * hw, y - ry * hw)
    z_mr = world.sample_z(x + rx * hw, y + ry * hw)
    z_rl = world.sample_z(x - fx * hl - rx * hw, y - fy * hl - ry * hw)
    z_rr = world.sample_z(x - fx * hl + rx * hw, y - fy * hl + ry * hw)

    z_front = 0.5 * (z_fl + z_fr)
    z_rear = 0.5 * (z_rl + z_rr)
    z_left = 0.5 * (z_fl + z_rl)
    z_right = 0.5 * (z_fr + z_rr)

    z_plane_center = 0.25 * (z_fl + z_fr + z_rl + z_rr)
    hull_pitch_deg = math.degrees(math.atan2(z_front - z_rear, max(2.0 * hl, 1.0)))
    hull_roll_deg = math.degrees(math.atan2(z_left - z_right, max(2.0 * hw, 1.0)))

    z_b_c = world.sample_z(x, y)
    z_b_f = world.sample_z(x + fx * (hl * 0.38), y + fy * (hl * 0.38))
    z_b_r = world.sample_z(x - fx * (hl * 0.38), y - fy * (hl * 0.38))
    dz_f_plane = 0.38 * 0.5 * (z_front - z_rear)
    keel_clear_c = (z_plane_center + vspec.ground_clearance_hu) - z_b_c
    keel_clear_f = (z_plane_center + dz_f_plane + vspec.ground_clearance_hu) - z_b_f
    keel_clear_r = (z_plane_center - dz_f_plane + vspec.ground_clearance_hu) - z_b_r
    belly_clearance = min(keel_clear_c, keel_clear_f, keel_clear_r)

    lift_from_belly = max(0.0, -belly_clearance)
    z_support = z_plane_center + lift_from_belly

    max_droop = max(12.0, vspec.wheel_radius_hu * 0.85)
    wheel_plane_zs = (
        z_support + 0.5 * (z_front - z_rear) + 0.5 * (z_left - z_right),
        z_support + 0.5 * (z_front - z_rear) - 0.5 * (z_left - z_right),
        z_support + 0.5 * (z_left - z_right),
        z_support - 0.5 * (z_left - z_right),
        z_support - 0.5 * (z_front - z_rear) + 0.5 * (z_left - z_right),
        z_support - 0.5 * (z_front - z_rear) - 0.5 * (z_left - z_right),
    )
    wheel_ground_zs = (z_fl, z_fr, z_ml, z_mr, z_rl, z_rr)
    contact_sum = 0.0
    for wp_z, wg_z in zip(wheel_plane_zs, wheel_ground_zs):
        gap = wp_z - wg_z
        if gap <= 4.0:
            contact_sum += 1.0
        elif gap < max_droop:
            contact_sum += 1.0 - (gap - 4.0) / max(max_droop - 4.0, 1.0)
    wheel_contact = max(0.0, min(1.0, contact_sum / 6.0))
    if belly_clearance < 0.0:
        unload = max(0.05, 1.0 + belly_clearance / max(8.0, vspec.ground_clearance_hu * 0.65))
        wheel_contact = min(wheel_contact, unload)

    bumper_ahead = 28.0
    z_fb_c = world.sample_z(x + fx * (hl + bumper_ahead), y + fy * (hl + bumper_ahead))
    z_fb_l = world.sample_z(x + fx * (hl + bumper_ahead) - rx * hw, y + fy * (hl + bumper_ahead) - ry * hw)
    z_fb_r = world.sample_z(x + fx * (hl + bumper_ahead) + rx * hw, y + fy * (hl + bumper_ahead) + ry * hw)
    front_step = max(
        z_fb_c - (z_front + lift_from_belly),
        z_fb_l - (z_fl + lift_from_belly),
        z_fb_r - (z_fr + lift_from_belly),
    )
    front_approach_deg = math.degrees(math.atan2(front_step, bumper_ahead)) - hull_pitch_deg

    z_rb_c = world.sample_z(x - fx * (hl + bumper_ahead), y - fy * (hl + bumper_ahead))
    z_rb_l = world.sample_z(x - fx * (hl + bumper_ahead) - rx * hw, y - fy * (hl + bumper_ahead) - ry * hw)
    z_rb_r = world.sample_z(x - fx * (hl + bumper_ahead) + rx * hw, y - fy * (hl + bumper_ahead) + ry * hw)
    rear_step = max(
        z_rb_c - (z_rear + lift_from_belly),
        z_rb_l - (z_rl + lift_from_belly),
        z_rb_r - (z_rr + lift_from_belly),
    )
    rear_approach_deg = math.degrees(math.atan2(rear_step, bumper_ahead)) + hull_pitch_deg

    ground_slope = world.sample_ground(x, y).slope_deg
    effective_slope = max(ground_slope, math.hypot(hull_pitch_deg, hull_roll_deg))
    return VehicleGroundProbe(
        z_support=z_support,
        hull_pitch_deg=hull_pitch_deg,
        hull_roll_deg=hull_roll_deg,
        effective_slope_deg=effective_slope,
        wheel_contact=wheel_contact,
        belly_clearance_hu=belly_clearance,
        front_approach_deg=front_approach_deg,
        front_step_hu=front_step,
        rear_approach_deg=rear_approach_deg,
        rear_step_hu=rear_step,
    )


def _check_hull_down_clear(
    world: "PlaytestWorld",
    x: float,
    y: float,
    gun_z: float,
    turret_yaw_deg: float,
    look_pitch_deg: float,
) -> bool:
    fx, fy = _forward_xy(turret_yaw_deg)
    pitch_rad = math.radians(float(look_pitch_deg))
    cos_p = math.cos(pitch_rad)
    dz_per_hu = -math.sin(pitch_rad)
    for dist in (200.0, 360.0, 540.0, 750.0):
        sx = x + fx * (dist * cos_p)
        sy = y + fy * (dist * cos_p)
        ray_z = gun_z + dz_per_hu * dist
        if world.sample_z(sx, sy) > ray_z - 8.0:
            return False
    return True


def step_vehicle_vphysics(
    state: "PlaytestState",
    world: "PlaytestWorld",
    inp: "PlaytestInput",
    dt: float,
) -> "PlaytestState":
    """Advance an Empires ground vehicle by ``dt`` using authentic Source VPhysics dynamics."""

    from .playtest_sim import (
        INFANTRY_GRAVITY_HU_S2,
        PlaytestMode,
        PlaytestState,
        TANK_BRAKE_DECEL_HU_S2,
        TractionState,
    )

    vspec = get_vehicle_spec(state.vehicle_id)
    steer_target = max(-1.0, min(1.0, float(inp.right)))
    throttle = max(-1.0, min(1.0, float(inp.forward)))

    # Smooth Empires steering-wheel ramp (matches slowsteeringrate / steeringRestRateSlow)
    steer_rate = 5.2 if abs(steer_target) > 0.05 else 6.5
    steer_delta = steer_target - state.steer_angle
    max_steer_step = steer_rate * dt
    if abs(steer_delta) <= max_steer_step:
        steer_angle = steer_target
    else:
        steer_angle = state.steer_angle + math.copysign(max_steer_step, steer_delta)

    g_eff = INFANTRY_GRAVITY_HU_S2 * (1.0 + vspec.add_gravity)

    fx_prev, fy_prev = _forward_xy(state.yaw_deg)
    rx_prev, ry_prev = _right_xy(state.yaw_deg)
    v_fwd = state.vx * fx_prev + state.vy * fy_prev
    v_lat = state.vx * rx_prev + state.vy * ry_prev
    vz = state.vz

    probe_now = probe_vehicle_ground(world, state.x, state.y, state.yaw_deg, vspec)
    grounded = state.grounded and (state.z <= probe_now.z_support + 10.0)

    abs_fwd = abs(v_fwd)
    speed_mph = abs_fwd / 17.6
    steer_deg_interp = vspec.degrees_slow + (vspec.degrees_fast - vspec.degrees_slow) * min(
        1.0, max(0.0, (speed_mph - 8.0) / 22.0)
    )
    steer_scale = steer_deg_interp / max(vspec.degrees_slow, 1.0)
    if not grounded:
        eff_turn_rate = 0.0
    elif vspec.tracked:
        pivot_factor = 0.72 + 0.28 * min(1.0, abs_fwd / 95.0)
        eff_turn_rate = vspec.turn_rate_deg_s * pivot_factor * steer_scale * max(0.25, probe_now.wheel_contact)
    else:
        # Wheeled vehicles turn cleanly when rolling; handbrake + steer tightens drift turn
        roll_factor = min(1.0, abs_fwd / 58.0)
        handbrake_boost = 1.28 if (inp.jump and abs_fwd > 120.0) else 1.0
        eff_turn_rate = vspec.turn_rate_deg_s * roll_factor * steer_scale * handbrake_boost * max(0.20, probe_now.wheel_contact)

    steer_sign = -1.0 if v_fwd < -14.0 else 1.0
    d_hull_yaw = steer_angle * steer_sign * eff_turn_rate * dt
    hull_yaw = _normalize_angle(state.yaw_deg + d_hull_yaw)
    # 1:1 Empires behavior: turret/camera rides on the chassis and rotates with hull turn + free mouse aim!
    turret_yaw = _normalize_angle(state.turret_yaw_deg + d_hull_yaw + inp.look_yaw_delta_deg)

    fx, fy = _forward_xy(hull_yaw)
    rx, ry = _right_xy(hull_yaw)

    probe_cur = probe_vehicle_ground(world, state.x, state.y, hull_yaw, vspec)
    hp_rad = math.radians(probe_cur.hull_pitch_deg)
    hr_rad = math.radians(probe_cur.hull_roll_deg)
    slope_rad = math.radians(probe_cur.effective_slope_deg)
    cos_slope = max(0.15, math.cos(slope_rad))
    contact = probe_cur.wheel_contact
    high_centered = probe_cur.belly_clearance_hu < -6.0
    tipping = abs(probe_cur.hull_roll_deg) >= vspec.rollover_angle_deg
    deep_water = (
        world.water_level_hu is not None
        and (world.water_level_hu - probe_cur.z_support) > vspec.max_ford_depth_hu
    )

    nose_dig = False
    side_slip = False

    if not grounded:
        vz -= g_eff * dt
        v_fwd *= max(0.0, 1.0 - 0.08 * dt)
        v_lat *= max(0.0, 1.0 - 0.08 * dt)
    else:
        a_grav_fwd = -g_eff * math.sin(hp_rad)
        a_grav_lat = g_eff * math.sin(hr_rad)

        power_to_weight = vspec.horsepower / max(vspec.mass_kg, 500.0)
        low_gear_accel = g_eff * min(vspec.tire_friction * 0.78, 0.34 + 1.05 * power_to_weight)
        v_max_dir = vspec.max_fwd_speed_hu_s if throttle >= 0.0 else vspec.max_rev_speed_hu_s
        speed_ratio = abs(v_fwd) / max(v_max_dir, 1.0)
        gear_taper = 1.0 / (1.0 + (speed_ratio / 0.42) ** 1.45)
        tire_grip_cap = vspec.tire_friction * g_eff * cos_slope * contact
        if tipping or deep_water:
            drive_accel = 0.0
        elif high_centered:
            drive_accel = throttle * min(low_gear_accel * 0.14, tire_grip_cap)
        elif abs(throttle) > 0.05:
            if throttle * v_fwd < -15.0:
                drive_accel = math.copysign(min(TANK_BRAKE_DECEL_HU_S2 * 1.15, tire_grip_cap * 1.1), throttle)
            else:
                raw_drive = (
                    low_gear_accel
                    * (0.35 + 0.65 * gear_taper)
                    * max(0.0, 1.0 - max(0.0, speed_ratio - 0.96) * 8.0)
                )
                drive_accel = throttle * min(raw_drive, tire_grip_cap)
        else:
            drive_accel = 0.0

        rolling_decel = 38.0 + 0.00028 * (v_fwd * v_fwd)
        if deep_water:
            rolling_decel += 220.0 + 1.4 * abs(v_fwd)
        if probe_cur.belly_clearance_hu < 0.0:
            scrape = min(1.0, (-probe_cur.belly_clearance_hu) / 10.0)
            rolling_decel += 420.0 * scrape
        if inp.jump:
            brake_cap = max(TANK_BRAKE_DECEL_HU_S2, tire_grip_cap * 1.05)
            net_without_brake = a_grav_fwd
            if abs(v_fwd) < 25.0 and abs(net_without_brake) <= brake_cap:
                v_fwd = 0.0
                a_total_fwd = 0.0
            else:
                brake_dir = -math.copysign(1.0, v_fwd) if abs(v_fwd) > 1.0 else -math.copysign(1.0, net_without_brake)
                a_total_fwd = net_without_brake + brake_dir * brake_cap
        else:
            drag_term = -math.copysign(rolling_decel, v_fwd) if abs(v_fwd) > 1.0 else 0.0
            if abs(throttle) <= 0.05 and abs(v_fwd) < 12.0 and abs(a_grav_fwd) < 140.0 * contact:
                v_fwd = 0.0
                a_total_fwd = 0.0
            else:
                a_total_fwd = drive_accel + a_grav_fwd + drag_term

        v_fwd += a_total_fwd * dt
        if throttle > 0.05 and v_fwd > vspec.max_fwd_speed_hu_s and a_grav_fwd <= 0.0:
            v_fwd = vspec.max_fwd_speed_hu_s
        if throttle < -0.05 and v_fwd < -vspec.max_rev_speed_hu_s and a_grav_fwd >= 0.0:
            v_fwd = -vspec.max_rev_speed_hu_s

        lat_grip_accel = vspec.tire_friction * g_eff * cos_slope * contact * 0.72
        if tipping:
            lat_grip_accel *= 0.15
        if abs(a_grav_lat) > lat_grip_accel:
            side_slip = True
            excess_lat = a_grav_lat - math.copysign(lat_grip_accel, a_grav_lat)
            v_lat += excess_lat * dt
            v_lat *= max(0.0, 1.0 - 0.85 * dt)
        else:
            arrest = max(lat_grip_accel - abs(a_grav_lat), 180.0) * dt
            if abs(v_lat) <= arrest:
                v_lat = 0.0
            else:
                v_lat -= math.copysign(arrest, v_lat)

        step_thresh = max(14.0, vspec.ground_clearance_hu * 0.92)
        if (
            (v_fwd > 8.0 or throttle > 0.05)
            and probe_cur.front_approach_deg > vspec.approach_angle_deg
            and probe_cur.front_step_hu > step_thresh
        ):
            nose_dig = True
            v_fwd = min(0.0, v_fwd)
        elif (
            (v_fwd < -8.0 or throttle < -0.05)
            and probe_cur.rear_approach_deg > vspec.approach_angle_deg
            and probe_cur.rear_step_hu > step_thresh
        ):
            nose_dig = True
            v_fwd = max(0.0, v_fwd)

    vx = fx * v_fwd + rx * v_lat
    vy = fy * v_fwd + ry * v_lat
    cand_x = state.x + vx * dt
    cand_y = state.y + vy * dt
    cand_x, cand_y = world.resolve_obstacles_xy(cand_x, cand_y, vspec.radius_hu)
    cand_x, cand_y, hit_border = world.clamp_world_xy(cand_x, cand_y, vspec.radius_hu)

    probe_next = probe_vehicle_ground(world, cand_x, cand_y, hull_yaw, vspec)
    z_next = probe_next.z_support

    if grounded and probe_next.effective_slope_deg > vspec.hard_wall_slope_deg and z_next > probe_cur.z_support + 6.0:
        cand_x, cand_y = state.x, state.y
        probe_next = probe_cur
        z_next = probe_cur.z_support
        if v_fwd > 0.0:
            v_fwd = 0.0
        elif v_fwd < 0.0 and probe_cur.hull_pitch_deg < 0.0:
            v_fwd = 0.0
        vx = fx * v_fwd + rx * v_lat
        vy = fy * v_fwd + ry * v_lat

    if not grounded:
        cand_z = state.z + vz * dt
        if cand_z <= probe_next.z_support:
            z_next = probe_next.z_support
            vz = 0.0
            grounded = True
        else:
            z_next = cand_z
    else:
        launch_vz = v_fwd * math.sin(hp_rad)
        predicted_z = state.z + launch_vz * dt - 0.5 * g_eff * dt * dt
        if abs(v_fwd) > 220.0 and (predicted_z - probe_next.z_support) > 10.0:
            grounded = False
            z_next = predicted_z
            vz = launch_vz - g_eff * dt
        else:
            z_next = probe_next.z_support
            vz = 0.0

    hull_pitch = probe_next.hull_pitch_deg
    hull_roll = probe_next.hull_roll_deg
    slope_next = probe_next.effective_slope_deg

    uphill_deg = hull_pitch * (1.0 if throttle >= -0.05 else -1.0)
    if not grounded:
        traction = TractionState.AIRBORNE
    elif deep_water:
        traction = TractionState.FLOODED
    elif probe_next.belly_clearance_hu < -6.0:
        traction = TractionState.HIGH_CENTERED
    elif abs(hull_roll) >= vspec.rollover_angle_deg:
        traction = TractionState.TIPPING
    elif nose_dig:
        traction = TractionState.NOSE_DIG
    elif side_slip:
        traction = TractionState.SIDE_SLIP
    elif (
        (throttle > 0.05 and hull_pitch > 16.0 and v_fwd <= 4.0)
        or (throttle < -0.05 and hull_pitch < -16.0 and v_fwd >= -4.0)
        or slope_next > vspec.stall_slope_deg
    ):
        traction = TractionState.STALL
    elif uphill_deg > vspec.full_speed_slope_deg or probe_next.wheel_contact < 0.72:
        traction = TractionState.SLOW
    else:
        traction = TractionState.OK

    rel_yaw = math.radians(turret_yaw - hull_yaw)
    hull_pitch_along_turret = hull_pitch * math.cos(rel_yaw) - hull_roll * math.sin(rel_yaw)
    min_look_pitch = -vspec.gun_max_elevation_deg - hull_pitch_along_turret
    max_look_pitch = vspec.gun_max_depression_deg - hull_pitch_along_turret
    if state.third_person:
        look_pitch = max(-45.0, min(65.0, state.look_pitch_deg + inp.look_pitch_delta_deg))
    else:
        look_pitch = max(min_look_pitch, min(max_look_pitch, state.look_pitch_deg + inp.look_pitch_delta_deg))

    gun_elev = -look_pitch - hull_pitch_along_turret
    clamped_gun_pitch = max(min_look_pitch, min(max_look_pitch, look_pitch))
    gun_z = z_next + vspec.gunner_eye_z_hu
    clear = _check_hull_down_clear(world, cand_x, cand_y, gun_z, turret_yaw, clamped_gun_pitch)

    return PlaytestState(
        mode=PlaytestMode.TANK,
        x=cand_x,
        y=cand_y,
        z=z_next,
        vx=vx,
        vy=vy,
        vz=vz,
        yaw_deg=hull_yaw,
        turret_yaw_deg=turret_yaw,
        look_pitch_deg=look_pitch,
        hull_pitch_deg=hull_pitch,
        hull_roll_deg=hull_roll,
        grounded=grounded,
        crouching=False,
        submerged=deep_water,
        slope_deg=slope_next,
        traction=traction,
        speed_hu_s=v_fwd,
        third_person=state.third_person,
        follow_dist_hu=state.follow_dist_hu,
        gun_elevation_deg=gun_elev,
        hull_down_clear=clear,
        hit_border=hit_border,
        vehicle_id=vspec.vehicle_id,
        wheel_contact=probe_next.wheel_contact,
        belly_clearance_hu=probe_next.belly_clearance_hu,
        lateral_speed_hu_s=v_lat,
        steer_angle=steer_angle,
    )


__all__ = [
    "VehicleGroundProbe",
    "probe_vehicle_ground",
    "step_vehicle_vphysics",
]
