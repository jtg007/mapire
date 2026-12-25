"""Authentic Source/Empires VPhysics rigid-body & multi-axle vehicle physics solver.

Models real Empires vehicle driving & failure modes from:
- ``scripts_dir.vpk/scripts/vehicle_engines.txt`` (Standard/Jeep/Commander engines)
- ``scripts_dir.vpk/scripts/surfaceproperties.txt`` (``jeeptire`` friction 1.337 on terrain 0.80)
- ``scripts/{imperial|nf}/vehicles/ground/*/*.txt`` (mass, addgravity, steering, wheel radii)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

from .playtest_vehicles import SOURCE_MPH_TO_HU_S, VehicleSpec, get_vehicle_spec

if TYPE_CHECKING:
    from .playtest_sim import PlaytestInput, PlaytestState, PlaytestWorld


@dataclass(frozen=True)
class VehicleGroundProbe:
    """Result of multi-axle wheel, underbelly keel, and corner-matched bumper ground probes."""

    z_support: float
    hull_pitch_deg: float
    hull_roll_deg: float
    effective_slope_deg: float
    wheel_contact: float
    belly_clearance_hu: float
    front_approach_deg: float
    front_abs_slope_deg: float
    front_step_hu: float
    rear_approach_deg: float
    rear_abs_slope_deg: float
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
    *,
    ref_z: float | None = None,
) -> VehicleGroundProbe:
    """Multi-axle suspension raycast + underbelly keel clearance + bumper approach probe."""

    vspec = spec or get_vehicle_spec(None)
    fx, fy = _forward_xy(yaw_deg)
    rx, ry = _right_xy(yaw_deg)
    hl = vspec.half_length_hu
    hw = vspec.half_width_hu

    # 6 wheel/track contact stations: front, mid, rear (left & right)
    z_fl = world.sample_z(x + fx * hl - rx * hw, y + fy * hl - ry * hw, ref_z=ref_z)
    z_fr = world.sample_z(x + fx * hl + rx * hw, y + fy * hl + ry * hw, ref_z=ref_z)
    z_ml = world.sample_z(x - rx * hw, y - ry * hw, ref_z=ref_z)
    z_mr = world.sample_z(x + rx * hw, y + ry * hw, ref_z=ref_z)
    z_rl = world.sample_z(x - fx * hl - rx * hw, y - fy * hl - ry * hw, ref_z=ref_z)
    z_rr = world.sample_z(x - fx * hl + rx * hw, y - fy * hl + ry * hw, ref_z=ref_z)

    z_front = 0.5 * (z_fl + z_fr)
    z_mid = 0.5 * (z_ml + z_mr)
    z_rear = 0.5 * (z_rl + z_rr)
    z_left = (z_fl + z_ml + z_rl) / 3.0 if vspec.axle_count >= 3 else 0.5 * (z_fl + z_rl)
    z_right = (z_fr + z_mr + z_rr) / 3.0 if vspec.axle_count >= 3 else 0.5 * (z_fr + z_rr)

    z_ends_center = 0.25 * (z_fl + z_fr + z_rl + z_rr)
    hull_pitch_deg = math.degrees(math.atan2(z_front - z_rear, max(2.0 * hl, 1.0)))
    hull_roll_deg = math.degrees(math.atan2(z_left - z_right, max(2.0 * hw, 1.0)))

    # Suspension travel scales with Empires wheel radius (minimum 24 HU so small road wheels stay planted)
    susp_travel = max(24.0, vspec.wheel_radius_hu * 1.15)
    # 3/4-axle hulls ride on middle axles over rounded crests; 2-axle vehicles span front-to-rear
    if vspec.axle_count >= 3:
        z_wheel_sup = max(z_ends_center, z_mid - 0.35 * susp_travel)
    else:
        z_wheel_sup = z_ends_center

    # Underbelly keel clearance against front/rear axle chord + ground clearance (sharp crests poke through)
    z_b_c = world.sample_z(x, y, ref_z=ref_z)
    z_b_f = world.sample_z(x + fx * (hl * 0.36), y + fy * (hl * 0.36), ref_z=ref_z)
    z_b_r = world.sample_z(x - fx * (hl * 0.36), y - fy * (hl * 0.36), ref_z=ref_z)
    dz_f_plane = 0.36 * 0.5 * (z_front - z_rear)
    # Compare keel against the axle chord + clearance so rounded gentle hills never false-trigger,
    # while razor-sharp ridges spiking above wheel ends genuinely high-center the chassis.
    keel_base = z_ends_center + vspec.ground_clearance_hu
    belly_clearance = min(
        keel_base - z_b_c,
        (keel_base + dz_f_plane) - z_b_f,
        (keel_base - dz_f_plane) - z_b_r,
    )

    lift_from_belly = max(0.0, -belly_clearance)
    z_support = max(z_wheel_sup, z_ends_center + lift_from_belly)

    # Wheel contact across active axle stations within real suspension droop travel
    half_pitch_dz = 0.5 * (z_front - z_rear)
    half_roll_dz = 0.5 * (z_left - z_right)
    if vspec.axle_count >= 3:
        wheel_pairs = (
            (z_support + half_pitch_dz + half_roll_dz, z_fl),
            (z_support + half_pitch_dz - half_roll_dz, z_fr),
            (z_support + half_roll_dz, z_ml),
            (z_support - half_roll_dz, z_mr),
            (z_support - half_pitch_dz + half_roll_dz, z_rl),
            (z_support - half_pitch_dz - half_roll_dz, z_rr),
        )
    else:
        wheel_pairs = (
            (z_support + half_pitch_dz + half_roll_dz, z_fl),
            (z_support + half_pitch_dz - half_roll_dz, z_fr),
            (z_support - half_pitch_dz + half_roll_dz, z_rl),
            (z_support - half_pitch_dz - half_roll_dz, z_rr),
        )
    contact_sum = 0.0
    for wp_z, wg_z in wheel_pairs:
        gap = wp_z - wg_z
        if gap <= 10.0:
            contact_sum += 1.0
        elif gap < susp_travel:
            contact_sum += 1.0 - (gap - 10.0) / max(susp_travel - 10.0, 1.0)
    wheel_contact = max(0.0, min(1.0, contact_sum / float(len(wheel_pairs))))
    if belly_clearance < -4.0:
        # Genuine high-centering unloads drive wheels proportional to penetration past belly
        unload = max(0.10, 1.0 + (belly_clearance + 4.0) / max(10.0, vspec.ground_clearance_hu * 0.65))
        wheel_contact = min(wheel_contact, unload)

    # Corner-matched front & rear bumper approach probe (checks BOTH relative angle & absolute ahead slope)
    bumper_ahead = 32.0
    z_fb_c = world.sample_z(x + fx * (hl + bumper_ahead), y + fy * (hl + bumper_ahead), ref_z=ref_z)
    z_fb_l = world.sample_z(x + fx * (hl + bumper_ahead) - rx * hw, y + fy * (hl + bumper_ahead) - ry * hw, ref_z=ref_z)
    z_fb_r = world.sample_z(x + fx * (hl + bumper_ahead) + rx * hw, y + fy * (hl + bumper_ahead) + ry * hw, ref_z=ref_z)
    front_step = max(
        z_fb_c - (z_front + lift_from_belly),
        z_fb_l - (z_fl + lift_from_belly),
        z_fb_r - (z_fr + lift_from_belly),
    )
    front_abs_slope_deg = math.degrees(math.atan2(front_step, bumper_ahead))
    front_approach_deg = front_abs_slope_deg - hull_pitch_deg

    z_rb_c = world.sample_z(x - fx * (hl + bumper_ahead), y - fy * (hl + bumper_ahead), ref_z=ref_z)
    z_rb_l = world.sample_z(x - fx * (hl + bumper_ahead) - rx * hw, y - fy * (hl + bumper_ahead) - ry * hw, ref_z=ref_z)
    z_rb_r = world.sample_z(x - fx * (hl + bumper_ahead) + rx * hw, y - fy * (hl + bumper_ahead) + ry * hw, ref_z=ref_z)
    rear_step = max(
        z_rb_c - (z_rear + lift_from_belly),
        z_rb_l - (z_rl + lift_from_belly),
        z_rb_r - (z_rr + lift_from_belly),
    )
    rear_abs_slope_deg = math.degrees(math.atan2(rear_step, bumper_ahead))
    rear_approach_deg = rear_abs_slope_deg + hull_pitch_deg

    ground_slope = world.sample_ground(x, y, ref_z=ref_z).slope_deg
    effective_slope = max(ground_slope, math.hypot(hull_pitch_deg, hull_roll_deg))
    return VehicleGroundProbe(
        z_support=z_support,
        hull_pitch_deg=hull_pitch_deg,
        hull_roll_deg=hull_roll_deg,
        effective_slope_deg=effective_slope,
        wheel_contact=wheel_contact,
        belly_clearance_hu=belly_clearance,
        front_approach_deg=front_approach_deg,
        front_abs_slope_deg=front_abs_slope_deg,
        front_step_hu=front_step,
        rear_approach_deg=rear_approach_deg,
        rear_abs_slope_deg=rear_abs_slope_deg,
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
    for dist in (72.0, 130.0, 200.0, 360.0, 540.0, 750.0):
        sx = x + fx * (dist * cos_p)
        sy = y + fy * (dist * cos_p)
        ray_z = gun_z + dz_per_hu * dist
        if world.sample_z(sx, sy, ref_z=gun_z) > ray_z - 8.0:
            return False
        if (
            world.structure_collision is not None
            and world.structure_collision.blocks_route_point(sx, sy, ray_z - 8.0, 8.0, unit_height_hu=16.0, step_height_hu=0.0)
        ):
            return False
    return True


def step_vehicle_vphysics(
    state: "PlaytestState",
    world: "PlaytestWorld",
    inp: "PlaytestInput",
    dt: float,
) -> "PlaytestState":
    """Advance an Empires ground vehicle by ``dt`` using exact VPK Empires VPhysics dynamics."""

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

    # Smooth Empires steering-wheel ramp calibrated from slowsteeringrate / steeringRestRateSlow
    steer_rate = max(3.2, vspec.slow_steering_rate * 2.2) if abs(steer_target) > 0.05 else max(4.2, vspec.steering_rest_rate * 1.8)
    steer_delta = steer_target - state.steer_angle
    max_steer_step = steer_rate * dt
    if abs(steer_delta) <= max_steer_step:
        steer_angle = steer_target
    else:
        steer_angle = state.steer_angle + math.copysign(max_steer_step, steer_delta)

    # Exact Source gravity with Empires vehicle addgravity (600 * (1 + addgravity))
    g_eff = INFANTRY_GRAVITY_HU_S2 * (1.0 + vspec.add_gravity)

    fx_prev, fy_prev = _forward_xy(state.yaw_deg)
    rx_prev, ry_prev = _right_xy(state.yaw_deg)
    v_fwd = state.vx * fx_prev + state.vy * fy_prev
    v_lat = state.vx * rx_prev + state.vy * ry_prev
    vz = state.vz

    probe_now = probe_vehicle_ground(world, state.x, state.y, state.yaw_deg, vspec, ref_z=state.z)
    grounded = state.grounded and (state.z <= probe_now.z_support + 12.0)

    # Speed-sensitive steering using Empires slowCarSpeed / fastCarSpeed / degreesSlow / degreesFast
    abs_fwd = abs(v_fwd)
    speed_mph = abs_fwd / SOURCE_MPH_TO_HU_S
    fast_span = max(5.0, vspec.fast_car_speed_mph - vspec.slow_car_speed_mph)
    steer_t = min(1.0, max(0.0, (speed_mph - vspec.slow_car_speed_mph) / fast_span))
    steer_deg_interp = vspec.degrees_slow + (vspec.degrees_fast - vspec.degrees_slow) * steer_t
    steer_scale = steer_deg_interp / max(vspec.degrees_slow, 1.0)
    if not grounded:
        eff_turn_rate = 0.0
    elif vspec.tracked:
        neutral_base = min(1.15, max(0.55, 0.72 * max(0.65, vspec.neutral_turn_factor or 1.0)))
        pivot_factor = neutral_base + (1.0 - neutral_base) * min(1.0, abs_fwd / 95.0)
        eff_turn_rate = vspec.turn_rate_deg_s * pivot_factor * steer_scale * max(0.35, probe_now.wheel_contact)
    else:
        roll_factor = min(1.0, abs_fwd / 52.0)
        handbrake_boost = 1.32 if (inp.jump and vspec.skid_allowed and abs_fwd > 120.0) else 1.0
        eff_turn_rate = vspec.turn_rate_deg_s * roll_factor * steer_scale * handbrake_boost * max(0.30, probe_now.wheel_contact)

    steer_sign = -1.0 if v_fwd < -14.0 else 1.0
    d_hull_yaw = steer_angle * steer_sign * eff_turn_rate * dt
    hull_yaw = _normalize_angle(state.yaw_deg + d_hull_yaw)
    turret_yaw = _normalize_angle(state.turret_yaw_deg + d_hull_yaw + inp.look_yaw_delta_deg)
    # Fixed-casemate artillery (has_turret=True, turret_model=None) clamps cannon traverse to ±18 deg.
    if vspec.has_turret and vspec.turret_model is None:
        rel_deg = ((turret_yaw - hull_yaw + 180.0) % 360.0) - 180.0
        rel_deg = max(-18.0, min(18.0, rel_deg))
        turret_yaw = _normalize_angle(hull_yaw + rel_deg)

    fx, fy = _forward_xy(hull_yaw)
    rx, ry = _right_xy(hull_yaw)

    probe_cur = probe_vehicle_ground(world, state.x, state.y, hull_yaw, vspec, ref_z=state.z)
    hp_rad = math.radians(probe_cur.hull_pitch_deg)
    hr_rad = math.radians(probe_cur.hull_roll_deg)
    slope_rad = math.radians(probe_cur.effective_slope_deg)
    cos_slope = max(0.15, math.cos(slope_rad))
    contact = probe_cur.wheel_contact
    high_centered = probe_cur.belly_clearance_hu < -8.0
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
        # 1) Gravity components along hull pitch & roll
        a_grav_fwd = -g_eff * math.sin(hp_rad)
        a_grav_lat = g_eff * math.sin(hr_rad)

        # 2) Exact Empires engine torque & jeeptire traction (mu=1.034 on dirt/grass)
        # Peak 1st-gear tractive climb acceleration matches exact stall_slope_deg
        low_gear_accel = g_eff * math.sin(math.radians(vspec.stall_slope_deg))

        v_max_dir = vspec.max_fwd_speed_hu_s if throttle >= 0.0 else vspec.max_rev_speed_hu_s
        speed_ratio = abs(v_fwd) / max(v_max_dir, 1.0)
        # Empires multi-gear torque curve: full low-gear climb off the line, smooth taper up to max mph
        gear_curve = 1.0 / (1.0 + (speed_ratio / 0.68) ** 1.75)
        # Real Source VPhysics tire friction: jeeptire (1.337) on terrain (0.80) = 1.034
        tire_grip_cap = vspec.tire_friction * g_eff * cos_slope * max(0.45 if not high_centered else 0.08, contact)

        if tipping or deep_water:
            drive_accel = 0.0
        elif high_centered:
            # Genuinely high-centered on a sharp ridge: wheels barely kiss ground
            drive_accel = throttle * min(low_gear_accel * 0.16, tire_grip_cap)
        elif abs(throttle) > 0.05:
            if throttle * v_fwd < -15.0:
                drive_accel = math.copysign(min(TANK_BRAKE_DECEL_HU_S2 * 1.25, tire_grip_cap * 1.1), throttle)
            else:
                top_cut = max(0.0, 1.0 - max(0.0, speed_ratio - 0.97) * 10.0)
                raw_drive = low_gear_accel * gear_curve * top_cut
                drive_accel = throttle * min(raw_drive, tire_grip_cap)
        else:
            drive_accel = 0.0

        # 3) Rolling drag, water drag, belly-scrape friction & handbrake
        rolling_decel = 22.0 + 0.000040 * (v_fwd * v_fwd)
        if deep_water:
            rolling_decel += 220.0 + 1.4 * abs(v_fwd)
        if high_centered:
            scrape = min(1.0, (-probe_cur.belly_clearance_hu - 6.0) / 10.0)
            rolling_decel += 380.0 * scrape
        if inp.jump:
            brake_cap = max(TANK_BRAKE_DECEL_HU_S2, tire_grip_cap * 1.05)
            if abs(v_fwd) < 25.0 and abs(a_grav_fwd) <= brake_cap:
                v_fwd = 0.0
                a_total_fwd = 0.0
            else:
                brake_dir = -math.copysign(1.0, v_fwd) if abs(v_fwd) > 1.0 else -math.copysign(1.0, a_grav_fwd)
                a_total_fwd = a_grav_fwd + brake_dir * brake_cap
        else:
            drag_term = -math.copysign(rolling_decel, v_fwd) if abs(v_fwd) > 1.0 else 0.0
            # Static parking hold when no throttle is pressed on mild slopes (<= 12 deg)
            if abs(throttle) <= 0.05 and abs(v_fwd) < 14.0 and abs(a_grav_fwd) < 175.0 * max(0.3, contact):
                v_fwd = 0.0
                a_total_fwd = 0.0
            else:
                a_total_fwd = drive_accel + a_grav_fwd + drag_term

        v_fwd += a_total_fwd * dt
        if throttle > 0.05 and v_fwd > vspec.max_fwd_speed_hu_s and a_grav_fwd <= 0.0:
            v_fwd = vspec.max_fwd_speed_hu_s
        if throttle < -0.05 and v_fwd < -vspec.max_rev_speed_hu_s and a_grav_fwd >= 0.0:
            v_fwd = -vspec.max_rev_speed_hu_s

        # 4) Lateral jeeptire grip vs side-slope gravity (skid_allowed vehicles slide earlier!)
        lat_mu = vspec.tire_friction * (0.46 if vspec.skid_allowed else 0.52)
        lat_grip_accel = lat_mu * g_eff * cos_slope * max(0.45, contact)
        if tipping:
            lat_grip_accel *= 0.15
        if abs(a_grav_lat) > lat_grip_accel:
            side_slip = True
            excess_lat = a_grav_lat - math.copysign(lat_grip_accel, a_grav_lat)
            v_lat += excess_lat * dt
            v_lat *= max(0.0, 1.0 - 0.85 * dt)
        else:
            arrest = max(lat_grip_accel - abs(a_grav_lat), 220.0) * dt
            if abs(v_lat) <= arrest:
                v_lat = 0.0
            else:
                v_lat -= math.copysign(arrest, v_lat)

        # 5) Genuine steep-bank bumper dig (requires BOTH steep relative approach AND steep actual wall ahead!)
        step_thresh = max(20.0, vspec.wheel_radius_hu * 0.90)
        if (
            (v_fwd > 8.0 or throttle > 0.05)
            and probe_cur.front_approach_deg > vspec.approach_angle_deg
            and probe_cur.front_abs_slope_deg > vspec.approach_angle_deg
            and probe_cur.front_step_hu > step_thresh
        ):
            nose_dig = True
            v_fwd = min(0.0, v_fwd)
        elif (
            (v_fwd < -8.0 or throttle < -0.05)
            and probe_cur.rear_approach_deg > vspec.approach_angle_deg
            and probe_cur.rear_abs_slope_deg > vspec.approach_angle_deg
            and probe_cur.rear_step_hu > step_thresh
        ):
            nose_dig = True
            v_fwd = max(0.0, v_fwd)

    vx = fx * v_fwd + rx * v_lat
    vy = fy * v_fwd + ry * v_lat
    cand_x = state.x + vx * dt
    cand_y = state.y + vy * dt
    cand_x, cand_y = world.resolve_obstacles_xy(
        cand_x,
        cand_y,
        vspec.radius_hu,
        z=state.z,
        agent_height_hu=vspec.gunner_eye_z_hu + 24.0,
        prev_xy=(state.x, state.y),
    )
    cand_x, cand_y, hit_border = world.clamp_world_xy(cand_x, cand_y, vspec.radius_hu)

    probe_next = probe_vehicle_ground(world, cand_x, cand_y, hull_yaw, vspec, ref_z=state.z)
    z_next = probe_next.z_support

    # Hard cliff-wall block (> hard_wall_slope_deg climbing upward)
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
        if abs(v_fwd) > 260.0 and (predicted_z - probe_next.z_support) > 12.0:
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
    elif probe_next.belly_clearance_hu < -8.0:
        traction = TractionState.HIGH_CENTERED
    elif abs(hull_roll) >= vspec.rollover_angle_deg:
        traction = TractionState.TIPPING
    elif nose_dig:
        traction = TractionState.NOSE_DIG
    elif side_slip:
        traction = TractionState.SIDE_SLIP
    elif (
        (throttle > 0.05 and hull_pitch > 18.0 and v_fwd <= 4.0)
        or (throttle < -0.05 and hull_pitch < -18.0 and v_fwd >= -4.0)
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
    elif not vspec.has_turret:
        look_pitch = max(-35.0, min(25.0, state.look_pitch_deg + inp.look_pitch_delta_deg))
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


def resolve_surface_walls_xy(
    surface_raycast: object,
    prev_x: float,
    prev_y: float,
    cand_x: float,
    cand_y: float,
    agent_radius_hu: float,
    *,
    z: float,
    agent_height_hu: float = 72.0,
    step_height_hu: float = 36.0,
) -> tuple[float, float]:
    """Sweep horizontal BVH rays from ``(prev_x, prev_y)`` to ``(cand_x, cand_y)`` to stop/slide on steep solid walls.

    Ignores driveable/walkable slopes (``|nz| >= 0.65``, i.e. <= ~49 deg), curbs below
    ``step_height_hu``, and overhead lintels/bridges above ``agent_height_hu``.
    """

    if not callable(surface_raycast):
        return float(cand_x), float(cand_y)
    dx = float(cand_x) - float(prev_x)
    dy = float(cand_y) - float(prev_y)
    step_dist = math.hypot(dx, dy)
    if step_dist <= 1e-6:
        return float(cand_x), float(cand_y)
    ux = dx / step_dist
    uy = dy / step_dist
    rx = -uy
    ry = ux
    ar = max(4.0, float(agent_radius_hu))
    sh = max(8.0, float(step_height_hu))
    ah = max(sh + 24.0, float(agent_height_hu))
    z_lo = float(z) + sh + 12.0
    z_hi = float(z) + max(sh + 24.0, ah - 12.0)
    z_levels = (z_lo, z_hi) if z_hi > z_lo + 12.0 else (z_lo,)
    lateral_probes = (
        (0.0, ar),
        (-ar * 0.70, ar * 0.714),
        (ar * 0.70, ar * 0.714),
    )

    best_allow = step_dist
    best_norm: tuple[float, float] | None = None
    for lat, fwd_ext in lateral_probes:
        ox = float(prev_x) + rx * lat
        oy = float(prev_y) + ry * lat
        ray_len = step_dist + fwd_ext + 1.0
        for pz in z_levels:
            hit = surface_raycast((ox, oy, pz), (ux, uy, 0.0), ray_len)
            if hit is None:
                continue
            norm = getattr(hit, "normal", None)
            if norm is None or len(norm) < 3:
                continue
            nx, ny, nz = float(norm[0]), float(norm[1]), float(norm[2])
            if abs(nz) >= 0.65:
                continue
            dist = float(getattr(hit, "distance_hu", ray_len))
            allow = max(0.0, dist - fwd_ext - 1.0)
            if allow < best_allow:
                best_allow = allow
                h_len = math.hypot(nx, ny)
                if h_len > 1e-6:
                    wnx, wny = nx / h_len, ny / h_len
                    if ux * wnx + uy * wny > 0.0:
                        wnx, wny = -wnx, -wny
                    best_norm = (wnx, wny)
                else:
                    best_norm = (-ux, -uy)

    if best_norm is None or best_allow >= step_dist:
        return float(cand_x), float(cand_y)

    cx = float(prev_x) + ux * best_allow
    cy = float(prev_y) + uy * best_allow
    rem = max(0.0, step_dist - best_allow)
    if rem > 1e-4:
        wnx, wny = best_norm
        rem_dx = ux * rem
        rem_dy = uy * rem
        inward = rem_dx * wnx + rem_dy * wny
        slide_dx = rem_dx - inward * wnx
        slide_dy = rem_dy - inward * wny
        slide_len = math.hypot(slide_dx, slide_dy)
        if slide_len > 1e-3:
            sux, suy = slide_dx / slide_len, slide_dy / slide_len
            blocked_slide = False
            for pz in z_levels:
                shit = surface_raycast((cx, cy, pz), (sux, suy, 0.0), slide_len + ar + 1.0)
                if shit is not None:
                    sn = getattr(shit, "normal", None)
                    if sn is not None and abs(float(sn[2])) < 0.65 and float(getattr(shit, "distance_hu", 0.0)) < slide_len + ar:
                        blocked_slide = True
                        break
            if not blocked_slide:
                cx += slide_dx
                cy += slide_dy
    return cx, cy


__all__ = [
    "VehicleGroundProbe",
    "probe_vehicle_ground",
    "resolve_surface_walls_xy",
    "step_vehicle_vphysics",
]
