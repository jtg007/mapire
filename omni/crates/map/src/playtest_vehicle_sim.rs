//! Analytical raycast multi-axle vehicle physics ported from `core/playtest_vehicle_physics.py`.
//!
//! Uses `glam` (`libm`) trig exclusively (zero stdlib float trig).

use glam::DVec2;
use serde::{Deserialize, Serialize};

use crate::playtest_bvh::{CollisionMask, PlaytestWorld};
use crate::playtest_sim::{
    INFANTRY_GRAVITY_HU_S2, PlaytestInput, PlaytestMode, PlaytestState, TANK_BRAKE_DECEL_HU_S2,
    TractionState, forward_xy, normalize_angle, right_xy,
};
use crate::playtest_vehicles::{EmpiresVehicleSpec, SOURCE_MPH_TO_HU_S, get_empires_vehicle};

/// Result of multi-axle wheel, underbelly keel, and corner-matched bumper ground probes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VehicleGroundProbe {
    pub z_support: f64,
    pub hull_pitch_deg: f64,
    pub hull_roll_deg: f64,
    pub effective_slope_deg: f64,
    pub wheel_contact: f64,
    pub belly_clearance_hu: f64,
    pub front_approach_deg: f64,
    pub front_abs_slope_deg: f64,
    pub front_step_hu: f64,
    pub rear_approach_deg: f64,
    pub rear_abs_slope_deg: f64,
    pub rear_step_hu: f64,
}

#[inline]
fn deg_from_rise_run(rise: f64, run: f64) -> f64 {
    DVec2::new(run.max(1.0), rise).to_angle().to_degrees()
}
#[inline]
fn sin_cos_deg(deg: f64) -> (f64, f64) {
    let v = DVec2::from_angle(deg.to_radians());
    (v.y, v.x)
}
#[inline]
fn gz(w: &PlaytestWorld, x: f64, y: f64, ref_z: f64, fb: f64) -> f64 {
    let s = w.sample_ground(x, y, ref_z, CollisionMask::Vehicle);
    if s.found { s.z_hu } else { fb }
}

/// Performs 4/6-wheel suspension, underbelly keel, and front/rear bumper ground raycasts.
pub fn probe_vehicle_ground(
    world: &PlaytestWorld,
    x: f64,
    y: f64,
    yaw_deg: f64,
    spec: &EmpiresVehicleSpec,
    ref_z: f64,
) -> VehicleGroundProbe {
    let (fx, fy) = forward_xy(yaw_deg);
    let (rx, ry) = right_xy(yaw_deg);
    let (hl, hw) = (spec.half_length_hu, spec.half_width_hu);
    let center = world.sample_ground(x, y, ref_z, CollisionMask::Vehicle);
    let zc = if center.found { center.z_hu } else { ref_z };
    let at =
        |s: f64, t: f64, fb: f64| gz(world, x + fx * s + rx * t, y + fy * s + ry * t, ref_z, fb);

    let (z_fl, z_fr) = (at(hl, -hw, zc), at(hl, hw, zc));
    let (z_ml, z_mr) = (at(0.0, -hw, zc), at(0.0, hw, zc));
    let (z_rl, z_rr) = (at(-hl, -hw, zc), at(-hl, hw, zc));
    let (z_front, z_mid, z_rear) = (
        0.5 * (z_fl + z_fr),
        0.5 * (z_ml + z_mr),
        0.5 * (z_rl + z_rr),
    );
    let (z_left, z_right) = if spec.axle_count >= 3 {
        ((z_fl + z_ml + z_rl) / 3.0, (z_fr + z_mr + z_rr) / 3.0)
    } else {
        (0.5 * (z_fl + z_rl), 0.5 * (z_fr + z_rr))
    };

    let z_ends = 0.25 * (z_fl + z_fr + z_rl + z_rr);
    let hull_pitch_deg = deg_from_rise_run(z_front - z_rear, 2.0 * hl);
    let hull_roll_deg = deg_from_rise_run(z_left - z_right, 2.0 * hw);
    let susp = (spec.wheel_radius_hu * 1.15).max(24.0);
    let z_wheel = if spec.axle_count >= 3 {
        z_ends.max(z_mid - 0.35 * susp)
    } else {
        z_ends
    };

    let (z_bf, z_br) = (at(hl * 0.36, 0.0, zc), at(-hl * 0.36, 0.0, zc));
    let dz_p = 0.36 * 0.5 * (z_front - z_rear);
    let keel = z_ends + spec.ground_clearance_hu;
    let belly_clearance_hu = (keel - zc).min(keel + dz_p - z_bf).min(keel - dz_p - z_br);
    let lift = (-belly_clearance_hu).max(0.0);
    let z_support = z_wheel.max(z_ends + lift);

    let (hp, hr) = (0.5 * (z_front - z_rear), 0.5 * (z_left - z_right));
    let (sum, cnt) = if spec.axle_count >= 3 {
        let p = [
            (z_support + hp + hr, z_fl),
            (z_support + hp - hr, z_fr),
            (z_support + hr, z_ml),
            (z_support - hr, z_mr),
            (z_support - hp + hr, z_rl),
            (z_support - hp - hr, z_rr),
        ];
        (contact_sum(&p, susp), 6.0)
    } else {
        let p = [
            (z_support + hp + hr, z_fl),
            (z_support + hp - hr, z_fr),
            (z_support - hp + hr, z_rl),
            (z_support - hp - hr, z_rr),
        ];
        (contact_sum(&p, susp), 4.0)
    };
    let mut wheel_contact = (sum / cnt).clamp(0.0, 1.0);
    if belly_clearance_hu < -4.0 {
        let unload = 1.0 + (belly_clearance_hu + 4.0) / (spec.ground_clearance_hu * 0.65).max(10.0);
        wheel_contact = wheel_contact.min(unload.max(0.10));
    }

    let ahead = 32.0;
    let front_step_hu = (at(hl + ahead, 0.0, z_front) - (z_front + lift))
        .max(at(hl + ahead, -hw, z_fl) - (z_fl + lift))
        .max(at(hl + ahead, hw, z_fr) - (z_fr + lift));
    let rear_step_hu = (at(-hl - ahead, 0.0, z_rear) - (z_rear + lift))
        .max(at(-hl - ahead, -hw, z_rl) - (z_rl + lift))
        .max(at(-hl - ahead, hw, z_rr) - (z_rr + lift));
    let front_abs_slope_deg = deg_from_rise_run(front_step_hu, ahead);
    let rear_abs_slope_deg = deg_from_rise_run(rear_step_hu, ahead);
    let pr = (hull_pitch_deg * hull_pitch_deg + hull_roll_deg * hull_roll_deg).sqrt();
    VehicleGroundProbe {
        z_support,
        hull_pitch_deg,
        hull_roll_deg,
        effective_slope_deg: center.slope_deg.max(pr),
        wheel_contact,
        belly_clearance_hu,
        front_approach_deg: front_abs_slope_deg - hull_pitch_deg,
        front_abs_slope_deg,
        front_step_hu,
        rear_approach_deg: rear_abs_slope_deg + hull_pitch_deg,
        rear_abs_slope_deg,
        rear_step_hu,
    }
}

fn contact_sum(pairs: &[(f64, f64)], susp_travel: f64) -> f64 {
    pairs
        .iter()
        .map(|&(wp, wg)| {
            let gap = wp - wg;
            if gap <= 10.0 {
                1.0
            } else if gap < susp_travel {
                1.0 - (gap - 10.0) / (susp_travel - 10.0).max(1.0)
            } else {
                0.0
            }
        })
        .sum()
}

/// Advances an Empires ground vehicle by `dt` using analytical raycast suspension & VPhysics curves.
pub fn step_vehicle_analytical(
    state: &PlaytestState,
    world: &PlaytestWorld,
    inp: &PlaytestInput,
    dt: f64,
) -> PlaytestState {
    let spec = get_empires_vehicle(&state.vehicle_id);
    let steer_target = inp.right.clamp(-1.0, 1.0);
    let throttle = inp.forward.clamp(-1.0, 1.0);
    let steer_rate = if steer_target.abs() > 0.05 {
        (spec.slow_steering_rate * 2.2).max(3.2)
    } else {
        (spec.steering_rest_rate * 1.8).max(4.2)
    };
    let s_delta = steer_target - state.steer_angle;
    let steer_angle = if s_delta.abs() <= steer_rate * dt {
        steer_target
    } else {
        state.steer_angle + (steer_rate * dt).copysign(s_delta)
    };

    let g_eff = INFANTRY_GRAVITY_HU_S2 * (1.0 + spec.add_gravity);
    let (fx0, fy0) = forward_xy(state.yaw_deg);
    let (rx0, ry0) = right_xy(state.yaw_deg);
    let (mut v_fwd, mut v_lat, mut vz) = (
        state.vx * fx0 + state.vy * fy0,
        state.vx * rx0 + state.vy * ry0,
        state.vz,
    );
    let p_now = probe_vehicle_ground(world, state.x, state.y, state.yaw_deg, spec, state.z);
    let mut grounded = state.grounded && state.z <= p_now.z_support + 12.0;

    let abs_fwd = v_fwd.abs();
    let span = (spec.fast_car_speed_mph - spec.slow_car_speed_mph).max(5.0);
    let st_t = ((abs_fwd / SOURCE_MPH_TO_HU_S - spec.slow_car_speed_mph) / span).clamp(0.0, 1.0);
    let st_scale = (spec.degrees_slow + (spec.degrees_fast - spec.degrees_slow) * st_t)
        / spec.degrees_slow.max(1.0);
    let turn_rate = if !grounded {
        0.0
    } else if spec.tracked {
        let nb = (0.72 * spec.neutral_turn_factor.max(0.65)).clamp(0.55, 1.15);
        spec.turn_rate_deg_s
            * (nb + (1.0 - nb) * (abs_fwd / 95.0).min(1.0))
            * st_scale
            * p_now.wheel_contact.max(0.35)
    } else {
        let hb = if inp.jump && spec.skid_allowed && abs_fwd > 120.0 {
            1.32
        } else {
            1.0
        };
        spec.turn_rate_deg_s
            * (abs_fwd / 52.0).min(1.0)
            * st_scale
            * hb
            * p_now.wheel_contact.max(0.30)
    };

    let d_yaw = steer_angle * if v_fwd < -14.0 { -1.0 } else { 1.0 } * turn_rate * dt;
    let hull_yaw = normalize_angle(state.yaw_deg + d_yaw);
    let mut turret_yaw = normalize_angle(state.turret_yaw_deg + d_yaw + inp.look_yaw_delta_deg);
    if spec.has_turret && spec.turret_model.is_none() {
        let rel = ((turret_yaw - hull_yaw + 180.0).rem_euclid(360.0) - 180.0).clamp(-18.0, 18.0);
        turret_yaw = normalize_angle(hull_yaw + rel);
    }

    let (fx, fy) = forward_xy(hull_yaw);
    let (rx, ry) = right_xy(hull_yaw);
    let p_cur = probe_vehicle_ground(world, state.x, state.y, hull_yaw, spec, state.z);
    let (sin_hp, _) = sin_cos_deg(p_cur.hull_pitch_deg);
    let (sin_hr, _) = sin_cos_deg(p_cur.hull_roll_deg);
    let (_, raw_cos) = sin_cos_deg(p_cur.effective_slope_deg);
    let cos_slope = raw_cos.max(0.15);
    let high_centered = p_cur.belly_clearance_hu < -8.0;
    let tipping = p_cur.hull_roll_deg.abs() >= spec.rollover_angle_deg;
    let cur_deep = world
        .sample_water_z(state.x, state.y, p_cur.z_support)
        .is_some_and(|wz| wz - p_cur.z_support > spec.max_ford_depth_hu);
    let (mut nose_dig, mut side_slip) = (false, false);

    if !grounded {
        vz -= g_eff * dt;
        let drag = (1.0 - 0.08 * dt).max(0.0);
        v_fwd *= drag;
        v_lat *= drag;
    } else {
        let (a_gf, a_gl) = (-g_eff * sin_hp, g_eff * sin_hr);
        let (sin_stall, _) = sin_cos_deg(spec.stall_slope_deg);
        let pwr =
            ((spec.horsepower / spec.mass_kg.max(100.0)) / (2000.0 / 2320.0)).clamp(0.82, 1.22);
        let low_a = g_eff * sin_stall;
        let vmax = if throttle >= 0.0 {
            spec.max_fwd_speed_hu_s
        } else {
            spec.max_rev_speed_hu_s
        };
        let ratio = v_fwd.abs() / vmax.max(1.0);
        let curve = 1.0 / (1.0 + (ratio / 0.68).powf(1.75));
        let grip = spec.tire_friction
            * g_eff
            * cos_slope
            * p_cur
                .wheel_contact
                .max(if high_centered { 0.08 } else { 0.45 });
        let drive = if tipping || cur_deep {
            0.0
        } else if high_centered {
            throttle * (low_a * 0.16).min(grip)
        } else if throttle.abs() > 0.05 {
            if throttle * v_fwd < -15.0 {
                (TANK_BRAKE_DECEL_HU_S2 * 1.25)
                    .min(grip * 1.1)
                    .copysign(throttle)
            } else {
                let cut = (1.0 - (ratio - 0.97).max(0.0) * 10.0).max(0.0);
                throttle * (low_a * (1.0 + 0.1 * (pwr - 1.0)) * curve * cut).min(grip)
            }
        } else {
            0.0
        };
        let mut roll = 22.0 + 0.000_040 * v_fwd * v_fwd;
        if cur_deep {
            roll += 220.0 + 1.4 * v_fwd.abs();
        }
        if high_centered {
            roll += 380.0 * ((-p_cur.belly_clearance_hu - 6.0) / 10.0).min(1.0);
        }
        let a_tot = if inp.jump {
            let cap = TANK_BRAKE_DECEL_HU_S2.max(grip * 1.05);
            if v_fwd.abs() < 25.0 && a_gf.abs() <= cap {
                v_fwd = 0.0;
                0.0
            } else {
                a_gf + (if v_fwd.abs() > 1.0 {
                    -v_fwd.signum()
                } else {
                    -a_gf.signum()
                }) * cap
            }
        } else if throttle.abs() <= 0.05
            && v_fwd.abs() < 14.0
            && a_gf.abs() < 175.0 * p_cur.wheel_contact.max(0.3)
        {
            v_fwd = 0.0;
            0.0
        } else {
            drive
                + a_gf
                + if v_fwd.abs() > 1.0 {
                    -roll.copysign(v_fwd)
                } else {
                    0.0
                }
        };
        v_fwd += a_tot * dt;
        if throttle > 0.05 && v_fwd > spec.max_fwd_speed_hu_s && a_gf <= 0.0 {
            v_fwd = spec.max_fwd_speed_hu_s;
        }
        if throttle < -0.05 && v_fwd < -spec.max_rev_speed_hu_s && a_gf >= 0.0 {
            v_fwd = -spec.max_rev_speed_hu_s;
        }

        let mut lat_g = spec.tire_friction
            * if spec.skid_allowed { 0.46 } else { 0.52 }
            * g_eff
            * cos_slope
            * p_cur.wheel_contact.max(0.45);
        if tipping {
            lat_g *= 0.15;
        }
        if a_gl.abs() > lat_g {
            side_slip = true;
            v_lat = (v_lat + (a_gl - lat_g.copysign(a_gl)) * dt) * (1.0 - 0.85 * dt).max(0.0);
        } else {
            let arr = (lat_g - a_gl.abs()).max(220.0) * dt;
            v_lat = if v_lat.abs() <= arr {
                0.0
            } else {
                v_lat - arr.copysign(v_lat)
            };
        }
        let step_t = (spec.wheel_radius_hu * 0.90).max(20.0);
        if (v_fwd > 8.0 || throttle > 0.05)
            && p_cur.front_approach_deg > spec.approach_angle_deg
            && p_cur.front_abs_slope_deg > spec.approach_angle_deg
            && p_cur.front_step_hu > step_t
        {
            nose_dig = true;
            v_fwd = v_fwd.min(0.0);
        } else if (v_fwd < -8.0 || throttle < -0.05)
            && p_cur.rear_approach_deg > spec.approach_angle_deg
            && p_cur.rear_abs_slope_deg > spec.approach_angle_deg
            && p_cur.rear_step_hu > step_t
        {
            nose_dig = true;
            v_fwd = v_fwd.max(0.0);
        }
    }

    let (mut vx, mut vy) = (fx * v_fwd + rx * v_lat, fy * v_fwd + ry * v_lat);
    let (mut next_xy, blocked, blocker_id) = world.resolve_vehicle_obb_xy(
        [state.x, state.y, state.z],
        [state.x + vx * dt, state.y + vy * dt],
        hull_yaw,
        spec.half_width_hu,
        spec.half_length_hu,
        spec.gunner_eye_z_hu + 24.0,
        spec.ground_clearance_hu.max(24.0),
    );
    if blocked {
        let (mx, my) = (next_xy[0] - state.x, next_xy[1] - state.y);
        v_fwd = (mx * fx + my * fy) / dt.max(1e-5);
        v_lat = (mx * rx + my * ry) / dt.max(1e-5);
        vx = fx * v_fwd + rx * v_lat;
        vy = fy * v_fwd + ry * v_lat;
    }

    let mut p_next = probe_vehicle_ground(world, next_xy[0], next_xy[1], hull_yaw, spec, state.z);
    if grounded
        && p_next.effective_slope_deg > spec.hard_wall_slope_deg
        && p_next.z_support > p_cur.z_support + 6.0
    {
        next_xy = [state.x, state.y];
        p_next = p_cur;
        if v_fwd > 0.0 || (v_fwd < 0.0 && p_cur.hull_pitch_deg < 0.0) {
            v_fwd = 0.0;
        }
        vx = fx * v_fwd + rx * v_lat;
        vy = fy * v_fwd + ry * v_lat;
    }
    let z_next = if !grounded {
        let cz = state.z + vz * dt;
        if cz <= p_next.z_support {
            vz = 0.0;
            grounded = true;
            p_next.z_support
        } else {
            cz
        }
    } else {
        let lvz = v_fwd * sin_hp;
        let pz = state.z + lvz * dt - 0.5 * g_eff * dt * dt;
        if v_fwd.abs() > 260.0 && pz - p_next.z_support > 12.0 {
            grounded = false;
            vz = lvz - g_eff * dt;
            pz
        } else {
            vz = 0.0;
            p_next.z_support
        }
    };

    let deep = world
        .sample_water_z(next_xy[0], next_xy[1], z_next)
        .is_some_and(|wz| wz - z_next > spec.max_ford_depth_hu);
    let uphill = p_next.hull_pitch_deg * if throttle >= -0.05 { 1.0 } else { -1.0 };
    let traction = classify_traction(
        grounded, deep, blocked, &p_next, spec, nose_dig, side_slip, throttle, v_fwd, uphill,
    );
    let (sin_rel, cos_rel) = sin_cos_deg(turret_yaw - hull_yaw);
    let hp_t = p_next.hull_pitch_deg * cos_rel - p_next.hull_roll_deg * sin_rel;
    let raw_p = state.look_pitch_deg + inp.look_pitch_delta_deg;
    let look_pitch = if state.third_person {
        raw_p.clamp(-45.0, 65.0)
    } else if !spec.has_turret {
        raw_p.clamp(-35.0, 25.0)
    } else {
        raw_p.clamp(
            -spec.gun_max_elevation_deg - hp_t,
            spec.gun_max_depression_deg - hp_t,
        )
    };
    let mut out = state.clone();
    out.mode = PlaytestMode::Vehicle;
    (out.x, out.y, out.z) = (next_xy[0], next_xy[1], z_next);
    (out.vx, out.vy, out.vz) = (vx, vy, vz);
    (out.yaw_deg, out.turret_yaw_deg, out.look_pitch_deg) = (hull_yaw, turret_yaw, look_pitch);
    (out.hull_pitch_deg, out.hull_roll_deg) = (p_next.hull_pitch_deg, p_next.hull_roll_deg);
    (out.grounded, out.crouching, out.submerged) = (grounded, false, deep);
    (out.slope_deg, out.traction, out.speed_hu_s) = (p_next.effective_slope_deg, traction, v_fwd);
    out.gun_elevation_deg = -look_pitch - hp_t;
    out.vehicle_id = spec.vehicle_id.to_owned();
    (out.wheel_contact, out.belly_clearance_hu) = (p_next.wheel_contact, p_next.belly_clearance_hu);
    (out.lateral_speed_hu_s, out.steer_angle) = (v_lat, steer_angle);
    out.blocker_id = blocker_id;
    out
}

#[allow(clippy::too_many_arguments)]
fn classify_traction(
    grounded: bool,
    deep: bool,
    blocked: bool,
    p: &VehicleGroundProbe,
    spec: &EmpiresVehicleSpec,
    nose_dig: bool,
    side_slip: bool,
    throttle: f64,
    v_fwd: f64,
    uphill: f64,
) -> TractionState {
    if !grounded {
        TractionState::Airborne
    } else if deep {
        TractionState::Flooded
    } else if blocked {
        TractionState::Blocked
    } else if p.belly_clearance_hu < -8.0 {
        TractionState::HighCentered
    } else if p.hull_roll_deg.abs() >= spec.rollover_angle_deg {
        TractionState::Tipping
    } else if nose_dig {
        TractionState::NoseDig
    } else if side_slip {
        TractionState::SideSlip
    } else if (throttle > 0.05 && p.hull_pitch_deg > 18.0 && v_fwd <= 4.0)
        || (throttle < -0.05 && p.hull_pitch_deg < -18.0 && v_fwd >= -4.0)
        || p.effective_slope_deg > spec.stall_slope_deg
    {
        TractionState::Stall
    } else if uphill > spec.full_speed_slope_deg || p.wheel_contact < 0.72 {
        TractionState::Slow
    } else {
        TractionState::Ok
    }
}
