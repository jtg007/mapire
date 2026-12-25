//! Pure-Rust deterministic Infantry, Vehicle, and Commander RTS playtest simulation (`Paket 7.2`).
//!
//! Coordinates follow Source / Empires Hammer Units (`+X` east, `+Y` north, `+Z` up):
//! - `yaw_deg`: `0` = north (`+Y`), `90` = east (`+X`), clockwise around `+Z`.
//! - `look_pitch_deg`: positive = looking downward, negative = looking upward.

use glam::DVec2;
use serde::{Deserialize, Serialize};

use crate::empires_build_grid::{EmpBuildingKind, EmpFaction};
use crate::playtest_bvh::{CollisionMask, PlaytestWorld};
pub use crate::playtest_camera::{camera_pose_for_state, spawn_playtest_state};
pub use crate::playtest_commander::{
    CommanderCursorEval, InteractableHit, cycle_commander_building, evaluate_commander_cursor,
    find_interactable_entity, rotate_commander_building, step_commander, toggle_commander_faction,
};
pub use crate::playtest_vehicle_sim::{
    VehicleGroundProbe, probe_vehicle_ground, step_vehicle_analytical,
};

pub const INFANTRY_HALF_XY_HU: f64 = 16.0;
pub const INFANTRY_HEIGHT_STAND_HU: f64 = 72.0;
pub const INFANTRY_HEIGHT_CROUCH_HU: f64 = 54.0;
pub const INFANTRY_EYE_STAND_HU: f64 = 64.0;
pub const INFANTRY_EYE_CROUCH_HU: f64 = 28.0;
pub const INFANTRY_WALK_SPEED_HU_S: f64 = 200.0;
pub const INFANTRY_SPRINT_SPEED_HU_S: f64 = 295.0;
pub const INFANTRY_CROUCH_SPEED_HU_S: f64 = 110.0;
pub const INFANTRY_SWIM_SPEED_HU_S: f64 = 165.0;
pub const INFANTRY_GRAVITY_HU_S2: f64 = 600.0;
pub const INFANTRY_JUMP_SPEED_HU_S: f64 = 255.0;
pub const INFANTRY_MAX_SLOPE_DEG: f64 = 45.0;
pub const INFANTRY_STEP_HEIGHT_HU: f64 = 18.0;
pub const INFANTRY_WATER_WADE_DEPTH_HU: f64 = 38.0;
pub const TANK_BRAKE_DECEL_HU_S2: f64 = 440.0;
pub const COMMANDER_ZOOM_MIN_HU: f64 = 700.0;
pub const COMMANDER_ZOOM_MAX_HU: f64 = 3600.0;
pub const COMMANDER_DEFAULT_PITCH_DEG: f64 = 58.0;
pub const VEHICLE_FOLLOW_DIST_MIN_HU: f64 = 240.0;
pub const VEHICLE_FOLLOW_DIST_MAX_HU: f64 = 920.0;
const MAX_SIM_DT: f64 = 0.05;
const MAX_SUBSTEP_DT: f64 = 1.0 / 60.0;

/// Active playtest camera and physics mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlaytestMode {
    Infantry,
    Vehicle,
    Commander,
}

/// Live traversability & collision status reported by Infantry and Vehicle physics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TractionState {
    Ok,
    Slow,
    Stall,
    HighCentered,
    NoseDig,
    SideSlip,
    Tipping,
    Flooded,
    Swimming,
    Airborne,
    Blocked,
}

/// Player/driver/commander inputs for a single simulation step.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct PlaytestInput {
    pub forward: f64,
    pub right: f64,
    pub jump: bool,
    pub crouch: bool,
    pub sprint: bool,
    pub look_yaw_delta_deg: f64,
    pub look_pitch_delta_deg: f64,
}

/// 3D viewport camera pose derived from [`PlaytestState`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlaytestCameraPose {
    pub eye: [f64; 3],
    pub target: [f64; 3],
    pub yaw_deg: f64,
    pub pitch_deg: f64,
    pub distance_hu: f64,
    pub fov_deg: f64,
}

/// Complete deterministic snapshot of the active Infantry, Vehicle, or Commander agent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaytestState {
    pub mode: PlaytestMode,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
    pub yaw_deg: f64,
    pub turret_yaw_deg: f64,
    pub look_pitch_deg: f64,
    pub hull_pitch_deg: f64,
    pub hull_roll_deg: f64,
    pub grounded: bool,
    pub crouching: bool,
    pub submerged: bool,
    pub slope_deg: f64,
    pub traction: TractionState,
    pub speed_hu_s: f64,
    pub third_person: bool,
    pub follow_dist_hu: f64,
    pub gun_elevation_deg: f64,
    pub hit_border: bool,
    pub vehicle_id: String,
    pub wheel_contact: f64,
    pub belly_clearance_hu: f64,
    pub lateral_speed_hu_s: f64,
    pub steer_angle: f64,
    pub eye_height_hu: f64,
    pub blocker_id: Option<String>,
    pub comm_zoom_hu: f64,
    pub comm_pitch_deg: f64,
    pub comm_yaw_deg: f64,
    pub comm_faction: EmpFaction,
    pub comm_building_kind: EmpBuildingKind,
    pub comm_building_yaw_deg: f64,
}

impl PlaytestState {
    /// Converts `speed_hu_s` (`1 HU = 0.01905 m`) to approximate km/h.
    pub fn speed_kmh(&self) -> f64 {
        self.speed_hu_s.abs() * 0.01905 * 3.6
    }
}

#[inline]
pub(crate) fn forward_xy(yaw_deg: f64) -> (f64, f64) {
    let cs = DVec2::from_angle(yaw_deg.to_radians());
    (cs.y, cs.x)
}

#[inline]
pub(crate) fn right_xy(yaw_deg: f64) -> (f64, f64) {
    let cs = DVec2::from_angle(yaw_deg.to_radians());
    (cs.x, -cs.y)
}

#[inline]
pub(crate) fn normalize_angle(deg: f64) -> f64 {
    deg.rem_euclid(360.0)
}

/// Steps infantry walk/sprint/crouch/jump/swim physics with smooth wall sliding.
pub fn step_infantry(
    state: &PlaytestState,
    world: &PlaytestWorld,
    inp: &PlaytestInput,
    dt: f64,
) -> PlaytestState {
    let yaw = normalize_angle(state.yaw_deg + inp.look_yaw_delta_deg);
    let pitch = (state.look_pitch_deg + inp.look_pitch_delta_deg).clamp(-82.0, 82.0);
    let (fx, fy) = forward_xy(yaw);
    let (rx, ry) = right_xy(yaw);
    let (mf, mr) = (inp.forward.clamp(-1.0, 1.0), inp.right.clamp(-1.0, 1.0));
    let (mut wx, mut wy) = (fx * mf + rx * mr, fy * mf + ry * mr);
    let wlen = (wx * wx + wy * wy).sqrt();
    if wlen > 1.0 {
        wx /= wlen;
        wy /= wlen;
    }

    let crouching = inp.crouch && !state.submerged;
    let speed_goal = if state.submerged {
        INFANTRY_SWIM_SPEED_HU_S
    } else if crouching {
        INFANTRY_CROUCH_SPEED_HU_S
    } else if inp.sprint {
        INFANTRY_SPRINT_SPEED_HU_S
    } else {
        INFANTRY_WALK_SPEED_HU_S
    };
    let (mut vx, mut vy, mut vz) = (wx * speed_goal, wy * speed_goal, state.vz);

    let g_now = world.sample_ground(state.x, state.y, state.z, CollisionMask::Infantry);
    let sliding = state.grounded
        && !state.submerged
        && g_now.found
        && g_now.slope_deg > INFANTRY_MAX_SLOPE_DEG;
    if sliding {
        let n_xy = (g_now.normal[0] * g_now.normal[0] + g_now.normal[1] * g_now.normal[1]).sqrt();
        if n_xy > 1e-6 {
            let (dx, dy) = (g_now.normal[0] / n_xy, g_now.normal[1] / n_xy);
            let uphill = -(vx * dx + vy * dy);
            if uphill > 0.0 {
                vx += dx * uphill;
                vy += dy * uphill;
            }
            vx += dx * 180.0;
            vy += dy * 180.0;
        }
    }

    let body_h = if crouching {
        INFANTRY_HEIGHT_CROUCH_HU
    } else {
        INFANTRY_HEIGHT_STAND_HU
    };
    let (mut next_xy, mut hit_wall, blocker_id) = world.resolve_infantry_move(
        [state.x, state.y, state.z],
        [state.x + vx * dt, state.y + vy * dt],
        INFANTRY_HALF_XY_HU,
        body_h,
        INFANTRY_STEP_HEIGHT_HU,
    );
    let mut g_next = world.sample_ground(next_xy[0], next_xy[1], state.z, CollisionMask::Infantry);
    if !g_next.found && g_now.found {
        g_next.z_hu = state.z;
    }
    if state.grounded
        && !state.submerged
        && g_next.found
        && g_next.slope_deg > INFANTRY_MAX_SLOPE_DEG
        && (g_next.z_hu - state.z) > INFANTRY_STEP_HEIGHT_HU
    {
        next_xy = [state.x, state.y];
        g_next = g_now;
        vx = 0.0;
        vy = 0.0;
        hit_wall = true;
    }

    let water_z = world.sample_water_z(next_xy[0], next_xy[1], g_next.z_hu.max(state.z));
    let swim_surf = water_z.map_or(-1e9, |wz| wz - INFANTRY_WATER_WADE_DEPTH_HU);
    let in_water = water_z.is_some_and(|wz| (wz - g_next.z_hu) > INFANTRY_WATER_WADE_DEPTH_HU);
    let (new_z, grounded, submerged, traction) = if in_water && state.z <= swim_surf + 12.0 {
        let target_z = g_next.z_hu.max(swim_surf);
        vz = if inp.jump {
            (vz + 260.0 * dt).min(140.0)
        } else {
            (target_z - state.z) * 6.0
        };
        let mut nz = g_next.z_hu.max(state.z + vz * dt);
        if nz > swim_surf + 6.0 && !inp.jump {
            nz = swim_surf + 6.0;
            vz = 0.0;
        }
        (nz, nz <= g_next.z_hu + 1.0, true, TractionState::Swimming)
    } else {
        let mut gr = if state.grounded && inp.jump && !sliding {
            vz = INFANTRY_JUMP_SPEED_HU_S;
            false
        } else {
            state.grounded
        };
        let nz = if gr {
            if g_next.z_hu - state.z < -INFANTRY_STEP_HEIGHT_HU * 2.2 {
                gr = false;
                vz -= INFANTRY_GRAVITY_HU_S2 * dt;
                state.z + vz * dt
            } else {
                vz = 0.0;
                g_next.z_hu
            }
        } else {
            vz -= INFANTRY_GRAVITY_HU_S2 * dt;
            let cand = state.z + vz * dt;
            if cand <= g_next.z_hu {
                vz = 0.0;
                gr = true;
                g_next.z_hu
            } else {
                cand
            }
        };
        let tr = if !gr {
            TractionState::Airborne
        } else if hit_wall && blocker_id.is_some() {
            TractionState::Blocked
        } else if g_next.slope_deg > INFANTRY_MAX_SLOPE_DEG {
            TractionState::Stall
        } else {
            TractionState::Ok
        };
        (nz, gr, false, tr)
    };

    let eye_goal = if crouching {
        INFANTRY_EYE_CROUCH_HU
    } else {
        INFANTRY_EYE_STAND_HU
    };
    let eye_step = 260.0 * dt;
    let eye_h = if (eye_goal - state.eye_height_hu).abs() <= eye_step {
        eye_goal
    } else {
        state.eye_height_hu + eye_step.copysign(eye_goal - state.eye_height_hu)
    };
    let (mdx, mdy) = (
        (next_xy[0] - state.x) / dt.max(1e-5),
        (next_xy[1] - state.y) / dt.max(1e-5),
    );

    let mut out = state.clone();
    out.mode = PlaytestMode::Infantry;
    out.x = next_xy[0];
    out.y = next_xy[1];
    out.z = new_z;
    out.vx = vx;
    out.vy = vy;
    out.vz = vz;
    out.yaw_deg = yaw;
    out.turret_yaw_deg = yaw;
    out.look_pitch_deg = pitch;
    out.hull_pitch_deg = 0.0;
    out.hull_roll_deg = 0.0;
    out.grounded = grounded;
    out.crouching = crouching;
    out.submerged = submerged;
    out.slope_deg = g_next.slope_deg;
    out.traction = traction;
    out.speed_hu_s = (mdx * mdx + mdy * mdy).sqrt();
    out.gun_elevation_deg = -pitch;
    out.eye_height_hu = eye_h;
    out.blocker_id = blocker_id;
    out
}

/// Zooms the active Commander (`700..=3600 HU`) or Vehicle chase (`240..=920 HU`) camera.
///
/// Positive `scroll_steps` (scroll up) zooms in; negative `scroll_steps` (scroll down) zooms out.
pub fn adjust_playtest_zoom(state: &mut PlaytestState, scroll_steps: f64) {
    if !scroll_steps.is_finite() || scroll_steps.abs() <= 1e-6 {
        return;
    }
    let factor = 1.16_f64.powf(scroll_steps);
    match state.mode {
        PlaytestMode::Commander => {
            state.comm_zoom_hu =
                (state.comm_zoom_hu / factor).clamp(COMMANDER_ZOOM_MIN_HU, COMMANDER_ZOOM_MAX_HU);
        }
        PlaytestMode::Vehicle => {
            state.follow_dist_hu = (state.follow_dist_hu / factor)
                .clamp(VEHICLE_FOLLOW_DIST_MIN_HU, VEHICLE_FOLLOW_DIST_MAX_HU);
        }
        PlaytestMode::Infantry => {}
    }
}

/// Sub-steps `state` deterministically by `dt <= 0.05 s` according to `state.mode`.
pub fn step_playtest(
    state: &PlaytestState,
    world: &PlaytestWorld,
    inp: &PlaytestInput,
    dt: f64,
) -> PlaytestState {
    let clamped_dt = dt.clamp(0.0, MAX_SIM_DT);
    if clamped_dt <= 1e-6 && inp.look_yaw_delta_deg == 0.0 && inp.look_pitch_delta_deg == 0.0 {
        return state.clone();
    }
    let steps = (clamped_dt / MAX_SUBSTEP_DT).ceil().max(1.0) as usize;
    let sub_dt = if clamped_dt > 1e-6 {
        clamped_dt / (steps as f64)
    } else {
        1e-4
    };
    let mut cur = state.clone();
    for i in 0..steps {
        let mut sub_inp = *inp;
        if i > 0 {
            sub_inp.look_yaw_delta_deg = 0.0;
            sub_inp.look_pitch_delta_deg = 0.0;
        }
        cur = match cur.mode {
            PlaytestMode::Infantry => step_infantry(&cur, world, &sub_inp, sub_dt),
            PlaytestMode::Vehicle => step_vehicle_analytical(&cur, world, &sub_inp, sub_dt),
            PlaytestMode::Commander => step_commander(&cur, world, &sub_inp, sub_dt),
        };
    }
    cur
}
