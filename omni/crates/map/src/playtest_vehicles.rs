//! Official Empires 2.39 ground vehicle catalog (`7 BE + 7 NF`) with exact VPK VPhysics parameters.
//!
//! Ported from `core/playtest_vehicles.py`:
//! - `scripts_dir.vpk/scripts/vehicle_engines.txt`
//! - `scripts_dir.vpk/scripts/surfaceproperties.txt` (`sqrt(1.337 * 0.80) = 1.034`)
//! - `scripts/{imperial|nf}/vehicles/ground/*/*.txt`

use glam::{DMat3, DVec2, DVec3};
use serde::Serialize;

/// Default Empires vehicle ID spawned in Vehicle playtest mode.
pub const DEFAULT_VEHICLE_ID: &str = "be_heavy";
/// Source Engine velocity conversion (`5280 ft * 12 in / 3600 s = 17.6 HU/s per mph`).
pub const SOURCE_MPH_TO_HU_S: f64 = 17.6;
/// Combined Source VPhysics contact friction (`sqrt(jeeptire=1.337 * dirt/grass=0.80)`).
pub const EMPIRES_TIRE_TERRAIN_FRICTION: f64 = 1.034;

/// Physical envelope, exact Empires VPhysics dynamics, and StudioMDL rig for one vehicle.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct EmpiresVehicleSpec {
    pub vehicle_id: &'static str,
    pub faction: &'static str,
    pub label: &'static str,
    pub short_label: &'static str,
    pub hull_model: &'static str,
    pub turret_model: Option<&'static str>,
    pub cannon_model: Option<&'static str>,
    pub z_offset_hu: f64,
    pub hull_yaw_offset_deg: f64,
    pub turret_yaw_offset_deg: f64,
    pub cannon_yaw_offset_deg: f64,
    pub turret_pivot_local: [f64; 3],
    pub cannon_pivot_local: [f64; 3],
    pub half_width_hu: f64,
    pub half_length_hu: f64,
    pub radius_hu: f64,
    pub gunner_eye_z_hu: f64,
    pub mass_kg: f64,
    pub add_gravity: f64,
    pub horsepower: f64,
    pub max_speed_mph: f64,
    pub max_rev_speed_mph: f64,
    pub slow_car_speed_mph: f64,
    pub fast_car_speed_mph: f64,
    pub wheel_radius_hu: f64,
    pub axle_count: u8,
    pub ground_clearance_hu: f64,
    pub approach_angle_deg: f64,
    pub tire_friction: f64,
    pub skid_allowed: bool,
    pub tracked: bool,
    pub neutral_turn_factor: f64,
    pub degrees_slow: f64,
    pub degrees_fast: f64,
    pub slow_steering_rate: f64,
    pub steering_rest_rate: f64,
    pub rollover_angle_deg: f64,
    pub max_fwd_speed_hu_s: f64,
    pub max_rev_speed_hu_s: f64,
    pub accel_hu_s2: f64,
    pub turn_rate_deg_s: f64,
    pub full_speed_slope_deg: f64,
    pub slow_slope_deg: f64,
    pub stall_slope_deg: f64,
    pub hard_wall_slope_deg: f64,
    pub max_ford_depth_hu: f64,
    pub has_turret: bool,
    pub gun_max_depression_deg: f64,
    pub gun_max_elevation_deg: f64,
    pub follow_dist_default_hu: f64,
}

macro_rules! vspec {
    (
        id: $id:expr, fac: $fac:expr, lbl: $lbl:expr, short: $short:expr,
        hull: $hull:expr, tur: $tur:expr, can: $can:expr, zoff: $zoff:expr,
        rig: ($hyo:expr, $tyo:expr, $cyo:expr, $tpiv:expr, $cpiv:expr),
        dims: ($hw:expr, $hl:expr, $rad:expr, $eye:expr),
        phys: ($mass:expr, $ag:expr, $hp:expr, $max:expr, $rev:expr, $slow:expr, $fast:expr),
        susp: ($wr:expr, $ax:expr, $gc:expr, $app:expr, $skid:expr, $trk:expr, $nt:expr),
        steer: ($ds:expr, $df:expr, $ssr:expr, $srr:expr, $roll:expr),
        tune: ($acc:expr, $tr:expr, $s0:expr, $s1:expr, $s2:expr, $s3:expr, $ford:expr),
        gun: ($ht:expr, $dep:expr, $elv:expr, $fd:expr)
    ) => {
        EmpiresVehicleSpec {
            vehicle_id: $id,
            faction: $fac,
            label: $lbl,
            short_label: $short,
            hull_model: $hull,
            turret_model: $tur,
            cannon_model: $can,
            z_offset_hu: $zoff,
            hull_yaw_offset_deg: $hyo,
            turret_yaw_offset_deg: $tyo,
            cannon_yaw_offset_deg: $cyo,
            turret_pivot_local: $tpiv,
            cannon_pivot_local: $cpiv,
            half_width_hu: $hw,
            half_length_hu: $hl,
            radius_hu: $rad,
            gunner_eye_z_hu: $eye,
            mass_kg: $mass,
            add_gravity: $ag,
            horsepower: $hp,
            max_speed_mph: $max,
            max_rev_speed_mph: $rev,
            slow_car_speed_mph: $slow,
            fast_car_speed_mph: $fast,
            wheel_radius_hu: $wr,
            axle_count: $ax,
            ground_clearance_hu: $gc,
            approach_angle_deg: $app,
            tire_friction: EMPIRES_TIRE_TERRAIN_FRICTION,
            skid_allowed: $skid,
            tracked: $trk,
            neutral_turn_factor: $nt,
            degrees_slow: $ds,
            degrees_fast: $df,
            slow_steering_rate: $ssr,
            steering_rest_rate: $srr,
            rollover_angle_deg: $roll,
            max_fwd_speed_hu_s: $max * SOURCE_MPH_TO_HU_S,
            max_rev_speed_hu_s: $rev * SOURCE_MPH_TO_HU_S,
            accel_hu_s2: $acc,
            turn_rate_deg_s: $tr,
            full_speed_slope_deg: $s0,
            slow_slope_deg: $s1,
            stall_slope_deg: $s2,
            hard_wall_slope_deg: $s3,
            max_ford_depth_hu: $ford,
            has_turret: $ht,
            gun_max_depression_deg: $dep,
            gun_max_elevation_deg: $elv,
            follow_dist_default_hu: $fd,
        }
    };
}

/// All 14 official Empires 2.39 ground vehicles (`7 BE + 7 NF`).
pub const EMPIRES_VEHICLES: &[EmpiresVehicleSpec] = &[
    // ---- Brenodi Empire (BE)
    vspec!(
        id: "be_jeep", fac: "BE", lbl: "BE Jeep", short: "BE Jeep",
        hull: "models/imperial/vehicles/ground/jeep/imp_jeep.mdl", tur: None, can: None, zoff: 0.0,
        rig: (0.0, 0.0, 0.0, [0.0, 0.0, 80.0], [0.0, 60.0, 16.0]),
        dims: (48.0, 72.0, 64.0, 64.0),
        phys: (1700.0, 0.50, 800.0, 75.0, 45.0, 10.0, 75.0),
        susp: (21.0, 2, 22.0, 42.0, true, false, 0.0),
        steer: (50.0, 15.0, 1.75, 2.5, 39.0),
        tune: (460.0, 92.0, 20.0, 29.0, 33.0, 39.0, 42.0),
        gun: (false, 10.0, 22.0, 310.0)
    ),
    vspec!(
        id: "be_apc", fac: "BE", lbl: "BE APC", short: "BE APC",
        hull: "models/imperial/vehicles/ground/apc/imp_apc.mdl",
        tur: Some("models/imperial/vehicles/ground/apc/turret.mdl"),
        can: Some("models/imperial/vehicles/ground/apc/cannon.mdl"), zoff: 34.2,
        rig: (0.0, 0.0, 0.0, [0.0, -117.0, 86.4], [0.0, 58.5, 17.1]),
        dims: (74.0, 165.0, 102.0, 132.0),
        phys: (1995.0, 0.33, 900.0, 35.0, 30.0, 10.0, 35.0),
        susp: (34.0, 4, 26.0, 39.0, true, false, 0.0),
        steer: (40.0, 15.0, 2.0, 4.0, 39.0),
        tune: (330.0, 66.0, 17.0, 26.0, 30.0, 36.0, 64.0),
        gun: (true, 15.0, 65.0, 440.0)
    ),
    vspec!(
        id: "be_afv", fac: "BE", lbl: "BE AFV", short: "BE AFV",
        hull: "models/imperial/vehicles/ground/afv/imp_afv.mdl",
        tur: Some("models/imperial/vehicles/ground/afv/turret.mdl"),
        can: Some("models/imperial/vehicles/ground/afv/cannon.mdl"), zoff: 34.9,
        rig: (0.0, 0.0, 0.0, [0.0, -117.0, 86.4], [0.0, 58.5, 17.1]),
        dims: (80.0, 168.0, 105.0, 134.0),
        phys: (2066.0, 0.33, 2000.0, 45.0, 40.0, 10.0, 45.0),
        susp: (34.0, 4, 26.0, 40.0, false, false, 0.0),
        steer: (45.0, 15.0, 3.5, 4.0, 40.0),
        tune: (420.0, 72.0, 20.0, 29.0, 34.0, 39.0, 64.0),
        gun: (true, 15.0, 25.0, 440.0)
    ),
    vspec!(
        id: "be_medium", fac: "BE", lbl: "BE Medium Tank", short: "BE Medium",
        hull: "models/imperial/vehicles/ground/tankmed/imp_mediumtank.mdl",
        tur: Some("models/imperial/vehicles/ground/tankmed/turret.mdl"),
        can: Some("models/imperial/vehicles/ground/tankmed/cannon.mdl"), zoff: 0.0,
        rig: (0.0, 0.0, 0.0, [0.0, 0.0, 70.0], [0.0, 78.55, 17.31]),
        dims: (80.0, 158.0, 104.0, 96.0),
        phys: (2230.0, 0.33, 2000.0, 35.0, 30.0, 10.0, 35.0),
        susp: (15.5, 4, 22.0, 38.0, false, true, 1.15),
        steer: (40.0, 12.0, 1.25, 2.0, 41.0),
        tune: (340.0, 62.0, 19.0, 29.0, 34.0, 38.0, 68.0),
        gun: (true, 5.0, 30.0, 430.0)
    ),
    vspec!(
        id: "be_heavy", fac: "BE", lbl: "BE Heavy Tank", short: "BE Heavy",
        hull: "models/imperial/vehicles/ground/tankheavy/imp_heavytank.mdl",
        tur: Some("models/imperial/vehicles/ground/tankheavy/turret.mdl"),
        can: Some("models/imperial/vehicles/ground/tankheavy/cannon.mdl"), zoff: 0.0,
        rig: (0.0, 0.0, 0.0, [0.0, -16.22, 83.38], [0.0, 103.23, 16.91]),
        dims: (100.0, 160.0, 112.0, 104.0),
        phys: (2320.0, 0.33, 2000.0, 25.0, 20.0, 10.0, 25.0),
        susp: (26.0, 4, 24.0, 38.0, false, true, 1.0),
        steer: (40.0, 15.0, 2.0, 4.0, 41.0),
        tune: (300.0, 56.0, 18.0, 28.0, 33.0, 38.0, 68.0),
        gun: (true, 8.0, 20.0, 450.0)
    ),
    vspec!(
        id: "be_arty", fac: "BE", lbl: "BE Artillery Tank", short: "BE Arty",
        hull: "models/imperial/vehicles/ground/tankartillery/imp_artillerytank.mdl",
        tur: None, can: Some("models/imperial/vehicles/ground/tankartillery/cannon.mdl"), zoff: 0.0,
        rig: (0.0, 0.0, 0.0, [0.0, 0.0, 62.5], [0.0, 26.37, 13.49]),
        dims: (70.0, 136.0, 96.0, 104.0),
        phys: (2055.0, 0.33, 2500.0, 32.0, 22.0, 10.0, 32.0),
        susp: (15.0, 4, 22.0, 37.0, false, true, 0.65),
        steer: (30.0, 15.0, 1.0, 6.0, 39.0),
        tune: (340.0, 52.0, 20.0, 29.0, 34.0, 38.0, 68.0),
        gun: (true, 8.0, 55.0, 430.0)
    ),
    vspec!(
        id: "be_comm", fac: "BE", lbl: "BE Command Vehicle", short: "BE Comm",
        hull: "models/imperial/vehicles/ground/command/imp_command.mdl", tur: None, can: None, zoff: 0.2,
        rig: (0.0, 0.0, 0.0, [0.0, 0.0, 80.0], [0.0, 60.0, 16.0]),
        dims: (84.0, 166.0, 116.0, 136.0),
        phys: (2800.0, 0.33, 2550.0, 30.0, 25.0, 10.0, 25.0),
        susp: (32.0, 3, 24.0, 35.0, false, false, 0.0),
        steer: (45.0, 20.0, 2.0, 4.0, 37.0),
        tune: (290.0, 48.0, 18.0, 28.0, 33.0, 37.0, 74.0),
        gun: (false, 10.0, 22.0, 520.0)
    ),
    // ---- Northern Faction (NF)
    vspec!(
        id: "nf_jeep", fac: "NF", lbl: "NF Jeep", short: "NF Jeep",
        hull: "models/nf/vehicles/ground/jeep/nf_jeep.mdl", tur: None, can: None, zoff: 27.8,
        rig: (0.0, 0.0, 0.0, [0.0, 0.0, 80.0], [0.0, 60.0, 16.0]),
        dims: (62.0, 98.0, 74.0, 68.0),
        phys: (1800.0, 0.50, 800.0, 70.0, 45.0, 10.0, 70.0),
        susp: (23.0, 2, 23.0, 42.0, true, false, 0.0),
        steer: (50.0, 15.0, 1.75, 3.5, 39.0),
        tune: (450.0, 90.0, 20.0, 29.0, 33.0, 39.0, 44.0),
        gun: (false, 10.0, 22.0, 330.0)
    ),
    vspec!(
        id: "nf_apc", fac: "NF", lbl: "NF APC", short: "NF APC",
        hull: "models/nf/vehicles/ground/apc/nf_apc.mdl",
        tur: Some("models/nf/vehicles/ground/apc/turret.mdl"),
        can: Some("models/nf/vehicles/ground/apc/cannon.mdl"), zoff: 42.3,
        rig: (0.0, 0.0, 0.0, [0.0, -9.87, 106.6], [0.0, -2.23, 23.88]),
        dims: (84.0, 172.0, 108.0, 156.0),
        phys: (1995.0, 0.33, 900.0, 35.0, 30.0, 10.0, 35.0),
        susp: (40.0, 2, 28.0, 39.0, true, false, 0.0),
        steer: (35.0, 15.0, 2.0, 4.0, 38.0),
        tune: (330.0, 62.0, 17.0, 26.0, 30.0, 36.0, 68.0),
        gun: (true, 10.0, 65.0, 470.0)
    ),
    vspec!(
        id: "nf_lt", fac: "NF", lbl: "NF Light Tank", short: "NF Light",
        hull: "models/nf/vehicles/ground/tanklight/nf_lighttank.mdl",
        tur: Some("models/nf/vehicles/ground/tanklight/turret.mdl"),
        can: Some("models/nf/vehicles/ground/tanklight/cannon.mdl"), zoff: 31.5,
        rig: (180.0, 0.0, 180.0, [0.0, 33.07, 45.86], [0.0, 21.83, 12.88]),
        dims: (72.0, 108.0, 88.0, 94.0),
        phys: (2066.0, 0.50, 2000.0, 45.0, 40.0, 10.0, 45.0),
        susp: (30.0, 3, 26.0, 41.0, true, false, 0.0),
        steer: (40.0, 15.0, 2.0, 4.0, 40.0),
        tune: (420.0, 74.0, 20.0, 29.0, 34.0, 39.0, 68.0),
        gun: (true, 8.0, 30.0, 380.0)
    ),
    vspec!(
        id: "nf_medium", fac: "NF", lbl: "NF Medium Tank", short: "NF Medium",
        hull: "models/nf/vehicles/ground/tankmedium/nf_medtank.mdl",
        tur: Some("models/nf/vehicles/ground/tankmedium/turret.mdl"),
        can: Some("models/nf/vehicles/ground/tankmedium/cannon.mdl"), zoff: 0.0,
        rig: (0.0, 0.0, 0.0, [0.0, -5.17, 128.75], [23.88, 36.57, 22.29]),
        dims: (108.0, 178.0, 116.0, 146.0),
        phys: (2230.0, 0.33, 2000.0, 35.0, 30.0, 10.0, 35.0),
        susp: (45.0, 4, 26.0, 39.0, false, true, 1.25),
        steer: (50.0, 15.0, 4.0, 4.0, 41.0),
        tune: (340.0, 62.0, 19.0, 29.0, 34.0, 38.0, 68.0),
        gun: (true, 8.0, 30.0, 480.0)
    ),
    vspec!(
        id: "nf_heavy", fac: "NF", lbl: "NF Heavy Tank", short: "NF Heavy",
        hull: "models/nf/vehicles/ground/tankheavy/nf_heavytank.mdl",
        tur: Some("models/nf/vehicles/ground/tankheavy/turret.mdl"),
        can: Some("models/nf/vehicles/ground/tankheavy/cannon.mdl"), zoff: 8.1,
        rig: (0.0, 0.0, 0.0, [0.0, 13.28, 130.83], [0.0, 68.82, 12.88]),
        dims: (108.0, 200.0, 124.0, 156.0),
        phys: (2320.0, 0.33, 2000.0, 25.0, 20.0, 10.0, 25.0),
        susp: (52.0, 4, 26.0, 37.0, false, true, 2.5),
        steer: (55.0, 15.0, 4.0, 4.0, 41.0),
        tune: (300.0, 54.0, 18.0, 28.0, 33.0, 38.0, 68.0),
        gun: (true, 10.0, 30.0, 520.0)
    ),
    vspec!(
        id: "nf_arty", fac: "NF", lbl: "NF Artillery Tank", short: "NF Arty",
        hull: "models/nf/vehicles/ground/tankartillery/nf_artillerytank.mdl",
        tur: None, can: Some("models/nf/vehicles/ground/tankartillery/cannon.mdl"), zoff: 0.0,
        rig: (0.0, 0.0, 0.0, [0.0, -71.88, 109.38], [0.0, 0.0, 0.0]),
        dims: (94.0, 156.0, 108.0, 128.0),
        phys: (2055.0, 0.33, 2500.0, 32.0, 22.0, 10.0, 32.0),
        susp: (45.0, 4, 24.0, 38.0, false, true, 0.85),
        steer: (40.0, 15.0, 1.25, 4.0, 39.0),
        tune: (340.0, 52.0, 20.0, 29.0, 34.0, 38.0, 68.0),
        gun: (true, 8.0, 55.0, 490.0)
    ),
    vspec!(
        id: "nf_comm", fac: "NF", lbl: "NF Command Vehicle", short: "NF Comm",
        hull: "models/nf/vehicles/ground/command/nf_command.mdl", tur: None, can: None, zoff: 57.6,
        rig: (0.0, 0.0, 0.0, [0.0, 0.0, 80.0], [0.0, 60.0, 16.0]),
        dims: (138.0, 220.0, 146.0, 186.0),
        phys: (2800.0, 0.33, 2550.0, 30.0, 25.0, 10.0, 25.0),
        susp: (32.0, 4, 24.0, 34.0, false, false, 0.0),
        steer: (60.0, 30.0, 4.0, 4.0, 36.0),
        tune: (290.0, 46.0, 18.0, 28.0, 33.0, 37.0, 82.0),
        gun: (false, 10.0, 22.0, 620.0)
    ),
];

fn canonical_vehicle_id(id: &str) -> &str {
    match id.trim().to_ascii_lowercase().as_str() {
        "be_artillery" => "be_arty",
        "be_command" => "be_comm",
        "nf_light" => "nf_lt",
        "nf_artillery" => "nf_arty",
        "nf_command" => "nf_comm",
        _ => id.trim(),
    }
}

/// Resolves `id` (supporting legacy aliases like `be_artillery` / `nf_light`) or falls back to
/// [`DEFAULT_VEHICLE_ID`] (`be_heavy`).
pub fn get_empires_vehicle(id: &str) -> &'static EmpiresVehicleSpec {
    let want = canonical_vehicle_id(id);
    EMPIRES_VEHICLES
        .iter()
        .find(|v| v.vehicle_id.eq_ignore_ascii_case(want))
        .unwrap_or_else(|| {
            EMPIRES_VEHICLES
                .iter()
                .find(|v| v.vehicle_id == DEFAULT_VEHICLE_ID)
                .unwrap_or(&EMPIRES_VEHICLES[0])
        })
}

/// Cycles `cur` by `delta` steps through all 14 vehicles in [`EMPIRES_VEHICLES`].
pub fn next_empires_vehicle_id(cur: &str, delta: isize) -> &'static str {
    let want = canonical_vehicle_id(cur);
    let idx = EMPIRES_VEHICLES
        .iter()
        .position(|v| v.vehicle_id.eq_ignore_ascii_case(want))
        .unwrap_or(4);
    let len = EMPIRES_VEHICLES.len() as isize;
    EMPIRES_VEHICLES[(idx as isize + delta).rem_euclid(len) as usize].vehicle_id
}

/// World-space StudioMDL placement for one articulated Empires vehicle part (hull, turret, cannon).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VehicleRigPart {
    pub model_path: &'static str,
    pub origin: [f64; 3],
    pub angles_deg: [f64; 3],
}

/// Rotation matrix mapping local Empires vehicle coords (`+Y` fwd, `+X` right, `+Z` up) to world HU.
pub fn hull_rotation_matrix(yaw_deg: f64, pitch_deg: f64, roll_deg: f64) -> DMat3 {
    let y = DVec2::from_angle(yaw_deg.to_radians());
    let p = DVec2::from_angle(pitch_deg.to_radians());
    let r = DVec2::from_angle(roll_deg.to_radians());
    let (cy, sy) = (y.x, y.y);
    let (cp, sp) = (p.x, p.y);
    let (cr, sr) = (r.x, r.y);
    let rz = DMat3::from_cols(
        DVec3::new(cy, -sy, 0.0),
        DVec3::new(sy, cy, 0.0),
        DVec3::new(0.0, 0.0, 1.0),
    );
    let rx = DMat3::from_cols(
        DVec3::new(1.0, 0.0, 0.0),
        DVec3::new(0.0, cp, sp),
        DVec3::new(0.0, -sp, cp),
    );
    let ry = DMat3::from_cols(
        DVec3::new(cr, 0.0, -sr),
        DVec3::new(0.0, 1.0, 0.0),
        DVec3::new(sr, 0.0, cr),
    );
    rz * rx * ry
}

/// Converts a 3×3 world rotation matrix into Source `(pitch, yaw, roll)` degrees (`Rz * Ry * Rx`).
pub fn rotation_matrix_to_source_angles(rot: DMat3) -> [f64; 3] {
    let sp = (-rot.x_axis.z).clamp(-1.0, 1.0);
    let cp = (1.0 - sp * sp).max(0.0).sqrt();
    let pitch = DVec2::new(cp, sp).to_angle();
    let (yaw, roll) = if cp > 1e-6 {
        (
            DVec2::new(rot.x_axis.x, rot.x_axis.y).to_angle(),
            DVec2::new(rot.z_axis.z, rot.y_axis.z).to_angle(),
        )
    } else {
        (DVec2::new(rot.y_axis.y, -rot.y_axis.x).to_angle(), 0.0)
    };
    [pitch.to_degrees(), yaw.to_degrees(), roll.to_degrees()]
}

/// Computes exact world origins and Source `(pitch, yaw, roll)` angles for an Empires vehicle's
/// StudioMDL hull, independent rotating turret, and elevating cannon barrel.
pub fn vehicle_rig_parts(
    spec: &EmpiresVehicleSpec,
    ground_pos: [f64; 3],
    hull_yaw_deg: f64,
    hull_pitch_deg: f64,
    hull_roll_deg: f64,
    turret_yaw_deg: f64,
    gun_elevation_deg: f64,
) -> Vec<VehicleRigPart> {
    let hull_rot_fwd = hull_rotation_matrix(hull_yaw_deg, hull_pitch_deg, hull_roll_deg);
    let ground = DVec3::from_array(ground_pos);
    let hull_origin = ground + hull_rot_fwd * DVec3::new(0.0, 0.0, spec.z_offset_hu);
    let hull_mdl_rot = hull_rot_fwd * hull_rotation_matrix(spec.hull_yaw_offset_deg, 0.0, 0.0);

    let mut parts = Vec::with_capacity(3);
    parts.push(VehicleRigPart {
        model_path: spec.hull_model,
        origin: hull_origin.to_array(),
        angles_deg: rotation_matrix_to_source_angles(hull_mdl_rot),
    });

    if spec.turret_model.is_some() || spec.cannon_model.is_some() {
        let turret_origin = hull_origin + hull_rot_fwd * DVec3::from_array(spec.turret_pivot_local);
        let rel_turret_yaw = turret_yaw_deg - hull_yaw_deg;
        let turret_rot_fwd = hull_rot_fwd * hull_rotation_matrix(rel_turret_yaw, 0.0, 0.0);
        if let Some(tur) = spec.turret_model {
            let tur_rot =
                turret_rot_fwd * hull_rotation_matrix(spec.turret_yaw_offset_deg, 0.0, 0.0);
            parts.push(VehicleRigPart {
                model_path: tur,
                origin: turret_origin.to_array(),
                angles_deg: rotation_matrix_to_source_angles(tur_rot),
            });
        }
        if let Some(can) = spec.cannon_model {
            let can_origin =
                turret_origin + turret_rot_fwd * DVec3::from_array(spec.cannon_pivot_local);
            let elev =
                gun_elevation_deg.clamp(-spec.gun_max_depression_deg, spec.gun_max_elevation_deg);
            let can_rot = turret_rot_fwd
                * hull_rotation_matrix(0.0, elev, 0.0)
                * hull_rotation_matrix(spec.cannon_yaw_offset_deg, 0.0, 0.0);
            parts.push(VehicleRigPart {
                model_path: can,
                origin: can_origin.to_array(),
                angles_deg: rotation_matrix_to_source_angles(can_rot),
            });
        }
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heavy_tank_rig_mounts_turret_and_cannon_above_hull() {
        let spec = get_empires_vehicle("be_heavy");
        let parts = vehicle_rig_parts(spec, [100.0, 200.0, 50.0], 0.0, 0.0, 0.0, 0.0, 0.0);
        assert_eq!(parts.len(), 3);
        assert!((parts[0].origin[2] - 50.0).abs() < 1e-6);
        assert!((parts[1].origin[2] - 133.38).abs() < 1e-4);
        assert!((parts[2].origin[1] - (200.0 - 16.22 + 103.23)).abs() < 1e-4);
        assert!((parts[2].origin[2] - (50.0 + 83.38 + 16.91)).abs() < 1e-4);
    }

    #[test]
    fn compass_east_yaw_maps_local_plus_y_to_world_plus_x() {
        let rot = hull_rotation_matrix(90.0, 0.0, 0.0);
        let fwd = rot * DVec3::Y;
        assert!((fwd.x - 1.0).abs() < 1e-9 && fwd.y.abs() < 1e-9 && fwd.z.abs() < 1e-9);
        let ang = rotation_matrix_to_source_angles(rot);
        assert!((ang[1] + 90.0).abs() < 1e-6);
    }
}
