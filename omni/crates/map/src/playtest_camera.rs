//! Playtest agent spawning and camera-pose derivation for Infantry, Vehicle, and Commander modes.

use glam::{DVec2, DVec3};

use crate::empires_build_grid::{EmpBuildingKind, EmpFaction};
use crate::model::Map;
use crate::playtest_bvh::{CollisionMask, PlaytestWorld};
use crate::playtest_sim::{
    COMMANDER_DEFAULT_PITCH_DEG, COMMANDER_ZOOM_MAX_HU, COMMANDER_ZOOM_MIN_HU,
    INFANTRY_EYE_STAND_HU, INFANTRY_MAX_SLOPE_DEG, INFANTRY_WATER_WADE_DEPTH_HU,
    PlaytestCameraPose, PlaytestMode, PlaytestState, TractionState, VEHICLE_FOLLOW_DIST_MAX_HU,
    VEHICLE_FOLLOW_DIST_MIN_HU, VehicleGroundProbe, normalize_angle, probe_vehicle_ground,
};
use crate::playtest_vehicles::{DEFAULT_VEHICLE_ID, EmpiresVehicleSpec, get_empires_vehicle};

const SPAWN_CLASSES: &[&str] = &[
    "emp_info_player_imp",
    "emp_info_player_nf",
    "info_player_start",
];

/// Spawns a grounded playtest agent, preferring a map spawn entity over `fallback_eye`.
pub fn spawn_playtest_state(
    map: &Map,
    world: &PlaytestWorld,
    mode: PlaytestMode,
    vehicle_id: &str,
    fallback_eye: [f64; 3],
    fallback_yaw: f64,
) -> PlaytestState {
    let vid = if vehicle_id.is_empty() {
        DEFAULT_VEHICLE_ID
    } else {
        vehicle_id
    };
    let spec = get_empires_vehicle(vid);
    let (sx, sy, sz_ref, syaw) = find_map_spawn(map, fallback_eye, fallback_yaw);
    let yaw = normalize_angle(syaw);
    let mut st = PlaytestState {
        mode,
        x: sx,
        y: sy,
        z: sz_ref,
        vx: 0.0,
        vy: 0.0,
        vz: 0.0,
        yaw_deg: yaw,
        turret_yaw_deg: yaw,
        look_pitch_deg: match mode {
            PlaytestMode::Infantry => 3.0,
            PlaytestMode::Vehicle => 12.0,
            PlaytestMode::Commander => COMMANDER_DEFAULT_PITCH_DEG,
        },
        hull_pitch_deg: 0.0,
        hull_roll_deg: 0.0,
        grounded: true,
        crouching: false,
        submerged: false,
        slope_deg: 0.0,
        traction: TractionState::Ok,
        speed_hu_s: 0.0,
        third_person: mode == PlaytestMode::Vehicle,
        follow_dist_hu: spec.follow_dist_default_hu,
        gun_elevation_deg: 0.0,
        hit_border: false,
        vehicle_id: spec.vehicle_id.to_owned(),
        wheel_contact: 1.0,
        belly_clearance_hu: spec.ground_clearance_hu,
        lateral_speed_hu_s: 0.0,
        steer_angle: 0.0,
        eye_height_hu: INFANTRY_EYE_STAND_HU,
        blocker_id: None,
        comm_zoom_hu: 1600.0,
        comm_pitch_deg: COMMANDER_DEFAULT_PITCH_DEG,
        comm_yaw_deg: yaw,
        comm_faction: EmpFaction::Be,
        comm_building_kind: EmpBuildingKind::Barracks,
        comm_building_yaw_deg: 0.0,
    };
    match mode {
        PlaytestMode::Infantry => {
            let g = world.sample_ground(sx, sy, sz_ref, CollisionMask::Infantry);
            let mut z = if g.found { g.z_hu } else { sz_ref };
            let water_z = world.sample_water_z(sx, sy, z);
            let submerged = water_z.is_some_and(|wz| (wz - z) > INFANTRY_WATER_WADE_DEPTH_HU);
            if submerged && let Some(wz) = water_z {
                z = z.max(wz - INFANTRY_WATER_WADE_DEPTH_HU);
            }
            st.z = z;
            st.grounded = !submerged;
            st.submerged = submerged;
            st.slope_deg = g.slope_deg;
            st.traction = if submerged {
                TractionState::Swimming
            } else if g.slope_deg > INFANTRY_MAX_SLOPE_DEG {
                TractionState::Stall
            } else {
                TractionState::Ok
            };
        }
        PlaytestMode::Vehicle => {
            let (vx, vy, vyaw, probe) = resolve_clear_vehicle_spawn(
                world,
                spec,
                sx,
                sy,
                sz_ref,
                yaw,
                fallback_eye,
                normalize_angle(fallback_yaw),
            );
            st.x = vx;
            st.y = vy;
            st.yaw_deg = vyaw;
            st.turret_yaw_deg = vyaw;
            let deep = world
                .sample_water_z(vx, vy, probe.z_support)
                .is_some_and(|wz| (wz - probe.z_support) > spec.max_ford_depth_hu);
            st.z = probe.z_support;
            st.hull_pitch_deg = probe.hull_pitch_deg;
            st.hull_roll_deg = probe.hull_roll_deg;
            st.slope_deg = probe.effective_slope_deg;
            st.wheel_contact = probe.wheel_contact;
            st.belly_clearance_hu = probe.belly_clearance_hu;
            st.submerged = deep;
            st.traction = if deep {
                TractionState::Flooded
            } else if probe.belly_clearance_hu < -8.0 {
                TractionState::HighCentered
            } else if probe.hull_roll_deg.abs() >= spec.rollover_angle_deg {
                TractionState::Tipping
            } else if probe.effective_slope_deg > spec.stall_slope_deg {
                TractionState::Stall
            } else if probe.effective_slope_deg > spec.full_speed_slope_deg {
                TractionState::Slow
            } else {
                TractionState::Ok
            };
        }
        PlaytestMode::Commander => {
            let g = world.sample_ground(sx, sy, sz_ref, CollisionMask::BuildCursor);
            st.z = if g.found { g.z_hu } else { sz_ref };
        }
    }
    st
}

/// Computes the 3D eye/target/FOV camera pose for the current [`PlaytestState`].
pub fn camera_pose_for_state(state: &PlaytestState) -> PlaytestCameraPose {
    match state.mode {
        PlaytestMode::Infantry => {
            let eye_h = if state.eye_height_hu > 0.0 {
                state.eye_height_hu
            } else {
                INFANTRY_EYE_STAND_HU
            };
            let eye = [state.x, state.y, state.z + eye_h];
            let fwd = forward_3d(state.yaw_deg, state.look_pitch_deg);
            let dist = 180.0;
            PlaytestCameraPose {
                eye,
                target: [
                    eye[0] + fwd.x * dist,
                    eye[1] + fwd.y * dist,
                    eye[2] + fwd.z * dist,
                ],
                yaw_deg: state.yaw_deg,
                pitch_deg: state.look_pitch_deg,
                distance_hu: dist,
                fov_deg: 68.0,
            }
        }
        PlaytestMode::Vehicle => {
            let spec = get_empires_vehicle(&state.vehicle_id);
            let anchor_z = state.z + spec.gunner_eye_z_hu;
            let fwd = forward_3d(state.turret_yaw_deg, state.look_pitch_deg);
            if state.third_person {
                let pivot = [state.x, state.y, anchor_z + 36.0];
                let dist = state
                    .follow_dist_hu
                    .clamp(VEHICLE_FOLLOW_DIST_MIN_HU, VEHICLE_FOLLOW_DIST_MAX_HU);
                PlaytestCameraPose {
                    eye: [
                        pivot[0] - fwd.x * dist,
                        pivot[1] - fwd.y * dist,
                        pivot[2] - fwd.z * dist,
                    ],
                    target: pivot,
                    yaw_deg: state.turret_yaw_deg,
                    pitch_deg: state.look_pitch_deg,
                    distance_hu: dist,
                    fov_deg: 65.0,
                }
            } else {
                let eye = [state.x, state.y, anchor_z];
                let dist = 180.0;
                PlaytestCameraPose {
                    eye,
                    target: [
                        eye[0] + fwd.x * dist,
                        eye[1] + fwd.y * dist,
                        eye[2] + fwd.z * dist,
                    ],
                    yaw_deg: state.turret_yaw_deg,
                    pitch_deg: state.look_pitch_deg,
                    distance_hu: dist,
                    fov_deg: 62.0,
                }
            }
        }
        PlaytestMode::Commander => {
            let pitch = state.comm_pitch_deg.clamp(25.0, 85.0);
            let zoom = state
                .comm_zoom_hu
                .clamp(COMMANDER_ZOOM_MIN_HU, COMMANDER_ZOOM_MAX_HU);
            let fwd = forward_3d(state.comm_yaw_deg, pitch);
            let target = [state.x, state.y, state.z];
            PlaytestCameraPose {
                eye: [
                    target[0] - fwd.x * zoom,
                    target[1] - fwd.y * zoom,
                    target[2] - fwd.z * zoom,
                ],
                target,
                yaw_deg: state.comm_yaw_deg,
                pitch_deg: pitch,
                distance_hu: zoom,
                fov_deg: 60.0,
            }
        }
    }
}

fn find_map_spawn(map: &Map, fallback_eye: [f64; 3], fallback_yaw: f64) -> (f64, f64, f64, f64) {
    for ent in &map.entities {
        let cls = ent.classname.trim().to_ascii_lowercase();
        if SPAWN_CLASSES.contains(&cls.as_str())
            && let Some(o) = ent.origin()
        {
            // Source `angles` yaw: 0 = +X east, 90 = +Y north (CCW) -> playtest yaw = 90 - yaw.
            let yaw = ent
                .properties
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("angles"))
                .and_then(|(_, v)| v.split_whitespace().nth(1))
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .map_or(fallback_yaw, |src_yaw| 90.0 - src_yaw);
            return (o.x, o.y, o.z, yaw);
        }
    }
    (
        fallback_eye[0],
        fallback_eye[1],
        fallback_eye[2],
        fallback_yaw,
    )
}

fn forward_3d(yaw_deg: f64, pitch_deg: f64) -> DVec3 {
    let y = DVec2::from_angle(yaw_deg.to_radians());
    let p = DVec2::from_angle(pitch_deg.to_radians());
    DVec3::new(y.y * p.x, y.x * p.x, -p.y)
}

fn vehicle_spawn_probe_if_clear(
    world: &PlaytestWorld,
    spec: &EmpiresVehicleSpec,
    x: f64,
    y: f64,
    ref_z: f64,
    yaw_deg: f64,
) -> Option<VehicleGroundProbe> {
    let probe = probe_vehicle_ground(world, x, y, yaw_deg, spec, ref_z);
    let (_, blocked, _) = world.resolve_vehicle_obb_xy(
        [x, y, probe.z_support],
        [x, y],
        yaw_deg,
        spec.half_width_hu,
        spec.half_length_hu,
        spec.gunner_eye_z_hu + 24.0,
        spec.ground_clearance_hu.max(24.0),
    );
    (!blocked
        && probe.belly_clearance_hu >= -8.0
        && probe.effective_slope_deg <= spec.stall_slope_deg)
        .then_some(probe)
}

#[allow(clippy::too_many_arguments)]
fn resolve_clear_vehicle_spawn(
    world: &PlaytestWorld,
    spec: &EmpiresVehicleSpec,
    sx: f64,
    sy: f64,
    sz_ref: f64,
    syaw: f64,
    fallback_eye: [f64; 3],
    fallback_yaw: f64,
) -> (f64, f64, f64, VehicleGroundProbe) {
    if let Some(p) = vehicle_spawn_probe_if_clear(world, spec, sx, sy, sz_ref, syaw) {
        return (sx, sy, syaw, p);
    }
    if let Some(p) = vehicle_spawn_probe_if_clear(
        world,
        spec,
        fallback_eye[0],
        fallback_eye[1],
        fallback_eye[2],
        fallback_yaw,
    ) {
        return (fallback_eye[0], fallback_eye[1], fallback_yaw, p);
    }
    for (cx, cy, cz, cyaw) in [
        (
            fallback_eye[0],
            fallback_eye[1],
            fallback_eye[2],
            fallback_yaw,
        ),
        (sx, sy, sz_ref, syaw),
    ] {
        for radius in [160.0_f64, 320.0, 480.0] {
            for step in 0..8 {
                let dir = DVec2::from_angle((step as f64) * (std::f64::consts::PI * 0.25));
                let tx = cx + dir.x * radius;
                let ty = cy + dir.y * radius;
                if let Some(p) = vehicle_spawn_probe_if_clear(world, spec, tx, ty, cz, cyaw) {
                    return (tx, ty, cyaw, p);
                }
            }
        }
    }
    (
        sx,
        sy,
        syaw,
        probe_vehicle_ground(world, sx, sy, syaw, spec, sz_ref),
    )
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;
    use crate::{Block, Entity};
    use glam::DVec3;

    #[test]
    fn vehicle_spawn_escapes_cramped_infantry_spawn_to_clear_camera_spot() {
        let mut map = Map::new();
        map.blocks.push(
            Block::from_aabb(
                "floor",
                DVec3::new(-2048.0, -2048.0, -32.0),
                DVec3::new(2048.0, 2048.0, 0.0),
                "CONCRETE/CONCRETEFLOOR001A",
            )
            .expect("floor"),
        );
        // Solid wall right beside the infantry spawn so a Heavy Tank OBB overlaps it.
        map.blocks.push(
            Block::from_aabb(
                "cramped_wall",
                DVec3::new(-40.0, -256.0, 0.0),
                DVec3::new(24.0, 256.0, 192.0),
                "CONCRETE/CONCRETEWALL001A",
            )
            .expect("wall"),
        );
        map.entities.push(
            Entity::point("spawn_nf", "emp_info_player_nf")
                .with_property("origin", "-64 0 8")
                .with_property("angles", "0 0 0"),
        );
        let world = PlaytestWorld::build(&map, &BTreeMap::new(), &BTreeSet::new());
        let st = spawn_playtest_state(
            &map,
            &world,
            PlaytestMode::Vehicle,
            "be_heavy",
            [640.0, 0.0, 64.0],
            90.0,
        );
        assert!(
            (st.x - 640.0).abs() < 1.0 && st.y.abs() < 1.0,
            "expected Heavy Tank to spawn at clear fallback camera spot (640, 0), got ({:.1}, {:.1})",
            st.x,
            st.y
        );
        let spec = get_empires_vehicle("be_heavy");
        let (_, blocked, blocker) = world.resolve_vehicle_obb_xy(
            [st.x, st.y, st.z],
            [st.x, st.y],
            st.yaw_deg,
            spec.half_width_hu,
            spec.half_length_hu,
            spec.gunner_eye_z_hu + 24.0,
            spec.ground_clearance_hu.max(24.0),
        );
        assert!(
            !blocked,
            "spawned Heavy Tank should not be blocked (blocker={blocker:?})"
        );
    }
}
