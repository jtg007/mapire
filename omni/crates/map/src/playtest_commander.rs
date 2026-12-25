//! Empires 2.39 Commander RTS camera, build-cursor evaluation (`0x4600402B`), and
//! interactive entity ray-picking (`func_door`, `func_button`, `trigger_*`, `emp_cap_point`).

use std::collections::BTreeMap;

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::empires_build_grid::{
    BuildBlockReason, EmpBuildingKind, EmpFaction, emp_building_spec,
    evaluate_build_site_0x4600402b,
};
use crate::empires_rules::{CheckContext, PhyModelHulls};
use crate::model::{Entity, Map};
use crate::playtest_bvh::{CollisionMask, PlaytestWorld};
use crate::playtest_sim::{
    COMMANDER_ZOOM_MAX_HU, COMMANDER_ZOOM_MIN_HU, PlaytestInput, PlaytestMode, PlaytestState,
    TractionState, forward_xy, normalize_angle, right_xy,
};

const INTERACTABLE_CLASSES: &[&str] = &[
    "func_door",
    "func_door_rotating",
    "func_button",
    "trigger_multiple",
    "trigger_once",
    "emp_cap_point",
];

/// Result of evaluating the Empires Commander RTS building footprint at a world cursor ray.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommanderCursorEval {
    pub valid: bool,
    pub reason: BuildBlockReason,
    pub reason_de: String,
    pub reason_en: String,
    pub world_pos: [f64; 3],
    pub half_extents: [f64; 3],
    pub ring_points: [[f64; 3]; 8],
    pub building_label: String,
}

/// Nearest interactive Source/Empires brush or point entity intersected by an interaction ray.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InteractableHit {
    pub entity_id: String,
    pub classname: String,
    pub targetname: String,
    pub distance_hu: f64,
    pub hit_point: [f64; 3],
}

/// Steps the Empires 2.39 bird's-eye RTS Commander camera (`WASD` pan, clamped zoom `700..=3600 HU`).
pub fn step_commander(
    state: &PlaytestState,
    world: &PlaytestWorld,
    inp: &PlaytestInput,
    dt: f64,
) -> PlaytestState {
    let mut out = state.clone();
    out.mode = PlaytestMode::Commander;
    out.comm_yaw_deg = normalize_angle(state.comm_yaw_deg + inp.look_yaw_delta_deg);
    out.comm_pitch_deg = (state.comm_pitch_deg + inp.look_pitch_delta_deg).clamp(25.0, 85.0);
    out.comm_zoom_hu = state
        .comm_zoom_hu
        .clamp(COMMANDER_ZOOM_MIN_HU, COMMANDER_ZOOM_MAX_HU);
    let pan_speed =
        (out.comm_zoom_hu * 0.95).clamp(600.0, 3200.0) * if inp.sprint { 1.5 } else { 1.0 };
    let (fx, fy) = forward_xy(out.comm_yaw_deg);
    let (rx, ry) = right_xy(out.comm_yaw_deg);
    let (mf, mr) = (inp.forward.clamp(-1.0, 1.0), inp.right.clamp(-1.0, 1.0));
    out.x += (fx * mf + rx * mr) * pan_speed * dt;
    out.y += (fy * mf + ry * mr) * pan_speed * dt;
    let g = world.sample_ground(out.x, out.y, out.z, CollisionMask::BuildCursor);
    if g.found {
        out.z = g.z_hu;
    }
    out.speed_hu_s = pan_speed * (mf * mf + mr * mr).sqrt().min(1.0);
    out.traction = TractionState::Ok;
    out
}

/// Cycles through all 16 Empires buildings (`8 BE + 8 NF`).
pub fn cycle_commander_building(state: &mut PlaytestState, delta: isize) {
    let f_idx = usize::from(state.comm_faction == EmpFaction::Nf);
    let k_idx = EmpBuildingKind::ALL
        .iter()
        .position(|&k| k == state.comm_building_kind)
        .unwrap_or(0);
    let next =
        ((f_idx * EmpBuildingKind::ALL.len() + k_idx) as isize + delta).rem_euclid(16) as usize;
    state.comm_faction = if next < 8 {
        EmpFaction::Be
    } else {
        EmpFaction::Nf
    };
    state.comm_building_kind = EmpBuildingKind::ALL[next % 8];
}

/// Rotates the Commander building preview footprint (`R` key).
pub fn rotate_commander_building(state: &mut PlaytestState, delta_deg: f64) {
    state.comm_building_yaw_deg = normalize_angle(state.comm_building_yaw_deg + delta_deg);
}

/// Toggles Commander building preview faction between `BE` and `NF`.
pub fn toggle_commander_faction(state: &mut PlaytestState) {
    state.comm_faction = if state.comm_faction == EmpFaction::Be {
        EmpFaction::Nf
    } else {
        EmpFaction::Be
    };
}

/// Raycasts onto `world` and validates the selected Empires building footprint (`0x4600402B`).
pub fn evaluate_commander_cursor(
    map: &Map,
    world: &PlaytestWorld,
    phy_hulls: &BTreeMap<String, PhyModelHulls>,
    ray_origin: [f64; 3],
    ray_dir: [f64; 3],
    state: &PlaytestState,
) -> Option<CommanderCursorEval> {
    let hit = world.raycast(ray_origin, ray_dir, 16_384.0, CollisionMask::BuildCursor)?;
    let ctx = CheckContext {
        model_phy_hulls: phy_hulls.clone(),
        ..CheckContext::default()
    };
    let eval = evaluate_build_site_0x4600402b(
        map,
        &ctx,
        state.comm_faction,
        state.comm_building_kind,
        hit.point[0],
        hit.point[1],
    );
    let spec = emp_building_spec(state.comm_faction, state.comm_building_kind);
    let (reason_de, reason_en) = build_reason_labels(eval.reason);
    let mut ring_points = [[0.0; 3]; 8];
    for (i, slot) in ring_points.iter_mut().enumerate() {
        let ang = (state.comm_building_yaw_deg + (i as f64) * 45.0).to_radians();
        let off = DVec2::from_angle(ang) * spec.collision_radius_hu;
        let (rx, ry) = (hit.point[0] + off.x, hit.point[1] + off.y);
        let g = world.sample_ground(rx, ry, eval.ground_z, CollisionMask::BuildCursor);
        *slot = [rx, ry, if g.found { g.z_hu } else { eval.ground_z }];
    }
    let faction_str = if state.comm_faction == EmpFaction::Be {
        "BE"
    } else {
        "NF"
    };
    Some(CommanderCursorEval {
        valid: eval.fits,
        reason: eval.reason,
        reason_de: reason_de.to_owned(),
        reason_en: reason_en.to_owned(),
        world_pos: [hit.point[0], hit.point[1], eval.ground_z],
        half_extents: [
            spec.width_hu * 0.5,
            spec.length_hu * 0.5,
            spec.height_hu * 0.5,
        ],
        ring_points,
        building_label: format!(
            "{faction_str} {}",
            building_kind_label(state.comm_building_kind)
        ),
    })
}

/// Detects the nearest unoccluded interactive door, button, trigger, or capture point along a ray.
pub fn find_interactable_entity(
    map: &Map,
    world: &PlaytestWorld,
    ray_origin: [f64; 3],
    ray_dir: [f64; 3],
    max_dist: f64,
) -> Option<InteractableHit> {
    let orig = DVec3::from_array(ray_origin);
    let raw_dir = DVec3::from_array(ray_dir);
    let len = raw_dir.length();
    if !orig.is_finite()
        || !raw_dir.is_finite()
        || len < 1e-9
        || !max_dist.is_finite()
        || max_dist <= 0.0
    {
        return None;
    }
    let dir = raw_dir / len;
    let dir_arr = dir.to_array();
    let mut best: Option<(f64, &Entity)> = None;
    let mut best_t = max_dist;
    for ent in &map.entities {
        let cls = ent.classname.trim().to_ascii_lowercase();
        if !INTERACTABLE_CLASSES.contains(&cls.as_str()) {
            continue;
        }
        let hit_t = if ent.is_brush_entity() {
            ent.blocks
                .iter()
                .filter_map(|b| {
                    let rec = b.reconstruct().ok()?;
                    ray_aabb_t(orig, dir, rec.bounds.min, rec.bounds.max, best_t)
                })
                .reduce(f64::min)
        } else {
            let r = if cls == "emp_cap_point" { 64.0 } else { 48.0 };
            ent.origin()
                .and_then(|c| ray_sphere_t(orig, dir, c, r, best_t))
        };
        if let Some(t) = hit_t
            && t <= best_t
        {
            let occluded = t > 2.0
                && world
                    .raycast(ray_origin, dir_arr, t - 2.0, CollisionMask::Infantry)
                    .is_some_and(|occ| occ.source_id != ent.id);
            if !occluded {
                best_t = t;
                best = Some((t, ent));
            }
        }
    }
    best.map(|(t, ent)| {
        let targetname = ent
            .properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("targetname"))
            .map(|(_, v)| v.clone())
            .or_else(|| ent.name.clone())
            .unwrap_or_default();
        InteractableHit {
            entity_id: ent.id.clone(),
            classname: ent.classname.clone(),
            targetname,
            distance_hu: t,
            hit_point: (orig + dir * t).to_array(),
        }
    })
}

fn ray_aabb_t(orig: DVec3, dir: DVec3, lo: DVec3, hi: DVec3, max_t: f64) -> Option<f64> {
    let (mut t0, mut t1) = (0.0f64, max_t);
    for i in 0..3 {
        if dir[i].abs() < 1e-9 {
            if orig[i] < lo[i] - 1e-6 || orig[i] > hi[i] + 1e-6 {
                return None;
            }
        } else {
            let inv = 1.0 / dir[i];
            let (mut a, mut b) = ((lo[i] - orig[i]) * inv, (hi[i] - orig[i]) * inv);
            if a > b {
                core::mem::swap(&mut a, &mut b);
            }
            t0 = t0.max(a);
            t1 = t1.min(b);
            if t0 > t1 + 1e-6 {
                return None;
            }
        }
    }
    (t0 >= 0.0 && t0 <= max_t).then_some(t0)
}

fn ray_sphere_t(orig: DVec3, dir: DVec3, center: DVec3, radius: f64, max_t: f64) -> Option<f64> {
    let oc = orig - center;
    let b = oc.dot(dir);
    let c = oc.length_squared() - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let s = disc.sqrt();
    let t = if -b - s >= 0.0 { -b - s } else { -b + s };
    (t >= 0.0 && t <= max_t).then_some(t)
}

fn building_kind_label(kind: EmpBuildingKind) -> &'static str {
    match kind {
        EmpBuildingKind::VehicleFactory => "Vehicle Factory",
        EmpBuildingKind::Barracks => "Barracks",
        EmpBuildingKind::Refinery => "Refinery",
        EmpBuildingKind::Radar => "Radar",
        EmpBuildingKind::Armory => "Armory",
        EmpBuildingKind::RepairPad => "Repair Pad",
        EmpBuildingKind::MgTurret => "MG Turret",
        EmpBuildingKind::MlTurret => "ML Turret",
    }
}

fn build_reason_labels(reason: BuildBlockReason) -> (&'static str, &'static str) {
    match reason {
        BuildBlockReason::None => ("Bauplatz gültig", "Valid build site"),
        BuildBlockReason::NoSurface => ("Keine Oberfläche", "No surface"),
        BuildBlockReason::CommRestricted => (
            "Commander-Bauverbot (emp_comm_restrict)",
            "Commander build restricted (emp_comm_restrict)",
        ),
        BuildBlockReason::ClipBlocked => ("Durch Clip-Volumen blockiert", "Blocked by clip volume"),
        BuildBlockReason::WaterBlocked => ("Im Wasser nicht baubar", "Cannot build in water"),
        BuildBlockReason::SlopeTooSteep => ("Hang zu steil", "Slope too steep"),
        BuildBlockReason::RingDropExceeded => {
            ("Geländestufe zu tief", "Terrain drop exceeds limit")
        }
        BuildBlockReason::RingRiseExceeded => {
            ("Geländestufe zu hoch", "Terrain rise exceeds limit")
        }
        BuildBlockReason::ObstacleBlocked => ("Durch Hindernis blockiert", "Blocked by obstacle"),
        BuildBlockReason::MissingResourceNode => {
            ("Ressourcen-Punkt fehlt", "Requires resource node")
        }
        BuildBlockReason::ResourceNodeOccupied => {
            ("Ressourcen-Punkt belegt", "Resource node occupied")
        }
    }
}
