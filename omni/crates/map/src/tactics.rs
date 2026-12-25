//! Pure-Rust Empires 2.39 tactical artillery-range and sightline analyzers (`Paket 6.2`).
//!
//! Reuses [`BuildScene`] so terrain heights, displacements, solids, and static props match the
//! Empires commander build-grid evaluator.

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::economy::find_team_base_origin;
use crate::empires_build_geom::get_prop_ci;
use crate::empires_build_scene::BuildScene;
use crate::empires_rules::CheckContext;
use crate::model::Map;

const EMPIRES_SV_GRAVITY: f64 = 800.0;
const ARTY_MIN_PITCH_DEG: f64 = 15.0;
const ARTY_MAX_PITCH_DEG: f64 = 85.0;
const ARTY_AZIMUTH_COUNT: usize = 36;
const ARTY_MUZZLE_HEIGHT_HU: f64 = 64.0;
const EYE_HEIGHT_HU: f64 = 64.0;
const MAX_REPORTED_SIGHTLINES: usize = 8;

/// Verified Empires 2.39 artillery weapon profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtilleryWeaponId {
    Small,
    Medium,
    He,
    Ranged,
}

/// Ballistic specification for an Empires 2.39 artillery weapon.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArtilleryWeaponSpec {
    pub id: ArtilleryWeaponId,
    pub label_en: &'static str,
    pub label_de: &'static str,
    pub speed_hu_s: f64,
    pub gravity_scale: f64,
}

/// Canonical Empires 2.39 artillery weapon specifications (`sv_gravity = 800`, pitch `15°..85°`).
pub const ARTILLERY_WEAPONS: [ArtilleryWeaponSpec; 4] = [
    ArtilleryWeaponSpec {
        id: ArtilleryWeaponId::Small,
        label_en: "Small Artillery",
        label_de: "Kleine Artillerie",
        speed_hu_s: 2200.0,
        gravity_scale: 0.8,
    },
    ArtilleryWeaponSpec {
        id: ArtilleryWeaponId::Medium,
        label_en: "Medium Artillery",
        label_de: "Mittlere Artillerie",
        speed_hu_s: 2400.0,
        gravity_scale: 0.7,
    },
    ArtilleryWeaponSpec {
        id: ArtilleryWeaponId::He,
        label_en: "HE Artillery",
        label_de: "HE-Artillerie",
        speed_hu_s: 2600.0,
        gravity_scale: 0.7,
    },
    ArtilleryWeaponSpec {
        id: ArtilleryWeaponId::Ranged,
        label_en: "Ranged Artillery",
        label_de: "Langstrecken-Artillerie",
        speed_hu_s: 2800.0,
        gravity_scale: 0.6,
    },
];

/// Ballistic landing footprint solved over 36 azimuths on actual map terrain heights.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArtilleryRing {
    pub origin: [f64; 3],
    pub label: String,
    pub max_flat_range_hu: f64,
    pub min_range_hu: f64,
    pub rim_points: Vec<[f64; 3]>,
}

/// Artillery coverage report returned by [`analyze_artillery_range`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArtilleryAnalysis {
    pub weapon: ArtilleryWeaponId,
    pub rings: Vec<ArtilleryRing>,
    pub can_shell_enemy_base: bool,
}

/// Single line-of-sight probe between two tactical vantage points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SightlineSegment {
    pub from: [f64; 3],
    pub to: [f64; 3],
    pub from_label: String,
    pub to_label: String,
    pub distance_hu: f64,
    pub clear: bool,
}

/// Sightline summary returned by [`analyze_sightlines`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SightlineAnalysis {
    pub bases_see_each_other: bool,
    pub longest_sightlines: Vec<SightlineSegment>,
    pub max_clear_distance_hu: f64,
}

/// Computes ballistic landing rings for `weapon` from BE/NF bases (or `custom_origin`) over real
/// terrain heights and checks whether enemy bases can be shelled.
pub fn analyze_artillery_range(
    map: &Map,
    ctx: &CheckContext,
    weapon: ArtilleryWeaponId,
    custom_origin: Option<[f64; 3]>,
) -> ArtilleryAnalysis {
    let spec = artillery_weapon_spec(weapon);
    let scene = BuildScene::from_map(map, ctx);
    let be_base =
        find_team_base_origin(map, true).map(|p| lift_to_ground(&scene, p, ARTY_MUZZLE_HEIGHT_HU));
    let nf_base =
        find_team_base_origin(map, false).map(|p| lift_to_ground(&scene, p, ARTY_MUZZLE_HEIGHT_HU));

    let mut rings = Vec::new();
    let can_shell_enemy_base = if let Some(custom) = custom_origin {
        let orig = lift_to_ground(&scene, DVec3::from_array(custom), ARTY_MUZZLE_HEIGHT_HU);
        rings.push(solve_artillery_ring(&scene, orig, "custom", spec));
        be_base.is_some_and(|b| can_shell_target(&scene, orig, b, spec))
            || nf_base.is_some_and(|n| can_shell_target(&scene, orig, n, spec))
    } else {
        if let Some(b) = be_base {
            rings.push(solve_artillery_ring(&scene, b, "be_base", spec));
        }
        if let Some(n) = nf_base {
            rings.push(solve_artillery_ring(&scene, n, "nf_base", spec));
        }
        match (be_base, nf_base) {
            (Some(b), Some(n)) => {
                can_shell_target(&scene, b, n, spec) || can_shell_target(&scene, n, b, spec)
            }
            _ => false,
        }
    };

    ArtilleryAnalysis {
        weapon,
        rings,
        can_shell_enemy_base,
    }
}

/// Casts `+64 HU` eye/target rays between BE/NF bases and enabled `emp_resource_point` entities.
pub fn analyze_sightlines(map: &Map, ctx: &CheckContext) -> SightlineAnalysis {
    let scene = BuildScene::from_map(map, ctx);
    let mut points: Vec<(String, DVec3)> = Vec::new();
    if let Some(be) = find_team_base_origin(map, true) {
        points.push((
            "be_base".to_owned(),
            lift_to_ground(&scene, be, EYE_HEIGHT_HU),
        ));
    }
    if let Some(nf) = find_team_base_origin(map, false) {
        points.push((
            "nf_base".to_owned(),
            lift_to_ground(&scene, nf, EYE_HEIGHT_HU),
        ));
    }
    for (idx, pos) in enabled_resource_points(map).into_iter().enumerate() {
        points.push((
            format!("res_{}", idx + 1),
            lift_to_ground(&scene, pos, EYE_HEIGHT_HU),
        ));
    }

    let mut bases_see_each_other = false;
    let mut clear_segments = Vec::new();
    for i in 0..points.len() {
        for j in (i + 1)..points.len() {
            let (l1, p1) = (&points[i].0, points[i].1);
            let (l2, p2) = (&points[j].0, points[j].1);
            let delta = p2 - p1;
            let dist = delta.length();
            if dist <= 1e-3 {
                continue;
            }
            let dir = delta / dist;
            let pad = 8.0_f64.min(dist * 0.1);
            let span = (dist - 2.0 * pad).max(0.0);
            let hit = scene.ray_cast_distance(p1 + dir * pad, dir, span);
            let clear = hit >= span - 1.0;
            if (l1 == "be_base" && l2 == "nf_base") || (l1 == "nf_base" && l2 == "be_base") {
                bases_see_each_other = clear;
            }
            if clear {
                clear_segments.push(SightlineSegment {
                    from: p1.to_array(),
                    to: p2.to_array(),
                    from_label: l1.clone(),
                    to_label: l2.clone(),
                    distance_hu: dist,
                    clear: true,
                });
            }
        }
    }
    clear_segments.sort_by(|a, b| {
        b.distance_hu
            .total_cmp(&a.distance_hu)
            .then_with(|| a.from_label.cmp(&b.from_label))
            .then_with(|| a.to_label.cmp(&b.to_label))
    });
    clear_segments.truncate(MAX_REPORTED_SIGHTLINES);
    let max_clear_distance_hu = clear_segments.first().map_or(0.0, |s| s.distance_hu);
    SightlineAnalysis {
        bases_see_each_other,
        longest_sightlines: clear_segments,
        max_clear_distance_hu,
    }
}

pub(crate) fn enabled_resource_points(map: &Map) -> Vec<DVec3> {
    map.entities
        .iter()
        .filter(|e| {
            e.classname
                .trim()
                .eq_ignore_ascii_case("emp_resource_point")
                && get_prop_ci(&e.properties, "Enabled").is_none_or(|v| v.trim() != "0")
        })
        .filter_map(crate::model::Entity::origin)
        .collect()
}

pub(crate) fn lift_to_ground(scene: &BuildScene, raw: DVec3, offset_z: f64) -> DVec3 {
    let gz = scene
        .sample_surface(raw.x, raw.y, None)
        .map_or(raw.z, |(z, _, _)| z);
    DVec3::new(raw.x, raw.y, gz + offset_z)
}

fn artillery_weapon_spec(id: ArtilleryWeaponId) -> ArtilleryWeaponSpec {
    ARTILLERY_WEAPONS
        .iter()
        .copied()
        .find(|w| w.id == id)
        .unwrap_or(ARTILLERY_WEAPONS[0])
}

fn solve_artillery_ring(
    scene: &BuildScene,
    origin: DVec3,
    label: &str,
    spec: ArtilleryWeaponSpec,
) -> ArtilleryRing {
    let g = EMPIRES_SV_GRAVITY * spec.gravity_scale;
    let v = spec.speed_hu_s;
    let max_flat_range_hu = (v * v) / g;
    let sin_2max = DVec2::from_angle((2.0 * ARTY_MAX_PITCH_DEG).to_radians()).y;
    let min_range_hu = (v * v * sin_2max.abs()) / g;
    let mut rim_points = Vec::with_capacity(ARTY_AZIMUTH_COUNT);

    for i in 0..ARTY_AZIMUTH_COUNT {
        let az = (i as f64) * (360.0 / ARTY_AZIMUTH_COUNT as f64);
        let dir = DVec2::from_angle(az.to_radians());
        let mut best_r = 0.0f64;
        let mut best_z = origin.z - ARTY_MUZZLE_HEIGHT_HU;
        let mut pitch = ARTY_MIN_PITCH_DEG;
        while pitch <= ARTY_MAX_PITCH_DEG + 1e-6 {
            let (r, z) = trace_ballistic_azimuth(scene, origin, dir, v, g, pitch);
            if r > best_r {
                best_r = r;
                best_z = z;
            }
            pitch += 2.5;
        }
        let end_xy = origin.truncate() + dir * best_r;
        rim_points.push([end_xy.x, end_xy.y, best_z]);
    }

    ArtilleryRing {
        origin: origin.to_array(),
        label: label.to_owned(),
        max_flat_range_hu,
        min_range_hu,
        rim_points,
    }
}

fn trace_ballistic_azimuth(
    scene: &BuildScene,
    origin: DVec3,
    dir: DVec2,
    v: f64,
    g: f64,
    pitch_deg: f64,
) -> (f64, f64) {
    let sc = DVec2::from_angle(pitch_deg.to_radians());
    let (vh, vz) = (v * sc.x, v * sc.y);
    let base_ground = origin.z - ARTY_MUZZLE_HEIGHT_HU;
    let mut prev_t = 0.0;
    let mut prev_diff = ARTY_MUZZLE_HEIGHT_HU;
    let dt = 0.25;
    let max_t = (2.0 * vz / g) + 8.0;
    let mut t = dt;
    while t <= max_t {
        let r = vh * t;
        let xy = origin.truncate() + dir * r;
        let z_proj = origin.z + vz * t - 0.5 * g * t * t;
        let ground_z = scene
            .sample_surface(xy.x, xy.y, None)
            .map_or(base_ground, |(z, _, _)| z);
        let diff = z_proj - ground_z;
        if diff <= 0.0 {
            let frac = (prev_diff / (prev_diff - diff).max(1e-6)).clamp(0.0, 1.0);
            let hit_t = prev_t + (t - prev_t) * frac;
            let hit_r = vh * hit_t;
            let hit_xy = origin.truncate() + dir * hit_r;
            let hit_z = scene
                .sample_surface(hit_xy.x, hit_xy.y, None)
                .map_or(base_ground, |(z, _, _)| z);
            return (hit_r, hit_z);
        }
        prev_t = t;
        prev_diff = diff;
        t += dt;
    }
    let flat_r = (vh * (2.0 * vz / g)).max(0.0);
    (flat_r, base_ground)
}

fn can_shell_target(scene: &BuildScene, from: DVec3, to: DVec3, spec: ArtilleryWeaponSpec) -> bool {
    let delta_xy = to.truncate() - from.truncate();
    let dist = delta_xy.length();
    if dist <= 1e-3 {
        return false;
    }
    let g = EMPIRES_SV_GRAVITY * spec.gravity_scale;
    let v = spec.speed_hu_s;
    let target_ground = to.z - ARTY_MUZZLE_HEIGHT_HU;
    let dz = target_ground - from.z;
    // Solve `a*u^2 - dist*u + (a + dz) = 0` where `u = tan(pitch)` and `a = 0.5*g*dist^2/v^2`.
    let a = 0.5 * g * dist * dist / (v * v);
    let disc = dist * dist - 4.0 * a * (a + dz);
    if disc < 0.0 {
        return false;
    }
    let sqrt_disc = disc.sqrt();
    let roots = [
        (dist - sqrt_disc) / (2.0 * a),
        (dist + sqrt_disc) / (2.0 * a),
    ];
    let dir = delta_xy / dist;
    for u in roots {
        let pitch_deg = DVec2::new(1.0, u).to_angle().to_degrees();
        if !(ARTY_MIN_PITCH_DEG - 1e-6..=ARTY_MAX_PITCH_DEG + 1e-6).contains(&pitch_deg) {
            continue;
        }
        let sc = DVec2::from_angle(pitch_deg.to_radians());
        let (vh, vz) = (v * sc.x, v * sc.y);
        let t_end = dist / vh;
        let samples = 16usize;
        let mut clear = true;
        for s in 1..samples {
            let frac = (s as f64) / (samples as f64);
            let t = t_end * frac;
            let xy = from.truncate() + dir * (dist * frac);
            let z_proj = from.z + vz * t - 0.5 * g * t * t;
            if let Some((gz, _, _)) = scene.sample_surface(xy.x, xy.y, None)
                && z_proj < gz
            {
                clear = false;
                break;
            }
        }
        if clear {
            return true;
        }
    }
    false
}
