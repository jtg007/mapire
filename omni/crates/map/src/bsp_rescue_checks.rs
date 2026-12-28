//! Fog, `sky_camera`, and single-BVH spawn-unstick helpers for [`crate::bsp_rescue`].

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;

use crate::collision_bvh::{EMPIRES_PLAYER_HULL_HALF_XY, EMPIRES_PLAYER_HULL_HEIGHT};
use crate::empires_rules::PhyModelHulls;
use crate::geometry::Aabb;
use crate::model::{Entity, Map, format_origin};
use crate::playtest_bvh::{CollisionMask, PlaytestWorld};
use crate::smart_rebase::map_full_bounds;

pub(crate) const MIN_SAFE_FARZ_HU: i32 = 49_152;
pub(crate) const SPAWN_LIFT_HU: f64 = 8.0;
const SUNK_TOLERANCE_HU: f64 = 0.5;
const FOG_DIST_TOL_HU: f64 = 1.0;
const FOG_DENSITY_TOL: f64 = 1e-3;
const SPAWN_CLEAR_XY: f64 = EMPIRES_PLAYER_HULL_HALF_XY - 0.5;
const SPAWN_CLEAR_Z_MIN: f64 = 1.0;
const SPAWN_CLEAR_Z_MAX: f64 = EMPIRES_PLAYER_HULL_HEIGHT - 0.5;
const CEIL_SEARCH_HU: f64 = 256.0;
const CEIL_MARGIN_HU: f64 = 1.0;
const LOCAL_STEP_HU: f64 = 4.0;
const MAX_LOCAL_LIFT_HU: f64 = 128.0;
const DEFAULT_FOG: [(&str, &str); 6] = [
    ("fogblend", "0"),
    ("use_angles", "0"),
    ("fogstart", "4096"),
    ("fogend", "24576"),
    ("fogcolor", "185 204 226"),
    ("fogmaxdensity", "0.85"),
];
const SPAWN_CLASSES: &[&str] = &[
    "emp_info_player_imp",
    "emp_info_player_nf",
    "info_player_start",
];

pub(crate) fn compute_safe_farz_hu(map: &Map) -> i32 {
    if let Some((mn, mx)) = map_full_bounds(map) {
        let diag = (DVec3::from_array(mx) - DVec3::from_array(mn)).length();
        let wanted = (diag + 8_192.0).ceil();
        if wanted.is_finite() && wanted > f64::from(MIN_SAFE_FARZ_HU) {
            return wanted.min(f64::from(i32::MAX)) as i32;
        }
    }
    MIN_SAFE_FARZ_HU
}

pub(crate) fn check_fog_controller(map: &Map, rec_farz: i32) -> (bool, String, String) {
    let ctrls: Vec<&Entity> = map
        .entities
        .iter()
        .filter(|e| {
            e.classname
                .trim()
                .eq_ignore_ascii_case("env_fog_controller")
        })
        .collect();
    if ctrls.is_empty() {
        return (
            true,
            format!("env_fog_controller fehlt (fogenable=1, spawnflags=1, farz={rec_farz})."),
            format!("env_fog_controller missing (fogenable=1, spawnflags=1, farz={rec_farz})."),
        );
    }
    for c in ctrls {
        let en = prop_ci(&c.properties, "fogenable") == Some("1");
        let sf = prop_ci(&c.properties, "spawnflags")
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        let fz = prop_ci(&c.properties, "farz")
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite());
        if !en || (sf & 1) == 0 || !fz.is_some_and(|v| v > 0.0 && v >= f64::from(rec_farz)) {
            let lbl = fz.map_or_else(|| "unset".to_owned(), |v| format!("{v}"));
            return (
                true,
                format!(
                    "env_fog_controller sichern: fogenable=1, spawnflags=1, farz={rec_farz} (war {lbl})."
                ),
                format!(
                    "Lock env_fog_controller: fogenable=1, spawnflags=1, farz={rec_farz} (was {lbl})."
                ),
            );
        }
    }
    (false, String::new(), String::new())
}

/// Where a new object without a place of its own can stand: next to something that is surely inside
/// the map. Outside of the walls it would count as a leak.
pub fn safe_object_place(map: &Map) -> Option<DVec3> {
    const INSIDE: &[&str] = &[
        "emp_nf_commander",
        "emp_imp_commander",
        "emp_building_nf_barracks",
        "emp_building_imp_barracks",
        "emp_info_player_nf",
        "emp_info_player_imp",
        "info_player_start",
        "emp_resource_point",
        "light_environment",
    ];
    let place = |class: &str| {
        let mut objects = map.entities.iter();
        objects
            .find(|e| e.classname.trim().eq_ignore_ascii_case(class))?
            .origin()
    };
    let found = INSIDE.iter().find_map(|class| place(class))?;
    Some(found + DVec3::Z * 72.0)
}

pub(crate) fn apply_safe_fog_controller(map: &mut Map, rec_farz: i32) -> i32 {
    let (mut found, mut chosen) = (false, rec_farz);
    for ent in &mut map.entities {
        if !ent
            .classname
            .trim()
            .eq_ignore_ascii_case("env_fog_controller")
        {
            continue;
        }
        found = true;
        let sf = prop_ci(&ent.properties, "spawnflags")
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        let cur = prop_ci(&ent.properties, "farz")
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| v.ceil().min(f64::from(i32::MAX)) as i32)
            .unwrap_or(0);
        chosen = cur.max(rec_farz);
        // The controller has to be on, but a map without fog must not get any.
        if prop_ci(&ent.properties, "fogenable") == Some("0") {
            set_prop_ci(&mut ent.properties, "fogmaxdensity", "0");
        }
        set_prop_ci(&mut ent.properties, "fogenable", "1");
        set_prop_ci(&mut ent.properties, "spawnflags", &(sf | 1).to_string());
        set_prop_ci(&mut ent.properties, "farz", &chosen.to_string());
        for (k, v) in DEFAULT_FOG {
            if prop_ci(&ent.properties, k).is_none() {
                ent.properties.insert(k.to_owned(), v.to_owned());
            }
        }
    }
    if !found {
        let place = safe_object_place(map).unwrap_or(DVec3::new(0.0, 0.0, 64.0));
        let mut ent = Entity::point("rescue_fog_controller", "env_fog_controller")
            .with_property("origin", format_origin(place))
            .with_property("fogmaxdensity", "0")
            .with_property("fogenable", "1")
            .with_property("spawnflags", "1")
            .with_property("farz", rec_farz.to_string());
        for (k, v) in DEFAULT_FOG {
            ent.properties
                .entry(k.to_owned())
                .or_insert_with(|| v.to_owned());
        }
        map.entities.push(ent);
    }
    chosen
}

fn target_fog(map: &Map, force_en: bool) -> (String, String, String, String, String) {
    let c = map.entities.iter().find(|e| {
        e.classname
            .trim()
            .eq_ignore_ascii_case("env_fog_controller")
    });
    let pick = |k, fb: &str| {
        c.and_then(|e| prop_ci(&e.properties, k))
            .unwrap_or(fb)
            .to_owned()
    };
    let en = if force_en || c.is_none() {
        "1".to_owned()
    } else {
        pick("fogenable", "1")
    };
    (
        en,
        pick("fogstart", "4096"),
        pick("fogend", "24576"),
        pick("fogcolor", "185 204 226"),
        pick("fogmaxdensity", "0.85"),
    )
}

pub(crate) fn check_sky_camera_fog(map: &Map, will_fix_fog: bool) -> (bool, bool, String, String) {
    let cams: Vec<&Entity> = map
        .entities
        .iter()
        .filter(|e| e.classname.trim().eq_ignore_ascii_case("sky_camera"))
        .collect();
    if cams.is_empty() {
        return (false, false, String::new(), String::new());
    }
    let (t_en, t_start, t_end, t_col, t_dens) = target_fog(map, will_fix_fog);
    let (mut mis, mut div16) = (Vec::new(), false);
    for cam in cams {
        let scale = prop_ci(&cam.properties, "scale")
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 1.0)
            .unwrap_or(16.0);
        let c_en = prop_ci(&cam.properties, "fogenable").unwrap_or("");
        if c_en != t_en {
            mis.push(format!("fogenable ({c_en} vs {t_en})"));
        }
        let c_col = norm_ws(prop_ci(&cam.properties, "fogcolor").unwrap_or(""));
        if c_col != norm_ws(&t_col) {
            mis.push(format!("fogcolor ({c_col} vs {t_col})"));
        }
        let c_dens_raw = prop_ci(&cam.properties, "fogmaxdensity");
        let dens_match = match (
            c_dens_raw.and_then(|s| s.parse::<f64>().ok()),
            t_dens.parse::<f64>().ok(),
        ) {
            (Some(g), Some(w)) => (g - w).abs() <= FOG_DENSITY_TOL,
            _ => c_dens_raw.is_some_and(|raw| raw == t_dens.as_str()),
        };
        if !dens_match {
            mis.push(format!(
                "fogmaxdensity ({} vs {t_dens})",
                c_dens_raw.unwrap_or("unset")
            ));
        }
        for (key, target, min_tol) in [("fogstart", &t_start, 64.0), ("fogend", &t_end, 128.0)] {
            if let Ok(want) = target.parse::<f64>() {
                let got = prop_ci(&cam.properties, key).and_then(|s| s.parse::<f64>().ok());
                if got.is_none_or(|g| (g - want).abs() > FOG_DIST_TOL_HU) {
                    if got.is_some_and(|g| (g * scale - want).abs() <= (want * 0.15).max(min_tol)) {
                        div16 = true;
                    }
                    let lbl = got.map_or_else(|| "unset".to_owned(), |g| format!("{g}"));
                    mis.push(format!("{key} ({lbl} vs {target})"));
                }
            }
        }
    }
    if mis.is_empty() {
        return (false, false, String::new(), String::new());
    }
    let joined = mis.into_iter().take(4).collect::<Vec<_>>().join(", ");
    let (nde, nen) = if div16 {
        (
            " (durch 16 geteilt - Source teilt intern durch scale)",
            " (appears divided by 16 - Source divides by scale internally)",
        )
    } else {
        ("", "")
    };
    (
        true,
        div16,
        format!("sky_camera-Nebel weicht ab: {joined}{nde}."),
        format!("sky_camera fog mismatch: {joined}{nen}."),
    )
}

pub(crate) fn sync_sky_cameras(map: &mut Map) -> usize {
    let (en, fs, fe, fc, fd) = target_fog(map, false);
    let mut n = 0usize;
    for ent in map
        .entities
        .iter_mut()
        .filter(|e| e.classname.trim().eq_ignore_ascii_case("sky_camera"))
    {
        // Hard Source Rule: keep exact undivided fogstart/fogend world units.
        for (k, v) in [
            ("fogenable", &en),
            ("fogstart", &fs),
            ("fogend", &fe),
            ("fogcolor", &fc),
            ("fogmaxdensity", &fd),
        ] {
            set_prop_ci(&mut ent.properties, k, v);
        }
        n += 1;
    }
    n
}

fn spawn_hull(x: f64, y: f64, z: f64) -> Aabb {
    Aabb {
        min: DVec3::new(
            x - SPAWN_CLEAR_XY,
            y - SPAWN_CLEAR_XY,
            z + SPAWN_CLEAR_Z_MIN,
        ),
        max: DVec3::new(
            x + SPAWN_CLEAR_XY,
            y + SPAWN_CLEAR_XY,
            z + SPAWN_CLEAR_Z_MAX,
        ),
    }
}

fn local_ceil_and_floor(world: &PlaytestWorld, o: DVec3) -> (Option<f64>, Option<f64>) {
    // Cast upward first from just above origin so single-sided interior ceilings cap downward rays.
    let ceil_z = world
        .raycast(
            [o.x, o.y, o.z + 1.0],
            [0.0, 0.0, 1.0],
            CEIL_SEARCH_HU,
            CollisionMask::Infantry,
        )
        .filter(|h| h.normal[2] < -0.25)
        .map(|h| h.point[2]);
    let down_top = ceil_z.map_or(o.z + 96.0, |cz| (cz - 1.0).min(o.z + 96.0));
    let floor_z = (down_top >= o.z - 1.0)
        .then(|| {
            world
                .raycast(
                    [o.x, o.y, down_top],
                    [0.0, 0.0, -1.0],
                    (down_top - (o.z - 256.0)).max(128.0),
                    CollisionMask::Infantry,
                )
                .filter(|h| h.normal[2] > 0.05)
                .map(|h| h.point[2])
        })
        .flatten();
    // If no floor lies between origin and the downward-facing hit, it may be a floor slab bottom.
    if floor_z.is_none()
        && let Some(slab_bottom_z) = ceil_z
    {
        let next_ceil_z = world
            .raycast(
                [o.x, o.y, slab_bottom_z + 1.0],
                [0.0, 0.0, 1.0],
                CEIL_SEARCH_HU + 128.0,
                CollisionMask::Infantry,
            )
            .filter(|h| h.normal[2] < -0.25)
            .map(|h| h.point[2]);
        let slab_down_top = next_ceil_z.map_or(slab_bottom_z + 128.0, |cz| {
            (cz - 1.0).min(slab_bottom_z + 128.0)
        });
        let slab_floor_z = (slab_down_top >= slab_bottom_z)
            .then(|| {
                world
                    .raycast(
                        [o.x, o.y, slab_down_top],
                        [0.0, 0.0, -1.0],
                        (slab_down_top - slab_bottom_z + 1.0).max(128.0),
                        CollisionMask::Infantry,
                    )
                    .filter(|h| h.normal[2] > 0.05)
                    .map(|h| h.point[2])
            })
            .flatten();
        if slab_floor_z.is_some() {
            return (next_ceil_z, slab_floor_z);
        }
    }
    (ceil_z, floor_z)
}

fn spawn_is_stuck_or_sunk(world: &PlaytestWorld, o: DVec3) -> bool {
    if world.aabb_hits_solid(spawn_hull(o.x, o.y, o.z), CollisionMask::Infantry) {
        return true;
    }
    let (_, floor_z) = local_ceil_and_floor(world, o);
    floor_z.is_some_and(|fz| o.z < fz - SUNK_TOLERANCE_HU)
}

pub(crate) fn find_stuck_or_sunk_spawns(
    map: &Map,
    phy_hulls: &BTreeMap<String, PhyModelHulls>,
) -> Vec<String> {
    let world = PlaytestWorld::build(map, phy_hulls, &BTreeSet::new());
    let mut stuck = BTreeSet::new();
    for ent in &map.entities {
        let low = ent.classname.trim().to_ascii_lowercase();
        if !SPAWN_CLASSES.contains(&low.as_str()) {
            continue;
        }
        if let Some(o) = ent.origin()
            && spawn_is_stuck_or_sunk(&world, o)
        {
            stuck.insert(ent.id.clone());
        }
    }
    stuck.into_iter().collect()
}

pub(crate) fn unstick_map_spawns(
    map: &mut Map,
    phy_hulls: &BTreeMap<String, PhyModelHulls>,
) -> usize {
    let world = PlaytestWorld::build(map, phy_hulls, &BTreeSet::new());
    let mut fixed = 0usize;
    for ent in &mut map.entities {
        let low = ent.classname.trim().to_ascii_lowercase();
        if !SPAWN_CLASSES.contains(&low.as_str()) {
            continue;
        }
        let Some(o) = ent.origin() else { continue };
        if !spawn_is_stuck_or_sunk(&world, o) {
            continue;
        }
        if let Some(target_z) = find_local_safe_spawn_z(&world, o) {
            set_prop_ci(
                &mut ent.properties,
                "origin",
                &format_origin(DVec3::new(o.x, o.y, target_z)),
            );
            fixed += 1;
        }
    }
    fixed
}

fn find_local_safe_spawn_z(world: &PlaytestWorld, o: DVec3) -> Option<f64> {
    let (ceil_z, floor_z) = local_ceil_and_floor(world, o);
    let fits_ceiling =
        |z: f64| ceil_z.is_none_or(|cz| z + EMPIRES_PLAYER_HULL_HEIGHT + CEIL_MARGIN_HU <= cz);
    let valid = |z: f64| {
        if !fits_ceiling(z) {
            return false;
        }
        if world.aabb_hits_solid(spawn_hull(o.x, o.y, z), CollisionMask::Infantry) {
            return false;
        }
        let (_, fnz) = local_ceil_and_floor(world, DVec3::new(o.x, o.y, z));
        !fnz.is_some_and(|fz| z < fz - SUNK_TOLERANCE_HU)
    };

    if let Some(fz) = floor_z {
        let cand = fz + SPAWN_LIFT_HU;
        if valid(cand) {
            return Some(cand);
        }
    }

    let base_z = floor_z.map_or(o.z, |fz| fz.max(o.z));
    let mut step = LOCAL_STEP_HU;
    while step <= MAX_LOCAL_LIFT_HU {
        let cand = base_z + step;
        if !fits_ceiling(cand) {
            break;
        }
        if valid(cand) {
            return Some(cand);
        }
        step += LOCAL_STEP_HU;
    }
    None
}

pub(crate) fn prop_ci<'a>(props: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    props
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.trim())
        .filter(|v| !v.is_empty())
}

pub(crate) fn set_prop_ci(props: &mut BTreeMap<String, String>, key: &str, value: &str) {
    let k = props
        .keys()
        .find(|k| k.eq_ignore_ascii_case(key))
        .cloned()
        .unwrap_or_else(|| key.to_owned());
    props.insert(k, value.to_owned());
}

fn norm_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}
