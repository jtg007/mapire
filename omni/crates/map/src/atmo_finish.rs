//! Atmosphere finish planner: HDR tonemap + `logic_auto`, `env_sun`, `shadow_control`,
//! safe `env_fog_controller` / undivided `sky_camera` sync, roof-aware `env_soundscape`s,
//! unnamed 0-edict static accent lights, and `detail.vbsp` world properties.

use std::collections::BTreeSet;

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::block_has_displacement;
use crate::disp_stitch::sample_displacement_height_at;
use crate::disp_water::is_water_material;
use crate::model::{Block, Entity, IoConnection, Map, format_origin};
use crate::skybox_ring_geom::{finite_or, is_skybox_ring_block};
use crate::sun_shadow::shadow_angles;

const MIN_SAFE_FARZ_HU: u32 = 49_152;
const MAX_TOTAL_SOUNDSCAPES: usize = 12;
const MAX_OUTDOOR_SOUNDSCAPES: usize = 4;
/// Outdoor soundscapes hang this high: the game only plays them with a clear line to the player.
const OUTDOOR_SOUNDSCAPE_LIFT_HU: f64 = 2048.0;
const MAX_ACCENT_LIGHTS: usize = 16;

/// Configuration for [`plan_atmosphere_finish`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AtmosphereFinishConfig {
    pub min_exposure: f64,
    pub max_exposure: f64,
    pub bloom_scale: f64,
    pub tonemap_rate: f64,
    pub enable_env_sun: bool,
    pub sun_color: String,
    pub sun_size: u32,
    pub sun_overlay_size: u32,
    pub shadow_color: String,
    pub shadow_distance: u32,
    pub place_soundscapes: bool,
    pub outdoor_soundscape: String,
    pub indoor_soundscape: String,
    pub place_accent_lights: bool,
    pub accent_light_color: String,
    pub sync_detail_vbsp: bool,
    pub detail_vbsp: String,
    pub detail_material: String,
}

impl Default for AtmosphereFinishConfig {
    fn default() -> Self {
        Self {
            min_exposure: 0.78,
            max_exposure: 1.08,
            bloom_scale: 0.20,
            tonemap_rate: 0.25,
            enable_env_sun: true,
            sun_color: "255 244 214".to_owned(),
            sun_size: 16,
            sun_overlay_size: 24,
            shadow_color: "110 124 148".to_owned(),
            shadow_distance: 96,
            place_soundscapes: true,
            outdoor_soundscape: "emp_alpine_wind".to_owned(),
            indoor_soundscape: "emp_bunker_interior".to_owned(),
            place_accent_lights: true,
            accent_light_color: "255 214 162 180".to_owned(),
            sync_detail_vbsp: true,
            detail_vbsp: "detail_omni.vbsp".to_owned(),
            detail_material: "omni_detail/detailsprites_v2".to_owned(),
        }
    }
}

/// Complete non-mutating atmosphere finish plan produced by [`plan_atmosphere_finish`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AtmosphereFinishPlan {
    pub entities_to_upsert: Vec<Entity>,
    pub soundscapes: Vec<Entity>,
    pub accent_lights: Vec<Entity>,
    pub world_properties: Vec<(String, String)>,
    pub indoor_soundscapes: usize,
    pub outdoor_soundscapes: usize,
    pub accent_light_count: usize,
}

/// Plans HDR tonemap, sun/shadow controls, safe fog + undivided `sky_camera` sync, roof-aware
/// soundscapes, unnamed 0-edict static accent lights, and `detail.vbsp` world properties.
pub fn plan_atmosphere_finish(map: &Map, cfg: &AtmosphereFinishConfig) -> AtmosphereFinishPlan {
    let (w_min, w_max) = playable_bounds(map);
    let diag = (w_max - w_min).length();
    let safe_farz = if diag.is_finite() && (diag + 8192.0).ceil() > f64::from(MIN_SAFE_FARZ_HU) {
        (diag + 8192.0).ceil() as u32
    } else {
        MIN_SAFE_FARZ_HU
    };
    let anchor = DVec3::new(
        (w_min.x + w_max.x) * 0.5,
        (w_min.y + w_max.y) * 0.5,
        (w_min.z + 64.0).min((w_min.z + w_max.z) * 0.5),
    );
    let sun = map
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("light_environment"));
    let sun_angles = sun.and_then(|s| prop_ci(s, "angles")).unwrap_or("0 135 0");
    let sun_pitch = sun.and_then(|s| prop_ci(s, "pitch")).unwrap_or("-45");
    let (fog_ent, fog_start, fog_end, fog_color, fog_density) = build_fog(map, anchor, safe_farz);

    let tonemap_id = "tonemap_main";
    let mut entities_to_upsert = vec![
        fog_ent,
        Entity::point(tonemap_id, "env_tonemap_controller")
            .with_name(tonemap_id)
            .with_property("targetname", tonemap_id)
            .with_property("origin", format_origin(anchor)),
        build_tonemap_auto(anchor, tonemap_id, cfg),
        Entity::point("atmo_shadow", "shadow_control")
            .with_name("atmo_shadow")
            .with_property("origin", format_origin(anchor))
            .with_property("angles", shadow_angles(sun_angles, sun_pitch))
            .with_property("color", cfg.shadow_color.trim())
            .with_property("distance", cfg.shadow_distance.clamp(16, 512).to_string())
            .with_property("disableallshadows", "0"),
    ];
    if cfg.enable_env_sun {
        entities_to_upsert.push(
            Entity::point("atmo_env_sun", "env_sun")
                .with_name("atmo_env_sun")
                .with_property("origin", format_origin(anchor))
                .with_property("angles", sun_angles)
                .with_property("pitch", sun_pitch)
                .with_property("use_angles", "1")
                .with_property("rendercolor", cfg.sun_color.trim())
                .with_property("size", cfg.sun_size.max(1).to_string())
                .with_property("overlaysize", cfg.sun_overlay_size.max(1).to_string())
                .with_property("material", "sprites/light_glow02_add_noz")
                .with_property("overlaymaterial", "sprites/light_glow02_add_noz"),
        );
    }
    if let Some(existing_cam) = map
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("sky_camera"))
    {
        let mut cam = existing_cam.clone();
        // Source divides sky_camera fog distances by `scale` internally; keep exact undivided values.
        for (k, v) in [
            ("fogenable", "1"),
            ("fogcolor", fog_color.as_str()),
            ("fogmaxdensity", fog_density.as_str()),
            ("fogstart", fog_start.as_str()),
            ("fogend", fog_end.as_str()),
        ] {
            cam.properties.insert(k.to_owned(), v.to_owned());
        }
        entities_to_upsert.push(cam);
    }

    let rooms = detect_covered_rooms(map);
    let (soundscapes, indoor_soundscapes, outdoor_soundscapes) = if cfg.place_soundscapes {
        build_soundscapes(map, &rooms, w_min, w_max, cfg)
    } else {
        (Vec::new(), 0, 0)
    };
    let accent_lights = if cfg.place_accent_lights {
        build_accent_lights(map, &rooms, cfg)
    } else {
        Vec::new()
    };
    let accent_light_count = accent_lights.len();
    let mut world_properties = Vec::new();
    if cfg.sync_detail_vbsp {
        for (k, v) in [
            ("detailvbsp", &cfg.detail_vbsp),
            ("detailmaterial", &cfg.detail_material),
        ] {
            if !v.trim().is_empty() {
                world_properties.push((k.to_owned(), v.trim().to_owned()));
            }
        }
    }
    AtmosphereFinishPlan {
        entities_to_upsert,
        soundscapes,
        accent_lights,
        world_properties,
        indoor_soundscapes,
        outdoor_soundscapes,
        accent_light_count,
    }
}

struct RoomAnchor {
    ss_pos: DVec3,
    light_pos: DVec3,
    xy_min: DVec2,
    xy_max: DVec2,
}

fn detect_covered_rooms(map: &Map) -> Vec<RoomAnchor> {
    let solids: Vec<(DVec3, DVec3)> = map
        .blocks
        .iter()
        .filter(|b| !is_skybox_ring_block(b) && is_structural_solid(b))
        .filter_map(|b| b.bounds().ok().map(|a| (a.min, a.max)))
        .collect();
    let mut cands = Vec::new();
    for (ri, &(r_min, r_max)) in solids.iter().enumerate() {
        for (fi, &(f_min, f_max)) in solids.iter().enumerate() {
            let clearance = r_min.z - f_max.z;
            if ri == fi || !(72.0..=512.0).contains(&clearance) {
                continue;
            }
            let (ox0, ox1) = (r_min.x.max(f_min.x), r_max.x.min(f_max.x));
            let (oy0, oy1) = (r_min.y.max(f_min.y), r_max.y.min(f_max.y));
            if ox1 - ox0 < 64.0 || oy1 - oy0 < 64.0 {
                continue;
            }
            let (mx, my) = ((ox0 + ox1) * 0.5, (oy0 + oy1) * 0.5);
            let ss_z = f_max.z + 64.0_f64.min(clearance * 0.5);
            let light_z = (r_min.z - 24.0).max(f_max.z + 48.0).min(r_min.z - 8.0);
            cands.push(RoomAnchor {
                ss_pos: DVec3::new(mx, my, ss_z),
                light_pos: DVec3::new(mx, my, light_z),
                xy_min: DVec2::new(ox0, oy0),
                xy_max: DVec2::new(ox1, oy1),
            });
        }
    }
    cands.sort_by(|a, b| {
        a.ss_pos
            .x
            .total_cmp(&b.ss_pos.x)
            .then_with(|| a.ss_pos.y.total_cmp(&b.ss_pos.y))
            .then_with(|| a.ss_pos.z.total_cmp(&b.ss_pos.z))
    });
    let mut out: Vec<RoomAnchor> = Vec::new();
    for room in cands {
        let p = room.ss_pos.truncate();
        if !out.iter().any(|r| r.ss_pos.truncate().distance(p) < 256.0) {
            out.push(room);
        }
    }
    out
}

fn build_soundscapes(
    map: &Map,
    rooms: &[RoomAnchor],
    w_min: DVec3,
    w_max: DVec3,
    cfg: &AtmosphereFinishConfig,
) -> (Vec<Entity>, usize, usize) {
    let indoor = nonempty_or(&cfg.indoor_soundscape, "emp_bunker_interior");
    let outdoor = nonempty_or(&cfg.outdoor_soundscape, "emp_alpine_wind");
    let mut out = Vec::new();
    for (i, room) in rooms
        .iter()
        .take(MAX_TOTAL_SOUNDSCAPES - MAX_OUTDOOR_SOUNDSCAPES)
        .enumerate()
    {
        // Up to the corners of the room, and barely out of its door.
        let radius = (room.xy_max - room.xy_min).length() * 0.5 + 64.0;
        out.push(
            Entity::point(format!("atmo_ss_indoor_{i}"), "env_soundscape")
                .with_property("origin", format_origin(room.ss_pos))
                .with_property("soundscape", indoor)
                .with_property("radius", radius.clamp(256.0, 4096.0).ceil().to_string()),
        );
    }
    let indoor_count = out.len();
    let playable_disps: BTreeSet<String> = map
        .blocks
        .iter()
        .filter(|b| block_has_displacement(b) && !is_skybox_ring_block(b))
        .map(|b| b.id.clone())
        .collect();
    let fallback_z = (w_min.z + 64.0).min((w_min.z + w_max.z) * 0.5);
    // Everywhere on the map, or a base in a corner would stay silent.
    let reach = (w_max - w_min).truncate().length().max(2048.0).ceil();
    let mut outdoor_count = 0usize;
    for tx in [0.25, 0.75] {
        for ty in [0.25, 0.75] {
            if out.len() >= MAX_TOTAL_SOUNDSCAPES || outdoor_count >= MAX_OUTDOOR_SOUNDSCAPES {
                break;
            }
            let x = w_min.x + (w_max.x - w_min.x) * tx;
            let y = w_min.y + (w_max.y - w_min.y) * ty;
            if rooms
                .iter()
                .any(|r| x >= r.xy_min.x && x <= r.xy_max.x && y >= r.xy_min.y && y <= r.xy_max.y)
            {
                continue;
            }
            let z_open = if playable_disps.is_empty() {
                fallback_z
            } else {
                sample_displacement_height_at(&map.blocks, x, y, Some(&playable_disps))
                    .map_or(fallback_z, |gz| {
                        (gz + OUTDOOR_SOUNDSCAPE_LIFT_HU).min((w_max.z - 192.0).max(gz + 64.0))
                    })
            };
            out.push(
                Entity::point(format!("atmo_ss_outdoor_{outdoor_count}"), "env_soundscape")
                    .with_property("origin", format_origin(DVec3::new(x, y, z_open)))
                    .with_property("soundscape", outdoor)
                    .with_property("radius", reach.to_string()),
            );
            outdoor_count += 1;
        }
    }
    (out, indoor_count, outdoor_count)
}

fn build_accent_lights(
    map: &Map,
    rooms: &[RoomAnchor],
    cfg: &AtmosphereFinishConfig,
) -> Vec<Entity> {
    let color = nonempty_or(&cfg.accent_light_color, "255 214 162 180");
    let mut spots: Vec<DVec3> = rooms.iter().map(|r| r.light_pos).collect();
    for ent in &map.entities {
        let cls = ent.classname.trim().to_ascii_lowercase();
        if matches!(
            cls.as_str(),
            "emp_imp_commander"
                | "emp_nf_commander"
                | "emp_building_imp_barracks"
                | "emp_building_nf_barracks"
        ) && let Some(o) = ent.origin()
        {
            spots.push(o + DVec3::new(0.0, 0.0, 96.0));
        }
    }
    let (mut placed, mut lights) = (Vec::<DVec3>::new(), Vec::new());
    for pos in spots {
        if lights.len() >= MAX_ACCENT_LIGHTS {
            break;
        }
        if placed.iter().any(|p| p.distance(pos) < 192.0) {
            continue;
        }
        placed.push(pos);
        // Intentionally unnamed (no `targetname`) so VRAD bakes it at 0 runtime edicts.
        lights.push(
            Entity::point(format!("atmo_accent_light_{}", lights.len()), "light")
                .with_property("origin", format_origin(pos))
                .with_property("_light", color)
                .with_property("_quadratic_attn", "1"),
        );
    }
    lights
}

fn build_fog(map: &Map, anchor: DVec3, safe_farz: u32) -> (Entity, String, String, String, String) {
    let ctrl = map
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("env_fog_controller"));
    let pick = |k, fb: &str| ctrl.and_then(|c| prop_ci(c, k)).unwrap_or(fb).to_owned();
    let existing_farz = ctrl
        .and_then(|c| prop_ci(c, "farz"))
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v.ceil() as u32)
        .unwrap_or(0);
    let (fs, fe, fc, fd) = (
        pick("fogstart", "4096"),
        pick("fogend", "24576"),
        pick("fogcolor", "185 204 226"),
        pick("fogmaxdensity", "0.85"),
    );
    let id = ctrl.map_or("atmo_fog_controller", |c| c.id.as_str());
    let ent = Entity::point(id, "env_fog_controller")
        .with_property("origin", format_origin(anchor))
        .with_property("fogenable", "1")
        .with_property("spawnflags", "1")
        .with_property("fogblend", "0")
        .with_property("use_angles", "0")
        .with_property("fogstart", &fs)
        .with_property("fogend", &fe)
        .with_property("fogcolor", &fc)
        .with_property("fogmaxdensity", &fd)
        .with_property("farz", existing_farz.max(safe_farz).to_string());
    (ent, fs, fe, fc, fd)
}

fn build_tonemap_auto(anchor: DVec3, tonemap_id: &str, cfg: &AtmosphereFinishConfig) -> Entity {
    let min_exp = finite_or(cfg.min_exposure, 0.78).clamp(0.1, 4.0);
    let max_exp = finite_or(cfg.max_exposure, 1.08).clamp(min_exp, 8.0);
    let bloom = finite_or(cfg.bloom_scale, 0.20).clamp(0.0, 2.0);
    let rate = finite_or(cfg.tonemap_rate, 0.25).clamp(0.05, 5.0);
    let mut auto = Entity::point("atmo_tonemap_auto", "logic_auto")
        .with_name("atmo_tonemap_auto")
        .with_property("origin", format_origin(anchor))
        .with_property("spawnflags", "1");
    for (input, value) in [
        ("SetAutoExposureMin", min_exp),
        ("SetAutoExposureMax", max_exp),
        ("SetBloomScale", bloom),
        ("SetTonemapRate", rate),
    ] {
        auto.connections.push(IoConnection {
            output: "OnMapSpawn".to_owned(),
            target: tonemap_id.to_owned(),
            input: input.to_owned(),
            parameter: format!("{value:.2}"),
            delay: 0.0,
            refire_count: -1,
        });
    }
    auto
}

fn playable_bounds(map: &Map) -> (DVec3, DVec3) {
    let (mut mn, mut mx) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
    let mut any = false;
    for b in &map.blocks {
        if !is_skybox_ring_block(b)
            && let Ok(a) = b.bounds()
        {
            mn = mn.min(a.min);
            mx = mx.max(a.max);
            any = true;
        }
    }
    if any && mn.is_finite() && mx.is_finite() {
        (mn, mx)
    } else {
        (
            DVec3::new(-512.0, -512.0, 0.0),
            DVec3::new(512.0, 512.0, 256.0),
        )
    }
}

fn is_structural_solid(block: &Block) -> bool {
    !block.faces.is_empty()
        && !block
            .faces
            .iter()
            .any(|f| f.displacement.is_some() || is_water_material(&f.material))
        && !block.faces.iter().all(|f| {
            f.material
                .trim()
                .replace('\\', "/")
                .trim_start_matches('/')
                .to_ascii_lowercase()
                .starts_with("tools/")
        })
}

fn prop_ci<'a>(ent: &'a Entity, key: &str) -> Option<&'a str> {
    ent.properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.trim())
        .filter(|v| !v.is_empty())
}

fn nonempty_or<'a>(raw: &'a str, fb: &'a str) -> &'a str {
    let t = raw.trim();
    if t.is_empty() { fb } else { t }
}
