//! Empires starter map generator and banned-model rules backed by `omni/games/empires/*.toml`.

use std::collections::BTreeMap;

use glam::DVec3;
use omni_map::{Block, Entity, Map};
use serde::{Deserialize, Serialize};

use crate::starter_layout::{BASE_WALL_DISTANCE_HU, StarterLayout, push_bases_and_resources};
use crate::vmf::VmfError;

const STARTER_TOML: &str = include_str!("../../../games/empires/starter.toml");
const BANNED_MODELS_TOML: &str = include_str!("../../../games/empires/banned_models.toml");

/// Minimum allowed `env_fog_controller.farz` per Hard Source Engine Rules (`AGENTS.md`).
pub const MIN_SAFE_FOG_FARZ: u32 = 49_152;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct StarterConfig {
    pub arena: ArenaConfig,
    pub atmosphere: AtmosphereConfig,
    pub required_entity_counts: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ArenaConfig {
    pub half_extent_hu: f64,
    pub floor_thickness_hu: f64,
    pub sky_height_hu: f64,
    pub sky_wall_thickness_hu: f64,
    pub floor_material: String,
    pub sky_material: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AtmosphereConfig {
    pub skyname: String,
    pub sun_angles: String,
    pub sun_pitch: String,
    pub sun_light: String,
    pub sun_ambient: String,
    pub fog_enable: String,
    pub fog_spawnflags: String,
    pub fog_farz: u32,
    pub fog_start: u32,
    pub fog_end: u32,
    pub fog_max_density: String,
    pub fog_color: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BannedModelSkin {
    pub substring: String,
    pub skin: i32,
    pub reason: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BannedModelsConfig {
    pub foliage_vrad_flags: BTreeMap<String, String>,
    pub banned_static_substrings: Vec<String>,
    pub banned_model_skins: Vec<BannedModelSkin>,
}

impl BannedModelsConfig {
    /// Load the canonical banned-models and foliage VRAD rule table from `omni/games/empires/`.
    pub fn load_default() -> Result<Self, VmfError> {
        toml::from_str(BANNED_MODELS_TOML)
            .map_err(|err| VmfError::InvalidFormat(format!("invalid banned_models.toml: {err}")))
    }

    /// Return `Some(reason)` if `(model_path, skin)` violates Empires banned-model rules.
    pub fn check_static_prop(&self, model_path: &str, skin: i32) -> Option<String> {
        let norm = model_path.replace('\\', "/").to_ascii_lowercase();
        for banned in &self.banned_static_substrings {
            if norm.contains(&banned.to_ascii_lowercase()) {
                return Some(format!(
                    "model `{model_path}` matches banned static prop `{banned}`"
                ));
            }
        }
        for rule in &self.banned_model_skins {
            if norm.contains(&rule.substring.to_ascii_lowercase()) && skin == rule.skin {
                return Some(format!(
                    "model `{model_path}` with skin {skin} is banned: {}",
                    rule.reason
                ));
            }
        }
        None
    }
}

/// Load the canonical Empires starter configuration from `omni/games/empires/starter.toml`.
pub fn load_starter_config() -> Result<StarterConfig, VmfError> {
    let cfg: StarterConfig = toml::from_str(STARTER_TOML)
        .map_err(|err| VmfError::InvalidFormat(format!("invalid starter.toml: {err}")))?;
    if cfg.atmosphere.fog_farz < MIN_SAFE_FOG_FARZ {
        return Err(VmfError::InvalidFormat(format!(
            "starter.toml fog_farz ({}) must be >= {MIN_SAFE_FOG_FARZ}",
            cfg.atmosphere.fog_farz
        )));
    }
    Ok(cfg)
}

const FLOOR_LIGHTMAP_SCALE: u32 = 128;
const MAX_FLOOR_SLAB_HU: f64 = 126.0 * FLOOR_LIGHTMAP_SCALE as f64;

/// Shape of a square starting map: outer hull heights, optional flat floor and base placement.
#[derive(Debug, Clone, PartialEq)]
pub struct StarterShell {
    /// Lower edge of the sky walls; the ground has to close the map above it.
    pub hull_bottom_z: f64,
    pub sky_top_z: f64,
    /// `true` adds the flat measuring floor at `z = 0`; `false` leaves the ground to the caller.
    pub flat_floor: bool,
    pub layout: StarterLayout,
}

/// Build the default Empires starter map: a flat, sealed 8192 × 8192 HU arena with sky, sun, safe
/// master fog (`farz >= 49152`) and both bases in opposite corners.
pub fn create_empires_starter_map() -> Result<Map, VmfError> {
    let a = load_starter_config()?.arena;
    create_starter_map_with_shell(&StarterShell {
        hull_bottom_z: 0.0,
        sky_top_z: a.sky_height_hu,
        flat_floor: true,
        layout: StarterLayout::flat_arena(a.half_extent_hu),
    })
}

/// Build a sealed Empires starting map of any size around `shell`, containing the skybox, sun,
/// safe master fog and all required Empires gameplay entities.
pub fn create_starter_map_with_shell(shell: &StarterShell) -> Result<Map, VmfError> {
    let cfg = load_starter_config()?;
    let a = &cfg.arena;
    let atmo = &cfg.atmosphere;
    let h = shell.layout.half_extent_hu;
    let ft = a.floor_thickness_hu;
    let (lo, sh) = (shell.hull_bottom_z, shell.sky_top_z);
    let wt = a.sky_wall_thickness_hu;
    if h <= BASE_WALL_DISTANCE_HU || sh <= lo {
        return Err(VmfError::InvalidFormat(format!(
            "starter map too small: half extent {h}, walls {lo}..{sh}"
        )));
    }

    let mut map = Map::new();
    map.world_properties
        .insert("classname".to_owned(), "worldspawn".to_owned());
    map.world_properties
        .insert("mapversion".to_owned(), "1".to_owned());
    map.world_properties
        .insert("skyname".to_owned(), atmo.skyname.clone());

    let sky = a.sky_material.as_str();
    let mut hull = Vec::new();
    if shell.flat_floor {
        // One slab, or 2 × 2 slabs once a side would exceed the 126 luxels VBSP allows per face.
        let n = (((h + wt) * 2.0 / MAX_FLOOR_SLAB_HU).ceil() as usize).max(1);
        let edge = |i: usize| -h - wt + (h + wt) * 2.0 * i as f64 / n as f64;
        for i in 0..n * n {
            let (x, y) = (i % n, i / n);
            let id = if i == 0 {
                "starter_floor".to_owned()
            } else {
                format!("starter_floor_{}", i + 1)
            };
            hull.push((
                id,
                DVec3::new(edge(x), edge(y), lo - ft),
                DVec3::new(edge(x + 1), edge(y + 1), lo),
                a.floor_material.as_str(),
            ));
        }
    }
    hull.extend([
        (
            "starter_sky_ceiling".to_owned(),
            DVec3::new(-h - wt, -h - wt, sh),
            DVec3::new(h + wt, h + wt, sh + wt),
            sky,
        ),
        (
            "starter_sky_west".to_owned(),
            DVec3::new(-h - wt, -h, lo),
            DVec3::new(-h, h, sh),
            sky,
        ),
        (
            "starter_sky_east".to_owned(),
            DVec3::new(h, -h, lo),
            DVec3::new(h + wt, h, sh),
            sky,
        ),
        (
            "starter_sky_south".to_owned(),
            DVec3::new(-h - wt, -h - wt, lo),
            DVec3::new(h + wt, -h, sh),
            sky,
        ),
        (
            "starter_sky_north".to_owned(),
            DVec3::new(-h - wt, h, lo),
            DVec3::new(h + wt, h + wt, sh),
            sky,
        ),
    ]);

    for (id, min, max, mat) in hull {
        let mut block = Block::from_aabb(id.clone(), min, max, mat)?;
        if id.starts_with("starter_floor") {
            for face in &mut block.faces {
                face.lightmap_scale = FLOOR_LIGHTMAP_SCALE;
            }
        }
        block.name = Some(id);
        map.blocks.push(block);
    }

    push_atmosphere_and_params(&mut map, atmo, sh);
    push_bases_and_resources(&mut map, &shell.layout);

    Ok(map)
}

fn push_atmosphere_and_params(map: &mut Map, atmo: &AtmosphereConfig, sky_top_z: f64) {
    let below_sky = |dz: f64| format!("0 0 {}", (sky_top_z - dz).round());
    map.entities.push(
        Entity::point("starter_sun", "light_environment")
            .with_name("starter_sun")
            .with_property("origin", below_sky(640.0))
            .with_property("angles", &atmo.sun_angles)
            .with_property("pitch", &atmo.sun_pitch)
            .with_property("_light", &atmo.sun_light)
            .with_property("_ambient", &atmo.sun_ambient)
            .with_property("SunSpreadAngle", "2.0"),
    );
    map.entities.push(
        Entity::point("starter_fog", "env_fog_controller")
            .with_name("starter_fog")
            .with_property("origin", below_sky(704.0))
            .with_property("fogenable", &atmo.fog_enable)
            .with_property("spawnflags", &atmo.fog_spawnflags)
            .with_property("farz", atmo.fog_farz.max(MIN_SAFE_FOG_FARZ).to_string())
            .with_property("fogstart", atmo.fog_start.to_string())
            .with_property("fogend", atmo.fog_end.to_string())
            .with_property("fogmaxdensity", &atmo.fog_max_density)
            .with_property("fogcolor", &atmo.fog_color),
    );
    map.entities.push(
        Entity::point("starter_params", "emp_info_params")
            .with_name("starter_params")
            .with_property("origin", below_sky(768.0))
            .with_property("AllowedTeams", "0")
            .with_property("Skin", "0")
            .with_property("AutoResearch", "0")
            .with_property("ImpReinf", "250")
            .with_property("NFReinf", "250")
            .with_property("ImpRes", "500")
            .with_property("NFRes", "500"),
    );
    // `emp_info_map_overview` is the player join/spectator overview camera (origin + angles; no `scale`).
    map.entities.push(
        Entity::point("starter_overview", "emp_info_map_overview")
            .with_name("starter_overview")
            .with_property("origin", below_sky(512.0))
            .with_property("angles", "90 0 0"),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starter_map_meets_required_entity_counts_and_fog_rules() {
        let cfg = load_starter_config().expect("starter.toml");
        let map = create_empires_starter_map().expect("starter map");
        assert_eq!(map.blocks.len(), 6);

        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        counts.insert("worldspawn".to_owned(), 1);
        for ent in &map.entities {
            *counts.entry(ent.classname.clone()).or_insert(0) += 1;
        }
        for (class, required) in &cfg.required_entity_counts {
            let actual = counts.get(class).copied().unwrap_or(0);
            assert!(
                actual >= *required,
                "starter map missing `{class}`: expected >= {required}, got {actual}"
            );
        }

        let fog = map
            .entities
            .iter()
            .find(|e| e.classname == "env_fog_controller")
            .expect("env_fog_controller");
        assert_eq!(
            fog.properties.get("fogenable").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            fog.properties.get("spawnflags").map(String::as_str),
            Some("1")
        );
        let farz: u32 = fog
            .properties
            .get("farz")
            .expect("farz")
            .parse()
            .expect("farz int");
        assert!(farz >= MIN_SAFE_FOG_FARZ);

        // Verify authentic Empires 2.39 FGD keyvalues (no fabricated legacy keys).
        let params = map
            .entities
            .iter()
            .find(|e| e.classname == "emp_info_params")
            .expect("emp_info_params");
        assert_eq!(
            params.properties.get("ImpReinf").map(String::as_str),
            Some("250")
        );
        assert_eq!(
            params.properties.get("NFRes").map(String::as_str),
            Some("500")
        );
        assert!(!params.properties.contains_key("num_tickets_imp"));
        assert!(!params.properties.contains_key("map_type"));

        let ov = map
            .entities
            .iter()
            .find(|e| e.classname == "emp_info_map_overview")
            .expect("emp_info_map_overview");
        assert!(ov.properties.contains_key("angles"));
        assert!(!ov.properties.contains_key("scale"));

        // Players spawn at the finished barracks; the official maps have no extra spawn points.
        for class in ["emp_building_imp_barracks", "emp_building_nf_barracks"] {
            let mut all = map.entities.iter().filter(|e| e.classname == class);
            let barracks = all.next().expect(class);
            assert!(all.next().is_none());
            assert_eq!(barracks.properties["startBuilt"], "1");
        }
        assert!(
            !map.entities
                .iter()
                .any(|e| e.classname.starts_with("emp_info_player"))
        );

        let be_ref = map
            .entities
            .iter()
            .find(|e| e.classname == "emp_building_imp_refinery")
            .expect("emp_building_imp_refinery");
        assert_eq!(
            be_ref.properties.get("target").map(String::as_str),
            Some("tg_be_resource_01")
        );
        assert_eq!(
            be_ref.properties.get("startBuilt").map(String::as_str),
            Some("1")
        );
        let be_node = map
            .entities
            .iter()
            .find(|e| e.id == "tg_be_resource_01")
            .expect("tg_be_resource_01");
        assert_eq!(be_node.connections.len(), 2);
    }

    #[test]
    fn banned_models_config_catches_known_bad_models() {
        let banned = BannedModelsConfig::load_default().expect("banned_models.toml");
        assert!(
            banned
                .check_static_prop("models/props_foliage/lighttree04a.mdl", 0)
                .is_some()
        );
        assert!(
            banned
                .check_static_prop("models/props_wasteland/rockcliff_cluster01a.mdl", 0)
                .is_some()
        );
        assert!(
            banned
                .check_static_prop("models/props_wasteland/rockcliff_cluster01a.mdl", 1)
                .is_none()
        );
    }
}
