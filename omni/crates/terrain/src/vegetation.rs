use crate::ground_props::GroundProps;
use glam::DVec2;
use omni_map::Entity;
use serde::{Deserialize, Serialize};

use crate::heightfield::HeightField;
use crate::noise::SeededRng;
use crate::roads::{RoadSpline, nearest_road_clearance};

/// Audited broken models permanently banned by Hard Source Engine Rules (`AGENTS.md`).
/// Returns `true` if `(model, skin)` violates Empires' audited banned-model rules.
pub fn is_banned_prop_model(model: &str, skin: i32) -> bool {
    omni_map::is_banned_static_prop(model, skin)
}

/// Returns `true` when `model` is foliage requiring `disableselfshadowing=1` and `ignorenormals=1`.
pub fn is_foliage_model(model: &str) -> bool {
    omni_map::is_foliage_model(model)
}

/// Returns strictly monotonic 4-tier Empires static-prop `(fademindist, fademaxdist)` from approximate prop radius.
pub const fn four_tier_fade_distances(radius_hu: f64) -> (u32, u32) {
    omni_map::four_tier_fade_distances(radius_hu)
}

/// Species definition for terrain-snapped deterministic prop scattering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PropSpecies {
    pub model: String,
    pub skin: i32,
    pub is_foliage: bool,
    pub radius_hu: f64,
    pub min_z: f64,
    pub max_z: f64,
    pub max_slope_deg: f64,
    pub weight: f64,
}

impl PropSpecies {
    /// Curated safe Empires 2.39 VPK-verified `$staticprop` alpine tree, bush & rock defaults.
    pub fn default_alpine_species() -> Vec<Self> {
        vec![
            Self {
                model: "models/common/props_foliage/lake/blackcw_tall.mdl".to_owned(),
                skin: 0,
                is_foliage: true,
                radius_hu: 220.0,
                min_z: -4096.0,
                max_z: 4096.0,
                max_slope_deg: 30.0,
                weight: 0.65,
            },
            Self {
                model: "models/common/props_foliage/lake/busha.mdl".to_owned(),
                skin: 0,
                is_foliage: true,
                radius_hu: 80.0,
                min_z: -4096.0,
                max_z: 4096.0,
                max_slope_deg: 34.0,
                weight: 0.25,
            },
            Self {
                model: "models/props_wasteland/rockgranite02a.mdl".to_owned(),
                skin: 0,
                is_foliage: false,
                radius_hu: 140.0,
                min_z: -4096.0,
                max_z: 4096.0,
                max_slope_deg: 42.0,
                weight: 0.10,
            },
        ]
    }
}

/// Configuration for deterministic road-avoiding terrain prop distribution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScatterConfig {
    pub seed: u64,
    pub spacing_hu: f64,
    pub road_margin_hu: f64,
    pub max_props: usize,
    /// Empty: the plants and rocks that belong to the landscape, in natural places.
    pub species: Vec<PropSpecies>,
    /// Only for the landscape's own plants and rocks (empty `species`).
    #[serde(default)]
    pub props: GroundProps,
}

impl Default for ScatterConfig {
    fn default() -> Self {
        Self {
            seed: 2026,
            spacing_hu: 320.0,
            road_margin_hu: 96.0,
            max_props: 256,
            species: PropSpecies::default_alpine_species(),
            props: GroundProps::default(),
        }
    }
}

/// Deterministically scatters terrain-snapped `prop_static` entities across `hf`, avoiding `roads`
/// and steep slopes, rejecting banned models, and enforcing foliage VRAD & 4-tier fade rules.
pub fn scatter_props(
    hf: &HeightField,
    roads: &[RoadSpline],
    cfg: &ScatterConfig,
) -> Result<Vec<Entity>, String> {
    if cfg.species.is_empty() || cfg.max_props == 0 {
        return Ok(Vec::new());
    }
    for sp in &cfg.species {
        if is_banned_prop_model(&sp.model, sp.skin) {
            return Err(format!(
                "banned prop model `{}` (skin {}) rejected by Hard Source Engine Rules",
                sp.model, sp.skin
            ));
        }
    }

    let total_weight: f64 = cfg
        .species
        .iter()
        .map(|s| s.weight.max(0.0))
        .sum::<f64>()
        .max(1e-9);
    let spacing = cfg.spacing_hu.max(64.0);
    let min_dist_sq = (spacing * 0.65) * (spacing * 0.65);
    let road_margin = cfg.road_margin_hu.max(0.0);

    let span = hf.world_max - hf.world_min;
    let cols = ((span.x / spacing).floor() as usize).max(1);
    let rows = ((span.y / spacing).floor() as usize).max(1);

    let mut rng = SeededRng::from_seed(cfg.seed, "omni-terrain-scatter");
    let mut placed_xy: Vec<DVec2> = Vec::new();
    let mut entities: Vec<Entity> = Vec::new();

    'outer: for r in 0..rows {
        for c in 0..cols {
            if entities.len() >= cfg.max_props {
                break 'outer;
            }
            let x = hf.world_min.x + ((c as f64) + rng.next_range(0.15, 0.85)) * spacing;
            let y = hf.world_min.y + ((r as f64) + rng.next_range(0.15, 0.85)) * spacing;
            if x <= hf.world_min.x + 16.0
                || x >= hf.world_max.x - 16.0
                || y <= hf.world_min.y + 16.0
                || y >= hf.world_max.y - 16.0
            {
                continue;
            }
            let pos = DVec2::new(x, y);

            // Avoid roads + safety margin.
            if let Some((dist, half_w)) = nearest_road_clearance(pos, roads)
                && dist < half_w + road_margin
            {
                continue;
            }
            // Enforce Poisson-like minimum separation.
            if placed_xy
                .iter()
                .any(|p| p.distance_squared(pos) < min_dist_sq)
            {
                continue;
            }

            let z = hf.sample_height(x, y);
            let slope_deg = hf.sample_slope_deg(x, y);

            // Deterministic weighted species selection.
            let pick_w = rng.next_range(0.0, total_weight);
            let species = select_species(&cfg.species, pick_w);
            if z < species.min_z || z > species.max_z || slope_deg > species.max_slope_deg {
                continue;
            }

            let yaw_deg = rng.next_range(0.0, 360.0);
            let idx = entities.len();
            let id = prop_entity_id(cfg.seed, idx);
            let foliage = species.is_foliage || is_foliage_model(&species.model);
            let (fade_min, fade_max) = four_tier_fade_distances(species.radius_hu);

            let mut ent = Entity::point(id, "prop_static")
                .with_property("model", &species.model)
                .with_property("origin", format_vec3(x, y, z))
                .with_property("angles", format!("0 {:.2} 0", yaw_deg))
                .with_property("skin", species.skin.to_string())
                .with_property(
                    "solid",
                    if foliage {
                        "0"
                    } else if omni_map::model_lacks_vphysics(&species.model) {
                        "2"
                    } else {
                        "6"
                    },
                )
                .with_property("fademindist", fade_min.to_string())
                .with_property("fademaxdist", fade_max.to_string());

            if omni_map::shadow_outlives_prop(&species.model, fade_max) {
                ent = ent.with_property("disableshadows", "1");
            }
            if foliage {
                // Hard Source Engine Rules: foliage MUST disable self-shadowing & ignore normals.
                ent = ent
                    .with_property("disableselfshadowing", "1")
                    .with_property("ignorenormals", "1");
            }

            placed_xy.push(pos);
            entities.push(ent);
        }
    }

    Ok(entities)
}

fn select_species(species: &[PropSpecies], target: f64) -> &PropSpecies {
    let mut acc = 0.0;
    for sp in species {
        acc += sp.weight.max(0.0);
        if target <= acc {
            return sp;
        }
    }
    species.last().expect("caller checks non-empty species")
}

fn prop_entity_id(seed: u64, idx: usize) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"omni-terrain-prop");
    hasher.update(&seed.to_le_bytes());
    hasher.update(&(idx as u64).to_le_bytes());
    let hex = hasher.finalize().to_hex();
    format!("e-tp{}", &hex.as_str()[..6])
}

fn format_vec3(x: f64, y: f64, z: f64) -> String {
    format!("{} {} {}", fmt_coord(x), fmt_coord(y), fmt_coord(z))
}

fn fmt_coord(v: f64) -> String {
    let clean = if v.abs() < 1e-6 { 0.0 } else { v };
    let s = format!("{clean:.4}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() || trimmed == "-0" {
        "0".to_owned()
    } else {
        trimmed.to_owned()
    }
}
