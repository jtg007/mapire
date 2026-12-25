//! Auto-generated VRAD `.rad` file enabling alpha-tested foliage shadows (`-textureshadows`).
//!
//! Source VRAD's `ReadLightFile` rejects `//` comments (`unknown light specifier type`), so
//! emitted files contain bare `forcetextureshadow <models-relative-path>` lines only.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use omni_map::{Map, SCALE_SOURCE_MODEL_KEY};

use crate::bsp_autopak_scan::atomic_write_bytes;
use crate::mdl::is_foliage_model;
use crate::vpk::AssetError;

pub const FOLIAGE_RAD_FILENAME: &str = "omni_foliage.rad";

/// Curated audited Empires 1:16 alpine/forest 3D-skybox tree models (excludes banned models).
const AUDITED_DEFAULT_FOLIAGE_MODELS: &[&str] = &[
    "custom/rappe/props_foliage/trees/rappe_fir01_skybox.mdl",
    "custom/rappe/props_foliage/trees/rappe_fir01_skybox_cheap.mdl",
    "custom/rappe/props_foliage/trees/rappe_fir02_skybox_cheap.mdl",
    "custom/rappe/props_foliage/trees/rappe_fir03_skybox.mdl",
    "custom/rappe/props_foliage/trees/rappe_fir03_skybox_cheap.mdl",
    "custom/rappe/props_foliage/trees/rappe_pine01_skybox.mdl",
    "custom/rappe/props_foliage/trees/rappe_pine01_skybox_cheap.mdl",
    "custom/rappe/props_foliage/trees/rappe_pine02_skybox.mdl",
    "custom/rappe/props_foliage/trees/rappe_pine02_skybox_cheap.mdl",
    "props_foliage/tree_deciduous_01a.mdl",
    "props_foliage/tree_deciduous_02a.mdl",
    "props_foliage/tree_pine04.mdl",
    "props_foliage/tree_pine05.mdl",
    "props_foliage/tree_pine06.mdl",
    "props_foliage/tree_pine_cluster_01.mdl",
];

/// Collect all foliage `prop_static` models on `map` plus audited Empires defaults, normalized to
/// `models/`-relative POSIX paths, sorted and deduplicated case-insensitively.
pub fn collect_foliage_rad_models(map: &Map) -> Vec<String> {
    let mut by_lower: BTreeMap<String, String> = BTreeMap::new();
    for &default_rel in AUDITED_DEFAULT_FOLIAGE_MODELS {
        let lower = default_rel.to_ascii_lowercase();
        by_lower
            .entry(lower)
            .or_insert_with(|| default_rel.to_owned());
    }

    for ent in &map.entities {
        if !ent.classname.eq_ignore_ascii_case("prop_static") {
            continue;
        }
        let Some(raw_model) = ent
            .properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("model"))
            .map(|(_, v)| v.as_str())
        else {
            continue;
        };
        let source_model = ent
            .properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(SCALE_SOURCE_MODEL_KEY))
            .map(|(_, v)| v.as_str());
        if !is_foliage_model(raw_model) && !source_model.is_some_and(is_foliage_model) {
            continue;
        }
        if let Some(rel) = normalize_rad_model_path(raw_model) {
            let key = rel.to_ascii_lowercase();
            by_lower.entry(key).or_insert(rel);
        }
    }

    by_lower.into_values().collect()
}

/// Build deterministic UTF-8 `.rad` content with bare `forcetextureshadow` lines (zero `//` comments).
pub fn build_foliage_rad_text(map: &Map) -> String {
    let mut out = String::new();
    for rel in collect_foliage_rad_models(map) {
        out.push_str("forcetextureshadow ");
        out.push_str(&rel);
        out.push('\n');
    }
    out
}

/// Atomically write `<output_root>/omni_foliage.rad` and return `(path, model_count)`.
pub fn write_foliage_rad(output_root: &Path, map: &Map) -> Result<(PathBuf, usize), AssetError> {
    let models = collect_foliage_rad_models(map);
    let mut text = String::new();
    for rel in &models {
        text.push_str("forcetextureshadow ");
        text.push_str(rel);
        text.push('\n');
    }
    fs::create_dir_all(output_root)?;
    let target = output_root.join(FOLIAGE_RAD_FILENAME);
    atomic_write_bytes(&target, text.as_bytes())?;
    Ok((target, models.len()))
}

fn normalize_rad_model_path(raw: &str) -> Option<String> {
    let cleaned = raw
        .trim()
        .replace('\\', "/")
        .trim_start_matches("./")
        .trim_start_matches('/')
        .to_owned();
    let lower = cleaned.to_ascii_lowercase();
    let rel = if lower.starts_with("models/") {
        cleaned["models/".len()..].to_owned()
    } else {
        cleaned
    };
    if rel.is_empty() || rel.contains("..") || !rel.to_ascii_lowercase().ends_with(".mdl") {
        return None;
    }
    Some(rel)
}

#[cfg(test)]
mod tests {
    use omni_map::Entity;

    use super::*;

    #[test]
    fn includes_scaled_foliage_prop_via_scale_source_model_key() {
        let mut map = Map::new();
        let mut ent = Entity::point("scaled_fir", "prop_static");
        ent.properties.insert(
            "model".to_owned(),
            "models/mapire_scaled/sp_rappe_fir01_skybox_s135_0123456789.mdl".to_owned(),
        );
        ent.properties.insert(
            SCALE_SOURCE_MODEL_KEY.to_owned(),
            "models/custom/rappe/props_foliage/trees/rappe_fir01_skybox.mdl".to_owned(),
        );
        map.entities.push(ent);

        let models = collect_foliage_rad_models(&map);
        assert!(
            models.contains(&"mapire_scaled/sp_rappe_fir01_skybox_s135_0123456789.mdl".to_owned()),
            "scaled foliage prop missing from omni_foliage.rad: {models:?}"
        );
    }
}
