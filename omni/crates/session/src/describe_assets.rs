//! `describe` for files and effects: search models, materials, sounds, soundscapes and particle
//! effects of the game and of the project by words, or look one of them up.

use std::collections::BTreeMap;

use crate::asset_global::global_asset_catalog;
use crate::assets::AssetCatalog;
use crate::command_hints::closest_names;
use crate::describe::{DescribeKind, DescribeResult};
use crate::error::SessionError;

const MAX_HITS: usize = 40;
const MAX_FOLDERS: usize = 60;

pub(crate) fn describe_asset(
    kind: DescribeKind,
    name: &str,
) -> Result<DescribeResult, SessionError> {
    let catalog = global_asset_catalog();
    let all = all_names(catalog, kind);
    let result = |name: &str, summary: String, topics: Vec<String>| DescribeResult {
        kind: kind.as_str().to_owned(),
        name: name.to_owned(),
        summary,
        topics,
        ..DescribeResult::default()
    };
    if name.is_empty() || name.eq_ignore_ascii_case("all") {
        let folders = folders(&all);
        return Ok(result(
            "all",
            format!(
                "{} in total, by folder. Search with words, e.g. \"wood crate\".",
                all.len()
            ),
            folders,
        ));
    }

    let query = name.replace('\\', "/").to_ascii_lowercase();
    if let Some(found) = all
        .iter()
        .find(|n| n.to_ascii_lowercase() == query || short(n).to_ascii_lowercase() == query)
    {
        return Ok(result(found, details(catalog, kind, found), Vec::new()));
    }
    let words: Vec<&str> = query.split_whitespace().collect();
    let mut hits: Vec<&String> = all
        .iter()
        .filter(|n| {
            let lower = n.to_ascii_lowercase();
            words.iter().all(|w| lower.contains(w))
        })
        .collect();
    let total = hits.len();
    // Names whose last part has all the words come first, short ones before long ones.
    let in_file_name = |n: &str| {
        let file = n.rsplit('/').next().unwrap_or(n).to_ascii_lowercase();
        words.iter().all(|w| file.contains(w))
    };
    hits.sort_by_cached_key(|n| (!in_file_name(n), n.len(), (*n).clone()));
    if total > 0 {
        let hits = hits.into_iter().take(MAX_HITS).cloned().collect();
        let more = if total > MAX_HITS {
            format!("; {MAX_HITS} shown, add a word")
        } else {
            String::new()
        };
        return Ok(result(name, format!("{total} match{more}."), hits));
    }
    let near = closest_names(&query, all.iter().map(String::as_str), 10);
    if near.is_empty() {
        return Err(SessionError::UnknownTopic {
            kind: kind.as_str().to_owned(),
            name: name.to_owned(),
        });
    }
    Ok(result(
        name,
        "No match; closest names in `topics`.".to_owned(),
        near,
    ))
}

/// Name without what the tools add by themselves.
fn short(name: &str) -> &str {
    let name = name.strip_prefix("models/").unwrap_or(name);
    name.strip_suffix(".mdl").unwrap_or(name)
}

fn all_names(catalog: &AssetCatalog, kind: DescribeKind) -> Vec<String> {
    const ALL: usize = usize::MAX;
    let mut names: Vec<String> = match kind {
        DescribeKind::Model => match catalog.models.read() {
            Ok(guard) if guard.is_some() => guard
                .as_ref()
                .map(|lib| lib.all_models().to_vec())
                .unwrap_or_default(),
            _ => catalog
                .list_props("", crate::PropCategory::All, true, ALL)
                .into_iter()
                .map(|p| p.model)
                .collect(),
        },
        DescribeKind::Sound => catalog
            .search_sounds("", None, ALL)
            .into_iter()
            .map(|s| s.path)
            .collect(),
        DescribeKind::Soundscape => catalog
            .search_soundscapes("", ALL)
            .into_iter()
            .map(|s| s.name)
            .collect(),
        DescribeKind::Particle => catalog
            .search_particles("", ALL)
            .into_iter()
            .map(|p| p.name)
            .collect(),
        _ => catalog.search_materials("", ALL),
    };
    names.sort_unstable();
    names.dedup();
    names
}

/// Folders with the number of files in them; names without folders stay as they are.
fn folders(names: &[String]) -> Vec<String> {
    let mut count: BTreeMap<String, usize> = BTreeMap::new();
    for name in names {
        let parts: Vec<&str> = name.split('/').collect();
        let depth = parts.len().saturating_sub(1).min(2);
        let key = if depth == 0 {
            name.clone()
        } else {
            format!("{}/", parts[..depth].join("/"))
        };
        *count.entry(key).or_default() += 1;
    }
    let mut sorted: Vec<(String, usize)> = count.into_iter().collect();
    sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let more = sorted.len().saturating_sub(MAX_FOLDERS);
    let mut out: Vec<String> = sorted
        .into_iter()
        .take(MAX_FOLDERS)
        .map(|(name, n)| if n > 1 { format!("{name} {n}") } else { name })
        .collect();
    if more > 0 {
        out.push(format!("... and {more} more"));
    }
    out
}

fn details(catalog: &AssetCatalog, kind: DescribeKind, name: &str) -> String {
    match kind {
        DescribeKind::Model => {
            let Some(info) = catalog.inspect_model(name) else {
                return "Model (its file cannot be read here).".to_owned();
            };
            let size = |axis: usize| (info.hull_max[axis] - info.hull_min[axis]).round();
            let how = match info.check_static_prop_rules(0) {
                None => "works as prop_static".to_owned(),
                Some(_) if !info.is_static_prop => {
                    "not a static model: use prop_dynamic or prop_physics".to_owned()
                }
                Some(why) => format!("not as prop_static with skin 0: {why}"),
            };
            let solid = if catalog.load_model_phy(name).is_some() {
                "solid"
            } else {
                "no collision"
            };
            format!(
                "Size {}x{}x{} HU, lowest point {} HU from the origin, {} skin(s), {solid}, {how}.",
                size(0),
                size(1),
                size(2),
                info.hull_min[2].round(),
                info.skin_count.max(1)
            )
        }
        DescribeKind::Soundscape => catalog
            .search_soundscapes(name, usize::MAX)
            .into_iter()
            .find(|s| s.name.eq_ignore_ascii_case(name))
            .map(|s| {
                let wave = s
                    .sample_wave
                    .map(|w| format!(", plays {w}"))
                    .unwrap_or_default();
                format!("Defined in {}{wave}.", s.source_file)
            })
            .unwrap_or_default(),
        DescribeKind::Particle => catalog
            .search_particles(name, usize::MAX)
            .into_iter()
            .find(|p| p.name.eq_ignore_ascii_case(name))
            .map(|p| {
                format!(
                    "Effect in {}; use info_particle_system with effect_name.",
                    p.pcf_file
                )
            })
            .unwrap_or_default(),
        _ => "Exists. ambient_generic plays it: message = this path.".to_owned(),
    }
}
