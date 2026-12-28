//! Post-compile BSP budget, VVIS visibility PVS, and Empires runtime edict telemetry (Paket 3.3).
//!
//! Mirrors `source/compiler/telemetry.py` and `source/bsp_budget.py` in pure Rust:
//! - Parses VBSP/VVIS logs for `portalclusters`, `numportals`, `Average clusters visible`,
//!   computed `avg_pvs_visible_pct`, VVIS mode (`Full` / `Fast` / `Skipped`), and elapsed seconds.
//! - Parses compiled BSP Lump 0 (`LUMP_ENTITIES`) to compute networked server edict consumption
//!   against Source's 2,048 ceiling (`>= 1,200` free edicts recommended for 40–64p Empires matches).
//! - Combines with [`BspBudgetReport`] (`analyze_bsp_budget`) for complete post-compile QA.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::bsp_pak::{BspBudgetReport, LUMP_ENTITIES, analyze_bsp_budget, parse_bsp_header};
use crate::compiler::NativeCompileProfile;
use crate::vpk::AssetError;

pub const SOURCE_MAX_EDICTS: usize = 2_048;
pub const EMPIRES_MIN_FREE_EDICTS_RECOMMENDED: usize = 1_200;
pub const HIGH_PVS_VISIBLE_WARNING_PCT: f64 = 55.0;
pub const HIGH_LUMP_USAGE_WARNING_SHARE: f64 = 0.80;
pub const HIGH_LIGHTMAP_PASS_WARNING_MB: f64 = 32.0;

/// Source 2013 / Empires entity classes stripped during compile or never occupying a networked
/// runtime server edict slot (`worldspawn` itself occupies edict 0).
pub const NON_EDICT_ENTITY_CLASSES: &[&str] = &[
    "func_detail",
    "func_viscluster",
    "func_occluder",
    "func_areaportal",
    "func_areaportalwindow",
    "prop_static",
    "info_lighting",
    "info_overlay",
    "info_overlay_accessor",
    "infodecal",
    "env_cubemap",
    "light",
    "light_environment",
    "light_spot",
    "light_projected",
    "light_directional",
    "info_null",
    "info_no_dynamic_shadow",
    "info_node",
    "info_node_air",
    "info_node_hint",
    "info_node_air_hint",
    "info_node_climb",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VvisMode {
    Full,
    Fast,
    Skipped,
    #[default]
    Unknown,
}

impl VvisMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Full => "Full",
            Self::Fast => "-fast",
            Self::Skipped => "Skipped",
            Self::Unknown => "Unknown",
        }
    }
}

/// Visibility flow metrics parsed from VBSP/VVIS compiler logs.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VvisTelemetry {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub portalclusters: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numportals: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_clusters_visible: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_pvs_visible_pct: Option<f64>,
    pub vvis_mode: VvisMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vvis_elapsed_seconds: Option<f64>,
    pub vvis_ran: bool,
}

/// Networked runtime server edict usage analyzed from a compiled BSP's Lump 0 entity text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdictBudgetReport {
    pub max_edicts: usize,
    pub used_edicts: usize,
    pub free_edicts: usize,
    pub used_pct: f64,
    pub total_bsp_entities: usize,
    pub non_edict_entities: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_edict_classes: Vec<(String, usize)>,
}

/// Complete post-compile BSP budget + VVIS PVS + Empires runtime edict report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompileTelemetryReport {
    pub vvis: VvisTelemetry,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edicts: Option<EdictBudgetReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bsp_budget: Option<BspBudgetReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    pub headline: String,
}

/// Parses raw Source BSP Lump 0 entity blocks into lists of `(key, value)` pairs.
pub fn parse_bsp_entities_from_bytes(
    bsp_bytes: &[u8],
) -> Result<Vec<Vec<(String, String)>>, AssetError> {
    let (_version, lumps) = parse_bsp_header(bsp_bytes)?;
    let ent = lumps[LUMP_ENTITIES];
    let slice = &bsp_bytes[ent.offset as usize..(ent.offset + ent.length) as usize];
    let text = String::from_utf8_lossy(slice);
    Ok(parse_entity_lump_text(&text))
}

/// Parses raw Source entity lump text (`{ "classname" "worldspawn" ... }`) into key/value lists.
pub fn parse_entity_lump_text(text: &str) -> Vec<Vec<(String, String)>> {
    let mut entities = Vec::new();
    let mut in_block = false;
    let mut current: Vec<(String, String)> = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if b == 0 {
            break;
        }
        if !in_block {
            if b == b'{' {
                in_block = true;
                current.clear();
            }
            i += 1;
            continue;
        }
        if b == b'}' {
            in_block = false;
            if !current.is_empty() {
                entities.push(std::mem::take(&mut current));
            }
            i += 1;
            continue;
        }
        if b == b'"'
            && let Some((key, next_i)) = read_quoted_string(text, i)
        {
            let mut j = next_i;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len()
                && bytes[j] == b'"'
                && let Some((val, end_i)) = read_quoted_string(text, j)
            {
                current.push((key, val));
                i = end_i;
                continue;
            }
            i = next_i;
            continue;
        }
        i += 1;
    }
    entities
}

fn read_quoted_string(text: &str, start_quote: usize) -> Option<(String, usize)> {
    let tail = &text[start_quote + 1..];
    let rel_end = tail.find('"')?;
    Some((tail[..rel_end].to_owned(), start_quote + 1 + rel_end + 1))
}

/// Computes Empires runtime networked edict budget from parsed BSP Lump 0 entities.
pub fn analyze_bsp_edict_budget_bytes(bsp_bytes: &[u8]) -> Result<EdictBudgetReport, AssetError> {
    let entities = parse_bsp_entities_from_bytes(bsp_bytes)?;
    Ok(analyze_entity_list_edict_budget(&entities))
}

pub fn analyze_entity_list_edict_budget(entities: &[Vec<(String, String)>]) -> EdictBudgetReport {
    let total_bsp_entities = entities.len();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut non_edict_entities = 0usize;

    let value = |ent: &[(String, String)], key: &str| {
        let mut pairs = ent.iter();
        let found = pairs.find(|(k, _)| k.eq_ignore_ascii_case(key));
        found
            .map(|(_, v)| v.trim().to_ascii_lowercase())
            .filter(|v| !v.is_empty())
    };
    // The game takes the parts of a `point_template` off the map, unless flag 1 is set.
    let is_template = |ent: &&Vec<(String, String)>| {
        let flags = value(ent, "spawnflags").and_then(|v| v.parse::<u32>().ok());
        value(ent, "classname").is_some_and(|c| c == "point_template")
            && flags.unwrap_or(0) & 1 == 0
    };
    let in_templates: BTreeSet<String> = entities
        .iter()
        .filter(is_template)
        .flatten()
        .filter(|(k, _)| {
            let key = k.to_ascii_lowercase();
            key.strip_prefix("template")
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        })
        .map(|(_, v)| v.trim().to_ascii_lowercase())
        .collect();

    for ent in entities {
        let Some(cls) = value(ent, "classname") else {
            continue;
        };
        let is_waiting = value(ent, "targetname").is_some_and(|n| in_templates.contains(&n));
        if is_waiting || NON_EDICT_ENTITY_CLASSES.contains(&cls.as_str()) {
            non_edict_entities += 1;
        } else {
            *counts.entry(cls).or_insert(0) += 1;
        }
    }

    let used_edicts: usize = counts.values().sum();
    let free_edicts = SOURCE_MAX_EDICTS.saturating_sub(used_edicts);
    let used_pct = ((100.0 * used_edicts as f64 / SOURCE_MAX_EDICTS as f64) * 10.0).round() / 10.0;
    let mut top: Vec<(String, usize)> = counts.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top.truncate(5);

    EdictBudgetReport {
        max_edicts: SOURCE_MAX_EDICTS,
        used_edicts,
        free_edicts,
        used_pct,
        total_bsp_entities,
        non_edict_entities,
        top_edict_classes: top,
    }
}

/// Parses VVIS visibility telemetry (`portalclusters`, `numportals`, `Average clusters visible`,
/// VVIS mode, and elapsed seconds) from combined compiler output.
pub fn parse_vvis_telemetry(log: &str, profile: NativeCompileProfile) -> VvisTelemetry {
    let vvis_section = extract_stage_section(log, "vvis");
    let scan_text = vvis_section.unwrap_or(log);

    let portalclusters = find_last_leading_usize(scan_text, "portalclusters")
        .or_else(|| find_last_leading_usize(log, "portalclusters"));
    let numportals = find_last_leading_usize(scan_text, "numportals")
        .or_else(|| find_last_leading_usize(log, "numportals"));

    let (avg_clusters_visible, raw_pct) = find_last_avg_clusters_visible(scan_text)
        .or_else(|| find_last_avg_clusters_visible(log))
        .unwrap_or((None, None));
    let avg_pvs_visible_pct = match (avg_clusters_visible, portalclusters) {
        (Some(avg), Some(pc)) if pc > 0 => Some(((100.0 * avg / pc as f64) * 10.0).round() / 10.0),
        _ => raw_pct.map(|p| (p * 10.0).round() / 10.0),
    };

    let vvis_elapsed_seconds = vvis_section.and_then(find_last_elapsed_seconds);
    let saw_vvis = vvis_section.is_some()
        || portalclusters.is_some()
        || numportals.is_some()
        || avg_clusters_visible.is_some();

    let low = scan_text.to_ascii_lowercase();
    let fast_in_log =
        low.contains("fastvis = true") || low.contains("fastvis=true") || low.contains("fast vis");

    let vvis_mode = if !saw_vvis {
        VvisMode::Skipped
    } else if profile.uses_fast_vvis() || fast_in_log {
        VvisMode::Fast
    } else {
        VvisMode::Full
    };

    VvisTelemetry {
        portalclusters,
        numportals,
        avg_clusters_visible,
        avg_pvs_visible_pct,
        vvis_mode,
        vvis_elapsed_seconds,
        vvis_ran: saw_vvis,
    }
}

/// Builds a complete post-compile BSP budget + VVIS PVS + Empires runtime edict telemetry report.
pub fn build_compile_telemetry(
    log: &str,
    bsp_path: Option<&Path>,
    profile: NativeCompileProfile,
) -> CompileTelemetryReport {
    let vvis = parse_vvis_telemetry(log, profile);
    let (bsp_budget, edicts) = match bsp_path.and_then(|p| fs::read(p).ok()) {
        Some(bytes) => (
            analyze_bsp_budget(&bytes).ok(),
            analyze_bsp_edict_budget_bytes(&bytes).ok(),
        ),
        None => (None, None),
    };

    let mut warnings = Vec::new();
    if vvis.vvis_mode == VvisMode::Fast {
        warnings.push(
            "VVIS ran in -fast mode (draft visibility): run Final LDR+HDR before shipping."
                .to_owned(),
        );
    }
    if let Some(pct) = vvis.avg_pvs_visible_pct
        && pct > HIGH_PVS_VISIBLE_WARNING_PCT
    {
        warnings.push(format!(
            "High Average PVS Visible ({pct:.1}% > {HIGH_PVS_VISIBLE_WARNING_PCT:.0}%): check VIS blockers / open sightlines."
        ));
    }
    if let Some(ed) = &edicts
        && ed.free_edicts < EMPIRES_MIN_FREE_EDICTS_RECOMMENDED
    {
        warnings.push(format!(
            "Low Empires edict headroom: {}/{} used ({} free < {} recommended for 64p matches).",
            ed.used_edicts, ed.max_edicts, ed.free_edicts, EMPIRES_MIN_FREE_EDICTS_RECOMMENDED
        ));
    }
    if let Some(budget) = &bsp_budget {
        for u in &budget.usages {
            if u.used > u.limit {
                warnings.push(format!(
                    "BSP lump `{}` exceeds Source limit: {}/{}",
                    u.name, u.used, u.limit
                ));
            } else if u.share > HIGH_LUMP_USAGE_WARNING_SHARE {
                warnings.push(format!(
                    "BSP lump `{}` is high: {}/{} ({:.0}%)",
                    u.name,
                    u.used,
                    u.limit,
                    u.share * 100.0
                ));
            }
        }
        let pass_mb = budget.lightmap_max_pass_mb();
        if pass_mb > HIGH_LIGHTMAP_PASS_WARNING_MB {
            warnings.push(format!(
                "Heavy lightmaps: {:.1} MB/pass ({:.1} MB LDR+HDR, ~{} pages) — consider AAA Balanced or 64p Performance lightmap preset to protect FPS & FastDL size.",
                pass_mb,
                budget.lightmap_total_mb(),
                budget.estimated_lightmap_pages(),
            ));
        }
    }

    let headline = format_telemetry_headline(&vvis, edicts.as_ref(), bsp_budget.as_ref());
    CompileTelemetryReport {
        vvis,
        edicts,
        bsp_budget,
        warnings,
        headline,
    }
}

fn format_telemetry_headline(
    vvis: &VvisTelemetry,
    edicts: Option<&EdictBudgetReport>,
    budget: Option<&BspBudgetReport>,
) -> String {
    let mut parts = Vec::new();
    if vvis.vvis_ran {
        let pvs = vvis
            .avg_pvs_visible_pct
            .map(|p| format!(" PVS {p:.1}%"))
            .unwrap_or_default();
        let cl = vvis
            .portalclusters
            .map(|c| format!(" {c} clusters"))
            .unwrap_or_default();
        parts.push(format!("VVIS {}{cl}{pvs}", vvis.vvis_mode.label()));
    } else {
        parts.push(format!("VVIS {}", vvis.vvis_mode.label()));
    }
    if let Some(ed) = edicts {
        parts.push(format!(
            "Edicts {}/{} ({} free)",
            ed.used_edicts, ed.max_edicts, ed.free_edicts
        ));
    }
    if let Some(b) = budget {
        if b.lightmap_ldr_bytes + b.lightmap_hdr_bytes > 0 {
            parts.push(format!(
                "LM {:.1} MB (~{}p)",
                b.lightmap_total_mb(),
                b.estimated_lightmap_pages()
            ));
        }
        if let Some(peak) = b.usages.iter().max_by(|x, y| x.share.total_cmp(&y.share)) {
            parts.push(format!(
                "Peak {} {}/{} ({:.0}%)",
                peak.name,
                peak.used,
                peak.limit,
                peak.share * 100.0
            ));
        }
    }
    parts.join(" · ")
}

fn extract_stage_section<'a>(log: &'a str, stage: &str) -> Option<&'a str> {
    let marker_eq = format!("=== {stage} ===");
    let marker_dash = format!("--- {stage} ---");
    let low = log.to_ascii_lowercase();
    let start_pos = low
        .find(&marker_eq)
        .map(|i| i + marker_eq.len())
        .or_else(|| low.find(&marker_dash).map(|i| i + marker_dash.len()))?;
    let rest = &log[start_pos..];
    let rest_low = &low[start_pos..];
    let end_rel = rest_low
        .find("\n=== ")
        .or_else(|| rest_low.find("\n--- "))
        .unwrap_or(rest.len());
    Some(&rest[..end_rel])
}

fn find_last_leading_usize(text: &str, keyword: &str) -> Option<usize> {
    let kw_low = keyword.to_ascii_lowercase();
    let mut found = None;
    for line in text.lines() {
        let low = line.to_ascii_lowercase();
        if let Some(idx) = low.find(&kw_low) {
            let prefix = line[..idx].trim_end();
            if let Some(tok) = prefix.split_whitespace().last()
                && let Ok(val) = tok.parse::<usize>()
            {
                found = Some(val);
            }
        }
    }
    found
}

fn find_last_avg_clusters_visible(text: &str) -> Option<(Option<f64>, Option<f64>)> {
    let mut found = None;
    for line in text.lines() {
        let low = line.to_ascii_lowercase();
        let marker = if low.contains("average clusters visible:") {
            "average clusters visible:"
        } else if low.contains("ave clusters visible:") {
            "ave clusters visible:"
        } else {
            continue;
        };
        let Some(pos) = low.find(marker) else {
            continue;
        };
        let after = line[pos + marker.len()..].trim();
        let avg = after
            .split_whitespace()
            .next()
            .and_then(|t| t.parse::<f64>().ok())
            .filter(|v| v.is_finite());
        let pct = after
            .find('(')
            .and_then(|s| {
                let tail = &after[s + 1..];
                let e = tail.find('%')?;
                tail[..e].trim().parse::<f64>().ok()
            })
            .filter(|v| v.is_finite());
        if avg.is_some() || pct.is_some() {
            found = Some((avg, pct));
        }
    }
    found
}

fn find_last_elapsed_seconds(text: &str) -> Option<f64> {
    let mut found = None;
    for line in text.lines() {
        let low = line.to_ascii_lowercase();
        let Some(pos) = low.find("elapsed") else {
            continue;
        };
        let tokens: Vec<&str> = line[..pos]
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|t| !t.is_empty())
            .collect();
        let mut secs = 0.0f64;
        let mut matched = false;
        for w in tokens.windows(2) {
            let Ok(v) = w[0].parse::<f64>() else {
                continue;
            };
            let u = w[1].to_ascii_lowercase();
            if u.starts_with("hour") {
                secs += v * 3600.0;
                matched = true;
            } else if u.starts_with("minute") {
                secs += v * 60.0;
                matched = true;
            } else if u.starts_with("second") {
                secs += v;
                matched = true;
            }
        }
        if matched {
            found = Some(secs);
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_vvis_pvs_elapsed_and_edict_budget() {
        let log = "\
=== vbsp ===
0 seconds elapsed
=== vvis ===
fastvis = true
240 portalclusters
680 numportals
Average clusters visible: 156.0
1 minute, 12 seconds elapsed
=== vrad_ldr ===
2 seconds elapsed
";
        let vvis = parse_vvis_telemetry(log, NativeCompileProfile::Fast);
        assert!(vvis.vvis_ran);
        assert_eq!(vvis.vvis_mode, VvisMode::Fast);
        assert_eq!(vvis.portalclusters, Some(240));
        assert_eq!(vvis.numportals, Some(680));
        assert_eq!(vvis.avg_clusters_visible, Some(156.0));
        assert_eq!(vvis.avg_pvs_visible_pct, Some(65.0));
        assert_eq!(vvis.vvis_elapsed_seconds, Some(72.0));

        let ent_text = "\
{\n\"classname\" \"worldspawn\"\n}\n\
{\n\"classname\" \"prop_static\"\n}\n\
{\n\"classname\" \"light\"\n}\n\
{\n\"classname\" \"emp_info_player_imp\"\n}\n\
{\n\"classname\" \"func_door\"\n}\n\
{\n\"classname\" \"point_template\"\n\"Template01\" \"Ghoul\"\n}\n\
{\n\"classname\" \"generic_actor\"\n\"targetname\" \"ghoul\"\n}\n";
        let ents = parse_entity_lump_text(ent_text);
        let ed = analyze_entity_list_edict_budget(&ents);
        assert_eq!(ed.total_bsp_entities, 7);
        assert_eq!(ed.non_edict_entities, 3);
        assert_eq!(ed.used_edicts, 4);
        assert_eq!(ed.free_edicts, SOURCE_MAX_EDICTS - 4);
    }
}
