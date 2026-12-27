//! Ambient soundscapes that ship with the editor, and packing of `scripts/soundscapes_<map>.txt`.
//!
//! Source only knows soundscapes from the game's own manifest plus this one file per map. A name
//! defined in neither stays silent in the game without any visible error.
//! `maps/<map>_level_sounds.txt` replaces single sounds of the game on one map.

use std::collections::{BTreeMap, BTreeSet};

use crate::audio_vfx::SoundscapeEntry;
use crate::audio_vfx_parse::parse_soundscape_str;
use crate::bsp_autopak::AssetCollector;
use crate::bsp_autopak_entities::collect_sound_asset;

const BUILTIN_SOUNDSCAPES: &str = include_str!("../../../games/empires/soundscapes.txt");

/// Soundscapes that ship with the editor and work on every map.
pub fn builtin_soundscapes() -> Vec<SoundscapeEntry> {
    parse_soundscape_str(BUILTIN_SOUNDSCAPES, "Mapire")
}

/// Source text of every builtin block by lowercase name.
fn builtin_blocks() -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let mut open: Option<(String, String)> = None;
    for line in BUILTIN_SOUNDSCAPES.lines() {
        if let Some((_, text)) = open.as_mut() {
            text.push_str(line);
            text.push('\n');
            if line.starts_with('}')
                && let Some((name, text)) = open.take()
            {
                out.insert(name, text);
            }
        } else if line.starts_with('"') {
            let name = line.trim().trim_matches('"').to_ascii_lowercase();
            open = Some((name, format!("{line}\n")));
        }
    }
    out
}

/// Names of all soundscapes the entities of a map ask for, lowercase.
fn used_soundscapes(entities: &[Vec<(String, String)>]) -> BTreeSet<String> {
    let value = |ent: &[(String, String)], key: &str| {
        ent.iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.trim().to_ascii_lowercase())
    };
    entities
        .iter()
        .filter(|e| value(e, "classname").is_some_and(|c| c.starts_with("env_soundscape")))
        .filter_map(|e| value(e, "soundscape"))
        .filter(|name| !name.is_empty())
        .collect()
}

/// Packs the map's own soundscape file with its sounds, plus every builtin block the map uses.
pub(crate) fn scan_soundscapes(
    map_stem: &str,
    entities: &[Vec<(String, String)>],
    collector: &mut AssetCollector,
) {
    let rel = format!("scripts/soundscapes_{map_stem}.txt");
    let own = collector
        .file(&rel, false)
        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
        .unwrap_or_default();
    for value in own.split('"') {
        collect_sound_asset(value, collector);
    }

    let defined: BTreeSet<String> = parse_soundscape_str(&own, &rel)
        .into_iter()
        .map(|s| s.name.to_ascii_lowercase())
        .collect();
    let blocks = builtin_blocks();
    let missing: Vec<&str> = used_soundscapes(entities)
        .iter()
        .filter(|name| !defined.contains(*name))
        .filter_map(|name| blocks.get(name).map(String::as_str))
        .collect();
    if missing.is_empty() {
        return;
    }
    let mut text = own;
    if !text.is_empty() && !text.ends_with('\n') {
        text.push('\n');
    }
    text.push_str(&missing.join("\n"));
    collector.put(&rel, text.into_bytes());
}

/// Packs `maps/<map>_level_sounds.txt` and the sounds it names.
pub(crate) fn scan_level_sounds(map_stem: &str, collector: &mut AssetCollector) {
    let Some(bytes) = collector.file(&format!("maps/{map_stem}_level_sounds.txt"), false) else {
        return;
    };
    for value in String::from_utf8_lossy(&bytes).split('"') {
        collect_sound_asset(value, collector);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_blocks_are_complete_and_named_like_their_entries() {
        let blocks = builtin_blocks();
        let entries = builtin_soundscapes();
        assert_eq!(blocks.len(), entries.len());
        for entry in entries {
            let text = &blocks[&entry.name.to_ascii_lowercase()];
            assert_eq!(text.matches('{').count(), text.matches('}').count());
            assert!(text.contains("playlooping"), "{} has no base", entry.name);
            assert!(text.contains("playrandom"), "{} has no life", entry.name);
            assert!(entry.sample_wave.is_some() && entry.dsp.is_some());
        }
        // Defaults of `apply_atmosphere_finish`; older maps carry them too.
        assert!(blocks.contains_key("emp_alpine_wind"));
        assert!(blocks.contains_key("emp_bunker_interior"));
    }
}
