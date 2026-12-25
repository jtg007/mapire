//! Finds overlays that no brush or terrain face carries: Source silently drops them.

use std::collections::BTreeSet;

use omni_map::{Map, overlay_side_ids};

use crate::model::{CheckCategory, CheckFinding, Severity};

/// Reports every `info_overlay` whose `sides` match no face of the map.
pub fn check_overlay_surfaces(map: &Map, findings: &mut Vec<CheckFinding>) {
    let overlays: Vec<_> = map
        .entities
        .iter()
        .filter(|e| e.classname.trim().eq_ignore_ascii_case("info_overlay"))
        .collect();
    if overlays.is_empty() {
        return;
    }
    let known: BTreeSet<u64> = map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| &e.blocks))
        .flat_map(|b| b.faces.iter().filter_map(|f| f.vmf_side_id))
        .collect();
    let lost: Vec<String> = overlays
        .into_iter()
        .filter(|e| !overlay_side_ids(e).iter().any(|id| known.contains(id)))
        .map(|e| e.id.clone())
        .collect();
    if lost.is_empty() {
        return;
    }
    findings.push(CheckFinding {
        code: "overlay_without_surface".to_owned(),
        category: CheckCategory::PropsAndModels,
        severity: Severity::Warning,
        message_en: format!(
            "{} overlay(s) stick to no surface and will be invisible in game. Select one and press \"Attach to surface\", or delete it.",
            lost.len()
        ),
        message_de: format!(
            "{} Overlay(s) haften auf keiner Fläche und sind im Spiel unsichtbar. Auswählen und „An Fläche heften“ drücken oder löschen.",
            lost.len()
        ),
        target_ids: lost,
        fix: None,
    });
}
