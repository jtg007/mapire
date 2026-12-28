//! Crates and barriers that stop players in one place and let them walk through in another.

use std::collections::BTreeMap;

use omni_map::Map;

use crate::{CheckCategory, CheckFinding, Severity, SuggestedFix};

pub(crate) fn check_mixed_solidity(map: &Map, findings: &mut Vec<CheckFinding>) {
    // Model name -> how many are solid, and which are not.
    let mut models: BTreeMap<String, (usize, Vec<String>)> = BTreeMap::new();
    for prop in &map.entities {
        if !prop.classname.eq_ignore_ascii_case("prop_static") {
            continue;
        }
        let Some(model) = prop.properties.get("model") else {
            continue;
        };
        let name = model.trim().replace('\\', "/").to_ascii_lowercase();
        let (solid, open) = models.entry(name).or_default();
        if prop.properties.get("solid").map(|v| v.trim()) == Some("0") {
            open.push(prop.id.clone());
        } else {
            *solid += 1;
        }
    }
    models.retain(|_, (solid, open)| *solid > 0 && !open.is_empty());
    if models.is_empty() {
        return;
    }
    let list = models
        .iter()
        .take(4)
        .map(|(name, (solid, open))| {
            let short = name.rsplit('/').next().unwrap_or(name);
            format!("{short} ({} / {})", open.len(), open.len() + solid)
        })
        .collect::<Vec<_>>()
        .join(", ");
    let ids: Vec<String> = models.into_values().flat_map(|(_, open)| open).collect();
    findings.push(CheckFinding {
        code: "prop_solid_only_in_places".to_owned(),
        category: CheckCategory::PropsAndModels,
        severity: Severity::Info,
        message_en: format!(
            "Players can walk and shoot through {} object(s) although the same model is solid elsewhere: {list}. Make them all solid, or it feels like a bug.",
            ids.len()
        ),
        message_de: format!(
            "Durch {} Objekt(e) kann man durchlaufen und durchschießen, obwohl dasselbe Modell woanders fest ist: {list}. Alle fest machen, sonst wirkt es wie ein Fehler.",
            ids.len()
        ),
        target_ids: ids.clone(),
        fix: Some(SuggestedFix::SetEntityProperty {
            entity_ids: ids,
            key: "solid".to_owned(),
            value: "6".to_owned(),
        }),
    });
}
