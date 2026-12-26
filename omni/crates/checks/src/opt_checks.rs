//! Source Engine & Empires map optimization guardian checks:
//! multi-height reflective water detection, `func_occluder` overuse guard, and
//! non-nodraw `func_occluder` edge-face repair.

use omni_map::{Map, distinct_expensive_water_heights, fix_occluder_edge_faces};

use crate::model::{CheckCategory, CheckFinding, Severity, SuggestedFix};

const MAX_RECOMMENDED_OCCLUDERS: usize = 16;

/// Emits targeted optimization warnings/suggestions with zero false positives on clean starter maps.
pub(crate) fn check_map_optimization(map: &Map, findings: &mut Vec<CheckFinding>) {
    check_multiple_expensive_water_heights(map, findings);
    check_occluders(map, findings);
}

fn check_multiple_expensive_water_heights(map: &Map, findings: &mut Vec<CheckFinding>) {
    let heights = distinct_expensive_water_heights(map);
    if heights.len() < 2 {
        return;
    }
    let summary: String = heights
        .iter()
        .take(4)
        .map(|z| format!("{z:.0}"))
        .collect::<Vec<_>>()
        .join(", ");
    findings.push(CheckFinding {
        code: "multiple_expensive_water_heights".to_owned(),
        category: CheckCategory::SourceBudgets,
        severity: Severity::Warning,
        message_en: format!(
            "Map has expensive reflective water at {} distinct heights (Z = {summary} HU). Source DX9 renders only one realtime water reflection per frame; unify water levels or use cheap water for secondary pools.",
            heights.len()
        ),
        message_de: format!(
            "Die Karte hat reflektierendes Wasser auf {} verschiedenen Höhen (Z = {summary} HU). Source DX9 berechnet pro Frame nur eine Echtzeit-Wasserspiegelung; Wasserhöhen angleichen oder günstiges Wasser nutzen.",
            heights.len()
        ),
        target_ids: Vec::new(),
        fix: None,
    });
}

fn check_occluders(map: &Map, findings: &mut Vec<CheckFinding>) {
    let occluders: Vec<String> = map
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("func_occluder"))
        .map(|e| e.id.clone())
        .collect();
    if occluders.len() > MAX_RECOMMENDED_OCCLUDERS {
        let count = occluders.len();
        findings.push(CheckFinding {
            code: "occluder_overuse".to_owned(),
            category: CheckCategory::VisAndPortals,
            severity: Severity::Warning,
            message_en: format!(
                "{count} func_occluder entities exceed the recommended cap ({MAX_RECOMMENDED_OCCLUDERS}) — too many active occluders add client CPU overhead."
            ),
            message_de: format!(
                "{count} func_occluder-Objekte überschreiten die empfohlene Grenze ({MAX_RECOMMENDED_OCCLUDERS}) — zu viele aktive Occluder kosten Client-CPU."
            ),
            target_ids: occluders,
            fix: None,
        });
    }

    let bad_edges: Vec<String> = fix_occluder_edge_faces(map)
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    if !bad_edges.is_empty() {
        let count = bad_edges.len();
        findings.push(CheckFinding {
            code: "occluder_non_nodraw_edges".to_owned(),
            category: CheckCategory::VisAndPortals,
            severity: Severity::Info,
            message_en: format!(
                "{count} func_occluder entity/entities texture all faces with toolsoccluder instead of toolsnodraw on thin side/top/bottom edges."
            ),
            message_de: format!(
                "{count} func_occluder-Objekt(e) nutzen toolsoccluder auf allen 6 Seiten statt toolsnodraw auf den schmalen Kanten."
            ),
            target_ids: bad_edges,
            fix: Some(SuggestedFix::FixOccluderEdges),
        });
    }
}
