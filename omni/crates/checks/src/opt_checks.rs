//! Source Engine & Empires map optimization guardian checks:
//! multi-height reflective water detection, `func_occluder` overuse guard, and
//! non-nodraw `func_occluder` edge-face repair.

use std::collections::BTreeMap;

use omni_map::{
    CheckContext, Map, distinct_expensive_water_heights, fix_occluder_edge_faces,
    ground_faces_by_slope, terrain_material,
};

use crate::model::{CheckCategory, CheckFinding, Severity, SuggestedFix};

const MAX_RECOMMENDED_OCCLUDERS: usize = 16;
/// Fewer pieces of expensive ground make no difference to the frame rate.
const MIN_EXPENSIVE_GROUND_PIECES: usize = 16;

/// Emits targeted optimization warnings/suggestions with zero false positives on clean starter maps.
pub(crate) fn check_map_optimization(
    map: &Map,
    ctx: &CheckContext,
    findings: &mut Vec<CheckFinding>,
) {
    check_projected_flat_ground(map, ctx, findings);
    check_multiple_expensive_water_heights(map, findings);
    check_occluders(map, findings);
}

/// `$seamless_scale` makes the graphics card read every texture three times. Cliffs need it, flat
/// ground does not. The build swaps the material by itself, unless one of its settings forbids it.
fn check_projected_flat_ground(map: &Map, ctx: &CheckContext, findings: &mut Vec<CheckFinding>) {
    let key = |name: &str| name.trim().replace('\\', "/").to_ascii_lowercase();
    let mut pieces: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let ground = ground_faces_by_slope(map, |f| {
        terrain_material(&f.material).is_none()
            && ctx.projected_ground.contains_key(&key(&f.material))
    });
    for (block, face) in ground.flat {
        let block = &map.blocks[block];
        let ids = pieces.entry(key(&block.faces[face].material)).or_default();
        ids.push(block.id.clone());
    }
    for (material, ids) in pieces {
        let count = ids.len();
        if count < MIN_EXPENSIVE_GROUND_PIECES {
            continue;
        }
        let (severity, en, de) = match ctx.projected_ground.get(&material).cloned().flatten() {
            None => (
                Severity::Info,
                "Mapire builds them with a cheaper version that looks the same; you do not have to do anything. If you build the .vmf with another program, use a copy of the material without $seamless_scale on them.".to_owned(),
                "Mapire baut sie von selbst mit einer günstigen Fassung, die gleich aussieht; du musst nichts tun. Wer die .vmf mit einem anderen Programm baut, nimmt dafür eine Kopie des Materials ohne $seamless_scale.".to_owned(),
            ),
            Some(setting) => (
                Severity::Warning,
                format!("That costs frame rate, and Mapire cannot simplify the material by itself because of {setting}. Use a copy of the material without $seamless_scale on these pieces and keep the original for cliffs."),
                format!("Das kostet Bildrate, und Mapire kann das Material wegen {setting} nicht selbst vereinfachen. Für diese Stücke eine Kopie des Materials ohne $seamless_scale nehmen und das Original nur an Steilwänden lassen."),
            ),
        };
        findings.push(CheckFinding {
            code: "expensive_flat_ground".to_owned(),
            category: CheckCategory::SourceBudgets,
            severity,
            message_en: format!(
                "{count} flat terrain pieces use '{material}', an expensive material that only cliffs need ($seamless_scale). {en}"
            ),
            message_de: format!(
                "{count} flache Bodenstücke nutzen '{material}', ein teures Material, das nur Steilwände brauchen ($seamless_scale). {de}"
            ),
            target_ids: ids,
            fix: None,
        });
    }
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
