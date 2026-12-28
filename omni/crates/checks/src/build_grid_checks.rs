//! Paket 6.1b guardians: roof-exploit detection, VF exit `emp_mine_restrict` coverage,
//! and biome-to-`emp_info_params.Skin` camouflage synchronization.

use std::collections::BTreeSet;

use glam::DVec2;
use omni_map::{Aabb, CheckContext, EmpiresCamoSkin, Map, find_unrestricted_buildable_roofs};

use crate::empires::prop_ci;
use crate::empires_fgd_traps::{parse_int, push_empires_finding};
use crate::model::{CheckFinding, Severity, SuggestedFix};

const VF_EXIT_SAMPLE_DISTS_HU: [f64; 3] = [256.0, 384.0, 480.0];
const VF_EXIT_SAMPLE_Z_OFFSET_HU: f64 = 32.0;
const VF_MINE_RESTRICT_Z_PAD_HU: f64 = 64.0;

/// Runs roof-exploit, VF exit `emp_mine_restrict`, and biome-camo-skin guardians.
pub(crate) fn check_build_grid_and_camo(
    map: &Map,
    ctx: &CheckContext,
    findings: &mut Vec<CheckFinding>,
) {
    check_unrestricted_buildable_roofs(map, ctx, findings);
    check_vf_missing_mine_restrict(map, findings);
    check_camo_skin_biome_sync(map, findings);
}

fn check_unrestricted_buildable_roofs(
    map: &Map,
    ctx: &CheckContext,
    findings: &mut Vec<CheckFinding>,
) {
    // Without a commander nobody places buildings on roofs.
    if crate::empires::is_on_foot(map) {
        return;
    }
    let hits = find_unrestricted_buildable_roofs(map, ctx);
    if hits.is_empty() {
        return;
    }
    let unique_ids: BTreeSet<String> = hits.into_iter().map(|h| h.block_id).collect();
    let block_ids: Vec<String> = unique_ids.into_iter().collect();
    let n = block_ids.len();
    let sample = format_sample_ids(&block_ids, 4);
    push_empires_finding(
        findings,
        "unrestricted_buildable_roof",
        Severity::Warning,
        format!(
            "{n} elevated roof(s) allow commander building placement without `emp_comm_restrict`: {sample}."
        ),
        format!(
            "{n} erhöhte(s) Dach/Dächer erlauben Commander-Bau ohne `emp_comm_restrict`: {sample}."
        ),
        block_ids.clone(),
        Some(SuggestedFix::RestrictBuildableRoofs { block_ids }),
    );
}

fn check_vf_missing_mine_restrict(map: &Map, findings: &mut Vec<CheckFinding>) {
    let restrict_aabbs: Vec<Aabb> = map
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("emp_mine_restrict"))
        .flat_map(|e| e.blocks.iter())
        .filter_map(|blk| blk.bounds().ok())
        .collect();

    let mut missing = Vec::new();
    for ent in &map.entities {
        let cls = ent.classname.trim().to_ascii_lowercase();
        if cls != "emp_building_imp_vehiclefactory" && cls != "emp_building_nf_vehiclefactory" {
            continue;
        }
        let Some(origin) = ent.origin() else {
            continue;
        };
        let yaw_deg = parse_yaw_deg(prop_ci(ent, "angles"));
        let fwd = DVec2::from_angle(yaw_deg.to_radians());
        let origin_xy = origin.truncate();
        let pz = origin.z + VF_EXIT_SAMPLE_Z_OFFSET_HU;
        let covered = VF_EXIT_SAMPLE_DISTS_HU.iter().any(|&dist| {
            let p = origin_xy + fwd * dist;
            restrict_aabbs.iter().any(|a| {
                p.x >= a.min.x
                    && p.x <= a.max.x
                    && p.y >= a.min.y
                    && p.y <= a.max.y
                    && pz >= a.min.z - VF_MINE_RESTRICT_Z_PAD_HU
                    && pz <= a.max.z + VF_MINE_RESTRICT_Z_PAD_HU
            })
        });
        if !covered {
            missing.push(ent.id.clone());
        }
    }
    if missing.is_empty() {
        return;
    }
    let n = missing.len();
    let sample = format_sample_ids(&missing, 4);
    push_empires_finding(
        findings,
        "vf_missing_mine_restrict",
        Severity::Warning,
        format!(
            "{n} vehicle factory/factories lack an `emp_mine_restrict` brush covering the exit lane (256..480 HU forward): {sample}."
        ),
        format!(
            "{n} Fahrzeugfabrik(en) haben keinen `emp_mine_restrict`-Brush über der Ausfahrt (256..480 HU voraus): {sample}."
        ),
        missing,
        None,
    );
}

fn check_camo_skin_biome_sync(map: &Map, findings: &mut Vec<CheckFinding>) {
    let params_ents: Vec<_> = map
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("emp_info_params"))
        .collect();
    if params_ents.is_empty() {
        return;
    }
    let Some(inferred) = infer_biome_camo_skin(map) else {
        return;
    };
    let mut mismatched = Vec::new();
    let mut current_skins = Vec::new();
    for ent in params_ents {
        let skin = parse_int(ent, "Skin").unwrap_or(0);
        if matches!(skin, 5 | 6) || !(0..=4).contains(&skin) {
            continue;
        }
        if skin != i32::from(inferred.as_u8()) {
            mismatched.push(ent.id.clone());
            if current_skins.len() < 4 {
                current_skins.push(format!("`{}` (Skin={skin})", ent.id));
            }
        }
    }
    if mismatched.is_empty() {
        return;
    }
    let detail = current_skins.join(", ");
    let skin_id = inferred.as_u8();
    let label_en = inferred.label_en();
    let label_de = inferred.label_de();
    push_empires_finding(
        findings,
        "camo_skin_biome_mismatch",
        Severity::Info,
        format!(
            "Displacement biome suggests `emp_info_params.Skin={skin_id}` ({label_en}), but found {detail}."
        ),
        format!(
            "Displacement-Biom legt `emp_info_params.Skin={skin_id}` ({label_de}) nahe, aktuell aber {detail}."
        ),
        mismatched,
        Some(SuggestedFix::SyncBiomeCamoSkin { skin: skin_id }),
    );
}

fn infer_biome_camo_skin(map: &Map) -> Option<EmpiresCamoSkin> {
    let (mut snow, mut desert, mut woodland) = (0usize, 0usize, 0usize);
    for blk in &map.blocks {
        for face in &blk.faces {
            if face.displacement.is_none() {
                continue;
            }
            let mat = face.material.trim().replace('\\', "/").to_ascii_lowercase();
            let has_ice = mat.split(['/', '_', '-', '.']).any(is_ice_token);
            if mat.contains("snow") || has_ice {
                snow += 1;
            } else if mat.contains("desert")
                || mat.contains("colorado")
                || (mat.contains("sand") && !mat.contains("grass"))
                || mat.contains("mesa")
                || mat.contains("arid")
            {
                desert += 1;
            } else if mat.contains("grass")
                || mat.contains("forest")
                || mat.contains("mud")
                || mat.contains("moss")
                || mat.contains("canyon")
            {
                woodland += 1;
            }
        }
    }
    let best = [
        (snow, 3u8, EmpiresCamoSkin::Snow),
        (desert, 2u8, EmpiresCamoSkin::Desert),
        (woodland, 1u8, EmpiresCamoSkin::Woodland),
    ]
    .into_iter()
    .filter(|&(count, _, _)| count > 0)
    .max_by_key(|&(count, prio, _)| (count, prio))?;
    Some(best.2)
}

fn is_ice_token(tok: &str) -> bool {
    tok == "ice"
        || tok
            .strip_prefix("ice")
            .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
}

fn parse_yaw_deg(angles: Option<&str>) -> f64 {
    angles
        .and_then(|raw| raw.split_whitespace().nth(1))
        .and_then(|yaw| yaw.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(0.0)
}

fn format_sample_ids(ids: &[String], limit: usize) -> String {
    let mut parts: Vec<String> = ids.iter().take(limit).map(|id| format!("`{id}`")).collect();
    if ids.len() > limit {
        parts.push(format!("+{}", ids.len() - limit));
    }
    parts.join(", ")
}
