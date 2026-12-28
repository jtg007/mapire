//! Paket 6.2 tactical & economy guardians: BE-vs-NF resource symmetry, Ranged Artillery
//! base-shelling advisory, and unobstructed base-to-base sightline info notice.

use omni_map::{
    ArtilleryWeaponId, CheckContext, Map, analyze_artillery_range, analyze_map_economy,
    analyze_sightlines,
};

use crate::model::{CheckCategory, CheckFinding, Severity};

const MAX_ECONOMY_ASYMMETRY_PCT: f64 = 15.0;
const MAX_NODE_COUNT_DELTA: i32 = 2;

/// Runs Paket 6.2 economy symmetry, artillery base-shelling, and base sightline checks.
pub(crate) fn check_economy_and_tactics_62(
    map: &Map,
    ctx: &CheckContext,
    findings: &mut Vec<CheckFinding>,
) {
    if !has_both_bases(map) {
        return;
    }
    check_economy_res_asymmetry(map, findings);
    check_artillery_base_shelling_risk(map, ctx, findings);
    check_bases_direct_sightline(map, ctx, findings);
}

fn has_both_bases(map: &Map) -> bool {
    let mut has_be = false;
    let mut has_nf = false;
    for ent in &map.entities {
        if ent.origin().is_none() {
            continue;
        }
        let cls = ent.classname.trim();
        if cls.eq_ignore_ascii_case("emp_imp_commander")
            || cls.eq_ignore_ascii_case("emp_info_player_imp")
        {
            has_be = true;
        } else if cls.eq_ignore_ascii_case("emp_nf_commander")
            || cls.eq_ignore_ascii_case("emp_info_player_nf")
        {
            has_nf = true;
        }
        if has_be && has_nf {
            return true;
        }
    }
    false
}

fn check_economy_res_asymmetry(map: &Map, findings: &mut Vec<CheckFinding>) {
    let report = analyze_map_economy(map);
    let has_natural_owner = report.be.natural_nodes > 0 || report.nf.natural_nodes > 0;
    if report.total_nodes < 2 || !has_natural_owner {
        return;
    }
    let res_skewed = report.res_asymmetry_pct > MAX_ECONOMY_ASYMMETRY_PCT;
    let nodes_skewed = report.node_count_delta.abs() >= MAX_NODE_COUNT_DELTA;
    if !res_skewed && !nodes_skewed {
        return;
    }
    findings.push(CheckFinding {
        code: "economy_res_asymmetry".to_owned(),
        category: CheckCategory::TacticalBalance,
        severity: Severity::Warning,
        message_en: format!(
            "Economy asymmetry: BE has {:.1} Res/s ({} natural node(s)) vs. NF {:.1} Res/s ({} natural node(s)); delta {:.1}% (node delta {:+}).",
            report.be.natural_res_per_sec,
            report.be.natural_nodes,
            report.nf.natural_res_per_sec,
            report.nf.natural_nodes,
            report.res_asymmetry_pct,
            report.node_count_delta
        ),
        message_de: format!(
            "Ökonomie-Asymmetrie: BE hat {:.1} Res/s ({} natürliche(r) Punkt(e)) vs. NF {:.1} Res/s ({} natürliche(r) Punkt(e)); Abweichung {:.1}% (Knoten-Differenz {:+}).",
            report.be.natural_res_per_sec,
            report.be.natural_nodes,
            report.nf.natural_res_per_sec,
            report.nf.natural_nodes,
            report.res_asymmetry_pct,
            report.node_count_delta
        ),
        target_ids: Vec::new(),
        fix: None,
    });
}

fn check_artillery_base_shelling_risk(
    map: &Map,
    ctx: &CheckContext,
    findings: &mut Vec<CheckFinding>,
) {
    // An infantry map has neither artillery nor a Command Vehicle to hit.
    if crate::empires::is_on_foot(map) {
        return;
    }
    let analysis = analyze_artillery_range(map, ctx, ArtilleryWeaponId::Ranged, None);
    if !analysis.can_shell_enemy_base {
        return;
    }
    // `Severity::Info` keeps open starter arenas (`8192x8192`) warning-free while still
    // flagging Ranged Artillery exposure between opposing Command Vehicles.
    findings.push(CheckFinding {
        code: "artillery_base_shelling_risk".to_owned(),
        category: CheckCategory::TacticalBalance,
        severity: Severity::Info,
        message_en: "Ranged Artillery can shell the opposing Command Vehicle directly from base (no terrain cover or insufficient separation).".to_owned(),
        message_de: "Langstrecken-Artillerie kann das gegnerische Command Vehicle direkt aus der Basis beschießen (keine Deckung oder zu geringer Abstand).".to_owned(),
        target_ids: Vec::new(),
        fix: None,
    });
}

fn check_bases_direct_sightline(map: &Map, ctx: &CheckContext, findings: &mut Vec<CheckFinding>) {
    let analysis = analyze_sightlines(map, ctx);
    if !analysis.bases_see_each_other {
        return;
    }
    findings.push(CheckFinding {
        code: "bases_direct_sightline".to_owned(),
        category: CheckCategory::TacticalBalance,
        severity: Severity::Info,
        message_en: "BE and NF bases have an unobstructed direct line-of-sight (+64 HU eye height); consider adding midfield cover.".to_owned(),
        message_de: "BE- und NF-Basis haben eine freie direkte Sichtlinie (+64 HU Augenhöhe); Deckung im Mittelfeld wird empfohlen.".to_owned(),
        target_ids: Vec::new(),
        fix: None,
    });
}
