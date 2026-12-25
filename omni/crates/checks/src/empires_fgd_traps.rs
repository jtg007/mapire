//! Empires FGD trap guardians (team IDs, `STFU`, vehicle brushes, refinery prop I/O)
//! delegating cap-point integrity and the `2^N` deadlock prover to `spawn_chain_prover`.

use std::collections::BTreeSet;

use glam::DVec3;
use omni_map::{Entity, Map};

use crate::empires::prop_ci;
use crate::model::{CheckCategory, CheckFinding, Severity, SuggestedFix};

mod spawn_chain_prover;

const REFINERY_PROP_RADIUS_HU: f64 = 128.0;

/// Runs Empires FGD trap checks and the `2^N` spawn-chain deadlock prover.
pub(crate) fn check_empires_fgd_traps(map: &Map, findings: &mut Vec<CheckFinding>) {
    check_team_id_traps(map, findings);
    check_eng_map_brush_traps(map, findings);
    check_vehicle_brush_traps(map, findings);
    check_refinery_prop_io(map, findings);
    spawn_chain_prover::check_cap_point_integrity_and_deadlocks(map, findings);
}

pub(crate) fn push_empires_finding(
    findings: &mut Vec<CheckFinding>,
    code: &str,
    severity: Severity,
    message_en: String,
    message_de: String,
    target_ids: Vec<String>,
    fix: Option<SuggestedFix>,
) {
    findings.push(CheckFinding {
        code: code.to_owned(),
        category: CheckCategory::EmpiresRules,
        severity,
        message_en,
        message_de,
        target_ids,
        fix,
    });
}

fn check_team_id_traps(map: &Map, findings: &mut Vec<CheckFinding>) {
    let (mut ids, mut seen, mut samples) = (Vec::new(), BTreeSet::new(), Vec::new());
    let mut record = |id: &str, cls: &str, key: &str, val: i32| {
        if seen.insert(id.to_owned()) {
            ids.push(id.to_owned());
        }
        if samples.len() < 4 {
            samples.push(format!("{cls}.{key}={val} (`{id}`)"));
        }
    };
    for ent in &map.entities {
        let cls = ent.classname.trim().to_ascii_lowercase();
        match cls.as_str() {
            "func_nav_blocker" => {
                if let Some(v) =
                    parse_int(ent, "teamToBlock").filter(|&v| v == 1 || !(-2..=3).contains(&v))
                {
                    record(&ent.id, &cls, "teamToBlock", v);
                }
            }
            "func_nav_avoid" | "func_nav_prefer" => {
                if let Some(v) =
                    parse_int(ent, "team").filter(|&v| v == 1 || !(-2..=3).contains(&v))
                {
                    record(&ent.id, &cls, "team", v);
                }
            }
            "emp_cap_point" => {
                if let Some(v) = parse_int(ent, "initialOwner").filter(|&v| !(0..=3).contains(&v)) {
                    record(&ent.id, &cls, "initialOwner", v);
                }
                if let Some(v) = parse_int(ent, "teamOwner").filter(|&v| !(0..=2).contains(&v)) {
                    record(&ent.id, &cls, "teamOwner", v);
                }
            }
            "emp_eng_map_brush" => {
                if let Some(v) = parse_int(ent, "initialOwner").filter(|&v| !(0..=3).contains(&v)) {
                    record(&ent.id, &cls, "initialOwner", v);
                }
            }
            "emp_info_params" => {
                if let Some(v) = parse_int(ent, "AllowedTeams").filter(|&v| !matches!(v, 0 | 2 | 3))
                {
                    record(&ent.id, &cls, "AllowedTeams", v);
                }
            }
            _ => {}
        }
    }
    if ids.is_empty() {
        return;
    }
    let (n, detail) = (ids.len(), samples.join(", "));
    push_empires_finding(
        findings,
        "empires_team_id_trap",
        Severity::Warning,
        format!(
            "{n} entity/entities use invalid Empires team IDs (NF=2, BE=3 on nav brushes; 0..=3 initialOwner; 0..=2 teamOwner; 0/2/3 AllowedTeams): {detail}."
        ),
        format!(
            "{n} Entität(en) nutzen ungültige Empires-Team-IDs (NF=2, BE=3 bei Nav-Brushes; 0..=3 initialOwner; 0..=2 teamOwner; 0/2/3 AllowedTeams): {detail}."
        ),
        ids,
        None,
    );
}

fn check_eng_map_brush_traps(map: &Map, findings: &mut Vec<CheckFinding>) {
    let (mut solid_ids, mut health_ids) = (Vec::new(), Vec::new());
    for ent in &map.entities {
        if !ent.classname.eq_ignore_ascii_case("emp_eng_map_brush") {
            continue;
        }
        if prop_ci(ent, "solidOnSpawn").is_some() {
            solid_ids.push(ent.id.clone());
        }
        let has_hp = prop_ci(ent, "Health").is_some() || prop_ci(ent, "MaximumHealth").is_some();
        let health = parse_float(ent, "Health").unwrap_or(25.0);
        let max_health = parse_float(ent, "MaximumHealth").unwrap_or(100.0);
        if has_hp && health > max_health {
            health_ids.push(ent.id.clone());
        }
    }
    if !solid_ids.is_empty() {
        let n = solid_ids.len();
        push_empires_finding(
            findings,
            "eng_brush_solidonspawn_trap",
            Severity::Error,
            format!(
                "{n} `emp_eng_map_brush` entity/entities use `solidOnSpawn` — Empires FGD ignores it and expects `STFU`."
            ),
            format!(
                "{n} `emp_eng_map_brush`-Entität(en) nutzen `solidOnSpawn` — das Empires-FGD ignoriert dies und erwartet `STFU`."
            ),
            solid_ids.clone(),
            Some(SuggestedFix::RenameEntityKey {
                entity_ids: solid_ids,
                old_key: "solidOnSpawn".to_owned(),
                new_key: "STFU".to_owned(),
            }),
        );
    }
    if !health_ids.is_empty() {
        let n = health_ids.len();
        push_empires_finding(
            findings,
            "eng_brush_health_exceeds_max",
            Severity::Warning,
            format!("{n} `emp_eng_map_brush` entity/entities set `Health` above `MaximumHealth`."),
            format!("{n} `emp_eng_map_brush`-Entität(en) setzen `Health` über `MaximumHealth`."),
            health_ids,
            None,
        );
    }
}

fn check_vehicle_brush_traps(map: &Map, findings: &mut Vec<CheckFinding>) {
    let (mut inert_ids, mut reasons) = (Vec::new(), Vec::new());
    for ent in &map.entities {
        let cls = ent.classname.trim().to_ascii_lowercase();
        let is_repair = cls == "emp_vehicle_repair_brush";
        if !is_repair && cls != "emp_vehicle_spawn_brush" {
            continue;
        }
        let enabled = prop_ci(ent, "Enabled").map(str::trim).unwrap_or("1");
        let be_on = prop_ci(ent, "BEEnabled").map(str::trim).unwrap_or("1");
        let nf_on = prop_ci(ent, "NFEnabled").map(str::trim).unwrap_or("1");
        let repair = parse_float(ent, "AmountToRepair").unwrap_or(1.0);
        let ammo = parse_float(ent, "AmmoToGive").unwrap_or(1.0);
        let why = if ent.blocks.is_empty() {
            Some("empty geometry")
        } else if enabled != "0" && be_on == "0" && nf_on == "0" {
            Some("BEEnabled=0 and NFEnabled=0 while Enabled!=0")
        } else if is_repair && repair <= 0.0 && ammo <= 0.0 {
            Some("AmountToRepair<=0 and AmmoToGive<=0")
        } else {
            None
        };
        if let Some(reason) = why {
            inert_ids.push(ent.id.clone());
            if reasons.len() < 4 {
                reasons.push(format!("`{}` ({reason})", ent.id));
            }
        }
    }
    if inert_ids.is_empty() {
        return;
    }
    let (n, detail) = (inert_ids.len(), reasons.join(", "));
    push_empires_finding(
        findings,
        "vehicle_brush_inert_trap",
        Severity::Warning,
        format!("{n} vehicle brush(es) are inert: {detail}."),
        format!("{n} Fahrzeug-Brush(es) sind wirkungslos: {detail}."),
        inert_ids,
        None,
    );
}

fn check_refinery_prop_io(map: &Map, findings: &mut Vec<CheckFinding>) {
    let collect = |cls: &str| -> Vec<(&Entity, DVec3, &str)> {
        map.entities
            .iter()
            .filter(|e| e.classname.eq_ignore_ascii_case(cls))
            .filter_map(|e| {
                Some((
                    e,
                    e.origin()?,
                    prop_ci(e, "targetname").unwrap_or("").trim(),
                ))
            })
            .collect()
    };
    let nodes = collect("emp_resource_point");
    let props = collect("emp_resource_point_prop");
    let (mut missing, mut seen, mut pairs) = (Vec::new(), BTreeSet::new(), Vec::new());

    for ent in &map.entities {
        let cls = ent.classname.trim().to_ascii_lowercase();
        if (cls != "emp_building_imp_refinery" && cls != "emp_building_nf_refinery")
            || prop_ci(ent, "startBuilt").map(str::trim).unwrap_or("1") == "0"
        {
            continue;
        }
        let target = prop_ci(ent, "target").unwrap_or("").trim();
        if target.is_empty() {
            continue;
        }
        let matching_nodes = nodes
            .iter()
            .filter(|(_, _, tn)| !tn.is_empty() && tn.eq_ignore_ascii_case(target));
        for &(rp, rp_pos, _rp_tn) in matching_nodes {
            for &(prop, prop_pos, prop_tn) in &props {
                if prop_pos.truncate().distance(rp_pos.truncate()) > REFINERY_PROP_RADIUS_HU {
                    continue;
                }
                let linked = rp.connections.iter().any(|c| {
                    let out_ok = c.output.eq_ignore_ascii_case("OnDisable")
                        || c.output.eq_ignore_ascii_case("OnEnable");
                    let tgt_ok =
                        !prop_tn.is_empty() && c.target.trim().eq_ignore_ascii_case(prop_tn);
                    let inp_ok = c.input.eq_ignore_ascii_case("InputDisable")
                        || c.input.eq_ignore_ascii_case("InputEnable");
                    out_ok && tgt_ok && inp_ok
                });
                if !linked && seen.insert(rp.id.clone()) {
                    missing.push(rp.id.clone());
                    if pairs.len() < 4 {
                        pairs.push(format!("`{}` -> `{}`", rp.id, prop.id));
                    }
                }
            }
        }
    }
    if missing.is_empty() {
        return;
    }
    let (n, detail) = (missing.len(), pairs.join(", "));
    push_empires_finding(
        findings,
        "refinery_prop_io_missing",
        Severity::Warning,
        format!(
            "{n} pre-built refinery `emp_resource_point`(s) lack OnDisable/OnEnable I/O targeting nearby `emp_resource_point_prop`: {detail}."
        ),
        format!(
            "{n} vorgebaute(r) Raffinerie-`emp_resource_point`(s) fehlen OnDisable/OnEnable-I/O auf nahen `emp_resource_point_prop`: {detail}."
        ),
        missing,
        None,
    );
}

pub(crate) fn parse_int(ent: &Entity, key: &str) -> Option<i32> {
    prop_ci(ent, key)?.trim().parse::<i32>().ok()
}

fn parse_float(ent: &Entity, key: &str) -> Option<f64> {
    prop_ci(ent, key)?
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
}
