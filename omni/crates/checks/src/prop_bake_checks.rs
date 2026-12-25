//! Paket 7.1b True-Scale rebake & Propper++ model path budget checks (`omni-checks`).
//!
//! Pure domain checks with zero `std::fs` and zero `unsafe`.

use omni_map::{
    Entity, MAX_STUDIOHDR_MODELNAME_LEN, Map, PROPPER_ID_KEY, SCALED_MODEL_NAMESPACE,
    SCALED_MODEL_ROOT_POSIX, parse_entity_pending_scale,
};

use crate::model::{CheckCategory, CheckFinding, Severity};

/// Runs all True-Scale rebake and Propper++/scaled model path budget checks against `map`.
pub fn check_prop_bake_rules(map: &Map) -> Vec<CheckFinding> {
    let mut findings = Vec::new();
    check_scaled_static_props(map, &mut findings);
    check_propper_model_path_budget(map, &mut findings);
    findings
}

fn check_scaled_static_props(map: &Map, findings: &mut Vec<CheckFinding>) {
    for ent in &map.entities {
        let Some(scale) = parse_entity_pending_scale(ent) else {
            continue;
        };
        let model = prop_ci(ent, "model").unwrap_or("<missing>");
        findings.push(CheckFinding {
            code: "scaled_static_prop_needs_rebake".to_owned(),
            category: CheckCategory::PropsAndModels,
            severity: Severity::Warning,
            message_en: format!(
                "prop_static '{}' ('{model}') uses unbaked uniform scale {scale:.3}; Source 2013 MP / Empires ignores `modelscale` on VPhysics collisions. Run True-Scale .mdl+.phy Rebake in \"Assets, .mprefab & PBR -> Bake & Scale\".",
                ent.id
            ),
            message_de: format!(
                "prop_static '{}' ('{model}') nutzt ungebakene Skalierung {scale:.3}; Source 2013 MP / Empires ignoriert `modelscale` bei VPhysics-Kollisionen. True-Scale-.mdl+.phy-Rebake unter \"Assets, .mprefab & PBR -> Bake & Scale\" ausfuehren.",
                ent.id
            ),
            target_ids: vec![ent.id.clone()],
            fix: None,
        });
    }
}

fn check_propper_model_path_budget(map: &Map, findings: &mut Vec<CheckFinding>) {
    for ent in &map.entities {
        let is_propper = prop_ci(ent, PROPPER_ID_KEY).is_some();
        let model = prop_ci(ent, "model").unwrap_or("");
        let is_scaled_static =
            ent.classname.trim().eq_ignore_ascii_case("prop_static") && is_scaled_model_path(model);
        if !is_propper && !is_scaled_static {
            continue;
        }

        let mut reasons_en = Vec::new();
        let mut reasons_de = Vec::new();

        if model.is_empty() {
            reasons_en.push("missing `model` path".to_owned());
            reasons_de.push("fehlender `model`-Pfad".to_owned());
        } else {
            if !model.is_ascii() {
                reasons_en.push("non-ASCII characters".to_owned());
                reasons_de.push("Nicht-ASCII-Zeichen".to_owned());
            }
            if model.len() > MAX_STUDIOHDR_MODELNAME_LEN {
                reasons_en.push(format!(
                    "{} bytes > {MAX_STUDIOHDR_MODELNAME_LEN}-byte studiohdr_t.name[64] limit",
                    model.len()
                ));
                reasons_de.push(format!(
                    "{} Bytes > {MAX_STUDIOHDR_MODELNAME_LEN}-Byte-Limit (studiohdr_t.name[64])",
                    model.len()
                ));
            }
            if model.contains('\\') {
                reasons_en.push("contains backslash '\\' (must use POSIX '/')".to_owned());
                reasons_de.push("enthaelt Backslash '\\' (POSIX '/' erforderlich)".to_owned());
            }
            if model.bytes().any(|b| b.is_ascii_uppercase()) {
                reasons_en.push("contains uppercase letters (must be lowercase)".to_owned());
                reasons_de
                    .push("enthaelt Grossbuchstaben (Kleinschreibung erforderlich)".to_owned());
            }
        }

        if !reasons_en.is_empty() {
            findings.push(CheckFinding {
                code: "propper_model_path_budget".to_owned(),
                category: CheckCategory::PropsAndModels,
                severity: Severity::Error,
                message_en: format!(
                    "Baked/Propper model path '{}' on entity '{}' violates Source budget/format: {}.",
                    model,
                    ent.id,
                    reasons_en.join("; ")
                ),
                message_de: format!(
                    "Gebakener/Propper-Modellpfad '{}' bei Objekt '{}' verletzt Source-Budget/Format: {}.",
                    model,
                    ent.id,
                    reasons_de.join("; ")
                ),
                target_ids: vec![ent.id.clone()],
                fix: None,
            });
        }
    }
}

fn is_scaled_model_path(model: &str) -> bool {
    let norm = model.trim().replace('\\', "/").to_ascii_lowercase();
    let root_prefix = format!("{SCALED_MODEL_ROOT_POSIX}/");
    let ns_prefix = format!("{SCALED_MODEL_NAMESPACE}/");
    norm.starts_with(&root_prefix) || norm.starts_with(&ns_prefix)
}

fn prop_ci<'a>(ent: &'a Entity, key: &str) -> Option<&'a str> {
    ent.properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.trim())
        .filter(|v| !v.is_empty())
}
