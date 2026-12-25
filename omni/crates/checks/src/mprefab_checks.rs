//! Paket 7.1a `.mprefab` & VIS-sealer Guardian checks (`omni-checks`).
//!
//! Pure domain checks with zero `std::fs` and zero `unsafe`.

use omni_map::{
    Block, Entity, MAX_STUDIOHDR_MODELNAME_LEN, MPREFAB_ID_KEY, MPREFAB_INST_KEY, MPREFAB_ROLE_KEY,
    MPREFAB_ROLE_VIS_BLOCKER, MPREFAB_ROLE_VIS_SEALER, Map, VIS_SEALER_GRID_HU,
    block_min_thickness_hu, is_block_on_structural_grid,
};

use crate::model::{CheckCategory, CheckFinding, Severity, SuggestedFix};

const VIS_SEALER_GRID_U32: u32 = 16;

/// Runs all `.mprefab` path-budget and VIS-sealer grid/thickness checks against `map`.
pub fn check_mprefab_rules(map: &Map) -> Vec<CheckFinding> {
    let mut findings = Vec::new();
    check_mprefab_model_path_budget(map, &mut findings);
    check_mprefab_vis_sealer_off_grid(map, &mut findings);
    findings
}

fn check_mprefab_model_path_budget(map: &Map, findings: &mut Vec<CheckFinding>) {
    for ent in &map.entities {
        let Some(_asset_id) = prop_ci(ent, MPREFAB_ID_KEY) else {
            continue;
        };
        let model = prop_ci(ent, "model").unwrap_or("");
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
                code: "mprefab_model_path_budget".to_owned(),
                category: CheckCategory::PropsAndModels,
                severity: Severity::Error,
                message_en: format!(
                    "mprefab entity '{}' model path '{}' violates Source budget/format: {}.",
                    ent.id,
                    model,
                    reasons_en.join("; ")
                ),
                message_de: format!(
                    "mprefab-Objekt '{}' Modellpfad '{}' verletzt Source-Budget/Format: {}.",
                    ent.id,
                    model,
                    reasons_de.join("; ")
                ),
                target_ids: vec![ent.id.clone()],
                fix: None,
            });
        }
    }
}

fn check_mprefab_vis_sealer_off_grid(map: &Map, findings: &mut Vec<CheckFinding>) {
    for blk in &map.blocks {
        if !is_tagged_vis_sealer(blk) {
            continue;
        }
        let on_grid = is_block_on_structural_grid(blk, VIS_SEALER_GRID_U32);
        let min_t = block_min_thickness_hu(blk).unwrap_or(0.0);
        let thin = min_t < VIS_SEALER_GRID_HU - 0.01;
        if on_grid && !thin {
            continue;
        }

        let (msg_en, msg_de) = match (!on_grid, thin) {
            (true, true) => (
                format!(
                    "VIS-sealer block '{}' is off the 16-HU grid and thinner than 16 HU ({min_t:.2} HU).",
                    blk.id
                ),
                format!(
                    "VIS-Sealer-Block '{}' liegt neben dem 16-HU-Raster und ist duenner als 16 HU ({min_t:.2} HU).",
                    blk.id
                ),
            ),
            (true, false) => (
                format!(
                    "VIS-sealer block '{}' has vertices off the 16-HU structural VIS grid.",
                    blk.id
                ),
                format!(
                    "VIS-Sealer-Block '{}' hat Eckpunkte neben dem 16-HU-VIS-Raster.",
                    blk.id
                ),
            ),
            (false, true) => (
                format!(
                    "VIS-sealer block '{}' is thinner than 16 HU ({min_t:.2} HU).",
                    blk.id
                ),
                format!(
                    "VIS-Sealer-Block '{}' ist duenner als 16 HU ({min_t:.2} HU).",
                    blk.id
                ),
            ),
            (false, false) => unreachable!(),
        };

        let fix = if !on_grid && !thin {
            Some(SuggestedFix::SnapBlocksToGrid {
                block_ids: vec![blk.id.clone()],
                grid_hu: VIS_SEALER_GRID_U32,
            })
        } else {
            None
        };

        findings.push(CheckFinding {
            code: "mprefab_vis_sealer_off_grid".to_owned(),
            category: CheckCategory::VisAndPortals,
            severity: Severity::Warning,
            message_en: msg_en,
            message_de: msg_de,
            target_ids: vec![blk.id.clone()],
            fix,
        });
    }
}

fn is_tagged_vis_sealer(blk: &Block) -> bool {
    let Some(meta) = blk.editor_meta.as_ref() else {
        return false;
    };
    let role = meta
        .extra_properties
        .get(MPREFAB_ROLE_KEY)
        .map(|s| s.trim().to_ascii_lowercase());
    let tagged = matches!(
        role.as_deref(),
        Some(MPREFAB_ROLE_VIS_SEALER | MPREFAB_ROLE_VIS_BLOCKER)
    ) || meta.extra_properties.contains_key(MPREFAB_ID_KEY)
        || meta.extra_properties.contains_key(MPREFAB_INST_KEY);
    if !tagged {
        return false;
    }
    !blk.faces.is_empty()
        && blk.faces.iter().all(|f| {
            f.material
                .trim()
                .replace('\\', "/")
                .eq_ignore_ascii_case("tools/toolsnodraw")
        })
}

fn prop_ci<'a>(ent: &'a Entity, key: &str) -> Option<&'a str> {
    ent.properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.trim())
        .filter(|v| !v.is_empty())
}
