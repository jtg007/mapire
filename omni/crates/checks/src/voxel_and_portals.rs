//! Pre-compile 3D voxel leak radar, areaportal seal checks, and 126-luxel VBSP guardian.

use std::collections::BTreeSet;

use omni_map::{
    Block, MAX_SOURCE_LUXELS_PER_FACE, Map, check_areaportal_seal_3d, face_luxel_dimensions,
    is_water_material, run_3d_voxel_leak_radar,
};

use crate::model::{CheckCategory, CheckFinding, Severity, SuggestedFix};

const LUXEL_EPS: f64 = 0.01;
const NON_LIGHTMAPPED_TOOLS: &[&str] = &[
    "toolsnodraw",
    "toolsskybox",
    "toolsclip",
    "toolsplayerclip",
    "toolsnpcclip",
    "toolstrigger",
    "toolshint",
    "toolsskip",
    "toolsareaportal",
    "toolsoccluder",
    "toolsinvisible",
    "toolsfog",
    "toolsblocklight",
    "toolsblocklos",
    "toolsblockbullets",
    "toolsblack",
];

/// Runs the 3D voxel leak radar, `func_areaportal*` seal checks, and 126-luxel VBSP check.
pub(crate) fn check_voxel_and_portals(map: &Map, findings: &mut Vec<CheckFinding>) {
    check_voxel_leak_radar(map, findings);
    check_areaportals(map, findings);
    check_face_luxel_limits(map, findings);
}

fn check_voxel_leak_radar(map: &Map, findings: &mut Vec<CheckFinding>) {
    if map.blocks.is_empty() {
        return;
    }
    let has_interior_point_ent = map.entities.iter().any(|e| {
        !e.is_brush_entity()
            && !e.classname.eq_ignore_ascii_case("prop_static")
            && e.origin().is_some()
    });
    if !has_interior_point_ent {
        return;
    }

    let res = run_3d_voxel_leak_radar(map);
    if !res.leaked {
        return;
    }

    let outside_ids: BTreeSet<&str> = findings
        .iter()
        .filter(|f| f.code == "entity_outside_world")
        .flat_map(|f| f.target_ids.iter().map(String::as_str))
        .collect();
    if res
        .leaking_entity_id
        .as_deref()
        .is_some_and(|id| outside_ids.contains(id))
    {
        return;
    }

    let ent_id = res.leaking_entity_id.as_deref().unwrap_or("unknown");
    let ent_cls = res.leaking_classname.as_deref().unwrap_or("entity");
    let exit_str = res.leak_exit_hu.map_or_else(
        || "unknown".to_owned(),
        |[x, y, z]| format!("({x:.0}, {y:.0}, {z:.0}) HU"),
    );

    findings.push(CheckFinding {
        code: "voxel_void_leak".to_owned(),
        category: CheckCategory::LeakRadar,
        severity: Severity::Error,
        message_en: format!(
            "3D voxel leak radar found a void leak from `{ent_id}` (`{ent_cls}`) exiting near {exit_str}."
        ),
        message_de: format!(
            "3D-Voxel-Leck-Radar fand ein Leck ins Nichts von `{ent_id}` (`{ent_cls}`) mit Austritt nahe {exit_str}."
        ),
        target_ids: res.leaking_entity_id.into_iter().collect(),
        fix: None,
    });
}

fn check_areaportals(map: &Map, findings: &mut Vec<CheckFinding>) {
    for ent in &map.entities {
        let is_portal = ent.classname.eq_ignore_ascii_case("func_areaportal")
            || ent.classname.eq_ignore_ascii_case("func_areaportalwindow");
        if !is_portal {
            continue;
        }

        let mut bad_mats = Vec::new();
        for blk in &ent.blocks {
            for face in &blk.faces {
                if normalize_material(&face.material) != "tools/toolsareaportal"
                    && !bad_mats.contains(&face.material)
                {
                    bad_mats.push(face.material.clone());
                }
            }
        }
        if !bad_mats.is_empty() {
            let sample = bad_mats.join(", ");
            findings.push(CheckFinding {
                code: "areaportal_wrong_material".to_owned(),
                category: CheckCategory::VisAndPortals,
                severity: Severity::Warning,
                message_en: format!(
                    "`{}` (`{}`) has face(s) not textured with tools/toolsareaportal ({sample}).",
                    ent.id, ent.classname
                ),
                message_de: format!(
                    "`{}` (`{}`) besitzt Fläche(n) ohne tools/toolsareaportal ({sample}).",
                    ent.id, ent.classname
                ),
                target_ids: vec![ent.id.clone()],
                fix: None,
            });
        }

        if let Some(bypass_path) = check_areaportal_seal_3d(map, ent) {
            let breach = bypass_path.get(bypass_path.len() / 2).map_or_else(
                || "unknown".to_owned(),
                |[x, y, z]| format!("({x:.0}, {y:.0}, {z:.0}) HU"),
            );
            findings.push(CheckFinding {
                code: "areaportal_leak".to_owned(),
                category: CheckCategory::VisAndPortals,
                severity: Severity::Error,
                message_en: format!(
                    "Areaportal `{}` (`{}`) leaks to itself around the frame near {breach}.",
                    ent.id, ent.classname
                ),
                message_de: format!(
                    "Areaportal `{}` (`{}`) ist undicht und umgeht sich selbst nahe {breach}.",
                    ent.id, ent.classname
                ),
                target_ids: vec![ent.id.clone()],
                fix: None,
            });
        }
    }
}

fn check_face_luxel_limits(map: &Map, findings: &mut Vec<CheckFinding>) {
    let mut bad_blocks = Vec::new();
    let mut seen_blocks = BTreeSet::new();
    let mut bad_faces = 0usize;
    let mut max_luxels = 0.0_f64;

    let mut inspect_blocks = |blocks: &[Block]| {
        for blk in blocks {
            let Ok(rec) = blk.reconstruct() else {
                continue;
            };
            let mut block_flagged = false;
            for rface in &rec.faces {
                let face = &blk.faces[rface.face_index];
                if is_non_lightmapped_tool(&face.material) || is_water_material(&face.material) {
                    continue;
                }
                let (u_lux, v_lux) = face_luxel_dimensions(face, &rface.vertices);
                let limit = MAX_SOURCE_LUXELS_PER_FACE + LUXEL_EPS;
                if u_lux > limit || v_lux > limit {
                    block_flagged = true;
                    bad_faces += 1;
                    max_luxels = max_luxels.max(u_lux).max(v_lux);
                }
            }
            if block_flagged && seen_blocks.insert(blk.id.clone()) {
                bad_blocks.push(blk.id.clone());
            }
        }
    };

    inspect_blocks(&map.blocks);
    for ent in &map.entities {
        if !ent.blocks.is_empty() {
            inspect_blocks(&ent.blocks);
        }
    }

    if bad_blocks.is_empty() {
        return;
    }
    let block_count = bad_blocks.len();
    findings.push(CheckFinding {
        code: "face_exceeds_126_luxels".to_owned(),
        category: CheckCategory::SourceBudgets,
        severity: Severity::Error,
        message_en: format!(
            "{block_count} brush(es) ({bad_faces} face(s)) exceed VBSP's 126-luxel face limit (peak {max_luxels:.1} luxels) — run 1-click Optimize Lightmaps (64p)."
        ),
        message_de: format!(
            "{block_count} Block/Blöcke ({bad_faces} Fläche(n)) überschreiten das VBSP-Limit von 126 Luxeln (Spitze {max_luxels:.1} Luxel) — 1-Klick-Lightmap-Optimierung (64p) ausführen."
        ),
        target_ids: bad_blocks,
        fix: Some(SuggestedFix::OptimizeLightmaps64p),
    });
}

fn normalize_material(material: &str) -> String {
    material.trim().replace('\\', "/").to_ascii_lowercase()
}

fn is_non_lightmapped_tool(material: &str) -> bool {
    let norm = normalize_material(material);
    NON_LIGHTMAPPED_TOOLS.iter().any(|tok| norm.contains(tok))
}
