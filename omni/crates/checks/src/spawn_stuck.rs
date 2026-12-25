//! 3D-BVH spawn-stuck check against solid brushes, displacements, and `.phy` prop hulls.

use std::collections::BTreeSet;

use omni_map::{CheckContext, Map, find_stuck_spawns_3d_bvh};

use crate::model::{CheckCategory, CheckFinding, Severity};

/// Flags player spawn hulls (`32x32x72 HU`) intersecting solid map geometry or prop hulls.
pub(crate) fn check_spawn_stuck(map: &Map, ctx: &CheckContext, findings: &mut Vec<CheckFinding>) {
    let hits = find_stuck_spawns_3d_bvh(map, ctx);
    if hits.is_empty() {
        return;
    }

    let mut target_ids = Vec::new();
    let mut seen = BTreeSet::new();
    for hit in &hits {
        if seen.insert(hit.entity_id.as_str()) {
            target_ids.push(hit.entity_id.clone());
        }
    }

    let first = &hits[0];
    let count = target_ids.len();
    findings.push(CheckFinding {
        code: "spawn_stuck_in_geometry".to_owned(),
        category: CheckCategory::EmpiresRules,
        severity: Severity::Error,
        message_en: format!(
            "{count} player spawn(s) overlap solid geometry with the 32x32x72 HU infantry hull (first: `{}` blocked by `{}` [{kind}]).",
            first.entity_id,
            first.blocker_id,
            kind = first.blocker_kind
        ),
        message_de: format!(
            "{count} Spieler-Spawn(s) überlappen feste Geometrie mit der 32x32x72-HU-Infanterie-Hülle (zuerst: `{}` blockiert durch `{}` [{kind}]).",
            first.entity_id,
            first.blocker_id,
            kind = first.blocker_kind
        ),
        target_ids,
        fix: None,
    });
}
