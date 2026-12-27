//! Two overlapping `trigger_vphysics_motion` volumes drain the health of every Empires
//! vehicle inside both of them (measured: about 17 HP/s, commander included), even when
//! their filters exclude the vehicle. One shared field with a `filter_multi` is safe.

use omni_map::{Entity, Map};

use super::push_empires_finding;
use crate::empires::prop_ci;
use crate::model::{CheckFinding, Severity};

/// Overlap below this depth on any axis is treated as two fields that merely touch.
const MIN_OVERLAP_HU: f64 = 1.0;

pub(super) fn check_overlapping_motion_fields(map: &Map, findings: &mut Vec<CheckFinding>) {
    let fields: Vec<&Entity> = map
        .entities
        .iter()
        .filter(|ent| {
            ent.classname
                .trim()
                .eq_ignore_ascii_case("trigger_vphysics_motion")
                && prop_ci(ent, "StartDisabled").map(str::trim) != Some("1")
        })
        .collect();
    let mut ids: Vec<String> = Vec::new();
    for (index, a) in fields.iter().enumerate() {
        for b in &fields[index + 1..] {
            if share_space(a, b) {
                for id in [&a.id, &b.id] {
                    if !ids.contains(id) {
                        ids.push(id.clone());
                    }
                }
            }
        }
    }
    if ids.is_empty() {
        return;
    }
    let n = ids.len();
    push_empires_finding(
        findings,
        "vphysics_motion_overlap_trap",
        Severity::Warning,
        format!(
            "{n} trigger_vphysics_motion fields overlap. In Empires every vehicle inside two of them loses health all the time, even if their filters exclude it. Use one shared field with a filter_multi."
        ),
        format!(
            "{n} Felder vom Typ trigger_vphysics_motion liegen übereinander. In Empires verliert jedes Fahrzeug darin ständig Leben, auch wenn der Filter es ausschließt. Nimm ein gemeinsames Feld mit filter_multi."
        ),
        ids,
        None,
    );
}

fn share_space(a: &Entity, b: &Entity) -> bool {
    a.blocks
        .iter()
        .filter_map(|blk| blk.bounds().ok())
        .any(|p| {
            b.blocks
                .iter()
                .filter_map(|blk| blk.bounds().ok())
                .any(|q| (p.max.min(q.max) - p.min.max(q.min)).min_element() > MIN_OVERLAP_HU)
        })
}
