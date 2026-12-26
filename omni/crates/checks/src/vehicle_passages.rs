//! Gaps between walls that are too narrow for heavy tanks.

use glam::DVec3;
use omni_map::{Aabb, Block, Map, block_has_displacement, sample_displacement_height_at};

use crate::model::{CheckCategory, CheckFinding, Severity};
use crate::vehicles_and_balance::SolidBox;

const HEAVY_TANK_WIDTH_MARGIN_HU: f64 = 240.0; // NF Heavy Tank 216 HU + 24 HU margin
/// Smaller blocks are no floor to drive on.
const MIN_FLOOR_HU: f64 = 256.0;
/// Walls that end higher above the floor do not stop a tank.
const MAX_GAP_BELOW_WALL_HU: f64 = 128.0;
/// Walls that rise less above the floor are steps.
const MIN_WALL_HU: f64 = 96.0;

/// Whether a vehicle can get between `a` and `b` at all: parts high up on a building or a machine
/// have no floor between them.
fn leads_over_ground(a: &Aabb, b: &Aabb, solids: &[SolidBox], terrain: &[Block]) -> bool {
    let middle = |a: (f64, f64), b: (f64, f64)| {
        let (lo, hi) = (a.0.max(b.0), a.1.min(b.1));
        0.5 * (lo + hi)
    };
    let x = middle((a.min.x, a.max.x), (b.min.x, b.max.x));
    let y = middle((a.min.y, a.max.y), (b.min.y, b.max.y));
    let lowest = a.min.z.max(b.min.z) - MAX_GAP_BELOW_WALL_HU;
    let highest = a.max.z.min(b.max.z) - MIN_WALL_HU;
    let is_floor = |z: f64| z >= lowest && z <= highest;
    let on_block = solids.iter().filter(|s| !s.is_sky).any(|s| {
        let (min, max, size): (DVec3, DVec3, DVec3) = (s.aabb.min, s.aabb.max, s.aabb.size());
        size.x.min(size.y) >= MIN_FLOOR_HU
            && x >= min.x
            && x <= max.x
            && y >= min.y
            && y <= max.y
            && is_floor(max.z)
    });
    on_block || sample_displacement_height_at(terrain, x, y, None).is_some_and(is_floor)
}

pub(crate) fn check_narrow_vehicle_passages(
    solids: &[SolidBox],
    map: &Map,
    findings: &mut Vec<CheckFinding>,
) {
    let has_commanders = map.entities.iter().any(|e| {
        e.classname.eq_ignore_ascii_case("emp_imp_commander")
            || e.classname.eq_ignore_ascii_case("emp_nf_commander")
    });
    if !has_commanders {
        return;
    }

    // Collect vertical interior wall-like solids (not skybox, not floor slabs).
    let walls: Vec<&SolidBox> = solids
        .iter()
        .filter(|s| {
            let sz = s.aabb.size();
            !s.is_sky && sz.z >= 96.0 && sz.x.min(sz.y) <= 128.0
        })
        .collect();

    let terrain: Vec<Block> = map
        .blocks
        .iter()
        .filter(|b| block_has_displacement(b))
        .cloned()
        .collect();
    let mut narrow_pairs = Vec::new();
    for i in 0..walls.len() {
        for j in (i + 1)..walls.len() {
            if walls[i].id == walls[j].id {
                continue;
            }
            let a = &walls[i].aabb;
            let b = &walls[j].aabb;
            let z_overlap = a.max.z.min(b.max.z) - a.min.z.max(b.min.z);
            if z_overlap < 96.0 {
                continue;
            }
            let x_gap = (b.min.x - a.max.x).max(a.min.x - b.max.x);
            let y_gap = (b.min.y - a.max.y).max(a.min.y - b.max.y);
            let x_overlap = a.max.x.min(b.max.x) - a.min.x.max(b.min.x);
            let y_overlap = a.max.y.min(b.max.y) - a.min.y.max(b.min.y);

            let narrow_x = x_gap > 16.0 && x_gap < HEAVY_TANK_WIDTH_MARGIN_HU && y_overlap > 32.0;
            let narrow_y = y_gap > 16.0 && y_gap < HEAVY_TANK_WIDTH_MARGIN_HU && x_overlap > 32.0;
            if (narrow_x || narrow_y) && leads_over_ground(a, b, solids, &terrain) {
                narrow_pairs.push(walls[i].id.clone());
                narrow_pairs.push(walls[j].id.clone());
                if narrow_pairs.len() >= 16 {
                    break;
                }
            }
        }
    }

    if !narrow_pairs.is_empty() {
        findings.push(CheckFinding {
            code: "narrow_vehicle_passage".to_owned(),
            category: CheckCategory::VehicleClearance,
            severity: Severity::Warning,
            message_en: format!(
                "Detected {} narrow wall gap(s) (< 240 HU) — NF/BE Heavy Tanks (216 HU wide) cannot pass through.",
                narrow_pairs.len() / 2
            ),
            message_de: format!(
                "{} enge Durchfahrt(en) (< 240 HU) erkannt — schwere Panzer (216 HU breit) passen hier nicht durch.",
                narrow_pairs.len() / 2
            ),
            target_ids: narrow_pairs,
            fix: None,
        });
    }
}
