//! Even valley sides for a channel that is cut through higher ground.
//!
//! A brush with a soft edge lets the ground rise through the whole hill within two or three points.
//! Where the channel runs across the grid, those points form jagged folds that throw dark shadows in
//! the game. A straight slope over more points has no folds.

use glam::DVec2;

use crate::disp_sculpt::{SculptBrushKind, SculptStrokeSpec, dist_to_segment_xy};
use crate::disp_stitch::collect_disp_snaps;
use crate::model::Block;
use crate::skybox_ring_geom::is_skybox_ring_block;

/// Widest valley side. What is still higher there keeps an edge.
const MAX_BANK_HU: f64 = 1536.0;
/// Ground this little above the slope is not worth a cut.
const TOLERANCE_HU: f64 = 1.0;

/// Shape of both sides of a valley.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValleyBank {
    /// Distance from the middle of the valley at which the sides begin.
    pub half_width_hu: f64,
    /// Height of the ground there.
    pub foot_z: f64,
    pub slope_deg: f64,
}

impl ValleyBank {
    fn rise(&self) -> f64 {
        let dir = DVec2::from_angle(self.slope_deg.clamp(1.0, 85.0).to_radians());
        dir.y / dir.x
    }

    fn height_at(&self, dist: f64) -> f64 {
        self.foot_z + self.rise() * (dist - self.half_width_hu).max(0.0)
    }
}

/// Strokes that cut the hills along `line` back to the slope of `bank`, without raising any ground.
/// Empty where nothing is higher than that slope.
///
/// Parts of the line stay out if their cut would take ground away inside one of the `keep` areas
/// (`min`, `max`), from a cave or from the landscape of the 3D skybox.
pub fn valley_bank_strokes(
    blocks: &[Block],
    line: &[DVec2],
    bank: ValleyBank,
    keep: &[(DVec2, DVec2)],
) -> Vec<SculptStrokeSpec> {
    let Some(&first) = line.first() else {
        return Vec::new();
    };
    let (lo, hi) = line
        .iter()
        .fold((first, first), |(a, b), &p| (a.min(p), b.max(p)));
    let max_reach = bank.half_width_hu + MAX_BANK_HU;
    let mut free = vec![true; line.len() - 1];
    let mut reach = 0.0f64;
    for snap in collect_disp_snaps(blocks, None, Some((lo, hi, max_reach))) {
        let fixed = snap.face_normal.z < 0.5 || is_skybox_ring_block(&blocks[snap.block_idx]);
        for &p in &snap.positions {
            let at = p.truncate();
            let kept = fixed
                || keep
                    .iter()
                    .any(|&(a, b)| at.cmpge(a).all() && at.cmple(b).all());
            for (free, seg) in free.iter_mut().zip(line.windows(2)) {
                let dist = dist_to_segment_xy(at, seg[0], seg[1]);
                if dist > max_reach || p.z <= bank.height_at(dist) + TOLERANCE_HU {
                    continue;
                }
                *free &= !kept;
                reach = reach.max(dist);
            }
        }
    }
    if reach <= 0.0 {
        return Vec::new();
    }
    // One step further than the last point above the slope, because a brush ends at its radius.
    let radius_hu = reach.max(bank.half_width_hu) + 64.0;
    let mut strokes = Vec::new();
    let mut start = 0;
    while start < free.len() {
        let len = free[start..].iter().take_while(|f| **f).count();
        if len > 0 {
            strokes.push(SculptStrokeSpec {
                brush: SculptBrushKind::Bank,
                samples: line[start..=start + len]
                    .iter()
                    .map(|p| [p.x, p.y, bank.foot_z])
                    .collect(),
                radius_hu,
                strength_hu: bank.height_at(radius_hu) - bank.foot_z,
                falloff: 1.0 - bank.half_width_hu / radius_hu,
                target_z: Some(bank.foot_z),
                target_ids: Vec::new(),
                brush_normal: None,
                target_alpha: None,
                biome_slope_deg: None,
            });
        }
        start += len + 1;
    }
    strokes
}
