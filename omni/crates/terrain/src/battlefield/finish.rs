//! Last steps on the carved terrain: exact fairness, soft valley floors and drivable grades.

use super::carve::Around;
use super::frame::{Frame, for_rows, lerp, smooth};
use crate::heightfield::HeightField;

/// Steepest slope of the valley floor (rise over run, about 17°).
const FLOOR_GRADE: f64 = 0.30;
/// Steepest slope inside the kept-free lanes (about 12°).
const LANE_GRADE: f64 = 0.21;

/// Averages every point with its counterpart, so both teams get exactly the same ground.
pub(crate) fn make_fair(hf: &mut HeightField, frame: Frame) {
    let (w, h) = (hf.width, hf.height);
    for gy in 0..h {
        for gx in 0..w {
            let (px, py) = frame.partner_cell(gx, gy, w, h);
            if (py, px) > (gy, gx) {
                let mean = (hf.get(gx, gy) + hf.get(px, py)) * 0.5;
                hf.set(gx, gy, mean);
                hf.set(px, py, mean);
            }
        }
    }
}

/// Rounds the valley floor and leaves the rock walls crisp.
pub(crate) fn soften_floor(hf: &mut HeightField, around: &[Around], scale: f64, passes: usize) {
    for _ in 0..passes {
        let field = &*hf;
        let heights = for_rows(field.height, |gy| {
            (0..field.width)
                .map(|gx| {
                    let i = gy * field.width + gx;
                    let z = field.heights[i];
                    let share = lerp(
                        0.12,
                        0.9,
                        smooth(260.0 * scale, -120.0 * scale, around[i].valley),
                    );
                    let (x0, x1) = (gx.saturating_sub(1), (gx + 1).min(field.width - 1));
                    let (y0, y1) = (gy.saturating_sub(1), (gy + 1).min(field.height - 1));
                    let mut sum = z * 4.0;
                    for (x, y, k) in [
                        (x0, gy, 2.0),
                        (x1, gy, 2.0),
                        (gx, y0, 2.0),
                        (gx, y1, 2.0),
                        (x0, y0, 1.0),
                        (x1, y0, 1.0),
                        (x0, y1, 1.0),
                        (x1, y1, 1.0),
                    ] {
                        sum += field.get(x, y) * k;
                    }
                    lerp(z, sum / 16.0, share)
                })
                .collect()
        });
        hf.heights = heights;
    }
}

/// Spreads steep steps inside the valley over their surroundings until tanks can drive everywhere
/// on the floor.
pub(crate) fn limit_floor_grades(hf: &mut HeightField, around: &[Around]) {
    let cell = hf.cell_size();
    let (w, h) = (hf.width, hf.height);
    let limit = |a: &Around, b: &Around, run: f64| {
        let worst = a.valley.max(b.valley);
        if worst > 0.0 {
            return None;
        }
        let lane = a.lane.max(b.lane) <= 0.0;
        Some(run * if lane { LANE_GRADE } else { FLOOR_GRADE })
    };
    for _ in 0..60 {
        let mut moved = 0.0f64;
        for gy in 0..h {
            for gx in 0..w {
                let i = gy * w + gx;
                for (j, run) in [
                    (gx + 1 < w).then(|| (i + 1, cell.x)),
                    (gy + 1 < h).then(|| (i + w, cell.y)),
                ]
                .into_iter()
                .flatten()
                {
                    let Some(allowed) = limit(&around[i], &around[j], run) else {
                        continue;
                    };
                    let dz = hf.heights[j] - hf.heights[i];
                    let excess = dz.abs() - allowed;
                    if excess > 0.0 {
                        let step = excess * 0.5 * dz.signum();
                        hf.heights[i] += step;
                        hf.heights[j] -= step;
                        moved = moved.max(excess);
                    }
                }
            }
        }
        if moved < 0.5 {
            break;
        }
    }
}
