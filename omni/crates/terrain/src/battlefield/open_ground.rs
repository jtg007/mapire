//! Finds open ground and slopes on terrain that comes from a picture, so that forests and rocks
//! find the same natural places as on planned battlefields.

use glam::DVec2;

use super::carve::Around;
use crate::heightfield::HeightField;
use crate::landscape::{RampCorridorSpec, point_to_segment};

/// From this slope on, ground counts as the side of a hill.
const SIDE_SLOPE_DEG: f64 = 24.0;

pub(crate) fn around_of_ground(hf: &HeightField, corridors: &[RampCorridorSpec]) -> Vec<Around> {
    let (w, h) = (hf.width, hf.height);
    let steep: Vec<bool> = (0..w * h)
        .map(|i| {
            let p = hf.grid_to_world(i % w, i / w);
            hf.sample_slope_deg(p.x, p.y) > SIDE_SLOPE_DEG
        })
        .collect();
    let to_side = distances(hf, |i| steep[i]);
    let to_open = distances(hf, |i| !steep[i]);
    (0..w * h)
        .map(|i| {
            let p = hf.grid_to_world(i % w, i / w);
            let lane = corridors
                .iter()
                .map(|c| {
                    let (a, b) = (DVec2::from_array(c.start), DVec2::from_array(c.end));
                    point_to_segment(p, a, b).0 - c.width_hu * 0.5
                })
                .fold(f64::INFINITY, f64::min);
            Around {
                valley: if steep[i] { to_open[i] } else { -to_side[i] },
                lane,
                floor: hf.heights[i],
            }
        })
        .collect()
}

/// Distance of every point to the nearest marked one.
fn distances(hf: &HeightField, marked: impl Fn(usize) -> bool) -> Vec<f64> {
    let (w, h) = (hf.width, hf.height);
    let cell = hf.cell_size();
    let far = (hf.world_max - hf.world_min).length();
    let mut d: Vec<f64> = (0..w * h)
        .map(|i| if marked(i) { 0.0 } else { far })
        .collect();
    let near = [
        (-1isize, 0isize, cell.x),
        (0, -1, cell.y),
        (-1, -1, cell.length()),
        (1, -1, cell.length()),
    ];
    // Once from the south-west and once back from the north-east.
    for back in [false, true] {
        for k in 0..w * h {
            let i = if back { w * h - 1 - k } else { k };
            let (x, y) = ((i % w) as isize, (i / w) as isize);
            for (dx, dy, step) in near {
                let (dx, dy) = if back { (-dx, -dy) } else { (dx, dy) };
                let (nx, ny) = (x + dx, y + dy);
                if nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize {
                    d[i] = d[i].min(d[ny as usize * w + nx as usize] + step);
                }
            }
        }
    }
    d
}
