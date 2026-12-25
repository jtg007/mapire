//! Solid ground below the terrain: one sealing slab, and below the land of maps with a sea a fill
//! up to the water level.
//!
//! Every differently high block multiplies the work of VVIS, so there are only a few large boxes.
//! They sit on the 1024 HU grid on which VBSP cuts every map anyway. Without the fill the sea
//! would go on below the land and double the number of visibility areas.

use glam::{DVec2, DVec3};
use omni_map::{Block, TERRAIN_FILL_PREFIX, TERRAIN_SEAL_NAME};

use crate::heightfield::HeightField;

const CELL_HU: f64 = 1024.0;
/// Ground that must remain above the fill.
const COVER_HU: f64 = 16.0;

/// Builds the sealing slab below the terrain and the fill below dry land.
pub(crate) fn terrain_base(
    hf: &HeightField,
    seal_depth_hu: f64,
    water_z: Option<f64>,
) -> Result<Vec<Block>, String> {
    let (lowest, _) = hf.min_max_height();
    let snap = |z: f64| (z / 16.0).floor() * 16.0;
    let top = snap(lowest - 16.0);
    let bottom = snap(lowest - seal_depth_hu.max(64.0)).min(top - 16.0);
    let nodraw = |name: String, a: DVec3, b: DVec3| {
        Block::from_aabb(name.clone(), a, b, "TOOLS/TOOLSNODRAW")
            .map(|mut block| {
                block.name = Some(name);
                block
            })
            .map_err(|e| e.to_string())
    };
    let mut blocks = vec![nodraw(
        TERRAIN_SEAL_NAME.to_owned(),
        hf.world_min.extend(bottom),
        hf.world_max.extend(top),
    )?];

    let Some(water_z) = water_z.filter(|w| *w > top + 16.0) else {
        return Ok(blocks);
    };

    let first = (hf.world_min / CELL_HU).floor();
    let count = (hf.world_max / CELL_HU).ceil() - first;
    let (cols, rows) = (count.x as usize, count.y as usize);
    let cell = |x: usize, y: usize| {
        let a = (first + DVec2::new(x as f64, y as f64)) * CELL_HU;
        let b = a + DVec2::splat(CELL_HU);
        (a.max(hf.world_min), b.min(hf.world_max))
    };
    let mut dry: Vec<bool> = (0..cols * rows)
        .map(|i| {
            let (a, b) = cell(i % cols, i / cols);
            hf.height_range(a, b).0 >= water_z + COVER_HU
        })
        .collect();
    for y0 in 0..rows {
        for x0 in 0..cols {
            if !dry[y0 * cols + x0] {
                continue;
            }
            let mut x1 = x0 + 1;
            while x1 < cols && dry[y0 * cols + x1] {
                x1 += 1;
            }
            let mut y1 = y0 + 1;
            while y1 < rows && (x0..x1).all(|x| dry[y1 * cols + x]) {
                y1 += 1;
            }
            for y in y0..y1 {
                dry[y * cols + x0..y * cols + x1].fill(false);
            }
            blocks.push(nodraw(
                format!("{TERRAIN_FILL_PREFIX}{}", blocks.len()),
                cell(x0, y0).0.extend(top),
                cell(x1 - 1, y1 - 1).1.extend(water_z),
            )?);
        }
    }
    Ok(blocks)
}
