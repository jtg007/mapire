//! Valley choke-point vertical hint curtain planner and VIS height-plane scoring helpers.

use std::collections::VecDeque;

use glam::DVec2;

use crate::hill_blockers::HillArea;
use crate::map_opt_vis::{CELL_HU, CHOKE_HINT_PREFIX, OptCells, VisPassConfig};
use crate::model::Block;
use crate::polygon_decomp::extrude_convex_ccw_xy;
use crate::skybox_ring_geom::snap_down_16;
use crate::vis_helpers::{TOOL_HINT, TOOL_SKIP};

const MIN_HEADROOM_HU: f64 = 256.0;
const TREE_HU: f64 = 512.0;
const PLANE_STEP_HU: f64 = 64.0;

pub(crate) fn plan_auto_choke_hints(
    cells: &OptCells,
    area: &HillArea,
    solid: &[bool],
    plane_z: f64,
    cfg: &VisPassConfig,
) -> Vec<Block> {
    let comp = label_solid_components(solid, cells.cols, cells.rows);
    let max_cells = ((cfg.max_choke_span_hu.clamp(256.0, 4096.0)) / CELL_HU).floor() as usize;
    let mut candidates: Vec<(usize, DVec2, DVec2, f64)> = Vec::new();

    for y in 1..cells.rows.saturating_sub(1) {
        let mut x = 0usize;
        while x < cells.cols {
            if comp[y * cells.cols + x] != 0 {
                let left_c = comp[y * cells.cols + x];
                let mut x2 = x + 1;
                while x2 < cells.cols && comp[y * cells.cols + x2] == 0 {
                    x2 += 1;
                }
                let gap = x2.saturating_sub(x + 1);
                if x2 < cells.cols
                    && gap >= 1
                    && gap <= max_cells
                    && comp[y * cells.cols + x2] != left_c
                {
                    let min_z = ((x + 1)..x2)
                        .map(|gx| cells.range[y * cells.cols + gx].0)
                        .filter(|z| z.is_finite())
                        .fold(f64::INFINITY, f64::min);
                    if min_z.is_finite() && plane_z - min_z >= 96.0 {
                        candidates.push((
                            gap,
                            cells.cell_center(x, y, area),
                            cells.cell_center(x2, y, area),
                            min_z,
                        ));
                    }
                }
                x = x2;
            } else {
                x += 1;
            }
        }
    }
    for x in 1..cells.cols.saturating_sub(1) {
        let mut y = 0usize;
        while y < cells.rows {
            if comp[y * cells.cols + x] != 0 {
                let bot_c = comp[y * cells.cols + x];
                let mut y2 = y + 1;
                while y2 < cells.rows && comp[y2 * cells.cols + x] == 0 {
                    y2 += 1;
                }
                let gap = y2.saturating_sub(y + 1);
                if y2 < cells.rows
                    && gap >= 1
                    && gap <= max_cells
                    && comp[y2 * cells.cols + x] != bot_c
                {
                    let min_z = ((y + 1)..y2)
                        .map(|gy| cells.range[gy * cells.cols + x].0)
                        .filter(|z| z.is_finite())
                        .fold(f64::INFINITY, f64::min);
                    if min_z.is_finite() && plane_z - min_z >= 96.0 {
                        candidates.push((
                            gap,
                            cells.cell_center(x, y, area),
                            cells.cell_center(x, y2, area),
                            min_z,
                        ));
                    }
                }
                y = y2;
            } else {
                y += 1;
            }
        }
    }
    candidates.sort_by_key(|c| c.0);
    let mut kept_centers: Vec<DVec2> = Vec::new();
    let mut out = Vec::new();
    let max_out = cfg.max_auto_choke_hints.clamp(1, 32);
    for (_, a, b, min_z) in candidates {
        if out.len() >= max_out {
            break;
        }
        let mid = (a + b) * 0.5;
        if kept_centers
            .iter()
            .any(|p| p.distance_squared(mid) < 768.0 * 768.0)
        {
            continue;
        }
        let d = b - a;
        let len = d.length();
        if len < 64.0 {
            continue;
        }
        let right = DVec2::new(d.y / len, -d.x / len);
        let pts = [
            a + right * 8.0,
            b + right * 8.0,
            b - right * 8.0,
            a - right * 8.0,
        ];
        let name = format!("{CHOKE_HINT_PREFIX}{}", out.len());
        if let Ok(mut blk) =
            extrude_convex_ccw_xy(&name, &pts, snap_down_16(min_z - 16.0), plane_z, TOOL_SKIP)
        {
            blk.name = Some(name);
            for f in &mut blk.faces {
                if f.plane.normal.truncate().dot(right) > 0.9 {
                    f.material = TOOL_HINT.to_owned();
                    break;
                }
            }
            kept_centers.push(mid);
            out.push(blk);
        }
    }
    out
}

fn label_solid_components(solid: &[bool], cols: usize, rows: usize) -> Vec<u32> {
    let mut comp = vec![0u32; cols * rows];
    let mut next = 0u32;
    let mut q = VecDeque::new();
    for i in 0..solid.len() {
        if !solid[i] || comp[i] != 0 {
            continue;
        }
        next += 1;
        comp[i] = next;
        q.push_back(i);
        while let Some(cur) = q.pop_front() {
            let (cx, cy) = (cur % cols, cur / cols);
            for (nx, ny) in [
                (cx.wrapping_sub(1), cy),
                (cx + 1, cy),
                (cx, cy.wrapping_sub(1)),
                (cx, cy + 1),
            ] {
                if nx < cols && ny < rows {
                    let ni = ny * cols + nx;
                    if solid[ni] && comp[ni] == 0 {
                        comp[ni] = next;
                        q.push_back(ni);
                    }
                }
            }
        }
    }
    comp
}

pub(crate) fn bsp_aligned_edges(lo: f64, hi: f64, step: f64) -> Vec<f64> {
    let mut edges = vec![lo];
    let mut x = (lo / step).floor() * step + step;
    while x < hi - 256.0 {
        if x > lo + 256.0 {
            edges.push(x);
        }
        x += step;
    }
    edges.push(hi);
    edges
}

pub(crate) fn solid_mask(cells: &OptCells, plane_z: f64, cover: f64) -> Vec<bool> {
    cells
        .range
        .iter()
        .map(|(low, _)| *low >= plane_z + cover)
        .collect()
}

pub(crate) fn mark_existing_cores(
    cells: &OptCells,
    area: &HillArea,
    cores: &[&Block],
    mask: &mut [bool],
) {
    let aabbs: Vec<_> = cores.iter().filter_map(|b| b.bounds().ok()).collect();
    for (i, slot) in mask.iter_mut().enumerate() {
        let (x, y) = (i % cells.cols, i / cells.cols);
        let p = cells.cell_center(x, y, area);
        if aabbs
            .iter()
            .any(|c| p.x > c.min.x && p.x < c.max.x && p.y > c.min.y && p.y < c.max.y)
        {
            *slot = true;
        }
    }
}

pub(crate) fn best_plane_z(cells: &OptCells, area: &HillArea, cover: f64) -> Option<f64> {
    let mut lows: Vec<f64> = cells
        .range
        .iter()
        .map(|r| r.0)
        .filter(|z| z.is_finite())
        .collect();
    lows.sort_by(f64::total_cmp);
    let (lowest, highest) = (*lows.first()?, *lows.last()?);
    let mut best = (0.0_f64, None);
    let mut z =
        ((lowest.max(area.play_z) + MIN_HEADROOM_HU) / PLANE_STEP_HU).ceil() * PLANE_STEP_HU;
    while z + cover <= highest && z + 256.0 < area.sky_z {
        let solid = solid_mask(cells, z, cover);
        let b = hidden_pair_share(cells, &solid, z);
        if b > best.0 {
            best = (b, Some(z));
        }
        z += PLANE_STEP_HU;
    }
    best.1
}

pub(crate) fn hidden_pair_share(cells: &OptCells, solid: &[bool], plane_z: f64) -> f64 {
    let step = cells.cols.max(cells.rows).div_ceil(16).max(1);
    let open: Vec<_> = (step / 2..cells.rows)
        .step_by(step)
        .flat_map(|y| (step / 2..cells.cols).step_by(step).map(move |x| (x, y)))
        .filter(|&(x, y)| !solid[y * cells.cols + x])
        .map(|(x, y)| (x, y, plane_z - cells.range[y * cells.cols + x].1))
        .collect();
    let mut hidden = 0.0;
    for (i, &(ax, ay, ra)) in open.iter().enumerate() {
        for &(bx, by, rb) in &open[i + 1..] {
            if ra < MIN_HEADROOM_HU * 0.5 || rb < MIN_HEADROOM_HU * 0.5 {
                continue;
            }
            let steps = ax.abs_diff(bx).max(ay.abs_diff(by)).max(1);
            let blocked = (1..steps).any(|s| {
                let cx = (ax * (steps - s) + bx * s + steps / 2) / steps;
                let cy = (ay * (steps - s) + by * s + steps / 2) / steps;
                solid[cy * cells.cols + cx]
            });
            if blocked {
                hidden += (ra.min(rb) / TREE_HU).min(1.0);
            }
        }
    }
    let pairs = open.len() * open.len().saturating_sub(1) / 2;
    if pairs == 0 {
        0.0
    } else {
        hidden / pairs as f64
    }
}
