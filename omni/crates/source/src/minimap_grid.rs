//! Compact `512×512` terrain/water analysis grid builder for [`crate::minimap_render`].
//!
//! Temporary vertical span buffers live strictly on the stack of [`build_analysis_grid`] and
//! are dropped immediately after tunnel extraction, keeping retained cache RAM around `~3.8 MiB`.

use glam::{DVec2, DVec3};
use omni_map::{Aabb, Block, Entity, Map, is_water_material};

use crate::minimap_colors::{material_base_rgb, material_blend_pair};
use crate::minimap_render::{BORDER_RGB, GRID_RES};
use crate::minimap_spans::{CellSpan, SpanAccum};
use crate::release::MinimapOverview;
use crate::release_skybox::PlayableGeometryFilter;

const MOST_ROOFS: usize = 2;

pub(crate) struct AnalysisGrid {
    pub(crate) has_solid: Vec<bool>,
    pub(crate) is_disp: Vec<bool>,
    pub(crate) top_z: Vec<f32>,
    pub(crate) top_rgb: Vec<[u8; 3]>,
    pub(crate) has_water: Vec<bool>,
    pub(crate) water_z: Vec<f32>,
    pub(crate) tunnel: Vec<bool>,
    pub(crate) min_z: f32,
    pub(crate) max_z: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SolidKind {
    Brush,
    /// Terrain that players stand on.
    Ground,
    /// Terrain that faces down, such as the ceiling of a cave.
    Ceiling,
    /// Part of a door or machine: no roof over a passage.
    MovingPart,
}

/// Maps world positions to cells of the grid; row 0 is the northern edge.
struct CellFrame {
    min_x: f64,
    north_y: f64,
    span: DVec2,
    half_cell: DVec2,
}

impl CellFrame {
    fn new(overview: &MinimapOverview) -> Self {
        let span = DVec2::new(
            (overview.max_bounds_x - overview.min_bounds_x).max(1.0),
            (overview.min_bounds_y - overview.max_bounds_y).max(1.0),
        );
        Self {
            min_x: overview.min_bounds_x,
            north_y: overview.min_bounds_y,
            span,
            half_cell: span / (2 * GRID_RES) as f64,
        }
    }

    fn to_cell(&self, x: f64, y: f64) -> (f64, f64) {
        (
            (x - self.min_x) / self.span.x * GRID_RES as f64,
            (self.north_y - y) / self.span.y * GRID_RES as f64,
        )
    }

    fn middle(&self, x: usize, y: usize) -> DVec2 {
        let cell = 2.0 * self.half_cell;
        DVec2::new(
            self.min_x + (x as f64 + 0.5) * cell.x,
            self.north_y - (y as f64 + 0.5) * cell.y,
        )
    }
}

impl AnalysisGrid {
    fn new() -> Self {
        let len = GRID_RES * GRID_RES;
        Self {
            has_solid: vec![false; len],
            is_disp: vec![false; len],
            top_z: vec![f32::NEG_INFINITY; len],
            top_rgb: vec![BORDER_RGB; len],
            has_water: vec![false; len],
            water_z: vec![f32::NEG_INFINITY; len],
            tunnel: vec![false; len],
            min_z: f32::INFINITY,
            max_z: f32::NEG_INFINITY,
        }
    }

    fn record_solid(
        &mut self,
        accum: &mut SpanAccum,
        idx: usize,
        lo: f32,
        hi: f32,
        col: [u8; 3],
        kind: SolidKind,
    ) {
        if accum.is_lifted(idx, lo) {
            return;
        }
        if hi >= self.top_z[idx] {
            self.top_z[idx] = hi;
            self.top_rgb[idx] = col;
            self.has_solid[idx] = true;
            self.is_disp[idx] = matches!(kind, SolidKind::Ground | SolidKind::Ceiling);
        }
        self.min_z = self.min_z.min(hi);
        self.max_z = self.max_z.max(hi);
        let span = CellSpan {
            lo: lo.floor() as i32,
            hi: hi.ceil() as i32,
            ceiling: matches!(kind, SolidKind::Brush | SolidKind::Ceiling),
            ground: kind == SolidKind::Ground,
        };
        accum.push_span(idx, span);
    }

    fn record_water(&mut self, idx: usize, hi: f32) {
        if hi >= self.water_z[idx] {
            self.water_z[idx] = hi;
            self.has_water[idx] = true;
        }
    }
}

pub(crate) fn build_analysis_grid(
    map: &Map,
    overview: &MinimapOverview,
    filter: &PlayableGeometryFilter,
) -> AnalysisGrid {
    let mut accum = SpanAccum::new();
    let mut grid = rasterize_map(map, &mut accum, overview, filter);
    // A ceiling can hang below the roof, so there may be more than one to lift.
    for _ in 0..MOST_ROOFS {
        if !accum.lift_roofs(&grid.has_solid) {
            break;
        }
        grid = rasterize_map(map, &mut accum, overview, filter);
    }
    grid
}

fn rasterize_map(
    map: &Map,
    accum: &mut SpanAccum,
    overview: &MinimapOverview,
    filter: &PlayableGeometryFilter,
) -> AnalysisGrid {
    let mut grid = AnalysisGrid::new();
    let frame = CellFrame::new(overview);
    for (bi, blk) in map.blocks.iter().enumerate() {
        if !filter.excluded_world_blocks.contains(&bi) {
            rasterize_block(&mut grid, accum, blk, &frame, true);
        }
    }
    for (ei, ent) in map.entities.iter().enumerate() {
        if should_skip_brush_entity(&ent.classname) {
            continue;
        }
        let still = !is_moving_part(ent);
        for (bi, blk) in ent.blocks.iter().enumerate() {
            if !filter.excluded_entity_blocks.contains(&(ei, bi)) {
                rasterize_block(&mut grid, accum, blk, &frame, still);
            }
        }
    }
    accum.finalize_tunnels(&mut grid.tunnel);
    grid
}

fn rasterize_block(
    grid: &mut AnalysisGrid,
    accum: &mut SpanAccum,
    blk: &Block,
    frame: &CellFrame,
    still: bool,
) {
    let top_mat = blk
        .faces
        .iter()
        .max_by(|a, b| a.plane.normal.z.total_cmp(&b.plane.normal.z))
        .map(|f| f.material.to_ascii_lowercase())
        .unwrap_or_default();
    if is_skipped_tool_material(&top_mat) {
        return;
    }
    if blk.faces.iter().any(|f| f.displacement.is_some()) {
        rasterize_displacements(grid, accum, blk, frame);
        return;
    }
    let Ok(bounds) = blk.bounds() else {
        return;
    };
    let (u0, v0) = frame.to_cell(bounds.min.x, bounds.max.y);
    let (u1, v1) = frame.to_cell(bounds.max.x, bounds.min.y);
    if u1 < 0.0 || v1 < 0.0 || u0 >= GRID_RES as f64 || v0 >= GRID_RES as f64 {
        return;
    }
    let x0 = (u0.floor() as isize).clamp(0, (GRID_RES - 1) as isize) as usize;
    let x1 = (u1.ceil() as isize).clamp(0, (GRID_RES - 1) as isize) as usize;
    let y0 = (v0.floor() as isize).clamp(0, (GRID_RES - 1) as isize) as usize;
    let y1 = (v1.ceil() as isize).clamp(0, (GRID_RES - 1) as isize) as usize;
    let is_water = is_water_material(&top_mat);
    let color = material_base_rgb(&top_mat);
    let kind = if still {
        SolidKind::Brush
    } else {
        SolidKind::MovingPart
    };
    for y in y0..=y1 {
        for x in x0..=x1 {
            let Some((lo, hi)) = column_through(blk, &bounds, frame, x, y) else {
                continue;
            };
            let idx = y * GRID_RES + x;
            if is_water {
                grid.record_water(idx, hi as f32);
            } else {
                grid.record_solid(accum, idx, lo as f32, hi as f32, color, kind);
            }
        }
    }
}

/// Lowest and highest point of a block in the middle of a cell; `None` beside the block. Upright
/// sides count for every cell they touch, so that thin walls never get gaps.
fn column_through(
    blk: &Block,
    bounds: &Aabb,
    frame: &CellFrame,
    x: usize,
    y: usize,
) -> Option<(f64, f64)> {
    let middle = frame.middle(x, y);
    let p = middle.clamp(bounds.min.truncate(), bounds.max.truncate());
    if (p - middle).abs().cmpgt(frame.half_cell).any() {
        return None;
    }
    let (mut lo, mut hi) = (bounds.min.z, bounds.max.z);
    for plane in blk.faces.iter().map(|f| &f.plane) {
        let side = plane.normal.truncate();
        let room = plane.distance - side.dot(p);
        if plane.normal.z.abs() < 0.05 {
            if room < -side.abs().dot(frame.half_cell) {
                return None;
            }
        } else if plane.normal.z > 0.0 {
            hi = hi.min(room / plane.normal.z);
        } else {
            lo = lo.max(room / plane.normal.z);
        }
    }
    (lo <= hi).then_some((lo, hi))
}

fn rasterize_displacements(
    grid: &mut AnalysisGrid,
    accum: &mut SpanAccum,
    blk: &Block,
    frame: &CellFrame,
) {
    let Ok(rec) = blk.reconstruct() else {
        return;
    };
    for rf in &rec.faces {
        let Some(face) = blk.faces.get(rf.face_index) else {
            continue;
        };
        let Some(disp) = face.displacement.as_ref() else {
            continue;
        };
        if is_skipped_tool_material(&face.material) {
            continue;
        }
        let pair = material_blend_pair(&face.material);
        let faces_down = rf.normal_out.z < -0.05;
        let Some((pos, _)) = disp.eval_world_positions(&rf.vertices, rf.normal_out) else {
            continue;
        };
        let alpha_at = |i: usize| {
            let a = disp.alphas.get(i).copied().unwrap_or(0.0) / 255.0;
            if a.is_finite() {
                a.clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        let s = disp.side();
        for r in 0..s.saturating_sub(1) {
            for c in 0..s.saturating_sub(1) {
                let (i00, i10) = (r * s + c, r * s + c + 1);
                let (i01, i11) = ((r + 1) * s + c, (r + 1) * s + c + 1);
                let (a00, a10, a01, a11) =
                    (alpha_at(i00), alpha_at(i10), alpha_at(i01), alpha_at(i11));
                rasterize_tri(
                    grid,
                    accum,
                    [pos[i00], pos[i10], pos[i11]],
                    [a00, a10, a11],
                    pair,
                    faces_down,
                    frame,
                );
                rasterize_tri(
                    grid,
                    accum,
                    [pos[i00], pos[i11], pos[i01]],
                    [a00, a11, a01],
                    pair,
                    faces_down,
                    frame,
                );
            }
        }
    }
}

fn rasterize_tri(
    grid: &mut AnalysisGrid,
    accum: &mut SpanAccum,
    pts: [DVec3; 3],
    alphas: [f32; 3],
    pair: ([u8; 3], [u8; 3]),
    faces_down: bool,
    frame: &CellFrame,
) {
    let [a, b, c] = pts;
    let kind = if faces_down {
        SolidKind::Ceiling
    } else {
        SolidKind::Ground
    };
    let (ax, ay) = frame.to_cell(a.x, a.y);
    let (bx, by) = frame.to_cell(b.x, b.y);
    let (cx, cy) = frame.to_cell(c.x, c.y);
    let x0 = (ax.min(bx).min(cx).floor() as isize).clamp(0, (GRID_RES - 1) as isize) as usize;
    let x1 = (ax.max(bx).max(cx).ceil() as isize).clamp(0, (GRID_RES - 1) as isize) as usize;
    let y0 = (ay.min(by).min(cy).floor() as isize).clamp(0, (GRID_RES - 1) as isize) as usize;
    let y1 = (ay.max(by).max(cy).ceil() as isize).clamp(0, (GRID_RES - 1) as isize) as usize;
    let area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
    if area.abs() < 1e-6 {
        let z = ((a.z + b.z + c.z) / 3.0) as f32;
        let t = (alphas[0] + alphas[1] + alphas[2]) / 3.0;
        let col = blend_disp_rgb(pair, t, x0, y0);
        grid.record_solid(accum, y0 * GRID_RES + x0, z - 2.0, z + 2.0, col, kind);
        return;
    }
    let inv = 1.0 / area;
    for y in y0..=y1 {
        let py = y as f64 + 0.5;
        for x in x0..=x1 {
            let px = x as f64 + 0.5;
            let w0 = ((bx - px) * (cy - py) - (cx - px) * (by - py)) * inv;
            let w1 = ((cx - px) * (ay - py) - (ax - px) * (cy - py)) * inv;
            let w2 = 1.0 - w0 - w1;
            if w0 >= -0.05 && w1 >= -0.05 && w2 >= -0.05 {
                let z = (w0 * a.z + w1 * b.z + w2 * c.z) as f32;
                let t = w0 as f32 * alphas[0] + w1 as f32 * alphas[1] + w2 as f32 * alphas[2];
                let col = blend_disp_rgb(pair, t, x, y);
                grid.record_solid(accum, y * GRID_RES + x, z - 2.0, z + 2.0, col, kind);
            }
        }
    }
}

/// 2-pass separable radius-5 box filter strictly over `is_disp && has_solid` cells to remove
/// Power-3 triangle-diagonal facets while keeping architectural brush walls/roofs razor-sharp.
pub(crate) fn compute_smooth_disp_z(grid: &AnalysisGrid) -> Vec<f32> {
    let hi = (GRID_RES - 1) as isize;
    let box_pass = |src: &[f32], horiz: bool| {
        let mut out = src.to_vec();
        for y in 0..GRID_RES {
            for x in 0..GRID_RES {
                let idx = y * GRID_RES + x;
                if !grid.is_disp[idx] || !grid.has_solid[idx] {
                    continue;
                }
                let (mut sum, mut cnt) = (0.0f64, 0u32);
                for d in -5isize..=5 {
                    let ni = if horiz {
                        y * GRID_RES + (x as isize + d).clamp(0, hi) as usize
                    } else {
                        (y as isize + d).clamp(0, hi) as usize * GRID_RES + x
                    };
                    if grid.is_disp[ni] && grid.has_solid[ni] && src[ni].is_finite() {
                        sum += f64::from(src[ni]);
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    out[idx] = (sum / f64::from(cnt)) as f32;
                }
            }
        }
        out
    };
    let mut z = grid.top_z.clone();
    for _ in 0..2 {
        z = box_pass(&z, true);
        z = box_pass(&z, false);
    }
    z
}

/// Fast separable 5-tap (radius 4 cells) mean elevation over solid cells for canyon/ridge AO.
pub(crate) fn compute_local_mean_z(grid: &AnalysisGrid, z_src: &[f32]) -> Vec<f32> {
    let (n, hi, taps) = (
        GRID_RES * GRID_RES,
        (GRID_RES - 1) as isize,
        [-4, -2, 0, 2, 4],
    );
    let tap = |src: &[f32], i: usize, horiz: bool, solid: bool| {
        let (x, y, mut s, mut k) = ((i % GRID_RES) as isize, (i / GRID_RES) as isize, 0f32, 0u32);
        for d in taps {
            let j = if horiz {
                y * GRID_RES as isize + (x + d).clamp(0, hi)
            } else {
                (y + d).clamp(0, hi) * GRID_RES as isize + x
            } as usize;
            if (!solid || grid.has_solid[j]) && src[j].is_finite() {
                s += src[j];
                k += 1;
            }
        }
        if k > 0 { s / k as f32 } else { f32::NAN }
    };
    let h: Vec<f32> = (0..n).map(|i| tap(z_src, i, true, true)).collect();
    (0..n)
        .map(|i| {
            let v = tap(&h, i, false, false);
            if v.is_finite() { v } else { z_src[i] }
        })
        .collect()
}

#[inline]
fn blend_disp_rgb(pair: ([u8; 3], [u8; 3]), alpha: f32, x: usize, y: usize) -> [u8; 3] {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B9) ^ (y as u32).wrapping_mul(0x85EB_CA6B);
    h = (h ^ (h >> 16)).wrapping_mul(0xC2B2_AE35);
    let grain = ((h ^ (h >> 16)) % 9) as i16 - 4;
    let t = alpha.clamp(0.0, 1.0);
    [0, 1, 2].map(|c| {
        let v = pair.0[c] as f32 * (1.0 - t) + pair.1[c] as f32 * t;
        (v.round() as i16 + grain).clamp(0, 255) as u8
    })
}

fn is_skipped_tool_material(mat: &str) -> bool {
    let m = mat.to_ascii_lowercase();
    const SKIP: &[&str] = &[
        "skybox",
        "trigger",
        "clip",
        "hint",
        "skip",
        "areaportal",
        "invisible",
        "blocklight",
        "blockbullets",
        "fog",
        "nodraw",
    ];
    m.starts_with("tools/") && SKIP.iter().any(|k| m.contains(k))
}

/// Doors, and brushes that hang on something that moves.
fn is_moving_part(ent: &Entity) -> bool {
    const MOVES: [&str; 5] = [
        "func_door",
        "func_rot",
        "func_movelinear",
        "func_tracktrain",
        "momentary_",
    ];
    let class = ent.classname.to_ascii_lowercase();
    let hangs =
        |(k, v): (&String, &String)| k.eq_ignore_ascii_case("parentname") && !v.trim().is_empty();
    MOVES.iter().any(|m| class.starts_with(m)) || ent.properties.iter().any(hangs)
}

fn should_skip_brush_entity(classname: &str) -> bool {
    let c = classname.to_ascii_lowercase();
    c.starts_with("trigger_")
        || c.starts_with("func_areaportal")
        || c == "func_occluder"
        || c == "func_viscluster"
}
