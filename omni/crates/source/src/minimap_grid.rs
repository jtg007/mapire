//! Compact `512×512` terrain/water analysis grid builder for [`crate::minimap_render`].
//!
//! Temporary vertical span buffers live strictly on the stack of [`build_analysis_grid`] and
//! are dropped immediately after tunnel extraction, keeping retained cache RAM around `~3.8 MiB`.

use glam::DVec3;
use omni_map::{Block, Map, is_water_material};

use crate::minimap_render::{BORDER_RGB, GRID_RES};
use crate::release::MinimapOverview;
use crate::release_skybox::PlayableGeometryFilter;

const MIN_TUNNEL_CLEARANCE_HU: f32 = 72.0;
const MAX_SPANS_PER_CELL: usize = 6;

#[derive(Clone, Copy, PartialEq, Eq)]
struct CellSpan {
    lo: i32,
    hi: i32,
}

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

struct SpanAccum {
    spans: Vec<[CellSpan; MAX_SPANS_PER_CELL]>,
    span_len: Vec<u8>,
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
        disp: bool,
    ) {
        if hi >= self.top_z[idx] {
            self.top_z[idx] = hi;
            self.top_rgb[idx] = col;
            self.has_solid[idx] = true;
            self.is_disp[idx] = disp;
        }
        self.min_z = self.min_z.min(hi);
        self.max_z = self.max_z.max(hi);
        accum.push_span(idx, lo, hi);
    }

    fn record_water(&mut self, idx: usize, hi: f32) {
        if hi >= self.water_z[idx] {
            self.water_z[idx] = hi;
            self.has_water[idx] = true;
        }
    }
}

impl SpanAccum {
    fn new() -> Self {
        let len = GRID_RES * GRID_RES;
        Self {
            spans: vec![[CellSpan { lo: 0, hi: 0 }; MAX_SPANS_PER_CELL]; len],
            span_len: vec![0; len],
        }
    }

    fn push_span(&mut self, idx: usize, lo_f: f32, hi_f: f32) {
        let lo = lo_f.floor() as i32;
        let hi = hi_f.ceil() as i32;
        if hi < lo {
            return;
        }
        let len = self.span_len[idx] as usize;
        let row = &mut self.spans[idx];
        for span in row.iter_mut().take(len) {
            if lo <= span.hi + 2 && hi >= span.lo - 2 {
                span.lo = span.lo.min(lo);
                span.hi = span.hi.max(hi);
                return;
            }
        }
        if len < MAX_SPANS_PER_CELL {
            row[len] = CellSpan { lo, hi };
            self.span_len[idx] = (len + 1) as u8;
        } else {
            let mut best = 0usize;
            let mut best_gap = i32::MAX;
            for (k, span) in row.iter().enumerate() {
                let gap = (lo - span.hi).max(span.lo - hi).max(0);
                if gap < best_gap {
                    best_gap = gap;
                    best = k;
                }
            }
            row[best].lo = row[best].lo.min(lo);
            row[best].hi = row[best].hi.max(hi);
        }
    }

    fn finalize_tunnels(&mut self, tunnel_out: &mut [bool]) {
        let min_gap = MIN_TUNNEL_CLEARANCE_HU as i32;
        for (idx, out) in tunnel_out.iter_mut().enumerate() {
            let mut len = self.span_len[idx] as usize;
            if len < 2 {
                continue;
            }
            let row = &mut self.spans[idx][..len];
            row.sort_unstable_by_key(|s| (s.lo, s.hi));
            let mut w = 0usize;
            for r in 1..len {
                if row[r].lo <= row[w].hi + 2 {
                    row[w].hi = row[w].hi.max(row[r].hi);
                } else {
                    w += 1;
                    row[w] = row[r];
                }
            }
            len = w + 1;
            *out = (0..len.saturating_sub(1)).any(|k| row[k + 1].lo - row[k].hi >= min_gap);
        }
    }
}

pub(crate) fn build_analysis_grid(
    map: &Map,
    overview: &MinimapOverview,
    filter: &PlayableGeometryFilter,
) -> AnalysisGrid {
    let mut grid = AnalysisGrid::new();
    let mut accum = SpanAccum::new();
    let min_x = overview.min_bounds_x;
    let north_y = overview.min_bounds_y;
    let span_x = (overview.max_bounds_x - min_x).max(1.0);
    let span_y = (north_y - overview.max_bounds_y).max(1.0);
    let world_to_cell = |wx: f64, wy: f64| -> (f64, f64) {
        (
            (wx - min_x) / span_x * GRID_RES as f64,
            (north_y - wy) / span_y * GRID_RES as f64,
        )
    };

    for (bi, blk) in map.blocks.iter().enumerate() {
        if !filter.excluded_world_blocks.contains(&bi) {
            rasterize_block(&mut grid, &mut accum, blk, world_to_cell);
        }
    }
    for (ei, ent) in map.entities.iter().enumerate() {
        if should_skip_brush_entity(&ent.classname) {
            continue;
        }
        for (bi, blk) in ent.blocks.iter().enumerate() {
            if !filter.excluded_entity_blocks.contains(&(ei, bi)) {
                rasterize_block(&mut grid, &mut accum, blk, world_to_cell);
            }
        }
    }
    accum.finalize_tunnels(&mut grid.tunnel);
    // `accum` (~12 MiB of vertical span buffers) drops here.
    grid
}

fn rasterize_block(
    grid: &mut AnalysisGrid,
    accum: &mut SpanAccum,
    blk: &Block,
    world_to_cell: impl Fn(f64, f64) -> (f64, f64),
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
        rasterize_displacements(grid, accum, blk, &world_to_cell);
        return;
    }
    let Ok(bounds) = blk.bounds() else {
        return;
    };
    let (u0, v0) = world_to_cell(bounds.min.x, bounds.max.y);
    let (u1, v1) = world_to_cell(bounds.max.x, bounds.min.y);
    if u1 < 0.0 || v1 < 0.0 || u0 >= GRID_RES as f64 || v0 >= GRID_RES as f64 {
        return;
    }
    let x0 = (u0.floor() as isize).clamp(0, (GRID_RES - 1) as isize) as usize;
    let x1 = (u1.ceil() as isize).clamp(0, (GRID_RES - 1) as isize) as usize;
    let y0 = (v0.floor() as isize).clamp(0, (GRID_RES - 1) as isize) as usize;
    let y1 = (v1.ceil() as isize).clamp(0, (GRID_RES - 1) as isize) as usize;
    let (lo, hi) = (bounds.min.z as f32, bounds.max.z as f32);
    if is_water_material(&top_mat) {
        for y in y0..=y1 {
            for x in x0..=x1 {
                grid.record_water(y * GRID_RES + x, hi);
            }
        }
    } else {
        let color = material_base_rgb(&top_mat);
        for y in y0..=y1 {
            for x in x0..=x1 {
                grid.record_solid(accum, y * GRID_RES + x, lo, hi, color, false);
            }
        }
    }
}

fn rasterize_displacements(
    grid: &mut AnalysisGrid,
    accum: &mut SpanAccum,
    blk: &Block,
    world_to_cell: &impl Fn(f64, f64) -> (f64, f64),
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
                    world_to_cell,
                );
                rasterize_tri(
                    grid,
                    accum,
                    [pos[i00], pos[i11], pos[i01]],
                    [a00, a11, a01],
                    pair,
                    world_to_cell,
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
    world_to_cell: &impl Fn(f64, f64) -> (f64, f64),
) {
    let [a, b, c] = pts;
    let (ax, ay) = world_to_cell(a.x, a.y);
    let (bx, by) = world_to_cell(b.x, b.y);
    let (cx, cy) = world_to_cell(c.x, c.y);
    let x0 = (ax.min(bx).min(cx).floor() as isize).clamp(0, (GRID_RES - 1) as isize) as usize;
    let x1 = (ax.max(bx).max(cx).ceil() as isize).clamp(0, (GRID_RES - 1) as isize) as usize;
    let y0 = (ay.min(by).min(cy).floor() as isize).clamp(0, (GRID_RES - 1) as isize) as usize;
    let y1 = (ay.max(by).max(cy).ceil() as isize).clamp(0, (GRID_RES - 1) as isize) as usize;
    let area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
    if area.abs() < 1e-6 {
        let z = ((a.z + b.z + c.z) / 3.0) as f32;
        let t = (alphas[0] + alphas[1] + alphas[2]) / 3.0;
        let col = blend_disp_rgb(pair, t, x0, y0);
        grid.record_solid(accum, y0 * GRID_RES + x0, z - 2.0, z + 2.0, col, true);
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
                grid.record_solid(accum, y * GRID_RES + x, z - 2.0, z + 2.0, col, true);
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

fn should_skip_brush_entity(classname: &str) -> bool {
    let c = classname.to_ascii_lowercase();
    c.starts_with("trigger_")
        || c.starts_with("func_areaportal")
        || c == "func_occluder"
        || c == "func_viscluster"
}

fn material_blend_pair(mat: &str) -> ([u8; 3], [u8; 3]) {
    let m = mat.to_ascii_lowercase();
    const PAIRS: &[(&str, [u8; 3], [u8; 3])] = &[
        ("alpine_grass_rock", [84, 114, 62], [118, 120, 122]),
        ("canyon_sandstone", [166, 126, 86], [136, 82, 58]),
        ("coast_sand_grass", [184, 170, 132], [88, 114, 66]),
        ("island_tropical", [196, 182, 138], [74, 112, 58]),
        ("mesa_terracotta", [168, 114, 78], [126, 68, 52]),
        ("fortress_alpine_granite", [96, 108, 82], [118, 122, 130]),
        ("blendrocksand008d", [196, 178, 128], [84, 78, 62]),
        ("blendsandgrass008a", [200, 182, 130], [92, 112, 52]),
        ("blend_grass_mud_003", [94, 122, 74], [112, 92, 72]),
        (
            "blend_colorado_cliff_dirt_pebbles",
            [190, 146, 108],
            [156, 106, 82],
        ),
        ("blendrockgrass004a", [84, 78, 62], [92, 112, 52]),
        ("blend_grass1_rock1", [86, 78, 72], [96, 104, 56]),
    ];
    if let Some(&(_, a, b)) = PAIRS.iter().find(|&&(p, _, _)| m.contains(p)) {
        return (a, b);
    }
    let stem = m.rsplit(['/', '\\']).next().unwrap_or(&m);
    if let Some(pos) = stem.find("blend") {
        const TOKENS: &[(&[u8], [u8; 3])] = &[
            (b"redrock", [144, 84, 58]),
            (b"concrete", [156, 158, 152]),
            (b"asphalt", [82, 86, 90]),
            (b"gravel", [128, 126, 120]),
            (b"grass", [90, 120, 68]),
            (b"cliff", [118, 114, 110]),
            (b"dirt", [150, 116, 82]),
            (b"sand", [184, 170, 132]),
            (b"snow", [206, 214, 222]),
            (b"rock", [118, 122, 128]),
            (b"road", [82, 86, 90]),
            (b"mud", [112, 92, 72]),
        ];
        let bytes = &stem.as_bytes()[pos + 5..];
        let (mut i, mut found) = (0usize, Vec::with_capacity(2));
        while i < bytes.len() && found.len() < 2 {
            match TOKENS.iter().find(|(t, _)| bytes[i..].starts_with(t)) {
                Some(&(tok, rgb)) => {
                    found.push(rgb);
                    i += tok.len();
                }
                None => i += 1,
            }
        }
        if !found.is_empty() {
            return (found[0], *found.get(1).unwrap_or(&found[0]));
        }
    }
    let c = material_base_rgb(&m);
    (c, c)
}

fn material_base_rgb(mat: &str) -> [u8; 3] {
    let m = mat.to_ascii_lowercase();
    let has = |ks: &[&str]| ks.iter().any(|k| m.contains(k));
    if has(&["redrock"]) {
        [144, 84, 58]
    } else if has(&["rock", "cliff", "gravel", "granite", "stone"]) {
        [118, 120, 122]
    } else if has(&["grass", "moss", "forest", "nature"]) {
        [98, 128, 86]
    } else if has(&["snow", "ice"]) {
        [206, 214, 222]
    } else if has(&["sand", "desert", "dust"]) {
        [176, 156, 120]
    } else if has(&["dirt", "mud", "soil"]) {
        [128, 106, 82]
    } else if has(&["asphalt", "road"]) {
        [82, 86, 90]
    } else if has(&["wood", "plank", "log"]) {
        [126, 96, 68]
    } else if has(&["concrete", "plaster", "brick", "roof", "metal", "steel"]) {
        [156, 158, 152]
    } else {
        [124, 122, 116]
    }
}
