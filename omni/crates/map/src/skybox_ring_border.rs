//! Cached playable-border height/alpha sampling, periodic circular-Gaussian macro perimeter
//! profiles, open-sea edge & coastline detection, and clustered 1:16 conifer-grove placement.

use glam::{DVec2, DVec3};

use crate::blend_layers::{BlendLayers, blend_layers};
use crate::disp_grid::sanitize_face_normal;
use crate::model::{Block, Entity, format_origin};
use crate::skybox_ring::{SKYBOX_RING_TAG_KEY, SKYBOX_RING_TAG_VAL};
use crate::skybox_ring_field::SkyboxField;
use crate::skybox_ring_geom::{BLOCK_PREFIX, SKYBOX_SCALE};
use crate::skybox_ring_noise::{SKYBOX_CARD_MODELS, SKYBOX_TREE_MODELS, SkyboxBiome, hash2};
use crate::terrain_palette::{TerrainLayer, terrain_material};

pub(crate) const PERIM_BINS: usize = 128;
const MAX_SKYBOX_TREES: usize = 220;

pub(crate) struct BorderPatch {
    pub(crate) lo: DVec2,
    pub(crate) hi: DVec2,
    pub(crate) side: usize,
    pub(crate) p00: DVec2,
    pub(crate) e_c: DVec2,
    pub(crate) e_r: DVec2,
    pub(crate) positions: Vec<DVec3>,
    pub(crate) rock_alphas: Vec<f32>,
}

/// Open-ocean edges around the playable footprint (`[south, north, west, east]`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct OpenSeaEdges {
    pub(crate) south: bool,
    pub(crate) north: bool,
    pub(crate) west: bool,
    pub(crate) east: bool,
    /// Fraction `[0, 1]` of the 360° playable perimeter at or below water elevation.
    pub(crate) wet_fraction: f64,
}

impl OpenSeaEdges {
    pub(crate) fn any(self) -> bool {
        self.south || self.north || self.west || self.east || self.wet_fraction >= 0.08
    }

    pub(crate) fn all_four(self) -> bool {
        self.wet_fraction >= 0.90
            || (self.south && self.north && self.west && self.east && self.wet_fraction >= 0.78)
    }
}

pub(crate) fn extract_border_patches(
    disp_blocks: &[Block],
    w_min: DVec2,
    w_max: DVec2,
    margin: f64,
) -> (Vec<BorderPatch>, Vec<f64>) {
    let mut patches = Vec::new();
    let mut all_zs = Vec::new();
    for blk in disp_blocks {
        let Ok(rec) = blk.reconstruct() else {
            continue;
        };
        let bb = rec.bounds;
        let touches = bb.min.x <= w_min.x + margin
            || bb.max.x >= w_max.x - margin
            || bb.min.y <= w_min.y + margin
            || bb.max.y >= w_max.y - margin;
        if !touches {
            continue;
        }
        for rf in &rec.faces {
            let Some(face) = blk.faces.get(rf.face_index) else {
                continue;
            };
            let Some(grid) = face.displacement.as_ref() else {
                continue;
            };
            let face_n = sanitize_face_normal(rf.normal_out);
            let Some((positions, _)) = grid.eval_world_positions(&rf.vertices, face_n) else {
                continue;
            };
            let (mut lo, mut hi) = (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY));
            for p in &positions {
                lo = lo.min(p.truncate());
                hi = hi.max(p.truncate());
                all_zs.push(p.z);
            }
            let rock_alphas = grid
                .alphas
                .iter()
                .map(|&a| playable_rock_fraction(&face.material, a))
                .collect();
            let side = grid.side();
            let p00 = positions[0].truncate();
            let e_c = positions[side - 1].truncate() - p00;
            let e_r = positions[(side - 1) * side].truncate() - p00;
            patches.push(BorderPatch {
                lo,
                hi,
                side,
                p00,
                e_c,
                e_r,
                positions,
                rock_alphas,
            });
        }
    }
    (patches, all_zs)
}

pub(crate) fn sample_patches_z_rock(
    patches: &[BorderPatch],
    w_min: DVec2,
    w_max: DVec2,
    fallback_z: f64,
    wx: f64,
    wy: f64,
) -> (f64, f32) {
    if patches.is_empty() {
        return (fallback_z, 0.0);
    }
    let cx = wx.clamp(w_min.x + 1.0, w_max.x - 1.0);
    let cy = wy.clamp(w_min.y + 1.0, w_max.y - 1.0);
    let pt = DVec2::new(cx, cy);
    let mut best: Option<(f64, f32)> = None;
    for p in patches {
        if cx < p.lo.x - 1.0 || cx > p.hi.x + 1.0 || cy < p.lo.y - 1.0 || cy > p.hi.y + 1.0 {
            continue;
        }
        let s = p.side;
        let test_cell = |r: usize, c: usize, best: &mut Option<(f64, f32)>| -> bool {
            let (i00, i10, i01, i11) = (
                r * s + c,
                r * s + c + 1,
                (r + 1) * s + c,
                (r + 1) * s + c + 1,
            );
            let tris = if ((r + c) & 1) == 0 {
                [(i00, i10, i11), (i00, i11, i01)]
            } else {
                [(i00, i10, i01), (i10, i11, i01)]
            };
            let mut hit_any = false;
            for (a, b, d) in tris {
                if let Some(hit) = bary_z_rock(
                    pt,
                    p.positions[a],
                    p.positions[b],
                    p.positions[d],
                    p.rock_alphas[a],
                    p.rock_alphas[b],
                    p.rock_alphas[d],
                ) {
                    hit_any = true;
                    if best.is_none_or(|(cz, _)| hit.0 > cz) {
                        *best = Some(hit);
                    }
                }
            }
            hit_any
        };
        // Fast O(1) cell lookup via the patch's 2x2 affine corner frame; falls back to full scan
        // only on strongly non-planar overhangs.
        let det = p.e_c.x * p.e_r.y - p.e_r.x * p.e_c.y;
        let mut found_in_fast = false;
        if det.abs() > 1e-6 {
            let rel = pt - p.p00;
            let uc = (rel.x * p.e_r.y - p.e_r.x * rel.y) / det;
            let ur = (p.e_c.x * rel.y - rel.x * p.e_c.y) / det;
            let c0 = ((uc * (s - 1) as f64).floor() as isize).clamp(0, (s - 2) as isize) as usize;
            let r0 = ((ur * (s - 1) as f64).floor() as isize).clamp(0, (s - 2) as isize) as usize;
            if test_cell(r0, c0, &mut best) {
                found_in_fast = true;
            } else {
                for r in r0.saturating_sub(1)..=(r0 + 1).min(s - 2) {
                    for c in c0.saturating_sub(1)..=(c0 + 1).min(s - 2) {
                        if (r != r0 || c != c0) && test_cell(r, c, &mut best) {
                            found_in_fast = true;
                        }
                    }
                }
            }
        }
        if !found_in_fast {
            for r in 0..(s - 1) {
                for c in 0..(s - 1) {
                    test_cell(r, c, &mut best);
                }
            }
        }
    }
    best.unwrap_or((fallback_z, 0.0))
}

/// Detects open-ocean sectors along the playable perimeter (supports full 360° islands, single
/// edges, diagonal corner coastlines like Empires `Coast`, and coastal bays).
pub(crate) fn detect_open_sea(
    raw_perim: &[f64],
    patches: &[BorderPatch],
    w_min: DVec2,
    w_max: DVec2,
    fallback_z: f64,
    wz: f64,
) -> (OpenSeaEdges, Vec<f64>) {
    const N: usize = 24;
    let sample_z =
        |wx: f64, wy: f64| sample_patches_z_rock(patches, w_min, w_max, fallback_z, wx, wy).0;
    let edge_wet_ratio = |edge: u8| -> f64 {
        let mut wet = 0usize;
        for i in 0..=N {
            let t = i as f64 / N as f64;
            let (wx, wy) = match edge {
                0 => (w_min.x + (w_max.x - w_min.x) * t, w_min.y),
                1 => (w_min.x + (w_max.x - w_min.x) * t, w_max.y),
                2 => (w_min.x, w_min.y + (w_max.y - w_min.y) * t),
                _ => (w_max.x, w_min.y + (w_max.y - w_min.y) * t),
            };
            if sample_z(wx, wy) <= wz + 16.0 {
                wet += 1;
            }
        }
        wet as f64 / (N + 1) as f64
    };
    let raw_wet: Vec<f64> = raw_perim
        .iter()
        .map(|&z| if z <= wz + 16.0 { 1.0 } else { 0.0 })
        .collect();
    let wet_bins = raw_wet.iter().filter(|&&w| w > 0.5).count();
    let wet_fraction = wet_bins as f64 / raw_wet.len().max(1) as f64;
    let sea = OpenSeaEdges {
        south: edge_wet_ratio(0) >= 0.18,
        north: edge_wet_ratio(1) >= 0.18,
        west: edge_wet_ratio(2) >= 0.18,
        east: edge_wet_ratio(3) >= 0.18,
        wet_fraction,
    };
    if !sea.any() || wet_bins < 6 {
        return (OpenSeaEdges::default(), vec![0.0; raw_perim.len()]);
    }
    let smooth_mask = circular_gaussian(&raw_wet, 4.0);
    (sea, smooth_mask)
}

/// Generates clustered 1:16-scale conifer `prop_static` groves in gentle dry valleys/foothills.
pub(crate) fn build_clustered_skybox_trees(field: &SkyboxField, sky_origin: DVec3) -> Vec<Entity> {
    if !field.biome.has_conifers() {
        return Vec::new();
    }
    let max_tree_z = field.anchor_border_z + 0.34 * field.ridge_height_hu;
    let max_dist = 5600.0;
    let min_dist = 360.0;
    let mut out = Vec::new();
    let mut placed_xy: Vec<DVec2> = Vec::with_capacity(MAX_SKYBOX_TREES);

    for g in 0..48i64 {
        if out.len() >= MAX_SKYBOX_TREES {
            break;
        }
        let ang =
            (g as f64 / 48.0) * std::f64::consts::TAU + (hash2(g, 11, field.seed) - 0.5) * 0.14;
        let dist = min_dist + hash2(g, 23, field.seed) * (max_dist - min_dist);
        let dir = DVec2::from_angle(ang);
        let border_scale = 1.0 / dir.x.abs().max(dir.y.abs()).max(1e-6);
        let bx = field.center_xy.x + dir.x * border_scale * field.half_xy.x;
        let by = field.center_xy.y + dir.y * border_scale * field.half_xy.y;
        let gx = bx + dir.x * dist;
        let gy = by + dir.y * dist;
        if !is_good_tree_site(field, gx, gy, max_tree_z) {
            continue;
        }
        let cluster_n = 4 + (hash2(g, 37, field.seed) * 5.0) as i64;
        for k in 0..cluster_n {
            if out.len() >= MAX_SKYBOX_TREES {
                break;
            }
            let ka = hash2(g * 17 + k, 41, field.seed) * std::f64::consts::TAU;
            let kr = 140.0 + hash2(g * 17 + k, 53, field.seed) * 720.0;
            let off = DVec2::from_angle(ka) * kr;
            let tx = gx + off.x;
            let ty = gy + off.y;
            if placed_xy
                .iter()
                .any(|p| p.distance_squared(DVec2::new(tx, ty)) < 170.0 * 170.0)
            {
                continue;
            }
            if !is_good_tree_site(field, tx, ty, max_tree_z) {
                continue;
            }
            let s = field.eval(tx, ty, false);
            let models = if s.dist_out < 1900.0 {
                SKYBOX_TREE_MODELS
            } else {
                SKYBOX_CARD_MODELS
            };
            let m_idx =
                (hash2(g * 31 + k, 67, field.seed) * models.len() as f64) as usize % models.len();
            let yaw = (hash2(g * 31 + k, 79, field.seed) * 360.0).round();
            let ox = sky_origin.x + tx / SKYBOX_SCALE;
            let oy = sky_origin.y + ty / SKYBOX_SCALE;
            let oz = sky_origin.z + s.world_z / SKYBOX_SCALE - 1.5;
            let id = format!("{BLOCK_PREFIX}tree_{}", out.len());
            out.push(
                Entity::point(id, "prop_static")
                    .with_property("model", models[m_idx])
                    .with_property("origin", format_origin(DVec3::new(ox, oy, oz)))
                    .with_property("angles", format!("0 {yaw:.0} 0"))
                    .with_property("skin", "0")
                    .with_property("solid", "0")
                    .with_property("fademindist", "1500")
                    .with_property("fademaxdist", "1750")
                    .with_property("disableshadows", "1")
                    .with_property("disableselfshadowing", "1")
                    .with_property("ignorenormals", "1")
                    .with_property(SKYBOX_RING_TAG_KEY, SKYBOX_RING_TAG_VAL),
            );
            placed_xy.push(DVec2::new(tx, ty));
        }
    }
    out
}

fn is_good_tree_site(field: &SkyboxField, wx: f64, wy: f64, max_tree_z: f64) -> bool {
    let s = field.eval(wx, wy, false);
    if s.dist_out < 300.0 || s.sea_w > 0.15 || s.world_z > max_tree_z {
        return false;
    }
    if let Some(wz) = field.water_z
        && s.world_z < wz + 72.0
    {
        return false;
    }
    let step = 320.0;
    let zx1 = field.eval(wx + step, wy, false).world_z;
    let zx0 = field.eval(wx - step, wy, false).world_z;
    let zy1 = field.eval(wx, wy + step, false).world_z;
    let zy0 = field.eval(wx, wy - step, false).world_z;
    let slope = (((zx1 - zx0) / (2.0 * step)).hypot((zy1 - zy0) / (2.0 * step))).abs();
    let conv = s.world_z - 0.25 * (zx1 + zx0 + zy1 + zy0);
    slope <= 0.38 && conv <= 18.0
}

pub(crate) fn derive_seed(w_min: DVec2, w_max: DVec2, biome: SkyboxBiome) -> u64 {
    let a = (w_min.x.round() as i64 as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
    let b = (w_max.y.round() as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    a ^ b ^ (biome as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ 0xA5A5_5A5A
}

pub(crate) fn fill_periodic_gaps(arr: &[f64], valid: &[bool]) -> Vec<f64> {
    let idxs: Vec<usize> = valid
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| v.then_some(i))
        .collect();
    if idxs.is_empty() || idxs.len() == arr.len() {
        return arr.to_vec();
    }
    let n = arr.len();
    let mut out = vec![0.0; n];
    for (i, slot) in out.iter_mut().enumerate() {
        if valid[i] {
            *slot = arr[i];
            continue;
        }
        let (mut prev_d, mut prev_v) = (n + 1, arr[idxs[0]]);
        let (mut next_d, mut next_v) = (n + 1, arr[idxs[0]]);
        for &vi in &idxs {
            let back = (i + n - vi) % n;
            if back > 0 && back < prev_d {
                prev_d = back;
                prev_v = arr[vi];
            }
            let fwd = (vi + n - i) % n;
            if fwd > 0 && fwd < next_d {
                next_d = fwd;
                next_v = arr[vi];
            }
        }
        let frac = prev_d as f64 / (prev_d + next_d).max(1) as f64;
        *slot = prev_v * (1.0 - frac) + next_v * frac;
    }
    out
}

pub(crate) fn circular_gaussian(arr: &[f64], sigma: f64) -> Vec<f64> {
    let n = arr.len();
    if n < 3 || sigma <= 0.0 {
        return arr.to_vec();
    }
    let r = ((3.0 * sigma).ceil() as usize).min(n / 2);
    let mut weights = Vec::with_capacity(2 * r + 1);
    let mut w_sum = 0.0;
    for d in -(r as isize)..=(r as isize) {
        let w = (-0.5 * (d as f64 / sigma).powi(2)).exp();
        weights.push(w);
        w_sum += w;
    }
    let mut out = vec![0.0; n];
    for (i, slot) in out.iter_mut().enumerate() {
        let mut acc = 0.0;
        for (k, &w) in weights.iter().enumerate() {
            let d = k as isize - r as isize;
            let idx = (i as isize + d).rem_euclid(n as isize) as usize;
            acc += arr[idx] * w;
        }
        *slot = acc / w_sum;
    }
    out
}

fn playable_rock_fraction(material: &str, alpha: f32) -> f32 {
    let a = (alpha / 255.0).clamp(0.0, 1.0);
    if let Some(tm) = terrain_material(material) {
        return match tm.layer {
            TerrainLayer::Rock => a,
            TerrainLayer::Snow => a.max(0.65),
            TerrainLayer::Path | TerrainLayer::Sand => 0.0,
        };
    }
    match blend_layers(material) {
        BlendLayers::GroundThenRock => a,
        BlendLayers::RockThenGround => 1.0 - a,
        BlendLayers::SandThenGrass => 0.0,
    }
}

fn bary_z_rock(
    pt: DVec2,
    p0: DVec3,
    p1: DVec3,
    p2: DVec3,
    r0: f32,
    r1: f32,
    r2: f32,
) -> Option<(f64, f32)> {
    let v0 = DVec2::new(p1.x - p0.x, p1.y - p0.y);
    let v1 = DVec2::new(p2.x - p0.x, p2.y - p0.y);
    let v2 = pt - DVec2::new(p0.x, p0.y);
    let denom = v0.x * v1.y - v1.x * v0.y;
    if denom.abs() < 1e-9 {
        return None;
    }
    let inv = 1.0 / denom;
    let u = (v2.x * v1.y - v1.x * v2.y) * inv;
    let v = (v0.x * v2.y - v2.x * v0.y) * inv;
    let w = 1.0 - u - v;
    if u >= -1e-4 && v >= -1e-4 && w >= -1e-4 {
        let z = w * p0.z + u * p1.z + v * p2.z;
        let rock = (w as f32 * r0 + u as f32 * r1 + v as f32 * r2).clamp(0.0, 1.0);
        Some((z, rock))
    } else {
        None
    }
}
