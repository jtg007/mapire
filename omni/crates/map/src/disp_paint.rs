//! 3D displacement alpha painting, slope-aware multi-biome blending, and 3D cave/overhang carving.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::{DVec2, DVec3};

use crate::disp_grid::clean_alpha;
use crate::disp_qhull::{cell_tris, would_foldback};
use crate::disp_sculpt::brush_falloff;
use crate::disp_stitch::{DispPatchSnap, collect_disp_snaps};
use crate::model::Block;

const DEFAULT_BIOME_SLOPE_DEG: f64 = 32.0;
const BIOME_BAND_HALF_DEG: f64 = 8.0;
const MAX_CAVE_OFFSET_HU: f64 = 1024.0;
pub(crate) const ALPHA_SEAM_TOL_3D_HU: f64 = 0.75;
const ALPHA_CHANGE_EPS: f32 = 1e-4;

type SpatialLookup3d = BTreeMap<(i64, i64, i64), Vec<(usize, usize)>>;

/// Paints or smooths vertex `alphas` (`0.0..=255.0`) using true 3D segment distance so painting
/// works on ground, vertical cave walls, and ceilings. `target_alpha < 0.0` smooths across seams.
#[allow(clippy::too_many_arguments)]
pub fn apply_alpha_paint_sample(
    blocks: &mut [Block],
    center: DVec3,
    prev_sample: Option<DVec3>,
    radius_hu: f64,
    strength_hu: f64,
    falloff: f64,
    target_alpha: Option<f32>,
    target_ids: &[String],
) -> Vec<(String, usize)> {
    let Some((snaps, a, b, falloff)) = prepare_3d_sample(
        blocks,
        center,
        prev_sample,
        radius_hu,
        strength_hu,
        falloff,
        target_ids,
    ) else {
        return Vec::new();
    };
    let is_smooth = target_alpha.is_some_and(|v| v.is_finite() && v < 0.0);
    let goal = target_alpha
        .filter(|v| v.is_finite())
        .map_or(255.0, |v| v.clamp(0.0, 255.0));
    let rate = (strength_hu.abs() / 64.0).clamp(0.05, 1.0);
    let all_alphas: Vec<Vec<f32>> = snaps.iter().map(|s| read_snap_alphas(blocks, s)).collect();
    let lookup = is_smooth.then(|| build_base_lookup_3d(&snaps));
    let mut affected = BTreeSet::new();
    for (si, snap) in snaps.iter().enumerate().filter(|(_, s)| s.is_target) {
        let s = snap.side;
        let mut next = all_alphas[si].clone();
        let mut touched = false;
        for r in 0..s {
            for c in 0..s {
                let i = r * s + c;
                let w = sample_weight(snap.positions[i], a, b, radius_hu, falloff);
                if w <= 1e-9 {
                    continue;
                }
                let cur = all_alphas[si][i];
                let desired = if is_smooth {
                    avg_neighbor_alpha(&snaps, &all_alphas, si, r, c, lookup.as_ref().unwrap())
                        .unwrap_or(cur)
                } else {
                    goal
                };
                let upd = clean_alpha(cur + (desired - cur) * ((rate * w) as f32));
                if (upd - cur).abs() > ALPHA_CHANGE_EPS {
                    next[i] = upd;
                    touched = true;
                }
            }
        }
        if touched && write_back_alphas(blocks, snap, &next) > 0 {
            affected.insert((blocks[snap.block_idx].id.clone(), snap.face_idx));
        }
    }
    affected.into_iter().collect()
}

/// Cross-tile 3D alpha smoothing helper (`target_alpha = Some(-1.0)`).
#[allow(clippy::too_many_arguments)]
pub fn smooth_alpha_sample(
    blocks: &mut [Block],
    center: DVec3,
    prev_sample: Option<DVec3>,
    radius_hu: f64,
    strength_hu: f64,
    falloff: f64,
    target_ids: &[String],
) -> Vec<(String, usize)> {
    apply_alpha_paint_sample(
        blocks,
        center,
        prev_sample,
        radius_hu,
        strength_hu,
        falloff,
        Some(-1.0),
        target_ids,
    )
}

/// Slope-aware biome alpha painter using `glam` libm `atan2(hypot(n.x, n.y), |n.z|)` relative to
/// `biome_slope_deg` (default `32°`, `±8°` smoothstep band) to blend vertex alphas `0..=255`.
#[allow(clippy::too_many_arguments)]
pub fn apply_multi_biome_sample(
    blocks: &mut [Block],
    center: DVec3,
    prev_sample: Option<DVec3>,
    radius_hu: f64,
    strength_hu: f64,
    falloff: f64,
    biome_slope_deg: Option<f64>,
    target_ids: &[String],
) -> Vec<(String, usize)> {
    let Some((snaps, a, b, falloff)) = prepare_3d_sample(
        blocks,
        center,
        prev_sample,
        radius_hu,
        strength_hu,
        falloff,
        target_ids,
    ) else {
        return Vec::new();
    };
    let thr = biome_slope_deg
        .filter(|d| d.is_finite())
        .unwrap_or(DEFAULT_BIOME_SLOPE_DEG)
        .clamp(1.0, 89.0);
    let (lo, hi) = (
        (thr - BIOME_BAND_HALF_DEG).max(0.0),
        (thr + BIOME_BAND_HALF_DEG).min(90.0),
    );
    let span = (hi - lo).max(1e-6);
    let rate = (strength_hu.abs() / 64.0).clamp(0.05, 1.0);
    let mut affected = BTreeSet::new();
    for snap in snaps.iter().filter(|s| s.is_target) {
        let cur_alphas = read_snap_alphas(blocks, snap);
        let v_normals = compute_vertex_normals(&snap.positions, snap.side, snap.face_normal);
        let mut next = cur_alphas.clone();
        let mut touched = false;
        for (i, &p) in snap.positions.iter().enumerate() {
            let w = sample_weight(p, a, b, radius_hu, falloff);
            if w <= 1e-9 {
                continue;
            }
            let t = ((slope_degrees(v_normals[i]) - lo) / span).clamp(0.0, 1.0);
            let target = (t * t * (3.0 - 2.0 * t) * 255.0) as f32;
            let cur = cur_alphas[i];
            let upd = clean_alpha(cur + (target - cur) * ((rate * w) as f32));
            if (upd - cur).abs() > ALPHA_CHANGE_EPS {
                next[i] = upd;
                touched = true;
            }
        }
        if touched && write_back_alphas(blocks, snap, &next) > 0 {
            affected.insert((blocks[snap.block_idx].id.clone(), snap.face_idx));
        }
    }
    affected.into_iter().collect()
}

/// True 3D spherical-distance sculpting along `-dir * strength_hu * w` (clamped `<= 1024 HU` from
/// base quad with neighbor-foldback guard so carved caves/overhangs remain valid for `qhull`).
#[allow(clippy::too_many_arguments)]
pub fn apply_cave_carve_sample(
    blocks: &mut [Block],
    center: DVec3,
    prev_sample: Option<DVec3>,
    radius_hu: f64,
    strength_hu: f64,
    falloff: f64,
    brush_normal: Option<DVec3>,
    target_ids: &[String],
) -> Vec<(String, usize)> {
    let Some((snaps, a, b, falloff)) = prepare_3d_sample(
        blocks,
        center,
        prev_sample,
        radius_hu,
        strength_hu,
        falloff,
        target_ids,
    ) else {
        return Vec::new();
    };
    let explicit = brush_normal
        .filter(|n| n.is_finite() && n.length_squared() > 1e-9)
        .map(DVec3::normalize);
    let mut affected = BTreeSet::new();
    for snap in snaps.iter().filter(|s| s.is_target) {
        let dir = explicit.unwrap_or_else(|| snap.face_normal.normalize_or_zero());
        if dir.length_squared() < 0.25 {
            continue;
        }
        let s = snap.side;
        let mut next = snap.positions.clone();
        let mut touched = false;
        for r in 0..s {
            for c in 0..s {
                let i = r * s + c;
                let p = snap.positions[i];
                let w = sample_weight(p, a, b, radius_hu, falloff);
                if w <= 1e-9 {
                    continue;
                }
                let bp = snap.base_positions[i];
                let delta = -dir * (strength_hu * w);
                for scale in [1.0, 0.5, 0.25, 0.125] {
                    let mut cand = p + delta * scale;
                    let off = cand - bp;
                    let len = off.length();
                    if len.is_finite() && len > MAX_CAVE_OFFSET_HU {
                        cand = bp + (off / len) * MAX_CAVE_OFFSET_HU;
                    }
                    if cand.is_finite()
                        && cand.distance_squared(p) > 1e-18
                        && !would_foldback(&snap.positions, &next, s, r, c, cand)
                    {
                        next[i] = cand;
                        touched = true;
                        break;
                    }
                }
            }
        }
        if touched && snap.write_back_changed(blocks, &next) > 0 {
            affected.insert((blocks[snap.block_idx].id.clone(), snap.face_idx));
        }
    }
    affected.into_iter().collect()
}

fn prepare_3d_sample(
    blocks: &[Block],
    center: DVec3,
    prev_sample: Option<DVec3>,
    radius_hu: f64,
    strength_hu: f64,
    falloff: f64,
    target_ids: &[String],
) -> Option<(Vec<DispPatchSnap>, DVec3, DVec3, f64)> {
    if !center.is_finite()
        || !radius_hu.is_finite()
        || radius_hu <= 1e-6
        || !strength_hu.is_finite()
        || strength_hu.abs() < 1e-9
    {
        return None;
    }
    let falloff = if falloff.is_finite() {
        falloff.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let prev = prev_sample.filter(|p| p.is_finite()).unwrap_or(center);
    let filter: Option<BTreeSet<&str>> =
        (!target_ids.is_empty()).then(|| target_ids.iter().map(String::as_str).collect());
    let snaps = collect_disp_snaps(
        blocks,
        filter.as_ref(),
        Some((
            center.min(prev).truncate(),
            center.max(prev).truncate(),
            radius_hu + 4.0,
        )),
    );
    (!snaps.is_empty()).then_some((snaps, prev, center, falloff))
}

#[inline]
fn sample_weight(p: DVec3, a: DVec3, b: DVec3, radius_hu: f64, falloff: f64) -> f64 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    let d = if len_sq < 1e-9 {
        p.distance(a)
    } else {
        p.distance(a + ab * ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0))
    };
    if d > radius_hu {
        0.0
    } else {
        brush_falloff(d, radius_hu, falloff)
    }
}

#[inline]
pub(crate) fn xyz_bucket(p: DVec3) -> (i64, i64, i64) {
    (p.x.round() as i64, p.y.round() as i64, p.z.round() as i64)
}

#[inline]
pub(crate) fn base_pts_match_3d(a: DVec3, b: DVec3) -> bool {
    a.distance_squared(b) <= ALPHA_SEAM_TOL_3D_HU * ALPHA_SEAM_TOL_3D_HU
}

pub(crate) fn read_snap_alphas(blocks: &[Block], snap: &DispPatchSnap) -> Vec<f32> {
    blocks[snap.block_idx].faces[snap.face_idx]
        .displacement
        .as_ref()
        .map(|g| g.alphas.iter().map(|&a| clean_alpha(a)).collect())
        .unwrap_or_else(|| vec![0.0; snap.side * snap.side])
}

pub(crate) fn write_back_alphas(blocks: &mut [Block], snap: &DispPatchSnap, next: &[f32]) -> usize {
    let Some(disp) = blocks[snap.block_idx].faces[snap.face_idx]
        .displacement
        .as_ref()
    else {
        return 0;
    };
    let changed: Vec<(usize, f32)> = disp
        .alphas
        .iter()
        .zip(next.iter())
        .enumerate()
        .filter_map(|(i, (&a, &b))| {
            let cb = clean_alpha(b);
            ((cb - clean_alpha(a)).abs() > ALPHA_CHANGE_EPS).then_some((i, cb))
        })
        .collect();
    if changed.is_empty() {
        return 0;
    }
    if let Some(disp_mut) = blocks[snap.block_idx].faces[snap.face_idx]
        .displacement
        .as_mut()
    {
        let grid = Arc::make_mut(disp_mut);
        for &(i, a) in &changed {
            if i < grid.alphas.len() {
                grid.alphas[i] = a;
            }
        }
    }
    changed.len()
}

fn build_base_lookup_3d(snaps: &[DispPatchSnap]) -> SpatialLookup3d {
    let mut map: SpatialLookup3d = BTreeMap::new();
    for (si, snap) in snaps.iter().enumerate() {
        for (vi, &bp) in snap.base_positions.iter().enumerate() {
            map.entry(xyz_bucket(bp)).or_default().push((si, vi));
        }
    }
    map
}

fn avg_neighbor_alpha(
    snaps: &[DispPatchSnap],
    all_alphas: &[Vec<f32>],
    si: usize,
    r: usize,
    c: usize,
    lookup: &SpatialLookup3d,
) -> Option<f32> {
    let (mut sum, mut count) = (0.0_f64, 0usize);
    let mut add = |os: usize, or: usize, oc: usize| {
        let o = snaps[os].side;
        for (nr, nc) in [
            (or.checked_sub(1), Some(oc)),
            ((or + 1 < o).then_some(or + 1), Some(oc)),
            (Some(or), oc.checked_sub(1)),
            (Some(or), (oc + 1 < o).then_some(oc + 1)),
        ] {
            if let (Some(rr), Some(cc)) = (nr, nc) {
                sum += f64::from(all_alphas[os][rr * o + cc]);
                count += 1;
            }
        }
    };
    add(si, r, c);
    let s = snaps[si].side;
    if r == 0 || r == s - 1 || c == 0 || c == s - 1 {
        let bp = snaps[si].base_positions[r * s + c];
        let (bx, by, bz) = xyz_bucket(bp);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    for &(os, ovi) in lookup
                        .get(&(bx + dx, by + dy, bz + dz))
                        .into_iter()
                        .flatten()
                    {
                        if os != si && base_pts_match_3d(bp, snaps[os].base_positions[ovi]) {
                            add(os, ovi / snaps[os].side, ovi % snaps[os].side);
                        }
                    }
                }
            }
        }
    }
    (count > 0).then_some(clean_alpha((sum / (count as f64)) as f32))
}

pub(crate) fn compute_vertex_normals(pos: &[DVec3], side: usize, fallback: DVec3) -> Vec<DVec3> {
    let mut acc = vec![DVec3::ZERO; side * side];
    for r in 0..(side - 1) {
        for c in 0..(side - 1) {
            for (a, b, d) in cell_tris(r, c, side) {
                let n = (pos[b] - pos[a]).cross(pos[d] - pos[a]);
                acc[a] += n;
                acc[b] += n;
                acc[d] += n;
            }
        }
    }
    acc.into_iter()
        .map(|v| {
            let l2 = v.length_squared();
            if l2 > 1e-18 { v / l2.sqrt() } else { fallback }
        })
        .collect()
}

#[inline]
pub(crate) fn slope_degrees(n: DVec3) -> f64 {
    if n.length_squared() <= 1e-18 {
        return 0.0;
    }
    // DVec2::to_angle uses glam's libm-backed atan2 (zero stdlib float trig).
    DVec2::new(n.z.abs(), (n.x * n.x + n.y * n.y).sqrt())
        .to_angle()
        .to_degrees()
}
