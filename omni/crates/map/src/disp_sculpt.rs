//! Pure deterministic `f64` displacement sculpting and cross-tile subdivision engine.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::sync::Arc;

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::disp_cover::paint_ground_cover;
use crate::disp_grid::{DisplacementGrid, clean_alpha};
use crate::disp_stitch::{DispPatchSnap, base_pts_match, collect_disp_snaps, xy_bucket};
use crate::model::Block;

/// Available 3D terrain sculpting brushes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SculptBrushKind {
    Raise,
    Lower,
    Smooth,
    Flatten,
    Cliff,
    Ramp,
    PaintAlpha,
    MultiBiome,
    CaveCarve,
    /// Cuts ground back to an even slope: from `target_z` at the inner edge of the falloff up to
    /// `target_z + strength_hu` at the radius. Never raises anything.
    Bank,
    /// Paints rock on steep ground and plain ground on flat parts, matching the landscape, and no
    /// grass below the water level `target_z`.
    GroundCover,
}

/// Replayable sculpting stroke specification shared by preview and commit commands.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SculptStrokeSpec {
    pub brush: SculptBrushKind,
    pub samples: Vec<[f64; 3]>,
    pub radius_hu: f64,
    pub strength_hu: f64,
    pub falloff: f64,
    pub target_z: Option<f64>,
    #[serde(default)]
    pub target_ids: Vec<String>,
    #[serde(default)]
    pub brush_normal: Option<[f64; 3]>,
    #[serde(default)]
    pub target_alpha: Option<f32>,
    #[serde(default)]
    pub biome_slope_deg: Option<f64>,
}

/// Applies one sculpt sample across touched displacement faces (`Arc::make_mut` CoW) and returns
/// sorted unique `(block_id, face_index)` pairs whose grids actually changed.
#[allow(clippy::too_many_arguments)]
pub fn apply_sculpt_sample(
    blocks: &mut [Block],
    brush: SculptBrushKind,
    center: DVec3,
    prev_sample: Option<DVec3>,
    stroke_start: DVec3,
    radius_hu: f64,
    strength_hu: f64,
    falloff: f64,
    target_z: Option<f64>,
    target_ids: &[String],
) -> Vec<(String, usize)> {
    apply_sculpt_sample_ext(
        blocks,
        brush,
        center,
        prev_sample,
        stroke_start,
        radius_hu,
        strength_hu,
        falloff,
        target_z,
        target_ids,
        None,
        None,
        None,
    )
}

/// Extended sculpt sample entry point carrying optional normal, target alpha, and biome slope.
#[allow(clippy::too_many_arguments)]
pub fn apply_sculpt_sample_ext(
    blocks: &mut [Block],
    brush: SculptBrushKind,
    center: DVec3,
    prev_sample: Option<DVec3>,
    stroke_start: DVec3,
    radius_hu: f64,
    strength_hu: f64,
    falloff: f64,
    target_z: Option<f64>,
    target_ids: &[String],
    brush_normal: Option<DVec3>,
    target_alpha: Option<f32>,
    biome_slope_deg: Option<f64>,
) -> Vec<(String, usize)> {
    if !center.is_finite()
        || !stroke_start.is_finite()
        || !radius_hu.is_finite()
        || radius_hu <= 1e-6
        || !strength_hu.is_finite()
        || strength_hu.abs() < 1e-9
    {
        return Vec::new();
    }
    let falloff = if falloff.is_finite() {
        falloff.clamp(0.0, 1.0)
    } else {
        0.5
    };
    match brush {
        SculptBrushKind::PaintAlpha => {
            return crate::disp_paint::apply_alpha_paint_sample(
                blocks,
                center,
                prev_sample,
                radius_hu,
                strength_hu,
                falloff,
                target_alpha,
                target_ids,
            );
        }
        SculptBrushKind::MultiBiome => {
            return crate::disp_paint::apply_multi_biome_sample(
                blocks,
                center,
                prev_sample,
                radius_hu,
                strength_hu,
                falloff,
                biome_slope_deg,
                target_ids,
            );
        }
        SculptBrushKind::CaveCarve => {
            return crate::disp_paint::apply_cave_carve_sample(
                blocks,
                center,
                prev_sample,
                radius_hu,
                strength_hu,
                falloff,
                brush_normal,
                target_ids,
            );
        }
        SculptBrushKind::GroundCover => {
            let points = [prev_sample.filter(|p| p.is_finite()), Some(center)];
            let stroke = SculptStrokeSpec {
                brush,
                samples: points.into_iter().flatten().map(|p| p.to_array()).collect(),
                radius_hu,
                strength_hu,
                falloff,
                target_z,
                target_ids: target_ids.to_vec(),
                brush_normal: None,
                target_alpha: None,
                biome_slope_deg: None,
            };
            return paint_ground_cover(blocks, &stroke);
        }
        _ => {}
    }
    let prev = prev_sample.filter(|p| p.is_finite());
    let (mut qmin, mut qmax) = (center.truncate(), center.truncate());
    if let Some(p) = prev {
        qmin = qmin.min(p.truncate());
        qmax = qmax.max(p.truncate());
    }
    if brush == SculptBrushKind::Ramp {
        qmin = qmin.min(stroke_start.truncate());
        qmax = qmax.max(stroke_start.truncate());
    }
    let filter: Option<BTreeSet<&str>> =
        (!target_ids.is_empty()).then(|| target_ids.iter().map(String::as_str).collect());
    let snaps = collect_disp_snaps(blocks, filter.as_ref(), Some((qmin, qmax, radius_hu + 4.0)));
    if snaps.is_empty() {
        return Vec::new();
    }
    let ref_z = target_z.filter(|z| z.is_finite()).unwrap_or(center.z);
    let smooth_map = (brush == SculptBrushKind::Smooth).then(|| build_base_lookup(&snaps));
    let cliff_bounds = (brush == SculptBrushKind::Cliff)
        .then(|| compute_cliff_range(&snaps, center, prev, radius_hu, ref_z));

    let seg_a = prev.unwrap_or(center).truncate();
    let seg_b = center.truncate();
    let ramp_ab = seg_b - stroke_start.truncate();
    let ramp_len_sq = ramp_ab.length_squared();
    let mut affected = BTreeSet::new();

    for (si, snap) in snaps.iter().enumerate() {
        if !snap.is_target {
            continue;
        }
        let s = snap.side;
        let mut next = snap.positions.clone();
        let mut touched = false;
        for r in 0..s {
            for c in 0..s {
                let i = r * s + c;
                let p = snap.positions[i];
                let p2 = p.truncate();
                let (d_xy, ramp_t) = if brush == SculptBrushKind::Ramp {
                    let t = if ramp_len_sq > 1e-6 {
                        ((p2 - stroke_start.truncate()).dot(ramp_ab) / ramp_len_sq).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    (p2.distance(stroke_start.truncate() + ramp_ab * t), t)
                } else {
                    (dist_to_segment_xy(p2, seg_a, seg_b), 0.0)
                };
                if d_xy > radius_hu {
                    continue;
                }
                let w = brush_falloff(d_xy, radius_hu, falloff);
                if w <= 1e-9 {
                    continue;
                }
                let new_z = match brush {
                    SculptBrushKind::Raise => p.z + strength_hu * w,
                    SculptBrushKind::Lower => p.z - strength_hu * w,
                    SculptBrushKind::Smooth => {
                        let avg =
                            average_neighbor_z(&snaps, si, r, c, smooth_map.as_ref().unwrap())
                                .unwrap_or(p.z);
                        p.z + (avg - p.z) * ((strength_hu.abs() / 64.0).clamp(0.05, 0.85) * w)
                    }
                    SculptBrushKind::Flatten => {
                        p.z + (ref_z - p.z) * ((strength_hu.abs() / 48.0).clamp(0.08, 0.9) * w)
                    }
                    SculptBrushKind::Cliff => {
                        let (lo, hi) = cliff_bounds.unwrap();
                        let b = (strength_hu.abs() / 48.0).clamp(0.15, 0.9) * w;
                        if p.z > ref_z + 1e-6 {
                            p.z + (hi - p.z) * b
                        } else if p.z < ref_z - 1e-6 {
                            p.z + (lo - p.z) * b
                        } else {
                            p.z
                        }
                    }
                    SculptBrushKind::Ramp => {
                        let rz = stroke_start.z + (center.z - stroke_start.z) * ramp_t;
                        p.z + (rz - p.z) * ((strength_hu.abs() / 48.0).clamp(0.15, 0.95) * w)
                    }
                    SculptBrushKind::Bank => {
                        let inner = radius_hu * (1.0 - falloff);
                        let t = (d_xy - inner) / (radius_hu - inner).max(1e-6);
                        p.z.min(ref_z + strength_hu.abs() * t.clamp(0.0, 1.0))
                    }
                    SculptBrushKind::PaintAlpha
                    | SculptBrushKind::MultiBiome
                    | SculptBrushKind::CaveCarve
                    | SculptBrushKind::GroundCover => unreachable!("handled above"),
                };
                if new_z.is_finite() && (new_z - p.z).abs() > 1e-9 {
                    next[i] = DVec3::new(p.x, p.y, new_z);
                    touched = true;
                }
            }
        }
        if touched && snap.write_back_changed(blocks, &next) > 0 {
            affected.insert((blocks[snap.block_idx].id.clone(), snap.face_idx));
        }
    }
    affected.into_iter().collect()
}

/// Replays all samples of `stroke` deterministically across `blocks`.
pub fn apply_sculpt_stroke(
    blocks: &mut [Block],
    stroke: &SculptStrokeSpec,
) -> Vec<(String, usize)> {
    let Some(&first) = stroke.samples.first() else {
        return Vec::new();
    };
    if stroke.brush == SculptBrushKind::GroundCover {
        return paint_ground_cover(blocks, stroke);
    }
    let start = DVec3::from_array(first);
    let brush_normal = stroke.brush_normal.map(DVec3::from_array);
    let (mut prev, mut affected) = (None, BTreeSet::new());
    for &sample in &stroke.samples {
        let center = DVec3::from_array(sample);
        affected.extend(apply_sculpt_sample_ext(
            blocks,
            stroke.brush,
            center,
            prev,
            start,
            stroke.radius_hu,
            stroke.strength_hu,
            stroke.falloff,
            stroke.target_z,
            &stroke.target_ids,
            brush_normal,
            stroke.target_alpha,
            stroke.biome_slope_deg,
        ));
        prev = Some(center);
    }
    affected.into_iter().collect()
}

/// Optionally upgrades selected Power-2 (`5×5`) grids to Power-3 (`9×9`, never creating Power-4),
/// then applies smooth cross-tile B-spline relaxation across selected displacement patches.
pub fn subdivide_displacements(
    blocks: &mut [Block],
    target_ids: &[String],
    upgrade_power_2_to_3: bool,
) -> Vec<(String, usize)> {
    let filter: Option<BTreeSet<&str>> =
        (!target_ids.is_empty()).then(|| target_ids.iter().map(String::as_str).collect());
    let mut affected = BTreeSet::new();

    if upgrade_power_2_to_3 {
        let mut jobs = Vec::new();
        for (bi, block) in blocks.iter().enumerate() {
            if filter
                .as_ref()
                .is_some_and(|f| !f.contains(block.id.as_str()))
                || !block.faces.iter().any(|fc| fc.displacement.is_some())
            {
                continue;
            }
            if let Ok(rec) = block.reconstruct() {
                for rf in &rec.faces {
                    if block
                        .faces
                        .get(rf.face_index)
                        .and_then(|fc| fc.displacement.as_ref())
                        .is_some_and(|d| d.power == 2)
                    {
                        jobs.push((bi, rf.face_index, rf.vertices.clone(), rf.normal_out));
                    }
                }
            }
        }
        for (bi, fi, verts, fn_out) in jobs {
            if let Some(grid) = blocks[bi].faces[fi]
                .displacement
                .as_deref()
                .and_then(|g| upgrade_power_2_grid_to_3(g, &verts, fn_out))
            {
                blocks[bi].faces[fi].displacement = Some(Arc::new(grid));
                affected.insert((blocks[bi].id.clone(), fi));
            }
        }
    }

    let snaps = collect_disp_snaps(
        blocks,
        filter.as_ref(),
        Some((DVec2::splat(-1e12), DVec2::splat(1e12), 0.0)),
    );
    let lookup = build_base_lookup(&snaps);
    for (si, snap) in snaps.iter().enumerate() {
        if !snap.is_target {
            continue;
        }
        let s = snap.side;
        let mut next = snap.positions.clone();
        for r in 0..s {
            for c in 0..s {
                let (re, ce) = (r == 0 || r == s - 1, c == 0 || c == s - 1);
                if re && ce {
                    continue;
                }
                let i = r * s + c;
                if !re && !ce {
                    let card = snap.positions[(r - 1) * s + c]
                        + snap.positions[(r + 1) * s + c]
                        + snap.positions[r * s + c - 1]
                        + snap.positions[r * s + c + 1];
                    let diag = snap.positions[(r - 1) * s + c - 1]
                        + snap.positions[(r - 1) * s + c + 1]
                        + snap.positions[(r + 1) * s + c - 1]
                        + snap.positions[(r + 1) * s + c + 1];
                    next[i] = snap.positions[i] * 0.25 + card * 0.125 + diag * 0.0625;
                } else if let Some(avg_z) = average_neighbor_z(&snaps, si, r, c, &lookup) {
                    let p = snap.positions[i];
                    next[i] = DVec3::new(p.x, p.y, (p.z + avg_z) * 0.5);
                }
            }
        }
        if snap.write_back_changed(blocks, &next) > 0 {
            affected.insert((blocks[snap.block_idx].id.clone(), snap.face_idx));
        }
    }
    affected.into_iter().collect()
}

fn upgrade_power_2_grid_to_3(
    old: &DisplacementGrid,
    quad_ccw: &[DVec3],
    face_n: DVec3,
) -> Option<DisplacementGrid> {
    let (old_pos, _) = old.eval_world_positions(quad_ccw, face_n)?;
    let mut g = DisplacementGrid::flat(3, old.start_pos).ok()?;
    g.elevation = old.elevation;
    g.subdiv = old.subdiv;
    g.flags = old.flags;
    g.allowed_verts = old.allowed_verts;
    g.extra_vmf_blocks = old.extra_vmf_blocks.clone();
    let (_, base) = g.eval_world_positions(quad_ccw, face_n)?;
    for r in 0..9 {
        let (fr, r0) = ((r as f64) * 0.5, ((r / 2).min(4)));
        let (r1, vr) = ((r0 + 1).min(4), fr - (r0 as f64));
        for c in 0..9 {
            let (fc, c0) = ((c as f64) * 0.5, ((c / 2).min(4)));
            let (c1, uc) = ((c0 + 1).min(4), fc - (c0 as f64));
            let (k00, k10, k01, k11) = (r0 * 5 + c0, r0 * 5 + c1, r1 * 5 + c0, r1 * 5 + c1);
            let target = old_pos[k00]
                .lerp(old_pos[k10], uc)
                .lerp(old_pos[k01].lerp(old_pos[k11], uc), vr);
            let i = r * 9 + c;
            g.set_vertex_world_pos(r, c, base[i], face_n, target);
            let a0 = f64::from(old.alphas[k00])
                + (f64::from(old.alphas[k10]) - f64::from(old.alphas[k00])) * uc;
            let a1 = f64::from(old.alphas[k01])
                + (f64::from(old.alphas[k11]) - f64::from(old.alphas[k01])) * uc;
            g.alphas[i] = clean_alpha((a0 + (a1 - a0) * vr) as f32);
        }
    }
    if old.triangle_tags.len() == 32 {
        let mut tags = vec![0u16; 128];
        for r in 0..8 {
            for c in 0..8 {
                let (src, dst) = (((r / 2) * 4 + c / 2) * 2, (r * 8 + c) * 2);
                tags[dst] = old.triangle_tags[src];
                tags[dst + 1] = old.triangle_tags[src + 1];
            }
        }
        g.triangle_tags = tags;
    }
    Some(g)
}

pub(crate) fn brush_falloff(dist: f64, radius: f64, falloff: f64) -> f64 {
    let t = (dist / radius).clamp(0.0, 1.0);
    let inner = (1.0 - falloff).clamp(0.0, 1.0);
    if falloff <= 1e-6 || t <= inner {
        return 1.0;
    }
    let u = ((t - inner) / (1.0 - inner).max(1e-6)).clamp(0.0, 1.0);
    0.5 + 0.5 * DVec2::from_angle(u * PI).x
}

pub(crate) fn dist_to_segment_xy(p: DVec2, a: DVec2, b: DVec2) -> f64 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq < 1e-9 {
        return p.distance(a);
    }
    p.distance(a + ab * ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0))
}

fn compute_cliff_range(
    snaps: &[DispPatchSnap],
    center: DVec3,
    prev: Option<DVec3>,
    radius_hu: f64,
    ref_z: f64,
) -> (f64, f64) {
    let (a, b) = (prev.unwrap_or(center).truncate(), center.truncate());
    let (mut lo, mut hi) = (ref_z, ref_z);
    for snap in snaps.iter().filter(|s| s.is_target) {
        for &p in &snap.positions {
            if dist_to_segment_xy(p.truncate(), a, b) <= radius_hu {
                lo = lo.min(p.z);
                hi = hi.max(p.z);
            }
        }
    }
    (lo, hi)
}

fn build_base_lookup(snaps: &[DispPatchSnap]) -> BTreeMap<(i64, i64), Vec<(usize, usize)>> {
    let mut map: BTreeMap<(i64, i64), Vec<(usize, usize)>> = BTreeMap::new();
    for (si, snap) in snaps.iter().enumerate() {
        for (vi, &bp) in snap.base_positions.iter().enumerate() {
            map.entry(xy_bucket(bp)).or_default().push((si, vi));
        }
    }
    map
}

fn average_neighbor_z(
    snaps: &[DispPatchSnap],
    si: usize,
    r: usize,
    c: usize,
    lookup: &BTreeMap<(i64, i64), Vec<(usize, usize)>>,
) -> Option<f64> {
    let (mut sum, mut count) = (0.0, 0usize);
    let mut add = |os: usize, or: usize, oc: usize| {
        let osnap = &snaps[os];
        let o = osnap.side;
        for (nr, nc) in [
            (or.checked_sub(1), Some(oc)),
            ((or + 1 < o).then_some(or + 1), Some(oc)),
            (Some(or), oc.checked_sub(1)),
            (Some(or), (oc + 1 < o).then_some(oc + 1)),
        ] {
            if let (Some(rr), Some(cc)) = (nr, nc) {
                sum += osnap.positions[rr * o + cc].z;
                count += 1;
            }
        }
    };
    add(si, r, c);
    let s = snaps[si].side;
    if r == 0 || r == s - 1 || c == 0 || c == s - 1 {
        let bp = snaps[si].base_positions[r * s + c];
        let (bx, by) = xy_bucket(bp);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for &(os, ovi) in lookup.get(&(bx + dx, by + dy)).into_iter().flatten() {
                    if os != si && base_pts_match(bp, snaps[os].base_positions[ovi]) {
                        add(os, ovi / snaps[os].side, ovi % snaps[os].side);
                    }
                }
            }
        }
    }
    (count > 0).then_some(sum / (count as f64))
}
