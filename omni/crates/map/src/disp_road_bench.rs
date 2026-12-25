//! Cross-slope-free track-bench spline road grading (`<= 28°`) and road/cliff `info_overlay`
//! ribbon emission on displacement terrain (`Paket 5.3`).

use std::collections::BTreeSet;

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::disp_alpha_stitch::stitch_displacement_alphas;
use crate::disp_grid::clean_alpha;
use crate::disp_paint::{read_snap_alphas, write_back_alphas};
use crate::disp_road_overlays::{
    CLIFF_OV_MAT, ROAD_OV_MAT, emit_cliff_overlays, emit_road_overlays, road_on_flat_floor,
};
use crate::disp_stitch::{
    collect_disp_snaps, sample_disp_height_normal, stitch_displacement_seams,
};
use crate::disp_water::is_water_material;
use crate::model::{Block, Entity};

/// Minimum Empires tank track bench width in HU (Heavy Tank `216 HU` + steering margin).
pub const MIN_TANK_TRACK_BENCH_WIDTH_HU: f64 = 384.0;
/// Maximum longitudinal road grade strictly below Empires tank stall slope (`33°`).
pub const MAX_TANK_ROAD_GRADE_DEG: f64 = 28.0;

const ROAD_ALPHA_GOAL: f32 = 235.0;
const ROAD_ALPHA_PAD_HU: f64 = 48.0;

/// Specification for grading a cross-slope-free spline road bench across displacements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoadBenchSpec {
    pub control_points: Vec<[f64; 2]>,
    pub width_hu: f64,
    pub shoulder_hu: f64,
    pub max_grade_deg: f64,
    pub paint_road_alpha: bool,
    pub emit_road_overlays: bool,
    pub overlay_material: Option<String>,
    pub emit_cliff_overlays: bool,
    pub cliff_overlay_material: Option<String>,
}

impl Default for RoadBenchSpec {
    fn default() -> Self {
        Self {
            control_points: Vec::new(),
            width_hu: MIN_TANK_TRACK_BENCH_WIDTH_HU,
            shoulder_hu: 192.0,
            max_grade_deg: 24.0,
            paint_road_alpha: true,
            emit_road_overlays: true,
            overlay_material: None,
            emit_cliff_overlays: false,
            cliff_overlay_material: None,
        }
    }
}

/// Sampled centerline point along a graded road bench.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RoadBenchSample {
    pub pos: [f64; 3],
    pub tangent: [f64; 2],
    pub dist_along: f64,
}

/// Summary metrics reported by [`grade_road_bench_on_displacements`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoadBenchReport {
    pub touched_disp_ids: Vec<String>,
    pub samples: Vec<RoadBenchSample>,
    pub max_longitudinal_grade_deg: f64,
    pub max_cross_slope_deg: f64,
    pub overlays_emitted: usize,
}

/// Assigns sequential unique positive `vmf_side_id` values to displacement/water faces lacking one
/// across worldspawn `blocks` and brush entities in deterministic order.
pub fn ensure_face_side_ids(blocks: &mut [Block], entities: &mut [Entity]) {
    let iter_b = blocks.iter().chain(entities.iter().flat_map(|e| &e.blocks));
    let max_id = iter_b
        .flat_map(|b| b.faces.iter())
        .filter_map(|f| f.vmf_side_id)
        .max()
        .unwrap_or(0);
    let mut next = max_id.saturating_add(1).max(1);
    let mut fill = |b: &mut Block| {
        for f in &mut b.faces {
            if f.vmf_side_id.is_none()
                && (f.displacement.is_some() || is_water_material(&f.material))
            {
                f.vmf_side_id = Some(next);
                next = next.saturating_add(1);
            }
        }
    };
    blocks.iter_mut().for_each(&mut fill);
    entities
        .iter_mut()
        .flat_map(|e| e.blocks.iter_mut())
        .for_each(fill);
}

/// Exact barycentric height and outward unit normal on the highest matching displacement surface.
pub fn sample_displacement_height_and_normal_at(
    blocks: &[Block],
    x: f64,
    y: f64,
    filter: Option<&BTreeSet<String>>,
) -> Option<(f64, DVec3)> {
    sample_disp_height_normal(blocks, x, y, filter)
}

/// Grades a flat-cross-slope tank road bench (`<= 28°` longitudinal grade) onto displacements,
/// stitches height/alpha seams, ensures `vmf_side_id`s, and emits road/cliff `info_overlay`s.
pub fn grade_road_bench_on_displacements(
    blocks: &mut [Block],
    spec: &RoadBenchSpec,
) -> Result<(RoadBenchReport, Vec<Entity>), String> {
    if spec.control_points.len() < 2 {
        return Err("road bench requires at least 2 control points".to_owned());
    }
    let ctrl: Vec<DVec2> = spec
        .control_points
        .iter()
        .map(|&p| DVec2::from_array(p))
        .collect();
    if ctrl.iter().any(|p| !p.is_finite()) {
        return Err("road bench control points must be finite".to_owned());
    }
    let xy = sample_catmull_rom_2d(&ctrl);
    let mut dists = Vec::with_capacity(xy.len());
    let mut acc = 0.0;
    for (i, &p) in xy.iter().enumerate() {
        if i > 0 {
            acc += p.distance(xy[i - 1]);
        }
        dists.push(acc);
    }
    if xy.len() < 2 || acc < 1e-3 {
        return Err("road bench centerline length is too short".to_owned());
    }

    let mut hz = match sample_and_fill_heights(blocks, &xy, &dists) {
        Ok(heights) => heights,
        Err(message) => return road_on_flat_floor(blocks, spec, &xy, &dists).ok_or(message),
    };
    let max_grade = finite_or(spec.max_grade_deg, 24.0).clamp(1.0, MAX_TANK_ROAD_GRADE_DEG);
    let sc = DVec2::from_angle(max_grade.to_radians());
    relax_profile(&mut hz, &dists, sc.y / sc.x.max(1e-9));

    let width =
        finite_or(spec.width_hu, MIN_TANK_TRACK_BENCH_WIDTH_HU).max(MIN_TANK_TRACK_BENCH_WIDTH_HU);
    let half_w = width * 0.5;
    let shoulder = finite_or(spec.shoulder_hu, 192.0).max(32.0);
    let (outer, a_outer) = (half_w + shoulder, half_w + ROAD_ALPHA_PAD_HU);
    let (qmin, qmax) = xy.iter().fold(
        (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY)),
        |(a, b), &p| (a.min(p), b.max(p)),
    );
    let snaps = collect_disp_snaps(blocks, None, Some((qmin, qmax, outer.max(a_outer) + 8.0)));
    let mut touched = BTreeSet::new();
    for snap in snaps.iter().filter(|s| s.face_normal.z >= 0.5) {
        let mut next_p = snap.positions.clone();
        let cur_a = spec
            .paint_road_alpha
            .then(|| read_snap_alphas(blocks, snap));
        let mut next_a = cur_a.clone();
        for (i, &p) in snap.positions.iter().enumerate() {
            let Some((d, rz)) = nearest_profile_z(p.truncate(), &xy, &hz) else {
                continue;
            };
            if d <= half_w {
                next_p[i].z = rz;
            } else if d <= outer {
                let t = quintic(((d - half_w) / shoulder).clamp(0.0, 1.0));
                next_p[i].z = rz + (p.z - rz) * t;
            }
            if let (Some(ca), Some(na)) = (cur_a.as_deref(), next_a.as_mut())
                && d <= a_outer
            {
                let w = if d <= half_w {
                    1.0
                } else {
                    1.0 - quintic(((d - half_w) / ROAD_ALPHA_PAD_HU).clamp(0.0, 1.0))
                };
                na[i] = clean_alpha(ca[i] + (ROAD_ALPHA_GOAL - ca[i]) * (w as f32));
            }
        }
        let m = snap.write_back_changed(blocks, &next_p);
        let am = next_a
            .as_deref()
            .map_or(0, |a| write_back_alphas(blocks, snap, a));
        if m > 0 || am > 0 {
            touched.insert(blocks[snap.block_idx].id.clone());
        }
    }
    let touched_disp_ids: Vec<String> = touched.into_iter().collect();
    if !touched_disp_ids.is_empty() {
        stitch_displacement_seams(blocks, &touched_disp_ids);
        if spec.paint_road_alpha {
            stitch_displacement_alphas(blocks, &touched_disp_ids);
        }
    }

    let samples = road_samples(&xy, &hz, &dists);
    let (max_long, max_cross) = measure_grades(blocks, &samples, half_w);
    ensure_face_side_ids(blocks, &mut []);
    let mut overlays = Vec::new();
    if spec.emit_road_overlays && !touched_disp_ids.is_empty() {
        let wanted: BTreeSet<&str> = touched_disp_ids.iter().map(String::as_str).collect();
        let patches: Vec<(u64, DVec2, DVec2)> = blocks
            .iter()
            .filter(|b| wanted.contains(b.id.as_str()))
            .filter_map(|b| {
                let a = b.bounds().ok()?;
                let s = b
                    .faces
                    .iter()
                    .find(|f| f.displacement.is_some())?
                    .vmf_side_id?;
                Some((s, a.min.truncate(), a.max.truncate()))
            })
            .collect();
        if !patches.is_empty() {
            let mat = opt_mat(&spec.overlay_material, ROAD_OV_MAT);
            emit_road_overlays(blocks, &samples, width, mat, &patches, &mut overlays);
        }
    }
    if spec.emit_cliff_overlays {
        let mat = opt_mat(&spec.cliff_overlay_material, CLIFF_OV_MAT);
        emit_cliff_overlays(blocks, &xy, mat, &mut overlays);
    }
    let overlays_emitted = overlays.len();
    Ok((
        RoadBenchReport {
            touched_disp_ids,
            samples,
            max_longitudinal_grade_deg: max_long,
            max_cross_slope_deg: max_cross,
            overlays_emitted,
        },
        overlays,
    ))
}

pub(crate) fn road_samples(xy: &[DVec2], heights: &[f64], dists: &[f64]) -> Vec<RoadBenchSample> {
    (0..xy.len())
        .map(|i| {
            let t = (xy[(i + 1).min(xy.len() - 1)] - xy[i.saturating_sub(1)]).normalize_or_zero();
            RoadBenchSample {
                pos: [xy[i].x, xy[i].y, heights[i]],
                tangent: [t.x, t.y],
                dist_along: dists[i],
            }
        })
        .collect()
}

pub(crate) fn slope_deg(n: DVec3) -> f64 {
    if n.length_squared() <= 1e-18 {
        0.0
    } else {
        DVec2::new(n.z.abs(), (n.x * n.x + n.y * n.y).sqrt())
            .to_angle()
            .to_degrees()
    }
}

fn sample_catmull_rom_2d(pts: &[DVec2]) -> Vec<DVec2> {
    let (n, mut out) = (pts.len(), Vec::new());
    for i in 0..(n - 1) {
        let p0 = if i == 0 {
            pts[0] * 2.0 - pts[1]
        } else {
            pts[i - 1]
        };
        let (p1, p2) = (pts[i], pts[i + 1]);
        let p3 = if i + 2 >= n {
            p2 * 2.0 - p1
        } else {
            pts[i + 2]
        };
        let steps = ((p1.distance(p2) / 48.0).ceil() as usize).clamp(12, 64);
        for s in 0..steps {
            let t = s as f64 / steps as f64;
            let (t2, t3) = (t * t, t * t * t);
            out.push(
                0.5 * (2.0 * p1
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3),
            );
        }
    }
    out.push(pts[n - 1]);
    out
}

fn sample_and_fill_heights(blocks: &[Block], pts: &[DVec2], d: &[f64]) -> Result<Vec<f64>, String> {
    let hits: Vec<Option<f64>> = pts
        .iter()
        .map(|p| sample_disp_height_normal(blocks, p.x, p.y, None).map(|h| h.0))
        .collect();
    let valid: Vec<usize> = hits
        .iter()
        .enumerate()
        .filter_map(|(i, h)| h.map(|_| i))
        .collect();
    if valid.is_empty() {
        return Err("road centerline does not intersect any displacement surface".to_owned());
    }
    Ok((0..pts.len())
        .map(|i| {
            hits[i].unwrap_or_else(|| {
                let prev = valid.iter().rev().copied().find(|&v| v < i);
                let next = valid.iter().copied().find(|&v| v > i);
                match (prev, next) {
                    (Some(a), Some(b)) => {
                        let t = (d[i] - d[a]) / (d[b] - d[a]).max(1e-6);
                        hits[a].unwrap() + (hits[b].unwrap() - hits[a].unwrap()) * t
                    }
                    (Some(a), None) => hits[a].unwrap(),
                    (None, Some(b)) => hits[b].unwrap(),
                    _ => 0.0,
                }
            })
        })
        .collect())
}

fn relax_profile(h: &mut [f64], d: &[f64], max_tan: f64) {
    let n = h.len();
    for _ in 0..4 {
        let p = h.to_vec();
        (1..(n - 1)).for_each(|i| h[i] = 0.25 * p[i - 1] + 0.5 * p[i] + 0.25 * p[i + 1]);
    }
    // Exact symmetric Lipschitz projection guarantees |dh/ds| <= max_tan in O(n).
    let (mut fwd, mut bwd) = (h.to_vec(), h.to_vec());
    for i in 1..n {
        let lim = (d[i] - d[i - 1]).max(1e-6) * max_tan;
        fwd[i] = fwd[i].clamp(fwd[i - 1] - lim, fwd[i - 1] + lim);
    }
    for i in (0..(n - 1)).rev() {
        let lim = (d[i + 1] - d[i]).max(1e-6) * max_tan;
        bwd[i] = bwd[i].clamp(bwd[i + 1] - lim, bwd[i + 1] + lim);
    }
    (0..n).for_each(|i| h[i] = 0.5 * (fwd[i] + bwd[i]));
}

fn nearest_profile_z(pt: DVec2, xy: &[DVec2], hz: &[f64]) -> Option<(f64, f64)> {
    let (mut bd, mut bz) = (f64::INFINITY, 0.0);
    for i in 0..(xy.len() - 1) {
        let ab = xy[i + 1] - xy[i];
        let l2 = ab.length_squared();
        let t = if l2 <= 1e-9 {
            0.0
        } else {
            ((pt - xy[i]).dot(ab) / l2).clamp(0.0, 1.0)
        };
        let d = pt.distance(xy[i] + ab * t);
        if d < bd {
            bd = d;
            bz = hz[i] + (hz[i + 1] - hz[i]) * t;
        }
    }
    bd.is_finite().then_some((bd, bz))
}

fn measure_grades(blocks: &[Block], samples: &[RoadBenchSample], half_w: f64) -> (f64, f64) {
    let max_long = samples
        .windows(2)
        .filter_map(|p| {
            let ds = (p[1].dist_along - p[0].dist_along).abs();
            (ds > 1e-6).then(|| {
                DVec2::new(ds, (p[1].pos[2] - p[0].pos[2]).abs())
                    .to_angle()
                    .to_degrees()
            })
        })
        .fold(0.0, f64::max);
    let probe = half_w * 0.75;
    let max_cross = samples
        .iter()
        .filter_map(|s| {
            let t = DVec2::from_array(s.tangent);
            if t.length_squared() < 0.25 {
                return None;
            }
            let (c, off) = (
                DVec2::new(s.pos[0], s.pos[1]),
                DVec2::new(-t.y, t.x) * probe,
            );
            let zl = sample_disp_height_normal(blocks, c.x - off.x, c.y - off.y, None)?.0;
            let zr = sample_disp_height_normal(blocks, c.x + off.x, c.y + off.y, None)?.0;
            Some(
                DVec2::new(2.0 * probe, (zr - zl).abs())
                    .to_angle()
                    .to_degrees(),
            )
        })
        .fold(0.0, f64::max);
    (max_long, max_cross)
}

#[inline]
pub(crate) fn opt_mat<'a>(opt: &'a Option<String>, default: &'a str) -> &'a str {
    opt.as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default)
}
#[inline]
fn quintic(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}
#[inline]
pub(crate) fn finite_or(v: f64, fb: f64) -> f64 {
    if v.is_finite() { v } else { fb }
}
