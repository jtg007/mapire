//! Road and cliff `info_overlay`s, also for roads on flat block floors.

use std::collections::BTreeSet;

use glam::{DVec2, DVec3};

use crate::disp_road_bench::{
    MIN_TANK_TRACK_BENCH_WIDTH_HU, RoadBenchReport, RoadBenchSample, RoadBenchSpec, finite_or,
    opt_mat, road_samples, slope_deg,
};
use crate::disp_stitch::{collect_disp_snaps, sample_disp_height_normal};
use crate::flat_floor::FlatFloors;
use crate::model::{Block, Entity, format_origin};
use crate::overlay_frame::OverlayFrame;

// Stock overlays: the wheel tracks run along the V axis of the texture.
pub(crate) const ROAD_OV_MAT: &str = "overlays/dirttrack01a";
pub(crate) const CLIFF_OV_MAT: &str = "overlays/rockslide01a";
const ROAD_OV_STEP_HU: f64 = 256.0;
/// Neighbouring road pieces share this much ground at each end.
const ROAD_OV_OVERLAP_HU: f64 = 2.0;
const CLIFF_MIN_SLOPE_DEG: f64 = 42.0;
const MAX_CLIFF_OVS: usize = 24;
const CLIFF_MIN_GAP_HU: f64 = 192.0;

/// A flat floor needs no grading: the road is only drawn onto it.
pub(crate) fn road_on_flat_floor(
    blocks: &mut [Block],
    spec: &RoadBenchSpec,
    line: &[DVec2],
    dists: &[f64],
) -> Option<(RoadBenchReport, Vec<Entity>)> {
    let floors = FlatFloors::of(blocks);
    let hits: Vec<_> = line.iter().map(|p| floors.at(*p)).collect();
    let height = hits.iter().flatten().next()?.0;
    let faces: BTreeSet<(usize, usize)> = hits.iter().flatten().map(|h| (h.1, h.2)).collect();
    let used = blocks.iter().flat_map(|b| &b.faces);
    let mut next = used.filter_map(|f| f.vmf_side_id).max().unwrap_or(0);
    let mut patches = Vec::new();
    for (block, face) in faces {
        let bounds = blocks[block].bounds().ok()?;
        let id = *blocks[block].faces[face]
            .vmf_side_id
            .get_or_insert_with(|| {
                next += 1;
                next
            });
        patches.push((id, bounds.min.truncate(), bounds.max.truncate()));
    }
    let samples = road_samples(line, &vec![height; line.len()], dists);
    let mut overlays = Vec::new();
    let material = opt_mat(&spec.overlay_material, ROAD_OV_MAT);
    let width = finite_or(spec.width_hu, MIN_TANK_TRACK_BENCH_WIDTH_HU);
    let width = width.max(MIN_TANK_TRACK_BENCH_WIDTH_HU);
    emit_road_overlays(blocks, &samples, width, material, &patches, &mut overlays);
    let report = RoadBenchReport {
        touched_disp_ids: Vec::new(),
        samples,
        max_longitudinal_grade_deg: 0.0,
        max_cross_slope_deg: 0.0,
        overlays_emitted: overlays.len(),
    };
    Some((report, overlays))
}

pub(crate) fn emit_road_overlays(
    blocks: &[Block],
    samples: &[RoadBenchSample],
    width: f64,
    mat: &str,
    patches: &[(u64, DVec2, DVec2)],
    out: &mut Vec<Entity>,
) {
    let total = samples.last().map_or(0.0, |s| s.dist_along);
    if total < 32.0 {
        return;
    }
    let count = ((total / ROAD_OV_STEP_HU).ceil() as usize).max(1);
    let len = total / count as f64;
    let (hl, hw) = (len * 0.5 + 64.0, width * 0.5 + 64.0);
    for c in 0..count {
        let start = c as f64 * len;
        let (at, tangent) = road_at(samples, start + len * 0.5);
        let ctr = at.truncate();
        let (tx, ty) = (tangent.x.abs(), tangent.y.abs());
        let ext = DVec2::new(tx * hl + ty * hw, ty * hl + tx * hw);
        let (lo, hi) = (ctr - ext, ctr + ext);
        let mut hits: Vec<(f64, u64)> = patches
            .iter()
            .filter(|&&(_, a, b)| a.x <= hi.x && b.x >= lo.x && a.y <= hi.y && b.y >= lo.y)
            .map(|&(sid, a, b)| (((a + b) * 0.5).distance_squared(ctr), sid))
            .collect();
        if hits.is_empty() {
            hits = patches
                .iter()
                .map(|&(sid, a, b)| (((a + b) * 0.5).distance_squared(ctr), sid))
                .collect();
        }
        hits.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut sids: Vec<u64> = hits.into_iter().map(|(_, s)| s).collect();
        sids.dedup();
        sids.truncate(64);
        let (z, n) =
            sample_disp_height_normal(blocks, ctr.x, ctr.y, None).unwrap_or((at.z, DVec3::Z));
        let mut piece = make_info_overlay(
            format!("road_ov_{}", c + 1),
            mat,
            DVec3::new(ctr.x, ctr.y, z),
            n,
            DVec3::new(tangent.y, -tangent.x, 0.0),
            width * 0.45,
            len * 0.5,
            len / width.max(64.0),
            &sids,
        );
        join_piece(
            &mut piece,
            [road_at(samples, start), road_at(samples, start + len)],
            width * 0.45,
        );
        out.push(piece);
    }
}

/// Position and direction of the road after `dist` along it.
fn road_at(samples: &[RoadBenchSample], dist: f64) -> (DVec3, DVec2) {
    let next = samples
        .partition_point(|s| s.dist_along < dist)
        .clamp(1, samples.len() - 1);
    let (a, b) = (&samples[next - 1], &samples[next]);
    let t = ((dist - a.dist_along) / (b.dist_along - a.dist_along).max(1e-6)).clamp(0.0, 1.0);
    let along = DVec2::from_array(a.tangent).lerp(DVec2::from_array(b.tangent), t);
    (
        DVec3::from_array(a.pos).lerp(DVec3::from_array(b.pos), t),
        along.normalize_or(DVec2::from_array(b.tangent)),
    )
}

/// Moves the corners of a road piece to where the pieces before and after it end, so that no
/// ground shows between them on slopes and in bends.
fn join_piece(piece: &mut Entity, ends: [(DVec3, DVec2); 2], half_width: f64) {
    let Some(frame) = OverlayFrame::from_entity(piece) else {
        return;
    };
    let n = frame.normal;
    if n.z < 0.3 {
        return;
    }
    let corner = |end: usize, side: f64| {
        let (at, along) = ends[end];
        let over = along * ROAD_OV_OVERLAP_HU * if end == 0 { -1.0 } else { 1.0 };
        let p = at.truncate() + over + DVec2::new(along.y, -along.x) * half_width * side;
        let d = p - frame.origin.truncate();
        frame.to_local(frame.origin + d.extend(-n.truncate().dot(d) / n.z))
    };
    let corners = [
        corner(0, -1.0),
        corner(1, -1.0),
        corner(1, 1.0),
        corner(0, 1.0),
    ];
    // In a bend that is tighter than the road is wide, the inner corners would cross.
    if corners[1].y - corners[0].y > 1.0 && corners[2].y - corners[3].y > 1.0 {
        for (key, c) in ["uv0", "uv1", "uv2", "uv3"].iter().zip(corners) {
            let value = format_origin(c.extend(0.0));
            piece.properties.insert((*key).to_owned(), value);
        }
    }
}

pub(crate) fn emit_cliff_overlays(
    blocks: &[Block],
    road: &[DVec2],
    mat: &str,
    out: &mut Vec<Entity>,
) {
    let mut cands = Vec::new();
    for snap in collect_disp_snaps(blocks, None, None) {
        let Some(sid) = blocks[snap.block_idx].faces[snap.face_idx].vmf_side_id else {
            continue;
        };
        let s = snap.side;
        for r in 0..(s - 1) {
            for c in 0..(s - 1) {
                let [p0, p1, p2, p3] = [
                    snap.positions[r * s + c],
                    snap.positions[r * s + c + 1],
                    snap.positions[(r + 1) * s + c],
                    snap.positions[(r + 1) * s + c + 1],
                ];
                let raw = ((p1 - p0).cross(p3 - p0) + (p3 - p0).cross(p2 - p0)).normalize_or_zero();
                let n = if raw.dot(snap.face_normal) < 0.0 {
                    -raw
                } else {
                    raw
                };
                if slope_deg(n) < CLIFF_MIN_SLOPE_DEG {
                    continue;
                }
                let ctr = (p0 + p1 + p2 + p3) * 0.25;
                let dist = road
                    .iter()
                    .map(|rp| rp.distance(ctr.truncate()))
                    .fold(f64::INFINITY, f64::min);
                cands.push((dist, blocks[snap.block_idx].id.clone(), r, c, ctr, n, sid));
            }
        }
    }
    cands.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| (&a.1, a.2, a.3).cmp(&(&b.1, b.2, b.3)))
    });
    let mut placed: Vec<DVec2> = Vec::new();
    for (_, _, _, _, ctr, n, sid) in cands {
        if placed.len() >= MAX_CLIFF_OVS
            || placed
                .iter()
                .any(|p| p.distance(ctr.truncate()) < CLIFF_MIN_GAP_HU)
        {
            continue;
        }
        placed.push(ctr.truncate());
        let st = DVec3::Z.cross(n).normalize_or_zero();
        let bu = if st.length_squared() > 0.25 {
            st
        } else {
            DVec3::X
        };
        out.push(make_info_overlay(
            format!("cliff_ov_{}", placed.len()),
            mat,
            ctr,
            n,
            bu,
            96.0,
            64.0,
            1.0,
            &[sid],
        ));
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn make_info_overlay(
    id: String,
    mat: &str,
    orig: DVec3,
    normal: DVec3,
    bu: DVec3,
    hu: f64,
    hv: f64,
    end_v: f64,
    sids: &[u64],
) -> Entity {
    let n = if normal.length_squared() > 1e-9 {
        normal.normalize()
    } else {
        DVec3::Z
    };
    let mut u = bu - n * bu.dot(n);
    if u.length_squared() <= 1e-9 {
        u = (if n.z.abs() < 0.9 { DVec3::Z } else { DVec3::X }).cross(n);
    }
    u = u.normalize_or_zero();
    let v = n.cross(u).normalize_or_zero();
    let sides = sids
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(" ");
    let mut ent = Entity::point(id, "info_overlay");
    for (k, val) in [
        ("material", mat.to_owned()),
        ("sides", sides),
        ("BasisOrigin", format_origin(orig)),
        ("BasisNormal", format_origin(n)),
        ("BasisU", format_origin(u)),
        ("BasisV", format_origin(v)),
        ("uv0", format_origin(DVec3::new(-hu, -hv, 0.0))),
        ("uv1", format_origin(DVec3::new(-hu, hv, 0.0))),
        ("uv2", format_origin(DVec3::new(hu, hv, 0.0))),
        ("uv3", format_origin(DVec3::new(hu, -hv, 0.0))),
        ("StartU", "0".to_owned()),
        ("EndU", "1".to_owned()),
        ("StartV", "0".to_owned()),
        ("EndV", format!("{:.3}", end_v.max(0.5))),
        ("RenderOrder", "0".to_owned()),
        ("fademindist", "-1".to_owned()),
        ("fademaxdist", "0".to_owned()),
    ] {
        ent.properties.insert(k.to_owned(), val);
    }
    ent
}
