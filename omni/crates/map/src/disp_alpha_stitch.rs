//! 3D cross-tile displacement alpha seam stitching and Power-2/3/4 T-junction interpolation.

use std::collections::{BTreeMap, BTreeSet};

use glam::{DVec2, DVec3};

use crate::disp_grid::clean_alpha;
use crate::disp_paint::{
    ALPHA_SEAM_TOL_3D_HU, base_pts_match_3d, read_snap_alphas, write_back_alphas, xyz_bucket,
};
use crate::disp_stitch::{collect_disp_snaps, overlaps_3d, uf_find, uf_union};
use crate::model::Block;

/// Stitches vertex `alphas` across coincident 3D border edges (`<= 0.75 HU` in 3D base pos) and
/// resolves Power-2/3/4 T-junction alpha midpoints so `WorldVertexTransition` has zero hard seams.
pub fn stitch_displacement_alphas(blocks: &mut [Block], touched_ids: &[String]) -> usize {
    let touched: Option<BTreeSet<&str>> =
        (!touched_ids.is_empty()).then(|| touched_ids.iter().map(String::as_str).collect());
    let snaps = collect_disp_snaps(
        blocks,
        touched.as_ref(),
        Some((DVec2::splat(-1e12), DVec2::splat(1e12), 0.0)),
    );
    if snaps.len() < 2 {
        return 0;
    }
    let active: Vec<usize> = if touched.is_none() {
        (0..snaps.len()).collect()
    } else {
        let boxes: Vec<_> = snaps
            .iter()
            .filter(|s| s.is_target)
            .map(|s| (s.base_min, s.base_max))
            .collect();
        snaps
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                s.is_target
                    || boxes.iter().any(|&(a, b)| {
                        overlaps_3d(s.base_min, s.base_max, a, b, ALPHA_SEAM_TOL_3D_HU)
                    })
            })
            .map(|(i, _)| i)
            .collect()
    };
    if active.len() < 2 {
        return 0;
    }

    let mut working: Vec<Vec<f32>> = snaps.iter().map(|s| read_snap_alphas(blocks, s)).collect();
    let mut borders = Vec::new();
    let mut buckets: BTreeMap<(i64, i64, i64), Vec<usize>> = BTreeMap::new();
    for &si in &active {
        let s = &snaps[si];
        for r in 0..s.side {
            for c in 0..s.side {
                if r == 0 || r == s.side - 1 || c == 0 || c == s.side - 1 {
                    let vi = r * s.side + c;
                    let bp = s.base_positions[vi];
                    buckets
                        .entry(xyz_bucket(bp))
                        .or_default()
                        .push(borders.len());
                    borders.push((si, vi, bp, working[si][vi], s.is_target));
                }
            }
        }
    }
    let mut parent: Vec<usize> = (0..borders.len()).collect();
    for (bi, &(si, _, bp, _, _)) in borders.iter().enumerate() {
        let (bx, by, bz) = xyz_bucket(bp);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    for &bj in buckets
                        .get(&(bx + dx, by + dy, bz + dz))
                        .into_iter()
                        .flatten()
                    {
                        if bj > bi && borders[bj].0 != si && base_pts_match_3d(bp, borders[bj].2) {
                            uf_union(&mut parent, bi, bj);
                        }
                    }
                }
            }
        }
    }
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for bi in 0..borders.len() {
        groups.entry(uf_find(&mut parent, bi)).or_default().push(bi);
    }
    for members in groups.values() {
        if members.len() < 2 || (touched.is_some() && !members.iter().any(|&m| borders[m].4)) {
            continue;
        }
        let avg = members
            .iter()
            .map(|&m| f64::from(borders[m].3))
            .sum::<f64>()
            / (members.len() as f64);
        let alpha = clean_alpha(avg as f32);
        for &m in members {
            working[borders[m].0][borders[m].1] = alpha;
        }
    }
    // Step 2: Power-2/3/4 T-junction alpha interpolation along 3D base border edges.
    let mut edges = Vec::new();
    for &si in &active {
        let (s, n) = (&snaps[si], snaps[si].side);
        for k in 0..(n - 1) {
            for (a, b) in [
                (k, k + 1),
                ((n - 1) * n + k, (n - 1) * n + k + 1),
                (k * n, (k + 1) * n),
                (k * n + n - 1, (k + 1) * n + n - 1),
            ] {
                edges.push((
                    si,
                    s.is_target,
                    s.base_positions[a],
                    s.base_positions[b],
                    working[si][a],
                    working[si][b],
                ));
            }
        }
    }
    for &(si, vi, bp, _, is_target) in &borders {
        let mut best: Option<(f64, f32)> = None;
        for &(esi, etarget, b0, b1, a0, a1) in &edges {
            if esi == si
                || snaps[esi].side >= snaps[si].side
                || (touched.is_some() && !is_target && !etarget)
            {
                continue;
            }
            if let Some((d, t)) = point_on_base_edge_3d(bp, b0, b1)
                && best.is_none_or(|(bd, _)| d < bd)
            {
                let a = f64::from(a0) + (f64::from(a1) - f64::from(a0)) * t;
                best = Some((d, clean_alpha(a as f32)));
            }
        }
        if let Some((_, a)) = best {
            working[si][vi] = a;
        }
    }
    active
        .iter()
        .map(|&si| write_back_alphas(blocks, &snaps[si], &working[si]))
        .sum()
}

fn point_on_base_edge_3d(p: DVec3, a: DVec3, b: DVec3) -> Option<(f64, f64)> {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq < 1e-6 {
        return None;
    }
    let t = (p - a).dot(ab) / len_sq;
    if !(0.01..=0.99).contains(&t) {
        return None;
    }
    let d = p.distance(a.lerp(b, t));
    (d <= ALPHA_SEAM_TOL_3D_HU).then_some((d, t))
}
