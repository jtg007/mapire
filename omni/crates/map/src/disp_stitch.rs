//! Displacement seam stitching (including Power-2/3 T-junctions), height sampling for
//! prop/entity auto-regrounding, and brush-to-displacement conversion.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::{DVec2, DVec3};

use crate::disp_grid::{DisplacementGrid, reduce_face_to_quad_ccw, sanitize_face_normal};
use crate::error::GeometryError;
use crate::lightmap_smooth::{face_luxel_dimensions, min_safe_lightmap_scale};
use crate::model::Block;

const SEAM_TOL_XY_HU: f64 = 0.75;
const SEAM_TOL_Z_BASE_HU: f64 = 2.0;
const CHANGE_EPS_SQ: f64 = 1e-18;
const TOOL_NODRAW: &str = "TOOLS/TOOLSNODRAW";

pub(crate) struct DispPatchSnap {
    pub block_idx: usize,
    pub face_idx: usize,
    pub side: usize,
    pub face_normal: DVec3,
    pub positions: Vec<DVec3>,
    pub base_positions: Vec<DVec3>,
    pub base_min: DVec3,
    pub base_max: DVec3,
    pub is_target: bool,
}

const HEIGHT_CELL_HU: f64 = 512.0;

/// Pre-reconstructed 2D bucketed index over displacement patches for fast repeated height queries.
pub(crate) struct DispHeightIndex {
    snaps: Vec<(DispPatchSnap, DVec2, DVec2)>,
    buckets: BTreeMap<(i64, i64), Vec<usize>>,
}

impl DispHeightIndex {
    pub(crate) fn from_blocks(blocks: &[Block], lo: DVec2, hi: DVec2) -> Self {
        let raw = collect_disp_snaps(blocks, None, Some((lo, hi, 4.0)));
        let mut snaps = Vec::with_capacity(raw.len());
        let mut buckets: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
        for snap in raw {
            if crate::skybox_ring_geom::is_skybox_ring_block(&blocks[snap.block_idx]) {
                continue;
            }
            let Some((wmin, wmax)) = bounds_of(&snap.positions) else {
                continue;
            };
            let (smin, smax) = (wmin.truncate(), wmax.truncate());
            let idx = snaps.len();
            let (cx0, cy0) = (
                ((smin.x - 1e-4) / HEIGHT_CELL_HU).floor() as i64,
                ((smin.y - 1e-4) / HEIGHT_CELL_HU).floor() as i64,
            );
            let (cx1, cy1) = (
                ((smax.x + 1e-4) / HEIGHT_CELL_HU).floor() as i64,
                ((smax.y + 1e-4) / HEIGHT_CELL_HU).floor() as i64,
            );
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    buckets.entry((cx, cy)).or_default().push(idx);
                }
            }
            snaps.push((snap, smin, smax));
        }
        Self { snaps, buckets }
    }

    pub(crate) fn sample_z(&self, x: f64, y: f64) -> Option<f64> {
        let cell = (
            (x / HEIGHT_CELL_HU).floor() as i64,
            (y / HEIGHT_CELL_HU).floor() as i64,
        );
        let cands = self.buckets.get(&cell)?;
        let pt = DVec2::new(x, y);
        let mut best: Option<f64> = None;
        for &idx in cands {
            let (snap, lo, hi) = &self.snaps[idx];
            if x < lo.x - 1e-4 || x > hi.x + 1e-4 || y < lo.y - 1e-4 || y > hi.y + 1e-4 {
                continue;
            }
            let (s, pos) = (snap.side, &snap.positions);
            for r in 0..(s - 1) {
                for c in 0..(s - 1) {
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
                    for (a, b, d) in tris {
                        if let Some((z, _)) =
                            barycentric_z_normal(pt, pos[a], pos[b], pos[d], snap.face_normal)
                            && best.is_none_or(|cz| z > cz)
                        {
                            best = Some(z);
                        }
                    }
                }
            }
        }
        best
    }
}

impl DispPatchSnap {
    pub(crate) fn write_back_changed(&self, blocks: &mut [Block], next: &[DVec3]) -> usize {
        let changed: Vec<(usize, DVec3)> = self
            .positions
            .iter()
            .zip(next.iter())
            .enumerate()
            .filter_map(|(i, (&a, &b))| {
                (b.is_finite() && a.distance_squared(b) > CHANGE_EPS_SQ).then_some((i, b))
            })
            .collect();
        if changed.is_empty() {
            return 0;
        }
        let mut count = 0;
        if let Some(disp) = blocks[self.block_idx].faces[self.face_idx]
            .displacement
            .as_mut()
        {
            let grid = Arc::make_mut(disp);
            for (i, target) in changed {
                grid.set_vertex_world_pos(
                    i / self.side,
                    i % self.side,
                    self.base_positions[i],
                    self.face_normal,
                    target,
                );
                count += 1;
            }
        }
        count
    }
}

pub(crate) fn collect_disp_snaps(
    blocks: &[Block],
    filter_ids: Option<&BTreeSet<&str>>,
    xy_query: Option<(DVec2, DVec2, f64)>,
) -> Vec<DispPatchSnap> {
    let mut snaps = Vec::new();
    for (bi, block) in blocks.iter().enumerate() {
        if !block.faces.iter().any(|f| f.displacement.is_some()) {
            continue;
        }
        let is_target = filter_ids.is_none_or(|set| set.contains(block.id.as_str()));
        if !is_target && xy_query.is_none() {
            continue;
        }
        let Ok(rec) = block.reconstruct() else {
            continue;
        };
        for rf in &rec.faces {
            let Some(grid) = block
                .faces
                .get(rf.face_index)
                .and_then(|f| f.displacement.as_ref())
            else {
                continue;
            };
            let face_normal = sanitize_face_normal(rf.normal_out);
            let Some((positions, base_positions)) =
                grid.eval_world_positions(&rf.vertices, face_normal)
            else {
                continue;
            };
            let (Some((base_min, base_max)), Some((world_min, world_max))) =
                (bounds_of(&base_positions), bounds_of(&positions))
            else {
                continue;
            };
            if let Some((qmin, qmax, pad)) = xy_query {
                let (omin, omax) = (world_min.min(base_min), world_max.max(base_max));
                if omax.x + pad < qmin.x
                    || omin.x - pad > qmax.x
                    || omax.y + pad < qmin.y
                    || omin.y - pad > qmax.y
                {
                    continue;
                }
            }
            snaps.push(DispPatchSnap {
                block_idx: bi,
                face_idx: rf.face_index,
                side: grid.side(),
                face_normal,
                positions,
                base_positions,
                base_min,
                base_max,
                is_target,
            });
        }
    }
    snaps
}

/// Stitches coincident border vertices (`<= 0.75 HU` in base `(x, y)`) and resolves Power-2/3/4
/// T-junction midpoints via linear interpolation. Returns the count of moved border vertices.
pub fn stitch_displacement_seams(blocks: &mut [Block], touched_ids: &[String]) -> usize {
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
        let pad = SEAM_TOL_XY_HU + SEAM_TOL_Z_BASE_HU;
        snaps
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                s.is_target
                    || boxes
                        .iter()
                        .any(|&(a, b)| overlaps_3d(s.base_min, s.base_max, a, b, pad))
            })
            .map(|(i, _)| i)
            .collect()
    };
    if active.len() < 2 {
        return 0;
    }

    let mut working: Vec<Vec<DVec3>> = snaps.iter().map(|s| s.positions.clone()).collect();
    let mut borders = Vec::new();
    let mut buckets: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
    for &si in &active {
        let s = &snaps[si];
        for r in 0..s.side {
            for c in 0..s.side {
                if r == 0 || r == s.side - 1 || c == 0 || c == s.side - 1 {
                    let vi = r * s.side + c;
                    let bp = s.base_positions[vi];
                    buckets
                        .entry(xy_bucket(bp))
                        .or_default()
                        .push(borders.len());
                    borders.push((si, vi, bp, s.positions[vi], s.is_target));
                }
            }
        }
    }

    let mut parent: Vec<usize> = (0..borders.len()).collect();
    for (bi, &(si, _, bp, _, _)) in borders.iter().enumerate() {
        let (bx, by) = xy_bucket(bp);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for &bj in buckets.get(&(bx + dx, by + dy)).into_iter().flatten() {
                    if bj > bi && borders[bj].0 != si && base_pts_match(bp, borders[bj].2) {
                        uf_union(&mut parent, bi, bj);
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
        let avg = members.iter().map(|&m| borders[m].3).sum::<DVec3>() / (members.len() as f64);
        for &m in members {
            working[borders[m].0][borders[m].1] = avg;
        }
    }

    // Step 2: Power-2 <-> Power-3 (and 3 <-> 4) T-junction linear interpolation.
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
        let mut best: Option<(f64, DVec3)> = None;
        for &(esi, etarget, b0, b1, w0, w1) in &edges {
            if esi == si
                || snaps[esi].side >= snaps[si].side
                || (touched.is_some() && !is_target && !etarget)
            {
                continue;
            }
            if let Some((d, t)) = point_on_base_edge(bp, b0, b1)
                && best.is_none_or(|(bd, _)| d < bd)
            {
                best = Some((d, w0.lerp(w1, t)));
            }
        }
        if let Some((_, p)) = best {
            working[si][vi] = p;
        }
    }
    active
        .iter()
        .map(|&si| snaps[si].write_back_changed(blocks, &working[si]))
        .sum()
}

/// Fast AABB-pruned barycentric height query (`max Z`) across typed displacement grids.
pub fn sample_displacement_height_at(
    blocks: &[Block],
    x: f64,
    y: f64,
    filter_ids: Option<&BTreeSet<String>>,
) -> Option<f64> {
    sample_disp_height_normal(blocks, x, y, filter_ids).map(|(z, _)| z)
}

/// Whether `pt` surely lies outside of everything the displacements of `block` reach, told by its
/// side planes alone. Rebuilding every tile for every question would take seconds on big maps.
fn is_beside(block: &Block, pt: DVec2) -> bool {
    let sides = block.faces.iter().map(|f| &f.plane);
    let sides = sides.filter(|p| p.normal.z.abs() < 1e-6);
    let gaps = sides.map(|p| p.normal.truncate().dot(pt) - p.distance);
    let outside = gaps.fold(0.0, f64::max);
    if outside <= 1.0 {
        return false;
    }
    let reach = block.faces.iter().filter_map(|f| f.displacement.as_ref());
    let reach = reach.flat_map(|d| {
        let moved = d.normals.iter().zip(&d.distances).zip(&d.offsets);
        moved.map(|((n, dist), o)| {
            let side = DVec2::new(n[0] * dist + o[0], n[1] * dist + o[1]);
            side.length() + d.elevation.abs()
        })
    });
    let farthest = reach.fold(0.0, f64::max);
    outside > farthest + 1.0
}

/// Fast AABB-pruned barycentric `(max Z, outward unit normal)` query across displacement grids.
pub(crate) fn sample_disp_height_normal(
    blocks: &[Block],
    x: f64,
    y: f64,
    filter_ids: Option<&BTreeSet<String>>,
) -> Option<(f64, DVec3)> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    let pt = DVec2::new(x, y);
    let mut best: Option<(f64, DVec3)> = None;
    for block in blocks {
        if filter_ids.is_some_and(|ids| !ids.contains(&block.id))
            || !block.faces.iter().any(|f| f.displacement.is_some())
            || is_beside(block, pt)
        {
            continue;
        }
        let Ok(rec) = block.reconstruct() else {
            continue;
        };
        for rf in &rec.faces {
            let Some(grid) = block
                .faces
                .get(rf.face_index)
                .and_then(|f| f.displacement.as_ref())
            else {
                continue;
            };
            let face_n = sanitize_face_normal(rf.normal_out);
            let Some((pos, _)) = grid.eval_world_positions(&rf.vertices, face_n) else {
                continue;
            };
            let Some((lo, hi)) = bounds_of(&pos) else {
                continue;
            };
            if x < lo.x - 1e-4 || x > hi.x + 1e-4 || y < lo.y - 1e-4 || y > hi.y + 1e-4 {
                continue;
            }
            let s = grid.side();
            for r in 0..(s - 1) {
                for c in 0..(s - 1) {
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
                    for (a, b, d) in tris {
                        if let Some(hit) = barycentric_z_normal(pt, pos[a], pos[b], pos[d], face_n)
                            && best.is_none_or(|(cz, _)| hit.0 > cz)
                        {
                            best = Some(hit);
                        }
                    }
                }
            }
        }
    }
    best
}

/// Converts selected face(s) (or top `+Z` face if empty) into flat `Arc<DisplacementGrid>`, sets
/// remaining faces to `"TOOLS/TOOLSNODRAW"`, and enforces safe lightmap scale (`<= 126` luxels).
pub fn create_displacement_on_block(
    block: &mut Block,
    face_indices: &[usize],
    power: u8,
) -> Result<usize, GeometryError> {
    if !(2..=4).contains(&power) {
        return Err(GeometryError::DegenerateBounds);
    }
    let rec = block.reconstruct()?;
    let targets: BTreeSet<usize> = if face_indices.is_empty() {
        let top = rec
            .faces
            .iter()
            .filter(|f| f.vertices.len() >= 4)
            .max_by(|a, b| a.normal_out.z.total_cmp(&b.normal_out.z))
            .ok_or(GeometryError::InvalidFaceIndex {
                index: 0,
                face_count: block.faces.len(),
            })?;
        BTreeSet::from([top.face_index])
    } else {
        let mut set = BTreeSet::new();
        for &idx in face_indices {
            if idx >= block.faces.len() {
                return Err(GeometryError::InvalidFaceIndex {
                    index: idx,
                    face_count: block.faces.len(),
                });
            }
            set.insert(idx);
        }
        set
    };
    for &idx in &targets {
        let rf = rec
            .faces
            .iter()
            .find(|f| f.face_index == idx)
            .ok_or(GeometryError::DegenerateBounds)?;
        let quad = reduce_face_to_quad_ccw(&rf.vertices).ok_or(GeometryError::DegenerateBounds)?;
        let face = &mut block.faces[idx];
        let scale = f64::from(face.lightmap_scale.max(1));
        let (u_lux, v_lux) = face_luxel_dimensions(face, &rf.vertices);
        face.lightmap_scale = min_safe_lightmap_scale(
            (u_lux - 1.0) * scale,
            (v_lux - 1.0) * scale,
            face.lightmap_scale,
        );
        face.displacement = Some(Arc::new(DisplacementGrid::flat(power, quad[0].to_array())?));
    }
    for (i, face) in block.faces.iter_mut().enumerate() {
        if !targets.contains(&i) && face.displacement.is_none() {
            face.material = TOOL_NODRAW.to_owned();
        }
    }
    Ok(targets.len())
}

pub(crate) fn bounds_of(pts: &[DVec3]) -> Option<(DVec3, DVec3)> {
    let (mut mn, mut mx) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
    for &p in pts {
        mn = mn.min(p);
        mx = mx.max(p);
    }
    (!pts.is_empty() && mn.is_finite() && mx.is_finite()).then_some((mn, mx))
}

#[inline]
pub(crate) fn xy_bucket(p: DVec3) -> (i64, i64) {
    (p.x.round() as i64, p.y.round() as i64)
}

#[inline]
pub(crate) fn base_pts_match(a: DVec3, b: DVec3) -> bool {
    let (dx, dy) = (a.x - b.x, a.y - b.y);
    dx * dx + dy * dy <= SEAM_TOL_XY_HU * SEAM_TOL_XY_HU && (a.z - b.z).abs() <= SEAM_TOL_Z_BASE_HU
}

fn point_on_base_edge(p: DVec3, a: DVec3, b: DVec3) -> Option<(f64, f64)> {
    let ab = b.truncate() - a.truncate();
    let len_sq = ab.length_squared();
    let t = if len_sq < 1e-6 {
        return None;
    } else {
        (p.truncate() - a.truncate()).dot(ab) / len_sq
    };
    if !(0.01..=0.99).contains(&t) {
        return None;
    }
    let q = a.lerp(b, t);
    let d = p.truncate().distance(q.truncate());
    (d <= SEAM_TOL_XY_HU && (p.z - q.z).abs() <= SEAM_TOL_Z_BASE_HU).then_some((d, t))
}

pub(crate) fn overlaps_3d(amin: DVec3, amax: DVec3, bmin: DVec3, bmax: DVec3, pad: f64) -> bool {
    amax.x + pad >= bmin.x
        && amin.x - pad <= bmax.x
        && amax.y + pad >= bmin.y
        && amin.y - pad <= bmax.y
        && amax.z + pad >= bmin.z
        && amin.z - pad <= bmax.z
}

fn barycentric_z_normal(
    p: DVec2,
    a: DVec3,
    b: DVec3,
    c: DVec3,
    fallback: DVec3,
) -> Option<(f64, DVec3)> {
    let (v0, v1, v2) = (
        b.truncate() - a.truncate(),
        c.truncate() - a.truncate(),
        p - a.truncate(),
    );
    let denom = v0.x * v1.y - v1.x * v0.y;
    if denom.abs() < 1e-9 {
        return None;
    }
    let inv = 1.0 / denom;
    let (u, v) = (
        (v2.x * v1.y - v1.x * v2.y) * inv,
        (v0.x * v2.y - v2.x * v0.y) * inv,
    );
    let w = 1.0 - u - v;
    if u < -1e-6 || v < -1e-6 || w < -1e-6 {
        return None;
    }
    let z = w * a.z + u * b.z + v * c.z;
    if !z.is_finite() {
        return None;
    }
    let mut n = (b - a).cross(c - a).normalize_or_zero();
    if n.length_squared() < 0.25 {
        n = fallback;
    } else if n.dot(fallback) < 0.0 {
        n = -n;
    }
    Some((z, n))
}

pub(crate) fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

pub(crate) fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let (ra, rb) = (uf_find(parent, a), uf_find(parent, b));
    if ra != rb {
        parent[rb] = ra;
    }
}
