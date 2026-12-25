//! Single-threaded `f64` median-split BVH with watertight Möller-Trumbore raycasting.
//!
//! Ported from `native/mapire_native/src/spatial/bvh_core.rs` and `queries.rs` with full `f64`
//! precision and deterministic tie-breaking by original triangle index.

use glam::DVec3;

use crate::camera::Ray;

const LEAF_FLAG: u32 = 0x8000_0000;
const COUNT_MASK: u32 = 0x7FFF_FFFF;
const DEFAULT_LEAF_SIZE: usize = 8;
const RAY_DIR_EPS: f64 = 1e-9;
const RAY_DET_EPS: f64 = 1e-10;
const RAY_BARY_EPS: f64 = 1e-6;
const TIE_EPS: f64 = 1e-12;

/// Input triangle submitted to `TriBvh::build`.
#[derive(Debug, Clone, Copy)]
pub struct BvhTriInput {
    pub v0: DVec3,
    pub v1: DVec3,
    pub v2: DVec3,
    pub payload: u32,
}

/// Closest triangle hit returned by `TriBvh::raycast`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BvhHit {
    pub distance: f64,
    pub point: DVec3,
    pub payload: u32,
    pub orig_tri_idx: u32,
}

#[derive(Debug, Clone, Copy)]
struct BvhNode {
    bmin: [f64; 3],
    bmax: [f64; 3],
    left_or_start: u32,
    right_or_count: u32,
}

impl BvhNode {
    #[inline]
    fn is_leaf(&self) -> bool {
        (self.right_or_count & LEAF_FLAG) != 0
    }

    #[inline]
    fn leaf_range(&self) -> (usize, usize) {
        let s = self.left_or_start as usize;
        let c = (self.right_or_count & COUNT_MASK) as usize;
        (s, s + c)
    }

    #[inline]
    fn children(&self) -> (usize, usize) {
        (self.left_or_start as usize, self.right_or_count as usize)
    }

    #[inline]
    fn leaf(bmin: [f64; 3], bmax: [f64; 3], start: u32, count: u32) -> Self {
        Self {
            bmin,
            bmax,
            left_or_start: start,
            right_or_count: LEAF_FLAG | (count & COUNT_MASK),
        }
    }

    #[inline]
    fn internal(bmin: [f64; 3], bmax: [f64; 3], left: u32, right: u32) -> Self {
        Self {
            bmin,
            bmax,
            left_or_start: left,
            right_or_count: right,
        }
    }
}

struct BuildScratch {
    tri_min: Vec<[f64; 3]>,
    tri_max: Vec<[f64; 3]>,
    centroids: Vec<[f64; 3]>,
    orig_tri_idx: Vec<u32>,
}

/// Flat `f64` triangle BVH optimized for deterministic editor ray picking.
#[derive(Debug, Clone, Default)]
pub struct TriBvh {
    nodes: Vec<BvhNode>,
    v0: Vec<[f64; 3]>,
    e1: Vec<[f64; 3]>,
    e2: Vec<[f64; 3]>,
    payloads: Vec<u32>,
    orig_tri_idx: Vec<u32>,
}

impl TriBvh {
    /// Builds a median-split `f64` BVH over `triangles`.
    pub fn build(triangles: &[BvhTriInput]) -> Self {
        if triangles.is_empty() {
            return Self::default();
        }

        let n = triangles.len();
        let mut tmp_v0 = Vec::with_capacity(n);
        let mut tmp_e1 = Vec::with_capacity(n);
        let mut tmp_e2 = Vec::with_capacity(n);
        let mut tmp_payload = Vec::with_capacity(n);
        let mut tmp_orig = Vec::with_capacity(n);
        let mut tri_min = Vec::with_capacity(n);
        let mut tri_max = Vec::with_capacity(n);
        let mut centroids = Vec::with_capacity(n);

        for (i, tri) in triangles.iter().enumerate() {
            let e1 = tri.v1 - tri.v0;
            let e2 = tri.v2 - tri.v0;
            if e1.cross(e2).length_squared() <= 1e-12 {
                continue;
            }
            let mn = tri.v0.min(tri.v1).min(tri.v2);
            let mx = tri.v0.max(tri.v1).max(tri.v2);
            let c = (tri.v0 + tri.v1 + tri.v2) * (1.0 / 3.0);

            tmp_v0.push(tri.v0.to_array());
            tmp_e1.push(e1.to_array());
            tmp_e2.push(e2.to_array());
            tmp_payload.push(tri.payload);
            tmp_orig.push(i as u32);
            tri_min.push(mn.to_array());
            tri_max.push(mx.to_array());
            centroids.push(c.to_array());
        }

        let valid = tmp_v0.len();
        if valid == 0 {
            return Self::default();
        }

        let scratch = BuildScratch {
            tri_min,
            tri_max,
            centroids,
            orig_tri_idx: tmp_orig.clone(),
        };
        let mut order: Vec<u32> = (0..valid as u32).collect();
        let mut nodes = Vec::with_capacity((valid / DEFAULT_LEAF_SIZE) * 2 + 2);
        build_node(
            &mut order,
            0,
            valid,
            DEFAULT_LEAF_SIZE,
            &scratch,
            &mut nodes,
        );

        let mut v0 = Vec::with_capacity(valid);
        let mut e1 = Vec::with_capacity(valid);
        let mut e2 = Vec::with_capacity(valid);
        let mut payloads = Vec::with_capacity(valid);
        let mut orig_tri_idx = Vec::with_capacity(valid);
        for idx_u32 in order {
            let idx = idx_u32 as usize;
            v0.push(tmp_v0[idx]);
            e1.push(tmp_e1[idx]);
            e2.push(tmp_e2[idx]);
            payloads.push(tmp_payload[idx]);
            orig_tri_idx.push(tmp_orig[idx]);
        }

        Self {
            nodes,
            v0,
            e1,
            e2,
            payloads,
            orig_tri_idx,
        }
    }

    /// Number of valid triangles stored in this BVH.
    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.v0.len()
    }

    /// Watertight `f64` Möller-Trumbore closest-hit raycast with nearer-child-first traversal.
    pub fn raycast(
        &self,
        ray: Ray,
        min_dist: f64,
        max_dist: f64,
        cut_z: Option<f64>,
    ) -> Option<BvhHit> {
        if self.nodes.is_empty() || max_dist <= min_dist {
            return None;
        }
        let dlen = ray.dir.length();
        if !dlen.is_finite() || dlen <= RAY_DIR_EPS {
            return None;
        }
        let dir = ray.dir / dlen;
        let ox = ray.origin.x;
        let oy = ray.origin.y;
        let oz = ray.origin.z;
        let dx = dir.x;
        let dy = dir.y;
        let dz = dir.z;

        let inv_x = safe_inv(dx);
        let inv_y = safe_inv(dy);
        let inv_z = safe_inv(dz);

        let mut best_t = max_dist;
        let mut best_tid: isize = -1;
        let mut best_orig = u32::MAX;

        let mut stack = [(0usize, f64::NEG_INFINITY); 96];
        let mut sp = 0usize;
        if let Some(root_tmin) = slab_hit(
            &self.nodes[0],
            ox,
            oy,
            oz,
            inv_x,
            inv_y,
            inv_z,
            min_dist,
            best_t,
            cut_z,
        ) {
            stack[0] = (0, root_tmin);
            sp = 1;
        }

        while sp > 0 {
            sp -= 1;
            let (node_idx, node_tmin) = stack[sp];
            if node_tmin > best_t {
                continue;
            }
            let node = &self.nodes[node_idx];
            if node.is_leaf() {
                let (s, e) = node.leaf_range();
                for tid in s..e {
                    let e1 = self.e1[tid];
                    let e2 = self.e2[tid];
                    let px = dy * e2[2] - dz * e2[1];
                    let py = dz * e2[0] - dx * e2[2];
                    let pz = dx * e2[1] - dy * e2[0];
                    let det = e1[0] * px + e1[1] * py + e1[2] * pz;
                    if det.abs() <= RAY_DET_EPS {
                        continue;
                    }
                    let inv_det = 1.0 / det;

                    let v0 = self.v0[tid];
                    let tx = ox - v0[0];
                    let ty = oy - v0[1];
                    let tz = oz - v0[2];

                    let u = (tx * px + ty * py + tz * pz) * inv_det;
                    if !(-RAY_BARY_EPS..=1.0 + RAY_BARY_EPS).contains(&u) {
                        continue;
                    }
                    let qx = ty * e1[2] - tz * e1[1];
                    let qy = tz * e1[0] - tx * e1[2];
                    let qz = tx * e1[1] - ty * e1[0];

                    let v = (qx * dx + qy * dy + qz * dz) * inv_det;
                    if v < -RAY_BARY_EPS || u + v > 1.0 + RAY_BARY_EPS {
                        continue;
                    }
                    let t = (e2[0] * qx + e2[1] * qy + e2[2] * qz) * inv_det;
                    if t < min_dist || t > best_t {
                        continue;
                    }
                    if let Some(cz) = cut_z
                        && oz + dz * t > cz + 1e-3
                    {
                        continue;
                    }
                    let orig_idx = self.orig_tri_idx[tid];
                    let better = if best_tid < 0 {
                        t < best_t
                    } else {
                        t < best_t - TIE_EPS
                            || ((t - best_t).abs() <= TIE_EPS && orig_idx < best_orig)
                    };
                    if better {
                        best_t = t;
                        best_tid = tid as isize;
                        best_orig = orig_idx;
                    }
                }
            } else {
                let (li, ri) = node.children();
                let hit_l = slab_hit(
                    &self.nodes[li],
                    ox,
                    oy,
                    oz,
                    inv_x,
                    inv_y,
                    inv_z,
                    min_dist,
                    best_t,
                    cut_z,
                );
                let hit_r = slab_hit(
                    &self.nodes[ri],
                    ox,
                    oy,
                    oz,
                    inv_x,
                    inv_y,
                    inv_z,
                    min_dist,
                    best_t,
                    cut_z,
                );
                match (hit_l, hit_r) {
                    (Some(tl), Some(tr)) if sp + 2 <= stack.len() => {
                        if tl <= tr {
                            stack[sp] = (ri, tr);
                            stack[sp + 1] = (li, tl);
                        } else {
                            stack[sp] = (li, tl);
                            stack[sp + 1] = (ri, tr);
                        }
                        sp += 2;
                    }
                    (Some(tl), None) if sp < stack.len() => {
                        stack[sp] = (li, tl);
                        sp += 1;
                    }
                    (None, Some(tr)) if sp < stack.len() => {
                        stack[sp] = (ri, tr);
                        sp += 1;
                    }
                    _ => {}
                }
            }
        }

        if best_tid < 0 {
            return None;
        }
        let tid = best_tid as usize;
        Some(BvhHit {
            distance: best_t,
            point: ray.origin + dir * best_t,
            payload: self.payloads[tid],
            orig_tri_idx: best_orig,
        })
    }
}

fn build_node(
    order: &mut [u32],
    start: usize,
    end: usize,
    leaf_size: usize,
    scratch: &BuildScratch,
    nodes: &mut Vec<BvhNode>,
) -> u32 {
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut cmin = [f64::INFINITY; 3];
    let mut cmax = [f64::NEG_INFINITY; 3];

    for &idx_u32 in &order[start..end] {
        let i = idx_u32 as usize;
        for a in 0..3 {
            bmin[a] = bmin[a].min(scratch.tri_min[i][a]);
            bmax[a] = bmax[a].max(scratch.tri_max[i][a]);
            cmin[a] = cmin[a].min(scratch.centroids[i][a]);
            cmax[a] = cmax[a].max(scratch.centroids[i][a]);
        }
    }

    let count = end - start;
    let node_idx = nodes.len() as u32;
    if count <= leaf_size {
        nodes.push(BvhNode::leaf(bmin, bmax, start as u32, count as u32));
        return node_idx;
    }

    let ext = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };
    if ext[axis] <= 1e-6 {
        nodes.push(BvhNode::leaf(bmin, bmax, start as u32, count as u32));
        return node_idx;
    }

    let mid_local = count / 2;
    order[start..end].select_nth_unstable_by(mid_local, |&a, &b| {
        scratch.centroids[a as usize][axis]
            .total_cmp(&scratch.centroids[b as usize][axis])
            .then_with(|| scratch.orig_tri_idx[a as usize].cmp(&scratch.orig_tri_idx[b as usize]))
    });
    let mid = start + mid_local;

    nodes.push(BvhNode::internal(bmin, bmax, 0, 0));
    let left_idx = build_node(order, start, mid, leaf_size, scratch, nodes);
    let right_idx = build_node(order, mid, end, leaf_size, scratch, nodes);
    nodes[node_idx as usize] = BvhNode::internal(bmin, bmax, left_idx, right_idx);
    node_idx
}

#[inline]
fn safe_inv(d: f64) -> f64 {
    if d.abs() > 1e-12 {
        1.0 / d
    } else {
        1e12_f64.copysign(if d == 0.0 { 1.0 } else { d })
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn slab_hit(
    node: &BvhNode,
    ox: f64,
    oy: f64,
    oz: f64,
    inv_x: f64,
    inv_y: f64,
    inv_z: f64,
    min_dist: f64,
    max_t: f64,
    cut_z: Option<f64>,
) -> Option<f64> {
    if let Some(cz) = cut_z
        && node.bmin[2] > cz + 1e-3
    {
        return None;
    }
    let tx1 = (node.bmin[0] - ox) * inv_x;
    let tx2 = (node.bmax[0] - ox) * inv_x;
    let mut tmin = tx1.min(tx2);
    let mut tmax = tx1.max(tx2);

    let ty1 = (node.bmin[1] - oy) * inv_y;
    let ty2 = (node.bmax[1] - oy) * inv_y;
    tmin = tmin.max(ty1.min(ty2));
    tmax = tmax.min(ty1.max(ty2));
    if tmax < tmin {
        return None;
    }

    let tz1 = (node.bmin[2] - oz) * inv_z;
    let tz2 = (node.bmax[2] - oz) * inv_z;
    tmin = tmin.max(tz1.min(tz2));
    tmax = tmax.min(tz1.max(tz2));
    if tmax < min_dist || tmin > max_t || tmax < tmin {
        return None;
    }
    Some(tmin)
}
