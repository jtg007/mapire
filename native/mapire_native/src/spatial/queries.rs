//! High-speed, watertight `f64` BVH single & batch spatial queries:
//! - Raycast (`first_hit` / `any_hit`) with nearer-child-first traversal & deterministic
//!   tie-breaking by smaller original triangle index (`orig_tri_idx`).
//! - Axis-aligned AABB obstruction queries (solid & water + local supporting tangent plane).
//! - Rotated & slope-aligned slanted OBB obstruction queries (matching `vmf_collision_ghost.py`).
//! - Multi-level vertical ground / Z-drop sampling via CSR 2D XY grid.

use rayon::prelude::*;

use super::bvh_core::{BvhData, BvhNode, KIND_DISPLACEMENT, KIND_WATER};

const RAY_DIR_EPS: f64 = 1e-7;
const RAY_DET_EPS: f64 = 1e-7;
const RAY_BARY_EPS: f64 = 1e-5;
const TIE_EPS: f64 = 1e-12;

#[derive(Clone, Copy, Debug)]
pub struct HitRecord {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub nx: f32,
    pub ny: f32,
    pub nz: f32,
    pub slope_deg: f32,
    pub kind: u8,
    pub source_id: i32,
    pub distance_hu: f64,
    pub orig_tri_idx: u32,
}

#[inline]
fn source_id_allowed(sid: i32, skip: Option<&[i32]>, allow: Option<&[i32]>) -> bool {
    if let Some(a) = allow {
        let found = if a.len() <= 16 {
            a.contains(&sid)
        } else {
            a.binary_search(&sid).is_ok()
        };
        if !found {
            return false;
        }
    }
    if let Some(s) = skip {
        let found = if s.len() <= 16 {
            s.contains(&sid)
        } else {
            s.binary_search(&sid).is_ok()
        };
        if found {
            return false;
        }
    }
    true
}

#[inline]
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
    if let Some(cz) = cut_z {
        if (node.bmin[2] as f64) > cz + 1e-3 {
            return None;
        }
    }
    let tx1 = (node.bmin[0] as f64 - ox) * inv_x;
    let tx2 = (node.bmax[0] as f64 - ox) * inv_x;
    let mut tmin = tx1.min(tx2);
    let mut tmax = tx1.max(tx2);

    let ty1 = (node.bmin[1] as f64 - oy) * inv_y;
    let ty2 = (node.bmax[1] as f64 - oy) * inv_y;
    let tymin = ty1.min(ty2);
    let tymax = ty1.max(ty2);
    if tymin > tmin {
        tmin = tymin;
    }
    if tymax < tmax {
        tmax = tymax;
    }
    if tmax < tmin {
        return None;
    }

    let tz1 = (node.bmin[2] as f64 - oz) * inv_z;
    let tz2 = (node.bmax[2] as f64 - oz) * inv_z;
    let tzmin = tz1.min(tz2);
    let tzmax = tz1.max(tz2);
    if tzmin > tmin {
        tmin = tzmin;
    }
    if tzmax < tmax {
        tmax = tzmax;
    }
    if tmax < min_dist || tmin > max_t || tmax < tmin {
        return None;
    }
    Some(tmin)
}

#[allow(clippy::too_many_arguments)]
pub fn raycast_single_core(
    bvh: &BvhData,
    ox: f64,
    oy: f64,
    oz: f64,
    raw_dx: f64,
    raw_dy: f64,
    raw_dz: f64,
    max_dist: f64,
    min_dist: f64,
    ignore_water: bool,
    cut_z: Option<f64>,
    skip_sorted: Option<&[i32]>,
    allow_sorted: Option<&[i32]>,
) -> Option<HitRecord> {
    if bvh.nodes.is_empty() || max_dist <= min_dist {
        return None;
    }
    if let Some(a) = allow_sorted {
        if a.is_empty() {
            return None;
        }
    }
    let dlen = (raw_dx * raw_dx + raw_dy * raw_dy + raw_dz * raw_dz).sqrt();
    if !dlen.is_finite() || dlen <= RAY_DIR_EPS {
        return None;
    }
    let inv_dl = 1.0 / dlen;
    let dx = raw_dx * inv_dl;
    let dy = raw_dy * inv_dl;
    let dz = raw_dz * inv_dl;

    let inv_x = if dx.abs() > 1e-12 {
        1.0 / dx
    } else {
        1e12_f64.copysign(if dx == 0.0 { 1.0 } else { dx })
    };
    let inv_y = if dy.abs() > 1e-12 {
        1.0 / dy
    } else {
        1e12_f64.copysign(if dy == 0.0 { 1.0 } else { dy })
    };
    let inv_z = if dz.abs() > 1e-12 {
        1.0 / dz
    } else {
        1e12_f64.copysign(if dz == 0.0 { 1.0 } else { dz })
    };

    let nodes = &bvh.nodes;
    let mut best_t = max_dist;
    let mut best_tid: isize = -1;
    let mut best_orig_idx: u32 = u32::MAX;

    // Fixed inline stack (depth 64 handles up to 2^64 balanced triangles without heap allocation).
    let mut stack = [(0usize, f64::NEG_INFINITY); 96];
    let mut sp = 0usize;
    if let Some(root_tmin) = slab_hit(&nodes[0], ox, oy, oz, inv_x, inv_y, inv_z, min_dist, best_t, cut_z) {
        stack[0] = (0, root_tmin);
        sp = 1;
    }

    let has_id_filter = skip_sorted.is_some() || allow_sorted.is_some();

    while sp > 0 {
        sp -= 1;
        let (node_idx, node_tmin) = stack[sp];
        if node_tmin > best_t {
            continue;
        }
        let node = &nodes[node_idx];
        if node.is_leaf() {
            let (s, e) = node.leaf_range();
            for tid in s..e {
                if ignore_water && bvh.kinds[tid] == KIND_WATER {
                    continue;
                }
                if has_id_filter && !source_id_allowed(bvh.source_ids[tid], skip_sorted, allow_sorted) {
                    continue;
                }
                let e1 = bvh.e1[tid];
                let e2 = bvh.e2[tid];
                let e1x = e1[0] as f64;
                let e1y = e1[1] as f64;
                let e1z = e1[2] as f64;
                let e2x = e2[0] as f64;
                let e2y = e2[1] as f64;
                let e2z = e2[2] as f64;

                let px = dy * e2z - dz * e2y;
                let py = dz * e2x - dx * e2z;
                let pz = dx * e2y - dy * e2x;
                let det = e1x * px + e1y * py + e1z * pz;
                if det.abs() <= RAY_DET_EPS {
                    continue;
                }
                let inv_det = 1.0 / det;

                let v0 = bvh.v0[tid];
                let tx = ox - v0[0] as f64;
                let ty = oy - v0[1] as f64;
                let tz = oz - v0[2] as f64;

                let u = (tx * px + ty * py + tz * pz) * inv_det;
                if u < -RAY_BARY_EPS || u > 1.0 + RAY_BARY_EPS {
                    continue;
                }
                let qx = ty * e1z - tz * e1y;
                let qy = tz * e1x - tx * e1z;
                let qz = tx * e1y - ty * e1x;

                let v = (qx * dx + qy * dy + qz * dz) * inv_det;
                if v < -RAY_BARY_EPS || u + v > 1.0 + RAY_BARY_EPS {
                    continue;
                }
                let t = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
                if t < min_dist || t > best_t {
                    continue;
                }
                if let Some(cz) = cut_z {
                    if oz + dz * t > cz + 1e-3 {
                        continue;
                    }
                }
                let orig_idx = bvh.orig_tri_idx[tid];
                let better = if best_tid < 0 {
                    t < best_t
                } else {
                    t < best_t - TIE_EPS || ((t - best_t).abs() <= TIE_EPS && orig_idx < best_orig_idx)
                };
                if better {
                    best_t = t;
                    best_tid = tid as isize;
                    best_orig_idx = orig_idx;
                }
            }
        } else {
            let (li, ri) = node.children();
            let hit_l = slab_hit(&nodes[li], ox, oy, oz, inv_x, inv_y, inv_z, min_dist, best_t, cut_z);
            let hit_r = slab_hit(&nodes[ri], ox, oy, oz, inv_x, inv_y, inv_z, min_dist, best_t, cut_z);
            match (hit_l, hit_r) {
                (Some(tl), Some(tr)) => {
                    // Push farther child first so nearer child is popped first and tightens best_t early.
                    if sp + 2 <= stack.len() {
                        if tl <= tr {
                            stack[sp] = (ri, tr);
                            stack[sp + 1] = (li, tl);
                        } else {
                            stack[sp] = (li, tl);
                            stack[sp + 1] = (ri, tr);
                        }
                        sp += 2;
                    }
                }
                (Some(tl), None) => {
                    if sp < stack.len() {
                        stack[sp] = (li, tl);
                        sp += 1;
                    }
                }
                (None, Some(tr)) => {
                    if sp < stack.len() {
                        stack[sp] = (ri, tr);
                        sp += 1;
                    }
                }
                (None, None) => {}
            }
        }
    }

    if best_tid < 0 {
        return None;
    }
    let tid = best_tid as usize;
    let n = bvh.normals[tid];
    Some(HitRecord {
        x: ox + dx * best_t,
        y: oy + dy * best_t,
        z: oz + dz * best_t,
        nx: n[0],
        ny: n[1],
        nz: n[2],
        slope_deg: bvh.slopes_deg[tid],
        kind: bvh.kinds[tid],
        source_id: bvh.source_ids[tid],
        distance_hu: best_t,
        orig_tri_idx: bvh.orig_tri_idx[tid],
    })
}

#[allow(clippy::too_many_arguments)]
pub fn any_hit_single_core(
    bvh: &BvhData,
    ox: f64,
    oy: f64,
    oz: f64,
    raw_dx: f64,
    raw_dy: f64,
    raw_dz: f64,
    max_dist: f64,
    min_dist: f64,
    ignore_water: bool,
    cut_z: Option<f64>,
    skip_sorted: Option<&[i32]>,
    allow_sorted: Option<&[i32]>,
) -> bool {
    if bvh.nodes.is_empty() || max_dist <= min_dist {
        return false;
    }
    if let Some(a) = allow_sorted {
        if a.is_empty() {
            return false;
        }
    }
    let dlen = (raw_dx * raw_dx + raw_dy * raw_dy + raw_dz * raw_dz).sqrt();
    if !dlen.is_finite() || dlen <= RAY_DIR_EPS {
        return false;
    }
    let inv_dl = 1.0 / dlen;
    let dx = raw_dx * inv_dl;
    let dy = raw_dy * inv_dl;
    let dz = raw_dz * inv_dl;

    let inv_x = if dx.abs() > 1e-12 {
        1.0 / dx
    } else {
        1e12_f64.copysign(if dx == 0.0 { 1.0 } else { dx })
    };
    let inv_y = if dy.abs() > 1e-12 {
        1.0 / dy
    } else {
        1e12_f64.copysign(if dy == 0.0 { 1.0 } else { dy })
    };
    let inv_z = if dz.abs() > 1e-12 {
        1.0 / dz
    } else {
        1e12_f64.copysign(if dz == 0.0 { 1.0 } else { dz })
    };

    let nodes = &bvh.nodes;
    let mut stack = [0usize; 96];
    let mut sp = 0usize;
    if slab_hit(&nodes[0], ox, oy, oz, inv_x, inv_y, inv_z, min_dist, max_dist, cut_z).is_some() {
        stack[0] = 0;
        sp = 1;
    }
    let has_id_filter = skip_sorted.is_some() || allow_sorted.is_some();

    while sp > 0 {
        sp -= 1;
        let node = &nodes[stack[sp]];
        if node.is_leaf() {
            let (s, e) = node.leaf_range();
            for tid in s..e {
                if ignore_water && bvh.kinds[tid] == KIND_WATER {
                    continue;
                }
                if has_id_filter && !source_id_allowed(bvh.source_ids[tid], skip_sorted, allow_sorted) {
                    continue;
                }
                let e1 = bvh.e1[tid];
                let e2 = bvh.e2[tid];
                let e1x = e1[0] as f64;
                let e1y = e1[1] as f64;
                let e1z = e1[2] as f64;
                let e2x = e2[0] as f64;
                let e2y = e2[1] as f64;
                let e2z = e2[2] as f64;

                let px = dy * e2z - dz * e2y;
                let py = dz * e2x - dx * e2z;
                let pz = dx * e2y - dy * e2x;
                let det = e1x * px + e1y * py + e1z * pz;
                if det.abs() <= RAY_DET_EPS {
                    continue;
                }
                let inv_det = 1.0 / det;
                let v0 = bvh.v0[tid];
                let tx = ox - v0[0] as f64;
                let ty = oy - v0[1] as f64;
                let tz = oz - v0[2] as f64;
                let u = (tx * px + ty * py + tz * pz) * inv_det;
                if u < -RAY_BARY_EPS || u > 1.0 + RAY_BARY_EPS {
                    continue;
                }
                let qx = ty * e1z - tz * e1y;
                let qy = tz * e1x - tx * e1z;
                let qz = tx * e1y - ty * e1x;
                let v = (qx * dx + qy * dy + qz * dz) * inv_det;
                if v < -RAY_BARY_EPS || u + v > 1.0 + RAY_BARY_EPS {
                    continue;
                }
                let t = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
                if t >= min_dist && t < max_dist {
                    if let Some(cz) = cut_z {
                        if oz + dz * t > cz + 1e-3 {
                            continue;
                        }
                    }
                    return true;
                }
            }
        } else {
            let (li, ri) = node.children();
            if slab_hit(&nodes[ri], ox, oy, oz, inv_x, inv_y, inv_z, min_dist, max_dist, cut_z).is_some()
                && sp < stack.len()
            {
                stack[sp] = ri;
                sp += 1;
            }
            if slab_hit(&nodes[li], ox, oy, oz, inv_x, inv_y, inv_z, min_dist, max_dist, cut_z).is_some()
                && sp < stack.len()
            {
                stack[sp] = li;
                sp += 1;
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
pub fn query_aabb_obstructions_single_core(
    bvh: &BvhData,
    q_min_x: f64,
    q_min_y: f64,
    q_min_z: f64,
    q_max_x: f64,
    q_max_y: f64,
    q_max_z: f64,
    ground_z: f64,
    ground_gx: f64,
    ground_gy: f64,
    origin_x: f64,
    origin_y: f64,
    ground_lift_hu: f64,
    min_floor_normal_z: f64,
    water_z_floor_margin_hu: f64,
) -> (bool, bool) {
    if bvh.nodes.is_empty() {
        return (false, false);
    }
    let water_min_z = ground_z - water_z_floor_margin_hu;
    let z_search_min = q_min_z.min(water_min_z);
    let eps = 1e-3;

    let mut solid_blocked = false;
    let mut water_blocked = false;
    let nodes = &bvh.nodes;
    let mut stack = [0usize; 96];
    let mut sp = 1usize;

    while sp > 0 {
        sp -= 1;
        let node = &nodes[stack[sp]];
        if (node.bmax[0] as f64) < q_min_x
            || (node.bmin[0] as f64) > q_max_x
            || (node.bmax[1] as f64) < q_min_y
            || (node.bmin[1] as f64) > q_max_y
            || (node.bmax[2] as f64) < z_search_min
            || (node.bmin[2] as f64) > q_max_z
        {
            continue;
        }
        if node.is_leaf() {
            let (s, e) = node.leaf_range();
            for tid in s..e {
                let v0 = bvh.v0[tid];
                let e1 = bvh.e1[tid];
                let e2 = bvh.e2[tid];
                let v1 = [v0[0] + e1[0], v0[1] + e1[1], v0[2] + e1[2]];
                let v2 = [v0[0] + e2[0], v0[1] + e2[1], v0[2] + e2[2]];

                let tmin_x = v0[0].min(v1[0]).min(v2[0]) as f64;
                let tmax_x = v0[0].max(v1[0]).max(v2[0]) as f64;
                if tmax_x < q_min_x + eps || tmin_x > q_max_x - eps {
                    continue;
                }
                let tmin_y = v0[1].min(v1[1]).min(v2[1]) as f64;
                let tmax_y = v0[1].max(v1[1]).max(v2[1]) as f64;
                if tmax_y < q_min_y + eps || tmin_y > q_max_y - eps {
                    continue;
                }
                let tmin_z = v0[2].min(v1[2]).min(v2[2]) as f64;
                let tmax_z = v0[2].max(v1[2]).max(v2[2]) as f64;

                let kind = bvh.kinds[tid];
                if kind == KIND_WATER {
                    if !water_blocked && tmax_z >= water_min_z && tmin_z <= q_max_z {
                        water_blocked = true;
                        if solid_blocked {
                            return (true, true);
                        }
                    }
                } else if !solid_blocked && tmax_z > q_min_z + eps && tmin_z < q_max_z - eps {
                    let p0 = ground_z
                        + ground_gx * (v0[0] as f64 - origin_x)
                        + ground_gy * (v0[1] as f64 - origin_y);
                    let p1 = ground_z
                        + ground_gx * (v1[0] as f64 - origin_x)
                        + ground_gy * (v1[1] as f64 - origin_y);
                    let p2 = ground_z
                        + ground_gx * (v2[0] as f64 - origin_x)
                        + ground_gy * (v2[1] as f64 - origin_y);
                    let lift = ground_lift_hu + eps;
                    let below_plane = (v0[2] as f64) <= p0 + lift
                        && (v1[2] as f64) <= p1 + lift
                        && (v2[2] as f64) <= p2 + lift;
                    let nz = bvh.normals[tid][2] as f64;
                    let is_floor = below_plane
                        && (nz >= min_floor_normal_z
                            || (kind == KIND_DISPLACEMENT && nz.abs() >= min_floor_normal_z));
                    if !is_floor {
                        solid_blocked = true;
                        if water_blocked {
                            return (true, true);
                        }
                    }
                }
            }
        } else {
            let (li, ri) = node.children();
            if sp + 2 <= stack.len() {
                stack[sp] = ri;
                stack[sp + 1] = li;
                sp += 2;
            }
        }
    }

    (solid_blocked, water_blocked)
}

#[allow(clippy::too_many_arguments)]
pub fn query_slanted_obb_obstructions_single_core(
    bvh: &BvhData,
    ox: f64,
    oy: f64,
    oz: f64,
    hx: f64,
    hy: f64,
    height_hu: f64,
    yaw_degrees: f64,
    ground_z: f64,
    ground_gx: f64,
    ground_gy: f64,
    ground_epsilon_hu: f64,
    ground_lift_hu: f64,
    min_floor_normal_z: f64,
    water_max_ford_depth_hu: Option<f64>,
) -> (bool, bool) {
    if bvh.nodes.is_empty() {
        return (false, false);
    }
    let rad = yaw_degrees.to_radians();
    let cos_y = rad.cos();
    let sin_y = rad.sin();
    let ac = cos_y.abs();
    let as_ = sin_y.abs();
    let ax = hx * ac + hy * as_;
    let ay = hx * as_ + hy * ac;

    // Oriented slope half-delta Z across rotated OBB corners.
    let slope_dz = hx * (ground_gx * cos_y + ground_gy * sin_y).abs()
        + hy * (-ground_gx * sin_y + ground_gy * cos_y).abs();

    let q_min_x = ox - ax;
    let q_max_x = ox + ax;
    let q_min_y = oy - ay;
    let q_max_y = oy + ay;
    let q_min_z = oz - slope_dz + ground_epsilon_hu;
    let q_max_z = oz + slope_dz + height_hu;
    let water_min_z = ground_z - slope_dz - 50.0;
    let z_search_min = q_min_z.min(water_min_z);
    let w_thresh = match water_max_ford_depth_hu {
        Some(depth) => ground_z + depth,
        None => water_min_z,
    };
    let eps = 1e-3;

    let mut solid_blocked = false;
    let mut water_blocked = false;
    let nodes = &bvh.nodes;
    let mut stack = [0usize; 96];
    let mut sp = 1usize;

    while sp > 0 {
        sp -= 1;
        let node = &nodes[stack[sp]];
        if (node.bmax[0] as f64) < q_min_x
            || (node.bmin[0] as f64) > q_max_x
            || (node.bmax[1] as f64) < q_min_y
            || (node.bmin[1] as f64) > q_max_y
            || (node.bmax[2] as f64) < z_search_min
            || (node.bmin[2] as f64) > q_max_z
        {
            continue;
        }
        if node.is_leaf() {
            let (s, e) = node.leaf_range();
            for tid in s..e {
                let v0 = bvh.v0[tid];
                let e1 = bvh.e1[tid];
                let e2 = bvh.e2[tid];
                let v1 = [v0[0] + e1[0], v0[1] + e1[1], v0[2] + e1[2]];
                let v2 = [v0[0] + e2[0], v0[1] + e2[1], v0[2] + e2[2]];

                let tmin_x = v0[0].min(v1[0]).min(v2[0]) as f64;
                let tmax_x = v0[0].max(v1[0]).max(v2[0]) as f64;
                if tmax_x < q_min_x + eps || tmin_x > q_max_x - eps {
                    continue;
                }
                let tmin_y = v0[1].min(v1[1]).min(v2[1]) as f64;
                let tmax_y = v0[1].max(v1[1]).max(v2[1]) as f64;
                if tmax_y < q_min_y + eps || tmin_y > q_max_y - eps {
                    continue;
                }

                let dx0 = v0[0] as f64 - ox;
                let dy0 = v0[1] as f64 - oy;
                let dx1 = v1[0] as f64 - ox;
                let dy1 = v1[1] as f64 - oy;
                let dx2 = v2[0] as f64 - ox;
                let dy2 = v2[1] as f64 - oy;

                let lx0 = dx0 * cos_y + dy0 * sin_y;
                let ly0 = -dx0 * sin_y + dy0 * cos_y;
                let lx1 = dx1 * cos_y + dy1 * sin_y;
                let ly1 = -dx1 * sin_y + dy1 * cos_y;
                let lx2 = dx2 * cos_y + dy2 * sin_y;
                let ly2 = -dx2 * sin_y + dy2 * cos_y;

                let lmin_x = lx0.min(lx1).min(lx2);
                let lmax_x = lx0.max(lx1).max(lx2);
                if lmax_x < -hx + eps || lmin_x > hx - eps {
                    continue;
                }
                let lmin_y = ly0.min(ly1).min(ly2);
                let lmax_y = ly0.max(ly1).max(ly2);
                if lmax_y < -hy + eps || lmin_y > hy - eps {
                    continue;
                }

                let kind = bvh.kinds[tid];
                if kind == KIND_WATER {
                    if !water_blocked {
                        let tmin_z = v0[2].min(v1[2]).min(v2[2]) as f64;
                        let tmax_z = v0[2].max(v1[2]).max(v2[2]) as f64;
                        if tmax_z >= w_thresh && tmin_z <= q_max_z {
                            water_blocked = true;
                            if solid_blocked {
                                return (true, true);
                            }
                        }
                    }
                } else if !solid_blocked {
                    let p0 = ground_z + ground_gx * dx0 + ground_gy * dy0;
                    let p1 = ground_z + ground_gx * dx1 + ground_gy * dy1;
                    let p2 = ground_z + ground_gx * dx2 + ground_gy * dy2;
                    let rel0 = v0[2] as f64 - p0;
                    let rel1 = v1[2] as f64 - p1;
                    let rel2 = v2[2] as f64 - p2;
                    let rel_max = rel0.max(rel1).max(rel2);
                    let rel_min = rel0.min(rel1).min(rel2);
                    if rel_max > ground_epsilon_hu + eps && rel_min < height_hu - eps {
                        let below_lift = rel_max <= ground_lift_hu + eps;
                        let nz = bvh.normals[tid][2] as f64;
                        let is_floor = below_lift
                            && (nz >= min_floor_normal_z
                                || (kind == KIND_DISPLACEMENT && nz.abs() >= min_floor_normal_z));
                        if !is_floor {
                            solid_blocked = true;
                            if water_blocked {
                                return (true, true);
                            }
                        }
                    }
                }
            }
        } else {
            let (li, ri) = node.children();
            if sp + 2 <= stack.len() {
                stack[sp] = ri;
                stack[sp + 1] = li;
                sp += 2;
            }
        }
    }

    (solid_blocked, water_blocked)
}

pub fn sample_layers_at_core(
    bvh: &BvhData,
    x: f64,
    y: f64,
    include_water: bool,
    min_upward_nz: f64,
) -> Vec<HitRecord> {
    if bvh.v0.is_empty() || !bvh.bounds.contains_xy(x, y, 1.0) {
        return Vec::new();
    }
    let col = (((x - bvh.bounds.min_x) / bvh.xy_cell_w).floor() as isize)
        .clamp(0, (bvh.xy_grid_nx - 1) as isize) as usize;
    let row = (((y - bvh.bounds.min_y) / bvh.xy_cell_h).floor() as isize)
        .clamp(0, (bvh.xy_grid_ny - 1) as isize) as usize;
    let cell = row * bvh.xy_grid_nx + col;
    let s = bvh.xy_cell_offsets[cell] as usize;
    let e = bvh.xy_cell_offsets[cell + 1] as usize;
    if s >= e {
        return Vec::new();
    }

    let mut raw_hits: Vec<(f64, u32, usize)> = Vec::new();
    for &tid_u32 in &bvh.xy_cell_tris[s..e] {
        let tid = tid_u32 as usize;
        let tmn = bvh.tri_min_xy[tid];
        let tmx = bvh.tri_max_xy[tid];
        if x < (tmn[0] as f64) - 1e-4
            || x > (tmx[0] as f64) + 1e-4
            || y < (tmn[1] as f64) - 1e-4
            || y > (tmx[1] as f64) + 1e-4
        {
            continue;
        }
        let kind = bvh.kinds[tid];
        if !include_water && kind == KIND_WATER {
            continue;
        }
        let nz = bvh.normals[tid][2] as f64;
        if !(nz >= min_upward_nz || (kind == KIND_DISPLACEMENT && nz.abs() >= min_upward_nz)) {
            continue;
        }
        let e1 = bvh.e1[tid];
        let e2 = bvh.e2[tid];
        let e1x = e1[0] as f64;
        let e1y = e1[1] as f64;
        let e2x = e2[0] as f64;
        let e2y = e2[1] as f64;
        let det = e1x * e2y - e1y * e2x;
        if det.abs() <= 1e-6 {
            continue;
        }
        let inv_det = 1.0 / det;
        let v0 = bvh.v0[tid];
        let dx = x - v0[0] as f64;
        let dy = y - v0[1] as f64;
        let u = (dx * e2y - dy * e2x) * inv_det;
        if u < -1e-4 {
            continue;
        }
        let v = (e1x * dy - e1y * dx) * inv_det;
        if v < -1e-4 || u + v > 1.0 + 1e-4 {
            continue;
        }
        let z_val = (v0[2] as f64) + u * (e1[2] as f64) + v * (e2[2] as f64);
        raw_hits.push((z_val, bvh.orig_tri_idx[tid], tid));
    }

    if raw_hits.is_empty() {
        return Vec::new();
    }

    // Highest Z first; deterministic tie-break by smaller original triangle index.
    raw_hits.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut out: Vec<HitRecord> = Vec::with_capacity(raw_hits.len().min(8));
    let mut last_z: Option<f64> = None;
    for (z_val, orig_idx, tid) in raw_hits {
        if let Some(lz) = last_z {
            if (lz - z_val).abs() < 1.0 {
                continue;
            }
        }
        let n = bvh.normals[tid];
        out.push(HitRecord {
            x,
            y,
            z: z_val,
            nx: n[0],
            ny: n[1],
            nz: n[2],
            slope_deg: bvh.slopes_deg[tid],
            kind: bvh.kinds[tid],
            source_id: bvh.source_ids[tid],
            distance_hu: 0.0,
            orig_tri_idx: orig_idx,
        });
        last_z = Some(z_val);
    }
    out
}

pub fn sample_ground_single_core(
    bvh: &BvhData,
    x: f64,
    y: f64,
    ref_z: Option<f64>,
    include_water: bool,
    min_upward_nz: f64,
) -> Option<HitRecord> {
    let layers = sample_layers_at_core(bvh, x, y, include_water, min_upward_nz);
    if layers.is_empty() {
        return None;
    }
    let Some(rz) = ref_z else {
        return Some(layers[0]);
    };
    if layers.len() == 1 {
        return Some(layers[0]);
    }
    for hit in &layers {
        if hit.z <= rz + 64.0 {
            return Some(*hit);
        }
    }
    let mut best = layers[0];
    let mut best_d = (best.z - rz).abs();
    for &hit in &layers[1..] {
        let d = (hit.z - rz).abs();
        if d < best_d {
            best = hit;
            best_d = d;
        }
    }
    Some(best)
}

#[allow(clippy::too_many_arguments)]
pub fn raycast_batch_core(
    bvh: &BvhData,
    origins: &[f32],
    dirs: &[f32],
    max_dist: f64,
    min_dist: f64,
    ignore_water: bool,
    cut_z: Option<f64>,
    skip_sorted: Option<&[i32]>,
    allow_sorted: Option<&[i32]>,
) -> Vec<Option<HitRecord>> {
    let n = origins.len() / 3;
    if n >= 128 {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let b = i * 3;
                raycast_single_core(
                    bvh,
                    origins[b] as f64,
                    origins[b + 1] as f64,
                    origins[b + 2] as f64,
                    dirs[b] as f64,
                    dirs[b + 1] as f64,
                    dirs[b + 2] as f64,
                    max_dist,
                    min_dist,
                    ignore_water,
                    cut_z,
                    skip_sorted,
                    allow_sorted,
                )
            })
            .collect()
    } else {
        (0..n)
            .map(|i| {
                let b = i * 3;
                raycast_single_core(
                    bvh,
                    origins[b] as f64,
                    origins[b + 1] as f64,
                    origins[b + 2] as f64,
                    dirs[b] as f64,
                    dirs[b + 1] as f64,
                    dirs[b + 2] as f64,
                    max_dist,
                    min_dist,
                    ignore_water,
                    cut_z,
                    skip_sorted,
                    allow_sorted,
                )
            })
            .collect()
    }
}

#[allow(clippy::too_many_arguments)]
pub fn any_hit_batch_core(
    bvh: &BvhData,
    origins: &[f32],
    dirs: &[f32],
    max_dists: &[f32],
    min_dist: f64,
    ignore_water: bool,
    cut_z: Option<f64>,
    skip_sorted: Option<&[i32]>,
    allow_sorted: Option<&[i32]>,
) -> Vec<u8> {
    let n = origins.len() / 3;
    let eval = |i: usize| -> u8 {
        let b = i * 3;
        let hit = any_hit_single_core(
            bvh,
            origins[b] as f64,
            origins[b + 1] as f64,
            origins[b + 2] as f64,
            dirs[b] as f64,
            dirs[b + 1] as f64,
            dirs[b + 2] as f64,
            max_dists[i] as f64,
            min_dist,
            ignore_water,
            cut_z,
            skip_sorted,
            allow_sorted,
        );
        u8::from(hit)
    };
    if n >= 128 {
        (0..n).into_par_iter().map(eval).collect()
    } else {
        (0..n).map(eval).collect()
    }
}

pub fn query_aabb_obstructions_batch_core(
    bvh: &BvhData,
    boxes: &[f32],
    ground_planes: &[f32],
    ground_lift_hu: f64,
    min_floor_normal_z: f64,
    water_z_floor_margin_hu: f64,
) -> Vec<u8> {
    let n = boxes.len() / 6;
    let eval = |i: usize| -> u8 {
        let bb = i * 6;
        let gp = i * 5;
        let (s, w) = query_aabb_obstructions_single_core(
            bvh,
            boxes[bb] as f64,
            boxes[bb + 1] as f64,
            boxes[bb + 2] as f64,
            boxes[bb + 3] as f64,
            boxes[bb + 4] as f64,
            boxes[bb + 5] as f64,
            ground_planes[gp] as f64,
            ground_planes[gp + 1] as f64,
            ground_planes[gp + 2] as f64,
            ground_planes[gp + 3] as f64,
            ground_planes[gp + 4] as f64,
            ground_lift_hu,
            min_floor_normal_z,
            water_z_floor_margin_hu,
        );
        (u8::from(s)) | (u8::from(w) << 1)
    };
    if n >= 128 {
        (0..n).into_par_iter().map(eval).collect()
    } else {
        (0..n).map(eval).collect()
    }
}

pub fn query_slanted_obb_obstructions_batch_core(
    bvh: &BvhData,
    obbs: &[f32],
    ground_epsilon_hu: f64,
    ground_lift_hu: f64,
    min_floor_normal_z: f64,
    water_max_ford_depth_hu: Option<f64>,
) -> Vec<u8> {
    let n = obbs.len() / 10;
    let eval = |i: usize| -> u8 {
        let b = i * 10;
        let (s, w) = query_slanted_obb_obstructions_single_core(
            bvh,
            obbs[b] as f64,
            obbs[b + 1] as f64,
            obbs[b + 2] as f64,
            obbs[b + 3] as f64,
            obbs[b + 4] as f64,
            obbs[b + 5] as f64,
            obbs[b + 6] as f64,
            obbs[b + 7] as f64,
            obbs[b + 8] as f64,
            obbs[b + 9] as f64,
            ground_epsilon_hu,
            ground_lift_hu,
            min_floor_normal_z,
            water_max_ford_depth_hu,
        );
        (u8::from(s)) | (u8::from(w) << 1)
    };
    if n >= 128 {
        (0..n).into_par_iter().map(eval).collect()
    } else {
        (0..n).map(eval).collect()
    }
}

pub fn sample_ground_batch_core(
    bvh: &BvhData,
    xy: &[f32],
    ref_z: Option<&[f32]>,
    include_water: bool,
    min_upward_nz: f64,
) -> Vec<Option<HitRecord>> {
    let n = xy.len() / 2;
    let eval = |i: usize| -> Option<HitRecord> {
        let rz = ref_z.and_then(|arr| {
            let v = arr[i] as f64;
            if v.is_finite() {
                Some(v)
            } else {
                None
            }
        });
        sample_ground_single_core(
            bvh,
            xy[i * 2] as f64,
            xy[i * 2 + 1] as f64,
            rz,
            include_water,
            min_upward_nz,
        )
    };
    if n >= 128 {
        (0..n).into_par_iter().map(eval).collect()
    } else {
        (0..n).map(eval).collect()
    }
}
