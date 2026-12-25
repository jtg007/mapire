//! Pure BVH construction, ray/triangle/AABB, and OBB/hull geometry helpers for `playtest_bvh`.

use glam::DVec3;

use crate::collision_sat::SAT_EPS;
use crate::geometry::Aabb;

const BVH_LEAF_SIZE: usize = 6;

pub(crate) struct BvhTri {
    pub bounds: Aabb,
    pub v0: DVec3,
    pub v1: DVec3,
    pub v2: DVec3,
    pub normal: DVec3,
    pub mask: u8,
    pub source_idx: u32,
}

pub(crate) struct BvhNode {
    pub bounds: Aabb,
    pub left: usize,
    pub right: usize,
    pub start: usize,
    pub count: usize,
    pub mask_union: u8,
}

pub(crate) struct SolidHull {
    pub bounds: Aabb,
    pub planes: Vec<(DVec3, f64)>,
    pub mask: u8,
    pub source_idx: u32,
}

pub(crate) struct WaterVolume {
    pub bounds: Aabb,
    pub top_z: f64,
}

pub(crate) fn build_bvh_node(
    tris: &mut [BvhTri],
    nodes: &mut Vec<BvhNode>,
    start: usize,
    end: usize,
) -> usize {
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    let mut mask_union = 0u8;
    for t in &tris[start..end] {
        lo = lo.min(t.bounds.min);
        hi = hi.max(t.bounds.max);
        mask_union |= t.mask;
    }
    let bounds = Aabb { min: lo, max: hi };
    let idx = nodes.len();
    let count = end - start;
    nodes.push(BvhNode {
        bounds,
        left: 0,
        right: 0,
        start,
        count: 0,
        mask_union,
    });
    if count <= BVH_LEAF_SIZE {
        nodes[idx].count = count;
        return idx;
    }
    let sz = bounds.size();
    let axis = if sz.x >= sz.y && sz.x >= sz.z {
        0
    } else if sz.y >= sz.z {
        1
    } else {
        2
    };
    let mid = start + count / 2;
    tris[start..end].select_nth_unstable_by(mid - start, |a, b| {
        a.bounds.center()[axis].total_cmp(&b.bounds.center()[axis])
    });
    let left = build_bvh_node(tris, nodes, start, mid);
    let right = build_bvh_node(tris, nodes, mid, end);
    nodes[idx].left = left;
    nodes[idx].right = right;
    idx
}

pub(crate) fn ray_hits_aabb(orig: DVec3, dir: DVec3, aabb: Aabb, max_t: f64) -> bool {
    let (mut t0, mut t1) = (0.0f64, max_t);
    for i in 0..3 {
        let (o, d, lo, hi) = (orig[i], dir[i], aabb.min[i], aabb.max[i]);
        if d.abs() < 1e-9 {
            if o < lo - SAT_EPS || o > hi + SAT_EPS {
                return false;
            }
        } else {
            let inv = 1.0 / d;
            let (mut a, mut b) = ((lo - o) * inv, (hi - o) * inv);
            if a > b {
                core::mem::swap(&mut a, &mut b);
            }
            t0 = t0.max(a);
            t1 = t1.min(b);
            if t0 > t1 + SAT_EPS {
                return false;
            }
        }
    }
    t0 >= 0.0 && t0 <= max_t
}

pub(crate) fn ray_hits_tri(
    orig: DVec3,
    dir: DVec3,
    v0: DVec3,
    v1: DVec3,
    v2: DVec3,
    max_t: f64,
) -> Option<f64> {
    let (e1, e2) = (v1 - v0, v2 - v0);
    let pvec = dir.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() < 1e-9 {
        return None;
    }
    let inv = 1.0 / det;
    let tvec = orig - v0;
    let u = tvec.dot(pvec) * inv;
    if !(-1e-6..=1.0 + 1e-6).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = dir.dot(qvec) * inv;
    if v < -1e-6 || u + v > 1.0 + 1e-6 {
        return None;
    }
    let t = e2.dot(qvec) * inv;
    (t >= 0.0 && t <= max_t).then_some(t)
}

/// True when `pt` sits strictly inside every outward half-space of a closed convex hull.
#[inline]
pub(crate) fn point_inside_hull(pt: DVec3, planes: &[(DVec3, f64)]) -> bool {
    planes.iter().all(|&(n, d)| n.dot(pt) <= d - 0.1)
}

pub(crate) fn obb_hits_tri(
    center: DVec3,
    axes: [DVec3; 3],
    half: DVec3,
    v0: DVec3,
    v1: DVec3,
    v2: DVec3,
    n: DVec3,
) -> bool {
    let to_local = |p: DVec3| {
        let r = p - center;
        DVec3::new(r.dot(axes[0]), r.dot(axes[1]), r.dot(axes[2]))
    };
    let (a, b, c) = (to_local(v0), to_local(v1), to_local(v2));
    for i in 0..3 {
        if a[i].min(b[i]).min(c[i]) > half[i] + SAT_EPS
            || a[i].max(b[i]).max(c[i]) < -half[i] - SAT_EPS
        {
            return false;
        }
    }
    let ln = DVec3::new(n.dot(axes[0]), n.dot(axes[1]), n.dot(axes[2]));
    let r = ln.x.abs() * half.x + ln.y.abs() * half.y + ln.z.abs() * half.z;
    if ln.dot(a).abs() > r + SAT_EPS {
        return false;
    }
    for e in [b - a, c - b, a - c] {
        for ba in [DVec3::X, DVec3::Y, DVec3::Z] {
            let ax = e.cross(ba);
            if ax.length_squared() < 1e-12 {
                continue;
            }
            let (p0, p1, p2) = (a.dot(ax), b.dot(ax), c.dot(ax));
            let rr = ax.x.abs() * half.x + ax.y.abs() * half.y + ax.z.abs() * half.z;
            if p0.min(p1).min(p2) > rr + SAT_EPS || p0.max(p1).max(p2) < -rr - SAT_EPS {
                return false;
            }
        }
    }
    true
}

pub(crate) fn compute_world_bounds(tris: &[BvhTri], water: &[WaterVolume]) -> Option<Aabb> {
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    for t in tris {
        lo = lo.min(t.bounds.min);
        hi = hi.max(t.bounds.max);
    }
    for w in water {
        lo = lo.min(w.bounds.min);
        hi = hi.max(w.bounds.max);
    }
    (lo.is_finite() && hi.is_finite()).then_some(Aabb { min: lo, max: hi })
}
