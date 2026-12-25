//! Convex clipping and texture mapping of a surface polygon against an overlay quad.

use glam::{DVec2, DVec3};

use crate::overlay_frame::OverlayFrame;

#[derive(Clone, Copy)]
pub(crate) struct ClipVertex {
    pub local: DVec2,
    pub position: DVec3,
    pub normal: DVec3,
}

/// A convex clip region with the corner indices of the overlay quad it was built from.
pub(crate) struct ClipRegion {
    points: Vec<DVec2>,
    corner_indices: Vec<usize>,
}

/// One region for convex quads, two triangles for dented ones.
pub(crate) fn clip_regions(corners: &[DVec2; 4]) -> Vec<ClipRegion> {
    let region = |indices: &[usize]| {
        let mut corner_indices = indices.to_vec();
        let area: f64 = (0..indices.len())
            .map(|i| corners[indices[i]].perp_dot(corners[indices[(i + 1) % indices.len()]]))
            .sum();
        if area < 0.0 {
            corner_indices.reverse();
        }
        ClipRegion {
            points: corner_indices.iter().map(|&i| corners[i]).collect(),
            corner_indices,
        }
    };
    let turns: Vec<f64> = (0..4)
        .map(|i| {
            let (a, b, c) = (corners[i], corners[(i + 1) % 4], corners[(i + 2) % 4]);
            (b - a).perp_dot(c - b)
        })
        .collect();
    let convex = turns.iter().all(|t| *t >= -1e-9) || turns.iter().all(|t| *t <= 1e-9);
    if convex {
        return vec![region(&[0, 1, 2, 3])];
    }
    // Split along the diagonal through the dented corner so neither triangle folds over.
    let total: f64 = turns.iter().sum();
    let dent = (0..4)
        .find(|&i| turns[i] * total < 0.0)
        .map_or(0, |i| (i + 1) % 4);
    let next = |k: usize| (dent + k) % 4;
    vec![
        region(&[next(0), next(1), next(2)]),
        region(&[next(0), next(2), next(3)]),
    ]
}

pub(crate) fn clip_convex(mut polygon: Vec<ClipVertex>, region: &ClipRegion) -> Vec<ClipVertex> {
    let n = region.points.len();
    for i in 0..n {
        let (a, b) = (region.points[i], region.points[(i + 1) % n]);
        let edge = b - a;
        if edge.length_squared() < 1e-18 {
            continue;
        }
        let side = |v: &ClipVertex| edge.perp_dot(v.local - a);
        let mut next = Vec::with_capacity(polygon.len() + 1);
        for k in 0..polygon.len() {
            let (p, q) = (polygon[k], polygon[(k + 1) % polygon.len()]);
            let (dp, dq) = (side(&p), side(&q));
            if dp >= 0.0 {
                next.push(p);
            }
            if (dp >= 0.0) != (dq >= 0.0) {
                let t = dp / (dp - dq);
                next.push(ClipVertex {
                    local: p.local.lerp(q.local, t),
                    position: p.position.lerp(q.position, t),
                    normal: p.normal.lerp(q.normal, t),
                });
            }
        }
        polygon = next;
        if polygon.len() < 3 {
            return Vec::new();
        }
    }
    polygon
}

pub(crate) fn texcoord(frame: &OverlayFrame, region: &ClipRegion, p: DVec2) -> [f64; 2] {
    let tex = frame.corner_texcoords();
    if let [a, b, c] = region.points[..] {
        let area = (b - a).perp_dot(c - a);
        if area.abs() < 1e-12 {
            return tex[region.corner_indices[0]];
        }
        let wb = (p - a).perp_dot(c - a) / area;
        let wc = (b - a).perp_dot(p - a) / area;
        let weights = [1.0 - wb - wc, wb, wc];
        return std::array::from_fn(|k| {
            (0..3)
                .map(|i| weights[i] * tex[region.corner_indices[i]][k])
                .sum()
        });
    }
    let (s, t) = inverse_bilinear(&frame.corners, p);
    [
        frame.start_uv[0] + (frame.end_uv[0] - frame.start_uv[0]) * s,
        frame.start_uv[1] + (frame.end_uv[1] - frame.start_uv[1]) * t,
    ]
}

/// Solves `p = lerp(lerp(c0, c3, s), lerp(c1, c2, s), t)`; exact in one step for rectangles.
fn inverse_bilinear(c: &[DVec2; 4], p: DVec2) -> (f64, f64) {
    let (mut s, mut t) = (0.5f64, 0.5f64);
    for _ in 0..8 {
        let (low, high) = (c[0].lerp(c[3], s), c[1].lerp(c[2], s));
        let error = low.lerp(high, t) - p;
        let ds = (c[3] - c[0]).lerp(c[2] - c[1], t);
        let dt = high - low;
        let det = ds.perp_dot(dt);
        if error.length_squared() < 1e-18 || det.abs() < 1e-12 {
            break;
        }
        s -= error.perp_dot(dt) / det;
        t -= ds.perp_dot(error) / det;
    }
    (s.clamp(0.0, 1.0), t.clamp(0.0, 1.0))
}

pub(crate) fn bounds_2d(points: &[DVec2]) -> (DVec2, DVec2) {
    points
        .iter()
        .fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(lo, hi), p| {
            (lo.min(*p), hi.max(*p))
        })
}

pub(crate) fn polygon_area(polygon: &[ClipVertex]) -> f64 {
    let sum: f64 = (0..polygon.len())
        .map(|i| {
            polygon[i]
                .local
                .perp_dot(polygon[(i + 1) % polygon.len()].local)
        })
        .sum();
    (sum * 0.5).abs()
}
