//! Deterministic pure-Rust `f64` 3D incremental convex hull and hollow-opening / concavity
//! heuristics backing [`crate::glb_collision`].

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;

use crate::glb_collision::{AUTO_CONVEX_RATIO_WARN, ConcavityHeuristic};

const WELD_SCALE: f64 = 1e4;
const MAX_HULL_INPUT_POINTS: usize = 2048;

pub(crate) fn build_convex_hull_3d(raw: &[[f64; 3]]) -> Option<(Vec<DVec3>, Vec<[u32; 3]>)> {
    let mut seen = BTreeSet::new();
    let mut pts = Vec::new();
    for &p in raw {
        if p.iter().all(|c| c.is_finite()) && seen.insert(quantize_pt(p)) {
            pts.push(DVec3::from_array(p));
        }
    }
    if pts.is_empty() {
        return None;
    }
    let (bmin, bmax) = mesh_bounds(&pts);
    let diag = (bmax - bmin).length();
    if pts.len() < 4 || diag <= 1e-6 {
        return Some(aabb_mesh(bmin, bmax));
    }
    if pts.len() > MAX_HULL_INPUT_POINTS {
        let mut keep = BTreeSet::new();
        for dx in [-1.0, 0.0, 1.0] {
            for dy in [-1.0, 0.0, 1.0] {
                for dz in [-1.0, 0.0, 1.0] {
                    if dx == 0.0 && dy == 0.0 && dz == 0.0 {
                        continue;
                    }
                    let dir = DVec3::new(dx, dy, dz);
                    let best = pts
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.dot(dir).total_cmp(&b.1.dot(dir)))
                        .map(|(i, _)| i)?;
                    keep.insert(best);
                }
            }
        }
        let step = (pts.len() - 1) as f64 / (MAX_HULL_INPUT_POINTS - 1) as f64;
        for k in 0..MAX_HULL_INPUT_POINTS {
            keep.insert((k as f64 * step).round() as usize);
        }
        pts = keep.into_iter().map(|i| pts[i]).collect();
    }

    let eps = (diag * 1e-7).max(1e-3);
    let i0 = pts
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.x.total_cmp(&b.1.x))?
        .0;
    let i1 = pts
        .iter()
        .enumerate()
        .max_by(|a, b| {
            a.1.distance_squared(pts[i0])
                .total_cmp(&b.1.distance_squared(pts[i0]))
        })?
        .0;
    let e01 = pts[i1] - pts[i0];
    let e01_len = e01.length();
    if e01_len <= eps {
        return Some(aabb_mesh(bmin, bmax));
    }
    let (i2, d2) = pts
        .iter()
        .enumerate()
        .map(|(i, &p)| (i, (p - pts[i0]).cross(e01).length() / e01_len))
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    if d2 <= eps {
        return Some(aabb_mesh(bmin, bmax));
    }
    let base_n = (pts[i1] - pts[i0]).cross(pts[i2] - pts[i0]).normalize();
    let (i3, d3) = pts
        .iter()
        .enumerate()
        .map(|(i, &p)| (i, (p - pts[i0]).dot(base_n).abs()))
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    if d3 <= eps {
        return Some(aabb_mesh(bmin, bmax));
    }

    let center = (pts[i0] + pts[i1] + pts[i2] + pts[i3]) * 0.25;
    let mut faces: Vec<[usize; 3]> = Vec::new();
    for [a, b, c] in [[i0, i1, i2], [i0, i3, i1], [i1, i3, i2], [i2, i3, i0]] {
        let (n, d) = tri_plane(&pts, a, b, c)?;
        faces.push(if n.dot(center) > d {
            [a, c, b]
        } else {
            [a, b, c]
        });
    }

    for _ in 0..pts.len().min(512) {
        let planes: Vec<(DVec3, f64)> = faces
            .iter()
            .filter_map(|&[a, b, c]| tri_plane(&pts, a, b, c))
            .collect();
        if planes.len() != faces.len() {
            return Some(aabb_mesh(bmin, bmax));
        }
        let mut best_p: Option<(usize, f64)> = None;
        for (pi, &p) in pts.iter().enumerate() {
            let max_d = planes
                .iter()
                .map(|&(n, d)| n.dot(p) - d)
                .fold(f64::NEG_INFINITY, f64::max);
            if max_d > eps && best_p.is_none_or(|(_, bd)| max_d > bd) {
                best_p = Some((pi, max_d));
            }
        }
        let Some((bp, _)) = best_p else { break };
        let mut vis_edges = BTreeSet::new();
        let mut kept = Vec::new();
        let mut vis_faces = Vec::new();
        for (&f, &(n, d)) in faces.iter().zip(&planes) {
            if n.dot(pts[bp]) - d > eps {
                vis_faces.push(f);
                vis_edges.insert((f[0], f[1]));
                vis_edges.insert((f[1], f[2]));
                vis_edges.insert((f[2], f[0]));
            } else {
                kept.push(f);
            }
        }
        for f in vis_faces {
            for (u, v) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
                if !vis_edges.contains(&(v, u)) && u != bp && v != bp && u != v {
                    let Some((n, d)) = tri_plane(&pts, u, v, bp) else {
                        continue;
                    };
                    kept.push(if n.dot(center) > d {
                        [v, u, bp]
                    } else {
                        [u, v, bp]
                    });
                }
            }
        }
        faces = kept;
    }

    if faces.len() < 4 {
        return Some(aabb_mesh(bmin, bmax));
    }
    let mut remap: BTreeMap<usize, u32> = BTreeMap::new();
    let mut out_v = Vec::new();
    let mut out_t = Vec::with_capacity(faces.len());
    for [a, b, c] in faces {
        let mut map_i = |orig: usize| {
            *remap.entry(orig).or_insert_with(|| {
                let id = out_v.len() as u32;
                out_v.push(pts[orig]);
                id
            })
        };
        out_t.push([map_i(a), map_i(b), map_i(c)]);
    }
    Some((out_v, out_t))
}

pub(crate) fn analyze_concavity(
    vis_pts: &[DVec3],
    vis_tris: &[[u32; 3]],
    vis_vol: f64,
    hull_vol: f64,
) -> ConcavityHeuristic {
    let ratio = if hull_vol > 1e-3 {
        (vis_vol / hull_vol).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let void_ratio = (1.0 - ratio).clamp(0.0, 1.0);
    let has_opening = detect_horizontal_opening(vis_pts, vis_tris);
    let is_strongly_concave = has_opening || (hull_vol > 1e-3 && ratio < AUTO_CONVEX_RATIO_WARN);
    let reason = if has_opening {
        format!(
            "Mesh has a hollow pass-through opening (visual/hull ratio {:.0}%); add explicit UCX_* hulls or use Nonsolid with VMF clip brushes.",
            ratio * 100.0
        )
    } else if is_strongly_concave {
        format!(
            "Mesh is concave (visual/hull ratio {:.0}% < 70%); add explicit UCX_* convex collision hulls for accurate vehicle/infantry collision.",
            ratio * 100.0
        )
    } else {
        String::new()
    };
    ConcavityHeuristic {
        is_strongly_concave,
        has_hollow_opening: has_opening,
        visual_volume_hu3: vis_vol,
        convex_hull_volume_hu3: hull_vol,
        void_ratio,
        reason,
    }
}

fn detect_horizontal_opening(pts: &[DVec3], tris: &[[u32; 3]]) -> bool {
    let (bmin, bmax) = mesh_bounds(pts);
    let size = bmax - bmin;
    if size.min_element() <= 8.0 {
        return false;
    }
    let (cx, cy) = (0.5 * (bmin.x + bmax.x), 0.5 * (bmin.y + bmax.y));
    for zf in [0.30, 0.45] {
        let pz = bmin.z + size.z * zf;
        let y_span = size.y + 8.0;
        if !ray_hits_mesh(
            DVec3::new(cx, bmin.y - 4.0, pz),
            DVec3::Y,
            y_span,
            pts,
            tris,
        ) && ray_hits_mesh(
            DVec3::new(bmin.x + size.x * 0.12, bmin.y - 4.0, pz),
            DVec3::Y,
            y_span,
            pts,
            tris,
        ) && ray_hits_mesh(
            DVec3::new(bmax.x - size.x * 0.12, bmin.y - 4.0, pz),
            DVec3::Y,
            y_span,
            pts,
            tris,
        ) {
            return true;
        }
        let x_span = size.x + 8.0;
        if !ray_hits_mesh(
            DVec3::new(bmin.x - 4.0, cy, pz),
            DVec3::X,
            x_span,
            pts,
            tris,
        ) && ray_hits_mesh(
            DVec3::new(bmin.x - 4.0, bmin.y + size.y * 0.12, pz),
            DVec3::X,
            x_span,
            pts,
            tris,
        ) && ray_hits_mesh(
            DVec3::new(bmin.x - 4.0, bmax.y - size.y * 0.12, pz),
            DVec3::X,
            x_span,
            pts,
            tris,
        ) {
            return true;
        }
    }
    false
}

fn ray_hits_mesh(origin: DVec3, dir: DVec3, max_t: f64, pts: &[DVec3], tris: &[[u32; 3]]) -> bool {
    for &[a, b, c] in tris {
        let (Some(&v0), Some(&v1), Some(&v2)) = (
            pts.get(a as usize),
            pts.get(b as usize),
            pts.get(c as usize),
        ) else {
            continue;
        };
        let (e1, e2) = (v1 - v0, v2 - v0);
        let pvec = dir.cross(e2);
        let det = e1.dot(pvec);
        if det.abs() <= 1e-9 {
            continue;
        }
        let inv = 1.0 / det;
        let tvec = origin - v0;
        let u = tvec.dot(pvec) * inv;
        if !(-1e-6..=1.0 + 1e-6).contains(&u) {
            continue;
        }
        let qvec = tvec.cross(e1);
        let v = dir.dot(qvec) * inv;
        if v < -1e-6 || u + v > 1.0 + 1e-6 {
            continue;
        }
        let t = e2.dot(qvec) * inv;
        if t > 1e-4 && t < max_t {
            return true;
        }
    }
    false
}

fn aabb_mesh(bmin: DVec3, bmax: DVec3) -> (Vec<DVec3>, Vec<[u32; 3]>) {
    let (mut lo, mut hi) = (bmin, bmax);
    for i in 0..3 {
        if hi[i] - lo[i] < 4.0 {
            let c = 0.5 * (lo[i] + hi[i]);
            lo[i] = c - 2.0;
            hi[i] = c + 2.0;
        }
    }
    let v = vec![
        DVec3::new(lo.x, lo.y, lo.z),
        DVec3::new(hi.x, lo.y, lo.z),
        DVec3::new(hi.x, hi.y, lo.z),
        DVec3::new(lo.x, hi.y, lo.z),
        DVec3::new(lo.x, lo.y, hi.z),
        DVec3::new(hi.x, lo.y, hi.z),
        DVec3::new(hi.x, hi.y, hi.z),
        DVec3::new(lo.x, hi.y, hi.z),
    ];
    let t = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    (v, t)
}

pub(crate) fn signed_volume(pts: &[DVec3], tris: &[[u32; 3]]) -> f64 {
    if pts.is_empty() {
        return 0.0;
    }
    let center = pts.iter().copied().sum::<DVec3>() / (pts.len() as f64);
    let mut vol6 = 0.0_f64;
    for &[a, b, c] in tris {
        let (Some(&v0), Some(&v1), Some(&v2)) = (
            pts.get(a as usize),
            pts.get(b as usize),
            pts.get(c as usize),
        ) else {
            continue;
        };
        vol6 += (v0 - center).dot((v1 - center).cross(v2 - center));
    }
    vol6 / 6.0
}

fn tri_plane(pts: &[DVec3], a: usize, b: usize, c: usize) -> Option<(DVec3, f64)> {
    let n = (pts[b] - pts[a]).cross(pts[c] - pts[a]);
    let len = n.length();
    if !len.is_finite() || len <= 1e-12 {
        return None;
    }
    let u = n / len;
    Some((u, u.dot(pts[a])))
}

pub(crate) fn mesh_bounds(pts: &[DVec3]) -> (DVec3, DVec3) {
    let (mut lo, mut hi) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
    for &p in pts {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    (lo, hi)
}

pub(crate) fn quantize_pt(p: [f64; 3]) -> [i64; 3] {
    [
        (p[0] * WELD_SCALE).round() as i64,
        (p[1] * WELD_SCALE).round() as i64,
        (p[2] * WELD_SCALE).round() as i64,
    ]
}
