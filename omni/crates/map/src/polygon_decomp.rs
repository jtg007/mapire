//! Pure-`f64` 2D simple-polygon cleaning, minimal convex decomposition (quality-guided
//! ear-clipping + Hertel-Mehlhorn greedy diagonal merging), and vertical prism extrusion
//! (`Paket 4.1b`).

use glam::{DVec2, DVec3};

use crate::csg::{MIN_CSG_SOLID_THICKNESS_HU, validate_csg_solid};
use crate::error::GeometryError;
use crate::geometry::Plane;
use crate::model::{Block, Face};

const DUP_EPS: f64 = 1e-4;
const COLLINEAR_REL_EPS: f64 = 1e-5;
const TURN_EPS: f64 = 1e-6;
const MIN_PIECE_AREA_HU2: f64 = 4.0;
const MIN_SPAN_EPS: f64 = 1e-4;
const INTERSECT_EPS: f64 = 1e-7;
const MAX_POLYGON_VERTICES: usize = 512;

/// Cleans a 2D simple polygon, normalizes it to CCW winding, and returns a minimal set of
/// strictly convex non-sliver 2D polygons using ear-clipping + Hertel-Mehlhorn merging.
pub fn decompose_polygon_2d(points_xy: &[[f64; 2]]) -> Result<Vec<Vec<[f64; 2]>>, GeometryError> {
    let clean = clean_and_validate_ccw(points_xy)?;
    if is_convex_ccw(&clean) {
        ensure_not_sliver(&clean)?;
        return Ok(vec![clean.into_iter().map(|p| [p.x, p.y]).collect()]);
    }

    let triangles = ear_clip_triangulate(&clean)?;
    let merged_indices = hertel_mehlhorn_merge(&clean, triangles);

    let mut result = Vec::with_capacity(merged_indices.len());
    for ring_idx in merged_indices {
        let raw_poly: Vec<DVec2> = ring_idx.into_iter().map(|i| clean[i]).collect();
        let poly = strip_collinear_ccw(raw_poly);
        if poly.len() < 3 {
            return Err(GeometryError::MicroSolid);
        }
        ensure_not_sliver(&poly)?;
        result.push(poly.into_iter().map(|p| [p.x, p.y]).collect());
    }
    if result.is_empty() {
        return Err(GeometryError::ZeroVolume);
    }
    Ok(result)
}

/// Decomposes a 2D simple polygon into minimal convex pieces and extrudes each piece vertically
/// across `[z_min, z_max]`, validating every emitted [`Block`] via [`validate_csg_solid`].
pub fn extrude_polygon_2d(
    points_xy: &[[f64; 2]],
    z_min: f64,
    z_max: f64,
    material: &str,
) -> Result<Vec<Block>, GeometryError> {
    if !z_min.is_finite() || !z_max.is_finite() {
        return Err(GeometryError::DegenerateBounds);
    }
    let height = z_max - z_min;
    if height < MIN_CSG_SOLID_THICKNESS_HU - MIN_SPAN_EPS {
        return Err(GeometryError::MicroSolid);
    }
    let mat = normalize_material(material);
    let pieces = decompose_polygon_2d(points_xy)?;
    let mut blocks = Vec::with_capacity(pieces.len());
    for piece in &pieces {
        let pts: Vec<DVec2> = piece.iter().map(|p| DVec2::new(p[0], p[1])).collect();
        let block = extrude_convex_ccw_xy("", &pts, z_min, z_max, mat)?;
        validate_csg_solid(&block)?;
        blocks.push(block);
    }
    Ok(blocks)
}

/// Builds a closed convex brush block by extruding a CCW convex XY polygon across `[z_min, z_max]`.
pub(crate) fn extrude_convex_ccw_xy(
    id: &str,
    pts_ccw: &[DVec2],
    z_min: f64,
    z_max: f64,
    material: &str,
) -> Result<Block, GeometryError> {
    extrude_convex_2d(
        id,
        pts_ccw,
        z_min,
        z_max,
        DVec3::Z,
        material,
        material,
        material,
        false,
    )
}

/// Builds a closed convex brush block by extruding a CCW convex XZ polygon across `[y_min, y_max]`.
///
/// Outward normal for an edge `a -> b` in CCW `(x, z)` is `(dz, 0, -dx) / len`.
pub(crate) fn extrude_convex_ccw_xz(
    id: &str,
    pts_ccw_xz: &[DVec2],
    y_min: f64,
    y_max: f64,
    top_mat: &str,
    soffit_mat: &str,
    side_mat: &str,
) -> Result<Block, GeometryError> {
    extrude_convex_2d(
        id,
        pts_ccw_xz,
        y_min,
        y_max,
        DVec3::Y,
        top_mat,
        soffit_mat,
        side_mat,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn extrude_convex_2d(
    id: &str,
    pts_ccw: &[DVec2],
    axis_min: f64,
    axis_max: f64,
    axis: DVec3,
    top_mat: &str,
    soffit_mat: &str,
    side_mat: &str,
    is_xz: bool,
) -> Result<Block, GeometryError> {
    if pts_ccw.len() < 3 || !axis_min.is_finite() || !axis_max.is_finite() || axis_max <= axis_min {
        return Err(GeometryError::DegenerateBounds);
    }
    let mut faces = Vec::with_capacity(pts_ccw.len() + 2);
    faces.push(Face::new(
        Plane::from_normal_distance(-axis, -axis_min)?,
        side_mat,
    ));
    faces.push(Face::new(
        Plane::from_normal_distance(axis, axis_max)?,
        side_mat,
    ));
    for i in 0..pts_ccw.len() {
        let (a, b) = (pts_ccw[i], pts_ccw[(i + 1) % pts_ccw.len()]);
        let edge = b - a;
        let len = edge.length();
        if !len.is_finite() || len <= DUP_EPS {
            return Err(GeometryError::DegeneratePlane);
        }
        let (n_out, dist, mat) = if is_xz {
            let n = DVec3::new(edge.y / len, 0.0, -edge.x / len);
            let m = if n.z < -1e-4 {
                soffit_mat
            } else if n.z > 0.99 {
                top_mat
            } else {
                side_mat
            };
            (n, n.x * a.x + n.z * a.y, m)
        } else {
            let n = DVec3::new(edge.y / len, -edge.x / len, 0.0);
            (n, n.x * a.x + n.y * a.y, side_mat)
        };
        faces.push(Face::new(Plane::from_normal_distance(n_out, dist)?, mat));
    }
    Ok(Block {
        id: id.to_owned(),
        name: None,
        faces,
        visgroup_ids: Vec::new(),
        vmf_solid_id: None,
        editor_meta: None,
    })
}

fn clean_and_validate_ccw(points_xy: &[[f64; 2]]) -> Result<Vec<DVec2>, GeometryError> {
    if points_xy.len() < 3 || points_xy.len() > MAX_POLYGON_VERTICES {
        return Err(GeometryError::DegenerateBounds);
    }
    let mut pts: Vec<DVec2> = Vec::with_capacity(points_xy.len());
    for &[x, y] in points_xy {
        if !x.is_finite() || !y.is_finite() {
            return Err(GeometryError::DegenerateBounds);
        }
        let v = DVec2::new(x, y);
        if pts.last().is_none_or(|prev| prev.distance(v) > DUP_EPS) {
            pts.push(v);
        }
    }
    while pts.len() >= 2 && pts.last().unwrap().distance(pts[0]) <= DUP_EPS {
        pts.pop();
    }
    if pts.len() < 3 {
        return Err(GeometryError::DegenerateBounds);
    }

    pts = strip_collinear_ccw(pts);
    if pts.len() < 3 {
        return Err(GeometryError::ZeroVolume);
    }

    let area2 = signed_area_2(&pts);
    if !area2.is_finite() || area2.abs() < MIN_PIECE_AREA_HU2 * 2.0 {
        return Err(GeometryError::ZeroVolume);
    }
    if area2 < 0.0 {
        pts.reverse();
    }

    if has_self_intersection(&pts) {
        return Err(GeometryError::DegenerateBounds);
    }
    Ok(pts)
}

fn strip_collinear_ccw(mut pts: Vec<DVec2>) -> Vec<DVec2> {
    let mut changed = true;
    while changed && pts.len() >= 3 {
        changed = false;
        let n = pts.len();
        for i in 0..n {
            let prev = pts[(i + n - 1) % n];
            let curr = pts[i];
            let next = pts[(i + 1) % n];
            let e1 = curr - prev;
            let e2 = next - curr;
            let l1 = e1.length();
            let l2 = e2.length();
            if l1 <= DUP_EPS || l2 <= DUP_EPS {
                pts.remove(i);
                changed = true;
                break;
            }
            let cross = e1.perp_dot(e2).abs();
            let dot = e1.dot(e2);
            if cross <= COLLINEAR_REL_EPS * l1 * l2 && dot >= 0.0 {
                pts.remove(i);
                changed = true;
                break;
            }
        }
    }
    pts
}

fn signed_area_2(pts: &[DVec2]) -> f64 {
    let mut sum = 0.0;
    let n = pts.len();
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        sum += a.perp_dot(b);
    }
    sum
}

fn is_convex_ccw(pts: &[DVec2]) -> bool {
    let n = pts.len();
    if n < 3 {
        return false;
    }
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let c = pts[(i + 2) % n];
        if (b - a).perp_dot(c - b) < -TURN_EPS {
            return false;
        }
    }
    true
}

fn min_edge_span(pts: &[DVec2]) -> f64 {
    let n = pts.len();
    let mut min_span = f64::INFINITY;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let edge = b - a;
        let len = edge.length();
        if !len.is_finite() || len <= DUP_EPS {
            return 0.0;
        }
        let n_out = DVec2::new(edge.y / len, -edge.x / len);
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &p in pts {
            let proj = p.dot(n_out);
            lo = lo.min(proj);
            hi = hi.max(proj);
        }
        min_span = min_span.min(hi - lo);
    }
    min_span
}

fn ensure_not_sliver(pts: &[DVec2]) -> Result<(), GeometryError> {
    let area = 0.5 * signed_area_2(pts);
    if !area.is_finite() || area < MIN_PIECE_AREA_HU2 {
        return Err(GeometryError::MicroSolid);
    }
    let span = min_edge_span(pts);
    if !span.is_finite() || span < MIN_CSG_SOLID_THICKNESS_HU - MIN_SPAN_EPS {
        return Err(GeometryError::MicroSolid);
    }
    Ok(())
}

fn has_self_intersection(pts: &[DVec2]) -> bool {
    let n = pts.len();
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let c_next = pts[(i + 2) % n];
        let e1 = b - a;
        let e2 = c_next - b;
        let l1 = e1.length();
        let l2 = e2.length();
        if l1 <= DUP_EPS || l2 <= DUP_EPS {
            return true;
        }
        // Reject 180-degree spike / overlapping backtrack between adjacent edges.
        if e1.perp_dot(e2).abs() <= COLLINEAR_REL_EPS * l1 * l2 && e1.dot(e2) < 0.0 {
            return true;
        }
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let c = pts[j];
            let d = pts[(j + 1) % n];
            if segments_intersect(a, b, c, d) {
                return true;
            }
        }
    }
    false
}

fn segments_intersect(a: DVec2, b: DVec2, c: DVec2, d: DVec2) -> bool {
    let ab = b - a;
    let cd = d - c;
    let o1 = ab.perp_dot(c - a);
    let o2 = ab.perp_dot(d - a);
    let o3 = cd.perp_dot(a - c);
    let o4 = cd.perp_dot(b - c);
    let scale1 = ab.length() * (c - a).length().max((d - a).length()).max(1.0);
    let scale2 = cd.length() * (a - c).length().max((b - c).length()).max(1.0);
    let eps1 = INTERSECT_EPS * scale1;
    let eps2 = INTERSECT_EPS * scale2;

    if ((o1 > eps1 && o2 < -eps1) || (o1 < -eps1 && o2 > eps1))
        && ((o3 > eps2 && o4 < -eps2) || (o3 < -eps2 && o4 > eps2))
    {
        return true;
    }
    (o1.abs() <= eps1 && point_on_segment(c, a, b))
        || (o2.abs() <= eps1 && point_on_segment(d, a, b))
        || (o3.abs() <= eps2 && point_on_segment(a, c, d))
        || (o4.abs() <= eps2 && point_on_segment(b, c, d))
}

fn point_on_segment(p: DVec2, a: DVec2, b: DVec2) -> bool {
    p.x >= a.x.min(b.x) - DUP_EPS
        && p.x <= a.x.max(b.x) + DUP_EPS
        && p.y >= a.y.min(b.y) - DUP_EPS
        && p.y <= a.y.max(b.y) + DUP_EPS
}

fn point_in_or_on_tri(p: DVec2, a: DVec2, b: DVec2, c: DVec2) -> bool {
    let c1 = (b - a).perp_dot(p - a);
    let c2 = (c - b).perp_dot(p - b);
    let c3 = (a - c).perp_dot(p - c);
    c1 >= -INTERSECT_EPS && c2 >= -INTERSECT_EPS && c3 >= -INTERSECT_EPS
}

fn ear_clip_triangulate(pts: &[DVec2]) -> Result<Vec<Vec<usize>>, GeometryError> {
    let mut rem: Vec<usize> = (0..pts.len()).collect();
    let mut tris = Vec::with_capacity(pts.len().saturating_sub(2));

    while rem.len() > 3 {
        let len = rem.len();
        let mut best: Option<(usize, f64)> = None;

        for pos in 0..len {
            let ia = rem[(pos + len - 1) % len];
            let ib = rem[pos];
            let ic = rem[(pos + 1) % len];
            let (a, b, c) = (pts[ia], pts[ib], pts[ic]);
            let cross = (b - a).perp_dot(c - a);
            if cross <= INTERSECT_EPS {
                continue;
            }
            let blocked = rem.iter().any(|&other| {
                other != ia && other != ib && other != ic && point_in_or_on_tri(pts[other], a, b, c)
            });
            if blocked {
                continue;
            }
            let quality = min_edge_span(&[a, b, c]);
            if best.is_none_or(|(_, best_q)| quality > best_q) {
                best = Some((pos, quality));
            }
        }

        let Some((pos, _)) = best else {
            return Err(GeometryError::DegenerateBounds);
        };
        let ia = rem[(pos + len - 1) % len];
        let ib = rem[pos];
        let ic = rem[(pos + 1) % len];
        tris.push(vec![ia, ib, ic]);
        rem.remove(pos);
    }

    if rem.len() == 3 {
        let area2 = (pts[rem[1]] - pts[rem[0]]).perp_dot(pts[rem[2]] - pts[rem[0]]);
        if area2 <= INTERSECT_EPS {
            return Err(GeometryError::ZeroVolume);
        }
        tris.push(rem);
    }
    Ok(tris)
}

fn hertel_mehlhorn_merge(pts: &[DVec2], mut polys: Vec<Vec<usize>>) -> Vec<Vec<usize>> {
    loop {
        let mut best_merge: Option<(usize, usize, Vec<usize>, f64)> = None;
        for i in 0..polys.len() {
            for j in (i + 1)..polys.len() {
                let Some(merged) = try_merge_convex_pair(pts, &polys[i], &polys[j]) else {
                    continue;
                };
                let coords: Vec<DVec2> = merged.iter().map(|&idx| pts[idx]).collect();
                let score = min_edge_span(&coords);
                if best_merge
                    .as_ref()
                    .is_none_or(|(_, _, _, best_score)| score > *best_score)
                {
                    best_merge = Some((i, j, merged, score));
                }
            }
        }
        let Some((i, j, merged, _)) = best_merge else {
            break;
        };
        polys.remove(j);
        polys[i] = merged;
    }
    polys
}

fn try_merge_convex_pair(pts: &[DVec2], pa: &[usize], pb: &[usize]) -> Option<Vec<usize>> {
    let la = pa.len();
    let lb = pb.len();
    for ea in 0..la {
        let u = pa[ea];
        let v = pa[(ea + 1) % la];
        for eb in 0..lb {
            if pb[eb] != v || pb[(eb + 1) % lb] != u {
                continue;
            }
            let mut merged = Vec::with_capacity(la + lb - 2);
            for k in 0..la {
                merged.push(pa[(ea + 1 + k) % la]);
            }
            for k in 0..(lb - 2) {
                merged.push(pb[(eb + 2 + k) % lb]);
            }
            let coords: Vec<DVec2> = merged.iter().map(|&idx| pts[idx]).collect();
            if is_convex_ccw(&coords) {
                return Some(merged);
            }
        }
    }
    None
}

fn normalize_material(raw: &str) -> &str {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        "DEV/DEV_MEASUREWALL01A"
    } else {
        trimmed
    }
}
