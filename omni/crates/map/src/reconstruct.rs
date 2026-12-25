use glam::{DVec2, DVec3};

use crate::error::GeometryError;
use crate::geometry::{Aabb, Plane, ReconstructedBlock, ReconstructedFace};
use crate::model::Block;

const INITIAL_QUAD_RADIUS: f64 = 65536.0;
const MAX_ABS_COORD: f64 = 65000.0;
const CLIP_EPS: f64 = 1e-3;
const DENOM_EPS: f64 = 1e-12;
pub(crate) const DEDUP_EPS: f64 = 1e-3;
const MICRO_EXTENT_HU: f64 = 1.0;
pub(crate) const MIN_VOLUME: f64 = 1e-6;

#[derive(Clone, Copy)]
struct ValidPlane {
    face_index: usize,
    n_out: DVec3,
    n_in: DVec3,
    p0: DVec3,
    d_in: f64,
}

/// Deterministic `f64` half-space face reconstruction for a convex `Block`.
///
/// Ported from `native/mapire_native/src/geometry/solid_reconstruct.rs` with `glam::DVec3` and
/// `libm`-backed angle sorting (`DVec2::to_angle`) so Linux and Windows produce identical results.
pub(crate) fn reconstruct_block(block: &Block) -> Result<ReconstructedBlock, GeometryError> {
    if block.faces.len() < 4 {
        return Err(GeometryError::TooFewFaces(block.faces.len()));
    }

    let mut valid_planes = Vec::with_capacity(block.faces.len());
    for (idx, face) in block.faces.iter().enumerate() {
        let n_out = face.plane.normalized_normal()?;
        let p0 = n_out * face.plane.distance;
        if !p0.is_finite() {
            return Err(GeometryError::DegeneratePlane);
        }
        let n_in = -n_out;
        let d_in = n_in.dot(p0);
        if !d_in.is_finite() {
            return Err(GeometryError::DegeneratePlane);
        }
        valid_planes.push(ValidPlane {
            face_index: idx,
            n_out,
            n_in,
            p0,
            d_in,
        });
    }

    let mut faces = Vec::with_capacity(valid_planes.len());
    let mut bmin = DVec3::splat(f64::INFINITY);
    let mut bmax = DVec3::splat(f64::NEG_INFINITY);

    let mut poly: Vec<DVec3> = Vec::with_capacity(16);
    let mut clipped: Vec<DVec3> = Vec::with_capacity(16);

    for (i, vp) in valid_planes.iter().enumerate() {
        let plane = Plane {
            normal: vp.n_out,
            distance: vp.n_out.dot(vp.p0),
        };
        let (u, v) = plane.tangent_basis()?;
        let ur = u * INITIAL_QUAD_RADIUS;
        let vr = v * INITIAL_QUAD_RADIUS;

        poly.clear();
        poly.push(vp.p0 - ur - vr);
        poly.push(vp.p0 + ur - vr);
        poly.push(vp.p0 + ur + vr);
        poly.push(vp.p0 - ur + vr);

        for (j, other) in valid_planes.iter().enumerate() {
            if j == i {
                continue;
            }
            if poly.is_empty() {
                break;
            }
            clip_polygon_against_halfspace(&poly, other, &mut clipped);
            std::mem::swap(&mut poly, &mut clipped);
        }

        if poly.len() < 3 {
            continue;
        }

        let mut kept = dedup_consecutive(&poly);
        if kept.len() < 3 {
            continue;
        }

        for &pt in &kept {
            if !pt.is_finite() || max_abs_component(pt) > MAX_ABS_COORD {
                return Err(GeometryError::UnboundedOrEmpty);
            }
        }

        ensure_ccw_winding(&mut kept, vp.n_out, u, v);

        for &pt in &kept {
            bmin = bmin.min(pt);
            bmax = bmax.max(pt);
        }

        let src_face = &block.faces[vp.face_index];
        let uvs = kept
            .iter()
            .map(|&pt| [src_face.u_axis.project(pt), src_face.v_axis.project(pt)])
            .collect();

        faces.push(ReconstructedFace {
            face_index: vp.face_index,
            normal_out: vp.n_out,
            vertices: kept,
            uvs,
        });
    }

    if faces.len() < 4 {
        return Err(GeometryError::UnboundedOrEmpty);
    }

    let volume = compute_signed_volume(&faces);
    if !volume.is_finite() || volume <= MIN_VOLUME {
        return Err(GeometryError::ZeroVolume);
    }

    let bounds = Aabb::new(bmin, bmax)?;
    let size = bounds.size();
    let is_micro = size.x < MICRO_EXTENT_HU && size.y < MICRO_EXTENT_HU && size.z < MICRO_EXTENT_HU;

    Ok(ReconstructedBlock {
        faces,
        bounds,
        volume,
        is_micro,
    })
}

fn clip_polygon_against_halfspace(poly: &[DVec3], other: &ValidPlane, clipped: &mut Vec<DVec3>) {
    clipped.clear();
    let mut prev = *poly.last().expect("caller checks non-empty poly");
    let mut prev_d = other.n_in.dot(prev) - other.d_in;

    for &curr in poly {
        let curr_d = other.n_in.dot(curr) - other.d_in;
        if curr_d >= -CLIP_EPS {
            if prev_d < -CLIP_EPS {
                let denom = prev_d - curr_d;
                if denom.abs() > DENOM_EPS {
                    let t = prev_d / denom;
                    clipped.push(prev + (curr - prev) * t);
                }
            }
            clipped.push(curr);
        } else if prev_d >= -CLIP_EPS {
            let denom = prev_d - curr_d;
            if denom.abs() > DENOM_EPS {
                let t = prev_d / denom;
                clipped.push(prev + (curr - prev) * t);
            }
        }
        prev = curr;
        prev_d = curr_d;
    }
}

fn dedup_consecutive(poly: &[DVec3]) -> Vec<DVec3> {
    let mut kept = Vec::with_capacity(poly.len());
    kept.push(poly[0]);
    for &pt in &poly[1..] {
        if (pt - *kept.last().expect("kept is non-empty")).length() > DEDUP_EPS {
            kept.push(pt);
        }
    }
    if kept.len() >= 2 && (*kept.last().expect("kept has >= 2") - kept[0]).length() <= DEDUP_EPS {
        kept.pop();
    }
    kept
}

fn ensure_ccw_winding(kept: &mut [DVec3], n_out: DVec3, u: DVec3, v: DVec3) {
    let p0 = kept[0];
    let mut signed_area_2 = 0.0f64;
    for k in 1..(kept.len() - 1) {
        let tri_cross = (kept[k] - p0).cross(kept[k + 1] - p0);
        signed_area_2 += tri_cross.dot(n_out);
    }
    if signed_area_2 < 0.0 {
        let centroid =
            kept.iter().copied().fold(DVec3::ZERO, |acc, p| acc + p) / (kept.len() as f64);
        kept.sort_by(|a, b| {
            let da = *a - centroid;
            let db = *b - centroid;
            // DVec2::to_angle routes through glam's `libm` feature (no std::f64::atan2).
            let ang_a = DVec2::new(da.dot(u), da.dot(v)).to_angle();
            let ang_b = DVec2::new(db.dot(u), db.dot(v)).to_angle();
            ang_a.total_cmp(&ang_b)
        });
    }
}

/// Centroid-shifted `f64` signed volume of a closed polyhedron to prevent catastrophic
/// cancellation at large Hammer coordinates (`±32,768 HU`).
pub(crate) fn compute_signed_volume(faces: &[ReconstructedFace]) -> f64 {
    let mut sum = DVec3::ZERO;
    let mut count = 0usize;
    for face in faces {
        for &v in &face.vertices {
            sum += v;
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    let centroid = sum / (count as f64);

    let mut signed_vol_6 = 0.0f64;
    for face in faces {
        if face.vertices.len() < 3 {
            continue;
        }
        let p0 = face.vertices[0] - centroid;
        for k in 1..(face.vertices.len() - 1) {
            let p1 = face.vertices[k] - centroid;
            let p2 = face.vertices[k + 1] - centroid;
            signed_vol_6 += p0.dot(p1.cross(p2));
        }
    }
    signed_vol_6 / 6.0
}

/// Deduplicates and canonically sorts all corner vertices of a reconstructed block.
pub(crate) fn collect_canonical_vertices(faces: &[ReconstructedFace]) -> Vec<DVec3> {
    let mut unique: Vec<DVec3> = Vec::new();
    for face in faces {
        for &pt in &face.vertices {
            if !unique.iter().any(|&u| (u - pt).length() <= DEDUP_EPS) {
                unique.push(pt);
            }
        }
    }
    unique.sort_by(|a, b| {
        a.x.total_cmp(&b.x)
            .then_with(|| a.y.total_cmp(&b.y))
            .then_with(|| a.z.total_cmp(&b.z))
    });
    unique
}

#[inline]
fn max_abs_component(v: DVec3) -> f64 {
    v.x.abs().max(v.y.abs()).max(v.z.abs())
}
