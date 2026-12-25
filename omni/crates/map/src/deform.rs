//! Pure-`f64` convex brush vertex/edge deformation, topology extraction, and planar flipping.
//!
//! Preserves watertight convexity for Source VBSP by computing the exact 3D convex hull of moved
//! brush vertices and inheriting materials/UVs from the closest original faces.

use std::collections::BTreeSet;
use std::sync::Arc;

use glam::DVec3;

use crate::error::GeometryError;
use crate::geometry::{PLANE_NORMAL_EPS, Plane, UvAxis};
use crate::model::{Block, Face};

const VERTEX_MERGE_EPS: f64 = 0.1;
const HULL_COPLANAR_EPS: f64 = 1e-3;
const MAX_HULL_VERTICES: usize = 64;

/// Deduplicated 3D vertices and undirected edge index pairs `(i, j)` of a reconstructed block.
pub type BlockTopology = (Vec<DVec3>, Vec<(usize, usize)>);

impl Block {
    /// Extracts deduplicated 3D vertices and undirected edge pairs `(i, j)` (`i < j`) from this
    /// block's reconstructed convex faces.
    pub fn unique_vertices_and_edges(&self) -> Result<BlockTopology, GeometryError> {
        let rec = self.reconstruct()?;
        let mut verts: Vec<DVec3> = Vec::new();
        let mut edge_set: BTreeSet<(usize, usize)> = BTreeSet::new();

        for face in &rec.faces {
            let n = face.vertices.len();
            if n < 3 {
                continue;
            }
            let mut face_indices = Vec::with_capacity(n);
            for &pt in &face.vertices {
                face_indices.push(intern_vertex(&mut verts, pt, VERTEX_MERGE_EPS));
            }
            for k in 0..n {
                let a = face_indices[k];
                let b = face_indices[(k + 1) % n];
                if a != b {
                    edge_set.insert((a.min(b), a.max(b)));
                }
            }
        }

        Ok((verts, edge_set.into_iter().collect()))
    }

    /// Moves one or more reconstructed brush vertices (`(from, to)`) and rebuilds the exact
    /// convex hull so the resulting brush is always valid, watertight, and VBSP-safe.
    ///
    /// Moving an edge onto an opposite edge cleanly turns a 6-face box into a 5-face wedge/ramp;
    /// bending a quad face automatically triangulates it convexly.
    pub fn deform_vertices(&mut self, moves: &[(DVec3, DVec3)]) -> Result<(), GeometryError> {
        if moves.is_empty() {
            return Ok(());
        }
        for &(from, to) in moves {
            if !from.is_finite() || !to.is_finite() {
                return Err(GeometryError::DegeneratePlane);
            }
        }

        let (mut verts, _) = self.unique_vertices_and_edges()?;
        if verts.len() < 4 || verts.len() > MAX_HULL_VERTICES {
            return Err(GeometryError::DegenerateBounds);
        }

        let mut moved_any = false;
        let orig_verts = verts.clone();
        for &(from, to) in moves {
            if let Some((idx, dist_sq)) = orig_verts
                .iter()
                .enumerate()
                .map(|(i, p)| (i, p.distance_squared(from)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                && dist_sq <= 1.0
            {
                verts[idx] = to;
                moved_any = true;
            }
        }
        if !moved_any {
            return Err(GeometryError::DegenerateBounds);
        }

        // Collapse vertices that merged (e.g. box -> wedge/ramp).
        let mut merged: Vec<DVec3> = Vec::with_capacity(verts.len());
        for pt in verts {
            let _ = intern_vertex(&mut merged, pt, VERTEX_MERGE_EPS);
        }
        if merged.len() < 4 {
            return Err(GeometryError::MicroSolid);
        }

        let hull_planes = compute_convex_hull_planes(&merged)?;
        if hull_planes.len() < 4 {
            return Err(GeometryError::UnboundedOrEmpty);
        }

        let centroid = merged.iter().copied().sum::<DVec3>() / (merged.len() as f64);
        let mut claimed = vec![false; self.faces.len()];
        let mut new_faces = Vec::with_capacity(hull_planes.len());
        for plane in hull_planes {
            let face = inherit_face_for_plane(plane, centroid, &self.faces, &mut claimed);
            new_faces.push(face);
        }

        let mut candidate = self.clone();
        candidate.faces = new_faces;
        let metrics = candidate.validate()?;
        if metrics.is_micro {
            return Err(GeometryError::MicroSolid);
        }
        *self = candidate;
        Ok(())
    }

    /// Mirrors this block across the plane passing through `pivot` with normal `axis`.
    pub fn flip_around(&mut self, pivot: DVec3, axis: DVec3) -> Result<(), GeometryError> {
        if !pivot.is_finite() || !axis.is_finite() {
            return Err(GeometryError::DegeneratePlane);
        }
        let len = axis.length();
        if !len.is_finite() || len < PLANE_NORMAL_EPS {
            return Err(GeometryError::DegeneratePlane);
        }
        let unit = axis / len;
        let reflect_dir = |v: DVec3| v - unit * (2.0 * v.dot(unit));
        let reflect_pt = |p: DVec3| pivot + reflect_dir(p - pivot);

        let mut candidate = self.clone();
        for face in &mut candidate.faces {
            let p0 = face.plane.normal * face.plane.distance;
            let n_ref = reflect_dir(face.plane.normal).normalize_or_zero();
            let p0_ref = reflect_pt(p0);
            face.plane = Plane::from_normal_distance(n_ref, n_ref.dot(p0_ref))?;

            // Reflect U/V texture axes and adjust offsets around `pivot` so fitted & rotated
            // textures remain locked to the mirrored face without shifting.
            let old_u = face.u_axis.axis;
            let old_v = face.v_axis.axis;
            let new_u = reflect_dir(old_u).normalize_or_zero();
            let new_v = reflect_dir(old_v).normalize_or_zero();
            if new_u.length_squared() > 0.5 && new_v.length_squared() > 0.5 {
                if face.u_axis.scale.abs() > 1e-6 {
                    face.u_axis.offset += (pivot.dot(old_u) - pivot.dot(new_u)) / face.u_axis.scale;
                }
                if face.v_axis.scale.abs() > 1e-6 {
                    face.v_axis.offset += (pivot.dot(old_v) - pivot.dot(new_v)) / face.v_axis.scale;
                }
                face.u_axis.axis = new_u;
                face.v_axis.axis = new_v;
            } else {
                let (u, v) = UvAxis::world_aligned(face.plane.normal);
                face.u_axis.axis = u.axis;
                face.v_axis.axis = v.axis;
            }
            if let Some(disp) = &mut face.displacement {
                Arc::make_mut(disp).flip(pivot, unit);
            }
        }
        let metrics = candidate.validate()?;
        if metrics.is_micro {
            return Err(GeometryError::MicroSolid);
        }
        *self = candidate;
        Ok(())
    }
}

pub(crate) fn intern_vertex(verts: &mut Vec<DVec3>, pt: DVec3, eps: f64) -> usize {
    let eps_sq = eps * eps;
    for (idx, existing) in verts.iter().enumerate() {
        if existing.distance_squared(pt) <= eps_sq {
            return idx;
        }
    }
    let idx = verts.len();
    verts.push(pt);
    idx
}

/// Deterministic exact 3D convex hull computed in centroid-local coordinates (for full precision
/// even at ±16,000 HU Empires map coordinates) producing deduplicated outward half-space planes.
pub(crate) fn compute_convex_hull_planes(pts: &[DVec3]) -> Result<Vec<Plane>, GeometryError> {
    let n = pts.len();
    let centroid = pts.iter().copied().sum::<DVec3>() / (n as f64);
    let local: Vec<DVec3> = pts.iter().map(|&p| p - centroid).collect();
    let mut local_planes: Vec<(DVec3, f64)> = Vec::new();

    for i in 0..n {
        for j in (i + 1)..n {
            let e1 = local[j] - local[i];
            let e1_len = e1.length();
            if e1_len < 1e-6 {
                continue;
            }
            for k in (j + 1)..n {
                let e2 = local[k] - local[i];
                let e2_len = e2.length();
                if e2_len < 1e-6 {
                    continue;
                }
                let raw_n = e1.cross(e2);
                let n_len = raw_n.length();
                if !n_len.is_finite() || n_len <= 1e-6 * e1_len * e2_len {
                    continue;
                }
                let mut normal = raw_n / n_len;
                let mut dist = normal.dot(local[i]);

                let mut has_pos = false;
                let mut has_neg = false;
                for (m, &p) in local.iter().enumerate() {
                    if m == i || m == j || m == k {
                        continue;
                    }
                    let sd = normal.dot(p) - dist;
                    if sd > HULL_COPLANAR_EPS {
                        has_pos = true;
                    } else if sd < -HULL_COPLANAR_EPS {
                        has_neg = true;
                    }
                    if has_pos && has_neg {
                        break;
                    }
                }
                if has_pos && has_neg {
                    continue;
                }
                if !has_pos && !has_neg {
                    return Err(GeometryError::MicroSolid);
                }
                if has_pos {
                    normal = -normal;
                    dist = -dist;
                }

                let dup = local_planes
                    .iter()
                    .any(|&(pn, pd)| pn.dot(normal) > 1.0 - 1e-5 && (pd - dist).abs() < 1e-2);
                if !dup {
                    local_planes.push((normal, dist));
                }
            }
        }
    }

    let mut planes = Vec::with_capacity(local_planes.len());
    for (normal, local_dist) in local_planes {
        let world_dist = local_dist + normal.dot(centroid);
        planes.push(Plane::from_normal_distance(normal, world_dist)?);
    }
    Ok(planes)
}

pub(crate) fn inherit_face_for_plane(
    plane: Plane,
    centroid: DVec3,
    old_faces: &[Face],
    claimed: &mut [bool],
) -> Face {
    // Compare plane distance relative to `centroid` so untouched faces at ±16,000 HU retain exact UVs.
    let plane_local_d = plane.distance - plane.normal.dot(centroid);
    if let Some((idx, exact)) = old_faces.iter().enumerate().find(|(i, f)| {
        if claimed[*i] {
            return false;
        }
        let f_local_d = f.plane.distance - f.plane.normal.dot(centroid);
        f.plane.normal.dot(plane.normal) > 1.0 - 1e-5 && (f_local_d - plane_local_d).abs() < 1e-2
    }) {
        claimed[idx] = true;
        let mut cloned = exact.clone();
        cloned.plane = plane;
        return cloned;
    }

    let best = old_faces.iter().max_by(|a, b| {
        a.plane
            .normal
            .dot(plane.normal)
            .total_cmp(&b.plane.normal.dot(plane.normal))
    });
    let mut face = Face::new(
        plane,
        best.map_or("DEV/DEV_MEASUREWALL01A", |f| f.material.as_str()),
    );
    if let Some(src) = best {
        face.u_axis.scale = src.u_axis.scale;
        face.v_axis.scale = src.v_axis.scale;
        face.lightmap_scale = src.lightmap_scale;
        face.smoothing_groups = src.smoothing_groups;
    }
    face
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_edge_drag_creates_valid_wedge_ramp_and_corner_drag_triangulates_convexly() {
        let mut ramp = Block::from_aabb(
            "ramp",
            DVec3::ZERO,
            DVec3::new(128.0, 128.0, 64.0),
            "DEV/DEV_MEASUREWALL01A",
        )
        .unwrap();
        let (verts, edges) = ramp.unique_vertices_and_edges().unwrap();
        assert_eq!(verts.len(), 8);
        assert_eq!(edges.len(), 12);

        // Drag the top +X edge (x=128, z=64) straight down to z=0 -> exact 5-face ramp!
        let moves = vec![
            (DVec3::new(128.0, 0.0, 64.0), DVec3::new(128.0, 0.0, 0.0)),
            (
                DVec3::new(128.0, 128.0, 64.0),
                DVec3::new(128.0, 128.0, 0.0),
            ),
        ];
        ramp.deform_vertices(&moves).expect("valid ramp");
        assert_eq!(ramp.faces.len(), 5);
        let metrics = ramp.validate().unwrap();
        assert!((metrics.volume - 128.0 * 128.0 * 64.0 * 0.5).abs() < 1.0);

        // Drag a single corner vertex of a cube down by 32 HU -> bent quad splits convexly!
        let mut sloped = Block::from_aabb(
            "sloped",
            DVec3::ZERO,
            DVec3::splat(64.0),
            "DEV/DEV_MEASUREWALL01A",
        )
        .unwrap();
        sloped
            .deform_vertices(&[(DVec3::new(64.0, 64.0, 64.0), DVec3::new(64.0, 64.0, 32.0))])
            .expect("convex corner deform");
        assert!(sloped.faces.len() >= 7);
        assert!(sloped.validate().unwrap().volume > 100_000.0);

        // Flip ramp across X=64 -> mirrored ramp retains identical volume!
        let vol_before = ramp.validate().unwrap().volume;
        ramp.flip_around(DVec3::new(64.0, 64.0, 32.0), DVec3::X)
            .expect("flip ramp");
        assert!((ramp.validate().unwrap().volume - vol_before).abs() < 1.0);
    }
}
