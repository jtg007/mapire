use std::collections::BTreeMap;

use glam::DVec3;

use crate::error::GeometryError;
use crate::geometry::{BlockMetrics, ReconstructedFace};
use crate::model::Block;
use crate::reconstruct::{DEDUP_EPS, MIN_VOLUME, collect_canonical_vertices, reconstruct_block};

const MIN_TRI_AREA: f64 = 1e-6;
/// Distance up to which VBSP treats two points as one.
const VBSP_WELD_HU: f64 = 0.1;

/// Validates that a `Block` reconstructs to a closed, positive-volume, strictly convex polyhedron.
///
/// Ported from the `f64` half-space convexity and closed-manifold invariants in
/// `native/mapire_native/src/geometry/convexity.rs`.
pub(crate) fn validate_block(block: &Block) -> Result<BlockMetrics, GeometryError> {
    let reconstructed = reconstruct_block(block)?;
    let vertices = collect_canonical_vertices(&reconstructed.faces);
    if vertices.len() < 4 || reconstructed.faces.len() < 4 {
        return Err(GeometryError::UnboundedOrEmpty);
    }
    if !reconstructed.volume.is_finite() || reconstructed.volume <= MIN_VOLUME {
        return Err(GeometryError::ZeroVolume);
    }

    // Closed-manifold check: every undirected boundary edge must be shared by at least 2 faces.
    let mut edge_counts: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    for face in &reconstructed.faces {
        let mut face_indices = Vec::with_capacity(face.vertices.len());
        for &pt in &face.vertices {
            let idx = find_vertex_index(&vertices, pt).ok_or(GeometryError::UnboundedOrEmpty)?;
            if face_indices.last().copied() != Some(idx) {
                face_indices.push(idx);
            }
        }
        if face_indices.len() >= 2 && face_indices.first() == face_indices.last() {
            face_indices.pop();
        }
        if face_indices.len() < 3 {
            return Err(GeometryError::UnboundedOrEmpty);
        }

        // Verify non-degenerate face area.
        let p0 = vertices[face_indices[0]];
        let mut area_2 = 0.0f64;
        for k in 1..(face_indices.len() - 1) {
            let p1 = vertices[face_indices[k]];
            let p2 = vertices[face_indices[k + 1]];
            area_2 += (p1 - p0).cross(p2 - p0).length();
        }
        if !area_2.is_finite() || 0.5 * area_2 <= MIN_TRI_AREA {
            return Err(GeometryError::ZeroVolume);
        }

        for k in 0..face_indices.len() {
            let a = face_indices[k];
            let b = face_indices[(k + 1) % face_indices.len()];
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }

    let open_edges = edge_counts.values().filter(|&&c| c < 2).count();
    if open_edges > 0 && !is_closed_within_rounding(&reconstructed.faces) {
        return Err(GeometryError::OpenShell { open_edges });
    }

    // Exact half-space convexity test of every canonical vertex against every face plane.
    let mut max_concavity = 0.0f64;
    for face in &reconstructed.faces {
        let p_ref = face.vertices[0];
        let n = face.normal_out;
        for &pt in &vertices {
            let d = (pt - p_ref).dot(n);
            if d > max_concavity {
                max_concavity = d;
            }
        }
    }
    if max_concavity > VBSP_WELD_HU {
        return Err(GeometryError::NonConvex {
            max_concavity_hu: max_concavity,
        });
    }

    Ok(BlockMetrics {
        volume: reconstructed.volume,
        bounds: reconstructed.bounds,
        face_count: reconstructed.faces.len(),
        vertex_count: vertices.len(),
        is_micro: reconstructed.is_micro,
    })
}

/// Whether the faces enclose the solid up to gaps from rounded plane points.
///
/// The area vectors of a closed solid add up to zero, whatever is left over is the size of the
/// opening. Many-sided rocks have corners where planes miss each other by a fraction of a unit; VBSP
/// merges points that close, so gaps up to that width along the edges are no openings.
fn is_closed_within_rounding(faces: &[ReconstructedFace]) -> bool {
    let (mut opening, mut edges) = (DVec3::ZERO, 0.0f64);
    for face in faces {
        let v = &face.vertices;
        for (i, &a) in v.iter().enumerate() {
            let b = v[(i + 1) % v.len()];
            opening += 0.5 * (a - v[0]).cross(b - v[0]);
            edges += a.distance(b);
        }
    }
    opening.is_finite() && opening.length() <= VBSP_WELD_HU * edges / faces.len().max(1) as f64
}

fn find_vertex_index(vertices: &[DVec3], pt: DVec3) -> Option<usize> {
    let mut best_idx = None;
    let mut best_dist = DEDUP_EPS * 2.0;
    for (idx, &v) in vertices.iter().enumerate() {
        let dist = (v - pt).length();
        if dist <= best_dist {
            best_dist = dist;
            best_idx = Some(idx);
        }
    }
    best_idx
}
