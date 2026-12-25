//! Pure-`f64` convex brush Vertex-Snap to Grid and Vertex-Weld (`Paket 4.1a`).

use glam::DVec3;

use crate::csg::{block_has_displacement, validate_csg_solid};
use crate::deform::{compute_convex_hull_planes, inherit_face_for_plane, intern_vertex};
use crate::error::GeometryError;
use crate::model::Block;

const VERTEX_MATCH_EPS: f64 = 1.0;
const VERTEX_MERGE_EPS: f64 = 0.1;
const MAX_HULL_VERTICES: usize = 64;

/// Snaps all (or selected) vertices of `block` to `grid_hu` and rebuilds the exact convex hull.
/// Returns the number of vertices that changed position.
pub fn snap_block_vertices_to_grid(
    block: &mut Block,
    grid_hu: f64,
    only_vertices: &[DVec3],
) -> Result<usize, GeometryError> {
    if block_has_displacement(block) {
        return Err(GeometryError::DegenerateBounds);
    }
    if !grid_hu.is_finite() || grid_hu <= 0.0 {
        return Err(GeometryError::DegenerateBounds);
    }
    let (mut verts, _) = block.unique_vertices_and_edges()?;
    if verts.len() < 4 || verts.len() > MAX_HULL_VERTICES {
        return Err(GeometryError::DegenerateBounds);
    }

    let mut moved = 0usize;
    for pt in &mut verts {
        let selected = only_vertices.is_empty()
            || only_vertices
                .iter()
                .any(|&sel| sel.distance_squared(*pt) <= VERTEX_MATCH_EPS * VERTEX_MATCH_EPS);
        if !selected {
            continue;
        }
        let snapped = DVec3::new(
            (pt.x / grid_hu).round() * grid_hu,
            (pt.y / grid_hu).round() * grid_hu,
            (pt.z / grid_hu).round() * grid_hu,
        );
        if snapped.distance_squared(*pt) > 1e-10 {
            *pt = snapped;
            moved += 1;
        }
    }
    if moved == 0 {
        return Ok(0);
    }
    rebuild_block_from_vertices(block, &verts)?;
    Ok(moved)
}

/// Welds either explicitly specified vertices onto `target` (or their centroid) OR all near
/// vertex clusters within `tolerance_hu` on `block`, rebuilding a clean `>= 1 HU` convex solid.
/// Returns the number of vertices moved/collapsed.
pub fn weld_block_vertices(
    block: &mut Block,
    vertices: &[DVec3],
    target: Option<DVec3>,
    tolerance_hu: Option<f64>,
) -> Result<usize, GeometryError> {
    if block_has_displacement(block) {
        return Err(GeometryError::DegenerateBounds);
    }
    let (mut verts, _) = block.unique_vertices_and_edges()?;
    if verts.len() < 4 || verts.len() > MAX_HULL_VERTICES {
        return Err(GeometryError::DegenerateBounds);
    }

    let mut moved = 0usize;
    if !vertices.is_empty() {
        let mut matched_indices = Vec::new();
        for &want in vertices {
            if !want.is_finite() {
                return Err(GeometryError::DegeneratePlane);
            }
            if let Some((idx, dsq)) = verts
                .iter()
                .enumerate()
                .map(|(i, p)| (i, p.distance_squared(want)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                && dsq <= VERTEX_MATCH_EPS * VERTEX_MATCH_EPS
                && !matched_indices.contains(&idx)
            {
                matched_indices.push(idx);
            }
        }
        if matched_indices.is_empty() || (matched_indices.len() < 2 && target.is_none()) {
            return Err(GeometryError::DegenerateBounds);
        }
        let weld_pt = match target {
            Some(t) if t.is_finite() => t,
            Some(_) => return Err(GeometryError::DegeneratePlane),
            None => {
                matched_indices.iter().map(|&i| verts[i]).sum::<DVec3>()
                    / (matched_indices.len() as f64)
            }
        };
        for idx in matched_indices {
            if verts[idx].distance_squared(weld_pt) > 1e-10 {
                verts[idx] = weld_pt;
                moved += 1;
            }
        }
    } else if let Some(tol) = tolerance_hu {
        if !tol.is_finite() || tol <= 0.0 {
            return Err(GeometryError::DegenerateBounds);
        }
        let tol_sq = tol * tol;
        let mut visited = vec![false; verts.len()];
        let orig = verts.clone();
        for i in 0..orig.len() {
            if visited[i] {
                continue;
            }
            visited[i] = true;
            let mut cluster = vec![i];
            let mut cursor = 0;
            while cursor < cluster.len() {
                let u = cluster[cursor];
                cursor += 1;
                for j in 0..orig.len() {
                    if !visited[j] && orig[u].distance_squared(orig[j]) <= tol_sq {
                        visited[j] = true;
                        cluster.push(j);
                    }
                }
            }
            if cluster.len() >= 2 {
                let centroid =
                    cluster.iter().map(|&idx| orig[idx]).sum::<DVec3>() / (cluster.len() as f64);
                for idx in cluster {
                    if verts[idx].distance_squared(centroid) > 1e-10 {
                        verts[idx] = centroid;
                        moved += 1;
                    }
                }
            }
        }
    } else {
        return Err(GeometryError::DegenerateBounds);
    }

    if moved == 0 {
        return Ok(0);
    }
    rebuild_block_from_vertices(block, &verts)?;
    Ok(moved)
}

fn rebuild_block_from_vertices(block: &mut Block, verts: &[DVec3]) -> Result<(), GeometryError> {
    let mut merged: Vec<DVec3> = Vec::with_capacity(verts.len());
    for &pt in verts {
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
    let mut claimed = vec![false; block.faces.len()];
    let new_faces = hull_planes
        .into_iter()
        .map(|plane| inherit_face_for_plane(plane, centroid, &block.faces, &mut claimed))
        .collect();
    let mut candidate = block.clone();
    candidate.faces = new_faces;
    validate_csg_solid(&candidate)?;
    *block = candidate;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csg::{
        block_min_thickness_hu, convex_merge_blocks, hollow_block, is_block_on_structural_grid,
        stamp_opening,
    };

    #[test]
    fn hollow_inward_and_outward_produce_six_watertight_non_overlapping_walls() {
        let room = Block::from_aabb(
            "room_box",
            DVec3::ZERO,
            DVec3::new(384.0, 256.0, 160.0),
            "DEV/DEV_MEASUREWALL01A",
        )
        .unwrap();
        let walls = hollow_block(&room, 16.0).expect("inward hollow");
        assert_eq!(walls.len(), 6);
        let outer_vol = 384.0 * 256.0 * 160.0;
        let inner_vol = (384.0 - 32.0) * (256.0 - 32.0) * (160.0 - 32.0);
        let sum_vol: f64 = walls.iter().map(|w| w.validate().unwrap().volume).sum();
        assert!((sum_vol - (outer_vol - inner_vol)).abs() < 1.0);
        for w in &walls {
            assert!(block_min_thickness_hu(w).unwrap() >= 15.99);
        }

        let out_walls = hollow_block(&room, -16.0).expect("outward hollow");
        assert_eq!(out_walls.len(), 6);
        let exp_vol = (384.0 + 32.0) * (256.0 + 32.0) * (160.0 + 32.0);
        let out_sum: f64 = out_walls.iter().map(|w| w.validate().unwrap().volume).sum();
        assert!((out_sum - (exp_vol - outer_vol)).abs() < 1.0);

        assert!(hollow_block(&room, 80.0).is_err());
        assert!(matches!(
            hollow_block(&room, 0.5),
            Err(GeometryError::MicroSolid)
        ));
    }

    #[test]
    fn stamp_opening_creates_clean_door_and_window_and_rejects_micro_slivers() {
        let wall = Block::from_aabb(
            "wall",
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(384.0, 16.0, 160.0),
            "DEV/DEV_MEASUREWALL01A",
        )
        .unwrap();
        let door = Block::from_aabb(
            "door_cut",
            DVec3::new(160.0, -8.0, 0.0),
            DVec3::new(224.0, 24.0, 112.0),
            "TOOLS/TOOLSTRIGGER",
        )
        .unwrap();
        let door_pieces = stamp_opening(&wall, &door, None).expect("door opening");
        assert_eq!(door_pieces.len(), 3, "left + right + lintel");
        let expected_vol = 384.0 * 16.0 * 160.0 - 64.0 * 16.0 * 112.0;
        let got_vol: f64 = door_pieces
            .iter()
            .map(|p| p.validate().unwrap().volume)
            .sum();
        assert!((got_vol - expected_vol).abs() < 1.0);

        let window = Block::from_aabb(
            "win_cut",
            DVec3::new(160.0, -8.0, 48.0),
            DVec3::new(224.0, 24.0, 96.0),
            "TOOLS/TOOLSTRIGGER",
        )
        .unwrap();
        let win_pieces = stamp_opening(&wall, &window, None).expect("window opening");
        assert_eq!(win_pieces.len(), 4, "left + right + sill + lintel");

        let sliver = Block::from_aabb(
            "bad_cut",
            DVec3::new(160.0, -8.0, 0.25),
            DVec3::new(224.0, 24.0, 112.0),
            "TOOLS/TOOLSTRIGGER",
        )
        .unwrap();
        assert!(matches!(
            stamp_opening(&wall, &sliver, None),
            Err(GeometryError::MicroSolid)
        ));
    }

    #[test]
    fn convex_merge_accepts_adjacent_and_rejects_l_shapes_and_gaps() {
        let a = Block::from_aabb("a", DVec3::ZERO, DVec3::new(64.0, 64.0, 64.0), "M").unwrap();
        let b = Block::from_aabb(
            "b",
            DVec3::new(64.0, 0.0, 0.0),
            DVec3::new(128.0, 64.0, 64.0),
            "M",
        )
        .unwrap();
        let merged = convex_merge_blocks(&[a.clone(), b]).expect("merge adjacent");
        let bb = merged.bounds().unwrap();
        assert_eq!(bb.min, DVec3::ZERO);
        assert_eq!(bb.max, DVec3::new(128.0, 64.0, 64.0));

        let gap = Block::from_aabb(
            "gap",
            DVec3::new(80.0, 0.0, 0.0),
            DVec3::new(144.0, 64.0, 64.0),
            "M",
        )
        .unwrap();
        assert!(matches!(
            convex_merge_blocks(&[a.clone(), gap]),
            Err(GeometryError::NonConvex { .. })
        ));

        let arm = Block::from_aabb(
            "arm",
            DVec3::new(64.0, 0.0, 0.0),
            DVec3::new(128.0, 128.0, 64.0),
            "M",
        )
        .unwrap();
        assert!(matches!(
            convex_merge_blocks(&[a, arm]),
            Err(GeometryError::NonConvex { .. })
        ));
    }

    #[test]
    fn snap_and_weld_vertices_align_to_grid_and_form_clean_wedge() {
        let mut blk = Block::from_aabb(
            "off",
            DVec3::new(1.3, 2.7, 0.0),
            DVec3::new(65.2, 66.1, 63.6),
            "M",
        )
        .unwrap();
        assert!(!is_block_on_structural_grid(&blk, 16));
        let moved = snap_block_vertices_to_grid(&mut blk, 16.0, &[]).expect("snap");
        assert!(moved > 0);
        assert!(is_block_on_structural_grid(&blk, 16));
        let bb = blk.bounds().unwrap();
        assert_eq!(bb.min, DVec3::ZERO);
        assert_eq!(bb.max, DVec3::new(64.0, 64.0, 64.0));

        let welded = weld_block_vertices(
            &mut blk,
            &[DVec3::new(64.0, 0.0, 64.0), DVec3::new(64.0, 64.0, 64.0)],
            None,
            None,
        )
        .expect("weld corners");
        assert_eq!(welded, 2);
        assert!(validate_csg_solid(&blk).is_ok());
    }
}
