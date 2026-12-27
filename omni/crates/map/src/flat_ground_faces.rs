//! Finds the terrain that does not need a material projected from three sides.
//!
//! `$seamless_scale` keeps textures on cliffs from stretching, but the graphics card reads every
//! texture three times for it. On ground up to 45° a plain projection from above looks the same.

use glam::DVec3;

use crate::disp_grid::sanitize_face_normal;
use crate::disp_qhull::cell_tris;
use crate::disp_road_bench::slope_deg;
use crate::model::{Block, Face, Map};

/// Up to this slope a texture seen from above stretches by less than half.
pub const FLAT_GROUND_MAX_SLOPE_DEG: f64 = 45.0;

/// Terrain faces of [`Map::blocks`] as `(block index, face index)`, split by their steepest part.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GroundFaces {
    pub flat: Vec<(usize, usize)>,
    pub steep: Vec<(usize, usize)>,
}

/// Sorts the terrain faces with a material that `wanted` accepts into flat and steep ones.
pub fn ground_faces_by_slope(map: &Map, mut wanted: impl FnMut(&Face) -> bool) -> GroundFaces {
    let mut found = GroundFaces::default();
    for (bi, block) in map.blocks.iter().enumerate() {
        for (fi, face) in block.faces.iter().enumerate() {
            if face.displacement.is_none() || !wanted(face) {
                continue;
            }
            let flat = steepest_slope(block, fi).is_some_and(|s| s <= FLAT_GROUND_MAX_SLOPE_DEG);
            if flat {
                found.flat.push((bi, fi));
            } else {
                found.steep.push((bi, fi));
            }
        }
    }
    found
}

/// Steepest triangle of a terrain face on a level block, or `None` for walls and ceilings.
fn steepest_slope(block: &Block, face_index: usize) -> Option<f64> {
    let grid = block.faces.get(face_index)?.displacement.as_ref()?;
    let shape = block.reconstruct().ok()?;
    let base = shape.faces.iter().find(|f| f.face_index == face_index)?;
    let up = sanitize_face_normal(base.normal_out);
    if up.z < 0.999 {
        return None;
    }
    let (points, _) = grid.eval_world_positions(&base.vertices, up)?;
    let side = grid.side();
    let mut steepest: f64 = 0.0;
    for r in 0..side - 1 {
        for c in 0..side - 1 {
            for (a, b, d) in cell_tris(r, c, side) {
                let normal = (points[b] - points[a]).cross(points[d] - points[a]);
                let normal = normal.try_normalize().unwrap_or(DVec3::X);
                // A tile that folds back shows its underside: never flat.
                steepest = steepest.max(if normal.z > 0.0 {
                    slope_deg(normal)
                } else {
                    90.0
                });
            }
        }
    }
    Some(steepest)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::disp_grid::DisplacementGrid;

    fn tile(id: &str, rise: f64) -> Block {
        let (min, max) = (DVec3::new(0.0, 0.0, -64.0), DVec3::new(256.0, 256.0, 0.0));
        let mut block = Block::from_aabb(id, min, max, "ground").expect("block");
        let side = 9;
        let heights: Vec<f64> = (0..side * side)
            .map(|i| rise * (i % side) as f64 / (side - 1) as f64)
            .collect();
        let grid =
            DisplacementGrid::from_height_grid(3, [0.0; 3], 0.0, &heights, &vec![0.0; side * side]);
        let top = block.faces.iter_mut().find(|f| f.plane.normal.z > 0.9);
        top.expect("top face").displacement = Some(Arc::new(grid.expect("grid")));
        block
    }

    #[test]
    fn only_ground_up_to_45_degrees_counts_as_flat() {
        let map = Map {
            blocks: vec![
                tile("level", 0.0),
                tile("hill", 250.0),
                tile("cliff", 300.0),
            ],
            ..Map::default()
        };
        let found = ground_faces_by_slope(&map, |f| f.material == "ground");
        let ids = |list: &[(usize, usize)]| -> Vec<&str> {
            list.iter()
                .map(|(b, _)| map.blocks[*b].id.as_str())
                .collect()
        };
        assert_eq!(ids(&found.flat), ["level", "hill"]);
        assert_eq!(ids(&found.steep), ["cliff"]);
        assert_eq!(
            ground_faces_by_slope(&map, |f| f.material == "other"),
            GroundFaces::default()
        );
    }
}
