//! Closes hairline gaps between walls that let a map leak.
//!
//! Slanted walls of old maps often miss each other by a fraction of a unit. Whether the compiler
//! gets through depends on luck, so a map that was tight once may leak after it was restored.

use glam::DVec3;

use crate::model::{Block, Face, Map};
use crate::voxel_seal_grid::sealing_solid_from_world_block;

/// Wider openings are holes somebody has to look at.
const WIDEST_GAP_HU: f64 = 1.0;
/// Walls that meet at a slight angle are farther apart at their other end.
const OVERLAP_HU: f64 = 1.0;

/// One side of a wall that has to move by `distance` to close a gap.
#[derive(Debug, Clone, PartialEq)]
pub struct HairlineGap {
    pub block_id: String,
    pub face_index: usize,
    pub distance: f64,
}

/// Finds the first hairline gap the leak line `path` runs through, and the side to move for it,
/// which is always less than three units.
pub fn find_hairline_gap(map: &Map, path: &[[f64; 3]]) -> Option<HairlineGap> {
    let solid = |block: &&Block| sealing_solid_from_world_block(block).is_some();
    path.iter().find_map(|point| {
        let point = DVec3::from_array(*point);
        let walls = map
            .blocks
            .iter()
            .filter(|b| is_near(b, point))
            .filter(solid);
        // Sides that pass right by the point, each with how far they are away from it.
        let sides: Vec<(&Block, usize, f64)> = walls
            .flat_map(|block| {
                let sides = block.faces.iter().enumerate();
                sides.map(move |(i, face)| (block, i, in_front_of(face, point)))
            })
            .filter(|(_, _, distance)| distance.abs() < WIDEST_GAP_HU)
            .collect();
        let normal = |&(block, i, _): &(&Block, usize, f64)| block.faces[i].plane.normal;
        let hidden = |&(block, i, _): &(&Block, usize, f64)| {
            let material = block.faces[i].material.to_ascii_lowercase();
            material.ends_with("toolsnodraw")
        };
        let (a, b) = sides.iter().enumerate().find_map(|(i, a)| {
            let faces_a = |b: &&(&Block, usize, f64)| normal(a).dot(normal(b)) < -0.9;
            let other = |b: &&(&Block, usize, f64)| b.0.id != a.0.id;
            let b = sides[i + 1..].iter().filter(other).find(faces_a)?;
            Some((a, b))
        })?;
        let moved = if hidden(b) && !hidden(a) { b } else { a };
        Some(HairlineGap {
            block_id: moved.0.id.clone(),
            face_index: moved.1,
            distance: a.2.max(0.0) + b.2.max(0.0) + OVERLAP_HU,
        })
    })
}

fn in_front_of(face: &Face, point: DVec3) -> f64 {
    face.plane.normal.dot(point) - face.plane.distance
}

fn is_near(block: &Block, point: DVec3) -> bool {
    let mut sides = block.faces.iter();
    sides.all(|face| in_front_of(face, point) < WIDEST_GAP_HU)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_side_that_closes_a_hairline_gap_and_leaves_real_holes_alone() {
        let wall = |id: &str, x: [f64; 2]| {
            let (min, max) = (DVec3::new(x[0], 0.0, 0.0), DVec3::new(x[1], 16.0, 128.0));
            Block::from_aabb(id, min, max, "TOOLS/TOOLSNODRAW").expect("wall")
        };
        let mut map = Map::new();
        map.blocks = vec![wall("a", [0.0, 100.0]), wall("b", [100.2, 200.0])];
        let path = [[100.1, -300.0, 64.0], [100.1, 8.0, 64.0]];
        let gap = find_hairline_gap(&map, &path).expect("gap");
        let side = map
            .blocks
            .iter()
            .find(|b| b.id == gap.block_id)
            .expect("block");
        assert!(side.faces[gap.face_index].plane.normal.x.abs() > 0.99);
        assert!(gap.distance > 0.2 && gap.distance < 3.0);
        map.blocks[1] = wall("b", [110.0, 200.0]);
        assert_eq!(find_hairline_gap(&map, &[[105.0, 8.0, 64.0]]), None);
    }
}
