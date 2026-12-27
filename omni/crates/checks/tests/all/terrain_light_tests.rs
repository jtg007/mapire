//! Black patches on terrain walls that are too steep for the light compiler.

use glam::DVec3;
use omni_checks::run_all_checks;
use omni_map::{Block, DisplacementGrid, Map};

const CODE: &str = "terrain_too_steep_for_light";

/// One 640 HU tile with a wall of `rise` HU between two rows of points, 80 HU apart.
fn reported(rise: f64, material: &str) -> bool {
    let (lo, hi) = (DVec3::new(0.0, 0.0, 0.0), DVec3::new(640.0, 640.0, 64.0));
    let mut tile = Block::from_aabb("tile", lo, hi, material).unwrap();
    let top = tile
        .faces
        .iter()
        .position(|f| f.plane.normal.z > 0.9)
        .unwrap();
    let mut grid = DisplacementGrid::flat(3, [0.0, 0.0, 64.0]).unwrap();
    for (i, distance) in grid.distances.iter_mut().enumerate() {
        *distance = if i / 9 >= 4 { rise } else { 0.0 };
    }
    tile.faces[top].displacement = Some(grid.into());
    let mut map = Map::sealed_test_room().unwrap();
    map.blocks.push(tile);
    run_all_checks(&map).findings.iter().any(|f| f.code == CODE)
}

#[test]
fn only_visible_walls_above_the_limit_are_reported() {
    assert!(reported(400.0, "nature/rock"));
    assert!(!reported(200.0, "nature/rock"));
    assert!(!reported(400.0, "TOOLS/TOOLSNODRAW"));
}
