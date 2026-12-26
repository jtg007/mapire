//! Minimap of terrain in several layers: only places below a ceiling are tunnels.

use std::sync::Arc;

use glam::DVec3;
use omni_map::{Block, DisplacementGrid, Map, Plane};
use omni_source::{compute_minimap_overview, count_tunnel_cells};

const HALF: f64 = 2048.0;

/// Square of flat terrain around the middle with its surface at `z`.
fn terrain(id: &str, half: f64, z: f64) -> Block {
    let min = DVec3::new(-half, -half, z - 16.0);
    let mut block = Block::from_aabb(id, min, DVec3::new(half, half, z), "nature/blend_snow_rock")
        .expect("block");
    let grid = DisplacementGrid::from_height_grid(3, [-half, -half, z], z, &[z; 81], &[0.0; 81])
        .expect("grid");
    let top = block.faces.iter_mut().find(|f| f.plane.normal.z > 0.9);
    top.expect("top").displacement = Some(Arc::new(grid));
    block
}

fn tunnel_cells(on_top: Vec<Block>) -> usize {
    let mut map = Map::default();
    map.blocks.push(terrain("ground", HALF, 0.0));
    map.blocks.extend(on_top);
    count_tunnel_cells(&map, &compute_minimap_overview(&map, "emp_layers_a1"))
}

#[test]
fn mountain_on_top_of_ground_is_no_tunnel() {
    assert_eq!(tunnel_cells(vec![terrain("mountain", 512.0, 800.0)]), 0);
}

#[test]
fn roof_above_ground_is_a_tunnel() {
    let (min, max) = (
        DVec3::new(-512.0, -512.0, 784.0),
        DVec3::new(512.0, 512.0, 800.0),
    );
    let roof = Block::from_aabb("roof", min, max, "concrete/roof").expect("roof");
    assert!(tunnel_cells(vec![roof]) > 1000);
}

#[test]
fn rock_in_a_mountain_is_no_tunnel() {
    let (min, max) = (
        DVec3::new(-256.0, -256.0, 700.0),
        DVec3::new(256.0, 256.0, 900.0),
    );
    let rock = Block::from_aabb("rock", min, max, "nature/rock").expect("rock");
    let mountain = terrain("mountain", 512.0, 800.0);
    assert_eq!(tunnel_cells(vec![mountain, rock]), 0);
}

#[test]
fn slanted_blocks_are_drawn_in_their_real_shape() {
    let (min, max) = (
        DVec3::new(-512.0, -512.0, 784.0),
        DVec3::new(512.0, 512.0, 800.0),
    );
    let roof = Block::from_aabb("roof", min, max, "concrete/roof").expect("roof");
    let full = tunnel_cells(vec![roof.clone()]);
    let mut corner = roof;
    let mut cut = corner.faces[0].clone();
    cut.plane = Plane::from_normal_distance(DVec3::new(1.0, 1.0, 0.0), 0.0).expect("plane");
    corner.faces.push(cut);
    let half = tunnel_cells(vec![corner]);
    let share = half as f64 / full as f64;
    assert!((0.45..0.6).contains(&share), "{half} of {full} cells");
}
