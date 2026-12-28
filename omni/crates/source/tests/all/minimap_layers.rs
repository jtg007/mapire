//! Minimap of terrain in several layers: only places below a ceiling are tunnels.

use std::sync::Arc;

use glam::DVec3;
use omni_map::{Block, DisplacementGrid, Entity, Map, Plane};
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

fn slab(id: &str, min: [f64; 3], max: [f64; 3], material: &str) -> Block {
    let (min, max) = (DVec3::from_array(min), DVec3::from_array(max));
    Block::from_aabb(id, min, max, material).expect("block")
}

#[test]
fn the_roof_of_a_map_that_is_one_building_is_lifted() {
    let mut map = Map::default();
    let mut add = |id: &str, low: f64, high: f64| {
        let block = slab(id, [-HALF, -HALF, low], [HALF, HALF, high], "concrete/a");
        map.blocks.push(block);
    };
    add("floor", 0.0, 16.0);
    add("ceiling", 256.0, 272.0);
    add("roof", 512.0, 528.0);
    let overview = compute_minimap_overview(&map, "emp_house_a1");
    assert_eq!(count_tunnel_cells(&map, &overview), 0);
}

#[test]
fn far_rooms_nobody_plays_in_and_the_outer_box_do_not_shrink_the_map() {
    let mut map = Map::default();
    let floor = slab(
        "floor",
        [-HALF, -HALF, -16.0],
        [HALF, HALF, 0.0],
        "concrete/a",
    );
    map.blocks.push(floor);
    let start = Entity::point("start", "emp_info_player_nf").with_property("origin", "0 0 8");
    map.entities.push(start);
    let alone = compute_minimap_overview(&map, "emp_far_a1");
    let far = [12_000.0, 12_000.0, 0.0];
    map.blocks
        .push(slab("room", far, [12_500.0, 12_500.0, 64.0], "concrete/a"));
    let mut wall = slab(
        "wall",
        [-15_000.0; 3],
        [-14_968.0, 15_000.0, 15_000.0],
        "TOOLS/TOOLSSKYBOX",
    );
    wall.name = Some("outer_box_x_low".to_owned());
    map.blocks.push(wall);
    assert_eq!(compute_minimap_overview(&map, "emp_far_a1"), alone);
    let camera = Entity::point("cam", "emp_info_player_imp");
    map.entities
        .push(camera.with_property("origin", "12200 12200 8"));
    assert_ne!(
        compute_minimap_overview(&map, "emp_far_a1"),
        alone,
        "a team plays there"
    );
}
