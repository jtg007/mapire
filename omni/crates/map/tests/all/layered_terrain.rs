//! Terrain in several layers and many-sided rocks: what the hill filling and the block check see.

use std::sync::Arc;

use glam::DVec3;
use omni_map::{
    Block, DisplacementGrid, Entity, Face, Map, Plane, VisPassConfig, hidden_ground_in_the_way,
    plan_vis_pass,
};

const MAP_HALF: f64 = 4096.0;
const TILE: f64 = 512.0;

/// Tile whose surface follows `height`, standing on `base_z`.
fn tile(id: String, x: f64, y: f64, base_z: f64, height: impl Fn(f64, f64) -> f64) -> Block {
    let mut block = Block::from_aabb(
        id,
        DVec3::new(x, y, base_z - 16.0),
        DVec3::new(x + TILE, y + TILE, base_z),
        "nature/blend_test",
    )
    .unwrap();
    let step = TILE / 8.0;
    let heights: Vec<f64> = (0..81)
        .map(|i| height(x + (i % 9) as f64 * step, y + (i / 9) as f64 * step))
        .collect();
    let grid = DisplacementGrid::from_height_grid(3, [x, y, base_z], base_z, &heights, &[0.0; 81])
        .unwrap();
    let top = block
        .faces
        .iter_mut()
        .find(|f| f.plane.normal.z > 0.9)
        .unwrap();
    top.displacement = Some(Arc::new(grid));
    block
}

/// Ridge along the y axis: 1200 high in the middle, on the ground at 1024 to both sides.
fn ridge(x: f64, _y: f64) -> f64 {
    (1200.0 * (1.6 - x.abs() / 640.0)).clamp(0.0, 1200.0)
}

fn tiles(name: &str, half_x: f64, base_z: f64, height: fn(f64, f64) -> f64) -> Vec<Block> {
    let (nx, ny) = ((2.0 * half_x / TILE) as i32, (2.0 * MAP_HALF / TILE) as i32);
    (0..nx * ny)
        .map(|i| {
            let x = (i % nx) as f64 * TILE - half_x;
            let y = (i / nx) as f64 * TILE - MAP_HALF;
            tile(format!("{name}{i}"), x, y, base_z, height)
        })
        .collect()
}

fn map_of(blocks: Vec<Block>) -> Map {
    Map {
        blocks,
        ..Map::default()
    }
}

/// Flat ground below the whole map and the ridge as terrain of its own on top.
fn layered_map() -> Map {
    let mut map = map_of(tiles("ground", MAP_HALF, 0.0, |_, _| 0.0));
    map.blocks.extend(tiles("ridge", 1024.0, 8.0, ridge));
    map
}

fn filled_width(map: &Map) -> f64 {
    let plan = plan_vis_pass(map, &VisPassConfig::default());
    let area: f64 = plan
        .cores
        .iter()
        .map(|b| b.bounds().unwrap().size())
        .map(|s| s.x * s.y)
        .sum();
    area / (2.0 * MAP_HALF)
}

#[test]
fn mountain_on_top_of_ground_is_filled_like_one_piece() {
    let single = map_of(tiles("ground", MAP_HALF, 0.0, ridge));
    let expected = filled_width(&single);
    assert!(expected >= 512.0, "ridge alone fills {expected}");
    assert_eq!(filled_width(&layered_map()), expected);
}

#[test]
fn filling_stays_below_the_surface() {
    let map = layered_map();
    for core in plan_vis_pass(&map, &VisPassConfig::default()).cores {
        let b = core.bounds().unwrap();
        for x in [b.min.x, b.max.x] {
            assert!(b.max.z < ridge(x, 0.0), "core {b:?} pokes out at {x}");
        }
    }
}

#[test]
fn filling_is_no_invisible_floor_until_someone_digs() {
    let mut map = layered_map();
    let cores = plan_vis_pass(&map, &VisPassConfig::default()).cores;
    assert!(!cores.is_empty());
    map.blocks.extend(cores);
    assert_eq!(hidden_ground_in_the_way(&map), []);
    map.blocks.retain(|b| !b.id.starts_with("ridge"));
    assert!(!hidden_ground_in_the_way(&map).is_empty());
}

#[test]
fn room_inside_the_mountain_stays_open() {
    let mut map = layered_map();
    map.entities
        .push(Entity::point("lamp", "light").with_property("origin", "-100 100 64"));
    let plan = plan_vis_pass(&map, &VisPassConfig::default());
    assert!(!plan.cores.is_empty());
    for core in &plan.cores {
        let b = core.bounds().unwrap();
        let inside = b.min.x < -100.0 && b.max.x > -100.0 && b.min.y < 100.0 && b.max.y > 100.0;
        assert!(!inside, "{b:?} fills the room");
    }
}

/// Rock with 24 sides as it comes out of a modelling tool, points rounded to two decimals.
const ROCK: [[[f64; 3]; 3]; 24] = [
    [
        [4508.1, 4462.92, 107.53],
        [4508.43, 4445.57, 113.68],
        [4487.78, 4439.57, 111.54],
    ],
    [
        [4505.82, 4428.19, 106.51],
        [4487.78, 4439.57, 111.54],
        [4508.43, 4445.57, 113.68],
    ],
    [
        [4487.78, 4439.57, 111.54],
        [4485.01, 4454.81, 103.19],
        [4508.1, 4462.92, 107.53],
    ],
    [
        [4508.1, 4462.92, 107.53],
        [4522.68, 4455.81, 101.23],
        [4508.43, 4445.57, 113.68],
    ],
    [
        [4508.1, 4462.92, 107.53],
        [4485.01, 4454.81, 103.19],
        [4499.17, 4472.12, 95.99],
    ],
    [
        [4522.68, 4455.81, 101.23],
        [4505.82, 4428.19, 106.51],
        [4508.43, 4445.57, 113.68],
    ],
    [
        [4505.82, 4428.19, 106.51],
        [4489.45, 4429.44, 98.42],
        [4487.78, 4439.57, 111.54],
    ],
    [
        [4505.82, 4428.19, 106.51],
        [4522.68, 4455.81, 101.23],
        [4517.89, 4434.23, 93.27],
    ],
    [
        [4478.69, 4442.74, 90.55],
        [4485.01, 4454.81, 103.19],
        [4487.78, 4439.57, 111.54],
    ],
    [
        [4478.69, 4442.74, 90.55],
        [4487.78, 4439.57, 111.54],
        [4489.45, 4429.44, 98.42],
    ],
    [
        [4515.73, 4464.43, 88.21],
        [4522.68, 4455.81, 101.23],
        [4508.1, 4462.92, 107.53],
    ],
    [
        [4515.73, 4464.43, 88.21],
        [4508.1, 4462.92, 107.53],
        [4499.17, 4472.12, 95.99],
    ],
    [
        [4499.33, 4430.24, 86.64],
        [4489.45, 4429.44, 98.42],
        [4505.82, 4428.19, 106.51],
    ],
    [
        [4478.69, 4442.74, 90.55],
        [4499.17, 4472.12, 95.99],
        [4485.01, 4454.81, 103.19],
    ],
    [
        [4499.33, 4430.24, 86.64],
        [4505.82, 4428.19, 106.51],
        [4517.89, 4434.23, 93.27],
    ],
    [
        [4517.89, 4434.23, 93.27],
        [4522.68, 4455.81, 101.23],
        [4515.73, 4464.43, 88.21],
    ],
    [
        [4478.69, 4442.74, 90.55],
        [4489.45, 4429.44, 98.42],
        [4499.33, 4430.24, 86.64],
    ],
    [
        [4494.02, 4455.57, 85.58],
        [4499.17, 4472.12, 95.99],
        [4478.69, 4442.74, 90.55],
    ],
    [
        [4517.89, 4434.23, 93.27],
        [4515.73, 4464.43, 88.21],
        [4508.01, 4447.44, 82.96],
    ],
    [
        [4515.7301, 4464.43, 88.21],
        [4499.17, 4472.12, 95.99],
        [4494.02, 4455.57, 85.58],
    ],
    [
        [4499.33, 4430.24, 86.64],
        [4517.89, 4434.23, 93.27],
        [4508.01, 4447.44, 82.96],
    ],
    [
        [4508.01, 4447.44, 82.96],
        [4515.73, 4464.43, 88.21],
        [4494.0199, 4455.5701, 85.58],
    ],
    [
        [4478.69, 4442.74, 90.55],
        [4499.3299, 4430.2398, 86.64],
        [4494.02, 4455.57, 85.58],
    ],
    [
        [4499.3299, 4430.2401, 86.64],
        [4508.01, 4447.44, 82.96],
        [4494.0199, 4455.5699, 85.58],
    ],
];

#[test]
fn many_sided_rock_is_a_valid_block() {
    let mut rock = Block::from_aabb("rock", DVec3::ZERO, DVec3::ONE, "nature/rock").unwrap();
    rock.faces = ROCK
        .iter()
        .map(|p| Plane::from_vmf_points(p.map(DVec3::from_array)).unwrap())
        .map(|plane| Face::new(plane, "nature/rock"))
        .collect();
    let metrics = rock.validate().unwrap();
    assert!(metrics.volume > 1000.0);
}
