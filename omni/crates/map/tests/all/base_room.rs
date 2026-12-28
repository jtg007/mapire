//! A commander needs room for a vehicle factory, a radar and one more building next to the barracks.

use std::sync::Arc;

use glam::DVec3;
use omni_map::{
    BaseRoom, Block, CheckContext, DisplacementGrid, Entity, Map, ModelHullBounds,
    apply_sculpt_stroke, find_base_room, plan_base_room,
};

const HALF: f64 = 5120.0;
const TILE: f64 = 512.0;

/// Terrain following `height`, with the barracks and the command vehicle of one team in the middle.
fn base(height: impl Fn(f64, f64) -> f64) -> Map {
    let mut map = Map::new();
    let n = (2.0 * HALF / TILE) as usize;
    for i in 0..n * n {
        let (x, y) = ((i % n) as f64 * TILE - HALF, (i / n) as f64 * TILE - HALF);
        let (lo, hi) = (DVec3::new(x, y, -16.0), DVec3::new(x + TILE, y + TILE, 0.0));
        let mut block = Block::from_aabb(format!("t{i}"), lo, hi, "nature/blend_test").unwrap();
        let step = TILE / 8.0;
        let heights: Vec<f64> = (0..81)
            .map(|k| height(x + (k % 9) as f64 * step, y + (k / 9) as f64 * step))
            .collect();
        let grid = DisplacementGrid::from_height_grid(3, [x, y, 0.0], 0.0, &heights, &[0.0; 81]);
        let top = block.faces.iter_mut().find(|f| f.plane.normal.z > 0.9);
        top.unwrap().displacement = Some(Arc::new(grid.unwrap()));
        map.blocks.push(block);
    }
    map.entities = vec![
        point("barracks", "emp_building_nf_barracks", 0.0, 0.0),
        point("vehicle", "emp_nf_commander", 0.0, 700.0),
    ];
    map
}

fn point(id: &str, class: &str, x: f64, y: f64) -> Entity {
    Entity::point(id, class).with_property("origin", format!("{x} {y} 0"))
}

fn crate_at(id: &str, x: f64, y: f64) -> Entity {
    point(id, "prop_static", x, y)
        .with_property("model", "models/props/crate.mdl")
        .with_property("solid", "6")
}

/// Level up to `radius`, outside of it dunes that no building may stand on.
fn island(radius: f64) -> impl Fn(f64, f64) -> f64 {
    move |x, y| {
        let outside = (x.abs().max(y.abs()) - radius).max(0.0);
        let crest = ((x / 256.0).floor() as i64 + (y / 256.0).floor() as i64).rem_euclid(2);
        outside.min(100.0) * crest as f64
    }
}

/// Too steep for any building, like a base at the bottom of a funnel.
fn bowl(x: f64, y: f64) -> f64 {
    (x.hypot(y) - 500.0).max(0.0) * 0.2
}

/// Knows how large a crate is, like Mapire does as soon as the game is installed.
fn crates() -> CheckContext {
    let mut ctx = CheckContext::default();
    let size = ModelHullBounds {
        min: DVec3::new(-32.0, -32.0, 0.0),
        max: DVec3::new(32.0, 32.0, 64.0),
        static_prop_ok: true,
    };
    ctx.model_bounds
        .insert("models/props/crate.mdl".to_owned(), size);
    ctx
}

fn room(map: &Map) -> BaseRoom {
    let mut all = find_base_room(map, &crates());
    assert_eq!(all.len(), 1, "one team has a command vehicle");
    all.remove(0)
}

#[test]
fn level_ground_has_room_for_everything() {
    let map = base(|_, _| 0.0);
    let room = room(&map);
    let (factory, radar, spare) = (room.factory.unwrap(), room.radar.unwrap(), room.spare);
    assert!(spare.is_some());
    assert!(!room.few_factory_places());
    let gap = (factory[0] - radar[0])
        .abs()
        .max((factory[1] - radar[1]).abs());
    assert!(gap >= 600.0 + 390.0, "they stand in each other: {gap}");
    assert!(plan_base_room(&map, &CheckContext::default()).is_empty());
}

#[test]
fn a_team_without_command_vehicle_has_no_base() {
    let mut map = base(|_, _| 0.0);
    map.entities.pop();
    assert!(find_base_room(&map, &CheckContext::default()).is_empty());
}

#[test]
fn uneven_ground_is_reported_and_levelled() {
    let ctx = CheckContext::default();
    for radius in [500.0, 1500.0] {
        let mut map = base(island(radius));
        assert_eq!(room(&map).spare, None, "level up to {radius}");
        let plan = plan_base_room(&map, &ctx);
        assert!(!plan.strokes.is_empty());
        for stroke in &plan.strokes {
            apply_sculpt_stroke(&mut map.blocks, stroke);
        }
        let after = room(&map);
        assert!(after.spare.is_some(), "level up to {radius}: {after:?}");
        assert!(
            !after.few_factory_places(),
            "level up to {radius}: {after:?}"
        );
        assert!(plan_base_room(&map, &ctx).is_empty(), "nothing left to do");
    }
}

#[test]
fn a_factory_that_stands_already_needs_no_second_place() {
    let mut map = base(bowl);
    assert_eq!(room(&map).factory, None);
    let factory = point("factory", "emp_building_nf_vehiclefactory", 1300.0, 0.0);
    map.entities.push(factory);
    let after = room(&map);
    assert_eq!(after.factory, Some([1300.0, 0.0]));
    assert!(!after.few_factory_places());
}

#[test]
fn crates_in_the_way_are_named_and_moved() {
    let ctx = crates();
    let mut map = base(|_, _| 0.0);
    // A crate every 480 units leaves no gap for the factory.
    for i in 0..225 {
        let (x, y) = (f64::from(i % 15 - 7) * 480.0, f64::from(i / 15 - 7) * 480.0);
        if x.hypot(y) > 700.0 {
            map.entities.push(crate_at(&format!("c{i}"), x, y));
        }
    }
    let before = room(&map);
    assert_eq!(before.factory, None);
    assert!(!before.in_the_way.is_empty());
    assert!(before.in_the_way.iter().all(|id| id.starts_with('c')));
    let plan = plan_base_room(&map, &ctx);
    assert!(plan.strokes.is_empty(), "the ground is fine");
    for (id, to) in &plan.moves {
        let entity = map.entities.iter_mut().find(|e| e.id == *id).unwrap();
        let origin = format!("{} {} {}", to.x, to.y, to.z);
        entity.properties.insert("origin".to_owned(), origin);
    }
    let after = room(&map);
    assert!(after.spare.is_some(), "{after:?}");
}
