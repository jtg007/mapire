//! Overlapping `trigger_vphysics_motion` fields drain every vehicle in Empires.

use glam::DVec3;
use omni_checks::run_all_checks;
use omni_map::{Block, Entity, Map};

const CODE: &str = "vphysics_motion_overlap_trap";

fn field(id: &str, x0: f64, x1: f64, disabled: &str) -> Entity {
    let mut ent =
        Entity::point(id, "trigger_vphysics_motion").with_property("StartDisabled", disabled);
    ent.blocks.push(
        Block::from_aabb(
            format!("{id}_b"),
            DVec3::new(x0, 32.0, 16.0),
            DVec3::new(x1, 160.0, 64.0),
            "TOOLS/TOOLSTRIGGER",
        )
        .unwrap(),
    );
    ent
}

fn hits(fields: Vec<Entity>) -> Vec<String> {
    let mut map = Map::sealed_test_room().unwrap();
    map.entities.extend(fields);
    run_all_checks(&map)
        .findings
        .iter()
        .filter(|f| f.code == CODE)
        .flat_map(|f| f.target_ids.clone())
        .collect()
}

#[test]
fn only_overlapping_active_motion_fields_are_reported() {
    let overlapping = vec![field("a", 0.0, 100.0, "0"), field("b", 50.0, 150.0, "0")];
    assert_eq!(hits(overlapping), ["a", "b"]);
    let touching = vec![field("a", 0.0, 100.0, "0"), field("b", 100.0, 150.0, "0")];
    assert!(hits(touching).is_empty());
    let one_asleep = vec![field("a", 0.0, 100.0, "0"), field("b", 50.0, 150.0, "1")];
    assert!(hits(one_asleep).is_empty());
}
