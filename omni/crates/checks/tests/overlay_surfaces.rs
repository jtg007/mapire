//! Overlays need at least one existing face.

use glam::DVec3;
use omni_checks::{Severity, run_all_checks};
use omni_map::{Block, Entity, Map};

#[test]
fn only_overlays_without_a_face_are_reported() {
    let mut map = Map::new();
    let mut floor = Block::from_aabb(
        "b-floor",
        DVec3::new(-64.0, -64.0, -16.0),
        DVec3::new(64.0, 64.0, 0.0),
        "CONCRETE/CONCRETEFLOOR001A",
    )
    .expect("floor");
    floor.faces[0].vmf_side_id = Some(7);
    map.blocks.push(floor);
    for (id, sides) in [("e-good", "7"), ("e-gone", "99 100"), ("e-empty", "")] {
        map.entities.push(
            Entity::point(id, "info_overlay")
                .with_property("material", "decals/blood1")
                .with_property("sides", sides),
        );
    }
    let report = run_all_checks(&map);
    let finding = report
        .findings
        .iter()
        .find(|f| f.code == "overlay_without_surface")
        .expect("finding");
    assert_eq!(finding.target_ids, ["e-gone", "e-empty"]);
    assert_eq!(finding.severity, Severity::Warning);
}
