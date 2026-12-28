//! Objects below the ground, triggers for nobody and doubled suns.

use glam::DVec3;
use omni_checks::{CheckFinding, SuggestedFix, run_all_checks};
use omni_map::{Block, Entity, Map};

fn found<'a>(all: &'a [CheckFinding], code: &str) -> Vec<&'a CheckFinding> {
    all.iter().filter(|f| f.code == code).collect()
}

fn slab(id: &str, z: f64) -> Block {
    Block::from_aabb(
        id,
        DVec3::new(-256.0, -256.0, z - 16.0),
        DVec3::new(256.0, 256.0, z),
        "NATURE/BLENDDIRTGRASS008A",
    )
    .expect("slab")
}

#[test]
fn a_commander_below_the_terrain_is_reported_and_lifted() {
    let mut terrain = slab("b-ground", 400.0);
    let top = terrain
        .faces
        .iter()
        .position(|f| f.plane.normal.z > 0.9)
        .expect("top");
    let flat = omni_map::DisplacementGrid::flat(3, [-256.0, -256.0, 400.0]);
    terrain.faces[top].displacement = Some(std::sync::Arc::new(flat.expect("grid")));
    let commander = |z: f64| {
        Entity::point("e-cv", "emp_nf_commander").with_property("origin", format!("0 0 {z}"))
    };
    let mut map = Map::new();
    map.blocks.push(terrain);
    map.entities.push(commander(250.0));
    let report = run_all_checks(&map);
    let buried = found(&report.findings, "object_below_ground");
    assert_eq!(buried.len(), 1);
    let Some(SuggestedFix::SetEntityProperty { value, .. }) = &buried[0].fix else {
        panic!("no repair");
    };
    assert_eq!(value, "0 0 402");

    // On the ground, slightly sunk in, or in a tunnel with a floor everything is fine.
    map.entities[0] = commander(400.0);
    assert!(found(&run_all_checks(&map).findings, "object_below_ground").is_empty());
    map.entities[0] = commander(375.0);
    assert!(found(&run_all_checks(&map).findings, "object_below_ground").is_empty());
    map.entities[0] = commander(100.0);
    map.blocks.push(slab("b-tunnel", 90.0));
    assert!(found(&run_all_checks(&map).findings, "object_below_ground").is_empty());
}

#[test]
fn triggers_without_flags_and_doubled_objects_are_reported() {
    let mut map = Map::new();
    for (id, class, flags) in [
        ("t-ok", "trigger_multiple", "1"),
        ("t-nobody", "trigger_multiple", "0"),
        ("sun-1", "light_environment", "0"),
        ("sun-2", "light_environment", "0"),
        ("fog-1", "env_fog_controller", "1"),
        ("fog-2", "env_fog_controller", "0"),
    ] {
        let e = Entity::point(id, class).with_property("origin", "0 0 0");
        map.entities.push(e.with_property("spawnflags", flags));
    }
    let report = run_all_checks(&map);
    let targets = |code: &str| -> Vec<String> {
        let all = found(&report.findings, code);
        all.iter().flat_map(|f| f.target_ids.clone()).collect()
    };
    assert_eq!(targets("trigger_for_nobody"), ["t-nobody"]);
    assert_eq!(targets("several_suns"), ["sun-1", "sun-2"]);
    assert!(targets("several_master_fogs").is_empty());
}
