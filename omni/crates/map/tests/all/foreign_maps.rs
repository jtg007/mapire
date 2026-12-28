//! Maps of other Source games become infantry maps for Empires.

use glam::DVec3;
use omni_map::{
    Block, CheckContext, Entity, ForeignSetup, Map, is_from_another_game, set_up_for_empires,
};

const LENGTH: f64 = 4096.0;

fn block(id: &str, min: [f64; 3], max: [f64; 3], material: &str) -> Block {
    let (min, max) = (DVec3::from_array(min), DVec3::from_array(max));
    Block::from_aabb(id, min, max, material).expect("block")
}

fn point(id: &str, class: &str, place: [f64; 3]) -> Entity {
    let [x, y, z] = place;
    Entity::point(id, class).with_property("origin", format!("{x} {y} {z}"))
}

/// A long hall with a wall and a gap in its middle.
fn hall() -> Map {
    let mut map = Map::default();
    let mut add = |id: &str, min, max| map.blocks.push(block(id, min, max, "concrete/wall"));
    add("floor", [0.0, 0.0, -16.0], [LENGTH, 512.0, 0.0]);
    add("roof", [0.0, 0.0, 256.0], [LENGTH, 512.0, 272.0]);
    add("south", [0.0, -16.0, -16.0], [LENGTH, 0.0, 272.0]);
    add("north", [0.0, 512.0, -16.0], [LENGTH, 528.0, 272.0]);
    add("west", [-16.0, -16.0, -16.0], [0.0, 528.0, 272.0]);
    add(
        "east",
        [LENGTH, -16.0, -16.0],
        [LENGTH + 16.0, 528.0, 272.0],
    );
    add("middle_a", [2040.0, 0.0, 0.0], [2056.0, 192.0, 256.0]);
    add("middle_b", [2040.0, 320.0, 0.0], [2056.0, 512.0, 256.0]);
    map
}

fn set_up(map: &mut Map) -> ForeignSetup {
    set_up_for_empires(map, &CheckContext::default(), |_| true, false)
}

fn places(map: &Map, class: &str) -> Vec<DVec3> {
    let mine = map.entities.iter().filter(|e| e.classname == class);
    mine.filter(|e| !e.properties.contains_key("pointNumber"))
        .filter_map(Entity::origin)
        .collect()
}

#[test]
fn teams_keep_their_sides_and_a_closed_door_is_no_wall() {
    let mut map = hall();
    for i in 0..3 {
        let y = 128.0 + 96.0 * f64::from(i);
        let (t, ct) = ("info_player_terrorist", "info_player_counterterrorist");
        map.entities
            .push(point(&format!("t{i}"), t, [256.0, y, 8.0]));
        map.entities
            .push(point(&format!("c{i}"), ct, [3840.0, y, 8.0]));
    }
    map.entities
        .push(point("gun", "weapon_ak47", [512.0, 256.0, 8.0]));
    let mut door = Entity::point("door", "func_door_rotating");
    let leaf = ([2040.0, 192.0, 0.0], [2056.0, 320.0, 256.0]);
    door.blocks.push(block("leaf", leaf.0, leaf.1, "wood/door"));
    map.entities.push(door);
    assert!(is_from_another_game(&map));

    let setup = set_up(&mut map);
    assert!(setup.own_team_starts);
    assert!(setup.starts.iter().all(|n| *n > 0), "{setup:?}");
    assert!(setup.flags > 0, "{setup:?}");
    let gone = |class: &str| !map.entities.iter().any(|e| e.classname == class);
    assert!(gone("weapon_ak47") && gone("info_player_terrorist"));
    let (nf, be) = (
        places(&map, "emp_info_player_nf"),
        places(&map, "emp_info_player_imp"),
    );
    let west = |all: &[DVec3]| all.iter().all(|p| p.x < 2040.0);
    let east = |all: &[DVec3]| all.iter().all(|p| p.x > 2056.0);
    assert!(
        (west(&nf) && east(&be)) || (east(&nf) && west(&be)),
        "{nf:?} {be:?}"
    );
    assert!(!is_from_another_game(&map), "it is a map for Empires now");
}

#[test]
fn without_teams_both_sides_start_far_apart_inside_the_hall() {
    let mut map = hall();
    for (i, x) in [200.0, 1500.0, 2600.0].into_iter().enumerate() {
        let class = "info_player_deathmatch";
        map.entities
            .push(point(&format!("dm{i}"), class, [x, 256.0, 8.0]));
    }
    let setup = set_up(&mut map);
    assert!(!setup.own_team_starts);
    let (nf, be) = (
        places(&map, "emp_info_player_nf"),
        places(&map, "emp_info_player_imp"),
    );
    assert!(!nf.is_empty() && !be.is_empty());
    assert!(nf[0].distance(be[0]) > LENGTH * 0.6, "{} {}", nf[0], be[0]);
    for place in nf.iter().chain(&be) {
        assert!((0.0..LENGTH).contains(&place.x) && (0.0..512.0).contains(&place.y));
        assert!(
            (0.0..64.0).contains(&place.z),
            "{place} stands on the floor"
        );
    }
}

#[test]
fn the_same_map_gives_the_same_result() {
    let run = || {
        let mut map = hall();
        map.entities
            .push(point("p", "info_player_start", [200.0, 256.0, 8.0]));
        set_up(&mut map);
        map.entities
    };
    assert_eq!(run(), run());
}

#[test]
fn a_map_without_any_ground_gets_no_starts_and_does_not_crash() {
    let mut map = Map::default();
    map.entities
        .push(point("p", "info_player_start", [0.0, 0.0, 0.0]));
    let setup = set_up(&mut map);
    assert_eq!(setup.starts, [0, 0]);
    assert!(
        !is_from_another_game(&Map::default()),
        "an empty map is nobody's"
    );
}

fn build_up(map: &mut Map) -> ForeignSetup {
    set_up_for_empires(map, &CheckContext::default(), |_| true, true)
}

#[test]
fn a_full_match_has_named_flags_that_drain_tickets_and_fair_cover() {
    let mut map = hall();
    map.blocks.retain(|b| !b.id.starts_with("middle"));
    map.entities.push(point(
        "start",
        "info_player_deathmatch",
        [256.0, 256.0, 8.0],
    ));
    let mut plain = map.clone();
    let before = set_up(&mut plain);
    let after = build_up(&mut map);
    assert!(after.flags >= before.flags.max(1));

    let flags = map.entities.iter();
    let flags: Vec<&Entity> = flags.filter(|e| e.classname == "emp_cap_point").collect();
    assert_eq!(flags.len(), after.flags);
    let mut names: Vec<&String> = flags
        .iter()
        .filter_map(|f| f.properties.get("locationName"))
        .collect();
    names.sort();
    names.dedup();
    assert_eq!(names.len(), flags.len(), "every flag has a name of its own");

    // Both halves of the hall get the same.
    let (mut west, mut east) = (0i32, 0i32);
    for e in map
        .entities
        .iter()
        .filter(|e| e.classname.starts_with("prop_"))
    {
        let x = e.origin().map_or(0.0, |o| o.x);
        if x < LENGTH * 0.45 {
            west += 1;
        } else if x > LENGTH * 0.55 {
            east += 1;
        }
    }
    assert!((west - east).abs() <= 1, "{west} and {east}");
}

#[test]
fn a_block_with_one_side_that_only_blocks_light_still_carries_players() {
    let mut map = hall();
    for face in &mut map.blocks[0].faces[1..] {
        face.material = "TOOLS/TOOLSBLOCKLIGHT".to_owned();
    }
    map.entities.push(point(
        "start",
        "info_player_deathmatch",
        [256.0, 256.0, 8.0],
    ));
    let setup = set_up(&mut map);
    assert!(setup.starts.iter().all(|n| *n > 0));
}
