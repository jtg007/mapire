//! Rules that only the running game has taught.

use glam::DVec3;
use omni_checks::{GAME_RULES, game_rules_for, run_all_checks};
use omni_map::{Block, Entity, IoConnection, Map};

fn codes(map: &Map) -> Vec<String> {
    let findings = run_all_checks(map).findings;
    findings.into_iter().map(|f| f.code).collect()
}

fn flag(material: &str) -> Map {
    let zone = Block::from_aabb("zone", DVec3::ZERO, DVec3::splat(128.0), material).unwrap();
    let mut map = Map::sealed_test_room().unwrap();
    let flag = Entity::brush("flag", "emp_cap_point", vec![zone]);
    map.entities.push(flag);
    map
}

#[test]
fn a_flag_zone_that_the_game_would_draw_is_reported() {
    let has = |material: &str| codes(&flag(material)).contains(&"flag_zone_visible".to_owned());
    assert!(has("TOOLS/TOOLSTRIGGER") && has("tools\\toolstrigger"));
    assert!(!has("TOOLS/TOOLSNODRAW"));
}

#[test]
fn templates_actors_and_wildcards_are_checked_against_the_game() {
    let mut map = Map::sealed_test_room().unwrap();
    let mut hunt = Entity::point("hunt", "logic_relay");
    hunt.connections.push(IoConnection {
        output: "OnTrigger".to_owned(),
        target: "unlit_*_fast*".to_owned(),
        input: "Kill".to_owned(),
        parameter: String::new(),
        delay: 0.0,
        refire_count: -1,
    });
    map.entities.extend([
        Entity::point("born", "logic_auto").with_property("targetname", "born"),
        Entity::point("maker", "point_template").with_property("Template01", "Born"),
        Entity::point("walker", "generic_actor"),
        hunt,
    ]);
    let found = codes(&map);
    for code in [
        "logic_auto_in_template",
        "actor_without_nodes",
        "wildcard_inside_name",
    ] {
        assert!(found.contains(&code.to_owned()), "missing {code}");
    }

    map.entities.retain(|e| e.id != "maker");
    map.entities.push(Entity::point("node", "info_node"));
    for e in &mut map.entities {
        for c in &mut e.connections {
            c.target = "unlit_*".to_owned();
        }
    }
    let found = codes(&map);
    assert!(!found.iter().any(|c| {
        c == "logic_auto_in_template" || c == "actor_without_nodes" || c == "wildcard_inside_name"
    }));
}

#[test]
fn a_lamp_that_starts_off_must_not_bake_light() {
    let has = |material: &str, off: &str| {
        let lamp = Block::from_aabb("lamp", DVec3::ZERO, DVec3::splat(32.0), material).unwrap();
        let mut map = Map::sealed_test_room().unwrap();
        let brush = Entity::brush("lamp", "func_brush", vec![lamp]);
        map.entities.push(brush.with_property("StartDisabled", off));
        codes(&map).contains(&"switched_brush_bakes_light".to_owned())
    };
    assert!(has("LIGHTS/WHITE001", "1") && has("lights\\white001", "1"));
    assert!(!has("LIGHTS/WHITE001", "0") && !has("blackout/lamp", "1"));
}

#[test]
fn weather_around_a_gap_is_reported() {
    let has = |second_at: f64| {
        let part = |id: &str, x: f64| {
            let (a, b) = (DVec3::new(x, 0.0, 0.0), DVec3::new(x + 256.0, 256.0, 256.0));
            Block::from_aabb(id, a, b, "TOOLS/TOOLSTRIGGER").unwrap()
        };
        let mut map = Map::sealed_test_room().unwrap();
        let parts = vec![part("a", 0.0), part("b", second_at)];
        let rain = Entity::brush("rain", "func_precipitation", parts);
        map.entities.push(rain);
        codes(&map).contains(&"weather_box_covers_more".to_owned())
    };
    assert!(has(1024.0) && !has(256.0));
}

fn sends(from: &str, target: &str, input: &str, parameter: &str) -> Entity {
    let mut e = Entity::point(from, "logic_timer").with_property("targetname", from);
    e.connections.push(IoConnection {
        output: "OnTimer".to_owned(),
        target: target.to_owned(),
        input: input.to_owned(),
        parameter: parameter.to_owned(),
        delay: 0.0,
        refire_count: -1,
    });
    e
}

#[test]
fn health_above_the_maximum_of_an_actor_is_reported() {
    let has = |extra: Vec<Entity>| {
        let mut map = Map::sealed_test_room().unwrap();
        let actor = Entity::point("a", "generic_actor").with_property("targetname", "unlit_1");
        map.entities.push(actor);
        map.entities.extend(extra);
        codes(&map).contains(&"actor_health_capped".to_owned())
    };
    assert!(has(vec![sends("t", "unlit_1", "SetHealth", "70")]));
    assert!(has(vec![sends("t", "unlit_*", "SetHealth", "70")]));
    assert!(!has(vec![sends("t", "unlit_1", "SetHealth", "0")]));
    assert!(!has(vec![sends("t", "door", "SetHealth", "70")]));
    let raised = sends("m", "unlit_1", "AddOutput", "max_health 70");
    assert!(!has(vec![sends("t", "unlit_1", "SetHealth", "70"), raised]));
}

#[test]
fn a_relay_that_is_gone_at_the_second_trigger_is_reported() {
    let has = |flags: &str, sources: &[&str]| {
        let mut map = Map::sealed_test_room().unwrap();
        let relay = Entity::point("clock", "logic_relay").with_property("targetname", "clock");
        map.entities.push(relay.with_property("spawnflags", flags));
        let from = sources.iter().map(|s| sends(s, "clock", "Trigger", ""));
        map.entities.extend(from);
        codes(&map).contains(&"relay_gone_after_first_trigger".to_owned())
    };
    assert!(has("1", &["gate_nf", "gate_be"]));
    assert!(!has("1", &["gate_nf"]) && !has("0", &["gate_nf", "gate_be"]));
}

/// Turned into details, the houses of a city would no longer hide anything.
#[test]
fn angled_houses_stay_solid_and_keep_their_corners() {
    let found_as = |height: f64, material: &str| {
        let corners = [[0.0, 0.0], [601.0, 90.0], [520.0, 477.0], [33.0, 400.0]];
        let blocks = omni_map::extrude_polygon_2d(&corners, 0.0, height, material);
        let sky = DVec3::splat(-2000.0);
        let mut map = Map::sealed_test_room().unwrap();
        map.blocks.extend(blocks.unwrap());
        map.blocks
            .push(Block::from_aabb("far", sky, sky + 16.0, "BRICK/BRICKWALL003A").unwrap());
        map.blocks
            .push(Block::from_aabb("far2", -sky, -sky + 16.0, "BRICK/BRICKWALL003A").unwrap());
        codes(&map)
    };
    let found = |height: f64| found_as(height, "BRICK/BRICKWALL003A");
    let told = |list: Vec<String>, code: &str| list.iter().any(|c| c == code);
    // The sky above a narrow house: moved to the grid, it would tear a hole into the map
    assert!(told(found(40.0), "structural_off_grid"));
    assert!(!told(
        found_as(40.0, "TOOLS/TOOLSSKYBOX"),
        "structural_off_grid"
    ));
    assert!(!told(found(512.0), "vis_splitter_brushes"));
    assert!(!told(found(512.0), "structural_off_grid"));
    assert!(told(found(40.0), "vis_splitter_brushes"));
}

#[test]
fn parts_of_a_template_do_not_count_as_permanent_edicts() {
    let used = |flags: &str| {
        let mut map = Map::sealed_test_room().unwrap();
        map.entities.extend([
            Entity::point("maker", "point_template")
                .with_property("Template01", "Ghoul")
                .with_property("spawnflags", flags),
            Entity::point("ghoul", "generic_actor").with_property("targetname", "ghoul"),
        ]);
        run_all_checks(&map).headroom.used_edicts
    };
    assert_eq!(used("0") + 1, used("1"));
}

/// A light that stands still can be baked in; one that rides on a train cannot.
#[test]
fn a_light_on_a_train_is_no_mistake() {
    let told = |parent: &str| {
        let mut map = Map::sealed_test_room().unwrap();
        let light = Entity::point("glow", "light_dynamic").with_property("parentname", parent);
        map.entities.push(light);
        codes(&map).contains(&"dynamic_light_64p".to_owned())
    };
    assert!(told("") && !told("tram"));
}

/// A street light that a flag switches on cannot work without its name.
#[test]
fn a_light_that_something_switches_keeps_its_name() {
    let told = |target: &str| {
        let mut map = Map::sealed_test_room().unwrap();
        let mut flag = Entity::point("flag", "logic_relay");
        flag.connections.push(IoConnection {
            output: "OnTrigger".to_owned(),
            target: target.to_owned(),
            input: "TurnOn".to_owned(),
            parameter: String::new(),
            delay: 0.0,
            refire_count: -1,
        });
        let light = Entity::point("lamp", "light").with_property("targetname", "Street1");
        map.entities.extend([flag, light]);
        codes(&map).contains(&"named_static_light_edict_waste".to_owned())
    };
    assert!(told("hall1") && !told("street1") && !told("STREET*"));
}

#[test]
fn rules_are_short_and_found_by_class() {
    assert!(game_rules_for("EMP_CAP_POINT").any(|r| r.contains("canNFCap")));
    assert_eq!(game_rules_for("light").count(), 0);
    for rule in GAME_RULES {
        assert!(
            rule.text.len() <= 180,
            "{}: {}",
            rule.classname,
            rule.text.len()
        );
    }
}
