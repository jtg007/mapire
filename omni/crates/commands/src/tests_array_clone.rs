use std::collections::BTreeSet;

use glam::DVec3;
use omni_map::{
    Block, Entity, InstanceFixupStyle, IoConnection, Map, fixup_instance_name, next_numbered_name,
    sample_catmull_rom_frame, transform_subtree,
};

use crate::{ArrayCloneMode, Command, CommandError, History, canonical_map_hash};

fn approx_vec3(a: DVec3, b: DVec3, eps: f64) -> bool {
    (a - b).length() <= eps
}

fn approx_f64(a: f64, b: f64, eps: f64) -> bool {
    (a - b).abs() <= eps
}

fn yaw_of(ent: &Entity) -> f64 {
    ent.properties["angles"]
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap()
}

fn io_conn(target: &str, input: &str, delay: f64) -> IoConnection {
    IoConnection {
        output: "OnTrigger".to_string(),
        target: target.to_string(),
        input: input.to_string(),
        parameter: String::new(),
        delay,
        refire_count: -1,
    }
}

fn make_chain_entities(prefix_id: &str) -> (Entity, Entity) {
    let mut relay = Entity::point(format!("{prefix_id}_relay"), "logic_relay")
        .with_name("relay_01")
        .with_property("targetname", "relay_01")
        .with_property("origin", "100 0 0")
        .with_property("angles", "0 0 0")
        .with_property("target", "door_01");
    relay.connections.push(io_conn("door_01", "Open", 0.0));
    relay
        .connections
        .push(io_conn("alarm_global", "Enable", 1.0));
    let door = Entity::point(format!("{prefix_id}_door"), "prop_dynamic")
        .with_name("door_01")
        .with_property("targetname", "door_01")
        .with_property("parentname", "relay_01")
        .with_property("origin", "100 0 32")
        .with_property("angles", "0 0 0");
    (relay, door)
}

fn make_chain_map() -> Map {
    let mut map = Map::new();
    let (relay, door) = make_chain_entities("e");
    let alarm = Entity::point("e_alarm", "logic_relay")
        .with_name("alarm_global")
        .with_property("targetname", "alarm_global")
        .with_property("origin", "500 500 0");
    map.entities.extend([relay, door, alarm]);
    map
}

#[test]
fn radial_array_360_renumbers_io_chain_and_undoes_cleanly() {
    let h0 = History::new(make_chain_map());
    let base_hash = canonical_map_hash(h0.map());
    let (h1, out) = h0
        .apply(&[Command::PasteSpecial {
            targets: vec!["e_relay".to_string(), "e_door".to_string()],
            mode: ArrayCloneMode::Radial {
                count: 3,
                pivot: [0.0; 3],
                total_angle_deg: 360.0,
                rotate_items: true,
                height_step_hu: 0.0,
            },
            auto_number_names: true,
        }])
        .unwrap();
    assert_eq!(out.created_ids.len(), 6);
    assert_eq!(h1.map().entities.len(), 9);

    let mut relays: Vec<&Entity> = h1
        .map()
        .entities
        .iter()
        .filter(|e| e.classname == "logic_relay" && e.id != "e_alarm")
        .collect();
    relays.sort_by(|a, b| a.properties["targetname"].cmp(&b.properties["targetname"]));
    assert_eq!(relays.len(), 4);

    let pos = [
        DVec3::new(100.0, 0.0, 0.0),
        DVec3::new(0.0, 100.0, 0.0),
        DVec3::new(-100.0, 0.0, 0.0),
        DVec3::new(0.0, -100.0, 0.0),
    ];
    let mut seen = BTreeSet::new();
    for (i, r) in relays.iter().enumerate() {
        let want_r = format!("relay_0{}", i + 1);
        let want_d = format!("door_0{}", i + 1);
        assert_eq!(r.properties["targetname"], want_r);
        assert_eq!(r.name.as_deref(), Some(want_r.as_str()));
        assert_eq!(r.properties["target"], want_d);
        assert_eq!(r.connections[0].target, want_d);
        assert_eq!(r.connections[1].target, "alarm_global");
        assert!(approx_vec3(r.origin().unwrap(), pos[i], 1e-4));
        assert!(approx_f64(yaw_of(r), (i as f64) * 90.0, 1e-4));
        assert!(seen.insert(want_r.clone()));
        let door = h1
            .map()
            .entities
            .iter()
            .find(|e| e.properties["targetname"] == want_d)
            .unwrap();
        assert_eq!(door.properties["parentname"], want_r);
        assert!(seen.insert(want_d));
    }
    assert_eq!(seen.len(), 8);
    assert_eq!(canonical_map_hash(h1.undo().unwrap().map()), base_hash);
}

#[test]
fn radial_no_rotate_height_step_and_partial_arc() {
    let mut map = Map::new();
    map.entities.push(
        Entity::point("e0", "prop_static")
            .with_property("origin", "100 0 10")
            .with_property("angles", "0 15 0"),
    );
    let (h1, _) = History::new(map)
        .apply(&[Command::PasteSpecial {
            targets: vec!["e0".to_string()],
            mode: ArrayCloneMode::Radial {
                count: 3,
                pivot: [0.0; 3],
                total_angle_deg: 180.0,
                rotate_items: false,
                height_step_hu: 20.0,
            },
            auto_number_names: false,
        }])
        .unwrap();
    let clones: Vec<&Entity> = h1.map().entities.iter().filter(|e| e.id != "e0").collect();
    assert_eq!(clones.len(), 3);
    let mut zs: Vec<f64> = clones.iter().map(|e| e.origin().unwrap().z).collect();
    zs.sort_by(f64::total_cmp);
    assert!(approx_f64(zs[0], 30.0, 1e-4));
    assert!(approx_f64(zs[1], 50.0, 1e-4));
    assert!(approx_f64(zs[2], 70.0, 1e-4));
    assert!(clones.iter().all(|c| c.properties["angles"] == "0 15 0"));
    assert!(clones.iter().any(|e| approx_vec3(
        e.origin().unwrap(),
        DVec3::new(-100.0, 0.0, 70.0),
        1e-4
    )));
}

#[test]
fn linear_grid_and_spline_arrays_transform_correctly() {
    let mut map = Map::new();
    map.blocks
        .push(Block::from_aabb("b0", DVec3::ZERO, DVec3::splat(32.0), "DEV/WALL").unwrap());
    map.entities.push(
        Entity::point("p0", "prop_dynamic")
            .with_property("origin", "16 16 16")
            .with_property("angles", "0 0 0")
            .with_property("targetname", "node_01"),
    );
    let h0 = History::new(map);

    let (hl, out_l) = h0
        .apply(&[Command::PasteSpecial {
            targets: vec!["b0".to_string(), "p0".to_string()],
            mode: ArrayCloneMode::Linear {
                count: 2,
                offset: [100.0, 0.0, 0.0],
                rotation_step_deg: [0.0, 90.0, 0.0],
            },
            auto_number_names: true,
        }])
        .unwrap();
    assert_eq!(out_l.created_ids.len(), 4);
    let p_last = hl
        .map()
        .entities
        .iter()
        .find(|e| e.properties["targetname"] == "node_03")
        .unwrap();
    assert!(approx_vec3(
        p_last.origin().unwrap(),
        DVec3::new(216.0, 16.0, 16.0),
        1e-4
    ));
    assert!(approx_f64(yaw_of(p_last), 180.0, 1e-4));

    let (hg, out_g) = h0
        .apply(&[Command::PasteSpecial {
            targets: vec!["b0".to_string()],
            mode: ArrayCloneMode::Grid {
                counts: [2, 2, 2],
                spacing: [64.0; 3],
            },
            auto_number_names: true,
        }])
        .unwrap();
    assert_eq!(out_g.created_ids.len(), 7);
    assert_eq!(hg.map().blocks.len(), 8);

    // Spline starting at source centroid skips i == 0 (2 clones instead of 3).
    let (hs_skip, out_skip) = h0
        .apply(&[Command::PasteSpecial {
            targets: vec!["p0".to_string()],
            mode: ArrayCloneMode::Spline {
                control_points: vec![
                    [16.0, 16.0, 16.0],
                    [116.0, 16.0, 16.0],
                    [116.0, 116.0, 16.0],
                ],
                count: 3,
                align_tangent: true,
            },
            auto_number_names: true,
        }])
        .unwrap();
    assert_eq!(out_skip.created_ids.len(), 2);
    let end_ent = hs_skip
        .map()
        .entities
        .iter()
        .find(|e| approx_vec3(e.origin().unwrap(), DVec3::new(116.0, 116.0, 16.0), 1e-3))
        .unwrap();
    assert!(yaw_of(end_ent) > 45.0 && yaw_of(end_ent) <= 135.0);

    // Spline offset from source centroid emits all `count` clones aligned to +Y (90°).
    let (hs_all, out_all) = h0
        .apply(&[Command::PasteSpecial {
            targets: vec!["p0".to_string()],
            mode: ArrayCloneMode::Spline {
                control_points: vec![[200.0, 0.0, 0.0], [200.0, 200.0, 0.0]],
                count: 3,
                align_tangent: true,
            },
            auto_number_names: true,
        }])
        .unwrap();
    assert_eq!(out_all.created_ids.len(), 3);
    for ent in hs_all.map().entities.iter().filter(|e| e.id != "p0") {
        assert!(approx_f64(yaw_of(ent), 90.0, 1e-4));
    }
}

fn stamp_cmd(
    blocks: Vec<Block>,
    entities: Vec<Entity>,
    origin: [f64; 3],
    angles_deg: [f64; 3],
    auto_number_names: bool,
    fixup_prefix: Option<&str>,
    fixup_style: Option<InstanceFixupStyle>,
) -> Command {
    Command::StampSubtree {
        blocks,
        entities,
        origin,
        angles_deg,
        auto_number_names,
        fixup_prefix: fixup_prefix.map(str::to_owned),
        fixup_style,
    }
}

#[test]
fn stamp_subtree_applies_fixup_styles_and_auto_numbering() {
    let blk = Block::from_aabb(
        "src_b",
        DVec3::ZERO,
        DVec3::new(32.0, 16.0, 16.0),
        "DEV/WALL",
    )
    .unwrap();
    let (mut relay, door) = make_chain_entities("src");
    relay
        .properties
        .insert("origin".to_string(), "32 0 0".to_string());
    relay.connections.push(io_conn("!activator", "Kill", 0.0));

    let h0 = History::new(Map::new());
    let base_hash = canonical_map_hash(h0.map());
    let (h1, out1) = h0
        .apply(&[stamp_cmd(
            vec![blk.clone()],
            vec![relay.clone(), door.clone()],
            [100.0, 200.0, 10.0],
            [0.0, 90.0, 0.0],
            true,
            Some("west"),
            Some(InstanceFixupStyle::Prefix),
        )])
        .unwrap();
    assert_eq!(out1.created_ids.len(), 3);
    let r1 = h1
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "logic_relay")
        .unwrap();
    assert_eq!(r1.properties["targetname"], "west-relay_01");
    assert_eq!(r1.name.as_deref(), Some("west-relay_01"));
    assert_eq!(r1.properties["target"], "west-door_01");
    assert_eq!(r1.connections[0].target, "west-door_01");
    assert_eq!(r1.connections[1].target, "alarm_global");
    assert_eq!(r1.connections[2].target, "!activator");
    assert!(approx_vec3(
        r1.origin().unwrap(),
        DVec3::new(100.0, 232.0, 10.0),
        1e-4
    ));

    let (h2, _) = h1
        .apply(&[stamp_cmd(
            vec![blk],
            vec![relay.clone(), door.clone()],
            [0.0; 3],
            [0.0; 3],
            true,
            Some("west"),
            Some(InstanceFixupStyle::Prefix),
        )])
        .unwrap();
    assert!(
        h2.map()
            .entities
            .iter()
            .any(|e| e.properties["targetname"] == "west-relay_02")
    );
    assert!(
        h2.map()
            .entities
            .iter()
            .any(|e| e.properties["targetname"] == "west-door_02")
    );

    let (h3, _) = h0
        .apply(&[stamp_cmd(
            vec![],
            vec![relay, door],
            [0.0; 3],
            [0.0; 3],
            false,
            Some("east"),
            Some(InstanceFixupStyle::Suffix),
        )])
        .unwrap();
    let r3 = h3
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "logic_relay")
        .unwrap();
    assert_eq!(r3.properties["targetname"], "relay_01-east");
    assert_eq!(r3.connections[0].target, "door_01-east");
    assert_eq!(r3.connections[2].target, "!activator");
    assert_eq!(canonical_map_hash(h1.undo().unwrap().map()), base_hash);
}

#[test]
fn map_helpers_validation_and_serde_roundtrip() {
    for (raw, style) in [
        ("0", InstanceFixupStyle::Prefix),
        ("1", InstanceFixupStyle::Suffix),
        ("2", InstanceFixupStyle::None),
    ] {
        assert_eq!(InstanceFixupStyle::from_vmf_value(raw), style);
        assert_eq!(style.to_vmf_value(), raw);
    }
    assert_eq!(
        fixup_instance_name("p", "!activator", InstanceFixupStyle::Prefix),
        "!activator"
    );
    assert_eq!(fixup_instance_name("p", "", InstanceFixupStyle::Prefix), "");
    assert_eq!(
        fixup_instance_name("p", "gate", InstanceFixupStyle::None),
        "gate"
    );

    let mut used = BTreeSet::from(["turret_01", "turret_02", "door"].map(str::to_owned));
    assert_eq!(next_numbered_name("turret_01", 1, &used), "turret_03");
    used.insert("turret_03".to_owned());
    assert_eq!(next_numbered_name("turret_01", 1, &used), "turret_04");
    assert_eq!(next_numbered_name("relay_09", 1, &used), "relay_10");
    assert_eq!(next_numbered_name("door", 1, &used), "door_1");
    assert_eq!(next_numbered_name("door", 0, &used), "door_1");
    assert_eq!(next_numbered_name("fresh", 0, &used), "fresh");

    assert!(sample_catmull_rom_frame(&[[0.0; 3]], 0.5).is_none());
    assert!(sample_catmull_rom_frame(&[[0.0; 3], [0.0; 3]], 0.5).is_none());
    let (p, tan, yaw) = sample_catmull_rom_frame(&[[0.0; 3], [0.0, 100.0, 0.0]], 0.5).unwrap();
    assert!(
        approx_vec3(p, DVec3::new(0.0, 50.0, 0.0), 1e-6)
            && approx_vec3(tan, DVec3::Y, 1e-6)
            && approx_f64(yaw, 90.0, 1e-6)
    );

    let (_, ents) = transform_subtree(
        &[],
        &[Entity::point("e", "logic_relay").with_property("targetname", "sw_1")],
        DVec3::new(10.0, 20.0, 30.0),
        DVec3::ZERO,
        Some("x"),
        InstanceFixupStyle::None,
    );
    assert_eq!(ents[0].properties["targetname"], "sw_1");

    let h = History::new(make_chain_map());
    let paste = |targets: Vec<&str>, mode| Command::PasteSpecial {
        targets: targets.into_iter().map(str::to_owned).collect(),
        mode,
        auto_number_names: true,
    };
    let lin = |count| ArrayCloneMode::Linear {
        count,
        offset: [1.0, 0.0, 0.0],
        rotation_step_deg: [0.0; 3],
    };
    let grid = |counts| ArrayCloneMode::Grid {
        counts,
        spacing: [64.0; 3],
    };
    let spline = |cps, count| ArrayCloneMode::Spline {
        control_points: cps,
        count,
        align_tangent: true,
    };
    for bad in [
        paste(vec![], lin(1)),
        paste(vec!["e_relay"], lin(0)),
        paste(vec!["e_relay"], lin(513)),
        paste(vec!["e_relay"], grid([1, 1, 1])),
        paste(vec!["e_relay"], grid([10, 10, 10])),
        paste(vec!["e_relay"], spline(vec![[0.0; 3]], 2)),
        stamp_cmd(vec![], vec![], [0.0; 3], [0.0; 3], true, None, None),
    ] {
        assert!(matches!(
            h.apply(&[bad]),
            Err(CommandError::InvalidArgument { .. })
        ));
    }

    let roundtrip = vec![
        paste(vec!["e_relay"], lin(2)),
        paste(
            vec!["e_relay"],
            ArrayCloneMode::Radial {
                count: 3,
                pivot: [0.0; 3],
                total_angle_deg: 360.0,
                rotate_items: true,
                height_step_hu: 12.0,
            },
        ),
        paste(vec!["e_relay"], grid([2, 2, 1])),
        paste(
            vec!["e_relay"],
            spline(vec![[0.0; 3], [100.0, 0.0, 0.0]], 2),
        ),
        stamp_cmd(
            vec![],
            vec![Entity::point("x", "info_null")],
            [1.0, 2.0, 3.0],
            [0.0, 45.0, 0.0],
            true,
            Some("p"),
            Some(InstanceFixupStyle::Prefix),
        ),
    ];
    let back: Vec<Command> =
        serde_json::from_str(&serde_json::to_string(&roundtrip).unwrap()).unwrap();
    assert_eq!(back, roundtrip);
}
