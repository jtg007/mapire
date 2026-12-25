use glam::DVec3;
use omni_map::{Block, Entity, IoConnection, Map};

use crate::{Command, CommandError, History, VisgroupOpKind, canonical_map_hash};

fn conn(output: &str, target: &str, input: &str, parameter: &str, delay: f64) -> IoConnection {
    IoConnection {
        output: output.to_string(),
        target: target.to_string(),
        input: input.to_string(),
        parameter: parameter.to_string(),
        delay,
        refire_count: -1,
    }
}

fn test_block(id: &str, name: &str) -> Block {
    let mut b = Block::from_aabb(
        id,
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(64.0, 64.0, 64.0),
        "DEV/DEV_MEASUREWALL01A",
    )
    .unwrap();
    b.name = Some(name.to_string());
    b
}

#[test]
fn set_connections_add_edit_clear_and_undo_redo() {
    let mut map = Map::new();
    map.entities
        .push(Entity::point("e-trg01", "trigger_multiple").with_name("door_trigger"));
    let h0 = canonical_map_hash(&map);

    let first = vec![conn("OnStartTouch", "door_a", "Open", "", 0.0)];
    let (h1, out1) = History::new(map)
        .apply(&[Command::SetConnections {
            target: "door_trigger".into(),
            connections: first.clone(),
        }])
        .unwrap();
    assert_eq!(out1.modified_ids, vec!["e-trg01"]);
    assert_eq!(h1.map().entities[0].connections, first);
    let h1_hash = canonical_map_hash(h1.map());

    let edited = vec![
        conn("OnStartTouch", "door_a", "Open", "", 0.25),
        conn("OnEndTouch", "door_a", "Close", "", 1.5),
    ];
    let (h2, out2) = h1
        .apply(&[Command::SetConnections {
            target: "e-trg01".into(),
            connections: edited.clone(),
        }])
        .unwrap();
    assert_eq!(out2.modified_ids, vec!["e-trg01"]);
    assert_eq!(h2.map().entities[0].connections, edited);
    let h2_hash = canonical_map_hash(h2.map());

    let (h3, out3) = h2
        .apply(&[Command::SetConnections {
            target: "e-trg01".into(),
            connections: Vec::new(),
        }])
        .unwrap();
    assert_eq!(out3.modified_ids, vec!["e-trg01"]);
    assert!(h3.map().entities[0].connections.is_empty());

    let back_h2 = h3.undo().unwrap();
    assert_eq!(canonical_map_hash(back_h2.map()), h2_hash);
    let back_h1 = back_h2.undo().unwrap();
    assert_eq!(canonical_map_hash(back_h1.map()), h1_hash);
    let back_h0 = back_h1.undo().unwrap();
    assert_eq!(canonical_map_hash(back_h0.map()), h0);
    assert_eq!(canonical_map_hash(back_h0.redo().unwrap().map()), h1_hash);
}

#[test]
fn set_connections_validates_fields_and_missing_target() {
    let mut map = Map::new();
    let mut ent = Entity::point("e-btn01", "func_button").with_name("btn");
    ent.connections = vec![conn("OnPressed", "lamp", "TurnOn", "", 0.0)];
    map.entities.push(ent);
    let initial_hash = canonical_map_hash(&map);
    let h = History::new(map);

    for (out, tgt, inp, delay) in [
        ("  ", "lamp", "TurnOn", 0.0),
        ("OnPressed", "", "TurnOn", 0.0),
        ("OnPressed", "lamp", " ", 0.0),
        ("OnPressed", "lamp", "TurnOn", -0.1),
        ("OnPressed", "lamp", "TurnOn", f64::NAN),
        ("OnPressed", "lamp", "TurnOn", f64::INFINITY),
    ] {
        let err = h
            .apply(&[Command::SetConnections {
                target: "btn".into(),
                connections: vec![conn(out, tgt, inp, "", delay)],
            }])
            .unwrap_err();
        assert!(matches!(err, CommandError::InvalidArgument { .. }));
        assert_eq!(canonical_map_hash(h.map()), initial_hash);
    }

    let missing = h
        .apply(&[Command::SetConnections {
            target: "no_such_entity".into(),
            connections: Vec::new(),
        }])
        .unwrap_err();
    assert!(matches!(missing, CommandError::TargetNotFound { .. }));
    assert_eq!(canonical_map_hash(h.map()), initial_hash);
}

#[test]
fn set_connections_rejects_forbidden_control_chars() {
    let mut map = Map::new();
    map.entities
        .push(Entity::point("e-btn01", "func_button").with_name("btn"));
    let initial_hash = canonical_map_hash(&map);
    let h = History::new(map);
    for (out, tgt, inp, param) in [
        ("On\"Pressed", "lamp", "TurnOn", ""),
        ("OnPressed", "lamp\n2", "TurnOn", ""),
        ("OnPressed", "lamp", "Turn\rOn", ""),
        ("OnPressed", "lamp", "TurnOn", "a\0b"),
        ("OnPressed", "lamp", "TurnOn", "a\x1bb"),
    ] {
        let err = h
            .apply(&[Command::SetConnections {
                target: "btn".into(),
                connections: vec![conn(out, tgt, inp, param, 0.0)],
            }])
            .unwrap_err();
        assert!(matches!(err, CommandError::InvalidArgument { .. }));
        assert_eq!(canonical_map_hash(h.map()), initial_hash);
    }
}

#[test]
fn visgroup_op_lifecycle_assign_remove_delete_and_undo_redo() {
    let mut map = Map::new();
    map.blocks.push(test_block("b-w01", "wall_a"));
    map.entities
        .push(Entity::point("e-l01", "light").with_name("lamp_a"));
    map.entities.push(
        Entity::brush("e-d01", "func_detail", vec![test_block("b-d01", "trim_a")])
            .with_name("detail_a"),
    );
    map.vmf_extra.visgroups_raw = Some("visgroups\n{\n}".to_string());
    let h0 = canonical_map_hash(&map);

    let (h1, _) = History::new(map)
        .apply(&[
            vis_cmd(VisgroupOpKind::Create {
                name: "  Lights  ".into(),
                color: None,
            }),
            vis_cmd(VisgroupOpKind::Create {
                name: "Details".into(),
                color: Some([12, 34, 56]),
            }),
        ])
        .expect("create visgroups");
    assert_eq!(h1.map().visgroups.len(), 2);
    assert_eq!(h1.map().visgroups[0].id, 1);
    assert_eq!(h1.map().visgroups[0].name, "Lights");
    assert_eq!(h1.map().visgroups[1].id, 2);
    assert_eq!(h1.map().visgroups[1].color, [12, 34, 56]);
    assert_ne!(h1.map().visgroups[0].color, h1.map().visgroups[1].color);
    assert!(h1.map().vmf_extra.visgroups_raw.is_none());

    let (h2, _) = h1
        .apply(&[vis_cmd(VisgroupOpKind::Rename {
            id: 1,
            name: " Lighting ".into(),
        })])
        .expect("rename visgroup");
    assert_eq!(h2.map().visgroups[0].name, "Lighting");
    assert!(h2.map().vmf_extra.visgroups_raw.is_none());

    let (h3, out_assign) = h2
        .apply(&[
            vis_cmd(VisgroupOpKind::Assign {
                id: 2,
                targets: vec!["wall_a".into(), "lamp_a".into(), "trim_a".into()],
            }),
            vis_cmd(VisgroupOpKind::Assign {
                id: 1,
                targets: vec!["wall_a".into(), "b-w01".into(), "detail_a".into()],
            }),
        ])
        .expect("assign visgroups");
    for expected_id in ["b-w01", "e-l01", "e-d01", "b-d01"] {
        assert!(out_assign.modified_ids.contains(&expected_id.to_string()));
    }
    fn ent<'a>(m: &'a Map, id: &str) -> &'a Entity {
        m.entities.iter().find(|e| e.id == id).unwrap()
    }
    assert_eq!(h3.map().blocks[0].visgroup_ids, vec![1, 2]);
    assert_eq!(ent(h3.map(), "e-l01").visgroup_ids, vec![2]);
    assert_eq!(ent(h3.map(), "e-d01").visgroup_ids, vec![1]);
    assert_eq!(ent(h3.map(), "e-d01").blocks[0].visgroup_ids, vec![2]);
    let h3_hash = canonical_map_hash(h3.map());

    let (h4, out_rm) = h3
        .apply(&[vis_cmd(VisgroupOpKind::Remove {
            id: 1,
            targets: vec!["wall_a".into()],
        })])
        .expect("remove visgroup");
    assert_eq!(out_rm.modified_ids, vec!["b-w01"]);
    assert_eq!(h4.map().blocks[0].visgroup_ids, vec![2]);

    let (h5, out_del) = h4
        .apply(&[vis_cmd(VisgroupOpKind::Delete { id: 2 })])
        .expect("delete visgroup");
    assert_eq!(h5.map().visgroups.len(), 1);
    assert_eq!(h5.map().visgroups[0].id, 1);
    assert!(h5.map().blocks[0].visgroup_ids.is_empty());
    assert!(ent(h5.map(), "e-l01").visgroup_ids.is_empty());
    assert!(ent(h5.map(), "e-d01").blocks[0].visgroup_ids.is_empty());
    assert_eq!(ent(h5.map(), "e-d01").visgroup_ids, vec![1]);
    assert!(out_del.modified_ids.contains(&"b-w01".to_string()));
    assert!(out_del.modified_ids.contains(&"e-l01".to_string()));
    assert!(out_del.modified_ids.contains(&"b-d01".to_string()));
    let h5_hash = canonical_map_hash(h5.map());

    let back_h4 = h5.undo().unwrap();
    let back_h3 = back_h4.undo().unwrap();
    assert_eq!(canonical_map_hash(back_h3.map()), h3_hash);
    assert_eq!(
        canonical_map_hash(back_h3.redo().unwrap().redo().unwrap().map()),
        h5_hash
    );
    let back_h0 = back_h3.undo().unwrap().undo().unwrap().undo().unwrap();
    assert_eq!(canonical_map_hash(back_h0.map()), h0);
}

#[test]
fn visgroup_op_validates_inputs_and_is_atomic_on_bad_target() {
    let mut map = Map::new();
    map.blocks.push(test_block("b-w01", "wall_a"));
    let (h, _) = History::new(map)
        .apply(&[vis_cmd(VisgroupOpKind::Create {
            name: "Geometry".into(),
            color: None,
        })])
        .unwrap();
    let baseline = canonical_map_hash(h.map());
    let err = h
        .apply(&[vis_cmd(VisgroupOpKind::Assign {
            id: 1,
            targets: vec!["wall_a".into(), "does_not_exist".into()],
        })])
        .unwrap_err();
    assert!(matches!(err, CommandError::TargetNotFound { .. }));
    assert!(h.map().blocks[0].visgroup_ids.is_empty());
    assert_eq!(canonical_map_hash(h.map()), baseline);
    for raw in [
        r#"{"cmd":"visgroup_op","op":"create","name":"   "}"#,
        r#"{"cmd":"visgroup_op","op":"rename","id":1,"name":""}"#,
        r#"{"cmd":"visgroup_op","op":"rename","id":99,"name":"Ghost"}"#,
        r#"{"cmd":"visgroup_op","op":"delete","id":99}"#,
        r#"{"cmd":"visgroup_op","op":"assign","id":99,"targets":["wall_a"]}"#,
        r#"{"cmd":"visgroup_op","op":"assign","id":1,"targets":[]}"#,
        r#"{"cmd":"visgroup_op","op":"remove","id":1,"targets":[]}"#,
    ] {
        let cmd: Command = serde_json::from_str(raw).unwrap();
        assert!(matches!(
            h.apply(&[cmd]),
            Err(CommandError::InvalidArgument { .. })
        ));
        assert_eq!(canonical_map_hash(h.map()), baseline);
    }
}

fn cordon_str(mins: &str, maxs: &str, active: u8) -> String {
    format!(
        "cordon\n{{\n\t\"mins\" \"({mins})\"\n\t\"maxs\" \"({maxs})\"\n\t\"active\" \"{active}\"\n}}"
    )
}

fn vis_cmd(op: VisgroupOpKind) -> Command {
    Command::VisgroupOp { op }
}

#[test]
fn set_cordon_sets_normalizes_toggles_and_restores_hash() {
    let mut map = Map::new();
    map.vmf_extra.cordons_raw = Some(
        "cordons\n{\n\t\"active\" \"1\"\n\tcordon\n\t{\n\t\t\"active\" \"1\"\n\t\tbox\n\t\t{\n\t\t\t\"mins\" \"(-200 -100 -64)\"\n\t\t\t\"maxs\" \"(300 400 256)\"\n\t\t}\n\t}\n}"
            .to_string(),
    );
    let h0 = canonical_map_hash(&map);
    let (h1, out1) = History::new(map)
        .apply(&[Command::SetCordon {
            active: false,
            min: None,
            max: None,
        }])
        .expect("toggle off preserving cordons_raw bounds");
    assert_eq!(out1.modified_ids, vec!["world"]);
    assert!(h1.map().vmf_extra.cordons_raw.is_none());
    assert_eq!(
        h1.map().vmf_extra.cordon_raw.as_deref(),
        Some(cordon_str("-200 -100 -64", "300 400 256", 0).as_str())
    );
    let (h2, _) = h1
        .apply(&[Command::SetCordon {
            active: true,
            min: Some([256.0, -128.0, 320.0]),
            max: Some([-256.0, 512.0, -64.0]),
        }])
        .expect("set reversed bounds");
    let h2_hash = canonical_map_hash(h2.map());
    assert_eq!(
        h2.map().vmf_extra.cordon_raw.as_deref(),
        Some(cordon_str("-256 -128 -64", "256 512 320", 1).as_str())
    );
    let (h3, _) = h2
        .apply(&[Command::SetCordon {
            active: false,
            min: None,
            max: Some([1024.0, 512.0, 320.0]),
        }])
        .expect("update max keeping min");
    assert_eq!(
        h3.map().vmf_extra.cordon_raw.as_deref(),
        Some(cordon_str("-256 -128 -64", "1024 512 320", 0).as_str())
    );
    let back_h2 = h3.undo().unwrap();
    assert_eq!(canonical_map_hash(back_h2.map()), h2_hash);
    let back_h0 = back_h2.undo().unwrap().undo().unwrap();
    assert_eq!(canonical_map_hash(back_h0.map()), h0);
    assert_eq!(
        canonical_map_hash(back_h0.redo().unwrap().redo().unwrap().map()),
        h2_hash
    );
}

#[test]
fn set_cordon_defaults_and_rejects_degenerate_bounds() {
    let h = History::new(Map::new());
    let (h1, out) = h
        .apply(&[Command::SetCordon {
            active: true,
            min: None,
            max: None,
        }])
        .expect("default cordon");
    assert_eq!(out.modified_ids, vec!["world"]);
    assert_eq!(
        h1.map().vmf_extra.cordon_raw.as_deref(),
        Some(cordon_str("-512 -512 -128", "512 512 512", 1).as_str())
    );

    let baseline = canonical_map_hash(h.map());
    for (min, max) in [
        (Some([0.0, 0.0, 0.0]), Some([15.9, 100.0, 100.0])),
        (Some([0.0, 0.0, 0.0]), Some([100.0, 8.0, 100.0])),
        (Some([0.0, 0.0, 0.0]), Some([100.0, 100.0, 0.0])),
        (Some([f64::NAN, 0.0, 0.0]), Some([100.0, 100.0, 100.0])),
        (Some([0.0, 0.0, 0.0]), Some([f64::INFINITY, 100.0, 100.0])),
    ] {
        assert!(matches!(
            h.apply(&[Command::SetCordon {
                active: true,
                min,
                max,
            }]),
            Err(CommandError::InvalidArgument { .. })
        ));
        assert_eq!(canonical_map_hash(h.map()), baseline);
    }
}

#[test]
fn io_vis_cordon_commands_roundtrip_serde() {
    let samples = [
        r#"{"cmd":"set_connections","target":"e-1","connections":[{"output":"OnTrigger","target":"door","input":"Open","parameter":"","delay":0.5,"refire_count":-1}]}"#,
        r#"{"cmd":"visgroup_op","op":"create","name":"Props"}"#,
        r#"{"cmd":"visgroup_op","op":"rename","id":1,"name":"Static Props"}"#,
        r#"{"cmd":"visgroup_op","op":"assign","id":1,"targets":["b-1","e-1"]}"#,
        r#"{"cmd":"visgroup_op","op":"remove","id":1,"targets":["b-1"]}"#,
        r#"{"cmd":"visgroup_op","op":"delete","id":1}"#,
        r#"{"cmd":"set_cordon","active":true}"#,
        r#"{"cmd":"set_cordon","active":false,"min":[-64,-64,-64],"max":[64,64,64]}"#,
    ];
    for raw in samples {
        let cmd: Command = serde_json::from_str(raw).unwrap();
        let encoded = serde_json::to_string(&cmd).unwrap();
        assert_eq!(serde_json::from_str::<Command>(&encoded).unwrap(), cmd);
    }
}
