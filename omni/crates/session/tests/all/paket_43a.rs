use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use omni_session::{
    ArrayCloneMode, CameraBookmark, Command, DescribeKind, InstanceFixupStyle, IoConnection,
    PositionSpec, Session, UserPrefabEntry, fixup_instance_name, next_numbered_name,
    parse_commands_json, sample_catmull_rom_frame, transform_subtree,
};
use serde_json::json;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn make_temp_dir(label: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "omni_session_43a_{label}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn seed_bunker_selection(session: &mut Session) -> Vec<String> {
    let summary = session
        .apply(&[
            Command::Block {
                name: Some("wall_a".to_owned()),
                shape: omni_session::BlockSpec::Box {
                    origin: PositionSpec::absolute(100.0, 200.0, 0.0),
                    size: [64.0, 64.0, 64.0],
                    material: None,
                },
            },
            Command::Object {
                name: Some("relay_01".to_owned()),
                classname: "logic_relay".to_owned(),
                origin: Some(PositionSpec::absolute(132.0, 232.0, 32.0)),
                properties: BTreeMap::from([("targetname".to_owned(), "relay_01".to_owned())]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: vec![IoConnection {
                    output: "OnTrigger".to_owned(),
                    target: "door_01".to_owned(),
                    input: "Open".to_owned(),
                    parameter: String::new(),
                    delay: 0.0,
                    refire_count: -1,
                }],
            },
            Command::Object {
                name: Some("door_01".to_owned()),
                classname: "func_door".to_owned(),
                origin: Some(PositionSpec::absolute(148.0, 232.0, 32.0)),
                properties: BTreeMap::from([("targetname".to_owned(), "door_01".to_owned())]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .expect("seed bunker");
    summary.created_ids
}

#[test]
fn func_instance_full_cycle_in_place_edit_export_and_collapse() {
    let dir = make_temp_dir("instance_cycle");
    let proj_dir = dir.join("main.mapire");
    let export_dir = dir.join("exported");
    let export_vmf = export_dir.join("main.vmf");

    let mut session = Session::new_in(&proj_dir).expect("create project");
    let seeded_ids = seed_bunker_selection(&mut session);
    session.set_selection(seeded_ids);
    session.save().expect("save baseline");

    let gen0 = session.instance_gen();
    let (inst_id, inst_path) = session
        .create_func_instance_from_selection("bunker_a", InstanceFixupStyle::Prefix)
        .expect("create func_instance");
    assert!(inst_path.is_file());
    assert!(inst_path.starts_with(proj_dir.join("instances")));
    assert!(session.instance_gen() > gen0);
    assert_eq!(session.selection(), vec![inst_id.clone()]);
    assert_eq!(session.map().blocks.len(), 0);
    assert_eq!(session.map().entities.len(), 1);
    assert_eq!(session.map().entities[0].classname, "func_instance");

    // 1-step undo restores original selection geometry/entities, redo restores func_instance.
    session.undo().expect("undo create_func_instance");
    assert_eq!(session.map().blocks.len(), 1);
    assert_eq!(session.map().entities.len(), 2);
    session.redo().expect("redo create_func_instance");
    assert_eq!(session.map().entities.len(), 1);

    let edges_before = session.collect_instance_preview_edges();
    assert!(!edges_before.is_empty());

    // Enter in-place edit and verify main-map save/export guards are active.
    let gen_before_edit = session.instance_gen();
    let entered = session
        .enter_instance_edit(&inst_id)
        .expect("enter instance edit");
    assert_eq!(entered, fs::canonicalize(&inst_path).unwrap());
    assert!(session.is_editing_instance());
    assert_eq!(session.instance_edit_breadcrumb(), vec!["bunker_a"]);
    assert!(session.save().is_err());
    assert!(session.export_vmf(&export_vmf).is_err());

    // Add a block and modify an entity inside the instance.
    session
        .apply(&[
            Command::Block {
                name: Some("roof_cap".to_owned()),
                shape: omni_session::BlockSpec::Box {
                    origin: PositionSpec::absolute(-32.0, -32.0, 64.0),
                    size: [64.0, 64.0, 16.0],
                    material: None,
                },
            },
            Command::Object {
                name: Some("lamp_sub".to_owned()),
                classname: "light".to_owned(),
                origin: Some(PositionSpec::absolute(0.0, 0.0, 48.0)),
                properties: BTreeMap::from([("_light".to_owned(), "255 240 200 180".to_owned())]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .expect("edit instance contents");

    // Exit with save = true persists edited instance and bumps instance_gen.
    let saved = session
        .exit_instance_edit(true)
        .expect("exit instance edit with save");
    assert!(saved.is_some());
    assert!(!session.is_editing_instance());
    assert!(session.instance_edit_breadcrumb().is_empty());
    assert!(session.instance_gen() > gen_before_edit);
    assert!(session.dirty());

    let edges_after = session.collect_instance_preview_edges();
    assert!(
        edges_after.len() > edges_before.len(),
        "preview edges should grow after adding block+light ({} vs {})",
        edges_after.len(),
        edges_before.len()
    );

    // Discarded edit does not modify disk.
    session
        .enter_instance_edit(&inst_id)
        .expect("re-enter instance edit");
    session
        .apply(&[Command::Object {
            name: Some("discarded_lamp".to_owned()),
            classname: "light".to_owned(),
            origin: Some(PositionSpec::absolute(16.0, 16.0, 48.0)),
            properties: BTreeMap::new(),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .expect("temp edit");
    assert!(
        session
            .exit_instance_edit(false)
            .expect("discard")
            .is_none()
    );

    // Export main VMF to a fresh directory; sibling instance VMF must travel losslessly.
    session.export_vmf(&export_vmf).expect("export main vmf");
    let main_vmf_text = fs::read_to_string(&export_vmf).expect("read exported main vmf");
    assert!(main_vmf_text.contains("func_instance"));
    let exported_inst = export_dir
        .join("instances")
        .join(inst_path.file_name().expect("instance file name"));
    let inst_vmf_text = fs::read_to_string(&exported_inst).expect("read exported instance vmf");
    assert!(inst_vmf_text.contains("255 240 200 180"));
    assert!(!inst_vmf_text.contains("discarded_lamp"));
    let exported_reloaded = Session::import_vmf(&exported_inst).expect("import exported instance");
    assert_eq!(exported_reloaded.map().blocks.len(), 2);
    assert_eq!(exported_reloaded.map().entities.len(), 3);

    // Collapse expands with prefix fixup in 1 undo step.
    let gen_before_collapse = session.instance_gen();
    session
        .collapse_func_instance(&inst_id)
        .expect("collapse func_instance");
    assert!(session.instance_gen() > gen_before_collapse);
    assert_eq!(session.map().blocks.len(), 2);
    assert!(
        session
            .map()
            .entities
            .iter()
            .all(|e| e.classname != "func_instance")
    );
    let relay = session
        .map()
        .entities
        .iter()
        .find(|e| {
            e.properties
                .get("targetname")
                .is_some_and(|tn| tn == "bunker_a-relay_01")
        })
        .expect("prefixed relay");
    assert_eq!(relay.connections[0].target, "bunker_a-door_01");

    session.undo().expect("undo collapse in 1 step");
    assert_eq!(session.map().blocks.len(), 0);
    assert_eq!(session.map().entities.len(), 1);
    assert_eq!(session.map().entities[0].classname, "func_instance");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn in_memory_instance_replace_vars_and_empty_selection_error() {
    let mut session = Session::new_in_memory();
    assert!(
        session
            .create_func_instance_from_selection("empty", InstanceFixupStyle::Prefix)
            .is_err()
    );
    let base1 = session.resolve_instance_base_dir();
    let base2 = session.resolve_instance_base_dir();
    assert_eq!(base1, base2);

    let seeded = seed_bunker_selection(&mut session);
    session.set_selection(seeded);
    let (inst_id, inst_path) = session
        .create_func_instance_from_selection("mem_inst", InstanceFixupStyle::Prefix)
        .expect("create in-memory instance");
    assert!(inst_path.starts_with(base1.join("instances")));

    // Add a $color parameter inside the instance and verify replace01 substitution.
    session.enter_instance_edit(&inst_id).expect("enter");
    session
        .apply(&[Command::Object {
            name: Some("param_lamp".to_owned()),
            classname: "light".to_owned(),
            origin: Some(PositionSpec::absolute(0.0, 0.0, 16.0)),
            properties: BTreeMap::from([("_light".to_owned(), "$color 200".to_owned())]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .expect("add param lamp");
    session.exit_instance_edit(true).expect("save in-memory");
    session
        .apply(&[Command::Set {
            target: inst_id.clone(),
            properties: BTreeMap::from([("replace01".to_owned(), "$color 120 200 255".to_owned())]),
            remove: Vec::new(),
        }])
        .expect("set replace01");

    let resolved = session
        .resolve_instance_subtree(&inst_id)
        .expect("resolve subtree");
    assert!(
        resolved
            .entities
            .iter()
            .any(|e| e.properties.get("_light").map(String::as_str) == Some("120 200 255 200"))
    );
    let _ = fs::remove_dir_all(&base1);
}

#[test]
fn user_prefabs_save_list_place_renumber_and_undo() {
    let dir = make_temp_dir("prefabs");
    let proj_dir = dir.join("prefab_test.mapire");
    let mut session = Session::new_in(&proj_dir).expect("create project");
    let seeded = seed_bunker_selection(&mut session);
    session.set_selection(seeded);

    let entry: UserPrefabEntry = session
        .save_selection_as_prefab("Turret Pod", None)
        .expect("save prefab");
    assert_eq!(entry.blocks, 1);
    assert_eq!(entry.entities, 2);
    assert!(entry.path.is_file());

    let list = session.list_user_prefabs(None);
    assert_eq!(list.len(), 1);
    assert_eq!(list[0].name, "turret_pod");

    // Place twice with yaw rotation; targetnames must renumber uniquely and undo in 1 step each.
    session
        .place_user_prefab(&entry.path, [256.0, 0.0, 0.0], 90.0)
        .expect("place prefab 1");
    session
        .place_user_prefab(&entry.path, [512.0, 0.0, 0.0], 180.0)
        .expect("place prefab 2");
    assert_eq!(session.map().blocks.len(), 3);
    assert_eq!(session.map().entities.len(), 6);

    let mut relay_names: Vec<String> = session
        .map()
        .entities
        .iter()
        .filter(|e| e.classname == "logic_relay")
        .filter_map(|e| e.properties.get("targetname").cloned())
        .collect();
    relay_names.sort();
    assert_eq!(relay_names, vec!["relay_01", "relay_02", "relay_03"]);

    session.undo().expect("undo second placement");
    assert_eq!(session.map().blocks.len(), 2);
    assert_eq!(session.map().entities.len(), 4);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn camera_bookmarks_persist_overwrite_cap_and_remove() {
    let dir = make_temp_dir("bookmarks");
    let proj_dir = dir.join("bm.mapire");
    {
        let mut session = Session::new_in(&proj_dir).expect("create project");
        session.add_camera_bookmark(CameraBookmark {
            name: "Overview".to_owned(),
            position: [100.0, 200.0, 300.0],
            yaw_deg: 45.0,
            pitch_deg: -20.0,
        });
        session.add_camera_bookmark(CameraBookmark {
            name: "overview".to_owned(),
            position: [10.0, 20.0, 30.0],
            yaw_deg: 90.0,
            pitch_deg: -10.0,
        });
        assert_eq!(session.camera_bookmarks().len(), 1);
        assert_eq!(session.camera_bookmarks()[0].position, [10.0, 20.0, 30.0]);

        for i in 1..=18 {
            session.add_camera_bookmark(CameraBookmark {
                name: format!("Shot {i}"),
                position: [f64::from(i), 0.0, 64.0],
                yaw_deg: 0.0,
                pitch_deg: 0.0,
            });
        }
        assert_eq!(session.camera_bookmarks().len(), 16);
        assert_eq!(session.camera_bookmarks()[0].name, "Shot 3");
        session.save().expect("save project");
    }

    {
        let mut reopened = Session::open(&proj_dir).expect("reopen project");
        assert_eq!(reopened.camera_bookmarks().len(), 16);
        assert_eq!(reopened.camera_bookmarks()[0].name, "Shot 3");
        let removed = reopened.remove_camera_bookmark(0).expect("remove first");
        assert_eq!(removed.name, "Shot 3");
    }

    let reopened_again = Session::open(&proj_dir).expect("reopen after remove");
    assert_eq!(reopened_again.camera_bookmarks().len(), 15);
    assert_eq!(reopened_again.camera_bookmarks()[0].name, "Shot 4");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn describe_and_reexports_cover_paket_43a() {
    let all = Session::describe(DescribeKind::Command, "all").expect("describe all");
    for cmd in ["paste_special", "stamp_subtree"] {
        assert!(all.topics.iter().any(|t| t == cmd), "missing `{cmd}`");
        let desc = Session::describe(DescribeKind::Command, cmd).expect("describe cmd");
        let ex = desc.example.expect("example");
        let _: Command = serde_json::from_value(ex)
            .unwrap_or_else(|e| panic!("invalid example for `{cmd}`: {e}"));
    }

    // A slightly wrong name leads to the real command.
    for cmd in ["paste_special", "stamp_subtree"] {
        let typo = &cmd[..cmd.len() - 1];
        let msg = parse_commands_json(&json!([{"cmd": typo}]))
            .expect_err("misspelled command must fail")
            .to_string();
        assert!(msg.contains(cmd), "no hint to `{cmd}`: {msg}");
    }

    // Confirm re-exported types and helpers are reachable from omni_session.
    let _mode = ArrayCloneMode::Linear {
        count: 1,
        offset: [64.0, 0.0, 0.0],
        rotation_step_deg: [0.0; 3],
    };
    assert_eq!(
        fixup_instance_name("p", "gate", InstanceFixupStyle::Prefix),
        "p-gate"
    );
    let _ = next_numbered_name("r_01", 1, &Default::default());
    assert!(sample_catmull_rom_frame(&[[0.0; 3], [0.0, 64.0, 0.0]], 0.5).is_some());
    let _ = transform_subtree(
        &[],
        &[],
        glam::DVec3::ZERO,
        glam::DVec3::ZERO,
        None,
        InstanceFixupStyle::None,
    );
}

#[test]
fn instance_path_confinement_replace_ordering_nested_export_play_guard_and_collapse_dedup() {
    let dir = make_temp_dir("audit_fixes");
    let proj_dir = dir.join("proj.mapire");
    let outside_vmf = dir.join("outside.vmf");
    let export_dir = dir.join("export");
    fs::write(&outside_vmf, "world\n{\n\"classname\" \"worldspawn\"\n}\n").expect("outside vmf");

    let mut session = Session::new_in(&proj_dir).expect("create project");
    let abs_outside = outside_vmf.to_string_lossy().into_owned();
    let esc = session
        .apply(&[
            Command::Object {
                name: Some("esc_rel".to_owned()),
                classname: "func_instance".to_owned(),
                origin: Some(PositionSpec::absolute(0.0, 0.0, 0.0)),
                properties: BTreeMap::from([("file".to_owned(), "../../etc/passwd".to_owned())]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            Command::Object {
                name: Some("esc_abs".to_owned()),
                classname: "func_instance".to_owned(),
                origin: Some(PositionSpec::absolute(0.0, 0.0, 0.0)),
                properties: BTreeMap::from([("file".to_owned(), abs_outside)]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .expect("insert escape instances")
        .created_ids;

    for id in &esc {
        assert!(session.enter_instance_edit(id).is_err());
        assert!(session.resolve_instance_subtree(id).is_err());
    }
    assert!(session.export_vmf(export_dir.join("main.vmf")).is_err());
    session.undo().expect("remove escape instances");

    // Non-finite camera bookmark values are rejected cleanly.
    session.add_camera_bookmark(CameraBookmark {
        name: "bad_nan".to_owned(),
        position: [f64::NAN, 0.0, 0.0],
        yaw_deg: 0.0,
        pitch_deg: 0.0,
    });
    session.add_camera_bookmark(CameraBookmark {
        name: "bad_inf".to_owned(),
        position: [0.0, 0.0, 0.0],
        yaw_deg: f64::INFINITY,
        pitch_deg: 0.0,
    });
    assert!(session.camera_bookmarks().is_empty());

    // Prepare nested instances: instances/sub/outer.vmf -> inner.vmf (relative to outer).
    let sub_dir = proj_dir.join("instances").join("sub");
    fs::create_dir_all(&sub_dir).expect("create sub dir");
    fs::write(
        sub_dir.join("inner.vmf"),
        "world\n{\n\"classname\" \"worldspawn\"\n}\nentity\n{\n\"classname\" \"func_door\"\n\"targetname\" \"d1\"\n\"speed\" \"$door_speed\"\n\"message\" \"$door\"\n}\n",
    )
    .expect("write inner");
    fs::write(
        sub_dir.join("outer.vmf"),
        "world\n{\n\"classname\" \"worldspawn\"\n}\nentity\n{\n\"classname\" \"func_instance\"\n\"targetname\" \"nested\"\n\"file\" \"inner.vmf\"\n\"replace01\" \"$door main\"\n\"replace02\" \"$door_speed 250\"\n\"replace1\" \"$door ignored\"\n}\n",
    )
    .expect("write outer");

    let outer_id = session
        .apply(&[Command::Object {
            name: Some("dup_inst".to_owned()),
            classname: "func_instance".to_owned(),
            origin: Some(PositionSpec::absolute(0.0, 0.0, 0.0)),
            properties: BTreeMap::from([
                ("targetname".to_owned(), "dup_inst".to_owned()),
                ("file".to_owned(), "instances/sub/outer.vmf".to_owned()),
                ("fixup_style".to_owned(), "0".to_owned()),
            ]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .expect("add outer")
        .created_ids[0]
        .clone();

    // prepare_play_job rejects compiling/hotpatching while inside an instance edit.
    session.enter_instance_edit(&outer_id).expect("enter outer");
    assert!(session.prepare_play_job(&Default::default()).is_err());
    // Replace ordering: $door_speed is resolved cleanly without $door prefix corruption.
    let inner_sub = session
        .resolve_instance_subtree("nested")
        .expect("resolve nested inner");
    let door = &inner_sub.entities[0];
    assert_eq!(
        door.properties.get("speed").map(String::as_str),
        Some("250")
    );
    assert_eq!(
        door.properties.get("message").map(String::as_str),
        Some("main")
    );
    session.exit_instance_edit(false).expect("exit outer");

    // Export copies nested inner.vmf next to exported outer.vmf.
    session
        .export_vmf(export_dir.join("main.vmf"))
        .expect("export nested");
    assert!(export_dir.join("instances/sub/outer.vmf").is_file());
    assert!(export_dir.join("instances/sub/inner.vmf").is_file());

    // Collapsing two duplicated instances sharing targetname disambiguates colliding names.
    let seeded = seed_bunker_selection(&mut session);
    session.set_selection(seeded);
    let (inst1, _) = session
        .create_func_instance_from_selection("same_prefix", InstanceFixupStyle::Prefix)
        .expect("create inst1");
    let inst2 = session
        .apply(&[Command::Duplicate {
            target: inst1.clone(),
            offset: [128.0, 0.0, 0.0],
            new_name: Some("same_prefix_copy".to_owned()),
        }])
        .expect("dup inst")
        .created_ids[0]
        .clone();
    session.collapse_func_instance(&inst1).expect("collapse 1");
    session.collapse_func_instance(&inst2).expect("collapse 2");
    let mut relay_names: Vec<String> = session
        .map()
        .entities
        .iter()
        .filter(|e| e.classname == "logic_relay")
        .filter_map(|e| e.properties.get("targetname").cloned())
        .collect();
    relay_names.sort();
    assert_eq!(
        relay_names,
        vec!["same_prefix-relay_01", "same_prefix-relay_02"]
    );

    let _ = fs::remove_dir_all(&dir);
}
