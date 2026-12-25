use std::collections::BTreeMap;

use omni_session::{
    Command, DescribeKind, DynamicLightConversionPreview, FgdChoice, FgdClassSchema, FgdIoPort,
    IoConnection, PositionSpec, Session, canonical_map_hash, is_non_edict_class,
    parse_commands_json, preview_dynamic_light_conversion,
};
use serde_json::json;

#[test]
fn empires_starter_passes_guardian_with_zero_fgd_false_positives() {
    let session = Session::new_empires_starter().expect("create empires starter");
    let ctx = session.assets().check_context();
    assert!(!ctx.known_fgd_classes.is_empty());
    assert!(ctx.fgd_schemas.contains_key("worldspawn"));
    assert!(ctx.fgd_schemas.contains_key("func_door"));
    assert!(ctx.fgd_schemas.contains_key("emp_cap_point"));

    let report = session.run_checks();
    assert_eq!(report.error_count(), 0, "findings: {:#?}", report.findings);
    assert_eq!(
        report.warning_count(),
        0,
        "findings: {:#?}",
        report.findings
    );
}

#[test]
fn real_emp_template_vmf_has_zero_fgd_schema_false_positives() {
    let Some(path) = omni_session::discover_dedicated_server(None)
        .map(|srv| srv.game_dir.join("mapsrc").join("emp_template.vmf"))
        .filter(|p| p.is_file())
    else {
        eprintln!("skipping emp_template.vmf check (file absent)");
        return;
    };

    let session = Session::import_vmf(&path).expect("import emp_template.vmf");
    let report = session.run_checks();
    // Empires 2.39 `empires.fgd` genuinely omits legacy `emp_resource_point.MaxResources`
    // (present on ref1..ref3 in official `emp_template.vmf`), so verify zero input/output
    // false positives and that `emp_resource_point.MaxResources` is the only unknown key.
    let io_findings: Vec<_> = report
        .findings
        .iter()
        .filter(|f| matches!(f.code.as_str(), "fgd_unknown_input" | "fgd_unknown_output"))
        .collect();
    assert!(
        io_findings.is_empty(),
        "emp_template.vmf FGD I/O false positives: {io_findings:#?}"
    );
    for finding in report
        .findings
        .iter()
        .filter(|f| f.code == "fgd_unknown_key")
    {
        let expected_prefix = format!("{} unknown FGD key(s)", finding.target_ids.len());
        assert!(
            finding.message_en.starts_with(&expected_prefix)
                && finding
                    .message_en
                    .ends_with(": emp_resource_point.MaxResources."),
            "unexpected emp_template.vmf fgd_unknown_key finding: {finding:#?}"
        );
        for id in &finding.target_ids {
            let ent = session
                .map()
                .entities
                .iter()
                .find(|e| &e.id == id)
                .unwrap_or_else(|| panic!("missing target entity `{id}`"));
            assert_eq!(ent.classname, "emp_resource_point");
            assert!(ent.properties.contains_key("MaxResources"));
        }
    }
}

#[test]
fn describe_covers_paket_42a_commands_and_entity_io_ports() {
    let all = Session::describe(DescribeKind::Command, "all").expect("list commands");
    for name in ["batch_set", "convert_dynamic_lights"] {
        assert!(all.topics.iter().any(|t| t == name), "missing `{name}`");
        let doc = Session::describe(DescribeKind::Command, name).expect("describe command");
        let ex = doc.example.expect("command example");
        let parsed: Command = serde_json::from_value(ex.clone())
            .unwrap_or_else(|e| panic!("example for `{name}` failed to parse: {e} ({ex})"));

        let mut session = Session::new_in_memory();
        let mut props = BTreeMap::new();
        props.insert("_light".to_owned(), "255 255 255 200".to_owned());
        session
            .apply(&[
                Command::Object {
                    name: Some("lamp1".to_owned()),
                    classname: "light".to_owned(),
                    origin: Some(PositionSpec::absolute(0.0, 0.0, 64.0)),
                    properties: props.clone(),
                    blocks: Vec::new(),
                    block_ids: Vec::new(),
                    connections: Vec::new(),
                },
                Command::Object {
                    name: Some("lamp2".to_owned()),
                    classname: "light".to_owned(),
                    origin: Some(PositionSpec::absolute(64.0, 0.0, 64.0)),
                    properties: props,
                    blocks: Vec::new(),
                    block_ids: Vec::new(),
                    connections: Vec::new(),
                },
                Command::Object {
                    name: Some("dyn1".to_owned()),
                    classname: "light_dynamic".to_owned(),
                    origin: Some(PositionSpec::absolute(128.0, 0.0, 64.0)),
                    properties: BTreeMap::new(),
                    blocks: Vec::new(),
                    block_ids: Vec::new(),
                    connections: Vec::new(),
                },
            ])
            .expect("seed lights");
        session
            .apply(&[parsed])
            .unwrap_or_else(|e| panic!("example for `{name}` failed: {e}"));
    }

    let err = parse_commands_json(&json!([{"cmd": "nonexistent_42a_cmd"}]))
        .expect_err("unknown cmd must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("batch_set"),
        "err hint missing batch_set: {msg}"
    );
    assert!(
        msg.contains("convert_dynamic_lights"),
        "err hint missing convert_dynamic_lights: {msg}"
    );

    let session = Session::new_in_memory();
    let cls = session.fgd_class("func_door").expect("func_door FGD class");
    assert!(!cls.inputs.is_empty(), "func_door must have inputs");
    assert!(!cls.outputs.is_empty(), "func_door must have outputs");

    let desc = Session::describe(DescribeKind::Entity, "func_door").expect("describe func_door");
    assert!(!desc.inputs.is_empty(), "describe func_door missing inputs");
    assert!(
        !desc.outputs.is_empty(),
        "describe func_door missing outputs"
    );
    assert!(desc.inputs.len() <= 16);
    assert!(desc.outputs.len() <= 16);
    assert!(desc.inputs.iter().any(|s| s.starts_with("Open(")));
    assert!(desc.outputs.iter().any(|s| s.starts_with("OnOpen(")));
}

#[test]
fn run_checks_detects_fgd_unknown_key_input_output_and_dynamic_light() {
    let mut session = Session::new_empires_starter().expect("starter");
    session
        .apply(&[
            Command::Object {
                name: Some("cap1".to_owned()),
                classname: "emp_cap_point".to_owned(),
                origin: Some(PositionSpec::absolute(0.0, 0.0, 32.0)),
                properties: BTreeMap::from([("targetname".to_owned(), "cp1".to_owned())]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            Command::Object {
                name: Some("door1".to_owned()),
                classname: "func_door".to_owned(),
                origin: Some(PositionSpec::absolute(128.0, 0.0, 32.0)),
                properties: BTreeMap::from([
                    ("targetname".to_owned(), "door_a".to_owned()),
                    ("bogus_door_key".to_owned(), "42".to_owned()),
                ]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: vec![
                    IoConnection {
                        output: "OnOpen".to_owned(),
                        target: "cp1".to_owned(),
                        input: "Enable".to_owned(),
                        parameter: String::new(),
                        delay: 0.0,
                        refire_count: -1,
                    },
                    IoConnection {
                        output: "OnBogusOutput".to_owned(),
                        target: "door_a".to_owned(),
                        input: "BogusInput".to_owned(),
                        parameter: String::new(),
                        delay: 0.0,
                        refire_count: -1,
                    },
                ],
            },
            Command::Object {
                name: Some("dyn_bad".to_owned()),
                classname: "light_dynamic".to_owned(),
                origin: Some(PositionSpec::absolute(0.0, 128.0, 96.0)),
                properties: BTreeMap::new(),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .expect("add invalid entities");

    let report = session.run_checks();
    let codes: Vec<&str> = report.findings.iter().map(|f| f.code.as_str()).collect();
    assert!(codes.contains(&"fgd_unknown_key"), "codes={codes:?}");
    assert!(codes.contains(&"fgd_unknown_input"), "codes={codes:?}");
    assert!(codes.contains(&"fgd_unknown_output"), "codes={codes:?}");
    assert!(codes.contains(&"dynamic_light_64p"), "codes={codes:?}");
}

#[test]
fn batch_set_syncs_world_skyname_and_undoes_in_one_step() {
    let mut session = Session::new_empires_starter().expect("starter");
    let orig_sky = session.metadata().sky.clone();
    session
        .apply(&[
            Command::Object {
                name: Some("l1".to_owned()),
                classname: "light".to_owned(),
                origin: Some(PositionSpec::absolute(0.0, 0.0, 128.0)),
                properties: BTreeMap::new(),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            Command::Object {
                name: Some("l2".to_owned()),
                classname: "light".to_owned(),
                origin: Some(PositionSpec::absolute(64.0, 0.0, 128.0)),
                properties: BTreeMap::new(),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .expect("seed lights");
    let before_hash = canonical_map_hash(session.map());

    session
        .apply(&[Command::BatchSet {
            targets: vec!["world".to_owned(), "l1".to_owned(), "l2".to_owned()],
            properties: BTreeMap::from([("skyname".to_owned(), "empsky_dawn".to_owned())]),
            remove: Vec::new(),
        }])
        .expect("batch_set world + lights");

    assert_eq!(session.metadata().sky, "empsky_dawn");
    assert_eq!(
        session
            .map()
            .world_properties
            .get("skyname")
            .map(String::as_str),
        Some("empsky_dawn")
    );
    for name in ["l1", "l2"] {
        let ent = session
            .map()
            .entities
            .iter()
            .find(|e| e.name.as_deref() == Some(name))
            .expect("light entity");
        assert_eq!(
            ent.properties.get("skyname").map(String::as_str),
            Some("empsky_dawn")
        );
    }

    session.undo().expect("undo batch_set");
    assert_eq!(session.metadata().sky, orig_sky);
    assert_eq!(canonical_map_hash(session.map()), before_hash);
}

#[test]
fn convert_dynamic_lights_preview_apply_and_single_step_undo() {
    let mut session = Session::new_empires_starter().expect("starter");
    session
        .apply(&[
            Command::Object {
                name: Some("dyn1".to_owned()),
                classname: "light_dynamic".to_owned(),
                origin: Some(PositionSpec::absolute(0.0, 0.0, 128.0)),
                properties: BTreeMap::from([
                    ("targetname".to_owned(), "beacon".to_owned()),
                    ("_light".to_owned(), "255 128 64 300".to_owned()),
                    ("distance".to_owned(), "256".to_owned()),
                ]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            Command::Object {
                name: Some("relay1".to_owned()),
                classname: "logic_relay".to_owned(),
                origin: Some(PositionSpec::absolute(64.0, 0.0, 128.0)),
                properties: BTreeMap::new(),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: vec![IoConnection {
                    output: "OnTrigger".to_owned(),
                    target: "beacon".to_owned(),
                    input: "TurnOn".to_owned(),
                    parameter: String::new(),
                    delay: 0.0,
                    refire_count: -1,
                }],
            },
        ])
        .expect("seed dynamic light + relay");
    let before_hash = canonical_map_hash(session.map());
    let undo_before = session.history().undo_len();

    let preview: DynamicLightConversionPreview =
        session.preview_dynamic_light_conversion(&[], true);
    assert_eq!(
        preview,
        preview_dynamic_light_conversion(session.map(), &[], true)
    );
    assert_eq!(preview.light_ids.len(), 1);
    assert_eq!(preview.affected_io_count, 1);
    assert_eq!(preview.affected_io_entity_ids.len(), 1);
    let preview_no_glow = session.preview_dynamic_light_conversion(&[], false);
    assert_eq!(
        preview_no_glow,
        preview_dynamic_light_conversion(session.map(), &[], false)
    );
    assert_eq!(preview_no_glow.light_ids.len(), 1);
    assert_eq!(preview_no_glow.affected_io_count, 0);
    assert!(preview_no_glow.affected_io_entity_ids.is_empty());
    assert_eq!(canonical_map_hash(session.map()), before_hash);

    session
        .apply(&[Command::ConvertDynamicLights {
            targets: Vec::new(),
            with_glow_sprite: true,
        }])
        .expect("convert dynamic lights");
    assert_eq!(session.history().undo_len(), undo_before + 1);
    assert!(
        session
            .map()
            .entities
            .iter()
            .all(|e| !e.classname.eq_ignore_ascii_case("light_dynamic"))
    );
    assert!(
        session
            .map()
            .entities
            .iter()
            .any(|e| e.classname.eq_ignore_ascii_case("light_spot"))
    );
    assert!(
        session
            .map()
            .entities
            .iter()
            .any(|e| e.classname.eq_ignore_ascii_case("env_sprite")
                && e.name.as_deref() == Some("beacon_glow"))
    );
    let relay = session
        .map()
        .entities
        .iter()
        .find(|e| e.name.as_deref() == Some("relay1"))
        .expect("relay1");
    assert!(
        relay
            .connections
            .iter()
            .any(|c| c.target == "beacon_glow" && c.input == "ShowSprite")
    );
    assert!(
        !session
            .run_checks()
            .findings
            .iter()
            .any(|f| f.code == "dynamic_light_64p")
    );

    session.undo().expect("undo conversion");
    assert_eq!(canonical_map_hash(session.map()), before_hash);
}

#[test]
fn reexports_available_from_omni_session() {
    let _choice = FgdChoice {
        value: "1".to_owned(),
        label: "Yes".to_owned(),
    };
    let _port = FgdIoPort {
        name: "Open".to_owned(),
        param_type: "void".to_owned(),
        description: "Open door".to_owned(),
    };
    let _schema = FgdClassSchema::default();
    assert!(is_non_edict_class("func_detail"));
    assert!(!is_non_edict_class("func_door"));
}
