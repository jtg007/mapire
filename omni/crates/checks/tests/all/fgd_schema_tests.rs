use std::collections::BTreeSet;

use omni_checks::{
    CheckCategory, CheckConfig, CheckContext, FgdClassSchema, Severity, run_all_checks_with_context,
};
use omni_map::{AssetKind, Block, Entity, IoConnection, Map, MissingAsset};

fn set(items: &[&str]) -> BTreeSet<String> {
    items.iter().map(|s| s.to_ascii_lowercase()).collect()
}

fn conn(output: &str, target: &str, input: &str) -> IoConnection {
    IoConnection {
        output: output.to_owned(),
        target: target.to_owned(),
        input: input.to_owned(),
        parameter: String::new(),
        delay: 0.0,
        refire_count: -1,
    }
}

fn sample_ctx() -> CheckContext {
    let mut ctx = CheckContext::default();
    ctx.fgd_schemas.insert(
        "worldspawn".to_owned(),
        FgdClassSchema {
            is_solid: true,
            properties: set(&["world_title"]),
            inputs: BTreeSet::new(),
            outputs: BTreeSet::new(),
        },
    );
    ctx.fgd_schemas.insert(
        "emp_cap_point".to_owned(),
        FgdClassSchema {
            is_solid: false,
            properties: set(&["cap_name", "team"]),
            inputs: set(&["InputNFEnable", "InputImpEnable"]),
            outputs: set(&["OnNFCap", "OnImpCap"]),
        },
    );
    ctx.fgd_schemas.insert(
        "func_door".to_owned(),
        FgdClassSchema {
            is_solid: true,
            properties: set(&["speed", "movedir"]),
            inputs: set(&["Open", "Close"]),
            outputs: set(&["OnOpen", "OnFullyClosed"]),
        },
    );
    ctx.fgd_schemas.insert(
        "logic_relay".to_owned(),
        FgdClassSchema {
            is_solid: false,
            properties: set(&["startdisabled"]),
            inputs: set(&["Trigger", "Enable", "Disable"]),
            outputs: set(&["OnTrigger"]),
        },
    );
    ctx.fgd_schemas
        .insert("info_empty_schema".to_owned(), FgdClassSchema::default());
    ctx
}

#[test]
fn dynamic_light_64p_fires_even_without_fgd_schemas() {
    let mut map = Map::new();
    map.entities
        .push(Entity::point("dl_1", "light_dynamic").with_property("origin", "0 0 64"));
    map.entities
        .push(Entity::point("dl_2", "LIGHT_DYNAMIC").with_property("origin", "64 0 64"));
    map.entities
        .push(Entity::point("spot_ok", "light_spot").with_property("origin", "128 0 64"));

    let report =
        run_all_checks_with_context(&map, &CheckConfig::default(), &CheckContext::default());
    let f = report
        .findings
        .iter()
        .find(|f| f.code == "dynamic_light_64p")
        .expect("expected dynamic_light_64p finding");
    assert_eq!(f.category, CheckCategory::EdictsAndVehicles);
    assert_eq!(f.severity, Severity::Warning);
    assert_eq!(f.fix, None);
    assert_eq!(f.target_ids, vec!["dl_1".to_owned(), "dl_2".to_owned()]);
    assert!(f.message_en.contains("light_spot") && f.message_en.contains("env_sprite"));
    assert!(f.message_de.contains("light_spot") && f.message_de.contains("env_sprite"));
    assert!(
        !report
            .findings
            .iter()
            .any(|f| f.code == "multiplayer_light_dynamic")
    );
    assert!(
        !report
            .findings
            .iter()
            .any(|f| f.code.starts_with("fgd_unknown_"))
    );
}

#[test]
fn valid_entities_keys_and_io_produce_zero_fgd_findings() {
    let mut map = Map::new();
    map.world_properties
        .insert("skyname".to_owned(), "sky_day01_01".to_owned());
    map.world_properties
        .insert("detailvbsp".to_owned(), "detail.vbsp".to_owned());
    map.world_properties
        .insert("maxpropscreenwidth".to_owned(), "-1".to_owned());
    map.world_properties
        .insert("comment".to_owned(), "ok".to_owned());
    map.world_properties
        .insert("world_title".to_owned(), "Test".to_owned());

    let mut cap = Entity::point("cap_1", "emp_cap_point")
        .with_property("targetname", "cp_mid")
        .with_property("origin", "0 0 16")
        .with_property("hammerid", "101")
        .with_property("vscripts", "cap.nut")
        .with_property("disableselfshadowing", "1")
        .with_property("editor_color", "255 128 0")
        .with_property("cap_name", "Mid");
    cap.connections.push(conn("OnNFCap", "relay_1", "Trigger"));
    cap.connections
        .push(conn("OnUser1", "cp_mid", "InputNFEnable"));
    cap.connections.push(conn("OnKilled", "cp_mid", "Kill"));
    cap.connections
        .push(conn("OnNFCap", "!activator", "FakeInput"));
    cap.connections
        .push(conn("OnNFCap", "door_*", "FakeWildcardInput"));
    cap.connections.push(conn("OnNFCap", "", "IgnoredEmpty"));
    cap.connections.push(conn("OnNFCap", "cp_mid", "AddOutput"));
    cap.connections.push(conn("OnNFCap", "cp_mid", "FireUser2"));
    cap.connections.push(conn("OnNFCap", "cp_mid", "SetParent"));
    cap.connections
        .push(conn("OnNFCap", "cp_mid", "RunScriptCode"));
    cap.connections.push(conn("OnNFCap", "cp_mid", "SetTeam"));
    map.entities.push(cap);

    let door_block = Block::from_aabb(
        "door_blk",
        glam::DVec3::new(0.0, 0.0, 0.0),
        glam::DVec3::new(64.0, 16.0, 96.0),
        "DEV/DEV_MEASUREWALL01A",
    )
    .unwrap();
    map.entities.push(
        Entity::brush("door_1", "func_door", vec![door_block])
            .with_property("targetname", "door_west")
            .with_property("_minlight", "0.25")
            .with_property("speed", "120"),
    );

    let mut relay = Entity::point("relay_1", "logic_relay")
        .with_property("targetname", "relay_1")
        .with_property("startdisabled", "0");
    relay
        .connections
        .push(conn("OnTrigger", "door_west", "Open"));
    relay
        .connections
        .push(conn("OnTrigger", "relay_1", "Enable"));
    map.entities.push(relay);

    let mut empty = Entity::point("empty_1", "info_empty_schema")
        .with_property("targetname", "empty_1")
        .with_property("anything_goes", "1");
    empty
        .connections
        .push(conn("OnAnything", "cp_mid", "InputImpEnable"));
    map.entities.push(empty);

    let report = run_all_checks_with_context(&map, &CheckConfig::default(), &sample_ctx());
    let fgd_codes: Vec<&str> = report
        .findings
        .iter()
        .filter(|f| f.code.starts_with("fgd_unknown_") || f.code == "dynamic_light_64p")
        .map(|f| f.code.as_str())
        .collect();
    assert!(
        fgd_codes.is_empty(),
        "unexpected findings: {fgd_codes:?} ({:#?})",
        report.findings
    );
}

#[test]
fn flags_unknown_keys_including_worldspawn_and_point_minlight_with_sample_cap() {
    let mut map = Map::new();
    map.world_properties
        .insert("bogus_world_key".to_owned(), "1".to_owned());

    map.entities.push(
        Entity::point("cap_bad", "emp_cap_point")
            .with_property("_omni_63b_tag", "skybox_3d_ring")
            .with_property("_minlight", "0.1")
            .with_property("bad_a", "1")
            .with_property("bad_b", "2")
            .with_property("bad_c", "3")
            .with_property("bad_d", "4"),
    );

    let report = run_all_checks_with_context(&map, &CheckConfig::default(), &sample_ctx());
    let f = report
        .findings
        .iter()
        .find(|f| f.code == "fgd_unknown_key")
        .expect("expected fgd_unknown_key finding");
    assert_eq!(f.category, CheckCategory::EmpiresRules);
    assert_eq!(f.severity, Severity::Warning);
    assert_eq!(f.fix, None);
    assert_eq!(
        f.target_ids,
        vec!["worldspawn".to_owned(), "cap_bad".to_owned()]
    );
    assert!(f.message_en.contains("worldspawn.bogus_world_key"));
    assert!(f.message_en.contains("emp_cap_point._minlight"));
    assert!(f.message_en.contains("6 unknown FGD key(s)"));
    assert!(
        !f.message_en.contains("bad_d"),
        "samples should cap at 4: {}",
        f.message_en
    );
    assert!(f.message_de.contains("worldspawn.bogus_world_key"));
}

#[test]
fn flags_unknown_input_on_emp_cap_point_and_unknown_output() {
    let mut map = Map::new();
    map.entities
        .push(Entity::point("cap_1", "emp_cap_point").with_property("targetname", "cp_alpha"));

    // Shared targetname where one target lacks a schema: must stay conservative.
    map.entities.push(
        Entity::point("cap_shared", "emp_cap_point").with_property("targetname", "mixed_tgt"),
    );
    map.entities.push(
        Entity::point("unknown_shared", "custom_unregistered_ent")
            .with_property("targetname", "mixed_tgt"),
    );

    // Shared targetname where all targets have schemas and one accepts Open.
    map.entities
        .push(Entity::point("cap_pair", "emp_cap_point").with_property("targetname", "dual_tgt"));
    map.entities
        .push(Entity::point("door_pair", "func_door").with_property("targetname", "dual_tgt"));

    let mut relay = Entity::point("relay_src", "logic_relay");
    relay
        .connections
        .push(conn("OnTrigger", "CP_ALPHA", "Enable"));
    relay
        .connections
        .push(conn("OnTrigger", "cp_alpha", "Disable"));
    relay
        .connections
        .push(conn("OnTrigger", "mixed_tgt", "Enable"));
    relay
        .connections
        .push(conn("OnTrigger", "dual_tgt", "Open"));
    relay
        .connections
        .push(conn("OnFakeEvent", "cp_alpha", "InputNFEnable"));
    map.entities.push(relay);

    let report = run_all_checks_with_context(&map, &CheckConfig::default(), &sample_ctx());
    let in_f = report
        .findings
        .iter()
        .find(|f| f.code == "fgd_unknown_input")
        .expect("expected fgd_unknown_input finding");
    assert_eq!(in_f.category, CheckCategory::EmpiresRules);
    assert_eq!(in_f.severity, Severity::Warning);
    assert_eq!(in_f.fix, None);
    assert_eq!(in_f.target_ids, vec!["relay_src".to_owned()]);
    assert!(
        in_f.message_en.contains("2 I/O connection(s)"),
        "{}",
        in_f.message_en
    );
    assert!(in_f.message_en.contains("CP_ALPHA:Enable (emp_cap_point)"));
    assert!(in_f.message_en.contains("cp_alpha:Disable (emp_cap_point)"));
    assert!(!in_f.message_en.contains("mixed_tgt"));
    assert!(!in_f.message_en.contains("dual_tgt"));

    let out_f = report
        .findings
        .iter()
        .find(|f| f.code == "fgd_unknown_output")
        .expect("expected fgd_unknown_output finding");
    assert_eq!(out_f.category, CheckCategory::EmpiresRules);
    assert_eq!(out_f.severity, Severity::Warning);
    assert_eq!(out_f.fix, None);
    assert_eq!(out_f.target_ids, vec!["relay_src".to_owned()]);
    assert!(out_f.message_en.contains("logic_relay.OnFakeEvent"));
    assert!(out_f.message_de.contains("logic_relay.OnFakeEvent"));
}

#[test]
fn fog_inputs_the_fgd_forgot_are_known() {
    let mut ctx = sample_ctx();
    let mut fog = ctx.fgd_schemas["emp_cap_point"].clone();
    fog.inputs = ["setenddist".to_owned()].into_iter().collect();
    ctx.fgd_schemas.insert("env_fog_controller".to_owned(), fog);

    let mut map = Map::sealed_test_room().unwrap();
    map.entities
        .push(Entity::point("fog", "env_fog_controller").with_property("targetname", "fog"));
    let mut relay = Entity::point("relay", "logic_relay");
    relay
        .connections
        .push(conn("OnTrigger", "fog", "SetMaxDensity"));
    relay
        .connections
        .push(conn("OnTrigger", "fog", "SetNonsense"));
    map.entities.push(relay);

    let report = run_all_checks_with_context(&map, &CheckConfig::default(), &ctx);
    let finding = report
        .findings
        .iter()
        .find(|f| f.code == "fgd_unknown_input")
        .expect("the invented input is still reported");
    assert!(finding.message_en.contains("SetNonsense"));
    assert!(!finding.message_en.contains("SetMaxDensity"));
}

#[test]
fn unknown_classes_and_missing_files_are_named() {
    let mut map = Map::new();
    map.entities.push(Entity::point("e-1", "func_tracktrai"));
    map.entities.push(Entity::point("e-2", "logic_relay"));
    let mut ctx = sample_ctx();
    let codes = |ctx: &CheckContext| -> Vec<String> {
        run_all_checks_with_context(&map, &CheckConfig::default(), ctx)
            .findings
            .into_iter()
            .map(|f| f.code)
            .collect()
    };
    let unknown = "unknown_entity_class".to_owned();
    assert!(!codes(&ctx).contains(&unknown), "the class list is a part");
    ctx.knows_all_classes = true;
    ctx.missing_assets.push(MissingAsset {
        kind: AssetKind::Model,
        name: "models/nothing.mdl".to_owned(),
        used_by: vec!["e-2".to_owned()],
    });
    let found = codes(&ctx);
    assert!(found.contains(&unknown), "{found:?}");
    assert!(found.contains(&"missing_model".to_owned()), "{found:?}");
}
