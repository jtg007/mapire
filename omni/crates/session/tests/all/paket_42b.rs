use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use omni_session::{
    BspEntityPatchSummary, Command, CompileDeltaKind, CompileDeltaRecord, CompileDeltaStatus,
    DescribeKind, EmpiresSimScenario, IoConnection, PlayRequest, PopulationPreset, PortalFile,
    PortalPolygon, PositionSpec, ResearchSimEvent, Session, VisgroupOpKind, geometry_compile_hash,
    is_baked_compile_entity, load_prt_file, parse_commands_json, parse_map_cordon_bounds,
    parse_prt_str, patch_bsp_entity_lump_bytes, patch_bsp_entity_lump_file,
};
use serde_json::json;

const BSP_LUMP_COUNT: usize = 64;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn make_temp_dir(label: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "omni_session_42b_{label}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Builds a minimal valid Source v20 BSP buffer with Lump 0 at the end of the file.
fn build_synthetic_bsp_v20(entity_lump_text: &str) -> Vec<u8> {
    let header_size = 8 + BSP_LUMP_COUNT * 16 + 4;
    let mut ent_bytes = entity_lump_text.as_bytes().to_vec();
    ent_bytes.push(0);

    let mut buf = vec![0u8; header_size];
    buf[0..4].copy_from_slice(b"VBSP");
    buf[4..8].copy_from_slice(&20i32.to_le_bytes());

    let lump0_offset = buf.len() as u32;
    let lump0_len = ent_bytes.len() as u32;
    let base = 8; // LUMP_ENTITIES = 0
    buf[base..base + 4].copy_from_slice(&lump0_offset.to_le_bytes());
    buf[base + 4..base + 8].copy_from_slice(&lump0_len.to_le_bytes());
    buf[base + 8..base + 12].copy_from_slice(&0i32.to_le_bytes());
    buf[base + 12..base + 16].copy_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&ent_bytes);
    buf
}

fn minimal_prt1() -> &'static str {
    "PRT1\n2\n1\n4 0 1 (0 0 0) (64 0 0) (64 0 128) (0 0 128)\n"
}

fn seed_room_and_logic(session: &mut Session) {
    session
        .apply(&[
            Command::Room {
                name: Some("r1".to_owned()),
                origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                size: [256.0, 256.0, 128.0],
                wall_thickness: 16.0,
                wall_material: None,
                floor_material: None,
                ceiling_material: None,
            },
            Command::Object {
                name: Some("relay1".to_owned()),
                classname: "logic_relay".to_owned(),
                origin: Some(PositionSpec::absolute(64.0, 64.0, 32.0)),
                properties: BTreeMap::from([
                    ("targetname".to_owned(), "relay_a".to_owned()),
                    ("StartDisabled".to_owned(), "0".to_owned()),
                ]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            Command::Object {
                name: Some("relay2".to_owned()),
                classname: "logic_relay".to_owned(),
                origin: Some(PositionSpec::absolute(128.0, 64.0, 32.0)),
                properties: BTreeMap::from([("targetname".to_owned(), "relay_b".to_owned())]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .expect("seed room and logic");
}

#[test]
fn compile_delta_lifecycle_persistence_and_sub_second_hotpatch() {
    let dir = make_temp_dir("delta");
    let proj_dir = dir.join("delta_test.mapire");
    let bsp_path = dir.join("delta_test.bsp");
    let deployed_bsp = dir.join("game_maps_delta_test.bsp");
    let prt_path = dir.join("delta_test.prt");

    let initial_bsp = build_synthetic_bsp_v20(
        "{\n\"classname\" \"worldspawn\"\n\"skyname\" \"sky_day01_01\"\n}\n",
    );
    fs::write(&bsp_path, &initial_bsp).expect("write initial bsp");
    fs::write(&deployed_bsp, &initial_bsp).expect("write deployed bsp");
    fs::write(&prt_path, minimal_prt1()).expect("write prt");

    let mut session = Session::new_in(&proj_dir).expect("create project");
    seed_room_and_logic(&mut session);
    session.save().expect("save baseline");

    assert_eq!(
        session.compile_delta_status().kind,
        CompileDeltaKind::NoCompiledBsp
    );
    assert!(session.hotpatch_bsp_entities().is_err());

    // Record initial compiled BSP + PRT.
    session.record_compiled_bsp(
        bsp_path.clone(),
        Some(deployed_bsp.clone()),
        Some(prt_path.clone()),
    );
    assert_eq!(
        session.compile_delta_status().kind,
        CompileDeltaKind::EntitiesOnlyHotpatchReady
    );
    assert_eq!(
        session.last_portals().map(|p| p.num_portals),
        Some(1),
        "record_compiled_bsp must auto-load .prt"
    );
    assert!(proj_dir.join(".local").join("compile_delta.json").is_file());

    // Edit non-baked point entity property + I/O connections -> still hotpatch-ready!
    let hash_before = geometry_compile_hash(session.map());
    session
        .apply(&[
            Command::Set {
                target: "relay1".to_owned(),
                properties: BTreeMap::from([("StartDisabled".to_owned(), "1".to_owned())]),
                remove: Vec::new(),
            },
            Command::SetConnections {
                target: "relay1".to_owned(),
                connections: vec![IoConnection {
                    output: "OnTrigger".to_owned(),
                    target: "relay_b".to_owned(),
                    input: "Trigger".to_owned(),
                    parameter: "go".to_owned(),
                    delay: 0.5,
                    refire_count: -1,
                }],
            },
        ])
        .expect("edit entity and connections");
    session.save().expect("save entity edits");

    assert_eq!(geometry_compile_hash(session.map()), hash_before);
    assert_eq!(
        session.compile_delta_status().kind,
        CompileDeltaKind::EntitiesOnlyHotpatchReady
    );

    // Reopen from disk to prove compile_delta.json persistence and .prt auto-reload.
    let gen_before_reopen = session.portal_gen();
    assert!(gen_before_reopen >= 1);
    drop(session);
    let mut reopened = Session::open(&proj_dir).expect("reopen project");
    assert_eq!(
        reopened.compile_delta_status().kind,
        CompileDeltaKind::EntitiesOnlyHotpatchReady
    );
    assert_eq!(
        reopened.last_portals().map(|p| p.num_portals),
        Some(1),
        "Session::open must reload .prt from compile_delta.prt_path"
    );
    let gen_after_open = reopened.portal_gen();
    assert!(gen_after_open >= 1);
    reopened.record_compiled_bsp(
        bsp_path.clone(),
        Some(deployed_bsp.clone()),
        Some(prt_path.clone()),
    );
    assert_eq!(reopened.portal_gen(), gen_after_open + 1);

    // `< 1 s` hotpatch via Session::play(hotpatch_entities: true).
    let start = Instant::now();
    let summary = reopened
        .play(&PlayRequest {
            hotpatch_entities: true,
            launch: false,
            ..PlayRequest::default()
        })
        .expect("hotpatch play");
    let elapsed = start.elapsed();
    assert!(summary.success && summary.hotpatched && !summary.leaked);
    assert!(summary.entities_patched >= 2);
    assert!(
        cfg!(ci) || (elapsed.as_secs_f64() < 1.0 && summary.hotpatch_ms < 1_000),
        "hotpatch must complete in < 1 s, took {elapsed:?}"
    );

    // Both bsp_path and deployed_bsp must contain updated KV + `\x1b` I/O connection.
    for path in [&bsp_path, &deployed_bsp] {
        let raw = fs::read(path).expect("read patched bsp");
        let text = String::from_utf8_lossy(&raw);
        assert!(
            text.contains("\"StartDisabled\" \"1\""),
            "missing updated KV in {path:?}"
        );
        assert!(
            text.contains("relay_b\x1bTrigger\x1bgo\x1b0.5\x1b-1"),
            "missing \\x1b I/O in {path:?}"
        );
    }

    // Move geometry block -> GeometryChangedFullCompile -> hotpatch refused cleanly.
    reopened
        .apply(&[Command::Move {
            target: "r1.north".to_owned(),
            delta: Some([0.0, 16.0, 0.0]),
            to: None,
            texture_lock: false,
        }])
        .expect("move block");
    assert_eq!(
        reopened.compile_delta_status().kind,
        CompileDeltaKind::GeometryChangedFullCompile
    );
    let err = reopened
        .play(&PlayRequest {
            hotpatch_entities: true,
            launch: false,
            ..PlayRequest::default()
        })
        .expect_err("hotpatch must fail after geometry edit");
    assert!(
        err.to_string().contains("geometry changed"),
        "unexpected error: {err}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(not(windows))]
#[test]
fn real_vbsp_compile_loads_portals_when_available_and_hotpatches() {
    let mut session = Session::new_empires_starter().expect("starter");
    let compile_res = session.play(&PlayRequest {
        vbsp_only: true,
        launch: false,
        auto_pak: false,
        ..PlayRequest::default()
    });
    let Ok(full) = compile_res else {
        eprintln!("skipping real VBSP 4.2b test (compiler unavailable)");
        return;
    };
    if !full.success || full.leaked || full.bsp_path.is_none() {
        eprintln!("skipping real VBSP 4.2b test: {full:?}");
        return;
    }

    let bsp_path = full.bsp_path.clone().expect("bsp path");
    assert_eq!(
        session.compile_delta_status().kind,
        CompileDeltaKind::EntitiesOnlyHotpatchReady
    );
    if let Some(prt) = &full.prt_path
        && prt.is_file()
    {
        assert!(
            session.last_portals().is_some(),
            "expected auto-loaded .prt"
        );
    }

    // Add a non-baked point entity and hotpatch in `< 1 s`.
    session
        .apply(&[Command::Object {
            name: Some("hp_relay".to_owned()),
            classname: "logic_relay".to_owned(),
            origin: Some(PositionSpec::absolute(0.0, 0.0, 64.0)),
            properties: BTreeMap::from([("targetname".to_owned(), "hp_test_relay".to_owned())]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .expect("add logic_relay");
    assert_eq!(
        session.compile_delta_status().kind,
        CompileDeltaKind::EntitiesOnlyHotpatchReady
    );

    let hp = session
        .play(&PlayRequest {
            hotpatch_entities: true,
            launch: false,
            ..PlayRequest::default()
        })
        .expect("hotpatch real bsp");
    assert!(hp.success && hp.hotpatched && (cfg!(ci) || hp.hotpatch_ms < 1_000));
    let patched_bytes = fs::read(&bsp_path).expect("read real bsp");
    let patched_text = String::from_utf8_lossy(&patched_bytes);
    assert!(patched_text.contains("hp_test_relay"));

    if let Some(parent) = bsp_path.parent() {
        let _ = fs::remove_dir_all(parent);
    }
}

#[test]
fn simulate_io_scenario_scales_with_population_presets() {
    let mut session = Session::new_in_memory();
    session
        .apply(&[
            Command::Object {
                name: Some("pc_listen".to_owned()),
                classname: "emp_logic_playercount_listener".to_owned(),
                origin: Some(PositionSpec::absolute(0.0, 0.0, 32.0)),
                properties: BTreeMap::from([
                    ("targetname".to_owned(), "pc_listener".to_owned()),
                    ("TeamNum".to_owned(), "0".to_owned()),
                ]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: vec![IoConnection {
                    output: "OutValue".to_owned(),
                    target: "out_relay".to_owned(),
                    input: "Trigger".to_owned(),
                    parameter: String::new(),
                    delay: 0.0,
                    refire_count: -1,
                }],
            },
            Command::Object {
                name: Some("out_relay".to_owned()),
                classname: "logic_relay".to_owned(),
                origin: Some(PositionSpec::absolute(64.0, 0.0, 32.0)),
                properties: BTreeMap::from([("targetname".to_owned(), "out_relay".to_owned())]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .expect("seed playercount listener");

    for (preset, expected) in [
        (PopulationPreset::Seeder14, "14"),
        (PopulationPreset::Mid32, "32"),
        (PopulationPreset::Full64, "64"),
    ] {
        let res = session.simulate_io_with_scenario(None, None, preset.to_scenario(), 5.0);
        assert!(
            res.trace
                .iter()
                .any(|ev| ev.output == "OutValue" && ev.parameter == expected),
            "preset {preset:?} missing OutValue={expected}: {:?}",
            res.trace
        );
    }
}

#[test]
fn describe_and_roundtrip_paket_42b_commands_and_cordon_helpers() {
    let all = Session::describe(DescribeKind::Command, "all").expect("describe all");
    for name in ["set_connections", "visgroup_op", "set_cordon"] {
        assert!(all.topics.iter().any(|t| t == name), "missing `{name}`");
        let doc = Session::describe(DescribeKind::Command, name).expect("describe cmd");
        let ex = doc.example.expect("command example");
        let _: Command = serde_json::from_value(ex)
            .unwrap_or_else(|e| panic!("invalid example for `{name}`: {e}"));
    }

    // A slightly wrong name leads to the real command.
    for name in ["set_connections", "visgroup_op", "set_cordon"] {
        let typo = &name[..name.len() - 1];
        let msg = parse_commands_json(&json!([{"cmd": typo}]))
            .expect_err("misspelled command must fail")
            .to_string();
        assert!(msg.contains(name), "no hint to `{name}`: {msg}");
    }

    let mut session = Session::new_in_memory();
    seed_room_and_logic(&mut session);
    assert!(!session.is_cordon_active());
    assert!(session.cordon_bounds().is_none());

    session
        .apply(&[
            Command::SetConnections {
                target: "relay1".to_owned(),
                connections: vec![IoConnection {
                    output: "OnTrigger".to_owned(),
                    target: "relay_b".to_owned(),
                    input: "Trigger".to_owned(),
                    parameter: String::new(),
                    delay: 0.25,
                    refire_count: -1,
                }],
            },
            Command::VisgroupOp {
                op: VisgroupOpKind::Create {
                    name: "Logic".to_owned(),
                    color: Some([32, 192, 96]),
                },
            },
            Command::SetCordon {
                active: true,
                min: Some([-256.0, -256.0, -64.0]),
                max: Some([256.0, 256.0, 256.0]),
            },
        ])
        .expect("apply 4.2b commands");

    assert!(session.is_cordon_active());
    let bounds = session.cordon_bounds().expect("cordon bounds");
    assert_eq!(bounds.min.to_array(), [-256.0, -256.0, -64.0]);
    assert_eq!(bounds.max.to_array(), [256.0, 256.0, 256.0]);
    assert_eq!(session.map().visgroups.len(), 1);

    // Disable cordon -> bounds still exist, active flag MUST be false.
    session
        .apply(&[Command::SetCordon {
            active: false,
            min: Some([-256.0, -256.0, -64.0]),
            max: Some([256.0, 256.0, 256.0]),
        }])
        .expect("disable cordon");
    assert!(!session.is_cordon_active());
    assert!(session.cordon_bounds().is_some());
}

#[test]
fn reexports_and_portal_file_loading_work() {
    let _rec_type: Option<CompileDeltaRecord> = None;
    let _status_type: Option<CompileDeltaStatus> = None;
    let _patch_type: Option<BspEntityPatchSummary> = None;
    let _poly_type: Option<PortalPolygon> = None;
    let _scenario = EmpiresSimScenario::for_population(32);
    let _research = ResearchSimEvent::new(1.0, 2, "completed", "Heavy Tanks");
    let _ = is_baked_compile_entity("prop_static");
    let _ = parse_map_cordon_bounds;
    let _ = patch_bsp_entity_lump_bytes;
    let _ = patch_bsp_entity_lump_file;
    let _ = load_prt_file;

    let parsed: PortalFile = parse_prt_str(minimal_prt1()).expect("parse PRT1");
    assert_eq!(parsed.num_portals, 1);

    let dir = make_temp_dir("prt");
    let prt_file = dir.join("test.prt");
    fs::write(&prt_file, minimal_prt1()).expect("write prt");
    let mut session = Session::new_in_memory();
    assert_eq!(
        session.load_portals_from_file(&prt_file).expect("load prt"),
        1
    );
    assert_eq!(session.last_portals().map(|p| p.num_leafs), Some(2));
    session.set_last_portals(None);
    assert!(session.last_portals().is_none());
    let _ = fs::remove_dir_all(&dir);
}
