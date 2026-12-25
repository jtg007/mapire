//! Paket 6.1a integration tests for `omni-session`:
//! clean starter invariants, live 3D voxel leak radar & areaportal seal, atomic 1-click fixes
//! (`OptimizeLightmaps64p` + `RenameEntityKey`), VPK `.phy` hull loading, BVH spawn-stuck, and
//! `2^N` Flag-Push spawn-chain deadlock detection.

use std::collections::BTreeMap;

use omni_session::{
    AssetStreamEvent, AssetStreamer, BlockSpec, Command, PositionSpec, Session, canonical_map_hash,
    global_asset_catalog,
};

fn finding_codes(session: &Session) -> Vec<String> {
    session
        .run_checks()
        .findings
        .into_iter()
        .map(|f| f.code)
        .collect()
}

fn box_block(min: [f64; 3], max: [f64; 3], material: &str) -> BlockSpec {
    BlockSpec::Bounds {
        min: PositionSpec::absolute(min[0], min[1], min[2]),
        max: PositionSpec::absolute(max[0], max[1], max[2]),
        material: Some(material.to_owned()),
    }
}

fn add_box_cmd(name: &str, min: [f64; 3], max: [f64; 3], material: &str) -> Command {
    Command::Block {
        name: Some(name.to_owned()),
        shape: box_block(min, max, material),
    }
}

#[test]
fn starter_map_passes_paket_61a_guardians_and_live_leak_radar() {
    let sess = Session::new_empires_starter().expect("empires starter session");
    let codes = finding_codes(&sess);
    for forbidden in [
        "voxel_void_leak",
        "face_exceeds_126_luxels",
        "spawn_stuck_in_geometry",
        "refinery_prop_io_missing",
    ] {
        assert!(
            !codes.contains(&forbidden.to_owned()),
            "starter unexpectedly reported `{forbidden}` (all findings: {codes:?})"
        );
    }
    let radar = sess.run_live_leak_radar();
    assert!(!radar.leaked, "starter leaked: {radar:?}");
    assert!(radar.sealing_solid_count >= 6);
}

#[test]
fn voxel_leak_gap_and_areaportal_leak_are_detected() {
    let mat = "CONCRETE/CONCRETEWALL001A";
    let mut sess = Session::new_from_commands(&[
        add_box_cmd("floor", [-16.0, -16.0, -16.0], [528.0, 528.0, 0.0], mat),
        add_box_cmd("ceil", [-16.0, -16.0, 256.0], [528.0, 528.0, 272.0], mat),
        add_box_cmd("west", [-16.0, 0.0, 0.0], [0.0, 512.0, 256.0], mat),
        add_box_cmd("east", [512.0, 0.0, 0.0], [528.0, 512.0, 256.0], mat),
        add_box_cmd("south", [-16.0, -16.0, 0.0], [528.0, 0.0, 256.0], mat),
        add_box_cmd("north", [-16.0, 512.0, 0.0], [528.0, 528.0, 256.0], mat),
        Command::Object {
            name: Some("interior_spawn".to_owned()),
            classname: "info_player_start".to_owned(),
            origin: Some(PositionSpec::absolute(256.0, 256.0, 16.0)),
            properties: BTreeMap::new(),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
    ])
    .expect("sealed room");

    assert!(!sess.run_live_leak_radar().leaked);
    assert!(!finding_codes(&sess).contains(&"voxel_void_leak".to_owned()));

    // Punch a 64x64 HU hole through the east wall to void.
    sess.apply(&[Command::StampOpening {
        targets: vec!["east".to_owned()],
        cutter_id: None,
        cutter_box: Some([[496.0, 224.0, 32.0], [544.0, 288.0, 96.0]]),
        delete_cutter: false,
        cap_material: None,
    }])
    .expect("stamp 64x64 doorway");

    let radar = sess.run_live_leak_radar();
    assert!(radar.leaked, "expected leak after 64x64 gap");
    assert!(
        radar.leak_path_hu.len() >= 2,
        "expected valid leak polyline, got {:?}",
        radar.leak_path_hu
    );
    assert!(
        radar.leak_path_hu.iter().flatten().all(|v| v.is_finite()),
        "leak polyline contained non-finite coordinate"
    );
    assert!(finding_codes(&sess).contains(&"voxel_void_leak".to_owned()));

    // Add a leaking func_areaportal inside a divider wall leaving a 64 HU bypass gap.
    sess.apply(&[
        add_box_cmd("div_l", [248.0, 0.0, 0.0], [264.0, 192.0, 256.0], mat),
        add_box_cmd("div_r", [248.0, 320.0, 0.0], [264.0, 512.0, 256.0], mat),
        Command::Object {
            name: Some("bad_portal".to_owned()),
            classname: "func_areaportal".to_owned(),
            origin: None,
            properties: BTreeMap::from([("StartOpen".to_owned(), "1".to_owned())]),
            blocks: vec![box_block(
                [248.0, 192.0, 0.0],
                [264.0, 256.0, 256.0],
                "TOOLS/TOOLSAREAPORTAL",
            )],
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
    ])
    .expect("add leaking areaportal");
    assert!(finding_codes(&sess).contains(&"areaportal_leak".to_owned()));
}

#[test]
fn one_click_autofix_fixes_stfu_and_126_luxels_in_single_undo() {
    let mut sess = Session::new_empires_starter().expect("empires starter");
    sess.apply(&[
        add_box_cmd(
            "huge_slab",
            [-2048.0, -2048.0, 32.0],
            [2048.0, 2048.0, 64.0],
            "CONCRETE/CONCRETEFLOOR001A",
        ),
        Command::Object {
            name: Some("bad_eng_brush".to_owned()),
            classname: "emp_eng_map_brush".to_owned(),
            origin: None,
            properties: BTreeMap::from([
                ("initialOwner".to_owned(), "1".to_owned()),
                ("solidOnSpawn".to_owned(), "1".to_owned()),
            ]),
            blocks: vec![box_block(
                [-128.0, -128.0, 80.0],
                [128.0, 128.0, 144.0],
                "CONCRETE/CONCRETEWALL001A",
            )],
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
    ])
    .expect("inject defects");

    let before_codes = finding_codes(&sess);
    assert!(before_codes.contains(&"eng_brush_solidonspawn_trap".to_owned()));
    assert!(before_codes.contains(&"face_exceeds_126_luxels".to_owned()));

    let hash_before = canonical_map_hash(sess.map());
    let undo_before = sess.history().undo_len();

    let summary = sess.apply_suggested_fixes(None).expect("apply auto-fixes");
    assert!(
        summary
            .applied_codes
            .contains(&"eng_brush_solidonspawn_trap".to_owned()),
        "applied: {:?}",
        summary.applied_codes
    );
    assert!(
        summary
            .applied_codes
            .contains(&"face_exceeds_126_luxels".to_owned()),
        "applied: {:?}",
        summary.applied_codes
    );
    assert_eq!(sess.history().undo_len(), undo_before + 1);

    let ent = sess
        .map()
        .entities
        .iter()
        .find(|e| e.name.as_deref() == Some("bad_eng_brush"))
        .expect("bad_eng_brush entity");
    assert_eq!(ent.properties.get("STFU").map(String::as_str), Some("1"));
    assert!(!ent.properties.contains_key("solidOnSpawn"));

    let after_codes = finding_codes(&sess);
    assert!(!after_codes.contains(&"eng_brush_solidonspawn_trap".to_owned()));
    assert!(!after_codes.contains(&"face_exceeds_126_luxels".to_owned()));

    sess.undo().expect("undo auto-fix batch");
    assert_eq!(canonical_map_hash(sess.map()), hash_before);
}

#[test]
fn real_vpk_phy_spawn_stuck_and_flag_push_deadlock_detection() {
    let mut sess = Session::new_empires_starter().expect("empires starter");
    let catalog = global_asset_catalog();
    let phy_model = [
        "models/common/props_foliage/lake/rocklarge_a.mdl",
        "models/props/czechhedgehog.mdl",
    ]
    .into_iter()
    .find_map(|m| catalog.load_model_phy(m).map(|phy| (m, phy)));

    if let Some((model_path, phy)) = phy_model {
        // Compute a point squarely inside the first decoded `.phy` hull to embed a spawn in it.
        let hull = &phy.hulls[0];
        let n = hull.vertices.len() as f64;
        let center = hull.vertices.iter().fold([0.0f64; 3], |acc, v| {
            [
                acc[0] + f64::from(v[0]) / n,
                acc[1] + f64::from(v[1]) / n,
                acc[2] + f64::from(v[2]) / n,
            ]
        });
        let prop_origin = [0.0, 0.0, 128.0];
        let spawn_origin = [
            prop_origin[0] + center[0],
            prop_origin[1] + center[1],
            prop_origin[2] + center[2] - 32.0,
        ];
        sess.apply(&[
            Command::Object {
                name: Some("phy_blocker".to_owned()),
                classname: "prop_static".to_owned(),
                origin: Some(PositionSpec::absolute(
                    prop_origin[0],
                    prop_origin[1],
                    prop_origin[2],
                )),
                properties: BTreeMap::from([
                    ("model".to_owned(), model_path.to_owned()),
                    ("solid".to_owned(), "6".to_owned()),
                    ("skin".to_owned(), "0".to_owned()),
                ]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            Command::Object {
                name: Some("stuck_spawn".to_owned()),
                classname: "emp_info_player_imp".to_owned(),
                origin: Some(PositionSpec::absolute(
                    spawn_origin[0],
                    spawn_origin[1],
                    spawn_origin[2],
                )),
                properties: BTreeMap::from([
                    ("pointNumber".to_owned(), "0".to_owned()),
                    ("spawnEnabled".to_owned(), "1".to_owned()),
                ]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .expect("place real VPK prop + embedded spawn");

        let collected = sess.collect_map_phy_hulls();
        assert!(
            collected.contains_key(model_path),
            "expected `{model_path}` in collected map phy hulls: {:?}",
            collected.keys().collect::<Vec<_>>()
        );
        let find_id = |name: &str| {
            sess.map()
                .entities
                .iter()
                .find(|e| e.name.as_deref() == Some(name))
                .map(|e| e.id.clone())
                .expect("named entity")
        };
        let (prop_id, spawn_id) = (find_id("phy_blocker"), find_id("stuck_spawn"));
        let report = sess.run_checks();
        let stuck = report
            .findings
            .iter()
            .find(|f| f.code == "spawn_stuck_in_geometry")
            .expect("expected spawn_stuck_in_geometry from real .phy hull");
        assert!(
            stuck.message_en.contains(&prop_id)
                && stuck.message_en.contains("[prop_phy]")
                && stuck.target_ids.contains(&spawn_id),
            "unexpected stuck finding: {stuck:?}"
        );
    } else {
        // Fallback when Empires VPKs are absent on CI: verify BVH catches wall-embedded spawn.
        sess.apply(&[
            add_box_cmd(
                "wall_blocker",
                [-64.0, -64.0, 0.0],
                [64.0, 64.0, 128.0],
                "CONCRETE/CONCRETEWALL001A",
            ),
            Command::Object {
                name: Some("stuck_spawn".to_owned()),
                classname: "emp_info_player_imp".to_owned(),
                origin: Some(PositionSpec::absolute(0.0, 0.0, 8.0)),
                properties: BTreeMap::from([
                    ("pointNumber".to_owned(), "0".to_owned()),
                    ("spawnEnabled".to_owned(), "1".to_owned()),
                ]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .expect("place wall + embedded spawn");
        assert!(finding_codes(&sess).contains(&"spawn_stuck_in_geometry".to_owned()));
    }

    // Build a 3-flag Flag-Push map where BE owns P1, P2 has no spawns, and NF owns P3:
    // state [P1=NF, P2=BE, P3=NF] leaves BE with 1 flag and 0 active spawns -> deadlock!
    let flag_cmd = |name: &str, num: &str, owner: &str, x: f64| Command::Object {
        name: Some(name.to_owned()),
        classname: "emp_cap_point".to_owned(),
        origin: Some(PositionSpec::absolute(x, 0.0, 64.0)),
        properties: BTreeMap::from([
            ("pointNumber".to_owned(), num.to_owned()),
            ("initialOwner".to_owned(), owner.to_owned()),
            ("canNFCap".to_owned(), "1".to_owned()),
            ("canImpCap".to_owned(), "1".to_owned()),
        ]),
        blocks: vec![box_block(
            [x - 64.0, -64.0, 0.0],
            [x + 64.0, 64.0, 128.0],
            "TOOLS/TOOLSTRIGGER",
        )],
        block_ids: Vec::new(),
        connections: Vec::new(),
    };
    let spawn_cmd = |name: &str, cls: &str, num: &str, x: f64| Command::Object {
        name: Some(name.to_owned()),
        classname: cls.to_owned(),
        origin: Some(PositionSpec::absolute(x, 256.0, 8.0)),
        properties: BTreeMap::from([
            ("pointNumber".to_owned(), num.to_owned()),
            ("spawnEnabled".to_owned(), "1".to_owned()),
        ]),
        blocks: Vec::new(),
        block_ids: Vec::new(),
        connections: Vec::new(),
    };

    let fp_sess = Session::new_from_commands(&[
        flag_cmd("cap_1", "1", "3", -1024.0),
        flag_cmd("cap_2", "2", "0", 0.0),
        flag_cmd("cap_3", "3", "2", 1024.0),
        spawn_cmd("be_p1_spawn", "emp_info_player_imp", "1", -1024.0),
        spawn_cmd("nf_p3_spawn", "emp_info_player_nf", "3", 1024.0),
    ])
    .expect("3-flag flag-push session");
    let fp_codes = finding_codes(&fp_sess);
    assert!(
        fp_codes.contains(&"spawn_chain_deadlock".to_owned()),
        "expected spawn_chain_deadlock, got: {fp_codes:?}"
    );
}

#[test]
fn non_blocking_checks_and_asset_streamer_warm_phy_cache() {
    let model_path = "models/omni_test/definitely_uncached_61a.mdl";
    let sess = Session::new_from_commands(&[Command::Object {
        name: Some("async_prop".to_owned()),
        classname: "prop_static".to_owned(),
        origin: Some(PositionSpec::absolute(0.0, 0.0, 64.0)),
        properties: BTreeMap::from([
            ("model".to_owned(), model_path.to_owned()),
            ("solid".to_owned(), "6".to_owned()),
        ]),
        blocks: Vec::new(),
        block_ids: Vec::new(),
        connections: Vec::new(),
    }])
    .expect("async phy session");

    let (_report, missing_before) = sess.run_checks_non_blocking();
    assert_eq!(missing_before, vec![model_path.to_owned()]);
    let (_cached_before, hulls_missing) = sess.collect_cached_map_phy_hulls();
    assert_eq!(hulls_missing, vec![model_path.to_owned()]);

    let mut streamer = AssetStreamer::new();
    assert!(streamer.request_model_phy(model_path));
    assert!(!streamer.request_model_phy(model_path));

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut ready = Vec::new();
    while std::time::Instant::now() < deadline && ready.is_empty() {
        for ev in streamer.drain_ready(8) {
            if let AssetStreamEvent::ModelPhyReady { model_path: p } = ev {
                ready.push(p);
            }
        }
        if ready.is_empty() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
    assert_eq!(ready, vec![model_path.to_owned()]);

    let (_report_after, missing_after) = sess.run_checks_non_blocking();
    assert!(
        missing_after.is_empty(),
        "expected empty missing after ModelPhyReady, got {missing_after:?}"
    );
    let (_cached_after, hulls_missing_after) = sess.collect_cached_map_phy_hulls();
    assert!(hulls_missing_after.is_empty());
}
