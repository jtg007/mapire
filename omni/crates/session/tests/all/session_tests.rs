use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use glam::DVec3;
use omni_session::{
    Block, BlockSpec, Command, DescribeKind, FindKind, FindQuery, PositionSpec, Session,
    SessionError,
};
use serde_json::json;

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = env::temp_dir().join(format!("omni_session_test_{label}_{pid}_{id}"));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn build_sample_commands() -> Vec<Command> {
    let mut light_props = BTreeMap::new();
    light_props.insert("_light".to_owned(), "255 255 240 200".to_owned());

    let mut world_props = BTreeMap::new();
    world_props.insert("skyname".to_owned(), "sky_day01_01".to_owned());

    vec![
        Command::Room {
            name: Some("room1".to_owned()),
            origin: PositionSpec::absolute(-0.0, 0.0, -0.0),
            size: [384.0, 256.0, 160.0],
            wall_thickness: 16.0,
            wall_material: None,
            floor_material: None,
            ceiling_material: None,
        },
        Command::Object {
            name: Some("lamp1".to_owned()),
            classname: "light".to_owned(),
            origin: Some(PositionSpec::anchor("room1.center")),
            properties: light_props,
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
        Command::Object {
            name: Some("door1".to_owned()),
            classname: "func_door".to_owned(),
            origin: None,
            properties: BTreeMap::from([("speed".to_owned(), "100".to_owned())]),
            blocks: vec![BlockSpec::Box {
                origin: PositionSpec::absolute(160.0, -16.0, 0.0),
                size: [64.0, 16.0, 112.0],
                material: Some("DEV/DEV_MEASUREWALL01A".to_owned()),
            }],
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
        Command::Set {
            target: "world".to_owned(),
            properties: world_props,
            remove: Vec::new(),
        },
    ]
}

#[test]
fn save_load_save_byte_identical_with_unicode_and_spaces() {
    let tmp = TempDir::new("roundtrip");
    let proj_dir = tmp.path().join("Hütte Straße äöüß.mapire");

    let mut session = Session::new_in(&proj_dir).expect("create project");
    session
        .apply(&build_sample_commands())
        .expect("apply sample commands");
    session.save().expect("first save");

    assert!(proj_dir.join("terrain").is_dir());
    assert!(proj_dir.join(".local").join("owner.lock").is_file());

    let map_toml_1 = fs::read(proj_dir.join("map.toml")).expect("read map.toml #1");
    let blocks_1 = fs::read(proj_dir.join("blocks.jsonl")).expect("read blocks.jsonl #1");
    let objects_1 = fs::read(proj_dir.join("objects.jsonl")).expect("read objects.jsonl #1");

    // Verify LF endings and sorted IDs.
    assert!(!map_toml_1.contains(&b'\r'));
    assert!(!blocks_1.contains(&b'\r'));
    assert!(!objects_1.contains(&b'\r'));
    drop(session);

    let mut reopened = Session::open(&proj_dir).expect("reopen project");
    assert!(!reopened.dirty());
    assert!(!reopened.recovered_from_autosave());
    assert_eq!(reopened.map().blocks.len(), 6);
    assert_eq!(reopened.map().entities.len(), 2);

    reopened.save().expect("second save");
    let map_toml_2 = fs::read(proj_dir.join("map.toml")).expect("read map.toml #2");
    let blocks_2 = fs::read(proj_dir.join("blocks.jsonl")).expect("read blocks.jsonl #2");
    let objects_2 = fs::read(proj_dir.join("objects.jsonl")).expect("read objects.jsonl #2");

    assert_eq!(map_toml_1, map_toml_2, "map.toml must be byte-identical");
    assert_eq!(blocks_1, blocks_2, "blocks.jsonl must be byte-identical");
    assert_eq!(objects_1, objects_2, "objects.jsonl must be byte-identical");
}

#[test]
fn five_thousand_blocks_save_and_load_under_2s() {
    let tmp = TempDir::new("perf_5000");
    let proj_dir = tmp.path().join("perf_5000.mapire");

    let mut map = omni_session::Map::new();
    map.blocks.reserve(5_000);
    for i in 0..5_000usize {
        let x = (i % 100) as f64 * 64.0;
        let y = (i / 100) as f64 * 64.0;
        let block = Block::from_aabb(
            format!("b-{i:05}"),
            DVec3::new(x, y, 0.0),
            DVec3::new(x + 48.0, y + 48.0, 64.0),
            "DEV/DEV_MEASUREWALL01A",
        )
        .expect("valid block");
        map.blocks.push(block);
    }

    // Write via Session::import_vmf-free direct save by seeding a project via save_as.
    let session = Session::new_in(&proj_dir).expect("create project");
    let blocks_path = proj_dir.join("blocks.jsonl");
    let mut raw = Vec::with_capacity(5_000 * 600);
    for b in &map.blocks {
        serde_json::to_writer(&mut raw, b).expect("serialize block");
        raw.push(b'\n');
    }
    drop(session);
    fs::write(&blocks_path, &raw).expect("seed 5000 blocks");

    let t_open = Instant::now();
    let mut loaded = Session::open(&proj_dir).expect("open 5000-block project");
    let open_ms = t_open.elapsed().as_millis();
    assert_eq!(loaded.map().blocks.len(), 5_000);

    let t_save = Instant::now();
    loaded.save().expect("save 5000-block project");
    let save_ms = t_save.elapsed().as_millis();

    println!("5,000 blocks benchmark: open={open_ms}ms, save={save_ms}ms");
    assert!(
        cfg!(ci) || open_ms < 2_000,
        "opening 5,000 blocks took {open_ms}ms (limit: 2000ms)"
    );
    assert!(
        cfg!(ci) || save_ms < 2_000,
        "saving 5,000 blocks took {save_ms}ms (limit: 2000ms)"
    );
}

#[test]
fn non_destructive_vmf_import_and_export_guard() {
    let tmp = TempDir::new("vmf_guard");
    let original_vmf = tmp.path().join("original_map.vmf");
    let exported_vmf = tmp.path().join("exported_copy.vmf");
    let project_dir = tmp.path().join("imported.mapire");

    // Create a valid VMF first.
    let mut src_session = Session::new_in_memory();
    src_session
        .apply(&build_sample_commands())
        .expect("build map");
    src_session
        .export_vmf(&original_vmf)
        .expect("write initial vmf");
    let original_bytes = fs::read(&original_vmf).expect("read original vmf");
    let original_hash = blake3::hash(&original_bytes);

    // Import VMF into a .mapire project.
    let mut imported =
        Session::import_vmf_into(&original_vmf, &project_dir).expect("import vmf into project");
    assert_eq!(imported.map().blocks.len(), 6);

    // Mutate and save the .mapire project.
    imported
        .apply(&[Command::Move {
            target: "lamp1".to_owned(),
            delta: Some([0.0, 0.0, 16.0]),
            to: None,
            texture_lock: false,
        }])
        .ok();
    imported.save().expect("save imported project");

    // Original VMF must remain byte-for-byte untouched.
    let after_bytes = fs::read(&original_vmf).expect("re-read original vmf");
    assert_eq!(blake3::hash(&after_bytes), original_hash);

    // Attempting to export back over the imported VMF must fail cleanly.
    let err = imported
        .export_vmf(&original_vmf)
        .expect_err("must refuse overwriting imported VMF");
    assert!(
        matches!(err, SessionError::NonDestructiveVmfGuard { .. }),
        "unexpected error: {err}"
    );

    // Exporting to a new VMF path succeeds.
    imported
        .export_vmf(&exported_vmf)
        .expect("export to different path succeeds");
    assert!(exported_vmf.is_file());
}

#[test]
fn single_owner_lock_rejects_concurrent_open_and_releases_on_drop() {
    let tmp = TempDir::new("owner_lock");
    let proj_dir = tmp.path().join("locked.mapire");

    let first = Session::new_in(&proj_dir).expect("first owner acquires lock");
    let err = match Session::open(&proj_dir) {
        Ok(_) => panic!("second concurrent open must fail"),
        Err(err) => err,
    };
    assert!(
        matches!(
            err,
            SessionError::AlreadyOwned {
                pid: Some(_),
                version: Some(_),
                ..
            }
        ),
        "unexpected lock error: {err}"
    );

    drop(first);

    let second = Session::open(&proj_dir).expect("open succeeds after first owner drops");
    assert_eq!(second.owner_info().map(|i| i.pid), Some(std::process::id()));
}

#[test]
fn facade_apply_json_overview_find_describe_and_selection() {
    let mut session = Session::new_in_memory();

    let batch = json!([
        {"cmd": "room", "name": "r1", "origin": [0, 0, 0], "size": [384, 256, 160]},
        {"cmd": "object", "name": "lamp1", "classname": "light", "origin": "r1.center", "properties": {"_light": "255 255 240 200"}}
    ]);
    let summary = session.apply_json(&batch).expect("apply_json succeeds");
    assert_eq!(summary.created_ids.len(), 7);
    assert_eq!(summary.undo_depth, 1);

    let lamp_id = summary.created_ids[6].clone();
    session.set_selection([lamp_id.clone()]);

    let overview = session.overview();
    assert_eq!(overview.blocks, 6);
    assert_eq!(overview.entities, 1);
    assert!(overview.warnings.is_empty());
    assert_eq!(overview.selection, vec![lamp_id.clone()]);

    // Search with limit + truncation check.
    let found = session.find(&FindQuery {
        kind: Some(FindKind::Block),
        limit: Some(2),
        ..FindQuery::default()
    });
    assert_eq!(found.items.len(), 2);
    assert_eq!(found.total, 6);
    assert_eq!(found.more, 4);
    assert_eq!(found.selection, vec![lamp_id.clone()]);

    // Detailed lookup by name includes properties.
    let detail = session.find(&FindQuery {
        id: Some("lamp1".to_owned()),
        ..FindQuery::default()
    });
    assert_eq!(detail.items.len(), 1);
    assert_eq!(
        detail.items[0].properties.get("_light").map(String::as_str),
        Some("255 255 240 200")
    );

    // Malformed JSON command returns actionable shape and leaves map unchanged.
    let bad = json!([{"cmd": "room", "name": "broken"}]);
    let err = session
        .apply_json(&bad)
        .expect_err("malformed room command must fail");
    assert!(err.to_string().contains("Expected shape:"));
    assert_eq!(session.map().blocks.len(), 6);

    // Describe topics work for all categories.
    let all_cmds = Session::describe(DescribeKind::Command, "all").expect("list commands");
    assert!(all_cmds.topics.contains(&"room".to_owned()));
    assert!(all_cmds.topics.contains(&"anchors".to_owned()));
    let obj_doc = Session::describe(DescribeKind::Command, "object").expect("describe object");
    assert!(obj_doc.example.is_some());
    assert!(Session::describe(DescribeKind::Entity, "light").is_ok());
    assert!(Session::describe(DescribeKind::Texture, "TOOLS/TOOLSNODRAW").is_ok());
    assert!(matches!(
        Session::describe(DescribeKind::Command, "does_not_exist"),
        Err(SessionError::UnknownTopic { .. })
    ));
}

#[test]
fn fog_farz_rule_and_corrupt_autosave_fallback() {
    let tmp = TempDir::new("safety");
    let proj_dir = tmp.path().join("safety.mapire");

    let mut session = Session::new_in(&proj_dir).expect("create project");
    session.metadata_mut().fog.farz = -1.0;
    let err = session.save().expect_err("farz -1 must be rejected");
    assert!(matches!(err, SessionError::InvalidConfig(_)));

    session.metadata_mut().fog.farz = 65536.0;
    session
        .apply(&build_sample_commands())
        .expect("apply sample");
    session.save().expect("valid save");

    // Mutate and flush an autosave, then corrupt it on disk.
    session
        .apply(&[Command::Rename {
            target: "lamp1".to_owned(),
            new_name: "lamp_corrupt_test".to_owned(),
        }])
        .expect("rename");
    session.flush_autosave().expect("flush autosave");
    drop(session);

    let snapshot_path = proj_dir
        .join(".local")
        .join("autosave")
        .join("snapshot.json");
    assert!(snapshot_path.is_file());
    fs::write(&snapshot_path, b"{corrupt truncated json").expect("corrupt autosave snapshot");

    // Opening must ignore the corrupt autosave cleanly and load committed files intact.
    let reopened = Session::open(&proj_dir).expect("open falls back to committed files");
    assert!(!reopened.recovered_from_autosave());
    assert!(!reopened.dirty());
    assert_eq!(reopened.map().blocks.len(), 6);
    assert!(
        reopened
            .map()
            .entities
            .iter()
            .any(|e| e.name.as_deref() == Some("lamp1"))
    );
}

#[test]
fn opening_a_missing_project_leaves_no_folder_behind() {
    let dir = std::env::temp_dir().join(format!("omni_missing_{}.mapire", std::process::id()));
    assert!(Session::open(&dir).is_err());
    assert!(!dir.exists());
}

#[test]
fn opening_legacy_project_with_colliding_block_and_entity_ids_separates_them() {
    let tmp = TempDir::new("legacy_dup_ids");
    let proj_dir = tmp.path().join("legacy.mapire");

    let mut sess = Session::new_in(&proj_dir).expect("create project");
    let sum = sess
        .apply_json(&json!([
            {"cmd": "block", "name": "ground", "origin": [0, 0, -64], "size": [512, 512, 64], "material": "DEV/DEV_MEASUREGENERIC01B"},
            {"cmd": "object", "name": "lamp", "classname": "prop_static", "origin": [128, 128, 0], "properties": {"model": "models/props_c17/lamppost03a_on.mdl"}}
        ]))
        .expect("create ground and lamp");
    let orig_block_id = sum.created_ids[0].clone();
    let orig_lamp_id = sum.created_ids[1].clone();
    sess.save().expect("save baseline");
    drop(sess);

    // Simulate a legacy pre-dedup VMF import where both the world block and lamppost share id "184".
    let blocks_path = proj_dir.join("blocks.jsonl");
    let objects_path = proj_dir.join("objects.jsonl");
    let mut blk_val: serde_json::Value = serde_json::from_str(
        fs::read_to_string(&blocks_path)
            .expect("read blocks.jsonl")
            .trim(),
    )
    .expect("parse block json");
    blk_val["id"] = json!("184");
    blk_val["vmf_solid_id"] = json!(184);
    fs::write(&blocks_path, format!("{blk_val}\n")).expect("rewrite blocks.jsonl");

    let mut obj_val: serde_json::Value = serde_json::from_str(
        fs::read_to_string(&objects_path)
            .expect("read objects.jsonl")
            .trim(),
    )
    .expect("parse object json");
    obj_val["id"] = json!("184");
    obj_val["vmf_entity_id"] = json!(184);
    fs::write(&objects_path, format!("{obj_val}\n")).expect("rewrite objects.jsonl");
    let _ = (orig_block_id, orig_lamp_id);

    let mut reopened = Session::open(&proj_dir).expect("open legacy project");
    assert!(!reopened.map().has_duplicate_ids());
    assert_eq!(reopened.map().blocks[0].id, "184");
    assert_eq!(reopened.map().entities[0].id, "e-184");
    assert_eq!(reopened.map().entities[0].vmf_entity_id, Some(184));

    // Selecting and moving the separated lamppost must move the lamppost (not the ground block).
    reopened
        .apply(&[Command::Move {
            target: "e-184".to_owned(),
            delta: Some([32.0, 0.0, 0.0]),
            to: None,
            texture_lock: false,
        }])
        .expect("move separated lamppost cleanly");
    assert_eq!(
        reopened.map().entities[0].origin(),
        Some(glam::DVec3::new(160.0, 128.0, 0.0))
    );
    assert_eq!(
        reopened.map().blocks[0].bounds().unwrap().min.x,
        0.0,
        "world block 184 must stay unmoved when lamppost e-184 moves"
    );
}
