use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use omni_session::{
    ChalkAuthor, ChalkKind, ChalkMarker, Command, DEFAULT_AGENT_CHALK_COLOR,
    DEFAULT_HUMAN_CHALK_COLOR, DescribeKind, FindKind, FindQuery, LookCapture, LookProvider,
    LookRequest, MAX_CHALK_MARKERS, Map, Session, SpatialHitKind, canonical_map_hash,
};
use serde_json::json;

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = env::temp_dir().join(format!("omni_s81_{label}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct LegacyLookMock;

impl LookProvider for LegacyLookMock {
    fn capture(
        &self,
        map: &Map,
        _hidden: &BTreeSet<String>,
        _selection: &BTreeSet<String>,
        _leak: &[[f64; 3]],
        req: &LookRequest,
    ) -> Result<LookCapture, String> {
        Ok(LookCapture {
            width: req.width,
            height: req.height,
            out_path: req.out_path.clone(),
            bytes_len: 16,
            summary: format!("blocks={}", map.blocks.len()),
            png_base64: None,
        })
    }
}

#[test]
fn chalk_roundtrip_persistence_limits_and_untouched_map_hash_and_vmf() {
    let tmp = TempDir::new("chalk");
    let proj_dir = tmp.path().join("chalk_proj.mapire");
    let vmf_before = tmp.path().join("before.vmf");
    let vmf_after = tmp.path().join("after.vmf");

    let mut sess = Session::new_empires_starter().expect("starter");
    let orig_hash = canonical_map_hash(sess.map());
    let orig_undo = sess.history().undo_len();
    let orig_rev = sess.revision();
    sess.save_as(&proj_dir).expect("save project");
    sess.export_vmf(&vmf_before).expect("export before");

    // Human marker via Rust API (amber default).
    let human = sess
        .add_chalk_marker(
            ChalkAuthor::Human,
            ChalkKind::Pin,
            [128.0, 256.0, 64.0],
            None,
            "Fix ramp here".to_owned(),
            None,
        )
        .expect("add human pin");
    assert_eq!(human.color, DEFAULT_HUMAN_CHALK_COLOR);
    assert!(sess.revision() > orig_rev);
    assert_eq!(sess.history().undo_len(), orig_undo);
    assert_eq!(canonical_map_hash(sess.map()), orig_hash);

    // Agent box via `apply_json` (cyan default, no undo entry pushed).
    let applied = sess
        .apply_json(&json!([
            {
                "cmd": "chalk",
                "op": "add",
                "author": "agent",
                "kind": "box",
                "pos": [0.0, 0.0, 0.0],
                "end_pos": [64.0, 64.0, 128.0],
                "label": "Gap zone"
            }
        ]))
        .expect("apply chalk box");
    assert_eq!(applied.created_ids.len(), 1);
    assert_eq!(applied.undo_depth, orig_undo);
    assert_eq!(sess.chalk_markers()[1].color, DEFAULT_AGENT_CHALK_COLOR);
    assert_eq!(canonical_map_hash(sess.map()), orig_hash);

    // Mixed batch (map block + chalk arrow) commits map block as 1 undo step + chalk marker.
    let mixed = sess
        .apply_json(&json!([
            {"cmd": "block", "name": "cover_wall", "origin": [256, 0, 16], "size": [32, 128, 96]},
            {
                "cmd": "chalk",
                "op": "add",
                "kind": "arrow",
                "pos": [192.0, 64.0, 64.0],
                "end_pos": [256.0, 64.0, 64.0],
                "label": "Wall added"
            }
        ]))
        .expect("mixed apply");
    assert_eq!(mixed.created_ids.len(), 2);
    assert_eq!(mixed.undo_depth, orig_undo + 1);
    let hash_with_wall = canonical_map_hash(sess.map());

    // Undo reverts the wall, leaving chalk untouched (local annotation).
    sess.undo().expect("undo wall");
    assert_eq!(canonical_map_hash(sess.map()), orig_hash);
    assert_eq!(sess.chalk_markers().len(), 3);
    assert_ne!(hash_with_wall, orig_hash);

    // VMF export is byte-identical after adding chalk annotations.
    sess.export_vmf(&vmf_after).expect("export after");
    assert_eq!(
        fs::read(&vmf_before).expect("read before"),
        fs::read(&vmf_after).expect("read after")
    );

    // Overview & find(kind: chalk) expose chalk markers cleanly.
    let ov = sess.overview();
    assert_eq!(ov.chalk_count, 3);
    assert_eq!(ov.chalk_markers.len(), 3);
    let found = sess.find(&FindQuery {
        kind: Some(FindKind::Chalk),
        q: Some("gap".to_owned()),
        ..FindQuery::default()
    });
    assert_eq!(found.total, 1);
    assert_eq!(found.items[0].kind, FindKind::Chalk);
    assert_eq!(found.items[0].label.as_deref(), Some("Gap zone"));

    // `.local/chalk.json` persists across reopen; new session starts clean.
    assert!(proj_dir.join(".local").join("chalk.json").is_file());
    drop(sess);

    let mut reopened = Session::open(&proj_dir).expect("reopen");
    assert_eq!(reopened.chalk_markers().len(), 3);
    assert!(reopened.remove_chalk_marker(&human.id));
    assert_eq!(reopened.chalk_markers().len(), 2);
    assert_eq!(reopened.clear_chalk_markers(), 2);
    assert_eq!(reopened.overview().chalk_count, 0);
    drop(reopened);

    let reopened_empty = Session::open(&proj_dir).expect("reopen cleared");
    assert!(reopened_empty.chalk_markers().is_empty());

    // Validation & 256-marker cap.
    let mut cap_sess = Session::new_in_memory();
    assert!(
        cap_sess
            .add_chalk_marker(
                ChalkAuthor::Agent,
                ChalkKind::Box,
                [0.0, 0.0, 0.0],
                None,
                "Missing end".to_owned(),
                None
            )
            .is_err()
    );
    assert!(
        cap_sess
            .add_chalk_marker(
                ChalkAuthor::Agent,
                ChalkKind::Box,
                [10.0, 20.0, 30.0],
                Some([10.0, 20.0, 30.0]),
                "Zero box".to_owned(),
                None
            )
            .is_err()
    );
    assert!(
        cap_sess
            .add_chalk_marker(
                ChalkAuthor::Agent,
                ChalkKind::Arrow,
                [1.0, 2.0, 3.0],
                Some([1.0, 2.0, 3.0]),
                "Zero arrow".to_owned(),
                None
            )
            .is_err()
    );
    // Saving an empty-chalk session over a dir with stale `.local/chalk.json` removes it.
    let stale_dir = tmp.path().join("stale_chalk.mapire");
    fs::create_dir_all(stale_dir.join(".local")).expect("mkdir .local");
    fs::write(stale_dir.join(".local").join("chalk.json"), "{}").expect("seed stale chalk");
    cap_sess.save_as(&stale_dir).expect("save_as clean chalk");
    assert!(!stale_dir.join(".local").join("chalk.json").exists());
    let mut cap_sess = Session::new_in_memory();
    assert!(
        cap_sess
            .add_chalk_marker(
                ChalkAuthor::Human,
                ChalkKind::Pin,
                [f64::NAN, 0.0, 0.0],
                None,
                "NaN".to_owned(),
                None
            )
            .is_err()
    );
    for i in 0..MAX_CHALK_MARKERS {
        cap_sess
            .add_chalk_marker(
                ChalkAuthor::Agent,
                ChalkKind::Pin,
                [i as f64, 0.0, 0.0],
                None,
                String::new(),
                None,
            )
            .expect("fill chalk");
    }
    assert!(
        cap_sess
            .add_chalk_marker(
                ChalkAuthor::Agent,
                ChalkKind::Pin,
                [0.0, 0.0, 1.0],
                None,
                "overflow".to_owned(),
                None
            )
            .is_err()
    );

    // `describe(command, "chalk")` & `all` include `"chalk"`, and example parses cleanly.
    let all = Session::describe(DescribeKind::Command, "all").expect("describe all");
    assert!(all.topics.iter().any(|t| t == "chalk"));
    let desc = Session::describe(DescribeKind::Command, "chalk").expect("describe chalk");
    assert!(desc.example.is_some());

    // Default `LookProvider::capture_with_chalk` delegates cleanly to `capture`.
    let mock = LegacyLookMock;
    let req = LookRequest::default();
    assert!(req.show_chalk);
    let cap = mock
        .capture_with_chalk(
            cap_sess.map(),
            cap_sess.hidden_ids(),
            cap_sess.selection_set(),
            &[],
            &[] as &[ChalkMarker],
            &req,
        )
        .expect("capture_with_chalk");
    assert_eq!(cap.width, 960);
    let _: Command = serde_json::from_value(json!({"cmd":"undo","steps":1})).expect("cmd sanity");
}

#[test]
fn spatial_raycast_surface_and_query_summaries_work_on_real_geometry() {
    let mut sess = Session::new_empires_starter().expect("starter");
    let starter_nodes = sess.economy_query_summary().total_nodes;
    sess.apply_json(&json!([
        {"cmd": "block", "name": "solid_wall", "origin": [128, -64, 0], "size": [32, 128, 128]},
        {"cmd": "block", "name": "low_ceiling", "origin": [-256, -128, 160], "size": [256, 256, 32]},
        {
            "cmd": "create_water_volume",
            "spec": {
                "name": "river1",
                "min_xy": [256, -128],
                "max_xy": [512, 128],
                "water_z": 64.0,
                "bottom_z": -32.0,
                "water_material": "NATURE/WATER_CANALS03",
                "blend_shoreline_alpha": false,
                "emit_shoreline_overlays": false,
                "bind_cubemaps": false
            }
        },
        {
            "cmd": "object",
            "name": "node1",
            "classname": "emp_resource_point",
            "origin": [0, 0, 16],
            "properties": {"Enabled": "1", "ResourcesSecond": "2"}
        }
    ]))
    .expect("seed geometry");

    // Raycast hits vertical wall.
    let wall_hit = sess
        .raycast_map([0.0, 0.0, 64.0], [1.0, 0.0, 0.0], 512.0, false)
        .expect("raycast")
        .expect("expected wall hit");
    assert_eq!(wall_hit.kind, SpatialHitKind::Block);
    assert!((wall_hit.slope_deg - 90.0).abs() < 0.5);
    assert!(!wall_hit.walkable);

    // Sample surface inside low tunnel detects ceiling clearance.
    let tunnel = sess
        .sample_surface(-128.0, 0.0, Some(120.0))
        .expect("surface sample");
    assert!(tunnel.ground_z.is_some());
    assert!(tunnel.ceiling_z.is_some());
    assert!(tunnel.clearance_hu.unwrap_or(999.0) < 216.0);

    // Query summaries execute cleanly on live session geometry.
    let terrain = sess.terrain_query_summary();
    assert_eq!(terrain.water_volumes, 1);

    let tactics = sess.tactics_query_summary();
    assert!(tactics.total_build_cells > 0);

    let eco = sess.economy_query_summary();
    assert_eq!(eco.total_nodes, starter_nodes + 1);

    let rescue = sess.rescue_query_summary();
    assert_eq!(rescue.power4_count, 0);
}
