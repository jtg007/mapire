use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use omni_mcp::{LocalSessionBackend, McpBackend, ToolRequest, parse_tool_call, tool_definitions};
use omni_session::{ChalkMarker, CheckFocus, LookCapture, LookProvider, LookRequest, Map, Session};
use serde_json::json;

struct RecordingLookProvider {
    seen_views: Mutex<Vec<String>>,
    seen_chalk_counts: Mutex<Vec<usize>>,
}

impl RecordingLookProvider {
    fn new() -> Self {
        Self {
            seen_views: Mutex::new(Vec::new()),
            seen_chalk_counts: Mutex::new(Vec::new()),
        }
    }
}

impl LookProvider for RecordingLookProvider {
    fn capture(
        &self,
        _map: &Map,
        _hidden: &BTreeSet<String>,
        _selection: &BTreeSet<String>,
        _leak: &[[f64; 3]],
        req: &LookRequest,
    ) -> Result<LookCapture, String> {
        Ok(LookCapture {
            width: req.width,
            height: req.height,
            out_path: req.out_path.clone(),
            bytes_len: 64,
            summary: format!("fallback view={}", req.view),
            png_base64: None,
        })
    }

    fn capture_with_chalk(
        &self,
        map: &Map,
        _hidden: &BTreeSet<String>,
        _selection: &BTreeSet<String>,
        _leak: &[[f64; 3]],
        chalk: &[ChalkMarker],
        req: &LookRequest,
    ) -> Result<LookCapture, String> {
        self.seen_views.lock().unwrap().push(req.view.clone());
        self.seen_chalk_counts.lock().unwrap().push(chalk.len());
        Ok(LookCapture {
            width: req.width,
            height: req.height,
            out_path: req.out_path.clone(),
            bytes_len: 256,
            summary: format!(
                "view={} blocks={} chalk={}",
                req.view,
                map.blocks.len(),
                chalk.len()
            ),
            png_base64: None,
        })
    }
}

fn call(backend: &LocalSessionBackend, tool: &str, args: serde_json::Value) -> serde_json::Value {
    let req = parse_tool_call(tool, args.as_object().cloned()).expect("parse tool call");
    backend.execute(req).expect("execute tool call")
}

#[test]
fn tools_list_has_eight_tools_and_stays_within_4800_chars() {
    let tools = tool_definitions();
    assert_eq!(tools.len(), 8);
    let serialized = serde_json::to_string(&json!({ "tools": tools })).expect("serialize tools");
    let chars = serialized.len();
    println!(
        "paket_81 tools/list serialized chars: {chars} ({:.1} tok)",
        chars as f64 / 2.4
    );
    assert!(
        chars <= 4_800,
        "tools/list exceeded 4,800 chars (2,000 tokens): {chars}"
    );
}

#[test]
fn find_raycast_surface_and_all_seven_check_focus_modes_respect_budget() {
    let mut sess = Session::new_empires_starter().expect("starter");
    sess.apply_json(&json!([
        {"cmd": "block", "name": "disp_base", "origin": [0, 0, 0], "size": [512, 512, 32]},
        {
            "cmd": "create_displacement",
            "targets": ["disp_base"],
            "face_indices": [],
            "power": 3
        },
        {
            "cmd": "sculpt_displacement",
            "stroke": {
                "brush": "Raise",
                "samples": [[256, 256, 32]],
                "radius_hu": 200.0,
                "strength_hu": 48.0,
                "falloff": 0.6,
                "target_z": null
            },
            "auto_stitch": true,
            "reground_entities": true
        },
        {
            "cmd": "create_water_volume",
            "spec": {
                "name": "basin_water",
                "min_xy": [640, 0],
                "max_xy": [896, 256],
                "water_z": 96.0,
                "bottom_z": 0.0,
                "water_material": "NATURE/WATER_CANALS03",
                "blend_shoreline_alpha": false,
                "emit_shoreline_overlays": false,
                "bind_cubemaps": false
            }
        },
        {"cmd": "block", "name": "tunnel_roof", "origin": [-512, 0, 160], "size": [256, 256, 32]},
        {
            "cmd": "object",
            "name": "pc1",
            "classname": "emp_logic_playercount_listener",
            "origin": [0, 0, 64],
            "properties": {"targetname": "pc_main"},
            "connections": [
                {"output": "OutValue", "target": "r1", "input": "Trigger", "parameter": "", "delay": 0.0, "refire_count": -1}
            ]
        },
        {
            "cmd": "object",
            "name": "r1",
            "classname": "logic_relay",
            "origin": [64, 0, 64],
            "properties": {"targetname": "r1"}
        }
    ]))
    .expect("seed rich map");

    let backend = LocalSessionBackend::new(sess);

    // Raycast onto displaced terrain (`displacement` hit above flat Z=32).
    let rc = call(
        &backend,
        "find",
        json!({
            "mode": "raycast",
            "from": [256, 256, 512],
            "to": [256, 256, -64]
        }),
    );
    assert_eq!(rc["hit"], json!(true));
    assert_eq!(rc["result"]["kind"], json!("displacement"));
    assert!(rc["result"]["pos"][2].as_f64().unwrap() > 32.0);
    assert!(serde_json::to_string(&rc).unwrap().len() <= 1_680);

    // Surface sample detects water ford depth + class.
    let water_surf = call(
        &backend,
        "find",
        json!({ "mode": "surface", "at": [768, 128] }),
    );
    assert!(water_surf["sample"]["water_z"].as_f64().is_some());
    assert!(water_surf["sample"]["ford_class"].as_str().is_some());
    assert!(serde_json::to_string(&water_surf).unwrap().len() <= 1_680);

    // Surface sample detects low tunnel clearance (< 216 HU heavy tank).
    let tunnel_surf = call(
        &backend,
        "find",
        json!({ "mode": "surface", "at": [-384, 128, 120] }),
    );
    assert!(tunnel_surf["sample"]["clearance_hu"].as_f64().unwrap() < 216.0);

    // ALL 7 check focus modes stay <= 1,680 chars and return valid structured data.
    for focus in [
        "rules", "terrain", "tactics", "economy", "io", "rescue", "all",
    ] {
        let res = call(&backend, "check", json!({ "focus": focus }));
        let len = serde_json::to_string(&res).unwrap().len();
        assert!(
            len <= 1_680,
            "check(focus={focus}) exceeded 1,680 chars: {len} ({res})"
        );
        if focus == "rules" {
            assert!(res.get("overall").is_some());
        } else {
            assert_eq!(res["focus"], json!(focus));
        }
        if focus == "terrain" {
            assert!(res["terrain"]["displacements"].as_u64().unwrap() >= 1);
            assert!(res["terrain"]["water_volumes"].as_u64().unwrap() >= 1);
        }
        if focus == "io" {
            assert!(res["simulation"]["events_processed"].as_u64().unwrap() >= 1);
        }
    }
}

#[test]
fn ghost_preview_stage_discard_accept_undo_and_conflict_check() {
    let backend = LocalSessionBackend::new(Session::new_empires_starter().expect("starter"));
    let base_blocks = call(&backend, "overview", json!({}))["blocks"]
        .as_u64()
        .unwrap();

    // 1. One-shot `preview: true` stages without mutating live map or undo stack.
    let staged = call(
        &backend,
        "apply",
        json!({
            "preview": true,
            "commands": [
                {"cmd": "block", "name": "ghost_box", "origin": [64, 64, 16], "size": [64, 64, 64]}
            ]
        }),
    );
    assert_eq!(staged["staged_preview"], json!(true));
    assert_eq!(staged["created_ids"].as_array().map(Vec::len), Some(1));
    assert!(backend.ghost_preview().is_some());
    assert!(backend.agent_activity().has_ghost_preview);
    let ov_staged = call(&backend, "overview", json!({}));
    assert_eq!(ov_staged["has_ghost_preview"], json!(true));
    assert_eq!(ov_staged["blocks"], json!(base_blocks));

    // Discard leaves map unchanged and clears preview.
    assert!(backend.discard_ghost_preview());
    assert!(!backend.discard_ghost_preview());
    assert!(backend.ghost_preview().is_none());
    let ov_after_discard = call(&backend, "overview", json!({}));
    assert!(ov_after_discard.get("has_ghost_preview").is_none());

    // 2. Persistent `preview_mode` stages map edits, while pure chalk applies immediately!
    backend.set_preview_mode(true);
    assert!(backend.agent_activity().preview_mode);
    let chalk_res = call(
        &backend,
        "apply",
        json!({
            "commands": [
                {"cmd": "chalk", "op": "add", "kind": "pin", "pos": [0, 0, 64], "label": "Note"}
            ]
        }),
    );
    assert!(chalk_res.get("staged_preview").is_none());
    assert_eq!(chalk_res["created_ids"].as_array().map(Vec::len), Some(1));
    assert!(backend.ghost_preview().is_none());

    let staged2 = call(
        &backend,
        "apply",
        json!({
            "commands": [
                {"cmd": "block", "name": "ghost_wall", "origin": [128, 0, 16], "size": [32, 128, 96]}
            ]
        }),
    );
    assert_eq!(staged2["staged_preview"], json!(true));
    assert_eq!(
        backend.ghost_preview().unwrap().preview_map.blocks.len() as u64,
        base_blocks + 1
    );

    // Accept commits atomically as 1 Undo step; `undo_last_agent_step` reverts it cleanly.
    let accepted = backend
        .accept_ghost_preview()
        .expect("accept")
        .expect("had preview");
    assert_eq!(accepted.created_ids.len(), 1);
    assert_eq!(
        call(&backend, "overview", json!({}))["blocks"],
        json!(base_blocks + 1)
    );
    assert!(backend.agent_activity().can_undo_last_agent_step);
    assert!(backend.undo_last_agent_step().expect("undo agent step"));
    assert_eq!(
        call(&backend, "overview", json!({}))["blocks"],
        json!(base_blocks)
    );

    // 3. Adding chalk after staging does NOT break accept (map hash unchanged!).
    let _ = call(
        &backend,
        "apply",
        json!({
            "preview": true,
            "commands": [
                {"cmd": "block", "name": "chalk_ok_box", "origin": [256, 0, 16], "size": [32, 32, 32]}
            ]
        }),
    );
    let _ = call(
        &backend,
        "apply",
        json!({
            "commands": [
                {"cmd": "chalk", "op": "add", "kind": "pin", "pos": [16, 16, 32], "label": "Safe note"}
            ]
        }),
    );
    let accepted_with_chalk = backend
        .accept_ghost_preview()
        .expect("chalk must not invalidate ghost preview")
        .expect("preview present");
    assert_eq!(accepted_with_chalk.created_ids.len(), 1);
    assert!(backend.undo_last_agent_step().expect("undo chalk_ok_box"));

    // 4. Invalid mixed chalk op fails immediately at `stage_ghost_preview`.
    let bad_mixed = backend.stage_ghost_preview(json!([
        {"cmd": "block", "name": "valid_blk", "origin": [300, 0, 16], "size": [32, 32, 32]},
        {"cmd": "chalk", "op": "add", "kind": "box", "pos": [0, 0, 0], "end_pos": [0, 0, 0], "label": "Zero"}
    ]));
    assert!(
        bad_mixed.is_err(),
        "invalid mixed chalk must fail at stage time"
    );
    assert!(backend.ghost_preview().is_none());

    // 5. Real map edit triggers hash conflict on accept without losing the live map.
    let _ = call(
        &backend,
        "apply",
        json!({
            "preview": true,
            "commands": [
                {"cmd": "block", "name": "stale_box", "origin": [256, 0, 16], "size": [32, 32, 32]}
            ]
        }),
    );
    backend.set_preview_mode(false);
    let _ = call(
        &backend,
        "apply",
        json!({
            "commands": [
                {"cmd": "block", "name": "concurrent_edit", "origin": [-128, 0, 16], "size": [32, 32, 32]}
            ]
        }),
    );
    let conflict = backend
        .accept_ghost_preview()
        .expect_err("map edit must conflict");
    assert!(conflict.to_string().contains("conflict"));
    assert_eq!(
        call(&backend, "overview", json!({}))["blocks"],
        json!(base_blocks + 1)
    );

    // 6. `file(new)` and `HandoverToGui` both discard any staged ghost preview.
    let _ = call(&backend, "file", json!({ "op": "new_empires" }));
    assert!(backend.ghost_preview().is_none());
    let _ = call(
        &backend,
        "apply",
        json!({
            "preview": true,
            "commands": [
                {"cmd": "block", "name": "handover_box", "origin": [64, 0, 16], "size": [32, 32, 32]}
            ]
        }),
    );
    assert!(backend.ghost_preview().is_some());
    backend
        .session()
        .lock()
        .unwrap()
        .set_owner_ipc_endpoint(None, true)
        .expect("mark headless");
    let _ = backend
        .execute(ToolRequest::HandoverToGui { new_endpoint: None })
        .expect("handover");
    assert!(backend.ghost_preview().is_none());
}

#[test]
fn strict_unknown_keys_and_autofix_on_non_rules_focus() {
    // Unknown keys rejected across MCP tools.
    for (tool, bad_args, hint_needle) in [
        ("overview", json!({"extra": 1}), "overview"),
        ("find", json!({"bogus": true}), "raycast"),
        (
            "describe",
            json!({"kind": "command", "name": "room", "x": 1}),
            "describe",
        ),
        (
            "apply",
            json!({"commands": [{"cmd": "undo"}], "bad": 1}),
            "apply",
        ),
        ("file", json!({"op": "new", "typo": "abc"}), "file"),
        ("look", json!({"view": "top", "bad": 1}), "contact_sheet"),
        ("check", json!({"focus": "rules", "bad": 1}), "check"),
    ] {
        let err = parse_tool_call(tool, bad_args.as_object().cloned())
            .expect_err(&format!("{tool} must reject unknown key"));
        assert!(
            err.contains(hint_needle),
            "{tool} error missing `{hint_needle}`: {err}"
        );
    }

    // `check(focus:"terrain", auto_fix:true)` reports `auto_fixed` + `fix_commands`.
    let mut starter = Session::new_empires_starter().expect("starter");
    let fog_id = starter
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "env_fog_controller")
        .expect("fog")
        .id
        .clone();
    starter
        .apply_json(&json!([
            {"cmd": "set", "target": fog_id, "properties": {"farz": "-1"}}
        ]))
        .expect("break fog");
    let backend = LocalSessionBackend::new(starter);
    let fixed = call(
        &backend,
        "check",
        json!({ "focus": "terrain", "auto_fix": true }),
    );
    assert_eq!(fixed["focus"], json!("terrain"));
    assert!(
        fixed["auto_fixed"]
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v == "farz_non_positive_trap")),
        "expected farz fix in {fixed}"
    );
    assert!(fixed["fix_commands"].as_u64().unwrap_or(0) >= 1);
    assert!(serde_json::to_string(&fixed).unwrap().len() <= 1_680);
}

#[test]
fn autonomous_agent_loop_detects_wall_gap_looks_fixes_and_verifies() {
    let mut sess = Session::new_empires_starter().expect("starter");
    // Build a split north wall with a 64-HU gap around x=[0..64], y=256, z=[16..144].
    sess.apply_json(&json!([
        {"cmd": "block", "name": "wall_left", "origin": [-192, 240, 16], "size": [192, 32, 128]},
        {"cmd": "block", "name": "wall_right", "origin": [64, 240, 16], "size": [192, 32, 128]}
    ]))
    .expect("seed split wall");

    let backend = LocalSessionBackend::new(sess);
    let look = Arc::new(RecordingLookProvider::new());
    backend.set_look_provider(Arc::clone(&look) as Arc<dyn LookProvider>);

    // Step 1: Agent drops a chalk box marking the suspect zone.
    let _ = call(
        &backend,
        "apply",
        json!({
            "commands": [
                {
                    "cmd": "chalk",
                    "op": "add",
                    "kind": "box",
                    "pos": [0, 240, 16],
                    "end_pos": [64, 272, 144],
                    "label": "Suspect gap"
                }
            ]
        }),
    );

    // Step 2: Raycast through the gap misses the wall.
    let before_hit = call(
        &backend,
        "find",
        json!({
            "mode": "raycast",
            "from": [32, 0, 80],
            "dir": [0, 1, 0],
            "max_dist": 400.0
        }),
    );
    assert_eq!(before_hit["hit"], json!(false));

    // Step 3: Contact-sheet look receives chalk marker when show_chalk=true, 0 when false.
    let sheet = call(
        &backend,
        "look",
        json!({ "view": "contact_sheet", "show_chalk": true, "width": 1280, "height": 720 }),
    );
    assert!(
        sheet["summary"]
            .as_str()
            .unwrap()
            .contains("view=contact_sheet")
    );
    let _ = call(
        &backend,
        "look",
        json!({ "view": "contact_sheet", "show_chalk": false }),
    );
    assert_eq!(
        *look.seen_views.lock().unwrap(),
        vec!["contact_sheet", "contact_sheet"]
    );
    assert_eq!(*look.seen_chalk_counts.lock().unwrap(), vec![1, 0]);

    // Step 4: Patch the 64-HU gap atomically.
    let patch = call(
        &backend,
        "apply",
        json!({
            "commands": [
                {"cmd": "block", "name": "wall_patch", "origin": [0, 240, 16], "size": [64, 32, 128]}
            ]
        }),
    );
    assert_eq!(patch["created_ids"].as_array().map(Vec::len), Some(1));

    // Step 5: Re-verify gap is closed via raycast + check(focus:"all").
    let after_hit = call(
        &backend,
        "find",
        json!({
            "mode": "raycast",
            "from": [32, 0, 80],
            "dir": [0, 1, 0],
            "max_dist": 400.0
        }),
    );
    assert_eq!(after_hit["hit"], json!(true));
    assert_eq!(after_hit["result"]["kind"], json!("block"));

    let check_all = backend
        .execute(ToolRequest::Check {
            focus: CheckFocus::All,
            target_players: Some(64),
            structural_grid_hu: None,
            auto_fix: false,
            sim_target: None,
            sim_output: None,
            sim_players: None,
            sim_max_time_s: None,
        })
        .expect("check all");
    assert_eq!(check_all["focus"], json!("all"));
    assert!(serde_json::to_string(&check_all).unwrap().len() <= 1_680);
}
