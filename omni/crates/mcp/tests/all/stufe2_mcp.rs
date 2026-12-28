use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use omni_mcp::{FileOp, LocalSessionBackend, McpBackend, ToolRequest};
#[cfg(not(target_os = "windows"))]
use omni_session::PlayRequest;
use omni_session::{CheckFocus, LookCapture, LookProvider, LookRequest, Map, Session};
use serde_json::json;

struct MockLookProvider {
    calls: AtomicUsize,
}

impl LookProvider for MockLookProvider {
    fn capture(
        &self,
        map: &Map,
        _hidden: &BTreeSet<String>,
        _selection: &BTreeSet<String>,
        leak: &[[f64; 3]],
        req: &LookRequest,
    ) -> Result<LookCapture, String> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok(LookCapture {
            width: req.width,
            height: req.height,
            out_path: req.out_path.clone(),
            bytes_len: 128,
            png_base64: req.out_path.is_none().then(|| "iVBORw0KGgo=".to_owned()),
            summary: format!(
                "view={} blocks={} leak_pts={}",
                req.view,
                map.blocks.len(),
                leak.len()
            ),
        })
    }
}

#[test]
fn pause_undo_last_agent_step_new_empires_and_look_provider() {
    let backend = LocalSessionBackend::new(Session::new_in_memory());
    let look = Arc::new(MockLookProvider {
        calls: AtomicUsize::new(0),
    });
    backend.set_look_provider(Arc::clone(&look) as Arc<dyn LookProvider>);

    // Create a sealed Empires starter map in 1 MCP file call.
    let created = backend
        .execute(ToolRequest::File {
            op: FileOp::NewEmpires,
            path: None,
            starter: None,
            terrain: None,
        })
        .expect("file(new_empires)");
    assert!(created["blocks"].as_u64().unwrap_or(0) >= 6);

    // Apply a block via agent and verify activity + undo_last_agent_step.
    let applied = backend
        .execute(ToolRequest::Apply {
            commands: json!([
                {"cmd": "block", "name": "agent_box", "origin": [0, 0, 16], "size": [64, 64, 64]}
            ]),
        })
        .expect("agent apply");
    assert_eq!(applied["created_ids"].as_array().map(Vec::len), Some(1));

    let act = backend.agent_activity();
    assert_eq!(act.status, "Idle");
    assert_eq!(act.last_tool.as_deref(), Some("apply"));
    assert!(act.can_undo_last_agent_step);

    // Call `look` and verify MockLookProvider was invoked.
    let look_val = backend
        .execute(ToolRequest::Look {
            request: LookRequest {
                view: "top".to_owned(),
                ..LookRequest::default()
            },
        })
        .expect("look tool");
    assert_eq!(look.calls.load(Ordering::Relaxed), 1);
    assert!(
        look_val["summary"]
            .as_str()
            .unwrap_or("")
            .contains("view=top")
    );
    assert!(look_val["selection"].is_array());

    // Pause blocks mutating `apply` / `file` / `play` without modifying map.
    backend.set_paused(true);
    assert_eq!(backend.agent_activity().status, "Paused");
    let paused_err = backend
        .execute(ToolRequest::Apply {
            commands: json!([
                {"cmd": "block", "name": "blocked", "origin": [128, 0, 16], "size": [32, 32, 32]}
            ]),
        })
        .expect_err("paused backend must block writes");
    assert!(paused_err.to_string().contains("Agent paused by user"));

    // Read-only `overview` still works while paused.
    let ov = backend
        .execute(ToolRequest::Overview)
        .expect("overview allowed while paused");
    let blocks_before_undo = ov["blocks"].as_u64().unwrap();

    // Undo last agent step reverts the agent's block cleanly.
    backend.set_paused(false);
    let undone = backend
        .undo_last_agent_step()
        .expect("undo last agent step");
    assert!(undone);
    assert!(!backend.agent_activity().can_undo_last_agent_step);
    let ov_after = backend
        .execute(ToolRequest::Overview)
        .expect("overview after undo");
    assert_eq!(ov_after["blocks"].as_u64().unwrap(), blocks_before_undo - 1);
}

#[test]
fn mcp_check_tool_scales_target_players_and_autofixes_atomically() {
    let mut starter = Session::new_empires_starter().expect("create starter");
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
            {"cmd": "set", "target": fog_id, "properties": {"farz": "-1"}},
            {"cmd": "object", "name": "foliage1", "classname": "prop_static", "origin": [64, 64, 16], "properties": {"model": "models/props_foliage/tree_deciduous_01a.mdl"}}
        ]))
        .expect("break fog and foliage");

    let backend = LocalSessionBackend::new(starter);

    let r16 = backend
        .execute(ToolRequest::Check {
            focus: CheckFocus::Rules,
            target_players: Some(16),
            structural_grid_hu: None,
            auto_fix: false,
            sim_target: None,
            sim_output: None,
            sim_players: None,
            sim_max_time_s: None,
        })
        .expect("check 16p");
    let r64 = backend
        .execute(ToolRequest::Check {
            focus: CheckFocus::Rules,
            target_players: Some(64),
            structural_grid_hu: None,
            auto_fix: false,
            sim_target: None,
            sim_output: None,
            sim_players: None,
            sim_max_time_s: None,
        })
        .expect("check 64p");

    assert_eq!(r16["target_players"], json!(16));
    assert_eq!(r64["target_players"], json!(64));
    assert!(
        r16["max_static_edicts"].as_u64().unwrap() > r64["max_static_edicts"].as_u64().unwrap()
    );
    assert!(r16["est_vehicles"].as_u64().unwrap() > r64["est_vehicles"].as_u64().unwrap());
    assert_eq!(r64["overall"], json!("error"));
    assert!(r64["selection"].is_array());
    assert!(
        serde_json::to_string(&r64).unwrap().len() <= 1_680,
        "check response exceeded 700-token cap: {}",
        serde_json::to_string(&r64).unwrap().len()
    );

    let fixed = backend
        .execute(ToolRequest::Check {
            focus: CheckFocus::Rules,
            target_players: Some(64),
            structural_grid_hu: None,
            auto_fix: true,
            sim_target: None,
            sim_output: None,
            sim_players: None,
            sim_max_time_s: None,
        })
        .expect("check auto_fix");
    let fixed_codes = fixed["auto_fixed"].as_array().expect("auto_fixed list");
    assert!(
        fixed_codes
            .iter()
            .any(|v| v.as_str() == Some("farz_non_positive_trap")),
        "expected farz fix in {fixed_codes:?}"
    );
    assert_ne!(fixed["overall"], json!("error"));

    assert!(backend.undo_last_agent_step().expect("undo agent auto_fix"));
    let reverted = backend
        .execute(ToolRequest::Check {
            focus: CheckFocus::Rules,
            target_players: Some(64),
            structural_grid_hu: None,
            auto_fix: false,
            sim_target: None,
            sim_output: None,
            sim_players: None,
            sim_max_time_s: None,
        })
        .expect("check after undo");
    assert_eq!(reverted["overall"], json!("error"));
}

#[cfg(not(windows))]
#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn mcp_play_tool_compiles_empires_starter_and_detects_leaks() {
    let backend = LocalSessionBackend::new(Session::new_empires_starter().expect("create starter"));
    let play_ok = backend
        .execute(ToolRequest::Play {
            request: PlayRequest {
                launch: false,
                vbsp_only: true,
                ..PlayRequest::default()
            },
        })
        .expect("mcp play on starter");
    assert_eq!(play_ok["success"], json!(true));
    assert_eq!(play_ok["leaked"], json!(false));
    assert!(play_ok["selection"].is_array());

    // Leaky room via MCP apply -> play reports leak polyline & DE/EN explanation.
    let leaky = LocalSessionBackend::new(Session::new_in_memory());
    leaky
        .execute(ToolRequest::Apply {
            commands: json!([
                {"cmd": "room", "name": "r1", "origin": [0, 0, 0], "size": [256, 256, 128]},
                {"cmd": "object", "name": "l1", "classname": "light", "origin": "r1.center"},
                {"cmd": "delete", "target": "r1.east"}
            ]),
        })
        .expect("build leaky room");
    let play_leak = leaky
        .execute(ToolRequest::Play {
            request: PlayRequest {
                launch: false,
                vbsp_only: true,
                ..PlayRequest::default()
            },
        })
        .expect("mcp play on leaky room");
    assert_eq!(play_leak["success"], json!(false));
    assert_eq!(play_leak["leaked"], json!(true));
    assert!(
        play_leak["leak_points"]
            .as_array()
            .is_some_and(|pts| pts.len() >= 2)
    );
    assert!(play_leak["leak_de"].is_string() && play_leak["leak_en"].is_string());
}
