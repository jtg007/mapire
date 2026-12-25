use omni_mcp::{LocalSessionBackend, McpBackend, ToolRequest, parse_tool_call, tool_definitions};
use omni_session::{CheckFocus, Command, Session};
use serde_json::{Value, json};

#[test]
fn tools_list_budget_and_describe_all_paket_4a_commands() {
    let tools = tool_definitions();
    assert_eq!(tools.len(), 8);
    let serialized = serde_json::to_string(&json!({ "tools": tools })).expect("serialize tools");
    let chars = serialized.len();
    println!(
        "tools/list serialized chars: {chars} ({:.1} tok)",
        chars as f64 / 2.4
    );
    assert!(chars <= 4_800, "tools/list exceeded 4,800 chars: {chars}");

    let apply_desc = tools
        .iter()
        .find(|t| t.name == "apply")
        .and_then(|t| t.description.as_deref())
        .expect("apply description");

    let backend = LocalSessionBackend::new(Session::new_in_memory());
    for cmd in [
        "tie_to_entity",
        "move_to_world",
        "hollow",
        "stamp_opening",
        "convex_merge",
        "snap_vertices",
        "align",
        "distribute",
        "center_origins",
    ] {
        assert!(
            apply_desc.contains(cmd),
            "apply description missing `{cmd}`: {apply_desc}"
        );
        let desc = backend
            .execute(ToolRequest::Describe {
                kind: omni_session::DescribeKind::Command,
                name: cmd.to_owned(),
            })
            .expect("mcp describe");
        let ex = desc["example"].clone();
        let _: Command = serde_json::from_value(ex)
            .unwrap_or_else(|e| panic!("invalid example for `{cmd}`: {e}"));
    }
}

#[test]
fn mcp_apply_exercises_all_nine_paket_4a_commands() {
    let backend = LocalSessionBackend::new(Session::new_in_memory());

    let res = backend
        .execute(ToolRequest::Apply {
            commands: json!([
                {"cmd": "block", "name": "box1", "origin": [0, 0, 0], "size": [192, 192, 128]},
                {"cmd": "hollow", "target": "box1", "wall_thickness": 16},
                {"cmd": "block", "name": "wall", "origin": [256, 0, 0], "size": [128, 32, 128]},
                {"cmd": "stamp_opening", "targets": ["wall"], "cutter_box": [[288, -16, 0], [352, 48, 80]]},
                {"cmd": "block", "name": "m1", "origin": [512, 0, 0], "size": [32, 32, 64]},
                {"cmd": "block", "name": "m2", "origin": [544, 0, 0], "size": [32, 32, 64]},
                {"cmd": "convex_merge", "targets": ["m1", "m2"], "new_name": "m_merged"},
                {"cmd": "block", "name": "a1", "origin": [0, 300, 0], "size": [32, 32, 32]},
                {"cmd": "block", "name": "a2", "origin": [128, 340, 0], "size": [32, 32, 32]},
                {"cmd": "block", "name": "a3", "origin": [384, 380, 0], "size": [32, 32, 32]},
                {"cmd": "align", "targets": ["a1", "a2", "a3"], "axis": "y", "mode": "min"},
                {"cmd": "distribute", "targets": ["a1", "a2", "a3"], "axis": "x", "equal_gaps": true},
                {"cmd": "snap_vertices", "target": "a2", "grid_hu": 16},
                {"cmd": "tie_to_entity", "targets": ["m_merged"], "classname": "func_door", "name": "door1"},
                {"cmd": "center_origins", "targets": ["door1"]},
                {"cmd": "move_to_world", "targets": ["door1"]}
            ]),
        })
        .expect("mcp apply paket 4.1a batch");
    assert!(
        res["created_ids"].as_array().is_some_and(|a| !a.is_empty()),
        "expected created_ids: {res}"
    );
    assert_eq!(res["undo_depth"], json!(1));
}

#[test]
fn mcp_check_supports_structural_grid_hu_and_autofix() {
    let mut starter = Session::new_empires_starter().expect("create starter");
    starter
        .apply_json(&json!([
            {"cmd": "block", "name": "off12", "origin": [12, 0, 0], "size": [64, 64, 64]},
            {"cmd": "block", "name": "g16", "origin": [16, 128, 0], "size": [64, 64, 64]}
        ]))
        .expect("add off-grid and 16-HU blocks");

    let backend = LocalSessionBackend::new(starter);

    // Exercise `parse_tool_call` schema path with `structural_grid_hu`.
    let parsed_args = json!({ "target_players": 64, "structural_grid_hu": 32, "auto_fix": false });
    let req32 = parse_tool_call("check", parsed_args.as_object().cloned())
        .expect("parse check with structural_grid_hu");
    let r32 = backend.execute(req32).expect("check 32 HU");
    assert_eq!(r32["structural_grid_hu"], json!(32));
    assert_eq!(
        r32["findings"]
            .as_array()
            .and_then(|arr| arr.iter().find(|f| f["code"] == "structural_off_grid"))
            .and_then(|f| f["targets"].as_array())
            .map(Vec::len),
        Some(2)
    );

    // 0 HU disables guard.
    let r0 = backend
        .execute(ToolRequest::Check {
            focus: CheckFocus::Rules,
            target_players: Some(64),
            structural_grid_hu: Some(0),
            auto_fix: false,
            sim_target: None,
            sim_output: None,
            sim_players: None,
            sim_max_time_s: None,
        })
        .expect("check 0 HU");
    assert_eq!(r0["structural_grid_hu"], json!(0));
    assert!(
        !r0["findings"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|f| f["code"] == "structural_off_grid"))
    );

    // Auto-fix at default 16 HU snaps `off12` cleanly and is undoable in 1 step.
    let fixed: Value = backend
        .execute(ToolRequest::Check {
            focus: CheckFocus::Rules,
            target_players: None,
            structural_grid_hu: Some(16),
            auto_fix: true,
            sim_target: None,
            sim_output: None,
            sim_players: None,
            sim_max_time_s: None,
        })
        .expect("check auto_fix 16 HU");
    assert_eq!(fixed["structural_grid_hu"], json!(16));
    assert!(
        fixed["auto_fixed"]
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v == "structural_off_grid")),
        "expected structural_off_grid fix in {fixed}"
    );
    assert!(
        !fixed["findings"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|f| f["code"] == "structural_off_grid"))
    );
    assert!(
        serde_json::to_string(&fixed).unwrap().len() <= 1_680,
        "check response exceeded 700-token cap"
    );

    assert!(backend.undo_last_agent_step().expect("undo auto_fix"));
    let reverted = backend
        .execute(ToolRequest::Check {
            focus: CheckFocus::Rules,
            target_players: None,
            structural_grid_hu: Some(16),
            auto_fix: false,
            sim_target: None,
            sim_output: None,
            sim_players: None,
            sim_max_time_s: None,
        })
        .expect("check after undo");
    assert!(
        reverted["findings"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|f| f["code"] == "structural_off_grid"))
    );
}
