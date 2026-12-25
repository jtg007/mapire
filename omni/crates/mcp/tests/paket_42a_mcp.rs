use omni_mcp::{LocalSessionBackend, McpBackend, ToolRequest, parse_tool_call, tool_definitions};
use omni_session::{CheckFocus, Command, DescribeKind, Session};
use serde_json::json;

#[test]
fn tools_list_budget_and_describe_paket_42a_and_entity_io() {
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
    for cmd in ["batch_set", "convert_dynamic_lights"] {
        assert!(
            apply_desc.contains(cmd),
            "apply description missing `{cmd}`: {apply_desc}"
        );
        let req = parse_tool_call(
            "describe",
            json!({ "kind": "command", "name": cmd })
                .as_object()
                .cloned(),
        )
        .expect("parse describe call");
        let desc = backend.execute(req).expect("mcp describe");
        let ex = desc["example"].clone();
        let _: Command = serde_json::from_value(ex)
            .unwrap_or_else(|e| panic!("invalid example for `{cmd}`: {e}"));
    }

    let all = backend
        .execute(ToolRequest::Describe {
            kind: DescribeKind::Command,
            name: "all".to_owned(),
        })
        .expect("describe all");
    let topics = all["topics"].as_array().expect("topics array");
    for cmd in ["batch_set", "convert_dynamic_lights"] {
        assert!(
            topics.iter().any(|t| t == cmd),
            "describe(all) missing `{cmd}`"
        );
    }

    for (classname, expected_input, expected_output) in [
        ("func_door", "Open(", "OnOpen("),
        ("emp_cap_point", "InputNFEnable(", "OnNFCap("),
    ] {
        let ent = backend
            .execute(ToolRequest::Describe {
                kind: DescribeKind::Entity,
                name: classname.to_owned(),
            })
            .unwrap_or_else(|e| panic!("describe {classname}: {e}"));
        let ent_chars = serde_json::to_string(&ent).expect("serialize entity").len();
        println!(
            "describe(entity, {classname}) chars: {ent_chars} ({:.1} tok)",
            ent_chars as f64 / 2.4
        );
        assert!(
            ent_chars <= 1_680,
            "describe(entity, {classname}) exceeded 1,680 chars (700 tok): {ent_chars} ({ent})"
        );
        let inputs = ent["inputs"].as_array().expect("entity inputs");
        let outputs = ent["outputs"].as_array().expect("entity outputs");
        assert!(!inputs.is_empty() && inputs.len() <= 16);
        assert!(!outputs.is_empty() && outputs.len() <= 16);
        assert!(
            inputs
                .iter()
                .filter_map(|v| v.as_str())
                .any(|s| s.starts_with(expected_input)),
            "{classname} inputs missing `{expected_input}`: {inputs:?}"
        );
        assert!(
            outputs
                .iter()
                .filter_map(|v| v.as_str())
                .any(|s| s.starts_with(expected_output)),
            "{classname} outputs missing `{expected_output}`: {outputs:?}"
        );
    }
}

#[test]
fn mcp_apply_batch_set_convert_dynamic_lights_and_check_fgd_findings() {
    let session = Session::new_empires_starter().expect("starter");
    let backend = LocalSessionBackend::new(session);

    let apply_req = parse_tool_call(
        "apply",
        json!({
            "commands": [
                {
                    "cmd": "batch_set",
                    "targets": ["world"],
                    "properties": { "skyname": "empsky_mcp_test" }
                },
                {
                    "cmd": "object",
                    "name": "cap1",
                    "classname": "emp_cap_point",
                    "origin": [0, 0, 32],
                    "properties": { "targetname": "cp1" }
                },
                {
                    "cmd": "object",
                    "name": "door1",
                    "classname": "func_door",
                    "origin": [128, 0, 32],
                    "properties": { "bogus_key": "1" },
                    "connections": [
                        {
                            "output": "OnOpen",
                            "target": "cp1",
                            "input": "Enable",
                            "parameter": "",
                            "delay": 0.0,
                            "refire_count": -1
                        }
                    ]
                },
                {
                    "cmd": "object",
                    "name": "dyn1",
                    "classname": "light_dynamic",
                    "origin": [0, 64, 96],
                    "properties": {
                        "targetname": "dyn_light_a",
                        "_light": "255 200 120 250",
                        "distance": "200"
                    }
                }
            ]
        })
        .as_object()
        .cloned(),
    )
    .expect("parse apply");
    backend.execute(apply_req).expect("execute apply");

    {
        let sess_arc = backend.session();
        let sess = sess_arc.lock().expect("lock session");
        assert_eq!(sess.metadata().sky, "empsky_mcp_test");
    }

    let check_res = backend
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
        .expect("check");
    let codes: Vec<&str> = check_res["findings"]
        .as_array()
        .expect("findings array")
        .iter()
        .filter_map(|f| f["code"].as_str())
        .collect();
    assert!(codes.contains(&"fgd_unknown_key"), "codes={codes:?}");
    assert!(codes.contains(&"fgd_unknown_input"), "codes={codes:?}");
    assert!(codes.contains(&"dynamic_light_64p"), "codes={codes:?}");

    let convert_req = parse_tool_call(
        "apply",
        json!({
            "commands": [
                {
                    "cmd": "convert_dynamic_lights",
                    "targets": [],
                    "with_glow_sprite": true
                }
            ]
        })
        .as_object()
        .cloned(),
    )
    .expect("parse convert");
    backend.execute(convert_req).expect("execute convert");

    let check_after = backend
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
        .expect("check after convert");
    let codes_after: Vec<&str> = check_after["findings"]
        .as_array()
        .expect("findings array")
        .iter()
        .filter_map(|f| f["code"].as_str())
        .collect();
    assert!(
        !codes_after.contains(&"dynamic_light_64p"),
        "expected dynamic_light_64p gone: {codes_after:?}"
    );

    assert!(backend.undo_last_agent_step().expect("undo convert"));
    let check_undone = backend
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
    let codes_undone: Vec<&str> = check_undone["findings"]
        .as_array()
        .expect("findings array")
        .iter()
        .filter_map(|f| f["code"].as_str())
        .collect();
    assert!(
        codes_undone.contains(&"dynamic_light_64p"),
        "expected dynamic_light_64p restored: {codes_undone:?}"
    );
}
