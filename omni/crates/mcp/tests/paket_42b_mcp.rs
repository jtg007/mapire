use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use omni_mcp::{LocalSessionBackend, McpBackend, ToolRequest, parse_tool_call, tool_definitions};
use omni_session::{Command, DescribeKind, Session};
use serde_json::json;

const BSP_LUMP_COUNT: usize = 64;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn make_temp_dir(label: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("omni_mcp_42b_{label}_{}_{seq}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn build_synthetic_bsp_v20(entity_lump_text: &str) -> Vec<u8> {
    let header_size = 8 + BSP_LUMP_COUNT * 16 + 4;
    let mut ent_bytes = entity_lump_text.as_bytes().to_vec();
    ent_bytes.push(0);

    let mut buf = vec![0u8; header_size];
    buf[0..4].copy_from_slice(b"VBSP");
    buf[4..8].copy_from_slice(&20i32.to_le_bytes());

    let lump0_offset = buf.len() as u32;
    let lump0_len = ent_bytes.len() as u32;
    buf[8..12].copy_from_slice(&lump0_offset.to_le_bytes());
    buf[12..16].copy_from_slice(&lump0_len.to_le_bytes());
    buf.extend_from_slice(&ent_bytes);
    buf
}

#[test]
fn tools_list_budget_and_describe_paket_42b_commands() {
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
    for cmd in ["set_connections", "visgroup_op", "set_cordon"] {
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
    for cmd in ["set_connections", "visgroup_op", "set_cordon"] {
        assert!(
            topics.iter().any(|t| t == cmd),
            "describe(all) missing `{cmd}`"
        );
    }
}

#[test]
fn mcp_apply_42b_commands_and_check_playercount_simulation() {
    let backend = LocalSessionBackend::new(Session::new_empires_starter().expect("starter"));

    let apply_req = parse_tool_call(
        "apply",
        json!({
            "commands": [
                {
                    "cmd": "object",
                    "name": "pc1",
                    "classname": "emp_logic_playercount_listener",
                    "origin": [0, 0, 32],
                    "properties": { "targetname": "pc_listener", "TeamNum": "0" }
                },
                {
                    "cmd": "object",
                    "name": "r1",
                    "classname": "logic_relay",
                    "origin": [64, 0, 32],
                    "properties": { "targetname": "pop_relay" }
                },
                {
                    "cmd": "set_connections",
                    "target": "pc1",
                    "connections": [
                        {
                            "output": "OutValue",
                            "target": "pop_relay",
                            "input": "Trigger",
                            "parameter": "",
                            "delay": 0.0,
                            "refire_count": -1
                        }
                    ]
                },
                {
                    "cmd": "visgroup_op",
                    "op": "create",
                    "name": "Gameplay",
                    "color": [64, 192, 128]
                },
                {
                    "cmd": "set_cordon",
                    "active": true,
                    "min": [-512, -512, -64],
                    "max": [512, 512, 512]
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
        assert!(sess.is_cordon_active());
        assert_eq!(sess.map().visgroups.len(), 1);
    }

    for (pop, expected_param) in [(14, "14"), (64, "64")] {
        let req = parse_tool_call(
            "check",
            json!({
                "sim_players": pop,
                "sim_max_time_s": 5.0
            })
            .as_object()
            .cloned(),
        )
        .expect("parse check");
        let res = backend.execute(req).expect("execute check");
        let check_chars = serde_json::to_string(&res).expect("serialize check").len();
        assert!(
            check_chars <= 1_680,
            "check response with simulation exceeded 1,680 chars (700 tok): {check_chars} ({res})"
        );
        assert_eq!(res["compile_delta"], json!("no_compiled_bsp"));
        let sim = &res["simulation"];
        assert!(sim["events_processed"].as_u64().unwrap_or(0) >= 1);
        assert!(sim["truncated"].is_boolean());
        assert!(sim["warnings"].is_array());
        let trace = sim["trace"].as_array().expect("trace array");
        assert!(
            trace.iter().any(|ev| {
                ev.as_str().is_some_and(|line| {
                    line.contains("OutValue") && line.contains(&format!("({expected_param})"))
                })
            }),
            "pop {pop} trace missing OutValue({expected_param}): {trace:?}"
        );
        let states = sim["states"].as_array().expect("states array");
        assert!(states.len() <= 8 && !states.is_empty());
        assert!(states.iter().all(serde_json::Value::is_string));
    }
}

#[test]
fn mcp_check_simulation_stays_under_budget_and_reports_truncation() {
    let backend = LocalSessionBackend::new(Session::new_empires_starter().expect("starter"));
    let mut cmds = Vec::new();
    for i in 0..14 {
        let name = format!("chain_relay_{i}");
        let connections = if i < 13 {
            json!([{
                "output": "OnTrigger",
                "target": format!("chain_relay_{}", i + 1),
                "input": "Trigger",
                "parameter": "step",
                "delay": 0.05,
                "refire_count": -1
            }])
        } else {
            json!([])
        };
        cmds.push(json!({
            "cmd": "object",
            "name": name,
            "classname": "logic_relay",
            "origin": [i * 16, 0, 64],
            "properties": { "targetname": name },
            "connections": connections
        }));
    }
    let apply_req =
        parse_tool_call("apply", json!({ "commands": cmds }).as_object().cloned()).unwrap();
    backend.execute(apply_req).expect("seed relay chain");

    let check_req = parse_tool_call(
        "check",
        json!({
            "sim_target": "chain_relay_0",
            "sim_output": "OnTrigger",
            "sim_players": 64,
            "sim_max_time_s": 5.0
        })
        .as_object()
        .cloned(),
    )
    .expect("parse check");
    let res = backend.execute(check_req).expect("execute check");
    let check_chars = serde_json::to_string(&res).expect("serialize check").len();
    assert!(
        check_chars <= 1_680,
        "truncated check response exceeded 1,680 chars (700 tok): {check_chars} ({res})"
    );
    let sim = &res["simulation"];
    assert_eq!(sim["truncated"], json!(true));
    assert!(sim["trace_total"].as_u64().unwrap_or(0) > 10);
    assert!(sim["states_total"].as_u64().unwrap_or(0) > 8);
    assert!(sim["trace"].as_array().unwrap().len() <= 10);
    assert!(sim["states"].as_array().unwrap().len() <= 8);
}

#[test]
fn mcp_play_hotpatch_entities_updates_bsp_in_sub_second() {
    let dir = make_temp_dir("hotpatch");
    let bsp_path = dir.join("room.bsp");
    fs::write(
        &bsp_path,
        build_synthetic_bsp_v20("{\n\"classname\" \"worldspawn\"\n}\n"),
    )
    .expect("write bsp");

    let mut session = Session::new_empires_starter().expect("starter");
    session.record_compiled_bsp(bsp_path.clone(), None, None);
    let backend = LocalSessionBackend::new(session);

    let apply_req = parse_tool_call(
        "apply",
        json!({
            "commands": [
                {
                    "cmd": "object",
                    "name": "mcp_relay",
                    "classname": "logic_relay",
                    "origin": [0, 0, 64],
                    "properties": { "targetname": "mcp_hotpatch_target" }
                }
            ]
        })
        .as_object()
        .cloned(),
    )
    .expect("parse apply");
    backend.execute(apply_req).expect("execute apply");

    let play_req = parse_tool_call(
        "play",
        json!({
            "hotpatch_entities": true,
            "launch": false
        })
        .as_object()
        .cloned(),
    )
    .expect("parse play hotpatch");
    let res = backend.execute(play_req).expect("execute play hotpatch");
    assert_eq!(res["success"], json!(true));
    assert_eq!(res["hotpatched"], json!(true));
    assert!(res["entities_patched"].as_u64().unwrap_or(0) >= 1);
    assert!(res["hotpatch_ms"].as_u64().unwrap_or(u64::MAX) < 1_000);

    let patched_bytes = fs::read(&bsp_path).expect("read bsp");
    let patched_text = String::from_utf8_lossy(&patched_bytes);
    assert!(patched_text.contains("mcp_hotpatch_target"));

    let check_req = parse_tool_call("check", json!({}).as_object().cloned()).expect("parse check");
    let check_res = backend.execute(check_req).expect("execute check");
    assert_eq!(
        check_res["compile_delta"],
        json!("entities_only_hotpatch_ready")
    );

    let _ = fs::remove_dir_all(&dir);
}
