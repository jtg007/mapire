use omni_mcp::{LocalSessionBackend, McpBackend, ToolRequest, parse_tool_call, tool_definitions};
use omni_session::{Command, DescribeKind, Session};
use serde_json::json;

#[test]
fn tools_list_budget_and_describe_paket_43a_commands() {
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
    assert!(
        apply_desc.contains("paste_special"),
        "apply description missing `paste_special`: {apply_desc}"
    );

    let backend = LocalSessionBackend::new(Session::new_in_memory());
    for cmd in ["paste_special", "stamp_subtree"] {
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
    for cmd in ["paste_special", "stamp_subtree"] {
        assert!(
            topics.iter().any(|t| t == cmd),
            "describe(all) missing `{cmd}`"
        );
    }
}

#[test]
fn mcp_apply_radial_array_renumbers_io_chains_in_one_undo_step() {
    let backend = LocalSessionBackend::new(Session::new_in_memory());

    let seed_req = parse_tool_call(
        "apply",
        json!({
            "commands": [
                {
                    "cmd": "object",
                    "name": "relay_01",
                    "classname": "logic_relay",
                    "origin": [128, 0, 32],
                    "properties": { "targetname": "relay_01" },
                    "connections": [
                        {
                            "output": "OnTrigger",
                            "target": "door_01",
                            "input": "Open",
                            "parameter": "",
                            "delay": 0.0,
                            "refire_count": -1
                        }
                    ]
                },
                {
                    "cmd": "object",
                    "name": "door_01",
                    "classname": "func_door",
                    "origin": [160, 0, 32],
                    "properties": { "targetname": "door_01" }
                }
            ]
        })
        .as_object()
        .cloned(),
    )
    .expect("parse seed");
    backend.execute(seed_req).expect("seed entities");

    let array_req = parse_tool_call(
        "apply",
        json!({
            "commands": [
                {
                    "cmd": "paste_special",
                    "targets": ["relay_01", "door_01"],
                    "mode": "radial",
                    "count": 3,
                    "pivot": [0, 0, 0],
                    "total_angle_deg": 360.0,
                    "rotate_items": true,
                    "height_step_hu": 0.0,
                    "auto_number_names": true
                }
            ]
        })
        .as_object()
        .cloned(),
    )
    .expect("parse paste_special");
    backend.execute(array_req).expect("execute radial array");

    {
        let arc = backend.session();
        let sess = arc.lock().expect("lock session");
        assert_eq!(sess.map().entities.len(), 8);

        let mut chains: Vec<(String, String)> = sess
            .map()
            .entities
            .iter()
            .filter(|e| e.classname == "logic_relay")
            .map(|e| {
                let tn = e.properties["targetname"].clone();
                let tgt = e.connections[0].target.clone();
                (tn, tgt)
            })
            .collect();
        chains.sort();
        assert_eq!(
            chains,
            vec![
                ("relay_01".to_owned(), "door_01".to_owned()),
                ("relay_02".to_owned(), "door_02".to_owned()),
                ("relay_03".to_owned(), "door_03".to_owned()),
                ("relay_04".to_owned(), "door_04".to_owned()),
            ]
        );
    }

    // 1-step undo restores original 2 entities.
    let undo_req = parse_tool_call(
        "apply",
        json!({ "commands": [{ "cmd": "undo", "steps": 1 }] })
            .as_object()
            .cloned(),
    )
    .expect("parse undo");
    backend.execute(undo_req).expect("execute undo");

    let arc = backend.session();
    let sess = arc.lock().expect("lock session");
    assert_eq!(sess.map().entities.len(), 2);
}
