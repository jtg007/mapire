use omni_mcp::{LocalSessionBackend, McpBackend, ToolRequest, parse_tool_call, tool_definitions};
use omni_session::{Command, DescribeKind, Session};
use serde_json::json;

#[test]
fn tools_list_budget_and_describe_all_paket_4b_commands() {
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
    for cmd in ["arch_shape", "polygon_block", "build_recipe"] {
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
    for cmd in ["arch_shape", "polygon_block", "build_recipe"] {
        assert!(
            topics.iter().any(|t| t == cmd),
            "describe(all) missing `{cmd}`"
        );
    }
}

#[test]
fn mcp_apply_and_check_all_paket_4b_commands() {
    let backend = LocalSessionBackend::new(Session::new_in_memory());

    let apply_req = parse_tool_call(
        "apply",
        json!({
            "commands": [
                {
                    "cmd": "arch_shape",
                    "name": "mcp_stairs",
                    "origin": [-400, 0, 0],
                    "shape": "stairs",
                    "width_hu": 128,
                    "length_hu": 256,
                    "height_hu": 128,
                    "step_count": 8,
                    "auto_player_clip": true,
                    "tie_to_detail": true
                },
                {
                    "cmd": "polygon_block",
                    "name": "mcp_poly",
                    "points_xy": [
                        [0, 0],
                        [192, 16],
                        [176, 80],
                        [64, 64],
                        [48, 192],
                        [-16, 176]
                    ],
                    "z_min": 0,
                    "z_max": 32,
                    "material": "CONCRETE/CONCRETEFLOOR001A"
                },
                {
                    "cmd": "build_recipe",
                    "name": "mcp_gate",
                    "recipe": "mountain_tunnel_blast_gate",
                    "origin": [600, 0, 0],
                    "yaw_deg": 0,
                    "width_hu": 320,
                    "length_hu": 320,
                    "height_hu": 256
                }
            ]
        })
        .as_object()
        .cloned(),
    )
    .expect("parse apply request");

    let res = backend
        .execute(apply_req)
        .expect("execute paket 4.1b apply");
    assert_eq!(res["undo_depth"], json!(1));
    assert!(
        res["created_ids"].as_array().is_some_and(|a| !a.is_empty()),
        "expected created_ids: {res}"
    );

    // Inspect session state for TOOLSPLAYERCLIP and concave polygon decomposition.
    {
        let sess_arc = backend.session();
        let sess = sess_arc.lock().expect("lock session");
        let clip_block = sess
            .map()
            .blocks
            .iter()
            .find(|b| b.name.as_deref() == Some("mcp_stairs_playerclip"))
            .expect("stairs playerclip must exist in worldspawn");
        assert!(
            clip_block
                .faces
                .iter()
                .any(|f| f.material.eq_ignore_ascii_case("TOOLS/TOOLSPLAYERCLIP")),
            "expected TOOLS/TOOLSPLAYERCLIP on mcp_stairs_playerclip"
        );

        let poly_parts = sess
            .map()
            .blocks
            .iter()
            .filter(|b| b.name.as_deref().is_some_and(|n| n.starts_with("mcp_poly")))
            .count();
        assert!(
            poly_parts >= 2,
            "concave polygon must decompose into >= 2 convex blocks, got {poly_parts}"
        );
    }

    // Check tool confirms 0 broken I/O targets on the blast gate relay -> doors wiring.
    let check_req = parse_tool_call("check", json!({}).as_object().cloned()).expect("parse check");
    let check = backend.execute(check_req).expect("execute check");
    assert_eq!(
        check["io_broken"],
        json!(0),
        "expected 0 broken I/O targets: {check}"
    );
    assert!(
        check["io_edges"].as_u64().is_some_and(|n| n >= 2),
        "expected >= 2 I/O edges from blast gate: {check}"
    );

    // Undo cleanly reverts the entire MCP apply batch in 1 step.
    assert!(backend.undo_last_agent_step().expect("undo apply batch"));
    let overview = backend
        .execute(ToolRequest::Overview)
        .expect("overview after undo");
    assert_eq!(overview["blocks"], json!(0));
    assert_eq!(overview["entities"], json!(0));
}
