use omni_mcp::{LocalSessionBackend, McpBackend, ToolRequest, parse_tool_call, tool_definitions};
use omni_session::{
    Command, DescribeKind, MAX_SOURCE_LUXELS_PER_FACE, Session, evaluate_face_uv,
    face_luxel_dimensions,
};
use serde_json::json;

#[test]
fn tools_list_budget_and_describe_all_paket_4c_commands() {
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
    for cmd in ["face_edit", "wrap_face_uv", "surface_op"] {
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
    for cmd in ["face_edit", "wrap_face_uv", "surface_op"] {
        assert!(
            topics.iter().any(|t| t == cmd),
            "describe(all) missing `{cmd}`"
        );
    }
}

#[test]
fn mcp_apply_all_paket_4c_commands_end_to_end() {
    let backend = LocalSessionBackend::new(Session::new_in_memory());

    let apply_req = parse_tool_call(
        "apply",
        json!({
            "commands": [
                {
                    "cmd": "block",
                    "name": "mega_floor",
                    "origin": [0, 0, -32],
                    "size": [4096, 4096, 32],
                    "material": "CONCRETE/FLOOR01"
                },
                {
                    "cmd": "block",
                    "name": "corner_blk",
                    "origin": [0, 0, 0],
                    "size": [128, 64, 128],
                    "material": "DEV/DEV_MEASUREWALL01A"
                },
                {
                    "cmd": "face_edit",
                    "targets": [{"target": "mega_floor", "face": "top"}],
                    "align": "face",
                    "u_scale": 0.25,
                    "v_scale": 0.25,
                    "lightmap_scale": 4,
                    "smoothing_groups": 2,
                    "tex_size": [256, 256]
                },
                {
                    "cmd": "face_edit",
                    "targets": [{"target": "corner_blk", "face": "north"}],
                    "u_offset": 17.5,
                    "v_offset": -4.25,
                    "u_scale": 0.25,
                    "v_scale": 0.5,
                    "lightmap_scale": 8
                },
                {
                    "cmd": "wrap_face_uv",
                    "source": {"target": "corner_blk", "face": "north"},
                    "target": {"target": "corner_blk", "face": "east"},
                    "planar": false
                },
                {
                    "cmd": "surface_op",
                    "op": "optimize_lightmaps64p"
                }
            ]
        })
        .as_object()
        .cloned(),
    )
    .expect("parse apply request");

    let res = backend
        .execute(apply_req)
        .expect("execute paket 4.1c apply");
    assert_eq!(res["undo_depth"], json!(1));

    {
        let sess_arc = backend.session();
        let sess = sess_arc.lock().expect("lock session");

        // Verify corner wrap UV continuity < 1e-6 along shared edge (x=128, y=64, z in [0, 128]).
        let blk = sess
            .map()
            .blocks
            .iter()
            .find(|b| b.name.as_deref() == Some("corner_blk"))
            .expect("corner_blk");
        let rec = blk.reconstruct().expect("reconstruct corner_blk");
        let north_idx = blk
            .faces
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.plane.normal.y.total_cmp(&b.1.plane.normal.y))
            .expect("north face")
            .0;
        let east_idx = blk
            .faces
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.plane.normal.x.total_cmp(&b.1.plane.normal.x))
            .expect("east face")
            .0;
        let north = &blk.faces[north_idx];
        let east = &blk.faces[east_idx];
        let shared_pts: Vec<_> = rec
            .faces
            .iter()
            .find(|rf| rf.face_index == north_idx)
            .expect("north verts")
            .vertices
            .iter()
            .filter(|v| (v.x - 128.0).abs() < 1e-4 && (v.y - 64.0).abs() < 1e-4)
            .copied()
            .collect();
        assert!(
            shared_pts.len() >= 2,
            "expected shared corner edge vertices"
        );
        for pt in shared_pts {
            let [su, sv] = evaluate_face_uv(north, pt, [256.0, 256.0]);
            let [du, dv] = evaluate_face_uv(east, pt, [256.0, 256.0]);
            assert!(
                (su - du).abs() < 1e-6 && (sv - dv).abs() < 1e-6,
                "corner UV mismatch at {pt:?}: ({su}, {sv}) vs ({du}, {dv})"
            );
        }

        // Verify OptimizeLightmaps64p keeps EVERY face <= 126 luxels.
        for block in &sess.map().blocks {
            let rec = block.reconstruct().expect("reconstruct");
            for rf in &rec.faces {
                let face = &block.faces[rf.face_index];
                let (lu, lv) = face_luxel_dimensions(face, &rf.vertices);
                assert!(
                    lu <= MAX_SOURCE_LUXELS_PER_FACE && lv <= MAX_SOURCE_LUXELS_PER_FACE,
                    "face {:?}#{} exceeded 126 luxels: ({lu:.2}, {lv:.2})",
                    block.name,
                    rf.face_index
                );
            }
        }
    }

    // Undo cleanly reverts the entire MCP apply batch in 1 step.
    assert!(backend.undo_last_agent_step().expect("undo apply batch"));
    let overview = backend
        .execute(ToolRequest::Overview)
        .expect("overview after undo");
    assert_eq!(overview["blocks"], json!(0));
}
