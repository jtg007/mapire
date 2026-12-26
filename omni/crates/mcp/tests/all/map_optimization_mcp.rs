//! MCP protocol tests for `optimize_map` (`describe`, `check(focus: "optimization")`,
//! `apply` preview + live + 1-step undo) and strict token budget guards (`<= 4,800` / `<= 1,680`).

use omni_mcp::{LocalSessionBackend, McpBackend, parse_tool_call, tool_definitions};
use omni_session::{Session, StarterOptions, canonical_map_hash};
use serde_json::json;

fn call(backend: &LocalSessionBackend, tool: &str, args: serde_json::Value) -> serde_json::Value {
    let req = parse_tool_call(tool, args.as_object().cloned()).expect("parse tool call");
    backend.execute(req).expect("execute tool call")
}

#[test]
fn mcp_optimization_schema_describe_check_preview_and_undo_within_budgets() {
    let tools = tool_definitions();
    assert_eq!(tools.len(), 8);
    let tools_json = serde_json::to_string(&json!({ "tools": tools })).expect("serialize tools");
    assert!(
        tools_json.len() <= 4_800,
        "tools/list exceeded 4,800 chars: {}",
        tools_json.len()
    );

    let sess = Session::new_from_starter(&StarterOptions::parse("canyon:small").expect("spec"))
        .expect("canyon starter");
    let initial_hash = canonical_map_hash(sess.map());
    let backend = LocalSessionBackend::new(sess);

    // 1. describe(command, "optimize_map")
    let desc = call(
        &backend,
        "describe",
        json!({ "kind": "command", "name": "optimize_map" }),
    );
    let desc_text = serde_json::to_string(&desc).expect("serialize describe");
    assert!(desc_text.contains("full_recommended"));
    assert!(desc_text.contains("place_vertical_hint_curtain"));

    // 2. check(focus: "optimization") stays within <= 1,680 chars and reports VIS/LM fields.
    let chk = call(&backend, "check", json!({ "focus": "optimization" }));
    let chk_text = serde_json::to_string(&chk).expect("serialize check");
    assert!(
        chk_text.len() <= 1_680,
        "check(focus:optimization) exceeded 1,680 chars: {}",
        chk_text.len()
    );
    assert!(chk_text.contains("vis") || chk_text.contains("hidden"));

    // 3. apply(preview: true) does not mutate session.
    let prev = call(
        &backend,
        "apply",
        json!({
            "preview": true,
            "commands": [{ "cmd": "optimize_map", "op": "full_recommended" }]
        }),
    );
    assert_eq!(prev["staged_preview"], json!(true));
    assert!(backend.discard_ghost_preview());
    {
        let arc = backend.session();
        let locked = arc.lock().unwrap();
        assert_eq!(canonical_map_hash(locked.map()), initial_hash);
    }

    // 4. apply(preview: false) mutates cleanly and 1 undo restores exact hash.
    let live = call(
        &backend,
        "apply",
        json!({
            "commands": [{
                "cmd": "optimize_map",
                "op": "place_vertical_hint_curtain",
                "start_xy": [-768.0, 0.0],
                "end_xy": [768.0, 0.0]
            }]
        }),
    );
    assert!(
        live["created_ids"]
            .as_array()
            .is_some_and(|a| !a.is_empty()),
        "expected created vertical curtain: {live}"
    );
    let _ = call(
        &backend,
        "apply",
        json!({ "commands": [{ "cmd": "undo" }] }),
    );
    {
        let arc = backend.session();
        let locked = arc.lock().unwrap();
        assert_eq!(canonical_map_hash(locked.map()), initial_hash);
    }
}
