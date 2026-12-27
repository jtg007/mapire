//! MCP regression tests for Secret-Weapon commands (`setup_skybox_sync`, `setup_portal_pair`),
//! FGD entity `describe`, 1-step Undo, and strict `tools/list` JSON budget (`<= 7,200` chars).

use omni_mcp::{LocalSessionBackend, McpBackend, parse_tool_call, tool_definitions};
use omni_session::{Session, StarterOptions, canonical_map_hash};
use serde_json::json;

fn call(backend: &LocalSessionBackend, tool: &str, args: serde_json::Value) -> serde_json::Value {
    let req = parse_tool_call(tool, args.as_object().cloned()).expect("parse tool call");
    backend.execute(req).expect("execute tool call")
}

#[test]
fn mcp_secret_weapons_describe_apply_undo_and_budget() {
    let tools = tool_definitions();
    assert_eq!(tools.len(), 8);
    let tools_json = serde_json::to_string(&json!({ "tools": tools })).expect("serialize tools");
    assert!(
        tools_json.len() <= 7_200,
        "tools/list exceeded 7,200 chars: {}",
        tools_json.len()
    );

    let sess = Session::new_from_starter(&StarterOptions::parse("canyon:small").expect("spec"))
        .expect("canyon starter");
    let initial_hash = canonical_map_hash(sess.map());
    let backend = LocalSessionBackend::new(sess);

    // 1. describe(command, "all") lists both new commands
    let all_cmds = call(
        &backend,
        "describe",
        json!({ "kind": "command", "name": "all" }),
    );
    let topics: Vec<String> = all_cmds["topics"]
        .as_array()
        .expect("topics array")
        .iter()
        .filter_map(|v| v.as_str().map(str::to_owned))
        .collect();
    assert!(topics.iter().any(|t| t == "setup_skybox_sync"));
    assert!(topics.iter().any(|t| t == "setup_portal_pair"));

    // 2. describe individual commands
    let d_sky = call(
        &backend,
        "describe",
        json!({ "kind": "command", "name": "setup_skybox_sync" }),
    );
    let d_sky_txt = serde_json::to_string(&d_sky).expect("serialize");
    assert!(d_sky_txt.contains("measure_target"));
    assert!(d_sky_txt.contains("ensure_sky_camera"));

    let d_portal = call(
        &backend,
        "describe",
        json!({ "kind": "command", "name": "setup_portal_pair" }),
    );
    let d_portal_txt = serde_json::to_string(&d_portal).expect("serialize");
    assert!(d_portal_txt.contains("chassis_filter"));
    assert!(d_portal_txt.contains("low_g_cushion_b"));

    // 3. describe secret-weapon built-in FGD entities
    for cls in [
        "trigger_vphysics_motion",
        "emp_filter_activator_chassisname",
        "water_lod_control",
        "logic_measure_movement",
        "color_correction",
        "func_water_analog",
        "momentary_rot_button",
        "material_modify_control",
    ] {
        let d_ent = call(
            &backend,
            "describe",
            json!({ "kind": "entity", "name": cls }),
        );
        assert_eq!(d_ent["name"].as_str(), Some(cls), "describe entity {cls}");
    }

    // 4. apply setup_skybox_sync (preview + live + 1-step undo)
    let sky_cmd = json!({
        "cmd": "setup_skybox_sync",
        "name": "sky_sync_test",
        "measure_target": "world_rig",
        "measure_reference": [0.0, 0.0, 0.0],
        "target": "sky_rig",
        "target_reference": [0.0, 0.0, 8192.0],
        "scale": 0.0625,
        "ensure_sky_camera": true
    });
    let prev = call(
        &backend,
        "apply",
        json!({ "preview": true, "commands": [sky_cmd.clone()] }),
    );
    assert_eq!(prev["staged_preview"], json!(true));
    assert!(backend.discard_ghost_preview());

    let live_sky = call(&backend, "apply", json!({ "commands": [sky_cmd] }));
    assert!(
        live_sky["created_ids"]
            .as_array()
            .is_some_and(|a| a.len() >= 3),
        "expected >= 3 created entities: {live_sky}"
    );
    let _ = call(
        &backend,
        "apply",
        json!({ "commands": [{ "cmd": "undo" }] }),
    );
    assert_eq!(
        canonical_map_hash(backend.session().lock().unwrap().map()),
        initial_hash
    );

    // 5. apply setup_portal_pair (live + 1-step undo)
    let portal_cmd = json!({
        "cmd": "setup_portal_pair",
        "name": "rift_mcp",
        "side_a": [-1024.0, 0.0, 128.0],
        "side_b": [1024.0, 0.0, 128.0],
        "yaw_a": 0.0,
        "yaw_b": 180.0,
        "chassis_filter": ["NF Aty Tank", "Imperial Heavy Tank"],
        "exit_apron_restrict": true,
        "low_g_cushion_b": true
    });
    let live_portal = call(&backend, "apply", json!({ "commands": [portal_cmd] }));
    assert!(
        live_portal["created_ids"]
            .as_array()
            .is_some_and(|a| a.len() >= 6),
        "expected >= 6 created portal entities: {live_portal}"
    );
    let _ = call(
        &backend,
        "apply",
        json!({ "commands": [{ "cmd": "undo" }] }),
    );
    assert_eq!(
        canonical_map_hash(backend.session().lock().unwrap().map()),
        initial_hash
    );
}
