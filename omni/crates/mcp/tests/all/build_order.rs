//! An agent that builds a whole map is led from the idea to the finish.

use omni_mcp::{LocalSessionBackend, McpBackend, parse_tool_call, tool_definitions};
use omni_session::Session;
use serde_json::{Value, json};

fn call(backend: &LocalSessionBackend, tool: &str, args: Value) -> Value {
    let req = parse_tool_call(tool, args.as_object().cloned()).expect("parse tool call");
    backend.execute(req).expect("execute tool call")
}

fn apply(backend: &LocalSessionBackend, commands: Value) -> Value {
    call(backend, "apply", json!({ "commands": commands }))
}

fn stage(answer: &Value) -> &str {
    answer["build_order"]["stage"].as_str().unwrap_or("none")
}

fn new_map() -> LocalSessionBackend {
    let backend = LocalSessionBackend::new(Session::new_in_memory());
    let made = call(
        &backend,
        "file",
        json!({"op": "new_empires", "starter": "flat:small:noon:1"}),
    );
    assert_eq!(stage(&made), "1/6 idea", "{made}");
    backend
}

const IDEA: &str = "Whoever presses the button first opens the only gate.";

fn button(delay: f64) -> Value {
    json!({"cmd": "object", "name": "gate_button", "classname": "logic_relay",
        "origin": [0, 0, 64], "properties": {"targetname": "gate_button"},
        "connections": [{"output": "OnTrigger", "target": "gate_relay", "input": "Trigger",
            "parameter": "", "delay": delay, "refire_count": -1}]})
}

#[test]
fn the_core_comes_before_everything_else() {
    let backend = new_map();
    let noted = apply(&backend, json!([{"cmd": "map_plan", "idea": IDEA}]));
    assert_eq!(stage(&noted), "2/6 core");

    // The core has to exist, and what it calls has to exist too.
    let planned = apply(
        &backend,
        json!([button(0.0), {"cmd": "map_plan", "core": ["gate_button", "gate"]}]),
    );
    assert_eq!(stage(&planned), "2/6 core");
    let missing = planned["build_order"]["missing"].to_string();
    assert!(missing.contains("no object is named gate\""), "{missing}");
    assert!(missing.contains("gate_relay"), "{missing}");

    let built = apply(
        &backend,
        json!([
            {"cmd": "object", "name": "gate_relay", "classname": "logic_relay",
                "origin": [0, 0, 96], "properties": {"targetname": "gate_relay"}},
            {"cmd": "map_plan", "core": ["gate_button", "gate_relay"]}
        ]),
    );
    assert_eq!(stage(&built), "3/6 core test", "{built}");
    let tested = json!([{"cmd": "map_plan", "tested": "Both teams opened the gate in the game."}]);
    assert_eq!(stage(&apply(&backend, tested)), "4/6 ground plan");

    // The starter map has bases already, but nobody has thought about them yet.
    let layout =
        json!([{"cmd": "map_plan", "layout": "Both bases have the same way to the gate."}]);
    let planned = apply(&backend, layout);
    assert_eq!(stage(&planned), "5/6 looks", "{planned}");
    let missing = planned["build_order"]["missing"].to_string();
    assert!(missing.contains("env_soundscape"), "{missing}");
}

#[test]
fn a_changed_core_is_tested_again_but_not_a_moved_one() {
    let backend = new_map();
    let relay = json!({"cmd": "object", "name": "gate_relay", "classname": "logic_relay",
        "origin": [0, 0, 96], "properties": {"targetname": "gate_relay"}});
    apply(
        &backend,
        json!([relay, button(0.0), {"cmd": "map_plan", "idea": IDEA, "core": ["gate_button"]},
            {"cmd": "map_plan", "tested": "The gate opened for both teams."}]),
    );
    let now = |backend: &LocalSessionBackend| {
        let seen = call(backend, "overview", json!({}));
        stage(&seen).to_owned()
    };
    assert_eq!(now(&backend), "4/6 ground plan");
    apply(
        &backend,
        json!([{"cmd": "move", "target": "gate_button", "delta": [64, 0, 0]}]),
    );
    assert_eq!(now(&backend), "4/6 ground plan", "moving keeps the test");
    apply(
        &backend,
        json!([{"cmd": "set", "target": "gate_button", "properties": {"StartDisabled": "1"}}]),
    );
    assert_eq!(now(&backend), "3/6 core test", "another behaviour does not");
}

#[test]
fn scenery_too_early_is_pointed_out_but_still_done() {
    let backend = new_map();
    let fx = json!([{"cmd": "apply_atmosphere_finish", "config": {"min_exposure": 0.8}}]);
    let early = apply(&backend, fx.clone());
    let note = early["too_early"].as_str().expect("note");
    assert!(note.contains("1/6 idea"), "{note}");
    assert!(
        early["created_ids"]
            .as_array()
            .is_some_and(|c| !c.is_empty()),
        "nothing is forbidden"
    );

    let off = apply(&backend, json!([{"cmd": "map_plan", "off": true}]));
    assert_eq!(stage(&off), "none");
    let later = apply(&backend, fx);
    assert!(later.get("too_early").is_none(), "{later}");
}

#[test]
fn maps_that_exist_already_are_left_alone() {
    let backend = LocalSessionBackend::new(Session::new_empires_starter().expect("starter"));
    let seen = call(&backend, "overview", json!({}));
    assert!(seen.get("build_order").is_none(), "{seen}");
}

#[test]
fn a_plan_survives_saving_and_never_reaches_the_export() {
    let dir = std::env::temp_dir().join(format!("mapire_build_order_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let project = dir.join("wager.mapire");
    let mut session = Session::new_in(&project).expect("project");
    session
        .apply_json(&json!([{"cmd": "map_plan", "idea": IDEA}]))
        .expect("plan");
    assert!(session.dirty());
    session.save().expect("save");
    let vmf = dir.join("wager.vmf");
    session.export_vmf(&vmf).expect("export");
    drop(session);
    let text = std::fs::read_to_string(&vmf).expect("vmf");
    assert!(!text.contains("only gate"));
    let again = Session::open(&project).expect("open");
    assert_eq!(again.map_plan().map(|p| p.idea.as_str()), Some(IDEA));
    drop(again);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_vague_plan_is_refused_with_the_right_shape() {
    let backend = new_map();
    let commands = json!({"commands": [{"cmd": "map_plan", "idea": "fun"}]});
    let req = parse_tool_call("apply", commands.as_object().cloned()).expect("parse");
    let error = backend.execute(req).expect_err("too short").to_string();
    assert!(error.contains("whole sentence"), "{error}");
    assert_eq!(tool_definitions().len(), 8);
}
