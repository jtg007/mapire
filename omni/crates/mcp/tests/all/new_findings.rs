//! The agent learns about problems of its own step without asking.

use omni_mcp::{LocalSessionBackend, McpBackend, parse_tool_call};
use omni_session::Session;
use serde_json::{Value, json};

fn call(backend: &LocalSessionBackend, tool: &str, args: Value) -> Value {
    backend
        .execute(parse_tool_call(tool, args.as_object().cloned()).unwrap())
        .unwrap()
}

fn codes(answer: &Value) -> Vec<&str> {
    let list = answer["new_findings"].as_array();
    list.into_iter()
        .flatten()
        .filter_map(|f| f["code"].as_str())
        .collect()
}

#[test]
fn apply_tells_new_problems_once_and_when_they_are_gone() {
    let backend = LocalSessionBackend::new(Session::new_in_memory());
    let door = json!({"commands": [
        {"cmd": "object", "classname": "logic_relay", "name": "exit", "origin": [0, 0, 0]},
        {"cmd": "object", "classname": "logic_relay", "name": "start", "origin": [64, 0, 0],
         "connections": [{"output": "OnTrigger", "target": "exit", "input": "Trigger"}]},
    ]});
    let first = call(&backend, "apply", door);
    assert!(!codes(&first).contains(&"io_broken"), "{first}");

    let delete = json!({"commands": [{"cmd": "delete", "target": "exit"}]});
    let mut ghost = delete.clone();
    ghost["preview"] = json!(true);
    let ghost = call(&backend, "apply", ghost);
    assert!(codes(&ghost).contains(&"io_broken"), "{ghost}");
    let gone = call(&backend, "apply", delete);
    assert!(codes(&gone).contains(&"io_broken"), "{gone}");

    // Old problems are not repeated with every step.
    let more = json!({"commands": [
        {"cmd": "object", "classname": "logic_auto", "origin": [128, 0, 0]},
    ]});
    let more = call(&backend, "apply", more);
    assert!(!codes(&more).contains(&"io_broken"), "{more}");

    let back = json!({"commands": [{"cmd": "undo"}, {"cmd": "undo"}]});
    let back = call(&backend, "apply", back);
    let solved = back["solved_findings"].as_array().expect("solved");
    assert!(solved.contains(&json!("io_broken")), "{back}");
}

#[test]
fn a_file_that_is_no_map_is_refused_and_the_open_project_stays() {
    let backend = LocalSessionBackend::new(Session::new_empires_starter().unwrap());
    let before = call(&backend, "overview", json!({}))["blocks"].clone();
    let file = std::env::temp_dir().join(format!("emp_no_map_{}.bsp", std::process::id()));
    std::fs::write(&file, b"this is not a map").unwrap();
    let rescue = json!({"op": "rescue", "path": file.to_string_lossy()});
    let rescue = parse_tool_call("file", rescue.as_object().cloned()).unwrap();
    let error = backend.execute(rescue).unwrap_err().to_string();
    let _ = std::fs::remove_file(&file);
    assert!(error.contains("emp_no_map"), "{error}");
    assert_eq!(call(&backend, "overview", json!({}))["blocks"], before);
}
