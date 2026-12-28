//! `find` shows and searches connections and finds things near a spot.

use omni_session::{FindQuery, Session, parse_commands_json};

fn session() -> (std::path::PathBuf, Session) {
    let dir = std::env::temp_dir().join(format!("omni_find_io_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut session = Session::new_in(&dir).unwrap();
    let commands = parse_commands_json(&serde_json::json!([
        {"cmd":"object","classname":"logic_relay","name":"start","origin":[0,0,0],
         "connections":[{"output":"OnTrigger","target":"gate","input":"Open"}]},
        {"cmd":"object","classname":"func_door","name":"gate","origin":[300,0,0]},
        {"cmd":"object","classname":"light","name":"lamp","origin":[3000,0,0]}
    ]))
    .unwrap();
    session.apply(&commands).unwrap();
    (dir, session)
}

fn query(value: serde_json::Value) -> FindQuery {
    serde_json::from_value(value).unwrap()
}

#[test]
fn find_shows_connections_and_near_things() {
    let (dir, session) = session();
    let find = |v| serde_json::to_value(session.find(&query(v))).unwrap();
    let start = find(serde_json::json!({"id":"start"}));
    assert_eq!(start["items"][0]["connections"][0]["target"], "gate");
    let gate = find(serde_json::json!({"id":"gate"}));
    let caller = gate["items"][0]["called_by"][0].as_str().unwrap();
    assert!(caller.starts_with("start.OnTrigger"), "{caller}");

    let by_input = find(serde_json::json!({"q":"gate"}));
    assert_eq!(by_input["total"], 2, "the door and what opens it");

    let near = find(serde_json::json!({"at":[10,0,0]}));
    assert_eq!(near["total"], 2, "{near}");
    assert_eq!(near["items"][0]["name"], "start");
    let _ = std::fs::remove_dir_all(&dir);
}
