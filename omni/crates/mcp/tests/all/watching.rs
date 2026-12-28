//! The window asks what the agent is doing while the agent works.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;
use std::thread::{sleep, spawn};
use std::time::Duration;

use omni_mcp::{LocalSessionBackend, McpBackend, parse_tool_call};
use omni_session::Session;
use serde_json::json;

/// Both sides once waited for each other forever and the window froze.
#[test]
fn watching_the_agent_never_blocks_it() {
    let backend = Arc::new(LocalSessionBackend::new(Session::new_in_memory()));
    let done = Arc::new(AtomicBool::new(false));
    let (finished, wait) = channel();

    let (watched, stop) = (Arc::clone(&backend), Arc::clone(&done));
    let window = spawn(move || {
        let mut seen = Vec::new();
        while !stop.load(Ordering::Acquire) {
            let _ = watched.agent_activity();
            seen.extend(watched.take_agent_steps());
            seen.extend(watched.current_step());
            let _ = watched.undo_last_agent_step();
        }
        seen
    });
    let tell = finished.clone();
    spawn(move || {
        for i in 0..150 {
            let args = json!({"doing": "Houses", "commands": [
                {"cmd": "block", "name": format!("house{i}"), "origin": [0, 0, 0],
                 "size": [64, 64, 64]}]});
            let request = parse_tool_call("apply", args.as_object().cloned()).unwrap();
            backend.execute(request).unwrap();
            sleep(Duration::from_micros(200));
        }
        done.store(true, Ordering::Release);
        tell.send(window.join().unwrap()).unwrap();
    });
    let seen = wait
        .recv_timeout(Duration::from_secs(60))
        .expect("window and agent wait for each other");
    assert!(seen.iter().any(|step| step.doing == "Houses"));
}
