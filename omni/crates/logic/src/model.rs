use std::collections::BTreeMap;

use omni_map::Entity;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Single resolved Source Engine Entity I/O edge in `IoGraph`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IoEdge {
    pub from_entity_id: String,
    pub from_name: String,
    pub from_classname: String,
    pub output: String,
    pub target: String,
    pub input: String,
    pub parameter: String,
    pub delay: f64,
    pub refire_count: i32,
    pub resolved_targets: Vec<String>,
    pub is_special_target: bool,
    pub is_broken: bool,
}

/// Outgoing connection whose target matches zero entities in the map.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrokenTargetFinding {
    pub from_entity_id: String,
    pub from_name: String,
    pub output: String,
    pub target: String,
    pub input: String,
}

/// Directed cycle of zero-delay repeating connections that can hang Source Engine at runtime.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZeroDelayCycle {
    pub entity_ids: Vec<String>,
    pub entity_names: Vec<String>,
}

/// Static audit report produced by `IoGraph::audit`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct IoAuditReport {
    pub edge_count: usize,
    pub broken_targets: Vec<BrokenTargetFinding>,
    pub orphan_triggers: Vec<String>,
    pub zero_delay_cycles: Vec<ZeroDelayCycle>,
    pub warnings: Vec<String>,
}

/// One deterministic event recorded during discrete-event I/O simulation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IoTraceEvent {
    pub time_s: f64,
    pub seq: u64,
    pub source_id: String,
    pub source_name: String,
    pub output: String,
    pub target_id: String,
    pub target_name: String,
    pub input: String,
    pub parameter: String,
}

/// Final simulated runtime state for one entity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntitySimState {
    pub entity_id: String,
    pub classname: String,
    pub targetname: String,
    pub killed: bool,
    pub disabled: bool,
    pub received_inputs: u64,
    pub fired_outputs: u64,
    pub state: BTreeMap<String, Value>,
}

/// Deterministic output of `IoSimulator::simulate_trigger` / `simulate_input`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct IoSimResult {
    pub events_fired: usize,
    pub trace: Vec<IoTraceEvent>,
    pub final_states: BTreeMap<String, EntitySimState>,
    pub halted_by_limit: bool,
    pub warnings: Vec<String>,
}

/// Returns the entity's effective Source `targetname` (KV `targetname` case-insensitively,
/// falling back to `entity.name` when `targetname` is absent).
pub fn entity_targetname(entity: &Entity) -> String {
    for (k, v) in &entity.properties {
        if k.eq_ignore_ascii_case("targetname") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return trimmed.to_owned();
            }
        }
    }
    entity
        .name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("")
        .to_owned()
}

/// Returns the entity's display name (`targetname` if non-empty, else `entity.id`).
pub fn entity_display_name(entity: &Entity) -> String {
    let tn = entity_targetname(entity);
    if tn.is_empty() { entity.id.clone() } else { tn }
}

/// Case-insensitive lookup of an entity keyvalue.
pub(crate) fn entity_kv<'a>(entity: &'a Entity, key: &str) -> Option<&'a str> {
    entity
        .properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.as_str())
}

/// Matches a lowercase Source target wildcard pattern (`*` and `?`) against lowercase text.
pub fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}
