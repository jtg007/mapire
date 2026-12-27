//! Pure-domain Source Engine Entity I/O graph and deterministic discrete-event logic simulator.
//!
//! `omni-logic` has zero filesystem access and depends only on `omni-map` within the workspace.

mod graph;
mod handlers;
mod handlers_empires;
mod handlers_extra;
mod handlers_secret_weapons;
mod model;
mod sim_queue;
mod sim_runner;
mod sim_scenario;
mod sim_util;
mod simulator;
mod state;
mod state_snapshot;

pub use graph::IoGraph;
pub use model::{
    BrokenTargetFinding, EntitySimState, IoAuditReport, IoEdge, IoSimResult, IoTraceEvent,
    ZeroDelayCycle, entity_display_name, entity_targetname, wildcard_match,
};
pub use sim_scenario::{EmpiresSimScenario, PopulationPreset, ResearchSimEvent};
pub use simulator::{DEFAULT_MAX_EVENTS, IoSimulator};

use omni_map::Map;

/// Convenience helper building `IoGraph::from_map(map)` and returning its static `IoAuditReport`.
pub fn audit_io_logic(map: &Map) -> IoAuditReport {
    IoGraph::from_map(map).audit(map)
}

/// Convenience helper initializing `IoSimulator::new(map)` and running `simulate_trigger`.
pub fn simulate_io_trigger(
    map: &Map,
    target_name: &str,
    output: &str,
    max_time_s: f64,
) -> IoSimResult {
    let mut sim = IoSimulator::new(map);
    sim.simulate_trigger(target_name, output, max_time_s)
}

/// Convenience helper initializing `IoSimulator::new(map).with_scenario(scenario)` and running
/// `simulate_empires_scenario` (plus an optional `(target_name, output)` stimulus at `t = 0`).
pub fn simulate_io_with_scenario(
    map: &Map,
    target_name: Option<&str>,
    output: Option<&str>,
    scenario: EmpiresSimScenario,
    max_time_s: f64,
) -> IoSimResult {
    let mut sim = IoSimulator::new(map).with_scenario(scenario);
    sim.simulate_empires_scenario_inner(target_name, output, max_time_s)
}
