use std::collections::{BTreeMap, BTreeSet};

use omni_map::Map;

use crate::graph::runtime_targetnames;
use crate::model::IoSimResult;
use crate::sim_queue::{EventKind, QueuedEvent, enqueue, resolve_target_indices};
use crate::sim_scenario::{EmpiresRuntime, EmpiresSimScenario};
use crate::sim_util::secs_to_us;
use crate::state::{ClassState, RuntimeEntity};

/// Default upper bound on processed events per simulation run (prevents infinite-loop hangs).
pub const DEFAULT_MAX_EVENTS: usize = 10_000;

pub(crate) const DRAIN_TICK_US: u64 = 1_000_000;

/// Deterministic discrete-event Source Engine Entity I/O simulator.
///
/// Uses a `BTreeSet` ordered strictly by `(timestamp_micros: u64, seq: u64)` so execution
/// traces and final entity states are bit-identical across Linux and Windows.
#[derive(Debug, Clone)]
pub struct IoSimulator {
    pub(crate) entities: Vec<RuntimeEntity>,
    pub(crate) id_to_idx: BTreeMap<String, usize>,
    /// Names given out by `AddOutput targetname ...` while the game runs.
    pub(crate) runtime_names: BTreeSet<String>,
    pub(crate) max_events: usize,
    pub(crate) scenario: EmpiresSimScenario,
    pub(crate) runtime: EmpiresRuntime,
}

impl IoSimulator {
    /// Initializes simulator runtime states from `map` using default 32p Empires scenario state.
    pub fn new(map: &Map) -> Self {
        let mut entities = Vec::with_capacity(map.entities.len());
        let mut id_to_idx = BTreeMap::new();
        for ent in &map.entities {
            let idx = entities.len();
            id_to_idx.insert(ent.id.clone(), idx);
            entities.push(RuntimeEntity::from_map_entity(ent, idx));
        }
        let scenario = EmpiresSimScenario::default();
        let runtime = EmpiresRuntime::from_scenario(&scenario);
        Self {
            entities,
            id_to_idx,
            runtime_names: runtime_targetnames(map),
            max_events: DEFAULT_MAX_EVENTS,
            scenario,
            runtime,
        }
    }

    /// Overrides the maximum event cap (clamped to `1..=100_000`).
    pub fn with_max_events(mut self, max_events: usize) -> Self {
        self.max_events = max_events.clamp(1, 100_000);
        self
    }

    /// Configures Empires match population, resources, tickets, and scripted research events.
    pub fn with_scenario(mut self, scenario: EmpiresSimScenario) -> Self {
        self.runtime = EmpiresRuntime::from_scenario(&scenario);
        self.scenario = scenario;
        self
    }

    /// Simulates firing `output` (or delivering an input name such as `"Press"` / `"Open"` /
    /// `"Trigger"` / `"StartTouch"` / `"Capture"`) on entities matching `target_name` up to
    /// `max_time_s` seconds.
    pub fn simulate_trigger(
        &mut self,
        target_name: &str,
        output: &str,
        max_time_s: f64,
    ) -> IoSimResult {
        self.simulate_trigger_with_activator(target_name, output, None, max_time_s)
    }

    /// Like `simulate_trigger`, preserving an explicit initial `!activator` entity across chains.
    pub fn simulate_trigger_with_activator(
        &mut self,
        target_name: &str,
        output: &str,
        activator_name: Option<&str>,
        max_time_s: f64,
    ) -> IoSimResult {
        let max_time_us = secs_to_us(max_time_s.max(0.0));
        let mut queue = BTreeSet::new();
        let mut next_seq = 0u64;
        let mut trace = Vec::new();
        let mut warnings = Vec::new();

        self.schedule_initial_timers(&mut queue, &mut next_seq, max_time_us);
        self.enqueue_trigger(
            target_name,
            output,
            activator_name,
            max_time_us,
            &mut queue,
            &mut next_seq,
            &mut warnings,
        );

        self.run_queue(queue, next_seq, max_time_us, &mut trace, &mut warnings)
    }

    /// Simulates delivering an explicit `(input, parameter)` stimulus to `target_name` at `t = 0`.
    pub fn simulate_input(
        &mut self,
        target_name: &str,
        input: &str,
        parameter: &str,
        max_time_s: f64,
    ) -> IoSimResult {
        let max_time_us = secs_to_us(max_time_s.max(0.0));
        let mut queue = BTreeSet::new();
        let mut next_seq = 0u64;
        let mut trace = Vec::new();
        let mut warnings = Vec::new();

        self.schedule_initial_timers(&mut queue, &mut next_seq, max_time_us);

        let matched = resolve_target_indices(
            &self.entities,
            &self.id_to_idx,
            target_name,
            None,
            None,
            None,
        );
        if matched.is_empty() {
            warnings.push(format!(
                "Initial input target `{target_name}` matched zero entities"
            ));
        } else {
            enqueue(
                &mut queue,
                &mut next_seq,
                0,
                EventKind::DeliverInput {
                    source_id: "_stimulus".into(),
                    source_name: "_stimulus".into(),
                    caller_id: None,
                    output: "Stimulus".into(),
                    target: target_name.to_owned(),
                    input: input.to_owned(),
                    parameter: parameter.to_owned(),
                    activator_id: None,
                    cancel_gen: 0,
                },
            );
        }

        self.run_queue(queue, next_seq, max_time_us, &mut trace, &mut warnings)
    }

    /// Runs a full Empires scenario: fires initial `logic_auto`, broadcasts enabled `emp_logic_*`
    /// listeners, ticks `emp_logic_resource_drain` every 1.0s, and dispatches scripted
    /// `research_events` up to `max_time_s`.
    pub fn simulate_empires_scenario(&mut self, max_time_s: f64) -> IoSimResult {
        self.simulate_empires_scenario_inner(None, None, max_time_s)
    }

    pub(crate) fn simulate_empires_scenario_inner(
        &mut self,
        target_name: Option<&str>,
        output: Option<&str>,
        max_time_s: f64,
    ) -> IoSimResult {
        let max_time_us = secs_to_us(max_time_s.max(0.0));
        let mut queue = BTreeSet::new();
        let mut next_seq = 0u64;
        let mut trace = Vec::new();
        let mut warnings = Vec::new();

        self.schedule_initial_timers(&mut queue, &mut next_seq, max_time_us);
        self.schedule_scenario_startup(&mut queue, &mut next_seq, max_time_us);

        if let Some(target) = target_name.map(str::trim).filter(|s| !s.is_empty()) {
            let out = output.unwrap_or("Trigger");
            self.enqueue_trigger(
                target,
                out,
                None,
                max_time_us,
                &mut queue,
                &mut next_seq,
                &mut warnings,
            );
        }

        self.run_queue(queue, next_seq, max_time_us, &mut trace, &mut warnings)
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_trigger(
        &mut self,
        target_name: &str,
        output: &str,
        activator_name: Option<&str>,
        max_time_us: u64,
        queue: &mut BTreeSet<QueuedEvent>,
        next_seq: &mut u64,
        warnings: &mut Vec<String>,
    ) {
        let explicit_act = activator_name.and_then(|name| {
            resolve_target_indices(&self.entities, &self.id_to_idx, name, None, None, None)
                .into_iter()
                .next()
                .map(|i| self.entities[i].id.clone())
        });
        let matched = resolve_target_indices(
            &self.entities,
            &self.id_to_idx,
            target_name,
            None,
            None,
            None,
        );
        if matched.is_empty() {
            warnings.push(format!(
                "Initial trigger target `{target_name}` matched zero entities"
            ));
            return;
        }
        let out_trim = output.trim();
        let out_lower = out_trim.to_ascii_lowercase();
        for idx in matched {
            let has_out = self.entities[idx]
                .outputs
                .iter()
                .any(|c| c.output_l == out_lower);
            let is_output_style = out_lower.starts_with("on") || has_out;
            let ent_id = self.entities[idx].id.clone();
            if is_output_style {
                let act = explicit_act.as_deref().unwrap_or(&ent_id).to_owned();
                self.fire_outputs(
                    idx,
                    out_trim,
                    0,
                    "",
                    Some(&ent_id),
                    Some(&act),
                    max_time_us,
                    queue,
                    next_seq,
                );
            } else {
                enqueue(
                    queue,
                    next_seq,
                    0,
                    EventKind::DeliverInput {
                        source_id: "_stimulus".into(),
                        source_name: "_stimulus".into(),
                        caller_id: None,
                        output: "Stimulus".into(),
                        target: ent_id,
                        input: out_trim.to_owned(),
                        parameter: String::new(),
                        activator_id: explicit_act.clone(),
                        cancel_gen: 0,
                    },
                );
            }
        }
    }

    fn schedule_initial_timers(
        &self,
        queue: &mut BTreeSet<QueuedEvent>,
        next_seq: &mut u64,
        max_time_us: u64,
    ) {
        let mut has_drain = false;
        for ent in &self.entities {
            if matches!(ent.kind, ClassState::EmpResourceDrain { .. }) {
                has_drain = true;
            }
            if !ent.disabled
                && !ent.killed
                && let ClassState::Timer { refire_us, .. } = ent.kind
                && refire_us <= max_time_us
            {
                enqueue(
                    queue,
                    next_seq,
                    refire_us,
                    EventKind::TimerTick {
                        entity_id: ent.id.clone(),
                        timer_gen: ent.cancel_gen,
                    },
                );
            }
        }
        if has_drain && DRAIN_TICK_US <= max_time_us {
            enqueue(queue, next_seq, DRAIN_TICK_US, EventKind::DrainTick);
        }
    }
}
