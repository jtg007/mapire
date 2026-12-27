use std::collections::BTreeSet;

use crate::graph::{is_runtime_targetname, is_special_source_target};
use crate::handlers::apply_input;
use crate::handlers_empires::{
    match_research_listener, poll_listener_out_value, process_drain_tick,
};
use crate::model::{IoSimResult, IoTraceEvent};
use crate::sim_queue::{EventKind, QueuedEvent, enqueue, resolve_target_indices};
use crate::sim_util::{research_kind_bit, secs_to_us};
use crate::simulator::{DRAIN_TICK_US, IoSimulator};
use crate::state::{ClassState, HandlerEffect};
use crate::state_snapshot::snapshot_entity;

impl IoSimulator {
    pub(crate) fn schedule_scenario_startup(
        &mut self,
        queue: &mut BTreeSet<QueuedEvent>,
        next_seq: &mut u64,
        max_time_us: u64,
    ) {
        for idx in 0..self.entities.len() {
            if self.entities[idx].killed {
                continue;
            }
            if matches!(self.entities[idx].kind, ClassState::Auto { .. }) {
                let ent_id = self.entities[idx].id.clone();
                enqueue(
                    queue,
                    next_seq,
                    0,
                    EventKind::DeliverInput {
                        source_id: "_scenario".into(),
                        source_name: "_scenario".into(),
                        caller_id: Some(ent_id.clone()),
                        output: "MapSpawn".into(),
                        target: ent_id.clone(),
                        input: "OnMapSpawn".into(),
                        parameter: String::new(),
                        activator_id: Some(ent_id),
                        cancel_gen: 0,
                    },
                );
                continue;
            }
            if let Some(val_s) =
                poll_listener_out_value(&mut self.entities[idx], &self.runtime, None)
            {
                let ent_id = self.entities[idx].id.clone();
                self.fire_outputs(
                    idx,
                    "OutValue",
                    0,
                    &val_s,
                    Some(&ent_id),
                    Some(&ent_id),
                    max_time_us,
                    queue,
                    next_seq,
                );
            }
        }
        let events = self.scenario.research_events.clone();
        for ev in events {
            let at = secs_to_us(ev.time_s.max(0.0));
            if at <= max_time_us {
                enqueue(
                    queue,
                    next_seq,
                    at,
                    EventKind::ResearchEvent {
                        team_num: ev.team_num,
                        event_kind: ev.event_kind,
                        research_name: ev.research_name,
                    },
                );
            }
        }
    }

    pub(crate) fn run_queue(
        &mut self,
        mut queue: BTreeSet<QueuedEvent>,
        mut next_seq: u64,
        max_time_us: u64,
        trace: &mut Vec<IoTraceEvent>,
        warnings: &mut Vec<String>,
    ) -> IoSimResult {
        let mut events_fired = 0usize;
        let mut halted_by_limit = false;

        while let Some(ev) = queue.pop_first() {
            if ev.time_us > max_time_us {
                break;
            }
            if events_fired >= self.max_events {
                halted_by_limit = true;
                warnings.push(format!(
                    "Simulation halted after reaching hard event cap ({})",
                    self.max_events
                ));
                break;
            }

            match ev.kind {
                EventKind::TimerTick {
                    entity_id,
                    timer_gen,
                } => self.handle_timer_tick(
                    entity_id,
                    timer_gen,
                    ev.time_us,
                    ev.seq,
                    max_time_us,
                    &mut events_fired,
                    trace,
                    &mut queue,
                    &mut next_seq,
                ),
                EventKind::DrainTick => self.handle_drain_tick(
                    ev.time_us,
                    max_time_us,
                    &mut events_fired,
                    &mut queue,
                    &mut next_seq,
                ),
                EventKind::ResearchEvent {
                    team_num,
                    event_kind,
                    research_name,
                } => self.broadcast_research(
                    team_num,
                    &event_kind,
                    &research_name,
                    ev.time_us,
                    max_time_us,
                    warnings,
                    &mut queue,
                    &mut next_seq,
                ),
                EventKind::DeliverInput {
                    source_id,
                    source_name,
                    caller_id,
                    output,
                    target,
                    input,
                    parameter,
                    activator_id,
                    cancel_gen,
                } => {
                    if let Some(&src_idx) = self.id_to_idx.get(&source_id)
                        && self.entities[src_idx].cancel_gen != cancel_gen
                    {
                        continue;
                    }
                    let is_stimulus = source_id == "_stimulus" || source_id == "_scenario";
                    let self_ref = (!is_stimulus).then_some(source_id.as_str());
                    let targets = resolve_target_indices(
                        &self.entities,
                        &self.id_to_idx,
                        &target,
                        self_ref,
                        caller_id.as_deref(),
                        activator_id.as_deref(),
                    );
                    if targets.is_empty() {
                        if !is_special_source_target(&target.trim().to_ascii_lowercase())
                            && !is_runtime_targetname(&target, &self.runtime_names)
                        {
                            warnings.push(format!(
                                "Runtime broken target: `{source_name}`.{output} -> `{target}`.{input}"
                            ));
                        }
                        continue;
                    }
                    for tgt_idx in targets {
                        if self.entities[tgt_idx].killed {
                            continue;
                        }
                        events_fired += 1;
                        let tgt_id = self.entities[tgt_idx].id.clone();
                        let tgt_name = self.entities[tgt_idx].display_name();
                        trace.push(IoTraceEvent {
                            time_s: (ev.time_us as f64) / 1_000_000.0,
                            seq: ev.seq,
                            source_id: source_id.clone(),
                            source_name: source_name.clone(),
                            output: output.clone(),
                            target_id: tgt_id.clone(),
                            target_name: tgt_name,
                            input: input.clone(),
                            parameter: parameter.clone(),
                        });
                        let effects = apply_input(
                            &mut self.entities[tgt_idx],
                            &input,
                            &parameter,
                            events_fired as u64,
                            &mut self.runtime,
                        );
                        self.apply_effects(
                            tgt_idx,
                            &tgt_id,
                            &source_id,
                            is_stimulus,
                            activator_id.as_deref(),
                            ev.time_us,
                            max_time_us,
                            effects,
                            warnings,
                            &mut queue,
                            &mut next_seq,
                        );
                        if events_fired >= self.max_events {
                            break;
                        }
                    }
                }
            }
        }

        let final_states = self
            .entities
            .iter()
            .map(|e| (e.id.clone(), snapshot_entity(e)))
            .collect();
        IoSimResult {
            events_fired,
            trace: std::mem::take(trace),
            final_states,
            halted_by_limit,
            warnings: std::mem::take(warnings),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_timer_tick(
        &mut self,
        entity_id: String,
        timer_gen: u64,
        time_us: u64,
        seq: u64,
        max_time_us: u64,
        events_fired: &mut usize,
        trace: &mut Vec<IoTraceEvent>,
        queue: &mut BTreeSet<QueuedEvent>,
        next_seq: &mut u64,
    ) {
        let Some(&idx) = self.id_to_idx.get(&entity_id) else {
            return;
        };
        if self.entities[idx].killed
            || self.entities[idx].disabled
            || self.entities[idx].cancel_gen != timer_gen
        {
            return;
        }
        let ClassState::Timer {
            refire_us,
            tick_count,
        } = &mut self.entities[idx].kind
        else {
            return;
        };
        *tick_count += 1;
        let refire_us = *refire_us;
        *events_fired += 1;
        let ent_name = self.entities[idx].display_name();
        trace.push(IoTraceEvent {
            time_s: (time_us as f64) / 1_000_000.0,
            seq,
            source_id: entity_id.clone(),
            source_name: ent_name.clone(),
            output: "OnTimer".into(),
            target_id: entity_id.clone(),
            target_name: ent_name,
            input: "FireTimer".into(),
            parameter: String::new(),
        });
        self.fire_outputs(
            idx,
            "OnTimer",
            time_us,
            "",
            Some(&entity_id),
            Some(&entity_id),
            max_time_us,
            queue,
            next_seq,
        );
        let next_t = time_us.saturating_add(refire_us);
        if next_t <= max_time_us {
            let cur_gen = self.entities[idx].cancel_gen;
            enqueue(
                queue,
                next_seq,
                next_t,
                EventKind::TimerTick {
                    entity_id,
                    timer_gen: cur_gen,
                },
            );
        }
    }

    fn handle_drain_tick(
        &mut self,
        time_us: u64,
        max_time_us: u64,
        events_fired: &mut usize,
        queue: &mut BTreeSet<QueuedEvent>,
        next_seq: &mut u64,
    ) {
        let (drain_events, changed_teams) =
            process_drain_tick(&mut self.entities, &mut self.runtime);
        *events_fired += drain_events.len();
        for dev in drain_events {
            let id = self.entities[dev.entity_idx].id.clone();
            self.fire_outputs(
                dev.entity_idx,
                dev.output,
                time_us,
                &dev.param,
                Some(&id),
                Some(&id),
                max_time_us,
                queue,
                next_seq,
            );
        }
        if !changed_teams.is_empty() {
            for idx in 0..self.entities.len() {
                if let Some(val_s) = poll_listener_out_value(
                    &mut self.entities[idx],
                    &self.runtime,
                    Some(&changed_teams),
                ) {
                    let id = self.entities[idx].id.clone();
                    self.fire_outputs(
                        idx,
                        "OutValue",
                        time_us,
                        &val_s,
                        Some(&id),
                        Some(&id),
                        max_time_us,
                        queue,
                        next_seq,
                    );
                }
            }
        }
        let next_t = time_us.saturating_add(DRAIN_TICK_US);
        if next_t <= max_time_us {
            enqueue(queue, next_seq, next_t, EventKind::DrainTick);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn broadcast_research(
        &mut self,
        team_num: i32,
        event_kind: &str,
        research_name: &str,
        time_us: u64,
        max_time_us: u64,
        warnings: &mut Vec<String>,
        queue: &mut BTreeSet<QueuedEvent>,
        next_seq: &mut u64,
    ) {
        if research_kind_bit(event_kind).is_none() {
            warnings.push(format!(
                "Ignored unrecognized research event kind `{event_kind}` for `{research_name}`"
            ));
            return;
        }
        for idx in 0..self.entities.len() {
            if let Some(param) = match_research_listener(
                &mut self.entities[idx],
                team_num,
                event_kind,
                research_name,
            ) {
                let id = self.entities[idx].id.clone();
                self.fire_outputs(
                    idx,
                    "OnResearchEvent",
                    time_us,
                    &param,
                    Some(&id),
                    Some(&id),
                    max_time_us,
                    queue,
                    next_seq,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_effects(
        &mut self,
        tgt_idx: usize,
        tgt_id: &str,
        source_id: &str,
        is_stimulus: bool,
        activator_id: Option<&str>,
        time_us: u64,
        max_time_us: u64,
        effects: Vec<HandlerEffect>,
        warnings: &mut Vec<String>,
        queue: &mut BTreeSet<QueuedEvent>,
        next_seq: &mut u64,
    ) {
        for eff in effects {
            match eff {
                HandlerEffect::FireOutput {
                    output: out_name,
                    param,
                } => {
                    let act = activator_id.or(Some(tgt_id));
                    let next_caller = if !is_stimulus {
                        Some(source_id)
                    } else {
                        Some(tgt_id)
                    };
                    self.fire_outputs(
                        tgt_idx,
                        &out_name,
                        time_us,
                        &param,
                        next_caller,
                        act,
                        max_time_us,
                        queue,
                        next_seq,
                    );
                }
                HandlerEffect::ScheduleSelfInput {
                    delay_us,
                    input: self_inp,
                } => {
                    let at = time_us.saturating_add(delay_us);
                    if at <= max_time_us {
                        let cancel_gen = self.entities[tgt_idx].cancel_gen;
                        let disp = self.entities[tgt_idx].display_name();
                        enqueue(
                            queue,
                            next_seq,
                            at,
                            EventKind::DeliverInput {
                                source_id: tgt_id.to_owned(),
                                source_name: disp,
                                caller_id: Some(tgt_id.to_owned()),
                                output: "_Auto".into(),
                                target: "!self".into(),
                                input: self_inp,
                                parameter: String::new(),
                                activator_id: Some(activator_id.unwrap_or(tgt_id).to_owned()),
                                cancel_gen,
                            },
                        );
                    }
                }
                HandlerEffect::ScheduleTimerTick { delay_us } => {
                    let at = time_us.saturating_add(delay_us);
                    if at <= max_time_us {
                        let cur_gen = self.entities[tgt_idx].cancel_gen;
                        enqueue(
                            queue,
                            next_seq,
                            at,
                            EventKind::TimerTick {
                                entity_id: tgt_id.to_owned(),
                                timer_gen: cur_gen,
                            },
                        );
                    }
                }
                HandlerEffect::BroadcastResearch {
                    team_num,
                    event_kind,
                    research_name,
                } => {
                    self.broadcast_research(
                        team_num,
                        &event_kind,
                        &research_name,
                        time_us,
                        max_time_us,
                        warnings,
                        queue,
                        next_seq,
                    );
                }
                HandlerEffect::CancelPending => {}
                HandlerEffect::Warning(msg) => warnings.push(msg),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fire_outputs(
        &mut self,
        src_idx: usize,
        output_name: &str,
        now_us: u64,
        default_param: &str,
        caller_id: Option<&str>,
        activator_id: Option<&str>,
        max_time_us: u64,
        queue: &mut BTreeSet<QueuedEvent>,
        next_seq: &mut u64,
    ) {
        let ol = output_name.trim().to_ascii_lowercase();
        let src_id = self.entities[src_idx].id.clone();
        let src_name = self.entities[src_idx].display_name();
        let cancel_gen = self.entities[src_idx].cancel_gen;

        let mut fired_any = false;
        for conn in &mut self.entities[src_idx].outputs {
            if conn.output_l != ol || conn.remaining == 0 {
                continue;
            }
            if conn.remaining > 0 {
                conn.remaining -= 1;
            }
            fired_any = true;
            let at = now_us.saturating_add(conn.delay_us);
            if at <= max_time_us {
                let param = if conn.parameter.is_empty() {
                    default_param.to_owned()
                } else {
                    conn.parameter.clone()
                };
                enqueue(
                    queue,
                    next_seq,
                    at,
                    EventKind::DeliverInput {
                        source_id: src_id.clone(),
                        source_name: src_name.clone(),
                        caller_id: caller_id.map(str::to_owned),
                        output: conn.output.clone(),
                        target: conn.target.clone(),
                        input: conn.input.clone(),
                        parameter: param,
                        activator_id: activator_id.map(str::to_owned).or(Some(src_id.clone())),
                        cancel_gen,
                    },
                );
            }
        }
        if fired_any {
            self.entities[src_idx].fired_outputs += 1;
        }
    }
}
