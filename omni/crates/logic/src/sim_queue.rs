use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use crate::graph::is_special_source_target;
use crate::model::wildcard_match;
use crate::state::RuntimeEntity;

#[derive(Debug, Clone)]
pub(crate) enum EventKind {
    DeliverInput {
        source_id: String,
        source_name: String,
        caller_id: Option<String>,
        output: String,
        target: String,
        input: String,
        parameter: String,
        activator_id: Option<String>,
        cancel_gen: u64,
    },
    TimerTick {
        entity_id: String,
        timer_gen: u64,
    },
    DrainTick,
    ResearchEvent {
        team_num: i32,
        event_kind: String,
        research_name: String,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct QueuedEvent {
    pub time_us: u64,
    pub seq: u64,
    pub kind: EventKind,
}

impl PartialEq for QueuedEvent {
    fn eq(&self, other: &Self) -> bool {
        self.time_us == other.time_us && self.seq == other.seq
    }
}

impl Eq for QueuedEvent {}

impl PartialOrd for QueuedEvent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QueuedEvent {
    fn cmp(&self, other: &Self) -> Ordering {
        self.time_us
            .cmp(&other.time_us)
            .then_with(|| self.seq.cmp(&other.seq))
    }
}

pub(crate) fn enqueue(
    queue: &mut BTreeSet<QueuedEvent>,
    next_seq: &mut u64,
    time_us: u64,
    kind: EventKind,
) {
    *next_seq += 1;
    queue.insert(QueuedEvent {
        time_us,
        seq: *next_seq,
        kind,
    });
}

pub(crate) fn resolve_target_indices(
    entities: &[RuntimeEntity],
    id_to_idx: &BTreeMap<String, usize>,
    target_raw: &str,
    self_id: Option<&str>,
    caller_id: Option<&str>,
    activator_id: Option<&str>,
) -> Vec<usize> {
    let targ = target_raw.trim();
    if targ.is_empty() {
        return Vec::new();
    }
    let tl = targ.to_ascii_lowercase();
    let lookup_id = |opt: Option<&str>| {
        opt.and_then(|id| id_to_idx.get(id).copied())
            .into_iter()
            .collect()
    };
    if tl == "!self" {
        return lookup_id(self_id);
    }
    if tl == "!caller" {
        return lookup_id(caller_id.or(self_id));
    }
    if tl == "!activator" {
        return lookup_id(activator_id);
    }
    if is_special_source_target(&tl) {
        return Vec::new();
    }
    if tl.contains('*') || tl.contains('?') {
        return entities
            .iter()
            .enumerate()
            .filter(|(_, e)| !e.targetname_l.is_empty() && wildcard_match(&tl, &e.targetname_l))
            .map(|(i, _)| i)
            .collect();
    }
    let collect_where = |pred: fn(&RuntimeEntity, &str) -> bool| -> Vec<usize> {
        entities
            .iter()
            .enumerate()
            .filter(|(_, e)| pred(e, &tl))
            .map(|(i, _)| i)
            .collect()
    };
    let by_tname = collect_where(|e, q| e.targetname_l == q);
    if !by_tname.is_empty() {
        return by_tname;
    }
    let by_cname = collect_where(|e, q| e.classname_l == q);
    if !by_cname.is_empty() {
        return by_cname;
    }
    id_to_idx.get(targ).copied().into_iter().collect()
}
