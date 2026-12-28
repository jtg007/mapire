use std::collections::{BTreeMap, BTreeSet};

use omni_map::{Entity, Map};

use crate::model::{
    BrokenTargetFinding, IoAuditReport, IoEdge, ZeroDelayCycle, entity_display_name,
    entity_targetname, wildcard_match,
};

/// Built-in Source Engine special targetnames that never correspond to a placed `targetname`.
const SPECIAL_SOURCE_TARGETS: &[&str] = &[
    "!activator",
    "!caller",
    "!self",
    "!player",
    "!pvsplayer",
    "!picker",
    "!speechtarget",
    "worldspawn",
    "player",
];

const TRIGGER_DRIVER_CLASSES: &[&str] = &[
    "trigger_once",
    "trigger_multiple",
    "func_button",
    "logic_auto",
    "logic_timer",
    "logic_relay",
];

/// Inputs that never make the target fire an output right away, so they cannot keep a loop going.
const SILENT_INPUTS: &[&str] = &[
    "addoutput",
    "cancelpending",
    "clearparent",
    "disable",
    "enable",
    "kill",
    "killhierarchy",
    "lock",
    "setparent",
    "setparentattachment",
    "setparentattachmentmaintainoffset",
    "setvaluenofire",
    "unlock",
];

/// Inputs that only store a value in these classes; `Test` or `Compare` fires the outputs. In a
/// `math_counter` the same `SetValue` does fire.
const STORING_INPUTS: &[(&str, &str)] = &[
    ("logic_branch", "setvalue"),
    ("logic_branch", "toggle"),
    ("logic_compare", "setvalue"),
    ("logic_compare", "setcomparevalue"),
];

/// Resolved Entity I/O adjacency graph built deterministically from an `omni_map::Map`.
#[derive(Debug, Clone, Default)]
pub struct IoGraph {
    pub edges: Vec<IoEdge>,
    pub entity_names: BTreeMap<String, String>,
    pub outgoing_by_entity: BTreeMap<String, Vec<usize>>,
    pub incoming_by_entity: BTreeMap<String, Vec<usize>>,
}

impl IoGraph {
    /// Builds the complete resolved I/O graph (supporting exact targetnames, `*`/`?` wildcards,
    /// classname targeting, and Source `!special` targets).
    pub fn from_map(map: &Map) -> Self {
        let mut by_tname: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut by_cname: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut by_id: BTreeSet<String> = BTreeSet::new();
        let mut entity_names: BTreeMap<String, String> = BTreeMap::new();

        for ent in &map.entities {
            by_id.insert(ent.id.clone());
            let disp = entity_display_name(ent);
            entity_names.insert(ent.id.clone(), disp);

            let tn_l = entity_targetname(ent).to_ascii_lowercase();
            if !tn_l.is_empty() {
                by_tname.entry(tn_l).or_default().push(ent.id.clone());
            }
            let cn_l = ent.classname.trim().to_ascii_lowercase();
            if !cn_l.is_empty() {
                by_cname.entry(cn_l).or_default().push(ent.id.clone());
            }
        }

        let runtime_names = runtime_targetnames(map);
        let mut edges = Vec::new();
        let mut outgoing_by_entity: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut incoming_by_entity: BTreeMap<String, Vec<usize>> = BTreeMap::new();

        for ent in &map.entities {
            let from_name = entity_display_name(ent);
            for conn in &ent.connections {
                let (resolved_targets, mut is_special_target, mut is_broken) =
                    resolve_static_target(&conn.target, &ent.id, &by_tname, &by_cname, &by_id);
                if is_broken && is_runtime_targetname(&conn.target, &runtime_names) {
                    (is_special_target, is_broken) = (true, false);
                }
                let edge_idx = edges.len();
                outgoing_by_entity
                    .entry(ent.id.clone())
                    .or_default()
                    .push(edge_idx);
                for tgt_id in &resolved_targets {
                    incoming_by_entity
                        .entry(tgt_id.clone())
                        .or_default()
                        .push(edge_idx);
                }

                edges.push(IoEdge {
                    from_entity_id: ent.id.clone(),
                    from_name: from_name.clone(),
                    from_classname: ent.classname.clone(),
                    output: conn.output.clone(),
                    target: conn.target.clone(),
                    input: conn.input.clone(),
                    parameter: conn.parameter.clone(),
                    delay: conn.delay,
                    refire_count: conn.refire_count,
                    resolved_targets,
                    is_special_target,
                    is_broken,
                });
            }
        }

        Self {
            edges,
            entity_names,
            outgoing_by_entity,
            incoming_by_entity,
        }
    }

    /// Runs static I/O integrity checks: broken targets, orphan triggers, and zero-delay cycles.
    pub fn audit(&self, map: &Map) -> IoAuditReport {
        let mut broken_targets = Vec::new();
        let mut warnings = Vec::new();

        for edge in &self.edges {
            if edge.is_broken {
                warnings.push(format!(
                    "Broken I/O target: `{}` ({}) -> `{}` -> missing target `{}`",
                    edge.from_name, edge.output, edge.input, edge.target
                ));
                broken_targets.push(BrokenTargetFinding {
                    from_entity_id: edge.from_entity_id.clone(),
                    from_name: edge.from_name.clone(),
                    output: edge.output.clone(),
                    target: edge.target.clone(),
                    input: edge.input.clone(),
                });
            }
        }

        let mut orphan_triggers = Vec::new();
        for ent in &map.entities {
            if is_trigger_driver(ent) && ent.connections.is_empty() {
                let label = entity_display_name(ent);
                warnings.push(format!(
                    "Orphan trigger/logic entity `{label}` ({}) has no outgoing connections",
                    ent.classname
                ));
                orphan_triggers.push(ent.id.clone());
            }
        }

        let zero_delay_cycles = self.detect_zero_delay_cycles();
        for cycle in &zero_delay_cycles {
            warnings.push(format!(
                "Zero-delay I/O cycle detected: {}",
                cycle.entity_names.join(" -> ")
            ));
        }

        IoAuditReport {
            edge_count: self.edges.len(),
            broken_targets,
            orphan_triggers,
            zero_delay_cycles,
            warnings,
        }
    }

    fn detect_zero_delay_cycles(&self) -> Vec<ZeroDelayCycle> {
        let mut adj: BTreeMap<Node, BTreeSet<Node>> = BTreeMap::new();
        // Every entity is one node, and one more for each `Get...` that somebody asks of it.
        let mut asked: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
        for edge in &self.edges {
            let question = question_of_input(&edge.input);
            for target in edge
                .resolved_targets
                .iter()
                .filter(|_| !question.is_empty())
            {
                asked.entry(target).or_default().insert(question.clone());
            }
        }
        // A loop only passes through entities that have outputs, so their edges name every class.
        let classes = self.edges.iter();
        let classes: BTreeMap<&str, &str> = classes
            .map(|e| (e.from_entity_id.as_str(), e.from_classname.as_str()))
            .collect();
        for edge in &self.edges {
            // Only repeating zero-delay edges (`refire_count != 1`, `delay <= 1e-6`) can loop, and
            // only through inputs that may fire an output.
            if edge.delay > 1e-6 || edge.refire_count == 1 || is_silent_input(&edge.input) {
                continue;
            }
            let from = edge.from_entity_id.as_str();
            let answers = question_of_output(&edge.output);
            if !answers.is_empty() && !asked.get(from).is_some_and(|q| q.contains(&answers)) {
                continue;
            }
            for tgt in &edge.resolved_targets {
                let class = classes.get(tgt.as_str()).copied().unwrap_or_default();
                if only_stores(class, &edge.input) {
                    continue;
                }
                adj.entry((from, answers.clone()))
                    .or_default()
                    .insert((tgt.as_str(), question_of_input(&edge.input)));
            }
        }

        let mut unique_cycles: BTreeSet<Vec<String>> = BTreeSet::new();
        let mut color: BTreeMap<&Node, u8> = BTreeMap::new();
        let mut stack: Vec<&Node> = Vec::new();

        for node in adj.keys() {
            if color.get(node).copied().unwrap_or(0) == 0 {
                dfs_cycles(node, &adj, &mut color, &mut stack, &mut unique_cycles);
            }
        }

        unique_cycles
            .into_iter()
            .map(|ids| {
                let names = ids
                    .iter()
                    .map(|id| {
                        self.entity_names
                            .get(id)
                            .cloned()
                            .unwrap_or_else(|| id.clone())
                    })
                    .collect();
                ZeroDelayCycle {
                    entity_ids: ids,
                    entity_names: names,
                }
            })
            .collect()
    }
}

/// An entity, and the question (`getvalue`) when only the outputs that answer it can fire.
type Node<'a> = (&'a str, String);

/// `GetValue` fires `OnGetValue` and nothing else; empty for every other input.
fn question_of_input(input: &str) -> String {
    let input = input.trim().to_ascii_lowercase();
    if input.starts_with("get") {
        input
    } else {
        String::new()
    }
}

/// The question that has to be asked before `output` fires; empty when anything may fire it.
fn question_of_output(output: &str) -> String {
    let output = output.trim().to_ascii_lowercase();
    match output.strip_prefix("on") {
        Some(question) if question.starts_with("get") => question.to_owned(),
        _ => String::new(),
    }
}

fn dfs_cycles<'a>(
    node: &'a Node<'a>,
    adj: &'a BTreeMap<Node<'a>, BTreeSet<Node<'a>>>,
    color: &mut BTreeMap<&'a Node<'a>, u8>,
    stack: &mut Vec<&'a Node<'a>>,
    out: &mut BTreeSet<Vec<String>>,
) {
    color.insert(node, 1);
    stack.push(node);

    if let Some(neighbors) = adj.get(node) {
        for next in neighbors {
            match color.get(next).copied().unwrap_or(0) {
                0 => dfs_cycles(next, adj, color, stack, out),
                1 => {
                    if let Some(pos) = stack.iter().position(|&s| s == next) {
                        let cycle: Vec<String> = stack[pos..]
                            .iter()
                            .map(|(id, _)| (*id).to_owned())
                            .collect();
                        out.insert(canonical_cycle(cycle));
                    }
                }
                _ => {}
            }
        }
    }

    stack.pop();
    color.insert(node, 2);
}

fn canonical_cycle(mut cycle: Vec<String>) -> Vec<String> {
    if cycle.len() <= 1 {
        return cycle;
    }
    if let Some((min_idx, _)) = cycle.iter().enumerate().min_by(|a, b| a.1.cmp(b.1)) {
        cycle.rotate_left(min_idx);
    }
    cycle
}

fn is_silent_input(input: &str) -> bool {
    let input = input.trim().to_ascii_lowercase();
    SILENT_INPUTS.contains(&input.as_str())
}

fn only_stores(class: &str, input: &str) -> bool {
    STORING_INPUTS
        .iter()
        .any(|(c, i)| class.trim().eq_ignore_ascii_case(c) && input.trim().eq_ignore_ascii_case(i))
}

/// Names that only exist while the game runs: `AddOutput` with `targetname <name>`, usually given
/// to a player (`!activator`) so later connections can find them.
pub(crate) fn runtime_targetnames(map: &Map) -> BTreeSet<String> {
    map.entities
        .iter()
        .flat_map(|ent| &ent.connections)
        .filter(|conn| conn.input.trim().eq_ignore_ascii_case("AddOutput"))
        .filter_map(|conn| {
            let (key, name) = conn.parameter.trim().split_once(char::is_whitespace)?;
            let name = name.trim().to_ascii_lowercase();
            (key.eq_ignore_ascii_case("targetname") && !name.is_empty()).then_some(name)
        })
        .collect()
}

pub(crate) fn is_runtime_targetname(target: &str, names: &BTreeSet<String>) -> bool {
    let target = target.trim().to_ascii_lowercase();
    names.contains(&target)
        || (target.contains('*') && names.iter().any(|name| wildcard_match(&target, name)))
}

fn is_trigger_driver(ent: &Entity) -> bool {
    let cl = ent.classname.trim().to_ascii_lowercase();
    TRIGGER_DRIVER_CLASSES.contains(&cl.as_str())
}

pub(crate) fn is_special_source_target(target_lower: &str) -> bool {
    target_lower.starts_with('!') || SPECIAL_SOURCE_TARGETS.contains(&target_lower)
}

fn resolve_static_target(
    target_raw: &str,
    source_id: &str,
    by_tname: &BTreeMap<String, Vec<String>>,
    by_cname: &BTreeMap<String, Vec<String>>,
    by_id: &BTreeSet<String>,
) -> (Vec<String>, bool, bool) {
    let targ = target_raw.trim();
    if targ.is_empty() {
        return (Vec::new(), false, true);
    }
    let tl = targ.to_ascii_lowercase();
    if is_special_source_target(&tl) {
        let resolved = if tl == "!self" || tl == "!caller" {
            vec![source_id.to_owned()]
        } else {
            Vec::new()
        };
        return (resolved, true, false);
    }

    if tl.contains('*') || tl.contains('?') {
        let mut matched = Vec::new();
        let mut seen = BTreeSet::new();
        for (k, ids) in by_tname {
            if wildcard_match(&tl, k) {
                for id in ids {
                    if seen.insert(id.clone()) {
                        matched.push(id.clone());
                    }
                }
            }
        }
        let broken = matched.is_empty();
        return (matched, false, broken);
    }

    if let Some(ids) = by_tname.get(&tl) {
        return (ids.clone(), false, false);
    }
    if let Some(ids) = by_cname.get(&tl) {
        return (ids.clone(), false, false);
    }
    if by_id.contains(targ) {
        return (vec![targ.to_owned()], false, false);
    }
    (Vec::new(), false, true)
}
