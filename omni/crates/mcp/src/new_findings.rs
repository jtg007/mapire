//! Tells the agent right after building which problems its step brought, so that it does not have
//! to ask for them: the window shows them to people, but an agent never looks there.

use std::collections::BTreeSet;
use std::sync::Mutex;

use omni_session::{
    CheckFinding, Map, Severity, audit_io_logic_offlock, ignored_command_fields,
    is_pure_chalk_commands_json, object_warnings, run_checks_offlock, split_plan_commands,
};
use serde_json::{Value, json};

use crate::agent_steps::AgentStep;
use crate::backend::LocalSessionBackend;
use crate::backend_format::{add_list, truncate_str};
use crate::error::McpBridgeError;

const MAX_KINDS: usize = 5;
const MAX_TARGETS: usize = 4;
const MAX_MESSAGE_CHARS: usize = 200;
const IO_BROKEN: &str = "io_broken";
/// `apply` already reports these as `warnings`, with the closest names.
const TOLD_AS_WARNINGS: &[&str] = &[
    "missing_model",
    "missing_material",
    "missing_sound",
    "missing_soundscape",
    "missing_particle",
    "unknown_entity_class",
    "fgd_unknown_key",
    "fgd_unknown_input",
    "fgd_unknown_output",
];

/// Kind of problem and the object that has it (empty when it is about the whole map).
type Known = BTreeSet<(String, String)>;
type Snapshot = (Map, u32, u32);

/// Problems the map had after the last step; `None` until the first one.
#[derive(Debug, Default)]
pub(crate) struct KnownFindings(Mutex<Option<Known>>);

impl KnownFindings {
    /// Another map was opened, or something else than `apply` changed this one.
    pub(crate) fn forget(&self) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

struct Problem {
    code: String,
    severity: Severity,
    message: String,
    targets: Vec<String>,
}

impl From<CheckFinding> for Problem {
    fn from(f: CheckFinding) -> Self {
        Self {
            code: f.code,
            severity: f.severity,
            message: f.message_en,
            targets: f.target_ids,
        }
    }
}

impl Problem {
    fn keys(&self) -> Vec<(String, String)> {
        if self.targets.is_empty() {
            return vec![(self.code.clone(), String::new())];
        }
        let with_code = |id: &String| (self.code.clone(), id.clone());
        self.targets.iter().map(with_code).collect()
    }
}

fn problems((map, players, grid): &Snapshot) -> Vec<Problem> {
    let report = run_checks_offlock(map, *players, *grid);
    let mut out: Vec<Problem> = report
        .findings
        .into_iter()
        .filter(|f| matches!(f.severity, Severity::Warning | Severity::Error))
        .filter(|f| !TOLD_AS_WARNINGS.contains(&f.code.as_str()))
        .map(Problem::from)
        .collect();
    let io = audit_io_logic_offlock(map);
    for cycle in io.zero_delay_cycles {
        out.push(Problem {
            code: "io_cycle".to_owned(),
            severity: Severity::Error,
            message: format!(
                "Endless loop without a delay, the game hangs: {}.",
                cycle.entity_names.join(" -> ")
            ),
            targets: cycle.entity_ids,
        });
    }
    for broken in io.broken_targets {
        out.push(Problem {
            code: IO_BROKEN.to_owned(),
            severity: Severity::Warning,
            message: format!(
                "{} {} -> {}.{}: there is no such object.",
                broken.from_name, broken.output, broken.target, broken.input
            ),
            targets: vec![broken.from_entity_id],
        });
    }
    out
}

fn known(problems: &[Problem]) -> Known {
    problems.iter().flat_map(Problem::keys).collect()
}

/// One entry per kind of problem with the objects that newly have it, errors first.
fn new_entries(now: &[Problem], before: &Known) -> Vec<Value> {
    let mut kinds: Vec<(&Problem, BTreeSet<String>)> = Vec::new();
    for problem in now {
        let new = problem.keys().into_iter().filter(|k| !before.contains(k));
        let new: BTreeSet<String> = new.map(|(_, target)| target).collect();
        if new.is_empty() {
            continue;
        }
        match kinds.iter_mut().find(|(p, _)| p.code == problem.code) {
            Some((_, targets)) => targets.extend(new),
            None => kinds.push((problem, new)),
        }
    }
    kinds.sort_by_key(|(p, _)| p.severity != Severity::Error);
    let more = kinds.len().saturating_sub(MAX_KINDS);
    let mut out: Vec<Value> = kinds
        .into_iter()
        .take(MAX_KINDS)
        .map(|(p, targets)| {
            let mut entry = json!({
                "severity": p.severity,
                "code": p.code,
                "message": truncate_str(&p.message, MAX_MESSAGE_CHARS),
            });
            let ids: Vec<&String> = targets.iter().filter(|t| !t.is_empty()).collect();
            if !ids.is_empty() {
                entry["targets"] = json!(ids.iter().take(MAX_TARGETS).collect::<Vec<_>>());
            }
            if ids.len() > MAX_TARGETS {
                entry["count"] = json!(ids.len());
            }
            entry
        })
        .collect();
    if more > 0 {
        out.push(json!(format!("{more} more kinds, run check")));
    }
    out
}

/// Kinds of problems that are gone completely.
fn solved(now: &Known, before: &Known) -> Vec<String> {
    let codes =
        |k: &Known| -> BTreeSet<String> { k.iter().map(|(code, _)| code.clone()).collect() };
    codes(before).difference(&codes(now)).cloned().collect()
}

impl LocalSessionBackend {
    fn snapshot(&self) -> Snapshot {
        let guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
        (
            guard.map().clone(),
            guard.target_players(),
            guard.structural_grid_hu(),
        )
    }

    /// Runs `step`, then adds `new_findings` and `solved_findings` to its answer. The checks work
    /// on a copy of the map, so the window stays responsive meanwhile.
    pub(crate) fn with_new_findings(
        &self,
        step: impl FnOnce() -> Result<Value, McpBridgeError>,
    ) -> Result<Value, McpBridgeError> {
        let mut memory = self.findings.0.lock().unwrap_or_else(|e| e.into_inner());
        let first = memory.is_none().then(|| self.snapshot());
        let mut answer = step()?;
        let preview = self.ghost_preview();
        let preview = preview.filter(|_| answer["preview_id"].is_u64());
        let mut after = self.snapshot();
        if let Some(preview) = &preview {
            after.0 = Map::clone(&preview.preview_map);
        }
        let now = problems(&after);
        let before = match (memory.take(), first) {
            (Some(before), _) => before,
            (None, Some(first)) => known(&problems(&first)),
            (None, None) => Known::new(),
        };
        let now_known = known(&now);
        // Targets that a new object itself gets wrong are in its `warnings` already.
        let told: Known = ["created_ids", "modified_ids"]
            .iter()
            .filter_map(|key| answer[*key].as_array())
            .flatten()
            .filter_map(|id| Some((IO_BROKEN.to_owned(), id.as_str()?.to_owned())))
            .collect();
        let told: Known = before.union(&told).cloned().collect();
        let new = new_entries(&now, &told);
        if !new.is_empty() {
            answer["new_findings"] = json!(new);
        }
        add_list(&mut answer, "solved_findings", &solved(&now_known, &before));
        *memory = Some(if preview.is_some() { before } else { now_known });
        Ok(answer)
    }

    pub(crate) fn execute_apply(
        &self,
        commands: Value,
        preview: bool,
    ) -> Result<(Value, String, Option<usize>), McpBridgeError> {
        let too_early = self.too_early_note(&commands);
        let (plan_edits, commands) = split_plan_commands(&commands)?;
        let plan_changed = !plan_edits.is_empty();
        if plan_changed && commands.as_array().is_some_and(Vec::is_empty) {
            self.note_plan(plan_edits);
            let mut answer = json!({});
            self.add_build_order(&mut answer);
            return Ok((answer, "plan noted".to_owned(), None));
        }
        // Chalk is only drawn on the map; nothing about it can break.
        if is_pure_chalk_commands_json(&commands) {
            return self.apply_or_stage(commands, false);
        }
        let mut done = (String::new(), None);
        let mut answer = self.with_new_findings(|| {
            let (answer, summary, undo_depth) =
                self.apply_or_stage(commands, preview || self.is_preview_mode())?;
            done = (summary, undo_depth);
            Ok(answer)
        })?;
        if plan_changed {
            // Only now, so that the plan sees what this step built.
            self.note_plan(plan_edits);
            self.add_build_order(&mut answer);
        }
        if let Some(note) = too_early {
            answer["too_early"] = json!(note);
        }
        Ok((answer, done.0, done.1))
    }

    fn apply_or_stage(
        &self,
        commands: Value,
        stage: bool,
    ) -> Result<(Value, String, Option<usize>), McpBridgeError> {
        if stage {
            let ignored = ignored_command_fields(&commands);
            let staged = self.stage_ghost_preview(commands)?;
            let warnings = self.ghost_preview().map_or_else(Vec::new, |p| {
                object_warnings(&p.preview_map, p.created_ids.iter().chain(&p.modified_ids))
            });
            let summary = format!("preview #{} ({})", staged.preview_id, staged.summary);
            let mut val = serde_json::to_value(staged)
                .map_err(|e| McpBridgeError::Protocol(format!("serialize preview: {e}")))?;
            add_list(&mut val, "ignored_fields", &ignored);
            add_list(&mut val, "warnings", &warnings);
            return Ok((val, summary, None));
        }
        let mut guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let applied = guard.apply_json(&commands)?;
        let ignored = ignored_command_fields(&commands);
        let prev_undo = guard.history().undo_len();
        let summary = format!(
            "+{} ~{} -{}",
            applied.created_ids.len(),
            applied.modified_ids.len(),
            applied.deleted_ids.len()
        );
        let touched = applied.created_ids.iter().chain(&applied.modified_ids);
        let warnings = object_warnings(guard.map(), touched);
        self.finish_step(AgentStep::of_apply(guard.map(), &applied));
        let undo_depth = (!is_pure_chalk_commands_json(&commands)).then_some(prev_undo);
        let mut val = serde_json::to_value(applied)
            .map_err(|e| McpBridgeError::Protocol(format!("serialize apply: {e}")))?;
        add_list(&mut val, "ignored_fields", &ignored);
        add_list(&mut val, "warnings", &warnings);
        Ok((val, summary, undo_depth))
    }
}
