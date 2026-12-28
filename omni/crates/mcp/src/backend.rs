use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use omni_session::{
    CheckFocus, EmpiresSimScenario, FindMode, LookProvider, Session, audit_io_logic_offlock,
    run_checks_offlock, simulate_io_offlock,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::agent_steps::{AgentStep, AgentSteps, take_doing};
use crate::backend_file::{IpcClientBackend, execute_file_op, rescue_old_map};
use crate::backend_format::{MAX_CHECK_JSON_CHARS, compact_check_json, compact_play_json};
use crate::backend_format_81::{
    enforce_json_cap, format_focused_check, format_raycast_find_offlock,
    format_surface_find_offlock,
};
use crate::error::McpBridgeError;
use crate::ghost_preview::AgentGhostPreview;
use crate::new_findings::KnownFindings;
use crate::protocol::{FileOp, ToolRequest};

/// Room for one `find` result when the caller sets `limit`.
const MAX_FIND_ITEM_CHARS: usize = 170;

/// Synchronization gate allowing the UI (Paket 2.8) to hold incoming mutating MCP commands
/// until an active mouse drag or interactive gesture finishes.
#[derive(Debug, Default)]
pub struct GestureGate {
    state: Mutex<bool>,
    cvar: Condvar,
}

impl GestureGate {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn begin_gesture(&self) {
        let mut active = self.state.lock().unwrap_or_else(|e| e.into_inner());
        *active = true;
    }

    pub fn end_gesture(&self) {
        let mut active = self.state.lock().unwrap_or_else(|e| e.into_inner());
        *active = false;
        self.cvar.notify_all();
    }

    pub fn is_active(&self) -> bool {
        *self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn wait_while_active(&self) {
        let mut active = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while *active {
            active = self.cvar.wait(active).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Snapshot of live agent activity shown in the UI Agent pill (`Paket 2.8` / `8.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentActivity {
    pub status: String,
    pub paused: bool,
    pub last_tool: Option<String>,
    pub last_summary: Option<String>,
    pub can_undo_last_agent_step: bool,
    #[serde(default)]
    pub preview_mode: bool,
    #[serde(default)]
    pub has_ghost_preview: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ghost_summary: Option<String>,
}

#[derive(Debug, Default)]
pub(crate) struct ActivityState {
    active_tool: Option<String>,
    /// The running call, until its result is ready to be shown.
    pub(crate) current: Option<AgentStep>,
    pub(crate) last_tool: Option<String>,
    pub(crate) last_summary: Option<String>,
    pub(crate) last_agent_undo_depth: Option<usize>,
    pub(crate) seq: u64,
}

/// Backend executing the 8 Omni MCP tools either against an in-process `Session`
/// or across a user-private local IPC connection to a live owner.
pub trait McpBackend: Send + Sync + 'static {
    fn execute(&self, request: ToolRequest) -> Result<Value, McpBridgeError>;
}

/// Headless or embedded in-process backend backed by `Arc<Mutex<Session>>`.
pub struct LocalSessionBackend {
    pub(crate) session: Arc<Mutex<Session>>,
    gesture_gate: Arc<GestureGate>,
    look_provider: Mutex<Option<Arc<dyn LookProvider>>>,
    forwarded_ipc: Mutex<Option<String>>,
    paused: AtomicBool,
    pub(crate) preview_mode: AtomicBool,
    pub(crate) ghost_preview: Mutex<Option<AgentGhostPreview>>,
    pub(crate) next_preview_id: AtomicU64,
    /// Never lock the session while holding this one.
    pub(crate) activity: Mutex<ActivityState>,
    pub(crate) steps: AgentSteps,
    pub(crate) findings: KnownFindings,
}

impl LocalSessionBackend {
    pub fn new(session: Session) -> Self {
        Self::from_shared(Arc::new(Mutex::new(session)), Arc::new(GestureGate::new()))
    }

    pub fn from_shared(session: Arc<Mutex<Session>>, gesture_gate: Arc<GestureGate>) -> Self {
        Self {
            session,
            gesture_gate,
            look_provider: Mutex::new(None),
            forwarded_ipc: Mutex::new(None),
            paused: AtomicBool::new(false),
            preview_mode: AtomicBool::new(false),
            ghost_preview: Mutex::new(None),
            next_preview_id: AtomicU64::new(0),
            activity: Mutex::new(ActivityState::default()),
            steps: AgentSteps::default(),
            findings: KnownFindings::default(),
        }
    }

    pub fn session(&self) -> Arc<Mutex<Session>> {
        Arc::clone(&self.session)
    }

    pub fn gesture_gate(&self) -> Arc<GestureGate> {
        Arc::clone(&self.gesture_gate)
    }

    pub fn set_look_provider(&self, provider: Arc<dyn LookProvider>) {
        let mut slot = self.look_provider.lock().unwrap_or_else(|e| e.into_inner());
        *slot = Some(provider);
    }

    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Release);
        let mut act = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        act.seq = act.seq.wrapping_add(1);
    }

    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Acquire)
    }

    /// Monotonic counter bumped whenever agent activity or pause state changes.
    pub fn activity_seq(&self) -> u64 {
        self.activity.lock().unwrap_or_else(|e| e.into_inner()).seq
    }

    pub fn agent_activity(&self) -> AgentActivity {
        let paused = self.is_paused();
        let preview_mode = self.is_preview_mode();
        let (has_ghost_preview, ghost_summary) = {
            let slot = self.ghost_preview.lock().unwrap_or_else(|e| e.into_inner());
            (slot.is_some(), slot.as_ref().map(|p| p.summary.clone()))
        };
        // Always the session first, then the activity: a running step reports while it holds the
        // session, and the other way round both would wait for each other.
        let undo_depth = {
            let session = self.session.lock().unwrap_or_else(|e| e.into_inner());
            session.history().undo_len()
        };
        let act = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        let can_undo = act
            .last_agent_undo_depth
            .is_some_and(|depth| depth > 0 && undo_depth == depth);
        let status = if let Some(tool) = &act.active_tool {
            format!("Running {tool}")
        } else if paused {
            "Paused".to_owned()
        } else {
            "Idle".to_owned()
        };
        AgentActivity {
            status,
            paused,
            last_tool: act.last_tool.clone(),
            last_summary: act.last_summary.clone(),
            can_undo_last_agent_step: can_undo,
            preview_mode,
            has_ghost_preview,
            ghost_summary,
        }
    }

    /// Finished steps since the last call.
    pub fn take_agent_steps(&self) -> Vec<AgentStep> {
        self.steps.take()
    }

    pub fn undo_last_agent_step(&self) -> Result<bool, McpBridgeError> {
        let mut guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let mut act = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        let Some(expected_depth) = act.last_agent_undo_depth else {
            return Ok(false);
        };
        if guard.history().undo_len() != expected_depth || expected_depth == 0 {
            act.last_agent_undo_depth = None;
            return Ok(false);
        }
        guard.undo()?;
        act.last_agent_undo_depth = None;
        act.last_summary = Some("Reverted last agent step".to_owned());
        act.seq = act.seq.wrapping_add(1);
        Ok(true)
    }

    fn begin_activity(&self, tool_name: &str, step: AgentStep) {
        let mut act = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        act.active_tool = Some(tool_name.to_owned());
        act.current = Some(step);
        act.seq = act.seq.wrapping_add(1);
    }

    fn end_activity(&self, tool_name: &str, summary: String, agent_undo_depth: Option<usize>) {
        let failed = summary.starts_with("Error: ");
        if failed || tool_name != "apply" {
            self.finish_step(AgentStep {
                tool: tool_name.to_owned(),
                failed,
                ..AgentStep::default()
            });
        }
        let mut act = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        act.active_tool = None;
        act.current = None;
        act.last_tool = Some(tool_name.to_owned());
        act.last_summary = Some(summary);
        if let Some(depth) = agent_undo_depth {
            act.last_agent_undo_depth = Some(depth);
        }
        act.seq = act.seq.wrapping_add(1);
    }
}

impl McpBackend for LocalSessionBackend {
    fn execute(&self, mut request: ToolRequest) -> Result<Value, McpBridgeError> {
        if let Some(ep) = self
            .forwarded_ipc
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            return IpcClientBackend::new(ep).execute(request);
        }

        if request.is_mutating() {
            if self.is_paused() {
                return Err(McpBridgeError::Protocol("Agent paused by user".to_owned()));
            }
            self.gesture_gate.wait_while_active();
            if self.is_paused() {
                return Err(McpBridgeError::Protocol("Agent paused by user".to_owned()));
            }
        }

        let tool_name = request.tool_name();
        let step = match &mut request {
            ToolRequest::Apply { commands } | ToolRequest::ApplyPreview { commands } => {
                take_doing(commands)
            }
            _ => AgentStep {
                tool: tool_name.to_owned(),
                ..AgentStep::default()
            },
        };
        self.begin_activity(tool_name, step);

        let result = self.execute_inner(request);
        match result {
            Ok((val, summary, undo_depth)) => {
                self.end_activity(tool_name, summary, undo_depth);
                Ok(val)
            }
            Err(err) => {
                self.end_activity(tool_name, format!("Error: {err}"), None);
                Err(err)
            }
        }
    }
}

impl LocalSessionBackend {
    fn execute_inner(
        &self,
        request: ToolRequest,
    ) -> Result<(Value, String, Option<usize>), McpBridgeError> {
        match request {
            ToolRequest::Overview => {
                let has_ghost = self
                    .ghost_preview
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .is_some();
                let guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
                let overview = guard.overview();
                let summary = format!("{} blocks, {} entities", overview.blocks, overview.entities);
                let mut val = serde_json::to_value(overview)
                    .map_err(|e| McpBridgeError::Protocol(format!("serialize overview: {e}")))?;
                if has_ghost && let Some(obj) = val.as_object_mut() {
                    obj.insert("has_ghost_preview".to_owned(), json!(true));
                }
                drop(guard);
                self.add_build_order(&mut val);
                Ok((val, summary, None))
            }
            ToolRequest::Find { query } => match query.mode {
                FindMode::Raycast => {
                    let (map_snap, selection) = {
                        let guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
                        (guard.map().clone(), guard.selection())
                    };
                    let (val, summary) =
                        format_raycast_find_offlock(&map_snap, &selection, &query)?;
                    Ok((val, summary, None))
                }
                FindMode::Surface => {
                    let (map_snap, selection) = {
                        let guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
                        (guard.map().clone(), guard.selection())
                    };
                    let (val, summary) =
                        format_surface_find_offlock(&map_snap, &selection, &query)?;
                    Ok((val, summary, None))
                }
                FindMode::Search => {
                    let guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
                    let result = guard.find(&query);
                    let summary = format!("{} match(es)", result.total);
                    let mut val = serde_json::to_value(&result)
                        .map_err(|e| McpBridgeError::Protocol(format!("serialize find: {e}")))?;
                    if result.more > 0
                        && let Some(obj) = val.as_object_mut()
                    {
                        obj.insert(
                            "note".to_owned(),
                            Value::String(format!("... and {} more", result.more)),
                        );
                    }
                    // Who asks for a longer list gets it; the default answer stays short.
                    let cap = query.limit.unwrap_or(0) * MAX_FIND_ITEM_CHARS;
                    enforce_json_cap(&mut val, cap.max(MAX_CHECK_JSON_CHARS));
                    Ok((val, summary, None))
                }
            },
            ToolRequest::Describe { kind, name } => {
                let result = Session::describe(kind, &name)?;
                let selection = self
                    .session
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .selection();
                let summary = format!("describe({}, {})", kind.as_str(), name);
                let mut val = serde_json::to_value(result)
                    .map_err(|e| McpBridgeError::Protocol(format!("serialize describe: {e}")))?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("selection".to_owned(), json!(selection));
                }
                Ok((val, summary, None))
            }
            ToolRequest::Apply { commands } => self.execute_apply(commands, false),
            ToolRequest::ApplyPreview { commands } => self.execute_apply(commands, true),
            ToolRequest::File {
                op,
                path,
                starter,
                terrain,
            } => {
                let run = || {
                    let mut guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
                    let (path, starter) = (path.as_deref(), starter.as_deref());
                    execute_file_op(&mut guard, op, path, starter, terrain.as_ref())
                };
                let mut val = if op == FileOp::Rescue {
                    // Takes seconds, so the open map stays usable until the new one is ready.
                    let (rescued, val) = rescue_old_map(path.as_deref())?;
                    let mut guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
                    let (endpoint, is_headless) = guard.owner_ipc();
                    *guard = rescued;
                    let _ = guard.set_owner_ipc_endpoint(endpoint, is_headless);
                    val
                } else if op == FileOp::ImportHeightmap {
                    self.with_new_findings(run)?
                } else {
                    run()?
                };
                if matches!(
                    op,
                    FileOp::New
                        | FileOp::NewEmpires
                        | FileOp::Open
                        | FileOp::ImportVmf
                        | FileOp::Rescue
                ) {
                    let _ = self.discard_ghost_preview();
                    self.findings.forget();
                    self.add_build_order(&mut val);
                }
                Ok((val, format!("file({op:?})"), None))
            }
            ToolRequest::Play { request } => {
                // Export VMF under brief lock, then run compiler outside `Session` mutex so live
                // UI / read-only tools never freeze during compilation.
                let job = {
                    let guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
                    guard.prepare_play_job(&request)?
                };
                let (summary_res, leak) = job.run_blocking()?;
                let selection = {
                    let mut guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
                    guard.apply_play_outcome(&summary_res, leak);
                    guard.selection()
                };
                let note = if summary_res.cancelled {
                    "compile cancelled".to_owned()
                } else if summary_res.leaked {
                    "compile leaked".to_owned()
                } else if summary_res.success {
                    format!("compile ok ({})", summary_res.profile)
                } else {
                    "compile failed".to_owned()
                };
                let mut val = compact_play_json(&summary_res, &selection);
                if summary_res.success {
                    self.add_core_test_note(&mut val);
                }
                Ok((val, note, None))
            }
            ToolRequest::Look { request } => {
                let provider = self
                    .look_provider
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone()
                    .ok_or_else(|| {
                        McpBridgeError::Protocol(
                            "no renderer attached for `look` (attach to a window or register a LookProvider)"
                                .to_owned(),
                        )
                    })?;
                let (captured, selection) = {
                    let guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
                    let leak_pts = guard
                        .last_leak()
                        .map(|l| l.points.as_slice())
                        .unwrap_or(&[]);
                    let chalk = if request.show_chalk {
                        guard.chalk_markers()
                    } else {
                        &[]
                    };
                    let cap = provider
                        .capture_with_chalk(
                            guard.map(),
                            guard.hidden_ids(),
                            guard.selection_set(),
                            leak_pts,
                            chalk,
                            &request,
                        )
                        .map_err(McpBridgeError::Protocol)?;
                    (cap, guard.selection())
                };
                let note = format!("look({}x{})", captured.width, captured.height);
                let mut val = serde_json::to_value(captured)
                    .map_err(|e| McpBridgeError::Protocol(format!("serialize look: {e}")))?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("selection".to_owned(), json!(selection));
                }
                Ok((val, note, None))
            }
            ToolRequest::Check {
                focus,
                target_players,
                structural_grid_hu,
                auto_fix,
                sim_target,
                sim_output,
                sim_players,
                sim_max_time_s,
            } => {
                let (
                    applied_fix,
                    undo_depth,
                    map_snap,
                    eff_players,
                    eff_grid,
                    compile_delta,
                    selection,
                ) = {
                    let mut guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
                    let eff_players = target_players.unwrap_or_else(|| guard.target_players());
                    let eff_grid = structural_grid_hu.unwrap_or_else(|| guard.structural_grid_hu());
                    let (applied_fix, undo_depth) = if auto_fix {
                        let fx =
                            guard.apply_suggested_fixes_with_grid(eff_players, eff_grid, None)?;
                        self.findings.forget();
                        let depth = (fx.commands_run > 0).then_some(fx.undo_depth);
                        (Some(fx), depth)
                    } else {
                        (None, None)
                    };
                    (
                        applied_fix,
                        undo_depth,
                        guard.map().clone(),
                        eff_players,
                        eff_grid,
                        guard.compile_delta_status().kind,
                        guard.selection(),
                    )
                };

                let need_rules = matches!(focus, CheckFocus::Rules | CheckFocus::All);
                let need_io = matches!(focus, CheckFocus::Rules | CheckFocus::Io | CheckFocus::All);
                let run_sim = matches!(focus, CheckFocus::Io)
                    || (need_io
                        && (sim_target.is_some() || sim_output.is_some() || sim_players.is_some()));

                let report =
                    need_rules.then(|| run_checks_offlock(&map_snap, eff_players, eff_grid));
                let io_audit = need_io.then(|| audit_io_logic_offlock(&map_snap));
                let simulation = run_sim.then(|| {
                    let pop = sim_players.unwrap_or(eff_players);
                    let max_t = sim_max_time_s
                        .filter(|v| v.is_finite() && *v >= 0.0)
                        .unwrap_or(10.0);
                    simulate_io_offlock(
                        &map_snap,
                        sim_target.as_deref(),
                        sim_output.as_deref(),
                        EmpiresSimScenario::for_population(pop),
                        max_t,
                    )
                });
                if focus != CheckFocus::Rules {
                    let (val, summary) = format_focused_check(
                        focus,
                        &map_snap,
                        report.as_ref(),
                        io_audit.as_ref(),
                        simulation.as_ref(),
                        applied_fix.as_ref(),
                        &selection,
                    );
                    return Ok((val, summary, undo_depth));
                }
                let report = report.expect("rules check report computed");
                let io_audit = io_audit.expect("rules io audit computed");
                let (val, total_findings) = compact_check_json(
                    &report,
                    &io_audit,
                    compile_delta,
                    simulation.as_ref(),
                    applied_fix.as_ref(),
                    &selection,
                );
                let summary = format!(
                    "{:?} ({}p, {}HU, ~{} veh, {} findings)",
                    report.overall,
                    report.target_players,
                    report.structural_grid_hu,
                    report.headroom.estimated_buildable_vehicles,
                    total_findings
                );
                Ok((val, summary, undo_depth))
            }
            ToolRequest::HandoverToGui { new_endpoint } => {
                let bundle = {
                    let mut guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
                    guard.release_for_gui_handover()?
                };
                let _ = self.discard_ghost_preview();
                if let Some(ep) = new_endpoint {
                    *self.forwarded_ipc.lock().unwrap_or_else(|e| e.into_inner()) = Some(ep);
                }
                let val = serde_json::to_value(bundle)
                    .map_err(|e| McpBridgeError::Protocol(format!("serialize handover: {e}")))?;
                Ok((val, "Handed over to GUI window".to_owned(), None))
            }
        }
    }
}
