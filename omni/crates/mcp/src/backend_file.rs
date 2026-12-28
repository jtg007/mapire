//! File tool operations (`execute_file_op`), IPC client backend, and GUI handover client.

use std::path::Path;

use omni_session::{
    BspRescueReport, CompilerTrial, HeightmapOptions, Session, SessionHandoverBundle,
    StarterOptions, default_rescue_dir, rescue_bsp_to_project,
};
use serde_json::{Value, json};

use crate::backend::McpBackend;
use crate::error::McpBridgeError;
use crate::ipc::ipc_call;
use crate::protocol::{FileOp, ToolRequest};

pub(crate) fn execute_file_op(
    session: &mut Session,
    op: FileOp,
    path: Option<&str>,
    starter: Option<&str>,
    terrain: Option<&HeightmapOptions>,
) -> Result<Value, McpBridgeError> {
    let (ipc_ep, is_headless) = session.owner_ipc();
    let restore_ipc = |sess: &mut Session| {
        if ipc_ep.is_some() || is_headless {
            let _ = sess.set_owner_ipc_endpoint(ipc_ep.clone(), is_headless);
        }
    };
    match op {
        FileOp::New => {
            *session = match path {
                Some(p) if !p.trim().is_empty() => Session::new_in(Path::new(p))?,
                _ => Session::new_in_memory(),
            };
            session.start_map_plan();
            restore_ipc(session);
            Ok(json!({
                "op": "new",
                "project_dir": session.project_dir().map(|p| p.display().to_string()),
                "blocks": session.map().blocks.len(),
                "entities": session.map().entities.len(),
                "selection": session.selection(),
            }))
        }
        FileOp::NewEmpires => {
            let opts = match starter {
                Some(spec) => StarterOptions::parse(spec).map_err(McpBridgeError::Protocol)?,
                None => StarterOptions::default(),
            };
            *session = match path {
                Some(p) if !p.trim().is_empty() => {
                    Session::new_from_starter_in(&opts, Path::new(p))?
                }
                _ => Session::new_from_starter(&opts)?,
            };
            session.start_map_plan();
            restore_ipc(session);
            Ok(json!({
                "op": "new_empires",
                "project_dir": session.project_dir().map(|p| p.display().to_string()),
                "blocks": session.map().blocks.len(),
                "entities": session.map().entities.len(),
                "selection": session.selection(),
            }))
        }
        FileOp::Open => {
            let p = require_path("open", path)?;
            session.open_into(Path::new(p))?;
            restore_ipc(session);
            Ok(json!({
                "op": "open",
                "project_dir": session.project_dir().map(|d| d.display().to_string()),
                "blocks": session.map().blocks.len(),
                "entities": session.map().entities.len(),
                "recovered_from_autosave": session.recovered_from_autosave(),
                "dirty": session.dirty(),
                "selection": session.selection(),
            }))
        }
        FileOp::Save => {
            match path {
                Some(p) if !p.trim().is_empty() => session.save_as(Path::new(p))?,
                _ => session.save()?,
            }
            Ok(json!({
                "op": "save",
                "project_dir": session.project_dir().map(|d| d.display().to_string()),
                "dirty": session.dirty(),
                "selection": session.selection(),
            }))
        }
        FileOp::ExportVmf => {
            let p = require_path("export_vmf", path)?;
            session.export_vmf(Path::new(p))?;
            Ok(json!({
                "op": "export_vmf",
                "path": p,
                "blocks": session.map().blocks.len(),
                "entities": session.map().entities.len(),
                "selection": session.selection(),
            }))
        }
        FileOp::ExportHeightmap | FileOp::ImportHeightmap => {
            let summary = if op == FileOp::ExportHeightmap {
                session.export_heightmap(Path::new(require_path("export_heightmap", path)?))?
            } else {
                let options = terrain.cloned().unwrap_or_default();
                let p = require_path("import_heightmap", path)?;
                session.import_heightmap(Path::new(p), &options)?
            };
            serde_json::to_value(summary)
                .map_err(|e| McpBridgeError::Protocol(format!("serialize heightmap: {e}")))
        }
        FileOp::Rescue => {
            let (rescued, val) = rescue_old_map(path)?;
            *session = rescued;
            restore_ipc(session);
            Ok(val)
        }
        FileOp::ImportVmf => {
            let p = require_path("import_vmf", path)?;
            *session = Session::import_vmf(Path::new(p))?;
            restore_ipc(session);
            Ok(json!({
                "op": "import_vmf",
                "source_vmf": session.source_vmf().map(|d| d.display().to_string()),
                "blocks": session.map().blocks.len(),
                "entities": session.map().entities.len(),
                "selection": session.selection(),
            }))
        }
    }
}

/// Turns the old map `path` into a repaired project in the documents folder.
pub(crate) fn rescue_old_map(path: Option<&str>) -> Result<(Session, Value), McpBridgeError> {
    let bsp = Path::new(require_path("rescue", path)?);
    let project_dir = default_rescue_dir(bsp)
        .ok_or_else(|| McpBridgeError::Protocol("no folder for the new project found".into()))?;
    let (session, outcome) = rescue_bsp_to_project(bsp, &project_dir, &Default::default())
        .map_err(McpBridgeError::Protocol)?;
    let titles = |report: &BspRescueReport| -> Vec<String> {
        report.findings.iter().map(|f| f.title_en.clone()).collect()
    };
    let compiler = match outcome.compiler {
        CompilerTrial::Builds { closed_gaps: 0 } => "builds".to_owned(),
        CompilerTrial::Builds { closed_gaps } => {
            format!("builds after closing {closed_gaps} hairline gap(s)")
        }
        CompilerTrial::Leaks => "leaks".to_owned(),
        CompilerTrial::Fails => "fails".to_owned(),
        CompilerTrial::NotTried => "not tried, the game was not found".to_owned(),
    };
    let val = json!({
        "op": "rescue",
        "project_dir": project_dir.display().to_string(),
        "blocks": session.map().blocks.len(),
        "entities": session.map().entities.len(),
        "notes": outcome.warnings,
        "repaired": titles(&outcome.before),
        "left": titles(&outcome.after),
        "compiler": compiler,
    });
    Ok((session, val))
}

fn require_path<'a>(op_name: &str, path: Option<&'a str>) -> Result<&'a str, McpBridgeError> {
    match path.map(str::trim) {
        Some(p) if !p.is_empty() => Ok(p),
        _ => Err(McpBridgeError::Protocol(format!(
            "`file` op `{op_name}` requires a non-empty `path`. Expected: {{\"op\":\"{op_name}\",\"path\":\"...\"}}"
        ))),
    }
}

/// Client backend forwarding all 8 MCP tools over `interprocess` local IPC to a live owner.
pub struct IpcClientBackend {
    endpoint: String,
    app_version: String,
}

impl IpcClientBackend {
    pub fn new(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            app_version: env!("CARGO_PKG_VERSION").to_owned(),
        }
    }

    pub fn with_version(endpoint: impl Into<String>, app_version: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            app_version: app_version.into(),
        }
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }
}

impl McpBackend for IpcClientBackend {
    fn execute(&self, request: ToolRequest) -> Result<Value, McpBridgeError> {
        ipc_call(&self.endpoint, &self.app_version, &request)
    }
}

/// Requests a running headless `omni mcp` owner at `agent_endpoint` to transfer its live map,
/// full undo/redo history, and single-owner lock to an opening `omni edit` window (`BAUPLAN.md` §4).
pub fn request_gui_handover(
    agent_endpoint: &str,
    new_gui_endpoint: Option<String>,
) -> Result<SessionHandoverBundle, McpBridgeError> {
    let val = ipc_call(
        agent_endpoint,
        env!("CARGO_PKG_VERSION"),
        &ToolRequest::HandoverToGui {
            new_endpoint: new_gui_endpoint,
        },
    )?;
    serde_json::from_value(val)
        .map_err(|e| McpBridgeError::Protocol(format!("decode session handover bundle: {e}")))
}
