use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use omni_mcp::{
    IpcClientBackend, IpcServer, LocalSessionBackend, McpBackend, default_window_endpoint,
    run_stdio_blocking,
};
use omni_session::{CompilerTrial, Session, SessionError, rescue_bsp_to_project};

use crate::gui::{GuiLaunchOptions, ViewLookProvider, run_gui};

pub(crate) fn exec_run<WOut: Write>(
    script_path: &Path,
    project_dir: &Path,
    export_vmf: Option<&Path>,
    stdout: &mut WOut,
) -> Result<(), String> {
    let raw = fs::read_to_string(script_path)
        .map_err(|err| format!("failed to read `{}`: {err}", script_path.display()))?;
    let commands_json: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|err| format!("failed to parse `{}` as JSON: {err}", script_path.display()))?;

    let mut session = if project_dir.join("map.toml").is_file() {
        Session::open(project_dir)
            .map_err(|err| format!("failed to open `{}`: {err}", project_dir.display()))?
    } else {
        Session::new_in_memory()
    };

    let summary = session
        .apply_json(&commands_json)
        .map_err(|err| format!("failed to apply commands: {err}"))?;

    if session.project_dir().is_some() {
        session
            .save()
            .map_err(|err| format!("failed to save `{}`: {err}", project_dir.display()))?;
    } else {
        session
            .save_as(project_dir)
            .map_err(|err| format!("failed to save `{}`: {err}", project_dir.display()))?;
    }

    let overview = session.overview();
    writeln!(
        stdout,
        "Saved {} ({} blocks, {} entities, {} created, {} modified, {} deleted)",
        project_dir.display(),
        overview.blocks,
        overview.entities,
        summary.created_ids.len(),
        summary.modified_ids.len(),
        summary.deleted_ids.len(),
    )
    .map_err(|err| format!("stdout write error: {err}"))?;

    if let Some(vmf_path) = export_vmf {
        session
            .export_vmf(vmf_path)
            .map_err(|err| format!("failed to export VMF `{}`: {err}", vmf_path.display()))?;
        writeln!(stdout, "Exported {}", vmf_path.display())
            .map_err(|err| format!("stdout write error: {err}"))?;
    }

    Ok(())
}

pub(crate) fn exec_status<WOut: Write>(
    project_dir: &Path,
    as_json: bool,
    stdout: &mut WOut,
) -> Result<(), String> {
    let session = Session::open(project_dir)
        .map_err(|err| format!("failed to open `{}`: {err}", project_dir.display()))?;
    let overview = session.overview();

    if as_json {
        let json = serde_json::to_string_pretty(&overview)
            .map_err(|err| format!("failed to serialize overview: {err}"))?;
        writeln!(stdout, "{json}").map_err(|err| format!("stdout write error: {err}"))?;
        return Ok(());
    }

    writeln!(stdout, "map: {}", overview.map_name)
        .map_err(|err| format!("stdout write error: {err}"))?;
    writeln!(
        stdout,
        "blocks: {}, entities: {}, undo_depth: {}, redo_depth: {}",
        overview.blocks, overview.entities, overview.undo_depth, overview.redo_depth
    )
    .map_err(|err| format!("stdout write error: {err}"))?;
    writeln!(
        stdout,
        "dirty: {}, recovered_from_autosave: {}",
        overview.dirty, overview.recovered_from_autosave
    )
    .map_err(|err| format!("stdout write error: {err}"))?;
    if !overview.warnings.is_empty() {
        writeln!(stdout, "warnings: {}", overview.warnings.join("; "))
            .map_err(|err| format!("stdout write error: {err}"))?;
    }

    Ok(())
}

pub(crate) fn exec_export<WOut: Write>(
    project_dir: &Path,
    out_vmf: &Path,
    stdout: &mut WOut,
) -> Result<(), String> {
    let session = Session::open(project_dir)
        .map_err(|err| format!("failed to open `{}`: {err}", project_dir.display()))?;
    session
        .export_vmf(out_vmf)
        .map_err(|err| format!("failed to export VMF `{}`: {err}", out_vmf.display()))?;
    let overview = session.overview();
    writeln!(
        stdout,
        "Exported {} ({} blocks, {} entities)",
        out_vmf.display(),
        overview.blocks,
        overview.entities,
    )
    .map_err(|err| format!("stdout write error: {err}"))?;
    Ok(())
}

/// Turns a `.vmf` into a project folder, including the materials that lie next to it.
pub(crate) fn exec_import<WOut: Write>(
    vmf: &Path,
    project_dir: &Path,
    stdout: &mut WOut,
) -> Result<(), String> {
    if project_dir.join("map.toml").exists() {
        return Err(format!(
            "`{}` is a project already; choose a new folder",
            project_dir.display()
        ));
    }
    let session = Session::import_vmf_into(vmf, project_dir)
        .map_err(|err| format!("failed to import `{}`: {err}", vmf.display()))?;
    let overview = session.overview();
    writeln!(
        stdout,
        "Imported {} ({} blocks, {} entities)",
        project_dir.display(),
        overview.blocks,
        overview.entities,
    )
    .map_err(|err| format!("stdout write error: {err}"))
}

/// Turns a compiled `.bsp` into a repaired project and says what was repaired and what is left.
pub(crate) fn exec_rescue<WOut: Write>(
    bsp: &Path,
    project_dir: &Path,
    stdout: &mut WOut,
) -> Result<(), String> {
    let (session, outcome) = rescue_bsp_to_project(bsp, project_dir, &Default::default())?;
    let overview = session.overview();
    let mut lines = vec![format!(
        "Restored {} ({} blocks, {} entities)",
        project_dir.display(),
        overview.blocks,
        overview.entities,
    )];
    lines.extend(outcome.warnings.iter().map(|w| format!("note: {w}")));
    let found = outcome.before.findings.iter();
    lines.extend(found.map(|f| format!("found: {}", f.title_en)));
    let left = outcome.after.findings.iter();
    lines.extend(left.map(|f| format!("still open: {}", f.title_en)));
    lines.push(match outcome.compiler {
        CompilerTrial::Builds { closed_gaps: 0 } => "The map builds.".to_owned(),
        CompilerTrial::Builds { closed_gaps } => {
            format!("The map builds; {closed_gaps} hairline gap(s) between walls are closed.")
        }
        CompilerTrial::Leaks => "still open: the map has a hole (leak)".to_owned(),
        CompilerTrial::Fails => "still open: the compiler stops with an error".to_owned(),
        CompilerTrial::NotTried => "note: not built, the game was not found".to_owned(),
    });
    writeln!(stdout, "{}", lines.join("\n")).map_err(|err| format!("stdout write error: {err}"))
}

/// Connects to an already-open project owner via `owner.lock` IPC endpoint, or opens `dir` as
/// a headless MCP owner and binds a local `IpcServer` so peers/GUI windows can attach or hand over.
pub fn connect_or_host_mcp_project(
    dir: &Path,
) -> Result<(Arc<dyn McpBackend>, Option<IpcServer>), String> {
    let open_res = if dir.join("map.toml").is_file() {
        Session::open(dir)
    } else {
        Session::new_in(dir)
    };
    match open_res {
        Ok(mut session) => {
            let ep = default_window_endpoint("mcp")
                .map_err(|err| format!("resolve MCP IPC endpoint: {err}"))?;
            session
                .set_owner_ipc_endpoint(Some(ep.clone()), true)
                .map_err(|err| format!("publish owner IPC endpoint: {err}"))?;
            let local = Arc::new(LocalSessionBackend::new(session));
            local.set_look_provider(Arc::new(ViewLookProvider::new()));
            let ipc_server = IpcServer::bind(&ep, local.clone() as Arc<dyn McpBackend>)
                .map_err(|err| format!("start MCP IPC server `{ep}`: {err}"))?;
            Ok((local as Arc<dyn McpBackend>, Some(ipc_server)))
        }
        Err(SessionError::AlreadyOwned {
            ipc_endpoint: Some(ep),
            ..
        }) => Ok((Arc::new(IpcClientBackend::new(ep)), None)),
        Err(err) => Err(format!("failed to open `{}`: {err}", dir.display())),
    }
}

pub(crate) fn exec_mcp(project: Option<&Path>, attach: Option<&str>) -> Result<(), String> {
    let (backend, _ipc_server): (Arc<dyn McpBackend>, Option<IpcServer>) = match (project, attach) {
        (Some(_), Some(_)) => {
            return Err("cannot specify both `--project` and `--attach`".to_string());
        }
        (None, Some(endpoint)) => (Arc::new(IpcClientBackend::new(endpoint)), None),
        (Some(dir), None) => connect_or_host_mcp_project(dir)?,
        (None, None) => {
            let local = LocalSessionBackend::new(Session::new_in_memory());
            local.set_look_provider(Arc::new(ViewLookProvider::new()));
            (Arc::new(local), None)
        }
    };

    run_stdio_blocking(backend).map_err(|err| format!("MCP server error: {err}"))
}

pub(crate) fn exec_edit(opts: GuiLaunchOptions) -> Result<(), String> {
    run_gui(opts)
}
