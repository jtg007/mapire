mod cli_secret;
mod cli_secret_exec;
mod commands;
pub mod gui;
mod startup;
#[cfg(test)]
mod tests;

use std::ffi::{OsStr, OsString};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

pub use crate::cli_secret::{CliCheckArgs, CliCompileArgs, CliLookArgs, SecretAssetKind};
pub use crate::commands::connect_or_host_mcp_project;
use omni_session::StarterOptions;

use crate::cli_secret::{
    parse_check_args, parse_compile_args, parse_look_args, parse_secret_asset_args,
};
use crate::cli_secret_exec::{exec_check, exec_compile, exec_look, exec_secret_asset};
use crate::commands::{
    exec_edit, exec_export, exec_import, exec_mcp, exec_rescue, exec_run, exec_status,
};
use crate::gui::{GuiLaunchOptions, Lang};

pub const APP_NAME: &str = "mapire";
pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Action derived from parsing CLI arguments.
#[derive(Debug, Clone, PartialEq)]
pub enum CliAction {
    ShowVersion,
    ShowUsage,
    Run {
        script: PathBuf,
        out: PathBuf,
        export_vmf: Option<PathBuf>,
    },
    Status {
        project_dir: PathBuf,
        as_json: bool,
    },
    Export {
        project_dir: PathBuf,
        out_vmf: PathBuf,
    },
    Rescue {
        bsp: PathBuf,
        project_dir: PathBuf,
    },
    Import {
        vmf: PathBuf,
        project_dir: PathBuf,
    },
    SecretAsset {
        project_dir: PathBuf,
        kind: SecretAssetKind,
        spec_path: PathBuf,
    },
    Check(CliCheckArgs),
    Compile(CliCompileArgs),
    Look(CliLookArgs),
    Mcp {
        project: Option<PathBuf>,
        attach: Option<String>,
    },
    Edit(GuiLaunchOptions),
    UnknownArgument(String),
}

/// Formats the canonical version line printed by `omni`.
pub fn version_string() -> String {
    format!("{APP_NAME} {APP_VERSION}")
}

/// Returns the short usage text shown for `--help` and invalid arguments.
pub fn usage_string() -> &'static str {
    "Usage:\n  \
     mapire-cli [project.mapire | map.vmf]    (opens the editor)\n  \
     mapire-cli [--version | -V | --help | -h]\n  \
     mapire-cli run <commands.json> --out <project.mapire> [--export-vmf <out.vmf>]\n  \
     mapire-cli status <project.mapire> [--json]\n  \
     mapire-cli export <project.mapire> <out.vmf>\n  \
     mapire-cli import <map.vmf> <project.mapire>\n  \
     mapire-cli rescue <map.bsp|addon.gma|game.wad#MAP01> <project.mapire>    (restores and repairs a compiled map, also of other Source games, Half-Life, Quake, Doom and Duke Nukem 3D)\n  \
     mapire-cli secret-asset <project.mapire> <lut|shader|waterlod-minimap> <spec.json>\n  \
     mapire-cli check <project.mapire> [--focus all|rules|terrain|tactics|economy|io|rescue|optimization] [--players 64] [--sim-target <name>] [--sim-output <out>] [--json]\n  \
     mapire-cli compile <project.mapire> [--profile vbsp_only|fast|final_ldr_hdr|cordon_only] [--no-deploy] [--keep-ground] [--json]\n  \
     mapire-cli look <project.mapire> --out <out.png> [--view perspective|top|front|side|quad|contact_sheet] [--from x,y,z] [--at x,y,z] [--width 1280] [--height 720]\n  \
     mapire-cli mcp [--project <project.mapire> | --attach <endpoint>]\n  \
     mapire-cli edit [project.mapire | map.vmf] [--new-empires[=<ground>[:<size>][:<sky>][:<seed>][:props=none|few|many]]] [--ipc <endpoint>] [--headless-screenshot <out.png>] [--lang en|de] [--renderer auto|vulkan|dx12|gl]"
}

/// Parses CLI arguments (excluding the program name in `argv[0]`).
pub fn parse_args<I, S>(args: I) -> CliAction
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    let items: Vec<OsString> = args
        .into_iter()
        .map(|s| s.as_ref().to_os_string())
        .collect();
    // A double click starts without arguments; a file association passes just the map path.
    let Some(first) = items.first() else {
        return CliAction::Edit(GuiLaunchOptions::default());
    };

    let asks_for_help = |arg: &OsString| arg == "--help" || arg == "-h";
    if items.get(1).is_some_and(asks_for_help) && !first.to_string_lossy().starts_with('-') {
        return CliAction::ShowUsage;
    }

    match first.to_str() {
        Some("--version" | "-V") if items.len() == 1 => CliAction::ShowVersion,
        Some("--help" | "-h") if items.len() == 1 => CliAction::ShowUsage,
        Some("--version" | "-V" | "--help" | "-h") => {
            CliAction::UnknownArgument(items[1].to_string_lossy().into_owned())
        }
        Some("run") => parse_run_args(&items[1..]),
        Some("status") => parse_status_args(&items[1..]),
        Some("export") => parse_export_args(&items[1..]),
        Some("import") => parse_import_args(&items[1..]),
        Some("rescue") => parse_rescue_args(&items[1..]),
        Some("secret-asset") => parse_secret_asset_args(&items[1..]),
        Some("check") => parse_check_args(&items[1..]),
        Some("compile") => parse_compile_args(&items[1..]),
        Some("look") => parse_look_args(&items[1..]),
        Some("mcp") => parse_mcp_args(&items[1..]),
        Some("edit") => parse_edit_args(&items[1..]),
        _ if is_map_path(first) => parse_edit_args(&items),
        _ => CliAction::UnknownArgument(first.to_string_lossy().into_owned()),
    }
}

/// `true` for `map.vmf`, `project.mapire`, and `project.mapire/map.toml`.
fn is_map_path(arg: &OsStr) -> bool {
    let path = Path::new(arg);
    let has_ext = |want: &str| {
        path.extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(want))
    };
    has_ext("vmf") || has_ext("mapire") || path.file_name().is_some_and(|name| name == "map.toml")
}

fn parse_run_args(rest: &[OsString]) -> CliAction {
    let Some(script) = rest.first() else {
        return CliAction::UnknownArgument("missing <commands.json> after `run`".to_string());
    };
    let mut out: Option<PathBuf> = None;
    let mut export_vmf: Option<PathBuf> = None;
    let mut i = 1;
    while i < rest.len() {
        match rest[i].to_str() {
            Some("--out") => {
                let Some(val) = rest.get(i + 1) else {
                    return CliAction::UnknownArgument("missing path after `--out`".to_string());
                };
                out = Some(PathBuf::from(val));
                i += 2;
            }
            Some("--export-vmf") => {
                let Some(val) = rest.get(i + 1) else {
                    return CliAction::UnknownArgument(
                        "missing path after `--export-vmf`".to_string(),
                    );
                };
                export_vmf = Some(PathBuf::from(val));
                i += 2;
            }
            _ => {
                return CliAction::UnknownArgument(rest[i].to_string_lossy().into_owned());
            }
        }
    }
    let Some(out) = out else {
        return CliAction::UnknownArgument("missing required `--out <project.mapire>`".to_string());
    };
    CliAction::Run {
        script: PathBuf::from(script),
        out,
        export_vmf,
    }
}

fn parse_status_args(rest: &[OsString]) -> CliAction {
    let Some(project_dir) = rest.first() else {
        return CliAction::UnknownArgument("missing <project.mapire> after `status`".to_string());
    };
    let mut as_json = false;
    for arg in &rest[1..] {
        if arg.to_str() == Some("--json") {
            as_json = true;
        } else {
            return CliAction::UnknownArgument(arg.to_string_lossy().into_owned());
        }
    }
    CliAction::Status {
        project_dir: PathBuf::from(project_dir),
        as_json,
    }
}

fn parse_export_args(rest: &[OsString]) -> CliAction {
    if rest.len() != 2 {
        return CliAction::UnknownArgument(
            "expected `<project.mapire> <out.vmf>` after `export`".to_string(),
        );
    }
    CliAction::Export {
        project_dir: PathBuf::from(&rest[0]),
        out_vmf: PathBuf::from(&rest[1]),
    }
}

fn parse_import_args(rest: &[OsString]) -> CliAction {
    match rest {
        [vmf, project_dir] => CliAction::Import {
            vmf: PathBuf::from(vmf),
            project_dir: PathBuf::from(project_dir),
        },
        _ => CliAction::UnknownArgument(
            "expected `<map.vmf> <project.mapire>` after `import`".to_string(),
        ),
    }
}

fn parse_rescue_args(rest: &[OsString]) -> CliAction {
    match rest {
        [bsp, project_dir] => CliAction::Rescue {
            bsp: PathBuf::from(bsp),
            project_dir: PathBuf::from(project_dir),
        },
        _ => CliAction::UnknownArgument(
            "expected `<map.bsp|addon.gma|game.wad#MAP01> <project.mapire>` after `rescue`"
                .to_string(),
        ),
    }
}

fn parse_mcp_args(rest: &[OsString]) -> CliAction {
    let mut project: Option<PathBuf> = None;
    let mut attach: Option<String> = None;
    let mut i = 0;
    while i < rest.len() {
        match rest[i].to_str() {
            Some("--project") => {
                let Some(val) = rest.get(i + 1) else {
                    return CliAction::UnknownArgument(
                        "missing path after `--project`".to_string(),
                    );
                };
                project = Some(PathBuf::from(val));
                i += 2;
            }
            Some("--attach") => {
                let Some(val) = rest.get(i + 1).and_then(|v| v.to_str()) else {
                    return CliAction::UnknownArgument(
                        "missing UTF-8 endpoint after `--attach`".to_string(),
                    );
                };
                attach = Some(val.to_string());
                i += 2;
            }
            _ => {
                return CliAction::UnknownArgument(rest[i].to_string_lossy().into_owned());
            }
        }
    }
    if project.is_some() && attach.is_some() {
        return CliAction::UnknownArgument("cannot combine `--project` and `--attach`".to_string());
    }
    CliAction::Mcp { project, attach }
}

fn parse_edit_args(rest: &[OsString]) -> CliAction {
    let mut opts = GuiLaunchOptions::default();
    let mut i = 0;
    while i < rest.len() {
        match rest[i].to_str() {
            Some("--new-empires") => {
                opts.starter = Some(StarterOptions::default());
                i += 1;
            }
            Some(flag) if flag.starts_with("--new-empires=") => {
                match StarterOptions::parse(&flag["--new-empires=".len()..]) {
                    Ok(starter) => opts.starter = Some(starter),
                    Err(err) => return CliAction::UnknownArgument(err),
                }
                i += 1;
            }
            Some("--ipc") => {
                let Some(val) = rest.get(i + 1).and_then(|v| v.to_str()) else {
                    return CliAction::UnknownArgument(
                        "missing endpoint after `--ipc`".to_string(),
                    );
                };
                opts.ipc_endpoint = Some(val.to_string());
                i += 2;
            }
            Some("--headless-screenshot") => {
                let Some(val) = rest.get(i + 1) else {
                    return CliAction::UnknownArgument(
                        "missing path after `--headless-screenshot`".to_string(),
                    );
                };
                opts.headless_screenshot = Some(PathBuf::from(val));
                i += 2;
            }
            Some("--lang") => {
                let Some(val) = rest.get(i + 1).and_then(|v| v.to_str()) else {
                    return CliAction::UnknownArgument(
                        "missing `en` or `de` after `--lang`".to_string(),
                    );
                };
                match val.to_ascii_lowercase().as_str() {
                    "en" => opts.lang = Some(Lang::En),
                    "de" => opts.lang = Some(Lang::De),
                    _ => {
                        return CliAction::UnknownArgument(format!(
                            "unsupported `--lang {val}` (use `en` or `de`)"
                        ));
                    }
                }
                i += 2;
            }
            Some("--renderer") => {
                let Some(val) = rest.get(i + 1).and_then(|v| v.to_str()) else {
                    return CliAction::UnknownArgument(
                        "missing `auto|vulkan|dx12|gl` after `--renderer`".to_string(),
                    );
                };
                let Some(backend) = omni_session::GraphicsBackend::parse(val) else {
                    return CliAction::UnknownArgument(format!(
                        "unsupported `--renderer {val}` (use `auto`, `vulkan`, `dx12`, or `gl`)"
                    ));
                };
                opts.renderer = Some(backend);
                i += 2;
            }
            Some(arg) if arg.starts_with("--renderer=") => {
                let val = &arg["--renderer=".len()..];
                let Some(backend) = omni_session::GraphicsBackend::parse(val) else {
                    return CliAction::UnknownArgument(format!(
                        "unsupported `--renderer={val}` (use `auto`, `vulkan`, `dx12`, or `gl`)"
                    ));
                };
                opts.renderer = Some(backend);
                i += 1;
            }
            Some(flag) if flag.starts_with("--") => {
                return CliAction::UnknownArgument(flag.to_string());
            }
            _ => {
                if opts.project_dir.is_some() {
                    return CliAction::UnknownArgument(rest[i].to_string_lossy().into_owned());
                }
                opts.project_dir = Some(PathBuf::from(&rest[i]));
                i += 1;
            }
        }
    }
    CliAction::Edit(opts)
}

/// Process entrypoint that avoids holding a `stdout` lock when starting `omni mcp` or `omni edit`.
pub fn run_from_env() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    startup::apply_stored_tool_folders();
    match parse_args(&args) {
        CliAction::Mcp { project, attach } => {
            return match exec_mcp(project.as_deref(), attach.as_deref()) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    let _ = writeln!(io::stderr(), "Error: {err}");
                    ExitCode::FAILURE
                }
            };
        }
        CliAction::Edit(opts) => {
            startup::install_panic_log();
            return match exec_edit(opts) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => startup::report_editor_error(&err),
            };
        }
        _ => {}
    }
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    run(&args, &mut stdout, &mut stderr)
}

/// Executes the CLI with the given arguments and output streams.
pub fn run<I, S, WOut, WErr>(args: I, stdout: &mut WOut, stderr: &mut WErr) -> ExitCode
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
    WOut: Write,
    WErr: Write,
{
    match parse_args(args) {
        CliAction::ShowVersion => {
            if writeln!(stdout, "{}", version_string()).is_err() {
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
        CliAction::ShowUsage => {
            if writeln!(stdout, "{}", usage_string()).is_err() {
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
        CliAction::Run {
            script,
            out,
            export_vmf,
        } => match exec_run(&script, &out, export_vmf.as_deref(), stdout) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                let _ = writeln!(stderr, "Error: {err}");
                ExitCode::FAILURE
            }
        },
        CliAction::Status {
            project_dir,
            as_json,
        } => match exec_status(&project_dir, as_json, stdout) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                let _ = writeln!(stderr, "Error: {err}");
                ExitCode::FAILURE
            }
        },
        CliAction::Export {
            project_dir,
            out_vmf,
        } => match exec_export(&project_dir, &out_vmf, stdout) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                let _ = writeln!(stderr, "Error: {err}");
                ExitCode::FAILURE
            }
        },
        CliAction::Rescue { bsp, project_dir } => match exec_rescue(&bsp, &project_dir, stdout) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                let _ = writeln!(stderr, "Error: {err}");
                ExitCode::FAILURE
            }
        },
        CliAction::Import { vmf, project_dir } => match exec_import(&vmf, &project_dir, stdout) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                let _ = writeln!(stderr, "Error: {err}");
                ExitCode::FAILURE
            }
        },
        CliAction::SecretAsset {
            project_dir,
            kind,
            spec_path,
        } => match exec_secret_asset(&project_dir, kind, &spec_path, stdout) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                let _ = writeln!(stderr, "Error: {err}");
                ExitCode::FAILURE
            }
        },
        CliAction::Check(check_args) => match exec_check(&check_args, stdout) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                let _ = writeln!(stderr, "Error: {err}");
                ExitCode::FAILURE
            }
        },
        CliAction::Compile(compile_args) => match exec_compile(&compile_args, stdout) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                let _ = writeln!(stderr, "Error: {err}");
                ExitCode::FAILURE
            }
        },
        CliAction::Look(look_args) => match exec_look(&look_args, stdout) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                let _ = writeln!(stderr, "Error: {err}");
                ExitCode::FAILURE
            }
        },
        CliAction::Mcp { project, attach } => {
            match exec_mcp(project.as_deref(), attach.as_deref()) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    let _ = writeln!(stderr, "Error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        CliAction::Edit(opts) => match exec_edit(opts) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                let _ = writeln!(stderr, "Error: {err}");
                ExitCode::FAILURE
            }
        },
        CliAction::UnknownArgument(arg) => {
            let _ = writeln!(stderr, "Unknown argument: {arg}");
            let _ = writeln!(stderr, "{}", usage_string());
            ExitCode::FAILURE
        }
    }
}
