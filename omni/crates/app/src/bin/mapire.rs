//! Editor start for double clicks and file associations. On Windows this binary opens no console
//! window; `mapire-cli` is the command line and MCP binary.
#![cfg_attr(windows, windows_subsystem = "windows")]

use std::process::ExitCode;

fn main() -> ExitCode {
    omni_app::run_from_env()
}
