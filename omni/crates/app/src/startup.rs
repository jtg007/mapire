//! Start-up safety net for launches without a terminal: crash log, readable start errors, and
//! opening files or web pages with the operating system.

use std::ffi::OsStr;
use std::fs;
use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::process::{Command, ExitCode, Stdio};

use omni_session::{UserSettings, default_settings_path, user_config_dir};

use crate::APP_VERSION;

/// Name of the log written next to `settings.json`.
pub const ERROR_LOG_NAME: &str = "omni-error.log";

/// Reads the stored game and compiler folders so the CLI and MCP modes use them too.
pub(crate) fn apply_stored_tool_folders() {
    if let Some(path) = default_settings_path() {
        UserSettings::load(&path).0.apply_paths();
    }
}

/// Keeps the usual panic output and additionally writes it to the error log.
pub(crate) fn install_panic_log() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let trace = std::backtrace::Backtrace::force_capture();
        let _ = write_error_log(&format!("{info}\n\n{trace}"));
        previous(info);
    }));
}

/// Reports an editor start error on stderr and, without a terminal, as an opened log file.
pub(crate) fn report_editor_error(err: &str) -> ExitCode {
    let _ = writeln!(io::stderr(), "Error: {err}");
    if !io::stderr().is_terminal()
        && let Some(log) = write_error_log(err)
    {
        let _ = open_with_system(log.as_os_str());
    }
    ExitCode::FAILURE
}

fn write_error_log(message: &str) -> Option<PathBuf> {
    let dir = user_config_dir()?;
    fs::create_dir_all(&dir).ok()?;
    let path = dir.join(ERROR_LOG_NAME);
    fs::write(&path, error_log_text(message)).ok()?;
    Some(path)
}

fn error_log_text(message: &str) -> String {
    format!(
        "Mapire {APP_VERSION} ({} {})\n\n{}\n\nMapire konnte nicht weiterlaufen. / Mapire could not continue.\n",
        std::env::consts::OS,
        std::env::consts::ARCH,
        message.trim_end()
    )
}

/// Opens a file or `https://` page with the program the operating system has registered for it.
pub(crate) fn open_with_system(target: &OsStr) -> io::Result<()> {
    let mut cmd = if cfg!(windows) {
        let mut cmd = Command::new("rundll32.exe");
        cmd.arg("url.dll,FileProtocolHandler");
        cmd
    } else {
        Command::new("xdg-open")
    };
    cmd.arg(target)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map(|mut child| {
            // Reap the short-lived helper so it never stays behind as a zombie process.
            std::thread::spawn(move || child.wait());
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_log_names_version_system_and_cause() {
        let text = error_log_text("create GPU surface: no adapter\n");
        assert!(text.starts_with(&format!("Mapire {APP_VERSION} (")));
        assert!(text.contains(std::env::consts::OS));
        assert!(text.contains("create GPU surface: no adapter"));
    }
}
