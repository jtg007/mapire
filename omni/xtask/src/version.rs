//! The version in `Cargo.toml` names the beta that is being worked on, not one that is already out.
//!
//! GitHub never writes to the source, so somebody has to raise the number after each release.
//! Otherwise local builds call themselves by an outdated version.

use std::path::Path;
use std::process::Command;

/// Checks `Cargo.toml` against the newest release; `Ok` holds the line to print.
pub fn check_workspace(workspace_root: &Path) -> Result<String, String> {
    let manifest = workspace_root.join("Cargo.toml");
    let manifest = std::fs::read_to_string(&manifest)
        .map_err(|e| format!("cannot read `{}`: {e}", manifest.display()))?;
    let version = workspace_version(&manifest).ok_or("no workspace version in Cargo.toml")?;
    if std::env::var_os("CI").is_some() {
        return Ok(format!("{version}, GitHub picks the number of a release"));
    }
    // The releases are made on GitHub, so tags on this computer may be old.
    let online = git(workspace_root, &["ls-remote", "--tags", "origin", "v3*"]);
    let is_online = online.is_some();
    let tags = online.or_else(|| git(workspace_root, &["tag", "--list", "v3*"]));
    match newest(&tags.unwrap_or_default()) {
        Some(last) if beta_of(&version).is_some_and(|own| own <= last) => Err(format!(
            "Cargo.toml says {version}, but beta.{last} is already released. Set the workspace \
             version to beta.{}, which GitHub will publish next.",
            last + 1
        )),
        _ if is_online => Ok(version),
        _ => Ok(format!("{version}, offline: compared with local tags only")),
    }
}

fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(dir)
        .env("GIT_TERMINAL_PROMPT", "0")
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    out.status.success().then_some(text)
}

fn workspace_version(manifest: &str) -> Option<String> {
    let line = manifest.lines().find(|l| l.starts_with("version = "))?;
    Some(line.split('"').nth(1)?.to_owned())
}

/// `7` for `3.0.0-beta.7`.
fn beta_of(version: &str) -> Option<u32> {
    version.rsplit_once("-beta.")?.1.trim().parse().ok()
}

fn newest(tags: &str) -> Option<u32> {
    tags.lines().filter_map(beta_of).max()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_newest_release_is_found_by_number_not_by_order() {
        let tags = "a\trefs/tags/v3.0.0-beta.10\nb\trefs/tags/v3.0.0-beta.9\n\
                    c\trefs/tags/v3.0.0-beta.9^{}\n";
        assert_eq!(newest(tags), Some(10));
        assert_eq!(newest(""), None);
        let manifest = "[workspace.package]\nversion = \"3.0.0-beta.6\"\n";
        assert_eq!(workspace_version(manifest).as_deref(), Some("3.0.0-beta.6"));
        assert_eq!(beta_of("3.0.0-beta.6"), Some(6));
    }
}
