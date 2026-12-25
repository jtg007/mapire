use std::collections::BTreeMap;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::SystemTime;

const WINDOWS_GNU_TARGET: &str = "x86_64-pc-windows-gnu";
const KEEP_RECENT_EXECUTABLES: usize = 2;
const KEEP_RECENT_WORKSPACE_RLIBS: usize = 3;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PruneReport {
    pub removed_files: usize,
    pub freed_bytes: u64,
}

pub fn run_fmt(workspace_root: &Path) -> Result<(), String> {
    run_cargo(workspace_root, &["fmt", "--all", "--", "--check"])
}

pub fn run_clippy(workspace_root: &Path) -> Result<(), String> {
    run_cargo(
        workspace_root,
        &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
    )
}

pub fn run_clippy_packages(workspace_root: &Path, packages: &[String]) -> Result<(), String> {
    if packages.is_empty() {
        return run_clippy(workspace_root);
    }

    let mut args: Vec<&str> = vec!["clippy"];
    for pkg in packages {
        args.push("-p");
        args.push(pkg.as_str());
    }
    args.extend(["--all-targets", "--", "-D", "warnings"]);
    run_cargo(workspace_root, &args)
}

pub fn run_tests(workspace_root: &Path) -> Result<(), String> {
    let result = run_cargo(workspace_root, &["test", "--workspace"]);
    let _ = prune_workspace_targets(workspace_root);
    result
}

pub fn run_tests_quick(
    workspace_root: &Path,
    packages: &[String],
    test_targets: &[String],
    lib_only: bool,
) -> Result<(), String> {
    let mut args: Vec<&str> = vec!["test"];
    if packages.is_empty() {
        args.push("--workspace");
        if test_targets.is_empty() {
            args.push("--lib");
            if !lib_only {
                args.push("--bins");
            }
        }
    } else {
        for pkg in packages {
            args.push("-p");
            args.push(pkg.as_str());
        }
        if lib_only {
            args.push("--lib");
        }
    }

    for target in test_targets {
        args.push("--test");
        args.push(target.as_str());
    }

    let result = run_cargo(workspace_root, &args);
    let _ = prune_workspace_targets(workspace_root);
    result
}

pub fn run_deny(workspace_root: &Path) -> Result<(), String> {
    ensure_cargo_deny_installed(workspace_root)?;
    run_cargo(workspace_root, &["deny", "check", "licenses"])
}

pub fn run_wine_check(workspace_root: &Path) -> Result<(), String> {
    if !cfg!(target_os = "linux") {
        return Err(
            "`--wine` is only supported on Linux (on Windows, `cargo xtask check` runs natively)"
                .to_owned(),
        );
    }

    ensure_tool_available(
        "wine",
        &["--version"],
        "install Wine to run Windows cross-checks",
    )?;

    run_cargo(
        workspace_root,
        &[
            "clippy",
            "--workspace",
            "--exclude",
            "xtask",
            "--target",
            WINDOWS_GNU_TARGET,
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
    )?;

    run_cargo(
        workspace_root,
        &[
            "test",
            "--workspace",
            "--exclude",
            "xtask",
            "--target",
            WINDOWS_GNU_TARGET,
        ],
    )?;

    run_cargo(
        workspace_root,
        &[
            "build",
            "--package",
            "omni-app",
            "--bin",
            "mapire-cli",
            "--target",
            WINDOWS_GNU_TARGET,
        ],
    )?;

    let exe_path = target_dir(workspace_root)
        .join(WINDOWS_GNU_TARGET)
        .join("debug")
        .join("mapire-cli.exe");
    if !exe_path.is_file() {
        return Err(format!(
            "expected Windows binary `{}` was not produced",
            exe_path.display()
        ));
    }

    verify_wine_binary(workspace_root, &exe_path, &["--version"], "mapire ")?;
    verify_wine_binary(workspace_root, &exe_path, &["--help"], "Usage:")?;
    let _ = prune_workspace_targets(workspace_root);

    Ok(())
}

pub fn prune_workspace_targets(workspace_root: &Path) -> Result<PruneReport, String> {
    prune_stale_target_artifacts(
        &target_dir(workspace_root),
        KEEP_RECENT_EXECUTABLES,
        KEEP_RECENT_WORKSPACE_RLIBS,
    )
}

pub fn prune_stale_target_artifacts(
    target_root: &Path,
    keep_executables: usize,
    keep_workspace_rlibs: usize,
) -> Result<PruneReport, String> {
    let mut total = PruneReport::default();
    let deps_dirs = [
        target_root.join("debug").join("deps"),
        target_root
            .join(WINDOWS_GNU_TARGET)
            .join("debug")
            .join("deps"),
    ];

    for deps_dir in deps_dirs {
        if deps_dir.is_dir() {
            let sub = prune_deps_dir(&deps_dir, keep_executables, keep_workspace_rlibs)?;
            total.removed_files += sub.removed_files;
            total.freed_bytes += sub.freed_bytes;
        }
    }

    Ok(total)
}

#[derive(Debug)]
struct HashedArtifact {
    path: PathBuf,
    stem_with_hash: String,
    modified: SystemTime,
}

fn prune_deps_dir(
    deps_dir: &Path,
    keep_executables: usize,
    keep_workspace_rlibs: usize,
) -> Result<PruneReport, String> {
    let entries = fs::read_dir(deps_dir)
        .map_err(|err| format!("failed to read `{}`: {err}", deps_dir.display()))?;

    let mut exe_groups: BTreeMap<(String, bool), Vec<HashedArtifact>> = BTreeMap::new();
    let mut rlib_groups: BTreeMap<String, Vec<HashedArtifact>> = BTreeMap::new();

    for entry in entries {
        let entry =
            entry.map_err(|err| format!("failed to read `{}` entry: {err}", deps_dir.display()))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let modified = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);

        if let Some(stem_with_hash) = file_name.strip_suffix(".rlib") {
            if stem_with_hash.starts_with("libomni_")
                && let Some((base, _)) = split_cargo_hash(stem_with_hash)
            {
                let base_key = base.to_owned();
                let stem_owned = stem_with_hash.to_owned();
                rlib_groups
                    .entry(base_key)
                    .or_default()
                    .push(HashedArtifact {
                        path,
                        stem_with_hash: stem_owned,
                        modified,
                    });
            }
            continue;
        }

        let (stem_with_hash, is_win_exe) = if let Some(s) = file_name.strip_suffix(".exe") {
            (s, true)
        } else if !file_name.contains('.') && !file_name.starts_with("lib") {
            (file_name, false)
        } else {
            continue;
        };

        if let Some((base, _)) = split_cargo_hash(stem_with_hash) {
            let base_key = base.to_owned();
            let stem_owned = stem_with_hash.to_owned();
            exe_groups
                .entry((base_key, is_win_exe))
                .or_default()
                .push(HashedArtifact {
                    path,
                    stem_with_hash: stem_owned,
                    modified,
                });
        }
    }

    let mut report = PruneReport::default();

    for mut group in exe_groups.into_values() {
        sort_newest_first(&mut group);
        for stale in group.into_iter().skip(keep_executables) {
            remove_file_counted(&stale.path, &mut report);
            remove_file_counted(
                &deps_dir.join(format!("{}.d", stale.stem_with_hash)),
                &mut report,
            );
            remove_file_counted(
                &deps_dir.join(format!("{}.pdb", stale.stem_with_hash)),
                &mut report,
            );
        }
    }

    for mut group in rlib_groups.into_values() {
        sort_newest_first(&mut group);
        for stale in group.into_iter().skip(keep_workspace_rlibs) {
            remove_file_counted(&stale.path, &mut report);
            remove_file_counted(
                &deps_dir.join(format!("{}.rmeta", stale.stem_with_hash)),
                &mut report,
            );
            remove_file_counted(
                &deps_dir.join(format!("{}.d", stale.stem_with_hash)),
                &mut report,
            );
        }
    }

    Ok(report)
}

fn split_cargo_hash(stem_with_hash: &str) -> Option<(&str, &str)> {
    let (base, hash) = stem_with_hash.rsplit_once('-')?;
    if !base.is_empty() && hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some((base, hash))
    } else {
        None
    }
}

fn sort_newest_first(items: &mut [HashedArtifact]) {
    items.sort_by(|a, b| {
        b.modified
            .cmp(&a.modified)
            .then_with(|| b.stem_with_hash.cmp(&a.stem_with_hash))
    });
}

fn remove_file_counted(path: &Path, report: &mut PruneReport) {
    if let Ok(meta) = fs::metadata(path)
        && meta.is_file()
        && fs::remove_file(path).is_ok()
    {
        report.removed_files += 1;
        report.freed_bytes += meta.len();
    }
}

fn verify_wine_binary(
    workspace_root: &Path,
    exe_path: &Path,
    args: &[&str],
    expected_prefix: &str,
) -> Result<(), String> {
    let mut cmd = Command::new("wine");
    cmd.current_dir(workspace_root).arg(exe_path).args(args);
    if env::var_os("WINEDEBUG").is_none() {
        cmd.env("WINEDEBUG", "-all");
    }

    let output = cmd.output().map_err(|err| {
        format!(
            "failed to run `wine {} {}`: {err}",
            exe_path.display(),
            args.join(" ")
        )
    })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "`wine {} {}` failed with status {}: {}",
            exe_path.display(),
            args.join(" "),
            output.status,
            stderr.trim()
        ));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let trimmed = stdout.trim();
    if !trimmed.starts_with(expected_prefix) || trimmed.len() <= expected_prefix.len() {
        return Err(format!(
            "unexpected output from `wine {} {}`: expected `{expected_prefix}...`, got `{trimmed}`",
            exe_path.display(),
            args.join(" ")
        ));
    }

    let first_line = trimmed.lines().next().unwrap_or(trimmed);
    println!("  wine output ({}): {first_line}", format_args_label(args));
    Ok(())
}

fn format_args_label(args: &[&str]) -> String {
    if args.is_empty() {
        "no args".to_owned()
    } else {
        args.join(" ")
    }
}

fn ensure_cargo_deny_installed(workspace_root: &Path) -> Result<(), String> {
    let cargo = cargo_executable();
    let output = Command::new(&cargo)
        .current_dir(workspace_root)
        .args(["deny", "--version"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|err| format!("failed to invoke `{}`: {err}", cargo.to_string_lossy()))?;

    if !output.status.success() {
        return Err(
            "cargo-deny is not installed. After user approval, install it with: \
             `cargo install --locked cargo-deny`"
                .to_owned(),
        );
    }

    Ok(())
}

fn ensure_tool_available(program: &str, args: &[&str], hint: &str) -> Result<(), String> {
    let status = Command::new(program)
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|err| format!("required tool `{program}` not available ({err}); {hint}"))?;

    if !status.success() {
        return Err(format!(
            "required tool `{program}` exited with {status}; {hint}"
        ));
    }

    Ok(())
}

fn run_cargo(workspace_root: &Path, args: &[&str]) -> Result<(), String> {
    let cargo = cargo_executable();
    let status = Command::new(&cargo)
        .current_dir(workspace_root)
        .args(args)
        .status()
        .map_err(|err| format!("failed to run `cargo {}`: {err}", args.join(" ")))?;

    if status.success() {
        Ok(())
    } else {
        Err(format!("`cargo {}` failed with {status}", args.join(" ")))
    }
}

fn cargo_executable() -> OsString {
    env::var_os("CARGO").unwrap_or_else(|| OsString::from("cargo"))
}

fn target_dir(workspace_root: &Path) -> PathBuf {
    env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace_root.join("target"))
}
