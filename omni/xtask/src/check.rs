use std::path::Path;

use crate::arch;
use crate::lines::{self, LineCheckReport};
use crate::runner;
use crate::version;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckOptions {
    pub wine: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QuickOptions {
    pub packages: Vec<String>,
    pub test_targets: Vec<String>,
    pub lib_only: bool,
}

pub fn run_quick(workspace_root: &Path, options: &QuickOptions) -> Result<(), String> {
    let total_steps = 4;

    run_arch_and_hygiene_step(workspace_root, 1, total_steps)?;
    run_line_count_step(workspace_root, 2, total_steps)?;

    println!("[3/{total_steps}] Formatting (cargo fmt)");
    runner::run_fmt(workspace_root)?;

    let scope_label = if options.packages.is_empty() {
        "workspace (lib + bins)".to_owned()
    } else {
        options.packages.join(", ")
    };
    println!("[4/{total_steps}] Targeted clippy & tests ({scope_label})");
    runner::run_clippy_packages(workspace_root, &options.packages)?;
    runner::run_tests_quick(
        workspace_root,
        &options.packages,
        &options.test_targets,
        options.lib_only,
    )?;

    println!("Quick gate passed ({total_steps}/{total_steps}).");
    Ok(())
}

pub fn run_check(workspace_root: &Path, options: CheckOptions) -> Result<(), String> {
    let total_steps = if options.wine { 7 } else { 6 };

    run_arch_and_hygiene_step(workspace_root, 1, total_steps)?;
    run_line_count_step(workspace_root, 2, total_steps)?;

    println!("[3/{total_steps}] Formatting (cargo fmt)");
    runner::run_fmt(workspace_root)?;

    println!("[4/{total_steps}] Lints (cargo clippy)");
    runner::run_clippy(workspace_root)?;

    println!("[5/{total_steps}] Tests (cargo test)");
    runner::run_tests(workspace_root)?;

    println!("[6/{total_steps}] Licenses (cargo deny)");
    runner::run_deny(workspace_root)?;

    if options.wine {
        println!("[7/{total_steps}] Windows cross-check via Wine (x86_64-pc-windows-gnu)");
        runner::run_wine_check(workspace_root)?;
    }

    println!("All {total_steps} checks passed.");
    Ok(())
}

pub fn run_prune(workspace_root: &Path) -> Result<(), String> {
    let report = runner::prune_workspace_targets(workspace_root)?;
    let freed_mib = report.freed_bytes as f64 / (1024.0 * 1024.0);
    println!(
        "Pruned {} stale target artifact(s) ({freed_mib:.1} MiB freed).",
        report.removed_files
    );
    Ok(())
}

fn run_arch_and_hygiene_step(
    workspace_root: &Path,
    step: usize,
    total_steps: usize,
) -> Result<(), String> {
    println!("[{step}/{total_steps}] Architecture, dependency & code-hygiene boundaries");
    match arch::check_workspace(workspace_root) {
        Ok(crate_count) => {
            println!(
                "  ok ({crate_count} crate(s) verified: deps, std::fs, libm trig, popups, stubs)"
            );
            Ok(())
        }
        Err(errors) => Err(format_violations(
            "Architecture & hygiene check failed",
            &errors,
        )),
    }
}

fn run_line_count_step(
    workspace_root: &Path,
    step: usize,
    total_steps: usize,
) -> Result<(), String> {
    println!(
        "[{step}/{total_steps}] Rust file line counts (<= {} lines) & version",
        lines::MAX_RUST_FILE_LINES
    );
    match lines::check_workspace_report(workspace_root) {
        Ok(report) => {
            print_line_report(&report);
            let version = version::check_workspace(workspace_root)?;
            println!("  ok (version {version})");
            Ok(())
        }
        Err(errors) => Err(format_violations("Line-count check failed", &errors)),
    }
}

fn print_line_report(report: &LineCheckReport) {
    println!("  ok ({} Rust file(s) verified)", report.file_count);
    if !report.near_limit.is_empty() {
        let preview = report
            .near_limit
            .iter()
            .take(5)
            .map(|item| format!("{} ({})", item.relative_path, item.line_count))
            .collect::<Vec<_>>()
            .join(", ");
        let suffix = if report.near_limit.len() > 5 {
            format!(", +{} more", report.near_limit.len() - 5)
        } else {
            String::new()
        };
        println!(
            "  note: {} file(s) at >= {}/{} lines (split before adding features): {preview}{suffix}",
            report.near_limit.len(),
            lines::WARN_RUST_FILE_LINES,
            lines::MAX_RUST_FILE_LINES
        );
    }
}

fn format_violations(header: &str, errors: &[String]) -> String {
    let mut message = format!("{header} ({} issue(s)):", errors.len());
    for error in errors {
        message.push_str("\n  - ");
        message.push_str(error);
    }
    message
}
