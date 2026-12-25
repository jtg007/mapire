use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::arch;
use crate::check::{CheckOptions, QuickOptions};
use crate::fs_guard;
use crate::hygiene;
use crate::lines;
use crate::runner;
use crate::{CommandAction, parse_args};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempWorkspace {
    root: PathBuf,
}

impl TempWorkspace {
    fn new(label: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let root = env::temp_dir().join(format!("omni_xtask_test_{label}_{pid}_{id}"));
        if root.exists() {
            let _ = fs::remove_dir_all(&root);
        }
        fs::create_dir_all(&root).expect("create temp workspace");
        Self { root }
    }

    fn path(&self) -> &Path {
        &self.root
    }

    fn write(&self, rel: &str, content: &str) {
        let full = self.root.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(full, content).expect("write test file");
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn seed_valid_workspace(ws: &TempWorkspace) {
    ws.write(
        "crates/map/Cargo.toml",
        "[package]\nname = \"omni-map\"\nversion = \"0.1.0\"\n",
    );
    ws.write("crates/map/src/lib.rs", "pub fn id() -> u32 { 1 }\n");

    ws.write(
        "crates/commands/Cargo.toml",
        "[package]\nname = \"omni-commands\"\nversion = \"0.1.0\"\n\
         [dependencies]\nomni-map = { path = \"../map\" }\n",
    );
    ws.write("crates/commands/src/lib.rs", "pub fn noop() {}\n");

    ws.write(
        "crates/source/Cargo.toml",
        "[package]\nname = \"omni-source\"\nversion = \"0.1.0\"\n\
         [dependencies]\nomni-map = { path = \"../map\" }\n",
    );
    ws.write(
        "crates/source/src/lib.rs",
        "pub fn read_vmf(p: &std::path::Path) -> std::io::Result<String> { std::fs::read_to_string(p) }\n",
    );

    ws.write(
        "crates/session/Cargo.toml",
        "[package]\nname = \"omni-session\"\nversion = \"0.1.0\"\n\
         [dependencies]\nomni-map = { path = \"../map\" }\n\
         omni-commands = { path = \"../commands\" }\n\
         omni-source = { path = \"../source\" }\n",
    );
    ws.write("crates/session/src/lib.rs", "pub struct Session;\n");

    ws.write(
        "crates/mcp/Cargo.toml",
        "[package]\nname = \"omni-mcp\"\nversion = \"0.1.0\"\n\
         [dependencies]\nomni-session = { path = \"../session\" }\n",
    );
    ws.write("crates/mcp/src/lib.rs", "pub struct Server;\n");

    ws.write(
        "crates/view/Cargo.toml",
        "[package]\nname = \"omni-view\"\nversion = \"0.1.0\"\n\
         [dependencies]\nomni-map = { path = \"../map\" }\n",
    );
    ws.write("crates/view/src/lib.rs", "pub struct Viewport;\n");

    ws.write(
        "crates/app/Cargo.toml",
        "[package]\nname = \"omni-app\"\nversion = \"0.1.0\"\n\
         [dependencies]\nomni-session = { path = \"../session\" }\n\
         omni-view = { path = \"../view\" }\n\
         omni-mcp = { path = \"../mcp\" }\n",
    );
    ws.write("crates/app/src/main.rs", "fn main() {}\n");
}

#[test]
fn valid_workspace_passes_arch_and_lines() {
    let ws = TempWorkspace::new("valid");
    seed_valid_workspace(&ws);

    let crate_count = arch::check_workspace(ws.path()).expect("valid architecture should pass");
    assert_eq!(crate_count, 7);

    let file_count = lines::check_workspace(ws.path()).expect("short files should pass");
    assert_eq!(file_count, 7);
}

#[test]
fn forbidden_direct_dependency_fails() {
    let ws = TempWorkspace::new("forbid_direct");
    seed_valid_workspace(&ws);
    ws.write(
        "crates/map/Cargo.toml",
        "[package]\nname = \"omni-map\"\nversion = \"0.1.0\"\n\
         [dependencies]\nomni-source = { path = \"../source\" }\n",
    );

    let errors = arch::check_workspace(ws.path()).expect_err("omni-map -> omni-source must fail");
    assert!(
        errors
            .iter()
            .any(|e| e.contains("omni-map") && e.contains("omni-source")),
        "unexpected errors: {errors:?}"
    );
}

#[test]
fn forbidden_app_to_map_and_renamed_dep_fails() {
    let ws = TempWorkspace::new("forbid_renamed");
    seed_valid_workspace(&ws);
    ws.write(
        "crates/app/Cargo.toml",
        "[package]\nname = \"omni-app\"\nversion = \"0.1.0\"\n\
         [dependencies]\nsecret_map = { package = \"omni-map\", path = \"../map\" }\n",
    );

    let errors =
        arch::check_workspace(ws.path()).expect_err("renamed omni-app -> omni-map must fail");
    assert!(
        errors
            .iter()
            .any(|e| e.contains("omni-app") && e.contains("omni-map") && e.contains("secret_map")),
        "unexpected errors: {errors:?}"
    );
}

#[test]
fn forbidden_dev_build_and_target_deps_fail() {
    let ws = TempWorkspace::new("forbid_sections");
    seed_valid_workspace(&ws);
    ws.write(
        "crates/map/Cargo.toml",
        "[package]\nname = \"omni-map\"\nversion = \"0.1.0\"\n\
         [dev-dependencies]\nomni-commands = { path = \"../commands\" }\n\
         [build-dependencies]\nomni-view = { path = \"../view\" }\n\
         [target.'cfg(windows)'.dependencies]\nomni-session = { path = \"../session\" }\n",
    );

    let errors =
        arch::check_workspace(ws.path()).expect_err("all dependency sections must be checked");
    assert!(
        errors
            .iter()
            .any(|e| e.contains("dev-dependencies") && e.contains("omni-commands"))
    );
    assert!(
        errors
            .iter()
            .any(|e| e.contains("build-dependencies") && e.contains("omni-view"))
    );
    assert!(
        errors
            .iter()
            .any(|e| e.contains("target.cfg(windows).dependencies") && e.contains("omni-session"))
    );
}

#[test]
fn unknown_crate_in_crates_dir_fails_with_bauplan_reference() {
    let ws = TempWorkspace::new("unknown_crate");
    seed_valid_workspace(&ws);
    ws.write(
        "crates/mystery/Cargo.toml",
        "[package]\nname = \"omni-mystery\"\nversion = \"0.1.0\"\n",
    );

    let errors = arch::check_workspace(ws.path()).expect_err("unregistered crate must fail");
    assert!(
        errors
            .iter()
            .any(|e| e.contains("omni-mystery") && e.contains("BAUPLAN.md")),
        "unexpected errors: {errors:?}"
    );
}

#[test]
fn line_count_limit_allows_600_and_rejects_601() {
    let ws = TempWorkspace::new("line_limit");
    let exactly_600 = "let _ = 1;\n".repeat(600);
    ws.write("crates/map/src/exact.rs", &exactly_600);
    ws.write("xtask/src/ok.rs", &exactly_600);
    assert!(lines::check_workspace(ws.path()).is_ok());

    let lines_601 = "let _ = 1;\n".repeat(601);
    ws.write("crates/map/src/too_long.rs", &lines_601);
    ws.write("xtask/src/also_too_long.rs", &lines_601);
    let errors = lines::check_workspace(ws.path()).expect_err("601-line files must fail");
    assert!(
        errors
            .iter()
            .any(|e| e.contains("crates/map/src/too_long.rs") && e.contains("601")),
        "unexpected errors: {errors:?}"
    );
    assert!(
        errors
            .iter()
            .any(|e| e.contains("xtask/src/also_too_long.rs") && e.contains("601")),
        "unexpected errors: {errors:?}"
    );
}

#[test]
fn misplaced_crate_directory_fails() {
    let ws = TempWorkspace::new("misplaced_dir");
    ws.write(
        "crates/wrong_name/Cargo.toml",
        "[package]\nname = \"omni-map\"\nversion = \"0.1.0\"\n",
    );

    let errors = arch::check_workspace(ws.path()).expect_err("wrong directory name must fail");
    assert!(
        errors
            .iter()
            .any(|e| e.contains("omni-map") && e.contains("crates/map")),
        "unexpected errors: {errors:?}"
    );
}

#[test]
fn std_fs_forbidden_in_map_and_commands_production_code() {
    let ws = TempWorkspace::new("forbid_std_fs");
    seed_valid_workspace(&ws);
    ws.write(
        "crates/map/src/lib.rs",
        "pub fn load() -> std::io::Result<String> {\n    std::fs::read_to_string(\"a\")\n}\n",
    );
    ws.write(
        "crates/commands/src/io.rs",
        "use std::{io, fs::File};\npub fn f(_: io::Result<File>) {}\n",
    );

    let errors = arch::check_workspace(ws.path()).expect_err("std::fs in map/commands must fail");
    assert!(
        errors
            .iter()
            .any(|e| e.contains("crates/map/src/lib.rs:2") && e.contains("std::fs")),
        "missing map violation: {errors:?}"
    );
    assert!(
        errors
            .iter()
            .any(|e| e.contains("crates/commands/src/io.rs:1") && e.contains("std::fs")),
        "missing commands violation: {errors:?}"
    );
}

#[test]
fn std_fs_allowed_in_comments_strings_cfg_test_and_integration_tests() {
    let ws = TempWorkspace::new("allow_test_fs");
    seed_valid_workspace(&ws);
    ws.write(
        "crates/map/src/lib.rs",
        "// std::fs::read_to_string is not called here\n\
         /* nested /* std::fs::File */ comment */\n\
         pub const DOC: &str = \"std::fs::read\";\n\
         pub const RAW: &str = r#\"use std::fs;\"#;\n\
         pub fn ok<'a>(s: &'a str) -> &'a str { s }\n\
         #[cfg(test)]\n\
         mod tests {\n\
             use std::fs;\n\
             #[test]\n\
             fn helper() { let _ = fs::read_to_string(\"x\"); }\n\
         }\n",
    );
    ws.write(
        "crates/map/tests/integration.rs",
        "#[test]\nfn can_read_fixture() { let _ = std::fs::metadata(\".\"); }\n",
    );

    arch::check_workspace(ws.path()).expect("comments, strings, and tests should pass");
    assert!(fs_guard::find_std_fs_lines("#![cfg(test)]\nuse std::fs;\n").is_empty());
}

#[test]
fn cli_arg_parsing() {
    let to_vec = |items: &[&str]| items.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();

    assert_eq!(
        parse_args(&to_vec(&["check"])),
        Ok(CommandAction::Check(CheckOptions { wine: false }))
    );
    assert_eq!(
        parse_args(&to_vec(&["check", "--wine"])),
        Ok(CommandAction::Check(CheckOptions { wine: true }))
    );
    assert_eq!(
        parse_args(&to_vec(&["quick"])),
        Ok(CommandAction::Quick(QuickOptions::default()))
    );
    assert_eq!(
        parse_args(&to_vec(&[
            "quick",
            "-p",
            "map",
            "--package",
            "omni-session",
            "-p=crates/app",
            "-p",
            "xtask",
            "--test",
            "hardening_3_2d",
            "--lib",
        ])),
        Ok(CommandAction::Quick(QuickOptions {
            packages: to_vec(&["omni-map", "omni-session", "omni-app", "xtask"]),
            test_targets: to_vec(&["hardening_3_2d"]),
            lib_only: true,
        }))
    );
    assert_eq!(parse_args(&to_vec(&["prune"])), Ok(CommandAction::Prune));
    assert_eq!(parse_args(&to_vec(&["--help"])), Ok(CommandAction::Help));
    assert!(parse_args(&to_vec(&[])).is_err());
    assert!(parse_args(&to_vec(&["check", "--unknown"])).is_err());
    assert!(parse_args(&to_vec(&["quick", "-p"])).is_err());
    assert!(parse_args(&to_vec(&["quick", "--test"])).is_err());
    assert!(parse_args(&to_vec(&["quick", "--unknown"])).is_err());
    assert!(parse_args(&to_vec(&["prune", "--unknown"])).is_err());
    assert!(parse_args(&to_vec(&["bogus"])).is_err());
}

#[test]
fn umzug_domain_crates_allow_map_only_and_forbid_std_fs() {
    let ws = TempWorkspace::new("umzug_crates");
    seed_valid_workspace(&ws);

    for (dir, pkg) in [
        ("checks", "omni-checks"),
        ("logic", "omni-logic"),
        ("terrain", "omni-terrain"),
    ] {
        ws.write(
            &format!("crates/{dir}/Cargo.toml"),
            &format!(
                "[package]\nname = \"{pkg}\"\nversion = \"0.1.0\"\n\
                 [dependencies]\nomni-map = {{ path = \"../map\" }}\n"
            ),
        );
        ws.write(&format!("crates/{dir}/src/lib.rs"), "pub fn ok() {}\n");
    }
    ws.write(
        "crates/session/Cargo.toml",
        "[package]\nname = \"omni-session\"\nversion = \"0.1.0\"\n\
         [dependencies]\nomni-map = { path = \"../map\" }\n\
         omni-commands = { path = \"../commands\" }\n\
         omni-source = { path = \"../source\" }\n\
         omni-checks = { path = \"../checks\" }\n\
         omni-logic = { path = \"../logic\" }\n\
         omni-terrain = { path = \"../terrain\" }\n",
    );

    assert_eq!(
        arch::check_workspace(ws.path()).expect("valid umzug crates"),
        10
    );

    ws.write(
        "crates/checks/src/lib.rs",
        "pub fn bad() { let _ = std::fs::read(\"x\"); }\n",
    );
    let errors = arch::check_workspace(ws.path()).expect_err("std::fs in checks must fail");
    assert!(
        errors
            .iter()
            .any(|e| e.contains("omni-checks") && e.contains("std::fs"))
    );
}

#[test]
fn hygiene_rejects_stdlib_trig_stubs_and_modal_popups_but_allows_tests_and_comments() {
    let ws = TempWorkspace::new("hygiene");
    seed_valid_workspace(&ws);

    ws.write(
        "crates/map/src/trig.rs",
        "pub fn bad(a: f64, b: f64) -> f64 { a.sin() + f64::atan2(a, b) }\n",
    );
    ws.write(
        "crates/view/src/stub.rs",
        "pub fn unfinished() { todo!(\"wire me\") }\n",
    );
    ws.write(
        "crates/app/src/popup.rs",
        "use egui::{Area, Window};\npub fn ui() { let _ = rfd::MessageDialog::new(); }\n",
    );

    let errors = arch::check_workspace(ws.path()).expect_err("hygiene violations must fail");
    assert!(errors.iter().any(|e| e.contains(".sin()")));
    assert!(errors.iter().any(|e| e.contains("f64::atan2")));
    assert!(errors.iter().any(|e| e.contains("todo!")));
    assert!(errors.iter().any(|e| e.contains("egui::Window")));
    assert!(errors.iter().any(|e| e.contains("rfd::MessageDialog")));

    let clean = "// f64::sin(1.0) and egui::Window in comments are fine\n\
                 pub const NOTE: &str = \"x.cos() todo!() egui::Modal\";\n\
                 pub fn allowed() { let _ = rfd::FileDialog::new(); let _ = egui::Area::new(); }\n\
                 #[cfg(test)]\n\
                 mod tests {\n\
                     #[test]\n\
                     fn compare_ref() { let _ = 1.0_f64.sin(); todo!(); }\n\
                 }\n";
    assert!(hygiene::scan_production_hygiene(clean, true).is_empty());
}

#[test]
fn line_report_lists_near_limit_files_sorted_descending() {
    let ws = TempWorkspace::new("near_limit");
    ws.write("crates/map/src/short.rs", &"let _ = 1;\n".repeat(120));
    ws.write("crates/map/src/warn_low.rs", &"let _ = 1;\n".repeat(540));
    ws.write("crates/map/src/warn_high.rs", &"let _ = 1;\n".repeat(595));

    let report = lines::check_workspace_report(ws.path()).expect("<= 600 must pass");
    assert_eq!(report.file_count, 3);
    assert_eq!(report.near_limit.len(), 2);
    assert_eq!(
        report.near_limit[0].relative_path,
        "crates/map/src/warn_high.rs"
    );
    assert_eq!(report.near_limit[0].line_count, 595);
    assert_eq!(report.near_limit[1].line_count, 540);
}

#[test]
fn prune_removes_only_older_executables_and_workspace_rlibs() {
    let ws = TempWorkspace::new("prune");
    for (rel, body) in [
        ("debug/deps/suite-1111111111111111", "old-exe"),
        ("debug/deps/suite-1111111111111111.d", "old-dep"),
        ("debug/deps/suite-2222222222222222", "mid-exe"),
        ("debug/deps/suite-3333333333333333", "new-exe"),
        ("debug/deps/libomni_app-aaaaaaaaaaaaaaaa.rlib", "old-rlib"),
        ("debug/deps/libomni_app-aaaaaaaaaaaaaaaa.rmeta", "old-rmeta"),
        ("debug/deps/libomni_app-bbbbbbbbbbbbbbbb.rlib", "new-rlib"),
        ("debug/deps/libserde-1111111111111111.rlib", "ext-1"),
        ("debug/deps/libserde-2222222222222222.rlib", "ext-2"),
        (
            "x86_64-pc-windows-gnu/debug/deps/win-1111111111111111.exe",
            "old-win",
        ),
        (
            "x86_64-pc-windows-gnu/debug/deps/win-2222222222222222.exe",
            "mid-win",
        ),
        (
            "x86_64-pc-windows-gnu/debug/deps/win-3333333333333333.exe",
            "new-win",
        ),
    ] {
        ws.write(rel, body);
    }

    let report = runner::prune_stale_target_artifacts(ws.path(), 2, 1).expect("prune succeeds");
    assert_eq!(report.removed_files, 5);
    assert!(!ws.path().join("debug/deps/suite-1111111111111111").exists());
    assert!(
        !ws.path()
            .join("debug/deps/suite-1111111111111111.d")
            .exists()
    );
    assert!(ws.path().join("debug/deps/suite-2222222222222222").exists());
    assert!(ws.path().join("debug/deps/suite-3333333333333333").exists());
    assert!(
        !ws.path()
            .join("debug/deps/libomni_app-aaaaaaaaaaaaaaaa.rlib")
            .exists()
    );
    assert!(
        !ws.path()
            .join("debug/deps/libomni_app-aaaaaaaaaaaaaaaa.rmeta")
            .exists()
    );
    assert!(
        ws.path()
            .join("debug/deps/libomni_app-bbbbbbbbbbbbbbbb.rlib")
            .exists()
    );
    assert!(
        ws.path()
            .join("debug/deps/libserde-1111111111111111.rlib")
            .exists()
    );
    assert!(
        ws.path()
            .join("debug/deps/libserde-2222222222222222.rlib")
            .exists()
    );
    assert!(
        !ws.path()
            .join("x86_64-pc-windows-gnu/debug/deps/win-1111111111111111.exe")
            .exists()
    );
    assert!(
        ws.path()
            .join("x86_64-pc-windows-gnu/debug/deps/win-2222222222222222.exe")
            .exists()
    );
}
