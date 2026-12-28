mod arch;
mod check;
mod dist;
mod fs_guard;
mod fs_guard_lexer;
mod hygiene;
mod lines;
mod privacy;
mod runner;
mod version;

#[cfg(test)]
mod tests;

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use check::{CheckOptions, QuickOptions};
use dist::DistOptions;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CommandAction {
    Quick(QuickOptions),
    Check(CheckOptions),
    Prune,
    Dist(DistOptions),
    Help,
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match parse_args(&args) {
        Ok(CommandAction::Help) => {
            println!("{}", usage_text());
            ExitCode::SUCCESS
        }
        Ok(action) => match workspace_root() {
            Ok(root) => {
                let result = match action {
                    CommandAction::Quick(options) => check::run_quick(&root, &options),
                    CommandAction::Check(options) => check::run_check(&root, options),
                    CommandAction::Prune => check::run_prune(&root),
                    CommandAction::Dist(options) => dist::run_dist(&root, &options),
                    CommandAction::Help => Ok(()),
                };
                match result {
                    Ok(()) => ExitCode::SUCCESS,
                    Err(err) => {
                        eprintln!("xtask error: {err}");
                        ExitCode::FAILURE
                    }
                }
            }
            Err(err) => {
                eprintln!("xtask error: {err}");
                ExitCode::FAILURE
            }
        },
        Err(err) => {
            eprintln!("xtask error: {err}\n\n{}", usage_text());
            ExitCode::FAILURE
        }
    }
}

pub fn parse_args(args: &[String]) -> Result<CommandAction, String> {
    let Some(first) = args.first().map(String::as_str) else {
        return Err("missing subcommand".to_owned());
    };

    match first {
        "-h" | "--help" | "help" => {
            if args.len() == 1 {
                Ok(CommandAction::Help)
            } else {
                Err(format!("unexpected arguments after `{first}`"))
            }
        }
        "quick" => parse_quick_args(&args[1..]),
        "check" => {
            let mut wine = false;
            for arg in &args[1..] {
                match arg.as_str() {
                    "--wine" => wine = true,
                    "-h" | "--help" => return Ok(CommandAction::Help),
                    other => return Err(format!("unknown flag for `check`: `{other}`")),
                }
            }
            Ok(CommandAction::Check(CheckOptions { wine }))
        }
        "prune" => match args.get(1).map(String::as_str) {
            None => Ok(CommandAction::Prune),
            Some("-h" | "--help") => Ok(CommandAction::Help),
            Some(other) => Err(format!("unknown flag for `prune`: `{other}`")),
        },
        "dist" => {
            Ok(dist::parse_dist_args(&args[1..])?.map_or(CommandAction::Help, CommandAction::Dist))
        }
        other => Err(format!("unknown subcommand `{other}`")),
    }
}

fn parse_quick_args(args: &[String]) -> Result<CommandAction, String> {
    let mut options = QuickOptions::default();
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "--help" => return Ok(CommandAction::Help),
            "--lib" => options.lib_only = true,
            "-p" | "--package" => {
                let Some(pkg) = args.get(i + 1) else {
                    return Err(format!("missing crate name after `{arg}`"));
                };
                push_unique(&mut options.packages, normalize_package_name(pkg)?);
                i += 1;
            }
            "--test" => {
                let Some(target) = args.get(i + 1) else {
                    return Err("missing test target name after `--test`".to_owned());
                };
                if target.trim().is_empty() {
                    return Err("test target name must not be empty".to_owned());
                }
                push_unique(&mut options.test_targets, target.clone());
                i += 1;
            }
            _ if arg.starts_with("-p=") || arg.starts_with("--package=") => {
                let (_, pkg) = arg.split_once('=').unwrap_or_default();
                push_unique(&mut options.packages, normalize_package_name(pkg)?);
            }
            _ if arg.starts_with("--test=") => {
                let (_, target) = arg.split_once('=').unwrap_or_default();
                if target.trim().is_empty() {
                    return Err("test target name must not be empty".to_owned());
                }
                push_unique(&mut options.test_targets, target.to_owned());
            }
            other => return Err(format!("unknown flag for `quick`: `{other}`")),
        }
        i += 1;
    }

    Ok(CommandAction::Quick(options))
}

pub fn normalize_package_name(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err("package name must not be empty".to_owned());
    }
    if trimmed == "xtask" || trimmed.starts_with("omni-") {
        return Ok(trimmed.to_owned());
    }
    if let Some(dir_name) = trimmed.strip_prefix("crates/")
        && !dir_name.is_empty()
    {
        return Ok(format!("omni-{dir_name}"));
    }
    Ok(format!("omni-{trimmed}"))
}

fn push_unique(list: &mut Vec<String>, item: String) {
    if !list.contains(&item) {
        list.push(item);
    }
}

fn workspace_root() -> Result<PathBuf, String> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| "unable to resolve omni workspace root from CARGO_MANIFEST_DIR".to_owned())
}

fn usage_text() -> &'static str {
    "Usage: cargo xtask <command> [options]\n\
     \n\
     Commands:\n\
       quick [-p <crate> ...] [--test <name>] [--lib]\n\
                        Fast inner-loop gate: arch/hygiene, <= 600 lines, fmt, targeted clippy + tests\n\
       check [--wine]   Full completion gate: arch/hygiene, lines, fmt, clippy, all tests, cargo-deny\n\
                        (--wine also cross-lints/tests x86_64-pc-windows-gnu and verifies mapire-cli.exe)\n\
       dist [--target <triple>]\n\
                        Release build in target/dist with all license texts\n\
       prune            Remove stale duplicate hashed test binaries and workspace rlibs in target/"
}
