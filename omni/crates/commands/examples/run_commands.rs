use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use omni_commands::{Command, History, canonical_map_json};
use omni_map::Map;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("Usage: run_commands <script.commands.json> [--out <output.map.json>]");
        return ExitCode::FAILURE;
    }

    let script_path = PathBuf::from(&args[0]);
    let mut out_path: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--out" {
            if let Some(p) = args.get(i + 1) {
                out_path = Some(PathBuf::from(p));
                i += 2;
                continue;
            }
            eprintln!("Missing path after --out");
            return ExitCode::FAILURE;
        }
        eprintln!("Unknown argument: {}", args[i]);
        return ExitCode::FAILURE;
    }

    let raw = match fs::read_to_string(&script_path) {
        Ok(text) => text,
        Err(err) => {
            eprintln!("Failed to read `{}`: {err}", script_path.display());
            return ExitCode::FAILURE;
        }
    };

    let commands: Vec<Command> = match serde_json::from_str(&raw) {
        Ok(cmds) => cmds,
        Err(err) => {
            eprintln!("Failed to parse commands JSON: {err}");
            return ExitCode::FAILURE;
        }
    };

    let history = History::new(Map::new());
    let (next, outcome) = match history.apply(&commands) {
        Ok(res) => res,
        Err(err) => {
            eprintln!("Command execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let json = match canonical_map_json(next.map()) {
        Ok(text) => text,
        Err(err) => {
            eprintln!("Failed to serialize map JSON: {err}");
            return ExitCode::FAILURE;
        }
    };

    if let Some(path) = out_path {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
            && let Err(err) = fs::create_dir_all(parent)
        {
            eprintln!("Failed to create directory `{}`: {err}", parent.display());
            return ExitCode::FAILURE;
        }
        if let Err(err) = fs::write(&path, format!("{json}\n")) {
            eprintln!("Failed to write `{}`: {err}", path.display());
            return ExitCode::FAILURE;
        }
        eprintln!(
            "Wrote {} ({} blocks, {} entities, {} created)",
            path.display(),
            next.map().blocks.len(),
            next.map().entities.len(),
            outcome.created_ids.len()
        );
    } else {
        println!("{json}");
    }

    ExitCode::SUCCESS
}
