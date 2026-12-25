//! Converts a serialized `omni_map::Map` JSON file into a Source 2013 `.vmf` file.
//!
//! Usage:
//!   cargo run -p omni-source --example map_json_to_vmf -- <input.map.json> <output.vmf>

use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use omni_map::Map;
use omni_source::write_vmf;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() != 2 {
        eprintln!("Usage: map_json_to_vmf <input.map.json> <output.vmf>");
        return ExitCode::FAILURE;
    }

    match convert(Path::new(&args[0]), Path::new(&args[1])) {
        Ok((blocks, entities)) => {
            println!(
                "Exported {} ({blocks} world blocks, {entities} entities)",
                args[1]
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn convert(
    input_json: &Path,
    output_vmf: &Path,
) -> Result<(usize, usize), Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(input_json)?;
    let map: Map = serde_json::from_str(&raw)?;
    write_vmf(&map, output_vmf)?;
    Ok((map.blocks.len(), map.entities.len()))
}
