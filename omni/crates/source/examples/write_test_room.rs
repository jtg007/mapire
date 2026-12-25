//! Writes a sealed test room VMF (`384 x 256 x 160` interior, 16 HU walls, `light`, and a
//! `func_door` brush entity) so it can be opened directly in the legacy Mapire editor or Hammer.
//!
//! Usage:
//!   cargo run -p omni-source --example write_test_room -- testraum.vmf

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use glam::DVec3;
use omni_map::{Block, Entity, Map};
use omni_source::write_vmf;

fn main() -> ExitCode {
    let out_path = env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("testraum.vmf"));

    match build_and_write(&out_path) {
        Ok((blocks, entities)) => {
            println!(
                "Wrote sealed test room VMF to {} ({blocks} world blocks, {entities} entities)",
                out_path.display()
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn build_and_write(out_path: &Path) -> Result<(usize, usize), Box<dyn std::error::Error>> {
    let mut map = Map::sealed_test_room()?;
    let door_block = Block::from_aabb(
        "door_leaf",
        DVec3::new(288.0, 96.0, 0.0),
        DVec3::new(304.0, 160.0, 112.0),
        "DEV/DEV_MEASUREWALL01D",
    )?;
    map.entities.push(
        Entity::brush("door_1", "func_door", vec![door_block])
            .with_property("targetname", "test_door")
            .with_property("movedir", "0 90 0")
            .with_property("speed", "100"),
    );

    write_vmf(&map, out_path)?;
    Ok((map.blocks.len(), map.entities.len()))
}
