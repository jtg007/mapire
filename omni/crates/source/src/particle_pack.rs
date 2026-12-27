//! Packing of a map's own particle effects.
//!
//! The game reads `maps/<map>_particles.txt` next to its own list. Every `.pcf` file named there
//! travels with the map, together with the pictures its effects draw.

use crate::bsp_autopak::AssetCollector;
use crate::pcf_def::parse_pcf_systems;

/// Packs the map's particle list, the effect files it names, and their materials.
pub(crate) fn scan_map_particles(map_stem: &str, collector: &mut AssetCollector) {
    let Some(list) = collector.file(&format!("maps/{map_stem}_particles.txt"), false) else {
        return;
    };
    let list = String::from_utf8_lossy(&list).into_owned();
    for line in list.lines().filter(|l| !l.trim_start().starts_with("//")) {
        for value in line.split('"') {
            let rel = value.trim().trim_start_matches('!');
            if !rel.to_ascii_lowercase().ends_with(".pcf") {
                continue;
            }
            let Some(bytes) = collector.file(rel, true) else {
                continue;
            };
            for system in parse_pcf_systems(&bytes) {
                let name = system.material.replace('\\', "/").to_ascii_lowercase();
                collector.material(name.trim_end_matches(".vmt"), true);
            }
        }
    }
}
