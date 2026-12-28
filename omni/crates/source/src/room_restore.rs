//! Doom and Duke Nukem 3D maps as a map for Source.

use std::collections::BTreeMap;
use std::path::Path;

use glam::{DVec2, DVec3};
use omni_map::{Block, Entity, Map, format_origin};

use crate::bsp_decompile::{BspDecompileStats, DecompileOutput};
use crate::bsp_decompile_pak::BspMaterialResolver;
use crate::doom_level;
use crate::doom_wad::{is_wad, lumps, map_starts};
use crate::duke_level::{self, DukePictures, is_duke_map};
use crate::goldsource::sun;
use crate::old_packages::{group_files, is_group};
use crate::room_blocks::RoomBlocks;
use crate::room_level::{RoomLevel, convex_pieces};
use crate::room_pieces::{join_pieces, join_rooms};
use crate::vpk::AssetError;

const TRIGGER: &str = "TOOLS/TOOLSTRIGGER";
const MOST_LAMPS: usize = 450;
const LAMP_SPACING: f64 = 210.0;
/// The compiler of the game takes 8192 blocks.
const MOST_BLOCKS: usize = 8000;

pub(crate) fn is_room_map(data: &[u8]) -> bool {
    is_wad(data) || is_group(data) || is_duke_map(data)
}

pub(crate) fn restore(path: &Path, data: &[u8]) -> Result<DecompileOutput, AssetError> {
    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("map");
    let level = &read(data).map_err(AssetError::InvalidFormat)?;
    let (mut level, mut built, simpler) =
        (level, RoomBlocks::new(level, name, true), join_rooms(level));
    if built.world.len() > MOST_BLOCKS {
        built = RoomBlocks::new(&simpler, name, false);
        level = &simpler;
    }
    let mut map = Map::new();
    map.vmf_extra.world_id = Some(1);
    let sky = if is_wad(data) { "dusk" } else { "red" };
    for (key, value) in [
        ("classname", "worldspawn"),
        ("mapversion", "1"),
        ("skyname", sky),
    ] {
        map.world_properties
            .insert(key.to_owned(), value.to_owned());
    }
    let mut stats = BspDecompileStats {
        world_brushes: built.world.len(),
        entity_brushes: built.entities.iter().map(|e| e.blocks.len()).sum(),
        ..BspDecompileStats::default()
    };
    let mut warnings = level.notes.clone();
    if stats.world_brushes + stats.entity_brushes > MOST_BLOCKS {
        warnings.push("The map has more blocks than the game can build.".to_owned());
    }
    map.entities.extend(lamps(level, &built.spots));
    map.entities.extend(objects(level));
    map.entities.extend(places_that_hurt(level));
    if level.rooms.iter().any(|r| r.ceiling_look.is_none()) {
        map.entities.push(sun());
    }
    map.blocks = built.world;
    map.entities.extend(built.entities);
    let absent = built.textures.looks.len();
    if absent > 0 {
        warnings.push(format!(
            "{absent} texture(s) belong to the old game; put its main file next to the map to get the real ones."
        ));
    }
    stats.entities = map.entities.len();
    Ok(DecompileOutput {
        map,
        stats,
        warnings,
        resolver: BspMaterialResolver::new(&BTreeMap::new(), false),
        pakfile: built.textures.files,
        material_looks: built.textures.looks,
    })
}

fn read(data: &[u8]) -> Result<RoomLevel, String> {
    if is_wad(data) {
        let lumps = lumps(data);
        let start = map_starts(&lumps).first().copied();
        let start = start.ok_or("there is no map in the file")?;
        return doom_level::read(&lumps, start);
    }
    let mut pictures = DukePictures::default();
    let files = group_files(data);
    for (name, bytes) in &files {
        pictures.add(name, bytes);
    }
    let map = files.iter().map(|(_, b)| *b).find(|b| is_duke_map(b));
    duke_level::read(map.unwrap_or(data), &pictures)
}

/// The old games had no lamps, only rooms with a brightness.
fn lamps(level: &RoomLevel, spots: &[(DVec2, f64, usize)]) -> Vec<Entity> {
    let mut spots = spots.to_vec();
    spots.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut taken: Vec<DVec3> = Vec::new();
    let mut out = Vec::new();
    for (at, size, room) in spots {
        let room = &level.rooms[room];
        let (floor, ceiling) = (room.floor.z(at), room.ceiling.z(at));
        if ceiling - floor < 48.0 || size < 2000.0 || room.light < 0.06 {
            continue;
        }
        let height = (ceiling - 20.0).min(floor + 170.0);
        let place = at.extend(height);
        if taken.iter().any(|t| t.distance(place) < LAMP_SPACING) {
            continue;
        }
        taken.push(place);
        let is_open = room.ceiling_look.is_none();
        let strength = room.light * room.light * if is_open { 90.0 } else { 330.0 };
        let strength = strength * (size / 40_000.0).clamp(0.6, 1.5);
        let light = Entity::point(format!("old_lamp_{}", out.len()), "light");
        out.push(
            light
                .with_property("origin", format_origin(place))
                .with_property("_light", format!("255 236 208 {}", strength.round()))
                .with_property("_lightHDR", "-1 -1 -1 1"),
        );
        if out.len() >= MOST_LAMPS {
            break;
        }
    }
    out
}

fn objects(level: &RoomLevel) -> Vec<Entity> {
    let mut out = Vec::new();
    for (i, object) in level.objects.iter().enumerate() {
        let mut entity = Entity::point(format!("old_{i}"), object.class)
            .with_property("origin", format_origin(object.at));
        if object.class == "light" {
            entity = entity
                .with_property("_light", "255 210 150 220")
                .with_property("_lightHDR", "-1 -1 -1 1");
        } else {
            entity = entity.with_property("angles", format!("0 {} 0", object.yaw.round()));
        }
        if let Some(name) = &object.name {
            entity = entity.with_property("targetname", name);
        }
        out.push(entity);
    }
    for (i, line) in level.teleports.iter().enumerate() {
        let side = (line.to - line.from).normalize_or_zero().perp() * 6.0;
        let low = line.from.min(line.to) - side.abs();
        let high = line.from.max(line.to) + side.abs();
        let block = Block::from_aabb(
            format!("old_teleport_{i}_block"),
            low.extend(line.bottom),
            high.extend(line.bottom + 96.0),
            TRIGGER,
        );
        let Ok(block) = block else { continue };
        let id = format!("old_teleport_{i}");
        out.push(
            Entity::brush(id, "trigger_teleport", vec![block])
                .with_property("target", &line.goal)
                .with_property("spawnflags", "1"),
        );
    }
    out
}

/// Acid and lava hurt whoever stands in them.
fn places_that_hurt(level: &RoomLevel) -> Vec<Entity> {
    let mut out = Vec::new();
    for (i, room) in level
        .rooms
        .iter()
        .enumerate()
        .filter(|(_, r)| r.hurts > 0.0)
    {
        let walls = level.walls.iter().filter(|w| w.room == i);
        let lines: Vec<_> = walls.map(|w| (w.from, w.to)).collect();
        let mut blocks = Vec::new();
        for piece in join_pieces(convex_pieces(&lines)) {
            let floor = room.floor.height;
            let block =
                crate::room_blocks::plain_prism(&piece.outline, floor, floor + 12.0, TRIGGER);
            blocks.extend(block.map(|mut b| {
                b.id = format!("old_hurt_{i}_{}", blocks.len());
                b
            }));
        }
        if !blocks.is_empty() {
            out.push(
                Entity::brush(format!("old_hurt_{i}"), "trigger_hurt", blocks)
                    .with_property("damage", room.hurts.to_string())
                    .with_property("damagetype", "1048576")
                    .with_property("spawnflags", "1"),
            );
        }
    }
    out
}
