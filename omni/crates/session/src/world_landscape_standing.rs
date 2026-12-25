//! What already stands on a map where a landscape is inserted: houses, Empires buildings, Command
//! Vehicles and resource points get level ground, and nothing ends up below the new hills.

use std::collections::BTreeMap;

use glam::{DVec2, DVec3};
use omni_commands::Command;
use omni_map::{
    Block, Entity, Map, StructureFootprint, collect_structure_footprints,
    sample_displacement_height_at, sample_map_surface,
};
use omni_terrain::{LandscapeConfig, PrefabPocketSpec, generate_landscape_heightfield};

use crate::error::SessionError;

/// Free ground around a building, beyond its walls.
const PAD_MARGIN_HU: f64 = 144.0;
const PAD_BLEND_HU: f64 = 384.0;
/// Room for the mountains along the map border behind a building.
const BORDER_RIDGE_HU: f64 = 384.0;
/// Highest origin above the ground of something that stands on it; the NF Command Vehicle has 90.
const MAX_STANDING_HU: f64 = 128.0;
/// This close to a house, things belong to the house and stay at its height.
const HOUSE_REACH_HU: f64 = 64.0;

/// Level ground for everything that already stands where the landscape goes. Without it a hill
/// could swallow a house or a forest grow through it.
pub(crate) fn building_pads(
    map: &Map,
    cfg: &LandscapeConfig,
) -> Result<Vec<PrefabPocketSpec>, SessionError> {
    let houses = houses(map, cfg);
    let mut buildings: Vec<(DVec3, f64)> = houses
        .iter()
        .map(|f| {
            let center = (f.min + f.max).truncate() * 0.5;
            (
                center.extend(f.floor_z),
                (f.max - f.min).truncate().length() * 0.5,
            )
        })
        .collect();
    let mut points = Vec::new();
    for e in &map.entities {
        let class = e.classname.as_str();
        let Some(at) = e.origin() else { continue };
        if class.starts_with("emp_building_") {
            let large = class.ends_with("_barracks") || class.ends_with("_vehiclefactory");
            buildings.push((at, if large { 640.0 } else { 380.0 }));
        } else if (class == "emp_resource_point" || is_command_vehicle(class))
            && !at_a_house(&houses, at)
        {
            points.push(at);
        }
    }
    buildings.retain(|(p, _)| in_landscape(cfg, *p));
    points.retain(|p| in_landscape(cfg, *p));
    if buildings.is_empty() && points.is_empty() {
        return Ok(Vec::new());
    }
    let (ground, _) = generate_landscape_heightfield(cfg).map_err(SessionError::InvalidConfig)?;
    // Level ground must not reach the map border, or the mountains there would have a gap.
    let fit = |at: DVec2, walls: f64| {
        let radius = walls + PAD_MARGIN_HU;
        if cfg.rim_z.is_some() {
            return radius;
        }
        let border = (at - cfg.world_min).min(cfg.world_max - at).min_element();
        radius.min(border - BORDER_RIDGE_HU).max(walls)
    };
    // Center, radius, height. Lower ground stays, a foundation closes that gap.
    let mut pads: Vec<(DVec2, f64, f64)> = buildings
        .into_iter()
        .map(|(at, radius)| {
            let z = at.z.min(ground.sample_height(at.x, at.y));
            (at.truncate(), fit(at.truncate(), radius), z)
        })
        .collect();
    let bases = pads.len();
    // Vehicles and resource points move with the ground, but share the level of a base close by.
    for at in points.into_iter().map(DVec3::truncate) {
        let near = pads
            .iter()
            .map(|(p, radius, z)| (p.distance(at) - radius, *z))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .filter(|(gap, _)| *gap < PAD_BLEND_HU);
        let z = near.map_or_else(|| ground.sample_height(at.x, at.y), |(_, z)| z);
        pads.push((at, fit(at, 380.0), z));
    }
    // The last pad wins where two of them meet, and a building cannot move.
    pads.rotate_left(bases);
    Ok(pads
        .into_iter()
        .enumerate()
        .map(|(i, (center, radius_hu, z))| {
            let border = (center - cfg.world_min).min(cfg.world_max - center);
            let blend = PAD_BLEND_HU.min(border.min_element() - radius_hu);
            PrefabPocketSpec {
                id: format!("building_{}", i + 1),
                center: center.to_array(),
                radius_hu,
                blend_hu: blend.max(PAD_MARGIN_HU),
                target_z: Some(z),
                yaw_deg: 0.0,
            }
        })
        .collect())
}

/// Commands that put buildings, vehicles, resource points and spawn points onto the new `terrain`,
/// as high above it as they stood above the old ground.
pub(crate) fn moves_onto_new_ground(
    map: &Map,
    cfg: &LandscapeConfig,
    terrain: &[Block],
) -> Result<Vec<Command>, SessionError> {
    let houses = houses(map, cfg);
    let mut moves = Vec::new();
    for e in map.entities.iter().filter(|e| stands_on_ground(e)) {
        let Some(at) = e.origin().filter(|at| in_landscape(cfg, *at)) else {
            continue;
        };
        if at_a_house(&houses, at) {
            continue;
        }
        let Some(ground) = sample_displacement_height_at(terrain, at.x, at.y, None) else {
            continue;
        };
        let old = sample_map_surface(map, &BTreeMap::new(), at.x, at.y, Some(at.z + 16.0))
            .map_err(SessionError::InvalidConfig)?;
        let above = old
            .ground_z
            .map(|z| at.z - z)
            .filter(|above| (-16.0..=MAX_STANDING_HU).contains(above))
            .unwrap_or(if e.classname == "emp_nf_commander" {
                90.0
            } else {
                16.0
            });
        let z = ((ground + above) * 100.0).round() / 100.0;
        if (z - at.z).abs() < 0.5 {
            continue;
        }
        moves.push(Command::Set {
            target: e.id.clone(),
            properties: BTreeMap::from([("origin".to_owned(), format!("{} {} {z}", at.x, at.y))]),
            remove: Vec::new(),
        });
    }
    Ok(moves)
}

fn stands_on_ground(e: &Entity) -> bool {
    let class = e.classname.as_str();
    let starts = [
        "emp_building_",
        "emp_resource_point",
        "emp_info_player",
        "info_player",
    ];
    e.blocks.is_empty()
        && (is_command_vehicle(class) || starts.iter().any(|s| class.starts_with(s)))
}

fn is_command_vehicle(class: &str) -> bool {
    matches!(class, "emp_imp_commander" | "emp_nf_commander")
}

fn in_landscape(cfg: &LandscapeConfig, at: DVec3) -> bool {
    let p = at.truncate();
    p.cmpgt(cfg.world_min).all() && p.cmplt(cfg.world_max).all()
}

/// Houses made of blocks. Floors and walls around the whole map are none.
fn houses(map: &Map, cfg: &LandscapeConfig) -> Vec<StructureFootprint> {
    let span = cfg.world_max - cfg.world_min;
    let mut out = collect_structure_footprints(&map.blocks, &map.entities, &[]);
    out.retain(|f| {
        let size = (f.max - f.min).truncate();
        size.x < span.x * 0.5 && size.y < span.y * 0.5
    });
    out
}

fn at_a_house(houses: &[StructureFootprint], at: DVec3) -> bool {
    let p = at.truncate();
    houses
        .iter()
        .any(|f| p.distance(p.clamp(f.min.truncate(), f.max.truncate())) < HOUSE_REACH_HU)
}
