//! Makes a whole map larger or smaller, or lifts it above the zero point.
//!
//! The landscape stretches. Buildings, trees and everything else that has a natural size keep it
//! and move along, standing on the ground as before. Things that belong together (the parts of a
//! house, the buildings of a base) keep their distance to each other.

use std::collections::BTreeMap;
use std::sync::Arc;

use glam::DVec3;

use crate::csg::block_has_displacement;
use crate::disp_grid::sanitize_face_normal;
use crate::model::format_origin;
use crate::vis_helpers::is_tool_material;
use crate::{Aabb, Block, Entity, Face, Map};

/// Allowed factors for [`resize_map`].
pub const RESIZE_RANGE: std::ops::RangeInclusive<f64> = 0.25..=4.0;
/// Source maps end here.
const WORLD_LIMIT_HU: f64 = 16_384.0;
/// Blocks from this size on are landscape, floor or border, no part of a building.
const LANDSCAPE_BLOCK_HU: f64 = 1024.0;
/// Blocks this close to each other belong to the same building.
const TOUCH_HU: f64 = 8.0;
/// Objects this close to a building stand in it or lean on it.
const INDOOR_HU: f64 = 32.0;
/// Empires buildings and spawn points this close to each other are one base.
const BASE_REACH_HU: f64 = 900.0;
/// Objects higher above the ground than this do not stand on it.
const STANDING_HU: f64 = 512.0;
/// Gap that keeps the ground clear of the zero point.
const ORIGIN_GAP_HU: f64 = 128.0;

/// Copy of `map`, `factor` times as large. The zero point stays where it is.
pub fn resize_map(map: &Map, factor: f64) -> Result<Map, String> {
    if !RESIZE_RANGE.contains(&factor) {
        return Err(format!(
            "factor must be between {} and {}",
            RESIZE_RANGE.start(),
            RESIZE_RANGE.end()
        ));
    }
    let mut out = map.clone();
    let floors = Floors::of(map);
    let ground = |p: DVec3| floors.below(p);
    let sky_z = sky_box_height(map);
    let in_sky = |z: f64| sky_z.is_some_and(|(sky, base)| (z - sky).abs() < (z - base).abs());

    // Landscape first; what is left belongs to buildings.
    let mut parts: Vec<Part> = Vec::new();
    for (i, block) in out.blocks.iter_mut().enumerate() {
        let Ok(bounds) = block.bounds() else {
            continue;
        };
        if stretches(block, &bounds) || in_sky(bounds.center().z) {
            block.faces.iter_mut().for_each(|f| stretch(f, factor));
        } else {
            parts.push(Part::new(PartId::Block(i), bounds));
        }
    }
    for (i, entity) in out.entities.iter_mut().enumerate() {
        let bounds: Vec<Aabb> = entity
            .blocks
            .iter()
            .filter_map(|b| b.bounds().ok())
            .collect();
        let Some(all) = bounds.iter().copied().reduce(join) else {
            continue;
        };
        let landscape = entity
            .blocks
            .iter()
            .zip(&bounds)
            .all(|(b, bounds)| stretches(b, bounds));
        if landscape || in_sky(all.center().z) {
            for face in entity.blocks.iter_mut().flat_map(|b| &mut b.faces) {
                stretch(face, factor);
            }
            scale_positions(entity, factor, false);
        } else {
            parts.push(Part::new(PartId::Entity(i), all));
        }
    }

    let mut moved: BTreeMap<PartId, DVec3> = BTreeMap::new();
    let buildings = group(&mut parts, TOUCH_HU);
    let shift_of = |b: &Aabb| {
        let at = b.center().truncate().extend(b.min.z);
        let floor = ground(at)
            .filter(|g| (g - b.min.z).abs() < STANDING_HU)
            .unwrap_or(b.min.z);
        (at.truncate().extend(floor) * (factor - 1.0)).round()
    };
    let shifts: Vec<DVec3> = buildings.iter().map(shift_of).collect();
    for part in &parts {
        moved.insert(part.id, shifts[part.group]);
    }

    let mut bases = Vec::new();
    for (i, entity) in out.entities.iter_mut().enumerate() {
        if !entity.blocks.is_empty() {
            continue;
        }
        let Some(at) = entity.origin() else {
            continue;
        };
        let image = entity
            .properties
            .keys()
            .any(|k| k.eq_ignore_ascii_case("uv0"));
        let reach = if image { TOUCH_HU } else { INDOOR_HU };
        let owner = buildings.iter().position(|b| holds(b, at, reach));
        let class = entity.classname.to_ascii_lowercase();
        let standing = ground(at).is_some_and(|g| (at.z - g).abs() < STANDING_HU);
        if let Some(owner) = owner.filter(|_| !in_sky(at.z)) {
            moved.insert(PartId::Entity(i), shifts[owner]);
        } else if in_base(&class) {
            let spot = Aabb { min: at, max: at };
            bases.push(Part::new(PartId::Entity(i), spot));
        } else if image || in_sky(at.z) || !standing {
            scale_positions(entity, factor, true);
        } else {
            moved.insert(PartId::Entity(i), shift_of(&Aabb { min: at, max: at }));
        }
    }
    let areas = group(&mut bases, BASE_REACH_HU);
    for part in &bases {
        moved.insert(part.id, shift_of(&areas[part.group]));
    }
    for (id, shift) in moved {
        match id {
            PartId::Block(i) => out.blocks[i].translate(shift),
            PartId::Entity(i) => out.entities[i].translate(shift),
        }
    }
    check_limits(&out)?;
    Ok(out)
}

/// Copy of `map`, everything `lift_hu` higher.
pub fn lift_map(map: &Map, lift_hu: f64) -> Result<Map, String> {
    if !lift_hu.is_finite() {
        return Err("lift_hu must be a number".to_owned());
    }
    let mut out = map.clone();
    let up = DVec3::new(0.0, 0.0, lift_hu);
    out.blocks.iter_mut().for_each(|b| b.translate(up));
    out.entities.iter_mut().for_each(|e| e.translate(up));
    check_limits(&out)?;
    Ok(out)
}

/// How far an Empires battlefield has to be lifted so that nobody drives or walks through the zero
/// point. The game can leave the invisible collision of ammo crates there.
pub fn lift_off_origin(map: &Map) -> Option<f64> {
    ["emp_imp_commander", "emp_nf_commander"]
        .iter()
        .all(|c| {
            map.entities
                .iter()
                .any(|e| e.classname.eq_ignore_ascii_case(c))
        })
        .then_some(())?;
    // Everybody goes around a building or resource point that stands there.
    let occupied = |e: &Entity| {
        let solid = matches!(
            e.classname.to_ascii_lowercase().as_str(),
            "emp_resource_point_prop" | "prop_static"
        );
        solid && e.origin().is_some_and(|o| o.length() < 48.0)
    };
    if map.entities.iter().any(occupied) {
        return None;
    }
    let mut top = crate::sample_displacement_height_at(&map.blocks, 0.0, 0.0, None);
    let solid_brush_blocks = map.blocks.iter().chain(
        map.entities
            .iter()
            .filter(|e| {
                let cls = e.classname.to_ascii_lowercase();
                cls == "func_detail"
                    || (cls == "func_brush"
                        && e.properties
                            .iter()
                            .find(|(k, _)| k.eq_ignore_ascii_case("solidity"))
                            .is_none_or(|(_, v)| v.trim() != "1"))
            })
            .flat_map(|e| &e.blocks),
    );
    for block in solid_brush_blocks {
        if block_has_displacement(block)
            || block.faces.iter().all(|f| is_tool_material(&f.material))
        {
            continue;
        }
        let Ok(b) = block.bounds() else { continue };
        let above = b.min.x <= 0.0 && b.min.y <= 0.0 && b.max.x >= 0.0 && b.max.y >= 0.0;
        // Roofs and bridges high above the zero point are no ground.
        if above && b.min.z <= ORIGIN_GAP_HU {
            top = Some(top.map_or(b.max.z, |t| t.max(b.max.z)));
        }
    }
    let top = top.filter(|t| (-256.0..64.0).contains(t))?;
    Some(((ORIGIN_GAP_HU - top) / 64.0).ceil() * 64.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum PartId {
    Block(usize),
    Entity(usize),
}

struct Part {
    id: PartId,
    bounds: Aabb,
    group: usize,
}

impl Part {
    fn new(id: PartId, bounds: Aabb) -> Self {
        Self {
            id,
            bounds,
            group: 0,
        }
    }
}

/// Empires buildings, resource points and spawn points.
fn in_base(class: &str) -> bool {
    let camera = matches!(class, "emp_info_params" | "emp_info_map_overview");
    (class.starts_with("emp_") || class.starts_with("info_player")) && !camera
}

fn join(a: Aabb, b: Aabb) -> Aabb {
    Aabb {
        min: a.min.min(b.min),
        max: a.max.max(b.max),
    }
}

fn holds(b: &Aabb, p: DVec3, reach: f64) -> bool {
    (p.cmpge(b.min - reach) & p.cmple(b.max + reach)).all()
}

/// Joins parts within `reach` of each other. Returns the bounds of all groups.
fn group(parts: &mut [Part], reach: f64) -> Vec<Aabb> {
    parts.sort_by(|a, b| {
        a.bounds
            .min
            .x
            .total_cmp(&b.bounds.min.x)
            .then(a.id.cmp(&b.id))
    });
    let mut parent: Vec<usize> = (0..parts.len()).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for i in 0..parts.len() {
        let a = parts[i].bounds;
        for (j, other) in parts.iter().enumerate().skip(i + 1) {
            let b = other.bounds;
            if b.min.x > a.max.x + reach {
                break;
            }
            if (b.min.cmple(a.max + reach) & b.max.cmpge(a.min - reach)).all() {
                let (a, b) = (root(&mut parent, i), root(&mut parent, j));
                parent[a.max(b)] = a.min(b);
            }
        }
    }
    let mut groups: Vec<Aabb> = Vec::new();
    let mut index: BTreeMap<usize, usize> = BTreeMap::new();
    for (i, part) in parts.iter_mut().enumerate() {
        let r = root(&mut parent, i);
        part.group = *index.entry(r).or_insert_with(|| {
            groups.push(part.bounds);
            groups.len() - 1
        });
        groups[part.group] = join(groups[part.group], part.bounds);
    }
    groups
}

/// Everything one can stand on that stretches with the map.
struct Floors {
    /// Corner points of all terrain tiles, row by row.
    tiles: Vec<(Aabb, usize, Vec<DVec3>)>,
    /// Bounds of flat floors.
    slabs: Vec<Aabb>,
}

impl Floors {
    fn of(map: &Map) -> Self {
        let (mut tiles, mut slabs) = (Vec::new(), Vec::new());
        for block in &map.blocks {
            let Ok(solid) = block.reconstruct() else {
                continue;
            };
            if !block_has_displacement(block) {
                let tool = block.faces.iter().all(|f| is_tool_material(&f.material));
                if !tool && solid.bounds.size().max_element() >= LANDSCAPE_BLOCK_HU {
                    slabs.push(solid.bounds);
                }
                continue;
            }
            for face in &solid.faces {
                let own = block.faces.get(face.face_index);
                let Some(grid) = own.and_then(|f| f.displacement.as_ref()) else {
                    continue;
                };
                let normal = sanitize_face_normal(face.normal_out);
                let Some((points, _)) = grid.eval_world_positions(&face.vertices, normal) else {
                    continue;
                };
                let start = Aabb {
                    min: points[0],
                    max: points[0],
                };
                let bounds = points
                    .iter()
                    .fold(start, |b, p| join(b, Aabb { min: *p, max: *p }));
                tiles.push((bounds, grid.side(), points));
            }
        }
        Self { tiles, slabs }
    }

    /// Height of the ground closest to `p` at its spot.
    fn below(&self, p: DVec3) -> Option<f64> {
        let over = |b: &Aabb| p.x >= b.min.x && p.y >= b.min.y && p.x <= b.max.x && p.y <= b.max.y;
        let slabs = self.slabs.iter().filter(|b| over(b)).map(|b| b.max.z);
        let tiles = self.tiles.iter().filter(|(b, _, _)| over(b));
        tiles
            .flat_map(|&(_, side, ref points)| {
                let quads =
                    (0..side - 1).flat_map(move |r| (0..side - 1).map(move |c| r * side + c));
                quads.flat_map(move |i| {
                    let (a, b) = (points[i], points[i + 1]);
                    let (c, d) = (points[i + side], points[i + side + 1]);
                    [height_on([a, b, d], p), height_on([a, d, c], p)]
                })
            })
            .flatten()
            .chain(slabs)
            .min_by(|a, b| (a - p.z).abs().total_cmp(&(b - p.z).abs()))
    }
}

/// Height of a triangle at the spot of `p`, if it lies there.
fn height_on([a, b, c]: [DVec3; 3], p: DVec3) -> Option<f64> {
    let side = |a: DVec3, b: DVec3, p: DVec3| (b - a).truncate().perp_dot((p - a).truncate());
    let area = side(a, b, c);
    if area.abs() < 1e-6 {
        return None;
    }
    let (u, v) = (side(b, c, p) / area, side(c, a, p) / area);
    let w = 1.0 - u - v;
    (u.min(v).min(w) >= -1e-6).then_some(a.z * u + b.z * v + c.z * w)
}

/// Heights of the 3D skybox and of the battlefield.
fn sky_box_height(map: &Map) -> Option<(f64, f64)> {
    let height = |class: &str| {
        map.entities
            .iter()
            .find(|e| e.classname.eq_ignore_ascii_case(class))
            .and_then(Entity::origin)
            .map(|o| o.z)
    };
    let base = height("emp_imp_commander").or_else(|| height("info_player_start"))?;
    Some((height("sky_camera")?, base))
}

fn stretches(block: &Block, bounds: &Aabb) -> bool {
    block_has_displacement(block)
        || bounds.size().max_element() >= LANDSCAPE_BLOCK_HU
        || block.faces.iter().all(|f| is_tool_material(&f.material))
}

fn stretch(face: &mut Face, factor: f64) {
    face.plane.distance *= factor;
    if factor > 1.0 {
        // The game limits how many light points fit on one surface.
        face.lightmap_scale = (f64::from(face.lightmap_scale) * factor).ceil() as u32;
    }
    if let Some(grid) = &mut face.displacement {
        let grid = Arc::make_mut(grid);
        grid.start_pos = grid.start_pos.map(|v| v * factor);
        grid.elevation *= factor;
        grid.distances.iter_mut().for_each(|d| *d *= factor);
        for offset in &mut grid.offsets {
            *offset = offset.map(|v| v * factor);
        }
    }
}

/// Stretches the position of an entity, with `image` also the corners of a projected picture.
fn scale_positions(entity: &mut Entity, factor: f64, image: bool) {
    for (key, value) in &mut entity.properties {
        let key = key.to_ascii_lowercase();
        let corner = matches!(key.as_str(), "uv0" | "uv1" | "uv2" | "uv3");
        if (key == "origin" || key == "basisorigin" || image && corner)
            && let Some(at) = crate::model::parse_space_vec3(value)
        {
            *value = format_origin(at * factor);
        }
    }
}

fn check_limits(map: &Map) -> Result<(), String> {
    let blocks = map.blocks.iter();
    let owned = map.entities.iter().flat_map(|e| &e.blocks);
    let reach = blocks
        .chain(owned)
        .filter_map(|b| b.bounds().ok())
        .map(|b| b.max.abs().max(b.min.abs()).max_element())
        .fold(0.0, f64::max);
    if reach > WORLD_LIMIT_HU {
        return Err(format!(
            "the map would reach {reach:.0} HU from the center, but Source ends at {WORLD_LIMIT_HU:.0} HU"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lift_off_origin_ignores_origin_buried_under_solid_func_detail() {
        let mut map = Map::new();
        map.entities
            .push(Entity::point("nf", "emp_nf_commander").with_property("origin", "-2048 -2048 0"));
        map.entities
            .push(Entity::point("be", "emp_imp_commander").with_property("origin", "2048 2048 0"));
        map.blocks.push(
            Block::from_aabb(
                "ground",
                DVec3::new(-4096.0, -4096.0, -64.0),
                DVec3::new(4096.0, 4096.0, 0.0),
                "DEV/DEV_MEASUREGENERIC01",
            )
            .unwrap(),
        );
        assert_eq!(lift_off_origin(&map), Some(128.0));

        let pedestal = Block::from_aabb(
            "pedestal",
            DVec3::new(-256.0, -256.0, 0.0),
            DVec3::new(256.0, 256.0, 192.0),
            "DEV/DEV_MEASUREGENERIC01",
        )
        .unwrap();
        let mut detail = Entity::point("canon_pad", "func_detail");
        detail.blocks.push(pedestal);
        map.entities.push(detail);
        assert_eq!(lift_off_origin(&map), None);
    }
}
