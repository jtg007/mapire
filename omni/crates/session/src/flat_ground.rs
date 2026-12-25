//! The flat floor of a starting map: it stays around a landscape that is smaller than the map, and
//! it can become terrain that rivers and brushes shape.

use glam::{DVec2, DVec3};
use omni_commands::{BlockSpec, Command, PositionSpec};
use omni_map::{
    Aabb, Block, Entity, Map, STARTER_FLOOR_NAME, TERRAIN_SEAL_NAME, block_has_displacement,
    is_starter_floor_block,
};
use omni_terrain::{DISP_SIDE_VERTS, DisplacementConfig, HeightField, build_displacement_patches};

use crate::error::SessionError;
use crate::guardian_snap::{extend_starter_sky_walls_down_cmds, is_skybox_only_block};

const TILE_HU: f64 = 512.0;
/// Even the largest map stays far below the limit of 2048 terrain tiles.
const MAX_TILES_PER_SIDE: f64 = 32.0;
const SEAL_THICKNESS_HU: f64 = 64.0;
const EPS_HU: f64 = 0.5;

/// Flat floor blocks of the starting map with their bounds.
pub(crate) fn flat_floors(map: &Map) -> Vec<(&Block, Aabb)> {
    let floors = map.blocks.iter().filter(|b| is_starter_floor_block(b));
    floors.filter_map(|b| Some((b, b.bounds().ok()?))).collect()
}

/// The ground between the sky walls, on maps that still have their flat starting floor.
pub fn flat_floor_area(map: &Map) -> Option<(DVec2, DVec2)> {
    let floors = flat_floors(map);
    let (first, rest) = floors.split_first()?;
    let (mut lo, mut hi) = (first.1.min.truncate(), first.1.max.truncate());
    for (_, bb) in rest {
        lo = lo.min(bb.min.truncate());
        hi = hi.max(bb.max.truncate());
    }
    let (outer, middle) = (hi - lo, (lo + hi) * 0.5);
    for bb in map
        .blocks
        .iter()
        .filter(|b| is_skybox_only_block(b))
        .filter_map(|b| b.bounds().ok())
    {
        let size = bb.size().truncate();
        for axis in 0..2 {
            // A wall is thin on this axis and runs along the whole other side of the map.
            if size[axis] > 256.0 || size[1 - axis] < outer[1 - axis] * 0.9 {
                continue;
            }
            if bb.max[axis] < middle[axis] {
                lo[axis] = lo[axis].max(bb.max[axis]);
            } else if bb.min[axis] > middle[axis] {
                hi[axis] = hi[axis].min(bb.min[axis]);
            }
        }
    }
    (hi - lo)
        .cmpgt(DVec2::splat(64.0))
        .all()
        .then_some((lo, hi))
}

/// Height of the flat floor that stays visible around the area `lo..hi`, or `None` where the area
/// covers the map or the map has no such floor.
pub(crate) fn floor_around(map: &Map, lo: DVec2, hi: DVec2) -> Option<f64> {
    let (min, max) = flat_floor_area(map)?;
    let covered = lo.cmple(min + EPS_HU).all() && hi.cmpge(max - EPS_HU).all();
    if covered {
        return None;
    }
    flat_floors(map)
        .iter()
        .map(|(_, bb)| bb.max.z)
        .max_by(f64::total_cmp)
}

/// What is left of a floor block outside of `lo..hi`, reaching down to `bottom_z`.
pub(crate) fn floor_without(
    floor: &Block,
    bounds: &Aabb,
    lo: DVec2,
    hi: DVec2,
    bottom_z: f64,
) -> Result<Vec<Block>, SessionError> {
    let (min, max) = (bounds.min.truncate(), bounds.max.truncate());
    let (lo, hi) = (lo.clamp(min, max), hi.clamp(min, max));
    let pieces = [
        (min, DVec2::new(lo.x, max.y)),
        (DVec2::new(hi.x, min.y), max),
        (DVec2::new(lo.x, min.y), DVec2::new(hi.x, lo.y)),
        (DVec2::new(lo.x, hi.y), DVec2::new(hi.x, max.y)),
    ];
    let mut left = Vec::new();
    for (from, to) in pieces {
        if (to - from).min_element() < 1.0 {
            continue;
        }
        let bottom = bottom_z.min(bounds.max.z - 16.0);
        let mut piece = Block::from_aabb(
            STARTER_FLOOR_NAME.to_owned(),
            from.extend(bottom),
            to.extend(bounds.max.z),
            "TOOLS/TOOLSNODRAW",
        )
        .map_err(|e| SessionError::InvalidConfig(e.to_string()))?;
        for face in &mut piece.faces {
            let normal = face.plane.normal;
            if let Some(old) = floor
                .faces
                .iter()
                .find(|f| f.plane.normal.dot(normal) > 0.99)
            {
                face.material = old.material.clone();
                face.u_axis = old.u_axis;
                face.v_axis = old.v_axis;
                face.lightmap_scale = old.lightmap_scale;
            }
        }
        left.push(piece);
    }
    Ok(left)
}

/// Commands that turn the flat floor of a starting map into terrain of the same height and look,
/// sealed from below. There are none on maps without such a floor.
pub fn flat_floor_to_terrain_cmds(map: &Map) -> Result<Vec<Command>, SessionError> {
    let floors = flat_floors(map);
    let Some((area_lo, area_hi)) = flat_floor_area(map) else {
        return Ok(Vec::new());
    };
    // Tiles of the same size as terrain that already lies there have no gaps to it.
    let neighbour = map
        .blocks
        .iter()
        .filter(|b| block_has_displacement(b))
        .find_map(|b| Some(b.bounds().ok()?.size().x))
        .filter(|size| *size >= 128.0);
    let step = neighbour
        .unwrap_or(TILE_HU)
        .max((area_hi - area_lo).max_element() / MAX_TILES_PER_SIDE);

    let mut commands = Vec::new();
    let mut terrain = Vec::new();
    let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    for (floor, bb) in floors {
        lo = lo.min(bb.min);
        hi = hi.max(bb.max);
        commands.push(Command::Delete {
            target: floor.id.clone(),
        });
        let min = bb.min.truncate().max(area_lo);
        let max = bb.max.truncate().min(area_hi);
        if (max - min).min_element() < 1.0 {
            continue;
        }
        let Some(top) = floor.faces.iter().find(|f| f.plane.normal.z > 0.99) else {
            continue;
        };
        let count = ((max - min) / step).round().max(DVec2::ONE);
        let (tiles_x, tiles_y) = (count.x as usize, count.y as usize);
        let side = DISP_SIDE_VERTS - 1;
        let ground = HeightField::flat(tiles_x * side + 1, tiles_y * side + 1, min, max, bb.max.z);
        let cfg = DisplacementConfig {
            tiles_x,
            tiles_y,
            terrain_material: top.material.clone(),
            sealer_depth_hu: SEAL_THICKNESS_HU,
            road_alpha_blend: false,
        };
        let (tiles, _) =
            build_displacement_patches(&ground, &[], &cfg).map_err(SessionError::InvalidConfig)?;
        // Every second block seals one tile; one slab below everything does that here.
        for mut tile in tiles.into_iter().step_by(2) {
            tile.name = None;
            for face in tile.faces.iter_mut().filter(|f| f.displacement.is_some()) {
                face.u_axis = top.u_axis;
                face.v_axis = top.v_axis;
            }
            terrain.push(tile);
        }
    }
    if !terrain.is_empty() {
        commands.push(insert_all_cmd(terrain, Vec::new()));
    }
    let sealed = map
        .blocks
        .iter()
        .any(|b| b.name.as_deref() == Some(TERRAIN_SEAL_NAME));
    if !sealed {
        let top = ((hi.z - SEAL_THICKNESS_HU) / 16.0).floor() * 16.0;
        let bottom = top - SEAL_THICKNESS_HU;
        commands.push(seal_cmd(lo.truncate(), hi.truncate(), bottom, top));
        commands.extend(extend_starter_sky_walls_down_cmds(map, bottom));
    }
    Ok(commands)
}

/// Inserts everything as it is in one step, which is much faster than one command for each part.
pub(crate) fn insert_all_cmd(blocks: Vec<Block>, entities: Vec<Entity>) -> Command {
    Command::StampSubtree {
        blocks,
        entities,
        origin: [0.0; 3],
        angles_deg: [0.0; 3],
        auto_number_names: false,
        fixup_prefix: None,
        fixup_style: None,
    }
}

/// One invisible slab that closes the map below its terrain.
pub(crate) fn seal_cmd(lo: DVec2, hi: DVec2, bottom_z: f64, top_z: f64) -> Command {
    Command::Block {
        name: Some(TERRAIN_SEAL_NAME.to_owned()),
        shape: BlockSpec::Bounds {
            min: PositionSpec::absolute(lo.x, lo.y, bottom_z),
            max: PositionSpec::absolute(hi.x, hi.y, top_z),
            material: Some("TOOLS/TOOLSNODRAW".to_owned()),
        },
    }
}
