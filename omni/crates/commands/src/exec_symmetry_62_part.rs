use glam::DVec3;
use omni_map::{
    Aabb, BOUNDARY_WALL_PREFIX, Block, Entity, SKYBOX_RING_TAG_KEY, SymmetryMode,
    SymmetrySourceSide, TERRAIN_FILL_PREFIX, TERRAIN_SEAL_NAME,
};

use crate::error::CommandError;
use crate::exec::ExecContext;

const AXIS_STRADDLE_CENTROID_TOL_HU: f64 = 64.0;
const ON_AXIS_EPS_HU: f64 = 1e-3;
const WORLD_SINGLETONS: [&str; 8] = [
    "emp_info_params",
    "light_environment",
    "env_fog_controller",
    "emp_info_map_overview",
    "sky_camera",
    "shadow_control",
    "env_tonemap_controller",
    "water_lod_control",
];

#[derive(Clone, Copy)]
pub(crate) struct SplitRule {
    pub primary_y: bool,
    pub primary_pos: bool,
    pub secondary_pos: bool,
}

fn is_world_singleton(ent: &Entity) -> bool {
    let cls = ent.classname.trim().to_ascii_lowercase();
    WORLD_SINGLETONS.contains(&cls.as_str())
}

fn is_be_entity(ent: &Entity) -> bool {
    let cls = ent.classname.trim().to_ascii_lowercase();
    cls.contains("_imp_") || cls.ends_with("_imp")
}

fn is_skybox_block(blk: &Block) -> bool {
    !blk.faces.is_empty()
        && blk.faces.iter().all(|f| {
            let norm = f.material.trim().replace('\\', "/").to_ascii_lowercase();
            let base = norm.rsplit('/').next().unwrap_or("");
            base == "toolsskybox" || base == "toolsskybox2d"
        })
}

fn is_skybox_ring_tagged_block(blk: &Block) -> bool {
    blk.editor_meta
        .as_ref()
        .is_some_and(|m| m.extra_properties.contains_key(SKYBOX_RING_TAG_KEY))
}

fn is_skybox_ring_tagged_entity(ent: &Entity) -> bool {
    ent.properties
        .keys()
        .any(|k| k.eq_ignore_ascii_case(SKYBOX_RING_TAG_KEY))
}

fn should_skip_block(blk: &Block, bounds: &Aabb, step: SymmetryMode, center_xy: [f64; 2]) -> bool {
    let is_world_shell = |id: &str| {
        id == "starter_floor"
            || id.starts_with("starter_floor_")
            || id == TERRAIN_SEAL_NAME
            || id.starts_with(TERRAIN_FILL_PREFIX)
            || id.starts_with(BOUNDARY_WALL_PREFIX)
    };
    if is_world_shell(&blk.id) || blk.name.as_deref().is_some_and(is_world_shell) {
        return true;
    }
    if is_skybox_block(blk) || is_skybox_ring_tagged_block(blk) {
        return true;
    }
    straddles_axis_centered(bounds, step, center_xy)
}

fn should_skip_entity(
    ent: &Entity,
    step: SymmetryMode,
    center_xy: [f64; 2],
) -> Result<bool, CommandError> {
    if is_world_singleton(ent) || is_skybox_ring_tagged_entity(ent) {
        return Ok(true);
    }
    if !ent.blocks.is_empty() {
        if ent.blocks.iter().all(is_skybox_block) {
            return Ok(true);
        }
        return match entity_combined_bounds(ent)? {
            Some(bounds) => Ok(straddles_axis_centered(&bounds, step, center_xy)),
            None => Ok(true),
        };
    }
    let Some(origin) = ent.origin() else {
        return Ok(true);
    };
    let dx = (origin.x - center_xy[0]).abs();
    let dy = (origin.y - center_xy[1]).abs();
    let on_axis = match step {
        SymmetryMode::MirrorX => dx <= ON_AXIS_EPS_HU,
        SymmetryMode::MirrorY => dy <= ON_AXIS_EPS_HU,
        SymmetryMode::Point180 | SymmetryMode::QuadXY => dx.hypot(dy) <= ON_AXIS_EPS_HU,
    };
    Ok(on_axis)
}

fn straddles_axis_centered(bounds: &Aabb, step: SymmetryMode, center_xy: [f64; 2]) -> bool {
    let [cx, cy] = center_xy;
    let c = bounds.center();
    let sx = bounds.min.x < cx - ON_AXIS_EPS_HU && bounds.max.x > cx + ON_AXIS_EPS_HU;
    let sy = bounds.min.y < cy - ON_AXIS_EPS_HU && bounds.max.y > cy + ON_AXIS_EPS_HU;
    match step {
        SymmetryMode::MirrorX => sx && (c.x - cx).abs() <= AXIS_STRADDLE_CENTROID_TOL_HU,
        SymmetryMode::MirrorY => sy && (c.y - cy).abs() <= AXIS_STRADDLE_CENTROID_TOL_HU,
        SymmetryMode::Point180 | SymmetryMode::QuadXY => {
            sx && sy && (c.x - cx).hypot(c.y - cy) <= AXIS_STRADDLE_CENTROID_TOL_HU
        }
    }
}

fn entity_combined_bounds(ent: &Entity) -> Result<Option<Aabb>, CommandError> {
    let mut acc: Option<Aabb> = None;
    for blk in &ent.blocks {
        let b = blk.bounds()?;
        acc = Some(match acc {
            None => b,
            Some(cur) => Aabb {
                min: cur.min.min(b.min),
                max: cur.max.max(b.max),
            },
        });
    }
    Ok(acc)
}

fn entity_centroid(ent: &Entity) -> Result<Option<DVec3>, CommandError> {
    if let Some(o) = ent.origin() {
        return Ok(Some(o));
    }
    let mut sum = DVec3::ZERO;
    let mut count = 0usize;
    for blk in &ent.blocks {
        sum += blk.bounds()?.center();
        count += 1;
    }
    Ok((count > 0).then(|| sum / (count as f64)))
}

pub(crate) fn choose_split_rule(
    ctx: &ExecContext<'_>,
    step: SymmetryMode,
    source_side: SymmetrySourceSide,
    center_xy: [f64; 2],
) -> Result<SplitRule, CommandError> {
    let (x_pos, x_be, x_cnt) = count_side_bias(ctx, step, center_xy, false)?;
    let (y_pos, y_be, y_cnt) = count_side_bias(ctx, step, center_xy, true)?;
    let make = |py, pp, sp| SplitRule {
        primary_y: py,
        primary_pos: pp,
        secondary_pos: sp,
    };
    let rule = match (step, source_side) {
        (SymmetryMode::MirrorX, SymmetrySourceSide::NegX) => make(false, false, y_pos),
        (SymmetryMode::MirrorX, SymmetrySourceSide::PosX) => make(false, true, y_pos),
        (SymmetryMode::MirrorX, _) => make(false, x_pos, y_pos),
        (SymmetryMode::MirrorY, SymmetrySourceSide::NegY) => make(true, false, x_pos),
        (SymmetryMode::MirrorY, SymmetrySourceSide::PosY) => make(true, true, x_pos),
        (SymmetryMode::MirrorY, _) => make(true, y_pos, x_pos),
        (_, SymmetrySourceSide::NegX) => make(false, false, y_pos),
        (_, SymmetrySourceSide::PosX) => make(false, true, y_pos),
        (_, SymmetrySourceSide::NegY) => make(true, false, x_pos),
        (_, SymmetrySourceSide::PosY) => make(true, true, x_pos),
        (_, SymmetrySourceSide::Auto) => {
            let use_y = if x_be != y_be {
                y_be > x_be
            } else {
                y_cnt > x_cnt
            };
            if use_y {
                make(true, y_pos, x_pos)
            } else {
                make(false, x_pos, y_pos)
            }
        }
    };
    Ok(rule)
}

fn count_side_bias(
    ctx: &ExecContext<'_>,
    step: SymmetryMode,
    center_xy: [f64; 2],
    use_y: bool,
) -> Result<(bool, usize, usize), CommandError> {
    let pivot = if use_y { center_xy[1] } else { center_xy[0] };
    let (mut neg_be, mut pos_be, mut neg_cnt, mut pos_cnt) = (0usize, 0usize, 0usize, 0usize);
    for blk in &ctx.map.blocks {
        let bounds = blk.bounds()?;
        if should_skip_block(blk, &bounds, step, center_xy) {
            continue;
        }
        let d = if use_y {
            bounds.center().y
        } else {
            bounds.center().x
        } - pivot;
        if d < -ON_AXIS_EPS_HU {
            neg_cnt += 1;
        } else if d > ON_AXIS_EPS_HU {
            pos_cnt += 1;
        }
    }
    for ent in &ctx.map.entities {
        if should_skip_entity(ent, step, center_xy)? {
            continue;
        }
        let Some(c) = entity_centroid(ent)? else {
            continue;
        };
        let d = if use_y { c.y } else { c.x } - pivot;
        let is_be = is_be_entity(ent);
        if d < -ON_AXIS_EPS_HU {
            neg_cnt += 1;
            neg_be += usize::from(is_be);
        } else if d > ON_AXIS_EPS_HU {
            pos_cnt += 1;
            pos_be += usize::from(is_be);
        }
    }
    let pick_pos = if neg_be != pos_be {
        pos_be > neg_be
    } else {
        pos_cnt > neg_cnt
    };
    Ok((pick_pos, pos_be.abs_diff(neg_be), pos_cnt.abs_diff(neg_cnt)))
}

fn classify_is_source(
    c: DVec3,
    step: SymmetryMode,
    center_xy: [f64; 2],
    rule: SplitRule,
) -> Option<bool> {
    let dx = c.x - center_xy[0];
    let dy = c.y - center_xy[1];
    let (d_pri, d_sec) = if rule.primary_y { (dy, dx) } else { (dx, dy) };
    if d_pri.abs() > ON_AXIS_EPS_HU {
        return Some(if rule.primary_pos {
            d_pri > 0.0
        } else {
            d_pri < 0.0
        });
    }
    if matches!(step, SymmetryMode::Point180 | SymmetryMode::QuadXY) && d_sec.abs() > ON_AXIS_EPS_HU
    {
        return Some(if rule.secondary_pos {
            d_sec > 0.0
        } else {
            d_sec < 0.0
        });
    }
    None
}

pub(crate) fn partition_blocks(
    blocks: &[Block],
    step: SymmetryMode,
    center_xy: [f64; 2],
    rule: SplitRule,
) -> Result<(Vec<usize>, Vec<usize>), CommandError> {
    let (mut src, mut dst) = (Vec::new(), Vec::new());
    for (idx, blk) in blocks.iter().enumerate() {
        let bounds = blk.bounds()?;
        if should_skip_block(blk, &bounds, step, center_xy) {
            continue;
        }
        match classify_is_source(bounds.center(), step, center_xy, rule) {
            Some(true) => src.push(idx),
            Some(false) => dst.push(idx),
            None => {}
        }
    }
    Ok((src, dst))
}

pub(crate) fn partition_entities(
    entities: &[Entity],
    step: SymmetryMode,
    center_xy: [f64; 2],
    rule: SplitRule,
) -> Result<(Vec<usize>, Vec<usize>), CommandError> {
    let (mut src, mut dst) = (Vec::new(), Vec::new());
    for (idx, ent) in entities.iter().enumerate() {
        if should_skip_entity(ent, step, center_xy)? {
            continue;
        }
        let Some(c) = entity_centroid(ent)? else {
            continue;
        };
        match classify_is_source(c, step, center_xy, rule) {
            Some(true) => src.push(idx),
            Some(false) => dst.push(idx),
            None => {}
        }
    }
    Ok((src, dst))
}

#[cfg(test)]
mod tests {
    use omni_map::{Map, SkyboxRingConfig};

    use crate::{BlockSpec, Command, History, PositionSpec};

    use super::*;

    #[test]
    fn apply_symmetry_preserves_3d_skybox_ring_tiles_and_entities_untouched() {
        let h0 = History::new(Map::new());
        let (h1, _) = h0
            .apply(&[
                Command::Block {
                    name: Some("nf_pad".to_owned()),
                    shape: BlockSpec::Bounds {
                        min: PositionSpec::absolute(-1024.0, -1024.0, 0.0),
                        max: PositionSpec::absolute(-512.0, -512.0, 64.0),
                        material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
                    },
                },
                Command::Block {
                    name: Some("terrain_fill_1".to_owned()),
                    shape: BlockSpec::Bounds {
                        min: PositionSpec::absolute(-2048.0, -2048.0, -128.0),
                        max: PositionSpec::absolute(512.0, 512.0, -64.0),
                        material: Some("TOOLS/TOOLSNODRAW".to_owned()),
                    },
                },
                Command::Build3dSkyboxRing {
                    config: SkyboxRingConfig::default(),
                },
            ])
            .expect("build pad + terrain_fill + 3d skybox ring");
        let ring_blocks_before = h1
            .map()
            .blocks
            .iter()
            .filter(|b| is_skybox_ring_tagged_block(b))
            .count();
        assert!(
            ring_blocks_before >= 8,
            "expected >= 8 tagged skybox ring blocks"
        );

        let (h2, _) = h1
            .apply(&[Command::ApplySymmetry {
                mode: SymmetryMode::Point180,
                source_side: SymmetrySourceSide::NegX,
                center_xy: [0.0, 0.0],
                swap_faction: true,
                repair_existing: true,
            }])
            .expect("apply 180 symmetry");
        let ring_blocks_after = h2
            .map()
            .blocks
            .iter()
            .filter(|b| is_skybox_ring_tagged_block(b))
            .count();
        assert_eq!(
            ring_blocks_after, ring_blocks_before,
            "ApplySymmetry must never duplicate or delete 3D skybox ring tiles"
        );
        assert_eq!(
            h2.map()
                .blocks
                .iter()
                .filter(|b| b.name.as_deref() == Some("terrain_fill_1"))
                .count(),
            1,
            "ApplySymmetry must never duplicate terrain_fill_* sealing slabs"
        );
        assert_eq!(
            h2.map()
                .blocks
                .iter()
                .filter(|b| {
                    !is_skybox_ring_tagged_block(b)
                        && !is_skybox_block(b)
                        && b.name.as_deref() != Some("terrain_fill_1")
                })
                .count(),
            2,
            "playable pad must still mirror cleanly"
        );
    }
}
