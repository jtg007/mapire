use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use omni_map::{
    Block, build_cave_shell_blocks, build_structure_foundations, collect_structure_footprints,
    downgrade_power4_blocks_to_3, is_cave_seal_block, is_foundation_block,
    seal_displacement_backsides, stitch_terrain_to_structures,
};

use crate::anchor::resolve_position;
use crate::command::PositionSpec;
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_arch::validate_prefix;
use crate::exec_disp::{invalid, resolve_disp_target_ids, resolve_worldspawn_blocks, unique_ids};
use crate::exec_disp_reground::{clear_exposed_hidden_ground, stitch_and_record};
use crate::targets::{ensure_name_unique, non_empty_or, push_unique_id, resolve_mutable_targets};

const DEFAULT_CAVE_MATERIAL: &str = "common/nature/blend_grass_mud_003";
const DEFAULT_FOUNDATION_MATERIAL: &str = "CONCRETE/CONCRETEWALL001A";
const CAVE_DISP_PREFIX: &str = "cave_disp_";
const CAVE_SEAL_PREFIX: &str = "cave_seal_";
const FOUNDATION_PREFIX: &str = "foundation_";
const MIN_CAVE_SIZE_HU: f64 = 128.0;
const MIN_CAVE_WALL_THICKNESS_HU: f64 = 16.0;
const MIN_COLLAR_WIDTH_HU: f64 = 16.0;
const MAX_COLLAR_WIDTH_HU: f64 = 1024.0;
const FOUNDATION_EMBED_DEPTH_HU: f64 = 32.0;
const COLLAR_BLEND_ALPHA: f32 = 220.0;

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_create_cave_shell(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    name: Option<&str>,
    origin_spec: &PositionSpec,
    size: [f64; 3],
    wall_thickness: f64,
    material: Option<&str>,
    open_south: bool,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd": "create_cave_shell", "origin": [0, 0, 0], "size": [512, 512, 320], "wall_thickness": 32}"#;
    let clean_prefix = validate_prefix(name, "create_cave_shell")?;
    let origin = resolve_position(ctx.map, origin_spec)?;
    if !DVec3::from_array(size).is_finite() || size.iter().any(|&v| v < MIN_CAVE_SIZE_HU) {
        return Err(invalid(
            "create_cave_shell",
            format!("size axes must be finite and >= {MIN_CAVE_SIZE_HU} HU"),
            EXP,
        ));
    }
    if !wall_thickness.is_finite() || wall_thickness < MIN_CAVE_WALL_THICKNESS_HU {
        return Err(invalid(
            "create_cave_shell",
            format!("wall_thickness must be finite and >= {MIN_CAVE_WALL_THICKNESS_HU} HU"),
            EXP,
        ));
    }

    let mat = non_empty_or(material, DEFAULT_CAVE_MATERIAL);
    let mut generated = build_cave_shell_blocks(origin, size, wall_thickness, mat, open_south)?;
    let mut id_map = BTreeMap::new();
    let mut sub_index = 0u32;

    for block in &mut generated {
        if is_cave_seal_block(block) {
            continue;
        }
        let old_id = block.id.clone();
        let assigned_name = clean_prefix.map(|prefix| {
            let suffix = old_id.strip_prefix(CAVE_DISP_PREFIX).unwrap_or(&old_id);
            format!("{prefix}.{suffix}")
        });
        if let Some(ref bn) = assigned_name {
            ensure_name_unique(ctx.map, bn, None)?;
        }
        let new_id = ctx.next_id('b', cmd_bytes, sub_index);
        sub_index += 1;
        block.id = new_id.clone();
        block.name = assigned_name;
        id_map.insert(old_id, new_id);
    }

    for block in &mut generated {
        if !is_cave_seal_block(block) {
            continue;
        }
        let old_disp = block
            .name
            .as_deref()
            .and_then(|n| n.strip_prefix(CAVE_SEAL_PREFIX));
        let seal_name = old_disp
            .and_then(|d| id_map.get(d))
            .map(|new_disp_id| format!("{CAVE_SEAL_PREFIX}{new_disp_id}"))
            .or_else(|| block.name.clone());
        if let Some(ref bn) = seal_name {
            ensure_name_unique(ctx.map, bn, None)?;
        }
        block.id = ctx.next_id('b', cmd_bytes, sub_index);
        sub_index += 1;
        block.name = seal_name;
    }

    for block in &generated {
        block.validate()?;
    }
    for block in generated {
        ctx.outcome.created_ids.push(block.id.clone());
        ctx.map.blocks.push(block);
    }
    Ok(())
}

pub(crate) fn exec_seal_displacement_backsides(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    targets: &[String],
    thickness_hu: f64,
    margin_hu: f64,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd": "seal_displacement_backsides", "targets": [], "thickness_hu": 32, "margin_hu": 16}"#;
    if !thickness_hu.is_finite() || thickness_hu < MIN_CAVE_WALL_THICKNESS_HU {
        return Err(invalid(
            "seal_displacement_backsides",
            format!("thickness_hu must be finite and >= {MIN_CAVE_WALL_THICKNESS_HU} HU"),
            EXP,
        ));
    }
    if !margin_hu.is_finite() || margin_hu < 0.0 {
        return Err(invalid(
            "seal_displacement_backsides",
            "margin_hu must be finite and >= 0 HU",
            EXP,
        ));
    }

    let target_ids = resolve_disp_target_ids(ctx.map, targets, "seal_displacement_backsides")?;
    if target_ids.is_empty() {
        return Ok(());
    }

    let stale_ids: BTreeSet<String> = ctx
        .map
        .blocks
        .iter()
        .filter(|b| target_ids.iter().any(|tid| is_seal_for_target(b, tid)))
        .map(|b| b.id.clone())
        .collect();

    let mut fresh =
        seal_displacement_backsides(&ctx.map.blocks, &target_ids, thickness_hu, margin_hu);
    for block in &fresh {
        if let Some(ref bn) = block.name
            && ctx.map.blocks.iter().any(|existing| {
                !stale_ids.contains(&existing.id) && existing.name.as_deref() == Some(bn.as_str())
            })
        {
            return Err(invalid(
                "seal_displacement_backsides",
                format!("non-seal block already uses name `{bn}`"),
                "unique cave_seal_* names",
            ));
        }
        block.validate()?;
    }

    if !stale_ids.is_empty() {
        ctx.map.blocks.retain(|b| {
            if stale_ids.contains(&b.id) {
                ctx.outcome.deleted_ids.push(b.id.clone());
                false
            } else {
                true
            }
        });
    }

    for (idx, block) in fresh.iter_mut().enumerate() {
        block.id = ctx.next_id('b', cmd_bytes, idx as u32);
    }
    for block in fresh {
        ctx.outcome.created_ids.push(block.id.clone());
        ctx.map.blocks.push(block);
    }
    Ok(())
}

pub(crate) fn exec_downgrade_displacement_power(
    ctx: &mut ExecContext<'_>,
    targets: &[String],
) -> Result<(), CommandError> {
    let target_ids: Vec<String> = if targets.is_empty() {
        ctx.map
            .blocks
            .iter()
            .filter(|b| {
                b.faces
                    .iter()
                    .any(|f| f.displacement.as_ref().is_some_and(|d| d.power >= 4))
            })
            .map(|b| b.id.clone())
            .collect()
    } else {
        resolve_worldspawn_blocks(ctx.map, targets, "downgrade_displacement_power")?
            .into_iter()
            .map(|i| ctx.map.blocks[i].id.clone())
            .collect()
    };
    if target_ids.is_empty() {
        return Ok(());
    }

    let touched_ids = unique_ids(downgrade_power4_blocks_to_3(
        &mut ctx.map.blocks,
        &target_ids,
    ));
    if touched_ids.is_empty() {
        return Ok(());
    }
    for id in &touched_ids {
        push_unique_id(&mut ctx.outcome.modified_ids, id.clone());
    }
    let _ = stitch_and_record(ctx, &touched_ids);
    Ok(())
}

pub(crate) fn exec_stitch_terrain_to_structures(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    structure_ids: &[String],
    collar_width_hu: f64,
    add_foundations: bool,
    blend_collar_alpha: bool,
    foundation_material: Option<&str>,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd": "stitch_terrain_to_structures", "structure_ids": [], "collar_width_hu": 128, "add_foundations": true, "blend_collar_alpha": true}"#;
    if !collar_width_hu.is_finite()
        || !(MIN_COLLAR_WIDTH_HU..=MAX_COLLAR_WIDTH_HU).contains(&collar_width_hu)
    {
        return Err(invalid(
            "stitch_terrain_to_structures",
            format!(
                "collar_width_hu must be finite and in {MIN_COLLAR_WIDTH_HU}..={MAX_COLLAR_WIDTH_HU} HU"
            ),
            EXP,
        ));
    }

    let resolved_ids: Vec<String> = if structure_ids.is_empty() {
        Vec::new()
    } else {
        let mut unique = BTreeSet::new();
        for target in structure_ids {
            let sel = resolve_mutable_targets(ctx.map, target)?;
            for i in sel.block_indices {
                unique.insert(ctx.map.blocks[i].id.clone());
            }
            for i in sel.entity_indices {
                unique.insert(ctx.map.entities[i].id.clone());
            }
            for (eidx, bidx) in sel.entity_blocks {
                unique.insert(ctx.map.entities[eidx].blocks[bidx].id.clone());
            }
        }
        unique.into_iter().collect()
    };

    let footprints =
        collect_structure_footprints(&ctx.map.blocks, &ctx.map.entities, &resolved_ids);
    if footprints.is_empty() {
        return Ok(());
    }

    if add_foundations {
        let mat = non_empty_or(foundation_material, DEFAULT_FOUNDATION_MATERIAL);
        let stale_names: BTreeSet<String> = footprints
            .iter()
            .map(|fp| format!("{FOUNDATION_PREFIX}{}", fp.id))
            .collect();
        let stale_ids: BTreeSet<String> = ctx
            .map
            .blocks
            .iter()
            .filter(|b| {
                is_foundation_block(b) && b.name.as_deref().is_some_and(|n| stale_names.contains(n))
            })
            .map(|b| b.id.clone())
            .collect();
        let mut fresh = build_structure_foundations(
            &ctx.map.blocks,
            &footprints,
            mat,
            FOUNDATION_EMBED_DEPTH_HU,
        );
        for block in &fresh {
            block.validate()?;
        }
        if !stale_ids.is_empty() {
            ctx.map.blocks.retain(|b| {
                if stale_ids.contains(&b.id) {
                    ctx.outcome.deleted_ids.push(b.id.clone());
                    false
                } else {
                    true
                }
            });
        }
        for (idx, block) in fresh.iter_mut().enumerate() {
            block.id = ctx.next_id('b', cmd_bytes, idx as u32);
        }
        for block in fresh {
            ctx.outcome.created_ids.push(block.id.clone());
            ctx.map.blocks.push(block);
        }
    }

    let report = stitch_terrain_to_structures(
        &mut ctx.map.blocks,
        &footprints,
        collar_width_hu,
        blend_collar_alpha.then_some(COLLAR_BLEND_ALPHA),
    );
    let lowered = !report.touched_disp_ids.is_empty();
    for id in report.touched_disp_ids {
        push_unique_id(&mut ctx.outcome.modified_ids, id);
    }
    if lowered {
        clear_exposed_hidden_ground(ctx, cmd_bytes);
    }
    Ok(())
}

fn is_seal_for_target(block: &Block, target_id: &str) -> bool {
    if !is_cave_seal_block(block) {
        return false;
    }
    let Some(rest) = block
        .name
        .as_deref()
        .and_then(|n| n.strip_prefix(CAVE_SEAL_PREFIX))
        .and_then(|n| n.strip_prefix(target_id))
    else {
        return false;
    };
    rest.is_empty()
        || rest.starts_with("_skirt_")
        || rest.strip_prefix("_f").is_some_and(|s| {
            let digits = s.split('_').next().unwrap_or("");
            !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
        })
}
