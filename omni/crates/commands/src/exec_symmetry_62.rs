use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use omni_map::{
    Block, Entity, SymmetryMode, SymmetrySourceSide, block_has_displacement,
    stitch_displacement_alphas, stitch_displacement_seams, swap_empires_faction_classname,
    swap_empires_faction_model, swap_empires_faction_properties, swap_targetname_faction_token,
    transform_angles_3d, transform_info_overlay_properties, transform_movedir_str,
    transform_point_xy,
};

use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_disp::invalid;
use crate::exec_symmetry_62_part::{choose_split_rule, partition_blocks, partition_entities};
use crate::exec_zones_sym_62::{
    collect_used_names_lower, get_prop_ci, make_unique_name, rewrite_entity_io_refs, set_prop_ci,
};
use crate::targets::format_origin;

pub(crate) fn exec_apply_symmetry(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    mode: SymmetryMode,
    source_side: SymmetrySourceSide,
    center_xy: [f64; 2],
    swap_faction: bool,
    repair_existing: bool,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd":"apply_symmetry","mode":"point180","source_side":"auto","center_xy":[0,0],"swap_faction":true,"repair_existing":true}"#;
    if !center_xy[0].is_finite() || !center_xy[1].is_finite() {
        return Err(invalid(
            "apply_symmetry",
            "center_xy coordinates must be finite",
            EXP,
        ));
    }

    let steps: &[SymmetryMode] = match mode {
        SymmetryMode::QuadXY => &[SymmetryMode::MirrorX, SymmetryMode::MirrorY],
        other => &[other],
    };
    let mut sub_idx = 0u32;
    let mut created_in_cmd: BTreeSet<String> = BTreeSet::new();
    for &step in steps {
        let step_source = match (mode, step, source_side) {
            (SymmetryMode::QuadXY, SymmetryMode::MirrorX, SymmetrySourceSide::NegY)
            | (SymmetryMode::QuadXY, SymmetryMode::MirrorX, SymmetrySourceSide::PosY)
            | (SymmetryMode::QuadXY, SymmetryMode::MirrorY, SymmetrySourceSide::NegX)
            | (SymmetryMode::QuadXY, SymmetryMode::MirrorY, SymmetrySourceSide::PosX) => {
                SymmetrySourceSide::Auto
            }
            _ => source_side,
        };
        apply_single_step(
            ctx,
            cmd_bytes,
            &mut sub_idx,
            &mut created_in_cmd,
            step,
            step_source,
            center_xy,
            swap_faction,
            repair_existing,
        )?;
    }
    let disp_ids: Vec<String> = ctx
        .map
        .blocks
        .iter()
        .filter(|b| block_has_displacement(b))
        .map(|b| b.id.clone())
        .collect();
    if !disp_ids.is_empty() {
        let _ = stitch_displacement_seams(&mut ctx.map.blocks, &disp_ids);
        let _ = stitch_displacement_alphas(&mut ctx.map.blocks, &disp_ids);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_single_step(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    sub_idx: &mut u32,
    created_in_cmd: &mut BTreeSet<String>,
    step: SymmetryMode,
    source_side: SymmetrySourceSide,
    center_xy: [f64; 2],
    swap_faction: bool,
    repair_existing: bool,
) -> Result<(), CommandError> {
    let split = choose_split_rule(ctx, step, source_side, center_xy)?;
    let (src_block_indices, dst_block_indices) =
        partition_blocks(&ctx.map.blocks, step, center_xy, split)?;
    let (src_ent_indices, dst_ent_indices) =
        partition_entities(&ctx.map.entities, step, center_xy, split)?;

    let mut new_blocks = Vec::with_capacity(src_block_indices.len());
    let mut new_entities = Vec::with_capacity(src_ent_indices.len());
    for &bidx in &src_block_indices {
        let mut blk = ctx.map.blocks[bidx].clone();
        transform_block(&mut blk, step, center_xy)?;
        new_blocks.push(blk);
    }
    for &eidx in &src_ent_indices {
        let mut ent = ctx.map.entities[eidx].clone();
        transform_entity(&mut ent, step, center_xy, swap_faction)?;
        new_entities.push(ent);
    }

    if repair_existing {
        let del_blocks: BTreeSet<usize> = dst_block_indices.into_iter().collect();
        let del_ents: BTreeSet<usize> = dst_ent_indices.into_iter().collect();
        let mut kept_blocks =
            Vec::with_capacity(ctx.map.blocks.len().saturating_sub(del_blocks.len()));
        for (idx, blk) in ctx.map.blocks.drain(..).enumerate() {
            if del_blocks.contains(&idx) {
                if created_in_cmd.remove(&blk.id) {
                    ctx.outcome.created_ids.retain(|id| id != &blk.id);
                } else {
                    ctx.outcome.deleted_ids.push(blk.id);
                }
            } else {
                kept_blocks.push(blk);
            }
        }
        ctx.map.blocks = kept_blocks;

        let mut kept_ents =
            Vec::with_capacity(ctx.map.entities.len().saturating_sub(del_ents.len()));
        for (idx, ent) in ctx.map.entities.drain(..).enumerate() {
            if del_ents.contains(&idx) {
                if created_in_cmd.remove(&ent.id) {
                    ctx.outcome.created_ids.retain(|id| id != &ent.id);
                } else {
                    ctx.outcome.deleted_ids.push(ent.id);
                }
            } else {
                kept_ents.push(ent);
            }
        }
        ctx.map.entities = kept_ents;
    }

    let mut used_names = collect_used_names_lower(ctx.map);
    assign_mirrored_block_names(&mut new_blocks, swap_faction, &mut used_names);
    let tn_rename = build_targetname_rename_map(&new_entities, swap_faction, &mut used_names);
    finalize_mirrored_entities(&mut new_entities, swap_faction, &tn_rename, &mut used_names);

    for mut blk in new_blocks {
        let id = ctx.next_id('b', cmd_bytes, *sub_idx);
        *sub_idx += 1;
        blk.id = id.clone();
        created_in_cmd.insert(id.clone());
        ctx.outcome.created_ids.push(id);
        ctx.map.blocks.push(blk);
    }
    for mut ent in new_entities {
        for blk in &mut ent.blocks {
            blk.id = ctx.next_id('b', cmd_bytes, *sub_idx);
            *sub_idx += 1;
        }
        let id = ctx.next_id('e', cmd_bytes, *sub_idx);
        *sub_idx += 1;
        ent.id = id.clone();
        created_in_cmd.insert(id.clone());
        ctx.outcome.created_ids.push(id);
        ctx.map.entities.push(ent);
    }
    Ok(())
}

fn transform_block(
    blk: &mut Block,
    step: SymmetryMode,
    center_xy: [f64; 2],
) -> Result<(), CommandError> {
    blk.clear_vmf_ids();
    let pivot = DVec3::new(center_xy[0], center_xy[1], 0.0);
    match step {
        SymmetryMode::Point180 | SymmetryMode::QuadXY => {
            blk.rotate_around(pivot, DVec3::Z, 180.0)?
        }
        SymmetryMode::MirrorX => blk.flip_around(pivot, DVec3::X)?,
        SymmetryMode::MirrorY => blk.flip_around(pivot, DVec3::Y)?,
    }
    blk.validate()?;
    Ok(())
}

fn transform_entity(
    ent: &mut Entity,
    step: SymmetryMode,
    center_xy: [f64; 2],
    swap_faction: bool,
) -> Result<(), CommandError> {
    ent.clear_vmf_ids();
    for blk in &mut ent.blocks {
        transform_block(blk, step, center_xy)?;
    }
    let orig_origin = ent.origin();
    if let Some(origin) = orig_origin {
        let [nx, ny] = transform_point_xy([origin.x, origin.y], step, center_xy);
        set_prop_ci(
            &mut ent.properties,
            "origin",
            format_origin(DVec3::new(nx, ny, origin.z)),
        );
    }
    if ent.classname.eq_ignore_ascii_case("info_overlay") {
        ent.properties = transform_info_overlay_properties(
            &ent.properties,
            orig_origin.unwrap_or(DVec3::ZERO),
            step,
            center_xy,
        );
    }
    if let Some(raw_angles) = get_prop_ci(&ent.properties, "angles").map(str::to_owned)
        && let Some(pyr) = parse_angles_lenient(&raw_angles)
    {
        let next = transform_angles_3d(pyr, step);
        set_prop_ci(
            &mut ent.properties,
            "angles",
            format_origin(DVec3::from_array(next)),
        );
    }
    if let Some(raw_md) = get_prop_ci(&ent.properties, "movedir").map(str::to_owned) {
        let next_md = transform_movedir_str(&raw_md, step);
        set_prop_ci(&mut ent.properties, "movedir", next_md);
    }
    if swap_faction {
        let orig_cls = ent.classname.clone();
        ent.classname = swap_empires_faction_classname(&orig_cls);
        ent.properties = swap_empires_faction_properties(&orig_cls, &ent.properties);
        if let Some(model) = get_prop_ci(&ent.properties, "model").map(str::to_owned) {
            let next_model = swap_empires_faction_model(&model);
            if next_model != model {
                set_prop_ci(&mut ent.properties, "model", next_model);
            }
        }
    }
    Ok(())
}

fn parse_angles_lenient(raw: &str) -> Option<[f64; 3]> {
    let parts: Vec<&str> = raw.split_whitespace().collect();
    if parts.is_empty() || parts.len() > 3 {
        return None;
    }
    let mut vals = [0.0f64; 3];
    for (slot, part) in vals.iter_mut().zip(parts) {
        let parsed: f64 = part.parse().ok()?;
        if !parsed.is_finite() {
            return None;
        }
        *slot = parsed;
    }
    Some(vals)
}

fn derive_sym_name(raw: &str, swap_faction: bool, used: &mut BTreeSet<String>) -> String {
    let candidate = if swap_faction {
        let swapped = swap_targetname_faction_token(raw);
        if swapped.eq_ignore_ascii_case(raw) {
            format!("{raw}_sym")
        } else {
            swapped
        }
    } else {
        format!("{raw}_sym")
    };
    make_unique_name(&candidate, used)
}

fn assign_mirrored_block_names(
    blocks: &mut [Block],
    swap_faction: bool,
    used: &mut BTreeSet<String>,
) {
    for blk in blocks {
        if let Some(raw) = blk.name.clone().filter(|s| !s.trim().is_empty()) {
            blk.name = Some(derive_sym_name(raw.trim(), swap_faction, used));
        }
    }
}

fn build_targetname_rename_map(
    entities: &[Entity],
    swap_faction: bool,
    used: &mut BTreeSet<String>,
) -> BTreeMap<String, String> {
    let mut rename = BTreeMap::new();
    for ent in entities {
        if let Some(tn) = get_prop_ci(&ent.properties, "targetname")
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.starts_with('!'))
        {
            let key = tn.to_ascii_lowercase();
            rename
                .entry(key)
                .or_insert_with(|| derive_sym_name(tn, swap_faction, used));
        }
    }
    rename
}

fn finalize_mirrored_entities(
    entities: &mut [Entity],
    swap_faction: bool,
    tn_rename: &BTreeMap<String, String>,
    used: &mut BTreeSet<String>,
) {
    for ent in entities {
        let mut synced_name = false;
        if let Some(tn) = get_prop_ci(&ent.properties, "targetname")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            && let Some(next_tn) = tn_rename.get(&tn.to_ascii_lowercase())
        {
            set_prop_ci(&mut ent.properties, "targetname", next_tn.clone());
            if ent
                .name
                .as_deref()
                .is_some_and(|n| n.trim().eq_ignore_ascii_case(&tn))
            {
                ent.name = Some(next_tn.clone());
                synced_name = true;
            }
        }
        if !synced_name && let Some(raw_name) = ent.name.clone().filter(|s| !s.trim().is_empty()) {
            ent.name = Some(derive_sym_name(raw_name.trim(), swap_faction, used));
        }
        assign_mirrored_block_names(&mut ent.blocks, swap_faction, used);
        rewrite_entity_io_refs(ent, tn_rename);
    }
}
