use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use omni_map::{Block, translate_block_with_texture_lock};

use crate::anchor::{finite_vec3, resolve_position, resolve_target_bounds};
use crate::command::{FaceSelector, PositionSpec};
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::targets::{
    ensure_name_unique, find_single_block_index, find_single_entity_index, parse_cardinal_dir,
    push_unique_id, resolve_mutable_targets, validate_optional_finite, validate_optional_nonzero,
};

fn validate_prop_edits(
    command: &'static str,
    properties: &BTreeMap<String, String>,
    remove: &[String],
    expected: &'static str,
) -> Result<(), CommandError> {
    if properties.is_empty() && remove.is_empty() {
        return Err(CommandError::InvalidArgument {
            command,
            message: "provide at least one property to set or remove".to_string(),
            expected,
        });
    }
    if properties.keys().any(|k| k.trim().is_empty()) {
        return Err(CommandError::InvalidArgument {
            command,
            message: "property keys cannot be empty".to_string(),
            expected,
        });
    }
    Ok(())
}

fn apply_prop_edits(
    props: &mut BTreeMap<String, String>,
    properties: &BTreeMap<String, String>,
    remove: &[String],
) {
    for (k, v) in properties {
        props.insert(k.clone(), v.clone());
    }
    for k in remove {
        props.remove(k);
    }
}

/// `worldspawn` is the name the engine and Hammer use for the same thing.
fn is_world(target: &str) -> bool {
    matches!(target, "world" | "worldspawn")
}

pub(crate) fn exec_set(
    ctx: &mut ExecContext<'_>,
    target: &str,
    properties: &BTreeMap<String, String>,
    remove: &[String],
) -> Result<(), CommandError> {
    validate_prop_edits(
        "set",
        properties,
        remove,
        r#"{"cmd": "set", "target": "e-xxxxx", "properties": {"_light": "255 240 200 300"}}"#,
    )?;

    if is_world(target) {
        apply_prop_edits(&mut ctx.map.world_properties, properties, remove);
        ctx.outcome.modified_ids.push("world".to_string());
        return Ok(());
    }

    let idx = find_single_entity_index(ctx.map, target)?;
    let entity = &mut ctx.map.entities[idx];
    apply_prop_edits(&mut entity.properties, properties, remove);
    ctx.outcome.modified_ids.push(entity.id.clone());
    Ok(())
}

pub(crate) fn exec_batch_set(
    ctx: &mut ExecContext<'_>,
    targets: &[String],
    properties: &BTreeMap<String, String>,
    remove: &[String],
) -> Result<(), CommandError> {
    const EXP: &str =
        r#"{"cmd": "batch_set", "targets": ["e-aaaaa", "world"], "properties": {"key": "val"}}"#;
    if targets.is_empty() {
        return Err(CommandError::InvalidArgument {
            command: "batch_set",
            message: "targets must be non-empty".to_string(),
            expected: EXP,
        });
    }
    validate_prop_edits("batch_set", properties, remove, EXP)?;

    // Resolve every target upfront so a missing/ambiguous target leaves the map untouched.
    let mut resolved = Vec::with_capacity(targets.len());
    let mut seen_world = false;
    let mut seen_entities = BTreeSet::new();
    for raw_target in targets {
        if is_world(raw_target) {
            if !seen_world {
                seen_world = true;
                resolved.push(None);
            }
        } else {
            let idx = find_single_entity_index(ctx.map, raw_target)?;
            if seen_entities.insert(idx) {
                resolved.push(Some(idx));
            }
        }
    }

    for target in resolved {
        let (props, id) = match target {
            None => (&mut ctx.map.world_properties, "world".to_string()),
            Some(idx) => {
                let entity = &mut ctx.map.entities[idx];
                (&mut entity.properties, entity.id.clone())
            }
        };
        apply_prop_edits(props, properties, remove);
        push_unique_id(&mut ctx.outcome.modified_ids, id);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_texture(
    ctx: &mut ExecContext<'_>,
    target: &str,
    material: &str,
    face_sel: Option<&FaceSelector>,
    u_offset: Option<f64>,
    v_offset: Option<f64>,
    u_scale: Option<f64>,
    v_scale: Option<f64>,
    rotation: Option<f64>,
) -> Result<(), CommandError> {
    let mat = material.trim();
    let has_uv_change = u_offset.is_some()
        || v_offset.is_some()
        || u_scale.is_some()
        || v_scale.is_some()
        || rotation.is_some();
    if mat.is_empty() && !has_uv_change {
        return Err(CommandError::InvalidArgument {
            command: "texture",
            message: "material must be non-empty".to_string(),
            expected: r#"{"cmd": "texture", "target": "room1.floor", "material": "CONCRETE/CONCRETEFLOOR001A"}"#,
        });
    }
    validate_optional_finite(u_offset, "u_offset")?;
    validate_optional_finite(v_offset, "v_offset")?;
    validate_optional_finite(rotation, "rotation")?;
    validate_optional_nonzero(u_scale, "u_scale")?;
    validate_optional_nonzero(v_scale, "v_scale")?;
    let cardinal_dir = match face_sel {
        Some(FaceSelector::Cardinal(name)) => Some(parse_cardinal_dir(name)?),
        _ => None,
    };

    let targets = resolve_mutable_targets(ctx.map, target)?;
    let mut touched_any = false;

    for bidx in targets.block_indices {
        apply_texture_to_block(
            &mut ctx.map.blocks[bidx],
            mat,
            face_sel,
            cardinal_dir,
            u_offset,
            v_offset,
            u_scale,
            v_scale,
            rotation,
        )?;
        ctx.outcome
            .modified_ids
            .push(ctx.map.blocks[bidx].id.clone());
        touched_any = true;
    }

    for eidx in targets.entity_indices {
        if ctx.map.entities[eidx].blocks.is_empty() {
            continue;
        }
        for block in &mut ctx.map.entities[eidx].blocks {
            apply_texture_to_block(
                block,
                mat,
                face_sel,
                cardinal_dir,
                u_offset,
                v_offset,
                u_scale,
                v_scale,
                rotation,
            )?;
        }
        ctx.outcome
            .modified_ids
            .push(ctx.map.entities[eidx].id.clone());
        touched_any = true;
    }

    for (eidx, bidx) in targets.entity_blocks {
        apply_texture_to_block(
            &mut ctx.map.entities[eidx].blocks[bidx],
            mat,
            face_sel,
            cardinal_dir,
            u_offset,
            v_offset,
            u_scale,
            v_scale,
            rotation,
        )?;
        push_unique_id(
            &mut ctx.outcome.modified_ids,
            ctx.map.entities[eidx].id.clone(),
        );
        touched_any = true;
    }

    if !touched_any {
        return Err(CommandError::InvalidArgument {
            command: "texture",
            message: format!("target `{target}` has no brush faces to texture"),
            expected: r#"{"cmd": "texture", "target": "b-xxxxx", "material": "DEV/DEV_MEASUREWALL01A"}"#,
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_texture_to_block(
    block: &mut Block,
    mat: &str,
    face_sel: Option<&FaceSelector>,
    cardinal_dir: Option<DVec3>,
    u_offset: Option<f64>,
    v_offset: Option<f64>,
    u_scale: Option<f64>,
    v_scale: Option<f64>,
    rotation: Option<f64>,
) -> Result<(), CommandError> {
    let mut matched = 0usize;
    for (idx, face) in block.faces.iter_mut().enumerate() {
        let applies = match face_sel {
            None => true,
            Some(FaceSelector::Index(want)) => idx == *want,
            Some(FaceSelector::Cardinal(_)) => {
                face.plane.normal.dot(cardinal_dir.expect("validated")) > 0.7
            }
        };
        if applies {
            if !mat.trim().is_empty() {
                face.material = mat.to_string();
            }
            if let Some(v) = rotation {
                face.set_texture_rotation(v);
            }
            if let Some(v) = u_offset {
                face.u_axis.offset = v;
            }
            if let Some(v) = v_offset {
                face.v_axis.offset = v;
            }
            if let Some(v) = u_scale {
                face.u_axis.scale = v;
            }
            if let Some(v) = v_scale {
                face.v_axis.scale = v;
            }
            matched += 1;
        }
    }
    if matched == 0 {
        return Err(CommandError::InvalidArgument {
            command: "texture",
            message: format!(
                "face selector did not match any face on block `{}` (has {} faces)",
                block.id,
                block.faces.len()
            ),
            expected: r#"{"cmd": "texture", "target": "b-xxxxx", "material": "...", "face": 0 | "top"}"#,
        });
    }
    Ok(())
}

pub(crate) fn exec_move(
    ctx: &mut ExecContext<'_>,
    target: &str,
    delta: Option<[f64; 3]>,
    to: Option<&PositionSpec>,
    texture_lock: bool,
) -> Result<(), CommandError> {
    let translation = match (delta, to) {
        (Some(d), None) => finite_vec3(d, "move")?,
        (None, Some(dest_spec)) => {
            let dest = resolve_position(ctx.map, dest_spec)?;
            let current_bounds = resolve_target_bounds(ctx.map, target)?;
            dest - current_bounds.center()
        }
        _ => {
            return Err(CommandError::InvalidArgument {
                command: "move",
                message: "specify exactly one of `delta` or `to`".to_string(),
                expected: r#"{"cmd": "move", "target": "room1", "delta": [64, 0, 0]}"#,
            });
        }
    };

    let targets = resolve_mutable_targets(ctx.map, target)?;
    for bidx in targets.block_indices {
        let block = &mut ctx.map.blocks[bidx];
        if texture_lock {
            translate_block_with_texture_lock(block, translation, true)?;
        } else {
            block.translate(translation);
        }
        block.validate()?;
        ctx.outcome.modified_ids.push(block.id.clone());
    }
    for eidx in targets.entity_indices {
        let entity = &mut ctx.map.entities[eidx];
        if texture_lock {
            let mut locked_blocks = std::mem::take(&mut entity.blocks);
            entity.translate(translation);
            for b in &mut locked_blocks {
                translate_block_with_texture_lock(b, translation, true)?;
                b.validate()?;
            }
            entity.blocks = locked_blocks;
        } else {
            entity.translate(translation);
            for b in &entity.blocks {
                b.validate()?;
            }
        }
        ctx.outcome.modified_ids.push(entity.id.clone());
    }
    for (eidx, bidx) in targets.entity_blocks {
        let block = &mut ctx.map.entities[eidx].blocks[bidx];
        if texture_lock {
            translate_block_with_texture_lock(block, translation, true)?;
        } else {
            block.translate(translation);
        }
        block.validate()?;
        push_unique_id(
            &mut ctx.outcome.modified_ids,
            ctx.map.entities[eidx].id.clone(),
        );
    }
    Ok(())
}

pub(crate) fn exec_rename(
    ctx: &mut ExecContext<'_>,
    target: &str,
    new_name: &str,
) -> Result<(), CommandError> {
    let trimmed = new_name.trim();
    if trimmed.is_empty() {
        return Err(CommandError::InvalidArgument {
            command: "rename",
            message: "new_name must be non-empty".to_string(),
            expected: r#"{"cmd": "rename", "target": "b-xxxxx", "new_name": "pillar_1"}"#,
        });
    }

    match find_single_block_index(ctx.map, target) {
        Ok(bidx) => {
            let id = ctx.map.blocks[bidx].id.clone();
            ensure_name_unique(ctx.map, trimmed, Some(&id))?;
            ctx.map.blocks[bidx].name = Some(trimmed.to_string());
            ctx.outcome.modified_ids.push(id);
            return Ok(());
        }
        Err(err @ CommandError::AmbiguousTarget { .. }) => return Err(err),
        Err(_) => {}
    }

    let eidx = find_single_entity_index(ctx.map, target)?;
    let id = ctx.map.entities[eidx].id.clone();
    ensure_name_unique(ctx.map, trimmed, Some(&id))?;
    ctx.map.entities[eidx].name = Some(trimmed.to_string());
    ctx.outcome.modified_ids.push(id);
    Ok(())
}

pub(crate) fn exec_delete(ctx: &mut ExecContext<'_>, target: &str) -> Result<(), CommandError> {
    let targets = resolve_mutable_targets(ctx.map, target)?;
    let mut b_indices = targets.block_indices;
    b_indices.sort_unstable_by(|a, b| b.cmp(a));
    for idx in b_indices {
        let removed = ctx.map.blocks.remove(idx);
        ctx.outcome.deleted_ids.push(removed.id);
    }

    let mut e_indices = targets.entity_indices;
    e_indices.sort_unstable_by(|a, b| b.cmp(a));
    let deleted_entities: std::collections::BTreeSet<usize> = e_indices.iter().copied().collect();

    let mut eb_indices = targets.entity_blocks;
    eb_indices.retain(|(eidx, _)| !deleted_entities.contains(eidx));
    eb_indices.sort_unstable_by(|a, b| b.cmp(a));
    let mut touched_entities = std::collections::BTreeSet::new();
    for (eidx, bidx) in eb_indices {
        let removed = ctx.map.entities[eidx].blocks.remove(bidx);
        ctx.outcome.deleted_ids.push(removed.id);
        touched_entities.insert(eidx);
    }

    let mut remove_entities = deleted_entities;
    for eidx in touched_entities {
        if ctx.map.entities[eidx].blocks.is_empty() {
            remove_entities.insert(eidx);
        } else {
            push_unique_id(
                &mut ctx.outcome.modified_ids,
                ctx.map.entities[eidx].id.clone(),
            );
        }
    }
    for idx in remove_entities.into_iter().rev() {
        let removed = ctx.map.entities.remove(idx);
        ctx.outcome.deleted_ids.push(removed.id);
    }
    Ok(())
}
