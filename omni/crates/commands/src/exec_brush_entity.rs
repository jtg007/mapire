use std::collections::{BTreeMap, BTreeSet};

use omni_map::{Block, Entity, block_has_displacement, find_brush_entity_preset};

use crate::anchor::entity_bounds;
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::targets::{
    ensure_name_unique, find_single_entity_index, format_origin, push_unique_id,
    resolve_mutable_targets,
};

pub(crate) fn exec_tie_to_entity(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    targets: &[String],
    classname: &str,
    name: Option<&str>,
    properties: &BTreeMap<String, String>,
    target_entity: Option<&str>,
) -> Result<(), CommandError> {
    if targets.is_empty() {
        return Err(CommandError::InvalidArgument {
            command: "tie_to_entity",
            message: "targets must be non-empty".to_string(),
            expected: r#"{"cmd": "tie_to_entity", "targets": ["b-xxxxx"], "classname": "func_detail"}"#,
        });
    }
    let cls = classname.trim();
    if target_entity.is_none() && cls.is_empty() {
        return Err(CommandError::InvalidArgument {
            command: "tie_to_entity",
            message: "classname must be non-empty".to_string(),
            expected: r#"{"cmd": "tie_to_entity", "targets": ["b-xxxxx"], "classname": "func_detail"}"#,
        });
    }
    for key in properties.keys() {
        if key.trim().is_empty() {
            return Err(CommandError::InvalidArgument {
                command: "tie_to_entity",
                message: "property keys cannot be empty".to_string(),
                expected: r#"{"properties": {"speed": "100"}}"#,
            });
        }
    }
    let clean_name = match name {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(CommandError::InvalidArgument {
                    command: "tie_to_entity",
                    message: "name cannot be blank".to_string(),
                    expected: "omit `name` or provide a non-empty string",
                });
            }
            Some(trimmed)
        }
        None => None,
    };

    let dest_entity_id = if let Some(tid) = target_entity {
        let idx = find_single_entity_index(ctx.map, tid)?;
        if ctx.map.entities[idx].blocks.is_empty() {
            return Err(CommandError::InvalidArgument {
                command: "tie_to_entity",
                message: format!(
                    "target_entity `{}` is a point entity without brush blocks",
                    ctx.map.entities[idx].id
                ),
                expected: "an existing brush entity ID or name",
            });
        }
        Some(ctx.map.entities[idx].id.clone())
    } else {
        None
    };

    let mut world_indices = BTreeSet::new();
    let mut source_entities = BTreeSet::new();
    let mut entity_blocks = BTreeSet::new();
    for target in targets {
        let sel = resolve_mutable_targets(ctx.map, target)?;
        world_indices.extend(sel.block_indices);
        for eidx in sel.entity_indices {
            if ctx.map.entities[eidx].blocks.is_empty() {
                return Err(CommandError::InvalidArgument {
                    command: "tie_to_entity",
                    message: format!(
                        "cannot tie point entity `{}` (has no brush blocks)",
                        ctx.map.entities[eidx].id
                    ),
                    expected: "world blocks, named groups, or brush entities",
                });
            }
            if dest_entity_id.as_deref() != Some(ctx.map.entities[eidx].id.as_str()) {
                source_entities.insert(eidx);
            }
        }
        for (eidx, bidx) in sel.entity_blocks {
            if dest_entity_id.as_deref() != Some(ctx.map.entities[eidx].id.as_str()) {
                entity_blocks.insert((eidx, bidx));
            }
        }
    }
    entity_blocks.retain(|(eidx, _)| !source_entities.contains(eidx));

    // Reject displacements atomically before mutating anything.
    for &bidx in &world_indices {
        reject_displacement(&ctx.map.blocks[bidx])?;
    }
    for &eidx in &source_entities {
        for block in &ctx.map.entities[eidx].blocks {
            reject_displacement(block)?;
        }
    }
    for &(eidx, bidx) in &entity_blocks {
        reject_displacement(&ctx.map.entities[eidx].blocks[bidx])?;
    }

    if world_indices.is_empty() && source_entities.is_empty() && entity_blocks.is_empty() {
        return Err(CommandError::InvalidArgument {
            command: "tie_to_entity",
            message: "no movable brush blocks found in targets".to_string(),
            expected: "world block IDs, named groups, or brush entities",
        });
    }

    let mut moved_blocks: Vec<Block> = Vec::new();
    let mut partially_touched_entities = BTreeSet::new();

    for (eidx, bidx) in entity_blocks.into_iter().rev() {
        let block = ctx.map.entities[eidx].blocks.remove(bidx);
        moved_blocks.push(block);
        partially_touched_entities.insert(eidx);
    }

    let mut removed_entities = source_entities;
    for eidx in &removed_entities {
        let drained: Vec<Block> = std::mem::take(&mut ctx.map.entities[*eidx].blocks);
        moved_blocks.extend(drained);
    }
    for eidx in partially_touched_entities {
        if ctx.map.entities[eidx].blocks.is_empty() {
            removed_entities.insert(eidx);
        } else {
            push_unique_id(
                &mut ctx.outcome.modified_ids,
                ctx.map.entities[eidx].id.clone(),
            );
        }
    }

    for bidx in world_indices.into_iter().rev() {
        moved_blocks.push(ctx.map.blocks.remove(bidx));
    }

    for eidx in removed_entities.into_iter().rev() {
        let removed = ctx.map.entities.remove(eidx);
        ctx.outcome.deleted_ids.push(removed.id);
    }

    if let Some(dest_id) = dest_entity_id {
        let dest_idx = ctx
            .map
            .entities
            .iter()
            .position(|e| e.id == dest_id)
            .expect("destination entity preserved");
        if let Some(nm) = clean_name {
            ensure_name_unique(ctx.map, nm, Some(&dest_id))?;
            ctx.map.entities[dest_idx].name = Some(nm.to_string());
        }
        let ent = &mut ctx.map.entities[dest_idx];
        ent.blocks.extend(moved_blocks);
        for (k, v) in properties {
            insert_prop_ci(&mut ent.properties, k, v);
        }
        if let Some(preset) = find_brush_entity_preset(&ent.classname)
            && preset.needs_origin
            && !has_prop_ci(&ent.properties, "origin")
        {
            let bounds = entity_bounds(ent, &ent.id)?;
            ent.properties
                .insert("origin".to_string(), format_origin(bounds.center()));
        }
        push_unique_id(&mut ctx.outcome.modified_ids, dest_id);
        return Ok(());
    }

    if let Some(nm) = clean_name {
        ensure_name_unique(ctx.map, nm, None)?;
    }
    let id = ctx.next_id('e', cmd_bytes, 0);
    let mut entity = Entity::brush(id.clone(), cls, moved_blocks);
    entity.name = clean_name.map(str::to_string);
    for (k, v) in properties {
        insert_prop_ci(&mut entity.properties, k, v);
    }
    if let Some(preset) = find_brush_entity_preset(cls) {
        for &(k, v) in preset.default_props {
            if !has_prop_ci(&entity.properties, k) {
                entity.properties.insert(k.to_string(), v.to_string());
            }
        }
        if preset.needs_origin && !has_prop_ci(&entity.properties, "origin") {
            let bounds = entity_bounds(&entity, &entity.id)?;
            entity
                .properties
                .insert("origin".to_string(), format_origin(bounds.center()));
        }
    }
    ctx.map.entities.push(entity);
    ctx.outcome.created_ids.push(id);
    Ok(())
}

pub(crate) fn exec_move_to_world(
    ctx: &mut ExecContext<'_>,
    targets: &[String],
) -> Result<(), CommandError> {
    if targets.is_empty() {
        return Err(CommandError::InvalidArgument {
            command: "move_to_world",
            message: "targets must be non-empty".to_string(),
            expected: r#"{"cmd": "move_to_world", "targets": ["e-xxxxx"]}"#,
        });
    }

    let mut entity_indices = BTreeSet::new();
    let mut entity_blocks = BTreeSet::new();
    for target in targets {
        let sel = resolve_mutable_targets(ctx.map, target)?;
        for eidx in sel.entity_indices {
            if ctx.map.entities[eidx].blocks.is_empty() {
                return Err(CommandError::InvalidArgument {
                    command: "move_to_world",
                    message: format!(
                        "cannot move point entity `{}` to world (has no brush blocks)",
                        ctx.map.entities[eidx].id
                    ),
                    expected: "brush entity IDs, names, or child block IDs",
                });
            }
            entity_indices.insert(eidx);
        }
        entity_blocks.extend(sel.entity_blocks);
    }
    entity_blocks.retain(|(eidx, _)| !entity_indices.contains(eidx));

    if entity_indices.is_empty() && entity_blocks.is_empty() {
        return Err(CommandError::InvalidArgument {
            command: "move_to_world",
            message: "no brush entities or child blocks found in targets".to_string(),
            expected: "brush entity IDs, names, or child block IDs",
        });
    }

    let mut released_blocks = Vec::new();
    let mut partially_touched_entities = BTreeSet::new();
    for (eidx, bidx) in entity_blocks.into_iter().rev() {
        released_blocks.push(ctx.map.entities[eidx].blocks.remove(bidx));
        partially_touched_entities.insert(eidx);
    }

    let mut removed_entities = entity_indices;
    for eidx in &removed_entities {
        let drained: Vec<Block> = std::mem::take(&mut ctx.map.entities[*eidx].blocks);
        released_blocks.extend(drained);
    }
    for eidx in partially_touched_entities {
        if ctx.map.entities[eidx].blocks.is_empty() {
            removed_entities.insert(eidx);
        } else {
            push_unique_id(
                &mut ctx.outcome.modified_ids,
                ctx.map.entities[eidx].id.clone(),
            );
        }
    }

    // Remove emptied entities before checking released block names for collisions.
    for eidx in removed_entities.into_iter().rev() {
        let removed = ctx.map.entities.remove(eidx);
        ctx.outcome.deleted_ids.push(removed.id);
    }

    for mut block in released_blocks {
        if let Some(ref nm) = block.name
            && ensure_name_unique(ctx.map, nm, None).is_err()
        {
            block.name = None;
        }
        ctx.outcome.modified_ids.push(block.id.clone());
        ctx.map.blocks.push(block);
    }
    Ok(())
}

fn reject_displacement(block: &Block) -> Result<(), CommandError> {
    if block_has_displacement(block) {
        return Err(CommandError::InvalidArgument {
            command: "tie_to_entity",
            message: format!(
                "block `{}` contains a displacement face; displacements must remain in worldspawn",
                block.id
            ),
            expected: "solid brush blocks without displacements",
        });
    }
    Ok(())
}

fn has_prop_ci(props: &BTreeMap<String, String>, key: &str) -> bool {
    props.keys().any(|k| k.eq_ignore_ascii_case(key))
}

fn insert_prop_ci(props: &mut BTreeMap<String, String>, key: &str, value: &str) {
    let target_key = props
        .keys()
        .find(|k| k.eq_ignore_ascii_case(key))
        .cloned()
        .unwrap_or_else(|| key.to_string());
    props.retain(|k, _| k == &target_key || !k.eq_ignore_ascii_case(key));
    props.insert(target_key, value.to_string());
}
