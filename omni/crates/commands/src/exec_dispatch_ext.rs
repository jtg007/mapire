//! Extracted primitive creation executors (`room`, `block`, `object`) kept outside `exec.rs`
//! so `exec.rs` stays well below the 600-line ceiling.

use std::collections::BTreeMap;

use glam::DVec3;
use omni_map::{Block, Entity, IoConnection};

use crate::anchor::{finite_vec3, resolve_position};
use crate::command::{BlockSpec, DEFAULT_FLOOR_MATERIAL, DEFAULT_WALL_MATERIAL, PositionSpec};
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::targets::{
    build_block_from_spec, ensure_name_unique, find_single_block_index, format_origin,
    non_empty_or, validate_optional_name,
};

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_room(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    name: Option<&str>,
    origin_spec: &PositionSpec,
    size_arr: [f64; 3],
    t: f64,
    wall_mat: Option<&str>,
    floor_mat: Option<&str>,
    ceiling_mat: Option<&str>,
) -> Result<(), CommandError> {
    let origin = resolve_position(ctx.map, origin_spec)?;
    let size = finite_vec3(size_arr, "room")?;
    if size.x <= 0.0 || size.y <= 0.0 || size.z <= 0.0 {
        return Err(CommandError::InvalidArgument {
            command: "room",
            message: "interior size must be strictly positive on all axes".to_string(),
            expected: r#"{"cmd": "room", "name": "room1", "origin": [0, 0, 0], "size": [384, 256, 160], "wall_thickness": 16}"#,
        });
    }
    if !t.is_finite() || t <= 0.0 {
        return Err(CommandError::InvalidArgument {
            command: "room",
            message: "wall_thickness must be finite and > 0".to_string(),
            expected: r#"{"cmd": "room", "origin": [0, 0, 0], "size": [384, 256, 160], "wall_thickness": 16}"#,
        });
    }

    let prefix = match name {
        Some(n) => {
            let trimmed = n.trim();
            if trimmed.is_empty() {
                return Err(CommandError::InvalidArgument {
                    command: "room",
                    message: "room name cannot be blank".to_string(),
                    expected: r#"{"cmd": "room", "name": "room1", ...}"#,
                });
            }
            Some(trimmed)
        }
        None => None,
    };

    let wall_m = non_empty_or(wall_mat, DEFAULT_WALL_MATERIAL);
    let floor_m = non_empty_or(floor_mat, DEFAULT_FLOOR_MATERIAL);
    let ceil_m = non_empty_or(ceiling_mat, DEFAULT_FLOOR_MATERIAL);

    let (ox, oy, oz) = (origin.x, origin.y, origin.z);
    let (w, d, h) = (size.x, size.y, size.z);
    let parts = [
        (
            "floor",
            DVec3::new(ox - t, oy - t, oz - t),
            DVec3::new(ox + w + t, oy + d + t, oz),
            floor_m,
        ),
        (
            "ceiling",
            DVec3::new(ox - t, oy - t, oz + h),
            DVec3::new(ox + w + t, oy + d + t, oz + h + t),
            ceil_m,
        ),
        (
            "west",
            DVec3::new(ox - t, oy, oz),
            DVec3::new(ox, oy + d, oz + h),
            wall_m,
        ),
        (
            "east",
            DVec3::new(ox + w, oy, oz),
            DVec3::new(ox + w + t, oy + d, oz + h),
            wall_m,
        ),
        (
            "south",
            DVec3::new(ox - t, oy - t, oz),
            DVec3::new(ox + w + t, oy, oz + h),
            wall_m,
        ),
        (
            "north",
            DVec3::new(ox - t, oy + d, oz),
            DVec3::new(ox + w + t, oy + d + t, oz + h),
            wall_m,
        ),
    ];

    let mut created = Vec::with_capacity(6);
    for (idx, (suffix, min, max, mat)) in parts.into_iter().enumerate() {
        let block_name = prefix.map(|p| format!("{p}.{suffix}"));
        if let Some(ref bn) = block_name {
            ensure_name_unique(ctx.map, bn, None)?;
        }
        let id = ctx.next_id('b', cmd_bytes, idx as u32);
        let mut block = Block::from_aabb(id, min, max, mat)?;
        block.name = block_name;
        block.validate()?;
        created.push(block);
    }

    for block in created {
        ctx.outcome.created_ids.push(block.id.clone());
        ctx.map.blocks.push(block);
    }
    Ok(())
}

pub(crate) fn exec_block(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    name: Option<&str>,
    shape: &BlockSpec,
) -> Result<(), CommandError> {
    let clean_name = validate_optional_name(ctx.map, name, "block")?;
    let id = ctx.next_id('b', cmd_bytes, 0);
    let mut block = build_block_from_spec(ctx.map, id.clone(), shape)?;
    block.name = clean_name;
    block.validate()?;
    ctx.map.blocks.push(block);
    ctx.outcome.created_ids.push(id);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_object(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    name: Option<&str>,
    classname: &str,
    origin_spec: Option<&PositionSpec>,
    properties: &BTreeMap<String, String>,
    block_specs: &[BlockSpec],
    block_ids: &[String],
    connections: &[IoConnection],
) -> Result<(), CommandError> {
    let cls = classname.trim();
    if cls.is_empty() {
        return Err(CommandError::InvalidArgument {
            command: "object",
            message: "classname must be non-empty".to_string(),
            expected: r#"{"cmd": "object", "classname": "light", "origin": [192, 128, 128]}"#,
        });
    }
    let clean_name = validate_optional_name(ctx.map, name, "object")?;

    let mut entity_blocks = Vec::new();
    for (idx, spec) in block_specs.iter().enumerate() {
        let bid = ctx.next_id('b', cmd_bytes, idx as u32 + 1);
        let b = build_block_from_spec(ctx.map, bid, spec)?;
        b.validate()?;
        entity_blocks.push(b);
    }

    let mut to_remove_ids = Vec::new();
    for target in block_ids {
        let matched = find_single_block_index(ctx.map, target)?;
        to_remove_ids.push(ctx.map.blocks[matched].id.clone());
    }
    for bid in &to_remove_ids {
        if let Some(pos) = ctx.map.blocks.iter().position(|b| &b.id == bid) {
            entity_blocks.push(ctx.map.blocks.remove(pos));
        }
    }

    let id = ctx.next_id('e', cmd_bytes, 0);
    let mut entity = if entity_blocks.is_empty() {
        Entity::point(id.clone(), cls)
    } else {
        Entity::brush(id.clone(), cls, entity_blocks)
    };
    entity.name = clean_name;
    for (k, v) in properties {
        if k.trim().is_empty() {
            return Err(CommandError::InvalidArgument {
                command: "object",
                message: "property keys cannot be empty".to_string(),
                expected: r#"{"cmd": "object", "classname": "light", "properties": {"_light": "255 255 255 200"}}"#,
            });
        }
        entity.properties.insert(k.clone(), v.clone());
    }
    if let Some(spec) = origin_spec {
        let pos = resolve_position(ctx.map, spec)?;
        entity
            .properties
            .insert("origin".to_string(), format_origin(pos));
    }
    for conn in connections {
        if conn.output.trim().is_empty()
            || conn.target.trim().is_empty()
            || conn.input.trim().is_empty()
            || !conn.delay.is_finite()
        {
            return Err(CommandError::InvalidArgument {
                command: "object",
                message: "connection output, target, and input must be non-empty and delay finite"
                    .to_string(),
                expected: r#"{"output":"OnDisable","target":"res_prop","input":"InputDisable","parameter":"","delay":0,"refire_count":-1}"#,
            });
        }
    }
    entity.connections = connections.to_vec();

    ctx.map.entities.push(entity);
    ctx.outcome.created_ids.push(id);
    Ok(())
}
