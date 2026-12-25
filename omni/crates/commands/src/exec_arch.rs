use omni_map::{ArchShapeSpec, Block, Entity, generate_arch_shape};

use crate::anchor::resolve_position;
use crate::command::{ArchShapeParams, DEFAULT_WALL_MATERIAL, PositionSpec};
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::targets::{ensure_name_unique, non_empty_or};

const SEAL_SUFFIXES: [&str; 4] = ["_seal_bottom", "_seal_top", "_seal_left", "_seal_right"];

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_arch_shape(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    name: Option<&str>,
    origin_spec: &PositionSpec,
    shape: &ArchShapeParams,
    yaw_deg: f64,
    material: Option<&str>,
    tie_to_detail: bool,
) -> Result<(), CommandError> {
    if !yaw_deg.is_finite() {
        return Err(CommandError::InvalidArgument {
            command: "arch_shape",
            message: "yaw_deg must be a finite number".to_string(),
            expected: r#"{"cmd": "arch_shape", "origin": [0, 0, 0], "shape": "arch", "yaw_deg": 0, ...}"#,
        });
    }
    let clean_name = validate_prefix(name, "arch_shape")?;
    let origin = resolve_position(ctx.map, origin_spec)?;
    let wall_mat = non_empty_or(material, DEFAULT_WALL_MATERIAL);

    let (default_prefix, spec) = match shape {
        ArchShapeParams::Arch {
            width_hu,
            depth_hu,
            wall_height_hu,
            arch_rise_hu,
            thickness_hu,
            segments,
        } => (
            "arch",
            ArchShapeSpec::Arch {
                origin,
                width_hu: *width_hu,
                depth_hu: *depth_hu,
                wall_height_hu: *wall_height_hu,
                arch_rise_hu: *arch_rise_hu,
                thickness_hu: *thickness_hu,
                segments: *segments,
                yaw_deg,
                material: wall_mat.to_string(),
            },
        ),
        ArchShapeParams::Tunnel {
            clear_width_hu,
            length_hu,
            wall_height_hu,
            arch_rise_hu,
            thickness_hu,
            segments,
            liner_material,
            seal_collar,
        } => (
            "tunnel",
            ArchShapeSpec::Tunnel {
                origin,
                clear_width_hu: *clear_width_hu,
                length_hu: *length_hu,
                wall_height_hu: *wall_height_hu,
                arch_rise_hu: *arch_rise_hu,
                thickness_hu: *thickness_hu,
                segments: *segments,
                yaw_deg,
                wall_material: wall_mat.to_string(),
                liner_material: non_empty_or(liner_material.as_deref(), wall_mat).to_string(),
                seal_collar: *seal_collar,
            },
        ),
        ArchShapeParams::Cylinder {
            radius_hu,
            height_hu,
            sides,
            hollow_thickness_hu,
        } => (
            "cylinder",
            ArchShapeSpec::Cylinder {
                origin,
                radius_hu: *radius_hu,
                height_hu: *height_hu,
                sides: *sides,
                hollow_thickness_hu: *hollow_thickness_hu,
                yaw_deg,
                material: wall_mat.to_string(),
            },
        ),
        ArchShapeParams::Wedge { size } => (
            "wedge",
            ArchShapeSpec::Wedge {
                origin,
                size: *size,
                yaw_deg,
                material: wall_mat.to_string(),
            },
        ),
        ArchShapeParams::Stairs {
            width_hu,
            length_hu,
            height_hu,
            step_count,
            auto_player_clip,
        } => (
            "stairs",
            ArchShapeSpec::Stairs {
                origin,
                width_hu: *width_hu,
                length_hu: *length_hu,
                height_hu: *height_hu,
                step_count: *step_count,
                yaw_deg,
                material: wall_mat.to_string(),
                auto_player_clip: *auto_player_clip,
            },
        ),
    };

    let prefix = clean_name.unwrap_or(default_prefix);
    let generated = generate_arch_shape(&spec, prefix)?;
    if tie_to_detail && let Some(nm) = clean_name {
        ensure_name_unique(ctx.map, nm, None)?;
    }

    let mut world_blocks: Vec<Block> = Vec::new();
    let mut detail_blocks: Vec<Block> = Vec::new();
    let mut sub_index = u32::from(tie_to_detail);
    for (part_name, mut block) in generated {
        let keep_in_world = !tie_to_detail || must_stay_worldspawn(shape, &part_name);
        if keep_in_world {
            if let Some(nm) = clean_name {
                let assigned = if part_name == nm && !tie_to_detail {
                    nm.to_string()
                } else {
                    part_name
                };
                ensure_name_unique(ctx.map, &assigned, None)?;
                block.name = Some(assigned);
            }
            block.id = ctx.next_id('b', cmd_bytes, sub_index);
            sub_index += 1;
            world_blocks.push(block);
        } else {
            block.name = clean_name.map(|nm| {
                if part_name == nm {
                    format!("{nm}_solid")
                } else {
                    part_name
                }
            });
            block.id = ctx.next_id('b', cmd_bytes, sub_index);
            sub_index += 1;
            detail_blocks.push(block);
        }
    }

    if tie_to_detail && !detail_blocks.is_empty() {
        let eid = ctx.next_id('e', cmd_bytes, 0);
        let mut entity = Entity::brush(eid.clone(), "func_detail", detail_blocks);
        entity.name = clean_name.map(str::to_string);
        ctx.map.entities.push(entity);
        ctx.outcome.created_ids.push(eid);
    }

    for block in world_blocks {
        ctx.outcome.created_ids.push(block.id.clone());
        ctx.map.blocks.push(block);
    }
    Ok(())
}

fn must_stay_worldspawn(shape: &ArchShapeParams, part_name: &str) -> bool {
    match shape {
        ArchShapeParams::Stairs {
            auto_player_clip: true,
            ..
        } => part_name.ends_with("_playerclip"),
        ArchShapeParams::Tunnel {
            seal_collar: true, ..
        } => SEAL_SUFFIXES.iter().any(|s| part_name.ends_with(s)),
        _ => false,
    }
}

pub(crate) fn validate_prefix<'a>(
    name: Option<&'a str>,
    command: &'static str,
) -> Result<Option<&'a str>, CommandError> {
    let Some(raw) = name else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CommandError::InvalidArgument {
            command,
            message: "name cannot be blank".to_string(),
            expected: "omit `name` or provide a non-empty string",
        });
    }
    Ok(Some(trimmed))
}
