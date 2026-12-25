use omni_map::{Entity, extrude_polygon_2d, find_brush_entity_preset};

use crate::anchor::entity_bounds;
use crate::command::DEFAULT_WALL_MATERIAL;
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_arch::validate_prefix;
use crate::targets::{ensure_name_unique, format_origin, non_empty_or};

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_polygon_block(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    name: Option<&str>,
    points_xy: &[[f64; 2]],
    z_min: f64,
    z_max: f64,
    material: Option<&str>,
    tie_classname: Option<&str>,
) -> Result<(), CommandError> {
    let clean_name = validate_prefix(name, "polygon_block")?;
    let mat = non_empty_or(material, DEFAULT_WALL_MATERIAL);
    let mut blocks = extrude_polygon_2d(points_xy, z_min, z_max, mat)?;
    let tie_cls = tie_classname.map(str::trim).filter(|s| !s.is_empty());

    if let Some(cls) = tie_cls {
        if let Some(nm) = clean_name {
            ensure_name_unique(ctx.map, nm, None)?;
        }
        let multi = blocks.len() > 1;
        for (idx, block) in blocks.iter_mut().enumerate() {
            block.id = ctx.next_id('b', cmd_bytes, idx as u32 + 1);
            block.name = clean_name
                .filter(|_| multi)
                .map(|p| format!("{p}_part_{:02}", idx + 1));
        }
        let eid = ctx.next_id('e', cmd_bytes, 0);
        let mut entity = Entity::brush(eid.clone(), cls, blocks);
        entity.name = clean_name.map(str::to_string);
        apply_preset_defaults(&mut entity)?;
        ctx.map.entities.push(entity);
        ctx.outcome.created_ids.push(eid);
        return Ok(());
    }

    let multi = blocks.len() > 1;
    for (idx, block) in blocks.iter_mut().enumerate() {
        let block_name = clean_name.map(|p| {
            if multi {
                format!("{p}_part_{:02}", idx + 1)
            } else {
                p.to_string()
            }
        });
        if let Some(ref bn) = block_name {
            ensure_name_unique(ctx.map, bn, None)?;
        }
        block.name = block_name;
        block.id = ctx.next_id('b', cmd_bytes, idx as u32);
    }

    for block in blocks {
        ctx.outcome.created_ids.push(block.id.clone());
        ctx.map.blocks.push(block);
    }
    Ok(())
}

pub(crate) fn apply_preset_defaults(entity: &mut Entity) -> Result<(), CommandError> {
    if let Some(preset) = find_brush_entity_preset(&entity.classname) {
        for &(k, v) in preset.default_props {
            if !entity
                .properties
                .keys()
                .any(|ek| ek.eq_ignore_ascii_case(k))
            {
                entity.properties.insert(k.to_string(), v.to_string());
            }
        }
        if preset.needs_origin
            && !entity
                .properties
                .keys()
                .any(|ek| ek.eq_ignore_ascii_case("origin"))
            && !entity.blocks.is_empty()
        {
            let bounds = entity_bounds(entity, &entity.id)?;
            entity
                .properties
                .insert("origin".to_string(), format_origin(bounds.center()));
        }
    }
    Ok(())
}
