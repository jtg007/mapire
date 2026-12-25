use glam::DVec3;
use omni_map::{Block, GeometryError, extrude_face_with_locks};

use crate::anchor::{finite_vec3, resolve_position, resolve_target_bounds};
use crate::command::{FaceSelector, PositionSpec};
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::targets::{
    ensure_name_unique, parse_cardinal_dir, push_unique_id, resolve_mutable_targets,
};

pub(crate) fn exec_rotate(
    ctx: &mut ExecContext<'_>,
    target: &str,
    pivot_spec: Option<&PositionSpec>,
    axis_opt: Option<[f64; 3]>,
    angle_deg: f64,
) -> Result<(), CommandError> {
    if !angle_deg.is_finite() {
        return Err(CommandError::InvalidArgument {
            command: "rotate",
            message: "angle_deg must be a finite number".to_string(),
            expected: r#"{"cmd": "rotate", "target": "b-xxxxx", "angle_deg": 90}"#,
        });
    }
    let axis = match axis_opt {
        Some(a) => finite_vec3(a, "rotate")?,
        None => DVec3::Z,
    };
    if axis.length() < 1e-7 {
        return Err(CommandError::InvalidArgument {
            command: "rotate",
            message: "rotation axis must be non-zero".to_string(),
            expected: r#"{"cmd": "rotate", "target": "b-xxxxx", "axis": [0, 0, 1], "angle_deg": 90}"#,
        });
    }
    let pivot = match pivot_spec {
        Some(spec) => resolve_position(ctx.map, spec)?,
        None => resolve_target_bounds(ctx.map, target)?.center(),
    };

    let targets = resolve_mutable_targets(ctx.map, target)?;
    for bidx in targets.block_indices {
        ctx.map.blocks[bidx].rotate_around(pivot, axis, angle_deg)?;
        ctx.outcome
            .modified_ids
            .push(ctx.map.blocks[bidx].id.clone());
    }

    for eidx in targets.entity_indices {
        ctx.map.entities[eidx].rotate_around_axis(pivot, axis, angle_deg)?;
        ctx.outcome
            .modified_ids
            .push(ctx.map.entities[eidx].id.clone());
    }
    for (eidx, bidx) in targets.entity_blocks {
        ctx.map.entities[eidx].blocks[bidx].rotate_around(pivot, axis, angle_deg)?;
        push_unique_id(
            &mut ctx.outcome.modified_ids,
            ctx.map.entities[eidx].id.clone(),
        );
    }
    Ok(())
}

pub(crate) fn exec_duplicate(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    target: &str,
    offset_arr: [f64; 3],
    new_name: Option<&str>,
) -> Result<(), CommandError> {
    let offset = finite_vec3(offset_arr, "duplicate")?;
    let clean_new_name = match new_name {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(CommandError::InvalidArgument {
                    command: "duplicate",
                    message: "new_name cannot be blank".to_string(),
                    expected: r#"{"cmd": "duplicate", "target": "room1", "offset": [512, 0, 0], "new_name": "room2"}"#,
                });
            }
            Some(trimmed)
        }
        None => None,
    };

    let targets = resolve_mutable_targets(ctx.map, target)?;
    if !targets.entity_blocks.is_empty() {
        return Err(CommandError::InvalidArgument {
            command: "duplicate",
            message: format!("target `{target}` is a child block inside a brush entity"),
            expected: "world block ID, entity ID, or room group prefix",
        });
    }
    let is_group = targets.block_indices.len() + targets.entity_indices.len() > 1;
    let group_prefix = format!("{target}.");

    let mut sub_index = 0u32;
    let mut new_blocks = Vec::with_capacity(targets.block_indices.len());
    for bidx in targets.block_indices {
        let mut cloned = ctx.map.blocks[bidx].clone();
        cloned.clear_vmf_ids();
        cloned.id = ctx.next_id('b', cmd_bytes, sub_index);
        sub_index += 1;
        cloned.name = derive_duplicate_name(
            cloned.name.as_deref(),
            clean_new_name,
            is_group,
            &group_prefix,
        );
        if let Some(ref nm) = cloned.name {
            ensure_name_unique(ctx.map, nm, None)?;
        }
        cloned.translate(offset);
        cloned.validate()?;
        new_blocks.push(cloned);
    }

    let mut new_entities = Vec::with_capacity(targets.entity_indices.len());
    for eidx in targets.entity_indices {
        let mut cloned = ctx.map.entities[eidx].clone();
        cloned.clear_vmf_ids();
        cloned.id = ctx.next_id('e', cmd_bytes, sub_index);
        sub_index += 1;
        cloned.name = derive_duplicate_name(
            cloned.name.as_deref(),
            clean_new_name,
            is_group,
            &group_prefix,
        );
        if let Some(ref nm) = cloned.name {
            ensure_name_unique(ctx.map, nm, None)?;
        }
        for b in &mut cloned.blocks {
            b.id = ctx.next_id('b', cmd_bytes, sub_index);
            sub_index += 1;
            b.name = None;
        }
        cloned.translate(offset);
        for b in &cloned.blocks {
            b.validate()?;
        }
        new_entities.push(cloned);
    }

    for block in new_blocks {
        ctx.outcome.created_ids.push(block.id.clone());
        ctx.map.blocks.push(block);
    }
    for entity in new_entities {
        ctx.outcome.created_ids.push(entity.id.clone());
        ctx.map.entities.push(entity);
    }
    Ok(())
}

fn derive_duplicate_name(
    orig_name: Option<&str>,
    new_name: Option<&str>,
    is_group: bool,
    group_prefix: &str,
) -> Option<String> {
    let prefix = new_name?;
    if is_group {
        if let Some(suffix) = orig_name.and_then(|n| n.strip_prefix(group_prefix)) {
            return Some(format!("{prefix}.{suffix}"));
        }
        None
    } else {
        Some(prefix.to_string())
    }
}

pub(crate) fn exec_extrude_face(
    ctx: &mut ExecContext<'_>,
    target: &str,
    face_sel: &FaceSelector,
    delta: f64,
    texture_lock: bool,
    scale_lock: bool,
) -> Result<(), CommandError> {
    if !delta.is_finite() {
        return Err(CommandError::InvalidArgument {
            command: "extrude_face",
            message: "delta must be finite".to_string(),
            expected: r#"{"cmd": "extrude_face", "target": "b-xxxxx", "face": "top", "delta": 32}"#,
        });
    }
    let cardinal_dir = match face_sel {
        FaceSelector::Cardinal(name) => Some(parse_cardinal_dir(name)?),
        FaceSelector::Index(_) => None,
    };

    let targets = resolve_mutable_targets(ctx.map, target)?;
    let mut touched = false;

    for bidx in targets.block_indices {
        extrude_block_faces(
            &mut ctx.map.blocks[bidx],
            face_sel,
            cardinal_dir,
            delta,
            texture_lock,
            scale_lock,
        )?;
        ctx.outcome
            .modified_ids
            .push(ctx.map.blocks[bidx].id.clone());
        touched = true;
    }
    for eidx in targets.entity_indices {
        if ctx.map.entities[eidx].blocks.is_empty() {
            continue;
        }
        for b in &mut ctx.map.entities[eidx].blocks {
            extrude_block_faces(b, face_sel, cardinal_dir, delta, texture_lock, scale_lock)?;
        }
        ctx.outcome
            .modified_ids
            .push(ctx.map.entities[eidx].id.clone());
        touched = true;
    }

    for (eidx, bidx) in targets.entity_blocks {
        extrude_block_faces(
            &mut ctx.map.entities[eidx].blocks[bidx],
            face_sel,
            cardinal_dir,
            delta,
            texture_lock,
            scale_lock,
        )?;
        push_unique_id(
            &mut ctx.outcome.modified_ids,
            ctx.map.entities[eidx].id.clone(),
        );
        touched = true;
    }

    if !touched {
        return Err(CommandError::InvalidArgument {
            command: "extrude_face",
            message: format!("target `{target}` has no brush faces to extrude"),
            expected: r#"{"cmd": "extrude_face", "target": "b-xxxxx", "face": "top", "delta": 32}"#,
        });
    }
    Ok(())
}

fn extrude_block_faces(
    block: &mut Block,
    face_sel: &FaceSelector,
    cardinal_dir: Option<DVec3>,
    delta: f64,
    texture_lock: bool,
    scale_lock: bool,
) -> Result<(), CommandError> {
    let indices = matching_face_indices(block, Some(face_sel), cardinal_dir);
    if indices.is_empty() {
        return Err(CommandError::InvalidArgument {
            command: "extrude_face",
            message: format!(
                "face selector matched no face on block `{}` (has {} faces)",
                block.id,
                block.faces.len()
            ),
            expected: r#"{"cmd": "extrude_face", "target": "b-xxxxx", "face": 0 | "top", "delta": 32}"#,
        });
    }
    for idx in indices {
        if texture_lock || scale_lock {
            extrude_face_with_locks(block, idx, delta, texture_lock, scale_lock)?;
        } else {
            block.extrude_face(idx, delta)?;
        }
    }
    Ok(())
}

pub(crate) fn exec_fit_texture(
    ctx: &mut ExecContext<'_>,
    target: &str,
    face_sel: Option<&FaceSelector>,
    tex_size: Option<[u32; 2]>,
) -> Result<(), CommandError> {
    let [tw, th] = tex_size.unwrap_or([256, 256]);
    if tw == 0 || th == 0 {
        return Err(CommandError::InvalidArgument {
            command: "fit_texture",
            message: "tex_size width and height must be > 0".to_string(),
            expected: r#"{"cmd": "fit_texture", "target": "b-xxxxx", "tex_size": [256, 256]}"#,
        });
    }
    let cardinal_dir = match face_sel {
        Some(FaceSelector::Cardinal(name)) => Some(parse_cardinal_dir(name)?),
        _ => None,
    };

    let targets = resolve_mutable_targets(ctx.map, target)?;
    let mut touched = false;

    for bidx in targets.block_indices {
        fit_block_faces(
            &mut ctx.map.blocks[bidx],
            face_sel,
            cardinal_dir,
            f64::from(tw),
            f64::from(th),
        )?;
        ctx.outcome
            .modified_ids
            .push(ctx.map.blocks[bidx].id.clone());
        touched = true;
    }
    for eidx in targets.entity_indices {
        if ctx.map.entities[eidx].blocks.is_empty() {
            continue;
        }
        for b in &mut ctx.map.entities[eidx].blocks {
            fit_block_faces(b, face_sel, cardinal_dir, f64::from(tw), f64::from(th))?;
        }
        ctx.outcome
            .modified_ids
            .push(ctx.map.entities[eidx].id.clone());
        touched = true;
    }

    for (eidx, bidx) in targets.entity_blocks {
        fit_block_faces(
            &mut ctx.map.entities[eidx].blocks[bidx],
            face_sel,
            cardinal_dir,
            f64::from(tw),
            f64::from(th),
        )?;
        push_unique_id(
            &mut ctx.outcome.modified_ids,
            ctx.map.entities[eidx].id.clone(),
        );
        touched = true;
    }

    if !touched {
        return Err(CommandError::InvalidArgument {
            command: "fit_texture",
            message: format!("target `{target}` has no brush faces to fit texture on"),
            expected: r#"{"cmd": "fit_texture", "target": "b-xxxxx"}"#,
        });
    }
    Ok(())
}

fn fit_block_faces(
    block: &mut Block,
    face_sel: Option<&FaceSelector>,
    cardinal_dir: Option<DVec3>,
    tex_w: f64,
    tex_h: f64,
) -> Result<(), CommandError> {
    let indices = matching_face_indices(block, face_sel, cardinal_dir);
    if indices.is_empty() {
        return Err(CommandError::InvalidArgument {
            command: "fit_texture",
            message: format!("face selector matched no face on block `{}`", block.id),
            expected: r#"{"cmd": "fit_texture", "target": "b-xxxxx", "face": 0 | "top"}"#,
        });
    }
    let rec = block.reconstruct()?;
    for idx in indices {
        if let Some(rf) = rec.faces.iter().find(|f| f.face_index == idx) {
            block.faces[idx].fit_texture(&rf.vertices, tex_w, tex_h);
        }
    }
    Ok(())
}

pub(crate) fn matching_face_indices(
    block: &Block,
    face_sel: Option<&FaceSelector>,
    cardinal_dir: Option<DVec3>,
) -> Vec<usize> {
    block
        .faces
        .iter()
        .enumerate()
        .filter_map(|(idx, face)| {
            let matches = match face_sel {
                None => true,
                Some(FaceSelector::Index(want)) => idx == *want,
                Some(FaceSelector::Cardinal(_)) => {
                    face.plane.normal.dot(cardinal_dir.expect("validated")) > 0.7
                }
            };
            matches.then_some(idx)
        })
        .collect()
}

pub(crate) fn exec_deform_block(
    ctx: &mut ExecContext<'_>,
    target: &str,
    moves_raw: &[([f64; 3], [f64; 3])],
) -> Result<(), CommandError> {
    if moves_raw.is_empty() {
        return Err(CommandError::InvalidArgument {
            command: "deform_block",
            message: "moves list must be non-empty".to_owned(),
            expected: r#"{"cmd": "deform_block", "target": "b-xxxxx", "moves": [[[0,0,64],[0,0,32]]]}"#,
        });
    }
    let mut moves = Vec::with_capacity(moves_raw.len());
    for &(from, to) in moves_raw {
        moves.push((
            finite_vec3(from, "deform_block")?,
            finite_vec3(to, "deform_block")?,
        ));
    }
    let targets = resolve_mutable_targets(ctx.map, target)?;
    let mut touched = false;
    for bidx in targets.block_indices {
        ctx.map.blocks[bidx].deform_vertices(&moves)?;
        ctx.outcome
            .modified_ids
            .push(ctx.map.blocks[bidx].id.clone());
        touched = true;
    }
    for eidx in targets.entity_indices {
        let ent = &mut ctx.map.entities[eidx];
        if ent.blocks.is_empty() {
            continue;
        }
        if ent.blocks.len() == 1 {
            ent.blocks[0].deform_vertices(&moves)?;
        } else {
            let mut matched = false;
            for b in &mut ent.blocks {
                if block_matches_any_move(b, &moves)? {
                    b.deform_vertices(&moves)?;
                    matched = true;
                }
            }
            if !matched {
                return Err(GeometryError::DegenerateBounds.into());
            }
        }
        ctx.outcome.modified_ids.push(ent.id.clone());
        touched = true;
    }
    for (eidx, bidx) in targets.entity_blocks {
        ctx.map.entities[eidx].blocks[bidx].deform_vertices(&moves)?;
        push_unique_id(
            &mut ctx.outcome.modified_ids,
            ctx.map.entities[eidx].id.clone(),
        );
        touched = true;
    }
    if !touched {
        return Err(CommandError::InvalidArgument {
            command: "deform_block",
            message: format!("target `{target}` has no brush geometry to deform"),
            expected: r#"{"cmd": "deform_block", "target": "b-xxxxx", "moves": [[[0,0,64],[0,0,32]]]}"#,
        });
    }
    Ok(())
}

pub(crate) fn exec_flip(
    ctx: &mut ExecContext<'_>,
    target: &str,
    axis_arr: [f64; 3],
    pivot_spec: Option<&PositionSpec>,
) -> Result<(), CommandError> {
    let axis = finite_vec3(axis_arr, "flip")?;
    if axis.length() < 1e-7 {
        return Err(CommandError::InvalidArgument {
            command: "flip",
            message: "flip axis must be non-zero".to_owned(),
            expected: r#"{"cmd": "flip", "target": "b-xxxxx", "axis": [1, 0, 0]}"#,
        });
    }
    let unit = axis.normalize();
    let pivot = match pivot_spec {
        Some(spec) => resolve_position(ctx.map, spec)?,
        None => resolve_target_bounds(ctx.map, target)?.center(),
    };
    let targets = resolve_mutable_targets(ctx.map, target)?;
    for bidx in targets.block_indices {
        ctx.map.blocks[bidx].flip_around(pivot, unit)?;
        ctx.outcome
            .modified_ids
            .push(ctx.map.blocks[bidx].id.clone());
    }
    for eidx in targets.entity_indices {
        ctx.map.entities[eidx].flip_around(pivot, unit)?;
        ctx.outcome
            .modified_ids
            .push(ctx.map.entities[eidx].id.clone());
    }
    for (eidx, bidx) in targets.entity_blocks {
        ctx.map.entities[eidx].blocks[bidx].flip_around(pivot, unit)?;
        push_unique_id(
            &mut ctx.outcome.modified_ids,
            ctx.map.entities[eidx].id.clone(),
        );
    }
    Ok(())
}

fn block_matches_any_move(block: &Block, moves: &[(DVec3, DVec3)]) -> Result<bool, CommandError> {
    let (verts, _) = block.unique_vertices_and_edges()?;
    Ok(moves
        .iter()
        .any(|&(from, _)| verts.iter().any(|p| p.distance_squared(from) <= 1.0)))
}
