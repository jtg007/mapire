use std::collections::BTreeSet;

use glam::{DQuat, DVec3};
use omni_map::{
    Aabb, Block, Entity, InstanceFixupStyle, Map, sample_catmull_rom_frame, transform_subtree,
};

use crate::anchor::finite_vec3;
use crate::command::{ArrayCloneMode, Command};
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_array_names::{collect_used_names_lower, renumber_batch};
use crate::targets::resolve_mutable_targets;

const MAX_ARRAY_CLONES: usize = 512;
const ANGLE_EPS_DEG: f64 = 1e-9;

#[derive(Clone, Copy)]
enum CopyTransform {
    EulerAtPivot {
        pivot: DVec3,
        angles_deg: DVec3,
        translation: DVec3,
    },
    Translate(DVec3),
}

pub(crate) fn exec_paste_special(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    cmd: &Command,
) -> Result<(), CommandError> {
    let Command::PasteSpecial {
        targets,
        mode,
        auto_number_names,
    } = cmd
    else {
        unreachable!("dispatch guard")
    };
    if targets.is_empty() {
        return Err(invalid_paste(
            "targets must be non-empty",
            r#"{"cmd": "paste_special", "targets": ["e-xxxxx"], "mode": "linear", "count": 3, "offset": [128, 0, 0]}"#,
        ));
    }
    let (block_indices, entity_indices) = resolve_unique_targets(ctx.map, targets)?;
    let source_centroid = compute_source_centroid(ctx.map, &block_indices, &entity_indices)?;
    let transforms = build_copy_transforms(mode, source_centroid)?;

    let mut used_lower = collect_used_names_lower(ctx.map);
    let mut sub_index = 0u32;
    let mut created_blocks = Vec::with_capacity(block_indices.len() * transforms.len());
    let mut created_entities = Vec::with_capacity(entity_indices.len() * transforms.len());

    for (zero_idx, xform) in transforms.iter().copied().enumerate() {
        let mut copy_blocks = Vec::with_capacity(block_indices.len());
        for &bidx in &block_indices {
            let mut cloned = ctx.map.blocks[bidx].clone();
            cloned.clear_vmf_ids();
            cloned.id = ctx.next_id('b', cmd_bytes, sub_index);
            sub_index += 1;
            apply_block(&mut cloned, xform)?;
            copy_blocks.push(cloned);
        }
        let mut copy_entities = Vec::with_capacity(entity_indices.len());
        for &eidx in &entity_indices {
            let mut cloned = ctx.map.entities[eidx].clone();
            cloned.clear_vmf_ids();
            cloned.id = ctx.next_id('e', cmd_bytes, sub_index);
            sub_index += 1;
            for b in &mut cloned.blocks {
                b.id = ctx.next_id('b', cmd_bytes, sub_index);
                sub_index += 1;
            }
            apply_entity(&mut cloned, xform)?;
            copy_entities.push(cloned);
        }
        if *auto_number_names {
            renumber_batch(
                &mut copy_blocks,
                &mut copy_entities,
                zero_idx + 1,
                &mut used_lower,
            );
        }
        validate_batch(&copy_blocks, &copy_entities)?;
        created_blocks.extend(copy_blocks);
        created_entities.extend(copy_entities);
    }
    push_created(ctx, created_blocks, created_entities);
    Ok(())
}

pub(crate) fn exec_stamp_subtree(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    cmd: &Command,
) -> Result<(), CommandError> {
    let Command::StampSubtree {
        blocks,
        entities,
        origin,
        angles_deg,
        auto_number_names,
        fixup_prefix,
        fixup_style,
    } = cmd
    else {
        unreachable!("dispatch guard")
    };
    if blocks.is_empty() && entities.is_empty() {
        return Err(CommandError::InvalidArgument {
            command: "stamp_subtree",
            message: "subtree must contain at least one block or entity".to_string(),
            expected: r#"{"cmd": "stamp_subtree", "blocks": [...], "entities": [...], "origin": [0, 0, 0]}"#,
        });
    }
    let origin_v = finite_vec3(*origin, "stamp_subtree")?;
    let angles_v = finite_vec3(*angles_deg, "stamp_subtree")?;
    let style = fixup_style.unwrap_or(InstanceFixupStyle::Prefix);
    let (mut stamped_blocks, mut stamped_entities) = transform_subtree(
        blocks,
        entities,
        origin_v,
        angles_v,
        fixup_prefix.as_deref(),
        style,
    );
    if *auto_number_names {
        let mut used_lower = collect_used_names_lower(ctx.map);
        renumber_batch(
            &mut stamped_blocks,
            &mut stamped_entities,
            0,
            &mut used_lower,
        );
    }
    // The map stays the same until everything has its id, so one hash of it is enough.
    let map_hash = ctx.map_hash();
    let mut sub_index = 0u32;
    for block in &mut stamped_blocks {
        block.clear_vmf_ids();
        block.id = ctx.next_id_with_hash('b', &map_hash, cmd_bytes, sub_index);
        sub_index += 1;
    }
    for ent in &mut stamped_entities {
        ent.clear_vmf_ids();
        ent.id = ctx.next_id_with_hash('e', &map_hash, cmd_bytes, sub_index);
        sub_index += 1;
        for b in &mut ent.blocks {
            b.id = ctx.next_id_with_hash('b', &map_hash, cmd_bytes, sub_index);
            sub_index += 1;
        }
    }
    validate_batch(&stamped_blocks, &stamped_entities)?;
    push_created(ctx, stamped_blocks, stamped_entities);
    Ok(())
}

fn validate_batch(blocks: &[Block], entities: &[Entity]) -> Result<(), CommandError> {
    for b in blocks {
        b.validate()?;
    }
    for e in entities {
        for b in &e.blocks {
            b.validate()?;
        }
    }
    Ok(())
}

fn push_created(ctx: &mut ExecContext<'_>, blocks: Vec<Block>, entities: Vec<Entity>) {
    for block in blocks {
        ctx.outcome.created_ids.push(block.id.clone());
        ctx.map.blocks.push(block);
    }
    for entity in entities {
        ctx.outcome.created_ids.push(entity.id.clone());
        ctx.map.entities.push(entity);
    }
}

fn resolve_unique_targets(
    map: &Map,
    targets: &[String],
) -> Result<(Vec<usize>, Vec<usize>), CommandError> {
    let (mut seen_b, mut seen_e) = (BTreeSet::new(), BTreeSet::new());
    let (mut block_indices, mut entity_indices) = (Vec::new(), Vec::new());
    for target in targets {
        let sel = resolve_mutable_targets(map, target)?;
        if !sel.entity_blocks.is_empty() {
            return Err(invalid_paste(
                format!("target `{target}` is a child block inside a brush entity"),
                "world block ID, entity ID, or named group prefix",
            ));
        }
        block_indices.extend(sel.block_indices.into_iter().filter(|i| seen_b.insert(*i)));
        entity_indices.extend(sel.entity_indices.into_iter().filter(|i| seen_e.insert(*i)));
    }
    Ok((block_indices, entity_indices))
}

fn compute_source_centroid(
    map: &Map,
    block_indices: &[usize],
    entity_indices: &[usize],
) -> Result<DVec3, CommandError> {
    let mut acc: Option<Aabb> = None;
    let merge = |cur: Option<Aabb>, next: Aabb| {
        cur.map_or(next, |p| Aabb {
            min: p.min.min(next.min),
            max: p.max.max(next.max),
        })
    };
    for &bidx in block_indices {
        acc = Some(merge(acc, map.blocks[bidx].bounds()?));
    }
    for &eidx in entity_indices {
        let ent = &map.entities[eidx];
        for b in &ent.blocks {
            acc = Some(merge(acc, b.bounds()?));
        }
        if ent.blocks.is_empty()
            && let Some(origin) = ent.origin()
        {
            acc = Some(merge(acc, Aabb::new(origin, origin)?));
        }
    }
    Ok(acc.map_or(DVec3::ZERO, |b| b.center()))
}

fn build_copy_transforms(
    mode: &ArrayCloneMode,
    centroid: DVec3,
) -> Result<Vec<CopyTransform>, CommandError> {
    match mode {
        ArrayCloneMode::Linear {
            count,
            offset,
            rotation_step_deg,
        } => {
            validate_clone_count(*count as usize)?;
            let off = finite_vec3(*offset, "paste_special")?;
            let rot = finite_vec3(*rotation_step_deg, "paste_special")?;
            Ok((1..=*count)
                .map(|i| CopyTransform::EulerAtPivot {
                    pivot: centroid,
                    angles_deg: rot * f64::from(i),
                    translation: off * f64::from(i),
                })
                .collect())
        }
        ArrayCloneMode::Radial {
            count,
            pivot,
            total_angle_deg,
            rotate_items,
            height_step_hu,
        } => {
            validate_clone_count(*count as usize)?;
            let piv = finite_vec3(*pivot, "paste_special")?;
            if !total_angle_deg.is_finite() || !height_step_hu.is_finite() {
                return Err(invalid_paste(
                    "total_angle_deg and height_step_hu must be finite",
                    "finite f64 values",
                ));
            }
            let denom = if (total_angle_deg.abs() - 360.0).abs() < 1e-6 {
                f64::from(*count) + 1.0
            } else {
                f64::from(*count)
            };
            let step = total_angle_deg / denom;
            Ok((1..=*count)
                .map(|i| {
                    let yaw = step * f64::from(i);
                    let dz = height_step_hu * f64::from(i);
                    if *rotate_items {
                        CopyTransform::EulerAtPivot {
                            pivot: piv,
                            angles_deg: DVec3::new(0.0, yaw, 0.0),
                            translation: DVec3::new(0.0, 0.0, dz),
                        }
                    } else {
                        let q = DQuat::from_axis_angle(DVec3::Z, yaw.to_radians());
                        CopyTransform::Translate(
                            piv + q * (centroid - piv) - centroid + DVec3::new(0.0, 0.0, dz),
                        )
                    }
                })
                .collect())
        }
        ArrayCloneMode::Grid { counts, spacing } => build_grid_transforms(*counts, *spacing),
        ArrayCloneMode::Spline {
            control_points,
            count,
            align_tangent,
        } => build_spline_transforms(control_points, *count, *align_tangent, centroid),
    }
}

fn build_grid_transforms(
    counts: [u32; 3],
    spacing: [f64; 3],
) -> Result<Vec<CopyTransform>, CommandError> {
    if counts.contains(&0) {
        return Err(invalid_paste(
            "grid counts must all be >= 1",
            "counts like [2, 2, 1]",
        ));
    }
    let clones =
        (u128::from(counts[0]) * u128::from(counts[1]) * u128::from(counts[2])).saturating_sub(1);
    if clones == 0 || clones > MAX_ARRAY_CLONES as u128 {
        return Err(invalid_paste(
            format!("grid produces {clones} clones; allowed range is 1..={MAX_ARRAY_CLONES}"),
            "grid counts producing between 1 and 512 clones",
        ));
    }
    let sp = finite_vec3(spacing, "paste_special")?;
    let mut out = Vec::with_capacity(clones as usize);
    for ix in 0..counts[0] {
        for iy in 0..counts[1] {
            for iz in 0..counts[2] {
                if ix != 0 || iy != 0 || iz != 0 {
                    out.push(CopyTransform::Translate(DVec3::new(
                        f64::from(ix) * sp.x,
                        f64::from(iy) * sp.y,
                        f64::from(iz) * sp.z,
                    )));
                }
            }
        }
    }
    Ok(out)
}

fn build_spline_transforms(
    control_points: &[[f64; 3]],
    count: u32,
    align_tangent: bool,
    centroid: DVec3,
) -> Result<Vec<CopyTransform>, CommandError> {
    validate_clone_count(count as usize)?;
    if control_points.len() < 2 {
        return Err(invalid_paste(
            "spline requires at least 2 control points",
            "control_points with len >= 2",
        ));
    }
    let first = finite_vec3(control_points[0], "paste_special")?;
    let skip_first = count > 1 && centroid.distance(first) <= 1.0;
    let mut out = Vec::with_capacity(count as usize);
    for i in 0..count {
        if i == 0 && skip_first {
            continue;
        }
        let t = if count == 1 {
            0.5
        } else {
            f64::from(i) / f64::from(count - 1)
        };
        let (pos, _, yaw) = sample_catmull_rom_frame(control_points, t).ok_or_else(|| {
            invalid_paste(
                "spline control points must be finite and non-degenerate",
                "distinct finite [x, y, z] control points",
            )
        })?;
        out.push(if align_tangent {
            CopyTransform::EulerAtPivot {
                pivot: centroid,
                angles_deg: DVec3::new(0.0, yaw, 0.0),
                translation: pos - centroid,
            }
        } else {
            CopyTransform::Translate(pos - centroid)
        });
    }
    Ok(out)
}

fn validate_clone_count(count: usize) -> Result<(), CommandError> {
    if count == 0 || count > MAX_ARRAY_CLONES {
        return Err(invalid_paste(
            format!("clone count {count} out of range 1..={MAX_ARRAY_CLONES}"),
            "count in 1..=512",
        ));
    }
    Ok(())
}

fn apply_block(b: &mut Block, xform: CopyTransform) -> Result<(), CommandError> {
    match xform {
        CopyTransform::EulerAtPivot {
            pivot,
            angles_deg,
            translation,
        } => {
            let [p, y, r] = angles_deg.to_array();
            for (axis, deg) in [(DVec3::X, r), (DVec3::Y, p), (DVec3::Z, y)] {
                if deg.abs() > ANGLE_EPS_DEG {
                    b.rotate_around(pivot, axis, deg)?;
                }
            }
            if translation.length_squared() > 0.0 {
                b.translate(translation);
            }
        }
        CopyTransform::Translate(delta) => b.translate(delta),
    }
    Ok(())
}

fn apply_entity(e: &mut Entity, xform: CopyTransform) -> Result<(), CommandError> {
    match xform {
        CopyTransform::EulerAtPivot {
            pivot,
            angles_deg,
            translation,
        } => {
            let [p, y, r] = angles_deg.to_array();
            if r.abs() > ANGLE_EPS_DEG {
                e.rotate_around_axis(pivot, DVec3::X, r)?;
            }
            if p.abs() > ANGLE_EPS_DEG {
                e.rotate_around_axis(pivot, DVec3::Y, p)?;
            }
            if y.abs() > ANGLE_EPS_DEG {
                e.rotate_around(pivot, y)?;
            }
            if translation.length_squared() > 0.0 {
                e.translate(translation);
            }
        }
        CopyTransform::Translate(delta) => e.translate(delta),
    }
    Ok(())
}

fn invalid_paste(message: impl Into<String>, expected: &'static str) -> CommandError {
    CommandError::InvalidArgument {
        command: "paste_special",
        message: message.into(),
        expected,
    }
}
