use std::collections::BTreeSet;

use glam::{DVec2, DVec3};
use omni_map::{
    GROUND_COVER_PAD_HU, Map, SculptBrushKind, SculptStrokeSpec, apply_sculpt_stroke,
    block_has_displacement, create_displacement_on_block, subdivide_displacements,
};

use crate::command::Command;
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_disp_cave::{
    exec_create_cave_shell, exec_downgrade_displacement_power, exec_seal_displacement_backsides,
    exec_stitch_terrain_to_structures,
};
use crate::exec_disp_reground::{
    CapturedEntity, SEAM_NEIGHBOR_PAD_HU, capture_reground, finish_disp_edit, local_disp_indices,
    stitch_alphas_and_record, stitch_and_record, union_xy_bounds, with_local_disp_blocks,
};
use crate::targets::{push_unique_id, resolve_mutable_targets};

pub(crate) fn invalid(
    command: &'static str,
    message: impl Into<String>,
    expected: &'static str,
) -> CommandError {
    CommandError::InvalidArgument {
        command,
        message: message.into(),
        expected,
    }
}

pub(crate) fn exec_displacement_cmd(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    cmd: &Command,
) -> Result<(), CommandError> {
    match cmd {
        Command::CreateDisplacement {
            targets,
            face_indices,
            power,
        } => exec_create(ctx, targets, face_indices, *power),
        Command::SculptDisplacement {
            stroke,
            auto_stitch,
            reground_entities,
        } => exec_sculpt(ctx, cmd_bytes, stroke, *auto_stitch, *reground_entities),
        Command::SubdivideDisplacement {
            targets,
            upgrade_power_2_to_3,
            auto_stitch,
            reground_entities,
        } => exec_subdivide(
            ctx,
            cmd_bytes,
            targets,
            *upgrade_power_2_to_3,
            *auto_stitch,
            *reground_entities,
        ),
        Command::StitchDisplacements { targets } => {
            let ids = resolve_disp_target_ids(ctx.map, targets, "stitch_displacements")?;
            if !ids.is_empty() {
                let _ = stitch_and_record(ctx, &ids);
            }
            Ok(())
        }
        Command::CreateCaveShell {
            name,
            origin,
            size,
            wall_thickness,
            material,
            open_south,
        } => exec_create_cave_shell(
            ctx,
            cmd_bytes,
            name.as_deref(),
            origin,
            *size,
            *wall_thickness,
            material.as_deref(),
            *open_south,
        ),
        Command::SealDisplacementBacksides {
            targets,
            thickness_hu,
            margin_hu,
        } => exec_seal_displacement_backsides(ctx, cmd_bytes, targets, *thickness_hu, *margin_hu),
        Command::DowngradeDisplacementPower { targets } => {
            exec_downgrade_displacement_power(ctx, targets)
        }
        Command::StitchTerrainToStructures {
            structure_ids,
            collar_width_hu,
            add_foundations,
            blend_collar_alpha,
            foundation_material,
        } => exec_stitch_terrain_to_structures(
            ctx,
            cmd_bytes,
            structure_ids,
            *collar_width_hu,
            *add_foundations,
            *blend_collar_alpha,
            foundation_material.as_deref(),
        ),
        _ => unreachable!("non-displacement command routed to exec_displacement_cmd"),
    }
}

fn exec_create(
    ctx: &mut ExecContext<'_>,
    targets: &[String],
    face_indices: &[usize],
    power: u8,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd": "create_displacement", "targets": ["b-xxxxx"], "power": 2 | 3}"#;
    if targets.is_empty() {
        return Err(invalid(
            "create_displacement",
            "targets must be non-empty",
            EXP,
        ));
    }
    if !(2..=3).contains(&power) {
        return Err(invalid(
            "create_displacement",
            format!(
                "power {power} is unsupported; only Power 2 or 3 is allowed (Power 4 risks Empires qhull overflows)"
            ),
            EXP,
        ));
    }
    let indices = resolve_worldspawn_blocks(ctx.map, targets, "create_displacement")?;
    for &bidx in &indices {
        let face_count = ctx.map.blocks[bidx].faces.len();
        if let Some(&fi) = face_indices.iter().find(|&&fi| fi >= face_count) {
            return Err(invalid(
                "create_displacement",
                format!(
                    "face index {fi} out of bounds for block `{}` ({face_count} faces)",
                    ctx.map.blocks[bidx].id
                ),
                "valid 0-based face indices or empty list for top +Z face",
            ));
        }
    }
    for bidx in indices {
        create_displacement_on_block(&mut ctx.map.blocks[bidx], face_indices, power)?;
        push_unique_id(
            &mut ctx.outcome.modified_ids,
            ctx.map.blocks[bidx].id.clone(),
        );
    }
    Ok(())
}

fn exec_sculpt(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    stroke: &SculptStrokeSpec,
    auto_stitch: bool,
    reground_entities: bool,
) -> Result<(), CommandError> {
    validate_stroke(stroke)?;
    let (mut qmin, mut qmax) = (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY));
    for &s in &stroke.samples {
        let p = DVec2::new(s[0], s[1]);
        qmin = qmin.min(p);
        qmax = qmax.max(p);
    }
    let around = if stroke.brush == SculptBrushKind::GroundCover {
        GROUND_COVER_PAD_HU
    } else {
        SEAM_NEIGHBOR_PAD_HU
    };
    let pad = DVec2::splat(stroke.radius_hu + around);
    let xy_box = (qmin - pad, qmax + pad);
    let alpha_only = matches!(
        stroke.brush,
        SculptBrushKind::PaintAlpha | SculptBrushKind::MultiBiome | SculptBrushKind::GroundCover
    );
    let captured: Vec<CapturedEntity> = if reground_entities && !alpha_only {
        capture_reground(ctx.map, xy_box, &stroke.target_ids)
    } else {
        Vec::new()
    };
    let local_idx = local_disp_indices(&ctx.map.blocks, xy_box);
    if local_idx.is_empty() {
        return Ok(());
    }
    let touched = with_local_disp_blocks(&mut ctx.map.blocks, &local_idx, |local| {
        apply_sculpt_stroke(local, stroke)
    });
    let touched_ids = unique_ids(touched);
    if touched_ids.is_empty() {
        return Ok(());
    }
    if alpha_only {
        for id in &touched_ids {
            push_unique_id(&mut ctx.outcome.modified_ids, id.clone());
        }
        if auto_stitch {
            let _ = stitch_alphas_and_record(ctx, &touched_ids);
        }
    } else {
        finish_disp_edit(ctx, cmd_bytes, &touched_ids, auto_stitch, &captured);
    }
    Ok(())
}

fn exec_subdivide(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    targets: &[String],
    upgrade_power_2_to_3: bool,
    auto_stitch: bool,
    reground_entities: bool,
) -> Result<(), CommandError> {
    let target_ids = resolve_disp_target_ids(ctx.map, targets, "subdivide_displacement")?;
    if target_ids.is_empty() {
        return Ok(());
    }
    let captured = if reground_entities {
        union_xy_bounds(&ctx.map.blocks, &target_ids)
            .map(|xy| capture_reground(ctx.map, xy, &target_ids))
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let touched_ids = unique_ids(subdivide_displacements(
        &mut ctx.map.blocks,
        &target_ids,
        upgrade_power_2_to_3,
    ));
    if touched_ids.is_empty() {
        return Ok(());
    }
    finish_disp_edit(ctx, cmd_bytes, &touched_ids, auto_stitch, &captured);
    Ok(())
}

pub(crate) fn unique_ids(touched: Vec<(String, usize)>) -> Vec<String> {
    touched
        .into_iter()
        .map(|(id, _)| id)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn validate_stroke(stroke: &SculptStrokeSpec) -> Result<(), CommandError> {
    let err = |msg: &'static str, exp: &'static str| invalid("sculpt_displacement", msg, exp);
    if stroke.samples.is_empty() {
        return Err(err(
            "stroke.samples must be non-empty",
            "at least one finite [x, y, z] sample",
        ));
    }
    if stroke
        .samples
        .iter()
        .any(|&s| !DVec3::from_array(s).is_finite())
    {
        return Err(err(
            "all stroke.samples coordinates must be finite",
            "finite [x, y, z] coords",
        ));
    }
    if !stroke.radius_hu.is_finite() || stroke.radius_hu <= 0.0 {
        return Err(err(
            "stroke.radius_hu must be finite and > 0",
            "positive radius in HU",
        ));
    }
    if !stroke.strength_hu.is_finite() || stroke.strength_hu < 0.0 {
        return Err(err(
            "stroke.strength_hu must be finite and >= 0",
            "non-negative strength in HU",
        ));
    }
    if !stroke.falloff.is_finite() || stroke.target_z.is_some_and(|z| !z.is_finite()) {
        return Err(err(
            "stroke.falloff and target_z must be finite",
            "finite falloff / target_z",
        ));
    }
    if stroke.brush_normal.is_some_and(|n| {
        let v = DVec3::from_array(n);
        !v.is_finite() || v.length_squared() <= 1e-9
    }) {
        return Err(err(
            "stroke.brush_normal must be finite and non-zero",
            "finite non-zero [nx, ny, nz] normal",
        ));
    }
    if stroke.target_alpha.is_some_and(|a| !a.is_finite()) {
        return Err(err(
            "stroke.target_alpha must be finite",
            "finite alpha in 0..=255 (or negative to smooth)",
        ));
    }
    if stroke
        .biome_slope_deg
        .is_some_and(|d| !d.is_finite() || !(1.0..=89.0).contains(&d))
    {
        return Err(err(
            "stroke.biome_slope_deg must be finite and in 1.0..=89.0",
            "biome slope threshold in degrees (1.0..=89.0)",
        ));
    }
    Ok(())
}

pub(crate) fn resolve_worldspawn_blocks(
    map: &Map,
    targets: &[String],
    command: &'static str,
) -> Result<BTreeSet<usize>, CommandError> {
    let mut indices = BTreeSet::new();
    for target in targets {
        let sel = resolve_mutable_targets(map, target)?;
        if let Some(&eidx) = sel.entity_indices.first() {
            return Err(invalid(
                command,
                format!(
                    "target `{target}` resolves to entity `{}`; displacements must remain in worldspawn",
                    map.entities[eidx].id
                ),
                "worldspawn solid block IDs or names",
            ));
        }
        if let Some(&(eidx, bidx)) = sel.entity_blocks.first() {
            return Err(invalid(
                command,
                format!(
                    "block `{}` belongs to brush entity `{}`; displacements must remain in worldspawn",
                    map.entities[eidx].blocks[bidx].id, map.entities[eidx].id
                ),
                "worldspawn solid block IDs or names",
            ));
        }
        indices.extend(sel.block_indices);
    }
    if indices.is_empty() {
        return Err(invalid(
            command,
            "no worldspawn blocks matched targets",
            "worldspawn block IDs or names",
        ));
    }
    Ok(indices)
}

pub(crate) fn resolve_disp_target_ids(
    map: &Map,
    targets: &[String],
    command: &'static str,
) -> Result<Vec<String>, CommandError> {
    if targets.is_empty() {
        return Ok(map
            .blocks
            .iter()
            .filter(|b| block_has_displacement(b))
            .map(|b| b.id.clone())
            .collect());
    }
    Ok(resolve_worldspawn_blocks(map, targets, command)?
        .into_iter()
        .map(|i| map.blocks[i].id.clone())
        .collect())
}
