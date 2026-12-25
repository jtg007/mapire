use std::collections::BTreeSet;

use glam::DVec3;
use omni_map::Aabb;

use crate::anchor::{entity_bounds, resolve_target_bounds};
use crate::command::{AlignAxis, AlignMode};
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::targets::{TargetSelection, format_origin, push_unique_id, resolve_mutable_targets};

struct ArrangeItem {
    sel: TargetSelection,
    bounds: Aabb,
    orig_index: usize,
}

pub(crate) fn exec_align(
    ctx: &mut ExecContext<'_>,
    targets: &[String],
    axis: AlignAxis,
    mode: AlignMode,
    reference: Option<&str>,
) -> Result<(), CommandError> {
    let min_targets = if reference.is_some() { 1 } else { 2 };
    if targets.len() < min_targets {
        return Err(CommandError::InvalidArgument {
            command: "align",
            message: format!("need at least {min_targets} targets"),
            expected: r#"{"cmd": "align", "targets": ["a", "b"], "axis": "x", "mode": "min"}"#,
        });
    }
    let items = resolve_arrange_items(ctx, targets, "align")?;
    let idx = axis_idx(axis);
    let target_val = if let Some(ref_name) = reference {
        aabb_coord(resolve_target_bounds(ctx.map, ref_name)?, idx, mode)
    } else {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for item in &items {
            lo = lo.min(item.bounds.min[idx]);
            hi = hi.max(item.bounds.max[idx]);
        }
        match mode {
            AlignMode::Min => lo,
            AlignMode::Center => 0.5 * (lo + hi),
            AlignMode::Max => hi,
        }
    };

    for item in items {
        let shift = target_val - aabb_coord(item.bounds, idx, mode);
        if shift.abs() <= 1e-9 {
            continue;
        }
        let mut delta = DVec3::ZERO;
        delta[idx] = shift;
        translate_selection(ctx, &item.sel, delta)?;
    }
    Ok(())
}

pub(crate) fn exec_distribute(
    ctx: &mut ExecContext<'_>,
    targets: &[String],
    axis: AlignAxis,
    equal_gaps: bool,
) -> Result<(), CommandError> {
    if targets.len() < 3 {
        return Err(CommandError::InvalidArgument {
            command: "distribute",
            message: "need at least 3 targets".to_string(),
            expected: r#"{"cmd": "distribute", "targets": ["a", "b", "c"], "axis": "x"}"#,
        });
    }
    let mut items = resolve_arrange_items(ctx, targets, "distribute")?;
    let idx = axis_idx(axis);
    items.sort_by(|a, b| {
        a.bounds.center()[idx]
            .total_cmp(&b.bounds.center()[idx])
            .then_with(|| a.bounds.min[idx].total_cmp(&b.bounds.min[idx]))
            .then_with(|| a.orig_index.cmp(&b.orig_index))
    });

    let n = items.len();
    if equal_gaps {
        let span_start = items[0].bounds.max[idx];
        let span_end = items[n - 1].bounds.min[idx];
        let middle_extent: f64 = items[1..(n - 1)]
            .iter()
            .map(|it| it.bounds.max[idx] - it.bounds.min[idx])
            .sum();
        let gap = ((span_end - span_start) - middle_extent) / ((n - 1) as f64);
        let mut cursor = span_start + gap;
        for item in &items[1..(n - 1)] {
            let extent = item.bounds.max[idx] - item.bounds.min[idx];
            let shift = cursor - item.bounds.min[idx];
            if shift.abs() > 1e-9 {
                let mut delta = DVec3::ZERO;
                delta[idx] = shift;
                translate_selection(ctx, &item.sel, delta)?;
            }
            cursor += extent + gap;
        }
    } else {
        let first_c = items[0].bounds.center()[idx];
        let last_c = items[n - 1].bounds.center()[idx];
        let step = (last_c - first_c) / ((n - 1) as f64);
        for (k, item) in items.iter().enumerate().take(n - 1).skip(1) {
            let desired = first_c + step * (k as f64);
            let shift = desired - item.bounds.center()[idx];
            if shift.abs() > 1e-9 {
                let mut delta = DVec3::ZERO;
                delta[idx] = shift;
                translate_selection(ctx, &item.sel, delta)?;
            }
        }
    }
    Ok(())
}

pub(crate) fn exec_center_origins(
    ctx: &mut ExecContext<'_>,
    targets: &[String],
) -> Result<(), CommandError> {
    if targets.is_empty() {
        return Err(CommandError::InvalidArgument {
            command: "center_origins",
            message: "targets must be non-empty".to_string(),
            expected: r#"{"cmd": "center_origins", "targets": ["e-xxxxx"]}"#,
        });
    }
    let mut brush_entities = BTreeSet::new();
    for target in targets {
        let sel = resolve_mutable_targets(ctx.map, target)?;
        for eidx in sel.entity_indices {
            if !ctx.map.entities[eidx].blocks.is_empty() {
                brush_entities.insert(eidx);
            }
        }
    }
    if brush_entities.is_empty() {
        return Err(CommandError::InvalidArgument {
            command: "center_origins",
            message: "no brush entities found in targets".to_string(),
            expected: "at least one brush entity ID or name",
        });
    }
    for eidx in brush_entities {
        let bounds = entity_bounds(&ctx.map.entities[eidx], &ctx.map.entities[eidx].id)?;
        let origin_val = format_origin(bounds.center());
        let ent = &mut ctx.map.entities[eidx];
        let key = ent
            .properties
            .keys()
            .find(|k| k.eq_ignore_ascii_case("origin"))
            .cloned()
            .unwrap_or_else(|| "origin".to_string());
        ent.properties.insert(key, origin_val);
        push_unique_id(&mut ctx.outcome.modified_ids, ent.id.clone());
    }
    Ok(())
}

fn resolve_arrange_items(
    ctx: &ExecContext<'_>,
    targets: &[String],
    command: &'static str,
) -> Result<Vec<ArrangeItem>, CommandError> {
    let mut seen_blocks = BTreeSet::new();
    let mut seen_entities = BTreeSet::new();
    let mut seen_entity_blocks = BTreeSet::new();
    let mut items = Vec::with_capacity(targets.len());

    for (orig_index, target) in targets.iter().enumerate() {
        let sel = resolve_mutable_targets(ctx.map, target)?;
        let overlap = sel.block_indices.iter().any(|i| !seen_blocks.insert(*i))
            || sel.entity_indices.iter().any(|i| {
                seen_entity_blocks.iter().any(|&(e, _)| e == *i) || !seen_entities.insert(*i)
            })
            || sel
                .entity_blocks
                .iter()
                .any(|&(e, b)| seen_entities.contains(&e) || !seen_entity_blocks.insert((e, b)));
        if overlap {
            return Err(CommandError::InvalidArgument {
                command,
                message: format!("target `{target}` overlaps another target in the list"),
                expected: "distinct non-overlapping targets",
            });
        }
        let bounds = resolve_target_bounds(ctx.map, target)?;
        items.push(ArrangeItem {
            sel,
            bounds,
            orig_index,
        });
    }
    Ok(items)
}

fn translate_selection(
    ctx: &mut ExecContext<'_>,
    sel: &TargetSelection,
    delta: DVec3,
) -> Result<(), CommandError> {
    for &bidx in &sel.block_indices {
        ctx.map.blocks[bidx].translate(delta);
        ctx.map.blocks[bidx].validate()?;
        push_unique_id(
            &mut ctx.outcome.modified_ids,
            ctx.map.blocks[bidx].id.clone(),
        );
    }
    for &eidx in &sel.entity_indices {
        ctx.map.entities[eidx].translate(delta);
        for blk in &ctx.map.entities[eidx].blocks {
            blk.validate()?;
        }
        push_unique_id(
            &mut ctx.outcome.modified_ids,
            ctx.map.entities[eidx].id.clone(),
        );
    }
    for &(eidx, bidx) in &sel.entity_blocks {
        ctx.map.entities[eidx].blocks[bidx].translate(delta);
        ctx.map.entities[eidx].blocks[bidx].validate()?;
        push_unique_id(
            &mut ctx.outcome.modified_ids,
            ctx.map.entities[eidx].id.clone(),
        );
    }
    Ok(())
}

fn axis_idx(axis: AlignAxis) -> usize {
    match axis {
        AlignAxis::X => 0,
        AlignAxis::Y => 1,
        AlignAxis::Z => 2,
    }
}

fn aabb_coord(bounds: Aabb, idx: usize, mode: AlignMode) -> f64 {
    match mode {
        AlignMode::Min => bounds.min[idx],
        AlignMode::Center => bounds.center()[idx],
        AlignMode::Max => bounds.max[idx],
    }
}
