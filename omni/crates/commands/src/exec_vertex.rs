use glam::DVec3;
use omni_map::{Block, GeometryError, snap_block_vertices_to_grid, weld_block_vertices};

use crate::anchor::{finite_vec3, resolve_position};
use crate::command::PositionSpec;
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_csg::invalid_arg;
use crate::targets::{push_unique_id, resolve_mutable_targets};

pub(crate) fn exec_snap_vertices(
    ctx: &mut ExecContext<'_>,
    target: &str,
    grid_hu: Option<f64>,
    weld_tolerance: Option<f64>,
    weld_to: Option<&PositionSpec>,
    vertices: &[[f64; 3]],
) -> Result<(), CommandError> {
    let do_snap = grid_hu.is_some();
    let do_weld =
        weld_tolerance.is_some() || weld_to.is_some() || (!do_snap && !vertices.is_empty());
    if !do_snap && !do_weld {
        return Err(invalid_arg(
            "snap_vertices",
            "specify `grid_hu`, `weld_tolerance`, `weld_to`, or `vertices`",
            r#"{"cmd": "snap_vertices", "target": "b-xxxxx", "grid_hu": 16}"#,
        ));
    }
    let only_verts: Vec<DVec3> = vertices
        .iter()
        .map(|&v| finite_vec3(v, "snap_vertices"))
        .collect::<Result<Vec<_>, _>>()?;
    let weld_target = weld_to
        .map(|spec| resolve_position(ctx.map, spec))
        .transpose()?;

    let targets = resolve_mutable_targets(ctx.map, target)?;
    let (mut visited, mut matched) = (false, false);

    for bidx in targets.block_indices {
        visited = true;
        matched = true;
        let moved = apply_snap_weld(
            &mut ctx.map.blocks[bidx],
            grid_hu,
            weld_tolerance,
            weld_target,
            &only_verts,
            do_weld,
        )?;
        if moved > 0 {
            ctx.outcome
                .modified_ids
                .push(ctx.map.blocks[bidx].id.clone());
        }
    }
    for eidx in targets.entity_indices {
        let ent = &mut ctx.map.entities[eidx];
        if ent.blocks.is_empty() {
            continue;
        }
        visited = true;
        let selective = ent.blocks.len() > 1 && !only_verts.is_empty();
        let mut ent_moved = 0usize;
        for blk in &mut ent.blocks {
            if selective && !block_matches_any_vertex(blk, &only_verts)? {
                continue;
            }
            matched = true;
            ent_moved += apply_snap_weld(
                blk,
                grid_hu,
                weld_tolerance,
                weld_target,
                &only_verts,
                do_weld,
            )?;
        }
        if ent_moved > 0 {
            push_unique_id(&mut ctx.outcome.modified_ids, ent.id.clone());
        }
    }
    for (eidx, bidx) in targets.entity_blocks {
        visited = true;
        matched = true;
        let moved = apply_snap_weld(
            &mut ctx.map.entities[eidx].blocks[bidx],
            grid_hu,
            weld_tolerance,
            weld_target,
            &only_verts,
            do_weld,
        )?;
        if moved > 0 {
            push_unique_id(
                &mut ctx.outcome.modified_ids,
                ctx.map.entities[eidx].id.clone(),
            );
        }
    }

    if !visited {
        return Err(invalid_arg(
            "snap_vertices",
            format!("target `{target}` has no brush geometry"),
            "world block ID, child block ID, or brush entity",
        ));
    }
    if !matched {
        return Err(GeometryError::DegenerateBounds.into());
    }
    Ok(())
}

fn apply_snap_weld(
    block: &mut Block,
    grid_hu: Option<f64>,
    weld_tolerance: Option<f64>,
    weld_target: Option<DVec3>,
    only_verts: &[DVec3],
    do_weld: bool,
) -> Result<usize, CommandError> {
    let mut moved = 0usize;
    if let Some(g) = grid_hu {
        moved += snap_block_vertices_to_grid(block, g, only_verts)?;
    }
    if do_weld {
        moved += weld_block_vertices(block, only_verts, weld_target, weld_tolerance)?;
    }
    Ok(moved)
}

fn block_matches_any_vertex(block: &Block, wanted: &[DVec3]) -> Result<bool, CommandError> {
    let (verts, _) = block.unique_vertices_and_edges()?;
    Ok(wanted
        .iter()
        .any(|&w| verts.iter().any(|p| p.distance_squared(w) <= 1.0)))
}
