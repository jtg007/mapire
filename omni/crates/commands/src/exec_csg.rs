use std::collections::BTreeSet;

use omni_map::{Block, convex_merge_blocks, hollow_block, stamp_opening};

use crate::anchor::finite_vec3;
use crate::command::DEFAULT_WALL_MATERIAL;
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_overlay_clip::{inherit_overlay_sides, next_free_vmf_side_id, planes_match};
pub(crate) use crate::exec_vertex::exec_snap_vertices;
use crate::targets::{
    non_empty_or, push_unique_id, resolve_mutable_targets, validate_optional_name,
};

#[derive(Clone)]
enum BlockRef {
    World(usize),
    EntityChild(usize, usize),
}

enum CutterRef {
    World(String),
    EntitySingleBlock(String, String),
    EntityChild(String, String),
}

impl CutterRef {
    fn block_id(&self) -> &str {
        match self {
            Self::World(b) | Self::EntitySingleBlock(_, b) | Self::EntityChild(_, b) => b,
        }
    }
}

pub(crate) fn exec_hollow(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    target: &str,
    wall_thickness: f64,
) -> Result<(), CommandError> {
    let block_ref = resolve_single_solid_ref(ctx, target, "hollow")?;
    let orig = match block_ref {
        BlockRef::World(bidx) => ctx.map.blocks[bidx].clone(),
        BlockRef::EntityChild(eidx, bidx) => ctx.map.entities[eidx].blocks[bidx].clone(),
    };
    let mut walls = hollow_block(&orig, wall_thickness)?;
    for (idx, wall) in walls.iter_mut().enumerate() {
        wall.id = ctx.next_id('b', cmd_bytes, idx as u32);
        wall.name = None;
        wall.visgroup_ids = orig.visgroup_ids.clone();
    }
    match block_ref {
        BlockRef::World(bidx) => {
            ctx.outcome.deleted_ids.push(ctx.map.blocks.remove(bidx).id);
            for wall in walls {
                ctx.outcome.created_ids.push(wall.id.clone());
                ctx.map.blocks.push(wall);
            }
        }
        BlockRef::EntityChild(eidx, bidx) => {
            ctx.outcome
                .deleted_ids
                .push(ctx.map.entities[eidx].blocks.remove(bidx).id);
            for (offset, wall) in walls.into_iter().enumerate() {
                ctx.outcome.created_ids.push(wall.id.clone());
                ctx.map.entities[eidx].blocks.insert(bidx + offset, wall);
            }
            push_unique_id(
                &mut ctx.outcome.modified_ids,
                ctx.map.entities[eidx].id.clone(),
            );
        }
    }
    Ok(())
}

pub(crate) fn exec_stamp_opening(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    targets: &[String],
    cutter_id: Option<&str>,
    cutter_box: Option<[[f64; 3]; 2]>,
    delete_cutter: bool,
    cap_material: Option<&str>,
) -> Result<(), CommandError> {
    if targets.is_empty() {
        return Err(invalid_arg(
            "stamp_opening",
            "targets must be non-empty",
            r#"{"cmd": "stamp_opening", "targets": ["b-wall"], "cutter_box": [[...],[...]]}"#,
        ));
    }
    let (cutter, cutter_ref) = resolve_cutter(ctx, cutter_id, cutter_box, cap_material)?;
    let cutter_bid = cutter_ref.as_ref().map(CutterRef::block_id);
    let (world_ids, entity_child_ids) = collect_stamp_targets(ctx, targets, cutter_bid)?;

    let mut sub_index = 0u32;
    let mut stamped = 0usize;
    let mut next_side_id = next_free_vmf_side_id(ctx.map);
    let mut inherited: Vec<(u64, Vec<u64>)> = Vec::new();
    let mut pruned_old_ids: Vec<u64> = Vec::new();
    let cap_opt = cap_material.map(str::trim).filter(|s| !s.is_empty());

    for wid in world_ids {
        let Some(pos) = ctx.map.blocks.iter().position(|b| b.id == wid) else {
            continue;
        };
        let orig = ctx.map.blocks[pos].clone();
        let pieces = stamp_opening(&orig, &cutter, cap_opt)?;
        if is_unchanged(&orig, &pieces) {
            continue;
        }
        ctx.map.blocks.remove(pos);
        let mut new_pieces = finalize_pieces(ctx, cmd_bytes, &mut sub_index, &orig, pieces);
        reassign_stamp_side_ids(
            &orig,
            &mut new_pieces,
            &mut next_side_id,
            &mut inherited,
            &mut pruned_old_ids,
        );
        ctx.outcome.deleted_ids.push(orig.id);
        ctx.map.blocks.extend(new_pieces);
        stamped += 1;
    }

    for (eid, bid) in entity_child_ids {
        let Some(eidx) = ctx.map.entities.iter().position(|e| e.id == eid) else {
            continue;
        };
        let Some(bidx) = ctx.map.entities[eidx]
            .blocks
            .iter()
            .position(|b| b.id == bid)
        else {
            continue;
        };
        let orig = ctx.map.entities[eidx].blocks[bidx].clone();
        let pieces = stamp_opening(&orig, &cutter, cap_opt)?;
        if is_unchanged(&orig, &pieces) {
            continue;
        }
        ctx.map.entities[eidx].blocks.remove(bidx);
        let mut new_pieces = finalize_pieces(ctx, cmd_bytes, &mut sub_index, &orig, pieces);
        reassign_stamp_side_ids(
            &orig,
            &mut new_pieces,
            &mut next_side_id,
            &mut inherited,
            &mut pruned_old_ids,
        );
        ctx.outcome.deleted_ids.push(orig.id);
        for (offset, piece) in new_pieces.into_iter().enumerate() {
            ctx.map.entities[eidx].blocks.insert(bidx + offset, piece);
        }
        push_unique_id(&mut ctx.outcome.modified_ids, eid);
        stamped += 1;
    }

    if stamped == 0 {
        return Err(invalid_arg(
            "stamp_opening",
            "cutter did not overlap any targeted block",
            "overlapping cutter_id or cutter_box",
        ));
    }
    if delete_cutter && let Some(cref) = cutter_ref {
        remove_cutter(ctx, cref);
    }
    for overlay_id in inherit_overlay_sides(ctx.map, &inherited, &pruned_old_ids) {
        push_unique_id(&mut ctx.outcome.modified_ids, overlay_id);
    }
    Ok(())
}

pub(crate) fn exec_convex_merge(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    targets: &[String],
    new_name: Option<&str>,
) -> Result<(), CommandError> {
    if targets.is_empty() {
        return Err(invalid_arg(
            "convex_merge",
            "targets must contain at least 2 blocks",
            r#"{"cmd": "convex_merge", "targets": ["b-1", "b-2"]}"#,
        ));
    }
    let clean_name = validate_optional_name(ctx.map, new_name, "convex_merge")?;

    let mut world_indices = BTreeSet::new();
    let mut entity_blocks = BTreeSet::new();
    for target in targets {
        let sel = resolve_mutable_targets(ctx.map, target)?;
        world_indices.extend(sel.block_indices);
        for eidx in sel.entity_indices {
            if ctx.map.entities[eidx].blocks.is_empty() {
                return Err(invalid_arg(
                    "convex_merge",
                    format!(
                        "point entity `{}` has no brush blocks to merge",
                        ctx.map.entities[eidx].id
                    ),
                    "at least 2 world blocks or child blocks of the same brush entity",
                ));
            }
            for bidx in 0..ctx.map.entities[eidx].blocks.len() {
                entity_blocks.insert((eidx, bidx));
            }
        }
        entity_blocks.extend(sel.entity_blocks);
    }

    if !world_indices.is_empty() && entity_blocks.is_empty() && world_indices.len() >= 2 {
        let inputs: Vec<Block> = world_indices
            .iter()
            .map(|&i| ctx.map.blocks[i].clone())
            .collect();
        let mut merged = convex_merge_blocks(&inputs)?;
        merged.id = ctx.next_id('b', cmd_bytes, 0);
        merged.name = clean_name;
        for bidx in world_indices.into_iter().rev() {
            ctx.outcome.deleted_ids.push(ctx.map.blocks.remove(bidx).id);
        }
        ctx.outcome.created_ids.push(merged.id.clone());
        ctx.map.blocks.push(merged);
        return Ok(());
    }

    if world_indices.is_empty() && entity_blocks.len() >= 2 {
        let owner_eidx = entity_blocks.iter().next().expect("len >= 2").0;
        if entity_blocks.iter().all(|&(e, _)| e == owner_eidx) {
            let inputs: Vec<Block> = entity_blocks
                .iter()
                .map(|&(e, b)| ctx.map.entities[e].blocks[b].clone())
                .collect();
            let mut merged = convex_merge_blocks(&inputs)?;
            merged.id = ctx.next_id('b', cmd_bytes, 0);
            merged.name = clean_name;
            for &(_, bidx) in entity_blocks.iter().rev() {
                ctx.outcome
                    .deleted_ids
                    .push(ctx.map.entities[owner_eidx].blocks.remove(bidx).id);
            }
            ctx.outcome.created_ids.push(merged.id.clone());
            ctx.map.entities[owner_eidx].blocks.push(merged);
            push_unique_id(
                &mut ctx.outcome.modified_ids,
                ctx.map.entities[owner_eidx].id.clone(),
            );
            return Ok(());
        }
    }

    Err(invalid_arg(
        "convex_merge",
        "select at least 2 world blocks or 2 child blocks from the same brush entity",
        r#"{"cmd": "convex_merge", "targets": ["b-1", "b-2"]}"#,
    ))
}

fn resolve_cutter(
    ctx: &ExecContext<'_>,
    cutter_id: Option<&str>,
    cutter_box: Option<[[f64; 3]; 2]>,
    cap_material: Option<&str>,
) -> Result<(Block, Option<CutterRef>), CommandError> {
    match (cutter_id, cutter_box) {
        (Some(cid), None) => match resolve_single_solid_ref(ctx, cid, "stamp_opening")? {
            BlockRef::World(bidx) => {
                let blk = ctx.map.blocks[bidx].clone();
                let cref = CutterRef::World(blk.id.clone());
                Ok((blk, Some(cref)))
            }
            BlockRef::EntityChild(eidx, bidx) => {
                let ent = &ctx.map.entities[eidx];
                let blk = ent.blocks[bidx].clone();
                let cref = if ent.blocks.len() == 1 {
                    CutterRef::EntitySingleBlock(ent.id.clone(), blk.id.clone())
                } else {
                    CutterRef::EntityChild(ent.id.clone(), blk.id.clone())
                };
                Ok((blk, Some(cref)))
            }
        },
        (None, Some([min_arr, max_arr])) => {
            let min = finite_vec3(min_arr, "stamp_opening")?;
            let max = finite_vec3(max_arr, "stamp_opening")?;
            let mat = non_empty_or(cap_material, DEFAULT_WALL_MATERIAL);
            Ok((Block::from_aabb("cutter", min, max, mat)?, None))
        }
        _ => Err(invalid_arg(
            "stamp_opening",
            "specify exactly one of `cutter_id` or `cutter_box`",
            r#"{"cutter_id": "b-cut"} or {"cutter_box": [[x0,y0,z0],[x1,y1,z1]]}"#,
        )),
    }
}

type StampTargets = (BTreeSet<String>, BTreeSet<(String, String)>);

fn collect_stamp_targets(
    ctx: &ExecContext<'_>,
    targets: &[String],
    cutter_bid: Option<&str>,
) -> Result<StampTargets, CommandError> {
    let mut world_ids = BTreeSet::new();
    let mut entity_child_ids = BTreeSet::new();
    for target in targets {
        let sel = resolve_mutable_targets(ctx.map, target)?;
        for bidx in sel.block_indices {
            let bid = &ctx.map.blocks[bidx].id;
            if cutter_bid != Some(bid.as_str()) {
                world_ids.insert(bid.clone());
            }
        }
        for eidx in sel.entity_indices {
            let ent = &ctx.map.entities[eidx];
            for blk in &ent.blocks {
                if cutter_bid != Some(blk.id.as_str()) {
                    entity_child_ids.insert((ent.id.clone(), blk.id.clone()));
                }
            }
        }
        for (eidx, bidx) in sel.entity_blocks {
            let ent = &ctx.map.entities[eidx];
            let bid = &ent.blocks[bidx].id;
            if cutter_bid != Some(bid.as_str()) {
                entity_child_ids.insert((ent.id.clone(), bid.clone()));
            }
        }
    }
    Ok((world_ids, entity_child_ids))
}

fn finalize_pieces(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    sub_index: &mut u32,
    orig: &Block,
    mut pieces: Vec<Block>,
) -> Vec<Block> {
    let mut used_names: BTreeSet<String> = orig
        .name
        .as_ref()
        .map(|_| {
            ctx.map
                .blocks
                .iter()
                .filter_map(|b| b.name.clone())
                .chain(
                    ctx.map
                        .entities
                        .iter()
                        .flat_map(|e| e.blocks.iter().filter_map(|b| b.name.clone())),
                )
                .collect()
        })
        .unwrap_or_default();
    let mut name_seq = 1usize;
    for piece in &mut pieces {
        piece.id = ctx.next_id('b', cmd_bytes, *sub_index);
        *sub_index += 1;
        piece.name = orig.name.as_deref().map(|base| {
            loop {
                let cand = format!("{base}.p{name_seq}");
                name_seq += 1;
                if used_names.insert(cand.clone()) {
                    return cand;
                }
            }
        });
        piece.visgroup_ids = orig.visgroup_ids.clone();
        ctx.outcome.created_ids.push(piece.id.clone());
    }
    pieces
}

fn reassign_stamp_side_ids(
    orig: &Block,
    pieces: &mut [Block],
    next_side_id: &mut u64,
    inherited: &mut Vec<(u64, Vec<u64>)>,
    pruned_old_ids: &mut Vec<u64>,
) {
    for orig_face in &orig.faces {
        let Some(old_id) = orig_face.vmf_side_id else {
            continue;
        };
        let mut assigned_primary = false;
        let mut extra_ids = Vec::new();
        for piece in pieces.iter_mut() {
            for face in &mut piece.faces {
                if face.vmf_side_id.is_none() && planes_match(face.plane, orig_face.plane) {
                    if !assigned_primary {
                        face.vmf_side_id = Some(old_id);
                        assigned_primary = true;
                    } else {
                        let new_id = *next_side_id;
                        *next_side_id = next_side_id.saturating_add(1);
                        face.vmf_side_id = Some(new_id);
                        extra_ids.push(new_id);
                    }
                }
            }
        }
        if !assigned_primary {
            pruned_old_ids.push(old_id);
        } else if !extra_ids.is_empty() {
            inherited.push((old_id, extra_ids));
        }
    }
}

fn remove_cutter(ctx: &mut ExecContext<'_>, cref: CutterRef) {
    match cref {
        CutterRef::World(bid) => {
            if let Some(pos) = ctx.map.blocks.iter().position(|b| b.id == bid) {
                ctx.outcome.deleted_ids.push(ctx.map.blocks.remove(pos).id);
            }
        }
        CutterRef::EntitySingleBlock(eid, _) => {
            if let Some(pos) = ctx.map.entities.iter().position(|e| e.id == eid) {
                ctx.outcome
                    .deleted_ids
                    .push(ctx.map.entities.remove(pos).id);
            }
        }
        CutterRef::EntityChild(eid, bid) => {
            if let Some(eidx) = ctx.map.entities.iter().position(|e| e.id == eid)
                && let Some(bidx) = ctx.map.entities[eidx]
                    .blocks
                    .iter()
                    .position(|b| b.id == bid)
            {
                ctx.outcome
                    .deleted_ids
                    .push(ctx.map.entities[eidx].blocks.remove(bidx).id);
                if ctx.map.entities[eidx].blocks.is_empty() {
                    ctx.outcome
                        .deleted_ids
                        .push(ctx.map.entities.remove(eidx).id);
                } else {
                    push_unique_id(&mut ctx.outcome.modified_ids, eid);
                }
            }
        }
    }
}

fn is_unchanged(orig: &Block, pieces: &[Block]) -> bool {
    pieces.len() == 1 && pieces[0].faces == orig.faces
}

fn resolve_single_solid_ref(
    ctx: &ExecContext<'_>,
    target: &str,
    command: &'static str,
) -> Result<BlockRef, CommandError> {
    let sel = resolve_mutable_targets(ctx.map, target)?;
    if sel.block_indices.len() == 1 && sel.entity_indices.is_empty() && sel.entity_blocks.is_empty()
    {
        return Ok(BlockRef::World(sel.block_indices[0]));
    }
    if sel.block_indices.is_empty() && sel.entity_indices.is_empty() && sel.entity_blocks.len() == 1
    {
        let (eidx, bidx) = sel.entity_blocks[0];
        return Ok(BlockRef::EntityChild(eidx, bidx));
    }
    if sel.block_indices.is_empty()
        && sel.entity_indices.len() == 1
        && sel.entity_blocks.is_empty()
        && ctx.map.entities[sel.entity_indices[0]].blocks.len() == 1
    {
        return Ok(BlockRef::EntityChild(sel.entity_indices[0], 0));
    }
    Err(invalid_arg(
        command,
        format!("target `{target}` must resolve to a single solid block"),
        "world block ID, child block ID, or single-block brush entity",
    ))
}

pub(crate) fn invalid_arg(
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
