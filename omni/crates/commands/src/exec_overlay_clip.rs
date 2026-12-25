use std::collections::{BTreeMap, BTreeSet};

use omni_map::{Block, Map, Plane};

use crate::anchor::finite_vec3;
use crate::command::DEFAULT_WALL_MATERIAL;
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::targets::{non_empty_or, push_unique_id, resolve_mutable_targets};

const PLANE_NORMAL_DOT_TOL: f64 = 0.9999;
const PLANE_DIST_TOL_HU: f64 = 1e-3;

/// Returns the next unused positive VMF side ID across all worldspawn and brush-entity blocks.
pub(crate) fn next_free_vmf_side_id(map: &Map) -> u64 {
    let mut max_id = 0u64;
    for block in &map.blocks {
        for face in &block.faces {
            if let Some(id) = face.vmf_side_id {
                max_id = max_id.max(id);
            }
        }
    }
    for entity in &map.entities {
        for block in &entity.blocks {
            for face in &block.faces {
                if let Some(id) = face.vmf_side_id {
                    max_id = max_id.max(id);
                }
            }
        }
    }
    max_id.saturating_add(1).max(1)
}

/// Returns `true` when two face planes share the same outward normal and signed distance.
pub(crate) fn planes_match(a: Plane, b: Plane) -> bool {
    let na = a.normal.normalize_or_zero();
    let nb = b.normal.normalize_or_zero();
    if na.length_squared() < 0.5 || nb.length_squared() < 0.5 {
        return false;
    }
    let da = a.distance / a.normal.length();
    let db = b.distance / b.normal.length();
    na.dot(nb) > PLANE_NORMAL_DOT_TOL && (da - db).abs() < PLANE_DIST_TOL_HU
}

/// Propagates split/cloned face `vmf_side_id`s onto every `info_overlay`'s `"sides"` property and
/// prunes dead IDs that neither exist on any surviving face nor have an inherited replacement.
///
/// Returns the IDs of every modified `info_overlay` entity.
pub(crate) fn inherit_overlay_sides(
    map: &mut Map,
    inherited: &[(u64, Vec<u64>)],
    pruned_old_ids: &[u64],
) -> Vec<String> {
    if inherited.is_empty() && pruned_old_ids.is_empty() {
        return Vec::new();
    }
    let live_ids = collect_live_vmf_side_ids(map);
    let mut inherited_map: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for (old_id, new_ids) in inherited {
        if !new_ids.is_empty() {
            inherited_map
                .entry(*old_id)
                .or_default()
                .extend(new_ids.iter().copied());
        }
    }
    let prune_set: BTreeSet<u64> = pruned_old_ids
        .iter()
        .copied()
        .filter(|id| !live_ids.contains(id) && !inherited_map.contains_key(id))
        .collect();

    if inherited_map.is_empty() && prune_set.is_empty() {
        return Vec::new();
    }

    let mut modified = Vec::new();
    for entity in &mut map.entities {
        if !entity.classname.eq_ignore_ascii_case("info_overlay") {
            continue;
        }
        let Some(raw) = entity.properties.get("sides") else {
            continue;
        };
        let parsed: Vec<u64> = raw
            .split_whitespace()
            .filter_map(|tok| tok.parse::<u64>().ok())
            .collect();
        if parsed.is_empty() {
            continue;
        }

        let mut updated = Vec::with_capacity(parsed.len());
        let mut changed = false;
        for &sid in &parsed {
            if prune_set.contains(&sid) {
                changed = true;
            } else if !updated.contains(&sid) {
                updated.push(sid);
            }
        }
        for &sid in &parsed {
            if let Some(replacements) = inherited_map.get(&sid) {
                for &nid in replacements {
                    if !updated.contains(&nid) {
                        updated.push(nid);
                        changed = true;
                    }
                }
            }
        }

        if changed {
            let formatted = updated
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(" ");
            entity.properties.insert("sides".to_string(), formatted);
            modified.push(entity.id.clone());
        }
    }
    modified
}

pub(crate) fn exec_clip_block(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    target: &str,
    plane_points: [[f64; 3]; 3],
    flip: bool,
    cap_material: Option<&str>,
    keep_both: bool,
) -> Result<(), CommandError> {
    let pts = [
        finite_vec3(plane_points[0], "clip_block")?,
        finite_vec3(plane_points[1], "clip_block")?,
        finite_vec3(plane_points[2], "clip_block")?,
    ];
    let mut plane = Plane::from_vmf_points(pts)?;
    if flip {
        plane.normal = -plane.normal;
        plane.distance = -plane.distance;
    }

    let targets = resolve_mutable_targets(ctx.map, target)?;
    let mut next_side_id = next_free_vmf_side_id(ctx.map);
    let mut inherited: Vec<(u64, Vec<u64>)> = Vec::new();
    let mut pruned_old_ids: Vec<u64> = Vec::new();
    let mut new_world_blocks: Vec<Block> = Vec::new();
    let mut new_entity_blocks: Vec<(usize, Block)> = Vec::new();
    let mut sub_index = 0u32;
    let mut touched = false;

    for bidx in targets.block_indices {
        let orig = ctx.map.blocks[bidx].clone();
        let (front, back_opt) = clip_single_block(
            &orig,
            plane,
            cap_material,
            keep_both,
            &mut next_side_id,
            &mut inherited,
            &mut pruned_old_ids,
        )?;
        ctx.map.blocks[bidx] = front;
        ctx.outcome
            .modified_ids
            .push(ctx.map.blocks[bidx].id.clone());
        if let Some(mut back) = back_opt {
            back.id = ctx.next_id('b', cmd_bytes, sub_index);
            sub_index += 1;
            back.name = None;
            ctx.outcome.created_ids.push(back.id.clone());
            new_world_blocks.push(back);
        }
        touched = true;
    }

    for eidx in targets.entity_indices {
        if ctx.map.entities[eidx].blocks.is_empty() {
            continue;
        }
        let mut backs = Vec::new();
        for bidx in 0..ctx.map.entities[eidx].blocks.len() {
            let orig = ctx.map.entities[eidx].blocks[bidx].clone();
            let (front, back_opt) = clip_single_block(
                &orig,
                plane,
                cap_material,
                keep_both,
                &mut next_side_id,
                &mut inherited,
                &mut pruned_old_ids,
            )?;
            ctx.map.entities[eidx].blocks[bidx] = front;
            if let Some(back) = back_opt {
                backs.push(back);
            }
        }
        ctx.outcome
            .modified_ids
            .push(ctx.map.entities[eidx].id.clone());
        for mut back in backs {
            back.id = ctx.next_id('b', cmd_bytes, sub_index);
            sub_index += 1;
            back.name = None;
            ctx.outcome.created_ids.push(back.id.clone());
            new_entity_blocks.push((eidx, back));
        }
        touched = true;
    }

    for (eidx, bidx) in targets.entity_blocks {
        let orig = ctx.map.entities[eidx].blocks[bidx].clone();
        let (front, back_opt) = clip_single_block(
            &orig,
            plane,
            cap_material,
            keep_both,
            &mut next_side_id,
            &mut inherited,
            &mut pruned_old_ids,
        )?;
        ctx.map.entities[eidx].blocks[bidx] = front;
        push_unique_id(
            &mut ctx.outcome.modified_ids,
            ctx.map.entities[eidx].id.clone(),
        );
        if let Some(mut back) = back_opt {
            back.id = ctx.next_id('b', cmd_bytes, sub_index);
            sub_index += 1;
            back.name = None;
            ctx.outcome.created_ids.push(back.id.clone());
            new_entity_blocks.push((eidx, back));
        }
        touched = true;
    }

    if !touched {
        return Err(CommandError::InvalidArgument {
            command: "clip_block",
            message: format!("target `{target}` has no brush geometry to clip"),
            expected: r#"{"cmd": "clip_block", "target": "b-xxxxx", "plane_points": [[0,0,160],[0,128,224],[384,128,224]]}"#,
        });
    }

    ctx.map.blocks.extend(new_world_blocks);
    for (eidx, block) in new_entity_blocks {
        ctx.map.entities[eidx].blocks.push(block);
    }

    for overlay_id in inherit_overlay_sides(ctx.map, &inherited, &pruned_old_ids) {
        push_unique_id(&mut ctx.outcome.modified_ids, overlay_id);
    }
    Ok(())
}

fn clip_single_block(
    orig: &Block,
    plane: Plane,
    cap_material: Option<&str>,
    keep_both: bool,
    next_side_id: &mut u64,
    inherited: &mut Vec<(u64, Vec<u64>)>,
    pruned_old_ids: &mut Vec<u64>,
) -> Result<(Block, Option<Block>), CommandError> {
    let pre_ids: Vec<(Plane, u64)> = orig
        .faces
        .iter()
        .filter_map(|f| f.vmf_side_id.map(|id| (f.plane, id)))
        .collect();
    let fallback = orig
        .faces
        .first()
        .map(|f| f.material.as_str())
        .unwrap_or(DEFAULT_WALL_MATERIAL);
    let mat = non_empty_or(cap_material, fallback).to_string();

    let mut front = orig.clone();
    front.clip_by_plane(plane, mat.clone())?;
    let front_live: BTreeSet<u64> = front.faces.iter().filter_map(|f| f.vmf_side_id).collect();

    if !keep_both {
        for &(_, old_id) in &pre_ids {
            if !front_live.contains(&old_id) {
                pruned_old_ids.push(old_id);
            }
        }
        return Ok((front, None));
    }

    let back_plane = Plane {
        normal: -plane.normal,
        distance: -plane.distance,
    };
    let mut back = orig.clone();
    back.clip_by_plane(back_plane, mat)?;
    back.vmf_solid_id = None;

    let mut back_kept_or_inherited: BTreeSet<u64> = BTreeSet::new();
    for face in &mut back.faces {
        let Some(old_id) = face.vmf_side_id else {
            continue;
        };
        if front_live.contains(&old_id) {
            let new_id = *next_side_id;
            *next_side_id = next_side_id.saturating_add(1);
            face.vmf_side_id = Some(new_id);
            inherited.push((old_id, vec![new_id]));
        }
        back_kept_or_inherited.insert(old_id);
    }

    for &(_, old_id) in &pre_ids {
        if !front_live.contains(&old_id) && !back_kept_or_inherited.contains(&old_id) {
            pruned_old_ids.push(old_id);
        }
    }

    Ok((front, Some(back)))
}

fn collect_live_vmf_side_ids(map: &Map) -> BTreeSet<u64> {
    let mut live = BTreeSet::new();
    for block in &map.blocks {
        for face in &block.faces {
            if let Some(id) = face.vmf_side_id {
                live.insert(id);
            }
        }
    }
    for entity in &map.entities {
        for block in &entity.blocks {
            for face in &block.faces {
                if let Some(id) = face.vmf_side_id {
                    live.insert(id);
                }
            }
        }
    }
    live
}
