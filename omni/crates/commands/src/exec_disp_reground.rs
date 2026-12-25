use std::collections::{BTreeMap, BTreeSet};

use blake3::{Hash, Hasher};
use glam::{DVec2, DVec3};
use omni_map::{
    Block, HILL_CORE_PREFIX, Map, block_has_displacement, hidden_ground_in_the_way,
    is_skybox_ring_block, sample_displacement_height_at, stitch_displacement_alphas,
    stitch_displacement_seams, trim_hill_core,
};

use crate::exec::ExecContext;
use crate::targets::{format_origin, push_unique_id};

pub(crate) const REGROUND_MAX_VERT_DIST_HU: f64 = 96.0;
pub(crate) const SEAM_NEIGHBOR_PAD_HU: f64 = 4.0;

pub(crate) struct CapturedEntity {
    entity_idx: usize,
    origin: DVec3,
    old_z: f64,
}

pub(crate) fn finish_disp_edit(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    touched_ids: &[String],
    auto_stitch: bool,
    captured: &[CapturedEntity],
) {
    for id in touched_ids {
        push_unique_id(&mut ctx.outcome.modified_ids, id.clone());
    }
    let mut filter: BTreeSet<String> = touched_ids.iter().cloned().collect();
    if auto_stitch {
        filter.extend(stitch_and_record(ctx, touched_ids));
    }
    clear_exposed_hidden_ground(ctx, cmd_bytes);
    for item in captured {
        let Some(new_z) = sample_displacement_height_at(
            &ctx.map.blocks,
            item.origin.x,
            item.origin.y,
            Some(&filter),
        ) else {
            continue;
        };
        let dz = new_z - item.old_z;
        if dz.is_finite() && dz.abs() > 1e-6 {
            let next = DVec3::new(item.origin.x, item.origin.y, item.origin.z + dz);
            let props = &mut ctx.map.entities[item.entity_idx].properties;
            insert_origin_ci(props, format_origin(next));
            push_unique_id(
                &mut ctx.outcome.modified_ids,
                ctx.map.entities[item.entity_idx].id.clone(),
            );
        }
    }
}

/// Keeps the hidden solid blocks of a landscape below its ground after someone dug there, because
/// in the game they would be invisible walls and floors: pushes `terrain_seal` down (and extends
/// vertical perimeter `TOOLS/TOOLSSKYBOX` walls to match so the map stays sealed), cuts the blocks
/// inside hills back to what is left of the hill, and removes exposed filling.
pub(crate) fn clear_exposed_hidden_ground(ctx: &mut ExecContext<'_>, cmd_bytes: &[u8]) {
    let exposed = hidden_ground_in_the_way(ctx.map);
    let mut lowest_seal_z: Option<f64> = None;
    let mut split_off = Vec::new();
    for (id, lowered) in exposed {
        if let Some(pos) = ctx.map.blocks.iter().position(|b| b.id == id) {
            let Some(lowered_blk) = lowered else {
                let old = &ctx.map.blocks[pos];
                let is_core = old
                    .name
                    .as_deref()
                    .is_some_and(|n| n.starts_with(HILL_CORE_PREFIX));
                let mut rest = if is_core {
                    trim_hill_core(ctx.map, old).into_iter()
                } else {
                    Vec::new().into_iter()
                };
                if let Some(largest) = rest.next() {
                    ctx.map.blocks[pos] = largest;
                    push_unique_id(&mut ctx.outcome.modified_ids, id);
                } else {
                    ctx.map.blocks.remove(pos);
                    push_unique_id(&mut ctx.outcome.deleted_ids, id);
                }
                split_off.extend(rest);
                continue;
            };
            if let Ok(bb) = lowered_blk.bounds() {
                lowest_seal_z = Some(lowest_seal_z.map_or(bb.min.z, |m| m.min(bb.min.z)));
            }
            ctx.map.blocks[pos] = lowered_blk;
            push_unique_id(&mut ctx.outcome.modified_ids, id);
        }
    }
    add_split_off_cores(ctx, cmd_bytes, split_off);
    let Some(target_min_z) = lowest_seal_z else {
        return;
    };
    let snapped_z = (target_min_z / 16.0).floor() * 16.0;
    for blk in &mut ctx.map.blocks {
        if block_has_displacement(blk)
            || is_skybox_ring_block(blk)
            || blk.faces.is_empty()
            || !blk
                .faces
                .iter()
                .all(|f| f.material.eq_ignore_ascii_case("TOOLS/TOOLSSKYBOX"))
        {
            continue;
        }
        let Ok(bb) = blk.bounds() else { continue };
        let sz = bb.size();
        let is_vertical_wall = sz.z >= 256.0
            && (sz.x <= 256.0 || sz.y <= 256.0)
            && sz.x.max(sz.y) > sz.x.min(sz.y) * 2.0;
        if is_vertical_wall
            && bb.min.z > snapped_z + 1e-3
            && let Ok(mut ext) = Block::from_aabb(
                blk.id.clone(),
                bb.min.with_z(snapped_z),
                bb.max,
                "TOOLS/TOOLSSKYBOX",
            )
        {
            ext.name = blk.name.clone();
            ext.visgroup_ids = blk.visgroup_ids.clone();
            *blk = ext;
            push_unique_id(&mut ctx.outcome.modified_ids, blk.id.clone());
        }
    }
}

/// Inserts further pieces of hill blocks under new ids and unused `vis_core_*` names.
fn add_split_off_cores(ctx: &mut ExecContext<'_>, cmd_bytes: &[u8], pieces: Vec<Block>) {
    if pieces.is_empty() {
        return;
    }
    let map_hash = ctx.map_hash();
    let used: BTreeSet<String> = ctx
        .map
        .blocks
        .iter()
        .filter_map(|b| b.name.clone())
        .collect();
    let mut names = (0..)
        .map(|n| format!("{HILL_CORE_PREFIX}{n}"))
        .filter(|name| !used.contains(name));
    for (i, mut piece) in pieces.into_iter().enumerate() {
        piece.id = ctx.next_id_with_hash('b', &map_hash, cmd_bytes, i as u32);
        piece.name = names.next();
        ctx.outcome.created_ids.push(piece.id.clone());
        ctx.map.blocks.push(piece);
    }
}

pub(crate) fn stitch_and_record(ctx: &mut ExecContext<'_>, touched_ids: &[String]) -> Vec<String> {
    stitch_with(ctx, touched_ids, false)
}

pub(crate) fn stitch_alphas_and_record(
    ctx: &mut ExecContext<'_>,
    touched_ids: &[String],
) -> Vec<String> {
    stitch_with(ctx, touched_ids, true)
}

fn stitch_with(ctx: &mut ExecContext<'_>, touched_ids: &[String], alpha_only: bool) -> Vec<String> {
    let touched_set: BTreeSet<&str> = touched_ids.iter().map(String::as_str).collect();
    let boxes: Vec<_> = ctx
        .map
        .blocks
        .iter()
        .filter(|b| touched_set.contains(b.id.as_str()) && block_has_displacement(b))
        .filter_map(|b| block_aabb_fast(b).map(|(lo, hi)| (lo.truncate(), hi.truncate())))
        .collect();
    let check: Vec<usize> = ctx
        .map
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, b)| {
            block_has_displacement(b)
                && (touched_set.contains(b.id.as_str())
                    || block_aabb_fast(b).is_some_and(|(lo, hi)| xy_overlaps_any(lo, hi, &boxes)))
        })
        .map(|(i, _)| i)
        .collect();
    let before: Vec<Hash> = check
        .iter()
        .map(|&bi| hash_block_disps(&ctx.map.blocks[bi]))
        .collect();
    let moved = with_local_disp_blocks(&mut ctx.map.blocks, &check, |local| {
        if alpha_only {
            stitch_displacement_alphas(local, touched_ids)
        } else {
            stitch_displacement_seams(local, touched_ids)
        }
    });
    if moved == 0 {
        return Vec::new();
    }
    let mut modified = Vec::new();
    for (bi, prev) in check.into_iter().zip(before) {
        if hash_block_disps(&ctx.map.blocks[bi]) != prev {
            let id = ctx.map.blocks[bi].id.clone();
            push_unique_id(&mut ctx.outcome.modified_ids, id.clone());
            modified.push(id);
        }
    }
    modified
}

pub(crate) fn capture_reground(
    map: &Map,
    xy_box: (DVec2, DVec2),
    target_ids: &[String],
) -> Vec<CapturedEntity> {
    let (bmin, bmax) = xy_box;
    let eligible: Vec<(usize, DVec3)> = map
        .entities
        .iter()
        .enumerate()
        .filter(|(_, e)| e.blocks.is_empty())
        .filter_map(|(ei, e)| {
            let o = e.origin()?;
            (o.x >= bmin.x && o.x <= bmax.x && o.y >= bmin.y && o.y <= bmax.y).then_some((ei, o))
        })
        .collect();
    if eligible.is_empty() {
        return Vec::new();
    }
    let (mut emin, mut emax) = (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY));
    for &(_, p) in &eligible {
        emin = emin.min(p.truncate());
        emax = emax.max(p.truncate());
    }
    let restrict: Option<BTreeSet<&str>> =
        (!target_ids.is_empty()).then(|| target_ids.iter().map(String::as_str).collect());
    let filter: BTreeSet<String> = map
        .blocks
        .iter()
        .filter(|b| {
            block_has_displacement(b)
                && restrict.as_ref().is_none_or(|s| s.contains(b.id.as_str()))
                && block_aabb_fast(b)
                    .is_some_and(|(lo, hi)| xy_overlaps_any(lo, hi, &[(emin, emax)]))
        })
        .map(|b| b.id.clone())
        .collect();
    if filter.is_empty() {
        return Vec::new();
    }
    eligible
        .into_iter()
        .filter_map(|(entity_idx, origin)| {
            let old_z =
                sample_displacement_height_at(&map.blocks, origin.x, origin.y, Some(&filter))?;
            ((origin.z - old_z).abs() <= REGROUND_MAX_VERT_DIST_HU).then_some(CapturedEntity {
                entity_idx,
                origin,
                old_z,
            })
        })
        .collect()
}

pub(crate) fn local_disp_indices(blocks: &[Block], xy_box: (DVec2, DVec2)) -> Vec<usize> {
    blocks
        .iter()
        .enumerate()
        .filter(|(_, b)| {
            block_has_displacement(b)
                && block_aabb_fast(b).is_some_and(|(lo, hi)| xy_overlaps_any(lo, hi, &[xy_box]))
        })
        .map(|(i, _)| i)
        .collect()
}

pub(crate) fn with_local_disp_blocks<R>(
    blocks: &mut [Block],
    indices: &[usize],
    f: impl FnOnce(&mut [Block]) -> R,
) -> R {
    let dummy = || Block {
        id: String::new(),
        name: None,
        faces: Vec::new(),
        visgroup_ids: Vec::new(),
        vmf_solid_id: None,
        editor_meta: None,
    };
    let mut local: Vec<Block> = indices
        .iter()
        .map(|&i| std::mem::replace(&mut blocks[i], dummy()))
        .collect();
    let out = f(&mut local);
    for (&i, blk) in indices.iter().zip(local) {
        blocks[i] = blk;
    }
    out
}

pub(crate) fn union_xy_bounds(blocks: &[Block], target_ids: &[String]) -> Option<(DVec2, DVec2)> {
    let set: BTreeSet<&str> = target_ids.iter().map(String::as_str).collect();
    let (mut mn, mut mx, mut any) = (
        DVec2::splat(f64::INFINITY),
        DVec2::splat(f64::NEG_INFINITY),
        false,
    );
    for b in blocks
        .iter()
        .filter(|b| set.contains(b.id.as_str()) && block_has_displacement(b))
    {
        if let Some((lo, hi)) = block_aabb_fast(b) {
            mn = mn.min(lo.truncate());
            mx = mx.max(hi.truncate());
            any = true;
        }
    }
    let pad = DVec2::splat(SEAM_NEIGHBOR_PAD_HU);
    any.then_some((mn - pad, mx + pad))
}

fn hash_block_disps(block: &Block) -> Hash {
    let mut h = Hasher::new();
    for face in &block.faces {
        if let Some(d) = &face.displacement {
            h.update(&[1]);
            d.content_hash_into(&mut |b| {
                h.update(b);
            });
        } else {
            h.update(&[0]);
        }
    }
    h.finalize()
}

fn insert_origin_ci(props: &mut BTreeMap<String, String>, value: String) {
    let key = props
        .keys()
        .find(|k| k.eq_ignore_ascii_case("origin"))
        .cloned()
        .unwrap_or_else(|| "origin".to_string());
    props.retain(|k, _| k == &key || !k.eq_ignore_ascii_case("origin"));
    props.insert(key, value);
}

fn xy_overlaps_any(lo: DVec3, hi: DVec3, boxes: &[(DVec2, DVec2)]) -> bool {
    let p = SEAM_NEIGHBOR_PAD_HU;
    boxes
        .iter()
        .any(|&(a, b)| hi.x + p >= a.x && lo.x - p <= b.x && hi.y + p >= a.y && lo.y - p <= b.y)
}

fn block_aabb_fast(block: &Block) -> Option<(DVec3, DVec3)> {
    if block.faces.len() == 6 {
        let (mut min, mut max) = ([None; 3], [None; 3]);
        for f in &block.faces {
            let n = f.plane.normal;
            let (ax, ay, az) = (n.x.abs(), n.y.abs(), n.z.abs());
            let slot = if ax > 1.0 - 1e-6 && ay < 1e-6 && az < 1e-6 {
                (0, n.x < 0.0)
            } else if ay > 1.0 - 1e-6 && ax < 1e-6 && az < 1e-6 {
                (1, n.y < 0.0)
            } else if az > 1.0 - 1e-6 && ax < 1e-6 && ay < 1e-6 {
                (2, n.z < 0.0)
            } else {
                return block.bounds().ok().map(|b| (b.min, b.max));
            };
            if slot.1 {
                min[slot.0] = Some(-f.plane.distance);
            } else {
                max[slot.0] = Some(f.plane.distance);
            }
        }
        if let (Some(x0), Some(y0), Some(z0), Some(x1), Some(y1), Some(z1)) =
            (min[0], min[1], min[2], max[0], max[1], max[2])
        {
            return Some((DVec3::new(x0, y0, z0), DVec3::new(x1, y1, z1)));
        }
    }
    block.bounds().ok().map(|b| (b.min, b.max))
}
