use std::collections::BTreeMap;
use std::sync::Arc;

use omni_map::{Block, DisplacementGrid, Map};

/// Deduplicates `Arc<DisplacementGrid>` references across `current`, `undo_stack`, and `redo_stack`
/// using pointer identity first and `blake3` content hashes for distinct pointers.
///
/// Caller must keep the original `Arc<Map>` snapshots alive for the duration of this call so
/// pointer addresses remain unique and valid as keys.
pub(crate) fn extract_disp_pool(
    current: &mut Map,
    undo_stack: &mut [Map],
    redo_stack: &mut [Map],
) -> (Vec<DisplacementGrid>, Vec<[usize; 5]>) {
    let mut ptr_to_pool = BTreeMap::new();
    let mut hash_to_pool: BTreeMap<[u8; 32], usize> = BTreeMap::new();
    let mut disp_pool = Vec::new();
    let mut disp_refs = Vec::new();
    let mut pool_map = |snap_idx: usize, map: &mut Map| {
        pool_blocks(
            snap_idx,
            0,
            &mut map.blocks,
            &mut ptr_to_pool,
            &mut hash_to_pool,
            &mut disp_pool,
            &mut disp_refs,
        );
        for (eidx, entity) in map.entities.iter_mut().enumerate() {
            pool_blocks(
                snap_idx,
                eidx + 1,
                &mut entity.blocks,
                &mut ptr_to_pool,
                &mut hash_to_pool,
                &mut disp_pool,
                &mut disp_refs,
            );
        }
    };
    pool_map(0, current);
    for (i, map) in undo_stack.iter_mut().enumerate() {
        pool_map(1 + i, map);
    }
    let redo_base = 1 + undo_stack.len();
    for (i, map) in redo_stack.iter_mut().enumerate() {
        pool_map(redo_base + i, map);
    }
    (disp_pool, disp_refs)
}

fn pool_blocks(
    snap_idx: usize,
    owner_slot: usize,
    blocks: &mut [Block],
    ptr_to_pool: &mut BTreeMap<usize, usize>,
    hash_to_pool: &mut BTreeMap<[u8; 32], usize>,
    disp_pool: &mut Vec<DisplacementGrid>,
    disp_refs: &mut Vec<[usize; 5]>,
) {
    for (bidx, block) in blocks.iter_mut().enumerate() {
        for (fidx, face) in block.faces.iter_mut().enumerate() {
            let Some(arc) = face.displacement.take() else {
                continue;
            };
            let ptr = Arc::as_ptr(&arc) as usize;
            let pool_idx = if let Some(&idx) = ptr_to_pool.get(&ptr) {
                idx
            } else {
                let mut h = blake3::Hasher::new();
                arc.content_hash_into(&mut |b| {
                    h.update(b);
                });
                let digest = *h.finalize().as_bytes();
                let idx = if let Some(&existing) = hash_to_pool.get(&digest) {
                    existing
                } else {
                    let next = disp_pool.len();
                    disp_pool.push((*arc).clone());
                    hash_to_pool.insert(digest, next);
                    next
                };
                ptr_to_pool.insert(ptr, idx);
                idx
            };
            disp_refs.push([snap_idx, owner_slot, bidx, fidx, pool_idx]);
        }
    }
}

/// Restores pooled `Arc<DisplacementGrid>` references onto snapshots before canonicalization.
pub(crate) fn restore_disp_pool<E: serde::de::Error>(
    current: &mut Map,
    undo_stack: &mut [Map],
    redo_stack: &mut [Map],
    disp_pool: Vec<DisplacementGrid>,
    disp_refs: Vec<[usize; 5]>,
) -> Result<(), E> {
    if disp_pool.is_empty() && disp_refs.is_empty() {
        return Ok(());
    }
    let pool: Vec<Arc<DisplacementGrid>> = disp_pool.into_iter().map(Arc::new).collect();
    let undo_len = undo_stack.len();
    for [snap_idx, owner_slot, bidx, fidx, pool_idx] in disp_refs {
        let grid = pool
            .get(pool_idx)
            .ok_or_else(|| E::custom(format!("invalid disp_pool index {pool_idx}")))?;
        let map = if snap_idx == 0 {
            &mut *current
        } else if snap_idx <= undo_len {
            &mut undo_stack[snap_idx - 1]
        } else {
            let ri = snap_idx - 1 - undo_len;
            redo_stack
                .get_mut(ri)
                .ok_or_else(|| E::custom(format!("invalid disp snapshot index {snap_idx}")))?
        };
        let blocks = if owner_slot == 0 {
            &mut map.blocks
        } else {
            let ent = map
                .entities
                .get_mut(owner_slot - 1)
                .ok_or_else(|| E::custom(format!("invalid disp entity slot {owner_slot}")))?;
            &mut ent.blocks
        };
        let face = blocks
            .get_mut(bidx)
            .and_then(|b| b.faces.get_mut(fidx))
            .ok_or_else(|| E::custom(format!("invalid disp face ref ({bidx}, {fidx})")))?;
        face.displacement = Some(Arc::clone(grid));
    }
    Ok(())
}
