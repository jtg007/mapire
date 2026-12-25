//! Coherent structural-grid snapping and perimeter skybox wall sealing helpers for `guardian`
//! and landscape/river lowering workflows (`Paket 5.2` / `5.3` / `8.2`).

use std::collections::{BTreeMap, BTreeSet};

use omni_commands::{BlockSpec, Command, PositionSpec};
use omni_map::{
    Aabb, Block, Map, block_has_displacement, is_skybox_ring_block, snap_block_vertices_to_grid,
};

const CONTACT_EPS: f64 = 1e-3;
const OVERLAP_EPS: f64 = 1e-3;
const SKY_WALL_MIN_HEIGHT_HU: f64 = 256.0;

/// Emits `Delete` + `Block` commands extending any perimeter `TOOLS/TOOLSSKYBOX` vertical walls
/// (`starter_sky_west/east/south/north` or outer skybox perimeter walls) down to `target_min_z`
/// whenever a lowered `terrain_seal` would otherwise open a perimeter gap into the void.
pub fn extend_starter_sky_walls_down_cmds(map: &Map, target_min_z: f64) -> Vec<Command> {
    if !target_min_z.is_finite() {
        return Vec::new();
    }
    let snapped_z = (target_min_z / 16.0).floor() * 16.0;
    let mut cmds = Vec::new();
    for blk in &map.blocks {
        if block_has_displacement(blk) || is_skybox_ring_block(blk) || !is_skybox_only_block(blk) {
            continue;
        }
        let Ok(bb) = blk.bounds() else {
            continue;
        };
        let sz = bb.size();
        // Vertical perimeter skybox walls are tall (`>= 256 HU`) and thin along one horizontal axis
        // (unlike the horizontal sky ceiling slab).
        let is_vertical_wall = sz.z >= SKY_WALL_MIN_HEIGHT_HU
            && (sz.x <= 256.0 || sz.y <= 256.0)
            && sz.x.max(sz.y) > sz.x.min(sz.y) * 2.0;
        if !is_vertical_wall || bb.min.z <= snapped_z + CONTACT_EPS {
            continue;
        }
        cmds.push(Command::Delete {
            target: blk.id.clone(),
        });
        cmds.push(Command::Block {
            name: blk.name.clone(),
            shape: BlockSpec::Bounds {
                min: PositionSpec::absolute(bb.min.x, bb.min.y, snapped_z),
                max: PositionSpec::absolute(bb.max.x, bb.max.y, bb.max.z),
                material: Some("TOOLS/TOOLSSKYBOX".to_owned()),
            },
        });
    }
    cmds
}

/// Filters candidate structural grid snaps to a maximal coherent subset that:
/// 1. never collapses a brush into a degenerate/`MicroSolid`,
/// 2. keeps clean 4/8-HU trim intact when the same batch ties it to `func_detail`,
/// 3. never introduces a new solid overlap with any other solid block (evaluating peers at their
///    post-snap AABBs so abutting 8-HU wall pieces around stamped openings snap in lockstep), and
/// 4. never tears open a flush-contact seam against an abutting solid block.
pub(crate) fn select_coherent_snap_targets(
    map: &Map,
    candidates: &BTreeMap<String, u32>,
    detail_block_ids: &BTreeSet<String>,
) -> Vec<(String, u32)> {
    let existing_world: BTreeMap<&str, &Block> =
        map.blocks.iter().map(|b| (b.id.as_str(), b)).collect();

    let mut probed: BTreeMap<String, (u32, Aabb, Aabb)> = BTreeMap::new();
    for (bid, &grid_hu) in candidates {
        if grid_hu == 0 {
            continue;
        }
        let Some(&blk) = existing_world.get(bid.as_str()) else {
            continue;
        };
        if detail_block_ids.contains(bid) && block_on_fine_grid(blk, 4.0) {
            continue;
        }
        let Ok(orig_bb) = blk.bounds() else {
            continue;
        };
        let mut probe = blk.clone();
        if !matches!(
            snap_block_vertices_to_grid(&mut probe, f64::from(grid_hu), &[]),
            Ok(moved) if moved > 0
        ) {
            continue;
        }
        let Ok(snap_bb) = probe.bounds() else {
            continue;
        };
        probed.insert(bid.clone(), (grid_hu, orig_bb, snap_bb));
    }

    if probed.is_empty() {
        return Vec::new();
    }

    // Collect solid peers (worldspawn + solid brush entities, skipping non-solid tool/trigger/clip
    // volumes so invisible triggers/nodraw restrictions never block snapping real walls).
    let solids: Vec<(String, Aabb)> = map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| e.blocks.iter()))
        .filter(|b| !is_non_solid_volume_block(b))
        .filter_map(|b| b.bounds().ok().map(|bb| (b.id.clone(), bb)))
        .collect();

    loop {
        let mut to_drop = Vec::new();
        for (bid, &(_, orig_bb, snap_bb)) in &probed {
            let conflicts = solids.iter().any(|(other_id, other_orig)| {
                if other_id == bid {
                    return false;
                }
                let other_after = probed.get(other_id).map_or(*other_orig, |&(_, _, sbb)| sbb);
                let new_overlap = !strictly_overlaps(&orig_bb, other_orig)
                    && strictly_overlaps(&snap_bb, &other_after);
                let seam_torn =
                    shared_flush_face_torn(&orig_bb, other_orig, &snap_bb, &other_after);
                new_overlap || seam_torn
            });
            if conflicts {
                to_drop.push(bid.clone());
            }
        }
        if to_drop.is_empty() {
            break;
        }
        for bid in to_drop {
            probed.remove(&bid);
        }
    }

    probed
        .into_iter()
        .map(|(bid, (grid_hu, _, _))| (bid, grid_hu))
        .collect()
}

pub(crate) fn block_on_fine_grid(block: &Block, step: f64) -> bool {
    let Ok((verts, _)) = block.unique_vertices_and_edges() else {
        return false;
    };
    !verts.is_empty()
        && verts.iter().all(|v| {
            [v.x, v.y, v.z]
                .into_iter()
                .all(|c| (c - (c / step).round() * step).abs() <= CONTACT_EPS)
        })
}

pub(crate) fn is_skybox_only_block(blk: &Block) -> bool {
    !blk.faces.is_empty()
        && blk
            .faces
            .iter()
            .all(|f| f.material.to_ascii_lowercase().contains("toolsskybox"))
}

fn is_non_solid_volume_block(blk: &Block) -> bool {
    !blk.faces.is_empty()
        && blk.faces.iter().all(|f| {
            let m = f.material.to_ascii_lowercase();
            m.contains("toolstrigger")
                || m.contains("toolsnodraw")
                || m.contains("toolsclip")
                || m.contains("toolsplayerclip")
                || m.contains("toolsnpcclip")
                || m.contains("toolsblockbullets")
                || m.contains("toolshint")
                || m.contains("toolsskip")
                || m.contains("toolsskybox")
                || m.contains("toolsinvisible")
        })
}

fn strictly_overlaps(a: &Aabb, b: &Aabb) -> bool {
    a.min.x < b.max.x - OVERLAP_EPS
        && a.max.x > b.min.x + OVERLAP_EPS
        && a.min.y < b.max.y - OVERLAP_EPS
        && a.max.y > b.min.y + OVERLAP_EPS
        && a.min.z < b.max.z - OVERLAP_EPS
        && a.max.z > b.min.z + OVERLAP_EPS
}

/// Returns `true` if `orig_a` and `orig_b` touched flush along an axial face with overlapping
/// perpendicular area, and snapping `a -> after_a`, `b -> after_b` pulled them apart into a gap.
fn shared_flush_face_torn(orig_a: &Aabb, orig_b: &Aabb, after_a: &Aabb, after_b: &Aabb) -> bool {
    let checks = [
        (
            (orig_a.max.x - orig_b.min.x).abs() <= CONTACT_EPS,
            after_b.min.x - after_a.max.x > CONTACT_EPS,
            orig_a.min.y < orig_b.max.y - OVERLAP_EPS
                && orig_a.max.y > orig_b.min.y + OVERLAP_EPS
                && orig_a.min.z < orig_b.max.z - OVERLAP_EPS
                && orig_a.max.z > orig_b.min.z + OVERLAP_EPS,
        ),
        (
            (orig_b.max.x - orig_a.min.x).abs() <= CONTACT_EPS,
            after_a.min.x - after_b.max.x > CONTACT_EPS,
            orig_a.min.y < orig_b.max.y - OVERLAP_EPS
                && orig_a.max.y > orig_b.min.y + OVERLAP_EPS
                && orig_a.min.z < orig_b.max.z - OVERLAP_EPS
                && orig_a.max.z > orig_b.min.z + OVERLAP_EPS,
        ),
        (
            (orig_a.max.y - orig_b.min.y).abs() <= CONTACT_EPS,
            after_b.min.y - after_a.max.y > CONTACT_EPS,
            orig_a.min.x < orig_b.max.x - OVERLAP_EPS
                && orig_a.max.x > orig_b.min.x + OVERLAP_EPS
                && orig_a.min.z < orig_b.max.z - OVERLAP_EPS
                && orig_a.max.z > orig_b.min.z + OVERLAP_EPS,
        ),
        (
            (orig_b.max.y - orig_a.min.y).abs() <= CONTACT_EPS,
            after_a.min.y - after_b.max.y > CONTACT_EPS,
            orig_a.min.x < orig_b.max.x - OVERLAP_EPS
                && orig_a.max.x > orig_b.min.x + OVERLAP_EPS
                && orig_a.min.z < orig_b.max.z - OVERLAP_EPS
                && orig_a.max.z > orig_b.min.z + OVERLAP_EPS,
        ),
        (
            (orig_a.max.z - orig_b.min.z).abs() <= CONTACT_EPS,
            after_b.min.z - after_a.max.z > CONTACT_EPS,
            orig_a.min.x < orig_b.max.x - OVERLAP_EPS
                && orig_a.max.x > orig_b.min.x + OVERLAP_EPS
                && orig_a.min.y < orig_b.max.y - OVERLAP_EPS
                && orig_a.max.y > orig_b.min.y + OVERLAP_EPS,
        ),
        (
            (orig_b.max.z - orig_a.min.z).abs() <= CONTACT_EPS,
            after_a.min.z - after_b.max.z > CONTACT_EPS,
            orig_a.min.x < orig_b.max.x - OVERLAP_EPS
                && orig_a.max.x > orig_b.min.x + OVERLAP_EPS
                && orig_a.min.y < orig_b.max.y - OVERLAP_EPS
                && orig_a.max.y > orig_b.min.y + OVERLAP_EPS,
        ),
    ];
    checks
        .into_iter()
        .any(|(was_flush, now_gapped, perp_overlap)| was_flush && perp_overlap && now_gapped)
}
