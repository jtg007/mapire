//! Blockout-to-Model Replacement & Opening-Preserving 16-HU Auto-VIS-Sealer.
//!
//! Converts each selected blockout `Block` **individually** inward onto the 16-HU VIS grid
//! (or 8-HU playerclip grid) so multi-brush door/hangar-gate frames remain 100% open & drivable
//! while solid walls retain watertight `worldspawn` `TOOLS/TOOLSNODRAW` VIS-sealer cores.
//! Zero filesystem access, zero `unsafe`, zero raw stdlib float trig.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::csg::block_min_thickness_hu;
use crate::geometry::Plane;
use crate::model::{Block, Face, Map};
use crate::mprefab::{
    MPREFAB_ROLE_PLAYERCLIP_CORE, MPREFAB_ROLE_VIS_SEALER, MprefabManifest, MprefabPlacementConfig,
    MprefabPlacementOutput, build_mprefab_placement, mprefab_editor_meta,
};

pub const DEFAULT_VIS_SEALER_INSET_HU: f64 = 16.0;
pub const VIS_SEALER_GRID_HU: f64 = 16.0;
pub const PLAYERCLIP_SEALER_GRID_HU: f64 = 8.0;

const AXIS_ALIGN_DOT: f64 = 0.9995;
const GRID_SNAP_EPS: f64 = 1e-4;
const MAX_INSET_HU: f64 = 256.0;
const TOOL_NODRAW: &str = "TOOLS/TOOLSNODRAW";
const TOOL_PLAYERCLIP: &str = "TOOLS/TOOLSPLAYERCLIP";

/// Disposition for original blockout brushes when replacing them with an `.mprefab` model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockoutSealerMode {
    WorldspawnVisNodraw,
    PlayerclipCore,
    RemoveBlockout,
}

/// Complete pure-domain plan for replacing blockout brushes with an `.mprefab` instance.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockoutReplacePlan {
    pub placement: MprefabPlacementOutput,
    pub removed_block_ids: Vec<String>,
    pub sealer_blocks: Vec<Block>,
    pub pruned_thin_block_ids: Vec<String>,
    pub anchor_hu: [f64; 3],
    pub mode: BlockoutSealerMode,
    pub inset_hu: f64,
}

/// Computes deterministic `(bounds_min, bounds_max, floor_center_anchor_hu)` for `blocks`,
/// where `floor_center_anchor_hu = ((min_x + max_x) / 2, (min_y + max_y) / 2, min_z)`.
pub fn compute_blockout_bounds_and_anchor_hu(
    blocks: &[&Block],
) -> Option<([f64; 3], [f64; 3], [f64; 3])> {
    if blocks.is_empty() {
        return None;
    }
    let (mut min_x, mut min_y, mut min_z) = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let (mut max_x, mut max_y, mut max_z) =
        (f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut any = false;
    for blk in blocks {
        let Ok(bb) = blk.bounds() else { continue };
        min_x = min_x.min(bb.min.x);
        min_y = min_y.min(bb.min.y);
        min_z = min_z.min(bb.min.z);
        max_x = max_x.max(bb.max.x);
        max_y = max_y.max(bb.max.y);
        max_z = max_z.max(bb.max.z);
        any = true;
    }
    if !any {
        return None;
    }
    let bmin = [round4(min_x), round4(min_y), round4(min_z)];
    let bmax = [round4(max_x), round4(max_y), round4(max_z)];
    let anchor = [
        round4(0.5 * (min_x + max_x)),
        round4(0.5 * (min_y + max_y)),
        round4(min_z),
    ];
    Some((bmin, bmax, anchor))
}

/// Converts one blockout `Block` into an inward-inset, grid-snapped VIS-sealer or playerclip core.
///
/// Uses `omni-map`'s half-space sign convention (`normal.dot(p) <= distance`), so decreasing
/// `distance` always moves every plane strictly inward for both positive and negative normals.
/// Thin decorative trims whose resulting solid falls below `min_thick` return `None`.
pub fn convert_block_to_sealer(
    block: &Block,
    mode: BlockoutSealerMode,
    inset_hu: f64,
    new_id: impl Into<String>,
) -> Option<Block> {
    let (grid_hu, min_thick, material, label, role) = match mode {
        BlockoutSealerMode::RemoveBlockout => return None,
        BlockoutSealerMode::WorldspawnVisNodraw => (
            VIS_SEALER_GRID_HU,
            VIS_SEALER_GRID_HU,
            TOOL_NODRAW,
            "VIS Sealer",
            MPREFAB_ROLE_VIS_SEALER,
        ),
        BlockoutSealerMode::PlayerclipCore => (
            PLAYERCLIP_SEALER_GRID_HU,
            PLAYERCLIP_SEALER_GRID_HU,
            TOOL_PLAYERCLIP,
            "Playerclip Core",
            MPREFAB_ROLE_PLAYERCLIP_CORE,
        ),
    };
    let inset = if inset_hu.is_finite() {
        inset_hu.clamp(0.0, MAX_INSET_HU)
    } else {
        DEFAULT_VIS_SEALER_INSET_HU
    };

    let orig_bounds = block.bounds().ok()?;
    if orig_bounds.size().min_element() + 1e-3 < min_thick {
        return None;
    }

    let mut new_faces = Vec::with_capacity(block.faces.len());
    for face in &block.faces {
        let normal = face.plane.normalized_normal().ok()?;
        let norm_len = face.plane.normal.length();
        let mut dist_in = face.plane.distance / norm_len - inset;
        if normal.abs().max_element() >= AXIS_ALIGN_DOT {
            dist_in = ((dist_in + GRID_SNAP_EPS) / grid_hu).floor() * grid_hu;
        }
        let plane = Plane {
            normal,
            distance: round4(dist_in),
        };
        // Face::new assigns world-aligned Valve220 UV axes with u_scale = v_scale = 0.25.
        new_faces.push(Face::new(plane, material));
    }

    let candidate = Block {
        id: new_id.into(),
        name: Some(label.to_owned()),
        faces: new_faces,
        visgroup_ids: Vec::new(),
        vmf_solid_id: None,
        editor_meta: Some(mprefab_editor_meta("", "", role, None)),
    };
    let rec = candidate.reconstruct().ok()?;
    if rec.faces.len() < 4 {
        return None;
    }
    let metrics = candidate.validate().ok()?;
    if metrics.volume < min_thick * min_thick * min_thick - 1.0 {
        return None;
    }
    if rec.bounds.size().min_element() < min_thick - 0.01 {
        return None;
    }
    let actual_min_t = block_min_thickness_hu(&candidate).ok()?;
    if actual_min_t < min_thick - 0.01 {
        return None;
    }
    Some(candidate)
}

/// Plans atomic replacement of selected blockout brushes with an `.mprefab` placement and
/// optional opening-preserving VIS sealers or playerclip cores.
///
/// Automatically disables duplicate manifest `vis_blockers` when
/// `mode == BlockoutSealerMode::WorldspawnVisNodraw`.
#[allow(clippy::too_many_arguments)]
pub fn plan_blockout_replace(
    map: &Map,
    block_ids: &[String],
    manifest: &MprefabManifest,
    source_sha256: Option<&str>,
    mode: BlockoutSealerMode,
    inset_hu: f64,
    yaw_deg: f64,
    scale: f64,
    bundle_path_hint: &str,
    inst_id: &str,
    mut alloc_ids: impl FnMut() -> String,
) -> Result<BlockoutReplacePlan, String> {
    let by_id: BTreeMap<&str, &Block> = map.blocks.iter().map(|b| (b.id.as_str(), b)).collect();
    let mut seen = BTreeSet::new();
    let mut selected = Vec::new();
    let mut removed_block_ids = Vec::new();
    for id in block_ids {
        if seen.insert(id.as_str())
            && let Some(&blk) = by_id.get(id.as_str())
        {
            selected.push(blk);
            removed_block_ids.push(blk.id.clone());
        }
    }
    if selected.is_empty() {
        return Err("No matching blockout block IDs found in map".to_owned());
    }
    let (_, _, anchor_hu) = compute_blockout_bounds_and_anchor_hu(&selected)
        .ok_or_else(|| "Selected blockout brushes have degenerate bounds".to_owned())?;

    let eff_inset = if inset_hu.is_finite() {
        inset_hu.clamp(0.0, MAX_INSET_HU)
    } else {
        DEFAULT_VIS_SEALER_INSET_HU
    };
    let placement_cfg = MprefabPlacementConfig {
        origin_hu: anchor_hu,
        yaw_deg,
        scale,
        emit_vis_blockers: mode != BlockoutSealerMode::WorldspawnVisNodraw,
        emit_zones: true,
        bundle_path_hint: bundle_path_hint.to_owned(),
    };
    let placement = build_mprefab_placement(manifest, inst_id, &placement_cfg, source_sha256)?;

    let mut sealer_blocks = Vec::new();
    let mut pruned_thin_block_ids = Vec::new();
    if mode != BlockoutSealerMode::RemoveBlockout {
        let role = match mode {
            BlockoutSealerMode::WorldspawnVisNodraw => MPREFAB_ROLE_VIS_SEALER,
            BlockoutSealerMode::PlayerclipCore => MPREFAB_ROLE_PLAYERCLIP_CORE,
            BlockoutSealerMode::RemoveBlockout => unreachable!(),
        };
        for blk in &selected {
            match convert_block_to_sealer(blk, mode, eff_inset, "") {
                Some(mut sealer) => {
                    sealer.id = alloc_ids();
                    sealer.editor_meta = Some(mprefab_editor_meta(
                        &manifest.asset_id,
                        inst_id,
                        role,
                        source_sha256,
                    ));
                    sealer_blocks.push(sealer);
                }
                None => pruned_thin_block_ids.push(blk.id.clone()),
            }
        }
    }

    Ok(BlockoutReplacePlan {
        placement,
        removed_block_ids,
        sealer_blocks,
        pruned_thin_block_ids,
        anchor_hu,
        mode,
        inset_hu: eff_inset,
    })
}

fn round4(v: f64) -> f64 {
    let r = (v * 10_000.0).round() / 10_000.0;
    if r.abs() < 1e-9 { 0.0 } else { r }
}
