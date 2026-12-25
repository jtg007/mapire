//! Non-destructive Propper++ source brush backup and restoration contract.
//!
//! Stores converted world brushes in anchor-local coordinates so a `prop_static` produced from
//! brushwork can be moved, rotated, and later converted back to exact editable `Block` solids.
//! Zero filesystem access, zero `unsafe`, zero raw stdlib float trig (`glam` `libm` only).

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::blockout_vis_sealer::compute_blockout_bounds_and_anchor_hu;
use crate::csg::block_has_displacement;
use crate::empires_rules::four_tier_fade_distances;
use crate::model::{Block, Entity, format_origin};
use crate::mprefab::{
    MAX_STUDIOHDR_MODELNAME_LEN, normalize_mprefab_posix_path, validate_mprefab_asset_id,
};
use crate::prop_scaling::{PROPPER_BRUSH_COUNT_KEY, PROPPER_ID_KEY, PROPPER_SHA256_KEY};

pub const PROPPER_BACKUP_SCHEMA_VERSION: u32 = 1;

const ANGLE_EPS_DEG: f64 = 1e-9;
const DEFAULT_PROPPER_RADIUS_HU: f64 = 256.0;

/// Collision compilation mode recorded inside a Propper++ source backup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PropperCollisionMode {
    PerBrushConvexHulls,
    AutoConvex,
    Nonsolid,
}

/// Non-destructive anchor-local backup of the source brushes baked into a Propper++ `prop_static`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PropperSourceBackup {
    pub schema_version: u32,
    pub prop_id: String,
    pub model_path: String,
    pub surfaceprop: String,
    pub collision_mode: PropperCollisionMode,
    pub anchor_hu: [f64; 3],
    pub blocks_local: Vec<Block>,
}

/// Builds an anchor-local [`PropperSourceBackup`] from one or more valid convex source blocks.
///
/// Uses [`compute_blockout_bounds_and_anchor_hu`] so the anchor matches the floor-center of the
/// selection (`((min_x + max_x) / 2, (min_y + max_y) / 2, min_z)`), and clears VMF numeric IDs on
/// cloned local blocks so future restoration never collides with original `info_overlay` faces.
pub fn build_propper_backup(
    prop_id: &str,
    model_path: &str,
    surfaceprop: &str,
    collision_mode: PropperCollisionMode,
    source_blocks: &[&Block],
) -> Result<PropperSourceBackup, String> {
    let clean_id = validate_mprefab_asset_id(prop_id)?;
    let clean_model = normalize_mprefab_posix_path(model_path)?;
    if !clean_model.is_ascii() || clean_model.len() > MAX_STUDIOHDR_MODELNAME_LEN {
        return Err(format!(
            "Propper model path '{clean_model}' exceeds {MAX_STUDIOHDR_MODELNAME_LEN}-byte ASCII studiohdr_t.name[64] limit"
        ));
    }
    if source_blocks.is_empty() {
        return Err("Propper backup requires at least one source block".to_owned());
    }

    for blk in source_blocks {
        if block_has_displacement(blk) {
            return Err(format!(
                "Source block '{}' contains a displacement face; displacements cannot be Propper++-baked into flat static props",
                blk.id
            ));
        }
        let metrics = blk
            .validate()
            .map_err(|err| format!("Source block '{}' is invalid: {err}", blk.id))?;
        if metrics.is_micro {
            return Err(format!(
                "Source block '{}' is a degenerate micro-solid (volume {:.3} HU^3)",
                blk.id, metrics.volume
            ));
        }
    }

    let (_, _, anchor_hu) = compute_blockout_bounds_and_anchor_hu(source_blocks)
        .ok_or_else(|| "Selected source blocks have degenerate bounds".to_owned())?;
    let neg_anchor = -DVec3::from_array(anchor_hu);

    let mut blocks_local = Vec::with_capacity(source_blocks.len());
    for blk in source_blocks {
        let mut cloned = (*blk).clone();
        cloned.clear_vmf_ids();
        cloned.translate(neg_anchor);
        blocks_local.push(cloned);
    }

    let clean_surfaceprop = {
        let s = surfaceprop.trim().to_ascii_lowercase();
        if s.is_empty() {
            "concrete".to_owned()
        } else {
            s
        }
    };

    Ok(PropperSourceBackup {
        schema_version: PROPPER_BACKUP_SCHEMA_VERSION,
        prop_id: clean_id,
        model_path: clean_model,
        surfaceprop: clean_surfaceprop,
        collision_mode,
        anchor_hu,
        blocks_local,
    })
}

/// Restores editable world-space [`Block`]s from `backup` positioned at `origin_hu` and rotated
/// by Source Euler `angles_pyr_deg` (`[pitch, yaw, roll]`) using `glam` (`libm`).
///
/// Rotation order matches `omni-map` (`array_clone.rs` & `ops.rs`): roll (X), pitch (Y), yaw (Z),
/// equivalent to `Rz(yaw) * Ry(pitch) * Rx(roll)`.
pub fn restore_propper_blocks_world(
    backup: &PropperSourceBackup,
    origin_hu: [f64; 3],
    angles_pyr_deg: [f64; 3],
    mut alloc_id: impl FnMut() -> String,
) -> Vec<Block> {
    let origin = DVec3::from_array(origin_hu);
    let [pitch, yaw, roll] = angles_pyr_deg;
    let angles_ok = pitch.is_finite() && yaw.is_finite() && roll.is_finite();
    let origin_ok = origin.is_finite();

    let mut restored = Vec::with_capacity(backup.blocks_local.len());
    for src in &backup.blocks_local {
        let mut blk = src.clone();
        blk.clear_vmf_ids();
        blk.id = alloc_id();
        if angles_ok {
            for (axis, deg) in [(DVec3::X, roll), (DVec3::Y, pitch), (DVec3::Z, yaw)] {
                if deg.abs() > ANGLE_EPS_DEG {
                    let _ = blk.rotate_around(DVec3::ZERO, axis, deg);
                }
            }
        }
        if origin_ok && origin.length_squared() > 0.0 {
            blk.translate(origin);
        }
        restored.push(blk);
    }
    restored
}

/// Builds a 0-edict `prop_static` entity referencing a compiled Propper++ model with
/// `_omni_propper_*` metadata keys for non-destructive roundtrip restoration.
pub fn build_propper_static_entity(
    prop_id: &str,
    model_path: &str,
    anchor_hu: [f64; 3],
    brush_count: usize,
    solid: bool,
    sha256: &str,
    ent_id: String,
) -> Entity {
    let clean_model = model_path.trim().replace('\\', "/").to_ascii_lowercase();
    let (fmin, fmax) = four_tier_fade_distances(DEFAULT_PROPPER_RADIUS_HU);

    let mut ent = Entity::point(ent_id, "prop_static").with_name(prop_id.trim().to_owned());
    ent.properties.insert("model".to_owned(), clean_model);
    ent.properties.insert(
        "origin".to_owned(),
        format_origin(DVec3::from_array(anchor_hu)),
    );
    ent.properties
        .insert("angles".to_owned(), "0 0 0".to_owned());
    ent.properties
        .insert("solid".to_owned(), if solid { "6" } else { "0" }.to_owned());
    ent.properties.insert("skin".to_owned(), "0".to_owned());
    ent.properties
        .insert("fademindist".to_owned(), fmin.to_string());
    ent.properties
        .insert("fademaxdist".to_owned(), fmax.to_string());
    ent.properties
        .insert(PROPPER_ID_KEY.to_owned(), prop_id.trim().to_owned());
    ent.properties
        .insert(PROPPER_BRUSH_COUNT_KEY.to_owned(), brush_count.to_string());
    let clean_sha = sha256.trim().to_ascii_lowercase();
    if !clean_sha.is_empty() {
        ent.properties
            .insert(PROPPER_SHA256_KEY.to_owned(), clean_sha);
    }
    ent
}
