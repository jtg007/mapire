//! Command payload structs for Phase 7 Paket 7.1a (`.mprefab` placement, blockout replacement,
//! and live hot-reload). Re-exported by `command.rs` and `lib.rs`.

use omni_map::{BlockoutSealerMode, DEFAULT_VIS_SEALER_INSET_HU, MprefabManifest};
use serde::{Deserialize, Serialize};

use crate::command_types::default_true;

fn default_scale_one() -> f64 {
    1.0
}

fn default_sealer_mode() -> BlockoutSealerMode {
    BlockoutSealerMode::WorldspawnVisNodraw
}

fn default_vis_sealer_inset() -> f64 {
    DEFAULT_VIS_SEALER_INSET_HU
}

/// Payload for [`crate::Command::PlaceMprefab`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaceMprefabCmd {
    pub manifest: MprefabManifest,
    #[serde(default)]
    pub source_sha256: String,
    pub origin: [f64; 3],
    #[serde(default)]
    pub yaw_deg: f64,
    #[serde(default = "default_scale_one")]
    pub scale: f64,
    #[serde(default = "default_true")]
    pub emit_vis_blockers: bool,
    #[serde(default = "default_true")]
    pub emit_zones: bool,
    #[serde(default)]
    pub bundle_path_hint: String,
}

/// Payload for [`crate::Command::ReplaceBlockoutWithMprefab`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplaceBlockoutCmd {
    pub block_ids: Vec<String>,
    pub manifest: MprefabManifest,
    #[serde(default)]
    pub source_sha256: String,
    #[serde(default = "default_sealer_mode")]
    pub mode: BlockoutSealerMode,
    #[serde(default = "default_vis_sealer_inset")]
    pub inset_hu: f64,
    #[serde(default)]
    pub yaw_deg: f64,
    #[serde(default = "default_scale_one")]
    pub scale: f64,
    #[serde(default = "default_true")]
    pub emit_zones: bool,
    #[serde(default)]
    pub bundle_path_hint: String,
    #[serde(default)]
    pub anchor_override: Option<[f64; 3]>,
}

/// Payload for [`crate::Command::HotReloadMprefab`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotReloadMprefabCmd {
    pub manifest: MprefabManifest,
    #[serde(default)]
    pub new_source_sha256: String,
    #[serde(default)]
    pub bundle_path_hint: String,
    #[serde(default = "default_true")]
    pub sync_vis_and_zones: bool,
}
