//! Command payload structs for Phase 7 Paket 7.1b (Propper++ Brush-to-Prop bake/unbake
//! and True-Scale `.mdl`+`.phy` rebake application). Re-exported by `command.rs` and `lib.rs`.

use omni_map::PropperSourceBackup;
use serde::{Deserialize, Serialize};

use crate::command_types::default_true;

/// Payload for [`crate::Command::BakeBrushesToProp`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BakeBrushesToPropCmd {
    pub block_ids: Vec<String>,
    pub prop_id: String,
    pub model_path: String,
    pub anchor_hu: [f64; 3],
    #[serde(default = "default_true")]
    pub solid: bool,
    #[serde(default)]
    pub source_sha256: String,
}

/// Payload for [`crate::Command::UnbakePropToBrushes`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnbakePropToBrushesCmd {
    pub entity_id: String,
    pub backup: PropperSourceBackup,
}

/// Payload for [`crate::Command::ApplyScaledPropBake`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApplyScaledPropBakeCmd {
    pub entity_ids: Vec<String>,
    pub source_model: String,
    pub baked_model: String,
    pub scale: f64,
    #[serde(default)]
    pub cache_key: String,
    #[serde(default)]
    pub is_foliage: bool,
    #[serde(default = "default_true")]
    pub has_phy: bool,
}
