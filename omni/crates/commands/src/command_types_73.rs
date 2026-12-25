//! Command payload structs for Phase 7 Paket 7.3 (`RebaseMap` and `ApplyBspRescue`).
//! Re-exported by `command.rs` and `lib.rs`.

use std::collections::BTreeMap;

use omni_map::{BspRescueOptions, PhyModelHulls};
use serde::{Deserialize, Serialize};

/// Payload for [`crate::Command::RebaseMap`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RebaseMapCmd {
    pub delta_hu: [f64; 3],
}

/// Payload for [`crate::Command::ApplyBspRescue`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BspRescueCmd {
    #[serde(default)]
    pub options: BspRescueOptions,
    #[serde(default)]
    pub phy_hulls: BTreeMap<String, PhyModelHulls>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precomputed_spawn_origins: Option<BTreeMap<String, String>>,
}
