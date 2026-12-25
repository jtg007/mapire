//! Lossless Hammer / Source 2013 VMF metadata preserved across `.mapire` save/load and VMF roundtrips.
//!
//! Pure data types with zero filesystem access. Empty metadata is skipped during serialization so
//! native Omni maps preserve canonical byte-identical JSON and `blake3` digests.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Per-solid or per-entity Hammer `editor { ... }` metadata beyond `visgroup_ids`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct EditorMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visgroupshown: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visgroupautoshown: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comments: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logicalpos: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_properties: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_subblocks: Vec<String>,
}

impl EditorMeta {
    /// Returns `true` when no Hammer `editor` fields are populated.
    pub fn is_empty(&self) -> bool {
        self.color.is_none()
            && self.group_id.is_none()
            && self.visgroupshown.is_none()
            && self.visgroupautoshown.is_none()
            && self.comments.is_none()
            && self.logicalpos.is_none()
            && self.extra_properties.is_empty()
            && self.extra_subblocks.is_empty()
    }
}

/// Top-level and `world`-level VMF blocks preserved losslessly across VMF <-> `.mapire` roundtrips.
///
/// Covers `versioninfo`, `viewsettings`, nested `visgroups`, `world -> group`, `world -> hidden`,
/// top-level `hidden`, `cameras`, `cordon`, Hammer++ `cordons`, and unknown Hammer++ top-level or
/// world-level extension blocks (e.g. `palette_plus`, `colorcorrection_plus`, `light_plus`,
/// `bgimages_plus`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct VmfPreservedBlocks {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub versioninfo_raw: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub viewsettings_raw: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visgroups_raw: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub world_groups_raw: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub world_hidden_raw: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub world_extra_blocks: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_hidden_raw: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cameras_raw: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cordon_raw: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cordons_raw: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_top_blocks: Vec<String>,
}

impl VmfPreservedBlocks {
    /// Returns `true` when no raw VMF preservation blocks or `world_id` are stored.
    pub fn is_empty(&self) -> bool {
        self.world_id.is_none()
            && self.versioninfo_raw.is_none()
            && self.viewsettings_raw.is_none()
            && self.visgroups_raw.is_none()
            && self.world_groups_raw.is_empty()
            && self.world_hidden_raw.is_empty()
            && self.world_extra_blocks.is_empty()
            && self.top_hidden_raw.is_empty()
            && self.cameras_raw.is_none()
            && self.cordon_raw.is_none()
            && self.cordons_raw.is_none()
            && self.extra_top_blocks.is_empty()
    }
}
