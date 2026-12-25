//! Command payloads for placing and editing `info_overlay` and `infodecal` surface images.
//! Re-exported by `command.rs` and `lib.rs`.

use serde::{Deserialize, Serialize};

use crate::command_types::PositionSpec;

/// Kind of flat image attached to a surface.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceImageKind {
    /// `info_overlay`: free size, rotation and corners, stays sharp at any size.
    #[default]
    Overlay,
    /// `infodecal`: fixed size from the texture, wraps around nearby surfaces.
    Decal,
}

/// Payload for [`crate::Command::PlaceOverlay`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaceOverlayCmd {
    #[serde(default)]
    pub kind: SurfaceImageKind,
    pub material: String,
    /// Point on the surface.
    pub position: PositionSpec,
    /// Outward surface normal; defaults to a floor.
    #[serde(default = "default_normal_up")]
    pub normal: [f64; 3],
    /// Width and height in Hammer Units (`overlay` only).
    #[serde(default = "default_overlay_size")]
    pub size: [f64; 2],
    #[serde(default)]
    pub rotation_deg: f64,
}

/// Payload for [`crate::Command::EditOverlay`]. Omitted fields stay unchanged.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EditOverlayCmd {
    pub target: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation_deg: Option<f64>,
}

fn default_normal_up() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}

fn default_overlay_size() -> [f64; 2] {
    [128.0, 128.0]
}
