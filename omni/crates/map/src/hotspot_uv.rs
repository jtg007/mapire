//! Source-2-style Hotspot Texturing over trim sheets (`Paket 4.1c`).

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::face_uv::{
    UvAlignMode, align_face_uv, face_tangent_pair, project_bounds, sanitize_tex_dim,
};
use crate::model::Face;

const MIN_SPAN_EPS: f64 = 1e-6;
const FLOOR_NORMAL_Z_THRESHOLD: f64 = 0.7;
const TRIM_MAX_HEIGHT_HU: f64 = 32.0;
const PLINTH_MAX_HEIGHT_HU: f64 = 64.0;
const PLINTH_MAX_BASE_Z_HU: f64 = 64.0;
const PILLAR_MAX_WIDTH_HU: f64 = 48.0;
const PILLAR_ASPECT_RATIO: f64 = 1.3;

/// Semantic architectural role used to select a trim-sheet sub-rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HotspotRole {
    Plinth,
    TrimBand,
    Pillar,
    WallPanel,
    FloorCap,
}

/// Normalized `[0..1]` sub-rectangle inside a trim/wall texture assigned to a [`HotspotRole`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HotspotRegion {
    pub role: HotspotRole,
    pub u_min: f64,
    pub v_min: f64,
    pub u_max: f64,
    pub v_max: f64,
}

/// Collection of hotspot sub-rectangles defining a trim sheet layout.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotspotLayout {
    pub regions: Vec<HotspotRegion>,
}

/// Returns the default non-overlapping Source-2-style trim-sheet hotspot layout.
pub fn default_trim_hotspot_layout() -> HotspotLayout {
    HotspotLayout {
        regions: vec![
            HotspotRegion {
                role: HotspotRole::Plinth,
                u_min: 0.0,
                v_min: 0.75,
                u_max: 1.0,
                v_max: 1.0,
            },
            HotspotRegion {
                role: HotspotRole::TrimBand,
                u_min: 0.0,
                v_min: 0.0,
                u_max: 1.0,
                v_max: 0.1875,
            },
            HotspotRegion {
                role: HotspotRole::Pillar,
                u_min: 0.0,
                v_min: 0.1875,
                u_max: 0.25,
                v_max: 0.75,
            },
            HotspotRegion {
                role: HotspotRole::WallPanel,
                u_min: 0.25,
                v_min: 0.1875,
                u_max: 1.0,
                v_max: 0.75,
            },
            HotspotRegion {
                role: HotspotRole::FloorCap,
                u_min: 0.0,
                v_min: 0.0,
                u_max: 1.0,
                v_max: 1.0,
            },
        ],
    }
}

/// Deterministically classifies a face into a [`HotspotRole`] from its normal and world bounds.
pub fn classify_hotspot_role(face: &Face, verts: &[DVec3]) -> HotspotRole {
    let Ok(unit_n) = face.plane.normalized_normal() else {
        return HotspotRole::WallPanel;
    };
    if unit_n.z.abs() > FLOOR_NORMAL_Z_THRESHOLD {
        return HotspotRole::FloorCap;
    }
    if verts.is_empty() {
        return HotspotRole::WallPanel;
    }
    let Some((u_dir, v_dir)) = face_tangent_pair(unit_n) else {
        return HotspotRole::WallPanel;
    };
    let Some((u_min, u_max, _, _)) = project_bounds(verts.iter().copied(), u_dir, v_dir) else {
        return HotspotRole::WallPanel;
    };
    let mut min_z = f64::INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    for &pt in verts {
        if pt.is_finite() {
            min_z = min_z.min(pt.z);
            max_z = max_z.max(pt.z);
        }
    }
    let width = (u_max - u_min).max(0.0);
    let height = (max_z - min_z).max(0.0);

    if height <= TRIM_MAX_HEIGHT_HU {
        HotspotRole::TrimBand
    } else if height <= PLINTH_MAX_HEIGHT_HU && min_z <= PLINTH_MAX_BASE_Z_HU {
        HotspotRole::Plinth
    } else if width <= PILLAR_MAX_WIDTH_HU && height > width * PILLAR_ASPECT_RATIO {
        HotspotRole::Pillar
    } else {
        HotspotRole::WallPanel
    }
}

/// Face-aligns `face`, classifies its [`HotspotRole`], and maps its vertices cleanly into the
/// matching [`HotspotRegion`] from `layout`.
pub fn apply_hotspot_uv(
    face: &mut Face,
    verts: &[DVec3],
    layout: &HotspotLayout,
    tex_size: [f64; 2],
) -> HotspotRole {
    align_face_uv(face, UvAlignMode::Face);
    let role = classify_hotspot_role(face, verts);
    let region = layout
        .regions
        .iter()
        .find(|r| r.role == role)
        .or_else(|| {
            layout
                .regions
                .iter()
                .find(|r| r.role == HotspotRole::WallPanel)
        })
        .copied()
        .unwrap_or(HotspotRegion {
            role,
            u_min: 0.0,
            v_min: 0.0,
            u_max: 1.0,
            v_max: 1.0,
        });

    let tex_w = sanitize_tex_dim(tex_size[0]);
    let tex_h = sanitize_tex_dim(tex_size[1]);
    let Some((u_min, u_max, v_min, v_max)) =
        project_bounds(verts.iter().copied(), face.u_axis.axis, face.v_axis.axis)
    else {
        return role;
    };

    let u_span = u_max - u_min;
    let ru_span = region.u_max - region.u_min;
    if u_span > MIN_SPAN_EPS && ru_span.abs() > MIN_SPAN_EPS {
        let scale = u_span / (ru_span * tex_w);
        face.u_axis.scale = scale;
        face.u_axis.offset = region.u_min * tex_w - u_min / scale;
    }

    let v_span = v_max - v_min;
    let rv_span = region.v_max - region.v_min;
    if v_span > MIN_SPAN_EPS && rv_span.abs() > MIN_SPAN_EPS {
        let scale = v_span / (rv_span * tex_h);
        face.v_axis.scale = scale;
        face.v_axis.offset = region.v_min * tex_h - v_min / scale;
    }

    role
}
