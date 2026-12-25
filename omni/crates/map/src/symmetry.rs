//! Pure `f64`/`glam` (`libm`) symmetry transforms and bijective map symmetry measurement
//! (`Paket 6.2`). Faction-swapping and `info_overlay` helpers live in [`crate::symmetry_props`].

use glam::{DMat3, DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::collision_sat::source_qangle_mat3;
use crate::model::{Entity, Map, format_origin};
use crate::symmetry_props::{
    faction_props_match, parse_vec3_lenient, swap_empires_faction_classname,
    swap_empires_faction_properties,
};

const SYM_POS_TOL_HU: f64 = 2.0;

/// Map symmetry transformation mode around a 2D XY center pivot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymmetryMode {
    Point180,
    MirrorX,
    MirrorY,
    #[serde(rename = "quad_xy")]
    QuadXY,
}

/// Source half-space hint for automated symmetry authoring tools.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymmetrySourceSide {
    Auto,
    NegX,
    PosX,
    NegY,
    PosY,
}

/// Diagnostic summary produced by [`measure_map_symmetry`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SymmetryReport {
    pub mode: SymmetryMode,
    pub center_xy: [f64; 2],
    pub max_position_error_hu: f64,
    pub unmatched_blocks: usize,
    pub unmatched_entities: usize,
    pub faction_mismatches: usize,
    pub is_symmetric: bool,
}

/// Transforms a 2D XY point according to `mode` about `center_xy`.
pub fn transform_point_xy(p: [f64; 2], mode: SymmetryMode, center_xy: [f64; 2]) -> [f64; 2] {
    let dx = p[0] - center_xy[0];
    let dy = p[1] - center_xy[1];
    let (nx, ny) = match mode {
        SymmetryMode::Point180 | SymmetryMode::QuadXY => (-dx, -dy),
        SymmetryMode::MirrorX => (-dx, dy),
        SymmetryMode::MirrorY => (dx, -dy),
    };
    [center_xy[0] + nx, center_xy[1] + ny]
}

/// Transforms a Source yaw angle in degrees according to `mode`, normalized to `(-180, 180]`.
pub fn transform_yaw_deg(yaw: f64, mode: SymmetryMode) -> f64 {
    let raw = match mode {
        SymmetryMode::Point180 | SymmetryMode::QuadXY => yaw + 180.0,
        SymmetryMode::MirrorX => 180.0 - yaw,
        SymmetryMode::MirrorY => -yaw,
    };
    normalize_angle_deg(raw)
}

/// Transforms Source `QAngle [pitch, yaw, roll]` via `DMat3` while preserving `det = +1`.
pub fn transform_angles_3d(angles_pyr: [f64; 3], mode: SymmetryMode) -> [f64; 3] {
    let rot = source_qangle_mat3(DVec3::from_array(angles_pyr));
    let sym = symmetry_linear_mat(mode);
    let (fwd, up) = (sym * rot.x_axis, sym * rot.z_axis);
    let left = if matches!(mode, SymmetryMode::MirrorX | SymmetryMode::MirrorY) {
        // Restore right-handed orientation (`det = +1`) after planar reflection.
        up.cross(fwd)
    } else {
        sym * rot.y_axis
    };
    mat3_to_source_qangle(DMat3::from_cols(fwd, left, up))
}

/// Transforms a Source `movedir "pitch yaw roll"` string for `func_door` / `func_movelinear`.
pub fn transform_movedir_str(raw: &str, mode: SymmetryMode) -> String {
    let Some(angles) = parse_vec3_lenient(raw) else {
        return raw.to_owned();
    };
    let out = transform_angles_3d(angles.to_array(), mode);
    format_origin(DVec3::from_array(out))
}

/// Measures bijective block/entity positional symmetry and Empires faction pairing across `mode`.
pub fn measure_map_symmetry(map: &Map, mode: SymmetryMode, center_xy: [f64; 2]) -> SymmetryReport {
    let sub_modes: &[SymmetryMode] = match mode {
        SymmetryMode::QuadXY => &[
            SymmetryMode::MirrorX,
            SymmetryMode::MirrorY,
            SymmetryMode::Point180,
        ],
        SymmetryMode::Point180 => &[SymmetryMode::Point180],
        SymmetryMode::MirrorX => &[SymmetryMode::MirrorX],
        SymmetryMode::MirrorY => &[SymmetryMode::MirrorY],
    };
    let block_centers: Vec<DVec3> = map
        .blocks
        .iter()
        .filter_map(|b| b.bounds().ok().map(|bb| bb.center()))
        .collect();
    let (mut max_err, unmatched_blocks) = measure_points(&block_centers, sub_modes, center_xy);

    let entities: Vec<(DVec3, &Entity)> = map
        .entities
        .iter()
        .filter(|e| !is_world_singleton_class(&e.classname))
        .filter_map(|e| entity_center(e).map(|c| (c, e)))
        .collect();
    let (mut unmatched_entities, mut faction_mismatches) = (0usize, 0usize);
    for &sub in sub_modes {
        let mut used_partner = vec![false; entities.len()];
        for (i, &(pos, ent)) in entities.iter().enumerate() {
            let cls = ent.classname.trim().to_ascii_lowercase();
            let swapped_cls = swap_empires_faction_classname(&cls);
            let swapped_props = swap_empires_faction_properties(&cls, &ent.properties);
            let txy = transform_point_xy([pos.x, pos.y], sub, center_xy);
            let target = DVec3::new(txy[0], txy[1], pos.z);
            let best = entities
                .iter()
                .enumerate()
                .filter(|&(j, _)| {
                    !used_partner[j] && (j != i || target.distance(pos) <= SYM_POS_TOL_HU)
                })
                .map(|(j, &(p, other))| {
                    let d = p.distance(target);
                    let o_cls = other.classname.trim().to_ascii_lowercase();
                    let (cls_ok, props_ok) = pair_match_flags(
                        mode,
                        &cls,
                        &swapped_cls,
                        &ent.properties,
                        &swapped_props,
                        &o_cls,
                        &other.properties,
                    );
                    let rank: u8 = if d.is_finite() && d <= SYM_POS_TOL_HU && cls_ok && props_ok {
                        0
                    } else if d.is_finite() && d <= SYM_POS_TOL_HU && cls_ok {
                        1
                    } else {
                        2
                    };
                    (j, d, rank, cls_ok, props_ok)
                })
                .min_by(|a, b| a.2.cmp(&b.2).then_with(|| a.1.total_cmp(&b.1)));
            let Some((best_idx, dist, _rank, cls_ok, props_ok)) = best else {
                unmatched_entities += 1;
                continue;
            };
            if !dist.is_finite() || dist > SYM_POS_TOL_HU {
                if dist.is_finite() {
                    max_err = max_err.max(dist);
                }
                unmatched_entities += 1;
                continue;
            }
            max_err = max_err.max(dist);
            used_partner[best_idx] = true;
            if best_idx == i {
                let self_ok = cls == swapped_cls
                    && faction_props_match(&cls, &swapped_props, &ent.properties);
                if !self_ok {
                    faction_mismatches += 1;
                }
            } else if !cls_ok || !props_ok {
                faction_mismatches += 1;
            }
        }
    }
    let is_symmetric = unmatched_blocks == 0
        && unmatched_entities == 0
        && faction_mismatches == 0
        && max_err <= SYM_POS_TOL_HU;
    SymmetryReport {
        mode,
        center_xy,
        max_position_error_hu: max_err,
        unmatched_blocks,
        unmatched_entities,
        faction_mismatches,
        is_symmetric,
    }
}

pub(crate) fn symmetry_linear_mat(mode: SymmetryMode) -> DMat3 {
    match mode {
        SymmetryMode::Point180 | SymmetryMode::QuadXY => {
            DMat3::from_diagonal(DVec3::new(-1.0, -1.0, 1.0))
        }
        SymmetryMode::MirrorX => DMat3::from_diagonal(DVec3::new(-1.0, 1.0, 1.0)),
        SymmetryMode::MirrorY => DMat3::from_diagonal(DVec3::new(1.0, -1.0, 1.0)),
    }
}

fn pair_match_flags(
    mode: SymmetryMode,
    cls: &str,
    swapped_cls: &str,
    ent_props: &std::collections::BTreeMap<String, String>,
    swapped_props: &std::collections::BTreeMap<String, String>,
    o_cls: &str,
    o_props: &std::collections::BTreeMap<String, String>,
) -> (bool, bool) {
    if mode == SymmetryMode::QuadXY {
        let cls_ok = o_cls == swapped_cls || o_cls == cls;
        let props_ok = (o_cls == cls && faction_props_match(cls, ent_props, o_props))
            || (o_cls == swapped_cls && faction_props_match(cls, swapped_props, o_props));
        (cls_ok, props_ok)
    } else {
        (
            o_cls == swapped_cls,
            faction_props_match(cls, swapped_props, o_props),
        )
    }
}

fn measure_points(pts: &[DVec3], sub_modes: &[SymmetryMode], center_xy: [f64; 2]) -> (f64, usize) {
    let (mut max_err, mut unmatched) = (0.0f64, 0usize);
    for &sub in sub_modes {
        let mut used_partner = vec![false; pts.len()];
        for (i, &pos) in pts.iter().enumerate() {
            let txy = transform_point_xy([pos.x, pos.y], sub, center_xy);
            let target = DVec3::new(txy[0], txy[1], pos.z);
            let best = pts
                .iter()
                .enumerate()
                .filter(|&(j, _)| {
                    !used_partner[j] && (j != i || target.distance(pos) <= SYM_POS_TOL_HU)
                })
                .map(|(j, &p)| (j, p.distance(target)))
                .min_by(|a, b| a.1.total_cmp(&b.1));
            match best {
                Some((j, dist)) if dist.is_finite() && dist <= SYM_POS_TOL_HU => {
                    max_err = max_err.max(dist);
                    used_partner[j] = true;
                }
                Some((_, dist)) => {
                    if dist.is_finite() {
                        max_err = max_err.max(dist);
                    }
                    unmatched += 1;
                }
                None => unmatched += 1,
            }
        }
    }
    (max_err, unmatched)
}

fn is_world_singleton_class(classname: &str) -> bool {
    matches!(
        classname.trim().to_ascii_lowercase().as_str(),
        "emp_info_params"
            | "light_environment"
            | "env_fog_controller"
            | "emp_info_map_overview"
            | "sky_camera"
            | "shadow_control"
            | "env_tonemap_controller"
            | "water_lod_control"
    )
}

fn entity_center(ent: &Entity) -> Option<DVec3> {
    if let Some(o) = ent.origin() {
        return Some(o);
    }
    let (sum, cnt) = ent
        .blocks
        .iter()
        .filter_map(|b| b.bounds().ok().map(|bb| bb.center()))
        .fold((DVec3::ZERO, 0usize), |(s, c), p| (s + p, c + 1));
    (cnt > 0).then(|| sum / (cnt as f64))
}

fn mat3_to_source_qangle(m: DMat3) -> [f64; 3] {
    let (fwd, left, up) = (m.x_axis, m.y_axis, m.z_axis);
    let xy_len = (fwd.x * fwd.x + fwd.y * fwd.y).sqrt();
    let pitch = DVec2::new(xy_len, -fwd.z).to_angle().to_degrees();
    let (yaw, roll) = if xy_len > 1e-6 {
        (
            DVec2::new(fwd.x, fwd.y).to_angle().to_degrees(),
            DVec2::new(up.z, left.z).to_angle().to_degrees(),
        )
    } else {
        (DVec2::new(left.y, -left.x).to_angle().to_degrees(), 0.0)
    };
    [
        normalize_angle_deg(pitch),
        normalize_angle_deg(yaw),
        normalize_angle_deg(roll),
    ]
}

fn normalize_angle_deg(deg: f64) -> f64 {
    let mut a = deg.rem_euclid(360.0);
    if a > 180.0 {
        a -= 360.0;
    }
    if a.abs() < 1e-9 {
        0.0
    } else if (a + 180.0).abs() < 1e-9 {
        180.0
    } else {
        a
    }
}
