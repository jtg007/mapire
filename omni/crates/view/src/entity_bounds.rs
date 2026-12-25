//! Canonical Source/Empires point-entity bounding boxes, editor colors, and verified ground
//! placement offsets ("Eine Karte" shared by rendering, OBB picking, marquee, and `Entity` tool).
//!
//! Heights are verified against Empires 2.39 VPK StudioMDL headers (`models_dir.vpk`) and 8
//! official Empires maps (`emp_template.vmf`, `emp_variable_playercount_template.vmf`,
//! `emp_money`, `emp_midbridge`, `emp_cyclopean`, `emp_coast`, `emp_palmbay`, `emp_king_r5`).

use glam::DVec3;

use crate::model_mesh::source_angle_matrix;

/// Returns the color-coded editor RGBA tint for a Source/Empires entity classname.
///
/// - `light*`: warm yellow
/// - `emp_*imp*`: Brenodi blue (`#5c9ce6`)
/// - `emp_*nf*`: Northern Faction crimson (`#dc575c`)
/// - spawns & resources: mint (`#5ec285`)
/// - other entities: cool slate-violet
pub fn entity_color(classname: &str) -> [f32; 4] {
    let lower = classname.to_ascii_lowercase();
    if lower.starts_with("light") {
        [0.98, 0.86, 0.32, 1.0]
    } else if lower.starts_with("emp_") && lower.contains("imp") {
        [0.361, 0.612, 0.902, 1.0]
    } else if lower.starts_with("emp_") && lower.contains("nf") {
        [0.863, 0.341, 0.361, 1.0]
    } else if lower.contains("resource")
        || lower.contains("player")
        || lower.contains("spawn")
        || lower.starts_with("emp_info_")
    {
        [0.369, 0.761, 0.522, 1.0]
    } else {
        [0.66, 0.72, 0.88, 1.0]
    }
}

/// Returns the exact local `(min, max)` bounding box relative to `entity.origin()` in Hammer Units,
/// verified directly against Empires 2.39 VPK StudioMDL headers (`models_dir.vpk` /
/// `models_legacy_dir.vpk`) and `empires.fgd`.
pub fn entity_local_bounds(classname: &str) -> (DVec3, DVec3) {
    let lower = classname.trim().to_ascii_lowercase();
    match lower.as_str() {
        "emp_imp_commander" => (
            DVec3::new(-82.9, -274.9, -0.2),
            DVec3::new(82.5, 56.5, 190.0),
        ),
        "emp_nf_commander" => (
            DVec3::new(-147.8, -396.4, -82.5),
            DVec3::new(135.7, 145.6, 207.4),
        ),
        "emp_building_imp_barracks" => (
            DVec3::new(-559.7, -378.2, -128.2),
            DVec3::new(559.7, 378.2, 192.8),
        ),
        "emp_building_nf_barracks" => (
            DVec3::new(-496.3, -357.2, -272.3),
            DVec3::new(496.3, 357.2, 272.3),
        ),
        "emp_building_imp_refinery" => (
            DVec3::new(-244.9, -256.0, -128.2),
            DVec3::new(244.9, 244.9, 212.0),
        ),
        "emp_building_nf_refinery" => (
            DVec3::new(-206.8, -247.1, -102.7),
            DVec3::new(161.9, 220.0, 256.1),
        ),
        "emp_building_imp_vehiclefactory" => (
            DVec3::new(-748.4, -552.0, -130.8),
            DVec3::new(1200.2, 677.1, 409.2),
        ),
        "emp_building_nf_vehiclefactory" => (
            DVec3::new(-414.3, -828.2, -147.4),
            DVec3::new(920.2, 828.2, 538.2),
        ),
        "emp_building_imp_armory" => (
            DVec3::new(-576.4, -244.9, -147.4),
            DVec3::new(576.4, 234.3, 207.1),
        ),
        "emp_building_nf_armory" => (
            DVec3::new(-202.8, -200.3, -128.2),
            DVec3::new(250.3, 200.2, 194.3),
        ),
        "emp_building_imp_radar" => (
            DVec3::new(-392.0, -392.0, -128.2),
            DVec3::new(392.0, 458.8, 430.1),
        ),
        "emp_building_nf_radar" => (
            DVec3::new(-288.3, -288.2, -144.2),
            DVec3::new(384.3, 288.2, 400.3),
        ),
        "emp_building_imp_repairstation" => (
            DVec3::new(-540.5, -900.3, -128.8),
            DVec3::new(591.0, 900.3, 308.3),
        ),
        "emp_building_nf_repairstation" => (
            DVec3::new(-494.8, -850.3, -128.2),
            DVec3::new(494.8, 850.3, 392.0),
        ),
        "emp_building_imp_airfactory" => (
            DVec3::new(-684.1, -668.1, -123.0),
            DVec3::new(520.2, 668.1, 515.3),
        ),
        "emp_building_imp_mgturret" => {
            (DVec3::new(-59.8, -59.8, -0.2), DVec3::new(71.2, 59.8, 56.0))
        }
        "emp_building_imp_mlturret" => {
            (DVec3::new(-61.4, -61.4, -0.2), DVec3::new(61.4, 61.4, 56.0))
        }
        "emp_building_nf_mgturret" => {
            (DVec3::new(-35.5, -35.5, -0.2), DVec3::new(67.3, 35.5, 60.2))
        }
        "emp_building_nf_mlturret" => {
            (DVec3::new(-64.2, -64.2, -0.2), DVec3::new(64.2, 64.2, 60.2))
        }
        "emp_building_imp_eng_camera" => {
            (DVec3::new(-17.7, -30.2, -0.2), DVec3::new(33.9, 30.2, 42.4))
        }
        "emp_building_imp_eng_radar" => {
            (DVec3::new(-17.7, -30.2, -0.2), DVec3::new(33.9, 30.2, 48.8))
        }
        "emp_building_nf_eng_camera" => {
            (DVec3::new(-29.7, -29.7, -0.2), DVec3::new(29.7, 29.7, 40.2))
        }
        "emp_building_nf_eng_radar" => {
            (DVec3::new(-29.7, -29.7, -0.2), DVec3::new(30.8, 29.7, 61.5))
        }
        _ if lower.starts_with("emp_info_player_") || lower.starts_with("info_player_") => {
            (DVec3::new(-16.0, -16.0, 0.0), DVec3::new(16.0, 16.0, 72.0))
        }
        _ if lower.starts_with("emp_building_") => {
            if lower.contains("turret") {
                (DVec3::new(-60.0, -60.0, 0.0), DVec3::new(60.0, 60.0, 60.0))
            } else {
                (
                    DVec3::new(-256.0, -256.0, -128.0),
                    DVec3::new(256.0, 256.0, 224.0),
                )
            }
        }
        _ if lower.starts_with("emp_resource_point") => {
            (DVec3::new(-64.0, -64.0, 0.0), DVec3::new(64.0, 64.0, 96.0))
        }
        _ if lower.ends_with("_ammo_crate")
            || lower.ends_with("_health_crate")
            || lower.starts_with("prop_") =>
        {
            (DVec3::new(-24.0, -24.0, 0.0), DVec3::new(24.0, 24.0, 48.0))
        }
        _ if lower.starts_with("light") => (DVec3::splat(-16.0), DVec3::splat(16.0)),
        _ => (DVec3::splat(-16.0), DVec3::splat(16.0)),
    }
}

/// Shared point-entity bounding half-extents derived from [`entity_local_bounds`].
pub fn entity_half_extents(classname: &str) -> DVec3 {
    let (mn, mx) = entity_local_bounds(classname);
    (mx - mn) * 0.5
}

/// Returns the verified Source/Empires placement offset relative to a clicked surface point and
/// outward `surface_normal` so entities work immediately in-game without sticking in geometry.
///
/// Verified against Empires 2.39 VPK MDLs and 8 official Empires maps:
/// - `emp_imp_commander`: `+16 HU` (`imp_command.mdl` `hull_min.z = -0.2`)
/// - `emp_nf_commander`: `+90 HU` (`nf_command.mdl` `hull_min.z = -82.5`, maps use `82.5..96`)
/// - `emp_building_*` (including turrets): `0 HU` (built-in `-128 HU` foundation skirts)
/// - `emp_resource_point*`: `+10 HU` (matches official templates & 50 HU refinery trace)
/// - `emp_info_player_*` / `info_player_*`: `+8 HU` (feet clear of floor/displacement seams)
/// - `emp_*_ammo_crate` / `health_crate` / `prop_*`: `0 HU` (flush on floor)
/// - `light` / `light_spot`: `+128 HU` on floor clicks, or `surface_normal * 16` off walls/ceilings
/// - `emp_info_map_overview`: `+512 HU`
/// - `light_environment` / `env_fog_controller` / `emp_info_params` / `env_sun`: `+192 HU`
pub fn empires_ground_offset(classname: &str, surface_normal: DVec3) -> DVec3 {
    let lower = classname.trim().to_ascii_lowercase();
    let n = {
        let u = surface_normal.normalize_or_zero();
        if u.length_squared() < 0.5 {
            DVec3::Z
        } else {
            u
        }
    };

    if lower == "emp_imp_commander" {
        return DVec3::new(0.0, 0.0, 16.0);
    }
    if lower == "emp_nf_commander" {
        return DVec3::new(0.0, 0.0, 90.0);
    }
    if lower.starts_with("emp_building_") {
        return DVec3::ZERO;
    }
    if lower.starts_with("emp_resource_point") {
        return DVec3::new(0.0, 0.0, 10.0);
    }
    if lower.starts_with("emp_info_player_") || lower.starts_with("info_player_") {
        return DVec3::new(0.0, 0.0, 8.0);
    }
    if lower.ends_with("_ammo_crate")
        || lower.ends_with("_health_crate")
        || lower.starts_with("prop_")
    {
        return DVec3::ZERO;
    }
    if lower == "emp_info_map_overview" {
        return DVec3::new(0.0, 0.0, 512.0);
    }
    if lower == "light_environment"
        || lower == "env_fog_controller"
        || lower == "emp_info_params"
        || lower == "env_sun"
    {
        return DVec3::new(0.0, 0.0, 192.0);
    }
    if lower == "light" || lower == "light_spot" {
        if n.z > 0.7 {
            return DVec3::new(0.0, 0.0, 128.0);
        }
        return n * 16.0;
    }
    if n.z > 0.7 { DVec3::ZERO } else { n * 16.0 }
}

/// Emits a sculpted 3D studio point-entity marker: rotated true-scale bounds hull, grounded
/// footprint octagon, lit faceted octahedral beacon core, and optional directional facing arrow.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_point_entity_icon(
    origin: DVec3,
    local_min: DVec3,
    local_max: DVec3,
    angles_deg: [f64; 3],
    color: [f32; 4],
    yaw_deg: Option<f64>,
    selected: bool,
    lines: &mut Vec<crate::vertex::LineVertex>,
    solid_verts: &mut Vec<crate::vertex::SolidVertex>,
    solid_indices: &mut Vec<u32>,
) {
    let rot = source_angle_matrix(angles_deg[0], angles_deg[1], angles_deg[2]);
    let raw_corners = [
        DVec3::new(local_min.x, local_min.y, local_min.z),
        DVec3::new(local_max.x, local_min.y, local_min.z),
        DVec3::new(local_max.x, local_max.y, local_min.z),
        DVec3::new(local_min.x, local_max.y, local_min.z),
        DVec3::new(local_min.x, local_min.y, local_max.z),
        DVec3::new(local_max.x, local_min.y, local_max.z),
        DVec3::new(local_max.x, local_max.y, local_max.z),
        DVec3::new(local_min.x, local_max.y, local_max.z),
    ];
    let mut world_corners = [[0.0f32; 3]; 8];
    let mut wmin = DVec3::splat(f64::INFINITY);
    let mut wmax = DVec3::splat(f64::NEG_INFINITY);
    for (i, c) in raw_corners.iter().enumerate() {
        let wp = origin + rot * *c;
        wmin = wmin.min(wp);
        wmax = wmax.max(wp);
        world_corners[i] = wp.as_vec3().to_array();
    }
    let aabb = omni_map::Aabb {
        min: wmin,
        max: wmax,
    };
    let hull_col = [
        color[0],
        color[1],
        color[2],
        if selected { 0.92 } else { 0.56 },
    ];
    for (a, b) in [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ] {
        crate::overlays::push_line(lines, world_corners[a], world_corners[b], hull_col);
    }

    if selected {
        crate::overlays::append_selection_cage(aabb, true, lines);
    }

    let center = aabb.center();
    let size = aabb.size();
    let foot_r = (size.x.min(size.y) * 0.44).clamp(6.0, 64.0);
    let foot_z = (aabb.min.z + 0.35) as f32;
    let ring_col = [
        color[0],
        color[1],
        color[2],
        if selected { 0.95 } else { 0.72 },
    ];
    let segs = 8usize;
    for i in 0..segs {
        let a0 = (i as f64) * std::f64::consts::TAU / (segs as f64);
        let a1 = ((i + 1) as f64) * std::f64::consts::TAU / (segs as f64);
        let d0 = glam::DVec2::from_angle(a0) * foot_r;
        let d1 = glam::DVec2::from_angle(a1) * foot_r;
        crate::overlays::push_line(
            lines,
            [(center.x + d0.x) as f32, (center.y + d0.y) as f32, foot_z],
            [(center.x + d1.x) as f32, (center.y + d1.y) as f32, foot_z],
            ring_col,
        );
    }

    if let Some(yaw) = yaw_deg {
        let fwd = glam::DVec2::from_angle(yaw * (std::f64::consts::PI / 180.0));
        let side = glam::DVec2::new(-fwd.y, fwd.x);
        let len = (size.x.max(size.y) * 0.58).clamp(16.0, 88.0);
        let head = (len * 0.28).clamp(5.0, 18.0);
        let z_mid = center.z as f32;
        let p0 = [center.x as f32, center.y as f32, z_mid];
        let tip = [
            (center.x + fwd.x * len) as f32,
            (center.y + fwd.y * len) as f32,
            z_mid,
        ];
        let wing_l = [
            (center.x + fwd.x * (len - head) + side.x * (head * 0.6)) as f32,
            (center.y + fwd.y * (len - head) + side.y * (head * 0.6)) as f32,
            z_mid,
        ];
        let wing_r = [
            (center.x + fwd.x * (len - head) - side.x * (head * 0.6)) as f32,
            (center.y + fwd.y * (len - head) - side.y * (head * 0.6)) as f32,
            z_mid,
        ];
        let arrow_col = [
            (color[0] + 0.18).min(1.0),
            (color[1] + 0.18).min(1.0),
            (color[2] + 0.18).min(1.0),
            0.96,
        ];
        crate::overlays::push_line(lines, p0, tip, arrow_col);
        crate::overlays::push_line(lines, tip, wing_l, arrow_col);
        crate::overlays::push_line(lines, tip, wing_r, arrow_col);
    }

    let r_xy = (size.x.min(size.y) * 0.24).clamp(4.5, 22.0) as f32;
    let r_z = (size.z * 0.28).clamp(5.5, 28.0) as f32;
    append_lit_octahedron(
        center.as_vec3().to_array(),
        r_xy,
        r_z,
        [color[0], color[1], color[2], 1.0],
        solid_verts,
        solid_indices,
    );
}

fn append_lit_octahedron(
    c: [f32; 3],
    r_xy: f32,
    r_z: f32,
    color: [f32; 4],
    verts: &mut Vec<crate::vertex::SolidVertex>,
    indices: &mut Vec<u32>,
) {
    let top = glam::Vec3::new(c[0], c[1], c[2] + r_z);
    let bot = glam::Vec3::new(c[0], c[1], c[2] - r_z);
    let eq = [
        glam::Vec3::new(c[0] + r_xy, c[1], c[2]),
        glam::Vec3::new(c[0], c[1] + r_xy, c[2]),
        glam::Vec3::new(c[0] - r_xy, c[1], c[2]),
        glam::Vec3::new(c[0], c[1] - r_xy, c[2]),
    ];
    for i in 0..4 {
        let a = eq[i];
        let b = eq[(i + 1) % 4];
        push_lit_tri(a, b, top, color, verts, indices);
        push_lit_tri(b, a, bot, color, verts, indices);
    }
}

fn push_lit_tri(
    p0: glam::Vec3,
    p1: glam::Vec3,
    p2: glam::Vec3,
    color: [f32; 4],
    verts: &mut Vec<crate::vertex::SolidVertex>,
    indices: &mut Vec<u32>,
) {
    let n = (p1 - p0).cross(p2 - p0).normalize_or_zero().to_array();
    let base = verts.len() as u32;
    for p in [p0, p1, p2] {
        verts.push(crate::vertex::SolidVertex {
            position: p.to_array(),
            normal: n,
            uv: [0.5, 0.5],
            color,
            tex_index: 0,
        });
    }
    indices.extend_from_slice(&[base, base + 1, base + 2]);
}

/// Computes the canonical world-space bounding box of the current selection (excluding hidden IDs),
/// expanding displacement blocks to their sculpted 3D surface heights.
pub fn compute_selection_bounds(
    map: &omni_map::Map,
    selection: &crate::mesh::SelectionState,
) -> Option<omni_map::Aabb> {
    compute_selection_bounds_with_model_bounds(map, selection, &std::collections::BTreeMap::new())
}

/// Like [`compute_selection_bounds`], using uploaded `ViewModelAsset` tight bounds when present.
pub fn compute_selection_bounds_with_models(
    map: &omni_map::Map,
    selection: &crate::mesh::SelectionState,
    models: &std::collections::BTreeMap<String, crate::model_mesh::ViewModelAsset>,
) -> Option<omni_map::Aabb> {
    let bounds_map: std::collections::BTreeMap<String, ([f32; 3], [f32; 3])> = models
        .iter()
        .map(|(k, v)| (k.clone(), (v.bounds_min, v.bounds_max)))
        .collect();
    compute_selection_bounds_with_model_bounds(map, selection, &bounds_map)
}

/// Like [`compute_selection_bounds`], resolving point-entity tight local bounds from `model_bounds`
/// (keyed by [`crate::model_mesh::entity_model_lookup_key`]) before falling back to
/// [`entity_local_bounds`].
pub fn compute_selection_bounds_with_model_bounds(
    map: &omni_map::Map,
    selection: &crate::mesh::SelectionState,
    model_bounds: &std::collections::BTreeMap<String, ([f32; 3], [f32; 3])>,
) -> Option<omni_map::Aabb> {
    if selection.selected_blocks.is_empty()
        && selection.selected_entities.is_empty()
        && selection.selected_faces.is_empty()
    {
        return None;
    }
    let mut mn = DVec3::splat(f64::INFINITY);
    let mut mx = DVec3::splat(f64::NEG_INFINITY);
    let mut any = false;

    for block in &map.blocks {
        if selection.hidden_ids.contains(&block.id) {
            continue;
        }
        let sel = selection.selected_blocks.contains(&block.id)
            || selection
                .selected_faces
                .iter()
                .any(|(bid, _)| bid == &block.id);
        if sel
            && let Some(bb) = crate::displacement::displacement_world_bounds(block)
                .or_else(|| block.bounds().ok())
        {
            mn = mn.min(bb.min);
            mx = mx.max(bb.max);
            any = true;
        }
    }
    for ent in &map.entities {
        if selection.hidden_ids.contains(&ent.id) {
            continue;
        }
        let ent_selected = selection.selected_entities.contains(&ent.id);
        if let Some(frame) = omni_map::OverlayFrame::from_entity(ent) {
            if ent_selected {
                for corner in frame.world_corners() {
                    mn = mn.min(corner);
                    mx = mx.max(corner);
                }
                any = true;
            }
        } else if ent.is_brush_entity() {
            for b in &ent.blocks {
                if selection.hidden_ids.contains(&b.id) {
                    continue;
                }
                let sel = ent_selected
                    || selection.selected_blocks.contains(&b.id)
                    || selection.selected_faces.iter().any(|(bid, _)| bid == &b.id);
                if sel
                    && let Some(bb) = crate::displacement::displacement_world_bounds(b)
                        .or_else(|| b.bounds().ok())
                {
                    mn = mn.min(bb.min);
                    mx = mx.max(bb.max);
                    any = true;
                }
            }
        } else if ent_selected && let Some(origin) = ent.origin() {
            let key = crate::model_mesh::entity_model_lookup_key(ent);
            let (lmin, lmax) = model_bounds
                .get(&key)
                .map(|&(a, b)| {
                    (
                        DVec3::from_array(a.map(f64::from)),
                        DVec3::from_array(b.map(f64::from)),
                    )
                })
                .unwrap_or_else(|| entity_local_bounds(&ent.classname));
            let wbb = crate::model_mesh::rotated_bounds_aabb(
                origin,
                lmin,
                lmax,
                crate::model_mesh::parse_source_angles(&ent.properties),
            );
            mn = mn.min(wbb.min);
            mx = mx.max(wbb.max);
            any = true;
        }
    }
    any.then(|| omni_map::Aabb::new(mn, mx).ok()).flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verified_empires_ground_offsets_and_bottom_anchored_bounds() {
        assert_eq!(
            empires_ground_offset("emp_imp_commander", DVec3::Z),
            DVec3::new(0.0, 0.0, 16.0)
        );
        assert_eq!(
            empires_ground_offset("emp_nf_commander", DVec3::Z),
            DVec3::new(0.0, 0.0, 90.0)
        );
        assert_eq!(
            empires_ground_offset("emp_building_imp_barracks", DVec3::Z),
            DVec3::ZERO
        );
        assert_eq!(
            empires_ground_offset("emp_resource_point", DVec3::Z),
            DVec3::new(0.0, 0.0, 10.0)
        );
        assert_eq!(
            empires_ground_offset("emp_info_player_imp", DVec3::Z),
            DVec3::new(0.0, 0.0, 8.0)
        );
        assert_eq!(
            empires_ground_offset("light", DVec3::Z),
            DVec3::new(0.0, 0.0, 128.0)
        );
        assert_eq!(
            empires_ground_offset("light", -DVec3::Z),
            DVec3::new(0.0, 0.0, -16.0)
        );

        let (p_min, p_max) = entity_local_bounds("emp_info_player_nf");
        assert!((p_min.z - 0.0).abs() < 1e-6 && (p_max.z - 72.0).abs() < 1e-6);

        let (nf_min, _) = entity_local_bounds("emp_nf_commander");
        assert!((nf_min.z + 82.5).abs() < 1e-6);
    }
}
