use std::f64::consts::TAU;

use glam::{DVec2, DVec3};
use omni_map::Aabb;

use crate::overlays::{
    OverlayState, SculptBrushPreview, WaterDepthMarker, append_wire_aabb, push_line,
};
use crate::vertex::LineVertex;

/// Crisp cyan-blue color for `.prt` VVIS leaf portal wireframe edges.
pub(crate) const PORTAL_EDGE_COLOR: [f32; 4] = [0.18, 0.78, 0.96, 1.0];

/// High-visibility warm amber/orange for an active Cordon volume wireframe.
pub(crate) const CORDON_ACTIVE_COLOR: [f32; 4] = [1.0, 0.58, 0.14, 1.0];

/// Muted amber/orange for an inactive Cordon volume wireframe.
pub(crate) const CORDON_INACTIVE_COLOR: [f32; 4] = [0.75, 0.48, 0.24, 1.0];

/// Crisp violet accent color for resolved `func_instance` preview wireframe edges.
pub(crate) const INSTANCE_PREVIEW_COLOR: [f32; 4] = [0.64, 0.48, 0.98, 1.0];

/// Crisp gold color for the Ramp sculpt tool start-to-center line.
pub(crate) const SCULPT_RAMP_LINE_COLOR: [f32; 4] = [1.0, 0.80, 0.20, 1.0];

/// Emerald color for `ShallowFord <= 48 HU` water depth markers.
pub(crate) const WATER_DEPTH_SHALLOW_COLOR: [f32; 4] = [0.18, 0.88, 0.56, 0.76];

/// Amber color for `Caution 48..64 HU` water depth markers.
pub(crate) const WATER_DEPTH_CAUTION_COLOR: [f32; 4] = [0.98, 0.76, 0.22, 0.90];

/// Crimson color for `Drown > 64 HU` water depth markers.
pub(crate) const WATER_DEPTH_DROWN_COLOR: [f32; 4] = [0.96, 0.28, 0.28, 0.94];

/// Bright gold color for the 3D road spline preview centerline.
pub(crate) const ROAD_SPLINE_COLOR: [f32; 4] = [1.0, 0.80, 0.22, 0.96];

/// Slightly softer gold color for perpendicular `384 HU` road bench width ticks.
pub(crate) const ROAD_SPLINE_TICK_COLOR: [f32; 4] = [0.96, 0.74, 0.20, 0.82];

const WATER_DEPTH_SHALLOW_RADIUS: f32 = 12.0;
const WATER_DEPTH_ALERT_RADIUS: f32 = 13.5;
const WATER_DEPTH_MARKER_LIFT_Z: f64 = 2.5;
const ROAD_SPLINE_LIFT_Z: f64 = 6.0;
const ROAD_HALF_WIDTH_HU: f64 = 192.0;

const SCULPT_RING_SEGMENTS: usize = 48;

pub(crate) fn append_colored_edges(
    edges: &[([f64; 3], [f64; 3])],
    color: [f32; 4],
    lines: &mut Vec<LineVertex>,
) {
    lines.reserve(edges.len().saturating_mul(2));
    for &(a_raw, b_raw) in edges {
        let a = DVec3::from_array(a_raw);
        let b = DVec3::from_array(b_raw);
        if !a.is_finite() || !b.is_finite() {
            continue;
        }
        push_line(lines, a.as_vec3().to_array(), b.as_vec3().to_array(), color);
    }
}

/// Emits `.prt` VVIS leaf portal wireframe segments into `lines`.
pub(crate) fn append_portal_edges(edges: &[([f64; 3], [f64; 3])], lines: &mut Vec<LineVertex>) {
    append_colored_edges(edges, PORTAL_EDGE_COLOR, lines);
}

/// Emits resolved `func_instance` preview wireframe segments into `lines`.
pub(crate) fn append_instance_preview_edges(
    edges: &[([f64; 3], [f64; 3])],
    lines: &mut Vec<LineVertex>,
) {
    append_colored_edges(edges, INSTANCE_PREVIEW_COLOR, lines);
}

/// Emits concentric 3D sculpt brush rings tangent to `preview.normal` (via `DVec2::from_angle`),
/// a center normal tick, and an optional gold Ramp line (`ramp_start -> center`).
pub(crate) fn append_sculpt_brush_preview(
    preview: &SculptBrushPreview,
    lines: &mut Vec<LineVertex>,
) {
    let center = DVec3::from_array(preview.center);
    if !center.is_finite() || !preview.radius_hu.is_finite() || preview.radius_hu <= 0.0 {
        return;
    }
    let raw_n = DVec3::from_array(preview.normal);
    let n = if raw_n.is_finite() {
        let unit = raw_n.normalize_or_zero();
        if unit.length_squared() > 0.25 {
            unit
        } else {
            DVec3::Z
        }
    } else {
        DVec3::Z
    };
    let ref_axis = if n.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
    let u = ref_axis.cross(n).normalize_or_zero();
    let v = n.cross(u).normalize_or_zero();
    let lifted = center + n * 1.5;

    emit_tangent_ring(lifted, u, v, preview.radius_hu, preview.color, lines);

    if preview.inner_radius_hu.is_finite()
        && preview.inner_radius_hu > 0.5
        && preview.inner_radius_hu < preview.radius_hu - 0.5
    {
        let inner_col = [
            preview.color[0],
            preview.color[1],
            preview.color[2],
            (preview.color[3] * 0.6).clamp(0.0, 1.0),
        ];
        emit_tangent_ring(lifted, u, v, preview.inner_radius_hu, inner_col, lines);
    }

    let tick_len = (preview.radius_hu * 0.28).clamp(8.0, 48.0);
    push_line(
        lines,
        lifted.as_vec3().to_array(),
        (lifted + n * tick_len).as_vec3().to_array(),
        preview.color,
    );

    if let Some(start_raw) = preview.ramp_start {
        let start = DVec3::from_array(start_raw);
        if start.is_finite() {
            push_line(
                lines,
                (start + n * 1.5).as_vec3().to_array(),
                lifted.as_vec3().to_array(),
                SCULPT_RAMP_LINE_COLOR,
            );
        }
    }
}

fn emit_tangent_ring(
    center: DVec3,
    u: DVec3,
    v: DVec3,
    radius: f64,
    color: [f32; 4],
    lines: &mut Vec<LineVertex>,
) {
    let step = TAU / (SCULPT_RING_SEGMENTS as f64);
    let mut prev = {
        let d = DVec2::from_angle(0.0);
        (center + u * (d.x * radius) + v * (d.y * radius))
            .as_vec3()
            .to_array()
    };
    for i in 1..=SCULPT_RING_SEGMENTS {
        let angle = if i == SCULPT_RING_SEGMENTS {
            0.0
        } else {
            (i as f64) * step
        };
        let d = DVec2::from_angle(angle);
        let curr = (center + u * (d.x * radius) + v * (d.y * radius))
            .as_vec3()
            .to_array();
        push_line(lines, prev, curr, color);
        prev = curr;
    }
}

/// Emits refined, shape-coded 3D water depth markers (`0` = hollow emerald diamond,
/// `1` = amber diamond + horizontal waterline bar, `2+` = crimson diamond + diagonal X-cross)
/// so all three tank ford-vs-drown bands read distinctly without clutter.
pub(crate) fn append_water_depth_markers(markers: &[WaterDepthMarker], out: &mut Vec<LineVertex>) {
    out.reserve(markers.len().saturating_mul(12));
    for marker in markers {
        let p = DVec3::from_array(marker.pos);
        if !p.is_finite() {
            continue;
        }
        let (color, r) = match marker.class {
            0 => (WATER_DEPTH_SHALLOW_COLOR, WATER_DEPTH_SHALLOW_RADIUS),
            1 => (WATER_DEPTH_CAUTION_COLOR, WATER_DEPTH_ALERT_RADIUS),
            _ => (WATER_DEPTH_DROWN_COLOR, WATER_DEPTH_ALERT_RADIUS),
        };
        let cx = p.x as f32;
        let cy = p.y as f32;
        let z = (p.z + WATER_DEPTH_MARKER_LIFT_Z) as f32;
        let d0 = [cx + r, cy, z];
        let d1 = [cx, cy + r, z];
        let d2 = [cx - r, cy, z];
        let d3 = [cx, cy - r, z];
        push_line(out, d0, d1, color);
        push_line(out, d1, d2, color);
        push_line(out, d2, d3, color);
        push_line(out, d3, d0, color);
        if marker.class == 1 {
            let bar_r = r * 0.65;
            push_line(out, [cx - bar_r, cy, z], [cx + bar_r, cy, z], color);
        } else if marker.class >= 2 {
            let x_r = r * 0.70;
            push_line(out, [cx - x_r, cy - x_r, z], [cx + x_r, cy + x_r, z], color);
            push_line(out, [cx - x_r, cy + x_r, z], [cx + x_r, cy - x_r, z], color);
        }
    }
}

/// Emits a bright gold 3D road spline centerline (`+6 HU` lifted) plus perpendicular `192 HU`
/// half-width bench tick marks at each control point (`384 HU` full tank road width).
pub(crate) fn append_road_spline_preview(points: &[[f64; 3]], out: &mut Vec<LineVertex>) {
    let valid: Vec<DVec3> = points
        .iter()
        .copied()
        .map(DVec3::from_array)
        .filter(|p| p.is_finite())
        .collect();
    if valid.len() < 2 {
        return;
    }
    out.reserve(valid.len().saturating_mul(4));
    let lift = DVec3::new(0.0, 0.0, ROAD_SPLINE_LIFT_Z);
    for pair in valid.windows(2) {
        push_line(
            out,
            (pair[0] + lift).as_vec3().to_array(),
            (pair[1] + lift).as_vec3().to_array(),
            ROAD_SPLINE_COLOR,
        );
    }
    for i in 0..valid.len() {
        let raw_dir = if i == 0 {
            valid[1] - valid[0]
        } else if i + 1 == valid.len() {
            valid[i] - valid[i - 1]
        } else {
            let span = valid[i + 1] - valid[i - 1];
            if span.truncate().length_squared() > 1e-6 {
                span
            } else {
                valid[i + 1] - valid[i]
            }
        };
        let t_xy = DVec3::new(raw_dir.x, raw_dir.y, 0.0).normalize_or_zero();
        if t_xy.length_squared() < 0.25 {
            continue;
        }
        let perp = DVec3::new(-t_xy.y, t_xy.x, 0.0) * ROAD_HALF_WIDTH_HU;
        let center = valid[i] + lift;
        push_line(
            out,
            (center - perp).as_vec3().to_array(),
            (center + perp).as_vec3().to_array(),
            ROAD_SPLINE_TICK_COLOR,
        );
    }
}

/// Compares all `OverlayState` fields that affect the static `SceneMesh` (ignoring fields managed
/// incrementally by dedicated GPU stores: `disp_overrides`, `sculpt_brush_preview`,
/// `particle_billboards`, grid uniforms, and `z_cutaway_max`).
pub(crate) fn static_overlays_eq(a: &OverlayState, b: &OverlayState) -> bool {
    a.leak_polyline == b.leak_polyline
        && a.box_preview == b.box_preview
        && a.clip_plane_preview == b.clip_plane_preview
        && a.active_gizmo == b.active_gizmo
        && a.move_preview_delta == b.move_preview_delta
        && a.show_move_gizmo == b.show_move_gizmo
        && a.gizmo_mode == b.gizmo_mode
        && a.gizmo_scale_hu == b.gizmo_scale_hu
        && a.rotate_preview == b.rotate_preview
        && a.deform_preview_moves == b.deform_preview_moves
        && a.face_resize_preview == b.face_resize_preview
        && a.render_3d_gizmo_handles == b.render_3d_gizmo_handles
        && a.portal_edges == b.portal_edges
        && a.cordon_box == b.cordon_box
        && a.cordon_active == b.cordon_active
        && a.instance_preview_edges == b.instance_preview_edges
        && a.fgd_helper_edges == b.fgd_helper_edges
        && a.water_depth_markers == b.water_depth_markers
        && a.road_spline_preview == b.road_spline_preview
        && a.show_collision_ghost == b.show_collision_ghost
        && a.collision_ghost_hulls == b.collision_ghost_hulls
        && a.collision_ghost_blocked_ids == b.collision_ghost_blocked_ids
        && a.heatmap_cells == b.heatmap_cells
        && a.emp_tactical_overlays == b.emp_tactical_overlays
        && a.artillery_rings == b.artillery_rings
        && a.sightline_overlays == b.sightline_overlays
        && a.symmetry_axis == b.symmetry_axis
        && a.zone_preview == b.zone_preview
        && a.chalk_overlays == b.chalk_overlays
        && a.ghost_preview == b.ghost_preview
}

/// Clones only the static `SceneMesh`-affecting fields of `OverlayState` (never clones
/// `disp_overrides` or `particle_billboards`).
pub(crate) fn clone_static_overlays(src: &OverlayState) -> OverlayState {
    OverlayState {
        show_grid: src.show_grid,
        grid_size: src.grid_size,
        grid_extent: src.grid_extent,
        grid_plane_z: src.grid_plane_z,
        leak_polyline: src.leak_polyline.clone(),
        box_preview: src.box_preview,
        clip_plane_preview: src.clip_plane_preview.clone(),
        active_gizmo: src.active_gizmo,
        move_preview_delta: src.move_preview_delta,
        show_move_gizmo: src.show_move_gizmo,
        gizmo_mode: src.gizmo_mode,
        gizmo_scale_hu: src.gizmo_scale_hu,
        rotate_preview: src.rotate_preview,
        deform_preview_moves: src.deform_preview_moves.clone(),
        face_resize_preview: src.face_resize_preview,
        render_3d_gizmo_handles: src.render_3d_gizmo_handles,
        portal_edges: src.portal_edges.clone(),
        cordon_box: src.cordon_box,
        cordon_active: src.cordon_active,
        instance_preview_edges: src.instance_preview_edges.clone(),
        z_cutaway_max: src.z_cutaway_max,
        fgd_helper_edges: src.fgd_helper_edges.clone(),
        particle_billboards: Vec::new(),
        disp_overrides: Default::default(),
        sculpt_brush_preview: None,
        water_depth_markers: src.water_depth_markers.clone(),
        road_spline_preview: src.road_spline_preview.clone(),
        show_collision_ghost: src.show_collision_ghost,
        collision_ghost_hulls: src.collision_ghost_hulls.clone(),
        collision_ghost_blocked_ids: src.collision_ghost_blocked_ids.clone(),
        heatmap_cells: src.heatmap_cells.clone(),
        emp_tactical_overlays: src.emp_tactical_overlays.clone(),
        artillery_rings: src.artillery_rings.clone(),
        sightline_overlays: src.sightline_overlays.clone(),
        symmetry_axis: src.symmetry_axis,
        zone_preview: src.zone_preview.clone(),
        playtest_overlay: None,
        chalk_overlays: src.chalk_overlays.clone(),
        ghost_preview: src.ghost_preview.clone(),
    }
}

/// Updates cached finite Z-cutaway plane and returns `true` when GPU uniforms must re-render.
pub(crate) fn sync_cutaway(current: &mut Option<f64>, next_raw: Option<f64>) -> bool {
    let next = next_raw.filter(|z| z.is_finite());
    let changed = match (*current, next) {
        (None, None) => false,
        (Some(a), Some(b)) => (a - b).abs() > 1e-4,
        _ => true,
    };
    if changed {
        *current = next;
    }
    changed
}

/// Emits the 12 axis-aligned bounding-box wireframe edges for a Cordon volume.
pub(crate) fn append_cordon_box(
    min_raw: [f64; 3],
    max_raw: [f64; 3],
    active: bool,
    lines: &mut Vec<LineVertex>,
) {
    let a = DVec3::from_array(min_raw);
    let b = DVec3::from_array(max_raw);
    if !a.is_finite() || !b.is_finite() {
        return;
    }
    let aabb = Aabb {
        min: a.min(b),
        max: a.max(b),
    };
    let color = if active {
        CORDON_ACTIVE_COLOR
    } else {
        CORDON_INACTIVE_COLOR
    };
    append_wire_aabb(aabb, color, lines);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overlay_playtest::PlaytestOverlay;

    #[test]
    fn static_overlays_eq_ignores_dynamic_playtest_overlay() {
        let a = OverlayState::default();
        let b = OverlayState {
            playtest_overlay: Some(PlaytestOverlay {
                active: true,
                vehicle_yaw_deg: 33.0,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(static_overlays_eq(&a, &b));
        assert!(clone_static_overlays(&b).playtest_overlay.is_none());
    }
}
