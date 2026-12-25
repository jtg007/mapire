//! Anti-aliased 2D vector Rotate Rings & golden sweep sector wedge for `gizmo_overlay_2d.rs`.
//!
//! Uses `glam::DVec2::from_angle` (`libm`, zero `std::f64` trig) for deterministic rendering.

use std::f64::consts::PI;

use egui::{Color32, Painter, Pos2, Rect, Shape, Stroke, pos2};
use glam::{DVec2, DVec3};
use omni_view::{Camera, GizmoHandle, project_world_to_norm};

use crate::gui::gizmo_overlay_2d::{
    COL_GOLD, COL_SHADOW, COL_WHITE, COL_X, COL_Y, COL_Z, GIZMO_SCREEN_PX,
};
use crate::gui::gizmo_overlay_2d_cage::{project_world_px, view_ray_dir_to};

const GRAZING_PLANE_SIN: f64 = 0.15;
const RING_SEGMENTS: usize = 48;
const DEG_TO_RAD: f64 = PI / 180.0;

#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_rotate_gizmo_2d(
    painter: &Painter,
    rect: Rect,
    camera: &Camera,
    aspect: f64,
    origin: DVec3,
    radius: f64,
    active: Option<GizmoHandle>,
    rotate_preview: Option<([f64; 3], [f64; 3], f64)>,
    start_angle_deg: Option<f64>,
) {
    let Some(center_px) = project_world_px(camera, rect, aspect, origin) else {
        return;
    };
    let r = radius.clamp(16.0, 2200.0);

    // Subtle trackball boundary circle.
    let screen_r = project_world_to_norm(camera, origin + camera.basis().1 * r, aspect)
        .map(|n1| {
            let p1 = pos2(
                rect.left() + (n1[0] as f32) * rect.width(),
                rect.top() + (n1[1] as f32) * rect.height(),
            );
            p1.distance(center_px)
        })
        .unwrap_or(GIZMO_SCREEN_PX as f32)
        .clamp(24.0, 220.0);
    painter.circle_stroke(
        center_px,
        screen_r,
        Stroke::new(1.1, Color32::from_rgba_unmultiplied(210, 225, 245, 52)),
    );

    // Active drag golden sweep sector wedge.
    if let Some((piv, ax, deg)) = rotate_preview
        && deg.abs() > 0.2
    {
        paint_rotate_sweep_wedge(
            painter,
            rect,
            camera,
            aspect,
            DVec3::from_array(piv),
            DVec3::from_array(ax),
            r,
            start_angle_deg.unwrap_or(0.0),
            deg,
        );
    }

    let view_to_cam = -view_ray_dir_to(camera, origin);
    let fwd = camera.basis().0.normalize_or_zero();
    let step = (2.0 * PI) / (RING_SEGMENTS as f64);

    for (handle, axis, u, v, base_col) in [
        (GizmoHandle::RotateX, DVec3::X, DVec3::Y, DVec3::Z, COL_X),
        (GizmoHandle::RotateY, DVec3::Y, DVec3::Z, DVec3::X, COL_Y),
        (GizmoHandle::RotateZ, DVec3::Z, DVec3::X, DVec3::Y, COL_Z),
    ] {
        // Skip unpickable edge-on rings in Ortho views so only the usable view-plane ring renders.
        if camera.kind.is_ortho() && fwd.dot(axis).abs() < GRAZING_PLANE_SIN {
            continue;
        }
        let is_active = active == Some(handle);
        let col = if is_active { COL_GOLD } else { base_col };
        for i in 0..RING_SEGMENTS {
            let a0 = (i as f64) * step;
            let a1 = ((i + 1) as f64) * step;
            let s0 = DVec2::from_angle(a0);
            let s1 = DVec2::from_angle(a1);
            let d0 = u * s0.x + v * s0.y;
            let d1 = u * s1.x + v * s1.y;
            let mid_dir = (d0 + d1) * 0.5;
            let front = camera.kind.is_ortho() || mid_dir.dot(view_to_cam) >= -0.06;
            let Some(p0) = project_world_px(camera, rect, aspect, origin + d0 * r) else {
                continue;
            };
            let Some(p1) = project_world_px(camera, rect, aspect, origin + d1 * r) else {
                continue;
            };
            if front {
                painter.line_segment(
                    [p0, p1],
                    Stroke::new(if is_active { 5.2 } else { 4.0 }, COL_SHADOW),
                );
                painter.line_segment(
                    [p0, p1],
                    Stroke::new(
                        if is_active { 3.4 } else { 2.4 },
                        Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 245),
                    ),
                );
            } else {
                painter.line_segment(
                    [p0, p1],
                    Stroke::new(
                        if is_active { 2.0 } else { 1.35 },
                        Color32::from_rgba_unmultiplied(
                            col.r(),
                            col.g(),
                            col.b(),
                            if is_active { 145 } else { 74 },
                        ),
                    ),
                );
            }
        }
    }

    painter.circle_filled(center_px, 4.5, COL_SHADOW);
    painter.circle_filled(center_px, 3.0, COL_WHITE);
}

#[allow(clippy::too_many_arguments)]
fn paint_rotate_sweep_wedge(
    painter: &Painter,
    rect: Rect,
    camera: &Camera,
    aspect: f64,
    pivot: DVec3,
    axis: DVec3,
    radius: f64,
    start_deg: f64,
    delta_deg: f64,
) {
    let n = axis.normalize_or_zero();
    if n.length_squared() < 0.5 {
        return;
    }
    let Some(center_px) = project_world_px(camera, rect, aspect, pivot) else {
        return;
    };
    let ref_axis = if n.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
    let u = ref_axis.cross(n).normalize_or_zero();
    let v = n.cross(u).normalize_or_zero();

    let steps = ((delta_deg.abs() / 6.0).ceil() as usize).clamp(4, 48);
    let fill = Color32::from_rgba_unmultiplied(255, 213, 79, 52);
    let mut prev_px: Option<Pos2> = None;
    let mut first_px: Option<Pos2> = None;
    for i in 0..=steps {
        let frac = (i as f64) / (steps as f64);
        let sc = DVec2::from_angle((start_deg + delta_deg * frac) * DEG_TO_RAD);
        let p = pivot + (u * sc.x + v * sc.y) * radius;
        let Some(px) = project_world_px(camera, rect, aspect, p) else {
            prev_px = None;
            continue;
        };
        if first_px.is_none() {
            first_px = Some(px);
        }
        if let Some(p_prev) = prev_px {
            painter.add(Shape::convex_polygon(
                vec![center_px, p_prev, px],
                fill,
                Stroke::NONE,
            ));
        }
        prev_px = Some(px);
    }
    let spoke = Stroke::new(1.5, Color32::from_rgba_unmultiplied(255, 224, 110, 220));
    if let Some(p0) = first_px {
        painter.line_segment([center_px, p0], spoke);
    }
    if let Some(p1) = prev_px {
        painter.line_segment([center_px, p1], spoke);
    }
}
