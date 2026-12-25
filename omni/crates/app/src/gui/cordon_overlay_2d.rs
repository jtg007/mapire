//! Interactive 6-handle draggable Cordon Box overlay (`-X/+X/-Y/+Y/-Z/+Z`) across 3D and Ortho
//! viewports, with transient drag preview and `GestureGate`-protected single-undo commit.

use egui::{Color32, CornerRadius, FontId, Painter, Pos2, Rect, Stroke, StrokeKind, pos2, vec2};
use glam::DVec3;
use omni_session::Session;
use omni_view::Camera;

use crate::gui::gizmo_overlay_2d_cage::project_world_px;
use crate::gui::studio_42b_state::CordonDragState;

pub(crate) const MIN_CORDON_EXTENT_HU: f64 = 16.0;
const HANDLE_HIT_RADIUS_PX: f32 = 14.0;
const HANDLE_DRAW_RADIUS_PX: f32 = 6.5;

const COL_CORDON_ACTIVE: Color32 = Color32::from_rgb(0xFF, 0x94, 0x24);
const COL_CORDON_IDLE: Color32 = Color32::from_rgb(0xC0, 0x7A, 0x3D);
const COL_CORDON_DRAG: Color32 = Color32::from_rgb(0xFF, 0xD1, 0x66);
const COL_BADGE_BG: Color32 = Color32::from_rgba_premultiplied(0x16, 0x12, 0x0C, 0xEB);

/// Canonical fallback Cordon bounds when a map has no saved `cordon_raw` block yet.
pub(crate) const DEFAULT_CORDON_BOUNDS: ([f64; 3], [f64; 3]) =
    ([-512.0, -512.0, -128.0], [512.0, 512.0, 512.0]);

/// Human-readable face labels for the 6 Cordon face handles (`0..6`).
pub(crate) const CORDON_HANDLE_LABELS: [&str; 6] = ["-X", "+X", "-Y", "+Y", "-Z", "+Z"];

/// Returns the active display bounds (transient drag preview first, else session bounds).
pub(crate) fn effective_cordon_bounds(
    session: &Session,
    drag: Option<&CordonDragState>,
) -> ([f64; 3], [f64; 3]) {
    if let Some(d) = drag {
        return d.preview_bounds;
    }
    session
        .cordon_bounds()
        .map(|bb| (bb.min.to_array(), bb.max.to_array()))
        .unwrap_or(DEFAULT_CORDON_BOUNDS)
}

/// Returns the world-space center position and outward unit normal for handle `0..6`.
pub(crate) fn cordon_handle_pose(bounds: ([f64; 3], [f64; 3]), idx: usize) -> (DVec3, DVec3) {
    let lo = DVec3::from_array(bounds.0);
    let hi = DVec3::from_array(bounds.1);
    let c = (lo + hi) * 0.5;
    match idx {
        0 => (DVec3::new(lo.x, c.y, c.z), DVec3::NEG_X),
        1 => (DVec3::new(hi.x, c.y, c.z), DVec3::X),
        2 => (DVec3::new(c.x, lo.y, c.z), DVec3::NEG_Y),
        3 => (DVec3::new(c.x, hi.y, c.z), DVec3::Y),
        4 => (DVec3::new(c.x, c.y, lo.z), DVec3::NEG_Z),
        _ => (DVec3::new(c.x, c.y, hi.z), DVec3::Z),
    }
}

/// Finds the nearest draggable Cordon handle screen position under `norm` (`0..=1`).
pub(crate) fn pick_cordon_handle(
    camera: &Camera,
    pane_rect: Rect,
    aspect: f64,
    norm: [f64; 2],
    bounds: ([f64; 3], [f64; 3]),
) -> Option<usize> {
    let cursor = pos2(
        pane_rect.left() + (norm[0] as f32) * pane_rect.width(),
        pane_rect.top() + (norm[1] as f32) * pane_rect.height(),
    );
    let mut best: Option<(usize, f32)> = None;
    for idx in 0..6 {
        let (pos, _) = cordon_handle_pose(bounds, idx);
        let Some(px) = project_world_px(camera, pane_rect, aspect, pos) else {
            continue;
        };
        let dist = px.distance(cursor);
        if dist <= HANDLE_HIT_RADIUS_PX && best.is_none_or(|(_, bd)| dist < bd) {
            best = Some((idx, dist));
        }
    }
    best.map(|(i, _)| i)
}

/// Computes a drag plane containing the handle normal that faces the camera stably.
pub(crate) fn begin_cordon_drag(
    handle: usize,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    bounds: ([f64; 3], [f64; 3]),
) -> Option<CordonDragState> {
    let (h_pos, axis) = cordon_handle_pose(bounds, handle);
    let (fwd, _, _) = camera.basis();
    let cam_dir = if camera.kind.is_ortho() {
        fwd.normalize_or_zero()
    } else {
        (h_pos - camera.position).normalize_or_zero()
    };
    let tangent = axis.cross(cam_dir);
    let plane_normal = if tangent.length_squared() < 1e-4 {
        let fallback = if axis.z.abs() < 0.9 {
            DVec3::Z
        } else {
            DVec3::X
        };
        axis.cross(fallback).cross(axis).normalize_or_zero()
    } else {
        tangent.cross(axis).normalize_or_zero()
    };
    let ray = camera.screen_ray(norm[0], norm[1], aspect);
    let start_world = Camera::project_ray_to_plane(ray, h_pos, plane_normal)?;
    Some(CordonDragState {
        handle,
        preview_bounds: bounds,
        start_bounds: bounds,
        start_world,
        drag_plane_normal: plane_normal,
    })
}

/// Updates `drag.preview_bounds` transiently along the handle axis (snapped to `grid` unless `ctrl`).
pub(crate) fn update_cordon_drag(
    drag: &mut CordonDragState,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    grid: f64,
    ctrl: bool,
) -> bool {
    let (_, axis) = cordon_handle_pose(drag.start_bounds, drag.handle);
    let ray = camera.screen_ray(norm[0], norm[1], aspect);
    let Some(hit) = Camera::project_ray_to_plane(ray, drag.start_world, drag.drag_plane_normal)
    else {
        return false;
    };
    let raw_delta = (hit - drag.start_world).dot(axis);
    let snapped_delta = if !ctrl && grid >= 1.0 {
        (raw_delta / grid).round() * grid
    } else {
        raw_delta
    };
    let mut lo = drag.start_bounds.0;
    let mut hi = drag.start_bounds.1;
    match drag.handle {
        0 => lo[0] = (lo[0] - snapped_delta).min(hi[0] - MIN_CORDON_EXTENT_HU),
        1 => hi[0] = (hi[0] + snapped_delta).max(lo[0] + MIN_CORDON_EXTENT_HU),
        2 => lo[1] = (lo[1] - snapped_delta).min(hi[1] - MIN_CORDON_EXTENT_HU),
        3 => hi[1] = (hi[1] + snapped_delta).max(lo[1] + MIN_CORDON_EXTENT_HU),
        4 => lo[2] = (lo[2] - snapped_delta).min(hi[2] - MIN_CORDON_EXTENT_HU),
        _ => hi[2] = (hi[2] + snapped_delta).max(lo[2] + MIN_CORDON_EXTENT_HU),
    }
    let next = (lo, hi);
    if next != drag.preview_bounds {
        drag.preview_bounds = next;
        true
    } else {
        false
    }
}

/// Paints the 6 draggable Cordon Box face handles and live `W x D x H HU` size badge.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_cordon_handles_overlay(
    painter: &Painter,
    pane_rect: Rect,
    camera: &Camera,
    aspect: f64,
    bounds: ([f64; 3], [f64; 3]),
    cordon_active: bool,
    drag: Option<&CordonDragState>,
) {
    if pane_rect.width() < 24.0 || pane_rect.height() < 24.0 {
        return;
    }
    let base_col = if cordon_active {
        COL_CORDON_ACTIVE
    } else {
        COL_CORDON_IDLE
    };
    let dragging_handle = drag.map(|d| d.handle);
    let label_font = FontId::monospace(9.0);

    for (idx, lbl) in CORDON_HANDLE_LABELS.iter().enumerate() {
        let (world_pos, _) = cordon_handle_pose(bounds, idx);
        let Some(pt) = project_world_px(camera, pane_rect, aspect, world_pos) else {
            continue;
        };
        if !pane_rect.contains(pt) {
            continue;
        }
        let is_drag = dragging_handle == Some(idx);
        let col = if is_drag { COL_CORDON_DRAG } else { base_col };
        let r = if is_drag {
            HANDLE_DRAW_RADIUS_PX + 2.0
        } else {
            HANDLE_DRAW_RADIUS_PX
        };
        painter.circle(pt, r, col, Stroke::new(1.5, Color32::BLACK));
        let galley = painter.layout_no_wrap((*lbl).to_owned(), label_font.clone(), Color32::WHITE);
        let pill =
            Rect::from_center_size(pos2(pt.x, pt.y - r - 9.0), galley.size() + vec2(6.0, 2.0));
        painter.rect(
            pill,
            CornerRadius::same(3),
            COL_BADGE_BG,
            Stroke::new(1.0, col),
            StrokeKind::Inside,
        );
        painter.galley(pill.min + vec2(3.0, 1.0), galley, col);
    }

    let sz = [
        (bounds.1[0] - bounds.0[0]).abs(),
        (bounds.1[1] - bounds.0[1]).abs(),
        (bounds.1[2] - bounds.0[2]).abs(),
    ];
    let center = DVec3::from_array([
        (bounds.0[0] + bounds.1[0]) * 0.5,
        (bounds.0[1] + bounds.1[1]) * 0.5,
        bounds.1[2] + 24.0,
    ]);
    let badge_anchor = project_world_px(camera, pane_rect, aspect, center)
        .filter(|p| pane_rect.contains(*p))
        .unwrap_or_else(|| pos2(pane_rect.center().x, pane_rect.top() + 56.0));
    paint_size_badge(painter, badge_anchor, sz, cordon_active, base_col);
}

fn paint_size_badge(painter: &Painter, pt: Pos2, sz: [f64; 3], active: bool, border: Color32) {
    let state_tag = if active { "ON" } else { "OFF" };
    let text = format!(
        "Cordon [{state_tag}] {:.0} x {:.0} x {:.0} HU",
        sz[0], sz[1], sz[2]
    );
    let font = FontId::monospace(10.0);
    let galley = painter.layout_no_wrap(text, font, Color32::WHITE);
    let pad = vec2(6.0, 3.0);
    let rect = Rect::from_center_size(pt, galley.size() + pad * 2.0);
    painter.rect(
        rect,
        CornerRadius::same(4),
        COL_BADGE_BG,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    painter.galley(rect.min + pad, galley, Color32::from_rgb(0xFF, 0xE8, 0xC2));
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_view::{Camera, ViewKind};

    #[test]
    fn cordon_handle_drag_updates_single_axis_and_clamps_min_extent() {
        let mut cam = Camera::default_for(ViewKind::TopXY);
        cam.position = DVec3::new(0.0, 0.0, 1024.0);
        let bounds = ([-256.0, -256.0, -64.0], [256.0, 256.0, 256.0]);
        let start_norm =
            omni_view::project_world_to_norm(&cam, DVec3::new(256.0, 0.0, 96.0), 1.0).unwrap();
        let mut drag = begin_cordon_drag(1, &cam, start_norm, 1.0, bounds).unwrap();
        let out_norm =
            omni_view::project_world_to_norm(&cam, DVec3::new(384.0, 0.0, 96.0), 1.0).unwrap();
        assert!(update_cordon_drag(
            &mut drag, &cam, out_norm, 1.0, 16.0, false
        ));
        assert!((drag.preview_bounds.1[0] - 384.0).abs() < 16.5);
        assert_eq!(drag.preview_bounds.0, bounds.0);

        let min_norm =
            omni_view::project_world_to_norm(&cam, DVec3::new(-999.0, 0.0, 96.0), 1.0).unwrap();
        update_cordon_drag(&mut drag, &cam, min_norm, 1.0, 16.0, false);
        assert!(drag.preview_bounds.1[0] >= drag.preview_bounds.0[0] + MIN_CORDON_EXTENT_HU);
    }
}
