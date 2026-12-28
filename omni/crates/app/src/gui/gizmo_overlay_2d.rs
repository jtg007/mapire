//! Crisp anti-aliased 2D vector Studio Gizmo overlay (`egui::Painter`) rendered per viewport pane.
//!
//! Uses exact shared 3D coordinates, `screen_space_gizmo_radius`, and `project_world_to_norm`
//! from `omni-view` so rendered vector handles and ray hit-testing match pixel-for-pixel across
//! Single View and all 4 Quad panes. All circular math uses `glam::DVec2::from_angle` (`libm`).

use std::f64::consts::PI;

use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Shape, Stroke, Vec2, vec2};
use glam::{DVec2, DVec3};
use omni_session::Session;
use omni_view::{Camera, GizmoHandle, GizmoMode, screen_space_gizmo_radius};

use crate::gui::gizmo_overlay_2d_cage::{
    FaceCageLayer, paint_face_cage_handles_2d, project_world_px, view_ray_dir_to,
};
use crate::gui::gizmo_overlay_2d_rotate::paint_rotate_gizmo_2d;
use crate::gui::gizmo_overlay_2d_subobj::{
    paint_axis_lock_guide_2d, paint_edge_handles_2d, paint_sub_axis_triad_2d,
    paint_vertex_handles_2d,
};
use crate::gui::state::{EditMode, EditorUiState, ToolKind};
use crate::gui::tools::ToolController;
use crate::gui::tools_drag::selected_face_handle;
use crate::gui::tools_drag_subobj::{active_sub_triad, selected_editable_block};
use crate::gui::tools_helpers::{selection_bounds, selection_gizmo_origin};

/// Shared on-screen target radius (logical pixels) for the Hybrid Studio Gizmo across drawing
/// and picking in both Single and Quad viewport panes.
pub(crate) const GIZMO_SCREEN_PX: f64 = 88.0;

pub(crate) const COL_X: Color32 = Color32::from_rgb(0xF2, 0x57, 0x64);
pub(crate) const COL_Y: Color32 = Color32::from_rgb(0x43, 0xD4, 0x7E);
pub(crate) const COL_Z: Color32 = Color32::from_rgb(0x4C, 0x9D, 0xFF);
pub(crate) const COL_GOLD: Color32 = Color32::from_rgb(0xFF, 0xD5, 0x4F);
pub(crate) const COL_WHITE: Color32 = Color32::from_rgb(0xF4, 0xF7, 0xFC);
pub(crate) const COL_SHADOW: Color32 = Color32::from_rgba_premultiplied(10, 12, 18, 148);

const COLLINEAR_AXIS_COS: f64 = 0.985;
const GRAZING_PLANE_SIN: f64 = 0.15;
const PLANE_START_FRAC: f64 = 0.25;
const PLANE_END_FRAC: f64 = 0.45;

/// Computes the exact screen-space world radius (HU) for `camera` and `pane_h_px` matching both
/// `paint_pane_gizmo_2d` and `pick_active_gizmo` ("Eine Karte").
pub(crate) fn compute_pane_gizmo_radius(
    session: &Session,
    ui_state: &EditorUiState,
    camera: &Camera,
    pane_h_px: f64,
) -> Option<f64> {
    if ui_state.tool != ToolKind::Select {
        return None;
    }
    if ui_state.edit_mode == EditMode::Face {
        let fh = selected_face_handle(session, ui_state)?;
        return Some(screen_space_gizmo_radius(
            camera,
            fh.center,
            pane_h_px,
            GIZMO_SCREEN_PX,
        ));
    }
    let bounds = selection_bounds(session)?;
    let gizmo_origin = selection_gizmo_origin(session, &bounds);
    Some(screen_space_gizmo_radius(
        camera,
        gizmo_origin,
        pane_h_px,
        GIZMO_SCREEN_PX,
    ))
}

/// Paints the anti-aliased 2D vector Studio Gizmo & Smart Block-Cage handles for one viewport pane.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_pane_gizmo_2d(
    painter: &Painter,
    rect: Rect,
    camera: &Camera,
    aspect: f64,
    session: &Session,
    ui_state: &EditorUiState,
    tools: &ToolController,
) {
    if ui_state.tool != ToolKind::Select || rect.width() < 24.0 || rect.height() < 24.0 {
        return;
    }
    let active = tools.active_gizmo();
    let pane_h = f64::from(rect.height());

    if ui_state.edit_mode == EditMode::Face {
        if let Some(fh) = selected_face_handle(session, ui_state) {
            let origin = tools
                .move_preview_delta()
                .map_or(fh.center, |d| fh.center + d);
            let r = screen_space_gizmo_radius(camera, origin, pane_h, GIZMO_SCREEN_PX);
            paint_face_pull_2d(
                painter,
                rect,
                camera,
                aspect,
                origin,
                fh.normal,
                r,
                active == Some(GizmoHandle::FacePull),
            );
        }
        return;
    }

    let Some(bounds) = selection_bounds(session) else {
        return;
    };
    let gizmo_base = selection_gizmo_origin(session, &bounds);
    let origin = tools
        .move_preview_delta()
        .map_or(gizmo_base, |d| gizmo_base + d);
    let r = screen_space_gizmo_radius(camera, gizmo_base, pane_h, GIZMO_SCREEN_PX);
    let single_block = selected_editable_block(session, ui_state).map(|(_, b)| b);
    let is_moving = tools.move_preview_delta().is_some();
    match ui_state.gizmo_mode {
        GizmoMode::Universal => {
            if !is_moving && let Some(blk) = single_block {
                paint_face_cage_handles_2d(
                    painter,
                    rect,
                    camera,
                    aspect,
                    blk,
                    active,
                    tools.face_resize_preview(),
                    r,
                    FaceCageLayer::RearOnly,
                );
            }
            paint_move_gizmo_2d(painter, rect, camera, aspect, origin, r, active);
            if !is_moving && let Some(blk) = single_block {
                paint_face_cage_handles_2d(
                    painter,
                    rect,
                    camera,
                    aspect,
                    blk,
                    active,
                    tools.face_resize_preview(),
                    r,
                    FaceCageLayer::FrontAndActive,
                );
            }
        }
        GizmoMode::Rotate => {
            paint_rotate_gizmo_2d(
                painter,
                rect,
                camera,
                aspect,
                origin,
                r,
                active,
                tools.rotate_preview(),
                tools.rotate_start_angle_deg(),
            );
        }
        GizmoMode::Vertex => {
            if let Some(blk) = single_block {
                let sel_pts = ui_state
                    .selected_sub_vertex
                    .as_ref()
                    .map(|(_, p)| p.as_slice());
                paint_vertex_handles_2d(painter, rect, camera, aspect, blk, active, sel_pts);
                if let Some((_, anchor, _)) = active_sub_triad(session, ui_state, camera) {
                    paint_sub_axis_triad_2d(painter, rect, camera, aspect, anchor, pane_h, active);
                }
            } else {
                paint_move_gizmo_2d(painter, rect, camera, aspect, origin, r, active);
            }
        }
        GizmoMode::Edge => {
            if let Some(blk) = single_block {
                let sel_pts = ui_state
                    .selected_sub_edge
                    .as_ref()
                    .map(|(_, p)| p.as_slice());
                paint_edge_handles_2d(painter, rect, camera, aspect, blk, active, sel_pts, r);
                if let Some((_, anchor, _)) = active_sub_triad(session, ui_state, camera) {
                    paint_sub_axis_triad_2d(painter, rect, camera, aspect, anchor, pane_h, active);
                }
            } else {
                paint_move_gizmo_2d(painter, rect, camera, aspect, origin, r, active);
            }
        }
    }
    if let Some((anchor, axis, _)) = tools.deform_axis_guide() {
        paint_axis_lock_guide_2d(painter, rect, camera, aspect, anchor, axis);
    }
}

fn paint_move_gizmo_2d(
    painter: &Painter,
    rect: Rect,
    camera: &Camera,
    aspect: f64,
    origin: DVec3,
    radius: f64,
    active: Option<GizmoHandle>,
) {
    let Some(center_px) = project_world_px(camera, rect, aspect, origin) else {
        return;
    };
    let ray_dir = view_ray_dir_to(camera, origin);
    let r = radius.clamp(14.0, 2400.0);

    // 1. Sleek translucent corner plane-drag parallelograms (XY, XZ, YZ).
    let p0 = r * PLANE_START_FRAC;
    let p1 = r * PLANE_END_FRAC;
    for (handle, u, v, normal, base_col) in [
        (GizmoHandle::PlaneXY, DVec3::X, DVec3::Y, DVec3::Z, COL_Z),
        (GizmoHandle::PlaneXZ, DVec3::X, DVec3::Z, DVec3::Y, COL_Y),
        (GizmoHandle::PlaneYZ, DVec3::Y, DVec3::Z, DVec3::X, COL_X),
    ] {
        if ray_dir.dot(normal).abs() < GRAZING_PLANE_SIN {
            continue;
        }
        let Some(c0) = project_world_px(camera, rect, aspect, origin + u * p0 + v * p0) else {
            continue;
        };
        let Some(c1) = project_world_px(camera, rect, aspect, origin + u * p1 + v * p0) else {
            continue;
        };
        let Some(c2) = project_world_px(camera, rect, aspect, origin + u * p1 + v * p1) else {
            continue;
        };
        let Some(c3) = project_world_px(camera, rect, aspect, origin + u * p0 + v * p1) else {
            continue;
        };
        let is_active = active == Some(handle);
        let col = if is_active { COL_GOLD } else { base_col };
        let fill_a = if is_active { 120 } else { 58 };
        let stroke_a = if is_active { 255 } else { 225 };
        painter.add(Shape::convex_polygon(
            vec![c0, c1, c2, c3],
            Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), fill_a),
            Stroke::new(
                if is_active { 2.0 } else { 1.35 },
                Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), stroke_a),
            ),
        ));
    }

    // 2. Depth-sorted sleek axis arrows (farther tips drawn first, closer tips & active on top).
    let (fwd, _, _) = camera.basis();
    let mut axes = [
        (GizmoHandle::AxisX, DVec3::X, "X", COL_X),
        (GizmoHandle::AxisY, DVec3::Y, "Y", COL_Y),
        (GizmoHandle::AxisZ, DVec3::Z, "Z", COL_Z),
    ];
    axes.sort_by(|a, b| {
        let a_act = active == Some(a.0);
        let b_act = active == Some(b.0);
        if a_act != b_act {
            return a_act.cmp(&b_act);
        }
        let da = (origin + a.1 * r - camera.position).dot(fwd);
        let db = (origin + b.1 * r - camera.position).dot(fwd);
        db.total_cmp(&da)
    });

    for (handle, dir, label, base_col) in axes {
        if ray_dir.dot(dir).abs() > COLLINEAR_AXIS_COS {
            continue;
        }
        let Some(start_px) = project_world_px(camera, rect, aspect, origin + dir * (r * 0.16))
        else {
            continue;
        };
        let Some(tip_px) = project_world_px(camera, rect, aspect, origin + dir * (r * 1.03)) else {
            continue;
        };
        let is_active = active == Some(handle);
        let col = if is_active { COL_GOLD } else { base_col };
        paint_sculpted_arrow_2d(painter, start_px, tip_px, col, is_active, Some(label));
    }

    // 3. ONE ultra-clean anti-aliased ceramic-white center ring (zero tangled 3-circle scribble!).
    let hub_active = active == Some(GizmoHandle::CenterFree);
    let hub_r = if hub_active { 11.0 } else { 9.0 };
    let ring_col = if hub_active { COL_GOLD } else { COL_WHITE };
    if hub_active {
        painter.circle_filled(
            center_px,
            hub_r + 4.0,
            Color32::from_rgba_unmultiplied(255, 213, 79, 55),
        );
    }
    painter.circle_filled(
        center_px,
        hub_r,
        if hub_active {
            Color32::from_rgba_unmultiplied(255, 213, 79, 58)
        } else {
            Color32::from_rgba_unmultiplied(16, 20, 28, 92)
        },
    );
    painter.circle_stroke(center_px, hub_r, Stroke::new(3.6, COL_SHADOW));
    painter.circle_stroke(
        center_px,
        hub_r,
        Stroke::new(if hub_active { 2.3 } else { 1.85 }, ring_col),
    );
    painter.circle_filled(center_px, 2.3, ring_col);
}

#[allow(clippy::too_many_arguments)]
fn paint_face_pull_2d(
    painter: &Painter,
    rect: Rect,
    camera: &Camera,
    aspect: f64,
    origin: DVec3,
    normal: DVec3,
    radius: f64,
    is_active: bool,
) {
    let n = normal.normalize_or_zero();
    if n.length_squared() < 0.5 || view_ray_dir_to(camera, origin).dot(n).abs() > COLLINEAR_AXIS_COS
    {
        return;
    }
    let Some(base_px) = project_world_px(camera, rect, aspect, origin) else {
        return;
    };
    let r = radius.clamp(16.0, 1800.0);
    let col = if is_active { COL_GOLD } else { COL_Z };

    // Subtle projected anchor ring tangent to the selected face.
    let ref_ax = if n.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
    let u = ref_ax.cross(n).normalize_or_zero();
    let v = n.cross(u).normalize_or_zero();
    let ring_r = (r * 0.16).max(6.0);
    let mut ring_pts = Vec::with_capacity(24);
    for i in 0..24 {
        let sc = DVec2::from_angle((i as f64) * (2.0 * PI / 24.0));
        let p = origin + (u * sc.x + v * sc.y) * ring_r;
        if let Some(px) = project_world_px(camera, rect, aspect, p) {
            ring_pts.push(px);
        }
    }
    if ring_pts.len() >= 12 {
        painter.add(Shape::closed_line(
            ring_pts,
            Stroke::new(
                1.6,
                Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 210),
            ),
        ));
    }

    if let Some(tip_px) = project_world_px(camera, rect, aspect, origin + n * (r * 1.04)) {
        paint_sculpted_arrow_2d(painter, base_px, tip_px, col, is_active, None);
    }
    painter.circle_filled(base_px, 4.2, COL_SHADOW);
    painter.circle_filled(base_px, 3.0, COL_WHITE);
}

/// Paints a sleek, anti-aliased sculpted vector arrow with dark drop shadow, crisp tapered head,
/// and optional clean axis glyph (`X`, `Y`, `Z`).
pub(crate) fn paint_sculpted_arrow_2d(
    painter: &Painter,
    start: Pos2,
    tip: Pos2,
    color: Color32,
    active: bool,
    label: Option<&str>,
) {
    let delta = tip - start;
    let len = delta.length();
    if len < 4.0 {
        return;
    }
    let dir = delta / len;
    let perp = vec2(-dir.y, dir.x);
    let head_len = if active { 16.0_f32 } else { 14.0_f32 }.min(len * 0.55);
    let head_half_w = if active { 6.2 } else { 5.2 };
    let shaft_end = tip - dir * (head_len * 0.82);

    // Subtle warm glow halo on active/hovered axis.
    if active {
        painter.line_segment(
            [start, shaft_end],
            Stroke::new(7.5, Color32::from_rgba_unmultiplied(255, 213, 79, 54)),
        );
    }
    // Dark shadow + crisp anti-aliased colored shaft.
    painter.line_segment(
        [start, shaft_end],
        Stroke::new(if active { 5.4 } else { 4.4 }, COL_SHADOW),
    );
    painter.line_segment(
        [start, shaft_end],
        Stroke::new(if active { 3.3 } else { 2.5 }, color),
    );

    // Sleek strictly-convex tapered arrowhead with crisp dark outline bevel.
    let base_center = tip - dir * head_len;
    let left = base_center + perp * head_half_w;
    let right = base_center - perp * head_half_w;
    painter.add(Shape::convex_polygon(
        vec![tip, left, right],
        color,
        Stroke::new(1.15, Color32::from_rgba_unmultiplied(12, 15, 22, 200)),
    ));

    // Crisp micro axis glyph floating cleanly beyond the arrowhead when not heavily foreshortened.
    if let Some(txt) = label
        && len >= 26.0
    {
        let label_pos = tip + dir * 11.0;
        let font = FontId::proportional(if active { 11.5 } else { 10.5 });
        let shadow_off: Vec2 = vec2(0.8, 1.0);
        painter.text(
            label_pos + shadow_off,
            Align2::CENTER_CENTER,
            txt,
            font.clone(),
            Color32::from_rgba_unmultiplied(8, 10, 14, 220),
        );
        painter.text(label_pos, Align2::CENTER_CENTER, txt, font, color);
    }
}
