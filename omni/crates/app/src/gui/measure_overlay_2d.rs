//! Anti-aliased 2D vector viewport overlays for `Measure (C)` tape & `Polygon` drawing preview.

use egui::{
    Align2, Color32, CornerRadius, FontId, Painter, Pos2, Rect, Stroke, StrokeKind, pos2, vec2,
};
use glam::DVec3;
use omni_session::GaugeClearanceStatus;
use omni_view::{Camera, MeasureReadout, polygon_preview_edges, scale_gauge_wireframe_edges};

use crate::gui::dock_measure::clearance_badge_text;
use crate::gui::gizmo_overlay_2d_cage::project_world_px;
use crate::gui::i18n::Lang;
use crate::gui::state::{BlockShapePreset, EditorUiState, ToolKind};
use crate::gui::tools::ToolController;

const COL_BLOCKED: Color32 = Color32::from_rgb(0xFF, 0x4A, 0x5A);
const COL_TIGHT: Color32 = Color32::from_rgb(0xFF, 0xCE, 0x4A);
const COL_PASS: Color32 = Color32::from_rgb(0x4A, 0xDE, 0x80);
const COL_POLY_CYAN: Color32 = Color32::from_rgb(0x38, 0xD9, 0xF5);
const COL_POLY_GOLD: Color32 = Color32::from_rgb(0xFF, 0xD5, 0x4F);

/// Renders active `Measure (C)` gauge/tape or `Polygon` wireframe preview inside one pane.
pub(crate) fn paint_measure_and_polygon_overlays(
    painter: &Painter,
    rect: Rect,
    camera: &Camera,
    aspect: f64,
    ui_state: &EditorUiState,
    tools: &ToolController,
) {
    if rect.width() < 24.0 || rect.height() < 24.0 {
        return;
    }
    if ui_state.tool == ToolKind::Measure
        && let Some(readout) = tools.measure_readout(ui_state)
    {
        paint_measure_overlay(painter, rect, camera, aspect, ui_state, readout);
    } else if ui_state.tool == ToolKind::Block
        && ui_state.block_preset == BlockShapePreset::Polygon
        && let Some((pts, cursor, z_base, height_hu)) = tools.polygon_preview(ui_state)
    {
        paint_polygon_overlay(
            painter,
            rect,
            camera,
            aspect,
            ui_state.lang,
            pts,
            cursor,
            z_base,
            height_hu,
        );
    }
}

fn paint_measure_overlay(
    painter: &Painter,
    rect: Rect,
    camera: &Camera,
    aspect: f64,
    ui_state: &EditorUiState,
    readout: MeasureReadout,
) {
    let col = match readout.status {
        GaugeClearanceStatus::Blocked => COL_BLOCKED,
        GaugeClearanceStatus::Tight => COL_TIGHT,
        GaugeClearanceStatus::Pass => COL_PASS,
    };
    let halo = Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 0x48);
    let edge_col = Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 0xD8);

    // 1. Scale gauge 3D wireframe box centered between start & end at min Z.
    let anchor = DVec3::new(
        (readout.start.x + readout.end.x) * 0.5,
        (readout.start.y + readout.end.y) * 0.5,
        readout.start.z.min(readout.end.z),
    );
    for (p0, p1) in scale_gauge_wireframe_edges(readout.gauge, anchor, ui_state.measure_yaw_deg) {
        if let (Some(a), Some(b)) = (
            project_world_px(camera, rect, aspect, p0),
            project_world_px(camera, rect, aspect, p1),
        ) {
            painter.line_segment([a, b], Stroke::new(1.5, edge_col));
        }
    }

    // 2. Glowing measuring tape line + end crosshairs.
    let p_start = project_world_px(camera, rect, aspect, readout.start);
    let p_end = project_world_px(camera, rect, aspect, readout.end);
    if let (Some(a), Some(b)) = (p_start, p_end) {
        painter.line_segment([a, b], Stroke::new(6.0, halo));
        painter.line_segment([a, b], Stroke::new(2.2, col));
        paint_crosshair(painter, a, col);
        paint_crosshair(painter, b, col);

        // 3. Centered distance & clearance pill.
        let mid = pos2((a.x + b.x) * 0.5, (a.y + b.y) * 0.5 - 24.0);
        let clamped_mid = pos2(
            mid.x.clamp(
                rect.left() + 120.0,
                (rect.right() - 120.0).max(rect.left() + 120.0),
            ),
            mid.y.clamp(
                rect.top() + 56.0,
                (rect.bottom() - 44.0).max(rect.top() + 56.0),
            ),
        );
        let de = ui_state.lang == Lang::De;
        let line1 = format!(
            "{:.0} HU ({:.1} m) · dX {:.0} dY {:.0} dZ {:.0} · {:.1}°",
            readout.dist_3d_hu,
            readout.dist_meters,
            readout.dx.abs(),
            readout.dy.abs(),
            readout.dz.abs(),
            readout.slope_deg
        );
        let (_, badge) = clearance_badge_text(readout, de);
        paint_measure_pill(painter, clamped_mid, &line1, &badge, col);
    } else if let Some(a) = p_start {
        paint_crosshair(painter, a, col);
    }
}

fn paint_crosshair(painter: &Painter, center: Pos2, col: Color32) {
    let r = 6.0;
    let shadow = Color32::from_rgba_unmultiplied(10, 12, 18, 210);
    painter.line_segment(
        [pos2(center.x - r, center.y), pos2(center.x + r, center.y)],
        Stroke::new(3.0, shadow),
    );
    painter.line_segment(
        [pos2(center.x, center.y - r), pos2(center.x, center.y + r)],
        Stroke::new(3.0, shadow),
    );
    painter.line_segment(
        [pos2(center.x - r, center.y), pos2(center.x + r, center.y)],
        Stroke::new(1.5, col),
    );
    painter.line_segment(
        [pos2(center.x, center.y - r), pos2(center.x, center.y + r)],
        Stroke::new(1.5, col),
    );
    painter.circle_filled(center, 2.5, Color32::WHITE);
}

fn paint_measure_pill(painter: &Painter, center: Pos2, line1: &str, badge: &str, col: Color32) {
    let f1 = FontId::proportional(11.0);
    let f2 = FontId::monospace(10.0);
    let g1 = painter.layout_no_wrap(line1.to_owned(), f1, Color32::from_rgb(0xEE, 0xF2, 0xF8));
    let g2 = painter.layout_no_wrap(badge.to_owned(), f2, col);
    let w = g1.size().x.max(g2.size().x) + 18.0;
    let h = g1.size().y + g2.size().y + 12.0;
    let box_rect = Rect::from_center_size(center, vec2(w, h));
    painter.rect(
        box_rect,
        CornerRadius::same(7),
        Color32::from_rgba_unmultiplied(0x13, 0x17, 0x20, 0xEC),
        Stroke::new(1.2, col),
        StrokeKind::Inside,
    );
    painter.galley(
        pos2(
            box_rect.center().x - g1.size().x * 0.5,
            box_rect.top() + 5.0,
        ),
        g1,
        Color32::from_rgb(0xEE, 0xF2, 0xF8),
    );
    painter.galley(
        pos2(
            box_rect.center().x - g2.size().x * 0.5,
            box_rect.bottom() - g2.size().y - 4.0,
        ),
        g2,
        col,
    );
}

#[allow(clippy::too_many_arguments)]
fn paint_polygon_overlay(
    painter: &Painter,
    rect: Rect,
    camera: &Camera,
    aspect: f64,
    lang: Lang,
    pts: &[[f64; 2]],
    cursor: Option<[f64; 2]>,
    z_base: f64,
    height_hu: f64,
) {
    let glow = Color32::from_rgba_unmultiplied(
        COL_POLY_CYAN.r(),
        COL_POLY_CYAN.g(),
        COL_POLY_CYAN.b(),
        0x44,
    );
    for (p0, p1) in polygon_preview_edges(pts, cursor, z_base, height_hu) {
        if let (Some(a), Some(b)) = (
            project_world_px(camera, rect, aspect, p0),
            project_world_px(camera, rect, aspect, p1),
        ) {
            painter.line_segment([a, b], Stroke::new(4.0, glow));
            painter.line_segment([a, b], Stroke::new(1.75, COL_POLY_CYAN));
        }
    }

    let can_close = pts.len() >= 3;
    for (idx, xy) in pts.iter().enumerate() {
        let world = DVec3::new(xy[0], xy[1], z_base);
        if let Some(px) = project_world_px(camera, rect, aspect, world) {
            let is_close_target = can_close && idx == 0;
            let dot_col = if is_close_target {
                COL_POLY_GOLD
            } else {
                COL_POLY_CYAN
            };
            let r = if is_close_target { 6.5 } else { 4.2 };
            painter.circle_filled(
                px,
                r + 2.0,
                Color32::from_rgba_unmultiplied(10, 14, 20, 190),
            );
            painter.circle_filled(px, r, dot_col);
            if is_close_target {
                painter.circle_stroke(px, r + 4.0, Stroke::new(1.5, COL_POLY_GOLD));
            }
        }
    }

    // Compact vertex count & extrusion height badge near bottom-center of pane.
    let de = lang == Lang::De;
    let badge_txt = if de {
        format!("{} Ecken · H {:.0} HU", pts.len(), height_hu)
    } else {
        format!("{} pts · H {:.0} HU", pts.len(), height_hu)
    };
    let font = FontId::monospace(10.5);
    let galley = painter.layout_no_wrap(badge_txt.clone(), font.clone(), COL_POLY_CYAN);
    let center = pos2(
        rect.center().x,
        (rect.bottom() - 56.0).max(rect.top() + 56.0),
    );
    let badge_rect = Rect::from_center_size(center, galley.size() + vec2(16.0, 8.0));
    painter.rect(
        badge_rect,
        CornerRadius::same(6),
        Color32::from_rgba_unmultiplied(0x13, 0x17, 0x20, 0xEC),
        Stroke::new(1.0, COL_POLY_CYAN),
        StrokeKind::Inside,
    );
    painter.text(
        badge_rect.center(),
        Align2::CENTER_CENTER,
        badge_txt,
        font,
        COL_POLY_CYAN,
    );
}
