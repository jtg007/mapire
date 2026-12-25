//! Pointer interaction, geometry math, rubberband/stroke overlay painting, VTF-matched color
//! palette helpers, and deterministic FNV-1a briefing/framing hashing (`Paket 6.3a`).

use egui::{Color32, CornerRadius, Pos2, Rect, Stroke, StrokeKind, pos2};
use omni_session::{
    MapBriefingConfig, MinimapAnnotation, MinimapAnnotationColor, MinimapOverview,
    MinimapStrokeKind, MinimapZoneOverlayKind, sector_code_at_world,
};

use crate::gui::chrome::UiAction;
use crate::gui::studio_63a_state::{MinimapEditTool, Release63aState, UiAction63a};
use crate::gui::theme;

const MIN_STROKE_STEP_HU: f64 = 24.0;
const MIN_ZONE_SPAN_HU: f64 = 32.0;
const ERASE_TOL_FRAC: f64 = 0.04;

/// Returns `(casing, fill)` RGB matching `omni_source::minimap_annotations`.
pub(crate) fn stroke_rgb(kind: MinimapStrokeKind) -> (Color32, Color32) {
    match kind {
        MinimapStrokeKind::MainRoad => (
            Color32::from_rgb(26, 22, 18),
            Color32::from_rgb(188, 170, 134),
        ),
        MinimapStrokeKind::FlankRoute => (
            Color32::from_rgb(24, 22, 14),
            Color32::from_rgb(226, 206, 132),
        ),
        MinimapStrokeKind::TunnelPath => (
            Color32::from_rgb(10, 24, 28),
            Color32::from_rgb(76, 230, 242),
        ),
    }
}

/// Returns `(fill, border)` RGBA matching `omni_source::minimap_annotations`.
pub(crate) fn zone_colors(kind: MinimapZoneOverlayKind) -> (Color32, Color32) {
    match kind {
        MinimapZoneOverlayKind::Tunnel => (
            Color32::from_rgba_unmultiplied(32, 198, 214, 62),
            Color32::from_rgba_unmultiplied(116, 248, 255, 224),
        ),
        MinimapZoneOverlayKind::Danger => (
            Color32::from_rgba_unmultiplied(214, 52, 46, 56),
            Color32::from_rgba_unmultiplied(252, 120, 96, 230),
        ),
        MinimapZoneOverlayKind::NoGo => (
            Color32::from_rgba_unmultiplied(20, 22, 26, 122),
            Color32::from_rgba_unmultiplied(238, 184, 62, 235),
        ),
        MinimapZoneOverlayKind::Objective => (
            Color32::from_rgba_unmultiplied(234, 188, 56, 52),
            Color32::from_rgba_unmultiplied(252, 218, 86, 230),
        ),
    }
}

/// Returns label foreground RGB matching `omni_source::minimap_annotations`.
pub(crate) fn label_rgb(color: MinimapAnnotationColor) -> Color32 {
    match color {
        MinimapAnnotationColor::Neutral => Color32::from_rgb(242, 246, 252),
        MinimapAnnotationColor::BeBlue => Color32::from_rgb(108, 184, 255),
        MinimapAnnotationColor::NfRed => Color32::from_rgb(255, 132, 92),
        MinimapAnnotationColor::Gold => Color32::from_rgb(252, 214, 82),
        MinimapAnnotationColor::Cyan => Color32::from_rgb(86, 238, 248),
    }
}

/// Clears active stroke, zone drag, and hover readout on close or tab switch.
pub(crate) fn clear_transient_drag(st: &mut Release63aState) {
    st.active_stroke_xy.clear();
    st.active_zone_start_xy = None;
    st.hover_readout = None;
}

/// Handles hover readout, click-to-teleport, polyline strokes, zone boxes, labels, and eraser.
pub(crate) fn handle_canvas_interaction(
    st: &mut Release63aState,
    ov: &MinimapOverview,
    rect: Rect,
    resp: &egui::Response,
    actions: &mut Vec<UiAction>,
) {
    if resp.hovered()
        && let Some(pos) = resp.hover_pos()
    {
        let [wx, wy] = px_to_world(ov, rect, pos);
        st.hover_readout = Some((sector_code_at_world(ov, wx, wy), [wx, wy]));
    } else if !resp.dragged() && st.active_stroke_xy.is_empty() && st.active_zone_start_xy.is_none()
    {
        st.hover_readout = None;
    }
    let Some(pos) = resp.interact_pointer_pos() else {
        return;
    };
    let [wx, wy] = px_to_world(ov, rect, pos);
    match st.edit_tool {
        MinimapEditTool::View if resp.clicked() => {
            actions.push(UiAction::Action63a(UiAction63a::TeleportFromMinimap([
                wx, wy,
            ])));
        }
        MinimapEditTool::MainRoad | MinimapEditTool::FlankRoute | MinimapEditTool::TunnelPath => {
            handle_stroke_drag(st, wx, wy, resp, actions);
        }
        MinimapEditTool::Zone => handle_zone_drag(st, wx, wy, resp, actions),
        MinimapEditTool::Label if resp.clicked() => {
            let raw = st.label_text.trim();
            let text = if raw.is_empty() { "POI" } else { raw }.to_owned();
            st.push_annotation_undo();
            st.draft
                .briefing
                .editor
                .annotations
                .push(MinimapAnnotation::Label {
                    pos_xy: [wx, wy],
                    text,
                    color: st.label_color,
                    scale: st.label_scale.clamp(0.6, 2.0),
                });
            st.preview_key = None;
            actions.push(UiAction::Action63a(UiAction63a::CommitMinimapEdits));
        }
        MinimapEditTool::Erase if resp.clicked() => {
            handle_erase_click(st, ov, rect, pos, wx, wy, actions);
        }
        _ => {}
    }
}

fn handle_stroke_drag(
    st: &mut Release63aState,
    wx: f64,
    wy: f64,
    resp: &egui::Response,
    actions: &mut Vec<UiAction>,
) {
    let kind = match st.edit_tool {
        MinimapEditTool::MainRoad => MinimapStrokeKind::MainRoad,
        MinimapEditTool::FlankRoute => MinimapStrokeKind::FlankRoute,
        _ => MinimapStrokeKind::TunnelPath,
    };
    if resp.drag_started() {
        st.active_stroke_xy.clear();
        st.active_stroke_xy.push([wx, wy]);
    } else if resp.dragged()
        && st
            .active_stroke_xy
            .last()
            .is_none_or(|p| dist_xy(*p, [wx, wy]) >= MIN_STROKE_STEP_HU)
    {
        st.active_stroke_xy.push([wx, wy]);
    }
    if resp.drag_stopped() {
        if st
            .active_stroke_xy
            .last()
            .is_some_and(|p| dist_xy(*p, [wx, wy]) >= 1.0)
        {
            st.active_stroke_xy.push([wx, wy]);
        }
        let pts = std::mem::take(&mut st.active_stroke_xy);
        if pts.len() >= 2 {
            st.push_annotation_undo();
            st.draft
                .briefing
                .editor
                .annotations
                .push(MinimapAnnotation::Polyline {
                    kind,
                    width_hu: st.stroke_width_hu.clamp(64.0, 640.0),
                    points_xy: pts,
                });
            st.preview_key = None;
            actions.push(UiAction::Action63a(UiAction63a::CommitMinimapEdits));
        }
    }
}

fn handle_zone_drag(
    st: &mut Release63aState,
    wx: f64,
    wy: f64,
    resp: &egui::Response,
    actions: &mut Vec<UiAction>,
) {
    if resp.drag_started() {
        st.active_zone_start_xy = Some([wx, wy]);
    }
    if resp.drag_stopped()
        && let Some(start) = st.active_zone_start_xy.take()
    {
        let min_xy = [start[0].min(wx), start[1].min(wy)];
        let max_xy = [start[0].max(wx), start[1].max(wy)];
        if (max_xy[0] - min_xy[0]) >= MIN_ZONE_SPAN_HU
            && (max_xy[1] - min_xy[1]) >= MIN_ZONE_SPAN_HU
        {
            st.push_annotation_undo();
            st.draft
                .briefing
                .editor
                .annotations
                .push(MinimapAnnotation::ZoneRect {
                    kind: st.zone_kind,
                    min_xy,
                    max_xy,
                });
            st.preview_key = None;
            actions.push(UiAction::Action63a(UiAction63a::CommitMinimapEdits));
        }
    }
}

/// Top-to-bottom paint-order eraser: `Label` badge box -> `Polyline` -> `ZoneRect`.
pub fn pick_top_annotation_to_erase(
    annotations: &[MinimapAnnotation],
    ov: &MinimapOverview,
    rect: Rect,
    click_px: Pos2,
    wx: f64,
    wy: f64,
) -> Option<usize> {
    let span = (ov.max_bounds_x - ov.min_bounds_x)
        .abs()
        .max((ov.min_bounds_y - ov.max_bounds_y).abs())
        .max(1.0);
    let hit_radius_hu = span * ERASE_TOL_FRAC;
    let s = (rect.width() / 1024.0).max(0.2);

    // 1. Labels (topmost layer) checked against rendered badge bounds in pixels (+6 px margin).
    for (i, ann) in annotations.iter().enumerate().rev() {
        if let MinimapAnnotation::Label {
            pos_xy,
            text,
            scale,
            ..
        } = ann
        {
            let sc = if scale.is_finite() {
                scale.clamp(0.4, 3.0)
            } else {
                1.0
            };
            let h = (18.0 * s * sc).max(7.0);
            let char_count = text.trim().chars().count().max(1) as f32;
            let w_px = (char_count * h * 0.62) + (h * 0.88).max(6.0);
            let h_px = h + (h * 0.70).max(5.5);
            let c = world_to_px(ov, rect, pos_xy[0], pos_xy[1]);
            let badge = Rect::from_center_size(c, egui::vec2(w_px, h_px)).expand(6.0);
            if badge.contains(click_px) {
                return Some(i);
            }
        }
    }
    // 2. Polylines (middle layer).
    for (i, ann) in annotations.iter().enumerate().rev() {
        if let MinimapAnnotation::Polyline {
            width_hu,
            points_xy,
            ..
        } = ann
            && !points_xy.is_empty()
        {
            let raw = if points_xy.len() == 1 {
                dist_xy(points_xy[0], [wx, wy])
            } else {
                points_xy
                    .windows(2)
                    .map(|w| point_to_seg_dist([wx, wy], w[0], w[1]))
                    .fold(f64::INFINITY, f64::min)
            };
            if raw <= (width_hu * 0.5).max(hit_radius_hu) {
                return Some(i);
            }
        }
    }
    // 3. ZoneRects (background layer).
    for (i, ann) in annotations.iter().enumerate().rev() {
        if let MinimapAnnotation::ZoneRect { min_xy, max_xy, .. } = ann {
            let cx = wx.clamp(min_xy[0].min(max_xy[0]), min_xy[0].max(max_xy[0]));
            let cy = wy.clamp(min_xy[1].min(max_xy[1]), min_xy[1].max(max_xy[1]));
            if dist_xy([cx, cy], [wx, wy]) <= hit_radius_hu {
                return Some(i);
            }
        }
    }
    None
}

fn handle_erase_click(
    st: &mut Release63aState,
    ov: &MinimapOverview,
    rect: Rect,
    click_px: Pos2,
    wx: f64,
    wy: f64,
    actions: &mut Vec<UiAction>,
) {
    let hit = pick_top_annotation_to_erase(
        &st.draft.briefing.editor.annotations,
        ov,
        rect,
        click_px,
        wx,
        wy,
    );
    if let Some(idx) = hit {
        st.push_annotation_undo();
        st.draft.briefing.editor.annotations.remove(idx);
        st.preview_key = None;
        actions.push(UiAction::Action63a(UiAction63a::CommitMinimapEdits));
    }
}

/// Draws live drag stroke, tinted zone rubberband, and subtle tactical hover crosshair.
pub(crate) fn paint_canvas_overlays(
    p: &egui::Painter,
    rect: Rect,
    st: &Release63aState,
    ov: &MinimapOverview,
    resp: &egui::Response,
) {
    if st.active_stroke_xy.len() >= 2 {
        let kind = match st.edit_tool {
            MinimapEditTool::MainRoad => MinimapStrokeKind::MainRoad,
            MinimapEditTool::FlankRoute => MinimapStrokeKind::FlankRoute,
            _ => MinimapStrokeKind::TunnelPath,
        };
        let (casing, col) = stroke_rgb(kind);
        let pts: Vec<Pos2> = st
            .active_stroke_xy
            .iter()
            .map(|xy| world_to_px(ov, rect, xy[0], xy[1]))
            .collect();
        p.add(egui::Shape::line(pts.clone(), Stroke::new(4.0, casing)));
        p.add(egui::Shape::line(pts, Stroke::new(2.2, col)));
    }
    if let Some(start) = st.active_zone_start_xy
        && let Some(cur) = resp.interact_pointer_pos()
    {
        let r = Rect::from_two_pos(world_to_px(ov, rect, start[0], start[1]), cur);
        let (fill, line) = zone_colors(st.zone_kind);
        p.rect(
            r,
            CornerRadius::ZERO,
            fill,
            Stroke::new(1.5, line),
            StrokeKind::Inside,
        );
    }
    if resp.hovered()
        && let Some(pos) = resp.hover_pos()
    {
        let ch = Stroke::new(1.0, Color32::from_rgba_unmultiplied(0xff, 0xff, 0xff, 90));
        p.line_segment([pos2(pos.x, rect.top()), pos2(pos.x, rect.bottom())], ch);
        p.line_segment([pos2(rect.left(), pos.y), pos2(rect.right(), pos.y)], ch);
        p.circle_stroke(pos, 4.0, Stroke::new(1.0, theme::ACCENT));
    }
}

/// FNV-1a hash of framing fields determining whether `MinimapTerrainCache` / dock cache is valid.
pub(crate) fn framing_hash(b: &MapBriefingConfig) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    fn feed(h: &mut u64, bytes: &[u8]) {
        for &byte in bytes {
            *h ^= u64::from(byte);
            *h = h.wrapping_mul(0x100000001b3);
        }
    }
    feed(&mut h, &[u8::from(b.sector_override_px.is_some())]);
    feed(&mut h, &b.sector_override_px.unwrap_or(0).to_le_bytes());
    for v in [
        b.editor.bounds_padding_pct,
        b.editor.bounds_offset_x_hu,
        b.editor.bounds_offset_y_hu,
    ] {
        feed(
            &mut h,
            &(if v == 0.0 { 0.0 } else { v }).to_bits().to_le_bytes(),
        );
    }
    h
}

/// Deterministic FNV-1a 64-bit hash across all `MapBriefingConfig` + editor + annotation fields.
pub(crate) fn briefing_hash(b: &MapBriefingConfig) -> u64 {
    let mut h: u64 = framing_hash(b);
    let feed = |h: &mut u64, bytes: &[u8]| {
        for &byte in bytes {
            *h ^= u64::from(byte);
            *h = h.wrapping_mul(0x100000001b3);
        }
    };
    let feed_str = |h: &mut u64, s: &str| {
        feed(h, &(s.len() as u64).to_le_bytes());
        feed(h, s.as_bytes());
    };
    let feed_f64 = |h: &mut u64, v: f64| {
        feed(h, &(if v == 0.0 { 0.0 } else { v }).to_bits().to_le_bytes());
    };
    let feed_f32 = |h: &mut u64, v: f32| {
        feed(h, &(if v == 0.0 { 0.0 } else { v }).to_bits().to_le_bytes());
    };
    for s in [
        &b.nf_description,
        &b.nf_objective,
        &b.imp_description,
        &b.imp_objective,
    ] {
        feed_str(&mut h, s);
    }
    feed_f64(&mut h, b.min_zoom);
    feed_f64(&mut h, b.max_zoom);
    let ed = &b.editor;
    feed(
        &mut h,
        &[
            u8::from(b.tunnel_layer),
            u8::from(b.draw_sector_grid),
            ed.coord_mode as u8,
            ed.theme as u8,
            u8::from(ed.show_contours),
            u8::from(ed.show_markers),
            u8::from(ed.show_compass),
        ],
    );
    feed_f32(&mut h, ed.grid_opacity);
    feed_f32(&mut h, ed.brightness);
    feed_f32(&mut h, ed.contrast);
    feed(&mut h, &(ed.annotations.len() as u64).to_le_bytes());
    for ann in &ed.annotations {
        match ann {
            MinimapAnnotation::Polyline {
                kind,
                width_hu,
                points_xy,
            } => {
                feed(&mut h, &[1, *kind as u8]);
                feed_f64(&mut h, *width_hu);
                feed(&mut h, &(points_xy.len() as u64).to_le_bytes());
                for pt in points_xy {
                    feed_f64(&mut h, pt[0]);
                    feed_f64(&mut h, pt[1]);
                }
            }
            MinimapAnnotation::ZoneRect {
                kind,
                min_xy,
                max_xy,
            } => {
                feed(&mut h, &[2, *kind as u8]);
                feed_f64(&mut h, min_xy[0]);
                feed_f64(&mut h, min_xy[1]);
                feed_f64(&mut h, max_xy[0]);
                feed_f64(&mut h, max_xy[1]);
            }
            MinimapAnnotation::Label {
                pos_xy,
                text,
                color,
                scale,
            } => {
                feed(&mut h, &[3, *color as u8]);
                feed_f64(&mut h, pos_xy[0]);
                feed_f64(&mut h, pos_xy[1]);
                feed_str(&mut h, text);
                feed_f32(&mut h, *scale);
            }
        }
    }
    h
}

fn px_to_world(ov: &MinimapOverview, rect: Rect, pos: Pos2) -> [f64; 2] {
    let u = ((pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0) as f64;
    let v = ((pos.y - rect.top()) / rect.height()).clamp(0.0, 1.0) as f64;
    [
        ov.min_bounds_x + u * (ov.max_bounds_x - ov.min_bounds_x),
        ov.min_bounds_y - v * (ov.min_bounds_y - ov.max_bounds_y),
    ]
}

fn world_to_px(ov: &MinimapOverview, rect: Rect, wx: f64, wy: f64) -> Pos2 {
    let span_x = (ov.max_bounds_x - ov.min_bounds_x).max(1.0);
    let span_y = (ov.min_bounds_y - ov.max_bounds_y).max(1.0);
    let u = ((wx - ov.min_bounds_x) / span_x) as f32;
    let v = ((ov.min_bounds_y - wy) / span_y) as f32;
    pos2(
        rect.left() + u * rect.width(),
        rect.top() + v * rect.height(),
    )
}

fn dist_xy(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn point_to_seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    if len2 < 1e-9 {
        return dist_xy(p, a);
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0);
    dist_xy(p, [a[0] + t * dx, a[1] + t * dy])
}
