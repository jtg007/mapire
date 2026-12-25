//! Screen-space projected pill callouts (`[H]` / `[A]` + label) for 3D-Chalk (`M`) markers.

use egui::{Color32, CornerRadius, FontId, Painter, Rect, Stroke, StrokeKind, pos2, vec2};
use glam::DVec3;
use omni_session::{ChalkAuthor, ChalkKind, Session};
use omni_view::{Camera, project_world_to_norm};

use crate::gui::i18n::Lang;
use crate::gui::studio_controls::truncate_to_width;
use crate::gui::tools_chalk_81::chalk_marker_anchor;

const MAX_PILL_WIDTH_PX: f32 = 180.0;
const PIN_LABEL_Z_OFFSET_HU: f64 = 84.0;

/// Projects and paints compact clipped pill callouts for active 3D-Chalk markers plus an
/// optional 2D hover crosshair reticle (zero GPU `SceneMesh` rebuilds while moving the cursor).
pub(crate) fn paint_chalk_labels_2d(
    painter: &Painter,
    pane_rect: Rect,
    cam: &Camera,
    aspect: f64,
    session: &Session,
    hover_reticle: Option<([f64; 3], [f32; 4])>,
    lang: Lang,
) {
    let pill_bg = Color32::from_rgba_unmultiplied(0x12, 0x16, 0x1E, 0xDC);
    if let Some((hw, active_color)) = hover_reticle
        && pane_rect.width() >= 80.0
        && pane_rect.height() >= 60.0
        && let Some([nx, ny]) = project_world_to_norm(cam, DVec3::from_array(hw), aspect)
        && (0.0..=1.0).contains(&nx)
        && (0.0..=1.0).contains(&ny)
    {
        let c = pos2(
            pane_rect.left() + (nx as f32) * pane_rect.width(),
            pane_rect.top() + (ny as f32) * pane_rect.height(),
        );
        let col = Color32::from_rgb(
            (active_color[0].clamp(0.0, 1.0) * 255.0) as u8,
            (active_color[1].clamp(0.0, 1.0) * 255.0) as u8,
            (active_color[2].clamp(0.0, 1.0) * 255.0) as u8,
        );
        let ring = Stroke::new(1.2, col);
        painter.circle_stroke(c, 7.0, ring);
        painter.line_segment([pos2(c.x - 11.0, c.y), pos2(c.x - 4.0, c.y)], ring);
        painter.line_segment([pos2(c.x + 4.0, c.y), pos2(c.x + 11.0, c.y)], ring);
        painter.line_segment([pos2(c.x, c.y - 11.0), pos2(c.x, c.y - 4.0)], ring);
        painter.line_segment([pos2(c.x, c.y + 4.0), pos2(c.x, c.y + 11.0)], ring);
    }
    let markers = session.chalk_markers();
    if markers.is_empty() || pane_rect.width() < 80.0 || pane_rect.height() < 60.0 {
        return;
    }
    let de = lang == Lang::De;
    let font = FontId::proportional(10.5);
    let pad = vec2(6.0, 2.5);

    for marker in markers {
        let mut world = chalk_marker_anchor(marker);
        if marker.kind == ChalkKind::Pin {
            world += DVec3::new(0.0, 0.0, PIN_LABEL_Z_OFFSET_HU);
        }
        let Some([nx, ny]) = project_world_to_norm(cam, world, aspect) else {
            continue;
        };
        if !(0.0..=1.0).contains(&nx) || !(0.0..=1.0).contains(&ny) {
            continue;
        }
        let sx = pane_rect.left() + (nx as f32) * pane_rect.width();
        let sy = pane_rect.top() + (ny as f32) * pane_rect.height();

        let tag = match marker.author {
            ChalkAuthor::Human => "H",
            ChalkAuthor::Agent => "A",
        };
        let fallback = match (marker.kind, de) {
            (ChalkKind::Pin, true) => "Punkt",
            (ChalkKind::Pin, false) => "Pin",
            (ChalkKind::Box, _) => "Box",
            (ChalkKind::Arrow, true) => "Pfeil",
            (ChalkKind::Arrow, false) => "Arrow",
        };
        let raw_text = if marker.label.is_empty() {
            format!("[{tag}] {fallback}")
        } else {
            format!("[{tag}] {}", marker.label)
        };
        let text = truncate_to_width(painter, &raw_text, &font, MAX_PILL_WIDTH_PX);
        let accent = Color32::from_rgb(
            (marker.color[0].clamp(0.0, 1.0) * 255.0) as u8,
            (marker.color[1].clamp(0.0, 1.0) * 255.0) as u8,
            (marker.color[2].clamp(0.0, 1.0) * 255.0) as u8,
        );
        let galley = painter.layout_no_wrap(text, font.clone(), accent);
        let size = galley.size() + pad * 2.0;
        let max_left = (pane_rect.right() - size.x - 4.0).max(pane_rect.left() + 4.0);
        let max_top = (pane_rect.bottom() - size.y - 4.0).max(pane_rect.top() + 4.0);
        let left = (sx - size.x * 0.5).clamp(pane_rect.left() + 4.0, max_left);
        let top = (sy - size.y).clamp(pane_rect.top() + 4.0, max_top);
        let pill = Rect::from_min_size(pos2(left, top), size);

        painter.rect(
            pill,
            CornerRadius::same(4),
            pill_bg,
            Stroke::new(1.0, accent),
            StrokeKind::Inside,
        );
        painter.galley(pill.min + pad, galley, accent);
    }
}
