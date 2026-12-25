//! Revision-cached 2D vector 3D Luxel-Grid overlay (`Paket 4.1c`), color-coded by
//! [`LuxelHeatLevel`] with red warning pills on faces exceeding Source's `126` luxel limit.

use std::collections::BTreeSet;

use egui::{Color32, CornerRadius, FontId, Painter, Rect, Stroke, StrokeKind, vec2};
use omni_session::Session;
use omni_view::{Camera, LuxelFaceOverlay, LuxelHeatLevel, compute_scene_luxel_overlays};

use crate::gui::gizmo_overlay_2d_cage::{project_clipped_segment_px, project_world_px};

const MAX_TOTAL_LUXEL_LINES: usize = 1_600;

const COL_FINE_8: Color32 = Color32::from_rgb(0x38, 0xBD, 0xF8);
const COL_STD_16: Color32 = Color32::from_rgb(0x4A, 0xDE, 0x80);
const COL_COARSE_32: Color32 = Color32::from_rgb(0xFB, 0xBF, 0x24);
const COL_ULTRA_64: Color32 = Color32::from_rgb(0xA7, 0x8B, 0xFA);
const COL_OVER_126: Color32 = Color32::from_rgb(0xFF, 0x4A, 0x5A);

/// Lightweight cache avoiding per-frame luxel chord reconstruction while orbiting/hovering.
#[derive(Debug, Default)]
pub(crate) struct LuxelOverlayCache {
    key: Option<(u64, BTreeSet<String>, BTreeSet<String>)>,
    overlays: Vec<LuxelFaceOverlay>,
}

impl LuxelOverlayCache {
    pub(crate) fn clear(&mut self) {
        self.key = None;
        self.overlays.clear();
    }

    pub(crate) fn refresh(&mut self, session: &Session, hidden: &BTreeSet<String>) {
        let rev = session.revision();
        let sel = session.selection_set();
        if self
            .key
            .as_ref()
            .is_some_and(|(r, s, h)| *r == rev && s == sel && h == hidden)
        {
            return;
        }
        self.overlays =
            compute_scene_luxel_overlays(session.map(), sel, hidden, MAX_TOTAL_LUXEL_LINES);
        self.key = Some((rev, sel.clone(), hidden.clone()));
    }

    pub(crate) fn paint_pane(&self, painter: &Painter, rect: Rect, camera: &Camera, aspect: f64) {
        if rect.width() < 24.0 || rect.height() < 24.0 || self.overlays.is_empty() {
            return;
        }
        let mut warn_pills = Vec::new();
        for ov in &self.overlays {
            let base = heat_color(ov.heat);
            let is_over = ov.heat == LuxelHeatLevel::OverLimit126;
            let stroke_col = Color32::from_rgba_unmultiplied(
                base.r(),
                base.g(),
                base.b(),
                if is_over { 0xEB } else { 0xA8 },
            );
            let stroke = Stroke::new(if is_over { 1.35 } else { 1.0 }, stroke_col);
            for &(p0, p1) in &ov.lines {
                if let Some((a, b)) = project_clipped_segment_px(camera, rect, aspect, p0, p1) {
                    painter.line_segment([a, b], stroke);
                }
            }
            if is_over && let Some(center_px) = project_world_px(camera, rect, aspect, ov.center) {
                warn_pills.push((center_px, ov.luxels_u, ov.luxels_v));
            }
        }

        for (pt, lu, lv) in warn_pills {
            if !rect.contains(pt) {
                continue;
            }
            let text = format!("> 126 Luxel! ({lu:.0} × {lv:.0})");
            let font = FontId::proportional(10.5);
            let galley = painter.layout_no_wrap(text, font, Color32::WHITE);
            let pad = vec2(6.0, 2.5);
            let pill = Rect::from_center_size(pt, galley.size() + pad * 2.0);
            painter.rect(
                pill,
                CornerRadius::same(4),
                Color32::from_rgba_unmultiplied(0x5A, 0x10, 0x18, 0xEB),
                Stroke::new(1.0, COL_OVER_126),
                StrokeKind::Inside,
            );
            painter.galley(pill.min + pad, galley, Color32::from_rgb(0xFF, 0xE6, 0xE8));
        }
    }
}

pub(crate) const fn heat_color(heat: LuxelHeatLevel) -> Color32 {
    match heat {
        LuxelHeatLevel::Fine8 => COL_FINE_8,
        LuxelHeatLevel::Standard16 => COL_STD_16,
        LuxelHeatLevel::Coarse32 => COL_COARSE_32,
        LuxelHeatLevel::Ultra64 => COL_ULTRA_64,
        LuxelHeatLevel::OverLimit126 => COL_OVER_126,
    }
}
