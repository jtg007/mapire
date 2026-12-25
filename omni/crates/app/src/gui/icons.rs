use egui::{Color32, CornerRadius, Painter, Rect, Stroke, StrokeKind, pos2};

pub use crate::gui::icons_brand::{
    ghost_icon_button, paint_agent_led, paint_keycap, paint_omni_logo, paint_omni_logo_alpha,
    paint_pill, rail_row_button, toolbar_hairline,
};

/// Crisp anti-aliased custom vector icons painted directly with `egui::Painter` (zero ASCII hacks).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IconKind {
    UndoArrow,
    RedoArrow,
    SearchGlass,
    SelectCursor,
    BlockCube,
    ClipBlade,
    EntityDiamond,
    RulerMeasure,
    OutlinerLayers,
    ShelfDrawer,
    ViewsSingle,
    ViewsQuad,
    GridSnap,
    ShadingSphere,
    GuardianShield,
    PlayTriangle,
    ChevronRight,
    ChevronDown,
    CheckMark,
    AutoFixSpark,
    RotateCw,
    HutGable,
    TankArch,
    ResourceBeacon,
    TerrainPeaks,
    RadarMinimap,
    IoNodes,
    ReleaseTag,
    ZoneBounds,
}

/// Paints a crisp anti-aliased `14x14`–`16x16` vector icon inside `rect`.
pub fn paint_icon(painter: &Painter, rect: Rect, kind: IconKind, color: Color32) {
    let w = rect.width();
    let h = rect.height();
    let p = |fx: f32, fy: f32| pos2(rect.left() + fx * w, rect.top() + fy * h);
    let stroke = Stroke::new(1.45, color);
    let thin = Stroke::new(1.15, color);

    match kind {
        IconKind::UndoArrow => {
            painter.line_segment([p(0.22, 0.42), p(0.62, 0.42)], stroke);
            painter.line_segment([p(0.62, 0.42), p(0.78, 0.54)], stroke);
            painter.line_segment([p(0.78, 0.54), p(0.78, 0.68)], stroke);
            painter.line_segment([p(0.78, 0.68), p(0.62, 0.78)], stroke);
            painter.line_segment([p(0.62, 0.78), p(0.36, 0.78)], stroke);
            painter.line_segment([p(0.40, 0.24), p(0.20, 0.42)], stroke);
            painter.line_segment([p(0.40, 0.60), p(0.20, 0.42)], stroke);
        }
        IconKind::RedoArrow => {
            painter.line_segment([p(0.78, 0.42), p(0.38, 0.42)], stroke);
            painter.line_segment([p(0.38, 0.42), p(0.22, 0.54)], stroke);
            painter.line_segment([p(0.22, 0.54), p(0.22, 0.68)], stroke);
            painter.line_segment([p(0.22, 0.68), p(0.38, 0.78)], stroke);
            painter.line_segment([p(0.38, 0.78), p(0.64, 0.78)], stroke);
            painter.line_segment([p(0.60, 0.24), p(0.80, 0.42)], stroke);
            painter.line_segment([p(0.60, 0.60), p(0.80, 0.42)], stroke);
        }
        IconKind::SearchGlass => {
            painter.circle_stroke(p(0.44, 0.44), w * 0.27, stroke);
            painter.line_segment([p(0.64, 0.64), p(0.86, 0.86)], Stroke::new(1.65, color));
        }
        IconKind::SelectCursor => {
            let pts = vec![
                p(0.22, 0.14),
                p(0.22, 0.80),
                p(0.42, 0.62),
                p(0.58, 0.86),
                p(0.68, 0.80),
                p(0.54, 0.57),
                p(0.78, 0.55),
            ];
            painter.add(egui::Shape::closed_line(pts, stroke));
        }
        IconKind::BlockCube => {
            let top = [p(0.50, 0.14), p(0.86, 0.32), p(0.50, 0.50), p(0.14, 0.32)];
            painter.add(egui::Shape::closed_line(top.to_vec(), thin));
            painter.line_segment([p(0.14, 0.32), p(0.14, 0.70)], thin);
            painter.line_segment([p(0.86, 0.32), p(0.86, 0.70)], thin);
            painter.line_segment([p(0.50, 0.50), p(0.50, 0.88)], thin);
            painter.line_segment([p(0.14, 0.70), p(0.50, 0.88)], thin);
            painter.line_segment([p(0.86, 0.70), p(0.50, 0.88)], thin);
        }
        IconKind::ClipBlade => {
            painter.rect_stroke(
                Rect::from_min_max(p(0.16, 0.22), p(0.84, 0.78)),
                CornerRadius::same(1),
                thin,
                StrokeKind::Middle,
            );
            painter.line_segment([p(0.12, 0.84), p(0.88, 0.16)], Stroke::new(1.6, color));
        }
        IconKind::EntityDiamond => {
            let pts = vec![p(0.50, 0.14), p(0.86, 0.50), p(0.50, 0.86), p(0.14, 0.50)];
            painter.add(egui::Shape::closed_line(pts, stroke));
            painter.circle_filled(p(0.50, 0.50), w * 0.11, color);
        }
        IconKind::RulerMeasure => {
            painter.rect_stroke(
                Rect::from_min_max(p(0.12, 0.34), p(0.88, 0.66)),
                CornerRadius::same(1),
                thin,
                StrokeKind::Middle,
            );
            for (fx, fy0) in [(0.28, 0.34), (0.43, 0.44), (0.58, 0.34), (0.73, 0.44)] {
                painter.line_segment([p(fx, fy0), p(fx, 0.64)], thin);
            }
        }
        IconKind::OutlinerLayers => {
            let top = vec![p(0.50, 0.16), p(0.86, 0.34), p(0.50, 0.52), p(0.14, 0.34)];
            painter.add(egui::Shape::closed_line(top, thin));
            painter.line_segment([p(0.14, 0.54), p(0.50, 0.72)], thin);
            painter.line_segment([p(0.50, 0.72), p(0.86, 0.54)], thin);
            painter.line_segment([p(0.14, 0.70), p(0.50, 0.88)], thin);
            painter.line_segment([p(0.50, 0.88), p(0.86, 0.70)], thin);
        }
        IconKind::ShelfDrawer => {
            painter.rect_stroke(
                Rect::from_min_max(p(0.14, 0.18), p(0.86, 0.82)),
                CornerRadius::same(2),
                thin,
                StrokeKind::Middle,
            );
            painter.line_segment([p(0.14, 0.56), p(0.86, 0.56)], thin);
            painter.line_segment([p(0.38, 0.70), p(0.62, 0.70)], stroke);
        }
        IconKind::ViewsSingle => {
            painter.rect_stroke(
                Rect::from_min_max(p(0.16, 0.18), p(0.84, 0.82)),
                CornerRadius::same(2),
                stroke,
                StrokeKind::Middle,
            );
        }
        IconKind::ViewsQuad => {
            let gap = 0.06;
            for (x0, y0) in [
                (0.14, 0.14),
                (0.50 + gap * 0.5, 0.14),
                (0.14, 0.50 + gap * 0.5),
                (0.50 + gap * 0.5, 0.50 + gap * 0.5),
            ] {
                painter.rect_stroke(
                    Rect::from_min_max(p(x0, y0), p(x0 + 0.33, y0 + 0.33)),
                    CornerRadius::same(1),
                    thin,
                    StrokeKind::Middle,
                );
            }
        }
        IconKind::GridSnap => {
            for f in [0.22, 0.50, 0.78] {
                painter.line_segment([p(f, 0.16), p(f, 0.84)], thin);
                painter.line_segment([p(0.16, f), p(0.84, f)], thin);
            }
        }
        IconKind::ShadingSphere => {
            painter.circle_stroke(p(0.50, 0.50), w * 0.34, stroke);
            painter.circle_filled(
                p(0.41, 0.41),
                w * 0.12,
                Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0x90),
            );
        }
        IconKind::GuardianShield => {
            let pts = vec![
                p(0.50, 0.12),
                p(0.84, 0.26),
                p(0.80, 0.58),
                p(0.50, 0.88),
                p(0.20, 0.58),
                p(0.16, 0.26),
            ];
            let tint = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0x30);
            painter.add(egui::Shape::convex_polygon(pts.clone(), tint, stroke));
            painter.line_segment([p(0.36, 0.50), p(0.47, 0.62)], thin);
            painter.line_segment([p(0.47, 0.62), p(0.66, 0.40)], thin);
        }
        IconKind::PlayTriangle => {
            let pts = vec![p(0.28, 0.18), p(0.82, 0.50), p(0.28, 0.82)];
            painter.add(egui::Shape::convex_polygon(pts, color, Stroke::NONE));
        }
        IconKind::ChevronRight => {
            painter.line_segment([p(0.36, 0.24), p(0.66, 0.50)], stroke);
            painter.line_segment([p(0.66, 0.50), p(0.36, 0.76)], stroke);
        }
        IconKind::ChevronDown => {
            painter.line_segment([p(0.24, 0.36), p(0.50, 0.66)], stroke);
            painter.line_segment([p(0.50, 0.66), p(0.76, 0.36)], stroke);
        }
        IconKind::CheckMark => {
            let s = Stroke::new(1.65, color);
            painter.line_segment([p(0.18, 0.54), p(0.42, 0.76)], s);
            painter.line_segment([p(0.42, 0.76), p(0.84, 0.24)], s);
        }
        IconKind::AutoFixSpark => {
            // 4-point precision studio sparkle + micro accent star
            let pts = vec![
                p(0.46, 0.10),
                p(0.56, 0.38),
                p(0.84, 0.48),
                p(0.56, 0.58),
                p(0.46, 0.86),
                p(0.36, 0.58),
                p(0.08, 0.48),
                p(0.36, 0.38),
            ];
            let fill = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0x55);
            painter.add(egui::Shape::convex_polygon(
                pts[..4].to_vec(),
                fill,
                Stroke::NONE,
            ));
            painter.add(egui::Shape::closed_line(pts, stroke));
            painter.line_segment([p(0.78, 0.14), p(0.78, 0.30)], thin);
            painter.line_segment([p(0.70, 0.22), p(0.86, 0.22)], thin);
        }
        IconKind::RotateCw => {
            painter.line_segment([p(0.24, 0.34), p(0.48, 0.18)], stroke);
            painter.line_segment([p(0.48, 0.18), p(0.76, 0.30)], stroke);
            painter.line_segment([p(0.76, 0.30), p(0.80, 0.58)], stroke);
            painter.line_segment([p(0.80, 0.58), p(0.60, 0.80)], stroke);
            painter.line_segment([p(0.60, 0.80), p(0.28, 0.76)], stroke);
            painter.line_segment([p(0.62, 0.14), p(0.78, 0.30)], stroke);
            painter.line_segment([p(0.58, 0.34), p(0.78, 0.30)], stroke);
        }
        IconKind::HutGable => {
            painter.line_segment([p(0.12, 0.48), p(0.50, 0.16)], stroke);
            painter.line_segment([p(0.50, 0.16), p(0.88, 0.48)], stroke);
            painter.line_segment([p(0.22, 0.44), p(0.22, 0.84)], thin);
            painter.line_segment([p(0.78, 0.44), p(0.78, 0.84)], thin);
            painter.line_segment([p(0.16, 0.84), p(0.84, 0.84)], stroke);
            painter.rect_stroke(
                Rect::from_min_max(p(0.42, 0.56), p(0.58, 0.84)),
                CornerRadius::same(1),
                thin,
                StrokeKind::Middle,
            );
        }
        IconKind::TankArch => {
            painter.rect_stroke(
                Rect::from_min_max(p(0.14, 0.20), p(0.86, 0.36)),
                CornerRadius::same(1),
                stroke,
                StrokeKind::Middle,
            );
            painter.rect_stroke(
                Rect::from_min_max(p(0.16, 0.36), p(0.34, 0.84)),
                CornerRadius::same(1),
                thin,
                StrokeKind::Middle,
            );
            painter.rect_stroke(
                Rect::from_min_max(p(0.66, 0.36), p(0.84, 0.84)),
                CornerRadius::same(1),
                thin,
                StrokeKind::Middle,
            );
        }
        IconKind::ResourceBeacon => {
            let gem = vec![p(0.50, 0.14), p(0.78, 0.46), p(0.50, 0.78), p(0.22, 0.46)];
            let tint = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0x38);
            painter.add(egui::Shape::convex_polygon(gem, tint, stroke));
            painter.line_segment([p(0.20, 0.86), p(0.80, 0.86)], thin);
        }
        IconKind::TerrainPeaks => {
            let m1 = vec![p(0.10, 0.82), p(0.38, 0.24), p(0.64, 0.82)];
            let m2 = vec![p(0.44, 0.82), p(0.68, 0.36), p(0.90, 0.82)];
            let tint = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0x2c);
            painter.add(egui::Shape::convex_polygon(m2, tint, thin));
            painter.add(egui::Shape::convex_polygon(m1, tint, stroke));
        }
        IconKind::RadarMinimap => {
            painter.circle_stroke(p(0.50, 0.50), w * 0.34, stroke);
            painter.circle_stroke(p(0.50, 0.50), w * 0.16, thin);
            painter.line_segment([p(0.50, 0.16), p(0.50, 0.84)], thin);
            painter.line_segment([p(0.16, 0.50), p(0.84, 0.50)], thin);
        }
        IconKind::IoNodes => {
            painter.circle_filled(p(0.24, 0.30), w * 0.11, color);
            painter.circle_filled(p(0.24, 0.72), w * 0.11, color);
            painter.circle_stroke(p(0.76, 0.50), w * 0.14, stroke);
            painter.line_segment([p(0.34, 0.33), p(0.62, 0.46)], thin);
            painter.line_segment([p(0.34, 0.69), p(0.62, 0.54)], thin);
        }
        IconKind::ReleaseTag => {
            let tag = vec![
                p(0.16, 0.22),
                p(0.56, 0.22),
                p(0.86, 0.52),
                p(0.54, 0.84),
                p(0.16, 0.52),
            ];
            painter.add(egui::Shape::closed_line(tag, stroke));
            painter.circle_filled(p(0.32, 0.38), w * 0.08, color);
        }
        IconKind::ZoneBounds => {
            let tint = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0x28);
            painter.rect_filled(
                Rect::from_min_max(p(0.18, 0.22), p(0.82, 0.78)),
                CornerRadius::same(1),
                tint,
            );
            for (a, b) in [
                ((0.16, 0.20), (0.38, 0.20)),
                ((0.50, 0.20), (0.84, 0.20)),
                ((0.16, 0.80), (0.42, 0.80)),
                ((0.54, 0.80), (0.84, 0.80)),
                ((0.16, 0.20), (0.16, 0.44)),
                ((0.16, 0.56), (0.16, 0.80)),
                ((0.84, 0.20), (0.84, 0.44)),
                ((0.84, 0.56), (0.84, 0.80)),
            ] {
                painter.line_segment([p(a.0, a.1), p(b.0, b.1)], stroke);
            }
        }
    }
}
