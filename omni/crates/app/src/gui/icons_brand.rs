//! Original Mapire "3A Faceted Silk" BE/NF sculpted-M brand emblem + studio chrome widgets
//! split out of `icons.rs` to keep every module cleanly below 450 lines.

use egui::epaint::{Mesh, Vertex, WHITE_UV};
use egui::{
    Align2, Color32, CornerRadius, FontId, Painter, Pos2, Rect, Response, Role, Sense, Shape,
    Stroke, StrokeKind, Ui, Vec2, WidgetInfo, pos2, vec2,
};

use crate::gui::icons::{IconKind, paint_icon};
use crate::gui::theme;

fn mul_alpha(c: Color32, alpha: f32) -> Color32 {
    let a = (f32::from(c.a()) * alpha.clamp(0.0, 1.0)).round() as u8;
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a)
}

fn push_shaded_quad(mesh: &mut Mesh, pts: [Pos2; 4], cols: [Color32; 4]) {
    let base = mesh.vertices.len() as u32;
    for i in 0..4 {
        mesh.vertices.push(Vertex {
            pos: pts[i],
            uv: WHITE_UV,
            color: cols[i],
        });
    }
    mesh.indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

/// Paints the authentic Mapire "3A Faceted Silk" BE Steel-Blue + NF Crimson sculpted-`M` emblem.
pub fn paint_omni_logo(painter: &Painter, rect: Rect) {
    paint_omni_logo_alpha(painter, rect, 1.0);
}

/// Paints the Mapire "3A Faceted Silk" emblem with smooth opacity scaling `alpha` (`0.0..=1.0`).
pub fn paint_omni_logo_alpha(painter: &Painter, rect: Rect, alpha: f32) {
    let a = alpha.clamp(0.0, 1.0);
    if a <= 0.005 || rect.width() < 2.0 || rect.height() < 2.0 {
        return;
    }
    let w = rect.width();
    let h = rect.height();
    let draw_badge = w >= 22.0;

    // Map SVG `0..128` coordinates directly when drawing the full squircle badge, or crop tightly
    // to the sculpted-M massif inside small (`17..21 dp`) top-bar pills for crisp readability.
    let p = |sx: f32, sy: f32| -> Pos2 {
        let (fx, fy) = if draw_badge {
            (sx / 128.0, sy / 128.0)
        } else {
            ((sx - 14.0) / 100.0, (sy - 18.0) / 92.0)
        };
        pos2(rect.left() + fx * w, rect.top() + fy * h)
    };

    if draw_badge {
        let inset = w * (4.0 / 128.0);
        let card = rect.shrink(inset);
        let radius = (w * (26.0 / 128.0)).round().clamp(3.0, 24.0) as u8;
        painter.rect(
            card,
            CornerRadius::same(radius),
            mul_alpha(Color32::from_rgb(0x19, 0x1B, 0x1F), a),
            Stroke::new(
                (w * (1.8 / 128.0)).clamp(1.0, 2.0),
                mul_alpha(Color32::from_rgb(0x41, 0x47, 0x54), a),
            ),
            StrokeKind::Inside,
        );
        // Subtle ambient BE (left) and NF (right) glows inside the anodized badge.
        let glow_r = w * 0.34;
        painter.circle_filled(
            p(41.0, 54.0),
            glow_r,
            mul_alpha(Color32::from_rgba_unmultiplied(92, 156, 230, 34), a),
        );
        painter.circle_filled(
            p(87.0, 54.0),
            glow_r,
            mul_alpha(Color32::from_rgba_unmultiplied(217, 83, 83, 34), a),
        );
        if w >= 28.0 {
            let c1 = Stroke::new(
                (w * (1.2 / 128.0)).clamp(0.8, 1.5),
                mul_alpha(Color32::from_rgba_unmultiplied(255, 255, 255, 36), a),
            );
            painter.line_segment([p(22.0, 83.0), p(64.0, 106.0)], c1);
            painter.line_segment([p(64.0, 106.0), p(106.0, 83.0)], c1);

            let c2 = Stroke::new(
                (w * (1.0 / 128.0)).clamp(0.6, 1.2),
                mul_alpha(Color32::from_rgba_unmultiplied(255, 255, 255, 18), a),
            );
            painter.line_segment([p(29.0, 92.0), p(64.0, 111.0)], c2);
            painter.line_segment([p(64.0, 111.0), p(99.0, 92.0)], c2);
        }
    }

    // Per-vertex shaded facets (BE Steel-Blue left massif + NF Crimson right massif).
    let mut mesh = Mesh::default();
    push_shaded_quad(
        &mut mesh,
        [p(20.0, 80.0), p(43.0, 29.0), p(50.0, 70.0), p(64.0, 102.0)],
        [
            mul_alpha(Color32::from_rgb(0x4C, 0x86, 0xD4), a),
            mul_alpha(Color32::from_rgb(0x78, 0xB4, 0xF5), a),
            mul_alpha(Color32::from_rgb(0x3C, 0x78, 0xC8), a),
            mul_alpha(Color32::from_rgb(0x1E, 0x3F, 0x78), a),
        ],
    );
    push_shaded_quad(
        &mut mesh,
        [p(43.0, 29.0), p(64.0, 57.0), p(64.0, 102.0), p(50.0, 70.0)],
        [
            mul_alpha(Color32::from_rgb(0x2C, 0x55, 0x96), a),
            mul_alpha(Color32::from_rgb(0x25, 0x48, 0x82), a),
            mul_alpha(Color32::from_rgb(0x13, 0x23, 0x42), a),
            mul_alpha(Color32::from_rgb(0x1C, 0x36, 0x64), a),
        ],
    );
    push_shaded_quad(
        &mut mesh,
        [p(108.0, 80.0), p(85.0, 29.0), p(78.0, 70.0), p(64.0, 102.0)],
        [
            mul_alpha(Color32::from_rgb(0xCF, 0x48, 0x4D), a),
            mul_alpha(Color32::from_rgb(0xEA, 0x6B, 0x6B), a),
            mul_alpha(Color32::from_rgb(0xC2, 0x38, 0x3D), a),
            mul_alpha(Color32::from_rgb(0x6E, 0x18, 0x1C), a),
        ],
    );
    push_shaded_quad(
        &mut mesh,
        [p(85.0, 29.0), p(64.0, 57.0), p(64.0, 102.0), p(78.0, 70.0)],
        [
            mul_alpha(Color32::from_rgb(0x8F, 0x25, 0x2A), a),
            mul_alpha(Color32::from_rgb(0x87, 0x22, 0x27), a),
            mul_alpha(Color32::from_rgb(0x42, 0x0E, 0x11), a),
            mul_alpha(Color32::from_rgb(0x63, 0x17, 0x1B), a),
        ],
    );
    painter.add(Shape::mesh(mesh));

    // Inner ridge crease & central valley seam on medium/large emblems.
    if draw_badge {
        let inner = Stroke::new(
            (w * (1.2 / 128.0)).clamp(0.8, 1.4),
            mul_alpha(Color32::from_rgba_unmultiplied(255, 255, 255, 60), a),
        );
        let pts = [
            p(43.0, 29.0),
            p(50.0, 70.0),
            p(64.0, 102.0),
            p(78.0, 70.0),
            p(85.0, 29.0),
        ];
        for seg in pts.windows(2) {
            painter.line_segment([seg[0], seg[1]], inner);
        }
        painter.line_segment(
            [p(64.0, 57.0), p(64.0, 102.0)],
            Stroke::new(
                (w * (2.0 / 128.0)).clamp(1.0, 2.0),
                mul_alpha(Color32::from_rgba_unmultiplied(18, 19, 22, 140), a),
            ),
        );
        painter.line_segment(
            [p(64.0, 57.0), p(64.0, 102.0)],
            Stroke::new(
                (w * (0.8 / 128.0)).clamp(0.6, 1.0),
                mul_alpha(Color32::from_rgba_unmultiplied(255, 255, 255, 72), a),
            ),
        );
    }

    // Razor-sharp illuminated M ridgeline (BE ice-blue -> silver-white -> NF rose-white).
    let ridge_w = (w * 0.062).clamp(1.15, 2.35);
    painter.line_segment(
        [p(20.0, 80.0), p(43.0, 29.0)],
        Stroke::new(ridge_w, mul_alpha(Color32::from_rgb(0xC8, 0xE0, 0xFA), a)),
    );
    painter.line_segment(
        [p(43.0, 29.0), p(64.0, 57.0)],
        Stroke::new(ridge_w, mul_alpha(Color32::from_rgb(0xEE, 0xF4, 0xFC), a)),
    );
    painter.line_segment(
        [p(64.0, 57.0), p(85.0, 29.0)],
        Stroke::new(ridge_w, mul_alpha(Color32::from_rgb(0xFA, 0xF0, 0xF0), a)),
    );
    painter.line_segment(
        [p(85.0, 29.0), p(108.0, 80.0)],
        Stroke::new(ridge_w, mul_alpha(Color32::from_rgb(0xF7, 0xC8, 0xC8), a)),
    );
}

/// Paints a soft radial-halo LED status indicator (for the live Agent pill).
pub fn paint_agent_led(painter: &Painter, center: Pos2, color: Color32) {
    let halo = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0x3a);
    let mid = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0x70);
    painter.circle_filled(center, 6.0, halo);
    painter.circle_filled(center, 4.0, mid);
    painter.circle_filled(center, 2.7, color);
}

/// Paints a subtle monospace keycap chip (e.g. `V`, `Tab`, `Ctrl+K`, `F9`).
pub fn paint_keycap(painter: &Painter, right_center: Pos2, text: &str, text_color: Color32) {
    let font = FontId::monospace(10.5);
    let galley = painter.layout_no_wrap(text.to_owned(), font, text_color);
    let pad_x = 5.0;
    let pad_y = 2.0;
    let w = (galley.size().x + pad_x * 2.0).max(18.0);
    let h = galley.size().y + pad_y * 2.0;
    let rect = Rect::from_min_size(
        pos2(right_center.x - w, right_center.y - h * 0.5),
        vec2(w, h),
    );
    painter.rect(
        rect,
        CornerRadius::same(3),
        theme::SURFACE_INPUT,
        Stroke::new(1.0, theme::BORDER_INPUT),
        StrokeKind::Inside,
    );
    painter.galley(
        pos2(
            rect.center().x - galley.size().x * 0.5,
            rect.center().y - galley.size().y * 0.5,
        ),
        galley,
        text_color,
    );
}

/// Paints a small rounded pill badge (e.g. `BRUSH`, `12 keys`, `0 out`, `35`).
pub fn paint_pill(
    painter: &Painter,
    right_center: Pos2,
    text: &str,
    bg: Color32,
    border: Color32,
    fg: Color32,
) -> f32 {
    let font = FontId::proportional(10.5);
    let galley = painter.layout_no_wrap(text.to_owned(), font, fg);
    let w = galley.size().x + 12.0;
    let h = galley.size().y + 4.0;
    let rect = Rect::from_min_size(
        pos2(right_center.x - w, right_center.y - h * 0.5),
        vec2(w, h),
    );
    painter.rect(
        rect,
        CornerRadius::same(4),
        bg,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    painter.galley(
        pos2(
            rect.center().x - galley.size().x * 0.5,
            rect.center().y - galley.size().y * 0.5,
        ),
        galley,
        fg,
    );
    w
}

/// Transparent ghost toolbar button with painted vector icon, hover pill, and full accessibility.
pub fn ghost_icon_button(ui: &mut Ui, icon: IconKind, label: &str, enabled: bool) -> Response {
    let font = FontId::proportional(12.5);
    let text_color = if enabled {
        theme::TEXT
    } else {
        theme::TEXT_SUBTLE
    };
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font, text_color);
    let width = 8.0 + 14.0 + 6.0 + galley.size().x + 8.0;
    let (rect, resp) = ui.allocate_exact_size(
        vec2(width, 28.0),
        if enabled {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, enabled, label));

    if ui.is_rect_visible(rect) {
        let bg = if enabled && resp.is_pointer_button_down_on() {
            theme::SURFACE_ACTIVE
        } else if enabled && resp.hovered() {
            theme::SURFACE_HOVER
        } else {
            Color32::TRANSPARENT
        };
        if bg != Color32::TRANSPARENT {
            ui.painter().rect_filled(rect, theme::RADIUS_SM, bg);
        }
        let icon_color = if enabled && resp.hovered() {
            theme::TEXT_TITLE
        } else if enabled {
            theme::TEXT_MUTED
        } else {
            theme::TEXT_SUBTLE
        };
        let icon_rect =
            Rect::from_center_size(pos2(rect.left() + 15.0, rect.center().y), vec2(14.0, 14.0));
        paint_icon(ui.painter(), icon_rect, icon, icon_color);
        let fg = if enabled && resp.hovered() {
            theme::TEXT_TITLE
        } else {
            text_color
        };
        ui.painter().galley(
            pos2(rect.left() + 28.0, rect.center().y - galley.size().y * 0.5),
            galley,
            fg,
        );
    }
    crate::gui::help_tips::with_help_tip(resp, ui, label)
}

/// Full-width 32px left-rail row with painted icon, active 2.5px Brenodi accent bar, and keycap/badge.
pub fn rail_row_button(
    ui: &mut Ui,
    icon: IconKind,
    label: &str,
    right_chip: Option<&str>,
    is_count_badge: bool,
    active: bool,
) -> Response {
    let width = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(width, 32.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));

    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let bg = if active {
            if resp.hovered() {
                theme::ACCENT_SOFT_HOVER
            } else {
                theme::ACCENT_SOFT
            }
        } else if resp.is_pointer_button_down_on() {
            theme::SURFACE_ACTIVE
        } else if resp.hovered() {
            theme::SURFACE_HOVER
        } else {
            Color32::TRANSPARENT
        };
        if bg != Color32::TRANSPARENT {
            p.rect_filled(rect, theme::RADIUS_SM, bg);
        }
        if active {
            let bar = Rect::from_min_max(
                pos2(rect.left(), rect.top() + 3.0),
                pos2(rect.left() + 2.5, rect.bottom() - 3.0),
            );
            p.rect_filled(bar, CornerRadius::same(2), theme::ACCENT);
        }
        let icon_color = if active {
            theme::ACCENT
        } else if resp.hovered() {
            theme::TEXT_TITLE
        } else {
            theme::TEXT_MUTED
        };
        let icon_rect =
            Rect::from_center_size(pos2(rect.left() + 18.0, rect.center().y), vec2(15.0, 15.0));
        paint_icon(p, icon_rect, icon, icon_color);

        let text_color = if active || resp.hovered() {
            theme::TEXT_TITLE
        } else {
            theme::TEXT
        };
        let font = FontId::proportional(12.5);
        p.text(
            pos2(rect.left() + 33.0, rect.center().y),
            Align2::LEFT_CENTER,
            label,
            font,
            text_color,
        );

        if let Some(chip) = right_chip {
            let anchor = pos2(rect.right() - 8.0, rect.center().y);
            if is_count_badge {
                paint_pill(
                    p,
                    anchor,
                    chip,
                    theme::SURFACE_INPUT,
                    theme::BORDER_INPUT,
                    theme::TEXT_MUTED,
                );
            } else {
                paint_keycap(
                    p,
                    anchor,
                    chip,
                    if active {
                        theme::ACCENT
                    } else {
                        theme::TEXT_SUBTLE
                    },
                );
            }
        }
    }
    crate::gui::help_tips::with_help_tip(resp, ui, label)
}

/// Paints a sleek vertical hairline divider inside horizontal bars.
pub fn toolbar_hairline(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(7.0, 20.0), Sense::hover());
    if ui.is_rect_visible(rect) {
        let x = rect.center().x;
        ui.painter().line_segment(
            [pos2(x, rect.top() + 2.0), pos2(x, rect.bottom() - 2.0)],
            Stroke::new(1.0, theme::BORDER),
        );
    }
}
