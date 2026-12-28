//! Shared Triple-A Studio primitives: recessed wells, edge-to-edge segmented switches,
//! flat underline tabs, magnifying-glass search bars, flush filter grids, and pixel-exact text fit.

use egui::{
    Align2, Color32, CornerRadius, FontId, Frame, Margin, Rect, RichText, Role, Sense, Stroke,
    StrokeKind, Ui, WidgetInfo, pos2, vec2,
};

use crate::gui::icons::{IconKind, paint_icon};
pub(crate) use crate::gui::studio_controls_chips::{
    filter_chip_grid, filter_chip_grid_with_tooltips, paint_micro_badge, truncate_to_width,
};
use crate::gui::theme;

pub(crate) const WELL_BG: Color32 = theme::BG;
pub(crate) const WELL_BORDER: Color32 = Color32::from_rgb(0x23, 0x27, 0x31);
pub(crate) const ROW_HOVER: Color32 = Color32::from_rgb(0x19, 0x1D, 0x26);
pub(crate) const ROW_SELECTED: Color32 = Color32::from_rgb(0x16, 0x25, 0x38);
pub(crate) const ROW_DIVIDER: Color32 = Color32::from_rgb(0x1A, 0x1E, 0x26);
pub(crate) const CHIP_ACTIVE_BG: Color32 = Color32::from_rgb(0x19, 0x2A, 0x40);
pub(crate) const CHIP_ACTIVE_BORDER: Color32 = Color32::from_rgb(0x3D, 0x6B, 0xA0);
pub(crate) const CHIP_ACTIVE_TEXT: Color32 = Color32::from_rgb(0x94, 0xC6, 0xFA);

/// One segment inside `segmented_switch`.
#[derive(Clone, Copy)]
pub(crate) struct SegItem<'a> {
    pub label: &'a str,
    pub active: bool,
    pub enabled: bool,
}

/// One compact monospace badge painted on the right edge of a flat row or footer.
#[derive(Clone, Copy)]
pub(crate) struct RowBadge<'a> {
    pub text: &'a str,
    pub bg: Color32,
    pub border: Color32,
    pub fg: Color32,
}

/// Recessed L0 list-well frame used by Entities, Props, Materials, Scene Outliner, and Palette.
pub(crate) fn recessed_well_frame(margin: i8) -> Frame {
    Frame::NONE
        .fill(WELL_BG)
        .stroke(Stroke::new(1.0, WELL_BORDER))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::same(margin))
}

/// Unified edge-to-edge recessed segmented switch (`Object | Face`, `Props | Entities`, `Static | Dyn`).
pub(crate) fn segmented_switch(
    ui: &mut Ui,
    id_salt: &str,
    width: f32,
    height: f32,
    items: &[SegItem<'_>],
) -> Option<usize> {
    segmented_switch_named(ui, id_salt, "", width, height, items)
}

/// Like [`segmented_switch`]; screen readers say `name` before each choice, which tells several
/// switches with the same choices apart.
pub(crate) fn segmented_switch_named(
    ui: &mut Ui,
    id_salt: &str,
    name: &str,
    width: f32,
    height: f32,
    items: &[SegItem<'_>],
) -> Option<usize> {
    if items.is_empty() {
        return None;
    }
    let (track, _) = ui.allocate_exact_size(vec2(width, height), Sense::hover());
    if ui.is_rect_visible(track) {
        ui.painter().rect(
            track,
            theme::RADIUS_MD,
            WELL_BG,
            Stroke::new(1.0, WELL_BORDER),
            StrokeKind::Inside,
        );
    }

    let inner = track.shrink(2.0);
    let gap = 2.0;
    let font = FontId::proportional(11.0);
    let avail = (inner.width() - gap * (items.len() as f32 - 1.0)).max(24.0);
    let natural: Vec<f32> = items
        .iter()
        .map(|it| {
            (ui.painter()
                .layout_no_wrap(it.label.to_owned(), font.clone(), theme::TEXT)
                .size()
                .x
                + 12.0)
                .max(32.0)
        })
        .collect();
    let sum_nat: f32 = natural.iter().sum();
    let mut cursor_x = inner.left();
    let mut clicked = None;

    for (idx, item) in items.iter().enumerate() {
        let seg_w = if sum_nat <= avail {
            natural[idx] + (avail - sum_nat) / items.len() as f32
        } else {
            natural[idx] * (avail / sum_nat.max(1.0))
        };
        let x0 = cursor_x;
        let x1 = if idx + 1 == items.len() {
            inner.right()
        } else {
            x0 + seg_w
        };
        cursor_x = x1 + gap;
        let rect = Rect::from_min_max(pos2(x0, inner.top()), pos2(x1, inner.bottom()));
        let sense = if item.enabled {
            Sense::click()
        } else {
            Sense::hover()
        };
        let resp = ui.interact(rect, ui.make_persistent_id((id_salt, idx)), sense);
        resp.widget_info(|| {
            let label = if name.is_empty() {
                item.label.to_owned()
            } else {
                format!("{name}: {}", item.label)
            };
            WidgetInfo::labeled(Role::Button, item.enabled, label)
        });
        let resp = crate::gui::help_tips::with_help_tip(resp, ui, item.label);

        if ui.is_rect_visible(rect) {
            let p = ui.painter();
            let (bg, border, fg) = if !item.enabled {
                (
                    Color32::TRANSPARENT,
                    Color32::TRANSPARENT,
                    theme::TEXT_SUBTLE,
                )
            } else if item.active {
                (
                    Color32::from_rgb(0x23, 0x2A, 0x37),
                    Color32::from_rgb(0x3D, 0x62, 0x8F),
                    theme::TEXT_TITLE,
                )
            } else if resp.hovered() {
                (ROW_HOVER, Color32::TRANSPARENT, theme::TEXT)
            } else {
                (
                    Color32::TRANSPARENT,
                    Color32::TRANSPARENT,
                    theme::TEXT_MUTED,
                )
            };
            if bg != Color32::TRANSPARENT {
                p.rect(
                    rect,
                    CornerRadius::same(4),
                    bg,
                    Stroke::new(1.0, border),
                    StrokeKind::Inside,
                );
            }
            let font = FontId::proportional(11.0);
            let fitted = truncate_to_width(p, item.label, &font, (rect.width() - 6.0).max(16.0));
            p.text(rect.center(), Align2::CENTER_CENTER, fitted, font, fg);
        }
        if item.enabled && resp.clicked() {
            clicked = Some(idx);
            ui.ctx().request_repaint();
        }
    }
    clicked
}

/// Sleek flat underline tab strip (`Build | World | Scene [N]` and Bottom Shelf tabs).
pub(crate) fn underline_tab_bar(
    ui: &mut Ui,
    id_salt: &str,
    width: f32,
    tabs: &[(&str, Option<usize>, bool)],
    equal_width: bool,
) -> Option<usize> {
    if tabs.is_empty() {
        return None;
    }
    let h = 26.0;
    let (bar, _) = ui.allocate_exact_size(vec2(width, h), Sense::hover());
    if ui.is_rect_visible(bar) {
        ui.painter().line_segment(
            [
                pos2(bar.left(), bar.bottom() - 0.5),
                pos2(bar.right(), bar.bottom() - 0.5),
            ],
            Stroke::new(1.0, theme::BORDER),
        );
    }

    let mut cursor_x = bar.left();
    let slot_w = bar.width() / tabs.len() as f32;
    let mut clicked = None;

    for (idx, &(label, count, active)) in tabs.iter().enumerate() {
        let accessible = match count {
            Some(n) => format!("{label} {n}"),
            None => label.to_owned(),
        };
        let label_g = ui.painter().layout_no_wrap(
            label.to_owned(),
            FontId::proportional(11.5),
            theme::TEXT_TITLE,
        );
        let count_text = count.map(format_tab_count);
        let badge_w = count_text.as_deref().map_or(0.0, |txt| {
            let g = ui.painter().layout_no_wrap(
                txt.to_owned(),
                FontId::monospace(9.0),
                theme::TEXT_MUTED,
            );
            g.size().x + 8.0
        });
        let tab_w = if equal_width {
            if idx + 1 == tabs.len() {
                bar.right() - cursor_x
            } else {
                slot_w
            }
        } else {
            (label_g.size().x + badge_w + 20.0).max(58.0)
        };
        let rect = Rect::from_min_size(pos2(cursor_x, bar.top()), vec2(tab_w, h));
        cursor_x += tab_w;

        let resp = ui.interact(rect, ui.make_persistent_id((id_salt, idx)), Sense::click());
        resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, &accessible));
        let resp = crate::gui::help_tips::with_help_tip(resp, ui, label);

        if ui.is_rect_visible(rect) {
            let p = ui.painter();
            let fg = if active {
                theme::TEXT_TITLE
            } else if resp.hovered() {
                theme::TEXT
            } else {
                theme::TEXT_MUTED
            };
            let total_w = label_g.size().x + if badge_w > 0.0 { badge_w + 4.0 } else { 0.0 };
            let start_x = rect.center().x - total_w * 0.5;
            p.text(
                pos2(start_x, rect.center().y - 1.0),
                Align2::LEFT_CENTER,
                label,
                FontId::proportional(11.5),
                fg,
            );
            if let Some(txt) = count_text.as_deref() {
                let bx = start_x + label_g.size().x + 4.0;
                let pr = Rect::from_min_size(pos2(bx, rect.center().y - 7.5), vec2(badge_w, 13.0));
                let (bg, brd, nfg) = if active {
                    (CHIP_ACTIVE_BG, CHIP_ACTIVE_BORDER, CHIP_ACTIVE_TEXT)
                } else {
                    (theme::SURFACE_CARD, theme::BORDER_CARD, theme::TEXT_MUTED)
                };
                p.rect(
                    pr,
                    CornerRadius::same(4),
                    bg,
                    Stroke::new(1.0, brd),
                    StrokeKind::Inside,
                );
                p.text(
                    pr.center(),
                    Align2::CENTER_CENTER,
                    txt,
                    FontId::monospace(9.0),
                    nfg,
                );
            }
            if active {
                let inset = if equal_width { 6.0 } else { 4.0 };
                let bar_rect = Rect::from_min_max(
                    pos2(rect.left() + inset, rect.bottom() - 2.0),
                    pos2(rect.right() - inset, rect.bottom()),
                );
                p.rect_filled(bar_rect, CornerRadius::same(1), theme::ACCENT);
            }
        }
        if resp.clicked() {
            clicked = Some(idx);
            ui.ctx().request_repaint();
        }
    }
    clicked
}

fn format_tab_count(n: usize) -> String {
    if n <= 999 {
        n.to_string()
    } else if n < 10_000 {
        format!("{:.1}k", n as f32 / 1000.0)
    } else {
        "9k+".to_owned()
    }
}

/// Flush full-width recessed studio search input with magnifying glass icon and inline `×` clear.
pub(crate) fn studio_search_bar(
    ui: &mut Ui,
    id_salt: &str,
    query: &mut String,
    hint: &str,
    de: bool,
) {
    let full_w = ui.available_width();
    let (rect, bg_resp) = ui.allocate_exact_size(vec2(full_w, 28.0), Sense::click());
    let has_text = !query.is_empty();
    let edit_id = ui.make_persistent_id(id_salt);
    if bg_resp.clicked() {
        ui.ctx().memory_mut(|m| m.request_focus(edit_id));
        ui.ctx().request_repaint();
    }
    let focused = ui.ctx().memory(|m| m.has_focus(edit_id));

    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let border = if focused { theme::ACCENT } else { WELL_BORDER };
        p.rect(
            rect,
            theme::RADIUS_MD,
            WELL_BG,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        paint_icon(
            p,
            Rect::from_center_size(pos2(rect.left() + 13.0, rect.center().y), vec2(12.5, 12.5)),
            IconKind::SearchGlass,
            if focused {
                theme::ACCENT
            } else {
                theme::TEXT_SUBTLE
            },
        );
    }

    let right_pad = if has_text { 24.0 } else { 8.0 };
    let edit_rect = Rect::from_min_max(
        pos2(rect.left() + 25.0, rect.top() + 5.0),
        pos2(
            (rect.right() - right_pad).max(rect.left() + 40.0),
            rect.bottom() - 4.0,
        ),
    );
    let edit_resp = ui.place(
        edit_rect,
        egui::TextEdit::singleline(query)
            .id(edit_id)
            .frame(Frame::NONE)
            .font(FontId::proportional(11.5))
            .text_color(theme::TEXT_TITLE)
            .desired_width(edit_rect.width())
            .hint_text(RichText::new(hint).size(11.0).color(theme::TEXT_SUBTLE)),
    );
    ui.ctx()
        .accesskit_node_builder(edit_resp.id, |node| node.set_label(hint));

    if has_text {
        let clear_rect =
            Rect::from_center_size(pos2(rect.right() - 13.0, rect.center().y), vec2(16.0, 16.0));
        let clear_resp = ui.interact(
            clear_rect,
            ui.make_persistent_id((id_salt, "clear")),
            Sense::click(),
        );
        let clear_lbl = if de { "Suche leeren" } else { "Clear search" };
        clear_resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, clear_lbl));
        let clear_resp = clear_resp.on_hover_text(clear_lbl);
        if ui.is_rect_visible(clear_rect) {
            let p = ui.painter();
            if clear_resp.hovered() {
                p.circle_filled(clear_rect.center(), 7.5, theme::SURFACE_HOVER);
            }
            let c = clear_rect.center();
            let d = 3.2;
            let st = Stroke::new(
                1.3,
                if clear_resp.hovered() {
                    theme::TEXT_TITLE
                } else {
                    theme::TEXT_MUTED
                },
            );
            p.line_segment([pos2(c.x - d, c.y - d), pos2(c.x + d, c.y + d)], st);
            p.line_segment([pos2(c.x + d, c.y - d), pos2(c.x - d, c.y + d)], st);
        }
        if clear_resp.clicked() {
            query.clear();
            ui.ctx().request_repaint();
        }
    }
}
