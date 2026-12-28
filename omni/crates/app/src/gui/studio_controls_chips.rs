//! Flush proportional filter-chip grids, micro badges, and pixel-exact text truncation for
//! `studio_controls.rs`.

use egui::{
    Align2, Color32, CornerRadius, FontId, Pos2, Rect, Role, Sense, Stroke, StrokeKind, Ui,
    WidgetInfo, pos2, vec2,
};

use crate::gui::studio_controls::{CHIP_ACTIVE_BG, CHIP_ACTIVE_BORDER, CHIP_ACTIVE_TEXT, RowBadge};
use crate::gui::theme;

/// Flush 2-row filter grid (dock) or compact single-row strip (shelf).
pub(crate) fn filter_chip_grid<T: Copy + PartialEq>(
    ui: &mut Ui,
    id_salt: &str,
    rows: &[&[T]],
    active: T,
    shelf_single_row: bool,
    label_fn: impl Fn(T) -> &'static str,
) -> Option<T> {
    filter_chip_grid_with_tooltips(
        ui,
        id_salt,
        rows,
        active,
        shelf_single_row,
        label_fn,
        |_| None,
    )
}

/// Flush content-proportioned filter grid with optional per-chip hover tooltips (e.g. *Special / Tools*).
pub(crate) fn filter_chip_grid_with_tooltips<T: Copy + PartialEq>(
    ui: &mut Ui,
    id_salt: &str,
    rows: &[&[T]],
    active: T,
    shelf_single_row: bool,
    label_fn: impl Fn(T) -> &'static str,
    tooltip_fn: impl Fn(T) -> Option<&'static str>,
) -> Option<T> {
    let mut picked = None;
    let gap = 3.0;
    let chip_h = 22.0;
    let font = FontId::proportional(10.5);

    if shelf_single_row {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(gap, gap);
            for row in rows {
                for &cat in *row {
                    let lbl = label_fn(cat);
                    let w = ui
                        .painter()
                        .layout_no_wrap(lbl.to_owned(), font.clone(), theme::TEXT)
                        .size()
                        .x
                        + 16.0;
                    let (rect, resp) = ui.allocate_exact_size(vec2(w, chip_h), Sense::click());
                    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, lbl));
                    paint_filter_chip(ui, rect, lbl, active == cat, resp.hovered());
                    if resp.clicked() {
                        picked = Some(cat);
                        ui.ctx().request_repaint();
                    }
                    if let Some(tip) = tooltip_fn(cat).or_else(|| {
                        crate::gui::help_tips::control_help_tooltip(
                            lbl,
                            crate::gui::help_tips::ui_help_lang(ui),
                        )
                    }) {
                        let _ = resp.on_hover_text(tip);
                    }
                }
            }
        });
        return picked;
    }

    let full_w = ui.available_width();
    for (r_idx, row) in rows.iter().enumerate() {
        if row.is_empty() {
            continue;
        }
        if r_idx > 0 {
            ui.add_space(gap);
        }
        let (row_rect, _) = ui.allocate_exact_size(vec2(full_w, chip_h), Sense::hover());
        let avail = (full_w - gap * (row.len() as f32 - 1.0)).max(24.0);
        let natural: Vec<f32> = row
            .iter()
            .map(|&cat| {
                (ui.painter()
                    .layout_no_wrap(label_fn(cat).to_owned(), font.clone(), theme::TEXT)
                    .size()
                    .x
                    + 10.0)
                    .max(26.0)
            })
            .collect();
        let sum_nat: f32 = natural.iter().sum();
        let mut cursor_x = row_rect.left();
        for (c_idx, &cat) in row.iter().enumerate() {
            let cell_w = if sum_nat <= avail {
                natural[c_idx] + (avail - sum_nat) / row.len() as f32
            } else {
                natural[c_idx] * (avail / sum_nat.max(1.0))
            };
            let x0 = cursor_x;
            let x1 = if c_idx + 1 == row.len() {
                row_rect.right()
            } else {
                x0 + cell_w
            };
            cursor_x = x1 + gap;
            let rect = Rect::from_min_max(pos2(x0, row_rect.top()), pos2(x1, row_rect.bottom()));
            let lbl = label_fn(cat);
            let resp = ui.interact(
                rect,
                ui.make_persistent_id((id_salt, r_idx, c_idx)),
                Sense::click(),
            );
            resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, lbl));
            paint_filter_chip(ui, rect, lbl, active == cat, resp.hovered());
            if resp.clicked() {
                picked = Some(cat);
                ui.ctx().request_repaint();
            }
            if let Some(tip) = tooltip_fn(cat).or_else(|| {
                crate::gui::help_tips::control_help_tooltip(
                    lbl,
                    crate::gui::help_tips::ui_help_lang(ui),
                )
            }) {
                let _ = resp.on_hover_text(tip);
            }
        }
    }
    picked
}

fn paint_filter_chip(ui: &Ui, rect: Rect, label: &str, active: bool, hovered: bool) {
    if !ui.is_rect_visible(rect) {
        return;
    }
    let p = ui.painter();
    let (bg, border, fg) = if active {
        (CHIP_ACTIVE_BG, CHIP_ACTIVE_BORDER, CHIP_ACTIVE_TEXT)
    } else if hovered {
        (
            theme::SURFACE_HOVER,
            theme::BORDER_STRONG,
            theme::TEXT_TITLE,
        )
    } else {
        (
            Color32::from_rgb(0x1A, 0x1D, 0x24),
            Color32::from_rgb(0x25, 0x2A, 0x34),
            theme::TEXT_MUTED,
        )
    };
    p.rect(
        rect,
        CornerRadius::same(4),
        bg,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    let font = FontId::proportional(10.5);
    let fitted = truncate_to_width(p, label, &font, (rect.width() - 6.0).max(12.0));
    p.text(rect.center(), Align2::CENTER_CENTER, fitted, font, fg);
}

pub(crate) fn paint_micro_badge(p: &egui::Painter, right_center: Pos2, b: RowBadge<'_>) -> f32 {
    let font = FontId::monospace(9.0);
    let galley = p.layout_no_wrap(b.text.to_owned(), font, b.fg);
    let w = (galley.size().x + 8.0).max(24.0);
    let h = 15.0;
    let rect = Rect::from_min_size(
        pos2(right_center.x - w, right_center.y - h * 0.5),
        vec2(w, h),
    );
    p.rect(
        rect,
        CornerRadius::same(3),
        b.bg,
        Stroke::new(1.0, b.border),
        StrokeKind::Inside,
    );
    p.galley(
        pos2(
            rect.center().x - galley.size().x * 0.5,
            rect.center().y - galley.size().y * 0.5,
        ),
        galley,
        b.fg,
    );
    w
}

pub(crate) fn truncate_to_width(
    p: &egui::Painter,
    text: &str,
    font: &FontId,
    max_w: f32,
) -> String {
    if p.layout_no_wrap(text.to_owned(), font.clone(), Color32::WHITE)
        .size()
        .x
        <= max_w
    {
        return text.to_owned();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut lo = 1usize;
    let mut hi = chars.len();
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        let mut cand: String = chars[..mid].iter().collect();
        cand.push('…');
        if p.layout_no_wrap(cand, font.clone(), Color32::WHITE)
            .size()
            .x
            <= max_w
        {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let mut out: String = chars[..lo.min(chars.len())].iter().collect();
    out.push('…');
    out
}
