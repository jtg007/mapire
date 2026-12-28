//! Shared compact widget helpers for the Paket 6.2 Check Fairness floating sheet.

use egui::{Align, Button, Color32, Layout, Margin, RichText, Role, Stroke, Ui, WidgetInfo, vec2};

use crate::gui::landscape_sheet::chip;
use crate::gui::theme;

pub(crate) fn fmt_mmss(secs: Option<f64>) -> String {
    match secs {
        Some(v) if v.is_finite() && v >= 0.0 => {
            let s = v.round() as u64;
            format!("{:02}:{:02}", s / 60, s % 60)
        }
        _ => "--:--".to_owned(),
    }
}

pub(crate) fn status_palette(good: bool) -> (Color32, Color32, Color32) {
    if good {
        (
            theme::SUCCESS_BG,
            theme::SUCCESS_BORDER,
            theme::SUCCESS_TEXT,
        )
    } else {
        (theme::WARN_BG, theme::WARN_BORDER, theme::WARN_TEXT)
    }
}

pub(crate) fn table_row(ui: &mut Ui, label: &str, col_be: &str, col_nf: &str, header: bool) {
    let col = if header {
        theme::TEXT_MUTED
    } else {
        theme::TEXT
    };
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(10.5).color(col).strong());
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(RichText::new(col_nf).monospace().size(10.0).color(col));
            ui.add_space(16.0);
            ui.label(RichText::new(col_be).monospace().size(10.0).color(col));
        });
    });
}

pub(crate) fn status_pill(ui: &mut Ui, cw: f32, label: &str, val: &str, good: bool) {
    let (bg, br, fg) = status_palette(good);
    pill_box(ui, cw, bg, br, 4, |ui| {
        ui.horizontal(|ui| {
            let l = ui.label(RichText::new(label).size(10.5).color(fg).strong());
            let _ = crate::gui::help_tips::with_help_tip(l, ui, label);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(RichText::new(val).monospace().size(10.0).color(fg).strong());
            });
        });
    });
}

pub(crate) fn chip_row<T: Copy + PartialEq>(
    ui: &mut Ui,
    cw: f32,
    h: f32,
    items: &[(T, &str)],
    active: &mut T,
    accent: Option<Color32>,
) -> bool {
    let (prev, n, gap) = (*active, items.len(), 3.0_f32);
    let w = ((cw - gap * (n.saturating_sub(1) as f32)) / n.max(1) as f32)
        .floor()
        .max(40.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        for (i, &(val, lbl)) in items.iter().enumerate() {
            let wi = if i + 1 == n {
                (cw - (w + gap) * i as f32).max(w)
            } else {
                w
            };
            if chip(ui, wi, h, lbl, *active == val, accent).clicked() {
                *active = val;
            }
        }
    });
    *active != prev
}

pub(crate) fn pill_box(
    ui: &mut Ui,
    cw: f32,
    bg: Color32,
    border: Color32,
    py: i8,
    add: impl FnOnce(&mut Ui),
) {
    egui::Frame::NONE
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(theme::RADIUS_SM)
        .inner_margin(Margin::symmetric(8, py))
        .show(ui, |ui| {
            ui.set_width((cw - 18.0).max(160.0));
            add(ui);
        });
}

pub(crate) fn checkbox(ui: &mut Ui, checked: &mut bool, label: &str) -> bool {
    let prev = *checked;
    let resp = ui.checkbox(checked, RichText::new(label).size(10.5).color(theme::TEXT));
    resp.widget_info(|| WidgetInfo::selected(Role::CheckBox, true, *checked, label));
    let _ = crate::gui::help_tips::with_help_tip(resp, ui, label);
    *checked != prev
}

pub(crate) fn cta_button(ui: &mut Ui, cw: f32, label: &str, primary: bool) -> egui::Response {
    let (bg, br, fg) = if primary {
        (theme::PLAY_BG, theme::PLAY_BORDER, theme::PLAY_TEXT)
    } else {
        (theme::SURFACE_INPUT, theme::BORDER_STRONG, theme::TEXT)
    };
    let r = ui.add(
        Button::new(RichText::new(label).size(11.0).color(fg).strong())
            .fill(bg)
            .stroke(Stroke::new(1.0, br))
            .corner_radius(theme::RADIUS_SM)
            .min_size(vec2(cw, 27.0)),
    );
    r.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
    crate::gui::help_tips::with_help_tip(r, ui, label)
}
