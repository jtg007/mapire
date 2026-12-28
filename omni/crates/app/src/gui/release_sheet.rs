//! Non-modal 3-tab floating sheet (`Minimap (1024px)`, `Config & Briefing`, `Release & FastDL`)
//! for `Paket 6.3a`. Zero modal popups, zero banned glyphs, 100% AccessKit labels, fits `1280x720`.

use egui::{
    Align, Color32, ColorImage, DragValue, Frame, Layout, Margin, Rect, RichText, Stroke, TextEdit,
    TextureHandle, TextureOptions, Ui, pos2, vec2,
};
use omni_session::Session;

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::landscape_sheet::mini_btn;
use crate::gui::minimap_editor_canvas::clear_transient_drag;
use crate::gui::minimap_editor_panel::draw_minimap_editor_tab;
use crate::gui::release_sheet_tabs::{draw_config_tab, draw_release_tab};
use crate::gui::state::EditorUiState;
use crate::gui::studio_63a_state::{Release63aState, ReleaseSheetTab, UiAction63a};
use crate::gui::tactics_sym_widgets::{chip_row, pill_box};
use crate::gui::theme;

const SHEET_POS: (f32, f32) = (276.0, 54.0);
const SHEET_MAX_MINIMAP: (f32, f32) = (628.0, 616.0);
const SHEET_MAX_STANDARD: (f32, f32) = (436.0, 612.0);

/// Draws the non-modal floating "Minimap, Config & Release" sheet when open.
pub fn draw_release_sheet(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &mut EditorUiState,
    _session: &Session,
    actions: &mut Vec<UiAction>,
) {
    if !state.studio_42b.release_63a.open {
        return;
    }
    if !state.show_search && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        state.studio_42b.release_63a.open = false;
        clear_transient_drag(&mut state.studio_42b.release_63a);
        return;
    }
    let de = state.lang == Lang::De;
    let target_max = if state.studio_42b.release_63a.tab == ReleaseSheetTab::Minimap {
        SHEET_MAX_MINIMAP
    } else {
        SHEET_MAX_STANDARD
    };
    let max_w = target_max.0.min((panel_rect.width() - 24.0).max(280.0));
    let max_h = target_max.1.min((panel_rect.height() - 118.0).max(220.0));
    let ax = SHEET_POS.0.clamp(
        panel_rect.left() + 12.0,
        (panel_rect.right() - max_w - 12.0).max(panel_rect.left() + 12.0),
    );
    let ay = panel_rect.top() + 50.0;
    egui::Area::new(egui::Id::unique("omni_release_63a_sheet"))
        .fixed_pos(pos2(ax, ay))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_max_width(max_w);
            ui.set_max_height(max_h);
            draw_sheet_body(
                ui,
                &mut state.studio_42b.release_63a,
                max_w - 24.0,
                max_h,
                de,
                actions,
            );
        });
}

fn draw_sheet_body(
    ui: &mut Ui,
    st: &mut Release63aState,
    cw: f32,
    max_h: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    Frame::NONE
        .fill(theme::SURFACE_CARD)
        .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width(cw);
            ui.set_max_width(cw);
            ui.spacing_mut().item_spacing.y = 4.5;
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(if de {
                        "Minimap & Veröffentlichen"
                    } else {
                        "Minimap & Publish"
                    })
                    .size(13.0)
                    .color(theme::TEXT_TITLE)
                    .strong(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if mini_btn(ui, "X", t("Schließen", "Close"), vec2(24.0, 22.0)).clicked() {
                        st.open = false;
                        clear_transient_drag(st);
                    }
                });
            });
            let tabs = [
                (ReleaseSheetTab::Minimap, "Minimap (1024px)"),
                (ReleaseSheetTab::ConfigBriefing, "Config & Briefing"),
                (ReleaseSheetTab::ReleaseBump, "Release & FastDL"),
            ];
            if chip_row(ui, cw, 26.0, &tabs, &mut st.tab, Some(theme::ACCENT)) {
                clear_transient_drag(st);
                if st.tab == ReleaseSheetTab::Minimap && st.preview_rgb.is_none() {
                    actions.push(UiAction::Action63a(UiAction63a::RefreshMinimapPreview));
                }
            }
            ui.add_space(2.0);
            let scroll_h = (max_h - 86.0).max(160.0);
            match st.tab {
                ReleaseSheetTab::Minimap => {
                    draw_minimap_editor_tab(ui, st, cw, scroll_h, de, actions);
                }
                ReleaseSheetTab::ConfigBriefing => {
                    egui::ScrollArea::vertical()
                        .id_salt("omni_63a_cfg_scroll")
                        .auto_shrink([false, true])
                        .max_height(scroll_h)
                        .show(ui, |ui| {
                            let iw = (cw - 8.0).max(160.0);
                            ui.set_width(iw);
                            draw_config_tab(ui, st, iw, de, actions);
                        });
                }
                ReleaseSheetTab::ReleaseBump => {
                    egui::ScrollArea::vertical()
                        .id_salt("omni_63a_rel_scroll")
                        .auto_shrink([false, true])
                        .max_height(scroll_h)
                        .show(ui, |ui| {
                            let iw = (cw - 8.0).max(160.0);
                            ui.set_width(iw);
                            draw_release_tab(ui, st, iw, de, actions);
                        });
                }
            }
        });
}

pub(crate) fn ensure_minimap_texture(
    ctx: &egui::Context,
    st: &mut Release63aState,
) -> Option<TextureHandle> {
    let cache_id = egui::Id::unique("omni_63a_minimap_tex_cache");
    let Some((sz, rgb)) = st.preview_rgb.as_ref() else {
        ctx.data_mut(|d| d.remove::<TextureHandle>(cache_id));
        st.preview_dirty_tex = false;
        return None;
    };
    let existing = ctx.data_mut(|d| d.get_temp::<TextureHandle>(cache_id));
    if !st.preview_dirty_tex && existing.is_some() {
        return existing;
    }
    let expected = (*sz as usize) * (*sz as usize) * 3;
    if *sz == 0 || rgb.len() != expected {
        ctx.data_mut(|d| d.remove::<TextureHandle>(cache_id));
        st.preview_dirty_tex = false;
        return None;
    }
    let img = ColorImage::from_rgb([*sz as usize, *sz as usize], rgb);
    let handle = ctx.load_texture("omni_63a_minimap_preview", img, TextureOptions::LINEAR);
    ctx.data_mut(|d| d.insert_temp(cache_id, handle.clone()));
    st.preview_dirty_tex = false;
    Some(handle)
}

pub(crate) fn telemetry_pill(
    ui: &mut Ui,
    cw: f32,
    text: &str,
    fg: Color32,
    bg: Color32,
    br: Color32,
) {
    pill_box(ui, cw, bg, br, 4, |ui| {
        ui.add(egui::Label::new(RichText::new(text).size(10.0).color(fg)).wrap());
    });
}

pub(crate) fn drag_f64_field(
    ui: &mut Ui,
    w: f32,
    label: &str,
    val: &mut f64,
    range: std::ops::RangeInclusive<f64>,
    step: f64,
) {
    ui.horizontal(|ui| {
        ui.set_width(w);
        let lbl = ui.label(RichText::new(label).size(10.0).color(theme::TEXT_MUTED));
        let lbl = crate::gui::help_tips::with_help_tip(lbl, ui, label);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let dv = DragValue::new(val)
                .range(range)
                .speed(step * 0.2)
                .max_decimals(2);
            let r = ui.add(dv).labelled_by(lbl.id);
            let _ = crate::gui::help_tips::with_help_tip(r, ui, label);
        });
    });
}

pub(crate) fn drag_u32_field(
    ui: &mut Ui,
    w: f32,
    label: &str,
    val: &mut u32,
    range: std::ops::RangeInclusive<u32>,
) {
    ui.horizontal(|ui| {
        ui.set_width(w);
        let lbl = ui.label(RichText::new(label).size(10.0).color(theme::TEXT_MUTED));
        let lbl = crate::gui::help_tips::with_help_tip(lbl, ui, label);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let r = ui
                .add(DragValue::new(val).range(range).speed(1.0))
                .labelled_by(lbl.id);
            let _ = crate::gui::help_tips::with_help_tip(r, ui, label);
        });
    });
}

pub(crate) fn labeled_text_input(ui: &mut Ui, cw: f32, label: &str, buf: &mut String) {
    let lbl = ui.label(RichText::new(label).size(10.0).color(theme::TEXT_MUTED));
    let lbl = crate::gui::help_tips::with_help_tip(lbl, ui, label);
    let r = ui
        .add(TextEdit::singleline(buf).desired_width(cw))
        .labelled_by(lbl.id);
    let _ = crate::gui::help_tips::with_help_tip(r, ui, label);
}
