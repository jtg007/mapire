//! Non-modal 3-tab floating sheet (`Assets, .mprefab & PBR`) for Phase 7 Paket 7.1a.
//! Zero modal popups, zero banned glyphs, 100% AccessKit labels, fits `1280x720` in DE and EN.

use std::path::Path;

use egui::{Align, Frame, Layout, Margin, Rect, RichText, Stroke, Ui, pos2, vec2};
use omni_session::Session;

use crate::gui::assets_71a_sheet_pbr::draw_pbr_brush_tab;
use crate::gui::assets_71a_sheet_tabs::{draw_glb_studiomdl_tab, draw_mprefab_sealer_tab};
use crate::gui::assets_71b_tab::{BakeScaleTabView, draw_bake_scale_tab};
use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::landscape_sheet::mini_btn;
use crate::gui::state::EditorUiState;
use crate::gui::studio_71a_state::{Assets71aState, Assets71aTab, Assets71aWorkerStatus};
use crate::gui::tactics_sym_widgets::{chip_row, pill_box};
use crate::gui::theme;

const SHEET_POS: (f32, f32) = (276.0, 54.0);
const SHEET_MAX: (f32, f32) = (430.0, 614.0);

/// Draws the non-modal floating "Assets, .mprefab & PBR" sheet when open.
pub fn draw_assets_71a_sheet(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    if !state.studio_42b.assets_71a.open {
        return;
    }
    if !state.show_search && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        state.studio_42b.assets_71a.open = false;
        return;
    }
    let de = state.lang == Lang::De;
    let max_w = SHEET_MAX.0.min((panel_rect.width() - 24.0).max(280.0));
    let max_h = SHEET_MAX.1.min((panel_rect.height() - 118.0).max(220.0));
    let ax = SHEET_POS.0.clamp(
        panel_rect.left() + 12.0,
        (panel_rect.right() - max_w - 12.0).max(panel_rect.left() + 12.0),
    );
    let ay = panel_rect.top() + 50.0;
    egui::Area::new(egui::Id::unique("omni_assets_71a_sheet"))
        .fixed_pos(pos2(ax, ay))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_max_width(max_w);
            ui.set_max_height(max_h);
            draw_sheet_body(
                ui,
                &mut state.studio_42b.assets_71a,
                session,
                max_w - 24.0,
                max_h,
                de,
                actions,
            );
        });
}

fn draw_sheet_body(
    ui: &mut Ui,
    st: &mut Assets71aState,
    session: &Session,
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
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 4.5;
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(if de {
                            "Eigene Modelle & Texturen"
                        } else {
                            "Own Models & Textures"
                        })
                        .size(13.0)
                        .color(theme::TEXT_TITLE)
                        .strong(),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if mini_btn(ui, "X", t("Schließen", "Close"), vec2(24.0, 22.0)).clicked() {
                            st.open = false;
                        }
                    });
                });
                let tabs = [
                    (Assets71aTab::MprefabSealer, ".mprefab"),
                    (Assets71aTab::GlbStudioMdl, ".glb"),
                    (Assets71aTab::PbrBrush, "PBR"),
                    (Assets71aTab::BakeScale, "Bake & Scale"),
                ];
                let _ = chip_row(ui, cw, 26.0, &tabs, &mut st.tab, Some(theme::ACCENT));
                ui.add_space(2.0);

                let scroll_h = (max_h - 122.0).max(140.0);
                let scroll_salt = match st.tab {
                    Assets71aTab::MprefabSealer => "omni_71a_mprefab_scroll",
                    Assets71aTab::GlbStudioMdl => "omni_71a_glb_scroll",
                    Assets71aTab::PbrBrush => "omni_71a_pbr_scroll",
                    Assets71aTab::BakeScale => "omni_71b_bake_scale_scroll",
                };
                egui::ScrollArea::vertical()
                    .id_salt(scroll_salt)
                    .auto_shrink([false, true])
                    .max_height(scroll_h)
                    .show(ui, |ui| {
                        let iw = (cw - 8.0).max(160.0);
                        ui.set_width(iw);
                        ui.spacing_mut().item_spacing.y = 4.5;
                        match st.tab {
                            Assets71aTab::MprefabSealer => {
                                draw_mprefab_sealer_tab(ui, st, session, iw, de, actions);
                            }
                            Assets71aTab::GlbStudioMdl => {
                                draw_glb_studiomdl_tab(ui, st, iw, de, actions);
                            }
                            Assets71aTab::PbrBrush => {
                                draw_pbr_brush_tab(ui, st, session, iw, de, actions);
                            }
                            Assets71aTab::BakeScale => {
                                let view = BakeScaleTabView::from_session(session);
                                draw_bake_scale_tab(ui, st, &view, iw, de, actions);
                            }
                        }
                    });

                ui.add_space(2.0);
                draw_worker_status_pill(ui, &st.status, cw, de);
            });
        });
}

fn draw_worker_status_pill(ui: &mut Ui, status: &Assets71aWorkerStatus, cw: f32, de: bool) {
    let t = |d, e| if de { d } else { e };
    let (bg, br, fg, text) = match status {
        Assets71aWorkerStatus::Idle => (
            theme::SURFACE_INPUT,
            theme::BORDER_INPUT,
            theme::TEXT_MUTED,
            t("Status: Bereit", "Status: Ready").to_owned(),
        ),
        Assets71aWorkerStatus::Running { label_de, label_en } => (
            theme::WARN_BG,
            theme::WARN_BORDER,
            theme::WARN_TEXT,
            format!("{}...", if de { label_de } else { label_en }),
        ),
        Assets71aWorkerStatus::Done { msg_de, msg_en } => (
            theme::SUCCESS_BG,
            theme::SUCCESS_BORDER,
            theme::SUCCESS_TEXT,
            if de { msg_de } else { msg_en }.clone(),
        ),
        Assets71aWorkerStatus::Error(err) => (
            theme::ERROR_BG,
            theme::ERROR_BORDER,
            theme::ERROR_TEXT,
            format!("{}: {err}", t("Fehler", "Error")),
        ),
    };
    pill_box(ui, cw, bg, br, 4, |ui| {
        ui.add(egui::Label::new(RichText::new(text).size(10.0).color(fg)).wrap());
    });
}

pub(crate) fn short_path_label(path: Option<&Path>, fallback: &str) -> String {
    match path {
        Some(p) => p
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_owned)
            .unwrap_or_else(|| p.to_string_lossy().into_owned()),
        None => fallback.to_owned(),
    }
}

pub(crate) fn short_dir_label(path: Option<&Path>, fallback: &str) -> String {
    let Some(p) = path else {
        return fallback.to_owned();
    };
    let s = p.to_string_lossy();
    let count = s.chars().count();
    if count <= 34 {
        s.into_owned()
    } else {
        let tail: String = s.chars().skip(count.saturating_sub(31)).collect();
        format!("...{tail}")
    }
}

pub(crate) fn sanitize_slug_preview(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_us = false;
    for ch in raw.trim().to_ascii_lowercase().chars() {
        if ch.is_ascii_lowercase() || ch.is_ascii_digit() {
            out.push(ch);
            prev_us = false;
        } else if !prev_us && !out.is_empty() {
            out.push('_');
            prev_us = true;
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "custom_pbr".to_owned()
    } else {
        trimmed.to_owned()
    }
}
