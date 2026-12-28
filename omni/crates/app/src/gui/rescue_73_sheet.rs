//! Non-modal 3-tab floating sheet (`BSP-Rescue, Rebase & Server`) for Phase 7 Paket 7.3.
//! Zero modal popups (`egui::Area` + `Frame::popup`), zero banned glyphs, 100% AccessKit labels,
//! fits `1280x720` in BOTH DE and EN.

use std::path::Path;

use egui::{Align, Frame, Layout, Margin, Rect, RichText, Stroke, Ui, pos2, vec2};
use omni_session::Session;

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::landscape_sheet::mini_btn;
use crate::gui::rescue_73_map_tab::draw_map_rescue_tab;
use crate::gui::rescue_73_nav_tab::draw_nav_server_tab;
use crate::gui::rescue_73_tabs::draw_smart_rebase_tab;
use crate::gui::state::EditorUiState;
use crate::gui::studio_73_state::{Rescue73State, Rescue73Tab, Rescue73WorkerStatus};
use crate::gui::tactics_sym_widgets::{chip_row, pill_box};
use crate::gui::theme;

const SHEET_POS: (f32, f32) = (276.0, 54.0);
const SHEET_MAX: (f32, f32) = (430.0, 584.0);

/// Draws the non-modal floating "BSP-Rescue, Rebase & Server" sheet when open.
pub fn draw_rescue_73_sheet(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    if !state.studio_42b.rescue_73.open {
        return;
    }
    if !state.show_search && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        state.studio_42b.rescue_73.open = false;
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
    egui::Area::new(egui::Id::unique("omni_rescue_73_sheet"))
        .fixed_pos(pos2(ax, ay))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_max_width(max_w);
            ui.set_max_height(max_h);
            draw_sheet_body(
                ui,
                &mut state.studio_42b.rescue_73,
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
    st: &mut Rescue73State,
    session: &Session,
    cw: f32,
    max_h: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    let style = ui.style().clone();
    Frame::popup(&style)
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
                        RichText::new(if de { "Karte retten" } else { "Map Rescue" })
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
                    (Rescue73Tab::BspRescue, t("Retten", "Rescue")),
                    (Rescue73Tab::SmartRebase, t("Verschieben", "Move")),
                    (Rescue73Tab::NavServer, t("Server & Bots", "Server & Bots")),
                ];
                let _ = chip_row(ui, cw, 26.0, &tabs, &mut st.tab, Some(theme::ACCENT));
                ui.add_space(2.0);

                let scroll_h = (max_h - 122.0).max(140.0);
                let scroll_salt = match st.tab {
                    Rescue73Tab::BspRescue => "omni_73_bsp_rescue_scroll",
                    Rescue73Tab::SmartRebase => "omni_73_smart_rebase_scroll",
                    Rescue73Tab::NavServer => "omni_73_nav_server_scroll",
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
                            Rescue73Tab::BspRescue => {
                                draw_map_rescue_tab(ui, st, iw, de, actions);
                            }
                            Rescue73Tab::SmartRebase => {
                                draw_smart_rebase_tab(ui, st, session, iw, de, actions);
                            }
                            Rescue73Tab::NavServer => {
                                draw_nav_server_tab(ui, st, iw, de, actions);
                            }
                        }
                    });

                ui.add_space(2.0);
                draw_worker_status_pill(ui, &st.status, cw, de);
            });
        });
}

fn draw_worker_status_pill(ui: &mut Ui, status: &Rescue73WorkerStatus, cw: f32, de: bool) {
    let t = |d, e| if de { d } else { e };
    let (bg, br, fg, text) = match status {
        Rescue73WorkerStatus::Idle => (
            theme::SURFACE_INPUT,
            theme::BORDER_INPUT,
            theme::TEXT_MUTED,
            t("Status: Bereit", "Status: Ready").to_owned(),
        ),
        Rescue73WorkerStatus::Running { label_de, label_en } => (
            theme::WARN_BG,
            theme::WARN_BORDER,
            theme::WARN_TEXT,
            format!("{}...", if de { label_de } else { label_en }),
        ),
        Rescue73WorkerStatus::Done { msg_de, msg_en } => (
            theme::SUCCESS_BG,
            theme::SUCCESS_BORDER,
            theme::SUCCESS_TEXT,
            if de { msg_de } else { msg_en }.clone(),
        ),
        Rescue73WorkerStatus::Error(err) => (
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

pub(crate) fn short_file_label(path: Option<&Path>, fallback: &str) -> String {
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
    if count <= 30 {
        s.into_owned()
    } else {
        let tail: String = s.chars().skip(count.saturating_sub(27)).collect();
        format!("...{tail}")
    }
}
