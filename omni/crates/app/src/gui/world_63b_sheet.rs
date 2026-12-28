//! Non-modal 3-tab floating sheet (`3D-Skybox & Panorama`, `Atmosphäre & Detail`, `Wetter & Effekte`)
//! for `Paket 6.3b`. Zero modal popups, zero banned glyphs, 100% AccessKit labels, fits `1280x720`.

use egui::{
    Align, Button, DragValue, Frame, Layout, Margin, Rect, RichText, Role, Stroke, Ui, WidgetInfo,
    pos2, vec2,
};
use omni_session::Session;

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::landscape_sheet::{caption, mini_btn};
use crate::gui::release_sheet::telemetry_pill;
use crate::gui::state::EditorUiState;
use crate::gui::studio_63b_state::{UiAction63b, World63bState, World63bTab, World63bWorkerStatus};
use crate::gui::tactics_sym_widgets::{checkbox, chip_row, pill_box};
use crate::gui::theme;
use crate::gui::world_63b_sheet_tabs::{
    draw_atmosphere_detail_tab, draw_skybox_panorama_tab, draw_vis_and_fx_tab,
};
use omni_session::DETAIL_SPRITE_HARD_CAP;

const SHEET_POS: (f32, f32) = (276.0, 54.0);
const SHEET_MAX: (f32, f32) = (456.0, 614.0);

/// Draws the non-modal floating "Himmel, Wetter & Stimmung" sheet when open.
pub fn draw_world_63b_sheet(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    if !state.studio_42b.world_63b.open {
        return;
    }
    if !state.show_search && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        state.studio_42b.world_63b.open = false;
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
    egui::Area::new(egui::Id::unique("omni_world_63b_sheet"))
        .fixed_pos(pos2(ax, ay))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_max_width(max_w);
            ui.set_max_height(max_h);
            draw_sheet_body(
                ui,
                &mut state.studio_42b.world_63b,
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
    st: &mut World63bState,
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
            ui.spacing_mut().item_spacing.y = 4.5;
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(t("Himmel, Wetter & Stimmung", "Sky, Weather & Mood"))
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
                (
                    World63bTab::SkyboxPanorama,
                    t("3D-Skybox & Panorama", "3D Skybox & Panorama"),
                ),
                (
                    World63bTab::AtmosphereDetail,
                    t("Atmosphäre & Detail", "Atmosphere & Detail"),
                ),
                (
                    World63bTab::VisAndFx,
                    t("Wetter & Effekte", "Weather & Effects"),
                ),
            ];
            let _ = chip_row(ui, cw, 26.0, &tabs, &mut st.tab, Some(theme::ACCENT));
            ui.add_space(2.0);

            let scroll_h = (max_h - 122.0).max(140.0);
            let scroll_salt = match st.tab {
                World63bTab::SkyboxPanorama => "omni_63b_sky_scroll",
                World63bTab::AtmosphereDetail => "omni_63b_atmo_scroll",
                World63bTab::VisAndFx => "omni_63b_vis_scroll",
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
                        World63bTab::SkyboxPanorama => {
                            draw_skybox_panorama_tab(ui, st, iw, de, actions);
                        }
                        World63bTab::AtmosphereDetail => {
                            draw_atmosphere_detail_tab(ui, st, session, iw, de, actions);
                        }
                        World63bTab::VisAndFx => {
                            draw_vis_and_fx_tab(ui, st, iw, de, actions);
                        }
                    }
                });

            ui.add_space(2.0);
            draw_worker_status_pill(ui, &st.status, cw, de);
        });
}

fn draw_worker_status_pill(ui: &mut Ui, status: &World63bWorkerStatus, cw: f32, de: bool) {
    let t = |d, e| if de { d } else { e };
    let (bg, br, fg, text) = match status {
        World63bWorkerStatus::Idle => (
            theme::SURFACE_INPUT,
            theme::BORDER_INPUT,
            theme::TEXT_MUTED,
            t("Status: Bereit", "Status: Ready").to_owned(),
        ),
        World63bWorkerStatus::Running { label_de, label_en } => (
            theme::WARN_BG,
            theme::WARN_BORDER,
            theme::WARN_TEXT,
            format!("{}...", if de { label_de } else { label_en }),
        ),
        World63bWorkerStatus::Done {
            summary_de,
            summary_en,
        } => (
            theme::SUCCESS_BG,
            theme::SUCCESS_BORDER,
            theme::SUCCESS_TEXT,
            if de { summary_de } else { summary_en }.clone(),
        ),
        World63bWorkerStatus::Error(err) => (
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

pub(crate) fn draw_detail_and_cubemap_sections(
    ui: &mut Ui,
    st: &mut World63bState,
    session: &Session,
    cw: f32,
    de: bool,
    busy: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    ui.add_space(6.0);
    caption(ui, "DETAIL.VBSP (GRASS02C) & FOLIAGE-.RAD");
    let b = st.cached_detail_budget(session);
    let (fg, bg, br, note) = if b.clamped {
        (
            theme::WARN_TEXT,
            theme::WARN_BG,
            theme::WARN_BORDER,
            t("Clamp aktiv", "Clamp active"),
        )
    } else if b.within_limit {
        (
            theme::SUCCESS_TEXT,
            theme::SUCCESS_BG,
            theme::SUCCESS_BORDER,
            "OK",
        )
    } else {
        (
            theme::ERROR_TEXT,
            theme::ERROR_BG,
            theme::ERROR_BORDER,
            t("Limit überschritten", "Over limit"),
        )
    };
    let pill = format!(
        "Detail-Sprites: {} / {DETAIL_SPRITE_HARD_CAP} ({note})",
        b.estimated_sprites
    );
    telemetry_pill(ui, cw, &pill, fg, bg, br);
    let stage_lbl = t(
        "detail.vbsp + Foliage-.rad erzeugen",
        "Stage detail.vbsp + Foliage-.rad",
    );
    if action_btn(ui, cw, stage_lbl, !busy, false).clicked() {
        actions.push(UiAction::Action63b(UiAction63b::StageDetailAndRadAssets));
    }

    ui.add_space(6.0);
    caption(ui, "AUTO-CUBEMAP-BAKING");
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 12.0;
        checkbox(ui, &mut st.bake_hdr, "HDR");
        checkbox(ui, &mut st.bake_ldr, "LDR");
    });
    let bw = ((cw - 6.0) * 0.5).floor().max(110.0);
    let can_bake = !busy && (st.bake_hdr || st.bake_ldr);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        if action_btn(ui, bw, t("Plan prüfen", "Check Plan"), can_bake, false).clicked() {
            actions.push(UiAction::Action63b(UiAction63b::PlanOrBakeCubemaps {
                run_bake: false,
            }));
        }
        let rw = (cw - 6.0 - bw).max(bw);
        if action_btn(
            ui,
            rw,
            t("Cubemaps backen", "Bake Cubemaps"),
            can_bake,
            false,
        )
        .clicked()
        {
            actions.push(UiAction::Action63b(UiAction63b::PlanOrBakeCubemaps {
                run_bake: true,
            }));
        }
    });
    if !st.cubemap_plan_summary.is_empty() {
        telemetry_pill(
            ui,
            cw,
            &st.cubemap_plan_summary,
            theme::TEXT,
            theme::SURFACE_INPUT,
            theme::BORDER_INPUT,
        );
    }
}

pub(crate) fn drag_f32(
    ui: &mut Ui,
    w: f32,
    lbl: &str,
    v: &mut f32,
    r: std::ops::RangeInclusive<f32>,
    s: f32,
) {
    ui.horizontal(|ui| {
        ui.set_width(w);
        let l = ui.label(RichText::new(lbl).size(10.0).color(theme::TEXT_MUTED));
        let l = crate::gui::help_tips::with_help_tip(l, ui, lbl);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let dv = DragValue::new(v)
                .range(r)
                .speed(f64::from(s) * 0.25)
                .max_decimals(2);
            let resp = ui.add(dv).labelled_by(l.id);
            let _ = crate::gui::help_tips::with_help_tip(resp, ui, lbl);
        });
    });
}

pub(crate) fn drag_u8(ui: &mut Ui, w: f32, lbl: &str, v: &mut u8, r: std::ops::RangeInclusive<u8>) {
    ui.horizontal(|ui| {
        ui.set_width(w);
        let l = ui.label(RichText::new(lbl).size(10.0).color(theme::TEXT_MUTED));
        let l = crate::gui::help_tips::with_help_tip(l, ui, lbl);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let resp = ui
                .add(DragValue::new(v).range(r).speed(1.0))
                .labelled_by(l.id);
            let _ = crate::gui::help_tips::with_help_tip(resp, ui, lbl);
        });
    });
}

pub(crate) fn action_btn(
    ui: &mut Ui,
    cw: f32,
    lbl: &str,
    enabled: bool,
    primary: bool,
) -> egui::Response {
    let (bg, br, fg) = if !enabled {
        (theme::SURFACE_INPUT, theme::BORDER, theme::TEXT_SUBTLE)
    } else if primary {
        (theme::PLAY_BG, theme::PLAY_BORDER, theme::PLAY_TEXT)
    } else {
        (theme::SURFACE_INPUT, theme::BORDER_STRONG, theme::TEXT)
    };
    let b = Button::new(RichText::new(lbl).size(11.0).color(fg).strong())
        .fill(bg)
        .stroke(Stroke::new(1.0, br))
        .corner_radius(theme::RADIUS_SM)
        .min_size(vec2(cw, 27.0));
    let r = ui.add_enabled(enabled, b);
    r.widget_info(|| WidgetInfo::labeled(Role::Button, enabled, lbl));
    crate::gui::help_tips::with_help_tip(r, ui, lbl)
}
