//! Extracted bottom status bar and floating inline sheet/overlay draws so `chrome.rs`
//! stays comfortably below the 600-line ceiling.

use egui::{
    Align, Align2, Color32, FontId, Frame, Layout, Margin, Rect, RichText, Role, Sense, Stroke, Ui,
    WidgetInfo, pos2, vec2,
};
use omni_session::{CheckReport, Session};

use crate::gui::agent_popover_81::draw_agent_popover;
use crate::gui::chrome::{UiAction, UiFrameMetrics};
use crate::gui::compile_popover::draw_compile_popover;
use crate::gui::file_dialogs::draw_drop_zone_overlay;
use crate::gui::guardian::draw_guardian_popover;
use crate::gui::i18n::UiStrings;
use crate::gui::overlays::draw_left_inline_cards;
use crate::gui::state::EditorUiState;
use crate::gui::theme;

pub(crate) fn draw_status_bar(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    report: &CheckReport,
    metrics: &mut UiFrameMetrics,
) {
    let s = state.strings();
    let frame = Frame::NONE
        .fill(theme::MENU_BAR_BG)
        .inner_margin(Margin::symmetric(12, 3));
    egui::Panel::bottom("omni_status_bar")
        .resizable(false)
        .exact_size(24.0)
        .frame(frame)
        .show(ui, |ui| {
            let bar_rect = ui.max_rect();
            ui.horizontal_centered(|ui| {
                let left = format!(
                    "{} {}  ·  {} {}  ·  {}p Empires  ·  ~{} {}",
                    session.map().blocks.len(),
                    s.status_blocks,
                    session.map().entities.len(),
                    s.status_entities,
                    report.target_players,
                    report.headroom.estimated_buildable_vehicles,
                    s.guardian_vehicles_free
                );
                let budget_tip = match state.lang {
                    crate::gui::i18n::Lang::De => {
                        "Karten-Überblick: Zeigt deine Blöcke, Objekte und wie viele Panzer/Gebäude die Spieler im 64-Spieler-Match noch bauen können (Source hat ein hartes Limit von 2048 Netzwerk-Objekten)."
                    }
                    crate::gui::i18n::Lang::En => {
                        "Map summary: Shows blocks, objects, and how many vehicles/buildings teams can still build mid-match (Source Engine has a hard 2048 networked entity cap)."
                    }
                };
                ui.label(RichText::new(left).size(11.0).color(theme::TEXT_MUTED))
                    .on_hover_text(budget_tip);
                if state.compile_running {
                    let stage = state.compile_stage.as_deref().unwrap_or("vbsp");
                    let stage_tip = match (stage, state.lang == crate::gui::i18n::Lang::De) {
                        ("vbsp", true) => "Schritt 1 (VBSP): Baut Geometrie und prüft auf Lecks.",
                        ("vbsp", false) => "Step 1 (VBSP): Builds world geometry and checks for leaks.",
                        ("vvis", true) => "Schritt 2 (VVIS): Berechnet, welche Räume/Täler einander sehen.",
                        ("vvis", false) => "Step 2 (VVIS): Computes visibility between rooms and valleys.",
                        ("vrad", true) => "Schritt 3 (VRAD): Backt Sonnenlicht, Lampen und Schatten.",
                        ("vrad", false) => "Step 3 (VRAD): Bakes sun, lamp lighting, and shadows.",
                        (_, true) => "Karten-Übersetzung läuft im Hintergrund.",
                        (_, false) => "Map compilation is running in the background.",
                    };
                    ui.label(RichText::new("·").size(11.0).color(theme::BORDER_STRONG));
                    ui.label(
                        RichText::new(format!("[{stage}...]"))
                            .size(11.0)
                            .color(theme::WARN)
                            .strong(),
                    )
                    .on_hover_text(stage_tip);
                }
                if let Some(last_log) = state.compile_log.last() {
                    ui.label(RichText::new("·").size(11.0).color(theme::BORDER_STRONG));
                    ui.add(
                        egui::Label::new(RichText::new(last_log).size(11.0).color(theme::ACCENT))
                            .truncate(),
                    )
                    .on_hover_text(last_log);
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;

                    metrics.fixed_rest_controls += 1;
                    if footer_link(
                        ui,
                        s.status_shortcuts,
                        theme::TEXT_MUTED,
                        state.show_cheatsheet,
                    )
                    .clicked()
                    {
                        state.show_cheatsheet = !state.show_cheatsheet;
                    }

                    ui.label(RichText::new("·").size(11.0).color(theme::BORDER_STRONG));

                    metrics.fixed_rest_controls += 1;
                    if footer_link(ui, state.lang.code(), theme::ACCENT, false).clicked() {
                        state.toggle_lang();
                    }
                });
            });

            let y = bar_rect.top() - 2.5;
            ui.painter().line_segment(
                [
                    pos2(bar_rect.left() - 12.0, y),
                    pos2(bar_rect.right() + 12.0, y),
                ],
                Stroke::new(1.0, theme::MENU_BAR_BORDER),
            );
        });
}

fn footer_link(ui: &mut Ui, label: &str, color: Color32, active: bool) -> egui::Response {
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), FontId::proportional(11.0), color);
    let w = galley.size().x + 10.0;
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 18.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        if active || resp.hovered() {
            p.rect_filled(rect, theme::RADIUS_SM, theme::SURFACE_HOVER);
        }
        let fg = if resp.hovered() || active {
            theme::TEXT_TITLE
        } else {
            color
        };
        p.text(
            rect.center(),
            Align2::CENTER_CENTER,
            label,
            FontId::proportional(11.0),
            fg,
        );
    }
    crate::gui::help_tips::with_help_tip(resp, ui, label)
}

pub(crate) fn draw_central_sheets_and_overlays(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &mut EditorUiState,
    session: &Session,
    report: &CheckReport,
    actions: &mut Vec<UiAction>,
    s: UiStrings,
) {
    crate::gui::entity_report_sheet::draw_central_42a_sheets(
        ctx, panel_rect, state, session, actions,
    );
    crate::gui::landscape_sheet::draw_landscape_sheet(ctx, panel_rect, state, session, actions);
    crate::gui::world_dressing_sheet::draw_world_dressing_sheet(
        ctx, panel_rect, state, session, actions,
    );
    crate::gui::empires_tools_sheet::draw_empires_tools_sheet(
        ctx, panel_rect, state, session, actions,
    );
    crate::gui::tactics_sym_sheet::draw_tactics_sym_sheet(ctx, panel_rect, state, session, actions);
    crate::gui::release_sheet::draw_release_sheet(ctx, panel_rect, state, session, actions);
    crate::gui::world_63b_sheet::draw_world_63b_sheet(ctx, panel_rect, state, session, actions);
    crate::gui::opt_sheet::draw_opt_sheet(ctx, panel_rect, state, session, actions);
    crate::gui::assets_71a_sheet::draw_assets_71a_sheet(ctx, panel_rect, state, session, actions);
    crate::gui::rescue_73_sheet::draw_rescue_73_sheet(ctx, panel_rect, state, session, actions);
    crate::gui::settings_sheet::draw_settings_sheet(ctx, panel_rect, state, actions);
    crate::gui::starter_sheet::draw_starter_sheet(ctx, panel_rect, state, actions);
    crate::gui::playtest_72_hud::draw_playtest_hud(ctx, panel_rect, state, actions);
    crate::gui::minimap_dock_2d::draw_minimap_dock_2d(ctx, panel_rect, state, session, actions);
    crate::gui::ghost_banner_81::draw_ghost_banner(ctx, panel_rect, state, actions);
    crate::gui::agent_live::draw_agent_caption(ctx, panel_rect, state);

    if state.leak_banner.is_some()
        || state.pending_discard.is_some()
        || state.show_cheatsheet
        || state.show_about_card
    {
        egui::Area::new(egui::Id::unique("omni_viewport_left_overlays"))
            .fixed_pos(panel_rect.min + vec2(12.0, 48.0))
            .order(egui::Order::Foreground)
            .fade_in(false)
            .show(ctx, |ui| {
                ui.set_max_width((panel_rect.width() - 24.0).max(260.0));
                draw_left_inline_cards(ui, state, actions, s);
            });
    }

    if state.show_guardian_popover || state.show_agent_popover || state.show_compile_popover {
        let card_w = 434.0_f32.min((panel_rect.width() - 24.0).max(280.0));
        let x = (panel_rect.right() - card_w - 12.0).max(panel_rect.left() + 12.0);
        let max_h = (panel_rect.height() - 24.0).max(200.0);
        egui::Area::new(egui::Id::unique("omni_viewport_right_overlays"))
            .fixed_pos(pos2(x, panel_rect.top() + 12.0))
            .order(egui::Order::Foreground)
            .fade_in(false)
            .show(ctx, |ui| {
                ui.set_max_width(card_w);
                ui.set_max_height(max_h);
                if state.show_compile_popover {
                    draw_compile_popover(ui, state, session, actions);
                }
                if state.show_guardian_popover {
                    let is_empty_map =
                        session.map().blocks.is_empty() && session.map().entities.is_empty();
                    draw_guardian_popover(ui, state, report, is_empty_map, actions);
                }
                if state.show_agent_popover {
                    draw_agent_popover(ui, state, session, actions, s);
                }
            });
    }

    if let Some(hovered_path) = state.hovered_drop_path.as_deref() {
        draw_drop_zone_overlay(ctx, panel_rect, hovered_path, state.lang);
    }
}
