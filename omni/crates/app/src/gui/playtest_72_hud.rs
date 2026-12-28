//! Paket 7.2 Realtime-3D optics & Playtest dock card (`Welt` tab) and non-modal floating
//! top-center Playtest HUD (`egui::Area` with `egui::Frame::popup`, zero modal popups).

use egui::{
    Align2, Color32, CornerRadius, FontId, Frame, Margin, Rect, RichText, Role, Sense, Stroke,
    StrokeKind, Ui, WidgetInfo, pos2, vec2,
};
use omni_session::{PlaytestMode, TractionState};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::state::EditorUiState;
use crate::gui::studio_72_state::{PlaytestUiSummary, RealtimeOpticsState, UiAction72};
use crate::gui::studio_controls::truncate_to_width;
use crate::gui::theme;

/// Sun shadows, live lights and the 3D skybox of the preview, for the display menu.
pub(crate) fn draw_optics_toggles(
    ui: &mut Ui,
    optics: RealtimeOpticsState,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d: &'static str, e: &'static str| if de { d } else { e };
    for (on, label, action) in [
        (
            optics.sun_shadows,
            t("Sonnenschatten", "Sun Shadows"),
            UiAction72::ToggleSunShadows,
        ),
        (
            optics.live_lights,
            t("Live-Lichter", "Live Lights"),
            UiAction72::ToggleLiveLights,
        ),
        (
            optics.skybox_3d_preview,
            "3D-Skybox",
            UiAction72::ToggleSkybox3dPreview,
        ),
    ] {
        let mut value = on;
        let resp = ui.checkbox(&mut value, label);
        if crate::gui::help_tips::with_help_tip(resp, ui, label).changed() {
            actions.push(UiAction::Action72(action));
        }
    }
}

/// The three ways to try the map inside the editor.
pub(crate) fn draw_playtest_start_buttons(ui: &mut Ui, de: bool, actions: &mut Vec<UiAction>) {
    let t = |d: &'static str, e: &'static str| if de { d } else { e };
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
        for (label, tint, mode) in [
            (
                t("F5 Infanterie", "F5 Infantry"),
                theme::ACCENT,
                PlaytestMode::Infantry,
            ),
            (
                t("Shift+F5 Fahrzeug", "Shift+F5 Vehicle"),
                theme::WARN,
                PlaytestMode::Vehicle,
            ),
            ("F6 Commander", theme::SUCCESS, PlaytestMode::Commander),
        ] {
            if hud_action_btn(ui, label, false, tint).clicked() {
                actions.push(UiAction::Action72(UiAction72::EnterPlaytest(mode)));
            }
        }
    });
}

/// Draws the non-modal floating top-center Playtest HUD ONLY when `playtest_72.summary.active`.
pub(crate) fn draw_playtest_hud(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &EditorUiState,
    actions: &mut Vec<UiAction>,
) {
    let summary = &state.studio_42b.playtest_72.summary;
    if !summary.active || panel_rect.width() < 260.0 || panel_rect.height() < 160.0 {
        return;
    }
    let de = state.lang == Lang::De;
    let max_w = (panel_rect.width() - 24.0).clamp(240.0, 720.0);
    let center_x = panel_rect.center().x;
    let top_y = (panel_rect.top() + 52.0).min((panel_rect.bottom() - 120.0).max(panel_rect.top()));
    let mut style = (*ctx.global_style()).clone();
    style.visuals.window_fill = theme::SURFACE_CARD;
    style.visuals.window_stroke = Stroke::new(1.0, theme::BORDER_STRONG);

    egui::Area::new(egui::Id::unique("omni_playtest_72_hud"))
        .pivot(Align2::CENTER_TOP)
        .fixed_pos(pos2(center_x, top_y))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_max_width(max_w);
            Frame::popup(&style)
                .fill(theme::SURFACE_CARD)
                .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
                .corner_radius(theme::RADIUS_MD)
                .inner_margin(Margin::symmetric(8, 6))
                .show(ui, |ui| {
                    ui.set_max_width((max_w - 18.0).max(200.0));
                    ui.spacing_mut().item_spacing = vec2(5.0, 4.0);

                    draw_mode_strip(ui, summary.mode, de, actions);
                    match summary.mode {
                        PlaytestMode::Infantry => draw_infantry_row(ui, summary, de, actions),
                        PlaytestMode::Vehicle => draw_vehicle_row(ui, summary, de, actions),
                        PlaytestMode::Commander => draw_commander_row(ui, summary, de, actions),
                    }
                    if !summary.recent_io_log.is_empty() {
                        draw_io_trace_strip(ui, &summary.recent_io_log);
                    }
                });
        });
}

fn draw_mode_strip(ui: &mut Ui, mode: PlaytestMode, de: bool, actions: &mut Vec<UiAction>) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        let inf = if de { "F5 Infanterie" } else { "F5 Infantry" };
        let veh = if de {
            "Shift+F5 Fahrzeug"
        } else {
            "Shift+F5 Vehicle"
        };
        let exit = if de { "Esc Beenden" } else { "Esc Exit" };

        if hud_action_btn(ui, inf, mode == PlaytestMode::Infantry, theme::ACCENT).clicked() {
            actions.push(UiAction::Action72(UiAction72::EnterPlaytest(
                PlaytestMode::Infantry,
            )));
        }
        if hud_action_btn(ui, veh, mode == PlaytestMode::Vehicle, theme::WARN).clicked() {
            actions.push(UiAction::Action72(UiAction72::EnterPlaytest(
                PlaytestMode::Vehicle,
            )));
        }
        if hud_action_btn(
            ui,
            "F6 Commander",
            mode == PlaytestMode::Commander,
            theme::SUCCESS,
        )
        .clicked()
        {
            actions.push(UiAction::Action72(UiAction72::EnterPlaytest(
                PlaytestMode::Commander,
            )));
        }
        if hud_action_btn(ui, exit, false, theme::ERROR).clicked() {
            actions.push(UiAction::Action72(UiAction72::ExitPlaytest));
        }
    });
}

fn draw_infantry_row(ui: &mut Ui, sum: &PlaytestUiSummary, de: bool, actions: &mut Vec<UiAction>) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(6.0, 3.0);
        metric_chip(
            ui,
            &format!("{:.0} HU/s", sum.speed_hu_s.abs()),
            theme::TEXT_TITLE,
        );
        metric_chip(
            ui,
            &format!("{:.1}°", sum.slope_deg),
            if sum.slope_deg > 45.0 {
                theme::ERROR
            } else {
                theme::TEXT_MUTED
            },
        );
        let (stance, stance_col) = if sum.submerged {
            (if de { "Schwimmt" } else { "Swim" }, theme::ACCENT)
        } else if sum.crouching {
            (if de { "Ducken" } else { "Crouch" }, theme::WARN)
        } else if sum.grounded {
            (if de { "Boden" } else { "Ground" }, theme::SUCCESS)
        } else {
            (if de { "Luft" } else { "Air" }, theme::WARN)
        };
        status_badge(ui, stance, stance_col);
        if sum.open_door_count > 0 {
            let lbl = if de {
                format!("{} Tür(en) offen", sum.open_door_count)
            } else {
                format!("{} door(s) open", sum.open_door_count)
            };
            status_badge(ui, &lbl, theme::WARN);
        }
        let interact_lbl = if de {
            "[E] Interagieren"
        } else {
            "[E] Interact"
        };
        if hud_action_btn(ui, interact_lbl, sum.interact_hint.is_some(), theme::ACCENT).clicked() {
            actions.push(UiAction::Action72(UiAction72::PlaytestInteractFront));
        }
        if let Some(target) = &sum.interact_hint {
            let short = truncate_to_width(ui.painter(), target, &FontId::monospace(10.5), 180.0);
            ui.label(
                RichText::new(short)
                    .size(10.5)
                    .color(theme::ACCENT)
                    .strong(),
            );
        }
    });
}

fn draw_vehicle_row(ui: &mut Ui, sum: &PlaytestUiSummary, de: bool, actions: &mut Vec<UiAction>) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(5.0, 3.0);
        let prev_a11y = if de {
            "Vorheriges Fahrzeug"
        } else {
            "Previous vehicle"
        };
        let next_a11y = if de {
            "Nächstes Fahrzeug"
        } else {
            "Next vehicle"
        };
        if step_arrow_btn(ui, "<", prev_a11y).clicked() {
            actions.push(UiAction::Action72(UiAction72::CycleVehicle(-1)));
        }
        ui.label(
            RichText::new(&sum.vehicle_label)
                .size(11.0)
                .color(theme::TEXT_TITLE)
                .strong(),
        );
        if step_arrow_btn(ui, ">", next_a11y).clicked() {
            actions.push(UiAction::Action72(UiAction72::CycleVehicle(1)));
        }

        metric_chip(
            ui,
            &format!("{:.1} mph", sum.speed_mph.abs()),
            theme::TEXT_TITLE,
        );
        let clean_deg = |v: f64| if v.abs() < 0.5 { 0.0 } else { v };
        metric_chip(
            ui,
            &format!(
                "P{:.0}° R{:.0}° S{:.0}°",
                clean_deg(sum.hull_pitch_deg),
                clean_deg(sum.hull_roll_deg),
                clean_deg(sum.slope_deg)
            ),
            theme::TEXT_MUTED,
        );
        metric_chip(
            ui,
            &format!(
                "{} {:.0} HU",
                if de { "Boden" } else { "Belly" },
                sum.belly_clearance_hu
            ),
            if sum.belly_clearance_hu < 0.0 {
                theme::ERROR
            } else {
                theme::TEXT_MUTED
            },
        );
        metric_chip(
            ui,
            &format!(
                "{} {:.0} HU",
                if de { "Wasser" } else { "Water" },
                sum.water_depth_hu
            ),
            if sum.water_depth_hu > 48.0 {
                theme::ERROR
            } else {
                theme::TEXT_MUTED
            },
        );

        let (tr_label, tr_tip, tr_col) = traction_badge_style(sum.traction, de);
        let badge_text = match &sum.blocked_by {
            Some(blk) if !blk.is_empty() => format!("{tr_label}: {blk}"),
            _ => tr_label.to_owned(),
        };
        status_badge_tip(ui, &badge_text, tr_col, Some(tr_tip));
    });
}

fn draw_commander_row(ui: &mut Ui, sum: &PlaytestUiSummary, de: bool, actions: &mut Vec<UiAction>) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(5.0, 3.0);
        let fac_lbl = if sum.commander_faction_be { "BE" } else { "NF" };
        let fac_col = if sum.commander_faction_be {
            theme::ACCENT
        } else {
            theme::WARN
        };
        if hud_action_btn(ui, fac_lbl, true, fac_col).clicked() {
            actions.push(UiAction::Action72(UiAction72::ToggleCommanderFaction));
        }
        let prev_a11y = if de {
            "Vorheriges Gebäude"
        } else {
            "Previous building"
        };
        let next_a11y = if de {
            "Nächstes Gebäude"
        } else {
            "Next building"
        };
        if step_arrow_btn(ui, "<", prev_a11y).clicked() {
            actions.push(UiAction::Action72(UiAction72::CycleCommanderBuilding(-1)));
        }
        ui.label(
            RichText::new(&sum.commander_building_label)
                .size(11.0)
                .color(theme::TEXT_TITLE)
                .strong(),
        );
        if step_arrow_btn(ui, ">", next_a11y).clicked() {
            actions.push(UiAction::Action72(UiAction72::CycleCommanderBuilding(1)));
        }
        if hud_action_btn(ui, "[R] +45°", false, theme::ACCENT).clicked() {
            actions.push(UiAction::Action72(UiAction72::RotateCommanderBuilding(
                45.0,
            )));
        }
        metric_chip(
            ui,
            &format!("{:.0}°", sum.commander_build_yaw),
            theme::TEXT_MUTED,
        );
        match &sum.commander_cursor {
            Some(ev) if ev.valid => {
                status_badge(
                    ui,
                    if de { "Bauplatz OK" } else { "Build OK" },
                    theme::SUCCESS,
                );
            }
            Some(ev) => {
                let reason = if de { &ev.reason_de } else { &ev.reason_en };
                let text = if reason.is_empty() {
                    format!("{:?}", ev.reason)
                } else {
                    reason.clone()
                };
                status_badge(ui, &text, theme::ERROR);
            }
            None => {
                status_badge(
                    ui,
                    if de {
                        "Maus über Karte"
                    } else {
                        "Aim cursor at map"
                    },
                    theme::TEXT_MUTED,
                );
            }
        }
    });
}

fn draw_io_trace_strip(ui: &mut Ui, log: &[String]) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(5.0, 2.0);
        ui.label(
            RichText::new("I/O:")
                .size(10.0)
                .color(theme::ACCENT)
                .strong(),
        );
        for entry in log.iter().rev().take(2).rev() {
            let short = truncate_to_width(ui.painter(), entry, &FontId::monospace(10.0), 320.0);
            ui.label(RichText::new(short).size(10.0).color(theme::TEXT_MUTED));
        }
    });
}

fn traction_badge_style(state: TractionState, de: bool) -> (&'static str, &'static str, Color32) {
    let p = |d: &'static str, e: &'static str| if de { d } else { e };
    match state {
        TractionState::Ok => (
            "OK",
            p(
                "Freie Fahrt mit guter Bodenhaftung.",
                "Clear driving with solid traction.",
            ),
            theme::SUCCESS,
        ),
        TractionState::Slow => (
            p("Langsam", "Slow"),
            p(
                "Steiler Anstieg bremst das Fahrzeug ab.",
                "Steep grade is slowing the vehicle down.",
            ),
            theme::WARN,
        ),
        TractionState::Swimming => (
            p("Schwimmt", "Amphibious"),
            p(
                "Amphibien-Fahrzeug schwimmt auf dem Wasser.",
                "Amphibious vehicle is floating on water.",
            ),
            theme::ACCENT,
        ),
        TractionState::Airborne => (
            p("In der Luft", "Airborne"),
            p(
                "Räder haben gerade keinen Bodenkontakt.",
                "Wheels are currently airborne.",
            ),
            theme::WARN,
        ),
        TractionState::Stall => (
            p("Zu steil", "Too Steep"),
            p(
                "Hang ist für dieses Fahrzeug zu steil — mit dem Gelände-Pinsel (T -> Glätten/Rampe) abflachen.",
                "Slope is too steep to climb — soften it with the Terrain Brush (T -> Smooth/Ramp).",
            ),
            theme::ERROR,
        ),
        TractionState::Blocked => (
            p("Blockiert", "Blocked"),
            p(
                "Durchfahrt zu eng oder Hindernis im Weg.",
                "Passage is too narrow or blocked by an obstacle.",
            ),
            theme::ERROR,
        ),
        TractionState::Flooded => (
            p("Abgesoffen", "Flooded"),
            p(
                "Wasser tiefer als ~64 HU — für eine Panzer-Furt Boden auf <= 48 HU Wassertiefe anheben!",
                "Water deeper than ~64 HU — raise riverbed to <= 48 HU depth for a safe tank ford!",
            ),
            theme::ERROR,
        ),
        TractionState::HighCentered => (
            p("Aufgesessen", "High-Centered"),
            p(
                "Fahrzeugboden setzt auf einer scharfen Kuppe auf — Kuppe mit Glätten-Pinsel abrunden!",
                "Vehicle belly is scraping on a sharp crest — round off the ridge with the Smooth brush!",
            ),
            theme::ERROR,
        ),
        TractionState::NoseDig => (
            p("Front stößt an", "Nose Dig"),
            p(
                "Knick am Fuß der Rampe zu scharf — Übergang am Rampenfuß weicher glätten.",
                "Slope transition at the base of the ramp is too abrupt — smooth the bottom transition.",
            ),
            theme::ERROR,
        ),
        TractionState::SideSlip => (
            p("Rutscht seitlich", "Side-Slip"),
            p(
                "Starke Querneigung — Fahrbahn mit dem Straßen-Werkzeug querneigungsfrei ebnen.",
                "Heavy cross-slope tilt — use the Road tool to grade a level roadbed.",
            ),
            theme::ERROR,
        ),
        TractionState::Tipping => (
            p("Kippgefahr", "Tipping"),
            p(
                "Fahrzeug droht seitlich umzukippen — Hang entschärfen.",
                "Vehicle is close to rolling over — reduce side slope.",
            ),
            theme::ERROR,
        ),
    }
}

fn hud_action_btn(ui: &mut Ui, label: &str, active: bool, tint: Color32) -> egui::Response {
    let font = FontId::proportional(10.5);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font.clone(), theme::TEXT);
    let (rect, resp) = ui.allocate_exact_size(vec2(galley.size().x + 12.0, 21.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let bg = if active {
            Color32::from_rgba_unmultiplied(tint.r(), tint.g(), tint.b(), 0x34)
        } else if resp.hovered() {
            theme::SURFACE_HOVER
        } else {
            theme::BG
        };
        let border = if active || resp.hovered() {
            tint
        } else {
            theme::BORDER_STRONG
        };
        let fg = if active || resp.hovered() {
            theme::TEXT_TITLE
        } else {
            theme::TEXT
        };
        p.rect(
            rect,
            CornerRadius::same(4),
            bg,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        p.text(rect.center(), Align2::CENTER_CENTER, label, font, fg);
    }
    crate::gui::help_tips::with_help_tip(resp, ui, label)
}

fn step_arrow_btn(ui: &mut Ui, glyph: &str, a11y_label: &str) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(20.0, 20.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, a11y_label));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let bg = if resp.hovered() {
            theme::SURFACE_HOVER
        } else {
            theme::BG
        };
        p.rect(
            rect,
            CornerRadius::same(4),
            bg,
            Stroke::new(1.0, theme::BORDER_STRONG),
            StrokeKind::Inside,
        );
        p.text(
            rect.center(),
            Align2::CENTER_CENTER,
            glyph,
            FontId::monospace(11.0),
            theme::TEXT_TITLE,
        );
    }
    resp.on_hover_text(a11y_label)
}

fn metric_chip(ui: &mut Ui, text: &str, fg: Color32) {
    ui.label(RichText::new(text).size(10.5).color(fg).monospace());
}

fn status_badge(ui: &mut Ui, text: &str, tint: Color32) {
    status_badge_tip(ui, text, tint, None);
}

fn status_badge_tip(ui: &mut Ui, text: &str, tint: Color32, tip: Option<&str>) {
    let bg = Color32::from_rgba_unmultiplied(tint.r(), tint.g(), tint.b(), 0x28);
    let border = Color32::from_rgba_unmultiplied(tint.r(), tint.g(), tint.b(), 0x90);
    let r = Frame::NONE
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(5, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(10.0).color(tint).strong());
        });
    if let Some(t) = tip {
        r.response.on_hover_text(t);
    }
}
