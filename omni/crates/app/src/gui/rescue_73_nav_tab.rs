//! Tab 3 (`.nav & Server`) for [`crate::gui::rescue_73_sheet`].
//! Zero modal popups, zero banned glyphs, 100% AccessKit labels.

use egui::{RichText, Ui};
use omni_session::BotSmokeLevel;

use crate::gui::chrome::UiAction;
use crate::gui::landscape_sheet::caption;
use crate::gui::release_sheet::{drag_u32_field, telemetry_pill};
use crate::gui::rescue_73_sheet::{short_dir_label, short_file_label};
use crate::gui::studio_73_state::{Rescue73State, UiAction73};
use crate::gui::tactics_sym_widgets::pill_box;
use crate::gui::theme;
use crate::gui::world_63b_sheet::action_btn;

pub(crate) fn draw_nav_server_tab(
    ui: &mut Ui,
    st: &mut Rescue73State,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    let busy = st.is_busy();

    caption(ui, t(".NAV MESH-PRÜFER", ".NAV MESH VERIFIER"));
    let nav_txt = short_file_label(
        st.nav_path.as_deref(),
        t("Keine .nav gewählt", "No .nav selected"),
    );
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let pw = (cw - 80.0).max(120.0);
        telemetry_pill(
            ui,
            pw,
            &nav_txt,
            theme::TEXT,
            theme::SURFACE_INPUT,
            theme::BORDER_INPUT,
        );
        if action_btn(ui, 74.0, ".nav...", !busy, false).clicked() {
            actions.push(UiAction::Action73(UiAction73::BrowseNavFile));
        }
    });
    if action_btn(
        ui,
        cw,
        t(".nav prüfen", "Verify .nav"),
        !busy && st.nav_path.is_some(),
        false,
    )
    .clicked()
    {
        actions.push(UiAction::Action73(UiAction73::VerifyNavMesh));
    }
    if let Some(ref rep) = st.nav_report {
        let ok = rep.all_mutually_reachable && rep.far_points.is_empty();
        let (bg, br, fg) = if ok {
            (
                theme::SUCCESS_BG,
                theme::SUCCESS_BORDER,
                theme::SUCCESS_TEXT,
            )
        } else {
            (theme::WARN_BG, theme::WARN_BORDER, theme::WARN_TEXT)
        };
        let verdict = if ok {
            t("Alle Spawns verbunden", "All spawns connected").to_owned()
        } else {
            format!(
                "{}: {} | {}: {}",
                t("Getrennt", "Disconnected"),
                rep.disconnected_pairs.len(),
                t("Fern", "Far"),
                rep.far_points.len()
            )
        };
        pill_box(ui, cw, bg, br, 4, |ui| {
            ui.label(
                RichText::new(format!(
                    "Areas: {} | Ladders: {} | {}: {}",
                    rep.area_count,
                    st.nav_ladder_count,
                    t("Komponenten", "Components"),
                    rep.component_count
                ))
                .size(10.0)
                .color(fg)
                .strong(),
            );
            ui.label(RichText::new(verdict).size(9.5).color(fg));
            for w in rep.warnings.iter().take(3) {
                ui.add(egui::Label::new(RichText::new(w).size(9.0).color(fg)).wrap());
            }
        });
    }

    ui.add_space(6.0);
    caption(
        ui,
        t(
            "ISOLIERTER SERVER & BOT-SMOKE",
            "ISOLATED SERVER & BOT SMOKE",
        ),
    );
    match st.server_install.as_ref() {
        Some(srv) => {
            let bin = short_file_label(Some(&srv.binary_path), "srcds");
            telemetry_pill(
                ui,
                cw,
                &format!("Server: {bin}"),
                theme::SUCCESS_TEXT,
                theme::SUCCESS_BG,
                theme::SUCCESS_BORDER,
            );
        }
        None => telemetry_pill(
            ui,
            cw,
            t(
                "Kein srcds erkannt (OMNI_SRCDS_DIR optional)",
                "No srcds detected (OMNI_SRCDS_DIR optional)",
            ),
            theme::WARN_TEXT,
            theme::WARN_BG,
            theme::WARN_BORDER,
        ),
    }

    let smoke_bsp = short_file_label(
        st.smoke_bsp_path.as_deref().or(st.bsp_path.as_deref()),
        t("Keine .bsp gewählt", "No .bsp selected"),
    );
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let pw = (cw - 80.0).max(120.0);
        telemetry_pill(
            ui,
            pw,
            &smoke_bsp,
            theme::TEXT,
            theme::SURFACE_INPUT,
            theme::BORDER_INPUT,
        );
        if action_btn(ui, 74.0, ".bsp...", !busy, false).clicked() {
            actions.push(UiAction::Action73(UiAction73::BrowseSmokeBsp));
        }
    });
    let dep_dir = short_dir_label(
        st.deploy_dir.as_deref(),
        t("Deploy-Ordner...", "Deploy folder..."),
    );
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let pw = (cw - 88.0).max(112.0);
        telemetry_pill(
            ui,
            pw,
            &dep_dir,
            theme::TEXT_MUTED,
            theme::SURFACE_INPUT,
            theme::BORDER_INPUT,
        );
        if action_btn(ui, 82.0, t("Ordner...", "Folder..."), !busy, false).clicked() {
            actions.push(UiAction::Action73(UiAction73::BrowseDeployDir));
        }
    });

    let half = ((cw - 10.0) * 0.5).max(110.0);
    let mut timeout_u32 = st.smoke_timeout_s.clamp(15, 60) as u32;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        drag_u32_field(ui, half, "Bots", &mut st.smoke_bot_quota, 2..=16);
        drag_u32_field(ui, half, "Timeout (s)", &mut timeout_u32, 15..=60);
    });
    st.smoke_timeout_s = u64::from(timeout_u32);

    let has_bsp = st.smoke_bsp_path.is_some() || st.bsp_path.is_some();
    let bw = ((cw - 6.0) * 0.5).floor().max(96.0);
    let rw = (cw - 6.0 - bw).max(96.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        if action_btn(
            ui,
            bw,
            t("Isoliert deployen", "Deploy Isolated"),
            !busy && has_bsp && st.deploy_dir.is_some(),
            false,
        )
        .clicked()
        {
            actions.push(UiAction::Action73(UiAction73::DeployIsolatedServer));
        }
        if action_btn(
            ui,
            rw,
            t("Bot-Smoke starten", "Run Bot Smoke"),
            !busy && has_bsp && st.server_install.is_some(),
            true,
        )
        .clicked()
        {
            actions.push(UiAction::Action73(UiAction73::RunBotSmoke));
        }
    });

    if let Some(ref rep) = st.last_smoke_report {
        let (bg, br, fg) = if rep.success && rep.level >= BotSmokeLevel::BotsActive {
            (
                theme::SUCCESS_BG,
                theme::SUCCESS_BORDER,
                theme::SUCCESS_TEXT,
            )
        } else if rep.success {
            (theme::WARN_BG, theme::WARN_BORDER, theme::WARN_TEXT)
        } else {
            (theme::ERROR_BG, theme::ERROR_BORDER, theme::ERROR_TEXT)
        };
        let lvl = match (rep.level, de) {
            (BotSmokeLevel::BotsActive, true) => "Bots laufen aktiv",
            (BotSmokeLevel::BotsActive, false) => "Bots active",
            (BotSmokeLevel::MapLoaded, true) => "Karte geladen",
            (BotSmokeLevel::MapLoaded, false) => "Map loaded",
            (_, true) => "Fehlgeschlagen",
            (_, false) => "Failed",
        };
        let prefix = t("Ergebnis", "Result");
        pill_box(ui, cw, bg, br, 4, |ui| {
            ui.label(
                RichText::new(format!("{prefix}: {lvl} ({})", rep.map_name))
                    .size(10.0)
                    .color(fg)
                    .strong(),
            );
            for err in rep.fatal_errors.iter().take(2) {
                ui.add(
                    egui::Label::new(
                        RichText::new(format!("{}: {}", err.code, err.message))
                            .size(9.0)
                            .color(fg),
                    )
                    .wrap(),
                );
            }
        });
    }
}
