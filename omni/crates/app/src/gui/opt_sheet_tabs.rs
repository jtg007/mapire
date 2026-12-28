//! `VIS & Hints` tab body and shared integer drag widgets for [`crate::gui::opt_sheet`].

use egui::{Align, DragValue, Layout, RichText, Ui};
use omni_session::{MapOptimizationAudit, Session, VisBuildMode, evaluate_vis_plane_benefit};

use crate::gui::chrome::UiAction;
use crate::gui::landscape_sheet::caption;
use crate::gui::release_sheet::{drag_f64_field, telemetry_pill};
use crate::gui::studio_opt_state::{OptDrawMode, StudioOptState, UiActionOpt};
use crate::gui::tactics_sym_widgets::{checkbox, chip_row};
use crate::gui::theme;
use crate::gui::world_63b_sheet::action_btn;

#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_vis_hints_tab(
    ui: &mut Ui,
    st: &mut StudioOptState,
    audit: &MapOptimizationAudit,
    session: &Session,
    show_tool_brushes: bool,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    caption(ui, t("VIS-MODUS & VORSCHAU", "VIS MODE & PREVIEW"));
    let modes = [
        (VisBuildMode::Auto, "Auto"),
        (VisBuildMode::Hybrid, t("Kombi", "Hybrid")),
        (VisBuildMode::ManualOnly, t("Manuell", "Manual")),
    ];
    let _ = chip_row(
        ui,
        cw,
        24.0,
        &modes,
        &mut st.vis_cfg.mode,
        Some(theme::ACCENT),
    );

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 12.0;
        let mut tools_vis = show_tool_brushes;
        if checkbox(
            ui,
            &mut tools_vis,
            t("Tool-Brushes zeigen", "Show Tool Brushes"),
        ) {
            actions.push(UiAction::ActionOpt(UiActionOpt::ToggleShowToolBrushes));
        }
        let mut xray = st.show_vis_xray;
        if checkbox(ui, &mut xray, "Live VIS X-Ray") {
            actions.push(UiAction::ActionOpt(UiActionOpt::ToggleVisXray));
        }
    });
    if st.show_vis_xray
        && let Some(xr) = &st.cached_xray
    {
        let msg = format!(
            "X-Ray: {:.1}% {} ({} {}, {} {})",
            xr.hidden_pct,
            t("verdeckt", "hidden"),
            xr.cells.len(),
            t("Zellen", "cells"),
            xr.leak_rays.len(),
            t("Lecks", "leaks"),
        );
        telemetry_pill(
            ui,
            cw,
            &msg,
            theme::SUCCESS_TEXT,
            theme::SUCCESS_BG,
            theme::SUCCESS_BORDER,
        );
    }

    ui.add_space(4.0);
    caption(
        ui,
        t(
            "HORIZONTALE SKY-HINT-EBENE (-Z TOOLSHINT)",
            "HORIZONTAL SKY HINT PLANE (-Z TOOLSHINT)",
        ),
    );
    checkbox(
        ui,
        &mut st.use_custom_plane_z,
        t("Eigene Z-Höhe nutzen", "Use Custom Z Height"),
    );
    if st.use_custom_plane_z {
        drag_f64_field(
            ui,
            cw,
            t("Hint-Ebenen-Z (HU)", "Hint Plane Z (HU)"),
            &mut st.custom_plane_z,
            -4096.0..=8192.0,
            16.0,
        );
    }
    let live_eval = if st.use_custom_plane_z {
        let key = (
            session.revision(),
            (st.custom_plane_z * 16.0).round() as i64,
        );
        if st.cached_plane_eval_key != Some(key) {
            st.cached_plane_eval =
                evaluate_vis_plane_benefit(session.map(), Some(st.custom_plane_z));
            st.cached_plane_eval_key = Some(key);
        }
        st.cached_plane_eval
    } else {
        audit
            .optimal_plane_z
            .map(|z| (z, audit.hidden_valley_pairs_pct))
    };
    let plane_txt = match live_eval {
        Some((z, pct)) => format!(
            "{}: {:.1}% @ Z={:.0} HU ({}: {}, {}: {})",
            t("Verdeckte Tal-Paare", "Hidden valley pairs"),
            pct,
            z,
            t("Auto-Kerne", "Auto cores"),
            audit.auto_core_count,
            t("Manuell", "Manual"),
            audit.manual_core_count,
        ),
        None => t(
            "Kein spielbares Terrain für Sky-Hint erkannt",
            "No playable terrain detected for sky hint",
        )
        .to_owned(),
    };
    telemetry_pill(
        ui,
        cw,
        &plane_txt,
        theme::TEXT,
        theme::SURFACE_INPUT,
        theme::BORDER_INPUT,
    );

    if st.vis_cfg.mode != VisBuildMode::ManualOnly {
        ui.add_space(4.0);
        caption(ui, t("AUTOMATISCHER VIS-PASS", "AUTOMATIC VIS PASS"));
        for (flag, dl, el) in [
            (
                &mut st.vis_cfg.include_mountain_cores,
                "Hügel-Kerne (toolsnodraw)",
                "Hill Cores (toolsnodraw)",
            ),
            (
                &mut st.vis_cfg.include_sky_hint_plane,
                "Horizontale Sky-Hint/Skip-Ebene",
                "Horizontal Sky Hint/Skip Plane",
            ),
            (
                &mut st.vis_cfg.include_sector_visclusters,
                "Sektor-Viscluster (1024-HU Raster)",
                "Sector Visclusters (1024-HU Grid)",
            ),
            (
                &mut st.vis_cfg.include_auto_choke_hints,
                "Auto-Tal-Vorhänge (vertikales Hint)",
                "Auto Valley Curtains (Vertical Hint)",
            ),
        ] {
            checkbox(ui, flag, t(dl, el));
        }
        let half = ((cw - 10.0) * 0.5).max(120.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            drag_f64_field(
                ui,
                half,
                t("Deckschicht HU", "Cover HU"),
                &mut st.vis_cfg.cover_hu,
                16.0..=128.0,
                8.0,
            );
            drag_usize(
                ui,
                half,
                t("Max Vorhänge", "Max Curtains"),
                &mut st.vis_cfg.max_auto_choke_hints,
                0..=24,
            );
        });
        let bw = ((cw - 6.0) * 0.62).floor().max(130.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            if action_btn(ui, bw, t("VIS-Pass anwenden", "Apply VIS Pass"), true, true).clicked() {
                actions.push(UiAction::ActionOpt(UiActionOpt::ApplyVisPass));
            }
            let rw = (cw - 6.0 - bw).max(90.0);
            if action_btn(ui, rw, t("VIS leeren", "Clear VIS"), true, false).clicked() {
                actions.push(UiAction::ActionOpt(UiActionOpt::ClearVisHelpers {
                    include_manual: false,
                }));
            }
        });
    }

    ui.add_space(4.0);
    caption(
        ui,
        t(
            "MANUELLE VIS-WERKZEUGE (2D/3D VIEWPORT)",
            "MANUAL VIS TOOLS (2D/3D VIEWPORT)",
        ),
    );
    let bw = ((cw - 6.0) * 0.5).floor().max(115.0);
    let rw = (cw - 6.0 - bw).max(bw);
    let poly_on = st.draw_mode == Some(OptDrawMode::HillCorePolygon);
    let choke_on = st.draw_mode == Some(OptDrawMode::ValleyChokeCurtain);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let p_lbl = if poly_on {
            t("Polygon aktiv...", "Polygon Active...")
        } else {
            t("Hügel-Polygon zeichnen", "Draw Hill Polygon")
        };
        if action_btn(ui, bw, p_lbl, true, poly_on).clicked() {
            actions.push(UiAction::ActionOpt(UiActionOpt::StartDrawMode(
                OptDrawMode::HillCorePolygon,
            )));
        }
        let c_lbl = if choke_on {
            t("Vorhang aktiv...", "Curtain Active...")
        } else {
            t("Tal-Vorhang (2 Klicks)", "Valley Curtain (2-Click)")
        };
        if action_btn(ui, rw, c_lbl, true, choke_on).clicked() {
            actions.push(UiAction::ActionOpt(UiActionOpt::StartDrawMode(
                OptDrawMode::ValleyChokeCurtain,
            )));
        }
    });
    if st.draw_mode.is_some() {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            if poly_on {
                let can_commit = st.draft_points_xy.len() >= 3;
                if action_btn(
                    ui,
                    bw,
                    t("Polygon abschließen", "Finish Polygon"),
                    can_commit,
                    can_commit,
                )
                .clicked()
                {
                    actions.push(UiAction::ActionOpt(UiActionOpt::CommitHillPolygon));
                }
            }
            let cw_cancel = if poly_on { rw } else { cw };
            if action_btn(
                ui,
                cw_cancel,
                t("Zeichnen abbrechen", "Cancel Draw"),
                true,
                false,
            )
            .clicked()
            {
                actions.push(UiAction::ActionOpt(UiActionOpt::CancelDrawMode));
            }
        });
    }
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        if action_btn(
            ui,
            bw,
            t("Auswahl unter Terrain", "Snap Sel Below Terrain"),
            true,
            false,
        )
        .clicked()
        {
            actions.push(UiAction::ActionOpt(UiActionOpt::SnapSelectedHillCores {
                unify_and_cap: false,
            }));
        }
        if action_btn(
            ui,
            rw,
            t("Alle angleichen + Hint", "Unify All + Sky Hint"),
            true,
            false,
        )
        .clicked()
        {
            actions.push(UiAction::ActionOpt(UiActionOpt::SnapAllHillCores {
                unify_and_cap: true,
            }));
        }
    });

    if !audit.poking_core_ids.is_empty() {
        let warn = format!(
            "{}: {} {}",
            t("Durchstoß erkannt", "Puncture detected"),
            audit.poking_core_ids.len(),
            t("Hügel-Kerne ragen heraus!", "hill core(s) poke out!"),
        );
        telemetry_pill(
            ui,
            cw,
            &warn,
            theme::ERROR_TEXT,
            theme::ERROR_BG,
            theme::ERROR_BORDER,
        );
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            if action_btn(ui, bw, t("Kerne wählen", "Select Poking"), true, false).clicked() {
                actions.push(UiAction::ActionOpt(UiActionOpt::SelectIdsAndFocus(
                    audit.poking_core_ids.clone(),
                )));
            }
            if action_btn(ui, rw, t("Sofort absenken", "Snap Safe Now"), true, true).clicked() {
                actions.push(UiAction::ActionOpt(UiActionOpt::SnapAllHillCores {
                    unify_and_cap: true,
                }));
            }
        });
    }
}

pub(crate) fn drag_usize(
    ui: &mut Ui,
    w: f32,
    lbl: &str,
    v: &mut usize,
    r: std::ops::RangeInclusive<usize>,
) {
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

pub(crate) fn drag_u32(
    ui: &mut Ui,
    w: f32,
    lbl: &str,
    v: &mut u32,
    r: std::ops::RangeInclusive<u32>,
) {
    ui.horizontal(|ui| {
        ui.set_width(w);
        let l = ui.label(RichText::new(lbl).size(10.0).color(theme::TEXT_MUTED));
        let l = crate::gui::help_tips::with_help_tip(l, ui, lbl);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let resp = ui
                .add(DragValue::new(v).range(r).speed(16.0))
                .labelled_by(l.id);
            let _ = crate::gui::help_tips::with_help_tip(resp, ui, lbl);
        });
    });
}
