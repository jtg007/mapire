//! Non-modal 3-tab floating sheet (`Symmetrie`, `Ökonomie`, `Taktik & Seeds`) for `Paket 6.2`.
//! Zero modal popups, zero banned glyphs, 100% AccessKit labels, fits cleanly inside `1280x720`.

use egui::{Align, Frame, Layout, Margin, Rect, RichText, Stroke, Ui, pos2, vec2};
use omni_session::{
    ArtilleryWeaponId, EconomyReport, RushTimingAnalysis, RushUnitClass, SeedSweepReport, Session,
    SightlineAnalysis, SymmetryMode, SymmetryReport, SymmetrySourceSide, WalkabilityAnalysis,
};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::landscape_sheet::{caption, mini_btn};
use crate::gui::state::EditorUiState;
use crate::gui::studio_62_state::{Studio62State, Studio62Tab, UiAction62};
use crate::gui::tactics_sym_widgets::{
    checkbox, chip_row, cta_button, fmt_mmss, pill_box, status_palette, status_pill, table_row,
};
use crate::gui::theme;

const SHEET_POS: (f32, f32) = (276.0, 54.0);
const SHEET_MAX: (f32, f32) = (432.0, 612.0);

/// Draws the non-modal floating "Fairness prüfen" sheet when open.
pub fn draw_tactics_sym_sheet(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &mut EditorUiState,
    _session: &Session,
    actions: &mut Vec<UiAction>,
) {
    if !state.studio_42b.tactics_62.open {
        return;
    }
    if !state.show_search && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        state.studio_42b.tactics_62.open = false;
        actions.push(UiAction::Action62(UiAction62::OverlayChanged));
        return;
    }
    let de = state.lang == Lang::De;
    let max_w = SHEET_MAX.0.min((panel_rect.width() - 24.0).max(280.0));
    let max_h = SHEET_MAX.1.min((panel_rect.height() - 118.0).max(220.0));
    let ax = SHEET_POS.0.clamp(
        panel_rect.left() + 12.0,
        (panel_rect.right() - max_w - 12.0).max(panel_rect.left() + 12.0),
    );
    let ay = panel_rect.top() + 46.0;
    egui::Area::new(egui::Id::unique("omni_tactics_sym_sheet"))
        .fixed_pos(pos2(ax, ay))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_max_width(max_w);
            ui.set_max_height(max_h);
            draw_sheet_body(
                ui,
                &mut state.studio_42b.tactics_62,
                max_w - 24.0,
                max_h,
                de,
                actions,
            );
        });
}

fn draw_sheet_body(
    ui: &mut Ui,
    st: &mut Studio62State,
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
            ui.spacing_mut().item_spacing.y = 3.5;
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(t("Fairness prüfen", "Check Fairness"))
                        .size(13.0)
                        .color(theme::TEXT_TITLE)
                        .strong(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if mini_btn(ui, "X", t("Schließen", "Close"), vec2(24.0, 22.0)).clicked() {
                        st.open = false;
                        actions.push(UiAction::Action62(UiAction62::OverlayChanged));
                    }
                });
            });
            let tabs = [
                (Studio62Tab::Symmetry, t("Symmetrie", "Symmetry")),
                (Studio62Tab::Economy, t("Ökonomie", "Economy")),
                (Studio62Tab::Tactics, t("Taktik & Seeds", "Tactics & Seeds")),
            ];
            if chip_row(ui, cw, 26.0, &tabs, &mut st.tab, Some(theme::ACCENT)) {
                actions.push(UiAction::Action62(UiAction62::OverlayChanged));
            }
            ui.add_space(2.0);
            match st.tab {
                Studio62Tab::Symmetry => draw_symmetry_tab(ui, st, cw, de, actions),
                Studio62Tab::Economy => draw_economy_tab(ui, st.cached_econ.as_ref(), cw, de),
                Studio62Tab::Tactics => {
                    egui::ScrollArea::vertical()
                        .id_salt("omni_62_tactics_scroll")
                        .auto_shrink([false, true])
                        .max_height((max_h - 86.0).max(160.0))
                        .show(ui, |ui| {
                            ui.set_width((cw - 6.0).max(160.0));
                            ui.spacing_mut().item_spacing.y = 2.0;
                            draw_tactics_tab(ui, st, (cw - 6.0).max(160.0), de, actions);
                        });
                }
            }
        });
}

fn draw_symmetry_tab(
    ui: &mut Ui,
    st: &mut Studio62State,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    let ac = Some(theme::ACCENT);
    let mut dirty = false;

    caption(ui, t("SYMMETRIE-MODUS", "SYMMETRY MODE"));
    let modes = [
        (SymmetryMode::Point180, "180 deg"),
        (SymmetryMode::MirrorX, t("Spiegel X", "Mirror X")),
        (SymmetryMode::MirrorY, t("Spiegel Y", "Mirror Y")),
        (SymmetryMode::QuadXY, "Quad"),
    ];
    dirty |= chip_row(ui, cw, 25.0, &modes, &mut st.sym_mode, ac);

    caption(ui, t("QUELL-SEITE", "SOURCE SIDE"));
    let sources = [
        (SymmetrySourceSide::Auto, "Auto"),
        (SymmetrySourceSide::NegX, "-X"),
        (SymmetrySourceSide::PosX, "+X"),
        (SymmetrySourceSide::NegY, "-Y"),
        (SymmetrySourceSide::PosY, "+Y"),
    ];
    chip_row(ui, cw, 24.0, &sources, &mut st.sym_source, ac);

    checkbox(
        ui,
        &mut st.sym_swap_faction,
        t("BE <-> NF tauschen", "Swap BE <-> NF"),
    );
    checkbox(
        ui,
        &mut st.sym_repair_existing,
        t("Fix Sym (Ziel bereinigen)", "Fix Sym (repair target)"),
    );
    dirty |= checkbox(
        ui,
        &mut st.show_sym_axis,
        t("Symmetrie-Achse im 3D-Bild", "Symmetry axis in 3D view"),
    );

    ui.add_space(2.0);
    caption(ui, t("SYMMETRIE-PRÜFUNG", "SYMMETRY AUDIT"));
    draw_symmetry_badge(ui, st.cached_sym.as_ref(), cw, de);

    ui.add_space(4.0);
    let apply_lbl = t("Symmetrie anwenden / Fix Sym", "Apply Symmetry / Fix Sym");
    if cta_button(ui, cw, apply_lbl, true).clicked() {
        actions.push(UiAction::Action62(UiAction62::ApplySymmetry));
    }
    let swap_lbl = t("Auswahl BE <-> NF", "Swap Selection BE <-> NF");
    if cta_button(ui, cw, swap_lbl, false).clicked() {
        actions.push(UiAction::Action62(UiAction62::SwapSelectionBeNf));
    }
    if dirty {
        actions.push(UiAction::Action62(UiAction62::OverlayChanged));
    }
}

fn draw_symmetry_badge(ui: &mut Ui, report: Option<&SymmetryReport>, cw: f32, de: bool) {
    let t = |d, e| if de { d } else { e };
    let (bg, br, fg, title, det) = match report {
        Some(r) if r.is_symmetric => {
            let (bg, br, fg) = status_palette(true);
            (
                bg,
                br,
                fg,
                t("Symmetrisch", "Symmetric"),
                format!("max {:.1} HU", r.max_position_error_hu),
            )
        }
        Some(r) => {
            let (bg, br, fg) = status_palette(false);
            let d = format!(
                "B:{} E:{} F:{}",
                r.unmatched_blocks, r.unmatched_entities, r.faction_mismatches
            );
            (bg, br, fg, t("Abweichung erkannt", "Asymmetry detected"), d)
        }
        None => (
            theme::SURFACE_INPUT,
            theme::BORDER_INPUT,
            theme::TEXT_MUTED,
            t("Warte auf Prüfung", "Awaiting check"),
            "--".to_owned(),
        ),
    };
    pill_box(ui, cw, bg, br, 5, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(title).size(11.0).color(fg).strong());
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(RichText::new(det).monospace().size(10.0).color(fg));
            });
        });
    });
}

fn draw_economy_tab(ui: &mut Ui, report: Option<&EconomyReport>, cw: f32, de: bool) {
    let t = |d, e| if de { d } else { e };
    let Some(r) = report else {
        ui.label(
            RichText::new(t("Ökonomie wird berechnet...", "Computing economy..."))
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
        return;
    };
    let (bg, br, fg) = status_palette(r.balanced);
    let pill_txt = if r.balanced {
        t("Ausgeglichen", "Balanced").to_owned()
    } else if de {
        format!("Asymmetrie {:.0}%", r.res_asymmetry_pct)
    } else {
        format!("Asymmetry {:.0}%", r.res_asymmetry_pct)
    };
    pill_box(ui, cw, bg, br, 5, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(pill_txt).size(11.5).color(fg).strong());
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let d_txt = format!(
                    "BE {:.1} | NF {:.1} Res/s",
                    r.be.natural_res_per_sec, r.nf.natural_res_per_sec
                );
                ui.label(RichText::new(d_txt).monospace().size(10.0).color(fg));
            });
        });
    });

    caption(ui, t("RESSOURCENPUNKTE", "RESOURCE NODES"));
    pill_box(ui, cw, theme::SURFACE_INPUT, theme::BORDER_INPUT, 5, |ui| {
        table_row(
            ui,
            t("Natürliche Nodes", "Natural nodes"),
            &r.be.natural_nodes.to_string(),
            &r.nf.natural_nodes.to_string(),
            true,
        );
        table_row(
            ui,
            t("Start-Raffinerien", "Opening refineries"),
            &r.be.built_refineries.to_string(),
            &r.nf.built_refineries.to_string(),
            false,
        );
        let c_txt = format!(
            "{}: {} ({:.1} Res/s)",
            t("Umkämpft", "Contested"),
            r.contested_nodes,
            r.contested_res_per_sec
        );
        ui.label(RichText::new(c_txt).size(10.0).color(theme::TEXT_MUTED));
    });

    caption(
        ui,
        t("TECH-TIMING (EMPIRES 2.39)", "TECH TIMING (EMPIRES 2.39)"),
    );
    pill_box(ui, cw, theme::SURFACE_INPUT, theme::BORDER_INPUT, 5, |ui| {
        table_row(ui, t("Meilenstein", "Milestone"), "BE", "NF", true);
        for (lbl, be_s, nf_s) in [
            (t("Kaserne", "Barracks"), r.be.barracks_s, r.nf.barracks_s),
            ("Radar", r.be.radar_s, r.nf.radar_s),
            ("VF", r.be.vf_s, r.nf.vf_s),
            ("Med Tank", r.be.med_tank_s, r.nf.med_tank_s),
            (
                t("Artillerie", "Artillery"),
                r.be.arty_tank_s,
                r.nf.arty_tank_s,
            ),
            ("Heavy Tank", r.be.heavy_tank_s, r.nf.heavy_tank_s),
        ] {
            table_row(ui, lbl, &fmt_mmss(be_s), &fmt_mmss(nf_s), false);
        }
    });
}

fn draw_tactics_tab(
    ui: &mut Ui,
    st: &mut Studio62State,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    let ac = Some(theme::ACCENT);
    let mut dirty = false;

    caption(ui, t("ARTILLERIE-REICHWEITE", "ARTILLERY RANGE"));
    dirty |= checkbox(
        ui,
        &mut st.show_artillery_rings,
        t("Artillerie-Ringe im 3D-Bild", "Artillery rings in 3D view"),
    );
    let weps = [
        (ArtilleryWeaponId::Small, "Small"),
        (ArtilleryWeaponId::Medium, "Med"),
        (ArtilleryWeaponId::He, "HE"),
        (ArtilleryWeaponId::Ranged, "Ranged"),
    ];
    dirty |= chip_row(ui, cw, 23.0, &weps, &mut st.artillery_weapon, ac);
    let shell = st
        .cached_arty
        .as_ref()
        .is_some_and(|(_, a)| a.can_shell_enemy_base);
    status_pill(
        ui,
        cw,
        t("Basis-Beschuss", "Base Shelling"),
        if shell {
            t("JA", "YES")
        } else {
            t("NEIN", "NO")
        },
        !shell,
    );

    caption(ui, t("RUSH-TIMING (BE vs NF)", "RUSH TIMING (BE vs NF)"));
    draw_rush_table(ui, st.cached_rush.as_ref(), cw, de);

    caption(
        ui,
        t("SICHTLINIEN & BEGEHBARKEIT", "SIGHTLINES & WALKABILITY"),
    );
    dirty |= checkbox(
        ui,
        &mut st.show_sightlines,
        t("Sichtlinien im 3D-Bild", "Sightlines in 3D view"),
    );
    draw_sight_walk_badges(
        ui,
        st.cached_sight.as_ref(),
        st.cached_walk.as_ref(),
        cw,
        de,
    );

    caption(ui, t("SEED-SWEEP (PARETO)", "SEED SWEEP (PARETO)"));
    if cta_button(ui, cw, t("8 Seeds prüfen", "Sweep 8 Seeds"), false).clicked() {
        actions.push(UiAction::Action62(UiAction62::RunSeedSweep));
    }
    if let Some(sweep) = st.cached_sweep.as_ref() {
        draw_seed_sweep_table(ui, sweep, cw, de, actions);
    }

    ui.add_space(2.0);
    let mm_lbl = if st.minimap_open {
        t("2D-Minimap ausblenden", "Hide 2D Minimap")
    } else {
        t("2D-Minimap anzeigen", "Show 2D Minimap")
    };
    if cta_button(ui, cw, mm_lbl, !st.minimap_open).clicked() {
        actions.push(UiAction::Action62(UiAction62::ToggleMinimapDock));
    }
    if dirty {
        actions.push(UiAction::Action62(UiAction62::OverlayChanged));
    }
}

fn draw_rush_table(ui: &mut Ui, rush: Option<&RushTimingAnalysis>, cw: f32, de: bool) {
    let t = |d, e| if de { d } else { e };
    pill_box(ui, cw, theme::SURFACE_INPUT, theme::BORDER_INPUT, 4, |ui| {
        table_row(ui, t("Einheit", "Unit"), "BE", "NF", true);
        for (unit, lbl) in [
            (RushUnitClass::Jeep, "Jeep"),
            (RushUnitClass::HeavyTank, "Heavy"),
            (RushUnitClass::Infantry, "Inf"),
        ] {
            let (be_s, nf_s) = rush
                .map(|r| {
                    let mid = r
                        .timings
                        .iter()
                        .filter(|x| {
                            x.unit == unit
                                && !x.target_label.ends_with("_base")
                                && x.be_seconds.is_some_and(|s| s > 0.5)
                                && x.nf_seconds.is_some_and(|s| s > 0.5)
                        })
                        .min_by(|a, b| {
                            let da =
                                (a.be_seconds.unwrap_or(0.0) - a.nf_seconds.unwrap_or(0.0)).abs();
                            let db =
                                (b.be_seconds.unwrap_or(0.0) - b.nf_seconds.unwrap_or(0.0)).abs();
                            da.total_cmp(&db)
                        });
                    if let Some(m) = mid {
                        return (m.be_seconds, m.nf_seconds);
                    }
                    let be_to_nf = r
                        .timings
                        .iter()
                        .find(|x| x.unit == unit && x.target_label == "nf_base")
                        .and_then(|x| x.be_seconds);
                    let nf_to_be = r
                        .timings
                        .iter()
                        .find(|x| x.unit == unit && x.target_label == "be_base")
                        .and_then(|x| x.nf_seconds);
                    (be_to_nf, nf_to_be)
                })
                .unwrap_or((None, None));
            table_row(ui, lbl, &fmt_mmss(be_s), &fmt_mmss(nf_s), false);
        }
    });
}

fn draw_sight_walk_badges(
    ui: &mut Ui,
    sight: Option<&SightlineAnalysis>,
    walk: Option<&WalkabilityAnalysis>,
    cw: f32,
    de: bool,
) {
    let t = |d, e| if de { d } else { e };
    let sees = sight.is_some_and(|s| s.bases_see_each_other);
    status_pill(
        ui,
        cw,
        t("Basen sehen sich", "Bases See Each Other"),
        if sees {
            t("JA", "YES")
        } else {
            t("NEIN", "NO")
        },
        !sees,
    );
    let (veh, inf, ok) = match walk {
        Some(w) => (
            format!("{} {:.0}%", t("Fzg", "Veh"), w.vehicle_reachable_pct),
            format!("Inf {:.0}%", w.infantry_reachable_pct),
            w.bases_connected_vehicles && w.bases_connected_infantry,
        ),
        None => ("--".to_owned(), "--".to_owned(), false),
    };
    let (bg, br, fg) = status_palette(ok);
    let walk_tip = t(
        "Prüft, ob beide Team-Basen für Fahrzeuge (Fzg) und Soldaten (Inf) über befahrbare Wege miteinander verbunden sind.",
        "Checks whether both team bases are connected via passable routes for vehicles (Veh) and infantry (Inf).",
    );
    pill_box(ui, cw, bg, br, 4, |ui| {
        ui.horizontal(|ui| {
            let lbl = if ok {
                t("Verbunden", "Connected")
            } else {
                t("Getrennt", "Split")
            };
            ui.label(RichText::new(lbl).size(10.5).color(fg).strong())
                .on_hover_text(walk_tip);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("{veh} | {inf}"))
                        .monospace()
                        .size(10.0)
                        .color(fg),
                )
                .on_hover_text(walk_tip);
            });
        });
    });
}

fn draw_seed_sweep_table(
    ui: &mut Ui,
    sweep: &SeedSweepReport,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let mut ranked = sweep.candidates.clone();
    ranked.sort_by(|a, b| b.composite_score.total_cmp(&a.composite_score));
    pill_box(ui, cw, theme::SURFACE_INPUT, theme::BORDER_INPUT, 4, |ui| {
        egui::ScrollArea::vertical()
            .id_salt("omni_seed_sweep_scroll")
            .max_height(78.0)
            .show(ui, |ui| {
                ui.set_width((cw - 16.0).max(160.0));
                for c in ranked.iter().take(8) {
                    let tag = if c.is_pareto { "*" } else { " " };
                    let row_txt = format!(
                        "{tag} #{}  {:.0}pt  S:{:.0}%",
                        c.seed, c.composite_score, c.symmetry_balance_pct
                    );
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(row_txt)
                                .monospace()
                                .size(10.0)
                                .color(theme::TEXT),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let lbl = if de { "Übernehmen" } else { "Apply" };
                            let a_lbl = format!("{lbl} #{}", c.seed);
                            if mini_btn(ui, lbl, &a_lbl, vec2(84.0, 20.0)).clicked() {
                                actions
                                    .push(UiAction::Action62(UiAction62::ApplySweepSeed(c.seed)));
                            }
                        });
                    });
                }
            });
    });
}
