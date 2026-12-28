use egui::{
    Align, Button, Color32, FontId, Frame, Layout, Margin, Rect, RichText, Role, Sense, Stroke,
    StrokeKind, Ui, WidgetInfo, pos2, vec2,
};
use omni_session::{
    CheckFinding, CheckReport, MAX_TARGET_PLAYERS, MIN_TARGET_PLAYERS, STRUCTURAL_GRID_PRESETS,
    Severity, TARGET_PLAYER_PRESETS,
};

use crate::gui::chrome::{UiAction, UiFrameMetrics};
use crate::gui::guardian_widgets::{
    count_safe_autofixes, draw_autofix_cta_button, draw_finding_row, draw_guardian_diagnostics_row,
    draw_mini_stats_row, draw_painted_gauge, severity_palette, severity_sort_rank,
};
use crate::gui::icons::{IconKind, paint_icon, paint_pill};
use crate::gui::state::EditorUiState;
use crate::gui::theme;

/// Mapire-style Empires Guardian Pill in the top bar with painted shield vector icon
/// (counts as 1 fixed rest control).
pub fn draw_guardian_pill(
    ui: &mut Ui,
    state: &mut EditorUiState,
    report: &CheckReport,
    is_empty_map: bool,
    metrics: &mut UiFrameMetrics,
) {
    metrics.fixed_rest_controls += 1;
    let s = state.strings();
    let (bg, border, fg, dot) = if is_empty_map {
        (
            theme::SURFACE_CARD,
            theme::BORDER_CARD,
            theme::TEXT_MUTED,
            theme::ACCENT,
        )
    } else {
        severity_palette(report.overall)
    };
    let veh = report.headroom.estimated_buildable_vehicles;
    let label = if is_empty_map {
        s.guardian_empty_pill.to_owned()
    } else {
        match report.overall {
            Severity::Error => format!("{} {}", report.error_count(), s.guardian_unit_err),
            Severity::Warning => format!("{} {}", report.warning_count(), s.guardian_unit_warn),
            Severity::Ok | Severity::Info => s.guardian_healthy.to_owned(),
        }
    };

    let font = FontId::proportional(12.0);
    let galley = ui.painter().layout_no_wrap(label.clone(), font, fg);
    let width = 8.0 + 14.0 + 6.0 + galley.size().x + 10.0;
    let (rect, resp) = ui.allocate_exact_size(vec2(width, 28.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, &label));

    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let active_border = if state.show_guardian_popover || resp.hovered() {
            dot
        } else {
            border
        };
        p.rect(
            rect,
            theme::RADIUS_MD,
            bg,
            Stroke::new(1.0, active_border),
            StrokeKind::Inside,
        );
        paint_icon(
            p,
            Rect::from_center_size(pos2(rect.left() + 15.0, rect.center().y), vec2(14.0, 14.0)),
            IconKind::GuardianShield,
            dot,
        );
        p.galley(
            pos2(rect.left() + 28.0, rect.center().y - galley.size().y * 0.5),
            galley,
            fg,
        );
    }

    let shield_tip = match state.lang {
        crate::gui::i18n::Lang::De => {
            "Karten-Wächter: Prüft live auf Lecks, eingeklemmte Spawns, Empires-Regeln und freie Server-Plätze — mit 1-Klick-Reparatur!"
        }
        crate::gui::i18n::Lang::En => {
            "Map Guardian: Continuously checks for leaks, stuck spawns, Empires rules, and free server slots — with 1-click Auto-Fix!"
        }
    };
    if resp.on_hover_text(shield_tip).clicked() {
        state.show_guardian_popover = !state.show_guardian_popover;
    }

    // Separate neutral Vehicle/Edict headroom chip (passive `Role::Label`, never merged into the
    // map-health error/warning badge and adds zero `Role::Button` rest-chrome controls).
    if !is_empty_map {
        let veh_label = format!("{veh} {}", s.guardian_unit_veh);
        let veh_galley = ui.painter().layout_no_wrap(
            veh_label.clone(),
            FontId::proportional(11.5),
            theme::TEXT_MUTED,
        );
        let veh_w = 10.0 + veh_galley.size().x + 10.0;
        let (vrect, vresp) = ui.allocate_exact_size(vec2(veh_w, 28.0), Sense::hover());
        vresp.widget_info(|| WidgetInfo::labeled(Role::Label, true, &veh_label));
        if ui.is_rect_visible(vrect) {
            let p = ui.painter();
            p.rect(
                vrect,
                theme::RADIUS_MD,
                theme::SURFACE_CARD,
                Stroke::new(1.0, theme::BORDER_CARD),
                StrokeKind::Inside,
            );
            p.galley(
                pos2(
                    vrect.left() + 10.0,
                    vrect.center().y - veh_galley.size().y * 0.5,
                ),
                veh_galley,
                theme::TEXT_MUTED,
            );
        }
        vresp.on_hover_text(format!("~{veh} {}", s.guardian_vehicles_free));
    }
}

/// Docked Triple-A Empires Optimization Guardian card (anchored top-right inside viewport;
/// zero modal popups, EN + DE localized, findings sorted strictly `Error -> Warning -> Info`).
pub fn draw_guardian_popover(
    ui: &mut Ui,
    state: &mut EditorUiState,
    report: &CheckReport,
    is_empty_map: bool,
    actions: &mut Vec<UiAction>,
) {
    let s = state.strings();
    let (badge_bg, badge_border, badge_fg, accent_col) = if is_empty_map {
        severity_palette(Severity::Info)
    } else {
        severity_palette(report.overall)
    };
    let status_word = if is_empty_map {
        s.guardian_empty_badge
    } else {
        match report.overall {
            Severity::Ok | Severity::Info => s.guardian_healthy,
            Severity::Warning => s.guardian_warnings,
            Severity::Error => s.guardian_critical,
        }
    };
    let safe_fix_count = count_safe_autofixes(report);

    Frame::NONE
        .fill(theme::SURFACE_CARD)
        .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::same(14))
        .show(ui, |ui| {
            let content_w = 404.0;
            ui.set_width(content_w);

            // Header with painted shield + title + status pill + close
            ui.horizontal(|ui| {
                let (icon_rect, _) = ui.allocate_exact_size(vec2(16.0, 16.0), Sense::hover());
                paint_icon(
                    ui.painter(),
                    icon_rect,
                    IconKind::GuardianShield,
                    accent_col,
                );
                ui.label(
                    RichText::new(s.guardian_title)
                        .size(13.5)
                        .color(theme::TEXT_TITLE)
                        .strong(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .add(
                            Button::new(RichText::new(s.close).size(11.5).color(theme::TEXT_MUTED))
                                .fill(Color32::TRANSPARENT)
                                .stroke(Stroke::NONE),
                        )
                        .clicked()
                    {
                        state.show_guardian_popover = false;
                    }
                    let (prect, _) = ui.allocate_exact_size(vec2(78.0, 20.0), Sense::hover());
                    paint_pill(
                        ui.painter(),
                        pos2(prect.right(), prect.center().y),
                        status_word,
                        badge_bg,
                        badge_border,
                        badge_fg,
                    );
                });
            });

            ui.add_space(6.0);
            ui.separator();
            ui.add_space(6.0);

            // Segmented Target Players control (16p | 32p | 48p | 64p + -/+ stepper)
            let cur_players = report.target_players;
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!("{}:", s.guardian_players))
                        .size(12.0)
                        .color(theme::TEXT_MUTED),
                );
                Frame::NONE
                    .fill(theme::SURFACE_INPUT)
                    .stroke(Stroke::new(1.0, theme::BORDER_INPUT))
                    .corner_radius(theme::RADIUS_SM)
                    .inner_margin(Margin::same(2))
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        ui.horizontal(|ui| {
                            for &preset in &TARGET_PLAYER_PRESETS {
                                let active = cur_players == preset;
                                let label = format!("{preset}p");
                                let btn = Button::new(
                                    RichText::new(&label)
                                        .size(11.5)
                                        .color(if active {
                                            theme::PLAY_TEXT
                                        } else {
                                            theme::TEXT_MUTED
                                        })
                                        .strong(),
                                )
                                .fill(if active {
                                    theme::PLAY_BG
                                } else {
                                    Color32::TRANSPARENT
                                })
                                .stroke(if active {
                                    Stroke::new(1.0, theme::PLAY_BORDER)
                                } else {
                                    Stroke::NONE
                                });
                                if crate::gui::help_tips::with_help_tip(ui.add(btn), ui, &label)
                                    .clicked()
                                {
                                    actions.push(UiAction::SetTargetPlayers(preset));
                                }
                            }
                        });
                    });

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .add_enabled(cur_players < MAX_TARGET_PLAYERS, Button::new("+"))
                        .clicked()
                    {
                        actions.push(UiAction::SetTargetPlayers(
                            cur_players.saturating_add(2).min(MAX_TARGET_PLAYERS),
                        ));
                    }
                    ui.label(
                        RichText::new(format!("{cur_players}p"))
                            .monospace()
                            .size(11.5)
                            .color(theme::TEXT_TITLE),
                    );
                    if ui
                        .add_enabled(cur_players > MIN_TARGET_PLAYERS, Button::new("-"))
                        .clicked()
                    {
                        actions.push(UiAction::SetTargetPlayers(
                            cur_players.saturating_sub(2).max(MIN_TARGET_PLAYERS),
                        ));
                    }
                });
            });

            ui.add_space(6.0);

            // Segmented Structural-Grid-Guard control (Off | 16 | 32 | 64 HU)
            let cur_grid = report.structural_grid_hu;
            let grid_title = match state.lang {
                crate::gui::i18n::Lang::De => "Struktur-Raster:",
                crate::gui::i18n::Lang::En => "Structural Grid:",
            };
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(grid_title)
                        .size(12.0)
                        .color(theme::TEXT_MUTED),
                );
                Frame::NONE
                    .fill(theme::SURFACE_INPUT)
                    .stroke(Stroke::new(1.0, theme::BORDER_INPUT))
                    .corner_radius(theme::RADIUS_SM)
                    .inner_margin(Margin::same(2))
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        ui.horizontal(|ui| {
                            for &preset in &STRUCTURAL_GRID_PRESETS {
                                let active = cur_grid == preset;
                                let label = if preset == 0 {
                                    match state.lang {
                                        crate::gui::i18n::Lang::De => "Aus".to_owned(),
                                        crate::gui::i18n::Lang::En => "Off".to_owned(),
                                    }
                                } else {
                                    format!("{preset} HU")
                                };
                                let btn = Button::new(
                                    RichText::new(&label)
                                        .size(11.0)
                                        .color(if active {
                                            theme::PLAY_TEXT
                                        } else {
                                            theme::TEXT_MUTED
                                        })
                                        .strong(),
                                )
                                .fill(if active {
                                    theme::PLAY_BG
                                } else {
                                    Color32::TRANSPARENT
                                })
                                .stroke(if active {
                                    Stroke::new(1.0, theme::PLAY_BORDER)
                                } else {
                                    Stroke::NONE
                                });
                                let grid_tip = match state.lang {
                                    crate::gui::i18n::Lang::De => {
                                        "Struktur-Raster-Wächter: Warnt, wenn Hauptwände auf krummen Koordinaten liegen (saubere 16/32/64-HU-Wände verhindern Lecks und halten die Sichtberechnung schnell)."
                                    }
                                    crate::gui::i18n::Lang::En => {
                                        "Structural Grid Guard: Warns when main world walls sit off-grid (keeping walls on 16/32/64 HU prevents micro-leaks and keeps visibility compiles fast)."
                                    }
                                };
                                if ui.add(btn).on_hover_text(grid_tip).clicked() {
                                    actions.push(UiAction::SetStructuralGrid(preset));
                                }
                            }
                        });
                    });
            });

            ui.add_space(6.0);
            draw_guardian_diagnostics_row(ui, content_w, state, actions);

            ui.add_space(10.0);

            // Painted Progress Gauge for Static Edicts
            let h = report.headroom;
            let (h_bg, h_border, h_fg, h_bar) = severity_palette(h.status);
            let ratio = if h.max_static_edicts > 0 {
                (h.used_edicts as f32 / h.max_static_edicts as f32).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let edict_tip = match state.lang {
                crate::gui::i18n::Lang::De => {
                    "Statische Edicts = Netzwerk-Objektplätze, die deine Karte schon zu Rundenstart belegt (Source stürzt über 2048 ab!). Deko-Modelle (prop_static), Detail-Blöcke (func_detail) und feste Lampen kosten 0 Plätze!"
                }
                crate::gui::i18n::Lang::En => {
                    "Static Edicts = networked entity slots used at round start (Source hard-crashes past 2048!). Static props, func_detail blocks, and baked lights cost 0 slots!"
                }
            };
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!(
                        "{}: {} / {}",
                        s.guardian_edicts, h.used_edicts, h.max_static_edicts
                    ))
                    .size(12.0)
                    .color(theme::TEXT),
                )
                .on_hover_text(edict_tip);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!("{} {}", h.max_edicts, s.guardian_engine_cap))
                            .monospace()
                            .size(11.0)
                            .color(theme::TEXT_SUBTLE),
                    )
                    .on_hover_text(edict_tip);
                });
            });
            ui.add_space(4.0);
            draw_painted_gauge(ui, ratio, h_bar);
            ui.add_space(8.0);

            // Highlighted Vehicle & Building Reserve Hero Banner
            Frame::NONE
                .fill(h_bg)
                .stroke(Stroke::new(1.0, h_border))
                .corner_radius(theme::RADIUS_SM)
                .inner_margin(Margin::symmetric(10, 7))
                .show(ui, |ui| {
                    ui.set_width((content_w - 20.0).max(200.0));
                    ui.label(
                        RichText::new(format!(
                            "~{} {}",
                            h.estimated_buildable_vehicles, s.guardian_vehicles_free
                        ))
                        .size(12.5)
                        .color(h_fg)
                        .strong(),
                    );
                });

            ui.add_space(8.0);

            // 3-column mini-stat tiles (Brushes, Sides, Static Props)
            draw_mini_stats_row(
                ui,
                [
                    (s.guardian_brushes, report.brush_count),
                    (s.guardian_sides, report.brush_side_count),
                    (s.guardian_static_props, report.static_prop_count),
                ],
            );

            ui.add_space(10.0);

            // Bold, centered, filled Brenodi-blue 1-Click Auto-Fix CTA button (100% Undoable).
            // Hidden on empty maps so clicking Auto-Fix cannot spawn a stray fog controller into
            // an empty void and flip "Empty Map" into a scary red "1 Err" leak badge.
            if !is_empty_map {
                let fix_label = if safe_fix_count > 0 {
                    format!("{} ({safe_fix_count})", s.guardian_autofix)
                } else {
                    s.guardian_autofix.to_owned()
                };
                let cta = draw_autofix_cta_button(ui, content_w, &fix_label, safe_fix_count > 0);
                if crate::gui::help_tips::with_help_tip(cta, ui, &fix_label).clicked() {
                    actions.push(UiAction::GuardianAutoFix);
                }
                ui.add_space(8.0);
            }
            if is_empty_map {
                let note = match state.lang {
                    crate::gui::i18n::Lang::De => {
                        "Diese Karte ist noch leer. Starte mit einer fertigen Empires-Startkarte oder einem dichten Übungsraum — oder ziehe direkt Blöcke mit B."
                    }
                    crate::gui::i18n::Lang::En => {
                        "This map is still empty. Start from an Empires starter map or a sealed practice room — or draw blocks directly with B."
                    }
                };
                ui.label(RichText::new(note).size(11.5).color(theme::TEXT_MUTED));
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            Button::new(
                                RichText::new(s.welcome_starter_title)
                                    .size(11.5)
                                    .color(theme::PLAY_TEXT)
                                    .strong(),
                            )
                            .fill(theme::PLAY_BG)
                            .stroke(Stroke::new(1.0, theme::PLAY_BORDER)),
                        )
                        .clicked()
                    {
                        actions.push(UiAction::NewEmpiresStarter);
                        state.show_guardian_popover = false;
                    }
                    if ui
                        .add(
                            Button::new(
                                RichText::new(s.welcome_practice_title)
                                    .size(11.5)
                                    .color(theme::TEXT),
                            )
                            .fill(theme::SURFACE_INPUT)
                            .stroke(Stroke::new(1.0, theme::BORDER_INPUT)),
                        )
                        .clicked()
                    {
                        actions.push(UiAction::NewPracticeRoom);
                        state.show_guardian_popover = false;
                    }
                });
            } else if report.findings.is_empty() {
                ui.label(
                    RichText::new(s.guardian_all_clear)
                        .size(12.0)
                        .color(theme::SUCCESS),
                );
            } else {
                // Sort strictly Error -> Warning -> Info -> Ok so top warning/error is immediately visible!
                let mut sorted: Vec<&CheckFinding> = report.findings.iter().collect();
                sorted.sort_by_key(|f| severity_sort_rank(f.severity));

                egui::ScrollArea::vertical()
                    .max_height(196.0)
                    .min_scrolled_height(176.0)
                    .show(ui, |ui| {
                        ui.set_width(content_w);
                        ui.spacing_mut().item_spacing.y = 5.0;
                        for finding in sorted {
                            draw_finding_row(ui, content_w, state.lang, finding, actions);
                        }
                    });
            }
        });
}
