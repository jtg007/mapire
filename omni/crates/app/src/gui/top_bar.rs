use egui::{
    Align, Align2, FontId, Frame, Layout, Margin, Rect, Role, Sense, Stroke, StrokeKind, Ui,
    WidgetInfo, pos2, vec2,
};
use omni_session::{CheckReport, Session};

use crate::gui::chrome::{UiAction, UiFrameMetrics};
use crate::gui::guardian::draw_guardian_pill;
use crate::gui::i18n::Lang;
use crate::gui::icons::{
    IconKind, paint_agent_led, paint_icon, paint_keycap, paint_omni_logo, toolbar_hairline,
};
use crate::gui::state::EditorUiState;
use crate::gui::theme;

/// Renders the unified 44px 2026 Studio Header Bar (zero 90s menu bar, 8 honest AccessKit buttons):
/// - Left: `[▲ Omni · untitled.mapire • ▾]` Project Capsule + `[Undo] [Redo]`
/// - Center: Prominent Raycast-style `[🔍 Search commands, prefabs, or entities... Ctrl+K]`
/// - Right: `[🛡 Guardian]` + `[● Agent]` + split Brenodi `[▶ Play F9][▾]` CTA
pub fn draw_top_bar(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    report: &CheckReport,
    actions: &mut Vec<UiAction>,
    metrics: &mut UiFrameMetrics,
) {
    let s = state.strings();
    let overview = session.overview();
    let frame = Frame::NONE
        .fill(theme::SURFACE)
        .inner_margin(Margin::symmetric(10, 7));

    egui::Panel::top("omni_top_bar")
        .resizable(false)
        .exact_size(44.0)
        .frame(frame)
        .show(ui, |ui| {
            let bar_rect = ui.max_rect();
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;

                // 1. Unified Brand + Project Capsule (`[▲ Omni · untitled.mapire • ▾]`)
                metrics.fixed_rest_controls += 1;
                if draw_brand_project_capsule(
                    ui,
                    &overview.map_name,
                    overview.dirty,
                    state.show_project_popover,
                    s.project_button,
                )
                .clicked()
                {
                    state.show_project_popover = !state.show_project_popover;
                }

                toolbar_hairline(ui);

                // 2. Undo icon button
                metrics.fixed_rest_controls += 1;
                if compact_header_icon_btn(ui, IconKind::UndoArrow, s.undo, overview.undo_depth > 0)
                    .clicked()
                {
                    actions.push(UiAction::Undo);
                }

                // 3. Redo icon button
                metrics.fixed_rest_controls += 1;
                if compact_header_icon_btn(ui, IconKind::RedoArrow, s.redo, overview.redo_depth > 0)
                    .clicked()
                {
                    actions.push(UiAction::Redo);
                }

                ui.add_space(8.0);

                // 4. Center Raycast-style Command & Goto Bar (Ctrl+K)
                metrics.fixed_rest_controls += 1;
                let key_hint = match state.lang {
                    Lang::En => "Ctrl+K",
                    Lang::De => "Strg+K",
                };
                if draw_command_bar_pill(ui, s.search_pill, key_hint, state.show_search).clicked() {
                    state.show_search = !state.show_search;
                    state.search_focus_pending = state.show_search;
                }

                // Right cluster (right-to-left: Play Chevron -> Play -> Agent -> Guardian)
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;

                    // 5 & 6. Signature Split Brenodi Play CTA (`[▶ Play F9]` + `[▾]` Chevron)
                    metrics.fixed_rest_controls += 1;
                    if draw_play_chevron(ui, state).clicked() {
                        actions.push(UiAction::ToggleCompilePopover);
                    }
                    ui.add_space(-5.0);
                    metrics.fixed_rest_controls += 1;
                    if draw_play_pill(ui, s.play, state).clicked() {
                        if state.compile_running {
                            actions.push(UiAction::CancelCompile);
                        } else {
                            actions.push(UiAction::Play);
                        }
                    }

                    // 7. Agent Pill with radial-halo LED
                    metrics.fixed_rest_controls += 1;
                    if draw_agent_pill(ui, state, s.agent).clicked() {
                        state.show_agent_popover = !state.show_agent_popover;
                        if state.show_agent_popover {
                            state.show_compile_popover = false;
                        }
                    }

                    // 8. Mapire-style Empires Guardian Pill
                    let is_empty_map =
                        session.map().blocks.is_empty() && session.map().entities.is_empty();
                    let was_guardian = state.show_guardian_popover;
                    draw_guardian_pill(ui, state, report, is_empty_map, metrics);
                    if !was_guardian && state.show_guardian_popover {
                        state.show_compile_popover = false;
                    }
                });
            });

            // Crisp 1px bottom hairline separating Studio Header from Docks & Viewport
            let y = bar_rect.bottom() + 6.5;
            ui.painter().line_segment(
                [
                    pos2(bar_rect.left() - 10.0, y),
                    pos2(bar_rect.right() + 10.0, y),
                ],
                Stroke::new(1.0, theme::BORDER),
            );
        });
}

fn draw_brand_project_capsule(
    ui: &mut Ui,
    map_name: &str,
    dirty: bool,
    open: bool,
    accessible_label: &str,
) -> egui::Response {
    let doc_label = if map_name.ends_with(".mapire") {
        map_name.to_owned()
    } else {
        format!("{map_name}.mapire")
    };
    let brand_g = ui.painter().layout_no_wrap(
        "Mapire".to_owned(),
        FontId::proportional(13.0),
        theme::TEXT_TITLE,
    );
    let doc_g = ui
        .painter()
        .layout_no_wrap(doc_label, FontId::monospace(11.0), theme::TEXT_MUTED);
    let dot_w = if dirty { 10.0 } else { 0.0 };
    let width = 8.0 + 17.0 + 6.0 + brand_g.size().x + 12.0 + doc_g.size().x + dot_w + 18.0;
    let (rect, resp) = ui.allocate_exact_size(vec2(width, 30.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, accessible_label));

    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let (bg, border) = if open {
            (theme::ACCENT_SOFT_HOVER, theme::PLAY_BORDER)
        } else if resp.hovered() {
            (theme::SURFACE_HOVER, theme::BORDER_STRONG)
        } else {
            (theme::SURFACE_CARD, theme::BORDER_CARD)
        };
        p.rect(
            rect,
            theme::RADIUS_MD,
            bg,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );

        let logo_rect =
            Rect::from_center_size(pos2(rect.left() + 16.5, rect.center().y), vec2(17.0, 17.0));
        paint_omni_logo(p, logo_rect);

        let bx = rect.left() + 31.0;
        p.galley(
            pos2(bx, rect.center().y - brand_g.size().y * 0.5),
            brand_g.clone(),
            theme::TEXT_TITLE,
        );

        let sep_x = bx + brand_g.size().x + 6.0;
        p.line_segment(
            [
                pos2(sep_x, rect.top() + 7.0),
                pos2(sep_x, rect.bottom() - 7.0),
            ],
            Stroke::new(1.0, theme::BORDER_STRONG),
        );

        let dx = sep_x + 6.0;
        let doc_x_end = dx + doc_g.size().x;
        p.galley(
            pos2(dx, rect.center().y - doc_g.size().y * 0.5),
            doc_g,
            if resp.hovered() || open {
                theme::TEXT
            } else {
                theme::TEXT_MUTED
            },
        );
        if dirty {
            p.circle_filled(pos2(doc_x_end + 6.0, rect.center().y), 2.8, theme::WARN);
        }
        paint_icon(
            p,
            Rect::from_center_size(pos2(rect.right() - 10.0, rect.center().y), vec2(10.0, 10.0)),
            IconKind::ChevronDown,
            theme::TEXT_MUTED,
        );
    }
    crate::gui::help_tips::with_help_tip(resp, ui, accessible_label)
}

fn compact_header_icon_btn(
    ui: &mut Ui,
    icon: IconKind,
    tooltip_label: &str,
    enabled: bool,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(
        vec2(28.0, 28.0),
        if enabled {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, enabled, tooltip_label));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        if enabled && resp.hovered() {
            p.rect(
                rect,
                theme::RADIUS_SM,
                theme::SURFACE_HOVER,
                Stroke::new(1.0, theme::BORDER_STRONG),
                StrokeKind::Inside,
            );
        }
        let col = if !enabled {
            theme::TEXT_SUBTLE
        } else if resp.hovered() {
            theme::TEXT_TITLE
        } else {
            theme::TEXT_MUTED
        };
        paint_icon(
            p,
            Rect::from_center_size(rect.center(), vec2(14.5, 14.5)),
            icon,
            col,
        );
    }
    crate::gui::help_tips::with_help_tip(resp, ui, tooltip_label)
}

fn draw_command_bar_pill(
    ui: &mut Ui,
    placeholder: &str,
    key_hint: &str,
    open: bool,
) -> egui::Response {
    let width = 336.0_f32.min((ui.available_width() - 340.0).max(200.0));
    let (rect, resp) = ui.allocate_exact_size(vec2(width, 30.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, placeholder));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let border = if open {
            theme::ACCENT
        } else if resp.hovered() {
            theme::BORDER_STRONG
        } else {
            theme::BORDER_INPUT
        };
        let fill = if open || resp.hovered() {
            theme::SURFACE_CARD
        } else {
            theme::SURFACE_INPUT
        };
        p.rect(
            rect,
            CornerRadius::same(8),
            fill,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        paint_icon(
            p,
            Rect::from_center_size(pos2(rect.left() + 15.0, rect.center().y), vec2(13.5, 13.5)),
            IconKind::SearchGlass,
            if open || resp.hovered() {
                theme::ACCENT
            } else {
                theme::TEXT_MUTED
            },
        );
        p.text(
            pos2(rect.left() + 29.0, rect.center().y),
            Align2::LEFT_CENTER,
            placeholder,
            FontId::proportional(11.5),
            if resp.hovered() {
                theme::TEXT
            } else {
                theme::TEXT_MUTED
            },
        );
        paint_keycap(
            p,
            pos2(rect.right() - 7.0, rect.center().y),
            key_hint,
            theme::TEXT_SUBTLE,
        );
    }
    crate::gui::help_tips::with_help_tip(resp, ui, placeholder)
}

use egui::CornerRadius;

fn draw_play_pill(ui: &mut Ui, label: &str, state: &EditorUiState) -> egui::Response {
    let running = state.compile_running;
    let display_label = if running {
        let stage = state.compile_stage.as_deref().unwrap_or("vbsp");
        match state.lang {
            Lang::De => format!("Stopp · {stage}"),
            Lang::En => format!("Cancel · {stage}"),
        }
    } else {
        label.to_owned()
    };
    let accessible = if running {
        match state.lang {
            Lang::De => "Kompilierung abbrechen".to_owned(),
            Lang::En => "Cancel Compile".to_owned(),
        }
    } else {
        format!("{label}  F9")
    };
    let galley = ui.painter().layout_no_wrap(
        display_label,
        FontId::proportional(12.5),
        if running {
            theme::ERROR_TEXT
        } else {
            theme::CTA_TEXT
        },
    );
    let keycap_w = if running { 0.0 } else { 32.0 };
    let width = 10.0 + 12.0 + 6.0 + galley.size().x + keycap_w + 8.0;
    let (rect, resp) = ui.allocate_exact_size(vec2(width, 30.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, &accessible));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let (bg, border) = if running {
            (
                if resp.hovered() {
                    theme::ERROR_BORDER
                } else {
                    theme::ERROR_BG
                },
                theme::ERROR_BORDER,
            )
        } else {
            (
                if resp.hovered() {
                    theme::CTA_FILL_HOVER
                } else {
                    theme::CTA_FILL
                },
                theme::CTA_BORDER,
            )
        };
        let radius = CornerRadius {
            nw: 6,
            sw: 6,
            ne: 0,
            se: 0,
        };
        p.rect(
            rect,
            radius,
            bg,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        if running {
            let sq =
                Rect::from_center_size(pos2(rect.left() + 15.0, rect.center().y), vec2(8.0, 8.0));
            p.rect_filled(sq, CornerRadius::same(1), theme::ERROR_TEXT);
            p.galley(
                pos2(rect.left() + 26.0, rect.center().y - galley.size().y * 0.5),
                galley,
                theme::ERROR_TEXT,
            );
        } else {
            paint_icon(
                p,
                Rect::from_center_size(pos2(rect.left() + 15.0, rect.center().y), vec2(11.5, 11.5)),
                IconKind::PlayTriangle,
                theme::CTA_TEXT,
            );
            p.galley(
                pos2(rect.left() + 26.0, rect.center().y - galley.size().y * 0.5),
                galley,
                theme::CTA_TEXT,
            );
            paint_keycap(
                p,
                pos2(rect.right() - 6.0, rect.center().y),
                "F9",
                theme::PLAY_TEXT,
            );
        }
    }
    let tip = if running {
        match state.lang {
            Lang::De => "Laufende Karten-Übersetzung sofort sauber abbrechen.",
            Lang::En => "Cleanly stop the currently running map compile.",
        }
    } else {
        match state.lang {
            Lang::De => {
                "Karte übersetzen und zum Testen in Empires starten (F9). Rechts daneben wählst du schnelle Test- oder volle Licht-Profile."
            }
            Lang::En => {
                "Compile the map and launch it in Empires to test (F9). Click the arrow next to it for fast test or full lighting profiles."
            }
        }
    };
    resp.on_hover_text(tip)
}

fn draw_play_chevron(ui: &mut Ui, state: &EditorUiState) -> egui::Response {
    let (label, tip) = match state.lang {
        Lang::De => (
            "Compile- & Startoptionen",
            "Übersetzungs-Qualität (Schnelltest vs. volles Licht), Auflösungs-/Fenstermodus und Empires-Startoptionen wählen (Umschalt+F9).",
        ),
        Lang::En => (
            "Compile & Launch Options",
            "Choose compile quality (fast test vs. full lighting), window/resolution mode, and Empires launch settings (Shift+F9).",
        ),
    };
    let (rect, resp) = ui.allocate_exact_size(vec2(24.0, 30.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let bg = if state.show_compile_popover || resp.hovered() {
            theme::CTA_FILL_HOVER
        } else {
            theme::CTA_FILL
        };
        let radius = CornerRadius {
            nw: 0,
            sw: 0,
            ne: 6,
            se: 6,
        };
        p.rect(
            rect,
            radius,
            bg,
            Stroke::new(1.0, theme::CTA_BORDER),
            StrokeKind::Inside,
        );
        paint_icon(
            p,
            Rect::from_center_size(rect.center(), vec2(11.0, 11.0)),
            IconKind::ChevronDown,
            theme::CTA_TEXT,
        );
    }
    resp.on_hover_text(tip)
}

fn draw_agent_pill(ui: &mut Ui, state: &EditorUiState, label: &str) -> egui::Response {
    let led_color = if state.agent_paused {
        theme::WARN
    } else if state.agent_status.is_empty() {
        theme::SUCCESS
    } else {
        theme::ACCENT
    };
    let text = if state.agent_status.is_empty() {
        label.to_owned()
    } else {
        let loc = crate::gui::i18n::localized_agent_status(&state.agent_status, state.lang);
        format!("{label} · {loc}")
    };
    let galley = ui
        .painter()
        .layout_no_wrap(text.clone(), FontId::proportional(12.0), theme::TEXT);
    let width = 10.0 + 10.0 + 6.0 + galley.size().x + 10.0;
    let (rect, resp) = ui.allocate_exact_size(vec2(width, 30.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, &text));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let border = if state.show_agent_popover || resp.hovered() {
            theme::BORDER_STRONG
        } else {
            theme::BORDER_CARD
        };
        p.rect(
            rect,
            theme::RADIUS_MD,
            theme::SURFACE_CARD,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        paint_agent_led(p, pos2(rect.left() + 14.0, rect.center().y), led_color);
        p.galley(
            pos2(rect.left() + 25.0, rect.center().y - galley.size().y * 0.5),
            galley,
            if resp.hovered() {
                theme::TEXT_TITLE
            } else {
                theme::TEXT
            },
        );
    }
    crate::gui::help_tips::with_help_tip(resp, ui, label)
}
