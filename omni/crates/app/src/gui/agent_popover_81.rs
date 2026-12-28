//! Extracted Agent Activity Popover (`Paket 8.1` ghost-preview toggle, accept/discard controls,
//! and 3D-Chalk `(M)` quick section) moved out of `overlays.rs` to keep it `< 530` lines.

use egui::{Align, Button, Color32, CornerRadius, Frame, Layout, Margin, RichText, Stroke, Ui};
use omni_session::Session;

use crate::gui::chrome::UiAction;
use crate::gui::i18n::{Lang, UiStrings, localized_agent_status};
use crate::gui::state::{EditorUiState, ToolKind};
use crate::gui::studio_81_state::UiAction81;
use crate::gui::theme;

const CYAN_ACCENT: Color32 = Color32::from_rgb(0x38, 0xBD, 0xF8);

/// Renders the non-modal right-anchored Agent Popover with live status, ghost-preview gating,
/// and 3D-Chalk (`M`) shortcut controls.
pub fn draw_agent_popover(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
    s: UiStrings,
) {
    let cyan_bg = Color32::from_rgba_unmultiplied(0x0E, 0x2F, 0x44, 0xD8);
    let de = state.lang == Lang::De;
    let t = |d: &'static str, e: &'static str| if de { d } else { e };
    let chalk_count = session.chalk_markers().len();

    theme::studio_card_frame().show(ui, |ui| {
        let card_w = ui.available_width().clamp(260.0, 408.0);
        ui.set_width(card_w);
        ui.spacing_mut().item_spacing.y = 6.0;

        let status = if state.agent_status.is_empty() {
            s.agent_idle.to_owned()
        } else {
            localized_agent_status(&state.agent_status, state.lang)
        };
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!("{}: {status}", s.agent))
                    .color(theme::TEXT_TITLE)
                    .strong(),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button(s.close).clicked() {
                    state.show_agent_popover = false;
                }
            });
        });

        ui.horizontal_wrapped(|ui| {
            let pause_lbl = if state.agent_paused {
                s.agent_resume
            } else {
                s.agent_pause
            };
            if crate::gui::help_tips::with_help_tip(ui.button(pause_lbl), ui, pause_lbl).clicked() {
                state.agent_paused = !state.agent_paused;
                actions.push(UiAction::AgentTogglePause);
            }
            let undo_btn = ui.add_enabled(state.agent_can_undo, Button::new(s.agent_undo_last));
            if crate::gui::help_tips::with_help_tip(undo_btn, ui, s.agent_undo_last).clicked() {
                actions.push(UiAction::AgentUndoLast);
            }
        });

        let mut preview_mode = state.agent_preview_mode;
        let chk_lbl = t(
            "Geistervorschau vor Übernahme",
            "Ghost preview before apply",
        );
        if crate::gui::help_tips::with_help_tip(
            ui.checkbox(&mut preview_mode, chk_lbl),
            ui,
            chk_lbl,
        )
        .changed()
        {
            actions.push(UiAction::Action81(UiAction81::ToggleGhostPreviewMode));
        }

        if state.agent_has_ghost_preview {
            let summary = state.agent_ghost_summary.as_deref().unwrap_or("...");
            let pill_txt = if de {
                format!("Vorschau: {summary}")
            } else {
                format!("Preview: {summary}")
            };
            Frame::NONE
                .fill(cyan_bg)
                .stroke(Stroke::new(1.0, CYAN_ACCENT))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::symmetric(8, 4))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(pill_txt)
                            .size(11.0)
                            .color(CYAN_ACCENT)
                            .strong(),
                    );
                });
            ui.horizontal_wrapped(|ui| {
                let accept_lbl = t("Übernehmen", "Accept");
                let accept_btn = Button::new(
                    RichText::new(accept_lbl)
                        .size(11.5)
                        .color(theme::PLAY_TEXT)
                        .strong(),
                )
                .fill(theme::PLAY_BG)
                .stroke(Stroke::new(1.0, theme::PLAY_BORDER))
                .corner_radius(theme::RADIUS_SM);
                if crate::gui::help_tips::with_help_tip(ui.add(accept_btn), ui, accept_lbl)
                    .clicked()
                {
                    actions.push(UiAction::Action81(UiAction81::AcceptGhostPreview));
                }
                let disc_lbl = t("Verwerfen", "Discard");
                if crate::gui::help_tips::with_help_tip(ui.button(disc_lbl), ui, disc_lbl).clicked()
                {
                    actions.push(UiAction::Action81(UiAction81::DiscardGhostPreview));
                }
            });
        }

        ui.separator();
        ui.label(
            RichText::new(t("3D-Kreide (M)", "3D Chalk (M)"))
                .size(10.5)
                .color(theme::TEXT_SUBTLE)
                .strong(),
        );
        ui.horizontal_wrapped(|ui| {
            let active = state.tool == ToolKind::Chalk;
            let toggle_lbl = if active {
                t("3D-Kreide aktiv (M)", "3D Chalk active (M)")
            } else {
                t("3D-Kreide (M)", "3D Chalk (M)")
            };
            let btn = if active {
                Button::new(
                    RichText::new(toggle_lbl)
                        .size(11.5)
                        .color(theme::ACCENT)
                        .strong(),
                )
                .fill(theme::ACCENT_SOFT)
                .stroke(Stroke::new(1.0, theme::ACCENT))
                .corner_radius(theme::RADIUS_SM)
            } else {
                Button::new(RichText::new(toggle_lbl).size(11.5).color(theme::TEXT))
                    .fill(theme::SURFACE_INPUT)
                    .stroke(Stroke::new(1.0, theme::BORDER_INPUT))
                    .corner_radius(theme::RADIUS_SM)
            };
            if crate::gui::help_tips::with_help_tip(ui.add(btn), ui, toggle_lbl).clicked() {
                actions.push(UiAction::Action81(UiAction81::ToggleChalkTool));
            }
            let badge_txt = if de {
                format!("{chalk_count} Mark.")
            } else {
                format!("{chalk_count} markers")
            };
            Frame::NONE
                .fill(theme::SURFACE_INPUT)
                .stroke(Stroke::new(1.0, theme::BORDER_INPUT))
                .corner_radius(CornerRadius::same(5))
                .inner_margin(Margin::symmetric(6, 2))
                .show(ui, |ui| {
                    ui.label(RichText::new(badge_txt).monospace().size(10.5).color(
                        if chalk_count > 0 {
                            theme::WARN
                        } else {
                            theme::TEXT_MUTED
                        },
                    ));
                });
            if chalk_count > 0 && ui.button(t("Alle löschen", "Clear all")).clicked() {
                actions.push(UiAction::Action81(UiAction81::ClearChalk));
            }
        });

        if let Some(last) = state.agent_last_summary.as_deref() {
            let tool_tag = state.agent_last_tool.as_deref().unwrap_or("mcp");
            ui.add(
                egui::Label::new(
                    RichText::new(format!("{tool_tag}: {last}"))
                        .size(11.0)
                        .color(theme::TEXT_MUTED),
                )
                .wrap(),
            );
        }
        if let Some(ep) = state.agent_ipc_endpoint.as_deref() {
            ui.label(
                RichText::new(format!("IPC: {ep}"))
                    .monospace()
                    .size(10.5)
                    .color(theme::TEXT_SUBTLE),
            );
        }
    });
}
