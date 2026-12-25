//! Inline non-modal `Tie to Entity` (`Ctrl+T`) popover card (`BAUPLAN.md` Paket 4.1a).
//!
//! Renders grouped 1-click presets for every entry in `omni_session::BRUSH_ENTITY_PRESETS`
//! (*Source*, *Trigger*, *Empires*, *Bot/Nav*) plus custom `@SolidClass` filter/submit.
//! Zero modal popups (`egui::Window`/`Modal` prohibited).

use egui::{Align, Button, Frame, Layout, Margin, RichText, Stroke, Ui, vec2};
use omni_session::{BRUSH_ENTITY_PRESETS, BrushEntityPreset};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::state::EditorUiState;
use crate::gui::theme;

const CATEGORIES: &[&str] = &["Source", "Trigger", "Empires", "Bot/Nav"];

/// Renders the inline non-modal `Tie to Entity` popover card anchored inside `CentralPanel`.
pub fn draw_tie_entity_popover(
    ui: &mut Ui,
    state: &mut EditorUiState,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let title = if de {
        "An Brush-Entity binden"
    } else {
        "Tie to Brush Entity"
    };
    let hint = if de {
        "Klasse filtern oder eigenen @SolidClass eingeben..."
    } else {
        "Filter class or enter custom @SolidClass..."
    };
    let apply_lbl = if de { "Binden" } else { "Tie" };
    let close_lbl = if de { "Schließen" } else { "Close" };

    Frame::NONE
        .fill(theme::SURFACE_CARD)
        .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            let content_w = 436.0;
            ui.set_width(content_w);

            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(title)
                        .size(13.5)
                        .color(theme::TEXT_TITLE)
                        .strong(),
                );
                ui.label(
                    RichText::new(if de { "Strg+T" } else { "Ctrl+T" })
                        .monospace()
                        .size(10.5)
                        .color(theme::TEXT_SUBTLE),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button(close_lbl).clicked() {
                        state.show_tie_entity_popover = false;
                    }
                });
            });

            ui.add_space(6.0);
            let mut submit_custom = false;
            ui.horizontal(|ui| {
                let edit = ui.add(
                    egui::TextEdit::singleline(&mut state.tie_entity_query)
                        .hint_text(hint)
                        .desired_width(content_w - 86.0),
                );
                let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                let can_custom = !state.tie_entity_query.trim().is_empty();
                if enter && can_custom {
                    submit_custom = true;
                }
                if ui
                    .add_enabled(
                        can_custom,
                        Button::new(RichText::new(apply_lbl).color(theme::PLAY_TEXT).strong())
                            .fill(theme::PLAY_BG)
                            .stroke(Stroke::new(1.0, theme::PLAY_BORDER))
                            .min_size(vec2(72.0, 24.0)),
                    )
                    .clicked()
                {
                    submit_custom = true;
                }
            });

            if submit_custom {
                let cls = state.tie_entity_query.trim().to_owned();
                if !cls.is_empty() {
                    actions.push(UiAction::TieToEntity(cls));
                    state.show_tie_entity_popover = false;
                    state.tie_entity_query.clear();
                    return;
                }
            }

            ui.add_space(6.0);
            ui.separator();
            ui.add_space(4.0);

            let q = state.tie_entity_query.trim().to_lowercase();
            let mut any_shown = false;

            let scroll_h = (ui.available_height() - 4.0).clamp(140.0, 412.0);
            egui::ScrollArea::vertical()
                .id_salt("omni_tie_entity_scroll")
                .max_height(scroll_h)
                .show(ui, |ui| {
                    ui.set_width(content_w - 8.0);
                    for &cat in CATEGORIES {
                        let items: Vec<&BrushEntityPreset> = BRUSH_ENTITY_PRESETS
                            .iter()
                            .filter(|p| {
                                p.category == cat
                                    && (q.is_empty()
                                        || p.classname.to_lowercase().contains(&q)
                                        || p.label_en.to_lowercase().contains(&q)
                                        || p.label_de.to_lowercase().contains(&q))
                            })
                            .collect();
                        if items.is_empty() {
                            continue;
                        }
                        any_shown = true;
                        ui.add_space(4.0);
                        ui.label(RichText::new(cat).size(10.5).color(theme::ACCENT).strong());
                        ui.add_space(2.0);
                        egui::Grid::new(format!("tie_cat_{cat}"))
                            .num_columns(2)
                            .spacing(vec2(6.0, 4.0))
                            .show(ui, |ui| {
                                let col_w = ((content_w - 22.0) * 0.5).floor().max(150.0);
                                for (idx, preset) in items.iter().enumerate() {
                                    let desc = if de { preset.label_de } else { preset.label_en };
                                    let btn = Button::new(
                                        RichText::new(preset.classname)
                                            .monospace()
                                            .size(11.0)
                                            .color(theme::TEXT_TITLE),
                                    )
                                    .fill(theme::SURFACE_INPUT)
                                    .stroke(Stroke::new(1.0, theme::BORDER_INPUT))
                                    .min_size(vec2(col_w, 24.0));
                                    if ui.add(btn).on_hover_text(desc).clicked() {
                                        actions.push(UiAction::TieToEntity(
                                            preset.classname.to_owned(),
                                        ));
                                        state.show_tie_entity_popover = false;
                                        state.tie_entity_query.clear();
                                    }
                                    if idx % 2 == 1 {
                                        ui.end_row();
                                    }
                                }
                                if items.len() % 2 == 1 {
                                    ui.end_row();
                                }
                            });
                    }
                    if !any_shown {
                        let empty = if de {
                            "Keine Vorlage gefunden — Enter bindet die eingegebene Klasse."
                        } else {
                            "No preset match — press Enter to tie as custom class."
                        };
                        ui.label(RichText::new(empty).size(11.0).color(theme::TEXT_MUTED));
                    }
                });
        });
}
