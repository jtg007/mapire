//! Contextual UI widgets for Smart Prop Companions ("Prop-Zubehör"):
//! - Optional `Auto-Zubehör` toggle + quick-preset chips inside the `Entity (E) -> Props` picker.
//! - Contextual `Zubehör` card inside the Entity Inspector for selected props (shows linked
//!   lights/sprites/sounds, toggle "Mitbewegen", "Alle wählen", or 1-click "+ Zubehör hinzufügen").

use egui::{Color32, CornerRadius, RichText, Stroke, Ui, vec2};
use glam::DVec3;
use omni_session::{Entity, Session};
use omni_view::{entity_model_lookup_key, parse_source_angles};

use crate::gui::chrome::UiAction;
use crate::gui::host_models::collect_entity_model_bounds;
use crate::gui::i18n::Lang;
use crate::gui::inspector_cards::draw_card_eyebrow;
use crate::gui::prop_companions::{
    PropCompanionPreset, build_prop_companion_commands, count_linked_companions, detect_prop_kind,
    preview_companion_summary,
};
use crate::gui::state::EditorUiState;
use crate::gui::studio_controls::{
    CHIP_ACTIVE_BG, CHIP_ACTIVE_BORDER, CHIP_ACTIVE_TEXT, WELL_BG, WELL_BORDER,
};
use crate::gui::theme;

/// Draws the optional `Auto-Zubehör` toggle and quick-preset chips inside the Prop Picker.
/// Returns `true` if layout height was consumed (always compact, ~52–64 px).
pub(crate) fn draw_prop_companion_picker_strip(ui: &mut Ui, state: &mut EditorUiState) {
    let de = state.lang == Lang::De;
    egui::Frame::new()
        .fill(WELL_BG)
        .stroke(Stroke::new(1.0, WELL_BORDER))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(egui::Margin::symmetric(7, 5))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 3.0;
            ui.horizontal(|ui| {
                let lbl = if de {
                    "Auto-Zubehör"
                } else {
                    "Auto-Companions"
                };
                ui.checkbox(
                    &mut state.prop_auto_companions,
                    RichText::new(lbl)
                        .size(11.0)
                        .color(theme::TEXT_TITLE)
                        .strong(),
                )
                .on_hover_text(if de {
                    "Optional: Lampen automatisch mit Licht & Schein, Generatoren mit Ton oder Ressourcenpunkte mit Logik setzen."
                } else {
                    "Optional: auto-attach lights/glow to lamps, audio loops to machines, or logic to resource nodes when placing."
                });
            });
            if state.prop_auto_companions {
                draw_preset_chip_row(ui, &mut state.prop_companion_preset, state.lang);
            }
            let summary = preview_companion_summary(
                &state.active_prop_model,
                state.prop_companion_preset,
                state.prop_auto_companions,
                state.lang,
            );
            ui.label(
                RichText::new(summary)
                    .size(10.0)
                    .color(if state.prop_auto_companions {
                        theme::TEXT_MUTED
                    } else {
                        theme::TEXT_SUBTLE
                    }),
            );
        });
}

/// Draws the contextual `Zubehör` card in the right Entity Inspector when a point prop is selected.
pub(crate) fn draw_inspector_prop_companion_card(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    entity: &Entity,
    actions: &mut Vec<UiAction>,
) {
    if entity.is_brush_entity() || entity.origin().is_none() {
        return;
    }
    let low_cls = entity.classname.to_ascii_lowercase();
    if !low_cls.starts_with("prop_") && low_cls != "emp_resource_point_prop" {
        return;
    }

    let de = state.lang == Lang::De;
    let hidden = crate::gui::studio_42b_state::effective_hidden_ids(session, &state.studio_42b);
    let linked = count_linked_companions(session, &hidden);
    let model = entity
        .properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("model"))
        .map(|(_, v)| v.as_str())
        .unwrap_or("");

    theme::studio_card_frame().show(ui, |ui| {
        let count_tag = if linked.is_empty() {
            "OPTIONAL".to_owned()
        } else {
            format!("{} {}", linked.len(), if de { "VERBUNDEN" } else { "LINKED" })
        };
        draw_card_eyebrow(
            ui,
            if de { "ZUBEHÖR" } else { "COMPANIONS" },
            &count_tag,
        );
        ui.add_space(5.0);
        ui.spacing_mut().item_spacing.y = 5.0;

        if !linked.is_empty() {
            let names: Vec<&str> = linked.iter().map(|(_, c)| c.as_str()).take(4).collect();
            let more = linked.len().saturating_sub(names.len());
            let list_txt = if more > 0 {
                format!("{} (+{more})", names.join(", "))
            } else {
                names.join(", ")
            };
            ui.label(RichText::new(list_txt).size(10.5).color(theme::TEXT_MUTED));

            ui.horizontal(|ui| {
                ui.checkbox(
                    &mut state.link_prop_companions,
                    RichText::new(if de {
                        "Mitbewegen & drehen"
                    } else {
                        "Move & rotate together"
                    })
                    .size(11.0)
                    .color(theme::TEXT),
                )
                .on_hover_text(if de {
                    "Verbundene Lichter, Effekte und Sounds beim Verschieben, Drehen, Erden und Löschen automatisch mitnehmen."
                } else {
                    "Move, rotate, ground, duplicate, and delete linked lights/effects/sounds together with this prop."
                });
            });

            let sel_together_lbl = if de {
                "Prop + Zubehör zusammen wählen"
            } else {
                "Select prop + companions"
            };
            if ui
                .small_button(sel_together_lbl)
                .on_hover_text(if de {
                    "Wählt dieses Modell zusammen mit allen zugehörigen Lichtern, Effekten und Sounds aus."
                } else {
                    "Selects this prop together with all of its linked lights, glows, and sounds."
                })
                .clicked()
            {
                let mut ids = vec![entity.id.clone()];
                ids.extend(linked.into_iter().map(|(id, _)| id));
                actions.push(UiAction::SelectIds(ids));
            }
        } else {
            draw_preset_chip_row(ui, &mut state.prop_companion_preset, state.lang);
            let auto_known = detect_prop_kind(model).is_some();
            let effective_preset = if state.prop_companion_preset == PropCompanionPreset::Auto
                && !auto_known
            {
                PropCompanionPreset::WarmLight
            } else {
                state.prop_companion_preset
            };
            let btn_lbl = if state.prop_companion_preset == PropCompanionPreset::Auto && auto_known
            {
                let desc = preview_companion_summary(model, PropCompanionPreset::Auto, true, state.lang);
                format!("+ {desc}")
            } else {
                let desc = preview_companion_summary(model, effective_preset, true, state.lang);
                format!("+ {desc}")
            };
            let add_tip = if de {
                "Fügt das gewählte Licht-, Feuer- oder Sound-Zubehör passend am Modell ein (1 Schritt Rückgängig)."
            } else {
                "Attaches the chosen light, fire, or ambient sound setup right onto this prop (1-step Undo)."
            };
            if ui
                .button(RichText::new(btn_lbl).size(11.0))
                .on_hover_text(add_tip)
                .clicked()
                && let Some(origin) = entity.origin()
            {
                let angles = parse_source_angles(&entity.properties);
                let bounds_map = collect_entity_model_bounds(session.map());
                let key = entity_model_lookup_key(entity);
                let bounds = bounds_map.get(&key).copied();
                let next_cap = crate::gui::prop_quick_actions::next_capture_point_number(session);
                let cmds = build_prop_companion_commands(
                    model,
                    origin,
                    angles,
                    DVec3::Z,
                    bounds,
                    effective_preset,
                    next_cap,
                );
                if !cmds.is_empty() {
                    actions.push(UiAction::ApplyCommands(cmds));
                }
            }
        }
    });
}

fn draw_preset_chip_row(ui: &mut Ui, preset: &mut PropCompanionPreset, lang: Lang) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
        for &p in PropCompanionPreset::ALL {
            let active = *preset == p;
            let (bg, border, fg) = if active {
                (CHIP_ACTIVE_BG, CHIP_ACTIVE_BORDER, CHIP_ACTIVE_TEXT)
            } else {
                (
                    Color32::from_rgb(0x1E, 0x22, 0x2B),
                    Color32::from_rgb(0x2B, 0x31, 0x3E),
                    theme::TEXT_MUTED,
                )
            };
            let lbl = p.short_label(lang);
            let btn_resp = ui.add(
                egui::Button::new(RichText::new(lbl).size(10.0).color(fg))
                    .fill(bg)
                    .stroke(Stroke::new(1.0, border))
                    .corner_radius(CornerRadius::same(4))
                    .min_size(vec2(0.0, 19.0)),
            );
            let resp = if p == PropCompanionPreset::Auto {
                btn_resp.on_hover_text(if lang == Lang::De {
                    "Automatische Erkennung: Ergänzt bei Laternen, Scheinwerfern, Generatoren, Rohstoffpunkten und Flaggen automatisch passendes Licht, Ton oder Zonen."
                } else {
                    "Auto-detect: Automatically pairs lampposts, floodlights, generators, resource nodes, and flags with matching lights, sounds, or zones."
                })
            } else {
                crate::gui::help_tips::with_help_tip(btn_resp, ui, lbl)
            };
            if resp.clicked() {
                *preset = p;
            }
        }
    });
}
