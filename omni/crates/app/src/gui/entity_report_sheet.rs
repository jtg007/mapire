//! Non-modal inline `Entity Report` card and inline `light_dynamic -> light_spot + env_sprite`
//! confirmation banner anchored inside `CentralPanel`. Zero modal popups (`egui::Window`/`Modal`).

use std::collections::BTreeMap;

use egui::{
    Align, Align2, CornerRadius, FontId, Frame, Layout, Margin, Rect, RichText, Role, Sense,
    Stroke, Ui, WidgetInfo, pos2, vec2,
};
use omni_session::{Command, Entity, Session, is_non_edict_class};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::inspector_42a_state::{EdictFilterMode, EntitySortMode};
use crate::gui::map_properties_sheet::draw_map_properties_sheet;
use crate::gui::state::EditorUiState;
use crate::gui::theme;

/// Single entry point called from `chrome.rs::draw_central_viewport_host` to keep `chrome.rs` tiny.
pub fn draw_central_42a_sheets(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    if state.inspector_42a.map_properties_open {
        let card_w = 396.0_f32.min((panel_rect.width() - 24.0).max(280.0));
        let max_h = (panel_rect.height() - 120.0).max(200.0);
        egui::Area::new(egui::Id::unique("omni_map_properties_sheet"))
            .fixed_pos(pos2(panel_rect.left() + 12.0, panel_rect.top() + 48.0))
            .order(egui::Order::Foreground)
            .fade_in(false)
            .show(ctx, |ui| {
                ui.set_max_width(card_w);
                ui.set_max_height(max_h);
                draw_map_properties_sheet(ui, state, session, actions);
            });
    }

    if state.inspector_42a.entity_report_open {
        let card_w = 540.0_f32.min((panel_rect.width() - 24.0).max(300.0));
        let max_h = (panel_rect.height() - 96.0).max(220.0);
        egui::Area::new(egui::Id::unique("omni_entity_report_sheet"))
            .fixed_pos(pos2(panel_rect.left() + 12.0, panel_rect.top() + 48.0))
            .order(egui::Order::Foreground)
            .fade_in(false)
            .show(ctx, |ui| {
                ui.set_max_width(card_w);
                ui.set_max_height(max_h);
                draw_entity_report_sheet(ui, state, session, actions);
            });
    } else if state.inspector_42a.dynamic_light_prompt.is_some() {
        let card_w = 420.0_f32.min((panel_rect.width() - 24.0).max(280.0));
        let cx = (panel_rect.center().x - card_w * 0.5).max(panel_rect.left() + 12.0);
        egui::Area::new(egui::Id::unique("omni_dynamic_light_prompt"))
            .fixed_pos(pos2(cx, panel_rect.top() + 56.0))
            .order(egui::Order::Foreground)
            .fade_in(false)
            .show(ctx, |ui| {
                ui.set_max_width(card_w);
                draw_dynamic_light_prompt_card(ui, state, session, actions);
            });
    }
    crate::gui::io_editor_sheet::draw_central_42b_sheets(ctx, panel_rect, state, session, actions);
    crate::gui::instance_prefab_ui::draw_central_43a_sheets(
        ctx, panel_rect, state, session, actions,
    );
}

/// Draws the anchored inline non-modal `Entity Report` card inside `CentralPanel`.
pub fn draw_entity_report_sheet(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let filtered = filter_and_sort_entities(session, &state.inspector_42a.report_filter);
    let filtered_ids: Vec<String> = filtered.iter().map(|e| e.id.clone()).collect();
    let edict_count = filtered
        .iter()
        .filter(|e| !is_non_edict_class(&e.classname))
        .count();
    let dyn_ids: Vec<String> = filtered
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("light_dynamic"))
        .map(|e| e.id.clone())
        .collect();

    Frame::NONE
        .fill(theme::SURFACE_CARD)
        .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            let content_w = 516.0_f32.min((ui.available_width()).max(280.0));
            ui.set_width(content_w);
            ui.spacing_mut().item_spacing.y = 5.0;

            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(if de {
                        "Entity-Bericht"
                    } else {
                        "Entity Report"
                    })
                    .size(13.5)
                    .color(theme::TEXT_TITLE)
                    .strong(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button(if de { "Schließen" } else { "Close" }).clicked() {
                        state.inspector_42a.entity_report_open = false;
                    }
                });
            });

            if state.inspector_42a.dynamic_light_prompt.is_some() {
                draw_dynamic_light_prompt_card(ui, state, session, actions);
            }

            draw_filter_bar(ui, state, de);

            let summary = if de {
                format!(
                    "{} Entities  |  {} Edicts  |  {} light_dynamic",
                    filtered.len(),
                    edict_count,
                    dyn_ids.len()
                )
            } else {
                format!(
                    "{} entities  |  {} edicts  |  {} light_dynamic",
                    filtered.len(),
                    edict_count,
                    dyn_ids.len()
                )
            };
            ui.label(
                RichText::new(summary)
                    .monospace()
                    .size(10.5)
                    .color(theme::ACCENT),
            );

            let list_h = (ui.available_height() - 88.0).clamp(100.0, 260.0);
            Frame::NONE
                .fill(theme::SURFACE_INPUT)
                .stroke(Stroke::new(1.0, theme::BORDER_INPUT))
                .corner_radius(theme::RADIUS_SM)
                .inner_margin(Margin::same(2))
                .show(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("omni_entity_report_scroll")
                        .max_height(list_h)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.spacing_mut().item_spacing.y = 1.0;
                            if filtered.is_empty() {
                                ui.label(
                                    RichText::new(if de { "Keine Treffer" } else { "No matches" })
                                        .size(11.0)
                                        .color(theme::TEXT_SUBTLE),
                                );
                            }
                            for ent in &filtered {
                                if entity_report_row(ui, ent).clicked() {
                                    actions.push(UiAction::SelectIds(vec![ent.id.clone()]));
                                    actions.push(UiAction::FrameSelection);
                                }
                            }
                        });
                });

            draw_mass_edit_bar(ui, state, &filtered_ids, &dyn_ids, de, actions);
        });
}

/// Inline non-modal confirmation banner for converting `light_dynamic` -> `light_spot`.
pub fn draw_dynamic_light_prompt_card(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    let Some(prompt) = state.inspector_42a.dynamic_light_prompt.as_mut() else {
        return;
    };
    let de = state.lang == Lang::De;
    let preview =
        session.preview_dynamic_light_conversion(&prompt.targets, prompt.with_glow_sprite);
    let mut confirm = false;
    let mut cancel = false;

    Frame::NONE
        .fill(theme::SURFACE_CARD)
        .stroke(Stroke::new(1.5, theme::WARN))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 5.0;
            ui.label(
                RichText::new(if de {
                    "light_dynamic -> light_spot konvertieren"
                } else {
                    "Convert light_dynamic -> light_spot"
                })
                .size(12.5)
                .color(theme::TEXT_TITLE)
                .strong(),
            );
            let detail = if de {
                format!(
                    "{} Licht(er) und {} I/O-Verbindung(en) werden in 1 Undo-Schritt umgestellt.",
                    preview.light_ids.len(),
                    preview.affected_io_count
                )
            } else {
                format!(
                    "{} light(s) and {} I/O connection(s) will be rewritten in 1 undo step.",
                    preview.light_ids.len(),
                    preview.affected_io_count
                )
            };
            ui.label(RichText::new(detail).size(11.0).color(theme::TEXT));
            let glow_lbl = if de {
                "Mit env_sprite-Glow"
            } else {
                "With env_sprite glow"
            };
            ui.checkbox(&mut prompt.with_glow_sprite, glow_lbl);
            ui.horizontal(|ui| {
                let can_run = !preview.light_ids.is_empty();
                let ok_lbl = if de { "Konvertieren" } else { "Convert" };
                if ui.add_enabled(can_run, egui::Button::new(ok_lbl)).clicked() {
                    confirm = true;
                }
                let cancel_lbl = if de { "Abbrechen" } else { "Cancel" };
                if ui.button(cancel_lbl).clicked() {
                    cancel = true;
                }
            });
        });

    if confirm {
        let targets = prompt.targets.clone();
        let with_glow_sprite = prompt.with_glow_sprite;
        actions.push(UiAction::ConfirmDynamicLightConvert {
            targets,
            with_glow_sprite,
        });
    } else if cancel {
        state.inspector_42a.dynamic_light_prompt = None;
    }
}

fn draw_filter_bar(ui: &mut Ui, state: &mut EditorUiState, de: bool) {
    let f = &mut state.inspector_42a.report_filter;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let q_lbl = ui
            .add(egui::Label::new(
                RichText::new(if de { "Suche" } else { "Search" })
                    .size(10.0)
                    .color(theme::TEXT_MUTED),
            ))
            .id;
        ui.add(egui::TextEdit::singleline(&mut f.query).desired_width(120.0))
            .labelled_by(q_lbl);

        let k_lbl = ui
            .add(egui::Label::new(
                RichText::new("Key").size(10.0).color(theme::TEXT_MUTED),
            ))
            .id;
        ui.add(egui::TextEdit::singleline(&mut f.key_filter).desired_width(92.0))
            .labelled_by(k_lbl);

        let v_lbl = ui
            .add(egui::Label::new(
                RichText::new(if de { "Wert" } else { "Value" })
                    .size(10.0)
                    .color(theme::TEXT_MUTED),
            ))
            .id;
        ui.add(egui::TextEdit::singleline(&mut f.value_filter).desired_width(92.0))
            .labelled_by(v_lbl);
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        for (mode, lbl) in [
            (EdictFilterMode::All, if de { "Alle" } else { "All" }),
            (EdictFilterMode::EdictsOnly, "Edicts"),
            (EdictFilterMode::ZeroEdictOnly, "0-Edict"),
            (EdictFilterMode::DynamicLightsOnly, "light_dynamic"),
        ] {
            if filter_chip(ui, lbl, f.edict_mode == mode).clicked() {
                f.edict_mode = mode;
            }
        }
        ui.separator();
        ui.label(RichText::new("Sort:").size(10.0).color(theme::TEXT_SUBTLE));
        for (mode, lbl) in [
            (EntitySortMode::Edicts, "Edicts"),
            (EntitySortMode::Class, if de { "Klasse" } else { "Class" }),
            (EntitySortMode::Name, "Name"),
        ] {
            if filter_chip(ui, lbl, f.sort_mode == mode).clicked() {
                f.sort_mode = mode;
            }
        }
    });
}

fn draw_mass_edit_bar(
    ui: &mut Ui,
    state: &mut EditorUiState,
    filtered_ids: &[String],
    dyn_ids: &[String],
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let has_filtered = !filtered_ids.is_empty();
    let f = &mut state.inspector_42a.report_filter;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let sel_lbl = if de {
            "Gefilterte auswählen"
        } else {
            "Select filtered"
        };
        let sel_btn = ui.add_enabled(has_filtered, egui::Button::new(sel_lbl));
        if crate::gui::help_tips::with_help_tip(sel_btn, ui, sel_lbl).clicked() {
            actions.push(UiAction::SelectIds(filtered_ids.to_vec()));
        }
        let del_lbl = if de { "Löschen" } else { "Delete" };
        let del_tip = if de {
            format!(
                "Achtung: Löscht alle {} aktuell gefilterten Objekte auf einmal (Strg+Z macht es rückgängig).",
                filtered_ids.len()
            )
        } else {
            format!(
                "Warning: Deletes all {} currently filtered objects at once (Ctrl+Z undoes).",
                filtered_ids.len()
            )
        };
        if ui
            .add_enabled(has_filtered, egui::Button::new(del_lbl))
            .on_hover_text(&del_tip)
            .on_disabled_hover_text(&del_tip)
            .clicked()
        {
            let cmds: Vec<Command> = filtered_ids
                .iter()
                .map(|id| Command::Delete { target: id.clone() })
                .collect();
            actions.push(UiAction::ApplyCommands(cmds));
        }
        let dyn_btn = ui.add_enabled(
            !dyn_ids.is_empty(),
            egui::Button::new("light_dynamic -> light_spot"),
        );
        if crate::gui::help_tips::with_help_tip(dyn_btn, ui, "light_dynamic -> light_spot")
            .clicked()
        {
            actions.push(UiAction::PromptDynamicLightConvert(dyn_ids.to_vec()));
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let bk_lbl = ui
            .add(egui::Label::new(
                RichText::new(if de { "Batch-Key" } else { "Batch key" })
                    .size(10.0)
                    .color(theme::TEXT_MUTED),
            ))
            .id;
        ui.add(egui::TextEdit::singleline(&mut f.batch_key).desired_width(104.0))
            .labelled_by(bk_lbl);

        let bv_lbl = ui
            .add(egui::Label::new(
                RichText::new(if de { "Batch-Wert" } else { "Batch value" })
                    .size(10.0)
                    .color(theme::TEXT_MUTED),
            ))
            .id;
        ui.add(egui::TextEdit::singleline(&mut f.batch_value).desired_width(104.0))
            .labelled_by(bv_lbl);

        let key = f.batch_key.trim().to_owned();
        let can_apply = has_filtered && !key.is_empty();
        let set_lbl = if de { "Setzen" } else { "Set" };
        if crate::gui::help_tips::with_help_tip(
            ui.add_enabled(can_apply, egui::Button::new(set_lbl)),
            ui,
            set_lbl,
        )
        .clicked()
        {
            actions.push(UiAction::ApplyCommands(vec![Command::BatchSet {
                targets: filtered_ids.to_vec(),
                properties: BTreeMap::from([(key.clone(), f.batch_value.clone())]),
                remove: Vec::new(),
            }]));
        }
        let rem_lbl = if de { "Entfernen" } else { "Remove" };
        let rem_tip = if de {
            "Löscht diesen Eigenschafts-Schlüssel in 1 Schritt von allen aktuell gefilterten Objekten."
        } else {
            "Removes this property key from all currently filtered objects in 1 undo step."
        };
        if ui
            .add_enabled(can_apply, egui::Button::new(rem_lbl))
            .on_hover_text(rem_tip)
            .on_disabled_hover_text(rem_tip)
            .clicked()
        {
            actions.push(UiAction::ApplyCommands(vec![Command::BatchSet {
                targets: filtered_ids.to_vec(),
                properties: BTreeMap::new(),
                remove: vec![key],
            }]));
        }
    });
}

fn filter_chip(ui: &mut Ui, label: &str, active: bool) -> egui::Response {
    let btn = egui::Button::new(RichText::new(label).size(10.0).color(if active {
        theme::PLAY_TEXT
    } else {
        theme::TEXT_MUTED
    }))
    .fill(if active {
        theme::PLAY_BG
    } else {
        theme::SURFACE_INPUT
    })
    .stroke(Stroke::new(
        1.0,
        if active {
            theme::PLAY_BORDER
        } else {
            theme::BORDER_INPUT
        },
    ))
    .small();
    crate::gui::help_tips::with_help_tip(ui.add(btn), ui, label)
}

fn entity_report_row(ui: &mut Ui, ent: &Entity) -> egui::Response {
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 22.0), Sense::click());
    let name = ent
        .properties
        .get("targetname")
        .filter(|s| !s.is_empty())
        .map(String::as_str)
        .or_else(|| ent.name.as_deref().filter(|s| !s.is_empty()))
        .unwrap_or(&ent.id);
    let badge = if is_non_edict_class(&ent.classname) {
        "0 Edict"
    } else {
        "1 Edict"
    };
    let accessible = format!("{} {name} {badge}", ent.classname);
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, &accessible));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        if resp.hovered() {
            p.rect_filled(rect, CornerRadius::same(2), theme::SURFACE_HOVER);
        }
        let cls_font = FontId::monospace(10.0);
        let cls_text =
            crate::gui::studio_controls::truncate_to_width(p, &ent.classname, &cls_font, 172.0);
        p.text(
            pos2(rect.left() + 6.0, rect.center().y),
            Align2::LEFT_CENTER,
            cls_text,
            cls_font,
            theme::ACCENT,
        );
        let name_font = FontId::proportional(10.5);
        let name_max_w = (rect.width() - 186.0 - 58.0).max(48.0);
        let name_text =
            crate::gui::studio_controls::truncate_to_width(p, name, &name_font, name_max_w);
        p.text(
            pos2(rect.left() + 186.0, rect.center().y),
            Align2::LEFT_CENTER,
            name_text,
            name_font,
            theme::TEXT,
        );
        let badge_col = if is_non_edict_class(&ent.classname) {
            theme::SUCCESS
        } else if ent.classname.eq_ignore_ascii_case("light_dynamic") {
            theme::WARN
        } else {
            theme::TEXT_MUTED
        };
        p.text(
            pos2(rect.right() - 6.0, rect.center().y),
            Align2::RIGHT_CENTER,
            badge,
            FontId::monospace(9.5),
            badge_col,
        );
    }
    resp
}

pub fn filter_and_sort_entities<'a>(
    session: &'a Session,
    f: &crate::gui::inspector_42a_state::EntityReportFilter,
) -> Vec<&'a Entity> {
    let q = f.query.trim().to_ascii_lowercase();
    let kf = f.key_filter.trim().to_ascii_lowercase();
    let vf = f.value_filter.trim().to_ascii_lowercase();

    let mut out: Vec<&Entity> = session
        .map()
        .entities
        .iter()
        .filter(|e| match f.edict_mode {
            EdictFilterMode::All => true,
            EdictFilterMode::EdictsOnly => !is_non_edict_class(&e.classname),
            EdictFilterMode::ZeroEdictOnly => is_non_edict_class(&e.classname),
            EdictFilterMode::DynamicLightsOnly => e.classname.eq_ignore_ascii_case("light_dynamic"),
        })
        .filter(|e| {
            if q.is_empty() {
                return true;
            }
            let name = e.name.as_deref().unwrap_or("");
            let tn = e
                .properties
                .get("targetname")
                .map(String::as_str)
                .unwrap_or("");
            e.classname.to_ascii_lowercase().contains(&q)
                || name.to_ascii_lowercase().contains(&q)
                || tn.to_ascii_lowercase().contains(&q)
                || e.id.to_ascii_lowercase().contains(&q)
        })
        .filter(|e| {
            if kf.is_empty() && vf.is_empty() {
                return true;
            }
            e.properties.iter().any(|(k, v)| {
                let k_ok = kf.is_empty() || k.to_ascii_lowercase().contains(&kf);
                let v_ok = vf.is_empty() || v.to_ascii_lowercase().contains(&vf);
                k_ok && v_ok
            })
        })
        .collect();

    let ent_name = |e: &Entity| -> String {
        e.properties
            .get("targetname")
            .filter(|s| !s.is_empty())
            .cloned()
            .or_else(|| e.name.clone())
            .unwrap_or_else(|| e.id.clone())
            .to_ascii_lowercase()
    };
    match f.sort_mode {
        EntitySortMode::Edicts => out.sort_by_key(|e| {
            let rank = if e.classname.eq_ignore_ascii_case("light_dynamic") {
                0
            } else if !is_non_edict_class(&e.classname) {
                1
            } else {
                2
            };
            (rank, e.classname.to_ascii_lowercase(), ent_name(e))
        }),
        EntitySortMode::Class => {
            out.sort_by_key(|e| (e.classname.to_ascii_lowercase(), ent_name(e)));
        }
        EntitySortMode::Name => {
            out.sort_by_key(|e| (ent_name(e), e.classname.to_ascii_lowercase()));
        }
    }
    out
}
