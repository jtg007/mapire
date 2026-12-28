//! Editable "All Properties (FGD)" table shared by Single Entity Inspector, Batch Inspector,
//! and Map Properties (`worldspawn`).

use std::collections::{BTreeMap, BTreeSet};

use egui::{RichText, Ui};
use omni_session::FgdProperty;

use crate::gui::chrome::UiAction;
use crate::gui::i18n::{Lang, concise_fgd_label};
use crate::gui::inspector_42a_state::Inspector42aState;
use crate::gui::inspector_smartedit::{
    commit_props_command, draw_smartedit_control_only, remove_prop_command,
};
use crate::gui::theme;

/// Renders an editable key/value FGD property table with `Reset`, `X` delete, and `+ Key` add row.
#[allow(clippy::too_many_arguments)]
pub fn draw_props_table(
    ui: &mut Ui,
    id_salt: &str,
    classname: Option<&str>,
    lang: Lang,
    i42a: &Inspector42aState,
    targets: &[String],
    current_props: &BTreeMap<String, String>,
    mixed_keys: &BTreeSet<String>,
    fgd_props: &[FgdProperty],
    excluded_keys: &[&str],
    drafts: &mut BTreeMap<String, String>,
    add_key: &mut String,
    add_val: &mut String,
    targetnames: &[String],
    actions: &mut Vec<UiAction>,
) {
    let de = lang == Lang::De;
    let fgd_map: BTreeMap<String, &FgdProperty> = fgd_props
        .iter()
        .map(|p| (p.name.to_ascii_lowercase(), p))
        .collect();
    let cur_map: BTreeMap<String, (&str, &str)> = current_props
        .iter()
        .map(|(k, v)| (k.to_ascii_lowercase(), (k.as_str(), v.as_str())))
        .collect();
    let mixed_map: BTreeMap<String, &str> = mixed_keys
        .iter()
        .map(|k| (k.to_ascii_lowercase(), k.as_str()))
        .collect();
    let is_excluded = |k: &str| excluded_keys.iter().any(|ex| ex.eq_ignore_ascii_case(k));

    let mut keys: Vec<String> = Vec::new();
    let mut seen_lower = BTreeSet::new();
    for p in fgd_props {
        let lower = p.name.to_ascii_lowercase();
        if !is_excluded(&p.name) && seen_lower.insert(lower.clone()) {
            let canonical = cur_map
                .get(&lower)
                .map(|(k, _)| (*k).to_owned())
                .or_else(|| mixed_map.get(&lower).map(|k| (*k).to_owned()))
                .unwrap_or_else(|| p.name.clone());
            keys.push(canonical);
        }
    }
    for k in current_props.keys().chain(mixed_keys.iter()) {
        if !is_excluded(k) && seen_lower.insert(k.to_ascii_lowercase()) {
            keys.push(k.clone());
        }
    }

    if keys.is_empty() {
        ui.label(
            RichText::new(if de {
                "Keine Eigenschaften"
            } else {
                "No properties"
            })
            .size(11.0)
            .color(theme::TEXT_SUBTLE),
        );
    }

    ui.spacing_mut().item_spacing.y = 4.0;
    for key in &keys {
        let lower = key.to_ascii_lowercase();
        let fgd_prop = fgd_map.get(&lower).copied();
        let is_mixed = mixed_map.contains_key(&lower);
        let cur_entry = cur_map.get(&lower).copied();
        let is_present = cur_entry.is_some() || is_mixed;
        let committed_val = if is_mixed {
            ""
        } else {
            cur_entry.map(|(_, v)| v).unwrap_or("")
        };
        let default_val = fgd_prop
            .and_then(|p| p.default_value.as_deref())
            .unwrap_or("");
        let mut buf = drafts
            .get(key)
            .cloned()
            .unwrap_or_else(|| committed_val.to_owned());

        let clean_label = fgd_prop
            .map(|p| concise_fgd_label(&p.name, &p.display_name, lang))
            .unwrap_or_else(|| concise_fgd_label(key, "", lang));
        let tooltip = build_prop_tooltip(classname, key, fgd_prop, lang);
        let placeholder = if is_mixed {
            Some(if de { "<verschieden>" } else { "<mixed>" })
        } else if !is_present && !default_val.is_empty() {
            Some(default_val)
        } else {
            None
        };

        ui.push_id((id_salt, key), |ui| {
            // Line 1: label + monospace key on left, compact Reset + X on right.
            let mut lbl_id = egui::Id::NULL;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                let max_lbl_w = (ui.available_width() - 68.0).max(72.0);
                ui.allocate_ui_with_layout(
                    egui::vec2(max_lbl_w, 18.0),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.set_max_width(max_lbl_w);
                        let lbl = ui.add(
                            egui::Label::new(
                                RichText::new(&clean_label)
                                    .size(11.0)
                                    .color(theme::TEXT_MUTED),
                            )
                            .truncate(),
                        );
                        lbl_id = lbl.id;
                        if !tooltip.is_empty() {
                            lbl.on_hover_text(&tooltip);
                        }
                        if !clean_label.eq_ignore_ascii_case(key) {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(key)
                                        .monospace()
                                        .size(9.5)
                                        .color(theme::TEXT_SUBTLE),
                                )
                                .truncate(),
                            );
                        }
                    },
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 3.0;
                    let del_resp = ui.add_enabled(
                        is_present,
                        egui::Button::new(RichText::new("X").size(10.0).color(if is_present {
                            theme::ERROR_TEXT
                        } else {
                            theme::TEXT_SUBTLE
                        }))
                        .small(),
                    );
                    if del_resp
                        .on_hover_text(if de {
                            format!("{key} entfernen")
                        } else {
                            format!("Remove {key}")
                        })
                        .clicked()
                    {
                        drafts.remove(key);
                        actions.push(UiAction::ApplyCommands(vec![remove_prop_command(
                            targets, key,
                        )]));
                    }

                    let differs = if default_val.is_empty() {
                        is_present
                    } else {
                        is_mixed || committed_val != default_val
                    };
                    let rst_resp = ui.add_enabled(
                        differs,
                        egui::Button::new(RichText::new("Reset").size(10.0)).small(),
                    );
                    if rst_resp
                        .on_hover_text(if de {
                            format!("Auf Standardwert zurücksetzen ({key})")
                        } else {
                            format!("Reset {key} to default value")
                        })
                        .clicked()
                    {
                        if default_val.is_empty() {
                            drafts.remove(key);
                            actions.push(UiAction::ApplyCommands(vec![remove_prop_command(
                                targets, key,
                            )]));
                        } else {
                            drafts.insert(key.clone(), default_val.to_owned());
                            actions.push(UiAction::ApplyCommands(vec![commit_props_command(
                                targets,
                                key,
                                default_val.to_owned(),
                            )]));
                        }
                    }
                });
            });
            // Line 2: full-width SmartEdit control row.
            draw_smartedit_control_only(
                ui,
                id_salt,
                lbl_id,
                lang,
                i42a,
                &clean_label,
                key,
                &tooltip,
                fgd_prop,
                &mut buf,
                committed_val,
                placeholder,
                targets,
                targetnames,
                actions,
            );
            drafts.insert(key.clone(), buf);
            ui.separator();
        });
    }

    draw_add_key_row(
        ui, id_salt, lang, targets, drafts, add_key, add_val, actions,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_add_key_row(
    ui: &mut Ui,
    id_salt: &str,
    lang: Lang,
    targets: &[String],
    drafts: &mut BTreeMap<String, String>,
    add_key: &mut String,
    add_val: &mut String,
    actions: &mut Vec<UiAction>,
) {
    let de = lang == Lang::De;
    let header = if de { "+ Key hinzufügen" } else { "+ Add key" };
    ui.push_id((id_salt, "add_key_row"), |ui| {
        ui.label(
            RichText::new(header)
                .size(10.5)
                .color(theme::TEXT_MUTED)
                .strong(),
        );
        ui.horizontal(|ui| {
            let k_lbl = ui
                .add(egui::Label::new(
                    RichText::new("Key").size(10.0).color(theme::TEXT_SUBTLE),
                ))
                .id;
            let k_resp = ui
                .add(
                    egui::TextEdit::singleline(add_key)
                        .hint_text("key")
                        .desired_width(68.0),
                )
                .labelled_by(k_lbl);
            if k_resp.gained_focus() {
                k_resp.scroll_to_me(None);
            }

            let v_lbl = ui
                .add(egui::Label::new(
                    RichText::new(if de { "Wert" } else { "Value" })
                        .size(10.0)
                        .color(theme::TEXT_SUBTLE),
                ))
                .id;
            let vw = (ui.available_width() - 30.0).max(40.0);
            let v_resp = ui
                .add(
                    egui::TextEdit::singleline(add_val)
                        .hint_text(if de { "wert" } else { "value" })
                        .desired_width(vw),
                )
                .labelled_by(v_lbl);
            if v_resp.gained_focus() {
                v_resp.scroll_to_me(None);
            }

            let trimmed = add_key.trim().to_owned();
            let add_btn = ui.add_enabled(
                !trimmed.is_empty(),
                egui::Button::new(RichText::new("+").strong()),
            );
            let enter_submit = v_resp.lost_focus()
                && ui.input(|i| i.key_pressed(egui::Key::Enter))
                && !trimmed.is_empty();
            if add_btn
                .on_hover_text(if de { "Key hinzufügen" } else { "Add key" })
                .clicked()
                || enter_submit
            {
                drafts.insert(trimmed.clone(), add_val.clone());
                actions.push(UiAction::ApplyCommands(vec![commit_props_command(
                    targets,
                    &trimmed,
                    add_val.clone(),
                )]));
                add_key.clear();
                add_val.clear();
            }
        });
    });
}

fn build_prop_tooltip(
    classname: Option<&str>,
    key: &str,
    fgd_prop: Option<&FgdProperty>,
    lang: Lang,
) -> String {
    let (disp, desc) = fgd_prop
        .map(|p| (p.display_name.as_str(), p.description.as_str()))
        .unwrap_or(("", ""));
    crate::gui::help_tips::fgd_property_tooltip(classname, key, disp, desc, lang)
}
