//! Reusable SmartEdit property widgets for Single-Entity, Batch, and Map Properties (`worldspawn`).
//! Supports FGD `choices` (with NF/BE Empires team clarification), `color255` + brightness,
//! Targetname autocomplete + 3D pipette, and a 2D yaw Angle Compass (`glam`/`libm`).

use std::collections::{BTreeMap, BTreeSet};

use egui::{Align, Layout, RichText, Ui, vec2};
use omni_session::{Command, FgdChoice, FgdProperty, Session};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::inspector_42a_state::Inspector42aState;
use crate::gui::inspector_smartedit_widgets::{
    draw_angle_header, draw_angle_pitch_chips, draw_color_channels, draw_color_header,
    draw_targetname_controls,
};
use crate::gui::theme;

const LABEL_COL_W: f32 = 104.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmartEditKind {
    Choices,
    Color255,
    Targetname,
    Angle,
    Text,
}

/// Builds a single undoable `Set` (for 1 target) or `BatchSet` (for 2+ targets).
pub fn commit_props_command(targets: &[String], key: &str, value: String) -> Command {
    let properties = BTreeMap::from([(key.to_owned(), value)]);
    if targets.len() == 1 {
        Command::Set {
            target: targets[0].clone(),
            properties,
            remove: Vec::new(),
        }
    } else {
        Command::BatchSet {
            targets: targets.to_vec(),
            properties,
            remove: Vec::new(),
        }
    }
}

/// Builds a single undoable remove command via `Set` (1 target) or `BatchSet` (2+ targets).
pub fn remove_prop_command(targets: &[String], key: &str) -> Command {
    let remove = vec![key.to_owned()];
    if targets.len() == 1 {
        Command::Set {
            target: targets[0].clone(),
            properties: BTreeMap::new(),
            remove,
        }
    } else {
        Command::BatchSet {
            targets: targets.to_vec(),
            properties: BTreeMap::new(),
            remove,
        }
    }
}

/// Returns sorted, deduplicated non-empty `targetname` (and named entity) candidates from `session`.
pub fn collect_map_targetnames(session: &Session) -> Vec<String> {
    let mut set = BTreeSet::new();
    for ent in &session.map().entities {
        if let Some(tn) = ent.properties.get("targetname").map(String::as_str) {
            let trimmed = tn.trim();
            if !trimmed.is_empty() {
                set.insert(trimmed.to_owned());
            }
        }
        if let Some(name) = ent.name.as_deref() {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                set.insert(trimmed.to_owned());
            }
        }
    }
    set.into_iter().collect()
}

/// Clarifies Empires faction choices with unmistakable `NF` / `BE` team tags for mappers.
pub fn format_choice_label(prop_key: &str, choice: &FgdChoice, de: bool) -> String {
    let key_l = prop_key.to_ascii_lowercase();
    let base = choice.label.trim();
    let base_l = base.to_ascii_lowercase();

    let is_team_key = matches!(
        key_l.as_str(),
        "teamowner"
            | "initialowner"
            | "allowedteams"
            | "skin"
            | "restrictnf"
            | "restrictimp"
            | "beenabled"
            | "nfenabled"
            | "allownf"
            | "allowbe"
            | "cannfcap"
            | "canimpcap"
    );

    let clarified = if !is_team_key {
        base.to_owned()
    } else if base_l.contains("northern faction") && !base_l.contains("(nf)") {
        format!("{base} (NF)")
    } else if base_l.contains("brenodi empire") && !base_l.contains("(be)") {
        format!("{base} (BE)")
    } else if (base_l.contains("both teams") || base_l == "both") && !base_l.contains("nf") {
        if de {
            "Beide Teams (NF + BE)".to_owned()
        } else {
            format!("{base} (NF + BE)")
        }
    } else if matches!(
        key_l.as_str(),
        "restrictnf" | "nfenabled" | "allownf" | "cannfcap"
    ) && !base_l.contains("nf")
        && !base_l.contains("northern")
    {
        format!("{base} (NF)")
    } else if matches!(
        key_l.as_str(),
        "restrictimp" | "beenabled" | "allowbe" | "canimpcap"
    ) && !base_l.contains("be")
        && !base_l.contains("brenodi")
        && !base_l.contains("imp")
    {
        format!("{base} (BE)")
    } else if key_l == "skin" && base_l.contains("northern") && !base_l.contains("(nf)") {
        format!("{base} (NF)")
    } else if (key_l == "skin"
        && (base_l.contains("brenodi") || base_l.contains("imperial"))
        && !base_l.contains("(be)"))
        || (matches!(key_l.as_str(), "teamowner" | "initialowner")
            && base_l.contains("imperial")
            && !base_l.contains("(be)"))
    {
        format!("{base} (BE)")
    } else {
        base.to_owned()
    };

    if clarified.is_empty() {
        choice.value.clone()
    } else {
        format!("{}: {clarified}", choice.value)
    }
}

pub fn classify_smartedit(
    prop_key: &str,
    fgd_prop: Option<&FgdProperty>,
    current_val: &str,
) -> SmartEditKind {
    if let Some(p) = fgd_prop
        && !p.choices.is_empty()
    {
        return SmartEditKind::Choices;
    }
    let key_l = prop_key.to_ascii_lowercase();
    let vt = fgd_prop
        .map(|p| p.value_type.to_ascii_lowercase())
        .unwrap_or_default();
    if vt == "color255"
        || matches!(
            key_l.as_str(),
            "_light" | "_ambient" | "fogcolor" | "fogcolor2" | "rendercolor"
        )
    {
        return SmartEditKind::Color255;
    }
    if vt == "target_destination"
        || matches!(
            key_l.as_str(),
            "target" | "parentname" | "filtername" | "target_entity" | "trigger_target"
        )
    {
        return SmartEditKind::Targetname;
    }
    if vt == "angle" || matches!(key_l.as_str(), "angles" | "movedir") {
        let _ = current_val;
        return SmartEditKind::Angle;
    }
    SmartEditKind::Text
}

/// Renders one labelled SmartEdit field supporting single-entity, batch, and `worldspawn` editing.
#[allow(clippy::too_many_arguments)]
pub fn draw_smartedit_field(
    ui: &mut Ui,
    id_salt: &str,
    lang: Lang,
    i42a: &Inspector42aState,
    label: &str,
    prop_key: &str,
    tooltip: &str,
    fgd_prop: Option<&FgdProperty>,
    buf: &mut String,
    committed_val: &str,
    hint_placeholder: Option<&str>,
    targets: &[String],
    targetnames: &[String],
    actions: &mut Vec<UiAction>,
) {
    let de = lang == Lang::De;
    let total_w = ui.available_width();
    let label_w = if total_w < 290.0 {
        84.0
    } else {
        LABEL_COL_W.min(total_w * 0.36)
    };
    let mut lbl_id = egui::Id::NULL;
    let kind = classify_smartedit(prop_key, fgd_prop, buf);
    ui.horizontal(|ui| {
        lbl_id = ui
            .allocate_ui_with_layout(
                vec2(label_w, 22.0),
                Layout::left_to_right(Align::Center),
                |ui| {
                    ui.set_max_width(label_w);
                    let resp = ui.add(
                        egui::Label::new(RichText::new(label).size(11.0).color(theme::TEXT_MUTED))
                            .truncate(),
                    );
                    let id = resp.id;
                    if !tooltip.is_empty() {
                        resp.on_hover_text(tooltip);
                    }
                    id
                },
            )
            .inner;
        draw_smartedit_primary(
            ui,
            id_salt,
            lbl_id,
            kind,
            prop_key,
            tooltip,
            fgd_prop,
            buf,
            committed_val,
            hint_placeholder,
            targets,
            de,
            label,
            actions,
        );
    });
    draw_smartedit_subrow(
        ui,
        id_salt,
        kind,
        label,
        prop_key,
        buf,
        committed_val,
        targets,
        targetnames,
        i42a,
        de,
        actions,
    );
}

/// Renders the full-width SmartEdit control row paired with an external `lbl_id` (used by the
/// 2-line stacked `All Properties (FGD)` layout so nothing overflows the 316px right Inspector).
#[allow(clippy::too_many_arguments)]
pub fn draw_smartedit_control_only(
    ui: &mut Ui,
    id_salt: &str,
    lbl_id: egui::Id,
    lang: Lang,
    i42a: &Inspector42aState,
    label: &str,
    prop_key: &str,
    tooltip: &str,
    fgd_prop: Option<&FgdProperty>,
    buf: &mut String,
    committed_val: &str,
    hint_placeholder: Option<&str>,
    targets: &[String],
    targetnames: &[String],
    actions: &mut Vec<UiAction>,
) {
    let de = lang == Lang::De;
    let kind = classify_smartedit(prop_key, fgd_prop, buf);
    ui.horizontal(|ui| {
        draw_smartedit_primary(
            ui,
            id_salt,
            lbl_id,
            kind,
            prop_key,
            tooltip,
            fgd_prop,
            buf,
            committed_val,
            hint_placeholder,
            targets,
            de,
            label,
            actions,
        );
    });
    draw_smartedit_subrow(
        ui,
        id_salt,
        kind,
        label,
        prop_key,
        buf,
        committed_val,
        targets,
        targetnames,
        i42a,
        de,
        actions,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_smartedit_primary(
    ui: &mut Ui,
    id_salt: &str,
    lbl_id: egui::Id,
    kind: SmartEditKind,
    prop_key: &str,
    tooltip: &str,
    fgd_prop: Option<&FgdProperty>,
    buf: &mut String,
    committed_val: &str,
    hint_placeholder: Option<&str>,
    targets: &[String],
    de: bool,
    label: &str,
    actions: &mut Vec<UiAction>,
) {
    match kind {
        SmartEditKind::Choices => {
            let choices = fgd_prop.map(|p| p.choices.as_slice()).unwrap_or(&[]);
            draw_choices_combo(
                ui,
                id_salt,
                lbl_id,
                prop_key,
                tooltip,
                choices,
                buf,
                committed_val,
                hint_placeholder,
                targets,
                de,
                actions,
            );
        }
        SmartEditKind::Color255 => {
            draw_color_header(
                ui,
                id_salt,
                lbl_id,
                prop_key,
                tooltip,
                de,
                buf,
                committed_val,
                hint_placeholder,
                targets,
                actions,
            );
        }
        SmartEditKind::Angle => {
            draw_angle_header(
                ui,
                lbl_id,
                label,
                prop_key,
                tooltip,
                buf,
                committed_val,
                hint_placeholder,
                targets,
                de,
                actions,
            );
        }
        SmartEditKind::Targetname | SmartEditKind::Text => {
            let field_w = ui.available_width().max(48.0);
            let mut te = egui::TextEdit::singleline(buf).desired_width(field_w);
            if let Some(ph) = hint_placeholder {
                te = te.hint_text(ph);
            }
            let resp = ui.add(te).labelled_by(lbl_id);
            let resp = if tooltip.is_empty() {
                resp
            } else {
                resp.on_hover_text(tooltip)
            };
            if resp.lost_focus() && *buf != committed_val {
                actions.push(UiAction::ApplyCommands(vec![commit_props_command(
                    targets,
                    prop_key,
                    buf.clone(),
                )]));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_smartedit_subrow(
    ui: &mut Ui,
    id_salt: &str,
    kind: SmartEditKind,
    label: &str,
    prop_key: &str,
    buf: &mut String,
    committed_val: &str,
    targets: &[String],
    targetnames: &[String],
    i42a: &Inspector42aState,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    match kind {
        SmartEditKind::Color255 => {
            draw_color_channels(
                ui,
                id_salt,
                prop_key,
                buf,
                committed_val,
                targets,
                de,
                actions,
            );
        }
        SmartEditKind::Targetname => {
            draw_targetname_controls(
                ui,
                id_salt,
                label,
                prop_key,
                buf,
                committed_val,
                targets,
                targetnames,
                i42a,
                de,
                actions,
            );
        }
        SmartEditKind::Angle => {
            draw_angle_pitch_chips(ui, prop_key, buf, committed_val, targets, de, actions);
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_choices_combo(
    ui: &mut Ui,
    id_salt: &str,
    lbl_id: egui::Id,
    prop_key: &str,
    tooltip: &str,
    choices: &[FgdChoice],
    buf: &mut String,
    committed_val: &str,
    hint_placeholder: Option<&str>,
    targets: &[String],
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let raw_selected = choices
        .iter()
        .find(|c| c.value == *buf)
        .map(|c| format_choice_label(prop_key, c, de))
        .unwrap_or_else(|| {
            if buf.is_empty() {
                if let Some(ph) = hint_placeholder {
                    choices
                        .iter()
                        .find(|c| c.value == ph)
                        .map(|c| format_choice_label(prop_key, c, de))
                        .unwrap_or_else(|| ph.to_owned())
                } else {
                    "-".to_owned()
                }
            } else {
                buf.clone()
            }
        });
    let width = ui.available_width().max(64.0);
    let selected_text = crate::gui::studio_controls::truncate_to_width(
        ui.painter(),
        &raw_selected,
        &egui::FontId::proportional(11.5),
        (width - 28.0).max(36.0),
    );
    let combo = egui::ComboBox::from_id_salt(("smartedit_choice", id_salt, prop_key))
        .width(width)
        .wrap_mode(egui::TextWrapMode::Truncate)
        .selected_text(selected_text)
        .show_ui(ui, |ui| {
            for choice in choices {
                let lbl = format_choice_label(prop_key, choice, de);
                if ui.selectable_label(*buf == choice.value, lbl).clicked() {
                    *buf = choice.value.clone();
                    if *buf != committed_val {
                        actions.push(UiAction::ApplyCommands(vec![commit_props_command(
                            targets,
                            prop_key,
                            buf.clone(),
                        )]));
                    }
                }
            }
        });
    let r = combo.response.labelled_by(lbl_id);
    if !tooltip.is_empty() {
        r.on_hover_text(tooltip);
    }
}
