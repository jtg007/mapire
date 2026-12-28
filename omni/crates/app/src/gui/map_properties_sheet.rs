//! Non-modal inline `Map Properties` (`worldspawn`) card anchored inside `CentralPanel`.
//! Zero modal popups (`egui::Window`/`Modal` prohibited) and zero rest-chrome budget cost.

use std::collections::BTreeSet;

use egui::{Align, Frame, Layout, Margin, RichText, Stroke, Ui};
use omni_session::{Command, FgdProperty, RESIZE_RANGE, Session};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::inspector_all_props::draw_props_table;
use crate::gui::inspector_smartedit::collect_map_targetnames;
use crate::gui::landscape_sheet::{caption, slider_row};
use crate::gui::state::EditorUiState;
use crate::gui::tactics_sym_widgets::cta_button;
use crate::gui::theme;

const PRIORITY_WORLD_KEYS: &[&str] = &[
    "message",
    "skyname",
    "detailmaterial",
    "detailvbsp",
    "maxpropscreenwidth",
    "minpropscreenwidth",
    "coldworld",
    "chaptertitle",
    "startdark",
    "gametitle",
];

/// Draws the anchored inline non-modal `Map Properties` (`worldspawn`) sheet inside `CentralPanel`.
pub fn draw_map_properties_sheet(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let rev = session.revision();
    let world_props = &session.map().world_properties;
    if !ui.ctx().egui_is_using_pointer() && state.inspector_42a.world_draft_rev != rev {
        state.inspector_42a.world_draft_rev = rev;
        state.inspector_42a.world_drafts = world_props.clone();
        let bounds = session.map().blocks.iter().filter_map(|b| b.bounds().ok());
        let (lo, hi) = bounds.fold((f64::MAX, f64::MIN), |(lo, hi), b| {
            (lo.min(b.min.x), hi.max(b.max.x))
        });
        state.inspector_42a.map_span_hu = (hi - lo).max(0.0);
        state.inspector_42a.map_size_percent = 100.0;
    }

    let fgd_props = ordered_worldspawn_props(session);
    let targetnames = collect_map_targetnames(session);
    let targets = vec!["world".to_owned()];
    let mixed = BTreeSet::new();
    let i42a_snapshot = state.inspector_42a.clone();

    Frame::NONE
        .fill(theme::SURFACE_CARD)
        .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            let content_w = 376.0;
            ui.set_width(content_w);
            ui.spacing_mut().item_spacing.y = 4.0;

            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(if de {
                        "Karten-Eigenschaften"
                    } else {
                        "Map Properties"
                    })
                    .size(13.5)
                    .color(theme::TEXT_TITLE)
                    .strong(),
                );
                ui.label(
                    RichText::new("worldspawn")
                        .monospace()
                        .size(10.0)
                        .color(theme::ACCENT),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button(if de { "Schließen" } else { "Close" }).clicked() {
                        state.inspector_42a.map_properties_open = false;
                    }
                });
            });
            ui.separator();

            let max_h = (ui.available_height() - 4.0).clamp(160.0, 500.0);
            egui::ScrollArea::vertical()
                .id_salt("omni_map_properties_scroll")
                .max_height(max_h)
                .show(ui, |ui| {
                    ui.set_width(content_w - 8.0);
                    draw_map_size(ui, state, content_w - 12.0, de, actions);
                    draw_props_table(
                        ui,
                        "worldspawn_props",
                        Some("worldspawn"),
                        state.lang,
                        &i42a_snapshot,
                        &targets,
                        world_props,
                        &mixed,
                        &fgd_props,
                        &["classname", "mapversion", "id"],
                        &mut state.inspector_42a.world_drafts,
                        &mut state.inspector_42a.world_add_key,
                        &mut state.inspector_42a.world_add_val,
                        &targetnames,
                        actions,
                    );
                });
        });
}

/// Makes the whole map larger or smaller.
fn draw_map_size(
    ui: &mut Ui,
    state: &mut EditorUiState,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let size = &mut state.inspector_42a;
    if size.map_span_hu <= 0.0 {
        return;
    }
    let t = |d: &'static str, e: &'static str| if de { d } else { e };
    caption(ui, t("GRÖSSE DER GANZEN KARTE", "SIZE OF THE WHOLE MAP"));
    let range = RESIZE_RANGE.start() * 100.0..=RESIZE_RANGE.end() * 100.0;
    let label = t("Neue Größe", "New size");
    slider_row(ui, label, &mut size.map_size_percent, range, " %", cw);
    let factor = size.map_size_percent.round() / 100.0;
    let note = format!(
        "{:.0} -> {:.0} HU. {}",
        size.map_span_hu,
        size.map_span_hu * factor,
        t(
            "Gelände und Straßen wachsen mit, Gebäude und Pflanzen behalten ihre Größe.",
            "Terrain and roads stretch, buildings and plants keep their size.",
        )
    );
    ui.label(RichText::new(note).size(10.5).color(theme::TEXT_MUTED));
    let changed = factor != 1.0;
    ui.add_enabled_ui(changed, |ui| {
        let mut btn = cta_button(ui, cw, t("Größe ändern", "Change Size"), changed);
        if !changed {
            btn = btn.on_disabled_hover_text(t(
                "Schiebe zuerst den Regler 'Neue Größe' von 100 % weg, um die Karte zu vergrößern oder zu verkleinern.",
                "Move the 'New size' slider away from 100% first to enlarge or shrink the map.",
            ));
        }
        if btn.clicked() && changed {
            let command = Command::ResizeMap {
                factor,
                lift_hu: 0.0,
            };
            actions.push(UiAction::ApplyCommands(vec![command]));
        }
    });
    ui.add_space(6.0);
}

fn ordered_worldspawn_props(session: &Session) -> Vec<FgdProperty> {
    let raw = session
        .fgd_class("worldspawn")
        .map(|c| c.properties)
        .unwrap_or_default();
    let mut ordered = Vec::with_capacity(raw.len());
    let mut seen = BTreeSet::new();
    for key in PRIORITY_WORLD_KEYS {
        if let Some(p) = raw.iter().find(|p| p.name.eq_ignore_ascii_case(key)) {
            if seen.insert(p.name.clone()) {
                ordered.push(p.clone());
            }
        } else if seen.insert((*key).to_owned()) {
            ordered.push(FgdProperty {
                name: (*key).to_owned(),
                value_type: "string".to_owned(),
                display_name: (*key).to_owned(),
                default_value: None,
                description: String::new(),
                choices: Vec::new(),
            });
        }
    }
    for p in raw {
        if seen.insert(p.name.clone()) {
            ordered.push(p);
        }
    }
    ordered
}
