//! Multi-entity Batch Inspector (`selection.len() > 1` with >= 2 entities).
//! Every edit emits ONE `Command::BatchSet` (1 undo step across all selected entities).

use std::collections::{BTreeMap, BTreeSet};

use egui::{RichText, Ui};
use omni_session::{Entity, FgdClassInfo, FgdProperty, Session};

use crate::gui::chrome::{UiAction, UiFrameMetrics};
use crate::gui::i18n::{Lang, concise_fgd_label};
use crate::gui::inspector_all_props::draw_props_table;
use crate::gui::inspector_cards::{draw_accordion_card, draw_card_eyebrow, draw_identity_card};
use crate::gui::inspector_smartedit::{collect_map_targetnames, draw_smartedit_field};
use crate::gui::state::EditorUiState;
use crate::gui::theme;

/// Draws the Batch Inspector for 2+ selected entities inside the right 316px Inspector dock.
pub fn draw_batch_entity_inspector(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    selected_ids: &[String],
    actions: &mut Vec<UiAction>,
    metrics: &mut UiFrameMetrics,
) {
    let entities: Vec<&Entity> = session
        .map()
        .entities
        .iter()
        .filter(|e| selected_ids.contains(&e.id))
        .collect();
    if entities.len() < 2 {
        return;
    }

    let target_ids: Vec<String> = entities.iter().map(|e| e.id.clone()).collect();
    let de = state.lang == Lang::De;
    let s = state.strings();
    let rev = session.revision();

    let (common_props, mixed_keys) = compute_shared_and_mixed(&entities);
    let sync_key = (target_ids.clone(), rev);
    if !ui.ctx().egui_is_using_pointer()
        && state.inspector_42a.batch_sync_key.as_ref() != Some(&sync_key)
    {
        state.inspector_42a.batch_sync_key = Some(sync_key);
        state.inspector_42a.batch_drafts = common_props.clone();
    }

    let extra_blocks = selected_ids
        .iter()
        .filter(|id| session.map().blocks.iter().any(|b| &b.id == *id))
        .count();
    let classes: BTreeSet<&str> = entities.iter().map(|e| e.classname.as_str()).collect();
    let base_chip = if de {
        if classes.len() == 1 {
            let cls = classes.iter().next().copied().unwrap_or("");
            format!("{} x {cls}", entities.len())
        } else {
            format!("{} Klassen", classes.len())
        }
    } else if classes.len() == 1 {
        let cls = classes.iter().next().copied().unwrap_or("");
        format!("{} x {cls}", entities.len())
    } else {
        format!("{} classes", classes.len())
    };
    let sub_chip = if extra_blocks == 0 {
        base_chip
    } else if de {
        let unit = if extra_blocks == 1 {
            "Block"
        } else {
            "Blöcke"
        };
        format!("{base_chip} + {extra_blocks} {unit}")
    } else {
        let unit = if extra_blocks == 1 { "block" } else { "blocks" };
        format!("{base_chip} + {extra_blocks} {unit}")
    };
    let title = if de {
        format!("{} Entities ausgewählt", entities.len())
    } else {
        format!("{} entities selected", entities.len())
    };
    let batch_badge = "Batch";
    let count_tag = format!("{} ids", target_ids.len());
    let desc = if de {
        "Jede Änderung setzt alle ausgewählten Entities in 1 Undo-Schritt."
    } else {
        "Each edit updates all selected entities in 1 undo step."
    };

    // Card 1: Batch Identity
    draw_identity_card(
        ui,
        &title,
        batch_badge,
        (theme::PLAY_BG, theme::PLAY_BORDER, theme::PLAY_TEXT),
        &count_tag,
        &sub_chip,
        Some(desc),
    );

    // Inline dynamic light conversion banner if any selected entity is `light_dynamic`.
    let dyn_ids: Vec<String> = entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("light_dynamic"))
        .map(|e| e.id.clone())
        .collect();
    if !dyn_ids.is_empty() {
        draw_dynamic_light_inline_banner(ui, state.lang, &dyn_ids, actions);
    }

    // Resolve FGD metadata per distinct class.
    let class_infos: Vec<FgdClassInfo> = classes
        .iter()
        .filter_map(|cls| session.fgd_class(cls))
        .collect();
    let essential_props = compute_shared_essential_fields(&class_infos);
    let common_fgd_props = compute_merged_fgd_props(&class_infos);
    let targetnames = collect_map_targetnames(session);
    let i42a_snapshot = state.inspector_42a.clone();

    // Card 2: Shared Essential Settings (<= 5 controls, 1-Undo BatchSet!)
    theme::studio_card_frame().show(ui, |ui| {
        draw_card_eyebrow(ui, s.inspector_essential, "BATCH");
        ui.add_space(6.0);
        ui.spacing_mut().item_spacing.y = 6.0;

        for (key, fallback_label, fgd_prop) in essential_props.iter().take(5) {
            metrics.inspector_essential_controls += 1;
            let is_mixed = mixed_keys.iter().any(|k| k.eq_ignore_ascii_case(key));
            let committed_val = if is_mixed {
                ""
            } else {
                common_props
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(key))
                    .map(|(_, v)| v.as_str())
                    .unwrap_or("")
            };
            let buf = state
                .inspector_42a
                .batch_drafts
                .entry(key.clone())
                .or_insert_with(|| committed_val.to_owned());
            let clean_label = fgd_prop
                .as_ref()
                .map(|p| concise_fgd_label(&p.name, &p.display_name, state.lang))
                .unwrap_or_else(|| concise_fgd_label(key, fallback_label, state.lang));
            let single_cls = (classes.len() == 1)
                .then(|| classes.iter().next().copied())
                .flatten();
            let (disp, desc) = fgd_prop
                .as_ref()
                .map(|p| (p.display_name.as_str(), p.description.as_str()))
                .unwrap_or((fallback_label, ""));
            let tooltip = crate::gui::help_tips::fgd_property_tooltip(
                single_cls, key, disp, desc, state.lang,
            );
            let placeholder = if is_mixed {
                Some(if de { "<verschieden>" } else { "<mixed>" })
            } else {
                fgd_prop
                    .as_ref()
                    .and_then(|p| p.default_value.as_deref())
                    .filter(|d| !d.is_empty())
            };
            draw_smartedit_field(
                ui,
                "batch_essential",
                state.lang,
                &i42a_snapshot,
                &clean_label,
                key,
                &tooltip,
                fgd_prop.as_ref(),
                buf,
                committed_val,
                placeholder,
                &target_ids,
                &targetnames,
                actions,
            );
        }
    });

    // Card 3: Collapsed Accordion — All common/shared properties (Batch)
    let acc_title = if de {
        "Alle Eigenschaften (Batch)"
    } else {
        "All Properties (Batch)"
    };
    let acc_sub = if de {
        "1 Undo-Schritt für alle Auswahl-Entities"
    } else {
        "1 undo step across all selected entities"
    };
    let key_badge = format!(
        "{} {}",
        common_props.len() + mixed_keys.len(),
        s.inspector_keys_unit
    );
    let batch_single_cls = (classes.len() == 1)
        .then(|| classes.iter().next().copied())
        .flatten();
    draw_accordion_card(
        ui,
        acc_title,
        acc_sub,
        &key_badge,
        (theme::SURFACE_INPUT, theme::BORDER_INPUT, theme::TEXT_MUTED),
        &mut state.inspector_open_props,
        |ui| {
            draw_props_table(
                ui,
                "batch_all_props",
                batch_single_cls,
                state.lang,
                &i42a_snapshot,
                &target_ids,
                &common_props,
                &mixed_keys,
                &common_fgd_props,
                &["spawnflags"],
                &mut state.inspector_42a.batch_drafts,
                &mut state.inspector_42a.add_key_name,
                &mut state.inspector_42a.add_key_value,
                &targetnames,
                actions,
            );
        },
    );
}

/// Compact inline banner shown in Single and Batch Inspectors when `light_dynamic` is selected.
pub fn draw_dynamic_light_inline_banner(
    ui: &mut Ui,
    lang: Lang,
    light_ids: &[String],
    actions: &mut Vec<UiAction>,
) {
    let de = lang == Lang::De;
    egui::Frame::NONE
        .fill(theme::WARN_BG)
        .stroke(egui::Stroke::new(1.0, theme::WARN_BORDER))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(egui::Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            let title = if de {
                format!("{}x light_dynamic (64p-Warnung)", light_ids.len())
            } else {
                format!("{}x light_dynamic (64p warning)", light_ids.len())
            };
            ui.label(
                RichText::new(title)
                    .size(11.0)
                    .color(theme::WARN_TEXT)
                    .strong(),
            );
            ui.add_space(4.0);
            let btn = ui.button(RichText::new("-> light_spot + env_sprite (64p)").size(11.0));
            if crate::gui::help_tips::with_help_tip(btn, ui, "-> light_spot + env_sprite (64p)")
                .clicked()
            {
                actions.push(UiAction::PromptDynamicLightConvert(light_ids.to_vec()));
            }
        });
}

fn compute_shared_and_mixed(entities: &[&Entity]) -> (BTreeMap<String, String>, BTreeSet<String>) {
    let mut all_keys: BTreeMap<String, String> = BTreeMap::new();
    for e in entities {
        for k in e.properties.keys() {
            all_keys
                .entry(k.to_ascii_lowercase())
                .or_insert_with(|| k.clone());
        }
    }
    let mut common = BTreeMap::new();
    let mut mixed = BTreeSet::new();
    for (lower, canonical) in all_keys {
        let vals: Vec<Option<&str>> = entities
            .iter()
            .map(|e| {
                e.properties
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(&lower))
                    .map(|(_, v)| v.as_str())
            })
            .collect();
        let first = vals[0];
        if vals.iter().all(|v| *v == first) {
            if let Some(v) = first {
                common.insert(canonical, v.to_owned());
            }
        } else {
            mixed.insert(canonical);
        }
    }
    (common, mixed)
}

fn compute_shared_essential_fields(
    class_infos: &[FgdClassInfo],
) -> Vec<(String, &'static str, Option<FgdProperty>)> {
    if class_infos.len() == 1 && !class_infos[0].essential_fields.is_empty() {
        return class_infos[0]
            .essential_fields
            .iter()
            .take(5)
            .map(|p| (p.name.clone(), "", Some(p.clone())))
            .collect();
    }
    if class_infos.len() > 1 {
        let first = &class_infos[0].essential_fields;
        let shared: Vec<(String, &'static str, Option<FgdProperty>)> = first
            .iter()
            .filter(|p| {
                class_infos[1..].iter().all(|ci| {
                    ci.essential_fields
                        .iter()
                        .any(|o| o.name.eq_ignore_ascii_case(&p.name))
                })
            })
            .take(5)
            .map(|p| (p.name.clone(), "", Some(p.clone())))
            .collect();
        if !shared.is_empty() {
            return shared;
        }
    }
    vec![
        ("targetname".to_owned(), "Name", None),
        ("angles".to_owned(), "Angles (P Y R)", None),
    ]
}

fn compute_merged_fgd_props(class_infos: &[FgdClassInfo]) -> Vec<FgdProperty> {
    if class_infos.is_empty() {
        return Vec::new();
    }
    if class_infos.len() == 1 {
        return class_infos[0].properties.clone();
    }
    // Intersection of FGD properties across mixed classes keeps batch editing clean.
    class_infos[0]
        .properties
        .iter()
        .filter(|p| {
            class_infos[1..].iter().all(|ci| {
                ci.properties
                    .iter()
                    .any(|o| o.name.eq_ignore_ascii_case(&p.name))
            })
        })
        .cloned()
        .collect()
}
