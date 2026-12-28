//! Auto-Visgroups (11 Hammer + Empires categories) and User-Visgroups panel inside the Left Dock
//! `Scene -> Visgroups` sub-tab (`0` new rest controls).

use egui::{Align, Color32, Layout, RichText, Role, Ui, WidgetInfo, vec2};
use omni_session::Session;

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::state::EditorUiState;
use crate::gui::studio_42b_state::UiAction42b;
use crate::gui::studio_controls::recessed_well_frame;
use crate::gui::theme;
use crate::gui::visgroup_classify::AutoVisgroupKind;

/// Draws the Auto-Visgroups + User-Visgroups trees and `+ Visgroup` creator inside `Scene`.
pub(crate) fn draw_visgroups_tab_body(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let map = session.map();
    let (auto_counts_ref, user_counts_ref) = state
        .studio_42b
        .refresh_visgroup_counts(map, session.revision());
    let auto_counts = auto_counts_ref.clone();
    let user_counts = user_counts_ref.clone();
    let has_selection = !session.selection().is_empty();
    let scroll_h = (ui.available_height() - 40.0).max(60.0);

    recessed_well_frame(4).show(ui, |ui| {
        ui.set_width(ui.available_width());
        egui::ScrollArea::vertical()
            .id_salt("omni_scene_visgroups_scroll")
            .auto_shrink([false, false])
            .max_height(scroll_h)
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 3.0;

                // 1. Auto-Visgroups (11 Hammer + Empires categories)
                ui.label(
                    RichText::new("AUTO-VISGROUPS")
                        .size(9.5)
                        .color(theme::TEXT_SUBTLE)
                        .strong(),
                );
                for kind in AutoVisgroupKind::ALL {
                    let count = auto_counts.get(&kind).copied().unwrap_or(0);
                    let mut visible = !state.studio_42b.hidden_auto_visgroups.contains(&kind);
                    let label = kind.label(state.lang);
                    ui.horizontal(|ui| {
                        let cb = ui.checkbox(&mut visible, "").on_hover_text(if de {
                            format!(
                                "{label} im 3D-Fenster ein- oder ausblenden (im Spiel bleibt alles erhalten)."
                            )
                        } else {
                            format!(
                                "Show or hide {label} in the 3D editor view (still exported to the game)."
                            )
                        });
                        cb.widget_info(|| {
                            WidgetInfo::labeled(
                                Role::CheckBox,
                                true,
                                format!("Toggle Auto-Visgroup {label}"),
                            )
                        });
                        if cb.changed() {
                            actions
                                .push(UiAction::Action42b(UiAction42b::ToggleAutoVisgroup(kind)));
                        }
                        paint_color_dot(ui, kind.color());
                        ui.label(RichText::new(label).size(11.0).color(if visible {
                            theme::TEXT
                        } else {
                            theme::TEXT_SUBTLE
                        }));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                RichText::new(count.to_string())
                                    .monospace()
                                    .size(10.0)
                                    .color(theme::TEXT_SUBTLE),
                            );
                        });
                    });
                }

                ui.add_space(6.0);
                ui.separator();
                ui.add_space(4.0);

                // 2. User-Visgroups from `session.map().visgroups`
                ui.label(
                    RichText::new(if de {
                        "BENUTZER-VISGROUPS"
                    } else {
                        "USER VISGROUPS"
                    })
                    .size(9.5)
                    .color(theme::TEXT_SUBTLE)
                    .strong(),
                );
                if map.visgroups.is_empty() {
                    ui.label(
                        RichText::new(if de {
                            "Noch keine Benutzer-Visgroups."
                        } else {
                            "No user visgroups yet."
                        })
                        .size(10.5)
                        .color(theme::TEXT_SUBTLE),
                    );
                }
                for vg in &map.visgroups {
                    let count = user_counts.get(&vg.id).copied().unwrap_or(0);
                    let mut visible = !state.studio_42b.hidden_user_visgroups.contains(&vg.id);
                    let vg_color = Color32::from_rgb(vg.color[0], vg.color[1], vg.color[2]);
                    let renaming = state.studio_42b.rename_visgroup_id == Some(vg.id);

                    ui.horizontal(|ui| {
                        let cb = ui.checkbox(&mut visible, "").on_hover_text(if de {
                            format!("Gruppe '{}' im Editor ein- oder ausblenden.", vg.name)
                        } else {
                            format!("Show or hide group '{}' in the editor.", vg.name)
                        });
                        cb.widget_info(|| {
                            WidgetInfo::labeled(
                                Role::CheckBox,
                                true,
                                format!("Toggle Visgroup {}", vg.name),
                            )
                        });
                        if cb.changed() {
                            actions
                                .push(UiAction::Action42b(UiAction42b::ToggleUserVisgroup(vg.id)));
                        }
                        paint_color_dot(ui, vg_color);
                        if renaming {
                            let ed = ui.add(
                                egui::TextEdit::singleline(
                                    &mut state.studio_42b.rename_visgroup_draft,
                                )
                                .desired_width(92.0),
                            );
                            ed.widget_info(|| {
                                WidgetInfo::labeled(
                                    Role::TextInput,
                                    true,
                                    format!("Rename Visgroup {}", vg.name),
                                )
                            });
                            let ok = ui.small_button("OK");
                            if ok.clicked() {
                                let name = state.studio_42b.rename_visgroup_draft.trim().to_owned();
                                if !name.is_empty() {
                                    actions.push(UiAction::Action42b(
                                        UiAction42b::RenameVisgroup { id: vg.id, name },
                                    ));
                                }
                                state.studio_42b.rename_visgroup_id = None;
                            }
                        } else {
                            let lbl = ui.add(
                                egui::Label::new(RichText::new(&vg.name).size(11.0).color(
                                    if visible {
                                        theme::TEXT
                                    } else {
                                        theme::TEXT_SUBTLE
                                    },
                                ))
                                .truncate(),
                            );
                            let _ = lbl;
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(count.to_string())
                                        .monospace()
                                        .size(10.0)
                                        .color(theme::TEXT_SUBTLE),
                                );
                            });
                        }
                    });

                    if !renaming {
                        ui.horizontal(|ui| {
                            ui.add_space(20.0);
                            let assign_lbl = if de { "Zuweisen" } else { "Assign" };
                            let assign_tip = if has_selection {
                                if de {
                                    "Aktuelle Auswahl zu dieser Sichtbarkeits-Gruppe hinzufügen."
                                } else {
                                    "Add your current selection to this visibility group."
                                }
                            } else if de {
                                "Wähle zuerst Blöcke oder Objekte im 3D-Fenster aus."
                            } else {
                                "Select blocks or objects in the 3D viewport first."
                            };
                            let assign_btn = ui
                                .add_enabled(
                                    has_selection,
                                    egui::Button::new(RichText::new(assign_lbl).size(9.5)),
                                )
                                .on_hover_text(assign_tip)
                                .on_disabled_hover_text(assign_tip);
                            assign_btn.widget_info(|| {
                                WidgetInfo::labeled(
                                    Role::Button,
                                    has_selection,
                                    format!("Assign selection to {}", vg.name),
                                )
                            });
                            if assign_btn.clicked() {
                                actions.push(UiAction::Action42b(
                                    UiAction42b::AssignSelectionToVisgroup(vg.id),
                                ));
                            }

                            let rem_lbl = if de { "Entfernen" } else { "Remove" };
                            let rem_tip = if has_selection {
                                if de {
                                    "Aktuelle Auswahl aus dieser Gruppe lösen (löscht die Objekte nicht!)."
                                } else {
                                    "Remove your selection from this group (does not delete the objects!)."
                                }
                            } else if de {
                                "Wähle zuerst Objekte aus, um sie aus dieser Gruppe zu lösen."
                            } else {
                                "Select objects first to remove them from this group."
                            };
                            let rem_btn = ui
                                .add_enabled(
                                    has_selection,
                                    egui::Button::new(RichText::new(rem_lbl).size(9.5)),
                                )
                                .on_hover_text(rem_tip)
                                .on_disabled_hover_text(rem_tip);
                            rem_btn.widget_info(|| {
                                WidgetInfo::labeled(
                                    Role::Button,
                                    has_selection,
                                    format!("Remove selection from {}", vg.name),
                                )
                            });
                            if rem_btn.clicked() {
                                actions.push(UiAction::Action42b(
                                    UiAction42b::RemoveSelectionFromVisgroup(vg.id),
                                ));
                            }

                            let ren_lbl = if de { "Umben." } else { "Rename" };
                            let ren_btn = ui.button(RichText::new(ren_lbl).size(9.5));
                            ren_btn.widget_info(|| {
                                WidgetInfo::labeled(
                                    Role::Button,
                                    true,
                                    format!("Start rename {}", vg.name),
                                )
                            });
                            if ren_btn.clicked() {
                                state.studio_42b.rename_visgroup_id = Some(vg.id);
                                state.studio_42b.rename_visgroup_draft = vg.name.clone();
                            }

                            let del_btn = ui
                                .button(RichText::new("X").size(9.5))
                                .on_hover_text(if de {
                                    "Diese Gruppe löschen (die Objekte in der Karte bleiben erhalten!)."
                                } else {
                                    "Delete this group (the objects in the map are kept!)."
                                });
                            del_btn.widget_info(|| {
                                WidgetInfo::labeled(
                                    Role::Button,
                                    true,
                                    format!("Delete Visgroup {}", vg.name),
                                )
                            });
                            if del_btn.clicked() {
                                actions
                                    .push(UiAction::Action42b(UiAction42b::DeleteVisgroup(vg.id)));
                            }
                        });
                    }
                }
            });
    });

    ui.add_space(5.0);
    // 3. Bottom `+ Visgroup` creator row
    ui.horizontal(|ui| {
        let input_w = (ui.available_width() - 32.0).max(80.0);
        let ed = ui.add(
            egui::TextEdit::singleline(&mut state.studio_42b.new_visgroup_name)
                .hint_text(if de { "Neue Visgroup" } else { "New Visgroup" })
                .desired_width(input_w),
        );
        ed.widget_info(|| WidgetInfo::labeled(Role::TextInput, true, "New Visgroup name"));
        let add_btn = ui
            .add_sized(vec2(26.0, 22.0), egui::Button::new("+"))
            .on_hover_text(if de {
                "Neue eigene Sichtbarkeits-Gruppe (Layer) anlegen."
            } else {
                "Create a new custom visibility group (layer)."
            });
        add_btn.widget_info(|| WidgetInfo::labeled(Role::Button, true, "Create Visgroup"));
        if add_btn.clicked() {
            let name = state.studio_42b.new_visgroup_name.trim().to_owned();
            if !name.is_empty() {
                actions.push(UiAction::Action42b(UiAction42b::CreateVisgroup { name }));
                state.studio_42b.new_visgroup_name.clear();
            }
        }
    });
}

fn paint_color_dot(ui: &mut Ui, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(vec2(10.0, 10.0), egui::Sense::hover());
    ui.painter().circle_filled(rect.center(), 4.0, color);
}
