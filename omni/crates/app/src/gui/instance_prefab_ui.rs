//! Non-modal UI for `func_instance` (breadcrumb bar, Create/Save prompt, Inspector card),
//! User Prefabs (`Build -> Prefabs`), Camera Bookmarks (`World`), and central 4.3a sheet router.

use egui::{
    Align, Color32, Frame, Layout, Margin, Rect, RichText, Role, Stroke, Ui, WidgetInfo, pos2,
};
use omni_session::{Entity, InstanceFixupStyle, Session};

use crate::gui::chrome::UiAction;
use crate::gui::context_menu_43a::draw_context_menu_43a;
use crate::gui::dock_cards::dock_eyebrow;
use crate::gui::i18n::Lang;
use crate::gui::paste_special_sheet::draw_paste_special_sheet;
use crate::gui::state::EditorUiState;
use crate::gui::studio_43a_state::{InstancePromptMode, UiAction43a};
use crate::gui::theme;
use crate::gui::viewport_hud::draw_43a_viewport_chips;

const INSTANCE_VIOLET: Color32 = Color32::from_rgb(0xA3, 0x7A, 0xFA);

/// Single entry point anchoring all Paket 4.3a inline non-modal sheets & HUD chips in `CentralPanel`.
pub fn draw_central_43a_sheets(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    draw_43a_viewport_chips(ctx, panel_rect, state, actions);

    if session.is_editing_instance() {
        let crumb = session.instance_edit_breadcrumb().join(" -> ");
        let bar_w = 480.0_f32.min((panel_rect.width() - 24.0).max(280.0));
        let cx = (panel_rect.center().x - bar_w * 0.5).max(panel_rect.left() + 12.0);
        egui::Area::new(egui::Id::unique("omni_instance_breadcrumb_bar"))
            .fixed_pos(pos2(cx, panel_rect.top() + 48.0))
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                draw_instance_breadcrumb_bar(ui, state.lang, &crumb, bar_w, actions);
            });
    }

    if let Some(mode) = state.studio_43a.instance_prompt {
        let card_w = 380.0_f32.min((panel_rect.width() - 24.0).max(260.0));
        let cx = (panel_rect.center().x - card_w * 0.5).max(panel_rect.left() + 12.0);
        let y = panel_rect.top()
            + if session.is_editing_instance() {
                96.0
            } else {
                48.0
            };
        egui::Area::new(egui::Id::unique("omni_instance_prompt_card"))
            .fixed_pos(pos2(cx, y))
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                ui.set_max_width(card_w);
                draw_instance_prompt_card(ui, state, mode, actions);
            });
    }

    if state.studio_43a.paste_special_open {
        let card_w = 412.0_f32.min((panel_rect.width() - 24.0).max(280.0));
        let cx = (panel_rect.center().x - card_w * 0.5).max(panel_rect.left() + 12.0);
        let max_h = (panel_rect.height() - 120.0).max(220.0);
        egui::Area::new(egui::Id::unique("omni_paste_special_sheet"))
            .fixed_pos(pos2(cx, panel_rect.top() + 48.0))
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                ui.set_max_width(card_w);
                ui.set_max_height(max_h);
                draw_paste_special_sheet(ui, state, session, actions);
            });
    }

    if state.studio_43a.context_menu.is_some() {
        draw_context_menu_43a(ctx, panel_rect, state, session, actions);
    }
}

fn draw_instance_breadcrumb_bar(
    ui: &mut Ui,
    lang: Lang,
    crumb: &str,
    width: f32,
    actions: &mut Vec<UiAction>,
) {
    let de = lang == Lang::De;
    Frame::NONE
        .fill(theme::SURFACE_CARD)
        .stroke(Stroke::new(1.5, INSTANCE_VIOLET))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.set_max_width(width);
            ui.horizontal(|ui| {
                let prefix = if de { "Instanz" } else { "Instance" };
                ui.label(
                    RichText::new(format!("{prefix}: {crumb}"))
                        .size(11.5)
                        .color(INSTANCE_VIOLET)
                        .strong(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let discard_lbl = if de { "Verwerfen" } else { "Discard" };
                    if ui.button(discard_lbl).clicked() {
                        actions.push(UiAction::Action43a(UiAction43a::ExitInstanceEdit {
                            save: false,
                        }));
                    }
                    let save_lbl = if de {
                        "Speichern & Zurück"
                    } else {
                        "Save & Exit"
                    };
                    if ui.button(save_lbl).clicked() {
                        actions.push(UiAction::Action43a(UiAction43a::ExitInstanceEdit {
                            save: true,
                        }));
                    }
                });
            });
        });
}

fn draw_instance_prompt_card(
    ui: &mut Ui,
    state: &mut EditorUiState,
    mode: InstancePromptMode,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let (title, confirm_lbl) = match (mode, de) {
        (InstancePromptMode::CreateInstance, true) => ("Auswahl -> func_instance", "Erstellen"),
        (InstancePromptMode::CreateInstance, false) => ("Selection -> func_instance", "Create"),
        (InstancePromptMode::SavePrefab, true) => ("Als Prefab speichern", "Speichern"),
        (InstancePromptMode::SavePrefab, false) => ("Save as Prefab", "Save"),
    };
    Frame::NONE
        .fill(theme::SURFACE_CARD)
        .stroke(Stroke::new(1.0, INSTANCE_VIOLET))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            ui.set_width(356.0_f32.min(ui.available_width().max(240.0)));
            ui.spacing_mut().item_spacing.y = 6.0;
            ui.label(
                RichText::new(title)
                    .size(13.0)
                    .color(theme::TEXT_TITLE)
                    .strong(),
            );

            ui.horizontal(|ui| {
                let lbl = ui.label("Name");
                ui.add(
                    egui::TextEdit::singleline(&mut state.studio_43a.instance_name_draft)
                        .hint_text(if mode == InstancePromptMode::CreateInstance {
                            "gate_instance"
                        } else {
                            "my_prefab"
                        })
                        .desired_width(ui.available_width()),
                )
                .labelled_by(lbl.id);
            });

            if mode == InstancePromptMode::CreateInstance {
                ui.horizontal(|ui| {
                    let lbl = ui.label("Fixup");
                    let cur_txt = match state.studio_43a.instance_fixup_draft {
                        InstanceFixupStyle::Prefix => "Prefix",
                        InstanceFixupStyle::Suffix => "Suffix",
                        InstanceFixupStyle::None => "None",
                    };
                    let combo = egui::ComboBox::from_id_salt("omni_instance_fixup_combo")
                        .selected_text(cur_txt)
                        .show_ui(ui, |ui| {
                            for (style, name) in [
                                (InstanceFixupStyle::Prefix, "Prefix"),
                                (InstanceFixupStyle::Suffix, "Suffix"),
                                (InstanceFixupStyle::None, "None"),
                            ] {
                                ui.selectable_value(
                                    &mut state.studio_43a.instance_fixup_draft,
                                    style,
                                    name,
                                );
                            }
                        });
                    combo.response.labelled_by(lbl.id);
                });
            }

            let can_confirm = !state.studio_43a.instance_name_draft.trim().is_empty();
            ui.horizontal(|ui| {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .add_enabled(can_confirm, egui::Button::new(confirm_lbl))
                        .clicked()
                    {
                        let act = match mode {
                            InstancePromptMode::CreateInstance => {
                                UiAction43a::ConfirmCreateInstance
                            }
                            InstancePromptMode::SavePrefab => UiAction43a::ConfirmSavePrefab,
                        };
                        actions.push(UiAction::Action43a(act));
                    }
                    if ui.button(if de { "Abbrechen" } else { "Cancel" }).clicked() {
                        state.studio_43a.instance_prompt = None;
                    }
                });
            });
        });
}

/// Compact `func_instance` action card inside the 316px Right Inspector.
pub fn draw_inspector_func_instance_card(
    ui: &mut Ui,
    lang: Lang,
    entity: &Entity,
    actions: &mut Vec<UiAction>,
) {
    let de = lang == Lang::De;
    let file_path = entity
        .properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("file"))
        .map(|(_, v)| v.as_str())
        .unwrap_or("(unset)");

    Frame::NONE
        .fill(theme::SURFACE_CARD)
        .stroke(Stroke::new(1.0, INSTANCE_VIOLET))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::same(8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 5.0;
            ui.label(
                RichText::new("func_instance")
                    .size(10.0)
                    .color(INSTANCE_VIOLET)
                    .strong(),
            );
            ui.add(
                egui::Label::new(
                    RichText::new(file_path)
                        .monospace()
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                )
                .truncate(),
            );
            let edit_lbl = if de {
                "In-Place bearbeiten"
            } else {
                "Edit In-Place"
            };
            if ui
                .add_sized([ui.available_width(), 24.0], egui::Button::new(edit_lbl))
                .clicked()
            {
                actions.push(UiAction::Action43a(UiAction43a::EnterInstanceEdit(
                    entity.id.clone(),
                )));
            }
            let collapse_lbl = if de {
                "Auflösen (Collapse)"
            } else {
                "Collapse Instance"
            };
            if ui
                .add_sized(
                    [ui.available_width(), 24.0],
                    egui::Button::new(collapse_lbl),
                )
                .clicked()
            {
                actions.push(UiAction::Action43a(UiAction43a::CollapseInstance(
                    entity.id.clone(),
                )));
            }
        });
}

/// User-saved `.vmf` Prefabs section inside Left Dock `Build -> Prefabs`.
pub fn draw_user_prefabs_section(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    ui.horizontal(|ui| {
        dock_eyebrow(ui, if de { "EIGENE PREFABS" } else { "USER PREFABS" });
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let ref_lbl = if de { "Neu laden" } else { "Refresh" };
            if ui.small_button(ref_lbl).clicked() {
                actions.push(UiAction::Action43a(UiAction43a::RefreshUserPrefabs));
            }
        });
    });
    ui.add_space(2.0);
    let has_sel = !session.selection().is_empty();
    let save_lbl = if de {
        "+ Auswahl speichern"
    } else {
        "+ Save Selection"
    };
    if ui
        .add_enabled(
            has_sel,
            egui::Button::new(save_lbl).min_size(egui::vec2(ui.available_width(), 24.0)),
        )
        .clicked()
    {
        actions.push(UiAction::Action43a(UiAction43a::OpenInstancePrompt(
            InstancePromptMode::SavePrefab,
        )));
    }
    let prefabs = state.studio_43a.user_prefabs_cached(session).to_vec();
    if prefabs.is_empty() {
        ui.label(
            RichText::new(if de {
                "Keine eigenen Prefabs."
            } else {
                "No user prefabs saved."
            })
            .size(10.5)
            .color(theme::TEXT_SUBTLE),
        );
    } else {
        for entry in prefabs {
            ui.horizontal(|ui| {
                ui.add(
                    egui::Label::new(
                        RichText::new(format!(
                            "{} ({}B/{}E)",
                            entry.name, entry.blocks, entry.entities
                        ))
                        .size(10.5)
                        .color(theme::TEXT),
                    )
                    .truncate(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let place_lbl = if de { "Platzieren" } else { "Place" };
                    let btn = ui.small_button(place_lbl);
                    btn.widget_info(|| {
                        WidgetInfo::labeled(
                            Role::Button,
                            true,
                            format!("{place_lbl} {}", entry.name),
                        )
                    });
                    if btn.clicked() {
                        actions.push(UiAction::Action43a(UiAction43a::PlaceUserPrefab(
                            entry.path,
                        )));
                    }
                });
            });
        }
    }
}

/// Camera Bookmarks section inside Left Dock `World` tab.
pub fn draw_camera_bookmarks_section(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    dock_eyebrow(
        ui,
        if de {
            "KAMERA-LESEZEICHEN"
        } else {
            "CAMERA BOOKMARKS"
        },
    );
    ui.add_space(2.0);
    ui.horizontal(|ui| {
        let lbl = ui.label(if de { "Ort" } else { "Pin" });
        ui.add(
            egui::TextEdit::singleline(&mut state.studio_43a.bookmark_name_draft)
                .hint_text("Name...")
                .desired_width(ui.available_width()),
        )
        .labelled_by(lbl.id);
    });
    let add_lbl = if de { "+ Lesezeichen" } else { "+ Bookmark" };
    if ui
        .add_sized([ui.available_width(), 22.0], egui::Button::new(add_lbl))
        .clicked()
    {
        actions.push(UiAction::Action43a(UiAction43a::AddCameraBookmark));
    }

    for (idx, bm) in session.camera_bookmarks().iter().enumerate() {
        ui.horizontal(|ui| {
            let jump = ui.add(
                egui::Button::new(RichText::new(&bm.name).size(11.0))
                    .min_size(egui::vec2((ui.available_width() - 28.0).max(60.0), 22.0)),
            );
            if jump.clicked() {
                actions.push(UiAction::Action43a(UiAction43a::JumpCameraBookmark(idx)));
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let del = ui.small_button("X");
                del.widget_info(|| {
                    WidgetInfo::labeled(
                        Role::Button,
                        true,
                        if de {
                            format!("Lesezeichen {} löschen", bm.name)
                        } else {
                            format!("Delete bookmark {}", bm.name)
                        },
                    )
                });
                if del.clicked() {
                    actions.push(UiAction::Action43a(UiAction43a::RemoveCameraBookmark(idx)));
                }
            });
        });
    }
}
