//! Non-modal short-RMB viewport Context Menu (`egui::Area` + `Frame::NONE`, clamped inside
//! `panel_rect`, zero `egui::Window`/`Modal` popups).

use egui::{
    Align2, FontId, Frame, Margin, Rect, Role, Sense, Stroke, StrokeKind, Ui, WidgetInfo, pos2,
    vec2,
};
use omni_session::Session;

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::keymap_profiles::shortcut_hint_for_profile;
use crate::gui::shortcuts::ShortcutAction;
use crate::gui::state::{EditorUiState, ToolKind};
use crate::gui::studio_42b_state::UiAction42b;
use crate::gui::studio_43a_state::{InstancePromptMode, UiAction43a};
use crate::gui::theme;

/// Renders the non-modal short-RMB context menu anchored and clamped inside `panel_rect`.
pub fn draw_context_menu_43a(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    let Some(menu) = state.studio_43a.context_menu else {
        return;
    };
    let sel = session.selection();
    let has_sel = !sel.is_empty();
    let selected_instance_id = (sel.len() == 1)
        .then(|| {
            let id = &sel[0];
            session
                .map()
                .entities
                .iter()
                .find(|e| &e.id == id && e.classname.eq_ignore_ascii_case("func_instance"))
                .map(|e| e.id.clone())
        })
        .flatten();
    let menu_w = 228.0_f32.min((panel_rect.width() - 16.0).max(160.0));
    let est_h = if has_sel {
        if selected_instance_id.is_some() {
            396.0
        } else {
            368.0
        }
    } else {
        176.0
    };
    let min_x = panel_rect.left() + 8.0;
    let max_x = (panel_rect.right() - menu_w - 8.0).max(min_x);
    let min_y = panel_rect.top() + 8.0;
    let max_y = (panel_rect.bottom() - est_h - 8.0).max(min_y);
    let clamped_pos = pos2(
        menu.screen_pos.x.clamp(min_x, max_x),
        menu.screen_pos.y.clamp(min_y, max_y),
    );

    let area_resp = egui::Area::new(egui::Id::unique("omni_viewport_context_menu_43a"))
        .fixed_pos(clamped_pos)
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(theme::SURFACE_CARD)
                .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
                .corner_radius(theme::RADIUS_MD)
                .inner_margin(Margin::symmetric(6, 6))
                .show(ui, |ui| {
                    ui.set_width(menu_w - 12.0);
                    ui.spacing_mut().item_spacing.y = 2.0;
                    draw_menu_items(ui, state, has_sel, selected_instance_id, actions);
                });
        });

    // Close menu on outside primary click.
    if ctx.input(|i| i.pointer.primary_clicked())
        && ctx
            .pointer_interact_pos()
            .is_some_and(|p| !area_resp.response.rect.contains(p))
    {
        state.studio_43a.context_menu = None;
    }
}

fn draw_menu_items(
    ui: &mut Ui,
    state: &mut EditorUiState,
    has_sel: bool,
    selected_instance_id: Option<String>,
    actions: &mut Vec<UiAction>,
) {
    let lang = state.lang;
    let de = lang == Lang::De;
    let profile = state.studio_43a.keymap_profile;
    let hint = |act: ShortcutAction| shortcut_hint_for_profile(profile, act, lang);
    let mut picked = false;

    if has_sel {
        let mut add = |ui: &mut Ui, label: &str, h: &str, danger: bool, act: UiAction| {
            if menu_row(ui, label, h, danger).clicked() {
                actions.push(act);
                picked = true;
            }
        };

        add(
            ui,
            "Paste Special...",
            hint(ShortcutAction::OpenPasteSpecial),
            false,
            UiAction::Action43a(UiAction43a::OpenPasteSpecial),
        );
        add(
            ui,
            if de { "Duplizieren" } else { "Duplicate" },
            hint(ShortcutAction::Duplicate),
            false,
            UiAction::DuplicateSelection,
        );
        add(
            ui,
            if de { "Kopieren" } else { "Copy" },
            hint(ShortcutAction::Copy),
            false,
            UiAction::CopySelection,
        );
        add(
            ui,
            if de { "Einfügen" } else { "Paste" },
            hint(ShortcutAction::Paste),
            false,
            UiAction::PasteClipboard,
        );
        ui.separator();
        add(
            ui,
            if de { "Auf Boden" } else { "Snap to Ground" },
            hint(ShortcutAction::SnapToGround),
            false,
            UiAction::SnapToGround,
        );
        add(
            ui,
            if de { "90° drehen" } else { "Rotate 90°" },
            hint(ShortcutAction::Rotate90),
            false,
            UiAction::RotateSelection90,
        );
        add(
            ui,
            if de {
                "Auswahl -> func_instance..."
            } else {
                "Selection -> func_instance..."
            },
            "",
            false,
            UiAction::Action43a(UiAction43a::OpenInstancePrompt(
                InstancePromptMode::CreateInstance,
            )),
        );
        add(
            ui,
            if de {
                "Als Prefab speichern..."
            } else {
                "Save as Prefab..."
            },
            "",
            false,
            UiAction::Action43a(UiAction43a::OpenInstancePrompt(
                InstancePromptMode::SavePrefab,
            )),
        );
        if let Some(inst_id) = selected_instance_id {
            add(
                ui,
                if de {
                    "In-Place bearbeiten"
                } else {
                    "Edit In-Place"
                },
                "VMF",
                false,
                UiAction::Action43a(UiAction43a::EnterInstanceEdit(inst_id)),
            );
        }
        ui.separator();
        add(
            ui,
            "Tie to Entity",
            hint(ShortcutAction::TieToEntity),
            false,
            UiAction::OpenTieToEntity,
        );
        add(
            ui,
            if de {
                "Flächen-Editor"
            } else {
                "Face Edit Sheet"
            },
            hint(ShortcutAction::ToggleFaceEditSheet),
            false,
            UiAction::ToggleFaceEditSheet,
        );
        add(
            ui,
            if de { "I/O-Editor" } else { "I/O Editor" },
            "",
            false,
            UiAction::Action42b(UiAction42b::OpenIoEditor),
        );
        add(
            ui,
            if de {
                "Kamera-Lesezeichen"
            } else {
                "Add Camera Bookmark"
            },
            "",
            false,
            UiAction::Action43a(UiAction43a::AddCameraBookmark),
        );
        ui.separator();
        add(
            ui,
            if de { "Löschen" } else { "Delete" },
            hint(ShortcutAction::Delete),
            true,
            UiAction::DeleteSelection,
        );
    } else {
        if menu_row(
            ui,
            if de { "Einfügen" } else { "Paste" },
            hint(ShortcutAction::Paste),
            false,
        )
        .clicked()
        {
            actions.push(UiAction::PasteClipboard);
            picked = true;
        }
        if menu_row(
            ui,
            if de { "Block-Werkzeug" } else { "Block Tool" },
            hint(ShortcutAction::ToolBlock),
            false,
        )
        .clicked()
        {
            state.activate_tool(ToolKind::Block);
            picked = true;
        }
        if menu_row(
            ui,
            if de { "Entity-Werkzeug" } else { "Entity Tool" },
            hint(ShortcutAction::ToolEntity),
            false,
        )
        .clicked()
        {
            state.activate_tool(ToolKind::Entity);
            picked = true;
        }
        ui.separator();
        if menu_row(
            ui,
            if de {
                "Kamera-Lesezeichen"
            } else {
                "Add Camera Bookmark"
            },
            "",
            false,
        )
        .clicked()
        {
            actions.push(UiAction::Action43a(UiAction43a::AddCameraBookmark));
            picked = true;
        }
        if menu_row(
            ui,
            if de {
                "Alles einblenden"
            } else {
                "Show All Hidden"
            },
            hint(ShortcutAction::UnhideAll),
            false,
        )
        .clicked()
        {
            actions.push(UiAction::UnhideAll);
            picked = true;
        }
        if state.studio_43a.z_cutaway_max.is_some()
            && menu_row(
                ui,
                if de {
                    "Z-Schnitt zurücksetzen"
                } else {
                    "Reset Z-Cutaway"
                },
                "",
                false,
            )
            .clicked()
        {
            actions.push(UiAction::Action43a(UiAction43a::ClearZCutaway));
            picked = true;
        }
    }

    if picked {
        state.studio_43a.context_menu = None;
    }
}

fn menu_row(ui: &mut Ui, label: &str, hint: &str, danger: bool) -> egui::Response {
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 24.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
    if !hint.is_empty() {
        ui.ctx().accesskit_node_builder(resp.id, |node| {
            node.set_description(hint);
        });
    }
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        if resp.hovered() {
            p.rect(
                rect,
                theme::RADIUS_SM,
                if danger {
                    theme::ERROR_BG
                } else {
                    theme::SURFACE_HOVER
                },
                Stroke::new(
                    1.0,
                    if danger {
                        theme::ERROR_BORDER
                    } else {
                        theme::ACCENT
                    },
                ),
                StrokeKind::Inside,
            );
        }
        let fg = if danger {
            theme::ERROR_TEXT
        } else if resp.hovered() {
            theme::TEXT_TITLE
        } else {
            theme::TEXT
        };
        p.text(
            pos2(rect.left() + 8.0, rect.center().y),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(11.5),
            fg,
        );
        if !hint.is_empty() {
            p.text(
                pos2(rect.right() - 8.0, rect.center().y),
                Align2::RIGHT_CENTER,
                hint,
                FontId::monospace(9.5),
                theme::TEXT_MUTED,
            );
        }
    }
    crate::gui::help_tips::with_help_tip(resp, ui, label)
}
