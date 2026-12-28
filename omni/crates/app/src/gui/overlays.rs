use std::path::PathBuf;

use egui::{
    Align, Align2, FontId, Frame, Layout, Margin, RichText, Role, Sense, Stroke, StrokeKind, Ui,
    WidgetInfo, pos2, vec2,
};
use omni_session::{ArchShapeParams, BuildRecipeKind, Session, SurfaceOpKind};

use crate::gui::cheat_sheet_43a::draw_cheat_sheet;
use crate::gui::chrome::UiAction;
use crate::gui::i18n::{Lang, UiStrings};
use crate::gui::icons::paint_omni_logo;
use crate::gui::settings_state::SettingsAction;
use crate::gui::state::{EditorUiState, QuickCommand, SearchHit};
use crate::gui::studio_controls::truncate_to_width;
use crate::gui::theme;

pub fn draw_project_popover_card(
    ui: &mut Ui,
    state: &mut EditorUiState,
    actions: &mut Vec<UiAction>,
    s: UiStrings,
) {
    Frame::NONE
        .fill(theme::SURFACE_CARD)
        .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            ui.set_width(308.0);
            ui.spacing_mut().item_spacing.y = 6.0;

            let tile_w = 150.0;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                if hero_project_tile(ui, tile_w, s.proj_new_starter, s.proj_new_starter_sub, true)
                    .clicked()
                {
                    actions.push(UiAction::NewEmpiresStarter);
                    state.show_project_popover = false;
                }
                if hero_project_tile(ui, tile_w, s.proj_new_empty, s.proj_new_empty_sub, false)
                    .clicked()
                {
                    actions.push(UiAction::NewEmptyMap);
                    state.show_project_popover = false;
                }
            });

            ui.separator();

            let is_de = state.lang == Lang::De;
            let rows = [
                (
                    s.proj_open,
                    if is_de { "Strg+O" } else { "Ctrl+O" },
                    UiAction::OpenProject,
                ),
                (
                    s.proj_open_folder,
                    if is_de {
                        "Strg+Umschalt+O"
                    } else {
                        "Ctrl+Shift+O"
                    },
                    UiAction::OpenProjectFolder,
                ),
                (
                    s.proj_save,
                    if is_de { "Strg+S" } else { "Ctrl+S" },
                    UiAction::Save,
                ),
                (
                    s.proj_save_as,
                    if is_de {
                        "Strg+Umschalt+S"
                    } else {
                        "Ctrl+Shift+S"
                    },
                    UiAction::SaveAs,
                ),
                (
                    s.proj_export_vmf,
                    if is_de { "Strg+E" } else { "Ctrl+E" },
                    UiAction::ExportVmf,
                ),
                (s.proj_bump_version, "", UiAction::BumpReleaseVersion),
            ];
            for (lbl, hint, act) in rows {
                if popover_action_row(ui, 308.0, lbl, hint).clicked() {
                    actions.push(act);
                    state.show_project_popover = false;
                }
            }

            let settings_label = if is_de { "Einstellungen" } else { "Settings" };
            let settings_hint = if is_de {
                "Sprache, Tasten, Ordner"
            } else {
                "Language, keys, folders"
            };
            if popover_action_row(ui, 308.0, settings_label, settings_hint).clicked() {
                actions.push(UiAction::Settings(SettingsAction::ToggleSheet));
                state.show_project_popover = false;
            }
            draw_recent_files(ui, state, actions, is_de);

            ui.horizontal(|ui| {
                if ui.button(s.proj_about).clicked() {
                    state.show_about_card = true;
                    state.show_project_popover = false;
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button(s.close).clicked() {
                        state.show_project_popover = false;
                    }
                });
            });
        });
}

/// Lists the last maps that still exist, so reopening never needs the file dialog.
fn draw_recent_files(
    ui: &mut Ui,
    state: &mut EditorUiState,
    actions: &mut Vec<UiAction>,
    is_de: bool,
) {
    if state.settings.recent_files.is_empty() {
        return;
    }
    ui.label(
        RichText::new(if is_de {
            "ZULETZT GEÖFFNET"
        } else {
            "RECENT MAPS"
        })
        .size(9.5)
        .color(theme::TEXT_SUBTLE)
        .strong(),
    );
    let mut opened = None;
    for path in state.settings.recent_files.iter().take(5) {
        let name = path
            .file_name()
            .map_or_else(|| path.to_string_lossy(), |n| n.to_string_lossy());
        let folder = path
            .parent()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy())
            .unwrap_or_default();
        if popover_action_row(ui, 308.0, &name, &folder)
            .on_hover_text(path.display().to_string())
            .clicked()
        {
            opened = Some(path.clone());
        }
    }
    if let Some(path) = opened {
        actions.push(UiAction::OpenPath(path));
        state.show_project_popover = false;
    }
}

fn popover_action_row(ui: &mut Ui, width: f32, label: &str, hint: &str) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(width, 28.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let (bg, border) = if resp.hovered() {
            (theme::SURFACE_HOVER, theme::ACCENT)
        } else {
            (theme::SURFACE_INPUT, theme::BORDER_INPUT)
        };
        p.rect(
            rect,
            theme::RADIUS_SM,
            bg,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        p.text(
            pos2(rect.left() + 10.0, rect.center().y),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(12.0),
            if resp.hovered() {
                theme::TEXT_TITLE
            } else {
                theme::TEXT
            },
        );
        if !hint.is_empty() {
            p.text(
                pos2(rect.right() - 10.0, rect.center().y),
                Align2::RIGHT_CENTER,
                hint,
                FontId::monospace(10.0),
                theme::TEXT_MUTED,
            );
        }
    }
    resp
}

fn hero_project_tile(
    ui: &mut Ui,
    width: f32,
    title: &str,
    sub: &str,
    accent: bool,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(width, 52.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, title));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let (bg, border) = if resp.hovered() {
            (theme::SURFACE_HOVER, theme::ACCENT)
        } else if accent {
            (theme::PLAY_BG, theme::PLAY_BORDER)
        } else {
            (theme::SURFACE_INPUT, theme::BORDER_INPUT)
        };
        p.rect(
            rect,
            theme::RADIUS_MD,
            bg,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        let max_w = (rect.width() - 18.0).max(40.0);
        let t_font = FontId::proportional(12.0);
        let s_font = FontId::proportional(10.0);
        p.text(
            pos2(rect.left() + 10.0, rect.top() + 17.0),
            Align2::LEFT_CENTER,
            truncate_to_width(p, title, &t_font, max_w),
            t_font,
            theme::TEXT_TITLE,
        );
        p.text(
            pos2(rect.left() + 10.0, rect.bottom() - 14.0),
            Align2::LEFT_CENTER,
            truncate_to_width(p, sub, &s_font, max_w),
            s_font,
            theme::TEXT_MUTED,
        );
    }
    resp
}

pub fn draw_raycast_command_palette(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
    s: UiStrings,
) {
    if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
        state.show_search = false;
        state.search_focus_pending = false;
        return;
    }

    Frame::NONE
        .fill(theme::SURFACE_CARD)
        .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            let mut text_resp = None;
            ui.horizontal(|ui| {
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut state.search_query)
                        .hint_text(s.search_placeholder)
                        .desired_width(ui.available_width() - 62.0),
                );
                if state.search_focus_pending {
                    resp.request_focus();
                    state.search_focus_pending = false;
                }
                text_resp = Some(resp);
                if ui.button(s.close).clicked() {
                    state.show_search = false;
                }
            });
            ui.add_space(6.0);

            let enter_pressed = ui.input(|i| i.key_pressed(egui::Key::Enter))
                && text_resp
                    .as_ref()
                    .is_none_or(|r| r.lost_focus() || r.has_focus());

            let trimmed = state.search_query.trim();
            if !trimmed.is_empty() {
                let candidate = PathBuf::from(trimmed);
                if candidate.exists() {
                    let prefix = match state.lang {
                        Lang::De => "[Öffnen]",
                        Lang::En => "[Open]",
                    };
                    let clicked = ui
                        .selectable_label(false, format!("{prefix} {}", candidate.display()))
                        .clicked();
                    if clicked || enter_pressed {
                        actions.push(UiAction::OpenPath(candidate));
                        state.show_search = false;
                        return;
                    }
                }
            }

            let hits = state.filter_quick_search(session, 8);
            if enter_pressed && let Some(first) = hits.first() {
                activate_search_hit(first, state, actions);
                return;
            }

            if hits.is_empty() {
                ui.label(RichText::new(s.empty_search).color(theme::TEXT_MUTED));
            } else {
                ui.spacing_mut().item_spacing.y = 3.0;
                for hit in &hits {
                    let row_w = ui.available_width();
                    let (rect, resp) = ui.allocate_exact_size(vec2(row_w, 28.0), Sense::click());
                    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, &hit.label));
                    if ui.is_rect_visible(rect) {
                        let p = ui.painter();
                        p.rect(
                            rect,
                            theme::RADIUS_SM,
                            if resp.hovered() {
                                theme::ACCENT_SOFT_HOVER
                            } else {
                                theme::SURFACE_INPUT
                            },
                            Stroke::new(
                                1.0,
                                if resp.hovered() {
                                    theme::PLAY_BORDER
                                } else {
                                    theme::BORDER_INPUT
                                },
                            ),
                            StrokeKind::Inside,
                        );
                        p.text(
                            pos2(rect.left() + 8.0, rect.center().y),
                            Align2::LEFT_CENTER,
                            hit.category,
                            FontId::monospace(9.5),
                            theme::ACCENT,
                        );
                        p.text(
                            pos2(rect.left() + 68.0, rect.center().y),
                            Align2::LEFT_CENTER,
                            &hit.label,
                            FontId::proportional(12.0),
                            theme::TEXT_TITLE,
                        );
                        p.text(
                            pos2(rect.right() - 8.0, rect.center().y),
                            Align2::RIGHT_CENTER,
                            &hit.detail,
                            FontId::monospace(10.0),
                            theme::TEXT_MUTED,
                        );
                    }
                    if resp.clicked() {
                        activate_search_hit(hit, state, actions);
                    }
                }
            }
        });
}

fn activate_search_hit(hit: &SearchHit, state: &mut EditorUiState, actions: &mut Vec<UiAction>) {
    if let Some(preset) = hit.preset {
        actions.push(UiAction::InsertPreset(preset));
    } else if let Some(cmd) = hit.command {
        actions.push(map_quick_command(cmd));
    } else if let Some(id) = &hit.target_id {
        if let Some(act) = crate::gui::studio_61a_state::dispatch_search_sentinel(id) {
            actions.push(act);
        } else {
            actions.push(UiAction::SelectIds(vec![id.clone()]));
        }
    } else if let Some(tool) = hit.tool {
        state.activate_tool(tool);
    }
    state.show_search = false;
    state.search_focus_pending = false;
}

fn map_quick_command(cmd: QuickCommand) -> UiAction {
    match cmd {
        QuickCommand::NewEmpiresStarter => UiAction::NewEmpiresStarter,
        QuickCommand::NewPracticeRoom => UiAction::NewPracticeRoom,
        QuickCommand::OpenFile => UiAction::OpenProject,
        QuickCommand::OpenProjectFolder => UiAction::OpenProjectFolder,
        QuickCommand::Save => UiAction::Save,
        QuickCommand::SaveAs => UiAction::SaveAs,
        QuickCommand::ExportVmf => UiAction::ExportVmf,
        QuickCommand::BumpVersion => UiAction::BumpReleaseVersion,
        QuickCommand::GenerateTerrain => UiAction::GenerateAlpineTerrain,
        QuickCommand::Atmosphere(p) => UiAction::ApplyAtmosphere(p),
        QuickCommand::MinimapOverview => UiAction::ComputeMinimapOverview,
        QuickCommand::IoAudit => UiAction::RunIoAudit,
        QuickCommand::VbspSealCheck => UiAction::VbspSealCheck,
        QuickCommand::CompileOptions => UiAction::ToggleCompilePopover,
        QuickCommand::GuardianAutoFix => UiAction::GuardianAutoFix,
        QuickCommand::TieToEntity => UiAction::OpenTieToEntity,
        QuickCommand::MoveToWorld => UiAction::MoveToWorld,
        QuickCommand::HollowSelection => UiAction::HollowSelection(16.0),
        QuickCommand::StampOpening => UiAction::StampOpeningSelection {
            delete_cutter: true,
        },
        QuickCommand::ConvexMerge => UiAction::ConvexMergeSelection,
        QuickCommand::SnapVertices => UiAction::SnapSelectionVertices(16.0),
        QuickCommand::CenterOrigins => UiAction::CenterSelectionOrigins,
        QuickCommand::OpenArchShapesPopover => UiAction::OpenArchShapesPopover,
        QuickCommand::InsertStairsPlayerClip => UiAction::InsertArchShape {
            shape: ArchShapeParams::Stairs {
                width_hu: 128.0,
                length_hu: 192.0,
                height_hu: 96.0,
                step_count: 8,
                auto_player_clip: true,
            },
            yaw_deg: 0.0,
            tie_to_detail: false,
        },
        QuickCommand::InsertBlastGate => UiAction::InsertBuildRecipe {
            recipe: BuildRecipeKind::MountainTunnelBlastGate,
            yaw_deg: 0.0,
            width_hu: 320.0,
            length_hu: 320.0,
            height_hu: 256.0,
        },
        QuickCommand::ToggleFaceEditSheet => UiAction::ToggleFaceEditSheet,
        QuickCommand::OptimizeLightmaps64p => {
            UiAction::RunSurfaceOp(SurfaceOpKind::OptimizeLightmaps64p)
        }
        QuickCommand::NodrawHiddenFaces => {
            UiAction::RunSurfaceOp(SurfaceOpKind::NodrawHiddenFaces {
                targets: Vec::new(),
            })
        }
        QuickCommand::ToggleMapProperties => UiAction::ToggleMapProperties,
        QuickCommand::ToggleEntityReport => UiAction::ToggleEntityReport,
        QuickCommand::ToggleIoEditor => {
            UiAction::Action42b(crate::gui::studio_42b_state::UiAction42b::ToggleIoEditor)
        }
        QuickCommand::OpenIoSimulator => {
            UiAction::Action42b(crate::gui::studio_42b_state::UiAction42b::OpenIoSimulator)
        }
        QuickCommand::ToggleCordonEdit => {
            UiAction::Action42b(crate::gui::studio_42b_state::UiAction42b::ToggleCordonEditMode)
        }
        QuickCommand::TogglePortals => {
            UiAction::Action42b(crate::gui::studio_42b_state::UiAction42b::ToggleShowPortals)
        }
        QuickCommand::HotpatchEntities => {
            UiAction::Action42b(crate::gui::studio_42b_state::UiAction42b::HotpatchEntities)
        }
        QuickCommand::OpenPasteSpecial => {
            UiAction::Action43a(crate::gui::studio_43a_state::UiAction43a::OpenPasteSpecial)
        }
        QuickCommand::CreateFuncInstance => UiAction::Action43a(
            crate::gui::studio_43a_state::UiAction43a::OpenInstancePrompt(
                crate::gui::studio_43a_state::InstancePromptMode::CreateInstance,
            ),
        ),
        QuickCommand::SaveAsPrefab => UiAction::Action43a(
            crate::gui::studio_43a_state::UiAction43a::OpenInstancePrompt(
                crate::gui::studio_43a_state::InstancePromptMode::SavePrefab,
            ),
        ),
        QuickCommand::AddCameraBookmark => {
            UiAction::Action43a(crate::gui::studio_43a_state::UiAction43a::AddCameraBookmark)
        }
        QuickCommand::SetKeymapProfile(profile) => UiAction::Action43a(
            crate::gui::studio_43a_state::UiAction43a::SetKeymapProfile(profile),
        ),
        QuickCommand::ResetZCutaway => {
            UiAction::Action43a(crate::gui::studio_43a_state::UiAction43a::ClearZCutaway)
        }
        QuickCommand::OpenAudioVfxBrowser => UiAction::Action43b(
            crate::gui::studio_43b_state::UiAction43b::OpenAudioVfxBrowser(
                crate::gui::studio_43b_state::AudioVfxTab::Sounds,
            ),
        ),
    }
}

pub fn draw_left_inline_cards(
    ui: &mut Ui,
    state: &mut EditorUiState,
    actions: &mut Vec<UiAction>,
    s: UiStrings,
) {
    if state.pending_discard.is_some() {
        let (title, save_lbl, discard_lbl) = match state.lang {
            Lang::De => ("Ungespeicherte Änderungen", "Speichern", "Verwerfen"),
            Lang::En => ("Unsaved changes", "Save", "Discard"),
        };
        Frame::NONE
            .fill(theme::SURFACE_CARD)
            .stroke(Stroke::new(1.0, theme::WARN))
            .corner_radius(theme::RADIUS_MD)
            .inner_margin(Margin::symmetric(12, 8))
            .show(ui, |ui| {
                ui.set_max_width(420.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(title).color(theme::WARN).strong());
                    if ui.button(save_lbl).clicked() {
                        actions.push(UiAction::SaveAndProceedDiscard);
                    }
                    if ui.button(discard_lbl).clicked() {
                        actions.push(UiAction::ConfirmDiscard);
                    }
                    if ui.button(s.close).clicked() {
                        state.pending_discard = None;
                    }
                });
            });
    }
    if let Some((msg_de, msg_en)) = state.leak_banner.clone() {
        let text = match state.lang {
            Lang::De => msg_de,
            Lang::En => msg_en,
        };
        Frame::NONE
            .fill(theme::SURFACE_CARD)
            .stroke(Stroke::new(1.0, theme::ERROR_BORDER))
            .corner_radius(theme::RADIUS_MD)
            .inner_margin(Margin::symmetric(12, 8))
            .show(ui, |ui| {
                let card_w = ui.available_width().clamp(260.0, 440.0);
                ui.set_width(card_w);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(s.leak_title)
                            .color(theme::ERROR_TEXT)
                            .strong(),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.button(s.close).clicked() {
                            state.leak_banner = None;
                        }
                    });
                });
                ui.add_space(3.0);
                ui.add(egui::Label::new(RichText::new(text).size(11.5).color(theme::TEXT)).wrap());
            });
    }

    if state.show_cheatsheet {
        draw_cheat_sheet(ui, state, actions, s);
    }

    if state.show_about_card {
        theme::studio_card_frame().show(ui, |ui| {
            ui.set_max_width(360.0);
            ui.horizontal(|ui| {
                let (lrect, _) = ui.allocate_exact_size(vec2(18.0, 18.0), Sense::hover());
                paint_omni_logo(ui.painter(), lrect);
                ui.label(
                    RichText::new(format!("Mapire {}", crate::APP_VERSION))
                        .size(13.5)
                        .color(theme::TEXT_TITLE)
                        .strong(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button(s.close).clicked() {
                        state.show_about_card = false;
                    }
                });
            });
            ui.label(
                RichText::new(s.about_subtitle)
                    .size(11.5)
                    .color(theme::ACCENT),
            );
            ui.add_space(4.0);
            ui.label(
                RichText::new(s.about_body)
                    .size(11.5)
                    .color(theme::TEXT_MUTED),
            );
        });
    }
}
