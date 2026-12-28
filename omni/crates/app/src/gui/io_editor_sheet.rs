//! Non-modal inline Visual Entity I/O Editor & Empires Logic Simulator sheet plus the compact
//! Right Inspector `Entity I/O` accordion body (`BAUPLAN.md` Paket 4.2b).

use egui::{Align, Frame, Layout, Margin, Rect, RichText, Role, Stroke, Ui, WidgetInfo, pos2};
use omni_session::{Entity, Session};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::inspector_smartedit::collect_map_targetnames;
use crate::gui::io_editor_rows::draw_io_row_editor;
use crate::gui::io_simulator_panel::draw_io_simulator_panel;
use crate::gui::state::EditorUiState;
use crate::gui::studio_42b_state::{IoDraftRow, IoEditorTab, IoPipetteMode, UiAction42b};
use crate::gui::studio_controls::{SegItem, segmented_switch};
use crate::gui::theme;

/// Renders the compact Right Inspector `Entity I/O` accordion body with delete (`X`),
/// `3D I/O Arrows` toggle, and `I/O Editor & Simulator` button.
pub(crate) fn draw_inspector_io_body(
    ui: &mut Ui,
    lang: Lang,
    show_io_arrows: &mut bool,
    entity: &Entity,
    actions: &mut Vec<UiAction>,
) {
    let de = lang == Lang::De;
    if entity.connections.is_empty() {
        ui.label(
            RichText::new(if de {
                "Keine I/O-Verbindungen."
            } else {
                "No I/O connections."
            })
            .size(11.0)
            .color(theme::TEXT_SUBTLE),
        );
    } else {
        for (idx, conn) in entity.connections.iter().enumerate() {
            ui.horizontal(|ui| {
                let text = if conn.parameter.is_empty() {
                    format!("{} -> {}:{}", conn.output, conn.target, conn.input)
                } else {
                    format!(
                        "{} -> {}:{} ({})",
                        conn.output, conn.target, conn.input, conn.parameter
                    )
                };
                ui.add(
                    egui::Label::new(
                        RichText::new(text)
                            .monospace()
                            .size(10.5)
                            .color(theme::TEXT),
                    )
                    .truncate(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let del = ui.small_button("X");
                    del.widget_info(|| {
                        WidgetInfo::labeled(
                            Role::Button,
                            true,
                            format!("Delete connection {}", idx + 1),
                        )
                    });
                    if del.clicked() {
                        actions.push(UiAction::Action42b(UiAction42b::DeleteIoConnection {
                            target: entity.id.clone(),
                            index: idx,
                        }));
                    }
                });
            });
        }
    }

    ui.add_space(4.0);
    let arr_lbl = if de { "3D I/O-Pfeile" } else { "3D I/O Arrows" };
    crate::gui::help_tips::with_help_tip(ui.checkbox(show_io_arrows, arr_lbl), ui, arr_lbl);
    let open_lbl = if de {
        "I/O-Editor & Simulator"
    } else {
        "I/O Editor & Simulator"
    };
    let open_btn = ui.add_sized([ui.available_width(), 24.0], egui::Button::new(open_lbl));
    if crate::gui::help_tips::with_help_tip(open_btn, ui, open_lbl).clicked() {
        actions.push(UiAction::Action42b(UiAction42b::OpenIoEditor));
    }
}

/// Anchors the non-modal inline I/O Editor & Simulator card inside `CentralPanel`.
pub(crate) fn draw_central_42b_sheets(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    if !state.studio_42b.io_editor_open {
        return;
    }
    let card_w = 620.0_f32.min((panel_rect.width() - 24.0).max(320.0));
    let max_h = (panel_rect.height() - 96.0).max(240.0);
    egui::Area::new(egui::Id::unique("omni_io_editor_sheet"))
        .fixed_pos(pos2(panel_rect.left() + 12.0, panel_rect.top() + 48.0))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_max_width(card_w);
            ui.set_max_height(max_h);
            draw_io_editor_sheet(ui, state, session, card_w, actions);
        });
}

fn draw_io_editor_sheet(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    card_w: f32,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let frame = Frame::NONE
        .fill(theme::SURFACE_CARD)
        .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::same(12));

    frame.show(ui, |ui| {
        ui.set_width((card_w - 24.0).max(280.0));
        let inner_w = ui.available_width();
        ui.spacing_mut().item_spacing.y = 6.0;

        // Header
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(if de {
                    "I/O-Editor & Simulator"
                } else {
                    "I/O Editor & Simulator"
                })
                .size(13.5)
                .color(theme::TEXT_TITLE)
                .strong(),
            );
            if let Some(pip) = state.studio_42b.io_pipette {
                let tag = match pip {
                    IoPipetteMode::EditingRow(i) => format!("[Pipette #{}]", i + 1),
                    IoPipetteMode::NewRow => "[Pipette +]".to_owned(),
                };
                ui.label(RichText::new(tag).size(10.5).color(theme::WARN).strong());
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let close_lbl = if de { "Schließen" } else { "Close" };
                if ui.button(close_lbl).clicked() {
                    actions.push(UiAction::Action42b(UiAction42b::CloseIoEditor));
                }
            });
        });

        let tabs = [
            SegItem {
                label: if de { "Verbindungen" } else { "Connections" },
                active: state.studio_42b.io_editor_tab == IoEditorTab::Connections,
                enabled: true,
            },
            SegItem {
                label: if de {
                    "Empires-Simulator"
                } else {
                    "Empires Simulator"
                },
                active: state.studio_42b.io_editor_tab == IoEditorTab::Simulator,
                enabled: true,
            },
        ];
        if let Some(idx) = segmented_switch(ui, "omni_io_editor_tabs", inner_w, 26.0, &tabs) {
            state.studio_42b.io_editor_tab = if idx == 0 {
                IoEditorTab::Connections
            } else {
                IoEditorTab::Simulator
            };
        }

        ui.separator();

        match state.studio_42b.io_editor_tab {
            IoEditorTab::Connections => {
                draw_connections_tab(ui, state, session, inner_w, actions);
            }
            IoEditorTab::Simulator => {
                draw_io_simulator_panel(ui, state, inner_w, actions);
            }
        }
    });
}

fn draw_connections_tab(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    inner_w: f32,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let selected_entity = session
        .selection()
        .into_iter()
        .find_map(|id| session.map().entities.iter().find(|e| e.id == id));

    let Some(entity) = selected_entity else {
        ui.label(
            RichText::new(if de {
                "Bitte zuerst ein Objekt im 3D-Fenster oder in der Szene auswählen."
            } else {
                "Select an object in the 3D view or Scene list to edit its event connections."
            })
            .size(11.0)
            .color(theme::TEXT_MUTED),
        );
        return;
    };

    let rev = session.revision();
    if !ui.ctx().egui_is_using_pointer()
        && (state.studio_42b.io_draft_entity.as_deref() != Some(entity.id.as_str())
            || state.studio_42b.io_draft_rev != rev)
    {
        state.studio_42b.io_draft_entity = Some(entity.id.clone());
        state.studio_42b.io_draft_rev = rev;
        state.studio_42b.io_drafts = entity
            .connections
            .iter()
            .map(IoDraftRow::from_connection)
            .collect();
    }

    let ent_label = entity
        .name
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(&entity.id);
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(format!("{ent_label}  ({})", entity.classname))
                .size(11.0)
                .color(theme::ACCENT)
                .strong(),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.checkbox(
                &mut state.studio_42b.show_io_arrows,
                if de { "3D-Pfeile" } else { "3D Arrows" },
            );
        });
    });

    let src_outputs: Vec<String> = session
        .fgd_class(&entity.classname)
        .map(|f| f.outputs.into_iter().map(|o| o.name).collect())
        .unwrap_or_default();
    let targetnames = collect_map_targetnames(session);

    let scroll_h = (ui.available_height() - 108.0).clamp(90.0, 260.0);
    let mut commit_all = false;
    let mut remove_idx = None;
    let mut validation_error: Option<String> = None;

    egui::ScrollArea::vertical()
        .id_salt("omni_io_rows_scroll")
        .max_height(scroll_h)
        .show(ui, |ui| {
            ui.set_width((inner_w - 6.0).max(260.0));
            if state.studio_42b.io_drafts.is_empty() {
                ui.label(
                    RichText::new(if de {
                        "Keine Verbindungen vorhanden."
                    } else {
                        "No connections yet."
                    })
                    .size(11.0)
                    .color(theme::TEXT_SUBTLE),
                );
            }
            for idx in 0..state.studio_42b.io_drafts.len() {
                let row_target = state.studio_42b.io_drafts[idx].target.clone();
                let target_inputs = resolve_target_inputs(session, &row_target);
                let pip_active =
                    state.studio_42b.io_pipette == Some(IoPipetteMode::EditingRow(idx));
                let row = &mut state.studio_42b.io_drafts[idx];
                let (save_hit, del_hit, pip_hit) = draw_io_row_editor(
                    ui,
                    ("io_row", idx),
                    idx + 1,
                    row,
                    &src_outputs,
                    &targetnames,
                    &target_inputs,
                    pip_active,
                    false,
                    de,
                );
                if pip_hit {
                    actions.push(UiAction::Action42b(UiAction42b::StartIoPipette(
                        IoPipetteMode::EditingRow(idx),
                    )));
                }
                if del_hit {
                    remove_idx = Some(idx);
                }
                if save_hit {
                    commit_all = true;
                }
                ui.add_space(4.0);
            }
        });

    if let Some(idx) = remove_idx {
        state.studio_42b.io_drafts.remove(idx);
        commit_all = true;
    }

    if commit_all {
        match collect_connections(&state.studio_42b.io_drafts) {
            Ok(connections) => {
                actions.push(UiAction::Action42b(UiAction42b::CommitIoConnections {
                    target: entity.id.clone(),
                    connections,
                }));
            }
            Err(err) => validation_error = Some(err),
        }
    }

    ui.separator();
    ui.label(
        RichText::new(if de {
            "+ VERBINDUNG HINZUFÜGEN"
        } else {
            "+ ADD CONNECTION"
        })
        .size(10.0)
        .color(theme::TEXT_SUBTLE)
        .strong(),
    );

    let new_target = state.studio_42b.new_io_row.target.clone();
    let new_inputs = resolve_target_inputs(session, &new_target);
    let new_pip_active = state.studio_42b.io_pipette == Some(IoPipetteMode::NewRow);
    let (add_hit, _, new_pip_hit) = draw_io_row_editor(
        ui,
        ("io_new", 0),
        0,
        &mut state.studio_42b.new_io_row,
        &src_outputs,
        &targetnames,
        &new_inputs,
        new_pip_active,
        true,
        de,
    );
    if new_pip_hit {
        actions.push(UiAction::Action42b(UiAction42b::StartIoPipette(
            IoPipetteMode::NewRow,
        )));
    }
    if add_hit {
        match collect_connections(&state.studio_42b.io_drafts) {
            Err(err) => {
                validation_error = Some(if de {
                    format!("Vorhandene Verbindung ungültig: {err}")
                } else {
                    format!("Fix existing draft row first: {err}")
                });
            }
            Ok(mut conns) => match state.studio_42b.new_io_row.to_connection() {
                Ok(new_conn) => {
                    conns.push(new_conn);
                    state.studio_42b.new_io_row = IoDraftRow::default();
                    actions.push(UiAction::Action42b(UiAction42b::CommitIoConnections {
                        target: entity.id.clone(),
                        connections: conns,
                    }));
                }
                Err(err) => validation_error = Some(err),
            },
        }
    }

    if let Some(err) = validation_error {
        ui.label(RichText::new(err).size(10.5).color(theme::ERROR_TEXT));
    }
}

fn collect_connections(rows: &[IoDraftRow]) -> Result<Vec<omni_session::IoConnection>, String> {
    rows.iter().map(IoDraftRow::to_connection).collect()
}

fn resolve_target_inputs(session: &Session, target: &str) -> Vec<String> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let clean = trimmed
        .strip_suffix('*')
        .unwrap_or(trimmed)
        .to_ascii_lowercase();
    let entity = session.map().entities.iter().find(|e| {
        e.id.eq_ignore_ascii_case(trimmed)
            || e.properties.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("targetname")
                    && (v.trim().eq_ignore_ascii_case(trimmed)
                        || (trimmed.ends_with('*')
                            && v.trim().to_ascii_lowercase().starts_with(&clean)))
            })
            || e.name
                .as_deref()
                .is_some_and(|n| n.trim().eq_ignore_ascii_case(trimmed))
    });
    let Some(ent) = entity else {
        return vec!["Kill".to_owned(), "AddOutput".to_owned()];
    };
    let mut inputs: Vec<String> = session
        .fgd_class(&ent.classname)
        .map(|f| f.inputs.into_iter().map(|i| i.name).collect())
        .unwrap_or_default();
    if !inputs.iter().any(|n| n.eq_ignore_ascii_case("AddOutput")) {
        inputs.push("AddOutput".to_owned());
    }
    inputs
}
