//! Inline non-modal Brush Operations (`Ops ▾`) popover card (`BAUPLAN.md` Paket 4.1a).
//!
//! Hosts Safe-CSG (`Hollow`, `Opening Stamp`, `Convex Merge`), Vertex Snap/Weld,
//! `Align` (X/Y/Z × Min/Center/Max), `Distribute` (X/Y/Z + Equal Gaps), and `Center Origins`.
//! Zero modal popups (`egui::Window`/`Modal` prohibited) and zero rest-chrome budget cost.

use egui::{Align, Button, DragValue, Frame, Layout, Margin, RichText, Stroke, Ui, vec2};
use omni_session::{AlignAxis, AlignMode, Session};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::state::EditorUiState;
use crate::gui::theme;

/// Renders the inline non-modal Safe-CSG / Snap / Align / Distribute popover card.
pub fn draw_brush_ops_popover(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let sel_count = session.selection().len();
    let has_brush_ent = session.selection().iter().any(|id| {
        session
            .map()
            .entities
            .iter()
            .any(|e| &e.id == id && e.is_brush_entity())
    });

    Frame::NONE
        .fill(theme::SURFACE_CARD)
        .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            let content_w = 340.0;
            ui.set_width(content_w);

            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(if de { "Block-Operationen" } else { "Brush Ops" })
                        .size(13.5)
                        .color(theme::TEXT_TITLE)
                        .strong(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button(if de { "Schließen" } else { "Close" }).clicked() {
                        state.show_brush_ops_popover = false;
                    }
                });
            });
            ui.add_space(3.0);
            ui.separator();
            ui.add_space(3.0);

            let body_max_h = (ui.available_height() - 4.0).clamp(140.0, 420.0);
            egui::ScrollArea::vertical()
                .id_salt("omni_brush_ops_scroll")
                .max_height(body_max_h)
                .show(ui, |ui| {
                    ui.set_width(content_w - 4.0);
                    ui.spacing_mut().item_spacing.y = 4.0;
                    draw_brush_ops_body(ui, state, sel_count, has_brush_ent, de, actions);
                });
        });
}

fn draw_brush_ops_body(
    ui: &mut Ui,
    state: &mut EditorUiState,
    sel_count: usize,
    has_brush_ent: bool,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    // Section 1: Safe-CSG
    section_label(ui, if de { "Sicheres CSG" } else { "Safe CSG" });
    ui.horizontal(|ui| {
        let hollow_lbl = if de { "Aushöhlen" } else { "Hollow" };
        ui.add(
            DragValue::new(&mut state.hollow_thickness_hu)
                .speed(2.0)
                .range(-256.0..=256.0)
                .suffix(" HU"),
        );
        let valid_thick = state.hollow_thickness_hu.abs() >= 1.0;
        if ui
            .add_enabled(sel_count >= 1 && valid_thick, op_btn(hollow_lbl, false))
            .on_disabled_hover_text(if de {
                "Wandstärke muss mindestens 1 HU betragen."
            } else {
                "Wall thickness must be >= 1 HU."
            })
            .clicked()
        {
            actions.push(UiAction::HollowSelection(state.hollow_thickness_hu));
        }
    });
    ui.horizontal(|ui| {
        let stamp_lbl = if de {
            "Öffnung stanzen"
        } else {
            "Stamp Opening"
        };
        let del_lbl = if de {
            "Ausstecher löschen"
        } else {
            "Delete cutter"
        };
        if ui
            .add_enabled(sel_count >= 2, op_btn(stamp_lbl, false))
            .on_hover_text(if de {
                "Kleinster ausgewählter Block dient als Ausstecher."
            } else {
                "Smallest selected block acts as the opening cutter."
            })
            .clicked()
        {
            actions.push(UiAction::StampOpeningSelection {
                delete_cutter: state.stamp_delete_cutter,
            });
        }
        ui.checkbox(&mut state.stamp_delete_cutter, del_lbl);
    });
    ui.horizontal(|ui| {
        let merge_lbl = if de {
            "Konvex verschmelzen  Strg+M"
        } else {
            "Convex Merge  Ctrl+M"
        };
        if ui
            .add_enabled(sel_count >= 2, op_btn(merge_lbl, true))
            .clicked()
        {
            actions.push(UiAction::ConvexMergeSelection);
        }
    });

    ui.add_space(6.0);
    ui.separator();
    ui.add_space(4.0);

    // Section 2: Vertex Snap & Weld
    section_label(ui, if de { "Ecken einrasten" } else { "Vertices" });
    ui.horizontal(|ui| {
        let grid_lbl = if de {
            format!("Auf {} HU rasten", state.grid_size)
        } else {
            format!("Snap Verts ({} HU)", state.grid_size)
        };
        if ui
            .add_enabled(sel_count >= 1, op_btn(&grid_lbl, false))
            .clicked()
        {
            actions.push(UiAction::SnapSelectionVertices(f64::from(
                state.grid_size.max(1),
            )));
        }
        let weld_lbl = if de {
            "Schweißen (4 HU)"
        } else {
            "Weld Near (4 HU)"
        };
        if ui
            .add_enabled(sel_count >= 1, op_btn(weld_lbl, false))
            .clicked()
        {
            actions.push(UiAction::WeldSelectionVertices(4.0));
        }
    });

    ui.add_space(6.0);
    ui.separator();
    ui.add_space(4.0);

    // Section 3: Align (X/Y/Z × Min/Center/Max)
    section_label(
        ui,
        if de {
            "Ausrichten (>= 2)"
        } else {
            "Align (>= 2)"
        },
    );
    for (ax, ax_lbl) in [
        (AlignAxis::X, "X"),
        (AlignAxis::Y, "Y"),
        (AlignAxis::Z, "Z"),
    ] {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(ax_lbl)
                    .monospace()
                    .size(11.0)
                    .color(match ax {
                        AlignAxis::X => theme::AXIS_X,
                        AlignAxis::Y => theme::AXIS_Y,
                        AlignAxis::Z => theme::AXIS_Z,
                    }),
            );
            for (mode, m_lbl) in [
                (AlignMode::Min, "Min"),
                (AlignMode::Center, if de { "Mitte" } else { "Center" }),
                (AlignMode::Max, "Max"),
            ] {
                if ui.add_enabled(sel_count >= 2, mini_op_btn(m_lbl)).clicked() {
                    actions.push(UiAction::AlignSelection(ax, mode));
                }
            }
        });
    }

    ui.add_space(6.0);
    ui.separator();
    ui.add_space(4.0);

    // Section 4: Distribute (X/Y/Z + Equal Gaps)
    section_label(
        ui,
        if de {
            "Verteilen (>= 3)"
        } else {
            "Distribute (>= 3)"
        },
    );
    ui.horizontal(|ui| {
        for (ax, ax_lbl) in [
            (AlignAxis::X, "X"),
            (AlignAxis::Y, "Y"),
            (AlignAxis::Z, "Z"),
        ] {
            if ui
                .add_enabled(sel_count >= 3, mini_op_btn(ax_lbl))
                .clicked()
            {
                actions.push(UiAction::DistributeSelection(
                    ax,
                    state.distribute_equal_gaps,
                ));
            }
        }
        ui.checkbox(
            &mut state.distribute_equal_gaps,
            if de { "Gleiche Lücken" } else { "Equal gaps" },
        );
    });

    if has_brush_ent {
        ui.add_space(4.0);
        ui.separator();
        ui.add_space(3.0);
        let orig_lbl = if de {
            "Origins zentrieren"
        } else {
            "Center Origins"
        };
        if ui.add(op_btn(orig_lbl, false)).clicked() {
            actions.push(UiAction::CenterSelectionOrigins);
        }
    }
}

fn section_label(ui: &mut Ui, label: &str) {
    ui.label(
        RichText::new(label)
            .size(10.5)
            .color(theme::ACCENT)
            .strong(),
    );
}

fn op_btn(label: &str, accent: bool) -> Button<'static> {
    Button::new(RichText::new(label.to_owned()).size(11.5).color(if accent {
        theme::PLAY_TEXT
    } else {
        theme::TEXT
    }))
    .fill(if accent {
        theme::PLAY_BG
    } else {
        theme::SURFACE_INPUT
    })
    .stroke(Stroke::new(
        1.0,
        if accent {
            theme::PLAY_BORDER
        } else {
            theme::BORDER_INPUT
        },
    ))
    .min_size(vec2(0.0, 24.0))
}

fn mini_op_btn(label: &str) -> Button<'static> {
    Button::new(
        RichText::new(label.to_owned())
            .size(11.0)
            .color(theme::TEXT),
    )
    .fill(theme::SURFACE_INPUT)
    .stroke(Stroke::new(1.0, theme::BORDER_INPUT))
    .min_size(vec2(54.0, 22.0))
}
