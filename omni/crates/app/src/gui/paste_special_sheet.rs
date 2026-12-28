//! Non-modal inline `Paste Special` / Array-Cloner sheet (`Linear | Radial | Grid | Spline`).
//! Zero modal popups (`egui::Window`/`Modal`); all `DragValue`s are strictly AccessKit-labelled.

use egui::{Align, Frame, Layout, Margin, RichText, Role, Stroke, Ui, WidgetInfo};
use omni_session::Session;

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::state::EditorUiState;
use crate::gui::studio_43a_state::{PasteSpecialTab, UiAction43a};
use crate::gui::studio_controls::{SegItem, segmented_switch};
use crate::gui::theme;
use crate::gui::tools_helpers::selection_bounds;

/// Renders the non-modal inline `Paste Special` card inside `CentralPanel`.
pub fn draw_paste_special_sheet(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let has_sel = !session.selection().is_empty();
    let sel_center = selection_bounds(session).map(|b| b.center().to_array());

    Frame::NONE
        .fill(theme::SURFACE_CARD)
        .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            let w = 388.0_f32.min((ui.available_width()).max(260.0));
            ui.set_width(w);
            ui.spacing_mut().item_spacing.y = 7.0;

            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Paste Special / Array")
                        .size(13.0)
                        .color(theme::TEXT_TITLE)
                        .strong(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button(if de { "Schließen" } else { "Close" }).clicked() {
                        state.studio_43a.paste_special_open = false;
                    }
                });
            });

            let tab = state.studio_43a.paste_draft.tab;
            let items = [
                SegItem {
                    label: "Linear",
                    active: tab == PasteSpecialTab::Linear,
                    enabled: true,
                },
                SegItem {
                    label: "Radial",
                    active: tab == PasteSpecialTab::Radial,
                    enabled: true,
                },
                SegItem {
                    label: if de { "Gitter" } else { "Grid" },
                    active: tab == PasteSpecialTab::Grid,
                    enabled: true,
                },
                SegItem {
                    label: "Spline",
                    active: tab == PasteSpecialTab::Spline,
                    enabled: true,
                },
            ];
            if let Some(idx) = segmented_switch(ui, "omni_paste_special_tabs", w, 26.0, &items) {
                state.studio_43a.paste_draft.tab = match idx {
                    0 => PasteSpecialTab::Linear,
                    1 => PasteSpecialTab::Radial,
                    2 => PasteSpecialTab::Grid,
                    _ => PasteSpecialTab::Spline,
                };
            }

            ui.separator();

            match state.studio_43a.paste_draft.tab {
                PasteSpecialTab::Linear => draw_linear_tab(ui, state, de),
                PasteSpecialTab::Radial => draw_radial_tab(ui, state, de, sel_center),
                PasteSpecialTab::Grid => draw_grid_tab(ui, state, de),
                PasteSpecialTab::Spline => draw_spline_tab(ui, state, de, sel_center),
            }

            ui.separator();

            let num_lbl = if de {
                "Targetnames & I/O nummerieren"
            } else {
                "Number targetnames & I/O"
            };
            let num_cb = ui.checkbox(&mut state.studio_43a.paste_draft.auto_number_names, num_lbl);
            crate::gui::help_tips::with_help_tip(num_cb, ui, num_lbl);

            ui.horizontal(|ui| {
                if !has_sel {
                    ui.label(
                        RichText::new(if de {
                            "Erst Auswahl treffen"
                        } else {
                            "Select an object first"
                        })
                        .size(11.0)
                        .color(theme::WARN),
                    );
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let create_lbl = if de { "Erzeugen" } else { "Create" };
                    if ui
                        .add_enabled(has_sel, egui::Button::new(create_lbl))
                        .clicked()
                    {
                        actions.push(UiAction::Action43a(UiAction43a::ApplyPasteSpecial));
                    }
                    if ui.button(if de { "Abbrechen" } else { "Cancel" }).clicked() {
                        state.studio_43a.paste_special_open = false;
                    }
                });
            });
        });
}

fn draw_linear_tab(ui: &mut Ui, state: &mut EditorUiState, de: bool) {
    let d = &mut state.studio_43a.paste_draft;
    ui.horizontal(|ui| {
        let lbl = ui.label(if de { "Anzahl" } else { "Count" });
        ui.add(egui::DragValue::new(&mut d.linear_count).range(1..=512))
            .labelled_by(lbl.id);
    });
    labeled_vec3_row(
        ui,
        if de { "Versatz (HU)" } else { "Offset (HU)" },
        ["Offset X", "Offset Y", "Offset Z"],
        &mut d.linear_offset,
        1.0,
    );
    labeled_vec3_row(
        ui,
        if de { "Drehung (°)" } else { "Rot Step (°)" },
        ["Rot X", "Rot Y", "Rot Z"],
        &mut d.linear_rot_step_deg,
        1.0,
    );
}

fn draw_radial_tab(ui: &mut Ui, state: &mut EditorUiState, de: bool, sel_center: Option<[f64; 3]>) {
    let d = &mut state.studio_43a.paste_draft;
    ui.horizontal(|ui| {
        let lbl = ui.label(if de { "Kopien" } else { "Copies" });
        ui.add(egui::DragValue::new(&mut d.radial_count).range(1..=512))
            .labelled_by(lbl.id);
        let z_lbl = ui.label(if de { "Z-Schritt" } else { "Z Step" });
        ui.add(egui::DragValue::new(&mut d.radial_height_step_hu).speed(1.0))
            .labelled_by(z_lbl.id);
    });
    ui.horizontal(|ui| {
        let lbl = ui.label(if de { "Winkel (°)" } else { "Angle (°)" });
        ui.add(
            egui::DragValue::new(&mut d.radial_total_angle_deg)
                .range(-3600.0..=3600.0)
                .speed(1.0),
        )
        .labelled_by(lbl.id);
        for preset in [90.0_f64, 180.0, 360.0] {
            if ui.small_button(format!("{preset:.0}°")).clicked() {
                d.radial_total_angle_deg = preset;
            }
        }
    });
    labeled_vec3_row(
        ui,
        "Pivot (HU)",
        ["Pivot X", "Pivot Y", "Pivot Z"],
        &mut d.radial_pivot,
        1.0,
    );
    if let Some(center) = sel_center
        && ui
            .small_button(if de {
                "Auswahl-Mitte"
            } else {
                "Selection Center"
            })
            .clicked()
    {
        d.radial_pivot = center;
    }
    let rot_lbl = if de {
        "Objekte mitdrehen"
    } else {
        "Rotate items along ring"
    };
    let rot_cb = ui.checkbox(&mut d.radial_rotate_items, rot_lbl);
    crate::gui::help_tips::with_help_tip(rot_cb, ui, rot_lbl);
}

fn draw_grid_tab(ui: &mut Ui, state: &mut EditorUiState, de: bool) {
    let d = &mut state.studio_43a.paste_draft;
    ui.horizontal(|ui| {
        ui.label(if de { "Anzahl" } else { "Counts" });
        let [gx, gy, gz] = &mut d.grid_counts;
        for (lbl_txt, val) in [("X", gx), ("Y", gy), ("Z", gz)] {
            let lbl = ui.label(lbl_txt);
            ui.add(egui::DragValue::new(val).range(1..=64))
                .labelled_by(lbl.id);
        }
    });
    labeled_vec3_row(
        ui,
        if de { "Abstand (HU)" } else { "Spacing (HU)" },
        ["Space X", "Space Y", "Space Z"],
        &mut d.grid_spacing,
        1.0,
    );
}

fn draw_spline_tab(ui: &mut Ui, state: &mut EditorUiState, de: bool, sel_center: Option<[f64; 3]>) {
    let d = &mut state.studio_43a.paste_draft;
    ui.horizontal(|ui| {
        let lbl = ui.label(if de { "Kopien" } else { "Copies" });
        ui.add(egui::DragValue::new(&mut d.spline_count).range(1..=512))
            .labelled_by(lbl.id);
        let tan_lbl = if de {
            "An Tangente ausrichten"
        } else {
            "Align to tangent"
        };
        let tan_cb = ui.checkbox(&mut d.spline_align_tangent, tan_lbl);
        crate::gui::help_tips::with_help_tip(tan_cb, ui, tan_lbl);
    });

    let mut remove_idx = None;
    egui::ScrollArea::vertical()
        .id_salt("omni_paste_spline_pts")
        .max_height(132.0)
        .show(ui, |ui| {
            let count = d.spline_points.len();
            for (idx, pt) in d.spline_points.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    let [px, py, pz] = pt;
                    for (axis, v) in [("X", px), ("Y", py), ("Z", pz)] {
                        let lbl = ui.label(format!("P{idx} {axis}"));
                        ui.add(
                            egui::DragValue::new(v)
                                .speed(2.0)
                                .max_decimals(1)
                                .custom_formatter(|n, _| {
                                    if (n - n.round()).abs() < 1e-4 {
                                        format!("{n:.0}")
                                    } else {
                                        format!("{n:.1}")
                                    }
                                }),
                        )
                        .labelled_by(lbl.id);
                    }
                    if count > 2 {
                        let del = ui.small_button("X");
                        del.widget_info(|| {
                            WidgetInfo::labeled(
                                Role::Button,
                                true,
                                if de {
                                    format!("Punkt {} entfernen", idx + 1)
                                } else {
                                    format!("Remove point {}", idx + 1)
                                },
                            )
                        });
                        if del.clicked() {
                            remove_idx = Some(idx);
                        }
                    }
                });
            }
        });
    if let Some(idx) = remove_idx {
        d.spline_points.remove(idx);
    }

    ui.horizontal(|ui| {
        if ui
            .small_button(if de { "+ Punkt" } else { "+ Point" })
            .clicked()
        {
            let next = d
                .spline_points
                .last()
                .map(|p| [p[0] + 128.0, p[1], p[2]])
                .unwrap_or([0.0, 0.0, 0.0]);
            d.spline_points.push(next);
        }
        if let Some(center) = sel_center
            && ui
                .small_button(if de {
                    "P0 = Auswahl-Mitte"
                } else {
                    "P0 = Selection Center"
                })
                .clicked()
            && let Some(p0) = d.spline_points.first_mut()
        {
            *p0 = center;
        }
    });
}

fn labeled_vec3_row(
    ui: &mut Ui,
    title: &str,
    axis_ids: [&str; 3],
    vals: &mut [f64; 3],
    speed: f64,
) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(title).size(11.0).color(theme::TEXT_MUTED));
    });
    ui.horizontal(|ui| {
        let [vx, vy, vz] = vals;
        for (axis, v) in [(axis_ids[0], vx), (axis_ids[1], vy), (axis_ids[2], vz)] {
            let lbl = ui.label(axis);
            ui.add(egui::DragValue::new(v).speed(speed).max_decimals(1))
                .labelled_by(lbl.id);
        }
    });
}
