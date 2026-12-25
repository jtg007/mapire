//! Editable row widget for the Visual Entity I/O Editor (`io_editor_sheet.rs`), pairing
//! free-text `TextEdit::singleline` with compact FGD suggestion `ComboBox` (`"v"`) pickers for
//! `Output`, `Target`, and `Input` so special targets (`!caller`, `!activator`) and custom ports
//! (`OnUser1`) are always editable.

use egui::{Frame, Margin, Role, Stroke, Ui, WidgetInfo, vec2};

use crate::gui::studio_42b_state::IoDraftRow;
use crate::gui::theme;

/// Renders one editable connection row (`is_new = true` for the bottom `+ Add` row).
/// Returns `(primary_clicked, delete_clicked, pipette_clicked)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_io_row_editor(
    ui: &mut Ui,
    salt: (&str, usize),
    row_num: usize,
    row: &mut IoDraftRow,
    outputs: &[String],
    targetnames: &[String],
    inputs: &[String],
    pip_active: bool,
    is_new: bool,
    de: bool,
) -> (bool, bool, bool) {
    let mut primary_clicked = false;
    let mut delete_clicked = false;
    let mut pipette_clicked = false;
    let tag = if is_new {
        "new".to_owned()
    } else {
        row_num.to_string()
    };

    Frame::NONE
        .fill(theme::SURFACE_INPUT)
        .stroke(Stroke::new(1.0, theme::BORDER_INPUT))
        .corner_radius(theme::RADIUS_SM)
        .inner_margin(Margin::same(6))
        .show(ui, |ui| {
            // Line 1: Free-text Output + FGD picker, free-text Target + picker + Pipette
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                draw_combo_text_field(
                    ui,
                    (salt.0, salt.1, "out"),
                    &mut row.output,
                    "Output",
                    118.0,
                    outputs,
                    format!("Output {tag}"),
                    format!("Pick output {tag}"),
                );
                draw_combo_text_field(
                    ui,
                    (salt.0, salt.1, "tgt"),
                    &mut row.target,
                    if de { "Zielname" } else { "Target" },
                    118.0,
                    targetnames,
                    format!("Target {tag}"),
                    format!("Pick target {tag}"),
                );

                let pip_btn = egui::Button::new("Pipette").fill(if pip_active {
                    theme::WARN
                } else {
                    theme::SURFACE
                });
                let pip_resp = ui.add(pip_btn);
                pip_resp.widget_info(|| {
                    WidgetInfo::labeled(Role::Button, true, format!("Pipette target {tag}"))
                });
                pipette_clicked = pip_resp.clicked();
            });

            // Line 2: Free-text Input + FGD picker, Param, Delay, Refire, Save/Add, Delete
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                draw_combo_text_field(
                    ui,
                    (salt.0, salt.1, "in"),
                    &mut row.input,
                    "Input",
                    112.0,
                    inputs,
                    format!("Input {tag}"),
                    format!("Pick input {tag}"),
                );

                let param_resp = ui.add(
                    egui::TextEdit::singleline(&mut row.parameter)
                        .hint_text("Param")
                        .desired_width(92.0)
                        .font(egui::TextStyle::Monospace),
                );
                param_resp.widget_info(|| {
                    WidgetInfo::labeled(Role::TextInput, true, format!("Param {tag}"))
                });

                let delay_resp = ui.add(
                    egui::TextEdit::singleline(&mut row.delay_text)
                        .hint_text("0")
                        .desired_width(40.0)
                        .font(egui::TextStyle::Monospace),
                );
                delay_resp.widget_info(|| {
                    WidgetInfo::labeled(Role::TextInput, true, format!("Delay {tag}"))
                });

                let refire_resp = ui.add(
                    egui::TextEdit::singleline(&mut row.refire_text)
                        .hint_text("-1")
                        .desired_width(34.0)
                        .font(egui::TextStyle::Monospace),
                );
                refire_resp.widget_info(|| {
                    WidgetInfo::labeled(Role::TextInput, true, format!("Refire {tag}"))
                });

                let primary_lbl = if is_new {
                    if de { "+ Verbindung" } else { "+ Add" }
                } else if de {
                    "Speichern"
                } else {
                    "Save"
                };
                let p_resp = ui.button(primary_lbl);
                p_resp.widget_info(|| {
                    WidgetInfo::labeled(Role::Button, true, format!("{primary_lbl} {tag}"))
                });
                primary_clicked = p_resp.clicked();

                if !is_new {
                    let del_resp = ui.add_sized(vec2(22.0, 20.0), egui::Button::new("X"));
                    del_resp.widget_info(|| {
                        WidgetInfo::labeled(Role::Button, true, format!("Remove connection {tag}"))
                    });
                    delete_clicked = del_resp.clicked();
                }
            });
        });

    (primary_clicked, delete_clicked, pipette_clicked)
}

#[allow(clippy::too_many_arguments)]
fn draw_combo_text_field(
    ui: &mut Ui,
    salt: (&str, usize, &str),
    value: &mut String,
    hint: &str,
    width: f32,
    suggestions: &[String],
    input_a11y: String,
    picker_a11y: String,
) {
    let text_resp = ui.add(
        egui::TextEdit::singleline(value)
            .hint_text(hint)
            .desired_width(width)
            .font(egui::TextStyle::Monospace),
    );
    text_resp.widget_info(|| WidgetInfo::labeled(Role::TextInput, true, input_a11y.clone()));

    let cb = egui::ComboBox::from_id_salt((salt.0, salt.1, salt.2, "pick"))
        .width(22.0)
        .selected_text("")
        .show_ui(ui, |ui| {
            if suggestions.is_empty() {
                ui.label("-");
            } else {
                for name in suggestions {
                    ui.selectable_value(value, name.clone(), name);
                }
            }
        });
    cb.response
        .widget_info(|| WidgetInfo::labeled(Role::ComboBox, true, picker_a11y.clone()));
}
