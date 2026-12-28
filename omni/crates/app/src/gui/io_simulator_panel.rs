//! Empires Logic Simulator tab inside the non-modal inline I/O Editor & Simulator sheet.

use egui::{Align, Frame, Layout, Margin, RichText, Role, Stroke, Ui, WidgetInfo, vec2};
use omni_session::PopulationPreset;

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::state::EditorUiState;
use crate::gui::studio_42b_state::UiAction42b;
use crate::gui::studio_controls::{SegItem, segmented_switch};
use crate::gui::theme;

/// Renders Tab 2 of the I/O Editor sheet: `14p | 32p | 64p` preset chips, NF/BE resources &
/// tickets, optional trigger override, `Simulate` button, trace log, final states, and warnings.
pub(crate) fn draw_io_simulator_panel(
    ui: &mut Ui,
    state: &mut EditorUiState,
    card_w: f32,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let sim = &mut state.studio_42b.sim;

    ui.spacing_mut().item_spacing.y = 6.0;

    // 1. Server population presets (14p | 32p | 64p)
    let preset_lbl = ui.label(
        RichText::new(if de {
            "SERVER-POPULATION"
        } else {
            "SERVER POPULATION"
        })
        .size(10.0)
        .color(theme::TEXT_SUBTLE)
        .strong(),
    );
    let pop_items = [
        SegItem {
            label: "14p (7v7)",
            active: sim.population_preset == PopulationPreset::Seeder14,
            enabled: true,
        },
        SegItem {
            label: "32p (16v16)",
            active: sim.population_preset == PopulationPreset::Mid32,
            enabled: true,
        },
        SegItem {
            label: "64p (32v32)",
            active: sim.population_preset == PopulationPreset::Full64,
            enabled: true,
        },
    ];
    if let Some(idx) = segmented_switch(ui, "omni_sim_pop_preset", card_w - 8.0, 26.0, &pop_items) {
        let next = match idx {
            0 => PopulationPreset::Seeder14,
            1 => PopulationPreset::Mid32,
            _ => PopulationPreset::Full64,
        };
        sim.population_preset = next;
        let sc = next.to_scenario();
        sim.nf_resources = sc.nf_resources;
        sim.be_resources = sc.be_resources;
        sim.nf_tickets = sc.nf_tickets;
        sim.be_tickets = sc.be_tickets;
    }
    let _ = preset_lbl;

    // 2. NF/BE Resources & Tickets + max simulation time
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        labeled_drag_f64(
            ui,
            "NF Res",
            &mut sim.nf_resources,
            0.0..=50_000.0,
            10.0,
            "NF Resources",
        );
        labeled_drag_f64(
            ui,
            "BE Res",
            &mut sim.be_resources,
            0.0..=50_000.0,
            10.0,
            "BE Resources",
        );
        labeled_drag_i32(
            ui,
            "NF Tkt",
            &mut sim.nf_tickets,
            0..=9_999,
            1.0,
            "NF Tickets",
        );
        labeled_drag_i32(
            ui,
            "BE Tkt",
            &mut sim.be_tickets,
            0..=9_999,
            1.0,
            "BE Tickets",
        );
        labeled_drag_f64(
            ui,
            if de { "Dauer (s)" } else { "Max (s)" },
            &mut sim.max_time_s,
            0.5..=120.0,
            0.5,
            if de {
                "Simulationsdauer in Sekunden"
            } else {
                "Max simulation time seconds"
            },
        );
    });

    // 3. Optional trigger target/output override
    ui.horizontal(|ui| {
        let tgt_lbl = ui.label(
            RichText::new(if de { "Trigger-Ziel" } else { "Trigger Target" })
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
        ui.add(
            egui::TextEdit::singleline(&mut sim.trigger_target)
                .hint_text(if de { "(Auto-Start)" } else { "(auto-start)" })
                .desired_width(148.0)
                .font(egui::TextStyle::Monospace),
        )
        .labelled_by(tgt_lbl.id);

        let out_lbl = ui.label(RichText::new("Output").size(10.5).color(theme::TEXT_MUTED));
        ui.add(
            egui::TextEdit::singleline(&mut sim.trigger_output)
                .hint_text("OnTrigger")
                .desired_width(116.0)
                .font(egui::TextStyle::Monospace),
        )
        .labelled_by(out_lbl.id);

        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let run_lbl = if de { "Simulieren" } else { "Simulate" };
            let btn = egui::Button::new(RichText::new(run_lbl).color(theme::CTA_TEXT).strong())
                .fill(theme::CTA_FILL)
                .stroke(Stroke::new(1.0, theme::CTA_BORDER));
            if crate::gui::help_tips::with_help_tip(ui.add(btn), ui, run_lbl).clicked() {
                actions.push(UiAction::Action42b(UiAction42b::RunIoSimulation));
            }
        });
    });

    ui.separator();

    // 4. Deterministic trace output, warnings, and final entity states
    let Some(res) = sim.last_result.as_ref() else {
        ui.label(
            RichText::new(if de {
                "Klicke auf Simulieren, um Empires-Logik deterministisch auszuführen."
            } else {
                "Click Simulate to execute Empires entity logic deterministically."
            })
            .size(11.0)
            .color(theme::TEXT_MUTED),
        );
        return;
    };

    ui.horizontal(|ui| {
        let players = sim.population_preset.players_total();
        let summary = if de {
            format!(
                "{players}p · {} Ereignisse · {} Entities",
                res.events_fired,
                res.final_states.len()
            )
        } else {
            format!(
                "{players}p · {} events · {} entities",
                res.events_fired,
                res.final_states.len()
            )
        };
        ui.label(
            RichText::new(summary)
                .size(11.0)
                .color(theme::ACCENT)
                .strong(),
        );
        if res.halted_by_limit {
            ui.label(
                RichText::new(if de {
                    "[Limit erreicht]"
                } else {
                    "[Limit reached]"
                })
                .size(10.5)
                .color(theme::WARN),
            );
        }
    });

    for warn in &res.warnings {
        ui.label(
            RichText::new(format!("! {warn}"))
                .size(10.5)
                .color(theme::WARN),
        );
    }

    let scroll_h = (ui.available_height() - 4.0).clamp(120.0, 290.0);
    Frame::NONE
        .fill(theme::SURFACE_INPUT)
        .stroke(Stroke::new(1.0, theme::BORDER_INPUT))
        .corner_radius(theme::RADIUS_SM)
        .inner_margin(Margin::same(6))
        .show(ui, |ui| {
            ui.set_width((card_w - 16.0).max(220.0));
            egui::ScrollArea::vertical()
                .id_salt("omni_io_sim_trace_scroll")
                .max_height(scroll_h)
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("TRACE")
                            .size(9.5)
                            .color(theme::TEXT_SUBTLE)
                            .strong(),
                    );
                    if res.trace.is_empty() {
                        ui.label(
                            RichText::new(if de {
                                "(Keine Ereignisse ausgelöst)"
                            } else {
                                "(No events fired)"
                            })
                            .size(10.5)
                            .color(theme::TEXT_SUBTLE),
                        );
                    } else {
                        for ev in &res.trace {
                            let param = if ev.parameter.is_empty() {
                                String::new()
                            } else {
                                format!(" ({})", ev.parameter)
                            };
                            let src = if ev.source_name.is_empty() {
                                &ev.source_id
                            } else {
                                &ev.source_name
                            };
                            let dst = if ev.target_name.is_empty() {
                                &ev.target_id
                            } else {
                                &ev.target_name
                            };
                            let line = format!(
                                "{:5.2}s  {}.{} -> {}:{}{param}",
                                ev.time_s, src, ev.output, dst, ev.input
                            );
                            ui.label(
                                RichText::new(line)
                                    .monospace()
                                    .size(10.0)
                                    .color(theme::TEXT),
                            );
                        }
                    }

                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(if de { "ENDZUSTÄNDE" } else { "FINAL STATES" })
                            .size(9.5)
                            .color(theme::TEXT_SUBTLE)
                            .strong(),
                    );
                    for st in res.final_states.values() {
                        let name = if st.targetname.is_empty() {
                            st.entity_id.as_str()
                        } else {
                            st.targetname.as_str()
                        };
                        let flags = format!(
                            "in={} out={}{}{}",
                            st.received_inputs,
                            st.fired_outputs,
                            if st.disabled { " disabled" } else { "" },
                            if st.killed { " killed" } else { "" },
                        );
                        let extras = st
                            .state
                            .iter()
                            .take(4)
                            .map(|(k, v)| format!("{k}={v}"))
                            .collect::<Vec<_>>()
                            .join(" ");
                        let line = if extras.is_empty() {
                            format!("{name} ({}): {flags}", st.classname)
                        } else {
                            format!("{name} ({}): {flags}  {extras}", st.classname)
                        };
                        ui.label(
                            RichText::new(line)
                                .monospace()
                                .size(9.5)
                                .color(theme::TEXT_MUTED),
                        );
                    }
                });
        });
}

fn labeled_drag_f64(
    ui: &mut Ui,
    label: &str,
    value: &mut f64,
    range: std::ops::RangeInclusive<f64>,
    speed: f64,
    a11y: &str,
) {
    let lbl = ui.label(RichText::new(label).size(10.0).color(theme::TEXT_MUTED));
    let resp = ui
        .add_sized(
            vec2(58.0, 20.0),
            egui::DragValue::new(value).range(range).speed(speed),
        )
        .labelled_by(lbl.id);
    resp.widget_info(|| WidgetInfo::labeled(Role::SpinButton, true, a11y));
}

fn labeled_drag_i32(
    ui: &mut Ui,
    label: &str,
    value: &mut i32,
    range: std::ops::RangeInclusive<i32>,
    speed: f64,
    a11y: &str,
) {
    let lbl = ui.label(RichText::new(label).size(10.0).color(theme::TEXT_MUTED));
    let resp = ui
        .add_sized(
            vec2(52.0, 20.0),
            egui::DragValue::new(value).range(range).speed(speed),
        )
        .labelled_by(lbl.id);
    resp.widget_info(|| WidgetInfo::labeled(Role::SpinButton, true, a11y));
}
