//! Dialog-free inline Compile & Launch Popover (`Shift+F9` / Play-Chevron, `BAUPLAN.md` Paket 3.3).
//!
//! Zero modal popups (`egui::Window`/`Modal` forbidden): renders as a crisp docked popover card
//! anchored below the Play CTA with compile profiles, custom flags, Auto-Pakfile toggle, Empires
//! display/resolution/launch flags, live streaming compiler log, Cancel CTA, and post-compile
//! BSP-Budget + VVIS-PVS + runtime Edict telemetry.

use egui::{Align, Frame, Layout, Margin, RichText, Stroke, Ui, vec2};
use omni_session::{
    DisplayModeOption, MAX_LAUNCH_RESOLUTION, MIN_LAUNCH_RESOLUTION, NativeCompileProfile,
    PlaySummary, Session,
};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::state::EditorUiState;
use crate::gui::studio_controls::{SegItem, segmented_switch};
use crate::gui::theme;

const RESOLUTION_PRESETS: &[(&str, Option<(u32, u32)>)] = &[
    ("Auto", None),
    ("1280×720", Some((1280, 720))),
    ("1920×1080", Some((1920, 1080))),
    ("2560×1440", Some((2560, 1440))),
];

struct CompileLabels {
    title: &'static str,
    profile_sec: &'static str,
    prof_vbsp: &'static str,
    prof_fast: &'static str,
    prof_final: &'static str,
    prof_cordon: &'static str,
    auto_pak: &'static str,
    launch_after: &'static str,
    custom_flags: &'static str,
    launch_sec: &'static str,
    disp_steam: &'static str,
    disp_windowed: &'static str,
    disp_borderless: &'static str,
    disp_fullscreen: &'static str,
    resolution: &'static str,
    prefer_steam: &'static str,
    extra_launch: &'static str,
    btn_compile_play: &'static str,
    btn_compile_only: &'static str,
    btn_cancel: &'static str,
    running_prefix: &'static str,
    telemetry_sec: &'static str,
    log_sec: &'static str,
    log_empty: &'static str,
    close: &'static str,
}

impl CompileLabels {
    const fn for_lang(lang: Lang) -> Self {
        match lang {
            Lang::De => Self {
                title: "Kompilieren & Starten",
                profile_sec: "COMPILE-PROFIL",
                prof_vbsp: "Nur VBSP",
                prof_fast: "Schnell",
                prof_final: "Final LDR+HDR",
                prof_cordon: "Nur Cordon",
                auto_pak: "Auto-Pakfile (Custom & Skybox)",
                launch_after: "Empires danach starten",
                custom_flags: "Eigene Compiler-Flags",
                launch_sec: "EMPIRES-STARTOPTIONEN",
                disp_steam: "Steam",
                disp_windowed: "Fenster",
                disp_borderless: "Randlos",
                disp_fullscreen: "Vollbild",
                resolution: "Auflösung",
                prefer_steam: "Über Steam starten",
                extra_launch: "Start-Flags",
                btn_compile_play: "Kompilieren & Starten (F9)",
                btn_compile_only: "Nur kompilieren",
                btn_cancel: "Abbrechen",
                running_prefix: "Läuft:",
                telemetry_sec: "BSP-BUDGET, VVIS & EDICTS",
                log_sec: "LIVE-PROTOKOLL",
                log_empty: "Noch keine Ausgabe.",
                close: "Schließen",
            },
            Lang::En => Self {
                title: "Compile & Launch",
                profile_sec: "COMPILE PROFILE",
                prof_vbsp: "VBSP Only",
                prof_fast: "Fast",
                prof_final: "Final LDR+HDR",
                prof_cordon: "Cordon Only",
                auto_pak: "Auto-Pakfile (Custom & Skybox)",
                launch_after: "Launch Empires after compile",
                custom_flags: "Custom Compiler Flags",
                launch_sec: "EMPIRES LAUNCH OPTIONS",
                disp_steam: "Steam",
                disp_windowed: "Windowed",
                disp_borderless: "Borderless",
                disp_fullscreen: "Fullscreen",
                resolution: "Resolution",
                prefer_steam: "Prefer Steam",
                extra_launch: "Launch Flags",
                btn_compile_play: "Compile & Play (F9)",
                btn_compile_only: "Compile Only",
                btn_cancel: "Cancel Compile",
                running_prefix: "Running:",
                telemetry_sec: "BSP BUDGET, VVIS & EDICTS",
                log_sec: "LIVE LOG",
                log_empty: "No compiler output yet.",
                close: "Close",
            },
        }
    }
}

/// Renders the inline Compile & Launch Popover card (`Shift+F9` or Play-Chevron).
pub fn draw_compile_popover(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    let l = CompileLabels::for_lang(state.lang);
    let de = state.lang == Lang::De;

    theme::studio_card_frame().show(ui, |ui| {
        let card_w = ui.available_width().clamp(320.0, 420.0);
        ui.set_width(card_w);
        ui.spacing_mut().item_spacing.y = 4.0;

        // Header
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(l.title)
                    .size(13.5)
                    .color(theme::TEXT_TITLE)
                    .strong(),
            );
            if let Some(tc) = state
                .last_play_summary
                .as_ref()
                .and_then(|s| s.toolchain.as_deref())
            {
                ui.label(
                    RichText::new(tc)
                        .size(10.0)
                        .monospace()
                        .color(theme::ACCENT),
                );
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button(l.close).clicked() {
                    state.show_compile_popover = false;
                }
            });
        });

        ui.separator();

        let body_h = (ui.available_height() - 6.0).clamp(180.0, 680.0);
        let body_w = (card_w - 6.0).max(260.0);
        egui::ScrollArea::vertical()
            .id_salt("omni_compile_popover_body")
            .max_height(body_h)
            .show(ui, |ui| {
                ui.set_width(body_w);
                draw_compile_popover_body(ui, state, session, &l, de, body_w, actions);
            });
    });
}

fn draw_compile_popover_body(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    l: &CompileLabels,
    de: bool,
    card_w: f32,
    actions: &mut Vec<UiAction>,
) {
    // 1. Compile Profile 4-way selector
    section_label(ui, l.profile_sec);
    let prof_items = [
        SegItem {
            label: l.prof_vbsp,
            active: state.compile_profile == NativeCompileProfile::VbspOnly,
            enabled: !state.compile_running,
        },
        SegItem {
            label: l.prof_fast,
            active: state.compile_profile == NativeCompileProfile::Fast,
            enabled: !state.compile_running,
        },
        SegItem {
            label: l.prof_final,
            active: state.compile_profile == NativeCompileProfile::FinalLdrHdr,
            enabled: !state.compile_running,
        },
        SegItem {
            label: l.prof_cordon,
            active: state.compile_profile == NativeCompileProfile::CordonOnly,
            enabled: !state.compile_running,
        },
    ];
    if let Some(idx) = segmented_switch(ui, "omni_compile_profile", card_w, 26.0, &prof_items) {
        let next = NativeCompileProfile::ALL[idx];
        if next != state.compile_profile {
            state.compile_profile = next;
            // Re-sync lighting preset to the newly chosen profile while keeping lightmap budget.
            let lm = state.compile_lighting.lightmap_preset;
            state.compile_lighting = omni_session::CompileLightingOptions {
                lightmap_preset: lm,
                ..Default::default()
            };
        }
    }
    ui.label(
        RichText::new(profile_description(state.compile_profile, de))
            .size(10.5)
            .color(theme::TEXT_MUTED),
    );

    crate::gui::compile_popover_lighting::draw_compile_popover_lighting_section(
        ui, state, session, card_w,
    );

    ui.add_enabled_ui(!state.compile_running, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut state.compile_auto_pak, l.auto_pak);
            ui.checkbox(&mut state.compile_launch_after, l.launch_after);
        });

        // Collapsible Custom Compiler Flags
        egui::CollapsingHeader::new(RichText::new(l.custom_flags).size(11.0).color(theme::TEXT))
            .id_salt("omni_compile_custom_flags")
            .default_open(!state.compile_custom_flags.is_empty())
            .show(ui, |ui| {
                draw_flag_input(
                    ui,
                    "VBSP",
                    &mut state.compile_custom_flags.vbsp,
                    "-threads 8",
                );
                draw_flag_input(ui, "VVIS", &mut state.compile_custom_flags.vvis, "-fast");
                draw_flag_input(
                    ui,
                    "VRAD",
                    &mut state.compile_custom_flags.vrad,
                    "-bounce 2",
                );
            });
    });

    let flags_err = state.compile_custom_flags.validate().err();
    if let Some(err) = &flags_err {
        ui.label(
            RichText::new(format_validation_error(err, de))
                .size(10.5)
                .color(theme::ERROR_TEXT),
        );
    }

    ui.separator();

    // 2. Empires Launch Options
    section_label(ui, l.launch_sec);
    let disp_items = [
        SegItem {
            label: l.disp_steam,
            active: state.launch_options.display_mode == DisplayModeOption::SteamDefault,
            enabled: !state.compile_running,
        },
        SegItem {
            label: l.disp_windowed,
            active: state.launch_options.display_mode == DisplayModeOption::Windowed,
            enabled: !state.compile_running,
        },
        SegItem {
            label: l.disp_borderless,
            active: state.launch_options.display_mode == DisplayModeOption::Borderless,
            enabled: !state.compile_running,
        },
        SegItem {
            label: l.disp_fullscreen,
            active: state.launch_options.display_mode == DisplayModeOption::Fullscreen,
            enabled: !state.compile_running,
        },
    ];
    if let Some(idx) = segmented_switch(ui, "omni_launch_display", card_w, 24.0, &disp_items) {
        state.launch_options.display_mode = DisplayModeOption::ALL[idx];
    }

    // Resolution presets + optional custom W × H (disabled while compiling)
    ui.add_enabled_ui(!state.compile_running, |ui| {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(l.resolution)
                    .size(11.0)
                    .color(theme::TEXT_MUTED),
            );
            let cur_res = match (state.launch_options.width, state.launch_options.height) {
                (Some(w), Some(h)) => Some((w, h)),
                _ => None,
            };
            for &(lbl, res) in RESOLUTION_PRESETS {
                let selected = cur_res == res;
                if ui.selectable_label(selected, lbl).clicked() {
                    state.launch_options.width = res.map(|(w, _)| w);
                    state.launch_options.height = res.map(|(_, h)| h);
                }
            }
        });
        if let (Some(w), Some(h)) = (
            state.launch_options.width.as_mut(),
            state.launch_options.height.as_mut(),
        ) {
            ui.horizontal(|ui| {
                ui.add(
                    egui::DragValue::new(w)
                        .range(MIN_LAUNCH_RESOLUTION..=MAX_LAUNCH_RESOLUTION)
                        .speed(8.0)
                        .prefix(if de { "B: " } else { "W: " }),
                );
                ui.label("×");
                ui.add(
                    egui::DragValue::new(h)
                        .range(MIN_LAUNCH_RESOLUTION..=MAX_LAUNCH_RESOLUTION)
                        .speed(8.0)
                        .prefix("H: "),
                );
            });
        }

        ui.horizontal(|ui| {
            ui.checkbox(&mut state.launch_options.prefer_steam, l.prefer_steam);
        });
        draw_flag_input(
            ui,
            l.extra_launch,
            &mut state.launch_options.extra_args,
            "-dev +sv_cheats 1",
        );
    });

    let launch_err = state.launch_options.validate().err();
    if let Some(err) = &launch_err {
        ui.label(
            RichText::new(format_validation_error(err, de))
                .size(10.5)
                .color(theme::ERROR_TEXT),
        );
    }

    // 3. Action bar: Compile & Play / Compile Only / Cancel
    ui.add_space(2.0);
    let inputs_valid = flags_err.is_none() && launch_err.is_none();
    ui.horizontal(|ui| {
        if state.compile_running {
            let stage = state.compile_stage.as_deref().unwrap_or("vbsp");
            ui.label(
                RichText::new(format!("{} {stage}...", l.running_prefix))
                    .size(11.5)
                    .color(theme::WARN)
                    .strong(),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let cancel_btn = egui::Button::new(
                    RichText::new(l.btn_cancel)
                        .color(theme::ERROR_TEXT)
                        .strong(),
                )
                .fill(theme::ERROR_BG)
                .stroke(Stroke::new(1.0, theme::ERROR_BORDER));
                if ui.add(cancel_btn).clicked() {
                    actions.push(UiAction::CancelCompile);
                }
            });
        } else {
            let primary_lbl = if state.compile_launch_after {
                l.btn_compile_play
            } else if de {
                "Kompilieren (F9)"
            } else {
                "Compile (F9)"
            };
            let primary_btn =
                egui::Button::new(RichText::new(primary_lbl).color(theme::CTA_TEXT).strong())
                    .fill(theme::CTA_FILL)
                    .stroke(Stroke::new(1.0, theme::CTA_BORDER));
            if ui.add_enabled(inputs_valid, primary_btn).clicked() {
                actions.push(UiAction::Play);
            }
            if state.compile_launch_after
                && ui
                    .add_enabled(inputs_valid, egui::Button::new(l.btn_compile_only))
                    .clicked()
            {
                actions.push(UiAction::CompileOnly);
            }
        }
    });

    // 3b. Paket 4.2b: Compile-Delta status pill, `< 1 s` Hotpatch, Cordon & `.prt` Portals
    crate::gui::compile_popover_42b::draw_compile_popover_42b_section(ui, state, session, actions);

    // 4. Post-compile Telemetry (BSP Budget + VVIS PVS + Runtime Edicts + Auto-Pakfile)
    if let Some(summary) = state.last_play_summary.as_ref() {
        ui.separator();
        section_label(ui, l.telemetry_sec);
        draw_telemetry_card(ui, summary, de);
    }

    // 5. Live Streaming Log Tail
    ui.separator();
    section_label(ui, l.log_sec);
    Frame::NONE
        .fill(theme::SURFACE_INPUT)
        .stroke(Stroke::new(1.0, theme::BORDER_INPUT))
        .corner_radius(theme::RADIUS_SM)
        .inner_margin(Margin::same(6))
        .show(ui, |ui| {
            ui.set_width((card_w - 14.0).max(200.0));
            egui::ScrollArea::vertical()
                .id_salt("omni_compile_popover_log")
                .max_height(96.0)
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    if state.compile_log.is_empty() {
                        ui.label(
                            RichText::new(l.log_empty)
                                .size(10.5)
                                .color(theme::TEXT_SUBTLE),
                        );
                    } else {
                        let start = state.compile_log.len().saturating_sub(120);
                        for line in &state.compile_log[start..] {
                            ui.label(
                                RichText::new(line)
                                    .monospace()
                                    .size(10.0)
                                    .color(theme::TEXT_MUTED),
                            );
                        }
                    }
                });
        });
}

fn draw_telemetry_card(ui: &mut Ui, summary: &PlaySummary, de: bool) {
    let (badge, col) = if summary.cancelled {
        (if de { "ABGEBROCHEN" } else { "CANCELLED" }, theme::WARN)
    } else if summary.leaked {
        (if de { "LECK" } else { "LEAKED" }, theme::ERROR_TEXT)
    } else if summary.success {
        ("OK", theme::SUCCESS)
    } else {
        (if de { "FEHLER" } else { "FAILED" }, theme::ERROR_TEXT)
    };

    ui.horizontal(|ui| {
        ui.label(RichText::new(badge).size(11.0).color(col).strong());
        ui.label(
            RichText::new(format!(
                "· {} · Pakfile: {} ({:.1} KB)",
                profile_display_label(&summary.profile, de),
                summary.packed_assets.len(),
                summary.pakfile_bytes as f64 / 1024.0
            ))
            .size(10.5)
            .color(theme::TEXT_MUTED),
        );
    });

    if !summary.missing_assets.is_empty() {
        let msg = if de {
            format!("{} fehlende Custom-Assets", summary.missing_assets.len())
        } else {
            format!("{} missing custom asset(s)", summary.missing_assets.len())
        };
        ui.label(RichText::new(msg).size(10.5).color(theme::WARN));
    }

    if let Some(tel) = &summary.telemetry {
        ui.label(
            RichText::new(&tel.headline)
                .size(10.5)
                .monospace()
                .color(theme::TEXT),
        );
        if let Some(budget) = &tel.bsp_budget {
            let mut top = budget.usages.clone();
            top.sort_by(|a, b| b.share.total_cmp(&a.share));
            let line: Vec<String> = top
                .iter()
                .take(4)
                .map(|u| {
                    format!(
                        "{}: {}/{} ({:.0}%)",
                        u.name,
                        u.used,
                        u.limit,
                        u.share * 100.0
                    )
                })
                .collect();
            let peak_col = if !budget.over_limit().is_empty() {
                theme::ERROR_TEXT
            } else if top.first().is_some_and(|u| u.share > 0.80) {
                theme::WARN
            } else {
                theme::TEXT_MUTED
            };
            ui.label(RichText::new(line.join(" · ")).size(10.0).color(peak_col));
            crate::gui::compile_popover_lighting::draw_lightmap_telemetry_line(ui, budget, de);
        }
        for warn in tel.warnings.iter().take(2) {
            ui.label(
                RichText::new(format!("! {warn}"))
                    .size(10.0)
                    .color(theme::WARN),
            );
        }
    }
}

fn draw_flag_input(ui: &mut Ui, label: &str, value: &mut String, hint: &str) {
    ui.horizontal(|ui| {
        let lbl = ui.add_sized(
            vec2(76.0, 20.0),
            egui::Label::new(RichText::new(label).size(10.5).color(theme::TEXT_MUTED)),
        );
        ui.add(
            egui::TextEdit::singleline(value)
                .hint_text(hint)
                .font(egui::TextStyle::Monospace)
                .desired_width(ui.available_width()),
        )
        .labelled_by(lbl.id);
    });
}

fn section_label(ui: &mut Ui, text: &str) {
    ui.label(
        RichText::new(text)
            .size(10.0)
            .color(theme::TEXT_SUBTLE)
            .strong(),
    );
}

fn format_validation_error(err: &str, de: bool) -> String {
    if de {
        format!("Ungültige Eingabe: {err}")
    } else {
        err.to_owned()
    }
}

fn profile_display_label(raw: &str, de: bool) -> &str {
    match (raw, de) {
        ("vbsp_only", true) => "Nur VBSP",
        ("vbsp_only", false) => "VBSP Only",
        ("fast", true) => "Schnell",
        ("fast", false) => "Fast",
        ("final_ldr_hdr", _) => "Final LDR+HDR",
        ("cordon_only", true) => "Nur Cordon",
        ("cordon_only", false) => "Cordon Only",
        _ => raw,
    }
}

fn profile_description(profile: NativeCompileProfile, de: bool) -> &'static str {
    match (profile, de) {
        (NativeCompileProfile::VbspOnly, true) => {
            "Nur Geometrie & Leck-Prüfung (kein VVIS/VRAD, ~1s)."
        }
        (NativeCompileProfile::VbspOnly, false) => {
            "Geometry & leak check only (skips VVIS/VRAD, ~1s)."
        }
        (NativeCompileProfile::Fast, true) => "Schneller Testlauf: VVIS -fast + VRAD -ldr -fast.",
        (NativeCompileProfile::Fast, false) => {
            "Quick iteration build: VVIS -fast + VRAD -ldr -fast."
        }
        (NativeCompileProfile::FinalLdrHdr, true) => {
            "Release: Full VVIS + getrenntes VRAD -ldr & -hdr + AAA-Licht (0 FPS-Kosten)."
        }
        (NativeCompileProfile::FinalLdrHdr, false) => {
            "Release: Full VVIS + separate VRAD -ldr & -hdr + AAA baked lighting (0 FPS cost)."
        }
        (NativeCompileProfile::CordonOnly, true) => {
            "Schneidet die Karte auf den Cordon-Bereich zu, dichtet mit Skybox ab + Fast Compile."
        }
        (NativeCompileProfile::CordonOnly, false) => {
            "Slices map to the Cordon Box, seals with skybox, and runs Fast compile."
        }
    }
}
